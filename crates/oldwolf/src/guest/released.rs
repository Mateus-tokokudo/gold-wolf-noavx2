//! Pages the title took away that stay bound for now (`RELEASED_KEPT`).
//!
//! In a drive the title releases as many pages as it maps, some 200 a frame, and
//! most of the pieces we bind only take such pages away: each is a walk of
//! Windows through the list of all pieces of the region, and every batch behind
//! it waits. Much of that is for nothing, as the title soon maps something else
//! at the address, and that bind replaces the page as well.
//!
//! So a page the card is done with stays as it is until
//! - the title maps something at its address: that bind takes it away; or
//! - its memory gets an address again, or the section goes: it is unbound with
//!   the binds of the next submit, the first that can write there.
//!
//! No address shows memory that is anybody else's: as long as a page is kept,
//! its memory has no address in the title at all. What reads a released address
//! meanwhile finds the bytes that were there last, and not zeros.

use std::sync::LazyLock;

use super::*;

struct Kept {
    region: Arc<Region>,
    start: usize,
    section: Arc<Section>,
    page: usize,
}

#[derive(Default)]
struct All {
    by_id: HashMap<u32, Kept>,
    /// By region: address and id.
    by_address: HashMap<usize, BTreeMap<usize, u32>>,
}

static ALL: LazyLock<Mutex<All>> = LazyLock::new(Mutex::default);
/// Those whose memory got an address, or lost its section.
static WANTED: Mutex<Vec<u32>> = Mutex::new(Vec::new());
static COUNT: AtomicU64 = AtomicU64::new(0);

/// Since the start: pages kept, those that something was mapped over, those
/// whose memory was wanted; pages not kept, as their memory had an address
/// already or was not the title's.
pub(crate) static WORK: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Kept now.
pub(crate) fn count() -> u64 {
    COUNT.load(Ordering::Relaxed)
}

fn all() -> std::sync::MutexGuard<'static, All> {
    ALL.lock().unwrap_or_else(|p| p.into_inner())
}

impl All {
    fn take(&mut self, id: u32) -> Option<Kept> {
        let kept = self.by_id.remove(&id)?;
        let _ = kept.section.shown[kept.page].kept.compare_exchange(id, 0, Ordering::SeqCst, Ordering::SeqCst);
        let region = Arc::as_ptr(&kept.region).addr();
        if let Some(pages) = self.by_address.get_mut(&region) {
            pages.remove(&kept.start);
            if pages.is_empty() {
                self.by_address.remove(&region);
            }
        }
        COUNT.fetch_sub(1, Ordering::Relaxed);
        Some(kept)
    }
}

/// A page of a section gets an address, or its section goes. The table is held
/// for writing.
pub(super) fn wanted(page: &hot::Shown) {
    if page.kept.load(Ordering::SeqCst) == 0 {
        return;
    }
    let id = page.kept.swap(0, Ordering::SeqCst);
    if id != 0 {
        WANTED.lock().unwrap_or_else(|p| p.into_inner()).push(id);
        HAS_PENDING.store(true, Ordering::Release);
    }
}

/// The page at `start`, which no work uses any more and the title has taken away.
/// Whether it can stay as it is.
fn keep(region: &Arc<Region>, start: usize) -> bool {
    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);
    let shown = {
        let current = region.current.lock().unwrap_or_else(|p| p.into_inner());
        let Some((&at, view)) = current.range(..=start).next_back().filter(|(_, v)| v.end > start) else { return false };
        (view.section, view.offset + (start - at) as u64)
    };
    // Nothing is there, or a copy of ours in card memory.
    if shown.0 == 0 || shown.0 >> 63 != 0 {
        return false;
    }
    let section = {
        let table = TABLE.read().unwrap_or_else(|p| p.into_inner());
        table.as_ref().and_then(|t| t.sections.get(&shown.0)).cloned()
    };
    let Some(section) = section else { return false };
    // A closed one can have left its handle to another.
    let held = region.held.lock().unwrap_or_else(|p| p.into_inner()).get(&shown.0).cloned();
    let import = section.buffer.read().unwrap_or_else(|p| p.into_inner()).clone();
    let same = match (held, import) {
        (Some(held), Some(import)) => Arc::ptr_eq(&held, &import),
        // Without a card there are none.
        (None, None) => cfg!(test),
        _ => false,
    };
    if !same {
        return false;
    }
    let page = shown.1 as usize / SPARSE_PAGE;
    if shown.1 % SPARSE_PAGE as u64 != 0 || page >= section.shown.len() {
        return false;
    }
    let mut id = NEXT.fetch_add(1, Ordering::Relaxed);
    if id == 0 {
        id = NEXT.fetch_add(1, Ordering::Relaxed);
    }
    let mut all = all();
    // One address of it is enough to look after.
    if section.shown[page].kept.compare_exchange(0, id, Ordering::SeqCst, Ordering::SeqCst).is_err() {
        return false;
    }
    all.by_id.insert(id, Kept { region: region.clone(), start, section: section.clone(), page });
    all.by_address.entry(Arc::as_ptr(region).addr()).or_default().insert(start, id);
    COUNT.fetch_add(1, Ordering::Relaxed);
    // Who maps it counts first and looks for `kept` then.
    if section.shown[page].has_views() || !section.alive.load(Ordering::SeqCst) {
        all.take(id);
        return false;
    }
    true
}

/// Of the pages that may go now, those that have to.
pub(super) fn left(unbinds: Vec<Bind>) -> Vec<Bind> {
    let mut go: Vec<Bind> = Vec::new();
    for bind in unbinds {
        for start in (bind.start..bind.end).step_by(SPARSE_PAGE) {
            if keep(&bind.region, start) {
                WORK[0].fetch_add(1, Ordering::Relaxed);
                continue;
            }
            WORK[3].fetch_add(1, Ordering::Relaxed);
            match go.last_mut() {
                Some(last) if last.end == start && Arc::ptr_eq(&last.region, &bind.region) => last.end += SPARSE_PAGE,
                _ => go.push(bind.part(start, start + SPARSE_PAGE)),
            }
        }
    }
    go
}

/// Kept pages that cannot stay.
pub(super) fn due() -> Vec<Bind> {
    let ids = std::mem::take(&mut *WANTED.lock().unwrap_or_else(|p| p.into_inner()));
    if ids.is_empty() {
        return Vec::new();
    }
    let mut all = all();
    let gone: Vec<Kept> = ids.into_iter().filter_map(|id| all.take(id)).collect();
    WORK[2].fetch_add(gone.len() as u64, Ordering::Relaxed);
    gone.into_iter()
        .map(|kept| Bind { region: kept.region, start: kept.start, end: kept.start + SPARSE_PAGE, target: None, unordered: false })
        .collect()
}

/// The switch is off: all of them go.
pub(super) fn stop() -> Vec<Bind> {
    WANTED.lock().unwrap_or_else(|p| p.into_inner()).extend(all().by_id.keys());
    due()
}

/// The title binds `op`: the pages it had there before.
pub(super) fn replaced(op: &Bind) -> Vec<(usize, usize)> {
    let mut all = all();
    let Some(pages) = all.by_address.get(&Arc::as_ptr(&op.region).addr()) else { return Vec::new() };
    let ids: Vec<u32> = pages.range(op.start..op.end).map(|(_, &id)| id).collect();
    let mut found: Vec<(usize, usize)> = Vec::new();
    for id in ids {
        let Some(kept) = all.take(id) else { continue };
        WORK[1].fetch_add(1, Ordering::Relaxed);
        match found.last_mut() {
            Some(last) if last.1 == kept.start => last.1 += SPARSE_PAGE,
            _ => found.push((kept.start, kept.start + SPARSE_PAGE)),
        }
    }
    found
}

/// The title frees the region.
pub(super) fn forget(region: &Arc<Region>) {
    let mut all = all();
    let ids: Vec<u32> =
        all.by_address.get(&Arc::as_ptr(region).addr()).map_or(Vec::new(), |pages| pages.values().copied().collect());
    for id in ids {
        all.take(id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const P: usize = SPARSE_PAGE;
    const PAGES: usize = 48;
    const MEMORY: usize = 32;

    /// Random mappings, as a title does them that takes pages from one pool: what
    /// it has shows what it asked for, and a page it gave up shows memory only as
    /// long as no address of the title does. Then a section goes, and the region.
    #[test]
    fn a_released_page_never_shows_what_somebody_else_has() {
        let _serial = super::super::tests::SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        super::super::tests::FORCE.with(|f| f.set(true));
        let region = after_use::tests::region();
        let sections = [0x7A10usize, 0x7A20];
        for section in sections {
            section_opened(section, (MEMORY * P) as u64, true);
        }
        let mut seed = 0x2545_F491_4F6C_DD1D_u64;
        let mut random = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 20) as usize % n
        };
        // Page 0 is left out: address 0 is nothing.
        let mut wanted = [None::<(usize, usize)>; PAGES];
        let mut late: Vec<usize> = Vec::new();
        let shown = |page: usize| {
            let current = region.current.lock().unwrap();
            let (&at, view) = current.range(..=page * P).next_back()?;
            (view.end > page * P && view.section != 0).then(|| (view.section, view.offset as usize / P + page - at / P))
        };
        let work = || WORK.each_ref().map(|n| n.load(Ordering::Relaxed));
        let begin = work();
        for round in 0..5000 {
            let mut ops: Vec<Bind> = Vec::new();
            let ripe = std::mem::take(&mut late);
            let mut newly: Vec<usize> = Vec::new();
            for _ in 0..1 + random(4) {
                let page = 1 + random(PAGES - 1);
                let target = if random(5) < 2 {
                    None
                } else {
                    // Mostly memory nobody has, now and then some that is mapped twice.
                    let place = (sections[random(2)], random(MEMORY));
                    if wanted.contains(&Some(place)) && random(8) != 0 { continue }
                    Some(place)
                };
                match target {
                    Some((section, at)) => {
                        view_mapped(page * P, P, section, (at * P) as u64);
                        newly.retain(|&p| p != page);
                    }
                    None if wanted[page].is_some() => {
                        view_unmapping(page * P, P);
                        newly.push(page);
                    }
                    None => continue,
                }
                wanted[page] = target;
                let bind = Bind { region: region.clone(), start: page * P, end: (page + 1) * P, target: target.map(|(s, at)| (s, (at * P) as u64)), unordered: false };
                ops.push(bind);
            }
            // As `bind_pending`: what is late and mapped again does not go.
            let ripe: Vec<usize> = ripe.into_iter().filter(|&p| !ops.iter().any(|op| op.start == p * P)).collect();
            let unbinds = ripe.iter().map(|&p| Bind { region: region.clone(), start: p * P, end: (p + 1) * P, target: None, unordered: false }).collect();
            let mut go = left(unbinds);
            go.extend(due());
            for op in &ops {
                replaced(op);
            }
            let binds = go.into_iter().chain(ops.into_iter().filter(|op| op.target.is_some()));
            for bind in binds {
                let (section, offset) = bind.target.unwrap_or((0, 0));
                let mut current = region.current.lock().unwrap();
                remove_overlap_map(&mut current, bind.start, bind.end);
                current.insert(bind.start, View { end: bind.end, section, offset });
            }
            late = newly;
            for page in 1..PAGES {
                let is = shown(page);
                if wanted[page].is_some() {
                    assert_eq!(is, wanted[page], "round {round}, page {page}");
                } else if let Some(memory) = is
                    && !late.contains(&page)
                {
                    assert!(!wanted.contains(&Some(memory)), "round {round}: page {page} was released and shows {memory:x?}");
                }
            }
        }
        let seen: Vec<u64> = work().iter().zip(begin).map(|(now, then)| now - then).collect();
        assert!(seen[0] > 1000 && seen[1] > 200 && seen[2] > 200, "{seen:?}");
        assert_eq!(seen[0] - seen[1] - seen[2], count(), "kept pages are counted");
        assert!(count() != 0);
        // The title closes a section: none of its pages stays.
        section_closed(sections[0]);
        let gone = due();
        let still = |page: usize| shown(page).filter(|_| wanted[page].is_none() && !late.contains(&page)).map(|(s, _)| s);
        for page in 1..PAGES {
            let goes = gone.iter().any(|b| b.start == page * P);
            assert_eq!(goes, still(page) == Some(sections[0]), "page {page}");
        }
        forget(&region);
        assert_eq!(count(), 0);
        section_closed(sections[1]);
        assert!(due().is_empty(), "nothing is left to go");
        super::super::tests::FORCE.with(|f| f.set(false));
    }
}
