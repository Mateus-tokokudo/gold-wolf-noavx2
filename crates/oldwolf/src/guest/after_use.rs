//! What the pages a title queue maps have to wait for (`PAGES_AFTER_USE`).
//!
//! A mapping made in the order of its queue (`bind_ordered`) stands behind all
//! submitted work: some of that may use the pages as they were. A bind that waits
//! for work not yet done costs more than the wait. The driver lets the next submit
//! go only when the card is through with everything (run 151: 40 to 65 ms, once in
//! four frames), and the card starts from nothing after it.
//!
//! Most of it need not wait:
//! - a page that shows nothing now is used by nobody: it is bound at once;
//! - a page that is taken away can go later ([`LATE`]): with the first flush that
//!   finds the work done which was submitted before the queue came there;
//! - a page that was taken away and gets other memory before that waits for this
//!   work only. Most often it is done by then.
//!
//! What gets other memory with no unmap seen before it waits for everything, as
//! before, unless `readers` knows that nobody reads the page.

use super::*;

/// The addresses of the ordered binds of the next flush.
static ORDERED_NOW: Mutex<Vec<(Arc<Region>, usize, usize)>> = Mutex::new(Vec::new());

/// Pages the title took away, still bound for work up to `value`.
struct Unmap {
    region: Arc<Region>,
    start: usize,
    end: usize,
    value: u64,
}

static LATE: Mutex<Vec<Unmap>> = Mutex::new(Vec::new());

/// Since the start: pieces unmapped late, pieces bound behind the last use of
/// their pages, pieces bound behind everything, pieces bound over nothing. Last those
/// behind everything that replace a page in VRAM (`hot`).
pub(crate) static WORK: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Since the start, binds that wait for work: with an exchange of pages the card
/// owns, for everything as the switches are off, as a page gets other memory, as
/// one does that was taken away before.
pub(crate) static WAITS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn lock<T>(what: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    what.lock().unwrap_or_else(|p| p.into_inner())
}

pub(super) fn note(binds: &[Bind]) {
    lock(&ORDERED_NOW).extend(binds.iter().map(|b| (b.region.clone(), b.start, b.end)));
}

pub(super) fn ordered_now() -> Vec<(Arc<Region>, usize, usize)> {
    std::mem::take(&mut *lock(&ORDERED_NOW))
}

pub(super) fn any_late() -> bool {
    !lock(&LATE).is_empty()
}

/// The pages no work can use any more: to be unbound now.
pub(super) fn due(done: u64) -> Vec<Bind> {
    let mut late = lock(&LATE);
    let (go, stay) = std::mem::take(&mut *late).into_iter().partition(|u| u.value <= done);
    *late = stay;
    let go: Vec<Unmap> = go;
    go.into_iter().map(|u| Bind { region: u.region, start: u.start, end: u.end, target: None, unordered: false }).collect()
}

/// They go with a later flush: no work uses them.
pub(super) fn again(unbinds: Vec<Bind>) {
    lock(&LATE).extend(unbinds.into_iter().map(|b| Unmap { region: b.region, start: b.start, end: b.end, value: 0 }));
}

/// Pages that were to be unbound and now get something newer.
pub(super) struct Taken {
    region: Arc<Region>,
    start: usize,
    end: usize,
    pub(super) value: u64,
}

/// The title binds `op`: what waits to be unbound there does not go any more.
pub(super) fn replaced(op: &Bind, taken: &mut Vec<Taken>) {
    let mut late = lock(&LATE);
    let mut at = 0;
    while at < late.len() {
        let u = &late[at];
        if !Arc::ptr_eq(&u.region, &op.region) || u.start >= op.end || op.start >= u.end {
            at += 1;
            continue;
        }
        let u = late.swap_remove(at);
        let (start, end) = (u.start.max(op.start), u.end.min(op.end));
        for (a, b) in [(u.start, start), (end, u.end)] {
            if a < b {
                late.push(Unmap { region: u.region.clone(), start: a, end: b, value: u.value });
            }
        }
        taken.push(Taken { region: u.region, start, end, value: u.value });
    }
}

/// The same for pages that stayed longer (`released`): no work uses them.
pub(super) fn was_kept(op: &Bind, taken: &mut Vec<Taken>) {
    taken.extend(released::replaced(op).into_iter().map(|(start, end)| Taken { region: op.region.clone(), start, end, value: 0 }));
}

/// For which work what gets the pages of `taken` has to wait. `read`: whether any
/// work can read pages of a region as they were.
pub(super) fn needed(taken: &[Taken], read: impl Fn(&Arc<Region>, usize, usize) -> bool) -> u64 {
    taken.iter().filter(|t| read(&t.region, t.start, t.end)).map(|t| t.value).max().unwrap_or(0)
}

/// The parts of `[start, end)` that `taken` does not have.
fn not_in(taken: &[Taken], region: &Arc<Region>, start: usize, end: usize) -> Vec<(usize, usize)> {
    not_in_if(taken, region, start, end, |_| true)
}

/// The same, of `taken` only what `counts`.
fn not_in_if(
    taken: &[Taken], region: &Arc<Region>, start: usize, end: usize, counts: impl Fn(&Taken) -> bool,
) -> Vec<(usize, usize)> {
    let mut left = vec![(start, end)];
    let there = |t: &&Taken| Arc::ptr_eq(&t.region, region) && t.start < end && start < t.end && counts(t);
    for t in taken.iter().filter(there) {
        left = left
            .into_iter()
            .flat_map(|(a, b)| [(a, b.min(t.start)), (a.max(t.end), b)])
            .filter(|&(a, b)| a < b)
            .collect();
    }
    left
}

/// The parts of `[start, end)` that no work can read now, by what they show
/// (`current`): nothing, or what was taken away before work that is `done`, or
/// anything when all submitted work is (`last`: its value).
pub(super) fn unused(
    current: &BTreeMap<usize, View>, taken: &[Taken], region: &Arc<Region>, start: usize, end: usize, (done, last): (u64, u64),
) -> Vec<(usize, usize)> {
    if last <= done {
        return vec![(start, end)];
    }
    let mut free = vec![(start, end)];
    for (from, old) in pieces_in(current, start, end).into_iter().filter(|(_, v)| v.section != 0) {
        for (a, b) in not_in_if(taken, region, from, old.end, |t| t.value <= done) {
            free = free.into_iter().flat_map(|(s, e)| [(s, e.min(a)), (s.max(b), e)]).filter(|&(s, e)| s < e).collect();
        }
    }
    free
}

/// The parts of `[start, end)` that `free`, in order, does not have.
pub(super) fn rest(free: &[(usize, usize)], start: usize, end: usize) -> Vec<(usize, usize)> {
    let mut at = start;
    let mut left = Vec::new();
    for &(from, to) in free.iter().chain(&[(end, end)]) {
        if at < from {
            left.push((at, from));
        }
        at = at.max(to);
    }
    left
}

/// The work after which nobody reads `[start, end)` as it is: what was taken away
/// has a value of its own, all else can be read up to the `last`.
pub(super) fn read_until(
    current: &BTreeMap<usize, View>, taken: &[Taken], region: &Arc<Region>, start: usize, end: usize, last: u64,
) -> u64 {
    let mut until = 0;
    for (from, old) in pieces_in(current, start, end).into_iter().filter(|(_, v)| v.section != 0) {
        let there = |t: &&Taken| Arc::ptr_eq(&t.region, region) && t.start < old.end && from < t.end;
        until = until.max(taken.iter().filter(there).map(|t| t.value.min(last)).max().unwrap_or(0));
        if !not_in(taken, region, from, old.end).is_empty() {
            return last;
        }
    }
    until
}

/// Takes the unmaps that can come later out of the binds of this flush. `last`:
/// the last work value handed out. `same`: a handle still names the section that
/// is bound under it. `read`: as in [`needed`]. Says for which work value the rest
/// has to wait, but for `taken`.
pub(super) fn plan(
    plans: &mut [(Arc<Region>, BTreeMap<usize, View>)],
    ordered: &[(Arc<Region>, usize, usize)],
    taken: &[Taken],
    last: u64,
    same: impl Fn(&Region, usize) -> bool,
    read: impl Fn(&Arc<Region>, usize, usize) -> bool,
) -> u64 {
    let mut need = 0;
    let mut late = Vec::new();
    for (region, start, end) in ordered {
        let Some((_, map)) = plans.iter_mut().find(|(r, _)| Arc::ptr_eq(r, region)) else { continue };
        let current = lock(&region.current);
        let pieces: Vec<(usize, View)> = pieces_in(map, *start, *end);
        for (at, view) in pieces {
            let shown: Vec<_> = pieces_in(&current, at, view.end).into_iter().filter(|(_, v)| v.section != 0).collect();
            if shown.is_empty() {
                WORK[3].fetch_add(1, Ordering::Relaxed);
                continue;
            }
            if view.section == 0 {
                remove_overlap_map(map, at, view.end);
                late.push(Unmap { region: region.clone(), start: at, end: view.end, value: last });
                WORK[0].fetch_add(1, Ordering::Relaxed);
                continue;
            }
            // What changes, but for what was taken away before.
            let all = shown
                .iter()
                .filter(|&&(from, old)| {
                    let offset = view.offset + (from - at) as u64;
                    old.section != view.section || old.offset != offset || !same(region, view.section)
                })
                .flat_map(|&(from, old)| not_in(taken, region, from, old.end))
                .any(|(from, to)| read(region, from, to));
            if all {
                need = last;
                WORK[4].fetch_add(u64::from(shown.iter().any(|(_, old)| old.section >> 63 != 0)), Ordering::Relaxed);
                static SAID: AtomicU64 = AtomicU64::new(0);
                let n = SAID.fetch_add(1, Ordering::Relaxed);
                if n < 40 || n.is_multiple_of(4096) {
                    let (from, old) = shown[0];
                    eprintln!(
                        "oldwolf mapped over | n={n} at={at:#x} pages={} pieces_there={} had={:#x}+{:#x} gets={:#x}+{:#x} taken_away_before={}",
                        (view.end - at) / SPARSE_PAGE, shown.len(), old.section, old.offset,
                        view.section, view.offset + (from - at) as u64, taken.len(),
                    );
                }
            }
            WORK[1 + usize::from(all)].fetch_add(1, Ordering::Relaxed);
        }
    }
    lock(&LATE).append(&mut late);
    need
}

/// Takes the unmaps that are left out of the binds of this flush (`UNMAPS_LATER`):
/// those the title made on the processor, and those the queue beside could not take
/// yet. A bind of the main queue for them alone holds the card until all is done
/// that was sent before (run 1835: 0.13 to 0.31 such binds in each frame). `can`:
/// what need not go now. `last`: as in [`plan`].
pub(super) fn later(
    plans: &mut [(Arc<Region>, BTreeMap<usize, View>)], last: u64, can: impl Fn(&Arc<Region>, usize, usize) -> bool,
) -> usize {
    let mut late = Vec::new();
    let mut count = 0;
    for (region, map) in plans {
        let gone: Vec<(usize, usize)> =
            map.iter().filter(|&(&at, v)| v.section == 0 && can(region, at, v.end)).map(|(&at, v)| (at, v.end)).collect();
        count += gone.len();
        for (start, end) in gone {
            map.remove(&start);
            // What shows nothing stays as it is.
            let shown = pieces_in(&lock(&region.current), start, end);
            late.extend(shown.into_iter().filter(|(_, v)| v.section != 0).map(|(start, v)| Unmap {
                region: region.clone(), start, end: v.end, value: last,
            }));
        }
    }
    lock(&LATE).append(&mut late);
    count
}

/// The views of `map` in `[start, end)`, cut to it.
fn pieces_in(map: &BTreeMap<usize, View>, start: usize, end: usize) -> Vec<(usize, View)> {
    let mut found: Vec<_> = map
        .range(..end)
        .rev()
        .take_while(|(_, v)| v.end > start)
        .map(|(&at, v)| {
            let from = at.max(start);
            (from, View { end: v.end.min(end), section: v.section, offset: v.offset + (from - at) as u64 })
        })
        .collect();
    found.reverse();
    found
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    const P: usize = SPARSE_PAGE;

    std::thread_local! {
        /// Whether [`flush`] puts off the unmaps that are left as well.
        static LEFT_LATER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    pub(in super::super) fn region() -> Arc<Region> {
        Arc::new(Region {
            base: 0,
            end: 64 * P,
            buffer: OnceLock::new(),
            held: Mutex::default(),
            current: Mutex::default(),
            pieces: Mutex::default(),
            broken: AtomicBool::new(false),
            bound: AtomicBool::new(false),
            residency: AtomicBool::new(false),
            area: OnceLock::new(),
            marks: readers::Marks::default(),
            given: readers::Pages::default(),
            given_stamps: readers::Stamps::default(),
            given_known_stamps: readers::Stamps::default(),
        })
    }

    fn view(end: usize, section: usize, page: usize) -> View {
        View { end: end * P, section, offset: (page * P) as u64 }
    }

    /// One flush: ordered binds `(start, end, target)`; what is left of them, and
    /// the work value they wait for.
    fn flush(
        region: &Arc<Region>, ops: &[(usize, usize, Option<(usize, usize)>)], last: u64, done: u64,
    ) -> (Vec<(usize, usize, usize)>, u64) {
        flush_by(region, ops, last, done, |_, _, _| true)
    }

    /// The same where `read` says which pages any work can read.
    fn flush_by(
        region: &Arc<Region>, ops: &[(usize, usize, Option<(usize, usize)>)], last: u64, done: u64,
        read: impl Fn(&Arc<Region>, usize, usize) -> bool + Copy,
    ) -> (Vec<(usize, usize, usize)>, u64) {
        let bind = |&(start, end, target): &(usize, usize, Option<(usize, usize)>)| Bind {
            region: region.clone(),
            start: start * P,
            end: end * P,
            target: target.map(|(s, page)| (s, (page * P) as u64)),
            unordered: false,
        };
        let ops: Vec<Bind> = ops.iter().map(bind).collect();
        let ordered: Vec<_> = ops.iter().map(|b| (b.region.clone(), b.start, b.end)).collect();
        let mut due = due(done);
        let mut taken = Vec::new();
        ops.iter().for_each(|op| replaced(op, &mut taken));
        if LEFT_LATER.get() {
            // The queue beside has what no bind of this flush touches.
            let (stay, go): (Vec<_>, Vec<_>) = due.into_iter().partition(|u| ops.iter().any(|op| op.meets(u)));
            due = stay;
            let mut current = lock(&region.current);
            for u in go {
                remove_overlap_map(&mut current, u.start, u.end);
            }
        }
        let mut map = BTreeMap::new();
        for op in due.into_iter().chain(ops) {
            remove_overlap_map(&mut map, op.start, op.end);
            let (section, offset) = op.target.unwrap_or((0, 0));
            map.insert(op.start, View { end: op.end, section, offset });
        }
        let mut plans = vec![(region.clone(), map)];
        let need = needed(&taken, read).max(plan(&mut plans, &ordered, &taken, last, |_, _| true, read));
        if LEFT_LATER.get() {
            later(&mut plans, last, |_, _, _| true);
        }
        let map = plans.remove(0).1;
        let mut current = lock(&region.current);
        for (&at, &v) in &map {
            remove_overlap_map(&mut current, at, v.end);
            current.insert(at, v);
        }
        (map.iter().map(|(&at, v)| (at / P, v.end / P, v.section)).collect(), need)
    }

    #[test]
    fn a_page_waits_for_its_last_use_only() {
        let _serial = super::super::tests::SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        let region = region();
        lock(&region.current).insert(0, view(16, 0, 0));

        // Nothing is there: at once.
        assert_eq!(flush(&region, &[(0, 4, Some((7, 0)))], 10, 8), (vec![(0, 4, 7)], 0));
        // Taken away: not now, the work up to 11 may read it.
        assert_eq!(flush(&region, &[(1, 3, None)], 11, 9), (vec![], 0));
        assert!(any_late());
        // One of the two pages gets other memory: behind 11, not behind 14.
        assert_eq!(flush(&region, &[(1, 2, Some((8, 0)))], 14, 10), (vec![(1, 2, 8)], 11));
        // The other goes when 11 is done, with whatever comes next.
        assert_eq!(flush(&region, &[(8, 9, Some((9, 0)))], 15, 11), (vec![(2, 3, 0), (8, 9, 9)], 0));
        assert!(!any_late());
        // Other memory over what is still in use: behind everything.
        assert_eq!(flush(&region, &[(0, 1, Some((6, 0)))], 16, 12), (vec![(0, 1, 6)], 16));
        // The same memory again: nothing changes for the work.
        assert_eq!(flush(&region, &[(3, 4, Some((7, 3)))], 17, 12), (vec![(3, 4, 7)], 0));
        // Unmapped and mapped again in one go: only the end counts.
        assert_eq!(flush(&region, &[(3, 4, None), (3, 4, Some((7, 3)))], 18, 12), (vec![(3, 4, 7)], 0));
        assert_eq!(flush(&region, &[(3, 4, None), (3, 4, Some((7, 5)))], 19, 12), (vec![(3, 4, 7)], 19));
        // Half of what comes was taken away before, the other half not.
        assert_eq!(flush(&region, &[(0, 1, None)], 20, 12), (vec![], 0));
        assert_eq!(flush(&region, &[(0, 2, Some((5, 0)))], 25, 12), (vec![(0, 2, 5)], 25));
        assert!(!any_late());
    }

    /// Only pages that show nothing, or whose last work is done, are free for a new use.
    #[test]
    fn unused_is_what_no_work_can_read() {
        let region = region();
        let current = BTreeMap::from([(0, view(4, 1, 0)), (6 * P, view(8, 0, 0)), (10 * P, view(12, 2, 0))]);
        let gone = |start: usize, end: usize, value| Taken { region: region.clone(), start: start * P, end: end * P, value };
        let free = |taken: &[Taken], done| {
            unused(&current, taken, &region, 0, 16 * P, (done, 20)).iter().map(|&(a, b)| (a / P, b / P)).collect::<Vec<_>>()
        };
        assert_eq!(free(&[], 9), [(4, 10), (12, 16)]);
        assert_eq!(free(&[gone(1, 3, 9)], 9), [(1, 3), (4, 10), (12, 16)]);
        assert_eq!(free(&[gone(1, 3, 10)], 9), [(4, 10), (12, 16)]);
        assert_eq!(free(&[gone(2, 4, 5), gone(10, 12, 0)], 9), [(2, 16)]);
        assert_eq!((free(&[], 19), free(&[], 20)), (vec![(4, 10), (12, 16)], vec![(0, 16)]), "nothing runs");
        assert_eq!(rest(&[], 3, 9), [(3, 9)]);
        assert_eq!(rest(&[(3, 9)], 3, 9), []);
        assert_eq!(rest(&[(4, 5), (6, 8)], 3, 9), [(3, 4), (5, 6), (8, 9)]);
        assert_eq!(rest(&[(3, 5), (5, 6)], 3, 9), [(6, 9)]);
        // And until when the rest is read.
        let until = |taken: &[Taken], start: usize, end: usize| read_until(&current, taken, &region, start * P, end * P, 20);
        assert_eq!((until(&[], 4, 10), until(&[], 0, 1), until(&[], 5, 11)), (0, 20, 20));
        let all = [gone(0, 2, 7), gone(2, 4, 9), gone(10, 12, 3)];
        assert_eq!((until(&all, 0, 2), until(&all, 0, 16), until(&all[1..], 0, 16), until(&all[1..], 2, 16)), (7, 9, 20, 9));
    }

    /// The same with pages some of which a shader may read, some a copy for a
    /// while and some nobody: none changes under who reads it, and nothing waits
    /// for pages that nobody does.
    #[test]
    fn a_page_waits_only_for_who_reads_it() {
        let _serial = super::super::tests::SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        // A mark is about 2 MiB: pages 0..32 a shader reads.
        let region = region();
        region.marks.set(64 * P, 5 * P, 6 * P);
        let mut seed = 0x5851_F42D_4C95_7F2D_u64;
        let mut random = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        let shown = |page: usize| {
            pieces_in(&lock(&region.current), page * P, (page + 1) * P)
                .first()
                .filter(|(_, v)| v.section != 0)
                .map(|(_, v)| (v.section, v.offset as usize / P))
        };
        let mut wanted = [None::<(usize, usize)>; 64];
        let mut used = [0u64; 64];
        let mut copies: Vec<(u64, Vec<readers::InUse>)> = Vec::new();
        let (mut last, mut done, mut at_once, mut waited) = (0u64, 0u64, 0, 0);
        for _ in 0..6000 {
            last += 1 + random(3);
            for page in 0..32 {
                if wanted[page].is_some() {
                    used[page] = last;
                }
            }
            // A copy of a texture reads some of the others.
            if random(3) == 0 {
                let from = 32 + random(28) as usize;
                let to = from + 1 + random(4) as usize;
                if (from..to).all(|page| wanted[page].is_some()) {
                    let ((), holds) = readers::for_a_copy(|| readers::handed_out(&region, from * P + 256, to * P - 256));
                    used[from..to].fill(last);
                    copies.push((last, holds));
                }
            }
            done = (done + random(6)).clamp(last.saturating_sub(12), last);
            copies.retain(|(value, _)| *value > done);
            let start = random(60) as usize;
            let end = start + 1 + random(4) as usize;
            let target = (random(4) != 0).then(|| (1 + random(4) as usize, random(8) as usize));
            for page in start..end {
                wanted[page] = target.map(|(s, first)| (s, first + page - start));
            }
            let before: Vec<_> = (0..64).map(shown).collect();
            let (_, need) = flush_by(&region, &[(start, end, target)], last, done, |r, a, b| readers::may_read(r, a, b));
            let read = (start..end).any(|page| used[page] > done);
            for page in 0..64 {
                let now = shown(page);
                if now != before[page] && before[page].is_some() {
                    assert!(used[page] <= done.max(need), "page {page} changes under {} at {done}, behind {need}", used[page]);
                    at_once += u32::from(page >= 32 && used[page] <= done && need <= done);
                }
                if wanted[page].is_some() {
                    assert_eq!(now, wanted[page], "page {page}");
                }
            }
            if start >= 32 {
                assert!(read || need <= done, "behind {need} at {done} for pages nobody reads: {start}..{end}");
            }
            waited += u32::from(need > done);
        }
        assert!(at_once > 500 && waited > 500, "at once {at_once}, waited {waited}");
        drop(copies);
        flush(&region, &[(63, 64, None)], last, last);
        due(u64::MAX);
    }

    /// Random mappings against the plain rule: no page changes while work that was
    /// submitted when it showed something may still run, and all end as asked.
    #[test]
    fn no_page_changes_under_the_work_that_uses_it() {
        pages_change_after_their_work();
    }

    /// The same where unmaps the queue did not order are put off too: some of the
    /// title's come outside the order of a queue.
    #[test]
    fn unmaps_that_are_put_off_change_no_page_early() {
        LEFT_LATER.set(true);
        pages_change_after_their_work();
    }

    /// An unmap alone makes no bind, and goes when the work is done. What gets new
    /// memory before that does not lose it.
    #[test]
    fn an_unmap_alone_makes_no_bind() {
        let _serial = super::super::tests::SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        let region = region();
        lock(&region.current).insert(0, view(8, 3, 0));
        let nothing = |start, end| (region.clone(), BTreeMap::from([(start * P, view(end, 0, 0))]));
        let mut plans = vec![nothing(2, 12)];
        assert_eq!(later(&mut plans, 7, |_, _, _| false), 0);
        assert_eq!(plans[0].1.len(), 1, "what cannot wait stays");
        assert_eq!(later(&mut plans, 7, |_, _, _| true), 1);
        assert!(plans[0].1.is_empty());
        assert!(due(6).is_empty(), "work may still read it");
        let mut taken = Vec::new();
        let new = Bind { region: region.clone(), start: 4 * P, end: 5 * P, target: Some((9, 0)), unordered: true };
        replaced(&new, &mut taken);
        assert_eq!(taken.iter().map(|t| (t.start / P, t.end / P, t.value)).collect::<Vec<_>>(), [(4, 5, 7)]);
        let mut go: Vec<_> = due(7).iter().map(|b| (b.start / P, b.end / P)).collect();
        go.sort_unstable();
        assert_eq!(go, [(2, 4), (5, 8)], "pages 8 to 12 showed nothing");
        assert!(!any_late());
    }

    fn pages_change_after_their_work() {
        let _serial = super::super::tests::SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        let region = region();
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        let mut random = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        // What the title wants of each page, and until when work may use what it
        // showed: every work uses all pages the title has mapped when it is sent.
        let mut wanted = [None::<(usize, usize)>; 32];
        let mut used = [0u64; 32];
        let (mut last, mut done) = (0u64, 0u64);
        let shown = |page: usize| {
            pieces_in(&lock(&region.current), page * P, (page + 1) * P)
                .first()
                .filter(|(_, v)| v.section != 0)
                .map(|(_, v)| (v.section, v.offset as usize / P))
        };
        for _ in 0..4000 {
            last += 1 + random(3);
            for (page, used) in used.iter_mut().enumerate() {
                if wanted[page].is_some() {
                    *used = last;
                }
            }
            done = (done + random(6)).clamp(last.saturating_sub(12), last);
            let mut ops = Vec::new();
            for _ in 0..1 + random(3) {
                let start = random(32) as usize;
                let end = (start + 1 + random(6) as usize).min(32);
                let target = (random(3) != 0).then(|| (1 + random(4) as usize, random(8) as usize));
                for page in start..end {
                    wanted[page] = target.map(|(s, first)| (s, first + page - start));
                }
                ops.push((start, end, target));
            }
            let before: Vec<_> = (0..32).map(shown).collect();
            let (_, need) = flush(&region, &ops, last, done);
            for page in 0..32 {
                let now = shown(page);
                if now != before[page] && before[page].is_some() {
                    assert!(used[page] <= done.max(need), "page {page} changes under {} at {done}, behind {need}", used[page]);
                }
                if wanted[page].is_some() {
                    assert_eq!(now, wanted[page], "page {page}");
                }
            }
        }
        flush(&region, &[(40, 41, None)], last, last);
        for (page, wanted) in wanted.iter().enumerate() {
            assert_eq!(shown(page), *wanted, "page {page} in the end");
        }
        due(u64::MAX);
    }
}
