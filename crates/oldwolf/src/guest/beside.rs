//! Released pages are unbound on a queue beside (`RELEASED_BESIDE`), and pages that
//! get memory where nothing was are bound there (`NEW_PAGES_BESIDE`).
//!
//! Every submit waits for the last bind made before it, whatever it touches, and
//! the card stands meanwhile: 1 to 2.5 ms for each bind and 0.03 ms for each
//! piece in all runs measured, some 10 ms of a heavy frame in the city. A large
//! part of the pieces only takes away pages that no work uses any more
//! (`after_use`, `released`): no submit has to see that done.
//!
//! So those go to another queue of the card, one bind at a time, and no submit
//! waits for it. What it lets go of is freed when it is done.
//!
//! A bind of the main queue does more than take its time: it stands behind all
//! work submitted before it, whether it waits for some of it or not (9 to 21 ms
//! from the call to the signal in runs 1760 and 1761, for binds of 2 to 5 ms). So
//! the card runs dry in front of each. New pages need none of that, no work before
//! them reads them. Beside, they are bound while the card goes on, and the submits
//! after them wait for that.
//!
//! No bind waits on the card for one of the other queue. The first card test did
//! that and read wrong pages (19 of some 8,000 with new pages here, all when the
//! main queue had binds of its own on the way): it looks as if the driver holds a
//! page table change behind the work of its own queue, but not behind the wait. So
//! two binds of one page never stand on both queues at a time:
//! - a page that a bind of the main queue has, which is not done, stays there;
//! - for a page that a bind of this queue has, which is not done, the thread waits
//!   before it gives the main queue the next one. That is short: nothing here waits
//!   for work.
//!
//! A run froze (154) as another thread bound on this queue while the main one
//! already waited for the value: the driver did not come back from either call. So
//! here, always: one thread at a time (the submit lock), and nothing on the card
//! waits for a value that the driver has not been given before.

use ash::vk;

use super::*;

/// Pages of a bind of this queue that may not be done.
struct Open {
    value: u64,
    region: Arc<Region>,
    start: usize,
    end: usize,
}

struct Beside {
    device: vk::Device,
    semaphore: vk::Semaphore,
    can: bool,
    last: u64,
    open: Vec<Open>,
    /// The last bind that takes released pages away, and the last of new pages.
    release: u64,
    last_release_at: Option<std::time::Instant>,
    new: u64,
    /// What binds of the main queue have that may not be done, while [`TRACKS`];
    /// `since`: its last bind before that.
    main: Vec<Open>,
    since: u64,
}

/// Whether `main` is kept.
static TRACKS: AtomicBool = AtomicBool::new(false);

/// There may be a bind of new pages that is not done.
static NEW_OPEN: AtomicBool = AtomicBool::new(false);

/// Released pages that go in one bind while new ones may stand behind it.
const MOST_WITH_NEW: usize = 64;
/// Raw pending unbinds that override the 50 ms pacing interval so unmapped
/// pages never accumulate without bound (`BESIDE_RELEASE_BATCH`).
const RELEASE_HIGH_WATER: usize = 2048;
/// Pacing interval between released-page unbinds on the beside queue
/// (`BESIDE_RELEASE_BATCH`).
const RELEASE_MAX_WAIT: std::time::Duration = std::time::Duration::from_millis(50);

fn defer_release(count: usize, last_release_at: Option<std::time::Instant>, now: std::time::Instant) -> bool {
    count < RELEASE_HIGH_WATER
        && last_release_at.is_some_and(|at| now.saturating_duration_since(at) < RELEASE_MAX_WAIT)
}

/// Splits coalesced `(region, runs)` so at most `cap` coalesced sparse-bind runs
/// go into this call; any remaining runs are converted back to `Bind`s for
/// `after_use::again`.
fn cap_coalesced_runs(
    mut region_runs: Vec<(Arc<Region>, Vec<(usize, View)>)>,
    cap: usize,
) -> (Vec<(Arc<Region>, Vec<(usize, View)>)>, Vec<Bind>) {
    let mut kept = Vec::with_capacity(region_runs.len());
    let mut overflow = Vec::new();
    let mut budget = cap;
    for (region, mut runs) in region_runs.drain(..) {
        if budget == 0 {
            for (start, view) in runs {
                overflow.push(Bind { region: region.clone(), start, end: view.end, target: None, unordered: false });
            }
            continue;
        }
        if runs.len() > budget {
            let rest = runs.split_off(budget);
            for (start, view) in rest {
                overflow.push(Bind { region: region.clone(), start, end: view.end, target: None, unordered: false });
            }
        }
        budget -= runs.len();
        if !runs.is_empty() {
            kept.push((region, runs));
        }
    }
    (kept, overflow)
}

static BESIDE: Mutex<Option<Beside>> = Mutex::new(None);

/// Since the start: binds of this queue, their pieces, ns of our calls; binds of
/// the main queue that waited for one; pieces put off, as one was still on its way.
pub(crate) static WORK: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Since the start: binds of new pages here, their pieces, ns of our calls; pieces
/// left to the main queue, as it had a bind of them; submits that waited for one.
pub(crate) static NEW: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

fn lock() -> std::sync::MutexGuard<'static, Option<Beside>> {
    BESIDE.lock().unwrap_or_else(|p| p.into_inner())
}

/// Whether the beside-queue sparse-bind lock is held right now (non-blocking).
pub(super) fn taken() -> bool {
    matches!(BESIDE.try_lock(), Err(std::sync::TryLockError::WouldBlock))
}

/// The value of the last bind that has a page of `touched`.
fn needs(open: &[Open], touched: &[(Arc<Region>, usize, usize)]) -> Option<u64> {
    open.iter()
        .filter(|o| touched.iter().any(|(region, start, end)| Arc::ptr_eq(region, &o.region) && *start < o.end && o.start < *end))
        .map(|o| o.value)
        .max()
}

/// The binds of `unbinds` that can go beside, taken out of it: none of `binds`
/// has a page of them, and `can` says yes to all of it.
fn apart<'a>(
    unbinds: &mut Vec<Bind>, binds: impl Iterator<Item = &'a Bind> + Clone, can: impl Fn(&Bind) -> bool,
) -> Vec<Bind> {
    let free = |u: &Bind| !binds.clone().any(|b| Arc::ptr_eq(&b.region, &u.region) && b.start < u.end && u.start < b.end);
    let (go, stay) = std::mem::take(unbinds).into_iter().partition(|u| free(u) && can(u));
    *unbinds = stay;
    go
}

/// Whether `switch` is on and the device has such a queue.
fn is_on(gpu: &Gpu, switch: crate::live::Id) -> bool {
    if !crate::live::on(switch) {
        return false;
    }
    let null = crate::live::on(crate::live::Id::CoreNullPages);
    let Some((_, family)) = gpu.lanes.filter(|_| null) else {
        // Run 1767 measured both switches while neither did anything, and nothing said so.
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            eprintln!("oldwolf binds beside | the switch is on and does NOTHING: CORE_NULL_PAGES={null} second_queue={}", gpu.lanes.is_some());
        }
        return false;
    };
    let device = gpu.device.handle();
    let mut beside = lock();
    if let Some(it) = beside.as_ref().filter(|it| it.device == device) {
        return it.can;
    }
    // SAFETY: a query of the device's own families.
    let families = unsafe { gpu.instance.get_physical_device_queue_family_properties(gpu.physical) };
    let can = families.get(family as usize).is_some_and(|f| f.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING));
    let semaphore = timeline(gpu);
    eprintln!("oldwolf binds beside | queue family={family} can={}", can && semaphore.is_some());
    *beside = Some(Beside {
        device, semaphore: semaphore.unwrap_or_default(), can: can && semaphore.is_some(), last: 0, open: Vec::new(),
        release: 0, last_release_at: None, new: 0, main: Vec::new(), since: 0,
    });
    can && semaphore.is_some()
}

/// A region whose pages can be bound on either queue.
fn fits(region: &Region) -> bool {
    region.buffer.get().is_some()
        && region.bound.load(Ordering::Acquire)
        && region.residency.load(Ordering::Acquire)
        && !region.broken.load(Ordering::Acquire)
}

/// Takes out of `unbinds` what [`send`] gets once the binds of this flush are made.
pub(super) fn take(gpu: &Gpu, unbinds: &mut Vec<Bind>, own: &[Bind], ops: &[Bind]) -> Vec<Bind> {
    track(gpu);
    if unbinds.is_empty() || !is_on(gpu, crate::live::Id::ReleasedBeside) {
        return Vec::new();
    }
    apart(unbinds, own.iter().chain(ops), |u| {
        fits(&u.region) && !hot::has_slot(&u.region, u.start, u.end) && !main_has(gpu, &u.region, u.start, u.end)
    })
}

/// Puts off the unmaps left in `plans` ([`after_use::later`]) that this queue can make
/// some frames on. A page with a copy in card memory has its own order (`hot`).
pub(super) fn unmaps_later(gpu: &Gpu, plans: &mut [(Arc<Region>, BTreeMap<usize, View>)]) -> bool {
    if !crate::live::on(crate::live::Id::UnmapsLater) || !is_on(gpu, crate::live::Id::ReleasedBeside) {
        return false;
    }
    let last = last_work(gpu).map_or(0, |(_, value)| value);
    let put_off = after_use::later(plans, last, |region, start, end| fits(region) && !hot::has_slot(region, start, end));
    OFFLOAD[9].fetch_add(put_off as u64, Ordering::Relaxed);
    put_off != 0
}

/// Keeps count of the binds of the main queue, or stops it.
fn track(gpu: &Gpu) {
    use crate::live::Id::{NewPagesBeside, ReleasedBeside};
    if !is_on(gpu, NewPagesBeside) && !is_on(gpu, ReleasedBeside) {
        TRACKS.store(false, Ordering::Release);
        return;
    }
    if !TRACKS.swap(true, Ordering::AcqRel)
        && let Some(it) = lock().as_mut()
    {
        it.main.clear();
        it.since = BIND_VALUE.load(Ordering::Acquire);
    }
}

/// Whether a bind of the main queue that is not done can have a page of `[start, end)`.
fn main_has(gpu: &Gpu, region: &Arc<Region>, start: usize, end: usize) -> bool {
    lock().as_mut().filter(|it| it.device == gpu.device.handle()).is_none_or(|it| it.main_has(gpu, region, start, end))
}

impl Beside {
    fn main_has(&mut self, gpu: &Gpu, region: &Arc<Region>, start: usize, end: usize) -> bool {
        let Some(semaphore) = bind_semaphore(gpu) else { return true };
        let done = counter(gpu, semaphore);
        self.main.retain(|o| o.value > done);
        self.since > done || needs(&self.main, &[(region.clone(), start, end)]).is_some()
    }
}

/// Why pieces stay with the bind of the main queue.
pub(crate) const WHY: [&str; 7] = ["unbinds", "exchange", "read_before", "main_has", "card_owns", "region", "import"];
/// Since the start, with `NEW_PAGES_BESIDE`: pieces that stay, by [`WHY`]; binds of
/// the main queue that are there for that alone; all of them, and those with more than one reason.
pub(crate) static STAYS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
pub(crate) static ALONE: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
pub(crate) static MAIN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A bind of the main queue went, with pieces for the reasons in `why` (bits of [`WHY`]).
fn count_main(why: u8) {
    if why == 0 {
        return;
    }
    MAIN[0].fetch_add(1, Ordering::Relaxed);
    match why.count_ones() {
        1 => &ALONE[why.trailing_zeros() as usize],
        _ => &MAIN[1],
    }
    .fetch_add(1, Ordering::Relaxed);
}

/// Offload & 3a reader diagnostic counters since the start:
/// 0: card_owns binds moved to beside (`BESIDE_MAIN_OFFLOAD >= 1`)
/// 1: card_owns pieces moved to beside
/// 2: card_owns pieces kept on main due to active `own::exchange` or `HOT_VRAM_OWN`
/// 3: card_owns pieces eligible for beside but kept on main because `BESIDE_MAIN_OFFLOAD == 0`
/// 4: unordered `read_before` pages with a real reader (known-len stamp / copy / hot / buffer / non-texture)
/// 5: unordered `read_before` pages hit ONLY by a `NO_LENGTH` 16 MiB root stamp
/// 6: unordered `read_before` pages with no reader at all (`nobody`)
/// 7: flushes with unordered `read_before` pages where `real_reader == 0`
/// 8: `send_new` runs expanded into an existing contiguous same-section neighbour (`BIND_JOIN_ZEROS`)
/// 9: unmaps put off (`UNMAPS_LATER`)
pub(crate) static OFFLOAD: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// Pages for [`send_new`], with the memory each gets and whether the section
/// handle already named this exact import in `region.held` (safe for `joined`).
#[derive(Default)]
pub(super) struct News {
    /// What stays, as bits of [`WHY`].
    why: u8,
    pages: Vec<(Arc<Region>, usize, View, vk::DeviceMemory, bool)>,
    /// Imports whose handle another section has now.
    released: Vec<Arc<Buffer>>,
}

/// Since the start, waits of [`wait_for_readers`]: how many, their ns, the longest,
/// those for all submitted work, those given up.
pub(crate) static READERS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// With `READ_PAGES_BESIDE`: waits until nobody reads the pages of `plans` as they
/// are, so that [`take_new`] can have them all. The wait is here and not on the card:
/// the first card test showed that this queue's page table changes do not stand behind
/// a wait for the other one. The next submit needs these pages, so it could begin no
/// sooner in any case; what the card is spared is the bind of the main queue.
///
/// The work waited for has been submitted, and waits for nothing that this thread has
/// yet to give. Should it hang all the same, the bind goes the old way.
pub(super) fn wait_for_readers(gpu: &Gpu, plans: &[(Arc<Region>, BTreeMap<usize, View>)], taken: &[after_use::Taken]) {
    use crate::live::Id::{NewPagesBeside, ReadPagesBeside};
    const PATIENCE: u64 = 250_000_000;
    static GAVE_UP: AtomicU64 = AtomicU64::new(0);
    if !crate::live::on(ReadPagesBeside) || GAVE_UP.load(Ordering::Relaxed) >= 3 || !is_on(gpu, NewPagesBeside)
        || behind_aside(gpu).is_some()
    {
        return;
    }
    let Some((semaphore, last)) = last_work(gpu) else { return };
    let mut until = 0;
    for (region, map) in plans.iter().filter(|(region, _)| fits(region)) {
        let current = region.current.lock().unwrap_or_else(|p| p.into_inner());
        for (start, view) in coalesce(map) {
            if view.section != 0 && view.section >> 63 == 0 {
                until = until.max(after_use::read_until(&current, taken, region, start, view.end, last));
            }
        }
    }
    if until <= work_counter(gpu) {
        return;
    }
    let at = std::time::Instant::now();
    let (semaphores, values) = ([semaphore], [until]);
    let info = vk::SemaphoreWaitInfo::default().semaphores(&semaphores).values(&values);
    // SAFETY: our own timeline; the driver has the work that signals the value.
    let result = unsafe { gpu.device.wait_semaphores(&info, PATIENCE) };
    let ns = at.elapsed().as_nanos() as u64;
    READERS[0].fetch_add(1, Ordering::Relaxed);
    READERS[1].fetch_add(ns, Ordering::Relaxed);
    READERS[2].fetch_max(ns, Ordering::Relaxed);
    READERS[3].fetch_add(u64::from(until == last), Ordering::Relaxed);
    if let Err(error) = result {
        READERS[4].fetch_add(1, Ordering::Relaxed);
        let n = GAVE_UP.fetch_add(1, Ordering::Relaxed) + 1;
        eprintln!("oldwolf binds beside | work {until} (last {last}) is not done after {:.0} ms: {error:?}, {n} of 3 before READ_PAGES_BESIDE stops", ns as f64 / 1e6);
    }
}

/// Takes the pages out of `plans` that no work can read as they are. `taken`: what
/// the title took away before (`after_use`). `by_page`: also those that running work
/// could read, but of which we know that none does (`readers`). `unordered_ranges`:
/// ranges queued directly by `view_mapped` (outside `in_order`), used to classify
/// `read_before` pages into `real_reader` vs `only_16m_stamp` vs `nobody`.
/// `own_exchange`: `hot::own::has_after()` is active, so host rebinds must stay on
/// main behind the VRAM->host copy semaphore.
pub(super) fn take_new(
    gpu: &Arc<Gpu>, plans: &mut Vec<(Arc<Region>, BTreeMap<usize, View>)>, taken: &[after_use::Taken],
    sections: &HashMap<usize, Arc<Section>>, by_page: bool,
    unordered_ranges: &[(Arc<Region>, usize, usize)], own_exchange: bool,
) -> News {
    let mut news = News::default();
    if !is_on(gpu, crate::live::Id::NewPagesBeside) {
        return news;
    }
    let offload_card_owns = crate::live::int(crate::live::Id::BesideMainOffload) >= 1;
    // `last` first: work that comes between the two looks is not done.
    let last = last_work(gpu).map_or(0, |(_, value)| value);
    let done = work_counter(gpu);
    let done_frame = completed_frame(done);
    // Whether a page stays that running work may read.
    let mut read = false;
    let mut moved_card_owns_any = false;
    let mut unord_rest_any = false;
    let mut unord_real_any = false;
    let mut stays = |why: usize| {
        STAYS[why].fetch_add(1, Ordering::Relaxed);
        news.why |= 1 << why;
    };
    for (region, map) in plans.iter_mut() {
        if !fits(region) {
            stays(5);
            continue;
        }
        let mut go: Vec<(usize, View, bool)> = Vec::new();
        for (start, view) in coalesce(map) {
            // A page the card owns has its own order (`hot`).
            if view.section == 0 || view.section >> 63 != 0 {
                stays(usize::from(view.section != 0));
                continue;
            }
            let current = region.current.lock().unwrap_or_else(|p| p.into_inner());
            let mut free = after_use::unused(&current, taken, region, start, view.end, (done, last));
            drop(current);
            let rest = after_use::rest(&free, start, view.end);
            if !rest.is_empty() {
                // Classify unordered `XMemMapPhysicalPages` remaps when `last > done`:
                // count `real_reader` vs `only_16m_stamp` vs `nobody` before any 3a offload.
                if !unordered_ranges.is_empty() && last > done {
                    for &(ra, rb) in &rest {
                        for (ur, us, ue) in unordered_ranges {
                            if Arc::ptr_eq(ur, region) {
                                let (a, b) = (ra.max(*us), rb.min(*ue));
                                if a < b {
                                    unord_rest_any = true;
                                    let [nobody, only_16m, real] =
                                        readers::classify_unordered(region, a, b, done, done_frame);
                                    OFFLOAD[4].fetch_add(real, Ordering::Relaxed);
                                    OFFLOAD[5].fetch_add(only_16m, Ordering::Relaxed);
                                    OFFLOAD[6].fetch_add(nobody, Ordering::Relaxed);
                                    if real != 0 {
                                        unord_real_any = true;
                                    }
                                }
                            }
                        }
                    }
                }
                let unread = readers::unread(region, &rest, done, done_frame);
                let size = |parts: &[(usize, usize)]| parts.iter().map(|(from, end)| end - from).sum::<usize>();
                let all = size(&unread) == size(&rest);
                read |= !all;
                if by_page {
                    free.extend(unread);
                    free.sort_unstable();
                }
                if !by_page || !all {
                    stays(2);
                }
            }
            for (from, end) in free {
                if main_has(gpu, region, from, end) {
                    NEW[3].fetch_add(1, Ordering::Relaxed);
                    stays(3);
                } else if hot::has_slot(region, from, end) {
                    if own_exchange || hot::has_own(region, from, end) {
                        OFFLOAD[2].fetch_add(1, Ordering::Relaxed);
                        stays(4);
                    } else if offload_card_owns {
                        go.push((from, View { end, section: view.section, offset: view.offset + (from - start) as u64 }, true));
                    } else {
                        OFFLOAD[3].fetch_add(1, Ordering::Relaxed);
                        stays(4);
                    }
                } else {
                    go.push((from, View { end, section: view.section, offset: view.offset + (from - start) as u64 }, false));
                }
            }
        }
        for (start, view, from_card_owns) in go {
            let Some(section) = sections.get(&view.section).filter(|s| view.offset + (view.end - start) as u64 <= s.size) else {
                stays(6);
                continue;
            };
            // What fails here fails again with the binds of the main queue, which know what to do.
            let Ok(import) = section_buffer(gpu, view.section, section) else {
                stays(6);
                continue;
            };
            let memory = import.device_memory();
            let mut held = region.held.lock().unwrap_or_else(|p| p.into_inner());
            let mut known = false;
            if let Some(old) = held.insert(view.section, import.clone()) {
                known = Arc::ptr_eq(&old, &import);
                if !known {
                    news.released.push(old);
                }
            }
            drop(held);
            remove_overlap_map(map, start, view.end);
            news.pages.push((region.clone(), start, view, memory, known));
            if from_card_owns {
                OFFLOAD[1].fetch_add(1, Ordering::Relaxed);
                moved_card_owns_any = true;
            }
        }
    }
    if moved_card_owns_any {
        OFFLOAD[0].fetch_add(1, Ordering::Relaxed);
    }
    if unord_rest_any && !unord_real_any {
        OFFLOAD[7].fetch_add(1, Ordering::Relaxed);
    }
    if news.why == 1 << 2 && !read {
        readers::UNREAD[6].fetch_add(1, Ordering::Relaxed);
    }
    plans.retain(|(_, map)| !map.is_empty());
    news
}

/// A bind of the main queue went, with `touched`; `news` is what was left out of it.
pub(super) fn main_bound(gpu: &Gpu, value: u64, touched: &[(Arc<Region>, usize, usize)], news: &News) {
    count_main(news.why);
    if !TRACKS.load(Ordering::Acquire) {
        return;
    }
    let mut beside = lock();
    let Some(it) = beside.as_mut().filter(|it| it.device == gpu.device.handle()) else { return };
    it.main.extend(touched.iter().map(|(region, start, end)| Open { value, region: region.clone(), start: *start, end: *end }));
}

/// What every submit has to wait for: the last bind of new pages, if it is not done.
pub(crate) fn new_pages(gpu: &Gpu) -> Option<(vk::Semaphore, u64)> {
    if !NEW_OPEN.load(Ordering::Acquire) {
        return None;
    }
    let beside = lock();
    let it = beside.as_ref().filter(|it| it.device == gpu.device.handle())?;
    if counter(gpu, it.semaphore) >= it.new {
        NEW_OPEN.store(false, Ordering::Release);
        return None;
    }
    NEW[4].fetch_add(1, Ordering::Relaxed);
    Some((it.semaphore, it.new))
}

/// Binds the pages [`take_new`] gave, after the bind of the main queue of the same
/// flush. Under the submit lock.
pub(super) fn send_new(gpu: &Arc<Gpu>, news: News) {
    let News { pages, mut released, .. } = news;
    if pages.is_empty() {
        return;
    }
    let mut beside = lock();
    let Some((it, (queue, _))) = beside.as_mut().filter(|it| it.device == gpu.device.handle()).zip(gpu.lanes) else {
        // `take_new` found the queue: only a new device could come here.
        pages.iter().for_each(|(region, ..)| region.break_up());
        return;
    };
    let done = counter(gpu, it.semaphore);
    it.open.retain(|o| o.value > done);
    let after: Vec<(vk::Semaphore, u64)> = (it.last > done).then_some((it.semaphore, it.last)).into_iter().collect();
    let join_beside = crate::live::on(crate::live::Id::BindJoined) && crate::live::on(crate::live::Id::BindJoinZeros);
    let mut grouped: Vec<(Arc<Region>, Vec<(usize, View, vk::DeviceMemory, bool)>)> = Vec::new();
    for (region, start, view, memory, known) in pages {
        if grouped.last().is_none_or(|(last, _)| !Arc::ptr_eq(last, &region)) {
            grouped.push((region, Vec::new()));
        }
        grouped.last_mut().expect("just pushed").1.push((start, view, memory, known));
    }
    let mut lists: Vec<(vk::Buffer, Vec<vk::SparseMemoryBind>)> = Vec::new();
    let mut regions: Vec<(Arc<Region>, Vec<(usize, View)>, Vec<(usize, View)>)> = Vec::new();
    let mut touched: Vec<(Arc<Region>, usize, usize)> = Vec::new();
    let mut joined_runs = 0u64;
    for (region, entries) in grouped {
        let Some(buffer) = region.buffer.get() else { continue };
        let mut binds = Vec::with_capacity(entries.len());
        let mut applied = Vec::with_capacity(entries.len());
        let mut shown: Vec<(usize, View)> = Vec::with_capacity(entries.len());
        for (n, &(start, view, memory, known)) in entries.iter().enumerate() {
            applied.push((start, view));
            let (bind_start, bind_view) = if join_beside && known {
                let from = shown.last().map_or(0, |(_, prev)| prev.end);
                let to = entries.get(n + 1).map_or(usize::MAX, |next| next.0);
                let wide = joined(&region.current.lock().unwrap_or_else(|p| p.into_inner()), start, view, from, to);
                if (wide.0 != start || wide.1.end != view.end) && !it.main_has(gpu, &region, wide.0, wide.1.end) {
                    joined_runs += 1;
                    wide
                } else {
                    (start, view)
                }
            } else {
                (start, view)
            };
            binds.push(vk::SparseMemoryBind {
                resource_offset: (bind_start - region.base) as u64,
                size: (bind_view.end - bind_start) as u64,
                memory,
                memory_offset: bind_view.offset,
                flags: vk::SparseMemoryBindFlags::empty(),
            });
            shown.push((bind_start, bind_view));
            touched.push((region.clone(), bind_start, bind_view.end));
        }
        lists.push((buffer.handle, binds));
        regions.push((region, applied, shown));
    }
    if lists.is_empty() {
        return;
    }
    let pieces: usize = lists.iter().map(|(_, binds)| binds.len()).sum();
    let value = it.last + 1;
    let at = std::time::Instant::now();
    let made = bind_on(gpu, queue, &lists, &after, (it.semaphore, value));
    let elapsed_ns = at.elapsed().as_nanos() as u64;
    NEW[2].fetch_add(elapsed_ns, Ordering::Relaxed);
    if let Err(error) = made {
        it.can = false;
        let sem = it.semaphore;
        let region_count = regions.len();
        regions.iter().for_each(|(region, ..)| region.break_up());
        drop(beside);
        let _ = super::report_sparse_bind_error(gpu, "new pages beside: ", error, Some(sem), region_count, pieces, after.len(), elapsed_ns);
        return;
    }
    (it.last, it.new) = (value, value);
    NEW_OPEN.store(true, Ordering::Release);
    it.open.extend(touched.into_iter().map(|(region, start, end)| Open { value, region, start, end }));
    let semaphore = it.semaphore;
    drop(beside);
    if joined_runs != 0 {
        OFFLOAD[8].fetch_add(joined_runs, Ordering::Relaxed);
    }
    NEW[0].fetch_add(1, Ordering::Relaxed);
    NEW[1].fetch_add(pieces as u64, Ordering::Relaxed);
    BINDS.fetch_add(pieces as u64, Ordering::Relaxed);
    for (region, applied, shown) in regions {
        hot::applied(&region, &applied);
        now_shows(&region, shown, &mut released);
    }
    bind_clock::sent(1, gpu, (semaphore, value), after.into_iter(), at, pieces);
    if !released.is_empty() {
        HELD_RELEASED.fetch_add(released.len() as u64, Ordering::Relaxed);
        retire(gpu, Retiring { buffers: released, ..Retiring::default() });
    }
}

/// One call to the driver, for `queue` beside the main one.
fn bind_on(
    gpu: &Gpu, queue: vk::Queue, lists: &[(vk::Buffer, Vec<vk::SparseMemoryBind>)], after: &[(vk::Semaphore, u64)],
    signal: (vk::Semaphore, u64),
) -> std::result::Result<(), vk::Result> {
    let infos: Vec<vk::SparseBufferMemoryBindInfo> =
        lists.iter().map(|(buffer, binds)| vk::SparseBufferMemoryBindInfo::default().buffer(*buffer).binds(binds)).collect();
    let (waits, wait_values): (Vec<_>, Vec<_>) = after.iter().copied().unzip();
    let (signals, values) = ([signal.0], [signal.1]);
    let mut kind = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wait_values).signal_semaphore_values(&values);
    let info = [vk::BindSparseInfo::default()
        .wait_semaphores(&waits)
        .buffer_binds(&infos)
        .signal_semaphores(&signals)
        .push_next(&mut kind)];
    // SAFETY: the submit lock is held, under which alone this queue is used. The
    // regions and the memory they hold outlive the bind (`retire`).
    unsafe { gpu.device.queue_bind_sparse(queue, &info, vk::Fence::null()) }
}

fn counter(gpu: &Gpu, semaphore: vk::Semaphore) -> u64 {
    // SAFETY: a query of our own semaphore.
    unsafe { gpu.device.get_semaphore_counter_value(semaphore) }.unwrap_or(0)
}

/// Waits until no bind of this queue is on its way that has a page of `touched`,
/// which the main queue gets next. What is left to wait for after a second, for the card.
pub(super) fn before(gpu: &Gpu, touched: &[(Arc<Region>, usize, usize)]) -> Option<(vk::Semaphore, u64)> {
    let mut beside = lock();
    let it = beside.as_mut().filter(|it| it.device == gpu.device.handle() && !it.open.is_empty())?;
    let done = counter(gpu, it.semaphore);
    it.open.retain(|o| o.value > done);
    let value = needs(&it.open, touched)?;
    let semaphore = it.semaphore;
    drop(beside);
    WORK[3].fetch_add(1, Ordering::Relaxed);
    let (semaphores, values) = ([semaphore], [value]);
    let info = vk::SemaphoreWaitInfo::default().semaphores(&semaphores).values(&values);
    // SAFETY: our own timeline; the driver has the bind that signals the value.
    match unsafe { gpu.device.wait_semaphores(&info, 1_000_000_000) } {
        Ok(()) => None,
        Err(error) => {
            eprintln!("oldwolf binds beside | bind {value} is not done: {error:?}");
            Some((semaphore, value))
        }
    }
}

/// The last value handed out, and whether the card is past one.
pub(super) fn last(device: vk::Device) -> u64 {
    lock().as_ref().filter(|it| it.device == device).map_or(0, |it| it.last)
}

pub(super) fn done(gpu: &Gpu) -> u64 {
    lock().as_ref().filter(|it| it.device == gpu.device.handle() && it.last != 0).map_or(u64::MAX, |it| counter(gpu, it.semaphore))
}

/// Unbinds the pages of `unbinds`, which [`take`] gave. Under the submit lock, as all that uses this queue.
pub(super) fn send(gpu: &Arc<Gpu>, mut unbinds: Vec<Bind>) {
    let mut beside = lock();
    let Some((it, (queue, _))) = beside.as_mut().filter(|it| it.device == gpu.device.handle()).zip(gpu.lanes) else {
        return after_use::again(unbinds);
    };
    let done = counter(gpu, it.semaphore);
    if done < it.release {
        // One at a time, and what comes together takes one walk of Windows less.
        WORK[4].fetch_add(unbinds.len() as u64, Ordering::Relaxed);
        return after_use::again(unbinds);
    }
    let batch_mode = crate::live::on(crate::live::Id::BesideReleaseBatch);
    let now = std::time::Instant::now();
    if batch_mode && defer_release(unbinds.len(), it.last_release_at, now) {
        WORK[4].fetch_add(unbinds.len() as u64, Ordering::Relaxed);
        return after_use::again(unbinds);
    }
    if !batch_mode && crate::live::on(crate::live::Id::NewPagesBeside) && unbinds.len() > MOST_WITH_NEW {
        let rest = unbinds.split_off(MOST_WITH_NEW);
        WORK[4].fetch_add(rest.len() as u64, Ordering::Relaxed);
        after_use::again(rest);
    }
    it.open.retain(|o| o.value > done);
    let mut plans: Vec<(Arc<Region>, BTreeMap<usize, View>)> = Vec::new();
    for u in unbinds {
        let i = plans.iter().position(|(r, _)| Arc::ptr_eq(r, &u.region)).unwrap_or_else(|| {
            plans.push((u.region.clone(), BTreeMap::new()));
            plans.len() - 1
        });
        remove_overlap_map(&mut plans[i].1, u.start, u.end);
        plans[i].1.insert(u.start, View { end: u.end, section: 0, offset: 0 });
    }
    let mut region_runs: Vec<(Arc<Region>, Vec<(usize, View)>)> =
        plans.into_iter().map(|(region, map)| (region, coalesce(&map))).collect();
    if batch_mode && crate::live::on(crate::live::Id::NewPagesBeside) {
        let (kept, overflow) = cap_coalesced_runs(region_runs, MOST_WITH_NEW);
        if !overflow.is_empty() {
            WORK[4].fetch_add(overflow.len() as u64, Ordering::Relaxed);
            after_use::again(overflow);
        }
        region_runs = kept;
    }
    // With `CORE_ZERO_PAGES` they get the shared 16 MiB zeros block. Unless
    // `BIND_JOIN_ZEROS` is on, adjacent empty pieces are not merged into one
    // up-to-16 MiB bind.
    let zero = crate::live::on(crate::live::Id::CoreZeroPages);
    let join_zeros = crate::live::on(crate::live::Id::BindJoinZeros);
    let join = crate::live::on(crate::live::Id::BindJoined) && (!zero || join_zeros);
    let join_cap = if zero { ZEROS as usize } else { 1024 * SPARSE_PAGE };
    let value = it.last + 1;
    let mut released = Vec::new();
    let mut lists: Vec<(vk::Buffer, Vec<vk::SparseMemoryBind>)> = Vec::new();
    for (region, runs) in &region_runs {
        let Some(buffer) = region.buffer.get() else { continue };
        let nothing = if zero { zeros(gpu, buffer).map_or((vk::DeviceMemory::null(), SCRATCH), |m| (m, ZEROS)) } else { (vk::DeviceMemory::null(), SCRATCH) };
        let mut shown = Vec::with_capacity(runs.len());
        let mut binds = Vec::with_capacity(runs.len());
        for (n, &(start, view)) in runs.iter().enumerate() {
            let (start, view) = if join {
                let from = n.checked_sub(1).map_or(0, |n| runs[n].1.end);
                let to = runs.get(n + 1).map_or(usize::MAX, |next| next.0);
                let wide = joined_empty_capped(
                    &region.current.lock().unwrap_or_else(|p| p.into_inner()),
                    start,
                    view,
                    from,
                    to,
                    join_cap,
                );
                if it.main_has(gpu, region, wide.0, wide.1.end) { (start, view) } else { wide }
            } else {
                (start, view)
            };
            shown.push((start, view));
            it.open.push(Open { value, region: region.clone(), start, end: view.end });
            empty(&mut binds, start - region.base, view.end - region.base, nothing);
        }
        now_shows(region, shown, &mut released);
        lists.push((buffer.handle, binds));
    }
    if lists.is_empty() {
        return;
    }
    let after: Vec<_> = (it.last > done).then_some((it.semaphore, it.last)).into_iter().collect();
    let at = std::time::Instant::now();
    let made = bind_on(gpu, queue, &lists, &after, (it.semaphore, value));
    let elapsed_ns = at.elapsed().as_nanos() as u64;
    WORK[2].fetch_add(elapsed_ns, Ordering::Relaxed);
    if let Err(error) = made {
        it.can = false;
        it.open.clear();
        let sem = it.semaphore;
        let region_count = region_runs.len();
        let pieces: usize = lists.iter().map(|(_, binds)| binds.len()).sum();
        region_runs.iter().for_each(|(region, _)| region.break_up());
        drop(beside);
        let _ = super::report_sparse_bind_error(gpu, "beside: ", error, Some(sem), region_count, pieces, after.len(), elapsed_ns);
        return;
    }
    (it.last, it.release) = (value, value);
    it.last_release_at = Some(std::time::Instant::now());
    WORK[0].fetch_add(1, Ordering::Relaxed);
    WORK[1].fetch_add(lists.iter().map(|(_, binds)| binds.len() as u64).sum(), Ordering::Relaxed);
    drop(beside);
    if !released.is_empty() {
        HELD_RELEASED.fetch_add(released.len() as u64, Ordering::Relaxed);
        retire(gpu, Retiring { buffers: released, ..Retiring::default() });
    }
}

/// Pieces that leave `[start, end)` of a buffer with `nothing`: a memory of so many
/// bytes, shown from its beginning by each, or none.
fn empty(binds: &mut Vec<vk::SparseMemoryBind>, start: usize, end: usize, nothing: (vk::DeviceMemory, u64)) {
    let (memory, size) = nothing;
    binds.extend((start..end).step_by(size as usize).map(|at| {
        vk::SparseMemoryBind::default().resource_offset(at as u64).size(((end - at) as u64).min(size)).memory(memory)
    }));
}

/// [`joined`] for pages that show nothing: every piece without memory is like the next,
/// bounded so the merged range never exceeds `max_bytes` (e.g. `ZEROS` = 16 MiB).
pub(super) fn joined_empty_capped(
    current: &BTreeMap<usize, View>,
    start: usize,
    view: View,
    from: usize,
    to: usize,
    max_bytes: usize,
) -> (usize, View) {
    let mut whole = (start, view);
    if let Some((&at, left)) = current.range(..start).next_back()
        && at >= from
        && left.end == start
        && left.section == 0
        && whole.1.end.saturating_sub(at) <= max_bytes
    {
        whole.0 = at;
    }
    if let Some(right) = current.get(&view.end)
        && right.end <= to
        && right.section == 0
        && right.end.saturating_sub(whole.0) <= max_bytes
    {
        whole.1.end = right.end;
    }
    whole
}

#[cfg(test)]
pub(super) fn clear() {
    *lock() = None;
    TRACKS.store(false, Ordering::Release);
    NEW_OPEN.store(false, Ordering::Release);
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::tests as tests_of_memory;

    const P: usize = SPARSE_PAGE;

    fn bind(region: &Arc<Region>, start: usize, end: usize, memory: Option<usize>) -> Bind {
        Bind { region: region.clone(), start: start * P, end: end * P, target: memory.map(|m| (1, (m * P) as u64)), unordered: false }
    }

    /// A page something of the same flush binds stays with it; so does one that `can` refuses.
    #[test]
    fn only_what_no_bind_has_goes_beside() {
        let (region, other) = (after_use::tests::region(), after_use::tests::region());
        let mut unbinds = vec![bind(&region, 0, 4, None), bind(&region, 8, 9, None), bind(&other, 0, 4, None), bind(&region, 20, 21, None)];
        let ops = [bind(&region, 3, 5, Some(7)), bind(&other, 4, 5, None)];
        let go = apart(&mut unbinds, ops.iter(), |u| u.start != 20 * P);
        let at = |b: &[Bind]| b.iter().map(|b| (Arc::ptr_eq(&b.region, &region), b.start / P)).collect::<Vec<_>>();
        assert_eq!(at(&go), [(true, 8), (false, 0)]);
        assert_eq!(at(&unbinds), [(true, 0), (true, 20)]);
    }

    #[test]
    fn released_pages_get_the_zeros_from_their_beginning() {
        use ash::vk::Handle;
        let zeros = vk::DeviceMemory::from_raw(7);
        let mut binds = Vec::new();
        empty(&mut binds, 3 * P, 3 * P + 2 * ZEROS as usize + P, (zeros, ZEROS));
        let got: Vec<_> = binds.iter().map(|b| (b.resource_offset, b.size, b.memory, b.memory_offset)).collect();
        let at = 3 * P as u64;
        assert_eq!(got, [(at, ZEROS, zeros, 0), (at + ZEROS, ZEROS, zeros, 0), (at + 2 * ZEROS, P as u64, zeros, 0)]);
    }

    #[test]
    fn a_bind_of_the_main_queue_is_counted_once() {
        let now = || ALONE.each_ref().map(|n| n.load(Ordering::Relaxed)).iter().sum::<u64>() + MAIN[1].load(Ordering::Relaxed);
        let (all, before) = (MAIN[0].load(Ordering::Relaxed), now());
        [0, 1, 1 << 6, 0b101, 0x7F].into_iter().for_each(count_main);
        assert_eq!((MAIN[0].load(Ordering::Relaxed) - all, now() - before), (4, 4));
    }

    #[test]
    fn beside_release_batch_paces_and_caps_coalesced_runs() {
        let t0 = std::time::Instant::now();
        // First release (None) is never deferred.
        assert!(!defer_release(4, None, t0));
        // Releases below high-water within 50 ms are paced.
        assert!(defer_release(12, Some(t0), t0 + std::time::Duration::from_millis(10)));
        assert!(defer_release(400, Some(t0), t0 + std::time::Duration::from_millis(49)));
        // High-water overrides pacing immediately.
        assert!(!defer_release(RELEASE_HIGH_WATER, Some(t0), t0 + std::time::Duration::from_millis(1)));
        // After max wait elapses, even a small batch flushes.
        assert!(!defer_release(1, Some(t0), t0 + RELEASE_MAX_WAIT));

        // Coalesced runs are capped by merged run count, not raw 64 KiB Bind count.
        let r1 = after_use::tests::region();
        let r2 = after_use::tests::region();
        let mut map = BTreeMap::new();
        for i in 0..100 {
            map.insert(i * P, View { end: (i + 1) * P, section: 0, offset: 0 });
        }
        let runs1 = coalesce(&map);
        assert_eq!(runs1.len(), 1, "100 contiguous 64 KiB binds coalesce into 1 run");
        let runs2: Vec<_> = (0..5).map(|i| (i * 2 * P, View { end: (i * 2 + 1) * P, section: 0, offset: 0 })).collect();
        let (kept, overflow) = cap_coalesced_runs(vec![(r1.clone(), runs1), (r2.clone(), runs2)], 3);
        let kept_total: usize = kept.iter().map(|(_, r)| r.len()).sum();
        assert_eq!(kept_total, 3);
        assert_eq!(overflow.len(), 3);
        assert!(overflow.iter().all(|b| Arc::ptr_eq(&b.region, &r2)));
    }

    #[test]
    fn send_new_contiguous_join_never_double_claims_middle_piece() {
        let mut current = BTreeMap::new();
        // Existing contiguous middle piece [2..4) in section 7 at offset 2*P.
        current.insert(2 * P, View { end: 4 * P, section: 7, offset: (2 * P) as u64 });
        // Two new runs in the same flush: [1..2) and [4..5) in section 7 at contiguous offsets.
        let entries = [
            (1 * P, View { end: 2 * P, section: 7, offset: (1 * P) as u64 }),
            (4 * P, View { end: 5 * P, section: 7, offset: (4 * P) as u64 }),
        ];
        let mut shown: Vec<(usize, View)> = Vec::new();
        for (n, &(start, view)) in entries.iter().enumerate() {
            let from = shown.last().map_or(0, |(_, prev)| prev.end);
            let to = entries.get(n + 1).map_or(usize::MAX, |next| next.0);
            let wide = joined(&current, start, view, from, to);
            shown.push(wide);
        }
        // First run expands right to [1..4); second run MUST NOT also claim [2..4)!
        assert_eq!(shown[0], (1 * P, View { end: 4 * P, section: 7, offset: (1 * P) as u64 }));
        assert_eq!(shown[1], (4 * P, View { end: 5 * P, section: 7, offset: (4 * P) as u64 }));
    }

    /// Pages as the title maps, releases and maps them again, batches that read all
    /// it has mapped, and two queues that make their binds at any time the waits
    /// allow. As long as a batch runs, every page it reads shows what the title had
    /// there; memory of a page is let go of only when no address shows it.
    #[test]
    fn whatever_queue_is_first_a_batch_reads_what_the_title_mapped() {
        drive(true);
    }

    /// The wait of the new bind is needed for that.
    #[test]
    #[should_panic(expected = "in step")]
    fn a_new_page_is_lost_if_its_bind_does_not_wait_for_the_release() {
        drive(false);
    }

    fn drive(binds_wait: bool) {
        use std::collections::VecDeque;
        const PAGES: usize = 24;
        struct Made {
            pages: Vec<(usize, usize)>,
            value: u64,
            /// Of the other queue, and of the batches.
            waits: (u64, u64),
        }
        struct Batch {
            reads: [usize; PAGES],
            binds: u64,
            runs: bool,
        }
        let region = after_use::tests::region();
        let mut seed = 0x2545_F491_4F6C_DD1D_u64;
        let mut random = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 20) as usize % n
        };
        let (mut said, mut card) = ([0usize; PAGES], [0usize; PAGES]);
        let mut queues: [VecDeque<Made>; 2] = Default::default();
        let (mut last, mut done) = ([0u64; 2], [0u64; 2]);
        let mut batches: VecDeque<Batch> = VecDeque::new();
        let (mut sent, mut finished) = (0u64, 0u64);
        // Released pages and the batch that is the last to read each (`after_use`).
        let mut late: Vec<(usize, u64)> = Vec::new();
        let mut open: Vec<Open> = Vec::new();
        let (mut waited, mut again, mut most) = (0, 0, 0);
        for step in 1..80_000 {
            let mut ops = Vec::new();
            let mut need = 0;
            let mut due: Vec<Bind> = Vec::new();
            late.retain(|&(page, value)| {
                let is_due = value <= finished;
                if is_due {
                    due.push(bind(&region, page, page + 1, None));
                }
                !is_due
            });
            for _ in 0..random(4) {
                let page = random(PAGES);
                if said[page] != 0 {
                    // Released, and half of the time taken again before the next submit.
                    late.push((page, sent));
                    said[page] = 0;
                    if random(2) == 0 {
                        continue;
                    }
                    again += 1;
                }
                if let Some(at) = late.iter().position(|l| l.0 == page) {
                    need = need.max(late.swap_remove(at).1);
                }
                ops.retain(|o: &Bind| o.start != page * P);
                ops.push(bind(&region, page, page + 1, Some(step)));
                said[page] = step;
            }
            ops.retain(|o| said[o.start / P] != 0);
            let mut stay = due;
            let go = apart(&mut stay, ops.iter(), |_| true);
            assert!(stay.iter().all(|u| ops.iter().any(|o| o.start == u.start)));
            if !ops.is_empty() {
                let touched: Vec<_> = ops.iter().map(|o| (o.region.clone(), o.start, o.end)).collect();
                open.retain(|o| o.value > done[1]);
                let other = needs(&open, &touched).filter(|_| binds_wait).unwrap_or(0);
                waited += u32::from(other != 0);
                last[0] += 1;
                queues[0].push_back(Made {
                    pages: ops.iter().map(|o| (o.start / P, step)).collect(), value: last[0], waits: (other, need),
                });
            }
            if !go.is_empty() {
                last[1] += 1;
                open.extend(go.iter().map(|u| Open { value: last[1], region: region.clone(), start: u.start, end: u.end }));
                queues[1].push_back(Made { pages: go.iter().map(|u| (u.start / P, 0)).collect(), value: last[1], waits: (0, 0) });
            }
            sent += 1;
            batches.push_back(Batch { reads: said, binds: last[0], runs: false });
            // The rest runs dry now and then, or it would fall behind for good.
            let turns = if step % 64 == 0 { 400 } else { random(8) };
            for _ in 0..turns {
                let which = random(3);
                if which == 2 {
                    let Some(batch) = batches.front_mut() else { continue };
                    if batch.runs {
                        batches.pop_front();
                        finished += 1;
                    } else {
                        batch.runs = batch.binds <= done[0];
                    }
                } else if queues[which].front().is_some_and(|b| b.waits.0 <= done[1 - which] && b.waits.1 <= finished) {
                    let made = queues[which].pop_front().expect("looked at");
                    made.pages.iter().for_each(|&(page, memory)| card[page] = memory);
                    done[which] = made.value;
                }
                if let Some(batch) = batches.front().filter(|b| b.runs) {
                    most = most.max(batches.len());
                    for (page, &memory) in batch.reads.iter().enumerate().filter(|(_, m)| **m != 0) {
                        assert_eq!(card[page], memory, "page {page} in step {step}");
                    }
                }
            }
        }
        assert!((waited > 100 || !binds_wait) && again > 1000 && most > 3, "{waited} {again} {most}");
        while queues.iter().any(|q| !q.is_empty()) || !batches.is_empty() {
            for which in 0..2 {
                while let Some(made) = queues[which].pop_front_if(|b| b.waits.0 <= done[1 - which] && b.waits.1 <= finished) {
                    made.pages.iter().for_each(|&(page, memory)| card[page] = memory);
                    done[which] = made.value;
                }
            }
            while batches.pop_front_if(|b| b.binds <= done[0]).is_some() {
                finished += 1;
            }
        }
        for (page, &memory) in said.iter().enumerate() {
            assert!(card[page] == memory || memory == 0 && late.iter().any(|l| l.0 == page), "page {page} in the end");
        }
    }

    /// The same with new pages on the queue beside (`NEW_PAGES_BESIDE`): what shows
    /// nothing, or what no batch still running can read, goes there, the rest stays
    /// with the binds of the main queue. As many batches run at a time as may.
    #[test]
    fn new_pages_beside_are_there_for_every_batch_after_them() {
        drive_new(true, true, true, 0);
    }

    /// `READ_PAGES_BESIDE`: also what running batches read, once they are through.
    #[test]
    fn pages_that_batches_read_go_beside_after_them() {
        drive_new(true, true, true, 2);
    }

    /// `UNREAD_PAGES_BESIDE`: some pages are read by few batches. They go beside while
    /// all kinds of batches run, but for those that read them.
    #[test]
    fn pages_that_nobody_reads_go_beside_at_once() {
        drive_new(true, true, true, 3);
    }

    #[test]
    #[should_panic(expected = "page")]
    fn a_batch_loses_a_page_that_is_taken_for_unread() {
        drive_new(true, true, true, 4);
    }

    #[test]
    #[should_panic(expected = "page")]
    fn a_batch_loses_a_page_that_goes_beside_before_it_is_through() {
        drive_new(true, true, true, 1);
    }

    #[test]
    #[should_panic(expected = "page")]
    fn a_new_page_is_lost_if_a_bind_of_the_main_queue_has_it_too() {
        drive_new(false, true, true, 0);
    }

    #[test]
    #[should_panic(expected = "page")]
    fn a_batch_misses_a_new_page_that_it_does_not_wait_for() {
        drive_new(true, false, true, 0);
    }

    /// The wait of the thread is not needed for new pages: what replaces one waits for
    /// batches that waited for it. It is for released ones without that switch.
    #[test]
    fn what_replaces_a_new_page_comes_after_it_by_the_batches() {
        drive_new(true, true, false, 0);
    }

    /// Neither queue waits for the other one, whatever the binds say. `keeps`: a page
    /// that the main queue has on its way stays there; `settles`: the main queue gets
    /// a page only when the queue beside is done with it. `read`: pages that running
    /// batches read stay with the main queue (0), or go beside, too soon (1) or after them (2).
    /// With 3 the first half of the pages is textures: a batch in four copies from one, and
    /// what none has goes beside at once; with 4 nobody asks whether one has it.
    fn drive_new(keeps: bool, batches_wait: bool, settles: bool, read: u8) {
        use std::collections::VecDeque;
        const PAGES: usize = 24;
        struct Made {
            pages: Vec<(usize, usize)>,
            value: u64,
            /// Of the batches.
            wait: u64,
        }
        struct Batch {
            reads: [usize; PAGES],
            binds: [u64; 2],
            runs: bool,
        }
        let region = after_use::tests::region();
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        let mut random = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 20) as usize % n
        };
        // What the title has mapped, what our books say is bound, what is.
        let (mut said, mut books, mut card) = ([0usize; PAGES], [0usize; PAGES], [0usize; PAGES]);
        let mut queues: [VecDeque<Made>; 2] = Default::default();
        let (mut last, mut done) = ([0u64; 2], [0u64; 2]);
        let mut open: [Vec<Open>; 2] = Default::default();
        let (mut new, mut release) = (0u64, 0u64);
        let mut batches: VecDeque<Batch> = VecDeque::new();
        let (mut sent, mut finished) = (0u64, 0u64);
        let mut late: Vec<(usize, u64)> = Vec::new();
        let (mut beside, mut over_old, mut kept, mut settled, mut most, mut waits, mut early) = (0, 0, 0, 0, 0, 0, 0);
        for step in 1..80_000usize {
            let mut due = Vec::new();
            late.retain(|&(page, value)| {
                let stays = value > finished;
                if !stays {
                    due.push(page);
                }
                stays
            });
            // Of each page: its memory, and the last batch that can read what was there.
            let mut ops: BTreeMap<usize, (usize, u64)> = BTreeMap::new();
            for n in 0..random(4) {
                let page = random(PAGES);
                if said[page] != 0 {
                    late.push((page, sent));
                    said[page] = 0;
                    ops.remove(&page);
                    if random(2) == 0 {
                        due.retain(|&p| p != page);
                        continue;
                    }
                }
                let need = late.iter().position(|l| l.0 == page).map_or(0, |at| late.swap_remove(at).1);
                due.retain(|&p| p != page);
                said[page] = step * 8 + n;
                ops.insert(page, (said[page], need));
            }
            // One page can wait here twice, for an early and for a late batch.
            late.sort_unstable_by_key(|&(page, value)| (page, std::cmp::Reverse(value)));
            late.dedup_by_key(|l| l.0);
            (0..2).for_each(|which| open[which].retain(|o| o.value > done[which]));
            let at = |page: usize| [(region.clone(), page * P, (page + 1) * P)];
            if read == 2 {
                // As the card goes on by itself while the thread waits.
                let until = ops.iter().filter(|(page, _)| books[**page] != 0).map(|(_, &(_, value))| value).max().unwrap_or(0);
                while finished < until {
                    for which in 0..2 {
                        while let Some(made) = queues[which].pop_front_if(|b| b.wait <= finished) {
                            made.pages.iter().for_each(|&(page, memory)| card[page] = memory);
                            done[which] = made.value;
                        }
                    }
                    let batch = batches.pop_front().expect("submitted");
                    assert!(batch.runs || batch.binds[0] <= done[0] && batch.binds[1] <= done[1], "it would hang");
                    for (page, &memory) in batch.reads.iter().enumerate().filter(|(_, m)| **m != 0) {
                        assert_eq!(card[page], memory, "page {page} in step {step}");
                    }
                    finished += 1;
                    waits += 1;
                }
                (0..2).for_each(|which| open[which].retain(|o| o.value > done[which]));
            }
            let main_has = |page: usize| keeps && needs(&open[0], &at(page)).is_some();
            let (mut on_main, mut fresh, mut need) = (Vec::new(), Vec::new(), 0);
            for (&page, &(memory, value)) in &ops {
                let copied = batches.iter().any(|b| b.reads[page] != 0);
                let unread = read >= 3 && page < PAGES / 2 && (read == 4 || !copied);
                early += u32::from(unread && books[page] != 0 && value > finished);
                let free = books[page] == 0 || value <= finished || read == 1 || unread;
                assert!(free || read == 0 || read >= 3);
                if free && main_has(page) {
                    kept += 1;
                    on_main.push((page, memory));
                } else if free {
                    over_old += u32::from(books[page] != 0);
                    fresh.push((page, memory));
                } else {
                    need = need.max(value);
                    on_main.push((page, memory));
                }
            }
            let mut go = Vec::new();
            for page in due {
                if random(3) == 0 || main_has(page) { on_main.push((page, 0)) } else { go.push((page, 0)) }
            }
            if settles && let Some(value) = on_main.iter().filter_map(|&(page, _)| needs(&open[1], &at(page))).max() {
                settled += 1;
                while done[1] < value {
                    let made: Made = queues[1].pop_front().expect("on its way");
                    made.pages.iter().for_each(|&(page, memory)| card[page] = memory);
                    done[1] = made.value;
                }
            }
            let mut make = |which: usize, pages: Vec<(usize, usize)>, wait: u64| {
                last[which] += 1;
                let value = last[which];
                open[which].extend(pages.iter().map(|&(page, _)| Open { value, region: region.clone(), start: page * P, end: (page + 1) * P }));
                pages.iter().for_each(|&(page, memory)| books[page] = memory);
                queues[which].push_back(Made { pages, value, wait });
                value
            };
            if !on_main.is_empty() {
                make(0, on_main, need);
            }
            if !fresh.is_empty() {
                beside += 1;
                new = make(1, fresh, 0);
            }
            if !go.is_empty() && release <= done[1] {
                release = make(1, go, 0);
            } else {
                late.extend(go.iter().map(|g| (g.0, 0)));
            }
            sent += 1;
            let mut reads = said;
            if read >= 3 {
                reads[..PAGES / 2].iter_mut().filter(|_| random(4) != 0).for_each(|r| *r = 0);
            }
            batches.push_back(Batch { reads, binds: [last[0], if batches_wait { new } else { 0 }], runs: false });
            let turns = if step % 64 == 0 { 400 } else { random(9) };
            for _ in 0..turns {
                let which = random(4);
                if which >= 2 {
                    // One begins when all before it have begun, and ends when they have ended.
                    if which == 2 && batches.front().is_some_and(|b| b.runs) {
                        batches.pop_front();
                        finished += 1;
                    } else if let Some(batch) = batches.iter_mut().find(|b| !b.runs) {
                        batch.runs = batch.binds[0] <= done[0] && batch.binds[1] <= done[1];
                    }
                } else if queues[which].front().is_some_and(|b| b.wait <= finished) {
                    let made = queues[which].pop_front().expect("looked at");
                    made.pages.iter().for_each(|&(page, memory)| card[page] = memory);
                    done[which] = made.value;
                }
                most = most.max(batches.iter().filter(|b| b.runs).count());
                for batch in batches.iter().filter(|b| b.runs) {
                    for (page, &memory) in batch.reads.iter().enumerate().filter(|(_, m)| **m != 0) {
                        assert_eq!(card[page], memory, "page {page} in step {step}");
                    }
                }
            }
        }
        let seen = [beside, over_old, kept, settled];
        assert!((waits > 1000) == (read == 2), "{waits}");
        // What batches read is not left to the main queue then, so nothing has to settle for it.
        assert!(beside > 10_000 && over_old > 100 && kept > 100 && (settled > 100) == (settles && matches!(read, 0 | 3)) && most > 3, "{seen:?} {most}");
        assert!((early > 1000) == (read == 3), "{early}");
    }

    /// Both kinds of binds beside, under load, as in the game: three batches of some
    /// 10 ms are on the way all the time, and in front of each one pages come and go.
    /// Every byte read through the new pages is compared, and the time says whether
    /// the card went on meanwhile. Ends the process if nothing moves for 6 s: a bind
    /// beside the main queue froze run 154 for good.
    #[test]
    #[ignore = "card test: only by hand, with nothing unsaved on the PC"]
    fn gpu_binds_beside_under_load() -> Result<()> {
        use crate::live::Id::{BindClock, CoreHostBarrier, CoreNullPages, CoreZeroPages, NewPagesBeside, PagesAfterUse, ReadPagesBeside, ReleasedBeside, UnreadPagesBeside};
        use std::time::{Duration, Instant};
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree};
        const PLACES: usize = 4096;
        const MEMORY: usize = 1024;
        const AT_ONCE: usize = 24;
        const DEPTH: usize = 3;
        const LOAD: u64 = 128 << 20;
        let rounds: usize = std::env::var("OLDWOLF_BESIDE_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(90);
        let _serial = tests_of_memory::SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        tests_of_memory::FORCE.with(|f| f.set(true));
        let set = [(CoreNullPages, 1), (CoreZeroPages, 0), (CoreHostBarrier, 1), (PagesAfterUse, 1), (BindClock, 1), (NewPagesBeside, 0), (ReleasedBeside, 0), (ReadPagesBeside, 0), (UnreadPagesBeside, 0)];
        let before = set.map(|(id, _)| (id, crate::live::int(id)));
        set.iter().for_each(|&(id, value)| crate::live::set_for_test(id, value));

        static MOVED: AtomicU64 = AtomicU64::new(0);
        static OVER: AtomicBool = AtomicBool::new(false);
        let watch = std::thread::spawn(|| {
            let (mut seen, mut at) = (0, Instant::now());
            while !OVER.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(100));
                let now = MOVED.load(Ordering::Acquire);
                if now != seen {
                    (seen, at) = (now, Instant::now());
                } else if at.elapsed() > Duration::from_secs(6) {
                    eprintln!("beside | FROZEN after step {now}");
                    std::process::exit(9);
                }
            }
        });
        let moved = || MOVED.fetch_add(1, Ordering::AcqRel);

        let gpu = Gpu::open()?;
        anyhow::ensure!(gpu.lanes.is_some() && gpu.sparse_binding, "no second queue");
        let d = &gpu.device;
        let section = tests_of_memory::TestSection::new(MEMORY * P)?;
        for (n, page) in section.title().chunks_exact_mut(P).enumerate() {
            page.chunks_exact_mut(4).enumerate().for_each(|(i, word)| word.copy_from_slice(&((n << 16 | i) as u32 ^ 0x5A5A_0000).to_le_bytes()));
        }
        section_opened(section.handle, (MEMORY * P) as u64, true);
        // SAFETY: plain reservation, released below.
        let base = unsafe { VirtualAlloc(std::ptr::null(), PLACES * P, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        anyhow::ensure!(base != 0 && base.is_multiple_of(P), "reserve");
        reserved(base, PLACES * P);
        view_mapped(base, P, section.handle, 0);
        let region = TABLE.read().unwrap_or_else(|p| p.into_inner()).as_ref().and_then(|t| t.regions.get(&base).cloned()).context("region")?;
        let buffer = region_first_use(&gpu, &region)?;
        // The upper half of the places is textures: a batch in four copies from one.
        static BASE: AtomicU64 = AtomicU64::new(0);
        BASE.store(base as u64, Ordering::Release);
        readers::tests::LIES.set(Some(|from, _| {
            let place = (from - BASE.load(Ordering::Acquire)) as usize / P;
            if place >= PLACES / 2 { readers::Lies::Textures } else { readers::Lies::Buffer }
        }));
        let load = [0, 1].map(|_| Buffer::new(&gpu, LOAD, crate::memory::Placement::Local));
        let [Ok(from), Ok(to)] = load else { anyhow::bail!("no memory for the load") };
        let outs: Vec<Buffer> = (0..DEPTH).map(|_| Buffer::new(&gpu, (4 * AT_ONCE * P) as u64, crate::memory::Placement::Mapped)).collect::<Result<_>>()?;
        moved();
        // SAFETY: test-owned objects, waited on before they go.
        let (pool, commands, fences) = unsafe {
            let info = vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let pool = d.create_command_pool(&info, None)?;
            let commands = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(DEPTH as u32))?;
            let signaled = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
            let fences = (0..DEPTH).map(|_| d.create_fence(&signaled, None)).collect::<std::result::Result<Vec<_>, _>>()?;
            (pool, commands, fences)
        };
        let mut seed = 0x2545_F491_4F6C_DD1D_u64;
        let mut random = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 20) as usize % n
        };
        let mut has = vec![None::<usize>; PLACES];
        has[0] = Some(0);
        // Mapped places, the oldest first: each stays for four rounds.
        let mut groups: std::collections::VecDeque<Vec<usize>> = Default::default();
        // What a page has to show, and its story for the report.
        #[derive(Clone, Copy)]
        struct Want {
            place: usize,
            memory: usize,
            /// The round it is read in, came in, and was given up in before.
            rounds: (usize, usize, Option<usize>),
        }
        let mut came = vec![0usize; PLACES];
        let mut left = vec![None::<usize>; PLACES];
        let mut wants: Vec<Vec<Want>> = vec![Vec::new(); DEPTH];
        let mut holds: Vec<Vec<readers::InUse>> = (0..DEPTH).map(|_| Vec::new()).collect();
        let (mut wrong, mut now) = (0, 0usize);
        let told = std::cell::Cell::new(0);
        let check = |slot: usize, wants: &mut [Vec<Want>]| -> Result<usize> {
            // SAFETY: our own fence.
            unsafe { d.wait_for_fences(&[fences[slot]], true, 5_000_000_000) }?;
            moved();
            let out = outs[slot].mapping().context("mapped")?.as_ptr().cast::<u8>();
            let mut bad = 0;
            for (i, want) in std::mem::take(&mut wants[slot]).into_iter().enumerate() {
                // SAFETY: inside of the buffer, which the card is done with.
                let got = unsafe { std::slice::from_raw_parts(out.add(i * P), P) };
                let right = &section.title()[want.memory * P..(want.memory + 1) * P];
                if got == right {
                    continue;
                }
                bad += 1;
                told.set(told.get() + 1);
                if told.get() <= 60 {
                    let words = got.chunks_exact(4).zip(right.chunks_exact(4)).filter(|(a, b)| a != b).count();
                    let word = u32::from_le_bytes([got[P - 4], got[P - 3], got[P - 2], got[P - 1]]);
                    let shows = if got.iter().all(|&b| b == 0) { "nothing".into() } else { format!("memory page {}", (word ^ 0x5A5A_0000) >> 16) };
                    eprintln!("beside | WRONG in round {} place {} wants memory page {} shows {shows}, {words} of {} words | came in {} left before in {:?}", want.rounds.0, want.place, want.memory, P / 4, want.rounds.1, want.rounds.2);
                }
            }
            Ok(bad)
        };
        let mut recent: Vec<usize> = Vec::new();
        // As in the game: with zeros behind what shows nothing. But for the first rounds
        // a third of the pages gets other memory while batches run that may read it.
        let modes = [(1, 1, 0, 0, 0), (1, 1, 0, 1, 0), (1, 1, 0, 1, 1), (1, 1, 0, 1, 0), (1, 1, 0, 1, 1), (0, 0, 0, 1, 0), (1, 0, 0, 1, 1), (1, 1, 1, 1, 1)];
        let mut went = 0;
        for (new, released, read, over, unread) in modes {
            crate::live::set_for_test(CoreZeroPages, 1);
            crate::live::set_for_test(UnreadPagesBeside, unread);
            crate::live::set_for_test(ReadPagesBeside, read);
            crate::live::set_for_test(NewPagesBeside, new);
            crate::live::set_for_test(ReleasedBeside, released);
            let zero = |n: &AtomicU64| n.swap(0, Ordering::Relaxed);
            bind_clock::TIMED.iter().flatten().chain(&NEW).chain(&WORK).chain(&READERS).chain(&STAYS).chain(&readers::UNREAD).for_each(|n| _ = zero(n));
            let at = Instant::now();
            for round in 0..rounds {
                now += 1;
                let slot = round % DEPTH;
                wrong += check(slot, &mut wants)?;
                holds[slot].clear();
                let gone = if groups.len() >= 4 { groups.pop_front().unwrap_or_default() } else { Vec::new() };
                let mut come = Vec::new();
                if over != 0 {
                    // `gone` is sorted ascending; take from both ends so both
                    // buffer (< PLACES/2) and texture (>= PLACES/2) pages get remapped.
                    let half = (AT_ONCE / 6).max(1);
                    come.extend(gone.iter().take(half).chain(gone.iter().rev().take(half)));
                }
                while come.len() < AT_ONCE {
                    // One in three was given up a few rounds ago: its unbind may be on the way.
                    let place = 1 + random(PLACES - 1);
                    let place = match recent.len() {
                        n if n > 0 && random(3) == 0 => recent[random(n)],
                        _ => place,
                    };
                    if has[place].is_none() || gone.contains(&place) && !come.contains(&place) {
                        come.push(place);
                    }
                }
                come.sort_unstable();
                come.dedup();
                recent.retain(|place| !come.contains(place));
                recent.extend(gone.iter().filter(|place| !come.contains(place)));
                let old = recent.len().saturating_sub(6 * AT_ONCE);
                recent.drain(..old);
                gone.iter().for_each(|&place| left[place] = Some(now));
                come.iter().for_each(|&place| came[place] = now);
                let ranges = gone.iter().chain(&come).map(|&place| ((base + place * P) as u64, P as u64)).collect::<Vec<_>>();
                let ((), id) = in_order(ranges.into_iter(), || {
                    for &place in &gone {
                        view_unmapping(base + place * P, P);
                        has[place] = None;
                    }
                    for &place in &come {
                        let memory = random(MEMORY);
                        view_mapped(base + place * P, P, section.handle, (memory * P) as u64);
                        has[place] = Some(memory);
                    }
                });
                bind_ordered(id.context("no binds")?);
                groups.push_back(come);
                let command = commands[slot];
                let mut copies = Vec::new();
                for &place in groups.iter().flatten() {
                    if place >= PLACES / 2 {
                        if random(4) != 0 {
                            continue;
                        }
                        let at = base + place * P;
                        holds[slot].extend(readers::for_a_copy(|| readers::handed_out(&region, at, at + P)).1);
                    }
                    copies.push(vk::BufferCopy { src_offset: (place * P) as u64, dst_offset: (copies.len() * P) as u64, size: P as u64 });
                    let memory = has[place].context("a place without memory")?;
                    wants[slot].push(Want { place, memory, rounds: (now, came[place], left[place]) });
                }
                // SAFETY: recorded once its last run is over.
                unsafe {
                    d.reset_fences(&[fences[slot]])?;
                    d.begin_command_buffer(command, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
                    let barrier = |to_stage, to_access| {
                        let barriers = [vk::MemoryBarrier2::default()
                            .src_stage_mask(S::ALL_TRANSFER).src_access_mask(A::TRANSFER_WRITE)
                            .dst_stage_mask(to_stage).dst_access_mask(to_access)];
                        d.cmd_pipeline_barrier2(command, &vk::DependencyInfo::default().memory_barriers(&barriers));
                    };
                    // The pages are read at the end, so a bind that comes under a running batch would be seen.
                    for _ in 0..4 {
                        d.cmd_copy_buffer(command, from.handle, to.handle, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: LOAD }]);
                        barrier(S::ALL_TRANSFER, A::TRANSFER_WRITE);
                    }
                    d.cmd_copy_buffer(command, buffer.handle, outs[slot].handle, &copies);
                    barrier(S::HOST, A::HOST_READ);
                    d.end_command_buffer(command)?;
                    crate::copy_backing::submit(&gpu, &[vk::CommandBufferSubmitInfo::default().command_buffer(command)], fences[slot])?;
                }
                moved();
            }
            for slot in 0..DEPTH {
                wrong += check(slot, &mut wants)?;
                holds[slot].clear();
            }
            let ms = at.elapsed().as_secs_f64() * 1e3 / rounds as f64;
            std::thread::sleep(Duration::from_millis(50));
            let per = |n: &AtomicU64| zero(n) as f64 / rounds as f64;
            let [main, aside] = [&bind_clock::TIMED[0], &bind_clock::TIMED[1]].map(|t| t.each_ref().map(per));
            let (news, gone) = (NEW.each_ref().map(per), WORK.each_ref().map(per));
            let (waits, stays) = (READERS.each_ref().map(per), STAYS.each_ref().map(per));
            let pages = readers::UNREAD.each_ref().map(per);
            went += u32::from(unread != 0 && pages[0] > 0.5);
            eprintln!(
                "beside | new={new} released={released} read={read} over={over} unread={unread}: {ms:.2} ms a round, wrong pages {wrong} | main binds {:.2} with {:.1} pieces {:.2} ms | new pages {:.2} with {:.1} pieces {:.2} ms, call {:.3} ms, left to main {:.2} | released {:.2} with {:.1} pieces, call {:.3} ms, main waited {:.2} | thread waited {:.2} for {:.2} ms, given up {:.2} | read stay on main {:.1} | over pages read by: nobody {:.1} a copy {:.1} a buffer {:.1}",
                main[0], main[3], main[1] / 1e6, news[0], news[1], aside[1] / 1e6, news[2] / 1e6, news[3], gone[0], gone[1], gone[2] / 1e6, gone[3],
                waits[0], waits[1] / 1e6, waits[4], stays[2], pages[0], pages[2], pages[3],
            );
        }
        readers::tests::LIES.set(None);
        before.iter().for_each(|&(id, value)| crate::live::set_for_test(id, value));
        // SAFETY: nothing else on this device.
        unsafe { d.device_wait_idle() }?;
        moved();
        // SAFETY: made above, and the card is done.
        unsafe {
            fences.iter().for_each(|&f| d.destroy_fence(f, None));
            d.destroy_command_pool(pool, None);
        }
        freeing(base, 0);
        flush_binds(&gpu);
        // SAFETY: as above; our own reservation.
        unsafe {
            d.device_wait_idle()?;
            VirtualFree(base as _, 0, MEM_RELEASE);
        }
        OVER.store(true, Ordering::Release);
        let _ = watch.join();
        tests_of_memory::FORCE.with(|f| f.set(false));
        anyhow::ensure!(wrong == 0, "{wrong} pages with other bytes");
        let expected = modes.iter().filter(|&&(_, _, read, _, unread)| read == 0 && unread != 0).count() as u32;
        anyhow::ensure!(went == expected, "unread pages were there in {went} of {expected} parts");
        Ok(())
    }
}
