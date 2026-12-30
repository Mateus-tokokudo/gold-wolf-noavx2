//! The memory the title handed to the GPU as resources, by address.
//!
//! Every view of title memory registers the buffer it names and takes it back
//! when it goes, about 14,000 times a frame each way; a root address asks which
//! registered range holds it. All of it went through one lock with a tree of
//! ranges behind it, and the title's recording threads spent a fifth of their
//! time at that lock (run core2-09).
//!
//! So a range lies in a small bucket now, by its size and the place it starts
//! at, and buckets have their locks apart. A question looks at two buckets for
//! each size there is.
//!
//! That is still some thirty locks, and the title asks for the same buffers
//! frame after frame. So a thread remembers its answers (`RANGE_CACHE`): one
//! holds until a range appears or goes in the 64 KiB around its address, or a
//! long one anywhere.
//!
//! Few ranges come and go since plain slots hold none, but the title asks for
//! new addresses all the time, so most answers were not known. With
//! `RANGE_LISTS` every MiB has a short sorted list of the ranges in it. A
//! thread keeps the lists it uses and reads them without a lock.

use std::sync::{
    Arc, Mutex, MutexGuard, RwLock,
    atomic::{AtomicU32, AtomicU64, Ordering},
};

use super::{
    descriptors::FastMap,
    extents::{SIZES, size_step},
};

const SHARD_BITS: u32 = 6;

static EPOCH: AtomicU64 = AtomicU64::new(1);

/// Changes whenever a range appears or the last of its kind goes.
pub(super) fn live_guest_resources_epoch() -> u64 {
    EPOCH.load(Ordering::Acquire)
}

#[cfg(test)]
pub(super) fn bump_live_guest_resources_epoch_for_test() {
    EPOCH.fetch_add(1, Ordering::Release);
}

/// A registered range, once for all who registered the same.
struct Span {
    start: u64,
    end: u64,
    kind: &'static str,
    count: u32,
    /// When somebody registered it last.
    newest: u64,
}

/// On cache lines of its own.
#[repr(align(128))]
#[derive(Default)]
struct Shard(Mutex<FastMap<u64, Vec<Span>>>);

pub(super) struct LiveGuestResources {
    shards: [Shard; 1 << SHARD_BITS],
    /// The sizes there ever were, one bit each, for `[read, written]` ranges.
    /// Nobody writes them after a while: a count here was a cache line that
    /// all recording threads pulled from each other.
    sizes: [AtomicU64; 2],
    clock: AtomicU64,
    /// Counts what appears and goes, by the 64 KiB it lies in.
    pages: Box<[AtomicU32; PAGES]>,
    /// The same for ranges longer than `LONG`.
    long: AtomicU32,
    /// How many ranges lie in the buckets with this number, so an empty
    /// bucket is known without its lock.
    filled: Box<[AtomicU32]>,
    /// By MiB, the ranges up to `LONG` that touch it. An area stays.
    areas: RwLock<FastMap<u64, Arc<Area>>>,
    /// The ranges longer than `LONG`.
    long_area: Arc<Area>,
    id: u64,
}

/// The ranges of one place, and the list that threads read.
#[repr(align(64))]
#[derive(Default)]
struct Area {
    /// Changes under the lock with whatever may change an answer.
    version: AtomicU64,
    ranges: Mutex<AreaRanges>,
}

#[derive(Default)]
struct AreaRanges {
    /// `[read, written]`, by start, the newest last.
    sorted: [Vec<Span>; 2],
    /// The list made from them, and its version.
    list: Option<(u64, Arc<List>)>,
}

#[derive(Default)]
struct List([Vec<Listed>; 2]);

struct Listed {
    start: u64,
    end: u64,
    newest: u64,
    kind: &'static str,
    /// The nearest one before it that ends later: what lies between cannot
    /// hold what this one does not.
    wider: u32,
}

const AREA_BITS: u32 = 20;
const NO_WIDER: u32 = u32::MAX;
/// Areas a thread keeps the list of.
const KEPT: usize = 512;

impl Area {
    fn lock(&self) -> MutexGuard<'_, AreaRanges> {
        self.ranges.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn insert(&self, start: u64, end: u64, kind: &'static str, uav: bool, newest: u64) {
        let mut ranges = self.lock();
        let sorted = &mut ranges.sorted[usize::from(uav)];
        let first = sorted.partition_point(|s| s.start < start);
        let behind = first + sorted[first..].partition_point(|s| s.start == start);
        let count = match sorted[first..behind].iter().position(|s| s.end == end && s.kind == kind) {
            Some(at) if first + at + 1 == behind => {
                // The newest already: no answer changes.
                let span = &mut sorted[behind - 1];
                span.count += 1;
                span.newest = span.newest.max(newest);
                return;
            }
            Some(at) => sorted.remove(first + at).count + 1,
            None => 1,
        };
        let at = first + sorted[first..].partition_point(|s| s.start == start && s.newest <= newest);
        sorted.insert(at, Span { start, end, kind, count, newest });
        self.version.fetch_add(1, Ordering::Release);
    }

    fn remove(&self, start: u64, end: u64, kind: &'static str, uav: bool) {
        let mut ranges = self.lock();
        let sorted = &mut ranges.sorted[usize::from(uav)];
        let first = sorted.partition_point(|s| s.start < start);
        let same = |s: &Span| s.end == end && s.kind == kind;
        let Some(at) = sorted[first..].iter().take_while(|s| s.start == start).position(same) else { return };
        sorted[first + at].count -= 1;
        if sorted[first + at].count == 0 {
            sorted.remove(first + at);
            self.version.fetch_add(1, Ordering::Release);
        }
    }

    /// The list as it is now, and its version.
    fn list(&self) -> (u64, Arc<List>) {
        let mut ranges = self.lock();
        let version = self.version.load(Ordering::Acquire);
        if let Some((made, list)) = &ranges.list
            && *made == version
        {
            return (version, list.clone());
        }
        let list = Arc::new(List(ranges.sorted.each_ref().map(|sorted| listed(sorted))));
        ranges.list = Some((version, list.clone()));
        (version, list)
    }
}

fn listed(sorted: &[Span]) -> Vec<Listed> {
    let mut list: Vec<Listed> = Vec::with_capacity(sorted.len());
    for span in sorted {
        let mut wider = list.len().checked_sub(1).map_or(NO_WIDER, |last| last as u32);
        while wider != NO_WIDER && list[wider as usize].end <= span.end {
            wider = list[wider as usize].wider;
        }
        list.push(Listed { start: span.start, end: span.end, newest: span.newest, kind: span.kind, wider });
    }
    list
}

impl List {
    /// The one with the highest start, then the newest, that holds the bytes.
    fn holds(&self, address: u64, end: u64, uav: bool) -> Option<&Listed> {
        let list = &self.0[usize::from(uav)];
        let mut at = list.partition_point(|s| s.start <= address).checked_sub(1)?;
        while list[at].end < end {
            if list[at].wider == NO_WIDER {
                return None;
            }
            at = list[at].wider as usize;
        }
        Some(&list[at])
    }
}

/// A list a thread read last, and what it is of.
struct Kept {
    registry: u64,
    number: u64,
    version: u64,
    area: Arc<Area>,
    list: Arc<List>,
}

impl Kept {
    fn of(registry: u64, number: u64, area: Arc<Area>) -> Self {
        let (version, list) = area.list();
        Self { registry, number, version, area, list }
    }

    fn renewed(&mut self) -> &List {
        if self.area.version.load(Ordering::Acquire) != self.version {
            (self.version, self.list) = self.area.list();
        }
        &self.list
    }
}

const FILLED_BITS: u32 = 16;

const PAGE_BITS: u32 = 16;
const PAGES: usize = 4096;
const LONG: u64 = 1 << 20;
const ANSWERS: usize = 1024;

fn spread(key: u64, bits: u32) -> usize {
    (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (u64::BITS - bits)) as usize
}

/// Kind, start, length, and whether it is a written one.
type Found = Option<(&'static str, u64, u64, bool)>;

#[derive(Clone, Copy)]
struct Answer {
    registry: u64,
    address: u64,
    size: u64,
    seen: (u32, u32),
    found: Found,
}

thread_local! {
    static KNOWN: std::cell::RefCell<Vec<Answer>> = std::cell::RefCell::new(vec![
        Answer { registry: 0, address: 0, size: 0, seen: (0, 0), found: None };
        ANSWERS
    ]);
}

thread_local! {
    /// The long ranges, then the areas by their number.
    static LISTS: std::cell::RefCell<(Option<Kept>, Vec<Option<Kept>>)> =
        std::cell::RefCell::new((None, (0..KEPT).map(|_| None).collect()));
}

static ASKED: AtomicU64 = AtomicU64::new(0);
static ANSWERED: AtomicU64 = AtomicU64::new(0);

/// Handed on once in a while: a count all threads share is a cache line they
/// pull from each other.
fn count(known: bool) {
    thread_local!(static MINE: std::cell::Cell<[u64; 2]> = const { std::cell::Cell::new([0; 2]) });
    let [asked, answered] = MINE.get();
    let [asked, answered] = [asked + 1, answered + u64::from(known)];
    if asked < 256 {
        return MINE.set([asked, answered]);
    }
    ASKED.fetch_add(asked, Ordering::Relaxed);
    ANSWERED.fetch_add(answered, Ordering::Relaxed);
    MINE.set([0; 2]);
}

/// Questions, and those a thread knew the answer to, since the last call.
pub(super) fn take_counts() -> [u64; 2] {
    [&ASKED, &ANSWERED].map(|count| count.swap(0, Ordering::Relaxed))
}

impl Default for LiveGuestResources {
    fn default() -> Self {
        static IDS: AtomicU64 = AtomicU64::new(1);
        Self {
            shards: std::array::from_fn(|_| Shard::default()),
            sizes: Default::default(),
            clock: AtomicU64::new(0),
            pages: Box::new(std::array::from_fn(|_| AtomicU32::new(0))),
            long: AtomicU32::new(0),
            filled: (0..1 << FILLED_BITS).map(|_| AtomicU32::new(0)).collect(),
            areas: RwLock::default(),
            long_area: Arc::default(),
            id: IDS.fetch_add(1, Ordering::Relaxed),
        }
    }
}

/// The place of `address` among buckets of one size.
fn place(address: u64, step: usize) -> u64 {
    address.checked_shr(2 * step as u32).unwrap_or(0)
}

fn bucket(place: u64, step: usize, uav: bool) -> u64 {
    place << 7 | (step as u64) << 1 | u64::from(uav)
}

impl LiveGuestResources {
    fn shard(&self, bucket: u64) -> MutexGuard<'_, FastMap<u64, Vec<Span>>> {
        self.shards[spread(bucket, SHARD_BITS)].0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A range appeared or went. Under the lock of its bucket: an answer
    /// found without it carries the older count.
    fn changed(&self, start: u64, end: u64) {
        if end - start > LONG {
            self.long.fetch_add(1, Ordering::Release);
        } else {
            for page in start >> PAGE_BITS..=(end - 1) >> PAGE_BITS {
                self.pages[spread(page, PAGES.trailing_zeros())].fetch_add(1, Ordering::Release);
            }
        }
        EPOCH.fetch_add(1, Ordering::Release);
    }

    /// The areas a range lies in.
    fn areas_of(&self, start: u64, end: u64, mut each: impl FnMut(&Area)) {
        if end - start > LONG {
            return each(&self.long_area);
        }
        for number in start >> AREA_BITS..=(end - 1) >> AREA_BITS {
            let known = self.areas.read().unwrap_or_else(|e| e.into_inner()).get(&number).cloned();
            let area = known.unwrap_or_else(|| {
                self.areas.write().unwrap_or_else(|e| e.into_inner()).entry(number).or_default().clone()
            });
            each(&area);
        }
    }

    /// Whether any range has a byte of `[start, end)`.
    pub(super) fn meets(&self, start: u64, end: u64) -> bool {
        let there = |area: &Area| area.lock().sorted.iter().flatten().any(|s| s.start < end && start < s.end);
        if there(&self.long_area) {
            return true;
        }
        let near: Vec<Arc<Area>> = {
            let areas = self.areas.read().unwrap_or_else(|e| e.into_inner());
            (start >> AREA_BITS..=(end.max(start + 1) - 1) >> AREA_BITS).filter_map(|number| areas.get(&number).cloned()).collect()
        };
        near.iter().any(|area| there(area))
    }

    /// What [`Self::search`] says, from the lists.
    fn listed(&self, address: u64, size: u64) -> Found {
        let end = address.checked_add(size)?;
        LISTS.with_borrow_mut(|(long, near)| {
            if long.as_ref().is_none_or(|kept| kept.registry != self.id) {
                *long = Some(Kept::of(self.id, 0, self.long_area.clone()));
            }
            let long = long.as_mut()?.renewed();
            let number = address >> AREA_BITS;
            let near = &mut near[spread(number, KEPT.trailing_zeros())];
            if near.as_ref().is_none_or(|kept| kept.registry != self.id || kept.number != number) {
                // No area yet: nothing short lies there.
                let area = self.areas.read().unwrap_or_else(|e| e.into_inner()).get(&number).cloned();
                *near = area.map(|area| Kept::of(self.id, number, area));
            }
            let near = near.as_mut().map(Kept::renewed);
            [true, false].into_iter().find_map(|uav| {
                [near.and_then(|list| list.holds(address, end, uav)), long.holds(address, end, uav)]
                    .into_iter()
                    .flatten()
                    .max_by_key(|s| (s.start, s.newest))
                    .map(|s| (s.kind, s.start, s.end - s.start, uav))
            })
        })
    }

    fn insert(&self, start: u64, end: u64, kind: &'static str, uav: bool) {
        let step = size_step(end - start);
        let newest = self.clock.fetch_add(1, Ordering::Relaxed) + 1;
        self.areas_of(start, end, |area| area.insert(start, end, kind, uav, newest));
        let bucket = bucket(place(start, step), step, uav);
        let mut shard = self.shard(bucket);
        let spans = shard.entry(bucket).or_default();
        if let Some(span) = spans.iter_mut().find(|s| s.start == start && s.end == end && s.kind == kind) {
            span.count += 1;
            span.newest = span.newest.max(newest);
            return;
        }
        spans.push(Span { start, end, kind, count: 1, newest });
        self.filled[spread(bucket, FILLED_BITS)].fetch_add(1, Ordering::Release);
        if self.sizes[usize::from(uav)].load(Ordering::Acquire) >> step & 1 == 0 {
            self.sizes[usize::from(uav)].fetch_or(1 << step, Ordering::Release);
        }
        self.changed(start, end);
    }

    fn remove(&self, start: u64, end: u64, kind: &'static str, uav: bool) {
        self.areas_of(start, end, |area| area.remove(start, end, kind, uav));
        let step = size_step(end - start);
        let bucket = bucket(place(start, step), step, uav);
        let mut shard = self.shard(bucket);
        let Some(spans) = shard.get_mut(&bucket) else { return };
        let Some(index) = spans.iter().position(|s| s.start == start && s.end == end && s.kind == kind) else {
            return;
        };
        spans[index].count -= 1;
        if spans[index].count == 0 {
            spans.swap_remove(index);
            self.filled[spread(bucket, FILLED_BITS)].fetch_sub(1, Ordering::Release);
            if spans.is_empty() {
                shard.remove(&bucket);
            }
            drop(shard);
            self.changed(start, end);
            crate::guest::core_memory::readers::buffer_removed(start as usize, end as usize);
        }
    }

    /// The range that holds `size` bytes at `address`: a written one before
    /// any other, then the one that starts nearest, then the newest. Its
    /// kind, start, length, and whether it is a written one.
    ///
    /// Of two that start together a remembered answer may name the one that
    /// was newest when it was found.
    pub(super) fn find_covering(&self, address: u64, size: u64) -> Found {
        if crate::live::on(crate::live::Id::RangeLists) {
            return self.listed(address, size);
        }
        if !crate::live::on(crate::live::Id::RangeCache) {
            return self.search(address, size);
        }
        self.remembered(address, size)
    }

    fn remembered(&self, address: u64, size: u64) -> Found {
        // Before the search: what changes during it makes the answer old.
        let page = &self.pages[spread(address >> PAGE_BITS, PAGES.trailing_zeros())];
        let seen = (page.load(Ordering::Acquire), self.long.load(Ordering::Acquire));
        KNOWN.with_borrow_mut(|known| {
            let answer = &mut known[spread(address, ANSWERS.trailing_zeros())];
            let same = answer.registry == self.id && answer.address == address && answer.size == size;
            count(same && answer.seen == seen);
            if !same || answer.seen != seen {
                *answer = Answer { registry: self.id, address, size, seen, found: self.search(address, size) };
            }
            answer.found
        })
    }

    fn search(&self, address: u64, size: u64) -> Found {
        self.search_filtered(address, size, crate::live::on(crate::live::Id::RangeFilter))
    }

    fn search_filtered(&self, address: u64, size: u64, filter: bool) -> Found {
        let end = address.checked_add(size)?;
        for uav in [true, false] {
            let sizes = self.sizes[usize::from(uav)].load(Ordering::Acquire);
            let mut best: Option<((u64, u64), &'static str, u64)> = None;
            for step in size_step(size)..SIZES {
                if sizes >> step & 1 == 0 {
                    continue;
                }
                let near = place(address, step);
                for place in [Some(near), near.checked_sub(1)].into_iter().flatten() {
                    let bucket = bucket(place, step, uav);
                    if filter && self.filled[spread(bucket, FILLED_BITS)].load(Ordering::Acquire) == 0 {
                        continue;
                    }
                    for span in self.shard(bucket).get(&bucket).into_iter().flatten() {
                        let rank = (span.start, span.newest);
                        if span.start <= address && end <= span.end && best.is_none_or(|(known, ..)| rank > known) {
                            best = Some((rank, span.kind, span.end));
                        }
                    }
                }
            }
            if let Some(((start, _), kind, stop)) = best {
                return Some((kind, start, stop - start, uav));
            }
        }
        None
    }
}

/// Keeps a range registered for as long as its resource lives.
pub(super) struct GuestResourceToken {
    registry: Arc<LiveGuestResources>,
    start: u64,
    end: u64,
    kind: &'static str,
    uav: bool,
}

impl Drop for GuestResourceToken {
    fn drop(&mut self) {
        self.registry.remove(self.start, self.end, self.kind, self.uav);
    }
}

pub(super) fn register_guest_resource(
    registry: &Arc<LiveGuestResources>,
    start: u64,
    size: u64,
    kind: &'static str,
    uav: bool,
) -> Option<GuestResourceToken> {
    let end = start.checked_add(size).filter(|_| start != 0 && size != 0)?;
    registry.insert(start, end, kind, uav);
    Some(GuestResourceToken { registry: registry.clone(), start, end, kind, uav })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numbers(mut state: u64) -> impl FnMut(u64) -> u64 {
        move |below| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % below
        }
    }

    #[test]
    fn finds_what_a_plain_list_finds() {
        const KINDS: [&str; 3] = ["owned-buffer", "placed-buffer-view", "xmem-view"];
        let mut next = numbers(0x9e37_79b9_7f4a_7c15);
        let registry = Arc::new(LiveGuestResources::default());
        let mut list: Vec<(GuestResourceToken, u64)> = Vec::new();
        for turn in 0..20_000u64 {
            if list.len() > 300 || (!list.is_empty() && next(3) == 0) {
                list.swap_remove(next(list.len() as u64) as usize);
            } else {
                let start = 0x1_0000 + next(1 << 16) * 4;
                let size = if next(4) == 0 { 1 + next(1 << 18) } else { 16 << next(8) };
                let kind = KINDS[next(3) as usize];
                list.push((register_guest_resource(&registry, start, size, kind, next(3) == 0).unwrap(), turn));
            }
            let address = 0x1_0000 + next(1 << 18);
            let size = 1 + next(64);
            let expected = [true, false].into_iter().find_map(|uav| {
                list.iter()
                    .filter(|(t, _)| t.uav == uav && t.start <= address && address + size <= t.end)
                    .max_by_key(|(t, turn)| (t.start, *turn))
                    .map(|(t, _)| (t.kind, t.start, t.end - t.start, uav))
            });
            let found = registry.find_covering(address, size);
            // Of two that start together the one registered last counts, and
            // a range remembers the last time also when that one is gone.
            assert_eq!(found.map(|f| (f.1, f.3)), expected.map(|e| (e.1, e.3)), "turn {turn}");
            assert_eq!(registry.search_filtered(address, size, true), registry.search_filtered(address, size, false));
            assert_eq!(registry.listed(address, size), found, "turn {turn}, from the lists");
            for _ in 0..2 {
                let known = registry.remembered(address, size);
                assert_eq!(known.map(|f| (f.1, f.3)), found.map(|f| (f.1, f.3)), "turn {turn}, remembered");
            }
        }
        list.clear();
        assert!(registry.shards.iter().all(|shard| shard.0.lock().unwrap().is_empty()));
        assert!(registry.filled.iter().all(|n| n.load(Ordering::Relaxed) == 0));
        assert!(no_range_in_an_area(&registry));
    }

    fn no_range_in_an_area(registry: &LiveGuestResources) -> bool {
        let areas = registry.areas.read().unwrap();
        areas.values().chain([&registry.long_area]).all(|area| area.lock().sorted.iter().all(Vec::is_empty))
    }

    /// Ranges over the borders of a MiB, long ones and short ones, by address
    /// all over a GiB.
    #[test]
    fn lists_find_what_the_buckets_find() {
        let mut next = numbers(0x1234_5678_9abc_def1);
        let registry = Arc::new(LiveGuestResources::default());
        let mut held = Vec::new();
        for turn in 0..30_000u64 {
            let start = (1 << 32) + (next(64) << 20) + next(1 << 14) * 64;
            let size = [64 << next(10), 1 << 20, (1 << 20) + 1, 3 << 20, 40 << 20][next(5) as usize];
            held.push((start, register_guest_resource(&registry, start, size, ["a", "b"][next(2) as usize], next(4) == 0)));
            if held.len() > 400 {
                held.swap_remove(next(400) as usize);
            }
            for _ in 0..4 {
                let near = held[next(held.len() as u64) as usize].0;
                let (address, size) = (near + next(1 << 21), 1 << next(22));
                assert_eq!(registry.listed(address, size), registry.search(address, size), "turn {turn}");
                let any = held.iter().filter_map(|(_, token)| token.as_ref()).any(|t| t.start < address + size && address < t.end);
                assert_eq!(registry.meets(address, address + size), any, "turn {turn}, any of it");
            }
        }
        held.clear();
        assert!(no_range_in_an_area(&registry));
    }

    /// What a question costs with 20,000 ranges, as it was and from the lists.
    #[test]
    #[ignore = "a speed"]
    fn lists_speed() {
        let mut next = numbers(0x51ed_270b_9f3c_1a77);
        let registry = Arc::new(LiveGuestResources::default());
        let _held: Vec<_> = (0..20_000)
            .map(|_| {
                let start = (1 << 32) + next(1 << 18) * 0x1000;
                register_guest_resource(&registry, start, 64 << next(18), "x", next(8) == 0)
            })
            .collect();
        let asked: Vec<u64> = (0..4_500).map(|_| (1 << 32) + next(1 << 30)).collect();
        for (name, find) in [
            ("buckets", (|r, a| r.search_filtered(a, 4, true)) as fn(&LiveGuestResources, u64) -> Found),
            ("lists", |r, a| r.listed(a, 4)),
        ] {
            for turn in 0..3 {
                let begin = std::time::Instant::now();
                let found = asked.iter().filter(|&&a| find(&registry, a).is_some()).count();
                println!("{name} turn {turn}: {:.2} ms for 4,500, found {found}", begin.elapsed().as_secs_f64() * 1e3);
            }
        }
    }

    #[test]
    fn the_newest_of_two_that_start_together() {
        let registry = Arc::new(LiveGuestResources::default());
        let _short = register_guest_resource(&registry, 0x1000, 0x100, "a", false);
        let long = register_guest_resource(&registry, 0x1000, 0x4000, "b", false);
        assert_eq!(registry.find_covering(0x1010, 4), Some(("b", 0x1000, 0x4000, false)));
        let _again = register_guest_resource(&registry, 0x1000, 0x100, "a", false);
        assert_eq!(registry.find_covering(0x1010, 4), Some(("a", 0x1000, 0x100, false)));
        assert_eq!(registry.find_covering(0x1200, 4), Some(("b", 0x1000, 0x4000, false)));
        drop(long);
        assert_eq!(registry.find_covering(0x1200, 4), None);
        let _written = register_guest_resource(&registry, 0x800, 0x1000, "c", true);
        assert_eq!(registry.find_covering(0x1010, 4), Some(("c", 0x800, 0x1000, true)), "a written one goes first");
    }

    #[test]
    fn threads_register_side_by_side() {
        let registry = Arc::new(LiveGuestResources::default());
        std::thread::scope(|scope| {
            for thread in 0..8u64 {
                let registry = &registry;
                scope.spawn(move || {
                    let mut next = numbers(thread * 77 + 5);
                    let mut held = Vec::new();
                    for _ in 0..20_000 {
                        let start = 0x1000 + next(512) * 64;
                        held.push(register_guest_resource(registry, start, 64 << next(6), "x", next(2) == 0));
                        assert!(registry.search(start, 4).is_some());
                        assert!(registry.listed(start, 4).is_some());
                        assert!(registry.remembered(start, 4).is_some());
                        if held.len() > 40 {
                            held.swap_remove(next(40) as usize);
                        }
                    }
                });
            }
        });
        assert!(registry.shards.iter().all(|shard| shard.0.lock().unwrap().is_empty()));
    }
}
