//! Core memory model, part A step 1 (`OLDWOLF_CORE_MEMORY=1`).
//!
//! Every title physical-page section is imported into Vulkan ONCE, through a
//! canonical view of its own (`Buffer::from_direct_xmem`), so the title's own
//! views can be remapped, protected or freed without touching the imported
//! pages. A guest range inside one title view resolves to
//! (section buffer, section offset): no discovery, no copy, no upload.
//!
//! Hot path: `resolve` reads a per-thread snapshot of the view table and only
//! takes a lock when the table changed since that thread last looked (XMem
//! map/unmap) or on a section's first import.

use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap},
    sync::{
        Arc, Mutex, OnceLock, RwLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

use anyhow::{Context, Result};

use crate::{
    gpu::Gpu,
    memory::{Buffer, SectionRange},
};

#[path = "core_hot.rs"]
pub(crate) mod hot;
#[path = "after_use.rs"]
pub(crate) mod after_use;
#[path = "beside.rs"]
pub(crate) mod beside;
#[path = "bind_clock.rs"]
pub(crate) mod bind_clock;
#[path = "view_cursor.rs"]
mod view_cursor;
#[path = "readers.rs"]
pub(crate) mod readers;
#[path = "released.rs"]
pub(crate) mod released;

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    #[cfg(test)]
    if tests::FORCE.with(std::cell::Cell::get) {
        return true;
    }
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_CORE_MEMORY").is_some_and(|v| v == "1"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct View {
    pub(crate) end: usize,
    pub(crate) section: usize,
    pub(crate) offset: u64,
}

struct Section {
    size: u64,
    alive: Arc<AtomicBool>,
    /// The import; taken out again when it sits idle over the budget
    /// (`evict_idle`), and made anew on the next resolve.
    buffer: RwLock<Option<Arc<Buffer>>>,
    /// `TICK` at its last resolve (or bind), for idle eviction.
    last_use: AtomicU64,
    /// The import failed once: its ranges stay on the old path (callers
    /// fall back on `None`), with no retry per command.
    failed: AtomicBool,
    /// Per 64 KiB page: its views, and the VRAM copy of it (`hot`).
    shown: Box<[hot::Shown]>,
}

/// A title placeholder reservation that 64 KiB physical pages are mapped
/// into (`XMemMapPhysicalPages`, one view per page run): one sparse buffer for
/// all of it, the section imports bound in page by page, so a range that
/// crosses page views still has one GPU address and no copy.
struct Region {
    base: usize,
    end: usize,
    buffer: OnceLock<Arc<Buffer>>,
    /// Section imports bound into the sparse buffer, kept while any of its
    /// pages is bound to them (released once none is, see `bind_pending`).
    held: Mutex<HashMap<usize, Arc<Buffer>>>,
    /// What each page of the sparse buffer is bound to now (section 0:
    /// scratch), as the binds made so far left it.
    current: Mutex<BTreeMap<usize, View>>,
    /// How many views of each section are in `current`, taken behind it.
    pieces: Mutex<HashMap<usize, u32>>,
    /// A bind could not be made (misaligned view, failed import): ranges
    /// here go back to the old path.
    broken: AtomicBool,
    /// Its sparse buffer has been bound once (fully: views + scratch), so a
    /// later bind replaces pages that submitted work may still read.
    bound: AtomicBool,
    /// Its sparse buffer was made with residency (`CORE_NULL_PAGES` on at
    /// first use, device allows it): pages with no view may stay unbound.
    residency: AtomicBool,
    /// Its pages in `hot`, from its first GPU use on.
    area: OnceLock<u32>,
    /// Where the card may read by an address it was given.
    marks: readers::Marks,
    /// The pages of all buffers the card was given.
    given: readers::Pages,
    /// Per-page lifetime stamps `(frame << 32) | work` for `UNREAD_PAGES_LIFETIME`.
    given_stamps: readers::Stamps,
    /// Per-page lifetime stamps for known-length readers only (`to - from > 4 || is_cbv`
    /// or `span`/`buffer_removed`), excluding `NO_LENGTH` 16 MiB root-address blasts.
    given_known_stamps: readers::Stamps,
}

impl Region {
    fn break_up(&self) {
        self.broken.store(true, Ordering::Release);
        BREAKS.fetch_add(1, Ordering::Release);
    }
}

pub(crate) const SPARSE_PAGE: usize = 0x1_0000;

/// Committed title memory only the GPU reaches (`MemoryEvent::Placed`,
/// `OLDWOLF_CORE_VRAM=1`): one device-local buffer, zero-filled on the GPU
/// before its first use. The CPU has no view of it (as on the console).
struct Placed {
    base: usize,
    end: usize,
    buffer: OnceLock<Arc<Buffer>>,
}

/// Views by start address, split in 16 MiB chunks that snapshots share: a
/// snapshot copies only the chunk list, and a remap after it copies only the
/// chunk it touches (was the whole map: 16 ms per rebuild at 100k views).
/// Views never overlap; empty chunks are dropped.
#[derive(Clone, Default, Debug, PartialEq)]
pub(crate) struct ViewMap {
    /// By 512 MiB, then by 16 MiB: a copy of the map takes a handful of
    /// counts, and a change after it copies one group and one chunk.
    groups: Sorted<Arc<ViewGroup>>,
    len: usize,
}

type ViewGroup = Sorted<Arc<Sorted<View>>>;

/// A small map, its entries side by side by key: a look is one search in one
/// piece of memory. The recorders spent 4 % on the nodes of trees here.
#[derive(Clone, Debug, PartialEq)]
struct Sorted<V>(Vec<(usize, V)>);

impl<V> Default for Sorted<V> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<V> Sorted<V> {
    /// How many keys are below `key`.
    fn below(&self, key: usize) -> usize {
        self.0.partition_point(|entry| entry.0 < key)
    }

    fn find(&self, key: usize) -> Result<usize, usize> {
        let at = self.below(key);
        if self.0.get(at).is_some_and(|entry| entry.0 == key) { Ok(at) } else { Err(at) }
    }

    fn get(&self, key: usize) -> Option<&V> {
        self.find(key).ok().map(|at| &self.0[at].1)
    }

    fn get_mut(&mut self, key: usize) -> Option<&mut V> {
        self.find(key).ok().map(|at| &mut self.0[at].1)
    }

    fn insert(&mut self, key: usize, value: V) -> Option<V> {
        match self.find(key) {
            Ok(at) => Some(std::mem::replace(&mut self.0[at].1, value)),
            Err(at) => {
                self.0.insert(at, (key, value));
                None
            }
        }
    }

    fn or_default(&mut self, key: usize) -> &mut V
    where
        V: Default,
    {
        let at = self.find(key).unwrap_or_else(|at| {
            self.0.insert(at, (key, V::default()));
            at
        });
        &mut self.0[at].1
    }

    fn remove(&mut self, key: usize) -> Option<V> {
        self.find(key).ok().map(|at| self.0.remove(at).1)
    }

    /// Those with keys in `[from, to)`.
    fn between(&self, from: usize, to: usize) -> &[(usize, V)] {
        let first = self.below(from);
        &self.0[first..self.below(to).max(first)]
    }

    /// Those with keys up to `last`.
    fn up_to(&self, last: usize) -> &[(usize, V)] {
        &self.0[..self.0.partition_point(|entry| entry.0 <= last)]
    }
}

const VIEW_CHUNK_SHIFT: u32 = 24;
const VIEW_GROUP_SHIFT: u32 = 29;

impl ViewMap {
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub(crate) fn get(&self, at: &usize) -> Option<&View> {
        self.groups.get(at >> VIEW_GROUP_SHIFT)?.get(at >> VIEW_CHUNK_SHIFT)?.get(*at)
    }

    pub(crate) fn insert(&mut self, at: usize, view: View) {
        let group = Arc::make_mut(self.groups.or_default(at >> VIEW_GROUP_SHIFT));
        let chunk = Arc::make_mut(group.or_default(at >> VIEW_CHUNK_SHIFT));
        if chunk.insert(at, view).is_none() {
            self.len += 1;
        }
    }

    pub(crate) fn remove(&mut self, at: &usize) -> Option<View> {
        let key = at >> VIEW_CHUNK_SHIFT;
        let group = self.groups.get_mut(at >> VIEW_GROUP_SHIFT)?;
        group.get(key)?.get(*at)?;
        let chunks = Arc::make_mut(group);
        let chunk = Arc::make_mut(chunks.get_mut(key)?);
        let view = chunk.remove(*at);
        if chunk.0.is_empty() {
            chunks.remove(key);
            if chunks.0.is_empty() {
                self.groups.remove(at >> VIEW_GROUP_SHIFT);
            }
        }
        self.len -= 1;
        view
    }

    /// The last view starting at or before `address`.
    pub(crate) fn at_or_before(&self, address: usize) -> Option<(usize, View)> {
        for (_, group) in self.groups.up_to(address >> VIEW_GROUP_SHIFT).iter().rev() {
            for (_, chunk) in group.up_to(address >> VIEW_CHUNK_SHIFT).iter().rev() {
                if let Some(&found) = chunk.up_to(address).last() {
                    return Some(found);
                }
            }
        }
        None
    }

    /// Views starting in `[start, end)`, in address order.
    pub(crate) fn range(&self, start: usize, end: usize) -> impl Iterator<Item = (usize, View)> + '_ {
        let end = end.max(start);
        let past = move |shift: u32| ((end.max(1) - 1) >> shift) + 1;
        self.groups
            .between(start >> VIEW_GROUP_SHIFT, past(VIEW_GROUP_SHIFT))
            .iter()
            .flat_map(move |(_, group)| group.between(start >> VIEW_CHUNK_SHIFT, past(VIEW_CHUNK_SHIFT)))
            .flat_map(move |(_, chunk)| chunk.between(start, end).iter().copied())
    }

    /// Views starting before `end`, from the highest address down.
    fn before_rev(&self, end: usize) -> impl Iterator<Item = (usize, View)> + '_ {
        let last = end.saturating_sub(1);
        self.groups
            .up_to(last >> VIEW_GROUP_SHIFT)
            .iter()
            .rev()
            .flat_map(move |(_, group)| group.up_to(last >> VIEW_CHUNK_SHIFT).iter().rev())
            .flat_map(move |(_, chunk)| chunk.between(0, end).iter().rev().copied())
    }

    pub(crate) fn retain(&mut self, mut keep: impl FnMut(&usize, &View) -> bool) {
        let mut len = 0;
        self.groups.0.retain_mut(|(_, group)| {
            if group.0.iter().any(|(_, chunk)| chunk.0.iter().any(|(at, view)| !keep(at, view))) {
                Arc::make_mut(group).0.retain_mut(|(_, chunk)| {
                    if chunk.0.iter().any(|(at, view)| !keep(at, view)) {
                        Arc::make_mut(chunk).0.retain(|(at, view)| keep(at, view));
                    }
                    !chunk.0.is_empty()
                });
            }
            len += group.0.iter().map(|(_, chunk)| chunk.0.len()).sum::<usize>();
            !group.0.is_empty()
        });
        self.len = len;
    }
}

/// By handle, which a multiplication spreads well enough.
type Sections = HashMap<usize, Arc<Section>, std::hash::BuildHasherDefault<HandleHasher>>;

#[derive(Default)]
struct HandleHasher(u64);

impl std::hash::Hasher for HandleHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        bytes.iter().for_each(|&byte| self.write_usize(usize::from(byte)));
    }

    fn write_usize(&mut self, handle: usize) {
        let mixed = (self.0 ^ handle as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 = mixed ^ mixed >> 32;
    }
}

/// The views change all the time and are shared by chunk, the rest seldom does
/// and is shared as a whole: copied when it changes under a snapshot.
#[derive(Default)]
struct Table {
    views: ViewMap,
    sections: Arc<Sections>,
    regions: Arc<BTreeMap<usize, Arc<Region>>>,
    placed: Arc<BTreeMap<usize, Arc<Placed>>>,
}

#[derive(Clone, Default)]
struct Snapshot {
    views: Arc<ViewMap>,
    sections: Arc<Sections>,
    regions: Arc<BTreeMap<usize, Arc<Region>>>,
    placed: Arc<BTreeMap<usize, Arc<Placed>>>,
}

/// Placed buffers made since the last submit: zero-filled by the next one,
/// on the GPU, before its batches run.
static FILLS: Mutex<Vec<Arc<Buffer>>> = Mutex::new(Vec::new());
/// Freed placed buffers: recorded work may still use them.
static PLACED_GRAVE: Mutex<Vec<Arc<Placed>>> = Mutex::new(Vec::new());
pub(crate) static PLACED_BYTES: AtomicU64 = AtomicU64::new(0);

/// One page-run (re)bind into a region's sparse buffer; `None` unbinds.
struct Bind {
    region: Arc<Region>,
    start: usize,
    end: usize,
    target: Option<(usize, u64)>,
    /// Queued directly by `view_mapped` (`XMemMapPhysicalPages`) outside `in_order`.
    unordered: bool,
}

static PENDING: Mutex<Vec<Bind>> = Mutex::new(Vec::new());
static HAS_PENDING: AtomicBool = AtomicBool::new(false);
/// The next binds are behind work that uses the pages as they were.
static BEHIND_WORK: AtomicBool = AtomicBool::new(false);

/// Binds a title queue makes when it gets there (`CopyPageMappingsBatchX`).
struct Ordered {
    id: u64,
    /// The addresses it maps: sorted, apart, neighbours joined.
    ranges: Vec<(usize, usize)>,
    /// The mapping is being made; its binds come here.
    open: bool,
    binds: Vec<Bind>,
    /// The ends of views it cut: unmapped with the middle, to be mapped
    /// again as they were. The GPU has them all the time.
    beside: Vec<Bind>,
}

impl Bind {
    fn part(&self, start: usize, end: usize) -> Bind {
        let target = self.target.map(|(section, offset)| (section, offset + (start - self.start) as u64));
        Bind { region: self.region.clone(), start, end, target, unordered: self.unordered }
    }

    fn meets(&self, other: &Bind) -> bool {
        Arc::ptr_eq(&self.region, &other.region) && self.start < other.end && other.start < self.end
    }
}

/// Takes the addresses of `new` out of `list`.
fn cut(list: &mut Vec<Bind>, new: &Bind) {
    let mut at = 0;
    while at < list.len() {
        let bind = &list[at];
        if !bind.meets(new) {
            at += 1;
            continue;
        }
        let ends = [(bind.start, new.start), (new.end, bind.end)];
        let rest: Vec<_> = ends.into_iter().filter(|&(a, b)| a < b).map(|(a, b)| bind.part(a, b)).collect();
        let kept = rest.len();
        list.splice(at..=at, rest);
        at += kept;
    }
}

static ORDERED: Mutex<Vec<Ordered>> = Mutex::new(Vec::new());
static ORDERED_COUNT: AtomicU64 = AtomicU64::new(0);

fn ordered() -> std::sync::MutexGuard<'static, Vec<Ordered>> {
    ORDERED.lock().unwrap_or_else(|p| p.into_inner())
}

/// Runs `map`, which maps `ranges` for the title, and keeps the page binds
/// of the GPU apart for [`bind_ordered`]: work already on the queues still
/// uses the pages as they are. The number is `None` when there are none.
pub(crate) fn in_order<R>(ranges: impl Iterator<Item = (u64, u64)>, map: impl FnOnce() -> R) -> (R, Option<u64>) {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let mut wanted: Vec<_> = ranges.map(|(at, len)| (at as usize, (at + len) as usize)).collect();
    wanted.sort_unstable();
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(wanted.len());
    for (start, end) in wanted {
        match ranges.last_mut() {
            Some(last) if last.1 >= start => last.1 = last.1.max(end),
            _ => ranges.push((start, end)),
        }
    }
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    ordered().push(Ordered { id, ranges, open: true, binds: Vec::new(), beside: Vec::new() });
    ORDERED_COUNT.fetch_add(1, Ordering::AcqRel);
    let done = map();
    let mut list = ordered();
    let at = list.iter().position(|o| o.id == id).expect("just made");
    for gone in std::mem::take(&mut list[at].beside) {
        let gone = Bind { target: None, ..gone };
        list.iter_mut().filter(|o| !o.open).for_each(|o| cut(&mut o.binds, &gone));
        PENDING.lock().unwrap_or_else(|p| p.into_inner()).push(gone);
        HAS_PENDING.store(true, Ordering::Release);
    }
    if list[at].binds.is_empty() {
        list.remove(at);
        ORDERED_COUNT.fetch_sub(1, Ordering::AcqRel);
        return (done, None);
    }
    list[at].open = false;
    (done, Some(id))
}

/// The queue is at the mapping `id`: its binds go in front of the next
/// submit and behind everything submitted. Returns the addresses.
pub(crate) fn bind_ordered(id: u64) -> Vec<(u64, u64)> {
    let Some(mut taken) = drop_ordered(id) else { return Vec::new() };
    if !taken.binds.is_empty() {
        for bind in &mut taken.binds {
            bind.unordered = false;
        }
        let mut pending = PENDING.lock().unwrap_or_else(|p| p.into_inner());
        BEHIND_WORK.store(true, Ordering::Release);
        after_use::note(&taken.binds);
        pending.extend(taken.binds);
        HAS_PENDING.store(true, Ordering::Release);
    }
    taken.ranges.iter().map(|&(start, end)| (start as u64, (end - start) as u64)).collect()
}

/// The queue will not get there.
pub(crate) fn forget_ordered(id: u64) {
    drop_ordered(id);
}

fn drop_ordered(id: u64) -> Option<Ordered> {
    let mut list = ordered();
    let at = list.iter().position(|o| o.id == id)?;
    ORDERED_COUNT.fetch_sub(1, Ordering::AcqRel);
    Some(list.remove(at))
}

/// What is left of a bind for the GPU to have at once. A mapping being made
/// in order takes the pages it is about, also out of the middle of a view
/// that is unmapped whole; the ends of that view come back as they `were`
/// and are left alone. The rest the title maps itself, and that is newer
/// than the mappings that wait for their queue.
fn left_of(new: Bind, was: Option<(usize, u64)>) -> Vec<Bind> {
    let mut list = ordered();
    let mut left = vec![(new.start, new.end)];
    for open in list.iter_mut().filter(|o| o.open) {
        let mut rest = Vec::new();
        let before = open.binds.len();
        for (start, end) in left {
            let mut at = start;
            let first = open.ranges.partition_point(|r| r.1 <= start);
            for &(from, to) in open.ranges[first..].iter().take_while(|r| r.0 < end) {
                let (from, to) = (from.max(at), to.min(end));
                if at < from {
                    rest.push((at, from));
                }
                open.binds.push(new.part(from, to));
                at = to;
            }
            if at < end {
                rest.push((at, end));
            }
        }
        left = rest;
        if new.target.is_none() && was.is_some() && open.binds.len() > before {
            let view = Bind { target: was, region: new.region.clone(), ..new };
            open.beside.extend(left.drain(..).map(|(a, b)| view.part(a, b)));
        }
    }
    let mut out = Vec::new();
    for (start, end) in left {
        let bind = new.part(start, end);
        let mut same = false;
        for open in list.iter_mut().filter(|o| o.open) {
            same |= bind.target.is_some()
                && open.beside.iter().any(|b| {
                    b.meets(&bind) && b.start <= start && end <= b.end && b.part(start, end).target == bind.target
                });
            cut(&mut open.beside, &bind);
        }
        if same {
            continue;
        }
        list.iter_mut().filter(|o| !o.open).for_each(|o| cut(&mut o.binds, &bind));
        out.push(bind);
    }
    out
}

/// Freed regions: their sparse buffers may still be in recorded work, so
/// they and the imports bound in them stay (placeholder frees are rare).
static GRAVE: Mutex<Vec<Arc<Region>>> = Mutex::new(Vec::new());

/// Submits seen so far (bumped by `housekeep`): the clock idle eviction
/// counts in.
static TICK: AtomicU64 = AtomicU64::new(0);
/// Every section import made, weakly, with its size: live bytes are the ones
/// still held by anything (a section, a region, recorded work, `RETIRED`).
static LIVE: Mutex<Vec<(std::sync::Weak<Buffer>, u64)>> = Mutex::new(Vec::new());
/// Bytes of section imports still alive, recounted by `housekeep` (and
/// raised on each import). `IMPORTED_BYTES` only ever grows.
pub(crate) static LIVE_BYTES: AtomicU64 = AtomicU64::new(0);
/// Imports a region let go (none of its pages bound to them any more).
pub(crate) static HELD_RELEASED: AtomicU64 = AtomicU64::new(0);
/// Idle section imports taken out over the budget.
pub(crate) static EVICTED: AtomicU64 = AtomicU64::new(0);
pub(crate) static EVICTED_BYTES: AtomicU64 = AtomicU64::new(0);
/// Idle candidates skipped because something else still holds the import
/// (a region, recorded work, a cache).
pub(crate) static EVICT_PINNED: AtomicU64 = AtomicU64::new(0);
/// Retired lists freed once the GPU was past them.
pub(crate) static RETIRED_FREED: AtomicU64 = AtomicU64::new(0);

/// What recorded work may still use, let go of: freed once the work and
/// bind timelines reach the values handed out when it was let go.
#[derive(Default)]
#[allow(dead_code, reason = "held only to be dropped once the GPU is past them")]
struct Retiring {
    buffers: Vec<Arc<Buffer>>,
    regions: Vec<Arc<Region>>,
    placed: Vec<Arc<Placed>>,
}

struct Retired {
    device: ash::vk::Device,
    work: u64,
    bind: u64,
    /// The last bind of the queue beside.
    beside: u64,
    _what: Retiring,
}

static RETIRED: Mutex<Vec<Retired>> = Mutex::new(Vec::new());

fn retire(gpu: &Gpu, what: Retiring) {
    let device = gpu.device.handle();
    let work = WORK
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .iter()
        .find(|(d, _, _)| *d == device)
        .map_or(0, |&(_, _, v)| v);
    let bind = BIND_VALUE.load(Ordering::Acquire);
    RETIRED.lock().unwrap_or_else(|p| p.into_inner()).push(Retired { device, work, bind, beside: beside::last(device), _what: what });
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

/// Live section imports allowed before idle ones are taken out
/// (`OLDWOLF_CORE_IMPORT_BUDGET_MB`, default 4096; 0: never).
fn budget() -> u64 {
    static BUDGET: OnceLock<u64> = OnceLock::new();
    #[cfg(test)]
    if let Some(b) = tests::BUDGET.with(std::cell::Cell::get) {
        return b;
    }
    *BUDGET.get_or_init(|| env_u64("OLDWOLF_CORE_IMPORT_BUDGET_MB", 4096) << 20)
}

/// Submits an import must go unresolved before it may be taken out
/// (`OLDWOLF_CORE_IMPORT_IDLE`, default 300).
fn idle() -> u64 {
    static IDLE: OnceLock<u64> = OnceLock::new();
    #[cfg(test)]
    if let Some(i) = tests::IDLE.with(std::cell::Cell::get) {
        return i;
    }
    *IDLE.get_or_init(|| env_u64("OLDWOLF_CORE_IMPORT_IDLE", 300).max(2))
}

/// Once per submit, under the submit lock: frees what the GPU is past,
/// retires freed regions and placed buffers, and every 32 submits recounts
/// live import bytes and takes idle imports out while over the budget.
pub(crate) fn housekeep(gpu: &Gpu) {
    let tick = TICK.fetch_add(1, Ordering::Relaxed) + 1;
    let device = gpu.device.handle();
    {
        let regions = std::mem::take(&mut *GRAVE.lock().unwrap_or_else(|p| p.into_inner()));
        let placed = std::mem::take(&mut *PLACED_GRAVE.lock().unwrap_or_else(|p| p.into_inner()));
        if !regions.is_empty() || !placed.is_empty() {
            retire(gpu, Retiring { regions, placed, ..Retiring::default() });
        }
    }
    if RETIRED.lock().unwrap_or_else(|p| p.into_inner()).iter().any(|r| r.device == device) {
        let counter = |s: Option<ash::vk::Semaphore>| {
            // SAFETY: plain query on our own semaphore.
            s.map_or(u64::MAX, |s| unsafe { gpu.device.get_semaphore_counter_value(s) }.unwrap_or(0))
        };
        let bind_sem = BIND_SEMAPHORES.lock().unwrap_or_else(|p| p.into_inner()).iter().find(|(d, _, _, _)| *d == device).map(|&(_, s, _, _)| s);
        let work_done = last_work(gpu).map_or(u64::MAX, |_| work_counter(gpu));
        let bind_done = counter(bind_sem);
        let beside_done = beside::done(gpu);
        let freed: Vec<Retired> = {
            let mut list = RETIRED.lock().unwrap_or_else(|p| p.into_inner());
            let (done, wait): (Vec<Retired>, Vec<Retired>) = std::mem::take(&mut *list)
                .into_iter()
                .partition(|r| r.device == device && r.work <= work_done && r.bind <= bind_done && r.beside <= beside_done);
            *list = wait;
            done
        };
        RETIRED_FREED.fetch_add(freed.len() as u64, Ordering::Relaxed);
        drop(freed);
    }
    if !tick.is_multiple_of(32) {
        return;
    }
    let live = recount_live();
    let budget = budget();
    if budget > 0 && live > budget {
        evict_idle(gpu, live - budget, tick);
    }
}

fn recount_live() -> u64 {
    let mut list = LIVE.lock().unwrap_or_else(|p| p.into_inner());
    list.retain(|(w, _)| w.strong_count() > 0);
    let live = list.iter().map(|(_, size)| size).sum();
    LIVE_BYTES.store(live, Ordering::Relaxed);
    live
}

/// Takes out idle section imports, the longest unused first, until `over`
/// bytes are let go. Only an import that nothing but its section holds (no
/// region binds it, no recorded work keeps it), unused for `idle()`
/// submits; it goes to `RETIRED` and is made again on its next resolve.
fn evict_idle(gpu: &Gpu, over: u64, tick: u64) {
    let idle = idle();
    let mut candidates: Vec<(u64, Arc<Section>)> = {
        let guard = TABLE.read().unwrap_or_else(|p| p.into_inner());
        let Some(t) = guard.as_ref() else { return };
        t.sections
            .values()
            .filter(|s| tick.saturating_sub(s.last_use.load(Ordering::Relaxed)) >= idle)
            .filter(|s| s.buffer.read().unwrap_or_else(|p| p.into_inner()).is_some())
            .map(|s| (s.last_use.load(Ordering::Relaxed), s.clone()))
            .collect()
    };
    candidates.sort_by_key(|(used, _)| *used);
    let mut freed = 0u64;
    let mut buffers = Vec::new();
    for (_, section) in candidates {
        if freed >= over {
            break;
        }
        let mut slot = section.buffer.write().unwrap_or_else(|p| p.into_inner());
        // Re-checked under the write lock: a resolve in between stamps first.
        if tick.saturating_sub(section.last_use.load(Ordering::Relaxed)) < idle {
            continue;
        }
        match slot.as_ref() {
            Some(buffer) if Arc::strong_count(buffer) == 1 => {
                if let Some(buffer) = slot.take() {
                    // Caches that keep a Weak (the read-only root cache, a
                    // buffer descriptor's source, queued in-place roots)
                    // check `is_dead` on upgrade: they miss and resolve
                    // again, never hand out an import about to be freed.
                    buffer.invalidate_import();
                    freed += section.size;
                    buffers.push(buffer);
                }
            }
            Some(_) => {
                EVICT_PINNED.fetch_add(1, Ordering::Relaxed);
            }
            None => {}
        }
    }
    if buffers.is_empty() {
        return;
    }
    EVICTED.fetch_add(buffers.len() as u64, Ordering::Relaxed);
    EVICTED_BYTES.fetch_add(freed, Ordering::Relaxed);
    {
        // Not while somebody changes the table, see `moved`.
        let _table = TABLE.read().unwrap_or_else(|p| p.into_inner());
        changed();
    }
    retire(gpu, Retiring { buffers, ..Retiring::default() });
}

pub(crate) static BINDS: AtomicU64 = AtomicU64::new(0);
/// Binds that replaced live pages and so waited for the queue to go idle.
pub(crate) static REBIND_WAITS: AtomicU64 = AtomicU64::new(0);

/// Every queue submit with core memory on goes through `submit_infos` under
/// this lock (the lane submitter and the old paths hold different locks of
/// their own): binds, fills and submits reach the one queue in order, and
/// the bind timeline only ever signals increasing values.
static SUBMIT: Mutex<()> = Mutex::new(());

/// Whether somebody submits or binds right now.
pub(crate) fn submit_taken() -> bool {
    matches!(SUBMIT.try_lock(), Err(std::sync::TryLockError::WouldBlock))
}

/// Whether a writer holds the core-memory mapping table right now.
pub(crate) fn table_taken() -> bool {
    matches!(TABLE.try_read(), Err(std::sync::TryLockError::WouldBlock))
}

/// Whether the hot-VRAM lock is held right now.
pub(crate) fn hot_taken() -> bool {
    hot::taken()
}

/// Whether `own-vram` holds its exchange lock (`SHOP`) right now.
pub(crate) fn shop_taken() -> bool {
    hot::shop_taken()
}

/// Whether the beside sparse-bind lock is held right now.
pub(crate) fn beside_taken() -> bool {
    beside::taken()
}

pub(crate) fn submit_lock() -> std::sync::MutexGuard<'static, ()> {
    SUBMIT.lock().unwrap_or_else(|p| p.into_inner())
}

fn queue_idle_lock_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_QUEUE_IDLE_LOCK").is_none_or(|v| v != "0"))
}

/// Serializes `vkQueueWaitIdle` on `gpu.queue` / `gpu.lanes` against concurrent
/// sparse binds and `own-vram` submits (`OLDWOLF_QUEUE_IDLE_LOCK=0` reverts).
pub(crate) fn queue_idle_lock() -> Option<std::sync::MutexGuard<'static, ()>> {
    (enabled() && queue_idle_lock_enabled()).then(submit_lock)
}

pub(super) fn sparse_bind_diag() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_SPARSE_BIND_DIAG").is_none_or(|v| v != "0"))
}

fn format_sparse_bind_error(
    lane: &str,
    error: ash::vk::Result,
    regions: usize,
    pieces: usize,
    waits: usize,
    elapsed_ns: u64,
    probe: Option<std::result::Result<u64, ash::vk::Result>>,
) -> (String, bool) {
    let probe_lost = matches!(probe, Some(Err(ash::vk::Result::ERROR_DEVICE_LOST)));
    let lost = error == ash::vk::Result::ERROR_DEVICE_LOST || probe_lost;
    let probe_text = match probe {
        Some(Ok(v)) => format!("ok({v})"),
        Some(Err(e)) => format!("err({e:?})"),
        None => "none".to_string(),
    };
    let line = format!(
        "oldwolf core memory sparse bind failed | {lane}{error:?} ms={:.2} regions={regions} pieces={pieces} waits={waits} sem={probe_text} lost={lost}",
        elapsed_ns as f64 / 1e6,
    );
    (line, lost)
}

/// Logs sparse bind failure context, probes the timeline semaphore to tell
/// whether the device is already lost, and reports to `gpu.faults` on loss.
/// Returns `true` when the device appears lost.
pub(super) fn report_sparse_bind_error(
    gpu: &Gpu,
    lane: &'static str,
    error: ash::vk::Result,
    semaphore: Option<ash::vk::Semaphore>,
    regions: usize,
    pieces: usize,
    waits: usize,
    elapsed_ns: u64,
) -> bool {
    if !sparse_bind_diag() {
        eprintln!("oldwolf core memory sparse bind failed | {lane}{error:?}");
        return false;
    }
    // SAFETY: plain read-only query of our own timeline semaphore.
    let probe = semaphore.map(|s| unsafe { gpu.device.get_semaphore_counter_value(s) });
    let (line, lost) = format_sparse_bind_error(lane, error, regions, pieces, waits, elapsed_ns, probe);
    eprintln!("{line}");
    if lost {
        let op = if lane.is_empty() { "vkQueueBindSparse(main)" } else { "vkQueueBindSparse(beside)" };
        gpu.faults.report(op, |out| {
            let _ = std::io::Write::write_fmt(out, format_args!("{line}\n"));
        });
    }
    lost
}

/// Scratch memory that every page of a region's sparse buffer without a live
/// title view is bound to (unmapped, not yet mapped, unbound): the buffer is
/// created without sparse residency, so it must be fully bound whenever the
/// GPU may touch it. One block per device, bound repeatedly.
const SCRATCH: u64 = 64 << 20;
static SCRATCHES: Mutex<Vec<(ash::vk::Device, ash::vk::DeviceMemory)>> = Mutex::new(Vec::new());

fn scratch(gpu: &Gpu, buffer: &Buffer) -> Option<ash::vk::DeviceMemory> {
    use ash::vk;
    let device = gpu.device.handle();
    let mut list = SCRATCHES.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(&(_, memory)) = list.iter().find(|(d, _)| *d == device) {
        return Some(memory);
    }
    // SAFETY: plain queries on live objects.
    let needs = unsafe { gpu.device.get_buffer_memory_requirements(buffer.handle) };
    let props = unsafe { gpu.instance.get_physical_device_memory_properties(gpu.physical) };
    let fits = |i: u32| needs.memory_type_bits & (1 << i) != 0;
    let kind = (0..props.memory_type_count)
        .find(|&i| fits(i) && props.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL))
        .or_else(|| (0..props.memory_type_count).find(|&i| fits(i)))?;
    let size = SCRATCH.div_ceil(needs.alignment.max(1)) * needs.alignment.max(1);
    // SAFETY: plain allocation on the live device, freed with the process.
    let memory = unsafe {
        gpu.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(kind), None)
    };
    match memory {
        Ok(memory) => {
            list.push((device, memory));
            Some(memory)
        }
        Err(error) => {
            eprintln!("oldwolf core memory scratch failed | {error:?}");
            None
        }
    }
}
/// What a page without a view holds with `CORE_ZERO_PAGES`. A lane's load of
/// an unbound page gives 0, but Polaris's scalar loads give 0xDEADBEEF
/// there, and a loop that counts to it holds the GPU until it is reset.
/// Stray writes land here too, so [`clear_zeros`] puts the zeros back.
const ZEROS: u64 = 16 << 20;
struct Zeros {
    device: ash::vk::Device,
    memory: ash::vk::DeviceMemory,
    mapped: usize,
    cleared: std::time::Instant,
}
static ZERO_PAGES: Mutex<Vec<Zeros>> = Mutex::new(Vec::new());

fn zeros(gpu: &Gpu, buffer: &Buffer) -> Option<ash::vk::DeviceMemory> {
    use ash::vk::{self, MemoryPropertyFlags as P};
    let device = gpu.device.handle();
    let mut list = ZERO_PAGES.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(zeros) = list.iter().find(|zeros| zeros.device == device) {
        return Some(zeros.memory);
    }
    // SAFETY: plain queries on live objects.
    let needs = unsafe { gpu.device.get_buffer_memory_requirements(buffer.handle) };
    let props = unsafe { gpu.instance.get_physical_device_memory_properties(gpu.physical) };
    let host = P::HOST_VISIBLE | P::HOST_COHERENT;
    let find = |flags: P| {
        (0..props.memory_type_count)
            .find(|&i| needs.memory_type_bits & (1 << i) != 0 && props.memory_types[i as usize].property_flags.contains(flags))
    };
    for kind in [find(host | P::DEVICE_LOCAL), find(host)].into_iter().flatten() {
        // SAFETY: the memory is new, and stays mapped as long as the device lives.
        let made = unsafe {
            let info = vk::MemoryAllocateInfo::default().allocation_size(ZEROS).memory_type_index(kind);
            gpu.device.allocate_memory(&info, None).and_then(|memory| {
                let mapped = gpu.device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())?;
                mapped.cast::<u8>().write_bytes(0, ZEROS as usize);
                Ok((memory, mapped as usize))
            })
        };
        match made {
            Ok((memory, mapped)) => {
                eprintln!("oldwolf core memory zero pages | mb={} memory_type={kind}", ZEROS >> 20);
                list.push(Zeros { device, memory, mapped, cleared: std::time::Instant::now() });
                return Some(memory);
            }
            Err(error) => eprintln!("oldwolf core memory zero pages failed | memory_type={kind} {error:?}"),
        }
    }
    None
}

/// Now and then, from a thread that nothing waits for.
pub(crate) fn clear_zeros(gpu: &Gpu) {
    let device = gpu.device.handle();
    let mut list = ZERO_PAGES.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(zeros) = list.iter_mut().find(|zeros| zeros.device == device)
        && zeros.cleared.elapsed() >= std::time::Duration::from_secs(1)
    {
        // SAFETY: mapped as long as the device lives, which `gpu` holds.
        unsafe { (zeros.mapped as *mut u8).write_bytes(0, ZEROS as usize) };
        zeros.cleared = std::time::Instant::now();
    }
}
/// Pages may be left unbound and read as 0 (writes dropped): sparse
/// residency buffers are on and the device keeps non-resident accesses
/// strict. Printed once.
fn null_pages_capable(gpu: &Gpu) -> bool {
    let strict = gpu.properties.sparse_properties.residency_non_resident_strict == ash::vk::TRUE;
    let capable = gpu.sparse_residency && strict;
    static PRINTED: AtomicBool = AtomicBool::new(false);
    if !PRINTED.swap(true, Ordering::Relaxed) {
        eprintln!(
            "oldwolf core memory null pages | sparse_binding={} sparse_residency_buffer={} residency_non_resident_strict={strict} capable={capable}",
            gpu.sparse_binding, gpu.sparse_residency
        );
    }
    capable
}

pub(crate) static BIND_CALLS: AtomicU64 = AtomicU64::new(0);
/// Lists of pieces a bind went into: how many, their pieces, the longest.
pub(crate) static LISTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Sampled adjacent-pair breakup of a large region's `current` map:
/// `[zero_adj, contig_same_sec, noncontig_same_sec, diff_host_sec, hot_boundary, hole_boundary, total_pieces]`.
pub(crate) static LISTS_ADJ: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
static LISTS_ADJ_SAMPLE: AtomicU64 = AtomicU64::new(0);
pub(crate) static SPARSE_BUFFERS: AtomicU64 = AtomicU64::new(0);

static TABLE: RwLock<Option<Table>> = RwLock::new(None);
/// The last snapshot any GPU-side thread built, with the epoch it is of.
/// Built lazily (on a resolve that finds its own copy stale), never on the
/// title thread's map/unmap path.
static SNAPSHOT: Mutex<(u64, Option<Snapshot>)> = Mutex::new((0, None));
pub(crate) static SNAPSHOT_BUILDS: AtomicU64 = AtomicU64::new(0);
static EPOCH: AtomicU64 = AtomicU64::new(1);
static IMPORT: Mutex<()> = Mutex::new(());
pub(crate) static IMPORTS: AtomicU64 = AtomicU64::new(0);
pub(crate) static IMPORTED_BYTES: AtomicU64 = AtomicU64::new(0);
/// Sections whose import failed (their ranges stay on the old path).
pub(crate) static IMPORT_FAILURES: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static LOCAL: RefCell<(u64, Snapshot)> = RefCell::new((0, Snapshot::default()));
}

/// Changes whenever a title view or section comes or goes.
pub(crate) fn epoch() -> u64 {
    EPOCH.load(Ordering::Acquire)
}

/// A map/unmap only bumps the epoch (O(1)); the copy the GPU side reads is
/// rebuilt from the table by the first resolve that sees the new epoch.
fn changed() {
    EPOCH.fetch_add(1, Ordering::Release);
}

/// The epochs in which the title's addresses changed last, for spans that
/// are kept while it maps something else.
static CHANGED_AT: super::ChangedAt = super::ChangedAt::new();

/// What is at `[start, end)` is another now. For whoever holds the table and
/// is about to say so: nobody else moves the epoch until then.
fn moved(start: usize, end: usize) {
    CHANGED_AT.note(start, end, EPOCH.load(Ordering::Relaxed) + 1);
}

/// Whether the title still has at `[start, end)`, and right behind it, what it
/// had in `epoch`. No may be wrong. What broke a region is in [`breaks`].
pub(crate) fn unmoved(start: u64, end: u64, epoch: u64) -> bool {
    CHANGED_AT.before(start as usize, end as usize + 1, epoch)
}

/// Regions that lost their sparse buffer until now: what was found in one of
/// them has to be looked up again, wherever the title mapped.
static BREAKS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn breaks() -> u64 {
    BREAKS.load(Ordering::Acquire)
}

/// One-time costs on the resolving thread (snapshot rebuilds, imports,
/// first use of a region, VRAM placement), so the root timing can tell entry
/// spikes from per-frame cost. Totals for the status line, plus a per-thread
/// counter that `copy_backing::timing` takes around each root resolution.
pub(crate) static SNAPSHOT_NS: AtomicU64 = AtomicU64::new(0);
pub(crate) static IMPORT_NS: AtomicU64 = AtomicU64::new(0);
pub(crate) static FIRST_USE_NS: AtomicU64 = AtomicU64::new(0);
pub(crate) static PLACE_NS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static COLD_NS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn cold<R>(total: &AtomicU64, f: impl FnOnce() -> R) -> R {
    let start = std::time::Instant::now();
    let result = f();
    let ns = start.elapsed().as_nanos() as u64;
    total.fetch_add(ns, Ordering::Relaxed);
    COLD_NS.with(|c| c.set(c.get().saturating_add(ns)));
    result
}

/// One-time core memory time on this thread since the last call.
pub(crate) fn take_cold_ns() -> u64 {
    COLD_NS.with(|c| c.replace(0))
}

fn snapshot_of(table: &Table) -> Snapshot {
    SNAPSHOT_BUILDS.fetch_add(1, Ordering::Relaxed);
    Snapshot {
        views: Arc::new(table.views.clone()),
        sections: table.sections.clone(),
        regions: table.regions.clone(),
        placed: table.placed.clone(),
    }
}

fn with_table(f: impl FnOnce(&mut Table)) {
    let mut guard = TABLE.write().unwrap_or_else(|p| p.into_inner());
    let table = guard.get_or_insert_with(Table::default);
    f(table);
    changed();
}

pub(crate) fn section_opened(handle: usize, size: u64, committed: bool) {
    if !enabled() || !committed {
        return;
    }
    with_table(|t| {
        Arc::make_mut(&mut t.sections).insert(handle, Arc::new(Section {
            size,
            alive: Arc::new(AtomicBool::new(true)),
            buffer: RwLock::new(None),
            last_use: AtomicU64::new(TICK.load(Ordering::Relaxed)),
            failed: AtomicBool::new(false),
            shown: hot::shown(size),
        }));
    });
}

pub(crate) fn section_closed(handle: usize) {
    if !enabled() {
        return;
    }
    let _still = hot::own::before(0, 0, Some((handle, 0, u64::MAX)));
    with_table(|t| {
        if let Some(section) = Arc::make_mut(&mut t.sections).remove(&handle) {
            // Recorded work keeps its Arc<Buffer>; the flag only stops new use.
            section.alive.store(false, Ordering::SeqCst);
            section.shown.iter().for_each(released::wanted);
        }
        let mut unbinds = Vec::new();
        t.views.retain(|&start, v| {
            let keep = v.section != handle;
            if !keep {
                unbinds.push((start, v.end));
            }
            keep
        });
        for (start, end) in unbinds {
            hot::moved(start, end, true);
            moved(start, end);
            queue_bind(t, start, end, None, None, false);
        }
    });
}

pub(crate) fn view_mapped(address: usize, size: usize, section: usize, offset: u64) {
    if !enabled() {
        return;
    }
    let Some(end) = address.checked_add(size) else { return };
    super::page_story::mapped(address, size, section, offset);
    let _still = hot::own::before(address, end, Some((section, offset, size as u64)));
    with_table(|t| {
        uncount(t, address, end);
        moved(address, end);
        remove_overlap(&mut t.views, address, end);
        t.views.insert(address, View { end, section, offset });
        if let Some(section) = t.sections.get(&section) {
            hot::count(&section.shown, address, offset, size, true);
        }
        queue_bind(t, address, end, Some((section, offset)), None, true);
    });
}

pub(crate) fn view_unmapping(address: usize, size: usize) {
    if !enabled() {
        return;
    }
    let Some(end) = address.checked_add(size) else { return };
    super::page_story::unmapped(address, size);
    let _still = hot::own::before(address, end, None);
    with_table(|t| {
        let was = find(&t.views, address, size).map(|(at, view)| (view.section, view.offset + (address - at) as u64));
        uncount(t, address, end);
        moved(address, end);
        remove_overlap(&mut t.views, address, end);
        queue_bind(t, address, end, None, was, false);
    });
}

/// The views in `start..end` are about to be cut there: their pages are shown
/// once less, and no VRAM copy stays behind these addresses.
fn uncount(t: &Table, start: usize, end: usize) {
    hot::moved(start, end, true);
    let first = t.views.at_or_before(start).map_or(start, |(at, _)| at);
    for (at, view) in t.views.range(first, end) {
        let (a, b) = (at.max(start), view.end.min(end));
        let Some(section) = t.sections.get(&view.section) else { continue };
        if a >= b {
            continue;
        }
        let count = |from: usize, to: usize, add: bool| {
            if from < to {
                hot::count(&section.shown, from, view.offset + (from - at) as u64, to - from, add);
            }
        };
        count(at, view.end, false);
        count(at, a, true);
        count(b, view.end, true);
    }
}

/// A placeholder reservation of 64 KiB pages (`MemoryEvent::Reserved`).
pub(crate) fn reserved(address: usize, size: usize) {
    if !enabled() || !address.is_multiple_of(SPARSE_PAGE) || !size.is_multiple_of(SPARSE_PAGE) || size == 0 {
        return;
    }
    let Some(end) = address.checked_add(size) else { return };
    with_table(|t| {
        moved(address, end);
        Arc::make_mut(&mut t.regions).insert(address, Arc::new(Region {
            base: address,
            end,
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
        }));
    });
}

/// GPU-only committed title memory (`MemoryEvent::Placed`).
pub(crate) fn placed(address: usize, size: usize) {
    if !enabled() || size == 0 {
        return;
    }
    let Some(end) = address.checked_add(size) else { return };
    with_table(|t| {
        moved(address, end);
        Arc::make_mut(&mut t.placed).insert(address, Arc::new(Placed { base: address, end, buffer: OnceLock::new() }));
    });
}

/// The title frees memory; a whole placeholder reservation drops its region.
pub(crate) fn freeing(address: usize, size: usize) {
    if !enabled() {
        return;
    }
    let placed = TABLE
        .read()
        .unwrap_or_else(|p| p.into_inner())
        .as_ref()
        .is_some_and(|t| t.placed.contains_key(&address));
    if placed {
        with_table(|t| {
            if let Some(p) = Arc::make_mut(&mut t.placed).remove(&address) {
                moved(p.base, p.end);
                PLACED_GRAVE.lock().unwrap_or_else(|p| p.into_inner()).push(p);
            }
        });
        return;
    }
    let whole = TABLE
        .read()
        .unwrap_or_else(|p| p.into_inner())
        .as_ref()
        .and_then(|t| t.regions.get(&address))
        .is_some_and(|r| size == 0 || address.saturating_add(size) >= r.end);
    if whole {
        let end = TABLE
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .and_then(|t| t.regions.get(&address))
            .map_or(address, |r| r.end);
        let _still = hot::own::before(address, end, None);
        with_table(|t| {
            if let Some(region) = Arc::make_mut(&mut t.regions).remove(&address) {
                if let Some(&area) = region.area.get() {
                    hot::close(area);
                }
                moved(region.base, region.end);
                released::forget(&region);
                GRAVE.lock().unwrap_or_else(|p| p.into_inner()).push(region);
            }
        });
    }
}

fn region_of(regions: &BTreeMap<usize, Arc<Region>>, start: usize, end: usize) -> Option<&Arc<Region>> {
    let (_, region) = regions.range(..=start).next_back()?;
    (region.end >= end).then_some(region)
}

/// `was`: what the pages showed until now, if one view held them.
fn queue_bind(
    t: &Table, start: usize, end: usize, target: Option<(usize, u64)>, was: Option<(usize, u64)>, unordered: bool,
) {
    let Some(region) = region_of(&t.regions, start, end) else { return };
    push_bind(region, start, end, target, was, unordered);
}

/// Queues one bind, only for a region the GPU already uses (its sparse buffer
/// exists). A region the GPU never touched costs nothing per map/unmap: its
/// current views are bound in one go when it is first resolved.
fn push_bind(
    region: &Arc<Region>, start: usize, end: usize, target: Option<(usize, u64)>, was: Option<(usize, u64)>,
    unordered: bool,
) {
    let aligned = start.is_multiple_of(SPARSE_PAGE)
        && end.is_multiple_of(SPARSE_PAGE)
        && target.is_none_or(|(_, offset)| offset.is_multiple_of(SPARSE_PAGE as u64));
    if !aligned {
        region.break_up();
        return;
    }
    if region.buffer.get().is_none() {
        return;
    }
    let bind = Bind { region: region.clone(), start, end, target, unordered };
    let binds = if ORDERED_COUNT.load(Ordering::Acquire) != 0 { left_of(bind, was) } else { vec![bind] };
    if !binds.is_empty() {
        PENDING.lock().unwrap_or_else(|p| p.into_inner()).extend(binds);
        HAS_PENDING.store(true, Ordering::Release);
    }
}

/// First GPU use of a region: its sparse buffer, then binds for every view in
/// it now, queued under the table read lock so they order with the title's
/// later map/unmap calls (those see the buffer and queue their own). The
/// sections those views use are imported here, on the resolving thread, so
/// the fence-publishing submit only makes the sparse bind.
fn region_first_use(gpu: &Arc<Gpu>, region: &Arc<Region>) -> Result<Arc<Buffer>> {
    if let Some(buffer) = region.buffer.get() {
        return Ok(buffer.clone());
    }
    note_gpu(gpu);
    let _once = IMPORT.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(buffer) = region.buffer.get() {
        return Ok(buffer.clone());
    }
    let residency = crate::live::on(crate::live::Id::CoreNullPages) && null_pages_capable(gpu);
    let buffer = Arc::new(Buffer::sparse(gpu, (region.end - region.base) as u64, residency)?);
    region.residency.store(residency, Ordering::Release);
    SPARSE_BUFFERS.fetch_add(1, Ordering::Relaxed);
    let mut used: Vec<(usize, Arc<Section>)> = Vec::new();
    {
        // Always cover the whole region with `None` first (NULL unbind on
        // residency buffers, scratch on non-residency buffers); the views below
        // replace mapped ranges. On AMD Polaris, pages of a sparse residency
        // buffer must be explicitly bound to `VK_NULL_HANDLE` before GPU reads
        // or writes touch them, or the queue can hang.
        let mut initial: Vec<Bind> = vec![Bind {
            region: region.clone(),
            start: region.base,
            end: region.end,
            target: None,
            unordered: false,
        }];
        // Collect every existing view and publish `region.buffer` BEFORE
        // pushing `initial` into `PENDING`, all under the table read lock:
        // no title map/unmap can slip in between, and no concurrent
        // `bind_pending` can drain `PENDING` while `region.buffer` is still
        // `None` (which previously dropped the initial binds on the floor).
        let guard = TABLE.read().unwrap_or_else(|p| p.into_inner());
        if let Some(t) = guard.as_ref() {
            let first = t.views.at_or_before(region.base).map_or(region.base, |(at, _)| at);
            for (at, view) in t.views.range(first, region.end) {
                let start = at.max(region.base);
                let end = view.end.min(region.end);
                if start >= end {
                    continue;
                }
                let offset = view.offset + (start - at) as u64;
                let aligned = start.is_multiple_of(SPARSE_PAGE)
                    && end.is_multiple_of(SPARSE_PAGE)
                    && offset.is_multiple_of(SPARSE_PAGE as u64);
                if !aligned {
                    region.break_up();
                    continue;
                }
                initial.push(Bind { region: region.clone(), start, end, target: Some((view.section, offset)), unordered: false });
                if !used.iter().any(|(h, _)| *h == view.section)
                    && let Some(section) = t.sections.get(&view.section)
                {
                    used.push((view.section, section.clone()));
                }
            }
        }
        hot::area_of(region.as_ref());
        let _ = region.buffer.set(buffer.clone());
        if !initial.is_empty() {
            PENDING.lock().unwrap_or_else(|p| p.into_inner()).extend(initial);
            HAS_PENDING.store(true, Ordering::Release);
        }
    }
    drop(_once);
    for (handle, section) in used {
        if section.alive.load(Ordering::Acquire) {
            let _ = section_buffer(gpu, handle, &section);
        }
    }
    Ok(buffer)
}

/// First use of a placed range: its device-local buffer, queued for a GPU
/// zero fill ahead of the next submit (cold path, once per allocation).
fn placed_buffer(gpu: &Arc<Gpu>, placed: &Placed) -> Result<Arc<Buffer>> {
    if let Some(buffer) = placed.buffer.get() {
        return Ok(buffer.clone());
    }
    note_gpu(gpu);
    let _once = IMPORT.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(buffer) = placed.buffer.get() {
        return Ok(buffer.clone());
    }
    use ash::vk;
    let size = placed.end - placed.base;
    let buffer = Arc::new(Buffer::with_usage(
        gpu,
        size as u64,
        crate::memory::Placement::Local,
        vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST,
    )?);
    PLACED_BYTES.fetch_add(size as u64, Ordering::Relaxed);
    FILLS.lock().unwrap_or_else(|p| p.into_inner()).push(buffer.clone());
    HAS_PENDING.store(true, Ordering::Release);
    let _ = placed.buffer.set(buffer.clone());
    Ok(buffer)
}

/// The devices the model imported into (noted on the cold import paths, never
/// per command), so the submit path, which has only `&Gpu`, can flush binds.
static GPUS: Mutex<Vec<std::sync::Weak<Gpu>>> = Mutex::new(Vec::new());

fn note_gpu(gpu: &Arc<Gpu>) {
    let mut list = GPUS.lock().unwrap_or_else(|p| p.into_inner());
    list.retain(|w| w.strong_count() > 0);
    if !list.iter().any(|w| std::ptr::eq(w.as_ptr(), Arc::as_ptr(gpu))) {
        list.push(Arc::downgrade(gpu));
    }
}

/// `flush_binds` from the submit path. Also returns the device's in-flight
/// bind/zero-fill timeline value whenever a prior submit's sparse bind has not
/// yet completed on the page-table engine, so every subsequent `vkQueueSubmit2`
/// waits on it explicitly instead of racing async sparse binds.
pub(crate) fn flush_binds_on(gpu: &Gpu) -> Option<(ash::vk::Semaphore, u64)> {
    if HAS_PENDING.load(Ordering::Acquire) || hot::waiting(gpu) {
        let owner = GPUS
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .find(|w| std::ptr::eq(w.as_ptr(), gpu))
            .and_then(std::sync::Weak::upgrade);
        // Drop the `GPUS` guard before `flush_binds`: importing a newly mapped
        // section inside `bind_pending` calls `note_gpu`, which also locks `GPUS`.
        if let Some(owner) = owner
            && let Some(bound) = flush_binds(&owner)
        {
            return Some(bound);
        }
    }
    in_flight_bind_wait(gpu)
}

/// Timeline semaphore the sparse binds signal; the next submit waits on it on
/// the GPU, so no host wait sits on the submit path.
/// Per device: (device, semaphore, last_signaled, last_completed).
static BIND_SEMAPHORES: Mutex<Vec<(ash::vk::Device, ash::vk::Semaphore, u64, u64)>> = Mutex::new(Vec::new());
static BIND_VALUE: AtomicU64 = AtomicU64::new(0);

fn bind_semaphore(gpu: &Gpu) -> Option<ash::vk::Semaphore> {
    let device = gpu.device.handle();
    let mut list = BIND_SEMAPHORES.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(&(_, s, _, _)) = list.iter().find(|(d, _, _, _)| *d == device) {
        return Some(s);
    }
    let made = timeline(gpu)?;
    list.push((device, made, 0, 0));
    Some(made)
}

fn timeline(gpu: &Gpu) -> Option<ash::vk::Semaphore> {
    use ash::vk;
    let mut kind = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
    // SAFETY: plain object creation on the live device.
    unsafe { gpu.device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut kind), None) }.ok()
}

fn note_bind_signaled(gpu: &Gpu, value: u64) {
    let device = gpu.device.handle();
    let mut list = BIND_SEMAPHORES.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(entry) = list.iter_mut().find(|(d, _, _, _)| *d == device) {
        entry.2 = entry.2.max(value);
    }
}

fn in_flight_bind_wait(gpu: &Gpu) -> Option<(ash::vk::Semaphore, u64)> {
    let device = gpu.device.handle();
    let (sem, signaled) = {
        let list = BIND_SEMAPHORES.lock().unwrap_or_else(|p| p.into_inner());
        let &(_, sem, signaled, done) = list.iter().find(|(d, _, _, _)| *d == device)?;
        if signaled == 0 || done >= signaled {
            return None;
        }
        (sem, signaled)
    };
    // SAFETY: plain query on our own timeline semaphore.
    let cur = unsafe { gpu.device.get_semaphore_counter_value(sem) }.unwrap_or(0);
    if cur >= signaled {
        let mut list = BIND_SEMAPHORES.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(entry) = list.iter_mut().find(|(d, _, _, _)| *d == device) {
            entry.3 = entry.3.max(cur);
        }
        None
    } else {
        Some((sem, signaled))
    }
}

/// Timeline that every submit through `copy_backing::submit_infos` signals
/// (under the submit lock, so values follow queue order). A bind into pages
/// that were bound before waits for the last value on the GPU, so work that
/// may still read those pages finishes before they move; no host wait.
/// Per device: (device, semaphore, last value handed out).
static WORK: Mutex<Vec<(ash::vk::Device, ash::vk::Semaphore, u64)>> = Mutex::new(Vec::new());

static LAST_WORK_GLOBAL: AtomicU64 = AtomicU64::new(0);
static FRAME_WORKS: Mutex<std::collections::VecDeque<(u32, u64)>> = Mutex::new(std::collections::VecDeque::new());

/// Latest work value handed out by [`work_signals`], lock-free.
#[inline]
pub(super) fn last_work_global() -> u64 {
    LAST_WORK_GLOBAL.load(Ordering::Acquire)
}

/// Highest title frame whose submits are all closed and `<= done`.
pub(super) fn completed_frame(done: u64) -> u32 {
    let history = FRAME_WORKS.lock().unwrap_or_else(|p| p.into_inner());
    // Skip the newest entry: submits for that frame may still be arriving.
    let closed = history.len().saturating_sub(1);
    history
        .iter()
        .take(closed)
        .filter(|&&(_, max_work)| max_work <= done)
        .map(|&(frame, _)| frame)
        .max()
        .unwrap_or(0)
}

/// `count` new work values for one submit (one per batch, in order); returns
/// the semaphore and the first value. Call with the submit lock held.
pub(crate) fn work_signals(gpu: &Gpu, count: u64) -> Option<(ash::vk::Semaphore, u64)> {
    use ash::vk;
    if count == 0 {
        return None;
    }
    let device = gpu.device.handle();
    let mut list = WORK.lock().unwrap_or_else(|p| p.into_inner());
    let i = match list.iter().position(|(d, _, _)| *d == device) {
        Some(i) => i,
        None => {
            let mut kind = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
            // SAFETY: plain object creation on the live device.
            let made = unsafe { gpu.device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut kind), None) }.ok()?;
            list.push((device, made, 0));
            list.len() - 1
        }
    };
    let first = list[i].2 + 1;
    list[i].2 += count;
    let last = list[i].2;
    LAST_WORK_GLOBAL.fetch_max(last, Ordering::Release);
    let frame = crate::copy_backing::frame_number().min(u64::from(u32::MAX)) as u32;
    if frame > 0 {
        let mut history = FRAME_WORKS.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(back) = history.back_mut().filter(|back| back.0 == frame) {
            back.1 = back.1.max(last);
        } else {
            if history.len() >= 16 {
                history.pop_front();
            }
            history.push_back((frame, last));
        }
    }
    Some((list[i].1, first))
}

/// Takes back the values of a submit that failed (never reached the queue),
/// so no bind waits on a value nothing will signal. Submit lock held.
pub(crate) fn work_unsignal(gpu: &Gpu, first: u64, count: u64) {
    let device = gpu.device.handle();
    let mut list = WORK.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(entry) = list.iter_mut().find(|(d, _, _)| *d == device) {
        if entry.2 == first + count - 1 {
            entry.2 = first - 1;
        }
    }
}

/// One recorded command buffer per device, holding only a barrier from all
/// earlier GPU writes to the host (`MEMORY_WRITE` -> `HOST_READ`). Core
/// memory has no readback: the title's CPU reads what the GPU wrote straight
/// from the imported sections, so every batch ends with it before its
/// semaphores and fence signal (core01-04: a title read of a wild pointer
/// 0x3ed00028, possibly a stale GPU write). The pool lives as long as the
/// device.
static HOST_FLUSH: Mutex<Vec<(ash::vk::Device, u32, ash::vk::CommandBuffer)>> = Mutex::new(Vec::new());
/// Batches submitted with the host barrier at their end.
pub(crate) static HOST_FLUSHES: AtomicU64 = AtomicU64::new(0);

/// `family`: of the queue it goes to.
pub(crate) fn host_flush(gpu: &Gpu, family: u32) -> Option<ash::vk::CommandBuffer> {
    use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};
    let device = gpu.device.handle();
    let mut list = HOST_FLUSH.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(&(_, _, cmd)) = list.iter().find(|&&(d, f, _)| d == device && f == family) {
        return Some(cmd);
    }
    let d = &gpu.device;
    // SAFETY: plain objects on the live device; the buffer is recorded once
    // and submitted many times at once (SIMULTANEOUS_USE), never reset.
    let made = unsafe {
        (|| -> std::result::Result<vk::CommandBuffer, vk::Result> {
            let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family), None)?;
            let cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
            )?[0];
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE))?;
            let barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(S::ALL_COMMANDS)
                .src_access_mask(A::MEMORY_WRITE)
                .dst_stage_mask(S::HOST | S::ALL_COMMANDS)
                .dst_access_mask(A::HOST_READ | A::HOST_WRITE | A::MEMORY_READ | A::MEMORY_WRITE)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier));
            d.end_command_buffer(cmd)?;
            Ok(cmd)
        })()
    }
    .ok()?;
    list.push((device, family, made));
    Some(made)
}

/// Work on the queue beside the main one that the card has not finished when
/// last looked at: its timeline, and for each submit its value there and the
/// last work value before it.
struct Aside {
    device: ash::vk::Device,
    semaphore: ash::vk::Semaphore,
    open: std::collections::VecDeque<(u64, u64)>,
}

static ASIDE: Mutex<Vec<Aside>> = Mutex::new(Vec::new());

/// A submit to that queue went; `value` of `semaphore` ends it. Call with the
/// submit lock held.
pub(crate) fn went_aside(gpu: &Gpu, semaphore: ash::vk::Semaphore, value: u64) {
    let device = gpu.device.handle();
    let before = last_work(gpu).map_or(0, |(_, v)| v);
    let mut list = ASIDE.lock().unwrap_or_else(|p| p.into_inner());
    list.retain(|a| a.device != device || a.semaphore == semaphore);
    match list.iter_mut().find(|a| a.device == device) {
        Some(aside) => aside.open.push_back((value, before)),
        None => list.push(Aside { device, semaphore, open: [(value, before)].into() }),
    }
}

/// Nothing is on that queue any more, and its timeline goes.
pub(crate) fn aside_ends(gpu: &Gpu) {
    let device = gpu.device.handle();
    ASIDE.lock().unwrap_or_else(|p| p.into_inner()).retain(|a| a.device != device);
}

/// The oldest and the newest of its submits the card is not done with.
fn open_aside(gpu: &Gpu) -> Option<(ash::vk::Semaphore, (u64, u64), u64)> {
    let device = gpu.device.handle();
    let mut list = ASIDE.lock().unwrap_or_else(|p| p.into_inner());
    let aside = list.iter_mut().find(|a| a.device == device)?;
    let newest = aside.open.back()?.0;
    // SAFETY: a query of a semaphore that lives until `aside_ends`.
    let done = unsafe { gpu.device.get_semaphore_counter_value(aside.semaphore) }.unwrap_or(0);
    while aside.open.front().is_some_and(|&(value, _)| value <= done) {
        aside.open.pop_front();
    }
    Some((aside.semaphore, *aside.open.front()?, newest))
}

/// What a submit or a bind has to wait for to be behind all of that queue.
pub(crate) fn behind_aside(gpu: &Gpu) -> Option<(ash::vk::Semaphore, u64)> {
    open_aside(gpu).map(|(semaphore, _, newest)| (semaphore, newest))
}

/// The work value up to which the card has finished everything, on both queues.
pub(crate) fn work_counter(gpu: &Gpu) -> u64 {
    let Some((semaphore, _)) = last_work(gpu) else { return 0 };
    // Looked at first: what goes there after this look is no older than the
    // counter below.
    let aside = open_aside(gpu);
    // SAFETY: a query of our own semaphore.
    let done = unsafe { gpu.device.get_semaphore_counter_value(semaphore) }.unwrap_or(0);
    aside.map_or(done, |(_, (_, before), _)| done.min(before.saturating_sub(1)))
}

/// The last work value handed out on this device, if any submit signalled.
pub(crate) fn last_work(gpu: &Gpu) -> Option<(ash::vk::Semaphore, u64)> {
    let device = gpu.device.handle();
    WORK.lock()
        .unwrap_or_else(|p| p.into_inner())
        .iter()
        .find(|(d, _, v)| *d == device && *v > 0)
        .map(|&(_, s, v)| (s, v))
}

/// Latest core work timeline value handed out on `gpu` (`0` if none).
pub(crate) fn last_work_value(gpu: &Gpu) -> u64 {
    last_work(gpu).map_or(0, |(_, v)| v)
}

/// Waits until `gpu.queue`'s core work timeline reaches `target`.
/// Returns `Ok(None)` immediately when `target` is already reached or no work
/// timeline exists, avoiding kernel waits on CPU-bound frames.
pub(crate) fn wait_work_value(
    gpu: &Gpu,
    target: u64,
) -> std::result::Result<Option<std::time::Duration>, ash::vk::Result> {
    let Some((semaphore, _)) = last_work(gpu) else {
        return Ok(None);
    };
    if target == 0 {
        return Ok(None);
    }
    // SAFETY: querying our own live timeline semaphore.
    let done = unsafe { gpu.device.get_semaphore_counter_value(semaphore) }.unwrap_or(0);
    if done >= target {
        return Ok(None);
    }
    let started = std::time::Instant::now();
    let sems = [semaphore];
    let vals = [target];
    let info = ash::vk::SemaphoreWaitInfo::default()
        .semaphores(&sems)
        .values(&vals);
    // Only the rhythm of the frames hangs on it: whoever is that late goes on
    // without, and a frame that never ends is left to those who wait for it.
    // SAFETY: waiting on our own live timeline semaphore.
    match unsafe { gpu.device.wait_semaphores(&info, 250_000_000) } {
        Ok(()) | Err(ash::vk::Result::TIMEOUT) => Ok(Some(started.elapsed())),
        Err(error) => Err(error),
    }
}

/// Makes the page binds the title's map/unmap calls asked for since the last
/// submit, before the next one (called by `copy_backing::submit_infos` on the
/// submitting thread, which owns the queue). Later binds of a page win.
pub(crate) fn flush_binds(gpu: &Arc<Gpu>) -> Option<(ash::vk::Semaphore, u64)> {
    if !HAS_PENDING.swap(false, Ordering::AcqRel) && !hot::waiting(gpu) {
        return None;
    }
    let bound = bind_pending(gpu);
    hot::flushed(gpu, bound.map(|(_, value)| value));
    let fills = std::mem::take(&mut *FILLS.lock().unwrap_or_else(|p| p.into_inner()));
    if fills.is_empty() {
        return bound;
    }
    zero_fill(gpu, fills, bound).or(bound)
}

/// Fill pools that the GPU may still run, freed once the timeline passes.
static FILL_POOLS: Mutex<Vec<(ash::vk::Device, ash::vk::CommandPool, u64, Vec<Arc<Buffer>>)>> = Mutex::new(Vec::new());

/// Zero-fills new placed buffers on the GPU (console memory is zeroed), after
/// the binds, signalling a later timeline value; no host wait.
fn zero_fill(gpu: &Gpu, fills: Vec<Arc<Buffer>>, after: Option<(ash::vk::Semaphore, u64)>) -> Option<(ash::vk::Semaphore, u64)> {
    use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};
    let semaphore = bind_semaphore(gpu)?;
    let d = &gpu.device;
    // Free pools whose fills are done (a counter read, no wait).
    // SAFETY: plain query on our own semaphore.
    let done = unsafe { d.get_semaphore_counter_value(semaphore) }.unwrap_or(0);
    {
        let mut pools = FILL_POOLS.lock().unwrap_or_else(|p| p.into_inner());
        pools.retain(|(device, pool, value, _)| {
            if *device == d.handle() && *value <= done {
                // SAFETY: the GPU is past this pool's only submit.
                unsafe { d.destroy_command_pool(*pool, None) };
                false
            } else {
                true
            }
        });
    }
    let value = BIND_VALUE.fetch_add(1, Ordering::AcqRel) + 1;
    // SAFETY: our own pool and command buffer; the queue is owned by the
    // submitting thread (we are called from `copy_backing::submit_infos`).
    let made = unsafe {
        (|| -> std::result::Result<vk::CommandPool, vk::Result> {
            let pool = d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(gpu.family)
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                None,
            )?;
            let cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1),
            )?[0];
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
            for buffer in &fills {
                d.cmd_fill_buffer(cmd, buffer.handle, 0, vk::WHOLE_SIZE, 0);
            }
            let barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(S::ALL_TRANSFER)
                .src_access_mask(A::TRANSFER_WRITE)
                .dst_stage_mask(S::ALL_COMMANDS)
                .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier));
            d.end_command_buffer(cmd)?;
            let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            let waits: Vec<vk::SemaphoreSubmitInfo> = after
                .map(|(s, v)| vk::SemaphoreSubmitInfo::default().semaphore(s).value(v).stage_mask(S::ALL_COMMANDS))
                .into_iter()
                .collect();
            let signals = [vk::SemaphoreSubmitInfo::default().semaphore(semaphore).value(value).stage_mask(S::ALL_COMMANDS)];
            let info = vk::SubmitInfo2::default().command_buffer_infos(&commands).wait_semaphore_infos(&waits).signal_semaphore_infos(&signals);
            if let Err(error) = d.queue_submit2(gpu.queue, &[info], vk::Fence::null()) {
                d.destroy_command_pool(pool, None);
                return Err(error);
            }
            Ok(pool)
        })()
    };
    match made {
        Ok(pool) => {
            note_bind_signaled(gpu, value);
            FILL_POOLS.lock().unwrap_or_else(|p| p.into_inner()).push((d.handle(), pool, value, fills));
            Some((semaphore, value))
        }
        Err(error) => {
            eprintln!("oldwolf core memory VRAM zero fill failed | {error:?}");
            None
        }
    }
}

/// The page binds queued since the last submit, in one sparse bind. What nobody
/// waits for goes to a queue beside, with `RELEASED_BESIDE`, and what no work before
/// it can read, with `NEW_PAGES_BESIDE` ([`beside::new_pages`] is for what comes after).
fn bind_pending(gpu: &Arc<Gpu>) -> Option<(ash::vk::Semaphore, u64)> {
    let (mut aside, mut news) = (Vec::new(), beside::News::default());
    let mut device_lost = false;
    let bound = bind_most(gpu, &mut aside, &mut news, &mut device_lost);
    if device_lost {
        return bound;
    }
    beside::send_new(gpu, news);
    if !aside.is_empty() {
        beside::send(gpu, aside);
    }
    bound
}

/// `later`, `news`: the binds that are not in it.
fn bind_most(
    gpu: &Arc<Gpu>,
    later: &mut Vec<Bind>,
    news: &mut beside::News,
    device_lost: &mut bool,
) -> Option<(ash::vk::Semaphore, u64)> {
    use ash::vk;
    let at = std::time::Instant::now();
    let (ops, behind_work, ordered) = {
        let mut pending = PENDING.lock().unwrap_or_else(|p| p.into_inner());
        (std::mem::take(&mut *pending), BEHIND_WORK.swap(false, Ordering::AcqRel), after_use::ordered_now())
    };
    // The barrier at the end of every batch keeps the new use of a page behind the
    // old one, also when both have other addresses; it does not reach the queue
    // beside this one.
    let by_use = behind_work
        && crate::live::on(crate::live::Id::PagesAfterUse)
        && crate::live::on(crate::live::Id::CoreHostBarrier)
        && behind_aside(gpu).is_none();
    let mut replaced = Vec::new();
    let keeps = crate::live::on(crate::live::Id::ReleasedKept);
    let mut unbind = if after_use::any_late() {
        let unbind = after_use::due(work_counter(gpu));
        ops.iter().for_each(|op| after_use::replaced(op, &mut replaced));
        if keeps { released::left(unbind) } else { unbind }
    } else {
        Vec::new()
    };
    if released::count() != 0 {
        unbind.append(&mut if keeps { released::due() } else { released::stop() });
        ops.iter().for_each(|op| after_use::was_kept(op, &mut replaced));
    }
    let from_title = !ops.is_empty();
    let unordered_ranges: Vec<(Arc<Region>, usize, usize)> = ops
        .iter()
        .filter(|op| op.unordered && op.target.is_some())
        .map(|op| (op.region.clone(), op.start, op.end))
        .collect();
    // Ours first: what the title asked for is newer.
    let own = hot::take(gpu);
    let from_hot = !own.is_empty();
    let own_exchange = hot::own::has_after();
    *later = beside::take(gpu, &mut unbind, &own, &ops);
    let ops = own.into_iter().chain(unbind).chain(ops);
    let mut plans: Vec<(Arc<Region>, BTreeMap<usize, View>)> = Vec::new();
    for op in ops {
        let i = match plans.iter().position(|(r, _)| Arc::ptr_eq(r, &op.region)) {
            Some(i) => i,
            None => {
                plans.push((op.region.clone(), BTreeMap::new()));
                plans.len() - 1
            }
        };
        let map = &mut plans[i].1;
        remove_overlap_map(map, op.start, op.end);
        let (section, offset) = op.target.unwrap_or((0, 0));
        map.insert(op.start, View { end: op.end, section, offset });
    }
    // Only the sections these binds name, under a short read lock.
    let sections: HashMap<usize, Arc<Section>> = {
        let guard = TABLE.read().unwrap_or_else(|p| p.into_inner());
        let mut found = HashMap::new();
        if let Some(t) = guard.as_ref() {
            for (_, map) in &plans {
                for view in map.values() {
                    if view.section != 0
                        && !found.contains_key(&view.section)
                        && let Some(section) = t.sections.get(&view.section)
                    {
                        found.insert(view.section, section.clone());
                    }
                }
            }
        }
        found
    };
    // For which work these binds have to wait, but for what waits for all of it.
    let by_reader = by_use && crate::live::on(crate::live::Id::PagesByReader);
    let by_page = by_use && crate::live::on(crate::live::Id::UnreadPagesBeside) && crate::live::on(crate::live::Id::NewPagesBeside);
    let done = if by_page { work_counter(gpu) } else { 0 };
    let done_frame = if by_page { completed_frame(done) } else { 0 };
    let read = |region: &Arc<Region>, from: usize, to: usize| {
        !(by_reader && !readers::may_read(region, from, to) || by_page && readers::all_unread(region, from, to, done, done_frame))
    };
    let mut need = after_use::needed(&replaced, read);
    let needed_before = need;
    if by_use {
        let last = last_work(gpu).map_or(0, |(_, value)| value);
        // A closed section can have left its handle to another one.
        let same = |region: &Region, handle: usize| {
            let held = region.held.lock().unwrap_or_else(|p| p.into_inner());
            let import = sections.get(&handle).and_then(|s| s.buffer.read().unwrap_or_else(|p| p.into_inner()).clone());
            held.get(&handle).zip(import.as_ref()).is_some_and(|(a, b)| Arc::ptr_eq(a, b))
        };
        need = need.max(after_use::plan(&mut plans, &ordered, &replaced, last, same, read));
        plans.retain(|(_, map)| !map.is_empty());
    }
    if beside::unmaps_later(gpu, &mut plans) {
        plans.retain(|(_, map)| !map.is_empty());
    }
    if !from_hot {
        beside::wait_for_readers(gpu, &plans, &replaced);
    }
    *news = beside::take_new(gpu, &mut plans, &replaced, &sections, by_page, &unordered_ranges, own_exchange);
    let mut keep = Vec::new();
    // Imports no page of their region is bound to any more, once these binds
    // are made: retired (freed when the GPU is past them), not kept forever.
    let mut released: Vec<Arc<Buffer>> = Vec::new();
    let mut rebind = false;
    let mut lists: Vec<(vk::Buffer, Vec<vk::SparseMemoryBind>)> = Vec::new();
    let mut touched: Vec<(Arc<Region>, usize, usize)> = Vec::new();
    let mut deferred_unready: Vec<Bind> = Vec::new();
    for (region, map) in &plans {
        // Binds are only queued once the region has its buffer; if a race ever
        // surfaces an unready region, put its binds back instead of dropping them.
        let Some(buffer) = region.buffer.get().cloned() else {
            for (&start, &view) in map {
                let target = (view.section != 0).then_some((view.section, view.offset));
                deferred_unready.push(Bind { region: region.clone(), start, end: view.end, target, unordered: false });
            }
            continue;
        };
        let bound_before = region.bound.swap(true, Ordering::AcqRel);
        if bound_before {
            rebind = true;
        }
        // Live A/B (CORE_SCRATCH off): a page the title unmapped keeps the
        // memory bound last; the first bind still covers every page.
        // CORE_NULL_PAGES on a residency buffer: no-view pages are unbound
        // (strict residency: reads 0, writes dropped), never the shared
        // scratch other pages alias.
        let null = region.residency.load(Ordering::Acquire) && crate::live::on(crate::live::Id::CoreNullPages);
        let unmap_to_scratch = !bound_before || null || crate::live::on(crate::live::Id::CoreScratch);
        let runs = coalesce(map);
        let (fallback, fallback_size) = if !null {
            (scratch(gpu, &buffer), SCRATCH)
        } else if crate::live::on(crate::live::Id::CoreZeroPages) {
            (zeros(gpu, &buffer), ZEROS)
        } else {
            (None, SCRATCH)
        };
        let mut binds = Vec::with_capacity(runs.len());
        // What each bound page now holds (section 0: scratch).
        let mut applied: Vec<(usize, View)> = Vec::with_capacity(runs.len());
        // No live title view (or its import failed): NULL unbind or scratch,
        // chunked in pieces of what is bound (proven safe for 48+ GiB regions).
        let to_scratch = |binds: &mut Vec<vk::SparseMemoryBind>, start: usize, end: usize| {
            let mut at = start;
            while at < end {
                let piece = (end - at).min(fallback_size as usize);
                binds.push(vk::SparseMemoryBind {
                    resource_offset: (at - region.base) as u64,
                    size: piece as u64,
                    memory: fallback.unwrap_or(vk::DeviceMemory::null()),
                    memory_offset: 0,
                    flags: vk::SparseMemoryBindFlags::empty(),
                });
                at += piece;
            }
        };
        // `applied` with what its neighbours joined it to, for `current`.
        let mut shown: Vec<(usize, View)> = Vec::with_capacity(runs.len());
        let join = crate::live::on(crate::live::Id::BindJoined);
        for (n, &(start, ref view)) in runs.iter().enumerate() {
            if view.section == 0 && !unmap_to_scratch {
                continue;
            }
            let size = (view.end - start) as u64;
            // The pages beside it show the same memory by the same handle, not a closed section's.
            let mut known = false;
            let mut memory = None;
            let mut base = 0;
            if let Some(block) = hot::block(view.section) {
                memory = Some(block.device_memory());
                base = block.memory_base();
                known = true;
                region.held.lock().unwrap_or_else(|p| p.into_inner()).insert(view.section, block);
            } else if view.section != 0 {
                match sections.get(&view.section) {
                    Some(section) if view.offset + size <= section.size => {
                        match section_buffer(gpu, view.section, section) {
                            Ok(import) => {
                                memory = Some(import.device_memory());
                                let mut held = region.held.lock().unwrap_or_else(|p| p.into_inner());
                                // Another section can have the handle of a closed one.
                                if let Some(old) = held.insert(view.section, import.clone()) {
                                    known = Arc::ptr_eq(&old, &import);
                                    if !known {
                                        released.push(old);
                                    }
                                }
                            }
                            Err(_) => region.break_up(),
                        }
                    }
                    // Section closed before flush: unbind to NULL/scratch without
                    // permanently breaking the rest of the region.
                    None => {}
                    Some(_) => region.break_up(),
                }
            }
            let Some(memory) = memory else {
                let nothing = View { end: view.end, section: 0, offset: 0 };
                applied.push((start, nothing));
                let (bind_start, bind_view) = if join && crate::live::on(crate::live::Id::BindJoinZeros) {
                    let from = n.checked_sub(1).map_or(0, |n| runs[n].1.end);
                    let to = runs.get(n + 1).map_or(usize::MAX, |next| next.0);
                    beside::joined_empty_capped(
                        &region.current.lock().unwrap_or_else(|p| p.into_inner()),
                        start,
                        nothing,
                        from,
                        to,
                        fallback_size as usize,
                    )
                } else {
                    (start, nothing)
                };
                to_scratch(&mut binds, bind_start, bind_view.end);
                shown.push((bind_start, bind_view));
                continue;
            };
            applied.push((start, *view));
            let (start, view) = if join && known {
                let from = n.checked_sub(1).map_or(0, |n| runs[n].1.end);
                let to = runs.get(n + 1).map_or(usize::MAX, |next| next.0);
                joined(&region.current.lock().unwrap_or_else(|p| p.into_inner()), start, *view, from, to)
            } else {
                (start, *view)
            };
            shown.push((start, view));
            binds.push(vk::SparseMemoryBind {
                resource_offset: (start - region.base) as u64,
                size: (view.end - start) as u64,
                memory,
                memory_offset: base + view.offset,
                flags: vk::SparseMemoryBindFlags::empty(),
            });
        }
        hot::applied(region, &applied);
        if binds.is_empty() {
            // Only skipped unmaps (CORE_SCRATCH off): nothing to bind.
            continue;
        }
        touched.extend(shown.iter().map(|&(start, view)| (region.clone(), start, view.end)));
        now_shows(region, shown, &mut released);
        BINDS.fetch_add(binds.len() as u64, Ordering::Relaxed);
        lists.push((buffer.handle, binds));
        keep.push(buffer);
    }
    if !deferred_unready.is_empty() {
        let mut q = PENDING.lock().unwrap_or_else(|p| p.into_inner());
        deferred_unready.append(&mut *q);
        *q = deferred_unready;
        HAS_PENDING.store(true, Ordering::Release);
    }
    let infos: Vec<vk::SparseBufferMemoryBindInfo> = lists
        .iter()
        .map(|(buffer, binds)| vk::SparseBufferMemoryBindInfo::default().buffer(*buffer).binds(binds))
        .collect();
    if infos.is_empty() {
        return None;
    }
    BIND_CALLS.fetch_add(1, Ordering::Relaxed);
    let fail = |error: &dyn std::fmt::Debug| {
        for (region, _) in &plans {
            region.break_up();
        }
        eprintln!("oldwolf core memory sparse bind failed | {error:?}");
    };
    let Some(semaphore) = bind_semaphore(gpu) else {
        fail(&"timeline semaphore");
        return None;
    };
    // Pages already bound may be read by submitted work: with
    // CORE_REBIND_WAIT a bind waits on the GPU for the last work value
    // (every submit signals one), only for regions bound before. Off by
    // default: that work may itself wait on a title label that only work
    // queued after this bind signals, a cycle broken only by the label
    // timeout. A page the title remaps is not one its GPU work may still
    // use, as on the console, so binding at once is safe. What a queue
    // remaps in its order is: core 2 waits for labels before it submits,
    // so there the wait ends.
    let exchange = hot::own::after();
    let after = if exchange.is_some() {
        after_use::WAITS[0].fetch_add(1, Ordering::Relaxed);
        exchange
    } else if behind_work && !by_use || rebind && crate::live::on(crate::live::Id::CoreRebindWait) {
        REBIND_WAITS.fetch_add(1, Ordering::Relaxed);
        after_use::WAITS[1].fetch_add(1, Ordering::Relaxed);
        last_work(gpu)
    } else if need > work_counter(gpu) {
        REBIND_WAITS.fetch_add(1, Ordering::Relaxed);
        after_use::WAITS[if need > needed_before { 2 } else { 3 }].fetch_add(1, Ordering::Relaxed);
        last_work(gpu).map(|(semaphore, _)| (semaphore, need))
    } else {
        None
    };
    let unfinished = exchange.is_some() || after.is_some_and(|(_, value)| value > work_counter(gpu));
    crate::copy_backing::note_bind([unfinished, exchange.is_some(), from_hot, from_title, behind_work]);
    let value = BIND_VALUE.fetch_add(1, Ordering::AcqRel) + 1;
    let signals = [semaphore];
    let values = [value];
    let aside = after.and_then(|_| behind_aside(gpu));
    let beside = beside::before(gpu, &touched);
    let wait_sems: Vec<vk::Semaphore> = after.iter().chain(&aside).chain(&beside).map(|&(s, _)| s).collect();
    let wait_values: Vec<u64> = after.iter().chain(&aside).chain(&beside).map(|&(_, v)| v).collect();
    let mut timeline = vk::TimelineSemaphoreSubmitInfo::default()
        .wait_semaphore_values(&wait_values)
        .signal_semaphore_values(&values);
    let info = vk::BindSparseInfo::default()
        .wait_semaphores(&wait_sems)
        .buffer_binds(&infos)
        .signal_semaphores(&signals)
        .push_next(&mut timeline);
    // SAFETY: the submitting thread owns the queue. Region buffers and the
    // imported sections are owned by their regions (`buffer`, `held`) for as
    // long as the region lives, so they outlive the GPU-side bind.
    let at = crate::copy_backing::submit_part(2, at);
    let called = std::time::Instant::now();
    let result = unsafe { gpu.device.queue_bind_sparse(gpu.queue, &[info], vk::Fence::null()) };
    let called = called.elapsed().as_nanos() as u64;
    crate::copy_backing::submit_part(3, at);
    crate::copy_backing::SUBMIT_PARTS[6].fetch_add(1, Ordering::Relaxed);
    let pieces: usize = lists.iter().map(|(_, binds)| binds.len()).sum();
    crate::copy_backing::SUBMIT_PARTS[7].fetch_add(pieces as u64, Ordering::Relaxed);
    crate::long_frames::bind_sent(pieces, called);
    drop(keep);
    if !released.is_empty() {
        HELD_RELEASED.fetch_add(released.len() as u64, Ordering::Relaxed);
        retire(gpu, Retiring { buffers: released, ..Retiring::default() });
    }
    match result {
        Ok(()) => {
            note_bind_signaled(gpu, value);
            beside::main_bound(gpu, value, &touched, news);
            bind_clock::sent(0, gpu, (semaphore, value), after.iter().chain(&aside).chain(&beside).copied(), at, pieces);
            Some((semaphore, value))
        }
        Err(error) => {
            for (region, _) in &plans {
                region.break_up();
            }
            *device_lost = report_sparse_bind_error(gpu, "", error, Some(semaphore), infos.len(), pieces, wait_sems.len(), called);
            None
        }
    }
}

/// The binds being made leave `region` with `shown` (section 0: nothing). `released`
/// gets the imports that none of its pages shows any more.
fn now_shows(region: &Region, shown: Vec<(usize, View)>, released: &mut Vec<Arc<Buffer>>) {
    let mut current = region.current.lock().unwrap_or_else(|p| p.into_inner());
    let mut pieces = region.pieces.lock().unwrap_or_else(|p| p.into_inner());
    let mut gone = Vec::new();
    for (start, view) in shown {
        show(&mut current, &mut pieces, start, view, &mut gone);
    }
    LISTS[0].fetch_add(1, Ordering::Relaxed);
    LISTS[1].fetch_add(current.len() as u64, Ordering::Relaxed);
    LISTS[2].fetch_max(current.len() as u64, Ordering::Relaxed);
    if current.len() >= 1000 && LISTS_ADJ_SAMPLE.fetch_add(1, Ordering::Relaxed).is_multiple_of(256) {
        let counts = classify_adjacent(&current);
        for (dst, val) in LISTS_ADJ.iter().zip(counts) {
            dst.store(val, Ordering::Relaxed);
        }
    }
    let mut held = region.held.lock().unwrap_or_else(|p| p.into_inner());
    if crate::live::on(crate::live::Id::BindCounts) {
        gone.retain(|handle| !pieces.contains_key(handle));
        released.extend(gone.iter().filter_map(|handle| held.remove(handle)));
        debug_assert!(held.keys().all(|handle| pieces.contains_key(handle)));
    } else {
        let still: std::collections::HashSet<usize> = current.values().map(|v| v.section).collect();
        held.retain(|handle, import| {
            let keep = still.contains(handle);
            if !keep {
                released.push(import.clone());
            }
            keep
        });
    }
}

/// Merges adjacent binds into runs: the same section at contiguous offsets,
/// or unbinds (section 0) side by side, become one `SparseMemoryBind`.
/// The map already holds only the latest bind of each page in this flush.
pub(crate) fn coalesce(map: &BTreeMap<usize, View>) -> Vec<(usize, View)> {
    let mut runs: Vec<(usize, View)> = Vec::with_capacity(map.len().min(64));
    for (&start, &view) in map {
        if let Some((at, last)) = runs.last_mut()
            && last.end == start
            && last.section == view.section
            && (view.section == 0 || last.offset + (start - *at) as u64 == view.offset)
        {
            last.end = view.end;
            continue;
        }
        runs.push((start, view));
    }
    runs
}

/// Drops every view piece in `[start, end)`, keeping the parts outside.
pub(crate) fn remove_overlap(views: &mut ViewMap, start: usize, end: usize) {
    let hit: Vec<(usize, View)> = views
        .before_rev(end)
        .take_while(|(_, v)| v.end > start)
        .collect();
    for (at, view) in hit {
        views.remove(&at);
        if at < start {
            views.insert(at, View { end: start, ..view });
        }
        if view.end > end {
            views.insert(end, View { end: view.end, section: view.section, offset: view.offset + (end - at) as u64 });
        }
    }
}

/// `remove_overlap` on a plain map (a flush's per-region bind plan).
pub(crate) fn remove_overlap_map(views: &mut BTreeMap<usize, View>, start: usize, end: usize) {
    let hit: Vec<(usize, View)> = views
        .range(..end)
        .rev()
        .take_while(|(_, v)| v.end > start)
        .map(|(&a, &v)| (a, v))
        .collect();
    for (at, view) in hit {
        views.remove(&at);
        if at < start {
            views.insert(at, View { end: start, ..view });
        }
        if view.end > end {
            views.insert(end, View { end: view.end, section: view.section, offset: view.offset + (end - at) as u64 });
        }
    }
}

/// `view` at `start` with the pieces of `current` on either side that go on in the same memory: bound as one piece they
/// are one entry of the list Windows walks at every bind (`AddVaRangeToVadRangeList`; one list per sparse buffer).
/// Only whole pieces, none that is bound anew in this flush (`from..to` is free of those), none over 64 MiB.
fn joined(current: &BTreeMap<usize, View>, start: usize, view: View, from: usize, to: usize) -> (usize, View) {
    const MOST: usize = 1024 * SPARSE_PAGE;
    let mut whole = (start, view);
    if let Some((&at, left)) = current.range(..start).next_back()
        && at >= from
        && start - at <= MOST
        && left.end == start
        && left.section == view.section
        && left.offset + (start - at) as u64 == view.offset
    {
        whole = (at, View { offset: left.offset, ..view });
    }
    if let Some(right) = current.get(&view.end)
        && right.end <= to
        && right.end - view.end <= MOST
        && right.section == view.section
        && view.offset + (view.end - start) as u64 == right.offset
    {
        whole.1.end = right.end;
    }
    whole
}

/// Classifies adjacent entries in a region's `current` map to identify why
/// sparse-buffer pieces did not coalesce:
/// `[zero_adj, contig_same_sec, noncontig_same_sec, diff_host_sec, hot_boundary, hole_boundary, total_pieces]`.
fn classify_adjacent(current: &BTreeMap<usize, View>) -> [u64; 7] {
    let mut out = [0u64; 7];
    out[6] = current.len() as u64;
    let mut prev: Option<(usize, View)> = None;
    for (&start, &view) in current {
        if let Some((p_start, p_view)) = prev
            && p_view.end == start
        {
            match (p_view.section, view.section) {
                (0, 0) => out[0] += 1,
                (0, _) | (_, 0) => out[5] += 1,
                (a, b) if (a >> 63 != 0) || (b >> 63 != 0) => out[4] += 1,
                (a, b) if a == b => {
                    if p_view.offset + (p_view.end - p_start) as u64 == view.offset {
                        out[1] += 1;
                    } else {
                        out[2] += 1;
                    }
                }
                _ => out[3] += 1,
            }
        }
        prev = Some((start, view));
    }
    out
}

/// Puts `view` over whatever `views` has there, with the count of pieces of each
/// section kept right (`BIND_COUNTS`). `gone` gets the sections that had their
/// last piece there; one can come back with a later view.
fn show(
    views: &mut BTreeMap<usize, View>, pieces: &mut HashMap<usize, u32>, start: usize, view: View, gone: &mut Vec<usize>,
) {
    let hit: Vec<(usize, View)> =
        views.range(..view.end).rev().take_while(|(_, v)| v.end > start).map(|(&at, &v)| (at, v)).collect();
    // What comes first, or its own section would be gone for a moment.
    *pieces.entry(view.section).or_default() += 1;
    for &(at, old) in &hit {
        // What stays of it on either side.
        let left = u32::from(at < start) + u32::from(old.end > view.end);
        let n = pieces.entry(old.section).or_default();
        *n = *n + left - 1;
        if *n == 0 {
            pieces.remove(&old.section);
            gone.push(old.section);
        }
    }
    remove_overlap_map(views, start, view.end);
    views.insert(start, view);
}

/// The view holding all of `[address, address + bytes)`, as (view start, view).
pub(crate) fn find(views: &ViewMap, address: usize, bytes: usize) -> Option<(usize, View)> {
    let end = address.checked_add(bytes)?;
    let (at, view) = views.at_or_before(address)?;
    (view.end >= end && at <= address).then_some((at, view))
}

/// Runs `f` on this thread's snapshot of the view table, refreshed only when
/// the table changed since this thread last looked.
fn with_snapshot<R>(f: impl FnOnce(&Snapshot) -> R) -> R {
    with_snapshot_at(|_, snap| f(snap))
}

/// The same with the epoch it is of.
fn with_snapshot_at<R>(f: impl FnOnce(u64, &Snapshot) -> R) -> R {
    let epoch = EPOCH.load(Ordering::Acquire);
    LOCAL.with(|local| {
        // Timed whole (waiting for another thread's rebuild counts too).
        if local.borrow().0 != epoch { cold(&SNAPSHOT_NS, || {
            let mut shared = SNAPSHOT.lock().unwrap_or_else(|p| p.into_inner());
            if shared.0 < epoch || shared.1.is_none() {
                let guard = TABLE.read().unwrap_or_else(|p| p.into_inner());
                // Writers bump the epoch under the write lock: stable here.
                let now = EPOCH.load(Ordering::Acquire);
                let snap = guard.as_ref().map(snapshot_of).unwrap_or_default();
                *shared = (now, Some(snap));
            }
            let (at, snap) = (shared.0, shared.1.clone().unwrap_or_default());
            drop(shared);
            *local.borrow_mut() = (at, snap);
        }) }
        let (at, snap) = &*local.borrow();
        f(*at, snap)
    })
}

/// How long an import is not tried again after the memory was short, so that not
/// every command waits for it.
const SHORT_FOR: std::time::Duration = std::time::Duration::from_millis(250);
static SHORT_SINCE: Mutex<Option<std::time::Instant>> = Mutex::new(None);

fn section_buffer(gpu: &Arc<Gpu>, handle: usize, section: &Section) -> Result<Arc<Buffer>> {
    section.last_use.store(TICK.load(Ordering::Relaxed), Ordering::Relaxed);
    if let Some(buffer) = section.buffer.read().unwrap_or_else(|p| p.into_inner()).as_ref() {
        return Ok(buffer.clone());
    }
    note_gpu(gpu);
    let _once = IMPORT.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(buffer) = section.buffer.read().unwrap_or_else(|p| p.into_inner()).as_ref() {
        return Ok(buffer.clone());
    }
    anyhow::ensure!(!section.failed.load(Ordering::Acquire), "core memory: section {handle:#x} import failed before");
    let mut short = SHORT_SINCE.lock().unwrap_or_else(|p| p.into_inner());
    anyhow::ensure!(short.is_none_or(|since| since.elapsed() >= SHORT_FOR), "core memory: section {handle:#x} waits for memory");
    let size = usize::try_from(section.size)?;
    let import = || Buffer::from_core_section(gpu, section.size, &[SectionRange { handle, offset: 0, size }]);
    let mut buffer = import();
    // What work that ends just now gives back can be enough.
    for ms in [1, 4, 16] {
        if !buffer.as_ref().is_err_and(crate::copy_backing::allocation_error) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(ms));
        buffer = import();
    }
    if let Err(error) = &buffer {
        IMPORT_FAILURES.fetch_add(1, Ordering::Relaxed);
        // Too little memory passes, everything else fails the same way again.
        if crate::copy_backing::allocation_error(error) {
            *short = Some(std::time::Instant::now());
        } else {
            section.failed.store(true, Ordering::Release);
        }
    }
    drop(short);
    let mut buffer = buffer.with_context(|| format!("core memory: import section {handle:#x} ({size} bytes)"))?;
    buffer.set_section_alive(vec![section.alive.clone()]);
    let buffer = Arc::new(buffer);
    IMPORTS.fetch_add(1, Ordering::Relaxed);
    IMPORTED_BYTES.fetch_add(section.size, Ordering::Relaxed);
    LIVE.lock().unwrap_or_else(|p| p.into_inner()).push((Arc::downgrade(&buffer), section.size));
    LIVE_BYTES.fetch_add(section.size, Ordering::Relaxed);
    *section.buffer.write().unwrap_or_else(|p| p.into_inner()) = Some(buffer.clone());
    Ok(buffer)
}

enum Found {
    Placed(Arc<Placed>, u64),
    Ready(Arc<Buffer>, u64),
    Cold(usize, Arc<Section>, u64),
    Region(Arc<Region>, u64),
}

/// A range that crosses views inside one placeholder region: usable through
/// the region's sparse buffer when live views tile all of it.
fn region_range(snap: &Snapshot, address: usize, bytes: usize) -> Option<Found> {
    let end = address.checked_add(bytes)?;
    let region = region_of(&snap.regions, address, end)?;
    if region.broken.load(Ordering::Acquire) {
        return None;
    }
    let mut reach = address;
    let cursor = crate::live::on(crate::live::Id::ViewCursor);
    snap.views.walk_from(address, end, cursor, |start, view| {
        if start > reach {
            return false;
        }
        if view.end <= reach {
            return true;
        }
        let Some(section) = snap.sections.get(&view.section).filter(|s| s.alive.load(Ordering::Acquire)) else {
            return false;
        };
        section.last_use.store(TICK.load(Ordering::Relaxed), Ordering::Relaxed);
        reach = view.end;
        reach < end
    })?;
    (reach >= end).then(|| Found::Region(region.clone(), (address - region.base) as u64))
}

/// Remaining contiguous mapped bytes from `address` within the live
/// core-memory `Placed` allocation or contiguous mapped `View`s (lock-free
/// thread-local snapshot lookup). Used to size root CBV/SRV/UAV dependency
/// ranges when no logical resource span was registered.
pub(crate) fn view_remaining(address: u64) -> Option<u64> {
    if !enabled() || address == 0 {
        return None;
    }
    let addr = address as usize;
    with_snapshot(|snap| {
        if let Some((_, p)) = snap.placed.range(..=addr).next_back()
            && addr < p.end
        {
            return Some((p.end - addr) as u64);
        }
        let cursor = crate::live::on(crate::live::Id::ViewCursor);
        let mut reach: Option<usize> = None;
        snap.views.walk_from(addr, usize::MAX, cursor, |start, view| {
            let Some(last) = reach else {
                // The first view was already resolved by the caller.
                if addr >= view.end {
                    return false;
                }
                reach = Some(view.end);
                return true;
            };
            if start > last || !snap.sections.get(&view.section).is_some_and(|s| s.alive.load(Ordering::Acquire)) {
                return false;
            }
            reach = Some(last.max(view.end));
            true
        })?;
        Some((reach? - addr) as u64)
    })
}

/// Whether `OLDWOLF_CORE_TRACE_HASH` (a comma list of shader hashes, the
/// first 16 hex digits) names this shader, for `describe` lines per dispatch.
pub(crate) fn traced(shader: &str) -> bool {
    static HASHES: OnceLock<Vec<u64>> = OnceLock::new();
    let hashes = HASHES.get_or_init(|| {
        std::env::var("OLDWOLF_CORE_TRACE_HASH")
            .unwrap_or_default()
            .split(',')
            .filter_map(|h| u64::from_str_radix(h.trim().trim_start_matches("0x"), 16).ok())
            .collect()
    });
    !hashes.is_empty()
        && shader.get(..16).and_then(|h| u64::from_str_radix(h, 16).ok()).is_some_and(|h| hashes.contains(&h))
}

/// What backs `[address, address + bytes)` right now, in a few words: a
/// placed buffer, a region with each 64 KiB page's view or scratch, a plain
/// section view, or nothing core (the old path).
pub(crate) fn describe(address: u64, bytes: u64) -> String {
    let Ok(guard) = TABLE.read() else { return "table poisoned".into() };
    let Some(t) = guard.as_ref() else { return "no core table".into() };
    describe_in(t, address, bytes)
}

/// `describe` that never blocks (for crash handlers: the faulting thread
/// may hold the table).
pub(crate) fn describe_try(address: u64, bytes: u64) -> String {
    let Ok(guard) = TABLE.try_read() else { return "table busy".into() };
    let Some(t) = guard.as_ref() else { return "no core table".into() };
    describe_in(t, address, bytes)
}

fn describe_in(t: &Table, address: u64, bytes: u64) -> String {
    let address = address as usize;
    let end = address.saturating_add((bytes as usize).max(1));
    if let Some((_, p)) = t.placed.range(..=address).next_back()
        && end <= p.end
    {
        return format!("placed {:#x}..{:#x} made={}", p.base, p.end, p.buffer.get().is_some());
    }
    let view_at = |page: usize| {
        t.views.at_or_before(page).filter(|(_, v)| page < v.end).map(|(at, v)| {
            let alive = t.sections.get(&v.section).is_some_and(|s| s.alive.load(Ordering::Acquire));
            format!("section {:#x}+{:#x}{}", v.section, v.offset + (page - at) as u64, if alive { "" } else { " CLOSED" })
        })
    };
    if let Some((_, r)) = t.regions.range(..=address).next_back()
        && address < r.end
    {
        let first = address & !(SPARSE_PAGE - 1);
        let null = r.residency.load(Ordering::Acquire);
        let scratch = crate::live::on(crate::live::Id::CoreScratch);
        let pages: Vec<String> = (first..end.min(r.end))
            .step_by(SPARSE_PAGE)
            .take(16)
            .map(|page| {
                let what = view_at(page).unwrap_or_else(|| if null { "NULL".into() } else if scratch { "SCRATCH".into() } else { "unmapped (last binding kept)".into() });
                format!("{page:#x}: {what}")
            })
            .collect();
        return format!(
            "region {:#x}..{:#x} made={} bound={} broken={} pages=[{}]{}",
            r.base,
            r.end,
            r.buffer.get().is_some(),
            r.bound.load(Ordering::Acquire),
            r.broken.load(Ordering::Acquire),
            pages.join("; "),
            if end.min(r.end) > first + 16 * SPARSE_PAGE { " ..." } else { "" },
        );
    }
    match view_at(address) {
        Some(view) => format!("view {view}"),
        None => "not core (old path)".into(),
    }
}

/// A word of title memory seen through our own view of its section, which
/// stays whatever the title does with its addresses. Reading through the
/// title's address needs Windows to vouch for it on every look.
pub(crate) struct Word {
    _pages: Arc<Buffer>,
    at: *const u8,
    wide: bool,
}

/// The view a word of the title is in, when that section is imported
/// already; nothing is imported for a look.
pub(crate) fn word(address: u64, wide: bool) -> Option<Word> {
    let bytes = if wide { 8 } else { 4 };
    if !enabled() || address == 0 || !address.is_multiple_of(bytes) {
        return None;
    }
    let address = usize::try_from(address).ok()?;
    hot::own::keep_home(address);
    with_snapshot(|snap| {
        let (at, view) = find(&snap.views, address, bytes as usize)?;
        let section = snap.sections.get(&view.section)?;
        if !section.alive.load(Ordering::Acquire) || section.failed.load(Ordering::Acquire) {
            return None;
        }
        let offset = view.offset + (address - at) as u64;
        if offset.checked_add(bytes)? > section.size {
            return None;
        }
        let pages = section.buffer.read().unwrap_or_else(|p| p.into_inner()).clone()?;
        let base = pages.coherent_address()?.as_ptr().cast::<u8>();
        // SAFETY: inside the section, checked above, and so inside our view.
        let at = unsafe { base.add(offset as usize) }.cast_const();
        Some(Word { _pages: pages, at, wide })
    })
}

impl Word {
    pub(crate) fn load(&self) -> u64 {
        use std::arch::x86_64::{_mm_clflush, _mm_mfence};
        // SAFETY: `_pages` keeps the view, and the word is aligned in it.
        unsafe {
            // The title may write it through a write-combined view, which
            // need not take the line out of this core's cache.
            _mm_clflush(self.at);
            _mm_mfence();
            if self.wide {
                self.at.cast::<u64>().read_volatile()
            } else {
                u64::from(self.at.cast::<u32>().read_volatile())
            }
        }
    }
}

/// (buffer, offset) for a guest range: the section import when one title
/// view holds it, else the region's sparse buffer when it crosses views.
pub(crate) fn resolve(gpu: &Arc<Gpu>, address: u64, bytes: u64) -> Option<(Arc<Buffer>, u64)> {
    resolve_inner(gpu, address, bytes, true, false)
}

/// Like [`resolve`], for a D3D12 root CBV whose maximum hardware read range is
/// 64 KiB even when the caller passes an unknown length (`<= 4`).
pub(crate) fn resolve_cbv(gpu: &Arc<Gpu>, address: u64, bytes: u64) -> Option<(Arc<Buffer>, u64)> {
    resolve_inner(gpu, address, bytes, true, true)
}

/// Host-backed `(buffer, offset)` for a guest range, excluding VRAM-only
/// `placed` allocations so GPU transfer writes land directly in the title's
/// imported host memory pages.
pub(crate) fn resolve_host(gpu: &Arc<Gpu>, address: u64, bytes: u64) -> Option<(Arc<Buffer>, u64)> {
    resolve_inner(gpu, address, bytes, false, false)
}

fn resolve_inner(
    gpu: &Arc<Gpu>,
    address: u64,
    bytes: u64,
    allow_placed: bool,
    is_cbv: bool,
) -> Option<(Arc<Buffer>, u64)> {
    if !enabled() || bytes == 0 {
        return None;
    }
    let address = usize::try_from(address).ok()?;
    let bytes = usize::try_from(bytes).ok()?;
    let found = with_snapshot(|snap| {
        if let Some((&at, placed)) = snap.placed.range(..=address).next_back()
            && placed.end >= address.checked_add(bytes)?
        {
            if !allow_placed {
                return None;
            }
            let offset = (address - at) as u64;
            return Some(match placed.buffer.get() {
                Some(buffer) => Found::Ready(buffer.clone(), offset),
                None => Found::Placed(placed.clone(), offset),
            });
        }
        // Inside a placeholder region, always resolve through the region's
        // sparse buffer (mirroring the title's exact virtual page table): a
        // raw 64 MiB section buffer leaks past 64 KiB view boundaries into
        // unrelated title VAs (especially for root SRVs resolved with len=4)
        // and goes stale when pages are remapped in place.
        if let Some(end) = address.checked_add(bytes)
            && let Some(region) = region_of(&snap.regions, address, end)
            && !region.broken.load(Ordering::Acquire)
        {
            return region_range(snap, address, bytes);
        }
        let (at, view) = find(&snap.views, address, bytes)?;
        let section = snap.sections.get(&view.section)?;
        if !section.alive.load(Ordering::Acquire) || section.failed.load(Ordering::Acquire) {
            return None;
        }
        let offset = view.offset + (address - at) as u64;
        if offset.checked_add(bytes as u64)? > section.size {
            return None;
        }
        // Stamped before the buffer is read: an eviction needs it idle for
        // `IDLE` submits, so this use is never one it races.
        section.last_use.store(TICK.load(Ordering::Relaxed), Ordering::Relaxed);
        Some(match section.buffer.read().unwrap_or_else(|p| p.into_inner()).as_ref() {
            Some(buffer) => Found::Ready(buffer.clone(), offset),
            None => Found::Cold(view.section, section.clone(), offset),
        })
    })?;
    let (handle, section, offset) = match found {
        Found::Ready(buffer, offset) => return Some((buffer, offset)),
        Found::Placed(placed, offset) => {
            return match cold(&PLACE_NS, || placed_buffer(gpu, &placed)) {
                Ok(buffer) => Some((buffer, offset)),
                Err(error) => {
                    static SAID: AtomicBool = AtomicBool::new(false);
                    if !SAID.swap(true, Ordering::Relaxed) {
                        eprintln!("oldwolf core memory VRAM placement failed | {error:#}");
                    }
                    None
                }
            };
        }
        Found::Region(region, offset) => {
            readers::handed_out_bounded(&region, address, address + bytes, is_cbv);
            return match region.buffer.get() {
                Some(buffer) => Some((buffer.clone(), offset)),
                None => cold(&FIRST_USE_NS, || region_first_use(gpu, &region)).ok().map(|buffer| (buffer, offset)),
            };
        }
        Found::Cold(handle, section, offset) => (handle, section, offset),
    };
    match cold(&IMPORT_NS, || section_buffer(gpu, handle, &section)) {
        Ok(buffer) => Some((buffer, offset)),
        Err(error) => {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Ordering::Relaxed) {
                eprintln!("oldwolf core memory import failed | {error:#}");
            }
            None
        }
    }
}

/// Title memory that is one run of a card buffer as well: what [`resolve`]
/// says of every range in it, for who asks for one address after another.
pub(crate) struct Span {
    start: u64,
    bytes: u64,
    /// Where `start` is in `buffer`.
    offset: u64,
    buffer: Arc<Buffer>,
    /// What is behind it: an import nobody asks for is taken out.
    sections: Vec<Arc<Section>>,
    region: Option<Arc<Region>>,
    /// The epoch it was found in.
    epoch: u64,
    tick: u64,
}

impl Span {
    /// A buffer that is at `start` from end to end, whatever the title maps.
    pub(crate) fn whole(start: u64, buffer: Arc<Buffer>) -> Self {
        let epoch = u64::MAX;
        Self { start, bytes: buffer.size, offset: 0, buffer, sections: Vec::new(), region: None, epoch, tick: 0 }
    }

    /// Whether [`resolve`] still says the same of it. No may be wrong.
    pub(crate) fn holds(&self) -> bool {
        CHANGED_AT.before(self.start as usize, (self.start + self.bytes) as usize, self.epoch)
            && !self.buffer.is_dead()
            && self.sections.iter().all(|section| section.alive.load(Ordering::Acquire))
            && self.region.as_ref().is_none_or(|region| !region.broken.load(Ordering::Acquire))
    }

    /// Where `[address, address + bytes)` is in the buffer, if it is in here.
    #[inline]
    pub(crate) fn find(&self, address: u64, bytes: u64) -> Option<u64> {
        let at = address.checked_sub(self.start)?;
        (at.checked_add(bytes)? <= self.bytes).then(|| self.offset + at)
    }

    /// Submits since somebody used it.
    pub(crate) fn unused_for(&self) -> u64 {
        TICK.load(Ordering::Relaxed).saturating_sub(self.tick)
    }

    /// Whether an address in here has the same address on the card for as long
    /// as the buffer lives: in a region the pages behind it change, not the
    /// buffer. (The memory of a test is nobody's to take out.)
    #[inline]
    pub(crate) fn steady(&self) -> bool {
        self.region.is_some() || cfg!(test)
    }

    /// The addresses it is about.
    pub(crate) fn reach(&self) -> (u64, u64) {
        (self.start, self.start + self.bytes)
    }

    /// The buffer, for a range that is in here and is being used.
    #[inline]
    pub(crate) fn used(&mut self) -> &Arc<Buffer> {
        let tick = TICK.load(Ordering::Relaxed);
        if self.tick != tick {
            self.tick = tick;
            self.sections.iter().for_each(|section| section.last_use.store(tick, Ordering::Relaxed));
        }
        &self.buffer
    }

    #[inline]
    pub(crate) fn used_ref(&self) -> &Arc<Buffer> {
        &self.buffer
    }

    /// The card gets `[address, address + bytes)`, which is in here.
    #[inline]
    pub(crate) fn given(&self, address: u64, bytes: u64) {
        if let Some(region) = &self.region {
            readers::given(region, address as usize, (address + bytes) as usize);
        }
    }

    /// What of it is in `[from, to)`.
    pub(crate) fn within(mut self, from: u64, to: u64) -> Option<Self> {
        let (start, end) = (self.start.max(from), (self.start + self.bytes).min(to));
        self.offset += start - self.start;
        (self.start, self.bytes) = (start, end.checked_sub(start)?);
        Some(self)
    }
}

/// Views one span is made of at most, if the range asked for has no more.
const SPAN_VIEWS: usize = 64;
/// The same for a wide one, to either side: 32 MiB of 64 KiB pages.
const WIDE_VIEWS: usize = 512;

/// The span around `[address, address + bytes)`. `None` where [`resolve`] has
/// to look each time: nothing is imported there yet, or it is a mix.
///
/// A `wide` one goes on to both sides, for who keeps it: with one side alone
/// the span of every page is another. It has no sections to look after. In a
/// region its binds hold the imports ([`Region::held`]), and a section that
/// is closed takes its views along, which [`moved`] tells.
pub(crate) fn span(address: u64, bytes: u64, wide: bool) -> Option<Span> {
    if !enabled() || bytes == 0 {
        return None;
    }
    let address = usize::try_from(address).ok()?;
    let end = address.checked_add(usize::try_from(bytes).ok()?)?;
    with_snapshot_at(|epoch, snap| {
        // `resolve` looks for memory of the card first, then for a region,
        // then for a view. A span ends where one that comes before begins.
        let (mut from, mut to) = (0, usize::MAX);
        if let Some((&at, placed)) = snap.placed.range(..=address).next_back() {
            if placed.end > address {
                let buffer = placed.buffer.get().filter(|_| placed.end >= end)?;
                return Span { epoch, ..Span::whole(at as u64, buffer.clone()) }.within(0, placed.end as u64);
            }
            from = placed.end;
        }
        if let Some((&at, _)) = snap.placed.range(address + 1..).next() {
            to = at;
        }
        let near = snap.regions.range(..=address).next_back().map(|(_, region)| region);
        let mut sections: Vec<Arc<Section>> = Vec::with_capacity(8);
        if let Some(region) = near.filter(|region| region.end > address) {
            let buffer = region.buffer.get().filter(|_| region.end >= end && !region.broken.load(Ordering::Acquire))?;
            let cursor = crate::live::on(crate::live::Id::ViewCursor);
            let (mut reach, mut views, mut last) = (address, 0, None);
            let most = if wide { WIDE_VIEWS } else { SPAN_VIEWS };
            let first = snap.views.walk_from(address, region.end, cursor, |start, view| {
                if start > reach || (views >= most && reach >= end) {
                    return false;
                }
                if view.end <= reach {
                    return true;
                }
                if last != Some(view.section) {
                    let section = snap.sections.get(&view.section).filter(|s| s.alive.load(Ordering::Acquire));
                    let Some(section) = section else { return false };
                    if !wide {
                        sections.push(section.clone());
                    }
                    last = Some(view.section);
                }
                reach = view.end;
                views += 1;
                true
            })?;
            if reach < end {
                return None;
            }
            let mut first = first;
            if wide {
                for (start, view) in snap.views.before_rev(first).take(WIDE_VIEWS) {
                    if view.end != first || start < region.base {
                        break;
                    }
                    if last != Some(view.section) {
                        let alive = |section: &Arc<Section>| section.alive.load(Ordering::Acquire);
                        if !snap.sections.get(&view.section).is_some_and(alive) {
                            break;
                        }
                        last = Some(view.section);
                    }
                    first = start;
                }
            }
            let region_too = Some(region.clone());
            let span = Span { sections, region: region_too, epoch, ..Span::whole(region.base as u64, buffer.clone()) };
            let (from, to) = (from.max(first), to.min(reach).min(region.end));
            if from < to {
                // Who has it asks for one address after another in it.
                region.marks.set(region.end - region.base, from - region.base, to - region.base);
            }
            return span.within(from as u64, to as u64);
        }
        from = from.max(near.map_or(0, |region| region.end));
        if let Some((&at, _)) = snap.regions.range(address + 1..).next() {
            to = to.min(at);
        }
        let (at, view) = find(&snap.views, address, end - address)?;
        let section = snap.sections.get(&view.section)?;
        if !section.alive.load(Ordering::Acquire) || section.failed.load(Ordering::Acquire) {
            return None;
        }
        let buffer = section.buffer.read().unwrap_or_else(|p| p.into_inner()).clone()?;
        let bytes = ((view.end - at) as u64).min(section.size.checked_sub(view.offset)?);
        sections.push(section.clone());
        Span { start: at as u64, bytes, offset: view.offset, buffer, sections, region: None, epoch, tick: 0 }
            .within(from as u64, to as u64)
    })
    .filter(|span| span.find(address as u64, (end - address) as u64).is_some())
}

#[cfg(test)]
pub(crate) fn clear_test_device_caches() {
    SCRATCHES.lock().unwrap_or_else(|p| p.into_inner()).clear();
    beside::clear();
    BIND_SEMAPHORES.lock().unwrap_or_else(|p| p.into_inner()).clear();
    WORK.lock().unwrap_or_else(|p| p.into_inner()).clear();
    LAST_WORK_GLOBAL.store(0, Ordering::Release);
    FRAME_WORKS.lock().unwrap_or_else(|p| p.into_inner()).clear();
    HOST_FLUSH.lock().unwrap_or_else(|p| p.into_inner()).clear();
    FILL_POOLS.lock().unwrap_or_else(|p| p.into_inner()).clear();
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Whatever is mapped over what: the counts say what a walk over all views
    /// says. Prints what either costs in a region of 100,000 views.
    #[test]
    fn counts_know_which_sections_are_shown() {
        const PAGE: usize = SPARSE_PAGE;
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut below = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as usize % n
        };
        let walk = |views: &BTreeMap<usize, View>| {
            let mut found = HashMap::new();
            views.values().for_each(|view| *found.entry(view.section).or_insert(0u32) += 1);
            found
        };
        let (mut views, mut pieces) = (BTreeMap::new(), HashMap::new());
        for _ in 0..3000 {
            let before = walk(&views);
            let mut gone = Vec::new();
            for _ in 0..1 + below(4) {
                let start = below(200) * PAGE;
                let view = View { end: start + (1 + below(30)) * PAGE, section: below(12), offset: 0 };
                show(&mut views, &mut pieces, start, view, &mut gone);
            }
            let now = walk(&views);
            assert_eq!(now, pieces);
            assert!(before.keys().filter(|section| !now.contains_key(section)).all(|section| gone.contains(section)));
        }
        let (mut views, mut pieces) = (BTreeMap::new(), HashMap::new());
        let one = |at: usize, section: usize| (at * PAGE, View { end: (at + 1) * PAGE, section, offset: 0 });
        for at in 0..100_000 {
            let (start, view) = one(at, 1 + at % 3000);
            show(&mut views, &mut pieces, start, view, &mut Vec::new());
        }
        let started = std::time::Instant::now();
        for n in 0..1000 {
            let (start, view) = one(below(100_000), 5000 + n);
            show(&mut views, &mut pieces, start, view, &mut Vec::new());
        }
        let counted = started.elapsed().as_nanos() / 1000;
        let started = std::time::Instant::now();
        let still: std::collections::HashSet<usize> = views.values().map(|view| view.section).collect();
        println!("one view: put in and counted {counted} ns | the walk over all {} us", started.elapsed().as_micros());
        assert_eq!(still.len(), pieces.len());
    }

    /// The GPU tests share the global table and counters: one at a time.
    pub(crate) static SERIAL: Mutex<()> = Mutex::new(());

    thread_local! {
        /// Core memory on for this test thread only (tests run side by side).
        pub(crate) static FORCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        /// Import budget / idle submits for this test thread.
        pub(crate) static BUDGET: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
        pub(crate) static IDLE: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
    }

    /// Run from the tests of core 2, whose queues these mappings are on.
    pub(crate) fn newer_mapping_cuts_the_ones_that_wait() {
        type Target = Option<(usize, u64)>;
        let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        const P: usize = SPARSE_PAGE;
        let page = |n: usize| (n * P) as u64;
        let region = Arc::new(Region {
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
        });
        let seen = |binds: &[Bind]| binds.iter().map(|b| (b.start / P, b.end / P, b.target)).collect::<Vec<_>>();
        let left = |start: usize, end: usize, target: Target, was: Target| {
            seen(&left_of(Bind { region: region.clone(), start: start * P, end: end * P, target, unordered: false }, was))
        };
        let ranges = [(page(8), page(8)), (page(32), page(4))];
        let ((), id) = in_order(ranges.into_iter(), || {
            assert_eq!(left(8, 16, Some((7, 0)), None), []);
            assert_eq!(left(33, 34, None, None), []);
            assert_eq!(left(15, 17, Some((7, 0)), None), [(16, 17, Some((7, page(1))))], "what is not inside");
            assert_eq!(left(20, 21, Some((7, 0)), None), [(20, 21, Some((7, 0)))]);
        });
        let id = id.expect("three binds");
        assert_eq!(left(10, 12, Some((9, 0)), None), [(10, 12, Some((9, 0)))]);
        assert_eq!(left(33, 40, None, None), [(33, 40, None)]);
        let waited = seen(&drop_ordered(id).expect("still there").binds);
        assert_eq!(waited, [(8, 10, Some((7, 0))), (12, 16, Some((7, page(4)))), (15, 16, Some((7, 0)))]);
        assert!(drop_ordered(id).is_none());
        let ((), none) = in_order(ranges.into_iter(), || ());
        assert!(none.is_none() && ordered().is_empty());

        // A view of pages 4 to 40 that still waits for its queue, and two
        // ranges mapped out of its middle: the view goes whole and its ends
        // come back. Nothing of that is for the GPU at once.
        let ((), first) = in_order([(page(4), page(36))].into_iter(), || {
            assert_eq!(left(4, 40, Some((5, page(1))), None), []);
        });
        let ((), second) = in_order(ranges.into_iter(), || {
            assert_eq!(left(4, 40, None, Some((5, page(1)))), []);
            assert_eq!(left(4, 8, Some((5, page(1))), None), []);
            assert_eq!(left(16, 40, Some((5, page(13))), None), []);
            assert_eq!(left(8, 16, Some((6, 0)), None), []);
            assert_eq!(left(16, 40, None, Some((5, page(13)))), []);
            assert_eq!(left(16, 32, Some((5, page(13))), None), []);
            assert_eq!(left(36, 40, Some((5, page(33))), None), []);
            assert_eq!(left(32, 36, Some((6, page(8))), None), []);
        });
        let of = |id: Option<u64>| seen(&drop_ordered(id.expect("binds")).expect("still there").binds);
        assert_eq!(of(first), [(4, 40, Some((5, page(1))))]);
        assert_eq!(
            of(second),
            [
                (8, 16, None),
                (32, 36, None),
                (32, 36, Some((5, page(29)))),
                (8, 16, Some((6, 0))),
                (32, 36, None),
                (32, 36, Some((6, page(8)))),
            ]
        );

        // An end that comes back as something else, and one that stays away.
        let ((), third) = in_order([(page(8), page(8))].into_iter(), || {
            assert_eq!(left(4, 20, None, Some((5, 0))), []);
            assert_eq!(left(4, 8, Some((6, 0)), None), [(4, 8, Some((6, 0)))]);
        });
        assert_eq!(of(third), [(8, 16, None)]);
        let mut pending = PENDING.lock().unwrap_or_else(|p| p.into_inner());
        let (gone, others) = std::mem::take(&mut *pending).into_iter().partition(|b| Arc::ptr_eq(&b.region, &region));
        *pending = others;
        assert_eq!(seen(&gone), [(16, 20, None)]);
        assert!(ordered().is_empty());
    }

    /// Over the budget, an idle import that only its section holds is taken
    /// out (freed once the GPU is past it) and made again on its next
    /// resolve; one that something else still holds is left. A region lets
    /// go of an import once none of its pages is bound to it.
    #[test]
    fn gpu_core_memory_idle_imports_are_evicted_and_regions_release_unbound() -> Result<()> {
        let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        FORCE.with(|f| f.set(true));
        BUDGET.with(|b| b.set(Some(1)));
        IDLE.with(|i| i.set(Some(4)));
        let gpu = Gpu::open()?;
        const SIZE: usize = 0x2_0000;
        let a = TestSection::new(SIZE)?;
        let b = TestSection::new(SIZE)?;
        section_opened(a.handle, SIZE as u64, true);
        section_opened(b.handle, SIZE as u64, true);
        let base = a.view as usize;
        view_mapped(base, SIZE, a.handle, 0);
        let section = || {
            TABLE.read().unwrap().as_ref().and_then(|t| t.sections.get(&a.handle).cloned()).context("section")
        };
        let spin = |n: u32| (0..n).for_each(|_| housekeep(&gpu));

        let (held, _) = resolve(&gpu, base as u64, 0x100).context("resolve")?;
        let pinned = EVICT_PINNED.load(Ordering::Relaxed);
        spin(64);
        assert!(section()?.buffer.read().unwrap().is_some(), "still held elsewhere: kept");
        assert!(EVICT_PINNED.load(Ordering::Relaxed) > pinned);

        let gone = Arc::downgrade(&held);
        drop(held);
        let evicted = EVICTED.load(Ordering::Relaxed);
        spin(64);
        assert!(EVICTED.load(Ordering::Relaxed) > evicted, "idle import taken out");
        assert!(section()?.buffer.read().unwrap().is_none());
        assert_eq!(gone.strong_count(), 0, "freed once the GPU is past it");
        let imports = IMPORTS.load(Ordering::Relaxed);
        let (again, off) = resolve(&gpu, (base + 0x10) as u64, 0x10).context("resolve after eviction")?;
        assert_eq!(off, 0x10);
        assert_eq!(IMPORTS.load(Ordering::Relaxed) - imports, 1, "made again");
        drop(again);
        view_unmapping(base, SIZE);

        // A region over two pages: a then b, then b's page remapped to a.
        let region_at = 0x7_0000_0000usize;
        reserved(region_at, SIZE);
        view_mapped(region_at, 0x1_0000, a.handle, 0);
        view_mapped(region_at + 0x1_0000, 0x1_0000, b.handle, 0);
        let (whole, _) = resolve(&gpu, region_at as u64, SIZE as u64).context("region")?;
        flush_binds(&gpu).context("first bind")?;
        let region = TABLE.read().unwrap().as_ref().and_then(|t| t.regions.get(&region_at).cloned()).context("region")?;
        assert!(region.held.lock().unwrap().contains_key(&b.handle));
        let released = HELD_RELEASED.load(Ordering::Relaxed);
        view_unmapping(region_at + 0x1_0000, 0x1_0000);
        view_mapped(region_at + 0x1_0000, 0x1_0000, a.handle, 0x1_0000);
        flush_binds(&gpu).context("rebind")?;
        assert!(!region.held.lock().unwrap().contains_key(&b.handle), "b no longer bound: let go");
        assert!(region.held.lock().unwrap().contains_key(&a.handle));
        assert_eq!(HELD_RELEASED.load(Ordering::Relaxed) - released, 1);
        unsafe { gpu.device.device_wait_idle()? };
        drop(whole);
        drop(region);
        freeing(region_at, SIZE);
        spin(2);
        view_unmapping(region_at, SIZE);
        drop(b);
        drop(a);
        BUDGET.with(|b| b.set(None));
        IDLE.with(|i| i.set(None));
        FORCE.with(|f| f.set(false));
        Ok(())
    }

    /// Whatever a span covers, `resolve` finds in the same buffer at the same
    /// place; and where `resolve` finds something imported, there is a span
    /// unless the range is over an edge.
    #[test]
    fn gpu_a_span_says_what_resolve_says() -> Result<()> {
        let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        FORCE.with(|f| f.set(true));
        let gpu = Gpu::open()?;
        const P: usize = SPARSE_PAGE;
        const SIZE: usize = 64 * P;
        const AT: usize = 0x7b10_0000_0000;
        let sections = [TestSection::new(SIZE)?, TestSection::new(SIZE)?];
        let [a, b] = [sections[0].handle, sections[1].handle];
        [a, b].into_iter().for_each(|handle| section_opened(handle, SIZE as u64, true));
        // Two views side by side, card memory right behind them, and a region
        // whose pages come from both sections, with a hole, card memory in
        // the hole and a view that goes on behind its end.
        view_mapped(AT, 8 * P, a, 4 * P as u64);
        view_mapped(AT + 8 * P, 4 * P, b, 0);
        placed(AT + 12 * P, 2 * P);
        view_mapped(AT + 14 * P, 2 * P, a, 0);
        let region = AT + 16 * P;
        reserved(region, 32 * P);
        for page in 0..10 {
            let (handle, offset) = if page % 3 == 2 { (b, 20 + page) } else { (a, 20 + page) };
            view_mapped(region + page * P, P, handle, (offset * P) as u64);
        }
        placed(region + 11 * P, P);
        view_mapped(region + 12 * P, 20 * P, b, 8 * P as u64);
        view_mapped(region + 32 * P, 3 * P, a, 30 * P as u64);
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut below = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        let all = 53 * P as u64;
        let (mut spans, mut nothing, mut longest) = (0, 0, 0);
        for round in 0..20_000 {
            let bytes = match below(4) {
                0 => 4,
                1 => 1 + below(0x1000),
                2 => 1 + below(3 * P as u64),
                _ => 1 + below(20 * P as u64),
            };
            let address = (AT - P) as u64 + below(all);
            let found = resolve(&gpu, address, bytes);
            let Some(mut span) = span(address, bytes, round % 2 == 1) else {
                nothing += usize::from(found.is_some());
                continue;
            };
            let (buffer, offset) = found.with_context(|| format!("a span but no memory at {address:#x}+{bytes:#x}"))?;
            assert!(Arc::ptr_eq(&buffer, span.used()));
            assert_eq!(span.find(address, bytes), Some(offset), "round {round}");
            spans += 1;
            longest = longest.max(span.bytes);
            for _ in 0..8 {
                let from = below(span.bytes);
                let most = (span.bytes - from).min(1 << below(23));
                let bytes = 1 + below(most);
                let (buffer, offset) = resolve(&gpu, span.start + from, bytes)
                    .with_context(|| format!("no memory in a span at {:#x}+{bytes:#x}", span.start + from))?;
                assert!(Arc::ptr_eq(&buffer, span.used()), "another buffer at {:#x}+{bytes:#x}", span.start + from);
                assert_eq!(span.find(span.start + from, bytes), Some(offset));
            }
            assert_eq!(span.find(span.start, span.bytes + 1), None);
            assert_eq!(span.find(span.start.wrapping_sub(1), 1), None);
        }
        eprintln!("spans={spans} nothing={nothing} longest={longest:#x}");
        assert!(spans > 8_000 && nothing < spans / 20 && longest == 20 * P as u64);

        // An import in use is stamped, once for each submit.
        let mut span = span(AT as u64, 4, false).context("span")?;
        let stamp = || TABLE.read().unwrap().as_ref().unwrap().sections[&a].last_use.load(Ordering::Relaxed);
        housekeep(&gpu);
        assert!(stamp() < TICK.load(Ordering::Relaxed));
        span.used();
        assert_eq!(stamp(), TICK.load(Ordering::Relaxed));
        drop(span);
        freeing(AT + 12 * P, 2 * P);
        freeing(region + 11 * P, P);
        view_unmapping(AT, 64 * P);
        freeing(region, 32 * P);
        flush_binds(&gpu);
        // SAFETY: test teardown, nothing else on this device.
        unsafe { gpu.device.device_wait_idle() }?;
        drop(sections);
        FORCE.with(|f| f.set(false));
        Ok(())
    }

    pub(crate) struct TestSection {
        pub(crate) handle: usize,
        view: *mut u8,
        size: usize,
    }

    impl TestSection {
        pub(crate) fn new(size: usize) -> Result<Self> {
            use windows_sys::Win32::{
                Foundation::INVALID_HANDLE_VALUE,
                System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFileEx, PAGE_READWRITE, SEC_COMMIT},
            };
            // SAFETY: plain pagefile-backed committed section and one view of it.
            unsafe {
                let handle = CreateFileMappingW(
                    INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE | SEC_COMMIT,
                    (size as u64 >> 32) as u32, size as u32, std::ptr::null(),
                );
                anyhow::ensure!(!handle.is_null(), "section: {}", std::io::Error::last_os_error());
                // Where the title has its memory (36 bits), if there is room.
                let places = (0..64usize).map(|n| 0x9_0000_0000 + (n << 30)).chain([0]);
                let view = places
                    .map(|at| MapViewOfFileEx(handle, FILE_MAP_WRITE, 0, 0, size, at as *const _))
                    .find(|view| !view.Value.is_null());
                let view = view.unwrap_or(MEMORY_MAPPED_VIEW_ADDRESS { Value: std::ptr::null_mut() });
                anyhow::ensure!(!view.Value.is_null(), "view: {}", std::io::Error::last_os_error());
                Ok(Self { handle: handle as usize, view: view.Value.cast(), size })
            }
        }

        pub(crate) fn title(&self) -> &mut [u8] {
            // SAFETY: the view lives as long as self.
            unsafe { std::slice::from_raw_parts_mut(self.view, self.size) }
        }
    }

    impl Drop for TestSection {
        fn drop(&mut self) {
            use windows_sys::Win32::{
                Foundation::CloseHandle,
                System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile},
            };
            section_closed(self.handle);
            // SAFETY: our own view and handle.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: self.view.cast() });
                CloseHandle(self.handle as _);
            }
        }
    }

    /// OLDWOLF_CORE_TRACE_HASH lines: a range names its section view and
    /// offset, a reserved region names each page's view or scratch, and an
    /// address outside core memory says so.
    #[test]
    fn describe_names_views_region_pages_and_the_old_path() {
        let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        FORCE.with(|f| f.set(true));
        const BASE: usize = 0x7a51_0000_0000;
        let handle = 0x5e55_0001;
        section_opened(handle, 0x4_0000, true);
        view_mapped(BASE, 0x2_0000, handle, 0x1_0000);
        let one = describe(BASE as u64 + 0x1_0010, 16);
        assert!(one.contains(&format!("section {handle:#x}+0x20010")), "{one}");
        reserved(BASE + 0x100_0000, 4 * SPARSE_PAGE);
        view_mapped(BASE + 0x100_0000 + SPARSE_PAGE, SPARSE_PAGE, handle, 0);
        let region = describe((BASE + 0x100_0000) as u64, 3 * SPARSE_PAGE as u64);
        assert!(region.starts_with("region "), "{region}");
        assert!(region.contains(&format!("{:#x}: section {handle:#x}+0x0", BASE + 0x100_0000 + SPARSE_PAGE)), "{region}");
        assert_eq!(region.matches("SCRATCH").count() + region.matches("unmapped").count(), 2, "{region}");
        assert_eq!(describe(0x10, 4), "not core (old path)");
        view_unmapping(BASE + 0x100_0000 + SPARSE_PAGE, SPARSE_PAGE);
        freeing(BASE + 0x100_0000, 4 * SPARSE_PAGE);
        view_unmapping(BASE, 0x2_0000);
        section_closed(handle);
        FORCE.with(|f| f.set(false));
    }

    /// core01-04: the title reads GPU writes to core memory straight, so a
    /// batch through the shared submit carries its own GPU-to-host barrier
    /// (the caller's command buffer has none here), also a batch with no
    /// command buffer, and the title sees the written bytes after the fence.
    #[test]
    fn gpu_core_memory_submit_ends_batches_with_a_host_barrier() -> Result<()> {
        use ash::vk;
        let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        FORCE.with(|f| f.set(true));
        let gpu = Gpu::open()?;
        const SIZE: usize = 4 << 20;
        let a = TestSection::new(SIZE)?;
        section_opened(a.handle, SIZE as u64, true);
        let base = a.view as usize;
        view_mapped(base, SIZE, a.handle, 0);
        let (buffer, offset) = resolve(&gpu, (base + 0x2_0000) as u64, 0x1000).context("resolve")?;
        let d = &gpu.device;
        let flushes = HOST_FLUSHES.load(Ordering::Relaxed);
        unsafe {
            let pool = d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(gpu.family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))?[0];
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            d.cmd_fill_buffer(cmd, buffer.handle, offset, 0x1000, 0x3ED0_0028);
            d.end_command_buffer(cmd)?;
            let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            crate::copy_backing::submit(&gpu, &commands, fence).map_err(|e| anyhow::anyhow!("submit {e:?}"))?;
            d.wait_for_fences(&[fence], true, u64::MAX)?;
            let words = std::slice::from_raw_parts(a.view.add(0x2_0000).cast::<u32>(), 0x400);
            assert!(words.iter().all(|&w| w == 0x3ED0_0028), "title sees the GPU's bytes after the fence");
            assert_eq!(HOST_FLUSHES.load(Ordering::Relaxed) - flushes, 1, "one batch, one host barrier");
            // Two batches, the second with no command buffer of its own.
            d.reset_fences(&[fence])?;
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            d.cmd_fill_buffer(cmd, buffer.handle, offset, 0x1000, 0x1234_5678);
            d.end_command_buffer(cmd)?;
            let infos = [vk::SubmitInfo2::default().command_buffer_infos(&commands), vk::SubmitInfo2::default()];
            crate::copy_backing::submit_infos(&gpu, &infos, fence).map_err(|e| anyhow::anyhow!("submit {e:?}"))?;
            d.wait_for_fences(&[fence], true, u64::MAX)?;
            assert!(words.iter().all(|&w| w == 0x1234_5678));
            assert_eq!(HOST_FLUSHES.load(Ordering::Relaxed) - flushes, 3);
            d.queue_wait_idle(gpu.queue)?;
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
        }
        drop(buffer);
        view_unmapping(base, SIZE);
        Ok(())
    }

    /// One title view onto a committed section resolves to the section's one
    /// import; the GPU and the title see the same bytes both ways (no copy);
    /// a remap moves resolution; imports stay one per section.
    #[test]
    fn gpu_core_memory_section_is_shared_without_copies() -> Result<()> {
        use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};
        let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        FORCE.with(|f| f.set(true));
        let gpu = Gpu::open()?;
        const SIZE: usize = 8 << 20;
        let a = TestSection::new(SIZE)?;
        let b = TestSection::new(SIZE)?;
        for (i, byte) in a.title().iter_mut().enumerate() {
            *byte = (i * 7 % 251) as u8;
        }
        section_opened(a.handle, SIZE as u64, true);
        section_opened(b.handle, SIZE as u64, true);
        // The "title VA" here is a's own view; any address works for the table.
        let base = a.view as usize;
        view_mapped(base, SIZE, a.handle, 0);
        let imports = IMPORTS.load(Ordering::Relaxed);

        let (buffer, offset) = resolve(&gpu, (base + 0x1_0000) as u64, 0x1000).context("resolve")?;
        assert_eq!(offset, 0x1_0000);
        for at in (0..SIZE).step_by(0x4_0000) {
            let (again, off) = resolve(&gpu, (base + at) as u64, 0x100).context("resolve again")?;
            assert!(Arc::ptr_eq(&buffer, &again), "one import per section");
            assert_eq!(off, at as u64);
        }
        assert_eq!(IMPORTS.load(Ordering::Relaxed) - imports, 1);
        assert!(resolve(&gpu, (base + SIZE - 0x10) as u64, 0x20).is_none(), "range past the view");

        // GPU reads what the title wrote, and the title reads what the GPU wrote.
        let out = Buffer::new(&gpu, 0x1000, crate::memory::Placement::Mapped)?;
        let d = &gpu.device;
        unsafe {
            let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)?;
            let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))?[0];
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            d.cmd_copy_buffer(cmd, buffer.handle, out.handle, &[vk::BufferCopy { src_offset: offset, dst_offset: 0, size: 0x1000 }]);
            d.cmd_fill_buffer(cmd, buffer.handle, 0x20_0000, 0x1000, 0xC0DE_F00D);
            let barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(S::ALL_TRANSFER).src_access_mask(A::TRANSFER_WRITE)
                .dst_stage_mask(S::HOST).dst_access_mask(A::HOST_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier));
            d.end_command_buffer(cmd)?;
            let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&commands)], fence)?;
            d.wait_for_fences(&[fence], true, u64::MAX)?;
            let got = std::slice::from_raw_parts(out.mapping().context("mapped")?.as_ptr().cast::<u8>(), 0x1000);
            assert_eq!(got, &a.title()[0x1_0000..0x1_1000], "GPU sees the title's bytes");
            let words = std::slice::from_raw_parts(a.view.add(0x20_0000).cast::<u32>(), 0x400);
            assert!(words.iter().all(|&w| w == 0xC0DE_F00D), "title sees the GPU's bytes");
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
        }

        // Remap: the same title addresses now show section b at 1 MiB.
        view_unmapping(base, SIZE);
        assert!(resolve(&gpu, base as u64, 4).is_none(), "unmapped");
        view_mapped(base, 0x10_0000, b.handle, 0x10_0000);
        let (moved, off) = resolve(&gpu, (base + 0x10) as u64, 4).context("after remap")?;
        assert!(!Arc::ptr_eq(&moved, &buffer));
        assert_eq!(off, 0x10_0010);
        assert_eq!(IMPORTS.load(Ordering::Relaxed) - imports, 2);
        view_unmapping(base, 0x10_0000);
        drop(moved);
        drop(buffer);
        drop(b);
        drop(a);
        FORCE.with(|f| f.set(false));
        Ok(())
    }

    /// One sparse buffer spans two section imports (bound at the sections'
    /// own offsets): a GPU copy from the second section's part lands in the
    /// first section's title view. This is how a title range that crosses
    /// views gets one GPU address without a copy.
    #[test]
    fn gpu_core_memory_sparse_spans_two_sections() -> Result<()> {
        use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};
        let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        FORCE.with(|f| f.set(true));
        let gpu = Gpu::open()?;
        anyhow::ensure!(gpu.sparse_binding, "device has no sparse binding on the main queue");
        const SIZE: usize = 2 << 20;
        let a = TestSection::new(SIZE)?;
        let b = TestSection::new(SIZE)?;
        for (i, byte) in b.title().iter_mut().enumerate() {
            *byte = (i * 13 % 251) as u8;
        }
        section_opened(a.handle, SIZE as u64, true);
        section_opened(b.handle, SIZE as u64, true);
        view_mapped(a.view as usize, SIZE, a.handle, 0);
        view_mapped(b.view as usize, SIZE, b.handle, 0);
        let (ia, _) = resolve(&gpu, a.view as u64, 4).context("a")?;
        let (ib, _) = resolve(&gpu, b.view as u64, 4).context("b")?;
        let d = &gpu.device;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let host = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        let query = vk::PhysicalDeviceExternalBufferInfo::default()
            .flags(vk::BufferCreateFlags::SPARSE_BINDING)
            .usage(usage)
            .handle_type(host);
        let mut props = vk::ExternalBufferProperties::default();
        // SAFETY: plain capability query.
        unsafe { gpu.instance.get_physical_device_external_buffer_properties(gpu.physical, &query, &mut props) };
        eprintln!(
            "core memory sparse | host import importable with sparse: {}",
            props.external_memory_properties.external_memory_features.contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
        );
        let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(host);
        let info = vk::BufferCreateInfo::default()
            .flags(vk::BufferCreateFlags::SPARSE_BINDING)
            .size((2 * SIZE) as u64)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut external);
        // SAFETY: test-owned objects, waited on before destruction.
        unsafe {
            let sparse = d.create_buffer(&info, None)?;
            let req = d.get_buffer_memory_requirements(sparse);
            eprintln!("core memory sparse | req size={} align={} types={:#x}", req.size, req.alignment, req.memory_type_bits);
            anyhow::ensure!((SIZE as u64).is_multiple_of(req.alignment), "section size not a sparse page multiple");
            let binds = [
                vk::SparseMemoryBind { resource_offset: 0, size: SIZE as u64, memory: ia.device_memory(), memory_offset: 0, flags: vk::SparseMemoryBindFlags::empty() },
                vk::SparseMemoryBind { resource_offset: SIZE as u64, size: SIZE as u64, memory: ib.device_memory(), memory_offset: 0, flags: vk::SparseMemoryBindFlags::empty() },
            ];
            let buffer_binds = [vk::SparseBufferMemoryBindInfo::default().buffer(sparse).binds(&binds)];
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            d.queue_bind_sparse(gpu.queue, &[vk::BindSparseInfo::default().buffer_binds(&buffer_binds)], fence)?;
            d.wait_for_fences(&[fence], true, u64::MAX)?;
            d.reset_fences(&[fence])?;
            let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)?;
            let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))?[0];
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            d.cmd_copy_buffer(cmd, sparse, sparse, &[vk::BufferCopy { src_offset: (SIZE + 0x1000) as u64, dst_offset: 0x2000, size: 0x1000 }]);
            d.cmd_fill_buffer(cmd, sparse, (SIZE + 0x8000) as u64, 0x1000, 0x5EED_CAFE);
            let barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(S::ALL_TRANSFER).src_access_mask(A::TRANSFER_WRITE)
                .dst_stage_mask(S::HOST).dst_access_mask(A::HOST_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier));
            d.end_command_buffer(cmd)?;
            let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&commands)], fence)?;
            d.wait_for_fences(&[fence], true, u64::MAX)?;
            assert_eq!(&a.title()[0x2000..0x3000], &b.title()[0x1000..0x2000], "second section's bytes reached the first section's view");
            let words = std::slice::from_raw_parts(b.view.add(0x8000).cast::<u32>(), 0x400);
            assert!(words.iter().all(|&w| w == 0x5EED_CAFE), "fill through the sparse buffer reached the second view");
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
            d.destroy_buffer(sparse, None);
        }
        view_unmapping(a.view as usize, SIZE);
        view_unmapping(b.view as usize, SIZE);
        drop((ia, ib));
        drop((a, b));
        FORCE.with(|f| f.set(false));
        Ok(())
    }
    /// `BIND_JOINED` binds pages again to the memory they show already while the card reads them: every copy made meanwhile
    /// has to hold the right bytes. Copies only, no shader.
    #[test]
    #[ignore = "needs the card"]
    fn gpu_core_memory_same_bind_under_running_copies() -> Result<()> {
        use ash::vk;
        const PAGE: u64 = SPARSE_PAGE as u64;
        const PAGES: u64 = 512;
        const COPIES: u64 = 6;
        let gpu = Gpu::open()?;
        let d = &gpu.device;
        let sparse = Buffer::sparse(&gpu, PAGES * PAGE, true)?;
        // SAFETY: test-owned objects, waited on before they are read or go.
        unsafe {
            let all = gpu.instance.get_physical_device_memory_properties(gpu.physical);
            let memory = |types: u32, want: vk::MemoryPropertyFlags, size: u64| -> Result<vk::DeviceMemory> {
                let kind = (0..all.memory_type_count).find(|&i| types >> i & 1 != 0 && all.memory_types[i as usize].property_flags.contains(want)).context("no type")?;
                let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
                Ok(d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(kind).push_next(&mut flags), None)?)
            };
            let host = |size: u64| -> Result<(vk::Buffer, vk::DeviceMemory, *mut u32)> {
                let info = vk::BufferCreateInfo::default().size(size).usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST);
                let buffer = d.create_buffer(&info, None)?;
                let types = d.get_buffer_memory_requirements(buffer).memory_type_bits;
                let own = memory(types, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_CACHED, size)?;
                d.bind_buffer_memory(buffer, own, 0)?;
                Ok((buffer, own, d.map_memory(own, 0, size, vk::MemoryMapFlags::empty())?.cast()))
            };
            let card = memory(d.get_buffer_memory_requirements(sparse.handle).memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL, PAGES * PAGE)?;
            let (source, source_memory, bytes) = host(PAGES * PAGE)?;
            let words = (PAGES * PAGE / 4) as usize;
            let word = |i: usize| (i as u32).wrapping_mul(2_654_435_761) ^ 0x5EED;
            std::slice::from_raw_parts_mut(bytes, words).iter_mut().enumerate().for_each(|(i, w)| *w = word(i));
            let (out, out_memory, read) = host(COPIES * PAGES * PAGE)?;
            // Pieces of `step` pages, each bound as one.
            let bind = |step: u64| -> Result<()> {
                let binds: Vec<_> = (0..PAGES).step_by(step as usize).map(|at| vk::SparseMemoryBind::default().resource_offset(at * PAGE)
                    .size(step * PAGE).memory(card).memory_offset(at * PAGE)).collect();
                let infos = [vk::SparseBufferMemoryBindInfo::default().buffer(sparse.handle).binds(&binds)];
                Ok(d.queue_bind_sparse(gpu.queue, &[vk::BindSparseInfo::default().buffer_binds(&infos)], vk::Fence::null())?)
            };
            let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)?;
            let commands = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(COPIES as u32 + 1))?;
            for (n, &command) in commands.iter().enumerate() {
                d.begin_command_buffer(command, &vk::CommandBufferBeginInfo::default())?;
                if n == 0 {
                    d.cmd_copy_buffer(command, source, sparse.handle, &[vk::BufferCopy::default().size(PAGES * PAGE)]);
                } else {
                    d.cmd_copy_buffer(command, sparse.handle, out, &[vk::BufferCopy::default().dst_offset((n as u64 - 1) * PAGES * PAGE).size(PAGES * PAGE)]);
                }
                d.end_command_buffer(command)?;
            }
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let submit = |n: usize, fence: vk::Fence| -> Result<()> {
                let one = [vk::CommandBufferSubmitInfo::default().command_buffer(commands[n])];
                Ok(d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&one)], fence)?)
            };
            bind(1)?;
            d.queue_wait_idle(gpu.queue)?;
            submit(0, vk::Fence::null())?;
            d.queue_wait_idle(gpu.queue)?;
            let (begin, mut rounds, mut wrong) = (std::time::Instant::now(), 0, 0);
            while begin.elapsed().as_secs() < 40 && rounds < 400 && wrong == 0 {
                std::slice::from_raw_parts_mut(read, words * COPIES as usize).fill(0);
                for n in 1..=COPIES as usize {
                    submit(n, if n == COPIES as usize { fence } else { vk::Fence::null() })?;
                    // From one page a piece to all in one, back and forth.
                    if n < COPIES as usize {
                        bind([1, 512, 8, 64, 512][(rounds + n) % 5])?;
                    }
                }
                d.wait_for_fences(&[fence], true, 10_000_000_000)?;
                d.reset_fences(&[fence])?;
                let seen = std::slice::from_raw_parts(read, words * COPIES as usize);
                wrong += seen.iter().enumerate().filter(|(i, w)| **w != word(i % words)).count();
                rounds += 1;
            }
            eprintln!("same bind | rounds={rounds} wrong_words={wrong} s={:.1}", begin.elapsed().as_secs_f64());
            d.device_wait_idle()?;
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
            for (buffer, own) in [(source, source_memory), (out, out_memory)] {
                d.destroy_buffer(buffer, None);
                d.free_memory(own, None);
            }
            drop(sparse);
            d.free_memory(card, None);
            assert!(wrong == 0 && rounds > 20, "wrong {wrong} after {rounds} rounds");
        }
        Ok(())
    }

    /// Joined binds leave every page where the binds one by one put it, in fewer pieces, and touch no page of another run.
    #[test]
    fn joined_binds_show_every_page_the_same() {
        const P: usize = SPARSE_PAGE;
        const PAGES: usize = 400;
        let mut seed = 7u64;
        let mut roll = |n: usize| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) as usize % n
        };
        let mut pages = vec![(0usize, 0u64); PAGES];
        let (mut current, mut plain) = (BTreeMap::new(), BTreeMap::new());
        let (mut pieces, mut other) = (HashMap::new(), HashMap::new());
        let (mut joins, mut sum, mut sum_plain) = (0, 0, 0);
        for _ in 0..4_000 {
            let mut map = BTreeMap::new();
            for _ in 0..1 + roll(5) {
                let start = roll(PAGES);
                let end = (start + 1 + roll(6)).min(PAGES);
                // Mostly the same place in the section as before, as when a page goes and comes back.
                let section = roll(4);
                let offset = if section == 0 { 0 } else { ((start + 50 * usize::from(roll(5) == 0)) * P) as u64 };
                remove_overlap_map(&mut map, start * P, end * P);
                map.insert(start * P, View { end: end * P, section, offset });
            }
            let runs = coalesce(&map);
            let mut shown = Vec::new();
            for (n, &(start, view)) in runs.iter().enumerate() {
                for at in (start..view.end).step_by(P) {
                    pages[at / P] = (view.section, if view.section == 0 { 0 } else { view.offset + (at - start) as u64 });
                }
                let from = n.checked_sub(1).map_or(0, |n| runs[n].1.end);
                let to = runs.get(n + 1).map_or(usize::MAX, |next| next.0);
                let whole = if view.section == 0 { (start, view) } else { joined(&current, start, view, from, to) };
                assert!(whole.0 >= from && whole.1.end <= to, "reaches into another run");
                joins += usize::from(whole != (start, view));
                shown.push(whole);
            }
            let mut gone = Vec::new();
            for (start, view) in shown {
                show(&mut current, &mut pieces, start, view, &mut gone);
            }
            for &(start, view) in &runs {
                show(&mut plain, &mut other, start, view, &mut gone);
            }
            for (&start, view) in &current {
                for at in (start..view.end).step_by(P) {
                    let is = (view.section, if view.section == 0 { 0 } else { view.offset + (at - start) as u64 });
                    assert_eq!(is, pages[at / P], "page {}", at / P);
                }
            }
            let mut count: HashMap<usize, u32> = HashMap::new();
            current.values().for_each(|v: &View| *count.entry(v.section).or_default() += 1);
            assert_eq!(count, pieces, "pieces of each section");
            sum += current.len();
            sum_plain += plain.len();
        }
        assert!(joins > 1_000 && sum < sum_plain, "joins {joins}, pieces {sum} against {sum_plain}");
    }

    /// What a bind of 27 pages costs by the number of pages the same sparse buffers show already: Windows walks one sorted
    /// list per address range (`AddVaRangeToVadRangeList`). `region`: pages in one sparse buffer. No shader, no copy.
    #[test]
    #[ignore = "measures the driver"]
    fn gpu_core_memory_bind_cost_by_region_size() -> Result<()> {
        use ash::vk;
        const PAGE: u64 = SPARSE_PAGE as u64;
        let gpu = Gpu::open()?;
        let d = &gpu.device;
        let begin = std::time::Instant::now();
        for (pages, region) in [(1_024u64, 1_024u64), (8_192, 8_192), (8_192, 1_024), (32_768, 32_768), (32_768, 4_096), (32_768, 1_024), (65_536, 65_536), (65_536, 4_096)] {
            let made: Vec<Buffer> = (0..pages / region).map(|_| Buffer::sparse(&gpu, region * PAGE, true)).collect::<Result<_>>()?;
            // SAFETY: test-owned objects, waited on before they go.
            unsafe {
                let types = d.get_buffer_memory_requirements(made[0].handle).memory_type_bits;
                let all = gpu.instance.get_physical_device_memory_properties(gpu.physical);
                let kind = (0..all.memory_type_count).find(|&i| types >> i & 1 != 0
                    && all.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)).context("no type")?;
                let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
                let memory = d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(1024 * PAGE).memory_type_index(kind).push_next(&mut flags), None)?;
                let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
                let bind = |list: &[(u64, u64)]| -> Result<(f64, f64)> {
                    let mut by: BTreeMap<u64, Vec<vk::SparseMemoryBind>> = BTreeMap::new();
                    for &(page, at) in list {
                        by.entry(page / region).or_default().push(vk::SparseMemoryBind::default().resource_offset(page % region * PAGE)
                            .size(PAGE).memory(memory).memory_offset(at % 1024 * PAGE));
                    }
                    let infos: Vec<_> = by.iter().map(|(at, binds)| vk::SparseBufferMemoryBindInfo::default().buffer(made[*at as usize].handle).binds(binds)).collect();
                    let clock = std::time::Instant::now();
                    d.queue_bind_sparse(gpu.queue, &[vk::BindSparseInfo::default().buffer_binds(&infos)], fence)?;
                    let call = clock.elapsed().as_secs_f64() * 1e3;
                    d.wait_for_fences(&[fence], true, 20_000_000_000)?;
                    d.reset_fences(&[fence])?;
                    Ok((call, clock.elapsed().as_secs_f64() * 1e3))
                };
                let clock = std::time::Instant::now();
                for first in (0..pages).step_by(1024) {
                    bind(&(first..first + 1024).map(|page| (page, page * 7)).collect::<Vec<_>>())?;
                }
                let fill = clock.elapsed().as_secs_f64() * 1e3;
                let mut seed = 1u64;
                let mut line = format!("bind cost | pages={pages} region={region} fill_ms={fill:.0}");
                for (name, from, to) in [("low", 0, pages / 8), ("high", pages / 8 * 7, pages), ("any", 0, pages)] {
                    let (mut call, mut done) = (0.0, 0.0);
                    for _ in 0..20 {
                        let list: Vec<_> = (0..27).map(|_| {
                            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                            (from + (seed >> 33) % (to - from), seed >> 40)
                        }).collect::<BTreeMap<_, _>>().into_iter().collect();
                        let (c, all) = bind(&list)?;
                        (call, done) = (call + c / 20.0, done + all / 20.0);
                    }
                    line += &format!(" | {name}: call={call:.2} done={done:.2}");
                }
                eprintln!("{line}");
                d.device_wait_idle()?;
                drop(made);
                d.free_memory(memory, None);
                d.destroy_fence(fence, None);
            }
            if begin.elapsed().as_secs() > 60 {
                eprintln!("bind cost | stopped after 60 s");
                break;
            }
        }
        Ok(())
    }

    #[test]
    fn joined_empty_capped_merges_within_zero_block_limit() {
        const P: usize = SPARSE_PAGE;
        let mut current = BTreeMap::new();
        current.insert(0, View { end: 4 * P, section: 0, offset: 0 });
        current.insert(5 * P, View { end: 8 * P, section: 0, offset: 0 });
        // Within 16 MiB cap: absorbs both left and right empty runs.
        let (s, v) = beside::joined_empty_capped(&current, 4 * P, View { end: 5 * P, section: 0, offset: 0 }, 0, usize::MAX, ZEROS as usize);
        assert_eq!((s, v.end), (0, 8 * P));
        // Tight cap (5 pages): absorbs left (4+1=5), leaves right (would be 8 > 5).
        let (s2, v2) = beside::joined_empty_capped(&current, 4 * P, View { end: 5 * P, section: 0, offset: 0 }, 0, usize::MAX, 5 * P);
        assert_eq!((s2, v2.end), (0, 5 * P));
        // Full 16 MiB left chunk is not absorbed (would exceed ZEROS).
        let mut big = BTreeMap::new();
        big.insert(0, View { end: ZEROS as usize, section: 0, offset: 0 });
        big.insert(ZEROS as usize + P, View { end: ZEROS as usize + 3 * P, section: 0, offset: 0 });
        let (s3, v3) = beside::joined_empty_capped(
            &big,
            ZEROS as usize,
            View { end: ZEROS as usize + P, section: 0, offset: 0 },
            0,
            usize::MAX,
            ZEROS as usize,
        );
        assert_eq!((s3, v3.end), (ZEROS as usize, ZEROS as usize + 3 * P));
    }

    #[test]
    fn classify_adjacent_counts_each_fragmentation_cause() {
        const P: usize = SPARSE_PAGE;
        let mut m = BTreeMap::new();
        // 0..1: zero, 1..2: zero -> zero_adj = 1
        m.insert(0, View { end: P, section: 0, offset: 0 });
        m.insert(P, View { end: 2 * P, section: 0, offset: 0 });
        // 2..3: sec 1 @ 0 -> hole = 1
        m.insert(2 * P, View { end: 3 * P, section: 1, offset: 0 });
        // 3..4: sec 1 @ P -> contig = 1
        m.insert(3 * P, View { end: 4 * P, section: 1, offset: P as u64 });
        // 4..5: sec 1 @ 10*P -> noncontig = 1
        m.insert(4 * P, View { end: 5 * P, section: 1, offset: (10 * P) as u64 });
        // 5..6: sec 2 @ 0 -> diff_sec = 1
        m.insert(5 * P, View { end: 6 * P, section: 2, offset: 0 });
        // 6..7: hot (bit 63) -> hot = 1
        m.insert(6 * P, View { end: 7 * P, section: (1usize << 63) | 1, offset: 0 });
        // 7..8: sec 2 @ P -> hot = 2
        m.insert(7 * P, View { end: 8 * P, section: 2, offset: P as u64 });
        let c = classify_adjacent(&m);
        assert_eq!(c, [1, 1, 1, 1, 2, 1, 8]);
    }

    /// Card test (for an RX 580) measuring VAD piece-count collapse
    /// inside ONE 36,864-page (2,304 MiB) sparse buffer (matching run 1801's
    /// `pieces_in_one=36,985`):
    /// 1) Fragmented 36k pieces (individual 64 KiB `zeros+0` empty binds +
    ///    individual contiguous binds + scattered non-contiguous floor): bind
    ///    timing + GPU readback check of all 36,864 pages.
    /// 2) Collapsed in the SAME single sparse buffer (16 MiB `zeros` joins +
    ///    contiguous same-memory run joins, same logical contents): bind timing
    ///    + GPU readback check of all 36,864 pages (`wrong_pages == 0`).
    /// 3) Concurrent `beside` queue same-target join while main queue reads the
    ///    contiguous neighbour (64 rounds, `concurrent_wrong == 0`).
    /// 4) `main` vs `beside` 27-page bind latency while main queue runs active
    ///    GPU fill work (quantifying moving `after = None` binds off `main`).
    #[test]
    #[ignore = "GPU card test: sparse VAD collapse, content proof, beside join safety & latency"]
    fn gpu_core_memory_sparse_vad_collapse_and_content() -> Result<()> {
        use ash::vk;
        const PAGE: u64 = SPARSE_PAGE as u64;
        const PAGES: usize = 36_864; // 2,304 MiB sparse buffer (~1801 pieces_in_one)
        const BACK_PAGES: usize = 1_024; // 64 MiB per backing memory (VICTORY_SECTION_MB=64)
        const ZERO_PAGES_N: usize = (ZEROS / PAGE) as usize; // 256 pages = 16 MiB
        const CHUNK: usize = 256; // 16 MiB readback chunk

        let gpu = Gpu::open()?;
        anyhow::ensure!(gpu.sparse_binding && gpu.sparse_residency, "device needs sparse residency");
        let d = &gpu.device;
        let sparse = Buffer::sparse(&gpu, PAGES as u64 * PAGE, true)?;

        // SAFETY: test-owned Vulkan resources, synchronized and freed before return.
        unsafe {
            let req = d.get_buffer_memory_requirements(sparse.handle);
            let props = gpu.instance.get_physical_device_memory_properties(gpu.physical);
            let host_flags = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let host_kind = (0..props.memory_type_count)
                .find(|&i| (req.memory_type_bits >> i & 1 != 0) && props.memory_types[i as usize].property_flags.contains(host_flags))
                .context("no host-coherent sparse memory type")?;

            let alloc_host = |bytes: u64| -> Result<(vk::DeviceMemory, *mut u32)> {
                let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
                let mem = d.allocate_memory(
                    &vk::MemoryAllocateInfo::default().allocation_size(bytes).memory_type_index(host_kind).push_next(&mut flags),
                    None,
                )?;
                let ptr = d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())?.cast::<u32>();
                Ok((mem, ptr))
            };

            let (zero_mem, zero_ptr) = alloc_host(ZEROS)?;
            std::ptr::write_bytes(zero_ptr.cast::<u8>(), 0, ZEROS as usize);
            let (mem_a, ptr_a) = alloc_host(BACK_PAGES as u64 * PAGE)?;
            let (mem_b, ptr_b) = alloc_host(BACK_PAGES as u64 * PAGE)?;
            let tag_of = |bank: u32, idx: usize| -> u32 { 0xA500_0000 | (bank << 16) | (idx as u32) };
            let stride_u32 = (PAGE as usize) / 4;
            for (bank, ptr) in [(1u32, ptr_a), (2u32, ptr_b)] {
                for p in 0..BACK_PAGES {
                    let t = tag_of(bank, p);
                    *ptr.add(p * stride_u32) = t;
                    *ptr.add(p * stride_u32 + stride_u32 / 2) = t ^ 0x55AA_33CC;
                    *ptr.add(p * stride_u32 + stride_u32 - 1) = t.rotate_left(7);
                }
            }

            let readback = Buffer::with_usage(
                &gpu,
                CHUNK as u64 * PAGE,
                crate::memory::Placement::Mapped,
                vk::BufferUsageFlags::TRANSFER_DST,
            )?;
            let scratch_vram = Buffer::with_usage(
                &gpu,
                16 << 20,
                crate::memory::Placement::Local,
                vk::BufferUsageFlags::TRANSFER_DST,
            )?;
            let pool = d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(gpu.family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            let cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0];
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;

            // Deterministic 36,864-page logical layout:
            //   50% (18,432) in 64-page zero runs (bank 0)
            //   35% (12,928) in 32-page contiguous runs (bank 1 / 2)
            //   15% ( 5,504) scattered non-contiguous pages (bank 1 / 2, stride 17)
            let mut layout: Vec<(u8, usize)> = Vec::with_capacity(PAGES);
            let mut cur = 0usize;
            while cur < PAGES {
                let rem = PAGES - cur;
                let phase = (cur / 128) % 20;
                if phase < 10 {
                    // Empty zero run (up to 64 pages)
                    let n = 64.min(rem);
                    for _ in 0..n {
                        layout.push((0, 0));
                    }
                    cur += n;
                } else if phase < 17 {
                    // Contiguous run in bank 1 or 2 (up to 32 pages)
                    let n = 32.min(rem);
                    let bank = if (cur / 32) % 2 == 0 { 1u8 } else { 2u8 };
                    let base_p = ((cur / 32) * 32) % (BACK_PAGES - 32);
                    for k in 0..n {
                        layout.push((bank, base_p + k));
                    }
                    cur += n;
                } else {
                    // Scattered non-contiguous single pages (structural floor)
                    let n = 32.min(rem);
                    for k in 0..n {
                        let idx = cur + k;
                        let bank = if idx % 2 == 0 { 1u8 } else { 2u8 };
                        let p = (idx.wrapping_mul(17) + 3) % BACK_PAGES;
                        layout.push((bank, p));
                    }
                    cur += n;
                }
            }
            assert_eq!(layout.len(), PAGES);

            let mem_of = |bank: u8| match bank {
                0 => zero_mem,
                1 => mem_a,
                _ => mem_b,
            };

            let submit_binds = |queue: vk::Queue, binds: &[vk::SparseMemoryBind]| -> Result<(f64, f64)> {
                let infos = [vk::SparseBufferMemoryBindInfo::default().buffer(sparse.handle).binds(binds)];
                let t0 = std::time::Instant::now();
                d.queue_bind_sparse(queue, &[vk::BindSparseInfo::default().buffer_binds(&infos)], fence)?;
                let call = t0.elapsed().as_secs_f64() * 1e3;
                d.wait_for_fences(&[fence], true, 20_000_000_000)?;
                d.reset_fences(&[fence])?;
                Ok((call, t0.elapsed().as_secs_f64() * 1e3))
            };

            let verify_all_pages = |expected: &[(u8, usize)]| -> Result<usize> {
                use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
                let mut wrong = 0usize;
                let rb_ptr = readback.mapping().context("readback mapped")?.as_ptr().cast::<u32>();
                for base in (0..PAGES).step_by(CHUNK) {
                    let count = CHUNK.min(PAGES - base);
                    d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
                    d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
                    let region = [vk::BufferCopy::default()
                        .src_offset(base as u64 * PAGE)
                        .dst_offset(0)
                        .size(count as u64 * PAGE)];
                    d.cmd_copy_buffer(cmd, sparse.handle, readback.handle, &region);
                    let to_host = [vk::MemoryBarrier2::default()
                        .src_stage_mask(S::ALL_TRANSFER)
                        .src_access_mask(A::TRANSFER_WRITE)
                        .dst_stage_mask(S::HOST)
                        .dst_access_mask(A::HOST_READ)];
                    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&to_host));
                    d.end_command_buffer(cmd)?;
                    let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                    d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&cmds)], fence)?;
                    d.wait_for_fences(&[fence], true, 20_000_000_000)?;
                    d.reset_fences(&[fence])?;
                    for k in 0..count {
                        let (bank, idx) = expected[base + k];
                        let w0 = *rb_ptr.add(k * stride_u32);
                        let wm = *rb_ptr.add(k * stride_u32 + stride_u32 / 2);
                        let wl = *rb_ptr.add(k * stride_u32 + stride_u32 - 1);
                        let ok = if bank == 0 {
                            w0 == 0 && wm == 0 && wl == 0
                        } else {
                            let t = tag_of(u32::from(bank), idx);
                            w0 == t && wm == (t ^ 0x55AA_33CC) && wl == t.rotate_left(7)
                        };
                        if !ok {
                            wrong += 1;
                        }
                    }
                }
                Ok(wrong)
            };

            let bench_27 = |label: &str, queue: vk::Queue, cur_layout: &mut [(u8, usize)]| -> Result<()> {
                let mut seed = 1u64;
                let mut line = format!("vad test | {label}");
                for (name, from, to) in [("low", 0usize, PAGES / 8), ("high", PAGES / 8 * 7, PAGES), ("any", 0, PAGES)] {
                    let (mut call_s, mut done_s) = (0.0, 0.0);
                    for _ in 0..20 {
                        let mut picks = BTreeMap::new();
                        for _ in 0..27 {
                            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                            let page = from + ((seed >> 33) as usize) % (to - from);
                            let bank = if (seed >> 62) & 1 == 0 { 1u8 } else { 2u8 };
                            let idx = ((seed >> 40) as usize) % BACK_PAGES;
                            picks.insert(page, (bank, idx));
                        }
                        let binds: Vec<vk::SparseMemoryBind> = picks
                            .iter()
                            .map(|(&page, &(bank, idx))| {
                                cur_layout[page] = (bank, idx);
                                vk::SparseMemoryBind::default()
                                    .resource_offset(page as u64 * PAGE)
                                    .size(PAGE)
                                    .memory(mem_of(bank))
                                    .memory_offset(idx as u64 * PAGE)
                            })
                            .collect();
                        let (c, done) = submit_binds(queue, &binds)?;
                        call_s += c / 20.0;
                        done_s += done / 20.0;
                    }
                    line += &format!(" | {name}: call={call_s:.2} done={done_s:.2}");
                }
                eprintln!("{line}");
                Ok(())
            };

            // Phase 1: Fragmented 36,864 individual 64 KiB binds (exact model of unjoined zeros + unjoined beside_new)
            let mut layout_frag = layout.clone();
            let t_fill1 = std::time::Instant::now();
            for chunk in (0..PAGES).step_by(1024) {
                let end = (chunk + 1024).min(PAGES);
                let binds: Vec<vk::SparseMemoryBind> = (chunk..end)
                    .map(|p| {
                        let (bank, idx) = layout_frag[p];
                        vk::SparseMemoryBind::default()
                            .resource_offset(p as u64 * PAGE)
                            .size(PAGE)
                            .memory(mem_of(bank))
                            .memory_offset(if bank == 0 { 0 } else { idx as u64 * PAGE })
                    })
                    .collect();
                submit_binds(gpu.queue, &binds)?;
            }
            let fill1_ms = t_fill1.elapsed().as_secs_f64() * 1e3;
            let wrong1 = verify_all_pages(&layout_frag)?;
            eprintln!("vad test | phase1 fragmented pieces={PAGES} fill_ms={fill1_ms:.0} wrong_pages={wrong1}");
            assert_eq!(wrong1, 0, "phase 1 fragmented readback mismatch");
            bench_27("phase1 fragmented (36864)", gpu.queue, &mut layout_frag)?;

            // Phase 2: Collapse adjacent zero runs (up to 16 MiB ZEROS) and contiguous same-memory runs in the SAME sparse buffer
            let mut layout_join = layout.clone();
            let mut joined_binds: Vec<vk::SparseMemoryBind> = Vec::new();
            let mut i = 0usize;
            while i < PAGES {
                let (bank, idx) = layout_join[i];
                let mut len = 1usize;
                if bank == 0 {
                    while i + len < PAGES && len < ZERO_PAGES_N && layout_join[i + len].0 == 0 {
                        len += 1;
                    }
                } else {
                    while i + len < PAGES
                        && len < BACK_PAGES
                        && layout_join[i + len].0 == bank
                        && layout_join[i + len].1 == idx + len
                    {
                        len += 1;
                    }
                }
                joined_binds.push(
                    vk::SparseMemoryBind::default()
                        .resource_offset(i as u64 * PAGE)
                        .size(len as u64 * PAGE)
                        .memory(mem_of(bank))
                        .memory_offset(if bank == 0 { 0 } else { idx as u64 * PAGE }),
                );
                i += len;
            }
            let collapsed_pieces = joined_binds.len();
            let t_fill2 = std::time::Instant::now();
            for chunk in joined_binds.chunks(1024) {
                submit_binds(gpu.queue, chunk)?;
            }
            let fill2_ms = t_fill2.elapsed().as_secs_f64() * 1e3;
            let wrong2 = verify_all_pages(&layout_join)?;
            eprintln!("vad test | phase2 collapsed pieces={collapsed_pieces} fill_ms={fill2_ms:.0} wrong_pages={wrong2}");
            assert_eq!(wrong2, 0, "phase 2 collapsed readback mismatch");
            bench_27(&format!("phase2 collapsed ({collapsed_pieces})"), gpu.queue, &mut layout_join)?;

            // Phase 3 & 4: Beside queue concurrent same-target join safety + loaded main vs beside latency
            if let Some((beside_q, beside_fam)) = gpu.lanes {
                let families = gpu.instance.get_physical_device_queue_family_properties(gpu.physical);
                if families.get(beside_fam as usize).is_some_and(|f| f.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING)) {
                    let beside_fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
                    // Bind a 32-page contiguous run at page 0..32 (bank 1, idx 0..32)
                    let init_run = [vk::SparseMemoryBind::default()
                        .resource_offset(0)
                        .size(32 * PAGE)
                        .memory(mem_a)
                        .memory_offset(0)];
                    submit_binds(gpu.queue, &init_run)?;
                    let rb_ptr = readback.mapping().context("readback mapped")?.as_ptr().cast::<u32>();
                    let mut concurrent_wrong = 0usize;
                    for r in 0..64usize {
                        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
                        let extra = 32 + (r % 32);
                        // Start main-queue GPU copy of pages 0..32 BEFORE beside re-binds 0..=extra to the exact same memory+offset
                        d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
                        d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
                        let reg = [vk::BufferCopy::default().src_offset(0).dst_offset(0).size(32 * PAGE)];
                        d.cmd_copy_buffer(cmd, sparse.handle, readback.handle, &reg);
                        let to_host = [vk::MemoryBarrier2::default()
                            .src_stage_mask(S::ALL_TRANSFER)
                            .src_access_mask(A::TRANSFER_WRITE)
                            .dst_stage_mask(S::HOST)
                            .dst_access_mask(A::HOST_READ)];
                        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&to_host));
                        d.end_command_buffer(cmd)?;
                        let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                        d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&cmds)], fence)?;

                        let rebind = [vk::SparseMemoryBind::default()
                            .resource_offset(0)
                            .size((extra as u64 + 1) * PAGE)
                            .memory(mem_a)
                            .memory_offset(0)];
                        let infos = [vk::SparseBufferMemoryBindInfo::default().buffer(sparse.handle).binds(&rebind)];
                        d.queue_bind_sparse(beside_q, &[vk::BindSparseInfo::default().buffer_binds(&infos)], beside_fence)?;

                        d.wait_for_fences(&[fence, beside_fence], true, 20_000_000_000)?;
                        d.reset_fences(&[fence, beside_fence])?;
                        for p in 0..32 {
                            let t = tag_of(1, p);
                            if *rb_ptr.add(p * stride_u32) != t
                                || *rb_ptr.add(p * stride_u32 + stride_u32 / 2) != (t ^ 0x55AA_33CC)
                                || *rb_ptr.add(p * stride_u32 + stride_u32 - 1) != t.rotate_left(7)
                            {
                                concurrent_wrong += 1;
                            }
                        }
                    }
                    eprintln!("vad test | phase3 beside same-target join under main reads: rounds=64 concurrent_wrong={concurrent_wrong}");
                    assert_eq!(concurrent_wrong, 0, "beside same-target join corrupted concurrent main read");

                    // Phase 4: Main vs Beside latency while main queue has active GPU fills
                    let mut main_loaded = 0.0;
                    let mut beside_loaded = 0.0;
                    let sample_binds: Vec<vk::SparseMemoryBind> = (0..27)
                        .map(|k| {
                            let p = 100 + k * 64;
                            vk::SparseMemoryBind::default()
                                .resource_offset(p as u64 * PAGE)
                                .size(PAGE)
                                .memory(mem_b)
                                .memory_offset((k as u64) * PAGE)
                        })
                        .collect();
                    let sample_infos = [vk::SparseBufferMemoryBindInfo::default().buffer(sparse.handle).binds(&sample_binds)];
                    for round in 0..20u32 {
                        // Queue GPU work on main (8 x 16 MiB fills = ~2-4 ms on RX 580)
                        for &(is_beside, q) in &[(false, gpu.queue), (true, beside_q)] {
                            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
                            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
                            for _ in 0..8 {
                                d.cmd_fill_buffer(cmd, scratch_vram.handle, 0, 16 << 20, round);
                            }
                            d.end_command_buffer(cmd)?;
                            let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                            d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&cmds)], fence)?;
                            let t0 = std::time::Instant::now();
                            d.queue_bind_sparse(q, &[vk::BindSparseInfo::default().buffer_binds(&sample_infos)], beside_fence)?;
                            d.wait_for_fences(&[beside_fence], true, 20_000_000_000)?;
                            let ms = t0.elapsed().as_secs_f64() * 1e3;
                            d.wait_for_fences(&[fence], true, 20_000_000_000)?;
                            d.reset_fences(&[fence, beside_fence])?;
                            if is_beside {
                                beside_loaded += ms / 20.0;
                            } else {
                                main_loaded += ms / 20.0;
                            }
                        }
                    }
                    eprintln!("vad test | phase4 loaded 27-page bind: main_ms={main_loaded:.2} beside_ms={beside_loaded:.2}");
                    d.destroy_fence(beside_fence, None);
                }
            }

            d.device_wait_idle()?;
            drop(sparse);
            drop(readback);
            drop(scratch_vram);
            d.destroy_command_pool(pool, None);
            d.destroy_fence(fence, None);
            d.unmap_memory(zero_mem);
            d.unmap_memory(mem_a);
            d.unmap_memory(mem_b);
            d.free_memory(zero_mem, None);
            d.free_memory(mem_a, None);
            d.free_memory(mem_b, None);
        }
        Ok(())
    }

    /// Card test for main -> beside sparse bind offload (`BESIDE_MAIN_OFFLOAD=1` / 3c
    /// `card_owns` and `beside::send_new` contiguous join):
    /// 1) Main queue continuously reads pages `0..256` and even pages `256, 258, .., 510`
    ///    while `beside` queue concurrently binds disjoint odd pages `257, 259, .., 511`
    ///    (plus contiguous multi-page runs), then main waits on `beside`'s timeline
    ///    semaphore and verifies every page's bytes (both concurrently-read and newly-bound).
    /// 2) `3c` (`card_owns`) VRAM -> host rebind on `beside`: pages `384..448` start in
    ///    device-local VRAM, main reads disjoint pages `0..128` while `beside` rebinds
    ///    `384..448` back to host memory; verifies host bytes after waiting on `beside`'s
    ///    timeline and verifies cooling safety (VRAM slot overwritten only after `beside`
    ///    timeline completes, never corrupting any read).
    #[test]
    #[ignore = "GPU card test: main reads while beside binds disjoint pages + 3c card_owns VRAM->host offload"]
    fn gpu_core_memory_beside_offload_and_card_owns() -> Result<()> {
        use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};
        const PAGE: u64 = SPARSE_PAGE as u64;
        const PAGES: usize = 512; // 32 MiB sparse buffer
        const BANK_PAGES: usize = 256; // 16 MiB per host bank
        const HOT_PAGES: usize = 64; // 4 MiB device-local VRAM slot pool
        const HOT_BASE: usize = 384; // pages 384..448 exercise 3c VRAM -> host offload

        let gpu = Gpu::open()?;
        anyhow::ensure!(gpu.sparse_binding && gpu.sparse_residency, "device needs sparse residency");
        let (beside_q, beside_fam) = gpu.lanes.context("device has no second queue (gpu.lanes)")?;
        let d = &gpu.device;
        // SAFETY: test-owned Vulkan resources, synchronized and freed before return.
        unsafe {
            let families = gpu.instance.get_physical_device_queue_family_properties(gpu.physical);
            anyhow::ensure!(
                families.get(beside_fam as usize).is_some_and(|f| f.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING)),
                "second queue family lacks SPARSE_BINDING"
            );

            let sparse = Buffer::sparse(&gpu, PAGES as u64 * PAGE, true)?;
            let req = d.get_buffer_memory_requirements(sparse.handle);
            let props = gpu.instance.get_physical_device_memory_properties(gpu.physical);
            let host_flags = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let host_kind = (0..props.memory_type_count)
                .find(|&i| (req.memory_type_bits >> i & 1 != 0) && props.memory_types[i as usize].property_flags.contains(host_flags))
                .context("no host-coherent sparse memory type")?;
            let local_kind = (0..props.memory_type_count)
                .find(|&i| {
                    (req.memory_type_bits >> i & 1 != 0)
                        && props.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                })
                .context("no device-local sparse memory type")?;

            let alloc_mem = |bytes: u64, kind: u32| -> Result<vk::DeviceMemory> {
                let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
                Ok(d.allocate_memory(
                    &vk::MemoryAllocateInfo::default().allocation_size(bytes).memory_type_index(kind).push_next(&mut flags),
                    None,
                )?)
            };

            let host_a = alloc_mem(BANK_PAGES as u64 * PAGE, host_kind)?;
            let host_b = alloc_mem(BANK_PAGES as u64 * PAGE, host_kind)?;
            let vram_hot = alloc_mem(HOT_PAGES as u64 * PAGE, local_kind)?;
            let ptr_a = d.map_memory(host_a, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())?.cast::<u32>();
            let ptr_b = d.map_memory(host_b, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())?.cast::<u32>();

            let stride = (PAGE as usize) / 4;
            let tag_of = |bank: u32, idx: usize| -> u32 { 0xC300_0000 | (bank << 16) | (idx as u32) };
            for (bank, ptr) in [(1u32, ptr_a), (2u32, ptr_b)] {
                for p in 0..BANK_PAGES {
                    let t = tag_of(bank, p);
                    *ptr.add(p * stride) = t;
                    *ptr.add(p * stride + stride / 2) = t ^ 0x5A5A_A5A5;
                    *ptr.add(p * stride + stride - 1) = t.rotate_left(11);
                }
            }

            let readback = Buffer::with_usage(
                &gpu,
                PAGES as u64 * PAGE,
                crate::memory::Placement::Mapped,
                vk::BufferUsageFlags::TRANSFER_DST,
            )?;
            let rb_ptr = readback.mapping().context("readback mapped")?.as_ptr().cast::<u32>();
            let vram_buf = d.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(HOT_PAGES as u64 * PAGE)
                    .usage(vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC),
                None,
            )?;
            d.bind_buffer_memory(vram_buf, vram_hot, 0)?;

            let mut tl_kind = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
            let work_sem = d.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut tl_kind), None)?;
            let beside_sem = d.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut tl_kind), None)?;
            let mut work_val = 0u64;
            let mut beside_val = 0u64;

            let pool = d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(gpu.family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            let cmds = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(2),
            )?;
            let (cmd_read, cmd_aux) = (cmds[0], cmds[1]);

            let wait_tl = |sem: vk::Semaphore, val: u64| -> Result<()> {
                let (sems, vals) = ([sem], [val]);
                d.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals), 20_000_000_000)?;
                Ok(())
            };

            // Initial bind of all 512 pages: 0..256 -> host_a[0..256], 256..512 -> host_b[0..256]
            let init = [
                vk::SparseMemoryBind::default().resource_offset(0).size(BANK_PAGES as u64 * PAGE).memory(host_a).memory_offset(0),
                vk::SparseMemoryBind::default()
                    .resource_offset(BANK_PAGES as u64 * PAGE)
                    .size(BANK_PAGES as u64 * PAGE)
                    .memory(host_b)
                    .memory_offset(0),
            ];
            let init_infos = [vk::SparseBufferMemoryBindInfo::default().buffer(sparse.handle).binds(&init)];
            beside_val += 1;
            let mut sig_tl = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(std::slice::from_ref(&beside_val));
            d.queue_bind_sparse(
                gpu.queue,
                &[vk::BindSparseInfo::default()
                    .buffer_binds(&init_infos)
                    .signal_semaphores(std::slice::from_ref(&beside_sem))
                    .push_next(&mut sig_tl)],
                vk::Fence::null(),
            )?;
            wait_tl(beside_sem, beside_val)?;

            let check_page = |page: usize, bank: u32, idx: usize| -> bool {
                let t = tag_of(bank, idx);
                *rb_ptr.add(page * stride) == t
                    && *rb_ptr.add(page * stride + stride / 2) == (t ^ 0x5A5A_A5A5)
                    && *rb_ptr.add(page * stride + stride - 1) == t.rotate_left(11)
            };

            // Phase 1: Main reads pages 0..256 + even pages 256..512 while beside concurrently
            // binds disjoint odd pages 257..512 across host_a / host_b.
            let mut concurrent_main_wrong = 0usize;
            let mut newly_bound_beside_wrong = 0usize;
            let mut expected_odd: Vec<(u32, usize)> = (0..128).map(|k| (2u32, 2 * k + 1)).collect();
            for round in 0..128usize {
                // Record main-queue read of pages 0..256 + even pages 256, 258, ..., 510
                d.reset_command_buffer(cmd_read, vk::CommandBufferResetFlags::empty())?;
                d.begin_command_buffer(cmd_read, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
                let mut copies = Vec::with_capacity(129);
                copies.push(vk::BufferCopy::default().src_offset(0).dst_offset(0).size(BANK_PAGES as u64 * PAGE));
                for k in 0..128usize {
                    let p = BANK_PAGES + 2 * k;
                    copies.push(vk::BufferCopy::default().src_offset(p as u64 * PAGE).dst_offset(p as u64 * PAGE).size(PAGE));
                }
                d.cmd_copy_buffer(cmd_read, sparse.handle, readback.handle, &copies);
                let to_host = [vk::MemoryBarrier2::default()
                    .src_stage_mask(S::ALL_TRANSFER)
                    .src_access_mask(A::TRANSFER_WRITE)
                    .dst_stage_mask(S::HOST)
                    .dst_access_mask(A::HOST_READ)];
                d.cmd_pipeline_barrier2(cmd_read, &vk::DependencyInfo::default().memory_barriers(&to_host));
                d.end_command_buffer(cmd_read)?;

                work_val += 1;
                let w_sig = [vk::SemaphoreSubmitInfo::default().semaphore(work_sem).value(work_val).stage_mask(S::ALL_COMMANDS)];
                let c_info = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd_read)];
                d.queue_submit2(
                    gpu.queue,
                    &[vk::SubmitInfo2::default().command_buffer_infos(&c_info).signal_semaphore_infos(&w_sig)],
                    vk::Fence::null(),
                )?;

                // Concurrently on beside_q (NO wait on work_sem!): rebind disjoint odd pages 257, 259, ..., 511
                let mut binds = Vec::with_capacity(128);
                for k in 0..128usize {
                    let page = BANK_PAGES + 2 * k + 1;
                    let bank = if (round + k) % 2 == 0 { 1u32 } else { 2u32 };
                    let idx = (round * 13 + k * 7 + 5) % BANK_PAGES;
                    expected_odd[k] = (bank, idx);
                    binds.push(
                        vk::SparseMemoryBind::default()
                            .resource_offset(page as u64 * PAGE)
                            .size(PAGE)
                            .memory(if bank == 1 { host_a } else { host_b })
                            .memory_offset(idx as u64 * PAGE),
                    );
                }
                let prev_beside = beside_val;
                beside_val += 1;
                let wait_v = [prev_beside];
                let sig_v = [beside_val];
                let mut b_tl = vk::TimelineSemaphoreSubmitInfo::default()
                    .wait_semaphore_values(&wait_v)
                    .signal_semaphore_values(&sig_v);
                let b_infos = [vk::SparseBufferMemoryBindInfo::default().buffer(sparse.handle).binds(&binds)];
                d.queue_bind_sparse(
                    beside_q,
                    &[vk::BindSparseInfo::default()
                        .wait_semaphores(std::slice::from_ref(&beside_sem))
                        .buffer_binds(&b_infos)
                        .signal_semaphores(std::slice::from_ref(&beside_sem))
                        .push_next(&mut b_tl)],
                    vk::Fence::null(),
                )?;

                // Wait for main concurrent read and verify all 0..256 + even 256..512 pages
                wait_tl(work_sem, work_val)?;
                for p in 0..BANK_PAGES {
                    if !check_page(p, 1, p) {
                        concurrent_main_wrong += 1;
                    }
                }
                for k in 0..128usize {
                    let p = BANK_PAGES + 2 * k;
                    if !check_page(p, 2, 2 * k) {
                        concurrent_main_wrong += 1;
                    }
                }

                // Now submit a main-queue read of the newly-bound odd pages waiting ONLY on beside_sem == beside_val
                d.reset_command_buffer(cmd_aux, vk::CommandBufferResetFlags::empty())?;
                d.begin_command_buffer(cmd_aux, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
                let odd_copies: Vec<vk::BufferCopy> = (0..128usize)
                    .map(|k| {
                        let p = BANK_PAGES + 2 * k + 1;
                        vk::BufferCopy::default().src_offset(p as u64 * PAGE).dst_offset(p as u64 * PAGE).size(PAGE)
                    })
                    .collect();
                d.cmd_copy_buffer(cmd_aux, sparse.handle, readback.handle, &odd_copies);
                d.cmd_pipeline_barrier2(cmd_aux, &vk::DependencyInfo::default().memory_barriers(&to_host));
                d.end_command_buffer(cmd_aux)?;

                work_val += 1;
                let w_wait = [vk::SemaphoreSubmitInfo::default().semaphore(beside_sem).value(beside_val).stage_mask(S::ALL_COMMANDS)];
                let w_sig = [vk::SemaphoreSubmitInfo::default().semaphore(work_sem).value(work_val).stage_mask(S::ALL_COMMANDS)];
                let c_aux = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd_aux)];
                d.queue_submit2(
                    gpu.queue,
                    &[vk::SubmitInfo2::default()
                        .wait_semaphore_infos(&w_wait)
                        .command_buffer_infos(&c_aux)
                        .signal_semaphore_infos(&w_sig)],
                    vk::Fence::null(),
                )?;
                wait_tl(work_sem, work_val)?;
                for k in 0..128usize {
                    let p = BANK_PAGES + 2 * k + 1;
                    let (bank, idx) = expected_odd[k];
                    if !check_page(p, bank, idx) {
                        newly_bound_beside_wrong += 1;
                    }
                }
            }

            // Phase 2: 3c (`card_owns`) VRAM -> host rebind on beside + cooling safety (64 rounds)
            let mut card_owns_host_wrong = 0usize;
            let mut card_owns_vram_wrong = 0usize;
            let mut card_owns_concurrent_wrong = 0usize;
            let to_host = [vk::MemoryBarrier2::default()
                .src_stage_mask(S::ALL_TRANSFER)
                .src_access_mask(A::TRANSFER_WRITE)
                .dst_stage_mask(S::HOST)
                .dst_access_mask(A::HOST_READ)];
            for round in 0..64u32 {
                let vram_fill_val = 0x55AA_0000 | round;
                // 1) Fill vram_hot on main and bind HOT_BASE..HOT_BASE+HOT_PAGES to vram_hot on main
                d.reset_command_buffer(cmd_aux, vk::CommandBufferResetFlags::empty())?;
                d.begin_command_buffer(cmd_aux, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
                d.cmd_fill_buffer(cmd_aux, vram_buf, 0, HOT_PAGES as u64 * PAGE, vram_fill_val);
                let to_xfer = [vk::MemoryBarrier2::default()
                    .src_stage_mask(S::ALL_TRANSFER)
                    .src_access_mask(A::TRANSFER_WRITE)
                    .dst_stage_mask(S::ALL_COMMANDS)
                    .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)];
                d.cmd_pipeline_barrier2(cmd_aux, &vk::DependencyInfo::default().memory_barriers(&to_xfer));
                d.end_command_buffer(cmd_aux)?;
                work_val += 1;
                let w_sig = [vk::SemaphoreSubmitInfo::default().semaphore(work_sem).value(work_val).stage_mask(S::ALL_COMMANDS)];
                let c_aux = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd_aux)];
                d.queue_submit2(
                    gpu.queue,
                    &[vk::SubmitInfo2::default().command_buffer_infos(&c_aux).signal_semaphore_infos(&w_sig)],
                    vk::Fence::null(),
                )?;

                let bind_vram = [vk::SparseMemoryBind::default()
                    .resource_offset(HOT_BASE as u64 * PAGE)
                    .size(HOT_PAGES as u64 * PAGE)
                    .memory(vram_hot)
                    .memory_offset(0)];
                let vram_infos = [vk::SparseBufferMemoryBindInfo::default().buffer(sparse.handle).binds(&bind_vram)];
                beside_val += 1;
                let w_vals = [work_val];
                let s_vals = [beside_val];
                let mut tl = vk::TimelineSemaphoreSubmitInfo::default()
                    .wait_semaphore_values(&w_vals)
                    .signal_semaphore_values(&s_vals);
                d.queue_bind_sparse(
                    gpu.queue,
                    &[vk::BindSparseInfo::default()
                        .wait_semaphores(std::slice::from_ref(&work_sem))
                        .buffer_binds(&vram_infos)
                        .signal_semaphores(std::slice::from_ref(&beside_sem))
                        .push_next(&mut tl)],
                    vk::Fence::null(),
                )?;

                // Verify main sees VRAM contents before offload
                d.reset_command_buffer(cmd_read, vk::CommandBufferResetFlags::empty())?;
                d.begin_command_buffer(cmd_read, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
                let hot_copy = [vk::BufferCopy::default()
                    .src_offset(HOT_BASE as u64 * PAGE)
                    .dst_offset(HOT_BASE as u64 * PAGE)
                    .size(HOT_PAGES as u64 * PAGE)];
                d.cmd_copy_buffer(cmd_read, sparse.handle, readback.handle, &hot_copy);
                d.cmd_pipeline_barrier2(cmd_read, &vk::DependencyInfo::default().memory_barriers(&to_host));
                d.end_command_buffer(cmd_read)?;
                work_val += 1;
                let w_wait = [vk::SemaphoreSubmitInfo::default().semaphore(beside_sem).value(beside_val).stage_mask(S::ALL_COMMANDS)];
                let w_sig2 = [vk::SemaphoreSubmitInfo::default().semaphore(work_sem).value(work_val).stage_mask(S::ALL_COMMANDS)];
                let c_read = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd_read)];
                d.queue_submit2(
                    gpu.queue,
                    &[vk::SubmitInfo2::default()
                        .wait_semaphore_infos(&w_wait)
                        .command_buffer_infos(&c_read)
                        .signal_semaphore_infos(&w_sig2)],
                    vk::Fence::null(),
                )?;
                wait_tl(work_sem, work_val)?;
                for p in HOT_BASE..HOT_BASE + HOT_PAGES {
                    if *rb_ptr.add(p * stride) != vram_fill_val || *rb_ptr.add(p * stride + stride - 1) != vram_fill_val {
                        card_owns_vram_wrong += 1;
                    }
                }

                // 2) Now work_sem >= work_val (no reader on HOT_BASE..HOT_BASE+HOT_PAGES!).
                //    Start a main-queue read of disjoint pages 0..128 AND concurrently offload the
                //    VRAM -> host_a/host_b rebind of HOT_BASE..HOT_BASE+HOT_PAGES to beside_q!
                d.reset_command_buffer(cmd_read, vk::CommandBufferResetFlags::empty())?;
                d.begin_command_buffer(cmd_read, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
                let low_copy = [vk::BufferCopy::default().src_offset(0).dst_offset(0).size(128 * PAGE)];
                d.cmd_copy_buffer(cmd_read, sparse.handle, readback.handle, &low_copy);
                d.cmd_pipeline_barrier2(cmd_read, &vk::DependencyInfo::default().memory_barriers(&to_host));
                d.end_command_buffer(cmd_read)?;
                work_val += 1;
                let w_sig3 = [vk::SemaphoreSubmitInfo::default().semaphore(work_sem).value(work_val).stage_mask(S::ALL_COMMANDS)];
                d.queue_submit2(
                    gpu.queue,
                    &[vk::SubmitInfo2::default().command_buffer_infos(&c_read).signal_semaphore_infos(&w_sig3)],
                    vk::Fence::null(),
                )?;

                let target_bank = if round % 2 == 0 { 1u32 } else { 2u32 };
                let target_base = ((round as usize) * 3) % (BANK_PAGES - HOT_PAGES);
                let bind_home = [vk::SparseMemoryBind::default()
                    .resource_offset(HOT_BASE as u64 * PAGE)
                    .size(HOT_PAGES as u64 * PAGE)
                    .memory(if target_bank == 1 { host_a } else { host_b })
                    .memory_offset(target_base as u64 * PAGE)];
                let home_infos = [vk::SparseBufferMemoryBindInfo::default().buffer(sparse.handle).binds(&bind_home)];
                let prev_b = beside_val;
                beside_val += 1;
                let bw = [prev_b];
                let bs = [beside_val];
                let mut b_tl = vk::TimelineSemaphoreSubmitInfo::default()
                    .wait_semaphore_values(&bw)
                    .signal_semaphore_values(&bs);
                d.queue_bind_sparse(
                    beside_q,
                    &[vk::BindSparseInfo::default()
                        .wait_semaphores(std::slice::from_ref(&beside_sem))
                        .buffer_binds(&home_infos)
                        .signal_semaphores(std::slice::from_ref(&beside_sem))
                        .push_next(&mut b_tl)],
                    vk::Fence::null(),
                )?;
                let rebind_beside_val = beside_val;

                // Wait for concurrent main read of 0..128 and check it was untouched
                wait_tl(work_sem, work_val)?;
                for p in 0..128usize {
                    if !check_page(p, 1, p) {
                        card_owns_concurrent_wrong += 1;
                    }
                }

                // Cooling contract: wait for beside_sem >= rebind_beside_val BEFORE overwriting vram_hot
                wait_tl(beside_sem, rebind_beside_val)?;
                assert!(
                    d.get_semaphore_counter_value(beside_sem)? >= rebind_beside_val,
                    "cooling must not reclaim VRAM slot before beside bind completes"
                );

                // Overwrite vram_hot with poison AND read HOT_BASE..HOT_BASE+HOT_PAGES via sparse buffer
                d.reset_command_buffer(cmd_aux, vk::CommandBufferResetFlags::empty())?;
                d.begin_command_buffer(cmd_aux, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
                d.cmd_fill_buffer(cmd_aux, vram_buf, 0, HOT_PAGES as u64 * PAGE, 0xDEAD_BEEF);
                d.cmd_pipeline_barrier2(cmd_aux, &vk::DependencyInfo::default().memory_barriers(&to_xfer));
                d.cmd_copy_buffer(cmd_aux, sparse.handle, readback.handle, &hot_copy);
                d.cmd_pipeline_barrier2(cmd_aux, &vk::DependencyInfo::default().memory_barriers(&to_host));
                d.end_command_buffer(cmd_aux)?;
                work_val += 1;
                let w_wait2 = [vk::SemaphoreSubmitInfo::default().semaphore(beside_sem).value(rebind_beside_val).stage_mask(S::ALL_COMMANDS)];
                let w_sig4 = [vk::SemaphoreSubmitInfo::default().semaphore(work_sem).value(work_val).stage_mask(S::ALL_COMMANDS)];
                d.queue_submit2(
                    gpu.queue,
                    &[vk::SubmitInfo2::default()
                        .wait_semaphore_infos(&w_wait2)
                        .command_buffer_infos(&c_aux)
                        .signal_semaphore_infos(&w_sig4)],
                    vk::Fence::null(),
                )?;
                wait_tl(work_sem, work_val)?;
                for k in 0..HOT_PAGES {
                    if !check_page(HOT_BASE + k, target_bank, target_base + k) {
                        card_owns_host_wrong += 1;
                    }
                }
            }

            eprintln!(
                "beside offload test | phase1 rounds=128 concurrent_main_wrong={concurrent_main_wrong} newly_bound_beside_wrong={newly_bound_beside_wrong} | phase2 card_owns rounds=64 vram_wrong={card_owns_vram_wrong} host_wrong={card_owns_host_wrong} concurrent_wrong={card_owns_concurrent_wrong}"
            );

            d.device_wait_idle()?;
            drop(sparse);
            drop(readback);
            d.destroy_buffer(vram_buf, None);
            d.destroy_semaphore(work_sem, None);
            d.destroy_semaphore(beside_sem, None);
            d.destroy_command_pool(pool, None);
            d.unmap_memory(host_a);
            d.unmap_memory(host_b);
            d.free_memory(host_a, None);
            d.free_memory(host_b, None);
            d.free_memory(vram_hot, None);

            assert_eq!(concurrent_main_wrong, 0, "phase 1 concurrent main read mismatch");
            assert_eq!(newly_bound_beside_wrong, 0, "phase 1 newly bound beside page mismatch");
            assert_eq!(card_owns_vram_wrong, 0, "phase 2 VRAM pre-offload mismatch");
            assert_eq!(card_owns_host_wrong, 0, "phase 2 card_owns host post-offload mismatch");
            assert_eq!(card_owns_concurrent_wrong, 0, "phase 2 concurrent main read mismatch");
        }
        Ok(())
    }
    /// Stress of the production mechanism (sparse buffer over host-imported
    /// pagefile sections): every round rebinds ALL sparse pages to a fresh
    /// random permutation of section pages (bind signals a timeline value, the
    /// GPU work waits on it, as `bind_pending` + submit do), the CPU tags every
    /// section page, the GPU copies the whole sparse buffer out and fills a
    /// scattered page set through it; every byte is checked against the
    /// mapping. Any mismatch = the driver does not honour sparse binds over
    /// host imports under load. Env OLDWOLF_SPARSE_STRESS_ROUNDS (default 200).
    #[test]
    #[ignore = "GPU stress: sparse binds over host-imported sections"]
    fn gpu_core_memory_sparse_host_import_stress() -> Result<()> {
        use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};
        let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        FORCE.with(|f| f.set(true));
        let gpu = Gpu::open()?;
        anyhow::ensure!(gpu.sparse_binding, "device has no sparse binding on the main queue");
        const SECTIONS: usize = 6;
        const SIZE: usize = 4 << 20;
        const TOTAL: usize = SECTIONS * SIZE;
        let rounds: usize = std::env::var("OLDWOLF_SPARSE_STRESS_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(200);
        let secs: Vec<TestSection> = (0..SECTIONS).map(|_| TestSection::new(SIZE)).collect::<Result<_>>()?;
        let readback = TestSection::new(TOTAL)?;
        let mut imports = Vec::new();
        for s in secs.iter().chain(std::iter::once(&readback)) {
            section_opened(s.handle, s.size as u64, true);
            view_mapped(s.view as usize, s.size, s.handle, 0);
            imports.push(resolve(&gpu, s.view as u64, 4).context("import")?.0);
        }
        let rb = imports.pop().unwrap();
        let d = &gpu.device;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let host = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(host);
        let info = vk::BufferCreateInfo::default()
            .flags(vk::BufferCreateFlags::SPARSE_BINDING)
            .size(TOTAL as u64)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut external);
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut bad_rounds = 0usize;
        let mut bad_pages = 0usize;
        // SAFETY: test-owned objects, waited on before destruction.
        unsafe {
            let sparse = d.create_buffer(&info, None)?;
            let req = d.get_buffer_memory_requirements(sparse);
            let page = req.alignment as usize;
            anyhow::ensure!(SIZE.is_multiple_of(page), "section size not a sparse page multiple");
            let pages = TOTAL / page;
            let per = SIZE / page;
            eprintln!("sparse stress | page={page} pages={pages} rounds={rounds}");
            let mut kind = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
            let sem = d.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut kind), None)?;
            let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)?;
            let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))?[0];
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let mut map: Vec<usize> = (0..pages).collect();
            let mut value = 0u64;
            let t0 = std::time::Instant::now();
            for round in 0..rounds {
                // Fresh permutation: sparse page p -> physical page map[p] (section map[p]/per, page map[p]%per).
                for i in (1..pages).rev() {
                    let j = (rnd() % (i as u64 + 1)) as usize;
                    map.swap(i, j);
                }
                let binds: Vec<vk::SparseMemoryBind> = (0..pages)
                    .map(|p| vk::SparseMemoryBind {
                        resource_offset: (p * page) as u64,
                        size: page as u64,
                        memory: imports[map[p] / per].device_memory(),
                        memory_offset: ((map[p] % per) * page) as u64,
                        flags: vk::SparseMemoryBindFlags::empty(),
                    })
                    .collect();
                // CPU tags every physical page (word = round<<20 | physical page).
                for (s, sec) in secs.iter().enumerate() {
                    let words = std::slice::from_raw_parts_mut(sec.view.cast::<u32>(), SIZE / 4);
                    for q in 0..per {
                        let tag = ((round as u32 & 0xFFF) << 20) | (s * per + q) as u32;
                        words[q * page / 4..(q + 1) * page / 4].fill(tag);
                    }
                }
                value += 1;
                let buffer_binds = [vk::SparseBufferMemoryBindInfo::default().buffer(sparse).binds(&binds)];
                let sig = [sem];
                let sig_v = [value];
                let mut tl = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&sig_v);
                d.queue_bind_sparse(
                    gpu.queue,
                    &[vk::BindSparseInfo::default().buffer_binds(&buffer_binds).signal_semaphores(&sig).push_next(&mut tl)],
                    vk::Fence::null(),
                )?;
                // GPU: whole sparse buffer -> readback, then fill every 7th sparse page.
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
                let host_to_gpu = [vk::MemoryBarrier2::default()
                    .src_stage_mask(S::HOST).src_access_mask(A::HOST_WRITE)
                    .dst_stage_mask(S::ALL_TRANSFER).dst_access_mask(A::TRANSFER_READ | A::TRANSFER_WRITE)];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&host_to_gpu));
                d.cmd_copy_buffer(cmd, sparse, rb.handle, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: TOTAL as u64 }]);
                let copy_then_fill = [vk::MemoryBarrier2::default()
                    .src_stage_mask(S::ALL_TRANSFER).src_access_mask(A::TRANSFER_READ | A::TRANSFER_WRITE)
                    .dst_stage_mask(S::ALL_TRANSFER).dst_access_mask(A::TRANSFER_WRITE)];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&copy_then_fill));
                for p in (round % 7..pages).step_by(7) {
                    d.cmd_fill_buffer(cmd, sparse, (p * page) as u64, page as u64, 0xF000_0000 | ((round as u32 & 0xFFF) << 16) | p as u32);
                }
                let to_host = [vk::MemoryBarrier2::default()
                    .src_stage_mask(S::ALL_TRANSFER).src_access_mask(A::TRANSFER_WRITE)
                    .dst_stage_mask(S::HOST).dst_access_mask(A::HOST_READ)];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&to_host));
                d.end_command_buffer(cmd)?;
                let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                let waits = [vk::SemaphoreSubmitInfo::default().semaphore(sem).value(value).stage_mask(S::ALL_COMMANDS)];
                d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().wait_semaphore_infos(&waits).command_buffer_infos(&commands)], fence)?;
                d.wait_for_fences(&[fence], true, u64::MAX)?;
                d.reset_fences(&[fence])?;
                d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
                // Check: readback page p holds the tag of physical page map[p]; filled pages reached their section page.
                let rbw = std::slice::from_raw_parts(readback.view.cast::<u32>(), TOTAL / 4);
                let mut bad = 0usize;
                for p in 0..pages {
                    let want = ((round as u32 & 0xFFF) << 20) | map[p] as u32;
                    let got = &rbw[p * page / 4..(p + 1) * page / 4];
                    if got.iter().any(|&w| w != want) {
                        if bad < 4 {
                            let first = got.iter().position(|&w| w != want).unwrap();
                            eprintln!("sparse stress | round={round} READ page={p} phys={} want={want:#x} got={:#x} at word {first}", map[p], got[first]);
                        }
                        bad += 1;
                    }
                }
                for p in (round % 7..pages).step_by(7) {
                    let (s, q) = (map[p] / per, map[p] % per);
                    let words = std::slice::from_raw_parts(secs[s].view.cast::<u32>().add(q * page / 4), page / 4);
                    let want = 0xF000_0000 | ((round as u32 & 0xFFF) << 16) | p as u32;
                    if words.iter().any(|&w| w != want) {
                        if bad < 4 {
                            eprintln!("sparse stress | round={round} WRITE page={p} phys={} want={want:#x} got={:#x}", map[p], words[0]);
                        }
                        bad += 1;
                    }
                }
                if bad > 0 {
                    bad_rounds += 1;
                    bad_pages += bad;
                }
            }
            eprintln!(
                "sparse stress | done rounds={rounds} bad_rounds={bad_rounds} bad_pages={bad_pages} ms={}",
                t0.elapsed().as_millis()
            );
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
            d.destroy_semaphore(sem, None);
            d.destroy_buffer(sparse, None);
        }
        for s in secs.iter().chain(std::iter::once(&readback)) {
            view_unmapping(s.view as usize, s.size);
        }
        drop((imports, rb));
        drop((secs, readback));
        FORCE.with(|f| f.set(false));
        anyhow::ensure!(bad_rounds == 0, "sparse over host imports lost data in {bad_rounds} of {rounds} rounds ({bad_pages} pages)");
        Ok(())
    }

    /// Production overlap (CORE_REBIND_WAIT off): GPU work that reads a STABLE
    /// half of the sparse buffer is in flight (3 submits deep, no host wait)
    /// while the other half is rebound with no wait on that work. The stable
    /// half must read back exactly; any mismatch = a bind disturbs pages it
    /// does not name while work runs.
    #[test]
    #[ignore = "GPU stress: sparse rebinds while unrelated work is in flight"]
    fn gpu_core_memory_sparse_rebind_during_work_stress() -> Result<()> {
        use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};
        let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        FORCE.with(|f| f.set(true));
        let gpu = Gpu::open()?;
        anyhow::ensure!(gpu.sparse_binding, "device has no sparse binding on the main queue");
        const SECTIONS: usize = 6;
        const SIZE: usize = 4 << 20;
        const TOTAL: usize = SECTIONS * SIZE;
        const HALF: usize = TOTAL / 2;
        const DEPTH: usize = 3;
        let rounds: usize = std::env::var("OLDWOLF_SPARSE_STRESS_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(300);
        let secs: Vec<TestSection> = (0..SECTIONS).map(|_| TestSection::new(SIZE)).collect::<Result<_>>()?;
        let readbacks: Vec<TestSection> = (0..DEPTH).map(|_| TestSection::new(HALF)).collect::<Result<_>>()?;
        let mut imports = Vec::new();
        for s in secs.iter().chain(readbacks.iter()) {
            section_opened(s.handle, s.size as u64, true);
            view_mapped(s.view as usize, s.size, s.handle, 0);
            imports.push(resolve(&gpu, s.view as u64, 4).context("import")?.0);
        }
        let rbs: Vec<_> = imports.split_off(SECTIONS);
        let d = &gpu.device;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
        let info = vk::BufferCreateInfo::default()
            .flags(vk::BufferCreateFlags::SPARSE_BINDING)
            .size(TOTAL as u64)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut external);
        let mut seed: u64 = 0x2545_F491_4F6C_DD1D;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut bad_rounds = 0usize;
        // SAFETY: test-owned objects, waited on before destruction.
        unsafe {
            let sparse = d.create_buffer(&info, None)?;
            let page = d.get_buffer_memory_requirements(sparse).alignment as usize;
            let pages = TOTAL / page;
            let half = pages / 2;
            let per = SIZE / page;
            // Physical pages: stable half = first `half` physical pages (fixed tags), moving half = the rest.
            for (s, sec) in secs.iter().enumerate() {
                let words = std::slice::from_raw_parts_mut(sec.view.cast::<u32>(), SIZE / 4);
                for q in 0..per {
                    words[q * page / 4..(q + 1) * page / 4].fill(0xA000_0000 | (s * per + q) as u32);
                }
            }
            let bind_all = |map: &[usize], range: std::ops::Range<usize>| -> Vec<vk::SparseMemoryBind> {
                range
                    .map(|p| vk::SparseMemoryBind {
                        resource_offset: (p * page) as u64,
                        size: page as u64,
                        memory: imports[map[p] / per].device_memory(),
                        memory_offset: ((map[p] % per) * page) as u64,
                        flags: vk::SparseMemoryBindFlags::empty(),
                    })
                    .collect()
            };
            let mut map: Vec<usize> = (0..pages).collect();
            let first = bind_all(&map, 0..pages);
            let fence0 = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let bb = [vk::SparseBufferMemoryBindInfo::default().buffer(sparse).binds(&first)];
            d.queue_bind_sparse(gpu.queue, &[vk::BindSparseInfo::default().buffer_binds(&bb)], fence0)?;
            d.wait_for_fences(&[fence0], true, u64::MAX)?;
            let pool = d.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            let cmds = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(DEPTH as u32))?;
            let fences: Vec<vk::Fence> = (0..DEPTH).map(|_| d.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None)).collect::<Result<_, _>>()?;
            let mut pending: Vec<Option<usize>> = vec![None; DEPTH];
            let stable_want: Vec<u32> = (0..half).map(|p| 0xA000_0000 | map[p] as u32).collect();
            let check = |slot: usize, round: usize| -> usize {
                let w = std::slice::from_raw_parts(readbacks[slot].view.cast::<u32>(), HALF / 4);
                let mut bad = 0;
                for p in 0..half {
                    let got = &w[p * page / 4..(p + 1) * page / 4];
                    if let Some(i) = got.iter().position(|&x| x != stable_want[p]) {
                        if bad < 4 {
                            eprintln!("rebind stress | round={round} STABLE page={p} want={:#x} got={:#x} at word {i}", stable_want[p], got[i]);
                        }
                        bad += 1;
                    }
                }
                bad
            };
            let t0 = std::time::Instant::now();
            for round in 0..rounds {
                let slot = round % DEPTH;
                d.wait_for_fences(&[fences[slot]], true, u64::MAX)?;
                if let Some(r) = pending[slot].take() {
                    let bad = check(slot, r);
                    if bad > 0 {
                        bad_rounds += 1;
                    }
                }
                d.reset_fences(&[fences[slot]])?;
                let cmd = cmds[slot];
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
                // Slow read of the stable half: 16 copies of it (last one lands in the readback).
                for _ in 0..16 {
                    d.cmd_copy_buffer(cmd, sparse, rbs[slot].handle, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: HALF as u64 }]);
                    let b = [vk::MemoryBarrier2::default()
                        .src_stage_mask(S::ALL_TRANSFER).src_access_mask(A::TRANSFER_WRITE)
                        .dst_stage_mask(S::ALL_TRANSFER).dst_access_mask(A::TRANSFER_WRITE)];
                    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b));
                }
                let to_host = [vk::MemoryBarrier2::default()
                    .src_stage_mask(S::ALL_TRANSFER).src_access_mask(A::TRANSFER_WRITE)
                    .dst_stage_mask(S::HOST).dst_access_mask(A::HOST_READ)];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&to_host));
                d.end_command_buffer(cmd)?;
                let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&commands)], fences[slot])?;
                pending[slot] = Some(round);
                // Right behind it, no wait: rebind the moving half to a new permutation of its physical pages.
                for i in (half + 1..pages).rev() {
                    let j = half + (rnd() % (i - half + 1) as u64) as usize;
                    map.swap(i, j);
                }
                let moving = bind_all(&map, half..pages);
                let mb = [vk::SparseBufferMemoryBindInfo::default().buffer(sparse).binds(&moving)];
                d.queue_bind_sparse(gpu.queue, &[vk::BindSparseInfo::default().buffer_binds(&mb)], vk::Fence::null())?;
            }
            for slot in 0..DEPTH {
                d.wait_for_fences(&[fences[slot]], true, u64::MAX)?;
                if let Some(r) = pending[slot].take()
                    && check(slot, r) > 0
                {
                    bad_rounds += 1;
                }
            }
            d.queue_wait_idle(gpu.queue)?;
            eprintln!("rebind stress | done rounds={rounds} bad_rounds={bad_rounds} ms={}", t0.elapsed().as_millis());
            for f in fences {
                d.destroy_fence(f, None);
            }
            d.destroy_fence(fence0, None);
            d.destroy_command_pool(pool, None);
            d.destroy_buffer(sparse, None);
        }
        for s in secs.iter().chain(readbacks.iter()) {
            view_unmapping(s.view as usize, s.size);
        }
        drop((imports, rbs));
        drop((secs, readbacks));
        FORCE.with(|f| f.set(false));
        anyhow::ensure!(bad_rounds == 0, "stable pages changed while other pages were rebound: {bad_rounds} of {rounds} rounds");
        Ok(())
    }

    /// GPU-only memory (`Placed`): resolves to one device-local buffer, which
    /// the next submit zero-fills on the GPU before its batch (checked by a
    /// copy through `copy_backing::submit`); freeing ends the resolution.
    #[test]
    fn gpu_core_memory_placed_is_vram_and_zeroed() -> Result<()> {
        use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};
        let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        FORCE.with(|f| f.set(true));
        let gpu = Gpu::open()?;
        const SIZE: usize = 1 << 20;
        // Never touched by the CPU: any address works.
        let base = 0x7_4000_0000usize;
        placed(base, SIZE);
        let made = PLACED_BYTES.load(Ordering::Relaxed);
        let (buffer, offset) = resolve(&gpu, (base + 4096) as u64, 4096).context("placed range")?;
        assert_eq!(offset, 4096);
        assert_eq!(PLACED_BYTES.load(Ordering::Relaxed) - made, SIZE as u64);
        let (again, _) = resolve(&gpu, base as u64, SIZE as u64).context("whole range")?;
        assert!(Arc::ptr_eq(&again, &buffer), "one buffer per placed allocation");
        assert!(resolve(&gpu, (base + SIZE - 16) as u64, 32).is_none(), "range past the end");

        let out = Buffer::new(&gpu, SIZE as u64, crate::memory::Placement::Mapped)?;
        // SAFETY: test-owned mapped buffer.
        unsafe { std::ptr::write_bytes(out.mapping().context("mapped")?.as_ptr().cast::<u8>(), 0xAB, SIZE) };
        let d = &gpu.device;
        // SAFETY: test-owned objects, waited on before destruction.
        unsafe {
            let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)?;
            let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))?[0];
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            d.cmd_copy_buffer(cmd, buffer.handle, out.handle, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: SIZE as u64 }]);
            let barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(S::ALL_TRANSFER).src_access_mask(A::TRANSFER_WRITE)
                .dst_stage_mask(S::HOST).dst_access_mask(A::HOST_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier));
            d.end_command_buffer(cmd)?;
            let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            crate::copy_backing::submit(&gpu, &commands, fence)?;
            d.wait_for_fences(&[fence], true, u64::MAX)?;
            let got = std::slice::from_raw_parts(out.mapping().context("mapped")?.as_ptr().cast::<u8>(), SIZE);
            assert!(got.iter().all(|&b| b == 0), "placed memory reads zero");
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
        }
        freeing(base, 0);
        assert!(resolve(&gpu, base as u64, 4096).is_none(), "freed");
        // SAFETY: test teardown.
        unsafe { gpu.device.device_wait_idle() }?;
        drop((again, buffer, out));
        FORCE.with(|f| f.set(false));
        Ok(())
    }

    /// A placeholder region with 64 KiB page views from two sections: a range
    /// that crosses the views resolves to the region's sparse buffer, the
    /// binds made at submit show the right bytes, and a remap rebinds the
    /// page in place (same buffer, new bytes).
    #[test]
    fn gpu_core_memory_region_crossing_views_and_remap() -> Result<()> {
        use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree};
        let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        FORCE.with(|f| f.set(true));
        let gpu = Gpu::open()?;
        anyhow::ensure!(gpu.sparse_binding, "device has no sparse binding on the main queue");
        const SIZE: usize = 2 << 20;
        const PAGE: usize = SPARSE_PAGE;
        let a = TestSection::new(SIZE)?;
        let b = TestSection::new(SIZE)?;
        for (i, byte) in a.title().iter_mut().enumerate() {
            *byte = (i * 7 % 251) as u8;
        }
        for (i, byte) in b.title().iter_mut().enumerate() {
            *byte = (i * 11 % 241) as u8 ^ 0x5A;
        }
        section_opened(a.handle, SIZE as u64, true);
        section_opened(b.handle, SIZE as u64, true);
        // Title addresses only (nothing is mapped there in this test).
        // SAFETY: plain reservation, released below.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        anyhow::ensure!(base != 0 && base.is_multiple_of(PAGE), "reserve");
        reserved(base, 4 * PAGE);
        view_mapped(base, PAGE, a.handle, PAGE as u64);
        view_mapped(base + PAGE, PAGE, b.handle, 3 * PAGE as u64);
        let binds = BINDS.load(Ordering::Relaxed);
        let sparse = SPARSE_BUFFERS.load(Ordering::Relaxed);
        let (buffer, offset) = resolve(&gpu, (base + PAGE / 2) as u64, PAGE as u64).context("crossing range")?;
        assert_eq!(offset, (PAGE / 2) as u64);
        assert_eq!(SPARSE_BUFFERS.load(Ordering::Relaxed) - sparse, 1);
        assert!(resolve(&gpu, (base + PAGE + PAGE / 2) as u64, PAGE as u64).is_none(), "range into an unmapped page");

        let out = Buffer::new(&gpu, PAGE as u64, crate::memory::Placement::Mapped)?;
        let copy = |buffer: &Buffer, offset: u64| -> Result<Vec<u8>> {
            let d = &gpu.device;
            // SAFETY: test-owned objects, waited on before destruction.
            unsafe {
                let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)?;
                let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))?[0];
                let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
                d.cmd_copy_buffer(cmd, buffer.handle, out.handle, &[vk::BufferCopy { src_offset: offset, dst_offset: 0, size: PAGE as u64 }]);
                let barrier = [vk::MemoryBarrier2::default()
                    .src_stage_mask(S::ALL_TRANSFER).src_access_mask(A::TRANSFER_WRITE)
                    .dst_stage_mask(S::HOST).dst_access_mask(A::HOST_READ)];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier));
                d.end_command_buffer(cmd)?;
                let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                // Through the real submit path: pending binds signal the
                // timeline value this batch waits on (no host wait).
                crate::copy_backing::submit(&gpu, &commands, fence)?;
                d.wait_for_fences(&[fence], true, u64::MAX)?;
                let got = std::slice::from_raw_parts(out.mapping().context("mapped")?.as_ptr().cast::<u8>(), PAGE).to_vec();
                d.destroy_fence(fence, None);
                d.destroy_command_pool(pool, None);
                Ok(got)
            }
        };
        let got = copy(&buffer, offset)?;
        assert_eq!(&got[..PAGE / 2], &a.title()[PAGE + PAGE / 2..2 * PAGE], "first page from section a");
        assert_eq!(&got[PAGE / 2..], &b.title()[3 * PAGE..3 * PAGE + PAGE / 2], "second page from section b");
        assert!(BINDS.load(Ordering::Relaxed) - binds >= 2);

        // Remap the second page to section a at 5 pages: same buffer, new bytes.
        view_unmapping(base + PAGE, PAGE);
        view_mapped(base + PAGE, PAGE, a.handle, 5 * PAGE as u64);
        let (again, offset) = resolve(&gpu, (base + PAGE / 2) as u64, PAGE as u64).context("after remap")?;
        assert!(Arc::ptr_eq(&again, &buffer), "one sparse buffer per region");
        let got = copy(&again, offset)?;
        assert_eq!(&got[PAGE / 2..], &a.title()[5 * PAGE..5 * PAGE + PAGE / 2], "rebound page");
        assert_eq!(SPARSE_BUFFERS.load(Ordering::Relaxed) - sparse, 1);

        view_unmapping(base, 2 * PAGE);
        freeing(base, 0);
        assert!(resolve(&gpu, (base + PAGE / 2) as u64, PAGE as u64).is_none(), "region freed");
        flush_binds(&gpu);
        // SAFETY: test teardown, nothing else on this device.
        unsafe { gpu.device.device_wait_idle() }?;
        drop((again, buffer, out));
        // SAFETY: our own reservation.
        unsafe { VirtualFree(base as _, 0, MEM_RELEASE) };
        drop((a, b));
        FORCE.with(|f| f.set(false));
        Ok(())
    }

    /// core01-08: pages with no view were bound to one scratch block that
    /// every such page aliases, so a read there gave another page's stray
    /// write. With CORE_NULL_PAGES they stay unbound: the GPU reads 0 there
    /// and its writes are dropped; a page mapped later reads its section, and
    /// unmapped again reads 0.
    #[test]
    fn gpu_core_memory_null_pages_read_zero_and_drop_writes() -> Result<()> {
        use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree};
        let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        FORCE.with(|f| f.set(true));
        let gpu = Gpu::open()?;
        anyhow::ensure!(gpu.sparse_binding, "device has no sparse binding on the main queue");
        if !null_pages_capable(&gpu) {
            eprintln!("skipped: device cannot leave pages unbound");
            FORCE.with(|f| f.set(false));
            return Ok(());
        }
        use crate::live::Id::{CoreNullPages, CoreZeroPages};
        struct Reset(i64, i64);
        impl Drop for Reset {
            fn drop(&mut self) {
                crate::live::set_for_test(CoreNullPages, self.0);
                crate::live::set_for_test(CoreZeroPages, self.1);
            }
        }
        let _reset = Reset(crate::live::int(CoreNullPages), crate::live::int(CoreZeroPages));
        crate::live::set_for_test(CoreNullPages, 1);
        crate::live::set_for_test(CoreZeroPages, 0);
        const SIZE: usize = 1 << 20;
        const PAGE: usize = SPARSE_PAGE;
        let a = TestSection::new(SIZE)?;
        let b = TestSection::new(SIZE)?;
        for (i, byte) in a.title().iter_mut().enumerate() {
            *byte = (i * 7 % 251) as u8 | 1;
        }
        for (i, byte) in b.title().iter_mut().enumerate() {
            *byte = (i * 13 % 239) as u8 | 1;
        }
        section_opened(a.handle, SIZE as u64, true);
        section_opened(b.handle, SIZE as u64, true);
        // SAFETY: plain reservation, released below.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 3 * PAGE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        anyhow::ensure!(base != 0 && base.is_multiple_of(PAGE), "reserve");
        reserved(base, 3 * PAGE);
        view_mapped(base, PAGE, a.handle, 0);
        let region = {
            let guard = TABLE.read().unwrap_or_else(|p| p.into_inner());
            guard.as_ref().and_then(|t| t.regions.get(&base).cloned()).context("region")?
        };
        // The region's own sparse buffer: the reservation's GPU view.
        let buffer = region_first_use(&gpu, &region)?;
        assert!(region.residency.load(Ordering::Acquire), "residency buffer");

        let out = Buffer::new(&gpu, PAGE as u64, crate::memory::Placement::Mapped)?;
        // Optionally fills the page with 0xAB on the GPU first, then copies it out.
        let read = |at: u64, fill: bool| -> Result<Vec<u8>> {
            let d = &gpu.device;
            // SAFETY: test-owned objects, waited on before destruction.
            unsafe {
                let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)?;
                let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))?[0];
                let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
                if fill {
                    d.cmd_fill_buffer(cmd, buffer.handle, at, PAGE as u64, 0xABAB_ABAB);
                    let barrier = [vk::MemoryBarrier2::default()
                        .src_stage_mask(S::ALL_TRANSFER).src_access_mask(A::TRANSFER_WRITE)
                        .dst_stage_mask(S::ALL_TRANSFER).dst_access_mask(A::TRANSFER_READ)];
                    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier));
                }
                d.cmd_copy_buffer(cmd, buffer.handle, out.handle, &[vk::BufferCopy { src_offset: at, dst_offset: 0, size: PAGE as u64 }]);
                let barrier = [vk::MemoryBarrier2::default()
                    .src_stage_mask(S::ALL_TRANSFER).src_access_mask(A::TRANSFER_WRITE)
                    .dst_stage_mask(S::HOST).dst_access_mask(A::HOST_READ)];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier));
                d.end_command_buffer(cmd)?;
                let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                crate::copy_backing::submit(&gpu, &commands, fence)?;
                d.wait_for_fences(&[fence], true, u64::MAX)?;
                let got = std::slice::from_raw_parts(out.mapping().context("mapped")?.as_ptr().cast::<u8>(), PAGE).to_vec();
                d.destroy_fence(fence, None);
                d.destroy_command_pool(pool, None);
                Ok(got)
            }
        };
        let p1 = PAGE as u64;
        assert_eq!(read(0, false)?, a.title()[..PAGE], "mapped page reads its section");
        assert!(read(p1, false)?.iter().all(|&x| x == 0), "never-mapped page reads 0");
        assert!(read(p1, true)?.iter().all(|&x| x == 0), "a write to an unbound page is dropped");
        assert!(read(2 * p1, false)?.iter().all(|&x| x == 0), "other unbound page still 0");

        // Map the page: its section's bytes; unmap it: 0 again.
        view_mapped(base + PAGE, PAGE, b.handle, 3 * PAGE as u64);
        let _ = resolve(&gpu, (base + PAGE) as u64, PAGE as u64).context("mapped later")?;
        assert_eq!(read(p1, false)?, b.title()[3 * PAGE..4 * PAGE], "mapped later reads its section");
        view_unmapping(base + PAGE, PAGE);
        assert!(read(p1, false)?.iter().all(|&x| x == 0), "unmapped again reads 0");
        assert!(b.title()[3 * PAGE..4 * PAGE].iter().all(|&x| x != 0), "section untouched");

        // The same page with CORE_ZERO_PAGES: zeros, and again zeros some time after a stray write.
        crate::live::set_for_test(CoreZeroPages, 1);
        view_mapped(base + PAGE, PAGE, b.handle, 3 * PAGE as u64);
        let _ = resolve(&gpu, (base + PAGE) as u64, PAGE as u64).context("mapped again")?;
        assert_eq!(read(p1, false)?, b.title()[3 * PAGE..4 * PAGE], "mapped again reads its section");
        view_unmapping(base + PAGE, PAGE);
        assert!(read(p1, false)?.iter().all(|&x| x == 0), "zeros behind the unmapped page");
        assert!(read(p1, true)?.iter().all(|&x| x == 0xAB), "a write to it is seen");
        std::thread::sleep(std::time::Duration::from_millis(1100));
        clear_zeros(&gpu);
        assert!(read(p1, false)?.iter().all(|&x| x == 0), "zeros again");
        assert!(b.title()[3 * PAGE..4 * PAGE].iter().all(|&x| x != 0), "section untouched by it");

        view_unmapping(base, PAGE);
        freeing(base, 0);
        flush_binds(&gpu);
        // SAFETY: test teardown, nothing else on this device.
        unsafe { gpu.device.device_wait_idle() }?;
        drop((region, buffer, out));
        // SAFETY: our own reservation.
        unsafe { VirtualFree(base as _, 0, MEM_RELEASE) };
        drop((a, b));
        FORCE.with(|f| f.set(false));
        Ok(())
    }

    /// core01-01: a 2.3 GB title allocation was one section, and its import
    /// failed. Now it is 64 MiB sections side by side under one region (as
    /// `xmem::core_views` makes it): each import is one piece, none fails,
    /// a range past 2 GiB inside a piece and one across two pieces both
    /// resolve, and the GPU reads and writes the title's bytes there.
    #[test]
    fn gpu_core_memory_over_2_gib_allocation_in_64_mib_sections() -> Result<()> {
        use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree};
        let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        FORCE.with(|f| f.set(true));
        let gpu = Gpu::open()?;
        anyhow::ensure!(gpu.sparse_binding, "device has no sparse binding on the main queue");
        const PIECE: usize = 64 << 20;
        const PIECES: usize = 36; // 2.25 GiB
        const TOTAL: usize = PIECE * PIECES;
        let sections = (0..PIECES).map(|_| TestSection::new(PIECE)).collect::<Result<Vec<_>>>()?;
        // Title addresses only (nothing is mapped there in this test).
        // SAFETY: plain reservation, released below.
        let base = unsafe { VirtualAlloc(std::ptr::null(), TOTAL, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        anyhow::ensure!(base != 0 && base.is_multiple_of(SPARSE_PAGE), "reserve");
        reserved(base, TOTAL);
        for (i, s) in sections.iter().enumerate() {
            section_opened(s.handle, PIECE as u64, true);
            view_mapped(base + i * PIECE, PIECE, s.handle, 0);
        }
        let imports = IMPORTS.load(Ordering::Relaxed);
        let imported = IMPORTED_BYTES.load(Ordering::Relaxed);
        let failures = IMPORT_FAILURES.load(Ordering::Relaxed);
        const SPAN: usize = 0x1_0000;
        let (last, prev) = (&sections[PIECES - 1], &sections[PIECES - 2]);
        for (i, byte) in prev.title()[PIECE - SPAN / 2..].iter_mut().enumerate() {
            *byte = (i * 13 % 239) as u8;
        }
        for (i, byte) in last.title()[..SPAN / 2].iter_mut().enumerate() {
            *byte = (i * 17 % 233) as u8 ^ 0x3C;
        }

        // Inside one piece, past 2 GiB from the base: resolves through the
        // region's sparse buffer so single-view accesses follow the region's
        // exact virtual page table instead of leaking past view boundaries.
        let inside = base + (PIECES - 1) * PIECE + 0x10_0000;
        let (piece, offset) = resolve(&gpu, inside as u64, 0x1000).context("range inside the last piece")?;
        assert_eq!(offset, (inside - base) as u64);
        // A standalone non-region view resolves directly to the section's CoreImport.
        let plain_base = sections[0].view as usize;
        view_mapped(plain_base, PIECE, sections[0].handle, 0);
        let (plain_buf, plain_off) = resolve(&gpu, (plain_base + 0x2000) as u64, 0x1000).context("plain view")?;
        assert_eq!(plain_off, 0x2000);
        assert_eq!(plain_buf.allocation_kind, crate::gpu::AllocationKind::CoreImport, "outside the copy path's import budget");
        drop(plain_buf);
        view_unmapping(plain_base, PIECE);
        // Across the last two pieces: the same region sparse buffer.
        let across = base + (PIECES - 1) * PIECE - SPAN / 2;
        let (region, region_offset) = resolve(&gpu, across as u64, SPAN as u64).context("range across two pieces")?;
        assert!(Arc::ptr_eq(&piece, &region), "in-region resolves share the region sparse buffer");
        assert_eq!(region_offset, (across - base) as u64);
        assert!(region_offset > 2 << 30);

        let out = Buffer::new(&gpu, SPAN as u64, crate::memory::Placement::Mapped)?;
        let d = &gpu.device;
        // SAFETY: test-owned objects, waited on before destruction.
        let got = unsafe {
            let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)?;
            let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))?[0];
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            d.cmd_copy_buffer(cmd, region.handle, out.handle, &[vk::BufferCopy { src_offset: region_offset, dst_offset: 0, size: SPAN as u64 }]);
            d.cmd_fill_buffer(cmd, piece.handle, offset, 0x1000, 0xC0DE_F00D);
            let barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(S::ALL_TRANSFER).src_access_mask(A::TRANSFER_WRITE)
                .dst_stage_mask(S::HOST).dst_access_mask(A::HOST_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier));
            d.end_command_buffer(cmd)?;
            let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            crate::copy_backing::submit(&gpu, &commands, fence)?;
            d.wait_for_fences(&[fence], true, u64::MAX)?;
            let got = std::slice::from_raw_parts(out.mapping().context("mapped")?.as_ptr().cast::<u8>(), SPAN).to_vec();
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
            got
        };
        assert_eq!(&got[..SPAN / 2], &prev.title()[PIECE - SPAN / 2..], "GPU reads the first piece's bytes");
        assert_eq!(&got[SPAN / 2..], &last.title()[..SPAN / 2], "GPU reads the second piece's bytes");
        let words = &last.title()[0x10_0000..0x10_1000];
        assert!(words.chunks(4).all(|w| w == 0xC0DE_F00Du32.to_le_bytes()), "title reads the GPU's bytes past 2 GiB");

        let made = IMPORTS.load(Ordering::Relaxed) - imports;
        assert!(made >= 2, "pieces imported");
        assert_eq!(IMPORTED_BYTES.load(Ordering::Relaxed) - imported, made * PIECE as u64, "no import bigger than one piece");
        assert_eq!(IMPORT_FAILURES.load(Ordering::Relaxed), failures, "no import failed");
        eprintln!("core memory over 2 GiB | pieces={PIECES} imports={made} region_offset={region_offset:#x}");

        for i in 0..PIECES {
            view_unmapping(base + i * PIECE, PIECE);
        }
        freeing(base, 0);
        flush_binds(&gpu);
        // SAFETY: test teardown, nothing else on this device.
        unsafe { gpu.device.device_wait_idle() }?;
        drop((piece, region, out));
        // SAFETY: our own reservation.
        unsafe { VirtualFree(base as _, 0, MEM_RELEASE) };
        drop(sections);
        FORCE.with(|f| f.set(false));
        Ok(())
    }

    /// Offline measure (core01-02 loading crawl): (a) cost of one title
    /// page remap event as the view table grows (every event rebuilds the
    /// snapshot), (b) cost of one vkQueueBindSparse with N 64 KiB pages.
    #[test]
    #[ignore = "offline measure, prints numbers"]
    fn core_memory_remap_and_bind_cost() -> Result<()> {
        use ash::vk;
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree};
        let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        FORCE.with(|f| f.set(true));
        let prev_null = crate::live::int(crate::live::Id::CoreNullPages);
        crate::live::set_for_test(crate::live::Id::CoreNullPages, 0);
        struct ResetNull(i64);
        impl Drop for ResetNull {
            fn drop(&mut self) {
                crate::live::set_for_test(crate::live::Id::CoreNullPages, self.0);
            }
        }
        let _reset_null = ResetNull(prev_null);
        const PAGE: usize = SPARSE_PAGE;
        let section = TestSection::new(64 << 20)?;
        section_opened(section.handle, 64 << 20, true);

        // (a) remap events outside any region (no binds), table of N views.
        let far = 0x7000_0000_0000usize;
        for n in [1_000usize, 10_000, 100_000] {
            for i in 0..n {
                view_mapped(far + i * 2 * PAGE, PAGE, section.handle, ((i % 1024) * PAGE) as u64);
            }
            let reps = 200;
            let start = std::time::Instant::now();
            for i in 0..reps {
                let at = far + (i % n) * 2 * PAGE;
                view_unmapping(at, PAGE);
                view_mapped(at, PAGE, section.handle, ((i % 1024) * PAGE) as u64);
            }
            let us = start.elapsed().as_secs_f64() * 1e6 / (2 * reps) as f64;
            eprintln!("core remap cost | views={n} us_per_event={us:.1}");
            // A resolve after a remap rebuilds the shared snapshot once.
            let reps = 20;
            let start = std::time::Instant::now();
            for i in 0..reps {
                let at = far + (i % n) * 2 * PAGE;
                view_unmapping(at, PAGE);
                view_mapped(at, PAGE, section.handle, ((i % 1024) * PAGE) as u64);
                with_snapshot(|s| s.views.len());
            }
            let ms = start.elapsed().as_secs_f64() * 1e3 / reps as f64;
            eprintln!("core snapshot rebuild | views={n} ms_per_rebuild={ms:.3}");
            view_unmapping(far, n * 2 * PAGE);
        }

        // (b) sparse binds of N pages in one call, on the RX 580.
        let gpu = Gpu::open()?;
        anyhow::ensure!(gpu.sparse_binding, "no sparse binding");
        const REGION: usize = 1 << 30;
        // SAFETY: plain reservation, released below.
        let base = unsafe { VirtualAlloc(std::ptr::null(), REGION, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        anyhow::ensure!(base != 0 && base.is_multiple_of(PAGE), "reserve");
        reserved(base, REGION);
        // Warm-up: region buffer (first GPU use), section import, semaphore.
        view_mapped(base, PAGE, section.handle, 0);
        view_mapped(base + PAGE, PAGE, section.handle, 2 * PAGE as u64);
        // A range crossing two views: the region's sparse buffer.
        resolve(&gpu, (base + PAGE / 2) as u64, PAGE as u64).context("first use")?;
        let (sem, value) = flush_binds(&gpu).context("warm-up bind")?;
        let wait = |sem: vk::Semaphore, value: u64| -> Result<()> {
            let sems = [sem];
            let values = [value];
            // SAFETY: our own timeline semaphore.
            unsafe { gpu.device.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&values), u64::MAX) }?;
            Ok(())
        };
        wait(sem, value)?;
        for contiguous in [false, true] {
            for pages in [1usize, 64, 1024, 8192] {
                let mut cpu = 0.0;
                let mut total = 0.0;
                let reps = 5;
                let binds = BINDS.load(Ordering::Relaxed);
                for r in 0..reps {
                    for i in 0..pages {
                        // Scattered: every other page, nothing merges.
                        // Contiguous: page runs at contiguous section offsets
                        // (one run per 1024 pages, the section's size).
                        let (at, offset) = if contiguous {
                            (base + (i % (REGION / PAGE)) * PAGE, ((i % 1024) * PAGE) as u64)
                        } else {
                            (base + (i * 2 % (REGION / PAGE)) * PAGE, (((i + r) % 1024) * PAGE) as u64)
                        };
                        view_mapped(at, PAGE, section.handle, offset);
                    }
                    let start = std::time::Instant::now();
                    let (sem, value) = flush_binds(&gpu).context("bind")?;
                    cpu += start.elapsed().as_secs_f64();
                    wait(sem, value)?;
                    total += start.elapsed().as_secs_f64();
                }
                let made = (BINDS.load(Ordering::Relaxed) - binds) / reps as u64;
                eprintln!(
                    "core bind cost | {} pages={pages} binds={made} cpu_ms={:.3} done_ms={:.3} per_page_us={:.2}",
                    if contiguous { "contiguous" } else { "scattered" },
                    cpu * 1e3 / reps as f64, total * 1e3 / reps as f64, total * 1e6 / (reps * pages) as f64
                );
            }
        }
        view_unmapping(base, REGION);
        freeing(base, 0);
        flush_binds(&gpu);
        // SAFETY: test teardown.
        unsafe { gpu.device.device_wait_idle() }?;
        // SAFETY: our own reservation.
        unsafe { VirtualFree(base as _, 0, MEM_RELEASE) };
        drop(section);
        FORCE.with(|f| f.set(false));
        Ok(())
    }

    #[test]
    fn coalesce_merges_contiguous_runs_only() {
        const P: usize = SPARSE_PAGE;
        let v = |end: usize, section: usize, offset: u64| View { end, section, offset };
        let mut map = BTreeMap::new();
        map.insert(0, v(P, 7, 0));
        map.insert(P, v(2 * P, 7, P as u64)); // same section, next offset: merge
        map.insert(2 * P, v(3 * P, 7, 9 * P as u64)); // offset jump: new run
        map.insert(3 * P, v(4 * P, 8, 10 * P as u64)); // other section: new run
        map.insert(5 * P, v(6 * P, 8, 12 * P as u64)); // gap: new run
        map.insert(6 * P, v(7 * P, 0, 0)); // unbind
        map.insert(7 * P, v(8 * P, 0, 0)); // unbind: merge
        let runs = coalesce(&map);
        assert_eq!(runs, vec![
            (0, v(2 * P, 7, 0)),
            (2 * P, v(3 * P, 7, 9 * P as u64)),
            (3 * P, v(4 * P, 8, 10 * P as u64)),
            (5 * P, v(6 * P, 8, 12 * P as u64)),
            (6 * P, v(8 * P, 0, 0)),
        ]);
        // A later bind of a page in the same flush replaces the earlier one.
        let mut map = BTreeMap::new();
        for (start, end, section, offset) in [(0, 4 * P, 7, 0u64), (P, 2 * P, 9, 0)] {
            remove_overlap_map(&mut map, start, end);
            map.insert(start, v(end, section, offset));
        }
        assert_eq!(coalesce(&map), vec![(0, v(P, 7, 0)), (P, v(2 * P, 9, 0)), (2 * P, v(4 * P, 7, 2 * P as u64))]);
    }

    /// What was found at an address holds while the title maps elsewhere, and
    /// no longer once it maps, cuts or closes something there or right behind.
    #[test]
    fn an_address_is_unmoved_until_the_title_maps_there() {
        let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        FORCE.with(|f| f.set(true));
        const PAGE: usize = SPARSE_PAGE;
        const AT: usize = 0x7a00_0000_0000;
        let (one, two) = (0x7ff1_0001, 0x7ff1_0002);
        section_opened(one, (64 * PAGE) as u64, true);
        section_opened(two, (64 * PAGE) as u64, true);
        view_mapped(AT, 4 * PAGE, one, 0);
        let start = (AT + 100) as u64;
        let known = || unmoved(start, (AT + 4 * PAGE) as u64, epoch());
        let found = epoch();
        let holds = || unmoved(start, (AT + 4 * PAGE) as u64, found);
        assert!(known() && holds());
        view_mapped(AT + 5 * PAGE, PAGE, two, 0);
        view_mapped(AT + 300 * PAGE, PAGE, two, 0);
        view_unmapping(AT + 300 * PAGE, PAGE);
        assert!(epoch() > found && holds(), "mapped elsewhere");
        view_mapped(AT + 4 * PAGE, PAGE, two, 0);
        assert!(!holds(), "it goes on behind the end now");
        assert!(known());
        let found = epoch();
        view_unmapping(AT + PAGE, PAGE);
        assert!(!unmoved(start, start + 2 * PAGE as u64, found), "cut");
        let found = epoch();
        section_closed(one);
        assert!(!unmoved(start, start + 16, found), "closed");
        section_closed(two);
    }

    /// A placeholder region the GPU never resolves costs nothing per remap:
    /// no sparse buffer, no queued binds, no imports, no snapshot rebuilds.
    /// Its first resolve then binds the views it holds at that moment.
    #[test]
    fn gpu_core_memory_region_unused_by_gpu_is_free_then_binds_on_first_use() -> Result<()> {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree};
        let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        FORCE.with(|f| f.set(true));
        let prev_null = crate::live::int(crate::live::Id::CoreNullPages);
        crate::live::set_for_test(crate::live::Id::CoreNullPages, 0);
        struct ResetNull(i64);
        impl Drop for ResetNull {
            fn drop(&mut self) {
                crate::live::set_for_test(crate::live::Id::CoreNullPages, self.0);
            }
        }
        let _reset_null = ResetNull(prev_null);
        const PAGE: usize = SPARSE_PAGE;
        const PAGES: usize = 64;
        let s = TestSection::new(PAGES * PAGE)?;
        section_opened(s.handle, (PAGES * PAGE) as u64, true);
        // SAFETY: plain reservation, released below.
        let base = unsafe { VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        anyhow::ensure!(base != 0 && base.is_multiple_of(PAGE), "reserve");
        reserved(base, PAGES * PAGE);
        let sparse = SPARSE_BUFFERS.load(Ordering::Relaxed);
        let imports = IMPORTS.load(Ordering::Relaxed);
        let builds = SNAPSHOT_BUILDS.load(Ordering::Relaxed);
        for round in 0..20 {
            for i in 0..PAGES {
                view_mapped(base + i * PAGE, PAGE, s.handle, (((i + round) % PAGES) * PAGE) as u64);
            }
        }
        assert!(PENDING.lock().unwrap_or_else(|p| p.into_inner()).iter().all(|b| b.region.base != base), "no binds queued");
        assert_eq!(SPARSE_BUFFERS.load(Ordering::Relaxed), sparse, "no sparse buffer");
        assert_eq!(IMPORTS.load(Ordering::Relaxed), imports, "no import");
        assert_eq!(SNAPSHOT_BUILDS.load(Ordering::Relaxed), builds, "no snapshot rebuild on remap");

        let gpu = Gpu::open()?;
        anyhow::ensure!(gpu.sparse_binding, "no sparse binding");
        let (_, offset) = resolve(&gpu, (base + PAGE / 2) as u64, (2 * PAGE) as u64).context("first use")?;
        assert_eq!(offset, (PAGE / 2) as u64);
        assert_eq!(SPARSE_BUFFERS.load(Ordering::Relaxed) - sparse, 1);
        assert_eq!(IMPORTS.load(Ordering::Relaxed) - imports, 1, "imported on the resolving thread");
        let queued = PENDING.lock().unwrap_or_else(|p| p.into_inner()).iter().filter(|b| b.region.base == base).count();
        assert_eq!(queued, PAGES + 1, "whole region to scratch, then one bind per current view");
        let binds = BINDS.load(Ordering::Relaxed);
        let (sem, value) = flush_binds(&gpu).context("bind")?;
        let sems = [sem];
        let values = [value];
        // SAFETY: our own timeline semaphore.
        unsafe { gpu.device.wait_semaphores(&ash::vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&values), u64::MAX) }?;
        // 64 pages at section offsets (i + 19) % 64: two contiguous runs.
        assert_eq!(BINDS.load(Ordering::Relaxed) - binds, 2, "coalesced into runs");
        // After first use, a remap queues its own bind.
        view_mapped(base, PAGE, s.handle, 5 * PAGE as u64);
        assert!(PENDING.lock().unwrap_or_else(|p| p.into_inner()).iter().any(|b| b.region.base == base));
        // That rebind replaces a live page: it waits on the GPU for the last
        // submitted work, with no host wait. Stand in for a submit whose work
        // has not finished: a work value nothing has signalled yet.
        let (work_sem, work_value) = work_signals(&gpu, 1).context("work value")?;
        crate::live::set_for_test(crate::live::Id::CoreRebindWait, 1);
        let waits = REBIND_WAITS.load(Ordering::Relaxed);
        let started = std::time::Instant::now();
        let (sem, value) = flush_binds(&gpu).context("rebind")?;
        assert!(started.elapsed() < std::time::Duration::from_millis(500), "no host wait");
        assert_eq!(REBIND_WAITS.load(Ordering::Relaxed) - waits, 1);
        crate::live::set_for_test(crate::live::Id::CoreRebindWait, 0);
        std::thread::sleep(std::time::Duration::from_millis(50));
        // SAFETY: our own timeline semaphore.
        let reached = unsafe { gpu.device.get_semaphore_counter_value(sem) }?;
        assert!(reached < value, "rebind ran before the work it must follow");
        // The work ends: the rebind goes ahead.
        // SAFETY: host signal of our own timeline, to the value we handed out.
        unsafe { gpu.device.signal_semaphore(&ash::vk::SemaphoreSignalInfo::default().semaphore(work_sem).value(work_value)) }?;
        let sems = [sem];
        let values = [value];
        // SAFETY: our own timeline semaphore.
        unsafe { gpu.device.wait_semaphores(&ash::vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&values), 5_000_000_000) }?;
        // An unmap binds scratch, never leaves the page unbound.
        view_unmapping(base + PAGE, PAGE);
        assert!(PENDING.lock().unwrap_or_else(|p| p.into_inner()).iter().any(|b| b.region.base == base && b.target.is_none()));
        flush_binds(&gpu).context("unmap to scratch")?;
        assert!(SCRATCHES.lock().unwrap_or_else(|p| p.into_inner()).iter().any(|(d, _)| *d == gpu.device.handle()));
        view_unmapping(base, PAGES * PAGE);
        freeing(base, 0);
        flush_binds(&gpu);
        // SAFETY: test teardown.
        unsafe { gpu.device.device_wait_idle() }?;
        // SAFETY: our own reservation.
        unsafe { VirtualFree(base as _, 0, MEM_RELEASE) };
        section_closed(s.handle);
        drop(s);
        FORCE.with(|f| f.set(false));
        Ok(())
    }

    /// A failed import marks its section: no retry per command, the range
    /// resolves to `None` (callers keep the old path) and the counter says so.
    #[test]
    fn core_memory_failed_import_falls_back_once() -> Result<()> {
        let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        FORCE.with(|f| f.set(true));
        let gpu = Gpu::open()?;
        const SIZE: usize = 1 << 20;
        let s = TestSection::new(SIZE)?;
        // Opened with a handle that is not a section: the import must fail.
        let bogus = 0x7fff_fff0usize;
        section_opened(bogus, SIZE as u64, true);
        let base = s.view as usize;
        view_mapped(base, SIZE, bogus, 0);
        let failures = IMPORT_FAILURES.load(Ordering::Relaxed);
        assert!(resolve(&gpu, base as u64, 0x100).is_none(), "failed import: old path");
        assert_eq!(IMPORT_FAILURES.load(Ordering::Relaxed) - failures, 1);
        assert!(resolve(&gpu, (base + 0x1000) as u64, 0x100).is_none());
        assert_eq!(IMPORT_FAILURES.load(Ordering::Relaxed) - failures, 1, "no retry");
        view_unmapping(base, SIZE);
        section_closed(bogus);
        drop(s);
        FORCE.with(|f| f.set(false));
        Ok(())
    }

    /// Offline measure: what importing committed sections costs this process
    /// (commit charge and working set), per 64 MiB section.
    #[test]
    #[ignore = "offline measure, prints numbers"]
    fn core_memory_commit_and_locked_bytes() -> Result<()> {
        use windows_sys::Win32::System::{
            ProcessStatus::{K32GetPerformanceInfo, K32GetProcessMemoryInfo, PERFORMANCE_INFORMATION, PROCESS_MEMORY_COUNTERS},
            Threading::GetCurrentProcess,
        };
        // (system commit charge, this process's working set); sections are
        // charged to the system, not to the process's private bytes.
        fn counters() -> (u64, u64) {
            let mut c: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
            c.cb = size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
            let mut p: PERFORMANCE_INFORMATION = unsafe { std::mem::zeroed() };
            p.cb = size_of::<PERFORMANCE_INFORMATION>() as u32;
            // SAFETY: plain queries.
            unsafe {
                K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb);
                K32GetPerformanceInfo(&mut p, p.cb);
            }
            ((p.CommitTotal * p.PageSize) as u64, c.WorkingSetSize as u64)
        }
        let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        FORCE.with(|f| f.set(true));
        let gpu = Gpu::open()?;
        const SIZE: usize = 64 << 20;
        const N: usize = 4;
        let mib = |b: u64| b as f64 / (1 << 20) as f64;
        let start = counters();
        let sections = (0..N).map(|_| TestSection::new(SIZE)).collect::<Result<Vec<_>>>()?;
        let made = counters();
        let mut held = Vec::new();
        let started = std::time::Instant::now();
        for s in &sections {
            section_opened(s.handle, SIZE as u64, true);
            view_mapped(s.view as usize, SIZE, s.handle, 0);
            held.push(resolve(&gpu, s.view as u64, 0x100).context("resolve")?);
        }
        let import_ms = started.elapsed().as_secs_f64() * 1e3;
        let imported = counters();
        let started = std::time::Instant::now();
        let lookups = 1_000_000u64;
        let mut sum = 0u64;
        for i in 0..lookups {
            let s = &sections[(i % N as u64) as usize];
            let (_, off) = resolve(&gpu, s.view as u64 + (i * 4096) % (SIZE as u64 - 4096), 256).context("lookup")?;
            sum = sum.wrapping_add(off);
        }
        let ns = started.elapsed().as_nanos() as f64 / lookups as f64;
        eprintln!(
            "core memory measure | {N} x 64 MiB sections | commit +{:.1} MiB at create, +{:.1} MiB at import | working set +{:.1} MiB at create, +{:.1} MiB at import (locked by host import) | import {import_ms:.1} ms total | resolve {ns:.0} ns/lookup (sum {sum})",
            mib(made.0.saturating_sub(start.0)), mib(imported.0.saturating_sub(made.0)),
            mib(made.1.saturating_sub(start.1)), mib(imported.1.saturating_sub(made.1)),
        );
        for s in &sections {
            view_unmapping(s.view as usize, SIZE);
        }
        drop(held);
        drop(sections);
        FORCE.with(|f| f.set(false));
        Ok(())
    }

    fn v(end: usize, section: usize, offset: u64) -> View {
        View { end, section, offset }
    }

    #[test]
    fn find_needs_whole_range_in_one_view() {
        let mut views = ViewMap::default();
        views.insert(0x1_0000, v(0x3_0000, 7, 0x40_0000));
        views.insert(0x3_0000, v(0x4_0000, 8, 0));
        assert_eq!(find(&views, 0x1_8000, 0x100), Some((0x1_0000, v(0x3_0000, 7, 0x40_0000))));
        assert_eq!(find(&views, 0x2_ff00, 0x100).map(|f| f.0), Some(0x1_0000));
        assert_eq!(find(&views, 0x2_ff00, 0x200), None, "crosses into another section");
        assert_eq!(find(&views, 0x8000, 0x10), None, "before any view");
        assert_eq!(find(&views, 0x4_0000, 0x10), None, "past the end");
    }

    #[test]
    fn remove_overlap_keeps_outside_pieces_with_right_offsets() {
        let mut views = ViewMap::default();
        views.insert(0x1_0000, v(0x5_0000, 3, 0x10_0000));
        remove_overlap(&mut views, 0x2_0000, 0x3_0000);
        assert_eq!(views.get(&0x1_0000), Some(&v(0x2_0000, 3, 0x10_0000)));
        assert_eq!(views.get(&0x3_0000), Some(&v(0x5_0000, 3, 0x12_0000)));
        assert_eq!(views.len(), 2);
        remove_overlap(&mut views, 0, 0x10_0000);
        assert!(views.is_empty());
    }

    #[test]
    fn view_map_is_a_plain_map() {
        let (mut views, mut plain) = (ViewMap::default(), BTreeMap::new());
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move |below: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as usize % below
        };
        // Up to 8 GiB in steps of 1 MiB: many groups, some with one chunk.
        for turn in 0..20_000 {
            let at = next(8192) << 20;
            match next(8) {
                0..=3 => {
                    views.insert(at, v(at + 0x1_0000, turn, 0));
                    plain.insert(at, turn);
                }
                4..=6 => assert_eq!(views.remove(&at).is_some(), plain.remove(&at).is_some()),
                _ if turn % 50 == 0 => {
                    let (from, to) = (at, at + (next(2048) << 20));
                    views.retain(|&at, _| at < from || at >= to);
                    plain.retain(|&at, _| at < from || at >= to);
                }
                _ => {}
            }
            assert_eq!(views.len(), plain.len());
            let (a, b) = (next(8192 << 20), next(8192 << 20));
            assert_eq!(views.at_or_before(a).map(|f| f.0), plain.range(..=a).next_back().map(|f| *f.0));
            assert_eq!(views.get(&at).is_some(), plain.contains_key(&at));
            if turn % 16 == 0 {
                let (from, to) = (a.min(b), a.max(b));
                assert!(views.range(from, to).map(|f| f.0).eq(plain.range(from..to).map(|f| *f.0)));
                assert!(views.before_rev(to).map(|f| f.0).eq(plain.range(..to).rev().map(|f| *f.0)));
            }
        }
    }

    /// Views across chunk borders behave like one map; a snapshot keeps its
    /// copy when the table changes after it.
    #[test]
    fn view_map_crosses_chunks_and_snapshots_stay() {
        let chunk = 1usize << VIEW_CHUNK_SHIFT;
        let mut views = ViewMap::default();
        // One view spanning a chunk border, one far later.
        views.insert(chunk - 0x1_0000, v(chunk + 0x1_0000, 1, 0));
        views.insert(5 * chunk, v(5 * chunk + 0x1_0000, 2, 0));
        assert_eq!(find(&views, chunk + 0x100, 0x10).map(|f| f.0), Some(chunk - 0x1_0000), "found from the next chunk");
        assert_eq!(views.at_or_before(4 * chunk).map(|f| f.0), Some(chunk - 0x1_0000), "empty chunks skipped");
        assert_eq!(views.range(0, 6 * chunk).count(), 2);
        let snap = views.clone();
        remove_overlap(&mut views, chunk - 0x8000, chunk + 0x8000);
        assert_eq!(views.len(), 3, "cut into two pieces, far view kept");
        assert_eq!(views.get(&(chunk + 0x8000)), Some(&v(chunk + 0x1_0000, 1, 0x1_8000)));
        assert_eq!(snap.len(), 2);
        assert_eq!(snap.get(&(chunk - 0x1_0000)), Some(&v(chunk + 0x1_0000, 1, 0)), "snapshot unchanged");
        views.retain(|_, view| view.section != 1);
        assert_eq!(views.len(), 1);
        assert_eq!(views.range(0, 6 * chunk).map(|f| f.0).collect::<Vec<_>>(), vec![5 * chunk]);
        remove_overlap(&mut views, 0, 8 * chunk);
        assert!(views.is_empty());
        assert!(views.groups.0.is_empty(), "no empty groups left");
    }

    #[test]
    fn remap_moves_resolution_to_new_section() {
        let mut views = ViewMap::default();
        views.insert(0x1_0000, v(0x2_0000, 1, 0));
        remove_overlap(&mut views, 0x1_0000, 0x2_0000);
        views.insert(0x1_0000, v(0x2_0000, 2, 0x3_0000));
        assert_eq!(find(&views, 0x1_0010, 4), Some((0x1_0000, v(0x2_0000, 2, 0x3_0000))));
    }

    /// Single-view resolves inside a placeholder region (e.g. root SRVs passed
    /// with `bytes = 4`) must resolve through the region's sparse buffer so
    /// multi-page reads follow the region's virtual page table, remaps take
    /// effect in place, and closing a section unbinds without breaking the region.
    #[test]
    fn gpu_core_memory_region_single_view_uses_sparse_and_tracks_remaps() -> Result<()> {
        use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree};
        let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        FORCE.with(|f| f.set(true));
        let gpu = Gpu::open()?;
        anyhow::ensure!(gpu.sparse_binding, "device has no sparse binding on the main queue");
        assert!(crate::live::on(crate::live::Id::CoreNullPages), "CORE_NULL_PAGES defaults on");

        const SIZE: usize = 4 * SPARSE_PAGE;
        const PAGE: usize = SPARSE_PAGE;
        let a = TestSection::new(SIZE)?;
        let b = TestSection::new(SIZE)?;
        a.title()[..PAGE].fill(0x11);
        a.title()[PAGE..2 * PAGE].fill(0x22);
        b.title()[..PAGE].fill(0x33);
        b.title()[PAGE..2 * PAGE].fill(0x44);

        section_opened(a.handle, SIZE as u64, true);
        section_opened(b.handle, SIZE as u64, true);
        // SAFETY: plain reservation, released below.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 3 * PAGE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        anyhow::ensure!(base != 0 && base.is_multiple_of(PAGE), "reserve");
        reserved(base, 3 * PAGE);
        // Map page 0 -> section a[0], page 1 -> section b[0] (non-contiguous sections).
        view_mapped(base, PAGE, a.handle, 0);
        view_mapped(base + PAGE, PAGE, b.handle, 0);

        // A 4-byte resolve (like an unsized root SRV) MUST return the region sparse buffer.
        let (small_buf, small_off) = resolve(&gpu, base as u64, 4).context("4-byte resolve in region")?;
        let (wide_buf, wide_off) = resolve(&gpu, base as u64, (2 * PAGE) as u64).context("2-page resolve")?;
        assert!(Arc::ptr_eq(&small_buf, &wide_buf), "single-view resolve inside region must use sparse buffer");
        assert_eq!(small_off, 0);
        assert_eq!(wide_off, 0);

        let out = Buffer::new(&gpu, (2 * PAGE) as u64, crate::memory::Placement::Mapped)?;
        let copy2 = |buffer: &Buffer| -> Result<Vec<u8>> {
            let d = &gpu.device;
            // SAFETY: test-owned objects, waited on before destruction.
            unsafe {
                let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)?;
                let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))?[0];
                let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
                d.cmd_copy_buffer(cmd, buffer.handle, out.handle, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: (2 * PAGE) as u64 }]);
                let barrier = [vk::MemoryBarrier2::default()
                    .src_stage_mask(S::ALL_TRANSFER).src_access_mask(A::TRANSFER_WRITE)
                    .dst_stage_mask(S::HOST).dst_access_mask(A::HOST_READ)];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier));
                d.end_command_buffer(cmd)?;
                let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                crate::copy_backing::submit(&gpu, &commands, fence)?;
                d.wait_for_fences(&[fence], true, u64::MAX)?;
                let got = std::slice::from_raw_parts(out.mapping().context("mapped")?.as_ptr().cast::<u8>(), 2 * PAGE).to_vec();
                d.destroy_fence(fence, None);
                d.destroy_command_pool(pool, None);
                Ok(got)
            }
        };

        // Reading 2 pages via the 4-byte-resolved buffer reads a[0] then b[0], never a[1].
        let got = copy2(&small_buf)?;
        assert!(got[..PAGE].iter().all(|&x| x == 0x11), "page 0 from section a[0]");
        assert!(got[PAGE..].iter().all(|&x| x == 0x33), "page 1 from section b[0], not a[1]");

        // Remap page 0 to section b[1] in place: same buffer reads new bytes without re-resolving.
        view_unmapping(base, PAGE);
        view_mapped(base, PAGE, b.handle, PAGE as u64);
        let got = copy2(&small_buf)?;
        assert!(got[..PAGE].iter().all(|&x| x == 0x44), "remapped page 0 reads b[1]");
        assert!(got[PAGE..].iter().all(|&x| x == 0x33), "page 1 still reads b[0]");

        // Closing section a while b is still mapped must not break the region.
        let region = TABLE.read().unwrap().as_ref().and_then(|t| t.regions.get(&base).cloned()).context("region")?;
        section_closed(a.handle);
        let _ = flush_binds(&gpu);
        assert!(!region.broken.load(Ordering::Acquire), "closing an unbound section must not break region");

        view_unmapping(base, 2 * PAGE);
        freeing(base, 0);
        let _ = flush_binds(&gpu);
        // SAFETY: test teardown.
        unsafe { gpu.device.device_wait_idle() }?;
        drop((region, small_buf, wide_buf, out));
        // SAFETY: our own reservation.
        unsafe { VirtualFree(base as _, 0, MEM_RELEASE) };
        drop((a, b));
        FORCE.with(|f| f.set(false));
        Ok(())
    }

    /// `bind_pending` must never drop queued binds if a region's sparse buffer
    /// has not been published yet; it re-queues them until the buffer is set.
    #[test]
    fn gpu_core_memory_bind_pending_preserves_unready_region_binds() -> Result<()> {
        let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        FORCE.with(|f| f.set(true));
        let gpu = Gpu::open()?;
        let unready = Arc::new(Region {
            base: 0x7_2000_0000,
            end: 0x7_2002_0000,
            buffer: OnceLock::new(),
            held: Mutex::default(),
            current: Mutex::default(),
            pieces: Mutex::default(),
            broken: AtomicBool::new(false),
            bound: AtomicBool::new(false),
            residency: AtomicBool::new(true),
            area: OnceLock::new(),
            marks: readers::Marks::default(),
            given: readers::Pages::default(),
            given_stamps: readers::Stamps::default(),
            given_known_stamps: readers::Stamps::default(),
        });
        PENDING.lock().unwrap_or_else(|p| p.into_inner()).push(Bind {
            region: unready.clone(),
            start: unready.base,
            end: unready.end,
            target: None,
            unordered: false,
        });
        HAS_PENDING.store(true, Ordering::Release);
        let _ = flush_binds(&gpu);
        let still_queued = PENDING
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .any(|b| Arc::ptr_eq(&b.region, &unready));
        assert!(still_queued, "binds for an unready region must be preserved, not dropped");
        assert!(HAS_PENDING.load(Ordering::Acquire));
        PENDING.lock().unwrap_or_else(|p| p.into_inner()).retain(|b| !Arc::ptr_eq(&b.region, &unready));
        FORCE.with(|f| f.set(false));
        Ok(())
    }

    /// Probes RX 580 `vkCmdUpdateBuffer`, `vkCmdCopyQueryPoolResults`, and
    /// `vkCmdCopyBuffer` on a >8 GiB sparse `Region` buffer at offsets >4 GiB
    /// (`0x1_0010_0000`, `0x2_0010_0000`) to detect 32-bit offset truncation or
    /// sparse transfer hazards against low-4GiB pages (`0x0010_0000`).
    #[test]
    fn gpu_core_memory_over_4_gib_sparse_transfer_ops() -> Result<()> {
        use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree};
        let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        FORCE.with(|f| f.set(true));
        let gpu = Gpu::open()?;
        anyhow::ensure!(gpu.sparse_binding, "device has no sparse binding");

        const TOTAL: usize = 48usize << 30; // 48 GiB sparse reservation (zero RAM committed!)
        const OFF_LO: usize = 0x0010_0000;          // 1 MiB (same low 32 bits as OFF_4G/OFF_36G)
        const OFF_LO_7G: usize = 0xD2B0_0000;       // low 32 bits of OFF_7G
        const OFF_4G: usize = 0x1_0010_0000;        // 4 GiB + 1 MiB
        const OFF_7G: usize = 0x1_D2B0_0000;        // ~7.3 GiB
        const OFF_15G: usize = 0x3_CC37_0000;       // ~15.2 GiB
        const OFF_36G: usize = 0x9_0010_0000;       // 36 GiB + 1 MiB
        const COPY_LEN: usize = 256 << 10;          // 256 KiB across two 128 KiB sections

        let sec_lo = TestSection::new(SPARSE_PAGE)?;
        let sec_lo7 = TestSection::new(SPARSE_PAGE)?;
        let sec_4g = TestSection::new(COPY_LEN)?;
        let sec_7g = TestSection::new(SPARSE_PAGE)?;
        let sec_15g = TestSection::new(SPARSE_PAGE)?;
        let sec_36g_a = TestSection::new(COPY_LEN / 2)?;
        let sec_36g_b = TestSection::new(COPY_LEN / 2)?;
        let sec_plain = TestSection::new(SPARSE_PAGE)?;

        sec_lo.title().fill(0x55);
        sec_lo7.title().fill(0x66);
        sec_4g.title().fill(0x00);
        for (i, b) in sec_4g.title()[0x100..COPY_LEN].iter_mut().enumerate() {
            *b = ((i * 13 + 7) & 0xFF) as u8;
        }
        sec_7g.title().fill(0xAA);
        sec_15g.title().fill(0xBB);
        sec_36g_a.title().fill(0xCC);
        sec_36g_b.title().fill(0xDD);
        sec_plain.title().fill(0xEE);

        let base = unsafe { VirtualAlloc(std::ptr::null(), TOTAL, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        anyhow::ensure!(base != 0 && base.is_multiple_of(SPARSE_PAGE), "reserve 48 GiB");
        reserved(base, TOTAL);
        section_opened(sec_lo.handle, SPARSE_PAGE as u64, true);
        section_opened(sec_lo7.handle, SPARSE_PAGE as u64, true);
        section_opened(sec_4g.handle, COPY_LEN as u64, true);
        section_opened(sec_7g.handle, SPARSE_PAGE as u64, true);
        section_opened(sec_15g.handle, SPARSE_PAGE as u64, true);
        section_opened(sec_36g_a.handle, (COPY_LEN / 2) as u64, true);
        section_opened(sec_36g_b.handle, (COPY_LEN / 2) as u64, true);
        section_opened(sec_plain.handle, SPARSE_PAGE as u64, true);

        view_mapped(base + OFF_LO, SPARSE_PAGE, sec_lo.handle, 0);
        view_mapped(base + OFF_LO_7G, SPARSE_PAGE, sec_lo7.handle, 0);
        view_mapped(base + OFF_4G, COPY_LEN, sec_4g.handle, 0);
        view_mapped(base + OFF_7G, SPARSE_PAGE, sec_7g.handle, 0);
        view_mapped(base + OFF_15G, SPARSE_PAGE, sec_15g.handle, 0);
        view_mapped(base + OFF_36G, COPY_LEN / 2, sec_36g_a.handle, 0);
        view_mapped(base + OFF_36G + COPY_LEN / 2, COPY_LEN / 2, sec_36g_b.handle, 0);
        let plain_va = sec_plain.view as usize;
        view_mapped(plain_va, SPARSE_PAGE, sec_plain.handle, 0);

        let (buf_4g, off_4g) = resolve_host(&gpu, (base + OFF_4G) as u64, COPY_LEN as u64).context("resolve 4G")?;
        let (buf_7g, off_7g) = resolve_host(&gpu, (base + OFF_7G + 0x9c) as u64, 4).context("resolve 7G")?;
        let (buf_15g, off_15g) = resolve_host(&gpu, (base + OFF_15G) as u64, 0x100).context("resolve 15G")?;
        let (buf_36g, off_36g) = resolve_host(&gpu, (base + OFF_36G) as u64, COPY_LEN as u64).context("resolve 36G")?;
        let (buf_plain, off_plain) = resolve_host(&gpu, plain_va as u64, 0x100).context("resolve plain")?;
        assert!(Arc::ptr_eq(&buf_4g, &buf_7g));
        assert!(Arc::ptr_eq(&buf_4g, &buf_15g));
        assert!(Arc::ptr_eq(&buf_4g, &buf_36g));
        assert!(!Arc::ptr_eq(&buf_4g, &buf_plain));

        let d = &gpu.device;
        unsafe {
            let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)?;
            let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))?[0];
            let qpool = d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(4), None)?;
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;

            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            d.cmd_reset_query_pool(cmd, qpool, 0, 4);
            d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, qpool, 0);
            d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, qpool, 1);
            d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, qpool, 2);

            d.cmd_update_buffer(cmd, buf_7g.handle, off_7g, &0x1357_9BDFu32.to_le_bytes());
            d.cmd_update_buffer(cmd, buf_15g.handle, off_15g, &0xDEAD_BEEF_CAFE_1234u64.to_le_bytes());
            d.cmd_update_buffer(cmd, buf_plain.handle, off_plain + 4, &0xCAFE_BABEu32.to_le_bytes());

            d.cmd_copy_query_pool_results(cmd, qpool, 0, 1, buf_7g.handle, (OFF_7G + 0xa0) as u64, 8, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT);
            d.cmd_copy_query_pool_results(cmd, qpool, 1, 1, buf_15g.handle, off_15g + 0x10, 8, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT);
            d.cmd_copy_query_pool_results(cmd, qpool, 2, 1, buf_plain.handle, off_plain + 0x10, 8, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT);

            d.cmd_copy_buffer(
                cmd,
                buf_4g.handle,
                buf_36g.handle,
                &[vk::BufferCopy { src_offset: off_4g + 0x100, dst_offset: off_36g + 0x100, size: (COPY_LEN - 0x100) as u64 }],
            );

            let barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(S::ALL_TRANSFER).src_access_mask(A::TRANSFER_WRITE)
                .dst_stage_mask(S::HOST).dst_access_mask(A::HOST_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier));
            d.end_command_buffer(cmd)?;

            let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            crate::copy_backing::submit(&gpu, &commands, fence)?;
            d.wait_for_fences(&[fence], true, u64::MAX)?;
            d.destroy_fence(fence, None);
            d.destroy_query_pool(qpool, None);
            d.destroy_command_pool(pool, None);
        }

        let got_7g_u32 = u32::from_le_bytes(sec_7g.title()[0x9c..0xa0].try_into().unwrap());
        let got_7g_ts = u64::from_le_bytes(sec_7g.title()[0xa0..0xa8].try_into().unwrap());
        let got_15g_u64 = u64::from_le_bytes(sec_15g.title()[0..8].try_into().unwrap());
        let got_15g_ts = u64::from_le_bytes(sec_15g.title()[0x10..0x18].try_into().unwrap());
        let got_plain_u32 = u32::from_le_bytes(sec_plain.title()[4..8].try_into().unwrap());
        let got_plain_ts = u64::from_le_bytes(sec_plain.title()[0x10..0x18].try_into().unwrap());
        let lo_intact = sec_lo.title().iter().all(|&b| b == 0x55);
        let lo7_intact = sec_lo7.title().iter().all(|&b| b == 0x66);
        let copy_a_ok = sec_36g_a.title()[0x100..] == sec_4g.title()[0x100..COPY_LEN / 2];
        let copy_b_ok = sec_36g_b.title()[..] == sec_4g.title()[COPY_LEN / 2..COPY_LEN];

        eprintln!(
            "PROBE 48GiB sparse | ts_bits={} | 7g_u32={got_7g_u32:#x} 7g_ts={got_7g_ts:#x} 15g_u64={got_15g_u64:#x} 15g_ts={got_15g_ts:#x} plain_u32={got_plain_u32:#x} plain_ts={got_plain_ts:#x} | copy_a={copy_a_ok} copy_b={copy_b_ok} | lo_intact={lo_intact} lo7_intact={lo7_intact}",
            gpu.timestamp_bits
        );

        view_unmapping(base + OFF_LO, SPARSE_PAGE);
        view_unmapping(base + OFF_LO_7G, SPARSE_PAGE);
        view_unmapping(base + OFF_4G, COPY_LEN);
        view_unmapping(base + OFF_7G, SPARSE_PAGE);
        view_unmapping(base + OFF_15G, SPARSE_PAGE);
        view_unmapping(base + OFF_36G, COPY_LEN);
        view_unmapping(plain_va, SPARSE_PAGE);
        freeing(base, 0);
        let _ = flush_binds(&gpu);
        unsafe { gpu.device.device_wait_idle() }?;
        drop((buf_4g, buf_7g, buf_15g, buf_36g, buf_plain));
        unsafe { VirtualFree(base as _, 0, MEM_RELEASE) };
        for h in [sec_lo.handle, sec_lo7.handle, sec_4g.handle, sec_7g.handle, sec_15g.handle, sec_36g_a.handle, sec_36g_b.handle, sec_plain.handle] {
            section_closed(h);
        }
        drop((sec_lo, sec_lo7, sec_4g, sec_7g, sec_15g, sec_36g_a, sec_36g_b, sec_plain));
        FORCE.with(|f| f.set(false));

        assert_eq!(got_7g_u32, 0x1357_9BDF, "4B vkCmdUpdateBuffer at 7.3GiB failed");
        assert_ne!(got_7g_ts, 0, "vkCmdCopyQueryPoolResults at 7.3GiB failed");
        assert_eq!(got_15g_u64, 0xDEAD_BEEF_CAFE_1234, "8B vkCmdUpdateBuffer at 15.2GiB failed");
        assert_ne!(got_15g_ts, 0, "vkCmdCopyQueryPoolResults at 15.2GiB failed");
        assert_eq!(got_plain_u32, 0xCAFE_BABE, "4B vkCmdUpdateBuffer on plain section failed");
        assert_ne!(got_plain_ts, 0, "vkCmdCopyQueryPoolResults on plain section failed");
        assert!(copy_a_ok && copy_b_ok, "256KiB cross-section vkCmdCopyBuffer 4GiB->36GiB failed");
        assert!(lo_intact && lo7_intact, "low-32-bit sentinel page corrupted!");
        Ok(())
    }

    #[test]
    fn sparse_bind_diag_and_queue_idle_lock_format_and_defaults() {
        assert!(queue_idle_lock_enabled());
        assert!(sparse_bind_diag());
        let (line, lost) = format_sparse_bind_error(
            "",
            ash::vk::Result::ERROR_UNKNOWN,
            2,
            17,
            1,
            2_500_000,
            Some(Err(ash::vk::Result::ERROR_DEVICE_LOST)),
        );
        assert!(lost);
        assert!(line.contains("ERROR_UNKNOWN"));
        assert!(line.contains("regions=2 pieces=17 waits=1"));
        assert!(line.contains("sem=err(ERROR_DEVICE_LOST) lost=true"));

        let (line2, lost2) = format_sparse_bind_error(
            "beside: ",
            ash::vk::Result::ERROR_UNKNOWN,
            1,
            4,
            0,
            500_000,
            Some(Ok(42)),
        );
        assert!(!lost2);
        assert!(line2.contains("beside: ERROR_UNKNOWN"));
        assert!(line2.contains("sem=ok(42) lost=false"));
    }
}
