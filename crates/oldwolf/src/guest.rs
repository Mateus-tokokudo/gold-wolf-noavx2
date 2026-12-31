use std::{
    collections::BTreeMap,
    ffi::c_void,
    path::Path,
    ptr::NonNull,
    sync::{
        Arc, Mutex, OnceLock, Weak,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

use anyhow::{Context, Result, anyhow, ensure};
use ash::vk;
use victory_hle::{
    HleExport, HleModule, HleResolver, HostPolicy,
    modules::xmem::{
        XMemAllocatePhysicalPages, XMemFreePhysicalPages, XMemMapPhysicalPages, XMemVirtualAlloc,
    },
    oldwolf_graphics::{self, MemoryEvent, MemoryServices},
};
use victory_loader::ImportResolver;
use victory_pe::{ImageInfo, ImportSymbol};
use windows_sys::Win32::System::{
    Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualFree},
    SystemInformation::{GetSystemInfo, SYSTEM_INFO},
};

use crate::{
    binding, direct,
    gpu::Gpu,
    memory::{Buffer, SectionRange},
    probe,
};

pub(crate) mod core_memory;
pub(crate) mod core_textures;
pub(crate) mod mapped;
pub(crate) mod page_story;
pub(crate) mod root_host;

const PAGE: usize = 64 * 1024;
const RESERVE_PAGES_64K: u32 = 0x2040_0000;
const IMPORT_CACHE_MAX_BYTES: usize = 512 << 20;
const IMPORT_CACHE_MAX_ENTRIES: usize = 4096;
const HOST_IMPORT_MAX_BYTES: usize = 256 << 20;
const HOST_IMPORT_MAX_ENTRIES: usize = 256;
const XMEM_IMPORT_CHUNK: u64 = 4 << 20;
const COMPACT_XMEM_CACHE_ENTRIES: usize = 512;
const COMPACT_XMEM_CACHE_BYTES: usize = 384 << 20;

pub(crate) fn compact_imports() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_COMPACT_GUEST_IMPORTS").is_some_and(|v| v == "1"))
}

pub(crate) const DLL: &str = "d3d12_xs.dll";
const VM_EXPORT: &str = "D3D12ConfigureVirtualMemoryX";

/// Deduplicate live XMem imports across cache evictions, purge dead-section
/// buffers from descriptor slots on `SectionClosed`, and bound host imports.
/// Set `OLDWOLF_RAM_IMPORT_CLEANUP=0` to revert to the legacy path.
pub(crate) fn import_cleanup_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("OLDWOLF_RAM_IMPORT_CLEANUP").is_none_or(|v| v != "0")
    })
}

static DEAD_SECTION_EPOCH: AtomicU64 = AtomicU64::new(0);
static MAPPING_EPOCH: AtomicU64 = AtomicU64::new(0);

/// The epoch in which each 64 KiB of title addresses changed last. The title
/// maps pages all through a frame, and after each time a recorder asks for
/// every descriptor and root address whether that was behind it: this answers
/// without a lock. Addresses 4 GiB apart share a number, so a newer one only
/// means that the maps have to be asked.
pub(crate) struct ChangedAt {
    blocks: [AtomicU64; Self::BLOCKS],
    /// The newest of each 256 of them, for long ranges.
    groups: [AtomicU64; Self::BLOCKS / Self::GROUP],
}

static CHANGED_AT: ChangedAt = ChangedAt::new();

impl ChangedAt {
    const BLOCKS: usize = 1 << 16;
    const GROUP: usize = 256;

    pub(crate) const fn new() -> Self {
        Self {
            blocks: [const { AtomicU64::new(0) }; Self::BLOCKS],
            groups: [const { AtomicU64::new(0) }; Self::BLOCKS / Self::GROUP],
        }
    }

    /// The first and the last block of a range, of 4 GiB at most.
    fn blocks(start: usize, end: usize) -> (usize, usize) {
        let first = start / PAGE;
        (first, ((end.max(start + 1) - 1) / PAGE).min(first + Self::BLOCKS - 1))
    }

    /// Goes before the epoch that `generation` is: who sees that one sees
    /// this. One writer at a time.
    pub(crate) fn note(&self, start: usize, end: usize, generation: u64) {
        let (first, last) = Self::blocks(start, end);
        for block in first..=last {
            self.blocks[block % Self::BLOCKS].store(generation, Ordering::Relaxed);
        }
        for group in first / Self::GROUP..=last / Self::GROUP {
            self.groups[group % self.groups.len()].store(generation, Ordering::Relaxed);
        }
    }

    /// Whether all of the range changed in `generation` or before it. No may
    /// be wrong.
    #[inline]
    pub(crate) fn before(&self, start: usize, end: usize, generation: u64) -> bool {
        let (mut block, last) = Self::blocks(start, end);
        while block <= last {
            let group = block.is_multiple_of(Self::GROUP) && block + Self::GROUP - 1 <= last;
            let newest = if group {
                &self.groups[block / Self::GROUP % self.groups.len()]
            } else {
                &self.blocks[block % Self::BLOCKS]
            };
            if newest.load(Ordering::Relaxed) > generation {
                return false;
            }
            block += if group { Self::GROUP } else { 1 };
        }
        true
    }
}

#[derive(Clone, Copy)]
pub(crate) struct AddressLease {
    start: u64,
    bytes: u64,
    generation: u64,
}

impl AddressLease {
    pub(crate) fn capture(start: u64, bytes: u64) -> Self {
        Self { start, bytes, generation: mapping_epoch() }
    }

    /// The mapping epoch it was captured in.
    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    pub(crate) fn unchanged_since(start: u64, bytes: u64, generation: u64) -> bool {
        Self { start, bytes, generation }.unchanged()
    }

    pub(crate) fn unchanged(self) -> bool {
        let Some(end) = self.start.checked_add(self.bytes) else { return false };
        let start = self.start as usize;
        let end = end as usize;
        if self.generation == mapping_epoch()
            || crate::live::on(crate::live::Id::Core2FastSlots) && CHANGED_AT.before(start, end, self.generation)
        {
            return true;
        }
        let state = BRIDGE.0.lock().unwrap_or_else(|e| e.into_inner());
        self.unchanged_in(&state.mapping_changes, start, end)
    }

    pub(crate) fn unchanged_subrange(self, offset: u64, bytes: u64) -> bool {
        if offset.checked_add(bytes).is_none_or(|end| end > self.bytes) {
            return false;
        }
        let Some(start) = self.start.checked_add(offset) else { return false };
        Self { start, bytes, generation: self.generation }.unchanged()
    }

    fn unchanged_in(self, changes: &BTreeMap<usize, (usize, u64)>, start: usize, end: usize) -> bool {
        !changes.range(..=start).next_back().is_some_and(|(_, &(stop, generation))|
            stop > start && generation > self.generation)
            && !changes.range(start..end).any(|(_, &(_, generation))| generation > self.generation)
    }
}

/// A live view a test maps itself, without the events of the title's XMem.
#[cfg(test)]
pub(crate) fn test_view(address: usize, size: usize, on: bool) {
    let mut state = BRIDGE.0.lock().unwrap_or_else(|e| e.into_inner());
    let section = usize::MAX - address;
    if on {
        let generation = u64::MAX - address as u64;
        state.sections.insert(section, (size as u64, generation, Arc::new(AtomicBool::new(true))));
        let window = Window { section, generation, offset: 0 };
        state.views.insert(address, View { window, end: address + size });
    } else {
        state.views.remove(&address);
        state.sections.remove(&section);
    }
}

#[cfg(test)]
pub(crate) fn advance_test_epoch() {
    MAPPING_EPOCH.fetch_add(1, Ordering::Release);
}

pub(crate) fn mapping_epoch() -> u64 {
    MAPPING_EPOCH.load(Ordering::Acquire)
}
static LIVE_QUEUES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[derive(Default)]
struct DeferredRetire {
    pending: Vec<Arc<Buffer>>,
    ready: Vec<Arc<Buffer>>,
}

static DEFERRED_RETIRE: Mutex<DeferredRetire> = Mutex::new(DeferredRetire {
    pending: Vec::new(),
    ready: Vec::new(),
});

/// Called by `NativeQueue::new` / `Drop` so buffer evictions defer `vkFreeMemory`
/// until after a completed GPU fence whenever a live queue exists.
pub(crate) fn note_queue_alive(alive: bool) {
    if alive {
        LIVE_QUEUES.fetch_add(1, Ordering::AcqRel);
    } else {
        let left = LIVE_QUEUES.fetch_sub(1, Ordering::AcqRel).saturating_sub(1);
        if left == 0 {
            let (a, b) = {
                let mut r = DEFERRED_RETIRE.lock().unwrap_or_else(|e| e.into_inner());
                (std::mem::take(&mut r.ready), std::mem::take(&mut r.pending))
            };
            drop(a);
            drop(b);
        }
    }
}

fn retire_buffers(buffers: Vec<Arc<Buffer>>) {
    if buffers.is_empty() {
        return;
    }
    // The cache owns only a lookup reference. Recorded commands, bound
    // descriptors and submitted batches keep their own references.
    if !compact_imports() && import_cleanup_on() && LIVE_QUEUES.load(Ordering::Acquire) > 0 {
        DEFERRED_RETIRE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pending
            .extend(buffers);
    } else {
        drop(buffers);
    }
}

/// Advances the two-stage post-fence retirement queue after `wait_for_fences`
/// completes: drops buffers that were already pending before the completed GPU
/// batch, and promotes newly retired buffers to drop after the next fence.
pub(crate) fn advance_fence_retire() {
    let to_drop = {
        let mut r = DEFERRED_RETIRE.lock().unwrap_or_else(|e| e.into_inner());
        let done = std::mem::take(&mut r.ready);
        r.ready = std::mem::take(&mut r.pending);
        done
    };
    drop(to_drop);
}

/// Monotonic counter incremented whenever an XMem section closes so the queue
/// can purge descriptor slots still holding dead-section host imports.
pub(crate) fn dead_section_epoch() -> u64 {
    DEAD_SECTION_EPOCH.load(Ordering::Acquire)
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
struct Window {
    section: usize,
    generation: u64,
    offset: u64,
}

impl Window {
    /// Unmapped 64 KiB-aligned gap in a partly committed XMem virtual range.
    const HOLE: Self = Self {
        section: 0,
        generation: 0,
        offset: 0,
    };
}

struct View {
    window: Window,
    end: usize,
}

struct CachedImport {
    buffer: Arc<Buffer>,
    bytes: usize,
    last_used: u64,
}

#[derive(Default)]
struct AddressSpace {
    mapping_changes: BTreeMap<usize, (usize, u64)>,
    sections: BTreeMap<usize, (u64, u64, Arc<AtomicBool>)>,
    // Section offsets observed committed by a successful XMem map. Closing
    // the section is the only event that can decommit these section pages.
    committed: BTreeMap<(u64, u64), u64>,
    views: BTreeMap<usize, View>,
    title_allocations: BTreeMap<usize, usize>,
    root_regions: BTreeMap<usize, (usize, GuestRangeKind)>,
    root_views: BTreeMap<usize, usize>,
    direct_xmem: BTreeMap<(usize, u64, u64), Arc<Buffer>>,
    direct_xmem_bytes: u64,
    direct_arena: Option<(usize, u64, Arc<Buffer>, AddressLease)>,
    write_combined: BTreeMap<usize, usize>,
    imports: BTreeMap<Import, CachedImport>,
    live_imports: BTreeMap<Import, Weak<Buffer>>,
    import_bytes: usize,
    import_tick: u64,
    generation: u64,
    watched_virtual: BTreeMap<usize, Vec<Weak<AtomicU64>>>,
    watched_mappings: BTreeMap<usize, Vec<Weak<AtomicU64>>>,
    watched_section: BTreeMap<(u64, usize), Vec<Weak<AtomicU64>>>,
}

#[derive(Clone, Copy, Ord, PartialOrd, Eq, PartialEq, Debug)]
struct Run {
    window: Window,
    size: usize,
}

#[derive(Clone, Ord, PartialOrd, Eq, PartialEq)]
enum ImportRuns {
    Single(Run),
    Multiple(Vec<Run>),
}

impl ImportRuns {
    fn as_slice(&self) -> &[Run] {
        match self {
            Self::Single(run) => std::slice::from_ref(run),
            Self::Multiple(runs) => runs,
        }
    }
}

#[derive(Clone, Ord, PartialOrd, Eq, PartialEq)]
struct Import {
    device: usize,
    runs: ImportRuns,
}

impl AddressSpace {
    fn mapping_replaced(&mut self, start: usize, size: usize) {
        let Some(end) = start.checked_add(size).filter(|_| size != 0) else { return };
        replace_root_region(&mut self.root_regions, start, end, None);
        // Nobody else changes the epoch: we are the bridge's.
        let generation = MAPPING_EPOCH.load(Ordering::Relaxed) + 1;
        CHANGED_AT.note(start, end, generation);
        MAPPING_EPOCH.fetch_add(1, Ordering::Release);
        let first = self.mapping_changes.range(..=start).next_back()
            .filter(|(_, (stop, _))| *stop > start).map_or(start, |(&at, _)| at);
        let changes: Vec<_> = self.mapping_changes.range(first..end).map(|(&at, &v)| (at, v)).collect();
        for (at, (stop, previous)) in changes {
            self.mapping_changes.remove(&at);
            if at < start {
                self.mapping_changes.insert(at, (start, previous));
            }
            if stop > end {
                self.mapping_changes.insert(end, (stop, previous));
            }
        }
        self.mapping_changes.insert(start, (end, generation));
        if self.direct_arena.as_ref().is_some_and(|(_, base, buffer, _)| {
            *base < end as u64 && (start as u64) < *base + buffer.size
        }) && let Some((_, _, buffer, _)) = self.direct_arena.take() {
            buffer.invalidate_import();
            DEAD_SECTION_EPOCH.fetch_add(1, Ordering::Release);
        }
        if !self.watched_mappings.is_empty() {
            // Coarse registration is only for remaps. CPU writes use the
            // page masks maintained by the write-watch groups.
            for (_, watches) in self.watched_mappings.range_mut(start / (64 << 10)..=(end - 1) / (64 << 10)) {
                watches.retain(|entry| {
                    if let Some(revision) = entry.upgrade() {
                        revision.fetch_add(1, Ordering::Release);
                        true
                    } else {
                        false
                    }
                });
            }
        }
    }

    fn direct_xmem_slot(
        &self, gpu: &Arc<Gpu>, address: u64, bytes: u64,
    ) -> Option<(Window, Arc<Buffer>, u64)> {
        let window = self.window(address.try_into().ok()?, bytes.try_into().ok()?)?;
        let device = Arc::as_ptr(gpu).addr();
        let (&(d, g, start), buffer) = self.direct_xmem.range(..=(device, window.generation, window.offset)).next_back()?;
        let relative = window.offset.checked_sub(start)?;
        (d == device && g == window.generation && relative.checked_add(bytes)? <= buffer.size
            && !buffer.is_dead()).then(|| (window, buffer.clone(), relative))
    }

    fn window(&self, address: usize, size: usize) -> Option<Window> {
        let (&start, view) = self.views.range(..=address).next_back()?;
        if size == 0 || address.checked_add(size)? > view.end {
            return None;
        }
        Some(Window {
            offset: view.window.offset + u64::try_from(address - start).ok()?,
            ..view.window
        })
    }

    /// Build contiguous section runs covering `[address, address + size)`,
    /// inserting demand-zero [`Window::HOLE`] runs for any unmapped XMem gaps.
    /// Fails if no mapped XMem page overlaps the range.
    fn runs_sparse(&self, address: usize, size: usize) -> Result<Vec<Run>> {
        ensure!(size > 0, "empty XMem range");
        let end = address
            .checked_add(size)
            .context("XMem address range overflow")?;
        let start_bound = match self.views.range(..=address).next_back() {
            Some((&start, view)) if view.end > address => std::ops::Bound::Included(start),
            _ => std::ops::Bound::Excluded(address),
        };
        let mut cursor = address;
        let mut runs = Vec::<Run>::new();
        let mut mapped = false;
        let push_hole = |runs: &mut Vec<Run>, gap: usize| {
            if let Some(prev) = runs.last_mut()
                && prev.window == Window::HOLE
            {
                prev.size += gap;
            } else {
                runs.push(Run {
                    window: Window::HOLE,
                    size: gap,
                });
            }
        };
        for (&start, view) in self
            .views
            .range((start_bound, std::ops::Bound::Excluded(end)))
        {
            if view.end <= cursor {
                continue;
            }
            if start > cursor {
                push_hole(&mut runs, start - cursor);
                cursor = start;
            }
            let window = Window {
                offset: view.window.offset + (cursor - start) as u64,
                ..view.window
            };
            let stop = view.end.min(end);
            let len = stop - cursor;
            if let Some(prev) = runs.last_mut()
                && prev.window.section == window.section
                && prev.window.generation == window.generation
                && prev.window.offset + prev.size as u64 == window.offset
            {
                prev.size += len;
            } else {
                runs.push(Run { window, size: len });
            }
            mapped = true;
            cursor = stop;
            if cursor >= end {
                break;
            }
        }
        ensure!(mapped, "unmapped XMem address {address:#x}");
        if cursor < end {
            push_hole(&mut runs, end - cursor);
        }
        Ok(runs)
    }

    fn note_committed(&mut self, generation: u64, mut start: u64, mut end: u64) {
        if let Some((&(_, first), &stop)) = self.committed.range((generation, 0)..=(generation, start)).next_back()
            && stop >= start
        {
            start = first;
        }
        // Only runs touching the new interval need merging.
        while let Some((&key, &stop)) = self.committed.range((generation, start)..=(generation, end)).next() {
            self.committed.remove(&key);
            end = end.max(stop);
        }
        self.committed.insert((generation, start), end);
    }

    fn compact_window(&self, run: Run, relative: usize) -> (usize, usize, Run) {
        let window = run.window;
        let end = window.offset + run.size as u64;
        let chunk_start = window.offset / XMEM_IMPORT_CHUNK * XMEM_IMPORT_CHUNK;
        if end > chunk_start + XMEM_IMPORT_CHUNK {
            return (relative, run.size, run);
        }
        let Some((&(_, committed_start), &committed_end)) =
            self.committed.range((window.generation, 0)..=(window.generation, window.offset)).next_back()
        else {
            return (relative, run.size, run);
        };
        if committed_end < end {
            return (relative, run.size, run);
        }
        let offset = chunk_start.max(committed_start);
        let size = (committed_end.min(chunk_start + XMEM_IMPORT_CHUNK) - offset) as usize;
        (
            relative + (window.offset - offset) as usize,
            size,
            Run { window: Window { offset, ..window }, size },
        )
    }

    fn import_plan(&self, address: usize, length: usize, compact: bool) -> Result<(usize, usize, ImportRuns)> {
        let end = address
            .checked_add(length)
            .context("XMem address range overflow")?;
        ensure!(length != 0, "empty XMem import");
        if !compact
            && let Some((&first, view)) = self.views.range(..=address).next_back()
            && address < view.end
            && end <= view.end
        {
            let size = view.end - first;
            return Ok((
                address - first,
                size,
                ImportRuns::Single(Run {
                    window: view.window,
                    size,
                }),
            ));
        }
        // A CPU view can span multiple section runs and/or unmapped XMem gaps.
        // Round only the edges that Windows must map at reservation granularity.
        let first = address / PAGE * PAGE;
        let last = end
            .checked_next_multiple_of(PAGE)
            .context("XMem import range overflow")?;
        let runs = self.runs_sparse(first, last - first)?;
        let relative = address - first;
        if let [run] = runs.as_slice() {
            let (relative, size, run) = if compact {
                self.compact_window(*run, relative)
            } else {
                (relative, last - first, *run)
            };
            Ok((relative, size, ImportRuns::Single(run)))
        } else {
            Ok((relative, last - first, ImportRuns::Multiple(runs)))
        }
    }

    fn invalidate(&mut self, address: usize, size: usize, writes_aliases: bool) {
        if let Some(last) = size
            .checked_sub(1)
            .and_then(|size| address.checked_add(size))
        {
            let invalidate = |entries: &mut Vec<Weak<AtomicU64>>| {
                entries.retain(|entry| {
                    let Some(value) = entry.upgrade() else {
                        return false;
                    };
                    value.fetch_add(1, Ordering::Release);
                    true
                });
            };
            for (_, watches) in self.watched_virtual.range_mut(address / PAGE..=last / PAGE) {
                invalidate(watches);
            }
            if writes_aliases && !self.watched_section.is_empty() {
                let mut cursor = address;
                while cursor <= last {
                    let Some((&base, view)) = self.views.range(..=cursor).next_back() else {
                        break;
                    };
                    if cursor >= view.end {
                        break;
                    }
                    let size = (last - cursor + 1).min(view.end - cursor);
                    let start = view.window.offset as usize + cursor - base;
                    let end = start + size - 1;
                    let generation = view.window.generation;
                    for (_, watches) in self
                        .watched_section
                        .range_mut((generation, start / PAGE)..=(generation, end / PAGE))
                    {
                        invalidate(watches);
                    }
                    let Some(next) = cursor.checked_add(size) else {
                        break;
                    };
                    cursor = next;
                }
            }
        }
    }
    fn evict_imports(&mut self) -> Vec<Arc<Buffer>> {
        let (max_entries, max_bytes) = if compact_imports() {
            (COMPACT_XMEM_CACHE_ENTRIES, COMPACT_XMEM_CACHE_BYTES)
        } else {
            (IMPORT_CACHE_MAX_ENTRIES, IMPORT_CACHE_MAX_BYTES)
        };
        if self.imports.len() <= max_entries && self.import_bytes <= max_bytes {
            return Vec::new();
        }
        let target_entries = max_entries * 3 / 4;
        let target_bytes = max_bytes * 3 / 4;
        let cleanup = import_cleanup_on();
        let mut candidates: Vec<(bool, u64, Import)> = self
            .imports
            .iter()
            .map(|(key, entry)| (Arc::strong_count(&entry.buffer) > 1, entry.last_used, key.clone()))
            .collect();
        // Prefer evicting idle (strong_count == 1) oldest entries first.
        candidates.sort_unstable_by_key(|&(busy, tick, _)| (busy, tick));
        let mut dropped = Vec::new();
        for (_, _, key) in candidates {
            if self.imports.len() <= target_entries && self.import_bytes <= target_bytes {
                break;
            }
            if let Some(entry) = self.imports.remove(&key) {
                self.import_bytes = self.import_bytes.saturating_sub(entry.bytes);
                if cleanup && Arc::strong_count(&entry.buffer) > 1 && !entry.buffer.is_dead() {
                    self.live_imports.insert(key, Arc::downgrade(&entry.buffer));
                }
                dropped.push(entry.buffer);
            }
        }
        if cleanup && self.live_imports.len() > 2048 && (!compact_imports() || self.import_tick.is_multiple_of(256)) {
            self.live_imports.retain(|_, w| w.strong_count() > 0);
        }
        dropped
    }
}

struct Bridge(Mutex<AddressSpace>);
static BRIDGE: Bridge = Bridge(Mutex::new(AddressSpace {
    mapping_changes: BTreeMap::new(),
    sections: BTreeMap::new(),
    committed: BTreeMap::new(),
    views: BTreeMap::new(),
    title_allocations: BTreeMap::new(),
    root_regions: BTreeMap::new(),
    root_views: BTreeMap::new(),
    direct_xmem: BTreeMap::new(),
    direct_xmem_bytes: 0,
    direct_arena: None,
    write_combined: BTreeMap::new(),
    imports: BTreeMap::new(),
    live_imports: BTreeMap::new(),
    import_bytes: 0,
    import_tick: 0,
    generation: 0,
    watched_virtual: BTreeMap::new(),
    watched_mappings: BTreeMap::new(),
    watched_section: BTreeMap::new(),
}));

pub(crate) fn mapped_section_budget_stats() -> (u64, u64) {
    let state = BRIDGE.0.lock().unwrap_or_else(|error| error.into_inner());
    let reserved = state.sections.values().map(|entry| entry.0).sum();
    let observed = state.committed.iter().map(|(&(_, start), &end)| end - start).sum();
    (reserved, observed)
}

pub(crate) fn watch_mapping_publication(address: u64, size: u64) -> Result<Arc<AtomicU64>> {
    let end = address.checked_add(size.checked_sub(1).context("empty observed range")?)
        .context("observed range overflows address space")?;
    let mut state = BRIDGE.0.lock().unwrap_or_else(|error| error.into_inner());
    let revision = Arc::new(AtomicU64::new(0));
    let watch = Arc::downgrade(&revision);
    for block in address as usize / (64 << 10)..=end as usize / (64 << 10) {
        let watches = state.watched_mappings.entry(block).or_default();
        watches.retain(|entry| entry.strong_count() != 0);
        watches.push(watch.clone());
    }
    Ok(revision)
}

pub(crate) fn watch_publication(address: u64, size: u64) -> Result<Arc<AtomicU64>> {
    let address = usize::try_from(address)?;
    let size = usize::try_from(size)?;
    let end = address
        .checked_add(size.checked_sub(1).context("empty observed range")?)
        .context("observed range overflows address space")?;
    let mut state = BRIDGE.0.lock().unwrap_or_else(|error| error.into_inner());
    let revision = Arc::new(AtomicU64::new(0));
    let watch = Arc::downgrade(&revision);
    let add = |entries: &mut Vec<Weak<AtomicU64>>| {
        entries.retain(|entry| entry.strong_count() != 0);
        entries.push(watch.clone());
    };
    for page in address / PAGE..=end / PAGE {
        add(state.watched_virtual.entry(page).or_default());
    }
    if let Ok(runs) = state.runs_sparse(address, size) {
        for Run { window, size } in runs {
            if window.section == 0 {
                continue;
            }
            let start = window.offset as usize;
            for page in start / PAGE..=(start + size - 1) / PAGE {
                add(state
                    .watched_section
                    .entry((window.generation, page))
                    .or_default());
            }
        }
    }
    Ok(revision)
}

pub(crate) fn host_mapping_event(event: MemoryEvent) {
    BRIDGE.event(event);
}

pub(crate) fn direct_write_observed(address: u64, size: u64) {
    if crate::live::on(crate::live::Id::TextureOwnWrites) {
        core_textures::host_write(address as usize, size as usize, None);
    }
    crate::copy_backing::write_watch::direct_write(address, size);
    BRIDGE.0.lock().unwrap_or_else(|p| p.into_inner()).invalidate(address as usize, size as usize, true);
    crate::direct::labels::note_write(address, size, "GPU in-place", None);
    crate::fence::memory_written(address as usize, size as usize);
}

pub(crate) fn host_write_observed(address: usize, size: usize) {
    crate::memory_trace::event("host-write-published", address as u64, size as u64, 0);
    BRIDGE.event(MemoryEvent::HostWriteComplete { address, size });
}

/// `host_write_observed` for many ranges at once: the same page-version
/// bumps, watch invalidations and fence wakes, under one bridge lock.
pub(crate) fn host_writes_observed(ranges: &[(u64, u64)]) {
    let sized = || ranges.iter().map(|&(first, end)| (first as usize, (end - first) as usize));
    for (address, size) in sized() {
        crate::memory_trace::event("host-write-published", address as u64, size as u64, 0);
        core_textures::host_write(address, size, None);
        crate::copy_backing::write_watch::event(MemoryEvent::HostWriteComplete { address, size });
    }
    {
        let mut state = BRIDGE.0.lock().unwrap_or_else(|p| p.into_inner());
        for (address, size) in sized() {
            state.invalidate(address, size, true);
        }
    }
    for (address, size) in sized() {
        crate::fence::memory_written(address, size);
    }
}

/// Work that writes these title ranges is on the queue (core 2): whatever is
/// made from them for later work has to be made again. The title sees
/// nothing of it yet, see [`gpu_writes_done`].
pub(crate) fn gpu_writes_queued(ranges: impl Iterator<Item = (u64, u64)> + Clone) {
    let mut any = false;
    for (address, size) in ranges.clone() {
        any = true;
        core_textures::host_write(address as usize, size as usize, None);
        crate::copy_backing::write_watch::direct_write(address, size);
    }
    if any {
        let mut state = BRIDGE.0.lock().unwrap_or_else(|p| p.into_inner());
        for (address, size) in ranges {
            state.invalidate(address as usize, size as usize, true);
        }
    }
}

/// As [`gpu_writes_queued`], for GPU commands (not virtual remaps): with
/// `GPU_WRITES_KEEP_OWN` it marks them with card cause so `HOT_VRAM_OWN` pages
/// remain in VRAM instead of stalling the order thread in host bring-back, and
/// batches write-watch invalidation under one registry lock.
pub(crate) fn gpu_writes_queued_from_card(ranges: impl Iterator<Item = (u64, u64)> + Clone) {
    if !crate::live::on(crate::live::Id::GpuWritesKeepOwn) {
        return gpu_writes_queued(ranges);
    }
    let mut any = false;
    for (address, size) in ranges.clone() {
        any = true;
        core_textures::gpu_write(address as usize, size as usize);
    }
    if any {
        crate::copy_backing::write_watch::direct_writes(ranges.clone());
        let mut state = BRIDGE.0.lock().unwrap_or_else(|p| p.into_inner());
        for (address, size) in ranges {
            state.invalidate(address as usize, size as usize, true);
        }
    }
}

/// The same work is finished: fences that live in this memory advance.
pub(crate) fn gpu_writes_done(ranges: impl Iterator<Item = (u64, u64)>) {
    for (address, size) in ranges {
        crate::direct::labels::note_write(address, size, "GPU in order", None);
        crate::fence::memory_written(address as usize, size as usize);
    }
}

impl Bridge {
    fn window(&self, address: usize, size: usize) -> Option<Window> {
        self.0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .window(address, size)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GuestRangeKind {
    /// Covered by live XMem GPU view(s) whose sections are still alive.
    LiveXMem,
    /// Overlaps an XMem view whose backing section was closed/retired.
    DeadXMem,
    /// Ordinary committed host memory (not an XMem GPU view).
    HostCommitted,
    HostReadOnly,
    PartialXMem,
    /// Unmapped, inaccessible, or invalid/overflowing address.
    Unmapped,
}

/// The live allocation that backs a raw title UAV without a logical D3D buffer.
pub(crate) fn root_allocation(address: u64) -> Option<(u64, u64, &'static str, u64, u64)> {
    let address = usize::try_from(address).ok()?;
    let state = BRIDGE.0.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((&base, view)) = state.views.range(..=address).next_back()
        && address < view.end
        && state.sections.get(&view.window.section).is_some_and(|(_, generation, alive)|
            *generation == view.window.generation && alive.load(Ordering::Acquire))
    {
        return Some((base as u64, (view.end - base) as u64, "xmem-view",
            view.window.generation, view.window.offset));
    }
    let (&base, &end) = state.title_allocations.range(..=address).next_back()?;
    (address < end).then_some((base as u64, (end - base) as u64, "title-allocation", 0, 0))
}

fn replace_root_region(
    regions: &mut BTreeMap<usize, (usize, GuestRangeKind)>,
    start: usize,
    end: usize,
    kind: Option<GuestRangeKind>,
) {
    if let Some((&base, &(stop, previous))) = regions.range(..start).next_back()
        && stop > start
    {
        regions.insert(base, (start, previous));
        if stop > end {
            regions.insert(end, (stop, previous));
        }
    }
    while let Some((&base, &(stop, previous))) = regions.range(start..end).next() {
        regions.remove(&base);
        if stop > end {
            regions.insert(end, (stop, previous));
        }
    }
    if let Some(kind) = kind {
        let start = if let Some((&base, &(stop, previous))) = regions.range(..start).next_back()
            && stop == start && previous == kind
        {
            regions.remove(&base);
            base
        } else {
            start
        };
        let end = if let Some(&(stop, next)) = regions.get(&end) && next == kind {
            regions.remove(&end);
            stop
        } else {
            end
        };
        regions.insert(start, (end, kind));
    }
}

fn insert_root_view(views: &mut BTreeMap<usize, usize>, mut start: usize, mut end: usize) {
    if let Some((&base, &stop)) = views.range(..=start).next_back() && stop >= start {
        start = base;
        end = end.max(stop);
    }
    while let Some((&base, &stop)) = views.range(start..=end).next() {
        views.remove(&base);
        end = end.max(stop);
    }
    views.insert(start, end);
}

fn host_protection(flags: u32) -> GuestRangeKind {
    use windows_sys::Win32::System::Memory::{
        PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY,
        PAGE_GUARD, PAGE_READONLY, PAGE_WRITECOPY,
    };
    if flags & PAGE_GUARD != 0 {
        return GuestRangeKind::Unmapped;
    }
    match flags & 0xff {
        PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY =>
            GuestRangeKind::HostCommitted,
        PAGE_READONLY | PAGE_EXECUTE_READ => GuestRangeKind::HostReadOnly,
        _ => GuestRangeKind::Unmapped,
    }
}

pub(crate) fn register_title_allocation(address: usize, size: usize, committed: bool) {
    if !crate::copy_backing::enabled() {
        return;
    }
    let mut state = BRIDGE.0.lock().unwrap_or_else(|e| e.into_inner());
    state.register_title_allocation(address, size, committed);
}

impl AddressSpace {
    fn register_title_allocation(&mut self, address: usize, size: usize, committed: bool) {
        let Some(end) = address.checked_add(size).filter(|_| size != 0) else { return };
        let address = address & !4095;
        let Some(end) = end.checked_next_multiple_of(4096) else { return };
        self.mapping_replaced(address, end - address);
        if !self.title_allocations.range(..=address).next_back().is_some_and(|(_, &last)| last >= end) {
            self.title_allocations.insert(address, end);
        }
        // Sample before write watch arms pages. Cache only the actual committed
        // Win32 region, so recommitting part of a reservation can't certify holes.
        if committed
            && let Some((start, stop, kind)) = query_root_region(address)
            && kind != GuestRangeKind::Unmapped
        {
            replace_root_region(&mut self.root_regions, start, stop.min(end), Some(kind));
        }
    }
}

fn query_root_region(address: usize) -> Option<(usize, usize, GuestRangeKind)> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut info = MEMORY_BASIC_INFORMATION::default();
    let timed = crate::copy_backing::timing::root_vq_start();
    let got = unsafe { VirtualQuery(address as *const c_void, &mut info, size_of_val(&info)) };
    crate::copy_backing::timing::root_vq_end(timed);
    let start = info.BaseAddress.addr();
    let stop = start.checked_add(info.RegionSize)?;
    if got == 0 || address < start || address >= stop || info.State != MEM_COMMIT {
        return None;
    }
    let kind = host_protection(info.Protect);
    Some((start, stop, kind))
}

/// The caller holds the title mapping lock. A tracked write-watch guard
/// preserves this underlying permission and will open on the first store.
pub(crate) fn known_host_write(address: u64, bytes: u64) -> bool {
    let Some(end) = address.checked_add(bytes).filter(|_| bytes != 0) else { return false };
    let state = BRIDGE.0.lock().unwrap_or_else(|e| e.into_inner());
    state.root_regions.range(..=address as usize).next_back()
        .is_some_and(|(_, &(stop, kind))| end <= stop as u64 && kind == GuestRangeKind::HostCommitted)
}

pub(crate) fn root_range_access(address: u64, bytes: u64, write: bool) -> bool {
    bytes != 0 && root_accessible_end(address, address.saturating_add(bytes), write)
        .is_some_and(|end| end - address == bytes)
}

/// End of the accessible prefix of a root range. The protection index
/// keeps its intervals current on allocation, remap, free and protection
/// events. A cold host address can issue one point query.
pub(crate) fn root_accessible_end(address: u64, limit: u64, write: bool) -> Option<u64> {
    let (address, limit) = (usize::try_from(address).ok()?, usize::try_from(limit).ok()?);
    if address == 0 || limit <= address {
        return None;
    }
    let mut state = BRIDGE.0.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, &stop)) = state.root_views.range(..=address).next_back()
        && stop > address
    {
        return Some(stop.min(limit) as u64);
    }
    let next_view = state.root_views.range(address..).next().map_or(usize::MAX, |(&base, _)| base);
    let usable = |kind| kind == GuestRangeKind::HostCommitted || (!write && kind == GuestRangeKind::HostReadOnly);
    if let Some((_, &(stop, kind))) = state.root_regions.range(..=address).next_back()
        && stop > address
    {
        return usable(kind).then_some(stop.min(next_view).min(limit) as u64);
    }
    let (_, stop, kind) = query_root_region(address)?;
    let stop = stop.min(next_view);
    let end = stop.min(limit);
    // A read-only run can be our own guard. Keep the temporary protection
    // out of the interval index, and confirm only with an existing mask.
    if kind == GuestRangeKind::HostReadOnly
        && crate::copy_backing::write_watch::protected_by_us(address as u64)
    {
        return (!write || crate::copy_backing::write_watch::owns_protection(address as u64, end as u64))
            .then_some(end as u64);
    }
    if let Some((_, &last)) = state.title_allocations.range(..=address).next_back()
        && last > address
    {
        replace_root_region(&mut state.root_regions, address & !4095, stop.min(last), Some(kind));
    }
    usable(kind).then_some(end as u64)
}

fn subtract_range(ranges: &mut BTreeMap<usize, usize>, start: usize, end: usize) {
    if let Some((&base, &stop)) = ranges.range(..start).next_back()
        && stop > start
    {
        ranges.insert(base, start);
        if stop > end {
            ranges.insert(end, stop);
        }
    }
    while let Some((&base, &stop)) = ranges.range(start..end).next() {
        ranges.remove(&base);
        if stop > end {
            ranges.insert(end, stop);
        }
    }
}

pub(crate) fn gpu_only_copy_range(address: u64, bytes: u64) -> bool {
    let state = BRIDGE.0.lock().unwrap_or_else(|e| e.into_inner());
    let address = address as usize;
    if !state.write_combined.range(..=address).next_back().is_some_and(|(_, &end)|
        address.checked_add(bytes as usize).is_some_and(|stop| stop <= end))
    {
        return false;
    }
    // Section aliasing still needs publication to propagate writes across
    // backings. Limit the shortcut to ordinary title-owned virtual memory.
    !state.views.range(..=address).next_back().is_some_and(|(_, view)| address < view.end)
        && state.views.range(address..address + bytes as usize).next().is_none()
}

/// Classifies a guest address range `[address, address + length)` against live
/// XMem views and committed host memory without creating any Vulkan import.
pub(crate) fn classify_guest_range(address: u64, length: u64) -> GuestRangeKind {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE, PAGE_EXECUTE_READWRITE,
        PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOACCESS, PAGE_READWRITE, PAGE_WRITECOPY,
        VirtualQuery,
    };
    let (Ok(address), Ok(length)) = (usize::try_from(address), usize::try_from(length)) else {
        return GuestRangeKind::Unmapped;
    };
    let Some(end) = address.checked_add(length).filter(|_| address != 0 && length != 0) else {
        return GuestRangeKind::Unmapped;
    };
    {
        let state = BRIDGE.0.lock().unwrap_or_else(|e| e.into_inner());
        let start = state.views.range(..=address).next_back()
            .filter(|(_, view)| view.end > address)
            .map_or(address, |(&start, _)| start);
        let mut cursor = address;
        let mut mapped = false;
        let mut gap = false;
        for (&start, view) in state.views.range(start..end) {
            mapped = true;
            gap |= start > cursor;
            let live = state.sections.get(&view.window.section).is_some_and(
                |(_, generation, alive)| *generation == view.window.generation
                    && alive.load(Ordering::Acquire),
            );
            if !live {
                return GuestRangeKind::DeadXMem;
            }
            cursor = view.end;
        }
        if mapped {
            return if gap || cursor < end {
                GuestRangeKind::PartialXMem
            } else {
                GuestRangeKind::LiveXMem
            };
        }
        if let Some((_, &(stop, kind))) = state.root_regions.range(..=address).next_back()
            && stop >= end
        {
            return kind;
        }
    }
    let mut cursor = address;
    let mut writable = true;
    while cursor < end {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: VirtualQuery inspects process virtual memory metadata only.
        let got = unsafe { VirtualQuery(cursor as *const c_void, &mut info, size_of_val(&info)) };
        let next = info.BaseAddress.addr().saturating_add(info.RegionSize);
        if got == 0 || next <= cursor || info.State != MEM_COMMIT || info.Protect == 0
            || info.Protect & (PAGE_NOACCESS | PAGE_GUARD | PAGE_EXECUTE) != 0
        {
            return GuestRangeKind::Unmapped;
        }
        writable = writable && (info.Protect
            & (PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY)
            != 0
            || (info.Protect == windows_sys::Win32::System::Memory::PAGE_READONLY
                && crate::copy_backing::write_watch::owns_protection(cursor as u64, next.min(end) as u64)));
        cursor = next;
    }
    if writable { GuestRangeKind::HostCommitted } else { GuestRangeKind::HostReadOnly }
}

pub(crate) fn trace_xmem_identity(address: u64, bytes: usize) -> Option<(u64, u64)> {
    let state = BRIDGE.0.try_lock().ok()?;
    let window = state.window(address.try_into().ok()?, bytes)?;
    let (_, generation, alive) = state.sections.get(&window.section)?;
    (*generation == window.generation && alive.load(Ordering::Acquire))
        .then_some((window.generation, window.offset))
}

/// A fully mapped XMem range's physical identity, guarded by its mapping lease.
pub(crate) fn label_section(address: u64, bytes: usize) -> Option<(u64, u64, AddressLease)> {
    let lease = AddressLease::capture(address, bytes as u64);
    let state = BRIDGE.0.lock().unwrap_or_else(|e| e.into_inner());
    let window = state.window(address as usize, bytes)?;
    state.sections.get(&window.section).filter(|(_, generation, alive)|
        *generation == window.generation && alive.load(Ordering::Acquire))?;
    Some((window.generation, window.offset, lease))
}

/// Physical identities for copy-backed hazard tracking. Generation zero
/// identifies ordinary virtual memory, for which no XMem alias is known.
pub(crate) fn copy_physical_spans(address: u64, length: u64) -> Vec<(u64, u64, u64)> {
    if mapped::on() {
        return mapped::spans(address, length);
    }
    let state = BRIDGE.0.lock().unwrap_or_else(|e| e.into_inner());
    let stop = address + length;
    if let Ok(runs) = state.runs_sparse(address as usize, length as usize) {
        let mut cursor = address;
        return runs.into_iter().map(|run| {
            let first = cursor;
            cursor += run.size as u64;
            if run.window == Window::HOLE {
                (0, first, cursor)
            } else {
                (run.window.generation, run.window.offset, run.window.offset + run.size as u64)
            }
        }).collect();
    }
    vec![(0, address, stop)]
}

/// True when two different title address ranges share bytes in the same
/// XMem section. A virtual-address overlap is handled separately.
pub(crate) fn physical_copy_overlap(src: u64, dst: u64, bytes: u64) -> bool {
    if mapped::on() {
        return mapped::share(src, dst, bytes);
    }
    let state = BRIDGE.0.lock().unwrap_or_else(|e| e.into_inner());
    let intersect = |base: u64| {
        let start = base as usize;
        let stop = start.saturating_add(bytes as usize);
        let first = state.views.range(..=start).next_back()
            .filter(|(_, view)| view.end > start).map_or(start, |(&at, _)| at);
        state.views.range(first..stop).filter_map(move |(&at, view)| {
            let begin = at.max(start);
            let end = view.end.min(stop);
            (end > begin).then(|| {
                let offset = view.window.offset + (begin - at) as u64;
                (view.window.generation, offset, offset + (end - begin) as u64)
            })
        })
    };
    intersect(src).any(|(id, left, right)| {
        intersect(dst).any(|(other, from, to)| id == other && left < to && from < right)
    })
}

#[derive(Debug)]
struct GuestBackingUnavailable;

impl std::fmt::Display for GuestBackingUnavailable {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        out.write_str("title copy backing unavailable")
    }
}

impl std::error::Error for GuestBackingUnavailable {}

pub(crate) fn recover_imports() -> bool {
    crate::copy_backing::enabled()
}

pub(crate) fn is_device_lost(error: &anyhow::Error) -> bool {
    error.chain().any(|e| e.downcast_ref::<vk::Result>() == Some(&vk::Result::ERROR_DEVICE_LOST))
}

pub(crate) fn copy_error(error: anyhow::Error) -> anyhow::Error {
    error.context(GuestBackingUnavailable)
}

pub(crate) fn can_recover_import(error: &anyhow::Error) -> bool {
    recover_imports()
        && error.is::<GuestBackingUnavailable>()
        && !is_device_lost(error)
        && (!crate::image_memory::scratch_budget() || !crate::copy_backing::allocation_error(error))
}

pub(crate) fn skip_failed_import<T>(result: Result<T>, label: &'static str) -> Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(error) if can_recover_import(&error) => {
            let n = crate::status::skip(&crate::status::SKIPPED_BACKING, label);
            if n <= 16 || n.is_power_of_two() {
                eprintln!("oldwolf guest backing work skipped | n={n} {label} | {error:#}");
            }
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

pub(crate) fn buffer_at(gpu: &Arc<Gpu>, address: u64, length: u64) -> Result<(Arc<Buffer>, u64)> {
    buffer_at_for(gpu, address, length, "resource buffer")
}

pub(crate) fn buffer_at_for(gpu: &Arc<Gpu>, address: u64, length: u64, owner: &'static str) -> Result<(Arc<Buffer>, u64)> {
    if let Some(binding) = core_memory::resolve(gpu, address, length) {
        return Ok(binding);
    }
    if crate::copy_backing::enabled() {
        if let Some(binding) = arena_backing(gpu, address, length) {
            return Ok(binding);
        }
        crate::copy_backing::resolve(gpu, address, length).context(GuestBackingUnavailable)
    } else {
        import_buffer(gpu, address, length, owner)
    }
}


pub(crate) fn arena_backing(gpu: &Arc<Gpu>, address: u64, bytes: u64) -> Option<(Arc<Buffer>, u64)> {
    if !direct_arena_enabled() {
        return None;
    }
    let (buffer, offset, lease) = {
        let state = BRIDGE.0.lock().unwrap_or_else(|p| p.into_inner());
        let (device, base, buffer, lease) = state.direct_arena.as_ref()?;
        let offset = address.checked_sub(*base)?;
        if *device != Arc::as_ptr(gpu).addr() || offset.checked_add(bytes)? > buffer.size {
            return None;
        }
        (buffer.clone(), offset, *lease)
    };
    (!buffer.is_dead() && lease.unchanged()).then_some((buffer, offset))
}

pub(crate) fn direct_arena_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    crate::copy_backing::enabled() && *ENABLED.get_or_init(|| {
        std::env::var_os("OLDWOLF_DIRECT_TITLE_ARENA").is_none_or(|v| v != "0")
    })
}

pub(crate) fn register_direct_arena(gpu: &Arc<Gpu>, address: u64, bytes: u64) {
    // The 174 MiB address buffer is the repeated full baseline in the log.
    if !direct_arena_enabled() || bytes != 182_452_224 {
        return;
    }
    let _mappings = oldwolf_graphics::lock_title_memory();
    let result = (|| -> Result<()> {
        let mut state = BRIDGE.0.lock().unwrap_or_else(|p| p.into_inner());
        if state.direct_arena.as_ref().is_some_and(|(_, _, buffer, _)| !buffer.is_dead()) {
            return Ok(());
        }
        let runs = state.runs_sparse(address.try_into()?, bytes.try_into()?)?;
        ensure!(runs.iter().all(|run| run.window != Window::HOLE), "title arena has unmapped XMem pages");
        let sections = runs.iter().map(|run| SectionRange {
            handle: run.window.section, offset: run.window.offset, size: run.size,
        }).collect::<Vec<_>>();
        let mut buffer = Buffer::from_direct_xmem(gpu, bytes, &sections)?;
        let alive = runs.iter().filter_map(|run| state.sections.get(&run.window.section)
            .map(|(_, _, alive)| alive.clone())).collect();
        buffer.set_section_alive(alive);
        buffer.direct_guest = Some(address);
        buffer.note_title_import(if sections.len() == 1 { 1 } else { 2 }, address as usize, bytes as usize, "direct-title-arena");
        state.direct_arena = Some((Arc::as_ptr(gpu).addr(), address, Arc::new(buffer), AddressLease::capture(address, bytes)));
        eprintln!("oldwolf direct title arena | guest={address:#x} bytes={bytes} section_runs={}", sections.len());
        Ok(())
    })();
    if let Err(error) = result {
        eprintln!("oldwolf direct title arena unavailable | guest={address:#x} bytes={bytes} {error:#}");
    }
}

fn import_buffer(gpu: &Arc<Gpu>, address: u64, length: u64, owner: &'static str) -> Result<(Arc<Buffer>, u64)> {
    let address = usize::try_from(address)?;
    let length = usize::try_from(length)?;
    ensure!(length != 0, "empty guest range");
    let end = address.checked_add(length).context("guest range overflow")?;
    let state = BRIDGE.0.lock().unwrap_or_else(|e| e.into_inner());
    let overlaps_xmem = state
        .views
        .range(..end)
        .next_back()
        .is_some_and(|(_, view)| view.end > address);
    if !overlaps_xmem {
        drop(state);
        return host_buffer_at(gpu, address, length, owner);
    }
    let compact = compact_imports();
    let import = xmem_buffer_at(gpu, state, address, length, compact, owner);
    if compact && let Err(compact_error) = import {
        // Some drivers reject a wider host import. Preserve the title's
        // mapping and try its original view before failing the command.
        let state = BRIDGE.0.lock().unwrap_or_else(|e| e.into_inner());
        return xmem_buffer_at(gpu, state, address, length, false, owner)
            .with_context(|| format!("compact XMem import failed: {compact_error:#}"));
    }
    import
}

// The GPU gets an independent mapping of the same physical section bytes.
fn import_direct_xmem(gpu: &Arc<Gpu>, address: u64, bytes: u64) -> Result<(Window, Arc<Buffer>, u64)> {
    let mut state = BRIDGE.0.lock().unwrap_or_else(|p| p.into_inner());
    let at = usize::try_from(address)?;
    let len = usize::try_from(bytes)?;
    if let Some(binding) = state.direct_xmem_slot(gpu, address, bytes) {
        return Ok(binding);
    }
    let window = state.window(at, len).context("raw XMem root crosses a view")?;
    let (section_size, generation, alive) = state.sections.get(&window.section).context("raw XMem section closed")?;
    let (section_size, generation, alive) = (*section_size, *generation, alive.clone());
    let device = Arc::as_ptr(gpu).addr();
    let end = window.offset.checked_add(bytes).context("raw XMem range overflow")?;
    let first = window.offset / PAGE as u64 * PAGE as u64;
    let last = end.checked_next_multiple_of(PAGE as u64).context("raw XMem page overflow")?;
    let (_, &committed_end) = state.committed.range((generation, 0)..=(generation, first))
        .next_back().context("raw XMem physical pages are uncommitted")?;
    ensure!(last <= committed_end.min(section_size), "raw XMem span crosses uncommitted pages");
    let next = state.direct_xmem.range((device, generation, first + 1)..=(device, generation, u64::MAX))
        .next().map_or(u64::MAX, |(&(_, _, start), _)| start);
    // Limit pinning on scattered sections. Select only already committed pages
    // in the physical run. A later larger span may need an overlapping import.
    let stop = if root_host::minimal_xmem_imports() {
        last
    } else {
        (first + (4 * PAGE) as u64).min(next).min(committed_end).min(section_size).max(last)
    };
    const MAX_BYTES: u64 = 512 << 20;
    const MAX_WINDOWS: usize = 2048;
    while state.direct_xmem_bytes + stop - first > MAX_BYTES || state.direct_xmem.len() >= MAX_WINDOWS {
        let key = state.direct_xmem.iter().find_map(|(&key, buffer)|
            (Arc::strong_count(buffer) == 1).then_some(key))
            .context("all direct XMem windows are held by recorded work")?;
        if let Some(buffer) = state.direct_xmem.remove(&key) {
            state.direct_xmem_bytes -= buffer.size;
        }
    }
    let open = |end: u64| {
        Buffer::from_direct_xmem(gpu, end - first, &[SectionRange {
            handle: window.section, offset: first, size: (end - first) as usize,
        }])
    };
    let mut buffer = if stop > last { open(stop).or_else(|_| open(last))? } else { open(last)? };
    buffer.set_section_alive(vec![alive]);
    buffer.note_title_import(1, at, len, "raw-root-xmem-direct");
    let total = state.direct_xmem.len() + 1;
    static IMPORTS: AtomicU64 = AtomicU64::new(0);
    let count = IMPORTS.fetch_add(1, Ordering::Relaxed) + 1;
    if count <= 16 || count.is_power_of_two() {
        let physical = window.offset;
        let bda = buffer.address + physical - first;
        eprintln!("oldwolf raw XMem import | n={count} guest={address:#x}+{bytes:#x} section={generation} offset={first:#x} bytes={} live={total} root_physical={physical:#x} root_bda={bda:#x}",
            buffer.size);
    }
    let buffer = Arc::new(buffer);
    state.direct_xmem_bytes += buffer.size;
    if let Some(old) = state.direct_xmem.insert((device, generation, first), buffer.clone()) {
        state.direct_xmem_bytes -= old.size;
    }
    Ok((window, buffer, window.offset - first))
}

fn xmem_buffer_at(
    gpu: &Arc<Gpu>,
    mut state: std::sync::MutexGuard<'_, AddressSpace>,
    address: usize,
    length: usize,
    compact: bool,
    owner: &'static str,
) -> Result<(Arc<Buffer>, u64)> {
    let (relative, size, runs) = state.import_plan(address, length, compact).with_context(|| {
        let near = state.views.range(..=address.saturating_add(length)).next_back();
        format!(
            "guest range {address:#x}+{length:#x} (nearest view {:x?})",
            near.map(|(start, view)| (*start, view.end))
        )
    })?;
    let key = Import {
        device: Arc::as_ptr(gpu).addr(),
        runs,
    };
    if let Some(entry) = state.imports.get_mut(&key) {
        let buffer = entry.buffer.clone();
        state.import_tick += 1;
        let tick = state.import_tick;
        state.imports.get_mut(&key).unwrap().last_used = tick;
        return Ok((buffer, relative as u64));
    }
    if import_cleanup_on()
        && let Some(buffer) = state.live_imports.get(&key).and_then(Weak::upgrade)
    {
        if !buffer.is_dead() {
            state.live_imports.remove(&key);
            state.import_tick += 1;
            let tick = state.import_tick;
            state.import_bytes += size;
            state.imports.insert(
                key,
                CachedImport {
                    buffer: buffer.clone(),
                    bytes: size,
                    last_used: tick,
                },
            );
            let evicted = state.evict_imports();
            drop(state);
            retire_buffers(evicted);
            return Ok((buffer, relative as u64));
        }
        state.live_imports.remove(&key);
    }
    let mut alive_flags: Vec<Arc<AtomicBool>> = Vec::new();
    let windows: Vec<_> = key
        .runs
        .as_slice()
        .iter()
        .map(|run| {
            if run.window.section != 0
                && let Some((_, _, alive)) = state.sections.get(&run.window.section)
                && !alive_flags.iter().any(|a| Arc::ptr_eq(a, alive))
            {
                alive_flags.push(alive.clone());
            }
            SectionRange {
                handle: run.window.section,
                offset: run.window.offset,
                size: run.size,
            }
        })
        .collect();
    let started = std::time::Instant::now();
    let mut raw_buffer = Buffer::from_title_ranges(
        gpu,
        size as u64,
        vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | vk::BufferUsageFlags::UNIFORM_BUFFER,
        &windows,
    )
    .with_context(|| {
        format!(
            "bind guest range {address:#x}+{length:#x} from {} XMem runs",
            windows.len()
        )
    })?;
    raw_buffer.note_title_import(if windows.len() == 1 { 1 } else { 2 }, address, length, owner);
    if import_cleanup_on() && !alive_flags.is_empty() {
        raw_buffer.set_section_alive(alive_flags);
    }
    let buffer = Arc::new(raw_buffer);
    state.import_tick += 1;
    let tick = state.import_tick;
    state.import_bytes += size;
    if let Some(prev) = state.imports.insert(
        key,
        CachedImport {
            buffer: buffer.clone(),
            bytes: size,
            last_used: tick,
        },
    ) {
        state.import_bytes = state.import_bytes.saturating_sub(prev.bytes);
    }
    let evicted = state.evict_imports();
    drop(state);
    retire_buffers(evicted);
    if windows.len() > 1 {
        let holes = windows.iter().filter(|w| w.handle == 0).count();
        static STITCHED: AtomicU64 = AtomicU64::new(0);
        let n = STITCHED.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 16 || n.is_power_of_two() {
            println!(
                "oldwolf stitched XMem import | n={n} guest={address:#x} bytes={size} runs={} holes={holes} copies=0 wall-ms={:.3}",
                windows.len(),
                started.elapsed().as_secs_f64() * 1000.0
            );
        }
    }
    Ok((buffer, relative as u64))
}

#[derive(Default)]
struct HostImportCache {
    entries: BTreeMap<(usize, usize, usize), CachedImport>,
    live: BTreeMap<(usize, usize, usize), Weak<Buffer>>,
    bytes: usize,
    tick: u64,
}

impl HostImportCache {
    fn evict(&mut self) -> Vec<Arc<Buffer>> {
        if !import_cleanup_on()
            || (self.entries.len() <= HOST_IMPORT_MAX_ENTRIES
                && self.bytes <= HOST_IMPORT_MAX_BYTES)
        {
            return Vec::new();
        }
        let target_entries = HOST_IMPORT_MAX_ENTRIES * 3 / 4;
        let target_bytes = HOST_IMPORT_MAX_BYTES * 3 / 4;
        let mut candidates: Vec<(bool, u64, (usize, usize, usize))> = self
            .entries
            .iter()
            .map(|(&k, e)| (Arc::strong_count(&e.buffer) > 1, e.last_used, k))
            .collect();
        candidates.sort_unstable_by_key(|&(busy, tick, _)| (busy, tick));
        let mut dropped = Vec::new();
        for (_, _, k) in candidates {
            if self.entries.len() <= target_entries && self.bytes <= target_bytes {
                break;
            }
            if let Some(entry) = self.entries.remove(&k) {
                self.bytes = self.bytes.saturating_sub(entry.bytes);
                if Arc::strong_count(&entry.buffer) > 1 {
                    self.live.insert(k, Arc::downgrade(&entry.buffer));
                }
                dropped.push(entry.buffer);
            }
        }
        if self.live.len() > 1024 {
            self.live.retain(|_, w| w.strong_count() > 0);
        }
        dropped
    }
}

fn host_lifetime_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_RETIRE_FREED_HOST_IMPORTS").is_none_or(|v| v != "0"))
}

fn reservation_bytes(address: usize) -> usize {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut end = address;
    loop {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        let got = unsafe { VirtualQuery(end as *const c_void, &mut info, size_of_val(&info)) };
        let next = info.BaseAddress.addr().saturating_add(info.RegionSize);
        if got == 0 || info.AllocationBase.addr() != address || next <= end {
            return end - address;
        }
        end = next;
    }
}

fn invalidate_host_imports(start: usize, size: usize) {
    let _creation = compact_imports().then(|| HOST_IMPORT_BUILD.lock().unwrap_or_else(|e| e.into_inner()));
    let end = start.saturating_add(size);
    let mut cache = HOST_IMPORTS.lock().unwrap_or_else(|e| e.into_inner());
    let overlaps = |at: usize, len: usize| size != 0 && at < end && start < at.saturating_add(len);
    let affected: Vec<_> = cache.entries.keys().copied()
        .filter(|&(_, at, len)| overlaps(at, len)).collect();
    let mut dropped = Vec::new();
    for key in affected {
        if let Some(entry) = cache.entries.remove(&key) {
            entry.buffer.invalidate_import();
            cache.bytes -= entry.bytes;
            dropped.push(entry.buffer);
        }
    }
    cache.live.retain(|&(_, at, len), backing| {
        if !overlaps(at, len) { return true; }
        if let Some(buffer) = backing.upgrade() {
            buffer.invalidate_import();
            dropped.push(buffer);
        }
        false
    });
    drop(cache);
    drop(dropped);
}

// Serialize creation with eviction and free on the compact path.
static HOST_IMPORT_BUILD: Mutex<()> = Mutex::new(());

static HOST_IMPORTS: Mutex<HostImportCache> = Mutex::new(HostImportCache {
    entries: BTreeMap::new(),
    live: BTreeMap::new(),
    bytes: 0,
    tick: 0,
});

/// Releases cached ordinary-host imports overlapping `[start, start + len)` if
/// no external holder (descriptor slot or active batch) still references them.
/// Returns `true` when it is safe to `VirtualFree` the host range.
pub(crate) fn try_release_host_range(start: usize, len: usize) -> bool {
    let _creation = compact_imports().then(|| HOST_IMPORT_BUILD.lock().unwrap_or_else(|e| e.into_inner()));
    let Some(end) = start.checked_add(len) else {
        return false;
    };
    let dropped = {
        let mut cache = HOST_IMPORTS.lock().unwrap_or_else(|e| e.into_inner());
        let overlaps = |s: usize, sz: usize| s < end && s.saturating_add(sz) > start;
        let busy_live = cache
            .live
            .iter()
            .any(|(&(_, s, sz), w)| overlaps(s, sz) && w.strong_count() > 0);
        if busy_live {
            return false;
        }
        let matching: Vec<(usize, usize, usize)> = cache
            .entries
            .keys()
            .copied()
            .filter(|&(_, s, sz)| overlaps(s, sz))
            .collect();
        if matching
            .iter()
            .any(|k| cache.entries.get(k).is_some_and(|e| Arc::strong_count(&e.buffer) > 1))
        {
            return false;
        }
        let mut dropped = Vec::with_capacity(matching.len());
        for k in matching {
            if let Some(entry) = cache.entries.remove(&k) {
                cache.bytes = cache.bytes.saturating_sub(entry.bytes);
                dropped.push(entry.buffer);
            }
        }
        cache.live.retain(|&(_, s, sz), w| !overlaps(s, sz) && w.strong_count() > 0);
        dropped
    };
    drop(dropped);
    true
}

/// Owners in the deferred queue, and the subset with no other strong owner.
/// The latter can actually be freed when the queue releases them.
pub(crate) fn deferred_stats() -> (usize, u64, usize, u64) {
    let retire = DEFERRED_RETIRE.lock().unwrap_or_else(|e| e.into_inner());
    let mut unique = BTreeMap::<usize, (&Arc<Buffer>, usize)>::new();
    for buffer in retire.pending.iter().chain(&retire.ready) {
        unique.entry(Arc::as_ptr(buffer).addr()).or_insert((buffer, 0)).1 += 1;
    }
    let mut all_bytes = 0;
    let mut exclusive = (0, 0);
    for &(buffer, refs) in unique.values() {
        all_bytes += buffer.size;
        if Arc::strong_count(buffer) == refs {
            exclusive.0 += 1;
            exclusive.1 += buffer.size;
        }
    }
    (unique.len(), all_bytes, exclusive.0, exclusive.1)
}

/// Returns (xmem_entries, xmem_bytes, host_entries, host_bytes) for RAM diagnostics.
pub(crate) fn import_stats() -> (usize, usize, usize, usize) {
    let (xe, xb) = {
        let s = BRIDGE.0.lock().unwrap_or_else(|e| e.into_inner());
        (s.imports.len(), s.import_bytes)
    };
    let (he, hb) = {
        let h = HOST_IMPORTS.lock().unwrap_or_else(|e| e.into_inner());
        (h.entries.len(), h.bytes)
    };
    (xe, xb, he, hb)
}

/// A GPU range in the title's ordinary committed memory (not an XMem view,
/// e.g. +0xda1f6f030 at the intro): the 2 MiB chunks holding it are
/// imported in place, cached with bounded LRU eviction when cleanup is enabled.
fn host_buffer_at(gpu: &Arc<Gpu>, address: usize, length: usize, owner: &'static str) -> Result<(Arc<Buffer>, u64)> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery,
    };
    const CHUNK: usize = 2 << 20;
    let end = address.checked_add(length).context("guest range overflow")?;
    let device = Arc::as_ptr(gpu).addr();
    // An import that holds the range already: no question to the kernel
    // (VirtualQuery each call was 96 % of the menu's time, 3 fps). Imports
    // start at or below the address; the nearest few are looked at.
    {
        let mut imports = HOST_IMPORTS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((key, buffer)) = imports
            .entries
            .range((device, 0, 0)..=(device, address, usize::MAX))
            .rev()
            .take(8)
            .find(|&(&(_, start, size), _)| end <= start + size)
            .map(|(&k, e)| (k, e.buffer.clone()))
        {
            imports.tick += 1;
            let tick = imports.tick;
            if let Some(e) = imports.entries.get_mut(&key) {
                e.last_used = tick;
            }
            return Ok((buffer, (address - key.1) as u64));
        }
    }
    let readable = |i: &MEMORY_BASIC_INFORMATION| {
        i.State == MEM_COMMIT
            && i.Protect != 0
            && (i.Protect & (PAGE_NOACCESS | PAGE_GUARD)) == 0
    };
    let mut info = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: a query of the title's address space.
    let got = unsafe { VirtualQuery(address as *const c_void, &mut info, size_of_val(&info)) };
    ensure!(
        got != 0 && readable(&info),
        "guest range {address:#x}+{length:#x} is neither an XMem view nor committed memory"
    );
    let region_start = info.BaseAddress.addr();
    let mut region_end = region_start.saturating_add(info.RegionSize);
    while region_end < end {
        let mut next = MEMORY_BASIC_INFORMATION::default();
        let got = unsafe { VirtualQuery(region_end as *const c_void, &mut next, size_of_val(&next)) };
        if got == 0 || !readable(&next) {
            break;
        }
        let next_end = next.BaseAddress.addr().saturating_add(next.RegionSize);
        if next_end <= region_end {
            break;
        }
        region_end = next_end;
    }
    ensure!(
        end <= region_end,
        "guest range {address:#x}+{length:#x} crosses committed region end {region_end:#x}"
    );
    let start = (address / CHUNK * CHUNK).max(region_start);
    let stop = end.next_multiple_of(CHUNK).min(region_end);
    let bytes = stop - start;
    let key = (device, start, bytes);
    let _creation = compact_imports().then(|| HOST_IMPORT_BUILD.lock().unwrap_or_else(|e| e.into_inner()));
    {
        let mut imports = HOST_IMPORTS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = imports.entries.get_mut(&key) {
            let buffer = entry.buffer.clone();
            imports.tick += 1;
            let tick = imports.tick;
            imports.entries.get_mut(&key).unwrap().last_used = tick;
            return Ok((buffer, (address - start) as u64));
        }
        if import_cleanup_on()
            && let Some(buffer) = imports.live.get(&key).and_then(Weak::upgrade)
        {
            imports.live.remove(&key);
            imports.tick += 1;
            let tick = imports.tick;
            imports.bytes += bytes;
            imports.entries.insert(
                key,
                CachedImport {
                    buffer: buffer.clone(),
                    bytes,
                    last_used: tick,
                },
            );
            let evicted = imports.evict();
            drop(imports);
            retire_buffers(evicted);
            return Ok((buffer, (address - start) as u64));
        }
    }
    let mut buffer = Buffer::from_title_host(
            gpu,
            start,
            bytes as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER
                | vk::BufferUsageFlags::INDEX_BUFFER
                | vk::BufferUsageFlags::INDIRECT_BUFFER
                | vk::BufferUsageFlags::UNIFORM_BUFFER,
        )
        .with_context(|| format!("import title memory {start:#x}..{stop:#x} for {address:#x}+{length:#x}"))?;
    buffer.note_title_import(0, start, length, owner);
    let buffer = Arc::new(buffer);
    let evicted = {
        let mut imports = HOST_IMPORTS.lock().unwrap_or_else(|e| e.into_inner());
        imports.tick += 1;
        let tick = imports.tick;
        imports.bytes += bytes;
        if let Some(prev) = imports.entries.insert(
            key,
            CachedImport {
                buffer: buffer.clone(),
                bytes,
                last_used: tick,
            },
        ) {
            imports.bytes = imports.bytes.saturating_sub(prev.bytes);
        }
        imports.evict()
    };
    retire_buffers(evicted);
    Ok((buffer, (address - start) as u64))
}

impl MemoryServices for Bridge {
    fn event(&self, event: MemoryEvent) {
        use MemoryEvent::*;
        match event {
            SectionOpened { handle, size, committed } => core_memory::section_opened(handle, size, committed),
            SectionClosed { handle } => core_memory::section_closed(handle),
            ViewMapped { address, size, section, offset } => core_memory::view_mapped(address, size, section, offset),
            ViewUnmapping { address, size } => {
                core_textures::unmanaged(address, size);
                core_memory::view_unmapping(address, size);
            }
            Reserved { address, size } => core_memory::reserved(address, size),
            Placed { address, size } => core_memory::placed(address, size),
            Freeing { address, size } => {
                core_textures::unmanaged(address, size);
                core_memory::freeing(address, size);
            }
            Protected { address, size, .. } => core_textures::unmanaged(address, size),
            HostWriteBegin { address, size } | HostWriteComplete { address, size } => core_textures::host_write(address, size, None),
            HostWriteScoped { address, size, begin } => core_textures::host_write(address, size, Some(begin)),
            _ => {}
        }
        crate::copy_backing::write_watch::event(event);
        let mut retired = Vec::new();
        let mut state = self.0.lock().unwrap_or_else(|p| p.into_inner());
        match event {
            Allocated { address, size, committed, flags } => {
                crate::memory_census::record(address, crate::memory_census::Owner::Title);
                if crate::copy_backing::enabled() {
                    state.register_title_allocation(address, size, committed);
                    if let Some(end) = address.checked_add(size).filter(|_| size != 0) {
                        subtract_range(&mut state.write_combined, address, end);
                        if committed && flags & 0x600 != 0 {
                            state.write_combined.insert(address, end);
                        }
                    }
                }
            }
            SectionOpened { handle, size, .. } => {
                state.generation += 1;
                let generation = state.generation;
                state
                    .sections
                    .insert(handle, (size, generation, Arc::new(AtomicBool::new(true))));
            }
            SectionClosed { handle } => {
                if let Some((_, generation, alive)) = state.sections.remove(&handle) {
                    alive.store(false, Ordering::Release);
                    if root_host::direct_xmem() {
                        let mut retired_bytes = 0;
                        state.direct_xmem.retain(|&(_, g, _), buffer| {
                            if g == generation {
                                retired_bytes += buffer.size;
                            }
                            g != generation
                        });
                        state.direct_xmem_bytes -= retired_bytes;
                    }
                    if compact_imports() || root_host::direct_xmem() {
                        state.committed.retain(|&(id, _), _| id != generation);
                    }
                    DEAD_SECTION_EPOCH.fetch_add(1, Ordering::Release);
                    MAPPING_EPOCH.fetch_add(1, Ordering::Release);
                    let stale: Vec<Import> = state
                        .imports
                        .keys()
                        .filter(|key| {
                            key.runs
                                .as_slice()
                                .iter()
                                .any(|run| run.window.generation == generation)
                        })
                        .cloned()
                        .collect();
                    for key in stale {
                        if let Some(entry) = state.imports.remove(&key) {
                            state.import_bytes = state.import_bytes.saturating_sub(entry.bytes);
                            retired.push(entry.buffer);
                        }
                    }
                    state.live_imports.retain(|key, w| {
                        w.strong_count() > 0
                            && !key
                                .runs
                                .as_slice()
                                .iter()
                                .any(|run| run.window.generation == generation)
                    });
                    state.watched_section.retain(|&(id, _), watches| {
                        if id != generation {
                            return true;
                        }
                        for watch in watches.iter().filter_map(Weak::upgrade) {
                            watch.fetch_add(1, Ordering::Release);
                        }
                        false
                    });
                }
                let gone: Vec<_> = state.views.iter().filter_map(|(&at, view)|
                    (view.window.section == handle).then_some((at, view.end - at))).collect();
                for (at, len) in gone {
                    mapped::unmap(at);
                    state.mapping_replaced(at, len);
                    state.invalidate(at, len, false);
                    state.views.remove(&at);
                    subtract_range(&mut state.root_views, at, at + len);
                }
            }
            ViewMapped {
                address,
                size,
                section,
                offset,
            } => {
                if let Some(&(section_size, generation, _)) = state.sections.get(&section)
                    && offset
                        .checked_add(size as u64)
                        .is_some_and(|end| end <= section_size)
                    && let Some(end) = address.checked_add(size)
                {
                    state.invalidate(address, size, false);
                    if compact_imports() || root_host::direct_xmem() {
                        state.note_committed(generation, offset, offset + size as u64);
                    }
                    mapped::map(address, end, generation, offset);
                    state.views.insert(
                        address,
                        View {
                            window: Window {
                                section,
                                generation,
                                offset,
                            },
                            end,
                        },
                    );
                    if crate::copy_backing::enabled() {
                        state.mapping_replaced(address, size);
                        insert_root_view(&mut state.root_views, address, end);
                    } else {
                        MAPPING_EPOCH.fetch_add(1, Ordering::Release);
                    }
                }
            }
            // XMem reports whole views when it invalidates them and emits new
            // ViewMapped events for any surviving pieces of a split view.
            ViewUnmapping { address, size } => {
                state.invalidate(address, size, false);
                mapped::unmap(address);
                if let Some(view) = state.views.remove(&address) {
                    subtract_range(&mut state.root_views, address, view.end);
                    state.mapping_replaced(address, size);
                }
            }
            Freeing { address, size } if host_lifetime_on() || crate::copy_backing::enabled() || crate::fault::strict_lifetime() => {
                if size == 0 {
                    crate::memory_census::release(address, crate::memory_census::Owner::Title);
                }
                let size = if size == 0 { reservation_bytes(address) } else { size };
                if let Some(end) = address.checked_add(size).filter(|_| size != 0) {
                    subtract_range(&mut state.title_allocations, address, end);
                    subtract_range(&mut state.write_combined, address, end);
                }
                state.mapping_replaced(address, size);
                state.invalidate(address, size, false);
                drop(state);
                crate::copy_backing::write_watch::freeing(address, size);
                root_host::retire(address as u64, size as u64);
                invalidate_host_imports(address, size);
                return;
            }
            Protected { address, size, flags } if crate::copy_backing::enabled() || crate::fault::strict_lifetime() => {
                if let Some(end) = address.checked_add(size).filter(|_| size != 0) {
                    subtract_range(&mut state.write_combined, address, end);
                    if flags & 0x600 != 0 {
                        state.write_combined.insert(address, end);
                    }
                }
                let start = address & !4095;
                if let Some(end) = address.checked_add(size).and_then(|end| end.checked_next_multiple_of(4096)) {
                    state.mapping_replaced(start, end - start);
                    replace_root_region(&mut state.root_regions, start, end, Some(host_protection(flags)));
                    if host_protection(flags) != GuestRangeKind::HostCommitted {
                        drop(state);
                        root_host::retire(start as u64, (end - start) as u64);
                        return;
                    }
                }
            }
            HostWriteComplete { address, size } => {
                state.invalidate(address, size, true);
                drop(state);
                crate::fence::memory_written(address, size);
                return;
            }
            _ => {}
        }
        drop(state);
        // Now that the revisions of what lay there are other ones.
        if let ViewMapped { address, size, .. } = event {
            core_textures::mapped(address, size);
        }
        retire_buffers(retired);
    }

    fn settle(&self, _: &[(u64, u64)]) {
        // The current Oldwolf submit path waits for completion before returning.
    }

    fn opening(&self, address: usize, size: usize) {
        // Watches of textures heard of the store in their own fault handler. The
        // one over copied bytes takes the page for the title's read-only one.
        crate::copy_backing::write_watch::open_range(address, size, false);
    }
}

#[repr(C)]
struct VirtualMemory {
    flags: u32,
    page_table_pages: u32,
    preserved_bytes: u32,
    lowest: u64,
    highest: u64,
}

const _: () = assert!(std::mem::size_of::<VirtualMemory>() == 32);

extern "system" fn configure_virtual_memory(config: *mut VirtualMemory) -> i32 {
    // SAFETY: the Xbox ABI passes a pointer to this structure or null.
    let Some(config) = (unsafe { config.as_mut() }) else {
        return 0x8007_0057u32 as i32;
    };
    // SAFETY: GetSystemInfo fills the caller's fixed-size SYSTEM_INFO.
    let info = unsafe {
        let mut info = std::mem::zeroed::<SYSTEM_INFO>();
        GetSystemInfo(&mut info);
        info
    };
    config.lowest = info.lpMinimumApplicationAddress as u64;
    config.highest = info.lpMaximumApplicationAddress as u64;
    0
}

pub(crate) fn install(host: HostPolicy) -> Result<HleResolver> {
    oldwolf_graphics::install(
        HleModule {
            name: "oldwolf-graphics",
            dlls: &[DLL],
            exports: vec![
                HleExport {
                    name: direct::EXPORT,
                    address: direct::create as *const () as usize,
                },
                HleExport {
                    name: "IID_ID3D12Device",
                    address: &raw const direct::BASE_IID as usize,
                },
                HleExport {
                    name: VM_EXPORT,
                    address: configure_virtual_memory as *const () as usize,
                },
                HleExport {
                    name: binding::EXPORT,
                    address: binding::serialize as *const () as usize,
                },
            ],
        },
        &BRIDGE,
    )
    .map_err(|error| anyhow!(error))?;
    // Only then the title can be told to call it.
    if std::env::var_os("OLDWOLF_QUALITY_MENU").is_some_and(|v| v == "1") {
        oldwolf_graphics::also(direct::upscale::module()).map_err(|error| anyhow!(error))?;
    }
    Ok(HleResolver::new(host))
}

pub(crate) fn inspect_title(path: &Path) -> Result<()> {
    let resolver = install(HostPolicy::none())?;
    let data = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let image = ImageInfo::parse(&data)?;
    let mut found = 0;
    let mut missing = 0;
    for module in image
        .imports
        .iter()
        .chain(&image.delay_imports)
        .filter(|m| m.dll.eq_ignore_ascii_case(DLL))
    {
        for entry in &module.entries {
            if resolver.classify(&module.dll, &entry.symbol).is_some() {
                println!(
                    "oldwolf graphics export ready {}!{}",
                    module.dll, entry.symbol
                );
                found += 1;
            } else {
                println!(
                    "oldwolf graphics export pending {}!{}",
                    module.dll, entry.symbol
                );
                missing += 1;
            }
        }
    }
    println!("oldwolf title graphics preflight | {found} ready, {missing} pending");
    Ok(())
}

pub(crate) fn verify() -> Result<()> {
    let resolver = install(HostPolicy::none())?;
    let symbol = ImportSymbol::Name {
        name: VM_EXPORT.to_owned(),
        hint: 0,
    };
    let victory_loader::Resolution::Found { address, .. } =
        resolver.resolve("D3D12_XS.dll", &symbol)
    else {
        return Err(anyhow!(
            "Oldwolf graphics export did not resolve through HLE"
        ));
    };
    let mut virtual_memory = VirtualMemory {
        flags: 0,
        page_table_pages: 0,
        preserved_bytes: 0,
        lowest: 0,
        highest: 0,
    };
    // SAFETY: this exact resolver export is the ABI entry point registered above.
    let configure: extern "system" fn(*mut VirtualMemory) -> i32 =
        unsafe { std::mem::transmute(address) };
    ensure!(
        configure(&mut virtual_memory) == 0 && virtual_memory.lowest < virtual_memory.highest,
        "graphics VA query failed"
    );

    let symbol = ImportSymbol::Name {
        name: binding::EXPORT.to_owned(),
        hint: 0,
    };
    let victory_loader::Resolution::Found { address, .. } = resolver.resolve(DLL, &symbol) else {
        return Err(anyhow!(
            "Oldwolf root signature serializer did not resolve through HLE"
        ));
    };
    binding::verify(address)?;

    let symbol = ImportSymbol::Name {
        name: direct::EXPORT.to_owned(),
        hint: 0,
    };
    let victory_loader::Resolution::Found { address, .. } = resolver.resolve(DLL, &symbol) else {
        return Err(anyhow!(
            "Oldwolf retail factory did not resolve through HLE"
        ));
    };
    direct::verify(address)
}

pub(crate) fn verify_partitions(
    gpu: &Arc<Gpu>,
    mut retail: impl FnMut(u64, u64) -> Result<()>,
) -> Result<()> {
    let mut pages = PhysicalPages::new()?;
    let first = pages.map(pages.first)?;
    let (buffer, offset) = buffer_at(
        gpu,
        pages.first.as_ptr().addr() as u64,
        (2 * probe::BYTES) as u64,
    )?;
    ensure!(offset == 0, "first XMem view not at canonical offset");

    pages.unmap(pages.first)?;
    let second = pages.map(pages.second)?;
    ensure!(
        first == second && pages.first != pages.second,
        "second title view lost its physical backing"
    );
    ensure!(
        BRIDGE
            .window(pages.first.as_ptr().addr(), 2 * probe::BYTES)
            .is_none(),
        "stale guest mapping still in the registry"
    );

    let (remapped, offset) = buffer_at(
        gpu,
        pages.second.as_ptr().addr() as u64,
        (2 * probe::BYTES) as u64,
    )?;
    ensure!(
        Arc::ptr_eq(&remapped, &buffer) && offset == 0,
        "XMem remap created a duplicate Vulkan import"
    );

    // SAFETY: XMem committed the second view, whose physical section is mapped
    // in Vulkan. The submit waits before either CPU or XMem accesses it again.
    unsafe { probe::verify_xmem(gpu, &buffer, pages.second.cast::<u32>())? };
    pages.unmap(pages.second)?;
    drop(buffer);

    let length = (2 * probe::BYTES) as u64;
    let order = [
        (
            pages.second,
            [&pages.pages[23..32], &pages.pages[..8], &pages.pages[8..23]],
        ),
        (
            pages.first,
            [&pages.pages[23..32], &pages.pages[8..23], &pages.pages[..8]],
        ),
    ];
    for (alias, ranges) in order {
        let address = alias.as_ptr().addr() as u64;
        let mut start = 0;
        for range in ranges {
            let at = alias.as_ptr().wrapping_byte_add(start * PAGE);
            ensure!(
                XMemMapPhysicalPages(at, range.len(), range.as_ptr()) == at,
                "map a nonsequential XMem partition"
            );
            start += range.len();
        }
        let (stitched, offset) = buffer_at(gpu, address, length)?;
        ensure!(offset == 0, "stitched XMem import offset");
        unsafe { probe::verify_xmem(gpu, &stitched, alias.cast::<u32>())? };
        retail(address, length)?;
        drop(stitched);
        pages.unmap(alias)?;
    }
    println!(
        "oldwolf XMem partitions verified | two address boundaries | GPU read and write | copies=0"
    );
    println!(
        "oldwolf HLE bridge passed | d3d12_xs export resolved and moved XMem alias reuses the same Vulkan buffer"
    );
    Ok(())
}

struct PhysicalPages {
    pages: Vec<usize>,
    first: NonNull<c_void>,
    second: NonNull<c_void>,
}

impl PhysicalPages {
    fn new() -> Result<Self> {
        let size = 2 * probe::BYTES;
        let reserve = || {
            NonNull::new(XMemVirtualAlloc(
                std::ptr::null_mut(),
                size,
                MEM_RESERVE | RESERVE_PAGES_64K,
                0,
                PAGE_READWRITE,
            ))
        };
        let first = reserve().context("reserve first XMem view")?;
        let Some(second) = reserve() else {
            // SAFETY: no section was mapped into this reservation.
            unsafe { VirtualFree(first.as_ptr(), 0, MEM_RELEASE) };
            return Err(anyhow!("reserve second XMem view"));
        };
        let mut allocation = Self {
            pages: Vec::new(),
            first,
            second,
        };
        let mut n = size / PAGE;
        let mut pages = vec![0; n];
        ensure!(
            XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()) != 0,
            "allocate physical pages"
        );
        pages.truncate(n);
        allocation.pages = pages;
        ensure!(n * PAGE == size, "partial physical allocation");
        Ok(allocation)
    }

    fn map(&mut self, address: NonNull<c_void>) -> Result<Window> {
        ensure!(
            XMemMapPhysicalPages(address.as_ptr(), self.pages.len(), self.pages.as_ptr())
                == address.as_ptr(),
            "map XMem section",
        );
        BRIDGE
            .window(address.as_ptr().addr(), self.pages.len() * PAGE)
            .context("HLE did not publish a contiguous mapped range")
    }

    fn unmap(&self, address: NonNull<c_void>) -> Result<()> {
        ensure!(
            XMemMapPhysicalPages(address.as_ptr(), self.pages.len(), std::ptr::null())
                == address.as_ptr(),
            "unmap XMem section",
        );
        Ok(())
    }
}

impl Drop for PhysicalPages {
    fn drop(&mut self) {
        let _ = self.unmap(self.first);
        let _ = self.unmap(self.second);
        if !self.pages.is_empty() {
            XMemFreePhysicalPages(self.pages.len(), self.pages.as_ptr());
        }
        // SAFETY: the complete views have been unmapped back to placeholders.
        unsafe {
            VirtualFree(self.first.as_ptr(), 0, MEM_RELEASE);
            VirtualFree(self.second.as_ptr(), 0, MEM_RELEASE);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lease_allows_unchanged_pages_beside_a_remap() {
        let lease = AddressLease { start: 0x10000, bytes: 0x10000, generation: 5 };
        let changes = BTreeMap::from([(0x12000, (0x14000, 6)), (0x16000, (0x18000, 5))]);
        assert!(!lease.unchanged_in(&changes, 0x10000, 0x20000));
        assert!(lease.unchanged_in(&changes, 0x10000, 0x12000));
        assert!(!lease.unchanged_in(&changes, 0x11fff, 0x12001));
        assert!(!lease.unchanged_in(&changes, 0x13000, 0x15000));
        assert!(lease.unchanged_in(&changes, 0x14000, 0x18000));
        assert!(!lease.unchanged_subrange(0xffff, 2));
    }

    /// What is said without the lock is what the map says, and most of what
    /// did not change is said without it.
    #[test]
    fn a_lease_asked_without_the_lock_agrees_with_the_map() {
        const AT: usize = 0x7b30_0000_0000;
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut below = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as usize % n
        };
        let mut leases: Vec<AddressLease> = Vec::new();
        let (mut same, mut quick) = (0, 0);
        for round in 0..60_000 {
            let start = AT + below(1024 * PAGE);
            let most = [256, 3 * PAGE, 80 * PAGE][below(3)];
            let bytes = 1 + below(most);
            match below(20) {
                // Pages as XMem maps them, and the 4 KiB ones of a new protection.
                0 => BRIDGE.0.lock().unwrap().mapping_replaced(start & !(PAGE - 1), PAGE * (1 + below(4))),
                1 => BRIDGE.0.lock().unwrap().mapping_replaced(start & !4095, 4096),
                _ => leases.push(AddressLease::capture(start as u64, bytes as u64)),
            }
            let Some(back) = leases.len().checked_sub(1) else { continue };
            let lease = leases[back - below(back.min(300) + 1)];
            let (start, end) = (lease.start as usize, (lease.start + lease.bytes) as usize);
            let state = BRIDGE.0.lock().unwrap();
            let truth = lease.unchanged_in(&state.mapping_changes, start, end);
            same += usize::from(truth);
            if CHANGED_AT.before(start, end, lease.generation) {
                assert!(truth, "round {round}: {start:#x}..{end:#x} changed after {}", lease.generation);
                quick += 1;
            }
        }
        eprintln!("asked={same} unchanged, without the lock={quick}");
        assert!(same > 20_000 && quick > same * 2 / 3);
    }

    #[test]
    fn gpu_import_cleanup_marks_dead_on_section_close_and_releases_host_range() -> Result<()> {
        let gpu = Gpu::open()?;
        // 1. Verify host range release refuses while held externally and succeeds once dropped.
        let backing = vec![0x5Au8; 64 * 1024];
        let ptr = backing.as_ptr().addr();
        let (buf, _) = host_buffer_at(&gpu, ptr, backing.len(), "probe")?;
        assert!(!try_release_host_range(ptr, backing.len()), "must not release while buffer is held");
        drop(buf);
        assert!(try_release_host_range(ptr, backing.len()), "must release once external ref drops");
        drop(backing);

        // 2. Verify live_imports deduplicates an active XMem buffer and SectionClosed marks it dead.
        let _ = install(HostPolicy::none());
        let epoch_before = dead_section_epoch();
        let mut pages = PhysicalPages::new()?;
        let _ = pages.map(pages.first)?;
        let addr = pages.first.as_ptr().addr() as u64;
        let len = (2 * probe::BYTES) as u64;
        let (first_buf, _) = buffer_at(&gpu, addr, len)?;
        assert!(!first_buf.is_dead());
        // Simulate LRU eviction while `first_buf` is still held externally (like Bindless::buffers).
        {
            let mut state = BRIDGE.0.lock().unwrap_or_else(|e| e.into_inner());
            let keys: Vec<Import> = state.imports.keys().cloned().collect();
            for key in keys {
                if let Some(entry) = state.imports.remove(&key) {
                    state.import_bytes = state.import_bytes.saturating_sub(entry.bytes);
                    state.live_imports.insert(key, Arc::downgrade(&entry.buffer));
                }
            }
        }
        let (reused_buf, _) = buffer_at(&gpu, addr, len)?;
        assert!(
            Arc::ptr_eq(&first_buf, &reused_buf),
            "live_imports must reuse active XMem buffer instead of creating duplicate import"
        );
        drop(reused_buf);
        // Free the physical pages so SectionClosed fires.
        drop(pages);
        assert!(
            dead_section_epoch() > epoch_before,
            "SectionClosed must bump dead_section_epoch"
        );
        assert!(
            first_buf.is_dead(),
            "buffer from closed XMem section must report is_dead()"
        );
        // 3. Verify two-stage post-fence retirement holds buffers until two fence completions.
        note_queue_alive(true);
        let weak_retired = Arc::downgrade(&first_buf);
        retire_buffers(vec![first_buf]);
        assert!(
            weak_retired.strong_count() >= 1,
            "retired buffer must stay alive before first fence completion"
        );
        advance_fence_retire();
        assert!(
            weak_retired.strong_count() >= 1,
            "retired buffer must stay alive until second fence completion"
        );
        advance_fence_retire();
        assert_eq!(
            weak_retired.strong_count(),
            0,
            "retired buffer must be freed after post-fence retirement advances"
        );
        note_queue_alive(false);
        Ok(())
    }
}
