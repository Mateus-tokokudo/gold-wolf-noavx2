//! Owned copies of guest buffers. The GPU only sees Vulkan-owned memory.
pub(crate) mod delta;
mod covered;
mod dirty;
mod raw_root;
pub(crate) mod timing;
pub(crate) mod write_watch;
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
    sync::{
        Arc, Mutex, OnceLock, Weak,
        atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
    },
};

use anyhow::{Context, Result, ensure};
use ash::vk;
use windows_sys::Win32::System::{
    Diagnostics::Debug::{ReadProcessMemory, WriteProcessMemory},
    Threading::GetCurrentProcess,
};

use crate::{
    gpu::Gpu,
    guest::{self, AddressLease, GuestRangeKind},
    memory::{Buffer, Placement},
};

pub(crate) const HOST_IMPORT_LIMIT: u64 = 512 << 20;
const PAGE: u64 = 4096;
const WINDOW: u64 = 64 << 10;
const ROOT_COPY_LIMIT: u64 = 192 << 20;
static ROOT_COPY_BYTES: AtomicU64 = AtomicU64::new(0);
static ROOT_HOST_CREATED_BYTES: AtomicU64 = AtomicU64::new(0);
const CACHE_BYTES: u64 = 192 << 20;
const CACHE_OBJECTS: usize = 512;
const STAGE_BLOCK: u64 = 4 << 20;
const STAGE_LIMIT: u64 = 384 << 20;
const LOCAL_RESERVE: u64 = 768 << 20;
const MAX_LOCAL_COPIES: u64 = 2 << 30;
const MAX_HOST_COPIES: u64 = 2 << 30;
const COLD_FRAMES: u64 = 120;
const TRIM_INTERVAL: u64 = 30;
pub(crate) const VRAM_FLOOR: u64 = 320 << 20;
pub(crate) const TARGET_BUDGET: u64 = 3584 << 20;
pub(crate) const SAMPLED_BUDGET: u64 = 2560 << 20;
pub(crate) const COPY_BUDGET: u64 = 384 << 20;
pub(crate) const SCRATCH_BUDGET: u64 = 256 << 20;

pub(crate) fn copy_vram_budget() -> u64 {
    static LIMIT: OnceLock<u64> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("OLDWOLF_COPY_VRAM_BUDGET_MIB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map(|mib| mib << 20)
            .unwrap_or(COPY_BUDGET)
    })
}

/// OLDWOLF_VRAM_HEADROOM_MIB=<n>: keep at least <n> MiB of primary DEVICE_LOCAL
/// VRAM free for WDDM/DWM, swapchain, and driver metadata.
pub(crate) fn vram_floor() -> u64 {
    static FLOOR: OnceLock<u64> = OnceLock::new();
    *FLOOR.get_or_init(|| {
        std::env::var("OLDWOLF_VRAM_HEADROOM_MIB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map(|mib| mib << 20)
            .unwrap_or(VRAM_FLOOR)
    })
}

pub(crate) fn vram_headroom_active() -> bool {
    vram_floor() != VRAM_FLOOR
}

pub(crate) fn headroom_floor_allows(room: u64, bytes: u64, floor: u64) -> bool {
    room >= floor.saturating_add(bytes)
}

pub(crate) fn promote_room_threshold(floor: u64, shared_budget: bool) -> u64 {
    if shared_budget && floor != VRAM_FLOOR {
        BUFFER_TIER_RESERVE.max(floor.saturating_add(SCRATCH_BUDGET))
    } else {
        BUFFER_TIER_RESERVE
    }
}

pub(crate) fn trim_pressure_threshold(floor: u64) -> u64 {
    if floor != VRAM_FLOOR {
        LOCAL_RESERVE.max(floor)
    } else {
        LOCAL_RESERVE
    }
}

pub(crate) fn fast_sync() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    write_watch::enabled()
        && *ON.get_or_init(|| std::env::var_os("OLDWOLF_COPY_BATCH_SYNC").is_none_or(|v| v != "0"))
}

pub(crate) fn allocation_error(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| cause.downcast_ref::<vk::Result>()
        .is_some_and(|&err| crate::image_memory::allocation_pressure(err)))
}
const BUFFER_TIER_RESERVE: u64 = 768 << 20;
const IMAGE_TIER_RESERVE: u64 = 1536 << 20;

pub(crate) fn residency() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    enabled()
        && *ON.get_or_init(|| std::env::var_os("OLDWOLF_COPY_RESIDENCY").is_none_or(|v| v != "0"))
}

fn indexed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    enabled()
        && *ON.get_or_init(|| {
            std::env::var_os("OLDWOLF_COPY_INDEXED_RANGES").is_none_or(|v| v != "0")
        })
}

pub(crate) fn image_reserve(target: bool) -> u64 {
    let floor = vram_floor();
    if crate::image_memory::shared_budget() {
        if target {
            floor
        } else if vram_headroom_active() {
            floor + (512 << 20)
        } else {
            floor + (128 << 20)
        }
    } else if target {
        BUFFER_TIER_RESERVE
    } else {
        IMAGE_TIER_RESERVE
    }
}

// This reservation is a conservative estimate between budget samples.
// Budget includes allocated Vulkan blocks, while many buffers suballocate.
static BUFFER_ROOM: AtomicU64 = AtomicU64::new(u64::MAX);
static BUDGET_SAMPLED: AtomicBool = AtomicBool::new(false);
static PRIMARY_BUDGET: AtomicU64 = AtomicU64::new(0);

fn sample_budget(gpu: &Gpu) -> Option<u64> {
    let (usage, budget) = gpu.primary_vram().and_then(|(heap, _)| gpu.heap_usage_and_budget(heap))?;
    PRIMARY_BUDGET.store(budget, Relaxed);
    Some(budget.saturating_sub(usage))
}

/// The largest texture that found no place on the card since the last look
/// for old ones, although there was space in the blocks: it is in pieces.
static TEXTURE_MISFIT: AtomicU64 = AtomicU64::new(0);

pub(crate) fn note_texture_misfit(bytes: u64) {
    TEXTURE_MISFIT.fetch_max(bytes, Relaxed);
}

pub(crate) fn take_texture_misfit() -> u64 {
    TEXTURE_MISFIT.swap(0, Relaxed)
}

/// What the driver says is left on the card, from who has just asked.
pub(crate) fn note_local_room(room: u64) {
    BUDGET_SAMPLED.store(true, Relaxed);
    BUFFER_ROOM.store(room, Relaxed);
}

/// Whether `bytes` more would leave less than `keep` free on the card, where
/// `room` is what the driver says and `holes` what the image blocks have.
fn textures_are_full(room: u64, holes: u64, keep: u64, bytes: u64) -> bool {
    room.saturating_add(holes) < keep.saturating_add(bytes)
}

pub(crate) fn sampled_pressure(bytes: u64) -> bool {
    if !crate::image_memory::shared_budget() {
        return false;
    }
    if crate::live::on(crate::live::Id::TextureRoom) {
        // Targets and copies that are there are in the room already, and the
        // reserve is for the next ones.
        return textures_are_full(local_room(), crate::image_memory::local_holes(), image_reserve(false), bytes);
    }
    let (sampled, _) = crate::image::budget_image_bytes(false);
    let budget = PRIMARY_BUDGET.load(Relaxed);
    let (targets, _) = crate::image::budget_image_bytes(true);
    let sampled_cap = if budget == 0 {
        SAMPLED_BUDGET
    } else {
        budget.saturating_sub(targets.max(TARGET_BUDGET) + copy_vram_budget() + SCRATCH_BUDGET + vram_floor())
            .min(SAMPLED_BUDGET)
    };
    let headroom = if vram_headroom_active() {
        image_reserve(false).max(budget * 15 / 100)
    } else {
        image_reserve(false)
    };
    sampled.saturating_add(bytes) > sampled_cap || local_room() < headroom.saturating_add(bytes)
}
static LOCAL_WANTED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn image_reclaim() -> u64 {
    LOCAL_WANTED.load(Relaxed)
}

/// One refusal holds for the rest of the frame: warmth only changes between
/// frames, and room that appears meanwhile is taken in the next one.
pub(crate) fn promote(id: u64) -> bool {
    id != 0 && !remembered::<1>([id, FRAME.load(Relaxed), 0], || !wants_promotion(id))
}

fn wants_promotion(id: u64) -> bool {
    if written_copies_local() && residency() && !crate::fault::strict_lifetime() && id != 0
        && WRITTEN_BYTES.load(Relaxed) + WRITTEN_MIN <= WRITTEN_BUDGET
        && live(id).is_some_and(|entry| {
            entry.host && entry.warm_written(FRAME.load(Relaxed)) && can_place_written(entry.bytes)
        })
    {
        return true;
    }
    residency()
        && !crate::fault::strict_lifetime()
        && id != 0
        && BUFFER_ROOM.load(Relaxed)
            >= promote_room_threshold(vram_floor(), crate::image_memory::shared_budget())
        && live(id).is_some_and(|entry| {
            entry.host && entry.warm(FRAME.load(Relaxed)) && can_place_local(entry.bytes)
        })
}

pub(crate) fn local_room() -> u64 {
    BUFFER_ROOM.load(Relaxed)
}

pub(crate) fn refresh_local_room(gpu: &Gpu) -> u64 {
    if let Some(room) = sample_budget(gpu) {
        BUDGET_SAMPLED.store(true, Relaxed);
        BUFFER_ROOM.store(room, Relaxed);
        room
    } else {
        BUFFER_ROOM.load(Relaxed)
    }
}

pub(crate) fn observe_local_room(gpu: &Gpu, heap: u32, room: u64) {
    if vram_headroom_active()
        && gpu.primary_vram().is_some_and(|(primary, _)| primary == heap)
    {
        BUDGET_SAMPLED.store(true, Relaxed);
        BUFFER_ROOM.store(room, Relaxed);
    }
}

pub(crate) fn local_allocated(gpu: &Gpu, memory_type: u32, bytes: u64) {
    if residency()
        && gpu.primary_vram().is_some_and(|(heap, _)| {
            gpu.memory.memory_types[memory_type as usize].heap_index == heap
        })
    {
        let _ = BUFFER_ROOM.fetch_update(Relaxed, Relaxed, |room| Some(room.saturating_sub(bytes)));
    }
}

/// Big copies the GPU writes every frame. Each batch that writes one snapshots
/// and compares its whole range, so in system memory one 11 MiB target costs
/// ~33 MiB of PCIe traffic per batch. They get VRAM of their own, beside the
/// ordinary copy budget. `OLDWOLF_WRITTEN_COPIES_LOCAL=0` = old path: a copy
/// the GPU writes never leaves system memory.
const WRITTEN_MIN: u64 = 1 << 20;
const WRITTEN_BUDGET: u64 = 256 << 20;
const WRITTEN_FLOOR: u64 = 256 << 20;
static WRITTEN_BYTES: AtomicU64 = AtomicU64::new(0);

fn written_copies_local() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // A moved copy shares its address with the old one, which only the range
    // check orders.
    precise_copy_drain() && crate::image_memory::shared_budget()
        && *ON.get_or_init(|| std::env::var_os("OLDWOLF_WRITTEN_COPIES_LOCAL").is_none_or(|v| v != "0"))
}

fn can_place_written(bytes: u64) -> bool {
    WRITTEN_BYTES.load(Relaxed).saturating_add(bytes) <= WRITTEN_BUDGET
        && local_room() >= WRITTEN_FLOOR.saturating_add(bytes)
}

/// Compare an in-flight batch's GPU writes with the next batch by address.
/// `OLDWOLF_PRECISE_COPY_DRAIN=0` = old path: wait whenever both use the same
/// copy, or whenever both write any copy.
pub(crate) fn precise_copy_drain() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_PRECISE_COPY_DRAIN").is_none_or(|v| v != "0"))
}

/// Guest pages a batch writes, by address and by section. Whole pages: an
/// upload of the neighbouring bytes would replace what is not published yet.
#[derive(Default)]
pub(crate) struct WrittenRanges {
    pub(crate) va: Vec<Range<u64>>,
    pub(crate) physical: Vec<(u64, u64, u64)>,
}

impl WrittenRanges {
    /// Also order later batches behind writes that bypass the copies.
    pub(crate) fn add(&mut self, ranges: &[(u64, u64)]) {
        if ranges.is_empty() {
            return;
        }
        for &(address, bytes) in ranges {
            self.va.push(address..address.saturating_add(bytes));
            self.physical.extend(guest::copy_physical_spans(address, bytes).into_iter().filter(|span| span.0 != 0));
        }
        self.whole_pages();
    }

    fn whole_pages(&mut self) {
        for range in &mut self.va {
            *range = range.start / PAGE * PAGE..range.end.checked_next_multiple_of(PAGE).unwrap_or(u64::MAX);
        }
        for (_, start, stop) in &mut self.physical {
            (*start, *stop) = (*start / PAGE * PAGE, stop.checked_next_multiple_of(PAGE).unwrap_or(u64::MAX));
        }
        merge_sorted_ranges(&mut self.va);
        merge_sorted_phys(&mut self.physical);
    }
}

/// Each copy's own GPU writes in whole pages, by address and by section,
/// tagged with the copy id (`OLDWOLF_SAME_COPY_NO_DRAIN`).
#[derive(Default)]
pub(crate) struct CopyWriters {
    pub(crate) va: Vec<(u64, Range<u64>)>,
    pub(crate) physical: Vec<(u64, u64, u64, u64)>,
    /// Copies whose upload or readback in that batch went through the CPU
    /// mapping (`OLDWOLF_HOST_WAW`).
    pub(crate) mapped: Vec<u64>,
}

impl CopyWriters {
    /// Whether any in-flight copy write meets `range` (guest va) or one of
    /// its physical spans `phys` (section, start, end; section 0 = none).
    pub(crate) fn meets(&self, range: &Range<u64>, phys: &[(u64, u64, u64)]) -> bool {
        self.va.iter().any(|(_, w)| w.start < range.end && range.start < w.end)
            || phys.iter().any(|&(sec, a, b)| {
                sec != 0 && self.physical.iter().any(|&(_, s, ws, we)| s == sec && ws < b && a < we)
            })
    }
}

fn can_place_local(bytes: u64) -> bool {
    if crate::image_memory::shared_budget() {
        let ordinary = BYTES[0].load(Relaxed).saturating_sub(WRITTEN_BYTES.load(Relaxed));
        local_room() >= vram_floor() + SCRATCH_BUDGET + bytes
            && ordinary.saturating_add(bytes) <= copy_vram_budget()
    } else {
        local_room() >= BUFFER_TIER_RESERVE + bytes
    }
}

pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("OLDWOLF_COPY_BACKING").is_some_and(|v| v == "1"))
}

static TICK: AtomicU64 = AtomicU64::new(0);
static COPIES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static EVICTIONS: AtomicU64 = AtomicU64::new(0);
static EVICT_EPOCH: AtomicU64 = AtomicU64::new(1);

pub(crate) fn evict_epoch() -> u64 {
    EVICT_EPOCH.load(std::sync::atomic::Ordering::Acquire)
}
static UPLOAD: AtomicU64 = AtomicU64::new(0);
static READBACK: AtomicU64 = AtomicU64::new(0);
static DELTA_COMPARED: AtomicU64 = AtomicU64::new(0);
static DELTA_PAYLOAD: AtomicU64 = AtomicU64::new(0);
static DELTA_GATHERS: AtomicU64 = AtomicU64::new(0);
static MAPPED_COMPARE: AtomicU64 = AtomicU64::new(0);
static READBACK_BREAKDOWN: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub(crate) fn defer_gpu_only_readback() -> bool {
    crate::image_memory::scratch_budget()
        && crate::live::on(crate::live::Id::DeferGpuOnlyReadback)
}
static CPU_PREFIX: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(crate) fn note_cpu_prefix(commands: usize) {
    CPU_PREFIX[0].fetch_add(1, Relaxed);
    CPU_PREFIX[1].fetch_add(commands as u64, Relaxed);
}

static ROOT_WRITE_TRIM: AtomicU64 = AtomicU64::new(0);

pub(crate) fn note_root_write_trim(bytes: u64) {
    ROOT_WRITE_TRIM.fetch_add(bytes, Relaxed);
}

static DISCOVERY_WORK: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static DESCRIPTOR_PROBES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static STALE_DESCRIPTORS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(crate) fn note_descriptor_probe(cached: bool) {
    thread_local! {
        static LOCAL: std::cell::Cell<[u64; 2]> = const { std::cell::Cell::new([0, 0]) };
    }
    LOCAL.with(|cell| {
        let mut counts = cell.get();
        let idx = usize::from(cached);
        counts[idx] += 1;
        if counts[idx] >= 256 {
            DESCRIPTOR_PROBES[idx].fetch_add(counts[idx], Relaxed);
            counts[idx] = 0;
        }
        cell.set(counts);
    });
}

pub(crate) fn note_stale_descriptor(speculative: bool, at: u64, record: u32, generation: u32) {
    let total = STALE_DESCRIPTORS[usize::from(speculative)].fetch_add(1, Relaxed) + 1;
    if total <= 4 || total.is_power_of_two() {
        eprintln!("oldwolf native table slot record stale | n={total} speculative={speculative} at={at:#x} i={record} generation={generation}");
    }
}
static COMMITTED: AtomicU64 = AtomicU64::new(0);
static FRAMES: AtomicU64 = AtomicU64::new(0);
static FRAME: AtomicU64 = AtomicU64::new(1);
static STAGING_PEAK: AtomicU64 = AtomicU64::new(0);
static PUBLISH_SNAPSHOT_PEAK: AtomicU64 = AtomicU64::new(0);
static SUBMIT_RETRIES: AtomicU64 = AtomicU64::new(0);
/// Where the time of a submit goes, in ns: its lock, retired imports, the binds
/// up to the driver, the driver's bind, the command lists, the driver's submit.
/// Then how many binds went to the driver, how many pieces they had and how
/// many of the submits took 1 ms or more in the driver. Of those: how many had
/// a bind right in front and the ns they took, how many had pages on their way
/// into VRAM, and the submits the card had not begun or not ended, summed up. Last
/// the binds that waited for work not done, and the long submits behind such a one.
pub(crate) static SUBMIT_PARTS: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];

/// What the last bind was: it waits for work not done, of an exchange of pages the
/// card owns, with hot pages, with pages of the title, with some mapped in order.
/// (A bind on the second compute queue instead, from a thread that had waited for
/// the work, froze run 154: it and the next submit of the main queue wait for each
/// other inside Windows.)
static LAST_BIND: AtomicU64 = AtomicU64::new(0);

pub(crate) fn note_bind(is: [bool; 5]) {
    SUBMIT_PARTS[13].fetch_add(u64::from(is[0]), Relaxed);
    LAST_BIND.store(is.iter().enumerate().map(|(at, &on)| u64::from(on) << at).sum(), Relaxed);
}

/// A picture went to the window and no work has gone to the main queue since.
static PRESENTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Submits behind a bind that waits for work not done: those that were the first
/// after a present, how many of them stood 1 ms or more in the driver, and the same
/// of the others. While the driver has the screen alone they do not stand at all
/// (2026-12-31, runs of five players), in a window they do.
pub(crate) static WINDOW_BINDS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// A picture has just gone to the window, on the main queue. With `BATCH_AFTER_PRESENT`
/// a batch of no work follows it at once, so that no bind is the first thing behind it.
///
/// # Safety
/// The caller owns the main queue, as for the present itself.
pub(crate) unsafe fn presented(gpu: &Gpu) {
    PRESENTED.store(true, Relaxed);
    if !crate::live::on(crate::live::Id::BatchAfterPresent) {
        return;
    }
    let Some(nothing) = crate::guest::core_memory::host_flush(gpu, gpu.family) else { return };
    let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(nothing)];
    let batch = [vk::SubmitInfo2::default().command_buffer_infos(&commands)];
    // SAFETY: a barrier recorded once for any number of submits; nothing waits for it.
    if unsafe { gpu.device.queue_submit2(gpu.queue, &batch, vk::Fence::null()) }.is_ok() {
        PRESENTED.store(false, Relaxed);
    }
}

/// Says what a submit was like that stood long in the driver.
#[cold]
fn long_submit(took: std::time::Duration, bound: bool, into_vram: bool, batches: usize, behind: (u64, u64), first: bool) {
    let add = |part: usize, n: u64| SUBMIT_PARTS[part].fetch_add(n, Relaxed);
    if bound {
        add(9, 1);
        add(10, took.as_nanos() as u64);
        add(14, LAST_BIND.load(Relaxed) & 1);
    }
    add(11, u64::from(into_vram));
    add(12, behind.0);
    static SAID: AtomicU64 = AtomicU64::new(0);
    let n = SAID.fetch_add(1, Relaxed);
    if took.as_millis() >= 5 && (n < 60 || n.is_multiple_of(50)) {
        eprintln!(
            "oldwolf long submit | n={n} ms={:.1} bind_in_front={} binds_so_far={} into_vram={} batches={batches} batches_not_done_before={} after={} last_bind={} first_after_present={}",
            took.as_secs_f64() * 1e3, u8::from(bound), SUBMIT_PARTS[6].load(Relaxed), u8::from(into_vram),
            behind.0, behind.1,
            {
                let is = LAST_BIND.load(Relaxed);
                let names = ["waits_for_work", "exchange", "hot_pages", "title", "in_order"];
                names.iter().enumerate().filter(|(at, _)| is >> at & 1 != 0).map(|(_, name)| *name).collect::<Vec<_>>().join("+")
            },
            u8::from(first),
        );
    }
}

/// Adds the time since `from` to a part of [`SUBMIT_PARTS`]; what it is now.
pub(crate) fn submit_part(part: usize, from: std::time::Instant) -> std::time::Instant {
    let now = std::time::Instant::now();
    SUBMIT_PARTS[part].fetch_add((now - from).as_nanos() as u64, Relaxed);
    now
}
pub(crate) static MEMORY_WAITS: AtomicU64 = AtomicU64::new(0);

/// `OLDWOLF_MEMORY_RECOVER=0`: keep retrying for ever on refused memory, as before.
pub(crate) fn memory_recover_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_MEMORY_RECOVER").is_none_or(|v| v != "0"))
}

/// Reclaim order from least visual impact to most visual impact.
/// Resting/dead render targets go first (on 4 GB cards they hold >50% of VRAM).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReclaimStage {
    RestingTargets = 0,
    SpareBuffers = 1,
    LoadsKept = 2,
    HotBlocks = 3,
    TextureMips = 4,
}

impl ReclaimStage {
    pub(crate) const ALL: [Self; 5] = [
        Self::RestingTargets,
        Self::SpareBuffers,
        Self::LoadsKept,
        Self::HotBlocks,
        Self::TextureMips,
    ];

    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::RestingTargets => "resting_targets",
            Self::SpareBuffers => "spare_buffers",
            Self::LoadsKept => "loads_kept",
            Self::HotBlocks => "hot_blocks",
            Self::TextureMips => "texture_mips",
        }
    }
}

/// Bounded retry and staged memory reclaim controller for allocation failures.
/// Never constructed or touched while allocations succeed (zero per-frame cost).
pub(crate) struct MemoryRecover {
    enabled: bool,
    brief_limit: u8,
    brief_tries: u8,
    next_stage: usize,
    reclaimed: [u64; ReclaimStage::ALL.len()],
}

impl MemoryRecover {
    pub(crate) const DEFAULT_BRIEF_RETRIES: u8 = 2;

    pub(crate) fn new(fast_exhausted: bool) -> Self {
        Self::with_enabled(
            memory_recover_on(),
            if fast_exhausted { 0 } else { Self::DEFAULT_BRIEF_RETRIES },
        )
    }

    pub(crate) fn with_enabled(enabled: bool, brief_limit: u8) -> Self {
        Self {
            enabled,
            brief_limit,
            brief_tries: 0,
            next_stage: 0,
            reclaimed: [0; ReclaimStage::ALL.len()],
        }
    }

    /// Advances recovery after a refused allocation.
    /// Returns `true` to retry the operation, or `false` when all reclaim stages
    /// are exhausted and this operation must be left out.
    pub(crate) fn step(
        &mut self,
        mut brief_wait: impl FnMut(),
        mut reclaim: impl FnMut(ReclaimStage) -> u64,
    ) -> bool {
        if !self.enabled {
            brief_wait();
            return true;
        }
        if self.brief_tries < self.brief_limit {
            self.brief_tries += 1;
            brief_wait();
            return true;
        }
        while self.next_stage < ReclaimStage::ALL.len() {
            let stage = ReclaimStage::ALL[self.next_stage];
            self.next_stage += 1;
            let bytes = reclaim(stage);
            self.reclaimed[stage as usize] = self.reclaimed[stage as usize].saturating_add(bytes);
            if bytes > 0 {
                // Some of it is free only when the recordings and the work on the
                // card that may use it are through: wait for that before more goes.
                self.brief_tries = 0;
                return true;
            }
        }
        false
    }

    pub(crate) fn any_reclaimed(&self) -> bool {
        self.reclaimed.iter().any(|&b| b != 0)
    }

    pub(crate) fn total_reclaimed(&self) -> u64 {
        self.reclaimed.iter().copied().sum()
    }

    /// Formats the single-line log summary reporting what was given back,
    /// how many MiB, and what was left out.
    pub(crate) fn format_line(&self, left_out: Option<&str>) -> String {
        let mut parts = Vec::new();
        for stage in ReclaimStage::ALL {
            let bytes = self.reclaimed[stage as usize];
            if bytes != 0 {
                parts.push(format!("{}:{:.1}MiB", stage.name(), bytes as f64 / (1024.0 * 1024.0)));
            }
        }
        let gave_back = if parts.is_empty() {
            String::from("none")
        } else {
            parts.join(",")
        };
        let total_mib = self.total_reclaimed() as f64 / (1024.0 * 1024.0);
        let left = left_out.unwrap_or("none");
        format!(
            "oldwolf memory full | gave_back={gave_back} total_mib={total_mib:.1} left_out={left}"
        )
    }

    pub(crate) fn log(&self, left_out: Option<&str>) {
        if left_out.is_none() && !self.any_reclaimed() {
            return;
        }
        static DROPS: AtomicU64 = AtomicU64::new(0);
        let print = if self.any_reclaimed() {
            true
        } else {
            let n = DROPS.fetch_add(1, Relaxed) + 1;
            n <= 16 || n.is_power_of_two()
        };
        if print {
            eprintln!("{}", self.format_line(left_out));
        }
    }
}

pub(crate) fn note_memory_wait(error: &anyhow::Error) {
    let n = MEMORY_WAITS.fetch_add(1, Relaxed) + 1;
    if n <= 4 || n.is_power_of_two() {
        eprintln!("oldwolf retaining queue command for memory retry | n={n} {error:?}");
    }
}

pub(crate) fn wait_for_memory_recover(
    gpu: &Arc<Gpu>,
    error: &anyhow::Error,
    recover: &mut MemoryRecover,
    left_out_label: &str,
) -> bool {
    let keep_trying = recover.step(
        || {
            note_memory_wait(error);
            reclaim_idle_buffers();
            gpu.trim_memory_blocks();
            crate::direct::service_window_paint();
            std::thread::sleep(std::time::Duration::from_millis(32));
        },
        |stage| {
            let freed = match stage {
                ReclaimStage::SpareBuffers => {
                    let mut b = reclaim_all_idle_buffers();
                    b = b.saturating_add(crate::direct::reclaim_spare_host_buffers());
                    gpu.trim_memory_blocks();
                    b
                }
                ReclaimStage::LoadsKept => victory_hle::modules::kept::reclaim_all(),
                ReclaimStage::HotBlocks => crate::guest::core_memory::hot::reclaim_all_blocks(gpu),
                ReclaimStage::TextureMips => crate::direct::mip_events::reclaim_kept(Some(gpu)),
                ReclaimStage::RestingTargets => 0,
            };
            crate::direct::service_window_paint();
            freed
        },
    );
    if !keep_trying {
        recover.log(Some(left_out_label));
    }
    keep_trying
}

pub(crate) unsafe fn submit(
    gpu: &Gpu,
    buffers: &[vk::CommandBufferSubmitInfo<'_>],
    fence: vk::Fence,
) -> std::result::Result<(), vk::Result> {
    let infos = [vk::SubmitInfo2::default().command_buffer_infos(buffers)];
    unsafe { submit_infos(gpu, &infos, fence) }
}

pub(crate) unsafe fn submit_infos(
    gpu: &Gpu,
    infos: &[vk::SubmitInfo2<'_>],
    fence: vk::Fence,
) -> std::result::Result<(), vk::Result> {
    unsafe { submit_to(gpu, infos, fence, None) }
}

/// Submits a swapchain present/blit batch on the main queue without attaching
/// sparse page binds, core work timeline signals, or host flushes. The blit
/// only touches dedicated Vulkan images and non-sparse buffers, so flushing
/// pending sparse binds onto it only causes the driver to stall the present
/// submit behind all unfinished render batches.
///
/// # Safety
/// Same requirements as `vkQueueSubmit2` on `gpu.queue`; caller ensures the
/// submitted commands do not access sparse `core_memory` buffers.
pub(crate) unsafe fn submit_present(
    gpu: &Gpu,
    infos: &[vk::SubmitInfo2<'_>],
    fence: vk::Fence,
) -> std::result::Result<(), vk::Result> {
    let at = std::time::Instant::now();
    let _core_submit = crate::guest::core_memory::enabled().then(crate::guest::core_memory::submit_lock);
    let at = submit_part(0, at);
    let result = unsafe { gpu.device.queue_submit2(gpu.queue, infos, fence) };
    let took = submit_part(5, at) - at;
    let first = PRESENTED.swap(false, Relaxed);
    if took >= std::time::Duration::from_millis(1) {
        SUBMIT_PARTS[8].fetch_add(1, Relaxed);
        long_submit(took, false, false, infos.len(), (0, 0), first);
    }
    result
}

/// The same for the title's compute queue beside the main one; `value` of
/// `timeline` ends the last of `infos`.
pub(crate) unsafe fn submit_aside(
    gpu: &Gpu,
    infos: &[vk::SubmitInfo2<'_>],
    timeline: vk::Semaphore,
    value: u64,
) -> std::result::Result<(), vk::Result> {
    unsafe { submit_to(gpu, infos, vk::Fence::null(), Some((timeline, value))) }
}

unsafe fn submit_to(
    gpu: &Gpu,
    infos: &[vk::SubmitInfo2<'_>],
    fence: vk::Fence,
    aside: Option<(vk::Semaphore, u64)>,
) -> std::result::Result<(), vk::Result> {
    let (queue, family) = match aside {
        None => (gpu.queue, gpu.family),
        Some(_) => gpu.lanes.ok_or(vk::Result::ERROR_FEATURE_NOT_PRESENT)?,
    };
    // Core memory: page binds go to the queue first and signal a timeline
    // value; every batch of this submit waits for it on the GPU, not here.
    // One lock for every submitter (lane thread and old paths), so binds and
    // submits reach the queue in order.
    let at = std::time::Instant::now();
    let _core_submit = crate::guest::core_memory::enabled().then(crate::guest::core_memory::submit_lock);
    let at = submit_part(0, at);
    let bound = if crate::guest::core_memory::enabled() {
        // Frees retired imports the GPU is past; idle ones over the budget.
        crate::guest::core_memory::housekeep(gpu);
        submit_part(1, at);
        crate::guest::core_memory::flush_binds_on(gpu)
    } else {
        None
    };
    // Pages bound beside the main queue have a timeline of their own.
    let new_pages = crate::guest::core_memory::beside::new_pages(gpu);
    let at = std::time::Instant::now();
    // Every batch also signals the next core work value, so a later bind
    // into pages bound before can wait for this work on the GPU.
    let work = if crate::guest::core_memory::enabled() && aside.is_none() {
        crate::guest::core_memory::work_signals(gpu, infos.len() as u64)
    } else {
        None
    };
    // Every batch ends with a barrier from the GPU's writes to the host: the
    // title reads core memory straight, with no readback in between.
    let flush = if crate::guest::core_memory::enabled() && crate::live::on(crate::live::Id::CoreHostBarrier) {
        crate::guest::core_memory::host_flush(gpu, family)
    } else {
        None
    };
    // Title pages on their way into VRAM are copied behind the last work.
    let into_vram = work.and_then(|(_, first)| {
        let last = infos.iter().rposition(|info| info.command_buffer_info_count != 0)?;
        Some((last, first + last as u64, crate::guest::core_memory::hot::copy_for(gpu)?))
    });
    let mut waits: Vec<Vec<vk::SemaphoreSubmitInfo<'_>>> = Vec::new();
    let mut signals: Vec<Vec<vk::SemaphoreSubmitInfo<'_>>> = Vec::new();
    let mut commands: Vec<Vec<vk::CommandBufferSubmitInfo<'_>>> = Vec::new();
    let mut waited: Vec<vk::SubmitInfo2<'_>> = Vec::new();
    let changed = bound.is_some() || new_pages.is_some() || work.is_some() || flush.is_some();
    let skip_zero_cmd_flush = crate::direct::core_label_sched();
    if changed {
        for (i, info) in infos.iter().enumerate() {
            let mut cmds: Vec<vk::CommandBufferSubmitInfo<'_>> = if info.command_buffer_info_count == 0 {
                Vec::new()
            } else {
                // SAFETY: the caller's info points at that many command buffer infos.
                unsafe { std::slice::from_raw_parts(info.p_command_buffer_infos, info.command_buffer_info_count as usize) }.to_vec()
            };
            if let Some((at, _, cmd)) = into_vram
                && at == i
            {
                cmds.push(vk::CommandBufferSubmitInfo::default().command_buffer(cmd));
            }
            if let Some(cmd) = flush
                && (!skip_zero_cmd_flush || info.command_buffer_info_count > 0)
            {
                cmds.push(vk::CommandBufferSubmitInfo::default().command_buffer(cmd));
            }
            commands.push(cmds);
            let mut list: Vec<vk::SemaphoreSubmitInfo<'_>> = if info.wait_semaphore_info_count == 0 {
                Vec::new()
            } else {
                // SAFETY: the caller's info points at that many wait infos.
                unsafe { std::slice::from_raw_parts(info.p_wait_semaphore_infos, info.wait_semaphore_info_count as usize) }.to_vec()
            };
            // The copies are behind all work of the other queue, too.
            let copies = into_vram.filter(|&(at, ..)| at == i);
            if let Some((semaphore, value)) = copies.and_then(|_| crate::guest::core_memory::behind_aside(gpu)) {
                list.push(
                    vk::SemaphoreSubmitInfo::default()
                        .semaphore(semaphore)
                        .value(value)
                        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
                );
            }
            for (semaphore, value) in bound.into_iter().chain(new_pages) {
                list.push(
                    vk::SemaphoreSubmitInfo::default()
                        .semaphore(semaphore)
                        .value(value)
                        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
                );
            }
            waits.push(list);
            let mut out: Vec<vk::SemaphoreSubmitInfo<'_>> = if info.signal_semaphore_info_count == 0 {
                Vec::new()
            } else {
                // SAFETY: the caller's info points at that many signal infos.
                unsafe { std::slice::from_raw_parts(info.p_signal_semaphore_infos, info.signal_semaphore_info_count as usize) }.to_vec()
            };
            if let Some((semaphore, first)) = work {
                out.push(
                    vk::SemaphoreSubmitInfo::default()
                        .semaphore(semaphore)
                        .value(first + i as u64)
                        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
                );
            }
            signals.push(out);
        }
        for (((info, list), out), cmds) in infos.iter().zip(&waits).zip(&signals).zip(&commands) {
            let mut copy = *info;
            copy.command_buffer_info_count = cmds.len() as u32;
            copy.p_command_buffer_infos = cmds.as_ptr();
            copy.wait_semaphore_info_count = list.len() as u32;
            copy.p_wait_semaphore_infos = list.as_ptr();
            copy.signal_semaphore_info_count = out.len() as u32;
            copy.p_signal_semaphore_infos = out.as_ptr();
            waited.push(copy);
        }
    }
    let infos: &[vk::SubmitInfo2<'_>] = if changed { &waited } else { infos };
    let submit = || unsafe { gpu.device.queue_submit2(queue, infos, fence) };
    // How far the card is behind, looked at in front of it.
    let last = work.map_or(0, |(_, first)| first + infos.len() as u64 - 1);
    let done = if last == 0 { 0 } else { crate::guest::core_memory::work_counter(gpu) };
    let at = submit_part(4, at);
    let mut result = submit();
    let took = submit_part(5, at) - at;
    let first = aside.is_none() && PRESENTED.swap(false, Relaxed);
    if bound.is_some() && LAST_BIND.load(Relaxed) & 1 != 0 {
        let of = if first { 0 } else { 2 };
        WINDOW_BINDS[of].fetch_add(1, Relaxed);
        WINDOW_BINDS[of + 1].fetch_add(u64::from(took >= std::time::Duration::from_millis(1)), Relaxed);
    }
    if took >= std::time::Duration::from_millis(1) {
        SUBMIT_PARTS[8].fetch_add(1, Relaxed);
        let now = if last == 0 { 0 } else { crate::guest::core_memory::work_counter(gpu) };
        long_submit(
            took, bound.is_some(), into_vram.is_some(), infos.len(),
            (last.saturating_sub(done), last.saturating_sub(now)), first,
        );
    }
    if crate::image_memory::shared_budget() {
        for _ in 0..2 {
            if !result.is_err_and(|err| matches!(err,
                vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
            )) {
                break;
            }
            // Those results leave the recorded batch and fence intact. In
            // particular, leave the batch's descriptors and owners pinned.
            reclaim_idle_buffers();
            gpu.trim_memory_blocks();
            let n = SUBMIT_RETRIES.fetch_add(1, Relaxed) + 1;
            if crate::image_memory::scratch_budget() && (n <= 4 || n.is_power_of_two()) {
                eprintln!("oldwolf submit memory retry | n={n} result={result:?} live={}", gpu.allocation_count());
            }
            result = submit();
        }
    }
    if let Some((_, value, _)) = into_vram {
        crate::guest::core_memory::hot::copy_went(result.is_ok().then_some(value));
    }
    if let Some((timeline, value)) = aside
        && result.is_ok()
        && crate::guest::core_memory::enabled()
    {
        crate::guest::core_memory::went_aside(gpu, timeline, value);
    }
    if result.is_ok() && flush.is_some() {
        crate::guest::core_memory::HOST_FLUSHES.fetch_add(infos.len() as u64, Relaxed);
    }
    if result.is_err() {
        if let Some((_, first)) = work {
            crate::guest::core_memory::work_unsignal(gpu, first, infos.len() as u64);
        }
    }
    result
}

struct Entry {
    base: u64,
    bytes: u64,
    lease: AddressLease,
    checked_mapping: AtomicU64,
    host: bool,
    sparse: bool,
    raw_root: bool,
    raw_seeded: AtomicBool,
    buffer: Weak<Buffer>,
    hashes: Mutex<BTreeMap<u64, blake3::Hash>>,
    history: Mutex<dirty::History>,
    physical: OnceLock<Vec<(u64, u64, u64)>>,
    last_used: AtomicU64,
    consecutive: AtomicU64,
    writable: AtomicBool,
    /// Placed in VRAM because the GPU writes it (`WRITTEN_BYTES`).
    written_tier: bool,
    /// `OLDWOLF_HOST_WAW`: a host copy that from now on uploads and reads
    /// back through GPU copies instead of its CPU mapping.
    staged: AtomicBool,
}

impl Entry {
    /// Host copy whose uploads and readbacks use the CPU mapping.
    fn host_mapped(&self) -> bool {
        self.host && !self.staged.load(std::sync::atomic::Ordering::Acquire)
    }

    fn unchanged(&self) -> bool {
        if !fast_sync() {
            return self.lease.unchanged();
        }
        let epoch = guest::mapping_epoch();
        if self.checked_mapping.load(Relaxed) == epoch {
            return true;
        }
        if self.lease.unchanged() {
            self.checked_mapping.store(epoch, Relaxed);
            true
        } else {
            false
        }
    }

    fn range_leases(&self) -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        !self.raw_root && !self.sparse && self.base.is_multiple_of(PAGE) && write_watch::enabled()
            && *ON.get_or_init(|| std::env::var_os("OLDWOLF_COPY_RANGE_LEASES").is_some_and(|v| v == "1"))
    }

    fn unchanged_data(&self, range: Range<u64>) -> bool {
        self.unchanged() || (self.range_leases()
            && self.lease.unchanged_subrange(range.start, range.end - range.start))
    }

    fn valid_usage(&self, usage: &Usage) -> bool {
        if self.unchanged() {
            return true;
        }
        if !self.range_leases() {
            return false;
        }
        // Dirty uploads may read complete pages containing the declared
        // bytes. Keep the original generation for those pages as well.
        if !usage.read.iter().chain(&usage.write).all(|range| {
            let end = range.end.min(self.bytes);
            if range.start >= end {
                return true;
            }
            let start = range.start / PAGE * PAGE;
            let end = end.next_multiple_of(PAGE).min(self.bytes);
            self.lease.unchanged_subrange(start, end - start)
        }) {
            return false;
        }
        static RECOVERED: AtomicU64 = AtomicU64::new(0);
        let n = RECOVERED.fetch_add(1, Relaxed) + 1;
        if n.is_power_of_two() {
            eprintln!("oldwolf copy range lease | recovered={n} batch={} guest={:#x}+{:#x}",
                crate::fault::submission_number(), self.base, self.bytes);
        }
        true
    }

    fn touch(&self, frame: u64) {
        let previous = self.last_used.fetch_max(frame, Relaxed);
        if previous < frame {
            if previous + 1 == frame {
                self.consecutive.fetch_add(1, Relaxed);
            } else {
                self.consecutive.store(1, Relaxed);
            }
        }
    }

    fn warm(&self, frame: u64) -> bool {
        !self.writable.load(Relaxed)
            && self.consecutive.load(Relaxed) >= 2
            && frame.saturating_sub(self.last_used.load(Relaxed)) <= 1
    }

    fn warm_written(&self, frame: u64) -> bool {
        self.writable.load(Relaxed)
            && !self.raw_root
            && self.bytes >= WRITTEN_MIN
            && self.consecutive.load(Relaxed) >= 2
            && frame.saturating_sub(self.last_used.load(Relaxed)) <= 1
            // Deferred GPU-only writes exist only in the old copy.
            && !(defer_gpu_only_readback() && guest::gpu_only_copy_range(self.base, self.bytes))
    }

    fn append_spans(&self, range: Range<u64>, mut append: impl FnMut(u64, u64, u64, u64)) {
        let spans = self.physical.get().unwrap_or_else(|| {
            self.physical.get_or_init(|| guest::copy_physical_spans(self.base, self.bytes));
            covered::changed();
            self.physical.get().expect("just made")
        });
        let mut offset = 0;
        for &(section, begin, end) in spans {
            let stop = offset + end - begin;
            let first = range.start.max(offset);
            let last = range.end.min(stop);
            if first < last {
                append(first, section, begin + first - offset, begin + last - offset);
            }
            if stop >= range.end {
                break;
            }
            offset = stop;
        }
    }
}

struct Cached {
    buffer: Arc<Buffer>,
    entry: Arc<Entry>,
    used: u64,
}

type CacheKey = (usize, u32, u64, u64);

/// Compressed binary tree of guest bases, with the maximum covered end
/// cached at each branch. A resolve visits the nearest possible base first
/// and discards whole subtrees whose copies cannot cover the requested end.
pub(crate) struct Cover {
    base: u64,
    end: u64,
    bit: u64,
    contents: CoverContents,
}

enum CoverContents {
    Lengths(BTreeSet<u64>),
    Split([Box<Cover>; 2]),
}

impl Cover {
    pub(crate) fn leaf(base: u64, bytes: u64) -> Box<Self> {
        Box::new(Self {
            base,
            end: base + bytes,
            bit: 0,
            contents: CoverContents::Lengths(BTreeSet::from([bytes])),
        })
    }

    pub(crate) fn insert(mut self: Box<Self>, base: u64, bytes: u64) -> Box<Self> {
        let differing = self.base ^ base;
        let bit = if differing == 0 { 0 } else { 1 << differing.ilog2() };
        if bit > self.bit {
            let end = self.end.max(base + bytes);
            let first = self.base.min(base);
            let leaf = Self::leaf(base, bytes);
            let children = if base & bit == 0 { [leaf, self] } else { [self, leaf] };
            return Box::new(Self { base: first, end, bit, contents: CoverContents::Split(children) });
        }
        match self.contents {
            CoverContents::Lengths(ref mut lengths) => {
                lengths.insert(bytes);
            }
            CoverContents::Split([left, right]) => {
                let children = if base & self.bit == 0 { [left.insert(base, bytes), right] }
                    else { [left, right.insert(base, bytes)] };
                self.contents = CoverContents::Split(children);
            }
        }
        self.base = self.base.min(base);
        self.end = self.end.max(base + bytes);
        self
    }

    pub(crate) fn remove(mut self: Box<Self>, base: u64, bytes: u64) -> Option<Box<Self>> {
        match self.contents {
            CoverContents::Lengths(ref mut lengths) => {
                lengths.remove(&bytes);
                self.end = self.base + lengths.last()?;
            }
            CoverContents::Split([left, right]) => {
                let children = if base & self.bit == 0 {
                    let Some(left) = left.remove(base, bytes) else { return Some(right) };
                    [left, right]
                } else {
                    let Some(right) = right.remove(base, bytes) else { return Some(left) };
                    [left, right]
                };
                self.base = children[0].base;
                self.end = children[0].end.max(children[1].end);
                self.contents = CoverContents::Split(children);
            }
        }
        Some(self)
    }

    pub(crate) fn covering(&self, address: u64, end: u64) -> Option<(u64, u64)> {
        if self.base > address || self.end < end {
            return None;
        }
        match &self.contents {
            CoverContents::Lengths(lengths) => Some((self.base, *lengths.last()?)),
            CoverContents::Split([left, right]) => right.covering(address, end).or_else(|| left.covering(address, end)),
        }
    }
}

#[derive(Default)]
struct Cache {
    entries: BTreeMap<CacheKey, Cached>,
    size_classes: u64,
    reclaim_cursor: Option<CacheKey>,
    covers: BTreeMap<usize, Box<Cover>>,
}

impl Cache {
    fn exact_class(bytes: u64) -> u32 {
        u64::BITS - bytes.saturating_sub(1).leading_zeros()
    }

    fn covering(
        &mut self,
        device: usize,
        address: u64,
        end: u64,
    ) -> Option<(CacheKey, &mut Cached)> {
        let valid = |key: CacheKey, cached: &Cached| {
            end <= key.2 + key.3 && if fast_sync() { cached.entry.unchanged() } else { !cached.buffer.is_dead() }
        };
        if !indexed() {
            return self
                .entries
                .range_mut((device, 0, 0, 0)..=(device, 0, address, u64::MAX))
                .rev()
                .find(|&(key, ref entry)| valid(*key, entry))
                .map(|(&key, entry)| (key, entry));
        }
        if fast_sync() {
            loop {
                let (base, bytes) = self.covers.get(&device)?.covering(address, end)?;
                let key = (device, Self::exact_class(bytes).min(63), base, bytes);
                if self.entries.get(&key).is_some_and(|entry| valid(key, entry)) {
                    return self.entries.get_mut(&key).map(|entry| (key, entry));
                }
                // This address lease was retired by a remap. Keep the Vulkan
                // span alive through existing owners and discard the index key.
                self.remove(&key);
            }
        }
        let mut sizes = self.size_classes;
        let mut best: Option<CacheKey> = None;
        while sizes != 0 {
            let class = sizes.trailing_zeros();
            sizes &= sizes - 1;
            let limit = if class == 63 { u64::MAX } else { 1u64 << class };
            if limit < end - address {
                continue;
            }
            // Preserve the legacy choice of the nearest covering base and,
            // at that base, the largest copy. Bound the search by size class.
            let first = end.saturating_sub(limit).max(best.map_or(0, |key| key.2));
            if let Some((&candidate, _)) = self
                .entries
                .range((device, class, first, 0)..=(device, class, address, u64::MAX))
                .rev()
                .find(|&(key, entry)| valid(*key, entry))
                && best.is_none_or(|key| (candidate.2, candidate.3) > (key.2, key.3))
            {
                best = Some(candidate);
            }
        }
        let key = best?;
        self.entries.get_mut(&key).map(|entry| (key, entry))
    }

    fn key(device: usize, base: u64, bytes: u64) -> CacheKey {
        let class = if indexed() { Self::exact_class(bytes).min(63) } else { 0 };
        (device, class, base, bytes)
    }

    fn insert(&mut self, device: usize, base: u64, bytes: u64, value: Cached) {
        let key = Self::key(device, base, bytes);
        self.size_classes |= 1u64 << key.1;
        if indexed() && fast_sync() && !self.entries.contains_key(&key) {
            let cover = match self.covers.remove(&device) {
                Some(cover) => cover.insert(base, bytes),
                None => Cover::leaf(base, bytes),
            };
            self.covers.insert(device, cover);
        }
        self.entries.insert(key, value);
    }

    fn remove(&mut self, key: &CacheKey) -> Option<Cached> {
        let value = self.entries.remove(key)?;
        let (device, _, base, bytes) = *key;
        if indexed() && fast_sync()
            && let Some(cover) = self.covers.remove(&device).and_then(|cover| cover.remove(base, bytes))
        {
            self.covers.insert(device, cover);
        }
        Some(value)
    }
}

static LIVE: Mutex<BTreeMap<u64, Arc<Entry>>> = Mutex::new(BTreeMap::new());
static CACHE: std::sync::LazyLock<Mutex<Cache>> =
    std::sync::LazyLock::new(|| Mutex::new(Cache::default()));

/// Whether `[address, address + size)` overlaps any live owned `copy_backing`
/// buffer (by VA or physical section alias). Lock-free fast path when no owned
/// copies exist (typical under `OLDWOLF_CORE_MEMORY=1`).
pub(crate) fn overlaps_live_copy(address: u64, size: u64) -> bool {
    if !enabled() || size == 0 || (COPIES[0].load(Relaxed) == 0 && COPIES[1].load(Relaxed) == 0) {
        return false;
    }
    let Some(end) = address.checked_add(size) else {
        return true;
    };
    if crate::live::on(crate::live::Id::CopiesByPlace) {
        return covered::ask(living_spans, |covered| {
            covered.over(0, address, end)
                || covered.has_sections()
                    && guest::copy_physical_spans(address, size)
                        .iter()
                        .any(|&(section, start, stop)| section != 0 && covered.over(section, start, stop))
        });
    }
    let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    if live.is_empty() {
        return false;
    }
    let mut phys_spans: Option<Vec<(u64, u64, u64)>> = None;
    for entry in live.values() {
        if entry.buffer.strong_count() == 0 {
            continue;
        }
        if entry.base < end && entry.base.saturating_add(entry.bytes) > address {
            return true;
        }
        if let Some(entry_phys) = entry.physical.get() {
            let spans = phys_spans.get_or_insert_with(|| guest::copy_physical_spans(address, size));
            for &(g1, s1, e1) in spans.iter() {
                if g1 == 0 {
                    continue;
                }
                if entry_phys
                    .iter()
                    .any(|&(g2, s2, e2)| g1 == g2 && s1 < e2 && s2 < e1)
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Where all living copies lie, in the title's addresses (section zero) and in
/// sections.
fn living_spans() -> Vec<(u64, u64, u64)> {
    let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    let mut spans = Vec::with_capacity(2 * live.len());
    for entry in live.values().filter(|entry| entry.buffer.strong_count() != 0) {
        spans.push((0, entry.base, entry.base.saturating_add(entry.bytes)));
        spans.extend(entry.physical.get().into_iter().flatten().filter(|span| span.0 != 0));
    }
    spans
}

pub(crate) fn trace_root_fault() {
    raw_root::flush_trace("fault");
}

#[cfg(test)]
pub(crate) fn advance_test_frame() {
    FRAME.fetch_add(1, Relaxed);
}

pub(crate) fn frame_number() -> u64 {
    FRAME.load(Relaxed)
}

#[cfg(test)]
pub(crate) fn end_frame_for_test() {
    FRAME.fetch_add(1, Relaxed);
}

pub(crate) fn frame(world: bool) {
    crate::live::frame_boundary();
    if enabled() {
        raw_root::flush_trace("present");
        FRAMES.fetch_add(1, Relaxed);
        FRAME.fetch_add(1, Relaxed);
        timing::frame(world);
    }
}

pub(crate) fn report(gpu: &Gpu) {
    if !enabled() {
        return;
    }
    crate::status::report_skips();
    crate::status::report_pipeline_misses();
    let (frames, up, down, cpu) = (
        FRAMES.swap(0, Relaxed),
        UPLOAD.swap(0, Relaxed),
        READBACK.swap(0, Relaxed),
        COMMITTED.swap(0, Relaxed),
    );
    let cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let idle = cache
        .entries
        .values()
        .filter(|e| Arc::strong_count(&e.buffer) == 1);
    let (idle_objects, idle_bytes) = idle.fold((0, 0), |(count, bytes), e| {
        (count + 1, bytes + e.buffer.size)
    });
    drop(cache);
    let phase_times = timing::report();
    let root_write_trim_bytes = ROOT_WRITE_TRIM.swap(0, Relaxed);
    let live_root_bytes = ROOT_COPY_BYTES.load(Relaxed);
    let created_root_host_bytes = ROOT_HOST_CREATED_BYTES.load(Relaxed);
    let reported_room = if vram_headroom_active() {
        refresh_local_room(gpu)
    } else {
        local_room()
    };
    let local_room_mib = (reported_room != u64::MAX).then(|| reported_room >> 20);
    let local_wait_mib = image_reclaim().div_ceil(1 << 20);
    let (faults, fallback) = write_watch::take_stats();
    let fallback_breakdown = write_watch::take_fallback_breakdown();
    let fallback_dedup_saved = dirty::take_dedup_saved_bytes();
    let [local_images, host_images] = crate::image::copied_image_stats();
    let compared = DELTA_COMPARED.swap(0, Relaxed);
    let payload = DELTA_PAYLOAD.swap(0, Relaxed);
    let gathers = DELTA_GATHERS.swap(0, Relaxed);
    let mapped_compare = MAPPED_COMPARE.swap(0, Relaxed);
    let readback_breakdown = READBACK_BREAKDOWN.each_ref().map(|count| count.swap(0, Relaxed));
    let discovery = DISCOVERY_WORK.each_ref().map(|count| count.swap(0, Relaxed));
    let cpu_prefix = CPU_PREFIX.each_ref().map(|count| count.swap(0, Relaxed));
    let probes = DESCRIPTOR_PROBES.each_ref().map(|count| count.swap(0, Relaxed));
    let stale = STALE_DESCRIPTORS.each_ref().map(|count| count.load(Relaxed));
    let (arm_fail_reasons, sync_restored_arms) = write_watch::take_arm_fail_reasons();
    let (skip_cs, skip_gfx) = crate::direct::skip::totals();
    let per_frame = |bytes: u64| if frames == 0 { "n/a".into() } else { (bytes / frames).to_string() };
    eprintln!(
        "oldwolf copy backing | images_vram={local_images:?} images_host={host_images:?} vram=({}, {}) host=({}, {}) evictions={} idle=({idle_objects}, {idle_bytes}) frames={frames} upload_bytes/frame={} readback_bytes/frame={} published_bytes/frame={} totals=({up}, {down}, {cpu}) delta_totals=({compared},{payload},{gathers}) mapped_compare_bytes={mapped_compare} readback_exact_bitmap_gather_deferred={readback_breakdown:?} discovery_batches_commands_static_dynamic_copies={discovery:?} cpu_prefix_batches_commands={cpu_prefix:?} descriptor_probes_miss_hit={probes:?} stale_static_dynamic={stale:?} write_faults={faults} fallback_group_uses={fallback} fallback_no_group_arm_tex={fallback_breakdown:?} arm_fail_inc_unarm_cold_lock={arm_fail_reasons:?} sync_restored_arms={sync_restored_arms} skip_cs_gfx=({skip_cs},{skip_gfx}) fallback_dedup_saved_bytes={fallback_dedup_saved} local_room_mib={local_room_mib:?} local_wait_mib={local_wait_mib} root_write_trim_bytes={root_write_trim_bytes} root_copy_live_bytes={live_root_bytes} root_copy_host_created_bytes={created_root_host_bytes} {phase_times}",
        COPIES[0].load(Relaxed),
        BYTES[0].load(Relaxed),
        COPIES[1].load(Relaxed),
        BYTES[1].load(Relaxed),
        EVICTIONS.load(Relaxed),
        per_frame(up),
        per_frame(down),
        per_frame(cpu),
    );
    if guest::core_memory::enabled() {
        use guest::core_memory as core;
        let (faults, marks, detiles, rearm_ms, refused) = guest::core_textures::stats();
        eprintln!(
            "oldwolf core memory | frames={frames} imports={} import_failures={} imported_bytes={} live_import_bytes={} held_released={} evicted={} evicted_bytes={} evict_pinned={} retired_freed={} placed_bytes={} sparse_buffers={} binds={} bind_calls={} rebind_waits={} host_flushes={} snapshot_builds={} cold_ms_snapshot/import/first_use/place={:.1}/{:.1}/{:.1}/{:.1} tex_faults={faults} tex_stream_marks={marks} tex_detiles={detiles} tex_rearm_ms={rearm_ms:.2} tex_refused={refused}",
            core::IMPORTS.load(Relaxed),
            core::IMPORT_FAILURES.load(Relaxed),
            core::IMPORTED_BYTES.load(Relaxed),
            core::LIVE_BYTES.load(Relaxed),
            core::HELD_RELEASED.load(Relaxed),
            core::EVICTED.load(Relaxed),
            core::EVICTED_BYTES.load(Relaxed),
            core::EVICT_PINNED.load(Relaxed),
            core::RETIRED_FREED.load(Relaxed),
            core::PLACED_BYTES.load(Relaxed),
            core::SPARSE_BUFFERS.load(Relaxed),
            core::BINDS.load(Relaxed),
            core::BIND_CALLS.load(Relaxed),
            core::REBIND_WAITS.load(Relaxed),
            core::HOST_FLUSHES.load(Relaxed),
            core::SNAPSHOT_BUILDS.load(Relaxed),
            core::SNAPSHOT_NS.load(Relaxed) as f64 / 1e6,
            core::IMPORT_NS.load(Relaxed) as f64 / 1e6,
            core::FIRST_USE_NS.load(Relaxed) as f64 / 1e6,
            core::PLACE_NS.load(Relaxed) as f64 / 1e6,
        );
    }
    if crate::image_memory::shared_budget() {
        use crate::gpu::AllocationKind as Kind;
        let sampled = crate::image::budget_image_bytes(false);
        let targets = crate::image::budget_image_bytes(true);
        let private = crate::pipeline_cache::process_private_bytes().map(|bytes| bytes >> 20);
        let nonlocal: Vec<_> = (0..gpu.memory.memory_heap_count)
            .filter(|&i| !gpu.memory.memory_heaps[i as usize].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .filter_map(|i| gpu.heap_usage_and_budget(i))
            .collect();
        let (watch_groups, watch_aliases) = write_watch::metadata_counts();
        let xmem = guest::mapped_section_budget_stats();
        let scratch_stats = crate::image_memory::scratch_budget().then(|| {
            let detile = crate::direct::detile_stats();
            let compute = crate::direct::compute_memory_stats();
            let targets = crate::direct::target_stats();
            let xmem_charge = victory_hle::oldwolf_graphics::xmem_commit_bytes();
            let census = crate::memory_census::enabled().then(|| {
                let bytes = crate::memory_census::sample();
                let known_private = bytes.title_private + bytes.vulkan_private + bytes.heap_base_private;
                let known_percent = crate::pipeline_cache::process_private_bytes().filter(|&p| p != 0)
                    .map(|private| known_private.saturating_mul(100) / private);
                eprintln!(
                    "oldwolf private memory | process_heaps={} default_heap_committed_bytes={:?} largest_unattributed(base,commit,protect)={:x?}",
                    bytes.heaps_seen, bytes.default_heap_committed, bytes.largest_other,
                );
                format!(
                    " va_private_title_vk_heap_other_bytes=({},{},{},{}) va_mapped_section_image_bytes=({},{}) known_private_percent={known_percent:?}",
                    bytes.title_private, bytes.vulkan_private, bytes.heap_base_private, bytes.other_private,
                    bytes.section_mapped, bytes.image_mapped,
                )
            }).unwrap_or_default();
            format!(
                " host_scratch_peak_bytes={} detile_jobs_bytes_max_passes={detile:?} deferred_bound_targets={targets:?} compute_recipes_live_spirv_bytes={compute:?} xmem_charge_freed_bytes={xmem_charge:?}{census} memory_waits={}",
                gpu.host_scratch_peak(),
                MEMORY_WAITS.load(Relaxed),
            )
        }).unwrap_or_default();
        eprintln!(
            "oldwolf copy budget | targets_bytes={targets:?} sampled_bytes={sampled:?} copy_bytes=({}, {}) scratch_bytes=({}, {}) aux_buffer_blocks_bytes={} mapped_blocks_bytes={} primary_budget_mib={} room_mib={local_room_mib:?} nonlocal_usage_budget={nonlocal:?} private_mib={private:?} xmem_reserved_observed_bytes={xmem:?} stage_peak_bytes={} exact_snapshot_peak_bytes={} copy_history_blocks={} watch_groups={watch_groups} watch_aliases={watch_aliases} pressure_mip_images={} submit_retries={}{scratch_stats}",
            BYTES[0].load(Relaxed),
            BYTES[1].load(Relaxed),
            gpu.allocation_bytes(Kind::Scratch),
            gpu.allocation_bytes(Kind::ScratchHost),
            gpu.allocation_bytes(Kind::LocalBuffer),
            gpu.allocation_bytes(Kind::MappedBuffer),
            PRIMARY_BUDGET.load(Relaxed) >> 20,
            STAGING_PEAK.swap(0, Relaxed),
            PUBLISH_SNAPSHOT_PEAK.swap(0, Relaxed),
            dirty::history_blocks(),
            crate::direct::pressure_mip_images(),
            SUBMIT_RETRIES.load(Relaxed),
        );
    }

}

fn evict_bounded(cache: &mut Cache, pressure: bool) {
    use std::ops::Bound::{Excluded, Unbounded};
    let frame = FRAME.load(Relaxed);
    let mut page = Vec::with_capacity(256);
    if let Some(cursor) = cache.reclaim_cursor {
        page.extend(cache.entries.range((Excluded(cursor), Unbounded)).take(256));
        page.extend(cache.entries.range(..=cursor).take(256 - page.len()));
    } else {
        page.extend(cache.entries.iter().take(256));
    }
    if let Some(&(&key, _)) = page.last() {
        cache.reclaim_cursor = Some(key);
    }
    let mut victims = page.into_iter().filter_map(|(&key, value)| {
        let last = value.entry.last_used.load(Relaxed).max(value.used);
        let age = frame.saturating_sub(last);
        (Arc::strong_count(&value.buffer) == 1
            && (age >= if pressure { 2 } else { COLD_FRAMES } || !value.entry.unchanged()))
            .then_some((!pressure || value.entry.host, last, key))
    }).collect::<Vec<_>>();
    victims.sort_unstable();
    let mut reclaimed = 0u64;
    for (_, _, key) in victims.into_iter().take(if pressure { 256 } else { 48 }) {
        if let Some(value) = cache.remove(&key) {
            crate::fault::disposition(value.buffer.handle, "evicted-copy");
            EVICTIONS.fetch_add(1, Relaxed);
            EVICT_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
            reclaimed += value.buffer.size;
            if reclaimed >= (64 << 20) {
                break;
            }
        }
    }
}

fn evict(cache: &mut Cache, pressure: bool) {
    if crate::image_memory::shared_budget() && residency() {
        evict_bounded(cache, pressure);
        return;
    }
    let frame = FRAME.load(Relaxed);
    let lru = residency();
    let mut candidates = cache
        .entries
        .iter()
        .filter(|(_, value)| {
            Arc::strong_count(&value.buffer) == 1
                && (!lru
                    || frame.saturating_sub(value.entry.last_used.load(Relaxed).max(value.used))
                        >= COLD_FRAMES)
        })
        .map(|(&key, value)| {
            (
                if lru {
                    value.entry.last_used.load(Relaxed).max(value.used)
                } else {
                    value.used
                },
                key,
                value.buffer.size,
            )
        })
        .collect::<Vec<_>>();
    let mut bytes = candidates.iter().map(|v| v.2).sum::<u64>();
    let mut count = candidates.len();
    candidates.sort_unstable();
    let mut reclaimed = 0;
    for (_, key, size) in candidates {
        if (pressure && lru && reclaimed >= (64 << 20))
            || (!pressure && bytes <= CACHE_BYTES && count <= CACHE_OBJECTS)
        {
            break;
        }
        if let Some(value) = cache.remove(&key) {
            crate::fault::disposition(value.buffer.handle, "evicted-copy");
            EVICT_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
        reclaimed += size;
        EVICTIONS.fetch_add(1, Relaxed);
        count -= 1;
        bytes -= size;
    }
}

pub(crate) fn reclaim_idle_buffers() {
    if residency() {
        let _time = timing::measure(timing::Phase::Residency);
        evict(&mut CACHE.lock().unwrap_or_else(|e| e.into_inner()), true);
    }
}

/// Idle buffer reclaim that does not wait for `CACHE`. The buffers that go lock
/// the memory pools: never call it with a pool locked (`Gpu::pools_unlocked`).
pub(crate) fn try_reclaim_idle_buffers() {
    if residency()
        && let Ok(mut cache) = CACHE.try_lock()
    {
        evict(&mut cache, true);
    }
}

/// Evicts every currently idle cached copy buffer (`Arc::strong_count == 1`),
/// scanning the full cache without the per-pass 64 MiB cap or frame age gate.
/// Returns the bytes freed.
pub(crate) fn reclaim_all_idle_buffers() -> u64 {
    let mut dropped = Vec::new();
    let mut freed = 0u64;
    {
        let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<CacheKey> = cache
            .entries
            .iter()
            .filter_map(|(&key, value)| {
                (Arc::strong_count(&value.buffer) == 1).then_some(key)
            })
            .collect();
        for key in keys {
            if let Some(value) = cache.remove(&key) {
                crate::fault::disposition(value.buffer.handle, "evicted-copy-oom");
                EVICTIONS.fetch_add(1, Relaxed);
                EVICT_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
                freed = freed.saturating_add(value.buffer.size);
                dropped.push(value);
            }
        }
    }
    drop(dropped);
    freed
}

pub(crate) fn trim(gpu: &Gpu) {
    if enabled() {
        let _time = timing::measure(timing::Phase::Residency);
        let room = sample_budget(gpu);
        if residency() {
            BUFFER_ROOM.store(room.unwrap_or(u64::MAX), Relaxed);
            if can_place_local(LOCAL_WANTED.load(Relaxed)) {
                LOCAL_WANTED.store(0, Relaxed);
            }
            if !FRAME.load(Relaxed).is_multiple_of(TRIM_INTERVAL) {
                return;
            }
        }
        let pressure = room.is_some_and(|room| room < trim_pressure_threshold(vram_floor()))
            || (crate::image_memory::shared_budget() && (BYTES[1].load(Relaxed) > MAX_HOST_COPIES
                || crate::pipeline_cache::process_private_bytes().is_some_and(|bytes| bytes >= (14 << 30))));
        evict(
            &mut CACHE.lock().unwrap_or_else(|e| e.into_inner()),
            pressure,
        );
        if pressure && crate::image_memory::shared_budget() {
            gpu.trim_memory_blocks();
        }
    }
}

fn live(id: u64) -> Option<Arc<Entry>> {
    if id == 0 {
        return None;
    }
    LIVE.lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&id)
        .cloned()
}

/// `OLDWOLF_RENEW_COPY_LEASES=0` = old path: a command whose guest memory the
/// title remapped after recording was dropped at submission ("guest copy VA
/// changed"). The console GPU reads through the mapping live at execution, so
/// the copy is refreshed from the new mapping instead. fps19-01/fps5-01: the
/// first drops of a scene load lost argument setup and ~1000 mesh draws.
fn renew_leases() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_RENEW_COPY_LEASES").is_none_or(|v| v != "0"))
}

/// Whether a remapped range can be read again: every byte must be mapped.
fn renewable(kind: guest::GuestRangeKind, sparse: bool) -> bool {
    use guest::GuestRangeKind as K;
    matches!(kind, K::LiveXMem | K::HostCommitted | K::HostReadOnly) || (sparse && kind == K::PartialXMem)
}

impl Entry {
    /// The same copy under the current mapping, with no upload history: the
    /// next use reads its ranges from title memory again. In-flight batches
    /// keep the old entry, whose stale lease already stops their publication.
    fn renewed(&self) -> Self {
        Self {
            base: self.base,
            bytes: self.bytes,
            lease: AddressLease::capture(self.base, self.bytes),
            checked_mapping: AtomicU64::new(u64::MAX),
            host: self.host,
            sparse: self.sparse,
            raw_root: self.raw_root,
            raw_seeded: AtomicBool::new(false),
            buffer: self.buffer.clone(),
            hashes: Mutex::default(),
            history: Mutex::default(),
            physical: OnceLock::new(),
            last_used: AtomicU64::new(self.last_used.load(Relaxed)),
            consecutive: AtomicU64::new(self.consecutive.load(Relaxed)),
            writable: AtomicBool::new(self.writable.load(Relaxed)),
            written_tier: self.written_tier,
            staged: AtomicBool::new(self.staged.load(std::sync::atomic::Ordering::Acquire)),
        }
    }
}

/// `live(id)` for a command being submitted. The submission holds the title
/// mapping lock, so a lease renewed here stays current until it is recorded.
fn live_for_submission(id: u64) -> Option<Arc<Entry>> {
    let entry = live(id)?;
    if !renew_leases() || entry.unchanged() || entry.raw_root
        // Deferred GPU-only writes exist only in the copy; a full refresh
        // would replace them with older title bytes.
        || guest::gpu_only_copy_range(entry.base, entry.bytes)
        || !renewable(guest::classify_guest_range(entry.base, entry.bytes), entry.sparse)
    {
        return Some(entry);
    }
    let renewed = Arc::new(entry.renewed());
    let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    // Released meanwhile: keep the registry's accounting untouched.
    let slot = live.get_mut(&id)?;
    *slot = renewed.clone();
    covered::changed();
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() {
        eprintln!("oldwolf copy lease renewed | n={n} copy={id} guest={:#x}+{:#x}", renewed.base, renewed.bytes);
    }
    Some(renewed)
}

pub(crate) fn current(id: u64) -> bool {
    id == 0
        || remembered::<0>([id, guest::mapping_epoch(), evict_epoch()], || {
            live(id).is_some_and(|entry| entry.unchanged())
        })
}

/// Answers that hold until their key changes, per thread: every descriptor
/// slot asks about its copy, and `LIVE` is one lock for all record threads.
/// The key is read before the check, so a change in between misses next time.
/// `OLDWOLF_COPY_CHECK_MEMO=0` asks `LIVE` every time.
fn remembered<const KIND: usize>(key: [u64; 3], check: impl FnOnce() -> bool) -> bool {
    use std::cell::Cell;
    const SLOTS: usize = 4096;
    thread_local! {
        static SEEN: [Box<[Cell<[u64; 3]>]>; 2] =
            std::array::from_fn(|_| (0..SLOTS).map(|_| Cell::new([0; 3])).collect());
    }
    // Live: a slot holds only a key whose check held, so slots left from
    // before a flip stay right.
    if !crate::live::on(crate::live::Id::CopyCheckMemo) {
        return check();
    }
    SEEN.with(|seen| {
        let slot = &seen[KIND][key[0] as usize % SLOTS];
        slot.get() == key || {
            let holds = check();
            if holds {
                slot.set(key);
            }
            holds
        }
    })
}

pub(crate) fn cpu_address(id: u64) -> Option<u64> {
    live(id)
        .filter(|entry| entry.unchanged())
        .map(|entry| entry.base)
}

pub(crate) fn release(id: u64) {
    if id != 0
        && let Some(entry) = LIVE.lock().unwrap_or_else(|e| e.into_inner()).remove(&id)
    {
        covered::changed();
        let index = usize::from(entry.host);
        COPIES[index].fetch_sub(1, Relaxed);
        BYTES[index].fetch_sub(entry.bytes, Relaxed);
        if entry.written_tier {
            WRITTEN_BYTES.fetch_sub(entry.bytes, Relaxed);
        }
        if entry.raw_root {
            ROOT_COPY_BYTES.fetch_sub(entry.bytes, Relaxed);
        }
        EVICT_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
}

pub(crate) fn resolve(gpu: &Arc<Gpu>, address: u64, length: u64) -> Result<(Arc<Buffer>, u64)> {
    if let Some(binding) = crate::guest::core_memory::resolve(gpu, address, length) {
        return Ok(binding);
    }
    resolve_copy(gpu, address, length, None)
}

pub(crate) fn resolve_root(
    gpu: &Arc<Gpu>, address: u64, length: u64, resource_base: u64, writable: bool, raw: Option<(u64, u64)>,
) -> Result<(Arc<Buffer>, u64)> {
    // Core memory: the title's own pages, imported once; no copy to keep.
    if let Some(binding) = crate::guest::core_memory::resolve(gpu, address, length) {
        return Ok(binding);
    }
    let end = address.checked_add(length).context("root copy range overflow")?;
    let aligned = address / WINDOW * WINDOW;
    let canonical = if let Some((base, stop)) = raw {
        base..stop
    } else if resource_base < address && length >= (4 << 20)
        && end - resource_base <= (256 << 20)
    {
        resource_base..end
    } else if end <= aligned + WINDOW {
        aligned..aligned + WINDOW
    } else {
        address..end
    };
    let (base, stop) = if guest::root_range_access(canonical.start, canonical.end - canonical.start, writable) {
        (canonical.start, canonical.end)
    } else {
        ensure!(guest::root_range_access(address, length, writable),
            "root copy {address:#x}+{length:#x} crosses inaccessible bytes");
        (address, end)
    };
    resolve_copy(gpu, address, length, Some((base, stop - base, raw.is_some())))
}

fn resolve_copy(
    gpu: &Arc<Gpu>, address: u64, length: u64, root: Option<(u64, u64, bool)>,
) -> Result<(Arc<Buffer>, u64)> {
    let _time = timing::measure(timing::Phase::Resolve);
    let end = address
        .checked_add(length)
        .context("guest copy range overflow")?;
    ensure!(length != 0, "empty guest copy");
    let device = Arc::as_ptr(gpu).addr();
    let stamp = TICK.fetch_add(1, Relaxed) + 1;
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let policy = residency();
    if policy && !BUDGET_SAMPLED.swap(true, Relaxed) {
        let room = sample_budget(gpu);
        BUFFER_ROOM.store(room.unwrap_or(u64::MAX), Relaxed);
    }
    let frame = FRAME.load(Relaxed);
    let raw_root = root.is_some_and(|(_, _, raw)| raw);
    let mut promote = None;
    let mut written_tier = false;
    let cached = match root {
        Some((base, bytes, true)) => {
            let key = Cache::key(device, base, bytes);
            // A covering copy can be larger, start at a different guest VA,
            // or use ordinary dirty-page history. Keep raw roots on their
            // canonical window so every byte they can address is refreshed.
            cache.entries.get_mut(&key)
                .filter(|entry| entry.entry.raw_root && entry.entry.unchanged())
                .map(|entry| (key, entry))
        }
        _ => cache.covering(device, address, end),
    };
    if let Some(((_, _, base, bytes), cached)) = cached {
        cached.used = if policy { frame } else { stamp };
        if root.is_none() && !cached.entry.raw_root && policy && cached.entry.host && cached.entry.warm(frame)
            && {
                if vram_headroom_active() {
                    refresh_local_room(gpu);
                }
                can_place_local(bytes)
            }
            && (!crate::fault::strict_lifetime() || Arc::strong_count(&cached.buffer) == 1)
        {
            promote = Some((base, bytes, cached.entry.sparse, cached.buffer.clone()));
        } else if written_copies_local() && policy && cached.entry.host && cached.entry.warm_written(frame)
            && !crate::fault::strict_lifetime()
            // Ask the driver only when the room known from this frame allows it.
            && can_place_written(bytes)
            && {
                refresh_local_room(gpu);
                can_place_written(bytes)
            }
        {
            written_tier = true;
            promote = Some((base, bytes, cached.entry.sparse, cached.buffer.clone()));
        } else {
            return Ok((cached.buffer.clone(), address - base));
        }
    }

    // Share small views on a committed guest window. Larger resources use
    // the requested span and can also serve contained views.
    let readable = |base, bytes| {
        matches!(
            guest::classify_guest_range(base, bytes),
            GuestRangeKind::LiveXMem | GuestRangeKind::HostCommitted | GuestRangeKind::HostReadOnly
        )
    };
    let aligned = address / WINDOW * WINDOW;
    let aligned_end = end
        .checked_next_multiple_of(WINDOW)
        .context("guest copy alignment")?;
    let (base, bytes, sparse) = if let Some((base, bytes, sparse, _)) = &promote {
        (*base, *bytes, *sparse)
    } else if let Some((base, bytes, _)) = root {
        (base, bytes, false)
    } else if aligned_end - aligned <= WINDOW && readable(aligned, WINDOW) {
        (aligned, WINDOW, false)
    } else {
        let page = address / PAGE * PAGE;
        let page_end = end
            .checked_next_multiple_of(PAGE)
            .context("guest copy page alignment")?;
        if readable(page, page_end - page) {
            (page, page_end - page, false)
        } else {
            let sparse = matches!(
                guest::classify_guest_range(address, length),
                GuestRangeKind::PartialXMem
            );
            ensure!(
                sparse || readable(address, length),
                "guest copy {address:#x}+{length:#x} crosses inaccessible bytes"
            );
            (address, length, sparse)
        }
    };
    if raw_root && ROOT_COPY_BYTES.load(Relaxed).saturating_add(bytes) > ROOT_COPY_LIMIT {
        evict(&mut cache, true);
        ensure!(ROOT_COPY_BYTES.load(Relaxed).saturating_add(bytes) <= ROOT_COPY_LIMIT,
            "live raw root copy budget exhausted");
    }
    let reserve = trim_pressure_threshold(vram_floor());
    let mut prefer_local = if policy {
        if vram_headroom_active() {
            refresh_local_room(gpu);
        }
        written_tier || can_place_local(bytes)
    } else {
        gpu.primary_vram()
            .and_then(|(heap, _)| gpu.heap_room(heap))
            .is_none_or(|room| headroom_floor_allows(room, bytes, reserve))
            && BYTES[0].load(Relaxed) + bytes <= MAX_LOCAL_COPIES
    };
    if !policy && !prefer_local {
        evict(&mut cache, true);
        prefer_local = gpu
            .primary_vram()
            .and_then(|(heap, _)| gpu.heap_room(heap))
            .is_none_or(|free| headroom_floor_allows(free, bytes, reserve))
            && BYTES[0].load(Relaxed) + bytes <= MAX_LOCAL_COPIES;
    }
    let padded = bytes
        .checked_next_multiple_of(4)
        .context("guest copy Vulkan alignment")?;
    let usage = vk::BufferUsageFlags::VERTEX_BUFFER
        | vk::BufferUsageFlags::INDEX_BUFFER
        | vk::BufferUsageFlags::INDIRECT_BUFFER
        | vk::BufferUsageFlags::UNIFORM_BUFFER;
    let local = if prefer_local {
        match Buffer::with_usage(gpu, padded, Placement::CopyLocal, usage) {
            Ok(buffer) => Some(buffer),
            Err(error) if !crate::guest::is_device_lost(&error) => None,
            Err(error) => return Err(error),
        }
    } else {
        None
    };
    let host = local.is_none();
    written_tier &= !host;
    let mut buffer = if let Some(local) = local {
        local
    } else if let Some((base, _, _, buffer)) = promote {
        if !crate::image_memory::shared_budget() {
            BUFFER_ROOM.store(0, Relaxed);
        }
        return Ok((buffer, address - base));
    } else {
        let allocate = || Buffer::with_usage(gpu, padded, Placement::CopyHost, usage);
        if crate::image_memory::shared_budget() {
            if BYTES[1].load(Relaxed) + bytes > MAX_HOST_COPIES {
                evict(&mut cache, true);
                gpu.trim_memory_blocks();
            }
            match allocate() {
                Ok(buffer) => buffer,
                Err(error) if allocation_error(&error) => {
                    for _ in 0..4 {
                        evict(&mut cache, true);
                    }
                    gpu.trim_memory_blocks();
                    allocate().with_context(|| format!("first host copy allocation failed: {error:#}"))?
                }
                Err(error) => return Err(error),
            }
        } else {
            ensure!(
                BYTES[1].load(Relaxed) + bytes <= MAX_HOST_COPIES,
                "owned system-memory copy budget exhausted"
            );
            allocate()?
        }
    };
    buffer.copy_id = stamp;
    crate::fault::title_range(buffer.handle, base, bytes);
    let buffer = Arc::new(buffer);
    if raw_root {
        ROOT_COPY_BYTES.fetch_add(bytes, Relaxed);
        if host {
            ROOT_HOST_CREATED_BYTES.fetch_add(bytes, Relaxed);
        }
    }
    let entry = Arc::new(Entry {
        base,
        bytes,
        lease: AddressLease::capture(base, bytes),
        checked_mapping: AtomicU64::new(u64::MAX),
        host,
        sparse,
        raw_root,
        raw_seeded: AtomicBool::new(false),
        buffer: Arc::downgrade(&buffer),
        hashes: Mutex::default(),
        history: Mutex::default(),
        physical: OnceLock::new(),
        last_used: AtomicU64::new(0),
        consecutive: AtomicU64::new(0),
        writable: AtomicBool::new(written_tier),
        written_tier,
        staged: AtomicBool::new(false),
    });
    if written_tier {
        WRITTEN_BYTES.fetch_add(bytes, Relaxed);
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Relaxed) + 1;
        if n <= 32 || n.is_power_of_two() {
            eprintln!("oldwolf written copy moved to VRAM | n={n} copy={stamp} guest={base:#x}+{bytes:#x} total_mib={} room_mib={}",
                WRITTEN_BYTES.load(Relaxed) >> 20, local_room() >> 20);
        }
    }
    LIVE.lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(stamp, entry.clone());
    covered::changed();
    COPIES[usize::from(host)].fetch_add(1, Relaxed);
    BYTES[usize::from(host)].fetch_add(bytes, Relaxed);
    cache.insert(
        device,
        base,
        bytes,
        Cached {
            buffer: buffer.clone(),
            entry,
            used: if policy { frame } else { stamp },
        },
    );
    if !policy && cache.entries.len().is_multiple_of(64) {
        evict(&mut cache, false);
    }
    Ok((buffer, address - base))
}

#[derive(Default)]
struct Usage {
    read: Vec<Range<u64>>,
    write: Vec<Range<u64>>,
    first_read_cmd: Option<usize>,
    first_write_cmd: Option<usize>,
    explicit_write: bool,
    force_publish: bool,
    // Retain even if a descriptor is replaced before these commands submit.
    backing: Option<Arc<Buffer>>,
    entry: Option<Arc<Entry>>,
    /// Recorded with an upload or readback through the CPU mapping.
    mapped: bool,
}

#[derive(Debug)]
pub(crate) struct CopyAlias {
    ids: [u64; 2],
    guest: [Option<(u64, u64)>; 2],
    physical: [Range<u64>; 2],
    section: u64,
    write: [bool; 2],
    split_at: Option<usize>,
}

impl CopyAlias {
    pub(crate) fn split_at(&self) -> Option<usize> {
        self.split_at
    }

    fn report(&self, single_command: bool) {
        static SAMPLES: AtomicU64 = AtomicU64::new(0);
        let n = SAMPLES.fetch_add(1, Relaxed) + 1;
        if n <= 32 || n.is_power_of_two() {
            eprintln!("oldwolf copy alias | n={n} single_command={single_command} {self}");
        }
    }
}

impl std::fmt::Display for CopyAlias {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "copies={:?} guest(base,length)={:x?} physical={:x?} section={} writes={:?}",
            self.ids, self.guest, self.physical, self.section, self.write)
    }
}

impl std::error::Error for CopyAlias {}

#[derive(Debug)]
pub(crate) struct LabelBoundary;

impl std::fmt::Display for LabelBoundary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("guest label write requires a submission boundary")
    }
}

impl std::error::Error for LabelBoundary {}

pub(crate) fn is_submission_boundary(error: &anyhow::Error) -> bool {
    error.is::<CopyAlias>() || error.is::<LabelBoundary>()
}



// Only direct arena entries may represent multiple physical sections.
const ARENA_SPANS: u64 = u64::MAX;

#[derive(Default)]
struct InPlaceUsage {
    bytes: u64,
    write: bool,
    first_read_cmd: Option<usize>,
    first_write_cmd: Option<usize>,
}

#[derive(Default, Clone, Copy)]
struct BatchCommands {
    read: Option<usize>,
    write: Option<usize>,
}

fn note_cmd(slot: &mut Option<usize>, cmd: Option<usize>) {
    if let Some(cmd) = cmd {
        *slot = Some(slot.map_or(cmd, |prev| prev.min(cmd)));
    }
}

#[derive(Default)]
pub(crate) struct Batch(
    BTreeMap<u64, Usage>,
    BTreeMap<(u64, u64, u64), InPlaceUsage>,
    BatchCommands,
    // OLDWOLF_GPU_READ_NO_DRAIN only: (command, copy id, local range) of each
    // copy read, so a command's GPU reads are matched to its own copy uses.
    Vec<(usize, u64, Range<u64>)>,
    // Core-memory guest-VA buffer/texture/root uses (start -> (max_bytes, write)).
    // Tracked for exact deferred-CPU-op RAW/WAR and label-boundary overlap
    // without triggering copy-backing `has_writes()` / `drain_copy` stalls.
    BTreeMap<u64, (u64, bool)>,
    // Only the written ones of those.
    bool,
);

impl Batch {
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(crate) fn set_command(&mut self, command: Option<usize>) {
        self.2 = BatchCommands { read: command, write: command };
    }

    pub(crate) fn set_commands(&mut self, read: Option<usize>, write: Option<usize>) {
        self.2 = BatchCommands { read, write };
    }

    pub(crate) fn clear_command(&mut self) {
        self.2 = BatchCommands::default();
    }

    pub(crate) fn use_in_place(&mut self, start: u64, bytes: u64, write: bool, physical: Option<(u64, u64)>) {
        let (section, offset) = physical.unwrap_or((0, start));
        let read_cmd = self.2.read;
        let write_cmd = write.then_some(self.2.write).flatten();
        self.1.entry((start, section, offset)).and_modify(|usage| {
            usage.bytes = usage.bytes.max(bytes);
            usage.write |= write;
            note_cmd(&mut usage.first_read_cmd, read_cmd);
            note_cmd(&mut usage.first_write_cmd, write_cmd);
        }).or_insert(InPlaceUsage {
            bytes,
            write,
            first_read_cmd: read_cmd,
            first_write_cmd: write_cmd,
        });
    }

    pub(crate) fn use_arena(&mut self, address: u64, bytes: u64, write: bool) {
        self.use_in_place(address, bytes, write, Some((ARENA_SPANS, address)));
    }

    /// Who reads core memory is only looked at by the old scheduler
    /// (`intersects_cpu_ranges`); core 2 has the queue order for that.
    pub(crate) fn note_core_writes_only(&mut self, on: bool) {
        self.5 = on;
    }

    pub(crate) fn use_core(&mut self, start: u64, bytes: u64, write: bool) {
        if start == 0 || bytes == 0 || (self.5 && !write) {
            return;
        }
        self.4
            .entry(start)
            .and_modify(|(len, wr)| {
                *len = (*len).max(bytes);
                *wr |= write;
            })
            .or_insert((bytes, write));
    }

    /// Core memory shaders may write.
    pub(crate) fn core_writes(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.4.iter().filter(|&(_, &(_, write))| write).map(|(&start, &(bytes, _))| (start, bytes))
    }

    /// All core memory shaders reach: start, bytes, whether they may write.
    pub(crate) fn core_ranges(&self) -> impl Iterator<Item = (u64, u64, bool)> + '_ {
        self.4.iter().map(|(&start, &(bytes, write))| (start, bytes, write))
    }

    /// Title memory written where it lies, whoever else has to know of it.
    pub(crate) fn all_in_place_writes(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.1.iter().filter(|(_, usage)| usage.write).map(|(&(start, ..), usage)| (start, usage.bytes))
    }

    pub(crate) fn has_in_place_writes(&self) -> bool {
        self.1.values().any(|usage| usage.write)
    }

    pub(crate) fn in_place_writes(&self) -> Vec<(u64, u64)> {
        let mut ranges = Vec::<(u64, u64)>::new();
        for (&(start, section, _), usage) in &self.1 {
            let (bytes, writes) = (usage.bytes, usage.write);
            if !writes || !(guest::root_host::direct_xmem() || section == ARENA_SPANS
                || crate::direct::labels::virtual_intersects(start, bytes))
            {
                continue;
            }
            let stop = start + bytes;
            if let Some((_, last)) = ranges.last_mut() && *last >= start {
                *last = (*last).max(stop);
            } else {
                ranges.push((start, stop));
            }
        }
        ranges.iter_mut().for_each(|(start, stop)| *stop -= *start);
        ranges
    }

    pub(crate) fn note_discovery(&self, commands: usize, statics: usize, dynamics: usize) {
        for (total, count) in DISCOVERY_WORK.iter().zip([1, commands, statics, dynamics, self.0.len()]) {
            total.fetch_add(count as u64, Relaxed);
        }
    }

    pub(crate) fn use_buffer(&mut self, id: u64, offset: u64, bytes: u64, write: bool) {
        self.bind(id, offset, bytes, write, false);
    }

    pub(crate) fn use_transfer(&mut self, id: u64, offset: u64, bytes: u64, write: bool) {
        self.bind(id, offset, bytes, write, write);
    }

    fn bind(&mut self, id: u64, offset: u64, bytes: u64, write: bool, explicit_write: bool) {
        if id == 0 || bytes == 0 {
            return;
        }
        let cmds = self.2;
        let usage = self.usage(id);
        usage.explicit_write |= explicit_write;
        note_cmd(&mut usage.first_read_cmd, cmds.read);
        let range = offset..offset.saturating_add(bytes);
        if !indexed() || usage.read.last().is_none_or(|last| last != &range) {
            usage.read.push(range.clone());
        }
        if write {
            Self::track_write(usage, id, range.clone(), explicit_write, cmds.write);
        }
        self.note_command_read(id, range);
    }

    fn note_command_read(&mut self, id: u64, range: Range<u64>) {
        if let Some(cmd) = self.2.read
            && (gpu_read_no_drain() || cfg!(test))
        {
            self.3.push((cmd, id, range));
        }
    }

    /// Whether copy uses recorded for command `cmd` itself cover all of
    /// `range` (guest va). In-place uses never count: they keep their own rule.
    pub(crate) fn command_covers_va(&self, cmd: usize, range: Range<u64>) -> bool {
        let spans: Vec<Range<u64>> = self
            .3
            .iter()
            .filter(|(c, _, _)| *c == cmd)
            .filter_map(|(_, id, r)| {
                let entry = self.0.get(id)?.entry.as_ref()?;
                let end = r.end.min(entry.bytes);
                (r.start < end).then(|| entry.base.saturating_add(r.start)..entry.base.saturating_add(end))
            })
            .collect();
        covered(range, &spans)
    }

    // The descriptor-wide read already includes every clipped store. Keep
    // each store for alias/label checks without rebinding its read range.
    pub(crate) fn use_root_ranges(
        &mut self, id: u64, offset: u64, length: u64, ranges: impl Iterator<Item = Range<u64>>,
    ) -> u64 {
        if id == 0 || length == 0 {
            return 0;
        }
        let cmds = self.2;
        let usage = self.usage(id);
        note_cmd(&mut usage.first_read_cmd, cmds.read);
        let read = offset..offset.saturating_add(length);
        if !indexed() || usage.read.last() != Some(&read) {
            usage.read.push(read.clone());
        }
        let mut tracked = 0;
        for range in ranges {
            let end = range.end.min(length);
            if range.start < end {
                tracked += end - range.start;
                Self::track_write(usage, id, offset + range.start..offset.saturating_add(end), false, cmds.write);
            }
        }
        self.note_command_read(id, read);
        length - tracked
    }

    fn usage(&mut self, id: u64) -> &mut Usage {
        self.0.entry(id).or_insert_with(|| {
            let entry = live_for_submission(id);
            if residency()
                && let Some(entry) = &entry
            {
                let frame = FRAME.load(Relaxed);
                entry.touch(frame);
                if entry.host && entry.warm(frame) && !can_place_local(entry.bytes) {
                    LOCAL_WANTED.fetch_max(entry.bytes, Relaxed);
                }
            }
            Usage {
                backing: entry.as_ref().and_then(|entry| entry.buffer.upgrade()),
                entry,
                ..Usage::default()
            }
        })
    }

    fn track_write(
        usage: &mut Usage, id: u64, range: Range<u64>, explicit_write: bool, write_cmd: Option<usize>,
    ) {
        note_cmd(&mut usage.first_write_cmd, write_cmd);
        if !indexed() || usage.write.last().is_none_or(|last| last != &range) {
            if residency()
                && let Some(entry) = &usage.entry
            {
                entry.writable.store(true, Relaxed);
            }
            if let Some(entry) = &usage.entry {
                crate::memory_trace::event(
                    if explicit_write { "gpu-transfer-destination-recorded" } else { "gpu-writable-range-recorded" },
                    entry.base + range.start, range.end.min(entry.bytes).saturating_sub(range.start), id,
                );
            }
            usage.write.push(range);
        }
    }

    pub(crate) fn has_writes(&self) -> bool {
        self.0.values().any(|usage| !usage.write.is_empty())
            || self.1.values().any(|usage| usage.write)
    }

    pub(crate) fn written_ids(&self) -> Vec<u64> {
        self.0
            .iter()
            .filter_map(|(&id, usage)| (!usage.write.is_empty()).then_some(id))
            .collect()
    }

    pub(crate) fn written_ranges(&self) -> WrittenRanges {
        let mut out = WrittenRanges::default();
        for usage in self.0.values().filter(|usage| !usage.write.is_empty()) {
            let Some(entry) = &usage.entry else {
                out.va.push(0..u64::MAX);
                continue;
            };
            for range in &usage.write {
                let local = range.start..range.end.min(entry.bytes);
                if local.start >= local.end {
                    continue;
                }
                out.va.push(entry.base + local.start..entry.base + local.end);
                entry.append_spans(local, |_, section, start, stop| {
                    if section != 0 {
                        out.physical.push((section, start, stop));
                    }
                });
            }
        }
        out.whole_pages();
        out
    }

    pub(crate) fn writes_by_copy(&self) -> CopyWriters {
        let page = |r: Range<u64>| r.start / PAGE * PAGE..r.end.checked_next_multiple_of(PAGE).unwrap_or(u64::MAX);
        let mut out = CopyWriters::default();
        for (&id, usage) in self.0.iter().filter(|(_, usage)| !usage.write.is_empty()) {
            if usage.mapped || usage.entry.as_ref().is_some_and(|e| e.host_mapped()) {
                out.mapped.push(id);
            }
            let Some(entry) = &usage.entry else {
                out.va.push((id, 0..u64::MAX));
                continue;
            };
            for range in &usage.write {
                let local = range.start..range.end.min(entry.bytes);
                if local.start >= local.end {
                    continue;
                }
                out.va.push((id, page(entry.base + local.start..entry.base + local.end)));
                let physical = &mut out.physical;
                entry.append_spans(local, |_, section, start, stop| {
                    if section != 0 {
                        let span = page(start..stop);
                        physical.push((id, section, span.start, span.end));
                    }
                });
            }
        }
        out
    }

    /// True when every place where this batch meets an in-flight batch's GPU
    /// writes is a read of a copy whose bytes there only that same copy wrote:
    /// the in-order queue and the barrier at batch start already give the new
    /// bytes. `bypass` = writes that reach the guest without a copy. Uploads
    /// over those pages are checked again just before submit (`uploads_into`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn reads_only_own_writes(
        &self,
        cpu_writes: &[Range<u64>],
        cpu_reads: &[Range<u64>],
        phys_writes: &[(u64, u64, u64)],
        phys_reads: &[(u64, u64, u64)],
        writers: &CopyWriters,
        bypass: &[Range<u64>],
        bypass_phys: &[(u64, u64, u64)],
    ) -> bool {
        self.own_writes_refusal(cpu_writes, cpu_reads, phys_writes, phys_reads, writers, bypass, bypass_phys).is_none()
    }

    /// `reads_only_own_writes` with the first rule that refused the skip
    /// (wait diag `skip_refused.*`); `None` = no wait needed.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn own_writes_refusal(
        &self,
        cpu_writes: &[Range<u64>],
        cpu_reads: &[Range<u64>],
        phys_writes: &[(u64, u64, u64)],
        phys_reads: &[(u64, u64, u64)],
        writers: &CopyWriters,
        bypass: &[Range<u64>],
        bypass_phys: &[(u64, u64, u64)],
    ) -> Option<&'static str> {
        self.own_writes_refusal_with(cpu_writes, cpu_reads, phys_writes, phys_reads, writers, bypass, bypass_phys, same_copy_waw(), in_place_no_drain(), host_waw())
    }

    #[allow(clippy::too_many_arguments)]
    fn own_writes_refusal_with(
        &self,
        cpu_writes: &[Range<u64>],
        cpu_reads: &[Range<u64>],
        phys_writes: &[(u64, u64, u64)],
        phys_reads: &[(u64, u64, u64)],
        writers: &CopyWriters,
        bypass: &[Range<u64>],
        bypass_phys: &[(u64, u64, u64)],
        allow_waw: bool,
        allow_in_place: bool,
        allow_host: bool,
    ) -> Option<&'static str> {
        let meets = |a: &Range<u64>, b: &Range<u64>| a.start < b.end && b.start < a.end;
        let expand = |range: &Range<u64>, gran: u64, limit: u64| -> Option<Range<u64>> {
            let end = range.end.min(limit);
            if range.start >= end {
                return None;
            }
            let start = range.start / gran * gran;
            let stop = end.next_multiple_of(gran).min(limit);
            (start < stop).then_some(start..stop)
        };
        for (&id, usage) in &self.0 {
            let Some(entry) = &usage.entry else {
                return Some("skip_refused.no_entry");
            };
            let gran = if entry.raw_root {
                entry.bytes.max(1)
            } else if write_watch::enabled() && !entry.sparse {
                PAGE
            } else {
                WINDOW
            };
            for range in &usage.write {
                let Some(local) = expand(range, gran, entry.bytes) else { continue };
                let va = entry.base.saturating_add(local.start)..entry.base.saturating_add(local.end);
                if ranges_overlap(cpu_writes, &va) {
                    if entry.raw_root {
                        return Some("skip_refused.write_after_write.raw_root");
                    }
                    // OLDWOLF_SAME_COPY_WAW=1: a write over bytes that only
                    // this same copy wrote in flight is ordered by the queue
                    // and the batch-start barrier; the older batch's readback
                    // is recorded in its own command buffer, so it still
                    // captures its own values, and publications retire in
                    // order. A host-mapped copy is compared on the CPU at
                    // retire, after the newer batch may have written it:
                    // those still wait.
                    // OLDWOLF_HOST_WAW: a host copy qualifies once it is
                    // staged (uploads are GPU copies, ordered by the queue)
                    // and no in-flight batch used its mapping. The first
                    // refusal stages it and still waits.
                    let host_ok = !entry.host
                        || (allow_host && entry.staged.load(std::sync::atomic::Ordering::Acquire) && !writers.mapped.contains(&id));
                    let own_only = allow_waw
                        && host_ok
                        && !ranges_overlap(bypass, &va)
                        && !writers.va.iter().any(|(owner, w)| *owner != id && meets(w, &va))
                        && writers.va.iter().any(|(owner, w)| *owner == id && meets(w, &va))
                        && cpu_writes
                            .iter()
                            .filter(|w| meets(w, &va))
                            .all(|w| writers.va.iter().any(|(owner, o)| *owner == id && o.start <= w.start.max(va.start) && w.end.min(va.end) <= o.end));
                    if !own_only {
                        if allow_waw && allow_host && entry.host {
                            entry.staged.store(true, std::sync::atomic::Ordering::Release);
                        }
                        // Wait diag: which part of the own-copy rule failed.
                        return Some(if !allow_waw {
                            "skip_refused.write_after_write"
                        } else if !host_ok {
                            "skip_refused.write_after_write.host"
                        } else if ranges_overlap(bypass, &va) {
                            "skip_refused.write_after_write.bypass"
                        } else if writers.va.iter().any(|(owner, w)| *owner != id && meets(w, &va)) {
                            "skip_refused.write_after_write.other_copy"
                        } else {
                            "skip_refused.write_after_write.not_own"
                        });
                    }
                }
                if ranges_overlap(cpu_reads, &va) {
                    return Some("skip_refused.write_after_read");
                }
                // Under OLDWOLF_SAME_COPY_WAW the same memory written in flight
                // only by this copy is ordered like the va case above.
                let waw_ok = allow_waw && host_ok_phys(entry, allow_host, writers, id) && !entry.raw_root;
                let mut hit = false;
                entry.append_spans(local, |_, section, start, stop| {
                    if section == 0 {
                        return;
                    }
                    if phys_ranges_overlap(phys_reads, section, start, stop) {
                        hit = true;
                        return;
                    }
                    if !phys_ranges_overlap(phys_writes, section, start, stop) {
                        return;
                    }
                    let owned = |owner: u64, s: u64, a: u64, b: u64| s == section && a < stop && start < b && owner == id;
                    let other = |owner: u64, s: u64, a: u64, b: u64| s == section && a < stop && start < b && owner != id;
                    hit |= !waw_ok
                        || phys_ranges_overlap(bypass_phys, section, start, stop)
                        || writers.physical.iter().any(|&(o, s, a, b)| other(o, s, a, b))
                        || !writers.physical.iter().any(|&(o, s, a, b)| owned(o, s, a, b));
                });
                if hit {
                    return Some("skip_refused.write_phys");
                }
            }
            let raw_full = entry.raw_root.then_some(0..entry.bytes);
            let read_gran = if exact_cpu_reads() && !entry.raw_root && write_watch::enabled() { 1 } else { gran };
            for range in usage.read.iter().chain(raw_full.iter()) {
                let Some(local) = expand(range, read_gran, entry.bytes) else { continue };
                let va = entry.base.saturating_add(local.start)..entry.base.saturating_add(local.end);
                if ranges_overlap(cpu_writes, &va) {
                    if entry.raw_root {
                        return Some("skip_refused.read.raw_root");
                    }
                    if ranges_overlap(bypass, &va) {
                        return Some("skip_refused.read.bypass");
                    }
                    if writers.va.iter().any(|(owner, w)| *owner != id && meets(w, &va)) {
                        return Some("skip_refused.read.other_copy");
                    }
                    if !writers.va.iter().any(|(owner, w)| *owner == id && meets(w, &va)) {
                        return Some("skip_refused.read.not_own");
                    }
                }
                let mut bad = false;
                entry.append_spans(local, |_, section, start, stop| {
                    if section == 0 || !phys_ranges_overlap(phys_writes, section, start, stop) {
                        return;
                    }
                    let owned = |owner: u64, s: u64, a: u64, b: u64| s == section && a < stop && start < b && owner == id;
                    let other = |owner: u64, s: u64, a: u64, b: u64| s == section && a < stop && start < b && owner != id;
                    bad |= entry.raw_root
                        || phys_ranges_overlap(bypass_phys, section, start, stop)
                        || writers.physical.iter().any(|&(o, s, a, b)| other(o, s, a, b))
                        || !writers.physical.iter().any(|&(o, s, a, b)| owned(o, s, a, b));
                });
                if bad {
                    return Some("skip_refused.read_phys");
                }
            }
        }
        // In-place uses have no copy of their own: any meeting there waits.
        // OLDWOLF_IN_PLACE_NO_DRAIN=1 (with OLDWOLF_SAME_COPY_NO_DRAIN=1, which
        // fills `bypass`): bytes the in-flight batch wrote straight into guest
        // memory on the GPU, and no copy wrote, are queue-ordered for an
        // in-place use. Copy writes publish on the CPU at retire: those wait.
        for (&(start, section, offset), usage) in &self.1 {
            let va = start..start.saturating_add(usage.bytes);
            if usage.write && ranges_overlap(cpu_reads, &va) {
                return Some("skip_refused.in_place");
            }
            if ranges_overlap(cpu_writes, &va) {
                let gpu_only = allow_in_place
                    && !writers.va.iter().any(|(_, w)| meets(w, &va))
                    && cpu_writes
                        .iter()
                        .filter(|w| meets(w, &va))
                        .all(|w| covered(w.start.max(va.start)..w.end.min(va.end), bypass));
                if !gpu_only {
                    return Some("skip_refused.in_place");
                }
            }
            let phys = |sec: u64, begin: u64, end: u64| {
                if usage.write && phys_ranges_overlap(phys_reads, sec, begin, end) {
                    return true;
                }
                if !phys_ranges_overlap(phys_writes, sec, begin, end) {
                    return false;
                }
                !(allow_in_place
                    && !writers.physical.iter().any(|&(_, s, a, b)| s == sec && a < end && begin < b)
                    && phys_covered(sec, begin, end, phys_writes, bypass_phys))
            };
            if section == ARENA_SPANS {
                if guest::copy_physical_spans(start, usage.bytes).into_iter().any(|(sec, b, e)| sec != 0 && phys(sec, b, e)) {
                    return Some("skip_refused.in_place_phys");
                }
            } else if section != 0 && phys(section, offset, offset.saturating_add(usage.bytes)) {
                return Some("skip_refused.in_place_phys");
            }
        }
        None
    }

    /// Whether preparing this batch now would upload guest bytes into any page
    /// of `ranges` (guest addresses, whole pages).
    pub(crate) fn uploads_into(&self, ranges: &[Range<u64>]) -> bool {
        if ranges.is_empty() {
            return false;
        }
        for usage in self.0.values() {
            let Some(entry) = &usage.entry else {
                return true;
            };
            let whole = entry.base..entry.base.saturating_add(entry.bytes);
            if !ranges_overlap(ranges, &whole) {
                continue;
            }
            if entry.raw_root || !write_watch::enabled() {
                return true;
            }
            for range in &usage.read {
                let end = range.end.min(entry.bytes);
                if range.start >= end {
                    continue;
                }
                let va = (entry.base + range.start) / PAGE * PAGE
                    ..(entry.base + end).checked_next_multiple_of(PAGE).unwrap_or(u64::MAX);
                let first = ranges.partition_point(|r| r.end <= va.start);
                for r in ranges[first..].iter().take_while(|r| r.start < va.end) {
                    let piece = r.start.max(va.start).max(entry.base)..r.end.min(va.end).min(whole.end);
                    if piece.start < piece.end
                        && dirty::would_upload(entry, &[piece.start - entry.base..piece.end - entry.base])
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    pub(crate) fn touches_any(&self, ids: &[u64]) -> bool {
        !ids.is_empty() && ids.iter().any(|id| self.0.contains_key(id))
    }

    pub(crate) fn intersects_cpu_ranges(
        &self,
        cpu_writes: &[Range<u64>],
        cpu_reads: &[Range<u64>],
        phys_writes: &[(u64, u64, u64)],
        phys_reads: &[(u64, u64, u64)],
    ) -> bool {
        if cpu_writes.is_empty()
            && cpu_reads.is_empty()
            && phys_writes.is_empty()
            && phys_reads.is_empty()
        {
            return false;
        }
        let expand = |range: &Range<u64>, gran: u64, limit: u64| -> Option<Range<u64>> {
            let end = range.end.min(limit);
            if range.start >= end {
                return None;
            }
            let start = range.start / gran * gran;
            let stop = end.next_multiple_of(gran).min(limit);
            (start < stop).then_some(start..stop)
        };
        for usage in self.0.values() {
            let Some(entry) = &usage.entry else {
                return true;
            };
            let gran = if entry.raw_root {
                entry.bytes.max(1)
            } else if write_watch::enabled() && !entry.sparse {
                PAGE
            } else {
                WINDOW
            };
            let raw_full = entry.raw_root.then_some(0..entry.bytes);
            // A later CPU write raises the page version, so the next batch
            // uploads the page again: only the bytes this one reads matter.
            let read_gran = if exact_cpu_reads() && !entry.raw_root && write_watch::enabled() { 1 } else { gran };
            for range in usage.read.iter().chain(raw_full.iter()) {
                let Some(local) = expand(range, read_gran, entry.bytes) else { continue };
                let va = entry.base.saturating_add(local.start)..entry.base.saturating_add(local.end);
                if ranges_overlap(cpu_writes, &va) {
                    return true;
                }
                if !phys_writes.is_empty() {
                    let mut hit = false;
                    entry.append_spans(local, |_, section, start, stop| {
                        hit |= section != 0 && phys_ranges_overlap(phys_writes, section, start, stop);
                    });
                    if hit {
                        return true;
                    }
                }
            }
            for range in &usage.write {
                let Some(local) = expand(range, gran, entry.bytes) else { continue };
                let va = entry.base.saturating_add(local.start)..entry.base.saturating_add(local.end);
                if ranges_overlap(cpu_writes, &va) || ranges_overlap(cpu_reads, &va) {
                    return true;
                }
                if !phys_writes.is_empty() || !phys_reads.is_empty() {
                    let mut hit = false;
                    entry.append_spans(local, |_, section, start, stop| {
                        hit |= section != 0
                            && (phys_ranges_overlap(phys_writes, section, start, stop)
                                || phys_ranges_overlap(phys_reads, section, start, stop));
                    });
                    if hit {
                        return true;
                    }
                }
            }
        }
        for (&(start, section, offset), usage) in &self.1 {
            let va = start..start.saturating_add(usage.bytes);
            if ranges_overlap(cpu_writes, &va) || (usage.write && ranges_overlap(cpu_reads, &va)) {
                return true;
            }
            if !phys_writes.is_empty() || (usage.write && !phys_reads.is_empty()) {
                if section == ARENA_SPANS {
                    for (sec, begin, end) in guest::copy_physical_spans(start, usage.bytes) {
                        if sec != 0
                            && (phys_ranges_overlap(phys_writes, sec, begin, end)
                                || (usage.write && phys_ranges_overlap(phys_reads, sec, begin, end)))
                        {
                            return true;
                        }
                    }
                } else if section != 0 {
                    let end = offset.saturating_add(usage.bytes);
                    if phys_ranges_overlap(phys_writes, section, offset, end)
                        || (usage.write && phys_ranges_overlap(phys_reads, section, offset, end))
                    {
                        return true;
                    }
                }
            }
        }
        for (&start, &(bytes, write)) in &self.4 {
            let va = start..start.saturating_add(bytes);
            if ranges_overlap(cpu_writes, &va) || (write && ranges_overlap(cpu_reads, &va)) {
                return true;
            }
            if !phys_writes.is_empty() || (write && !phys_reads.is_empty()) {
                for (sec, begin, end) in guest::copy_physical_spans(start, bytes) {
                    if sec != 0
                        && (phys_ranges_overlap(phys_writes, sec, begin, end)
                            || (write && phys_ranges_overlap(phys_reads, sec, begin, end)))
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    pub(crate) fn check_label_boundary(&self) -> Result<()> {
        use crate::direct::labels;
        if !labels::enabled() {
            return Ok(());
        }
        if self.4.iter().any(|(&start, &(bytes, write))| {
            write
                && (labels::virtual_intersects(start, bytes)
                    || (labels::have_section_words()
                        && guest::copy_physical_spans(start, bytes)
                            .into_iter()
                            .any(|(s, first, last)| s != 0 && !labels::section_words(s, first..last).is_empty())))
        }) {
            return Err(LabelBoundary.into());
        }
        if self.1.iter().any(|(&(start, section, offset), usage)| {
            let (bytes, write) = (usage.bytes, usage.write);
            write && (labels::virtual_intersects(start, bytes)
                || section != 0 && labels::have_section_words() && if section == ARENA_SPANS {
                    guest::copy_physical_spans(start, bytes).into_iter().any(|(s, first, last)| {
                        s != 0 && !labels::section_words(s, first..last).is_empty()
                    })
                } else {
                    !labels::section_words(section, offset..offset + bytes).is_empty()
                })
        })
        {
            return Err(LabelBoundary.into());
        }
        for usage in self.0.values().filter(|usage| !usage.write.is_empty()) {
            let Some(entry) = &usage.entry else { continue };
            let virtual_overlap = labels::virtual_intersects(entry.base, entry.bytes);
            if !virtual_overlap && !labels::have_section_words() {
                continue;
            }
            for range in &usage.write {
                let end = range.end.min(entry.bytes);
                if end <= range.start {
                    continue;
                }
                let mut found = virtual_overlap
                    && labels::virtual_intersects(entry.base + range.start, end - range.start);
                if !found && labels::have_section_words() {
                    entry.append_spans(range.start..end, |_, section, first, last| {
                        found |= section != 0 && !labels::section_words(section, first..last).is_empty();
                    });
                }
                if found {
                    return Err(LabelBoundary.into());
                }
            }
        }
        Ok(())
    }

    // With separate VkBuffers, a later read of a writable alias in the
    // same batch could observe old bytes. Split at the queue boundary.
    pub(crate) fn check_aliases(&mut self, single_command: bool) -> Result<()> {
        let _time = timing::measure(timing::Phase::Aliases);
        if self.0.is_empty()
            || self.0.len() + self.1.len() < 2
            || !(self.has_in_place_writes() || self.0.values().any(|usage| !usage.write.is_empty()))
        {
            return Ok(());
        }
        let mut spans = Vec::new();
        for (&id, usage) in &mut self.0 {
            let entry = usage.entry.as_ref().context("copy lease was retired")?;
            if entry.raw_root {
                // Unknown byte-address reads can reach the rest of this
                // window. Treat a producer on another alias as a dependency.
                usage.read.push(0..entry.bytes);
            }
            let read_cmd = usage.first_read_cmd;
            let write_cmd = usage.first_write_cmd;
            for (write, ranges) in [(false, &mut usage.read), (true, &mut usage.write)] {
                let cmd = if write { write_cmd } else { read_cmd };
                for range in merge(ranges, entry.bytes) {
                    let mut add =
                        |section, start, stop| spans.push((section, start, stop, id, write, cmd));
                    if indexed() {
                        entry.append_spans(range, |_, section, start, stop| add(section, start, stop));
                    } else {
                        for (section, start, stop) in guest::copy_physical_spans(
                            entry.base + range.start,
                            range.end - range.start,
                        ) {
                            add(section, start, stop);
                        }
                    }
                }
            }
        }
        for (&(guest, section, offset), usage) in &self.1 {
            let mut push_in_place = |write: bool, cmd: Option<usize>| {
                if section == ARENA_SPANS {
                    spans.extend(guest::copy_physical_spans(guest, usage.bytes).into_iter()
                        .map(|(section, start, stop)| (section, start, stop, 0, write, cmd)));
                } else {
                    spans.push((section, offset, offset + usage.bytes, 0, write, cmd));
                }
            };
            if !usage.write {
                push_in_place(false, usage.first_read_cmd);
            } else {
                if usage.first_read_cmd.is_some() && usage.first_read_cmd != usage.first_write_cmd {
                    push_in_place(false, usage.first_read_cmd);
                }
                push_in_place(true, usage.first_write_cmd);
            }
        }
        spans.sort_unstable();
        let mut active = Vec::<(u64, u64, u64, bool, Option<usize>)>::new();
        let mut last_section = None;
        let mut best: Option<CopyAlias> = None;
        for (section, start, stop, id, write, cmd) in spans {
            if last_section != Some(section) {
                last_section = Some(section);
                active.clear();
            }
            active.retain(|&(_, end, _, _, _)| end > start);
            for &(other_start, other_end, other, other_write, other_cmd) in &active {
                if other == id || !(write || other_write) {
                    continue;
                }
                let guest_range = |id: u64, start, stop| {
                    if id == 0 {
                        Some((start, stop - start))
                    } else {
                        self.0[&id].entry.as_ref().map(|e| (e.base, e.bytes))
                    }
                };
                let split_at = other_cmd.zip(cmd).map(|(a, b)| a.max(b));
                let conflict = CopyAlias {
                    ids: [other, id],
                    guest: [guest_range(other, other_start, other_end), guest_range(id, start, stop)],
                    physical: [other_start..other_end, start..stop],
                    section,
                    write: [other_write, write],
                    split_at,
                };
                if single_command {
                    conflict.report(true);
                    // A transfer or shader invocation is indivisible. Seed each
                    // view from the same guest bytes and publish its changed
                    // bytes only, so unchanged aliases cannot undo writes.
                    self.0.values_mut().for_each(|usage| usage.force_publish = true);
                    return Ok(());
                }
                // Pick the earliest conflicting command so the prefix before it
                // is free of any alias present in this batch.
                let better = match best.as_ref().map(|b| b.split_at) {
                    None => true,
                    Some(None) => split_at.is_some(),
                    Some(Some(best_k)) => split_at.is_some_and(|k| k < best_k),
                };
                if better {
                    best = Some(conflict);
                }
            }
            active.push((start, stop, id, write, cmd));
        }
        if let Some(conflict) = best {
            conflict.report(false);
            return Err(conflict.into());
        }
        Ok(())
    }

    pub(crate) fn prepare(
        mut self,
        gpu: &Arc<Gpu>,
        before: vk::CommandBuffer,
        after: vk::CommandBuffer,
        reuse: &mut Vec<Arc<Buffer>>,
        mut delta: Option<&mut delta::Runtime>,
        single_command: bool,
    ) -> Result<Prepared> {
        self.check_aliases(single_command)?;
        if !single_command {
            self.check_label_boundary()?;
        }
        let device = &gpu.device;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe {
            device.begin_command_buffer(before, &begin)?;
            device.begin_command_buffer(after, &begin)?;
        }
        unsafe {
            barrier(
                device,
                before,
                // An older batch may still read the pages uploaded here.
                vk::PipelineStageFlags2::HOST | vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::HOST_WRITE | vk::AccessFlags2::MEMORY_WRITE,
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
            );
            barrier(
                device,
                after,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_WRITE,
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_READ,
            );
        }
        let mut prepared = Prepared {
            staging: std::mem::take(reuse),
            ..Prepared::default()
        };
        if let Some(delta) = &mut delta {
            delta.reset();
        }
        let batch = crate::fault::submission_number();
        for (id, mut usage) in self.0 {
            let entry = usage
                .entry
                .take()
                .context("stale copy ID in recorded command")?;
            let buffer = usage
                .backing
                .take()
                .context("copy backing released before submission")?;
            crate::fault::used(buffer.handle);
            if !entry.valid_usage(&usage) {
                ensure!(renew_leases(), "guest copy VA changed at {:#x}", entry.base);
                // The title gave this memory away: nothing to read it from and
                // nowhere to publish. The command still runs, on the bytes the
                // copy holds (usually an unused slot of a descriptor table).
                static N: AtomicU64 = AtomicU64::new(0);
                let n = N.fetch_add(1, Relaxed) + 1;
                if n <= 16 || n.is_power_of_two() {
                    eprintln!(
                        "oldwolf copy kept as is | n={n} copy={id} guest={:#x}+{:#x} kind={:?} raw_root={} reads={} writes={}",
                        entry.base, entry.bytes, guest::classify_guest_range(entry.base, entry.bytes),
                        entry.raw_root, usage.read.len(), usage.write.len(),
                    );
                }
                prepared.buffers.push(buffer);
                continue;
            }
            if entry.raw_root || write_watch::enabled() {
                dirty::prepare(
                    &entry,
                    &buffer,
                    &mut usage,
                    [batch, id],
                    gpu,
                    [before, after],
                    delta.as_deref_mut(),
                    &mut prepared,
                )?;
                prepared.buffers.push(buffer);
                continue;
            }
            let _time = timing::measure(timing::Phase::Legacy);
            let writes = merge(&mut usage.write, entry.bytes);
            let mut pages = BTreeMap::<u64, ()>::new();
            for validated in merge(&mut usage.read, entry.bytes) {
                for page in validated.start / PAGE..validated.end.div_ceil(PAGE) {
                    pages.insert(page, ());
                }
            }
            let state = entry.hashes.lock().unwrap_or_else(|e| e.into_inner());
            let mut data = [0u8; WINDOW as usize];
            let mut snapshot_base = None;
            for page in pages.into_keys() {
                let offset = page * PAGE;
                let len = (entry.bytes - offset).min(PAGE);
                let write = writes
                    .iter()
                    .any(|w| w.start < offset + len && offset < w.end);
                let padded = len.next_multiple_of(4);
                let chunk = if entry.sparse {
                    offset
                } else {
                    offset / WINDOW * WINDOW
                };
                if snapshot_base != Some(chunk) {
                    snapshot_base = Some(chunk);
                    let size = (entry.bytes - chunk).min(if entry.sparse { PAGE } else { WINDOW })
                        as usize;
                    let address = entry.base + chunk;
                    data.fill(0);
                    if let Err(error) = read(address, &mut data[..size]) {
                        if !entry.sparse
                            || !matches!(
                                guest::classify_guest_range(address, size as u64),
                                GuestRangeKind::Unmapped
                            )
                        {
                            return Err(error);
                        }
                        data.fill(0);
                    }
                }
                let from = (offset - chunk) as usize;
                let bytes = &data[from..from + padded as usize];
                let hash = blake3::hash(&bytes[..len as usize]);
                if state.get(&page) != Some(&hash) {
                    let staging = prepared.take(gpu, padded)?;
                    unsafe {
                        staging
                            .pointer()
                            .copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
                        copy(
                            device,
                            before,
                            staging.buffer.handle,
                            staging.offset,
                            buffer.handle,
                            offset,
                            padded,
                        );
                    }
                    prepared.upload += len;
                    prepared.updates.push((entry.clone(), page, hash));
                }
                if write {
                    let destination = prepared.take(gpu, padded)?;
                    unsafe {
                        copy(
                            device,
                            after,
                            buffer.handle,
                            offset,
                            destination.buffer.handle,
                            destination.offset,
                            padded,
                        )
                    };
                    prepared.readback += len;
                    prepared.downloads.push(Download {
                        entry: entry.clone(),
                        page,
                        destination,
                        previous: bytes[..len as usize].into(),
                        // Clip to the destinations the API or shader can write.
                        writes: writes
                            .iter()
                            .filter(|w| w.start < offset + len && offset < w.end)
                            .map(|w| w.start.max(offset) - offset..w.end.min(offset + len) - offset)
                            .collect(),
                    });
                }
            }
            // Only fence completion can update the remembered contents.
            drop(state);
            prepared.buffers.push(buffer);
        }
        if let Some(delta) = delta {
            delta.record(&prepared.delta, before, after);
        }
        unsafe {
            barrier(
                device,
                before,
                vk::PipelineStageFlags2::HOST | vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::HOST_WRITE | vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::TRANSFER_READ,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            );
            barrier(
                device,
                after,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_WRITE,
                vk::PipelineStageFlags2::HOST,
                vk::AccessFlags2::HOST_READ,
            );
            device.end_command_buffer(before)?;
            device.end_command_buffer(after)?;
        }
        Ok(prepared)
    }
}

fn merge(ranges: &mut [Range<u64>], end: u64) -> Vec<Range<u64>> {
    let mut merged: Vec<Range<u64>> = Vec::new();
    ranges.sort_unstable_by_key(|r| r.start);
    for range in ranges.iter() {
        let stop = range.end.min(end);
        if stop <= range.start {
            continue;
        }
        if let Some(last) = merged.last_mut()
            && range.start <= last.end
        {
            last.end = last.end.max(stop);
        } else {
            merged.push(range.start..stop);
        }
    }
    merged
}

/// OLDWOLF_GPU_READ_NO_DRAIN=1, only together with OLDWOLF_SAME_COPY_NO_DRAIN=1:
/// a draw, indirect dispatch or GPU copy whose guest reads all go through this
/// batch's own copy or in-place uses leaves the decision to those uses' rules.
/// Live: switched on mid-batch, the reads recorded before the flip are
/// missing, so fewer reads count as covered (more waits, never fewer).
pub(crate) fn gpu_read_no_drain() -> bool {
    use crate::live::{Id, on};
    on(Id::GpuReadNoDrain) && on(Id::SameCopyNoDrain)
}

/// OLDWOLF_ARENA_READ_NO_DRAIN=1, on top of `gpu_read_no_drain`: a draw or
/// indirect read the GPU does in place from the direct title arena, where no
/// in-flight copy wrote, does not wait (those in-flight writes went straight
/// into guest memory on the GPU; queue order and the batch-start barrier,
/// `OLDWOLF_WAIT_ACQUIRE`, order them).
pub(crate) fn arena_read_no_drain() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_ARENA_READ_NO_DRAIN").is_some_and(|v| v == "1"))
}

/// OLDWOLF_IN_PLACE_NO_DRAIN=1, only together with OLDWOLF_SAME_COPY_NO_DRAIN=1
/// (without it the bypass set stays empty).
fn in_place_no_drain() -> bool {
    use crate::live::{Id, on};
    on(Id::InPlaceNoDrain) && on(Id::SameCopyNoDrain)
}

/// Whether `ranges` (any order, may overlap) cover all of `piece`.
fn covered(piece: Range<u64>, ranges: &[Range<u64>]) -> bool {
    let mut at = piece.start;
    while at < piece.end {
        let Some(next) = ranges.iter().filter(|r| r.start <= at && at < r.end).map(|r| r.end).max() else {
            return false;
        };
        at = next;
    }
    true
}

/// Whether every piece of `writes` inside `section` `begin..end` is covered by `cover`.
fn phys_covered(section: u64, begin: u64, end: u64, writes: &[(u64, u64, u64)], cover: &[(u64, u64, u64)]) -> bool {
    let cover: Vec<Range<u64>> = cover.iter().filter(|&&(s, _, _)| s == section).map(|&(_, a, b)| a..b).collect();
    writes
        .iter()
        .filter(|&&(s, a, b)| s == section && a < end && begin < b)
        .all(|&(_, a, b)| covered(a.max(begin)..b.min(end), &cover))
}

/// `OLDWOLF_SAME_COPY_WAW=1` (with `OLDWOLF_SAME_COPY_NO_DRAIN=1`): the next
/// batch may also write, through the same copy, bytes an in-flight batch wrote
/// through it, without waiting (not for host-mapped copies or raw roots).
fn same_copy_waw() -> bool {
    crate::live::on(crate::live::Id::SameCopyWaw)
}

/// `OLDWOLF_HOST_WAW=1` (with `OLDWOLF_SAME_COPY_WAW=1`): a host-mapped copy
/// that waited once for a same-copy write is switched to GPU-copy uploads and
/// readbacks, after which its same-copy writes skip the wait like VRAM copies.
fn host_waw() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_HOST_WAW").is_some_and(|v| v == "1"))
}

fn host_ok_phys(entry: &Entry, allow_host: bool, writers: &CopyWriters, id: u64) -> bool {
    !entry.host || (allow_host && entry.staged.load(std::sync::atomic::Ordering::Acquire) && !writers.mapped.contains(&id))
}

/// Compare a deferred CPU write with the exact bytes a batch reads instead of
/// their whole pages. Set `OLDWOLF_EXACT_CPU_READS=0` for whole pages.
fn exact_cpu_reads() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_EXACT_CPU_READS").is_none_or(|v| v != "0"))
}

pub(crate) fn merge_sorted_ranges(ranges: &mut Vec<Range<u64>>) {
    ranges.retain(|r| r.start < r.end);
    ranges.sort_unstable_by_key(|r| (r.start, r.end));
    let mut out = 0usize;
    for i in 0..ranges.len() {
        let r = ranges[i].clone();
        if out > 0 && r.start <= ranges[out - 1].end {
            ranges[out - 1].end = ranges[out - 1].end.max(r.end);
        } else {
            ranges[out] = r;
            out += 1;
        }
    }
    ranges.truncate(out);
}

pub(crate) fn merge_sorted_phys(spans: &mut Vec<(u64, u64, u64)>) {
    spans.retain(|&(sec, start, stop)| sec != 0 && start < stop);
    spans.sort_unstable();
    let mut out = 0usize;
    for i in 0..spans.len() {
        let (sec, start, stop) = spans[i];
        if out > 0 && spans[out - 1].0 == sec && start <= spans[out - 1].2 {
            spans[out - 1].2 = spans[out - 1].2.max(stop);
        } else {
            spans[out] = (sec, start, stop);
            out += 1;
        }
    }
    spans.truncate(out);
}

pub(crate) fn ranges_overlap(sorted: &[Range<u64>], needle: &Range<u64>) -> bool {
    if sorted.is_empty() || needle.start >= needle.end {
        return false;
    }
    let idx = sorted.partition_point(|r| r.end <= needle.start);
    sorted.get(idx).is_some_and(|r| r.start < needle.end)
}

pub(crate) fn phys_ranges_overlap(sorted: &[(u64, u64, u64)], section: u64, start: u64, stop: u64) -> bool {
    if sorted.is_empty() || section == 0 || start >= stop {
        return false;
    }
    let idx = sorted.partition_point(|&(sec, _, end)| (sec, end) <= (section, start));
    sorted
        .get(idx)
        .is_some_and(|&(sec, begin, _)| sec == section && begin < stop)
}

pub(crate) fn read(address: u64, bytes: &mut [u8]) -> Result<()> {
    crate::guest::core_memory::hot::own::settle(address, bytes.len() as u64);
    // What cannot be read here the kernel may still have a word on.
    if crate::live::on(crate::live::Id::ReadsHere) && crate::safe_read::read(address, bytes) {
        return Ok(());
    }
    let mut size = 0;
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            address as *const _,
            bytes.as_mut_ptr().cast(),
            bytes.len(),
            &mut size,
        )
    };
    ensure!(
        ok != 0 && size == bytes.len(),
        "cannot snapshot guest bytes at {address:#x}"
    );
    Ok(())
}

unsafe fn copy(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    src: vk::Buffer,
    src_offset: u64,
    dst: vk::Buffer,
    dst_offset: u64,
    size: u64,
) {
    unsafe {
        device.cmd_copy_buffer(
            cmd,
            src,
            dst,
            &[vk::BufferCopy {
                src_offset,
                dst_offset,
                size,
            }],
        )
    };
}

pub(crate) unsafe fn barrier(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    from: vk::PipelineStageFlags2,
    src: vk::AccessFlags2,
    to: vk::PipelineStageFlags2,
    dst: vk::AccessFlags2,
) {
    let scope = vk::MemoryBarrier2::default()
        .src_stage_mask(from)
        .src_access_mask(src)
        .dst_stage_mask(to)
        .dst_access_mask(dst);
    unsafe {
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&[scope]),
        )
    };
}

struct Slice {
    buffer: Arc<Buffer>,
    offset: u64,
}

impl Slice {
    fn pointer(&self) -> *mut u8 {
        unsafe {
            self.buffer
                .mapping()
                .expect("copy staging is mapped")
                .cast::<u8>()
                .as_ptr()
                .add(self.offset as usize)
        }
    }
}

struct Download {
    entry: Arc<Entry>,
    page: u64,
    destination: Slice,
    previous: Box<[u8]>,
    writes: Vec<Range<u64>>,
}

#[derive(Default)]
pub(crate) struct Prepared {
    upload: u64,
    readback: u64,
    // Keep all command operands alive until their fence completes.
    buffers: Vec<Arc<Buffer>>,
    staging: Vec<Arc<Buffer>>,
    next: u64,
    updates: Vec<(Arc<Entry>, u64, blake3::Hash)>,
    epochs: Vec<(Arc<Entry>, Vec<dirty::Upload>)>,
    written: Vec<dirty::Written>,
    label_writes: Vec<dirty::LabelWrite>,
    exact_snapshot_bytes: u64,
    exact_before: u64,
    mapped_compare: u64,
    exact_download: u64,
    bitmap_download: u64,
    deferred_gpu_only: u64,
    delta: Vec<delta::Job>,
    changed: Vec<delta::Changed>,
    compared: u64,
    gathered: u64,
    gather_started: Option<std::time::Instant>,
    gather_job: usize,
    gather_at: u64,
    roots: BTreeMap<u64, raw_root::Seed>,
    downloads: Vec<Download>,
}

impl Prepared {
    pub(crate) fn commands(
        &self,
        before: vk::CommandBuffer,
        main: vk::CommandBuffer,
        after: vk::CommandBuffer,
    ) -> ([vk::CommandBuffer; 3], Range<usize>) {
        (
            [before, main, after],
            usize::from(self.upload == 0 && self.delta.is_empty() && self.exact_before == 0)
                ..(3 - usize::from(self.readback == 0 && self.mapped_compare == 0)),
        )
    }

    fn take(&mut self, gpu: &Arc<Gpu>, len: u64) -> Result<Slice> {
        let block = self.next / STAGE_BLOCK;
        if self.next % STAGE_BLOCK + len > STAGE_BLOCK {
            self.next = (block + 1) * STAGE_BLOCK;
        }
        if crate::image_memory::scratch_budget() && len <= STAGE_BLOCK && self.next + len > STAGE_LIMIT {
            return Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY).context("guest copy transfer batch needs splitting");
        }
        ensure!(len <= STAGE_BLOCK && self.next + len <= STAGE_LIMIT, "guest copy transfer budget exhausted");
        let block = (self.next / STAGE_BLOCK) as usize;
        if block == self.staging.len() {
            self.staging
                .push(Arc::new(Buffer::new(gpu, STAGE_BLOCK, Placement::Mapped)?));
        }
        let offset = self.next % STAGE_BLOCK;
        self.next += len;
        if crate::image_memory::shared_budget() {
            STAGING_PEAK.fetch_max(self.staging.len() as u64 * STAGE_BLOCK, Relaxed);
        }
        Ok(Slice {
            buffer: self.staging[block].clone(),
            offset,
        })
    }

    pub(crate) fn has_gpu_writes(&self) -> bool {
        !self.delta.is_empty()
            || !self.downloads.is_empty()
            || !self.written.is_empty()
            || !self.label_writes.is_empty()
            || !self.roots.is_empty()
    }

    pub(crate) fn gather(
        &mut self, gpu: &Arc<Gpu>, cmd: vk::CommandBuffer, runtime: &mut delta::Runtime,
        queries: Option<(vk::QueryPool, u32)>,
    ) -> Result<bool> {
        static TRACE: OnceLock<bool> = OnceLock::new();
        if *TRACE.get_or_init(|| std::env::var_os("OLDWOLF_TRACE_COPY_COST").is_some_and(|v| v == "1")) {
            self.gather_started.get_or_insert_with(std::time::Instant::now);
        }
        delta::take_folded(self);
        if crate::image_memory::scratch_budget() {
            let cursor = (self.gather_job, self.gather_at, self.readback, self.gathered);
            // Changes taken from packed tiles stay: their jobs are not gathered again.
            let folded = self.changed.len();
            let result = runtime.gather_bounded(self, cmd, queries);
            if result.is_err() {
                (self.gather_job, self.gather_at, self.readback, self.gathered) = cursor;
                self.changed.truncate(folded);
            }
            result
        } else {
            delta::gather(self, gpu, cmd)
        }
    }

    pub(crate) fn publish_gather(&mut self) {
        let _time = timing::measure(timing::Phase::Completion);
        let mut publication = dirty::Publication::default();
        for changed in self.changed.drain(..) {
            changed.publish(&self.delta, &mut publication, &mut self.roots);
        }
        publication.flush();
    }

    pub(crate) fn complete(mut self, reuse: &mut Vec<Arc<Buffer>>) {
        let _time = timing::measure(timing::Phase::Completion);
        let completing = self.gather_started.map(|_| std::time::Instant::now());
        UPLOAD.fetch_add(self.upload, Relaxed);
        READBACK.fetch_add(self.readback, Relaxed);
        crate::guest::page_story::published(self.readback + self.gathered + self.mapped_compare);
        DELTA_COMPARED.fetch_add(self.compared, Relaxed);
        DELTA_PAYLOAD.fetch_add(self.gathered, Relaxed);
        MAPPED_COMPARE.fetch_add(self.mapped_compare, Relaxed);
        for (count, bytes) in READBACK_BREAKDOWN.iter().zip([
            self.exact_download, self.bitmap_download, self.gathered, self.deferred_gpu_only,
        ]) {
            count.fetch_add(bytes, Relaxed);
        }
        if self.gathered != 0 {
            DELTA_GATHERS.fetch_add(1, Relaxed);
        }
        for (entry, page, hash) in self.updates {
            entry
                .hashes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(page, hash);
        }
        for (entry, uploads) in self.epochs {
            dirty::completed(&entry, &uploads);
        }
        let mut publication = dirty::Publication::default();
        for changed in self.changed {
            changed.publish(&self.delta, &mut publication, &mut self.roots);
        }
        for written in self.written {
            written.publish(&mut publication, &mut self.roots);
        }
        publication.flush();
        for download in self.downloads {
            download.publish();
        }
        // The waiter which acquires a label must see the ordinary payload
        // from the GPU prefix that signalled it.
        dirty::publish_labels(self.label_writes, &mut self.roots);
        for (_, seed) in self.roots {
            seed.retired();
        }
        let retained = if crate::image_memory::shared_budget() {
            (self.next.div_ceil(STAGE_BLOCK) as usize).clamp(2, 8)
        } else {
            8
        };
        reuse.extend(self.staging.into_iter().take(retained));
        if let (Some(start), Some(end)) = (self.gather_started, completing) {
            let gather_ms = (end - start).as_secs_f64() * 1000.0;
            let complete_ms = end.elapsed().as_secs_f64() * 1000.0;
            if self.compared + self.mapped_compare >= 1 << 20 || gather_ms + complete_ms >= 1.0 {
                let host: u64 = self.delta.iter().map(delta::Job::host_baseline_bytes).sum();
                eprintln!("oldwolf copy cost | batch={} gpu_compare={} host_baseline={host} mapped_compare={} gathered={} gather_ms={gather_ms:.3} complete_ms={complete_ms:.3}",
                    crate::fault::submission_number(), self.compared, self.mapped_compare, self.gathered);
            }
        }
    }
}

impl Download {
    fn publish(self) {
        let base = self.entry.base + self.page * PAGE;
        self.entry
            .hashes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&self.page);
        if !self.entry.unchanged() {
            return;
        }
        let bytes =
            unsafe { std::slice::from_raw_parts(self.destination.pointer(), self.previous.len()) };
        let mut current = [0; PAGE as usize];
        if read(base, &mut current[..self.previous.len()]).is_err() {
            return;
        }
        let mut published = 0;
        for range in self.writes {
            if !crate::direct::cpu_access(base + range.start, range.end - range.start, true) {
                continue;
            }
            let start = range.start as usize;
            let end = range.end as usize;
            let mut cursor = start;
            while cursor < end {
                if bytes[cursor] == self.previous[cursor]
                    || current[cursor] != self.previous[cursor]
                {
                    cursor += 1;
                    continue;
                }
                let first = cursor;
                cursor += 1;
                while cursor < end
                    && bytes[cursor] != self.previous[cursor]
                    && current[cursor] == self.previous[cursor]
                {
                    cursor += 1;
                }
                let address = base + first as u64;
                let count = cursor - first;
                let mut written = 0;
                // This runs after the fence under the title mapping read lock.
                // Only changed bytes are written, within a live writable range.
                let ok = unsafe {
                    WriteProcessMemory(
                        GetCurrentProcess(),
                        address as *mut _,
                        bytes[first..cursor].as_ptr().cast(),
                        count,
                        &mut written,
                    )
                };
                if ok != 0 && written == count {
                    published += count as u64;
                }
            }
        }
        if published != 0 {
            COMMITTED.fetch_add(published, Relaxed);
            guest::host_write_observed(base as usize, self.previous.len());
        }
    }
}

#[cfg(test)]
mod vram_headroom_tests {
    use super::*;

    #[test]
    fn headroom_floor_allows_exact_and_blocks_deficit() {
        let floor = 1024 << 20;
        let req = 64 << 20;
        assert!(headroom_floor_allows(floor + req, req, floor));
        assert!(!headroom_floor_allows(floor + req - 1, req, floor));
        assert!(!headroom_floor_allows(0, 4096, floor));
        assert!(!headroom_floor_allows(u64::MAX - 1, 2, u64::MAX));
    }

    #[test]
    fn promote_and_trim_thresholds_honor_active_headroom_floor() {
        assert_eq!(promote_room_threshold(VRAM_FLOOR, true), BUFFER_TIER_RESERVE);
        assert_eq!(promote_room_threshold(1024 << 20, true), (1024 << 20) + SCRATCH_BUDGET);
        assert_eq!(promote_room_threshold(512 << 20, true), BUFFER_TIER_RESERVE);
        assert_eq!(trim_pressure_threshold(VRAM_FLOOR), LOCAL_RESERVE);
        assert_eq!(trim_pressure_threshold(1024 << 20), 1024 << 20);
        assert_eq!(trim_pressure_threshold(512 << 20), LOCAL_RESERVE);
    }
}

#[cfg(test)]
mod root_range_tests {
    use super::*;

    #[test]
    fn one_read_covers_all_clipped_stores() {
        let mut old = Batch::default();
        let mut new = Batch::default();
        let id = u64::MAX;
        let ranges = [0..4, 8..12, 16..24, 28..32];
        for base in [100, 120, 100] {
            old.use_buffer(id, base, 18, false);
            for r in &ranges {
                if r.start < 18 {
                    old.use_buffer(id, base + r.start, r.end.min(18) - r.start, true);
                }
            }
            assert_eq!(new.use_root_ranges(id, base, 18, ranges.iter().cloned()), 8);
        }
        let old = old.0.get_mut(&id).unwrap();
        let new = new.0.get_mut(&id).unwrap();
        assert_eq!(old.read.len(), 12);
        assert_eq!(new.read.len(), 3);
        assert_eq!(new.write, old.write);
        assert_eq!(merge(&mut new.read, 512), merge(&mut old.read, 512));
        assert!(!new.explicit_write);
    }
}

#[cfg(test)]
mod texture_room_tests {
    use super::*;

    #[test]
    fn space_in_the_blocks_is_room_for_textures() {
        let keep = 448 << 20;
        // core2-77: 394 MiB outside the blocks, 1,244 inside.
        assert!(textures_are_full(394 << 20, 0, keep, 0));
        assert!(!textures_are_full(394 << 20, 1244 << 20, keep, 64 << 20));
        assert!(textures_are_full(100 << 20, 340 << 20, keep, 0));
        assert!(!textures_are_full(u64::MAX, 1 << 20, keep, 1 << 20), "nobody has asked the driver yet");
    }

    #[test]
    fn a_misfit_is_told_once() {
        note_texture_misfit(5);
        note_texture_misfit(3);
        assert_eq!((take_texture_misfit(), take_texture_misfit()), (5, 0));
    }
}

#[cfg(test)]
mod copy_alias_tests {
    use super::*;

    fn test_entry(base: u64, bytes: u64, physical: Vec<(u64, u64, u64)>) -> Arc<Entry> {
        Arc::new(Entry {
            base,
            bytes,
            lease: guest::AddressLease::capture(base, bytes),
            checked_mapping: AtomicU64::new(0),
            host: false,
            sparse: false,
            raw_root: false,
            raw_seeded: AtomicBool::new(false),
            buffer: Weak::new(),
            hashes: Mutex::default(),
            history: Mutex::default(),
            physical: OnceLock::from(physical),
            last_used: AtomicU64::new(0),
            consecutive: AtomicU64::new(0),
            writable: AtomicBool::new(false),
            written_tier: false,
            staged: AtomicBool::new(false),
        })
    }

    #[test]
    fn in_flight_writes_conflict_by_address_not_by_copy() {
        let entry = || Some(test_entry(0x10_0000, 0x4_0000, vec![(9, 0x50_0000, 0x54_0000)]));
        let mut older = Batch::default();
        older.use_buffer(1, 0x1000, 64, true);
        older.0.get_mut(&1).unwrap().entry = entry();
        let written = older.written_ranges();
        assert_eq!(written.va, vec![0x10_1000..0x10_2000]);
        assert_eq!(written.physical, vec![(9, 0x50_1000, 0x50_2000)]);

        let next = |id: u64, offset: u64, write: bool, entry: Option<Arc<Entry>>| {
            let mut batch = Batch::default();
            batch.use_buffer(id, offset, 16, write);
            batch.0.get_mut(&id).unwrap().entry = entry;
            batch.intersects_cpu_ranges(&written.va, &[], &written.physical, &[])
        };
        // Same page: an upload would replace the unpublished bytes.
        assert!(next(1, 0x1800, false, entry()));
        assert!(next(1, 0x1000, true, entry()));
        // Same copy, other 64 KiB window: independent, also when both write.
        assert!(!next(1, 0x2_0000, false, entry()));
        assert!(!next(1, 0x2_0000, true, entry()));
        // Another copy of the same address, and of the same memory elsewhere.
        assert!(next(2, 0x1000, false, entry()));
        assert!(next(3, 0x1000, false, Some(test_entry(0x90_0000, 0x4_0000, vec![(9, 0x50_0000, 0x54_0000)]))));
        assert!(!next(4, 0x1000, false, Some(test_entry(0x90_0000, 0x4_0000, vec![(7, 0x50_0000, 0x54_0000)]))));
    }

    #[test]
    fn same_copy_reads_of_own_writes_need_no_wait() {
        let entry = || Some(test_entry(0x10_0000, 0x4_0000, vec![(9, 0x50_0000, 0x54_0000)]));
        let mut older = Batch::default();
        older.use_buffer(1, 0x1000, 64, true);
        older.0.get_mut(&1).unwrap().entry = entry();
        let written = older.written_ranges();
        let writers = older.writes_by_copy();
        assert_eq!(writers.va, vec![(1, 0x10_1000..0x10_2000)]);
        assert_eq!(writers.physical, vec![(1, 9, 0x50_1000, 0x50_2000)]);
        let next = |id: u64, offset: u64, write: bool, entry: Option<Arc<Entry>>, bypass: &[Range<u64>]| {
            let mut batch = Batch::default();
            batch.use_buffer(id, offset, 16, write);
            batch.0.get_mut(&id).unwrap().entry = entry;
            batch.reads_only_own_writes(&written.va, &[], &written.physical, &[], &writers, bypass, &[])
        };
        // The same copy reads what it wrote: queue order is enough.
        assert!(next(1, 0x1800, false, entry(), &[]));
        // It writes there too, another copy of the address or of the memory
        // reads it, or a write without a copy is there: wait.
        // (Without OLDWOLF_SAME_COPY_WAW; the switch is tested below, so the env must not decide here.)
        {
            let mut batch = Batch::default();
            batch.use_buffer(1, 0x1000, 16, true);
            batch.0.get_mut(&1).unwrap().entry = entry();
            assert!(batch.own_writes_refusal_with(&written.va, &[], &written.physical, &[], &writers, &[], &[], false, false, false).is_some());
        }
        assert!(!next(2, 0x1000, false, entry(), &[]));
        assert!(!next(3, 0x1000, false, Some(test_entry(0x90_0000, 0x4_0000, vec![(9, 0x50_0000, 0x54_0000)])), &[]));
        assert!(!next(1, 0x1800, false, entry(), &[0x10_1000..0x10_2000]));

        // OLDWOLF_SAME_COPY_WAW: the same copy writes over its own in-flight
        // writes without a wait; another copy, a bypass write or a host-mapped
        // copy still waits.
        let waw = |id: u64, offset: u64, entry: Option<Arc<Entry>>, bypass: &[Range<u64>]| {
            let mut batch = Batch::default();
            batch.use_buffer(id, offset, 16, true);
            batch.0.get_mut(&id).unwrap().entry = entry;
            batch.own_writes_refusal_with(&written.va, &[], &written.physical, &[], &writers, bypass, &[], true, false, false)
        };
        if entry().is_some_and(|e| !e.host) {
            assert_eq!(waw(1, 0x1000, entry(), &[]), None);
        }
        assert_eq!(waw(2, 0x1000, entry(), &[]), Some("skip_refused.write_after_write.other_copy"));
        assert_eq!(waw(1, 0x1000, entry(), &[0x10_1000..0x10_2000]), Some("skip_refused.write_after_write.bypass"));
        let host = || {
            let mut e = test_entry(0x10_0000, 0x4_0000, vec![(9, 0x50_0000, 0x54_0000)]);
            Arc::get_mut(&mut e).unwrap().host = true;
            Some(e)
        };
        assert_eq!(waw(1, 0x1000, host(), &[]), Some("skip_refused.write_after_write.host"));

        // CopyWriters::meets (OLDWOLF_ARENA_READ_NO_DRAIN): va or physical.
        let cw = CopyWriters { va: vec![(1, 0x1000..0x2000)], physical: vec![(1, 9, 0x5000, 0x6000)], mapped: vec![] };
        assert!(cw.meets(&(0x1800..0x1900), &[]));
        assert!(!cw.meets(&(0x2000..0x3000), &[]));
        assert!(cw.meets(&(0x8000..0x8100), &[(9, 0x5f00, 0x6100)]));
        assert!(!cw.meets(&(0x8000..0x8100), &[(8, 0x5f00, 0x6100), (0, 0x5000, 0x6000)]));
        assert!(!CopyWriters::default().meets(&(0..u64::MAX), &[(9, 0, u64::MAX)]));

        // OLDWOLF_HOST_WAW: the first refusal stages the host copy and still
        // waits; once staged and no in-flight batch used its mapping, the
        // same-copy write skips the wait. A mapped in-flight writer still waits.
        let host_waw = |entry: Option<Arc<Entry>>, writers: &CopyWriters| {
            let mut batch = Batch::default();
            batch.use_buffer(1, 0x1000, 16, true);
            batch.0.get_mut(&1).unwrap().entry = entry;
            batch.own_writes_refusal_with(&written.va, &[], &written.physical, &[], writers, &[], &[], true, false, true)
        };
        let staged = host();
        let mut mapped_writers = CopyWriters { va: writers.va.clone(), physical: writers.physical.clone(), mapped: vec![1] };
        assert_eq!(host_waw(staged.clone(), &mapped_writers), Some("skip_refused.write_after_write.host"));
        assert!(staged.as_ref().unwrap().staged.load(std::sync::atomic::Ordering::Acquire));
        assert!(!staged.as_ref().unwrap().host_mapped());
        assert_eq!(host_waw(staged.clone(), &mapped_writers), Some("skip_refused.write_after_write.host"));
        mapped_writers.mapped.clear();
        assert_eq!(host_waw(staged.clone(), &mapped_writers), None);
        // Switch off: never staged, always waits.
        let plain = host();
        assert_eq!(waw(1, 0x1000, plain.clone(), &[]), Some("skip_refused.write_after_write.host"));
        assert!(!plain.unwrap().staged.load(std::sync::atomic::Ordering::Acquire));

        // No upload history yet: the page would be uploaded, so the guard waits.
        let mut reader = Batch::default();
        reader.use_buffer(1, 0x1800, 16, false);
        reader.0.get_mut(&1).unwrap().entry = entry();
        assert!(reader.uploads_into(&[0x10_1000..0x10_2000]));
        assert!(!reader.uploads_into(&[0x20_0000..0x20_1000]));
    }

    #[test]
    fn in_place_after_gpu_only_writes_needs_no_wait() {
        let in_flight = [0x20_0000..0x20_1000];
        let no_writers = Batch::default().writes_by_copy();
        let mut copier = Batch::default();
        copier.use_buffer(1, 0x800, 64, true);
        copier.0.get_mut(&1).unwrap().entry = Some(test_entry(0x20_0000, 0x4_0000, vec![(9, 0x50_0000, 0x54_0000)]));
        let copy_writers = copier.writes_by_copy();
        let check = |write: bool, writers: &CopyWriters, bypass: &[Range<u64>], allow: bool| {
            let mut batch = Batch::default();
            batch.use_in_place(0x20_0800, 64, write, None);
            batch.own_writes_refusal_with(&in_flight, &[], &[], &[], writers, bypass, &[], false, allow, false)
        };
        // Written straight into guest memory on the GPU: queue order is enough.
        assert_eq!(check(false, &no_writers, &in_flight, true), None);
        assert_eq!(check(true, &no_writers, &in_flight, true), None);
        // Switch off, not covered by GPU-only writes, or a copy wrote there: wait.
        assert_eq!(check(false, &no_writers, &in_flight, false), Some("skip_refused.in_place"));
        assert_eq!(check(false, &no_writers, &[], true), Some("skip_refused.in_place"));
        assert_eq!(check(false, &no_writers, &[0x20_0000..0x20_0400], true), Some("skip_refused.in_place"));
        assert_eq!(check(false, &copy_writers, &in_flight, true), Some("skip_refused.in_place"));
        // Covered by two pieces is still covered.
        assert_eq!(check(false, &no_writers, &[0x20_0000..0x20_0900, 0x20_0880..0x20_1000], true), None);
    }

    #[test]
    fn command_covers_va_only_its_own_copy_uses() {
        let mut batch = Batch::default();
        // Command A (0) reads R = 0x20_0100..0x20_0200 through copy 1.
        batch.set_command(Some(0));
        batch.use_buffer(1, 0x100, 0x100, false);
        batch.0.get_mut(&1).unwrap().entry = Some(test_entry(0x20_0000, 0x4_0000, vec![(9, 0x50_0000, 0x54_0000)]));
        // Command B (1) reads R in place.
        batch.set_command(Some(1));
        batch.use_in_place(0x20_0100, 0x100, false, None);
        batch.clear_command();
        assert!(batch.command_covers_va(0, 0x20_0100..0x20_0200));
        assert!(batch.command_covers_va(0, 0x20_0180..0x20_01c0));
        assert!(!batch.command_covers_va(0, 0x20_0100..0x20_0201));
        // B has no copy use of its own: R is not covered for B, so B waits.
        assert!(!batch.command_covers_va(1, 0x20_0100..0x20_0200));
        assert!(!batch.command_covers_va(2, 0x20_0100..0x20_0200));
        // A use without an entry covers nothing.
        let mut bare = Batch::default();
        bare.set_command(Some(0));
        bare.use_buffer(2, 0, 0x1000, false);
        assert!(!bare.command_covers_va(0, 0..0x10));
    }

    #[test]
    fn renewed_entry_forgets_uploads_and_keeps_identity() {
        let old = test_entry(0x7000, 64, vec![(9, 0, 64)]);
        old.hashes.lock().unwrap().insert(0, blake3::hash(b"old"));
        old.writable.store(true, Relaxed);
        let new = old.renewed();
        assert_eq!((new.base, new.bytes, new.host), (old.base, old.bytes, old.host));
        assert!(new.hashes.lock().unwrap().is_empty() && new.physical.get().is_none());
        assert!(new.writable.load(Relaxed) && new.unchanged());
    }

    #[test]
    fn only_fully_mapped_ranges_are_renewed() {
        use guest::GuestRangeKind as K;
        for kind in [K::LiveXMem, K::HostCommitted, K::HostReadOnly] {
            assert!(renewable(kind, false));
        }
        for kind in [K::DeadXMem, K::Unmapped, K::PartialXMem] {
            assert!(!renewable(kind, false));
        }
        assert!(renewable(K::PartialXMem, true) && !renewable(K::Unmapped, true));
    }

    #[test]
    fn split_at_returns_later_conflicting_command() {
        let mut batch = Batch::default();
        batch.set_command(Some(2));
        batch.use_buffer(1, 0, 64, false);
        batch.set_command(Some(5));
        batch.use_buffer(2, 0, 64, true);
        batch.0.get_mut(&1).unwrap().entry = Some(test_entry(0x1000, 64, vec![(0, 0x1000, 0x1040)]));
        batch.0.get_mut(&2).unwrap().entry = Some(test_entry(0x1000, 64, vec![(0, 0x1000, 0x1040)]));

        let err = batch.check_aliases(false).unwrap_err();
        let alias = err.downcast_ref::<CopyAlias>().expect("expected CopyAlias");
        assert_eq!(alias.split_at(), Some(5));
    }

    #[test]
    fn split_at_picks_earliest_conflict_and_tracks_write_command() {
        let mut batch = Batch::default();
        // Earlier physical address conflicts later (cmd 4 read vs cmd 7 write -> 7).
        batch.set_commands(Some(0), Some(7));
        batch.use_buffer(1, 0, 64, true);
        batch.set_commands(Some(4), None);
        batch.use_buffer(2, 0, 64, false);
        // Later physical address conflicts earlier (cmd 1 write vs cmd 3 read -> 3).
        batch.set_command(Some(1));
        batch.use_buffer(3, 0, 64, true);
        batch.set_command(Some(3));
        batch.use_buffer(4, 0, 64, false);

        batch.0.get_mut(&1).unwrap().entry = Some(test_entry(0x1000, 64, vec![(0, 0x1000, 0x1040)]));
        batch.0.get_mut(&2).unwrap().entry = Some(test_entry(0x1000, 64, vec![(0, 0x1000, 0x1040)]));
        batch.0.get_mut(&3).unwrap().entry = Some(test_entry(0x2000, 64, vec![(0, 0x2000, 0x2040)]));
        batch.0.get_mut(&4).unwrap().entry = Some(test_entry(0x2000, 64, vec![(0, 0x2000, 0x2040)]));

        let err = batch.check_aliases(false).unwrap_err();
        let alias = err.downcast_ref::<CopyAlias>().expect("expected CopyAlias");
        assert_eq!(alias.split_at(), Some(3));
    }

    #[test]
    fn split_at_is_none_when_command_index_missing() {
        let mut batch = Batch::default();
        batch.set_command(Some(2));
        batch.use_buffer(1, 0, 64, false);
        batch.clear_command();
        batch.use_buffer(2, 0, 64, true);
        batch.0.get_mut(&1).unwrap().entry = Some(test_entry(0x1000, 64, vec![(0, 0x1000, 0x1040)]));
        batch.0.get_mut(&2).unwrap().entry = Some(test_entry(0x1000, 64, vec![(0, 0x1000, 0x1040)]));

        let err = batch.check_aliases(false).unwrap_err();
        let alias = err.downcast_ref::<CopyAlias>().expect("expected CopyAlias");
        assert_eq!(alias.split_at(), None);
    }

    #[test]
    fn intersects_cpu_ranges_handles_pages_and_in_place() {
        let mut batch = Batch::default();
        batch.use_buffer(1, 0x100, 64, false);
        batch.0.get_mut(&1).unwrap().entry = Some(test_entry(0x10_0000, 0x2000, vec![(0, 0x10_0000, 0x10_2000)]));
        batch.use_in_place(0x20_0000, 64, true, None);

        // Unrelated CPU write does not intersect.
        assert!(!batch.intersects_cpu_ranges(&[0x30_0000..0x30_0008], &[], &[], &[]));
        // Same 4 KiB page (or 64 KiB window) as buffer read intersects.
        // With page versions only the bytes the batch reads count.
        assert_eq!(batch.intersects_cpu_ranges(&[0x10_0200..0x10_0208], &[], &[], &[]), !write_watch::enabled());
        assert!(batch.intersects_cpu_ranges(&[0x10_0110..0x10_0118], &[], &[], &[]));
        // In-place write intersects a deferred CPU read of the same address.
        assert!(batch.intersects_cpu_ranges(&[], &[0x20_0010..0x20_0020], &[], &[]));
        // Reading an in-place write target intersects.
        assert!(batch.intersects_cpu_ranges(&[0x20_0020..0x20_0024], &[], &[], &[]));
    }

    #[test]
    fn intersects_cpu_ranges_handles_core_memory_without_copy_writes() {
        let mut batch = Batch::default();
        batch.use_core(0x40_0000, 256, false);
        batch.use_core(0x50_0000, 128, true);

        // Must not trigger copy-backing `has_writes()` or `has_in_place_writes()`.
        assert!(!batch.has_writes());
        assert!(!batch.has_in_place_writes());

        // Overlapping deferred CPU write hits read-only core range (RAW).
        assert!(batch.intersects_cpu_ranges(&[0x40_0040..0x40_0048], &[], &[], &[]));
        // Deferred CPU read does NOT hit read-only core range.
        assert!(!batch.intersects_cpu_ranges(&[], &[0x40_0040..0x40_0048], &[], &[]));
        // Deferred CPU read DOES hit writable core range (WAR).
        assert!(batch.intersects_cpu_ranges(&[], &[0x50_0010..0x50_0018], &[], &[]));
        // Disjoint CPU write/read misses both.
        assert!(!batch.intersects_cpu_ranges(
            &[0x60_0000..0x60_0008],
            &[0x60_0000..0x60_0008],
            &[],
            &[],
        ));
    }

    #[test]
    fn memory_recover_stage_order_and_single_line_log() {
        const MIB: u64 = 1 << 20;
        let mut recover = MemoryRecover::with_enabled(true, 2);
        let mut waits = 0u32;
        let mut visited = Vec::new();

        // First 2 steps are brief retries without touching reclaim stages.
        assert!(recover.step(|| waits += 1, |s| { visited.push(s); 0 }));
        assert!(recover.step(|| waits += 1, |s| { visited.push(s); 0 }));
        assert_eq!(waits, 2);
        assert!(visited.is_empty());

        // Stage 0 (RestingTargets) frees 1670 MiB -> returns true immediately so caller can retry.
        assert!(recover.step(|| waits += 1, |s| {
            visited.push(s);
            match s {
                ReclaimStage::RestingTargets => 1670 * MIB,
                ReclaimStage::HotBlocks => 64 * MIB,
                _ => 0,
            }
        }));
        assert_eq!(visited, vec![ReclaimStage::RestingTargets]);

        // What was given back may still be in use: two waits before more goes.
        assert!(recover.step(|| waits += 1, |s| { visited.push(s); 0 }));
        assert!(recover.step(|| waits += 1, |s| { visited.push(s); 0 }));
        assert_eq!((waits, visited.len()), (4, 1));

        // Next failure skips empty SpareBuffers & LoadsKept and stops at HotBlocks (64 MiB).
        assert!(recover.step(|| waits += 1, |s| {
            visited.push(s);
            match s {
                ReclaimStage::HotBlocks => 64 * MIB,
                _ => 0,
            }
        }));
        assert_eq!(
            visited,
            vec![
                ReclaimStage::RestingTargets,
                ReclaimStage::SpareBuffers,
                ReclaimStage::LoadsKept,
                ReclaimStage::HotBlocks,
            ]
        );

        // Next failure tries TextureMips (0 bytes) and returns false (give up).
        assert!(recover.step(|| waits += 1, |_| 0) && recover.step(|| waits += 1, |_| 0));
        assert!(!recover.step(|| waits += 1, |s| {
            visited.push(s);
            0
        }));
        assert_eq!(visited, ReclaimStage::ALL.to_vec());

        let line = recover.format_line(Some("NativeDraw(vs=1)"));
        assert!(!line.contains('\n'));
        assert_eq!(
            line,
            "oldwolf memory full | gave_back=resting_targets:1670.0MiB,hot_blocks:64.0MiB total_mib=1734.0 left_out=NativeDraw(vs=1)"
        );
    }
}
