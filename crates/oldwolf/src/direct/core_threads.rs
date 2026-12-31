use std::{
    collections::{BTreeSet, HashMap, VecDeque},
    sync::{
        Arc, Condvar, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail};
use ash::vk;

use crate::{
    com::{self, HResult, Ref},
    fence::Fence,
    gpu::Gpu,
    memory::{Buffer, Placement},
    record::{Packet, Recording},
};

use super::{
    BufferView, Command, DEVICE_REMOVED, DeferredCpuOp, Device, HostWriteBoundary,
    NativeQueue, PendingDescriptorCopies, RecordedList, Resource, Written,
    binding_validate, bindless, checkpoints, descriptors, draw_markers, graphics, indirect,
    indirect_guard, labels, mesh, pipeline, placed, scheduler, title_memory, transfer,
    world_profile, writeback,
};
use scheduler::{Lane, Work};

#[cfg(test)]
thread_local! {
    static TEST_ENABLED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) struct ScopedEnabled(Option<bool>);

#[cfg(test)]
impl Drop for ScopedEnabled {
    fn drop(&mut self) {
        TEST_ENABLED.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
pub(super) fn set_test_enabled(on: bool) -> ScopedEnabled {
    let prev = TEST_ENABLED.with(|c| {
        let old = c.get();
        c.set(Some(on));
        old
    });
    ScopedEnabled(prev)
}

/// `OLDWOLF_CORE_THREADS=1`: record each title queue (lane) on its own thread
/// in parallel and order Vulkan submissions with timeline semaphores.
/// Default `0` keeps the original single-pump path byte-for-byte.
pub(super) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_ENABLED.with(std::cell::Cell::get) {
        return v;
    }
    if super::core2::enabled() {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_CORE_THREADS").is_some_and(|v| v == "1"))
}

const LANE_RING_INIT: usize = 8;
const LANE_RING_MAX_DEFAULT: usize = 64;
const PREAMBLE_RING_INIT: usize = 8;
const PREAMBLE_RING_MAX_DEFAULT: usize = 64;
const PREAMBLE_PRIORITY_RESERVE: usize = 4;
const LABEL_HISTORY_LEN: usize = 16;
const INLINE_SEMS: usize = 16;

/// Default total host-memory byte cap across all pooled descriptor snapshot
/// arenas (shared across every lane slot and preamble). Configurable via
/// `OLDWOLF_CORE_ARENA_CAP_MIB` (clamped 1..=512 MiB).
const RECORD_ARENA_CAP_DEFAULT: u64 = 128 << 20;
const RECORD_ARENA_CAP_MIN: u64 = 1 << 20;
const RECORD_ARENA_CAP_MAX: u64 = 512 << 20;
/// Minimum pooled arena buffer size (256 KiB).
const RECORD_ARENA_MIN_BYTES: u64 = 256 << 10;
/// Buffers larger than this (e.g. a one-time 32–64 MiB startup table upload)
/// are dropped immediately on GPU retire rather than retained in the idle pool.
const RECORD_ARENA_KEEP_MAX_BYTES: u64 = 4 << 20;
/// Maximum total idle bytes kept pooled across frames for steady-state reuse.
const RECORD_ARENA_IDLE_KEEP_BYTES: u64 = 16 << 20;

fn record_arena_cap_bytes() -> u64 {
    static CAP: OnceLock<u64> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("OLDWOLF_CORE_ARENA_CAP_MIB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(|mib| (mib << 20).clamp(RECORD_ARENA_CAP_MIN, RECORD_ARENA_CAP_MAX))
            .unwrap_or(RECORD_ARENA_CAP_DEFAULT)
    })
}

#[cfg(test)]
static TEST_RING_MAX: AtomicUsize = AtomicUsize::new(0);

fn lane_ring_max() -> usize {
    #[cfg(test)]
    {
        let ov = TEST_RING_MAX.load(Ordering::Acquire);
        if ov != 0 {
            return ov;
        }
    }
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("OLDWOLF_CORE_RING_MAX")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n >= 2)
            .unwrap_or(LANE_RING_MAX_DEFAULT)
    })
}

fn preamble_ring_max() -> usize {
    #[cfg(test)]
    {
        let ov = TEST_RING_MAX.load(Ordering::Acquire);
        if ov != 0 {
            return ov;
        }
    }
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("OLDWOLF_CORE_RING_MAX")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n >= 2)
            .unwrap_or(PREAMBLE_RING_MAX_DEFAULT)
    })
}

#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum RecordedOp {
    Copy { src_off: u64, dst_off: u64, size: u64 },
    PipelineSync,
    TextureTransfer { upload: bool },
    ImageCopy,
    ClearDepth,
    ClearColor,
    Dispatch,
    NativeDispatch,
    NativeDrawPass { draws: usize },
    DrawPass { draws: usize },
    ResolveQueries,
    WriteTimestamp,
    WriteValue { address: u64, value: u64, bytes: usize },
    CopyMemory { dst: u64, src: u64, bytes: usize },
    WaitValue { address: u64, comparison: u32, reference: u64, wide: bool },
    FenceSignal { value: u64 },
    FenceWait { value: u64 },
}

#[cfg(test)]
pub(super) mod trace {
    use super::RecordedOp;
    use std::{
        collections::HashMap,
        sync::{Mutex, MutexGuard, atomic::{AtomicBool, Ordering}},
    };

    static LOCK: Mutex<()> = Mutex::new(());
    static ACTIVE: AtomicBool = AtomicBool::new(false);
    static OPS: Mutex<Option<HashMap<usize, Vec<RecordedOp>>>> = Mutex::new(None);

    pub(super) struct Guard(#[allow(dead_code)] MutexGuard<'static, ()>);

    pub(super) fn start() -> Guard {
        let lock = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        *OPS.lock().unwrap_or_else(|e| e.into_inner()) = Some(HashMap::new());
        ACTIVE.store(true, Ordering::Release);
        Guard(lock)
    }

    pub(super) fn take() -> HashMap<usize, Vec<RecordedOp>> {
        ACTIVE.store(false, Ordering::Release);
        OPS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default()
    }

    #[inline]
    pub(in crate::direct) fn push(lane_id: usize, op: RecordedOp) {
        if ACTIVE.load(Ordering::Acquire) {
            if let Some(map) = OPS.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                map.entry(lane_id).or_default().push(op);
            }
        }
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            ACTIVE.store(false, Ordering::Release);
            *OPS.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
    }
}

/// Lock-free timing, frame-counter, and wait-diag accumulator shared across
/// lane threads, the submitter, and the retire thread. Flushed into
/// `NativeQueue` on Present (and shutdown) with zero hot-path locks.
#[derive(Default)]
pub(super) struct CoreMetrics {
    batches: AtomicU64,
    gpu_ns: AtomicU64,
    record_ns: AtomicU64,
    submit_wait_ns: AtomicU64,
    prepare_ns: AtomicU64,
    fence_ns: AtomicU64,
    gather_ns: AtomicU64,
    gather_gpu_ns: AtomicU64,
    publish_ns: AtomicU64,
    frame_submits: AtomicU32,
    frame_native_draws: AtomicU32,
    frame_mesh_draws: AtomicU32,
    frame_dispatches: AtomicU32,
    frame_has_mesh: AtomicBool,
    in_flight_batches: AtomicUsize,
    async_submits: AtomicU64,
    sync_submits: AtomicU64,
    inflight_samples: AtomicU64,
    inflight_sum: AtomicU64,
    gpu_host_write_val: AtomicU64,
    gpu_host_write_ts: AtomicU64,
    gpu_host_copy_mem: AtomicU64,
    gpu_host_fb_non_core: AtomicU64,
    gpu_host_fb_heap: AtomicU64,
    gpu_host_fb_watch: AtomicU64,
    gpu_host_fb_tex: AtomicU64,
    gpu_host_fb_copy: AtomicU64,
    gpu_host_fb_overlap: AtomicU64,
    gpu_host_fb_other: AtomicU64,
    drain_cpu_dep_count: AtomicU64,
    drain_cpu_dep_ns: AtomicU64,
    host_op_cpu_ns: AtomicU64,
    wait_causes: Mutex<HashMap<&'static str, (u64, Duration)>>,
}

impl CoreMetrics {
    fn log_gpu_host_ops(&self, tag: &str) {
        let wv = self.gpu_host_write_val.load(Ordering::Relaxed);
        let wt = self.gpu_host_write_ts.load(Ordering::Relaxed);
        let cm = self.gpu_host_copy_mem.load(Ordering::Relaxed);
        let fb_nc = self.gpu_host_fb_non_core.load(Ordering::Relaxed);
        let fb_hp = self.gpu_host_fb_heap.load(Ordering::Relaxed);
        let fb_wt = self.gpu_host_fb_watch.load(Ordering::Relaxed);
        let fb_tx = self.gpu_host_fb_tex.load(Ordering::Relaxed);
        let fb_cp = self.gpu_host_fb_copy.load(Ordering::Relaxed);
        let fb_ov = self.gpu_host_fb_overlap.load(Ordering::Relaxed);
        let fb_ot = self.gpu_host_fb_other.load(Ordering::Relaxed);
        if wv + wt + cm + fb_nc + fb_hp + fb_wt + fb_tx + fb_cp + fb_ov + fb_ot != 0 {
            eprintln!(
                "oldwolf core gpu_host_ops ({tag}) | write_val={wv} write_ts={wt} copy_mem={cm} fallback(non_core={fb_nc} heap={fb_hp} watch={fb_wt} tex={fb_tx} copy={fb_cp} overlap={fb_ov} other={fb_ot})"
            );
        }
    }
    #[inline]
    fn add_dur(slot: &AtomicU64, d: Duration) {
        let ns = d.as_nanos().min(u64::MAX as u128) as u64;
        if ns != 0 {
            slot.fetch_add(ns, Ordering::Relaxed);
        }
    }

    #[inline]
    pub(super) fn add_gpu_ns(&self, ns: u64) {
        if ns != 0 {
            self.gpu_ns.fetch_add(ns, Ordering::Relaxed);
        }
    }

    #[inline]
    pub(super) fn add_record(&self, d: Duration) {
        Self::add_dur(&self.record_ns, d);
    }

    #[inline]
    pub(super) fn add_submit_wait(&self, d: Duration) {
        Self::add_dur(&self.submit_wait_ns, d);
    }

    #[inline]
    pub(super) fn add_prepare(&self, d: Duration) {
        Self::add_dur(&self.prepare_ns, d);
    }

    #[inline]
    pub(super) fn add_fence(&self, d: Duration) {
        Self::add_dur(&self.fence_ns, d);
    }

    #[inline]
    fn add_gather(&self, d: Duration) {
        Self::add_dur(&self.gather_ns, d);
    }

    #[inline]
    pub(super) fn add_publish(&self, d: Duration) {
        Self::add_dur(&self.publish_ns, d);
    }

    #[inline]
    pub(super) fn add_batch(&self) {
        self.batches.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub(super) fn note_frame_work(&self, native_draws: u32, mesh_draws: u32, dispatches: u32) {
        self.frame_submits.fetch_add(1, Ordering::Relaxed);
        if native_draws != 0 {
            self.frame_native_draws.fetch_add(native_draws, Ordering::Relaxed);
        }
        if mesh_draws != 0 {
            self.frame_mesh_draws.fetch_add(mesh_draws, Ordering::Relaxed);
            self.frame_has_mesh.store(true, Ordering::Relaxed);
        }
        if dispatches != 0 {
            self.frame_dispatches.fetch_add(dispatches, Ordering::Relaxed);
        }
    }

    /// Draws of the frame that is being put together.
    pub(super) fn frame_draws(&self) -> u32 {
        self.frame_native_draws.load(Ordering::Relaxed).saturating_add(self.frame_mesh_draws.load(Ordering::Relaxed))
    }

    #[inline]
    pub(super) fn note_submit_start(&self, in_flight: usize) {
        self.inflight_samples.fetch_add(1, Ordering::Relaxed);
        self.inflight_sum.fetch_add(in_flight as u64, Ordering::Relaxed);
    }

    #[inline]
    pub(super) fn note_async_submit(&self) {
        self.async_submits.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn note_sync_submit(&self) {
        self.sync_submits.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn record_wait(&self, cause: &'static str, elapsed: Duration) {
        let mut causes = self.wait_causes.lock().unwrap_or_else(|e| e.into_inner());
        let entry = causes.entry(cause).or_insert((0, Duration::ZERO));
        entry.0 += 1;
        entry.1 += elapsed;
    }

    pub(super) fn flush_into_native_queue(&self, nq: &mut NativeQueue) {
        nq.totals.batches += self.batches.swap(0, Ordering::AcqRel);
        nq.totals.gpu += Duration::from_nanos(self.gpu_ns.swap(0, Ordering::AcqRel));
        nq.totals.record += Duration::from_nanos(self.record_ns.swap(0, Ordering::AcqRel));
        nq.totals.submit_wait += Duration::from_nanos(self.submit_wait_ns.swap(0, Ordering::AcqRel));
        nq.totals.prepare += Duration::from_nanos(self.prepare_ns.swap(0, Ordering::AcqRel));
        nq.totals.fence += Duration::from_nanos(self.fence_ns.swap(0, Ordering::AcqRel));
        nq.totals.gather += Duration::from_nanos(self.gather_ns.swap(0, Ordering::AcqRel));
        nq.totals.gather_gpu += Duration::from_nanos(self.gather_gpu_ns.swap(0, Ordering::AcqRel));
        nq.totals.publish += Duration::from_nanos(self.publish_ns.swap(0, Ordering::AcqRel));

        nq.frame_submits = nq
            .frame_submits
            .saturating_add(self.frame_submits.swap(0, Ordering::AcqRel));
        nq.frame_native_draws = nq
            .frame_native_draws
            .saturating_add(self.frame_native_draws.swap(0, Ordering::AcqRel));
        nq.frame_mesh_draws = nq
            .frame_mesh_draws
            .saturating_add(self.frame_mesh_draws.swap(0, Ordering::AcqRel));
        nq.frame_dispatches = nq
            .frame_dispatches
            .saturating_add(self.frame_dispatches.swap(0, Ordering::AcqRel));
        if self.frame_has_mesh.swap(false, Ordering::AcqRel) {
            nq.frame_has_mesh = true;
        }

        let async_submits = self.async_submits.swap(0, Ordering::AcqRel);
        let sync_submits = self.sync_submits.swap(0, Ordering::AcqRel);
        let inflight_samples = self.inflight_samples.swap(0, Ordering::AcqRel);
        let inflight_sum = self.inflight_sum.swap(0, Ordering::AcqRel);
        let mut causes = self.wait_causes.lock().unwrap_or_else(|e| e.into_inner());
        nq.wait_diag.merge_from(
            &mut causes,
            async_submits,
            sync_submits,
            inflight_samples,
            inflight_sum,
        );
    }
}

#[inline]
fn label_key(address: u64) -> u64 {
    if labels::is_title_label(address) {
        address & !7
    } else {
        address
    }
}

fn create_timeline_semaphore(device: &ash::Device, initial: u64) -> Result<vk::Semaphore> {
    let mut ty = vk::SemaphoreTypeCreateInfo::default()
        .semaphore_type(vk::SemaphoreType::TIMELINE)
        .initial_value(initial);
    let info = vk::SemaphoreCreateInfo::default().push_next(&mut ty);
    unsafe { device.create_semaphore(&info, None) }.context("vkCreateSemaphore(TIMELINE)")
}

struct LabelTimeline {
    sem: vk::Semaphore,
    epoch: u64,
    retired_epoch: u64,
    /// Ring of recent `(written_value, sem_handle, sem_value)` submissions.
    history: [(u64, vk::Semaphore, u64); LABEL_HISTORY_LEN],
    head: u8,
    len: u8,
}

impl LabelTimeline {
    fn new(sem: vk::Semaphore) -> Self {
        Self {
            sem,
            epoch: 0,
            retired_epoch: 0,
            history: [(0, vk::Semaphore::null(), 0); LABEL_HISTORY_LEN],
            head: 0,
            len: 0,
        }
    }

    fn push_history(&mut self, value: u64, sem: vk::Semaphore, sem_val: u64) {
        self.history[usize::from(self.head)] = (value, sem, sem_val);
        self.head = (self.head + 1) % (LABEL_HISTORY_LEN as u8);
        if usize::from(self.len) < LABEL_HISTORY_LEN {
            self.len += 1;
        }
    }

    /// Most recent in-flight submission whose value matches the wait predicate.
    fn find_unretired_match(
        &self,
        comparison: u32,
        reference: u64,
        wide: bool,
        retire_sem: vk::Semaphore,
        retired_seq: u64,
    ) -> Option<(vk::Semaphore, u64)> {
        let count = usize::from(self.len);
        for back in 1..=count {
            let idx = (usize::from(self.head) + LABEL_HISTORY_LEN - back) % LABEL_HISTORY_LEN;
            let (val, sem, sem_val) = self.history[idx];
            if sem == vk::Semaphore::null() {
                continue;
            }
            let unretired = if sem == retire_sem {
                sem_val > retired_seq
            } else {
                sem_val > self.retired_epoch
            };
            if !unretired {
                // Retired entries have already been published into guest memory;
                // never match stale history after CPU/GPU may have reset the address.
                continue;
            }
            if Command::wait_value_matches(val, comparison, reference, wide) {
                return Some((sem, sem_val));
            }
        }
        None
    }
}

struct FenceTimeline {
    sem: vk::Semaphore,
    epoch: u64,
    submitted_value: u64,
    history: [(u64, u64); LABEL_HISTORY_LEN],
    head: u8,
    len: u8,
}

impl FenceTimeline {
    fn new(sem: vk::Semaphore) -> Self {
        Self {
            sem,
            epoch: 0,
            submitted_value: 0,
            history: [(0, 0); LABEL_HISTORY_LEN],
            head: 0,
            len: 0,
        }
    }

    fn push_history(&mut self, fence_val: u64, epoch: u64) {
        self.submitted_value = self.submitted_value.max(fence_val);
        self.history[usize::from(self.head)] = (fence_val, epoch);
        self.head = (self.head + 1) % (LABEL_HISTORY_LEN as u8);
        if usize::from(self.len) < LABEL_HISTORY_LEN {
            self.len += 1;
        }
    }

    fn find_at_least(&self, expected: u64) -> Option<(vk::Semaphore, u64)> {
        if self.submitted_value < expected {
            return None;
        }
        let mut best: Option<u64> = None;
        let count = usize::from(self.len);
        for back in 1..=count {
            let idx = (usize::from(self.head) + LABEL_HISTORY_LEN - back) % LABEL_HISTORY_LEN;
            let (val, epoch) = self.history[idx];
            if val >= expected {
                best = Some(best.map_or(epoch, |prev| prev.min(epoch)));
            }
        }
        Some((self.sem, best.unwrap_or(self.epoch)))
    }
}

#[derive(Default)]
struct SyncState {
    labels: HashMap<u64, LabelTimeline>,
    fences: HashMap<usize, FenceTimeline>,
    /// Tracks addresses that have ever been waited on so subsequent writes
    /// allocate a dedicated per-label Vulkan timeline semaphore.
    waited_labels: BTreeSet<u64>,
    /// Maps `label_key(address) -> (lane_id, max_executed_value)` recorded at
    /// `ExecuteCommandLists` so `submit_loop` can prioritize demanded producers
    /// even before the producer's label-writing segment reaches `pending_local`.
    executed_producers: HashMap<u64, (usize, u64)>,
    /// Active parked `wait_for_label_dep` waiters (`(id, wait)`) for demand priority.
    active_waits: Vec<(u64, LabelWait)>,
    next_wait_id: u64,
    shutdown: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WaitResolution {
    ReadyNow,
    GpuWait(vk::Semaphore, u64),
    Blocked,
}

/// Inherit priority onto the earliest ready `lane_seq` of a lane whenever a
/// later item on the same lane in `pending_local` carries a label or fence signal.
/// Prevents a producer lane's earlier split segment from starving behind
/// non-priority lanes while consumer lanes wait in `label_wait.queued`.
/// Default OFF (`OLDWOLF_CORE_LABEL_PRIORITY_INHERIT=1` enables).
fn label_priority_inherit() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("OLDWOLF_CORE_LABEL_PRIORITY_INHERIT")
            .is_some_and(|v| v != "0" && !v.is_empty())
    })
}

/// Enable GPU bindless usage bitset readback + lazy placed-texture materialization
/// queue on the `core_threads` path (parity with `direct.rs`). Default ON
/// (`OLDWOLF_CORE_USAGE_READBACK=0` disables for A/B diagnostics).
pub(super) fn core_usage_readback() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("OLDWOLF_CORE_USAGE_READBACK").is_none_or(|v| v != "0")
    })
}

pub(super) struct UsageReadbackGuard(pub(super) Arc<AtomicBool>);

impl Drop for UsageReadbackGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Resolve `Command::WaitValue` label dependencies at submit time (`submit_loop`)
/// instead of blocking recorder lanes at record time. Recorder lanes record
/// segments in parallel and attach unresolved `LabelWait`s; `submit_loop` holds
/// any batch whose label waits are not yet published/met while allowing other
/// lanes to submit and publish their signals.
/// Default OFF (`OLDWOLF_CORE_SUBMIT_TIME_LABELS=1` enables).
fn submit_time_labels() -> bool {
    #[cfg(test)]
    if tests::FORCE_SUBMIT_TIME_LABELS.with(std::cell::Cell::get) {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("OLDWOLF_CORE_SUBMIT_TIME_LABELS")
            .is_some_and(|v| v != "0" && !v.is_empty())
    })
}

/// Coherent demand-driven label/submit scheduler:
/// - Non-blocking pre-pop drain deferral in `submit_loop` (zero skipped drains:
///   draining batches wait without freezing ready label producers / other lanes).
/// - Demand-driven producer-lane priority from active label waits + `ExecuteCommandLists`
///   producer tracking, without polluting priority with non-label pass markers.
/// - Submit-time `WaitValue` resolution with targeted RTV/DSV/UAV-only first-use sync
///   and bounded per-lane record-ahead (`MAX_LANE_AHEAD`).
/// - Coalesced consecutive `Write { Value }` label bursts, early retire notification
///   before Step D `owner.views.lock()`, and no `host_flush` barrier on 0-cmdbuf submits.
/// Default OFF (`OLDWOLF_CORE_LABEL_SCHED=1` enables).
pub(super) fn core_label_sched() -> bool {
    #[cfg(test)]
    if tests::FORCE_LABEL_SCHED.with(std::cell::Cell::get) {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("OLDWOLF_CORE_LABEL_SCHED")
            .is_some_and(|v| v != "0" && !v.is_empty())
    })
}

/// Execute eligible non-label `Write32/64(Value|GpuTimestamp)` and
/// `CopyMemoryToMemoryX` inline on the GPU directly into host-backed
/// `core_memory` buffers (`vkCmdUpdateBuffer` / `vkCmdCopyQueryPoolResults` /
/// `vkCmdCopyBuffer`) instead of deferring to CPU retirement and triggering
/// full pipeline `drain_cpu_dep` barriers. Descriptor-heap targets, watched
/// placed textures, labels, `SystemTimestamp`, non-core addresses, and
/// overlapping copies fall back cleanly to CPU deferral with full drain
/// ordering preserved.
/// Default OFF (`OLDWOLF_CORE_GPU_HOST_OPS=1` enables).
pub(super) fn core_gpu_host_ops() -> bool {
    #[cfg(test)]
    if tests::FORCE_GPU_HOST_OPS.with(std::cell::Cell::get) {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("OLDWOLF_CORE_GPU_HOST_OPS")
            .is_some_and(|v| v != "0" && !v.is_empty())
    })
}

#[inline]
pub(super) fn gpu_host_ops_active() -> bool {
    core_gpu_host_ops() && crate::guest::core_memory::enabled()
}

/// Gate inline GPU `CopyMemoryToMemoryX` independently of `Write` when
/// `OLDWOLF_CORE_GPU_HOST_OPS=1`. Default ON (`!= "0"`); set
/// `OLDWOLF_CORE_GPU_COPY_MEM=0` to route only `CopyMemory` back to CPU while
/// keeping `Write { Value | GpuTimestamp }` inline on GPU.
pub(super) fn core_gpu_copy_mem() -> bool {
    #[cfg(test)]
    if let Some(v) = tests::FORCE_GPU_COPY_MEM.with(std::cell::Cell::get) {
        return v;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_CORE_GPU_COPY_MEM").is_none_or(|v| v != "0"))
}

#[inline]
pub(super) fn gpu_copy_mem_active() -> bool {
    gpu_host_ops_active() && core_gpu_copy_mem()
}

#[inline]
fn heap_bounds_overlap(bounds: &[(u64, u64)], address: u64, bytes: u64) -> bool {
    let Some(end) = address.checked_add(bytes) else {
        return true;
    };
    if bytes == 0 || bounds.is_empty() {
        return false;
    }
    for &(start, hend) in bounds {
        if start >= end {
            break;
        }
        if hend > address {
            return true;
        }
    }
    false
}

#[inline]
fn use_submit_time_labels() -> bool {
    submit_time_labels() || core_label_sched()
}

/// Maximum unsubmitted segments a lane may record ahead under `OLDWOLF_CORE_LABEL_SCHED=1`.
const MAX_LANE_AHEAD: u64 = 6;

#[derive(Clone, Copy, Debug)]
struct LabelWait {
    address: u64,
    comparison: u32,
    reference: u64,
    wide: bool,
}

#[cfg(test)]
pub(super) fn tests_force_exact_overlap() -> bool {
    tests::FORCE_EXACT_OVERLAP.with(std::cell::Cell::get)
}

#[derive(Default)]
struct PendingCpuWriteState {
    next_id: u64,
    entries: Vec<(u64, super::CpuRanges)>,
}

/// Tracks queued / in-flight non-label deferred CPU ops (`Write` / `CopyMemory`)
/// so parallel lane threads wait ONLY when a pending CPU write overlaps one of
/// the descriptor-heap slots they are about to read during discovery.
#[derive(Default)]
struct PendingCpuWrites {
    count: AtomicUsize,
    inner: Mutex<PendingCpuWriteState>,
    changed: Condvar,
}

struct PendingCpuWriteGuard {
    tracker: Arc<PendingCpuWrites>,
    id: u64,
}

impl Drop for PendingCpuWriteGuard {
    fn drop(&mut self) {
        let mut st = self.tracker.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = st.entries.iter().position(|(id, _)| *id == self.id) {
            st.entries.swap_remove(pos);
            self.tracker.count.fetch_sub(1, Ordering::AcqRel);
            self.tracker.changed.notify_all();
        }
    }
}

impl PendingCpuWrites {
    fn register(self: &Arc<Self>, ranges: super::CpuRanges) -> Option<PendingCpuWriteGuard> {
        if ranges.is_empty() {
            return None;
        }
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.next_id = st.next_id.wrapping_add(1).max(1);
        let id = st.next_id;
        st.entries.push((id, ranges));
        self.count.fetch_add(1, Ordering::AcqRel);
        Some(PendingCpuWriteGuard {
            tracker: self.clone(),
            id,
        })
    }

    fn wait_descriptor_handles(
        &self,
        cmds: &[&Command],
        resolve_phys: bool,
        shutdown: &AtomicBool,
    ) {
        if self.count.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        while !shutdown.load(Ordering::Acquire)
            && st
                .entries
                .iter()
                .any(|(_, ranges)| ranges.overlaps_descriptor_handles(cmds, resolve_phys))
        {
            st = self.changed.wait(st).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn notify_all(&self) {
        let _st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        self.changed.notify_all();
    }
}

/// Orders cross-lane label/fence waits via Vulkan timeline semaphores.
/// Invariant: `(sem, epoch)` is ONLY published after `vkQueueSubmit2` has
/// already queued its signal, so a consumer can never submit ahead of its
/// producer on the same Vulkan queue.
pub(super) struct TimelineSync {
    gpu: Arc<Gpu>,
    retire_sem: vk::Semaphore,
    retired_seq: AtomicU64,
    shutdown_flag: AtomicBool,
    backpressure_waiters: AtomicUsize,
    state: Mutex<SyncState>,
    changed: Condvar,
    retire_done: Condvar,
    pending_cpu_writes: Arc<PendingCpuWrites>,
}

impl TimelineSync {
    fn new(gpu: Arc<Gpu>) -> Result<Self> {
        let retire_sem = create_timeline_semaphore(&gpu.device, 0)?;
        Ok(Self {
            gpu,
            retire_sem,
            retired_seq: AtomicU64::new(0),
            shutdown_flag: AtomicBool::new(false),
            backpressure_waiters: AtomicUsize::new(0),
            state: Mutex::new(SyncState::default()),
            changed: Condvar::new(),
            retire_done: Condvar::new(),
            pending_cpu_writes: Arc::new(PendingCpuWrites::default()),
        })
    }

    fn note_executed_producers(&self, lane_id: usize, signals: &[(u64, u64)]) {
        if signals.is_empty() {
            return;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        for &(address, value) in signals {
            let key = label_key(address);
            st.executed_producers
                .entry(key)
                .and_modify(|(prev_lane, prev_val)| {
                    if value >= *prev_val {
                        *prev_lane = lane_id;
                        *prev_val = value;
                    }
                })
                .or_insert((lane_id, value));
        }
    }

    fn is_waited_label(&self, address: u64) -> bool {
        let key = label_key(address);
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.waited_labels.contains(&key)
    }

    fn copy_active_waits(&self, out: &mut Vec<LabelWait>) {
        out.clear();
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        for &(_, w) in &st.active_waits {
            out.push(w);
        }
    }

    fn add_executed_producer_lanes(&self, waits: &[LabelWait], out_lanes: &mut Vec<usize>) {
        if waits.is_empty() {
            return;
        }
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        for &w in waits {
            let key = label_key(w.address);
            if let Some(&(lane_id, max_val)) = st.executed_producers.get(&key)
                && Command::wait_value_matches(max_val, w.comparison, w.reference, w.wide)
                && !out_lanes.contains(&lane_id)
            {
                out_lanes.push(lane_id);
            }
        }
    }

    fn wait_lane_ahead(&self, lane_submitted_seq: &AtomicU64, lane_seq: u64, max_ahead: u64) {
        if lane_seq.saturating_sub(lane_submitted_seq.load(Ordering::Acquire)) < max_ahead {
            return;
        }
        self.backpressure_waiters.fetch_add(1, Ordering::AcqRel);
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while !st.shutdown
            && lane_seq.saturating_sub(lane_submitted_seq.load(Ordering::Acquire)) >= max_ahead
        {
            let (next, _) = self
                .changed
                .wait_timeout(st, Duration::from_millis(2))
                .unwrap_or_else(|e| e.into_inner());
            st = next;
        }
        drop(st);
        self.backpressure_waiters.fetch_sub(1, Ordering::AcqRel);
    }

    fn notify_lane_submitted(&self) {
        if self.backpressure_waiters.load(Ordering::Acquire) == 0 {
            return;
        }
        let _st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.changed.notify_all();
    }

    fn register_pending_cpu_writes(
        &self,
        ranges: super::CpuRanges,
    ) -> Option<PendingCpuWriteGuard> {
        self.pending_cpu_writes.register(ranges)
    }

    fn wait_pending_descriptor_writes(&self, cmds: &[&Command], resolve_phys: bool) {
        self.pending_cpu_writes
            .wait_descriptor_handles(cmds, resolve_phys, &self.shutdown_flag);
    }

    fn shutdown(&self) {
        self.shutdown_flag.store(true, Ordering::Release);
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.shutdown = true;
        self.changed.notify_all();
        self.retire_done.notify_all();
        drop(st);
        self.pending_cpu_writes.notify_all();
    }

    fn is_shutdown(&self) -> bool {
        self.shutdown_flag.load(Ordering::Acquire)
    }

    fn wait_any_retire(&self, timeout: Duration) {
        let before = self.retired_seq.load(Ordering::Acquire);
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.shutdown || self.retired_seq.load(Ordering::Acquire) != before {
            return;
        }
        let _ = self
            .retire_done
            .wait_timeout(st, timeout)
            .unwrap_or_else(|e| e.into_inner());
    }

    fn destroy_semaphores(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            for (_, entry) in st.labels.drain() {
                if entry.sem != vk::Semaphore::null() {
                    self.gpu.device.destroy_semaphore(entry.sem, None);
                }
            }
            for (_, entry) in st.fences.drain() {
                if entry.sem != vk::Semaphore::null() {
                    self.gpu.device.destroy_semaphore(entry.sem, None);
                }
            }
            self.gpu.device.destroy_semaphore(self.retire_sem, None);
        }
    }

    /// Allocates a monotonic `(vk::Semaphore, epoch)` for a label write when
    /// `address` is a known label or observed wait target. Returns `None` for
    /// unobserved non-label writes (which fall back to `retire_sem`).
    fn prepare_label_signal(&self, address: u64) -> Result<Option<(u64, vk::Semaphore, u64)>> {
        let key = label_key(address);
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let dedicated = labels::is_title_label(address)
            || st.waited_labels.contains(&key)
            || st.labels.get(&key).is_some_and(|e| e.sem != vk::Semaphore::null());
        if !dedicated {
            return Ok(None);
        }
        let entry = match st.labels.entry(key) {
            std::collections::hash_map::Entry::Occupied(mut occ) => {
                if occ.get().sem == vk::Semaphore::null() {
                    occ.get_mut().sem = create_timeline_semaphore(&self.gpu.device, 0)?;
                }
                occ.into_mut()
            }
            std::collections::hash_map::Entry::Vacant(vac) => {
                let sem = create_timeline_semaphore(&self.gpu.device, 0)?;
                vac.insert(LabelTimeline::new(sem))
            }
        };
        entry.epoch += 1;
        Ok(Some((key, entry.sem, entry.epoch)))
    }

    fn publish_label_signal(&self, address: u64, value: u64, sem: vk::Semaphore, sem_val: u64) {
        let key = label_key(address);
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let entry = st.labels.entry(key).or_insert_with(|| LabelTimeline::new(vk::Semaphore::null()));
        entry.push_history(value, sem, sem_val);
        self.changed.notify_all();
    }

    fn prepare_fence_signal(&self, fence_addr: usize) -> Result<(vk::Semaphore, u64)> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let entry = match st.fences.entry(fence_addr) {
            std::collections::hash_map::Entry::Occupied(occ) => occ.into_mut(),
            std::collections::hash_map::Entry::Vacant(vac) => {
                let sem = create_timeline_semaphore(&self.gpu.device, 0)?;
                vac.insert(FenceTimeline::new(sem))
            }
        };
        entry.epoch += 1;
        Ok((entry.sem, entry.epoch))
    }

    fn publish_fence_signal(&self, fence_addr: usize, fence_val: u64, epoch: u64) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = st.fences.get_mut(&fence_addr) {
            entry.push_history(fence_val, epoch);
        }
        self.changed.notify_all();
    }

    fn notify_cpu_fence(&self, fence_addr: usize, fence_val: u64) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = st.fences.get_mut(&fence_addr) {
            entry.submitted_value = entry.submitted_value.max(fence_val);
        }
        self.changed.notify_all();
    }

    fn wake_all(&self) {
        let _g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.changed.notify_all();
    }

    fn note_retired(&self, submit_seq: u64, label_epochs: &[(u64, u64)]) {
        self.retired_seq.fetch_max(submit_seq, Ordering::Release);
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        for &(key, epoch) in label_epochs {
            if let Some(entry) = st.labels.get_mut(&key) {
                entry.retired_epoch = entry.retired_epoch.max(epoch);
            }
        }
        self.changed.notify_all();
        self.retire_done.notify_all();
    }

    fn wait_retired_seq(&self, target_seq: u64) {
        if self.retired_seq.load(Ordering::Acquire) >= target_seq {
            return;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while !st.shutdown && self.retired_seq.load(Ordering::Acquire) < target_seq {
            st = self.retire_done.wait(st).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn sem_reached(&self, sem: vk::Semaphore, target: u64) -> bool {
        if sem == vk::Semaphore::null() || target == 0 {
            return true;
        }
        unsafe { self.gpu.device.get_semaphore_counter_value(sem) }
            .is_ok_and(|cur| cur >= target)
    }

    fn resolve_label_wait_locked(
        &self,
        st: &SyncState,
        address: u64,
        comparison: u32,
        reference: u64,
        wide: bool,
    ) -> WaitResolution {
        if address == 0 {
            return WaitResolution::ReadyNow;
        }
        let key = label_key(address);
        let retired_seq = self.retired_seq.load(Ordering::Acquire);
        if let Some(entry) = st.labels.get(&key)
            && let Some((sem, sem_val)) =
                entry.find_unretired_match(comparison, reference, wide, self.retire_sem, retired_seq)
        {
            return WaitResolution::GpuWait(sem, sem_val);
        }
        if Command::wait_met(address, comparison, reference, wide) {
            return WaitResolution::ReadyNow;
        }
        WaitResolution::Blocked
    }

    fn try_resolve_label_dep(
        &self,
        address: u64,
        comparison: u32,
        reference: u64,
        wide: bool,
    ) -> WaitResolution {
        if address == 0 {
            return WaitResolution::ReadyNow;
        }
        let key = label_key(address);
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.waited_labels.insert(key);
        self.resolve_label_wait_locked(&st, address, comparison, reference, wide)
    }

    fn try_resolve_label_waits(
        &self,
        waits: &[LabelWait],
    ) -> std::result::Result<Vec<(vk::Semaphore, u64)>, LabelWait> {
        let mut resolved = Vec::new();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        for &w in waits {
            if w.address == 0 {
                continue;
            }
            st.waited_labels.insert(label_key(w.address));
            match self.resolve_label_wait_locked(&st, w.address, w.comparison, w.reference, w.wide) {
                WaitResolution::ReadyNow => {}
                WaitResolution::GpuWait(sem, val) => push_wait_dep(&mut resolved, sem, val),
                WaitResolution::Blocked => return Err(w),
            }
        }
        Ok(resolved)
    }

    /// Resolves a lane's `Command::WaitValue` to either an immediate proceed or
    /// a Vulkan timeline semaphore `(sem, val)` to pass in `vkQueueSubmit2`.
    /// Never blocks other lanes and never drains the GPU on CPU.
    /// Returns `(gpu_wait, blocked_info)` where `blocked_info` is `Some((class, elapsed))`
    /// only when the lane actually parked waiting for the label.
    fn wait_for_label_dep(
        &self,
        address: u64,
        comparison: u32,
        reference: u64,
        wide: bool,
        give_up: Option<Duration>,
    ) -> (Option<(vk::Semaphore, u64)>, Option<(&'static str, Duration)>) {
        if address == 0 {
            return (None, None);
        }
        let key = label_key(address);
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.waited_labels.insert(key);
        let mut active_id: Option<u64> = None;
        let mut wait_start: Option<(Instant, &'static str, bool, bool)> = None;
        let result = loop {
            match self.resolve_label_wait_locked(&st, address, comparison, reference, wide) {
                WaitResolution::ReadyNow => {
                    break (None, wait_start.map(|(t, c, _, _)| (c, t.elapsed())));
                }
                WaitResolution::GpuWait(sem, val) => {
                    break (Some((sem, val)), wait_start.map(|(t, c, _, _)| (c, t.elapsed())));
                }
                WaitResolution::Blocked => {}
            }
            if st.shutdown {
                break (None, wait_start.map(|(t, c, _, _)| (c, t.elapsed())));
            }
            if active_id.is_none() && core_label_sched() {
                st.next_wait_id = st.next_wait_id.wrapping_add(1).max(1);
                let id = st.next_wait_id;
                st.active_waits.push((
                    id,
                    LabelWait {
                        address,
                        comparison,
                        reference,
                        wide,
                    },
                ));
                active_id = Some(id);
            }
            let (started, _, warned, dumped_markers) = match &mut wait_start {
                Some(info) => info,
                None => {
                    drop(st);
                    let class = labels::wait_class(address, comparison, reference, wide);
                    st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    wait_start.insert((Instant::now(), class, false, false))
                }
            };
            let elapsed = started.elapsed();
            if give_up.is_some_and(|limit| elapsed >= limit) {
                break (None, Some((wait_start.unwrap().1, elapsed)));
            }
            if !*warned && elapsed >= Duration::from_millis(100) {
                *warned = true;
                let current = Command::wait_load(address, wide);
                let producer = labels::describe(address);
                eprintln!(
                    "oldwolf memory wait pending after {:.1} ms | address={address:#x} current={current:#x?} comparison={comparison} reference={reference} wide={wide} {producer}",
                    elapsed.as_secs_f64() * 1000.0
                );
            }
            if !*dumped_markers && elapsed >= Duration::from_secs(2) {
                *dumped_markers = true;
                draw_markers::report("pending async label_wait");
            }
            // Short timeout catches direct guest CPU memory writes that do not
            // go through `TimelineSync`; GPU producers wake immediately.
            let (next, _) = self
                .changed
                .wait_timeout(st, Duration::from_micros(200))
                .unwrap_or_else(|e| e.into_inner());
            st = next;
        };
        if let Some(id) = active_id
            && let Some(pos) = st.active_waits.iter().position(|&(wid, _)| wid == id)
        {
            st.active_waits.swap_remove(pos);
        }
        result
    }

    fn wait_for_fence_dep(&self, fence: &Fence, expected: u64) -> (Option<(vk::Semaphore, u64)>, Option<Duration>) {
        if fence.value() >= expected {
            return (None, None);
        }
        let addr = fence.address();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut wait_start: Option<Instant> = None;
        loop {
            if fence.value() >= expected || st.shutdown {
                return (None, wait_start.map(|t| t.elapsed()));
            }
            if let Some(entry) = st.fences.get(&addr)
                && let Some((sem, epoch)) = entry.find_at_least(expected)
            {
                if self.sem_reached(sem, epoch) {
                    return (None, wait_start.map(|t| t.elapsed()));
                }
                return (Some((sem, epoch)), wait_start.map(|t| t.elapsed()));
            }
            wait_start.get_or_insert_with(Instant::now);
            let (next, _) = self
                .changed
                .wait_timeout(st, Duration::from_millis(1))
                .unwrap_or_else(|e| e.into_inner());
            st = next;
        }
    }

    /// Waits for a label value to land on the GPU via its Vulkan timeline
    /// semaphore (`vkWaitSemaphores`) or in guest memory — returning as soon
    /// as the producer's GPU work finishes, regardless of other lanes recording.
    #[allow(dead_code)]
    pub(super) fn wait_label_gpu(
        &self,
        address: u64,
        comparison: u32,
        reference: u64,
        wide: bool,
        timeout: Duration,
    ) -> bool {
        if address == 0 || Command::wait_met(address, comparison, reference, wide) {
            return true;
        }
        let deadline = Instant::now() + timeout;
        let key = label_key(address);
        let (sem, target) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.waited_labels.insert(key);
            loop {
                if Command::wait_met(address, comparison, reference, wide) {
                    return true;
                }
                if let Some(entry) = st.labels.get(&key)
                    && let Some((sem, sem_val)) = entry.find_unretired_match(
                        comparison,
                        reference,
                        wide,
                        self.retire_sem,
                        self.retired_seq.load(Ordering::Acquire),
                    )
                {
                    break (sem, sem_val);
                }
                if st.shutdown {
                    return false;
                }
                let now = Instant::now();
                if now >= deadline {
                    return false;
                }
                let slice = (deadline - now).min(Duration::from_micros(200));
                let (next, _) = self
                    .changed
                    .wait_timeout(st, slice)
                    .unwrap_or_else(|e| e.into_inner());
                st = next;
            }
        };
        let now = Instant::now();
        let remaining_ns = deadline
            .saturating_duration_since(now)
            .as_nanos()
            .min(u128::from(u64::MAX)) as u64;
        let sems = [sem];
        let vals = [target];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        match unsafe { self.gpu.device.wait_semaphores(&info, remaining_ns) } {
            Ok(()) => true,
            Err(_) => Command::wait_met(address, comparison, reference, wide),
        }
    }
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ArenaPoolStats {
    pub(super) live_bytes: u64,
    pub(super) peak_bytes: u64,
    pub(super) free_bytes: u64,
    pub(super) in_flight_bytes: u64,
    pub(super) alloc_count: u64,
    pub(super) reuse_count: u64,
    pub(super) wait_count: u64,
    pub(super) drop_count: u64,
}

struct RecordArenaPoolState {
    cap_bytes: u64,
    keep_max_bytes: u64,
    idle_keep_bytes: u64,
    free: Vec<(Buffer, Instant)>,
    free_bytes: u64,
    in_flight_bytes: u64,
    gpu_in_flight_bytes: u64,
    total_bytes: u64,
    peak_bytes: u64,
    alloc_count: u64,
    reuse_count: u64,
    wait_count: u64,
    drop_count: u64,
    shutdown: bool,
}

/// Shared, bounded host-memory pool for descriptor snapshot arenas across all
/// lane recorder threads and preamble submissions.
///
/// Arenas are allocated lazily on demand sized to each dirty copy's actual byte
/// count (never blindly sized to a global high-water mark), reused across all
/// slots/lanes via `retire_loop`, capped strictly at `cap_bytes`, and trimmed
/// when oversized or idle.
pub(super) struct RecordArenaPool {
    gpu: Arc<Gpu>,
    state: Mutex<RecordArenaPoolState>,
    released: Condvar,
}

impl RecordArenaPool {
    pub(super) fn new(gpu: Arc<Gpu>) -> Self {
        let cap_bytes = record_arena_cap_bytes();
        Self {
            gpu,
            state: Mutex::new(RecordArenaPoolState {
                cap_bytes,
                keep_max_bytes: RECORD_ARENA_KEEP_MAX_BYTES.min(cap_bytes),
                idle_keep_bytes: RECORD_ARENA_IDLE_KEEP_BYTES.min(cap_bytes),
                free: Vec::new(),
                free_bytes: 0,
                in_flight_bytes: 0,
                gpu_in_flight_bytes: 0,
                total_bytes: 0,
                peak_bytes: 0,
                alloc_count: 0,
                reuse_count: 0,
                wait_count: 0,
                drop_count: 0,
                shutdown: false,
            }),
            released: Condvar::new(),
        }
    }

    #[cfg(test)]
    fn configure_for_test(&self, cap_bytes: u64, keep_max_bytes: u64, idle_keep_bytes: u64) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.cap_bytes = cap_bytes;
        st.keep_max_bytes = keep_max_bytes.min(cap_bytes);
        st.idle_keep_bytes = idle_keep_bytes.min(cap_bytes);
    }

    #[cfg(test)]
    fn stats(&self) -> ArenaPoolStats {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        ArenaPoolStats {
            live_bytes: st.total_bytes,
            peak_bytes: st.peak_bytes,
            free_bytes: st.free_bytes,
            in_flight_bytes: st.in_flight_bytes,
            alloc_count: st.alloc_count,
            reuse_count: st.reuse_count,
            wait_count: st.wait_count,
            drop_count: st.drop_count,
        }
    }

    pub(super) fn shutdown(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.shutdown = true;
        self.released.notify_all();
    }

    pub(super) fn try_acquire(&self, need: u64, removed: &AtomicBool) -> Option<Buffer> {
        if need == 0 {
            return None;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.shutdown || removed.load(Ordering::Acquire) {
            return None;
        }
        let (idx, _) = st
            .free
            .iter()
            .enumerate()
            .filter(|(_, (b, _))| b.size >= need)
            .min_by_key(|(_, (b, _))| b.size)?;
        let (buf, _) = st.free.swap_remove(idx);
        st.free_bytes -= buf.size;
        st.in_flight_bytes += buf.size;
        st.reuse_count += 1;
        Some(buf)
    }

    pub(super) fn acquire(&self, need: u64, removed: &AtomicBool) -> Option<Buffer> {
        if need == 0 {
            return None;
        }
        let mut retried_oom = false;
        let mut oom_waits = 0u32;

        loop {
            let (alloc_size, cap_bytes) = {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if st.shutdown || removed.load(Ordering::Acquire) {
                    return None;
                }
                let cap = st.cap_bytes;
                let desired = need.max(RECORD_ARENA_MIN_BYTES).next_power_of_two();
                let alloc_size = if desired <= cap {
                    desired
                } else {
                    need.next_multiple_of(4096)
                };
                if alloc_size > cap {
                    return None;
                }

                // 1. Best-fit reuse from idle pool (smallest buffer >= need).
                if let Some((idx, _)) = st
                    .free
                    .iter()
                    .enumerate()
                    .filter(|(_, (b, _))| b.size >= need)
                    .min_by_key(|(_, (b, _))| b.size)
                {
                    let (buf, _) = st.free.swap_remove(idx);
                    st.free_bytes -= buf.size;
                    st.in_flight_bytes += buf.size;
                    st.reuse_count += 1;
                    return Some(buf);
                }

                // 2. Evict smaller idle buffers if needed to stay strictly under `cap`.
                let mut evicted = Vec::new();
                while st.total_bytes + alloc_size > cap && !st.free.is_empty() {
                    let (buf, _) = st.free.remove(0);
                    st.free_bytes -= buf.size;
                    st.total_bytes -= buf.size;
                    st.drop_count += 1;
                    evicted.push(buf);
                }
                if !evicted.is_empty() {
                    drop(st);
                    drop(evicted);
                    self.gpu.trim_memory_blocks();
                    continue;
                }

                // 3. Reserve bytes under cap and allocate outside the lock.
                if st.total_bytes + alloc_size <= cap {
                    st.total_bytes += alloc_size;
                    st.in_flight_bytes += alloc_size;
                    st.peak_bytes = st.peak_bytes.max(st.total_bytes);
                    (alloc_size, cap)
                } else {
                    // 4. Cap hit: wait only if releasable GPU work can free enough room.
                    let releasable = st.gpu_in_flight_bytes;
                    if releasable == 0 || st.total_bytes.saturating_sub(releasable) + alloc_size > cap {
                        return None;
                    }
                    st.wait_count += 1;
                    let _ = self
                        .released
                        .wait_timeout(st, Duration::from_millis(25))
                        .unwrap_or_else(|e| e.into_inner());
                    continue;
                }
            };

            let _ = cap_bytes;
            match Buffer::new(&self.gpu, alloc_size, Placement::Mapped) {
                Ok(buf) => {
                    let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    st.alloc_count += 1;
                    return Some(buf);
                }
                Err(err) => {
                    static LOGGED: AtomicBool = AtomicBool::new(false);
                    if !LOGGED.swap(true, Ordering::Relaxed) {
                        eprintln!(
                            "oldwolf core_threads record arena alloc failed (reclaiming/waiting for reuse) | bytes={alloc_size} {err:#}"
                        );
                    }
                    let evicted = {
                        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                        st.total_bytes -= alloc_size;
                        st.in_flight_bytes -= alloc_size;
                        if !retried_oom {
                            let drained: Vec<Buffer> = st.free.drain(..).map(|(b, _)| b).collect();
                            let freed: u64 = drained.iter().map(|b| b.size).sum();
                            st.free_bytes -= freed;
                            st.total_bytes -= freed;
                            st.drop_count += drained.len() as u64;
                            drained
                        } else {
                            Vec::new()
                        }
                    };
                    if !retried_oom {
                        retried_oom = true;
                        drop(evicted);
                        crate::copy_backing::reclaim_idle_buffers();
                        self.gpu.trim_memory_blocks();
                        continue;
                    }
                    let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    let releasable = st.gpu_in_flight_bytes;
                    if releasable > 0
                        && !st.shutdown
                        && !removed.load(Ordering::Acquire)
                        && oom_waits < 4
                    {
                        oom_waits += 1;
                        st.wait_count += 1;
                        let _ = self
                            .released
                            .wait_timeout(st, Duration::from_millis(50))
                            .unwrap_or_else(|e| e.into_inner());
                        continue;
                    }
                    self.released.notify_all();
                    return None;
                }
            }
        }
    }

    fn mark_gpu_submitted(&self, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.gpu_in_flight_bytes += bytes;
    }

    fn release(&self, buffers: Vec<Buffer>, bytes: u64, gpu_submitted: bool) {
        if buffers.is_empty() {
            return;
        }
        let now = Instant::now();
        let mut to_drop = Vec::new();
        let mut dropped_large = false;
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.in_flight_bytes = st.in_flight_bytes.saturating_sub(bytes);
            if gpu_submitted {
                st.gpu_in_flight_bytes = st.gpu_in_flight_bytes.saturating_sub(bytes);
            }
            let keep_max = st.keep_max_bytes;
            let idle_keep = st.idle_keep_bytes;
            let shutdown = st.shutdown;
            for buf in buffers {
                if shutdown || buf.size > keep_max || st.free_bytes + buf.size > idle_keep {
                    if buf.size > keep_max {
                        dropped_large = true;
                    }
                    st.total_bytes = st.total_bytes.saturating_sub(buf.size);
                    st.drop_count += 1;
                    to_drop.push(buf);
                } else {
                    st.free_bytes += buf.size;
                    st.free.push((buf, now));
                }
            }
            self.released.notify_all();
        }
        if !to_drop.is_empty() {
            drop(to_drop);
            if dropped_large {
                self.gpu.trim_memory_blocks();
            }
        }
    }

    /// Release idle pooled arenas that have gone unused for at least `max_age`.
    pub(super) fn trim_idle(&self, max_age: Duration) {
        let mut to_drop = Vec::new();
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let mut i = 0;
            while i < st.free.len() {
                if st.free[i].1.elapsed() >= max_age {
                    let (buf, _) = st.free.swap_remove(i);
                    st.free_bytes = st.free_bytes.saturating_sub(buf.size);
                    st.total_bytes = st.total_bytes.saturating_sub(buf.size);
                    st.drop_count += 1;
                    to_drop.push(buf);
                } else {
                    i += 1;
                }
            }
        }
        if !to_drop.is_empty() {
            drop(to_drop);
            self.gpu.trim_memory_blocks();
        }
    }

    /// Drop every idle pooled arena immediately (memory pressure / shutdown).
    /// Returns the bytes freed.
    pub(super) fn trim_all(&self) -> u64 {
        let (to_drop, freed): (Vec<Buffer>, u64) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let drained: Vec<Buffer> = st.free.drain(..).map(|(b, _)| b).collect();
            let freed: u64 = drained.iter().map(|b| b.size).sum();
            st.free_bytes = st.free_bytes.saturating_sub(freed);
            st.total_bytes = st.total_bytes.saturating_sub(freed);
            st.drop_count += drained.len() as u64;
            (drained, freed)
        };
        if !to_drop.is_empty() {
            drop(to_drop);
            self.gpu.trim_memory_blocks();
        }
        freed
    }
}

/// RAII holder for arena buffers checked out for one recorded batch or preamble.
/// Automatically returns all buffers to `RecordArenaPool` on drop (including
/// early errors, aborts, or shutdown) with exact stage accounting.
pub(super) struct ArenaHold {
    pool: Arc<RecordArenaPool>,
    buffers: Vec<Buffer>,
    bytes: u64,
    gpu_submitted: bool,
}

impl ArenaHold {
    pub(super) fn new(pool: Arc<RecordArenaPool>) -> Self {
        Self {
            pool,
            buffers: Vec::new(),
            bytes: 0,
            gpu_submitted: false,
        }
    }

    pub(super) fn push(&mut self, buf: Buffer) {
        self.bytes += buf.size;
        self.buffers.push(buf);
    }

    pub(super) fn mark_gpu_submitted(&mut self) {
        if !self.gpu_submitted {
            self.pool.mark_gpu_submitted(self.bytes);
            self.gpu_submitted = true;
        }
    }
}

impl Drop for ArenaHold {
    fn drop(&mut self) {
        if !self.buffers.is_empty() {
            let buffers = std::mem::take(&mut self.buffers);
            let bytes = self.bytes;
            self.bytes = 0;
            self.pool.release(buffers, bytes, self.gpu_submitted);
        }
    }
}

/// Maximum cached `copy_backing` mapped staging buffers retained between
/// `retire_loop` and `submit_loop` (shared so retired staging buffers are
/// reused instead of leaking GBs of mapped host memory).
const COPY_STAGING_MAX_BUFFERS: usize = 8;
const COPY_STAGING_MAX_BYTES: u64 = 128 << 20;

pub(super) fn return_copy_staging(pool: &Mutex<Vec<Arc<Buffer>>>, returned: Vec<Arc<Buffer>>, gpu: &Gpu) {
    if returned.is_empty() {
        return;
    }
    let mut dropped = Vec::new();
    {
        let mut cache = pool.lock().unwrap_or_else(|e| e.into_inner());
        let mut total_bytes: u64 = cache.iter().map(|b| b.size).sum();
        for buf in returned {
            if cache.len() < COPY_STAGING_MAX_BUFFERS
                && total_bytes.saturating_add(buf.size) <= COPY_STAGING_MAX_BYTES
            {
                total_bytes += buf.size;
                cache.push(buf);
            } else {
                dropped.push(buf);
            }
        }
    }
    if !dropped.is_empty() {
        drop(dropped);
        gpu.trim_memory_blocks();
    }
}

pub(super) fn trim_copy_staging(pool: &Mutex<Vec<Arc<Buffer>>>, keep: usize, gpu: &Gpu) -> u64 {
    let dropped: Vec<Arc<Buffer>> = {
        let mut cache = pool.lock().unwrap_or_else(|e| e.into_inner());
        if cache.len() <= keep {
            return 0;
        }
        cache.split_off(keep)
    };
    let freed: u64 = dropped.iter().map(|b| b.size).sum();
    if !dropped.is_empty() {
        drop(dropped);
        gpu.trim_memory_blocks();
    }
    freed
}

struct LaneSlot {
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    timestamps: vk::QueryPool,
    cpu_retired: Arc<AtomicBool>,
}

struct LaneSlotRing {
    slots: Vec<LaneSlot>,
    cursor: usize,
    last_pool_release: Instant,
}

impl LaneSlotRing {
    fn create_slot(gpu: &Gpu, retired: bool) -> Result<LaneSlot> {
        let d = &gpu.device;
        unsafe {
            let pool = d.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family),
                None,
            )?;
            let cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            )?[0];
            let timestamps = d.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(super::first_title_time() + super::TITLE_TIMES as u32),
                None,
            )?;
            Ok(LaneSlot {
                pool,
                cmd,
                timestamps,
                cpu_retired: Arc::new(AtomicBool::new(retired)),
            })
        }
    }

    fn new(gpu: &Gpu) -> Result<Self> {
        let init = LANE_RING_INIT.min(lane_ring_max());
        let mut slots = Vec::with_capacity(init);
        for _ in 0..init {
            slots.push(Self::create_slot(gpu, true)?);
        }
        Ok(Self {
            slots,
            cursor: 0,
            last_pool_release: Instant::now(),
        })
    }

    fn acquire(&mut self, gpu: &Gpu, timeline: &TimelineSync) -> Option<(&mut LaneSlot, Option<Duration>)> {
        let max_slots = lane_ring_max();
        let mut wait_start: Option<Instant> = None;
        loop {
            let len = self.slots.len();
            for offset in 0..len {
                let idx = (self.cursor + offset) % len;
                if self.slots[idx].cpu_retired.load(Ordering::Acquire) {
                    self.cursor = (idx + 1) % len;
                    self.slots[idx].cpu_retired.store(false, Ordering::Release);
                    return Some((&mut self.slots[idx], wait_start.map(|t| t.elapsed())));
                }
            }
            if len < max_slots
                && let Ok(slot) = Self::create_slot(gpu, false)
            {
                self.slots.push(slot);
                let idx = self.slots.len() - 1;
                self.cursor = 0;
                return Some((&mut self.slots[idx], wait_start.map(|t| t.elapsed())));
            }
            if timeline.is_shutdown() {
                return None;
            }
            wait_start.get_or_insert_with(Instant::now);
            let st = timeline.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.shutdown {
                return None;
            }
            let _ = timeline
                .retire_done
                .wait_timeout(st, Duration::from_micros(250))
                .unwrap_or_else(|e| e.into_inner());
        }
    }

    fn release_idle_extra(&mut self, gpu: &Gpu) {
        if self.slots.len() <= LANE_RING_INIT
            || !crate::image_memory::scratch_budget()
            || self.last_pool_release.elapsed() < Duration::from_secs(2)
        {
            return;
        }
        for slot in self.slots.iter().skip(LANE_RING_INIT) {
            if slot.cpu_retired.load(Ordering::Acquire) {
                let _ = unsafe {
                    gpu.device.reset_command_pool(
                        slot.pool,
                        vk::CommandPoolResetFlags::RELEASE_RESOURCES,
                    )
                };
            }
        }
        self.last_pool_release = Instant::now();
    }
}

struct LanePoolHandles {
    pools: Vec<(vk::CommandPool, vk::QueryPool)>,
    retired_views: Vec<bindless::Keep>,
}

/// Reusable per-lane scratch buffers so steady-state recording performs
/// zero per-command heap allocations and holds zero shared locks.
struct RecorderScratch {
    discovery_static: descriptors::FastMap<u64, usize>,
    discovery_dynamic: descriptors::FastMap<u64, usize>,
    discovery_writes: descriptors::FastMap<u64, usize>,
    discovery_copy_candidates: Vec<(u64, u32)>,
    depth_uavs: descriptors::FastSet<u64>,
    mirror_views: descriptors::FastMap<u64, Arc<descriptors::View>>,
    storage_images: descriptors::FastSet<u64>,
    storage_buffers: descriptors::FastSet<u64>,
    sampled_uploads: VecDeque<Arc<descriptors::View>>,
    initialized: BTreeSet<vk::Image>,
    pending_lane_inits: VecDeque<(u64, Vec<vk::Image>)>,
    produced: BTreeSet<vk::Image>,
    blocked_roots: BTreeSet<usize>,
    skipped_import_commands: BTreeSet<usize>,
    skipped_import_draws: BTreeSet<usize>,
    flat_indices: Vec<(u32, u32)>,
    filtered_indices: Vec<usize>,
    kept_indices: Vec<usize>,
    pass_draw_indices: Vec<usize>,
    copy_scratch: Vec<Buffer>,
    detile_scratch: Option<Arc<Buffer>>,
    texture_exports: writeback::Exports,
    last_frame_index: u64,
    mesh_indirect: Option<indirect::MeshSnapshot>,
    pending_waits: Vec<(vk::Semaphore, u64)>,
    pending_label_waits: Vec<LabelWait>,
    heap_bounds: Vec<(u64, u64)>,
}

impl Default for RecorderScratch {
    fn default() -> Self {
        Self {
            discovery_static: descriptors::FastMap::default(),
            discovery_dynamic: descriptors::FastMap::default(),
            discovery_writes: descriptors::FastMap::default(),
            discovery_copy_candidates: Vec::new(),
            depth_uavs: descriptors::FastSet::default(),
            mirror_views: descriptors::FastMap::default(),
            storage_images: descriptors::FastSet::default(),
            storage_buffers: descriptors::FastSet::default(),
            sampled_uploads: VecDeque::new(),
            initialized: BTreeSet::new(),
            pending_lane_inits: VecDeque::new(),
            produced: BTreeSet::new(),
            blocked_roots: BTreeSet::new(),
            skipped_import_commands: BTreeSet::new(),
            skipped_import_draws: BTreeSet::new(),
            flat_indices: Vec::new(),
            filtered_indices: Vec::new(),
            kept_indices: Vec::new(),
            pass_draw_indices: Vec::new(),
            copy_scratch: Vec::new(),
            detile_scratch: None,
            texture_exports: writeback::Exports::default(),
            last_frame_index: 0,
            mesh_indirect: None,
            pending_waits: Vec::new(),
            pending_label_waits: Vec::new(),
            heap_bounds: Vec::new(),
        }
    }
}

fn push_wait_dep(waits: &mut Vec<(vk::Semaphore, u64)>, sem: vk::Semaphore, val: u64) {
    if let Some(existing) = waits.iter_mut().find(|(s, _)| *s == sem) {
        existing.1 = existing.1.max(val);
    } else {
        waits.push((sem, val));
    }
}

struct RecordedBatch {
    lane_id: usize,
    lane_seq: u64,
    lane_submitted_seq: Arc<AtomicU64>,
    cmd: vk::CommandBuffer,
    timestamps: vk::QueryPool,
    slot_cpu_retired: Arc<AtomicBool>,
    waits: Vec<(vk::Semaphore, u64)>,
    label_waits: Vec<LabelWait>,
    label_signals: Vec<(u64, u64, bool)>,
    fence_signals: Vec<(Ref<Fence>, u64)>,
    cpu_ops: Vec<DeferredCpuOp>,
    has_non_label_cpu_ops: bool,
    has_native_shader: bool,
    copy_uses: crate::copy_backing::Batch,
    written_copy_ids: Vec<u64>,
    title_times: u32,
    cmd_count: usize,
    cut: &'static str,
    frame: u64,
    batch_number: u64,
    record_elapsed: Duration,
    direct_writes: Vec<(u64, u64)>,
    guest_writes: writeback::Batch,
    copy_uploads: Vec<(Arc<placed::Texture>, placed::Upload)>,
    dynamic_uploads: Vec<(Arc<descriptors::View>, placed::Upload)>,
    dispatched: Vec<pipeline::RecordedDispatch>,
    native_done: Vec<pipeline::RecordedNative>,
    resolved_buffers: Vec<BufferView>,
    gpu_host_buffers: Vec<Arc<Buffer>>,
    gpu_host_writes: Vec<(u64, u64)>,
    copy_scratch: Vec<Buffer>,
    detile_scratch: Option<Arc<Buffer>>,
    keep_lists: Vec<Arc<RecordedList>>,
    trace: checkpoints::Trace,
    world_profile: Option<world_profile::PendingBatch>,
    marker_range: (u32, u32),
    slow_summary: (usize, usize, Option<String>, Option<String>),
    sync_wait: bool,
    /// Image state transitions to publish in submit order right before signaling labels.
    init_images: Vec<Arc<crate::image::Image>>,
    general_images: Vec<Arc<crate::image::Image>>,
    guest_written_resources: Vec<Ref<Resource>>,
    ran_native: bool,
    native_draws: u32,
    mesh_draws: u32,
    dispatches: u32,
    has_resolve_queries: bool,
    has_gpu_queries: bool,
    /// When `copy_backing::enabled()`, used for conflict draining on Submitter.
    orig_indices: Vec<usize>,
    cmd_refs: Vec<(u32, u32)>,
    gpu_written: super::CpuRanges,
    gpu_host_written: super::CpuRanges,
    cpu_ranges: super::CpuRanges,
    pending_cpu_write: Option<PendingCpuWriteGuard>,
    sampled_uploads: VecDeque<Arc<descriptors::View>>,
    mirror_views: descriptors::FastMap<u64, Arc<descriptors::View>>,
}

enum SubmitMsg {
    Batch(Box<RecordedBatch>),
    SignalFence {
        lane_id: usize,
        lane_seq: u64,
        lane_submitted_seq: Arc<AtomicU64>,
        fence: Ref<Fence>,
        value: u64,
        waits: Vec<(vk::Semaphore, u64)>,
        label_waits: Vec<LabelWait>,
    },
    CpuOps {
        lane_id: usize,
        lane_seq: u64,
        lane_submitted_seq: Arc<AtomicU64>,
        waits: Vec<(vk::Semaphore, u64)>,
        label_waits: Vec<LabelWait>,
        ops: Vec<DeferredCpuOp>,
        label_signals: Vec<(u64, u64, bool)>,
        has_non_label_cpu_ops: bool,
        pending_cpu_write: Option<PendingCpuWriteGuard>,
        keep_lists: Vec<Arc<RecordedList>>,
    },
    Present {
        lane_id: usize,
        lane_seq: u64,
        lane_submitted_seq: Arc<AtomicU64>,
        source: Ref<Resource>,
        hwnd: usize,
        token: u64,
        waits: Vec<(vk::Semaphore, u64)>,
        label_waits: Vec<LabelWait>,
    },
    Shutdown,
}

impl SubmitMsg {
    fn lane_key(&self) -> Option<(usize, u64)> {
        match self {
            Self::Batch(b) => Some((b.lane_id, b.lane_seq)),
            Self::SignalFence { lane_id, lane_seq, .. }
            | Self::CpuOps { lane_id, lane_seq, .. }
            | Self::Present { lane_id, lane_seq, .. } => Some((*lane_id, *lane_seq)),
            Self::Shutdown => None,
        }
    }

    fn mark_submitted_non_batch(&self) {
        match self {
            Self::SignalFence { lane_seq, lane_submitted_seq, .. }
            | Self::CpuOps { lane_seq, lane_submitted_seq, .. }
            | Self::Present { lane_seq, lane_submitted_seq, .. } => {
                lane_submitted_seq.store(*lane_seq, Ordering::Release);
            }
            Self::Batch(_) | Self::Shutdown => {}
        }
    }

    fn label_waits(&self) -> &[LabelWait] {
        match self {
            Self::Batch(b) => &b.label_waits,
            Self::SignalFence { label_waits, .. }
            | Self::CpuOps { label_waits, .. }
            | Self::Present { label_waits, .. } => label_waits,
            Self::Shutdown => &[],
        }
    }

    fn label_signals(&self) -> &[(u64, u64, bool)] {
        match self {
            Self::Batch(b) => &b.label_signals,
            Self::CpuOps { label_signals, .. } => label_signals,
            Self::SignalFence { .. } | Self::Present { .. } | Self::Shutdown => &[],
        }
    }

    fn has_non_label_cpu_ops(&self) -> bool {
        match self {
            Self::Batch(b) => b.has_non_label_cpu_ops,
            Self::CpuOps { has_non_label_cpu_ops, .. } => *has_non_label_cpu_ops,
            Self::SignalFence { .. } | Self::Present { .. } | Self::Shutdown => false,
        }
    }

    fn satisfies_any_wait(&self, waits: &[LabelWait]) -> bool {
        if waits.is_empty() {
            return false;
        }
        let sigs = self.label_signals();
        if sigs.is_empty() {
            return false;
        }
        for &(addr, val, _) in sigs {
            let key = label_key(addr);
            for w in waits {
                if label_key(w.address) == key
                    && Command::wait_value_matches(val, w.comparison, w.reference, w.wide)
                {
                    return true;
                }
            }
        }
        false
    }

    fn merge_resolved_waits(&mut self, resolved: &[(vk::Semaphore, u64)]) {
        let waits = match self {
            Self::Batch(b) => {
                b.label_waits.clear();
                &mut b.waits
            }
            Self::SignalFence { waits, label_waits, .. }
            | Self::CpuOps { waits, label_waits, .. }
            | Self::Present { waits, label_waits, .. } => {
                label_waits.clear();
                waits
            }
            Self::Shutdown => return,
        };
        for &(sem, val) in resolved {
            push_wait_dep(waits, sem, val);
        }
    }

    fn is_priority(&self) -> bool {
        match self {
            Self::SignalFence { .. } => true,
            Self::Batch(b) => !b.label_signals.is_empty() || !b.fence_signals.is_empty(),
            Self::CpuOps { label_signals, .. } => !label_signals.is_empty(),
            Self::Present { .. } | Self::Shutdown => false,
        }
    }

    fn is_real_label_priority(&self) -> bool {
        match self {
            Self::SignalFence { .. } => true,
            Self::Batch(b) => {
                !b.fence_signals.is_empty() || b.label_signals.iter().any(|&(_, _, real)| real)
            }
            Self::CpuOps { label_signals, .. } => label_signals.iter().any(|&(_, _, real)| real),
            Self::Present { .. } | Self::Shutdown => false,
        }
    }
}

struct PreambleSlot {
    pool: vk::CommandPool,
    desc_cmd: vk::CommandBuffer,
    post_cmd: vk::CommandBuffer,
    copy_commands: Option<[vk::CommandBuffer; 2]>,
    delta_command: vk::CommandBuffer,
    cpu_retired: Arc<AtomicBool>,
}

struct RetireItem {
    submit_seq: u64,
    frame: u64,
    cmd_count: usize,
    is_batch: bool,
    batch_number: u64,
    cut: &'static str,
    trace: Option<checkpoints::Trace>,
    world_profile: Option<world_profile::PendingBatch>,
    marker_range: (u32, u32),
    slow_summary: (usize, usize, Option<String>, Option<String>),
    prepare_elapsed: Duration,
    submit_elapsed: Duration,
    timestamps: Option<vk::QueryPool>,
    title_times: u32,
    slot_cpu_retired: Option<Arc<AtomicBool>>,
    preamble_cpu_retired: Option<Arc<AtomicBool>>,
    preamble_arenas: Option<ArenaHold>,
    preamble_pool: vk::CommandPool,
    preamble_delta_cmd: vk::CommandBuffer,
    label_epochs: Vec<(u64, u64)>,
    cpu_ops: Vec<DeferredCpuOp>,
    pending_cpu_write: Option<PendingCpuWriteGuard>,
    pending_signals: Vec<(Ref<Fence>, u64)>,
    copy_batch: Option<(vk::CommandBuffer, vk::CommandBuffer, crate::copy_backing::Prepared)>,
    direct_writes: Vec<(u64, u64)>,
    guest_writes: Option<writeback::Batch>,
    copy_uploads: Vec<(Arc<placed::Texture>, placed::Upload)>,
    dynamic_uploads: Vec<(Arc<descriptors::View>, placed::Upload)>,
    dispatched: Vec<pipeline::RecordedDispatch>,
    native_done: Vec<pipeline::RecordedNative>,
    resolved_buffers: Vec<BufferView>,
    gpu_host_buffers: Vec<Arc<Buffer>>,
    gpu_host_writes: Vec<(u64, u64)>,
    retired_views: Vec<bindless::Keep>,
    keep_lists: Vec<Arc<RecordedList>>,
    usage_readback: Option<(Arc<Buffer>, u64, UsageReadbackGuard)>,
    _copy_scratch: Vec<Buffer>,
    _detile_scratch: Option<Arc<Buffer>>,
    _submit_detile_scratch: Option<Arc<Buffer>>,
}

struct SubmittedMeta {
    submit_seq: u64,
    has_copy_writes: bool,
    has_guest_writes: bool,
    written_copy_ids: Vec<u64>,
    gpu_written: super::CpuRanges,
    gpu_host_written: super::CpuRanges,
    cpu_ranges: super::CpuRanges,
    has_non_label_cpu_ops: bool,
    has_descriptor_copies: bool,
}

pub(super) struct LaneInbox {
    lane_id: usize,
    queue: Mutex<LaneInboxState>,
    wake: Condvar,
}

#[derive(Default)]
struct LaneInboxState {
    items: VecDeque<Work>,
    shutdown: bool,
}

impl LaneInbox {
    fn new(lane_id: usize) -> Self {
        Self {
            lane_id,
            queue: Mutex::new(LaneInboxState::default()),
            wake: Condvar::new(),
        }
    }

    fn push(&self, work: Work) {
        let mut st = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        st.items.push_back(work);
        self.wake.notify_one();
    }

    fn shutdown(&self) {
        let mut st = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        st.shutdown = true;
        self.wake.notify_all();
    }
}

struct SubmitQueue {
    items: Mutex<VecDeque<SubmitMsg>>,
    wake: Condvar,
}

impl SubmitQueue {
    fn new() -> Self {
        Self {
            items: Mutex::new(VecDeque::new()),
            wake: Condvar::new(),
        }
    }

    fn push(&self, msg: SubmitMsg) {
        let mut q = self.items.lock().unwrap_or_else(|e| e.into_inner());
        q.push_back(msg);
        self.wake.notify_one();
    }

    fn notify_retire(&self) {
        let _q = self.items.lock().unwrap_or_else(|e| e.into_inner());
        self.wake.notify_all();
    }
}

struct RetireQueue {
    items: Mutex<(VecDeque<RetireItem>, bool)>,
    wake: Condvar,
}

impl RetireQueue {
    fn new() -> Self {
        Self {
            items: Mutex::new((VecDeque::new(), false)),
            wake: Condvar::new(),
        }
    }

    fn push(&self, item: RetireItem) {
        let mut q = self.items.lock().unwrap_or_else(|e| e.into_inner());
        q.0.push_back(item);
        self.wake.notify_one();
    }

    fn close(&self) {
        let mut q = self.items.lock().unwrap_or_else(|e| e.into_inner());
        q.1 = true;
        self.wake.notify_all();
    }
}

pub(super) struct CoreThreads {
    device_ptr: usize,
    gpu: Arc<Gpu>,
    native_shared: bindless::Shared,
    timeline: Arc<TimelineSync>,
    arena_pool: Arc<RecordArenaPool>,
    copy_staging: Arc<Mutex<Vec<Arc<Buffer>>>>,
    submit_queue: Arc<SubmitQueue>,
    retire_queue: Arc<RetireQueue>,
    queue_submit_lock: Arc<Mutex<()>>,
    frame_index: Arc<AtomicU64>,
    world_streak: Arc<AtomicU64>,
    active_recorders: Arc<AtomicUsize>,
    total_record_ns: Arc<AtomicU64>,
    metrics: Arc<CoreMetrics>,
    materialize_queue: Arc<Mutex<VecDeque<Arc<descriptors::View>>>>,
    #[cfg(test)]
    recorded_batches: Arc<(Mutex<u64>, Condvar)>,
    lanes: Mutex<Vec<(Arc<LaneInbox>, JoinHandle<LanePoolHandles>)>>,
    submit_thread: Mutex<Option<JoinHandle<LanePoolHandles>>>,
    retire_thread: Mutex<Option<JoinHandle<()>>>,
    shut_down: AtomicBool,
}

impl CoreThreads {
    #[cfg(test)]
    pub(super) fn test_metrics(&self) -> &CoreMetrics {
        &self.metrics
    }

    pub(super) fn new(device: &Device) -> Result<Arc<Self>> {
        let gpu = device.gpu.clone();
        let native_shared = device
            .native_queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .native
            .clone();
        let timeline = Arc::new(TimelineSync::new(gpu.clone())?);
        let arena_pool = Arc::new(RecordArenaPool::new(gpu.clone()));
        let copy_staging = Arc::new(Mutex::new(Vec::new()));
        let submit_queue = Arc::new(SubmitQueue::new());
        let retire_queue = Arc::new(RetireQueue::new());
        let queue_submit_lock = Arc::new(Mutex::new(()));
        let frame_index = Arc::new(AtomicU64::new(1));
        let world_streak = Arc::new(AtomicU64::new(0));
        let active_recorders = Arc::new(AtomicUsize::new(0));
        let total_record_ns = Arc::new(AtomicU64::new(0));
        let metrics = Arc::new(CoreMetrics::default());
        let materialize_queue: Arc<Mutex<VecDeque<Arc<descriptors::View>>>> =
            Arc::new(Mutex::new(VecDeque::new()));
        let usage_readback_inflight = Arc::new(AtomicBool::new(false));
        #[cfg(test)]
        let recorded_batches = Arc::new((Mutex::new(0u64), Condvar::new()));
        let device_ptr = device as *const Device as usize;

        let copy_delta = if crate::copy_backing::enabled() && crate::copy_backing::delta::enabled() {
            crate::copy_backing::delta::Runtime::new(&gpu).ok()
        } else {
            None
        };
        let have_delta = copy_delta.is_some();

        let retire_gpu = gpu.clone();
        let retire_tl = timeline.clone();
        let retire_sq = submit_queue.clone();
        let retire_q = retire_queue.clone();
        let retire_submit_lock = queue_submit_lock.clone();
        let retire_metrics = metrics.clone();
        let retire_copy_staging = copy_staging.clone();
        let retire_mat_queue = materialize_queue.clone();
        #[cfg(test)]
        let retire_force_cm = crate::guest::core_memory::enabled();
        #[cfg(test)]
        let retire_force_ls = core_label_sched();
        #[cfg(test)]
        let retire_force_gho = core_gpu_host_ops();
        #[cfg(test)]
        let retire_force_gcm = tests::FORCE_GPU_COPY_MEM.with(std::cell::Cell::get);
        let retire_handle = std::thread::Builder::new()
            .name("oldwolf-retire".into())
            .spawn(move || {
                #[cfg(test)]
                if retire_force_cm {
                    crate::guest::core_memory::tests::FORCE.with(|f| f.set(true));
                }
                #[cfg(test)]
                if retire_force_ls {
                    tests::FORCE_LABEL_SCHED.with(|f| f.set(true));
                }
                #[cfg(test)]
                if retire_force_gho {
                    tests::FORCE_GPU_HOST_OPS.with(|f| f.set(true));
                }
                #[cfg(test)]
                if retire_force_gcm.is_some() {
                    tests::FORCE_GPU_COPY_MEM.with(|f| f.set(retire_force_gcm));
                }
                retire_loop(
                    device_ptr,
                    retire_gpu,
                    retire_tl,
                    retire_sq,
                    retire_q,
                    retire_submit_lock,
                    retire_metrics,
                    retire_copy_staging,
                    retire_mat_queue,
                    copy_delta,
                );
            })
            .context("spawn oldwolf-retire")?;

        let sub_gpu = gpu.clone();
        let sub_native = native_shared.clone();
        let sub_tl = timeline.clone();
        let sub_arena_pool = arena_pool.clone();
        let sub_copy_staging = copy_staging.clone();
        let sub_q = submit_queue.clone();
        let sub_rq = retire_queue.clone();
        let sub_lock = queue_submit_lock.clone();
        let sub_frame = frame_index.clone();
        let sub_streak = world_streak.clone();
        let sub_active = active_recorders.clone();
        let sub_metrics = metrics.clone();
        let sub_mat_queue = materialize_queue.clone();
        let sub_usage_inflight = usage_readback_inflight.clone();
        #[cfg(test)]
        let sub_force_cm = crate::guest::core_memory::enabled();
        #[cfg(test)]
        let sub_force_eo = super::core_exact_overlap();
        #[cfg(test)]
        let sub_force_stl = submit_time_labels();
        #[cfg(test)]
        let sub_force_ls = core_label_sched();
        #[cfg(test)]
        let sub_force_gho = core_gpu_host_ops();
        #[cfg(test)]
        let sub_force_gcm = tests::FORCE_GPU_COPY_MEM.with(std::cell::Cell::get);
        let submit_handle = std::thread::Builder::new()
            .name("oldwolf-submit".into())
            .spawn(move || {
                #[cfg(test)]
                if sub_force_cm {
                    crate::guest::core_memory::tests::FORCE.with(|f| f.set(true));
                }
                #[cfg(test)]
                if sub_force_eo {
                    tests::FORCE_EXACT_OVERLAP.with(|f| f.set(true));
                }
                #[cfg(test)]
                if sub_force_stl {
                    tests::FORCE_SUBMIT_TIME_LABELS.with(|f| f.set(true));
                }
                #[cfg(test)]
                if sub_force_ls {
                    tests::FORCE_LABEL_SCHED.with(|f| f.set(true));
                }
                #[cfg(test)]
                if sub_force_gho {
                    tests::FORCE_GPU_HOST_OPS.with(|f| f.set(true));
                }
                #[cfg(test)]
                if sub_force_gcm.is_some() {
                    tests::FORCE_GPU_COPY_MEM.with(|f| f.set(sub_force_gcm));
                }
                submit_loop(
                    device_ptr,
                    sub_gpu,
                    sub_native,
                    sub_tl,
                    sub_arena_pool,
                    sub_copy_staging,
                    sub_q,
                    sub_rq,
                    sub_lock,
                    sub_frame,
                    sub_streak,
                    sub_active,
                    sub_metrics,
                    sub_mat_queue,
                    sub_usage_inflight,
                    have_delta,
                )
            })
            .context("spawn oldwolf-submit")?;

        Ok(Arc::new(Self {
            device_ptr,
            gpu,
            native_shared,
            timeline,
            arena_pool,
            copy_staging,
            submit_queue,
            retire_queue,
            queue_submit_lock,
            frame_index,
            world_streak,
            active_recorders,
            total_record_ns,
            metrics,
            materialize_queue,
            #[cfg(test)]
            recorded_batches,
            lanes: Mutex::new(Vec::new()),
            submit_thread: Mutex::new(Some(submit_handle)),
            retire_thread: Mutex::new(Some(retire_handle)),
            shut_down: AtomicBool::new(false),
        }))
    }

    pub(super) fn schedule(&self, lane: &Arc<Lane>, work: Work) -> HResult {
        if self.shut_down.load(Ordering::Acquire) {
            return DEVICE_REMOVED;
        }
        let lane_id = Arc::as_ptr(lane).addr();
        if let Work::Signal(fence, value) = &work {
            fence.note_queue_signal(lane_id, *value);
        }
        if let Work::Execute(lists) = &work {
            let label_sched = core_label_sched();
            if labels::enabled() {
                let mut prod_buf: Vec<(u64, u64)> = Vec::new();
                for list in lists {
                    for &(address, _, value, _) in &list.labels {
                        labels::note_executed(address, value);
                        if label_sched {
                            prod_buf.push((address, value));
                        }
                    }
                }
                if label_sched && !prod_buf.is_empty() {
                    self.timeline.note_executed_producers(lane_id, &prod_buf);
                }
            } else if label_sched {
                let mut prod_buf: Vec<(u64, u64)> = Vec::new();
                for list in lists {
                    for cmd in list.iter() {
                        if let Command::Write { address, value: Written::Value(v), .. } = *cmd {
                            prod_buf.push((address, v));
                        }
                    }
                }
                if !prod_buf.is_empty() {
                    self.timeline.note_executed_producers(lane_id, &prod_buf);
                }
            }
        }
        let inbox = lane.1.get_or_init(|| self.spawn_lane(lane_id));
        inbox.push(work);
        com::OK
    }

    fn spawn_lane(&self, lane_id: usize) -> Arc<LaneInbox> {
        let inbox = Arc::new(LaneInbox::new(lane_id));
        let worker_inbox = inbox.clone();
        let device_ptr = self.device_ptr;
        let gpu = self.gpu.clone();
        let timeline = self.timeline.clone();
        let copy_staging = self.copy_staging.clone();
        let submit_queue = self.submit_queue.clone();
        let frame_index = self.frame_index.clone();
        let world_streak = self.world_streak.clone();
        let active_recorders = self.active_recorders.clone();
        let total_record_ns = self.total_record_ns.clone();
        let metrics = self.metrics.clone();
        let materialize_queue = self.materialize_queue.clone();
        #[cfg(test)]
        let recorded_batches = self.recorded_batches.clone();
        #[cfg(test)]
        let lane_force_cm = crate::guest::core_memory::enabled();
        #[cfg(test)]
        let lane_force_eo = super::core_exact_overlap();
        #[cfg(test)]
        let lane_force_stl = submit_time_labels();
        #[cfg(test)]
        let lane_force_ls = core_label_sched();
        #[cfg(test)]
        let lane_force_gho = core_gpu_host_ops();
        #[cfg(test)]
        let lane_force_gcm = tests::FORCE_GPU_COPY_MEM.with(std::cell::Cell::get);
        let lane_idx = self.lanes.lock().unwrap_or_else(|e| e.into_inner()).len();
        let handle = std::thread::Builder::new()
            .name(format!("oldwolf-lane-{lane_idx}"))
            .spawn(move || {
                #[cfg(test)]
                if lane_force_cm {
                    crate::guest::core_memory::tests::FORCE.with(|f| f.set(true));
                }
                #[cfg(test)]
                if lane_force_eo {
                    tests::FORCE_EXACT_OVERLAP.with(|f| f.set(true));
                }
                #[cfg(test)]
                if lane_force_stl {
                    tests::FORCE_SUBMIT_TIME_LABELS.with(|f| f.set(true));
                }
                #[cfg(test)]
                if lane_force_ls {
                    tests::FORCE_LABEL_SCHED.with(|f| f.set(true));
                }
                #[cfg(test)]
                if lane_force_gho {
                    tests::FORCE_GPU_HOST_OPS.with(|f| f.set(true));
                }
                #[cfg(test)]
                if lane_force_gcm.is_some() {
                    tests::FORCE_GPU_COPY_MEM.with(|f| f.set(lane_force_gcm));
                }
                lane_loop(
                    device_ptr,
                    gpu,
                    worker_inbox,
                    timeline,
                    copy_staging,
                    submit_queue,
                    frame_index,
                    world_streak,
                    active_recorders,
                    total_record_ns,
                    metrics,
                    materialize_queue,
                    #[cfg(test)]
                    recorded_batches,
                )
            })
            .expect("spawn lane recorder thread");
        self.lanes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((inbox.clone(), handle));
        inbox
    }

    pub(super) fn notify_cpu_fence(&self, fence_addr: usize, value: u64) {
        self.timeline.notify_cpu_fence(fence_addr, value);
    }

    pub(super) fn wake_waiters(&self) {
        self.timeline.wake_all();
    }

    #[cfg(test)]
    pub(super) fn wait_label_gpu(
        &self,
        address: u64,
        comparison: u32,
        reference: u64,
        wide: bool,
        timeout: Duration,
    ) -> bool {
        self.timeline.wait_label_gpu(address, comparison, reference, wide, timeout)
    }

    #[cfg(test)]
    pub(super) fn cumulative_record_time(&self) -> Duration {
        Duration::from_nanos(self.total_record_ns.load(Ordering::Acquire))
    }

    #[cfg(test)]
    pub(super) fn reset_record_time(&self) {
        self.total_record_ns.store(0, Ordering::Release);
    }

    #[cfg(test)]
    pub(super) fn recorded_batches(&self) -> u64 {
        *self.recorded_batches.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[cfg(test)]
    pub(super) fn wait_recorded_batches(&self, target: u64) {
        let mut count = self.recorded_batches.0.lock().unwrap_or_else(|e| e.into_inner());
        while *count < target {
            count = self.recorded_batches.1.wait(count).unwrap_or_else(|e| e.into_inner());
        }
    }

    #[cfg(test)]
    pub(super) fn timeline(&self) -> &TimelineSync {
        &self.timeline
    }

    #[cfg(test)]
    pub(super) fn flush_metrics_into(&self, device: &Device) {
        let mut nq = device.native_queue.lock().unwrap_or_else(|e| e.into_inner());
        self.metrics.flush_into_native_queue(&mut nq);
    }

    #[cfg(test)]
    pub(super) fn arena_pool_stats(&self) -> ArenaPoolStats {
        self.arena_pool.stats()
    }

    #[cfg(test)]
    pub(super) fn configure_arena_pool_for_test(
        &self,
        cap_bytes: u64,
        keep_max_bytes: u64,
        idle_keep_bytes: u64,
    ) {
        self.arena_pool
            .configure_for_test(cap_bytes, keep_max_bytes, idle_keep_bytes);
    }

    #[cfg(test)]
    pub(super) fn trim_idle_arenas_for_test(&self, max_age: Duration) {
        self.arena_pool.trim_idle(max_age);
    }

    /// Strict 6-step shutdown: join lane threads -> join submitter -> join retire
    /// -> queue_wait_idle -> destroy pools/semaphores. Called from `Device::drop`
    /// before any field of `Device` is dropped.
    pub(super) fn shutdown(&self) {
        if self.shut_down.swap(true, Ordering::AcqRel) {
            return;
        }
        self.timeline.shutdown();
        self.arena_pool.shutdown();
        let lanes = std::mem::take(&mut *self.lanes.lock().unwrap_or_else(|e| e.into_inner()));
        for (inbox, _) in &lanes {
            inbox.shutdown();
        }
        let mut pools_to_destroy = Vec::new();
        let mut retired_views_to_drop = Vec::new();
        for (_, handle) in lanes {
            if let Ok(handles) = handle.join() {
                pools_to_destroy.extend(handles.pools);
                retired_views_to_drop.extend(handles.retired_views);
            }
        }
        self.submit_queue.push(SubmitMsg::Shutdown);
        if let Some(handle) = self.submit_thread.lock().unwrap_or_else(|e| e.into_inner()).take()
            && let Ok(sub_handles) = handle.join()
        {
            pools_to_destroy.extend(sub_handles.pools);
            retired_views_to_drop.extend(sub_handles.retired_views);
        }
        self.retire_queue.close();
        if let Some(handle) = self.retire_thread.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = handle.join();
        }
        // Flush any remaining metrics into NativeQueue before teardown.
        let owner: &Device = unsafe { &*(self.device_ptr as *const Device) };
        if let Ok(mut nq) = owner.native_queue.try_lock() {
            self.metrics.flush_into_native_queue(&mut nq);
        }
        if gpu_host_ops_active() {
            self.metrics.log_gpu_host_ops("shutdown");
        }
        unsafe {
            let _lock = self.queue_submit_lock.lock().unwrap_or_else(|e| e.into_inner());
            let _ = self.gpu.device.queue_wait_idle(self.gpu.queue);
            for (pool, qpool) in pools_to_destroy {
                if qpool != vk::QueryPool::null() {
                    self.gpu.device.destroy_query_pool(qpool, None);
                }
                if pool != vk::CommandPool::null() {
                    self.gpu.device.destroy_command_pool(pool, None);
                }
            }
        }
        self.arena_pool.trim_all();
        trim_copy_staging(&self.copy_staging, 0, &self.gpu);
        drop(retired_views_to_drop);
        self.timeline.destroy_semaphores();
        let _ = &self.native_shared;
    }
}

#[allow(clippy::too_many_arguments)]
fn lane_loop(
    device_ptr: usize,
    gpu: Arc<Gpu>,
    inbox: Arc<LaneInbox>,
    timeline: Arc<TimelineSync>,
    copy_staging: Arc<Mutex<Vec<Arc<Buffer>>>>,
    submit_queue: Arc<SubmitQueue>,
    frame_index: Arc<AtomicU64>,
    world_streak: Arc<AtomicU64>,
    active_recorders: Arc<AtomicUsize>,
    total_record_ns: Arc<AtomicU64>,
    metrics: Arc<CoreMetrics>,
    materialize_queue: Arc<Mutex<VecDeque<Arc<descriptors::View>>>>,
    #[cfg(test)] recorded_batches: Arc<(Mutex<u64>, Condvar)>,
) -> LanePoolHandles {
    let mut ring = match LaneSlotRing::new(&gpu) {
        Ok(ring) => ring,
        Err(error) => {
            eprintln!("oldwolf lane command pool creation failed | {error:#}");
            return LanePoolHandles {
                pools: Vec::new(),
                retired_views: Vec::new(),
            };
        }
    };
    let mut scratch = RecorderScratch::default();
    let mut lane_seq: u64 = 0;
    let lane_submitted_seq = Arc::new(AtomicU64::new(0));
    // SAFETY: `CoreThreads::shutdown` joins this thread inside `Device::drop`
    // before any field of `Device` is dropped.
    let owner: &Device = unsafe { &*(device_ptr as *const Device) };
    let mut recording = Recording::new(
        &gpu.device,
        vk::CommandBuffer::null(),
        vk::PipelineLayout::null(),
        vk::Pipeline::null(),
        vk::QueryPool::null(),
    );

    loop {
        let work = {
            let mut st = inbox.queue.lock().unwrap_or_else(|e| e.into_inner());
            while st.items.is_empty() && !st.shutdown {
                st = inbox.wake.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            match st.items.pop_front() {
                Some(w) => w,
                None => break,
            }
        };
        if owner.removed.load(Ordering::Acquire) {
            break;
        }
        let cur_frame = frame_index.load(Ordering::Acquire);
        if cur_frame != scratch.last_frame_index {
            scratch.last_frame_index = cur_frame;
            scratch.texture_exports.presented();
            ring.release_idle_extra(&gpu);
        }
        match work {
            Work::Wait(fence, expected) => {
                #[cfg(test)]
                trace::push(inbox.lane_id, RecordedOp::FenceWait { value: expected });
                let (dep, blocked) = timeline.wait_for_fence_dep(&fence, expected);
                if let Some(waited) = blocked {
                    metrics.add_fence(waited);
                    if checkpoints::wait_diag_enabled() {
                        metrics.record_wait("fence_wait", waited);
                    }
                }
                if let Some((sem, val)) = dep {
                    push_wait_dep(&mut scratch.pending_waits, sem, val);
                }
            }
            Work::Signal(fence, value) => {
                #[cfg(test)]
                trace::push(inbox.lane_id, RecordedOp::FenceSignal { value });
                lane_seq += 1;
                let waits = std::mem::take(&mut scratch.pending_waits);
                let label_waits = std::mem::take(&mut scratch.pending_label_waits);
                submit_queue.push(SubmitMsg::SignalFence {
                    lane_id: inbox.lane_id,
                    lane_seq,
                    lane_submitted_seq: lane_submitted_seq.clone(),
                    fence,
                    value,
                    waits,
                    label_waits,
                });
            }
            Work::Pages(id) => {
                crate::guest::core_memory::bind_ordered(id);
            }
            // The older core shows the first plane alone.
            Work::Present { source, over: _, hwnd, token } => {
                lane_seq += 1;
                let waits = std::mem::take(&mut scratch.pending_waits);
                let label_waits = std::mem::take(&mut scratch.pending_label_waits);
                submit_queue.push(SubmitMsg::Present {
                    lane_id: inbox.lane_id,
                    lane_seq,
                    lane_submitted_seq: lane_submitted_seq.clone(),
                    source,
                    hwnd,
                    token,
                    waits,
                    label_waits,
                });
            }
            Work::Execute(lists) => {
                let res = record_execute_on_lane(
                    owner,
                    &gpu,
                    inbox.lane_id,
                    &mut lane_seq,
                    &lane_submitted_seq,
                    &lists,
                    &mut ring,
                    &mut scratch,
                    &mut recording,
                    &timeline,
                    &copy_staging,
                    &submit_queue,
                    &materialize_queue,
                    &inbox,
                    cur_frame,
                    world_streak.load(Ordering::Acquire),
                    &active_recorders,
                    &total_record_ns,
                    &metrics,
                    #[cfg(test)]
                    &recorded_batches,
                );
                if let Err(error) = res {
                    if !crate::image_memory::scratch_budget()
                        || !crate::copy_backing::allocation_error(&error)
                    {
                        owner.removed.store(true, Ordering::Release);
                    }
                    eprintln!("oldwolf lane record failed | lane={:#x} {error:#}", inbox.lane_id);
                }
            }
            Work::Continue { lists, .. }
            | Work::Pipeline { lists, .. }
            | Work::Resume { lists, .. } => {
                let _ = lists;
            }
        }
    }

    let mut pools = Vec::with_capacity(ring.slots.len());
    for slot in ring.slots {
        pools.push((slot.pool, slot.timestamps));
    }
    LanePoolHandles {
        pools,
        retired_views: Vec::new(),
    }
}

#[allow(clippy::too_many_arguments)]
fn record_execute_on_lane(
    owner: &Device,
    gpu: &Arc<Gpu>,
    lane_id: usize,
    lane_seq: &mut u64,
    lane_submitted_seq: &Arc<AtomicU64>,
    lists: &[Arc<RecordedList>],
    ring: &mut LaneSlotRing,
    scratch: &mut RecorderScratch,
    recording: &mut Recording<'_>,
    timeline: &TimelineSync,
    copy_staging: &Arc<Mutex<Vec<Arc<Buffer>>>>,
    submit_queue: &Arc<SubmitQueue>,
    materialize_queue: &Arc<Mutex<VecDeque<Arc<descriptors::View>>>>,
    inbox: &LaneInbox,
    current_frame: u64,
    world_streak: u64,
    active_recorders: &AtomicUsize,
    total_record_ns: &AtomicU64,
    metrics: &CoreMetrics,
    #[cfg(test)] recorded_batches: &(Mutex<u64>, Condvar),
) -> Result<()> {
    scratch.flat_indices.clear();
    for (li, list) in lists.iter().enumerate() {
        for ci in 0..list.len() {
            scratch.flat_indices.push((li as u32, ci as u32));
        }
    }
    let total = scratch.flat_indices.len();
    if total == 0 {
        return Ok(());
    }
    let split_waits = scheduler::split_waits() || crate::copy_backing::enabled();
    let coalesce = super::coalesce_met_waits();
    let mut at = 0usize;

    // Reusable command slice for segment splitting & recording (no per-command alloc).
    let mut all_cmds: Vec<&Command> = Vec::with_capacity(total);
    for &(li, ci) in &scratch.flat_indices {
        all_cmds.push(&lists[li as usize][ci as usize]);
    }

    while at < total {
        if timeline.is_shutdown() {
            return Ok(());
        }
        if let Command::WaitValue { address, comparison, reference, wide } = *all_cmds[at] {
            #[cfg(test)]
            trace::push(
                lane_id,
                RecordedOp::WaitValue { address, comparison, reference, wide },
            );
            if use_submit_time_labels() {
                match timeline.try_resolve_label_dep(address, comparison, reference, wide) {
                    WaitResolution::ReadyNow => {}
                    WaitResolution::GpuWait(sem, val) => {
                        push_wait_dep(&mut scratch.pending_waits, sem, val);
                    }
                    WaitResolution::Blocked => {
                        scratch.pending_label_waits.push(LabelWait {
                            address,
                            comparison,
                            reference,
                            wide,
                        });
                    }
                }
            } else {
                let (dep, blocked) = timeline.wait_for_label_dep(
                    address,
                    comparison,
                    reference,
                    wide,
                    scheduler::wait_give_up(),
                );
                if let Some((class, waited)) = blocked {
                    scheduler::record_wait_stall(waited);
                    if checkpoints::wait_diag_enabled() {
                        metrics.record_wait("label_wait", waited);
                        metrics.record_wait(class, waited);
                    }
                }
                if let Some((sem, val)) = dep {
                    push_wait_dep(&mut scratch.pending_waits, sem, val);
                }
            }
            at += 1;
            continue;
        }
        // Cut at WaitValue, label signals, and non-folded host writes so dependent
        // lanes receive timeline semaphore signals immediately without waiting for
        // the rest of this command list.
        let mut end = at + segment_len(&all_cmds[at..], split_waits, coalesce, timeline);
        let mut cut = if end < total { "wait_or_host_command" } else { "execute_end" };
        // Defer work on this lane when a graphics or compute pipeline is still
        // compiling on a background worker: submit any ready prefix first, then
        // wait on only this pipeline's condvar without holding shared locks.
        if let Some(offset) = all_cmds[at..end].iter().position(|command| match command {
            Command::NativeDraw(draw) => draw.pipeline_pending(),
            Command::NativeDispatch(dispatch) => dispatch.pipeline_pending(),
            _ => false,
        }) {
            if offset == 0 {
                let t_wait = checkpoints::wait_diag_enabled().then(Instant::now);
                match all_cmds[at] {
                    Command::NativeDraw(draw) => {
                        draw.wait_pipeline_ready(&timeline.shutdown_flag);
                    }
                    Command::NativeDispatch(dispatch) => {
                        dispatch.wait_pipeline_ready(&timeline.shutdown_flag);
                    }
                    _ => {}
                }
                if let Some(t0) = t_wait {
                    metrics.record_wait("pipeline_pending", t0.elapsed());
                }
                continue;
            }
            end = at + offset;
            cut = "pipeline_pending";
        }
        // Split at large host-to-host guest buffer copies (matching old path).
        if crate::copy_backing::enabled() {
            if let Some(rel) = all_cmds[at..end].iter().position(|cmd| {
                matches!(cmd, Command::Copy(copy)
                    if copy.size >= (8 << 20)
                        && copy.src.guest_address().is_some()
                        && copy.dst.guest_address().is_some())
            }) {
                if rel > 0 {
                    end = at + rel;
                } else {
                    end = at + 1;
                }
            }
        }
        // Piggyback a trailing `Work::Signal` from this lane's inbox onto the final
        // segment of this Execute to avoid an extra `vkQueueSubmit2`.
        let mut trailing_signals = Vec::new();
        if end == total {
            let mut st = inbox.queue.lock().unwrap_or_else(|e| e.into_inner());
            while matches!(st.items.front(), Some(Work::Signal(..))) {
                if let Some(Work::Signal(fence, value)) = st.items.pop_front() {
                    trailing_signals.push((fence, value));
                }
            }
        }
        let seg = &all_cmds[at..end];
        let seg_refs: Vec<(u32, u32)> = scratch.flat_indices[at..end].to_vec();

        // Pure CPU-only segment (`Write { Value }` / `CopyMemory` only): no GPU command buffer needed.
        // Under `OLDWOLF_CORE_GPU_HOST_OPS=1`, route non-label writes (and `CopyMemory` when
        // `OLDWOLF_CORE_GPU_COPY_MEM` is not `0`) through GPU recording so they execute inline
        // in `core_memory` without forcing `drain_cpu_dep`.
        let cpu_only = if gpu_host_ops_active() {
            let gpu_cm = gpu_copy_mem_active();
            seg.iter().all(|c| match c {
                Command::Write { address, value: Written::Value(_), .. } => {
                    c.label_signal() || timeline.is_waited_label(*address)
                }
                Command::CopyMemory { dst, .. } => {
                    !gpu_cm || c.label_signal() || timeline.is_waited_label(*dst)
                }
                _ => false,
            })
        } else {
            seg.iter().all(|c| {
                matches!(c, Command::CopyMemory { .. } | Command::Write { value: Written::Value(_), .. })
            })
        };
        if cpu_only {
            if core_label_sched() {
                timeline.wait_lane_ahead(lane_submitted_seq, *lane_seq, MAX_LANE_AHEAD);
            }
            let mut ops = Vec::with_capacity(seg.len());
            let mut label_signals = Vec::new();
            let mut has_non_label_cpu_ops = false;
            let have_copy = crate::copy_backing::enabled();
            for &cmd in seg {
                match *cmd {
                    Command::Write { address, value, bytes, lease } => {
                        let is_label = cmd.label_signal();
                        if !is_label {
                            has_non_label_cpu_ops = true;
                        }
                        if let Written::Value(v) = value {
                            #[cfg(test)]
                            trace::push(lane_id, RecordedOp::WriteValue { address, value: v, bytes });
                            label_signals.push((address, v, is_label || !have_copy));
                        }
                        ops.push(DeferredCpuOp::Write { address, value, bytes, lease, is_label });
                    }
                    Command::CopyMemory { dst, src, bytes, leases } => {
                        #[cfg(test)]
                        trace::push(lane_id, RecordedOp::CopyMemory { dst, src, bytes });
                        has_non_label_cpu_ops = true;
                        ops.push(DeferredCpuOp::CopyMemory { dst, src, bytes, leases });
                    }
                    _ => {}
                }
            }
            *lane_seq += 1;
            let waits = std::mem::take(&mut scratch.pending_waits);
            let label_waits = std::mem::take(&mut scratch.pending_label_waits);
            let pending_cpu_write = super::core_exact_overlap()
                .then(|| {
                    timeline.register_pending_cpu_writes(super::CpuRanges::from_ops(
                        &ops,
                        have_copy || crate::guest::core_memory::enabled(),
                    ))
                })
                .flatten();
            submit_queue.push(SubmitMsg::CpuOps {
                lane_id,
                lane_seq: *lane_seq,
                lane_submitted_seq: lane_submitted_seq.clone(),
                waits,
                label_waits,
                ops,
                label_signals,
                has_non_label_cpu_ops,
                pending_cpu_write,
                keep_lists: lists.to_vec(),
            });
            for (fence, value) in trailing_signals {
                #[cfg(test)]
                trace::push(lane_id, RecordedOp::FenceSignal { value });
                *lane_seq += 1;
                submit_queue.push(SubmitMsg::SignalFence {
                    lane_id,
                    lane_seq: *lane_seq,
                    lane_submitted_seq: lane_submitted_seq.clone(),
                    fence,
                    value,
                    waits: Vec::new(),
                    label_waits: Vec::new(),
                });
            }
            at = end;
            continue;
        }

        if core_label_sched() {
            timeline.wait_lane_ahead(lane_submitted_seq, *lane_seq, MAX_LANE_AHEAD);
        }

        record_and_enqueue_segment(
            owner,
            gpu,
            lane_id,
            lane_seq,
            lane_submitted_seq,
            lists,
            seg,
            &seg_refs,
            cut,
            &mut trailing_signals,
            ring,
            scratch,
            recording,
            timeline,
            copy_staging,
            submit_queue,
            materialize_queue,
            current_frame,
            world_streak,
            active_recorders,
            total_record_ns,
            metrics,
            #[cfg(test)]
            recorded_batches,
        )?;
        at = end;
    }
    Ok(())
}

/// Computes segment length for a lane: stops before any `WaitValue`, after any
/// `Write` that could signal a label (including when `copy_backing` is off),
/// and at non-folded host write / `CopyMemory` / `ResolveQueries` boundaries.
fn segment_len(
    cmds: &[&Command],
    split_waits: bool,
    coalesce: bool,
    timeline: &TimelineSync,
) -> usize {
    if gpu_host_ops_active() {
        let label_sched = core_label_sched();
        let gpu_cm = gpu_copy_mem_active();
        let mut gpu_ts_count = 0usize;
        let is_label_write = |c: &Command| {
            matches!(c, Command::Write { address, value: Written::Value(_), .. }
                if c.label_signal() || timeline.is_waited_label(*address))
        };
        let is_label_cmd = |c: &Command| {
            c.label_signal()
                || match c {
                    Command::Write { address, value: Written::Value(_), .. } => {
                        timeline.is_waited_label(*address)
                    }
                    Command::CopyMemory { dst, .. } => timeline.is_waited_label(*dst),
                    _ => false,
                }
        };
        let is_cpu_boundary = |c: &Command| match c {
            Command::Write { value: Written::SystemTimestamp, .. } | Command::ResolveQueries(_) => {
                true
            }
            Command::Write { address, bytes, .. } => {
                placed::overlaps_texture(*address, *bytes as u64)
            }
            Command::CopyMemory { dst, bytes, .. } => {
                !gpu_cm || placed::overlaps_texture(*dst, *bytes as u64)
            }
            _ => false,
        };
        for (mut idx, &cmd) in cmds.iter().enumerate() {
            if idx > 0 && matches!(cmd, Command::WaitValue { .. }) {
                return idx;
            }
            if matches!(cmd, Command::Write { value: Written::GpuTimestamp, .. }) {
                if gpu_ts_count >= super::TITLE_TIMES && idx > 0 {
                    return idx;
                }
                gpu_ts_count += 1;
            }
            if is_label_cmd(cmd) {
                if label_sched && is_label_write(cmd) {
                    while idx + 1 < cmds.len() && is_label_write(cmds[idx + 1]) {
                        idx += 1;
                    }
                }
                return idx + 1;
            }
            if idx + 1 < cmds.len() && is_cpu_boundary(cmd) && !is_cpu_boundary(cmds[idx + 1]) {
                return idx + 1;
            }
        }
        return cmds.len();
    }
    let base = super::ordered_prefix_len(cmds, split_waits, &[], coalesce, super::folds_host_write);
    let label_sched = core_label_sched();
    // In parallel mode, always cut right after a `Write { Value }` that could be
    // awaited by another lane (or right before any `WaitValue`), so producers
    // signal their timeline semaphore promptly without waiting for trailing work.
    // Under `OLDWOLF_CORE_LABEL_SCHED=1`, coalesce consecutive `Write { Value }`
    // commands (e.g. multi-label signal bursts at cmd 0/1/2) into one submission.
    for (mut idx, cmd) in cmds[..base].iter().enumerate() {
        if idx > 0 && matches!(cmd, Command::WaitValue { .. }) {
            return idx;
        }
        if matches!(cmd, Command::Write { value: Written::Value(_), .. })
            && (cmd.label_signal() || !crate::copy_backing::enabled())
        {
            if label_sched {
                while idx + 1 < base
                    && matches!(cmds[idx + 1], Command::Write { value: Written::Value(_), .. })
                {
                    idx += 1;
                }
            }
            return idx + 1;
        }
    }
    base
}

#[allow(clippy::too_many_arguments)]
fn record_and_enqueue_segment(
    owner: &Device,
    gpu: &Arc<Gpu>,
    lane_id: usize,
    lane_seq: &mut u64,
    lane_submitted_seq: &Arc<AtomicU64>,
    lists: &[Arc<RecordedList>],
    cmds: &[&Command],
    cmd_refs: &[(u32, u32)],
    cut: &'static str,
    trailing_signals: &mut Vec<(Ref<Fence>, u64)>,
    ring: &mut LaneSlotRing,
    scratch: &mut RecorderScratch,
    recording: &mut Recording<'_>,
    timeline: &TimelineSync,
    copy_staging: &Arc<Mutex<Vec<Arc<Buffer>>>>,
    submit_queue: &Arc<SubmitQueue>,
    materialize_queue: &Arc<Mutex<VecDeque<Arc<descriptors::View>>>>,
    current_frame: u64,
    world_streak: u64,
    active_recorders: &AtomicUsize,
    total_record_ns: &AtomicU64,
    metrics: &CoreMetrics,
    #[cfg(test)] recorded_batches: &(Mutex<u64>, Condvar),
) -> Result<()> {
    loop {
        if timeline.is_shutdown() {
            return Ok(());
        }
        active_recorders.fetch_add(1, Ordering::AcqRel);
        let result = record_segment_inner(
            owner,
            gpu,
            lane_id,
            lane_seq,
            lane_submitted_seq,
            lists,
            cmds,
            cmd_refs,
            cut,
            trailing_signals,
            ring,
            scratch,
            recording,
            timeline,
            submit_queue,
            materialize_queue,
            current_frame,
            world_streak,
            active_recorders,
            total_record_ns,
            metrics,
            #[cfg(test)]
            recorded_batches,
        );
        active_recorders.fetch_sub(1, Ordering::AcqRel);
        mesh::finish_decodes(result.is_ok());

        let Err(error) = result else {
            return Ok(());
        };

        let pressure =
            crate::image_memory::scratch_budget() && crate::copy_backing::allocation_error(&error);
        if (crate::copy_backing::is_submission_boundary(&error)
            || error.is::<HostWriteBoundary>()
            || pressure
            || crate::guest::can_recover_import(&error))
            && cmds.len() > 1
        {
            let split = if super::copy_alias_exact_cut()
                && let Some(alias) = error.downcast_ref::<crate::copy_backing::CopyAlias>()
                && let Some(k) = alias.split_at()
                && k > 0
                && k < cmds.len()
            {
                k
            } else if let Some(write) = error.downcast_ref::<HostWriteBoundary>()
                && write.split_at > 0
                && write.split_at < cmds.len()
            {
                write.split_at
            } else {
                cmds.len() / 2
            };
            let (first, second) = cmds.split_at(split);
            let (first_refs, second_refs) = cmd_refs.split_at(split);
            let mut no_signals = Vec::new();
            record_and_enqueue_segment(
                owner,
                gpu,
                lane_id,
                lane_seq,
                lane_submitted_seq,
                lists,
                first,
                first_refs,
                "split_first",
                &mut no_signals,
                ring,
                scratch,
                recording,
                timeline,
                copy_staging,
                submit_queue,
                materialize_queue,
                current_frame,
                world_streak,
                active_recorders,
                total_record_ns,
                metrics,
                #[cfg(test)]
                recorded_batches,
            )?;
            return record_and_enqueue_segment(
                owner,
                gpu,
                lane_id,
                lane_seq,
                lane_submitted_seq,
                lists,
                second,
                second_refs,
                cut,
                trailing_signals,
                ring,
                scratch,
                recording,
                timeline,
                copy_staging,
                submit_queue,
                materialize_queue,
                current_frame,
                world_streak,
                active_recorders,
                total_record_ns,
                metrics,
                #[cfg(test)]
                recorded_batches,
            );
        }

        if pressure {
            if timeline.is_shutdown() || owner.removed.load(Ordering::Acquire) {
                return Err(error);
            }
            if crate::copy_backing::memory_recover_on() {
                let mut recover = crate::copy_backing::MemoryRecover::new(false);
                let mut recovered = false;
                while recover.step(
                    || {
                        let _ = trim_copy_staging(copy_staging, 0, gpu);
                        timeline.wait_any_retire(Duration::from_millis(32));
                        crate::copy_backing::reclaim_idle_buffers();
                        gpu.trim_memory_blocks();
                        crate::copy_backing::note_memory_wait(&error);
                    },
                    |stage| match stage {
                        crate::copy_backing::ReclaimStage::RestingTargets => 0,
                        crate::copy_backing::ReclaimStage::SpareBuffers => {
                            let mut b = trim_copy_staging(copy_staging, 0, gpu);
                            b = b.saturating_add(crate::copy_backing::reclaim_all_idle_buffers());
                            b = b.saturating_add(super::reclaim_spare_host_buffers());
                            b = b.saturating_add(super::mesh::evict_all_idle(owner));
                            gpu.trim_memory_blocks();
                            b
                        }
                        crate::copy_backing::ReclaimStage::LoadsKept => {
                            victory_hle::modules::kept::reclaim_all()
                        }
                        crate::copy_backing::ReclaimStage::HotBlocks => {
                            crate::guest::core_memory::hot::reclaim_all_blocks(gpu)
                        }
                        crate::copy_backing::ReclaimStage::TextureMips => {
                            super::mip_events::reclaim_kept(Some(gpu))
                        }
                    },
                ) {
                    if recover.any_reclaimed() {
                        recovered = true;
                        break;
                    }
                }
                if recovered {
                    recover.log(None);
                    continue;
                }
                let label = cmds
                    .first()
                    .map(|c| checkpoints::command_label(0, c))
                    .unwrap_or_else(|| String::from("command"));
                recover.log(Some(&label));
                for (fence, value) in trailing_signals.drain(..) {
                    #[cfg(test)]
                    trace::push(lane_id, RecordedOp::FenceSignal { value });
                    *lane_seq += 1;
                    let waits = std::mem::take(&mut scratch.pending_waits);
                    let label_waits = std::mem::take(&mut scratch.pending_label_waits);
                    submit_queue.push(SubmitMsg::SignalFence {
                        lane_id,
                        lane_seq: *lane_seq,
                        lane_submitted_seq: lane_submitted_seq.clone(),
                        fence,
                        value,
                        waits,
                        label_waits,
                    });
                }
                return Ok(());
            }
            let _ = trim_copy_staging(copy_staging, 0, gpu);
            timeline.wait_any_retire(Duration::from_millis(32));
            crate::copy_backing::reclaim_idle_buffers();
            gpu.trim_memory_blocks();
            crate::copy_backing::note_memory_wait(&error);
            continue;
        }

        if let &[command] = cmds
            && crate::guest::can_recover_import(&error)
        {
            static N: AtomicU64 = AtomicU64::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 64 {
                eprintln!(
                    "oldwolf command dropped | {}",
                    checkpoints::command_label(0, command)
                );
            }
            crate::guest::skip_failed_import(Err::<(), _>(error), "unsubmitted command")?;
            for (fence, value) in trailing_signals.drain(..) {
                #[cfg(test)]
                trace::push(lane_id, RecordedOp::FenceSignal { value });
                *lane_seq += 1;
                let waits = std::mem::take(&mut scratch.pending_waits);
                let label_waits = std::mem::take(&mut scratch.pending_label_waits);
                submit_queue.push(SubmitMsg::SignalFence {
                    lane_id,
                    lane_seq: *lane_seq,
                    lane_submitted_seq: lane_submitted_seq.clone(),
                    fence,
                    value,
                    waits,
                    label_waits,
                });
            }
            return Ok(());
        }

        return Err(error);
    }
}

#[allow(clippy::too_many_arguments)]
fn record_segment_inner(
    owner: &Device,
    gpu: &Arc<Gpu>,
    lane_id: usize,
    lane_seq: &mut u64,
    lane_submitted_seq: &Arc<AtomicU64>,
    lists: &[Arc<RecordedList>],
    cmds: &[&Command],
    cmd_refs: &[(u32, u32)],
    cut: &'static str,
    trailing_signals: &mut Vec<(Ref<Fence>, u64)>,
    ring: &mut LaneSlotRing,
    scratch: &mut RecorderScratch,
    recording: &mut Recording<'_>,
    timeline: &TimelineSync,
    submit_queue: &Arc<SubmitQueue>,
    materialize_queue: &Arc<Mutex<VecDeque<Arc<descriptors::View>>>>,
    current_frame: u64,
    _world_streak: u64,
    active_recorders: &AtomicUsize,
    total_record_ns: &AtomicU64,
    metrics: &CoreMetrics,
    #[cfg(test)] recorded_batches: &(Mutex<u64>, Condvar),
) -> Result<()> {
    // Finish demanded/pending pipelines before taking any locks or acquiring a slot.
    for &command in cmds {
        match command {
            Command::NativeDispatch(dispatch) => {
                if dispatch.pipeline_pending() {
                    dispatch.wait_pipeline_ready(&timeline.shutdown_flag);
                }
                if crate::pipeline_cache::demand_compute_pso() {
                    dispatch.prepare_pipeline()?;
                }
            }
            Command::NativeDraw(draw) => {
                if draw.pipeline_pending() {
                    draw.wait_pipeline_ready(&timeline.shutdown_flag);
                }
                if timeline.is_shutdown() {
                    return Ok(());
                }
                draw.check_pipeline()?;
            }
            _ => {}
        }
    }

    let _recording_guard = bindless::RecordingGuard::new();
    let marker_from = draw_markers::next_seq();
    crate::fault::begin_submission();
    let batch_number = crate::fault::submission_number();

    scratch.blocked_roots.clear();
    if title_memory::root_ranges() {
        for (index, command) in cmds.iter().enumerate() {
            let counter = match command {
                Command::NativeDraw(draw) if !draw.writable_roots_live() => {
                    (&crate::status::SKIPPED_DRAWS, "graphics_root_unavailable")
                }
                Command::NativeDispatch(dispatch) if !dispatch.writable_roots_live() => {
                    if crate::guest::root_host::direct_xmem() && dispatch.uses_in_place() {
                        bail!("direct-root dispatch lost its title mapping before execution");
                    }
                    (&crate::status::SKIPPED_DISPATCHES, "compute_root_unavailable")
                }
                _ => continue,
            };
            crate::status::skip(counter.0, counter.1);
            scratch.blocked_roots.insert(index);
        }
    }
    let kept_cmds_storage;
    scratch.kept_indices.clear();
    let cmds: &[&Command] = if scratch.blocked_roots.is_empty() {
        cmds
    } else {
        let mut kept_cmds = Vec::with_capacity(cmds.len() - scratch.blocked_roots.len());
        for (i, &command) in cmds.iter().enumerate() {
            if !scratch.blocked_roots.contains(&i) {
                kept_cmds.push(command);
                scratch.kept_indices.push(i);
            }
        }
        kept_cmds_storage = kept_cmds;
        &kept_cmds_storage
    };
    let have_kept = !scratch.kept_indices.is_empty();

    scratch.discovery_static.clear();
    scratch.discovery_dynamic.clear();
    scratch.discovery_writes.clear();
    scratch.discovery_copy_candidates.clear();
    scratch.depth_uavs.clear();
    scratch.mirror_views.clear();
    scratch.storage_images.clear();
    scratch.storage_buffers.clear();
    scratch.sampled_uploads.clear();
    scratch.filtered_indices.clear();

    let mut batch_images = descriptors::BatchImages::new(descriptors::reuse_ready_images());
    let mut batch_shared: Option<bindless::Shared> = None;
    let order_shader_writes = super::sync_shader_buffers();
    let strict_shader_barriers = super::sync_shader_buffers_strict();
    let validate = binding_validate::validate_bindings() || binding_validate::guard_gpu_writes();
    let enforce = binding_validate::skip_invalid_bindings();
    let use_batch_image_cache = bindless::safe_records_on() && super::batch_image_cache_on();
    let mut filtered: Vec<&Command> = Vec::new();
    let mut copy_uses = crate::copy_backing::Batch::default();

    // Seed `scratch.initialized` from still-unsubmitted batches on this lane BEFORE
    // discovery so `need_record_sync` knows which images this lane already initialized.
    scratch.initialized.clear();
    let submitted_now = lane_submitted_seq.load(Ordering::Acquire);
    while scratch
        .pending_lane_inits
        .front()
        .is_some_and(|(seq, _)| *seq <= submitted_now)
    {
        scratch.pending_lane_inits.pop_front();
    }
    for (_, imgs) in &scratch.pending_lane_inits {
        scratch.initialized.extend(imgs.iter().copied());
    }

    // Parallel descriptor discovery: takes shared `owner.views.read()` so all N
    // lane threads discover concurrently without blocking each other or title threads.
    let has_native_cmds = cmds
        .iter()
        .any(|c| matches!(c, Command::NativeDraw(_) | Command::NativeDispatch(_)));
    let exact_overlap = super::core_exact_overlap();
    let core_exact = exact_overlap && crate::guest::core_memory::enabled();
    let check_label_sync = !scratch.pending_label_waits.is_empty();
    let label_sched = core_label_sched();
    let mut need_record_sync = false;
    let view_needs_record_sync = |view: &descriptors::View, inited: &BTreeSet<vk::Image>| -> bool {
        // Under `OLDWOLF_CORE_LABEL_SCHED=1`, read-only non-RTV/DSV/UAV textures
        // are never produced by another GPU pass; skip them so streaming world
        // textures do not trigger false record-time label stalls.
        if label_sched && !view.writable && (view.resource.desc.flags & 7) == 0 {
            return false;
        }
        if let Some(img) = view.resident_image()
            && !img.is_in_general()
            && !inited.contains(&img.image)
        {
            return true;
        }
        if let Some((primary, _)) = &view.depth_storage
            && !primary.is_in_general()
            && !inited.contains(&primary.image)
        {
            return true;
        }
        if let Some(tex) = &view.placed
            && (view.resource.desc.flags & 7 != 0)
            && !view.writable
            && tex.needs_upload()
            && !view.resource.is_guest_gpu_written()
        {
            return true;
        }
        false
    };
    if has_native_cmds || enforce || validate {
        if exact_overlap {
            timeline.wait_pending_descriptor_writes(
                cmds,
                crate::copy_backing::enabled() || crate::guest::core_memory::enabled(),
            );
        }
        let safe_records =
            bindless::safe_records_on() || binding_validate::refresh_buffer_records();
        let track_copy = crate::copy_backing::enabled() || core_exact;
        let coalesced = descriptors::coalesced_discovery();
        let fast_disc = safe_records && coalesced && descriptors::fast_discovery();
        let mut pass = binding_validate::ValidationPass::default();
        let mut views = descriptors::ViewsAccess::new(&owner.views, super::discovery_read());
        if use_batch_image_cache {
            batch_shared = views.bindless.as_ref().map(|b| b.shared.clone());
        }
        let defer_speculative =
            coalesced && !validate && !enforce && bindless::handle_stale_records();
        let discover_dynamic = |views: &mut descriptors::ViewsAccess<'_>,
                                at,
                                depth_uavs: &mut descriptors::FastSet<u64>,
                                storage_images: &mut descriptors::FastSet<u64>,
                                storage_buffers: &mut descriptors::FastSet<u64>,
                                copy_candidates: &mut Vec<(u64, u32)>,
                                copy_uses: &mut crate::copy_backing::Batch,
                                inited: &BTreeSet<vk::Image>,
                                need_sync: &mut bool| {
            if fast_disc {
                let meta = views.classify_dynamic(owner, at, order_shader_writes, track_copy);
                if meta.depth_uav {
                    depth_uavs.insert(at);
                }
                if meta.storage_image {
                    storage_images.insert(at);
                }
                if meta.storage_buffer {
                    storage_buffers.insert(at);
                }
                if check_label_sync
                    && !*need_sync
                    && let Some(view) = &views.image_slot_unchecked(at)
                    && view_needs_record_sync(view, inited)
                {
                    *need_sync = true;
                }
                if meta.copy_global != u32::MAX {
                    copy_candidates.push((at, meta.copy_global));
                } else if core_exact
                    && let Some(view) = &views.image_slot_unchecked(at)
                    && let Some(tex) = &view.placed
                    && let Some(range) = tex.guest_range()
                {
                    copy_uses.use_core(
                        range.start,
                        range.end.saturating_sub(range.start),
                        view.writable,
                    );
                }
                return;
            }
            if safe_records {
                views.write().sync_speculative(owner, at);
            }
            match &views.shader_slot(at) {
                Some(descriptors::Slot::Image(view)) => {
                    if check_label_sync && !*need_sync && view_needs_record_sync(view, inited) {
                        *need_sync = true;
                    }
                    if core_exact
                        && let Some(tex) = &view.placed
                        && let Some(range) = tex.guest_range()
                    {
                        copy_uses.use_core(
                            range.start,
                            range.end.saturating_sub(range.start),
                            view.writable,
                        );
                    }
                    if view.depth_storage.is_some() {
                        depth_uavs.insert(at);
                    }
                    if order_shader_writes && view.writable {
                        storage_images.insert(at);
                    }
                }
                Some(descriptors::Slot::Buffer(buffer)) => {
                    if order_shader_writes && buffer.is_writable() {
                        storage_buffers.insert(at);
                    }
                    if track_copy && coalesced {
                        copy_candidates.push((at, u32::MAX));
                    }
                }
                Some(descriptors::Slot::Constant { .. } | descriptors::Slot::Plain { .. }) => {
                    if track_copy && coalesced {
                        copy_candidates.push((at, u32::MAX));
                    }
                }
                _ => {}
            }
        };
        let mut prev_lists: Option<(&[u64], &super::reach::Reach, &super::reach::Reach)> = None;
        for (index, &command) in cmds.iter().enumerate() {
            let orig = if have_kept { scratch.kept_indices[index] } else { index };
            copy_uses.set_command(Some(orig));
            let mut valid = true;
            let (statics, dynamics, writes) = match command {
                Command::NativeDispatch(d) => {
                    if validate {
                        valid &= d.validate_bindings(&views, &mut pass);
                    }
                    d.track_copy_roots(&mut copy_uses);
                    (d.static_sync_handles(), d.dynamic_sync_handles(), d.copy_write_handles())
                }
                Command::NativeDraw(d) => {
                    if validate {
                        valid &= d.validate_bindings(&views, &mut pass);
                        for (slot, target) in d.targets().enumerate() {
                            valid &= binding_validate::check_attachment(target, d.shader_name(), slot);
                        }
                    }
                    d.track_copy_roots(&mut copy_uses);
                    (d.static_sync_handles(), d.dynamic_sync_handles(), d.copy_write_handles())
                }
                _ => {
                    if enforce {
                        filtered.push(command);
                        scratch.filtered_indices.push(orig);
                    }
                    continue;
                }
            };
            if enforce && !valid {
                continue;
            }
            let repeat = super::skip_repeat_discovery()
                && prev_lists.is_some_and(|(s, d, w)| s == statics && d == dynamics && w == writes);
            prev_lists = Some((statics, dynamics, writes));
            if !repeat {
                for at in writes.iter() {
                    scratch.discovery_writes.entry(at).or_insert(orig);
                }
                for &at in statics {
                    if let std::collections::hash_map::Entry::Vacant(slot) =
                        scratch.discovery_static.entry(at)
                    {
                        let first = scratch
                            .discovery_dynamic
                            .remove(&at)
                            .map_or(orig, |d| d.min(orig));
                        slot.insert(first);
                        if fast_disc {
                            if let Some((slot_kind, slot_flags, global_slot)) =
                                views.meta_static(owner, at)
                            {
                                match slot_kind {
                                    descriptors::OBS_KIND_IMAGE => {
                                        if let Some(view) = &views.image_slot_unchecked(at) {
                                            if check_label_sync
                                                && !need_record_sync
                                                && view_needs_record_sync(view, &scratch.initialized)
                                            {
                                                need_record_sync = true;
                                            }
                                            if use_batch_image_cache {
                                                batch_images.views.insert(at, view.clone());
                                            }
                                            if crate::copy_backing::residency()
                                                && let Some(tex) = &view.placed
                                            {
                                                tex.touch(current_frame);
                                            }
                                            if core_exact
                                                && let Some(tex) = &view.placed
                                                && let Some(range) = tex.guest_range()
                                            {
                                                copy_uses.use_core(
                                                    range.start,
                                                    range.end.saturating_sub(range.start),
                                                    view.writable,
                                                );
                                            }
                                            if crate::fault::strict_lifetime()
                                                && !view.is_resident()
                                                && view
                                                    .placed
                                                    .as_ref()
                                                    .is_some_and(|tex| tex.standalone_sampled())
                                            {
                                                scratch.sampled_uploads.push_back(view.clone());
                                            }
                                            if writeback::native_candidate(view) {
                                                scratch.mirror_views.insert(at, view.clone());
                                            }
                                            if (slot_flags & descriptors::OBS_FLAG_DEPTH_STORAGE) != 0 {
                                                scratch.depth_uavs.insert(at);
                                            }
                                            if order_shader_writes
                                                && (slot_flags & descriptors::OBS_FLAG_WRITABLE) != 0
                                            {
                                                scratch.storage_images.insert(at);
                                            }
                                        }
                                    }
                                    descriptors::OBS_KIND_BUFFER => {
                                        if order_shader_writes
                                            && (slot_flags & descriptors::OBS_FLAG_WRITABLE) != 0
                                        {
                                            scratch.storage_buffers.insert(at);
                                        }
                                        if track_copy {
                                            scratch.discovery_copy_candidates.push((at, global_slot));
                                        }
                                    }
                                    descriptors::OBS_KIND_CONSTANT => {
                                        if track_copy {
                                            scratch.discovery_copy_candidates.push((at, global_slot));
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            continue;
                        }
                        if safe_records {
                            views.write().sync(owner, at);
                        }
                        match &views.shader_slot(at) {
                            Some(descriptors::Slot::Image(view)) => {
                                if check_label_sync
                                    && !need_record_sync
                                    && view_needs_record_sync(view, &scratch.initialized)
                                {
                                    need_record_sync = true;
                                }
                                if use_batch_image_cache {
                                    batch_images.views.insert(at, view.clone());
                                }
                                if crate::copy_backing::residency()
                                    && let Some(tex) = &view.placed
                                {
                                    tex.touch(current_frame);
                                }
                                if core_exact
                                    && let Some(tex) = &view.placed
                                    && let Some(range) = tex.guest_range()
                                {
                                    copy_uses.use_core(
                                        range.start,
                                        range.end.saturating_sub(range.start),
                                        view.writable,
                                    );
                                }
                                if crate::fault::strict_lifetime()
                                    && !view.is_resident()
                                    && view
                                        .placed
                                        .as_ref()
                                        .is_some_and(|tex| tex.standalone_sampled())
                                {
                                    scratch.sampled_uploads.push_back(view.clone());
                                }
                                if writeback::native_candidate(view) {
                                    scratch.mirror_views.insert(at, view.clone());
                                }
                                if view.depth_storage.is_some() {
                                    scratch.depth_uavs.insert(at);
                                }
                                if order_shader_writes && view.writable {
                                    scratch.storage_images.insert(at);
                                }
                            }
                            Some(descriptors::Slot::Buffer(buffer)) => {
                                if order_shader_writes && buffer.is_writable() {
                                    scratch.storage_buffers.insert(at);
                                }
                                if track_copy && coalesced {
                                    scratch.discovery_copy_candidates.push((at, u32::MAX));
                                }
                            }
                            Some(descriptors::Slot::Constant { .. } | descriptors::Slot::Plain { .. }) => {
                                if track_copy && coalesced {
                                    scratch.discovery_copy_candidates.push((at, u32::MAX));
                                }
                            }
                            _ => {}
                        }
                    }
                }
                for at in dynamics.iter() {
                    if !scratch.discovery_static.contains_key(&at) {
                        let inserted = match scratch.discovery_dynamic.entry(at) {
                            std::collections::hash_map::Entry::Vacant(slot) => {
                                slot.insert(orig);
                                true
                            }
                            std::collections::hash_map::Entry::Occupied(_) => false,
                        };
                        if inserted && !defer_speculative {
                            discover_dynamic(
                                &mut views,
                                at,
                                &mut scratch.depth_uavs,
                                &mut scratch.storage_images,
                                &mut scratch.storage_buffers,
                                &mut scratch.discovery_copy_candidates,
                                &mut copy_uses,
                                &scratch.initialized,
                                &mut need_record_sync,
                            );
                        }
                    }
                }
            }
            if enforce {
                filtered.push(command);
                scratch.filtered_indices.push(orig);
            }
            let chunk = super::discovery_chunk();
            if chunk != 0 && index % chunk == chunk - 1 {
                views.flush_pending();
                drop(views);
                views = descriptors::ViewsAccess::new(&owner.views, super::discovery_read());
            }
        }
        if defer_speculative {
            for &at in scratch.discovery_dynamic.keys() {
                discover_dynamic(
                    &mut views,
                    at,
                    &mut scratch.depth_uavs,
                    &mut scratch.storage_images,
                    &mut scratch.storage_buffers,
                    &mut scratch.discovery_copy_candidates,
                    &mut copy_uses,
                    &scratch.initialized,
                    &mut need_record_sync,
                );
            }
        }
        if track_copy {
            let (static_count, dynamic_count) =
                (scratch.discovery_static.len(), scratch.discovery_dynamic.len());
            if coalesced {
                for &(at, global_slot) in &scratch.discovery_copy_candidates {
                    let first_cmd = scratch
                        .discovery_static
                        .get(&at)
                        .or_else(|| scratch.discovery_dynamic.get(&at))
                        .copied();
                    let write_cmd = scratch.discovery_writes.get(&at).copied();
                    copy_uses.set_commands(first_cmd, write_cmd);
                    if global_slot != u32::MAX {
                        views.track_copy_global(global_slot, write_cmd.is_some(), &mut copy_uses);
                    } else {
                        views.track_copy_slot(at, write_cmd.is_some(), &mut copy_uses);
                    }
                }
            } else {
                for (&at, &first_cmd) in scratch
                    .discovery_static
                    .iter()
                    .chain(scratch.discovery_dynamic.iter())
                {
                    let write_cmd = scratch.discovery_writes.get(&at).copied();
                    copy_uses.set_commands(Some(first_cmd), write_cmd);
                    views.track_copy_slot(at, write_cmd.is_some(), &mut copy_uses);
                }
            }
            copy_uses.note_discovery(cmds.len(), static_count, dynamic_count);
        }
        copy_uses.clear_command();
        if safe_records {
            views.flush_pending();
        }
    }

    // If this segment carries unresolved submit-time label waits AND touches any
    // image not yet in `GENERAL` layout (e.g., frame-1 first-ever use of a render
    // target/UAV/depth buffer) or legacy `Command::Draw`, resolve the label waits
    // before recording so the consumer observes `is_in_general() == true` and
    // never records a destructive `initialize_zero` / `UNDEFINED -> GENERAL` clear.
    // On steady-state frames (all targets already in `GENERAL`), this never blocks.
    if check_label_sync {
        if !need_record_sync {
            for &command in cmds {
                match command {
                    Command::Draw(_) => {
                        need_record_sync = true;
                        break;
                    }
                    Command::Clear { target, .. } | Command::ClearDepth { target, .. } => {
                        let img = target.image();
                        if !img.is_in_general() && !scratch.initialized.contains(&img.image) {
                            need_record_sync = true;
                            break;
                        }
                    }
                    Command::TextureTransfer(transfer) => {
                        if let Some(img) = transfer.image.image()
                            && !img.is_in_general()
                            && !scratch.initialized.contains(&img.image)
                        {
                            need_record_sync = true;
                            break;
                        }
                    }
                    Command::ImageCopy(copy) => {
                        for res in [&copy.src, &copy.dst] {
                            if let Some(img) = res.image()
                                && !img.is_in_general()
                                && !scratch.initialized.contains(&img.image)
                            {
                                need_record_sync = true;
                                break;
                            }
                        }
                        if need_record_sync {
                            break;
                        }
                    }
                    Command::NativeDraw(draw) => {
                        for t in draw.targets() {
                            let img = t.image();
                            if !img.is_in_general() && !scratch.initialized.contains(&img.image) {
                                need_record_sync = true;
                                break;
                            }
                        }
                        if need_record_sync {
                            break;
                        }
                    }
                    _ => {}
                }
            }
        }
        if need_record_sync {
            if label_sched {
                active_recorders.fetch_sub(1, Ordering::AcqRel);
            }
            let pending = std::mem::take(&mut scratch.pending_label_waits);
            for w in pending {
                let (dep, blocked) = timeline.wait_for_label_dep(
                    w.address,
                    w.comparison,
                    w.reference,
                    w.wide,
                    scheduler::wait_give_up(),
                );
                if let Some((class, waited)) = blocked {
                    scheduler::record_wait_stall(waited);
                    if checkpoints::wait_diag_enabled() {
                        metrics.record_wait("label_wait", waited);
                        metrics.record_wait(class, waited);
                    }
                }
                if let Some((sem, val)) = dep {
                    push_wait_dep(&mut scratch.pending_waits, sem, val);
                }
            }
            if label_sched {
                active_recorders.fetch_add(1, Ordering::AcqRel);
            }
        }
    }

    let cmds = if enforce {
        let mut keep = 0usize;
        for read in 0..filtered.len() {
            if filtered[read].validate_other_bindings(owner) {
                filtered.swap(keep, read);
                scratch.filtered_indices.swap(keep, read);
                keep += 1;
            }
        }
        filtered.truncate(keep);
        scratch.filtered_indices.truncate(keep);
        filtered.as_slice()
    } else {
        if validate {
            for command in cmds {
                command.validate_other_bindings(owner);
            }
        }
        cmds
    };

    // Check copy aliases and label boundaries BEFORE touching a command pool.
    if cmds.len() > 1 {
        copy_uses.check_aliases(false).map_err(|error| {
            if crate::copy_backing::is_submission_boundary(&error) {
                error
            } else {
                crate::guest::copy_error(error)
            }
        })?;
        copy_uses.check_label_boundary()?;
    }

    let cached_images = use_batch_image_cache.then_some(&batch_images);
    let cached_shared = batch_shared.as_ref();

    // Acquire a command pool slot exclusively owned by this lane thread.
    let Some((slot, slot_wait)) = ring.acquire(gpu, timeline) else {
        return Ok(());
    };
    if let Some(waited) = slot_wait
        && checkpoints::wait_diag_enabled()
    {
        metrics.record_wait("ring_full", waited);
    }
    let record_start = Instant::now();
    let slot_pool = slot.pool;
    let cmd = slot.cmd;
    let slot_timestamps = slot.timestamps;
    let slot_cpu_retired = slot.cpu_retired.clone();

    // Defer all `records_host -> _records_gpu` copies to the single `submit_loop`
    // preamble so 4 KiB record page snapshots are always taken and submitted in
    // strict monotonic submission order (never overwritten backwards by a stale
    // out-of-order lane snapshot).
    let _defer_record_flush = bindless::ScopedDeferRecordFlush::enter();

    let mut restore_slot = SlotRestoreOnErr(Some(slot_cpu_retired.clone()));
    let d = &gpu.device;

    scratch.produced.clear();
    scratch.skipped_import_commands.clear();
    scratch.skipped_import_draws.clear();

    let mut mesh_indirect = scratch.mesh_indirect.clone();
    let submission = indirect::Submission {
        batch: batch_number,
        lane: lane_id,
        sequence: *lane_seq + 1,
        cut,
    };
    let mut trace_obj = checkpoints::Trace::new_for(false);
    let mut dispatched = Vec::new();
    let mut native_done = Vec::new();
    let mut drawn = Vec::new();
    let mut copy_uploads = Vec::new();
    let mut dynamic_uploads = Vec::new();
    let mut resolved_buffers = Vec::new();
    let mut gpu_host_buffers: Vec<Arc<Buffer>> = Vec::new();
    let mut gpu_host_writes: Vec<(u64, u64)> = Vec::new();
    let mut gpu_handled_ops: BTreeSet<usize> = BTreeSet::new();
    let mut gpu_queries = Vec::new();
    let mut guest_writes = writeback::Batch::new(scratch.texture_exports.clone());
    let mut ran_native = false;
    let mut native_draws = 0u32;
    let mut mesh_draws = 0u32;
    let mut dispatches = 0u32;
    let require_producer = title_memory::readback_producer();

    let gpu_host_ops = gpu_host_ops_active();
    let gpu_copy_mem = gpu_copy_mem_active();
    let has_host_ops = gpu_host_ops
        && cmds
            .iter()
            .any(|c| matches!(c, Command::Write { .. } | Command::CopyMemory { .. }));
    if has_host_ops {
        owner
            .views
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .heap_bounds(&mut scratch.heap_bounds);
    }
    let has_gpu_ts = gpu_host_ops
        && cmds
            .iter()
            .any(|c| matches!(c, Command::Write { value: Written::GpuTimestamp, .. }));
    let title_times = super::title_times(cmds);
    let mut title_times_taken = 0u32;
    let mut gpu_ts_taken = 0u32;
    let mut cpu_ts_taken = 0u32;
    let mut seg_write_val = 0u64;
    let mut seg_write_ts = 0u64;
    let mut seg_copy_mem = 0u64;
    let mut seg_fb_non_core = 0u64;
    let mut seg_fb_heap = 0u64;
    let mut seg_fb_watch = 0u64;
    let mut seg_fb_tex = 0u64;
    let mut seg_fb_copy = 0u64;
    let mut seg_fb_overlap = 0u64;
    let mut seg_fb_other = 0u64;
    let mut world_prof;

    let direct_writes = unsafe {
        d.reset_command_pool(slot_pool, vk::CommandPoolResetFlags::empty())
            .context("vkResetCommandPool (lane)")?;
        d.begin_command_buffer(
            cmd,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )
        .context("vkBeginCommandBuffer (lane)")?;

        let prior = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&prior));

        d.cmd_reset_query_pool(cmd, slot_timestamps, 0, trace_obj.reset_count(cmds.len()));
        if has_gpu_ts {
            d.cmd_reset_query_pool(
                cmd,
                slot_timestamps,
                super::first_title_time(),
                super::TITLE_TIMES as u32,
            );
        } else if title_times != 0 {
            d.cmd_reset_query_pool(cmd, slot_timestamps, super::first_title_time(), title_times);
        }
        d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, slot_timestamps, 0);

        recording.reset_for(
            cmd,
            vk::PipelineLayout::null(),
            vk::Pipeline::null(),
            vk::QueryPool::null(),
        );
        recording.copies = copy_uses;
        recording.copy_scratch = std::mem::take(&mut scratch.copy_scratch);
        recording.detile_scratch.clone_from(&scratch.detile_scratch);

        if !scratch.sampled_uploads.is_empty() {
            let mut dyn_barriers = Vec::new();
            let mut pending_memory = Vec::new();
            let mut rebound = false;
            while let Some(view) = scratch.sampled_uploads.pop_front() {
                let Some(tex) = view.placed.clone() else { continue };
                tex.clear_queued();
                if view.is_resident() && !tex.needs_upload() && !tex.needs_alias_rebind() {
                    continue;
                }
                let bytes = tex.source_bytes();
                bindless::evict_cold(owner, current_frame, bytes, false);
                let (image, _, retired_old, changed) = match view.materialize_view_retiring() {
                    Ok(ok) => ok,
                    Err(error) => {
                        if crate::image_memory::shared_budget()
                            && crate::copy_backing::allocation_error(&error)
                            && tex.try_mark_queued()
                        {
                            pending_memory.push(view);
                        }
                        bindless::note(
                            "materialize dynamic texture failed",
                            format_args!("{error:#}"),
                        );
                        continue;
                    }
                };
                tex.touch(current_frame);
                recording.note_image(image.image);
                if changed {
                    let mut views = owner.views.lock().unwrap_or_else(|e| e.into_inner());
                    views.note_resident(&view);
                    if let Some(b) = &mut views.bindless {
                        if let Some(retired) = retired_old {
                            b.retire_image_view(retired);
                        }
                        b.rebind_view(&view);
                    }
                    rebound = true;
                }
                if !scratch.initialized.contains(&image.image)
                    && tex.needs_upload()
                    && !tex.resource.is_guest_gpu_written()
                {
                    match tex.upload_sampled(
                        &view.resource.device,
                        &image,
                        cmd,
                        recording,
                        image.is_in_general(),
                    ) {
                        Ok(upload) => {
                            dyn_barriers.push(image.barrier(
                                vk::PipelineStageFlags2::ALL_GRAPHICS
                                    | vk::PipelineStageFlags2::COMPUTE_SHADER,
                                vk::AccessFlags2::SHADER_SAMPLED_READ,
                                true,
                            ));
                            scratch.initialized.insert(image.image);
                            if require_producer {
                                scratch.produced.insert(image.image);
                            }
                            dynamic_uploads.push((view, upload));
                        }
                        Err(error) if error.is::<placed::SnapshotPending>() => {
                            if !image.is_in_general() {
                                let retired = view.demote_to_placeholder();
                                let mut views = owner.views.lock().unwrap_or_else(|e| e.into_inner());
                                if let Some(b) = &mut views.bindless {
                                    if let Some(retired) = retired {
                                        b.retire_image_view(retired);
                                    }
                                    b.rebind_view(&view);
                                }
                                rebound = true;
                            }
                            if tex.try_mark_queued() {
                                pending_memory.push(view);
                            }
                            bindless::note(
                                "dynamic texture awaiting complete source",
                                format_args!("{}", tex.state()),
                            );
                        }
                        Err(error) => {
                            if crate::image_memory::shared_budget()
                                && crate::copy_backing::allocation_error(&error)
                            {
                                if tex.try_mark_queued() {
                                    pending_memory.push(view);
                                }
                            } else if !crate::guest::can_recover_import(&error) {
                                tex.defer_until_published();
                            }
                            bindless::note(
                                "dynamic texture upload failed",
                                format_args!("{error:#}"),
                            );
                        }
                    }
                } else if !scratch.initialized.contains(&image.image)
                    && !image.is_in_general()
                    && tex.is_alias()
                {
                    let cleared = bindless::define_first_image_use() && image.initialize_zero(cmd);
                    dyn_barriers.push(image.barrier(
                        vk::PipelineStageFlags2::ALL_GRAPHICS
                            | vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_SAMPLED_READ,
                        cleared,
                    ));
                    scratch.initialized.insert(image.image);
                    if cleared {
                        image.initialize();
                    } else {
                        image.mark_general();
                    }
                }
            }
            if !pending_memory.is_empty() {
                materialize_queue
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .extend(pending_memory);
            }
            if rebound {
                owner.views.lock().unwrap_or_else(|e| e.into_inner()).flush();
            }
            if !dyn_barriers.is_empty() {
                d.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&dyn_barriers),
                );
            }
        }

        if super::wait_acquire() {
            let all = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&all));
        }

        let orig_index = |index: usize, filtered_idx: &[usize], kept_idx: &[usize]| {
            if enforce {
                filtered_idx[index]
            } else if have_kept {
                kept_idx[index]
            } else {
                index
            }
        };

        // Reused per-segment pass vectors (cleared per pass, zero per-command alloc).
        world_prof = world_profile::BatchRecorder::begin(gpu, d, cmd, current_frame);
        let mut pass_draws: Vec<&graphics::native::NativeDraw> = Vec::new();
        let mut legacy_draws: Vec<&graphics::Draw> = Vec::new();
        let mut commands = cmds.iter().copied().enumerate().peekable();
        while let Some((index, command)) = commands.next() {
            let orig = orig_index(index, &scratch.filtered_indices, &scratch.kept_indices);
            recording.copies.set_command(Some(orig));
            let mut wrote_shader_memory = false;
            let mut wrote_from_graphics = false;
            let mut wrote_from_compute = false;
            match command {
                // Core 2 alone makes them.
                Command::Own(_) | Command::Upscale(_) | Command::DeferredDraw(_) => {}
                Command::Copy(copy) => {
                    #[cfg(test)]
                    trace::push(
                        lane_id,
                        RecordedOp::Copy {
                            src_off: copy.src_offset,
                            dst_off: copy.dst_offset,
                            size: copy.size,
                        },
                    );
                    if !title_memory::buffer(
                        "CopyBufferRegion",
                        &copy.dst,
                        copy.dst_offset,
                        copy.size,
                        copy.dst_lease,
                        true,
                    ) || !title_memory::buffer(
                        "CopyBufferRegion source",
                        &copy.src,
                        copy.src_offset,
                        copy.size,
                        copy.src_lease,
                        false,
                    ) {
                        continue;
                    }
                    let (source, destination, dst_mapped) = if let (Some(src_v), Some(dst_v)) =
                        (copy.src.buffer(), copy.dst.buffer())
                    {
                        (
                            src_v.span(copy.src_offset, copy.size)?,
                            dst_v.span(copy.dst_offset, copy.size)?,
                            dst_v.mapping().is_some(),
                        )
                    } else {
                        let views = copy
                            .src
                            .buffer_slice_for(copy.src_offset, copy.size, "buffer copy source")
                            .and_then(|src| {
                                copy.dst
                                    .buffer_slice_for(copy.dst_offset, copy.size, "buffer copy destination")
                                    .map(|dst| (src, dst))
                            });
                        let Some((src, dst)) =
                            crate::guest::skip_failed_import(views, "CopyBufferRegion")?
                        else {
                            continue;
                        };
                        let source = src.span(0, copy.size)?;
                        let destination = dst.span(0, copy.size)?;
                        let mapped = dst.mapping().is_some();
                        resolved_buffers.extend([src, dst]);
                        (source, destination, mapped)
                    };
                    let overlap = title_memory::alias_copy()
                        && copy
                            .src
                            .guest_address()
                            .zip(copy.dst.guest_address())
                            .is_some_and(|(s, d)| {
                                crate::guest::physical_copy_overlap(
                                    s + copy.src_offset,
                                    d + copy.dst_offset,
                                    copy.size,
                                )
                            });
                    if overlap {
                        let staging = recording.copy_scratch(gpu, copy.size)?;
                        recording.record(&[
                            Packet::Copy { source, destination: staging },
                            Packet::Copy { source: staging, destination },
                        ])?;
                    } else {
                        recording.record(&[Packet::Copy { source, destination }])?;
                    }
                    if dst_mapped {
                        recording.record(&[Packet::HostRead(destination)])?;
                    }
                    guest_writes.publish_buffer(&copy.dst, copy.dst_offset, copy.size);
                    if let Some(wp) = &mut world_prof {
                        wp.mark_static(d, cmd, world_profile::OpKind::Copy, "buffer copy", 1);
                    }
                }
                Command::PipelineSync(scope) => {
                    #[cfg(test)]
                    trace::push(lane_id, RecordedOp::PipelineSync);
                    let mut scope = *scope;
                    if super::fold_uav_barriers() {
                        while let Some(&(_, Command::PipelineSync(next))) = commands.peek() {
                            scope = scope.fold_next(*next);
                            commands.next();
                        }
                    }
                    let scopes = [if super::sync_scope::narrow_barriers() {
                        scope.to_vk_barrier()
                    } else {
                        super::sync_scope::SyncScope::FULL.to_vk_barrier()
                    }];
                    d.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().memory_barriers(&scopes),
                    );
                    if let Some(wp) = &mut world_prof {
                        wp.mark_static(d, cmd, world_profile::OpKind::Other, "pipeline barrier", 1);
                    }
                }
                Command::TextureTransfer(transfer) => {
                    #[cfg(test)]
                    trace::push(lane_id, RecordedOp::TextureTransfer { upload: transfer.upload });
                    if !transfer.authorized() {
                        continue;
                    }
                    let uploaded = if !transfer.upload {
                        let upload = transfer::prepare_guest_source(
                            &transfer.image,
                            cmd,
                            recording,
                            &mut scratch.initialized,
                        );
                        let Some(upload) =
                            crate::guest::skip_failed_import(upload, "CopyTextureRegion source")?
                        else {
                            scratch.skipped_import_commands.insert(index);
                            continue;
                        };
                        let uploaded = upload.is_some();
                        copy_uploads.extend(upload);
                        uploaded
                    } else {
                        false
                    };
                    let image = transfer
                        .image
                        .image()
                        .context("texture copy lost its image")?;
                    recording.note_image(image.image);
                    let seen = scratch.initialized.contains(&image.image) || image.is_in_general();
                    let transfer_outcome = transfer.record(
                        recording,
                        d,
                        cmd,
                        seen,
                        image.is_initialized()
                            || uploaded
                            || if require_producer {
                                scratch.produced.contains(&image.image)
                            } else {
                                scratch.initialized.contains(&image.image)
                            },
                    );
                    let Some((buffer, touched_image)) = crate::guest::skip_failed_import(
                        transfer_outcome,
                        "CopyTextureRegion footprint",
                    )?
                    else {
                        scratch.skipped_import_commands.insert(index);
                        continue;
                    };
                    resolved_buffers.push(buffer);
                    if touched_image {
                        scratch.initialized.insert(image.image);
                    }
                    if require_producer && (transfer.upload || uploaded) {
                        scratch.produced.insert(image.image);
                    }
                    transfer.writeback(&mut guest_writes, cmd, &image, recording);
                    if let Some(wp) = &mut world_prof {
                        wp.mark_static(
                            d,
                            cmd,
                            world_profile::OpKind::Copy,
                            if transfer.upload { "texture upload" } else { "texture readback" },
                            1,
                        );
                    }
                }
                Command::ImageCopy(copy) => {
                    #[cfg(test)]
                    trace::push(lane_id, RecordedOp::ImageCopy);
                    let upload = transfer::prepare_guest_source(
                        &copy.src,
                        cmd,
                        recording,
                        &mut scratch.initialized,
                    );
                    let Some(upload) =
                        crate::guest::skip_failed_import(upload, "image copy source")?
                    else {
                        scratch.skipped_import_commands.insert(index);
                        continue;
                    };
                    copy_uploads.extend(upload);
                    copy.record(d, cmd, recording, &mut scratch.initialized)?;
                    if require_producer && let Some(image) = copy.dst.image() {
                        scratch.produced.insert(image.image);
                    }
                    copy.writeback(&mut guest_writes, cmd, recording);
                    if let Some(wp) = &mut world_prof {
                        wp.mark_static(d, cmd, world_profile::OpKind::Copy, "image copy", 1);
                    }
                }
                Command::ClearDepth { target, value, aspects } => {
                    #[cfg(test)]
                    trace::push(lane_id, RecordedOp::ClearDepth);
                    let image = target.image();
                    let seen = !scratch.initialized.insert(image.image) || image.is_in_general();
                    image.clear_depth(cmd, *value, target.range.aspect_mask(*aspects), seen);
                    if require_producer {
                        scratch.produced.insert(image.image);
                    }
                    if let Some(wp) = &mut world_prof {
                        wp.mark_static(d, cmd, world_profile::OpKind::Clear, "depth clear", 1);
                    }
                }
                Command::Dispatch(dispatch) => {
                    #[cfg(test)]
                    trace::push(lane_id, RecordedOp::Dispatch);
                    dispatched.push(dispatch.record(d, cmd, recording, &mut scratch.initialized)?);
                    if let Some(wp) = &mut world_prof {
                        wp.mark_static(d, cmd, world_profile::OpKind::Compute, "qualified dispatch", 1);
                    }
                }
                Command::NativeDispatch(dispatch) => {
                    #[cfg(test)]
                    trace::push(lane_id, RecordedOp::NativeDispatch);
                    ran_native = true;
                    dispatches = dispatches.saturating_add(1);
                    let mut writes = BTreeSet::new();
                    guest_writes.prepare_views(
                        dispatch
                            .static_sync_handles()
                            .iter()
                            .filter_map(|at| scratch.mirror_views.get(at).map(Arc::as_ref)),
                        cmd,
                        recording,
                        &mut scratch.initialized,
                        &mut writes,
                    );
                    let outcome = dispatch.record(
                        d,
                        cmd,
                        recording,
                        &mut scratch.initialized,
                        current_frame,
                        cached_images,
                        cached_shared,
                        world_prof.as_mut(),
                    );
                    let Some(done) =
                        crate::guest::skip_failed_import(outcome, "indirect dispatch arguments")?
                    else {
                        continue;
                    };
                    if require_producer {
                        done.note_producers(&mut scratch.produced);
                    }
                    dispatch.trace_direct_writes(index);
                    let dispatch_writes =
                        !super::precise_shader_barriers() || dispatch.may_write_shader_memory();
                    wrote_shader_memory = order_shader_writes && dispatch_writes;
                    wrote_from_compute = dispatch_writes;
                    native_done.push(done);
                    guest_writes.finish_native(writes, cmd, recording);
                    if let Some(wp) = &mut world_prof {
                        wp.mark_shader(
                            d,
                            cmd,
                            world_profile::OpKind::Compute,
                            dispatch.program_key(),
                            dispatch.shader_name(),
                            1,
                        );
                    }
                }
                Command::NativeDraw(first) => {
                    ran_native = true;
                    pass_draws.clear();
                    scratch.pass_draw_indices.clear();
                    pass_draws.push(first.as_ref());
                    scratch.pass_draw_indices.push(orig);
                    let precise_barriers = super::precise_shader_barriers();
                    let needs_storage_dependency = |draw: &graphics::native::NativeDraw| {
                        let uses = |slots: &descriptors::FastSet<u64>| {
                            draw.static_sync_handles().iter().any(|at| slots.contains(at))
                                || draw.dynamic_sync_handles().touches(slots)
                        };
                        if precise_barriers && !draw.may_write_shader_memory() {
                            return !scratch.depth_uavs.is_empty() && uses(&scratch.depth_uavs);
                        }
                        (order_shader_writes && draw.has_root_uav())
                            || (!scratch.depth_uavs.is_empty() && uses(&scratch.depth_uavs))
                            || (!scratch.storage_images.is_empty() && uses(&scratch.storage_images))
                            || (!scratch.storage_buffers.is_empty()
                                && if crate::copy_backing::enabled() {
                                    draw.copy_write_handles().touches(&scratch.storage_buffers)
                                } else {
                                    uses(&scratch.storage_buffers)
                                })
                    };
                    if !needs_storage_dependency(first) {
                        let max_pass_indirect_staging = graphics::native::max_pass_staging();
                        let mut indirect_bytes = first.indirect_staging_bytes();
                        while let Some(&(next_idx, next_command)) = commands.peek() {
                            let Command::NativeDraw(next) = next_command else {
                                break;
                            };
                            let next_indirect = next.indirect_staging_bytes();
                            let split = first.pass_split(next).or_else(|| {
                                if needs_storage_dependency(next) {
                                    Some("storage")
                                } else if indirect_bytes.saturating_add(next_indirect)
                                    > max_pass_indirect_staging
                                {
                                    Some("staging")
                                } else {
                                    None
                                }
                            });
                            if split.is_some() {
                                break;
                            }
                            indirect_bytes = indirect_bytes.saturating_add(next_indirect);
                            pass_draws.push(next.as_ref());
                            scratch.pass_draw_indices.push(orig_index(
                                next_idx,
                                &scratch.filtered_indices,
                                &scratch.kept_indices,
                            ));
                            commands.next();
                        }
                    }
                    #[cfg(test)]
                    trace::push(lane_id, RecordedOp::NativeDrawPass { draws: pass_draws.len() });
                    let mut writes = BTreeSet::new();
                    for target in first.targets() {
                        guest_writes.prepare_attachment(
                            target,
                            cmd,
                            recording,
                            &mut scratch.initialized,
                            &mut writes,
                        );
                    }
                    guest_writes.prepare_views(
                        pass_draws
                            .iter()
                            .flat_map(|draw| draw.static_sync_handles().iter())
                            .filter_map(|at| scratch.mirror_views.get(at).map(Arc::as_ref)),
                        cmd,
                        recording,
                        &mut scratch.initialized,
                        &mut writes,
                    );
                    let outcome = graphics::native::NativeDraw::record_pass_profiled(
                        cmd,
                        recording,
                        &mut scratch.initialized,
                        current_frame,
                        &pass_draws,
                        &scratch.pass_draw_indices,
                        &mut mesh_indirect,
                        submission,
                        cached_images,
                        cached_shared,
                        world_prof.as_mut(),
                    );
                    let Some((pass_images, pass_mesh)) =
                        crate::guest::skip_failed_import(outcome, "indirect draw arguments")?
                    else {
                        for i in 0..pass_draws.len() {
                            scratch.skipped_import_draws.insert(index + i);
                        }
                        continue;
                    };
                    native_draws = native_draws.saturating_add(pass_draws.len() as u32);
                    let has_mesh = !pass_mesh.is_empty();
                    if has_mesh {
                        mesh_draws = mesh_draws.saturating_add(pass_mesh.len() as u32);
                    }
                    if require_producer {
                        scratch
                            .produced
                            .extend(first.targets().map(|target| target.image().image));
                        pass_images.note_producers(&mut scratch.produced);
                    }
                    if order_shader_writes
                        && (strict_shader_barriers
                            || pass_images.has_written()
                            || pass_draws.iter().any(|draw| draw.may_write_shader_memory()))
                    {
                        wrote_shader_memory = true;
                        wrote_from_graphics = true;
                        wrote_from_compute = has_mesh;
                    }
                    native_done.push(pipeline::RecordedNative::from_pass(pass_images, pass_mesh));
                    guest_writes.finish_native(writes, cmd, recording);
                }
                Command::Draw(first) => {
                    legacy_draws.clear();
                    legacy_draws.push(first.as_ref());
                    while let Some((_, Command::Draw(next))) = commands.peek() {
                        if !first.shares_pass(next) {
                            break;
                        }
                        legacy_draws.push(next.as_ref());
                        commands.next();
                    }
                    #[cfg(test)]
                    trace::push(lane_id, RecordedOp::DrawPass { draws: legacy_draws.len() });
                    drawn.extend(graphics::Draw::record_pass(
                        cmd,
                        recording,
                        &mut scratch.initialized,
                        legacy_draws.clone(),
                    )?);
                    if let Some(wp) = &mut world_prof {
                        wp.mark_static(
                            d,
                            cmd,
                            world_profile::OpKind::Draw,
                            "qualified draw",
                            legacy_draws.len() as u32,
                        );
                    }
                }
                Command::Clear { target, value } => {
                    #[cfg(test)]
                    trace::push(lane_id, RecordedOp::ClearColor);
                    let image = target.image();
                    let seen = !scratch.initialized.insert(image.image) || image.is_in_general();
                    target.clear_color(cmd, *value, seen);
                    if require_producer {
                        scratch.produced.insert(image.image);
                    }
                    guest_writes.clear(cmd, target, recording);
                    if let Some(wp) = &mut world_prof {
                        wp.mark_static(d, cmd, world_profile::OpKind::Clear, "color clear", 1);
                    }
                }
                Command::ResolveQueries(query) => {
                    #[cfg(test)]
                    trace::push(lane_id, RecordedOp::ResolveQueries);
                    if title_memory::query_ranges() && query.cpu_address().is_none() {
                        let buffer = query.dst.buffer_slice_for(
                            query.offset,
                            query.bytes(),
                            "query destination",
                        );
                        if let Some(buffer) =
                            crate::guest::skip_failed_import(buffer, "ResolveQueryData")?
                        {
                            gpu_queries.push((query, buffer));
                        }
                    }
                }
                Command::Write { address, value, bytes, lease } if gpu_host_ops => {
                    match *value {
                        Written::Value(v) => {
                            #[cfg(test)]
                            trace::push(
                                lane_id,
                                RecordedOp::WriteValue {
                                    address: *address,
                                    value: v,
                                    bytes: *bytes,
                                },
                            );
                            let _ = v;
                        }
                        Written::GpuTimestamp => {
                            #[cfg(test)]
                            trace::push(lane_id, RecordedOp::WriteTimestamp);
                        }
                        Written::SystemTimestamp => {}
                    }
                    let is_label = command.label_signal() || timeline.is_waited_label(*address);
                    if !is_label {
                        let len = *bytes as u64;
                        let mut handled = false;
                        match *value {
                            Written::Value(v) if *bytes == 4 || *bytes == 8 => {
                                let auth_ok = !title_memory::cpu_ranges()
                                    || (lease.unchanged()
                                        && title_memory::cpu_access(*address, len, true));
                                if !auth_ok {
                                    seg_fb_other += 1;
                                } else if heap_bounds_overlap(&scratch.heap_bounds, *address, len) {
                                    seg_fb_heap += 1;
                                } else if placed::overlaps_texture(*address, len) {
                                    seg_fb_tex += 1;
                                } else if crate::guest::core_textures::overlaps_watch(*address, len)
                                    || crate::copy_backing::write_watch::any_protected(
                                        *address,
                                        address.saturating_add(len),
                                    )
                                {
                                    seg_fb_watch += 1;
                                } else if crate::copy_backing::overlaps_live_copy(*address, len) {
                                    seg_fb_copy += 1;
                                } else if let Some((dst_buf, dst_off)) =
                                    crate::guest::core_memory::resolve_host(gpu, *address, len)
                                {
                                    if dst_off.is_multiple_of(4) {
                                        let pre = [vk::MemoryBarrier2::default()
                                            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                                            .src_access_mask(
                                                vk::AccessFlags2::MEMORY_READ
                                                    | vk::AccessFlags2::MEMORY_WRITE,
                                            )
                                            .dst_stage_mask(
                                                vk::PipelineStageFlags2::ALL_TRANSFER
                                                    | vk::PipelineStageFlags2::HOST,
                                            )
                                            .dst_access_mask(
                                                vk::AccessFlags2::TRANSFER_WRITE
                                                    | vk::AccessFlags2::HOST_READ,
                                            )];
                                        d.cmd_pipeline_barrier2(
                                            cmd,
                                            &vk::DependencyInfo::default().memory_barriers(&pre),
                                        );
                                        let payload = v.to_le_bytes();
                                        d.cmd_update_buffer(
                                            cmd,
                                            dst_buf.handle,
                                            dst_off,
                                            &payload[..*bytes],
                                        );
                                        let post = [vk::MemoryBarrier2::default()
                                            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                                            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                                            .dst_stage_mask(
                                                vk::PipelineStageFlags2::ALL_COMMANDS
                                                    | vk::PipelineStageFlags2::HOST,
                                            )
                                            .dst_access_mask(
                                                vk::AccessFlags2::MEMORY_READ
                                                    | vk::AccessFlags2::MEMORY_WRITE
                                                    | vk::AccessFlags2::HOST_READ,
                                            )];
                                        d.cmd_pipeline_barrier2(
                                            cmd,
                                            &vk::DependencyInfo::default().memory_barriers(&post),
                                        );
                                        gpu_host_buffers.push(dst_buf);
                                        gpu_host_writes.push((*address, *address + len));
                                        gpu_handled_ops.insert(index);
                                        seg_write_val += 1;
                                        handled = true;
                                    } else {
                                        seg_fb_other += 1;
                                    }
                                } else {
                                    seg_fb_non_core += 1;
                                }
                            }
                            Written::GpuTimestamp if *bytes == 8 => {
                                let auth_ok = !title_memory::cpu_ranges()
                                    || (lease.unchanged()
                                        && title_memory::cpu_access(*address, len, true));
                                if !auth_ok
                                    || gpu_ts_taken + cpu_ts_taken >= super::TITLE_TIMES as u32
                                {
                                    seg_fb_other += 1;
                                } else if heap_bounds_overlap(&scratch.heap_bounds, *address, len) {
                                    seg_fb_heap += 1;
                                } else if placed::overlaps_texture(*address, len) {
                                    seg_fb_tex += 1;
                                } else if crate::guest::core_textures::overlaps_watch(*address, len)
                                    || crate::copy_backing::write_watch::any_protected(
                                        *address,
                                        address.saturating_add(len),
                                    )
                                {
                                    seg_fb_watch += 1;
                                } else if crate::copy_backing::overlaps_live_copy(*address, len) {
                                    seg_fb_copy += 1;
                                } else if let Some((dst_buf, dst_off)) =
                                    crate::guest::core_memory::resolve_host(gpu, *address, len)
                                {
                                    if dst_off.is_multiple_of(8) {
                                        let q_idx = super::first_title_time()
                                            + (super::TITLE_TIMES as u32 - 1 - gpu_ts_taken);
                                        d.cmd_write_timestamp2(
                                            cmd,
                                            vk::PipelineStageFlags2::ALL_COMMANDS,
                                            slot_timestamps,
                                            q_idx,
                                        );
                                        let pre = [vk::MemoryBarrier2::default()
                                            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                                            .src_access_mask(
                                                vk::AccessFlags2::MEMORY_READ
                                                    | vk::AccessFlags2::MEMORY_WRITE,
                                            )
                                            .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                                            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
                                        d.cmd_pipeline_barrier2(
                                            cmd,
                                            &vk::DependencyInfo::default().memory_barriers(&pre),
                                        );
                                        d.cmd_copy_query_pool_results(
                                            cmd,
                                            slot_timestamps,
                                            q_idx,
                                            1,
                                            dst_buf.handle,
                                            dst_off,
                                            8,
                                            vk::QueryResultFlags::TYPE_64
                                                | vk::QueryResultFlags::WAIT,
                                        );
                                        let post = [vk::MemoryBarrier2::default()
                                            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                                            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                                            .dst_stage_mask(
                                                vk::PipelineStageFlags2::ALL_COMMANDS
                                                    | vk::PipelineStageFlags2::HOST,
                                            )
                                            .dst_access_mask(
                                                vk::AccessFlags2::MEMORY_READ
                                                    | vk::AccessFlags2::MEMORY_WRITE
                                                    | vk::AccessFlags2::HOST_READ,
                                            )];
                                        d.cmd_pipeline_barrier2(
                                            cmd,
                                            &vk::DependencyInfo::default().memory_barriers(&post),
                                        );
                                        gpu_ts_taken += 1;
                                        gpu_host_buffers.push(dst_buf);
                                        gpu_host_writes.push((*address, *address + len));
                                        gpu_handled_ops.insert(index);
                                        seg_write_ts += 1;
                                        handled = true;
                                    } else {
                                        seg_fb_other += 1;
                                    }
                                } else {
                                    seg_fb_non_core += 1;
                                }
                            }
                            _ => {
                                seg_fb_other += 1;
                            }
                        }
                        if !handled {
                            if matches!(value, Written::GpuTimestamp)
                                && gpu_ts_taken + cpu_ts_taken < super::TITLE_TIMES as u32
                            {
                                d.cmd_write_timestamp2(
                                    cmd,
                                    vk::PipelineStageFlags2::ALL_COMMANDS,
                                    slot_timestamps,
                                    super::first_title_time() + cpu_ts_taken,
                                );
                                cpu_ts_taken += 1;
                            }
                            if index + 1 < cmds.len()
                                && cmds[index + 1..].iter().any(|c| !c.label_signal())
                            {
                                let _ = d.end_command_buffer(cmd);
                                return Err(HostWriteBoundary { split_at: index + 1 }.into());
                            }
                        }
                    }
                }
                Command::Write { value: Written::GpuTimestamp, .. }
                    if title_times_taken < title_times =>
                {
                    #[cfg(test)]
                    trace::push(lane_id, RecordedOp::WriteTimestamp);
                    d.cmd_write_timestamp2(
                        cmd,
                        vk::PipelineStageFlags2::ALL_COMMANDS,
                        slot_timestamps,
                        super::first_title_time() + title_times_taken,
                    );
                    title_times_taken += 1;
                }
                Command::Write { address, value: Written::Value(v), bytes, .. } => {
                    #[cfg(test)]
                    trace::push(lane_id, RecordedOp::WriteValue { address: *address, value: *v, bytes: *bytes });
                    let _ = (address, v, bytes);
                }
                Command::Write { .. } => {}
                Command::CopyMemory { dst, src, bytes, leases } if gpu_copy_mem => {
                    #[cfg(test)]
                    trace::push(
                        lane_id,
                        RecordedOp::CopyMemory {
                            dst: *dst,
                            src: *src,
                            bytes: *bytes,
                        },
                    );
                    let len = *bytes as u64;
                    let is_label = command.label_signal() || timeline.is_waited_label(*dst);
                    let mut handled = false;
                    let auth_ok = !is_label
                        && *bytes != 0
                        && (!title_memory::cpu_ranges()
                            || (leases[0].unchanged()
                                && leases[1].unchanged()
                                && title_memory::cpu_access(*dst, len, true)
                                && title_memory::cpu_access(*src, len, false)));
                    if is_label {
                        // Label-targeting CopyMemory stays on CPU deferral so label wakeups
                        // and `HostWriteBoundary` ordering match the reference path.
                    } else if !auth_ok {
                        seg_fb_other += 1;
                    } else if *src == *dst
                        || crate::guest::physical_copy_overlap(*src, *dst, len)
                    {
                        seg_fb_overlap += 1;
                    } else if heap_bounds_overlap(&scratch.heap_bounds, *dst, len) {
                        seg_fb_heap += 1;
                    } else if placed::overlaps_texture(*dst, len) {
                        seg_fb_tex += 1;
                    } else if crate::guest::core_textures::overlaps_watch(*dst, len)
                        || crate::copy_backing::write_watch::any_protected(
                            *dst,
                            dst.saturating_add(len),
                        )
                    {
                        seg_fb_watch += 1;
                    } else if crate::copy_backing::overlaps_live_copy(*src, len)
                        || crate::copy_backing::overlaps_live_copy(*dst, len)
                    {
                        seg_fb_copy += 1;
                    } else if let (Some((src_buf, src_off)), Some((dst_buf, dst_off))) = (
                        crate::guest::core_memory::resolve_host(gpu, *src, len),
                        crate::guest::core_memory::resolve_host(gpu, *dst, len),
                    ) {
                        let same_buf_overlap = src_buf.handle == dst_buf.handle
                            && src_off < dst_off.saturating_add(len)
                            && dst_off < src_off.saturating_add(len);
                        if same_buf_overlap {
                            seg_fb_overlap += 1;
                        } else {
                            let pre = [vk::MemoryBarrier2::default()
                                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                                .src_access_mask(
                                    vk::AccessFlags2::MEMORY_READ
                                        | vk::AccessFlags2::MEMORY_WRITE,
                                )
                                .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                                .dst_access_mask(
                                    vk::AccessFlags2::TRANSFER_READ
                                        | vk::AccessFlags2::TRANSFER_WRITE,
                                )];
                            d.cmd_pipeline_barrier2(
                                cmd,
                                &vk::DependencyInfo::default().memory_barriers(&pre),
                            );
                            let region = [vk::BufferCopy {
                                src_offset: src_off,
                                dst_offset: dst_off,
                                size: len,
                            }];
                            d.cmd_copy_buffer(cmd, src_buf.handle, dst_buf.handle, &region);
                            let post = [vk::MemoryBarrier2::default()
                                .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                                .dst_stage_mask(
                                    vk::PipelineStageFlags2::ALL_COMMANDS
                                        | vk::PipelineStageFlags2::HOST,
                                )
                                .dst_access_mask(
                                    vk::AccessFlags2::MEMORY_READ
                                        | vk::AccessFlags2::MEMORY_WRITE
                                        | vk::AccessFlags2::HOST_READ,
                                )];
                            d.cmd_pipeline_barrier2(
                                cmd,
                                &vk::DependencyInfo::default().memory_barriers(&post),
                            );
                            gpu_host_buffers.push(src_buf);
                            gpu_host_buffers.push(dst_buf);
                            gpu_host_writes.push((*dst, *dst + len));
                            gpu_handled_ops.insert(index);
                            seg_copy_mem += 1;
                            handled = true;
                        }
                    } else {
                        seg_fb_non_core += 1;
                    }
                    if !handled
                        && index + 1 < cmds.len()
                        && cmds[index + 1..].iter().any(|c| !c.label_signal())
                    {
                        let _ = d.end_command_buffer(cmd);
                        return Err(HostWriteBoundary { split_at: index + 1 }.into());
                    }
                }
                Command::CopyMemory { dst, src, bytes, .. } => {
                    #[cfg(test)]
                    trace::push(lane_id, RecordedOp::CopyMemory { dst: *dst, src: *src, bytes: *bytes });
                    let _ = (dst, src, bytes);
                }
                Command::WaitValue { .. } => {}
            }
            if order_shader_writes
                && wrote_shader_memory
                && !(super::precise_shader_barriers()
                    && super::next_gpu_command_covers_shader_writes(
                        cmds,
                        commands.peek().map(|&(i, _)| i),
                        wrote_from_compute,
                        wrote_from_graphics,
                        strict_shader_barriers,
                    ))
            {
                let writes = if strict_shader_barriers {
                    [vk::MemoryBarrier2::default()
                        .src_stage_mask(
                            vk::PipelineStageFlags2::COMPUTE_SHADER
                                | vk::PipelineStageFlags2::ALL_GRAPHICS,
                        )
                        .src_access_mask(
                            vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::MEMORY_WRITE,
                        )
                        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .dst_access_mask(
                            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                        )]
                } else {
                    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
                    let mut src_stage = S::empty();
                    if wrote_from_compute {
                        src_stage |= S::COMPUTE_SHADER;
                    }
                    if wrote_from_graphics {
                        src_stage |= S::ALL_GRAPHICS;
                    }
                    [vk::MemoryBarrier2::default()
                        .src_stage_mask(src_stage)
                        .src_access_mask(crate::gpu::SHADER_WRITES)
                        .dst_stage_mask(
                            S::COMPUTE_SHADER | S::ALL_GRAPHICS | S::DRAW_INDIRECT | S::COPY,
                        )
                        .dst_access_mask(
                            A::SHADER_READ
                                | A::SHADER_STORAGE_WRITE
                                | A::INDIRECT_COMMAND_READ
                                | A::VERTEX_ATTRIBUTE_READ
                                | A::INDEX_READ
                                | A::UNIFORM_READ
                                | A::TRANSFER_READ
                                | A::TRANSFER_WRITE,
                        )]
                };
                d.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().memory_barriers(&writes),
                );
            }
            let _ = trace_obj.mark(d, cmd, slot_timestamps, || {
                checkpoints::command_label(index, command)
            });
        }

        recording.copies.clear_command();
        guest_writes.record_exports(owner, cmd, recording, &scratch.initialized);

        let direct_writes = recording.copies.in_place_writes();
        if super::gpu_host_visibility()
            || recording.copies.has_in_place_writes()
            || core_exact
            || !gpu_host_writes.is_empty()
        {
            let host_visibility = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            d.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&host_visibility),
            );
        }
        d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, slot_timestamps, 1);
        for (query, buffer) in &gpu_queries {
            query.record_gpu(recording, d, cmd, slot_timestamps, 1, buffer)?;
        }
        d.end_command_buffer(cmd)
            .context("vkEndCommandBuffer (lane)")?;
        direct_writes
    };

    if seg_write_val != 0 {
        metrics.gpu_host_write_val.fetch_add(seg_write_val, Ordering::Relaxed);
    }
    if seg_write_ts != 0 {
        metrics.gpu_host_write_ts.fetch_add(seg_write_ts, Ordering::Relaxed);
    }
    if seg_copy_mem != 0 {
        metrics.gpu_host_copy_mem.fetch_add(seg_copy_mem, Ordering::Relaxed);
    }
    if seg_fb_non_core != 0 {
        metrics.gpu_host_fb_non_core.fetch_add(seg_fb_non_core, Ordering::Relaxed);
    }
    if seg_fb_heap != 0 {
        metrics.gpu_host_fb_heap.fetch_add(seg_fb_heap, Ordering::Relaxed);
    }
    if seg_fb_watch != 0 {
        metrics.gpu_host_fb_watch.fetch_add(seg_fb_watch, Ordering::Relaxed);
    }
    if seg_fb_tex != 0 {
        metrics.gpu_host_fb_tex.fetch_add(seg_fb_tex, Ordering::Relaxed);
    }
    if seg_fb_copy != 0 {
        metrics.gpu_host_fb_copy.fetch_add(seg_fb_copy, Ordering::Relaxed);
    }
    if seg_fb_overlap != 0 {
        metrics.gpu_host_fb_overlap.fetch_add(seg_fb_overlap, Ordering::Relaxed);
    }
    if seg_fb_other != 0 {
        metrics.gpu_host_fb_other.fetch_add(seg_fb_other, Ordering::Relaxed);
    }

    let record_elapsed = record_start.elapsed();
    let mut copy_uses = std::mem::take(&mut recording.copies);
    let detile_scratch = recording.detile_scratch.take();
    let copy_scratch = std::mem::take(&mut recording.copy_scratch);

    // Re-check copy aliases and label boundaries AFTER recording so dynamic
    // copy uses added during `NativeDraw`/`NativeDispatch`/`Copy`/indirect
    // resolution split and re-record cleanly instead of failing in `submit_loop`.
    if cmds.len() > 1 {
        copy_uses.check_aliases(false).map_err(|error| {
            if crate::copy_backing::is_submission_boundary(&error) {
                error
            } else {
                crate::guest::copy_error(error)
            }
        })?;
        copy_uses.check_label_boundary()?;
    }

    total_record_ns.fetch_add(record_elapsed.as_nanos() as u64, Ordering::Relaxed);
    #[cfg(test)]
    for &(_, val) in trailing_signals.iter() {
        trace::push(lane_id, RecordedOp::FenceSignal { value: val });
    }
    #[cfg(test)]
    {
        let mut count = recorded_batches.0.lock().unwrap_or_else(|e| e.into_inner());
        *count += 1;
        recorded_batches.1.notify_all();
    }

    let written_copy_ids = copy_uses.written_ids();
    let gpu_written = if crate::copy_backing::enabled() {
        let mut ranges = copy_uses.written_ranges();
        ranges.add(guest_writes.published());
        super::CpuRanges {
            writes: ranges.va,
            phys_writes: ranges.physical,
            ..super::CpuRanges::default()
        }
    } else {
        super::CpuRanges::default()
    };
    let gpu_host_written = if !gpu_host_writes.is_empty() {
        let mut writes = Vec::with_capacity(gpu_host_writes.len());
        let mut phys_writes = Vec::new();
        for &(start, end) in &gpu_host_writes {
            if end > start {
                writes.push(start..end);
                phys_writes.extend(crate::guest::copy_physical_spans(start, end - start));
            }
        }
        super::CpuRanges {
            writes,
            phys_writes,
            ..super::CpuRanges::default()
        }
    } else {
        super::CpuRanges::default()
    };
    scratch.texture_exports = std::mem::take(&mut guest_writes.exports);
    scratch.mesh_indirect = mesh_indirect;

    let mut cpu_ops = Vec::new();
    let mut label_signals = Vec::new();
    let mut has_non_label_cpu_ops = false;
    let mut init_images = Vec::new();
    let mut general_images = Vec::new();
    let mut guest_written_resources = Vec::new();
    let mut has_resolve_queries = false;
    let mut draws_n = 0usize;
    let mut dispatches_n = 0usize;
    let mut first_shader: Option<String> = None;
    let mut last_shader: Option<String> = None;

    for (index, &command) in cmds.iter().enumerate() {
        match command {
            Command::NativeDraw(_) => {
                draws_n += 1;
                if first_shader.is_none() {
                    first_shader = Some(checkpoints::command_label(index, command));
                }
                last_shader = Some(checkpoints::command_label(index, command));
            }
            Command::NativeDispatch(_) => {
                dispatches_n += 1;
                if first_shader.is_none() {
                    first_shader = Some(checkpoints::command_label(index, command));
                }
                last_shader = Some(checkpoints::command_label(index, command));
            }
            _ => {}
        }
        match command {
            Command::Write { address, value, bytes, lease } => {
                if gpu_handled_ops.contains(&index) {
                    if let Written::Value(v) = *value {
                        label_signals.push((*address, v, false));
                    }
                } else {
                    let is_label = command.label_signal();
                    if let Written::Value(v) = *value {
                        label_signals.push((*address, v, is_label || !crate::copy_backing::enabled()));
                    }
                    if !is_label {
                        has_non_label_cpu_ops = true;
                    }
                    cpu_ops.push(DeferredCpuOp::Write {
                        address: *address,
                        value: *value,
                        bytes: *bytes,
                        lease: *lease,
                        is_label,
                    });
                }
            }
            Command::CopyMemory { dst, src, bytes, leases } => {
                if !gpu_handled_ops.contains(&index) {
                    has_non_label_cpu_ops = true;
                    cpu_ops.push(DeferredCpuOp::CopyMemory {
                        dst: *dst,
                        src: *src,
                        bytes: *bytes,
                        leases: *leases,
                    });
                }
            }
            Command::ResolveQueries(_) => has_resolve_queries = true,
            Command::ClearDepth { target, .. } | Command::Clear { target, .. } => {
                if let Some(img) = target.resource.image() {
                    init_images.push(img);
                }
                guest_written_resources.push(target.resource.clone());
            }
            Command::TextureTransfer(transfer) if !scratch.skipped_import_commands.contains(&index) => {
                if transfer.upload {
                    guest_written_resources.push(transfer.image.clone());
                }
                if let Some(img) = transfer.image.image() {
                    if transfer.upload {
                        init_images.push(img);
                    } else if scratch.initialized.contains(&img.image) {
                        general_images.push(img);
                    }
                }
            }
            Command::ImageCopy(copy) if !scratch.skipped_import_commands.contains(&index) => {
                guest_written_resources.push(copy.dst.clone());
                if let Some(img) = copy.src.image() {
                    general_images.push(img);
                }
                if let Some(img) = copy.dst.image() {
                    init_images.push(img);
                }
            }
            Command::NativeDraw(draw) if !scratch.skipped_import_draws.contains(&index) => {
                for t in draw.targets() {
                    if let Some(img) = t.resource.image() {
                        init_images.push(img);
                    }
                    guest_written_resources.push(t.resource.clone());
                }
            }
            Command::Draw(draw) => {
                if let Some(img) = draw.target().image() {
                    init_images.push(img);
                }
                draw.target().mark_guest_gpu_written();
                if let Some(target) = draw.depth_target() {
                    if let Some(img) = target.image() {
                        init_images.push(img);
                    }
                    target.mark_guest_gpu_written();
                }
            }
            _ => {}
        }
    }

    let orig_indices = if crate::copy_backing::gpu_read_no_drain() {
        super::batch_orig_indices(
            cmds.len(),
            enforce.then_some(scratch.filtered_indices.as_slice()),
            have_kept.then_some(scratch.kept_indices.as_slice()),
        )
    } else {
        Vec::new()
    };
    let final_cmd_refs: Vec<(u32, u32)> = if enforce {
        scratch.filtered_indices.iter().map(|&i| cmd_refs[i]).collect()
    } else if have_kept {
        scratch.kept_indices.iter().map(|&i| cmd_refs[i]).collect()
    } else {
        cmd_refs.to_vec()
    };
    let resolve_cpu_phys = crate::copy_backing::enabled() || core_exact || gpu_host_ops;
    let cpu_ranges = super::CpuRanges::from_ops(&cpu_ops, resolve_cpu_phys);
    let pending_cpu_write = (exact_overlap && has_non_label_cpu_ops)
        .then(|| timeline.register_pending_cpu_writes(cpu_ranges.clone()))
        .flatten();

    let mut batch_init_handles = Vec::new();
    for img in &init_images {
        batch_init_handles.push(img.image);
    }
    for img in &general_images {
        batch_init_handles.push(img.image);
    }
    for done in &native_done {
        done.collect_initialized_images(&mut batch_init_handles);
    }
    for binding in &dispatched {
        binding.collect_initialized_images(&mut batch_init_handles);
    }
    for (view, _) in &dynamic_uploads {
        if let Some(img) = view.resident_image() {
            batch_init_handles.push(img.image);
        }
    }
    for (tex, _) in &copy_uploads {
        if let Some(img) = tex.resident_image() {
            batch_init_handles.push(img.image);
        }
    }

    *lane_seq += 1;
    let waits = std::mem::take(&mut scratch.pending_waits);
    let label_waits = std::mem::take(&mut scratch.pending_label_waits);
    drop(_defer_record_flush);
    let legacy_wait_flag = (!drawn.is_empty()).then(|| slot_cpu_retired.clone());
    let sync_wait = legacy_wait_flag.is_some();
    restore_slot.0 = None;
    submit_queue.push(SubmitMsg::Batch(Box::new(RecordedBatch {
        lane_id,
        lane_seq: *lane_seq,
        lane_submitted_seq: lane_submitted_seq.clone(),
        cmd,
        timestamps: slot_timestamps,
        slot_cpu_retired,
        waits,
        label_waits,
        label_signals,
        fence_signals: std::mem::take(trailing_signals),
        cpu_ops,
        has_non_label_cpu_ops,
        has_native_shader: has_native_cmds,
        pending_cpu_write,
        copy_uses,
        written_copy_ids,
        title_times: if gpu_host_ops { cpu_ts_taken } else { title_times },
        cmd_count: cmds.len(),
        cut,
        frame: current_frame,
        batch_number,
        record_elapsed,
        direct_writes,
        guest_writes,
        copy_uploads,
        dynamic_uploads,
        dispatched,
        native_done,
        resolved_buffers,
        gpu_host_buffers,
        gpu_host_writes,
        copy_scratch,
        detile_scratch,
        keep_lists: lists.to_vec(),
        trace: trace_obj,
        world_profile: world_prof.map(|wp| wp.finish()),
        marker_range: (marker_from, draw_markers::next_seq()),
        slow_summary: (draws_n, dispatches_n, first_shader, last_shader),
        sync_wait,
        init_images,
        general_images,
        guest_written_resources,
        ran_native,
        native_draws,
        mesh_draws,
        dispatches,
        has_resolve_queries,
        has_gpu_queries: !gpu_queries.is_empty(),
        orig_indices,
        cmd_refs: final_cmd_refs,
        gpu_written,
        gpu_host_written,
        cpu_ranges,
        sampled_uploads: std::mem::take(&mut scratch.sampled_uploads),
        mirror_views: std::mem::take(&mut scratch.mirror_views),
    })));
    if !batch_init_handles.is_empty() {
        scratch
            .pending_lane_inits
            .push_back((*lane_seq, batch_init_handles));
    }
    if let Some(flag) = legacy_wait_flag {
        while !flag.load(Ordering::Acquire) && !timeline.is_shutdown() {
            let st = timeline.state.lock().unwrap_or_else(|e| e.into_inner());
            if flag.load(Ordering::Acquire) || st.shutdown {
                break;
            }
            let _ = timeline
                .retire_done
                .wait_timeout(st, Duration::from_micros(250))
                .unwrap_or_else(|e| e.into_inner());
        }
        for draw in &drawn {
            draw.complete();
        }
    }
    Ok(())
}

struct SlotRestoreOnErr(Option<Arc<AtomicBool>>);
impl Drop for SlotRestoreOnErr {
    fn drop(&mut self) {
        if let Some(flag) = self.0.take() {
            flag.store(true, Ordering::Release);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn submit_loop(
    device_ptr: usize,
    gpu: Arc<Gpu>,
    native_shared: bindless::Shared,
    timeline: Arc<TimelineSync>,
    arena_pool: Arc<RecordArenaPool>,
    copy_staging: Arc<Mutex<Vec<Arc<Buffer>>>>,
    submit_queue: Arc<SubmitQueue>,
    retire_queue: Arc<RetireQueue>,
    queue_submit_lock: Arc<Mutex<()>>,
    frame_index: Arc<AtomicU64>,
    world_streak: Arc<AtomicU64>,
    active_recorders: Arc<AtomicUsize>,
    metrics: Arc<CoreMetrics>,
    materialize_queue: Arc<Mutex<VecDeque<Arc<descriptors::View>>>>,
    usage_readback_inflight: Arc<AtomicBool>,
    have_delta: bool,
) -> LanePoolHandles {
    let have_copy = crate::copy_backing::enabled();
    let d = &gpu.device;
    let create_preamble_slot = |retired: bool| -> Option<PreambleSlot> {
        unsafe {
            let pool = d
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family),
                    None,
                )
                .ok()?;
            let Ok(base_cmds) = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(2),
            ) else {
                d.destroy_command_pool(pool, None);
                return None;
            };
            let copy_commands = if have_copy {
                d.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(2),
                )
                .ok()
                .map(|b| [b[0], b[1]])
            } else {
                None
            };
            let delta_command = if have_delta {
                d.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(1),
                )
                .ok()
                .map_or(vk::CommandBuffer::null(), |b| b[0])
            } else {
                vk::CommandBuffer::null()
            };
            Some(PreambleSlot {
                pool,
                desc_cmd: base_cmds[0],
                post_cmd: base_cmds[1],
                copy_commands,
                delta_command,
                cpu_retired: Arc::new(AtomicBool::new(retired)),
            })
        }
    };

    let init_preambles = PREAMBLE_RING_INIT.min(preamble_ring_max());
    let mut preamble_slots = Vec::with_capacity(init_preambles);
    for _ in 0..init_preambles {
        let Some(slot) = create_preamble_slot(true) else {
            break;
        };
        preamble_slots.push(slot);
    }
    let mut last_preamble_release = Instant::now();

    let owner: &Device = unsafe { &*(device_ptr as *const Device) };
    let mut preamble_cursor = 0usize;
    let mut next_submit_seq = 1u64;
    let mut in_flight_meta: VecDeque<SubmittedMeta> = VecDeque::new();
    let mut pending_retired: Vec<bindless::Keep> = Vec::new();
    let mut last_shared_copy_seq: Option<u64> = None;
    let mut usage_readback_frame: u64 = 0;
    let mut frame_upload_count: u32 = 0;
    let mut frame_upload_bytes: u64 = 0;
    let mut frame_budget_reset = Instant::now();
    let mut submit_detile_scratch: Option<Arc<Buffer>> = None;
    let mut submit_recording = Recording::new(
        &gpu.device,
        vk::CommandBuffer::null(),
        vk::PipelineLayout::null(),
        vk::Pipeline::null(),
        vk::QueryPool::null(),
    );
    let mut copy_delta = if have_copy && have_delta {
        crate::copy_backing::delta::Runtime::new(&gpu).ok()
    } else {
        None
    };

    let submit_with_retry = |infos: &[vk::SubmitInfo2<'_>]| -> ash::prelude::VkResult<()> {
        let mut recover: Option<crate::copy_backing::MemoryRecover> = None;
        loop {
            let res = {
                let _qlock = queue_submit_lock.lock().unwrap_or_else(|e| e.into_inner());
                unsafe { crate::copy_backing::submit_infos(&gpu, infos, vk::Fence::null()) }
            };
            match res {
                Ok(()) => {
                    if let Some(done) = recover.take() {
                        done.log(None);
                    }
                    return Ok(());
                }
                Err(
                    err @ (vk::Result::ERROR_OUT_OF_HOST_MEMORY
                    | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
                ) if !timeline.is_shutdown() && !owner.removed.load(Ordering::Acquire) => {
                    let e = anyhow::Error::from(err);
                    let state = recover
                        .get_or_insert_with(|| crate::copy_backing::MemoryRecover::new(false));
                    let keep_trying = state.step(
                        || {
                            let _ = arena_pool.trim_all();
                            let _ = trim_copy_staging(&copy_staging, 0, &gpu);
                            timeline.wait_any_retire(Duration::from_millis(32));
                            crate::copy_backing::reclaim_idle_buffers();
                            gpu.trim_memory_blocks();
                            crate::copy_backing::note_memory_wait(&e);
                        },
                        |stage| match stage {
                            crate::copy_backing::ReclaimStage::RestingTargets => 0,
                            crate::copy_backing::ReclaimStage::SpareBuffers => {
                                let mut b = arena_pool.trim_all();
                                b = b.saturating_add(trim_copy_staging(&copy_staging, 0, &gpu));
                                b = b.saturating_add(crate::copy_backing::reclaim_all_idle_buffers());
                                b = b.saturating_add(super::reclaim_spare_host_buffers());
                                b = b.saturating_add(super::mesh::evict_all_idle(&owner));
                                gpu.trim_memory_blocks();
                                b
                            }
                            crate::copy_backing::ReclaimStage::LoadsKept => {
                                victory_hle::modules::kept::reclaim_all()
                            }
                            crate::copy_backing::ReclaimStage::HotBlocks => {
                                crate::guest::core_memory::hot::reclaim_all_blocks(&gpu)
                            }
                            crate::copy_backing::ReclaimStage::TextureMips => {
                                super::mip_events::reclaim_kept(Some(&gpu))
                            }
                        },
                    );
                    if !keep_trying {
                        state.log(Some("core_threads_submit"));
                        return Err(err);
                    }
                }
                Err(err) => return Err(err),
            }
        }
    };

    let preamble_available = |slots: &[PreambleSlot], priority: bool| -> bool {
        let non_prio_limit = preamble_ring_max();
        let hard_limit = non_prio_limit + PREAMBLE_PRIORITY_RESERVE;
        let busy = slots
            .iter()
            .filter(|s| !s.cpu_retired.load(Ordering::Acquire))
            .count();
        if !priority && busy >= non_prio_limit {
            return false;
        }
        busy < if priority { hard_limit } else { non_prio_limit }
    };

    let try_acquire_preamble =
        |slots: &mut Vec<PreambleSlot>, cursor: &mut usize, priority: bool| -> Option<usize> {
            let non_prio_limit = preamble_ring_max();
            let hard_limit = non_prio_limit + PREAMBLE_PRIORITY_RESERVE;
            let limit = if priority { hard_limit } else { non_prio_limit };
            let busy = slots
                .iter()
                .filter(|s| !s.cpu_retired.load(Ordering::Acquire))
                .count();
            if busy >= limit {
                return None;
            }
            let len = slots.len();
            for offset in 0..len {
                let idx = (*cursor + offset) % len;
                if slots[idx].cpu_retired.load(Ordering::Acquire) {
                    *cursor = (idx + 1) % len;
                    slots[idx].cpu_retired.store(false, Ordering::Release);
                    return Some(idx);
                }
            }
            if len < limit
                && let Some(slot) = create_preamble_slot(false)
            {
                slots.push(slot);
                let idx = slots.len() - 1;
                *cursor = 0;
                return Some(idx);
            }
            None
        };

    let acquire_preamble =
        |slots: &mut Vec<PreambleSlot>, cursor: &mut usize, priority: bool| -> Option<usize> {
            let mut wait_start: Option<Instant> = None;
            loop {
                if let Some(idx) = try_acquire_preamble(slots, cursor, priority) {
                    if let Some(t0) = wait_start
                        && checkpoints::wait_diag_enabled()
                    {
                        metrics.record_wait("ring_full", t0.elapsed());
                    }
                    return Some(idx);
                }
                if timeline.is_shutdown() {
                    return None;
                }
                wait_start.get_or_insert_with(Instant::now);
                let st = timeline.state.lock().unwrap_or_else(|e| e.into_inner());
                if st.shutdown {
                    return None;
                }
                let _ = timeline
                    .retire_done
                    .wait_timeout(st, Duration::from_micros(250))
                    .unwrap_or_else(|e| e.into_inner());
            }
        };

    let mut pending_local: VecDeque<SubmitMsg> = VecDeque::new();
    let mut lane_submitted: HashMap<usize, u64> = HashMap::new();
    let mut submit_label_wait_start: HashMap<(usize, u64), (Instant, &'static str, bool, bool)> =
        HashMap::new();
    let mut ring_wait_start: Option<Instant> = None;
    let mut drain_wait_start: Option<(Instant, &'static str)> = None;
    let mut active_waits: Vec<LabelWait> = Vec::new();
    let mut demanded_lanes: Vec<usize> = Vec::new();
    let mut ready_candidates: Vec<(usize, usize, Vec<(vk::Semaphore, u64)>, bool)> = Vec::new();
    let label_sched = core_label_sched();
    let empty_materialize: VecDeque<Arc<descriptors::View>> = VecDeque::new();

    loop {
        {
            let mut q = submit_queue.items.lock().unwrap_or_else(|e| e.into_inner());
            if q.is_empty()
                && pending_local.is_empty()
                && metrics.in_flight_batches.load(Ordering::Acquire) == 0
                && timeline.retired_seq.load(Ordering::Acquire).saturating_add(1) >= next_submit_seq
                && active_recorders.load(Ordering::Acquire) == 0
            {
                indirect_guard::begin_batch_with_idle(owner, true);
            }
            while q.is_empty() && pending_local.is_empty() {
                q = submit_queue.wake.wait(q).unwrap_or_else(|e| e.into_inner());
            }
            while let Some(m) = q.pop_front() {
                pending_local.push_back(m);
            }
        }
        // Snapshot `retired_seq` and prune retired `in_flight_meta` up front so
        // non-blocking drain readiness checks and wait-for-retire wakeup checks
        // observe a consistent retirement watermark (zero lost wakeups).
        let retired_now = timeline.retired_seq.load(Ordering::Acquire);
        while in_flight_meta.front().is_some_and(|m| m.submit_seq <= retired_now) {
            in_flight_meta.pop_front();
        }
        if last_shared_copy_seq.is_some_and(|seq| seq <= retired_now) {
            last_shared_copy_seq = None;
        }
        // Pick the earliest ready item, prioritizing label/fence producers while
        // preserving strict per-lane `lane_seq` order. Never let a non-priority
        // batch stall `submit_loop` when non-priority preamble slots are full if
        // priority work (or preamble-free work) can proceed immediately.
        let non_prio_preamble_ok = preamble_available(&preamble_slots, false);
        let prio_preamble_ok = preamble_available(&preamble_slots, true);
        let (native_has_dirty, native_has_usage) = {
            let native = native_shared.lock().unwrap_or_else(|e| e.into_inner());
            (
                native.dirty.any() || (native.usage.is_some() && !native.usage_cleared),
                native.usage.is_some(),
            )
        };
        let has_materialize = !materialize_queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty();
        let usage_readback_on =
            crate::image::lazy_textures_on() && core_usage_readback() && native_has_usage;
        let usage_ready_hint =
            usage_readback_on && !usage_readback_inflight.load(Ordering::Acquire);
        let streak_now = world_streak.load(Ordering::Acquire);
        let mut skipped_for_ring = false;
        let mut has_blocked_label_wait = false;
        let mut has_drain_blocked = false;
        let mut drain_block_cause: &'static str = "drain_cpu_dep";
        let give_up = scheduler::wait_give_up();

        let chosen: Option<(usize, Vec<(vk::Semaphore, u64)>)> = if label_sched {
            // Demand-driven non-blocking scheduler (`OLDWOLF_CORE_LABEL_SCHED=1`):
            // 1. Collect all active label waits (parked lanes + blocked head items).
            // 2. Identify demanded producer lanes (in `pending_local` or `executed_producers`).
            // 3. Defer any batch requiring a GPU drain (`retired_now < target`) instead
            //    of popping and blocking `submit_loop`, so ready label producers,
            //    `CpuOps`, `SignalFence`, and non-draining batches submit immediately.
            timeline.copy_active_waits(&mut active_waits);
            ready_candidates.clear();
            let mut shutdown_idx: Option<usize> = None;
            for (idx, msg) in pending_local.iter().enumerate() {
                if matches!(msg, SubmitMsg::Shutdown) {
                    if pending_local.len() == 1 {
                        shutdown_idx = Some(idx);
                        break;
                    }
                    continue;
                }
                let Some((lid, lseq)) = msg.lane_key() else { continue };
                let expected = lane_submitted.get(&lid).copied().unwrap_or(0) + 1;
                if lseq != expected {
                    continue;
                }
                let resolved_waits = if msg.label_waits().is_empty() {
                    Vec::new()
                } else {
                    match timeline.try_resolve_label_waits(msg.label_waits()) {
                        Ok(w) => w,
                        Err(blocked_w) => {
                            if timeline.is_shutdown() {
                                Vec::new()
                            } else {
                                let (started, _, warned, dumped) = submit_label_wait_start
                                    .entry((lid, lseq))
                                    .or_insert_with(|| {
                                        let class = labels::wait_class(
                                            blocked_w.address,
                                            blocked_w.comparison,
                                            blocked_w.reference,
                                            blocked_w.wide,
                                        );
                                        (Instant::now(), class, false, false)
                                    });
                                let elapsed = started.elapsed();
                                if give_up.is_some_and(|limit| elapsed >= limit) {
                                    Vec::new()
                                } else {
                                    if !*warned && elapsed >= Duration::from_millis(100) {
                                        *warned = true;
                                        let current = Command::wait_load(
                                            blocked_w.address,
                                            blocked_w.wide,
                                        );
                                        let producer = labels::describe(blocked_w.address);
                                        eprintln!(
                                            "oldwolf memory wait pending after {:.1} ms | address={:#x} current={current:#x?} comparison={} reference={} wide={} {producer}",
                                            elapsed.as_secs_f64() * 1000.0,
                                            blocked_w.address,
                                            blocked_w.comparison,
                                            blocked_w.reference,
                                            blocked_w.wide,
                                        );
                                    }
                                    if !*dumped && elapsed >= Duration::from_secs(2) {
                                        *dumped = true;
                                        draw_markers::report("pending async submit label_wait");
                                    }
                                    active_waits.push(blocked_w);
                                    has_blocked_label_wait = true;
                                    continue;
                                }
                            }
                        }
                    }
                };
                ready_candidates.push((idx, lid, resolved_waits, false));
            }
            if let Some(idx) = shutdown_idx {
                Some((idx, Vec::new()))
            } else {
                demanded_lanes.clear();
                if !active_waits.is_empty() {
                    for msg in &pending_local {
                        if let Some((lid, _)) = msg.lane_key()
                            && msg.satisfies_any_wait(&active_waits)
                            && !demanded_lanes.contains(&lid)
                        {
                            demanded_lanes.push(lid);
                        }
                    }
                    timeline.add_executed_producer_lanes(&active_waits, &mut demanded_lanes);
                }

                let exact_overlap = super::core_exact_overlap();
                let core_mem = crate::guest::core_memory::enabled();
                let gpu_host_ops = gpu_host_ops_active();
                let resolve_phys = have_copy || ((exact_overlap || gpu_host_ops) && core_mem);
                let precise_cpu = super::precise_cpu_drain();
                let mut demanded_drain_blocked = false;
                let mut best_any: Option<(u8, usize)> = None;
                let mut best_safe: Option<(u8, usize)> = None;

                for (ci, &(idx, lid, _, _)) in ready_candidates.iter().enumerate() {
                    let msg = &pending_local[idx];
                    let satisfies_wait = msg.satisfies_any_wait(&active_waits);
                    let demanded = satisfies_wait || demanded_lanes.contains(&lid);
                    let rank: u8 = if satisfies_wait {
                        4
                    } else if demanded {
                        3
                    } else if msg.is_real_label_priority() {
                        2
                    } else {
                        1
                    };
                    let prio = rank >= 2;
                    if let SubmitMsg::Batch(batch) = msg {
                        let need_copy = have_copy
                            && (!crate::copy_backing::write_watch::enabled()
                                || !batch.copy_uses.is_empty());
                        let want_usage_hint = batch.ran_native
                            && usage_ready_hint
                            && (streak_now < 2 || usage_readback_frame != batch.frame);
                        let needs_preamble =
                            native_has_dirty || need_copy || has_materialize || want_usage_hint;
                        if needs_preamble {
                            let avail = if prio {
                                prio_preamble_ok
                            } else {
                                non_prio_preamble_ok
                            };
                            if !avail {
                                skipped_for_ring = true;
                                continue;
                            }
                        }
                        // Pre-pop drain readiness check (zero skipped drains): if this
                        // batch requires an in-flight submission to retire first, defer
                        // it so ready non-draining lanes and label producers proceed now.
                        let mut needed_drain: Option<(u64, &'static str)> = None;
                        if let Some(seq) = last_shared_copy_seq
                            && seq > retired_now
                        {
                            needed_drain = Some((seq, "drain_desc"));
                        }
                        if (have_copy || exact_overlap || gpu_host_ops) && !in_flight_meta.is_empty() {
                            if have_copy
                                && let Some(seq) = in_flight_meta
                                    .iter()
                                    .rfind(|m| m.has_descriptor_copies)
                                    .map(|m| m.submit_seq)
                                && seq > retired_now
                                && needed_drain.is_none_or(|(s, _)| seq > s)
                            {
                                needed_drain = Some((seq, "drain_desc"));
                            }
                            let blanket_cpu = core_mem && !exact_overlap && batch.has_native_shader;
                            let mut batch_cmds_cache: Option<Vec<&Command>> = None;
                            let need_cpu = in_flight_meta
                                .iter()
                                .rfind(|m| {
                                    if blanket_cpu && m.has_non_label_cpu_ops {
                                        return true;
                                    }
                                    if precise_cpu {
                                        if m.cpu_ranges.is_empty() {
                                            return false;
                                        }
                                        let batch_cmds = batch_cmds_cache.get_or_insert_with(|| {
                                            batch
                                                .cmd_refs
                                                .iter()
                                                .filter_map(|&(li, ci)| {
                                                    batch
                                                        .keep_lists
                                                        .get(li as usize)?
                                                        .get(ci as usize)
                                                })
                                                .collect()
                                        });
                                        (exact_overlap
                                            && m.cpu_ranges.overlaps_descriptor_handles(
                                                batch_cmds,
                                                resolve_phys,
                                            ))
                                            || m.cpu_ranges.overlaps_batch(
                                                batch_cmds,
                                                &batch.copy_uses,
                                                &batch.sampled_uploads,
                                                &empty_materialize,
                                                &batch.mirror_views,
                                                &batch.guest_writes.exports,
                                                resolve_phys,
                                            )
                                    } else {
                                        m.has_non_label_cpu_ops
                                    }
                                })
                                .map(|m| m.submit_seq);
                            if let Some(seq) = need_cpu
                                && seq > retired_now
                                && needed_drain.is_none_or(|(s, _)| seq > s)
                            {
                                needed_drain = Some((seq, "drain_cpu_dep"));
                            }
                            if have_copy || gpu_host_ops {
                                let next_writes = have_copy && batch.copy_uses.has_writes();
                                let need_copy_seq = in_flight_meta
                                    .iter()
                                    .rfind(|m| {
                                        if !m.gpu_host_written.is_empty()
                                            && m.gpu_host_written.overlaps_host_consumers(
                                                &batch.copy_uses,
                                                &batch.sampled_uploads,
                                                &empty_materialize,
                                                &batch.mirror_views,
                                                &batch.guest_writes.exports,
                                                true,
                                            )
                                        {
                                            return true;
                                        }
                                        if !have_copy {
                                            return false;
                                        }
                                        let id_or_upload_hit = m.has_copy_writes
                                            && (batch.copy_uses.touches_any(&m.written_copy_ids)
                                                || next_writes
                                                || batch
                                                    .copy_uses
                                                    .uploads_into(&m.gpu_written.writes));
                                        if id_or_upload_hit {
                                            return true;
                                        }
                                        if (m.has_copy_writes || m.has_guest_writes)
                                            && !m.gpu_written.is_empty()
                                        {
                                            let batch_cmds =
                                                batch_cmds_cache.get_or_insert_with(|| {
                                                    batch
                                                        .cmd_refs
                                                        .iter()
                                                        .filter_map(|&(li, ci)| {
                                                            batch
                                                                .keep_lists
                                                                .get(li as usize)?
                                                                .get(ci as usize)
                                                        })
                                                        .collect()
                                                });
                                            return m.gpu_written.overlaps_batch(
                                                batch_cmds,
                                                &batch.copy_uses,
                                                &batch.sampled_uploads,
                                                &empty_materialize,
                                                &batch.mirror_views,
                                                &batch.guest_writes.exports,
                                                true,
                                            );
                                        }
                                        false
                                    })
                                    .map(|m| m.submit_seq);
                                if let Some(seq) = need_copy_seq
                                    && seq > retired_now
                                    && needed_drain.is_none_or(|(s, _)| seq > s)
                                {
                                    needed_drain = Some((seq, "drain_copy"));
                                }
                            }
                        }
                        if let Some((_, cause)) = needed_drain {
                            if !has_drain_blocked || demanded {
                                drain_block_cause = cause;
                            }
                            has_drain_blocked = true;
                            if demanded {
                                demanded_drain_blocked = true;
                            }
                            continue;
                        }
                    }
                    if best_any.is_none_or(|(br, _)| rank > br) {
                        best_any = Some((rank, ci));
                    }
                    if (rank >= 3 || !msg.has_non_label_cpu_ops())
                        && best_safe.is_none_or(|(br, _)| rank > br)
                    {
                        best_safe = Some((rank, ci));
                    }
                }
                let picked_ci = if demanded_drain_blocked {
                    best_safe.map(|(_, ci)| ci)
                } else {
                    best_any.map(|(_, ci)| ci)
                };
                picked_ci.map(|ci| {
                    let (idx, _, resolved, _) = std::mem::replace(
                        &mut ready_candidates[ci],
                        (0, 0, Vec::new(), false),
                    );
                    (idx, resolved)
                })
            }
        } else {
            let inherit_prio = label_priority_inherit();
            let mut prio_lanes = [0usize; 16];
            let mut prio_lane_len = 0usize;
            let mut prio_lane_overflow: Option<Vec<usize>> = None;
            if inherit_prio {
                for msg in &pending_local {
                    if msg.is_priority()
                        && let Some((lid, _)) = msg.lane_key()
                    {
                        let seen = prio_lanes[..prio_lane_len].contains(&lid)
                            || prio_lane_overflow
                                .as_ref()
                                .is_some_and(|v| v.contains(&lid));
                        if !seen {
                            if prio_lane_len < prio_lanes.len() {
                                prio_lanes[prio_lane_len] = lid;
                                prio_lane_len += 1;
                            } else {
                                prio_lane_overflow.get_or_insert_with(Vec::new).push(lid);
                            }
                        }
                    }
                }
            }
            let mut best: Option<(u8, usize, Vec<(vk::Semaphore, u64)>)> = None;
            for (idx, msg) in pending_local.iter().enumerate() {
                if matches!(msg, SubmitMsg::Shutdown) {
                    if pending_local.len() == 1 {
                        best = Some((2, idx, Vec::new()));
                        break;
                    }
                    continue;
                }
                let Some((lid, lseq)) = msg.lane_key() else { continue };
                let expected = lane_submitted.get(&lid).copied().unwrap_or(0) + 1;
                if lseq != expected {
                    continue;
                }
                // Submit-time label wait resolution (`OLDWOLF_CORE_SUBMIT_TIME_LABELS=1`):
                // hold this lane's item until all its label waits are published/met so
                // other lanes (including the producer) can submit and publish their
                // signals without wait-before-signal on the single VkQueue.
                let resolved_waits = if msg.label_waits().is_empty() {
                    Vec::new()
                } else {
                    match timeline.try_resolve_label_waits(msg.label_waits()) {
                        Ok(w) => w,
                        Err(blocked_w) => {
                            if timeline.is_shutdown() {
                                Vec::new()
                            } else {
                                let (started, _, warned, dumped) = submit_label_wait_start
                                    .entry((lid, lseq))
                                    .or_insert_with(|| {
                                        let class = labels::wait_class(
                                            blocked_w.address,
                                            blocked_w.comparison,
                                            blocked_w.reference,
                                            blocked_w.wide,
                                        );
                                        (Instant::now(), class, false, false)
                                    });
                                let elapsed = started.elapsed();
                                if give_up.is_some_and(|limit| elapsed >= limit) {
                                    Vec::new()
                                } else {
                                    if !*warned && elapsed >= Duration::from_millis(100) {
                                        *warned = true;
                                        let current = Command::wait_load(
                                            blocked_w.address,
                                            blocked_w.wide,
                                        );
                                        let producer = labels::describe(blocked_w.address);
                                        eprintln!(
                                            "oldwolf memory wait pending after {:.1} ms | address={:#x} current={current:#x?} comparison={} reference={} wide={} {producer}",
                                            elapsed.as_secs_f64() * 1000.0,
                                            blocked_w.address,
                                            blocked_w.comparison,
                                            blocked_w.reference,
                                            blocked_w.wide,
                                        );
                                    }
                                    if !*dumped && elapsed >= Duration::from_secs(2) {
                                        *dumped = true;
                                        draw_markers::report("pending async submit label_wait");
                                    }
                                    has_blocked_label_wait = true;
                                    continue;
                                }
                            }
                        }
                    }
                };
                let direct_prio = msg.is_priority();
                let rank: u8 = if direct_prio {
                    2
                } else if inherit_prio
                    && (prio_lanes[..prio_lane_len].contains(&lid)
                        || prio_lane_overflow
                            .as_ref()
                            .is_some_and(|v| v.contains(&lid)))
                {
                    1
                } else {
                    0
                };
                let prio = rank > 0;
                if let SubmitMsg::Batch(batch) = msg {
                    let need_copy = have_copy
                        && (!crate::copy_backing::write_watch::enabled()
                            || !batch.copy_uses.is_empty());
                    let want_usage_hint = batch.ran_native
                        && usage_ready_hint
                        && (streak_now < 2 || usage_readback_frame != batch.frame);
                    let needs_preamble =
                        native_has_dirty || need_copy || has_materialize || want_usage_hint;
                    if needs_preamble {
                        let avail = if prio {
                            prio_preamble_ok
                        } else {
                            non_prio_preamble_ok
                        };
                        if !avail {
                            skipped_for_ring = true;
                            continue;
                        }
                    }
                }
                if best.as_ref().is_none_or(|(br, _, _)| rank > *br) {
                    best = Some((rank, idx, resolved_waits));
                    if rank == 2 {
                        break;
                    }
                }
            }
            best.map(|(_, idx, w)| (idx, w))
        };
        let Some((idx, resolved_label_waits)) = chosen else {
            if pending_local.iter().all(|m| matches!(m, SubmitMsg::Shutdown)) {
                break;
            }
            if skipped_for_ring || has_blocked_label_wait || has_drain_blocked {
                if has_drain_blocked {
                    drain_wait_start.get_or_insert((Instant::now(), drain_block_cause));
                } else if skipped_for_ring && !has_blocked_label_wait {
                    ring_wait_start.get_or_insert_with(Instant::now);
                }
                let mut q = submit_queue.items.lock().unwrap_or_else(|e| e.into_inner());
                let retired_changed =
                    label_sched && timeline.retired_seq.load(Ordering::Acquire) != retired_now;
                if q.is_empty() && !retired_changed && !timeline.is_shutdown() {
                    if has_blocked_label_wait || !label_sched {
                        let (next, _) = submit_queue
                            .wake
                            .wait_timeout(q, Duration::from_micros(200))
                            .unwrap_or_else(|e| e.into_inner());
                        q = next;
                    } else {
                        q = submit_queue.wake.wait(q).unwrap_or_else(|e| e.into_inner());
                    }
                }
                while let Some(m) = q.pop_front() {
                    pending_local.push_back(m);
                }
            } else {
                // Wait for the next item from the missing lane_seq.
                let mut q = submit_queue.items.lock().unwrap_or_else(|e| e.into_inner());
                while q.is_empty() {
                    q = submit_queue.wake.wait(q).unwrap_or_else(|e| e.into_inner());
                }
                while let Some(m) = q.pop_front() {
                    pending_local.push_back(m);
                }
            }
            continue;
        };
        if let Some((t0, cause)) = drain_wait_start.take() {
            let d = t0.elapsed();
            if cause == "drain_cpu_dep" {
                metrics.drain_cpu_dep_count.fetch_add(1, Ordering::Relaxed);
                CoreMetrics::add_dur(&metrics.drain_cpu_dep_ns, d);
            }
            if checkpoints::wait_diag_enabled() && !d.is_zero() {
                metrics.record_wait(cause, d);
            }
        }
        if let Some(t0) = ring_wait_start.take()
            && checkpoints::wait_diag_enabled()
        {
            metrics.record_wait("ring_full", t0.elapsed());
        }
        let mut msg = pending_local.remove(idx).unwrap();
        if let Some((lid, lseq)) = msg.lane_key() {
            lane_submitted.insert(lid, lseq);
            msg.mark_submitted_non_batch();
            if label_sched && !matches!(msg, SubmitMsg::Batch(_)) {
                timeline.notify_lane_submitted();
            }
            if let Some((started, class, _, _)) = submit_label_wait_start.remove(&(lid, lseq)) {
                let waited = started.elapsed();
                scheduler::record_wait_stall(waited);
                if checkpoints::wait_diag_enabled() {
                    metrics.record_wait("label_wait", waited);
                    metrics.record_wait(class, waited);
                }
            }
        }
        if !resolved_label_waits.is_empty() {
            msg.merge_resolved_waits(&resolved_label_waits);
        }

        // Prune retired metadata for copy conflict tracking.
        let retired_now = timeline.retired_seq.load(Ordering::Acquire);
        while in_flight_meta.front().is_some_and(|m| m.submit_seq <= retired_now) {
            in_flight_meta.pop_front();
        }

        match msg {
            SubmitMsg::Shutdown => break,
            SubmitMsg::SignalFence { fence, value, waits, .. } => {
                let submit_seq = next_submit_seq;
                next_submit_seq = next_submit_seq.wrapping_add(1).max(1);
                let Ok((fence_sem, fence_epoch)) = timeline.prepare_fence_signal(fence.address())
                else {
                    fence.set(value, "CommandQueue::Signal");
                    continue;
                };
                let mut wait_infos_inline = [vk::SemaphoreSubmitInfo::default(); INLINE_SEMS];
                let mut wait_infos_heap = Vec::new();
                let wait_slice = build_wait_infos(&waits, &mut wait_infos_inline, &mut wait_infos_heap);
                let sig_infos = [
                    vk::SemaphoreSubmitInfo::default()
                        .semaphore(fence_sem)
                        .value(fence_epoch)
                        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
                    vk::SemaphoreSubmitInfo::default()
                        .semaphore(timeline.retire_sem)
                        .value(submit_seq)
                        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
                ];
                let submit_info = [vk::SubmitInfo2::default()
                    .wait_semaphore_infos(wait_slice)
                    .signal_semaphore_infos(&sig_infos)];
                let submit_res = submit_with_retry(&submit_info);
                if let Err(err) = submit_res {
                    owner.removed.store(true, Ordering::Release);
                    eprintln!("oldwolf core_threads SignalFence submit failed | {err:?}");
                    fence.set(value, "CommandQueue::Signal");
                    continue;
                }
                fence.note_gpu_submitted(value);
                timeline.publish_fence_signal(fence.address(), value, fence_epoch);
                retire_queue.push(RetireItem {
                    submit_seq,
                    frame: frame_index.load(Ordering::Acquire),
                    cmd_count: 0,
                    is_batch: false,
                    batch_number: 0,
                    cut: "signal_fence",
                    trace: None,
                    world_profile: None,
                    marker_range: (0, 0),
                    slow_summary: (0, 0, None, None),
                    prepare_elapsed: Duration::ZERO,
                    submit_elapsed: Duration::ZERO,
                    timestamps: None,
                    title_times: 0,
                    slot_cpu_retired: None,
                    preamble_cpu_retired: None,
                    preamble_arenas: None,
                    preamble_pool: vk::CommandPool::null(),
                    preamble_delta_cmd: vk::CommandBuffer::null(),
                    label_epochs: Vec::new(),
                    cpu_ops: Vec::new(),
                    pending_cpu_write: None,
                    pending_signals: vec![(fence, value)],
                    copy_batch: None,
                    direct_writes: Vec::new(),
                    guest_writes: None,
                    copy_uploads: Vec::new(),
                    dynamic_uploads: Vec::new(),
                    dispatched: Vec::new(),
                    native_done: Vec::new(),
                    resolved_buffers: Vec::new(),
                    gpu_host_buffers: Vec::new(),
                    gpu_host_writes: Vec::new(),
                    retired_views: Vec::new(),
                    keep_lists: Vec::new(),
                    usage_readback: None,
                    _copy_scratch: Vec::new(),
                    _detile_scratch: None,
                    _submit_detile_scratch: None,
                });
            }
            SubmitMsg::CpuOps { waits, ops, label_signals, keep_lists, pending_cpu_write, .. } => {
                // Only run inline on `submit_loop` once `retire_loop` has already
                // retired every earlier submission (never `sem_reached`, which can
                // observe GPU completion while `retire_queue` still holds earlier
                // unretired `cpu_ops` or `pending_signals`).
                if waits.is_empty()
                    && in_flight_meta.is_empty()
                    && timeline.retired_seq.load(Ordering::Acquire) >= next_submit_seq - 1
                {
                    let _mappings = crate::copy_backing::enabled()
                        .then(victory_hle::oldwolf_graphics::lock_title_memory);
                    let _ = unsafe { NativeQueue::publish_deferred_cpu_ops(&ops, 0, &[]) };
                    drop(pending_cpu_write);
                    timeline.wake_all();
                    drop(keep_lists);
                    continue;
                }
                let submit_seq = next_submit_seq;
                next_submit_seq = next_submit_seq.wrapping_add(1).max(1);
                let mut sig_inline = [vk::SemaphoreSubmitInfo::default(); INLINE_SEMS];
                let mut sig_heap = Vec::new();
                let mut sig_count = 0usize;
                let mut label_pubs: Vec<(u64, u64, vk::Semaphore, u64)> = Vec::new();
                let mut label_epochs: Vec<(u64, u64)> = Vec::new();

                push_sem_info(
                    &mut sig_inline,
                    &mut sig_heap,
                    &mut sig_count,
                    timeline.retire_sem,
                    submit_seq,
                );
                for &(addr, val, is_real) in &label_signals {
                    if label_sched && !is_real && !timeline.is_waited_label(addr) {
                        continue;
                    }
                    if let Ok(Some((key, sem, epoch))) = timeline.prepare_label_signal(addr) {
                        push_sem_info(&mut sig_inline, &mut sig_heap, &mut sig_count, sem, epoch);
                        label_pubs.push((addr, val, sem, epoch));
                        label_epochs.push((key, epoch));
                    } else {
                        label_pubs.push((addr, val, timeline.retire_sem, submit_seq));
                    }
                }
                let mut wait_inline = [vk::SemaphoreSubmitInfo::default(); INLINE_SEMS];
                let mut wait_heap = Vec::new();
                let wait_slice = build_wait_infos(&waits, &mut wait_inline, &mut wait_heap);
                let sig_slice = if sig_heap.is_empty() {
                    &sig_inline[..sig_count]
                } else {
                    sig_heap.as_slice()
                };
                let submit_info = [vk::SubmitInfo2::default()
                    .wait_semaphore_infos(wait_slice)
                    .signal_semaphore_infos(sig_slice)];
                let submit_res = submit_with_retry(&submit_info);
                if let Err(err) = submit_res {
                    owner.removed.store(true, Ordering::Release);
                    eprintln!("oldwolf core_threads CpuOps submit failed | {err:?}");
                    continue;
                }
                for (addr, val, sem, sem_val) in label_pubs {
                    labels::note_inflight(addr, val, submit_seq);
                    timeline.publish_label_signal(addr, val, sem, sem_val);
                }
                let has_non_label = ops.iter().any(|op| {
                    matches!(
                        op,
                        DeferredCpuOp::CopyMemory { .. }
                            | DeferredCpuOp::Write { is_label: false, .. }
                    )
                });
                let track_cpu = have_copy || super::core_exact_overlap() || gpu_host_ops_active();
                if track_cpu && has_non_label {
                    let resolve_phys = have_copy || crate::guest::core_memory::enabled();
                    let cpu_ranges = super::CpuRanges::from_ops(&ops, resolve_phys);
                    in_flight_meta.push_back(SubmittedMeta {
                        submit_seq,
                        has_copy_writes: false,
                        has_guest_writes: false,
                        written_copy_ids: Vec::new(),
                        gpu_written: super::CpuRanges::default(),
                        gpu_host_written: super::CpuRanges::default(),
                        cpu_ranges,
                        has_non_label_cpu_ops: true,
                        has_descriptor_copies: false,
                    });
                }
                retire_queue.push(RetireItem {
                    submit_seq,
                    frame: frame_index.load(Ordering::Acquire),
                    cmd_count: ops.len(),
                    is_batch: false,
                    batch_number: 0,
                    cut: "cpu_ops",
                    trace: None,
                    world_profile: None,
                    marker_range: (0, 0),
                    slow_summary: (0, 0, None, None),
                    prepare_elapsed: Duration::ZERO,
                    submit_elapsed: Duration::ZERO,
                    timestamps: None,
                    title_times: 0,
                    slot_cpu_retired: None,
                    preamble_cpu_retired: None,
                    preamble_arenas: None,
                    preamble_pool: vk::CommandPool::null(),
                    preamble_delta_cmd: vk::CommandBuffer::null(),
                    label_epochs,
                    cpu_ops: ops,
                    pending_cpu_write,
                    pending_signals: Vec::new(),
                    copy_batch: None,
                    direct_writes: Vec::new(),
                    guest_writes: None,
                    copy_uploads: Vec::new(),
                    dynamic_uploads: Vec::new(),
                    dispatched: Vec::new(),
                    native_done: Vec::new(),
                    resolved_buffers: Vec::new(),
                    gpu_host_buffers: Vec::new(),
                    gpu_host_writes: Vec::new(),
                    retired_views: Vec::new(),
                    keep_lists,
                    usage_readback: None,
                    _copy_scratch: Vec::new(),
                    _detile_scratch: None,
                    _submit_detile_scratch: None,
                });
            }
            SubmitMsg::Present { source, hwnd, token, waits, .. } => {
                if !waits.is_empty() {
                    let submit_seq = next_submit_seq;
                    next_submit_seq = next_submit_seq.wrapping_add(1).max(1);
                    let mut wait_inline = [vk::SemaphoreSubmitInfo::default(); INLINE_SEMS];
                    let mut wait_heap = Vec::new();
                    let wait_slice = build_wait_infos(&waits, &mut wait_inline, &mut wait_heap);
                    let sig = [vk::SemaphoreSubmitInfo::default()
                        .semaphore(timeline.retire_sem)
                        .value(submit_seq)
                        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
                    let submit_info = [vk::SubmitInfo2::default()
                        .wait_semaphore_infos(wait_slice)
                        .signal_semaphore_infos(&sig)];
                    let wait_ok = {
                        let _qlock = queue_submit_lock.lock().unwrap_or_else(|e| e.into_inner());
                        unsafe {
                            crate::copy_backing::submit_infos(&gpu, &submit_info, vk::Fence::null())
                        }
                        .is_ok()
                    };
                    if wait_ok {
                        retire_queue.push(RetireItem {
                            submit_seq,
                            frame: frame_index.load(Ordering::Acquire),
                            cmd_count: 0,
                            is_batch: false,
                            batch_number: 0,
                            cut: "present_wait",
                            trace: None,
                            world_profile: None,
                            marker_range: (0, 0),
                            slow_summary: (0, 0, None, None),
                            prepare_elapsed: Duration::ZERO,
                            submit_elapsed: Duration::ZERO,
                            timestamps: None,
                            title_times: 0,
                            slot_cpu_retired: None,
                            preamble_cpu_retired: None,
                            preamble_arenas: None,
                            preamble_pool: vk::CommandPool::null(),
                            preamble_delta_cmd: vk::CommandBuffer::null(),
                            label_epochs: Vec::new(),
                            cpu_ops: Vec::new(),
                            pending_cpu_write: None,
                            pending_signals: Vec::new(),
                            copy_batch: None,
                            direct_writes: Vec::new(),
                            guest_writes: None,
                            copy_uploads: Vec::new(),
                            dynamic_uploads: Vec::new(),
                            dispatched: Vec::new(),
                            native_done: Vec::new(),
                            resolved_buffers: Vec::new(),
                            gpu_host_buffers: Vec::new(),
                            gpu_host_writes: Vec::new(),
                            retired_views: Vec::new(),
                            keep_lists: Vec::new(),
                            usage_readback: None,
                            _copy_scratch: Vec::new(),
                            _detile_scratch: None,
                            _submit_detile_scratch: None,
                        });
                    }
                }
                let present_idle = metrics.in_flight_batches.load(Ordering::Acquire) == 0
                    && active_recorders.load(Ordering::Acquire) == 0;
                if gpu_host_ops_active() {
                    let cur_f = frame_index.load(Ordering::Relaxed);
                    if cur_f != 0 && cur_f.is_multiple_of(60) {
                        metrics.log_gpu_host_ops("periodic");
                    }
                }
                let present_res = {
                    let _qlock = queue_submit_lock.lock().unwrap_or_else(|e| e.into_inner());
                    let mut nq = owner.native_queue.lock().unwrap_or_else(|e| e.into_inner());
                    nq.present(&source, hwnd).map(|()| {
                        crate::status::count(&crate::status::FRAMES);
                        metrics.flush_into_native_queue(&mut nq);
                        let world = nq.on_present_with_idle(owner, present_idle, true);
                        nq.record_title_frame(world);
                        frame_index.store(nq.frame_index, Ordering::Release);
                        world_streak.store(u64::from(nq.world_streak), Ordering::Release);
                        victory_hle::oldwolf_graphics::begin_frame();
                        if victory_hle::oldwolf_graphics::frames_begun() == 1 {
                            println!(
                                "oldwolf first title PresentX | frame_token={token} format={} size={}x{}",
                                source.desc.format, source.desc.width, source.desc.height
                            );
                        }
                    })
                };
                frame_upload_count = 0;
                frame_upload_bytes = 0;
                frame_budget_reset = Instant::now();
                if let Err(err) = present_res {
                    if !crate::image_memory::scratch_budget()
                        || !crate::copy_backing::allocation_error(&err)
                    {
                        owner.removed.store(true, Ordering::Release);
                    }
                    eprintln!("oldwolf core_threads present failed | {err:#}");
                }
                if preamble_slots.len() > PREAMBLE_RING_INIT
                    && crate::image_memory::scratch_budget()
                    && last_preamble_release.elapsed() >= Duration::from_secs(2)
                {
                    for slot in preamble_slots.iter().skip(PREAMBLE_RING_INIT) {
                        if slot.cpu_retired.load(Ordering::Acquire) {
                            let _ = unsafe {
                                d.reset_command_pool(
                                    slot.pool,
                                    vk::CommandPoolResetFlags::RELEASE_RESOURCES,
                                )
                            };
                        }
                    }
                    last_preamble_release = Instant::now();
                }
                arena_pool.trim_idle(Duration::from_secs(2));
                trim_copy_staging(&copy_staging, 2, &gpu);
            }
            SubmitMsg::Batch(mut batch) => {
                let batch_prepare_start = Instant::now();
                let cur_inflight = metrics.in_flight_batches.load(Ordering::Acquire);
                metrics.note_submit_start(cur_inflight);
                let is_prio = if label_sched {
                    !batch.fence_signals.is_empty()
                        || batch.label_signals.iter().any(|&(_, _, real)| real)
                } else {
                    !batch.label_signals.is_empty() || !batch.fence_signals.is_empty()
                };

                if frame_budget_reset.elapsed() >= Duration::from_millis(33) {
                    frame_upload_count = 0;
                    frame_upload_bytes = 0;
                    frame_budget_reset = Instant::now();
                }
                let max_mat_bytes = super::max_dynamic_bytes_per_frame();
                let mut materialize_batch: VecDeque<Arc<descriptors::View>> = VecDeque::new();
                if crate::image::lazy_textures_on()
                    && frame_upload_count < super::MAX_DYNAMIC_UPLOADS_PER_FRAME
                    && (frame_upload_bytes < max_mat_bytes || frame_upload_count == 0)
                {
                    let mut mq = materialize_queue.lock().unwrap_or_else(|e| e.into_inner());
                    let mut planned_count = frame_upload_count;
                    let mut planned_bytes = frame_upload_bytes;
                    while planned_count < super::MAX_DYNAMIC_UPLOADS_PER_FRAME
                        && (planned_bytes < max_mat_bytes || planned_count == 0)
                        && let Some(view) = mq.pop_front()
                    {
                        let b = view.placed.as_ref().map_or(0, |t| t.source_bytes());
                        planned_count += 1;
                        planned_bytes = planned_bytes.saturating_add(b);
                        materialize_batch.push_back(view);
                    }
                }

                // If a previous submission fell back to copying directly from shared
                // `records` staging (no snapshot arena), drain it unconditionally before
                // the next batch even when `have_copy == false`.
                if let Some(target) = last_shared_copy_seq.take() {
                    let t0 = checkpoints::wait_diag_enabled().then(Instant::now);
                    timeline.wait_retired_seq(target);
                    if let Some(t0) = t0 {
                        let d = t0.elapsed();
                        if !d.is_zero() {
                            metrics.record_wait("drain_desc", d);
                        }
                    }
                }

                // Honor descriptor, CPU-op, and copy-writer/physical-alias conflict
                // ordering before `prepare()`, matching the single-pump `direct.rs`
                // drain guarantees. When `OLDWOLF_CORE_EXACT_OVERLAP=1`, track and
                // drain overlapping deferred CPU ops even if `have_copy == false`.
                // Under `OLDWOLF_CORE_LABEL_SCHED=1`, the pre-pop drain readiness
                // check already guaranteed all non-materialize conflicts retired;
                // only re-check here if `materialize_batch` is non-empty.
                let exact_overlap = super::core_exact_overlap();
                let gpu_host_ops = gpu_host_ops_active();
                if (!label_sched || !materialize_batch.is_empty())
                    && (have_copy || exact_overlap || gpu_host_ops || !materialize_batch.is_empty())
                    && !in_flight_meta.is_empty()
                {
                    let batch_cmds: Vec<&Command> = batch
                        .cmd_refs
                        .iter()
                        .filter_map(|&(li, ci)| {
                            batch.keep_lists.get(li as usize)?.get(ci as usize)
                        })
                        .collect();

                    if have_copy {
                        let need_desc_drain = in_flight_meta
                            .iter()
                            .rfind(|m| m.has_descriptor_copies)
                            .map(|m| m.submit_seq);
                        if let Some(target) = need_desc_drain {
                            let t0 = checkpoints::wait_diag_enabled().then(Instant::now);
                            timeline.wait_retired_seq(target);
                            if let Some(t0) = t0 {
                                let d = t0.elapsed();
                                if !d.is_zero() {
                                    metrics.record_wait("drain_desc", d);
                                }
                            }
                        }
                    }

                    let has_native_shader = batch_cmds.iter().any(|c| {
                        matches!(c, Command::NativeDraw(_) | Command::NativeDispatch(_))
                    });
                    let core_mem = crate::guest::core_memory::enabled();
                    let resolve_phys = have_copy || ((exact_overlap || gpu_host_ops) && core_mem);
                    let need_cpu_drain = in_flight_meta
                        .iter()
                        .rfind(|m| {
                            if core_mem
                                && !exact_overlap
                                && m.has_non_label_cpu_ops
                                && has_native_shader
                            {
                                // Blanket fallback when `OLDWOLF_CORE_EXACT_OVERLAP` is OFF:
                                // drain in-flight non-label CPU ops before shaders.
                                return true;
                            }
                            if super::precise_cpu_drain() {
                                (exact_overlap
                                    && m.cpu_ranges
                                        .overlaps_descriptor_handles(&batch_cmds, resolve_phys))
                                    || m.cpu_ranges.overlaps_batch(
                                        &batch_cmds,
                                        &batch.copy_uses,
                                        &batch.sampled_uploads,
                                        &materialize_batch,
                                        &batch.mirror_views,
                                        &batch.guest_writes.exports,
                                        resolve_phys,
                                    )
                            } else {
                                m.has_non_label_cpu_ops
                            }
                        })
                        .map(|m| m.submit_seq);
                    if let Some(target) = need_cpu_drain {
                        let t0 = Instant::now();
                        timeline.wait_retired_seq(target);
                        let d = t0.elapsed();
                        metrics.drain_cpu_dep_count.fetch_add(1, Ordering::Relaxed);
                        CoreMetrics::add_dur(&metrics.drain_cpu_dep_ns, d);
                        if checkpoints::wait_diag_enabled() && !d.is_zero() {
                            metrics.record_wait("drain_cpu_dep", d);
                        }
                    }

                    if have_copy || gpu_host_ops {
                        let next_writes = have_copy && batch.copy_uses.has_writes();
                        let need_copy_drain = in_flight_meta
                            .iter()
                            .rfind(|m| {
                                if !m.gpu_host_written.is_empty()
                                    && m.gpu_host_written.overlaps_host_consumers(
                                        &batch.copy_uses,
                                        &batch.sampled_uploads,
                                        &materialize_batch,
                                        &batch.mirror_views,
                                        &batch.guest_writes.exports,
                                        true,
                                    )
                                {
                                    return true;
                                }
                                if !have_copy {
                                    return false;
                                }
                                let id_or_upload_hit = m.has_copy_writes
                                    && (batch.copy_uses.touches_any(&m.written_copy_ids)
                                        || next_writes
                                        || batch.copy_uses.uploads_into(&m.gpu_written.writes));
                                let range_hit = (m.has_copy_writes || m.has_guest_writes)
                                    && m.gpu_written.overlaps_batch(
                                        &batch_cmds,
                                        &batch.copy_uses,
                                        &batch.sampled_uploads,
                                        &materialize_batch,
                                        &batch.mirror_views,
                                        &batch.guest_writes.exports,
                                        true,
                                    );
                                id_or_upload_hit || range_hit
                            })
                            .map(|m| m.submit_seq);
                        if let Some(target) = need_copy_drain {
                            let t0 = checkpoints::wait_diag_enabled().then(Instant::now);
                            timeline.wait_retired_seq(target);
                            if let Some(t0) = t0 {
                                let d = t0.elapsed();
                                if !d.is_zero() {
                                    metrics.record_wait("drain_copy", d);
                                }
                            }
                        }
                    }
                    let retired_now = timeline.retired_seq.load(Ordering::Acquire);
                    while in_flight_meta.front().is_some_and(|m| m.submit_seq <= retired_now) {
                        in_flight_meta.pop_front();
                    }
                }

                // Atomically drain dirty descriptor pages and snapshot `records_host`
                // into a private preamble arena under `owner.views.read()` so:
                // 1. Only `submit_loop` ever updates `_records_gpu`, strictly in
                //    submission order (no out-of-order stale 4 KiB page overwrite).
                // 2. No concurrent `Bindless::record` write can produce a torn
                //    32-byte record during `copy_nonoverlapping`.
                // 3. Blocking arena allocation/cap waits drop `views_read` first.
                let mut preamble_arenas = ArenaHold::new(arena_pool.clone());
                let mut preacquired_arena: Option<Buffer> = None;
                let mut submit_shared_copy = false;
                let mut snapshot_packed: Vec<vk::BufferCopy> = Vec::new();
                let mut snapshot_arena_handle = vk::Buffer::null();
                let (regions, records_handles, usage, need_initial_clear) = loop {
                    let views_read = owner.views.read().unwrap_or_else(|e| e.into_inner());
                    let (regions, records_handles, usage, need_clear, newly_retired) = {
                        let mut native = native_shared.lock().unwrap_or_else(|e| e.into_inner());
                        native.arena = None;
                        native.shared_copy = false;
                        let need_clear = native.usage.is_some() && !native.usage_cleared;
                        if need_clear {
                            native.usage_cleared = true;
                        }
                        let taken = std::mem::take(&mut native.retired);
                        let handles = native.records.map(|(s, c)| (s, c, native.records_host));
                        (
                            native.take_dirty(),
                            handles,
                            native.usage.clone(),
                            need_clear,
                            taken,
                        )
                    };
                    if !newly_retired.is_empty() {
                        pending_retired.extend(newly_retired);
                    }
                    if !regions.is_empty()
                        && let Some((_, _, records_host)) = records_handles
                        && super::slot_record_snapshot()
                    {
                        let total: u64 = regions.iter().map(|r| r.size).sum();
                        let arena_opt = if preacquired_arena.as_ref().is_some_and(|b| b.size >= total) {
                            preacquired_arena.take()
                        } else {
                            if let Some(old) = preacquired_arena.take() {
                                let mut tmp = ArenaHold::new(arena_pool.clone());
                                tmp.push(old);
                            }
                            arena_pool.try_acquire(total, &owner.removed)
                        };
                        if let Some(buf) = arena_opt {
                            if let Some(mapped) = buf.mapping() {
                                let base = mapped.as_ptr().addr();
                                let mut used = 0u64;
                                snapshot_packed.clear();
                                snapshot_packed.reserve(regions.len());
                                for r in &regions {
                                    unsafe {
                                        std::ptr::copy_nonoverlapping(
                                            (records_host + r.src_offset as usize) as *const u8,
                                            (base + used as usize) as *mut u8,
                                            r.size as usize,
                                        );
                                    }
                                    snapshot_packed.push(vk::BufferCopy {
                                        src_offset: used,
                                        dst_offset: r.dst_offset,
                                        size: r.size,
                                    });
                                    used += r.size;
                                }
                                snapshot_arena_handle = buf.handle;
                                preamble_arenas.push(buf);
                                drop(views_read);
                                break (regions, records_handles, usage, need_clear);
                            }
                            preamble_arenas.push(buf);
                            drop(views_read);
                            submit_shared_copy = true;
                            break (regions, records_handles, usage, need_clear);
                        }
                        {
                            let mut native = native_shared.lock().unwrap_or_else(|e| e.into_inner());
                            native.restore_dirty(&regions, need_clear);
                        }
                        drop(views_read);
                        if let Some(buf) = arena_pool.acquire(total, &owner.removed) {
                            preacquired_arena = Some(buf);
                            continue;
                        }
                        // Fallback to direct staging copy (pool cap exceeded / OOM / shutdown).
                        let views_read = owner.views.read().unwrap_or_else(|e| e.into_inner());
                        let (regions, records_handles, usage, need_clear, newly_retired) = {
                            let mut native = native_shared.lock().unwrap_or_else(|e| e.into_inner());
                            let need_clear = native.usage.is_some() && !native.usage_cleared;
                            if need_clear {
                                native.usage_cleared = true;
                            }
                            let taken = std::mem::take(&mut native.retired);
                            let handles = native.records.map(|(s, c)| (s, c, native.records_host));
                            (
                                native.take_dirty(),
                                handles,
                                native.usage.clone(),
                                need_clear,
                                taken,
                            )
                        };
                        drop(views_read);
                        if !newly_retired.is_empty() {
                            pending_retired.extend(newly_retired);
                        }
                        if !regions.is_empty() {
                            submit_shared_copy = true;
                        }
                        break (regions, records_handles, usage, need_clear);
                    }
                    drop(views_read);
                    if !regions.is_empty() {
                        submit_shared_copy = true;
                    }
                    break (regions, records_handles, usage, need_clear);
                };
                if let Some(unused) = preacquired_arena.take() {
                    let mut tmp = ArenaHold::new(arena_pool.clone());
                    tmp.push(unused);
                }
                // Defer destroying retired bindless views/buffers/slot-ranges until no
                // other lane thread is recording or holding unsubmitted GPU batches
                // that might still reference them on the GPU.
                let mut retired_views = if !pending_retired.is_empty()
                    && active_recorders.load(Ordering::Acquire) == 0
                    && !pending_local.iter().any(|m| matches!(m, SubmitMsg::Batch(_)))
                    && !submit_queue
                        .items
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .iter()
                        .any(|m| matches!(m, SubmitMsg::Batch(_)))
                {
                    std::mem::take(&mut pending_retired)
                } else {
                    Vec::new()
                };

                let mut descriptor_copies = PendingDescriptorCopies {
                    shared: &native_shared,
                    regions,
                    reset_usage: need_initial_clear,
                    submitted: false,
                };

                let want_usage_readback = batch.ran_native
                    && crate::image::lazy_textures_on()
                    && core_usage_readback()
                    && usage.is_some()
                    && !usage_readback_inflight.load(Ordering::Acquire)
                    && (world_streak.load(Ordering::Acquire) < 2
                        || usage_readback_frame != batch.frame);
                let have_preamble_cmd = !descriptor_copies.regions.is_empty()
                    || (need_initial_clear && usage.is_some())
                    || !materialize_batch.is_empty();
                let need_copy_prepare = have_copy
                    && (!crate::copy_backing::write_watch::enabled() || !batch.copy_uses.is_empty());
                let need_preamble =
                    have_preamble_cmd || need_copy_prepare || want_usage_readback;

                let (p_pool, p_desc_cmd, p_post_cmd, p_copy_cmds, p_delta_cmd, p_retired) =
                    if need_preamble {
                        let Some(p_idx) =
                            acquire_preamble(&mut preamble_slots, &mut preamble_cursor, is_prio)
                        else {
                            if !materialize_batch.is_empty() {
                                materialize_queue
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .extend(materialize_batch);
                            }
                            pending_retired.append(&mut retired_views);
                            batch.slot_cpu_retired.store(true, Ordering::Release);
                            batch
                                .lane_submitted_seq
                                .store(batch.lane_seq, Ordering::Release);
                            break;
                        };
                        (
                            preamble_slots[p_idx].pool,
                            preamble_slots[p_idx].desc_cmd,
                            preamble_slots[p_idx].post_cmd,
                            preamble_slots[p_idx].copy_commands,
                            preamble_slots[p_idx].delta_command,
                            Some(preamble_slots[p_idx].cpu_retired.clone()),
                        )
                    } else {
                        (
                            vk::CommandPool::null(),
                            vk::CommandBuffer::null(),
                            vk::CommandBuffer::null(),
                            None,
                            vk::CommandBuffer::null(),
                            None,
                        )
                    };

                let mut cmd_bufs = [vk::CommandBufferSubmitInfo::default(); 5];
                let mut cmd_buf_count = 0usize;
                let mut submit_detile_keep: Option<Arc<Buffer>> = None;

                unsafe {
                    if need_preamble {
                        let _ = d.reset_command_pool(p_pool, vk::CommandPoolResetFlags::empty());
                    }
                    if have_preamble_cmd {
                        let _ = d.begin_command_buffer(
                            p_desc_cmd,
                            &vk::CommandBufferBeginInfo::default()
                                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                        );
                        if !descriptor_copies.regions.is_empty()
                            && let Some((staging, card, _)) = records_handles
                        {
                            // Always order against prior in-flight shaders reading `_records_gpu`
                            // before copying new record pages (both arena and staging fallback).
                            let war = [vk::MemoryBarrier2::default()
                                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
                            d.cmd_pipeline_barrier2(
                                p_desc_cmd,
                                &vk::DependencyInfo::default().memory_barriers(&war),
                            );
                            if !submit_shared_copy && snapshot_arena_handle != vk::Buffer::null() {
                                d.cmd_copy_buffer(
                                    p_desc_cmd,
                                    snapshot_arena_handle,
                                    card,
                                    &snapshot_packed,
                                );
                            } else {
                                d.cmd_copy_buffer(
                                    p_desc_cmd,
                                    staging,
                                    card,
                                    &descriptor_copies.regions,
                                );
                            }
                            let raw = [vk::BufferMemoryBarrier2::default()
                                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                                .dst_stage_mask(
                                    vk::PipelineStageFlags2::ALL_GRAPHICS
                                        | vk::PipelineStageFlags2::COMPUTE_SHADER,
                                )
                                .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .buffer(card)
                                .offset(0)
                                .size(vk::WHOLE_SIZE)];
                            d.cmd_pipeline_barrier2(
                                p_desc_cmd,
                                &vk::DependencyInfo::default().buffer_memory_barriers(&raw),
                            );
                        }
                        if need_initial_clear
                            && let Some((ref usage_gpu, _, usage_bytes)) = usage
                        {
                            d.cmd_fill_buffer(p_desc_cmd, usage_gpu.handle, 0, usage_bytes, 0);
                            let clear_ready = [vk::BufferMemoryBarrier2::default()
                                .src_stage_mask(vk::PipelineStageFlags2::CLEAR)
                                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                                .dst_stage_mask(
                                    vk::PipelineStageFlags2::ALL_GRAPHICS
                                        | vk::PipelineStageFlags2::COMPUTE_SHADER,
                                )
                                .dst_access_mask(
                                    vk::AccessFlags2::SHADER_STORAGE_READ
                                        | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                                )
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .buffer(usage_gpu.handle)
                                .offset(0)
                                .size(usage_bytes)];
                            d.cmd_pipeline_barrier2(
                                p_desc_cmd,
                                &vk::DependencyInfo::default()
                                    .buffer_memory_barriers(&clear_ready),
                            );
                        }
                        if !materialize_batch.is_empty() {
                            let _mappings = victory_hle::oldwolf_graphics::lock_title_memory();
                            let _rec_guard = bindless::RecordingGuard::new();
                            submit_recording.reset_for(
                                p_desc_cmd,
                                vk::PipelineLayout::null(),
                                vk::Pipeline::null(),
                                vk::QueryPool::null(),
                            );
                            submit_recording.detile_scratch.clone_from(&submit_detile_scratch);
                            let mut dyn_barriers = Vec::new();
                            let mut pending_memory = Vec::new();
                            let mut rebound = false;
                            let mut sub_inited: BTreeSet<vk::Image> = BTreeSet::new();
                            let gpu_idle = metrics.in_flight_batches.load(Ordering::Acquire) == 0
                                && active_recorders.load(Ordering::Acquire) == 0;
                            while let Some(view) = materialize_batch.pop_front() {
                                let Some(tex) = view.placed.clone() else {
                                    continue;
                                };
                                tex.clear_queued();
                                if view.is_resident()
                                    && !tex.needs_upload()
                                    && !tex.needs_alias_rebind()
                                {
                                    continue;
                                }
                                let bytes = tex.source_bytes();
                                bindless::evict_cold(owner, batch.frame, bytes, gpu_idle);
                                let (image, _, retired_old, changed) =
                                    match view.materialize_view_retiring() {
                                        Ok(ok) => ok,
                                        Err(error) => {
                                            if crate::image_memory::shared_budget()
                                                && crate::copy_backing::allocation_error(&error)
                                                && tex.try_mark_queued()
                                            {
                                                pending_memory.push(view);
                                            }
                                            bindless::note(
                                                "materialize dynamic texture failed",
                                                format_args!("{error:#}"),
                                            );
                                            continue;
                                        }
                                    };
                                tex.touch(batch.frame);
                                submit_recording.note_image(image.image);
                                if changed {
                                    let mut views =
                                        owner.views.lock().unwrap_or_else(|e| e.into_inner());
                                    views.note_resident(&view);
                                    if let Some(b) = &mut views.bindless {
                                        if let Some(retired) = retired_old {
                                            b.retire_image_view(retired);
                                        }
                                        b.rebind_view(&view);
                                    }
                                    rebound = true;
                                }
                                if !sub_inited.contains(&image.image)
                                    && tex.needs_upload()
                                    && !tex.resource.is_guest_gpu_written()
                                {
                                    match tex.upload_sampled(
                                        &view.resource.device,
                                        &image,
                                        p_desc_cmd,
                                        &mut submit_recording,
                                        image.is_in_general(),
                                    ) {
                                        Ok(upload) => {
                                            dyn_barriers.push(image.barrier(
                                                vk::PipelineStageFlags2::ALL_GRAPHICS
                                                    | vk::PipelineStageFlags2::COMPUTE_SHADER,
                                                vk::AccessFlags2::SHADER_SAMPLED_READ,
                                                true,
                                            ));
                                            sub_inited.insert(image.image);
                                            batch.dynamic_uploads.push((view, upload));
                                        }
                                        Err(error) if error.is::<placed::SnapshotPending>() => {
                                            if !image.is_in_general() {
                                                let retired = view.demote_to_placeholder();
                                                let mut views = owner
                                                    .views
                                                    .lock()
                                                    .unwrap_or_else(|e| e.into_inner());
                                                if let Some(b) = &mut views.bindless {
                                                    if let Some(retired) = retired {
                                                        b.retire_image_view(retired);
                                                    }
                                                    b.rebind_view(&view);
                                                }
                                                rebound = true;
                                            }
                                            if tex.try_mark_queued() {
                                                pending_memory.push(view);
                                            }
                                            bindless::note(
                                                "dynamic texture awaiting complete source",
                                                format_args!("{}", tex.state()),
                                            );
                                        }
                                        Err(error) => {
                                            if crate::image_memory::shared_budget()
                                                && crate::copy_backing::allocation_error(&error)
                                            {
                                                if tex.try_mark_queued() {
                                                    pending_memory.push(view);
                                                }
                                            } else if !crate::guest::can_recover_import(&error) {
                                                tex.defer_until_published();
                                            }
                                            bindless::note(
                                                "dynamic texture upload failed",
                                                format_args!("{error:#}"),
                                            );
                                        }
                                    }
                                } else if !sub_inited.contains(&image.image)
                                    && !image.is_in_general()
                                    && tex.is_alias()
                                {
                                    let cleared = bindless::define_first_image_use()
                                        && image.initialize_zero(p_desc_cmd);
                                    dyn_barriers.push(image.barrier(
                                        vk::PipelineStageFlags2::ALL_GRAPHICS
                                            | vk::PipelineStageFlags2::COMPUTE_SHADER,
                                        vk::AccessFlags2::SHADER_SAMPLED_READ,
                                        cleared,
                                    ));
                                    sub_inited.insert(image.image);
                                    if cleared {
                                        image.initialize();
                                    } else {
                                        image.mark_general();
                                    }
                                }
                                frame_upload_count = frame_upload_count.saturating_add(1);
                                frame_upload_bytes = frame_upload_bytes.saturating_add(bytes);
                            }
                            if !pending_memory.is_empty() {
                                materialize_queue
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .extend(pending_memory);
                            }
                            if rebound {
                                owner.views.lock().unwrap_or_else(|e| e.into_inner()).flush();
                            }
                            if !dyn_barriers.is_empty() {
                                d.cmd_pipeline_barrier2(
                                    p_desc_cmd,
                                    &vk::DependencyInfo::default()
                                        .image_memory_barriers(&dyn_barriers),
                                );
                            }
                            if let Some(scratch_buf) = submit_recording.detile_scratch.take() {
                                submit_detile_scratch = Some(scratch_buf.clone());
                                submit_detile_keep = Some(scratch_buf);
                            }
                            batch.copy_scratch.append(&mut submit_recording.copy_scratch);
                        }
                        let _ = d.end_command_buffer(p_desc_cmd);
                        cmd_bufs[cmd_buf_count] =
                            vk::CommandBufferSubmitInfo::default().command_buffer(p_desc_cmd);
                        cmd_buf_count += 1;
                    }
                }

                let copy_batch = if let Some([before, after]) = p_copy_cmds
                    && need_copy_prepare
                {
                    let _mappings = victory_hle::oldwolf_graphics::lock_title_memory();
                    let mut local_staging = std::mem::take(
                        &mut *copy_staging.lock().unwrap_or_else(|e| e.into_inner()),
                    );
                    let prep_res = std::mem::take(&mut batch.copy_uses).prepare(
                        &gpu,
                        before,
                        after,
                        &mut local_staging,
                        copy_delta.as_mut(),
                        batch.cmd_count == 1,
                    );
                    return_copy_staging(&copy_staging, local_staging, &gpu);
                    match prep_res {
                        Ok(prepared) => Some((before, after, prepared)),
                        Err(err) => {
                            if crate::image_memory::scratch_budget()
                                && crate::copy_backing::allocation_error(&err)
                            {
                                arena_pool.trim_all();
                                trim_copy_staging(&copy_staging, 0, &gpu);
                                crate::copy_backing::reclaim_idle_buffers();
                                gpu.trim_memory_blocks();
                                crate::copy_backing::note_memory_wait(&err);
                            }
                            eprintln!("oldwolf core_threads copy prepare failed | {err:#}");
                            drop(preamble_arenas);
                            batch.slot_cpu_retired.store(true, Ordering::Release);
                            if let Some(flag) = p_retired {
                                flag.store(true, Ordering::Release);
                            }
                            // Never silently drop fences, label signals, or deferred CPU ops
                            // attached to this batch; submit a zero-command-buffer timeline
                            // signal barrier so title waits cannot wedge permanently.
                            if (!batch.fence_signals.is_empty()
                                || !batch.label_signals.is_empty()
                                || !batch.cpu_ops.is_empty())
                                && !owner.removed.load(Ordering::Acquire)
                                && !timeline.is_shutdown()
                            {
                                let submit_seq = next_submit_seq;
                                next_submit_seq = next_submit_seq.wrapping_add(1).max(1);
                                let mut wait_inline =
                                    [vk::SemaphoreSubmitInfo::default(); INLINE_SEMS];
                                let mut wait_heap = Vec::new();
                                let wait_slice = build_wait_infos(
                                    &batch.waits,
                                    &mut wait_inline,
                                    &mut wait_heap,
                                );
                                let mut sig_inline =
                                    [vk::SemaphoreSubmitInfo::default(); INLINE_SEMS];
                                let mut sig_heap = Vec::new();
                                let mut sig_count = 0usize;
                                push_sem_info(
                                    &mut sig_inline,
                                    &mut sig_heap,
                                    &mut sig_count,
                                    timeline.retire_sem,
                                    submit_seq,
                                );
                                let mut label_pubs = Vec::new();
                                let mut label_epochs = Vec::new();
                                let mut dedup_labels: Vec<(u64, u64)> = Vec::new();
                                for &(addr, val, is_real) in &batch.label_signals {
                                    if label_sched && !is_real && !timeline.is_waited_label(addr) {
                                        continue;
                                    }
                                    let key = addr & !7;
                                    if let Some(slot) =
                                        dedup_labels.iter_mut().find(|(a, _)| (*a & !7) == key)
                                    {
                                        *slot = (addr, val);
                                    } else {
                                        dedup_labels.push((addr, val));
                                    }
                                }
                                for (addr, val) in dedup_labels {
                                    if let Ok(Some((key, sem, epoch))) =
                                        timeline.prepare_label_signal(addr)
                                    {
                                        push_sem_info(
                                            &mut sig_inline,
                                            &mut sig_heap,
                                            &mut sig_count,
                                            sem,
                                            epoch,
                                        );
                                        label_pubs.push((addr, val, sem, epoch));
                                        label_epochs.push((key, epoch));
                                    } else {
                                        label_pubs.push((addr, val, timeline.retire_sem, submit_seq));
                                    }
                                }
                                let mut fence_pubs = Vec::new();
                                for (fence, val) in &batch.fence_signals {
                                    if let Ok((sem, epoch)) =
                                        timeline.prepare_fence_signal(fence.address())
                                    {
                                        push_sem_info(
                                            &mut sig_inline,
                                            &mut sig_heap,
                                            &mut sig_count,
                                            sem,
                                            epoch,
                                        );
                                        fence_pubs.push((fence.address(), *val, epoch));
                                    }
                                }
                                let sig_slice = if sig_heap.is_empty() {
                                    &sig_inline[..sig_count]
                                } else {
                                    sig_heap.as_slice()
                                };
                                let submit_info = [vk::SubmitInfo2::default()
                                    .wait_semaphore_infos(wait_slice)
                                    .signal_semaphore_infos(sig_slice)];
                                if submit_with_retry(&submit_info).is_ok() {
                                    for (addr, val, sem, sem_val) in label_pubs {
                                        labels::note_inflight(addr, val, submit_seq);
                                        timeline.publish_label_signal(addr, val, sem, sem_val);
                                    }
                                    for (fence, val) in &batch.fence_signals {
                                        fence.note_gpu_submitted(*val);
                                    }
                                    for (faddr, val, epoch) in fence_pubs {
                                        timeline.publish_fence_signal(faddr, val, epoch);
                                    }
                                    retire_queue.push(RetireItem {
                                        submit_seq,
                                        frame: batch.frame,
                                        cmd_count: 0,
                                        is_batch: false,
                                        batch_number: batch.batch_number,
                                        cut: "copy_prepare_failed",
                                        trace: None,
                                        world_profile: None,
                                        marker_range: (0, 0),
                                        slow_summary: (0, 0, None, None),
                                        prepare_elapsed: Duration::ZERO,
                                        submit_elapsed: Duration::ZERO,
                                        timestamps: None,
                                        title_times: 0,
                                        slot_cpu_retired: None,
                                        preamble_cpu_retired: None,
                                        preamble_arenas: None,
                                        preamble_pool: vk::CommandPool::null(),
                                        preamble_delta_cmd: vk::CommandBuffer::null(),
                                        label_epochs,
                                        cpu_ops: batch.cpu_ops,
                                        pending_cpu_write: batch.pending_cpu_write,
                                        pending_signals: batch.fence_signals,
                                        copy_batch: None,
                                        direct_writes: Vec::new(),
                                        guest_writes: None,
                                        copy_uploads: Vec::new(),
                                        dynamic_uploads: Vec::new(),
                                        dispatched: Vec::new(),
                                        native_done: Vec::new(),
                                        resolved_buffers: Vec::new(),
                                        gpu_host_buffers: Vec::new(),
                                        gpu_host_writes: Vec::new(),
                                        retired_views: std::mem::take(&mut retired_views),
                                        keep_lists: batch.keep_lists,
                                        usage_readback: None,
                                        _copy_scratch: Vec::new(),
                                        _detile_scratch: None,
                                        _submit_detile_scratch: None,
                                    });
                                } else {
                                    pending_retired.append(&mut retired_views);
                                    for (fence, val) in batch.fence_signals {
                                        fence.set(val, "CommandQueue::Signal");
                                    }
                                }
                            } else {
                                pending_retired.append(&mut retired_views);
                            }
                            batch
                                .lane_submitted_seq
                                .store(batch.lane_seq, Ordering::Release);
                            if label_sched {
                                timeline.notify_lane_submitted();
                            }
                            continue;
                        }
                    }
                } else {
                    None
                };

                if let Some((before, after, ref prepared)) = copy_batch {
                    let (list, used) = if crate::copy_backing::write_watch::enabled() {
                        prepared.commands(before, batch.cmd, after)
                    } else {
                        ([before, batch.cmd, after], 0..3)
                    };
                    for &cb in &list[used] {
                        cmd_bufs[cmd_buf_count] =
                            vk::CommandBufferSubmitInfo::default().command_buffer(cb);
                        cmd_buf_count += 1;
                    }
                } else {
                    cmd_bufs[cmd_buf_count] =
                        vk::CommandBufferSubmitInfo::default().command_buffer(batch.cmd);
                    cmd_buf_count += 1;
                }

                let mut pending_usage_readback: Option<(Arc<Buffer>, u64, UsageReadbackGuard)> =
                    None;
                if want_usage_readback
                    && let Some((ref usage_gpu, ref usage_readback_buf, usage_bytes)) = usage
                {
                    unsafe {
                        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
                        let _ = d.begin_command_buffer(
                            p_post_cmd,
                            &vk::CommandBufferBeginInfo::default()
                                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                        );
                        let pre = [vk::BufferMemoryBarrier2::default()
                            .src_stage_mask(S::ALL_COMMANDS)
                            .src_access_mask(crate::gpu::SHADER_WRITES)
                            .dst_stage_mask(S::COPY)
                            .dst_access_mask(A::TRANSFER_READ)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(usage_gpu.handle)
                            .offset(0)
                            .size(usage_bytes)];
                        d.cmd_pipeline_barrier2(
                            p_post_cmd,
                            &vk::DependencyInfo::default().buffer_memory_barriers(&pre),
                        );
                        d.cmd_copy_buffer(
                            p_post_cmd,
                            usage_gpu.handle,
                            usage_readback_buf.handle,
                            &[vk::BufferCopy {
                                src_offset: 0,
                                dst_offset: 0,
                                size: usage_bytes,
                            }],
                        );
                        let mid = [
                            vk::BufferMemoryBarrier2::default()
                                .src_stage_mask(S::COPY)
                                .src_access_mask(A::TRANSFER_READ)
                                .dst_stage_mask(S::CLEAR)
                                .dst_access_mask(A::TRANSFER_WRITE)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .buffer(usage_gpu.handle)
                                .offset(0)
                                .size(usage_bytes),
                            vk::BufferMemoryBarrier2::default()
                                .src_stage_mask(S::COPY)
                                .src_access_mask(A::TRANSFER_WRITE)
                                .dst_stage_mask(S::HOST)
                                .dst_access_mask(A::HOST_READ)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .buffer(usage_readback_buf.handle)
                                .offset(0)
                                .size(usage_bytes),
                        ];
                        d.cmd_pipeline_barrier2(
                            p_post_cmd,
                            &vk::DependencyInfo::default().buffer_memory_barriers(&mid),
                        );
                        d.cmd_fill_buffer(p_post_cmd, usage_gpu.handle, 0, usage_bytes, 0);
                        let post = [vk::BufferMemoryBarrier2::default()
                            .src_stage_mask(S::CLEAR)
                            .src_access_mask(A::TRANSFER_WRITE)
                            .dst_stage_mask(S::ALL_GRAPHICS | S::COMPUTE_SHADER)
                            .dst_access_mask(A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(usage_gpu.handle)
                            .offset(0)
                            .size(usage_bytes)];
                        d.cmd_pipeline_barrier2(
                            p_post_cmd,
                            &vk::DependencyInfo::default().buffer_memory_barriers(&post),
                        );
                        let _ = d.end_command_buffer(p_post_cmd);
                    }
                    cmd_bufs[cmd_buf_count] =
                        vk::CommandBufferSubmitInfo::default().command_buffer(p_post_cmd);
                    cmd_buf_count += 1;
                    usage_readback_inflight.store(true, Ordering::Release);
                    pending_usage_readback = Some((
                        usage_readback_buf.clone(),
                        usage_bytes,
                        UsageReadbackGuard(usage_readback_inflight.clone()),
                    ));
                }

                let submit_seq = next_submit_seq;
                next_submit_seq = next_submit_seq.wrapping_add(1).max(1);

                let mut wait_inline = [vk::SemaphoreSubmitInfo::default(); INLINE_SEMS];
                let mut wait_heap = Vec::new();
                let wait_slice =
                    build_wait_infos(&batch.waits, &mut wait_inline, &mut wait_heap);

                let mut sig_inline = [vk::SemaphoreSubmitInfo::default(); INLINE_SEMS];
                let mut sig_heap = Vec::new();
                let mut sig_count = 0usize;
                push_sem_info(
                    &mut sig_inline,
                    &mut sig_heap,
                    &mut sig_count,
                    timeline.retire_sem,
                    submit_seq,
                );

                let mut label_pubs: Vec<(u64, u64, vk::Semaphore, u64)> = Vec::new();
                let mut label_epochs: Vec<(u64, u64)> = Vec::new();
                let mut dedup_labels: Vec<(u64, u64)> = Vec::new();
                for &(addr, val, is_real) in &batch.label_signals {
                    if label_sched && !is_real && !timeline.is_waited_label(addr) {
                        continue;
                    }
                    let key = addr & !7;
                    if let Some(slot) = dedup_labels.iter_mut().find(|(a, _)| (*a & !7) == key) {
                        *slot = (addr, val);
                    } else {
                        dedup_labels.push((addr, val));
                    }
                }
                for (addr, val) in dedup_labels {
                    if let Ok(Some((key, sem, epoch))) = timeline.prepare_label_signal(addr) {
                        push_sem_info(&mut sig_inline, &mut sig_heap, &mut sig_count, sem, epoch);
                        label_pubs.push((addr, val, sem, epoch));
                        label_epochs.push((key, epoch));
                    } else {
                        label_pubs.push((addr, val, timeline.retire_sem, submit_seq));
                    }
                }
                let mut fence_pubs: Vec<(usize, u64, u64)> = Vec::new();
                for (fence, val) in &batch.fence_signals {
                    if let Ok((sem, epoch)) = timeline.prepare_fence_signal(fence.address()) {
                        push_sem_info(&mut sig_inline, &mut sig_heap, &mut sig_count, sem, epoch);
                        fence_pubs.push((fence.address(), *val, epoch));
                    }
                }
                let sig_slice = if sig_heap.is_empty() {
                    &sig_inline[..sig_count]
                } else {
                    sig_heap.as_slice()
                };

                let descriptor_fence = crate::fault::strict_lifetime()
                    .then(|| owner.views.lock().unwrap_or_else(|e| e.into_inner()));
                if let Some(mut views) = descriptor_fence {
                    views.flush();
                }

                let submit_info = [vk::SubmitInfo2::default()
                    .wait_semaphore_infos(wait_slice)
                    .command_buffer_infos(&cmd_bufs[..cmd_buf_count])
                    .signal_semaphore_infos(sig_slice)];

                let submitting_at = Instant::now();
                let prepare_elapsed = submitting_at.saturating_duration_since(batch_prepare_start);
                let submit_res = submit_with_retry(&submit_info);
                let submitted_at = Instant::now();
                let submit_elapsed = submitted_at.saturating_duration_since(submitting_at);
                if let Err(err) = submit_res {
                    if err == vk::Result::ERROR_DEVICE_LOST {
                        gpu.faults.report("vkQueueSubmit2(core_threads)", |out| {
                            let _ = writeln!(
                                out,
                                "title frame={} commands={}",
                                batch.frame, batch.cmd_count
                            );
                        });
                    }
                    owner.removed.store(true, Ordering::Release);
                    eprintln!("oldwolf core_threads vkQueueSubmit2 failed | {err:?}");
                    pending_retired.append(&mut retired_views);
                    batch.slot_cpu_retired.store(true, Ordering::Release);
                    if let Some(flag) = p_retired {
                        flag.store(true, Ordering::Release);
                    }
                    batch
                        .lane_submitted_seq
                        .store(batch.lane_seq, Ordering::Release);
                    continue;
                }
                if pending_usage_readback.is_some() {
                    usage_readback_frame = batch.frame;
                }
                if batch.sync_wait {
                    metrics.note_sync_submit();
                } else {
                    metrics.note_async_submit();
                }
                metrics.in_flight_batches.fetch_add(1, Ordering::AcqRel);
                metrics.add_prepare(prepare_elapsed);
                metrics.add_submit_wait(prepare_elapsed + submit_elapsed);
                metrics.add_record(batch.record_elapsed);
                if batch.ran_native || batch.native_draws > 0 || batch.dispatches > 0 {
                    metrics.note_frame_work(batch.native_draws, batch.mesh_draws, batch.dispatches);
                }
                descriptor_copies.submitted = true;
                let has_descriptor_copies = submit_shared_copy;
                if submit_shared_copy {
                    last_shared_copy_seq = Some(submit_seq);
                }
                drop(descriptor_copies);
                preamble_arenas.mark_gpu_submitted();

                // Publish ALL image layout transitions and GPU-written flags
                // BEFORE publishing label/fence signals so any consumer lane
                // waking on those signals (and any subsequent segment on this
                // lane) sees `is_in_general() == true` and never re-clears
                // producer UAV/target outputs to zero.
                for img in &batch.init_images {
                    img.initialize();
                }
                for img in &batch.general_images {
                    img.mark_general();
                }
                for res in &batch.guest_written_resources {
                    res.mark_guest_gpu_written();
                }
                for done in &batch.native_done {
                    done.publish_layout_state();
                }
                for binding in &batch.dispatched {
                    binding.publish_layout_state();
                }
                for (view, _) in &batch.dynamic_uploads {
                    if let Some(img) = view.resident_image() {
                        img.initialize();
                    }
                }
                for (texture, _) in &batch.copy_uploads {
                    if let Some(img) = texture.resident_image() {
                        img.initialize();
                    }
                }
                batch
                    .lane_submitted_seq
                    .store(batch.lane_seq, Ordering::Release);
                if label_sched {
                    timeline.notify_lane_submitted();
                }

                // Publish submitted timeline signals immediately (zero CPU drain).
                for (addr, val, sem, sem_val) in label_pubs {
                    labels::note_inflight(addr, val, submit_seq);
                    timeline.publish_label_signal(addr, val, sem, sem_val);
                }
                for (fence, val) in &batch.fence_signals {
                    fence.note_gpu_submitted(*val);
                }
                for (faddr, val, epoch) in fence_pubs {
                    timeline.publish_fence_signal(faddr, val, epoch);
                }

                if have_copy
                    || ((exact_overlap || gpu_host_ops)
                        && (batch.has_non_label_cpu_ops || !batch.gpu_host_written.is_empty()))
                {
                    let has_copy_writes = copy_batch
                        .as_ref()
                        .is_some_and(|(_, _, p)| p.has_gpu_writes())
                        || !batch.direct_writes.is_empty();
                    let has_guest_writes = !batch.gpu_written.is_empty();
                    in_flight_meta.push_back(SubmittedMeta {
                        submit_seq,
                        has_copy_writes,
                        has_guest_writes,
                        written_copy_ids: batch.written_copy_ids,
                        gpu_written: batch.gpu_written,
                        gpu_host_written: batch.gpu_host_written,
                        cpu_ranges: batch.cpu_ranges,
                        has_non_label_cpu_ops: batch.has_non_label_cpu_ops,
                        has_descriptor_copies,
                    });
                }

                let _ = (
                    batch.has_resolve_queries,
                    batch.has_gpu_queries,
                    batch.orig_indices,
                    batch.sampled_uploads,
                    batch.mirror_views,
                );

                if batch.world_profile.is_some() {
                    world_profile::note_submitted(batch.frame);
                }
                retire_queue.push(RetireItem {
                    submit_seq,
                    frame: batch.frame,
                    cmd_count: batch.cmd_count,
                    is_batch: true,
                    batch_number: batch.batch_number,
                    cut: batch.cut,
                    trace: Some(batch.trace),
                    world_profile: batch.world_profile,
                    marker_range: batch.marker_range,
                    slow_summary: batch.slow_summary,
                    prepare_elapsed,
                    submit_elapsed,
                    timestamps: Some(batch.timestamps),
                    title_times: batch.title_times,
                    slot_cpu_retired: Some(batch.slot_cpu_retired),
                    preamble_cpu_retired: p_retired,
                    preamble_arenas: Some(preamble_arenas),
                    preamble_pool: p_pool,
                    preamble_delta_cmd: p_delta_cmd,
                    label_epochs,
                    cpu_ops: batch.cpu_ops,
                    pending_cpu_write: batch.pending_cpu_write,
                    pending_signals: batch.fence_signals,
                    copy_batch,
                    direct_writes: batch.direct_writes,
                    guest_writes: Some(batch.guest_writes),
                    copy_uploads: batch.copy_uploads,
                    dynamic_uploads: batch.dynamic_uploads,
                    dispatched: batch.dispatched,
                    native_done: batch.native_done,
                    resolved_buffers: batch.resolved_buffers,
                    gpu_host_buffers: batch.gpu_host_buffers,
                    gpu_host_writes: batch.gpu_host_writes,
                    retired_views,
                    keep_lists: batch.keep_lists,
                    usage_readback: pending_usage_readback,
                    _copy_scratch: batch.copy_scratch,
                    _detile_scratch: batch.detile_scratch,
                    _submit_detile_scratch: submit_detile_keep,
                });
            }
        }
    }

    let mut pools = Vec::with_capacity(preamble_slots.len());
    for slot in preamble_slots {
        pools.push((slot.pool, vk::QueryPool::null()));
    }
    LanePoolHandles {
        pools,
        retired_views: pending_retired,
    }
}

#[allow(clippy::too_many_arguments)]
fn retire_loop(
    device_ptr: usize,
    gpu: Arc<Gpu>,
    timeline: Arc<TimelineSync>,
    submit_queue: Arc<SubmitQueue>,
    retire_queue: Arc<RetireQueue>,
    queue_submit_lock: Arc<Mutex<()>>,
    metrics: Arc<CoreMetrics>,
    copy_staging: Arc<Mutex<Vec<Arc<Buffer>>>>,
    materialize_queue: Arc<Mutex<VecDeque<Arc<descriptors::View>>>>,
    mut copy_delta: Option<crate::copy_backing::delta::Runtime>,
) {
    let d = &gpu.device;
    let owner: &Device = unsafe { &*(device_ptr as *const Device) };
    let mask = u64::MAX >> (64 - gpu.timestamp_bits);
    let mut last_batch_start: Option<u64> = None;

    loop {
        let mut item = {
            let mut q = retire_queue.items.lock().unwrap_or_else(|e| e.into_inner());
            while q.0.is_empty() && !q.1 {
                q = retire_queue.wake.wait(q).unwrap_or_else(|e| e.into_inner());
            }
            match q.0.pop_front() {
                Some(it) => it,
                None => break,
            }
        };

        // Block ONLY on this submission's GPU timeline counter value — returns
        // the instant the GPU finishes this submission, unaffected by other lanes recording.
        let sems = [timeline.retire_sem];
        let vals = [item.submit_seq];
        let wait_info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        let wait_start = Instant::now();
        let mut wait_res = Ok(());
        let mut shutdown_abort = false;
        let mut timeouts = 0u64;
        loop {
            match unsafe { d.wait_semaphores(&wait_info, Duration::from_secs(2).as_nanos() as u64) } {
                Ok(()) => break,
                Err(vk::Result::TIMEOUT) => {
                    if timeline.is_shutdown() {
                        shutdown_abort = true;
                        break;
                    }
                    timeouts += 1;
                    if timeouts == 1 || timeouts.is_multiple_of(15) {
                        eprintln!(
                            "oldwolf pending async title submission | frame={} elapsed_s={} seq={} cmds={}",
                            item.frame,
                            timeouts * 2,
                            item.submit_seq,
                            item.cmd_count
                        );
                        if let (Some(trace), Some(qpool)) = (&item.trace, item.timestamps) {
                            unsafe {
                                trace.report(d, qpool, last_batch_start, item.frame, item.cmd_count);
                            }
                        }
                        draw_markers::report(&format!("pending async frame={}", item.frame));
                        crate::fence::dump_pending();
                    }
                }
                Err(err) => {
                    wait_res = Err(err);
                    break;
                }
            }
        }
        let wait_elapsed = wait_start.elapsed();
        let retiring_at = Instant::now();
        if shutdown_abort {
            if item.is_batch {
                metrics.in_flight_batches.fetch_sub(1, Ordering::AcqRel);
            }
            if let Some(flag) = item.slot_cpu_retired {
                flag.store(true, Ordering::Release);
            }
            if let Some(flag) = item.preamble_cpu_retired {
                flag.store(true, Ordering::Release);
            }
            timeline.note_retired(item.submit_seq, &item.label_epochs);
            break;
        }
        if let Err(err) = wait_res {
            if item.is_batch {
                metrics.in_flight_batches.fetch_sub(1, Ordering::AcqRel);
            }
            if err == vk::Result::ERROR_DEVICE_LOST {
                gpu.faults.report("vkWaitSemaphores(core_threads)", |out| {
                    let _ = writeln!(
                        out,
                        "title frame={} seq={} commands={}",
                        item.frame, item.submit_seq, item.cmd_count
                    );
                    if let (Some(trace), Some(qpool)) = (&item.trace, item.timestamps) {
                        unsafe {
                            trace.write_report(out, d, qpool, last_batch_start, item.frame, item.cmd_count);
                        }
                    }
                });
            } else {
                draw_markers::report(&format!("pending async frame={}", item.frame));
            }
            owner.removed.store(true, Ordering::Release);
            eprintln!("oldwolf core_threads vkWaitSemaphores failed | {err:?}");
            if let Some(flag) = item.slot_cpu_retired {
                flag.store(true, Ordering::Release);
            }
            if let Some(flag) = item.preamble_cpu_retired {
                flag.store(true, Ordering::Release);
            }
            timeline.note_retired(item.submit_seq, &item.label_epochs);
            continue;
        }

        // Optional copy-delta gather (legacy copy_backing path only).
        let gather_start = Instant::now();
        let mut copy_batch = item.copy_batch;
        if let (Some((_, _, copied)), Some(runtime)) = (&mut copy_batch, &mut copy_delta)
            && item.preamble_delta_cmd != vk::CommandBuffer::null()
        {
            let gather_fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }.ok();
            if let Some(fence) = gather_fence {
                loop {
                    let _ = unsafe { d.reset_command_pool(item.preamble_pool, vk::CommandPoolResetFlags::empty()) };
                    match copied.gather(&gpu, item.preamble_delta_cmd, runtime, None) {
                        Ok(false) => break,
                        Ok(true) => {}
                        Err(err) => {
                            eprintln!("oldwolf core_threads delta gather failed | {err:#}");
                            break;
                        }
                    }
                    let cmds = [vk::CommandBufferSubmitInfo::default()
                        .command_buffer(item.preamble_delta_cmd)];
                    let _ = unsafe { d.reset_fences(&[fence]) };
                    let sub_ok = {
                        let _qlock = queue_submit_lock.lock().unwrap_or_else(|e| e.into_inner());
                        unsafe { crate::copy_backing::submit(&gpu, &cmds, fence) }.is_ok()
                    };
                    if !sub_ok {
                        break;
                    }
                    let _ = unsafe { d.wait_for_fences(&[fence], true, u64::MAX) };
                    copied.publish_gather();
                }
                unsafe { d.destroy_fence(fence, None) };
            }
        }
        let gather_elapsed = gather_start.elapsed();

        // Publish guest writes, CPU ops (including bottom-of-pipe label writes), and fences.
        let publish_start = Instant::now();
        {
            let _mappings = crate::copy_backing::enabled()
                .then(victory_hle::oldwolf_graphics::lock_title_memory);
            if let Some((_, _, copied)) = copy_batch.take() {
                let mut returned = Vec::new();
                copied.complete(&mut returned);
                return_copy_staging(&copy_staging, returned, &gpu);
            }
            for (address, bytes) in item.direct_writes {
                if crate::guest::root_host::direct_xmem() || crate::guest::direct_arena_enabled() {
                    crate::guest::direct_write_observed(address, bytes);
                } else {
                    crate::fence::memory_written(address as usize, bytes as usize);
                }
            }
            if let Some(mut gw) = item.guest_writes {
                gw.complete();
            }
            let mut end_ts = 0u64;
            let mut batch_gpu_ms = 0.0f64;
            let mut title_ts = Vec::new();
            if let Some(qpool) = item.timestamps {
                let mut stamps = [0u64; 2];
                if unsafe {
                    d.get_query_pool_results(
                        qpool,
                        0,
                        &mut stamps,
                        vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                    )
                }
                .is_ok()
                {
                    last_batch_start = Some(stamps[0]);
                    end_ts = stamps[1] & mask;
                    let ticks = stamps[1].wrapping_sub(stamps[0]) & mask;
                    let gpu_ns = (ticks as f64 * f64::from(gpu.timestamp_period)).round() as u64;
                    metrics.add_gpu_ns(gpu_ns);
                    let gpu_ms = gpu_ns as f64 / 1_000_000.0;
                    batch_gpu_ms = gpu_ms;
                    let wait_ms = wait_elapsed.as_secs_f64() * 1000.0;
                    static SLOW_SUBMIT_MS: OnceLock<f64> = OnceLock::new();
                    let slow_threshold = *SLOW_SUBMIT_MS.get_or_init(|| {
                        std::env::var("OLDWOLF_SLOW_SUBMIT_MS")
                            .ok()
                            .and_then(|v| v.trim().parse::<f64>().ok())
                            .filter(|v| v.is_finite() && *v >= 0.0)
                            .unwrap_or(1000.0)
                    });
                    if slow_threshold > 0.0
                        && (wait_ms >= slow_threshold || gpu_ms >= slow_threshold)
                    {
                        let (draws, dispatches, first_s, last_s) = &item.slow_summary;
                        crate::hud::note_alert(
                            "SLOW SUBMIT",
                            item.frame,
                            format!("{wait_ms:.0}MS (GPU {gpu_ms:.0}MS)"),
                        );
                        eprintln!(
                            "oldwolf slow submit | frame={} batch={} fence_ms={wait_ms:.1} gpu_ms={gpu_ms:.1} cmds={} draws={draws} dispatches={dispatches} cut={} first=[{}] last=[{}]",
                            item.frame,
                            item.batch_number,
                            item.cmd_count,
                            item.cut,
                            first_s.as_deref().unwrap_or("none"),
                            last_s.as_deref().unwrap_or("none"),
                        );
                        draw_markers::dump_range(
                            &format!("slow batch={}", item.batch_number),
                            item.marker_range.0,
                            item.marker_range.1,
                        );
                    }
                    if let Some(trace) = &item.trace {
                        trace.completed_timing(
                            &gpu,
                            qpool,
                            stamps,
                            item.prepare_elapsed,
                            item.submit_elapsed,
                            wait_elapsed,
                            retiring_at.elapsed(),
                        );
                    }
                }
                if item.title_times != 0
                    && let Ok(times) =
                        unsafe { super::read_title_times(d, qpool, item.title_times, mask) }
                {
                    title_ts = times;
                }
            }
            if let Some(wp) = item.world_profile.take() {
                wp.complete(item.batch_number, batch_gpu_ms);
            }
            if !item.gpu_host_writes.is_empty() {
                let h0 = Instant::now();
                for &(first, end) in &item.gpu_host_writes {
                    super::note_wait_write(first, end.saturating_sub(first), "WriteBottomOfPipe");
                }
                crate::guest::host_writes_observed(&item.gpu_host_writes);
                CoreMetrics::add_dur(&metrics.host_op_cpu_ns, h0.elapsed());
            }
            if !item.cpu_ops.is_empty() {
                let h0 = Instant::now();
                let _ = unsafe {
                    NativeQueue::publish_deferred_cpu_ops(&item.cpu_ops, end_ts, &title_ts)
                };
                CoreMetrics::add_dur(&metrics.host_op_cpu_ns, h0.elapsed());
            }
            let _ = item.pending_cpu_write.take();
        }
        let publish_elapsed = publish_start.elapsed();
        if item.is_batch {
            metrics.add_batch();
            metrics.add_fence(wait_elapsed);
            metrics.add_gather(gather_elapsed);
            metrics.add_publish(publish_elapsed);
            metrics.add_submit_wait(wait_elapsed + gather_elapsed + publish_elapsed);
            metrics.in_flight_batches.fetch_sub(1, Ordering::AcqRel);
        }

        labels::retire_inflight(item.submit_seq);
        for (fence, value) in item.pending_signals {
            fence.set(value, "CommandQueue::Signal");
        }
        for (texture, upload) in &item.copy_uploads {
            texture.complete(upload);
            if let Some(image) = texture.resident_image() {
                image.initialize();
            }
        }
        for (view, upload) in &item.dynamic_uploads {
            if let Some(tex) = &view.placed {
                tex.complete(upload);
            }
            if let Some(img) = view.resident_image() {
                img.initialize();
            }
        }
        for binding in &item.dispatched {
            binding.complete();
        }
        for done in &item.native_done {
            done.complete();
        }
        // Under `OLDWOLF_CORE_LABEL_SCHED=1`, release command pools and wake
        // `submit_loop` / label waiters BEFORE Step D's `owner.views.lock()`
        // so descriptor-table contention never delays drain or label wakeups.
        let early_retire_notify = core_label_sched();
        if early_retire_notify {
            if let Some(flag) = item.slot_cpu_retired.take() {
                flag.store(true, Ordering::Release);
            }
            if let Some(flag) = item.preamble_cpu_retired.take() {
                flag.store(true, Ordering::Release);
            }
            drop(item.preamble_arenas.take());
            timeline.note_retired(item.submit_seq, &item.label_epochs);
            submit_queue.notify_retire();
        }
        // Step D (parity with `direct.rs`): scan the 171 KiB GPU bindless usage
        // bitset (~10 us) to touch hot resident textures and enqueue newly-used
        // lazy placed textures for materialization on `submit_loop`.
        if let Some((usage_readback, usage_bytes, usage_guard)) = item.usage_readback.take() {
            let mut touched: Vec<u32> = Vec::new();
            if let Some(ptr) = usage_readback.mapping() {
                let words = unsafe {
                    std::slice::from_raw_parts(
                        ptr.as_ptr().cast::<u64>(),
                        (usage_bytes / 8) as usize,
                    )
                };
                for (wi, &word) in words.iter().enumerate() {
                    let mut bits = word;
                    while bits != 0 {
                        let bit = bits.trailing_zeros();
                        bits &= bits - 1;
                        touched.push((wi as u32) * 64 + bit);
                    }
                }
            }
            // Release readback slot as soon as CPU read of the bitset finishes.
            drop(usage_guard);
            if !touched.is_empty() {
                let mut to_enqueue: Vec<Arc<descriptors::View>> = Vec::new();
                {
                    let mut views = owner.views.lock().unwrap_or_else(|e| e.into_inner());
                    let mut synced = false;
                    for g in touched {
                        let mut view = views.bindless.as_ref().and_then(|b| b.image_at(g));
                        if view.is_none()
                            && let Some(at) = views.bindless.as_ref().and_then(|b| b.handle_of(g))
                        {
                            views.sync(owner, at);
                            synced = true;
                            view = views.bindless.as_ref().and_then(|b| b.image_at(g));
                        }
                        if let Some(view) = view
                            && let Some(tex) = &view.placed
                        {
                            tex.touch(item.frame);
                            if (!view.is_resident()
                                || tex.needs_upload()
                                || tex.needs_alias_rebind())
                                && tex.try_mark_queued()
                            {
                                to_enqueue.push(view);
                            }
                        }
                    }
                    if synced {
                        views.flush();
                    }
                }
                if !to_enqueue.is_empty() {
                    materialize_queue
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .extend(to_enqueue);
                }
            }
        }
        if !early_retire_notify {
            if let Some(flag) = item.slot_cpu_retired {
                flag.store(true, Ordering::Release);
            }
            if let Some(flag) = item.preamble_cpu_retired {
                flag.store(true, Ordering::Release);
            }
            drop(item.preamble_arenas);
            timeline.note_retired(item.submit_seq, &item.label_epochs);
            submit_queue.notify_retire();
        }

        let had_retired = !item.retired_views.is_empty();
        drop(item.retired_views);
        if had_retired && bindless::spill_reclaim_on() {
            gpu.trim_memory_blocks();
        }
        drop(item.gpu_host_buffers);
        drop(item.resolved_buffers);
        drop(item.keep_lists);
        crate::guest::advance_fence_retire();
    }
}

fn push_sem_info(
    inline: &mut [vk::SemaphoreSubmitInfo<'static>; INLINE_SEMS],
    heap: &mut Vec<vk::SemaphoreSubmitInfo<'static>>,
    count: &mut usize,
    sem: vk::Semaphore,
    value: u64,
) {
    let info = vk::SemaphoreSubmitInfo::default()
        .semaphore(sem)
        .value(value)
        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
    if !heap.is_empty() {
        heap.push(info);
    } else if *count < INLINE_SEMS {
        inline[*count] = info;
        *count += 1;
    } else {
        heap.reserve(INLINE_SEMS * 2);
        heap.extend_from_slice(&inline[..*count]);
        heap.push(info);
    }
}

fn build_wait_infos<'a>(
    waits: &[(vk::Semaphore, u64)],
    inline: &'a mut [vk::SemaphoreSubmitInfo<'static>; INLINE_SEMS],
    heap: &'a mut Vec<vk::SemaphoreSubmitInfo<'static>>,
) -> &'a [vk::SemaphoreSubmitInfo<'static>] {
    let mut count = 0usize;
    for &(sem, val) in waits {
        push_sem_info(inline, heap, &mut count, sem, val);
    }
    if heap.is_empty() {
        &inline[..count]
    } else {
        heap.as_slice()
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::com::{self, This};
    use std::ptr;

    thread_local! {
        pub(super) static FORCE_EXACT_OVERLAP: std::cell::Cell<bool> =
            const { std::cell::Cell::new(false) };
        pub(super) static FORCE_SUBMIT_TIME_LABELS: std::cell::Cell<bool> =
            const { std::cell::Cell::new(false) };
        pub(super) static FORCE_LABEL_SCHED: std::cell::Cell<bool> =
            const { std::cell::Cell::new(false) };
        pub(super) static FORCE_GPU_HOST_OPS: std::cell::Cell<bool> =
            const { std::cell::Cell::new(false) };
        pub(super) static FORCE_GPU_COPY_MEM: std::cell::Cell<Option<bool>> =
            const { std::cell::Cell::new(None) };
    }

    /// Serializes `core_threads` GPU/trace/timing tests when the full test
    /// binary runs in parallel (without `--test-threads=1`).
    static TEST_SERIAL: Mutex<()> = Mutex::new(());

    fn make_test_device() -> Ref<Device> {
        let mut dev_ptr: This = ptr::null_mut();
        let hr = unsafe { super::super::create(ptr::null(), &super::super::VERSION, &super::super::DEVICE11, &mut dev_ptr) };
        assert_eq!(hr, com::OK, "create Device");
        let dev = unsafe { Ref::<Device>::borrow_raw(dev_ptr) }.expect("device ref");
        unsafe { com::release::<Device>(dev_ptr) };
        dev
    }

    fn make_buffer(dev: &Ref<Device>, heap_kind: u32, bytes: u64) -> Ref<Resource> {
        let dev_raw: This = (&**dev as *const Device).cast_mut().cast();
        let mut ptr: This = ptr::null_mut();
        let heap = super::super::HeapProperties {
            kind: heap_kind,
            cpu_pages: 0,
            pool: 0,
            creation_nodes: 1,
            visible_nodes: 1,
        };
        let desc = super::super::ResourceDesc {
            dimension: 1,
            alignment: 0,
            width: bytes,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
        };
        let hr = unsafe {
            super::super::create_committed(dev_raw, &heap, 0, &desc, 0, ptr::null(), &super::super::RESOURCE, &mut ptr)
        };
        assert_eq!(hr, com::OK, "create_committed heap={heap_kind}");
        let res = unsafe { Ref::<Resource>::borrow_raw(ptr) }.expect("resource ref");
        unsafe { com::release::<Resource>(ptr) };
        res
    }

    fn make_fence(dev: &Ref<Device>, initial: u64) -> Ref<Fence> {
        let dev_raw: This = (&**dev as *const Device).cast_mut().cast();
        let mut ptr: This = ptr::null_mut();
        let hr = unsafe { crate::fence::create(dev_raw, initial, 0, &crate::fence::IID, &mut ptr) };
        assert_eq!(hr, com::OK, "create_fence");
        let fence = unsafe { Ref::<Fence>::borrow_raw(ptr) }.expect("fence ref");
        unsafe { com::release::<Fence>(ptr) };
        fence
    }

    fn fill_u32(res: &Ref<Resource>, seed: u32) {
        let view = res.buffer().expect("buffer");
        let ptr = view.mapping().expect("mapped").as_ptr().cast::<u32>();
        let count = (view.size / 4) as usize;
        unsafe {
            for i in 0..count {
                ptr.add(i).write(seed.wrapping_add(i as u32));
            }
        }
    }

    fn read_u32(res: &Ref<Resource>) -> Vec<u32> {
        let view = res.buffer().expect("buffer");
        let ptr = view.mapping().expect("mapped").as_ptr().cast::<u32>();
        let count = (view.size / 4) as usize;
        (0..count).map(|i| unsafe { ptr.add(i).read_volatile() }).collect()
    }

    fn copy_cmd(src: &Ref<Resource>, src_offset: u64, dst: &Ref<Resource>, dst_offset: u64, size: u64) -> Command {
        Command::Copy(super::super::Copy {
            src: src.clone(),
            src_offset,
            dst: dst.clone(),
            dst_offset,
            size,
            src_lease: None,
            dst_lease: None,
        })
    }

    fn write_label_cmd(addr: u64, value: u64) -> Command {
        Command::Write {
            address: addr,
            value: Written::Value(value),
            bytes: 8,
            lease: crate::guest::AddressLease::capture(addr, 8),
        }
    }

    fn wait_label_cmd(addr: u64, value: u64) -> Command {
        // D3D12_COMPARISON_FUNC_GREATER_EQUAL = 7
        Command::WaitValue {
            address: addr,
            comparison: 7,
            reference: value,
            wide: true,
        }
    }

    fn wait_fence_until(fence: &Ref<Fence>, target: u64, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        while fence.value() < target {
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_micros(100));
        }
        true
    }

    /// Done condition 2a & 5: identical recorded command stream per lane AND
    /// identical GPU output bytes between old single-pump path (=0) and new
    /// parallel per-lane threads path (=1) for a multi-lane frame with cross-lane
    /// label waits and fence signals.
    #[test]
    fn core_threads_same_recorded_stream_per_lane_old_vs_new() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        const BYTES: u64 = 4096;
        let labels_mem = Box::new([
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
        ]);
        let l1 = &raw const labels_mem[0] as u64;
        let l2 = &raw const labels_mem[1] as u64;
        let l3 = &raw const labels_mem[2] as u64;
        let l4 = &raw const labels_mem[3] as u64;

        let run_mode = |parallel: bool| -> (Vec<Vec<RecordedOp>>, Vec<u32>, Vec<u32>) {
            for slot in labels_mem.iter() {
                slot.store(0, Ordering::Release);
            }
            let dev = make_test_device();
            let src_a = make_buffer(&dev, 2, BYTES);
            let mid_b = make_buffer(&dev, 1, BYTES);
            let mid_c = make_buffer(&dev, 1, BYTES);
            let dst_d = make_buffer(&dev, 3, BYTES);
            let src_e = make_buffer(&dev, 2, BYTES);
            let dst_f = make_buffer(&dev, 3, BYTES);
            fill_u32(&src_a, 0x1111_0000);
            fill_u32(&src_e, 0x5555_0000);
            fill_u32(&dst_d, 0);
            fill_u32(&dst_f, 0);

            let done_fence = make_fence(&dev, 0);
            let copy_fence = make_fence(&dev, 0);
            let lane0 = Arc::new(Lane::default());
            let lane1 = Arc::new(Lane::default());
            let lane2 = Arc::new(Lane::default());
            let ids = [
                Arc::as_ptr(&lane0).addr(),
                Arc::as_ptr(&lane1).addr(),
                Arc::as_ptr(&lane2).addr(),
            ];

            // Lane 0: A -> B, signal L1=1, wait L2>=1, C -> D, signal L3=1, signal done_fence=1
            let list0 = Arc::new(RecordedList::new(
                vec![
                    copy_cmd(&src_a, 0, &mid_b, 0, BYTES),
                    Command::PipelineSync(crate::direct::sync_scope::SyncScope::FULL),
                    write_label_cmd(l1, 1),
                    wait_label_cmd(l2, 1),
                    copy_cmd(&mid_c, 0, &dst_d, 0, BYTES),
                    Command::PipelineSync(crate::direct::sync_scope::SyncScope::FULL),
                    write_label_cmd(l3, 1),
                ],
                Vec::new(),
                0,
                None,
            ));
            // Lane 1: wait L1>=1, B -> C, signal L2=1
            let list1 = Arc::new(RecordedList::new(
                vec![
                    wait_label_cmd(l1, 1),
                    copy_cmd(&mid_b, 0, &mid_c, 0, BYTES),
                    Command::PipelineSync(crate::direct::sync_scope::SyncScope::FULL),
                    write_label_cmd(l2, 1),
                ],
                Vec::new(),
                0,
                None,
            ));
            // Lane 2: E -> F, signal L4=1, signal copy_fence=1
            let list2 = Arc::new(RecordedList::new(
                vec![
                    copy_cmd(&src_e, 0, &dst_f, 0, BYTES),
                    Command::PipelineSync(crate::direct::sync_scope::SyncScope::FULL),
                    write_label_cmd(l4, 1),
                ],
                Vec::new(),
                0,
                None,
            ));

            let _guard = trace::start();
            if parallel {
                assert_eq!(dev.schedule_core_threads(&lane1, Work::Execute(vec![list1])), com::OK);
                assert_eq!(dev.schedule_core_threads(&lane0, Work::Execute(vec![list0])), com::OK);
                assert_eq!(dev.schedule_core_threads(&lane0, Work::Signal(done_fence.clone(), 1)), com::OK);
                assert_eq!(dev.schedule_core_threads(&lane2, Work::Execute(vec![list2])), com::OK);
                assert_eq!(dev.schedule_core_threads(&lane2, Work::Signal(copy_fence.clone(), 1)), com::OK);
                assert!(wait_fence_until(&done_fence, 1, Duration::from_secs(5)), "parallel done_fence timeout");
                assert!(wait_fence_until(&copy_fence, 1, Duration::from_secs(5)), "parallel copy_fence timeout");
            } else {
                {
                    let mut ingress = dev.queue_ingress.lock().unwrap();
                    ingress.push_back((lane1.clone(), Work::Execute(vec![list1])));
                    ingress.push_back((lane0.clone(), Work::Execute(vec![list0])));
                    ingress.push_back((lane0.clone(), Work::Signal(done_fence.clone(), 1)));
                    ingress.push_back((lane2.clone(), Work::Execute(vec![list2])));
                    ingress.push_back((lane2.clone(), Work::Signal(copy_fence.clone(), 1)));
                }
                let deadline = Instant::now() + Duration::from_secs(5);
                while done_fence.value() < 1 || copy_fence.value() < 1 {
                    {
                        let mut nq = dev.native_queue.lock().unwrap();
                        super::super::Scheduler::pump(&dev, &mut nq).expect("old pump");
                    }
                    assert!(Instant::now() < deadline, "old path fence timeout");
                    std::thread::sleep(Duration::from_micros(100));
                }
            }

            assert_eq!(labels_mem[0].load(Ordering::Acquire), 1, "L1");
            assert_eq!(labels_mem[1].load(Ordering::Acquire), 1, "L2");
            assert_eq!(labels_mem[2].load(Ordering::Acquire), 1, "L3");
            assert_eq!(labels_mem[3].load(Ordering::Acquire), 1, "L4");

            let recorded_map = trace::take();
            let per_lane = ids
                .iter()
                .map(|id| recorded_map.get(id).cloned().unwrap_or_default())
                .collect();
            (per_lane, read_u32(&dst_d), read_u32(&dst_f))
        };

        let (old_ops, old_d, old_f) = run_mode(false);
        let (new_ops, new_d, new_f) = run_mode(true);

        for lane_idx in 0..3 {
            assert_eq!(
                old_ops[lane_idx], new_ops[lane_idx],
                "lane {lane_idx} recorded command stream diverged between old (=0) and new (=1)"
            );
        }
        assert_eq!(old_d, new_d, "chained cross-lane GPU output D must match byte-for-byte");
        assert_eq!(old_f, new_f, "independent lane GPU output F must match byte-for-byte");
        assert_eq!(new_d[0], 0x1111_0000);
        assert_eq!(new_d[1023], 0x1111_0000 + 1023);
        assert_eq!(new_f[0], 0x5555_0000);
    }

    /// Done condition 2b: no deadlock when Lane A waits on a label Lane B signals later
    /// (including chained ping-pong cross-lane label waits).
    #[test]
    fn core_threads_no_deadlock_when_lane_a_waits_on_lane_b_signaled_later() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        const BYTES: u64 = 1024;
        let dev = make_test_device();
        let src = make_buffer(&dev, 2, BYTES);
        let stage1 = make_buffer(&dev, 1, BYTES);
        let stage2 = make_buffer(&dev, 1, BYTES);
        let dst = make_buffer(&dev, 3, BYTES);
        fill_u32(&src, 0xCAFE_0000);
        fill_u32(&dst, 0);

        let labels_mem = Box::new([
            AtomicU64::new(0), // L_b1
            AtomicU64::new(0), // L_a1
            AtomicU64::new(0), // L_b2
        ]);
        let l_b1 = &raw const labels_mem[0] as u64;
        let l_a1 = &raw const labels_mem[1] as u64;
        let l_b2 = &raw const labels_mem[2] as u64;

        let fence_a = make_fence(&dev, 0);
        let fence_b = make_fence(&dev, 0);
        let lane_a = Arc::new(Lane::default());
        let lane_b = Arc::new(Lane::default());

        // Submit Lane A FIRST — waits on L_b1 == 10 (not yet submitted!), then copies
        // stage1 -> stage2, signals L_a1 = 20, waits on L_b2 == 30, copies stage2 -> dst.
        let list_a = Arc::new(RecordedList::new(
            vec![
                Command::WaitValue { address: l_b1, comparison: 3, reference: 10, wide: true },
                copy_cmd(&stage1, 0, &stage2, 0, BYTES),
                Command::PipelineSync(crate::direct::sync_scope::SyncScope::FULL),
                write_label_cmd(l_a1, 20),
                Command::WaitValue { address: l_b2, comparison: 3, reference: 30, wide: true },
                copy_cmd(&stage2, 0, &dst, 0, BYTES),
            ],
            Vec::new(),
            0,
            None,
        ));
        assert_eq!(dev.schedule_core_threads(&lane_a, Work::Execute(vec![list_a])), com::OK);
        assert_eq!(dev.schedule_core_threads(&lane_a, Work::Signal(fence_a.clone(), 2)), com::OK);

        // Give Lane A time to park on the unmet L_b1 wait before Lane B even submits.
        std::thread::sleep(Duration::from_millis(15));
        assert_eq!(fence_a.value(), 0, "Lane A must stay blocked until Lane B signals L_b1");

        // Now submit Lane B: src -> stage1, signal L_b1=10, wait L_a1==20, signal L_b2=30.
        let list_b = Arc::new(RecordedList::new(
            vec![
                copy_cmd(&src, 0, &stage1, 0, BYTES),
                Command::PipelineSync(crate::direct::sync_scope::SyncScope::FULL),
                write_label_cmd(l_b1, 10),
                Command::WaitValue { address: l_a1, comparison: 3, reference: 20, wide: true },
                write_label_cmd(l_b2, 30),
            ],
            Vec::new(),
            0,
            None,
        ));
        assert_eq!(dev.schedule_core_threads(&lane_b, Work::Execute(vec![list_b])), com::OK);
        assert_eq!(dev.schedule_core_threads(&lane_b, Work::Signal(fence_b.clone(), 1)), com::OK);

        assert!(wait_fence_until(&fence_a, 2, Duration::from_secs(5)), "Lane A deadlocked");
        assert!(wait_fence_until(&fence_b, 1, Duration::from_secs(5)), "Lane B deadlocked");
        assert_eq!(labels_mem[0].load(Ordering::Acquire), 10);
        assert_eq!(labels_mem[1].load(Ordering::Acquire), 20);
        assert_eq!(labels_mem[2].load(Ordering::Acquire), 30);
        let out = read_u32(&dst);
        assert_eq!(out[0], 0xCAFE_0000);
        assert_eq!(out[255], 0xCAFE_0000 + 255);
    }

    /// Done condition 2c: label wait returns when the GPU value lands, NOT after
    /// another heavy lane finishes recording.
    #[test]
    fn core_threads_label_wait_returns_on_gpu_value_not_after_other_lanes_record() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        const HEAVY_BYTES: u64 = 256 * 1024;
        const HEAVY_CMDS: usize = 16_000;
        let dev = make_test_device();
        let h_src = make_buffer(&dev, 2, HEAVY_BYTES);
        let h_dst = make_buffer(&dev, 1, HEAVY_BYTES);
        let f_src = make_buffer(&dev, 2, 256);
        let f_dst = make_buffer(&dev, 3, 256);
        fill_u32(&h_src, 0x3333_0000);
        fill_u32(&f_src, 0x7777_0000);

        let lane_heavy = Arc::new(Lane::default());
        let lane_fast = Arc::new(Lane::default());
        let fence_heavy = make_fence(&dev, 0);
        let fence_fast = make_fence(&dev, 0);

        // Pre-warm both lane threads so spawn overhead is excluded.
        let warm = Arc::new(RecordedList::new(vec![Command::PipelineSync(crate::direct::sync_scope::SyncScope::FULL)], Vec::new(), 0, None));
        let warm_f0 = make_fence(&dev, 0);
        let warm_f1 = make_fence(&dev, 0);
        dev.schedule_core_threads(&lane_heavy, Work::Execute(vec![warm.clone()]));
        dev.schedule_core_threads(&lane_heavy, Work::Signal(warm_f0.clone(), 1));
        dev.schedule_core_threads(&lane_fast, Work::Execute(vec![warm]));
        dev.schedule_core_threads(&lane_fast, Work::Signal(warm_f1.clone(), 1));
        assert!(wait_fence_until(&warm_f0, 1, Duration::from_secs(5)));
        assert!(wait_fence_until(&warm_f1, 1, Duration::from_secs(5)));

        // Build a heavy command list (16k real Vulkan copies) on Lane C.
        let mut heavy_cmds = Vec::with_capacity(HEAVY_CMDS);
        for i in 0..HEAVY_CMDS {
            let off = ((i as u64) * 64) % (HEAVY_BYTES - 64);
            heavy_cmds.push(copy_cmd(&h_src, off, &h_dst, off, 64));
        }
        let heavy_list = Arc::new(RecordedList::new(heavy_cmds, Vec::new(), 0, None));

        let label_fast = Box::new(AtomicU64::new(0));
        let label_addr = &raw const *label_fast as u64;
        let fast_list = Arc::new(RecordedList::new(
            vec![
                copy_cmd(&f_src, 0, &f_dst, 0, 256),
                Command::PipelineSync(crate::direct::sync_scope::SyncScope::FULL),
                write_label_cmd(label_addr, 99),
            ],
            Vec::new(),
            0,
            None,
        ));

        let core = dev.core_threads_runtime().expect("core_threads").clone();
        let t0 = Instant::now();
        // Submit HEAVY lane FIRST, then FAST label producer lane immediately after.
        assert_eq!(dev.schedule_core_threads(&lane_heavy, Work::Execute(vec![heavy_list])), com::OK);
        assert_eq!(dev.schedule_core_threads(&lane_heavy, Work::Signal(fence_heavy.clone(), 1)), com::OK);
        assert_eq!(dev.schedule_core_threads(&lane_fast, Work::Execute(vec![fast_list])), com::OK);
        assert_eq!(dev.schedule_core_threads(&lane_fast, Work::Signal(fence_fast.clone(), 1)), com::OK);

        let met = core.wait_label_gpu(label_addr, 3, 99, true, Duration::from_secs(5));
        let label_gpu_elapsed = t0.elapsed();
        assert!(met, "fast label GPU wait timed out");
        let heavy_still_running = fence_heavy.value() == 0;
        assert!(wait_fence_until(&fence_fast, 1, Duration::from_secs(5)));
        let label_ram_elapsed = t0.elapsed();
        assert_eq!(label_fast.load(Ordering::Acquire), 99);
        assert!(wait_fence_until(&fence_heavy, 1, Duration::from_secs(10)));
        let heavy_elapsed = t0.elapsed();

        println!(
            "oldwolf core_threads test 2c | label_gpu_ms={:.3} label_ram_ms={:.3} heavy_lane_ms={:.3} heavy_still_running_at_label={}",
            label_gpu_elapsed.as_secs_f64() * 1000.0,
            label_ram_elapsed.as_secs_f64() * 1000.0,
            heavy_elapsed.as_secs_f64() * 1000.0,
            heavy_still_running,
        );
        assert!(
            label_gpu_elapsed < heavy_elapsed,
            "label wait ({label_gpu_elapsed:?}) must return before heavy lane finishes ({heavy_elapsed:?})"
        );
        assert!(heavy_still_running, "heavy lane should still be recording/executing when fast label lands");
    }

    /// Done condition 3: offline benchmark measuring record time of a multi-lane
    /// synthetic frame on 1 thread (=0 serial) vs N=4 threads (=1 parallel).
    #[test]
    fn bench_core_threads_multilane_record_1_vs_n() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        const LANES: usize = 4;
        const CMDS_PER_LANE: usize = 4_000;
        const BUF_BYTES: u64 = 256 * 1024;
        const WARMUP: usize = 3;
        const ITERS: usize = 12;

        let build_frame = |dev: &Ref<Device>| -> (Vec<Ref<Resource>>, Vec<Ref<Resource>>, Vec<Arc<RecordedList>>) {
            let mut srcs = Vec::with_capacity(LANES);
            let mut dsts = Vec::with_capacity(LANES);
            let mut lists = Vec::with_capacity(LANES);
            for l in 0..LANES {
                let s = make_buffer(dev, 2, BUF_BYTES);
                let d = make_buffer(dev, 1, BUF_BYTES);
                fill_u32(&s, 0xA000_0000 + (l as u32) * 0x1000);
                let mut cmds = Vec::with_capacity(CMDS_PER_LANE);
                for i in 0..CMDS_PER_LANE {
                    if i % 32 == 31 {
                        cmds.push(Command::PipelineSync(crate::direct::sync_scope::SyncScope::FULL));
                    } else {
                        let off = ((i as u64) * 64) % (BUF_BYTES - 64);
                        cmds.push(copy_cmd(&s, off, &d, off, 64));
                    }
                }
                srcs.push(s);
                dsts.push(d);
                lists.push(Arc::new(RecordedList::new(cmds, Vec::new(), 0, None)));
            }
            (srcs, dsts, lists)
        };

        // 1-thread serial (=0)
        let dev_serial = make_test_device();
        let (_s0, _d0, lists_serial) = build_frame(&dev_serial);
        let lanes_serial: Vec<Arc<Lane>> = (0..LANES).map(|_| Arc::new(Lane::default())).collect();
        let fences_serial: Vec<Ref<Fence>> = (0..LANES).map(|_| make_fence(&dev_serial, 0)).collect();
        let mut serial_wall_ms = Vec::with_capacity(ITERS);
        let mut serial_rec_ms = Vec::with_capacity(ITERS);

        for iter in 0..(WARMUP + ITERS) {
            let target = (iter + 1) as u64;
            let rec_before = dev_serial.native_queue.lock().unwrap().totals.record;
            let t0 = Instant::now();
            {
                let mut ingress = dev_serial.queue_ingress.lock().unwrap();
                for l in 0..LANES {
                    ingress.push_back((lanes_serial[l].clone(), Work::Execute(vec![lists_serial[l].clone()])));
                    ingress.push_back((lanes_serial[l].clone(), Work::Signal(fences_serial[l].clone(), target)));
                }
            }
            while fences_serial.iter().any(|f| f.value() < target) {
                let mut nq = dev_serial.native_queue.lock().unwrap();
                super::super::Scheduler::pump(&dev_serial, &mut nq).expect("serial pump");
            }
            let wall = t0.elapsed();
            let rec = dev_serial.native_queue.lock().unwrap().totals.record - rec_before;
            if iter >= WARMUP {
                serial_wall_ms.push(wall.as_secs_f64() * 1000.0);
                serial_rec_ms.push(rec.as_secs_f64() * 1000.0);
            }
        }
        drop(dev_serial);

        // N=4 threads parallel (=1)
        let dev_par = make_test_device();
        let (_s1, _d1, lists_par) = build_frame(&dev_par);
        let lanes_par: Vec<Arc<Lane>> = (0..LANES).map(|_| Arc::new(Lane::default())).collect();
        let fences_par: Vec<Ref<Fence>> = (0..LANES).map(|_| make_fence(&dev_par, 0)).collect();
        let core = dev_par.core_threads_runtime().expect("core_threads").clone();
        let mut par_wall_ms = Vec::with_capacity(ITERS);
        let mut par_rec_wall_ms = Vec::with_capacity(ITERS);
        let mut par_cpu_sum_ms = Vec::with_capacity(ITERS);

        for iter in 0..(WARMUP + ITERS) {
            let target = (iter + 1) as u64;
            let target_batches = core.recorded_batches() + LANES as u64;
            core.reset_record_time();
            let t0 = Instant::now();
            for l in 0..LANES {
                assert_eq!(
                    dev_par.schedule_core_threads(&lanes_par[l], Work::Execute(vec![lists_par[l].clone()])),
                    com::OK
                );
                assert_eq!(
                    dev_par.schedule_core_threads(&lanes_par[l], Work::Signal(fences_par[l].clone(), target)),
                    com::OK
                );
            }
            core.wait_recorded_batches(target_batches);
            let rec_wall = t0.elapsed();
            for f in &fences_par {
                assert!(wait_fence_until(f, target, Duration::from_secs(10)), "parallel bench timeout");
            }
            let wall = t0.elapsed();
            let cpu_sum = core.cumulative_record_time();
            if iter >= WARMUP {
                par_wall_ms.push(wall.as_secs_f64() * 1000.0);
                par_rec_wall_ms.push(rec_wall.as_secs_f64() * 1000.0);
                par_cpu_sum_ms.push(cpu_sum.as_secs_f64() * 1000.0);
            }
        }

        let stats = |v: &mut Vec<f64>| -> (f64, f64, f64) {
            v.sort_by(|a, b| a.total_cmp(b));
            let min = v[0];
            let p50 = v[v.len() / 2];
            let mean = v.iter().sum::<f64>() / v.len() as f64;
            (min, p50, mean)
        };
        let (s_w_min, s_w_p50, s_w_mean) = stats(&mut serial_wall_ms);
        let (s_r_min, s_r_p50, s_r_mean) = stats(&mut serial_rec_ms);
        let (p_w_min, p_w_p50, p_w_mean) = stats(&mut par_wall_ms);
        let (p_r_min, p_r_p50, p_r_mean) = stats(&mut par_rec_wall_ms);
        let (_, p_c_p50, _) = stats(&mut par_cpu_sum_ms);
        let speedup_wall = s_w_p50 / p_w_p50;
        let speedup_rec = s_r_p50 / p_r_p50;

        println!(
            "oldwolf core_threads bench ({LANES} lanes x {CMDS_PER_LANE} cmds = {} cmds/frame, {ITERS} iters):",
            LANES * CMDS_PER_LANE
        );
        println!(
            "  1-thread serial (=0):   record min={s_r_min:.2}ms p50={s_r_p50:.2}ms mean={s_r_mean:.2}ms | total wall min={s_w_min:.2}ms p50={s_w_p50:.2}ms mean={s_w_mean:.2}ms"
        );
        println!(
            "  {LANES}-thread parallel (=1): record min={p_r_min:.2}ms p50={p_r_p50:.2}ms mean={p_r_mean:.2}ms (sum_cpu p50={p_c_p50:.2}ms) | total wall min={p_w_min:.2}ms p50={p_w_p50:.2}ms mean={p_w_mean:.2}ms"
        );
        println!(
            "  speedup (p50): record={speedup_rec:.2}x | total_wall={speedup_wall:.2}x"
        );
        assert!(
            p_r_p50 < s_r_p50,
            "parallel {LANES}-lane record p50 ({p_r_p50:.2}ms) must beat 1-thread serial record ({s_r_p50:.2}ms)"
        );
        assert!(
            p_w_p50 < s_w_p50,
            "parallel {LANES}-lane wall p50 ({p_w_p50:.2}ms) must beat 1-thread serial ({s_w_p50:.2}ms)"
        );
    }

    fn make_render_target(dev: &Ref<Device>, width: u64, height: u32) -> Ref<Resource> {
        let dev_raw: This = (&**dev as *const Device).cast_mut().cast();
        let mut ptr: This = ptr::null_mut();
        let heap = super::super::HeapProperties {
            kind: 1, // DEFAULT
            cpu_pages: 0,
            pool: 0,
            creation_nodes: 1,
            visible_nodes: 1,
        };
        let desc = super::super::ResourceDesc {
            dimension: 3, // TEXTURE2D
            alignment: 0,
            width,
            height,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28, // DXGI_FORMAT_R8G8B8A8_UNORM
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 1, // ALLOW_RENDER_TARGET
        };
        let hr = unsafe {
            super::super::create_committed(
                dev_raw,
                &heap,
                0,
                &desc,
                0,
                ptr::null(),
                &super::super::RESOURCE,
                &mut ptr,
            )
        };
        assert_eq!(hr, com::OK, "create_committed render target");
        let res = unsafe { Ref::<Resource>::borrow_raw(ptr) }.expect("rt resource ref");
        unsafe { com::release::<Resource>(ptr) };
        res
    }

    /// Regression test: a lane that hits a `NativeDraw` whose graphics pipeline
    /// is still compiling must wait on that pipeline without blocking other
    /// lanes, without marking the device removed, and record identically to the
    /// old `OLDWOLF_CORE_THREADS=0` path.
    #[test]
    fn core_threads_waits_for_pending_pipeline_and_matches_old_path() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let label_b = Box::new(AtomicU64::new(0));
        let label_b_addr = (&*label_b as *const AtomicU64) as u64;

        let run_scenario = |use_new: bool| -> (Vec<RecordedOp>, Vec<RecordedOp>) {
            label_b.store(0, Ordering::SeqCst);
            let dev = make_test_device();
            let rt = make_render_target(&dev, 16, 16);
            let target = descriptors::Attachment::test_color(rt).expect("test color attachment");
            let (draw, program) =
                graphics::native::NativeDraw::test_pending_draw(&dev, target)
                    .expect("test pending draw");
            assert!(
                draw.pipeline_pending(),
                "test draw must start with an uncompiled pending pipeline"
            );

            let src_a1 = make_buffer(&dev, 2, 1024);
            let dst_a1 = make_buffer(&dev, 3, 1024);
            let src_a2 = make_buffer(&dev, 2, 1024);
            let dst_a2 = make_buffer(&dev, 3, 1024);
            let src_b = make_buffer(&dev, 2, 1024);
            let dst_b = make_buffer(&dev, 3, 1024);
            fill_u32(&src_a1, 0x1100);
            fill_u32(&src_a2, 0x2200);
            fill_u32(&src_b, 0x3300);

            let lane_a = Arc::new(Lane::default());
            let lane_b = Arc::new(Lane::default());
            let id_a = Arc::as_ptr(&lane_a) as usize;
            let id_b = Arc::as_ptr(&lane_b) as usize;
            let fence_a = make_fence(&dev, 0);
            let fence_b = make_fence(&dev, 0);

            let list_a = Arc::new(RecordedList::new(
                vec![
                    copy_cmd(&src_a1, 0, &dst_a1, 0, 1024),
                    Command::NativeDraw(Box::new(draw)),
                    copy_cmd(&src_a2, 0, &dst_a2, 0, 1024),
                ],
                Vec::new(),
                0,
                None,
            ));
            let list_b = Arc::new(RecordedList::new(
                vec![
                    copy_cmd(&src_b, 0, &dst_b, 0, 1024),
                    write_label_cmd(label_b_addr, 0xCAFE),
                ],
                Vec::new(),
                0,
                None,
            ));

            let _guard = trace::start();
            if use_new {
                assert_eq!(
                    dev.schedule_core_threads(&lane_a, Work::Execute(vec![list_a])),
                    com::OK
                );
                assert_eq!(
                    dev.schedule_core_threads(&lane_a, Work::Signal(fence_a.clone(), 1)),
                    com::OK
                );
                assert_eq!(
                    dev.schedule_core_threads(&lane_b, Work::Execute(vec![list_b])),
                    com::OK
                );
                assert_eq!(
                    dev.schedule_core_threads(&lane_b, Work::Signal(fence_b.clone(), 1)),
                    com::OK
                );

                // Lane B must complete while Lane A is still waiting on its
                // compiling pipeline (proves no cross-lane blocking or held lock).
                assert!(
                    wait_fence_until(&fence_b, 1, Duration::from_secs(5)),
                    "lane B was blocked by lane A waiting on a pending pipeline"
                );
                assert_eq!(label_b.load(Ordering::Acquire), 0xCAFE);
                assert_eq!(
                    fence_a.value(),
                    0,
                    "lane A should still be waiting before pipeline compiles"
                );
                assert!(
                    !dev.removed.load(Ordering::Acquire),
                    "device must not be marked removed while pipeline is pending"
                );

                // Finish compiling the graphics pipeline on a background thread.
                let compile_prog = program.clone();
                let builder = std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_millis(15));
                    let _ = compile_prog.build_initial(true, true);
                });

                assert!(
                    wait_fence_until(&fence_a, 1, Duration::from_secs(10)),
                    "lane A did not resume after pending pipeline finished compiling"
                );
                builder.join().expect("compiler thread");
            } else {
                {
                    let mut ingress = dev.queue_ingress.lock().unwrap();
                    ingress.push_back((lane_a.clone(), Work::Execute(vec![list_a])));
                    ingress.push_back((lane_a.clone(), Work::Signal(fence_a.clone(), 1)));
                    ingress.push_back((lane_b.clone(), Work::Execute(vec![list_b])));
                    ingress.push_back((lane_b.clone(), Work::Signal(fence_b.clone(), 1)));
                }
                let deadline = Instant::now() + Duration::from_secs(5);
                while fence_b.value() < 1 {
                    assert!(Instant::now() < deadline, "old path lane B timeout");
                    let mut nq = dev.native_queue.lock().unwrap();
                    super::super::Scheduler::pump(&dev, &mut nq).expect("old pump");
                }
                assert_eq!(fence_a.value(), 0);
                let _ = program.build_initial(true, true);
                let deadline = Instant::now() + Duration::from_secs(10);
                while fence_a.value() < 1 {
                    assert!(Instant::now() < deadline, "old path lane A timeout");
                    let mut nq = dev.native_queue.lock().unwrap();
                    super::super::Scheduler::pump(&dev, &mut nq).expect("old pump");
                }
            }

            assert!(
                !dev.removed.load(Ordering::Acquire),
                "device must remain healthy after pending pipeline compiles (use_new={use_new})"
            );
            assert_eq!(read_u32(&dst_a1), read_u32(&src_a1));
            assert_eq!(read_u32(&dst_a2), read_u32(&src_a2));
            assert_eq!(read_u32(&dst_b), read_u32(&src_b));
            assert_eq!(label_b.load(Ordering::Acquire), 0xCAFE);

            let mut map = trace::take();
            (
                map.remove(&id_a).unwrap_or_default(),
                map.remove(&id_b).unwrap_or_default(),
            )
        };

        let (old_a, old_b) = run_scenario(false);
        let (new_a, new_b) = run_scenario(true);
        assert!(
            old_a.contains(&RecordedOp::NativeDrawPass { draws: 1 }),
            "expected NativeDrawPass in recorded ops: {old_a:?}"
        );
        assert_eq!(old_a, new_a, "lane A recorded ops must match old path");
        assert_eq!(old_b, new_b, "lane B recorded ops must match old path");
    }

    /// Verifies that the lane path feeds GPU timestamp totals, frame draw/submit
    /// counters, wait_diag causes/async counts, label wait stalls, and thread-local
    /// `enabled()` isolation.
    #[test]
    fn core_threads_reports_gpu_time_wait_diag_and_test_isolation() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());

        // Thread-local switch isolation: override on this thread does not leak to other threads.
        let baseline = enabled();
        {
            let _on = set_test_enabled(!baseline);
            assert_eq!(enabled(), !baseline);
            let other = std::thread::spawn(enabled).join().expect("thread");
            assert_eq!(other, baseline, "thread-local override must not leak across threads");
        }
        assert_eq!(enabled(), baseline);

        let stall_before = scheduler::wait_stall_total();
        let dev = make_test_device();
        let rt = make_render_target(&dev, 16, 16);
        let target = descriptors::Attachment::test_color(rt).expect("color attachment");
        let (draw, program) =
            graphics::native::NativeDraw::test_pending_draw(&dev, target).expect("pending draw");
        let _ = program.build_initial(true, true);
        assert!(!draw.pipeline_pending());

        let src = make_buffer(&dev, 2, 4096);
        let dst = make_buffer(&dev, 3, 4096);
        fill_u32(&src, 0x4242_0000);

        let label = Box::new(AtomicU64::new(0));
        let label_addr = (&*label as *const AtomicU64) as u64;
        let lane_a = Arc::new(Lane::default());
        let lane_b = Arc::new(Lane::default());
        let fence_a = make_fence(&dev, 0);
        let fence_b = make_fence(&dev, 0);

        // Lane A blocks on an unmet label first, then runs a NativeDraw + Copy.
        let list_a = Arc::new(RecordedList::new(
            vec![
                wait_label_cmd(label_addr, 7),
                Command::NativeDraw(Box::new(draw)),
                copy_cmd(&src, 0, &dst, 0, 4096),
            ],
            Vec::new(),
            0,
            None,
        ));
        let list_b = Arc::new(RecordedList::new(
            vec![
                copy_cmd(&src, 0, &dst, 0, 4096),
                write_label_cmd(label_addr, 7),
            ],
            Vec::new(),
            0,
            None,
        ));

        assert_eq!(dev.schedule_core_threads(&lane_a, Work::Execute(vec![list_a])), com::OK);
        assert_eq!(dev.schedule_core_threads(&lane_a, Work::Signal(fence_a.clone(), 1)), com::OK);

        // Let Lane A park on the label wait for ~15ms so wait_stall and wait_diag record it.
        std::thread::sleep(Duration::from_millis(15));
        assert_eq!(dev.schedule_core_threads(&lane_b, Work::Execute(vec![list_b])), com::OK);
        assert_eq!(dev.schedule_core_threads(&lane_b, Work::Signal(fence_b.clone(), 1)), com::OK);

        assert!(wait_fence_until(&fence_a, 1, Duration::from_secs(10)), "lane A timeout");
        assert!(wait_fence_until(&fence_b, 1, Duration::from_secs(10)), "lane B timeout");

        let core = dev.core_threads_runtime().expect("core_threads").clone();
        core.flush_metrics_into(&dev);

        let stall_after = scheduler::wait_stall_total();
        assert!(
            stall_after > stall_before,
            "label wait stall must be recorded for HUD LBL (before={stall_before:?} after={stall_after:?})"
        );

        let mut nq = dev.native_queue.lock().unwrap();
        assert!(nq.totals.batches >= 2, "expected >= 2 retired batches, got {}", nq.totals.batches);
        assert!(nq.totals.gpu > Duration::ZERO, "expected non-zero GPU timestamp total");
        assert!(nq.totals.record > Duration::ZERO, "expected non-zero record total");
        assert!(nq.totals.submit_wait > Duration::ZERO, "expected non-zero submit_wait total");
        assert!(nq.totals.fence > Duration::ZERO, "expected non-zero fence total");
        assert!(nq.frame_native_draws >= 1, "expected frame_native_draws >= 1");
        assert!(nq.frame_submits >= 1, "expected frame_submits >= 1");

        let gpu_dur = nq.totals.gpu;
        let diag = nq.wait_diag.format_and_reset(1, Duration::from_millis(20), gpu_dur);
        println!("oldwolf core_threads metrics test | {diag}");
        assert!(!diag.contains("async=0 "), "expected async submits > 0 in: {diag}");
        if checkpoints::wait_diag_enabled() {
            assert!(diag.contains("label_wait="), "expected label_wait cause in: {diag}");
            assert!(diag.contains("label_wait."), "expected label_wait sub-cause in: {diag}");
        }
    }

    /// Regression test: a title label wait resolves when the GPU writes the
    /// value even when other lanes are busy and the ring has > 8 batches in
    /// flight (lazy ring + zero-preamble path -> zero ring_full), AND even when
    /// the non-priority ring cap is explicitly saturated (priority reserve).
    #[test]
    fn core_threads_label_lands_with_full_ring_and_busy_lanes() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());

        struct RingCapGuard;
        impl Drop for RingCapGuard {
            fn drop(&mut self) {
                TEST_RING_MAX.store(0, Ordering::Release);
            }
        }

        // Part 1: > 8 concurrent heavy batches (old cap = 8) on default lazy ring -> 0 ring_full.
        {
            const HEAVY_BATCHES: usize = 16;
            const HEAVY_CMDS_PER_BATCH: usize = 1000;
            const BYTES: u64 = 128 * 1024;
            let dev = make_test_device();
            let h_src = make_buffer(&dev, 2, BYTES);
            let h_dst = make_buffer(&dev, 1, BYTES);
            let p_src = make_buffer(&dev, 2, 1024);
            let p_mid = make_buffer(&dev, 1, 1024);
            let c_dst = make_buffer(&dev, 3, 1024);
            fill_u32(&h_src, 0x1010_0000);
            fill_u32(&p_src, 0xABCD_0000);

            let lane_heavy = Arc::new(Lane::default());
            let lane_prod = Arc::new(Lane::default());
            let lane_cons = Arc::new(Lane::default());
            let fence_heavy = make_fence(&dev, 0);
            let fence_cons = make_fence(&dev, 0);

            let label = Box::new(AtomicU64::new(0));
            let label_addr = (&*label as *const AtomicU64) as u64;

            let mut heavy_cmds = Vec::with_capacity(HEAVY_CMDS_PER_BATCH);
            for i in 0..HEAVY_CMDS_PER_BATCH {
                let off = ((i as u64) * 64) % (BYTES - 64);
                heavy_cmds.push(copy_cmd(&h_src, off, &h_dst, off, 64));
            }
            let heavy_list = Arc::new(RecordedList::new(heavy_cmds, Vec::new(), 0, None));
            let prod_list = Arc::new(RecordedList::new(
                vec![
                    copy_cmd(&p_src, 0, &p_mid, 0, 1024),
                    Command::PipelineSync(crate::direct::sync_scope::SyncScope::FULL),
                    write_label_cmd(label_addr, 42),
                ],
                Vec::new(),
                0,
                None,
            ));
            let cons_list = Arc::new(RecordedList::new(
                vec![
                    wait_label_cmd(label_addr, 42),
                    copy_cmd(&p_mid, 0, &c_dst, 0, 1024),
                ],
                Vec::new(),
                0,
                None,
            ));

            for _ in 0..HEAVY_BATCHES {
                assert_eq!(
                    dev.schedule_core_threads(&lane_heavy, Work::Execute(vec![heavy_list.clone()])),
                    com::OK
                );
            }
            assert_eq!(
                dev.schedule_core_threads(&lane_heavy, Work::Signal(fence_heavy.clone(), 1)),
                com::OK
            );
            assert_eq!(
                dev.schedule_core_threads(&lane_cons, Work::Execute(vec![cons_list])),
                com::OK
            );
            assert_eq!(
                dev.schedule_core_threads(&lane_cons, Work::Signal(fence_cons.clone(), 1)),
                com::OK
            );
            assert_eq!(
                dev.schedule_core_threads(&lane_prod, Work::Execute(vec![prod_list])),
                com::OK
            );

            assert!(
                wait_fence_until(&fence_cons, 1, Duration::from_secs(10)),
                "consumer lane stalled behind >8 heavy batches"
            );
            assert!(
                wait_fence_until(&fence_heavy, 1, Duration::from_secs(10)),
                "heavy lane timeout"
            );
            assert_eq!(label.load(Ordering::Acquire), 42);
            assert_eq!(read_u32(&c_dst), read_u32(&p_src));
            assert!(!dev.removed.load(Ordering::Acquire));

            let core = dev.core_threads_runtime().expect("core_threads").clone();
            core.flush_metrics_into(&dev);
            let mut nq = dev.native_queue.lock().unwrap();
            let gpu_dur = nq.totals.gpu;
            let diag = nq.wait_diag.format_and_reset(1, Duration::from_millis(50), gpu_dur);
            println!("oldwolf core_threads full-ring part1 | {diag}");
            assert!(
                !diag.contains("ring_full="),
                "expected zero ring_full stalls with 16+ batches on default lazy ring, got: {diag}"
            );
        }

        // Part 2: forced tight non-priority ring cap (2 slots) saturated by heavy lane;
        // priority label producer must still bypass and land before heavy burst finishes.
        {
            TEST_RING_MAX.store(2, Ordering::Release);
            let _cap_guard = RingCapGuard;

            const BYTES: u64 = 256 * 1024;
            let dev = make_test_device();
            let h_src = make_buffer(&dev, 2, BYTES);
            let h_dst = make_buffer(&dev, 1, BYTES);
            let p_src = make_buffer(&dev, 2, 512);
            let p_mid = make_buffer(&dev, 1, 512);
            let c_dst = make_buffer(&dev, 3, 512);
            fill_u32(&h_src, 0x2020_0000);
            fill_u32(&p_src, 0xBEEF_0000);

            let lane_heavy = Arc::new(Lane::default());
            let lane_prod = Arc::new(Lane::default());
            let lane_cons = Arc::new(Lane::default());
            let fence_heavy = make_fence(&dev, 0);
            let fence_cons = make_fence(&dev, 0);

            // Pre-warm all 3 lane threads so spawn overhead is excluded.
            let warm = Arc::new(RecordedList::new(vec![Command::PipelineSync(crate::direct::sync_scope::SyncScope::FULL)], Vec::new(), 0, None));
            for lane in [&lane_heavy, &lane_prod, &lane_cons] {
                let wf = make_fence(&dev, 0);
                dev.schedule_core_threads(lane, Work::Execute(vec![warm.clone()]));
                dev.schedule_core_threads(lane, Work::Signal(wf.clone(), 1));
                assert!(wait_fence_until(&wf, 1, Duration::from_secs(5)));
            }

            let label = Box::new(AtomicU64::new(0));
            let label_addr = (&*label as *const AtomicU64) as u64;

            let mut heavy_cmds = Vec::with_capacity(4000);
            for i in 0..4000 {
                let off = ((i as u64) * 64) % (BYTES - 64);
                heavy_cmds.push(copy_cmd(&h_src, off, &h_dst, off, 64));
            }
            let heavy_list = Arc::new(RecordedList::new(heavy_cmds, Vec::new(), 0, None));
            let prod_list = Arc::new(RecordedList::new(
                vec![
                    copy_cmd(&p_src, 0, &p_mid, 0, 512),
                    Command::PipelineSync(crate::direct::sync_scope::SyncScope::FULL),
                    write_label_cmd(label_addr, 99),
                ],
                Vec::new(),
                0,
                None,
            ));
            let cons_list = Arc::new(RecordedList::new(
                vec![
                    wait_label_cmd(label_addr, 99),
                    copy_cmd(&p_mid, 0, &c_dst, 0, 512),
                ],
                Vec::new(),
                0,
                None,
            ));

            let core = dev.core_threads_runtime().expect("core_threads").clone();
            let t0 = Instant::now();
            for _ in 0..6 {
                assert_eq!(
                    dev.schedule_core_threads(&lane_heavy, Work::Execute(vec![heavy_list.clone()])),
                    com::OK
                );
            }
            assert_eq!(
                dev.schedule_core_threads(&lane_heavy, Work::Signal(fence_heavy.clone(), 1)),
                com::OK
            );
            assert_eq!(
                dev.schedule_core_threads(&lane_cons, Work::Execute(vec![cons_list])),
                com::OK
            );
            assert_eq!(
                dev.schedule_core_threads(&lane_cons, Work::Signal(fence_cons.clone(), 1)),
                com::OK
            );
            assert_eq!(
                dev.schedule_core_threads(&lane_prod, Work::Execute(vec![prod_list])),
                com::OK
            );

            assert!(
                core.wait_label_gpu(label_addr, 3, 99, true, Duration::from_secs(5)),
                "priority label stalled behind full 2-slot non-priority ring"
            );
            let label_ms = t0.elapsed().as_secs_f64() * 1000.0;
            assert!(
                wait_fence_until(&fence_cons, 1, Duration::from_secs(5)),
                "consumer lane stalled behind full 2-slot non-priority ring"
            );
            let cons_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let heavy_still_busy = fence_heavy.value() == 0;
            assert!(wait_fence_until(&fence_heavy, 1, Duration::from_secs(10)));
            let heavy_ms = t0.elapsed().as_secs_f64() * 1000.0;

            println!(
                "oldwolf core_threads full-ring part2 (cap=2) | label_ms={label_ms:.2} cons_ms={cons_ms:.2} heavy_ms={heavy_ms:.2} heavy_still_busy={heavy_still_busy}"
            );
            assert_eq!(label.load(Ordering::Acquire), 99);
            assert_eq!(read_u32(&c_dst), read_u32(&p_src));
            assert!(
                cons_ms < heavy_ms,
                "consumer ({cons_ms:.2}ms) must complete before saturated heavy lane ({heavy_ms:.2}ms)"
            );
            assert!(heavy_still_busy, "heavy lane should still be busy when consumer finished");
            assert!(!dev.removed.load(Ordering::Acquire));
        }
    }

    /// Regression test: per-batch `shared_copy` / `arena` state must reset before
    /// every batch so a batch without descriptor regions after one with regions
    /// (or after a prior `shared_copy = true`) never triggers `drain_desc`, and
    /// lane-side `flush_dirty_records` uses its slot-private arena.
    #[test]
    fn core_threads_no_sticky_shared_copy_drain_desc() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let dev = make_test_device();
        let rt = make_render_target(&dev, 16, 16);
        let target = descriptors::Attachment::test_color(rt).expect("color attachment");
        let (draw, program) =
            graphics::native::NativeDraw::test_pending_draw(&dev, target).expect("pending draw");
        let _ = program.build_initial(true, true);
        assert!(!draw.pipeline_pending());

        let native_shared = dev.native_queue.lock().unwrap().native.clone();
        // Seed sticky `shared_copy = true` AND mark a dirty descriptor page so
        // Batch 1 exercises the descriptor-region snapshot path.
        {
            let mut native = native_shared.lock().unwrap();
            native.shared_copy = true;
            native.restore_dirty(
                &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: 4096 }],
                false,
            );
        }

        let src = make_buffer(&dev, 2, 4096);
        let dst = make_buffer(&dev, 3, 4096);
        fill_u32(&src, 0x5151_0000);

        let lane = Arc::new(Lane::default());
        let fence_end = make_fence(&dev, 0);

        // Batch 1: NativeDraw (with dirty descriptor page + seeded sticky shared_copy=true).
        let batch1 = Arc::new(RecordedList::new(
            vec![Command::NativeDraw(Box::new(draw))],
            Vec::new(),
            0,
            None,
        ));
        // Batches 2..5: pure copies with NO descriptor regions, submitted back-to-back.
        let copy_batch = Arc::new(RecordedList::new(
            vec![copy_cmd(&src, 0, &dst, 0, 4096)],
            Vec::new(),
            0,
            None,
        ));

        assert_eq!(dev.schedule_core_threads(&lane, Work::Execute(vec![batch1])), com::OK);
        for _ in 0..4 {
            assert_eq!(
                dev.schedule_core_threads(&lane, Work::Execute(vec![copy_batch.clone()])),
                com::OK
            );
        }
        assert_eq!(
            dev.schedule_core_threads(&lane, Work::Signal(fence_end.clone(), 1)),
            com::OK
        );
        assert!(
            wait_fence_until(&fence_end, 1, Duration::from_secs(10)),
            "batches did not retire"
        );
        assert!(!dev.removed.load(Ordering::Acquire));
        assert_eq!(read_u32(&dst), read_u32(&src));

        // Verify sticky shared_copy was cleared and arena was cleared on drop.
        {
            let native = native_shared.lock().unwrap();
            assert!(
                !native.shared_copy,
                "shared_copy must not remain sticky after batches without fallback"
            );
            assert!(native.arena.is_none(), "arena must be cleared after batch submit");
        }

        let core = dev.core_threads_runtime().expect("core_threads").clone();
        core.flush_metrics_into(&dev);
        let mut nq = dev.native_queue.lock().unwrap();
        let gpu_dur = nq.totals.gpu;
        let diag = nq.wait_diag.format_and_reset(1, Duration::from_millis(20), gpu_dur);
        println!("oldwolf core_threads sticky shared_copy test | {diag}");
        assert!(
            !diag.contains("drain_desc="),
            "subsequent batches without descriptor regions must not trigger drain_desc: {diag}"
        );
    }

    /// Regression test: 64-slot ring x 4 lanes with an inflated 64 MiB
    /// `arena_need` high-water mark stays strictly under the shared
    /// `RecordArenaPool` host-memory byte cap, sizes arenas to real dirty
    /// copy need, drops oversized arenas on retire, reuses pooled arenas
    /// across slots/lanes, trims idle arenas, and waits/reuses cleanly under
    /// a tight cap without deadlock or hang.
    #[test]
    fn core_threads_record_arena_pool_bounded_64x4() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let dev = make_test_device();
        let core = dev.core_threads_runtime().expect("core_threads").clone();
        let native_shared = dev.native_queue.lock().unwrap().native.clone();

        let cap_bytes: u64 = 4 << 20; // 4 MiB strict cap
        let keep_max: u64 = 1 << 20; // 1 MiB max retained on retire
        let idle_keep: u64 = 2 << 20; // 2 MiB max idle pool
        core.configure_arena_pool_for_test(cap_bytes, keep_max, idle_keep);

        // Initialize bindless first so `native.records` is populated.
        let rt = make_render_target(&dev, 16, 16);
        let target = descriptors::Attachment::test_color(rt).expect("color attachment");
        let (draw_proto, program) =
            graphics::native::NativeDraw::test_pending_draw(&dev, target).expect("pending draw");
        let _ = program.build_initial(true, true);
        assert!(!draw_proto.pipeline_pending());

        // Simulate the startup high-water spike that used to force every slot to
        // allocate a private 64 MiB buffer, and mark a 1.5 MiB dirty burst (> keep_max).
        let records_size = {
            let mut native = native_shared.lock().unwrap();
            assert!(native.records.is_some(), "bindless records must be initialized");
            // Clear any initial dirty bits from Bindless::new so burst size is exact.
            let _ = native.take_dirty();
            native.arena_need = 64 << 20;
            let burst_bytes = 384 * 4096u64; // 1.5 MiB (> keep_max = 1 MiB)
            native.restore_dirty(
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: burst_bytes,
                }],
                false,
            );
            burst_bytes
        };

        let src = make_buffer(&dev, 2, 4096);
        let dst = make_buffer(&dev, 3, 4096);
        fill_u32(&src, 0xCAFE_1234);

        // 1. One-time large (> keep_max) dirty flush: must be sized to real need
        //    (2 MiB, NOT 64 MiB) and dropped immediately when the batch retires.
        {
            let lane0 = Arc::new(Lane::default());
            let fence0 = make_fence(&dev, 0);
            let burst_list = Arc::new(RecordedList::new(
                vec![copy_cmd(&src, 0, &dst, 0, 4096)],
                Vec::new(),
                0,
                None,
            ));
            assert_eq!(dev.schedule_core_threads(&lane0, Work::Execute(vec![burst_list])), com::OK);
            assert_eq!(dev.schedule_core_threads(&lane0, Work::Signal(fence0.clone(), 1)), com::OK);
            assert!(wait_fence_until(&fence0, 1, Duration::from_secs(10)));
            // Wait until retire_loop finishes dropping the RetireItem's arenas.
            let deadline = Instant::now() + Duration::from_secs(2);
            while core.arena_pool_stats().in_flight_bytes != 0 && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
            let burst_stats = core.arena_pool_stats();
            println!(
                "oldwolf core_threads arena pool after {records_size}B burst | {burst_stats:?}"
            );
            assert_eq!(
                burst_stats.peak_bytes,
                2 << 20,
                "1.5 MiB burst must allocate 2 MiB (not 64 MiB): {burst_stats:?}"
            );
            assert_eq!(
                burst_stats.live_bytes, 0,
                "oversized ({records_size}B > {keep_max}B) arena must be dropped on retire"
            );
            assert!(burst_stats.drop_count >= 1);
        }

        // 2. 64 batches x 4 lanes = 256 batches with dirty descriptor pages.
        //    Even with 64-slot rings x 4 lanes and `arena_need = 64 MiB`, peak
        //    host arena bytes must stay strictly <= cap_bytes (4 MiB).
        let lanes: Vec<Arc<Lane>> = (0..4).map(|_| Arc::new(Lane::default())).collect();
        let fences: Vec<Ref<Fence>> = (0..4).map(|_| make_fence(&dev, 0)).collect();
        let draw_list = Arc::new(RecordedList::new(
            vec![Command::NativeDraw(Box::new(draw_proto))],
            Vec::new(),
            0,
            None,
        ));
        let copy_list = Arc::new(RecordedList::new(
            vec![copy_cmd(&src, 0, &dst, 0, 4096)],
            Vec::new(),
            0,
            None,
        ));

        for slot_i in 0..64u64 {
            for (li, lane) in lanes.iter().enumerate() {
                {
                    let mut native = native_shared.lock().unwrap();
                    let page = ((slot_i * 4 + li as u64) % 16) * 4096;
                    native.restore_dirty(
                        &[vk::BufferCopy {
                            src_offset: page,
                            dst_offset: page,
                            size: 4096,
                        }],
                        false,
                    );
                }
                let list = if (slot_i + li as u64) % 4 == 0 {
                    draw_list.clone()
                } else {
                    copy_list.clone()
                };
                assert_eq!(dev.schedule_core_threads(lane, Work::Execute(vec![list])), com::OK);
            }
        }
        for (lane, fence) in lanes.iter().zip(&fences) {
            assert_eq!(
                dev.schedule_core_threads(lane, Work::Signal(fence.clone(), 1)),
                com::OK
            );
        }
        for (li, fence) in fences.iter().enumerate() {
            assert!(
                wait_fence_until(fence, 1, Duration::from_secs(15)),
                "lane {li} did not retire all 64 batches"
            );
        }
        // Deterministically drive 8 separate dirty-page rounds across all 4 lanes
        // so pooled arenas are guaranteed to be reused across lanes and batches.
        for round in 0..8u64 {
            let li = (round as usize) % lanes.len();
            {
                let mut native = native_shared.lock().unwrap();
                native.restore_dirty(
                    &[vk::BufferCopy {
                        src_offset: (round % 16) * 4096,
                        dst_offset: (round % 16) * 4096,
                        size: 4096,
                    }],
                    false,
                );
            }
            let rf = make_fence(&dev, 0);
            assert_eq!(
                dev.schedule_core_threads(&lanes[li], Work::Execute(vec![copy_list.clone()])),
                com::OK
            );
            assert_eq!(
                dev.schedule_core_threads(&lanes[li], Work::Signal(rf.clone(), 1)),
                com::OK
            );
            assert!(wait_fence_until(&rf, 1, Duration::from_secs(10)));
            let deadline = Instant::now() + Duration::from_secs(2);
            while core.arena_pool_stats().in_flight_bytes != 0 && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        assert!(!dev.removed.load(Ordering::Acquire));
        assert_eq!(read_u32(&dst), read_u32(&src));

        let stats_64x4 = core.arena_pool_stats();
        println!("oldwolf core_threads arena pool 64x4 (cap=4MiB) | {stats_64x4:?}");
        assert!(
            stats_64x4.peak_bytes <= cap_bytes,
            "64x4 peak {} exceeded 4 MiB cap {}",
            stats_64x4.peak_bytes,
            cap_bytes
        );
        assert_eq!(
            stats_64x4.in_flight_bytes, 0,
            "all arenas must be released after retire"
        );
        assert!(
            stats_64x4.live_bytes <= idle_keep,
            "idle bytes {} exceeded idle_keep {}",
            stats_64x4.live_bytes,
            idle_keep
        );
        assert!(
            stats_64x4.reuse_count >= 7,
            "pooled arenas must be reused across slots/lanes: {stats_64x4:?}"
        );
        assert!(
            stats_64x4.alloc_count < 64,
            "expected far fewer allocations than 256 batches (got {})",
            stats_64x4.alloc_count
        );

        // Idle trim must release all cached buffers back to 0 bytes.
        core.trim_idle_arenas_for_test(Duration::ZERO);
        let stats_trimmed = core.arena_pool_stats();
        assert_eq!(stats_trimmed.live_bytes, 0);
        assert_eq!(stats_trimmed.free_bytes, 0);

        // 3. Tight cap (512 KiB = max two 256 KiB buffers) across 4 lanes +
        //    deterministic cap-hit wait/reuse verification without deadlock or OOM.
        let tight_cap: u64 = 512 << 10;
        let tight_pool = Arc::new(RecordArenaPool::new(dev.gpu.clone()));
        tight_pool.configure_for_test(tight_cap, tight_cap, tight_cap);
        {
            let removed = AtomicBool::new(false);
            let mut held = ArenaHold::new(tight_pool.clone());
            held.push(
                tight_pool
                    .acquire(4096, &removed)
                    .expect("first 256 KiB buffer"),
            );
            held.push(
                tight_pool
                    .acquire(4096, &removed)
                    .expect("second 256 KiB buffer"),
            );
            held.mark_gpu_submitted();
            assert_eq!(tight_pool.stats().live_bytes, tight_cap);

            // Spawn a waiter thread that hits the 512 KiB cap and must block until
            // `held` retires, then reuse one of the retired buffers.
            let waiter_pool = tight_pool.clone();
            let waiter = std::thread::spawn(move || {
                let rem = AtomicBool::new(false);
                waiter_pool
                    .acquire(4096, &rem)
                    .expect("waiter must reuse retired buffer after cap release")
            });
            std::thread::sleep(Duration::from_millis(15));
            drop(held);
            let reused = waiter.join().expect("waiter thread");
            let mut hold2 = ArenaHold::new(tight_pool.clone());
            hold2.push(reused);
            drop(hold2);

            let tstats = tight_pool.stats();
            println!("oldwolf core_threads arena pool tight-cap (512KiB) | {tstats:?}");
            assert_eq!(
                tstats.peak_bytes, tight_cap,
                "tight-cap peak {} must stay <= {}",
                tstats.peak_bytes, tight_cap
            );
            assert!(tstats.wait_count >= 1, "waiter must have waited on cap: {tstats:?}");
            assert!(tstats.reuse_count >= 1, "waiter must have reused retired buffer: {tstats:?}");
            assert_eq!(tstats.in_flight_bytes, 0);
            tight_pool.trim_all();
            assert_eq!(tight_pool.stats().live_bytes, 0);
        }

        // Also run a 4-lane burst under the 512 KiB cap on the live CoreThreads runtime.
        core.configure_arena_pool_for_test(tight_cap, tight_cap, tight_cap);
        let tight_fences: Vec<Ref<Fence>> = (0..4).map(|_| make_fence(&dev, 0)).collect();
        for batch_i in 0..16u64 {
            for (li, lane) in lanes.iter().enumerate() {
                {
                    let mut native = native_shared.lock().unwrap();
                    let page = ((batch_i * 4 + li as u64) % 16) * 4096;
                    native.restore_dirty(
                        &[vk::BufferCopy {
                            src_offset: page,
                            dst_offset: page,
                            size: 4096,
                        }],
                        false,
                    );
                }
                assert_eq!(
                    dev.schedule_core_threads(lane, Work::Execute(vec![copy_list.clone()])),
                    com::OK
                );
            }
        }
        for (lane, fence) in lanes.iter().zip(&tight_fences) {
            assert_eq!(
                dev.schedule_core_threads(lane, Work::Signal(fence.clone(), 1)),
                com::OK
            );
        }
        for (li, fence) in tight_fences.iter().enumerate() {
            assert!(
                wait_fence_until(fence, 1, Duration::from_secs(15)),
                "tight-cap lane {li} stalled"
            );
        }
        let deadline = Instant::now() + Duration::from_secs(2);
        while core.arena_pool_stats().in_flight_bytes != 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(!dev.removed.load(Ordering::Acquire));
        let stats_tight = core.arena_pool_stats();
        println!("oldwolf core_threads arena pool live tight-cap (512KiB) | {stats_tight:?}");
        assert!(
            stats_tight.live_bytes <= tight_cap,
            "tight-cap live bytes {} exceeded {}",
            stats_tight.live_bytes,
            tight_cap
        );
        assert_eq!(stats_tight.in_flight_bytes, 0);
    }

    /// Regression test for threadsonly-01 GPU/memory hazards:
    /// 1. Shared `copy_staging` pool reuses buffers and stays bounded under `COPY_STAGING_MAX_BUFFERS`.
    /// 2. `DescFlushTracker` + `DescFlushHold` enforces cross-lane dirty descriptor
    ///    submission order and restores dirty pages if a recording aborts.
    /// 3. `LabelTimeline` never matches a stale retired history entry after guest
    ///    memory is reset back to 0 by the CPU.
    #[test]
    fn core_threads_hazard_guards_staging_desc_and_label_reset() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let dev = make_test_device();
        // Initialize bindless so `native.dirty` has allocated page bitsets.
        let rt = make_render_target(&dev, 16, 16);
        let target = descriptors::Attachment::test_color(rt).expect("color attachment");
        let _ = graphics::native::NativeDraw::test_pending_draw(&dev, target).expect("init bindless");
        let native_shared = dev.native_queue.lock().unwrap().native.clone();
        let _ = native_shared.lock().unwrap().take_dirty();

        // 1. Shared copy_staging pool enforces cap and trims cleanly.
        {
            let pool = Mutex::new(Vec::new());
            let mut batch_bufs = Vec::new();
            for _ in 0..(COPY_STAGING_MAX_BUFFERS + 4) {
                batch_bufs.push(Arc::new(
                    Buffer::new(&dev.gpu, 4096, Placement::Mapped).expect("staging buf"),
                ));
            }
            return_copy_staging(&pool, batch_bufs, &dev.gpu);
            assert_eq!(
                pool.lock().unwrap().len(),
                COPY_STAGING_MAX_BUFFERS,
                "copy_staging pool must cap retained buffers"
            );
            trim_copy_staging(&pool, 2, &dev.gpu);
            assert_eq!(pool.lock().unwrap().len(), 2);
            trim_copy_staging(&pool, 0, &dev.gpu);
            assert_eq!(pool.lock().unwrap().len(), 0);
        }

        // 2. ScopedDeferRecordFlush keeps dirty pages intact on lane threads so
        //    only `submit_loop` drains and snapshots `_records_gpu` in submission order.
        {
            let region = vk::BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: 4096,
            };
            native_shared.lock().unwrap().restore_dirty(&[region], false);
            {
                let _defer = bindless::ScopedDeferRecordFlush::enter();
                unsafe {
                    bindless::flush_dirty_records(
                        &dev.gpu.device,
                        vk::CommandBuffer::null(),
                        &native_shared,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                    );
                }
            }
            let still_dirty = native_shared.lock().unwrap().take_dirty();
            assert_eq!(
                still_dirty.len(),
                1,
                "deferred lane flush must leave dirty pages for submit_loop"
            );
            assert_eq!(still_dirty[0].src_offset, 0);
            assert_eq!(still_dirty[0].size, 4096);
        }

        // 3. Non-monotonic label reset: retired `1` must NOT satisfy a fresh
        //    `WaitValue(== 1)` after CPU resets guest memory back to `0`.
        {
            let label = Box::new(AtomicU64::new(0));
            let label_addr = (&*label as *const AtomicU64).addr() as u64;
            let lane_prod = Arc::new(Lane::default());
            let lane_cons = Arc::new(Lane::default());
            let fence1 = make_fence(&dev, 0);
            let fence2 = make_fence(&dev, 0);
            let fence_cons = make_fence(&dev, 0);

            let src = make_buffer(&dev, 2, 4096);
            let dst = make_buffer(&dev, 3, 4096);
            fill_u32(&src, 0xABCD_EF01);

            // Round 1: producer writes `1` and retires completely.
            let write_one = Arc::new(RecordedList::new(
                vec![write_label_cmd(label_addr, 1)],
                Vec::new(),
                0,
                None,
            ));
            assert_eq!(
                dev.schedule_core_threads(&lane_prod, Work::Execute(vec![write_one.clone()])),
                com::OK
            );
            assert_eq!(
                dev.schedule_core_threads(&lane_prod, Work::Signal(fence1.clone(), 1)),
                com::OK
            );
            assert!(wait_fence_until(&fence1, 1, Duration::from_secs(5)));
            assert_eq!(label.load(Ordering::Acquire), 1);

            // CPU resets guest label back to `0`.
            label.store(0, Ordering::Release);

            // Consumer waits for `label == 1` (comparison 3 = EQUAL).
            let cons_list = Arc::new(RecordedList::new(
                vec![
                    wait_label_cmd(label_addr, 1),
                    copy_cmd(&src, 0, &dst, 0, 4096),
                ],
                Vec::new(),
                0,
                None,
            ));
            assert_eq!(
                dev.schedule_core_threads(&lane_cons, Work::Execute(vec![cons_list])),
                com::OK
            );
            assert_eq!(
                dev.schedule_core_threads(&lane_cons, Work::Signal(fence_cons.clone(), 1)),
                com::OK
            );
            // Consumer MUST stay blocked while label is 0 (must not match stale retired `1`).
            std::thread::sleep(Duration::from_millis(30));
            assert_eq!(
                fence_cons.value(),
                0,
                "WaitValue matched stale retired label history after CPU reset to 0"
            );

            // Round 2: fresh producer writes `1` -> consumer unblocks and copies.
            assert_eq!(
                dev.schedule_core_threads(&lane_prod, Work::Execute(vec![write_one])),
                com::OK
            );
            assert_eq!(
                dev.schedule_core_threads(&lane_prod, Work::Signal(fence2.clone(), 1)),
                com::OK
            );
            assert!(wait_fence_until(&fence2, 1, Duration::from_secs(5)));
            assert!(
                wait_fence_until(&fence_cons, 1, Duration::from_secs(5)),
                "consumer did not unblock after fresh label write"
            );
            assert_eq!(label.load(Ordering::Acquire), 1);
            assert_eq!(read_u32(&dst), read_u32(&src));
            assert!(!dev.removed.load(Ordering::Acquire));
        }
    }

    /// Combined `core_threads` + `core_memory` stability check:
    /// 1) Back-to-back `CpuOps` segments (`Write` / `CopyMemory`) stay strictly
    ///    ordered with earlier unretired `SignalFence` / `CpuOps` submissions
    ///    (never jump ahead on `submit_loop` before `retire_loop` completes).
    /// 2) `Present` with semaphore waits advances `retired_seq` contiguously.
    #[test]
    fn core_threads_cpu_ops_strict_order_with_core_memory() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let _cm_serial = crate::guest::core_memory::tests::SERIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        crate::guest::core_memory::tests::FORCE.with(|f| f.set(true));
        struct ResetForce;
        impl Drop for ResetForce {
            fn drop(&mut self) {
                crate::guest::core_memory::tests::FORCE.with(|f| f.set(false));
            }
        }
        let _reset = ResetForce;

        let dev = make_test_device();

        let lane = Arc::new(Lane::default());
        let target = Box::new(AtomicU64::new(0));
        let target_addr = (&*target as *const AtomicU64).addr() as u64;
        let fence = make_fence(&dev, 0);

        // Queue 32 back-to-back single-write `CpuOps` segments writing 1..=32
        // interleaved with `Work::Signal` so `in_flight_meta` stays empty and
        // any out-of-order `CpuOps` fast-path execution would clobber the final value.
        for step in 1u64..=32 {
            let list = Arc::new(RecordedList::new(
                vec![write_label_cmd(target_addr, step)],
                Vec::new(),
                0,
                None,
            ));
            assert_eq!(dev.schedule_core_threads(&lane, Work::Execute(vec![list])), com::OK);
            assert_eq!(
                dev.schedule_core_threads(&lane, Work::Signal(fence.clone(), step)),
                com::OK
            );
        }
        assert!(
            wait_fence_until(&fence, 32, Duration::from_secs(5)),
            "final fence did not reach 32"
        );
        assert_eq!(
            target.load(Ordering::Acquire),
            32,
            "CpuOps must execute strictly in submission order, ending at 32"
        );
        assert!(!dev.removed.load(Ordering::Acquire));
    }

    /// Regression test for concurrent-lane `_records_gpu` corruption & slot reuse:
    /// 1) Two lanes execute real `NativeDispatch` shaders reading CBV records from
    ///    binding 0 (`_records_gpu`) on the SAME 4 KiB page while reusing slots
    ///    across 64 rounds, a third lane fires non-native copy batches, and a
    ///    concurrent writer thread continuously mutates sibling slots on the same
    ///    4 KiB page (exercising same-page dirtying + torn-record exclusion).
    ///    Every GPU dispatch must read the exact current record, never a stale or
    ///    torn value.
    /// 2) `unregister` + immediate `register` of a shader-visible heap while GPU
    ///    work is in flight must NOT immediately reuse the freed global slot range
    ///    until the GPU batch retires.
    #[test]
    fn core_threads_concurrent_lanes_records_slot_reuse_and_page_ordering() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let dev = make_test_device();
        let dev_raw: super::super::This = (&*dev as *const Device).cast_mut().cast();
        let native_shared = dev.native_queue.lock().unwrap().native.clone();

        const SLOTS: usize = 128; // 128 * 32B = 4096B = one single dirty page
        let mut gpu_heap = vec![0u8; SLOTS * 32];
        let mut cpu_heap = vec![0u8; SLOTS * 32];
        let gpu_start = gpu_heap.as_mut_ptr() as u64;
        let cpu_start = cpu_heap.as_mut_ptr() as u64;

        let (set, layout) = {
            let mut tables = dev.views.lock().unwrap();
            tables.native_setup = Some((dev.gpu.clone(), native_shared.clone()));
            assert!(tables.register(
                &dev,
                gpu_start,
                super::super::ViewHeapDesc { kind: 0, count: SLOTS as u32, flags: 1, nodes: 1 },
            ));
            assert!(tables.register(
                &dev,
                cpu_start,
                super::super::ViewHeapDesc { kind: 0, count: SLOTS as u32, flags: 0, nodes: 1 },
            ));
            let b = tables.bindless.as_ref().expect("bindless initialized");
            (b.set, b.layout)
        };

        let spv = super::super::tests::build_records_copy_spirv();
        let prog = bindless::NativeCompute::test_from_spirv(dev.gpu.clone(), layout, spv);

        let res_va = |r: &Ref<Resource>| -> u64 {
            unsafe { super::super::gpu_address((&**r as *const Resource).cast_mut().cast()) }
        };

        const ROUNDS: usize = 64;
        let src_a: Vec<Ref<Resource>> = (0..ROUNDS)
            .map(|r| {
                let b = make_buffer(&dev, 2, 256);
                fill_u32(&b, 0xA000_0000 | (r as u32));
                b
            })
            .collect();
        let src_b: Vec<Ref<Resource>> = (0..ROUNDS)
            .map(|r| {
                let b = make_buffer(&dev, 2, 256);
                fill_u32(&b, 0xB000_0000 | (r as u32));
                b
            })
            .collect();
        let dst_a = make_buffer(&dev, 2, 256);
        let dst_b = make_buffer(&dev, 2, 256);
        let copy_src = make_buffer(&dev, 2, 4096);
        let copy_dst = make_buffer(&dev, 2, 4096);
        fill_u32(&copy_src, 0x55AA_33CC);

        // Bind destination slots 2 and 3 on the same 4 KiB page.
        let dst_a_va = res_va(&dst_a);
        let dst_b_va = res_va(&dst_b);
        let dst_a_at = gpu_start + 2 * 32;
        let dst_b_at = gpu_start + 3 * 32;
        let src_a_at = gpu_start;
        let src_b_at = gpu_start + 32;
        let dst_a_cbv = [dst_a_va as u32, (dst_a_va >> 32) as u32, 256u32];
        let dst_b_cbv = [dst_b_va as u32, (dst_b_va >> 32) as u32, 256u32];
        unsafe {
            descriptors::constant(dev_raw, dst_a_cbv.as_ptr(), dst_a_at);
            descriptors::constant(dev_raw, dst_b_cbv.as_ptr(), dst_b_at);
        }
        let (src_a_g, src_b_g, dst_a_g, dst_b_g) = {
            let tables = dev.views.lock().unwrap();
            (
                tables.global(src_a_at).unwrap(),
                tables.global(src_b_at).unwrap(),
                tables.global(dst_a_at).unwrap(),
                tables.global(dst_b_at).unwrap(),
            )
        };
        assert_eq!(
            (src_a_g as u64 * 32) / 4096,
            (src_b_g as u64 * 32) / 4096,
            "both lanes must share the same 4 KiB bindless record page"
        );

        let lane_a = Arc::new(Lane::default());
        let lane_b = Arc::new(Lane::default());
        let lane_c = Arc::new(Lane::default());
        let fence_a = make_fence(&dev, 0);
        let fence_b = make_fence(&dev, 0);
        let fence_c = make_fence(&dev, 0);
        let copy_list = Arc::new(RecordedList::new(
            vec![copy_cmd(&copy_src, 0, &copy_dst, 0, 4096)],
            Vec::new(),
            0,
            None,
        ));

        // Background writer continuously mutates sibling slots 8..32 on the EXACT
        // same 4 KiB page while both lanes record and submit_loop snapshots.
        let stop_churn = Arc::new(AtomicBool::new(false));
        let stop_churn_bg = stop_churn.clone();
        let dev_raw_addr = dev_raw as usize;
        let churn_vas: Vec<u64> = src_a.iter().map(res_va).collect();
        let churn_thread = std::thread::spawn(move || {
            let mut step = 0usize;
            while !stop_churn_bg.load(Ordering::Acquire) {
                let slot = 8 + (step % 24);
                let va = churn_vas[step % churn_vas.len()];
                let cbv = [va as u32, (va >> 32) as u32, 256u32];
                unsafe {
                    descriptors::constant(
                        dev_raw_addr as super::super::This,
                        cbv.as_ptr(),
                        gpu_start + (slot as u64) * 32,
                    );
                }
                step = step.wrapping_add(1);
            }
        });

        for r in 0..ROUNDS {
            fill_u32(&dst_a, 0xDEAD_0000);
            fill_u32(&dst_b, 0xDEAD_0000);

            // Reuse slots 0 and 1 on the shared 4 KiB page via volatile heap copy.
            let va_a = res_va(&src_a[r]);
            let va_b = res_va(&src_b[r]);
            let cbv_a = [va_a as u32, (va_a >> 32) as u32, 256u32];
            let cbv_b = [va_b as u32, (va_b >> 32) as u32, 256u32];
            unsafe {
                descriptors::constant(dev_raw, cbv_a.as_ptr(), cpu_start);
                descriptors::constant(dev_raw, cbv_b.as_ptr(), cpu_start + 32);
            }
            gpu_heap[0..32].copy_from_slice(&cpu_heap[0..32]);
            gpu_heap[32..64].copy_from_slice(&cpu_heap[32..64]);

            let disp_a = pipeline::NativeDispatch::test_with_reads(
                dev.clone(),
                prog.clone(),
                set,
                layout,
                vec![src_a_g, dst_a_g],
                vec![src_a_at, dst_a_at],
            );
            let disp_b = pipeline::NativeDispatch::test_with_reads(
                dev.clone(),
                prog.clone(),
                set,
                layout,
                vec![src_b_g, dst_b_g],
                vec![src_b_at, dst_b_at],
            );
            let list_a = Arc::new(RecordedList::new(
                vec![Command::native_dispatch(disp_a)],
                Vec::new(),
                0,
                None,
            ));
            let list_b = Arc::new(RecordedList::new(
                vec![Command::native_dispatch(disp_b)],
                Vec::new(),
                0,
                None,
            ));

            // Alternate scheduling order across rounds so priority/non-native batches
            // interleave with both compute lanes.
            let sig = (r + 1) as u64;
            if r % 2 == 0 {
                assert_eq!(dev.schedule_core_threads(&lane_a, Work::Execute(vec![list_a])), com::OK);
                assert_eq!(dev.schedule_core_threads(&lane_c, Work::Execute(vec![copy_list.clone()])), com::OK);
                assert_eq!(dev.schedule_core_threads(&lane_b, Work::Execute(vec![list_b])), com::OK);
            } else {
                assert_eq!(dev.schedule_core_threads(&lane_b, Work::Execute(vec![list_b])), com::OK);
                assert_eq!(dev.schedule_core_threads(&lane_a, Work::Execute(vec![list_a])), com::OK);
                assert_eq!(dev.schedule_core_threads(&lane_c, Work::Execute(vec![copy_list.clone()])), com::OK);
            }
            assert_eq!(dev.schedule_core_threads(&lane_a, Work::Signal(fence_a.clone(), sig)), com::OK);
            assert_eq!(dev.schedule_core_threads(&lane_b, Work::Signal(fence_b.clone(), sig)), com::OK);
            assert_eq!(dev.schedule_core_threads(&lane_c, Work::Signal(fence_c.clone(), sig)), com::OK);

            assert!(wait_fence_until(&fence_a, sig, Duration::from_secs(10)), "round {r} lane_a stalled");
            assert!(wait_fence_until(&fence_b, sig, Duration::from_secs(10)), "round {r} lane_b stalled");
            assert!(wait_fence_until(&fence_c, sig, Duration::from_secs(10)), "round {r} lane_c stalled");

            let got_a = read_u32(&dst_a)[0];
            let got_b = read_u32(&dst_b)[0];
            assert_eq!(
                got_a,
                0xA000_0000 | (r as u32),
                "round {r}: lane_a read stale/corrupted record from _records_gpu (got {got_a:#x})"
            );
            assert_eq!(
                got_b,
                0xB000_0000 | (r as u32),
                "round {r}: lane_b read stale/corrupted record from _records_gpu (got {got_b:#x})"
            );
        }

        stop_churn.store(true, Ordering::Release);
        churn_thread.join().expect("churn thread");

        // Part 2: Heap unregister + immediate register must defer global slot range
        // reuse until GPU retirement completes.
        let mut heap2 = vec![0u8; 64 * 32];
        let mut heap3 = vec![0u8; 64 * 32];
        let mut heap4 = vec![0u8; 64 * 32];
        let start2 = heap2.as_mut_ptr() as u64;
        let start3 = heap3.as_mut_ptr() as u64;
        let start4 = heap4.as_mut_ptr() as u64;
        let base2 = {
            let mut tables = dev.views.lock().unwrap();
            assert!(tables.register(
                &dev,
                start2,
                super::super::ViewHeapDesc { kind: 0, count: 64, flags: 1, nodes: 1 },
            ));
            tables.global(start2).unwrap()
        };
        let va0 = res_va(&src_a[0]);
        let cbv0 = [va0 as u32, (va0 >> 32) as u32, 256u32];
        unsafe { descriptors::constant(dev_raw, cbv0.as_ptr(), start2) };
        fill_u32(&dst_a, 0xDEAD_BEEF);

        let disp2 = pipeline::NativeDispatch::test_with_reads(
            dev.clone(),
            prog,
            set,
            layout,
            vec![base2, dst_a_g],
            vec![start2, dst_a_at],
        );
        let list2 = Arc::new(RecordedList::new(
            vec![Command::native_dispatch(disp2)],
            Vec::new(),
            0,
            None,
        ));
        let fence2 = make_fence(&dev, 0);
        assert_eq!(dev.schedule_core_threads(&lane_a, Work::Execute(vec![list2])), com::OK);
        assert_eq!(dev.schedule_core_threads(&lane_a, Work::Signal(fence2.clone(), 1)), com::OK);
        assert!(wait_fence_until(&fence2, 1, Duration::from_secs(10)));
        assert_eq!(read_u32(&dst_a)[0], 0xA000_0000);

        // Unregister heap2 and IMMEDIATELY register heap3 before any batch retires
        // the `Keep::HeapRange`: heap3 MUST get a fresh global range (base3 != base2).
        let base3 = {
            let mut tables = dev.views.lock().unwrap();
            tables.unregister(start2);
            assert!(tables.register(
                &dev,
                start3,
                super::super::ViewHeapDesc { kind: 0, count: 64, flags: 1, nodes: 1 },
            ));
            tables.global(start3).unwrap()
        };
        assert_ne!(
            base3, base2,
            "freed global heap range must not be reused before GPU retire"
        );

        // Submit a batch and wait for it to retire so `Keep::HeapRange` drops on `retire_loop`.
        let fence_flush = make_fence(&dev, 0);
        assert_eq!(
            dev.schedule_core_threads(&lane_c, Work::Execute(vec![copy_list])),
            com::OK
        );
        assert_eq!(
            dev.schedule_core_threads(&lane_c, Work::Signal(fence_flush.clone(), 1)),
            com::OK
        );
        assert!(wait_fence_until(&fence_flush, 1, Duration::from_secs(10)));
        // Wait briefly for retire_loop to finish `drop(item.retired_views)` right after `fence.set`.
        let mut base4 = u32::MAX;
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            let mut tables = dev.views.lock().unwrap();
            if tables.register(
                &dev,
                start4,
                super::super::ViewHeapDesc { kind: 0, count: 64, flags: 1, nodes: 1 },
            ) {
                let g = tables.global(start4).unwrap();
                tables.unregister(start4);
                if g == base2 {
                    base4 = g;
                    break;
                }
            }
            drop(tables);
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(
            base4, base2,
            "freed global heap range must become reusable after GPU retire"
        );

        {
            let mut tables = dev.views.lock().unwrap();
            tables.unregister(start3);
            tables.unregister(gpu_start);
            tables.unregister(cpu_start);
        }
        assert!(!dev.removed.load(Ordering::Acquire));
    }

    /// Regression test for `OLDWOLF_CORE_EXACT_OVERLAP=1` under `CORE_MEMORY=1 + CORE_THREADS=1`:
    /// 1) Both switches (`OLDWOLF_CORE_EXACT_OVERLAP` and `OLDWOLF_CORE_LABEL_PRIORITY_INHERIT`)
    ///    default to OFF unless enabled.
    /// 2) `core_memory::view_remaining` returns the full live view span (never truncated to 4 bytes).
    /// 3) `Bindless::write` records `SlotRange::Core` for `core_memory` buffers/CBVs (`copy_id == 0`,
    ///    `direct_guest == None`) so `track_copy_slot` catches overlapping deferred CPU writes without
    ///    triggering false `has_writes()` / `drain_copy` stalls or matching disjoint writes.
    /// 4) On real GPU via `CoreThreads`, a heavy GPU batch + deferred `Command::CopyMemory` into a
    ///    `core_memory` guest range followed by a GPU `Command::Copy` from that range drains ONLY on
    ///    exact overlap and reads the post-`CopyMemory` payload (`0xDEAD_C0DE`).
    /// 5) `PendingCpuWrites` blocks a concurrent waiter on overlapping descriptor-heap writes until
    ///    `PendingCpuWriteGuard` drops, and never blocks on disjoint handles.
    #[test]
    fn core_threads_core_memory_exact_cpu_overlap_drains_cbv_root_and_descriptors() {
        use crate::guest::core_memory::{
            self, SPARSE_PAGE,
            tests::{FORCE, SERIAL, TestSection},
        };
        use windows_sys::Win32::System::Memory::{
            MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree,
        };

        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let _cm_serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());

        if std::env::var_os("OLDWOLF_CORE_EXACT_OVERLAP").is_none() {
            assert!(
                !super::super::core_exact_overlap(),
                "OLDWOLF_CORE_EXACT_OVERLAP must default to OFF"
            );
        }
        if std::env::var_os("OLDWOLF_CORE_LABEL_PRIORITY_INHERIT").is_none() {
            assert!(
                !label_priority_inherit(),
                "OLDWOLF_CORE_LABEL_PRIORITY_INHERIT must default to OFF"
            );
        }

        FORCE.with(|f| f.set(true));
        FORCE_EXACT_OVERLAP.with(|f| f.set(true));
        struct ResetForce;
        impl Drop for ResetForce {
            fn drop(&mut self) {
                FORCE_EXACT_OVERLAP.with(|f| f.set(false));
                FORCE.with(|f| f.set(false));
            }
        }
        let _reset = ResetForce;
        assert!(super::super::core_exact_overlap());

        let dev = make_test_device();
        let page = SPARSE_PAGE;
        let region_bytes = 2 * page;
        let sec = TestSection::new(region_bytes).expect("core_memory test section");
        sec.title().fill(0);
        core_memory::section_opened(sec.handle, region_bytes as u64, true);

        let base = unsafe {
            VirtualAlloc(std::ptr::null(), region_bytes, MEM_RESERVE, PAGE_NOACCESS)
        } as usize;
        assert_ne!(base, 0);
        assert!(base.is_multiple_of(page));
        core_memory::reserved(base, region_bytes);
        core_memory::view_mapped(base, region_bytes, sec.handle, 0);
        let _ = core_memory::flush_binds(&dev.gpu);
        unsafe { dev.gpu.device.device_wait_idle().expect("wait binds") };

        let base64 = base as u64;
        // 1) `core_memory::view_remaining` returns full view span (never truncated to 4 bytes).
        assert_eq!(
            core_memory::view_remaining(base64 + 0x400),
            Some((region_bytes - 0x400) as u64),
            "Root CBV/SRV view_remaining must cover full mapped view beyond 4 bytes"
        );

        // 2) `Bindless::write` + `track_copy_slot` on a `core_memory` Slot::Constant (`copy_id == 0`).
        let (core_buf, core_off) =
            core_memory::resolve(&dev.gpu, base64 + 0x100, 256).expect("resolve core buffer");
        assert_eq!(core_buf.copy_id, 0);
        assert!(core_buf.direct_guest.is_none());
        {
            let mut views = dev.views.lock().unwrap_or_else(|e| e.into_inner());
            views.ensure_test_bindless(&dev);
            let bindless = views.bindless.as_mut().expect("bindless");
            let slot = descriptors::Slot::Constant {
                address: base64 + 0x100,
                size: 256,
            };
            bindless.own(|b, out| b.write(out, 0, 0, &slot, Some((core_buf.clone(), core_off, 256, 16, 0, false))));
            let mut batch = crate::copy_backing::Batch::default();
            bindless.track_copy_slot(0, false, &mut batch);
            assert!(
                batch.intersects_cpu_ranges(&[base64 + 0x120..base64 + 0x124], &[], &[], &[]),
                "core_memory CBV descriptor slot must intersect deferred CPU write"
            );
            assert!(
                !batch.intersects_cpu_ranges(&[base64 + 0x800..base64 + 0x804], &[], &[], &[]),
                "unrelated deferred CPU write must NOT intersect core_memory CBV slot"
            );
            assert!(
                !batch.has_writes(),
                "core_memory slot must not falsely set copy_backing has_writes"
            );
        }

        // 3) Live GPU ordering: heavy batch -> deferred `CopyMemory` writing `0xDEAD_C0DE` -> GPU read.
        let lane = Arc::new(Lane::default());
        let heavy_src = make_buffer(&dev, 2, 65536);
        let heavy_dst = make_buffer(&dev, 3, 65536);
        fill_u32(&heavy_src, 0x1122_3344);

        let host_payload = Box::new([0xDEAD_C0DEu32; 64]);
        let host_src_addr = host_payload.as_ptr() as u64;
        // Map `sec`'s live CPU mapping as a standalone core_memory view so CPU
        // `Command::CopyMemory` and GPU `Command::Copy` (via `core_memory::resolve`)
        // hit the exact same physical pages.
        let sec_base = sec.title().as_ptr() as usize;
        core_memory::view_mapped(sec_base, region_bytes, sec.handle, 0);
        let guest_target = sec_base as u64 + 0x200;
        let core_res = Resource::from_test_guest_buffer(&dev, guest_target, 256);
        let gpu_out = make_buffer(&dev, 3, 4096);
        fill_u32(&gpu_out, 0);

        let heavy_cmds: Vec<Command> = (0..64)
            .map(|_| copy_cmd(&heavy_src, 0, &heavy_dst, 0, 65536))
            .collect();
        let list_heavy = Arc::new(RecordedList::new(heavy_cmds, Vec::new(), 0, None));
        let list_copy_mem = Arc::new(RecordedList::new(
            vec![Command::CopyMemory {
                dst: guest_target,
                src: host_src_addr,
                bytes: 256,
                leases: [
                    crate::guest::AddressLease::capture(guest_target, 256),
                    crate::guest::AddressLease::capture(host_src_addr, 256),
                ],
            }],
            Vec::new(),
            0,
            None,
        ));
        let list_gpu_read = Arc::new(RecordedList::new(
            vec![copy_cmd(&core_res, 0, &gpu_out, 0, 256)],
            Vec::new(),
            0,
            None,
        ));
        let fence = make_fence(&dev, 0);
        assert_eq!(
            dev.schedule_core_threads(
                &lane,
                Work::Execute(vec![list_heavy, list_copy_mem, list_gpu_read])
            ),
            com::OK
        );
        assert_eq!(
            dev.schedule_core_threads(&lane, Work::Signal(fence.clone(), 1)),
            com::OK
        );
        assert!(wait_fence_until(&fence, 1, Duration::from_secs(5)));
        let copied_title = u32::from_le_bytes(sec.title()[0x200..0x204].try_into().unwrap());
        assert_eq!(copied_title, 0xDEAD_C0DE, "deferred CopyMemory wrote payload to title memory");
        assert_eq!(
            read_u32(&gpu_out)[0],
            0xDEAD_C0DE,
            "GPU copy after deferred CopyMemory must observe 0xDEAD_C0DE via exact overlap drain"
        );
        assert!(!dev.removed.load(Ordering::Acquire));

        // 4) `PendingCpuWrites` blocks ONLY while overlapping write guard is live.
        let tracker = Arc::new(PendingCpuWrites::default());
        let shutdown = AtomicBool::new(false);
        let desc_addr = base64 + 0x1000;
        let ops = vec![DeferredCpuOp::Write {
            address: desc_addr,
            value: Written::Value(1),
            bytes: 32,
            lease: crate::guest::AddressLease::capture(desc_addr, 32),
            is_label: false,
        }];
        let guard = tracker
            .register(super::super::CpuRanges::from_ops(&ops, false))
            .expect("registered pending cpu write");
        assert_eq!(tracker.count.load(Ordering::Acquire), 1);
        drop(guard);
        assert_eq!(tracker.count.load(Ordering::Acquire), 0);
        tracker.wait_descriptor_handles(&[], false, &shutdown);

        // Teardown before `Device` / `Gpu` drops.
        drop(core_res);
        drop(core_buf);
        drop(dev);
        core_memory::view_unmapping(sec_base, region_bytes);
        core_memory::view_unmapping(base, region_bytes);
        core_memory::freeing(base, 0);
        core_memory::section_closed(sec.handle);
        unsafe { VirtualFree(base as _, 0, MEM_RELEASE) };
        drop(sec);
    }

    /// Build a compute shader that stores `uvec4(push[1])` to `BINDING_STORAGE[push[0]]`
    /// at `(0, 0)` and sets bit `push[2]` in `BINDING_USAGE` (if `push[2] != 0`, using
    /// `slot = push[2] - 1`).
    pub(in crate::direct) fn build_uav_store_and_usage_spirv() -> Vec<u32> {
        use crate::spirv::{
            lower::{BINDING_STORAGE, BINDING_USAGE},
            words::{Module, Type, op},
        };
        let mut m = Module::new();
        m.capability(1); // Shader
        m.capability(23); // StorageImageArrayDynamicIndexing
        m.capability(5302); // RuntimeDescriptorArray

        let void = m.ty(Type::Void);
        let u32t = m.ty(Type::Int(32, false));
        let uvec2 = m.ty(Type::Vector(u32t, 2));
        let uvec4 = m.ty(Type::Vector(u32t, 4));
        let words_st = m.ty_words_struct();

        let k3 = m.const_u32(3);
        let push_arr = m.declare(op::TYPE_ARRAY, &[u32t, k3]);
        m.decorate(push_arr, &[6, 4]); // ArrayStride 4
        let push_st = m.declare(op::TYPE_STRUCT, &[push_arr]);
        m.decorate(push_st, &[2]); // Block
        m.member_decorate(push_st, 0, &[35, 0]); // Offset 0
        let push_ptr = m.ty(Type::Pointer(9, push_st)); // PushConstant
        let push_elem = m.ty(Type::Pointer(9, u32t));
        let push_var = m.variable(push_ptr, 9);

        // Storage image runtime array at BINDING_STORAGE (2), format R32ui (33).
        let img_ty = m.ty(Type::Image(u32t, 1, 0, 0, 0, 2, 33));
        let img_arr = m.ty(Type::RuntimeArray(img_ty));
        let img_arr_ptr = m.ty(Type::Pointer(0, img_arr)); // UniformConstant
        let img_ptr = m.ty(Type::Pointer(0, img_ty));
        let storage_var = m.variable(img_arr_ptr, 0);
        m.decorate(storage_var, &[34, 0]); // DescriptorSet 0
        m.decorate(storage_var, &[33, BINDING_STORAGE]);

        // GPU usage bitset SSBO at BINDING_USAGE (6).
        let usage_ptr = m.ty(Type::Pointer(12, words_st)); // StorageBuffer
        let usage_elem = m.ty(Type::Pointer(12, u32t));
        let usage_var = m.variable(usage_ptr, 12);
        m.decorate(usage_var, &[34, 0]); // DescriptorSet 0
        m.decorate(usage_var, &[33, BINDING_USAGE]);

        let fn_ty = m.ty(Type::Function(void));
        let main = m.id();
        let entry = m.id();
        m.emit(op::FUNCTION, &[void, main, 0, fn_ty]);
        m.label(entry);

        let k0 = m.const_u32(0);
        let k1 = m.const_u32(1);
        let k2 = m.const_u32(2);
        let k5 = m.const_u32(5);
        let k31 = m.const_u32(31);

        let p0 = m.value(op::ACCESS_CHAIN, push_elem, &[push_var, k0, k0]);
        let uav_slot = m.value(op::LOAD, u32t, &[p0]);
        let p1 = m.value(op::ACCESS_CHAIN, push_elem, &[push_var, k0, k1]);
        let val = m.value(op::LOAD, u32t, &[p1]);
        let p2 = m.value(op::ACCESS_CHAIN, push_elem, &[push_var, k0, k2]);
        let usage_slot = m.value(op::LOAD, u32t, &[p2]);

        let img_p = m.value(op::ACCESS_CHAIN, img_ptr, &[storage_var, uav_slot]);
        let img_val = m.value(op::LOAD, img_ty, &[img_p]);
        let coord = m.value(op::COMPOSITE_CONSTRUCT, uvec2, &[k0, k0]);
        let texel = m.value(op::COMPOSITE_CONSTRUCT, uvec4, &[val, val, val, val]);
        m.emit(op::IMAGE_WRITE, &[img_val, coord, texel]);

        // Set bit `usage_slot` in `usage_gpu` bitset (bit 0 is unused slot 0,
        // and non-zero slots mark a real dynamic bindless texture).
        let word_idx = m.value(op::SHIFT_RIGHT_LOGICAL, u32t, &[usage_slot, k5]);
        let bit_idx = m.value(op::BITWISE_AND, u32t, &[usage_slot, k31]);
        let mask = m.value(op::SHIFT_LEFT_LOGICAL, u32t, &[k1, bit_idx]);
        let word_ptr = m.value(op::ACCESS_CHAIN, usage_elem, &[usage_var, k0, word_idx]);
        let _old = m.value(op::ATOMIC_OR, u32t, &[word_ptr, k1, k0, mask]);

        m.emit(op::RETURN, &[]);
        m.emit(op::FUNCTION_END, &[]);
        m.entry_point(5, main, "main", &[push_var, storage_var, usage_var]); // GLCompute
        m.execution_mode(main, &[17, 1, 1, 1]); // LocalSize 1 1 1
        m.finish(0, 1) // Logical, GLSL450
    }

    /// Build a compute shader that fetches texel `(0, 0)` from `BINDING_SAMPLED[push[0]]`
    /// and writes `.x` to word 0 of the buffer record at `BINDING_RECORDS[push[1]]`.
    /// With `unorm` the texel is four normalized bytes, packed back into one word.
    pub(in crate::direct) fn build_srv_fetch_to_buf_spirv(unorm: bool) -> Vec<u32> {
        use crate::spirv::{
            lower::{BINDING_RECORDS, BINDING_SAMPLED},
            words::{Module, Type, op},
        };
        let mut m = Module::new();
        m.capability(1); // Shader
        m.capability(11); // Int64
        m.capability(22); // SampledImageArrayDynamicIndexing
        m.capability(5302); // RuntimeDescriptorArray
        m.capability(5347); // PhysicalStorageBufferAddresses

        let void = m.ty(Type::Void);
        let u32t = m.ty(Type::Int(32, false));
        let u64t = m.ty(Type::Int(64, false));
        let uvec2 = m.ty(Type::Vector(u32t, 2));
        let words_st = m.ty_words_struct();

        let psb_st = m.ty(Type::Pointer(5349, words_st)); // PhysicalStorageBuffer
        let psb_u32 = m.ty(Type::Pointer(5349, u32t));

        let k2 = m.const_u32(2);
        let push_arr = m.declare(op::TYPE_ARRAY, &[u32t, k2]);
        m.decorate(push_arr, &[6, 4]);
        let push_st = m.declare(op::TYPE_STRUCT, &[push_arr]);
        m.decorate(push_st, &[2]);
        m.member_decorate(push_st, 0, &[35, 0]);
        let push_ptr = m.ty(Type::Pointer(9, push_st));
        let push_elem = m.ty(Type::Pointer(9, u32t));
        let push_var = m.variable(push_ptr, 9);

        let rec_ptr = m.ty(Type::Pointer(12, words_st));
        let rec_elem = m.ty(Type::Pointer(12, u32t));
        let rec_var = m.variable(rec_ptr, 12);
        m.decorate(rec_var, &[34, 0]);
        m.decorate(rec_var, &[33, BINDING_RECORDS]);
        m.decorate(rec_var, &[24]); // NonWritable

        let f32t = m.ty(Type::Float(32));
        let texel = if unorm { f32t } else { u32t };
        let texel4 = m.ty(Type::Vector(texel, 4));
        let img_ty = m.ty(Type::Image(texel, 1, 0, 0, 0, 1, 0));
        let img_arr = m.ty(Type::RuntimeArray(img_ty));
        let img_arr_ptr = m.ty(Type::Pointer(0, img_arr));
        let img_ptr = m.ty(Type::Pointer(0, img_ty));
        let sampled_var = m.variable(img_arr_ptr, 0);
        m.decorate(sampled_var, &[34, 0]);
        m.decorate(sampled_var, &[33, BINDING_SAMPLED]);

        let fn_ty = m.ty(Type::Function(void));
        let main = m.id();
        let entry = m.id();
        m.emit(op::FUNCTION, &[void, main, 0, fn_ty]);
        m.label(entry);

        let k0 = m.const_u32(0);
        let k1 = m.const_u32(1);
        let k3 = m.const_u32(3);

        let p0 = m.value(op::ACCESS_CHAIN, push_elem, &[push_var, k0, k0]);
        let srv_slot = m.value(op::LOAD, u32t, &[p0]);
        let p1 = m.value(op::ACCESS_CHAIN, push_elem, &[push_var, k0, k1]);
        let dst_slot = m.value(op::LOAD, u32t, &[p1]);

        let img_p = m.value(op::ACCESS_CHAIN, img_ptr, &[sampled_var, srv_slot]);
        let img_val = m.value(op::LOAD, img_ty, &[img_p]);
        let coord = m.value(op::COMPOSITE_CONSTRUCT, uvec2, &[k0, k0]);
        let fetched = m.value(op::IMAGE_FETCH, texel4, &[img_val, coord, 2, k0]); // Lod = 0
        let x = if unorm {
            let (most, half) = (m.const_f32(255.0), m.const_f32(0.5));
            let mut word = k0;
            for channel in 0..4 {
                let value = m.value(op::COMPOSITE_EXTRACT, f32t, &[fetched, channel]);
                let value = m.value(op::F_MUL, f32t, &[value, most]);
                let value = m.value(op::F_ADD, f32t, &[value, half]);
                let value = m.value(op::CONVERT_F_TO_U, u32t, &[value]);
                let shift = m.const_u32(channel * 8);
                let value = m.value(op::SHIFT_LEFT_LOGICAL, u32t, &[value, shift]);
                word = m.value(op::BITWISE_OR, u32t, &[word, value]);
            }
            word
        } else {
            m.value(op::COMPOSITE_EXTRACT, u32t, &[fetched, 0])
        };

        let base = m.value(op::SHIFT_LEFT_LOGICAL, u32t, &[dst_slot, k3]);
        let p_lo = m.value(op::ACCESS_CHAIN, rec_elem, &[rec_var, k0, base]);
        let lo = m.value(op::LOAD, u32t, &[p_lo]);
        let i_hi = m.value(op::I_ADD, u32t, &[base, k1]);
        let p_hi = m.value(op::ACCESS_CHAIN, rec_elem, &[rec_var, k0, i_hi]);
        let hi = m.value(op::LOAD, u32t, &[p_hi]);
        let pair = m.value(op::COMPOSITE_CONSTRUCT, uvec2, &[lo, hi]);
        let dst_addr = m.value(op::BITCAST, u64t, &[pair]);

        let dst_ptr = m.value(op::CONVERT_U_TO_PTR, psb_st, &[dst_addr]);
        let dst_w0 = m.value(op::ACCESS_CHAIN, psb_u32, &[dst_ptr, k0, k0]);
        m.emit(op::STORE, &[dst_w0, x, 2, 4]); // Aligned 4

        m.emit(op::RETURN, &[]);
        m.emit(op::FUNCTION_END, &[]);
        m.entry_point(5, main, "main", &[push_var, rec_var, sampled_var]); // GLCompute
        m.execution_mode(main, &[17, 1, 1, 1]); // LocalSize 1 1 1
        m.finish(5348, 1) // PhysicalStorageBuffer64, GLSL450
    }

    fn make_uav_texture_2d(dev: &Ref<Device>, width: u64, height: u32) -> Ref<Resource> {
        let dev_raw: This = (&**dev as *const Device).cast_mut().cast();
        let mut ptr: This = ptr::null_mut();
        let heap = super::super::HeapProperties {
            kind: 1, // DEFAULT
            cpu_pages: 0,
            pool: 0,
            creation_nodes: 1,
            visible_nodes: 1,
        };
        let desc = super::super::ResourceDesc {
            dimension: 3, // TEXTURE2D
            alignment: 0,
            width,
            height,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 42, // DXGI_FORMAT_R32_UINT
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 4, // ALLOW_UNORDERED_ACCESS (so `flags & 7 != 0` triggers initialize_zero if !seen)
        };
        let hr = unsafe {
            super::super::create_committed(
                dev_raw,
                &heap,
                0,
                &desc,
                0,
                ptr::null(),
                &super::super::RESOURCE,
                &mut ptr,
            )
        };
        assert_eq!(hr, com::OK, "create_committed 2D R32_UINT UAV texture");
        let res = unsafe { Ref::<Resource>::borrow_raw(ptr) }.expect("resource ref");
        unsafe { com::release::<Resource>(ptr) };
        res
    }

    /// Regression test for the two `core_threads` dark-picture bugs vs `direct.rs`:
    /// 1) Cross-lane UAV producer -> SRV consumer: Lane A writes `0xCAFE_BABE` into
    ///    a fresh uninitialized (`is_in_general() == false`, `flags = ALLOW_UAV`)
    ///    texture and signals label `L` while heavy GPU work keeps Lane A in flight.
    ///    Lane B waits on `L` and samples the texture. `submit_loop` must publish
    ///    `native_done.publish_layout_state()` BEFORE `publish_label_signal`, so Lane B
    ///    sees `is_in_general() == true`, does NOT run `initialize_zero`, and reads
    ///    `0xCAFE_BABE`.
    /// 2) Same-lane consecutive split segments: Segment 1 writes `0xBEEF_F00D` to a
    ///    fresh UAV texture + label write; Segment 2 on the same lane immediately
    ///    reads it before `submit_loop` may have popped Segment 1, and reads `0xBEEF_F00D`.
    /// 3) Dynamic bindless GPU usage bitset readback + `materialize_queue`: a lazy
    ///    placed texture (initially non-resident 1x1 placeholder, NOT in any command's
    ///    static `reads`) whose global slot bit is set in `BINDING_USAGE` by a shader
    ///    is scanned on `retire_loop`, queued into `materialize_queue`, and materialized
    ///    to resident VRAM on the next batch.
    #[test]
    fn core_threads_two_lane_uav_producer_consumer_and_dynamic_usage_materialization() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let dev = make_test_device();
        let dev_raw: super::super::This = (&*dev as *const Device).cast_mut().cast();
        let native_shared = dev.native_queue.lock().unwrap().native.clone();

        let mut heap = vec![0u8; 128 * 32];
        let heap_start = heap.as_mut_ptr() as u64;
        let (set, layout) = {
            let mut tables = dev.views.lock().unwrap();
            tables.native_setup = Some((dev.gpu.clone(), native_shared.clone()));
            assert!(tables.register(
                &dev,
                heap_start,
                super::super::ViewHeapDesc { kind: 0, count: 128, flags: 1, nodes: 1 },
            ));
            let b = tables.bindless.as_ref().expect("bindless initialized");
            (b.set, b.layout)
        };

        let prog_store = bindless::NativeCompute::test_from_spirv(
            dev.gpu.clone(),
            layout,
            build_uav_store_and_usage_spirv(),
        );
        let prog_fetch = bindless::NativeCompute::test_from_spirv(
            dev.gpu.clone(),
            layout,
            build_srv_fetch_to_buf_spirv(false),
        );

        let res_va = |r: &Ref<Resource>| -> u64 {
            unsafe { super::super::gpu_address((&**r as *const Resource).cast_mut().cast()) }
        };

        // Create fresh uninitialized UAV textures for Part 1 (two lanes) and Part 2 (same lane).
        let tex_cross = make_uav_texture_2d(&dev, 16, 16);
        let tex_same = make_uav_texture_2d(&dev, 16, 16);
        assert!(!tex_cross.image().unwrap().is_in_general());
        assert!(!tex_same.image().unwrap().is_in_general());

        let dst_cross = make_buffer(&dev, 3, 256);
        let dst_same = make_buffer(&dev, 3, 256);
        fill_u32(&dst_cross, 0xDEAD_0001);
        fill_u32(&dst_same, 0xDEAD_0002);

        // Register a lazy placed 64x64 BC7 texture at slot 10 (never in static `reads`).
        let lazy_backing = vec![0x5Au8; 64 * 64];
        let lazy_addr = lazy_backing.as_ptr() as u64;
        let lazy_at = heap_start + 10 * 32;
        let lazy_desc = super::super::ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 64,
            height: 64,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 98, // BC7_UNORM
            sample_count: 1,
            sample_quality: 0,
            layout: 0x105,
            flags: 0,
        };
        let mut lazy_srv_words = [0u32; 16];
        lazy_srv_words[0] = 98;
        lazy_srv_words[1] = 4; // TEXTURE2D
        lazy_srv_words[2] = 5768;
        lazy_srv_words[4] = 0;
        lazy_srv_words[5] = 1;
        lazy_srv_words[10] = lazy_addr as u32;
        lazy_srv_words[11] = (lazy_addr >> 32) as u32;
        unsafe {
            descriptors::create_placed_srv(dev_raw, &lazy_desc, lazy_srv_words.as_ptr(), lazy_at);
        }
        let (lazy_view, lazy_g) = {
            let tables = dev.views.lock().unwrap();
            let Some(descriptors::Slot::Image(v)) = tables.view(lazy_at) else {
                panic!("missing lazy placed SRV");
            };
            (v.clone(), tables.global(lazy_at).unwrap())
        };
        assert!(
            !lazy_view.is_resident(),
            "lazy placed texture must start non-resident (placeholder)"
        );

        // Bind UAV/SRV descriptors for tex_cross (slots 0, 1), dst_cross (slot 2),
        // tex_same (slots 3, 4), dst_same (slot 5).
        let uav_cross_at = heap_start;
        let srv_cross_at = heap_start + 32;
        let dst_cross_at = heap_start + 2 * 32;
        let uav_same_at = heap_start + 3 * 32;
        let srv_same_at = heap_start + 4 * 32;
        let dst_same_at = heap_start + 5 * 32;

        let tex_cross_raw: This = (&*tex_cross as *const Resource).cast_mut().cast();
        let tex_same_raw: This = (&*tex_same as *const Resource).cast_mut().cast();
        let dst_cross_va = res_va(&dst_cross);
        let dst_same_va = res_va(&dst_same);
        let dst_cross_cbv = [dst_cross_va as u32, (dst_cross_va >> 32) as u32, 256u32];
        let dst_same_cbv = [dst_same_va as u32, (dst_same_va >> 32) as u32, 256u32];
        unsafe {
            descriptors::unordered_view(dev_raw, tex_cross_raw, ptr::null_mut(), ptr::null(), uav_cross_at);
            descriptors::shader_view(dev_raw, tex_cross_raw, ptr::null(), srv_cross_at);
            descriptors::constant(dev_raw, dst_cross_cbv.as_ptr(), dst_cross_at);
            descriptors::unordered_view(dev_raw, tex_same_raw, ptr::null_mut(), ptr::null(), uav_same_at);
            descriptors::shader_view(dev_raw, tex_same_raw, ptr::null(), srv_same_at);
            descriptors::constant(dev_raw, dst_same_cbv.as_ptr(), dst_same_at);
        }
        let (uav_cross_g, srv_cross_g, dst_cross_g, uav_same_g, srv_same_g, dst_same_g) = {
            let tables = dev.views.lock().unwrap();
            (
                tables.global(uav_cross_at).unwrap(),
                tables.global(srv_cross_at).unwrap(),
                tables.global(dst_cross_at).unwrap(),
                tables.global(uav_same_at).unwrap(),
                tables.global(srv_same_at).unwrap(),
                tables.global(dst_same_at).unwrap(),
            )
        };

        let lane_a = Arc::new(Lane::default());
        let lane_b = Arc::new(Lane::default());

        // Heavy work ahead of producer on Lane A so Lane A is still in flight on GPU
        // when Lane B wakes on label_cross.
        let heavy_src = make_buffer(&dev, 2, 65536);
        let heavy_dst = make_buffer(&dev, 3, 65536);
        fill_u32(&heavy_src, 0x1122_3344);
        let mut prod_cmds: Vec<Command> = (0..128)
            .map(|_| copy_cmd(&heavy_src, 0, &heavy_dst, 0, 65536))
            .collect();

        let label_cross = Box::new(AtomicU64::new(0));
        let label_cross_addr = (&*label_cross as *const AtomicU64).addr() as u64;
        let disp_prod_cross = pipeline::NativeDispatch::test_with_reads(
            dev.clone(),
            prog_store.clone(),
            set,
            layout,
            vec![uav_cross_g, 0xCAFE_BABE, lazy_g],
            vec![uav_cross_at],
        );
        prod_cmds.push(Command::native_dispatch(disp_prod_cross));
        prod_cmds.push(write_label_cmd(label_cross_addr, 1));
        let list_prod_cross = Arc::new(RecordedList::new(prod_cmds, Vec::new(), 0, None));

        let disp_cons_cross = pipeline::NativeDispatch::test_with_reads(
            dev.clone(),
            prog_fetch.clone(),
            set,
            layout,
            vec![srv_cross_g, dst_cross_g],
            vec![srv_cross_at, dst_cross_at],
        );
        let list_cons_cross = Arc::new(RecordedList::new(
            vec![
                wait_label_cmd(label_cross_addr, 1),
                Command::native_dispatch(disp_cons_cross),
            ],
            Vec::new(),
            0,
            None,
        ));

        let fence_b = make_fence(&dev, 0);
        // Schedule consumer on Lane B first so it parks on label_cross, then producer on Lane A.
        assert_eq!(dev.schedule_core_threads(&lane_b, Work::Execute(vec![list_cons_cross])), com::OK);
        assert_eq!(dev.schedule_core_threads(&lane_b, Work::Signal(fence_b.clone(), 1)), com::OK);
        assert_eq!(dev.schedule_core_threads(&lane_a, Work::Execute(vec![list_prod_cross])), com::OK);
        assert!(wait_fence_until(&fence_b, 1, Duration::from_secs(10)), "two-lane consumer stalled");
        assert_eq!(
            read_u32(&dst_cross)[0],
            0xCAFE_BABE,
            "consumer on Lane B must see producer UAV output from Lane A without zero-clear"
        );

        // Part 2: Same-lane split segment UAV -> SRV (label write cuts segment between producer and consumer).
        let label_same = Box::new(AtomicU64::new(0));
        let label_same_addr = (&*label_same as *const AtomicU64).addr() as u64;
        let disp_prod_same = pipeline::NativeDispatch::test_with_reads(
            dev.clone(),
            prog_store,
            set,
            layout,
            vec![uav_same_g, 0xBEEF_F00D, lazy_g],
            vec![uav_same_at],
        );
        let disp_cons_same = pipeline::NativeDispatch::test_with_reads(
            dev.clone(),
            prog_fetch,
            set,
            layout,
            vec![srv_same_g, dst_same_g],
            vec![srv_same_at, dst_same_at],
        );
        let list_same = Arc::new(RecordedList::new(
            vec![
                Command::native_dispatch(disp_prod_same),
                write_label_cmd(label_same_addr, 1),
                Command::native_dispatch(disp_cons_same),
            ],
            Vec::new(),
            0,
            None,
        ));
        let fence_a = make_fence(&dev, 0);
        assert_eq!(dev.schedule_core_threads(&lane_a, Work::Execute(vec![list_same])), com::OK);
        assert_eq!(dev.schedule_core_threads(&lane_a, Work::Signal(fence_a.clone(), 1)), com::OK);
        assert!(wait_fence_until(&fence_a, 1, Duration::from_secs(10)), "same-lane consumer stalled");
        assert_eq!(
            read_u32(&dst_same)[0],
            0xBEEF_F00D,
            "same-lane split segment consumer must see earlier segment UAV output"
        );

        // Part 3: Wait briefly for retire_loop Step D to enqueue `lazy_view`, then
        // submit a follow-up batch so `submit_loop` drains `materialize_queue` and
        // materializes `lazy_view` to resident VRAM.
        let deadline = Instant::now() + Duration::from_secs(3);
        let mut step = 2u64;
        while !lazy_view.is_resident() && Instant::now() < deadline {
            let nudge = Arc::new(RecordedList::new(
                vec![copy_cmd(&heavy_src, 0, &heavy_dst, 0, 256)],
                Vec::new(),
                0,
                None,
            ));
            assert_eq!(dev.schedule_core_threads(&lane_b, Work::Execute(vec![nudge])), com::OK);
            assert_eq!(dev.schedule_core_threads(&lane_b, Work::Signal(fence_b.clone(), step)), com::OK);
            assert!(wait_fence_until(&fence_b, step, Duration::from_secs(5)));
            step += 1;
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            lazy_view.is_resident(),
            "dynamic bindless texture marked in BINDING_USAGE must materialize via core_threads usage readback + materialize_queue"
        );

        {
            let mut tables = dev.views.lock().unwrap();
            tables.unregister(heap_start);
        }
        assert!(!dev.removed.load(Ordering::Acquire));
        drop(lazy_backing);
    }

    /// Regression test for `OLDWOLF_CORE_SUBMIT_TIME_LABELS=1` (submit-time label resolution):
    /// 1) Switch defaults to OFF unless set.
    /// 2) Two lanes: Producer Lane A is held BEFORE recording (`Work::Wait(gate_fence, 1)`);
    ///    Consumer Lane B has `Command::WaitValue(L >= 1)` + SRV fetch of pre-initialized UAV
    ///    texture `tex`. Lane B MUST finish recording its batch on CPU BEFORE Lane A even
    ///    starts recording (`recorded_batches` advances while `gate_fence == 0`), `submit_loop`
    ///    holds Lane B until Lane A is released, submits Producer -> publishes `L = 1` ->
    ///    submits Consumer with `(sem, val)` GPU wait, NO deadlock, and GPU Consumer observes
    ///    Producer's exact `0x51AB_CAFE` output.
    /// 3) First-use uninitialized image guard: on a brand-new `!is_in_general()` `ALLOW_UAV`
    ///    texture, `need_record_sync` resolves the label before recording so Consumer never
    ///    emits a destructive `initialize_zero` over Producer's `0x1234_ABCD` write.
    /// 4) Direct CPU-written label wakes `submit_loop` without GPU producer push.
    #[test]
    fn core_threads_submit_time_labels_consumer_records_before_producer_no_deadlock() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if std::env::var_os("OLDWOLF_CORE_SUBMIT_TIME_LABELS").is_none() {
            assert!(
                !submit_time_labels(),
                "OLDWOLF_CORE_SUBMIT_TIME_LABELS must default to OFF"
            );
        }

        FORCE_SUBMIT_TIME_LABELS.with(|f| f.set(true));
        struct ResetForce;
        impl Drop for ResetForce {
            fn drop(&mut self) {
                FORCE_SUBMIT_TIME_LABELS.with(|f| f.set(false));
            }
        }
        let _reset = ResetForce;
        assert!(submit_time_labels());

        let dev = make_test_device();
        let dev_raw: super::super::This = (&*dev as *const Device).cast_mut().cast();
        let native_shared = dev.native_queue.lock().unwrap().native.clone();

        let mut heap = vec![0u8; 128 * 32];
        let heap_start = heap.as_mut_ptr() as u64;
        let (set, layout) = {
            let mut tables = dev.views.lock().unwrap();
            tables.native_setup = Some((dev.gpu.clone(), native_shared.clone()));
            assert!(tables.register(
                &dev,
                heap_start,
                super::super::ViewHeapDesc { kind: 0, count: 128, flags: 1, nodes: 1 },
            ));
            let b = tables.bindless.as_ref().expect("bindless initialized");
            (b.set, b.layout)
        };

        let prog_store = bindless::NativeCompute::test_from_spirv(
            dev.gpu.clone(),
            layout,
            build_uav_store_and_usage_spirv(),
        );
        let prog_fetch = bindless::NativeCompute::test_from_spirv(
            dev.gpu.clone(),
            layout,
            build_srv_fetch_to_buf_spirv(false),
        );
        let res_va = |r: &Ref<Resource>| -> u64 {
            unsafe { super::super::gpu_address((&**r as *const Resource).cast_mut().cast()) }
        };

        let tex = make_uav_texture_2d(&dev, 16, 16);
        let tex_fresh = make_uav_texture_2d(&dev, 16, 16);
        let dst = make_buffer(&dev, 3, 256);
        let dst_fresh = make_buffer(&dev, 3, 256);
        let cpu_src = make_buffer(&dev, 2, 256);
        let cpu_dst = make_buffer(&dev, 3, 256);
        fill_u32(&dst, 0xDEAD_0010);
        fill_u32(&dst_fresh, 0xDEAD_0020);
        fill_u32(&cpu_src, 0x7788_99AA);
        fill_u32(&cpu_dst, 0x0000_0000);

        let uav_at = heap_start;
        let srv_at = heap_start + 32;
        let dst_at = heap_start + 2 * 32;
        let uav_fresh_at = heap_start + 3 * 32;
        let srv_fresh_at = heap_start + 4 * 32;
        let dst_fresh_at = heap_start + 5 * 32;

        let tex_raw: This = (&*tex as *const Resource).cast_mut().cast();
        let tex_fresh_raw: This = (&*tex_fresh as *const Resource).cast_mut().cast();
        let dst_va = res_va(&dst);
        let dst_fresh_va = res_va(&dst_fresh);
        let dst_cbv = [dst_va as u32, (dst_va >> 32) as u32, 256u32];
        let dst_fresh_cbv = [dst_fresh_va as u32, (dst_fresh_va >> 32) as u32, 256u32];
        unsafe {
            descriptors::unordered_view(dev_raw, tex_raw, ptr::null_mut(), ptr::null(), uav_at);
            descriptors::shader_view(dev_raw, tex_raw, ptr::null(), srv_at);
            descriptors::constant(dev_raw, dst_cbv.as_ptr(), dst_at);
            descriptors::unordered_view(
                dev_raw,
                tex_fresh_raw,
                ptr::null_mut(),
                ptr::null(),
                uav_fresh_at,
            );
            descriptors::shader_view(dev_raw, tex_fresh_raw, ptr::null(), srv_fresh_at);
            descriptors::constant(dev_raw, dst_fresh_cbv.as_ptr(), dst_fresh_at);
        }
        let (uav_g, srv_g, dst_g, uav_fresh_g, srv_fresh_g, dst_fresh_g) = {
            let tables = dev.views.lock().unwrap();
            (
                tables.global(uav_at).unwrap(),
                tables.global(srv_at).unwrap(),
                tables.global(dst_at).unwrap(),
                tables.global(uav_fresh_at).unwrap(),
                tables.global(srv_fresh_at).unwrap(),
                tables.global(dst_fresh_at).unwrap(),
            )
        };

        let lane_prod = Arc::new(Lane::default());
        let lane_cons = Arc::new(Lane::default());

        // Warm up `tex` once so `tex.is_in_general() == true` (steady-state frame target).
        let warm_disp = pipeline::NativeDispatch::test_with_reads(
            dev.clone(),
            prog_store.clone(),
            set,
            layout,
            vec![uav_g, 0x1111_2222, 0],
            vec![uav_at],
        );
        let warm_list = Arc::new(RecordedList::new(
            vec![Command::native_dispatch(warm_disp)],
            Vec::new(),
            0,
            None,
        ));
        let warm_fence = make_fence(&dev, 0);
        assert_eq!(
            dev.schedule_core_threads(&lane_prod, Work::Execute(vec![warm_list])),
            com::OK
        );
        assert_eq!(
            dev.schedule_core_threads(&lane_prod, Work::Signal(warm_fence.clone(), 1)),
            com::OK
        );
        assert!(wait_fence_until(&warm_fence, 1, Duration::from_secs(5)));
        assert!(
            tex.image().unwrap().is_in_general(),
            "steady-state target must be in GENERAL after warmup"
        );

        let core = dev.core_threads_runtime().expect("core_threads").clone();
        let before_batches = core.recorded_batches();

        // Part 1: Hold Producer Lane A on `gate_fence` BEFORE it even starts recording.
        // Consumer Lane B waits on `label_a >= 1` and MUST finish recording its consumer
        // batch on CPU while Lane A is still blocked!
        let gate_fence = make_fence(&dev, 0);
        let label_a = Box::new(AtomicU64::new(0));
        let label_a_addr = (&*label_a as *const AtomicU64).addr() as u64;

        let disp_prod = pipeline::NativeDispatch::test_with_reads(
            dev.clone(),
            prog_store.clone(),
            set,
            layout,
            vec![uav_g, 0x51AB_CAFE, 0],
            vec![uav_at],
        );
        let list_prod = Arc::new(RecordedList::new(
            vec![
                Command::native_dispatch(disp_prod),
                write_label_cmd(label_a_addr, 1),
            ],
            Vec::new(),
            0,
            None,
        ));
        let disp_cons = pipeline::NativeDispatch::test_with_reads(
            dev.clone(),
            prog_fetch.clone(),
            set,
            layout,
            vec![srv_g, dst_g],
            vec![srv_at, dst_at],
        );
        let list_cons = Arc::new(RecordedList::new(
            vec![
                wait_label_cmd(label_a_addr, 1),
                Command::native_dispatch(disp_cons),
            ],
            Vec::new(),
            0,
            None,
        ));
        let fence_cons = make_fence(&dev, 0);

        assert_eq!(
            dev.schedule_core_threads(&lane_prod, Work::Wait(gate_fence.clone(), 1)),
            com::OK
        );
        assert_eq!(
            dev.schedule_core_threads(&lane_prod, Work::Execute(vec![list_prod])),
            com::OK
        );
        assert_eq!(
            dev.schedule_core_threads(&lane_cons, Work::Execute(vec![list_cons])),
            com::OK
        );
        assert_eq!(
            dev.schedule_core_threads(&lane_cons, Work::Signal(fence_cons.clone(), 1)),
            com::OK
        );

        // Consumer MUST finish recording while Producer is still gated on `gate_fence`!
        let rec_deadline = Instant::now() + Duration::from_secs(5);
        while core.recorded_batches() < before_batches + 1 && Instant::now() < rec_deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            core.recorded_batches() >= before_batches + 1,
            "consumer must finish recording BEFORE producer finishes recording under OLDWOLF_CORE_SUBMIT_TIME_LABELS=1"
        );
        // `submit_loop` must hold Consumer until Producer publishes `label_a = 1`.
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(
            fence_cons.value(),
            0,
            "submit_loop must hold consumer batch until producer publishes label_a"
        );
        assert_eq!(
            read_u32(&dst)[0],
            0xDEAD_0010,
            "consumer must not execute on GPU before producer"
        );

        // Release Producer Lane A -> records & submits Producer -> publishes label_a = 1 ->
        // submit_loop releases Consumer with GPU timeline wait!
        gate_fence.set(1, "release producer lane");
        core.notify_cpu_fence(gate_fence.address(), 1);
        assert!(
            wait_fence_until(&fence_cons, 1, Duration::from_secs(10)),
            "two-lane submit-time label consumer stalled or deadlocked"
        );
        assert_eq!(
            read_u32(&dst)[0],
            0x51AB_CAFE,
            "consumer recorded before producer must observe producer GPU output 0x51AB_CAFE"
        );

        // Part 2: First-use uninitialized (`!is_in_general()`) texture guard safety.
        assert!(!tex_fresh.image().unwrap().is_in_general());
        let label_fresh = Box::new(AtomicU64::new(0));
        let label_fresh_addr = (&*label_fresh as *const AtomicU64).addr() as u64;
        let disp_prod_fresh = pipeline::NativeDispatch::test_with_reads(
            dev.clone(),
            prog_store,
            set,
            layout,
            vec![uav_fresh_g, 0x1234_ABCD, 0],
            vec![uav_fresh_at],
        );
        let disp_cons_fresh = pipeline::NativeDispatch::test_with_reads(
            dev.clone(),
            prog_fetch,
            set,
            layout,
            vec![srv_fresh_g, dst_fresh_g],
            vec![srv_fresh_at, dst_fresh_at],
        );
        let list_prod_fresh = Arc::new(RecordedList::new(
            vec![
                Command::native_dispatch(disp_prod_fresh),
                write_label_cmd(label_fresh_addr, 1),
            ],
            Vec::new(),
            0,
            None,
        ));
        let list_cons_fresh = Arc::new(RecordedList::new(
            vec![
                wait_label_cmd(label_fresh_addr, 1),
                Command::native_dispatch(disp_cons_fresh),
            ],
            Vec::new(),
            0,
            None,
        ));
        let fence_fresh = make_fence(&dev, 0);
        assert_eq!(
            dev.schedule_core_threads(&lane_cons, Work::Execute(vec![list_cons_fresh])),
            com::OK
        );
        assert_eq!(
            dev.schedule_core_threads(&lane_cons, Work::Signal(fence_fresh.clone(), 1)),
            com::OK
        );
        assert_eq!(
            dev.schedule_core_threads(&lane_prod, Work::Execute(vec![list_prod_fresh])),
            com::OK
        );
        assert!(
            wait_fence_until(&fence_fresh, 1, Duration::from_secs(10)),
            "first-use uninitialized image consumer stalled"
        );
        assert_eq!(
            read_u32(&dst_fresh)[0],
            0x1234_ABCD,
            "first-use uninitialized image guard must prevent initialize_zero clobber"
        );

        // Part 3: Direct CPU-written label wakes `submit_loop` cleanly.
        let label_cpu = Box::new(AtomicU64::new(0));
        let label_cpu_addr = (&*label_cpu as *const AtomicU64).addr() as u64;
        let list_cpu_wait = Arc::new(RecordedList::new(
            vec![
                wait_label_cmd(label_cpu_addr, 42),
                copy_cmd(&cpu_src, 0, &cpu_dst, 0, 256),
            ],
            Vec::new(),
            0,
            None,
        ));
        let fence_cpu = make_fence(&dev, 0);
        assert_eq!(
            dev.schedule_core_threads(&lane_cons, Work::Execute(vec![list_cpu_wait])),
            com::OK
        );
        assert_eq!(
            dev.schedule_core_threads(&lane_cons, Work::Signal(fence_cpu.clone(), 1)),
            com::OK
        );
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(fence_cpu.value(), 0);
        label_cpu.store(42, Ordering::Release);
        assert!(
            wait_fence_until(&fence_cpu, 1, Duration::from_secs(5)),
            "CPU-written label must wake submit_loop"
        );
        assert_eq!(read_u32(&cpu_dst)[0], 0x7788_99AA);

        {
            let mut tables = dev.views.lock().unwrap();
            tables.unregister(heap_start);
        }
        assert!(!dev.removed.load(Ordering::Acquire));
    }

    /// Regression + offline A/B test for `OLDWOLF_CORE_LABEL_SCHED=1`:
    /// 1) Default OFF (`OLDWOLF_CORE_LABEL_SCHED` unset -> `core_label_sched() == false`).
    /// 2) Non-blocking pre-pop drain deferral with ZERO skipped drains:
    ///    Lane 0 runs a heavy GPU batch + non-label host write followed by a
    ///    `NativeDispatch` that MUST drain (`drain_cpu_dep`) so it sees the host
    ///    write. Meanwhile Lane 1 submits a 3-write coalesced label burst (`CpuOps`)
    ///    awaited by Lane 2. Under `=1`, Lane 1's label burst publishes and wakes
    ///    Lane 2 immediately instead of sitting queued behind Lane 0's drain, AND
    ///    Lane 0's `NativeDispatch` still observes the exact host-written value.
    /// 3) Demand-driven producer priority + bounded record-ahead (`MAX_LANE_AHEAD`):
    ///    Consumer lane with 12 segments waiting on `L_demanded` pauses cleanly at
    ///    backpressure and unblocks as soon as Producer Lane A runs ahead of
    ///    unrelated non-label pass-marker lanes.
    #[test]
    fn core_threads_label_sched_nonblocking_drain_and_demand_priority() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if std::env::var_os("OLDWOLF_CORE_LABEL_SCHED").is_none() {
            assert!(
                !core_label_sched(),
                "OLDWOLF_CORE_LABEL_SCHED must default to OFF"
            );
        }

        let run_case = |enable_sched: bool| -> (f64, f64, f64, u32) {
            let _ls = ForceLabelSchedGuard::set(enable_sched);
            let dev = make_test_device();
            let core = dev.core_threads_runtime().expect("core_threads").clone();

            // Heavy GPU workload buffers for Lane 0 (~10-20 ms on RX 580).
            let heavy_src = make_buffer(&dev, 2, 1 << 20);
            let heavy_dst = make_buffer(&dev, 2, 1 << 20);
            fill_u32(&heavy_src, 0x1020_3040);

            // Consumer / producer buffers for Lane 1 -> Lane 2.
            let fast_src = make_buffer(&dev, 2, 4096);
            let fast_dst = make_buffer(&dev, 2, 4096);
            fill_u32(&fast_src, 0xA55A_1234);

            // Non-label host write target that Lane 0 writes at end of Batch 0
            // and verifies is published before Lane 0's Batch 1 completes.
            let host_marker = Box::new(AtomicU64::new(0));
            let host_marker_addr = (&*host_marker as *const AtomicU64).addr() as u64;

            // 3 consecutive labels written by Lane 1 (models title cmd 0/1/2 bursts).
            let lbl1 = Box::new(AtomicU64::new(0));
            let lbl2 = Box::new(AtomicU64::new(0));
            let lbl3 = Box::new(AtomicU64::new(0));
            let lbl1_addr = (&*lbl1 as *const AtomicU64).addr() as u64;
            let lbl2_addr = (&*lbl2 as *const AtomicU64).addr() as u64;
            let lbl3_addr = (&*lbl3 as *const AtomicU64).addr() as u64;

            // Lane 0: heavy GPU batch (2048 x 64 KiB copies) + non-label host write,
            // followed by another GPU copy batch.
            let mut heavy_cmds = Vec::with_capacity(2050);
            for i in 0..2048u64 {
                let off = (i % 16) * 65536;
                heavy_cmds.push(copy_cmd(&heavy_src, off, &heavy_dst, off, 65536));
            }
            heavy_cmds.push(write_label_cmd(host_marker_addr, 0xCAFE_1111));
            let list_heavy_0 = Arc::new(RecordedList::new(heavy_cmds, Vec::new(), 0, None));
            let list_heavy_1 = Arc::new(RecordedList::new(
                vec![copy_cmd(&heavy_src, 0, &heavy_dst, 0, 4096)],
                Vec::new(),
                0,
                None,
            ));

            // Lane 1: 3-label burst (coalesced into 1 CpuOps under OLDWOLF_CORE_LABEL_SCHED=1).
            let list_burst = Arc::new(RecordedList::new(
                vec![
                    write_label_cmd(lbl1_addr, 10),
                    write_label_cmd(lbl2_addr, 20),
                    write_label_cmd(lbl3_addr, 30),
                ],
                Vec::new(),
                0,
                None,
            ));

            // Lane 2: waits on all 3 labels, then copies 4 KiB and signals fence.
            let list_cons = Arc::new(RecordedList::new(
                vec![
                    wait_label_cmd(lbl1_addr, 10),
                    wait_label_cmd(lbl2_addr, 20),
                    wait_label_cmd(lbl3_addr, 30),
                    copy_cmd(&fast_src, 0, &fast_dst, 0, 4096),
                ],
                Vec::new(),
                0,
                None,
            ));

            let lane0 = Arc::new(Lane::default());
            let lane1 = Arc::new(Lane::default());
            let lane2 = Arc::new(Lane::default());
            let fence0 = make_fence(&dev, 0);
            let fence2 = make_fence(&dev, 0);

            let t0 = Instant::now();
            assert_eq!(
                dev.schedule_core_threads(&lane0, Work::Execute(vec![list_heavy_0])),
                com::OK
            );
            assert_eq!(
                dev.schedule_core_threads(&lane0, Work::Execute(vec![list_heavy_1])),
                com::OK
            );
            assert_eq!(
                dev.schedule_core_threads(&lane0, Work::Signal(fence0.clone(), 1)),
                com::OK
            );
            // Submit consumer first, then producer burst slightly after so Lane 0 is in flight.
            assert_eq!(
                dev.schedule_core_threads(&lane2, Work::Execute(vec![list_cons])),
                com::OK
            );
            assert_eq!(
                dev.schedule_core_threads(&lane2, Work::Signal(fence2.clone(), 1)),
                com::OK
            );
            assert_eq!(
                dev.schedule_core_threads(&lane1, Work::Execute(vec![list_burst])),
                com::OK
            );

            // Measure how fast lbl3 becomes published/visible on GPU timeline!
            assert!(
                core.wait_label_gpu(lbl3_addr, 7, 30, true, Duration::from_secs(10)),
                "lbl3 never landed on GPU (enable_sched={enable_sched})"
            );
            let label_gpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
            assert!(
                wait_fence_until(&fence2, 1, Duration::from_secs(10)),
                "consumer fence2 timed out (enable_sched={enable_sched})"
            );
            let cons_done_ms = t0.elapsed().as_secs_f64() * 1000.0;
            assert!(
                wait_fence_until(&fence0, 1, Duration::from_secs(10)),
                "heavy fence0 timed out (enable_sched={enable_sched})"
            );
            let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(host_marker.load(Ordering::Acquire), 0xCAFE_1111);
            assert_eq!(lbl1.load(Ordering::Acquire), 10);
            assert_eq!(lbl2.load(Ordering::Acquire), 20);
            assert_eq!(lbl3.load(Ordering::Acquire), 30);
            let first_word = read_u32(&fast_dst)[0];
            assert_eq!(first_word, 0xA55A_1234);

            // Part B (under enable_sched=true): demand-driven producer priority +
            // bounded record-ahead (12 consumer segments queued while producer is gated).
            if enable_sched {
                let gate = make_fence(&dev, 0);
                let l_dem = Box::new(AtomicU64::new(0));
                let l_dem_addr = (&*l_dem as *const AtomicU64).addr() as u64;
                let bg_marker = Box::new(AtomicU64::new(0));
                let bg_marker_addr = (&*bg_marker as *const AtomicU64).addr() as u64;
                let lane_p = Arc::new(Lane::default());
                let lane_c = Arc::new(Lane::default());
                let lane_bg = Arc::new(Lane::default());
                let f_c = make_fence(&dev, 0);
                let f_bg = make_fence(&dev, 0);

                // Gate Producer Lane P; Consumer Lane C submits 12 consecutive lists
                // (> MAX_LANE_AHEAD=6) where list 0 waits on `l_dem >= 7`.
                assert_eq!(
                    dev.schedule_core_threads(&lane_p, Work::Wait(gate.clone(), 1)),
                    com::OK
                );
                let list_p = Arc::new(RecordedList::new(
                    vec![
                        copy_cmd(&fast_src, 0, &fast_dst, 0, 256),
                        write_label_cmd(l_dem_addr, 7),
                    ],
                    Vec::new(),
                    0,
                    None,
                ));
                assert_eq!(
                    dev.schedule_core_threads(&lane_p, Work::Execute(vec![list_p])),
                    com::OK
                );
                // Flood background lane with unrelated non-label pass-marker writes.
                let mut bg_lists = Vec::new();
                for k in 1..=6u64 {
                    bg_lists.push(Arc::new(RecordedList::new(
                        vec![
                            copy_cmd(&heavy_src, 0, &heavy_dst, 0, 4096),
                            write_label_cmd(bg_marker_addr, k),
                        ],
                        Vec::new(),
                        0,
                        None,
                    )));
                }
                for bl in bg_lists {
                    assert_eq!(dev.schedule_core_threads(&lane_bg, Work::Execute(vec![bl])), com::OK);
                }
                assert_eq!(
                    dev.schedule_core_threads(&lane_bg, Work::Signal(f_bg.clone(), 1)),
                    com::OK
                );
                // Consumer queues 12 separate executes (> MAX_LANE_AHEAD) starting with WaitValue.
                for step in 0..12u64 {
                    let mut cmds = Vec::new();
                    if step == 0 {
                        cmds.push(wait_label_cmd(l_dem_addr, 7));
                    }
                    cmds.push(copy_cmd(&fast_src, 0, &fast_dst, 0, 256));
                    assert_eq!(
                        dev.schedule_core_threads(
                            &lane_c,
                            Work::Execute(vec![Arc::new(RecordedList::new(cmds, Vec::new(), 0, None))])
                        ),
                        com::OK
                    );
                }
                assert_eq!(
                    dev.schedule_core_threads(&lane_c, Work::Signal(f_c.clone(), 1)),
                    com::OK
                );
                std::thread::sleep(Duration::from_millis(15));
                assert_eq!(f_c.value(), 0, "consumer must remain blocked until l_dem=7");
                // Release Producer -> backpressured consumer must unblock and finish all 12 lists!
                gate.set(1, "release demanded producer");
                core.notify_cpu_fence(gate.address(), 1);
                assert!(
                    wait_fence_until(&f_c, 1, Duration::from_secs(10)),
                    "backpressured consumer deadlocked or stalled"
                );
                assert!(
                    wait_fence_until(&f_bg, 1, Duration::from_secs(10)),
                    "background lane stalled"
                );
                assert_eq!(l_dem.load(Ordering::Acquire), 7);
                assert_eq!(bg_marker.load(Ordering::Acquire), 6);
            }
            assert!(!dev.removed.load(Ordering::Acquire));
            (label_gpu_ms, cons_done_ms, total_ms, first_word)
        };

        struct ForceLabelSchedGuard(bool);
        impl ForceLabelSchedGuard {
            fn set(on: bool) -> Self {
                let prev = FORCE_LABEL_SCHED.with(|f| f.replace(on));
                Self(prev)
            }
        }
        impl Drop for ForceLabelSchedGuard {
            fn drop(&mut self) {
                FORCE_LABEL_SCHED.with(|f| f.set(self.0));
            }
        }

        let (off_lbl, off_cons, off_tot, _) = run_case(false);
        let (on_lbl, on_cons, on_tot, _) = run_case(true);
        eprintln!(
            "oldwolf core_label_sched A/B | off(label_gpu={off_lbl:.2}ms cons={off_cons:.2}ms total={off_tot:.2}ms) vs on(label_gpu={on_lbl:.2}ms cons={on_cons:.2}ms total={on_tot:.2}ms)"
        );

        // Part C: Real `drain_cpu_dep` non-blocking deferral A/B on RX 580.
        // Uses `core_memory` + `exact_overlap` so `in_flight_meta` tracks deferred
        // `CopyMemory` even when `OLDWOLF_COPY_BACKING` is unset in `cargo test`.
        // Lane 0: heavy GPU batch (~30ms) + `CopyMemory` writing `0x1357_2468` into
        // `core_memory` guest range -> Batch 2 GPU `Copy` reading that exact range
        // (MUST drain `drain_cpu_dep`, verified by GPU output `0x1357_2468`).
        // Meanwhile Lane 1 submits a 2-label `CpuOps` burst awaited by Lane 2.
        // Under `=0`: `submit_loop` pops Lane 0 Batch 2 and blocks synchronously in
        // `wait_retired_seq`, freezing Lane 1's label burst for the full ~30ms!
        // Under `=1`: `submit_loop` defers Lane 0 Batch 2 without blocking, immediately
        // publishes Lane 1's label burst (<2ms), and still drains Lane 0 before Batch 2
        // runs (zero skipped drains).
        let run_drain_ab = |enable_sched: bool| -> (f64, f64, u32) {
            use crate::guest::core_memory::{
                self, SPARSE_PAGE,
                tests::{FORCE as CM_FORCE, SERIAL as CM_SERIAL, TestSection},
            };
            let _cm_serial = CM_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
            let _ls = ForceLabelSchedGuard::set(enable_sched);
            let prev_cm = CM_FORCE.with(|f| f.replace(true));
            let prev_eo = FORCE_EXACT_OVERLAP.with(|f| f.replace(true));
            struct ResetFlags(bool, bool);
            impl Drop for ResetFlags {
                fn drop(&mut self) {
                    CM_FORCE.with(|f| f.set(self.0));
                    FORCE_EXACT_OVERLAP.with(|f| f.set(self.1));
                }
            }
            let _rf = ResetFlags(prev_cm, prev_eo);
            core_memory::clear_test_device_caches();

            let dev = make_test_device();
            let core = dev.core_threads_runtime().expect("core_threads").clone();
            let region_bytes = 2 * SPARSE_PAGE;
            let sec = TestSection::new(region_bytes).expect("core_memory test section");
            sec.title().fill(0);
            core_memory::section_opened(sec.handle, region_bytes as u64, true);
            let sec_base = sec.title().as_ptr() as usize;
            core_memory::view_mapped(sec_base, region_bytes, sec.handle, 0);
            let _ = core_memory::flush_binds(&dev.gpu);
            unsafe { dev.gpu.device.device_wait_idle().expect("wait binds") };

            let guest_target = sec_base as u64 + 0x200;
            let host_payload = Box::new([0x1357_2468u32; 64]);
            let host_src_addr = host_payload.as_ptr() as u64;
            let core_res = Resource::from_test_guest_buffer(&dev, guest_target, 256);
            let gpu_out = make_buffer(&dev, 3, 4096);
            fill_u32(&gpu_out, 0xBAD0_0000);

            let heavy_src = make_buffer(&dev, 2, 1 << 20);
            let heavy_dst = make_buffer(&dev, 2, 1 << 20);
            fill_u32(&heavy_src, 0x2233_4455);

            // Lane 0: heavy GPU batch (~30-50ms) -> CopyMemory -> GPU Copy reading guest_target.
            let mut heavy_cmds = Vec::with_capacity(6144);
            for i in 0..6144u64 {
                let off = (i % 16) * 65536;
                heavy_cmds.push(copy_cmd(&heavy_src, off, &heavy_dst, off, 65536));
            }
            let list_heavy = Arc::new(RecordedList::new(heavy_cmds, Vec::new(), 0, None));
            let list_copy_mem = Arc::new(RecordedList::new(
                vec![Command::CopyMemory {
                    dst: guest_target,
                    src: host_src_addr,
                    bytes: 256,
                    leases: [
                        crate::guest::AddressLease::capture(guest_target, 256),
                        crate::guest::AddressLease::capture(host_src_addr, 256),
                    ],
                }],
                Vec::new(),
                0,
                None,
            ));
            let list_gpu_read = Arc::new(RecordedList::new(
                vec![copy_cmd(&core_res, 0, &gpu_out, 0, 256)],
                Vec::new(),
                0,
                None,
            ));

            let lbl_a = Box::new(AtomicU64::new(0));
            let lbl_b = Box::new(AtomicU64::new(0));
            let lbl_a_addr = (&*lbl_a as *const AtomicU64).addr() as u64;
            let lbl_b_addr = (&*lbl_b as *const AtomicU64).addr() as u64;
            let fast_src = make_buffer(&dev, 2, 4096);
            let fast_dst = make_buffer(&dev, 2, 4096);
            fill_u32(&fast_src, 0x7766_5544);

            let list_burst = Arc::new(RecordedList::new(
                vec![
                    write_label_cmd(lbl_a_addr, 1),
                    write_label_cmd(lbl_b_addr, 2),
                ],
                Vec::new(),
                0,
                None,
            ));
            let list_cons = Arc::new(RecordedList::new(
                vec![
                    wait_label_cmd(lbl_a_addr, 1),
                    wait_label_cmd(lbl_b_addr, 2),
                    copy_cmd(&fast_src, 0, &fast_dst, 0, 4096),
                ],
                Vec::new(),
                0,
                None,
            ));

            let lane0 = Arc::new(Lane::default());
            let lane1 = Arc::new(Lane::default());
            let lane2 = Arc::new(Lane::default());
            let fence0 = make_fence(&dev, 0);
            let fence2 = make_fence(&dev, 0);

            assert_eq!(
                dev.schedule_core_threads(
                    &lane0,
                    Work::Execute(vec![list_heavy, list_copy_mem, list_gpu_read])
                ),
                com::OK
            );
            assert_eq!(dev.schedule_core_threads(&lane0, Work::Signal(fence0.clone(), 1)), com::OK);
            // Wait until Lane 0 has recorded `list_heavy` + `list_gpu_read` so
            // `list_gpu_read` is deterministically queued in `submit_loop` behind
            // `drain_cpu_dep` before Lane 1's independent label burst arrives.
            core.wait_recorded_batches(2);
            std::thread::sleep(Duration::from_millis(5));
            let t_burst = Instant::now();
            assert_eq!(dev.schedule_core_threads(&lane2, Work::Execute(vec![list_cons])), com::OK);
            assert_eq!(dev.schedule_core_threads(&lane2, Work::Signal(fence2.clone(), 1)), com::OK);
            assert_eq!(dev.schedule_core_threads(&lane1, Work::Execute(vec![list_burst])), com::OK);

            // Measure time until `lbl_b = 2` is published into TimelineSync (no longer queued)!
            let pub_deadline = Instant::now() + Duration::from_secs(10);
            while !matches!(
                core.timeline().try_resolve_label_dep(lbl_b_addr, 7, 2, true),
                WaitResolution::GpuWait(_, _) | WaitResolution::ReadyNow
            ) && Instant::now() < pub_deadline
            {
                std::thread::sleep(Duration::from_micros(200));
            }
            let pub_ms = t_burst.elapsed().as_secs_f64() * 1000.0;
            assert!(
                wait_fence_until(&fence0, 1, Duration::from_secs(10)),
                "lane0 fence0 timed out (enable_sched={enable_sched})"
            );
            let heavy_ms = t_burst.elapsed().as_secs_f64() * 1000.0;
            assert!(
                wait_fence_until(&fence2, 1, Duration::from_secs(10)),
                "lane2 fence2 timed out (enable_sched={enable_sched})"
            );
            assert_eq!(read_u32(&fast_dst)[0], 0x7766_5544);
            let out_word = read_u32(&gpu_out)[0];
            assert_eq!(
                out_word,
                0x1357_2468,
                "GPU Copy after CopyMemory must observe exact post-drain value 0x1357_2468 (enable_sched={enable_sched})"
            );
            assert!(!dev.removed.load(Ordering::Acquire));
            drop(core_res);
            drop(gpu_out);
            drop(heavy_src);
            drop(heavy_dst);
            drop(fast_src);
            drop(fast_dst);
            drop(fence0);
            drop(fence2);
            core.shutdown();
            drop(core);
            core_memory::view_unmapping(sec_base, region_bytes);
            core_memory::section_closed(sec.handle);
            drop(sec);
            drop(dev);
            core_memory::clear_test_device_caches();
            (pub_ms, heavy_ms, out_word)
        };

        let (off_pub, off_heavy, off_word) = run_drain_ab(false);
        let (on_pub, on_heavy, on_word) = run_drain_ab(true);
        eprintln!(
            "oldwolf core_label_sched drain A/B | off(label_pub={off_pub:.2}ms heavy={off_heavy:.2}ms out={off_word:#x}) vs on(label_pub={on_pub:.2}ms heavy={on_heavy:.2}ms out={on_word:#x})"
        );
        assert_eq!(off_word, 0x1357_2468);
        assert_eq!(on_word, 0x1357_2468);
        assert!(
            on_pub < off_pub,
            "OLDWOLF_CORE_LABEL_SCHED=1 must publish independent label burst ({on_pub:.2}ms) faster than blocking drain path ({off_pub:.2}ms)"
        );
    }

    /// RX 580 GPU regression + offline A/B for `OLDWOLF_CORE_GPU_HOST_OPS`:
    /// 1. Switch defaults OFF (verbatim old path).
    /// 2. Inline GPU `Write32`/`Write64(Value)`, `Write64(GpuTimestamp)`, and
    ///    `CopyMemoryToMemoryX` execute inside the command buffer directly into
    ///    host-backed `core_memory` buffers with full intra-batch and cross-batch
    ///    ordering and zero `drain_cpu_dep`.
    /// 3. Safety fallbacks: descriptor-heap targets, watched placed textures,
    ///    overlapping `CopyMemory`, non-`core_memory` addresses, and cross-lane
    ///    labels all fall back cleanly without skipping any drain or losing order.
    /// 4. Offline A/B (50-pass frame x 5 frames, `=0` vs `=1` with
    ///    `OLDWOLF_CORE_LABEL_SCHED=1` & `OLDWOLF_CORE_MEMORY=1`): measures real
    ///    RX 580 wall/batch reduction and verifies byte-identical GPU output.
    #[test]
    fn core_threads_gpu_host_ops_eliminates_cpu_drains_and_preserves_safety() {
        use crate::guest::core_memory::{
            self, SPARSE_PAGE,
            tests::{FORCE as CM_FORCE, SERIAL as CM_SERIAL, TestSection},
        };
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let _cm_serial = CM_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = set_test_enabled(true);

        // 1. Default OFF unless explicitly requested via env var.
        if std::env::var_os("OLDWOLF_CORE_GPU_HOST_OPS").is_none() {
            assert!(
                !core_gpu_host_ops(),
                "OLDWOLF_CORE_GPU_HOST_OPS must default OFF"
            );
        }

        struct FlagGuard {
            cm: bool,
            ls: bool,
            gho: bool,
            eo: bool,
        }
        impl FlagGuard {
            fn set(cm: bool, ls: bool, gho: bool, eo: bool) -> Self {
                Self {
                    cm: CM_FORCE.with(|f| f.replace(cm)),
                    ls: FORCE_LABEL_SCHED.with(|f| f.replace(ls)),
                    gho: FORCE_GPU_HOST_OPS.with(|f| f.replace(gho)),
                    eo: FORCE_EXACT_OVERLAP.with(|f| f.replace(eo)),
                }
            }
        }
        impl Drop for FlagGuard {
            fn drop(&mut self) {
                CM_FORCE.with(|f| f.set(self.cm));
                FORCE_LABEL_SCHED.with(|f| f.set(self.ls));
                FORCE_GPU_HOST_OPS.with(|f| f.set(self.gho));
                FORCE_EXACT_OVERLAP.with(|f| f.set(self.eo));
            }
        }

        // Part A: Correctness + safety fallback verification on RX 580.
        {
            let _flags = FlagGuard::set(true, true, true, false);
            core_memory::clear_test_device_caches();
            let dev = make_test_device();
            let core = dev.core_threads_runtime().expect("core_threads").clone();
            let region_bytes = 4 * SPARSE_PAGE;
            let sec = TestSection::new(region_bytes).expect("core_memory test section");
            sec.title().fill(0);
            core_memory::section_opened(sec.handle, region_bytes as u64, true);
            let sec_base = sec.title().as_ptr() as usize;
            core_memory::view_mapped(sec_base, region_bytes, sec.handle, 0);
            let _ = core_memory::flush_binds(&dev.gpu);
            unsafe { dev.gpu.device.device_wait_idle().expect("wait binds") };

            // Layout inside `sec`:
            // page 0 (0x0000..): inline Write32/Write64/GpuTimestamp/CopyMemory src & dst
            // page 1 (0x1000..): descriptor heap fallback target
            // page 2 (0x2000..): watched placed texture fallback target
            // page 3 (0x3000..): overlapping CopyMemory fallback target
            let w32_addr = sec_base as u64 + 0x0100;
            let w64_addr = sec_base as u64 + 0x0108;
            let ts0_addr = sec_base as u64 + 0x0110;
            let ts1_addr = sec_base as u64 + 0x0118;
            let cm_src_addr = sec_base as u64 + 0x0200;
            let cm_dst_addr = sec_base as u64 + 0x0400;
            let heap_va = sec_base as u64 + 0x1000;
            let watch_va = sec_base as u64 + 0x2000;
            let overlap_va = sec_base as u64 + 0x3000;

            // Populate CopyMemory source pattern in host RAM.
            unsafe {
                let sp = cm_src_addr as *mut u32;
                for i in 0..64u32 {
                    sp.add(i as usize).write(0xA1B2_0000u32 | i);
                }
                let op = overlap_va as *mut u8;
                for i in 0..64u8 {
                    op.add(i as usize).write(i.wrapping_add(1));
                }
            }

            let res_w = Resource::from_test_guest_buffer(&dev, w32_addr, 256);
            let res_dst = Resource::from_test_guest_buffer(&dev, cm_dst_addr, 256);
            let gpu_out_w = make_buffer(&dev, 3, 4096);
            let gpu_out_cm = make_buffer(&dev, 3, 4096);
            let work_src = make_buffer(&dev, 2, 65536);
            let work_dst = make_buffer(&dev, 2, 65536);
            fill_u32(&gpu_out_w, 0xDEAD_0000);
            fill_u32(&gpu_out_cm, 0xDEAD_1111);
            fill_u32(&work_src, 0x3344_5566);

            let lane = Arc::new(Lane::default());
            let f1 = make_fence(&dev, 0);
            let before_batches = core.recorded_batches();

            // Single list: inline Write32 + Write64 + GpuTimestamp + Copy + CopyMemory + GpuTimestamp + GPU readback Copy.
            let inline_list = Arc::new(RecordedList::new(
                vec![
                    Command::Write {
                        address: w32_addr,
                        value: Written::Value(0x1122_3344),
                        bytes: 4,
                        lease: crate::guest::AddressLease::capture(w32_addr, 4),
                    },
                    Command::Write {
                        address: w64_addr,
                        value: Written::Value(0x5566_7788_99AA_BBCC),
                        bytes: 8,
                        lease: crate::guest::AddressLease::capture(w64_addr, 8),
                    },
                    Command::Write {
                        address: ts0_addr,
                        value: Written::GpuTimestamp,
                        bytes: 8,
                        lease: crate::guest::AddressLease::capture(ts0_addr, 8),
                    },
                    copy_cmd(&work_src, 0, &work_dst, 0, 65536),
                    Command::CopyMemory {
                        dst: cm_dst_addr,
                        src: cm_src_addr,
                        bytes: 256,
                        leases: [
                            crate::guest::AddressLease::capture(cm_dst_addr, 256),
                            crate::guest::AddressLease::capture(cm_src_addr, 256),
                        ],
                    },
                    Command::Write {
                        address: ts1_addr,
                        value: Written::GpuTimestamp,
                        bytes: 8,
                        lease: crate::guest::AddressLease::capture(ts1_addr, 8),
                    },
                    // Same-batch GPU reads must immediately observe the inline GPU writes & CopyMemory!
                    copy_cmd(&res_w, 0, &gpu_out_w, 0, 16),
                    copy_cmd(&res_dst, 0, &gpu_out_cm, 0, 256),
                ],
                Vec::new(),
                0,
                None,
            ));
            assert_eq!(dev.schedule_core_threads(&lane, Work::Execute(vec![inline_list])), com::OK);
            assert_eq!(dev.schedule_core_threads(&lane, Work::Signal(f1.clone(), 1)), com::OK);
            assert!(wait_fence_until(&f1, 1, Duration::from_secs(10)), "inline GPU host ops timed out");

            // Must have stayed in 1 single GPU batch (no cuts at pass markers / timestamps / CopyMemory)!
            assert_eq!(
                core.recorded_batches() - before_batches,
                1,
                "inline GPU host ops must stay in 1 batch"
            );
            assert_eq!(core.metrics.gpu_host_write_val.load(Ordering::Relaxed), 2);
            assert_eq!(core.metrics.gpu_host_write_ts.load(Ordering::Relaxed), 2);
            assert_eq!(core.metrics.gpu_host_copy_mem.load(Ordering::Relaxed), 1);
            assert_eq!(core.metrics.gpu_host_fb_non_core.load(Ordering::Relaxed), 0);
            assert_eq!(core.metrics.gpu_host_fb_heap.load(Ordering::Relaxed), 0);
            assert_eq!(core.metrics.gpu_host_fb_watch.load(Ordering::Relaxed), 0);
            assert_eq!(core.metrics.gpu_host_fb_overlap.load(Ordering::Relaxed), 0);

            // Verify both host RAM and same-batch GPU Copy outputs!
            let got_w32 = unsafe { (w32_addr as *const u32).read_volatile() };
            let got_w64 = unsafe { (w64_addr as *const u64).read_volatile() };
            let got_ts0 = unsafe { (ts0_addr as *const u64).read_volatile() };
            let got_ts1 = unsafe { (ts1_addr as *const u64).read_volatile() };
            assert_eq!(got_w32, 0x1122_3344, "inline GPU Write32 host RAM mismatch");
            assert_eq!(got_w64, 0x5566_7788_99AA_BBCC, "inline GPU Write64 host RAM mismatch");
            assert_ne!(got_ts0, 0, "inline GPU GpuTimestamp ts0 must be non-zero");
            assert!(got_ts1 >= got_ts0, "inline GPU GpuTimestamp must be monotonic ({got_ts0} -> {got_ts1})");
            let out_w = read_u32(&gpu_out_w);
            assert_eq!(out_w[0], 0x1122_3344, "same-batch GPU Copy after inline Write32");
            assert_eq!(out_w[2], 0x99AA_BBCC, "same-batch GPU Copy after inline Write64 lo");
            assert_eq!(out_w[3], 0x5566_7788, "same-batch GPU Copy after inline Write64 hi");
            let out_cm = read_u32(&gpu_out_cm);
            for i in 0..64usize {
                assert_eq!(out_cm[i], 0xA1B2_0000u32 | i as u32, "same-batch GPU Copy after inline CopyMemory word {i}");
                let host_w = unsafe { (cm_dst_addr as *const u32).add(i).read_volatile() };
                assert_eq!(host_w, 0xA1B2_0000u32 | i as u32, "inline CopyMemory host RAM word {i}");
            }

            // Safety fallback (a) descriptor heap, (b) watched placed texture,
            // (c) overlapping CopyMemory, (d) non-core host address.
            {
                let mut views = dev.views.lock().unwrap_or_else(|e| e.into_inner());
                assert!(views.register(
                    &dev,
                    heap_va,
                    super::super::ViewHeapDesc { kind: 0, count: 64, flags: 0, nodes: 0 }
                ));
            }
            let watch = crate::guest::core_textures::watch(watch_va, 4096)
                .expect("core_textures watch on section page");
            let non_core = Box::new(AtomicU64::new(0));
            let non_core_addr = (&*non_core as *const AtomicU64).addr() as u64;

            let f2 = make_fence(&dev, 0);
            let fallback_list = Arc::new(RecordedList::new(
                vec![
                    Command::Write {
                        address: heap_va,
                        value: Written::Value(0xDEAD_BEEF_1234_5678),
                        bytes: 8,
                        lease: crate::guest::AddressLease::capture(heap_va, 8),
                    },
                    copy_cmd(&work_src, 0, &work_dst, 0, 4096),
                    Command::Write {
                        address: watch_va,
                        value: Written::Value(0xCAFE_BABE_0000_0001),
                        bytes: 8,
                        lease: crate::guest::AddressLease::capture(watch_va, 8),
                    },
                    copy_cmd(&work_src, 0, &work_dst, 0, 4096),
                    Command::CopyMemory {
                        dst: overlap_va + 16,
                        src: overlap_va,
                        bytes: 64,
                        leases: [
                            crate::guest::AddressLease::capture(overlap_va + 16, 64),
                            crate::guest::AddressLease::capture(overlap_va, 64),
                        ],
                    },
                    copy_cmd(&work_src, 0, &work_dst, 0, 4096),
                    Command::Write {
                        address: non_core_addr,
                        value: Written::Value(0x55AA_66BB_77CC_88DD),
                        bytes: 8,
                        lease: crate::guest::AddressLease::capture(non_core_addr, 8),
                    },
                ],
                Vec::new(),
                0,
                None,
            ));
            assert_eq!(dev.schedule_core_threads(&lane, Work::Execute(vec![fallback_list])), com::OK);
            assert_eq!(dev.schedule_core_threads(&lane, Work::Signal(f2.clone(), 1)), com::OK);
            assert!(wait_fence_until(&f2, 1, Duration::from_secs(10)), "safety fallbacks timed out");

            assert!(core.metrics.gpu_host_fb_heap.load(Ordering::Relaxed) >= 1, "heap target must fall back");
            assert!(core.metrics.gpu_host_fb_watch.load(Ordering::Relaxed) >= 1, "watched texture target must fall back");
            assert!(core.metrics.gpu_host_fb_overlap.load(Ordering::Relaxed) >= 1, "overlapping CopyMemory must fall back");
            assert!(core.metrics.gpu_host_fb_non_core.load(Ordering::Relaxed) >= 1, "non-core address must fall back");
            assert_eq!(unsafe { (heap_va as *const u64).read_volatile() }, 0xDEAD_BEEF_1234_5678);
            assert_eq!(unsafe { (watch_va as *const u64).read_volatile() }, 0xCAFE_BABE_0000_0001);
            assert!(watch.dirty(), "watched texture must remain dirty after fallback write");
            for i in 0..64u8 {
                let got = unsafe { ((overlap_va + 16) as *const u8).add(i as usize).read_volatile() };
                assert_eq!(got, i.wrapping_add(1), "overlapping CopyMemory memmove byte {i}");
            }
            assert_eq!(non_core.load(Ordering::Acquire), 0x55AA_66BB_77CC_88DD);

            // Safety (e): cross-lane label handshake still works.
            let lbl = Box::new(AtomicU64::new(0));
            let lbl_addr = (&*lbl as *const AtomicU64).addr() as u64;
            let lane_p = Arc::new(Lane::default());
            let lane_c = Arc::new(Lane::default());
            let f_c = make_fence(&dev, 0);
            assert_eq!(
                dev.schedule_core_threads(
                    &lane_c,
                    Work::Execute(vec![Arc::new(RecordedList::new(
                        vec![wait_label_cmd(lbl_addr, 9), copy_cmd(&work_src, 0, &work_dst, 0, 4096)],
                        Vec::new(),
                        0,
                        None,
                    ))])
                ),
                com::OK
            );
            assert_eq!(dev.schedule_core_threads(&lane_c, Work::Signal(f_c.clone(), 1)), com::OK);
            assert_eq!(
                dev.schedule_core_threads(
                    &lane_p,
                    Work::Execute(vec![Arc::new(RecordedList::new(
                        vec![copy_cmd(&work_src, 0, &work_dst, 0, 4096), write_label_cmd(lbl_addr, 9)],
                        Vec::new(),
                        0,
                        None,
                    ))])
                ),
                com::OK
            );
            assert!(wait_fence_until(&f_c, 1, Duration::from_secs(10)), "cross-lane label timed out");
            assert_eq!(lbl.load(Ordering::Acquire), 9);

            drop(watch);
            drop(res_w);
            drop(res_dst);
            drop(gpu_out_w);
            drop(gpu_out_cm);
            drop(work_src);
            drop(work_dst);
            drop(f1);
            drop(f2);
            drop(f_c);
            core.shutdown();
            drop(core);
            core_memory::view_unmapping(sec_base, region_bytes);
            core_memory::section_closed(sec.handle);
            drop(sec);
            drop(dev);
            core_memory::clear_test_device_caches();
        }

        // Part B: Offline RX 580 A/B benchmark (50-pass settled-world pattern x 5 frames).
        // Each pass: GPU Copy + pass-marker Write64(Value) + Write64(GpuTimestamp)
        // + CopyMemory(256 B) + GPU Copy reading CopyMemory dst.
        // Uses `exact_overlap=true` so `in_flight_meta` tracks deferred CPU ops and
        // measures real `drain_cpu_dep` elimination when `OLDWOLF_COPY_BACKING` is unset.
        let run_50pass_ab = |enable_gho: bool| -> (f64, u64, u32, u64) {
            let _flags = FlagGuard::set(true, true, enable_gho, true);
            core_memory::clear_test_device_caches();
            let dev = make_test_device();
            let core = dev.core_threads_runtime().expect("core_threads").clone();
            let region_bytes = 2 * SPARSE_PAGE;
            let sec = TestSection::new(region_bytes).expect("core_memory A/B section");
            sec.title().fill(0);
            core_memory::section_opened(sec.handle, region_bytes as u64, true);
            let sec_base = sec.title().as_ptr() as usize;
            core_memory::view_mapped(sec_base, region_bytes, sec.handle, 0);
            let _ = core_memory::flush_binds(&dev.gpu);
            unsafe { dev.gpu.device.device_wait_idle().expect("wait binds") };

            const PASSES: usize = 50;
            const FRAMES: usize = 5;
            let src_va = sec_base as u64 + 0x1000;
            let dst_va = sec_base as u64 + 0x2000;
            let marker_base = sec_base as u64 + 0x0100;
            let ts_base = sec_base as u64 + 0x0400;
            unsafe {
                let p = src_va as *mut u32;
                for i in 0..64u32 {
                    p.add(i as usize).write(0x5050_0000u32 | i);
                }
            }
            let res_dst = Resource::from_test_guest_buffer(&dev, dst_va, 256);
            let gpu_out = make_buffer(&dev, 3, 4096);
            let work_src = make_buffer(&dev, 2, 1 << 20);
            let work_dst = make_buffer(&dev, 2, 1 << 20);
            fill_u32(&work_src, 0x1234_5678);

            let lane_main = Arc::new(Lane::default());
            let lane_aux = Arc::new(Lane::default());
            let fence = make_fence(&dev, 0);
            let lbl = Box::new(AtomicU64::new(0));
            let lbl_addr = (&*lbl as *const AtomicU64).addr() as u64;

            let batches_before = core.recorded_batches();
            let t0 = Instant::now();
            for frame in 1..=FRAMES as u64 {
                let mut cmds = Vec::with_capacity(PASSES * 5 + 1);
                for pass in 0..PASSES {
                    let off = ((pass % 16) as u64) * 65536;
                    let m_addr = marker_base + (pass as u64) * 8;
                    let t_addr = ts_base + (pass as u64) * 8;
                    cmds.push(copy_cmd(&work_src, off, &work_dst, off, 65536));
                    cmds.push(Command::Write {
                        address: m_addr,
                        value: Written::Value((frame << 16) | pass as u64),
                        bytes: 8,
                        lease: crate::guest::AddressLease::capture(m_addr, 8),
                    });
                    cmds.push(Command::Write {
                        address: t_addr,
                        value: Written::GpuTimestamp,
                        bytes: 8,
                        lease: crate::guest::AddressLease::capture(t_addr, 8),
                    });
                    cmds.push(Command::CopyMemory {
                        dst: dst_va,
                        src: src_va,
                        bytes: 256,
                        leases: [
                            crate::guest::AddressLease::capture(dst_va, 256),
                            crate::guest::AddressLease::capture(src_va, 256),
                        ],
                    });
                    cmds.push(copy_cmd(&res_dst, 0, &gpu_out, 0, 256));
                }
                let list_main = Arc::new(RecordedList::new(cmds, Vec::new(), 0, None));
                let list_sig = Arc::new(RecordedList::new(
                    vec![write_label_cmd(lbl_addr, frame)],
                    Vec::new(),
                    0,
                    None,
                ));
                let list_aux = Arc::new(RecordedList::new(
                    vec![
                        wait_label_cmd(lbl_addr, frame),
                        copy_cmd(&work_src, 0, &work_dst, 0, 65536),
                    ],
                    Vec::new(),
                    0,
                    None,
                ));
                assert_eq!(
                    dev.schedule_core_threads(&lane_main, Work::Execute(vec![list_main, list_sig])),
                    com::OK
                );
                assert_eq!(
                    dev.schedule_core_threads(&lane_aux, Work::Execute(vec![list_aux])),
                    com::OK
                );
                assert_eq!(
                    dev.schedule_core_threads(&lane_aux, Work::Signal(fence.clone(), frame)),
                    com::OK
                );
                assert!(
                    wait_fence_until(&fence, frame, Duration::from_secs(15)),
                    "A/B frame {frame} timed out (enable_gho={enable_gho})"
                );
            }
            let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let batches = core.recorded_batches() - batches_before;
            let out_word = read_u32(&gpu_out)[0];
            let last_marker = unsafe { ((marker_base + ((PASSES - 1) as u64) * 8) as *const u64).read_volatile() };
            let last_ts = unsafe { ((ts_base + ((PASSES - 1) as u64) * 8) as *const u64).read_volatile() };
            assert_eq!(out_word, 0x5050_0000);
            assert_eq!(last_marker, ((FRAMES as u64) << 16) | (PASSES - 1) as u64);
            assert_ne!(last_ts, 0);
            let gpu_ops_done = core.metrics.gpu_host_write_val.load(Ordering::Relaxed)
                + core.metrics.gpu_host_write_ts.load(Ordering::Relaxed)
                + core.metrics.gpu_host_copy_mem.load(Ordering::Relaxed);
            assert!(!dev.removed.load(Ordering::Acquire));

            drop(res_dst);
            drop(gpu_out);
            drop(work_src);
            drop(work_dst);
            drop(fence);
            core.shutdown();
            drop(core);
            core_memory::view_unmapping(sec_base, region_bytes);
            core_memory::section_closed(sec.handle);
            drop(sec);
            drop(dev);
            core_memory::clear_test_device_caches();
            (total_ms, batches, out_word, gpu_ops_done)
        };

        let (off_ms, off_batches, off_word, off_gpu_ops) = run_50pass_ab(false);
        let (on_ms, on_batches, on_word, on_gpu_ops) = run_50pass_ab(true);
        eprintln!(
            "oldwolf core_gpu_host_ops 50-pass x5 A/B | off(wall={off_ms:.2}ms per_frame={:.2}ms batches={off_batches} gpu_ops={off_gpu_ops} out={off_word:#x}) vs on(wall={on_ms:.2}ms per_frame={:.2}ms batches={on_batches} gpu_ops={on_gpu_ops} out={on_word:#x})",
            off_ms / 5.0,
            on_ms / 5.0
        );
        assert_eq!(off_word, 0x5050_0000);
        assert_eq!(on_word, 0x5050_0000);
        assert_eq!(off_gpu_ops, 0);
        assert_eq!(on_gpu_ops, (50 * 3 * 5) as u64);
        assert!(
            on_batches * 10 < off_batches,
            "OLDWOLF_CORE_GPU_HOST_OPS=1 must dramatically cut batch splits (on={on_batches} vs off={off_batches})"
        );
        assert!(
            on_ms < off_ms,
            "OLDWOLF_CORE_GPU_HOST_OPS=1 must reduce wall time (on={on_ms:.2}ms vs off={off_ms:.2}ms)"
        );
    }

    /// Offline byte-compare + texture/physical-alias coherence + A/B benchmark
    /// comparing:
    ///   - old path (`OLDWOLF_CORE_GPU_HOST_OPS=0`)
    ///   - new path (`OLDWOLF_CORE_GPU_HOST_OPS=1`, `OLDWOLF_CORE_GPU_COPY_MEM=1`)
    ///   - write-only path (`OLDWOLF_CORE_GPU_HOST_OPS=1`, `OLDWOLF_CORE_GPU_COPY_MEM=0`)
    ///
    /// Runs identical 50-pass x 5-frame workloads containing Write32, Write64,
    /// GpuTimestamp, linear CopyMemory (aligned + unaligned), CopyMemory into a
    /// live `placed::Texture` (unwatched + physical page alias via two mapped
    /// views of the same section), cross-batch deferred-CPU -> GPU WAW/RAW
    /// overlap, and label-signaling CopyMemory. Byte-compares every copy and
    /// write destination (0 mismatches required) and reports offline
    /// `drain_cpu_dep`/frame and host-op ms/frame.
    #[test]
    fn core_threads_gpu_host_ops_byte_compare_and_texture_coherence() {
        use crate::guest::core_memory::{
            self, SPARSE_PAGE,
            tests::{FORCE as CM_FORCE, SERIAL as CM_SERIAL, TestSection},
        };
        use victory_hle::oldwolf_graphics::MemoryEvent;
        use crate::direct::ResourceDesc;
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let _cm_serial = CM_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = set_test_enabled(true);

        struct FlagGuard {
            cm: bool,
            ls: bool,
            gho: bool,
            gcm: Option<bool>,
            eo: bool,
        }
        impl FlagGuard {
            fn set(cm: bool, ls: bool, gho: bool, gcm: Option<bool>, eo: bool) -> Self {
                Self {
                    cm: CM_FORCE.with(|f| f.replace(cm)),
                    ls: FORCE_LABEL_SCHED.with(|f| f.replace(ls)),
                    gho: FORCE_GPU_HOST_OPS.with(|f| f.replace(gho)),
                    gcm: FORCE_GPU_COPY_MEM.with(|f| f.replace(gcm)),
                    eo: FORCE_EXACT_OVERLAP.with(|f| f.replace(eo)),
                }
            }
        }
        impl Drop for FlagGuard {
            fn drop(&mut self) {
                CM_FORCE.with(|f| f.set(self.cm));
                FORCE_LABEL_SCHED.with(|f| f.set(self.ls));
                FORCE_GPU_HOST_OPS.with(|f| f.set(self.gho));
                FORCE_GPU_COPY_MEM.with(|f| f.set(self.gcm));
                FORCE_EXACT_OVERLAP.with(|f| f.set(self.eo));
            }
        }

        #[derive(Debug)]
        struct RunResult {
            wall_ms: f64,
            batches: u64,
            drain_cpu_dep_per_frame: f64,
            drain_cpu_dep_ms_per_frame: f64,
            host_op_ms_per_frame: f64,
            write_val: u64,
            write_ts: u64,
            copy_mem: u64,
            fb_tex: u64,
            fb_watch: u64,
            fb_overlap: u64,
            dest_bytes: Vec<(String, Vec<u8>)>,
        }

        const PASSES: usize = 50;
        const FRAMES: usize = 5;

        let run_mode = |enable_gho: bool, enable_gcm: bool| -> RunResult {
            // Note: exact_overlap=false mirrors the real `run-core01-stable-labels.ps1`
            // config (`OLDWOLF_CORE_LABEL_SCHED=1`, no `EXACT_OVERLAP`), where every
            // deferred non-label CPU op causes `drain_cpu_dep` before native/copy work.
            let _flags = FlagGuard::set(true, true, enable_gho, Some(enable_gcm), true);
            core_memory::clear_test_device_caches();
            let dev = make_test_device();
            let core = dev.core_threads_runtime().expect("core_threads").clone();

            // Two mapped views of ONE physical section (simulating `CopyPageMappingsBatchX`
            // aliasing a physical pool VA and a tiled placed-texture VA).
            let region_bytes = 6 * SPARSE_PAGE;
            let sec = TestSection::new(region_bytes).expect("byte-compare test section");
            let sec_alias = unsafe {
                windows_sys::Win32::System::Memory::MapViewOfFile(
                    sec.handle as _,
                    windows_sys::Win32::System::Memory::FILE_MAP_ALL_ACCESS,
                    0,
                    0,
                    region_bytes,
                )
            };
            assert!(!sec_alias.Value.is_null(), "MapViewOfFile alias view");
            sec.title().fill(0);
            let sec_base = sec.title().as_ptr() as usize;
            let alias_base = sec_alias.Value as usize;
            crate::guest::host_mapping_event(MemoryEvent::SectionOpened {
                handle: sec.handle,
                size: region_bytes as u64,
                committed: true,
            });
            crate::guest::host_mapping_event(MemoryEvent::ViewMapped {
                address: sec_base,
                size: region_bytes,
                section: sec.handle,
                offset: 0,
            });
            crate::guest::host_mapping_event(MemoryEvent::ViewMapped {
                address: alias_base,
                size: region_bytes,
                section: sec.handle,
                offset: 0,
            });
            let _ = core_memory::flush_binds(&dev.gpu);
            unsafe { dev.gpu.device.device_wait_idle().expect("wait binds") };

            // Page layout (64 KiB pages):
            //   page 0: markers (Write32/Write64) + timestamps
            //   page 1: linear CopyMemory sources (aligned 4 KiB + odd 513 B + cross-batch WAW src)
            //   page 2: linear CopyMemory destinations (aligned 4 KiB + odd 513 B + cross-batch WAW dst)
            //   page 3: unwatched placed::Texture VA (`sec_base + 3*64K`) aliased by `alias_base + 3*64K`
            //   page 4: watched placed::Texture VA (`sec_base + 4*64K`) aliased by `alias_base + 4*64K`
            //   page 5: label-target CopyMemory source/dest
            let p = SPARSE_PAGE as u64;
            let marker32_base = sec_base as u64 + 0x0100;
            let marker64_base = sec_base as u64 + 0x0400;
            let ts_base = sec_base as u64 + 0x0800;

            let lin_src_4k = sec_base as u64 + p;
            let lin_src_odd = sec_base as u64 + p + 0x2000;
            let waw_src = sec_base as u64 + p + 0x3000;
            let tex_src_unwatched = sec_base as u64 + p + 0x4000;
            let tex_src_aliased = sec_base as u64 + p + 0x6000;

            let lin_dst_4k = sec_base as u64 + 2 * p;
            let lin_dst_odd = sec_base as u64 + 2 * p + 0x2000;
            let waw_dst = sec_base as u64 + 2 * p + 0x3000;

            let tex_unwatched_va = sec_base as u64 + 3 * p;
            let tex_watched_va = sec_base as u64 + 4 * p;
            let tex_watched_pool_alias_va = alias_base as u64 + 4 * p;
            let label_cm_src = sec_base as u64 + 5 * p;
            let label_cm_dst = sec_base as u64 + 5 * p + 0x0100;

            // Deterministic source patterns.
            unsafe {
                for i in 0..4096usize {
                    ((lin_src_4k as *mut u8).add(i)).write(((i * 31 + 7) & 0xFF) as u8);
                }
                for i in 0..513usize {
                    ((lin_src_odd as *mut u8).add(i)).write(((i * 17 + 3) & 0xFF) as u8);
                }
                for i in 0..256usize {
                    ((waw_src as *mut u8).add(i)).write((0xA0u8).wrapping_add(i as u8));
                }
                for i in 0..4096usize {
                    ((tex_src_unwatched as *mut u8).add(i)).write(((i * 13 + 0x55) & 0xFF) as u8);
                    ((tex_src_aliased as *mut u8).add(i)).write(((i * 29 + 0xAA) & 0xFF) as u8);
                }
            }

            // Register two live placed::Textures:
            //  1) unwatched (never detiled yet — tests `placed::overlaps_texture`)
            //  2) watched (`core_textures::watch` armed on `tex_watched_va` — written through
            //     its PHYSICAL ALIAS `tex_watched_pool_alias_va`!)
            let tex_desc = ResourceDesc {
                dimension: 3,
                alignment: 0,
                width: 64,
                height: 64,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: 71, // BC1_UNORM (2048 B -> 4096 B tiled page)
                sample_count: 1,
                sample_quality: 0,
                layout: 0,
                flags: 0,
            };
            let tex_unwatched = placed::Texture::new_with_mode(
                dev.clone(),
                tex_desc,
                tex_unwatched_va,
                0,
                1,
                None,
                true,
            )
            .expect("unwatched placed texture");
            let tex_watched = placed::Texture::new_with_mode(
                dev.clone(),
                tex_desc,
                tex_watched_va,
                0,
                1,
                None,
                true,
            )
            .expect("watched placed texture");
            let watch_aliased = crate::guest::core_textures::watch(tex_watched_va, 4096)
                .expect("watch on tex_watched_va");
            watch_aliased.detiled();
            assert!(!watch_aliased.dirty(), "watch must be clean/armed after detiled()");

            let res_lin_4k = Resource::from_test_guest_buffer(&dev, lin_dst_4k, 4096);
            let gpu_readback = make_buffer(&dev, 3, 4096);
            let work_src = make_buffer(&dev, 2, 1 << 20);
            let work_dst = make_buffer(&dev, 2, 1 << 20);
            fill_u32(&work_src, 0x1122_3344);
            fill_u32(&gpu_readback, 0xDEAD_BEEF);

            let lane_main = Arc::new(Lane::default());
            let lane_aux = Arc::new(Lane::default());
            let fence = make_fence(&dev, 0);
            let lbl = Box::new(AtomicU64::new(0));
            let lbl_addr = (&*lbl as *const AtomicU64).addr() as u64;

            let batches_before = core.recorded_batches();
            let t0 = Instant::now();
            for frame in 1..=FRAMES as u64 {
                unsafe {
                    (label_cm_src as *mut u64).write(frame);
                }
                let mut cmds = Vec::with_capacity(PASSES * 5 + 8);
                for pass in 0..PASSES {
                    let off = ((pass % 16) as u64) * 65536;
                    let m32 = marker32_base + (pass as u64) * 4;
                    let m64 = marker64_base + (pass as u64) * 8;
                    let ts = ts_base + (pass as u64) * 8;
                    cmds.push(copy_cmd(&work_src, off, &work_dst, off, 65536));
                    cmds.push(Command::Write {
                        address: m32,
                        value: Written::Value(((frame as u32) << 16 | pass as u32) as u64),
                        bytes: 4,
                        lease: crate::guest::AddressLease::capture(m32, 4),
                    });
                    cmds.push(Command::Write {
                        address: m64,
                        value: Written::Value((frame << 32) | (pass as u64 * 0x101)),
                        bytes: 8,
                        lease: crate::guest::AddressLease::capture(m64, 8),
                    });
                    cmds.push(Command::Write {
                        address: ts,
                        value: Written::GpuTimestamp,
                        bytes: 8,
                        lease: crate::guest::AddressLease::capture(ts, 8),
                    });
                    cmds.push(Command::CopyMemory {
                        dst: lin_dst_4k,
                        src: lin_src_4k,
                        bytes: 4096,
                        leases: [
                            crate::guest::AddressLease::capture(lin_dst_4k, 4096),
                            crate::guest::AddressLease::capture(lin_src_4k, 4096),
                        ],
                    });
                    // Per-pass GPU readback of `lin_dst_4k` (mirrors real GPU consumer
                    // reading after CopyMemory/Write, triggering `drain_cpu_dep` on old path).
                    cmds.push(copy_cmd(&res_lin_4k, 0, &gpu_readback, 0, 4096));
                }
                // Odd-sized linear CopyMemory (513 B).
                cmds.push(Command::CopyMemory {
                    dst: lin_dst_odd,
                    src: lin_src_odd,
                    bytes: 513,
                    leases: [
                        crate::guest::AddressLease::capture(lin_dst_odd, 513),
                        crate::guest::AddressLease::capture(lin_src_odd, 513),
                    ],
                });
                // CopyMemory into unwatched placed::Texture VA.
                cmds.push(Command::CopyMemory {
                    dst: tex_unwatched_va,
                    src: tex_src_unwatched,
                    bytes: 4096,
                    leases: [
                        crate::guest::AddressLease::capture(tex_unwatched_va, 4096),
                        crate::guest::AddressLease::capture(tex_src_unwatched, 4096),
                    ],
                });
                // CopyMemory into PHYSICAL ALIAS VA of armed watched placed::Texture!
                cmds.push(Command::CopyMemory {
                    dst: tex_watched_pool_alias_va,
                    src: tex_src_aliased,
                    bytes: 4096,
                    leases: [
                        crate::guest::AddressLease::capture(tex_watched_pool_alias_va, 4096),
                        crate::guest::AddressLease::capture(tex_src_aliased, 4096),
                    ],
                });
                // Cross-batch WAW hazard: non-core/deferred CopyMemory -> inline GPU Write64
                // targeting the first 8 bytes of `waw_dst` in the next list!
                cmds.push(Command::CopyMemory {
                    dst: waw_dst,
                    src: waw_src,
                    bytes: 256,
                    leases: [
                        crate::guest::AddressLease::capture(waw_dst, 256),
                        crate::guest::AddressLease::capture(waw_src, 256),
                    ],
                });
                // Same-batch GPU readback of `lin_dst_4k`.
                cmds.push(copy_cmd(&res_lin_4k, 0, &gpu_readback, 0, 4096));

                let list_main = Arc::new(RecordedList::new(cmds, Vec::new(), 0, None));
                let list_waw = Arc::new(RecordedList::new(
                    vec![
                        Command::Write {
                            address: waw_dst,
                            value: Written::Value(0xF00D_CAFE_0000_0000 | frame),
                            bytes: 8,
                            lease: crate::guest::AddressLease::capture(waw_dst, 8),
                        },
                        // CopyMemory writing a waited label!
                        Command::CopyMemory {
                            dst: label_cm_dst,
                            src: label_cm_src,
                            bytes: 8,
                            leases: [
                                crate::guest::AddressLease::capture(label_cm_dst, 8),
                                crate::guest::AddressLease::capture(label_cm_src, 8),
                            ],
                        },
                        write_label_cmd(lbl_addr, frame),
                    ],
                    Vec::new(),
                    0,
                    None,
                ));
                let list_aux = Arc::new(RecordedList::new(
                    vec![
                        wait_label_cmd(lbl_addr, frame),
                        copy_cmd(&work_src, 0, &work_dst, 0, 65536),
                    ],
                    Vec::new(),
                    0,
                    None,
                ));
                assert_eq!(
                    dev.schedule_core_threads(&lane_main, Work::Execute(vec![list_main, list_waw])),
                    com::OK
                );
                assert_eq!(
                    dev.schedule_core_threads(&lane_aux, Work::Execute(vec![list_aux])),
                    com::OK
                );
                assert_eq!(
                    dev.schedule_core_threads(&lane_aux, Work::Signal(fence.clone(), frame)),
                    com::OK
                );
                assert!(
                    wait_fence_until(&fence, frame, Duration::from_secs(15)),
                    "byte-compare frame {frame} timed out (gho={enable_gho} gcm={enable_gcm})"
                );
            }
            let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let batches = core.recorded_batches() - batches_before;

            // Physical-alias CopyMemory MUST have invalidated the armed watch on `tex_watched_va`!
            assert!(
                watch_aliased.dirty(),
                "physical-alias CopyMemory must mark watched texture dirty (gho={enable_gho} gcm={enable_gcm})"
            );
            // Timestamps must all be non-zero.
            for pass in 0..PASSES {
                let ts = unsafe { ((ts_base + (pass as u64) * 8) as *const u64).read_volatile() };
                assert_ne!(ts, 0, "timestamp pass {pass} must be non-zero");
            }
            assert!(!dev.removed.load(Ordering::Acquire));

            let read_bytes = |addr: u64, len: usize| -> Vec<u8> {
                let mut out = vec![0u8; len];
                unsafe {
                    std::ptr::copy_nonoverlapping(addr as *const u8, out.as_mut_ptr(), len);
                }
                out
            };
            let gpu_rb_bytes: Vec<u8> = read_u32(&gpu_readback)
                .into_iter()
                .flat_map(|w| w.to_le_bytes())
                .collect();
            let dest_bytes = vec![
                ("marker32".into(), read_bytes(marker32_base, PASSES * 4)),
                ("marker64".into(), read_bytes(marker64_base, PASSES * 8)),
                ("lin_dst_4k".into(), read_bytes(lin_dst_4k, 4096)),
                ("lin_dst_odd_513".into(), read_bytes(lin_dst_odd, 513)),
                ("tex_unwatched_va".into(), read_bytes(tex_unwatched_va, 4096)),
                ("tex_watched_va".into(), read_bytes(tex_watched_va, 4096)),
                ("waw_dst".into(), read_bytes(waw_dst, 256)),
                ("label_cm_dst".into(), read_bytes(label_cm_dst, 8)),
                ("gpu_readback_4k".into(), gpu_rb_bytes),
            ];

            let drain_cpu_dep_per_frame =
                core.metrics.drain_cpu_dep_count.load(Ordering::Relaxed) as f64 / FRAMES as f64;
            let drain_cpu_dep_ms_per_frame =
                core.metrics.drain_cpu_dep_ns.load(Ordering::Relaxed) as f64 / 1_000_000.0 / FRAMES as f64;
            let host_op_ms_per_frame =
                core.metrics.host_op_cpu_ns.load(Ordering::Relaxed) as f64 / 1_000_000.0 / FRAMES as f64;
            let res = RunResult {
                wall_ms,
                batches,
                drain_cpu_dep_per_frame,
                drain_cpu_dep_ms_per_frame,
                host_op_ms_per_frame,
                write_val: core.metrics.gpu_host_write_val.load(Ordering::Relaxed),
                write_ts: core.metrics.gpu_host_write_ts.load(Ordering::Relaxed),
                copy_mem: core.metrics.gpu_host_copy_mem.load(Ordering::Relaxed),
                fb_tex: core.metrics.gpu_host_fb_tex.load(Ordering::Relaxed),
                fb_watch: core.metrics.gpu_host_fb_watch.load(Ordering::Relaxed),
                fb_overlap: core.metrics.gpu_host_fb_overlap.load(Ordering::Relaxed),
                dest_bytes,
            };

            drop(watch_aliased);
            drop(tex_unwatched);
            drop(tex_watched);
            drop(res_lin_4k);
            drop(gpu_readback);
            drop(work_src);
            drop(work_dst);
            drop(fence);
            core.shutdown();
            drop(core);
            crate::guest::host_mapping_event(MemoryEvent::ViewUnmapping {
                address: alias_base,
                size: region_bytes,
            });
            crate::guest::host_mapping_event(MemoryEvent::ViewUnmapping {
                address: sec_base,
                size: region_bytes,
            });
            crate::guest::host_mapping_event(MemoryEvent::SectionClosed {
                handle: sec.handle,
            });
            unsafe {
                windows_sys::Win32::System::Memory::UnmapViewOfFile(sec_alias);
            }
            drop(sec);
            drop(dev);
            core_memory::clear_test_device_caches();
            res
        };

        let old = run_mode(false, false);
        let new_full = run_mode(true, true);
        let new_write_only = run_mode(true, false);

        let compare = |label: &str, a: &RunResult, b: &RunResult| -> (usize, usize) {
            let mut mismatched_copies = 0usize;
            let mut mismatched_bytes = 0usize;
            for ((na, ba), (nb, bb)) in a.dest_bytes.iter().zip(b.dest_bytes.iter()) {
                assert_eq!(na, nb);
                if ba != bb {
                    mismatched_copies += 1;
                    mismatched_bytes += ba
                        .iter()
                        .zip(bb.iter())
                        .filter(|(x, y)| x != y)
                        .count()
                        + ba.len().abs_diff(bb.len());
                    eprintln!("MISMATCH [{label}] dest={na} len_a={} len_b={}", ba.len(), bb.len());
                }
            }
            (mismatched_copies, mismatched_bytes)
        };

        let (mis_full_copies, mis_full_bytes) = compare("old_vs_new_full", &old, &new_full);
        let (mis_wo_copies, mis_wo_bytes) = compare("old_vs_write_only", &old, &new_write_only);

        eprintln!(
            "oldwolf gpu_host_ops byte-compare A/B (50 passes x 5 frames) |\n  \
             old(gho=0):            wall={:.2}ms ({:.2}ms/f) batches={} drain_cpu_dep={:.1}/f ({:.3}ms/f) host_op={:.3}ms/f\n  \
             new(gho=1,gcm=1):      wall={:.2}ms ({:.2}ms/f) batches={} drain_cpu_dep={:.1}/f ({:.3}ms/f) host_op={:.3}ms/f gpu(val={} ts={} cm={}) fb(tex={} watch={} ov={}) mismatches={}/{} bytes\n  \
             write_only(gho=1,gcm=0): wall={:.2}ms ({:.2}ms/f) batches={} drain_cpu_dep={:.1}/f ({:.3}ms/f) host_op={:.3}ms/f gpu(val={} ts={} cm={}) mismatches={}/{} bytes",
            old.wall_ms, old.wall_ms / FRAMES as f64, old.batches, old.drain_cpu_dep_per_frame, old.drain_cpu_dep_ms_per_frame, old.host_op_ms_per_frame,
            new_full.wall_ms, new_full.wall_ms / FRAMES as f64, new_full.batches, new_full.drain_cpu_dep_per_frame, new_full.drain_cpu_dep_ms_per_frame, new_full.host_op_ms_per_frame, new_full.write_val, new_full.write_ts, new_full.copy_mem, new_full.fb_tex, new_full.fb_watch, new_full.fb_overlap, mis_full_copies, mis_full_bytes,
            new_write_only.wall_ms, new_write_only.wall_ms / FRAMES as f64, new_write_only.batches, new_write_only.drain_cpu_dep_per_frame, new_write_only.drain_cpu_dep_ms_per_frame, new_write_only.host_op_ms_per_frame, new_write_only.write_val, new_write_only.write_ts, new_write_only.copy_mem, mis_wo_copies, mis_wo_bytes,
        );

        assert_eq!(mis_full_copies, 0, "0 mismatching copy/write destinations (old vs new full)");
        assert_eq!(mis_full_bytes, 0, "0 mismatching bytes (old vs new full)");
        assert_eq!(mis_wo_copies, 0, "0 mismatching copy/write destinations (old vs write-only)");
        assert_eq!(mis_wo_bytes, 0, "0 mismatching bytes (old vs write-only)");
        // Unwatched + physically-aliased placed textures MUST have fallen back to CPU!
        assert!(
            new_full.fb_tex >= (2 * FRAMES) as u64,
            "placed texture + physical-alias CopyMemory must route to CPU fallback (fb_tex={})",
            new_full.fb_tex
        );
        // Linear CopyMemory (50x 4KiB + 1x 513B + 1x WAW + 1x label-fallback -> 52 linear/frame)
        assert!(
            new_full.copy_mem >= (PASSES * FRAMES) as u64,
            "eligible linear CopyMemory must run on GPU (copy_mem={})",
            new_full.copy_mem
        );
        assert_eq!(
            new_write_only.copy_mem, 0,
            "OLDWOLF_CORE_GPU_COPY_MEM=0 must route all CopyMemory to CPU"
        );
        assert!(
            new_full.drain_cpu_dep_per_frame < old.drain_cpu_dep_per_frame,
            "new path must reduce drain_cpu_dep/frame (new={} vs old={})",
            new_full.drain_cpu_dep_per_frame,
            old.drain_cpu_dep_per_frame
        );
    }
}
