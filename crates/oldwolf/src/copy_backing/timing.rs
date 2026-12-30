//! CPU accounting for the copy path, separate from queue and fence waits.
use std::{
    cell::Cell,
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
    time::{Duration, Instant},
};

#[derive(Clone, Copy)]
pub(crate) enum Phase {
    Discovery,
    Resolve,
    Aliases,
    Uploads,
    Readbacks,
    Completion,
    Residency,
    Legacy,
    Textures,
    DescriptorWait,
    Root,
    // Graphics pass recording on the submit thread; not copy work, so these
    // stay out of the cpu_copy total.
    RecordPass,
    RecordImages,
    RecordMesh,
    // VirtualQuery inside write-watch arming (sync upload arm and the copy
    // watch worker). Nested in upload on the sync path; not summed.
    ArmQuery,
    // Granular per-frame CPU recording breakdown (not copy work; out of cpu_copy total).
    RecordDispatch,
    RecordDispatchImages,
    RecordDrawEmit,
    RecordMarkers,
    RecordIndirect,
}

/// Phases summed into cpu_copy.
const COPY_COUNT: usize = 11;
const COUNT: usize = 20;
const NAMES: [&str; COUNT] = [
    "discovery",
    "resolve",
    "aliases",
    "upload",
    "readback",
    "publish",
    "residency",
    "legacy",
    "texture_dirty",
    "descriptor_wait",
    "root_resolution",
    "rec_pass",
    "rec_images",
    "rec_mesh",
    "arm_vq",
    "rec_dispatch",
    "rec_disp_images",
    "rec_draw_emit",
    "rec_markers",
    "rec_indirect",
];
static ARM_QUERIES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn note_arm_query() {
    if enabled() {
        ARM_QUERIES.fetch_add(1, Relaxed);
    }
}
/// Why a root push word took the slow path (`root_split`), and VirtualQuery
/// calls made by the root protection index (`root_vq`).
#[derive(Clone, Copy)]
pub(crate) enum RootNote {
    Admit,
    MissUav,
    MissChecked,
    MissOff,
    MissEpoch,
    MissSlot,
    MissDead,
}
const ROOT_NOTES: [&str; 7] = ["admit", "uav", "checked", "off", "epoch", "slot", "dead"];
static ROOT_SPLIT: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
static ROOT_VQ: AtomicU64 = AtomicU64::new(0);
static ROOT_VQ_NS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn note_root(note: RootNote) {
    if enabled() {
        ROOT_SPLIT[note as usize].fetch_add(1, Relaxed);
    }
}

/// Start a VirtualQuery timing for the root index; `None` when timing is off.
pub(crate) fn root_vq_start() -> Option<Instant> {
    enabled().then(Instant::now)
}

pub(crate) fn root_vq_end(start: Option<Instant>) {
    if let Some(start) = start {
        ROOT_VQ.fetch_add(1, Relaxed);
        ROOT_VQ_NS.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
    }
}

fn root_split_text() -> String {
    let parts: Vec<String> = ROOT_NOTES.iter().zip(ROOT_SPLIT.iter())
        .map(|(name, count)| format!("{name}={}", count.swap(0, Relaxed)))
        .collect();
    let vq = ROOT_VQ.swap(0, Relaxed);
    let vq_ms = ROOT_VQ_NS.swap(0, Relaxed) as f64 / 1_000_000.0;
    format!("root_split=[{}] root_vq_calls={vq} root_vq_ms={vq_ms:.3}", parts.join(","))
}

static TOTALS: [AtomicU64; COUNT] = [const { AtomicU64::new(0) }; COUNT];
static ROOT_CALLS: AtomicU64 = AtomicU64::new(0);
static ROOT_NS: AtomicU64 = AtomicU64::new(0);
static ROOT_MAX_NS: AtomicU64 = AtomicU64::new(0);
static TEXTURE_JOBS: AtomicU64 = AtomicU64::new(0);
static TEXTURE_JOB_MAX_NS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn texture_worker(elapsed: Duration) {
    if enabled() {
        TEXTURE_JOBS.fetch_add(1, Relaxed);
        TEXTURE_JOB_MAX_NS.fetch_max(elapsed.as_nanos() as u64, Relaxed);
    }
}

/// Core memory one-time cost inside root resolution (snapshot rebuilds,
/// imports, first use of a region, placement): entry spikes, kept apart
/// from the per-frame cost. This frame's total, and one value per frame
/// alongside `FRAMES`.
static ROOT_COLD_NS: AtomicU64 = AtomicU64::new(0);
static ROOT_COLD_CALLS: AtomicU64 = AtomicU64::new(0);
static ROOT_COLD_FRAMES: Mutex<Vec<u64>> = Mutex::new(Vec::new());

static FRAMES: Mutex<Vec<[u64; COUNT]>> = Mutex::new(Vec::new());
static WORLD_FRAMES: Mutex<Vec<[u64; COUNT]>> = Mutex::new(Vec::new());

thread_local! {
    static RESOLVE_NS: Cell<u64> = const { Cell::new(0) };
    static IN_ROOT: Cell<bool> = const { Cell::new(false) };
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    super::enabled()
        && *ON.get_or_init(|| std::env::var_os("OLDWOLF_COPY_TIMING").is_none_or(|v| v != "0"))
}

fn detail_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    enabled()
        && *ON.get_or_init(|| std::env::var_os("OLDWOLF_COPY_TIMING_DETAIL").is_some_and(|v| v == "1"))
}

pub(crate) struct Measure(Phase, Option<Instant>, u64);

pub(crate) fn measure(phase: Phase) -> Measure {
    let on = match phase {
        Phase::RecordDispatch
        | Phase::RecordDispatchImages
        | Phase::RecordDrawEmit
        | Phase::RecordMarkers
        | Phase::RecordIndirect => detail_enabled(),
        _ => enabled(),
    };
    // Discovery includes descriptor resolution, which is separately timed.
    let nested = if matches!(phase, Phase::Discovery) {
        RESOLVE_NS.get()
    } else {
        0
    };
    let start = on.then(Instant::now);
    if start.is_some() && matches!(phase, Phase::Root) {
        IN_ROOT.set(true);
        crate::guest::core_memory::take_cold_ns();
    }
    Measure(phase, start, nested)
}

impl Drop for Measure {
    fn drop(&mut self) {
        if let Some(start) = self.1 {
            let elapsed = start.elapsed().as_nanos() as u64;
            let nested = match self.0 {
                Phase::Discovery => RESOLVE_NS.get().saturating_sub(self.2),
                Phase::Resolve => {
                    if IN_ROOT.get() {
                        return;
                    }
                    RESOLVE_NS.set(RESOLVE_NS.get().saturating_add(elapsed));
                    0
                }
                Phase::Root => {
                    let cold = crate::guest::core_memory::take_cold_ns().min(elapsed);
                    if cold > 0 {
                        ROOT_COLD_NS.fetch_add(cold, Relaxed);
                        ROOT_COLD_CALLS.fetch_add(1, Relaxed);
                    }
                    ROOT_CALLS.fetch_add(1, Relaxed);
                    ROOT_NS.fetch_add(elapsed, Relaxed);
                    ROOT_MAX_NS.fetch_max(elapsed, Relaxed);
                    IN_ROOT.set(false);
                    0
                }
                _ => 0,
            };
            TOTALS[self.0 as usize].fetch_add(elapsed.saturating_sub(nested), Relaxed);
        }
    }
}

pub(super) fn frame(world: bool) {
    if enabled() {
        let sample: [u64; COUNT] = std::array::from_fn(|i| TOTALS[i].swap(0, Relaxed));
        ROOT_COLD_FRAMES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(ROOT_COLD_NS.swap(0, Relaxed));
        FRAMES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(sample);
        if world && crate::metrics::world_frame_timing() {
            WORLD_FRAMES.lock().unwrap_or_else(|e| e.into_inner()).push(sample);
        }
    }
}

fn frame_percentiles(frames: &[[u64; COUNT]]) -> (String, String) {
    use crate::metrics::p50_p99_ms;
    let total = p50_p99_ms(frames.iter().map(|sample| sample[..COPY_COUNT].iter().sum()).collect());
    let phases = NAMES
        .iter()
        .enumerate()
        .map(|(i, name)| {
            format!("{name}={}", p50_p99_ms(frames.iter().map(|sample| sample[i]).collect()))
        })
        .collect::<Vec<_>>()
        .join(" ");
    (total, phases)
}

pub(super) fn report() -> String {
    if !enabled() {
        return String::new();
    }
    let frames = std::mem::take(&mut *FRAMES.lock().unwrap_or_else(|e| e.into_inner()));
    let colds = std::mem::take(&mut *ROOT_COLD_FRAMES.lock().unwrap_or_else(|e| e.into_inner()));
    let cold_calls = ROOT_COLD_CALLS.swap(0, Relaxed);
    // Per frame: root time spent on one-time core memory work, and the rest.
    let root_cold = if colds.len() == frames.len() && !frames.is_empty() {
        let warm: Vec<u64> = frames.iter().zip(&colds).map(|(f, &c)| f[Phase::Root as usize].saturating_sub(c)).collect();
        format!(
            "root_cold_calls={cold_calls} root_cold_frames={} root_cold_ms_p50/p99={} root_warm_ms_p50/p99={} root_warm_ms_frame_max={:.3}",
            colds.iter().filter(|&&c| c > 0).count(),
            crate::metrics::p50_p99_ms(colds.clone()),
            crate::metrics::p50_p99_ms(warm.clone()),
            warm.iter().max().copied().unwrap_or(0) as f64 / 1_000_000.0,
        )
    } else {
        format!("root_cold_calls={cold_calls}")
    };
    if crate::metrics::world_frame_timing() {
        let world = std::mem::take(&mut *WORLD_FRAMES.lock().unwrap_or_else(|e| e.into_inner()));
        if !world.is_empty() {
            let (total, phases) = frame_percentiles(&world);
            eprintln!("oldwolf world copy timing | samples={} cpu_copy_ms_p50/p99={total} cpu_phases_ms_p50/p99=[{phases}] arm_vq_calls_per_frame={:.1}",
                world.len(), ARM_QUERIES.load(Relaxed) as f64 / frames.len().max(1) as f64);
        }
    }
    let calls = ROOT_CALLS.swap(0, Relaxed);
    let root_ns = ROOT_NS.swap(0, Relaxed);
    let max_ns = ROOT_MAX_NS.swap(0, Relaxed);
    let average_us = root_ns as f64 / calls.max(1) as f64 / 1_000.0;
    let max_us = max_ns as f64 / 1_000.0;
    let jobs = TEXTURE_JOBS.swap(0, Relaxed);
    let job_max_ms = TEXTURE_JOB_MAX_NS.swap(0, Relaxed) as f64 / 1_000_000.0;
    let arm_queries = ARM_QUERIES.swap(0, Relaxed);
    let root = format!("root_resolution_calls={calls} root_resolution_us_avg/max={average_us:.3}/{max_us:.3} texture_worker_jobs={jobs} texture_worker_ms_max={job_max_ms:.3} arm_vq_calls={arm_queries} arm_vq_calls_per_frame={:.1} {} {root_cold}", arm_queries as f64 / frames.len().max(1) as f64, root_split_text());
    if frames.is_empty() {
        return format!("cpu_copy_samples=0 {root}");
    }
    let (total, phases) = frame_percentiles(&frames);
    format!(
        "cpu_copy_samples={} cpu_copy_ms_p50/p99={total} cpu_phases_ms_p50/p99=[{phases}] root_resolution_ms_frame_max={:.3} {root}",
        frames.len(),
        frames.iter().map(|frame| frame[Phase::Root as usize]).max().unwrap_or(0) as f64 / 1_000_000.0,
    )
}

#[cfg(test)]
pub(crate) fn reset_and_take_totals() -> [(&'static str, u64); COUNT] {
    std::array::from_fn(|i| (NAMES[i], TOTALS[i].swap(0, Relaxed)))
}
