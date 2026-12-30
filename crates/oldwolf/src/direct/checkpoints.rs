use std::{
    collections::{HashMap, HashSet},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use ash::vk;

use crate::{
    gpu::Gpu,
    image::Image,
    memory::{Buffer, Placement},
};

use super::Command;

const TIMING_QUERIES: u32 = 2;
const MAX_CHECKPOINTS: u32 = 4096;

fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("OLDWOLF_GPU_CHECKPOINTS").is_some_and(|v| v == "1"))
}

pub(super) fn world_profile_target_streak() -> Option<u8> {
    static TARGET: OnceLock<Option<u8>> = OnceLock::new();
    *TARGET.get_or_init(|| {
        let raw = std::env::var("OLDWOLF_WORLD_PROFILE").ok()?;
        let val = raw.trim().parse::<u8>().ok()?;
        if val == 0 {
            None
        } else if val == 1 {
            Some(4)
        } else {
            Some(val)
        }
    })
}

pub(crate) fn char_diag_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_CHAR_DIAG").is_some_and(|v| v != "0"))
}

pub(crate) fn wait_diag_enabled() -> bool {
    crate::live::on(crate::live::Id::WaitDiag)
}

#[derive(Default)]
pub(super) struct WaitDiag {
    causes: HashMap<&'static str, (u64, Duration)>,
    async_submits: u64,
    sync_submits: u64,
    inflight_samples: u64,
    inflight_sum: u64,
}

impl WaitDiag {
    pub(super) fn record(&mut self, cause: &'static str, elapsed: Duration) {
        let entry = self.causes.entry(cause).or_insert((0, Duration::ZERO));
        entry.0 += 1;
        entry.1 += elapsed;
    }

    pub(super) fn note_submit_start(&mut self, in_flight: usize) {
        self.inflight_samples += 1;
        self.inflight_sum += in_flight as u64;
    }

    pub(super) fn note_async_submit(&mut self) {
        self.async_submits += 1;
    }

    pub(super) fn note_sync_submit(&mut self) {
        self.sync_submits += 1;
    }

    pub(super) fn merge_from(
        &mut self,
        causes: &mut HashMap<&'static str, (u64, Duration)>,
        async_submits: u64,
        sync_submits: u64,
        inflight_samples: u64,
        inflight_sum: u64,
    ) {
        for (cause, (count, elapsed)) in causes.drain() {
            let entry = self.causes.entry(cause).or_insert((0, Duration::ZERO));
            entry.0 += count;
            entry.1 += elapsed;
        }
        self.async_submits += async_submits;
        self.sync_submits += sync_submits;
        self.inflight_samples += inflight_samples;
        self.inflight_sum += inflight_sum;
    }

    pub(super) fn format_and_reset(&mut self, frame: u64, wall: Duration, gpu: Duration) -> String {
        let mut causes: Vec<(&'static str, u64, Duration)> = self
            .causes
            .drain()
            .map(|(name, (count, elapsed))| (name, count, elapsed))
            .collect();
        causes.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(b.0)));
        // A dotted cause splits another one (label_wait.queued) and is not added again.
        let blocked: Duration = causes.iter().filter(|&&(name, _, _)| !name.contains('.')).map(|&(_, _, d)| d).sum();
        let cause_str: String = causes
            .iter()
            .map(|&(name, count, elapsed)| {
                format!("{name}={count}/{:.1}ms", elapsed.as_secs_f64() * 1000.0)
            })
            .collect::<Vec<_>>()
            .join(", ");
        let async_submits = std::mem::take(&mut self.async_submits);
        let sync_submits = std::mem::take(&mut self.sync_submits);
        let inflight_samples = std::mem::take(&mut self.inflight_samples);
        let inflight_sum = std::mem::take(&mut self.inflight_sum);
        let avg_inflight = if inflight_samples > 0 {
            inflight_sum as f64 / inflight_samples as f64
        } else {
            0.0
        };
        format!(
            "oldwolf wait diag | frame={frame} wall_ms={:.1} gpu_ms={:.1} blocked_ms={:.1} async={async_submits} sync={sync_submits} avg_inflight={avg_inflight:.2} causes=[{cause_str}]",
            wall.as_secs_f64() * 1000.0,
            gpu.as_secs_f64() * 1000.0,
            blocked.as_secs_f64() * 1000.0,
        )
    }

    pub(super) fn flush_and_print(&mut self, frame: u64, wall: Duration, gpu: Duration) {
        if !wait_diag_enabled() {
            return;
        }
        crate::hud::menu::note_causes(self.causes.iter().map(|(&name, &(count, elapsed))| (name, count, elapsed)));
        eprintln!("{}", self.format_and_reset(frame, wall, gpu));
    }
}

static CAPTURE_REQUESTED: AtomicBool = AtomicBool::new(false);

pub(crate) fn request_capture() {
    CAPTURE_REQUESTED.store(true, Ordering::Release);
}

pub(super) fn take_capture_request() -> bool {
    CAPTURE_REQUESTED.swap(false, Ordering::AcqRel)
}

pub(super) fn query_count() -> u32 {
    TIMING_QUERIES + if enabled() || world_profile_target_streak().is_some() { MAX_CHECKPOINTS } else { 0 }
}

#[derive(Default)]
struct LabelWaitAgg {
    count: u64,
    total_ms: f64,
    max_ms: f64,
    last_waiter: String,
    last_producer: String,
}

#[derive(Default)]
struct CharDiagState {
    frame_skips_cs: u64,
    frame_skips_gfx: u64,
    frame_misses_cs: u64,
    frame_misses_gfx: u64,
    frame_cuts: HashMap<&'static str, u64>,
    frame_ring: HashMap<&'static str, u64>,
    seen_details: HashSet<(String, String, String)>,
    label_waits: HashMap<u64, LabelWaitAgg>,
    last_label_dump: Option<Instant>,
}

fn char_diag() -> &'static Mutex<CharDiagState> {
    static STATE: OnceLock<Mutex<CharDiagState>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(CharDiagState::default()))
}

pub(super) fn note_skip_or_miss(kind: &str, shader: &str, reason: &str) {
    if !char_diag_enabled() {
        return;
    }
    let mut st = char_diag().lock().unwrap_or_else(|e| e.into_inner());
    match kind {
        "cs_skip" | "cs_stub" | "cs_pending" | "cs_quarantined" | "cs_missing_const" => {
            st.frame_skips_cs += 1;
        }
        "gfx_skip" | "gfx_pending" | "gfx_quarantined" => {
            st.frame_skips_gfx += 1;
        }
        "cs_miss" => st.frame_misses_cs += 1,
        "gfx_miss" => st.frame_misses_gfx += 1,
        _ => {}
    }
    let key = (kind.to_owned(), shader.to_owned(), reason.to_owned());
    if st.seen_details.len() < 4096 && st.seen_details.insert(key) {
        eprintln!("oldwolf char miss | kind={kind} shader={shader} reason={reason}");
    }
}

pub(super) fn note_submit_cut(cut: &'static str) {
    if !char_diag_enabled() {
        return;
    }
    let mut st = char_diag().lock().unwrap_or_else(|e| e.into_inner());
    *st.frame_cuts.entry(cut).or_insert(0) += 1;
}

pub(super) fn note_label_wait(address: u64, waited_ms: f64, waiter: String, producer: String) {
    if !char_diag_enabled() || waited_ms < 50.0 {
        return;
    }
    let mut st = char_diag().lock().unwrap_or_else(|e| e.into_inner());
    let entry = st.label_waits.entry(address).or_default();
    entry.count += 1;
    entry.total_ms += waited_ms;
    if waited_ms > entry.max_ms {
        entry.max_ms = waited_ms;
        entry.last_waiter = waiter.clone();
        entry.last_producer = producer.clone();
    } else if entry.last_waiter.is_empty() {
        entry.last_waiter = waiter;
        entry.last_producer = producer;
    }
    let due = st
        .last_label_dump
        .is_none_or(|t| t.elapsed() >= Duration::from_secs(15));
    if due {
        st.last_label_dump = Some(Instant::now());
        dump_label_waits_locked(&st, "periodic");
    }
}

pub(super) fn note_ring_event(reason: &'static str) {
    if !char_diag_enabled() {
        return;
    }
    let mut st = char_diag().lock().unwrap_or_else(|e| e.into_inner());
    *st.frame_ring.entry(reason).or_insert(0) += 1;
}

pub(super) fn dump_top_label_waits(tag: &str) {
    if !char_diag_enabled() {
        return;
    }
    let st = char_diag().lock().unwrap_or_else(|e| e.into_inner());
    dump_label_waits_locked(&st, tag);
}

fn dump_label_waits_locked(st: &CharDiagState, tag: &str) {
    if st.label_waits.is_empty() {
        return;
    }
    let mut ranked: Vec<(u64, &LabelWaitAgg)> =
        st.label_waits.iter().map(|(&a, v)| (a, v)).collect();
    ranked.sort_by(|a, b| b.1.total_ms.total_cmp(&a.1.total_ms));
    for (rank, (addr, agg)) in ranked.iter().take(10).enumerate() {
        eprintln!(
            "oldwolf label wait top | tag={tag} #{} addr={:#x} count={} total_ms={:.1} max_ms={:.1} avg_ms={:.1} waiter=[{}] producer=[{}]",
            rank + 1,
            addr,
            agg.count,
            agg.total_ms,
            agg.max_ms,
            agg.total_ms / agg.count.max(1) as f64,
            agg.last_waiter,
            agg.last_producer,
        );
    }
}

pub(super) fn flush_frame_diag(
    frame: u64,
    draws: u32,
    mesh_draws: u32,
    dispatches: u32,
    submits: u32,
) {
    if !char_diag_enabled() {
        return;
    }
    let mut st = char_diag().lock().unwrap_or_else(|e| e.into_inner());
    let cs_skips = st.frame_skips_cs;
    let gfx_skips = st.frame_skips_gfx;
    let cs_misses = st.frame_misses_cs;
    let gfx_misses = st.frame_misses_gfx;
    st.frame_skips_cs = 0;
    st.frame_skips_gfx = 0;
    st.frame_misses_cs = 0;
    st.frame_misses_gfx = 0;
    let mut cuts: Vec<(&'static str, u64)> = st.frame_cuts.drain().collect();
    cuts.sort_by(|a, b| b.1.cmp(&a.1));
    let cut_str: String = cuts
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(",");
    let mut ring: Vec<(&'static str, u64)> = st.frame_ring.drain().collect();
    ring.sort_by(|a, b| b.1.cmp(&a.1));
    let ring_str: String = ring
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(",");
    let (amb_res, amb_rad, amb_air) = super::ambient::hit_totals();
    eprintln!(
        "oldwolf char diag | frame={frame} draws={draws} mesh={mesh_draws} cs={dispatches} subs={submits} skip=(cs={cs_skips},gfx={gfx_skips}) new_miss=(cs={cs_misses},gfx={gfx_misses}) amb=({amb_res},{amb_rad},{amb_air}) cuts=[{cut_str}] ring=[{ring_str}]"
    );
}

pub(super) struct Trace {
    labels: Option<Vec<String>>,
    truncated: bool,
    root_dispatches: Vec<usize>,
    last_report: std::cell::RefCell<Vec<u8>>,
}

impl Trace {
    pub(super) fn new_for(profile_active: bool) -> Self {
        Self {
            labels: (enabled() || profile_active).then(Vec::new),
            truncated: false,
            root_dispatches: Vec::new(),
            last_report: Default::default(),
        }
    }

    pub(super) fn reset_count(&self, commands: usize) -> u32 {
        TIMING_QUERIES + if self.labels.is_some() {
            commands.saturating_add(1).min(MAX_CHECKPOINTS as usize) as u32
        } else {
            0
        }
    }

    pub(super) unsafe fn mark(
        &mut self,
        device: &ash::Device,
        command: vk::CommandBuffer,
        queries: vk::QueryPool,
        label: impl FnOnce() -> String,
    ) -> bool {
        let Some(labels) = &mut self.labels else { return false };
        if labels.len() == MAX_CHECKPOINTS as usize {
            self.truncated = true;
            return false;
        }
        let query = TIMING_QUERIES + labels.len() as u32;
        unsafe {
            device.cmd_write_timestamp2(command, vk::PipelineStageFlags2::ALL_COMMANDS, queries, query);
        }
        labels.push(label());
        true
    }

    fn timing_enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("OLDWOLF_TRACE_ROOT_GPU_TIMING").is_some_and(|v| v == "1"))
    }

    pub(super) fn note_root_dispatch(&mut self) {
        if Self::timing_enabled() && let Some(labels) = &self.labels
            && labels.len() > 1
        {
            self.root_dispatches.push(labels.len() - 1);
        }
    }

    pub(super) fn completed_timing(
        &self, gpu: &crate::gpu::Gpu, queries: vk::QueryPool, stamps: [u64; 2],
        prepare: std::time::Duration, submit: std::time::Duration, fence: std::time::Duration,
        publish: std::time::Duration,
    ) {
        if !Self::timing_enabled() {
            return;
        }
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        static ROOT_BATCHES: AtomicU64 = AtomicU64::new(0);
        static SLOW_BATCHES: AtomicU64 = AtomicU64::new(0);
        let slow = prepare + submit + fence + publish >= std::time::Duration::from_millis(30);
        let root_batch = !self.root_dispatches.is_empty();
        if !slow && !root_batch {
            return;
        }
        let sampled = |counter: &AtomicU64| {
            let n = counter.fetch_add(1, Relaxed) + 1;
            n <= 16 || n.is_power_of_two()
        };
        let slow_sample = slow && sampled(&SLOW_BATCHES);
        let root_sample = root_batch && sampled(&ROOT_BATCHES);
        if !slow_sample && !root_sample {
            return;
        }
        let mask = u64::MAX >> (64 - gpu.timestamp_bits);
        let elapsed_ms = |start: u64, end: u64| {
            (end.wrapping_sub(start) & mask) as f64 * f64::from(gpu.timestamp_period) * 1e-6
        };
        let mut root_ms = 0.0;
        let mut max: Option<(usize, f64)> = None;
        let labels = self.labels.as_deref().unwrap_or(&[]);
        if root_batch {
            let mut values = vec![0u64; labels.len()];
            let read = unsafe {
                gpu.device.get_query_pool_results(queries, TIMING_QUERIES, &mut values, vk::QueryResultFlags::TYPE_64)
            };
            if read.is_ok() {
                for &i in &self.root_dispatches {
                    let ms = elapsed_ms(values[i - 1], values[i]);
                    root_ms += ms;
                    if max.is_none_or(|(_, old)| ms > old) {
                        max = Some((i, ms));
                    }
                }
            }
        }
        let slow_root = max.map(|(i, ms)| (labels[i].as_str(), ms));
        eprintln!(
            "oldwolf queue timing | batch={} gpu_main_ms={:.3} prepare_ms={:.3} submit_and_fence_ms={:.3} vk_submit_ms={:.3} fence_ms={:.3} retire_ms={:.3} in_place_dispatches={} in_place_checkpoint_ms={:.3} max_in_place={slow_root:?}",
            crate::fault::submission_number(), elapsed_ms(stamps[0], stamps[1]),
            prepare.as_secs_f64() * 1000.0, (submit + fence).as_secs_f64() * 1000.0,
            submit.as_secs_f64() * 1000.0, fence.as_secs_f64() * 1000.0, publish.as_secs_f64() * 1000.0, self.root_dispatches.len(), root_ms,
        );
    }

    pub(super) unsafe fn report(
        &self,
        device: &ash::Device,
        queries: vk::QueryPool,
        previous_start: Option<u64>,
        frame: u64,
        commands: usize,
    ) {
        let mut last_report = self.last_report.borrow_mut();
        last_report.clear();
        unsafe { self.write_report_inner(&mut *last_report, device, queries, previous_start, frame, commands) };
        let _ = std::io::Write::write_all(&mut std::io::stderr().lock(), &last_report);
    }

    pub(super) fn last_report(&self) -> Vec<u8> {
        self.last_report.borrow().clone()
    }

    pub(super) unsafe fn write_report(
        &self, out: &mut dyn std::io::Write, device: &ash::Device, queries: vk::QueryPool,
        previous_start: Option<u64>, frame: u64, commands: usize,
    ) {
        let last_report = self.last_report.borrow();
        if !last_report.is_empty() {
            let _ = writeln!(out, "last pending fence checkpoint");
            let _ = out.write_all(&last_report);
        }
        unsafe { self.write_report_inner(out, device, queries, previous_start, frame, commands) };
    }

    unsafe fn write_report_inner(
        &self, out: &mut dyn std::io::Write, device: &ash::Device, queries: vk::QueryPool,
        previous_start: Option<u64>, frame: u64, commands: usize,
    ) {
        let Some(labels) = &self.labels else { return };
        let mut rows = vec![[0u64; 2]; TIMING_QUERIES as usize + labels.len()];
        let result = unsafe {
            device.get_query_pool_results(
                queries, 0, &mut rows,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
            )
        };
        if !matches!(result, Ok(()) | Err(vk::Result::NOT_READY)) {
            let _ = writeln!(out, "oldwolf GPU checkpoint read failed | frame={frame} {result:?}");
            return;
        }
        if rows[0][1] == 0 || previous_start == Some(rows[0][0]) {
            let _ = writeln!(out, "oldwolf GPU checkpoints | frame={frame} commands={commands} batch-start=pending");
            return;
        }
        let completed = rows[TIMING_QUERIES as usize..]
            .iter()
            .take_while(|row| row[1] != 0)
            .count();
        let last = completed.checked_sub(1).map_or("batch start", |i| labels[i].as_str());
        let next = labels.get(completed).map_or(
            if self.truncated { "untracked commands" } else { "batch readback and completion" },
            String::as_str,
        );
        let _ = writeln!(out,
            "oldwolf GPU checkpoints | frame={frame} commands={commands} completed={completed}/{} end={} last=[{last}] next=[{next}]",
            labels.len(), rows[1][1] != 0,
        );
    }

    pub(super) fn collect_world_profile(
        &self,
        gpu: &Gpu,
        queries: vk::QueryPool,
        stamps: [u64; 2],
        profile: &mut WorldProfile,
    ) {
        if !profile.capturing {
            return;
        }
        let Some(labels) = &self.labels else { return };
        let mask = u64::MAX >> (64 - gpu.timestamp_bits);
        let elapsed_ms = |start: u64, end: u64| {
            (end.wrapping_sub(start) & mask) as f64 * f64::from(gpu.timestamp_period) * 1e-6
        };
        profile.batches += 1;
        profile.total_gpu_ms += elapsed_ms(stamps[0], stamps[1]);
        if labels.is_empty() {
            return;
        }
        let mut values = vec![0u64; labels.len()];
        let read = unsafe {
            gpu.device.get_query_pool_results(
                queries,
                TIMING_QUERIES,
                &mut values,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        };
        if read.is_err() {
            return;
        }
        let mut prev = stamps[0];
        for (label, &ts) in labels.iter().zip(&values) {
            let dt = elapsed_ms(prev, ts);
            prev = ts;
            let key = normalize_profile_key(label);
            if key.starts_with("compute ") {
                profile.compute_ms += dt;
            } else if key.contains("mesh=true") {
                profile.mesh_ms += dt;
            } else if key.starts_with("graphics pass") || key.starts_with("qualified draw") {
                profile.draw_ms += dt;
            } else if key.contains("copy") || key.contains("transfer") {
                profile.copy_ms += dt;
            } else if key.contains("clear") {
                profile.clear_ms += dt;
            } else {
                profile.other_ms += dt;
            }
            let entry = profile.by_key.entry(key).or_insert((0.0, 0, 0.0));
            entry.0 += dt;
            entry.1 += 1;
            if dt > entry.2 {
                entry.2 = dt;
            }
        }
        let tail = elapsed_ms(prev, stamps[1]);
        profile.other_ms += tail;
    }
}

fn normalize_profile_key(label: &str) -> String {
    let stripped = label
        .strip_prefix("command=")
        .and_then(|rest| rest.split_once(' '))
        .map_or(label, |(_, rest)| rest);
    if let Some((prefix, _)) = stripped.split_once(" groups=") {
        prefix.to_owned()
    } else {
        stripped.to_owned()
    }
}

struct TrackedTarget {
    image: Arc<Image>,
    writes: u32,
    first_writer: String,
    last_writer: String,
}

struct HdrSnap {
    image: vk::Image,
    center_offset: u64,
    left_offset: u64,
    writer: String,
}

struct BufSnap {
    label: String,
    handle: u64,
    bda: u64,
    guest: Option<u64>,
    copy_id: u64,
    size: u64,
    stride: u32,
    writable: bool,
    offset: u64,
}

const HDR_SNAP_DIM: u32 = 16;
const HDR_SNAP_BPP: u64 = 8; // R16G16B16A16_SFLOAT
const HDR_SNAP_PATCH_BYTES: u64 = (HDR_SNAP_DIM as u64) * (HDR_SNAP_DIM as u64) * HDR_SNAP_BPP;
const HDR_SNAP_MAX: usize = 64;
const BUF_SNAP_BYTES: u64 = 16;
const BUF_SNAP_MAX: usize = 96;
const IO_DIM: u32 = 8;
const IO_SLOT_BYTES: u64 = (IO_DIM as u64) * (IO_DIM as u64) * 16;
const IO_MAX: usize = 24000;

struct IoSnap {
    seq: u32,
    role: &'static str,
    image: vk::Image,
    format: vk::Format,
    w: u32,
    h: u32,
    pw: u32,
    ph: u32,
    offset: Option<u64>,
    label: String,
}

fn full_io_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OLDWOLF_FULL_F8").map_or(false, |v| v == "1"))
}

#[derive(Default)]
pub(super) struct WorldProfile {
    capturing: bool,
    done: bool,
    queries: vk::QueryPool,
    batches: u64,
    total_gpu_ms: f64,
    compute_ms: f64,
    mesh_ms: f64,
    draw_ms: f64,
    copy_ms: f64,
    clear_ms: f64,
    other_ms: f64,
    by_key: HashMap<String, (f64, u64, f64)>,
    targets: Vec<TrackedTarget>,
    pass_log: Vec<String>,
    hdr_staging: Option<crate::memory::Buffer>,
    hdr_snaps: Vec<HdrSnap>,
    buf_staging: Option<crate::memory::Buffer>,
    buf_snaps: Vec<BufSnap>,
    state_notes: Vec<String>,
    io_staging: Option<crate::memory::Buffer>,
    io_snaps: Vec<IoSnap>,
    io_seq: u32,
}

impl WorldProfile {
    pub(super) fn query_pool(&mut self, gpu: &Gpu, fallback: vk::QueryPool) -> vk::QueryPool {
        if !self.capturing {
            return fallback;
        }
        if self.queries == vk::QueryPool::null() {
            self.queries = unsafe {
                gpu.device
                    .create_query_pool(
                        &vk::QueryPoolCreateInfo::default()
                            .query_type(vk::QueryType::TIMESTAMP)
                            .query_count(TIMING_QUERIES + MAX_CHECKPOINTS),
                        None,
                    )
                    .unwrap_or(fallback)
            };
        }
        self.queries
    }

    pub(super) fn destroy(&mut self, device: &ash::Device) {
        if self.queries != vk::QueryPool::null() {
            unsafe { device.destroy_query_pool(self.queries, None) };
            self.queries = vk::QueryPool::null();
        }
    }

    pub(super) fn is_capturing(&self) -> bool {
        self.capturing
    }

    pub(super) fn is_done(&self) -> bool {
        self.done
    }

    pub(super) fn start(&mut self) {
        if self.done || self.capturing {
            return;
        }
        self.begin_capture();
    }

    pub(super) fn start_manual(&mut self) {
        if self.capturing {
            return;
        }
        self.begin_capture();
    }

    fn begin_capture(&mut self) {
        self.capturing = true;
        self.batches = 0;
        self.io_snaps.clear();
        self.io_seq = 0;
        if full_io_enabled() {
            eprintln!("oldwolf full io begin");
        }
        self.total_gpu_ms = 0.0;
        self.compute_ms = 0.0;
        self.mesh_ms = 0.0;
        self.draw_ms = 0.0;
        self.copy_ms = 0.0;
        self.clear_ms = 0.0;
        self.other_ms = 0.0;
        self.by_key.clear();
        self.targets.clear();
        self.pass_log.clear();
        self.hdr_snaps.clear();
        self.buf_snaps.clear();
        self.state_notes.clear();
    }

    pub(super) fn note_hdr_state(&mut self, note: String) {
        if self.capturing && self.state_notes.len() < 32 {
            self.state_notes.push(note);
        }
    }

    pub(super) unsafe fn capture_buffer_words(
        &mut self,
        gpu: &Arc<Gpu>,
        cmd: vk::CommandBuffer,
        label: String,
        handle: u64,
        buf: &crate::memory::Buffer,
        src_offset: u64,
        size: u64,
        stride: u32,
        writable: bool,
        guest: Option<u64>,
    ) {
        if !self.capturing || self.buf_snaps.len() >= BUF_SNAP_MAX || size == 0 {
            return;
        }
        let copy_bytes = size.min(BUF_SNAP_BYTES);
        if src_offset.saturating_add(copy_bytes) > buf.size {
            return;
        }
        let total_bytes = (BUF_SNAP_MAX as u64) * BUF_SNAP_BYTES;
        if self.buf_staging.is_none() {
            match crate::memory::Buffer::new(gpu, total_bytes, crate::memory::Placement::Mapped) {
                Ok(b) => self.buf_staging = Some(b),
                Err(_) => return,
            }
        }
        let Some(staging) = self.buf_staging.as_ref() else { return };
        let dst_offset = (self.buf_snaps.len() as u64) * BUF_SNAP_BYTES;
        let d = &gpu.device;
        let pre = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
        let post = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST | vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::HOST_READ | vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
        unsafe {
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&pre));
            d.cmd_copy_buffer(
                cmd,
                buf.handle,
                staging.handle,
                &[vk::BufferCopy {
                    src_offset,
                    dst_offset,
                    size: copy_bytes,
                }],
            );
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&post));
        }
        self.buf_snaps.push(BufSnap {
            label,
            handle,
            bda: buf.address + src_offset,
            guest,
            copy_id: buf.copy_id,
            size,
            stride,
            writable,
            offset: dst_offset,
        });
    }

    /// During an F8 profile frame, copy a small 16x16 center + left patch out of
    /// full-res HDR color targets (`R16G16B16A16_SFLOAT`, >=1280x720) right after
    /// each write so we can pinpoint the exact pass where lit output stays 0 or disappears.
    pub(super) unsafe fn capture_hdr_write(
        &mut self,
        gpu: &Arc<Gpu>,
        cmd: vk::CommandBuffer,
        image: &Arc<Image>,
        writer: impl FnOnce() -> String,
    ) {
        if !self.capturing
            || self.hdr_snaps.len() >= HDR_SNAP_MAX
            || image.format != vk::Format::R16G16B16A16_SFLOAT
            || image.extent.width < 1280
            || image.extent.height < 720
            || image.samples != vk::SampleCountFlags::TYPE_1
            || !image.usage.contains(vk::ImageUsageFlags::TRANSFER_SRC)
        {
            return;
        }
        let total_bytes = (HDR_SNAP_MAX as u64) * HDR_SNAP_PATCH_BYTES * 2;
        if self.hdr_staging.is_none() {
            match crate::memory::Buffer::new(gpu, total_bytes, crate::memory::Placement::Mapped) {
                Ok(buf) => self.hdr_staging = Some(buf),
                Err(_) => return,
            }
        }
        let Some(staging) = self.hdr_staging.as_ref() else { return };
        let idx = self.hdr_snaps.len() as u64;
        let center_offset = idx * HDR_SNAP_PATCH_BYTES * 2;
        let left_offset = center_offset + HDR_SNAP_PATCH_BYTES;
        let cx = (image.extent.width.saturating_sub(HDR_SNAP_DIM) / 2) as i32;
        let cy = (image.extent.height.saturating_sub(HDR_SNAP_DIM) / 2) as i32;
        let lx = (image.extent.width / 4).saturating_sub(HDR_SNAP_DIM / 2) as i32;
        let sub = vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
        let regions = [
            vk::BufferImageCopy {
                buffer_offset: center_offset,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: sub,
                image_offset: vk::Offset3D { x: cx, y: cy, z: 0 },
                image_extent: vk::Extent3D { width: HDR_SNAP_DIM, height: HDR_SNAP_DIM, depth: 1 },
            },
            vk::BufferImageCopy {
                buffer_offset: left_offset,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: sub,
                image_offset: vk::Offset3D { x: lx, y: cy, z: 0 },
                image_extent: vk::Extent3D { width: HDR_SNAP_DIM, height: HDR_SNAP_DIM, depth: 1 },
            },
        ];
        let d = &gpu.device;
        let pre = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
        let post = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::HOST_READ)];
        unsafe {
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&pre));
            d.cmd_copy_image_to_buffer(
                cmd,
                image.image,
                vk::ImageLayout::GENERAL,
                staging.handle,
                &regions,
            );
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&post));
        }
        self.hdr_snaps.push(HdrSnap {
            image: image.image,
            center_offset,
            left_offset,
            writer: writer(),
        });
    }

    /// OLDWOLF_FULL_F8=1: during an F8 frame, snapshot an 8x8 center patch of every
    /// color image a pass reads ("R") or writes ("W"), in recording order, so one
    /// capture shows where the data chain breaks.
    pub(super) unsafe fn capture_io(
        &mut self,
        gpu: &Arc<Gpu>,
        cmd: vk::CommandBuffer,
        image: &Arc<Image>,
        role: &'static str,
        label: impl FnOnce() -> String,
    ) {
        if !self.capturing || !full_io_enabled() || self.io_snaps.len() >= IO_MAX {
            return;
        }
        let seq = self.io_seq;
        self.io_seq += 1;
        let w = image.extent.width;
        let h = image.extent.height;
        let copyable = image.aspect.contains(vk::ImageAspectFlags::COLOR)
            && image.samples == vk::SampleCountFlags::TYPE_1
            && image.usage.contains(vk::ImageUsageFlags::TRANSFER_SRC)
            && image.is_in_general()
            && format_bpp(image.format).is_some();
        if role == "R" && (!copyable || w < 64 || h < 64) {
            return;
        }
        let pw = w.min(IO_DIM);
        let ph = h.min(IO_DIM);
        let mut offset = None;
        if copyable {
            if self.io_staging.is_none() {
                match crate::memory::Buffer::new(gpu, IO_MAX as u64 * IO_SLOT_BYTES, crate::memory::Placement::Mapped) {
                    Ok(buf) => self.io_staging = Some(buf),
                    Err(_) => return,
                }
            }
            if let Some(staging) = self.io_staging.as_ref() {
                let off = self.io_snaps.len() as u64 * IO_SLOT_BYTES;
                let sub = vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                let region = [vk::BufferImageCopy {
                    buffer_offset: off,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: sub,
                    image_offset: vk::Offset3D {
                        x: (w.saturating_sub(pw) / 2) as i32,
                        y: (h.saturating_sub(ph) / 2) as i32,
                        z: 0,
                    },
                    image_extent: vk::Extent3D { width: pw, height: ph, depth: 1 },
                }];
                let d = &gpu.device;
                let pre = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
                let post = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COPY)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::HOST)
                    .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::HOST_READ)];
                unsafe {
                    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&pre));
                    d.cmd_copy_image_to_buffer(cmd, image.image, vk::ImageLayout::GENERAL, staging.handle, &region);
                    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&post));
                }
                offset = Some(off);
            }
        }
        self.io_snaps.push(IoSnap {
            seq,
            role,
            image: image.image,
            format: image.format,
            w,
            h,
            pw,
            ph,
            offset,
            label: label(),
        });
    }

    fn dump_io(&self, frame: u64) {
        if self.io_snaps.is_empty() {
            return;
        }
        let data = self.io_staging.as_ref().and_then(|b| b.mapping()).map(|m| unsafe {
            std::slice::from_raw_parts(m.as_ptr().cast::<u8>(), IO_MAX * IO_SLOT_BYTES as usize)
        });
        let mut last: HashMap<vk::Image, Vec<u8>> = HashMap::new();
        let (mut w_total, mut w_zero, mut w_same, mut r_zero) = (0u32, 0u32, 0u32, 0u32);
        for s in &self.io_snaps {
            let (summary, state) = match (s.offset, data) {
                (Some(off), Some(data)) => {
                    let bpp = format_bpp(s.format).unwrap_or(4) as usize;
                    let count = (s.pw * s.ph) as usize;
                    let bytes = &data[off as usize..off as usize + count * bpp];
                    let all_zero = bytes.iter().all(|b| *b == 0);
                    let mut state = if all_zero { "zero".to_owned() } else { "data".to_owned() };
                    if s.role == "W" {
                        w_total += 1;
                        if all_zero {
                            w_zero += 1;
                        }
                        match last.get(&s.image) {
                            Some(prev) if prev.as_slice() == bytes => {
                                w_same += 1;
                                state.push_str(" unchanged");
                            }
                            Some(_) => state.push_str(" changed"),
                            None => state.push_str(" first"),
                        }
                    } else if all_zero {
                        r_zero += 1;
                    }
                    last.insert(s.image, bytes.to_vec());
                    (summarize_pixels(s.format, bytes, count), state)
                }
                _ => (String::new(), "nocopy".to_owned()),
            };
            eprintln!(
                "oldwolf full io | frame={frame} #{} {} {state} image={:?} {:?} {}x{} [{summary}] by=[{}]",
                s.seq, s.role, s.image, s.format, s.w, s.h, s.label,
            );
        }
        eprintln!(
            "oldwolf full io end | frame={frame} snaps={} writes={w_total} writes_zero={w_zero} writes_unchanged={w_same} reads_zero={r_zero}",
            self.io_snaps.len(),
        );
    }

    pub(super) fn note_target(&mut self, image: &Arc<Image>, writer: impl FnOnce() -> String) {
        if !self.capturing
            || !image.aspect.contains(vk::ImageAspectFlags::COLOR)
            || image.samples != vk::SampleCountFlags::TYPE_1
            || !image.usage.contains(vk::ImageUsageFlags::TRANSFER_SRC)
        {
            return;
        }
        let w = image.extent.width;
        let h = image.extent.height;
        let interesting = (w >= 80 && h >= 45) || (w <= 8 && h <= 8);
        if !interesting {
            return;
        }
        if format_bpp(image.format).is_none() {
            return;
        }
        let name = writer();
        let (target_idx, writes) = if let Some((idx, existing)) = self
            .targets
            .iter_mut()
            .enumerate()
            .find(|(_, t)| t.image.image == image.image)
        {
            existing.writes += 1;
            existing.last_writer = name.clone();
            (idx, existing.writes)
        } else {
            if self.targets.len() >= 256 {
                return;
            }
            let idx = self.targets.len();
            self.targets.push(TrackedTarget {
                image: image.clone(),
                writes: 1,
                first_writer: name.clone(),
                last_writer: name.clone(),
            });
            (idx, 1)
        };
        let is_hdr = image.format == vk::Format::R16G16B16A16_SFLOAT && w >= 1280;
        if self.pass_log.len() < 1600 && (writes <= 10 || is_hdr) {
            self.pass_log.push(format!(
                "t#{target_idx}({:?} {}x{}) <- {name}",
                image.format, w, h
            ));
        }
    }

    pub(super) fn finish(
        &mut self,
        gpu: &Arc<Gpu>,
        pool: vk::CommandPool,
        cmd: vk::CommandBuffer,
        fence: vk::Fence,
        frame: u64,
    ) {
        if !self.capturing {
            return;
        }
        self.capturing = false;
        self.done = true;

        eprintln!(
            "oldwolf world gpu profile | frame={frame} batches={} total_gpu_ms={:.3} compute_ms={:.3} mesh_ms={:.3} draw_ms={:.3} copy_ms={:.3} clear_ms={:.3} other_ms={:.3}",
            self.batches,
            self.total_gpu_ms,
            self.compute_ms,
            self.mesh_ms,
            self.draw_ms,
            self.copy_ms,
            self.clear_ms,
            self.other_ms,
        );
        let mut ranked: Vec<(&str, f64, u64, f64)> = self
            .by_key
            .iter()
            .map(|(k, &(sum, count, max))| (k.as_str(), sum, count, max))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (rank, (key, sum, count, max)) in ranked.iter().take(30).enumerate() {
            let avg = if *count > 0 { sum / *count as f64 } else { 0.0 };
            eprintln!(
                "oldwolf world gpu top | #{} total_ms={:.3} count={} max_ms={:.3} avg_ms={:.3} | {key}",
                rank + 1,
                sum,
                count,
                max,
                avg,
            );
        }

        if let Err(error) = self.probe_targets(gpu, pool, cmd, fence, frame) {
            eprintln!("oldwolf world target probe failed | frame={frame} {error:#}");
        }
        if let Some(staging) = self.hdr_staging.as_ref().and_then(|b| b.mapping()) {
            let total_bytes = (HDR_SNAP_MAX as usize) * (HDR_SNAP_PATCH_BYTES as usize) * 2;
            let data = unsafe { std::slice::from_raw_parts(staging.as_ptr().cast::<u8>(), total_bytes) };
            let count = (HDR_SNAP_DIM * HDR_SNAP_DIM) as usize;
            let patch = HDR_SNAP_PATCH_BYTES as usize;
            for (i, snap) in self.hdr_snaps.iter().enumerate() {
                let c_slice = &data[snap.center_offset as usize..snap.center_offset as usize + patch];
                let l_slice = &data[snap.left_offset as usize..snap.left_offset as usize + patch];
                let center = summarize_pixels(vk::Format::R16G16B16A16_SFLOAT, c_slice, count);
                let left = summarize_pixels(vk::Format::R16G16B16A16_SFLOAT, l_slice, count);
                eprintln!(
                    "oldwolf world hdr write | frame={frame} #{} image={:?} center=[{center}] left=[{left}] writer=[{}]",
                    i + 1,
                    snap.image,
                    snap.writer,
                );
            }
        }
        for note in &self.state_notes {
            eprintln!("oldwolf world hdr state | frame={frame} {note}");
        }
        if let Some(staging) = self.buf_staging.as_ref().and_then(|b| b.mapping()) {
            let total_bytes = (BUF_SNAP_MAX as usize) * (BUF_SNAP_BYTES as usize);
            let data = unsafe { std::slice::from_raw_parts(staging.as_ptr().cast::<u8>(), total_bytes) };
            for (i, snap) in self.buf_snaps.iter().enumerate() {
                let off = snap.offset as usize;
                let w = [
                    u32::from_le_bytes(data[off..off + 4].try_into().unwrap()),
                    u32::from_le_bytes(data[off + 4..off + 8].try_into().unwrap()),
                    u32::from_le_bytes(data[off + 8..off + 12].try_into().unwrap()),
                    u32::from_le_bytes(data[off + 12..off + 16].try_into().unwrap()),
                ];
                eprintln!(
                    "oldwolf world buf probe | frame={frame} #{} {} handle={:#x} bda={:#x} guest={:x?} copy_id={} size={} stride={} wr={} u32=[{:#010x},{:#010x},{:#010x},{:#010x}] f32=[{:.6},{:.6},{:.6},{:.6}]",
                    i + 1,
                    snap.label,
                    snap.handle,
                    snap.bda,
                    snap.guest,
                    snap.copy_id,
                    snap.size,
                    snap.stride,
                    snap.writable,
                    w[0], w[1], w[2], w[3],
                    f32::from_bits(w[0]), f32::from_bits(w[1]), f32::from_bits(w[2]), f32::from_bits(w[3]),
                );
            }
        }
        for (seq, entry) in self.pass_log.iter().enumerate() {
            eprintln!("oldwolf world pass seq | frame={frame} #{seq} {entry}");
        }
        self.dump_io(frame);
        self.io_snaps.clear();
        self.io_seq = 0;
        dump_top_label_waits("profile");
        self.by_key.clear();
        self.targets.clear();
        self.pass_log.clear();
        self.hdr_snaps.clear();
        self.buf_snaps.clear();
        self.state_notes.clear();
    }

    fn probe_targets(
        &self,
        gpu: &Arc<Gpu>,
        pool: vk::CommandPool,
        cmd: vk::CommandBuffer,
        fence: vk::Fence,
        frame: u64,
    ) -> anyhow::Result<()> {
        if self.targets.is_empty() {
            return Ok(());
        }
        struct CopySlot {
            target_idx: usize,
            center_offset: u64,
            left_offset: Option<u64>,
            w: u32,
            h: u32,
            bpp: u32,
        }
        let mut slots = Vec::with_capacity(self.targets.len());
        let mut cursor = 0u64;
        for (idx, t) in self.targets.iter().enumerate() {
            if !t.image.is_in_general() {
                continue;
            }
            let Some(bpp) = format_bpp(t.image.format) else { continue };
            let w = t.image.extent.width.min(64);
            let h = t.image.extent.height.min(16);
            let bytes = u64::from(w) * u64::from(h) * u64::from(bpp);
            cursor = cursor.next_multiple_of(16);
            let center_offset = cursor;
            cursor += bytes;
            let left_offset = if t.image.extent.width >= 256 {
                cursor = cursor.next_multiple_of(16);
                let off = cursor;
                cursor += bytes;
                Some(off)
            } else {
                None
            };
            slots.push(CopySlot {
                target_idx: idx,
                center_offset,
                left_offset,
                w,
                h,
                bpp,
            });
        }
        if cursor == 0 {
            return Ok(());
        }
        let staging = Buffer::new(gpu, cursor, Placement::Mapped)?;
        let d = &gpu.device;
        unsafe {
            d.reset_command_pool(pool, vk::CommandPoolResetFlags::empty())?;
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            let pre = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&pre));
            for s in &slots {
                let img = &self.targets[s.target_idx].image;
                let sub = vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                let cx = (img.extent.width.saturating_sub(s.w) / 2) as i32;
                let cy = (img.extent.height.saturating_sub(s.h) / 2) as i32;
                let mut regions = Vec::with_capacity(2);
                regions.push(vk::BufferImageCopy {
                    buffer_offset: s.center_offset,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: sub,
                    image_offset: vk::Offset3D { x: cx, y: cy, z: 0 },
                    image_extent: vk::Extent3D { width: s.w, height: s.h, depth: 1 },
                });
                if let Some(left_off) = s.left_offset {
                    let lx = (img.extent.width / 4).saturating_sub(s.w / 2) as i32;
                    regions.push(vk::BufferImageCopy {
                        buffer_offset: left_off,
                        buffer_row_length: 0,
                        buffer_image_height: 0,
                        image_subresource: sub,
                        image_offset: vk::Offset3D { x: lx, y: cy, z: 0 },
                        image_extent: vk::Extent3D { width: s.w, height: s.h, depth: 1 },
                    });
                }
                d.cmd_copy_image_to_buffer(
                    cmd,
                    img.image,
                    vk::ImageLayout::GENERAL,
                    staging.handle,
                    &regions,
                );
            }
            let post = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&post));
            d.end_command_buffer(cmd)?;
            d.reset_fences(&[fence])?;
            let info = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            crate::copy_backing::submit(gpu, &info, fence)?;
            d.wait_for_fences(&[fence], true, u64::MAX)?;
        }
        let ptr = staging.mapping().expect("mapped probe staging").as_ptr().cast::<u8>();
        let data = unsafe { std::slice::from_raw_parts(ptr, cursor as usize) };
        for s in &slots {
            let t = &self.targets[s.target_idx];
            let count = (s.w * s.h) as usize;
            let bytes = count * s.bpp as usize;
            let c_slice = &data[s.center_offset as usize..s.center_offset as usize + bytes];
            let center = summarize_pixels(t.image.format, c_slice, count);
            let left = s.left_offset.map_or_else(String::new, |off| {
                let l_slice = &data[off as usize..off as usize + bytes];
                format!(" left=[{}]", summarize_pixels(t.image.format, l_slice, count))
            });
            eprintln!(
                "oldwolf world target probe | frame={frame} t#{} image={:?} format={:?} {}x{} writes={} center=[{}]{left} first=[{}] last=[{}]",
                s.target_idx,
                t.image.image,
                t.image.format,
                t.image.extent.width,
                t.image.extent.height,
                t.writes,
                center,
                t.first_writer,
                t.last_writer,
            );
        }
        Ok(())
    }
}

fn format_bpp(format: vk::Format) -> Option<u32> {
    use vk::Format as F;
    Some(match format {
        F::R8_UNORM | F::R8_SNORM | F::R8_UINT | F::R8_SINT => 1,
        F::R16_SFLOAT | F::R16_UNORM | F::R16_UINT | F::R8G8_UNORM | F::R8G8_UINT => 2,
        F::R8G8B8A8_UNORM
        | F::R8G8B8A8_SRGB
        | F::B8G8R8A8_UNORM
        | F::B8G8R8A8_SRGB
        | F::A2B10G10R10_UNORM_PACK32
        | F::B10G11R11_UFLOAT_PACK32
        | F::E5B9G9R9_UFLOAT_PACK32
        | F::R16G16_SFLOAT
        | F::R16G16_UNORM
        | F::R32_SFLOAT
        | F::R32_UINT => 4,
        F::R16G16B16A16_SFLOAT | F::R16G16B16A16_UNORM | F::R32G32_SFLOAT | F::R32G32_UINT => 8,
        F::R32G32B32A32_SFLOAT | F::R32G32B32A32_UINT => 16,
        _ => return None,
    })
}

fn decode_f16(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x3ff);
    let out = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = 127 - 14;
            let mut m = frac;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | (0xff << 23) | (frac << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(out)
}

fn decode_ufloat(bits: u32, mant_bits: u32) -> f32 {
    let exp = bits >> mant_bits;
    let mant = bits & ((1 << mant_bits) - 1);
    if exp == 0 {
        (mant as f32) * 2.0f32.powi(-14 - mant_bits as i32)
    } else if exp == 31 {
        if mant == 0 { f32::INFINITY } else { f32::NAN }
    } else {
        (1.0 + (mant as f32) / (1u32 << mant_bits) as f32) * 2.0f32.powi(exp as i32 - 15)
    }
}

fn decode_pixel(format: vk::Format, bytes: &[u8]) -> [f32; 4] {
    use vk::Format as F;
    let u16_at = |o: usize| u16::from_le_bytes([bytes[o], bytes[o + 1]]);
    let u32_at = |o: usize| u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
    match format {
        F::R8_UNORM => [bytes[0] as f32 / 255.0, 0.0, 0.0, 1.0],
        F::R8_SNORM => [(bytes[0] as i8) as f32 / 127.0, 0.0, 0.0, 1.0],
        F::R8_UINT => [bytes[0] as f32, 0.0, 0.0, 0.0],
        F::R8_SINT => [(bytes[0] as i8) as f32, 0.0, 0.0, 0.0],
        F::R8G8_UNORM => [bytes[0] as f32 / 255.0, bytes[1] as f32 / 255.0, 0.0, 1.0],
        F::R8G8_UINT => [bytes[0] as f32, bytes[1] as f32, 0.0, 0.0],
        F::R16_SFLOAT => [decode_f16(u16_at(0)), 0.0, 0.0, 1.0],
        F::R16_UNORM => [u16_at(0) as f32 / 65535.0, 0.0, 0.0, 1.0],
        F::R16_UINT => [u16_at(0) as f32, 0.0, 0.0, 0.0],
        F::R8G8B8A8_UNORM | F::R8G8B8A8_SRGB => [
            bytes[0] as f32 / 255.0,
            bytes[1] as f32 / 255.0,
            bytes[2] as f32 / 255.0,
            bytes[3] as f32 / 255.0,
        ],
        F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB => [
            bytes[2] as f32 / 255.0,
            bytes[1] as f32 / 255.0,
            bytes[0] as f32 / 255.0,
            bytes[3] as f32 / 255.0,
        ],
        F::A2B10G10R10_UNORM_PACK32 => {
            let v = u32_at(0);
            [
                (v & 0x3ff) as f32 / 1023.0,
                ((v >> 10) & 0x3ff) as f32 / 1023.0,
                ((v >> 20) & 0x3ff) as f32 / 1023.0,
                ((v >> 30) & 0x3) as f32 / 3.0,
            ]
        }
        F::B10G11R11_UFLOAT_PACK32 => {
            let v = u32_at(0);
            [
                decode_ufloat(v & 0x7ff, 6),
                decode_ufloat((v >> 11) & 0x7ff, 6),
                decode_ufloat((v >> 22) & 0x3ff, 5),
                1.0,
            ]
        }
        F::E5B9G9R9_UFLOAT_PACK32 => {
            let v = u32_at(0);
            let scale = 2.0f32.powi(((v >> 27) & 0x1f) as i32 - 15 - 9);
            [
                (v & 0x1ff) as f32 * scale,
                ((v >> 9) & 0x1ff) as f32 * scale,
                ((v >> 18) & 0x1ff) as f32 * scale,
                1.0,
            ]
        }
        F::R16G16_SFLOAT => [decode_f16(u16_at(0)), decode_f16(u16_at(2)), 0.0, 1.0],
        F::R16G16_UNORM => [u16_at(0) as f32 / 65535.0, u16_at(2) as f32 / 65535.0, 0.0, 1.0],
        F::R32_SFLOAT => [f32::from_bits(u32_at(0)), 0.0, 0.0, 1.0],
        F::R32_UINT => [u32_at(0) as f32, 0.0, 0.0, 0.0],
        F::R16G16B16A16_SFLOAT => [
            decode_f16(u16_at(0)),
            decode_f16(u16_at(2)),
            decode_f16(u16_at(4)),
            decode_f16(u16_at(6)),
        ],
        F::R16G16B16A16_UNORM => [
            u16_at(0) as f32 / 65535.0,
            u16_at(2) as f32 / 65535.0,
            u16_at(4) as f32 / 65535.0,
            u16_at(6) as f32 / 65535.0,
        ],
        F::R32G32_SFLOAT => [f32::from_bits(u32_at(0)), f32::from_bits(u32_at(4)), 0.0, 1.0],
        F::R32G32_UINT => [u32_at(0) as f32, u32_at(4) as f32, 0.0, 0.0],
        F::R32G32B32A32_SFLOAT => [
            f32::from_bits(u32_at(0)),
            f32::from_bits(u32_at(4)),
            f32::from_bits(u32_at(8)),
            f32::from_bits(u32_at(12)),
        ],
        F::R32G32B32A32_UINT => [
            u32_at(0) as f32,
            u32_at(4) as f32,
            u32_at(8) as f32,
            u32_at(12) as f32,
        ],
        _ => [0.0; 4],
    }
}

fn summarize_pixels(format: vk::Format, data: &[u8], count: usize) -> String {
    let bpp = format_bpp(format).unwrap_or(4) as usize;
    let mut nonzero = 0usize;
    let mut nan_inf = 0usize;
    let mut finite = 0usize;
    let mut sum = [0.0f64; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    let mut sample0 = [0.0f32; 4];
    for i in 0..count {
        let px = decode_pixel(format, &data[i * bpp..(i + 1) * bpp]);
        if i == 0 {
            sample0 = px;
        }
        if px[0] != 0.0 || px[1] != 0.0 || px[2] != 0.0 {
            nonzero += 1;
        }
        if !px[0].is_finite() || !px[1].is_finite() || !px[2].is_finite() {
            nan_inf += 1;
        } else {
            finite += 1;
            for c in 0..3 {
                sum[c] += f64::from(px[c]);
                if px[c] > max[c] {
                    max[c] = px[c];
                }
            }
        }
    }
    let nz_pct = if count > 0 { 100.0 * nonzero as f64 / count as f64 } else { 0.0 };
    let avg = if finite > 0 {
        [sum[0] / finite as f64, sum[1] / finite as f64, sum[2] / finite as f64]
    } else {
        [0.0; 3]
    };
    let max_out = if finite > 0 { max } else { [0.0; 3] };
    let extra = match format {
        vk::Format::R16_SFLOAT if count > 0 => {
            let mut rmin = u16::MAX;
            let mut rmax = 0u16;
            let mut rp0 = 0u16;
            for i in 0..count {
                let v = u16::from_le_bytes(data[i * 2..i * 2 + 2].try_into().unwrap());
                if i == 0 { rp0 = v; }
                rmin = rmin.min(v);
                rmax = rmax.max(v);
            }
            format!(" raw_u16=(p0={rp0},min={rmin},max={rmax})")
        }
        vk::Format::R32_UINT if count > 0 => {
            let mut or_all = 0u32;
            let mut rp0 = 0u32;
            for i in 0..count {
                let v = u32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap());
                if i == 0 { rp0 = v; }
                or_all |= v;
            }
            format!(" hex=(p0={rp0:#010x},or={or_all:#010x})")
        }
        _ => String::new(),
    };
    format!(
        "nz={nz_pct:.1}% nan_inf={nan_inf} avg=({:.4},{:.4},{:.4}) max=({:.4},{:.4},{:.4}) p0=({:.4},{:.4},{:.4},{:.4}){extra}",
        avg[0], avg[1], avg[2], max_out[0], max_out[1], max_out[2],
        sample0[0], sample0[1], sample0[2], sample0[3],
    )
}

pub(super) fn command_label(index: usize, command: &Command) -> String {
    let label = match command {
        Command::NativeDispatch(dispatch) => dispatch.checkpoint_label(),
        Command::NativeDraw(draw) => draw.checkpoint_label(),
        Command::DeferredDraw(_) => "deferred draw".to_owned(),
        Command::Dispatch(_) => "qualified compute dispatch".to_owned(),
        Command::Draw(_) => "qualified draw pass".to_owned(),
        Command::Copy(_) => "buffer copy".to_owned(),
        Command::PipelineSync(_) => "pipeline barrier".to_owned(),
        Command::TextureTransfer(_) => "texture transfer".to_owned(),
        Command::Own(_) => "bytes of our own".to_owned(),
        Command::Upscale(_) => "fsr".to_owned(),
        Command::ImageCopy(_) => "image copy".to_owned(),
        Command::ClearDepth { .. } => "depth clear".to_owned(),
        Command::Clear { .. } => "color clear".to_owned(),
        Command::Write { .. } | Command::CopyMemory { .. } | Command::ResolveQueries(_) | Command::WaitValue { .. } => {
            "CPU memory operation".to_owned()
        }
    };
    format!("command={index} {label}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn world_profile_key_and_pixel_decoders() {
        assert_eq!(
            normalize_profile_key("command=17 compute abcdef groups=(120,68,1)"),
            "compute abcdef"
        );
        assert_eq!(
            normalize_profile_key("command=3 graphics pass mesh=true vs=1 ps=2"),
            "graphics pass mesh=true vs=1 ps=2"
        );

        let rgba = decode_pixel(vk::Format::R8G8B8A8_UNORM, &[255, 128, 0, 255]);
        assert!((rgba[0] - 1.0).abs() < 1e-4 && (rgba[1] - 128.0 / 255.0).abs() < 1e-4 && rgba[2] == 0.0);

        // B10G11R11_UFLOAT: R=1.0 (exp=15,mant=0 => 0x3c0), G=2.0 (exp=16 => 0x400), B=0.5 (exp=14 => 0x1c0)
        let packed = 0x3c0u32 | (0x400u32 << 11) | (0x1c0u32 << 22);
        let uflt = decode_pixel(vk::Format::B10G11R11_UFLOAT_PACK32, &packed.to_le_bytes());
        assert!((uflt[0] - 1.0).abs() < 1e-4 && (uflt[1] - 2.0).abs() < 1e-4 && (uflt[2] - 0.5).abs() < 1e-4);

        // RGBA16F: 1.0, -2.0, 0.5, 0.0
        let f16_bytes: [u8; 8] = [0x00, 0x3c, 0x00, 0xc0, 0x00, 0x38, 0x00, 0x00];
        let f16 = decode_pixel(vk::Format::R16G16B16A16_SFLOAT, &f16_bytes);
        assert!((f16[0] - 1.0).abs() < 1e-4 && (f16[1] + 2.0).abs() < 1e-4 && (f16[2] - 0.5).abs() < 1e-4);

        // E5B9G9R9: exp=16 (2^(16-15-9) = 2^-8), R=256 => 1.0, G=128 => 0.5, B=0 => 0.0
        let e5 = 256u32 | (128u32 << 9) | (16u32 << 27);
        let shared = decode_pixel(vk::Format::E5B9G9R9_UFLOAT_PACK32, &e5.to_le_bytes());
        assert!((shared[0] - 1.0).abs() < 1e-4 && (shared[1] - 0.5).abs() < 1e-4 && shared[2] == 0.0);
    }

    #[test]
    fn wait_diag_sorts_formats_and_resets() {
        let mut diag = WaitDiag::default();
        diag.note_submit_start(0);
        diag.note_submit_start(2);
        diag.note_submit_start(1);
        diag.note_async_submit();
        diag.note_async_submit();
        diag.note_sync_submit();
        diag.record("ring_full", Duration::from_millis(10));
        diag.record("ring_full", Duration::from_micros(2_400));
        diag.record("drain_touch", Duration::from_millis(310));
        diag.record("drain_touch", Duration::from_micros(200));
        diag.record("label_wait", Duration::from_millis(45));

        let line = diag.format_and_reset(42, Duration::from_millis(1650), Duration::from_millis(540));
        assert_eq!(
            line,
            "oldwolf wait diag | frame=42 wall_ms=1650.0 gpu_ms=540.0 blocked_ms=367.6 async=2 sync=1 avg_inflight=1.00 causes=[drain_touch=2/310.2ms, label_wait=1/45.0ms, ring_full=2/12.4ms]"
        );

        let next = diag.format_and_reset(43, Duration::from_millis(16), Duration::from_millis(8));
        assert_eq!(
            next,
            "oldwolf wait diag | frame=43 wall_ms=16.0 gpu_ms=8.0 blocked_ms=0.0 async=0 sync=0 avg_inflight=0.00 causes=[]"
        );
    }
}
