use std::{
    sync::OnceLock,
    time::{Duration, Instant},
};

use windows_sys::Win32::{
    Foundation::FILETIME,
    System::Threading::{GetCurrentProcess, GetProcessTimes, GetSystemTimes},
};

struct Cpu {
    idle: u64,
    total: u64,
    process: u64,
}

impl Cpu {
    fn sample() -> Option<Self> {
        let mut idle = FILETIME::default();
        let mut kernel = FILETIME::default();
        let mut user = FILETIME::default();
        let mut created = FILETIME::default();
        let mut exited = FILETIME::default();
        let mut self_kernel = FILETIME::default();
        let mut self_user = FILETIME::default();
        // SAFETY: each API writes into the supplied FILETIME storage.
        unsafe {
            if GetSystemTimes(&mut idle, &mut kernel, &mut user) == 0
                || GetProcessTimes(
                    GetCurrentProcess(),
                    &mut created,
                    &mut exited,
                    &mut self_kernel,
                    &mut self_user,
                ) == 0
            {
                return None;
            }
        }
        let ticks = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime);
        Some(Self {
            idle: ticks(idle),
            total: ticks(kernel) + ticks(user),
            process: ticks(self_kernel) + ticks(self_user),
        })
    }
}

pub(crate) struct Sample {
    start: Instant,
    cpu: Option<Cpu>,
}

impl Sample {
    pub(crate) fn begin() -> Self {
        Self {
            start: Instant::now(),
            cpu: Cpu::sample(),
        }
    }

    pub(crate) fn print_compile(self, queued: usize, active: usize, workers: usize) {
        let elapsed = self.start.elapsed().as_secs_f64();
        if let Some((before, after)) = self.cpu.zip(Cpu::sample()) {
            let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
            let core_use = after.process.saturating_sub(before.process) as f64 / (10_000_000.0 * elapsed);
            eprintln!("oldwolf pipeline load | wall_ms={:.0} cpu_process_cores={core_use:.2}/{cores} queued={queued} compiling={active}/{workers}", elapsed * 1000.0);
        }
    }

    pub(crate) fn print(
        self,
        label: &str,
        batches: u64,
        gpu: Duration,
        record: Duration,
        submit_wait: Duration,
    ) {
        let elapsed = self.start.elapsed().as_secs_f64();
        let gpu_seconds = gpu.as_secs_f64();
        let gpu_pct = 100.0 * gpu_seconds / elapsed;
        let core_count = std::thread::available_parallelism().map_or(1, |n| n.get());
        if let Some((before, after)) = self.cpu.zip(Cpu::sample()) {
            let total = after.total.saturating_sub(before.total);
            let idle = after.idle.saturating_sub(before.idle);
            let system = 100.0 * total.saturating_sub(idle) as f64 / total.max(1) as f64;
            let core_use =
                after.process.saturating_sub(before.process) as f64 / (10_000_000.0 * elapsed);
            let process_pct = 100.0 * core_use / core_count as f64;
            println!(
                "oldwolf metrics {label} | batches={batches} wall_ms={:.3} gpu_queue_ms={:.3} gpu_queue_busy_pct={gpu_pct:.2} cpu_system_busy_pct={system:.2} cpu_process_cores={core_use:.2}/{core_count} cpu_process_capacity_pct={process_pct:.2} record_wall_ms={:.3} submit_wait_wall_ms={:.3}",
                elapsed * 1000.0,
                gpu_seconds * 1000.0,
                record.as_secs_f64() * 1000.0,
                submit_wait.as_secs_f64() * 1000.0,
            );
        } else {
            println!(
                "oldwolf metrics {label} | batches={batches} wall_ms={:.3} gpu_queue_ms={:.3} gpu_queue_busy_pct={gpu_pct:.2} CPU counters unavailable",
                elapsed * 1000.0,
                gpu_seconds * 1000.0,
            );
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct QueueTimes {
    pub(crate) batches: u64,
    pub(crate) gpu: Duration,
    pub(crate) record: Duration,
    pub(crate) submit_wait: Duration,
    pub(crate) prepare: Duration,
    pub(crate) fence: Duration,
    pub(crate) gather: Duration,
    pub(crate) gather_gpu: Duration,
    pub(crate) publish: Duration,
}

#[derive(Clone, Copy)]
pub(crate) struct PresentSnapshot {
    pub(crate) render: QueueTimes,
    pub(crate) present: QueueTimes,
    pub(crate) acquire: Duration,
    pub(crate) pacing: Duration,
    pub(crate) wait_stall: Duration,
}

fn parse_slow_frame_threshold(raw: Option<&str>) -> Option<Duration> {
    let ms = raw?.trim().parse::<u64>().ok()?;
    (ms > 0).then(|| Duration::from_millis(ms))
}

fn slow_frame_threshold() -> Option<Duration> {
    static THRESHOLD: OnceLock<Option<Duration>> = OnceLock::new();
    *THRESHOLD.get_or_init(|| {
        parse_slow_frame_threshold(std::env::var("OLDWOLF_SLOW_FRAME_MS").ok().as_deref())
    })
}

pub(crate) fn world_frame_timing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_WORLD_FRAME_TIMING").is_some_and(|v| v == "1"))
}

fn world_frame_sample(wall: Duration, prev: PresentSnapshot, cur: PresentSnapshot) -> [Duration; 14] {
    let (a, b) = (prev.render, cur.render);
    [
        wall,
        b.gpu.saturating_sub(a.gpu),
        b.record.saturating_sub(a.record),
        b.submit_wait.saturating_sub(a.submit_wait),
        b.prepare.saturating_sub(a.prepare),
        b.fence.saturating_sub(a.fence),
        b.gather.saturating_sub(a.gather),
        b.gather_gpu.saturating_sub(a.gather_gpu),
        b.publish.saturating_sub(a.publish),
        cur.present.gpu.saturating_sub(prev.present.gpu),
        cur.present.submit_wait.saturating_sub(prev.present.submit_wait),
        cur.acquire.saturating_sub(prev.acquire),
        cur.pacing.saturating_sub(prev.pacing),
        cur.wait_stall.saturating_sub(prev.wait_stall),
    ]
}

pub(crate) fn p50_p99_ms(mut ns: Vec<u64>) -> String {
    ns.sort_unstable();
    let pick = |p: usize| ns[(ns.len() * p).div_ceil(100) - 1] as f64 / 1_000_000.0;
    format!("{:.3}/{:.3}", pick(50), pick(99))
}

#[derive(Default)]
struct WorldFrames {
    first: u64,
    wall: Duration,
    samples: Vec<[Duration; 14]>,
}

impl WorldFrames {
    fn record(&mut self, seq: u64, sample: [Duration; 14]) {
        if self.samples.is_empty() {
            self.first = seq;
        }
        self.wall += sample[0];
        self.samples.push(sample);
        if self.samples.len() >= 30
            || self.samples.len() >= 5 && self.wall >= Duration::from_secs(15)
        {
            self.report(seq);
        }
    }

    fn report(&mut self, last: u64) {
        if self.samples.is_empty() {
            return;
        }
        let stats = ["wall", "render_gpu", "record", "submit_wait", "prepare", "fence",
            "gather", "gather_gpu", "publish", "present_gpu", "present_wait", "acquire", "present", "label_wait"]
            .iter().enumerate()
            .map(|(i, name)| {
                let ms = p50_p99_ms(self.samples.iter().map(|sample| sample[i].as_nanos() as u64).collect());
                format!("{name}={ms}")
            }).collect::<Vec<_>>().join(" ");
        let (amb_resolve, amb_radiance, amb_air) = crate::direct::ambient::hit_totals();
        let (skip_cs, skip_gfx) = crate::direct::skip::totals();
        println!(
            "oldwolf world frame timing | frame_seq={}..{last} samples={} ambient=({amb_resolve},{amb_radiance},{amb_air}) skip_cs_gfx=({skip_cs},{skip_gfx}) ms_p50/p99=[{stats}]",
            self.first, self.samples.len()
        );
        self.samples.clear();
        self.wall = Duration::ZERO;
    }
}

fn format_slow_frame(frame_seq: u64, wall: Duration, prev: PresentSnapshot, cur: PresentSnapshot) -> String {
    let batches = cur.render.batches.saturating_sub(prev.render.batches);
    let render_gpu = cur.render.gpu.saturating_sub(prev.render.gpu);
    let render_record = cur.render.record.saturating_sub(prev.render.record);
    let render_submit_wait = cur.render.submit_wait.saturating_sub(prev.render.submit_wait);
    let present_gpu = cur.present.gpu.saturating_sub(prev.present.gpu);
    let present_record = cur.present.record.saturating_sub(prev.present.record);
    let present_submit_wait = cur.present.submit_wait.saturating_sub(prev.present.submit_wait);
    let acquire = cur.acquire.saturating_sub(prev.acquire);
    let pacing = cur.pacing.saturating_sub(prev.pacing);
    let wait_stall = cur.wait_stall.saturating_sub(prev.wait_stall);
    let accounted = render_record + render_submit_wait + present_record + present_submit_wait;
    let outside_queue = wall.saturating_sub(accounted);
    format!(
        "oldwolf slow frame | frame_seq={frame_seq} wall_ms={:.3} batches={batches} render_gpu_ms={:.3} render_record_ms={:.3} render_submit_wait_ms={:.3} present_gpu_ms={:.3} present_submit_wait_ms={:.3} wsi_acquire_ms={:.3} wsi_present_ms={:.3} wait_stall_ms={:.3} outside_queue_ms={:.3}",
        wall.as_secs_f64() * 1000.0,
        render_gpu.as_secs_f64() * 1000.0,
        render_record.as_secs_f64() * 1000.0,
        render_submit_wait.as_secs_f64() * 1000.0,
        present_gpu.as_secs_f64() * 1000.0,
        present_submit_wait.as_secs_f64() * 1000.0,
        acquire.as_secs_f64() * 1000.0,
        pacing.as_secs_f64() * 1000.0,
        wait_stall.as_secs_f64() * 1000.0,
        outside_queue.as_secs_f64() * 1000.0,
    )
}

const DOUBLE_FRAME_WINDOW: usize = 30;
const DOUBLE_FRAME_MIN_SAMPLES: usize = 10;
const MAX_DOUBLE_FRAME_LOGS: u32 = 2000;

#[derive(Clone, Copy, Default)]
struct FrameBreakdown {
    render_gpu_ns: u64,
    present_wait_ns: u64,
    wsi_acquire_ns: u64,
    wsi_present_ns: u64,
    driver_submit_ns: u64,
    driver_bind_ns: u64,
    clock_wait_ns: u64,
    label_wait_ns: u64,
    render_record_ns: u64,
    batches: u64,
}

fn classify_late_part(wall_ns: u64, median_ns: u64, parts: FrameBreakdown) -> &'static str {
    let extra = wall_ns.saturating_sub(median_ns);
    let half_extra = (extra / 2).max(5_000_000);
    // Direct wall-clock stalls that explain at least half of the overshoot.
    let direct = [
        ("wsi_present", parts.wsi_present_ns),
        ("driver_submit", parts.driver_submit_ns),
        ("driver_bind", parts.driver_bind_ns),
        ("wsi_acquire", parts.wsi_acquire_ns),
        ("clock_wait", parts.clock_wait_ns),
        ("label_wait", parts.label_wait_ns),
    ];
    if let Some((name, _)) = direct
        .into_iter()
        .filter(|&(_, ns)| ns >= half_extra)
        .max_by_key(|&(_, ns)| ns)
    {
        return name;
    }
    if u128::from(parts.render_gpu_ns) * 10 > u128::from(median_ns) * 15 {
        return "render_gpu";
    }
    if parts.present_wait_ns >= extra && parts.present_wait_ns >= 10_000_000 {
        return "present_wait";
    }
    let accounted = parts
        .present_wait_ns
        .saturating_add(parts.wsi_acquire_ns)
        .saturating_add(parts.wsi_present_ns)
        .saturating_add(parts.driver_submit_ns)
        .saturating_add(parts.driver_bind_ns)
        .saturating_add(parts.clock_wait_ns)
        .saturating_add(parts.label_wait_ns)
        .saturating_add(parts.render_record_ns);
    let outside = wall_ns.saturating_sub(accounted);
    [
        ("wsi_present", parts.wsi_present_ns),
        ("driver_submit", parts.driver_submit_ns),
        ("driver_bind", parts.driver_bind_ns),
        ("wsi_acquire", parts.wsi_acquire_ns),
        ("clock_wait", parts.clock_wait_ns),
        ("label_wait", parts.label_wait_ns),
        ("present_wait", parts.present_wait_ns),
        ("render_record", parts.render_record_ns),
        ("outside_present", outside),
    ]
    .into_iter()
    .max_by_key(|&(_, ns)| ns)
    .map_or("outside_present", |(name, _)| name)
}

/// Detects frames longer than 1.6x the median of the last 30 frames and names
/// the late part. Does no sorting, allocation, or locking on normal frames.
struct DoubleFrameTracker {
    recent: [u64; DOUBLE_FRAME_WINDOW],
    len: usize,
    cursor: usize,
    prev_driver_submit_ns: u64,
    prev_driver_bind_ns: u64,
    prev_clock_wait_ns: u64,
    said: u32,
}

impl DoubleFrameTracker {
    fn begin() -> Self {
        use std::sync::atomic::Ordering::Relaxed;
        Self {
            recent: [0; DOUBLE_FRAME_WINDOW],
            len: 0,
            cursor: 0,
            prev_driver_submit_ns: crate::copy_backing::SUBMIT_PARTS[5].load(Relaxed),
            prev_driver_bind_ns: crate::copy_backing::SUBMIT_PARTS[3].load(Relaxed),
            prev_clock_wait_ns: crate::frame::clock_wait_ns(),
            said: 0,
        }
    }

    fn record(
        &mut self,
        frame_seq: u64,
        frame_dt: Duration,
        prev: &PresentSnapshot,
        cur: &PresentSnapshot,
    ) {
        use std::sync::atomic::Ordering::Relaxed;
        let driver_submit_total = crate::copy_backing::SUBMIT_PARTS[5].load(Relaxed);
        let driver_bind_total = crate::copy_backing::SUBMIT_PARTS[3].load(Relaxed);
        let clock_wait_total = crate::frame::clock_wait_ns();
        let driver_submit_ns = driver_submit_total.saturating_sub(self.prev_driver_submit_ns);
        let driver_bind_ns = driver_bind_total.saturating_sub(self.prev_driver_bind_ns);
        let clock_wait_ns = clock_wait_total.saturating_sub(self.prev_clock_wait_ns);
        self.prev_driver_submit_ns = driver_submit_total;
        self.prev_driver_bind_ns = driver_bind_total;
        self.prev_clock_wait_ns = clock_wait_total;

        let frame_ns = frame_dt.as_nanos().min(u128::from(u64::MAX)) as u64;
        if let Some(line) = self.check_line(
            frame_seq,
            frame_ns,
            FrameBreakdown {
                render_gpu_ns: cur.render.gpu.saturating_sub(prev.render.gpu).as_nanos() as u64,
                present_wait_ns: cur.present.submit_wait.saturating_sub(prev.present.submit_wait).as_nanos() as u64,
                wsi_acquire_ns: cur.acquire.saturating_sub(prev.acquire).as_nanos() as u64,
                wsi_present_ns: cur.pacing.saturating_sub(prev.pacing).as_nanos() as u64,
                driver_submit_ns,
                driver_bind_ns,
                clock_wait_ns,
                label_wait_ns: cur.wait_stall.saturating_sub(prev.wait_stall).as_nanos() as u64,
                render_record_ns: cur.render.record.saturating_sub(prev.render.record).as_nanos() as u64,
                batches: cur.render.batches.saturating_sub(prev.render.batches),
            },
        ) {
            eprintln!("{line}");
        }
    }

    fn check_line(&mut self, frame_seq: u64, frame_ns: u64, parts: FrameBreakdown) -> Option<String> {
        let mut out = None;
        if self.len >= DOUBLE_FRAME_MIN_SAMPLES && self.said < MAX_DOUBLE_FRAME_LOGS {
            // Necessary condition for frame_ns > 1.6 * median(recent[..len]):
            // at least half of the window must be < frame_ns / 1.6.
            let mut below = 0usize;
            for &t in &self.recent[..self.len] {
                if u128::from(frame_ns) * 10 > u128::from(t) * 16 {
                    below += 1;
                }
            }
            if below * 2 >= self.len {
                out = self.format_if_double(frame_seq, frame_ns, parts);
            }
        }
        self.recent[self.cursor] = frame_ns;
        self.cursor = (self.cursor + 1) % DOUBLE_FRAME_WINDOW;
        if self.len < DOUBLE_FRAME_WINDOW {
            self.len += 1;
        }
        out
    }

    #[cold]
    fn format_if_double(&mut self, frame_seq: u64, frame_ns: u64, parts: FrameBreakdown) -> Option<String> {
        let mut sorted = [0u64; DOUBLE_FRAME_WINDOW];
        let n = self.len;
        sorted[..n].copy_from_slice(&self.recent[..n]);
        sorted[..n].sort_unstable();
        let median_ns = sorted[(n - 1) / 2].midpoint(sorted[n / 2]);
        if median_ns == 0 || u128::from(frame_ns) * 10 <= u128::from(median_ns) * 16 {
            return None;
        }
        self.said += 1;
        let late = classify_late_part(frame_ns, median_ns, parts);
        let ms = |ns: u64| ns as f64 / 1_000_000.0;
        let ratio = frame_ns as f64 / median_ns as f64;
        Some(format!(
            "oldwolf double frame | frame={frame_seq} wall_ms={:.2} median_ms={:.2} ratio={ratio:.2} late={late} | gpu_ms={:.2} present_wait_ms={:.2} wsi_acquire_ms={:.2} wsi_present_ms={:.2} driver_submit_ms={:.2} driver_bind_ms={:.2} clock_wait_ms={:.2} label_wait_ms={:.2} record_ms={:.2} batches={} screen={}",
            ms(frame_ns),
            ms(median_ns),
            ms(parts.render_gpu_ns),
            ms(parts.present_wait_ns),
            ms(parts.wsi_acquire_ns),
            ms(parts.wsi_present_ns),
            ms(parts.driver_submit_ns),
            ms(parts.driver_bind_ns),
            ms(parts.clock_wait_ns),
            ms(parts.label_wait_ns),
            ms(parts.render_record_ns),
            parts.batches,
            crate::wsi::screen_now(),
        ))
    }
}

pub(crate) struct TitleFrames {
    begin: PresentSnapshot,
    prev: PresentSnapshot,
    frame_seq: u64,
    sample: Sample,
    last: Instant,
    times: Vec<Duration>,
    world: WorldFrames,
    long: crate::long_frames::LongFrames,
    double: DoubleFrameTracker,
}

impl TitleFrames {
    pub(crate) fn begin(begin: PresentSnapshot) -> Self {
        Self {
            begin,
            prev: begin,
            frame_seq: 0,
            sample: Sample::begin(),
            last: Instant::now(),
            times: Vec::with_capacity(120),
            world: WorldFrames::default(),
            long: crate::long_frames::LongFrames::default(),
            double: DoubleFrameTracker::begin(),
        }
    }

    pub(crate) fn advance(&mut self, snapshot: PresentSnapshot, world: bool) {
        let now = Instant::now();
        let frame_dt = now.duration_since(self.last);
        self.last = now;
        self.frame_seq += 1;
        victory_hle::modules::kernel::set_longest_step_ms(crate::live::int(crate::live::Id::LongestStep) as u32);
        let sample = world_frame_sample(frame_dt, self.prev, snapshot);
        let frame_batches = snapshot.render.batches.saturating_sub(self.prev.render.batches);
        crate::status::LAST_FRAME_US.store(frame_dt.as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        crate::hud::record_frame(self.frame_seq, frame_dt, sample, frame_batches);
        if world_frame_timing() {
            if world {
                self.world.record(self.frame_seq, sample);
            } else {
                self.world.report(self.frame_seq - 1);
            }
        }
        if let Some(limit) = slow_frame_threshold()
            && frame_dt >= limit
        {
            eprintln!("{}", format_slow_frame(self.frame_seq, frame_dt, self.prev, snapshot));
        }
        self.double.record(self.frame_seq, frame_dt, &self.prev, &snapshot);
        let (was, is) = (&self.prev, &snapshot);
        self.long.frame(self.frame_seq, frame_dt, [
            is.render.gpu.saturating_sub(was.render.gpu),
            is.render.record.saturating_sub(was.render.record),
            is.render.submit_wait.saturating_sub(was.render.submit_wait),
            is.acquire.saturating_sub(was.acquire),
            is.pacing.saturating_sub(was.pacing),
        ]);
        self.prev = snapshot;
        self.times.push(frame_dt);
        let elapsed_so_far: Duration = self.times.iter().sum();
        if self.times.len() < 120
            && !(self.times.len() >= 10 && elapsed_so_far >= Duration::from_secs(15))
        {
            return;
        }
        let sample = std::mem::replace(&mut self.sample, Sample::begin());
        let begin = std::mem::replace(&mut self.begin, snapshot);
        let frames = self.times.len();
        let elapsed: Duration = self.times.iter().sum();
        self.times.sort_unstable();
        let p95 = self.times[(frames * 95 / 100).saturating_sub(1)].as_secs_f64() * 1000.0;
        let longest = self.times[frames - 1].as_secs_f64() * 1000.0;
        self.times.clear();
        let render = snapshot.render.gpu - begin.render.gpu;
        let present = snapshot.present.gpu - begin.present.gpu;
        let render_prepare = snapshot.render.prepare.saturating_sub(begin.render.prepare);
        let render_fence = snapshot.render.fence.saturating_sub(begin.render.fence);
        let render_gather = snapshot.render.gather.saturating_sub(begin.render.gather);
        let render_publish = snapshot.render.publish.saturating_sub(begin.render.publish);
        sample.print(
            "title-render-window",
            snapshot.render.batches - begin.render.batches,
            render + present,
            snapshot.render.record - begin.render.record + snapshot.present.record
                - begin.present.record,
            snapshot.render.submit_wait - begin.render.submit_wait + snapshot.present.submit_wait
                - begin.present.submit_wait,
        );
        println!(
            "oldwolf title frame timing | frames={frames} fps={:.2} p95-ms={p95:.3} max-ms={longest:.3} render-gpu-ms={:.3} present-gpu-ms={:.3} prepare-ms={:.3} fence-ms={:.3} gather-ms={:.3} publish-ms={:.3} wsi-acquire-ms={:.3} wsi-present-ms={:.3} wait-stall-ms={:.3}",
            frames as f64 / elapsed.as_secs_f64(),
            render.as_secs_f64() * 1000.0,
            present.as_secs_f64() * 1000.0,
            render_prepare.as_secs_f64() * 1000.0,
            render_fence.as_secs_f64() * 1000.0,
            render_gather.as_secs_f64() * 1000.0,
            render_publish.as_secs_f64() * 1000.0,
            (snapshot.acquire - begin.acquire).as_secs_f64() * 1000.0,
            (snapshot.pacing - begin.pacing).as_secs_f64() * 1000.0,
            (snapshot.wait_stall - begin.wait_stall).as_secs_f64() * 1000.0,
        );
    }
}

pub(crate) fn gpu_span(gpu: &crate::gpu::Gpu, timestamps: [u64; 2]) -> Duration {
    let mask = u64::MAX >> (64 - gpu.timestamp_bits);
    let ticks = timestamps[1].wrapping_sub(timestamps[0]) & mask;
    Duration::from_secs_f64(ticks as f64 * f64::from(gpu.timestamp_period) * 1e-9)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn world_percentiles_use_nearest_rank() {
        assert_eq!(p50_p99_ms(vec![8_000_000, 1_000_000, 3_000_000, 2_000_000]), "2.000/8.000");
    }

    #[test]
    fn slow_frame_threshold_is_opt_in() {
        assert_eq!(parse_slow_frame_threshold(None), None);
        assert_eq!(parse_slow_frame_threshold(Some("0")), None);
        assert_eq!(parse_slow_frame_threshold(Some("")), None);
        assert_eq!(
            parse_slow_frame_threshold(Some("250")),
            Some(Duration::from_millis(250))
        );
    }

    #[test]
    fn format_slow_frame_computes_per_frame_deltas_and_outside_queue() {
        let prev = PresentSnapshot {
            render: QueueTimes {
                batches: 100,
                gpu: Duration::from_millis(1_000),
                record: Duration::from_millis(200),
                submit_wait: Duration::from_millis(2_000),
                ..Default::default()
            },
            present: QueueTimes {
                batches: 10,
                gpu: Duration::from_millis(5),
                record: Duration::from_millis(2),
                submit_wait: Duration::from_millis(10),
                ..Default::default()
            },
            acquire: Duration::from_millis(1),
            pacing: Duration::from_millis(4),
            wait_stall: Duration::from_millis(500),
        };
        let cur = PresentSnapshot {
            render: QueueTimes {
                batches: 800,
                gpu: Duration::from_millis(6_000),
                record: Duration::from_millis(1_800),
                submit_wait: Duration::from_millis(14_000),
                ..Default::default()
            },
            present: QueueTimes {
                batches: 11,
                gpu: Duration::from_millis(6),
                record: Duration::from_millis(3),
                submit_wait: Duration::from_millis(12),
                ..Default::default()
            },
            acquire: Duration::from_millis(2),
            pacing: Duration::from_millis(6),
            wait_stall: Duration::from_millis(8_500),
        };
        let line = format_slow_frame(7001, Duration::from_millis(20_000), prev, cur);
        assert!(line.contains("frame_seq=7001"));
        assert!(line.contains("wall_ms=20000.000"));
        assert!(line.contains("batches=700"));
        assert!(line.contains("render_gpu_ms=5000.000"));
        assert!(line.contains("render_record_ms=1600.000"));
        assert!(line.contains("render_submit_wait_ms=12000.000"));
        assert!(line.contains("wait_stall_ms=8000.000"));
        assert!(line.contains("outside_queue_ms=6397.000"));
    }

    #[test]
    fn double_frame_tracker_ignores_steady_frames_and_names_late_part() {
        let mut tracker = DoubleFrameTracker::begin();
        let ms = |n: u64| n * 1_000_000;
        let steady = FrameBreakdown {
            render_gpu_ns: ms(46),
            present_wait_ns: ms(26),
            wsi_acquire_ns: 100_000,
            wsi_present_ns: 100_000,
            driver_submit_ns: 100_000,
            batches: 24,
            ..Default::default()
        };
        for seq in 1..=35 {
            assert_eq!(tracker.check_line(seq, ms(47), steady), None);
        }
        // Slightly slow (1.5x) does not trigger (> 1.6x required).
        assert_eq!(tracker.check_line(36, ms(70), steady), None);

        // FIFO/2 driver submit stall on double frame.
        let fifo_stall = FrameBreakdown {
            driver_submit_ns: ms(47),
            ..steady
        };
        let line = tracker.check_line(37, ms(94), fifo_stall).expect("must log > 1.6x");
        assert!(line.contains("late=driver_submit"), "{line}");
        assert!(line.contains("median_ms=47.00"), "{line}");

        // Short catch-up frame after a double frame never triggers.
        assert_eq!(tracker.check_line(38, ms(3), steady), None);

        // IMMEDIATE/2 vkQueuePresentKHR stall on double frame.
        let wsi_stall = FrameBreakdown {
            wsi_present_ns: ms(44),
            ..steady
        };
        let line = tracker.check_line(39, ms(92), wsi_stall).expect("must log > 1.6x");
        assert!(line.contains("late=wsi_present"), "{line}");

        // Two title frames merged (GPU work doubled) attributes to render_gpu.
        let two_gpu = FrameBreakdown {
            render_gpu_ns: ms(92),
            present_wait_ns: ms(72),
            batches: 48,
            ..steady
        };
        let line = tracker.check_line(40, ms(96), two_gpu).expect("must log > 1.6x");
        assert!(line.contains("late=render_gpu"), "{line}");

        // Fence handed back late with normal GPU work attributes to present_wait.
        let late_fence = FrameBreakdown {
            present_wait_ns: ms(72),
            ..steady
        };
        let line = tracker.check_line(41, ms(94), late_fence).expect("must log > 1.6x");
        assert!(line.contains("late=present_wait"), "{line}");

        // Alternating 94 ms / 3 ms double frames still keep firing (> 1.6x median).
        let mut alt = DoubleFrameTracker::begin();
        for seq in 1..=30 {
            let dt = if seq % 2 == 0 { ms(94) } else { ms(3) };
            let _ = alt.check_line(seq, dt, wsi_stall);
        }
        let line = alt.check_line(31, ms(94), wsi_stall).expect("50/50 alternating double frames still detected");
        assert!(line.contains("late=wsi_present"), "{line}");
    }
}
