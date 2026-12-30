use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use anyhow::Result;

use super::{Command, Device, Fence, NativeQueue, RecordedList, Ref, Resource, Written, labels};

#[derive(Default)]
pub(super) struct Lane(
    Mutex<VecDeque<Pending>>,
    pub(super) OnceLock<Arc<super::core_threads::LaneInbox>>,
    /// Made by the title for compute: `SIDE_QUEUE` may take it aside.
    pub(super) std::sync::atomic::AtomicBool,
);

struct Pending {
    sequence: u64,
    work: Work,
    mesh_indirect: Option<super::indirect::MeshSnapshot>,
}

pub(super) enum Work {
    Wait(Ref<Fence>, u64),
    Signal(Ref<Fence>, u64),
    Execute(Vec<Arc<RecordedList>>),
    /// The rest of an execute, from a memory wait (flat command index) that
    /// was not met when its part before ran.
    Continue { lists: Vec<Arc<RecordedList>>, at: usize },
    Pipeline { lists: Vec<Arc<RecordedList>>, at: usize },
    Resume {
        lists: Vec<Arc<RecordedList>>,
        at: usize,
        since: Instant,
        warned: bool,
        memory_retry: Option<Instant>,
        /// Where the producer of the awaited label was when the wait began.
        class: &'static str,
    },
    Present {
        source: Ref<Resource>,
        /// The second plane, shown over the first.
        over: Option<Ref<Resource>>,
        hwnd: usize,
        token: u64,
    },
    /// The GPU's page binds `core_memory::in_order` kept (core 2 only).
    Pages(u64),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Readiness {
    /// Genuinely ready to run (all waits/fences satisfied).
    Met,
    /// Unmet memory wait past explicit `OLDWOLF_WAIT_GIVE_UP_MS` override.
    TimedOut,
    /// Still waiting on a fence or memory value.
    Blocked,
}

/// Optional explicit timeout override (`OLDWOLF_WAIT_GIVE_UP_MS`). By default
/// memory waits are never skipped, because continuing past an unmet wait hands
/// the title unwritten memory and can crash.
pub(super) fn wait_give_up() -> Option<Duration> {
    static LIMIT: std::sync::OnceLock<Option<Duration>> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("OLDWOLF_WAIT_GIVE_UP_MS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|&ms| ms > 0)
            .map(Duration::from_millis)
    })
}

const WARN_PENDING_AFTER: Duration = Duration::from_millis(100);

static WAIT_STALL_US: AtomicU64 = AtomicU64::new(0);

pub(super) fn record_wait_stall(elapsed: Duration) {
    WAIT_STALL_US.fetch_add(elapsed.as_micros() as u64, Ordering::Relaxed);
}

pub(super) fn wait_stall_total() -> Duration {
    Duration::from_micros(WAIT_STALL_US.load(Ordering::Relaxed))
}

/// `OLDWOLF_SPLIT_WAITS=0`: memory waits spin inside the batch, as before.
pub(super) fn split_waits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_SPLIT_WAITS").is_none_or(|v| v != "0"))
}

/// Work resumed after a memory wait is set aside; the title may then only
/// wait on an event, with nothing calling into the queue. While any is
/// pending, one thread pumps every half millisecond.
static RESUME_PENDING: AtomicBool = AtomicBool::new(false);
static DEVICE: AtomicUsize = AtomicUsize::new(0);

pub(super) fn async_cpu_fence_signal() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_ASYNC_CPU_FENCE_SIGNAL").is_none_or(|v| v != "0"))
}

pub(super) fn note_pending(device: &Device) {
    DEVICE.store(device as *const Device as usize, Ordering::Relaxed);
    RESUME_PENDING.store(true, Ordering::Release);
    static TICKER: OnceLock<Option<std::thread::Thread>> = OnceLock::new();
    let thread = TICKER.get_or_init(|| {
        std::thread::Builder::new().name("oldwolf-waits".into()).spawn(|| loop {
            let pending = RESUME_PENDING.load(Ordering::Acquire);
            if pending {
                // SAFETY: the title's one device lives for the process.
                let device = DEVICE.load(Ordering::Relaxed) as *const Device;
                unsafe { &*device }.poke_waits();
            }
            std::thread::park_timeout(if pending { Duration::from_millis(1) } else { Duration::from_millis(100) });
        }).ok().map(|handle| handle.thread().clone())
    });
    if let Some(thread) = thread {
        thread.unpark();
    }
}

/// `OLDWOLF_LANE_STATS=1`: what each title queue (lane) runs, and why its
/// label waits block: the producer is queued in another lane (a GPU-side
/// wait could overlap it) or the title has not submitted it yet.
mod lane_stats {
    use std::{collections::HashMap, sync::{Mutex, OnceLock}, time::{Duration, Instant}};

    pub(super) fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("OLDWOLF_LANE_STATS").is_some_and(|v| v == "1"))
    }

    /// 0 = producer queued in another lane, 1 = not submitted by the title,
    /// 2 = a wait on no label.
    pub(super) const CLASSES: [&str; 3] = ["queued_other_lane", "not_submitted", "non_label"];

    #[derive(Default)]
    struct Stats {
        lanes: HashMap<usize, [u64; 6]>,
        open: HashMap<(usize, u64), usize>,
        waits: [(u64, f64); 3],
        last: Option<Instant>,
    }

    fn stats() -> &'static Mutex<Stats> {
        static S: OnceLock<Mutex<Stats>> = OnceLock::new();
        S.get_or_init(Mutex::default)
    }

    /// Per lane: executes, draws, dispatches, copies, memory waits, label signals.
    pub(super) fn note_execute(lane: usize, counts: [u64; 6]) {
        let mut s = stats().lock().unwrap_or_else(|e| e.into_inner());
        let entry = s.lanes.entry(lane).or_default();
        for (total, n) in entry.iter_mut().zip(counts) {
            *total += n;
        }
    }

    pub(super) fn open_wait(lane: usize, sequence: u64, class: usize) {
        stats().lock().unwrap_or_else(|e| e.into_inner()).open.insert((lane, sequence), class);
    }

    pub(super) fn close_wait(lane: usize, sequence: u64, waited: Duration) {
        let mut s = stats().lock().unwrap_or_else(|e| e.into_inner());
        let Some(class) = s.open.remove(&(lane, sequence)) else { return };
        s.waits[class].0 += 1;
        s.waits[class].1 += waited.as_secs_f64() * 1000.0;
        let now = Instant::now();
        if s.last.is_none_or(|last| now - last >= Duration::from_secs(20)) {
            s.last = Some(now);
            let waits: Vec<String> = CLASSES.iter().zip(s.waits)
                .map(|(name, (n, ms))| format!("{name}={n}/{ms:.0}ms")).collect();
            let mut lanes: Vec<_> = s.lanes.iter().collect();
            lanes.sort_by_key(|(lane, _)| **lane);
            let lanes: Vec<String> = lanes.iter().map(|(lane, c)| format!(
                "{lane:#x}:exec={} draw={} disp={} copy={} wait={} signal={}", c[0], c[1], c[2], c[3], c[4], c[5],
            )).collect();
            eprintln!("oldwolf lane stats | waits=[{}] lanes=[{}]", waits.join(" "), lanes.join(" | "));
        }
    }
}

fn wait_at(lists: &[Arc<RecordedList>], at: usize) -> Option<&Command> {
    lists.iter().flat_map(|list| list.iter()).nth(at)
}

impl Work {
    pub(super) fn can_publish_label(&self) -> bool {
        match self {
            Self::Execute(lists) => lists.iter().any(|list| list.iter().any(Command::label_signal)),
            Self::Signal(..) => true,
            _ => false,
        }
    }

    fn waits_for_label(&self) -> bool {
        self.waiting_label().is_some()
    }

    fn waiting_label(&self) -> Option<(u64, u32, u64, bool)> {
        let Self::Resume { lists, at, memory_retry: None, .. } = self else { return None };
        let &Command::WaitValue { address, comparison, reference, wide } = wait_at(lists, *at)? else { return None };
        labels::intersects(address, if wide { 8 } else { 4 })
            .then_some((address, comparison, reference, wide))
    }

    fn produces_label(&self, targets: &[(u64, u32, u64, bool)]) -> bool {
        let (lists, mut at) = match self {
            Self::Execute(lists) => (lists, 0),
            Self::Continue { lists, at } | Self::Pipeline { lists, at } | Self::Resume { lists, at, .. } => (lists, *at),
            _ => return false,
        };
        for list in lists {
            if at >= list.len() {
                at -= list.len();
                continue;
            }
            let end = if reachable_producers() {
                let start = list.waits.partition_point(|&index| index < at);
                list.waits[start..].iter().copied().find(|&index| {
                    matches!(list[index], Command::WaitValue { address, comparison, reference, wide }
                        if !Command::wait_met(address, comparison, reference, wide))
                })
            } else {
                None
            };
            for &(address, cmp, reference, wide) in targets {
                let start = list.labels.partition_point(|&(word, i, _, _)| (word, i) < (address, at));
                if list.labels[start..].iter().take_while(|&&(word, ..)| word == address)
                    .any(|&(_, index, value, bytes)| end.is_none_or(|stop| index < stop)
                        && bytes >= if wide { 8 } else { 4 }
                        && Command::wait_value_matches(value, cmp, reference, wide))
                {
                    return true;
                }
            }
            if end.is_some() {
                return false;
            }
            at = 0;
        }
        false
    }

    fn readiness(&mut self) -> Readiness {
        match self {
            Self::Wait(fence, value) => {
                let current = if labels::gpu_inflight_enabled() {
                    fence.gpu_submitted_value()
                } else {
                    fence.value()
                };
                if current >= *value {
                    Readiness::Met
                } else {
                    Readiness::Blocked
                }
            }
            Self::Pipeline { lists, at } => {
                match wait_at(lists, *at) {
                    Some(Command::NativeDraw(draw)) if draw.pipeline_pending() => Readiness::Blocked,
                    Some(Command::NativeDispatch(dispatch)) if dispatch.pipeline_pending() => Readiness::Blocked,
                    _ => Readiness::Met,
                }
            }
            Self::Resume { lists, at, since, warned, memory_retry, .. } => {
                if let Some(retry) = memory_retry {
                    return if Instant::now() >= *retry { Readiness::Met } else { Readiness::Blocked };
                }
                let Some(&Command::WaitValue { address, comparison, reference, wide }) = wait_at(lists, *at)
                else { return Readiness::Met };
                let met = Command::wait_met_gpu(address, comparison, reference, wide);
                if met {
                    return Readiness::Met;
                }
                let current = Command::wait_load(address, wide);
                let elapsed = since.elapsed();
                if wait_give_up().is_some_and(|limit| elapsed >= limit) {
                    return Readiness::TimedOut;
                }
                if !*warned && elapsed >= WARN_PENDING_AFTER {
                    *warned = true;
                    let producer = labels::describe(address);
                    eprintln!(
                        "oldwolf memory wait pending after {:.1} ms | address={address:#x} current={current:#x?} comparison={comparison} reference={reference} wide={wide} {producer}",
                        elapsed.as_secs_f64() * 1000.0
                    );
                }
                Readiness::Blocked
            }
            _ => Readiness::Met,
        }
    }

    /// Runs the work; an execute stopped at an unmet memory wait returns
    /// its rest, which goes back to the front of its queue.
    fn run(self, device: &Device, queue: &mut NativeQueue) -> Result<Option<Work>> {
        let (lists, from) = match self {
            Self::Execute(lists) => (lists, 0),
            Self::Continue { lists, at } | Self::Pipeline { lists, at } => (lists, at),
            Self::Resume { lists, at, memory_retry: Some(_), .. } => (lists, at),
            Self::Resume { lists, at, since, class, .. } => {
                let waited = since.elapsed();
                record_wait_stall(waited);
                if super::checkpoints::wait_diag_enabled() {
                    queue.wait_diag.record("label_wait", waited);
                    queue.wait_diag.record(class, waited);
                }
                if lane_stats::enabled() {
                    lane_stats::close_wait(queue.submission_lane.0, queue.submission_lane.1, waited);
                }
                if super::checkpoints::char_diag_enabled()
                    && waited >= Duration::from_millis(50)
                    && let Some(&Command::WaitValue { address, .. }) = wait_at(&lists, at)
                {
                    let next_cmd = wait_at(&lists, at + 1)
                        .map(|cmd| super::checkpoints::command_label(at + 1, cmd))
                        .unwrap_or_else(|| "end_of_list".to_owned());
                    super::checkpoints::note_label_wait(
                        address,
                        waited.as_secs_f64() * 1000.0,
                        next_cmd,
                        labels::describe(address),
                    );
                }
                if let Some(&Command::WaitValue { address, comparison, reference, wide }) = wait_at(&lists, at)
                    && waited >= WARN_PENDING_AFTER
                    && let Some(value) = Command::wait_load(address, wide)
                    && Command::wait_value_matches(value, comparison, reference, wide)
                {
                    eprintln!("oldwolf memory wait resolved | address={address:#x} value={value:#x} reference={reference:#x} ms={:.1} {}",
                        waited.as_secs_f64() * 1000.0, labels::describe(address));
                }
                if wait_give_up().is_some_and(|limit| waited >= limit)
                    && let Some(&Command::WaitValue { address, comparison, reference, wide }) = wait_at(&lists, at)
                    && !Command::wait_met(address, comparison, reference, wide)
                {
                    static UNMET: AtomicU64 = AtomicU64::new(0);
                    let n = UNMET.fetch_add(1, Ordering::Relaxed) + 1;
                    if n <= 4 || n.is_power_of_two() {
                        let cur = Command::wait_read(address, wide);
                        eprintln!(
                            "oldwolf memory wait unmet after {:.1} ms | n={n} address={address:#x} current={cur:#x} comparison={comparison} reference={reference}",
                            waited.as_secs_f64() * 1000.0
                        );
                    }
                    (lists, at + 1)
                } else {
                    (lists, at)
                }
            }
            other => return other.run_plain(device, queue).map(|()| None),
        };
        Ok(queue
            .submit(device, &lists, from)?
            .map(|stop| {
                let now = Instant::now();
                let (at, memory_retry) = match stop {
                    super::SubmitStop::Wait(at) => (at, None),
                    super::SubmitStop::Memory(at) => (at, Some(now + Duration::from_millis(32))),
                    super::SubmitStop::Pipeline(at) => return Self::Pipeline { lists, at },
                    super::SubmitStop::Yield(at) => return Self::Continue { lists, at },
                };
                let class = if memory_retry.is_none()
                    && let Some(&Command::WaitValue { address, comparison, reference, wide }) = wait_at(&lists, at)
                {
                    labels::wait_class(address, comparison, reference, wide)
                } else {
                    "label_wait.non_label"
                };
                Self::Resume { lists, at, since: now, warned: false, memory_retry, class }
            }))
    }

    fn run_plain(self, device: &Device, queue: &mut NativeQueue) -> Result<()> {
        match self {
            Self::Wait(_, expected) => {
                #[cfg(test)]
                super::core_threads::trace::push(
                    queue.submission_lane.0,
                    super::core_threads::RecordedOp::FenceWait { value: expected },
                );
                let _ = expected;
                Ok(())
            }
            Self::Signal(fence, value) => {
                #[cfg(test)]
                super::core_threads::trace::push(
                    queue.submission_lane.0,
                    super::core_threads::RecordedOp::FenceSignal { value },
                );
                queue.signal_fence(device, fence, value);
                Ok(())
            }
            Self::Execute(_) | Self::Resume { .. } | Self::Continue { .. } | Self::Pipeline { .. } => unreachable!("handled by run"),
            // Core 2 has these; here the pages change at once.
            Self::Pages(id) => {
                crate::guest::core_memory::bind_ordered(id);
                Ok(())
            }
            Self::Present {
                source,
                over,
                hwnd,
                token,
            } => {
                queue.present_over(&source, over.as_deref(), hwnd)?;
                crate::status::count(&crate::status::FRAMES);
                let world = queue.on_present(device);
                queue.record_title_frame(world);
                victory_hle::oldwolf_graphics::begin_frame();
                if victory_hle::oldwolf_graphics::frames_begun() == 1 {
                    println!(
                        "oldwolf first title PresentX | frame_token={token} format={} size={}x{}",
                        source.desc.format, source.desc.width, source.desc.height
                    );
                }
                Ok(())
            }
        }
    }
}

impl Lane {
    fn head(&self, targets: &[(u64, u32, u64, bool)]) -> Option<(u64, Readiness, u8)> {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .front_mut()
            .map(|head| {
                let readiness = head.work.readiness();
                let priority = if readiness == Readiness::Met
                    && reachable_producers() && matches!(head.work, Work::Signal(..))
                {
                    0
                } else if readiness == Readiness::Met && !targets.is_empty() && head.work.produces_label(targets) {
                    1
                } else {
                    2
                };
                (head.sequence, readiness, priority)
            })
    }
}

impl Drop for Lane {
    fn drop(&mut self) {
        let pending = self.0.get_mut().unwrap_or_else(|e| e.into_inner());
        if !pending.is_empty() {
            eprintln!(
                "oldwolf queue released with {} blocked operations",
                pending.len()
            );
        }
    }
}

#[derive(Default)]
pub(super) struct Scheduler {
    blocked: Vec<Arc<Lane>>,
    sequence: u64,
    yielded_lane: Option<usize>,
    blocked_since: Option<Instant>,
    reported_block: bool,
}

pub(super) fn reachable_producers() -> bool {
    prioritize_producers() && crate::live::on(crate::live::Id::ReachableLabelProducers)
}

fn trace_queue_stall() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_TRACE_QUEUE_STALL").is_none_or(|v| v != "0"))
}

pub(super) fn prioritize_producers() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    labels::enabled() && *ENABLED.get_or_init(|| {
        std::env::var_os("OLDWOLF_PRIORITIZE_LABEL_PRODUCERS").is_none_or(|v| v != "0")
    })
}

fn fair_label_yield() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    labels::enabled() && *ENABLED.get_or_init(|| {
        std::env::var_os("OLDWOLF_LABEL_FAIR_YIELD").is_none_or(|v| v != "0")
    })
}

pub(super) fn dump_memory_op(queue: &str, index: usize, command: &Command) {
    match *command {
        Command::WaitValue { address, comparison, reference, wide } => {
            let current = Command::wait_read(address, wide);
            eprintln!("oldwolf pending memory wait | {queue} command={index} address={address:#x} current={current:#x} comparison={comparison} expected={reference:#x} wide={wide}");
        }
        Command::Write { address, value, bytes, .. } => {
            let value = match value {
                Written::Value(value) => format!("{value:#x}"),
                Written::GpuTimestamp => "GPU timestamp".to_owned(),
                Written::SystemTimestamp => "system timestamp".to_owned(),
            };
            eprintln!("oldwolf pending memory signal | {queue} command={index} address={address:#x} value={value} bytes={bytes}");
        }
        Command::CopyMemory { dst, src, bytes, .. } => {
            eprintln!("oldwolf pending memory copy | {queue} command={index} src={src:#x} dst={dst:#x} bytes={bytes}");
        }
        _ => {}
    }
}

impl Scheduler {
    pub(super) fn accept_ingress(&mut self, device: &Device) {
        let pending = std::mem::take(&mut *device.queue_ingress.lock().unwrap_or_else(|e| e.into_inner()));
        for (lane, work) in pending {
            self.enqueue_lane(&lane, work);
        }
    }

    pub(super) fn has_pending_lane(&self) -> bool {
        self.blocked.iter().any(|lane| {
            !lane.0.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
        })
    }

    pub(super) fn has_label_wait(&self) -> bool {
        self.blocked.iter().any(|lane| {
            lane.0.lock().unwrap_or_else(|e| e.into_inner()).front()
                .is_some_and(|head| head.work.waits_for_label())
        })
    }

    pub(super) fn waiting_label_addresses(&self) -> Vec<u64> {
        let mut out = Vec::new();
        for lane in &self.blocked {
            if let Some((addr, _, _, _)) = lane
                .0
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .front()
                .and_then(|head| head.work.waiting_label())
            {
                let aligned = addr & !7;
                if !out.contains(&aligned) {
                    out.push(aligned);
                }
            }
        }
        out
    }

    pub(super) fn has_ready_resume(&self) -> bool {
        self.blocked.iter().any(|lane| {
            let mut pending = lane.0.lock().unwrap_or_else(|e| e.into_inner());
            pending.front_mut().is_some_and(|head|
                matches!(head.work, Work::Resume { .. }) && head.work.readiness() == Readiness::Met)
        })
    }

    pub(super) fn has_ready_other_lane(&self, current_lane: usize) -> bool {
        self.blocked.iter().any(|lane| {
            if current_lane != 0 && Arc::as_ptr(lane).addr() == current_lane {
                return false;
            }
            let mut pending = lane.0.lock().unwrap_or_else(|e| e.into_inner());
            pending.front_mut().is_some_and(|head| head.work.readiness() == Readiness::Met)
        })
    }

    pub(super) fn dump_pending(&self) {
        for lane in &self.blocked {
            let lane_id = Arc::as_ptr(lane).addr();
            let pending = lane.0.lock().unwrap_or_else(|p| p.into_inner());
            for work in &*pending {
                let label = format!("lane={lane_id:#x} sequence={}", work.sequence);
                match &work.work {
                    Work::Wait(fence, expected) => eprintln!(
                        "oldwolf pending queue fence wait | {label} fence={:#x} current={} expected={expected}", fence.address(), fence.value()
                    ),
                    Work::Signal(fence, value) => eprintln!(
                        "oldwolf pending queue fence signal | {label} fence={:#x} current={} signal={value}", fence.address(), fence.value()
                    ),
                    Work::Present { token, .. } => eprintln!("oldwolf pending present | {label} token={token}"),
                    Work::Pages(id) => eprintln!("oldwolf pending page mapping | {label} id={id}"),
                    Work::Execute(lists) | Work::Resume { lists, .. } | Work::Continue { lists, .. } | Work::Pipeline { lists, .. } => {
                        let start = match work.work {
                            Work::Resume { at, .. } | Work::Continue { at, .. } | Work::Pipeline { at, .. } => at,
                            _ => 0,
                        };
                        if labels::trace_signal_origin() && let Some(command) = wait_at(lists, start) {
                            let state = match work.work {
                                Work::Pipeline { .. } => "pipeline",
                                Work::Resume { memory_retry: Some(_), .. } => "memory-retry",
                                Work::Resume { .. } => "memory-wait",
                                Work::Continue { .. } => "yielded",
                                _ => "execute",
                            };
                            if let (Work::Pipeline { .. }, Command::NativeDraw(draw)) = (&work.work, command)
                                && crate::pipeline_cache::parallel_title_pipelines()
                            {
                                eprintln!("oldwolf pending command head | {label} state={state} command={start} vk={}", draw.pending_pipeline_key());
                            } else {
                                eprintln!("oldwolf pending command head | {label} state={state} command={start}");
                            }
                            if let Command::WaitValue { address, .. } = command {
                                eprintln!("oldwolf pending command origin | {label} address={address:#x} {}", labels::describe(*address));
                            }
                        }
                        for (index, command) in lists.iter().flat_map(|l| l.iter()).enumerate().skip(start) {
                            dump_memory_op(&label, index, command);
                        }
                    }
                }
            }
        }
    }
    fn enqueue_lane(&mut self, lane: &Arc<Lane>, work: Work) {
        let mut pending = lane.0.lock().unwrap_or_else(|e| e.into_inner());
        if pending.is_empty() && !self.blocked.iter().any(|known| Arc::ptr_eq(known, lane)) {
            self.blocked.push(lane.clone());
        }
        self.sequence += 1;
        if let Work::Execute(lists) = &work {
            let trace_origin = labels::trace_signal_origin();
            let lane_id = Arc::as_ptr(lane).addr();
            if lane_stats::enabled() {
                let mut counts = [1u64, 0, 0, 0, 0, 0];
                for command in lists.iter().flat_map(|list| list.iter()) {
                    let slot = match command {
                        Command::NativeDraw(_) | Command::DeferredDraw(_) | Command::Draw(_) => 1,
                        Command::NativeDispatch(_) | Command::Dispatch(_) => 2,
                        Command::Copy(_) | Command::ImageCopy(_) | Command::TextureTransfer(_) => 3,
                        Command::WaitValue { .. } => 4,
                        command if command.label_signal() => 5,
                        _ => continue,
                    };
                    counts[slot] += 1;
                }
                lane_stats::note_execute(lane_id, counts);
            }
            for list in lists {
                if let Some(id) = list.label_trace_id {
                    eprintln!("oldwolf label lifecycle queued | id={id} list={:#x} lane={lane_id:#x} sequence={} labels={}", list.origin_list, self.sequence, list.labels.len());
                }
                if trace_origin {
                    for &(address, command, value, _) in &list.labels {
                        labels::note_queued(address, list.origin_list, command, value, lane_id, self.sequence);
                    }
                }
            }
        }
        pending.push_back(Pending { sequence: self.sequence, work, mesh_indirect: None });
    }

    pub(super) fn pump(device: &Device, queue: &mut NativeQueue) -> Result<()> {
        loop {
            queue.poll_retired(device)?;
            queue.scheduler.accept_ingress(device);
            let yielded = queue.scheduler.yielded_lane.take();
            let targets: Vec<_> = if prioritize_producers() {
                queue.scheduler.blocked.iter().filter_map(|lane| {
                    let pending = lane.0.lock().unwrap_or_else(|e| e.into_inner());
                    pending.front().and_then(|head| head.work.waiting_label())
                        .filter(|&(address, cmp, expected, wide)| !Command::wait_met_gpu(address, cmp, expected, wide))
                }).collect()
            } else {
                Vec::new()
            };
            let mut next_met = None::<((u8, bool, u64), Arc<Lane>)>;
            let mut next_timeout = None::<(u64, Arc<Lane>)>;
            queue.scheduler.blocked.retain(|lane| {
                let Some((sequence, readiness, producer_priority)) = lane.head(&targets) else {
                    return false;
                };
                match readiness {
                    Readiness::Met => {
                        let priority = (producer_priority, yielded == Some(Arc::as_ptr(lane).addr()), sequence);
                        if next_met.as_ref().is_none_or(|(previous, _)| priority < *previous) {
                            next_met = Some((priority, lane.clone()));
                        }
                    }
                    Readiness::TimedOut => {
                        if next_timeout
                            .as_ref()
                            .is_none_or(|(previous, _)| sequence < *previous)
                        {
                            next_timeout = Some((sequence, lane.clone()));
                        }
                    }
                    Readiness::Blocked => {}
                }
                true
            });
            // Give another ready lane one turn after a budget cut while a
            // label is blocked. Each lane still runs strictly in order.
            let Some(lane) = next_met.map(|(_, lane)| lane).or_else(|| next_timeout.map(|(_, lane)| lane)) else {
                let scheduler = &mut queue.scheduler;
                if trace_queue_stall() && !scheduler.blocked.is_empty() && !scheduler.reported_block {
                    let since = scheduler.blocked_since.get_or_insert_with(Instant::now);
                    if since.elapsed() >= Duration::from_millis(500) {
                        scheduler.reported_block = true;
                        eprintln!("oldwolf idle queue stall | elapsed_ms={} lanes={}", since.elapsed().as_millis(), scheduler.blocked.len());
                        scheduler.dump_pending();
                        crate::fence::dump_pending();
                    }
                }
                if RESUME_PENDING.load(Ordering::Relaxed) {
                    let any = queue.scheduler.blocked.iter().any(|lane| {
                        matches!(
                            lane.0.lock().unwrap_or_else(|e| e.into_inner()).front(),
                            Some(Pending { work: Work::Resume { .. } | Work::Pipeline { .. }, .. })
                        )
                    });
                    let ingress = device.queue_ingress.lock().unwrap_or_else(|p| p.into_inner());
                    RESUME_PENDING.store(
                        !ingress.is_empty()
                            || any
                            || queue.has_inflight()
                            || async_cpu_fence_signal() && !queue.scheduler.blocked.is_empty(),
                        Ordering::Release,
                    );
                }
                return Ok(());
            };
            queue.scheduler.blocked_since = None;
            queue.scheduler.reported_block = false;
            let head = lane
                .0
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pop_front()
                .expect("scheduler owns the native lock");
            queue.submission_lane = (Arc::as_ptr(&lane).addr(), head.sequence);
            queue.mesh_indirect = head.mesh_indirect;
            let rest = head.work.run(device, queue);
            let mesh_indirect = queue.mesh_indirect.take();
            queue.submission_lane = (0, 0);
            // A cut keeps the original position even if more work entered
            // the same lane while its prefix was running.
            if let Some(work) = rest? {
                if lane_stats::enabled() && matches!(work, Work::Resume { memory_retry: None, .. }) {
                    let class = match work.waiting_label() {
                        None => 2,
                        Some(target) => {
                            let queued = queue.scheduler.blocked.iter()
                                .filter(|other| !Arc::ptr_eq(other, &lane))
                                .any(|other| other.0.lock().unwrap_or_else(|e| e.into_inner())
                                    .iter().any(|pending| pending.work.produces_label(&[target])));
                            if queued { 0 } else { 1 }
                        }
                    };
                    lane_stats::open_wait(Arc::as_ptr(&lane).addr(), head.sequence, class);
                }
                if matches!(work, Work::Continue { .. }) && fair_label_yield()
                    && queue.scheduler.has_label_wait()
                {
                    queue.scheduler.yielded_lane = Some(Arc::as_ptr(&lane).addr());
                }
                note_pending(device);
                lane.0.lock().unwrap_or_else(|e| e.into_inner()).push_front(Pending {
                    sequence: head.sequence, work, mesh_indirect,
                });
            }
        }
    }
}
