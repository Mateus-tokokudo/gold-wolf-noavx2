//! Core 2: the runtime core with one order (`OLDWOLF_CORE2=1`).
//!
//! The title drives several queues; we have one. The order in which command
//! buffers reach that queue is the only order there is, and one thread
//! decides it and owns every state that depends on it:
//!
//! * [`record`] turns commands into command buffers on several threads. It
//!   changes no shared state, so a recording may be split, run beside any
//!   other or be thrown away.
//! * [`order`] puts them on the queue. It meets the title's waits by order,
//!   refreshes textures from title memory in front of the work that samples
//!   them, and publishes what a segment writes before the next one is looked
//!   at. It never waits for the GPU to make order.
//! * [`retire`] follows the GPU: fences for the title, free memory, timing.
//!   Nothing a later submission needs for its result happens there.
//!
//! Everything the title can see (labels, progress values, times, memory
//! copies) is stored by the GPU at its own place in the queue. What the GPU
//! cannot store is done by the CPU with the queue drained, and counted.

mod again;
mod ahead;
mod book;
mod copies;
mod far;
mod marks;
mod order;
mod pace;
pub(in crate::direct) mod record;
mod refresh;
mod retire;
mod slots;
mod still;
mod sync_track;
mod targets;
pub(super) mod reuse;
mod trace;
pub(super) mod uses;
pub(super) mod waits;
mod written;
#[cfg(test)]
mod tests;

use std::{
    collections::{BTreeSet, VecDeque},
    ops::Range,
    sync::{
        Arc, Condvar, Mutex, MutexGuard, OnceLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

use anyhow::{Context, Result};
use ash::vk;

use crate::{
    com::{self, HResult, Ref},
    fence::Fence,
    gpu::Gpu,
    memory::Buffer,
};

use super::{
    Command, DEVICE_REMOVED, Device, RecordedList, Resource, Written, bindless,
    core_threads::{CoreMetrics, RecordArenaPool},
    descriptors, graphics, indirect_guard, labels, placed,
    scheduler::{Lane, Work},
};
use order::Mail;
use record::Segment;

#[cfg(test)]
thread_local! {
    static TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `OLDWOLF_CORE2=1`. Needs core memory: the GPU writes title memory in
/// place, which is what lets the CPU stay out of the order.
pub(super) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST.with(std::cell::Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let wanted = std::env::var_os("OLDWOLF_CORE2").is_some_and(|v| v == "1");
        if wanted && !crate::guest::core_memory::enabled() {
            eprintln!("oldwolf core2 off | it needs OLDWOLF_CORE_MEMORY=1");
            return false;
        }
        wanted
    })
}

thread_local! {
    static IN_ORDER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Marks the current thread as the core 2 order thread (prevents self-deadlock
/// when any helper asks core 2 to drain and reclaim targets).
pub(super) fn enter_order_thread() {
    IN_ORDER.with(|flag| flag.set(true));
}

/// Whether the current thread is the core 2 order thread.
pub(super) fn on_order_thread() -> bool {
    IN_ORDER.with(|flag| flag.get())
}

/// The oldest batch the card has not finished, and how far everybody is.
pub(super) fn unfinished_batch() -> String {
    still::unfinished()
}

/// This thread records for core 2: textures are refreshed at submit.
pub(super) fn recording() -> bool {
    refresh::deferring()
}

/// The commands being recorded sample `texture`.
pub(super) fn defer_refresh(texture: &Arc<placed::Texture>, view: Option<&Arc<descriptors::View>>) {
    refresh::defer(texture, view);
}

fn setting(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).filter(|&v| v != 0).unwrap_or(default)
}

/// How many threads record at a time: `CORE2_RECORDERS`, or with that at 0 what
/// `OLDWOLF_CORE2_RECORDERS` said at the start.
fn recorders() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    match crate::live::int(crate::live::Id::Core2Recorders) {
        live @ 1.. => (live as usize).min(MAX_RECORDERS),
        _ => *N.get_or_init(|| setting("OLDWOLF_CORE2_RECORDERS", 3)),
    }
}

/// Batches beside the main queue since a test looked.
#[cfg(test)]
static ASIDE_EVER: AtomicU64 = AtomicU64::new(0);

/// Threads there may be when some of them wait for a pipeline.
const MAX_RECORDERS: usize = 16;

/// Commands of one segment, without barriers and stores. Shorter segments record on more
/// threads at once, longer ones repeat less descriptor work.
fn segment_work() -> usize {
    #[cfg(test)]
    if let Some(work) = tests::segment_work() {
        return work;
    }
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| setting("OLDWOLF_CORE2_SEGMENT", 512))
}

/// The lists of one `ExecuteCommandLists`, as one run of commands.
struct Execute {
    lists: Vec<Arc<RecordedList>>,
    /// Index of the first command of each list.
    starts: Vec<usize>,
    len: usize,
    /// How often the title had presented when it gave them.
    title_frame: u64,
    /// Whoever records the first of it looks at the slots no command names.
    far: std::sync::Once,
    given: Instant,
}

impl Execute {
    fn new(lists: Vec<Arc<RecordedList>>, title_frame: u64) -> Self {
        let mut len = 0;
        let starts = lists
            .iter()
            .map(|list| {
                let start = len;
                len += list.len();
                start
            })
            .collect();
        Self { lists, starts, len, title_frame, far: std::sync::Once::new(), given: Instant::now() }
    }

    fn command(&self, at: usize) -> &Command {
        let list = self.starts.partition_point(|&start| start <= at) - 1;
        &self.lists[list][at - self.starts[list]]
    }

    fn list_and_command(&self, at: usize) -> (&RecordedList, &Command) {
        let list = self.starts.partition_point(|&start| start <= at) - 1;
        let rec = &*self.lists[list];
        (rec, &rec[at - self.starts[list]])
    }
}

/// A stretch of an execute for one recorder.
struct Job {
    id: u64,
    lane: usize,
    /// The title made the queue for compute.
    compute: bool,
    execute: Arc<Execute>,
    range: Range<usize>,
    cut: &'static str,
    made: Instant,
}

/// Something a title queue does, in its order.
enum Step {
    /// Commands; the segments come from a recorder.
    Record,
    WaitValue { address: u64, comparison: u32, reference: u64, wide: bool },
    WaitFence(Ref<Fence>, u64),
    Signal(Ref<Fence>, u64),
    Present { source: Ref<Resource>, over: Option<Ref<Resource>>, hwnd: usize, token: u64 },
    /// Page binds of the GPU, kept in `core_memory` under this number.
    Pages(u64),
}

/// A command buffer with what belongs to it. The pool is the slot's own, so
/// threads never share one.
struct Slot {
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    timestamps: vk::QueryPool,
    staging: Option<indirect_guard::LocalStaging>,
    /// For the queue beside the main one.
    aside: bool,
}

/// Command buffers of the submit thread for one batch.
struct Pad {
    pool: vk::CommandPool,
    cmds: Vec<vk::CommandBuffer>,
    used: usize,
}

#[derive(Default)]
struct Jobs {
    queue: VecDeque<Job>,
    /// Recorders at work, without those that wait for a pipeline.
    active: usize,
    idle: usize,
    threads: Vec<JoinHandle<()>>,
}

/// Recordings that may still use a descriptor or view: a ticket is open from
/// the first look at the tables until the GPU is done with the segment.
#[derive(Default)]
struct Tickets {
    next: u64,
    open: BTreeSet<u64>,
}

/// Counters since start; the log line shows what changed.
#[derive(Default)]
struct Stats {
    groups: AtomicU64,
    batches: AtomicU64,
    segments: AtomicU64,
    commands: AtomicU64,
    refreshed: AtomicU64,
    decoded: AtomicU64,
    settled: AtomicU64,
    synced: AtomicU64,
    lazy: AtomicU64,
    births: AtomicU64,
    stores: AtomicU64,
    /// Stores the GPU could not do, and drains for them or for copies.
    host_memory: AtomicU64,
    drains: AtomicU64,
    drain_ns: AtomicU64,
    /// Submit thread at work.
    order_ns: AtomicU64,
    submit_ns: AtomicU64,
    record_ns: AtomicU64,
    record_longest_ns: AtomicU64,
    /// `SIDE_QUEUE`: time and batches of the queue beside the main one, and
    /// batches of the main one that wait for it.
    aside_ns: AtomicU64,
    aside: AtomicU64,
    behind_aside: AtomicU64,
    /// The queue had nothing to do between two segments.
    gpu_idle_ns: AtomicU64,
    gpu_ns: AtomicU64,
    /// Time a lane's head stood at an unmet wait or at a recorder.
    gate_ns: AtomicU64,
    late_waits: AtomicU64,
    /// Full barriers for the title's own.
    syncs: AtomicU64,
    /// Frames the title has presented and the GPU has finished, and the most
    /// that were between the two since the last report.
    presents: AtomicU64,
    frames_done: AtomicU64,
    title_lead: AtomicU64,
    /// Copies of an image into title memory, those of them a texture is made
    /// from, and the same of shaders (counted with `CORE2_SHADER_FEEDS`).
    readbacks: AtomicU64,
    readback_feeds: AtomicU64,
    shader_feeds: AtomicU64,
    parts: [AtomicU64; PARTS.len()],
    /// What each queue of the title has had the GPU do since the last report.
    queues: Mutex<Vec<QueueShare>>,
}

/// All queues of the title run on one queue of the card. What those without a
/// draw take there is the most that a second one could do beside the draws.
struct QueueShare {
    lane: usize,
    gpu_ns: u64,
    segments: u64,
    draws: u64,
    dispatches: u64,
}

impl Stats {
    fn queue(&self, segment: &Segment, gpu_ns: u64) {
        let mut queues = lock(&self.queues);
        let at = queues.iter().position(|share| share.lane == segment.lane).unwrap_or_else(|| {
            queues.push(QueueShare { lane: segment.lane, gpu_ns: 0, segments: 0, draws: 0, dispatches: 0 });
            queues.len() - 1
        });
        let share = &mut queues[at];
        share.gpu_ns += gpu_ns;
        share.segments += 1;
        share.draws += segment.draws as u64;
        share.dispatches += segment.dispatches as u64;
    }
}

/// Where time goes, printed as the second report line. The first ones are the
/// submit thread at work and add up to `order_ms`, less what is not listed.
#[derive(Clone, Copy)]
enum Part {
    Take,
    Look,
    Place,
    Mappings,
    Lazy,
    Refresh,
    Marks,
    Book,
    Births,
    Descriptors,
    Usage,
    Submit,
    /// On the window, which is not in `order_ms`.
    Present,
    /// Processor time of the submit thread, against the time above.
    OrderCpu,
    /// Rounds of the submit thread, in place of nanoseconds a million each.
    Rounds,
    /// From a recorder's hand-over of a segment to its place in the queue.
    Queued,
    /// A lane's head: no segment yet, a memory wait, a fence wait.
    GateRecord,
    GateValue,
    GateFence,
    /// A job until a recorder takes it, and the recorder with it.
    JobWait,
    JobRun,
    /// Publishing the descriptors the title wrote.
    Settle,
    /// The retire thread behind the GPU.
    Retire,
    /// With `CORE2_REUSE_COUNT`, of `record_ms`: descriptors at known places,
    /// those in tables a program indexes itself, the tracking of the memory
    /// both name, and the commands themselves.
    Known,
    Indexed,
    Track,
    Body,
    /// And the processor time of all recorders.
    RecordCpu,
    /// Of `order_ms`: until the submit thread has the descriptor tables to
    /// itself, which recorders hold for a whole segment.
    OrderTables,
}

const PARTS: [&str; 29] = [
    "take", "look", "place", "mappings", "lazy", "refresh", "marks", "book", "births", "descriptors", "usage",
    "submit", "present", "cpu", "rounds", "| queued", "gate_record", "gate_value", "gate_fence", "job_wait", "job_run", "settle",
    "retire", "| known", "indexed", "track", "body", "record_cpu", "| order_tables",
];

impl Stats {
    fn part(&self, part: Part, elapsed: Duration) {
        add(&self.parts[part as usize], elapsed);
    }

    /// Counts the time since `from` and starts anew.
    fn lap(&self, part: Part, from: &mut Instant) {
        let now = Instant::now();
        self.part(part, now - *from);
        *from = now;
    }

    /// The same if `from` is there, which it is to be counted.
    fn lap_if(&self, part: Part, from: &mut Option<Instant>) {
        if let Some(from) = from {
            self.lap(part, from);
        }
    }

    fn recorded(&self, elapsed: Duration) {
        let ns = elapsed.as_nanos() as u64;
        self.record_ns.fetch_add(ns, Ordering::Relaxed);
        self.record_longest_ns.fetch_max(ns, Ordering::Relaxed);
    }
}

/// The order and the news of the GPU go ahead of the work they release: on
/// a machine with fewer cores than the console the title's own threads keep
/// all of them busy. `OLDWOLF_CORE2_PRIORITY=0`: as any other thread.
fn go_first() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST};
    if std::env::var_os("OLDWOLF_CORE2_PRIORITY").is_some_and(|v| v == "0") {
        return;
    }
    // SAFETY: the calling thread's own setting.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) };
}

/// Where a thread of ours that works for the title stands among the title's own:
/// ahead of all (1, `CORE2_RECORD_FIRST`, recorders only), with most (0), with
/// its small jobs (-1) or behind them (-2, both `TITLE_FIRST`). The order and
/// the news of the GPU stay ahead of all that.
#[derive(Default)]
struct Standing(i32);

fn standing_priority(recorder: bool, record_first: bool, title_first: i64, priority_safe: bool) -> i32 {
    if recorder && record_first {
        1
    } else if !recorder && priority_safe {
        0
    } else {
        -(title_first.clamp(0, 2) as i32)
    }
}

impl Standing {
    /// Follows the switches; the calling thread's own setting.
    fn follow(&mut self, recorder: bool) {
        let wanted = standing_priority(
            recorder,
            crate::live::on(crate::live::Id::Core2RecordFirst),
            crate::live::int(crate::live::Id::TitleFirst),
            crate::live::on(crate::live::Id::PrioritySafe),
        );
        if wanted != self.0 {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
            // SAFETY: the calling thread's own setting, from lowest to above normal.
            unsafe { SetThreadPriority(GetCurrentThread(), wanted) };
            self.0 = wanted;
        }
    }
}

/// Processor time of the calling thread.
fn processor_time() -> Duration {
    use windows_sys::Win32::{
        Foundation::FILETIME,
        System::Threading::{GetCurrentThread, GetThreadTimes},
    };
    let none = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut made, mut gone, mut kernel, mut user) = (none, none, none, none);
    // SAFETY: four places for the answer, for the calling thread.
    let ok = unsafe { GetThreadTimes(GetCurrentThread(), &mut made, &mut gone, &mut kernel, &mut user) };
    if ok == 0 {
        return Duration::ZERO;
    }
    let ticks = |t: FILETIME| u64::from(t.dwHighDateTime) << 32 | u64::from(t.dwLowDateTime);
    Duration::from_nanos((ticks(kernel) + ticks(user)) * 100)
}

fn add(slot: &AtomicU64, elapsed: Duration) {
    slot.fetch_add(elapsed.as_nanos() as u64, Ordering::Relaxed);
}

/// Textures on the screen go before those made ahead (`CORE2_SEEN_FIRST`).
fn seen_first() -> bool {
    crate::live::on(crate::live::Id::Core2SeenFirst)
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

struct Shared {
    device: usize,
    gpu: Arc<Gpu>,
    records: bindless::Shared,
    /// Timeline: the number of the last finished batch.
    done: vk::Semaphore,
    /// The same for the queue beside the main one (`SIDE_QUEUE`); the numbers
    /// are of the one count.
    done_aside: vk::Semaphore,
    pace: pace::Pace,
    submitted: AtomicU64,
    /// Batches whose retirement is complete, CPU part included.
    retired: AtomicU64,
    /// Since when the card is through with all it got.
    dry_since: Mutex<Option<Instant>>,
    jobs: Mutex<Jobs>,
    work: Condvar,
    mail: Mutex<VecDeque<Mail>>,
    mailed: Condvar,
    batches: Mutex<(VecDeque<order::Batch>, bool)>,
    batched: Condvar,
    slots: Mutex<Vec<Slot>>,
    slots_aside: Mutex<Vec<Slot>>,
    /// Slots of batches the GPU never finished.
    lost: Mutex<Vec<Slot>>,
    pads: Mutex<Vec<Pad>>,
    copy_times: Mutex<Vec<vk::QueryPool>>,
    slots_made: AtomicUsize,
    tickets: Mutex<Tickets>,
    /// When memory was last given back because it was full, and how much.
    given: Mutex<Option<(Instant, u64)>>,
    arenas: Arc<RecordArenaPool>,
    copy_staging: Mutex<Vec<Arc<Buffer>>>,
    depth_scratch: OnceLock<Result<Arc<Buffer>>>,
    /// Sampled views that need an image, found by the shaders' use bits.
    lazy: Mutex<VecDeque<Arc<descriptors::View>>>,
    /// Of those the ones on the screen, with `CORE2_SEEN_FIRST`: they pass all
    /// that are only made ahead.
    seen: Mutex<VecDeque<Arc<descriptors::View>>>,
    /// Those whose images are made on a thread of their own.
    ahead: ahead::Ahead,
    /// What they show until their images are there.
    tails: super::tails::Tails,
    renew: refresh::Renew,
    /// New bytes in the memory of textures, and who has not got them yet.
    heard: Mutex<written::Heard>,
    /// Slots shaders reach that no command names.
    far: far::Far,
    /// Copies recorded beside the submit thread.
    ready: copies::Ready,
    /// The first step of each queue, kept for recorders that wait for it.
    heads: Mutex<Vec<(usize, u64)>>,
    usage_in_flight: Arc<AtomicBool>,
    frame: AtomicU64,
    streak: AtomicU64,
    metrics: CoreMetrics,
    stats: Stats,
    stop: AtomicBool,
    #[cfg(test)]
    flags: tests::Flags,
}

impl Shared {
    fn owner(&self) -> &Device {
        // SAFETY: `Device::drop` joins every thread of the core before any
        // field of the device goes away.
        unsafe { &*(self.device as *const Device) }
    }

    fn stopping(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    fn send(&self, mail: impl IntoIterator<Item = Mail>) {
        lock(&self.mail).extend(mail);
        self.mailed.notify_one();
    }

    /// Runs `wait` with this recorder's turn given away, so that a pipeline
    /// being compiled holds up its own lane only.
    fn blocking(self: &Arc<Self>, wait: impl FnOnce()) {
        {
            let mut jobs = lock(&self.jobs);
            jobs.active -= 1;
            if !jobs.queue.is_empty() && jobs.idle == 0 && jobs.threads.len() < MAX_RECORDERS {
                self.spawn_recorder(&mut jobs);
            }
        }
        self.work.notify_one();
        wait();
        lock(&self.jobs).active += 1;
    }

    /// Until step `id` is the first of its queue. Not for ever: with every
    /// recorder in here nobody would record what the first one waits for.
    fn wait_for_turn(&self, lane: usize, id: u64) {
        let until = Instant::now() + Duration::from_secs(3);
        while Instant::now() < until && !self.stopping() {
            if lock(&self.heads).iter().any(|&(at, first)| at == lane && first >= id) {
                return;
            }
            std::thread::sleep(Duration::from_micros(100));
        }
    }

    fn spawn_recorder(self: &Arc<Self>, jobs: &mut Jobs) {
        let shared = self.clone();
        let handle = std::thread::Builder::new()
            .name(format!("oldwolf-record-{}", jobs.threads.len()))
            .spawn(move || {
                #[cfg(test)]
                shared.flags.enter();
                record_loop(&shared);
            });
        match handle {
            Ok(handle) => jobs.threads.push(handle),
            Err(error) => eprintln!("oldwolf core2 recorder thread failed | {error}"),
        }
    }

    fn wait_any_retire(&self, at_most: Duration) {
        let before = self.retired.load(Ordering::Acquire);
        let until = Instant::now() + at_most;
        while self.retired.load(Ordering::Acquire) == before && Instant::now() < until && !self.stopping() {
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Drops all idle pooled buffers (arenas, copy staging, copy cache, upload
    /// arenas, list spares, decoded mesh cache, and empty Vulkan pool blocks).
    pub(super) fn reclaim_spare_buffers(&self) -> u64 {
        let mut freed = 0u64;
        freed = freed.saturating_add(self.arenas.trim_all());
        freed = freed.saturating_add(super::core_threads::trim_copy_staging(
            &self.copy_staging,
            0,
            &self.gpu,
        ));
        freed = freed.saturating_add(crate::copy_backing::reclaim_all_idle_buffers());
        freed = freed.saturating_add(super::reclaim_spare_host_buffers());
        freed = freed.saturating_add(super::mesh::evict_all_idle(self.owner()));
        self.gpu.trim_memory_blocks();
        freed
    }

    /// Runs one staged memory reclaim step from a recorder thread.
    /// `SpareBuffers` and `LoadsKept` run immediately; GPU-synchronized stages
    /// (`RestingTargets`, `HotBlocks`, `TextureMips`) run on the order thread
    /// with a bounded 2 s wait so they never deadlock or freeze.
    ///
    /// `failed` is when the memory was refused. When the card is full several
    /// recorders come here at once: what one of them got back since then is for
    /// all of them, and they try again before anything more goes.
    pub(super) fn reclaim_memory_stage(&self, stage: crate::copy_backing::ReclaimStage, failed: Instant) -> u64 {
        use crate::copy_backing::ReclaimStage;
        if let Some(bytes) = self.given_since(failed) {
            return bytes;
        }
        match stage {
            ReclaimStage::SpareBuffers => self.note_given(self.reclaim_spare_buffers()),
            ReclaimStage::LoadsKept => self.note_given(victory_hle::modules::kept::reclaim_all()),
            ReclaimStage::RestingTargets | ReclaimStage::HotBlocks | ReclaimStage::TextureMips => {
                const WAIT_LIMIT: Duration = Duration::from_secs(2);
                if on_order_thread() || self.stopping() || self.owner().removed.load(Ordering::Acquire) {
                    return 0;
                }
                let done = Arc::new((Mutex::new(None), Condvar::new()));
                self.send([Mail::ReclaimMemory { stage, failed, done: done.clone() }]);
                let started = Instant::now();
                let (mtx, cv) = &*done;
                let mut guard = mtx.lock().unwrap_or_else(|e| e.into_inner());
                while guard.is_none() {
                    if self.stopping() || self.owner().removed.load(Ordering::Acquire) {
                        return 0;
                    }
                    if started.elapsed() >= WAIT_LIMIT {
                        return 0;
                    }
                    let (next, _) = cv
                        .wait_timeout(guard, Duration::from_millis(25))
                        .unwrap_or_else(|e| e.into_inner());
                    guard = next;
                }
                guard.unwrap_or(0)
            }
        }
    }

    fn given_since(&self, failed: Instant) -> Option<u64> {
        lock(&self.given).filter(|&(at, _)| at > failed).map(|(_, bytes)| bytes)
    }

    fn note_given(&self, bytes: u64) -> u64 {
        if bytes != 0 {
            *lock(&self.given) = Some((Instant::now(), bytes));
        }
        bytes
    }

    fn open_ticket(&self) -> u64 {
        let mut tickets = lock(&self.tickets);
        tickets.next += 1;
        let ticket = tickets.next;
        tickets.open.insert(ticket);
        ticket
    }

    fn close_ticket(&self, ticket: u64) {
        lock(&self.tickets).open.remove(&ticket);
    }

    /// The first ticket that will be given out from now on, and the oldest
    /// one still open.
    fn ticket_marks(&self) -> (u64, u64) {
        let tickets = lock(&self.tickets);
        (tickets.next + 1, tickets.open.first().copied().unwrap_or(u64::MAX))
    }

    fn take_slot(&self, aside: bool) -> Result<Slot> {
        if let Some(slot) = lock(if aside { &self.slots_aside } else { &self.slots }).pop() {
            return Ok(slot);
        }
        let made = self.slots_made.fetch_add(1, Ordering::Relaxed) + 1;
        if made >= 256 && made.is_power_of_two() {
            eprintln!("oldwolf core2 command slots | {made} alive");
        }
        let d = &self.gpu.device;
        unsafe {
            let family = self.gpu.lanes.filter(|_| aside).map_or(self.gpu.family, |(_, family)| family);
            let (pool, cmd) = self.command_pool(family)?;
            let timestamps = d
                .create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(super::first_title_time() + super::TITLE_TIMES as u32),
                    None,
                )
                .context("segment query pool")?;
            Ok(Slot { pool, cmd, timestamps, staging: None, aside })
        }
    }

    unsafe fn command_pool(&self, family: u32) -> Result<(vk::CommandPool, vk::CommandBuffer)> {
        let d = &self.gpu.device;
        unsafe {
            let pool = d
                .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family), None)
                .context("core2 command pool")?;
            let cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1),
            )?[0];
            Ok((pool, cmd))
        }
    }

    fn give_slot(&self, mut slot: Slot) {
        if let Some(pair) = &mut slot.staging {
            pair.retired();
        }
        lock(if slot.aside { &self.slots_aside } else { &self.slots }).push(slot);
    }

    // A live toggle must also reach slots last used at a loading peak. Only
    // free lists are eligible. Drop outside the locks, never touch lost work.
    fn release_old_staging(&self, compact: bool) {
        let mut discarded = Vec::new();
        for pool in [&self.slots, &self.slots_aside] {
            for slot in lock(pool).iter_mut() {
                if slot.staging.as_ref().is_some_and(|pair| pair.compact != compact) {
                    discarded.push(slot.staging.take());
                }
            }
        }
    }

    fn take_pad(&self) -> Result<Pad> {
        let d = &self.gpu.device;
        if let Some(mut pad) = lock(&self.pads).pop() {
            unsafe { d.reset_command_pool(pad.pool, vk::CommandPoolResetFlags::empty()) }?;
            pad.used = 0;
            return Ok(pad);
        }
        let (pool, cmd) = unsafe { self.command_pool(self.gpu.family) }?;
        Ok(Pad { pool, cmds: vec![cmd], used: 0 })
    }
}

impl Pad {
    /// A command buffer to record into.
    fn next(&mut self, d: &ash::Device) -> Result<vk::CommandBuffer> {
        if self.used == self.cmds.len() {
            let more = unsafe {
                d.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(4),
                )
            }?;
            self.cmds.extend(more);
        }
        self.used += 1;
        Ok(self.cmds[self.used - 1])
    }

    /// The same, open.
    fn open(&mut self, d: &ash::Device) -> Result<vk::CommandBuffer> {
        let cmd = self.next(d)?;
        let once = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe { d.begin_command_buffer(cmd, &once) }?;
        Ok(cmd)
    }
}

pub(super) struct Core {
    shared: Arc<Shared>,
    next_step: Mutex<u64>,
    threads: Mutex<Vec<JoinHandle<()>>>,
}

impl Core {
    pub(super) fn new(device: &Device) -> Result<Arc<Self>> {
        let gpu = device.gpu.clone();
        let records = lock(&device.native_queue).native.clone();
        let mut kind = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let mut timeline = || {
            unsafe { gpu.device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut kind), None) }
                .context("core2 timeline")
        };
        let (done, done_aside) = (timeline()?, timeline()?);
        #[cfg(test)]
        lock(&tests::TIMELINES).push((gpu.device.clone(), [done, done_aside]));
        let shared = Arc::new(Shared {
            device: device as *const Device as usize,
            records,
            done,
            done_aside,
            pace: pace::Pace::default(),
            submitted: AtomicU64::new(0),
            retired: AtomicU64::new(0),
            dry_since: Mutex::default(),
            jobs: Mutex::default(),
            work: Condvar::new(),
            mail: Mutex::default(),
            mailed: Condvar::new(),
            batches: Mutex::default(),
            batched: Condvar::new(),
            slots: Mutex::default(),
            slots_aside: Mutex::default(),
            lost: Mutex::default(),
            pads: Mutex::default(),
            copy_times: Mutex::default(),
            slots_made: AtomicUsize::new(0),
            tickets: Mutex::default(),
            given: Mutex::default(),
            arenas: Arc::new(RecordArenaPool::new(gpu.clone())),
            copy_staging: Mutex::default(),
            depth_scratch: OnceLock::new(),
            lazy: Mutex::default(),
            seen: Mutex::default(),
            ahead: ahead::Ahead::default(),
            tails: super::tails::Tails::default(),
            renew: refresh::Renew::default(),
            heard: Mutex::default(),
            far: far::Far::default(),
            ready: copies::Ready::default(),
            heads: Mutex::default(),
            usage_in_flight: Arc::default(),
            frame: AtomicU64::new(1),
            streak: AtomicU64::new(0),
            metrics: CoreMetrics::default(),
            stats: Stats::default(),
            stop: AtomicBool::new(false),
            #[cfg(test)]
            flags: tests::Flags::here(),
            gpu,
        });
        let spawn = |name: &str, run: fn(&Arc<Shared>)| {
            let shared = shared.clone();
            std::thread::Builder::new()
                .name(name.into())
                .spawn(move || {
                    #[cfg(test)]
                    shared.flags.enter();
                    run(&shared);
                })
                .with_context(|| format!("spawn {name}"))
        };
        let threads = vec![
            spawn("oldwolf-images", ahead::run)?,
            spawn("oldwolf-copies", copies::run)?,
            spawn("oldwolf-order", order::run)?,
            spawn("oldwolf-retire", retire::run)?,
        ];
        {
            let mut jobs = lock(&shared.jobs);
            for _ in 0..recorders() {
                shared.spawn_recorder(&mut jobs);
            }
        }
        still::watch(&shared);
        println!(
            "oldwolf core2 | recorders={} segment={} | one order, title stores on the GPU",
            recorders(),
            segment_work()
        );
        Ok(Arc::new(Self { shared, next_step: Mutex::new(0), threads: Mutex::new(threads) }))
    }

    /// Takes one call on a title queue. Calls on one queue come in order.
    pub(super) fn schedule(&self, lane: &Arc<Lane>, work: Work) -> HResult {
        if self.shared.stopping() {
            return DEVICE_REMOVED;
        }
        let compute = lane.2.load(Ordering::Relaxed);
        let lane = Arc::as_ptr(lane).addr();
        let mut steps: Vec<(Step, Option<(Arc<Execute>, Range<usize>, &'static str)>)> = Vec::new();
        match work {
            Work::Wait(fence, value) => steps.push((Step::WaitFence(fence, value), None)),
            Work::Signal(fence, value) => {
                fence.note_queue_signal(lane, value);
                steps.push((Step::Signal(fence, value), None));
            }
            Work::Present { source, over, hwnd, token } => {
                let s = &self.shared.stats;
                let presents = s.presents.fetch_add(1, Ordering::Relaxed) + 1;
                reuse::begin(presents);
                s.title_lead.fetch_max(presents - s.frames_done.load(Ordering::Relaxed), Ordering::Relaxed);
                steps.push((Step::Present { source, over, hwnd, token }, None));
            }
            Work::Pages(id) => steps.push((Step::Pages(id), None)),
            Work::Execute(lists) => {
                if labels::enabled() {
                    for &(address, _, value, _) in lists.iter().flat_map(|list| &list.labels) {
                        labels::note_executed(address, value);
                    }
                }
                let title_frame = self.shared.stats.presents.load(Ordering::Relaxed);
                reuse::executed(title_frame, &lists);
                let execute = Arc::new(Execute::new(lists, title_frame));
                let mut send = |step| {
                    steps.push(match step {
                        Piece::Commands(range, cut) => (Step::Record, Some((execute.clone(), range, cut))),
                        Piece::Wait(wait) => (wait, None),
                    });
                };
                if !compute && pace::enabled() && recorders() > 1 {
                    let mut plan = pace::Plan::new(self.shared.depth());
                    split(&execute, segment_work(), |step| {
                        plan.refine(&execute, step, &self.shared.pace, &mut send);
                    });
                } else {
                    split(&execute, segment_work(), send);
                }
            }
            Work::Continue { .. } | Work::Pipeline { .. } | Work::Resume { .. } => {}
        }
        if steps.is_empty() {
            return com::OK;
        }
        let mut jobs = Vec::new();
        {
            // The numbers of all queues follow the order of the title's
            // calls; the submit thread prefers the oldest step it can take.
            let mut next = lock(&self.next_step);
            let mail: Vec<_> = steps
                .into_iter()
                .map(|(step, job)| {
                    *next += 1;
                    if let Some((execute, range, cut)) = job {
                        jobs.push(Job { id: *next, lane, compute, execute, range, cut, made: Instant::now() });
                    }
                    Mail::Step { lane, id: *next, step }
                })
                .collect();
            self.shared.send(mail);
            if !jobs.is_empty() {
                lock(&self.shared.jobs).queue.extend(jobs);
                self.shared.work.notify_all();
            }
        }
        com::OK
    }

    /// Title memory or a fence may have changed.
    pub(super) fn poke(&self) {
        self.shared.send([Mail::Look]);
    }

    /// Synchronously drains in-flight GPU work on the order thread and destroys
    /// all render targets already released by the title (bounded at 2 s).
    pub(super) fn reclaim_targets(&self, why: &'static str) -> (u64, u64) {
        const RECLAIM_WAIT_LIMIT: Duration = Duration::from_secs(2);
        if on_order_thread() || self.shared.stopping() || self.shared.owner().removed.load(Ordering::Acquire) {
            return (0, 0);
        }
        let done = Arc::new((Mutex::new(None), Condvar::new()));
        self.shared.send([Mail::ReclaimTargets { why, done: done.clone() }]);
        let started = Instant::now();
        let (lock, cv) = &*done;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        while guard.is_none() {
            if self.shared.stopping() || self.shared.owner().removed.load(Ordering::Acquire) {
                return (0, 0);
            }
            if started.elapsed() >= RECLAIM_WAIT_LIMIT {
                eprintln!(
                    "oldwolf live rescale | reclaim wait timed out after {} s ({why}), continuing",
                    RECLAIM_WAIT_LIMIT.as_secs()
                );
                return (0, 0);
            }
            let (next, _) = cv.wait_timeout(guard, Duration::from_millis(50)).unwrap_or_else(|e| e.into_inner());
            guard = next;
        }
        guard.unwrap_or((0, 0))
    }

    pub(super) fn shutdown(&self) {
        let shared = &self.shared;
        if shared.stop.swap(true, Ordering::AcqRel) {
            return;
        }
        shared.arenas.shutdown();
        let recorders = {
            let mut jobs = lock(&shared.jobs);
            jobs.queue.clear();
            std::mem::take(&mut jobs.threads)
        };
        shared.work.notify_all();
        for thread in recorders {
            let _ = thread.join();
        }
        shared.send([Mail::Look]);
        {
            let mut threads = lock(&self.threads);
            let retire = threads.pop();
            let order = threads.pop();
            shared.ahead.wake();
            for images in threads.drain(..) {
                let _ = images.join();
            }
            if let Some(order) = order {
                let _ = order.join();
            }
            lock(&shared.batches).1 = true;
            shared.batched.notify_all();
            if let Some(retire) = retire {
                let _ = retire.join();
            }
        }
        if let Ok(mut native) = shared.owner().native_queue.try_lock() {
            shared.metrics.flush_into_native_queue(&mut native);
        }
        let d = &shared.gpu.device;
        unsafe {
            {
                let _submit = crate::guest::core_memory::queue_idle_lock();
                let _ = d.queue_wait_idle(shared.gpu.queue);
                if let Some((queue, _)) = shared.gpu.lanes {
                    let _ = d.queue_wait_idle(queue);
                }
            }
            crate::guest::core_memory::aside_ends(&shared.gpu);
            lock(&shared.mail).clear();
            let slots = [&shared.slots, &shared.slots_aside, &shared.lost].map(|slots| std::mem::take(&mut *lock(slots)));
            for slot in slots.into_iter().flatten() {
                d.destroy_query_pool(slot.timestamps, None);
                d.destroy_command_pool(slot.pool, None);
            }
            for pad in lock(&shared.pads).drain(..) {
                d.destroy_command_pool(pad.pool, None);
            }
            for times in lock(&shared.copy_times).drain(..) {
                d.destroy_query_pool(times, None);
            }
            #[cfg(test)]
            lock(&tests::TIMELINES).retain(|(_, of)| of[0] != shared.done);
            d.destroy_semaphore(shared.done, None);
            d.destroy_semaphore(shared.done_aside, None);
        }
        shared.gpu.births.retired(&shared.gpu, u64::MAX);
        shared.arenas.trim_all();
        lock(&shared.copy_staging).clear();
    }
}

enum Piece {
    Commands(Range<usize>, &'static str),
    Wait(Step),
}

/// Cuts an execute where the queue may have to stop (a wait that its own
/// stores do not meet), and into lengths that several recorders can share.
fn split(execute: &Execute, limit: usize, mut out: impl FnMut(Piece)) {
    let mut start = 0;
    let mut work = 0;
    // Values stored since `start`, the newest last.
    let mut stored: Vec<(u64, usize, u64)> = Vec::new();
    for at in 0..execute.len {
        match *execute.command(at) {
            Command::WaitValue { address, comparison, reference, wide } => {
                if address != 0 {
                    marks::waited(address);
                }
                let bytes = if wide { 8 } else { 4 };
                let own = stored
                    .iter()
                    .rfind(|&&(to, len, _)| to < address + bytes && address < to + len as u64)
                    .is_some_and(|&(to, len, value)| {
                        to == address
                            && len as u64 >= bytes
                            && Command::wait_value_matches(value, comparison, reference, wide)
                    });
                if !own {
                    if at > start {
                        out(Piece::Commands(start..at, "wait"));
                    }
                    if address != 0 {
                        out(Piece::Wait(Step::WaitValue { address, comparison, reference, wide }));
                    }
                    start = at + 1;
                    work = 0;
                    stored.clear();
                }
            }
            Command::Write { address, value: Written::Value(value), bytes, .. } => stored.push((address, bytes, value)),
            // Unknown until the GPU ran it.
            Command::Write { address, bytes, .. } => stored.retain(|&(to, len, _)| {
                to >= address + bytes as u64 || address >= to + len as u64
            }),
            Command::CopyMemory { dst, bytes, .. } => stored.retain(|&(to, len, _)| {
                to >= dst + bytes as u64 || dst >= to + len as u64
            }),
            Command::PipelineSync(_) => {}
            _ => work += 1,
        }
        // Between two draws a cut costs a render pass; look a little further
        // for a better place.
        let draws = matches!(execute.command(at), Command::NativeDraw(_) | Command::DeferredDraw(_) | Command::Draw(_));
        let drawing = draws && at + 1 < execute.len
            && matches!(execute.command(at + 1), Command::NativeDraw(_) | Command::DeferredDraw(_) | Command::Draw(_));
        if work >= limit && !drawing || work >= limit * 2 {
            out(Piece::Commands(start..at + 1, "length"));
            start = at + 1;
            work = 0;
            stored.clear();
        }
    }
    if start < execute.len {
        out(Piece::Commands(start..execute.len, "execute_end"));
    }
}

fn record_loop(shared: &Arc<Shared>) {
    let mut recorder = record::Recorder::new(shared);
    let mut processor: Option<Duration> = None;
    let mut standing = Standing::default();
    loop {
        let job = {
            let mut jobs = lock(&shared.jobs);
            loop {
                if shared.stopping() {
                    return;
                }
                let all = recorders();
                let limit = if !jobs.queue.is_empty() && pace::enabled() {
                    shared.depth().workers(all)
                } else {
                    all
                };
                if jobs.active < limit && let Some(job) = jobs.queue.pop_front() {
                    if limit < all {
                        shared.pace.shared_jobs.fetch_add(1, Ordering::Relaxed);
                    }
                    jobs.active += 1;
                    // More of them were asked for since the start.
                    if jobs.active < recorders()
                        && !jobs.queue.is_empty()
                        && jobs.idle == 0
                        && jobs.threads.len() < MAX_RECORDERS
                    {
                        shared.spawn_recorder(&mut jobs);
                    }
                    break job;
                }
                jobs.idle += 1;
                jobs = shared.work.wait(jobs).unwrap_or_else(|e| e.into_inner());
                jobs.idle -= 1;
            }
        };
        let owner = shared.owner();
        let taken = Instant::now();
        standing.follow(true);
        shared.stats.part(Part::JobWait, taken - job.made);
        if !owner.removed.load(Ordering::Acquire) {
            if crate::live::on(crate::live::Id::Core2RecordLate) {
                shared.blocking(|| shared.wait_for_turn(job.lane, job.id));
            }
            let result = recorder.run(job.lane, job.compute, &job.execute, job.range.clone(), job.cut, |segment: Box<Segment>| {
                shared.send([Mail::Segment { lane: job.lane, id: job.id, segment, sent: Instant::now() }]);
            });
            if let Err(error) = result {
                if !crate::image_memory::scratch_budget() || !crate::copy_backing::allocation_error(&error) {
                    owner.removed.store(true, Ordering::Release);
                }
                eprintln!(
                    "oldwolf core2 record failed | lane={:#x} commands={:?} {error:#}",
                    job.lane, job.range
                );
            }
        }
        shared.stats.part(Part::JobRun, taken.elapsed());
        let spent = reuse::on().then(processor_time);
        if let Some((spent, before)) = spent.zip(processor) {
            shared.stats.part(Part::RecordCpu, spent.saturating_sub(before));
        }
        processor = spent;
        shared.send([Mail::Recorded { lane: job.lane, id: job.id }]);
        lock(&shared.jobs).active -= 1;
        shared.work.notify_one();
    }
}

/// Once per second of frames: what the core did, and the counters that stay
/// at zero while the rules hold.
fn report(shared: &Shared, frame: u64) {
    static LAST: Mutex<Option<(Instant, u64, Vec<u64>)>> = Mutex::new(None);
    static EVERY: OnceLock<f64> = OnceLock::new();
    let every = *EVERY.get_or_init(|| {
        std::env::var("OLDWOLF_CORE2_LOG_S").ok().and_then(|v| v.parse().ok()).unwrap_or(2.0)
    });
    if every <= 0.0 {
        return;
    }
    let s = &shared.stats;
    let mut last = lock(&LAST);
    let read = |slot: &AtomicU64| slot.load(Ordering::Relaxed);
    let mut now = vec![
        read(&s.groups), read(&s.batches), read(&s.segments), read(&s.commands), read(&s.refreshed),
        read(&s.lazy), read(&s.births), read(&s.stores), read(&s.order_ns), read(&s.submit_ns),
        read(&s.record_ns), read(&s.gpu_idle_ns), read(&s.gpu_ns), read(&s.gate_ns), read(&s.drain_ns),
        read(&s.host_memory), read(&s.drains), read(&s.late_waits), read(&s.decoded),
        read(&s.settled), read(&s.synced),
    ];
    now.extend(shared.owner().authored.counts());
    now.push(read(&super::spans::SEARCHED));
    let plain = now.len();
    now.extend(s.parts.iter().map(read));
    let passes = now.len();
    now.push(read(&s.syncs));
    now.extend(graphics::native::pass_stats::counts());
    let lane = now.len();
    now.extend(descriptors::lane_counts());
    let missed = now.len();
    now.extend(super::spans::MISSED.iter().map(read));
    let new = now.len();
    now.extend(super::mesh::CACHE_WORK.iter().chain(&refresh::WORK).chain(&retire::USE_BITS).map(read));
    let textures = now.len();
    now.extend(placed::WAITED.iter().chain(&crate::image::TEXTURES_MADE).chain(&ahead::WORK).map(read));
    now.extend([&placed::MADE_AGAIN, &bindless::TEXTURES_EVICTED, &ahead::USED].map(read));
    now.extend(ahead::MISSED.iter().chain(&refresh::OLD).chain([&placed::WASTED]).map(read));
    let kinds = now.len();
    now.extend(placed::AHEAD_BY.iter().map(read));
    let tails = now.len();
    now.extend(super::tails::WORK.iter().chain(&placed::EMPTY).map(read));
    now.push(read(&crate::image::BORN_AT_ONCE));
    let ramps = now.len();
    now.extend(super::tails::RAMPS.iter().chain(&super::tails::BARE).map(read));
    let out = now.len();
    now.extend(ahead::OUT.iter().map(read));
    let idle = now.len();
    now.extend(order::IDLE.iter().map(read));
    let healed = now.len();
    now.extend(placed::HEALED.iter().map(read));
    let loaded = now.len();
    now.extend(written::WORK.iter().map(read));
    let cold = now.len();
    now.extend(bindless::COLD_WORK.iter().map(read));
    let handed = now.len();
    now.extend(crate::copy_backing::SUBMIT_PARTS.iter().map(read));
    let after_use = now.len();
    now.extend(crate::guest::core_memory::after_use::WORK.iter().map(read));
    let sorted = now.len();
    now.extend(written::SORTED.iter().chain(&written::AT_SEGMENT).map(read));
    let slots_far = now.len();
    now.extend(far::WORK.iter().map(read));
    let copies = now.len();
    now.extend(placed::UPLOAD_PARTS.iter().chain(&crate::guest::core_textures::WATCHED).map(read));
    let aside_copies = now.len();
    now.extend(copies::WORK.iter().map(read));
    let does = now.len();
    now.extend(refresh::DOES.iter().map(read));
    let on_card = now.len();
    now.extend(refresh::ON_CARD.iter().map(read));
    let holds = now.len();
    now.extend(descriptors::hold::WORK[..6].iter().chain([&refresh::HELD_BACK]).map(read));
    let looks = now.len();
    now.extend(super::tails::LOOKS.iter().map(read));
    let Some((at, first, before)) = last.as_ref() else {
        *last = Some((Instant::now(), frame, now));
        return;
    };
    let wall = at.elapsed();
    if wall.as_secs_f64() < every || frame <= *first {
        return;
    }
    let frames = (frame - first) as f64;
    shared.pace.report(frame, frames);
    let per: Vec<f64> = now.iter().zip(before).map(|(a, b)| a.saturating_sub(*b) as f64 / frames).collect();
    let ms = |at: usize| per[at] / 1e6;
    let longest = s.record_longest_ns.swap(0, Ordering::Relaxed) as f64 / 1e6;
    eprintln!(
        "oldwolf core2 per frame | frame={frame} wall_ms={:.1} gpu_ms={:.1} gpu_idle_ms={:.2} submits={:.1} batches={:.1} segments={:.1} commands={:.0} record_ms={:.1} record_longest_ms={longest:.1} order_ms={:.2} submit_ms={:.2} gate_ms={:.1} stores={:.1} refreshed={:.1} lazy={:.1} born={:.1} decoded={:.1} settled={:.0} synced={:.0} tokens={:.0} reused={:.0} expired={:.0} searched={:.0} (made_room={:.0} mapping_changed={:.0} no_span={:.0}) | must be 0: host_stores={} drains={} drain_ms={:.2} late_waits={}",
        wall.as_secs_f64() * 1e3 / frames, ms(12), ms(11), per[0], per[1], per[2], per[3], ms(10), ms(8), ms(9),
        ms(13), per[7], per[4], per[5], per[6], per[18], per[19], per[20], per[21], per[22], per[23],
        per[24], per[missed], per[missed + 1], per[missed + 2],
        now[15] - before[15], now[16] - before[16], ms(14), now[17] - before[17],
    );
    let parts: Vec<String> = PARTS.iter().enumerate().map(|(at, name)| format!("{name}={:.1}", ms(plain + at))).collect();
    eprintln!("oldwolf core2 parts ms | frame={frame} {}", parts.join(" "));
    let (mhz, nominal) = crate::hud::clock::mhz();
    eprintln!("oldwolf cpu clock | frame={frame} mhz={mhz} nominal={nominal}");
    eprintln!(
        "oldwolf submit parts ms per frame | frame={frame} lock={:.2} retired={:.2} binds_planned={:.2} binds_in_driver={:.2} lists={:.2} submit_in_driver={:.2} | binds={:.1} pieces={:.0} submits_over_1_ms={:.2} (bind_in_front={:.2} ms={:.2} into_vram={:.2} batches_not_done={:.1}) | binds_that_wait={:.2} long_behind_them={:.2} | ordered pieces unmapped_late={:.1} behind_last_use={:.2} behind_all={:.2} over_nothing={:.1} over_vram={:.2}",
        ms(handed), ms(handed + 1), ms(handed + 2), ms(handed + 3), ms(handed + 4), ms(handed + 5),
        per[handed + 6], per[handed + 7], per[handed + 8], per[handed + 9], ms(handed + 10), per[handed + 11],
        per[handed + 12] / per[handed + 8].max(f64::MIN_POSITIVE), per[handed + 13], per[handed + 14],
        per[after_use], per[after_use + 1], per[after_use + 2], per[after_use + 3], per[after_use + 4],
    );
    let window = crate::copy_backing::WINDOW_BINDS.each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames);
    eprintln!(
        "oldwolf binds and the window | frame={frame} screen={} | submits behind a waiting bind: first after a present={:.3} long={:.3} others={:.3} long={:.3}",
        crate::wsi::screen_now(), window[0], window[1], window[2], window[3],
    );
    let lists = crate::guest::core_memory::LISTS.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
    let adj = crate::guest::core_memory::LISTS_ADJ.each_ref().map(|n| n.load(Ordering::Relaxed));
    if adj[6] > 0 {
        eprintln!(
            "oldwolf bind lists | frame={frame} lists={:.1} pieces_in_one={:.0} longest={} | adj(n={}): zero_adj={} contig={} noncontig={} diff_sec={} hot={} hole={}",
            lists[0] as f64 / frames, lists[1] as f64 / lists[0].max(1) as f64, lists[2],
            adj[6], adj[0], adj[1], adj[2], adj[3], adj[4], adj[5],
        );
    } else {
        eprintln!(
            "oldwolf bind lists | frame={frame} lists={:.1} pieces_in_one={:.0} longest={}",
            lists[0] as f64 / frames, lists[1] as f64 / lists[0].max(1) as f64, lists[2],
        );
    }
    {
        use crate::guest::core_memory::{after_use::WAITS, bind_clock::TIMED, readers::READ_BY};
        let waits = WAITS.each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames);
        let read = READ_BY.each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames);
        let [timed, ns, longest, pieces, stood, stood_ns] = TIMED[0].each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64);
        eprintln!(
            "oldwolf bind waits | frame={frame} by_reader={} binds that wait for an_exchange={:.2} everything={:.2} other_memory={:.2} taken_away={:.2} | pieces nobody_reads={:.1} a_copy_does={:.1} a_shader_may={:.1} | done: binds={:.2} ms={:.2} longest_ms={:.1} pieces={:.0} | stood_before={:.2} ms={:.2}",
            u8::from(crate::live::on(crate::live::Id::PagesByReader)), waits[0], waits[1], waits[2], waits[3],
            read[0], read[1], read[2], timed / frames, ns / 1e6 / frames, longest / 1e6, pieces / frames,
            stood / frames, stood_ns / 1e6 / frames,
        );
        let beside = crate::guest::core_memory::beside::WORK.each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames);
        if beside.iter().any(|&n| n != 0.0) {
            eprintln!(
                "oldwolf binds beside | frame={frame} binds={:.2} pieces={:.1} driver_ms={:.2} main_waits_for_one={:.2} pieces_put_off={:.1}",
                beside[0], beside[1], beside[2] / 1e6, beside[3], beside[4],
            );
        }
        let new = crate::guest::core_memory::beside::NEW.each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames);
        let took = TIMED[1].each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64);
        if new.iter().any(|&n| n != 0.0) {
            eprintln!(
                "oldwolf new pages beside | frame={frame} binds={:.2} pieces={:.1} driver_ms={:.2} left_to_main={:.2} submits_that_wait={:.2} | done: binds={:.2} ms={:.2} longest_ms={:.1} pieces={:.0} | stood_before={:.2} ms={:.2}",
                new[0], new[1], new[2] / 1e6, new[3], new[4], took[0] / frames, took[1] / 1e6 / frames, took[2] / 1e6,
                took[3] / frames, took[4] / frames, took[5] / 1e6 / frames,
            );
        }
        if crate::live::on(crate::live::Id::NewPagesBeside) {
            use crate::guest::core_memory::beside::{ALONE, MAIN, READERS, STAYS, WHY};
            let per = |n: &std::sync::atomic::AtomicU64| n.swap(0, Ordering::Relaxed) as f64 / frames;
            let named = |of: &[std::sync::atomic::AtomicU64]| {
                WHY.iter().zip(of).map(|(name, n)| format!("{name}={:.2}", per(n))).collect::<Vec<_>>().join(" ")
            };
            eprintln!(
                "oldwolf binds by queue | frame={frame} beside_new={:.2} beside_released={:.2} main={:.2} | pieces that stay on main: {} | main binds for one reason alone: {} several={:.2}",
                new[0], beside[0], per(&MAIN[0]), named(&STAYS), named(&ALONE), per(&MAIN[1]),
            );
            {
                use crate::guest::core_memory::readers::{FOR, NO_LENGTHS, UNREAD};
                let on = crate::live::on(crate::live::Id::UnreadPagesBeside);
                let pages = FOR.iter().zip(&UNREAD).map(|(name, n)| format!("{name}={:.2}", per(n))).collect::<Vec<_>>().join(" ");
                eprintln!(
                    "oldwolf unread pages | frame={frame} on={} | pages that running work could read, read by: {pages} | main binds for unread pages alone={:.2} | root addresses without a length={}",
                    u8::from(on), per(&UNREAD[6]), NO_LENGTHS.load(Ordering::Relaxed),
                );
            }
            {
                use crate::guest::core_memory::beside::OFFLOAD;
                let off = OFFLOAD.each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames);
                let mode = crate::live::int(crate::live::Id::BesideMainOffload);
                eprintln!(
                    "oldwolf beside offload | frame={frame} mode={mode} | card_owns: moved_binds={:.2} moved_pieces={:.2} stayed_own={:.2} stayed_off={:.2} | unord_read_before_pages: real_reader={:.2} only_16m={:.2} nobody={:.2} clean_binds={:.2} | send_new_joined={:.2} | unmaps_put_off={:.2} | stood_before_ms: main={:.2} beside={:.2}",
                    off[0], off[1], off[2], off[3], off[4], off[5], off[6], off[7], off[8], off[9],
                    stood_ns / 1e6 / frames, took[5] / 1e6 / frames,
                );
            }
            let waited = READERS.each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64);
            if waited[0] != 0.0 {
                eprintln!(
                    "oldwolf waits for readers | frame={frame} waits={:.2} ms={:.2} longest_ms={:.1} for_all_work={:.2} given_up={}",
                    waited[0] / frames, waited[1] / 1e6 / frames, waited[2] / 1e6, waited[3] / frames, waited[4],
                );
            }
        }
        use crate::guest::core_memory::released;
        let kept = released::WORK.each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames);
        if kept.iter().any(|&n| n != 0.0) {
            eprintln!(
                "oldwolf released pages | frame={frame} kept={:.1} mapped_over={:.1} memory_wanted={:.1} not_kept={:.1} | now={}",
                kept[0], kept[1], kept[2], kept[3], released::count(),
            );
        }
    }
    let ends: Vec<String> = graphics::native::pass_stats::NAMES
        .iter()
        .zip(&per[passes + 4..])
        .filter(|(_, n)| **n >= 0.5)
        .map(|(name, n)| format!("{name}={n:.0}"))
        .collect();
    eprintln!(
        "oldwolf core2 passes | frame={frame} title_sync={} syncs={:.0} passes={:.0} draws={:.0} of_one_draw={:.0} | title_lead={} readbacks={} into_textures={} shaders_into_textures={} | ended by {}",
        u8::from(crate::live::on(crate::live::Id::Core2TitleSync)),
        per[passes], per[passes + 1], per[passes + 2], per[passes + 3],
        s.title_lead.swap(0, Ordering::Relaxed), s.readbacks.swap(0, Ordering::Relaxed),
        s.readback_feeds.swap(0, Ordering::Relaxed), s.shader_feeds.swap(0, Ordering::Relaxed), ends.join(" "),
    );
    let mut queues = std::mem::take(&mut *lock(&s.queues));
    queues.sort_by_key(|share| std::cmp::Reverse(share.gpu_ns));
    let queues: Vec<String> = queues
        .iter()
        .map(|share| {
            format!(
                "{:#x} gpu_ms={:.1} segments={:.1} draws={:.0} dispatches={:.0}",
                share.lane, share.gpu_ns as f64 / 1e6 / frames, share.segments as f64 / frames,
                share.draws as f64 / frames, share.dispatches as f64 / frames,
            )
        })
        .collect();
    eprintln!("oldwolf core2 title queues per frame | frame={frame} | {}", queues.join(" | "));
    let aside = [&s.aside_ns, &s.aside, &s.behind_aside].map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames);
    if aside[1] != 0.0 {
        eprintln!(
            "oldwolf core2 side queue per frame | frame={frame} mode={} gpu_ms={:.1} batches={:.1} main_waits_for_it={:.1}",
            crate::live::int(crate::live::Id::SideQueue), aside[0] / 1e6, aside[1], aside[2],
        );
    }
    let held = super::mesh::CACHE_HELD.each_ref().map(read);
    let ranges = super::live_ranges::take_counts();
    eprintln!(
        "oldwolf core2 new per frame | frame={frame} mesh_cache_mib={} tables_once={} | meshes made={:.1} make_ms={:.2} thrown_out={:.1} looks={:.2} look_ms={:.2} held_mib={} held={} | images recorders={:.1} ms={:.2} order={:.1} ms={:.2} | tables alone={:.1} wait_ms={:.2} held_ms={:.2} | use_bits={:.0} alone={:.0} held_ms={:.2} | ranges asked={:.0} known={:.0}",
        crate::live::int(crate::live::Id::MeshCacheMib),
        u8::from(crate::live::on(crate::live::Id::Core2TablesOnce)),
        per[new], ms(new + 1), per[new + 2], per[new + 3], ms(new + 4), held[0] >> 20, held[1],
        per[new + 5], ms(new + 6), per[new + 7], ms(new + 8),
        per[new + 9], ms(new + 10), ms(new + 11),
        per[new + 12], per[new + 13], ms(new + 14),
        ranges[0] as f64 / frames, ranges[1] as f64 / frames,
    );
    let mib = |bytes: u64| bytes >> 20;
    let in_line = [&shared.lazy, &shared.seen].map(|line| lock(line).len());
    let waited = per[textures + 2] / per[textures + 1].max(f64::MIN_POSITIVE) / 1e6;
    eprintln!(
        "oldwolf core2 textures per frame | frame={frame} room={} ahead_mib={} | sampled_without_image={:.1} got_one={:.1} after_ms={waited:.0} not_met={:.1} met_too_late={:.1} had_one={:.1} other_kind={:.1} thrown_out_unused={:.1} | made on_card={:.1} in_system_memory={:.1} again={:.1} thrown_out={:.1} never_sampled={:.1} | own thread asked={:.1} ms={:.2} ahead={:.1} ms={:.2} no_room={:.1} sampled_since={:.1} not_yet_mib={} waiting={} in_line={} seen_in_line={} | old picture sampled={:.1} renewed_before={:.1} slots_replaced={:.1} | now room_mib={} in_blocks_mib={} textures_mib={} in_system_memory_mib={} targets_mib={}",
        u8::from(crate::live::on(crate::live::Id::TextureRoom)),
        crate::live::int(crate::live::Id::Core2ImagesAhead),
        per[textures], per[textures + 1],
        per[textures + 13], per[textures + 14], per[textures + 15], per[textures + 16], per[textures + 17],
        per[textures + 3], per[textures + 4], per[textures + 10], per[textures + 11], per[textures + 21],
        per[textures + 5], ms(textures + 6), per[textures + 7], ms(textures + 8), per[textures + 9], per[textures + 12],
        mib(placed::Ahead::held()), shared.ahead.waiting(), in_line[0], in_line[1],
        per[textures + 18], per[textures + 19], per[textures + 20],
        mib(crate::copy_backing::local_room()), mib(crate::image_memory::local_holes()),
        mib(crate::image::budget_image_bytes(false).0), mib(crate::image::budget_image_bytes(false).1),
        mib(crate::image::budget_image_bytes(true).0),
    );
    let by = &per[kinds..kinds + placed::AHEAD_BY.len()];
    eprintln!(
        "oldwolf core2 ahead per frame | frame={frame} | first sampled met_in table={:.1} heap={:.1} both={:.1} | after frames to_4={:.1} to_16={:.1} to_60={:.1} more={:.1} | thrown out unused met_in table={:.1} heap={:.1} both={:.1} mib={:.1} | edge to_256={:.1} to_1024={:.1} above={:.1} | now leaving_mib={}",
        by[0], by[1], by[2], by[7], by[8], by[9], by[10], by[3], by[4], by[5], by[6] / 1048576.0,
        by[11], by[12], by[13], mib(bindless::Leaving::bytes()),
    );
    eprintln!(
        "oldwolf core2 ramps per frame | frame={frame} first={} | in_line={:.1} made={:.1} | sampled without image not_met={:.2} met_too_late={:.2} had_one={:.2}",
        u8::from(crate::live::on(crate::live::Id::RampsFirst)),
        per[ramps], per[ramps + 1], per[ramps + 2], per[ramps + 3], per[ramps + 4],
    );
    let bare = ramps + super::tails::RAMPS.len();
    eprintln!(
        "oldwolf core2 bare per frame | frame={frame} first={} | in_line={:.1} made={:.1} | sampled without image not_met={:.2} met_too_late={:.2} had_one={:.2} | not_sampled_yet={:.1}",
        u8::from(crate::live::on(crate::live::Id::BareFirst)),
        per[bare], per[bare + 1], per[bare + 2], per[bare + 3], per[bare + 4], per[bare + 5],
    );
    let empty = tails + super::tails::WORK.len();
    let held_tails = super::tails::NOW.each_ref().map(read);
    eprintln!(
        "oldwolf core2 tails per frame | frame={frame} on={} | sampled without image had_tail={:.1} black={:.1} (cannot_have_one={:.1} on_its_way={:.1} in_vain={:.1}) after_a_failure in_time={:.1} not={:.1} | made={:.1} ms={:.2} (late={:.1} memory_came={:.1}) filled={:.1} title_wrote={:.1} same_bytes={:.1} memory_gone={:.1} failed={:.1} (no_memory={:.1} read_only={:.1} protection={:.1} only_zeros={:.1}) zeros={:.1} back_to_tail={:.1} | images filled_with_zeros={:.1} sampled_so={:.1} most_born_at_once={} | heal={} left_black={:.1} written_unseen={:.1} memory_not_there={:.1} (sampled_so={:.1} came_back={:.1} after_frames={:.0}) | now tails={} layers={} mib={} shapes={}",
        u8::from(super::tails::on()),
        per[tails + 5], per[tails + 6], per[tails + 14], per[tails + 15], per[tails + 22],
        per[tails + 23], per[tails + 24],
        per[tails], ms(tails + 1), per[tails + 16], per[tails + 21], per[tails + 2], per[tails + 3], per[tails + 8],
        per[tails + 13], per[tails + 4], per[tails + 17], per[tails + 18], per[tails + 19], per[tails + 20], per[tails + 7], per[tails + 9], per[empty], per[empty + 1], now[empty + 2],
        u8::from(placed::heal()), per[healed], per[healed + 1], per[healed + 2],
        per[healed + 3], per[healed + 4], if per[healed + 4] > 0.0 { per[healed + 5] / per[healed + 4] } else { 0.0 },
        held_tails[0], held_tails[1], mib(held_tails[2]), held_tails[3],
    );
    eprintln!(
        "oldwolf core2 room per frame | frame={frame} aside={} short={} | throwing out ms submit_thread={:.2} present_with_the_rest={:.2} images_thread={:.2} | first={} not_made_ahead={:.1} not_filled_ahead={:.1} | tails look_ms={:.2} | old textures lists={:.2} could_go_mib={} unused_for_240_frames_mib={} thrown_out_for_blocks_mib={:.2}",
        u8::from(ahead::throws_out()), u8::from(bindless::short_of_room(frame)), ms(out), ms(out + 1), ms(out + 2),
        u8::from(super::tails::first(frame)), per[tails + 11], per[tails + 12], ms(tails + 10),
        per[cold], mib(bindless::COLD_WORK[1].load(Ordering::Relaxed)), mib(bindless::COLD_WORK[3].load(Ordering::Relaxed)), per[cold + 2] / 1048576.0,
    );
    eprintln!(
        "oldwolf core2 loaded per frame | frame={frame} on={} | textures heard={:.1} still_landing={:.1} | no_image={:.1} already_new={:.1} in_use_copied={:.1} unused_small_mips={:.1} unused_copied={:.1} not_ready={:.1} unused_same={:.1} unused_same_small_mips={:.1} unused_let_go={:.1} | old_picture_sampled_after_the_load={:.1}",
        u8::from(written::on()), per[loaded], per[loaded + 1], per[loaded + 2], per[loaded + 3], per[loaded + 4],
        per[loaded + 5], per[loaded + 6], per[loaded + 7], per[loaded + 9], per[loaded + 10], per[loaded + 11], per[loaded + 8],
    );
    eprintln!(
        "oldwolf core2 old picture sampled per frame | frame={frame} without those written every frame={:.2} | never_heard={:.2} heard_in_that_frame={:.2} heard_before={:.2} | still_landing={:.2} mapped_anew={:.2} not_in_use_before={:.2} | in front of segments on={} segments={:.1} textures={:.1} ms={:.2} tried_again={:.1}",
        per[sorted], per[sorted + 1], per[sorted + 2], per[sorted + 3], per[sorted + 4], per[sorted + 5], per[sorted + 6],
        u8::from(written::at_segment()), per[sorted + 7], per[sorted + 8], ms(sorted + 9), per[sorted + 10],
    );
    eprintln!(
        "oldwolf core2 far slots per frame | frame={frame} on={} pages={} | looks={:.1} ms={:.2} pages_looked_at={:.0} | another descriptor={:.1} of a picture={:.1} | in place of another one and sampled soon={:.2}",
        u8::from(far::on()), shared.far.pages(), per[slots_far], ms(slots_far + 1), per[slots_far + 2],
        per[slots_far + 3], per[slots_far + 4], per[slots_far + 5],
    );
    eprintln!(
        "oldwolf core2 hold per frame | frame={frame} on={} | views that wait for their copy={:.1} image of before stands in={:.1} nothing of before={:.1} | shown after={:.1} waits of frames={:.1} longest={} given_up={:.2} | copies put off={:.1} | now waiting={}",
        u8::from(descriptors::hold::on()), per[holds], per[holds + 1], per[holds + 2], per[holds + 3],
        if per[holds + 3] > 0.0 { per[holds + 4] / per[holds + 3] } else { 0.0 },
        descriptors::hold::WORK[6].swap(0, Ordering::Relaxed), per[holds + 5], per[holds + 6], descriptors::hold::held(),
    );
    eprintln!(
        "oldwolf core2 copy parts ms per frame | frame={frame} copies={:.1} | levels={:.2} watch_mappings={:.2} buffer={:.2} checks={:.2} offsets={:.2} commands={:.2} watch_bytes={:.2} find_watch={:.2} is_empty={:.2} | the old way={:.2} copies={:.1} written by the card={:.1} | watches beside a twin={:.1} refused read_only={:.1} other={:.1} read_only_for_no_texture={:.1} taken_over={:.1}",
        per[4], ms(copies), ms(copies + 1), ms(copies + 2), ms(copies + 3), ms(copies + 4), ms(copies + 5), ms(copies + 6),
        ms(copies + 7), ms(copies + 8), ms(copies + 9), per[copies + 10], per[copies + 11],
        per[copies + 12], per[copies + 13], per[copies + 14], per[copies + 15], per[copies + 16],
    );
    again::report(frame, frames);
    descriptors::staged::report(frame, frames);
    crate::guest::core_textures::page_look::report(frame, frames);
    super::held::report(frame, frames);
    graphics::native::deferred::report(frame, frames);
    super::mip_events::report(frame, frames, ms(8));
    victory_hle::modules::loads::report(frame, frames);
    #[cfg(windows)]
    crate::title_fast::report(frame);
    #[cfg(windows)]
    if let Some(line) = victory_hle::modules::kept_disk::line(frames) {
        eprintln!("oldwolf loads on disk per frame | frame={frame} {line}");
    }
    if let Some(line) = victory_hle::modules::kept::line(frames) {
        eprintln!("oldwolf loads kept per frame | frame={frame} {line}");
    }
    eprintln!(
        "oldwolf core2 tails looked at per frame | frame={frame} short={} | looks={:.1} kib={:.1} ms={:.2} | of those made: memory_ms={:.2} view_ms={:.2}",
        u8::from(crate::live::on(crate::live::Id::TailsLookShort)), per[looks], per[looks + 1] / 1024.0, ms(looks + 2), ms(looks + 3), ms(looks + 4),
    );
    eprintln!(
        "oldwolf core2 copies aside per frame | frame={frame} on={} | command_buffers={:.1} textures={:.1} ms={:.2} | each waited ms={:.1}",
        u8::from(copies::on()), per[aside_copies], per[aside_copies + 1], ms(aside_copies + 2),
        ms(aside_copies + 3) / per[aside_copies].max(f64::MIN_POSITIVE),
    );
    eprintln!(
        "oldwolf core2 copies on the card per frame | frame={frame} together={} | ms={:.2} lots={:.1} | gpu_ms has none of it, gpu_idle_ms={:.2} has those in front of a group | the most behind one barrier since the start={}",
        u8::from(crate::live::on(crate::live::Id::CopiesTogether)), ms(on_card), per[on_card + 1], ms(11),
        crate::record::MOST_TOGETHER.load(Ordering::Relaxed),
    );
    let part = |part: Part| ms(plain + part as usize);
    let of = |does_what: refresh::Does| ms(does + does_what as usize);
    use refresh::Does;
    let named = [
        ("take", part(Part::Take)), ("look", part(Part::Look)), ("heard", of(Does::Heard)), ("renew", of(Does::Renew)),
        ("images", of(Does::Images)), ("tables_alone", of(Does::Tables)), ("title_memory", of(Does::TitleLock)),
        ("copies", of(Does::Copies)), ("behind_copies", of(Does::Behind)), ("meshes", of(Does::Meshes)),
        ("tails", of(Does::Tails)), ("marks", part(Part::Marks)), ("births", part(Part::Births)),
        ("descriptors", part(Part::Descriptors)), ("armed", of(Does::Armed)), ("submit", part(Part::Submit)),
    ];
    let listed: Vec<String> = named.iter().map(|(name, ms)| format!("{name}={ms:.1}")).collect();
    eprintln!(
        "oldwolf core2 order thread ms per frame | frame={frame} order={:.1} fed={} light={} arm_aside={} | {} | rest={:.1} | of copies due={:.1} noted={:.1} | card had nothing: ms={:.1} with work in hand={:.1} times={:.1} | groups gone early={:.1}",
        ms(8), u8::from(crate::live::on(crate::live::Id::CardFed)), u8::from(crate::live::on(crate::live::Id::OrderLight)),
        u8::from(crate::live::on(crate::live::Id::ArmAside)), listed.join(" "),
        ms(8) - named.iter().map(|(_, ms)| ms).sum::<f64>(), of(Does::Due), of(Does::Noted), of(Does::Dry), of(Does::DryInHand),
        per[does + Does::DryTimes as usize], per[does + Does::Fed as usize],
    );
    let (different, most) = refresh::named_old();
    eprintln!("oldwolf core2 old pictures sampled | frame={frame} different={different} | most often: {most}");
    eprintln!(
        "oldwolf core2 submit thread idle ms per frame | frame={frame} card_has_enough={:.1} recorders_all_busy={:.1} being_recorded={:.1} waits_for_value={:.1} waits_for_fence={:.1} title_sent_nothing={:.1}",
        ms(idle), ms(idle + 1), ms(idle + 2), ms(idle + 3), ms(idle + 4), ms(idle + 5),
    );
    let gpu = &shared.gpu;
    if let Some((used, budget)) = gpu.primary_vram().and_then(|(heap, _)| gpu.heap_usage_and_budget(heap)) {
        use crate::gpu::AllocationKind as Kind;
        let kinds = [
            ("images", Kind::Image), ("buffers_on_card", Kind::LocalBuffer), ("buffers_mapped", Kind::MappedBuffer),
            ("copies", Kind::HostCopy), ("scratch", Kind::Scratch), ("scratch_mapped", Kind::ScratchHost),
            ("title_memory", Kind::CoreImport), ("title_pieces", Kind::HostImport),
        ];
        let kinds: Vec<_> = kinds
            .iter()
            .map(|&(name, kind)| format!("{name}={}/{}", mib(gpu.allocation_bytes(kind)), gpu.allocation_live(kind)))
            .collect();
        eprintln!(
            "oldwolf core2 memory MiB/count | frame={frame} card_used={} card_budget={} | {} | targets={} textures={} mesh_cache={}",
            mib(used), mib(budget), kinds.join(" "),
            mib(crate::image::budget_image_bytes(true).0), mib(crate::image::budget_image_bytes(false).0),
            mib(held[0]),
        );
    }
    if crate::live::on(crate::live::Id::SlotCarry) {
        let [marked, other, whole, zeros, stale, else_] = descriptors::carry::COUNTS.each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames);
        eprintln!(
            "oldwolf slot carry per frame | frame={frame} written={marked:.0} had_something_else={other:.1} | changed table slots: with_the_mark={whole:.0} zeros={zeros:.0} mark_of_another_record={stale:.0} something_else={else_:.0}",
        );
    }
    if crate::live::int(crate::live::Id::Core2LightSlots) != 0 {
        let [same, written, came, went, compared, different] = bindless::light::counts();
        eprintln!(
            "oldwolf light slots, all since the start | frame={frame} as_they_were={same} written={written} became_light={came} went_back={went} compared={compared} | must be 0: different={different}",
        );
    }
    let mode = crate::live::int(crate::live::Id::Core2SlotLane);
    if mode != 0 {
        eprintln!(
            "oldwolf core2 lane per frame | frame={frame} mode={mode} constants_written_at_once={:.0} compared={:.0} of synced={:.0} | must be 0: different={}",
            per[lane], per[lane + 1], per[20], now[lane + 2] - before[lane + 2],
        );
    }
    let mode = crate::live::int(crate::live::Id::Core2BufferLane);
    if mode != 0 {
        eprintln!(
            "oldwolf core2 buffer lane per frame | frame={frame} mode={mode} views_written_at_once={:.0} known_in_this_frame={:.0} compared={:.0} of synced={:.0} | must be 0: different={}",
            per[lane + 3], per[lane + 6], per[lane + 4], per[20], now[lane + 5] - before[lane + 5],
        );
    }
    reuse::report(frame);
    record::cuts::report(frame, frames);
    super::mesh::order::report(frame, frames);
    targets::report(shared.owner(), frame);
    let compact = crate::live::on(crate::live::Id::CompactGuards);
    if compact || indirect_guard::COMPACT_PAIRS.load(Ordering::Relaxed) != 0 {
        shared.release_old_staging(compact);
    }
    if crate::live::on(crate::live::Id::VramLedger) {
        report_vram(shared, frame, compact);
    }
    super::ring::report(frame);
    *last = Some((Instant::now(), frame, now));
}

/// Allocation totals and their subsets. Never add logical slot or mesh
/// bytes to pool capacities, or hot pages in holes to the image total.
fn report_vram(shared: &Shared, frame: u64, compact: bool) {
    use crate::gpu::AllocationKind as K;
    let gpu = &shared.gpu;
    let mib = |n: u64| n >> 20;
    let [owned, beside, idle] = gpu.resting.as_ref().map_or([0; 3], |r| r.totals());
    let [free, guard_free] = {
        let pool = lock(&gpu.local_buffer_pool);
        [K::LocalBuffer, K::Guard].map(|kind| pool.unused(kind))
    };
    let targets = crate::image::budget_image_bytes(true).0;
    let raw = gpu.primary_vram().and_then(|(heap, _)| gpu.raw_heap_budget(heap));
    let hot = crate::guest::core_memory::hot::whole_bytes();
    let mesh_work = super::mesh::work_bytes(shared.owner());
    let alloc = |kind| mib(gpu.allocation_bytes(kind));
    // The system memory the card may use. `used` without `ours` is the driver's,
    // and what Windows took off the card: it goes there, and half the RAM of a PC
    // with 16 GB is soon full.
    let heaps = gpu.memory.memory_heaps_as_slice().iter().enumerate();
    let system = heaps
        .filter(|(_, heap)| !heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .max_by_key(|(_, heap)| heap.size)
        .and_then(|(heap, _)| gpu.raw_heap_budget(heap as u32));
    let spilled = crate::image::spilled_live_bytes();
    let ours: u64 = [K::CoreImport, K::HostImport, K::MappedBuffer, K::HostCopy, K::ScratchHost]
        .map(|kind| gpu.allocation_bytes(kind))
        .iter()
        .sum();
    eprintln!(
        "oldwolf vram MiB | frame={frame} compact={} pageable={} raw={} owned={} beside={} idle={} awake_rt={} image_free={} hot_blocks={} lent={} mesh_work={} | local={} local_free={} guard={} guard_free={} | slots={} pairs={} slot_kib={} fallbacks={} | shared used={} budget={} ours={} images={}",
        u8::from(compact), u8::from(gpu.resting.is_some()), raw.map_or(-1, |(used, _)| mib(used) as i64),
        mib(owned), mib(beside), mib(idle),
        mib(targets.saturating_sub(idle)), mib(crate::image_memory::local_holes()), mib(hot),
        mib(crate::guest::core_memory::hot::lent()), mesh_work.map_or(-1, |b| mib(b) as i64),
        alloc(K::LocalBuffer), mib(free), alloc(K::Guard), mib(guard_free),
        shared.slots_made.load(Ordering::Relaxed), indirect_guard::SLOT_PAIRS.load(Ordering::Relaxed),
        indirect_guard::SLOT_BYTES.load(Ordering::Relaxed) >> 10, indirect_guard::GUARD_FALLBACKS.load(Ordering::Relaxed),
        system.map_or(-1, |(used, _)| mib(used) as i64), system.map_or(-1, |(_, budget)| mib(budget) as i64),
        mib(ours + spilled), mib(spilled),
    );
}

#[cfg(test)]
mod standing_tests {
    use super::standing_priority;

    #[test]
    fn priority_safe_keeps_image_thread_at_normal_while_preserving_recorders() {
        // Legacy behavior (priority_safe = false)
        assert_eq!(standing_priority(false, true, 1, false), -1);
        assert_eq!(standing_priority(false, true, 2, false), -2);
        assert_eq!(standing_priority(true, true, 1, false), 1);
        assert_eq!(standing_priority(true, false, 1, false), -1);

        // Safe behavior (priority_safe = true): image thread never drops below 0
        assert_eq!(standing_priority(false, true, 0, true), 0);
        assert_eq!(standing_priority(false, true, 1, true), 0);
        assert_eq!(standing_priority(false, true, 2, true), 0);
        // Recorders remain unaffected
        assert_eq!(standing_priority(true, true, 1, true), 1);
        assert_eq!(standing_priority(true, false, 1, true), -1);
    }
}
