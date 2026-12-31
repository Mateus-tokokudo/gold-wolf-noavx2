//! The submit thread: the one order of all title queues.
//!
//! Every queue of the title is a lane of steps. The oldest step that can go
//! on goes on: commands join the group being built, a wait is met when what
//! it waits for has joined, a present closes the group. Because everything
//! ends up on one Vulkan queue, "has joined" is enough; the GPU does the
//! waiting, with a barrier. The only step that stops this thread is a job
//! for the CPU in the middle of the GPU's work, and those are counted.
//!
//! With `SIDE_QUEUE` the segments of the title's compute queues go to a second
//! Vulkan queue, in batches of their own that keep their numbers in the one
//! order. Such a batch waits on the GPU for all of the main queue in front of
//! it. The main queue goes on beside it, and only a batch that relies on it
//! waits: one behind a label or a fence that it gives, or one that brings a
//! texture up to date from memory it writes. All that is said about finished
//! work is said in the one order, so nobody else needs to know.

use std::{
    collections::VecDeque,
    sync::{Arc, atomic::{AtomicU64, Ordering}},
    time::{Duration, Instant},
};

use anyhow::{Context, Result};
use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};

use crate::{
    com::Ref,
    fence::Fence,
    memory::{Buffer, Placement},
};

use super::{
    Pad, Part, Shared, Step,
    again::Why,
    book::{Book, Look, Wait},
    record::{Segment, full_barrier},
    refresh::{DOES, Does, Refresh, Refreshed, Refresher, did, in_parts},
    super::{
        Device, Resource, bindless, mesh,
        core_threads::{ArenaHold, UsageReadbackGuard, core_usage_readback, return_copy_staging, trim_copy_staging},
        scheduler, world_profile,
    },
    add, go_first, lock, processor_time,
};

/// What the submit thread is told.
pub(super) enum Mail {
    Step { lane: usize, id: u64, step: Step },
    Segment { lane: usize, id: u64, segment: Box<Segment>, sent: Instant },
    /// No more segments for this step.
    Recorded { lane: usize, id: u64 },
    /// Something outside may have met a wait, or a batch retired.
    Look,
    /// Say what stands at the head of each queue.
    Tell,
    /// Drain the GPU and destroy all released render targets before allocating new ones.
    ReclaimTargets {
        why: &'static str,
        done: Arc<(std::sync::Mutex<Option<(u64, u64)>>, std::sync::Condvar)>,
    },
    /// Emergency staged memory reclaim requested by a recorder hitting OOM.
    ReclaimMemory {
        stage: crate::copy_backing::ReclaimStage,
        failed: Instant,
        done: Arc<(std::sync::Mutex<Option<u64>>, std::sync::Condvar)>,
    },
}

/// One value of the timeline: segments, and the fences they complete.
pub(super) struct Batch {
    pub(super) seq: u64,
    /// On the queue beside the main one.
    pub(super) aside: bool,
    /// The batch of the other queue that it waits for on the GPU; 0: none.
    needs: u64,
    pub(super) cmds: Vec<vk::CommandBuffer>,
    pub(super) segments: Vec<Box<Segment>>,
    pub(super) signals: Vec<(Ref<Fence>, u64)>,
    pub(super) prepared: Vec<crate::copy_backing::Prepared>,
    pub(super) refreshed: Vec<Refreshed>,
    pub(super) mip_batch: Option<super::super::mip_events::MipBatch>,
    pub(super) prepare: Duration,
    pub(super) submit: Duration,
    /// On the last batch of a group: what the whole group used.
    pub(super) tail: Option<Tail>,
}

#[derive(Default)]
pub(super) struct Tail {
    pub(super) pad: Option<Pad>,
    pub(super) arenas: Option<ArenaHold>,
    pub(super) _buffer: Option<Buffer>,
    pub(super) usage: Option<Usage>,
}

/// Which bindless slots shaders touched, on its way to the CPU.
pub(super) struct Usage {
    pub(super) buffer: Arc<Buffer>,
    pub(super) bytes: u64,
    pub(super) guard: UsageReadbackGuard,
    pub(super) frame: u64,
}

struct Item {
    id: u64,
    step: Step,
    segments: VecDeque<(Box<Segment>, Instant)>,
    recorded: bool,
    /// When it became the head and could not go on.
    since: Option<Instant>,
    warned: Duration,
}

struct Line {
    id: usize,
    items: VecDeque<Item>,
    /// The batch beside the main queue that its later work relies on.
    needs: u64,
}

/// Views that recordings from before `ticket` may still use.
struct Retired {
    ticket: u64,
    batch: u64,
    _views: Vec<bindless::Keep>,
}

/// Groups on the queue at a time: one running, one ready behind it, and one
/// for the time this thread needs to notice.
const GROUPS: usize = 3;
/// Textures in a command buffer when the end of the one with all of them failed.
const AGAIN_AT_ONCE: usize = 64;
/// The most bytes that `vkCmdUpdateBuffer` takes.
const UPDATE_AT_ONCE: usize = 65536;
/// Segments after which a group goes without waiting for the GPU.
const GROUP_SEGMENTS: usize = 16;

struct Order<'a> {
    shared: &'a Arc<Shared>,
    owner: &'a Device,
    lanes: Vec<Line>,
    book: Book,
    refresher: Refresher<'a>,
    group: Vec<Batch>,
    segments: usize,
    /// When the group was begun, and when the one before it went.
    from: Instant,
    sent: Instant,
    pad: Option<Pad>,
    next: u64,
    /// The last batch of each group on the queue.
    in_flight: VecDeque<u64>,
    settled: u64,
    retired: VecDeque<Retired>,
    /// Unfinished batches beside the main queue, and the newest of them that
    /// the work of the main queue is behind.
    asides: VecDeque<u64>,
    behind: u64,
    /// The same for the first batch of the group.
    began: u64,
    /// Newest call of the title.
    step: u64,
    usage_frame: u64,
    /// The set and whether its use bits are bound short (`MARKS_EVERY`).
    marks_short: (vk::DescriptorSet, bool),
    lazy_open: bool,
    lazy_at: Instant,
    /// The last batch of each frame the GPU has not finished.
    frames: VecDeque<u64>,
    /// Time spent on the window or on a drain, which is not order.
    outside: Duration,
}

pub(super) fn run(shared: &Arc<Shared>) {
    super::enter_order_thread();
    go_first();
    let mut processor = processor_time();
    let mut order = Order {
        shared,
        owner: shared.owner(),
        lanes: Vec::new(),
        book: Book::default(),
        refresher: Refresher::new(shared),
        group: Vec::new(),
        segments: 0,
        from: Instant::now(),
        sent: Instant::now(),
        pad: None,
        next: 1,
        in_flight: VecDeque::new(),
        settled: 0,
        retired: VecDeque::new(),
        asides: VecDeque::new(),
        behind: 0,
        began: 0,
        step: 0,
        usage_frame: 0,
        marks_short: (vk::DescriptorSet::null(), false),
        lazy_open: true,
        lazy_at: Instant::now(),
        frames: VecDeque::new(),
        outside: Duration::ZERO,
    };
    loop {
        let (idle, since) = (order.idle(), Instant::now());
        let mail = {
            let mut mail = lock(&shared.mail);
            while mail.is_empty() && !shared.stopping() {
                match order.nap() {
                    None => mail = shared.mailed.wait(mail).unwrap_or_else(|e| e.into_inner()),
                    Some(nap) => {
                        let (next, timeout) =
                            shared.mailed.wait_timeout(mail, nap).unwrap_or_else(|e| e.into_inner());
                        mail = next;
                        if timeout.timed_out() {
                            break;
                        }
                    }
                }
            }
            std::mem::take(&mut *mail)
        };
        if shared.stopping() {
            break;
        }
        let started = Instant::now();
        IDLE[idle as usize].fetch_add((started - since).as_nanos() as u64, Ordering::Relaxed);
        match idle {
            Idle::Recorders | Idle::Recording => shared.dry_sleep(since, started, true),
            Idle::Title => shared.dry_sleep(since, started, false),
            _ => {}
        }
        for mail in mail {
            order.take(mail);
        }
        order.settle();
        shared.stats.part(Part::Take, started.elapsed());
        shared.stats.part(Part::Rounds, Duration::from_millis(1));
        if order.owner.removed.load(Ordering::Acquire) {
            order.give_up();
        } else {
            while order.advance() {
                order.feed();
            }
            order.tell_heads();
            if order.owner.removed.load(Ordering::Acquire) {
                order.give_up();
            } else if !order.group.is_empty() && order.in_flight.len() < GROUPS {
                order.flush();
            }
        }
        add(&shared.stats.order_ns, started.elapsed().saturating_sub(std::mem::take(&mut order.outside)));
        let spent = processor_time();
        shared.stats.part(Part::OrderCpu, spent.saturating_sub(std::mem::replace(&mut processor, spent)));
    }
    order.close();
}

/// Why the submit thread has nothing to do.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Idle {
    /// There is work, and the card has as many submissions as it gets.
    Card,
    /// The next segment waits for a recorder: all of them are busy.
    Recorders,
    /// It is being recorded, and no other one waits.
    Recording,
    /// All queues of the title stand at a wait for a value in memory, or for a
    /// fence.
    Value,
    Fence,
    /// The title has sent nothing.
    Title,
}

/// Since the start: nanoseconds without work, by [`Idle`].
pub(super) static IDLE: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Textures and meshes in front of a segment that are a long piece of work.
const LONG: usize = 8;

impl Order<'_> {
    /// Groups the card has not finished.
    fn on_card(&self) -> usize {
        let done = self.shared.retired.load(Ordering::Acquire);
        self.in_flight.iter().filter(|&&last| last > done).count()
    }

    /// `CARD_FED`: what is ready goes when the card has nothing behind it.
    fn feed(&mut self) {
        if !crate::live::on(crate::live::Id::CardFed) || self.group.iter().all(|batch| batch.cmds.is_empty()) {
            return;
        }
        let hungry = match self.on_card() {
            0 => true,
            // Each group costs some work of its own.
            1 => self.sent.elapsed() >= Duration::from_millis(1),
            _ => false,
        };
        if hungry {
            DOES[Does::Fed as usize].fetch_add(1, Ordering::Relaxed);
            self.flush();
        }
    }

    /// For recorders that wait until their queue has got to their commands.
    fn tell_heads(&self) {
        if crate::live::on(crate::live::Id::Core2RecordLate) {
            *lock(&self.shared.heads) =
                self.lanes.iter().filter_map(|lane| lane.items.front().map(|item| (lane.id, item.id))).collect();
        }
    }

    /// What stands in the way when nothing is left to do.
    fn idle(&self) -> Idle {
        if !self.group.is_empty() {
            return Idle::Card;
        }
        let mut idle = Idle::Title;
        for item in self.lanes.iter().filter_map(|lane| lane.items.front()) {
            match item.step {
                Step::Record if lock(&self.shared.jobs).queue.is_empty() => return Idle::Recording,
                Step::Record => return Idle::Recorders,
                Step::WaitValue { .. } => idle = Idle::Value,
                Step::WaitFence(..) if idle == Idle::Title => idle = Idle::Fence,
                _ => {}
            }
        }
        idle
    }

    /// How long to sleep without mail; `None` when only mail can help.
    fn nap(&self) -> Option<Duration> {
        self.lanes
            .iter()
            .filter_map(|lane| lane.items.front())
            .any(|item| matches!(item.step, Step::WaitValue { .. } | Step::WaitFence(..)))
            // Memory a CPU thread or a shader writes tells nobody.
            .then_some(Duration::from_micros(500))
    }

    fn line(&mut self, id: usize) -> &mut Line {
        let at = self.lanes.iter().position(|line| line.id == id).unwrap_or_else(|| {
            self.lanes.push(Line { id, items: VecDeque::new(), needs: 0 });
            self.lanes.len() - 1
        });
        &mut self.lanes[at]
    }

    fn take(&mut self, mail: Mail) {
        fn item(line: &mut Line, id: u64) -> Option<&mut Item> {
            let at = line.items.binary_search_by_key(&id, |item| item.id).ok()?;
            Some(&mut line.items[at])
        }
        match mail {
            Mail::Step { lane, id, step } => {
                self.step = self.step.max(id);
                self.line(lane).items.push_back(Item {
                    id,
                    step,
                    segments: VecDeque::new(),
                    recorded: false,
                    since: None,
                    warned: Duration::ZERO,
                });
            }
            Mail::Segment { lane, id, segment, sent } => match item(self.line(lane), id) {
                Some(item) => item.segments.push_back((segment, sent)),
                None => self.discard(segment),
            },
            Mail::Recorded { lane, id } => {
                if let Some(item) = item(self.line(lane), id) {
                    item.recorded = true;
                }
            }
            Mail::Look => {}
            Mail::Tell => self.tell(),
            Mail::ReclaimTargets { why, done } => {
                let reclaimed = self.reclaim_targets_idle(why);
                let (lock, cv) = &*done;
                *lock.lock().unwrap_or_else(|e| e.into_inner()) = Some(reclaimed);
                cv.notify_all();
            }
            Mail::ReclaimMemory { stage, failed, done } => {
                let freed = self.shared.given_since(failed).unwrap_or_else(|| {
                    let freed = self.reclaim_memory_stage(stage, true);
                    self.shared.note_given(freed)
                });
                let (lock, cv) = &*done;
                *lock.lock().unwrap_or_else(|e| e.into_inner()) = Some(freed);
                cv.notify_all();
            }
        }
    }

    /// What stands at the head of each queue of the title, see `still`.
    fn tell(&self) {
        eprintln!(
            "oldwolf stall | submit thread | group={} next={} settled={} groups_on_card={} asides={} retired_views={} lanes={}",
            self.group.len(),
            self.next,
            self.settled,
            self.on_card(),
            self.asides.len(),
            self.retired.len(),
            self.lanes.len()
        );
        for lane in &self.lanes {
            let Some(item) = lane.items.front() else { continue };
            let step = match &item.step {
                Step::Record => format!("commands recorded={} segments={}", item.recorded, item.segments.len()),
                Step::WaitValue { address, comparison, reference, .. } => {
                    format!("waits for memory {address:#x} compare={comparison} reference={reference:#x}")
                }
                Step::WaitFence(fence, value) => format!(
                    "waits for fence {:#x} value={value:#x} of {:#x} sent",
                    std::ptr::from_ref(&**fence).addr(),
                    fence.gpu_submitted_value()
                ),
                Step::Signal(_, value) => format!("signals {value:#x}"),
                Step::Present { token, .. } => format!("shows a picture token={token}"),
                Step::Pages(id) => format!("maps pages id={id}"),
            };
            eprintln!(
                "oldwolf stall | submit thread | lane={:#x} steps={} first={} for_ms={} {step}",
                lane.id,
                lane.items.len(),
                item.id,
                item.since.map_or(0, |since| since.elapsed().as_millis())
            );
        }
    }

    /// Waits for all already-submitted batches to finish and retire on the GPU
    /// without calling `flush()` (safe inside `send_group` / `descriptors`).
    fn wait_submitted_idle(&mut self) {
        let shared = self.shared;
        let target = shared.submitted.load(Ordering::Acquire);
        let started = Instant::now();
        while shared.retired.load(Ordering::Acquire) < target
            && !shared.stopping()
            && !self.owner.removed.load(Ordering::Acquire)
        {
            std::thread::sleep(Duration::from_micros(200));
        }
        self.outside += started.elapsed();
        self.settle();
        let d = &shared.gpu.device;
        let _submit = crate::guest::core_memory::enabled().then(crate::guest::core_memory::submit_lock);
        unsafe {
            let _ = d.queue_wait_idle(shared.gpu.queue);
            if let Some((queue, _)) = shared.gpu.lanes {
                let _ = d.queue_wait_idle(queue);
            }
        }
    }

    /// Runs one staged memory reclaim step on the order thread.
    /// `can_drain`: true outside `send_group`, false inside `send_group`/`descriptors`
    /// where calling `flush()` would recurse.
    fn reclaim_memory_stage(&mut self, stage: crate::copy_backing::ReclaimStage, can_drain: bool) -> u64 {
        use crate::copy_backing::ReclaimStage;
        match stage {
            ReclaimStage::SpareBuffers => self.shared.reclaim_spare_buffers(),
            ReclaimStage::LoadsKept => victory_hle::modules::kept::reclaim_all(),
            ReclaimStage::HotBlocks => {
                if can_drain {
                    self.drain("memory full");
                } else {
                    self.wait_submitted_idle();
                }
                crate::guest::core_memory::hot::reclaim_all_blocks(&self.shared.gpu)
            }
            ReclaimStage::TextureMips => {
                if can_drain {
                    self.drain("memory full");
                }
                self.wait_submitted_idle();
                // Held on to while images go at once: nobody begins to record.
                let tickets = lock(&self.shared.tickets);
                let drop_retired_now = tickets.open.is_empty();
                let tickets = drop_retired_now.then_some(tickets);
                if drop_retired_now {
                    self.retired.clear();
                } else {
                    self.free_views();
                }
                let mips = super::super::mip_events::reclaim_kept(Some(&self.shared.gpu));
                let frame = self.shared.frame.load(Ordering::Acquire);
                let (_, placed) = bindless::evict_cold_emergency(self.owner, frame, drop_retired_now);
                drop(tickets);
                if !drop_retired_now {
                    let deferred = std::mem::take(&mut lock(&self.shared.records).retired);
                    if !deferred.is_empty() {
                        let (ticket, _) = self.shared.ticket_marks();
                        self.retired.push_back(Retired {
                            ticket,
                            batch: self.next.saturating_sub(1),
                            _views: deferred,
                        });
                    }
                }
                self.shared.gpu.trim_memory_blocks();
                mips.saturating_add(placed)
            }
            ReclaimStage::RestingTargets => {
                if can_drain {
                    self.drain("memory full");
                }
                self.wait_submitted_idle();
                // Held on to while images go at once: nobody begins to record.
                let tickets = lock(&self.shared.tickets);
                let drop_retired_now = tickets.open.is_empty();
                let tickets = drop_retired_now.then_some(tickets);
                if drop_retired_now {
                    self.retired.clear();
                } else {
                    self.free_views();
                }
                let (_, bytes) = self.owner.reclaim_resting_targets_idle(drop_retired_now);
                drop(tickets);
                if !drop_retired_now {
                    let deferred = std::mem::take(&mut lock(&self.shared.records).retired);
                    if !deferred.is_empty() {
                        let (ticket, _) = self.shared.ticket_marks();
                        self.retired.push_back(Retired {
                            ticket,
                            batch: self.next.saturating_sub(1),
                            _views: deferred,
                        });
                    }
                }
                self.shared.gpu.trim_memory_blocks();
                bytes
            }
        }
    }

    /// True only when no recorder thread is active, no recorded segments sit
    /// unsubmitted in any lane or group, and no recording tickets are open.
    fn all_recorders_and_lanes_idle(&self) -> bool {
        if !self.group.is_empty() || self.lanes.iter().any(|l| !l.items.is_empty()) {
            return false;
        }
        let (_, oldest) = self.shared.ticket_marks();
        if oldest != u64::MAX {
            return false;
        }
        let jobs = lock(&self.shared.jobs);
        jobs.queue.is_empty() && jobs.idle >= jobs.threads.len()
    }

    fn reclaim_targets_idle(&mut self, why: &'static str) -> (u64, u64) {
        self.drain(why);
        let d = &self.shared.gpu.device;
        {
            let _submit = crate::guest::core_memory::queue_idle_lock();
            unsafe {
                let _ = d.queue_wait_idle(self.shared.gpu.queue);
                if let Some((queue, _)) = self.shared.gpu.lanes {
                    let _ = d.queue_wait_idle(queue);
                }
            }
        }
        let drop_retired_now = self.all_recorders_and_lanes_idle();
        if drop_retired_now {
            self.retired.clear();
        } else {
            self.free_views();
        }
        let reclaimed = self.owner.reclaim_gone_targets_idle(why, drop_retired_now);
        if !drop_retired_now {
            let deferred = std::mem::take(&mut lock(&self.shared.records).retired);
            if !deferred.is_empty() {
                let (ticket, _) = self.shared.ticket_marks();
                self.retired.push_back(Retired {
                    ticket,
                    batch: self.next - 1,
                    _views: deferred,
                });
            }
        }
        reclaimed
    }

    /// Takes note of what the GPU finished.
    fn settle(&mut self) {
        let done = self.shared.retired.load(Ordering::Acquire);
        if done == self.settled {
            return;
        }
        let previous = self.shared.pace.previous.load(Ordering::Relaxed);
        if self.settled < previous && done >= previous && super::pace::enabled() {
            // The reserve group is now running. Pair with the admission
            // check under jobs so a recorder cannot miss this wakeup.
            let jobs = lock(&self.shared.jobs);
            if !jobs.queue.is_empty() && jobs.idle != 0 {
                self.shared.work.notify_all();
            }
        }
        self.settled = done;
        self.book.retire(done);
        while self.asides.front().is_some_and(|&seq| seq <= done) {
            self.asides.pop_front();
        }
        while self.in_flight.front().is_some_and(|&last| last <= done) {
            self.in_flight.pop_front();
        }
        while self.frames.front().is_some_and(|&last| last <= done) {
            self.frames.pop_front();
            self.shared.stats.frames_done.fetch_add(1, Ordering::Relaxed);
        }
        self.free_views();
    }

    /// Views go when no recording and no batch from before their retirement
    /// is left.
    fn free_views(&mut self) {
        if self.retired.is_empty() {
            return;
        }
        let (_, oldest) = self.shared.ticket_marks();
        let mut freed = false;
        while self
            .retired
            .front()
            .is_some_and(|retired| retired.ticket <= oldest && retired.batch <= self.settled)
        {
            self.retired.pop_front();
            freed = true;
        }
        if freed && bindless::spill_reclaim_on() {
            self.shared.gpu.trim_memory_blocks();
        }
    }

    /// Lets the oldest step that can go on go on. False when none can.
    fn advance(&mut self) -> bool {
        if self.shared.stopping() || self.owner.removed.load(Ordering::Acquire) {
            return false;
        }
        let mut heads: Vec<(u64, usize)> = self
            .lanes
            .iter()
            .enumerate()
            .filter_map(|(at, lane)| lane.items.front().map(|item| (item.id, at)))
            .collect();
        heads.sort_unstable();
        heads.into_iter().any(|(_, at)| self.head(at))
    }

    /// Tries the first step of a lane.
    fn head(&mut self, at: usize) -> bool {
        enum Do {
            Join(Box<Segment>),
            Next,
            Signal(Ref<Fence>, u64),
            Present(Ref<Resource>, Option<Ref<Resource>>, usize, u64),
            Pages(u64),
            Look(Wait, u64, Duration),
        }
        let lane = self.lanes[at].id;
        let now = Instant::now();
        let act = {
            let line = &mut self.lanes[at];
            let Some(item) = line.items.front_mut() else { return false };
            let since = *item.since.get_or_insert(now);
            match &item.step {
                Step::Record => match item.segments.pop_front() {
                    Some((segment, sent)) => {
                        self.shared.stats.part(Part::Queued, now.saturating_duration_since(sent));
                        Do::Join(segment)
                    }
                    None if item.recorded => Do::Next,
                    None => return false,
                },
                &Step::WaitValue { address, comparison, reference, wide } => {
                    Do::Look(Wait { address, comparison, reference, wide }, item.id, now - since)
                }
                Step::WaitFence(fence, value) => {
                    if fence.gpu_submitted_value() < *value {
                        return false;
                    }
                    line.needs = self.asides.back().copied().unwrap_or(0);
                    self.shared.stats.part(Part::GateFence, now - since);
                    let frame = self.shared.frame.load(Ordering::Relaxed);
                    if super::trace::scheduled(frame) {
                        eprintln!(
                            "oldwolf core2 schedule fence wait | frame={frame} lane={lane:#x} fence={:#x} value={value}",
                            std::ptr::from_ref(&**fence).addr()
                        );
                    }
                    Do::Next
                }
                Step::Signal(fence, value) => Do::Signal(fence.clone(), *value),
                Step::Present { source, over, hwnd, token } => Do::Present(source.clone(), over.clone(), *hwnd, *token),
                &Step::Pages(id) => Do::Pages(id),
            }
        };
        match act {
            Do::Join(segment) => {
                let since = self.lanes[at].items.front_mut().and_then(|item| item.since.replace(now));
                let stood = since.map_or(Duration::ZERO, |since| now - since);
                add(&self.shared.stats.gate_ns, stood);
                self.shared.stats.part(Part::GateRecord, stood);
                if let Err(error) = self.join(lane, segment) {
                    self.fail("batch", &error);
                }
                return true;
            }
            Do::Look(wait, id, waited) => {
                let met = self.met(at, &wait, id, waited);
                self.shared.stats.part(Part::Look, now.elapsed());
                if !met {
                    return false;
                }
                add(&self.shared.stats.gate_ns, waited);
                self.shared.stats.part(Part::GateValue, waited);
                self.book.unwatch(lane);
                if !self.asides.is_empty() {
                    let source = self.book.source(&wait, |batch| self.asides.contains(&batch));
                    let line = &mut self.lanes[at];
                    line.needs = line.needs.max(source);
                }
                let frame = self.shared.frame.load(Ordering::Relaxed);
                if super::trace::scheduled(frame) {
                    eprintln!(
                        "oldwolf core2 schedule wait | frame={frame} lane={lane:#x} address={:#x} compare={} reference={:#x}",
                        wait.address, wait.comparison, wait.reference
                    );
                }
            }
            Do::Signal(fence, value) => {
                // Work behind it on any queue is behind it on ours.
                fence.note_gpu_submitted(value);
                let frame = self.shared.frame.load(Ordering::Relaxed);
                if super::trace::scheduled(frame) {
                    eprintln!(
                        "oldwolf core2 schedule signal | frame={frame} lane={lane:#x} fence={:#x} value={value}",
                        std::ptr::from_ref(&*fence).addr()
                    );
                }
                let batch = self.batch(false);
                if super::trace::on() {
                    let work = batch.cmds.len();
                    super::trace::say(format_args!(
                        "signal queued | batch={} lane={lane:#x} fence={:#x} value={value} cmds={work}",
                        batch.seq,
                        std::ptr::from_ref(&*fence).addr(),
                    ));
                }
                batch.signals.push((fence, value));
            }
            Do::Present(source, over, hwnd, token) => self.present(&source, over.as_deref(), hwnd, token),
            Do::Pages(id) => {
                // What has joined so far uses the pages as they are, and
                // textures made from these addresses have other bytes next.
                self.flush();
                crate::guest::gpu_writes_queued(crate::guest::core_memory::bind_ordered(id).into_iter());
            }
            Do::Next => {}
        }
        self.lanes[at].items.pop_front();
        true
    }

    fn met(&mut self, at: usize, wait: &Wait, id: u64, waited: Duration) -> bool {
        let lane = self.lanes[at].id;
        self.book.watch(lane, *wait);
        match self.book.look(lane, wait, id, waited) {
            Look::Met => return true,
            Look::Passed => {
                self.lanes[at].needs = self.asides.back().copied().unwrap_or(0);
                let n = self.shared.stats.late_waits.fetch_add(1, Ordering::Relaxed) + 1;
                if n <= 8 || n.is_power_of_two() {
                    eprintln!(
                        "oldwolf core2 wait met by an earlier value | n={n} address={:#x} compare={} reference={:#x} waited_ms={}",
                        wait.address, wait.comparison, wait.reference, waited.as_millis()
                    );
                }
                return true;
            }
            Look::Unmet => {}
        }
        if scheduler::wait_give_up().is_some_and(|limit| waited >= limit) {
            eprintln!(
                "oldwolf core2 wait given up | address={:#x} compare={} reference={:#x} waited_ms={}",
                wait.address, wait.comparison, wait.reference, waited.as_millis()
            );
            scheduler::record_wait_stall(waited);
            self.lanes[at].needs = self.asides.back().copied().unwrap_or(0);
            return true;
        }
        let item = self.lanes[at].items.front_mut().expect("lane head");
        let next = if item.warned.is_zero() { Duration::from_millis(500) } else { item.warned * 4 };
        if waited >= next {
            item.warned = next;
            let current = super::super::Command::wait_load(wait.address, wait.wide);
            eprintln!(
                "oldwolf core2 wait pending | lane={lane:#x} address={:#x} compare={} reference={:#x} memory={current:x?} waited_ms={} class={} {}",
                wait.address,
                wait.comparison,
                wait.reference,
                waited.as_millis(),
                super::super::labels::wait_class(wait.address, wait.comparison, wait.reference, wait.wide),
                super::super::labels::describe(wait.address),
            );
        }
        false
    }

    /// The batch new work of the main queue goes into, behind batch `needs`
    /// of the other one. One that completes a fence takes no more: the title
    /// should not wait for what came later.
    fn work(&mut self, needs: u64) -> &mut Batch {
        if needs > self.behind && self.asides.contains(&needs) {
            self.behind = needs;
            self.shared.stats.behind_aside.fetch_add(1, Ordering::Relaxed);
            return self.push(false, needs);
        }
        let open = self.group.last().is_some_and(|batch| !batch.aside && batch.signals.is_empty());
        self.batch(!open)
    }

    /// The batch new work beside the main queue goes into. It is behind all
    /// there is on the main queue so far, with what brings textures and
    /// descriptors up to date for it.
    fn work_aside(&mut self) -> &mut Batch {
        // The head of a group is for the main queue.
        self.batch(false);
        if !self.group.last().is_some_and(|batch| batch.aside && batch.signals.is_empty()) {
            let needs = self.group.iter().rev().find(|batch| !batch.aside).map_or(0, |batch| batch.seq);
            self.asides.push_back(self.next);
            self.shared.stats.aside.fetch_add(1, Ordering::Relaxed);
            #[cfg(test)]
            super::ASIDE_EVER.fetch_add(1, Ordering::Relaxed);
            self.push(true, needs);
        }
        self.group.last_mut().expect("just made")
    }

    fn batch(&mut self, new: bool) -> &mut Batch {
        if new || self.group.is_empty() {
            return self.push(false, 0);
        }
        self.group.last_mut().expect("not empty")
    }

    fn push(&mut self, aside: bool, needs: u64) -> &mut Batch {
        if self.group.is_empty() {
            self.from = Instant::now();
            self.began = self.behind;
        }
        self.group.push(Batch {
            seq: self.next,
            aside,
            needs,
            cmds: Vec::new(),
            segments: Vec::new(),
            signals: Vec::new(),
            prepared: Vec::new(),
            refreshed: Vec::new(),
            mip_batch: None,
            prepare: Duration::ZERO,
            submit: Duration::ZERO,
            tail: None,
        });
        self.next += 1;
        self.group.last_mut().expect("just made")
    }

    /// A segment or a group is never left out as a draw is: the title waits for
    /// values it writes, and later work for the layouts and descriptors it brings.
    /// So all there is goes before this fails.
    fn command(&mut self) -> Result<vk::CommandBuffer> {
        let mut recover: Option<crate::copy_backing::MemoryRecover> = None;
        loop {
            let error = match self.open_command() {
                Ok(cmd) => {
                    if let Some(recover) = recover {
                        recover.log(None);
                    }
                    return Ok(cmd);
                }
                Err(error) => error,
            };
            if !crate::copy_backing::memory_recover_on()
                || !crate::copy_backing::allocation_error(&error)
                || self.shared.stopping()
            {
                return Err(error);
            }
            let shared = self.shared;
            let state = recover.get_or_insert_with(|| crate::copy_backing::MemoryRecover::new(false));
            let again = state.step(
                || {
                    shared.wait_any_retire(Duration::from_millis(32));
                    crate::copy_backing::note_memory_wait(&error);
                },
                |stage| self.reclaim_memory_stage(stage, false),
            );
            if !again {
                state.log(Some("command_buffer"));
                return Err(error);
            }
        }
    }

    fn open_command(&mut self) -> Result<vk::CommandBuffer> {
        let pad = match &mut self.pad {
            Some(pad) => pad,
            empty @ None => empty.insert(self.shared.take_pad()?),
        };
        pad.open(&self.shared.gpu.device)
    }

    /// Puts a segment at the end of the queue.
    fn join(&mut self, lane: usize, mut segment: Box<Segment>) -> Result<()> {
        #[cfg(test)]
        {
            super::tests::disturb();
            super::tests::joined(lane, &segment);
        }
        let started = Instant::now();
        let shared = self.shared;
        let d = &shared.gpu.device;
        let aside = segment.aside;
        let mut needs = if aside { 0 } else { self.line(lane).needs };
        // Memory the GPU cannot reach in place is copied by the CPU in
        // between; that needs everything in front of it finished.
        let copies = std::mem::take(&mut segment.copies);
        let mut prepared = None;
        if !copies.is_empty() {
            self.drain("copy");
            prepared = Some(self.prepare_copies(copies, segment.commands == 1));
        }

        let mut lap = Instant::now();
        let mut wanted = std::mem::take(&mut segment.refresh);
        if super::written::at_segment() && (segment.draws != 0 || segment.mesh_draws != 0 || segment.dispatches != 0) {
            super::written::before_segment(shared, segment.frame);
        }
        let mut part = lap;
        did(Does::Heard, &mut part);
        shared.renew.take(&mut wanted);
        wanted.retain(|wanted| {
            Refresher::stale(&wanted.texture) || super::super::placed::heal() && wanted.texture.never_filled()
        });
        did(Does::Renew, &mut part);
        // Textures made ahead are wanted soon. Not in front of every segment:
        // the recorders stop each time for the tables.
        let soon = super::ahead::limit() != 0 && self.lazy_at.elapsed() >= Duration::from_millis(4);
        if !super::copies::on() && (std::mem::take(&mut self.lazy_open) || soon) {
            self.lazy_at = Instant::now();
            wanted.extend(self.refresher.lazy(shared, segment.frame, false));
        }
        shared.stats.lap(Part::Lazy, &mut lap);
        let mut decodes = std::mem::take(&mut segment.decodes);
        let orders = mesh::order::pick(&decodes, segment.frame, || {
            !wanted.is_empty() || decodes.iter().any(mesh::DecodeJob::needed)
        });
        decodes.retain(mesh::DecodeJob::needed);
        if segment.behind_store {
            for wanted in &wanted {
                if let Some(range) = wanted.texture.guest_range() {
                    let by_gpu = self.book.writes(range.start, range.end - range.start);
                    super::trace::renewed_behind_store("texture", range.start, by_gpu, || {
                        let desc = &wanted.texture.desc;
                        format!(
                            "frame={} lane={lane:#x} {}x{} format={} first=[{}] {}",
                            segment.frame,
                            desc.width,
                            desc.height,
                            desc.format,
                            segment.shaders[0].as_deref().unwrap_or("none"),
                            wanted.texture.state(),
                        )
                    });
                }
            }
        }
        if !wanted.is_empty() || !decodes.is_empty() || !orders.is_empty() {
            let fast_watch = crate::live::on(crate::live::Id::FastCoreWatch);
            if wanted.iter().any(|wanted| {
                let gpu_wrote = || wanted.texture.guest_range().is_some_and(|r| self.book.writes(r.start, r.end - r.start));
                if fast_watch {
                    gpu_wrote() && wanted.texture.read_by_cpu(self.owner)
                } else {
                    wanted.texture.read_by_cpu(self.owner) && gpu_wrote()
                }
            }) {
                self.drain("texture");
            }
            // Not all of them were waited for: some are only wanted soon.
            let from_aside = if self.asides.is_empty() {
                0
            } else if decodes.is_empty() && orders.is_empty() {
                let ranges = wanted.iter().filter_map(|wanted| wanted.texture.guest_range());
                let of = |batch| self.asides.contains(&batch);
                ranges.map(|r| self.book.newest_write(r.start, r.end - r.start, of)).max().unwrap_or(0)
            } else {
                self.asides.back().copied().unwrap_or(0)
            };
            if wanted.len() + decodes.len() >= LONG
                && crate::live::on(crate::live::Id::CardFed)
                && self.group.iter().any(|batch| !batch.cmds.is_empty())
                && self.on_card() < 2
            {
                // The card would wait for all of this.
                DOES[Does::Fed as usize].fetch_add(1, Ordering::Relaxed);
                self.flush();
                lap = Instant::now();
            }
            let cmd = self.command()?;
            let lock_short = crate::live::on(crate::live::Id::OrderLockShort);
            let refreshed = {
                let mut part = Instant::now();
                let _mappings = (!lock_short).then(victory_hle::oldwolf_graphics::lock_title_memory);
                did(Does::TitleLock, &mut part);
                shared.stats.lap(Part::Mappings, &mut lap);
                let _guard = bindless::RecordingGuard::new();
                unsafe { full_barrier(d, cmd) };
                let (count, refreshed) = self.refresher.record(shared, cmd, wanted, lock_short);
                shared.stats.refreshed.fetch_add(count as u64, Ordering::Relaxed);
                refreshed
            };
            let mut bound = vk::Pipeline::null();
            let mut part = Instant::now();
            for decode in &decodes {
                // SAFETY: behind the barrier above, and the one below makes
                // it visible. The segment keeps the buffers.
                unsafe { decode.record(d, cmd, &mut bound) };
            }
            for order in &orders {
                // SAFETY: as above; none is one of `decodes`.
                unsafe { order.record(d, cmd, &mut bound) };
            }
            did(Does::Meshes, &mut part);
            shared.stats.decoded.fetch_add(decodes.len() as u64, Ordering::Relaxed);
            let ended = unsafe {
                full_barrier(d, cmd);
                d.end_command_buffer(cmd)
            };
            #[cfg(test)]
            let ended = if super::tests::throw_away() { Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY) } else { ended };
            let (cmds, refreshed) = match ended {
                Ok(()) => (vec![cmd], vec![refreshed]),
                Err(error) => {
                    self.refresh_again(error, refreshed, &decodes, &orders, lock_short).context("texture refresh once more")?
                }
            };
            needs = needs.max(from_aside);
            let batch = self.work(needs);
            batch.cmds.extend(cmds);
            batch.refreshed.extend(refreshed);
            shared.stats.lap(Part::Refresh, &mut lap);
        }

        let step = self.step;
        let seq = if aside { self.work_aside().seq } else { self.work(needs).seq };
        if aside {
            self.line(lane).needs = seq;
        }
        for resource in &segment.written {
            resource.mark_guest_gpu_written();
        }
        for done in &segment.native {
            done.publish_layout_state();
        }
        for done in &segment.dispatched {
            done.publish_layout_state();
        }
        let writes = segment
            .memory_writes
            .iter()
            .copied()
            .chain(segment.title_writes.iter().map(|write| (write.address, write.bytes)));
        crate::guest::gpu_writes_queued_from_card(writes);
        shared.stats.lap(Part::Marks, &mut lap);
        for &(address, bytes) in &segment.memory_writes {
            self.book.write(address, bytes, seq);
        }
        if super::trace::on() {
            for &(address, bytes) in &segment.memory_writes {
                super::trace::say(format_args!(
                    "buffer copy | batch={seq} lane={lane:#x} frame={} address={address:#x} bytes={bytes:#x} {}",
                    segment.frame,
                    crate::guest::core_memory::describe(address, bytes),
                ));
            }
        }
        if super::trace::scheduled(segment.frame) {
            let mut writes = String::new();
            for write in &segment.title_writes {
                use std::fmt::Write;
                let _ = write!(writes, " {:#x}={:x?}", write.address, write.value.unwrap_or(0));
            }
            eprintln!(
                "oldwolf core2 schedule join | frame={} lane={lane:#x} number={} batch={seq} cut={} commands={} draws={} dispatches={} writes=[{}]",
                segment.frame, segment.number, segment.cut, segment.commands, segment.draws, segment.dispatches, writes.trim_start(),
            );
        }
        for write in &segment.title_writes {
            super::trace::queued(seq, lane, segment.frame, write);
            self.book.store(write.address, write.bytes, write.value, seq, step);
        }
        shared.stats.lap(Part::Book, &mut lap);
        shared.stats.stores.fetch_add(segment.title_writes.len() as u64, Ordering::Relaxed);
        shared.stats.segments.fetch_add(1, Ordering::Relaxed);
        shared.stats.commands.fetch_add(segment.commands as u64, Ordering::Relaxed);
        shared.metrics.note_frame_work(segment.draws, segment.mesh_draws, segment.dispatches);
        shared.metrics.add_record(segment.recorded_in);
        if segment.world_profile.is_some() {
            world_profile::note_submitted(segment.frame);
        }

        let for_cpu = !segment.host_ops.is_empty();
        let empty = !segment.title_writes.is_empty() && super::trace::stores() == 2;
        let mut readback = false;
        let body = segment.slot.cmd;
        let batch = self.group.last_mut().expect("has its place");
        debug_assert_eq!((batch.aside, batch.seq), (aside, seq));
        match prepared {
            Some(Ok((before, after, prepared))) => {
                let (list, used) = prepared.commands(before, body, after);
                batch.cmds.extend_from_slice(&list[used]);
                readback = prepared.has_gpu_writes();
                batch.prepared.push(prepared);
            }
            // What the copy was for is lost, the rest of the frame is not.
            Some(Err(error)) => eprintln!("oldwolf core2 copy prepare failed | lane={lane:#x} {error:#}"),
            None => batch.cmds.push(body),
        }
        batch.prepare += started.elapsed();
        batch.segments.push(segment);
        self.segments += 1;
        if for_cpu || readback {
            self.drain(if for_cpu { "host store" } else { "copy" });
        } else if empty {
            self.drain("store mode 2");
        } else if self.segments >= GROUP_SEGMENTS {
            self.flush();
        }
        Ok(())
    }

    /// The end of the command buffer with these copies and decodes failed: the
    /// driver ran out of something while it recorded them. The card never gets
    /// that one. The same goes into new ones, the copies few at a time, and what
    /// does not go alone is left out: a picture is wrong, and the game goes on.
    fn refresh_again(
        &mut self,
        error: vk::Result,
        lost: Refreshed,
        decodes: &[mesh::DecodeJob],
        orders: &[mesh::order::OrderJob],
        lock_short: bool,
    ) -> Result<(Vec<vk::CommandBuffer>, Vec<Refreshed>)> {
        let shared = self.shared;
        let d = &shared.gpu.device;
        let textures = lost.lost(shared);
        let (mut cmds, mut kept) = (Vec::new(), Vec::new());
        if !decodes.is_empty() || !orders.is_empty() {
            // A draw reads counts from memory that only these write: without
            // them nothing may go on.
            let cmd = self.command()?;
            let mut bound = vk::Pipeline::null();
            // SAFETY: as in `join`.
            unsafe {
                full_barrier(d, cmd);
                decodes.iter().for_each(|decode| decode.record(d, cmd, &mut bound));
                orders.iter().for_each(|order| order.record(d, cmd, &mut bound));
                full_barrier(d, cmd);
                d.end_command_buffer(cmd).context("end decodes")?;
            }
            cmds.push(cmd);
        }
        let mut tries = 0;
        let left = in_parts(&textures, AGAIN_AT_ONCE, |part| {
            tries += 1;
            let cmd = self.command()?;
            let wanted = part.iter().map(|texture| Refresh { texture: texture.clone(), view: None, why: Why::Retried });
            let refreshed = {
                let _mappings = (!lock_short).then(victory_hle::oldwolf_graphics::lock_title_memory);
                let _guard = bindless::RecordingGuard::new();
                // SAFETY: `cmd` is open, and `kept` lives until the card is past it.
                unsafe { full_barrier(d, cmd) };
                self.refresher.record(shared, cmd, wanted.collect(), lock_short).1
            };
            let ended = unsafe {
                full_barrier(d, cmd);
                d.end_command_buffer(cmd)
            };
            if ended.is_err() {
                refreshed.lost(shared);
                return Ok(false);
            }
            cmds.push(cmd);
            kept.push(refreshed);
            Ok(true)
        })?;
        left.iter().for_each(|texture| texture.give_copy_up());
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            eprintln!(
                "oldwolf core2 texture refresh recorded once more | n={n} error={error:?} textures={} decodes={} orders={} tries={tries} left_out={} | the most behind one barrier since the start={}",
                textures.len(), decodes.len(), orders.len(), left.len(),
                crate::record::MOST_TOGETHER.load(Ordering::Relaxed),
            );
        }
        Ok((cmds, kept))
    }

    fn prepare_copies(
        &mut self,
        copies: crate::copy_backing::Batch,
        single: bool,
    ) -> Result<(vk::CommandBuffer, vk::CommandBuffer, crate::copy_backing::Prepared)> {
        let shared = self.shared;
        let pad = match &mut self.pad {
            Some(pad) => pad,
            empty @ None => empty.insert(shared.take_pad()?),
        };
        let before = pad.next(&shared.gpu.device)?;
        let after = pad.next(&shared.gpu.device)?;
        let _mappings = victory_hle::oldwolf_graphics::lock_title_memory();
        let mut staging = std::mem::take(&mut *lock(&shared.copy_staging));
        let prepared = copies.prepare(&shared.gpu, before, after, &mut staging, None, single);
        // The retire thread wants it, and below that one is waited for.
        drop(_mappings);
        return_copy_staging(&shared.copy_staging, staging, &shared.gpu);
        match prepared {
            Ok(prepared) => Ok((before, after, prepared)),
            Err(error) => {
                if crate::image_memory::scratch_budget() && crate::copy_backing::allocation_error(&error) {
                    if crate::copy_backing::memory_recover_on() {
                        let mut recover = crate::copy_backing::MemoryRecover::new(true);
                        let _ = recover.step(
                            || {},
                            |stage| self.reclaim_memory_stage(stage, false),
                        );
                        recover.log(Some("copy_prepare"));
                    } else {
                        self.free_memory();
                        crate::copy_backing::note_memory_wait(&error);
                    }
                }
                Err(error)
            }
        }
    }

    fn free_memory(&self) {
        self.shared.arenas.trim_all();
        trim_copy_staging(&self.shared.copy_staging, 0, &self.shared.gpu);
        crate::copy_backing::reclaim_idle_buffers();
        self.shared.gpu.trim_memory_blocks();
    }

    /// Sends the group. The first command buffer brings descriptors and new
    /// images up to date for all of it.
    fn flush(&mut self) {
        if let Err(error) = self.send_group() {
            self.fail("submit", &error);
        }
    }

    fn send_group(&mut self) -> Result<()> {
        let shared = self.shared;
        let gpu = &shared.gpu;
        let d = &gpu.device;
        if self.group.is_empty() && !gpu.births.any() && !super::super::mip_events::has_pending_ops() {
            return Ok(());
        }
        self.owner.show_targets_again();
        let started = Instant::now();
        let first = {
            self.batch(false);
            self.group[0].seq
        };
        // Materialize mip-event images BEFORE `gpu.births.record` so every new
        // mip image gets its UNDEFINED -> GENERAL birth transition at the head.
        let mip_prepared = super::super::mip_events::prepare_ops(gpu);
        // Before the births: the images they lie in begin there.
        let tails = shared.tails.take();
        let copies = shared.ready.take();
        let small = !tails.is_empty() || !copies.is_empty();
        let works = self.group.iter().any(|batch| !batch.cmds.is_empty())
            || gpu.births.any()
            || small
            || mip_prepared.is_some()
            || self.refresher.unsettled();
        let mut tail = Tail::default();
        if works {
            let head = self.command()?;
            // SAFETY: `head` goes in front of every command buffer of the
            // group, and no other thread submits.
            let mut lap = Instant::now();
            let born = unsafe { gpu.births.record(d, head, first) };
            shared.stats.births.fetch_add(born as u64, Ordering::Relaxed);
            shared.stats.lap(Part::Births, &mut lap);
            let mip_batch = match mip_prepared {
                Some(mut prepared) => {
                    super::super::mip_events::publish_ready_shows(self.owner, &mut prepared);
                    unsafe { super::super::mip_events::record_ops(d, head, first, prepared) }
                }
                None => None,
            };
            let mip_recorded = mip_batch.as_ref().is_some_and(|b| b.wrote_cmd);
            if let Some(batch) = mip_batch {
                self.group[0].mip_batch = Some(batch);
            }
            let filled = !tails.is_empty();
            if filled {
                let lock_short = crate::live::on(crate::live::Id::OrderLockShort);
                let _mappings = (!lock_short).then(victory_hle::oldwolf_graphics::lock_title_memory);
                let _guard = bindless::RecordingGuard::new();
                // SAFETY: `head` is open and goes in front of the whole group.
                unsafe { full_barrier(d, head) };
                let refreshed = self.refresher.tails(head, tails, lock_short);
                unsafe { full_barrier(d, head) };
                self.group[0].refreshed.push(refreshed);
                shared.stats.lap(Part::Refresh, &mut lap);
            }
            self.refresher.settle();
            let described = unsafe { self.descriptors(head, &mut tail) }?;
            shared.stats.lap(Part::Descriptors, &mut lap);
            unsafe { d.end_command_buffer(head) }.context("end group head")?;
            // Behind the births, which are of their images too.
            for copies in copies {
                self.group[0].cmds.insert(0, copies.cmd);
                self.group[0].refreshed.extend(copies.kept);
            }
            if born != 0 || described || filled || mip_recorded {
                self.group[0].cmds.insert(0, head);
            }
            if let Some(cmd) = self.usage(&mut tail)? {
                self.work(0).cmds.push(cmd);
            }
            shared.stats.lap(Part::Usage, &mut lap);
        }
        // What the title rewrote in its descriptors and what the shaders used
        // is not for work still beside the main queue.
        let before = self.asides.iter().rev().copied().find(|&seq| seq < first).unwrap_or(0);
        if before > self.began && (crate::live::int(crate::live::Id::SideQueue) < 2 || small) {
            self.group[0].needs = before;
            self.behind = self.behind.max(before);
            shared.stats.behind_aside.fetch_add(1, Ordering::Relaxed);
        }
        let last = self.group.last().expect("a batch").seq;
        if crate::fault::strict_lifetime() {
            let mut lap = Instant::now();
            // Everyone who writes to the tables sends it before letting them
            // go, so there is hardly ever something left. Taking them alone
            // waits for every recorder to be through with its segment.
            let nothing = crate::live::on(crate::live::Id::Core2FlushPending)
                && !self.owner.views.read().unwrap_or_else(|e| e.into_inner()).has_pending();
            if !nothing {
                self.owner.views.lock().unwrap_or_else(|e| e.into_inner()).flush();
            }
            shared.stats.lap(Part::OrderTables, &mut lap);
        }

        let cmds: Vec<Vec<_>> = self
            .group
            .iter()
            .map(|batch| {
                batch.cmds.iter().map(|&cmd| vk::CommandBufferSubmitInfo::default().command_buffer(cmd)).collect()
            })
            .collect();
        let signals: Vec<_> = self
            .group
            .iter()
            .map(|batch| {
                [vk::SemaphoreSubmitInfo::default()
                    .semaphore(if batch.aside { shared.done_aside } else { shared.done })
                    .value(batch.seq)
                    .stage_mask(S::ALL_COMMANDS)]
            })
            .collect();
        let waits: Vec<Vec<_>> = self
            .group
            .iter()
            .map(|batch| {
                let other = if batch.aside { shared.done } else { shared.done_aside };
                (batch.needs != 0)
                    .then(|| {
                        vk::SemaphoreSubmitInfo::default().semaphore(other).value(batch.needs).stage_mask(S::ALL_COMMANDS)
                    })
                    .into_iter()
                    .collect()
            })
            .collect();
        let infos: Vec<_> = cmds
            .iter()
            .zip(&signals)
            .zip(&waits)
            .map(|((cmds, signal), wait)| {
                vk::SubmitInfo2::default()
                    .command_buffer_infos(cmds)
                    .signal_semaphore_infos(signal)
                    .wait_semaphore_infos(wait)
            })
            .collect();
        let mut part = Instant::now();
        crate::guest::core_textures::wait_armed();
        did(Does::Armed, &mut part);
        if let Some(dry) = lock(&shared.dry_since).take()
            && shared.retired.load(Ordering::Acquire) == shared.submitted.load(Ordering::Acquire)
        {
            let add = |what: Does, n: u64| DOES[what as usize].fetch_add(n, Ordering::Relaxed);
            add(Does::Dry, dry.elapsed().as_nanos() as u64);
            add(Does::DryInHand, dry.max(self.from).elapsed().as_nanos() as u64);
            add(Does::DryTimes, 1);
        }
        let submitting = Instant::now();
        // Batches in a row for one queue go together; what one waits for on
        // the other queue went before it.
        let mut from = 0;
        let mut submit_recover: Option<crate::copy_backing::MemoryRecover> = None;
        while from < infos.len() {
            let aside = self.group[from].aside;
            let to = from + self.group[from..].iter().take_while(|batch| batch.aside == aside).count();
            // SAFETY: every handle lives until the retire thread sees `last`.
            let sent = unsafe {
                if aside {
                    let end = self.group[to - 1].seq;
                    crate::copy_backing::submit_aside(gpu, &infos[from..to], shared.done_aside, end)
                } else {
                    crate::copy_backing::submit_infos(gpu, &infos[from..to], vk::Fence::null())
                }
            };
            match sent {
                Ok(()) => {
                    if let Some(recover) = submit_recover.take() {
                        recover.log(None);
                    }
                    from = to;
                }
                Err(
                    error @ (vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
                ) if !shared.stopping() => {
                    let err = anyhow::Error::from(error);
                    let recover = submit_recover
                        .get_or_insert_with(|| crate::copy_backing::MemoryRecover::new(false));
                    let keep_trying = recover.step(
                        || {
                            let _ = shared.arenas.trim_all();
                            let _ = trim_copy_staging(&shared.copy_staging, 0, &shared.gpu);
                            crate::copy_backing::reclaim_idle_buffers();
                            shared.gpu.trim_memory_blocks();
                            shared.wait_any_retire(Duration::from_millis(32));
                            crate::copy_backing::note_memory_wait(&err);
                        },
                        |stage| self.reclaim_memory_stage(stage, false),
                    );
                    if !keep_trying {
                        // Never without it: the title waits for what this work
                        // writes, and the first transitions, copies and descriptors
                        // of its head are nowhere else. All over again after a while.
                        recover.log(Some("nothing (the submission waits)"));
                        submit_recover = None;
                        shared.wait_any_retire(Duration::from_millis(250));
                    }
                }
                Err(error) => {
                    if error == vk::Result::ERROR_DEVICE_LOST {
                        gpu.faults.report("vkQueueSubmit2(core2)", |out| {
                            for segment in self.group.iter().flat_map(|batch| &batch.segments) {
                                let _ = writeln!(
                                    out,
                                    "title frame={} segment={} commands={} first=[{}]",
                                    segment.frame,
                                    segment.number,
                                    segment.commands,
                                    segment.shaders[0].as_deref().unwrap_or("none")
                                );
                            }
                        });
                    }
                    return Err(error).context("vkQueueSubmit2");
                }
            }
        }
        let submit = submitting.elapsed();
        shared.pace.previous.store(shared.submitted.load(Ordering::Relaxed), Ordering::Relaxed);
        shared.submitted.store(last, Ordering::Release);
        shared.stats.groups.fetch_add(1, Ordering::Relaxed);
        shared.stats.batches.fetch_add(self.group.len() as u64, Ordering::Relaxed);
        add(&shared.stats.submit_ns, submit);
        shared.stats.part(Part::Submit, submitting.elapsed());
        shared.metrics.note_submit_start(self.in_flight.len());
        shared.metrics.note_async_submit();
        shared.metrics.add_prepare(submitting - started);
        shared.metrics.add_submit_wait(started.elapsed());
        if let Some(arenas) = &mut tail.arenas {
            arenas.mark_gpu_submitted();
        }
        tail.pad = self.pad.take();
        let mut group = std::mem::take(&mut self.group);
        self.segments = 0;
        self.lazy_open = true;
        for batch in &mut group {
            batch.submit = submit;
        }
        group.last_mut().expect("a batch").tail = Some(tail);
        self.in_flight.push_back(last);
        self.sent = Instant::now();
        lock(&shared.batches).0.extend(group);
        shared.batched.notify_one();
        Ok(())
    }

    /// Copies the descriptor records written since the last group. They are
    /// taken into a buffer of this group first: the title goes on writing
    /// descriptors while the GPU gets here.
    ///
    /// SAFETY: `cmd` is open and is the first of the group.
    unsafe fn descriptors(&mut self, cmd: vk::CommandBuffer, tail: &mut Tail) -> Result<bool> {
        let shared = self.shared;
        let owner = self.owner;
        let gpu = &shared.gpu;
        let d = &gpu.device;
        let mut arena: Option<Buffer> = None;
        let mut plain: Option<Buffer> = None;
        let mut desc_recover: Option<crate::copy_backing::MemoryRecover> = None;
        let (mut no_memory, mut wrote) = (false, false);
        let (regions, records, usage, clear, retired) = loop {
            let _views = owner.views.read().unwrap_or_else(|e| e.into_inner());
            let mut native = shared.records.lock().unwrap_or_else(|e| e.into_inner());
            native.arena = None;
            native.shared_copy = false;
            let regions = native.take_dirty();
            let bytes: u64 = regions.iter().map(|region| region.size).sum();
            let clear = native.usage.is_some() && !native.usage_cleared;
            let records = native.records.map(|(_, card)| card);
            if bytes == 0 || records.is_none() {
                native.usage_cleared |= clear;
                break (Vec::new(), records, native.usage.clone(), clear, std::mem::take(&mut native.retired));
            }
            let room = |buffer: &Option<Buffer>| buffer.as_ref().is_some_and(|buffer| buffer.size >= bytes);
            if !room(&arena) && !room(&plain) {
                if let Some(small) = arena.take() {
                    hold(shared, &mut tail.arenas, small);
                }
                arena = shared.arenas.try_acquire(bytes, &owner.removed);
            }
            if no_memory && !room(&arena) && !room(&plain)
                && let Some(card) = records
            {
                // The command buffer takes the bytes itself. Without them the
                // group would read what was in its descriptors before.
                unsafe { full_barrier(d, cmd) };
                for region in &regions {
                    // SAFETY: a region is inside the records.
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            (native.records_host + region.src_offset as usize) as *const u8,
                            region.size as usize,
                        )
                    };
                    for (at, part) in (region.dst_offset..).step_by(UPDATE_AT_ONCE).zip(bytes.chunks(UPDATE_AT_ONCE)) {
                        unsafe { d.cmd_update_buffer(cmd, card, at, part) };
                    }
                }
                wrote = true;
                native.usage_cleared |= clear;
                break (Vec::new(), records, native.usage.clone(), clear, std::mem::take(&mut native.retired));
            }
            let Some(target) = arena.as_ref().filter(|b| b.size >= bytes).or(plain.as_ref().filter(|b| b.size >= bytes))
            else {
                // Memory is made without the locks held, then we look again.
                native.restore_dirty(&regions, false);
                drop(native);
                drop(_views);
                arena = shared.arenas.acquire(bytes, &owner.removed);
                if arena.is_none() {
                    match Buffer::new(gpu, bytes.next_power_of_two(), Placement::Mapped).context("descriptor snapshot") {
                        Ok(buf) => {
                            if let Some(recover) = desc_recover.take() {
                                recover.log(None);
                            }
                            plain = Some(buf);
                        }
                        Err(error)
                            if crate::copy_backing::memory_recover_on()
                                && crate::copy_backing::allocation_error(&error) =>
                        {
                            let recover = desc_recover.get_or_insert_with(|| {
                                crate::copy_backing::MemoryRecover::new(false)
                            });
                            let keep_trying = recover.step(
                                || {
                                    let _ = shared.arenas.trim_all();
                                    let _ = trim_copy_staging(&shared.copy_staging, 0, &shared.gpu);
                                    crate::copy_backing::reclaim_idle_buffers();
                                    shared.gpu.trim_memory_blocks();
                                    shared.wait_any_retire(Duration::from_millis(32));
                                    crate::copy_backing::note_memory_wait(&error);
                                },
                                |stage| self.reclaim_memory_stage(stage, false),
                            );
                            if !keep_trying {
                                recover.log(Some("nothing (descriptors go in the command buffer)"));
                                no_memory = true;
                            }
                        }
                        Err(error) => return Err(error),
                    }
                }
                continue;
            };
            let base = target.mapping().context("descriptor snapshot is not mapped")?.as_ptr().cast::<u8>();
            let mut packed = Vec::with_capacity(regions.len());
            let mut used = 0u64;
            for region in &regions {
                // SAFETY: a region is inside the records, and `used` stays
                // inside the target.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        (native.records_host + region.src_offset as usize) as *const u8,
                        base.add(used as usize),
                        region.size as usize,
                    );
                }
                packed.push(vk::BufferCopy { src_offset: used, dst_offset: region.dst_offset, size: region.size });
                used += region.size;
            }
            native.usage_cleared |= clear;
            break (packed, records, native.usage.clone(), clear, std::mem::take(&mut native.retired));
        };
        if !retired.is_empty() {
            let (ticket, _) = shared.ticket_marks();
            self.retired.push_back(Retired { ticket, batch: self.next - 1, _views: retired });
        }
        if let (Some(card), false) = (records, regions.is_empty()) {
            let from = arena.as_ref().or(plain.as_ref()).expect("snapshot buffer").handle;
            unsafe {
                full_barrier(d, cmd);
                d.cmd_copy_buffer(cmd, from, card, &regions);
            }
            wrote = true;
        }
        if let (Some((bits, _, bytes)), true) = (&usage, clear) {
            unsafe {
                full_barrier(d, cmd);
                d.cmd_fill_buffer(cmd, bits.handle, 0, *bytes, 0);
            }
            wrote = true;
        }
        if wrote {
            unsafe { full_barrier(d, cmd) };
        }
        if let Some(arena) = arena {
            hold(shared, &mut tail.arenas, arena);
        }
        tail._buffer = plain;
        Ok(wrote)
    }

    /// `MARKS_EVERY`: the shaders check the length of the use bits before they
    /// touch them, so with a short range they skip the read, the wait and the
    /// atomic. Bits set before stay until the next reading.
    fn marks(&mut self, frame: u64) {
        let every = crate::live::int(crate::live::Id::MarksEvery).max(0) as u64;
        let short = every > 1 && self.shared.streak.load(Ordering::Acquire) >= 2 && frame % every != 0;
        let (set, card, bytes) = {
            let native = lock(&self.shared.records);
            let Some((bits, _, bytes)) = &native.usage else { return };
            (native.usage_set, bits.handle, *bytes)
        };
        if self.marks_short == (set, short) {
            return;
        }
        self.marks_short = (set, short);
        let range = [vk::DescriptorBufferInfo::default().buffer(card).range(if short { 4 } else { bytes })];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(crate::spirv::lower::BINDING_USAGE)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&range);
        // SAFETY: same buffer and offset, only the length differs, and both
        // lengths are right for work that is still running.
        unsafe { self.shared.gpu.device.update_descriptor_sets(&[write], &[]) };
    }

    /// Reads the use bits back at the end of a group: at most one reading at
    /// a time, and one a frame once the world stands.
    fn usage(&mut self, tail: &mut Tail) -> Result<Option<vk::CommandBuffer>> {
        let shared = self.shared;
        let Some(last) = self.group.iter().rev().flat_map(|batch| batch.segments.iter().rev()).find(|s| s.has_native || !s.native.is_empty())
        else {
            return Ok(None);
        };
        let frame = last.frame;
        self.marks(frame);
        if !crate::image::lazy_textures_on()
            || !core_usage_readback()
            || shared.usage_in_flight.load(Ordering::Acquire)
            || shared.streak.load(Ordering::Acquire) >= 2 && self.usage_frame == frame
        {
            return Ok(None);
        }
        let Some((bits, readback, bytes)) = lock(&shared.records).usage.clone() else { return Ok(None) };
        let cmd = self.command()?;
        let d = &shared.gpu.device;
        let sync = |from: (S, A), to: (S, A)| {
            let scope = [vk::MemoryBarrier2::default()
                .src_stage_mask(from.0)
                .src_access_mask(from.1)
                .dst_stage_mask(to.0)
                .dst_access_mask(to.1)];
            unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&scope)) };
        };
        sync((S::ALL_COMMANDS, A::MEMORY_WRITE), (S::ALL_TRANSFER, A::TRANSFER_READ));
        let all = [vk::BufferCopy { src_offset: 0, dst_offset: 0, size: bytes }];
        unsafe { d.cmd_copy_buffer(cmd, bits.handle, readback.handle, &all) };
        sync((S::ALL_TRANSFER, A::TRANSFER_READ | A::TRANSFER_WRITE), (S::ALL_TRANSFER | S::HOST, A::TRANSFER_WRITE | A::HOST_READ));
        unsafe { d.cmd_fill_buffer(cmd, bits.handle, 0, bytes, 0) };
        sync((S::ALL_TRANSFER, A::TRANSFER_WRITE), (S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE));
        unsafe { d.end_command_buffer(cmd) }.context("end use bit reading")?;
        shared.usage_in_flight.store(true, Ordering::Release);
        self.usage_frame = frame;
        tail.usage = Some(Usage {
            buffer: readback,
            bytes,
            guard: UsageReadbackGuard(shared.usage_in_flight.clone()),
            frame,
        });
        Ok(Some(cmd))
    }

    /// Everything so far is done, the CPU part included. The rules keep
    /// this at zero per frame; it is here for what has no other way.
    fn drain(&mut self, why: &'static str) {
        self.flush();
        let started = Instant::now();
        let last = self.next - 1;
        let shared = self.shared;
        while shared.retired.load(Ordering::Acquire) < last
            && !shared.stopping()
            && !self.owner.removed.load(Ordering::Acquire)
        {
            std::thread::sleep(Duration::from_micros(100));
        }
        let waited = started.elapsed();
        shared.stats.drains.fetch_add(1, Ordering::Relaxed);
        add(&shared.stats.drain_ns, waited);
        self.outside += waited;
        shared.metrics.record_wait(why, waited);
        self.settle();
    }

    fn present(&mut self, source: &Ref<Resource>, over: Option<&Resource>, hwnd: usize, token: u64) {
        self.flush();
        self.frames.push_back(self.next - 1);
        if crate::live::on(crate::live::Id::Core2FrameStop) {
            self.drain("frame stop");
        }
        if self.owner.removed.load(Ordering::Acquire) {
            return;
        }
        if super::trace::on() {
            super::trace::say(format_args!("present | token={token}"));
        }
        let shared = self.shared;
        crate::loading::frame(shared.metrics.frame_draws());
        let started = Instant::now();
        let aside = super::ahead::throws_out();
        let result = {
            let mut queue = self.owner.native_queue.lock().unwrap_or_else(|e| e.into_inner());
            queue.present_over(source, over, hwnd).map(|()| {
                crate::status::count(&crate::status::FRAMES);
                shared.metrics.flush_into_native_queue(&mut queue);
                let evict = (!aside).then(Instant::now);
                let world = queue.on_present_with_idle(self.owner, false, !aside);
                super::ahead::count_out(super::ahead::OUT_PRESENT, evict);
                queue.record_title_frame(world);
                shared.frame.store(queue.frame_index, Ordering::Release);
                shared.streak.store(u64::from(queue.world_streak), Ordering::Release);
                victory_hle::oldwolf_graphics::begin_frame();
                if victory_hle::oldwolf_graphics::frames_begun() == 1 {
                    println!(
                        "oldwolf first title PresentX | frame_token={token} format={} size={}x{}",
                        source.desc.format, source.desc.width, source.desc.height
                    );
                }
                queue.frame_index
            })
        };
        match result {
            Ok(frame) => {
                if aside {
                    shared.ahead.throw_out(frame);
                }
                super::super::mip_events::on_present(frame);
                super::report(shared, frame);
            }
            Err(error) => {
                if !crate::image_memory::scratch_budget() || !crate::copy_backing::allocation_error(&error) {
                    self.owner.removed.store(true, Ordering::Release);
                }
                eprintln!("oldwolf core2 present failed | {error:#}");
            }
        }
        shared.arenas.trim_idle(Duration::from_secs(2));
        trim_copy_staging(&shared.copy_staging, 2, &shared.gpu);
        self.free_views();
        if crate::title_look::rescale_ready() {
            if let Ok(mut queue) = self.owner.native_queue.lock() {
                let _ = queue.present_black(hwnd);
            }
            self.reclaim_targets_idle("live rescale start");
            crate::title_look::begin_rescale(&shared.gpu, self.owner.active_target_stats());
        } else if crate::title_look::poll_rescale_done() {
            self.reclaim_targets_idle("live rescale finish");
            crate::title_look::finish_rescale(&shared.gpu, self.owner.active_target_stats());
        }
        self.outside += started.elapsed();
        shared.stats.part(Part::Present, started.elapsed());
    }

    fn fail(&mut self, what: &str, error: &anyhow::Error) {
        eprintln!("oldwolf core2 {what} failed | {error:#}");
        self.owner.removed.store(true, Ordering::Release);
    }

    /// The device is gone: nothing more goes to the GPU, and nothing of the
    /// title keeps waiting for it.
    fn give_up(&mut self) {
        let mut signals = Vec::new();
        for batch in self.drop_group() {
            signals.extend(batch);
        }
        for at in 0..self.lanes.len() {
            for item in std::mem::take(&mut self.lanes[at].items) {
                for (segment, _) in item.segments {
                    self.discard(segment);
                }
                match item.step {
                    Step::Signal(fence, value) => signals.push((fence, value)),
                    Step::Pages(id) => crate::guest::core_memory::forget_ordered(id),
                    _ => {}
                }
            }
        }
        for (fence, value) in signals {
            fence.set(value, "device removed");
        }
    }

    fn drop_group(&mut self) -> Vec<Vec<(Ref<Fence>, u64)>> {
        let group = std::mem::take(&mut self.group);
        self.segments = 0;
        group
            .into_iter()
            .map(|batch| {
                for segment in batch.segments {
                    self.discard(segment);
                }
                batch.signals
            })
            .collect()
    }

    /// A segment that never went to the GPU.
    fn discard(&self, segment: Box<Segment>) {
        self.shared.close_ticket(segment.ticket);
        self.shared.give_slot(segment.slot);
    }

    fn close(&mut self) {
        self.drop_group();
        for at in 0..self.lanes.len() {
            for item in std::mem::take(&mut self.lanes[at].items) {
                for (segment, _) in item.segments {
                    self.discard(segment);
                }
                if let Step::Pages(id) = item.step {
                    crate::guest::core_memory::forget_ordered(id);
                }
            }
        }
        if let Some(pad) = self.pad.take() {
            lock(&self.shared.pads).push(pad);
        }
        // Batches on the queue may still use the views.
        {
            let _submit = crate::guest::core_memory::queue_idle_lock();
            let _ = unsafe { self.shared.gpu.device.queue_wait_idle(self.shared.gpu.queue) };
            if let Some((queue, _)) = self.shared.gpu.lanes {
                let _ = unsafe { self.shared.gpu.device.queue_wait_idle(queue) };
            }
        }
        self.retired.clear();
    }
}

fn hold(shared: &Shared, arenas: &mut Option<ArenaHold>, buffer: Buffer) {
    arenas.get_or_insert_with(|| ArenaHold::new(shared.arenas.clone())).push(buffer);
}
