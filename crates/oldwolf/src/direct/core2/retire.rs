//! Behind the GPU: tells the title what is done and takes memory back.
//!
//! Nothing here decides order. What a later submission relies on was made
//! known when the work joined the queue; this thread only ends lives.

use std::{
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use ash::vk;

use super::{
    Part, Shared, add, go_first, lock,
    order::{Batch, Mail, Usage},
    record::Segment,
    super::{Device, NativeQueue, descriptors, draw_markers, indirect_guard},
};

/// Since the start, for the reports: use bits looked up, those of them with
/// the tables taken alone, and the nanoseconds the tables were held for that.
pub(super) static USE_BITS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Use bits looked up under one hold of the tables next to the recorders. Who
/// needs the tables alone waits that long, and recorders behind them too.
const USE_BITS_AT_ONCE: usize = 256;

/// GPU ticks of the last batch, for reports and for the gap to the next.
#[derive(Default)]
struct Clock {
    start: Option<u64>,
    end: Option<u64>,
    /// The next segment is the first of its group.
    group: bool,
}

/// The batch the card is asked for now, for who reports a lost device or a
/// picture that stands still.
struct InHand {
    seq: u64,
    aside: bool,
    segments: usize,
    commands: usize,
    frame: u64,
    first: Option<String>,
    last: Option<String>,
    since: Instant,
}

static IN_HAND: Mutex<Option<InHand>> = Mutex::new(None);

fn take_in_hand(batch: &Batch) {
    let held = InHand {
        seq: batch.seq,
        aside: batch.aside,
        segments: batch.segments.len(),
        commands: batch.segments.iter().map(|segment| segment.commands).sum(),
        frame: batch.segments.last().map_or(0, |segment| segment.frame),
        first: batch.segments.iter().find_map(|segment| segment.shaders[0].clone()),
        last: batch.segments.iter().rev().find_map(|segment| segment.shaders[1].clone()),
        since: Instant::now(),
    };
    *lock(&IN_HAND) = Some(held);
}

/// The oldest batch that is not known to be done, in a few words.
pub(super) fn in_hand() -> String {
    let Ok(held) = IN_HAND.try_lock() else { return "unfinished batch: not known".into() };
    match &*held {
        None => "no unfinished batch".into(),
        Some(held) => format!(
            "unfinished batch={}{} asked_for_ms={} frame={} segments={} commands={} first=[{}] last=[{}]",
            held.seq,
            if held.aside { " aside" } else { "" },
            held.since.elapsed().as_millis(),
            held.frame,
            held.segments,
            held.commands,
            held.first.as_deref().unwrap_or("none"),
            held.last.as_deref().unwrap_or("none")
        ),
    }
}

enum Waited {
    Done(Duration),
    /// The core stops, or the device is gone.
    Never,
}

pub(super) fn run(shared: &Arc<Shared>) {
    go_first();
    let mut clock = Clock::default();
    loop {
        let batch = {
            let mut batches = lock(&shared.batches);
            loop {
                if let Some(batch) = batches.0.pop_front() {
                    break batch;
                }
                if batches.1 {
                    return;
                }
                batches = shared.batched.wait(batches).unwrap_or_else(|e| e.into_inner());
            }
        };
        take_in_hand(&batch);
        let waited = wait(shared, &batch, &clock);
        if matches!(waited, Waited::Done(_)) {
            *lock(&IN_HAND) = None;
        }
        #[cfg(test)]
        super::tests::disturb();
        let behind = Instant::now();
        finish(shared, batch, waited, &mut clock);
        crate::guest::core_memory::clear_zeros(&shared.gpu);
        shared.stats.part(Part::Retire, behind.elapsed());
    }
}

fn wait(shared: &Shared, batch: &Batch, clock: &Clock) -> Waited {
    let d = &shared.gpu.device;
    let (semaphores, values) = ([if batch.aside { shared.done_aside } else { shared.done }], [batch.seq]);
    let info = vk::SemaphoreWaitInfo::default().semaphores(&semaphores).values(&values);
    let started = Instant::now();
    let mut timeouts = 0u64;
    loop {
        match unsafe { d.wait_semaphores(&info, Duration::from_secs(2).as_nanos() as u64) } {
            Ok(()) => return Waited::Done(started.elapsed()),
            Err(vk::Result::TIMEOUT) if shared.stopping() => return Waited::Never,
            Err(vk::Result::TIMEOUT) => {
                timeouts += 1;
                if timeouts == 1 || timeouts.is_multiple_of(15) {
                    for segment in &batch.segments {
                        eprintln!(
                            "oldwolf pending async title submission | frame={} elapsed_s={} seq={} cmds={}",
                            segment.frame,
                            timeouts * 2,
                            batch.seq,
                            segment.commands
                        );
                        unsafe {
                            segment.trace.report(
                                d,
                                segment.slot.timestamps,
                                clock.start,
                                segment.frame,
                                segment.commands,
                            );
                        }
                    }
                    draw_markers::report("pending core2 batch");
                    bad_counts(shared, batch, true);
                    crate::fence::dump_pending();
                }
            }
            Err(error) => {
                bad_counts(shared, batch, true);
                if error == vk::Result::ERROR_DEVICE_LOST {
                    shared.gpu.faults.report("vkWaitSemaphores(core2)", |out| {
                        for segment in &batch.segments {
                            let _ = writeln!(
                                out,
                                "title frame={} seq={} segment={} commands={}",
                                segment.frame, batch.seq, segment.number, segment.commands
                            );
                            unsafe {
                                segment.trace.write_report(
                                    out,
                                    d,
                                    segment.slot.timestamps,
                                    clock.start,
                                    segment.frame,
                                    segment.commands,
                                );
                            }
                        }
                    });
                } else {
                    draw_markers::report("core2 batch wait failed");
                }
                shared.owner().removed.store(true, Ordering::Release);
                eprintln!("oldwolf core2 vkWaitSemaphores failed | {error:?}");
                return Waited::Never;
            }
        }
    }
}

/// Prints the counts the indirect guard did not let through as they were.
fn bad_counts(shared: &Shared, batch: &Batch, hung: bool) {
    let frame = batch.segments.last().map_or(0, |segment| segment.frame);
    indirect_guard::flush_logs(shared.owner(), frame, hung);
}

fn finish(shared: &Shared, mut batch: Batch, waited: Waited, clock: &mut Clock) {
    let retiring = Instant::now();
    let done = match waited {
        Waited::Done(waited) => Some(waited),
        Waited::Never => None,
    };
    if let Some(waited) = done {
        if batch.tail.is_some() {
            bad_counts(shared, &batch, false);
        }
        super::super::graphics::native::flush_black_diag_logs();
        publish(shared, &mut batch, waited, clock);
        shared.metrics.add_batch();
        shared.metrics.add_fence(waited);
        shared.metrics.add_publish(retiring.elapsed());
        shared.metrics.add_submit_wait(waited + retiring.elapsed());
    }
    for (fence, value) in batch.signals.drain(..) {
        if super::trace::on() {
            super::trace::say(format_args!(
                "signal done | batch={} fence={:#x} value={value}",
                batch.seq,
                std::ptr::from_ref(&*fence).addr(),
            ));
        }
        fence.set(value, "CommandQueue::Signal");
    }
    // The CPU part of the batch is complete: a drain may go on.
    shared.retired.store(batch.seq, Ordering::Release);
    if shared.submitted.load(Ordering::Acquire) <= batch.seq {
        *lock(&shared.dry_since) = Some(Instant::now());
    }
    shared.send([Mail::Look]);

    let tail = batch.tail.take();
    clock.group = tail.is_some();
    let mut ended = Vec::with_capacity(batch.segments.len());
    for segment in batch.segments.drain(..) {
        for native in &segment.native {
            native.finish(done.is_some());
        }
        ended.push(segment.ticket);
        let Segment { slot, native, dispatched, written, keep, .. } = *segment;
        drop((native, dispatched, written, keep));
        if done.is_some() {
            shared.give_slot(slot);
        } else {
            // The GPU may still have it; the pools go with the device.
            lock(&shared.lost).push(slot);
        }
    }
    if done.is_some() {
        super::refresh::through(shared, &mut batch.refreshed);
    }
    if let Some(mip_batch) = batch.mip_batch.take() {
        super::super::mip_events::through(shared.owner(), batch.seq, mip_batch, done.is_some());
    }
    for refreshed in batch.refreshed {
        refreshed.give_pad(shared);
    }
    for ticket in ended {
        shared.close_ticket(ticket);
    }
    shared.gpu.births.retired(&shared.gpu, batch.seq);
    if let Some(mut tail) = tail {
        if let Some(pad) = tail.pad.take() {
            lock(&shared.pads).push(pad);
        }
        tail.arenas = None;
        if let Some(usage) = tail.usage.take()
            && done.is_some()
        {
            touched(shared, shared.owner(), usage);
        }
    }
    crate::guest::advance_fence_retire();
}

/// What the title may look at as soon as its fence says so.
fn publish(shared: &Shared, batch: &mut Batch, waited: Duration, clock: &mut Clock) {
    batch.segments.iter().for_each(|segment| super::super::ring::check(&segment.ring));
    let _mappings = (!batch.prepared.is_empty() || batch.segments.iter().any(|segment| !segment.host_ops.is_empty()))
        .then(victory_hle::oldwolf_graphics::lock_title_memory);
    for prepared in batch.prepared.drain(..) {
        let mut returned = Vec::new();
        prepared.complete(&mut returned);
        super::super::core_threads::return_copy_staging(&shared.copy_staging, returned, &shared.gpu);
    }
    let (prepare, submit) = (batch.prepare, batch.submit);
    for segment in &mut batch.segments {
        let end = times(shared, segment, clock, prepare, submit, waited);
        for write in &segment.title_writes {
            super::trace::done(batch.seq, write);
        }
        for &write in &segment.story {
            crate::guest::page_story::written(write, segment.lane, batch.seq);
        }
        crate::guest::gpu_writes_done(
            segment
                .memory_writes
                .iter()
                .copied()
                .chain(segment.title_writes.iter().map(|write| (write.address, write.bytes))),
        );
        super::super::writeback::landed(&segment.keep.writebacks);
        if !segment.host_ops.is_empty()
            && let Err(error) = unsafe { NativeQueue::publish_deferred_cpu_ops(&segment.host_ops, end, &[]) }
        {
            eprintln!("oldwolf core2 host store failed | {error:#}");
        }
    }
}

/// Reads the segment's GPU times; returns its end.
fn times(
    shared: &Shared,
    segment: &mut Segment,
    clock: &mut Clock,
    prepare: Duration,
    submit: Duration,
    waited: Duration,
) -> u64 {
    let gpu = &shared.gpu;
    let mask = u64::MAX >> (64 - gpu.timestamp_bits);
    let queries = segment.slot.timestamps;
    let mut stamps = [0u64; 2];
    let read = unsafe {
        gpu.device.get_query_pool_results(
            queries,
            0,
            &mut stamps,
            vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
        )
    };
    if read.is_err() {
        return 0;
    }
    let period = f64::from(gpu.timestamp_period);
    let ns = |ticks: u64| (ticks as f64 * period).round() as u64;
    let end = stamps[1] & mask;
    let spent = ns(stamps[1].wrapping_sub(stamps[0]) & mask);
    if segment.aside {
        add(&shared.stats.aside_ns, Duration::from_nanos(spent));
        shared.stats.queue(segment, spent);
        return timed(shared, segment, queries, stamps, spent, (prepare, submit, waited), end);
    }
    if let Some(last) = clock.end
        && std::mem::take(&mut clock.group)
        && stamps[0] & mask > last
    {
        let waited = ns((stamps[0] & mask) - last);
        crate::status::GPU_IDLE_NS.fetch_add(waited, std::sync::atomic::Ordering::Relaxed);
        add(&shared.stats.gpu_idle_ns, Duration::from_nanos(waited));
    }
    clock.start = Some(stamps[0]);
    clock.end = Some(end);
    shared.metrics.add_gpu_ns(spent);
    crate::status::GPU_BUSY_NS.fetch_add(spent, std::sync::atomic::Ordering::Relaxed);
    add(&shared.stats.gpu_ns, Duration::from_nanos(spent));
    shared.stats.queue(segment, spent);
    timed(shared, segment, queries, stamps, spent, (prepare, submit, waited), end)
}

/// What is said of a segment's times, on whichever queue it was.
fn timed(
    shared: &Shared,
    segment: &mut Segment,
    queries: vk::QueryPool,
    stamps: [u64; 2],
    spent: u64,
    (prepare, submit, waited): (Duration, Duration, Duration),
    end: u64,
) -> u64 {
    let gpu = &shared.gpu;
    let mask = u64::MAX >> (64 - gpu.timestamp_bits);
    let period = f64::from(gpu.timestamp_period);
    let ns = |ticks: u64| (ticks as f64 * period).round() as u64;
    if super::trace::scheduled(segment.frame) {
        eprintln!(
            "oldwolf core2 schedule time | frame={} number={} start_us={:.1} us={:.1}",
            segment.frame,
            segment.number,
            ns(stamps[0] & mask) as f64 / 1e3,
            spent as f64 / 1e3,
        );
    }
    let spent_ms = spent as f64 / 1e6;
    static SLOW: OnceLock<f64> = OnceLock::new();
    let slow = *SLOW.get_or_init(|| {
        std::env::var("OLDWOLF_SLOW_SUBMIT_MS")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(1000.0)
    });
    if slow > 0.0 && spent_ms >= slow {
        crate::hud::note_alert("SLOW SUBMIT", segment.frame, format!("GPU {spent_ms:.0}MS"));
        eprintln!(
            "oldwolf slow submit | frame={} batch={} fence_ms={:.1} gpu_ms={spent_ms:.1} cmds={} draws={} dispatches={} cut={} first=[{}] last=[{}]",
            segment.frame,
            segment.number,
            waited.as_secs_f64() * 1e3,
            segment.commands,
            segment.draws,
            segment.dispatches,
            segment.cut,
            segment.shaders[0].as_deref().unwrap_or("none"),
            segment.shaders[1].as_deref().unwrap_or("none"),
        );
        draw_markers::dump_range(
            &format!("slow batch={}", segment.number),
            segment.markers.0,
            segment.markers.1,
        );
    }
    segment.trace.completed_timing(gpu, queries, stamps, prepare, submit, waited, Duration::ZERO);
    if let Some(profile) = segment.world_profile.take() {
        profile.complete(segment.number, spent_ms);
    }
    end
}

/// Textures the shaders reached: the resident ones stay warm, the others
/// get an image with one of the next groups.
fn touched(shared: &Shared, owner: &Device, usage: Usage) {
    let mut slots: Vec<u32> = Vec::new();
    if let Some(at) = usage.buffer.mapping() {
        // SAFETY: the buffer is mapped, that long, and the GPU is done.
        let words = unsafe { std::slice::from_raw_parts(at.as_ptr().cast::<u64>(), (usage.bytes / 8) as usize) };
        for (index, &word) in words.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                slots.push(index as u32 * 64 + bits.trailing_zeros());
                bits &= bits - 1;
            }
        }
    }
    drop(usage.guard);
    super::refresh::show(owner, &descriptors::hold::sweep(owner));
    for texture in descriptors::hold::take_thawed(owner) {
        if texture.is_resident() && texture.has_old_bytes() {
            shared.renew.push_loaded(&texture, super::again::Why::Thawed);
        }
    }
    if slots.is_empty() {
        return;
    }
    let mut wanted = Vec::new();
    let seen_first = super::seen_first();
    // One that came by without a tail gets it now, for the next time.
    let tails = super::super::tails::on();
    let mut small = Vec::new();
    let mut reached = |view: &Arc<descriptors::View>, frame, by_card, wanted: &mut Vec<_>| {
        reached(view, frame, by_card, seen_first, wanted);
        if tails && !view.is_resident() && view.ask_tail_sampled() {
            small.push(view.clone());
        }
    };
    USE_BITS[0].fetch_add(slots.len() as u64, Ordering::Relaxed);
    if crate::live::on(crate::live::Id::Core2TablesOnce) {
        // Only a slot the tables have no image for needs them alone.
        let mut unknown = Vec::new();
        let mut replaced = Vec::new();
        let fresh = crate::live::on(crate::live::Id::TextureFresh) && descriptors::side_by_side();
        let far = super::far::on().then_some(&shared.far);
        let mut pages = Vec::new();
        for slots in slots.chunks(USE_BITS_AT_ONCE) {
            let views = owner.views.read().unwrap_or_else(|e| e.into_inner());
            let Some(records) = &views.bindless else { break };
            if let Some(far) = far {
                far.sampled(slots.iter().filter_map(|&slot| records.handle_of(slot)), usage.frame);
            }
            for &slot in slots {
                let at = records.handle_of(slot);
                if far.is_some() {
                    pages.extend(at.and_then(|at| super::far::page_of(&views, at)));
                }
                if let Some(at) = at.filter(|&at| views.replaced(at)) {
                    super::refresh::count_old(2, 1);
                    if let Some(was) = records.image_at(slot) {
                        let is = match views.inspect_slot(at) {
                            Some(descriptors::Slot::Image(view)) => Some(view),
                            _ => None,
                        };
                        super::far::name("sampled before", usage.frame, at, Some(&was), is.as_ref());
                    }
                    if fresh {
                        replaced.push(at);
                        continue;
                    }
                }
                match records.image_at(slot) {
                    Some(view) => reached(&view, usage.frame, true, &mut wanted),
                    None if at.is_some() => unknown.push(slot),
                    None => {}
                }
            }
        }
        if let Some(far) = far.filter(|_| !pages.is_empty()) {
            far.reached(&mut pages, usage.frame);
        }
        slots = unknown;
        if !replaced.is_empty() {
            // What is there now is what the next frame samples.
            let mut out = descriptors::Out::default();
            out.begin(crate::live::on(crate::live::Id::Core2FastSlots));
            let mut now = Vec::with_capacity(replaced.len());
            {
                let views = descriptors::shared(&owner.views);
                let mut cursor = descriptors::Cursor::new(&views, owner, &mut out);
                for at in replaced {
                    now.extend(cursor.sync(at, false).and_then(|(_, view)| view.cloned()));
                }
            }
            for view in now {
                reached(&view, usage.frame, false, &mut wanted);
            }
        }
    }
    if !slots.is_empty() {
        let held = slots.len() as u64;
        let mut views = owner.views.lock().unwrap_or_else(|e| e.into_inner());
        let alone = Instant::now();
        let mut synced = false;
        for slot in slots {
            let mut view = views.bindless.as_ref().and_then(|b| b.image_at(slot));
            if view.is_none()
                && let Some(at) = views.bindless.as_ref().and_then(|b| b.handle_of(slot))
            {
                views.sync(owner, at);
                synced = true;
                view = views.bindless.as_ref().and_then(|b| b.image_at(slot));
            }
            if let Some(view) = view {
                reached(&view, usage.frame, true, &mut wanted);
            }
        }
        if synced {
            views.flush();
        }
        drop(views);
        USE_BITS[1].fetch_add(held, Ordering::Relaxed);
        USE_BITS[2].fetch_add(alone.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    shared.ahead.give_tails(&mut small);
    if super::ahead::limit() != 0 {
        // Those without an image get it off the submit thread.
        let (ready, asked): (Vec<_>, Vec<_>) =
            wanted.into_iter().partition(|view| view.placed.as_ref().is_none_or(|texture| texture.is_resident()));
        wanted = ready;
        shared.ahead.ask(asked);
    }
    if !wanted.is_empty() {
        lock(if seen_first { &shared.seen } else { &shared.lazy }).extend(wanted);
        shared.ready.wake();
    }
}

/// A shader sampled `view` in `frame`. It is `wanted` when it has no image, or
/// not the bytes of now. Without `by_card` it sampled what was in the slot before,
/// and this one comes next.
fn reached(
    view: &Arc<descriptors::View>,
    frame: u64,
    by_card: bool,
    seen_first: bool,
    wanted: &mut Vec<Arc<descriptors::View>>,
) {
    let Some(texture) = &view.placed else {
        if let super::super::Allocation::GuestImage { state, .. } = &view.resource.allocation {
            state.sampled(&view.resource.device.gpu);
        }
        return;
    };
    let before = texture.last_used();
    texture.touch(frame);
    if !view.is_resident() {
        if !by_card {
            super::super::tails::BARE[5].fetch_add(1, Ordering::Relaxed);
        } else if texture.wait.begin() {
            super::super::tails::sampled(view);
            let why = if texture.standalone_sampled() { texture.ahead.missed() } else { 3 };
            super::ahead::MISSED[why].fetch_add(1, Ordering::Relaxed);
        }
    } else {
        texture.sampled_empty();
        if texture.ahead.done(texture.source_bytes()) {
            super::ahead::USED.fetch_add(1, Ordering::Relaxed);
            texture.first_sampled(frame.saturating_sub(before));
        }
    }
    if by_card && texture.is_frozen() && texture.needs_upload() {
        // In use itself, and not only for another one.
        texture.thaw();
    }
    let renew = !view.is_resident() || texture.needs_upload() || texture.needs_alias_rebind() || texture.written_unseen(frame);
    if !view.is_resident() && super::super::placed::heal() && texture.waits_for_memory(frame) {
        texture.sampled_missing(frame);
        return;
    }
    // In the line of those made ahead it may be, but now it is on the screen,
    // black or with the picture of before.
    let mark = || if seen_first { texture.try_mark_seen() } else { texture.try_mark_queued() };
    if renew && mark() {
        if view.is_resident() && texture.uploads() != 0 {
            super::refresh::count_old(0, 1);
            super::refresh::name_old(view, frame);
            super::written::sort_out(texture, frame, before);
            // The other ones may have been right when they were sampled.
            if texture.loaded_before(frame) {
                super::written::count(8);
            }
        }
        wanted.push(view.clone());
    }
}
