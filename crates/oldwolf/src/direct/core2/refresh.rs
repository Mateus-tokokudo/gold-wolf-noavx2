//! Textures made from title memory, refreshed in queue order.
//!
//! The console's texture units read title memory. We sample a detiled copy
//! of it, so the copy has to be made after everything that writes the
//! memory and before the work that samples it. Only the submit thread knows
//! both, so a recorder just says which textures its commands sample
//! ([`super::defer_refresh`]), and the detile goes into a command buffer of
//! its own right in front of the recorded one.

use std::{
    cell::RefCell,
    collections::VecDeque,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use ash::vk;

use crate::{memory::Buffer, record::Recording};

use super::{
    Shared,
    again::{self, Why},
    super::{Device, bindless, descriptors, placed},
};

/// A texture some recorded commands sample.
pub(super) struct Refresh {
    pub(super) texture: Arc<placed::Texture>,
    /// The descriptor to take back when the texture has no bytes yet.
    pub(super) view: Option<Arc<descriptors::View>>,
    pub(super) why: Why,
}

/// Since the start: textures sampled while their image had the bytes of
/// before, those given the new ones before that, and slots a shader used with
/// a descriptor the title had replaced.
pub(super) static OLD: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Textures whose descriptor the title has just written and whose image still
/// has the bytes of before. The title uses one piece of memory for one texture
/// after another; when both look alike it is the same [`placed::Texture`], with
/// the picture of the first. They are refreshed in front of the next segment,
/// whichever that is (`TEXTURE_FRESH`).
#[derive(Default)]
pub(super) struct Renew {
    any: std::sync::atomic::AtomicBool,
    list: std::sync::Mutex<Vec<Refresh>>,
}

impl Renew {
    pub(super) fn push(&self, view: &Arc<descriptors::View>) {
        if let Some(texture) = view.placed.as_ref().filter(|texture| texture.renew()) {
            let refresh = Refresh { texture: texture.clone(), view: Some(view.clone()), why: Why::Descriptor };
            super::lock(&self.list).push(refresh);
            self.any.store(true, Ordering::Release);
        }
    }

    /// The host has loaded something into the memory of this one, or `why`.
    pub(super) fn push_loaded(&self, texture: &Arc<placed::Texture>, why: Why) {
        if texture.renew() {
            super::lock(&self.list).push(Refresh { texture: texture.clone(), view: None, why });
            self.any.store(true, Ordering::Release);
        }
    }

    /// Moves them to `wanted`.
    pub(super) fn take(&self, wanted: &mut Vec<Refresh>) {
        if self.any.load(Ordering::Acquire) {
            let mut list = super::lock(&self.list);
            self.any.store(false, Ordering::Release);
            count_old(1, list.len());
            for refresh in &*list {
                refresh.texture.renewed();
            }
            wanted.append(&mut list);
        }
    }
}

pub(super) fn count_old(what: usize, n: usize) {
    OLD[what].fetch_add(n as u64, Ordering::Relaxed);
}

/// The textures behind the first of [`OLD`] since the last report, by address.
static NAMED: std::sync::Mutex<std::collections::BTreeMap<u64, Named>> = std::sync::Mutex::new(std::collections::BTreeMap::new());
/// As many as that are told apart.
const NAMED_AT_MOST: usize = 4096;

struct Named {
    times: u32,
    /// By the title's processor.
    drawn: bool,
    texture: String,
}

/// A shader sampled the picture of before of `view`. Those the title writes
/// every frame are left out: they would fill the list. Not the small ones with
/// rows that its processor draws: old by a frame, they hide what is in sight.
pub(super) fn name_old(view: &descriptors::View, frame: u64) {
    let Some(texture) = view.placed.as_ref() else { return };
    let drawn = view.resource.desc.height > 1 && super::super::tails::drawn_by_title(texture);
    if !drawn && texture.ages(frame).0 <= super::written::EVERY_FRAME {
        return;
    }
    let mut named = super::lock(&NAMED);
    if let Some(known) = named.get_mut(&texture.address()) {
        known.times += 1;
    } else if named.len() < NAMED_AT_MOST {
        let (desc, (copied, loaded)) = (&view.resource.desc, texture.ages(frame));
        let texture_is = format!(
            "{:#x} {}x{}x{} levels={} format={} uploads={} copied_ago={copied} loaded_ago={}",
            texture.address(), desc.width, desc.height, desc.depth_or_array_size, desc.mip_levels, desc.format,
            texture.uploads(), loaded.map_or_else(|| "?".to_owned(), |ago| ago.to_string()),
        );
        named.insert(texture.address(), Named { times: 1, drawn, texture: texture_is });
    }
}

/// Those seen most often since the last call, and how many different ones.
pub(super) fn named_old() -> (usize, String) {
    let named = std::mem::take(&mut *super::lock(&NAMED));
    let mut list: Vec<_> = named.into_values().collect();
    list.sort_by_key(|one| std::cmp::Reverse((one.drawn, one.times)));
    let most: Vec<_> = list.iter().take(6).map(|one| format!("{}{} times={}", if one.drawn { "DRAWN " } else { "" }, one.texture, one.times)).collect();
    (list.len(), most.join(" ; "))
}

thread_local! {
    static DEFERRED: RefCell<Option<Vec<Refresh>>> = const { RefCell::new(None) };
}

/// This thread records for core 2 while one of these lives.
pub(super) struct Deferring(());

impl Deferring {
    pub(super) fn enter() -> Self {
        DEFERRED.with(|list| *list.borrow_mut() = Some(Vec::new()));
        Self(())
    }
}

impl Drop for Deferring {
    fn drop(&mut self) {
        DEFERRED.with(|list| *list.borrow_mut() = None);
    }
}

pub(super) fn deferring() -> bool {
    DEFERRED.with(|list| list.borrow().is_some())
}

pub(super) fn defer(texture: &Arc<placed::Texture>, view: Option<&Arc<descriptors::View>>) {
    DEFERRED.with(|list| {
        let mut list = list.borrow_mut();
        let Some(list) = list.as_mut() else { return };
        match list.iter_mut().find(|known| Arc::ptr_eq(&known.texture, texture)) {
            Some(known) => {
                if known.view.is_none() {
                    known.view = view.cloned();
                }
            }
            None => list.push(Refresh { texture: texture.clone(), view: view.cloned(), why: Why::Named }),
        }
    });
}

/// Moves what this thread deferred to `out`.
pub(super) fn take_deferred(out: &mut Vec<Refresh>) {
    DEFERRED.with(|list| {
        if let Some(list) = list.borrow_mut().as_mut() {
            out.append(list);
        }
    });
}

/// Since the start, for the reports: views given a new image by recorders and
/// the nanoseconds that took, the same by the submit thread, then how often
/// the tables were taken alone for them, the wait for that and the time they
/// were held.
pub(super) static WORK: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Copies put off because the image stands in for another one.
pub(super) static HELD_BACK: AtomicU64 = AtomicU64::new(0);

fn count(what: usize, n: u64) {
    WORK[what].fetch_add(n, Ordering::Relaxed);
}

/// Who makes an image, as a place in [`WORK`].
#[derive(Clone, Copy)]
pub(super) enum By {
    Recorder = 0,
    Order = 2,
}

/// Views with another handle than the descriptor tables have. To write one,
/// the tables are taken alone, and all recorders stop. What is written goes
/// out at the end, and a recorder that comes before that takes them alone once
/// more to send it. With `CORE2_TABLES_ONCE` the views wait here and go in
/// together, sent under the same hold.
pub(super) struct Rebinds<'a> {
    owner: &'a Device,
    together: bool,
    waiting: Vec<(Arc<descriptors::View>, Option<Arc<descriptors::OwnedImageView>>)>,
    /// These show their tail if their image is still the old one at the end.
    back: Vec<Arc<placed::Texture>>,
    changed: bool,
}

impl<'a> Rebinds<'a> {
    pub(super) fn new(owner: &'a Device) -> Self {
        let together = crate::live::on(crate::live::Id::Core2TablesOnce);
        Self { owner, together, waiting: Vec::new(), back: Vec::new(), changed: false }
    }

    /// `view` has another handle, in place of `old`.
    pub(super) fn add(&mut self, view: &Arc<descriptors::View>, old: Option<Arc<descriptors::OwnedImageView>>) {
        self.changed = true;
        self.waiting.push((view.clone(), old));
        if !self.together {
            self.write(false);
        }
    }

    /// Everything added waits in `later`, for [`Refresher::settle`].
    fn leave(mut self, later: &mut Later) {
        later.any |= self.changed;
        later.waiting.append(&mut self.waiting);
        later.back.append(&mut self.back);
    }

    /// Everything added is in the tables and sent when this returns.
    pub(super) fn finish(mut self) {
        if self.changed {
            self.write(true);
        }
    }

    fn write(&mut self, send: bool) {
        let started = Instant::now();
        let mut views = self.owner.views.lock().unwrap_or_else(|e| e.into_inner());
        let alone = Instant::now();
        for (view, old) in self.waiting.drain(..) {
            if view.is_resident() {
                views.note_resident(&view);
            }
            if let Some(records) = &mut views.bindless {
                if let Some(old) = old {
                    records.retire_image_view(old);
                }
                records.rebind_view(&view);
            }
        }
        if let Some(records) = &views.bindless {
            for left in descriptors::hold::take_left() {
                records.retire_image_view(left);
            }
        }
        if send {
            for texture in self.back.drain(..).filter(|texture| texture.has_old_bytes()) {
                let key = Arc::as_ptr(&texture).addr();
                let shown: Vec<_> = views.resident_placed.get(&key).map_or_else(Vec::new, |(_, shown)| {
                    let there = shown.iter().filter_map(std::sync::Weak::upgrade);
                    there.filter(|view| view.is_resident() && view.has_tail()).collect()
                });
                super::super::tails::count_back(shown.len() as u64);
                for view in shown {
                    let old = view.demote_to_placeholder();
                    if let Some(records) = &mut views.bindless {
                        if let Some(old) = old {
                            records.retire_image_view(old);
                        }
                        records.rebind_view(&view);
                    }
                }
            }
            views.flush();
        }
        drop(views);
        count(4, 1);
        count(5, (alone - started).as_nanos() as u64);
        count(6, alone.elapsed().as_nanos() as u64);
    }
}

/// What the submit thread has yet to write into the tables
/// (`CORE2_TABLES_GROUP`). The card gets the slots in front of the group in any
/// case, so they are written once, right before it is sent.
#[derive(Default)]
struct Later {
    waiting: Vec<(Arc<descriptors::View>, Option<Arc<descriptors::OwnedImageView>>)>,
    back: Vec<Arc<placed::Texture>>,
    any: bool,
}

/// Gives a sampled view its image. A descriptor that changes goes to
/// `rebinds`, which the caller finishes.
pub(super) fn materialize(
    owner: &Device,
    view: &Arc<descriptors::View>,
    frame: u64,
    gpu_idle: bool,
    by: By,
    rebinds: &mut Rebinds<'_>,
) -> anyhow::Result<()> {
    let Some(texture) = &view.placed else { return Ok(()) };
    if view.is_resident() && !texture.needs_alias_rebind() {
        return Ok(());
    }
    if placed::heal() && texture.waits_for_memory(frame) {
        placed::HEALED[2].fetch_add(1, Ordering::Relaxed);
        texture.wait.end();
        return Ok(());
    }
    let started = Instant::now();
    // One that has its image takes no room.
    if !texture.is_resident() || !super::ahead::throws_out() {
        bindless::evict_cold(owner, frame, texture.source_bytes(), gpu_idle);
        super::ahead::count_out(super::ahead::OUT_ORDER, Some(started));
    }
    // What a recorder needs by name for the first time nothing before it samples,
    // and it may be read only this once. All else, and what took the place of
    // another one, may be in the slots of a frame the card has yet to run.
    let at_once = matches!(by, By::Recorder) && !view.is_stood_in();
    let (_, _, old, changed) = view.materialize_view_as(at_once).inspect_err(|error| {
        bindless::note("materialize dynamic texture failed", format_args!("{error:#}"));
    })?;
    texture.touch(frame);
    count(by as usize, u64::from(changed));
    count(by as usize + 1, started.elapsed().as_nanos() as u64);
    if view.waits() {
        descriptors::hold::wait_for(texture, view);
    }
    if changed && view.waits() && crate::live::on(crate::live::Id::OrderLight) {
        // Its slots show what they did. It is entered when it shows its image.
        if let Some(old) = old {
            descriptors::hold::leave(old);
        }
    } else if changed {
        rebinds.add(view, old);
    }
    texture.wait.end();
    Ok(())
}

/// What the submit thread does beside [`super::Part`], in nanoseconds since the
/// start: see the line "order thread" of the log.
#[derive(Clone, Copy)]
pub(super) enum Does {
    /// Textures the title has written since, asked in front of each segment.
    Heard,
    /// Textures given back to it, and whether they are old still.
    Renew,
    /// Images for textures that shaders asked for.
    Images,
    /// Slots, for which it needs the tables alone.
    Tables,
    /// Commands of the copies, and what is noted behind each.
    Copies,
    Behind,
    /// Of the copies: whether one is due at all, and what is noted in the texture.
    Due,
    Noted,
    /// Until the title's mappings stand still.
    TitleLock,
    Meshes,
    Tails,
    /// Until all pages to be watched are read-only (`ARM_ASIDE`).
    Armed,
    /// The card had nothing to do when a group came: how long, how much of that
    /// the group had been begun already, and how often. Then groups that went
    /// early (`CARD_FED`).
    Dry,
    DryInHand,
    DryTimes,
    Fed,
}

pub(super) static DOES: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];

pub(super) fn did(what: Does, from: &mut Instant) {
    let now = Instant::now();
    DOES[what as usize].fetch_add((now - *from).as_nanos() as u64, Ordering::Relaxed);
    *from = now;
}

/// Does `one` with the first of `from`, and with those behind it until `held`
/// is over or one is not `ready`. They go to `done` in their order.
fn one_lot<T, R>(
    from: &mut VecDeque<T>,
    done: &mut VecDeque<(T, R)>,
    held: Duration,
    ready: impl Fn(&T) -> bool,
    mut one: impl FnMut(&T) -> R,
) {
    let started = Instant::now();
    while let Some(item) = from.pop_front() {
        let result = one(&item);
        done.push_back((item, result));
        if held.is_zero() || started.elapsed() >= held || !from.front().is_some_and(&ready) {
            break;
        }
    }
}

/// Images given at a time with `ORDER_LIGHT`.
const AT_A_TIME: usize = 24;

/// Since the start: nanoseconds the card spent on copies into textures, and the
/// lots they came in. It counts as idle for the segments, being between two.
pub(super) static ON_CARD: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Two times of the card for one lot of copies.
fn take_times(shared: &Shared) -> Option<vk::QueryPool> {
    if shared.gpu.timestamp_bits == 0 {
        return None;
    }
    if let Some(times) = super::lock(&shared.copy_times).pop() {
        return Some(times);
    }
    let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2);
    // SAFETY: `info` is whole; the pool goes with the device's other ones.
    unsafe { shared.gpu.device.create_query_pool(&info, None) }.ok()
}

/// What a refresh keeps alive until the GPU is past it.
#[derive(Default)]
pub(super) struct Refreshed {
    pub(super) _uploads: Vec<(Arc<crate::image::Image>, placed::Upload)>,
    /// Textures copied, and how often they had been with that.
    copied: Vec<(Arc<placed::Texture>, u64)>,
    /// Views whose tail is there when the card is past this (`SLOTS_HOLD`).
    shown: Vec<Arc<descriptors::View>>,
    /// What the command buffer is from, if this has it to itself.
    pad: Option<super::Pad>,
    /// When the card began and ended with the copies.
    times: Option<vk::QueryPool>,
    pub(super) _copy_scratch: Vec<Buffer>,
    pub(super) _detile_scratch: Option<Arc<Buffer>>,
    _tails: super::super::tails::Filled,
}

impl Refreshed {
    pub(super) fn keep_pad(&mut self, pad: super::Pad) {
        self.pad = Some(pad);
    }

    /// The command buffer could not be ended, and the card never gets it. The
    /// textures whose copies were in it, which are due once more.
    pub(super) fn lost(mut self, shared: &Shared) -> Vec<Arc<placed::Texture>> {
        if let Some(times) = self.times.take() {
            // Nothing was written into it.
            super::lock(&shared.copy_times).push(times);
        }
        let textures: Vec<_> = self.copied.drain(..).map(|(texture, _)| texture).collect();
        textures.iter().for_each(|texture| texture.copy_lost());
        textures
    }

    /// The card is done with it, or never got it.
    pub(super) fn give_pad(mut self, shared: &Shared) {
        if let Some(pad) = self.pad.take() {
            super::lock(&shared.pads).push(pad);
        }
        if let Some(times) = self.times.take() {
            let gpu = &shared.gpu;
            let mut stamps = [0u64; 2];
            // SAFETY: the pool is ours and has two queries.
            let read = unsafe { gpu.device.get_query_pool_results(times, 0, &mut stamps, vk::QueryResultFlags::TYPE_64) };
            if read.is_ok() {
                let ticks = stamps[1].wrapping_sub(stamps[0]) & u64::MAX >> (64 - gpu.timestamp_bits);
                ON_CARD[0].fetch_add((ticks as f64 * f64::from(gpu.timestamp_period)) as u64, Ordering::Relaxed);
                ON_CARD[1].fetch_add(1, Ordering::Relaxed);
            }
            super::lock(&shared.copy_times).push(times);
        }
    }
}

/// Hands `items` to `go` in parts of `most`. A part that does not get through
/// goes in halves; what does not get through alone is returned.
pub(super) fn in_parts<T: Clone>(
    items: &[T],
    most: usize,
    mut go: impl FnMut(&[T]) -> anyhow::Result<bool>,
) -> anyhow::Result<Vec<T>> {
    let mut parts: Vec<_> = items.chunks(most).rev().collect();
    let mut left = Vec::new();
    while let Some(part) = parts.pop() {
        if go(part)? {
            continue;
        }
        if part.len() == 1 {
            left.push(part[0].clone());
        } else {
            let (first, second) = part.split_at(part.len() / 2);
            parts.extend([second, first]);
        }
    }
    Ok(left)
}

/// The card is done with these copies: whoever waited for them shows its image.
pub(super) fn through(shared: &Shared, refreshed: &mut [Refreshed]) {
    let (mut ready, mut shown) = (Vec::new(), Vec::new());
    for refreshed in refreshed {
        for (texture, n) in refreshed.copied.drain(..) {
            texture.through(n, &mut ready);
        }
        shown.append(&mut refreshed.shown);
    }
    ready.retain(|view| view.show_image());
    shown.extend(ready);
    show(shared.owner(), &shown);
}

/// Writes the slots of `views`.
pub(super) fn show(owner: &Device, views: &[Arc<descriptors::View>]) {
    if !views.is_empty() {
        let mut rebinds = Rebinds::new(owner);
        for view in views {
            rebinds.add(view, None);
        }
        rebinds.finish();
    }
}

/// The submit thread's side: decides and records refreshes.
pub(super) struct Refresher<'a> {
    owner: &'a Device,
    recording: Recording<'a>,
    detile: Option<Arc<Buffer>>,
    /// Lazy textures uploaded since `window` opened: count and bytes.
    lazy: (u32, u64),
    window: Instant,
    later: Later,
}

/// Nothing is left to do for `view`: it was on the screen before its turn came,
/// or what was made ahead for it is thrown out again. A place in the frame's
/// budget is too good for that.
fn passed(view: &descriptors::View) -> bool {
    let Some(texture) = &view.placed else { return false };
    let done = view.is_resident() && texture.uploads() != 0 && !view.has_old_bytes() && !texture.needs_alias_rebind();
    let gone = !texture.is_resident() && !texture.wait.waits();
    done || gone
}

/// What became of one texture.
enum Outcome {
    Current,
    Recorded,
    /// Its bytes are not there yet; look again later.
    Later,
    Failed,
}

impl<'a> Refresher<'a> {
    pub(super) fn new(shared: &'a Shared) -> Self {
        Self {
            owner: shared.owner(),
            recording: Recording::new(
                &shared.gpu.device,
                vk::CommandBuffer::null(),
                vk::PipelineLayout::null(),
                vk::Pipeline::null(),
                vk::QueryPool::null(),
            ),
            detile: None,
            lazy: (0, 0),
            window: Instant::now(),
            later: Later::default(),
        }
    }

    /// Now, or for [`Self::settle`].
    fn write(&mut self, rebinds: Rebinds<'_>) {
        if crate::live::on(crate::live::Id::Core2TablesGroup) {
            rebinds.leave(&mut self.later);
        } else {
            rebinds.finish();
        }
    }

    /// Whether [`Self::settle`] has something to do.
    pub(super) fn unsettled(&self) -> bool {
        self.later.any
    }

    /// Writes the slots that were left for the end of the group.
    pub(super) fn settle(&mut self) {
        if self.later.any {
            let mut lap = Instant::now();
            let Later { waiting, back, .. } = std::mem::take(&mut self.later);
            Rebinds { owner: self.owner, together: true, waiting, back, changed: true }.finish();
            did(Does::Tables, &mut lap);
        }
    }

    /// Whether the texture has older bytes than title memory.
    pub(super) fn stale(texture: &placed::Texture) -> bool {
        !texture.resource.is_guest_gpu_written() && texture.needs_upload()
    }

    /// The same for the small pictures, see [`super::super::tails`].
    pub(super) fn tails(
        &mut self,
        cmd: vk::CommandBuffer,
        tails: Vec<super::super::tails::Ready>,
        lock_short: bool,
    ) -> Refreshed {
        self.recording.reset_for(cmd, vk::PipelineLayout::null(), vk::Pipeline::null(), vk::QueryPool::null());
        self.recording.detile_scratch.clone_from(&self.detile);
        let mut lap = Instant::now();
        let mut kept = Refreshed::default();
        let mut rebinds = Rebinds::new(self.owner);
        let mut changed = Vec::new();
        // SAFETY: as the caller of this has it, and `kept` lives until the card
        // is past it.
        kept._tails = {
            let _mappings = lock_short.then(victory_hle::oldwolf_graphics::lock_title_memory);
            unsafe {
                super::super::tails::fill(self.owner, &mut self.recording, cmd, tails, &mut changed, &mut rebinds.back)
            }
        };
        {
            // Some have left the tables since.
            let tables = self.owner.views.read().unwrap_or_else(|e| e.into_inner());
            changed.retain(|view| tables.bindless.as_ref().is_some_and(|records| records.shows(view)));
        }
        super::super::tails::count_late(changed.len());
        if descriptors::hold::on() {
            // A part of the image of all tails, with another's picture until then.
            kept.shown = changed;
        } else {
            for view in &changed {
                rebinds.add(view, None);
            }
        }
        rebinds.changed |= !rebinds.back.is_empty();
        did(Does::Tails, &mut lap);
        self.write(rebinds);
        did(Does::Tables, &mut lap);
        self.detile = self.recording.detile_scratch.take();
        kept._detile_scratch.clone_from(&self.detile);
        kept
    }

    /// Records the refresh of `wanted` into `cmd` (open, with everything in
    /// front of it visible) and returns what to keep. The caller closes with
    /// a barrier.
    pub(super) fn record(
        &mut self,
        shared: &Shared,
        cmd: vk::CommandBuffer,
        wanted: Vec<Refresh>,
        lock_short: bool,
    ) -> (usize, Refreshed) {
        self.recording.reset_for(cmd, vk::PipelineLayout::null(), vk::Pipeline::null(), vk::QueryPool::null());
        self.recording.detile_scratch.clone_from(&self.detile);
        self.recording.together = crate::live::on(crate::live::Id::CopiesTogether).then(Default::default);
        let d = &shared.gpu.device;
        let mut kept = Refreshed::default();
        kept.times = if wanted.is_empty() { None } else { take_times(shared) };
        if let Some(times) = kept.times {
            // SAFETY: `cmd` is open and the card has nothing with the pool.
            unsafe {
                d.cmd_reset_query_pool(cmd, times, 0, 2);
                d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, times, 0);
            }
        }
        let mut rebinds = Rebinds::new(self.owner);
        let frame = shared.frame.load(Ordering::Acquire);
        let held = Duration::from_micros(crate::live::int(crate::live::Id::OrderLockLot).max(0) as u64);
        let mut wanted = VecDeque::from(wanted);
        let mut lot = VecDeque::new();
        loop {
            // Only the copies are made with the lock, not what is noted of them:
            // that takes locks of its own.
            let Some((wanted, outcome)) = lot.pop_front() else {
                while let Some(frozen) = wanted.pop_front_if(|wanted| wanted.texture.is_frozen()) {
                    HELD_BACK.fetch_add(1, Ordering::Relaxed);
                    descriptors::hold::put_off(&frozen.texture);
                }
                if wanted.is_empty() {
                    break;
                }
                let mut lap = Instant::now();
                let _mappings = lock_short.then(|| {
                    let mappings = victory_hle::oldwolf_graphics::lock_title_memory();
                    did(Does::TitleLock, &mut lap);
                    mappings
                });
                let held = if lock_short { held } else { Duration::ZERO };
                let ready = |wanted: &Refresh| !wanted.texture.is_frozen();
                one_lot(&mut wanted, &mut lot, held, ready, |wanted| self.one(cmd, wanted, &mut kept, frame));
                did(Does::Copies, &mut lap);
                continue;
            };
            let mut lap = Instant::now();
            if placed::heal()
                && !matches!(outcome, Outcome::Recorded | Outcome::Later)
                && let Some(view) = wanted.view.as_ref().filter(|view| view.is_resident() && wanted.texture.never_filled())
            {
                // Its image was cleared and never filled: black.
                placed::HEALED[0].fetch_add(1, Ordering::Relaxed);
                rebinds.add(view, view.demote_to_placeholder());
            }
            if matches!(outcome, Outcome::Failed) {
                wanted.texture.note_copy_failed();
            }
            if placed::heal() && matches!(outcome, Outcome::Failed) {
                wanted.texture.note_missing(shared.frame.load(Ordering::Acquire));
            }
            match outcome {
                Outcome::Current => {}
                Outcome::Recorded => {
                    wanted.texture.note_copied(shared.frame.load(Ordering::Acquire));
                    wanted.texture.listen();
                    shared.tails.follow(&wanted.texture);
                    did(Does::Behind, &mut lap);
                }
                outcome @ (Outcome::Later | Outcome::Failed) => {
                    let Some(view) = &wanted.view else {
                        super::written::count(7);
                        // Its small mips until then, if it has them.
                        if super::written::at_segment()
                            && matches!(outcome, Outcome::Later)
                            && (descriptors::hold::on() || !shared.tails.turn(&wanted.texture))
                        {
                            super::lock(&shared.heard).try_again(&wanted.texture);
                        }
                        continue;
                    };
                    // Nothing was ever put in it: the shader reads the
                    // placeholder, not a cleared image.
                    let empty = wanted.texture.uploads() == 0 || placed::heal() && wanted.texture.never_filled();
                    if matches!(outcome, Outcome::Later) && empty && view.is_resident() {
                        rebinds.add(view, view.demote_to_placeholder());
                    }
                    if matches!(outcome, Outcome::Later) && wanted.texture.try_mark_queued() {
                        shared.lazy.lock().unwrap_or_else(|e| e.into_inner()).push_back(view.clone());
                    }
                }
            }
        }
        if let Some(mut together) = self.recording.together.take()
            && let Some(scratch) = &self.recording.detile_scratch
        {
            // SAFETY: `kept` has the images, and the scratch below.
            unsafe { together.flush(d, cmd, scratch) };
        }
        if let Some(times) = kept.times {
            // SAFETY: as above.
            unsafe { d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, times, 1) };
        }
        let mut lap = Instant::now();
        self.write(rebinds);
        did(Does::Tables, &mut lap);
        kept._copy_scratch = std::mem::take(&mut self.recording.copy_scratch);
        self.detile = self.recording.detile_scratch.take();
        kept._detile_scratch.clone_from(&self.detile);
        (kept._uploads.len(), kept)
    }

    fn one(&mut self, cmd: vk::CommandBuffer, wanted: &Refresh, kept: &mut Refreshed, frame: u64) -> Outcome {
        let texture = &wanted.texture;
        // Its image and the memory it is read from belong to another device:
        // in a command buffer of this one they hang the card.
        if !std::ptr::eq(&*texture.resource.device, self.owner) {
            bindless::note("texture of another device", format_args!("{}", texture.state()));
            return Outcome::Current;
        }
        let mut lap = Instant::now();
        let stale = Self::stale(texture);
        did(Does::Due, &mut lap);
        if !stale {
            return Outcome::Current;
        }
        let Some(image) = texture.resident_image() else { return Outcome::Current };
        let Some(again) = again::begin(self.owner, texture, wanted.why, frame) else { return Outcome::Current };
        // SAFETY: `cmd` is open, outside a render pass, and is submitted
        // after the image's first transition.
        let upload = unsafe {
            texture.upload_sampled(&texture.resource.device, &image, cmd, &mut self.recording, true)
        };
        match upload {
            Ok(upload) => {
                // From here on the image holds these bytes for all later
                // work of the queue, so this is the moment, not the fence.
                let mut lap = Instant::now();
                texture.complete(&upload);
                texture.note_empty();
                kept.copied.push((texture.clone(), texture.uploads()));
                kept._uploads.push((image, upload));
                did(Does::Noted, &mut lap);
                if let Some(again) = again {
                    again.end();
                }
                Outcome::Recorded
            }
            Err(error) if error.is::<placed::SnapshotPending>() => {
                bindless::note("dynamic texture awaiting complete source", format_args!("{}", texture.state()));
                Outcome::Later
            }
            Err(error) => {
                bindless::note("dynamic texture upload failed", format_args!("{error:#}"));
                if crate::image_memory::shared_budget() && crate::copy_backing::allocation_error(&error) {
                    return Outcome::Later;
                }
                if !crate::guest::can_recover_import(&error) {
                    texture.defer_until_published();
                }
                Outcome::Failed
            }
        }
    }

    /// Textures shaders reached through an index, found by their use bits:
    /// gives as many as the frame's budget allows an image.
    pub(super) fn lazy(&mut self, shared: &Shared, frame: u64, gpu_idle: bool) -> Vec<Refresh> {
        if !crate::image::lazy_textures_on() {
            return Vec::new();
        }
        if self.window.elapsed() >= Duration::from_millis(33) {
            self.window = Instant::now();
            self.lazy = (0, 0);
        }
        let items = (crate::live::int(crate::live::Id::Core2LineItems) as u32).max(super::super::MAX_DYNAMIC_UPLOADS_PER_FRAME);
        let limit = super::super::max_dynamic_bytes_per_frame().max(u64::from(items) << 19);
        let mut lap = Instant::now();
        let at_a_time = if crate::live::on(crate::live::Id::OrderLight) { AT_A_TIME } else { usize::MAX };
        let mut picked = Vec::new();
        {
            let seen_first = super::seen_first();
            let (mut seen, mut queue) = (super::lock(&shared.seen), super::lock(&shared.lazy));
            while self.lazy.0 < items
                && picked.len() < at_a_time
                && (self.lazy.1 < limit || self.lazy.0 == 0)
                && let Some((view, seen)) =
                    seen.pop_front().map(|view| (view, true)).or_else(|| Some((queue.pop_front()?, false)))
            {
                // Only the mark of the line it leaves. It can be in the other as
                // well, and would be put there once more each time around.
                if let Some(texture) = &view.placed {
                    if seen { texture.clear_seen() } else { texture.clear_queued() }
                }
                if seen_first && !seen && passed(&view) {
                    continue;
                }
                self.lazy.0 += 1;
                self.lazy.1 += view.placed.as_ref().map_or(0, |texture| texture.source_bytes());
                let ahead = view.placed.as_ref().is_some_and(|texture| texture.ahead.unused());
                picked.push((view, if seen { Why::Seen } else if ahead { Why::Ahead } else { Why::Line }));
            }
        }
        let mut wanted = Vec::with_capacity(picked.len());
        let mut rebinds = Rebinds::new(self.owner);
        for (view, why) in picked {
            let Some(texture) = view.placed.clone() else { continue };
            match materialize(self.owner, &view, frame, gpu_idle, By::Order, &mut rebinds) {
                Ok(()) => wanted.push(Refresh { texture, view: Some(view), why }),
                Err(error) => {
                    if crate::image_memory::shared_budget()
                        && crate::copy_backing::allocation_error(&error)
                        && texture.try_mark_queued()
                    {
                        shared.lazy.lock().unwrap_or_else(|e| e.into_inner()).push_back(view);
                    }
                }
            }
        }
        did(Does::Images, &mut lap);
        self.write(rebinds);
        did(Does::Tables, &mut lap);
        shared.stats.lazy.fetch_add(wanted.len() as u64, Ordering::Relaxed);
        wanted
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::super::{DEVICE11, ResourceDesc, VERSION, ViewHeapDesc, com, create};
    use crate::com::Ref;

    /// All but those that never get through do, in order and once.
    #[test]
    fn a_part_that_does_not_get_through_goes_in_halves() {
        let items: Vec<u32> = (0..150).collect();
        let (mut through, mut sizes) = (Vec::new(), Vec::new());
        let left = in_parts(&items, 64, |part| {
            sizes.push(part.len());
            let fine = !part.contains(&70);
            if fine {
                through.extend_from_slice(part);
            }
            Ok(fine)
        });
        assert_eq!(left.unwrap(), [70]);
        assert!(through.iter().copied().eq((0..150).filter(|&n| n != 70)));
        assert_eq!(sizes, [64, 64, 32, 16, 8, 4, 4, 2, 2, 1, 1, 8, 16, 32, 22]);

        let mut tries = 0;
        let none = in_parts(&items[..3], 64, |_| {
            tries += 1;
            Ok(false)
        });
        assert_eq!((none.unwrap().len(), tries), (3, 5), "it comes to an end");
        assert!(in_parts(&items, 64, |_| anyhow::bail!("no command buffer")).is_err());
        assert!(in_parts(&items[..0], 64, |_| panic!("nothing to do")).unwrap().is_empty());
    }

    /// `ORDER_LOCK_LOT`: each once and in order, one at a time without it, no
    /// more behind one that has to wait, and none begun when the time is up.
    #[test]
    fn copies_under_one_lock_keep_their_order() {
        let lots = |held: Duration, waits: Option<u32>, takes: Duration| {
            let mut from: VecDeque<u32> = (0..10).collect();
            let (mut seen, mut sizes) = (Vec::new(), Vec::new());
            while !from.is_empty() {
                let mut done = VecDeque::new();
                one_lot(&mut from, &mut done, held, |&n| Some(n) != waits, |&n| {
                    std::thread::sleep(takes);
                    n * 2
                });
                sizes.push(done.len());
                assert!(done.iter().all(|&(n, twice)| twice == n * 2));
                seen.extend(done.into_iter().map(|(n, _)| n));
            }
            assert!(seen.into_iter().eq(0..10));
            sizes
        };
        let long = Duration::from_secs(60);
        assert_eq!(lots(Duration::ZERO, None, Duration::ZERO), [1; 10]);
        assert_eq!(lots(long, None, Duration::ZERO), [10]);
        assert_eq!(lots(long, Some(4), Duration::ZERO), [4, 6]);
        assert_eq!(lots(Duration::from_millis(1), None, Duration::from_millis(3)), [1; 10]);
    }

    /// `TEXTURE_HEAL`: an image whose copy failed is not made again before its
    /// memory changes, and bytes written behind a copy are seen without a watch.
    #[test]
    fn gpu_a_failed_copy_waits_and_an_unseen_write_is_found() {
        crate::live::set_for_test(crate::live::Id::TextureHeal, 1);
        let mut out = std::ptr::null_mut();
        assert_eq!(unsafe { create(std::ptr::null(), &VERSION, &DEVICE11, &mut out) }, com::OK);
        let device = unsafe { Ref::<Device>::borrow_raw(out) }.expect("device");
        unsafe { com::release::<Device>(out) };
        let heap = vec![0u8; 32];
        let start = heap.as_ptr() as u64;
        {
            let shared = device.native_queue.lock().unwrap().native.clone();
            let mut tables = device.views.lock().unwrap();
            tables.native_setup = Some((device.gpu.clone(), shared));
            assert!(tables.register(&device, start, ViewHeapDesc { kind: 0, count: 1, flags: 1, nodes: 1 }));
        }
        let desc = ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 256,
            height: 256,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 98,
            sample_count: 1,
            sample_quality: 0,
            layout: 0x105,
            flags: 0,
        };
        let mut bytes = vec![0u8; 0x40_0000];
        let address = (bytes.as_ptr() as u64).next_multiple_of(0x10_0000);
        let inside = (address - bytes.as_ptr() as u64) as usize;
        let mut words = [0u32; 16];
        words[0] = 98;
        words[1] = 4;
        words[2] = 5768;
        words[5] = 1;
        words[10] = address as u32;
        words[11] = (address >> 32) as u32;
        unsafe {
            descriptors::create_placed_srv(
                (&*device as *const Device).cast_mut().cast(), &desc, words.as_ptr(), start,
            );
        }
        descriptors::settle_seeing(&device, &mut |_, _| {});
        let view = match device.views.read().unwrap().view(start) {
            Some(descriptors::Slot::Image(view)) => view.clone(),
            _ => panic!("no view"),
        };
        let texture = view.placed.clone().expect("a placed texture");
        assert!(texture.never_filled() && !texture.waits_for_memory(5), "nobody has tried yet");
        texture.note_missing(5);
        assert!(!texture.waits_for_memory(5), "its memory is there: it is tried again at once");
        texture.defer_until_published();
        assert!(texture.waits_for_memory(5), "its copy failed");
        let mut rebinds = Rebinds::new(&device);
        materialize(&device, &view, 5, false, By::Recorder, &mut rebinds).expect("no image");
        assert!(!view.is_resident(), "an image would only be black");
        crate::live::set_for_test(crate::live::Id::TextureHeal, 0);
        materialize(&device, &view, 5, false, By::Recorder, &mut rebinds).expect("image");
        assert!(view.is_resident(), "the old way");
        rebinds.finish();
        assert!(texture.never_filled(), "an image and nothing in it");
        texture.note_filled();
        assert!(!texture.never_filled());
        let old = (view.demote_to_placeholder(), texture.evict());
        assert!(old.1.is_some() && texture.never_filled(), "nothing is in the next one, however often the last was filled");
        assert!(!texture.waits_for_memory(5), "thrown out, it is copied again");
        crate::live::set_for_test(crate::live::Id::TextureHeal, 0);
        let mut rebinds = Rebinds::new(&device);
        materialize(&device, &view, 6, false, By::Recorder, &mut rebinds).expect("image");
        rebinds.finish();
        // As `complete` does after a copy.
        texture.defer_until_published();
        texture.note_filled();
        drop(old);
        crate::live::set_for_test(crate::live::Id::TextureHeal, 1);

        texture.note_copied(10);
        assert!(!texture.written_unseen(11), "the same bytes");
        let last = inside + texture.source_bytes() as usize - 1;
        bytes[last] = 7;
        assert!(!texture.written_unseen(10), "the frame of the copy itself");
        assert!(!texture.written_unseen(10_000), "too long ago");
        crate::live::set_for_test(crate::live::Id::TextureHeal, 0);
        assert!(!texture.written_unseen(12), "switched off");
        crate::live::set_for_test(crate::live::Id::TextureHeal, 1);
        assert!(texture.written_unseen(12), "its last bytes are other ones");
        assert!(texture.needs_upload(), "and it is copied again");
        crate::live::set_for_test(crate::live::Id::TextureHeal, 0);
    }

    /// `SLOTS_HOLD`: the title puts a texture at another address into a slot. The
    /// slot keeps the image it has until the copy into the new one is through.
    #[test]
    fn gpu_a_slot_keeps_its_picture_until_the_next_is_there() {
        crate::live::set_for_test(crate::live::Id::SlotsHold, 1);
        let mut out = std::ptr::null_mut();
        assert_eq!(unsafe { create(std::ptr::null(), &VERSION, &DEVICE11, &mut out) }, com::OK);
        let device = unsafe { Ref::<Device>::borrow_raw(out) }.expect("device");
        unsafe { com::release::<Device>(out) };
        let heap = vec![0u8; 32];
        let start = heap.as_ptr() as u64;
        {
            let shared = device.native_queue.lock().unwrap().native.clone();
            let mut tables = device.views.lock().unwrap();
            tables.native_setup = Some((device.gpu.clone(), shared));
            assert!(tables.register(&device, start, ViewHeapDesc { kind: 0, count: 1, flags: 1, nodes: 1 }));
        }
        let bytes = vec![0u8; 0x60_0000];
        let first = (bytes.as_ptr() as u64).next_multiple_of(0x10_0000);
        let put = |address: u64, width: u64| {
            let desc = ResourceDesc {
                dimension: 3,
                alignment: 0,
                width,
                height: 256,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: 98,
                sample_count: 1,
                sample_quality: 0,
                layout: 0x105,
                flags: 0,
            };
            let mut words = [0u32; 16];
            (words[0], words[1], words[2], words[5]) = (98, 4, 5768, 1);
            (words[10], words[11]) = (address as u32, (address >> 32) as u32);
            unsafe {
                descriptors::create_placed_srv(
                    (&*device as *const Device).cast_mut().cast(), &desc, words.as_ptr(), start,
                );
            }
            descriptors::settle_seeing(&device, &mut |_, _| {});
            device.views.lock().unwrap().sync(&device, start);
            match device.views.read().unwrap().view(start) {
                Some(descriptors::Slot::Image(view)) => view.clone(),
                _ => panic!("no view"),
            }
        };
        let make = |view: &Arc<descriptors::View>, by| {
            let mut rebinds = Rebinds::new(&device);
            materialize(&device, view, 5, false, by, &mut rebinds).expect("image");
            rebinds.finish();
        };
        let through = |texture: &placed::Texture, copies| {
            let mut ready = Vec::new();
            texture.through(copies, &mut ready);
            ready.retain(|view| view.show_image());
            ready.len()
        };
        let old = put(first, 256);
        make(&old, By::Recorder);
        let before = old.handle();
        assert!(old.is_resident() && !old.waits(), "a recorder's first use shows it at once");
        let texture = old.placed.clone().unwrap();
        assert_eq!(through(&texture, texture.copied_for_test()), 0);

        let new = put(first + 0x20_0000, 256);
        let next = new.placed.clone().unwrap();
        assert!(new.handle() == before && !new.is_resident() && texture.is_frozen(), "the old one stands in");
        make(&new, By::Order);
        assert!(new.handle() == before && new.is_resident() && new.waits(), "its image is there and empty");
        let copies = next.copied_for_test();
        assert!(new.handle() == before, "recorded is not through");
        assert_eq!(through(&next, copies), 1);
        assert!(new.handle() != before && new.is_resident() && !new.waits() && !texture.is_frozen(), "now it is shown");
        assert_eq!(descriptors::hold::take_left().len(), 1);

        // Back again: the first texture has its picture on the card.
        let back = put(first, 256);
        assert!(back.is_resident() && back.handle() == before, "nothing to wait for");
        // Another size is another texture, and shows what it has itself.
        let other = put(first + 0x40_0000, 128);
        assert!(!other.is_resident() && other.handle() != before);
        make(&other, By::Order);
        assert!(other.waits() && other.shows_nothing());
        let last = other.placed.clone().unwrap();
        assert_eq!(through(&last, last.copied_for_test()), 1);
        assert!(!other.waits() && !other.shows_nothing());
        crate::live::set_for_test(crate::live::Id::SlotsHold, 0);
        device.views.lock().unwrap().unregister(start);
    }

    /// New textures are in the tables and sent when `finish` returns. One by
    /// one each leaves something for the next recorder to send, together none.
    #[test]
    fn gpu_new_textures_go_into_the_tables() {
        for together in [false, true] {
            crate::live::set_for_test(crate::live::Id::Core2TablesOnce, i64::from(together));
            crate::live::set_for_test(crate::live::Id::Core2ImagesAhead, 256);
            let mut out = std::ptr::null_mut();
            assert_eq!(unsafe { create(std::ptr::null(), &VERSION, &DEVICE11, &mut out) }, com::OK);
            let device = unsafe { Ref::<Device>::borrow_raw(out) }.expect("device");
            unsafe { com::release::<Device>(out) };
            const COUNT: u64 = 24;
            let heap = vec![0u8; COUNT as usize * 32];
            let start = heap.as_ptr() as u64;
            // One more in a heap of its own that no shader sees.
            let hidden = vec![0u8; 32];
            let unseen = hidden.as_ptr() as u64;
            {
                let shared = device.native_queue.lock().unwrap().native.clone();
                let mut tables = device.views.lock().unwrap();
                tables.native_setup = Some((device.gpu.clone(), shared));
                assert!(tables.register(&device, start, ViewHeapDesc { kind: 0, count: COUNT as u32, flags: 1, nodes: 1 }));
                assert!(tables.register(&device, unseen, ViewHeapDesc { kind: 0, count: 1, flags: 0, nodes: 1 }));
            }
            let desc = ResourceDesc {
                dimension: 3,
                alignment: 0,
                width: 256,
                height: 256,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: 98,
                sample_count: 1,
                sample_quality: 0,
                layout: 0x105,
                flags: 0,
            };
            for k in 0..=COUNT {
                let at = if k < COUNT { start + k * 32 } else { unseen };
                let address = 0x1_0000_0000u64 + k * 0x10_0000;
                let mut words = [0u32; 16];
                words[0] = 98;
                words[1] = 4;
                words[2] = 5768;
                words[5] = 1;
                words[10] = address as u32;
                words[11] = (address >> 32) as u32;
                unsafe {
                    descriptors::create_placed_srv(
                        (&*device as *const Device).cast_mut().cast(), &desc, words.as_ptr(), at,
                    );
                }
            }
            let mut met = 0;
            let settled = descriptors::settle_seeing(&device, &mut |view, _| {
                met += usize::from(super::super::ahead::wants(view) && !super::super::ahead::wants(view));
            });
            if descriptors::lazy() {
                assert_eq!((settled, met), (COUNT as usize, COUNT as usize + 1), "each new texture is met once");
            }
            let pending = || device.views.read().unwrap().bindless.as_ref().is_some_and(|b| b.has_pending());
            let views: Vec<_> = {
                let tables = device.views.read().unwrap();
                (0..COUNT)
                    .map(|k| match tables.view(start + k * 32) {
                        Some(descriptors::Slot::Image(view)) => view.clone(),
                        _ => panic!("no view {k}"),
                    })
                    .collect()
            };
            let before: Vec<_> = views.iter().map(|view| view.handle()).collect();
            let mut rebinds = Rebinds::new(&device);
            for view in &views {
                materialize(&device, view, 5, false, By::Recorder, &mut rebinds).expect("image");
                // Known by now: nothing to do.
                materialize(&device, view, 5, false, By::Recorder, &mut rebinds).expect("the same image");
            }
            assert_eq!(rebinds.waiting.len(), if together { COUNT as usize } else { 0 });
            assert_eq!(pending(), !together, "left for the next recorder");
            rebinds.finish();
            assert!(!pending(), "sent");
            let tables = device.views.read().unwrap();
            let records = tables.bindless.as_ref().unwrap();
            for (k, (view, before)) in views.iter().zip(before).enumerate() {
                assert!(view.is_resident() && view.handle() != before, "view {k}");
                let slot = tables.global(start + k as u64 * 32).expect("a place in the native set");
                assert!(records.image_at(slot).is_some_and(|there| Arc::ptr_eq(&there, view)), "slot {k}");
            }
            drop(tables);
            drop(heap);
        }
        crate::live::set_for_test(crate::live::Id::Core2TablesOnce, 0);
        crate::live::set_for_test(crate::live::Id::Core2ImagesAhead, 0);
    }
}