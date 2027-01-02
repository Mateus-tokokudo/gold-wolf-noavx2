//! Frame generation (`FRAME_GEN=2..6` in the menu or the live file): that
//! many pictures shown for each of the title's, the made ones at even steps
//! between each two real ones (multiplier idea after Acontese AMD Legacy's
//! MVFG, Equipe Acontese/baianoleek2; the motion and shaders here are this
//! project's own).
//!
//! The finished window picture is copied into host memory at the end of the
//! present's own commands (`wsi.rs`); nobody waits for it there. A thread here
//! takes one after the other, works out with Direct3D 12 how the picture moved
//! since the one before and draws the picture half way. A second thread shows
//! both, each at its time ([`Pace`]), in a window of its own over the title's. A
//! made picture that is not ready in time is left out, a real one never. It all
//! happens on a second graphics card if there is one, else on the title's. Off:
//! no window, no thread, no copy.
//!
//! The method and its shaders are those of `victory-gpu/src/igpu_fg.rs` (motion
//! from coarse to fine on a pyramid of brightness and colour). Which motion fits
//! where is chosen at a quarter of the size; the picture itself is drawn whole.
//!
//! `FRAME_GENERATOR` picks how the made pictures are drawn from that motion:
//! 0 = FSR (the warp above, the default), 1 = MVFG (`frame_gen/mvfg.hlsl`:
//! scatter with nearest-wins, pyramid gap-fill, resolve both/one/shade, ported
//! from LARP's `mvfg` / the ps5-mvfg fork, GPL-3.0). MVFG here is fed the same
//! estimated flow (converted in the shader: UV A->B at the midpoint becomes
//! rsz pixels B->A at B) and a flat synthetic depth, because the title's own
//! motion vectors and depth live in the Vulkan upscale hook and are not wired
//! to this D3D12 thread yet; occlusion handling is therefore motion-only. The
//! HUD rectangle comes from the real frame either way, and if MVFG's shaders
//! or resources cannot be built the FSR path is used and the log says why.

use std::{
    collections::VecDeque,
    ffi::c_void,
    mem::ManuallyDrop,
    sync::{
        Arc, Condvar, Mutex, MutexGuard,
        atomic::{AtomicU8, AtomicU32, Ordering::Relaxed},
    },
    time::{Duration, Instant},
};

use anyhow::{Context, Result};
use ash::vk;
use windows::{
    Win32::{
        Foundation::{CloseHandle, HANDLE, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM},
        Graphics::{
            Direct3D::{D3D_FEATURE_LEVEL_12_0, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, Fxc::D3DCompile, ID3DBlob},
            Direct3D12::*,
            Dxgi::{Common::*, *},
            Gdi::ClientToScreen,
        },
        System::{
            LibraryLoader::GetModuleHandleW,
            Threading::{
                CreateEventW, GetCurrentThread, INFINITE, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
                THREAD_PRIORITY_HIGHEST, WaitForSingleObject,
            },
        },
        UI::WindowsAndMessaging::*,
    },
    core::{Interface, PCSTR, s, w},
};

use crate::{
    gpu::Gpu,
    live::{self, Id, Source},
    memory::{Buffer, Placement},
};

/// What the menu says about it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum State {
    Off,
    Starting,
    SecondCard,
    TitleCard,
    Failed,
}

static STATE: AtomicU8 = AtomicU8::new(0);
/// Pictures shown a second, made ones too; 0: none.
static SHOWN_X10: AtomicU32 = AtomicU32::new(0);

pub(crate) fn state() -> State {
    [State::Off, State::Starting, State::SecondCard, State::TitleCard, State::Failed][usize::from(STATE.load(Relaxed)).min(4)]
}

/// Pictures shown a second while it runs. (The title's own are the HUD's fps.)
pub(crate) fn shown_fps() -> Option<f32> {
    let shown = SHOWN_X10.load(Relaxed);
    (shown != 0 && matches!(state(), State::SecondCard | State::TitleCard)).then(|| shown as f32 / 10.0)
}

// ---- Between the present and the thread ----

/// Pictures that can be on their way.
const PLACES: usize = 4;

#[derive(Default)]
struct Place {
    buffer: Option<Arc<Buffer>>,
    busy: bool,
}

/// A picture on its way from the card.
#[derive(Clone, Copy)]
pub(crate) struct Picture {
    place: usize,
    /// `Shared::copied` has this value once it is there.
    pub(crate) value: u64,
    size: (u32, u32),
    format: DXGI_FORMAT,
    /// Left, top, right, bottom of our HUD: not to be moved about.
    hud: [f32; 4],
}

#[derive(Default)]
struct Pictures {
    ready: bool,
    stopped: bool,
    places: [Place; PLACES],
    /// Those on the queue, oldest first.
    waiting: VecDeque<Picture>,
    /// Pictures no place was free for.
    left_out: u32,
}

struct Shared {
    gpu: Arc<Gpu>,
    copied: vk::Semaphore,
    pictures: Mutex<Pictures>,
    came: Condvar,
}

impl Drop for Shared {
    fn drop(&mut self) {
        // SAFETY: the presenter ends its frames before it lets go of this.
        unsafe { self.gpu.device.destroy_semaphore(self.copied, None) };
    }
}

impl Shared {
    fn pictures(&self) -> MutexGuard<'_, Pictures> {
        self.pictures.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Sets what the menu says, unless this one was ended meanwhile.
    fn say(&self, state: State) {
        let pictures = self.pictures();
        if !pictures.stopped {
            STATE.store(state as u8, Relaxed);
        }
    }

    /// The next picture, waited for at most `wait`; `Err`: ended.
    fn next(&self, wait: Duration) -> std::result::Result<Option<Picture>, ()> {
        let (mut pictures, _) = self
            .came
            .wait_timeout_while(self.pictures(), wait, |p| p.waiting.is_empty() && !p.stopped)
            .unwrap_or_else(|e| e.into_inner());
        if pictures.stopped { Err(()) } else { Ok(pictures.waiting.pop_front()) }
    }

    fn is_written(&self, picture: &Picture) -> bool {
        // SAFETY: a semaphore of ours on the title's device.
        unsafe { self.gpu.device.get_semaphore_counter_value(self.copied) }.is_ok_and(|value| value >= picture.value)
    }

    /// The picture's memory once the card has written it; `None`: ended.
    fn written(&self, picture: &Picture) -> Option<Arc<Buffer>> {
        let (semaphores, values) = ([self.copied], [picture.value]);
        let info = vk::SemaphoreWaitInfo::default().semaphores(&semaphores).values(&values);
        loop {
            // SAFETY: a semaphore of ours on the title's device.
            match unsafe { self.gpu.device.wait_semaphores(&info, 200_000_000) } {
                Ok(()) => return self.pictures().places[picture.place].buffer.clone(),
                Err(vk::Result::TIMEOUT) if !self.pictures().stopped => {}
                Err(_) => return None,
            }
        }
    }
}

/// Bytes from row to row, as Direct3D wants them.
fn pitch(width: u32) -> u32 {
    (width * 4).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT)
}

/// The presenter's side, there while the switch is on.
pub(crate) struct FrameGen {
    shared: Arc<Shared>,
    value: u64,
}

impl FrameGen {
    /// `title`: the title's window.
    pub(crate) fn start(gpu: &Arc<Gpu>, title: usize) -> Result<Self> {
        let mut kind = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        // SAFETY: the device has timeline semaphores (asked for at its start).
        let copied = unsafe { gpu.device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut kind), None) }?;
        let shared = Arc::new(Shared { gpu: gpu.clone(), copied, pictures: Mutex::default(), came: Condvar::new() });
        let worker = shared.clone();
        STATE.store(State::Starting as u8, Relaxed);
        std::thread::Builder::new().name("oldwolf-frame-gen".into()).spawn(move || {
            if let Err(error) = work(&worker, title) {
                println!("oldwolf frame gen | off: {error:#}");
                worker.pictures().ready = false;
                worker.say(State::Failed);
                let _ = live::request(Id::FrameGen, 0, Source::Code);
            }
        })?;
        Ok(Self { shared, value: 0 })
    }

    pub(crate) fn copied(&self) -> vk::Semaphore {
        self.shared.copied
    }

    /// Records the copy of the finished `image`, a colour attachment that is a
    /// transfer source afterwards. `None`: nothing recorded, no place is free or
    /// the thread is not ready; this picture goes out as without all this.
    ///
    /// # Safety
    /// `cmd` is being recorded for the present queue and `image` has `extent`.
    pub(crate) unsafe fn record(
        &mut self,
        cmd: vk::CommandBuffer,
        image: vk::Image,
        extent: vk::Extent2D,
        format: vk::Format,
        hud: [f32; 4],
    ) -> Option<Picture> {
        use vk::{AccessFlags2 as Access, PipelineStageFlags2 as Stage};
        let format = match format {
            vk::Format::R8G8B8A8_UNORM => DXGI_FORMAT_R8G8B8A8_UNORM,
            vk::Format::B8G8R8A8_UNORM => DXGI_FORMAT_B8G8R8A8_UNORM,
            _ => return None,
        };
        let gpu = &self.shared.gpu;
        let mut pictures = self.shared.pictures();
        if !pictures.ready {
            return None;
        }
        let Some(place) = pictures.places.iter().position(|p| !p.busy) else {
            pictures.left_out += 1;
            return None;
        };
        let at = &mut pictures.places[place];
        let bytes = u64::from(pitch(extent.width)) * u64::from(extent.height);
        if at.buffer.as_ref().is_none_or(|b| b.size < bytes) {
            at.buffer = Buffer::new(gpu, bytes, Placement::Mapped).ok().map(Arc::new);
        }
        let buffer = at.buffer.as_ref()?.handle;
        at.busy = true;
        drop(pictures);
        let device = &gpu.device;
        let before = [vk::ImageMemoryBarrier2::default()
            .image(image)
            .subresource_range(crate::wsi::color_range())
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .src_stage_mask(Stage::ALL_COMMANDS)
            .src_access_mask(Access::MEMORY_WRITE)
            .dst_stage_mask(Stage::COPY)
            .dst_access_mask(Access::TRANSFER_READ)
            .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)];
        let region = vk::BufferImageCopy::default()
            .buffer_row_length(pitch(extent.width) / 4)
            .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
            .image_extent(extent.into());
        // SAFETY: the caller's promise; the buffer holds the rows.
        unsafe {
            crate::copy_backing::barrier(device, cmd, Stage::COPY, Access::TRANSFER_WRITE, Stage::COPY, Access::TRANSFER_WRITE);
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&before));
            device.cmd_copy_image_to_buffer(cmd, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buffer, &[region]);
            crate::copy_backing::barrier(device, cmd, Stage::COPY, Access::TRANSFER_WRITE, Stage::HOST, Access::HOST_READ);
        }
        self.value += 1;
        Some(Picture { place, value: self.value, size: (extent.width, extent.height), format, hud })
    }

    /// The commands of `picture` are on the queue: the thread may wait for it.
    pub(crate) fn submitted(&self, picture: Picture) {
        self.shared.pictures().waiting.push_back(picture);
        self.shared.came.notify_all();
    }
}

impl Drop for FrameGen {
    /// The thread ends by itself; the presenter does not wait for it.
    fn drop(&mut self) {
        self.shared.pictures().stopped = true;
        self.shared.came.notify_all();
        if state() != State::Failed {
            STATE.store(State::Off as u8, Relaxed);
        }
    }
}

// ---- When each picture is shown ----

/// Real pictures kept: the two the motion is worked out from, and those that
/// are still to be shown.
const SLOTS: usize = 4;
/// Most made pictures between two real ones (`FRAME_GEN=6`).
const MAX_MADE: u32 = 5;

/// Closer to its real picture than this a made one is left out.
const SHORT: Duration = Duration::from_millis(4);

/// When the pictures are due. A made one is shown `delay` after its real one
/// came, that one half a step later: the steps are even as long as the making
/// takes no longer than `delay`.
struct Pace {
    last: Option<Instant>,
    /// From one real picture to the next.
    every: Duration,
    delay: Duration,
    /// What the making takes.
    work: Duration,
}

impl Pace {
    fn new() -> Self {
        let ms = Duration::from_millis;
        Self { last: None, every: ms(50), delay: ms(15), work: ms(10) }
    }

    /// A real picture came; whether it goes on from the one before.
    fn came(&mut self, at: Instant) -> bool {
        let Some(last) = self.last.replace(at) else { return false };
        let new = at.saturating_duration_since(last).clamp(Duration::from_millis(8), Duration::from_millis(300));
        self.every = self.every.mul_f32(0.7) + new.mul_f32(0.3);
        true
    }

    /// For the `n - 1` made ones and last the real one that came at `at`:
    /// even steps of `every / n` from the first made one to the real one.
    fn dues(&self, at: Instant, n: u32) -> Vec<Instant> {
        let n = n.clamp(2, MAX_MADE + 1);
        let step = (self.every / n).min(Duration::from_millis(140));
        (0..n).map(|k| at + self.delay + step * k).collect()
    }

    /// A made one was ready `after` its real one came and took `work`. The
    /// delay follows in small steps: a jump of it would be seen.
    fn made(&mut self, after: Duration, work: Duration) {
        self.work = self.work.mul_f32(0.8) + work.mul_f32(0.2);
        let need = after + Duration::from_millis(2);
        let (up, down) = (Duration::from_millis(2), Duration::from_micros(100));
        self.delay = need.clamp(self.delay.saturating_sub(down), self.delay + up).min(self.every);
    }

    /// One was left out for want of time: they are tried again after a while.
    fn left_out(&mut self) {
        self.work = self.work.mul_f32(0.97);
    }
}

/// A picture to be shown.
struct Due<T> {
    at: Instant,
    /// When its real one was there.
    came: Instant,
    /// The number of its real one.
    turn: u64,
    made: bool,
    slot: usize,
    size: (u32, u32),
    format: DXGI_FORMAT,
    picture: T,
}

/// Time between two shown pictures.
#[derive(Clone, Copy, Default)]
struct Gap {
    n: u32,
    ms: f32,
    most: f32,
}

impl Gap {
    fn say(&self) -> String {
        format!("{:.1} (most {:.1})", self.ms / self.n.max(1) as f32, self.most)
    }
}

/// What was shown, for the log.
#[derive(Default)]
struct Seen {
    real: u32,
    made: u32,
    /// Made ones that were ready too late.
    late: u32,
    /// Real to made, made to real, real to real.
    gaps: [Gap; 3],
    /// From the coming of a real one to its showing.
    after: f32,
}

struct Line<T> {
    dues: VecDeque<Due<T>>,
    /// Pictures of each slot still to be shown.
    uses: [u8; SLOTS],
    seen: Seen,
    hide: bool,
    stopped: bool,
    error: Option<anyhow::Error>,
}

impl<T> Default for Line<T> {
    fn default() -> Self {
        Self { dues: VecDeque::new(), uses: [0; SLOTS], seen: Seen::default(), hide: false, stopped: false, error: None }
    }
}

impl<T> Line<T> {
    /// A made one goes before its real one, if that has not gone yet.
    fn add(&mut self, due: Due<T>) {
        let at = if due.made { self.dues.iter().position(|d| d.turn == due.turn && !d.made) } else { Some(self.dues.len()) };
        match at {
            Some(at) => {
                self.uses[due.slot] += 1;
                self.dues.insert(at, due);
            }
            None => self.seen.late += 1,
        }
    }

    /// When the next one is due. Made ones that came too late are left out,
    /// real ones never.
    fn next(&mut self, now: Instant) -> Option<Instant> {
        while let (Some(made), Some(real)) = (self.dues.front(), self.dues.get(1))
            && made.made
            && real.at <= now + SHORT
        {
            self.uses[made.slot] -= 1;
            self.dues.pop_front();
            self.seen.late += 1;
        }
        self.dues.front().map(|d| d.at)
    }
}

/// The line between the thread that makes and the one that shows.
#[derive(Default)]
struct Lineup {
    line: Mutex<Line<ID3D12Resource>>,
    changed: Condvar,
}

impl Lineup {
    fn line(&self) -> MutexGuard<'_, Line<ID3D12Resource>> {
        self.line.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn change(&self, change: impl FnOnce(&mut Line<ID3D12Resource>)) {
        change(&mut self.line());
        self.changed.notify_all();
    }

    /// Waits until nothing of these slots is to be shown any more.
    fn free(&self, slots: std::ops::Range<usize>) -> Result<()> {
        let mut line = self
            .changed
            .wait_while(self.line(), |l| l.error.is_none() && l.uses[slots.clone()].iter().any(|&n| n > 0))
            .unwrap_or_else(|e| e.into_inner());
        line.error.take().map_or(Ok(()), Err)
    }

    /// The next picture, once it is due; `None`: ended.
    fn next(&self, mut hide: impl FnMut()) -> Option<Due<ID3D12Resource>> {
        // The last bit is slept: that is the more exact.
        const LAST_BIT: Duration = Duration::from_millis(2);
        let mut line = self.line();
        loop {
            if line.stopped {
                return None;
            }
            if std::mem::take(&mut line.hide) {
                line.dues.clear();
                line.uses = [0; SLOTS];
                self.changed.notify_all();
                hide();
            }
            let now = Instant::now();
            let left = line.next(now).map(|at| at.saturating_duration_since(now));
            line = match left {
                None => self.changed.wait(line).unwrap_or_else(|e| e.into_inner()),
                Some(Duration::ZERO) => return line.dues.pop_front(),
                Some(left) if left > LAST_BIT => {
                    self.changed.wait_timeout(line, left - LAST_BIT).unwrap_or_else(|e| e.into_inner()).0
                }
                Some(left) => {
                    drop(line);
                    std::thread::sleep(left);
                    self.line()
                }
            };
        }
    }
}

// ---- The threads ----

/// With half of the picture moved further than this many pixels between two
/// real ones (a fast turn), no picture is made: the motion search cannot follow
/// such a jump and the made one came out torn.
const FAST_PX: f32 = 48.0;

/// No real picture for this long: our window goes, the title's shows.
const STILL: Duration = Duration::from_secs(1);

fn work(shared: &Shared, title: usize) -> Result<()> {
    let began = Instant::now();
    // SAFETY: this very thread.
    let _ = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
    let (device, name, second) = open_card(&shared.gpu)?;
    let pipes = Pipes::new(&device).context("shaders")?;
    let lineup = Arc::new(Lineup::default());
    let shower = {
        let (lineup, device) = (lineup.clone(), device.clone());
        std::thread::Builder::new().name("oldwolf-frame-gen-show".into()).spawn(move || {
            if let Err(error) = show(&lineup, &device, title) {
                lineup.change(|l| l.error = Some(error));
            }
        })?
    };
    println!("oldwolf frame gen | on {name} ({}) | ready after {} ms", if second { "second card" } else { "the title's card" }, began.elapsed().as_millis());
    shared.say(if second { State::SecondCard } else { State::TitleCard });
    shared.pictures().ready = true;
    let done = make(shared, &lineup, &device, pipes, &name, second, title);
    lineup.change(|l| l.stopped = true);
    let _ = shower.join();
    SHOWN_X10.store(0, Relaxed);
    done
}

/// Takes the real pictures, makes those between and hands both on.
fn make(shared: &Shared, lineup: &Lineup, device: &ID3D12Device, pipes: Pipes, name: &str, second: bool, title: usize) -> Result<()> {
    let (mut pipes, mut maker) = (Some(pipes), None::<Maker>);
    let (mut pace, mut count, mut turn) = (Pace::new(), Count::new(), 0);
    loop {
        let Ok(picture) = shared.next(STILL) else { return Ok(()) };
        let Some(picture) = picture else {
            lineup.change(|l| l.hide = true);
            pace.last = None;
            continue;
        };
        let waited_for_us = shared.is_written(&picture);
        let Some(buffer) = shared.written(&picture) else { return Ok(()) };
        let started = Instant::now();
        let free = || shared.pictures().places[picture.place].busy = false;
        if !crate::hud::is_owner_foreground(title) {
            free();
            lineup.change(|l| l.hide = true);
            pace.last = None;
            continue;
        }
        let maker = match &mut maker {
            Some(maker) => maker,
            empty => empty.insert(Maker::new(device, !second, pipes.take().context("one maker")?, picture.size, picture.format)?),
        };
        if (maker.bench.textures.size, maker.bench.textures.format) != (picture.size, picture.format) {
            lineup.free(0..SLOTS)?;
            maker.fit(picture.size, picture.format)?;
            pace.last = None;
        }
        let slot = maker.next_slot();
        lineup.free(slot..slot + 1)?;
        // One that waited for us came earlier: about when it was to be expected.
        let came = pace.last.filter(|_| waited_for_us).map_or(started, |last| (last + pace.every).min(started));
        let goes_on = pace.came(came);
        let n = live::int(Id::FrameGen).clamp(2, 6) as u32;
        let dues = pace.dues(came, n);
        let real_due = *dues.last().unwrap();
        let makes = goes_on && started + pace.work + SHORT < real_due;
        let from = buffer.mapping().context("picture memory")?;
        // SAFETY: the card has written the rows, and the place is ours until `free`.
        unsafe { maker.take(from.as_ptr().cast(), makes)? };
        free();
        turn += 1;
        // No lasting borrow of the textures here: `maker.make` below needs
        // `maker` mutably on every made picture of the multiplier loop.
        let (size, format) = (maker.bench.textures.size, maker.bench.textures.format);
        let due = |at, made, of: &ID3D12Resource| Due { at, came, turn, made, slot, size, format, picture: of.clone() };
        // Whatever becomes of the made one: the real one is on its way.
        let real = due(if goes_on { real_due } else { started }, false, &maker.bench.textures.pictures[slot]);
        lineup.change(|l| l.add(real));
        count.real += 1;
        if maker.moved_px > FAST_PX {
            count.fast += 1;
        } else if makes {
            let mvfg = live::int(Id::FrameGenerator) == 1;
            for k in 1..n {
                let made = due(dues[(k - 1) as usize], true, &maker.bench.textures.made[slot * MAX_MADE as usize + (k - 1) as usize]);
                maker.make(k as f32 / n as f32, picture.hud, (k - 1) as usize, mvfg)?;
                lineup.change(|l| l.add(made));
            }
            pace.made(came.elapsed(), started.elapsed());
            count.made(started.elapsed(), &maker.ms);
        } else if goes_on {
            count.slow += 1;
            pace.left_out();
        }
        count.say(name, shared, lineup);
    }
}

/// Shows each picture when it is due.
fn show(lineup: &Lineup, device: &ID3D12Device, title: usize) -> Result<()> {
    // SAFETY: this very thread. (It does next to nothing, but at a time.)
    let _ = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) };
    let mut window = Window::open(title)?;
    let mut screen: Option<Screen> = None;
    let mut last: Option<(Instant, bool)> = None;
    let (mut since, mut shown) = (Instant::now(), 0);
    while let Some(due) = lineup.next(|| {
        window.hide();
        last = None;
    }) {
        let screen = match &mut screen {
            Some(screen) => screen,
            empty => empty.insert(Screen::new(device, window.hwnd, due.size, due.format)?),
        };
        screen.show(&due)?;
        window.follow();
        let now = Instant::now();
        let before = last.replace((now, due.made));
        lineup.change(|l| {
            l.uses[due.slot] -= 1;
            let seen = &mut l.seen;
            if due.made {
                seen.made += 1;
            } else {
                seen.real += 1;
                seen.after += (now - due.came).as_secs_f32() * 1e3;
            }
            if let Some((then, made)) = before {
                let gap = &mut seen.gaps[if due.made { 0 } else { 2 - usize::from(made) }];
                let ms = (now - then).as_secs_f32() * 1e3;
                *gap = Gap { n: gap.n + 1, ms: gap.ms + ms, most: gap.most.max(ms) };
            }
        });
        shown += 1;
        let took = since.elapsed();
        if took >= Duration::from_millis(500) {
            SHOWN_X10.store((shown as f32 * 10.0 / took.as_secs_f32()).round().max(1.0) as u32, Relaxed);
            (since, shown) = (Instant::now(), 0);
        }
    }
    Ok(())
}

/// For the log.
struct Count {
    since: Instant,
    real: u32,
    fast: u32,
    slow: u32,
    made: u32,
    work: f32,
    ms: [f32; PARTS],
}

impl Count {
    fn new() -> Self {
        Self { since: Instant::now(), real: 0, fast: 0, slow: 0, made: 0, work: 0.0, ms: [0.0; PARTS] }
    }

    fn made(&mut self, work: Duration, ms: &[f32; PARTS]) {
        self.made += 1;
        self.work += work.as_secs_f32() * 1e3;
        self.ms.iter_mut().zip(ms).for_each(|(sum, ms)| *sum += ms);
    }

    fn say(&mut self, name: &str, shared: &Shared, lineup: &Lineup) {
        let took = self.since.elapsed().as_secs_f32();
        if took < 10.0 {
            return;
        }
        let seen = std::mem::take(&mut lineup.line().seen);
        let left_out = std::mem::take(&mut shared.pictures().left_out);
        let [to_made, to_real, real_real] = seen.gaps.map(|g| g.say());
        let of = |ms: f32| ms / self.made.max(1) as f32;
        let [copy, pyramid, motion, choice, picture] = self.ms.map(of);
        println!(
            "oldwolf frame gen | {name} | generator={} | the title's={:.1} shown={:.1} (real={:.1} made={:.1}) a second | real ones left out={left_out} | not made: too fast={} no time={} ready too late={} | ms between two: real to made={to_made} made to real={to_real} real to real={real_real} | ms to make one={:.1}: copy={copy:.1}, on its card: pyramid={pyramid:.1} motion={motion:.1} choice={choice:.1} picture={picture:.1} | real ones shown after ms={:.1}",
            if live::int(Id::FrameGenerator) == 1 { "mvfg" } else { "fsr" },
            (self.real + left_out) as f32 / took,
            (seen.real + seen.made) as f32 / took,
            seen.real as f32 / took,
            seen.made as f32 / took,
            self.fast,
            self.slow,
            seen.late,
            of(self.work),
            seen.after / seen.real.max(1) as f32,
        );
        *self = Self::new();
    }
}

// ---- The window ----

/// A window over the title's picture that takes no focus and hands the mouse
/// on. Not a child of the title's: a title that stands would hold it too.
struct Window {
    hwnd: HWND,
    title: usize,
    place: Option<RECT>,
}

extern "system" fn window_proc(hwnd: HWND, message: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    // SAFETY: plain window calls on our own window and the title's.
    unsafe {
        match message {
            WM_MOUSEACTIVATE => LRESULT(MA_NOACTIVATE as isize),
            WM_SETCURSOR => {
                SetCursor(None);
                LRESULT(1)
            }
            // Ours lies exactly over the title's: the same places.
            WM_MOUSEFIRST..=WM_MOUSELAST => {
                let title = HWND(GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut c_void);
                let _ = PostMessageW(Some(title), message, wparam, lparam);
                LRESULT(0)
            }
            WM_ERASEBKGND => LRESULT(1),
            WM_DESTROY => {
                PostQuitMessage(0);
                LRESULT(0)
            }
            _ => DefWindowProcW(hwnd, message, wparam, lparam),
        }
    }
}

impl Window {
    fn open(title: usize) -> Result<Self> {
        let (tell, told) = std::sync::mpsc::sync_channel(1);
        std::thread::Builder::new().name("oldwolf-frame-gen-window".into()).spawn(move || {
            // SAFETY: a window of this thread's own, and its messages.
            unsafe {
                let instance = GetModuleHandleW(None).unwrap_or_default().into();
                let class = w!("OldWolfFrameGen");
                // (Refused when it is there from the last time.)
                RegisterClassW(&WNDCLASSW { lpfnWndProc: Some(window_proc), hInstance: instance, lpszClassName: class, ..Default::default() });
                let made = CreateWindowExW(
                    WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
                    class,
                    None,
                    WS_POPUP,
                    0,
                    0,
                    16,
                    16,
                    None,
                    None,
                    Some(instance),
                    None,
                );
                if let Ok(hwnd) = &made {
                    SetWindowLongPtrW(*hwnd, GWLP_USERDATA, title as isize);
                }
                let there = made.is_ok();
                let _ = tell.send(made.map(|hwnd| hwnd.0 as usize));
                let mut message = MSG::default();
                while there && GetMessageW(&mut message, None, 0, 0).0 > 0 {
                    DispatchMessageW(&message);
                }
            }
        })?;
        let hwnd = told.recv().context("window thread")?.context("window")?;
        Ok(Self { hwnd: HWND(hwnd as *mut c_void), title, place: None })
    }

    /// Puts it where the title's picture is.
    fn follow(&mut self) {
        let title = HWND(self.title as *mut c_void);
        let (mut rect, mut at) = (RECT::default(), POINT::default());
        // SAFETY: plain window calls; the title's window lives as long as the title.
        unsafe {
            if GetClientRect(title, &mut rect).is_err() || !ClientToScreen(title, &mut at).as_bool() {
                return self.hide();
            }
            let place = RECT { left: at.x, top: at.y, right: at.x + rect.right, bottom: at.y + rect.bottom };
            if self.place != Some(place) {
                let flags = SWP_NOACTIVATE | SWP_SHOWWINDOW | SWP_ASYNCWINDOWPOS;
                let _ = SetWindowPos(self.hwnd, Some(HWND_TOPMOST), at.x, at.y, rect.right, rect.bottom, flags);
                self.place = Some(place);
            }
        }
    }

    fn hide(&mut self) {
        if self.place.take().is_some() {
            SHOWN_X10.store(0, Relaxed);
            // SAFETY: our own window.
            let _ = unsafe { ShowWindowAsync(self.hwnd, SW_HIDE) };
        }
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        // SAFETY: our own window; its thread destroys it and ends.
        let _ = unsafe { PostMessageW(Some(self.hwnd), WM_CLOSE, WPARAM(0), LPARAM(0)) };
    }
}

// ---- Direct3D 12 ----

const BACKS: u32 = 3;
/// 1/2 to 1/64 of the picture.
const LEVELS: usize = 6;
/// The motion at 1/64 to 1/4 of the picture.
const STAGES: usize = 5;
/// The stage read back for [`FAST_PX`], 1/32 of the picture.
const READ_STAGE: usize = 1;
/// The furthest motion, in parts of the picture.
const FURTHEST: f32 = 0.25;

const LUMA: DXGI_FORMAT = DXGI_FORMAT_R8G8_UNORM;
const MOTION: DXGI_FORMAT = DXGI_FORMAT_R16G16_FLOAT;
/// The other motions; how much each counts.
const CHOICE: [DXGI_FORMAT; 2] = [DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM];
/// How a texture rests: one thread may draw from it while the other shows it.
const READ: D3D12_RESOURCE_STATES =
    D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_COPY_SOURCE.0);

/// The card to work on, its name, and whether it is another than the title's.
fn open_card(gpu: &Gpu) -> Result<(ID3D12Device, String, bool)> {
    let mut cards = Vec::new();
    // SAFETY: plain listing of the adapters.
    unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1()?;
        for n in 0.. {
            let Ok(adapter) = factory.EnumAdapters1(n) else { break };
            let desc = adapter.GetDesc1()?;
            // 0x1414: Microsoft's own, which draws on the processor.
            if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 || desc.VendorId == 0x1414 {
                continue;
            }
            let titles = (desc.VendorId, desc.DeviceId) == (gpu.properties.vendor_id, gpu.properties.device_id);
            let name = String::from_utf16_lossy(&desc.Description).trim_end_matches('\0').to_owned();
            // A processor's own graphics first: it has nothing else to do.
            cards.push((titles, desc.VendorId != 0x8086, name, adapter));
        }
    }
    cards.sort_by_key(|(titles, other, ..)| (*titles, *other));
    for (titles, _, name, adapter) in cards {
        let mut device = None::<ID3D12Device>;
        // SAFETY: an adapter of the list above.
        match unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device) } {
            Ok(()) if device.is_some() => return Ok((device.unwrap(), name, !titles)),
            Ok(()) => {}
            Err(error) => println!("oldwolf frame gen | not on {name}: {error}"),
        }
    }
    anyhow::bail!("no card has Direct3D 12")
}

fn transition(resource: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: borrowed(resource),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: from,
                StateAfter: to,
            }),
        },
    }
}

/// The pointer alone, for a description that is read at once.
fn borrowed(resource: &ID3D12Resource) -> ManuallyDrop<Option<ID3D12Resource>> {
    // SAFETY: an interface is one pointer, and nobody releases this copy.
    unsafe { std::mem::transmute_copy(resource) }
}

fn compile(source: &str, entry: PCSTR, target: PCSTR) -> Result<ID3DBlob> {
    let (mut code, mut errors) = (None, None);
    // SAFETY: the source's own bytes and out pointers. (Flag 0 is the first
    // level of optimization: quick to compile and no slower on the card.)
    let done = unsafe {
        D3DCompile(source.as_ptr().cast(), source.len(), None, None, None, entry, target, 0, 0, &mut code, Some(&mut errors))
    };
    if let (Err(error), Some(errors)) = (&done, errors) {
        let errors: ID3DBlob = errors;
        // SAFETY: the compiler's text.
        let text = unsafe { std::slice::from_raw_parts(errors.GetBufferPointer().cast::<u8>(), errors.GetBufferSize()) };
        anyhow::bail!("{error}: {}", String::from_utf8_lossy(text).trim());
    }
    done?;
    code.context("no code")
}

/// Pixel shaders of one file; its vertex shader and what they are given.
struct Shaders {
    source: &'static str,
    vertex: ID3DBlob,
    root: ID3D12RootSignature,
}

const DOWN: &str = include_str!("frame_gen/down.hlsl");
const MVFG: &str = include_str!("frame_gen/mvfg.hlsl");
const FLOW: &str = include_str!("frame_gen/flow.hlsl");
const WARP: &str = include_str!("frame_gen/warp.hlsl");

impl Shaders {
    fn new(device: &ID3D12Device, source: &'static str) -> Result<Self> {
        let vertex = compile(source, s!("vs"), s!("vs_5_1"))?;
        // SAFETY: the code holds the root signature.
        let root = unsafe {
            device.CreateRootSignature(0, std::slice::from_raw_parts(vertex.GetBufferPointer().cast::<u8>(), vertex.GetBufferSize()))
        }?;
        Ok(Self { source, vertex, root })
    }

    fn pixel(&self, device: &ID3D12Device, entry: PCSTR, formats: &[DXGI_FORMAT]) -> Result<ID3D12PipelineState> {
        let pixel = compile(self.source, entry, s!("ps_5_1"))?;
        // SAFETY: code and root signature live until the pipeline is made.
        unsafe {
            let code = |b: &ID3DBlob| D3D12_SHADER_BYTECODE { pShaderBytecode: b.GetBufferPointer(), BytecodeLength: b.GetBufferSize() };
            let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&self.root),
                VS: code(&self.vertex),
                PS: code(&pixel),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC { FillMode: D3D12_FILL_MODE_SOLID, CullMode: D3D12_CULL_MODE_NONE, ..Default::default() },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: formats.len() as u32,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            desc.RTVFormats[..formats.len()].copy_from_slice(formats);
            desc.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
            Ok(device.CreateGraphicsPipelineState(&desc)?)
        }
    }
}

struct Pipes {
    down_root: ID3D12RootSignature,
    down_picture: ID3D12PipelineState,
    down_level: ID3D12PipelineState,
    flow_root: ID3D12RootSignature,
    coarse: ID3D12PipelineState,
    middle: ID3D12PipelineState,
    fine: ID3D12PipelineState,
    smooth: ID3D12PipelineState,
    warp_root: ID3D12RootSignature,
    choose: ID3D12PipelineState,
    /// For the two orders of colours a window can have.
    warp: [ID3D12PipelineState; 2],
    /// The MVFG generator (`FRAME_GENERATOR=1`), built on first asking for
    /// it so the FSR path pays nothing for it; `None` until then, and after
    /// a failed build (logged where it failed, FSR is used instead).
    mvfg: Option<MvfgPipes>,
}

impl Pipes {
    fn new(device: &ID3D12Device) -> Result<Self> {
        let (down, flow, warp) = (Shaders::new(device, DOWN)?, Shaders::new(device, FLOW)?, Shaders::new(device, WARP)?);
        Ok(Self {
            down_picture: down.pixel(device, s!("down_rgb_ps"), &[LUMA])?,
            down_level: down.pixel(device, s!("down_pyr_ps"), &[LUMA])?,
            down_root: down.root,
            coarse: flow.pixel(device, s!("coarse_ps"), &[MOTION])?,
            middle: flow.pixel(device, s!("mid_ps"), &[MOTION])?,
            fine: flow.pixel(device, s!("fine_ps"), &[MOTION])?,
            smooth: flow.pixel(device, s!("smooth_ps"), &[MOTION])?,
            flow_root: flow.root,
            choose: warp.pixel(device, s!("choose_ps"), &CHOICE)?,
            warp: [
                warp.pixel(device, s!("warp_ps"), &[DXGI_FORMAT_R8G8B8A8_UNORM])?,
                warp.pixel(device, s!("warp_ps"), &[DXGI_FORMAT_B8G8R8A8_UNORM])?,
            ],
            warp_root: warp.root,
            mvfg: None,
        })
    }
}

// ---- The MVFG generator (FRAME_GENERATOR=1) ----
//
// Ported from LARP's mvfg (crates/larp-gpu/src/mvfg.rs + mvfg.hlsl, GPL-3.0),
// itself from the ps5-mvfg fork; see frame_gen/mvfg.hlsl for what is the same
// and what is adapted (estimated flow instead of title vectors, flat synthetic
// depth, HUD rectangle instead of the interface pass).

/// MVFG pyramid levels below the motion size (7 textures in all, as LARP).
const MVFG_LEVELS: usize = 6;
/// Descriptors in one MVFG table: t0-t2 (frame A, frame B, flow), then u0
/// (dilated motion), u1 (keys), u2-u8 (the levels), u9 (the made picture).
const MVFG_TABLE: usize = 13;
/// The passes, by the shader's PASS number.
const MVFG_CLEAR: usize = 0;
const MVFG_PREP: usize = 1;
const MVFG_KEYS: usize = 2;
const MVFG_SCATTER: usize = 3;
const MVFG_DOWN: usize = 4;
const MVFG_UP: usize = 5;
const MVFG_RESOLVE: usize = 6;
const MVFG_PASSES: usize = 7;

/// `Constants` in mvfg.hlsl, as 32-bit root constants.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MvfgConstants {
    rsz: [u32; 2],
    osz: [u32; 2],
    t: f32,
    level: u32,
    flags: u32,
    pad: u32,
    hud: [f32; 4],
}
const MVFG_CONSTANTS: u32 = 12;
const _: () = assert!(size_of::<MvfgConstants>() == MVFG_CONSTANTS as usize * 4);

/// Whether a made picture is drawn by MVFG: asked for, and both its pipelines
/// and its per-size resources were built. Anything else is the FSR warp.
fn use_mvfg(want: bool, pipes: bool, textures: bool) -> bool {
    want && pipes && textures
}

struct MvfgPipes {
    root: ID3D12RootSignature,
    passes: [ID3D12PipelineState; MVFG_PASSES],
}

impl MvfgPipes {
    fn new(device: &ID3D12Device) -> Result<Self> {
        let range = |kind, count, at| D3D12_DESCRIPTOR_RANGE {
            RangeType: kind,
            NumDescriptors: count,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: at,
        };
        let ranges = [range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3, 0), range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 10, 3)];
        let params = [
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: MVFG_CONSTANTS },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: ranges.len() as u32,
                        pDescriptorRanges: ranges.as_ptr(),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let sampler = D3D12_STATIC_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
            MaxLOD: f32::MAX,
            ShaderRegister: 0,
            RegisterSpace: 0,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            ..Default::default()
        };
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: 1,
            pStaticSamplers: &sampler,
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        // SAFETY: the description points at the live parameters, ranges and
        // sampler; the blob's bytes are used before it is dropped.
        let root = unsafe {
            let mut blob: Option<ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None).context("mvfg root signature")?;
            let blob = blob.context("mvfg root signature: no blob")?;
            device.CreateRootSignature(0, std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()))?
        };
        let mut passes = Vec::with_capacity(MVFG_PASSES);
        for pass in 0..MVFG_PASSES {
            let source = format!("#define PASS {pass}\n{MVFG}");
            let code = compile(&source, s!("main"), s!("cs_5_1")).with_context(|| format!("mvfg pass {pass}"))?;
            // SAFETY: code and root signature live until the pipeline is made.
            let pso = unsafe {
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.GetBufferPointer(), BytecodeLength: code.GetBufferSize() },
                    ..Default::default()
                })
            }
            .with_context(|| format!("mvfg pass {pass} pipeline"))?;
            passes.push(pso);
        }
        Ok(Self { root, passes: passes.try_into().map_err(|_| anyhow::anyhow!("mvfg passes"))? })
    }
}

/// A buffer the processor writes (`upload`) or reads, mapped for good.
fn host_buffer(device: &ID3D12Device, bytes: u64, upload: bool) -> Result<(ID3D12Resource, *mut u8)> {
    let (kind, state) = if upload {
        (D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ)
    } else {
        (D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST)
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let (mut made, mut at) = (None::<ID3D12Resource>, std::ptr::null_mut());
    // SAFETY: a plain buffer; it stays mapped as long as it lives.
    unsafe {
        let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
        device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made)?;
        let made = made.context("no buffer")?;
        made.Map(0, None, Some(&mut at))?;
        Ok((made, at.cast()))
    }
}

fn texture(device: &ID3D12Device, size: (u32, u32), format: DXGI_FORMAT, state: D3D12_RESOURCE_STATES) -> Result<ID3D12Resource> {
    texture_with(device, size, format, state, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)
}

fn texture_with(
    device: &ID3D12Device,
    (width, height): (u32, u32),
    format: DXGI_FORMAT,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Result<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(width),
        Height: height,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: flags,
        ..Default::default()
    };
    let mut made = None;
    // SAFETY: a plain texture.
    unsafe {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made)?;
    }
    made.context("no texture")
}

fn rows(buffer: &ID3D12Resource, format: DXGI_FORMAT, (width, height): (u32, u32)) -> D3D12_TEXTURE_COPY_LOCATION {
    let footprint = D3D12_SUBRESOURCE_FOOTPRINT { Format: format, Width: width, Height: height, Depth: 1, RowPitch: pitch(width) };
    D3D12_TEXTURE_COPY_LOCATION {
        pResource: borrowed(buffer),
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: 0, Footprint: footprint } },
    }
}

fn whole(texture: &ID3D12Resource) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        pResource: borrowed(texture),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    }
}

/// Places in the heap of views, those of the first two for each slot: both
/// pictures, the motion and what is chosen from it; what the pyramids are made
/// of; what the stages read.
const V_PAIR: usize = 0;
const V_DOWN: usize = V_PAIR + SLOTS * 5;
const V_STAGES: usize = V_DOWN + SLOTS * LEVELS;
const V_SMOOTH: usize = V_STAGES + SLOTS * STAGES * 5;
const VIEWS: usize = V_SMOOTH + 5;

/// Places in the heap of targets.
const T_MOTION: usize = 0;
const T_CHOICE: usize = 1;
const T_MADE: usize = T_CHOICE + 2;
const T_PYRAMIDS: usize = T_MADE + SLOTS * MAX_MADE as usize;
const T_STAGES: usize = T_PYRAMIDS + SLOTS * LEVELS;
const TARGETS: usize = T_STAGES + STAGES;

/// The slot of the picture before that of `slot`: they are taken in turn.
fn before(slot: usize) -> usize {
    (slot + SLOTS - 1) % SLOTS
}

/// Everything of one picture size.
struct Textures {
    size: (u32, u32),
    format: DXGI_FORMAT,
    upload: (ID3D12Resource, *mut u8),
    /// The last real pictures, their pyramids and the made one before each.
    pictures: Vec<ID3D12Resource>,
    levels: [(u32, u32); LEVELS],
    pyramids: Vec<Vec<ID3D12Resource>>,
    made: Vec<ID3D12Resource>,
    stages: Vec<ID3D12Resource>,
    /// The motion that counts, at 1/4 of the picture.
    motion: ID3D12Resource,
    /// The other motions that may fit and how much each counts, likewise.
    choice: [ID3D12Resource; 2],
    read: (ID3D12Resource, *mut u8),
    views: ID3D12DescriptorHeap,
    targets: ID3D12DescriptorHeap,
    view_step: usize,
    target_step: usize,
    /// MVFG's resources, made on first asking for it (see `Pipes::mvfg`);
    /// `None` until then, and after a failed making (FSR is used instead).
    mvfg: Option<MvfgTextures>,
}

impl Textures {
    fn new(device: &ID3D12Device, size: (u32, u32), format: DXGI_FORMAT) -> Result<Self> {
        let mut levels = [size; LEVELS];
        for n in 0..LEVELS {
            let (w, h) = if n == 0 { size } else { levels[n - 1] };
            levels[n] = (w.div_ceil(2).max(1), h.div_ceil(2).max(1));
        }
        let pictures = || (0..SLOTS).map(|_| texture(device, size, format, READ)).collect::<Result<Vec<_>>>();
        let pyramid = || levels.iter().map(|&l| texture(device, l, LUMA, READ)).collect::<Result<Vec<_>>>();
        let read_size = levels[LEVELS - 1 - READ_STAGE];
        // SAFETY: heaps and views of the textures made here.
        unsafe {
            let heap = |kind, count: usize, flags| {
                device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: count as u32,
                    Flags: flags,
                    NodeMask: 0,
                })
            };
            let new = Self {
                size,
                format,
                upload: host_buffer(device, u64::from(pitch(size.0)) * u64::from(size.1), true)?,
                pictures: pictures()?,
                levels,
                pyramids: (0..SLOTS).map(|_| pyramid()).collect::<Result<_>>()?,
                made: (0..SLOTS * MAX_MADE as usize)
                    .map(|_| {
                        texture_with(
                            device,
                            size,
                            format,
                            READ,
                            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        )
                    })
                    .collect::<Result<Vec<_>>>()?,
                stages: (0..STAGES).map(|n| texture(device, levels[LEVELS - 1 - n], MOTION, READ)).collect::<Result<_>>()?,
                motion: texture(device, levels[1], MOTION, READ)?,
                choice: [texture(device, levels[1], CHOICE[0], READ)?, texture(device, levels[1], CHOICE[1], READ)?],
                read: host_buffer(device, u64::from(pitch(read_size.0)) * u64::from(read_size.1), false)?,
                views: heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, VIEWS, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE)?,
                targets: heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, TARGETS, D3D12_DESCRIPTOR_HEAP_FLAG_NONE)?,
                view_step: device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize,
                target_step: device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize,
                mvfg: None,
            };
            let first = new.views.GetCPUDescriptorHandleForHeapStart().ptr;
            let view = |n: usize, of: &ID3D12Resource, format| {
                let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: format,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
                };
                device.CreateShaderResourceView(of, Some(&desc), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: first + n * new.view_step });
            };
            for now in 0..SLOTS {
                let (old_pyramid, new_pyramid) = (&new.pyramids[before(now)], &new.pyramids[now]);
                let pair = V_PAIR + now * 5;
                view(pair, &new.pictures[before(now)], format);
                view(pair + 1, &new.pictures[now], format);
                view(pair + 2, &new.motion, MOTION);
                view(pair + 3, &new.choice[0], CHOICE[0]);
                view(pair + 4, &new.choice[1], CHOICE[1]);
                view(V_DOWN + now * LEVELS, &new.pictures[now], format);
                for n in 1..LEVELS {
                    view(V_DOWN + now * LEVELS + n, &new_pyramid[n - 1], LUMA);
                }
                for stage in 0..STAGES {
                    let (at, level) = (V_STAGES + (now * STAGES + stage) * 5, LEVELS - 1 - stage);
                    view(at, &old_pyramid[level], LUMA);
                    view(at + 1, &new_pyramid[level], LUMA);
                    // (The first stage has none before it and does not look.)
                    view(at + 2, if stage == 0 { &new.motion } else { &new.stages[stage - 1] }, MOTION);
                    view(at + 3, &old_pyramid[0], LUMA);
                    view(at + 4, &new_pyramid[0], LUMA);
                }
            }
            view(V_SMOOTH, &new.stages[STAGES - 1], MOTION);
            for n in 1..5 {
                view(V_SMOOTH + n, &new.pyramids[0][0], LUMA);
            }
            let target = |n: usize, of: &ID3D12Resource| {
                device.CreateRenderTargetView(of, None, new.target(n));
            };
            target(T_MOTION, &new.motion);
            new.choice.iter().enumerate().for_each(|(n, choice)| target(T_CHOICE + n, choice));
            new.made.iter().enumerate().for_each(|(n, made)| target(T_MADE + n, made));
            new.pyramids.iter().flatten().enumerate().for_each(|(n, level)| target(T_PYRAMIDS + n, level));
            new.stages.iter().enumerate().for_each(|(n, stage)| target(T_STAGES + n, stage));
            Ok(new)
        }
    }

    fn target(&self, n: usize) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        // SAFETY: a heap of ours.
        let first = unsafe { self.targets.GetCPUDescriptorHandleForHeapStart() }.ptr;
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: first + n * self.target_step }
    }

    /// One draw over all of `into`, the targets from `n` on.
    ///
    /// # Safety
    /// `list` is open, with the root signature of `pipe` and our views set.
    unsafe fn draw(
        &self,
        list: &ID3D12GraphicsCommandList,
        (n, into): (usize, &[ID3D12Resource]),
        (width, height): (u32, u32),
        pipe: &ID3D12PipelineState,
        constants: &[f32],
        views: usize,
    ) {
        let turn = |from, to| into.iter().map(|t| transition(t, from, to)).collect::<Vec<_>>();
        // SAFETY: the caller's promise.
        unsafe {
            list.ResourceBarrier(&turn(READ, D3D12_RESOURCE_STATE_RENDER_TARGET));
            list.OMSetRenderTargets(into.len() as u32, Some(&self.target(n)), true, None);
            list.SetPipelineState(pipe);
            list.SetGraphicsRoot32BitConstants(0, constants.len() as u32, constants.as_ptr().cast(), 0);
            let first = self.views.GetGPUDescriptorHandleForHeapStart().ptr;
            list.SetGraphicsRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: first + (views * self.view_step) as u64 });
            list.RSSetViewports(&[D3D12_VIEWPORT { Width: width as f32, Height: height as f32, MaxDepth: 1.0, ..Default::default() }]);
            list.RSSetScissorRects(&[RECT { left: 0, top: 0, right: width as i32, bottom: height as i32 }]);
            list.DrawInstanced(3, 1, 0, 0);
            list.ResourceBarrier(&turn(D3D12_RESOURCE_STATE_RENDER_TARGET, READ));
        }
    }
}

/// MVFG's own resources for one picture size, resting in unordered access.
/// The descriptor tables (one per slot and made picture) point at the pair of
/// real pictures, the smoothed flow and the made picture of [`Textures`], so
/// they are written once here and only the table changes per dispatch. (The
/// resources themselves are only read through those descriptors; the fields
/// keep them alive.)
#[allow(dead_code)]
struct MvfgTextures {
    /// The converted motion (`prep` writes it), at the motion size.
    dil: ID3D12Resource,
    /// Scatter keys, one a motion texel.
    keys: ID3D12Resource,
    /// The gap-fill pyramid, level 0 at the motion size.
    levels: Vec<ID3D12Resource>,
    level_sizes: Vec<(u32, u32)>,
    views: ID3D12DescriptorHeap,
    view_step: usize,
}

impl MvfgTextures {
    fn new(device: &ID3D12Device, t: &Textures) -> Result<Self> {
        let rsz = t.levels[1];
        let mut level_sizes = Vec::with_capacity(MVFG_LEVELS + 1);
        let mut size = rsz;
        for level in 0..=MVFG_LEVELS {
            if level > 0 {
                size = (size.0.div_ceil(2).max(1), size.1.div_ceil(2).max(1));
            }
            level_sizes.push(size);
        }
        let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let motion_format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        let dil = texture_with(device, rsz, motion_format, state, uav).context("mvfg dilated motion")?;
        let levels = level_sizes
            .iter()
            .map(|&s| texture_with(device, s, motion_format, state, uav))
            .collect::<Result<Vec<_>>>()
            .context("mvfg motion levels")?;
        let keys = uav_buffer(device, u64::from(rsz.0) * u64::from(rsz.1) * 4).context("mvfg scatter keys")?;
        // SAFETY: a heap and views of the textures made here and of `t`'s,
        // which live as long as this does (both are fields of `Textures`).
        unsafe {
            let views: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: (SLOTS * MAX_MADE as usize * MVFG_TABLE) as u32,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
            let new = Self {
                dil,
                keys,
                levels,
                level_sizes,
                views,
                view_step: device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize,
            };
            let first = new.views.GetCPUDescriptorHandleForHeapStart().ptr;
            let at = |n: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: first + n * new.view_step };
            let srv = |n: usize, of: &ID3D12Resource, format| {
                let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: format,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                    },
                };
                device.CreateShaderResourceView(of, Some(&desc), at(n));
            };
            let uav_tex = |n: usize, of: &ID3D12Resource, format| {
                let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: format,
                    ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
                    },
                };
                device.CreateUnorderedAccessView(of, None::<&ID3D12Resource>, Some(&desc), at(n));
            };
            for now in 0..SLOTS {
                for k in 0..MAX_MADE as usize {
                    let table = (now * MAX_MADE as usize + k) * MVFG_TABLE;
                    srv(table, &t.pictures[before(now)], t.format);
                    srv(table + 1, &t.pictures[now], t.format);
                    srv(table + 2, &t.motion, MOTION);
                    uav_tex(table + 3, &new.dil, motion_format);
                    let keys = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                        Format: DXGI_FORMAT_R32_UINT,
                        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: rsz.0 * rsz.1, ..Default::default() },
                        },
                    };
                    device.CreateUnorderedAccessView(&new.keys, None::<&ID3D12Resource>, Some(&keys), at(table + 4));
                    for (level, of) in new.levels.iter().enumerate() {
                        uav_tex(table + 5 + level, of, motion_format);
                    }
                    uav_tex(table + 12, &t.made[now * MAX_MADE as usize + k], t.format);
                }
            }
            Ok(new)
        }
    }

    /// The table for the made picture `k` before slot `now`'s real one.
    fn table(&self, now: usize, k: usize) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        // SAFETY: a heap of ours.
        let first = unsafe { self.views.GetGPUDescriptorHandleForHeapStart() }.ptr;
        let n = (now * MAX_MADE as usize + k.min(MAX_MADE as usize - 1)) * MVFG_TABLE;
        D3D12_GPU_DESCRIPTOR_HANDLE { ptr: first + (n * self.view_step) as u64 }
    }
}

/// A default-heap buffer shaders write through unordered access.
fn uav_buffer(device: &ID3D12Device, bytes: u64) -> Result<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut made = None;
    // SAFETY: a plain buffer.
    unsafe {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, None, &mut made)?;
    }
    made.context("no buffer")
}

/// A queue of the card, one list at a time.
struct Runner {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    fenced: u64,
    event: HANDLE,
}

impl Drop for Runner {
    fn drop(&mut self) {
        let _ = self.wait();
        // SAFETY: nothing runs any more, nobody waits on it.
        let _ = unsafe { CloseHandle(self.event) };
    }
}

impl Runner {
    /// `ahead`: before other work of the card.
    fn new(device: &ID3D12Device, ahead: bool) -> Result<Self> {
        let priority = if ahead { D3D12_COMMAND_QUEUE_PRIORITY_HIGH } else { D3D12_COMMAND_QUEUE_PRIORITY_NORMAL };
        // SAFETY: plain objects of the device.
        unsafe {
            let queue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Priority: priority.0, ..Default::default() })?;
            let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)?;
            list.Close()?;
            Ok(Self {
                fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                event: CreateEventW(None, false, false, None)?,
                device: device.clone(),
                queue,
                alloc,
                list,
                fenced: 0,
            })
        }
    }

    /// Hands commands to the card; those of the last time have to be done.
    fn submit(&mut self, record: impl FnOnce(&ID3D12GraphicsCommandList)) -> Result<()> {
        // SAFETY: the list is ours alone and what it did last has ended.
        unsafe {
            self.alloc.Reset()?;
            self.list.Reset(&self.alloc, None)?;
            record(&self.list);
            self.list.Close()?;
            self.queue.ExecuteCommandLists(&[Some(self.list.cast()?)]);
            self.fenced += 1;
            Ok(self.queue.Signal(&self.fence, self.fenced)?)
        }
    }

    fn wait(&mut self) -> Result<()> {
        // SAFETY: our own fence and event.
        unsafe {
            if self.fence.GetCompletedValue() < self.fenced {
                self.fence.SetEventOnCompletion(self.fenced, self.event)?;
                WaitForSingleObject(self.event, INFINITE);
            }
            Ok(self.device.GetDeviceRemovedReason()?)
        }
    }

    fn run(&mut self, record: impl FnOnce(&ID3D12GraphicsCommandList)) -> Result<()> {
        self.submit(record)?;
        self.wait()
    }
}

/// What the making of a picture consists of: the copy by the processor, then on
/// the card the pyramid (with its own copy), the motion, the choice between
/// motions and the picture.
const PARTS: usize = 5;

/// Times of the card: before and after the pyramid, after the motion; before
/// and after the choice, after the picture.
struct Clock {
    heap: ID3D12QueryHeap,
    times: (ID3D12Resource, *mut u8),
    a_ms: f32,
}

impl Clock {
    const TIMES: u32 = 6;

    fn new(runner: &Runner) -> Result<Self> {
        let desc = D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: Self::TIMES, NodeMask: 0 };
        let mut heap = None;
        // SAFETY: a plain heap and our own queue.
        let a_second = unsafe {
            runner.device.CreateQueryHeap(&desc, &mut heap)?;
            runner.queue.GetTimestampFrequency()?
        };
        Ok(Self {
            heap: heap.context("no times")?,
            times: host_buffer(&runner.device, u64::from(Self::TIMES) * 8, false)?,
            a_ms: a_second as f32 / 1e3,
        })
    }

    /// # Safety
    /// `list` is open.
    unsafe fn note(&self, list: &ID3D12GraphicsCommandList, n: u32) {
        // SAFETY: the caller's promise.
        unsafe { list.EndQuery(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, n) };
    }

    /// Of three times from `n` on. # Safety: as [`Self::note`].
    unsafe fn give(&self, list: &ID3D12GraphicsCommandList, n: u32) {
        // SAFETY: the caller's promise.
        unsafe { list.ResolveQueryData(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, n, 3, &self.times.0, u64::from(n) * 8) };
    }

    /// Between time `n` and the one after it.
    fn ms(&self, n: usize) -> f32 {
        // SAFETY: a mapped buffer of that many; the caller waited for the card.
        let [from, to] = unsafe { self.times.1.cast::<[u64; 2]>().byte_add(n * 8).read_unaligned() };
        to.saturating_sub(from) as f32 / self.a_ms
    }
}

/// What the maker works with, apart from its queue.
struct Bench {
    pipes: Pipes,
    textures: Textures,
    clock: Clock,
    /// The slot of the newest picture.
    now: usize,
}

/// Takes real pictures and draws made ones.
struct Maker {
    // (Goes first: it waits for the card.)
    runner: Runner,
    bench: Bench,
    /// How far half of the picture moved between the last two, in pixels.
    moved_px: f32,
    ms: [f32; PARTS],
    /// The slot MVFG's prep already ran for (its motion is per pair).
    mvfg_prepared: Option<usize>,
    /// What the last made picture was drawn with; logged when it changes.
    mvfg_active: Option<bool>,
    /// MVFG was asked for but is unavailable; said once.
    mvfg_warned: bool,
    /// Building MVFG (pipelines and resources) was tried; once is enough,
    /// a failure falls back to FSR for the rest of the run.
    mvfg_tried: bool,
}

impl Maker {
    fn new(device: &ID3D12Device, ahead: bool, pipes: Pipes, size: (u32, u32), format: DXGI_FORMAT) -> Result<Self> {
        let runner = Runner::new(device, ahead)?;
        let bench = Bench { pipes, textures: Textures::new(device, size, format)?, clock: Clock::new(&runner)?, now: 0 };
        Ok(Self {
            runner,
            bench,
            moved_px: 0.0,
            ms: [0.0; PARTS],
            mvfg_prepared: None,
            mvfg_active: None,
            mvfg_warned: false,
            mvfg_tried: false,
        })
    }

    /// For pictures of another size; nobody uses the old ones any more.
    fn fit(&mut self, size: (u32, u32), format: DXGI_FORMAT) -> Result<()> {
        self.bench.textures = Textures::new(&self.runner.device, size, format)?;
        self.mvfg_prepared = None;
        // The new size needs its own MVFG resources, made on next asking.
        if self.bench.pipes.mvfg.is_some() {
            self.mvfg_tried = false;
        }
        Ok(())
    }

    /// Where the next picture goes.
    fn next_slot(&self) -> usize {
        (self.bench.now + 1) % SLOTS
    }

    /// Takes the next real picture; `moves`: and how it moved since the last.
    ///
    /// # Safety
    /// `rows` are the picture's, [`pitch`] apart.
    unsafe fn take(&mut self, rows_at: *const u8, moves: bool) -> Result<()> {
        self.bench.now = self.next_slot();
        self.moved_px = 0.0;
        self.mvfg_prepared = None;
        let bench = &self.bench;
        let size = bench.textures.size;
        let began = Instant::now();
        // SAFETY: the caller's promise, and an upload buffer of that size that
        // the card does not read now.
        unsafe { std::ptr::copy_nonoverlapping(rows_at, bench.textures.upload.1, pitch(size.0) as usize * size.1 as usize) };
        self.ms[0] = began.elapsed().as_secs_f32() * 1e3;
        // SAFETY: an open list.
        self.runner.run(|list| unsafe { bench.record_motion(list, moves) })?;
        self.ms[1] = bench.clock.ms(0);
        if moves {
            self.ms[2] = bench.clock.ms(1);
            self.moved_px = bench.read_moved();
        }
        Ok(())
    }

    /// Draws the picture at `t` between the last two, with MVFG when
    /// `want_mvfg` (`FRAME_GENERATOR=1`) and it is available, else the FSR
    /// warp. Asking for MVFG without it falls back and says so once.
    fn make(&mut self, t: f32, hud: [f32; 4], k: usize, want_mvfg: bool) -> Result<()> {
        if want_mvfg && !self.mvfg_tried {
            self.mvfg_tried = true;
            let device = self.runner.device.clone();
            if self.bench.pipes.mvfg.is_none() {
                match MvfgPipes::new(&device) {
                    Ok(pipes) => self.bench.pipes.mvfg = Some(pipes),
                    Err(error) => println!("oldwolf frame gen | mvfg unavailable ({error:#}); falling back to fsr"),
                }
            }
            if self.bench.pipes.mvfg.is_some() && self.bench.textures.mvfg.is_none() {
                match MvfgTextures::new(&device, &self.bench.textures) {
                    Ok(mvfg) => self.bench.textures.mvfg = Some(mvfg),
                    Err(error) => {
                        println!("oldwolf frame gen | mvfg resources unavailable ({error:#}); falling back to fsr")
                    }
                }
            }
        }
        let bench = &self.bench;
        let mvfg = use_mvfg(want_mvfg, bench.pipes.mvfg.is_some(), bench.textures.mvfg.is_some());
        if want_mvfg && !mvfg && !self.mvfg_warned {
            println!("oldwolf frame gen | FRAME_GENERATOR=1 (mvfg) unavailable; falling back to fsr");
            self.mvfg_warned = true;
        }
        if self.mvfg_active != Some(mvfg) {
            println!("oldwolf frame gen | generator={}", if mvfg { "mvfg" } else { "fsr" });
            self.mvfg_active = Some(mvfg);
        }
        let prep = mvfg && self.mvfg_prepared != Some(bench.now);
        // SAFETY: an open list.
        self.runner.run(|list| unsafe {
            if mvfg {
                bench.record_picture_mvfg(list, t, hud, k, prep);
            } else {
                bench.record_picture(list, t, hud, k);
            }
        })?;
        if mvfg {
            self.mvfg_prepared = Some(self.bench.now);
        }
        (self.ms[3], self.ms[4]) = (bench.clock.ms(3), bench.clock.ms(4));
        Ok(())
    }
}

impl Bench {
    /// # Safety
    /// `list` is open.
    unsafe fn begin(&self, list: &ID3D12GraphicsCommandList) {
        // SAFETY: the caller's promise.
        unsafe {
            list.SetDescriptorHeaps(&[Some(self.textures.views.clone())]);
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        }
    }

    /// # Safety
    /// `list` is open.
    unsafe fn record_motion(&self, list: &ID3D12GraphicsCommandList, moves: bool) {
        let (t, now) = (&self.textures, self.now);
        let picture = &t.pictures[now];
        let one = |(w, h): (u32, u32)| [1.0 / w as f32, 1.0 / h as f32];
        // SAFETY: the caller's promise.
        unsafe {
            self.begin(list);
            self.clock.note(list, 0);
            list.ResourceBarrier(&[transition(picture, READ, D3D12_RESOURCE_STATE_COPY_DEST)]);
            list.CopyTextureRegion(&whole(picture), 0, 0, 0, &rows(&t.upload.0, t.format, t.size), None);
            list.ResourceBarrier(&[transition(picture, D3D12_RESOURCE_STATE_COPY_DEST, READ)]);

            // The pyramid, also of a first picture: the next one needs it.
            list.SetGraphicsRootSignature(&self.pipes.down_root);
            for n in 0..LEVELS {
                let [w, h] = one(if n == 0 { t.size } else { t.levels[n - 1] });
                let pipe = if n == 0 { &self.pipes.down_picture } else { &self.pipes.down_level };
                let into = (T_PYRAMIDS + now * LEVELS + n, &t.pyramids[now][n..n + 1]);
                t.draw(list, into, t.levels[n], pipe, &[w, h, 0.0, 0.0], V_DOWN + now * LEVELS + n);
            }
            self.clock.note(list, 1);
            if moves {
                // The motion from 1/64 to 1/4 of the picture, each from the one before.
                list.SetGraphicsRootSignature(&self.pipes.flow_root);
                for stage in 0..STAGES {
                    let level = LEVELS - 1 - stage;
                    let ([w, h], [cw, ch], [fw, fh]) =
                        (one(t.levels[level]), one(t.levels[if stage == 0 { level } else { level + 1 }]), one(t.levels[0]));
                    // 1/32 also looks around the spot itself, 1/16 a little wider than 1/8.
                    let (pipe, mode) = match stage {
                        0 => (&self.pipes.coarse, 0.0),
                        1 => (&self.pipes.middle, 2.0),
                        2 => (&self.pipes.middle, 1.0),
                        3 => (&self.pipes.middle, 0.0),
                        _ => (&self.pipes.fine, 0.0),
                    };
                    let into = (T_STAGES + stage, &t.stages[stage..stage + 1]);
                    let views = V_STAGES + (now * STAGES + stage) * 5;
                    t.draw(list, into, t.levels[level], pipe, &[w, h, cw, ch, fw, fh, mode, 0.0], views);
                }
                let [w, h] = one(t.levels[1]);
                let into = (T_MOTION, std::slice::from_ref(&t.motion));
                t.draw(list, into, t.levels[1], &self.pipes.smooth, &[w, h, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], V_SMOOTH);
                let to = rows(&t.read.0, MOTION, t.levels[LEVELS - 1 - READ_STAGE]);
                list.CopyTextureRegion(&to, 0, 0, 0, &whole(&t.stages[READ_STAGE]), None);
            }
            self.clock.note(list, 2);
            self.clock.give(list, 0);
        }
    }

    /// # Safety
    /// `list` is open.
    unsafe fn record_picture(&self, list: &ID3D12GraphicsCommandList, t: f32, hud: [f32; 4], k: usize) {
        let x = &self.textures;
        let (w, h) = (x.size.0 as f32, x.size.1 as f32);
        let (mw, mh) = x.levels[1];
        let constants = [t, hud[2] / w, hud[3] / h, 1.0 / mw as f32, 1.0 / mh as f32, FURTHEST, FURTHEST, hud[0] / w, hud[1] / h];
        let views = V_PAIR + self.now * 5;
        // SAFETY: the caller's promise.
        unsafe {
            self.begin(list);
            self.clock.note(list, 3);
            list.SetGraphicsRootSignature(&self.pipes.warp_root);
            x.draw(list, (T_CHOICE, &x.choice), x.levels[1], &self.pipes.choose, &constants, views);
            self.clock.note(list, 4);
            let pipe = &self.pipes.warp[usize::from(x.format == DXGI_FORMAT_B8G8R8A8_UNORM)];
            let at = self.now * MAX_MADE as usize + k.min(MAX_MADE as usize - 1);
            x.draw(list, (T_MADE + at, &x.made[at..at + 1]), x.size, pipe, &constants, views);
            self.clock.note(list, 5);
            self.clock.give(list, 3);
        }
    }

    /// Draws the picture at `t` between the last two with MVFG: prep (once a
    /// pair of real pictures), then per made picture clear, scatter keys,
    /// scatter motion, the pyramid down and up, and resolve. The clock's
    /// fourth time is before resolve, as the FSR path's is before the warp.
    ///
    /// # Safety
    /// `list` is open, and MVFG's pipelines and resources are there.
    unsafe fn record_picture_mvfg(&self, list: &ID3D12GraphicsCommandList, t: f32, hud: [f32; 4], k: usize, prep: bool) {
        let x = &self.textures;
        let (Some(pipes), Some(mvfg)) = (&self.pipes.mvfg, &x.mvfg) else { return };
        let rsz = x.levels[1];
        let at = self.now * MAX_MADE as usize + k.min(MAX_MADE as usize - 1);
        let (a, b, made) = (&x.pictures[before(self.now)], &x.pictures[self.now], &x.made[at]);
        let base = MvfgConstants { rsz: [rsz.0, rsz.1], osz: [x.size.0, x.size.1], t, hud, ..Default::default() };
        let all_uav = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: ManuallyDrop::new(None) }),
            },
        };
        // SAFETY: the caller's promise; the pair and the flow rest in READ
        // (pixel-shader read), so they are turned to the compute read state
        // and back; the made picture rests in READ and is written as UAV.
        unsafe {
            self.clock.note(list, 3);
            list.ResourceBarrier(&[
                transition(a, READ, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                transition(b, READ, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                transition(&x.motion, READ, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                transition(made, READ, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            ]);
            list.SetDescriptorHeaps(&[Some(mvfg.views.clone())]);
            list.SetComputeRootSignature(&pipes.root);
            list.SetComputeRootDescriptorTable(1, mvfg.table(self.now, k));
            let dispatch = |pass: usize, constants: &MvfgConstants, (w, h): (u32, u32)| {
                list.SetPipelineState(&pipes.passes[pass]);
                list.SetComputeRoot32BitConstants(0, MVFG_CONSTANTS, (constants as *const MvfgConstants).cast(), 0);
                list.Dispatch(w.div_ceil(8), h.div_ceil(8), 1);
                list.ResourceBarrier(std::slice::from_ref(&all_uav));
            };
            if prep {
                dispatch(MVFG_PREP, &base, rsz);
            }
            dispatch(MVFG_CLEAR, &base, rsz);
            dispatch(MVFG_KEYS, &base, rsz);
            dispatch(MVFG_SCATTER, &base, rsz);
            for level in 0..MVFG_LEVELS {
                dispatch(MVFG_DOWN, &MvfgConstants { level: level as u32, ..base }, mvfg.level_sizes[level + 1]);
            }
            for level in (0..MVFG_LEVELS).rev() {
                dispatch(MVFG_UP, &MvfgConstants { level: level as u32, ..base }, mvfg.level_sizes[level]);
            }
            self.clock.note(list, 4);
            dispatch(MVFG_RESOLVE, &base, x.size);
            list.ResourceBarrier(&[
                transition(a, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, READ),
                transition(b, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, READ),
                transition(&x.motion, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, READ),
                transition(made, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, READ),
            ]);
            self.clock.note(list, 5);
            self.clock.give(list, 3);
        }
    }

    /// The middle one of the lengths of the read stage.
    fn read_moved(&self) -> f32 {
        let t = &self.textures;
        let (w, h) = t.levels[LEVELS - 1 - READ_STAGE];
        let mut lengths = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            // SAFETY: a row of the mapped buffer, written by the copy that was waited for.
            let row = unsafe { std::slice::from_raw_parts(t.read.1.add((y * pitch(w)) as usize).cast::<[u16; 2]>(), w as usize) };
            lengths.extend(row.iter().map(|&[x, y]| (half(x) * t.size.0 as f32).hypot(half(y) * t.size.1 as f32)).filter(|l| l.is_finite()));
        }
        if lengths.is_empty() {
            return 0.0;
        }
        let middle = lengths.len() / 2;
        *lengths.select_nth_unstable_by(middle, f32::total_cmp).1
    }
}

/// A half-precision number.
fn half(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let part = f32::from(h & 0x3FF);
    match i32::from(h >> 10 & 0x1F) {
        0 => sign * part / 16_777_216.0,
        31 => sign * f32::INFINITY,
        e => sign * (1.0 + part / 1024.0) * 2f32.powi(e - 15),
    }
}

/// The window's buffers and the queue that fills them.
struct Screen {
    // (Goes first: it waits for the card.)
    runner: Runner,
    chain: IDXGISwapChain3,
    backs: Vec<ID3D12Resource>,
    size: (u32, u32),
    format: DXGI_FORMAT,
}

impl Screen {
    fn new(device: &ID3D12Device, hwnd: HWND, size: (u32, u32), format: DXGI_FORMAT) -> Result<Self> {
        let runner = Runner::new(device, true)?;
        // SAFETY: our own window and queue.
        let chain = unsafe {
            let factory: IDXGIFactory2 = CreateDXGIFactory1()?;
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: size.0,
                Height: size.1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: BACKS,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                ..Default::default()
            };
            factory.CreateSwapChainForHwnd(&runner.queue, hwnd, &desc, None, None).context("window buffers")?.cast::<IDXGISwapChain3>()?
        };
        Ok(Self { runner, backs: backs(&chain)?, chain, size, format })
    }

    /// Shows a picture; the card is done with it afterwards.
    fn show(&mut self, due: &Due<ID3D12Resource>) -> Result<()> {
        if (self.size, self.format) != (due.size, due.format) {
            self.backs.clear();
            // SAFETY: the card is done with the buffers and nobody holds them.
            unsafe { self.chain.ResizeBuffers(BACKS, due.size.0, due.size.1, due.format, DXGI_SWAP_CHAIN_FLAG(0)) }?;
            (self.backs, self.size, self.format) = (backs(&self.chain)?, due.size, due.format);
        }
        // SAFETY: our own window's buffers; the picture is only read, by the maker too.
        unsafe {
            let back = &self.backs[self.chain.GetCurrentBackBufferIndex() as usize];
            self.runner.submit(|list| {
                list.ResourceBarrier(&[transition(back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST)]);
                list.CopyResource(back, &due.picture);
                list.ResourceBarrier(&[transition(back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT)]);
            })?;
            // At least one refresh for each: with 0 a picture that comes before
            // the screen took the last one replaces it.
            self.chain.Present(1, DXGI_PRESENT(0)).ok()?;
        }
        self.runner.wait()
    }
}

impl Drop for Screen {
    fn drop(&mut self) {
        // The last present too has to be over before the buffers go.
        let _ = self.runner.run(|_| ());
    }
}

fn backs(chain: &IDXGISwapChain3) -> Result<Vec<ID3D12Resource>> {
    // SAFETY: buffers the chain has.
    Ok((0..BACKS).map(|n| unsafe { chain.GetBuffer(n) }).collect::<windows::core::Result<_>>()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Windows' own card, on the processor: no graphics card is touched.
    pub(super) fn no_card() -> ID3D12Device {
        // SAFETY: plain objects.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory1().unwrap();
            let adapter: IDXGIAdapter1 = factory.EnumWarpAdapter().unwrap();
            let mut device = None::<ID3D12Device>;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).unwrap();
            device.unwrap()
        }
    }

    /// The rows of one of the maker's pictures.
    pub(super) fn rows_of(maker: &mut Maker, of: &ID3D12Resource) -> Vec<u8> {
        let (size, format) = (maker.bench.textures.size, maker.bench.textures.format);
        let bytes = pitch(size.0) as usize * size.1 as usize;
        let (read, at) = host_buffer(&maker.runner.device, bytes as u64, false).unwrap();
        // SAFETY: a resting picture; the mapped buffer, written by the copy just waited for.
        unsafe {
            maker.runner.run(|list| list.CopyTextureRegion(&rows(&read, format, size), 0, 0, 0, &whole(of), None)).unwrap();
            std::slice::from_raw_parts(at, bytes).to_vec()
        }
    }

    fn due(turn: u64, made: bool, slot: usize, at: Instant) -> Due<()> {
        Due { at, came: at, turn, made, slot, size: (1, 1), format: DXGI_FORMAT_R8G8B8A8_UNORM, picture: () }
    }

    /// Made ones go before their real one or not at all, real ones always.
    #[test]
    fn frame_gen_leaves_no_real_picture_out() {
        let (mut line, t) = (Line::default(), Instant::now());
        let ms = |n| t + Duration::from_millis(n);
        line.add(due(1, false, 1, ms(20)));
        line.add(due(1, true, 1, ms(5)));
        line.add(due(2, false, 2, ms(50)));
        assert_eq!(line.uses, [0, 2, 1, 0]);
        assert_eq!(line.next(t), Some(ms(5)));
        // Too near to its real one: only that is shown.
        assert_eq!(line.next(ms(17)), Some(ms(20)));
        assert_eq!((line.seen.late, line.uses), (1, [0, 1, 1, 0]));
        assert!(line.dues.pop_front().is_some_and(|d| d.turn == 1 && !d.made));
        // Its real one has gone.
        line.add(due(1, true, 1, ms(5)));
        assert_eq!((line.seen.late, line.dues.len()), (2, 1));
        // Real ones that are all overdue still go one after the other.
        line.add(due(3, false, 3, ms(80)));
        for turn in 2..4 {
            assert!(line.next(ms(500)).is_some());
            assert!(line.dues.pop_front().is_some_and(|d| d.turn == turn && !d.made));
        }
        assert_eq!(line.next(ms(500)), None);
    }

    /// The steps from real to made and from made to real become the same.
    #[test]
    fn frame_gen_steps_are_even() {
        let (mut pace, mut at) = (Pace::new(), Instant::now());
        let ms = |d: Duration| d.as_secs_f32() * 1e3;
        assert!(!pace.came(at));
        let mut last = pace.dues(at, 2);
        for n in 0..200 {
            at += Duration::from_millis(34);
            assert!(pace.came(at));
            let dues = pace.dues(at, 2);
            pace.made(Duration::from_millis(20), Duration::from_millis(18));
            if n > 50 {
                assert!((ms(dues[0] - last[1]) - 17.0).abs() < 0.5 && (ms(dues[1] - dues[0]) - 17.0).abs() < 0.5);
            }
            last = dues;
        }
        // Shown no later than the making needs.
        assert!((ms(last[1] - at) - 22.0 - 17.0).abs() < 1.0);
        // One slow one moves the next by little.
        pace.made(Duration::from_millis(90), Duration::from_millis(90));
        assert!(ms(pace.dues(at, 2)[0] - last[0]) <= 2.1);
    }

    /// Soft spots of many sizes, `shift` pixels to the left of where they were.
    fn pattern((w, h): (u32, u32), shift: f32) -> Vec<u8> {
        let spot = |x: i32, y: i32, c: i32| {
            let n = (x.wrapping_mul(374_761_393) ^ y.wrapping_mul(668_265_263) ^ c.wrapping_mul(974_634_777)) as u32;
            ((n ^ n >> 13).wrapping_mul(1_274_126_177) >> 16 & 0xFF) as f32
        };
        let spots = |x: f32, y: f32, c: i32| {
            let (ix, iy, soft) = (x.floor() as i32, y.floor() as i32, |f: f32| f * f * (3.0 - 2.0 * f));
            let (fx, fy) = (soft(x - x.floor()), soft(y - y.floor()));
            let row = |y| spot(ix, y, c) * (1.0 - fx) + spot(ix + 1, y, c) * fx;
            row(iy) * (1.0 - fy) + row(iy + 1) * fy
        };
        let mut rows = vec![255u8; (pitch(w) * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let (fx, fy) = (x as f32 + shift, y as f32);
                for c in 0..3 {
                    let v = [(170.0, 0.5), (47.0, 0.3), (15.0, 0.2)].iter().map(|(size, part)| spots(fx / size, fy / size, c) * part).sum::<f32>();
                    rows[(y * pitch(w) + x * 4) as usize + c as usize] = v as u8;
                }
            }
        }
        rows
    }

    fn apart(a: &[u8], b: &[u8]) -> f32 {
        a.iter().zip(b).map(|(a, b)| f32::from(a.abs_diff(*b))).sum::<f32>() / a.len() as f32
    }

    #[test]
    fn frame_gen_half_numbers() {
        assert_eq!([0x0000, 0x3C00, 0xC000, 0x3555].map(half), [0.0, 1.0, -2.0, 0.333_251_95]);
        assert!(half(0x7C00).is_infinite());
        assert!((half(0x0001) - 5.960_464_5e-8).abs() < 1e-12);
    }

    /// The made picture of a moving pattern is where the pattern was half way.
    #[test]
    fn frame_gen_makes_the_picture_half_way() {
        let (size, format) = ((1280, 720), DXGI_FORMAT_R8G8B8A8_UNORM);
        let device = no_card();
        let mut maker = Maker::new(&device, false, Pipes::new(&device).unwrap(), size, format).unwrap();
        let picture = |maker: &mut Maker, hud: [f32; 4]| {
            maker.make(0.5, hud, 0, false).unwrap();
            let made = maker.bench.textures.made[maker.bench.now * MAX_MADE as usize].clone();
            rows_of(maker, &made)
        };
        let (old, new, between) = (pattern(size, 0.0), pattern(size, 20.0), pattern(size, 10.0));
        // SAFETY: rows of that size.
        unsafe {
            maker.take(old.as_ptr(), false).unwrap();
            assert_eq!(maker.moved_px, 0.0);
            maker.take(new.as_ptr(), true).unwrap();
        }
        assert!((maker.moved_px - 20.0).abs() < 8.0, "moved {}", maker.moved_px);
        let real = maker.bench.textures.pictures[maker.bench.now].clone();
        assert!(apart(&rows_of(&mut maker, &real), &new) == 0.0, "the real one is shown as it is");
        let made = picture(&mut maker, [0.0; 4]);
        let (off, blend) = (apart(&made, &between), apart(&old, &between).min(apart(&new, &between)));
        println!("made picture off by {off:.2}, the real ones by {blend:.2}");
        assert!(off * 4.0 < blend, "{off} against {blend}");
        // The HUD stays where it is.
        let kept = picture(&mut maker, [100.0, 50.0, 300.0, 150.0]);
        let row = |p: &[u8]| p[(100 * pitch(size.0) + 150 * 4) as usize..][..400].to_vec();
        assert!(apart(&row(&kept), &row(&new)) < 0.6);
        assert!(apart(&row(&made), &row(&new)) > 2.0);
    }

    /// MVFG is used only when asked for and built; otherwise FSR (fallback).
    #[test]
    fn frame_gen_generator_selection_falls_back_to_fsr() {
        assert!(use_mvfg(true, true, true));
        assert!(!use_mvfg(false, true, true), "FRAME_GENERATOR=0 is FSR");
        assert!(!use_mvfg(true, false, true), "no pipelines: FSR");
        assert!(!use_mvfg(true, true, false), "no resources: FSR");
        assert_eq!(size_of::<MvfgConstants>(), MVFG_CONSTANTS as usize * 4);
    }

    /// The MVFG made picture of a moving pattern is where it was half way,
    /// and the HUD rectangle comes from the real frame. (Estimated flow and
    /// flat depth: looser than the FSR warp's bound, still far from a blend.)
    #[test]
    fn frame_gen_mvfg_makes_the_picture_half_way() {
        let (size, format) = ((1280, 720), DXGI_FORMAT_R8G8B8A8_UNORM);
        let device = no_card();
        let mut maker = Maker::new(&device, false, Pipes::new(&device).unwrap(), size, format).unwrap();
        let picture = |maker: &mut Maker, hud: [f32; 4]| {
            maker.make(0.5, hud, 0, true).unwrap();
            let made = maker.bench.textures.made[maker.bench.now * MAX_MADE as usize].clone();
            rows_of(maker, &made)
        };
        let (old, new, between) = (pattern(size, 0.0), pattern(size, 20.0), pattern(size, 10.0));
        // SAFETY: rows of that size.
        unsafe {
            maker.take(old.as_ptr(), false).unwrap();
            maker.take(new.as_ptr(), true).unwrap();
        }
        let made = picture(&mut maker, [0.0; 4]);
        assert_eq!(maker.mvfg_active, Some(true), "mvfg shaders compile and its resources are made");
        let (off, blend) = (apart(&made, &between), apart(&old, &between).min(apart(&new, &between)));
        println!("mvfg made picture off by {off:.2}, the real ones by {blend:.2}");
        assert!(off * 2.0 < blend, "{off} against {blend}");
        // The HUD stays where it is.
        let kept = picture(&mut maker, [100.0, 50.0, 300.0, 150.0]);
        let row = |p: &[u8]| p[(100 * pitch(size.0) + 150 * 4) as usize..][..400].to_vec();
        assert!(apart(&row(&kept), &row(&new)) < 0.6);
        assert!(apart(&row(&made), &row(&new)) > 2.0);
    }
}
