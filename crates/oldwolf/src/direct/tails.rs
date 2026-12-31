//! A small picture for every texture whose image is not there
//! (`TEXTURE_TAILS`).
//!
//! A shader that finds a texture by an index of its own reads a black
//! placeholder until the card has said so, two or three frames later, and the
//! image is made and filled. The console shows the small mips meanwhile. So
//! the first levels of a texture that are at most [`EDGE`] wide and high, its
//! tail, get a place of their own when the title writes the descriptor, and a
//! view shows them in place of the placeholder. The view is not resident for
//! all that: use bits ask for the whole texture as before, and when its image
//! is thrown out the tail is there again.
//!
//! It is the texture's own picture, blurred. A shader that asks for a level by
//! number gets the one with that number in the tail, a smaller one than it
//! meant, and one that reads texels by number gets zeros outside of it: the
//! same as with the placeholder, which has one texel and one level.
//!
//! Tails of one shape lie next to each other, as layers of one image: an image
//! of its own costs pages and time. The recorder that brings a new descriptor
//! into the tables makes the tail before that, so a slot names it from the
//! start, and the submit thread fills all that wait in front of the next
//! submission, from the title's memory in place, with two barriers for all of
//! them. So it is there for the first work that can use the descriptor.

use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Instant,
};

use anyhow::{Result, ensure};
use ash::vk;

use crate::{
    gpu::Gpu,
    guest::{core_memory::readers::{InUse, for_a_copy}, core_textures::Count},
    image::Image,
    memory::Buffer,
    record::Recording,
};

use super::{
    Device, ResourceDesc,
    descriptors::View,
    placed::{self, Mip, Texture},
};

pub(super) fn on() -> bool {
    crate::live::on(crate::live::Id::TextureTails)
}

/// The longer edge of the largest level in a tail.
const EDGE: u64 = 64;
/// Levels in a tail. The ones below matter little for two or three frames, and
/// on this card each costs a tile of 8 x 8 blocks.
const LEVELS: u32 = 3;
/// Layers of one image: as many as there are already, within these.
const LAYERS: (usize, usize) = (16, 256);

/// Since the start: views given a tail and the nanoseconds that took on its
/// thread, tails filled, those among them filled again because the title wrote
/// their bytes, tails that failed, and textures sampled without their image
/// that had a tail to show, and that had none. Then tails filled with zeros,
/// tails the title wrote over with the same bytes, and views put back to their
/// tail because the image has the picture of before. Then nanoseconds of looking
/// for bytes the title wrote, and what was left to the tail (`TAILS_FIRST`):
/// images not made ahead, and not filled again before a shader samples them.
/// Then tails whose memory the title took away, and of the textures sampled
/// with neither an image nor a tail those that cannot have one and those whose
/// tail was not through yet; the others nobody had asked for. Then views that
/// were in the tables before they had their tail. Of those asked for in vain:
/// no memory was there, its pages were read-only for the watch of another
/// texture, it had another protection, or there were only zeros so far. Then
/// tails made because the memory or the bytes came (`TEXTURE_HEAL`), and textures
/// sampled with neither whose tail had been asked for in vain. Last, of the
/// textures sampled without their image those that were once asked for in vain:
/// with a tail by then, and without.
pub(super) static WORK: [AtomicU64; 25] = [const { AtomicU64::new(0) }; 25];
/// Since the start, of the textures of one row (`Texture::is_ramp`): those that got
/// into the line of their own (`RAMPS_FIRST`), those made from it, and those sampled
/// without their image, by the reason: nobody had met them, they were not made in
/// time, and they had been thrown out.
pub(super) static RAMPS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// The same for those with too large a smallest level (`Texture::is_bare`,
/// `BARE_FIRST`). Last, textures without an image that were in a slot when the card
/// was heard of, but not when a shader sampled it: the title had written another
/// one there meanwhile. They are not black, and count nowhere else.
pub(super) static BARE: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// Tails a recorder makes in one go before it records.
pub(super) const AT_ONCE: usize = 512;
/// Now: tails, layers there are, bytes of their images, shapes.
pub(super) static NOW: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn count(what: usize, n: u64) {
    WORK[what].fetch_add(n, Ordering::Relaxed);
}

/// A texture whose memory got another picture shows its new tail and not its
/// old image (`TEXTURE_TAILS_OLD`).
pub(super) fn for_old() -> bool {
    crate::live::on(crate::live::Id::TextureTailsOld)
}

/// While the card is full, what has a tail gets its image when a shader samples
/// it, and not before (`TAILS_FIRST`).
pub(super) fn first(frame: u64) -> bool {
    on() && crate::live::on(crate::live::Id::TailsFirst) && super::bindless::short_of_room(frame)
}

pub(super) fn count_left(what: usize) {
    count(11 + what, 1);
}

/// Frames without use after which a texture is taken for another one when its
/// bytes change. One in use that changes all the time stays sharp.
const OTHER: u64 = 8;

/// What the bytes of a tail come to, and whether they are all zero: nobody has
/// put a picture there yet. Zero when they cannot be read.
pub(super) fn look_at(address: u64, bytes: u64) -> (u64, bool) {
    let mut words = vec![0u64; (bytes as usize).div_ceil(8)];
    // SAFETY: plain bytes of that many words.
    let raw = unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), bytes as usize) };
    if crate::copy_backing::read(address, raw).is_err() {
        return (0, false);
    }
    const K: u64 = 0x9e37_79b9_7f4a_7c15;
    let sum = words.iter().fold(K, |sum, &word| (sum ^ word).wrapping_mul(K).rotate_left(31));
    (sum | 1, words.iter().all(|&word| word == 0))
}

/// Since the start: tails whose bytes were looked at, those bytes, and the
/// nanoseconds. Then what the tails a view was given took besides: finding the
/// memory and who counts the writes to it, and the view.
pub(super) static LOOKS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

fn add(what: usize, n: u64) {
    LOOKS[what].fetch_add(n, Ordering::Relaxed);
}

const LOOK: u64 = 0x9e37_79b9_7f4a_7c15;

/// Takes `words` into `lanes`: four sums side by side, as each step of one waits
/// for the step before. What is over the last four goes into the first ones.
fn take_in(lanes: &mut [u64; 4], words: &[u64]) -> bool {
    let mut any = 0;
    for four in words.chunks(4) {
        for (lane, &word) in lanes.iter_mut().zip(four) {
            *lane = (*lane ^ word).wrapping_mul(LOOK).rotate_left(31);
            any |= word;
        }
    }
    any != 0
}

/// As [`look_at`], for the tail of a texture at `address`. With
/// `TAILS_LOOK_SHORT` only its own levels are read: what lies between them and in
/// front of them is of other levels, which can change without it.
fn look(address: u64, shape: &Shape) -> (u64, bool) {
    let started = Instant::now();
    let short = crate::live::on(crate::live::Id::TailsLookShort);
    let seen = if short { look_short(address, shape) } else { look_at(address, shape.bytes) };
    add(0, 1);
    add(1, if short { shape.parts.iter().map(|part| part.end - part.start).sum() } else { shape.bytes });
    add(2, started.elapsed().as_nanos() as u64);
    seen
}

fn look_short(address: u64, shape: &Shape) -> (u64, bool) {
    thread_local! {
        static WORDS: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let mut lanes = [LOOK, 1, 2, 3];
    let mut any = false;
    let there = WORDS.with_borrow_mut(|words| {
        shape.parts.iter().all(|part| {
            let bytes = (part.end - part.start) as usize;
            let some = bytes.div_ceil(8);
            if words.len() < some {
                words.resize(some, 0);
            }
            // The last one can be read in part.
            words[some - 1] = 0;
            // SAFETY: plain bytes of the first `some` words.
            let raw = unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), bytes) };
            if crate::copy_backing::read(address + part.start, raw).is_err() {
                return false;
            }
            any |= take_in(&mut lanes, &words[..some]);
            true
        })
    });
    if !there {
        return (0, false);
    }
    let sum = lanes.iter().fold(LOOK, |sum, &lane| (sum ^ lane).wrapping_mul(LOOK).rotate_left(31)) | 1;
    if any {
        return (sum, false);
    }
    // No picture is there yet if there is nothing in front of them either.
    let (all, empty) = look_at(address, shape.bytes);
    (if all == 0 { 0 } else { sum }, empty)
}

/// Where the bytes of `mips` lie, together where little is between them.
fn parts_of(mips: &[Mip], bytes: u64) -> Vec<std::ops::Range<u64>> {
    let mut spans: Vec<_> = mips.iter().map(|mip| mip.source.start & !63..mip.source.end.next_multiple_of(4).min(bytes)).collect();
    spans.sort_unstable_by_key(|span| span.start);
    let mut parts: Vec<std::ops::Range<u64>> = Vec::new();
    for span in spans {
        match parts.last_mut() {
            Some(last) if span.start <= last.end + 512 => last.end = last.end.max(span.end),
            _ => parts.push(span),
        }
    }
    parts
}

pub(super) fn count_late(n: usize) {
    count(16, n as u64);
}

pub(super) fn count_back(n: u64) {
    count(9, n);
}

/// A shader sampled a texture without its image.
pub(super) fn sampled(view: &View) {
    if view.tail_was_in_vain() {
        count(if view.has_tail() { 23 } else { 24 }, 1);
    }
    count(if view.has_tail() { 5 } else { 6 }, 1);
    if !view.has_tail() {
        match view.tail_on_its_way() {
            None => {
                if let Some(texture) = &view.placed {
                    let kind = if texture.is_ramp() { Some(&RAMPS[..]) } else { texture.is_bare().then_some(&BARE[..]) };
                    if let Some(kind) = kind {
                        kind[2 + texture.ahead.missed().min(2)].fetch_add(1, Ordering::Relaxed);
                    }
                }
                let n = WORK[14].fetch_add(1, Ordering::Relaxed) + 1;
                if n <= 40 || n.is_power_of_two() {
                    eprintln!("oldwolf texture without a tail | n={n} {}", view.why_no_tail());
                }
            }
            Some(true) => count(15, 1),
            Some(false) => count(22, u64::from(!view.wants_tail())),
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// The levels of a texture that its tail has.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) struct Window {
    pub(super) base: u32,
    pub(super) levels: u32,
}

impl Window {
    /// None when the levels from `first` to before `last` are all large.
    pub(super) fn of(first: u32, last: u32, width: u64, height: u32) -> Option<Self> {
        let edge = width.max(u64::from(height));
        let base = (first..last).find(|&level| edge >> level <= EDGE)?;
        Some(Self { base, levels: (last - base).min(LEVELS) })
    }

    /// What it has of the levels a view shows, `count` from `mip` on: the first
    /// one by its number in the tail, and how many.
    pub(super) fn part(self, mip: u32, count: u32) -> Option<(u32, u32)> {
        let first = mip.max(self.base);
        let end = mip.saturating_add(count).min(self.base + self.levels);
        (first < end).then(|| (first - self.base, end - first))
    }
}

/// Where the levels of a tail lie in title memory, the same for all textures
/// with one description.
pub(super) struct Shape {
    offsets: Buffer,
    mips: Vec<Mip>,
    linear: u64,
    /// Bytes from the texture's start that hold them.
    bytes: u64,
    /// And where in those they lie.
    parts: Vec<std::ops::Range<u64>>,
    element: u32,
}

impl Shape {
    pub(super) fn bytes(&self) -> u64 {
        self.bytes
    }
}

struct Chunk {
    image: Arc<Image>,
    free: Mutex<Vec<u32>>,
}

/// One layer. The next tail in it is written behind all work that read this
/// one, on the same queue.
pub(super) struct Layer {
    chunk: Arc<Chunk>,
    index: u32,
}

impl Drop for Layer {
    fn drop(&mut self) {
        lock(&self.chunk.free).push(self.index);
        NOW[0].fetch_sub(1, Ordering::Relaxed);
    }
}

/// The tail of one texture.
pub(super) struct Tail {
    layer: Layer,
    shape: Arc<Shape>,
    #[cfg(test)]
    pub(super) window: Window,
    /// How often the title had written the texture's bytes when they were read.
    version: AtomicU64,
    /// What they came to then, or 0.
    sum: AtomicU64,
    filled: AtomicBool,
    /// It was filled again after the whole texture was: what the card wrote
    /// into title memory nobody counts, and by then it is there.
    settled: AtomicBool,
    /// It waits to be filled again.
    waiting: AtomicBool,
    /// And to be shown then in place of the image, which is old.
    turning: AtomicBool,
    /// The frame in which its bytes were last looked at because the title had
    /// written there.
    looked: AtomicU64,
}

impl Tail {
    pub(super) fn image(&self) -> &Arc<Image> {
        &self.layer.chunk.image
    }

    pub(super) fn layer(&self) -> u32 {
        self.layer.index
    }

    /// Whether there is something in it.
    pub(super) fn filled(&self) -> bool {
        self.filled.load(Ordering::Acquire)
    }

    /// Whether it has other bytes than the title's memory, which was written
    /// `version` times by now.
    pub(super) fn old(&self, version: u64) -> bool {
        self.filled.load(Ordering::Acquire) && self.version.load(Ordering::Acquire) != version
    }
}

/// A tail to fill, and the view that shows it from then on.
pub(super) struct Ready {
    texture: Arc<Texture>,
    tail: Arc<Tail>,
    view: Option<Arc<View>>,
    /// See [`look_at`], and how often the title had written the bytes before.
    sum: u64,
    seen: u64,
    /// The memory has another picture, and the image the one of before.
    back: bool,
    /// The tables had the view before its tail: they have to be written again.
    late: bool,
}

/// A view that got no tail because there was no memory, or nothing in it.
struct Lost {
    view: Weak<View>,
    published: Arc<AtomicU64>,
    revision: u64,
}

/// So many wait for their memory at most.
const LOST_AT_MOST: usize = 1 << 14;

type Alike = (u32, u32, u32, u32);

#[derive(Default)]
pub(super) struct Tails {
    /// By format, width, height and levels.
    images: Mutex<HashMap<Alike, Vec<Arc<Chunk>>>>,
    shapes: Mutex<HashMap<(ResourceDesc, Window), Arc<Shape>>>,
    ready: Mutex<Vec<Ready>>,
    any: AtomicBool,
    /// Textures that got a tail and are not in [`Tended`] yet.
    new: Mutex<Vec<Weak<Texture>>>,
    /// Views without memory that are not in [`Tended`] yet.
    lost: Mutex<Vec<Weak<View>>>,
}

impl Tails {
    /// Gives `view` a tail, which has nothing in it until [`fill`], and shows
    /// it: whoever writes a descriptor of it from now on names the tail. None
    /// when its bytes are not where the card can read them yet, or are all zero:
    /// the title has not put the picture there (`TEXTURE_HEAL`).
    fn make(&self, view: &Arc<View>) -> Result<Option<Ready>> {
        let started = Instant::now();
        let Some(texture) = view.placed.clone() else { return Ok(None) };
        let new = texture.tail().is_none();
        let Some(tail) = texture.make_tail(self)? else { return Ok(None) };
        if new {
            lock(&self.new).push(Arc::downgrade(&texture));
            texture.listen();
        }
        add(3, started.elapsed().as_nanos() as u64);
        // Counted before they are read: what is written meanwhile shows.
        let seen = texture.tail_version().unwrap_or(0);
        let (sum, empty) = look(texture.address(), &tail.shape);
        if (empty || sum == 0) && placed::heal() {
            return Ok(None);
        }
        let showing = Instant::now();
        if !view.show_tail(&tail)? {
            return Ok(None);
        }
        add(4, showing.elapsed().as_nanos() as u64);
        // After it shows the tail: who writes a slot of it looks at its handle
        // once more when the slot is entered, so one not entered by now is right.
        let late = {
            let tables = texture.resource.device.views.read().unwrap_or_else(|e| e.into_inner());
            tables.bindless.as_ref().is_some_and(|records| records.shows(view))
        };
        count(7, u64::from(empty));
        count(0, 1);
        count(1, started.elapsed().as_nanos() as u64);
        Ok(Some(Ready { texture, tail, view: Some(view.clone()), sum, seen, back: false, late }))
    }

    /// `make` for the thread that does it, with what comes of it: the submit
    /// thread fills it, or a shader has to ask once more. True when it has one.
    pub(super) fn attend(&self, view: &Arc<View>) -> bool {
        match self.make(view) {
            Ok(Some(ready)) => {
                self.push(ready);
                true
            }
            other => {
                if let Err(error) = other {
                    super::bindless::note("texture tail failed", format_args!("{error:#}"));
                }
                count(4, 1);
                view.tail_in_vain();
                self.why_not(view);
                false
            }
        }
    }

    fn why_not(&self, view: &Arc<View>) {
        let Some(why) = view.placed.as_ref().and_then(|texture| texture.no_tail()) else { return };
        count(17 + why as usize, 1);
        // It can stand there from before.
        if matches!(why, placed::NoTail::Memory | placed::NoTail::Zeros) && placed::heal() && !view.tail_lost(true) {
            lock(&self.lost).push(Arc::downgrade(view));
        }
    }

    pub(super) fn tail(&self, gpu: &Arc<Gpu>, desc: ResourceDesc, window: Window, shape: Arc<Shape>) -> Result<Tail> {
        let size = |edge: u64| u32::try_from((edge >> window.base).max(1));
        let (width, height) = (size(desc.width)?, size(u64::from(desc.height))?);
        let layer = self.layer(gpu, ResourceDesc {
            alignment: 0,
            width: u64::from(width),
            height,
            mip_levels: window.levels as u16,
            ..desc
        })?;
        Ok(Tail {
            layer,
            shape,
            #[cfg(test)]
            window,
            version: AtomicU64::new(0),
            sum: AtomicU64::new(0),
            filled: AtomicBool::new(false),
            settled: AtomicBool::new(false),
            waiting: AtomicBool::new(false),
            turning: AtomicBool::new(false),
            looked: AtomicU64::new(0),
        })
    }

    fn layer(&self, gpu: &Arc<Gpu>, desc: ResourceDesc) -> Result<Layer> {
        let mut images = lock(&self.images);
        let alike = images.entry((desc.format, desc.width as u32, desc.height, u32::from(desc.mip_levels))).or_default();
        let layer = |chunk: &Arc<Chunk>| {
            let index = lock(&chunk.free).pop()?;
            NOW[0].fetch_add(1, Ordering::Relaxed);
            Some(Layer { chunk: chunk.clone(), index })
        };
        if let Some(layer) = alike.iter().rev().find_map(layer) {
            return Ok(layer);
        }
        let there: u32 = alike.iter().map(|chunk| chunk.image.layers).sum();
        let layers = (there as usize).clamp(LAYERS.0, LAYERS.1);
        let image = Arc::new(ResourceDesc { depth_or_array_size: layers as u16, ..desc }.native_image(gpu)?);
        NOW[1].fetch_add(layers as u64, Ordering::Relaxed);
        NOW[2].fetch_add(image.memory_bytes(), Ordering::Relaxed);
        let chunk = Arc::new(Chunk { image, free: Mutex::new((0..layers as u32).rev().collect()) });
        alike.push(chunk.clone());
        Ok(layer(&chunk).expect("a new image has free layers"))
    }

    /// The shape for `desc`, worked out by `footprint` the first time: levels,
    /// the table of offsets and the bytes the levels take one after another.
    pub(super) fn shape(
        &self,
        gpu: &Arc<Gpu>,
        desc: ResourceDesc,
        window: Window,
        element: u32,
        footprint: impl FnOnce() -> Result<(Vec<Mip>, Vec<u32>, u64)>,
    ) -> Result<Arc<Shape>> {
        let key = (ResourceDesc { alignment: 0, ..desc }, window);
        if let Some(shape) = lock(&self.shapes).get(&key) {
            return Ok(shape.clone());
        }
        let (mips, offsets, linear) = footprint()?;
        let bytes = mips.iter().map(|mip| mip.source.end).max().unwrap_or(0).next_multiple_of(4);
        ensure!(bytes != 0 && linear != 0, "texture tail without levels");
        let table = placed::offset_table(gpu, &offsets)?;
        let shape = Arc::new(Shape { offsets: table, parts: parts_of(&mips, bytes), mips, linear, bytes, element });
        NOW[3].fetch_add(1, Ordering::Relaxed);
        Ok(lock(&self.shapes).entry(key).or_insert(shape).clone())
    }

    fn push(&self, ready: Ready) {
        lock(&self.ready).push(ready);
        self.any.store(true, Ordering::Release);
    }

    pub(super) fn any(&self) -> bool {
        self.any.load(Ordering::Acquire)
    }

    pub(super) fn take(&self) -> Vec<Ready> {
        if !self.any() {
            return Vec::new();
        }
        let mut ready = lock(&self.ready);
        self.any.store(false, Ordering::Release);
        std::mem::take(&mut *ready)
    }

    /// Its tail is filled in front of the next submission, unless it waits already.
    pub(super) fn again(&self, texture: &Arc<Texture>) {
        self.once_more(texture, (0, 0), false);
    }

    fn once_more(&self, texture: &Arc<Texture>, (sum, seen): (u64, u64), back: bool) {
        if let Some(tail) = texture.tail()
            && !tail.waiting.swap(true, Ordering::AcqRel)
        {
            count(3, 1);
            tail.turning.store(back, Ordering::Release);
            self.push(Ready { texture: texture.clone(), tail: tail.clone(), view: None, sum, seen, back, late: false });
        }
    }

    /// The title has written the memory of this one, or of a page it lies in.
    fn written(&self, texture: &Arc<Texture>, frame: u64) {
        let (Some(tail), Some(version)) = (texture.tail(), texture.tail_version()) else { return };
        tail.looked.store(frame, Ordering::Relaxed);
        let (sum, empty) = look(texture.address(), &tail.shape);
        // The same bytes, or the title took the memory away: until it writes
        // there again there is nothing to do.
        if sum == 0 || sum == tail.sum.load(Ordering::Acquire) {
            count(if sum == 0 { 13 } else { 8 }, 1);
            tail.version.store(version, Ordering::Release);
            return;
        }
        count(7, u64::from(empty));
        self.once_more(texture, (sum, version), another(texture, frame) && !empty && for_old());
    }

    /// The title wrote the descriptor of `view`, whose image has the picture of
    /// before. True when its tail has the new one in front of the next submission
    /// and is shown then, so that the image can wait for a shader to sample it.
    pub(super) fn instead(&self, view: &View, frame: u64) -> bool {
        let Some(texture) = view.placed.as_ref().filter(|texture| view.has_tail() && another(texture, frame)) else {
            return false;
        };
        let turned = self.turn(texture);
        if turned {
            count_left(1);
        }
        turned
    }

    /// The host has loaded something into the memory of a texture without an
    /// image: its tail is brought up to date if it has one.
    pub(super) fn loaded(&self, texture: &Arc<Texture>, frame: u64) {
        if texture.tail_old() {
            self.written(texture, frame);
        }
    }

    /// The image of `texture` has the picture of before. True when its tail has
    /// the new one in front of the next submission and is shown from then on.
    pub(super) fn turn(&self, texture: &Arc<Texture>) -> bool {
        self.turn_if(texture, false)
    }

    /// The same, also when the small picture did not change (`same_too`).
    pub(super) fn turn_if(&self, texture: &Arc<Texture>, same_too: bool) -> bool {
        let (Some(tail), Some(version)) = (texture.tail(), texture.tail_version()) else { return false };
        if !for_old() {
            return false;
        }
        if tail.waiting.load(Ordering::Acquire) {
            // For another descriptor of the same, or found by the thread that
            // looks for written bytes.
            return tail.turning.load(Ordering::Acquire);
        }
        let (sum, empty) = look(texture.address(), &tail.shape);
        // The same small picture: likely the same large one, and the image is
        // brought up to date as ever.
        if sum == 0 || empty || !same_too && sum == tail.sum.load(Ordering::Acquire) {
            return false;
        }
        self.once_more(texture, (sum, version), true);
        true
    }

    /// The whole texture has just been filled.
    pub(super) fn follow(&self, texture: &Arc<Texture>) {
        if let Some(tail) = texture.tail()
            && (!tail.settled.swap(true, Ordering::AcqRel) || texture.tail_old())
        {
            self.again(texture);
        }
    }
}

/// Not a texture out of the title's files, which are compressed, but a picture
/// its processor draws itself: the 128x72 distances that tell what is hidden.
/// Taken for another texture after some frames without use, it came 2 to 3 frames
/// late, and trees that an old one hides were missing as long.
fn small_and_plain(dxgi: u32, bytes: u64) -> bool {
    bytes <= 256 << 10 && crate::image::uncompressed_texel_bytes(dxgi).is_some()
}

#[test]
fn only_small_pictures_that_are_not_compressed_come_at_once() {
    assert!(small_and_plain(41, 55 << 10), "the title's picture of distances");
    assert!(!small_and_plain(41, 1 << 20) && !small_and_plain(71, 8 << 10) && !small_and_plain(98, 8 << 10));
}

/// Such a picture, with `SMALL_AT_ONCE`.
pub(super) fn drawn_by_title(texture: &Texture) -> bool {
    small_and_plain(texture.desc.format, texture.source_bytes()) && crate::live::on(crate::live::Id::SmallAtOnce)
}

/// Whether one that no shader sampled for `quiet` frames is left over
/// (`SMALL_LEFT_OVER`, 0: none is). The title gives its memory to other things
/// again and again, and with [`drawn_by_title`] each change was copied: 71,000
/// copies in a frame of 2.5 s, 69,500 of them of what that frame had copied.
fn left_over(quiet: u64, after: u64) -> bool {
    after != 0 && quiet >= after.max(OTHER)
}

#[test]
fn only_what_was_long_unused_is_left_over() {
    assert!(!left_over(u64::MAX, 0), "off: as before");
    assert!(!left_over(119, 120) && left_over(120, 120));
    assert!(!left_over(OTHER - 1, 1), "never sooner than any other texture");
}

/// Such a picture ([`drawn_by_title`]) that is still in use, or was not long ago.
pub(super) fn at_once(texture: &Texture, frame: u64) -> bool {
    drawn_by_title(texture)
        && !left_over(texture.quiet_for(frame), crate::live::int(crate::live::Id::SmallLeftOver).max(0) as u64)
}

/// Whether new bytes in the memory of `texture` are another texture, and not
/// the next picture of one in use.
pub(super) fn another(texture: &Texture, frame: u64) -> bool {
    if at_once(texture, frame) {
        return false;
    }
    texture.ahead.unused() || frame.saturating_sub(texture.last_used()) >= OTHER
}

/// Whether a tail whose bytes were looked at in frame `looked` is left alone in
/// `frame` (`TAILS_REST`): loading writes a texture piece by piece, and no shader
/// samples this one, which is `idle`.
fn rests(looked: u64, idle: bool, frame: u64, rest: u64) -> bool {
    idle && looked != 0 && frame < looked.saturating_add(rest)
}

/// A texture with a tail.
struct Follow {
    texture: Weak<Texture>,
    /// With `TAILS_BY_COUNT`: who counts the writes to its bytes, and the count
    /// its tail has. While they agree there is nothing to do, and one read tells.
    count: Option<Count>,
    has: Option<u64>,
}

/// In so many frames each is looked at once whatever its count says: those whose
/// texture is gone leave the list.
const ROUND: u64 = 16;

impl Follow {
    fn new(texture: Weak<Texture>) -> Self {
        Self { texture, count: None, has: None }
    }

    /// Its tail has all that was written.
    fn is_up_to_date(&self) -> bool {
        self.has.is_some() && self.has == self.count.as_ref().map(Count::now)
    }

    /// Notes what its tail has now, if that is all there is.
    fn note(&mut self, texture: &Texture) {
        if self.count.is_none() {
            self.count = texture.tail_count();
        }
        self.has = texture.tail_version().filter(|&version| {
            texture.tail().is_some_and(|tail| tail.filled() && tail.version.load(Ordering::Acquire) == version)
        });
    }
}

/// Looks after the textures with a tail: when the title writes their bytes, it
/// is filled again.
#[derive(Default)]
pub(super) struct Tended {
    list: Vec<Follow>,
    lost: Vec<Lost>,
}

impl Tended {
    /// Takes in those that got a tail since. Whether there are any at all.
    pub(super) fn any(&mut self, tails: &Tails) -> bool {
        self.list.extend(lock(&tails.new).drain(..).map(Follow::new));
        !self.list.is_empty()
    }

    /// Whether any wait for their memory.
    pub(super) fn waits(&self, tails: &Tails) -> bool {
        !self.lost.is_empty() || !lock(&tails.lost).is_empty()
    }

    /// The title writes a descriptor and maps and fills the memory behind it
    /// later. The tail is made when that comes, and not when a shader has sampled
    /// nothing.
    pub(super) fn found(&mut self, tails: &Tails) {
        let started = Instant::now();
        // One that is in vain again comes back by itself.
        let try_again = |view: &Arc<View>| {
            view.tail_lost(false);
            if view.ask_tail_sampled() && tails.attend(view) {
                count(21, 1);
            }
        };
        let new = std::mem::take(&mut *lock(&tails.lost));
        self.lost.retain_mut(|one| {
            let Some(view) = one.view.upgrade() else { return false };
            if view.is_resident() || view.has_tail() {
                view.tail_lost(false);
                return false;
            }
            let now = one.published.load(Ordering::Acquire);
            if now == one.revision {
                return true;
            }
            one.revision = now;
            // The rest of it may still be to come.
            let wait = view.placed.as_ref().is_some_and(|texture| texture.nothing_there());
            if !wait {
                try_again(&view);
            }
            wait
        });
        for one in new {
            let Some(view) = one.upgrade() else { continue };
            let Some(texture) = &view.placed else { continue };
            let Ok(published) = crate::guest::watch_publication(texture.address(), texture.needed_for_tail()) else {
                view.tail_lost(false);
                continue;
            };
            let revision = published.load(Ordering::Acquire);
            // After the watch: what is mapped or written from here on is noticed.
            if !texture.nothing_there() {
                try_again(&view);
            } else if self.lost.len() < LOST_AT_MOST {
                self.lost.push(Lost { view: one, published, revision });
            } else {
                view.tail_lost(false);
            }
        }
        count(10, started.elapsed().as_nanos() as u64);
    }

    pub(super) fn look(&mut self, tails: &Tails, frame: u64) {
        let started = Instant::now();
        let by_count = crate::live::on(crate::live::Id::TailsByCount);
        let rest = crate::live::int(crate::live::Id::TailsRest).max(0) as u64;
        let mut at = frame;
        self.list.retain_mut(|one| {
            at += 1;
            if by_count && !at.is_multiple_of(ROUND) && one.is_up_to_date() {
                return true;
            }
            let Some(texture) = one.texture.upgrade() else { return false };
            if texture.tail_old() {
                let looked = texture.tail().map_or(0, |tail| tail.looked.load(Ordering::Relaxed));
                if rests(looked, another(&texture, frame), frame, rest) {
                    // It is not up to date, so its turn comes.
                    one.has = None;
                    return true;
                }
                tails.written(&texture, frame);
            }
            if by_count {
                one.note(&texture);
            }
            true
        });
        count(10, started.elapsed().as_nanos() as u64);
    }
}

/// What the card reads until the batch is done.
#[derive(Default)]
pub(super) struct Filled {
    _linear: Option<Arc<Buffer>>,
    _kernel: Option<Arc<placed::Kernel>>,
    _sources: Vec<Arc<Buffer>>,
    /// The title's pages they are in.
    _pages: Vec<InUse>,
    _tails: Vec<Arc<Tail>>,
}

struct Job {
    index: usize,
    source: u64,
    /// Where its levels go in the buffer between title memory and images.
    linear: u64,
}

/// Fills all of `ready` in one go. `changed` gets the views the tables have
/// wrong: they were there before their tail, or that failed and they show
/// nothing again. Their slots have to be written once more. `back` gets the
/// textures that shall show it in place of an older image; their descriptors are
/// for the caller.
///
/// # Safety
/// `cmd` is open and outside a render pass, with everything in front of it
/// visible. The caller makes this visible to what comes behind, and keeps
/// what it gets until the card is done.
pub(super) unsafe fn fill(
    owner: &Device,
    recording: &mut Recording<'_>,
    cmd: vk::CommandBuffer,
    ready: Vec<Ready>,
    changed: &mut Vec<Arc<View>>,
    back: &mut Vec<Arc<Texture>>,
) -> Filled {
    let mut filled = Filled::default();
    let mut done = vec![false; ready.len()];
    if let Err(error) = unsafe { record(owner, recording, cmd, &ready, &mut done, &mut filled) } {
        super::bindless::note("texture tails not filled", format_args!("{error:#}"));
    }
    for (one, done) in ready.into_iter().zip(done) {
        if !done {
            count(4, 1);
        }
        match one.view {
            Some(view) if done => {
                if one.late {
                    changed.push(view);
                }
            }
            Some(view) => {
                view.tail_in_vain();
                if view.hide_tail() {
                    changed.push(view);
                }
            }
            None if done && one.back => back.push(one.texture),
            None => {}
        }
        filled._tails.push(one.tail);
    }
    filled
}

unsafe fn record(
    owner: &Device,
    recording: &mut Recording<'_>,
    cmd: vk::CommandBuffer,
    ready: &[Ready],
    done: &mut [bool],
    filled: &mut Filled,
) -> Result<()> {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let mut jobs = Vec::with_capacity(ready.len());
    let mut all = 0;
    for (index, one) in ready.iter().enumerate() {
        one.tail.waiting.store(false, Ordering::Release);
        one.tail.turning.store(false, Ordering::Release);
        // The title's count before the card reads: what is written from now
        // on makes it old.
        let version = one.texture.tail_version().unwrap_or(0);
        if one.view.is_some() && one.tail.filled.load(Ordering::Acquire) && !one.tail.old(version) {
            // Another view of a texture that has one.
            done[index] = true;
            continue;
        }
        let shape = &one.tail.shape;
        // Whatever comes of it: not once more for the same bytes.
        one.tail.version.store(version, Ordering::Release);
        one.tail.sum.store(0, Ordering::Release);
        let (found, pages) = for_a_copy(|| owner.buffer_at_for(one.texture.address(), shape.bytes, "texture tail"));
        let Ok((buffer, offset)) = found else {
            continue;
        };
        let source = buffer.address + offset;
        if !source.is_multiple_of(4) {
            continue;
        }
        filled._sources.push(buffer);
        filled._pages.extend(pages);
        // Written since it was looked at: the sum is of other bytes.
        one.tail.sum.store(if one.seen == version { one.sum } else { 0 }, Ordering::Release);
        all += shape.linear.next_multiple_of(16);
        jobs.push(Job { index, source, linear: 0 });
    }
    if jobs.is_empty() {
        return Ok(());
    }
    let kernel = placed::prepare_kernel(owner)?;
    let linear = placed::detile_scratch(recording, &owner.gpu, all)?;
    filled._kernel = Some(kernel.clone());
    filled._linear = Some(linear.clone());
    // SAFETY: outside a render pass, as the caller has it.
    unsafe { recording.flush_graphics_reads() };
    recording.invalidate_compute_state();
    let d = &owner.gpu.device;
    let barrier = |from: (S, A), to: (S, A)| {
        let scope = [vk::MemoryBarrier2::default()
            .src_stage_mask(from.0)
            .src_access_mask(from.1)
            .dst_stage_mask(to.0)
            .dst_access_mask(to.1)];
        unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&scope)) };
    };
    // Those in one image next to each other, for one copy.
    jobs.sort_unstable_by_key(|job| Arc::as_ptr(&ready[job.index].tail.layer.chunk).addr());
    let mut rest = &mut jobs[..];
    let mut regions = Vec::new();
    while !rest.is_empty() {
        let mut bytes = 0;
        let mut fit = 0;
        for job in &mut *rest {
            let size = ready[job.index].tail.shape.linear.next_multiple_of(16);
            if bytes + size > linear.size {
                break;
            }
            job.linear = bytes;
            bytes += size;
            fit += 1;
        }
        ensure!(fit != 0, "texture tail larger than the scratch buffer");
        let (now, later) = std::mem::take(&mut rest).split_at_mut(fit);
        rest = later;
        barrier((S::COPY, A::TRANSFER_READ), (S::COMPUTE_SHADER, A::SHADER_STORAGE_WRITE));
        unsafe { d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, kernel.pipeline) };
        for job in &*now {
            let shape = &ready[job.index].tail.shape;
            for mip in &shape.mips {
                let push = placed::Job {
                    source: job.source,
                    destination: linear.address + job.linear + mip.linear,
                    offsets: shape.offsets.address + mip.first_offset as u64 * 4,
                    blocks_x: mip.width,
                    blocks_y: mip.height,
                    slices: 1,
                    element: shape.element,
                };
                let per_thread = 4 / shape.element.min(4);
                // SAFETY: plain numbers without padding, as `placed` pushes them.
                unsafe {
                    let raw = std::slice::from_raw_parts((&raw const push).cast::<u8>(), size_of::<placed::Job>());
                    d.cmd_push_constants(cmd, kernel.layout, vk::ShaderStageFlags::COMPUTE, 0, raw);
                    d.cmd_dispatch(cmd, mip.width.div_ceil(8 * per_thread), mip.height.div_ceil(8), 1);
                }
            }
        }
        barrier((S::COMPUTE_SHADER, crate::gpu::SHADER_WRITES), (S::COPY, A::TRANSFER_READ | A::TRANSFER_WRITE));
        for alike in now.chunk_by(|a, b| Arc::ptr_eq(&ready[a.index].tail.layer.chunk, &ready[b.index].tail.layer.chunk)) {
            regions.clear();
            for job in alike {
                let tail = &ready[job.index].tail;
                regions.extend(tail.shape.mips.iter().map(|mip| {
                    let mut region = mip.region;
                    region.buffer_offset += job.linear;
                    region.image_subresource.base_array_layer = tail.layer.index;
                    region
                }));
            }
            let image = ready[alike[0].index].tail.image();
            unsafe { crate::depth_write::copy_buffer_to_image(cmd, linear.handle, linear.address, image, &regions) }?;
            for job in alike {
                ready[job.index].tail.filled.store(true, Ordering::Release);
                done[job.index] = true;
            }
        }
        count(2, now.len() as u64);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each word counts where it is, also behind the last four, and only bytes
    /// that are not zero make a picture.
    #[test]
    fn a_tail_looked_at_in_lanes_sees_every_word() {
        let sum = |words: &[u64]| {
            let mut lanes = [LOOK, 1, 2, 3];
            let any = take_in(&mut lanes, words);
            (lanes, any)
        };
        let mut words: Vec<u64> = (1..=23).collect();
        let before = sum(&words);
        assert!(before.1 && !sum(&[0; 23]).1);
        for at in 0..words.len() {
            words[at] ^= 1 << 40;
            assert_ne!(sum(&words).0, before.0, "word {at}");
            words[at] ^= 1 << 40;
        }
        words.swap(3, 7);
        assert_ne!(sum(&words).0, before.0, "two of one lane");
        words.swap(3, 7);
        words.swap(4, 5);
        assert_ne!(sum(&words).0, before.0, "two of one row");
    }

    #[test]
    fn a_tail_nobody_samples_rests() {
        assert!(!rests(0, true, 100, 8), "never looked at");
        assert!(rests(100, true, 101, 8) && rests(100, true, 107, 8) && !rests(100, true, 108, 8));
        assert!(!rests(100, false, 101, 8), "sampled lately");
        assert!(!rests(100, true, 100, 0), "off");
    }

    #[test]
    fn a_tail_has_the_first_small_levels() {
        let of = |first, last, width, height| Window::of(first, last, width, height).map(|w| (w.base, w.levels));
        assert_eq!(of(0, 11, 1024, 1024), Some((4, 3)));
        assert_eq!(of(0, 11, 1024, 256), Some((4, 3)), "by the longer edge");
        // The title has the small levels in memory only.
        assert_eq!(of(6, 11, 1024, 1024), Some((6, 3)));
        assert_eq!(of(0, 5, 1024, 1024), Some((4, 1)));
        assert_eq!(of(0, 1, 64, 64), Some((0, 1)), "all of a small one");
        assert_eq!(of(0, 4, 1024, 1024), None, "only large ones");
        assert_eq!(of(0, 1, 2048, 2048), None);
        assert_eq!(of(0, 4, 100, 60), Some((1, 3)));
    }

    #[test]
    fn a_view_shows_what_the_tail_has_of_its_levels() {
        let tail = Window { base: 4, levels: 3 };
        assert_eq!(tail.part(0, 11), Some((0, 3)));
        assert_eq!(tail.part(5, 6), Some((1, 2)));
        assert_eq!(tail.part(5, 1), Some((1, 1)));
        assert_eq!(tail.part(0, 5), Some((0, 1)));
        assert_eq!(tail.part(0, 4), None, "the large levels alone");
        assert_eq!(tail.part(7, 2), None, "smaller than all of them");
        assert_eq!(tail.part(6, u32::MAX), Some((2, 1)));
    }
}