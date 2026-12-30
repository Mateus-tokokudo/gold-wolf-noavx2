//! The title's side of its descriptors.
//!
//! On the console a descriptor is 32 bytes of memory. Whichever thread writes
//! one asks nobody, and what counts is what the bytes say when the GPU comes
//! by. Here a write used to take the tables ([`Tables`]) for itself, publish
//! the descriptor to the native set and let go. Five title threads do that
//! tens of thousands of times a frame, next to the draws they prepare, and in
//! run core2-04 they spent half of their time in the queue for that lock.
//!
//! So a write leaves its record in the title's heap, as it always did, and is
//! done: a table slot is found from the record it holds anyway, because the
//! title fills most of its tables by copying the bytes itself. The recorders
//! bring the native set up to date, many slots at a time, before anything
//! submitted after the write is recorded ([`settle_seeing`]). Nothing here takes the
//! lock of the tables.
//!
//! `OLDWOLF_LAZY_DESCRIPTORS=0` publishes at the write, as before. Without
//! core 2 it is always so.

use std::sync::{
    MutexGuard, RwLock, TryLockError,
    atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicUsize},
};

use super::{super::reach::Reach, *};

#[path = "standing.rs"]
mod standing;

const SHARD_BITS: u32 = 6;
const SHARDS: usize = 1 << SHARD_BITS;

/// Whether the title copies a descriptor whole (`SLOT_CARRY`): a record is 12
/// of the 32 bytes, and what the recorders make of it could travel in the rest.
pub(in crate::direct) mod carry {
    use super::*;

    /// Descriptors marked, those of them that had something else in the 20
    /// bytes; copies with the right mark, with zeros, with the mark of another
    /// record, and with anything else.
    pub(in crate::direct) static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
    pub(in crate::direct) const COPIES: usize = 2;

    const SIGN: u32 = u32::from_le_bytes(*b"oWCa");

    fn mark_of(lo: u32, hi: u32) -> [u32; 5] {
        [SIGN, !lo, !hi, lo.rotate_left(7) ^ hi, SIGN]
    }

    fn rest(at: u64) -> *mut [u32; 5] {
        (at + 12) as *mut [u32; 5]
    }

    /// `at` is a slot of 32 bytes.
    pub(super) fn mark(at: u64, lo: u32, hi: u32) {
        // SAFETY: the caller has just written the first 12 bytes of the slot.
        let had = unsafe { rest(at).read_unaligned() };
        COUNTS[0].fetch_add(1, Ordering::Relaxed);
        if had != [0; 5] && had[0] != SIGN {
            COUNTS[1].fetch_add(1, Ordering::Relaxed);
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                eprintln!("oldwolf slot carry | at={at:#x} had={had:x?}");
            }
        }
        unsafe { rest(at).write_unaligned(mark_of(lo, hi)) };
    }

    /// Which of the last four counts a copy belongs to.
    pub(in crate::direct) fn look(at: u64, [_, lo, hi]: [u32; 3]) -> usize {
        // SAFETY: a slot of a registered heap of views, 32 bytes.
        let has = unsafe { rest(at).read_unaligned() };
        match has {
            _ if has == mark_of(lo, hi) => 0,
            [0, 0, 0, 0, 0] => 1,
            [SIGN, _, _, _, SIGN] => 2,
            _ => 3,
        }
    }
}

/// Frames a token names its object after the last descriptor that held it was
/// written over. The title may have copied the record before that, and the
/// copy is only looked at when its commands are recorded.
const GRACE: u64 = 8;

/// Slots published in one hold of the tables.
const SETTLED_AT_ONCE: usize = 64;

pub(in crate::direct) fn lazy() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_LAZY_DESCRIPTORS").is_none_or(|v| v != "0"))
        && super::super::core2::enabled()
}

/// On cache lines of its own.
#[repr(align(128))]
#[derive(Default)]
pub(super) struct Apart<T>(pub(super) T);

/// A registered heap, and its first slot in the native set if shaders see it.
struct Heap {
    start: u64,
    end: u64,
    width: u64,
    kind: u32,
    native: Option<u32>,
    /// What its descriptors keep, by slot (`SLOTS_IN_PLACE`).
    cells: &'static [AtomicUsize],
}

impl Heap {
    fn cell(&self, at: u64) -> &'static AtomicUsize {
        // All of them have a width that is a power of two.
        &self.cells[((at - self.start) >> self.width.trailing_zeros()) as usize]
    }
}

/// What preparing a draw needs to know of the tables. It changes with the
/// title's heaps, which is a few dozen times in a run.
#[derive(Default)]
struct Shape {
    heaps: Vec<Heap>,
    native: Option<Native>,
}

#[derive(Clone, Copy)]
struct Native {
    set: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    null: u64,
    null_write: u64,
}

impl Shape {
    fn heap(&self, at: u64) -> Option<&Heap> {
        let next = self.heaps.partition_point(|heap| heap.start <= at);
        let heap = self.heaps.get(next.checked_sub(1)?)?;
        (at < heap.end && (at - heap.start).is_multiple_of(heap.width)).then_some(heap)
    }
}

/// What a record names, and when it was last asked for: together, because
/// who asks does both. Half a cache line, so never in two.
#[repr(align(32))]
struct Token {
    generation: u32,
    last_use: AtomicU32,
    slot: Option<Slot>,
}

const _: () = assert!(size_of::<Token>() == 32);

/// What records name, by index.
#[derive(Default)]
struct Tokens {
    entries: Vec<Token>,
    by_object: FastMap<usize, u32>,
    free: Vec<u32>,
    cursor: usize,
    made: usize,
}

impl Token {
    fn touch(&self, frame: u64) {
        if self.last_use.load(Ordering::Relaxed) != frame as u32 {
            self.last_use.store(frame as u32, Ordering::Relaxed);
        }
    }

    fn value(&self, generation: u32) -> Option<&Slot> {
        self.slot.as_ref().filter(|_| self.generation == generation)
    }
}

impl Tokens {
    fn touch(&self, index: u32, frame: u64) {
        if let Some(token) = self.entries.get(index as usize) {
            token.touch(frame);
        }
    }

    /// Frees the entries only the records still hold; a record copied
    /// somewhere keeps its old generation and names nothing.
    fn sweep(&mut self, frame: u64, freed: &mut Vec<Slot>) {
        let limit = self.entries.len();
        let start = self.cursor.min(limit);
        let end = (start + 256).min(limit);
        self.cursor = if end == limit { 0 } else { end };
        for index in start..end {
            // CPU memcpy can publish a token without acquiring an Arc. Give
            // recent records time to be observed by a draw or a submission.
            let Token { generation, last_use, slot } = &mut self.entries[index];
            if (frame as u32).saturating_sub(*last_use.get_mut()) < GRACE as u32 {
                continue;
            }
            let Some(object) = slot.as_ref().and_then(sole_owner) else { continue };
            self.by_object.remove(&object);
            freed.extend(slot.take());
            *generation = *generation % GENERATIONS + 1;
            self.free.push(index as u32);
        }
    }
}

/// The object of a slot, by address; none for one that is all in its record.
fn object(slot: &Slot) -> Option<usize> {
    match slot {
        Slot::Buffer(a) => Some(Arc::as_ptr(a).addr()),
        Slot::Image(a) => Some(Arc::as_ptr(a).addr()),
        Slot::Sampler(a) => Some(Arc::as_ptr(a).addr()),
        Slot::Constant { .. } | Slot::Plain { .. } | Slot::Address { .. } | Slot::Null => None,
    }
}

fn sole_owner(slot: &Slot) -> Option<usize> {
    let alone = match slot {
        Slot::Buffer(a) => Arc::strong_count(a) == 1,
        Slot::Image(a) => Arc::strong_count(a) == 1,
        Slot::Sampler(a) => Arc::strong_count(a) == 1,
        _ => false,
    };
    object(slot).filter(|_| alone)
}

/// The descriptors the title wrote, by a part of the heaps.
#[derive(Default)]
struct Written {
    /// Keeps the object of a descriptor for as long as it stands. With
    /// `SLOTS_IN_PLACE` the cells of the heap do.
    objects: FastMap<u64, Slot>,
    /// Slots shaders see, not in the native set yet.
    unsettled: Vec<u64>,
}

/// A buffer view of title memory, as the title describes it.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct PlacedBuffer {
    pub(super) address: u64,
    pub(super) offset: u64,
    pub(super) bytes: u64,
    pub(super) format: u32,
    pub(super) stride: u32,
    pub(super) raw: bool,
    pub(super) unordered: bool,
    pub(super) resource: ResourceDesc,
}

/// The views of title memory that are alive, each with the mapping epoch it
/// was last seen valid in.
#[derive(Default)]
struct PlacedBuffers {
    known: FastMap<PlacedBuffer, (Weak<BufferDescriptor>, u64)>,
    sweep_at: usize,
}

pub(in crate::direct) struct Authored {
    shape: AtomicPtr<Shape>,
    tokens: [Apart<RwLock<Tokens>>; SHARDS],
    written: [Apart<Mutex<Written>>; SHARDS],
    standing: standing::Standing,
    /// Whether there can be something in `Written::objects`, and in cells.
    in_maps: AtomicBool,
    in_cells: AtomicBool,
    placed_buffers: [Apart<Mutex<PlacedBuffers>>; SHARDS],
    /// The parts of `written` that may have slots not settled yet, by bit. One
    /// goes out when its slots are in the native set, and not when they are taken.
    waiting: Apart<AtomicU64>,
    /// Held while what is in `written` is brought into the native set.
    settling: [Apart<Mutex<()>>; SHARDS],
    /// New textures the title has a view of in a heap no shader sees. It
    /// copies the bytes to where one does, and nobody hears of that.
    staged: super::staged::Staged<Weak<View>>,
    made: AtomicU64,
    reused: AtomicU64,
    expired: AtomicU64,
    pub(super) samplers: Mutex<BTreeMap<[u32; 13], Weak<Sampler>>>,
    pub(super) image_views: Mutex<BTreeMap<ImageViewKey, Weak<View>>>,
    pub(super) placed_images: Mutex<BTreeMap<(u64, ResourceDesc, u32, u32), Weak<Texture>>>,
}

impl Default for Authored {
    fn default() -> Self {
        Self {
            shape: AtomicPtr::new(Box::into_raw(Box::default())),
            tokens: std::array::from_fn(|_| Apart::default()),
            written: std::array::from_fn(|_| Apart::default()),
            standing: Default::default(),
            in_maps: AtomicBool::new(false),
            in_cells: AtomicBool::new(false),
            placed_buffers: std::array::from_fn(|_| Apart::default()),
            waiting: Apart::default(),
            settling: std::array::from_fn(|_| Apart::default()),
            staged: Default::default(),
            made: AtomicU64::new(0),
            reused: AtomicU64::new(0),
            expired: AtomicU64::new(0),
            samplers: Mutex::default(),
            image_views: Mutex::default(),
            placed_images: Mutex::default(),
        }
    }
}

fn shard(key: u64) -> usize {
    (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - SHARD_BITS)) as usize
}

impl Authored {
    fn shape(&self) -> &'static Shape {
        // SAFETY: only `set_shape` stores here, and what it stores stays.
        unsafe { &*self.shape.load(Ordering::Acquire) }
    }

    /// The heaps changed. The shape before stays allocated, because a thread
    /// may be reading it: some hundred bytes for each heap the title makes.
    fn set_shape(&self, mut shape: Shape) {
        for heap in &mut shape.heaps {
            heap.cells = self.standing.cells(heap.start, heap.end, heap.width);
        }
        self.shape.store(Box::into_raw(Box::new(shape)), Ordering::Release);
    }

    fn tokens(&self, id: u32) -> std::sync::RwLockReadGuard<'_, Tokens> {
        self.tokens[id as usize % SHARDS].0.read().unwrap_or_else(|e| e.into_inner())
    }

    /// The record words naming `value`.
    pub(super) fn words_of(&self, value: &Slot) -> [u32; 2] {
        match value {
            Slot::Null => return [0, NULL << KIND_SHIFT],
            Slot::Address { address } => {
                return [*address as u32, ((*address >> 32) as u32 & GENERATIONS) | ADDRESS << KIND_SHIFT];
            }
            Slot::Constant { address, size } => {
                if let Some(words) = constant_words(*address, *size) {
                    return words;
                }
            }
            Slot::Plain { address, size, stride } => {
                if let Some(words) = plain_words(*address, *size, *stride) {
                    return words;
                }
            }
            Slot::Buffer(_) | Slot::Image(_) | Slot::Sampler(_) => {}
        }
        let frame = crate::copy_backing::frame_number();
        let object = object(value);
        let at = shard(object.map_or(0, |object| object as u64 >> 4));
        let id = |index: u32| index << SHARD_BITS | at as u32;
        let shard = &self.tokens[at].0;
        if let Some(object) = object {
            let tokens = shard.read().unwrap_or_else(|e| e.into_inner());
            if let Some(&index) = tokens.by_object.get(&object) {
                let token = &tokens.entries[index as usize];
                token.touch(frame);
                return [id(index), token.generation];
            }
        }
        let mut freed = Vec::new();
        let mut tokens = shard.write().unwrap_or_else(|e| e.into_inner());
        if let Some(&index) = object.and_then(|object| tokens.by_object.get(&object)) {
            return [id(index), tokens.entries[index as usize].generation];
        }
        tokens.made += 1;
        self.made.fetch_add(1, Ordering::Relaxed);
        if tokens.entries.len() >= 4096 / SHARDS && tokens.made.is_multiple_of(64) {
            tokens.sweep(frame, &mut freed);
        }
        let index = match tokens.free.pop() {
            Some(index) => index,
            None => {
                tokens.entries.push(Token { generation: 1, last_use: AtomicU32::new(0), slot: None });
                (tokens.entries.len() - 1) as u32
            }
        };
        let token = &mut tokens.entries[index as usize];
        token.slot = Some(value.clone());
        *token.last_use.get_mut() = frame as u32;
        let words = [id(index), token.generation];
        if let Some(object) = object {
            tokens.by_object.insert(object, index);
        }
        drop(tokens);
        // Behind the lock: the last owner of a resource gives its memory back.
        drop(freed);
        words
    }

    /// The view made for the same words before, while the memory it names is
    /// still mapped as it was. The title writes most of its buffer views again
    /// every frame; one object for them means one token, so that a slot that
    /// says the same as before needs nothing done.
    pub(super) fn placed_buffer(&self, key: &PlacedBuffer) -> Option<Arc<BufferDescriptor>> {
        if !lazy() {
            return None;
        }
        let epoch = crate::guest::mapping_epoch();
        let mut buffers = self.placed_buffers[shard(key.address >> 4)].0.lock().unwrap_or_else(|e| e.into_inner());
        let (known, seen) = buffers.known.get_mut(key)?;
        let Some(found) = known.upgrade() else {
            self.expired.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        if *seen != epoch {
            if !found.data.lease.is_some_and(|lease| lease.unchanged()) {
                drop(buffers);
                return None;
            }
            *seen = epoch;
        }
        drop(buffers);
        self.reused.fetch_add(1, Ordering::Relaxed);
        Some(found)
    }

    pub(super) fn keep_placed_buffer(&self, key: PlacedBuffer, made: &Arc<BufferDescriptor>) {
        if !lazy() {
            return;
        }
        let Some(lease) = made.data.lease else { return };
        let mut buffers = self.placed_buffers[shard(key.address >> 4)].0.lock().unwrap_or_else(|e| e.into_inner());
        if buffers.known.len() >= buffers.sweep_at.max(64) {
            buffers.known.retain(|_, (known, _)| known.strong_count() > 0);
            buffers.sweep_at = 2 * buffers.known.len();
        }
        buffers.known.insert(key, (Arc::downgrade(made), lease.generation()));
    }

    /// Tokens given out, buffer views used again, and ones that were wanted
    /// again after nobody had kept them, since the start.
    pub(in crate::direct) fn counts(&self) -> [u64; 3] {
        [&self.made, &self.reused, &self.expired].map(|count| count.load(Ordering::Relaxed))
    }

    /// What the words of a record name.
    pub(super) fn value(&self, lo: u32, hi: u32) -> Result<Slot, &'static str> {
        match hi >> KIND_SHIFT {
            0 => {
                let tokens = self.tokens(lo);
                let token = tokens.entries.get((lo >> SHARD_BITS) as usize);
                token.and_then(|token| token.value(hi)).cloned().ok_or("stale_record")
            }
            CONSTANT => Ok(constant_of(lo, hi)),
            ADDRESS => Ok(Slot::Address { address: u64::from(hi & GENERATIONS) << 32 | u64::from(lo) }),
            NULL => Ok(plain_of(lo, hi)),
            _ => Err("unknown_record_kind"),
        }
    }

    /// The same for a record that is being used in `frame`.
    pub(super) fn value_used(&self, lo: u32, hi: u32, frame: Option<u64>) -> Result<Slot, &'static str> {
        let Some(frame) = frame.filter(|_| hi >> KIND_SHIFT == 0) else { return self.value(lo, hi) };
        let tokens = self.tokens(lo);
        let token = tokens.entries.get((lo >> SHARD_BITS) as usize).ok_or("stale_record")?;
        token.touch(frame);
        token.value(hi).cloned().ok_or("stale_record")
    }

    /// A record with this token was looked at.
    pub(super) fn touch(&self, lo: u32, frame: u64) {
        self.tokens(lo).touch(lo >> SHARD_BITS, frame);
    }

    pub(super) fn for_each_object(&self, mut f: impl FnMut(&Slot)) {
        for tokens in &self.tokens {
            for token in &tokens.0.read().unwrap_or_else(|e| e.into_inner()).entries {
                token.slot.iter().for_each(&mut f);
            }
        }
    }

    /// What the record at a descriptor handle names.
    pub(in crate::direct) fn inspect(&self, at: u64) -> Option<Slot> {
        self.shape().heap(at).filter(|heap| heap.kind < 2)?;
        // SAFETY: this is a slot of a registered descriptor heap.
        let [tag, lo, hi] = unsafe { (at as *const [u32; 3]).read_unaligned() };
        if tag != RECORD_TAG {
            return None;
        }
        self.value(lo, hi).ok()
    }

    /// The title writes a descriptor.
    pub(super) fn write(&self, at: u64, kind: u32, value: Slot) -> Result<()> {
        let heap = self.shape().heap(at).filter(|heap| heap.kind == kind);
        let heap = heap.with_context(|| format!("descriptor handle {at:#x} outside heap type {kind}"))?;
        let [lo, hi] = self.words_of(&value);
        // SAFETY: `at` is a slot of a registered heap, title memory or ours,
        // at least 16 bytes.
        unsafe { (at as *mut [u32; 3]).write_unaligned([RECORD_TAG, lo, hi]) };
        if kind == 0 && crate::live::on(crate::live::Id::SlotCarry) {
            carry::mark(at, lo, hi);
        }
        // Also from a heap shaders see: the title copies the bytes on from there
        // and may have written another over it before a recorder looks.
        if (heap.native.is_none() || super::super::tails::on()) && let Slot::Image(view) = &value {
            self.stage(view);
        }
        self.hold(heap, at, value);
        Ok(())
    }

    /// Keeps a new texture for `CORE2_IMAGES_AHEAD`, and one whose image has
    /// the bytes of another for `TEXTURE_FRESH`.
    fn stage(&self, view: &Arc<View>) {
        const AT_MOST: usize = 1 << 14;
        let new = || {
            crate::live::int(crate::live::Id::Core2ImagesAhead) > 0
                && !view.is_resident()
                && view.placed.as_ref().is_some_and(|texture| texture.standalone_sampled() && texture.ahead.missed() == 0)
        };
        let new = new();
        if new && let Some(texture) = &view.placed {
            texture.ahead.met_in(super::super::placed::Ahead::IN_HEAP);
        }
        if new
            || crate::live::on(crate::live::Id::TextureFresh) && view.has_old_bytes()
            || super::super::tails::on() && view.wants_tail()
        {
            self.staged.push(Arc::downgrade(view), AT_MOST);
        }
    }

    /// The title copies descriptors, `(to, from)`.
    pub(super) fn copy(&self, kind: u32, pairs: impl Iterator<Item = (u64, u64)>) -> Result<()> {
        let shape = self.shape();
        let carry_on = kind == 0 && crate::live::on(crate::live::Id::SlotCarry);
        let frame = crate::copy_backing::frame_number();
        let batch_in_place = crate::live::on(crate::live::Id::SlotsInPlace)
            && crate::live::on(crate::live::Id::SyncLaneFastFresh);
        if batch_in_place {
            if !self.in_cells.load(Ordering::Relaxed) {
                self.in_cells.store(true, Ordering::Release);
            }
            if self.in_maps.load(Ordering::Relaxed) {
                self.move_into_cells();
            }
        }
        let mut pending: smallvec::SmallVec<[u64; 64]> = smallvec::SmallVec::new();
        let mut cached_heap: Option<&Heap> = None;
        for (to, from) in pairs {
            let heap = match cached_heap {
                Some(h) if h.start <= to && to < h.end => h,
                _ => {
                    let h = shape
                        .heap(to)
                        .filter(|heap| heap.kind == kind)
                        .with_context(|| format!("descriptor handle {to:#x} outside heap type {kind}"))?;
                    cached_heap = Some(h);
                    h
                }
            };
            // SAFETY: the caller checked both ranges against the heaps.
            let [tag, lo, hi] = unsafe { (from as *const [u32; 3]).read_unaligned() };
            let (out_lo, out_hi, value) = if tag != RECORD_TAG {
                (0, NULL << KIND_SHIFT, Slot::Null)
            } else {
                match hi >> KIND_SHIFT {
                    0 => match self.value_used(lo, hi, Some(frame)) {
                        Ok(slot) => (lo, hi, slot),
                        Err(_) => (0, NULL << KIND_SHIFT, Slot::Null),
                    },
                    CONSTANT | ADDRESS | NULL => (lo, hi, Slot::Null),
                    _ => (0, NULL << KIND_SHIFT, Slot::Null),
                }
            };
            // SAFETY: `to` is a slot of a registered heap, title memory or ours,
            // at least 16 bytes.
            unsafe { (to as *mut [u32; 3]).write_unaligned([RECORD_TAG, out_lo, out_hi]) };
            if carry_on {
                carry::mark(to, out_lo, out_hi);
            }
            if (heap.native.is_none() || super::super::tails::on()) && let Slot::Image(view) = &value {
                self.stage(view);
            }
            if batch_in_place {
                if let Some(old) = standing::put(heap.cell(to), value) {
                    self.release(&old);
                }
                if heap.native.is_some() {
                    pending.push(to);
                }
            } else {
                self.hold(heap, to, value);
            }
        }
        if !pending.is_empty() {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            thread_local!(static MINE: usize = NEXT.fetch_add(1, Ordering::Relaxed) % SHARDS);
            let part = MINE.with(|&mine| mine);
            let mut written = self.written[part].0.lock().unwrap_or_else(|e| e.into_inner());
            written.unsettled.extend_from_slice(&pending);
            if self.waiting.0.load(Ordering::Relaxed) >> part & 1 == 0 {
                self.waiting.0.fetch_or(1 << part, Ordering::Release);
            }
        }
        Ok(())
    }

    /// Whether `count` descriptors from `at` are in one heap of this kind.
    pub(super) fn accepts(&self, at: u64, count: u32, kind: u32) -> bool {
        self.shape()
            .heap(at)
            .is_some_and(|heap| heap.kind == kind && at.saturating_add(u64::from(count) * heap.width) <= heap.end)
    }

    fn hold(&self, heap: &Heap, at: u64, value: Slot) {
        let visible = heap.native.is_some();
        if crate::live::on(crate::live::Id::SlotsInPlace) {
            return self.hold_in_place(heap, at, value, visible);
        }
        if self.in_cells.load(Ordering::Relaxed)
            && let Some(old) = standing::put(heap.cell(at), Slot::Null)
        {
            self.release(&old);
        }
        let old = {
            let part = shard(at >> 5);
            let mut written = self.written[part].0.lock().unwrap_or_else(|e| e.into_inner());
            if visible {
                self.wait_for(part, &mut written, at);
            }
            match object(&value) {
                Some(_) => {
                    if !self.in_maps.load(Ordering::Relaxed) {
                        self.in_maps.store(true, Ordering::Release);
                    }
                    written.objects.insert(at, value)
                }
                None => written.objects.remove(&at),
            }
        };
        if let Some(old) = old {
            self.release(&old);
        }
    }

    fn wait_for(&self, part: usize, written: &mut Written, at: u64) {
        written.unsettled.push(at);
        if self.waiting.0.load(Ordering::Relaxed) >> part & 1 == 0 {
            self.waiting.0.fetch_or(1 << part, Ordering::Release);
        }
    }

    /// The object goes into the cell of its slot, and the slot into the part of
    /// this thread, which nobody else writes: who settles looks into all of them.
    fn hold_in_place(&self, heap: &Heap, at: u64, value: Slot, visible: bool) {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        thread_local!(static MINE: usize = NEXT.fetch_add(1, Ordering::Relaxed) % SHARDS);
        if !self.in_cells.load(Ordering::Relaxed) {
            self.in_cells.store(true, Ordering::Release);
        }
        if self.in_maps.load(Ordering::Relaxed) {
            self.move_into_cells();
        }
        if let Some(old) = standing::put(heap.cell(at), value) {
            self.release(&old);
        }
        if visible {
            let part = MINE.with(|&mine| mine);
            self.wait_for(part, &mut self.written[part].0.lock().unwrap_or_else(|e| e.into_inner()), at);
        }
    }

    /// The switch went on: what the maps keep goes into the cells. A slot written
    /// meanwhile has what came last.
    #[cold]
    fn move_into_cells(&self) {
        if !self.in_maps.swap(false, Ordering::AcqRel) {
            return;
        }
        for written in &self.written {
            let objects = std::mem::take(&mut written.0.lock().unwrap_or_else(|e| e.into_inner()).objects);
            for (at, value) in objects {
                let old = match self.shape().heap(at) {
                    Some(heap) => standing::put_if_empty(heap.cell(at), value),
                    None => Some(value),
                };
                old.iter().for_each(|old| self.release(old));
            }
        }
    }

    /// The last descriptor of an object may be gone: its token stays valid
    /// for a while from here on.
    fn release(&self, old: &Slot) {
        let Some(object) = object(old) else { return };
        let tokens = self.tokens[shard(object as u64 >> 4)].0.read().unwrap_or_else(|e| e.into_inner());
        if let Some(&index) = tokens.by_object.get(&object) {
            tokens.entries[index as usize].touch(crate::copy_backing::frame_number());
        }
    }

    /// A heap is gone, with the descriptors in it.
    pub(super) fn forget(&self, start: u64, end: u64) {
        let mut old = Vec::new();
        for written in &self.written {
            let mut written = written.0.lock().unwrap_or_else(|e| e.into_inner());
            old.extend(written.objects.extract_if(|at, _| *at >= start && *at < end).map(|(_, slot)| slot));
            written.unsettled.retain(|&at| at < start || at >= end);
        }
        old.extend(self.standing.forget::<Slot>(start, end));
        old.iter().for_each(|old| self.release(old));
    }

    /// Entries for views that no descriptor holds any more.
    pub(super) fn forget_unused(&self) {
        self.image_views.lock().unwrap_or_else(|e| e.into_inner()).retain(|_, view| view.strong_count() > 0);
        self.placed_images.lock().unwrap_or_else(|e| e.into_inner()).retain(|_, texture| texture.strong_count() > 0);
        self.samplers.lock().unwrap_or_else(|e| e.into_inner()).retain(|_, sampler| sampler.strong_count() > 0);
    }

    /// Removes every descriptor entry, standing cell, and token referencing a
    /// target whose title resource has already been released (`is_gone`).
    /// Returns the matching `View`s (kept alive during the scan so standing
    /// cell CAS is ABA-free) so the caller can also unbind them from bindless.
    pub(super) fn purge_gone_targets(&self, is_gone: impl Fn(&Slot) -> bool) -> Vec<Arc<View>> {
        let mut gone_views = Vec::new();
        let mut gone_ptrs = FastSet::default();
        {
            let mut image_views = self.image_views.lock().unwrap_or_else(|e| e.into_inner());
            image_views.retain(|_, weak| {
                let Some(view) = weak.upgrade() else {
                    return false;
                };
                if is_gone(&Slot::Image(view.clone())) {
                    gone_ptrs.insert(Arc::as_ptr(&view).addr() | 1);
                    gone_views.push(view);
                    false
                } else {
                    true
                }
            });
        }
        let mut dropped = Vec::new();
        if self.in_maps.load(Ordering::Acquire) {
            for written in &self.written {
                let mut written = written.0.lock().unwrap_or_else(|e| e.into_inner());
                dropped.extend(written.objects.extract_if(|_, slot| is_gone(slot)).map(|(_, slot)| slot));
            }
        }
        if self.in_cells.load(Ordering::Acquire) && !gone_ptrs.is_empty() {
            dropped.extend(self.standing.clear_matching::<Slot>(&gone_ptrs));
        }
        for shard in &self.tokens {
            let mut tokens = shard.0.write().unwrap_or_else(|e| e.into_inner());
            for index in 0..tokens.entries.len() {
                let matches = tokens.entries[index].slot.as_ref().is_some_and(&is_gone);
                if matches {
                    let obj = tokens.entries[index].slot.as_ref().and_then(object);
                    if let Some(obj) = obj {
                        tokens.by_object.remove(&obj);
                    }
                    dropped.extend(tokens.entries[index].slot.take());
                    let generation = &mut tokens.entries[index].generation;
                    *generation = *generation % GENERATIONS + 1;
                    tokens.free.push(index as u32);
                }
            }
        }
        drop(dropped);
        gone_views
    }

    #[cfg(test)]
    fn unsettled(&self) -> Vec<u64> {
        let mut slots = Vec::new();
        (0..SHARDS).for_each(|shard| self.take_unsettled(shard, &mut slots));
        slots
    }

    fn take_unsettled(&self, shard: usize, slots: &mut Vec<u64>) {
        slots.append(&mut self.written[shard].0.lock().unwrap_or_else(|e| e.into_inner()).unsettled);
    }

    /// When this returns, every slot written before the call went through a
    /// `publish` that is done, ours or that of another thread in here. `publish`
    /// gets the slots of all parts nobody is at in one go: neighbours are in
    /// different parts, and part by part each slot was sent on its own.
    fn settle_parts(&self, mut publish: impl FnMut(&[u64])) {
        let mut waiting = self.waiting.0.load(Ordering::Acquire);
        let (mut slots, mut held) = (Vec::new(), Vec::new());
        while waiting != 0 {
            let mut parts = waiting;
            while parts != 0 {
                let part = parts.trailing_zeros() as usize;
                parts &= parts - 1;
                match self.settling[part].0.try_lock() {
                    Ok(guard) => held.push((part, guard)),
                    Err(TryLockError::Poisoned(guard)) => held.push((part, guard.into_inner())),
                    Err(TryLockError::WouldBlock) => {}
                }
            }
            if held.is_empty() {
                // Others are at all that is left. We wait with nothing held.
                let part = waiting.trailing_zeros() as usize;
                held.push((part, self.settling[part].0.lock().unwrap_or_else(|e| e.into_inner())));
            }
            for &(part, _) in &held {
                waiting &= !(1 << part);
                self.take_unsettled(part, &mut slots);
            }
            slots.sort_unstable();
            slots.dedup();
            if !slots.is_empty() {
                publish(&slots);
                slots.clear();
            }
            for (part, _guard) in held.drain(..) {
                let written = self.written[part].0.lock().unwrap_or_else(|e| e.into_inner());
                if written.unsettled.is_empty() {
                    self.waiting.0.fetch_and(!(1 << part), Ordering::Release);
                }
            }
        }
    }
}

/// Publishes what the title wrote to the native set. A recorder asks for it
/// before it records a segment, so that every descriptor written before the
/// segment was submitted is there, also one no command names. Returns how
/// many there were. `see` gets every image view among them, with descriptor
/// pages held, so it may not go to the tables. Before that, with `true` and
/// nothing held, it gets the new textures of [`Authored::stage`]; when this
/// returns, whoever took one of them is through with it.
pub(in crate::direct) fn settle_seeing(device: &Device, see: &mut dyn FnMut(&Arc<View>, bool)) -> usize {
    if !lazy() {
        return 0;
    }
    device.authored.staged.settle(crate::live::on(crate::live::Id::StagedTogether), |view| {
        if let Some(view) = view.upgrade() {
            see(&view, true);
        }
    });
    let see = &mut |view: &Arc<View>| {
        if let Some(texture) = &view.placed {
            texture.ahead.met_in(super::super::placed::Ahead::IN_TABLE);
        }
        see(view, false);
    };
    if side_by_side() {
        return settle_shared(device, see);
    }
    let authored = &device.authored;
    // Held to the end: who finds nothing left must not go on before it is in.
    let _one = authored.settling[0].0.lock().unwrap_or_else(|e| e.into_inner());
    let mut slots = Vec::new();
    (0..SHARDS).for_each(|shard| authored.take_unsettled(shard, &mut slots));
    slots.sort_unstable();
    slots.dedup();
    for slots in slots.chunks(SETTLED_AT_ONCE) {
        let mut tables = device.views.lock().unwrap_or_else(|e| e.into_inner());
        for &at in slots {
            tables.sync_slot(device, at, false);
            if let Some(Slot::Image(view)) = tables.slot_of(at) {
                see(&view);
            }
        }
        tables.flush();
    }
    slots.len()
}

#[cfg(test)]
pub(in crate::direct) fn settle(device: &Device) -> usize {
    settle_seeing(device, &mut |_, _| {})
}

/// Recorders share the work: each takes the parts nobody is at, and waits for
/// the others at the end, because who finds nothing left must not go on before
/// it is in.
fn settle_shared(device: &Device, see: &mut dyn FnMut(&Arc<View>)) -> usize {
    static TURN: AtomicUsize = AtomicUsize::new(0);
    let authored = &device.authored;
    let together = crate::live::on(crate::live::Id::SettleTogether);
    if together && authored.waiting.0.load(Ordering::Acquire) == 0 {
        return 0;
    }
    let tables = shared(&device.views);
    let mut out = Out::default();
    out.begin(crate::live::on(crate::live::Id::Core2FastSlots));
    let mut cursor = Cursor::new(&tables, device, &mut out);
    let (mut slots, mut settled, mut busy) = (Vec::new(), 0, 0u64);
    if together {
        authored.settle_parts(|slots| {
            for &at in slots {
                if let Some((_, Some(view))) = cursor.sync(at, false) {
                    see(view);
                }
            }
            settled += slots.len();
            cursor.leave();
        });
        return settled;
    }
    // Holds no slot when it returns, so that nobody who waits for a part has
    // one that another is waiting for.
    let mut part = |shard: usize, _held: MutexGuard<'_, ()>| {
        authored.take_unsettled(shard, &mut slots);
        slots.sort_unstable();
        slots.dedup();
        for at in slots.drain(..) {
            if let Some((_, Some(view))) = cursor.sync(at, false) {
                see(view);
            }
            settled += 1;
        }
        cursor.leave();
    };
    let first = TURN.fetch_add(SHARDS / 4 + 1, Ordering::Relaxed);
    for shard in (0..SHARDS).map(|i| (first + i) % SHARDS) {
        match authored.settling[shard].0.try_lock() {
            Ok(held) => part(shard, held),
            Err(TryLockError::Poisoned(held)) => part(shard, held.into_inner()),
            Err(TryLockError::WouldBlock) => busy |= 1 << shard,
        }
    }
    while busy != 0 {
        let shard = busy.trailing_zeros() as usize;
        busy &= busy - 1;
        part(shard, authored.settling[shard].0.lock().unwrap_or_else(|e| e.into_inner()));
    }
    settled
}

impl Tables {
    /// Tells the title's side about the heaps and the native set.
    pub(super) fn publish_shape(&self) {
        let heaps = self.heap_ranges.iter().map(|&(start, end, width, kind)| Heap {
            start,
            end,
            width,
            kind,
            native: self.bindless.as_ref().and_then(|b| b.global(start, start, width)),
            cells: &[],
        });
        let native = self.bindless.as_ref().map(|b| Native {
            set: b.set,
            layout: b.layout,
            null: b.null_address,
            null_write: b.null_write_address,
        });
        self.authored.set_shape(Shape { heaps: heaps.collect(), native });
    }
}

/// Where the native set has a table, and what stands in for nothing.
pub(in crate::direct) trait HeapMap {
    fn global(&self, at: u64) -> Option<u32>;
    fn null_address(&self, write: bool) -> u64;
}

impl HeapMap for Tables {
    fn global(&self, at: u64) -> Option<u32> {
        Tables::global(self, at)
    }

    fn null_address(&self, write: bool) -> u64 {
        self.bindless.as_ref().map_or(0, |b| {
            if write && b.null_write_address != 0 { b.null_write_address } else { b.null_address }
        })
    }
}

impl HeapMap for ViewsAccess<'_> {
    fn global(&self, at: u64) -> Option<u32> {
        Tables::global(self, at)
    }

    fn null_address(&self, write: bool) -> u64 {
        HeapMap::null_address(&**self, write)
    }
}

/// How a title thread looks at descriptors while it prepares a draw.
pub(in crate::direct) enum Look<'a> {
    /// In the tables, which then hold what the draw uses.
    Tables(ViewsAccess<'a>),
    /// In the title's heaps. The recorder brings the tables up to date.
    Title(&'a Authored),
}

impl<'a> Look<'a> {
    pub(in crate::direct) fn new(device: &'a Device) -> Self {
        if lazy() {
            Self::Title(&device.authored)
        } else {
            Self::Tables(ViewsAccess::new(&device.views, super::super::views_read_fast()))
        }
    }

    pub(in crate::direct) fn native(&self) -> Option<(vk::DescriptorSet, vk::PipelineLayout)> {
        match self {
            Self::Tables(views) => views.bindless.as_ref().map(|b| (b.set, b.layout)),
            Self::Title(authored) => authored.shape().native.map(|native| (native.set, native.layout)),
        }
    }

    pub(in crate::direct) fn sync_now(&mut self, device: &Device, at: u64) {
        if let Self::Tables(views) = self {
            views.sync_now(device, at);
        }
    }

    /// The descriptor at a handle; in the tables, one that was synced.
    pub(in crate::direct) fn slot(&self, at: u64) -> Option<Slot> {
        match self {
            Self::Tables(views) => views.shader_slot(at),
            Self::Title(authored) => authored.inspect(at),
        }
    }

    /// The handles of the whole heap `at` lies in.
    pub(in crate::direct) fn heap_of(&self, at: u64) -> Option<std::iter::StepBy<std::ops::Range<u64>>> {
        let Self::Title(authored) = self else { return None };
        let heap = authored.shape().heap(at)?;
        Some((heap.start..heap.end).step_by(heap.width as usize))
    }

    /// The handles a draw uses. Returns with them in the tables, where the
    /// tables are asked.
    pub(in crate::direct) fn finish(&mut self, device: &Device, statics: &[u64], dynamics: &Reach) {
        let Self::Tables(views) = self else { return };
        let mut stale = Vec::new();
        for &at in statics {
            views.sync_or_defer(device, at, false, &mut stale);
        }
        for at in dynamics.iter() {
            views.sync_or_defer(device, at, true, &mut stale);
        }
        views.finish(device, &stale);
    }

    pub(in crate::direct) fn describe(&self, at: u64) -> String {
        match self {
            Self::Tables(views) => views.describe_handle(at),
            Self::Title(authored) => format!("record={}", Tables::describe_slot(authored.inspect(at).as_ref())),
        }
    }
}

impl HeapMap for Look<'_> {
    fn global(&self, at: u64) -> Option<u32> {
        match self {
            Self::Tables(views) => Tables::global(views, at),
            Self::Title(authored) => {
                let heap = authored.shape().heap(at)?;
                Some(heap.native? + ((at - heap.start) / heap.width) as u32)
            }
        }
    }

    fn null_address(&self, write: bool) -> u64 {
        match self {
            Self::Tables(views) => HeapMap::null_address(views, write),
            Self::Title(authored) => authored.shape().native.map_or(0, |native| {
                if write && native.null_write != 0 { native.null_write } else { native.null }
            }),
        }
    }
}

/// A descriptor as shaders would find it now, for what does not go through
/// the native set.
pub(in crate::direct) fn slot_at(device: &Device, at: u64) -> Option<Slot> {
    if lazy() {
        return device.authored.inspect(at);
    }
    device.views.lock().unwrap_or_else(|e| e.into_inner()).shader_slot(at)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn constant(address: u64) -> Slot {
        Slot::Constant { address, size: 256 }
    }

    fn sampler() -> Slot {
        // Never made in Vulkan: a null handle is nothing to destroy.
        Slot::Sampler(Arc::new(Sampler { gpu: crate::gpu::Gpu::open().expect("gpu"), handle: vk::Sampler::null() }))
    }

    fn with_heap(heap: &[[u64; 4]], native: Option<u32>) -> Authored {
        let start = heap.as_ptr().addr() as u64;
        let authored = Authored::default();
        let heaps = vec![Heap { start, end: start + heap.len() as u64 * 32, width: 32, kind: 0, native, cells: &[] }];
        authored.set_shape(Shape { heaps, native: None });
        authored
    }

    fn at(heap: &[[u64; 4]], index: usize) -> u64 {
        heap.as_ptr().addr() as u64 + index as u64 * 32
    }

    #[test]
    fn a_token_outlives_its_descriptor_for_a_while() -> Result<()> {
        let mut heap = vec![[0u64; 4]; 4];
        let authored = with_heap(&heap, Some(100));
        authored.write(at(&heap, 0), 0, sampler())?;
        // The title copies the record, and writes over where it came from.
        heap[1] = heap[0];
        authored.write(at(&heap, 0), 0, constant(0x1000))?;
        let turn_over = |frames: u64| {
            for _ in 0..frames {
                crate::copy_backing::end_frame_for_test();
            }
            // Every shard looks through its tokens.
            for shard in &authored.tokens {
                let mut freed = Vec::new();
                let frame = crate::copy_backing::frame_number();
                let mut tokens = shard.0.write().unwrap();
                tokens.cursor = 0;
                tokens.sweep(frame, &mut freed);
            }
        };
        turn_over(GRACE - 1);
        assert!(matches!(authored.inspect(at(&heap, 1)), Some(Slot::Sampler(_))), "the copy still names it");
        turn_over(1);
        assert!(authored.inspect(at(&heap, 1)).is_none(), "and later nothing");
        assert!(matches!(authored.inspect(at(&heap, 0)), Some(Slot::Constant { address: 0x1000, size: 256 })));
        Ok(())
    }

    #[test]
    fn a_standing_descriptor_keeps_its_object() -> Result<()> {
        let heap = vec![[0u64; 4]; 4];
        let authored = with_heap(&heap, None);
        authored.write(at(&heap, 2), 0, sampler())?;
        for _ in 0..3 * GRACE {
            crate::copy_backing::end_frame_for_test();
        }
        for shard in &authored.tokens {
            let mut freed = Vec::new();
            shard.0.write().unwrap().sweep(crate::copy_backing::frame_number(), &mut freed);
            assert!(freed.is_empty());
        }
        authored.copy(0, [(at(&heap, 3), at(&heap, 2))].into_iter())?;
        assert!(matches!(authored.inspect(at(&heap, 3)), Some(Slot::Sampler(_))));
        assert!(authored.unsettled().is_empty(), "no shader sees this heap");
        assert!(authored.write(at(&heap, 2) + 8, 0, Slot::Null).is_err(), "between two slots");
        assert!(authored.write(at(&heap, 2), 1, Slot::Null).is_err(), "a sampler in a heap of views");
        Ok(())
    }

    /// Whoever settles finds all that it wrote before published, also what
    /// another thread took and is still at.
    #[test]
    fn nobody_goes_on_before_what_it_wrote_is_published() {
        for in_place in 0..2 {
            crate::live::set_for_test(crate::live::Id::SlotsInPlace, in_place);
            publish_before_going_on();
        }
        crate::live::set_for_test(crate::live::Id::SlotsInPlace, 0);
    }

    fn publish_before_going_on() {
        const THREADS: usize = 6;
        const ROUNDS: usize = 400;
        let heap = vec![[0u64; 4]; THREADS * 64];
        let authored = with_heap(&heap, Some(0));
        let published: Vec<AtomicU64> = heap.iter().map(|_| AtomicU64::new(0)).collect();
        std::thread::scope(|scope| {
            for thread in 0..THREADS {
                let (authored, heap, published) = (&authored, &heap, &published);
                scope.spawn(move || {
                    for round in 1..=ROUNDS as u64 {
                        let mine = (0..7).map(|i| (round as usize * 5 + i * 11) % 64 * THREADS + thread);
                        for index in mine.clone() {
                            authored.write(at(heap, index), 0, constant(round * 256)).expect("a slot");
                        }
                        authored.settle_parts(|slots| {
                            assert!(slots.is_sorted_by(|a, b| a < b));
                            for &slot in slots {
                                let index = ((slot - at(heap, 0)) / 32) as usize;
                                let Some(Slot::Constant { address, .. }) = authored.inspect(slot) else { panic!("{index}") };
                                std::hint::spin_loop();
                                published[index].fetch_max(address / 256, Ordering::Relaxed);
                            }
                        });
                        for index in mine {
                            assert!(published[index].load(Ordering::Relaxed) >= round, "slot {index} in round {round}");
                        }
                    }
                });
            }
        });
        assert_eq!(authored.waiting.0.load(Ordering::Relaxed), 0);
        assert!(authored.unsettled().is_empty());
    }

    #[test]
    fn threads_write_side_by_side() {
        for in_place in 0..2 {
            crate::live::set_for_test(crate::live::Id::SlotsInPlace, in_place);
            write_side_by_side();
        }
        crate::live::set_for_test(crate::live::Id::SlotsInPlace, 0);
    }

    fn write_side_by_side() {
        let heap = vec![[0u64; 4]; 4096];
        let authored = with_heap(&heap, Some(0));
        std::thread::scope(|scope| {
            for thread in 0..8usize {
                let (authored, heap) = (&authored, &heap);
                scope.spawn(move || {
                    for index in (thread..4096).step_by(8) {
                        authored.write(at(heap, index), 0, constant(index as u64 * 256)).expect("a slot");
                    }
                });
            }
        });
        let mut unsettled = authored.unsettled();
        unsettled.sort_unstable();
        assert_eq!(unsettled, (0..4096).map(|index| at(&heap, index)).collect::<Vec<_>>());
        for index in 0..4096 {
            let Some(Slot::Constant { address, .. }) = authored.inspect(at(&heap, index)) else { panic!("{index}") };
            assert_eq!(address, index as u64 * 256);
        }
    }

    #[test]
    fn copy_preserves_inline_address_plain_null_and_untagged_records() -> Result<()> {
        let heap = vec![[0u64; 4]; 16];
        let authored = with_heap(&heap, Some(0));
        authored.write(at(&heap, 0), 0, constant(0x10_0000))?;
        authored.write(at(&heap, 1), 0, Slot::Address { address: 0x1234_5678_9abc })?;
        authored.write(at(&heap, 2), 0, Slot::Plain { address: 0x20_0000, size: 1024, stride: 16 })?;
        authored.write(at(&heap, 3), 0, Slot::Null)?;
        // Slot 4 stays untagged zeros -> copies as Slot::Null.
        let pairs = (0..5u64).map(|i| (at(&heap, 8 + i as usize), at(&heap, i as usize)));
        authored.copy(0, pairs)?;
        assert!(matches!(authored.inspect(at(&heap, 8)), Some(Slot::Constant { address: 0x10_0000, size: 256 })));
        assert!(matches!(authored.inspect(at(&heap, 9)), Some(Slot::Address { address: 0x1234_5678_9abc })));
        assert!(matches!(authored.inspect(at(&heap, 10)), Some(Slot::Plain { address: 0x20_0000, size: 1024, stride: 16 })));
        assert!(matches!(authored.inspect(at(&heap, 11)), Some(Slot::Null)));
        assert!(matches!(authored.inspect(at(&heap, 12)), Some(Slot::Null)));
        Ok(())
    }
}
