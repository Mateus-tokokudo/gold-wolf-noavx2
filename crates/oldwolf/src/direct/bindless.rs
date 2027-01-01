//! One descriptor set every native shader shares (`spirv::lower` ABI):
//! shader-visible heaps get a global range, each descriptor write lands at
//! its global slot. Binding 0 holds 32-byte buffer records (device address,
//! size, stride), 1/2 sampled and storage images, 3 samplers.

pub(super) mod light;

use std::{
    cell::Cell,
    cmp::Reverse,
    collections::{BTreeMap, BinaryHeap, HashMap},
    sync::{
        Arc, Condvar, Mutex, MutexGuard, OnceLock, Weak,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
};

use anyhow::{Context, Result};
use ash::vk;

use crate::{
    gpu::Gpu,
    image::Image,
    memory::{Buffer, Placement},
    spirv::lower::{
        BINDING_RECORDS, BINDING_SAMPLED, BINDING_SAMPLERS, BINDING_STORAGE,
        BINDING_TEXEL_SAMPLED, BINDING_TEXEL_STORAGE, BINDING_USAGE, PushWord,
    },
};
use victory_shader::native::RootType;

use super::descriptors::{OwnedImageView, Slot, View};
use super::held::{Alive, Held as Counted};
use super::reach::Reach;

pub(super) struct OwnedBufferView {
    gpu: Arc<Gpu>,
    buffer: Arc<Buffer>,
    handle: vk::BufferView,
    format: vk::Format,
    offset: u64,
    size: u64,
}

impl Drop for OwnedBufferView {
    fn drop(&mut self) {
        unsafe { self.gpu.device.destroy_buffer_view(self.handle, None) };
    }
}

pub(crate) struct OwnedPipeline {
    gpu: Arc<Gpu>,
    handle: vk::Pipeline,
}

impl OwnedPipeline {
    pub(crate) fn new(gpu: Arc<Gpu>, handle: vk::Pipeline) -> Self {
        Self { gpu, handle }
    }
}

impl Drop for OwnedPipeline {
    fn drop(&mut self) {
        if self.handle != vk::Pipeline::null() {
            unsafe { self.gpu.device.destroy_pipeline(self.handle, None) };
        }
    }
}

thread_local! { static RECORDING: Cell<bool> = const { Cell::new(false) }; }

pub(super) struct RecordingGuard(bool);

impl RecordingGuard {
    pub(super) fn new() -> Self {
        Self(RECORDING.with(|recording| recording.replace(true)))
    }
}

impl Drop for RecordingGuard {
    fn drop(&mut self) {
        RECORDING.with(|recording| recording.set(self.0));
    }
}

type InstalledImage = (Arc<View>, Option<Arc<OwnedImageView>>);
/// A slot of the set, held.
type Held<'a> = SlotGuard<'a, Arc<View>, Arc<Buffer>, Arc<OwnedBufferView>, Arc<OwnedImageView>>;

#[derive(Default)]
struct DeferredFree {
    heap_ranges: [Vec<(u32, u32)>; 2],
    atomic64: Vec<u32>,
}

pub(super) struct RetiredHeapRange {
    pool: Arc<Mutex<DeferredFree>>,
    kind: usize,
    base: u32,
    count: u32,
}

impl Drop for RetiredHeapRange {
    fn drop(&mut self) {
        self.pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .heap_ranges[self.kind]
            .push((self.base, self.count));
    }
}

pub(super) struct RetiredAtomic64Alias {
    pool: Arc<Mutex<DeferredFree>>,
    alias: u32,
}

impl Drop for RetiredAtomic64Alias {
    fn drop(&mut self) {
        self.pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .atomic64
            .push(self.alias);
    }
}

/// Asks for the lines of `bytes` at `at`, without waiting for them. Any
/// address will do.
#[inline(always)]
pub(super) fn fetch(at: *const u8, bytes: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        let first = at.addr() & !63;
        for line in (first..at.addr() + bytes).step_by(64) {
            // SAFETY: a hint, which reads nothing the program can see.
            unsafe { _mm_prefetch::<_MM_HINT_T0>(at.with_addr(line).cast()) };
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (at, bytes);
}

/// What an overwritten slot held: freed once the batches before it retire.
pub(super) enum Keep {
    InstalledImage(#[allow(dead_code)] InstalledImage),
    Sampler(#[allow(dead_code)] Arc<super::descriptors::Sampler>),
    Slot(#[allow(dead_code)] Slot),
    Buffer(#[allow(dead_code)] Arc<Buffer>),
    BufferView(#[allow(dead_code)] Arc<OwnedBufferView>),
    Image(#[allow(dead_code)] Arc<Image>),
    /// One that made room: its memory comes back when the GPU is past it.
    Thrown(#[allow(dead_code)] Arc<Image>, #[allow(dead_code)] Leaving),
    ImageView(#[allow(dead_code)] Arc<OwnedImageView>),
    Attachment(#[allow(dead_code)] Arc<super::descriptors::Attachment>),
    Pipeline(#[allow(dead_code)] OwnedPipeline),
    HeapRange(#[allow(dead_code)] RetiredHeapRange),
    Atomic64Alias(#[allow(dead_code)] RetiredAtomic64Alias),
    DescRace(#[allow(dead_code)] super::table_image_trace::ActiveBatchUse),
}

/// One bit per 4 KiB page of staging records written since the last batch.
/// The set marks pages without the shared lock; the queue takes them with
/// `swap`. A mark is a release, a take an acquire, so the record bytes
/// written before a mark are visible to the copy that takes it.
#[derive(Clone)]
pub(super) struct DirtyPages(Arc<[AtomicU64]>);

impl Default for DirtyPages {
    fn default() -> Self {
        Self(Arc::from(Vec::new()))
    }
}

impl DirtyPages {
    fn new(words: Vec<u64>) -> Self {
        Self(words.into_iter().map(AtomicU64::new).collect())
    }

    fn mark(&self, page: u64) {
        if let Some(word) = self.0.get((page / 64) as usize) {
            word.fetch_or(1 << (page % 64), Ordering::Release);
        }
    }

    pub(super) fn any(&self) -> bool {
        self.0.iter().any(|w| w.load(Ordering::Acquire) != 0)
    }
}

/// What `Bindless` keeps for a global view slot: a key and pointer
/// identity for the image views, so the table can be tested without a GPU.
pub(super) trait SlotObject: Clone {
    fn key(&self) -> u64;
    fn marks(&self) -> &Marks;
}

impl<T: Marked> SlotObject for Arc<T> {
    fn key(&self) -> u64 {
        Arc::as_ptr(self).addr() as u64
    }

    fn marks(&self) -> &Marks {
        T::marks(self)
    }
}

/// Something that is put into slots.
pub(super) trait Marked {
    fn marks(&self) -> &Marks;
}

impl Marked for View {
    fn marks(&self) -> &Marks {
        &self.marks
    }
}

const MARK_SLOTS: usize = 256;

/// Where an image view may be: a bit for every [`MARK_SLOTS`] slots of the
/// set. The writer of a slot sets it behind the key of the slot
/// ([`SlotTable::put_image`]). Nobody hears of a view that left a slot: who
/// wants to know looks at the keys, and takes back the bits that lead nowhere
/// ([`SlotTable::marked`]). The same few hundred views go round the title's
/// tables all the time, so nearly always the bit is there already, and six
/// recorders read the same line instead of waiting for one lock.
#[derive(Default)]
pub(super) struct Marks(OnceLock<Box<[AtomicU64]>>);

impl Marks {
    #[inline]
    fn add(&self, g: u32, slots: usize) {
        let words = self.0.get_or_init(|| (0..slots.div_ceil(MARK_SLOTS * 64)).map(|_| AtomicU64::new(0)).collect());
        let (at, bit) = (g as usize / MARK_SLOTS, 1u64 << (g as usize / MARK_SLOTS % 64));
        let Some(word) = words.get(at / 64) else { return };
        // After the key, and before the view's handle is looked at: who shows
        // another image in the view does it the other way round.
        if word.load(Ordering::SeqCst) & bit == 0 {
            word.fetch_or(bit, Ordering::SeqCst);
        }
    }
}

/// The title memory a buffer record names: a copy-backed buffer, or an
/// arena range the GPU reads in place.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum SlotRange {
    #[default]
    None,
    Copy { id: u64, offset: u64, length: u64, writable: bool },
    Direct { address: u64, length: u64, writable: bool },
    Core { address: u64, length: u64, writable: bool },
}

impl SlotRange {
    /// Title memory the card has at its place, which no shader writes
    /// through this slot: nobody has to hear of who reads it.
    fn plain(self) -> bool {
        matches!(self, Self::None | Self::Core { writable: false, .. })
    }
}

/// The memory a buffer slot stands for.
pub(super) struct Source<'a> {
    pub(super) buffer: &'a Arc<Buffer>,
    pub(super) offset: u64,
    pub(super) size: u64,
    pub(super) stride: u32,
    /// DXGI format; 0 for a raw or structured buffer.
    pub(super) format: u32,
    pub(super) writable: bool,
}

/// A view of memory that shaders only read, and not through a format: a
/// constant buffer view, or a raw or structured buffer.
pub(super) struct PlainView<'a> {
    pub(super) address: u64,
    pub(super) size: u32,
    pub(super) buffer: &'a Arc<Buffer>,
    pub(super) offset: u64,
    pub(super) stride: u32,
}

impl PlainView<'_> {
    /// The first words of its record.
    fn words(&self) -> [u32; 4] {
        let at = self.buffer.address + self.offset;
        [at as u32, (at >> 32) as u32, self.size, self.stride]
    }

    fn range(&self) -> SlotRange {
        SlotRange::Core { address: self.address, length: u64::from(self.size), writable: false }
    }
}

/// A page of the native set, held over plain views that follow each other, and
/// the image views they replaced, whose lists hear of it once the page is let
/// go of.
pub(super) struct HeldPage<'a> {
    index: usize,
    #[allow(clippy::type_complexity)]
    page: MutexGuard<'a, SlotPage<Arc<View>, Arc<Buffer>, Arc<OwnedBufferView>, Arc<OwnedImageView>>>,
    moved: Vec<(u32, Moved<Arc<View>>)>,
}

/// One cache line, as an entry of the tables.
#[repr(align(64))]
pub(super) struct SlotState<I, B, T> {
    image: Option<I>,
    buffer: Option<B>,
    texel: Option<T>,
    range: SlotRange,
    /// Native bindings written at this slot (bit per binding).
    written: u16,
    /// It has a second storage view for 64-bit atomics.
    atomic64: bool,
    /// Set 1 has a buffer here.
    described: bool,
}

const _: () = assert!(size_of::<SlotState<Arc<View>, Arc<Buffer>, Arc<OwnedBufferView>>>() == 64);

impl<I, B, T> Default for SlotState<I, B, T> {
    fn default() -> Self {
        Self { image: None, buffer: None, texel: None, range: SlotRange::None, written: 0, atomic64: false, described: false }
    }
}

impl<I: SlotObject, B, T> SlotState<I, B, T> {
    /// Replaces the buffer (and forgets its range); returns the old one.
    fn set_buffer(&mut self, buffer: Option<B>) -> Option<B> {
        self.range = SlotRange::None;
        std::mem::replace(&mut self.buffer, buffer)
    }

    /// Replaces the image view. The table hears of it when the slot is let
    /// go ([`SlotTable::moved`]).
    fn set_image(&mut self, view: Option<&I>) -> Option<Moved<I>> {
        let (new, old) = (view.map(I::key), self.image.as_ref().map(I::key));
        if new == old {
            return None;
        }
        self.image = view.cloned();
        Some(Moved { from: old, to: view.cloned() })
    }

    /// Whether nothing is there that a buffer record without a view leaves
    /// to be cleared away.
    fn bare(&self) -> bool {
        self.image.is_none() && self.texel.is_none() && self.written == 0 && !self.atomic64
    }
}

/// A slot went from one image view to another.
pub(super) struct Moved<I> {
    from: Option<u64>,
    to: Option<I>,
}

/// What the native set itself was last given at a slot, kept until it is
/// written over: the views by image binding, and by texel buffer binding.
struct Installed<I, T, V> {
    images: [Option<(I, Option<V>)>; 2],
    texels: [Option<T>; 2],
}

impl<I, T, V> Default for Installed<I, T, V> {
    fn default() -> Self {
        Self { images: [None, None], texels: [None, None] }
    }
}

const SLOT_PAGE: usize = 64;
const VIEW_SHARDS: usize = 64;
/// A list nobody is in stays while its shard has no more than this: the title
/// binds the same views again a frame later.
const EMPTY_LISTS: usize = 256;

pub(super) struct SlotPage<I, B, T, V> {
    states: [SlotState<I, B, T>; SLOT_PAGE],
    installed: [Installed<I, T, V>; SLOT_PAGE],
}

/// The slots bound to one image view. Append-only: an entry whose slot
/// now holds another view is dropped when the list is read or doubles.
struct ViewSlots {
    slots: Vec<u32>,
    live: u32,
    compacted: u32,
}

/// Per global slot state, in pages that are made on first use and locked one
/// at a time: recorders bring different descriptors up to date side by side.
/// The lists of the slots of a view have locks of their own. A list is never
/// waited for with a page held; the other way round is fine.
pub(super) struct SlotTable<I, B, T, V = ()> {
    #[allow(clippy::type_complexity)]
    pages: Box<[OnceLock<Box<Mutex<SlotPage<I, B, T, V>>>>]>,
    views: Box<[Mutex<super::descriptors::FastMap<u64, ViewSlots>>]>,
    /// The key of the image view in each slot, 0 for none. Written with the
    /// page of the slot held, read by [`Self::compact`] without it.
    keys: Box<[AtomicU64]>,
    /// The views say themselves where they may be ([`Marks`]), and there are
    /// no lists. Changed by who has the tables alone ([`Self::use_marks`]).
    marks: bool,
}

/// A page that was locked for one slot, or one that is held for more of them.
enum Hold<'a, I, B, T, V> {
    Own(MutexGuard<'a, SlotPage<I, B, T, V>>),
    Lent(&'a mut SlotPage<I, B, T, V>),
}

impl<I, B, T, V> std::ops::Deref for Hold<'_, I, B, T, V> {
    type Target = SlotPage<I, B, T, V>;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Own(page) => page,
            Self::Lent(page) => page,
        }
    }
}

impl<I, B, T, V> std::ops::DerefMut for Hold<'_, I, B, T, V> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        match self {
            Self::Own(page) => page,
            Self::Lent(page) => page,
        }
    }
}

/// One slot, with its page held.
pub(super) struct SlotGuard<'a, I, B, T, V> {
    page: Hold<'a, I, B, T, V>,
    at: usize,
    /// What the slot named when it was taken.
    was: SlotRange,
}

impl<I, B, T, V> Drop for SlotGuard<'_, I, B, T, V> {
    fn drop(&mut self) {
        let is = self.page.states[self.at].range;
        if is == self.was {
            return;
        }
        // The new one first: memory both name is writable all along.
        for (range, add) in [(is, true), (self.was, false)] {
            if let SlotRange::Core { address, length, writable: true } = range {
                crate::guest::core_memory::hot::writable(address, length, add);
            }
        }
    }
}

impl<'a, I, B, T, V> SlotGuard<'a, I, B, T, V> {
    fn new(page: Hold<'a, I, B, T, V>, g: u32) -> Self {
        let at = g as usize % SLOT_PAGE;
        let was = page.states[at].range;
        Self { page, at, was }
    }

    fn state(&mut self) -> &mut SlotState<I, B, T> {
        &mut self.page.states[self.at]
    }

    fn installed(&mut self) -> &mut Installed<I, T, V> {
        &mut self.page.installed[self.at]
    }
}

impl<I: SlotObject, B, T, V> SlotTable<I, B, T, V> {
    pub(super) fn new(capacity: u32) -> Self {
        let pages = (capacity as usize).div_ceil(SLOT_PAGE);
        Self {
            pages: (0..pages).map(|_| OnceLock::new()).collect(),
            views: (0..VIEW_SHARDS).map(|_| Mutex::default()).collect(),
            keys: (0..pages * SLOT_PAGE).map(|_| AtomicU64::new(0)).collect(),
            marks: false,
        }
    }

    /// Goes from lists to marks, or back.
    fn use_marks(&mut self, on: bool) {
        if self.marks == on {
            return;
        }
        self.marks = on;
        let mut views: Vec<super::descriptors::FastMap<u64, ViewSlots>> = (0..VIEW_SHARDS).map(|_| Default::default()).collect();
        self.for_each(|g, state| {
            let Some(view) = &state.image else { return };
            if on {
                view.marks().add(g, self.keys.len());
                return;
            }
            let key = view.key();
            let entry = views[Self::shard(key)].entry(key).or_insert(ViewSlots { slots: Vec::new(), live: 0, compacted: 0 });
            entry.slots.push(g);
            entry.live += 1;
            entry.compacted += 1;
        });
        self.views = views.into_iter().map(Mutex::new).collect();
    }

    /// `f` of the slots that hold `view`, in order, until it says stop. Bits
    /// that lead to none are taken back.
    fn marked(&self, view: &I, mut f: impl FnMut(u32) -> bool) {
        // Behind what the caller did to the view ([`Marks::add`]).
        std::sync::atomic::fence(Ordering::SeqCst);
        let Some(words) = view.marks().0.get() else { return };
        let key = view.key();
        for (at, word) in words.iter().enumerate() {
            let mut bits = word.load(Ordering::SeqCst);
            while bits != 0 {
                let bit = bits & bits.wrapping_neg();
                bits ^= bit;
                let first = (at * 64 + bit.trailing_zeros() as usize) * MARK_SLOTS;
                let keys = &self.keys[first.min(self.keys.len())..(first + MARK_SLOTS).min(self.keys.len())];
                let has = |k: &AtomicU64| k.load(Ordering::SeqCst) == key;
                let mut any = false;
                for (k, g) in keys.iter().zip(first as u32..) {
                    if has(k) {
                        any = true;
                        if !f(g) {
                            return;
                        }
                    }
                }
                if !any {
                    // Who writes one now finds no bit and sets it, or is seen here.
                    word.fetch_and(!bit, Ordering::SeqCst);
                    if keys.iter().any(has) {
                        word.fetch_or(bit, Ordering::SeqCst);
                    }
                }
            }
        }
    }

    /// Replaces the image view of slot `g`, which `slot` is.
    fn put_image(&self, slot: &mut SlotGuard<'_, I, B, T, V>, g: u32, view: Option<&I>) -> Option<Moved<I>> {
        if self.marks {
            let key = view.map_or(0, I::key);
            if slot.state().image.as_ref().map_or(0, I::key) != key {
                slot.state().image = view.cloned();
                if let Some(at) = self.keys.get(g as usize) {
                    // Seen by all before the mark is looked at.
                    at.swap(key, Ordering::SeqCst);
                }
                if let Some(view) = view {
                    view.marks().add(g, self.keys.len());
                }
            }
            return None;
        }
        let moved = slot.state().set_image(view)?;
        if let Some(key) = self.keys.get(g as usize) {
            key.store(moved.to.as_ref().map_or(0, I::key), Ordering::Relaxed);
        }
        Some(moved)
    }

    fn lock<'a>(page: &'a Mutex<SlotPage<I, B, T, V>>, g: u32) -> SlotGuard<'a, I, B, T, V> {
        SlotGuard::new(Hold::Own(page.lock().unwrap_or_else(|e| e.into_inner())), g)
    }

    /// The page of slot `g`. `None` only past the end of the set.
    #[allow(clippy::type_complexity)]
    fn page_of(&self, g: u32) -> Option<&Mutex<SlotPage<I, B, T, V>>> {
        let page = self.pages.get(g as usize / SLOT_PAGE)?.get_or_init(|| {
            Box::new(Mutex::new(SlotPage {
                states: std::array::from_fn(|_| SlotState::default()),
                installed: std::array::from_fn(|_| Installed::default()),
            }))
        });
        Some(page)
    }

    /// Asks for the memory of a slot that is written soon.
    #[inline]
    fn ahead(&self, g: u32) {
        let Some(page) = self.pages.get(g as usize / SLOT_PAGE).and_then(OnceLock::get) else { return };
        // Behind the lock. That is a guess, and a wrong one costs a request.
        let first = std::ptr::from_ref::<Mutex<SlotPage<I, B, T, V>>>(page)
            .cast::<u8>()
            .wrapping_add(size_of::<Mutex<SlotPage<I, B, T, V>>>() - size_of::<SlotPage<I, B, T, V>>());
        let bytes = size_of::<SlotState<I, B, T>>();
        let states = std::mem::offset_of!(SlotPage<I, B, T, V>, states);
        fetch(first.wrapping_add(states + g as usize % SLOT_PAGE * bytes), bytes);
    }

    /// Slot `g`, if anything was ever written near it.
    fn existing(&self, g: u32) -> Option<SlotGuard<'_, I, B, T, V>> {
        Some(Self::lock(self.pages.get(g as usize / SLOT_PAGE)?.get()?, g))
    }

    /// Slot `g`. `None` only past the end of the set.
    fn at(&self, g: u32) -> Option<SlotGuard<'_, I, B, T, V>> {
        Some(Self::lock(self.page_of(g)?, g))
    }

    fn read<R>(&self, g: u32, f: impl FnOnce(&SlotState<I, B, T>) -> R) -> Option<R> {
        self.existing(g).map(|mut slot| f(slot.state()))
    }

    pub(super) fn image(&self, g: u32) -> Option<I> {
        self.read(g, |state| state.image.clone()).flatten()
    }

    /// `f` of the buffer at `g`; false without one.
    fn buffer_is(&self, g: u32, f: impl FnOnce(&B) -> bool) -> bool {
        self.read(g, |state| state.buffer.as_ref().is_some_and(f)).unwrap_or(false)
    }

    pub(super) fn has_texel(&self, g: u32) -> bool {
        self.read(g, |state| state.texel.is_some()).unwrap_or(false)
    }

    pub(super) fn range(&self, g: u32) -> SlotRange {
        self.read(g, |state| state.range).unwrap_or_default()
    }

    /// The slot for a change, made only if there is something to put in it.
    fn slot_for<X>(&self, g: u32, value: &Option<X>) -> Option<SlotGuard<'_, I, B, T, V>> {
        if value.is_some() { self.at(g) } else { self.existing(g) }
    }

    /// Replaces the buffer (and forgets its range); returns the old one.
    pub(super) fn set_buffer(&self, g: u32, buffer: Option<B>) -> Option<B> {
        self.slot_for(g, &buffer)?.state().set_buffer(buffer)
    }

    pub(super) fn set_texel(&self, g: u32, texel: Option<T>) -> Option<T> {
        std::mem::replace(&mut self.slot_for(g, &texel)?.state().texel, texel)
    }

    #[cfg(test)]
    pub(super) fn set_range(&self, g: u32, range: SlotRange) {
        if let Some(mut slot) = self.slot_for(g, &(range != SlotRange::None).then_some(())) {
            slot.state().range = range;
        }
    }

    /// Sets the written bindings; returns the previous ones.
    #[cfg(test)]
    pub(super) fn set_written(&self, g: u32, bindings: u32) -> u32 {
        let slot = self.slot_for(g, &(bindings != 0).then_some(()));
        slot.map_or(0, |mut slot| u32::from(std::mem::replace(&mut slot.state().written, bindings as u16)))
    }

    #[cfg(test)]
    pub(super) fn set_image(&self, g: u32, view: Option<&I>) {
        let moved = self.slot_for(g, &view).and_then(|mut slot| self.put_image(&mut slot, g, view));
        self.moved(g, moved);
    }

    fn list(&self, key: u64) -> MutexGuard<'_, super::descriptors::FastMap<u64, ViewSlots>> {
        self.views[Self::shard(key)].lock().unwrap_or_else(|e| e.into_inner())
    }

    fn shard(key: u64) -> usize {
        (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) as usize % VIEW_SHARDS
    }

    /// Notes in the lists of the views what became of slot `g`. No page may
    /// be held.
    fn moved(&self, g: u32, moved: Option<Moved<I>>) {
        let Some(Moved { from, to }) = moved else { return };
        let short = crate::live::on(crate::live::Id::Core2ViewLists);
        if let Some(key) = from {
            let mut views = self.list(key);
            let few = views.len() <= EMPTY_LISTS;
            if let Some(entry) = views.get_mut(&key) {
                entry.live -= 1;
                if entry.live == 0 {
                    if short && few {
                        entry.slots.clear();
                        entry.compacted = 0;
                    } else {
                        views.remove(&key);
                    }
                }
            }
        }
        if let Some(view) = to {
            let key = view.key();
            let mut views = self.list(key);
            let entry = views.entry(key).or_insert(ViewSlots { slots: Vec::new(), live: 0, compacted: 0 });
            entry.live += 1;
            if short && entry.live == 1 {
                // Every slot that was noted before was noted to have moved on.
                entry.slots.clear();
                entry.compacted = 0;
            }
            entry.slots.push(g);
            if entry.slots.len() >= 2 * entry.compacted.max(8) as usize {
                self.compact(key, entry);
            }
        }
    }

    fn compact(&self, key: u64, entry: &mut ViewSlots) {
        entry.slots.sort_unstable();
        entry.slots.dedup();
        if crate::live::on(crate::live::Id::Core2ViewKeys) {
            // A slot that moves right now is noted once more, behind this lock.
            entry.slots.retain(|&g| self.keys.get(g as usize).is_some_and(|k| k.load(Ordering::Relaxed) == key));
            entry.compacted = entry.slots.len() as u32;
            return;
        }
        entry.slots.retain(|&g| {
            self.read(g, |state| state.image.as_ref().is_some_and(|image| image.key() == key)).unwrap_or(false)
        });
        entry.compacted = entry.slots.len() as u32;
    }

    /// Whether a slot holds `view` now.
    pub(super) fn any_of(&self, view: &I) -> bool {
        if self.marks {
            let mut any = false;
            self.marked(view, |_| {
                any = true;
                false
            });
            return any;
        }
        let key = view.key();
        self.list(key).get(&key).is_some_and(|entry| entry.live > 0)
    }

    /// The global slots that hold `view` now, in slot order.
    pub(super) fn slots_of(&self, view: &I) -> Vec<u32> {
        if self.marks {
            let mut slots = Vec::new();
            self.marked(view, |g| {
                slots.push(g);
                true
            });
            return slots;
        }
        let key = view.key();
        let mut views = self.list(key);
        let Some(entry) = views.get_mut(&key) else { return Vec::new() };
        self.compact(key, entry);
        entry.slots.clone()
    }

    /// Forgets slot `g` (its heap went away); returns the buffer and texel
    /// view it held. The written bindings stay, as before.
    pub(super) fn clear(&self, g: u32) -> (Option<B>, Option<T>) {
        let Some(mut slot) = self.existing(g) else { return (None, None) };
        let state = slot.state();
        let taken = (state.set_buffer(None), state.texel.take());
        let moved = self.put_image(&mut slot, g, None);
        drop(slot);
        self.moved(g, moved);
        taken
    }

    /// Every slot there is a page for, in slot order.
    pub(super) fn for_each(&self, mut f: impl FnMut(u32, &SlotState<I, B, T>)) {
        for (index, page) in self.pages.iter().enumerate() {
            let Some(page) = page.get() else { continue };
            let page = page.lock().unwrap_or_else(|e| e.into_inner());
            for (at, state) in page.states.iter().enumerate() {
                f((index * SLOT_PAGE + at) as u32, state);
            }
        }
    }
}

/// What a writer of the set still has to send ([`Bindless::send`]), before it
/// lets go of the slots it wrote, and what it has to hand to the queue
/// ([`Bindless::hand_over`]), before it lets go of the tables.
#[derive(Default)]
pub(super) struct Writes {
    /// Image and sampler writes: (binding, slot, info).
    images: Vec<(u32, u32, vk::DescriptorImageInfo)>,
    /// Texel buffer view writes: (binding, slot, view).
    texels: Vec<(u32, u32, vk::BufferView)>,
    /// Buffers in set 1 (`buffer_views`), by slot; None stands for nothing.
    buffers: Vec<(u32, Option<vk::DescriptorBufferInfo>)>,
    /// Reusable scratch slices for coalesced `vkUpdateDescriptorSets` (`BINDLESS_SEND_COALESCE`).
    buf_infos: Vec<vk::DescriptorBufferInfo>,
    img_infos: Vec<vk::DescriptorImageInfo>,
    texel_infos: Vec<vk::BufferView>,
    /// Objects replaced.
    retired: Vec<Keep>,
    /// For who sends before the slots are let go of: the pages of the records
    /// are marked one at a time, and not record by record.
    pub(super) in_a_row: bool,
    /// The page that is still to be marked.
    page: Option<u64>,
    /// Image views go into slots the short way ([`Bindless::write_image`]),
    /// and out of them ([`Bindless::make_light`]).
    pub(super) short_images: bool,
    /// Slots that became light and that went back, for [`light::counts`].
    tally: [u64; 2],
}

impl Writes {
    /// Keeps `object` alive until the batches that may read it retire.
    pub(super) fn retire(&mut self, object: Keep) {
        self.retired.push(object);
    }

    fn is_empty(&self) -> bool {
        self.images.is_empty() && self.texels.is_empty() && self.buffers.is_empty() && self.retired.is_empty() && self.page.is_none()
    }
}

/// The second storage views of slots that shaders use 64-bit atomics on.
#[derive(Default)]
struct Atomic64 {
    slots: super::descriptors::FastMap<u32, (u32, Arc<View>, Arc<OwnedImageView>)>,
    /// The place of a picture and the slots on it. The title writes the same
    /// few pictures into new slots every frame: a place for each slot filled
    /// all 256, and a shader without a place writes nothing.
    shared: HashMap<Atomic64Key, (u32, Arc<OwnedImageView>, u32)>,
    free: Vec<u32>,
    installed: HashMap<u32, Arc<OwnedImageView>>,
}

/// Image, kind of view, first mip, mips, first layer, layers.
type Atomic64Key = (vk::Image, vk::ImageViewType, [u32; 4]);

fn atomic64_key(view: &View, image: &crate::image::Image) -> Atomic64Key {
    let r = view.spec.range;
    (image.image, view.spec.kind, [r.base_mip_level, r.level_count, r.base_array_layer, r.layer_count])
}

impl Atomic64 {
    /// One more slot on the place of `key`, if it has one.
    fn join(&mut self, key: &Atomic64Key) -> Option<(u32, Arc<OwnedImageView>)> {
        let (alias, native, users) = self.shared.get_mut(key)?;
        *users += 1;
        Some((*alias, native.clone()))
    }

    /// One slot less. True: that was the last, the place is free.
    fn leave(&mut self, key: &Atomic64Key) -> bool {
        let Some((_, _, users)) = self.shared.get_mut(key) else { return true };
        *users -= 1;
        if *users == 0 { self.shared.remove(key); true } else { false }
    }
}

/// Buffer views made for typed slots, since the start.
pub(super) static TEXEL_VIEWS_MADE: AtomicU64 = AtomicU64::new(0);

#[derive(Default)]
struct TexelViews {
    known: BTreeMap<(vk::Buffer, u64, u64, vk::Format), Weak<OwnedBufferView>>,
    cursor: Option<(vk::Buffer, u64, u64, vk::Format)>,
}

/// Of a pair of bindings, the one for what the shaders write.
fn writes_index(binding: u32) -> usize {
    usize::from(matches!(binding, BINDING_STORAGE | BINDING_TEXEL_STORAGE))
}

/// State the queue shares with the set: what retires at the next batch,
/// and the record pages it copies to the card first.
#[derive(Default)]
pub(super) struct SharedState {
    pub(super) retired: Vec<Keep>,
    /// Staging (host) and device copies of the records, once the set exists.
    pub(super) records: Option<(vk::Buffer, vk::Buffer)>,
    /// One bit per 4 KiB page of staging records written since the last batch.
    pub(super) dirty: DirtyPages,
    /// GPU usage bitset (device-local, host-visible readback, byte size).
    pub(super) usage: Option<(Arc<Buffer>, Arc<Buffer>, u64)>,
    /// The set that has the usage bitset at `BINDING_USAGE`.
    pub(super) usage_set: vk::DescriptorSet,
    /// Whether `usage_gpu` has been zero-initialized on the GPU yet.
    pub(super) usage_cleared: bool,
    /// Host address of the staging records.
    pub(super) records_host: usize,
    /// The recording batch's private snapshot arena: (buffer, host address, capacity, used).
    pub(super) arena: Option<(vk::Buffer, usize, u64, u64)>,
    /// A copy this batch read the shared staging directly (no arena room).
    pub(super) shared_copy: bool,
    /// Largest snapshot one batch needed, sizes the slot arenas.
    pub(super) arena_need: u64,
}

pub(super) type Shared = Arc<Mutex<SharedState>>;

const PAGE: u64 = 4096;

/// Extra space after the shader-visible records. The final two words publish
/// the device address of the read-only zero bytes at the start of this page.
pub(crate) fn read_guard_bytes() -> u64 {
    // Title memory publishes its directory and fault addresses in this page
    // too, so it needs the page even when the shaders are not lean.
    // The second translation reads out-of-range words from it.
    if crate::spirv::lean_compute()
        || crate::title_memory::enabled()
        || !matches!(v2_programs(), V2::None)
        || super::shadow_bound::any_enabled()
    {
        PAGE
    } else {
        0
    }
}

pub(crate) fn initialize_read_guard(records: &Buffer, destination: &Buffer) -> Result<()> {
    let extra = read_guard_bytes();
    if extra == 0 {
        return Ok(());
    }
    anyhow::ensure!(records.size == destination.size && records.size >= extra);
    let offset = (records.size - extra) as usize;
    let address = destination.address + offset as u64;
    let mapped = records.mapping().context("bindless read guard unmapped")?;
    unsafe {
        let page = mapped.as_ptr().cast::<u8>().add(offset);
        page.write_bytes(0, extra as usize);
        page.add(extra as usize - 8).cast::<u64>().write_unaligned(address.to_le());
    }
    Ok(())
}

impl SharedState {
    /// Restore host descriptor writes if command recording was abandoned.
    pub(super) fn restore_dirty(&mut self, regions: &[vk::BufferCopy], reset_usage: bool) {
        for region in regions {
            for page in region.src_offset / PAGE..(region.src_offset + region.size) / PAGE {
                self.dirty.mark(page);
            }
        }
        if reset_usage {
            self.usage_cleared = false;
        }
    }

    /// Copy regions of the dirty record pages (merged runs); clears them.
    pub(super) fn take_dirty(&mut self) -> Vec<vk::BufferCopy> {
        let mut regions: Vec<vk::BufferCopy> = Vec::new();
        for (i, word) in self.dirty.0.iter().enumerate() {
            if word.load(Ordering::Relaxed) == 0 {
                continue;
            }
            let mut bits = word.swap(0, Ordering::Acquire);
            while bits != 0 {
                let page = (i * 64 + bits.trailing_zeros() as usize) as u64;
                bits &= bits - 1;
                match regions.last_mut() {
                    Some(r) if r.src_offset + r.size == page * PAGE => r.size += PAGE,
                    _ => regions.push(vk::BufferCopy { src_offset: page * PAGE, dst_offset: page * PAGE, size: PAGE }),
                }
            }
        }
        regions
    }

    /// Record the staging -> card copy of `regions`. With an arena the pages
    /// are snapshotted now, so later CPU descriptor writes cannot change what
    /// this batch copies and the queue needs no drain before them.
    pub(super) unsafe fn copy_records(&mut self, device: &ash::Device, cmd: vk::CommandBuffer, regions: &[vk::BufferCopy]) {
        let Some((staging, card)) = self.records else { return };
        if regions.is_empty() {
            return;
        }
        let total: u64 = regions.iter().map(|r| r.size).sum();
        if let Some((arena, base, capacity, used)) = self.arena.as_mut() {
            self.arena_need = self.arena_need.max(*used + total);
            // Without the drain an earlier in-flight batch may still read the card records.
            let war = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
            unsafe { device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&war)) };
            if *used + total <= *capacity {
                let mut packed = Vec::with_capacity(regions.len());
                for r in regions {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            (self.records_host + r.src_offset as usize) as *const u8,
                            (*base + *used as usize) as *mut u8,
                            r.size as usize,
                        );
                    }
                    packed.push(vk::BufferCopy { src_offset: *used, dst_offset: r.dst_offset, size: r.size });
                    *used += r.size;
                }
                unsafe { device.cmd_copy_buffer(cmd, *arena, card, &packed) };
                return;
            }
        }
        self.shared_copy = true;
        unsafe { device.cmd_copy_buffer(cmd, staging, card, regions) };
    }
}

thread_local! {
    /// Set on parallel lane recorder threads so `flush_dirty_records` is deferred
    /// to the single `submit_loop` preamble in strict submission order.
    static DEFER_RECORD_FLUSH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(super) struct ScopedDeferRecordFlush(bool);

impl ScopedDeferRecordFlush {
    pub(super) fn enter() -> Self {
        Self(DEFER_RECORD_FLUSH.with(|c| c.replace(true)))
    }
}

impl Drop for ScopedDeferRecordFlush {
    fn drop(&mut self) {
        DEFER_RECORD_FLUSH.with(|c| c.set(self.0));
    }
}

pub(super) struct Bindless {
    gpu: Arc<Gpu>,
    pub(super) set_layout: vk::DescriptorSetLayout,
    pub(super) layout: vk::PipelineLayout,
    pub(super) noop_compute: vk::Pipeline,
    pool: vk::DescriptorPool,
    pub(super) set: vk::DescriptorSet,
    /// The buffers of the records again, as descriptors.
    buffer_set: Option<vk::DescriptorSet>,
    /// By view slot ([`light`]).
    light: light::Slots,
    /// Records as the CPU writes them, and the copy shaders read (VRAM).
    records: Buffer,
    _records_gpu: Buffer,
    /// Zeroed guard buffer backing empty/null buffer records so PhysicalStorageBuffer
    /// loads never dereference GPU VA 0x0.
    _null_buffer: Buffer,
    _bound_log: Option<Arc<Buffer>>,
    pub(super) null_address: u64,
    /// Dedicated device-local write sink backing invalid/unregistered UAVs so
    /// stray GPU writes cannot corrupt title CPU memory or poison `_null_buffer`.
    _null_write_buffer: Buffer,
    pub(super) null_write_address: u64,
    pub(super) push_bytes: u32,
    capacity: [u32; 2],
    next: [u32; 2],
    free: [Vec<(u32, u32)>; 2],
    deferred_free: Arc<Mutex<DeferredFree>>,
    /// Heap start -> (first global slot, kind, count).
    bases: BTreeMap<u64, (u32, u32, u32)>,
    /// Image view, buffer, texel view, title range and written bindings of
    /// every global view slot, and the slots bound to each image view.
    slots: SlotTable<Arc<View>, Arc<Buffer>, Arc<OwnedBufferView>, Arc<OwnedImageView>>,
    atomic64: Mutex<Atomic64>,
    /// The record pages written (shared with the queue, lock free).
    dirty: DirtyPages,
    installed_samplers: Mutex<HashMap<u32, Arc<super::descriptors::Sampler>>>,
    texel_views: Mutex<TexelViews>,
    /// What buffers of a format can do, for the formats of core Vulkan.
    buffer_features: [OnceLock<vk::FormatFeatureFlags>; 185],
    /// Of whoever has the tables to itself; sent at `flush`.
    own: Writes,
    /// The constant samplers written, in list order.
    constants: Vec<super::descriptors::Sampler>,
    pub(super) shared: Shared,
}

pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_NATIVE").is_none_or(|v| v != "0"))
}

/// Sync volatile descriptor records before GPU execution and back empty/null
/// buffer slots with a valid zeroed guard buffer so `PhysicalStorageBuffer`
/// loads never fault on GPU VA `0x0` or stale retired addresses.
/// Set `OLDWOLF_SAFE_RECORDS=0` to revert to the legacy path.
pub(super) fn safe_records_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_SAFE_RECORDS").is_none_or(|v| v != "0"))
}

fn binding_fix(name: &str) -> bool {
    std::env::var_os(name)
        .or_else(|| std::env::var_os("OLDWOLF_STRICT_BINDINGS"))
        .is_none_or(|value| value != "0")
}

pub(super) fn keep_root_buffers() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| binding_fix("OLDWOLF_KEEP_ROOT_BUFFERS"))
}

pub(super) fn handle_stale_records() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| binding_fix("OLDWOLF_HANDLE_STALE_RECORDS"))
}

pub(crate) fn save_live_pipeline_cache() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("OLDWOLF_SAVE_LIVE_PIPELINE_CACHE").is_none_or(|v| v != "0"))
}

const NULL_GUARD_BYTES: u64 = 64 * 1024;

/// Copy any dirty staging record pages to `records_gpu` before shader execution.
/// No-op when `shared.dirty` is already clean or when deferred to the submitter.
pub(super) unsafe fn flush_dirty_records(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    shared: &Shared,
    dst_stage: vk::PipelineStageFlags2,
) {
    if DEFER_RECORD_FLUSH.with(std::cell::Cell::get) {
        return;
    }
    let card = {
        let mut s = shared.lock().unwrap_or_else(|e| e.into_inner());
        let regions = s.take_dirty();
        match s.records {
            Some((_, card)) if !regions.is_empty() => {
                unsafe { s.copy_records(device, cmd, &regions) };
                Some(card)
            }
            _ => None,
        }
    };
    if let Some(card) = card {
        unsafe {
            let barrier = [vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(dst_stage)
                .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(card)
                .offset(0)
                .size(vk::WHOLE_SIZE)];
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().buffer_memory_barriers(&barrier),
            );
        }
    }
}

/// Canonical bindless view count shared between offline `precompile` and
/// runtime `Bindless::new` so `vk::PipelineLayout` matches 100% in `vkpso`.
/// Another count means that every ready pipeline is built anew.
pub(crate) const CANONICAL_VIEWS: u32 = 1_662_976;

/// Creates the shared bindless `DescriptorSetLayout` and `PipelineLayout`.
/// Returns `(set_layout, layout, views, samplers, push_bytes)`.
pub(crate) fn create_layout(gpu: &Gpu, views: u32) -> Result<(vk::DescriptorSetLayout, vk::PipelineLayout, u32, u32, u32)> {
    let mut p12 = vk::PhysicalDeviceVulkan12Properties::default();
    let mut query = vk::PhysicalDeviceProperties2::default().push_next(&mut p12);
    unsafe { gpu.instance.get_physical_device_properties2(gpu.physical, &mut query) };
    let views = views
        .next_multiple_of(128)
        .min(p12.max_per_stage_descriptor_update_after_bind_sampled_images)
        .min(p12.max_per_stage_descriptor_update_after_bind_storage_images)
        .min(p12.max_descriptor_set_update_after_bind_sampled_images)
        .min(p12.max_descriptor_set_update_after_bind_storage_images);
    let samplers = SAMPLER_SLOTS
        .min(p12.max_per_stage_descriptor_update_after_bind_samplers)
        .min(p12.max_descriptor_set_update_after_bind_samplers);
    anyhow::ensure!(views >= 4096 && samplers == SAMPLER_SLOTS, "bindless limits too small: views={views} samplers={samplers}");
    let stage = vk::ShaderStageFlags::ALL;
    let bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(BINDING_RECORDS)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(stage),
        vk::DescriptorSetLayoutBinding::default()
            .binding(BINDING_SAMPLED)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(views)
            .stage_flags(stage),
        vk::DescriptorSetLayoutBinding::default()
            .binding(BINDING_STORAGE)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(views)
            .stage_flags(stage),
        vk::DescriptorSetLayoutBinding::default()
            .binding(BINDING_SAMPLERS)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .descriptor_count(samplers)
            .stage_flags(stage),
        vk::DescriptorSetLayoutBinding::default()
            .binding(BINDING_TEXEL_SAMPLED)
            .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
            .descriptor_count(views)
            .stage_flags(stage),
        vk::DescriptorSetLayoutBinding::default()
            .binding(BINDING_TEXEL_STORAGE)
            .descriptor_type(vk::DescriptorType::STORAGE_TEXEL_BUFFER)
            .descriptor_count(views)
            .stage_flags(stage),
        vk::DescriptorSetLayoutBinding::default()
            .binding(BINDING_USAGE)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(stage),
    ];
    use vk::DescriptorBindingFlags as F;
    let late = F::UPDATE_AFTER_BIND | F::PARTIALLY_BOUND | F::UPDATE_UNUSED_WHILE_PENDING;
    let flags = [F::empty(), late, late, late, late, late, F::empty()];
    let mut binding_flags = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
    let device = &gpu.device;
    let push_bytes = gpu.properties.limits.max_push_constants_size.min(128);
    unsafe {
        let set_layout = device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default()
                .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                .bindings(&bindings)
                .push_next(&mut binding_flags),
            None,
        )?;
        let ranges = [vk::PushConstantRange::default().stage_flags(stage).size(push_bytes)];
        let layout = device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(std::slice::from_ref(&set_layout))
                .push_constant_ranges(&ranges),
            None,
        )?;
        gpu.buffer_views.note_layout(layout, set_layout, push_bytes, views);
        Ok((set_layout, layout, views, samplers, push_bytes))
    }
}

impl Bindless {
    /// A set for `views` view descriptors (the title's shader-visible heap
    /// and headroom), within the device limits.
    pub(super) fn new(gpu: &Arc<Gpu>, shared: Shared, views: u32) -> Result<Self> {
        let (set_layout, layout, views, samplers, push_bytes) = create_layout(gpu, views)?;
        let device = &gpu.device;
        unsafe {
            let sizes = [
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 2 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: views },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: views },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLER, descriptor_count: samplers },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::UNIFORM_TEXEL_BUFFER, descriptor_count: views },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_TEXEL_BUFFER, descriptor_count: views },
            ];
            let pool = device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
                    .max_sets(1)
                    .pool_sizes(&sizes),
                None,
            )?;
            let set = device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(std::slice::from_ref(&set_layout)),
            )?[0];
            let null_buffer = Buffer::new(gpu, NULL_GUARD_BYTES, Placement::Mapped)?;
            null_buffer
                .mapping()
                .context("null guard buffer unmapped")?
                .as_ptr()
                .cast::<u8>()
                .write_bytes(0, NULL_GUARD_BYTES as usize);
            let null_address = if safe_records_on() || super::binding_validate::skip_invalid_bindings() {
                null_buffer.address
            } else { 0 };
            let null_write_buffer = Buffer::new(gpu, NULL_GUARD_BYTES, Placement::Local)?;
            let null_write_address = if safe_records_on() || super::binding_validate::skip_invalid_bindings() || super::binding_validate::guard_gpu_writes() {
                null_write_buffer.address
            } else {
                0
            };
            let bytes = u64::from(views) * 32 + read_guard_bytes();
            let records = Buffer::new(gpu, bytes, Placement::Mapped)?;
            let mapped = records
                .mapping()
                .context("bindless records unmapped")?
                .as_ptr();
            if null_address != 0 {
                let words = mapped.cast::<u32>();
                let lo = null_address as u32;
                let hi = (null_address >> 32) as u32;
                for g in 0..views as usize {
                    let at = words.add(g * 8);
                    at.write(lo);
                    at.add(1).write(hi);
                    at.add(2).write(0);
                    at.add(3).write(0);
                    at.add(4).write(0);
                    at.add(5).write(0);
                    at.add(6).write(0);
                    at.add(7).write(0);
                }
            } else {
                mapped.cast::<u8>().write_bytes(0, bytes as usize);
            }
            let records_gpu = Buffer::new(gpu, bytes, Placement::Local)?;
            initialize_read_guard(&records, &records_gpu)?;
            crate::title_memory::publish(gpu, &records)?;
            let bound_log = super::shadow_bound::publish_log_buffer(gpu, &records)?;
            // 1 bit per global view slot (aligned to 8 bytes for u64 CPU scans).
            let usage_bytes = (u64::from(views.div_ceil(32)) * 4).next_multiple_of(8);
            let usage_gpu = Arc::new(Buffer::new(gpu, usage_bytes, Placement::Local)?);
            let usage_readback = Arc::new(Buffer::new(gpu, usage_bytes, Placement::Mapped)?);
            usage_readback
                .mapping()
                .context("usage readback unmapped")?
                .as_ptr()
                .cast::<u8>()
                .write_bytes(0, usage_bytes as usize);
            {
                let mut s = shared.lock().unwrap_or_else(|e| e.into_inner());
                s.records = Some((records.handle, records_gpu.handle));
                s.records_host = mapped.addr();
                s.usage = Some((usage_gpu.clone(), usage_readback, usage_bytes));
                s.usage_set = set;
                s.usage_cleared = false;
                // Everything once: the device copy starts undefined.
                let mut words = vec![u64::MAX; (bytes / PAGE).div_ceil(64) as usize];
                let pages = bytes / PAGE;
                if pages % 64 != 0 {
                    *words.last_mut().unwrap() = (1u64 << (pages % 64)) - 1;
                }
                s.dirty = DirtyPages::new(words);
            }
            let dirty = shared.lock().unwrap_or_else(|e| e.into_inner()).dirty.clone();
            let rec_info = [vk::DescriptorBufferInfo::default().buffer(records_gpu.handle).range(vk::WHOLE_SIZE)];
            let use_info = [vk::DescriptorBufferInfo::default().buffer(usage_gpu.handle).range(usage_bytes)];
            device.update_descriptor_sets(
                &[
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(BINDING_RECORDS)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&rec_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(BINDING_USAGE)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&use_info),
                ],
                &[],
            );
            println!("oldwolf bindless | views={views} samplers={samplers} push-bytes={push_bytes} usage-kib={}", usage_bytes >> 10);
            let noop_compute = if crate::pipeline_cache::fast_pso_mode()
                == crate::pipeline_cache::FastPsoMode::Noop
            {
                create_noop_compute_pipeline(gpu, layout).unwrap_or(vk::Pipeline::null())
            } else {
                vk::Pipeline::null()
            };
            let buffer_set = gpu.buffer_views.make_set(gpu, layout)?;
            let atomic64_expanded = pic_atomic64_slots();
            let (view_capacity, atomic64_start, view_guard_start) =
                view_slot_layout(views, gpu.image_atomic64, atomic64_expanded);
            let sampler_capacity = sampler_heap_capacity(samplers);
            if atomic64_expanded {
                eprintln!(
                    "oldwolf pic atomic64_slots | reserved={} views={views} guard_start={view_guard_start}",
                    view_guard_start - atomic64_start
                );
            }
            Ok(Self {
                gpu: gpu.clone(),
                set_layout,
                layout,
                noop_compute,
                pool,
                set,
                buffer_set,
                light: light::Slots::new(views),
                records,
                _records_gpu: records_gpu,
                _null_buffer: null_buffer,
                _bound_log: bound_log,
                null_address,
                _null_write_buffer: null_write_buffer,
                null_write_address,
                push_bytes,
                capacity: [view_capacity, sampler_capacity],
                next: [0; 2],
                free: [Vec::new(), Vec::new()],
                deferred_free: Arc::new(Mutex::new(DeferredFree::default())),
                bases: BTreeMap::new(),
                slots: SlotTable::new(views),
                atomic64: Mutex::new(Atomic64 {
                    free: (atomic64_start..view_guard_start).rev().collect(),
                    ..Default::default()
                }),
                dirty,
                installed_samplers: Mutex::default(),
                texel_views: Mutex::default(),
                buffer_features: [const { OnceLock::new() }; 185],
                own: Writes::default(),
                constants: Vec::new(),
                shared,
            })
        }
    }

    /// A shader-visible heap's global range (`kind` 0 views, 1 samplers).
    pub(super) fn register(&mut self, start: u64, kind: u32, count: u32) {
        let k = kind as usize;
        {
            let mut deferred = self.deferred_free.lock().unwrap_or_else(|e| e.into_inner());
            if !deferred.heap_ranges[k].is_empty() {
                self.free[k].append(&mut deferred.heap_ranges[k]);
            }
        }
        let found = self.free[k].iter().position(|&(_, n)| n >= count);
        let base = if let Some(i) = found {
            let (base, n) = self.free[k][i];
            if n == count {
                self.free[k].swap_remove(i);
            } else {
                self.free[k][i] = (base + count, n - count);
            }
            base
        } else if self.capacity[k] - self.next[k] >= count {
            self.next[k] += count;
            self.next[k] - count
        } else {
            eprintln!("oldwolf bindless full | kind={kind} count={count} used={}", self.next[k]);
            return;
        };
        self.bases.insert(start, (base, kind, count));
    }

    pub(super) fn unregister(&mut self, start: u64, count: u32) {
        if let Some((base, kind, _)) = self.bases.remove(&start) {
            if kind == 0 {
                let null_words = [self.null_address as u32, (self.null_address >> 32) as u32, 0, 0];
                let clear_records = self.null_address != 0;
                let mut out = std::mem::take(&mut self.own);
                for g in base..base + count {
                    self.unlight(g);
                    if clear_records {
                        self.record(&mut out, g, null_words, 0);
                    }
                    if let Some(mut slot) = self.slots.existing(g) {
                        Self::clear_described(&mut out, &mut slot, g);
                        self.clear_atomic64(&mut out, &mut slot, g);
                        self.clear_replaced_views(&mut out, &mut slot, g, 0, "unregister");
                    }
                    crate::fault::descriptor::<vk::Buffer>(BINDING_RECORDS, g, None);
                }
                for g in base..base + count {
                    let (buffer, texel) = self.slots.clear(g);
                    out.retired.extend(buffer.map(Keep::Buffer));
                    out.retired.extend(texel.map(Keep::BufferView));
                }
                self.own = out;
            }
            self.own.retire(Keep::HeapRange(RetiredHeapRange {
                pool: self.deferred_free.clone(),
                kind: kind as usize,
                base,
                count,
            }));
            self.publish_retired();
        }
    }

    /// The first global slot of the heap at `start`.
    pub(super) fn base(&self, start: u64) -> Option<u32> {
        self.bases.get(&start).map(|&(base, _, _)| base)
    }

    /// Global slot of descriptor handle `at` (heap `start`, `stride` bytes).
    pub(super) fn global(&self, start: u64, at: u64, stride: u64) -> Option<u32> {
        let &(base, _, count) = self.bases.get(&start)?;
        let offset = at.checked_sub(start)?;
        let index = offset / stride;
        (offset.is_multiple_of(stride) && index < u64::from(count))
            .then(|| base + index as u32)
    }

    /// Reverse-map a global view slot `g` back to its title descriptor handle.
    pub(super) fn handle_of(&self, g: u32) -> Option<u64> {
        for (&start, &(base, kind, count)) in &self.bases {
            if kind == 0 && g >= base && g < base + count {
                return Some(start + u64::from(g - base) * 32);
            }
        }
        None
    }

    pub(super) fn has_texel_view(&self, slot: u32) -> bool {
        self.slots.has_texel(slot)
    }

    pub(super) fn matches_buffer_record(
        &self,
        slot: u32,
        backing: &Arc<Buffer>,
        offset: u64,
        size: u64,
        stride: u32,
        dxgi_fmt: u32,
    ) -> bool {
        if !self.slots.buffer_is(slot, |cached| Arc::ptr_eq(cached, backing)) {
            return false;
        }
        let address = backing.address + offset;
        let expected = [address as u32, (address >> 32) as u32, size.min(u64::from(u32::MAX)) as u32, stride];
        let mapped = self.records.mapping().expect("bindless records").as_ptr().cast::<u32>();
        // The caller holds the descriptor lock and slot belongs to this set.
        let current = unsafe { mapped.add(slot as usize * 8).cast::<[u32; 4]>().read() };
        let current_kind = unsafe { mapped.add(slot as usize * 8 + 5).read() };
        current == expected && current_kind == crate::image::d16_numeric_kind(dxgi_fmt)
    }

    /// Unconditionally replaces the BDA buffer record at global slot `g` with
    /// a safe null buffer (`null_write_address` for writable UAVs, zeroed
    /// `null_address` for reads) and retires any retained buffer backing,
    /// leaving Vulkan image/texel descriptor handles untouched until replaced.
    pub(super) fn promote_copy_slot(&self, slot: u32) -> bool {
        self.slots.buffer_is(slot, |buffer| crate::copy_backing::promote(buffer.copy_id))
    }

    pub(super) fn copy_record_current(&self, slot: u32) -> bool {
        matches!(self.slots.range(slot), SlotRange::Copy { id, .. } if crate::copy_backing::current(id))
    }

    pub(super) fn copy_record_current_at_epoch(&self, slot: u32, prev_epoch: u64) -> bool {
        // One look at the page for both: the range is that of this buffer.
        let seen = self.slots.read(slot, |state| {
            let buffer = state.buffer.as_ref().filter(|_| !matches!(state.range, SlotRange::Copy { .. }));
            let alive = buffer.filter(|buffer| !buffer.is_dead());
            (state.range, alive.map(|buffer| buffer.copy_id == 0 && buffer.direct_guest.is_none()))
        });
        match seen {
            Some((SlotRange::Copy { id, .. }, _)) => crate::copy_backing::current(id),
            Some((SlotRange::Core { address, length, .. } | SlotRange::Direct { address, length, .. }, Some(_))) => {
                crate::guest::AddressLease::unchanged_since(address, length, prev_epoch)
            }
            // Owned Vulkan buffers (`copy_id == 0`, not guest-mapped) never move on XMem remaps.
            Some((SlotRange::None, Some(owned))) => owned,
            _ => false,
        }
    }

    /// Whether nobody has to hear of who reads slot `g`.
    pub(super) fn plain(&self, g: u32) -> bool {
        self.slots.range(g).plain()
    }

    pub(super) fn trace_copy_writer(&self, slot: u32) {
        if let SlotRange::Copy { id, offset, length, writable: true } = self.slots.range(slot)
            && let Some(address) = crate::copy_backing::cpu_address(id).and_then(|base| base.checked_add(offset))
        {
            crate::memory_trace::writer_slot("descriptor", slot as usize, address, length, id, "whole-view");
            crate::memory_trace::event("gpu-shader-descriptor-destination", address, length, id);
        }
    }

    pub(super) fn track_copy_slot(&self, slot: u32, may_write: bool, batch: &mut crate::copy_backing::Batch) {
        if let Some((address, size)) = self.light_view(slot).and_then(|view| view.memory()) {
            return batch.use_core(address, u64::from(size), false);
        }
        match self.slots.range(slot) {
            SlotRange::Copy { id, offset, length, writable } => batch.use_buffer(id, offset, length, may_write && writable),
            SlotRange::Direct { address, length, writable } => batch.use_arena(address, length, may_write && writable),
            SlotRange::Core { address, length, writable } => batch.use_core(address, length, may_write && writable),
            SlotRange::None => {}
        }
    }

    pub(super) fn clear_buffer_record(&self, out: &mut Writes, g: u32, writable: bool, writer: &'static str) {
        let addr = if writable && self.null_write_address != 0 {
            self.null_write_address
        } else {
            self.null_address
        };
        self.record(out, g, [addr as u32, (addr >> 32) as u32, 0, 0], 0);
        let Some(mut slot) = self.slots.at(g) else { return };
        let mut moved = None;
        if self.gpu.null_descriptors {
            self.clear_replaced_views(out, &mut slot, g, 0, writer);
            Self::keep_view(out, &mut slot, None);
            moved = self.slots.put_image(&mut slot, g, None);
        }
        Self::keep(out, &mut slot, g, None);
        drop(slot);
        self.slots.moved(g, moved);
    }

    pub(super) fn image_at(&self, g: u32) -> Option<Arc<View>> {
        self.slots.image(g)
    }

    /// Snapshot metadata of global slot `g` for `OLDWOLF_TRACE_TABLE_IMAGE`
    /// without draining or mutating state.
    pub(super) fn describe_slot_for_trace(
        &self,
        g: u32,
    ) -> Option<(u64, u64, String, String, bool, Option<Arc<Image>>)> {
        use ash::vk::Handle;
        self.slots.read(g, |state| {
            if let Some(view) = &state.image {
                let guest = view.resource.guest_address().unwrap_or(0);
                let img = view.resident_image();
                let (handle, fmt, size) = if let Some(i) = &img {
                    (
                        i.image.as_raw(),
                        format!("{:?}", i.format),
                        format!("{}x{}x{} placed={}", i.extent.width, i.extent.height, i.depth, view.placed.is_some()),
                    )
                } else {
                    (
                        view.handle().as_raw(),
                        format!("{:?}", view.spec_format()),
                        format!(
                            "{}x{}x{} placed={} nonresident",
                            view.resource.desc.width,
                            view.resource.desc.height,
                            view.resource.desc.depth_or_array_size,
                            view.placed.is_some()
                        ),
                    )
                };
                return Some((guest, handle, fmt, size, false, img));
            }
            if let Some(texel) = &state.texel {
                let guest = match state.range {
                    SlotRange::Direct { address, .. } | SlotRange::Core { address, .. } => address,
                    SlotRange::Copy { id, offset, .. } => {
                        crate::copy_backing::cpu_address(id).map_or(0, |base| base.saturating_add(offset))
                    }
                    SlotRange::None => 0,
                };
                return Some((
                    guest,
                    texel.buffer.handle.as_raw(),
                    format!("{:?}", texel.format),
                    format!("bytes={} off={:#x} view={:#x}", texel.size, texel.offset, texel.handle.as_raw()),
                    true,
                    None,
                ));
            }
            if let Some(buf) = &state.buffer {
                let (guest, len) = match state.range {
                    SlotRange::Direct { address, length, .. } | SlotRange::Core { address, length, .. } => (address, length),
                    SlotRange::Copy { id, offset, length, .. } => (
                        crate::copy_backing::cpu_address(id).map_or(0, |base| base.saturating_add(offset)),
                        length,
                    ),
                    SlotRange::None => (0, buf.size),
                };
                return Some((
                    guest,
                    buf.handle.as_raw(),
                    "buffer".to_owned(),
                    format!("bytes={len}"),
                    true,
                    None,
                ));
            }
            None
        })?
    }

    /// What shaders read at `g`, but for the second view of an image.
    pub(super) fn words_at(&self, g: u32) -> [u32; 5] {
        let mapped = self.records.mapping().expect("bindless records").as_ptr().cast::<u32>();
        [0, 1, 2, 3, 5].map(|word| unsafe { mapped.add(g as usize * 8 + word).read_volatile() })
    }

    pub(super) fn capture_slots(&self) -> u32 { ((self.records.size - read_guard_bytes()) / 32) as u32 }

    pub(super) fn capture_texel(&self, slot: u32) -> Option<(Arc<Buffer>, u64, u64, vk::Format)> {
        self.slots.read(slot, |state| {
            let v = state.texel.as_ref()?;
            (state.written & (1 << BINDING_TEXEL_SAMPLED) != 0)
                .then(|| (v.buffer.clone(), v.offset, v.size, v.format))
        }).flatten()
    }

    pub(super) fn capture_sampler(&self, device: &super::Device, tables: &super::descriptors::Tables, slot: u32) -> Option<[u32; 11]> {
        let words = if slot >= CONSTANT_BASE {
            let index = (slot - CONSTANT_BASE) as usize;
            self.constants.get(index)?;
            constant_desc(*constants().list.get(index)?)
        } else {
            let sampler = self.installed_samplers.lock().unwrap_or_else(|e| e.into_inner())
                .get(&slot).cloned().or_else(|| tables.capture_sampler(slot))?;
            tables.sampler_words(&sampler)?
        };
        super::descriptors::capture_sampler_info(device, &words)
    }

    pub(super) fn ray_records(&self) -> &Buffer {
        &self._records_gpu
    }

    pub(super) fn ray_buffer(&self, g: u32) -> Option<(Arc<Buffer>, bool, bool)> {
        self.slots.read(g, |state| {
            Some((state.buffer.clone()?, state.described, state.texel.is_some()))
        }).flatten()
    }

    /// Reads the 4 GPU descriptor record words `[bda_lo, bda_hi, size, stride]` at global slot `g`.
    pub(super) fn read_record_words(&self, g: u32) -> Option<[u32; 4]> {
        let byte_off = (g as usize).checked_mul(32)?;
        if byte_off.checked_add(16)? > self.records.size as usize {
            return None;
        }
        let mapped = self.records.mapping()?.as_ptr().cast::<u32>();
        Some([0, 1, 2, 3].map(|w| unsafe { mapped.add(g as usize * 8 + w).read_volatile() }))
    }

    #[cfg(test)]
    pub(super) fn slots_with(&self, view: &Arc<View>) -> Vec<u32> {
        self.slots.slots_of(view)
    }

    #[cfg(test)]
    pub(super) fn buffer_view_cache_len(&self) -> usize {
        self.texel_views.lock().unwrap().known.len()
    }

    /// Queue descriptor updates for every global sampled-image slot bound to `view`.
    pub(super) fn rebind_view(&mut self, view: &Arc<View>) {
        let slots = self.slots.slots_of(view);
        if slots.is_empty() {
            return;
        }
        let info = vk::DescriptorImageInfo::default()
            .image_view(view.handle())
            .image_layout(vk::ImageLayout::GENERAL);
        let binding = if view.writable { BINDING_STORAGE } else { BINDING_SAMPLED };
        let mut out = std::mem::take(&mut self.own);
        for g in slots {
            if let Some(mut slot) = self.slots.at(g) {
                self.queue_image(&mut out, &mut slot, binding, g, view, info, "rebind_view");
            }
        }
        self.own = out;
    }

    pub(super) fn retire_image_view(&self, retired: Arc<super::descriptors::OwnedImageView>) {
        self.shared.lock().unwrap_or_else(|e| e.into_inner()).retired.push(Keep::ImageView(retired));
    }

    /// Unbinds all bindless descriptor references to `views`.
    /// When `drop_retired_now` is true (GPU idle AND no recording/unsubmitted
    /// command lists exist), retired views/images are destroyed immediately.
    /// Otherwise they stay in `self.shared.retired` until all open recording
    /// tickets and submitted batches finish on the GPU.
    pub(super) fn unbind_views_idle(
        &mut self,
        views: &[Arc<View>],
        extra_keep: Vec<Keep>,
        drop_retired_now: bool,
    ) {
        if views.is_empty() && extra_keep.is_empty() {
            return;
        }
        let mut out = std::mem::take(&mut self.own);
        for view in views {
            let slots = self.slots.slots_of(view);
            for g in slots {
                self.unlight(g);
                if let Some(mut slot) = self.slots.existing(g) {
                    self.clear_atomic64(&mut out, &mut slot, g);
                    self.clear_replaced_views(&mut out, &mut slot, g, 0, "live_rescale_reclaim");
                    // Ensure installed views are dropped even if null_descriptors is off.
                    for installed in &mut slot.installed().images {
                        if let Some(prev) = installed.take() {
                            out.retired.push(Keep::InstalledImage(prev));
                        }
                    }
                }
                let (buffer, texel) = self.slots.clear(g);
                out.retired.extend(buffer.map(Keep::Buffer));
                out.retired.extend(texel.map(Keep::BufferView));
            }
            if let Some(old_ov) = view.demote_to_placeholder() {
                out.retired.push(Keep::ImageView(old_ov));
            }
        }
        out.retired.extend(extra_keep);
        self.own = out;
        self.flush();
        if drop_retired_now {
            // Safe ONLY when GPU queues are idle AND no recorders/lanes hold open tickets.
            self.shared.lock().unwrap_or_else(|e| e.into_inner()).retired.clear();
        }
    }

    fn atomic64(&self) -> MutexGuard<'_, Atomic64> {
        self.atomic64.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn clear_atomic64(&self, out: &mut Writes, slot: &mut Held<'_>, g: u32) {
        if !std::mem::take(&mut slot.state().atomic64) {
            return;
        }
        let mut atomic64 = self.atomic64();
        let Some((alias, shown, view)) = atomic64.slots.remove(&g) else { return };
        if !atomic64.leave(&atomic64_key(&shown, &view.image)) {
            drop(atomic64);
            return self.record_atomic64(out, g, 0);
        }
        out.retire(Keep::Atomic64Alias(RetiredAtomic64Alias { pool: self.deferred_free.clone(), alias }));
        if crate::fault::strict_lifetime() && self.gpu.null_descriptors {
            out.images.push((BINDING_STORAGE, alias, vk::DescriptorImageInfo::default().image_layout(vk::ImageLayout::GENERAL)));
            out.retired.extend(atomic64.installed.remove(&alias).map(Keep::ImageView));
            crate::fault::descriptor::<vk::Image>(BINDING_STORAGE, alias, None);
        }
        out.retire(Keep::ImageView(view));
        self.record_atomic64(out, g, 0);
    }

    fn bind_atomic64(&self, out: &mut Writes, slot: &mut Held<'_>, g: u32, value: &Slot) {
        if !self.gpu.image_atomic64 { return; }
        let Slot::Image(view) = value else { return self.clear_atomic64(out, slot, g) };
        let Some(image) = view.atomic64_image() else { return self.clear_atomic64(out, slot, g) };
        if self.atomic64().slots.get(&g).is_some_and(|(_, previous, alias)| {
            Arc::ptr_eq(previous, view) && Arc::ptr_eq(&alias.image, &image)
        }) {
            return;
        }
        self.clear_atomic64(out, slot, g);
        let mut atomic64 = self.atomic64();
        let key = atomic64_key(view, &image);
        if let Some((alias, native)) = atomic64.join(&key) {
            atomic64.slots.insert(g, (alias, view.clone(), native));
            slot.state().atomic64 = true;
            return self.record_atomic64(out, g, alias + 1);
        }
        if atomic64.free.is_empty() {
            let mut deferred = self.deferred_free.lock().unwrap_or_else(|e| e.into_inner());
            atomic64.free.append(&mut deferred.atomic64);
        }
        let Some(alias) = atomic64.free.pop() else {
            note("R64_UINT atomic view slots full", format_args!("slot={g}"));
            return;
        };
        match view.atomic64_view(image) {
            Ok(native) => {
                let info = vk::DescriptorImageInfo::default()
                    .image_view(native.handle).image_layout(vk::ImageLayout::GENERAL);
                out.images.push((BINDING_STORAGE, alias, info));
                if crate::fault::strict_lifetime() {
                    out.retired.extend(atomic64.installed.insert(alias, native.clone()).map(Keep::ImageView));
                }
                crate::fault::descriptor(BINDING_STORAGE, alias, Some(native.image.image));
                atomic64.shared.insert(key, (alias, native.clone(), 1));
                atomic64.slots.insert(g, (alias, view.clone(), native));
                slot.state().atomic64 = true;
                static MOST: AtomicU64 = AtomicU64::new(0);
                let in_use = atomic64.shared.len() as u64;
                if in_use > MOST.fetch_max(in_use, std::sync::atomic::Ordering::Relaxed) && in_use.is_power_of_two() {
                    eprintln!("oldwolf wide pictures | places in use={in_use}");
                }
                self.record_atomic64(out, g, alias + 1);
            }
            Err(error) => {
                atomic64.free.push(alias);
                note("R64_UINT atomic view failed", format_args!("{error:#}"));
            }
        }
    }

    fn record_atomic64(&self, out: &mut Writes, g: u32, value: u32) {
        let mapped = self.records.mapping().expect("bindless records").as_ptr().cast::<u32>();
        unsafe { mapped.add(g as usize * 8 + 4).write_volatile(value) };
        self.dirty_record(out, g);
    }

    /// OW-RTMEMORY: a record that holds a title address alone, size 0 and
    /// stride 0 (an acceleration structure view): no buffer, no view. With a
    /// size it is the device address of a scene of ours.
    pub(super) fn write_title_address(&self, out: &mut Writes, g: u32, address: u64, size: u32, writer: &'static str) {
        self.record(out, g, [address as u32, (address >> 32) as u32, size, 0], 0);
        let Some(mut slot) = self.slots.at(g) else { return };
        self.clear_atomic64(out, &mut slot, g);
        Self::keep_view(out, &mut slot, None);
        Self::keep(out, &mut slot, g, None);
        let moved = self.slots.put_image(&mut slot, g, None);
        self.clear_replaced_views(out, &mut slot, g, 0, writer);
        drop(slot);
        self.slots.moved(g, moved);
    }

    /// The record shaders read at `g`. The queue may be copying the page for
    /// work that does not use the slot, so an address is written whole.
    fn record(&self, out: &mut Writes, g: u32, words: [u32; 4], format_kind: u32) {
        let mapped = self.records.mapping().expect("bindless records").as_ptr().cast::<u32>();
        let pair = |lo: u32, hi: u32| u64::from(hi) << 32 | u64::from(lo);
        // SAFETY: a record is 32 bytes at a multiple of 32 in the mapping,
        // and nobody else writes this slot now.
        unsafe {
            let at = mapped.add(g as usize * 8);
            AtomicU64::from_ptr(at.cast()).store(pair(words[0], words[1]), Ordering::Release);
            AtomicU64::from_ptr(at.add(2).cast()).store(pair(words[2], words[3]), Ordering::Release);
            at.add(5).write_volatile(format_kind);
        }
        self.dirty_record(out, g);
    }

    fn dirty_record(&self, out: &mut Writes, g: u32) {
        let page = u64::from(g) * 32 / PAGE;
        if !out.in_a_row {
            self.dirty.mark(page);
        } else if out.page != Some(page) {
            self.mark(out);
            out.page = Some(page);
        }
    }

    /// Marks the page the last records went into. They are in it by now.
    fn mark(&self, out: &mut Writes) {
        if let Some(page) = out.page.take() {
            self.dirty.mark(page);
        }
    }

    /// The buffer of the record at `g` in set 1.
    fn describe(&self, out: &mut Writes, slot: &mut Held<'_>, g: u32, buffer: &Buffer, offset: u64, size: u64) {
        if self.buffer_set.is_none() {
            return;
        }
        let info = crate::buffer_views::describe(buffer, offset, size);
        if std::mem::replace(&mut slot.state().described, info.is_some()) || info.is_some() {
            out.buffers.push((g, info));
        }
    }

    fn clear_described(out: &mut Writes, slot: &mut Held<'_>, g: u32) {
        if std::mem::take(&mut slot.state().described) {
            out.buffers.push((g, None));
        }
    }

    fn keep(out: &mut Writes, slot: &mut Held<'_>, g: u32, buffer: Option<&Arc<Buffer>>) {
        if buffer.is_none() {
            Self::clear_described(out, slot, g);
        }
        crate::fault::descriptor(BINDING_RECORDS, g, buffer.map(|b| b.handle));
        let state = slot.state();
        if buffer.zip(state.buffer.as_ref()).is_some_and(|(new, old)| Arc::ptr_eq(new, old)) {
            // The slot goes on holding it, so nothing has to outlive the change.
            state.range = SlotRange::None;
        } else {
            out.retired.extend(state.set_buffer(buffer.cloned()).map(Keep::Buffer));
        }
    }

    fn keep_view(out: &mut Writes, slot: &mut Held<'_>, view: Option<Arc<OwnedBufferView>>) {
        out.retired.extend(std::mem::replace(&mut slot.state().texel, view).map(Keep::BufferView));
    }

    fn texel_views(&self) -> MutexGuard<'_, TexelViews> {
        self.texel_views.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn buffer_features(&self, fmt: vk::Format) -> vk::FormatFeatureFlags {
        let ask = || unsafe {
            self.gpu.instance.get_physical_device_format_properties(self.gpu.physical, fmt).buffer_features
        };
        self.buffer_features.get(fmt.as_raw() as usize).map_or_else(ask, |known| *known.get_or_init(ask))
    }

    fn get_or_create_buffer_view(
        &self,
        backing: &Arc<Buffer>,
        offset: u64,
        size: u64,
        fmt: vk::Format,
    ) -> Option<Arc<OwnedBufferView>> {
        let key = (backing.handle, offset, size, fmt);
        let mut views = self.texel_views();
        let views = &mut *views;
        if let Some(view) = views.known.get(&key).and_then(Weak::upgrade) {
            return Some(view);
        }
        if views.known.len() >= 4096 {
            use std::ops::Bound::{Excluded, Unbounded};
            let lower = views.cursor.map_or(Unbounded, Excluded);
            let mut page: Vec<_> = views.known.range((lower, Unbounded)).take(4).map(|(k, _)| *k).collect();
            if page.is_empty() {
                page.extend(views.known.keys().take(4).copied());
            }
            views.cursor = page.last().copied();
            for key in page {
                if views.known[&key].strong_count() == 0 {
                    views.known.remove(&key);
                }
            }
        }
        let info = vk::BufferViewCreateInfo::default()
            .buffer(backing.handle)
            .format(fmt)
            .offset(offset)
            .range(size);
        match unsafe { self.gpu.device.create_buffer_view(&info, None) } {
            Ok(handle) => {
                TEXEL_VIEWS_MADE.fetch_add(1, Ordering::Relaxed);
                let view = Arc::new(OwnedBufferView {
                    gpu: self.gpu.clone(),
                    buffer: backing.clone(),
                    handle,
                    format: fmt,
                    offset,
                    size,
                });
                views.known.insert(key, Arc::downgrade(&view));
                Some(view)
            }
            Err(e) => {
                note("create_buffer_view failed", format_args!("fmt={fmt:?} off={offset} size={size} {e:?}"));
                None
            }
        }
    }

    fn queue_image(
        &self,
        out: &mut Writes,
        slot: &mut Held<'_>,
        binding: u32,
        g: u32,
        view: &Arc<View>,
        info: vk::DescriptorImageInfo,
        writer: &'static str,
    ) {
        if binding == BINDING_SAMPLED && super::table_image_trace::desc_race_enabled() {
            use ash::vk::Handle;
            if let Some(old_view) = &slot.state().image {
                let old_raw = old_view.handle().as_raw();
                let new_raw = info.image_view.as_raw();
                if old_raw != 0 && (!Arc::ptr_eq(old_view, view) || old_raw != new_raw) {
                    let old_img = old_view.resident_image().map_or(0, |i| i.image.as_raw());
                    let new_img = view.resident_image().map_or(0, |i| i.image.as_raw());
                    let old_desc = format!(
                        "img={old_img:#x}/view={old_raw:#x}/addr={:#x}",
                        old_view.resource.guest_address().unwrap_or(0)
                    );
                    let new_desc = format!(
                        "img={new_img:#x}/view={new_raw:#x}/addr={:#x}",
                        view.resource.guest_address().unwrap_or(0)
                    );
                    super::table_image_trace::note_desc_overwrite(g, "sampled", &old_desc, &new_desc, writer);
                }
            }
        }
        out.images.push((binding, g, info));
        let native = view.installed_view();
        if crate::fault::enabled() {
            let image = native.as_ref().map(|v| v.image.image)
                .or_else(|| view.resident_image().map(|image| image.image));
            crate::fault::descriptor(binding, g, image);
        }
        if crate::fault::strict_lifetime() {
            let installed = &mut slot.installed().images[writes_index(binding)];
            out.retired.extend(installed.replace((view.clone(), native)).map(Keep::InstalledImage));
        }
    }

    fn queue_texel(
        &self,
        out: &mut Writes,
        slot: &mut Held<'_>,
        binding: u32,
        g: u32,
        view: &Arc<OwnedBufferView>,
        writer: &'static str,
    ) {
        if binding == BINDING_TEXEL_SAMPLED && super::table_image_trace::desc_race_enabled() {
            use ash::vk::Handle;
            if let Some(old_view) = &slot.state().texel
                && old_view.handle != view.handle
            {
                let old_desc = format!(
                    "buf={:#x}/view={:#x}/{:?}+{}B",
                    old_view.buffer.handle.as_raw(),
                    old_view.handle.as_raw(),
                    old_view.format,
                    old_view.size
                );
                let new_desc = format!(
                    "buf={:#x}/view={:#x}/{:?}+{}B",
                    view.buffer.handle.as_raw(),
                    view.handle.as_raw(),
                    view.format,
                    view.size
                );
                super::table_image_trace::note_desc_overwrite(g, "texel_sampled", &old_desc, &new_desc, writer);
            }
        }
        out.texels.push((binding, g, view.handle));
        crate::fault::descriptor(binding, g, Some(view.buffer.handle));
        if crate::fault::strict_lifetime() {
            let installed = &mut slot.installed().texels[writes_index(binding)];
            out.retired.extend(installed.replace(view.clone()).map(Keep::BufferView));
        }
    }

    fn clear_replaced_views(
        &self,
        out: &mut Writes,
        slot: &mut Held<'_>,
        g: u32,
        new_bindings: u32,
        writer: &'static str,
    ) {
        if !self.gpu.null_descriptors {
            return;
        }
        let old = u32::from(std::mem::replace(&mut slot.state().written, new_bindings as u16));
        let clear = old & !new_bindings;
        if clear == 0 {
            return;
        }
        for binding in [BINDING_SAMPLED, BINDING_STORAGE] {
            if clear & (1 << binding) != 0 {
                if binding == BINDING_SAMPLED && super::table_image_trace::desc_race_enabled() {
                    use ash::vk::Handle;
                    let old_desc = slot.state().image.as_ref().map_or_else(
                        || "prev_sampled".to_owned(),
                        |v| format!("img={:#x}/view={:#x}", v.resident_image().map_or(0, |i| i.image.as_raw()), v.handle().as_raw()),
                    );
                    super::table_image_trace::note_desc_overwrite(g, "sampled", &old_desc, "null", writer);
                }
                out.images.push((binding, g, vk::DescriptorImageInfo::default().image_layout(vk::ImageLayout::GENERAL)));
                crate::fault::descriptor::<vk::Image>(binding, g, None);
                out.retired.extend(slot.installed().images[writes_index(binding)].take().map(Keep::InstalledImage));
            }
        }
        for binding in [BINDING_TEXEL_SAMPLED, BINDING_TEXEL_STORAGE] {
            if clear & (1 << binding) != 0 {
                if binding == BINDING_TEXEL_SAMPLED && super::table_image_trace::desc_race_enabled() {
                    use ash::vk::Handle;
                    let old_desc = slot.state().texel.as_ref().map_or_else(
                        || "prev_texel".to_owned(),
                        |v| format!("buf={:#x}/view={:#x}", v.buffer.handle.as_raw(), v.handle.as_raw()),
                    );
                    super::table_image_trace::note_desc_overwrite(g, "texel_sampled", &old_desc, "null", writer);
                }
                out.texels.push((binding, g, vk::BufferView::null()));
                crate::fault::descriptor::<vk::Buffer>(binding, g, None);
                out.retired.extend(slot.installed().texels[writes_index(binding)].take().map(Keep::BufferView));
            }
        }
        static EMPTIED: AtomicU64 = AtomicU64::new(0);
        let n = EMPTIED.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 4 || n.is_power_of_two() {
            eprintln!("oldwolf empty views | n={n} slot={g} had={old:#x} has={new_bindings:#x}");
        }
    }

    /// Writes `value` at global slot `g`. `buffer` is the record source:
    /// (backing, byte offset, size, stride, dxgi format, writable).
    #[cfg(test)]
    pub(super) fn write(
        &self,
        out: &mut Writes,
        g: u32,
        kind: u32,
        value: &Slot,
        buffer: Option<(Arc<Buffer>, u64, u64, u32, u32, bool)>,
    ) {
        let source = buffer.as_ref().map(|&(ref buffer, offset, size, stride, format, writable)| Source {
            buffer,
            offset,
            size,
            stride,
            format,
            writable,
        });
        self.write_as(out, g, kind, value, source, "write");
    }

    /// Writes `value` at global slot `g`, with the memory it stands for if it
    /// is a buffer. Whether nobody has to hear of who reads it.
    pub(super) fn write_as(
        &self,
        out: &mut Writes,
        g: u32,
        kind: u32,
        value: &Slot,
        source: Option<Source<'_>>,
        writer: &'static str,
    ) -> bool {
        if kind == 1 {
            if let Slot::Sampler(s) = value {
                out.images.push((BINDING_SAMPLERS, g, vk::DescriptorImageInfo::default().sampler(s.handle)));
                if crate::fault::strict_lifetime() {
                    let mut installed = self.installed_samplers.lock().unwrap_or_else(|e| e.into_inner());
                    out.retired.extend(installed.insert(g, s.clone()).map(Keep::Sampler));
                }
            }
            return true;
        }
        let Some(mut slot) = self.slots.at(g) else { return true };
        let image = match value {
            Slot::Image(view) => Some((view, view.handle())),
            _ => None,
        };
        let (plain, moved) = self.write_slot(out, &mut slot, g, value, source, writer);
        drop(slot);
        self.slots.moved(g, moved);
        // It may have got its tail meanwhile, from somebody who did not find
        // this slot in the list of the view yet.
        if let Some((view, _)) = image.filter(|(view, before)| view.handle() != *before)
            && let Some(mut slot) = self.slots.at(g)
        {
            let info = vk::DescriptorImageInfo::default()
                .image_view(view.handle())
                .image_layout(vk::ImageLayout::GENERAL);
            let binding = if view.writable { BINDING_STORAGE } else { BINDING_SAMPLED };
            self.queue_image(out, &mut slot, binding, g, view, info, writer);
        }
        plain
    }

    #[inline]
    pub(super) fn ahead(&self, g: u32) {
        self.slots.ahead(g);
    }

    /// Whether a slot of the native set shows `view`.
    pub(super) fn shows(&self, view: &Arc<View>) -> bool {
        self.slots.any_of(view)
    }

    /// The same for a view, with the page of the slot held. The image view
    /// that was there is for [`SlotTable::moved`] once it is let go of.
    fn write_slot(
        &self,
        out: &mut Writes,
        slot_ref: &mut Held<'_>,
        g: u32,
        value: &Slot,
        source: Option<Source<'_>>,
        writer: &'static str,
    ) -> (bool, Option<Moved<Arc<View>>>) {
        self.bind_atomic64(out, slot_ref, g, value);
        let mut bindings = 0;
        let image = match value {
            Slot::Image(view) => Some(view),
            _ => None,
        };
        match source {
            Some(Source { buffer: backing, offset, size, stride, format: dxgi_fmt, writable }) => {
                let a = backing.address + offset;
                if image.is_none() {
                    let words = [a as u32, (a >> 32) as u32, size.min(u64::from(u32::MAX)) as u32, stride];
                    self.record(out, g, words, crate::image::d16_numeric_kind(dxgi_fmt));
                    self.describe(out, slot_ref, g, &backing, offset, size);
                } else {
                    Self::clear_described(out, slot_ref, g);
                }
                let texel = if dxgi_fmt != 0 && size > 0 {
                    let linear = if writable { crate::image::linear_uav_format(dxgi_fmt) } else { dxgi_fmt };
                    crate::image::format(linear).and_then(|(fmt, _)| {
                        let features = self.buffer_features(fmt);
                        let need = if writable {
                            vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER
                        } else {
                            vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER
                        };
                        if !features.contains(need) {
                            note("unsupported texel buffer format", format_args!("dxgi={dxgi_fmt} fmt={fmt:?} writable={writable}"));
                            return None;
                        }
                        let same = |view: &&Arc<OwnedBufferView>| {
                            (view.buffer.handle, view.offset, view.size, view.format) == (backing.handle, offset, size, fmt)
                        };
                        let view = match slot_ref.state().texel.as_ref().filter(same) {
                            Some(view) => view.clone(),
                            None => self.get_or_create_buffer_view(backing, offset, size, fmt)?,
                        };
                        let binding = if writable { BINDING_TEXEL_STORAGE } else { BINDING_TEXEL_SAMPLED };
                        self.queue_texel(out, slot_ref, binding, g, &view, writer);
                        bindings |= 1 << binding;
                        if writable && features.contains(vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER) {
                            self.queue_texel(out, slot_ref, BINDING_TEXEL_SAMPLED, g, &view, writer);
                            bindings |= 1 << BINDING_TEXEL_SAMPLED;
                        }
                        Some(view)
                    })
                } else {
                    None
                };
                Self::keep_view(out, slot_ref, texel);
                let id = backing.copy_id;
                let direct = backing.direct_guest;
                Self::keep(out, slot_ref, g, Some(backing));
                // A copy range wins where both apply, as the readers did.
                if id != 0 {
                    let length = size.min(u64::from(u32::MAX));
                    slot_ref.state().range = SlotRange::Copy { id, offset, length, writable };
                } else if let Some(base) = direct {
                    slot_ref.state().range = SlotRange::Direct { address: base + offset, length: size, writable };
                } else if crate::guest::core_memory::enabled() {
                    let guest = match value {
                        Slot::Constant { address, size } => {
                            (*address != 0 && *size != 0).then_some((*address, u64::from(*size), false))
                        }
                        Slot::Plain { address, size, .. } => Some((*address, u64::from(*size), false)),
                        Slot::Buffer(desc) => desc
                            .guest_address()
                            .filter(|&a| a != 0 && size != 0)
                            .map(|a| (a, size, writable)),
                        _ => None,
                    };
                    if let Some((address, length, writable)) = guest {
                        slot_ref.state().range = SlotRange::Core { address, length, writable };
                    }
                }
            }
            None => {
                if image.is_none() {
                    self.record(out, g, [self.null_address as u32, (self.null_address >> 32) as u32, 0, 0], 0);
                }
                Self::keep_view(out, slot_ref, None);
                Self::keep(out, slot_ref, g, None);
            }
        }
        if let Some(view) = image {
            self.record(out, g, view.descriptor_words(), view.d16_numeric_kind());
            let info = vk::DescriptorImageInfo::default()
                .image_view(view.handle())
                .image_layout(vk::ImageLayout::GENERAL);
            let binding = if view.writable { BINDING_STORAGE } else { BINDING_SAMPLED };
            self.queue_image(out, slot_ref, binding, g, view, info, writer);
            bindings |= 1 << binding;
        }
        let moved = self.slots.put_image(slot_ref, g, image);
        let plain = slot_ref.state().range.plain();
        self.clear_replaced_views(out, slot_ref, g, bindings, writer);
        (plain, moved)
    }

    /// Makes `held` the page of slot `g`. No other slot may be held.
    pub(super) fn hold<'a>(&'a self, held: &mut Option<HeldPage<'a>>, g: u32) -> bool {
        let index = g as usize / SLOT_PAGE;
        if held.as_ref().is_some_and(|held| held.index == index) {
            return true;
        }
        self.let_go(held);
        *held = self.slots.page_of(g).map(|page| HeldPage {
            index,
            page: page.lock().unwrap_or_else(|e| e.into_inner()),
            moved: Vec::new(),
        });
        held.is_some()
    }

    pub(super) fn let_go(&self, held: &mut Option<HeldPage<'_>>) {
        let Some(HeldPage { page, moved, .. }) = held.take() else { return };
        drop(page);
        for (g, moved) in moved {
            self.slots.moved(g, Some(moved));
        }
    }

    /// Writes `value`, which is this `view`, at slot `g` of the page held, as
    /// [`Self::write_as`] does.
    pub(super) fn write_plain(
        &self,
        out: &mut Writes,
        held: &mut HeldPage<'_>,
        g: u32,
        value: &Slot,
        view: &PlainView<'_>,
    ) {
        let HeldPage { page, moved, .. } = held;
        let mut slot = SlotGuard::new(Hold::Lent(&mut **page), g);
        if slot.state().bare() {
            self.record(out, g, view.words(), 0);
            Self::keep(out, &mut slot, g, Some(view.buffer));
            slot.state().range = view.range();
            self.describe(out, &mut slot, g, view.buffer, view.offset, u64::from(view.size));
            return;
        }
        let source = Source {
            buffer: view.buffer,
            offset: view.offset,
            size: u64::from(view.size),
            stride: view.stride,
            format: 0,
            writable: false,
        };
        let (_, lost) = self.write_slot(out, &mut slot, g, value, Some(source), "slot_lane");
        moved.extend(lost.map(|lost| (g, lost)));
    }

    /// Whether slot `g` is as [`Self::write_plain`] leaves it.
    pub(super) fn has_plain(&self, g: u32, view: &PlainView<'_>) -> bool {
        let mapped = self.records.mapping().expect("bindless records").as_ptr().cast::<[u32; 8]>();
        // SAFETY: a record is 32 bytes, and the caller holds the slot in its table.
        let record = unsafe { mapped.add(g as usize).read_volatile() };
        let held = |state: &SlotState<Arc<View>, Arc<Buffer>, Arc<OwnedBufferView>>| {
            state.bare()
                && state.range == view.range()
                && state.buffer.as_ref().is_some_and(|buffer| Arc::ptr_eq(buffer, view.buffer))
        };
        record[..4] == view.words() && record[4..6] == [0, 0] && self.slots.read(g, held).unwrap_or(false)
    }

    /// Removes dead-section XMem buffers from global bindless slots while the
    /// GPU is idle, rewriting their buffer records to the safe null guard and
    /// retiring the handles through `shared.retired` so they are destroyed only
    /// after the updated `records_gpu` batch completes its GPU fence.
    pub(super) fn purge_dead_buffers(&mut self) -> usize {
        // The native set still contains dead texel views when stale records
        // are handled without null descriptors. Keep them until a descriptor
        // write replaces the binding.
        let scan_texels = !(handle_stale_records() && !self.gpu.null_descriptors);
        let (mut dead_slots, mut dead_texels) = (Vec::new(), Vec::new());
        self.slots.for_each(|g, state| {
            if state.buffer.as_ref().is_some_and(|b| b.is_dead()) {
                dead_slots.push(g);
            }
            if scan_texels && state.texel.as_ref().is_some_and(|v| v.buffer.is_dead()) {
                dead_texels.push(g);
            }
        });
        let null_words = [self.null_address as u32, (self.null_address >> 32) as u32, 0, 0];
        let clear_records = self.null_address != 0;
        let mut retired = Vec::with_capacity(dead_slots.len() + dead_texels.len());
        let mut out = std::mem::take(&mut self.own);
        for g in dead_slots {
            if clear_records {
                self.record(&mut out, g, null_words, 0);
            }
            crate::fault::descriptor::<vk::Buffer>(BINDING_RECORDS, g, None);
            if let Some(mut slot) = self.slots.existing(g) {
                Self::clear_described(&mut out, &mut slot, g);
            }
            if let Some(b) = self.slots.set_buffer(g, None) {
                retired.push(Keep::Buffer(b));
            }
        }
        for g in dead_texels {
            if let Some(mut slot) = self.slots.existing(g) {
                self.clear_replaced_views(&mut out, &mut slot, g, 0, "purge_dead");
            }
            if let Some(v) = self.slots.set_texel(g, None) {
                retired.push(Keep::BufferView(v));
            }
        }
        self.purge_light(&mut out, null_words);
        let count = retired.len();
        out.retired.extend(retired);
        self.own = out;
        let mut views = self.texel_views();
        if count > 0 || views.known.len() > 2048 {
            views.known.retain(|_, w| w.strong_count() > 0);
        }
        count
    }

    pub(super) fn has_pending(&self) -> bool {
        !self.own.is_empty() || self.slots.marks != crate::live::at_once(crate::live::AT_ONCE_LISTS)
    }

    /// Whether image views may go into slots the short way: nobody writes down
    /// who replaces what, and the card takes empty views.
    pub(super) fn takes_short_images(&self) -> bool {
        self.slots.marks && self.gpu.null_descriptors && !super::table_image_trace::desc_race_enabled()
    }

    /// Puts `view`, which shaders only sample, into slot `g` of the page held,
    /// as [`Self::write_as`] does. `words` is its record. False if something is
    /// there that has to be cleared away; then nothing was done.
    pub(super) fn write_image(
        &self,
        out: &mut Writes,
        held: &mut HeldPage<'_>,
        g: u32,
        view: &Arc<View>,
        (words, kind): ([u32; 4], u32),
    ) -> bool {
        let mut slot = SlotGuard::new(Hold::Lent(&mut *held.page), g);
        let state = slot.state();
        if state.texel.is_some() || state.atomic64 || state.written & !(1 << BINDING_SAMPLED) != 0 {
            return false;
        }
        if let Some(described) = self.light_goes(g) {
            out.tally[1] += 1;
            slot.state().described |= described;
        }
        self.record(out, g, words, kind);
        Self::clear_described(out, &mut slot, g);
        crate::fault::descriptor_in_a_row::<vk::Buffer>(BINDING_RECORDS, g, None);
        out.retired.extend(slot.state().set_buffer(None).map(Keep::Buffer));
        self.slots.put_image(&mut slot, g, Some(view));
        slot.state().written = 1 << BINDING_SAMPLED;
        // Behind the mark of the view: one that gets another image from here on
        // is found in this slot.
        let info = vk::DescriptorImageInfo::default()
            .image_view(view.handle())
            .image_layout(vk::ImageLayout::GENERAL);
        out.images.push((BINDING_SAMPLED, g, info));
        let native = view.installed_view();
        if crate::fault::enabled() {
            let image = native.as_ref().map(|v| v.image.image)
                .or_else(|| view.resident_image().map(|image| image.image));
            crate::fault::descriptor_in_a_row(BINDING_SAMPLED, g, image);
        }
        if crate::fault::strict_lifetime() {
            let installed = &mut slot.installed().images[writes_index(BINDING_SAMPLED)];
            out.retired.extend(installed.replace((view.clone(), native)).map(Keep::InstalledImage));
        }
        true
    }

    /// Takes the image view out of a slot that gets a plain buffer, as
    /// [`Self::write_slot`] does. False if there is more than that.
    fn image_goes(&self, out: &mut Writes, slot: &mut Held<'_>, g: u32) -> bool {
        const IMAGES: u16 = 1 << BINDING_SAMPLED | 1 << BINDING_STORAGE;
        let state = slot.state();
        if state.texel.is_some() || state.atomic64 || state.written & !IMAGES != 0 {
            return false;
        }
        let old = std::mem::take(&mut state.written);
        for binding in [BINDING_SAMPLED, BINDING_STORAGE] {
            if old & 1 << binding != 0 {
                out.images.push((binding, g, vk::DescriptorImageInfo::default().image_layout(vk::ImageLayout::GENERAL)));
                crate::fault::descriptor_in_a_row::<vk::Image>(binding, g, None);
                out.retired.extend(slot.installed().images[writes_index(binding)].take().map(Keep::InstalledImage));
            }
        }
        self.slots.put_image(slot, g, None);
        true
    }

    /// Asks for what [`Self::write_image`] looks at.
    #[inline]
    pub(super) fn image_ahead(&self, g: u32) {
        let Some(page) = self.slots.pages.get(g as usize / SLOT_PAGE).and_then(OnceLock::get) else { return };
        type Page = SlotPage<Arc<View>, Arc<Buffer>, Arc<OwnedBufferView>, Arc<OwnedImageView>>;
        let one = size_of::<Installed<Arc<View>, Arc<OwnedBufferView>, Arc<OwnedImageView>>>();
        // Behind the lock. That is a guess, and a wrong one costs a request.
        let first = std::ptr::from_ref::<Mutex<Page>>(page).cast::<u8>().wrapping_add(size_of::<Mutex<Page>>() - size_of::<Page>());
        self.slots.ahead(g);
        fetch(first.wrapping_add(std::mem::offset_of!(Page, installed) + g as usize % SLOT_PAGE * one), one);
        if let Some(key) = self.slots.keys.get(g as usize) {
            fetch(std::ptr::from_ref(key).cast(), 1);
        }
        crate::fault::descriptor_ahead(BINDING_SAMPLED, g);
        crate::fault::descriptor_ahead(BINDING_RECORDS, g);
    }

    /// Hands the objects replaced since the last flush to the queue, under
    /// one lock. Every writer flushes before it lets the views lock go, and
    /// the queue takes `retired` under that lock or after it, so an object
    /// reaches the batch that follows its replacement, as before, or a later one.
    fn publish_retired(&mut self) {
        let mut out = std::mem::take(&mut self.own);
        self.hand_over(&mut out);
        self.own = out;
    }

    pub(super) fn hand_over(&self, out: &mut Writes) {
        if out.tally != [0; 2] {
            light::add(std::mem::take(&mut out.tally));
        }
        if !out.retired.is_empty() {
            self.shared.lock().unwrap_or_else(|e| e.into_inner()).retired.append(&mut out.retired);
        }
    }

    pub(super) fn flush(&mut self) {
        self.slots.use_marks(crate::live::at_once(crate::live::AT_ONCE_LISTS));
        let mut out = std::mem::take(&mut self.own);
        self.hand_over(&mut out);
        self.send(&mut out);
        self.own = out;
    }

    /// What was replaced goes, as the queue has it some batches later.
    #[cfg(test)]
    pub(super) fn test_drop_retired(&self) {
        let retired = std::mem::take(&mut self.shared.lock().unwrap_or_else(|e| e.into_inner()).retired);
        drop(retired);
    }

    pub(super) fn take_own(&mut self) -> Writes {
        std::mem::take(&mut self.own)
    }

    pub(super) fn give_own(&mut self, own: Writes) {
        self.own = own;
    }

    /// `f` with the writes of whoever has the tables to itself.
    pub(super) fn own(&mut self, f: impl FnOnce(&Self, &mut Writes)) {
        let mut out = std::mem::take(&mut self.own);
        f(self, &mut out);
        self.own = out;
    }

    /// Sends the writes queued, in one call. The views they name are alive:
    /// the table holds them until they retire. Threads may do this at the same
    /// time for different slots, as the bindings are update-after-bind.
    pub(super) fn send(&self, out: &mut Writes) {
        self.mark(out);
        if out.images.is_empty() && out.texels.is_empty() && out.buffers.is_empty() {
            return;
        }
        if crate::live::on(crate::live::Id::BindlessSendCoalesce) {
            self.send_coalesced(out);
            return;
        }
        let images = out.images.iter().map(|(binding, g, info)| {
            let ty = match *binding {
                BINDING_STORAGE => vk::DescriptorType::STORAGE_IMAGE,
                BINDING_SAMPLED => vk::DescriptorType::SAMPLED_IMAGE,
                _ => vk::DescriptorType::SAMPLER,
            };
            vk::WriteDescriptorSet::default()
                .dst_set(self.set)
                .dst_binding(*binding)
                .dst_array_element(*g)
                .descriptor_type(ty)
                .image_info(std::slice::from_ref(info))
        });
        let texels = out.texels.iter().map(|(binding, g, view)| {
            let ty = if *binding == BINDING_TEXEL_STORAGE {
                vk::DescriptorType::STORAGE_TEXEL_BUFFER
            } else {
                vk::DescriptorType::UNIFORM_TEXEL_BUFFER
            };
            vk::WriteDescriptorSet::default()
                .dst_set(self.set)
                .dst_binding(*binding)
                .dst_array_element(*g)
                .descriptor_type(ty)
                .texel_buffer_view(std::slice::from_ref(view))
        });
        let nothing = self.gpu.buffer_views.nothing().unwrap_or_default();
        let set = self.buffer_set.unwrap_or_default();
        let buffers = out.buffers.iter().map(|(g, info)| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_array_element(*g)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(info.as_ref().unwrap_or(&nothing)))
        });
        let writes: Vec<vk::WriteDescriptorSet> = images.chain(texels).chain(buffers).collect();
        unsafe { self.gpu.device.update_descriptor_sets(&writes, &[]) };
        drop(writes);
        out.images.clear();
        out.texels.clear();
        out.buffers.clear();
    }

    fn send_coalesced(&self, out: &mut Writes) {
        use smallvec::SmallVec;
        let nothing = self.gpu.buffer_views.nothing().unwrap_or_default();
        let set = self.buffer_set.unwrap_or_default();
        let mut img_runs: SmallVec<[(u32, u32, usize, usize); 16]> = SmallVec::new();
        let mut texel_runs: SmallVec<[(u32, u32, usize, usize); 8]> = SmallVec::new();
        let mut buf_runs: SmallVec<[(u32, usize, usize); 32]> = SmallVec::new();

        coalesce_images(&mut out.images, &mut out.img_infos, &mut img_runs);
        coalesce_texels(&mut out.texels, &mut out.texel_infos, &mut texel_runs);
        coalesce_buffers(&mut out.buffers, nothing, &mut out.buf_infos, &mut buf_runs);

        let mut writes: SmallVec<[vk::WriteDescriptorSet<'_>; 64]> = SmallVec::with_capacity(
            img_runs.len() + texel_runs.len() + buf_runs.len(),
        );
        for &(binding, first_g, start, len) in &img_runs {
            let ty = match binding {
                BINDING_STORAGE => vk::DescriptorType::STORAGE_IMAGE,
                BINDING_SAMPLED => vk::DescriptorType::SAMPLED_IMAGE,
                _ => vk::DescriptorType::SAMPLER,
            };
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(self.set)
                    .dst_binding(binding)
                    .dst_array_element(first_g)
                    .descriptor_type(ty)
                    .image_info(&out.img_infos[start..start + len]),
            );
        }
        for &(binding, first_g, start, len) in &texel_runs {
            let ty = if binding == BINDING_TEXEL_STORAGE {
                vk::DescriptorType::STORAGE_TEXEL_BUFFER
            } else {
                vk::DescriptorType::UNIFORM_TEXEL_BUFFER
            };
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(self.set)
                    .dst_binding(binding)
                    .dst_array_element(first_g)
                    .descriptor_type(ty)
                    .texel_buffer_view(&out.texel_infos[start..start + len]),
            );
        }
        for &(first_g, start, len) in &buf_runs {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_array_element(first_g)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&out.buf_infos[start..start + len]),
            );
        }
        if !writes.is_empty() {
            unsafe { self.gpu.device.update_descriptor_sets(&writes, &[]) };
        }
        drop(writes);
        out.images.clear();
        out.texels.clear();
        out.buffers.clear();
        out.img_infos.clear();
        out.texel_infos.clear();
        out.buf_infos.clear();
    }
}

fn coalesce_buffers(
    src: &mut [(u32, Option<vk::DescriptorBufferInfo>)],
    nothing: vk::DescriptorBufferInfo,
    infos: &mut Vec<vk::DescriptorBufferInfo>,
    runs: &mut smallvec::SmallVec<[(u32, usize, usize); 32]>,
) {
    infos.clear();
    runs.clear();
    if src.is_empty() {
        return;
    }
    if src.len() > 1 && !src.windows(2).all(|w| w[0].0 < w[1].0) {
        src.sort_by_key(|(g, _)| *g);
    }
    infos.reserve(src.len());
    let mut prev_g: Option<u32> = None;
    for &(g, info) in src.iter() {
        let info = info.unwrap_or(nothing);
        if prev_g == Some(g) {
            if let Some(last) = infos.last_mut() {
                *last = info;
            }
            continue;
        }
        if let Some(pg) = prev_g
            && g == pg.wrapping_add(1)
            && let Some(run) = runs.last_mut()
        {
            infos.push(info);
            run.2 += 1;
        } else {
            let start = infos.len();
            infos.push(info);
            runs.push((g, start, 1));
        }
        prev_g = Some(g);
    }
}

fn coalesce_images(
    src: &mut [(u32, u32, vk::DescriptorImageInfo)],
    infos: &mut Vec<vk::DescriptorImageInfo>,
    runs: &mut smallvec::SmallVec<[(u32, u32, usize, usize); 16]>,
) {
    infos.clear();
    runs.clear();
    if src.is_empty() {
        return;
    }
    if src.len() > 1 && !src.windows(2).all(|w| (w[0].0, w[0].1) < (w[1].0, w[1].1)) {
        src.sort_by_key(|&(b, g, _)| (b, g));
    }
    infos.reserve(src.len());
    let mut prev: Option<(u32, u32)> = None;
    for &(binding, g, info) in src.iter() {
        if prev == Some((binding, g)) {
            if let Some(last) = infos.last_mut() {
                *last = info;
            }
            continue;
        }
        if let Some((pb, pg)) = prev
            && pb == binding
            && g == pg.wrapping_add(1)
            && let Some(run) = runs.last_mut()
        {
            infos.push(info);
            run.3 += 1;
        } else {
            let start = infos.len();
            infos.push(info);
            runs.push((binding, g, start, 1));
        }
        prev = Some((binding, g));
    }
}

fn coalesce_texels(
    src: &mut [(u32, u32, vk::BufferView)],
    infos: &mut Vec<vk::BufferView>,
    runs: &mut smallvec::SmallVec<[(u32, u32, usize, usize); 8]>,
) {
    infos.clear();
    runs.clear();
    if src.is_empty() {
        return;
    }
    if src.len() > 1 && !src.windows(2).all(|w| (w[0].0, w[0].1) < (w[1].0, w[1].1)) {
        src.sort_by_key(|&(b, g, _)| (b, g));
    }
    infos.reserve(src.len());
    let mut prev: Option<(u32, u32)> = None;
    for &(binding, g, view) in src.iter() {
        if prev == Some((binding, g)) {
            if let Some(last) = infos.last_mut() {
                *last = view;
            }
            continue;
        }
        if let Some((pb, pg)) = prev
            && pb == binding
            && g == pg.wrapping_add(1)
            && let Some(run) = runs.last_mut()
        {
            infos.push(view);
            run.3 += 1;
        } else {
            let start = infos.len();
            infos.push(view);
            runs.push((binding, g, start, 1));
        }
        prev = Some((binding, g));
    }
}

#[cfg(test)]
mod coalesce_send_tests {
    use super::{coalesce_buffers, coalesce_images, coalesce_texels};
    use ash::vk::{self, Handle};
    use smallvec::SmallVec;

    #[test]
    fn buffers_coalesce_sorted_unsorted_gapped_and_duplicate_last_wins() {
        let b1 = vk::DescriptorBufferInfo::default().buffer(vk::Buffer::from_raw(1)).offset(10).range(16);
        let b2 = vk::DescriptorBufferInfo::default().buffer(vk::Buffer::from_raw(2)).offset(20).range(32);
        let b2_new = vk::DescriptorBufferInfo::default().buffer(vk::Buffer::from_raw(22)).offset(220).range(64);
        let b3 = vk::DescriptorBufferInfo::default().buffer(vk::Buffer::from_raw(3)).offset(30).range(48);
        let nothing = vk::DescriptorBufferInfo::default().buffer(vk::Buffer::from_raw(999)).offset(0).range(4);

        let mut src = vec![
            (12, Some(b3)),
            (10, Some(b1)),
            (11, Some(b2)),
            (20, None),
            (11, Some(b2_new)), // overwrite slot 11: must win!
            (21, Some(b1)),
        ];
        let mut infos = Vec::new();
        let mut runs: SmallVec<[(u32, usize, usize); 32]> = SmallVec::new();
        coalesce_buffers(&mut src, nothing, &mut infos, &mut runs);

        assert_eq!(runs.as_slice(), &[(10, 0, 3), (20, 3, 2)]);
        assert_eq!(infos.len(), 5);
        assert_eq!(infos[0].buffer, b1.buffer);
        assert_eq!(infos[1].buffer, b2_new.buffer);
        assert_eq!(infos[1].offset, 220);
        assert_eq!(infos[2].buffer, b3.buffer);
        assert_eq!(infos[3].buffer, nothing.buffer);
        assert_eq!(infos[4].buffer, b1.buffer);
    }

    #[test]
    fn images_and_texels_coalesce_per_binding_and_preserve_last() {
        let i1 = vk::DescriptorImageInfo::default().image_view(vk::ImageView::from_raw(1));
        let i2 = vk::DescriptorImageInfo::default().image_view(vk::ImageView::from_raw(2));
        let i3 = vk::DescriptorImageInfo::default().image_view(vk::ImageView::from_raw(3));
        let mut imgs = vec![(2, 5, i1), (1, 5, i1), (1, 6, i2), (1, 5, i3)];
        let mut img_infos = Vec::new();
        let mut img_runs: SmallVec<[(u32, u32, usize, usize); 16]> = SmallVec::new();
        coalesce_images(&mut imgs, &mut img_infos, &mut img_runs);
        assert_eq!(img_runs.as_slice(), &[(1, 5, 0, 2), (2, 5, 2, 1)]);
        assert_eq!(img_infos[0].image_view, i3.image_view);
        assert_eq!(img_infos[1].image_view, i2.image_view);
        assert_eq!(img_infos[2].image_view, i1.image_view);

        let v1 = vk::BufferView::from_raw(10);
        let v2 = vk::BufferView::from_raw(20);
        let mut tex = vec![(4, 100, v1), (4, 101, v2), (5, 100, v1)];
        let mut t_infos = Vec::new();
        let mut t_runs: SmallVec<[(u32, u32, usize, usize); 8]> = SmallVec::new();
        coalesce_texels(&mut tex, &mut t_infos, &mut t_runs);
        assert_eq!(t_runs.as_slice(), &[(4, 100, 0, 2), (5, 100, 2, 1)]);
        assert_eq!(t_infos, vec![v1, v2, v1]);
    }
}

impl Drop for Bindless {
    fn drop(&mut self) {
        self.publish_retired();
        let device = &self.gpu.device;
        unsafe {
            if self.noop_compute != vk::Pipeline::null() {
                device.destroy_pipeline(self.noop_compute, None);
            }
            device.destroy_descriptor_pool(self.pool, None);
            self.gpu.buffer_views.forget(device, self.layout);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

// Valid SPIR-V 1.3 compute shader: LocalSize(1,1,1), empty `main() { return; }`.
const NOOP_COMPUTE_SPV: &[u32] = &[
    0x0723_0203,
    0x0001_0300,
    0,
    5,
    0,
    (2 << 16) | 17, 1,
    (3 << 16) | 14, 0, 1,
    (5 << 16) | 15, 5, 3, 0x6e69_616d, 0,
    (6 << 16) | 16, 3, 17, 1, 1, 1,
    (2 << 16) | 19, 1,
    (3 << 16) | 33, 2, 1,
    (5 << 16) | 54, 1, 3, 0, 2,
    (2 << 16) | 248, 4,
    (1 << 16) | 253,
    (1 << 16) | 56,
];

fn create_noop_compute_pipeline(gpu: &Gpu, layout: vk::PipelineLayout) -> Result<vk::Pipeline> {
    let device = &gpu.device;
    let module = unsafe {
        device.create_shader_module(
            &vk::ShaderModuleCreateInfo::default().code(NOOP_COMPUTE_SPV),
            None,
        )?
    };
    let info = vk::ComputePipelineCreateInfo::default()
        .stage(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main"),
        )
        .layout(layout);
    let key = crate::pipeline_journal::compute_key(NOOP_COMPUTE_SPV, c"main");
    let created = unsafe {
        crate::pipeline_journal::compute(device, vk::PipelineCache::null(), key, "no-op compute", &info)
    };
    unsafe { device.destroy_shader_module(module, None) };
    unsafe { crate::pipeline_journal::pipeline_result(device, created?) }
        .context("create noop fast compute pipeline")
}

/// Sampler slots of binding 3; constant samplers take the top
/// [`CONSTANT_SAMPLERS`] of them, heaps the rest.
pub(crate) const SAMPLER_SLOTS: u32 = 1 << 14;
pub(crate) const CONSTANT_SAMPLERS: u32 = 256;
const CONSTANT_BASE: u32 = SAMPLER_SLOTS - CONSTANT_SAMPLERS;

/// Constant samplers (the console's four sampler words a program holds),
/// in the order of a list kept beside the program cache (`samplers.txt`,
/// one per line, appended when new): a sampler's slot is its line, so a
/// cached program's slots hold in every run.
struct Constants {
    list: Vec<[u32; 4]>,
    loaded: bool,
}

static CONSTANTS: Mutex<Constants> = Mutex::new(Constants { list: Vec::new(), loaded: false });

fn constants_file() -> Option<std::path::PathBuf> {
    super::pipeline::shader_cache_directory().ok().map(|d| d.join("native").join("samplers.txt"))
}

fn constants() -> std::sync::MutexGuard<'static, Constants> {
    let mut c = CONSTANTS.lock().unwrap_or_else(|e| e.into_inner());
    if !c.loaded {
        c.loaded = true;
        let mut text = constants_file().and_then(|f| std::fs::read_to_string(f).ok());
        if crate::programs::enabled() && text.as_deref().is_none_or(str::is_empty) {
            let states = include_str!("../sampler_states.txt");
            if let Some(path) = constants_file() {
                let _ = std::fs::create_dir_all(path.parent().unwrap());
                if let Err(e) = std::fs::write(path, states) {
                    eprintln!("oldwolf constant states | {e}");
                }
            }
            text = Some(states.into());
        }
        if let Some(text) = text {
            for line in text.lines() {
                let w: Vec<u32> = line.split_ascii_whitespace().filter_map(|x| u32::from_str_radix(x, 16).ok()).collect();
                if let Ok(w) = <[u32; 4]>::try_from(w) {
                    c.list.push(w);
                }
            }
        }
    }
    c
}

/// The slot of constant sampler `w` (listed at the end when new); `None`
/// when the slots are all taken.
fn constant_slot(w: [u32; 4]) -> Option<u32> {
    let mut c = constants();
    if let Some(i) = c.list.iter().position(|x| *x == w) {
        return Some(CONSTANT_BASE + i as u32);
    }
    if c.list.len() as u32 >= CONSTANT_SAMPLERS {
        return None;
    }
    c.list.push(w);
    if let Some(f) = constants_file() {
        use std::io::Write;
        let line = format!("{:x} {:x} {:x} {:x}\n", w[0], w[1], w[2], w[3]);
        let written = std::fs::create_dir_all(f.parent().unwrap())
            .and_then(|()| std::fs::OpenOptions::new().create(true).append(true).open(&f))
            .and_then(|mut file| file.write_all(line.as_bytes()));
        if written.is_err() {
            eprintln!("oldwolf constant sampler list write failed | {}", f.display());
        }
    }
    Some(CONSTANT_BASE + c.list.len() as u32 - 1)
}

fn constant_sampler_compare_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("OLDWOLF_CONSTANT_SAMPLER_COMPARE").is_none_or(|v| v != "0")
    })
}

/// The console's four sampler words as a D3D12 sampler description (the
/// words `descriptors::sampler` takes).
///
/// `StaticSampler::from_words` decodes `SQ_IMG_SAMP_WORD0.DEPTH_COMPARE_FUNCTION`
/// into `comparison` (1..=8) without setting the D3D12 comparison filter bit
/// (`0x80`), because GFX10 selects comparison sampling per instruction.
/// Vulkan requires `VkSamplerCreateInfo::compareEnable = VK_TRUE` for
/// `OpImageSampleDref*` / `OpImageDrefGather`; set `0x80` when a non-trivial
/// comparison function (`2..=7`, i.e. LESS..=GREATER_EQUAL) is present and no
/// min/max reduction is active.
fn constant_desc(w: [u32; 4]) -> [u32; 13] {
    let s = victory_shader::emit::StaticSampler::from_words(w);
    let compare_filter = if constant_sampler_compare_on()
        && s.filter & 0x180 == 0
        && (2..=7).contains(&s.comparison)
    {
        0x80
    } else {
        0
    };
    let border = [[0.0f32, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]][s.border.min(2) as usize];
    [
        s.filter | compare_filter,
        s.address[0],
        s.address[1],
        s.address[2],
        s.mip_lod_bias.to_bits(),
        s.max_anisotropy,
        s.comparison,
        border[0].to_bits(),
        border[1].to_bits(),
        border[2].to_bits(),
        border[3].to_bits(),
        s.min_lod.to_bits(),
        s.max_lod.to_bits(),
    ]
}

/// Writes the listed constant samplers the set does not hold yet.
pub(super) fn sync_constants(device: &super::Device) -> Result<(), String> {
    let list = constants().list.clone();
    let mut views = device.views.lock().unwrap_or_else(|e| e.into_inner());
    let b = views.bindless.as_mut().ok_or("native set unavailable")?;
    for (i, &w) in list.iter().enumerate().skip(b.constants.len()) {
        let sampler = super::descriptors::sampler(device, &constant_desc(w))
            .map_err(|e| format!("constant sampler {w:08x?}: {e:#}"))?;
        b.own.images.push((BINDING_SAMPLERS, CONSTANT_BASE + i as u32, vk::DescriptorImageInfo::default().sampler(sampler.handle)));
        b.constants.push(sampler);
    }
    b.flush();
    Ok(())
}

/// What a native program needs at dispatch, as the disk cache keeps it.
/// When backed by a disk `.owc` file (`cache_path`), `words` is dropped from
/// RAM and read on demand only while creating a Vulkan pipeline.
pub(crate) struct Prepared {
    pub(super) buffer_effects: OnceLock<BufferEffects>,
    pub(super) words: Vec<u32>,
    pub(super) word_count: usize,
    pub(super) threads: [u32; 3],
    pub(super) cache_path: Option<std::path::PathBuf>,
    pub(super) push: Vec<PushWord>,
    pub(super) push_dwords: u32,
    /// Static table reads: (user-data index, descriptor index).
    pub(super) table_uses: Vec<(u32, u32)>,
    pub(super) dynamic_tables: bool,
    /// 0 vertex, 1 pixel, 2 compute.
    pub(crate) stage: u32,
    pub(super) push_base: u32,
    pub(super) io_vars: Vec<(u32, bool, u32)>,
    pub(super) attributes: Vec<u8>,
    pub(super) colors: u8,
    pub(super) writes_depth: bool,
    /// Constant samplers: (slot, the console's words).
    pub(super) samplers: Vec<(u32, [u32; 4])>,
    /// Lowered mesh vertex metadata.
    pub(super) mesh: Option<crate::spirv::mesh::vertex::MeshMeta>,
    pub(super) mesh_replay: Option<crate::spirv::lower::mesh::Replay>,
}

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 3,
        RootType::ImmediateSampler => 4,
        RootType::ResourceHeap => 5,
        RootType::SamplerHeap => 6,
        RootType::Other(n) => 0x100 + n,
    }
}

fn root_type(c: u32) -> RootType {
    match c {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        3 => RootType::Table,
        4 => RootType::ImmediateSampler,
        5 => RootType::ResourceHeap,
        6 => RootType::SamplerHeap,
        n => RootType::Other(n.wrapping_sub(0x100)),
    }
}

/// The compiler that made a cached program (`build.rs`): it is used only
/// by the same compiler sources.
pub(crate) fn build_stamp() -> u64 {
    const STAMP: &str = env!("OLDWOLF_COMPILER_STAMP");
    static V: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let stamp = STAMP.parse::<u64>().unwrap_or(0) ^ 0x6f77_6e63_0001;
        if crate::spirv::repair_gaps() { stamp } else { stamp ^ 0x0000_006c_6567_6163 }
    })
}

/// The cache file of a graphics stage: the lists of programs translated in
/// another way and the second translation each have files of their own (the
/// names `load_program` gives them).
pub(crate) fn stage_file(hash: &str) -> String {
    let base = format!("{}{}{}{}{}{}", &hash[..32],
        if crate::spirv::waterfall_guard_key(hash).is_some() { ".wfg" } else { "" },
        if listed_wave_sections(hash) { ".ws" } else { "" },
        if listed_v2(hash) { V2_FILE } else { "" },
        if listed_bvh_miss(hash) { ".miss" } else { "" },
        match listed_ps_loop_guard(hash) {
            0 => String::new(),
            turns => format!(".lg-{turns}"),
        });
    let cmp_class = pic_cmp_class_stage(hash, &base);
    let base = if cmp_class { format!("{base}.pic-class") } else { base };
    let movrel = pic_movrel_stage(hash, &base);
    let base = if movrel { format!("{base}.pic-movrel") } else { base };
    format!("{base}.owc")
}

/// `OLDWOLF_TRANSLATION_CACHE_OVERLAY=<dir>[;<dir>...]`: searched in order
/// before the cache directory. Optional `OLDWOLF_PIC_OVERLAY=<dir>[;<dir>...]`
/// is prepended ahead of it so picture-fix overlays survive scripts that
/// overwrite `OW_EXTRA_OVERLAY`.
fn overlays() -> &'static [std::path::PathBuf] {
    static OVERLAY: OnceLock<Vec<std::path::PathBuf>> = OnceLock::new();
    OVERLAY.get_or_init(|| {
        let mut out = Vec::new();
        if let Some(pic) = std::env::var_os("OLDWOLF_PIC_OVERLAY").filter(|v| v != "0" && !v.is_empty()) {
            let paths: Vec<std::path::PathBuf> = std::env::split_paths(&pic).collect();
            eprintln!("oldwolf pic overlay | dirs={}", paths.len());
            out.extend(paths);
        }
        if let Some(v) = std::env::var_os("OLDWOLF_TRANSLATION_CACHE_OVERLAY").filter(|v| v != "0" && !v.is_empty()) {
            out.extend(std::env::split_paths(&v));
        }
        out
    })
}

/// Pure decision helper for `OLDWOLF_SPIRV_FAST`: selects an existing ready
/// `*.fast.owc` file (in `fast_dir_file`, `overlays`, or `dir`), or when
/// `build` is true (`OLDWOLF_SPIRV_FAST_BUILD=1` offline precompile) returns
/// the target build path in `dir`. When `build` is false (gameplay) and no
/// ready `*.fast.owc` exists on disk, returns `None` so the caller keeps the
/// program's exact live form without ever compiling at runtime.
fn resolve_fast_stage_path(
    dir: &std::path::Path,
    base_file: &str,
    fast_dir_file: Option<&std::path::Path>,
    overlays: &[std::path::PathBuf],
    listed: bool,
    build: bool,
) -> Option<std::path::PathBuf> {
    if !listed {
        return None;
    }
    if let Some(path) = fast_dir_file.filter(|p| p.is_file()) {
        return Some(path.to_path_buf());
    }
    let fast_file = format!("{}.fast.owc", base_file.trim_end_matches(".owc"));
    if let Some(path) = overlays.iter().map(|o| o.join(&fast_file)).find(|p| p.is_file()) {
        return Some(path);
    }
    let cache_path = dir.join(&fast_file);
    if cache_path.is_file() || build {
        return Some(cache_path);
    }
    None
}

/// Where the title would load a graphics stage's translation from.
pub(crate) fn stage_path(dir: &std::path::Path, hash: &str) -> std::path::PathBuf {
    if crate::programs::enabled() { return dir.join(crate::programs::Program::filename(hash)); }
    let file = stage_file(hash);
    if let Some(path) = resolve_fast_stage_path(
        dir,
        &file,
        fast_ready_file(hash).map(std::path::PathBuf::as_path),
        overlays(),
        listed_fast_lower(hash),
        fast_build_enabled(),
    ) {
        return path;
    }
    if let Some(path) = buffer_program(hash) {
        return path.clone();
    }
    overlays().iter().map(|overlay| overlay.join(&file)).find(|path| path.is_file())
        .unwrap_or_else(|| dir.join(&file))
}
enum V2 {
    None,
    All,
    Keys(std::collections::HashSet<String>),
}

/// In the names of the second translation's cache files: a hash of all of its
/// sources, so a change to it leaves the other programs' files valid.
const V2_FILE: &str = concat!(".v2-", env!("OLDWOLF_SPIRV_V2_STAMP"));

/// `OLDWOLF_SPIRV_V2=1`: every program goes through the second translation
/// (`spirv::v2`); `=<file>`: those on its lines `<16 or 32 hex key>`.
fn v2_programs() -> &'static V2 {
    static KEYS: OnceLock<V2> = OnceLock::new();
    KEYS.get_or_init(|| {
        let Some(path) = std::env::var_os("OLDWOLF_SPIRV_V2").filter(|v| !v.is_empty() && v != "0") else {
            return V2::None;
        };
        if path == "1" {
            eprintln!("oldwolf spirv v2 | every program, files *{V2_FILE}.owc");
            return V2::All;
        }
        let keys: std::collections::HashSet<String> = std::fs::read_to_string(&path).unwrap_or_default().lines()
            .filter_map(|line| line.split_whitespace().next())
            .filter(|key| key.len() >= 16 && key.bytes().all(|b| b.is_ascii_hexdigit()))
            .map(|key| key[..16].to_ascii_lowercase())
            .collect();
        eprintln!("oldwolf spirv v2 | listed={}, files *{V2_FILE}.owc", keys.len());
        V2::Keys(keys)
    })
}

/// `OLDWOLF_SPIRV_V4=<file>`: the programs on its lines (`<16 or 32 hex key>`) run
/// in the translation that reads buffers through set 1 (`buffer_views`), from the
/// ready files in `OLDWOLF_SPIRV_V4_DIR`. This exe cannot make such a file: a
/// program without one stays in the translation it has. A file in one of the
/// folders of `OLDWOLF_SPIRV_V4_FIRST` (`a;b`) goes before it, the last folder
/// before the others.
fn buffer_programs() -> &'static HashMap<String, std::path::PathBuf> {
    static FILES: OnceLock<HashMap<String, std::path::PathBuf>> = OnceLock::new();
    FILES.get_or_init(|| {
        let var = |name| std::env::var_os(name).filter(|v| !v.is_empty() && v != "0");
        let (Some(list), Some(dir)) = (var("OLDWOLF_SPIRV_V4"), var("OLDWOLF_SPIRV_V4_DIR")) else {
            return HashMap::new();
        };
        let text = std::fs::read_to_string(&list).unwrap_or_default();
        let listed: std::collections::HashSet<String> = text.lines()
            .filter_map(|line| line.split_whitespace().next()?.get(..16))
            .map(str::to_ascii_lowercase)
            .collect();
        // The most special file of a program is the right one: guarded loops, wave sections.
        let mut files: HashMap<String, (usize, std::path::PathBuf)> = HashMap::new();
        let first = var("OLDWOLF_SPIRV_V4_FIRST").map(|all| std::env::split_paths(&all).collect::<Vec<_>>()).unwrap_or_default();
        let paths = std::iter::once(std::path::PathBuf::from(&dir)).chain(first).enumerate().flat_map(|(at, dir)| {
            std::fs::read_dir(dir).into_iter().flatten().flatten().map(move |entry| (at, entry.path()))
        });
        for (at, path) in paths {
            let Some((key, kind)) = path.file_name().and_then(|name| name.to_str()).and_then(|name| name.split_once('.')) else { continue };
            let Some(rank) = [".v2-a11b5394.owc", ".wfg.v2-a11b5394.owc", ".ws.v2-a11b5394.owc", ".wfg.ws.v2-a11b5394.owc",
                ".ws.v2-a11b5394.wbound.owc"]
                .iter().position(|known| known[1..] == *kind) else { continue };
            let rank = rank + 16 * at;
            // Such a file has no form whose rays always miss.
            let Some(key) = key.get(..16).filter(|key| listed.contains(*key) && !listed_bvh_miss(key)) else { continue };
            if files.get(key).is_none_or(|(old, _)| *old < rank) {
                files.insert(key.to_owned(), (rank, path));
            }
        }
        let first = files.values().filter(|(rank, _)| *rank >= 16).count();
        eprintln!("oldwolf buffer programs | listed={} with a file={} of a folder before={first}", listed.len(), files.len());
        files.into_iter().map(|(key, (_, path))| (key, path)).collect()
    })
}

/// The volumes of light in water. The console turns all 64 lanes on for the
/// smallest and largest light of a wave; without wave sections an idle half of
/// it gave what the register held before, a part of a float, and that was the
/// end of a loop over words of lights: 34 million turns in the log of core2-162.
/// Likely why the card is reset when the camera goes under water.
fn lights_water(hash: &str) -> bool {
    const WATER: [&str; 6] = [
        "6f225b641c5b0708", "926c46bab3b86bd6", "6871d6e4b3ac9a10", "a10179ab7eda0dc3", "5dc3b25986622949",
        "e2ba7256e1b8061e",
    ];
    WATER.contains(&&hash[..16])
}

fn say_water(hash: &str, path: &std::path::Path, from: &str) {
    if lights_water(hash) {
        let file = path.file_name().unwrap_or_default().to_string_lossy();
        eprintln!("oldwolf water program | hash={} file={file} source={from}", &hash[..16]);
    }
}

/// The files themselves, for a build before the start.
pub(crate) fn buffer_program_files() -> Vec<std::path::PathBuf> {
    buffer_programs().values().cloned().collect()
}

fn buffer_program(hash: &str) -> Option<&'static std::path::PathBuf> {
    buffer_programs().get(&hash[..16])
}

/// Whether this run has programs that read buffers through set 1.
pub(crate) fn second_translation() -> bool {
    crate::programs::enabled() || !buffer_programs().is_empty()
        || !matches!(fast_lower_programs(), V2::None)
        || cfg!(test) && crate::spirv::v2()
}

fn listed_v2(hash: &str) -> bool {
    match v2_programs() {
        V2::None => false,
        V2::All => true,
        V2::Keys(keys) => keys.contains(&hash[..16]),
    }
}

/// Keeps a program the list of second translations does not know, in `seen`
/// next to the cache: what a run uses is what is worth translating, and part of
/// it is in no archive of the title.
pub(super) fn keep_unlisted(dir: &std::path::Path, hash: &str, container: &[u8]) {
    if !matches!(v2_programs(), V2::Keys(_)) || listed_v2(hash) {
        return;
    }
    let dir = dir.join("seen");
    let path = dir.join(format!("{}.dxbc", &hash[..32]));
    if !path.is_file()
        && let Err(error) = std::fs::create_dir_all(&dir).and_then(|()| std::fs::write(&path, container))
    {
        note("could not keep a program", format_args!("{}: {error}", path.display()));
    }
}

/// `f` with the translation switches the lists name for the program of `hash`.
pub(crate) fn as_listed<R>(hash: &str, f: impl FnOnce() -> R) -> R {
    let base = format!("{}{}{}{}", &hash[..32],
        if crate::spirv::waterfall_guard_key(hash).is_some() { ".wfg" } else { "" },
        if listed_wave_sections(hash) { ".ws" } else { "" },
        if listed_v2(hash) { V2_FILE } else { "" });
    let cmp_class = pic_cmp_class_stage(hash, &base);
    let base2 = if cmp_class { format!("{base}.pic-class") } else { base };
    let movrel = pic_movrel_stage(hash, &base2);
    let fast = listed_fast_lower(hash);
    crate::spirv::with_v2(listed_v2(hash), || {
        crate::spirv::with_wave_sections(listed_wave_sections(hash), || {
            crate::spirv::with_fast_lower(fast, || {
                crate::spirv::with_pic_cmp_class_bits(cmp_class, || {
                    crate::spirv::with_pic_movrel_span(movrel, f)
                })
            })
        })
    })
}

fn fast_build_enabled() -> bool {
    static BUILD: OnceLock<bool> = OnceLock::new();
    *BUILD.get_or_init(|| {
        std::env::var_os("OLDWOLF_SPIRV_FAST_BUILD").is_some_and(|v| v == "1")
    })
}

/// `OLDWOLF_SPIRV_FAST_DIR=<dir>[;<dir>...]`: ready precompiled `*.fast.owc`
/// files indexed by 16-hex key prefix (only for keys enabled by
/// `OLDWOLF_SPIRV_FAST`). In gameplay (`OLDWOLF_SPIRV_FAST_BUILD` unset/0), a
/// listed program without a ready `*.fast.owc` file transparently keeps its
/// live form (`buffer_program` / live `.owc`) so the user never waits for a
/// runtime compile.
fn fast_ready_files() -> &'static HashMap<String, std::path::PathBuf> {
    static FILES: OnceLock<HashMap<String, std::path::PathBuf>> = OnceLock::new();
    FILES.get_or_init(|| {
        if matches!(fast_lower_programs(), V2::None) {
            return HashMap::new();
        }
        let Some(dirs) = std::env::var_os("OLDWOLF_SPIRV_FAST_DIR").filter(|v| !v.is_empty() && v != "0") else {
            return HashMap::new();
        };
        let mut files: HashMap<String, std::path::PathBuf> = HashMap::new();
        for dir in std::env::split_paths(&dirs) {
            for entry in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
                let path = entry.path();
                let Some(name) = path.file_name().and_then(|n| n.to_str()) else { continue };
                if !name.ends_with(".fast.owc") {
                    continue;
                }
                let Some(key) = name.split('.').next().and_then(|k| k.get(..16)) else { continue };
                let key = key.to_ascii_lowercase();
                if key.bytes().all(|b| b.is_ascii_hexdigit()) && listed_fast_lower(&key) {
                    files.insert(key, path);
                }
            }
        }
        eprintln!(
            "oldwolf spirv fast | ready_dir_files={} build={}",
            files.len(),
            fast_build_enabled()
        );
        files
    })
}

fn fast_ready_file(hash: &str) -> Option<&'static std::path::PathBuf> {
    hash.get(..16).and_then(|k| fast_ready_files().get(k))
}

fn fast_lower_programs() -> &'static V2 {
    static KEYS: OnceLock<V2> = OnceLock::new();
    KEYS.get_or_init(|| {
        let Some(path) = std::env::var_os("OLDWOLF_SPIRV_FAST").filter(|v| !v.is_empty() && v != "0") else {
            return V2::None;
        };
        if path == "1" {
            eprintln!("oldwolf spirv fast | every program, files *.fast.owc, build={}", fast_build_enabled());
            return V2::All;
        }
        let keys: std::collections::HashSet<String> = std::fs::read_to_string(&path).unwrap_or_default().lines()
            .filter_map(|line| line.split_whitespace().next())
            .filter(|key| key.len() >= 16 && key.bytes().all(|b| b.is_ascii_hexdigit()))
            .map(|key| key[..16].to_ascii_lowercase())
            .collect();
        eprintln!("oldwolf spirv fast | listed={}, files *.fast.owc, build={}", keys.len(), fast_build_enabled());
        V2::Keys(keys)
    })
}

fn listed_fast_lower(hash: &str) -> bool {
    match fast_lower_programs() {
        V2::None => false,
        V2::All => true,
        V2::Keys(keys) => keys.contains(&hash[..16]),
    }
}

enum PicScope {
    None,
    Auto,
    Keys(std::collections::HashSet<String>),
}

fn load_pic_scope(env_name: &str, label: &str, suffix: &str) -> PicScope {
    let Some(val) = std::env::var_os(env_name).filter(|v| !v.is_empty() && v != "0") else {
        return PicScope::None;
    };
    if val == "1" {
        eprintln!("oldwolf pic {label} | mode=auto files=*{suffix}.owc");
        return PicScope::Auto;
    }
    let keys: std::collections::HashSet<String> = std::fs::read_to_string(&val)
        .unwrap_or_default()
        .lines()
        .filter_map(|line| line.split_whitespace().next())
        .filter(|key| key.len() >= 16 && key.bytes().all(|b| b.is_ascii_hexdigit()))
        .map(|key| key[..16].to_ascii_lowercase())
        .collect();
    eprintln!("oldwolf pic {label} | listed={} files=*{suffix}.owc", keys.len());
    PicScope::Keys(keys)
}

fn pic_cmp_class_scope() -> &'static PicScope {
    static SCOPE: OnceLock<PicScope> = OnceLock::new();
    SCOPE.get_or_init(|| load_pic_scope("OLDWOLF_PIC_CMP_CLASS_BITS", "cmp_class_bits", ".pic-class"))
}

fn pic_movrel_scope() -> &'static PicScope {
    static SCOPE: OnceLock<PicScope> = OnceLock::new();
    SCOPE.get_or_init(|| load_pic_scope("OLDWOLF_PIC_MOVREL_SPAN", "movrel_span", ".pic-movrel"))
}

fn overlay_has(file: &str) -> bool {
    overlays().iter().any(|overlay| overlay.join(file).is_file())
}

fn pic_cmp_class_stage(hash: &str, base: &str) -> bool {
    match pic_cmp_class_scope() {
        PicScope::None => false,
        PicScope::Keys(keys) => keys.contains(&hash[..16]),
        PicScope::Auto => overlay_has(&format!("{base}.pic-class.owc")),
    }
}

fn pic_movrel_stage(hash: &str, base: &str) -> bool {
    match pic_movrel_scope() {
        PicScope::None => false,
        PicScope::Keys(keys) => keys.contains(&hash[..16]),
        PicScope::Auto => overlay_has(&format!("{base}.pic-movrel.owc")),
    }
}

fn pic_cmp_class_for(hash: &str, base: &str, container: &[u8]) -> bool {
    match pic_cmp_class_scope() {
        PicScope::None => false,
        PicScope::Keys(keys) => keys.contains(&hash[..16]),
        PicScope::Auto => {
            overlay_has(&format!("{base}.pic-class.owc"))
                || victory_shader::container_needs_pic_cmp_class_bits(container)
        }
    }
}

fn pic_movrel_for(hash: &str, base: &str, container: &[u8]) -> bool {
    match pic_movrel_scope() {
        PicScope::None => false,
        PicScope::Keys(keys) => keys.contains(&hash[..16]),
        PicScope::Auto => {
            overlay_has(&format!("{base}.pic-movrel.owc"))
                || victory_shader::container_needs_pic_movrel_span(container)
        }
    }
}

/// `OLDWOLF_WAVE_SECTION_KEYS=<file>`: lines `<16 or 32 hex key>` of programs
/// whose whole-wave sections become subgroup reductions
/// (`spirv::wave_sections`), each in a file of its own: `<key>[.wfg].ws.owc`.
pub(crate) fn listed_wave_sections(hash: &str) -> bool {
    static AS_LISTED: OnceLock<bool> = OnceLock::new();
    let as_listed = *AS_LISTED.get_or_init(|| std::env::var_os("OLDWOLF_WATER_SECTIONS").is_some_and(|v| v == "0"));
    // e2ba7256 lights water too, but its sections are not translated yet.
    if !as_listed && lights_water(hash) && &hash[..16] != "e2ba7256e1b8061e" {
        return true;
    }
    static KEYS: OnceLock<std::collections::HashSet<String>> = OnceLock::new();
    let keys = KEYS.get_or_init(|| {
        let Some(path) = std::env::var_os("OLDWOLF_WAVE_SECTION_KEYS").filter(|v| !v.is_empty() && v != "0") else {
            return Default::default();
        };
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        let keys: std::collections::HashSet<String> = text.lines()
            .filter_map(|line| line.split_whitespace().next())
            .filter(|key| key.len() >= 16 && key.bytes().all(|b| b.is_ascii_hexdigit()))
            .map(|key| key[..16].to_ascii_lowercase())
            .collect();
        eprintln!("oldwolf wave sections | listed={}", keys.len());
        keys
    });
    keys.contains(&hash[..16])
}

/// `OLDWOLF_BVH_MISS_KEYS=<file>`: lines `<16 or 32 hex key>` of programs
/// whose ray-tracing node tests always miss (`spirv::bvh_miss`): every ray
/// ends unoccluded, as on a host without ray tracing. Each in a file of its
/// own: `<key>[...].miss.owc`.
fn listed_bvh_miss(hash: &str) -> bool {
    static KEYS: OnceLock<std::collections::HashSet<String>> = OnceLock::new();
    let keys = KEYS.get_or_init(|| {
        let Some(path) = std::env::var_os("OLDWOLF_BVH_MISS_KEYS").filter(|v| !v.is_empty() && v != "0") else {
            return Default::default();
        };
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        let keys: std::collections::HashSet<String> = text.lines()
            .filter_map(|line| line.split_whitespace().next())
            .filter(|key| key.len() >= 16 && key.bytes().all(|b| b.is_ascii_hexdigit()))
            .map(|key| key[..16].to_ascii_lowercase())
            .collect();
        eprintln!("oldwolf bvh miss | listed={}", keys.len());
        keys
    });
    keys.contains(&hash[..16]) && !super::own_memory::real_rays(hash)
}

/// `OLDWOLF_WORLD_LOOP_LIMIT_KEYS=<file>`: lines `<16 or 32 hex key> [turns]`
/// (default 8192) of barrier-free compute programs whose loop counts come
/// from float math on buffer data: a zero divisor makes ~4.29e9 turns (fps22
/// TDR, cs 03447d65). Loaded as `<key>.loop-N.owc` (`spirv::world_loop_limit`
/// form). Kept outside `spirv` so the compiler stamp does not change.
fn listed_loop_limit(hash: &str) -> u32 {
    static KEYS: OnceLock<std::collections::HashMap<String, u32>> = OnceLock::new();
    let keys = KEYS.get_or_init(|| {
        let Some(path) = std::env::var_os("OLDWOLF_WORLD_LOOP_LIMIT_KEYS").filter(|v| !v.is_empty() && v != "0") else {
            return Default::default();
        };
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        let keys: std::collections::HashMap<String, u32> = text.lines().filter_map(|line| {
            let mut it = line.split_whitespace();
            let key = it.next()?.to_ascii_lowercase();
            let turns = it.next().and_then(|n| n.parse().ok()).filter(|&n| n > 0).unwrap_or(8192);
            (key.len() >= 16 && key.bytes().all(|b| b.is_ascii_hexdigit())).then(|| (key[..16].to_owned(), turns))
        }).collect();
        eprintln!("oldwolf world loop limit keys | file={} keys={}", std::path::Path::new(&path).display(), keys.len());
        keys
    });
    hash.get(..16).and_then(|k| keys.get(k)).copied().unwrap_or(0)
}

/// `OLDWOLF_PS_LOOP_GUARD_KEYS=<file>`: lines `<16 or 32 hex key> [turns]`
/// (default 1024) of pixel shaders whose loops all get a turn counter and
/// leave after `turns` (`spirv::ps_loop_guard`). PS_AlphaPrepass 629743ca:
/// its cascade search is bounded only by title data (`cb[1836] - 1`, 0 ->
/// 0xFFFFFFFF; fps26/fps29 TDR). Loaded as `<key>.lg-N.owc`. Kept outside
/// `spirv` so the compiler stamp does not change.
fn listed_ps_loop_guard(hash: &str) -> u32 {
    static KEYS: OnceLock<std::collections::HashMap<String, u32>> = OnceLock::new();
    let keys = KEYS.get_or_init(|| {
        let Some(path) = std::env::var_os("OLDWOLF_PS_LOOP_GUARD_KEYS").filter(|v| !v.is_empty() && v != "0") else {
            return Default::default();
        };
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        let keys = parse_ps_loop_guard_keys(&text);
        eprintln!("oldwolf ps loop guard keys | file={} keys={}", std::path::Path::new(&path).display(), keys.len());
        keys
    });
    hash.get(..16).and_then(|k| keys.get(k)).copied().unwrap_or(0)
}

fn parse_ps_loop_guard_keys(text: &str) -> std::collections::HashMap<String, u32> {
    text.lines().filter_map(|line| {
        let mut it = line.split_whitespace();
        let key = it.next()?.to_ascii_lowercase();
        let turns = it.next().and_then(|n| n.parse().ok()).filter(|&n| n > 0).unwrap_or(1024);
        (key.len() >= 16 && key.bytes().all(|b| b.is_ascii_hexdigit())).then(|| (key[..16].to_owned(), turns))
    }).collect()
}

#[test]
fn ps_loop_guard_keys_parse() {
    let keys = parse_ps_loop_guard_keys("629743ca412296d40b654c29362d8cc4\n# note\nABCDEF0123456789 300\nzz 5\n0c6c5a3a 9\n");
    assert_eq!(keys.len(), 2);
    assert_eq!(keys["629743ca412296d4"], 1024);
    assert_eq!(keys["abcdef0123456789"], 300);
}

/// An explicitly selected legacy cache written by an earlier build using
/// this file format. Only the legacy shader path can reuse these artifacts.
fn legacy_cache_stamp() -> Option<u64> {
    static STAMP: OnceLock<Option<u64>> = OnceLock::new();
    if crate::spirv::lean_compute() {
        return None;
    }
    *STAMP.get_or_init(|| {
        let value = std::env::var("OLDWOLF_LEGACY_CACHE_STAMP").ok()?;
        u64::from_str_radix(&value, 16).ok()
    })
}

fn is_compatible_cache_stamp(stamp: u64) -> bool {
    static STAMPS: OnceLock<Vec<u64>> = OnceLock::new();
    if crate::spirv::lean_compute() {
        return false;
    }
    STAMPS
        .get_or_init(|| {
            let mut out = Vec::new();
            for var in ["OLDWOLF_COMPAT_TRANSLATION_STAMP", "OLDWOLF_EXTRA_COMPAT_STAMPS"] {
                if let Ok(raw) = std::env::var(var) {
                    for part in raw.split(',') {
                        let s = part.trim().trim_start_matches("0x");
                        if let Ok(v) = u64::from_str_radix(s, 16) {
                            out.push(v);
                        }
                    }
                }
            }
            out
        })
        .contains(&stamp)
}

pub(crate) fn compute_pipeline_flags() -> vk::PipelineCreateFlags {
    static FAST_PSO: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *FAST_PSO.get_or_init(|| std::env::var_os("OLDWOLF_COMPUTE_FAST_PSO").is_some_and(|value| value == "1")) {
        vk::PipelineCreateFlags::DISABLE_OPTIMIZATION
    } else {
        vk::PipelineCreateFlags::empty()
    }
}

const OK_MAGIC: u32 = u32::from_le_bytes(*b"OWN4");
const FAIL_MAGIC: u32 = u32::from_le_bytes(*b"OWNF");

fn encode_const_expr(w: &mut Vec<u32>, e: crate::spirv::mesh::vertex::ConstExpr) {
    w.extend([
        u32::from(e.slot),
        e.dword,
        u32::from(e.rshift),
        e.mask,
        u32::from(e.lshift),
        e.add,
    ]);
}

fn decode_const_expr(next: &mut impl FnMut() -> Option<u32>) -> Option<crate::spirv::mesh::vertex::ConstExpr> {
    Some(crate::spirv::mesh::vertex::ConstExpr {
        slot: next()? as u8,
        dword: next()?,
        rshift: next()? as u8,
        mask: next()?,
        lshift: next()? as u8,
        add: next()?,
    })
}

fn encode_mesh_desc(w: &mut Vec<u32>, d: crate::spirv::mesh::vertex::MeshDescriptor) {
    use crate::spirv::mesh::vertex::MeshDescriptor;
    match d {
        MeshDescriptor::Table { slot, byte_offset } => w.extend([0, u32::from(slot), byte_offset]),
        MeshDescriptor::Heap { byte_offset } => w.extend([1, byte_offset]),
        MeshDescriptor::Indexed { table_slot, heap, expr, byte_offset } => {
            w.extend([2, u32::from(table_slot), u32::from(heap), byte_offset]);
            encode_const_expr(w, expr);
        }
    }
}

fn decode_mesh_desc(next: &mut impl FnMut() -> Option<u32>) -> Option<crate::spirv::mesh::vertex::MeshDescriptor> {
    use crate::spirv::mesh::vertex::MeshDescriptor;
    match next()? {
        0 => Some(MeshDescriptor::Table { slot: next()? as u8, byte_offset: next()? }),
        1 => Some(MeshDescriptor::Heap { byte_offset: next()? }),
        2 => {
            let table_slot = next()? as u8;
            let heap = next()? != 0;
            let byte_offset = next()?;
            let expr = decode_const_expr(next)?;
            Some(MeshDescriptor::Indexed { table_slot, heap, expr, byte_offset })
        }
        _ => None,
    }
}

fn encode_list_source(w: &mut Vec<u32>, l: crate::spirv::mesh::vertex::ListSource) {
    encode_mesh_desc(w, l.descriptor);
    match l.base_elem {
        None => w.push(0),
        Some(e) => {
            w.push(1);
            encode_const_expr(w, e);
        }
    }
    w.extend([l.base_const, l.entry_mask]);
}

fn decode_list_source(next: &mut impl FnMut() -> Option<u32>) -> Option<crate::spirv::mesh::vertex::ListSource> {
    let descriptor = decode_mesh_desc(next)?;
    let base_elem = match next()? {
        0 => None,
        1 => Some(decode_const_expr(next)?),
        _ => return None,
    };
    Some(crate::spirv::mesh::vertex::ListSource {
        descriptor,
        base_elem,
        base_const: next()?,
        entry_mask: next()?,
    })
}

fn encode_mesh_meta(w: &mut Vec<u32>, meta: Option<crate::spirv::mesh::vertex::MeshMeta>) {
    use crate::spirv::mesh::vertex::MeshSelection;
    let Some(m) = meta else {
        w.push(0);
        return;
    };
    w.push(1);
    encode_mesh_desc(w, m.topology);
    match m.selection {
        MeshSelection::Direct => w.push(0),
        MeshSelection::DirectMod => w.push(3),
        MeshSelection::Copies(c) => {
            w.extend([4, u32::from(c.slot), c.dword, u32::from(c.lists.is_some())]);
            if let Some(lists) = c.lists {
                encode_list_source(w, lists.near);
                encode_mesh_desc(w, lists.record);
                encode_const_expr(w, lists.record_at);
                encode_mesh_desc(w, lists.index);
                w.push(lists.index_at);
            }
        }
        MeshSelection::List(list) => {
            w.push(1);
            encode_list_source(w, list);
        }
        MeshSelection::FlaggedList { flag_slot, flag_dword, flag_mask, list_when_nonzero, direct_mod, list } => {
            w.extend([
                2,
                u32::from(flag_slot),
                flag_dword,
                flag_mask,
                u32::from(list_when_nonzero) | (u32::from(direct_mod) << 1),
            ]);
            encode_list_source(w, list);
        }
    }
}

fn decode_mesh_meta(next: &mut impl FnMut() -> Option<u32>) -> Option<Option<crate::spirv::mesh::vertex::MeshMeta>> {
    use crate::spirv::mesh::vertex::{MeshMeta, MeshSelection};
    match next()? {
        0 => Some(None),
        1 => {
            let topology = decode_mesh_desc(next)?;
            let selection = match next()? {
                0 => MeshSelection::Direct,
                3 => MeshSelection::DirectMod,
                4 => {
                    use crate::spirv::mesh::vertex::copies::{Copies, CopyLists};
                    MeshSelection::Copies(Copies {
                        slot: next()? as u8,
                        dword: next()?,
                        lists: match next()? {
                            0 => None,
                            1 => Some(CopyLists {
                                near: decode_list_source(next)?,
                                record: decode_mesh_desc(next)?,
                                record_at: decode_const_expr(next)?,
                                index: decode_mesh_desc(next)?,
                                index_at: next()?,
                            }),
                            _ => return None,
                        },
                    })
                }
                1 => MeshSelection::List(decode_list_source(next)?),
                2 => {
                    let flag_slot = next()? as u8;
                    let flag_dword = next()?;
                    let flag_mask = next()?;
                    let flags = next()?;
                    MeshSelection::FlaggedList {
                        flag_slot,
                        flag_dword,
                        flag_mask,
                        list_when_nonzero: flags & 1 != 0,
                        direct_mod: flags & 2 != 0,
                        list: decode_list_source(next)?,
                    }
                }
                _ => return None,
            };
            Some(Some(MeshMeta { topology, selection }))
        }
        _ => None,
    }
}

const TAA_KEY: &str = "22f4971293b8fdcc8aa4a09bc76fc61b";
const TAA_FAST_B3: &str = "0419ea5014f35eed1c003304f2439e110a71323c745173ddd68215484be9f6b9";
const TAA_TILE_B3: &str = "a9f0ff776f1180df633aa360e66ceaf9d21206d63d58252204d5a79c7aa0e327";

impl Prepared {
    // Only a ready FAST hit may opt into the independently verified TAA2
    // sidecar. No compilation, cache writes or alternate shader lookup here.
    fn with_taa_tile(mut self, hash: &str, path: std::path::PathBuf) -> Self {
        if hash.starts_with(TAA_KEY)
            && std::env::var_os("OLDWOLF_TAA_TILE").is_some_and(|v| v == "1")
            && !fast_build_enabled()
            && path.to_str().is_some_and(|p| p.ends_with(".fast.owc"))
        {
            match Self::taa_sidecar(&path) {
                Some(tile) => {
                    eprintln!("oldwolf taa tile | {TAA_KEY} selected {}", tile.cached_path().unwrap().display());
                    return tile;
                }
                None => eprintln!("oldwolf taa tile | missing or mismatched pair, keeping {}", path.display()),
            }
        }
        self.cache_path = Some(path);
        self
    }

    fn taa_sidecar(path: &std::path::Path) -> Option<Self> {
        let stem = path.file_name()?.to_str()?.strip_suffix(".fast.owc")?;
        if stem.split('.').next()? != TAA_KEY {
            return None;
        }
        let tile = path.with_file_name(format!("{stem}.taa-tile-v1.owc"));
        let source = std::fs::read(path).ok()?;
        let bytes = std::fs::read(&tile).ok()?;
        // Pin metadata AND instructions. A different translator, layout or
        // damaged file must use the original. compute_key hashes the new words.
        if blake3::hash(&source).to_hex().as_str() != TAA_FAST_B3
            || blake3::hash(&bytes).to_hex().as_str() != TAA_TILE_B3
        {
            return None;
        }
        let words: Vec<_> = bytes.chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        let mut p = Self::decode(words.iter().copied(), words.len())?.ok()?;
        p.words = words[words.len().checked_sub(p.word_count)?..].to_vec();
        if crate::gpu::validation_fixes() {
            crate::spirv::validation::repair_cached(&mut p.words);
        }
        p.cache_path = Some(tile);
        Some(p)
    }

    fn encode(&self) -> Vec<u32> {
        let mut w = vec![OK_MAGIC, build_stamp() as u32, (build_stamp() >> 32) as u32, self.push_dwords];
        w.push(self.push.len() as u32);
        for p in &self.push {
            w.extend([p.index, u32::from(p.slot), root_code(p.root), p.dword, p.offset]);
        }
        w.push(self.table_uses.len() as u32);
        for &(a, b) in &self.table_uses {
            w.extend([a, b]);
        }
        w.push(u32::from(self.dynamic_tables));
        w.extend([self.stage, self.push_base, u32::from(self.colors), u32::from(self.writes_depth)]);
        w.push(self.io_vars.len() as u32);
        for &(id, input, row) in &self.io_vars {
            w.extend([id, u32::from(input), row]);
        }
        w.push(self.attributes.len() as u32);
        w.extend(self.attributes.iter().map(|&a| u32::from(a)));
        w.push(self.samplers.len() as u32);
        for (slot, s) in &self.samplers {
            w.push(*slot);
            w.extend(s);
        }
        encode_mesh_meta(&mut w, self.mesh);
        if let Some(m) = self.mesh_replay {
            w.extend([m.vertices, m.primitives, m.vertex_bytes]);
        } else {
            w.push(0);
        }
        w.push(self.words.len() as u32);
        w.extend(&self.words);
        w
    }

    /// Read the metadata of a cached program. The SPIR-V body is read only
    /// when the pipeline worker needs it.
    fn decode(mut words: impl Iterator<Item = u32>, file_words: usize) -> Option<Result<Self, String>> {
        let magic = words.next()?;
        let lo = words.next()?;
        let hi = words.next()?;
        let stamp = u64::from(lo) | (u64::from(hi) << 32);
        if stamp != build_stamp() && legacy_cache_stamp() != Some(stamp) && !is_compatible_cache_stamp(stamp) {
            return None;
        }
        if magic == FAIL_MAGIC {
            let bytes: Vec<u8> = words.flat_map(u32::to_le_bytes).collect();
            let reason = String::from_utf8_lossy(&bytes).trim_end_matches('\0').to_owned();
            static RETRY_ROOT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            static RETRY_SCALAR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let retry_root = *RETRY_ROOT.get_or_init(|| std::env::var_os("OLDWOLF_FSPX_ROOT_CONSTANTS").is_none_or(|v| v != "0"))
                && reason.contains("an FSPX resource of an unknown root type");
            let retry_scalar = *RETRY_SCALAR.get_or_init(|| std::env::var_os("OLDWOLF_GFX10_SCALAR_PACK_OPS").is_none_or(|v| v != "0"))
                && ["s_bfm_b64", "s_pack_ll_b32_b16", "s_pack_lh_b32_b16", "s_pack_hh_b32_b16", "s_bitreplicate_b64_b32"]
                    .iter().any(|gap| reason.contains(gap));
            let retry_other = crate::spirv::repair_gaps()
                && ["a lane mask read as data", "a value from a path not lowered", "v_dot4c_i32_i8", "v_dot4_i32_i8"]
                    .iter().any(|gap| reason.contains(gap));
            let retry_value = crate::spirv::lower::compute_value_fixes()
                && (reason.contains("a system value") || reason.contains("v_ldexp_f32"));
            let retry_pipe1 = ["a compressed export", "a 16-bit read of a 32-bit input", "32-bit interpolation of a 16-bit input", "an address not from a root parameter", "an address in an SGPR that is no root parameter"]
                .iter().any(|gap| reason.contains(gap));
            if stamp != build_stamp() && (retry_root || retry_scalar || retry_other || retry_value || retry_pipe1) {
                return None;
            }
            return Some(Err(reason));
        }
        if magic != OK_MAGIC {
            return None;
        }
        let mut at = 3usize;
        let mut next = || {
            let v = words.next()?;
            at += 1;
            Some(v)
        };
        let push_dwords = next()?;
        let n = next()? as usize;
        let mut push = Vec::with_capacity(n);
        for _ in 0..n {
            let (index, slot, root, dword, offset) = (next()?, next()?, next()?, next()?, next()?);
            push.push(PushWord { index, slot: slot as u8, root: root_type(root), dword, offset });
        }
        let n = next()? as usize;
        let mut table_uses = Vec::with_capacity(n);
        for _ in 0..n {
            table_uses.push((next()?, next()?));
        }
        let dynamic_tables = next()? != 0;
        let (stage, push_base, colors, writes_depth) = (next()?, next()?, next()? as u8, next()? != 0);
        let n = next()? as usize;
        let mut io_vars = Vec::with_capacity(n);
        for _ in 0..n {
            io_vars.push((next()?, next()? != 0, next()?));
        }
        let n = next()? as usize;
        let attributes = (0..n).map(|_| next().map(|a| a as u8)).collect::<Option<Vec<u8>>>()?;
        let n = next()? as usize;
        let mut samplers = Vec::with_capacity(n);
        for _ in 0..n {
            let slot = next()?;
            let s = [next()?, next()?, next()?, next()?];
            // A list that lost this sampler's line: compile again.
            if constant_slot(s) != Some(slot) {
                return None;
            }
            samplers.push((slot, s));
        }
        let mesh = decode_mesh_meta(&mut next)?;
        let vertices = next()?;
        let mesh_replay = if vertices == 0 {
            None
        } else {
            Some(crate::spirv::lower::mesh::Replay {
                vertices,
                primitives: next()?,
                vertex_bytes: next()?,
            })
        };
        let n = next()? as usize;
        if at.checked_add(n)? != file_words {
            return None;
        }
        let threads = if stamp != build_stamp() && crate::spirv::lower::d16_int_fix() {
            let (threads, needs_d16_recompile) = scan_legacy_d16_and_local_size(words.take(n));
            if needs_d16_recompile {
                return None;
            }
            threads
        } else {
            local_size_from_words(words.take(n))
        };
        Some(Ok(Self {
            buffer_effects: OnceLock::new(),
            words: Vec::new(),
            word_count: n,
            threads,
            cache_path: None,
            push,
            push_dwords,
            table_uses,
            dynamic_tables,
            stage,
            push_base,
            io_vars,
            attributes,
            colors,
            writes_depth,
            samplers,
            mesh,
            mesh_replay,
        }))
    }

    #[cfg(test)]
    fn compile(container: &[u8]) -> Result<Self, String> {
        Self::compile_variant(container, 0)
    }

    #[cfg(test)]
    fn compile_variant(container: &[u8], loop_limit: u32) -> Result<Self, String> {
        Self::compile_variant_with(container, loop_limit, None)
    }

    /// `flatten`: `Some` for a guarded waterfall re-translation
    /// (`spirv::waterfall_guard_key`), with its flattening choice.
    fn compile_variant_with(container: &[u8], loop_limit: u32, flatten: Option<bool>) -> Result<Self, String> {
        let mut slot = |w: [u32; 4]| constant_slot(w).unwrap_or(u32::MAX);
        let c = if let Some(flatten) = flatten {
            crate::spirv::lower::compile_with_options(container, &mut slot, loop_limit, flatten)?
        } else if loop_limit == 0 {
            crate::spirv::lower::compile(container, &mut slot)?
        } else {
            crate::spirv::lower::compile_with_loop_limit(container, &mut slot, loop_limit)?
        };
        Self::from_compiled(c)
    }

    fn from_compiled(c: crate::spirv::lower::Compiled) -> Result<Self, String> {
        if c.samplers.iter().any(|s| s.0 == u32::MAX) {
            return Err(format!("more than {CONSTANT_SAMPLERS} constant samplers"));
        }
        use victory_shader::native::HwStage;
        let stage = match c.stage {
            HwStage::Vs => 0,
            HwStage::Ps => 1,
            _ => 2,
        };
        let mut push = c.push;
        push.sort_unstable_by_key(|p| p.index);
        push.dedup_by_key(|p| p.index);
        let word_count = c.words.len();
        let threads = local_size(&c.words);
        Ok(Self {
            buffer_effects: OnceLock::new(),
            words: c.words,
            word_count,
            threads,
            cache_path: None,
            push,
            push_dwords: c.push_dwords,
            table_uses: c.table_uses,
            dynamic_tables: c.dynamic_tables,
            stage,
            push_base: c.push_base,
            io_vars: c.io_vars,
            attributes: c.attributes,
            colors: c.colors,
            writes_depth: c.writes_depth,
            samplers: c.samplers,
            mesh: c.mesh,
            mesh_replay: c.mesh_replay,
        })
    }

    /// Reads SPIR-V words from the tail of a cached `.owc` file on demand.
    pub(crate) fn read_cached_words(path: &std::path::Path, word_count: usize) -> Result<Vec<u32>, String> {
        use std::io::{Read, Seek, SeekFrom};
        let byte_len = word_count
            .checked_mul(4)
            .ok_or_else(|| "cached SPIR-V length overflow".to_owned())?;
        let mut f = std::fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        f.seek(SeekFrom::End(-(byte_len as i64)))
            .map_err(|e| format!("seek {}: {e}", path.display()))?;
        let mut bytes = vec![0u8; byte_len];
        f.read_exact(&mut bytes)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        let mut words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        if words.first().copied() != Some(0x0723_0203) {
            return Err(format!("invalid cached SPIR-V magic in {}", path.display()));
        }
        if crate::gpu::validation_fixes() {
            crate::spirv::validation::repair_cached(&mut words);
        }
        Ok(words)
    }

    /// Returns SPIR-V words for Vulkan pipeline creation, loading from the disk
    /// `.owc` cache if they were dropped from RAM.
    pub(crate) fn load_words(&self) -> Result<Vec<u32>, String> {
        let words = if !self.words.is_empty() {
            self.words.clone()
        } else {
            let path = self.cache_path.as_deref().ok_or_else(|| "SPIR-V words unavailable".to_owned())?;
            Self::read_cached_words(path, self.word_count)?
        };
        if crate::copy_backing::enabled() {
            self.buffer_effects
                .get_or_init(|| BufferEffects::from_spirv(&words, self.mesh_replay.is_some()));
        }
        Ok(words)
    }

    pub(crate) fn word_count(&self) -> usize {
        self.word_count
    }

    pub(crate) fn cached_path(&self) -> Option<&std::path::Path> {
        self.cache_path.as_deref()
    }

    /// What it takes and hands over, as (input, location) in order. None if two
    /// of its variables share a place, so that the place does not name one.
    fn io_places(&self) -> Option<Vec<(bool, u32)>> {
        let mut places: Vec<_> = self.io_vars.iter().map(|v| (v.1, v.2)).collect();
        places.sort_unstable();
        places.windows(2).all(|w| w[0] != w[1]).then_some(places)
    }

    /// Whether a pipeline made with `other` in this one's place gets all it
    /// reads: the descriptors, the root words and what the stages hand over.
    /// The root words may stand elsewhere: which one of `other` is which one
    /// here, for [`remap_push_indices`]. Empty when all are in their places.
    pub(super) fn fits(&self, other: &Self) -> Option<Vec<(u32, u32)>> {
        let same = self.stage == other.stage
            && (self.dynamic_tables || !other.dynamic_tables)
            && self.io_places().is_some_and(|own| Some(own) == other.io_places())
            && self.colors == other.colors
            && self.writes_depth == other.writes_depth
            // Each constant sampler has its own place, whichever program names it.
            && other.samplers.iter().all(|s| self.samplers.contains(s));
        if !same {
            return None;
        }
        let mut here = std::collections::HashMap::new();
        for p in &other.push {
            let own = self.push.iter().find(|q| (q.slot, q.root, q.dword, q.offset) == (p.slot, p.root, p.dword, p.offset))?;
            here.insert(p.index, own.index);
        }
        if !other.table_uses.iter().all(|&(i, at)| here.get(&i).is_some_and(|&own| self.table_uses.contains(&(own, at)))) {
            return None;
        }
        let mut moved: Vec<_> = here.into_iter().map(|(i, own)| (other.push_base + i, self.push_base + own)).collect();
        moved.sort_unstable();
        if moved.iter().all(|(from, to)| from == to) {
            moved.clear();
        }
        Some(moved)
    }

    /// Read shader metadata for the offline graphics PSO builder.
    pub(crate) fn load_cached_file(path: &std::path::Path) -> Option<Result<Self, String>> {
        Self::read_metadata(path).map(|entry| entry.map(|mut program| {
            program.cache_path = Some(path.to_path_buf());
            program
        }))
    }

    #[cfg(test)]
    pub(crate) fn replace_words(&mut self, words: Vec<u32>) {
        self.word_count = words.len();
        self.words = words;
    }

    #[cfg(test)]
    pub(crate) fn encode_for_overlay(&self) -> Vec<u32> {
        self.encode()
    }

    #[cfg(test)]
    pub(crate) fn encode_compiled_for_test(
        c: crate::spirv::lower::Compiled,
    ) -> Result<Vec<u8>, String> {
        let p = Self::from_compiled(c)?;
        let words = p.encode();
        Ok(words.into_iter().flat_map(u32::to_le_bytes).collect())
    }

    #[cfg(test)]
    pub(crate) fn verify_owc_header_for_test(bytes: &[u8]) -> Result<usize, String> {
        if bytes.len() % 4 != 0 {
            return Err("unaligned .owc file".to_owned());
        }
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let magic = words.first().copied().ok_or("empty .owc")?;
        if magic != OK_MAGIC {
            return Err(format!("bad .owc magic {magic:#x}"));
        }
        let stamp = u64::from(words[1]) | (u64::from(words[2]) << 32);
        if stamp != build_stamp() {
            return Err(format!("stamp mismatch {stamp:#x} != {:#x}", build_stamp()));
        }
        Ok(words.len())
    }

    /// The program for `container`, from the disk cache under `dir` when
    /// this build made it, else compiled and stored. Disk-backed entries drop
    /// `words` from RAM to keep resident memory small.
    pub(super) fn load(dir: &std::path::Path, container: &[u8]) -> Result<Self, String> {
        Self::load_with_limiter(dir, container, true)
    }

    pub(crate) fn load_unthrottled(dir: &std::path::Path, container: &[u8]) -> Result<Self, String> {
        Self::load_with_limiter(dir, container, false)
    }

    #[cfg(test)]
    #[allow(clippy::type_complexity)]
    pub(crate) fn read_owc_for_test(
        path: &std::path::Path,
    ) -> Option<(Vec<u32>, Vec<PushWord>, u32, u32, Vec<(u32, [u32; 4])>)> {
        let bytes = std::fs::read(path).ok()?;
        if !bytes.len().is_multiple_of(4) || bytes.len() < 16 {
            return None;
        }
        let raw: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        if raw[0] != OK_MAGIC {
            return None;
        }
        let mut idx = 3usize;
        let mut next = || {
            let v = *raw.get(idx)?;
            idx += 1;
            Some(v)
        };
        let push_dwords = next()?;
        let n = next()? as usize;
        let mut push = Vec::with_capacity(n);
        for _ in 0..n {
            let (pi, slot, root, dword, offset) = (next()?, next()?, next()?, next()?, next()?);
            push.push(PushWord { index: pi, slot: slot as u8, root: root_type(root), dword, offset });
        }
        let n = next()? as usize;
        for _ in 0..n { let _ = (next()?, next()?); }
        let _dynamic_tables = next()?;
        let (_stage, push_base, _colors, _writes_depth) = (next()?, next()?, next()?, next()?);
        let n = next()? as usize;
        for _ in 0..n { let _ = (next()?, next()?, next()?); }
        let n = next()? as usize;
        for _ in 0..n { let _ = next()?; }
        let n = next()? as usize;
        let mut samplers = Vec::with_capacity(n);
        for _ in 0..n {
            let slot = next()?;
            let s = [next()?, next()?, next()?, next()?];
            samplers.push((slot, s));
        }
        let _mesh = decode_mesh_meta(&mut next)?;
        let vertices = next()?;
        if vertices != 0 {
            let _ = (next()?, next()?);
        }
        let word_count = next()? as usize;
        let words = raw.get(idx..idx + word_count)?.to_vec();
        Some((words, push, push_base, push_dwords, samplers))
    }

    fn read_metadata(path: &std::path::Path) -> Option<Result<Self, String>> {
        use std::io::{BufReader, Read};

        if crate::spirv::lean_compute() || legacy_cache_stamp().is_some() {
            let file = std::fs::File::open(path).ok()?;
            let bytes = usize::try_from(file.metadata().ok()?.len()).ok()?;
            if !bytes.is_multiple_of(4) {
                return None;
            }
            let mut reader = BufReader::new(file);
            let words = std::iter::from_fn(move || {
                let mut bytes = [0; 4];
                reader.read_exact(&mut bytes).ok()?;
                Some(u32::from_le_bytes(bytes))
            });
            Self::decode(words, bytes / 4)
        } else {
            let bytes = std::fs::read(path).ok()?;
            let words = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()));
            Self::decode(words, bytes.len() / 4)
        }
    }

    fn load_with_limiter(dir: &std::path::Path, container: &[u8], throttle: bool) -> Result<Self, String> {
        Self::load_program(dir, container, throttle, None)
    }

    /// Offline only. Use slot 67's original identity for the cache and
    /// translation switches. Only the separate overlay contains this variant.
    pub(crate) fn load_program(dir: &std::path::Path, container: &[u8], throttle: bool, replay: Option<super::pipeline::native::replay::Replay<'_>>) -> Result<Self, String> {
        // A ray program that cannot be had with rays that hit keeps those that miss.
        if replay.is_none() && crate::programs::enabled() {
            let hash = blake3::hash(container).to_hex();
            if crate::programs::rays(&hash).is_some() {
                match crate::programs::with_rays(true, || Self::load_one(dir, container, throttle, None)) {
                    Ok(program) => return Ok(program),
                    Err(why) => eprintln!("oldwolf ray light | {} keeps the rays that miss: {why}", &hash[..16]),
                }
                return crate::programs::with_rays(false, || Self::load_one(dir, container, throttle, None));
            }
        }
        Self::load_one(dir, container, throttle, replay)
    }

    fn load_one(dir: &std::path::Path, container: &[u8], throttle: bool, replay: Option<super::pipeline::native::replay::Replay<'_>>) -> Result<Self, String> {
        let hash = blake3::hash(container).to_hex();
        let clean = crate::programs::enabled();
        let policy = crate::programs::get(&hash);
        // Before any file is looked for: an older package may have left one.
        if clean && let Some(why) = policy.left_out() {
            return Err(why.to_owned());
        }
        let (filename, v2, fast, wave, bvh_miss, guard, loop_limit, ps_guard,
             cmp_class, movrel_span, water_bound, title_memory) = if clean {
            let guard = if policy.has("flat") { Some(true) } else { policy.has("guard").then_some(false) };
            (crate::programs::Program::filename(&hash),
             policy.has("v2") || policy.has("v4"), policy.has("fast"),
             policy.has("wave"), policy.has("miss"), guard,
             policy.loops.max(crate::spirv::world_loop_limit(&hash)), policy.pixel,
             policy.has("class"), policy.has("movrel"), policy.has("water"), false)
        } else {
            let fast_listed = replay.is_none() && listed_fast_lower(&hash);
            if fast_listed && let Some(path) = fast_ready_file(&hash) {
                match Self::read_metadata(path) {
                    Some(Ok(program)) => {
                        say_water(&hash, path, "fast");
                        return Ok(program.with_taa_tile(&hash, path.clone()));
                    }
                    _ => eprintln!("oldwolf spirv fast | {} is not usable, falling back to live", path.display()),
                }
            }
            if replay.is_none() && (!fast_listed || !fast_build_enabled()) {
                // If fast_listed is true with no ready file in OLDWOLF_SPIRV_FAST_DIR,
                // we still check overlays/cache for an existing *.fast.owc below; only
                // skip live buffer_program right here when not fast_listed.
                if !fast_listed && let Some(path) = buffer_program(&hash) {
                    match Self::read_metadata(path) {
                        Some(Ok(mut program)) => {
                            say_water(&hash, path, "v4");
                            program.cache_path = Some(path.clone());
                            return Ok(program);
                        }
                        _ => eprintln!("oldwolf buffer programs | {} is not usable", path.display()),
                    }
                }
            }
            let loop_limit = match crate::spirv::world_loop_limit(&hash) {
                0 => listed_loop_limit(&hash),
                n => n,
            };
            let guard = crate::spirv::waterfall_guard_key(&hash);
            let filename = if guard.is_some() {
                format!("{}.wfg.owc", &hash[..32])
            } else if loop_limit == 0 {
                format!("{}.owc", &hash[..32])
            } else {
                format!("{}.loop-{loop_limit}.owc", &hash[..32])
            };
            let wave = listed_wave_sections(&hash);
            let filename = if wave { format!("{}.ws.owc", filename.trim_end_matches(".owc")) } else { filename };
            let v2 = listed_v2(&hash);
            let filename = if v2 { format!("{}{V2_FILE}.owc", filename.trim_end_matches(".owc")) } else { filename };
            let bvh_miss = listed_bvh_miss(&hash);
            let filename = if bvh_miss { format!("{}.miss.owc", filename.trim_end_matches(".owc")) } else { filename };
            // OW-RTMEMORY: listed programs reach raw title addresses through the
            // page directory (`crate::title_memory`), in a file of their own.
            let title_memory = crate::title_memory::listed(&hash);
            let filename = if title_memory { crate::title_memory::variant_name(&filename) } else { filename };
            let ps_guard = listed_ps_loop_guard(&hash);
            let filename = if ps_guard != 0 {
                eprintln!("oldwolf ps loop guard | program {} turns={ps_guard}", &hash[..16]);
                format!("{}.lg-{ps_guard}.owc", filename.trim_end_matches(".owc"))
            } else {
                filename
            };
            let cmp_class = pic_cmp_class_for(&hash, filename.trim_end_matches(".owc"), container);
            let filename = if cmp_class {
                format!("{}.pic-class.owc", filename.trim_end_matches(".owc"))
            } else {
                filename
            };
            let movrel_span = pic_movrel_for(&hash, filename.trim_end_matches(".owc"), container);
            let filename = if movrel_span {
                format!("{}.pic-movrel.owc", filename.trim_end_matches(".owc"))
            } else {
                filename
            };
            let water_bound = super::shadow_bound::water_light_bound_for(&hash);
            let filename = if water_bound {
                format!("{}.wbound.owc", filename.trim_end_matches(".owc"))
            } else {
                filename
            };
            let base_filename = filename;
            let mut fast = false;
            let mut filename = base_filename.clone();
            if fast_listed {
                let fast_name = format!("{}.fast.owc", base_filename.trim_end_matches(".owc"));
                let has_ready_fast = overlays().iter().any(|o| o.join(&fast_name).is_file())
                    || dir.join(&fast_name).is_file();
                if has_ready_fast || fast_build_enabled() {
                    fast = true;
                    filename = fast_name;
                } else if let Some(path) = buffer_program(&hash) {
                    // No ready *.fast.owc file on disk and not in offline build mode:
                    // keep the exact live V4 form without compiling at runtime!
                    match Self::read_metadata(path) {
                        Some(Ok(mut program)) => {
                            say_water(&hash, path, "v4");
                            program.cache_path = Some(path.clone());
                            return Ok(program);
                        }
                        _ => eprintln!("oldwolf buffer programs | {} is not usable", path.display()),
                    }
                }
            }
            if title_memory {
                eprintln!("oldwolf title memory | program {} as {filename}", &hash[..16]);
            }
            // OLDWOLF_TRANSLATION_CACHE_OVERLAY=<dir>[;<dir>...]: searched in
            // order before the cache directory; the first hit wins.
            for overlay in overlays() {
                let path = overlay.join(&filename);
                if let Some(result) = Self::read_metadata(&path) {
                    say_water(&hash, &path, "overlay");
                    if let Some(r) = &replay {
                        // Incremental replay retries cached refusals.
                        if result.is_err() { continue; }
                        r.selected.set("cached");
                    }
                    if cmp_class || movrel_span {
                        eprintln!("oldwolf pic load | hash={} file={filename} source=overlay", &hash[..16]);
                    }
                    if water_bound {
                        eprintln!("oldwolf water light_bound | hash={} file={filename} source=overlay (safety belt)", &hash[..16]);
                    }
                    return result.map(|program| program.with_taa_tile(&hash, path));
                }
            }
            (filename, v2, fast, wave, bvh_miss, guard, loop_limit, ps_guard,
             cmp_class, movrel_span, water_bound, title_memory)
        };
        let path = dir.join(&filename);
        let there = Self::read_metadata(&path);
        say_water(&hash, &path, if there.is_some() { "cache" } else { "compiled now" });
        if let Some(r) = there {
            if let Some(replay) = &replay { replay.selected.set("cached"); }
            if cmp_class || movrel_span {
                eprintln!("oldwolf pic load | hash={} file={filename} source=cache", &hash[..16]);
            }
            if water_bound {
                eprintln!("oldwolf water light_bound | hash={} file={filename} source=cache (safety belt)", &hash[..16]);
            }
            return r.map(|p| p.with_taa_tile(&hash, path));
        }
        if cmp_class || movrel_span {
            eprintln!("oldwolf pic load | hash={} file={filename} source=compiled", &hash[..16]);
        }
        if water_bound {
            eprintln!("oldwolf water light_bound | hash={} file={filename} source=compiled (safety belt)", &hash[..16]);
        }
        // OLDWOLF_DUMP_PROGRAMS=<dir>: each program compiled here is kept
        // there, for `spirv-compile` + spirv-val outside the title.
        static DUMP_DIR: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
        if let Some(d) = DUMP_DIR.get_or_init(|| std::env::var_os("OLDWOLF_DUMP_PROGRAMS").map(std::path::PathBuf::from)) {
            let _ = std::fs::write(d.join(format!("{}.xbox-dxbc", &hash[..32])), container);
        }
        let mut r = {
            let _permit = throttle.then(|| crate::pipeline_cache::translate_limiter().acquire());
            let _making = crate::status::Making::begin();
            let translate = |v2| {
                crate::spirv::with_v2(v2 || fast, || {
                    crate::spirv::with_wave_sections(wave, || {
                        crate::spirv::with_fast_lower(fast, || {
                        crate::spirv::with_bvh_miss(bvh_miss, || {
                            crate::spirv::with_title_memory(title_memory, || {
                                crate::spirv::with_ps_loop_guard(ps_guard, || {
                                    crate::spirv::with_pic_cmp_class_bits(cmp_class, || {
                                        crate::spirv::with_pic_movrel_span(movrel_span, || {
                                            let checked = |p: Self| -> Result<Self, String> {
                                                if replay.as_ref().is_some_and(|r| r.check) {
                                                    super::pipeline::native::replay::validate(&p).map_err(|e| e.to_string())?;
                                                }
                                                Ok(p)
                                            };
                                            if let Some(r) = &replay && let Some(v) = r.variant {
                                                let selected = r.selected;
                                                let mut slot = |w| constant_slot(w).unwrap_or(u32::MAX);
                                                let live = crate::spirv::lower::reflected_compute(&v.reflected, &mut slot, loop_limit, guard)
                                                    .and_then(Self::from_compiled)
                                                    .and_then(checked);
                                                if live.is_ok() {
                                                    selected.set("live+layout");
                                                    return live;
                                                }
                                                if let Err(error) = &live && error.contains("spirv-val") {
                                                    eprintln!("replay rejected reflected SPIR-V | key={} | {error}", &hash[..32]);
                                                }
                                                static ARCHIVE_VARIANT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                                                if *ARCHIVE_VARIANT.get_or_init(|| std::env::var_os("OLDWOLF_COMPUTE_ARCHIVE_VARIANT").is_some_and(|v| v == "1")) {
                                                    match Self::compile_variant_with(&v.archive, loop_limit, guard).and_then(checked) {
                                                        Ok(program) => {
                                                            selected.set("archive");
                                                            return Ok(program);
                                                        }
                                                        Err(reason) => eprintln!("replay archive unavailable | key={} | {reason}", &hash[..32]),
                                                    }
                                                }
                                            }
                                            Self::compile_variant_with(container, loop_limit, guard).and_then(checked)
                                        })
                                    })
                                })
                            })
                        })
                        })
                    })
                })
            };
            crate::programs::with_v4(clean && policy.has("v4"), || match translate(v2) {
                Err(why) if v2 => {
                    eprintln!("oldwolf spirv v2 | {} keeps the first translation: {why}", &hash[..16]);
                    translate(false)
                }
                r => r,
            })
        };
        if water_bound
            && let Ok(p) = &mut r
        {
            match super::shadow_bound::bound_water_light_loop(&mut p.words) {
                Ok(()) => p.word_count = p.words.len(),
                Err(why) => eprintln!("oldwolf water light_bound | {} rewrite skipped: {why}", &hash[..16]),
            }
        }
        if clean && let Ok(p) = &mut r {
            for step in crate::programs::finish(policy, &mut p.words) {
                eprintln!("oldwolf programs | {}: the step {step} found nothing to change", &hash[..16]);
            }
            p.word_count = p.words.len();
        }
        let unseen = match &r {
            Ok(p) if clean && crate::programs::rays(&hash).is_some() => crate::ray_light::unchecked_reads(&p.words),
            _ => 0,
        };
        if unseen > 0 {
            r = Err(format!("{unseen} reads by an address nobody looked at"));
        }
        let w = match &r {
            Ok(p) => p.encode(),
            Err(why) => {
                let mut w = vec![FAIL_MAGIC, build_stamp() as u32, (build_stamp() >> 32) as u32];
                let mut b = why.as_bytes().to_vec();
                b.resize(b.len().next_multiple_of(4), 0);
                w.extend(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())));
                w
            }
        };
        let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        // A name of its own: threads that compile the same program at once
        // must not write one file.
        static TMP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = TMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp = path.with_extension(format!("{}-{n}.tmp", std::process::id()));
        match std::fs::create_dir_all(dir)
            .and_then(|()| std::fs::write(&tmp, &bytes))
            .and_then(|()| std::fs::rename(&tmp, &path))
        {
            Ok(()) => {
                if let Ok(p) = &mut r {
                    p.cache_path = Some(path);
                    p.words = Vec::new();
                }
            }
            Err(err) => {
                let _ = std::fs::remove_file(&tmp);
                crate::warm::note_io_error(&err);
                eprintln!("oldwolf native cache write failed | {} ({err})", path.display());
            }
        }
        r
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires legacy warm-cache fixtures"]
fn legacy_warm_cache_byte_identity() {
    use std::path::PathBuf;

    let fixtures = PathBuf::from(std::env::var_os("OLDWOLF_CACHE_FIXTURES").expect("fixture path"));
    let warm = PathBuf::from(std::env::var_os("OLDWOLF_CACHE_REFERENCE").expect("warm cache path"));
    let stamp = legacy_cache_stamp().expect("legacy cache stamp");
    let mut failures = Vec::new();
    for stem in [
        "052a2316a03b9ba112d2721150b81164",
        "b538852f58c993071d421cf8f0a27964",
        "39f0e9aeb156a61c22b50533c2ddd2dc",
    ] {
        let container = std::fs::read(fixtures.join(format!("{stem}.xbox-dxbc"))).unwrap();
        assert_eq!(&blake3::hash(&container).to_hex()[..32], stem);
        let path = warm.join(format!("{stem}.owc"));
        let reference = std::fs::read(&path).unwrap();
        assert_eq!(&reference[4..12], &stamp.to_le_bytes());
        let cached = Prepared::load_cached_file(&path).expect("cache entry accepted").unwrap();
        assert_eq!(cached.cached_path(), Some(path.as_path()));
        let cached_words = cached.load_words().unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), reference);
        let generated = Prepared::compile(&container).unwrap();
        let mut encoded = generated.encode();
        // The new source stamp identifies a fresh cache. Compare the whole
        // artifact using the reference stamp, then separately compare SPIR-V.
        encoded[1] = stamp as u32;
        encoded[2] = (stamp >> 32) as u32;
        let normalized: Vec<_> = encoded.into_iter().flat_map(u32::to_le_bytes).collect();
        let spv_matches = generated.words == cached_words;
        let owc_matches = normalized == reference;
        println!(
            "warm shader {stem} cache-hit=true cached-words={} generated-words={} spirv-identical={spv_matches} owc-identical-with-reference-stamp={owc_matches}",
            cached_words.len(), generated.words.len(),
        );
        if !spv_matches || !owc_matches {
            failures.push(stem);
        }
    }
    assert!(failures.is_empty(), "fresh translation differs for {failures:?}");
}

enum ComputeStage {
    Unbuilt,
    BuildingFast,
    FastReady(vk::Pipeline),
    Upgrading(vk::Pipeline),
    OptimizedReady(vk::Pipeline),
    Failed(String),
}

/// A console compute program compiled by `spirv::lower`. Builds a fast first
/// version (or hits the warm cache immediately), then swaps in the optimized
/// pipeline in the background while keeping both in the persistent cache.
static COMPUTE_RECIPES: AtomicU64 = AtomicU64::new(0);
static COMPUTE_READY: AtomicU64 = AtomicU64::new(0);
static COMPUTE_WORD_BYTES: AtomicU64 = AtomicU64::new(0);

pub(super) fn compute_memory_stats() -> [u64; 3] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        COMPUTE_RECIPES.load(Relaxed),
        COMPUTE_READY.load(Relaxed),
        COMPUTE_WORD_BYTES.load(Relaxed),
    ]
}

/// Remap constant push-constant array indices in `OpAccessChain` on the
/// `PushConstant` block variable from `old_word` to `new_word`.
pub(super) fn remap_push_indices(words: &mut Vec<u32>, map: &[(u32, u32)]) -> bool {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return false;
    }
    let mut u32_ty = None;
    let mut push_var = None;
    let mut const_val = std::collections::HashMap::<u32, u32>::new();
    let mut val_const = std::collections::HashMap::<u32, u32>::new();
    let mut first_fn = None;
    let mut i = 5;
    while i < words.len() {
        let n = (words[i] >> 16) as usize;
        if n == 0 || i + n > words.len() {
            return false;
        }
        let op = (words[i] & 0xFFFF) as u16;
        let a = &words[i + 1..i + n];
        match (op, a) {
            (21, &[id, 32, 0]) => u32_ty = Some(id),
            (43, &[ty, id, val]) if Some(ty) == u32_ty => {
                const_val.insert(id, val);
                val_const.entry(val).or_insert(id);
            }
            (59, &[_, id, 9, ..]) => {
                if push_var.is_some() {
                    return false;
                }
                push_var = Some(id);
            }
            (54, _) if first_fn.is_none() => first_fn = Some(i),
            _ => {}
        }
        i += n;
    }
    let (Some(u32_ty), Some(push_var), Some(insert_at)) = (u32_ty, push_var, first_fn) else {
        return false;
    };
    let lookup: std::collections::HashMap<u32, u32> = map.iter().copied().collect();
    let mut new_consts = Vec::<u32>::new();
    let mut target_id = std::collections::HashMap::<u32, u32>::new();
    for &(_, new_val) in map {
        let cid = *val_const.entry(new_val).or_insert_with(|| {
            let id = words[3];
            words[3] += 1;
            new_consts.extend([(4u32 << 16) | 43, u32_ty, id, new_val]);
            id
        });
        target_id.insert(new_val, cid);
    }
    let mut ac_patches = Vec::<(usize, u32)>::new();
    let mut i = insert_at;
    while i < words.len() {
        let n = (words[i] >> 16) as usize;
        if n == 0 || i + n > words.len() {
            return false;
        }
        let op = (words[i] & 0xFFFF) as u16;
        if (op == 65 || op == 66) && n >= 6 && words[i + 3] == push_var {
            let idx_id = words[i + 5];
            let Some(&old_val) = const_val.get(&idx_id) else {
                return false;
            };
            let Some(&new_val) = lookup.get(&old_val) else {
                return false;
            };
            let &new_cid = target_id.get(&new_val).unwrap();
            ac_patches.push((i + 5, new_cid));
        }
        i += n;
    }
    if ac_patches.is_empty() {
        return false;
    }
    for (pos, cid) in ac_patches {
        words[pos] = cid;
    }
    if !new_consts.is_empty() {
        words.splice(insert_at..insert_at, new_consts);
    }
    true
}

/// Which live-switchable SPIR-V optimizations are active for a background pipeline variant.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(in crate::direct) struct VariantFlags {
    pub(in crate::direct) uniform: bool,
    pub(in crate::direct) packed: bool,
    pub(in crate::direct) marks: bool,
    pub(in crate::direct) tiled_light: bool,
    pub(in crate::direct) base_clamp: bool,
    pub(in crate::direct) quad_shuffle: bool,
}

impl VariantFlags {
    pub(in crate::direct) fn slot_index(self) -> Option<usize> {
        let bits = u8::from(self.uniform)
            | (u8::from(self.packed) << 1)
            | (u8::from(self.marks) << 2)
            | (u8::from(self.tiled_light) << 3);
        bits.checked_sub(1).map(usize::from)
    }

    pub(in crate::direct) fn compute_slot_index(self) -> Option<usize> {
        let bits = u8::from(self.uniform)
            | (u8::from(self.packed) << 1)
            | (u8::from(self.base_clamp) << 2)
            | (u8::from(self.quad_shuffle) << 3);
        bits.checked_sub(1).map(usize::from)
    }

    pub(in crate::direct) fn key_tag(self) -> &'static [u8] {
        match (self.uniform, self.packed, self.marks, self.tiled_light, self.base_clamp, self.quad_shuffle) {
            (false, false, false, false, false, false) => b"",
            (true, false, false, false, false, false) => b"uniform tables v1",
            (false, true, false, false, false, false) => b"packed fields v1",
            (true, true, false, false, false, false) => b"uniform+packed v1",
            (false, false, true, false, false, false) => b"direct marks expand v1",
            (true, false, true, false, false, false) => b"uniform+marks v1",
            (false, true, true, false, false, false) => b"packed+marks v1",
            (true, true, true, false, false, false) => b"uniform+packed+marks v1",
            (false, false, false, true, false, false) => b"tiled light opt v1",
            (true, false, false, true, false, false) => b"uniform+tiled v1",
            (false, true, false, true, false, false) => b"packed+tiled v1",
            (true, true, false, true, false, false) => b"uniform+packed+tiled v1",
            (false, false, true, true, false, false) => b"marks+tiled v1",
            (true, false, true, true, false, false) => b"uniform+marks+tiled v1",
            (false, true, true, true, false, false) => b"packed+marks+tiled v1",
            (true, true, true, true, false, false) => b"uniform+packed+marks+tiled v1",
            (false, false, _, _, true, false) => b"bound base clamp v1",
            (true, false, _, _, true, false) => b"uniform+baseclamp v1",
            (false, true, _, _, true, false) => b"packed+baseclamp v1",
            (true, true, _, _, true, false) => b"uniform+packed+baseclamp v1",
            (false, false, _, _, false, true) => b"quad shuffle opt v1",
            (true, false, _, _, false, true) => b"uniform+quadshuffle v1",
            (false, true, _, _, false, true) => b"packed+quadshuffle v1",
            (true, true, _, _, false, true) => b"uniform+packed+quadshuffle v1",
            (false, false, _, _, true, true) => b"baseclamp+quadshuffle v1",
            (true, false, _, _, true, true) => b"uniform+baseclamp+quadshuffle v1",
            (false, true, _, _, true, true) => b"packed+baseclamp+quadshuffle v1",
            (true, true, _, _, true, true) => b"uniform+packed+baseclamp+quadshuffle v1",
        }
    }

    pub(in crate::direct) fn log_name(self) -> &'static str {
        match (self.uniform, self.packed, self.marks, self.tiled_light, self.base_clamp, self.quad_shuffle) {
            (false, false, false, false, false, false) => "original",
            (true, false, false, false, false, false) => "uniform tables",
            (false, true, false, false, false, false) => "packed fields",
            (true, true, false, false, false, false) => "uniform+packed",
            (false, false, true, false, false, false) => "direct marks expand",
            (true, false, true, false, false, false) => "uniform+marks",
            (false, true, true, false, false, false) => "packed+marks",
            (true, true, true, false, false, false) => "uniform+packed+marks",
            (false, false, false, true, false, false) => "tiled light opt",
            (true, false, false, true, false, false) => "uniform+tiled",
            (false, true, false, true, false, false) => "packed+tiled",
            (true, true, false, true, false, false) => "uniform+packed+tiled",
            (false, false, true, true, false, false) => "marks+tiled",
            (true, false, true, true, false, false) => "uniform+marks+tiled",
            (false, true, true, true, false, false) => "packed+marks+tiled",
            (true, true, true, true, false, false) => "uniform+packed+marks+tiled",
            (false, false, _, _, true, false) => "bound base clamp",
            (true, false, _, _, true, false) => "uniform+baseclamp",
            (false, true, _, _, true, false) => "packed+baseclamp",
            (true, true, _, _, true, false) => "uniform+packed+baseclamp",
            (false, false, _, _, false, true) => "quad shuffle opt",
            (true, false, _, _, false, true) => "uniform+quadshuffle",
            (false, true, _, _, false, true) => "packed+quadshuffle",
            (true, true, _, _, false, true) => "uniform+packed+quadshuffle",
            (false, false, _, _, true, true) => "baseclamp+quadshuffle",
            (true, false, _, _, true, true) => "uniform+baseclamp+quadshuffle",
            (false, true, _, _, true, true) => "packed+baseclamp+quadshuffle",
            (true, true, _, _, true, true) => "uniform+packed+baseclamp+quadshuffle",
        }
    }
}

/// An optional pipeline built only for a program the frame actually uses.
/// Its owner keeps both handles until all recorded work has retired.
#[derive(Default)]
pub(in crate::direct) struct VariantSlot {
    queued: AtomicBool,
    ready: OnceLock<OwnedPipeline>,
}

impl VariantSlot {
    pub(in crate::direct) fn select(&self, original: vk::Pipeline, enqueue: impl FnOnce()) -> vk::Pipeline {
        if let Some(made) = self.ready.get() {
            return made.handle;
        }
        if !self.queued.load(Ordering::Relaxed) && !self.queued.swap(true, Ordering::Relaxed) {
            enqueue();
        }
        original
    }

    /// As [`Self::publish`], without its line in the log.
    pub(in crate::direct) fn hand_over(&self, gpu: Arc<Gpu>, handle: vk::Pipeline) {
        let _ = self.ready.set(OwnedPipeline::new(gpu, handle));
    }

    pub(in crate::direct) fn publish(&self, gpu: Arc<Gpu>, handle: vk::Pipeline, flags: VariantFlags, name: &str) {
        let _ = self.ready.set(OwnedPipeline::new(gpu, handle));
        static MADE_UNIFORM: AtomicU64 = AtomicU64::new(0);
        static MADE_PACKED: AtomicU64 = AtomicU64::new(0);
        static MADE_MARKS: AtomicU64 = AtomicU64::new(0);
        static MADE_TILED: AtomicU64 = AtomicU64::new(0);
        static MADE_BASE_CLAMP: AtomicU64 = AtomicU64::new(0);
        static MADE_QUAD_SHUFFLE: AtomicU64 = AtomicU64::new(0);
        let counter = if flags.quad_shuffle {
            &MADE_QUAD_SHUFFLE
        } else if flags.base_clamp {
            &MADE_BASE_CLAMP
        } else if flags.tiled_light {
            &MADE_TILED
        } else if flags.marks {
            &MADE_MARKS
        } else if flags.packed {
            &MADE_PACKED
        } else {
            &MADE_UNIFORM
        };
        let n = counter.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 4 || n.is_power_of_two() {
            eprintln!("oldwolf {} | ready={n} last={name}", flags.log_name());
        }
    }
}

/// Optional live-switchable background pipeline variants for one graphics handle.
pub(in crate::direct) struct GraphicsVariants {
    can_uniform: bool,
    can_packed: bool,
    can_marks: bool,
    can_tiled_light: bool,
    slots: [VariantSlot; 15],
}

impl GraphicsVariants {
    pub(in crate::direct) fn for_graphics(name: &str, can_marks: bool) -> Option<Box<Self>> {
        let can_uniform = uniform_candidate(name);
        let can_packed = super::packed_fields::candidate(name);
        let can_tiled_light = super::tiled_light_opt::candidate(name);
        (can_uniform || can_packed || can_marks || can_tiled_light).then(|| Box::new(Self {
            can_uniform,
            can_packed,
            can_marks,
            can_tiled_light,
            slots: Default::default(),
        }))
    }

    pub(in crate::direct) fn active(&self) -> VariantFlags {
        VariantFlags {
            uniform: self.can_uniform && !crate::gpu::plain_tables() && crate::live::on(crate::live::Id::UniformTables),
            packed: self.can_packed && crate::live::on(crate::live::Id::PackedFields),
            marks: self.can_marks && crate::live::on(crate::live::Id::DirectMarksExpand),
            tiled_light: self.can_tiled_light && crate::live::on(crate::live::Id::TiledLightOpt),
            base_clamp: false,
            quad_shuffle: false,
        }
    }

    pub(in crate::direct) fn slot(&self, flags: VariantFlags) -> Option<&VariantSlot> {
        flags.slot_index().and_then(|i| self.slots.get(i))
    }
}

struct ComputeVariants {
    can_uniform: bool,
    can_packed: bool,
    /// `[pack64_active][compute_slot_index]`
    slots: [[VariantSlot; 15]; 2],
}

impl ComputeVariants {
    fn for_name(name: &str) -> Option<Box<Self>> {
        let can_uniform = uniform_candidate(name);
        let can_packed = super::packed_fields::candidate(name);
        Some(Box::new(Self {
            can_uniform,
            can_packed,
            slots: Default::default(),
        }))
    }

    fn active(&self) -> VariantFlags {
        VariantFlags {
            uniform: self.can_uniform && !crate::gpu::plain_tables() && crate::live::on(crate::live::Id::UniformTables),
            packed: self.can_packed && crate::live::on(crate::live::Id::PackedFields),
            marks: false,
            tiled_light: false,
            base_clamp: !crate::gpu::plain_tables() && crate::live::on(crate::live::Id::BoundBaseClamp),
            quad_shuffle: crate::live::on(crate::live::Id::QuadShuffleOpt),
        }
    }
}

pub(in crate::direct) fn uniform_candidate(name: &str) -> bool {
    // Frame 7817, >= 40 us total per name and >= 4 candidate broadcast
    // sites. The name only limits compile work. Each module must prove
    // uniformity again after all runtime patches, regardless of its name.
    static PROGRAMS: OnceLock<std::collections::HashSet<&str>> = OnceLock::new();
    PROGRAMS.get_or_init(|| include_str!("uniform_tables.txt").lines().collect()).contains(name)
}

pub(super) struct NativeCompute {
    variants: Option<Box<ComputeVariants>>,
    gpu: Arc<Gpu>,
    layout: vk::PipelineLayout,
    noop: vk::Pipeline,
    cache: Option<Arc<crate::pipeline_cache::SharedPipelineCache>>,
    shared: Option<Shared>,
    words: Mutex<Option<Vec<u32>>>,
    buffer_effects: OnceLock<BufferEffects>,
    root_writes: OnceLock<Option<super::root_writes::RootWrites>>,
    root_spans: OnceLock<Vec<super::root_bounds::SpanWord>>,
    bounded_pipeline: OnceLock<std::result::Result<OwnedPipeline, String>>,
    pack64_pipeline: OnceLock<std::result::Result<OwnedPipeline, String>>,
    /// Live-switchable card-proven `GPU_SHADER_OPT` override for `pack64`
    /// (currently `7dc3d9d5da33c639` 13-fetch bit-exact handopt, default OFF).
    handopt_pack64_pipeline: OnceLock<Option<std::result::Result<OwnedPipeline, String>>>,
    handopt_pack64_queued: AtomicBool,
    /// `DEPTH_UAV_DIRECT`: static count of unconditional storage-image writes per thread
    /// for provably write-only, branchless/bounds-only straight-line compute shaders (0 otherwise).
    depth_uav_writes_per_thread: OnceLock<u32>,
    /// `LocalSize` has 32 threads and power-of-two Z (candidate for `CS_PACK64_AUTO`).
    pack64_shape: bool,
    /// In `OLDWOLF_CS_PACK64_KEYS` (live switch `CS_PACK64`).
    pack64_listed: bool,
    /// One of `pack64::PROVEN` (live switch `CS_PACK64_PROVEN`).
    pack64_proven: bool,
    /// Heavy low-call-count shader allowed to pay indirect `guard_dispatch` under `CS_PACK64_AUTO`.
    pack64_auto_indirect: bool,
    /// Auto-pack classification: 0=unknown, 1=Tier 1, 2=Tier 2, 3=ineligible/failed.
    pack64_tier: std::sync::atomic::AtomicU8,
    /// The packed pipeline is queued or being built on the background worker.
    pack64_queued: AtomicBool,
    cache_path: Option<std::path::PathBuf>,
    word_count: usize,
    active: AtomicU64,
    stage: Mutex<ComputeStage>,
    stage_cv: Condvar,
    retired_local: Mutex<Vec<vk::Pipeline>>,
    counted: AtomicBool,
    queued: AtomicBool,
    bounded_queued: AtomicBool,
    prioritized: AtomicBool,
    upgrade_queued: AtomicBool,
    upgrade_prioritized: AtomicBool,
    pub(super) name: String,
    /// Its rays go through trees of ours.
    real_rays: bool,
    /// Translated with the title page directory: by the name of its file, which
    /// each dispatch asked for several times.
    paged: bool,
    pub(super) skip: super::skip::SkipCache,
    pub(super) ambient_role: Option<super::ambient::Role>,
    /// Gives the sky's light to rays that hit nothing (`probe_rays`).
    pub(super) sky_rays: bool,
    /// Gives the found reflections their light (`missed_reflections`).
    pub(super) reflections: bool,
    pub(super) push: Vec<PushWord>,
    pub(super) push_dwords: u32,
    pub(super) table_uses: Vec<(u32, u32)>,
    pub(super) dynamic_tables: bool,
    /// Group size (OpExecutionMode LocalSize), for DispatchX thread counts.
    pub(super) threads: [u32; 3],
}

struct Pack64Worker {
    queue: Mutex<std::collections::VecDeque<Arc<NativeCompute>>>,
    ready: Condvar,
}

impl Pack64Worker {
    fn push(&self, program: Arc<NativeCompute>) {
        let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        q.push_back(program);
        self.ready.notify_one();
    }
}

fn pack64_worker() -> &'static Arc<Pack64Worker> {
    static WORKER: OnceLock<Arc<Pack64Worker>> = OnceLock::new();
    WORKER.get_or_init(|| {
        let worker = Arc::new(Pack64Worker {
            queue: Mutex::new(std::collections::VecDeque::new()),
            ready: Condvar::new(),
        });
        let bg = worker.clone();
        let _ = std::thread::Builder::new().name("ow-pack64".into()).spawn(move || {
            loop {
                let program = {
                    let mut q = bg.queue.lock().unwrap_or_else(|e| e.into_inner());
                    while q.is_empty() {
                        q = bg.ready.wait(q).unwrap_or_else(|e| e.into_inner());
                    }
                    q.pop_front().unwrap()
                };
                if (crate::live::on(crate::live::Id::LightHistoryOpt)
                    || crate::live::on(crate::live::Id::GpuShaderOpt))
                    && program.name.starts_with(super::vgpr_opt::HANDOPT_7DC3_NAME)
                    && program.handopt_pack64_pipeline.get().is_none()
                {
                    let _permit = crate::pipeline_cache::compile_limiter().acquire();
                    program.build_handopt_pack64();
                }
                if program.pack64_pipeline.get().is_some() {
                    continue;
                }
                if program.pack64_explicit() {
                    let _permit = crate::pipeline_cache::compile_limiter().acquire();
                    let _ = program.pack64_pipeline();
                    continue;
                }
                let mut tier = program.pack64_tier.load(Ordering::Relaxed);
                if tier == 0 {
                    tier = match program.spirv_words(false) {
                        Ok(words) => match super::pack64::auto_tier(&words) {
                            1 => 1,
                            2 => 2,
                            _ => 3,
                        },
                        Err(_) => 3,
                    };
                    program.pack64_tier.store(tier, Ordering::Release);
                }
                let mode = crate::live::int(crate::live::Id::CsPack64Auto);
                if (tier == 1 && mode >= 1) || (tier == 2 && mode >= 2) {
                    let _permit = crate::pipeline_cache::compile_limiter().acquire();
                    if program.pack64_pipeline().is_err() {
                        program.pack64_tier.store(3, Ordering::Release);
                    }
                } else {
                    program.pack64_queued.store(false, Ordering::Release);
                }
            }
        });
        worker
    })
}

/// Storage effects of the existing compiled module. Root descriptors can
/// write through physical pointers. Table descriptors can also use texel UAVs.
#[derive(Clone, Copy)]
pub(super) struct BufferEffects {
    pub(super) raw: bool,
    pub(super) typed: bool,
    pub(super) image: bool,
    pub(super) physical_stores: usize,
    /// Uses untranslated 48-bit title-address `PhysicalStorageBuffer` accesses
    /// guarded only by `addr >= 0x10000` (not lowered via `title_memory`).
    pub(super) raw_title_address: bool,
}

impl BufferEffects {
    pub(super) const UNKNOWN: Self = Self {
        raw: true,
        typed: true,
        image: true,
        physical_stores: 0,
        raw_title_address: false,
    };

    pub(super) fn may_write(self) -> bool {
        self.raw || self.typed
    }

    pub(super) fn may_write_any(self) -> bool {
        self.raw || self.typed || self.image
    }

    fn from_spirv(words: &[u32], is_mesh_replay: bool) -> Self {
        use crate::spirv::words::op;
        let [0x0723_0203, _, _, bound, _, ..] = words else { return Self::UNKNOWN };
        if *bound as usize > words.len() {
            return Self::UNKNOWN;
        }
        const PHYSICAL: u8 = 1;
        const TEXEL: u8 = 2;
        const IMAGE: u8 = 3;
        // A pointer into title memory by way of set 1 counts as one by address.
        let mut viewed = vec![false; *bound as usize];
        const PUSH_CONST: u32 = 9;
        let n = *bound as usize;
        let mut types = vec![0u8; n];
        let mut u64_types = vec![false; n];
        let mut min_raw_bda_const = vec![false; n];
        let mut const_u32 = vec![None::<u32>; n];
        let mut push_vars = vec![false; n];
        // Tracks SSA values derived solely from the mesh replay push-constant
        // `ReplayHeader` pointer (words 30..31). Stores through those pointers
        // target only our private replay scratch buffer, not title UAVs.
        let mut replay_derived = vec![false; n];
        let mut writes = Self {
            raw: false,
            typed: false,
            image: false,
            physical_stores: 0,
            raw_title_address: false,
        };
        let mut rest = &words[5..];
        let is_replay_idx = |id: u32, consts: &[Option<u32>]| {
            matches!(
                consts.get(id as usize).copied().flatten(),
                Some(crate::spirv::lower::mesh::HEADER) | Some(31)
            )
        };
        while let Some(&header) = rest.first() {
            let count = (header >> 16) as usize;
            let Some((inst, next)) = rest.split_at_checked(count).filter(|_| count != 0) else {
                return Self::UNKNOWN;
            };
            rest = next;
            let opcode = header as u16;
            let operands = &inst[1..];
            match (opcode, operands) {
                (op::TYPE_INT, [id, 64, ..]) => {
                    if let Some(slot) = u64_types.get_mut(*id as usize) {
                        *slot = true;
                    }
                }
                (op::CONSTANT, [_, id, val]) => {
                    if let Some(slot) = const_u32.get_mut(*id as usize) {
                        *slot = Some(*val);
                    }
                }
                (op::CONSTANT, [ty, id, 0x1_0000, 0]) => {
                    if u64_types.get(*ty as usize).copied().unwrap_or(false)
                        && let Some(slot) = min_raw_bda_const.get_mut(*id as usize)
                    {
                        *slot = true;
                    }
                }
                (op::U_GREATER_THAN_EQUAL, [_, _, a, b]) => {
                    if min_raw_bda_const.get(*a as usize).copied().unwrap_or(false)
                        || min_raw_bda_const.get(*b as usize).copied().unwrap_or(false)
                    {
                        writes.raw_title_address = true;
                    }
                }
                (op::VARIABLE, [_, id, storage, ..]) if *storage == PUSH_CONST => {
                    if let Some(slot) = push_vars.get_mut(*id as usize) {
                        *slot = true;
                    }
                }
                (op::ACCESS_CHAIN | 66, [_, res, base, indices @ ..]) if is_mesh_replay => {
                    let from_header = push_vars.get(*base as usize).copied().unwrap_or(false)
                        && indices.last().is_some_and(|&idx| is_replay_idx(idx, &const_u32));
                    let from_replay = replay_derived.get(*base as usize).copied().unwrap_or(false);
                    if (from_header || from_replay)
                        && let Some(slot) = replay_derived.get_mut(*res as usize)
                    {
                        *slot = true;
                    }
                }
                (op::COMPOSITE_CONSTRUCT, [_, res, parts @ ..]) if !parts.is_empty() => {
                    if parts
                        .iter()
                        .all(|&p| replay_derived.get(p as usize).copied().unwrap_or(false))
                        && let Some(slot) = replay_derived.get_mut(*res as usize)
                    {
                        *slot = true;
                    }
                }
                (op::LOAD | op::BITCAST | op::CONVERT_U_TO_PTR, [_, res, src, ..]) => {
                    if replay_derived.get(*src as usize).copied().unwrap_or(false)
                        && let Some(slot) = replay_derived.get_mut(*res as usize)
                    {
                        *slot = true;
                    }
                }
                (op::I_ADD | op::I_SUB, [ty, res, a, b, ..]) => {
                    if u64_types.get(*ty as usize).copied().unwrap_or(false)
                        && (replay_derived.get(*a as usize).copied().unwrap_or(false)
                            || replay_derived.get(*b as usize).copied().unwrap_or(false))
                        && let Some(slot) = replay_derived.get_mut(*res as usize)
                    {
                        *slot = true;
                    }
                }
                (op::SELECT, [_, res, _, a, b]) => {
                    if replay_derived.get(*a as usize).copied().unwrap_or(false)
                        && replay_derived.get(*b as usize).copied().unwrap_or(false)
                        && let Some(slot) = replay_derived.get_mut(*res as usize)
                    {
                        *slot = true;
                    }
                }
                (op::PHI, [_, res, pairs @ ..]) if !pairs.is_empty() && pairs.len() % 2 == 0 => {
                    if pairs
                        .chunks_exact(2)
                        .all(|pair| replay_derived.get(pair[0] as usize).copied().unwrap_or(false))
                        && let Some(slot) = replay_derived.get_mut(*res as usize)
                    {
                        *slot = true;
                    }
                }
                _ => {}
            }
            match (opcode, operands) {
                (op::DECORATE, [id, 34, 1, ..]) => {
                    if let Some(slot) = viewed.get_mut(*id as usize) { *slot = true; }
                }
                (op::ACCESS_CHAIN | 66, [_, id, base, ..]) if viewed.get(*base as usize) == Some(&true) => {
                    if let Some(slot) = viewed.get_mut(*id as usize) { *slot = true; }
                }
                _ => {}
            }
            let (pointer, is_plain_store) = match (opcode, operands) {
                (op::TYPE_IMAGE, [id, _, dim, ..]) => {
                    let Some(kind) = types.get_mut(*id as usize) else { return Self::UNKNOWN };
                    *kind = if *dim == 5 { TEXEL } else { IMAGE }; // DimBuffer
                    (None, false)
                }
                (op::TYPE_POINTER, [id, class, pointee, ..]) => {
                    let target = types.get(*pointee as usize).copied().unwrap_or(0);
                    let Some(kind) = types.get_mut(*id as usize) else { return Self::UNKNOWN };
                    *kind = if *class == 5349 { PHYSICAL } else { target }; // PhysicalStorageBuffer
                    (None, false)
                }
                (op::STORE, [ptr, ..]) => (Some(*ptr), true),
                (63 | 64 | 228 | 319, [ptr, ..]) => (Some(*ptr), false),
                (229..=242 | 318 | 5614 | 5615 | 6035, [_, _, ptr, ..]) => (Some(*ptr), false),
                (op::IMAGE_WRITE, [image, ..]) | (op::IMAGE_TEXEL_POINTER, [_, _, image, ..]) => {
                    // Unclassified image accesses may be typed buffer views.
                    if types.get(*image as usize) == Some(&IMAGE) {
                        writes.image = true;
                    } else {
                        writes.typed = true;
                    }
                    (None, false)
                }
                (_, [ty, result, ..]) => {
                    // Typed results include access chains, pointer conversions,
                    // phi nodes and image loads. ID zero is never a result.
                    let kind = types.get(*ty as usize).copied().unwrap_or(0);
                    if kind != 0 && *result != 0
                        && let Some(value) = types.get_mut(*result as usize)
                    {
                        *value = kind;
                    }
                    (None, false)
                }
                _ => (None, false),
            };
            if let Some(ptr) = pointer
                && (types.get(ptr as usize).is_none_or(|kind| *kind == PHYSICAL) || viewed.get(ptr as usize) == Some(&true))
            {
                let private_replay = is_plain_store
                    && replay_derived.get(ptr as usize).copied().unwrap_or(false);
                if !private_replay {
                    writes.raw = true;
                    writes.physical_stores += 1;
                }
            }
            if writes.raw && writes.typed && writes.image && writes.raw_title_address {
                break;
            }
        }
        writes
    }
}

/// Whether a module stores to buffers, at how many sites, the roots of those
/// by set 1, and at how many nothing says which root it is, if one.
#[cfg(test)]
pub(crate) fn store_sites(words: &[u32], push: &[PushWord]) -> (bool, usize, Vec<u8>, usize) {
    let effects = BufferEffects::from_spirv(words, false);
    let writes = super::root_writes::RootWrites::inspect(words, push).unwrap();
    (effects.raw, effects.physical_stores, writes.viewed, writes.unresolved)
}

/// LocalSize of a compute module: OpExecutionMode (16) with mode 17.
fn local_size(words: &[u32]) -> [u32; 3] {
    local_size_from_words(words.iter().copied())
}

fn local_size_from_words(mut words: impl Iterator<Item = u32>) -> [u32; 3] {
    let _ = words.nth(4);
    while let Some(header) = words.next() {
        let (len, op) = ((header >> 16) as usize, header & 0xffff);
        if op == 16 && len == 6 {
            match (words.next(), words.next(), words.next(), words.next(), words.next()) {
                (Some(_), Some(17), Some(x), Some(y), Some(z)) => return [x, y, z],
                (Some(_), Some(_), Some(_), Some(_), Some(_)) => continue,
                _ => break,
            }
        }
        // Execution modes come before any function; stop at the first one.
        if len == 0 || op == 54 {
            break;
        }
        if len > 1 && words.nth(len - 2).is_none() {
            break;
        }
    }
    [1, 1, 1]
}

/// Single-pass scanner for cached SPIR-V from a compatible prior compiler stamp.
/// Extracts `LocalSize` and reports whether the shader uses legacy unconditional
/// `UnpackHalf2x16 -> OpImageWrite` or `OpImageRead/Fetch/Gather/Sample -> PackHalf2x16`
/// so only affected `d16` I/O shaders recompile while the rest of the warm cache stays hit.
fn scan_legacy_d16_and_local_size(mut words: impl Iterator<Item = u32>) -> ([u32; 3], bool) {
    let mut threads = [1u32; 3];
    let _ = words.nth(4);
    let mut glsl_id = 0u32;
    let mut unpack_ids = std::collections::HashSet::new();
    let mut img_read_ids = std::collections::HashSet::new();
    let mut extract_from_unpack = std::collections::HashSet::new();
    let mut extract_from_img = std::collections::HashSet::new();
    let mut composite_from_unpack = std::collections::HashSet::new();
    let mut composite_from_img = std::collections::HashSet::new();
    let mut inst = Vec::with_capacity(16);
    while let Some(header) = words.next() {
        let (len, op) = ((header >> 16) as usize, header & 0xffff);
        if len == 0 {
            break;
        }
        inst.clear();
        inst.push(header);
        for _ in 1..len {
            let Some(w) = words.next() else { return (threads, false); };
            inst.push(w);
        }
        match op {
            16 if len == 6 && inst[2] == 17 => {
                threads = [inst[3], inst[4], inst[5]];
            }
            // OpExtInstImport "GLSL.std.450"
            11 if len >= 3 && inst[2] == u32::from_le_bytes(*b"GLSL") => {
                glsl_id = inst[1];
            }
            // OpExtInst
            12 if len >= 6 && glsl_id != 0 && inst[3] == glsl_id => {
                let ext_op = inst[4];
                if ext_op == 62 {
                    // UnpackHalf2x16
                    unpack_ids.insert(inst[2]);
                } else if ext_op == 58 && composite_from_img.contains(&inst[5]) {
                    // PackHalf2x16 fed by an image/texel load
                    return (threads, true);
                }
            }
            // OpImageSample*, OpImageFetch, OpImageGather, OpImageRead
            87 | 88 | 89 | 90 | 95 | 96 | 98 if len >= 3 => {
                img_read_ids.insert(inst[2]);
            }
            // OpCompositeExtract
            81 if len >= 4 => {
                let src = inst[3];
                if unpack_ids.contains(&src) {
                    extract_from_unpack.insert(inst[2]);
                }
                if img_read_ids.contains(&src) {
                    extract_from_img.insert(inst[2]);
                }
            }
            // OpCompositeConstruct
            80 if len >= 4 => {
                let mut from_unpack = false;
                let mut from_img = false;
                for &arg in &inst[3..] {
                    if extract_from_unpack.contains(&arg) {
                        from_unpack = true;
                    }
                    if extract_from_img.contains(&arg) {
                        from_img = true;
                    }
                }
                if from_unpack {
                    composite_from_unpack.insert(inst[2]);
                }
                if from_img {
                    composite_from_img.insert(inst[2]);
                }
            }
            // OpImageWrite
            99 if len >= 4 && composite_from_unpack.contains(&inst[3]) => {
                return (threads, true);
            }
            _ => {}
        }
    }
    (threads, false)
}

pub(crate) fn create_compute_vk(
    gpu: &Gpu,
    layout: vk::PipelineLayout,
    vk_cache: vk::PipelineCache,
    mut words: Vec<u32>,
    flags: vk::PipelineCreateFlags,
) -> std::result::Result<(vk::Pipeline, bool), (vk::Result, String)> {
    gpu.buffer_views.bound(&mut words);
    create_bound_compute(gpu, layout, vk_cache, words, flags)
}

fn create_bound_compute(
    gpu: &Gpu,
    layout: vk::PipelineLayout,
    vk_cache: vk::PipelineCache,
    mut words: Vec<u32>,
    flags: vk::PipelineCreateFlags,
) -> std::result::Result<(vk::Pipeline, bool), (vk::Result, String)> {
    let device = &gpu.device;
    if crate::live::on(crate::live::Id::PlainTexels) {
        let plain = super::halves::plain_texels(&mut words);
        if plain != 0 {
            static SAID: AtomicU64 = AtomicU64::new(0);
            let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 40 || n.is_power_of_two() {
                eprintln!("oldwolf plain texels | program n={n} coordinates={plain} words={}", words.len());
            }
        }
    }
    if crate::gpu::validation_fixes() && !gpu.shader_resource_min_lod
        && crate::spirv::validation::needs_min_lod(&words)
    {
        return Err((vk::Result::ERROR_FEATURE_NOT_PRESENT, "compute shader requires shaderResourceMinLod".to_owned()));
    }
    let layout = gpu.buffer_views.layout_for(gpu, layout, &[&words])
        .map_err(|e| (vk::Result::ERROR_UNKNOWN, format!("{e:#}")))?;
    let module = unsafe {
        device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
    }
    .map_err(|e| (e, format!("shader module: {e:?}")))?;
    let key = crate::pipeline_journal::compute_key(&words, c"main");
    // Free SPIR-V words before invoking the driver compiler.
    drop(words);
    let mut feedback = vk::PipelineCreationFeedback::default();
    let mut report =
        vk::PipelineCreationFeedbackCreateInfo::default().pipeline_creation_feedback(&mut feedback);
    let mut info = vk::ComputePipelineCreateInfo::default()
        .flags(flags)
        .stage(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main"),
        )
        .layout(layout);
    if vk_cache != vk::PipelineCache::null() {
        info = info.push_next(&mut report);
    }
    let created = unsafe { crate::pipeline_journal::compute(device, vk_cache, key, "native compute", &info) };
    unsafe { device.destroy_shader_module(module, None) };
    let created = created.map_err(|e| (vk::Result::ERROR_UNKNOWN, format!("{e:#}")))?;
    let pipeline = unsafe { crate::pipeline_journal::pipeline_result(device, created) }
        .map_err(|e| (e, format!("native compute pipeline: {e:?}")))?;
    let hit = feedback.flags.contains(
        vk::PipelineCreationFeedbackFlags::VALID | vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT
    );
    Ok((pipeline, hit))
}

impl NativeCompute {
    /// How many pixels each thread writes, for the two programs that write
    /// every pixel of their target; 0 for all others. Their code was read:
    /// 10a7717f has no branch and writes 2 by 2 pixels a thread, 8a906655
    /// writes the pixel of its thread and leaves out only those past the edge.
    /// Counting writes alone proves nothing: the one branch of another program
    /// may leave out pixels in the middle, and those would keep old bytes.
    pub(super) fn depth_uav_writes_per_thread(&self) -> u32 {
        if !["10a7717f63ad1447", "8a906655c214645f"].iter().any(|name| self.name.starts_with(name)) {
            return 0;
        }
        *self.depth_uav_writes_per_thread.get_or_init(|| {
            let guard = self.words.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(words) = guard.as_deref() {
                return static_depth_uav_writes_per_thread(words);
            }
            drop(guard);
            let Some(path) = self.cache_path.as_deref() else { return 0 };
            let Ok(words) = Prepared::read_cached_words(path, self.word_count) else { return 0 };
            static_depth_uav_writes_per_thread(&words)
        })
    }

    #[cfg(test)]
    pub(super) fn test_from_spirv(
        gpu: Arc<Gpu>,
        layout: vk::PipelineLayout,
        words: Vec<u32>,
    ) -> Arc<Self> {
        Self::test_from_spirv_with(gpu, layout, words, None, 2)
    }

    /// OW-RTMEMORY: a test program with a cache path (a `.tmem.owc` name
    /// makes it a title-memory program, as `title_memory()` reads it) and
    /// its push size.
    #[cfg(test)]
    pub(super) fn test_from_spirv_with(
        gpu: Arc<Gpu>,
        layout: vk::PipelineLayout,
        words: Vec<u32>,
        cache_path: Option<std::path::PathBuf>,
        push_dwords: u32,
    ) -> Arc<Self> {
        let word_count = words.len();
        let threads = local_size(&words);
        Arc::new(Self {
            threads,
            gpu,
            layout,
            variants: None,
            noop: vk::Pipeline::null(),
            cache: None,
            shared: None,
            words: Mutex::new(Some(words)),
            buffer_effects: OnceLock::new(),
            root_writes: OnceLock::new(),
            root_spans: OnceLock::new(),
            bounded_pipeline: OnceLock::new(),
            pack64_pipeline: OnceLock::new(),
            handopt_pack64_pipeline: OnceLock::new(),
            handopt_pack64_queued: AtomicBool::new(false),
            depth_uav_writes_per_thread: OnceLock::new(),
            pack64_shape: super::pack64::shape_fits(threads),
            pack64_listed: false,
            pack64_proven: false,
            pack64_auto_indirect: false,
            pack64_tier: std::sync::atomic::AtomicU8::new(0),
            pack64_queued: AtomicBool::new(false),
            paged: crate::title_memory::is_variant(cache_path.as_deref()),
            cache_path,
            word_count,
            active: AtomicU64::new(0),
            stage: Mutex::new(ComputeStage::Unbuilt),
            stage_cv: Condvar::new(),
            retired_local: Mutex::new(Vec::new()),
            counted: AtomicBool::new(false),
            queued: AtomicBool::new(false),
            bounded_queued: AtomicBool::new(false),
            prioritized: AtomicBool::new(false),
            upgrade_queued: AtomicBool::new(false),
            upgrade_prioritized: AtomicBool::new(false),
            name: "test-records-sync".into(),
            real_rays: false,
            skip: super::skip::SkipCache::new("test-records-sync"),
            ambient_role: None,
            sky_rays: false,
            reflections: false,
            push: Vec::new(),
            push_dwords,
            table_uses: Vec::new(),
            dynamic_tables: false,
        })
    }

    pub(super) fn new(
        gpu: &Arc<Gpu>,
        layout: vk::PipelineLayout,
        noop: vk::Pipeline,
        cache: Option<Arc<crate::pipeline_cache::SharedPipelineCache>>,
        shared: Option<Shared>,
        p: Prepared,
        name: String,
        ambient_role: Option<super::ambient::Role>,
    ) -> Self {
        let skip = super::skip::SkipCache::new(&name);
        let real_rays = p.cache_path.as_deref().and_then(|path| path.file_name()?.to_str()).is_some_and(super::own_memory::real_rays);
        let pack64_shape = super::pack64::shape_fits(p.threads);
        let pack64_listed = pack64_shape && super::pack64::listed(&name);
        let pack64_proven = pack64_shape && super::pack64::proven(&name);
        let pack64_auto_indirect = pack64_shape && super::pack64::auto_indirect_allowed(&name);
        let paged = crate::title_memory::is_variant(p.cache_path.as_deref());
        let words = (!p.words.is_empty()).then_some(p.words);
        if crate::image_memory::scratch_budget() {
            COMPUTE_RECIPES.fetch_add(1, Ordering::Relaxed);
            COMPUTE_WORD_BYTES.fetch_add(words.as_ref().map_or(0, |words| words.capacity() as u64 * 4), Ordering::Relaxed);
        }
        Self {
            threads: p.threads,
            variants: ComputeVariants::for_name(&name),
            gpu: gpu.clone(),
            layout,
            noop,
            cache,
            shared,
            words: Mutex::new(words),
            buffer_effects: p.buffer_effects,
            root_writes: OnceLock::new(),
            root_spans: OnceLock::new(),
            bounded_pipeline: OnceLock::new(),
            pack64_pipeline: OnceLock::new(),
            handopt_pack64_pipeline: OnceLock::new(),
            handopt_pack64_queued: AtomicBool::new(false),
            depth_uav_writes_per_thread: OnceLock::new(),
            pack64_shape,
            pack64_listed,
            pack64_proven,
            pack64_auto_indirect,
            pack64_tier: std::sync::atomic::AtomicU8::new(0),
            pack64_queued: AtomicBool::new(false),
            cache_path: p.cache_path,
            word_count: p.word_count,
            active: AtomicU64::new(0),
            stage: Mutex::new(ComputeStage::Unbuilt),
            stage_cv: Condvar::new(),
            retired_local: Mutex::new(Vec::new()),
            counted: AtomicBool::new(false),
            queued: AtomicBool::new(false),
            bounded_queued: AtomicBool::new(false),
            prioritized: AtomicBool::new(false),
            upgrade_queued: AtomicBool::new(false),
            upgrade_prioritized: AtomicBool::new(false),
            real_rays,
            paged,
            sky_rays: name == super::probe_rays::PROGRAM,
            reflections: name == super::missed_reflections::PROGRAM,
            name,
            skip,
            ambient_role,
            push: p.push,
            push_dwords: p.push_dwords,
            table_uses: p.table_uses,
            dynamic_tables: p.dynamic_tables,
        }
    }

    pub(super) fn word_count(&self) -> usize {
        self.word_count
    }

    /// Its rays go through trees of ours (`super::own_memory`).
    pub(super) fn has_real_rays(&self) -> bool {
        self.real_rays
    }

    /// Translated with the title page directory (`crate::title_memory`).
    pub(super) fn title_memory(&self) -> bool {
        self.paged
    }

    /// Whether a usable pipeline (fast or optimized) is ready.
    pub(super) fn ready(&self) -> bool {
        if self.active.load(Ordering::Acquire) != 0 {
            return true;
        }
        matches!(*self.stage.lock().unwrap_or_else(|e| e.into_inner()), ComputeStage::Failed(_))
    }

    pub(super) fn needs_upgrade(&self) -> bool {
        matches!(
            *self.stage.lock().unwrap_or_else(|e| e.into_inner()),
            ComputeStage::FastReady(_)
        )
    }

    fn take_words(&self, words: &mut Option<Vec<u32>>) -> Option<Vec<u32>> {
        // A shader without an OWC file may still need its source for the
        // alternate pipeline when a later dispatch first binds a direct root.
        if self.cache_path.is_none() && (self.pack64_eligible() || super::root_bounds::enabled()) {
            let source = words.as_ref()?;
            if self.pack64_eligible() {
                return Some(source.clone());
            }
            self.inspect_spirv(source);
            if self.root_writes().is_some_and(|writes| {
                !super::root_bounds::plan(writes, &self.push, self.push_dwords).is_empty()
            }) {
                return Some(source.clone());
            }
        }
        let words = words.take()?;
        if crate::image_memory::scratch_budget() && self.shared.is_some() {
            COMPUTE_WORD_BYTES.fetch_sub(words.capacity() as u64 * 4, Ordering::Relaxed);
        }
        Some(words)
    }

    pub(super) fn spirv_words(&self, final_use: bool) -> std::result::Result<Vec<u32>, String> {
        {
            let mut guard = self.words.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(w) = guard.as_ref() {
                return Ok(if final_use {
                    self.take_words(&mut guard).unwrap()
                } else {
                    w.clone()
                });
            }
        }
        let path = self.cache_path.as_deref().ok_or_else(|| "compute SPIR-V unavailable".to_owned())?;
        Prepared::read_cached_words(path, self.word_count)
    }

    fn load_spirv(&self, final_use: bool) -> std::result::Result<Vec<u32>, String> {
        let mut words = self.spirv_words(final_use)?;
        if self.real_rays {
            super::ray_diag::repair(&self.name, &mut words);
        }
        super::own_memory::any_frame(&self.name, &mut words);
        if crate::live::on(crate::live::Id::GpuShaderCleanup) {
            super::gpu_fps::cleanup_spirv(&mut words);
        }
        if crate::copy_backing::enabled() || crate::guest::core_memory::enabled() {
            self.inspect_spirv(&words);
        }
        Ok(words)
    }

    fn inspect_spirv(&self, words: &[u32]) -> BufferEffects {
        let effects = *self.buffer_effects.get_or_init(|| BufferEffects::from_spirv(words, false));
        if effects.raw && self.push.iter().any(|word| word.root == RootType::Descriptor) {
            self.root_writes.get_or_init(|| super::root_writes::RootWrites::inspect(words, &self.push));
        }
        effects
    }

    pub(super) fn buffer_effects(&self) -> BufferEffects {
        if !crate::copy_backing::enabled() && !crate::guest::core_memory::enabled() {
            return BufferEffects::UNKNOWN;
        }
        self.buffer_effects.get().copied().unwrap_or_else(|| self.spirv_words(false)
            .map_or(BufferEffects::UNKNOWN, |words| self.inspect_spirv(&words)))
    }

    /// True when this compute shader was lowered without `title_memory`, uses
    /// no descriptor tables, and dereferences raw 48-bit title VAs directly as
    /// Vulkan device addresses (e.g. BVH builder shaders). Under core memory
    /// those raw title VAs overlap live host-imported Vulkan BDAs, causing
    /// stray writes into live title CPU memory and garbage loop bounds (TDR).
    pub(super) fn uses_untranslated_raw_title_memory(&self) -> bool {
        static SKIP: OnceLock<bool> = OnceLock::new();
        static ALL: OnceLock<bool> = OnceLock::new();
        let enabled = *SKIP.get_or_init(|| {
            std::env::var_os("OLDWOLF_CORE_SKIP_RAW_TITLE_CS").is_none_or(|v| v != "0")
        });
        // OLDWOLF_CORE_SKIP_RAW_TITLE_ALL=1: also skip raw-title-VA shaders that use
        // descriptor tables (RT traversal), not only the tableless BVH builders.
        let all = *ALL.get_or_init(|| std::env::var_os("OLDWOLF_CORE_SKIP_RAW_TITLE_ALL").is_some_and(|v| v == "1"));
        crate::guest::core_memory::enabled()
            && enabled
            && !self.title_memory()
            && !self.real_rays
            && (all || (self.table_uses.is_empty() && !self.dynamic_tables))
            && self.buffer_effects().raw_title_address
    }

    pub(super) fn root_writes(&self) -> Option<&super::root_writes::RootWrites> {
        self.root_writes.get().and_then(Option::as_ref)
    }

    pub(super) fn root_span_words(&self) -> &[super::root_bounds::SpanWord] {
        if !super::root_bounds::enabled() {
            return &[];
        }
        self.root_spans.get_or_init(|| {
            // Prepared can supply the effect flags before the native pipeline
            // has loaded its words and recorded which slots own the writes.
            if self.buffer_effects().raw && self.root_writes.get().is_none()
                && let Ok(words) = self.spirv_words(false)
            {
                self.inspect_spirv(&words);
            }
            self.root_writes().map_or_else(Vec::new, |writes| {
                let plan = super::root_bounds::plan(writes, &self.push, self.push_dwords);
                if writes.unresolved != 0 {
                    let checked = if super::root_bounds::guard_unattributed() && !plan.is_empty() { writes.unbound.len() } else { 0 };
                    eprintln!("oldwolf root write bounds coverage | shader={} guarded_slots={} unattributed_writes={} span_checked={} uncovered={}",
                        self.name, plan.len(), writes.unresolved, checked, writes.unresolved - checked);
                }
                plan
            })
        })
    }

    pub(super) fn pipeline_work_pending(&self, bounded: bool) -> bool {
        if bounded {
            self.bounded_queued.load(Ordering::Acquire) && !self.bounded_ready()
        } else {
            self.queued.load(Ordering::Acquire) && !self.ready()
        }
    }

    /// Waits for queued compute (or bounded-compute) pipeline work without
    /// holding any shared device/queue locks.
    pub(super) fn wait_pipeline_ready(&self, bounded: bool, shutdown: &AtomicBool) {
        if !self.pipeline_work_pending(bounded) {
            return;
        }
        let mut st = self.stage.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let pending = if bounded {
                self.bounded_queued.load(Ordering::Acquire) && !self.bounded_ready()
            } else {
                self.queued.load(Ordering::Acquire)
                    && self.active.load(Ordering::Acquire) == 0
                    && !matches!(*st, ComputeStage::Failed(_))
            };
            if !pending || shutdown.load(Ordering::Acquire) {
                break;
            }
            let (next, _) = self
                .stage_cv
                .wait_timeout(st, std::time::Duration::from_millis(5))
                .unwrap_or_else(|e| e.into_inner());
            st = next;
        }
    }

    pub(super) fn bounded_ready(&self) -> bool {
        self.bounded_pipeline.get().is_some()
    }

    fn build_bounded(&self) {
        self.bounded_pipeline.get_or_init(|| {
            let words = self.spirv_words(false)?;
            let writes = self.root_writes().ok_or_else(|| "missing root write analysis".to_owned())?;
            let mut words = super::root_bounds::rewrite(&words, writes, self.root_span_words())
                .ok_or_else(|| "could not apply compute root write bounds".to_owned())?;
            super::own_memory::any_frame(&self.name, &mut words);
            let cache = self.cache.as_ref().map_or(vk::PipelineCache::null(), |c| c.compile_handle());
            let begin = std::time::Instant::now();
            static FAST_BOUNDS: OnceLock<bool> = OnceLock::new();
            let mut flags = compute_pipeline_flags();
            if self.word_count >= 100_000 && *FAST_BOUNDS.get_or_init(|| {
                std::env::var_os("OLDWOLF_FAST_BOUNDED_COMPUTE").is_none_or(|v| v != "0")
            }) {
                flags |= vk::PipelineCreateFlags::DISABLE_OPTIMIZATION;
            }
            let _permit = crate::pipeline_cache::parallel_title_pipelines().then(|| {
                let kind = if self.word_count >= crate::pipeline_cache::GIANT_WORDS {
                    if flags.contains(vk::PipelineCreateFlags::DISABLE_OPTIMIZATION) {
                        crate::pipeline_cache::CompileKind::GiantFast(self.word_count)
                    } else {
                        crate::pipeline_cache::CompileKind::GiantOpt(self.word_count)
                    }
                } else {
                    crate::pipeline_cache::CompileKind::Normal(self.word_count)
                };
                crate::pipeline_cache::compile_limiter().acquire_kind(kind)
            });
            let (pipeline, hit) = create_compute_vk(&self.gpu, self.layout, cache, words, flags)
                .map_err(|(_, reason)| reason)?;
            if let Some(cache) = &self.cache {
                cache.note_live_result(hit);
            }
            eprintln!("oldwolf bounded compute | shader={} cache_hit={hit} compile_ms={:.3}",
                self.name, begin.elapsed().as_secs_f64() * 1000.0);
            Ok(OwnedPipeline::new(self.gpu.clone(), pipeline))
        });
        let _stage = self.stage.lock().unwrap_or_else(|error| error.into_inner());
        self.stage_cv.notify_all();
    }

    pub(super) fn pack64_eligible(&self) -> bool {
        self.pack64_listed || self.pack64_proven || self.pack64_shape
    }

    /// Explicitly enabled via `CS_PACK64_PROVEN` or `OLDWOLF_CS_PACK64_KEYS`.
    pub(super) fn pack64_explicit(&self) -> bool {
        (self.pack64_proven && crate::live::on(crate::live::Id::CsPack64Proven))
            || (self.pack64_listed && crate::live::on(crate::live::Id::CsPack64))
    }

    /// Allowed to pay the 1-thread indirect `guard_dispatch` + barrier when packed.
    pub(super) fn pack64_indirect_ok(&self) -> bool {
        self.pack64_explicit() || self.pack64_auto_indirect
    }

    /// Whether a live switch wants this program packed now.
    pub(super) fn pack64_wanted(&self) -> bool {
        if self.pack64_explicit() {
            return true;
        }
        if !self.pack64_shape {
            return false;
        }
        let mode = crate::live::int(crate::live::Id::CsPack64Auto);
        if mode <= 0 {
            return false;
        }
        match self.pack64_tier.load(Ordering::Relaxed) {
            0 | 1 => true,
            2 => mode >= 2,
            _ => false,
        }
    }

    /// The packed pipeline once it is built. The first ask enqueues it on a
    /// single background worker thread so no dispatch stalls and threads never
    /// multiply; callers run the unpacked pipeline until it is ready.
    pub(super) fn pack64_ready(self: &Arc<Self>) -> Option<std::result::Result<vk::Pipeline, String>> {
        if (crate::live::on(crate::live::Id::LightHistoryOpt)
            || crate::live::on(crate::live::Id::GpuShaderOpt))
            && self.name.starts_with(super::vgpr_opt::HANDOPT_7DC3_NAME)
        {
            if let Some(opt) = self.handopt_pack64_pipeline.get() {
                if let Some(res) = opt {
                    return Some(res.as_ref().map(|p| p.handle).map_err(Clone::clone));
                }
            } else if !self.handopt_pack64_queued.swap(true, Ordering::AcqRel) {
                pack64_worker().push(self.clone());
            }
        }
        if let Some(built) = self.pack64_pipeline.get() {
            return Some(built.as_ref().map(|pipeline| pipeline.handle).map_err(Clone::clone));
        }
        if !self.pack64_queued.swap(true, Ordering::AcqRel) {
            pack64_worker().push(self.clone());
        }
        None
    }

    pub(super) fn build_handopt_pack64(&self) {
        self.handopt_pack64_pipeline.get_or_init(|| {
            if !self.name.starts_with(super::vgpr_opt::HANDOPT_7DC3_NAME) {
                return None;
            }
            let source = self.spirv_words(false).ok()?;
            let pack64_words = super::pack64::load_or_build(
                &self.name,
                self.cache_path.as_deref(),
                &source,
            )
            .ok()?;
            let hand_words = super::vgpr_opt::handopt_7dc3_pack64(&self.name, &pack64_words)?;
            let cache = self
                .cache
                .as_ref()
                .map_or(vk::PipelineCache::null(), |c| c.compile_handle());
            let begin = std::time::Instant::now();
            let flags = compute_pipeline_flags();
            match create_compute_vk(&self.gpu, self.layout, cache, hand_words, flags) {
                Ok((pipeline, hit)) => {
                    if let Some(cache) = &self.cache {
                        cache.note_live_result(hit);
                    }
                    eprintln!(
                        "oldwolf gpu shader opt | shader={} variant=handopt-13fetch cache_hit={hit} compile_ms={:.3}",
                        self.name,
                        begin.elapsed().as_secs_f64() * 1000.0
                    );
                    Some(Ok(OwnedPipeline::new(self.gpu.clone(), pipeline)))
                }
                Err((_, reason)) => {
                    eprintln!(
                        "oldwolf gpu shader opt | shader={} variant=handopt-13fetch failed={reason}, keeping orig",
                        self.name
                    );
                    None
                }
            }
        });
    }

    fn packed_words(&self) -> std::result::Result<Vec<u32>, String> {
        let source = self.spirv_words(false)?;
        let mut words = super::pack64::load_or_build(&self.name, self.cache_path.as_deref(), &source)?;
        super::own_memory::any_frame(&self.name, &mut words);
        if crate::live::on(crate::live::Id::GpuShaderCleanup) {
            super::gpu_fps::cleanup_spirv(&mut words);
        }
        Ok(words)
    }

    pub(super) fn variant_pipeline(
        self: &Arc<Self>, compiler: &ComputeCompiler, original: vk::Pipeline, packed64: bool,
    ) -> vk::Pipeline {
        let Some(variants) = &self.variants else { return original };
        if original == self.noop {
            return original;
        }
        let flags = variants.active();
        let Some(idx) = flags.compute_slot_index() else { return original };
        variants.slots[usize::from(packed64)][idx].select(original, || {
            compiler.queue_uniform(self.word_count(), CompileTarget::VariantCompute(self.clone(), packed64, flags));
        })
    }

    fn build_variant(&self, packed64: bool, flags: VariantFlags) {
        let Some(variants) = &self.variants else { return };
        let Some(idx) = flags.compute_slot_index() else { return };
        let Ok(mut words) = (if packed64 { self.packed_words() } else { self.load_spirv(false) }) else { return };
        let forwarded = if flags.packed { super::packed_fields::forward(&mut words) } else { 0 };
        let quad_rewritten = if flags.quad_shuffle { super::quad_shuffle_opt::rewrite(&mut words) } else { 0 };
        let (saved, base_clamped) = if flags.base_clamp {
            self.gpu.buffer_views.bound_compute_base_clamp(&mut words, flags.uniform)
        } else if flags.uniform {
            (self.gpu.buffer_views.bound_uniform(&mut words), 0)
        } else {
            self.gpu.buffer_views.bound(&mut words);
            (0, 0)
        };
        if (!flags.packed || forwarded == 0)
            && (!flags.quad_shuffle || quad_rewritten == 0)
            && (!flags.uniform || saved == 0)
            && (!flags.base_clamp || base_clamped == 0)
        {
            return;
        }
        let cache = self.cache.as_ref().map_or(vk::PipelineCache::null(), |c| c.compile_handle());
        match create_bound_compute(&self.gpu, self.layout, cache, words, compute_pipeline_flags()) {
            Ok((pipeline, hit)) => {
                if let Some(cache) = &self.cache { cache.note_live_result(hit); }
                variants.slots[usize::from(packed64)][idx].publish(self.gpu.clone(), pipeline, flags, &self.name);
            }
            Err((_, why)) => eprintln!("oldwolf {} | keeping original {}: {why}", flags.log_name(), self.name),
        }
    }

    pub(super) fn pack64_pipeline(&self) -> Result<vk::Pipeline> {
        self.pack64_pipeline
            .get_or_init(|| {
                let words = self.packed_words()?;
                let cache = self
                    .cache
                    .as_ref()
                    .map_or(vk::PipelineCache::null(), |c| c.compile_handle());
                let begin = std::time::Instant::now();
                let flags = compute_pipeline_flags();
                let (pipeline, hit) =
                    create_compute_vk(&self.gpu, self.layout, cache, words, flags)
                        .map_err(|(_, reason)| reason)?;
                if let Some(cache) = &self.cache {
                    cache.note_live_result(hit);
                }
                eprintln!(
                    "oldwolf cs pack64 | shader={} cache_hit={hit} compile_ms={:.3}",
                    self.name,
                    begin.elapsed().as_secs_f64() * 1000.0
                );
                Ok(OwnedPipeline::new(self.gpu.clone(), pipeline))
            })
            .as_ref()
            .map(|pipeline| pipeline.handle)
            .map_err(|reason| anyhow::anyhow!("pack64 compute {}: {reason}", self.name))
    }

    pub(super) fn bounded_pipeline(&self) -> Result<vk::Pipeline> {
        if self.bounded_queued.load(Ordering::Acquire) {
            let mut stage = self.stage.lock().unwrap_or_else(|e| e.into_inner());
            while !self.bounded_ready() {
                stage = self.stage_cv.wait(stage).unwrap_or_else(|e| e.into_inner());
            }
        } else {
            self.build_bounded();
        }
        self.bounded_pipeline.get().expect("bounded compile completed").as_ref().map(|pipeline| pipeline.handle)
            .map_err(|reason| anyhow::anyhow!("bounded compute {}: {reason}", self.name))
    }

    fn mark_counted(&self) {
        if !self.counted.swap(true, Ordering::Relaxed) {
            if crate::image_memory::scratch_budget() && self.shared.is_some() && self.active.load(Ordering::Relaxed) != 0 {
                COMPUTE_READY.fetch_add(1, Ordering::Relaxed);
            }
            crate::status::count(&crate::status::SHADERS_BUILT);
        }
    }

    fn retire_pipeline(&self, old: vk::Pipeline) {
        if old == vk::Pipeline::null() || old == self.noop {
            return;
        }
        if let Some(shared) = &self.shared {
            shared
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retired
                .push(Keep::Pipeline(OwnedPipeline::new(self.gpu.clone(), old)));
        } else {
            self.retired_local
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(old);
        }
    }

    /// Cache-only lookup (`FAIL_ON_PIPELINE_COMPILE_REQUIRED`): zero LLVM work.
    /// Returns `Ok(true)` if optimized hit, `Ok(false)` if fast hit (needs upgrade),
    /// `Err(())` if cache miss or cache control unavailable.
    fn try_cache_hit(&self) -> std::result::Result<bool, ()> {
        if !self.gpu.pipeline_cache_control {
            return Err(());
        }
        let Some(cache) = &self.cache else {
            return Err(());
        };
        let words = self.load_spirv(false).map_err(|_| ())?;
        let vk_cache = cache.handle();
        let configured_flags = compute_pipeline_flags();
        let probe_opt = create_compute_vk(
            &self.gpu,
            self.layout,
            vk_cache,
            words.clone(),
            configured_flags | vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED,
        );
        if let Ok((pipe, _)) = probe_opt {
            cache.note_live_result(true);
            let mut st = self.stage.lock().unwrap_or_else(|e| e.into_inner());
            if matches!(*st, ComputeStage::BuildingFast | ComputeStage::Unbuilt) {
                self.active.store(vk::Handle::as_raw(pipe), Ordering::Release);
                *st = ComputeStage::OptimizedReady(pipe);
                if crate::image_memory::scratch_budget() {
                    self.take_words(&mut self.words.lock().unwrap_or_else(|e| e.into_inner()));
                }
                self.mark_counted();
                self.stage_cv.notify_all();
                return Ok(true);
            }
            unsafe { self.gpu.device.destroy_pipeline(pipe, None) };
            return Ok(true);
        }
        if configured_flags.is_empty() && matches!(
            crate::pipeline_cache::fast_pso_mode(),
            crate::pipeline_cache::FastPsoMode::DisableOptGiants
                | crate::pipeline_cache::FastPsoMode::DisableOpt
        ) {
            let probe_fast = create_compute_vk(
                &self.gpu,
                self.layout,
                vk_cache,
                words,
                vk::PipelineCreateFlags::DISABLE_OPTIMIZATION
                    | vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED,
            );
            if let Ok((pipe, _)) = probe_fast {
                cache.note_live_result(true);
                let mut st = self.stage.lock().unwrap_or_else(|e| e.into_inner());
                if matches!(*st, ComputeStage::BuildingFast | ComputeStage::Unbuilt) {
                    self.active.store(vk::Handle::as_raw(pipe), Ordering::Release);
                    *st = ComputeStage::FastReady(pipe);
                    self.mark_counted();
                    self.stage_cv.notify_all();
                    return Ok(false);
                }
                unsafe { self.gpu.device.destroy_pipeline(pipe, None) };
                return Ok(false);
            }
        }
        Err(())
    }

    /// Builds the first usable pipeline (non-blocking if another worker already claimed it).
    /// Returns `true` if a background optimized upgrade should be queued.
    pub(super) fn build_initial(&self, wait_if_busy: bool) -> bool {
        if self.active.load(Ordering::Acquire) != 0 {
            return false;
        }
        {
            let mut st = self.stage.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                match &*st {
                    ComputeStage::Unbuilt => {
                        *st = ComputeStage::BuildingFast;
                        break;
                    }
                    ComputeStage::BuildingFast => {
                        if !wait_if_busy {
                            return false;
                        }
                        st = self.stage_cv.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                    ComputeStage::FastReady(_) => return true,
                    ComputeStage::Upgrading(_)
                    | ComputeStage::OptimizedReady(_)
                    | ComputeStage::Failed(_) => return false,
                }
            }
        }

        // Step 0: instant cache-only probe (no compile permit needed).
        if let Ok(is_opt) = self.try_cache_hit() {
            return !is_opt;
        }

        let configured_flags = compute_pipeline_flags();
        let mode = if configured_flags.is_empty() {
            crate::pipeline_cache::fast_pso_mode()
        } else {
            crate::pipeline_cache::FastPsoMode::Off
        };
        let is_giant = self.word_count >= crate::pipeline_cache::GIANT_WORDS;

        // Opt-in noop mode (`OLDWOLF_PSO_FAST=noop` only; default OFF):
        // bind the shared valid no-op pipeline immediately and compile optimized in background.
        if mode == crate::pipeline_cache::FastPsoMode::Noop
            && !crate::image_memory::scratch_budget()
            && is_giant
            && self.noop != vk::Pipeline::null()
        {
            let mut st = self.stage.lock().unwrap_or_else(|e| e.into_inner());
            self.active
                .store(vk::Handle::as_raw(self.noop), Ordering::Release);
            *st = ComputeStage::FastReady(self.noop);
            self.mark_counted();
            self.stage_cv.notify_all();
            return true;
        }

        let use_disable_opt = mode == crate::pipeline_cache::FastPsoMode::DisableOpt
            || (mode == crate::pipeline_cache::FastPsoMode::DisableOptGiants && is_giant);
        let kind = match (is_giant, use_disable_opt) {
            (false, _) => crate::pipeline_cache::CompileKind::Normal(self.word_count),
            (true, true) => crate::pipeline_cache::CompileKind::GiantFast(self.word_count),
            (true, false) => crate::pipeline_cache::CompileKind::GiantOpt(self.word_count),
        };
        let _permit = crate::pipeline_cache::compile_limiter().acquire_kind(kind);
        let clock = std::time::Instant::now();
        let flags = if use_disable_opt {
            vk::PipelineCreateFlags::DISABLE_OPTIMIZATION
        } else {
            configured_flags
        };
        let vk_cache = self
            .cache
            .as_ref()
            .map_or(vk::PipelineCache::null(), |c| c.compile_handle());
        let res = self.load_spirv(!use_disable_opt).and_then(|words| {
            create_compute_vk(&self.gpu, self.layout, vk_cache, words, flags).map_err(|(_, e)| e)
        });
        let ms = clock.elapsed().as_secs_f64() * 1000.0;

        match res {
            Ok((pipe, cache_hit)) => {
                if let Some(cache) = &self.cache {
                    cache.note_live_result(cache_hit);
                }
                let mut st = self.stage.lock().unwrap_or_else(|e| e.into_inner());
                self.active.store(vk::Handle::as_raw(pipe), Ordering::Release);
                *st = if use_disable_opt {
                    ComputeStage::FastReady(pipe)
                } else {
                    ComputeStage::OptimizedReady(pipe)
                };
                self.mark_counted();
                self.stage_cv.notify_all();
                if ms >= 100.0 {
                    println!(
                        "oldwolf native compute pso | hash={} fast={use_disable_opt} hit={cache_hit} ms={ms:.1} words={}",
                        self.name, self.word_count,
                    );
                }
                use_disable_opt
            }
            Err(err) => {
                let mut st = self.stage.lock().unwrap_or_else(|e| e.into_inner());
                *st = ComputeStage::Failed(err.clone());
                self.mark_counted();
                self.stage_cv.notify_all();
                println!(
                    "oldwolf native compute pso | hash={} fast={use_disable_opt} ms={ms:.1} words={} failed: {err}",
                    self.name, self.word_count,
                );
                false
            }
        }
    }

    /// This program built now, optimized and without any cache; kept for good.
    pub(super) fn fresh_pipeline(&self) -> Option<vk::Pipeline> {
        static MADE: Mutex<Vec<(String, vk::Pipeline)>> = Mutex::new(Vec::new());
        let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, pipeline)) = made.iter().find(|(name, _)| *name == self.name) {
            return Some(*pipeline);
        }
        let words = self.spirv_words(false).ok()?;
        let (pipeline, _) = create_compute_vk(
            &self.gpu, self.layout, vk::PipelineCache::null(), words, vk::PipelineCreateFlags::empty(),
        )
        .inspect_err(|(_, e)| eprintln!("oldwolf split | fresh pipeline failed {e}"))
        .ok()?;
        made.push((self.name.to_string(), pipeline));
        Some(pipeline)
    }

    /// Background upgrade from fast placeholder / `DISABLE_OPTIMIZATION` to optimized pipeline.
    pub(super) fn build_optimized(&self) {
        if !crate::pipeline_cache::fast_pso_enabled() {
            return;
        }
        if !crate::pipeline_cache::compile_limiter().can_afford_upgrade(self.word_count) {
            return;
        }
        let old_pipe = {
            let mut st = self.stage.lock().unwrap_or_else(|e| e.into_inner());
            match *st {
                ComputeStage::FastReady(p) => {
                    *st = ComputeStage::Upgrading(p);
                    p
                }
                _ => return,
            }
        };
        let is_giant = self.word_count >= crate::pipeline_cache::GIANT_WORDS;
        let kind = if is_giant {
            crate::pipeline_cache::CompileKind::GiantOpt(self.word_count)
        } else {
            crate::pipeline_cache::CompileKind::Normal(self.word_count)
        };
        let _permit = crate::pipeline_cache::compile_limiter().acquire_kind(kind);
        let clock = std::time::Instant::now();
        let vk_cache = self
            .cache
            .as_ref()
            .map_or(vk::PipelineCache::null(), |c| c.compile_handle());
        let res = self.load_spirv(true).and_then(|words| {
            create_compute_vk(
                &self.gpu,
                self.layout,
                vk_cache,
                words,
                vk::PipelineCreateFlags::empty(),
            )
            .map_err(|(_, e)| e)
        });
        let ms = clock.elapsed().as_secs_f64() * 1000.0;
        match res {
            Ok((opt_pipe, cache_hit)) => {
                if let Some(cache) = &self.cache {
                    cache.note_live_result(cache_hit);
                }
                {
                    let mut st = self.stage.lock().unwrap_or_else(|e| e.into_inner());
                    self.active
                        .store(vk::Handle::as_raw(opt_pipe), Ordering::Release);
                    *st = ComputeStage::OptimizedReady(opt_pipe);
                }
                self.retire_pipeline(old_pipe);
                if ms >= 100.0 {
                    println!(
                        "oldwolf native compute upgrade | hash={} hit={cache_hit} ms={ms:.1} words={}",
                        self.name, self.word_count,
                    );
                }
            }
            Err(err) => {
                let mut st = self.stage.lock().unwrap_or_else(|e| e.into_inner());
                *st = ComputeStage::FastReady(old_pipe);
                eprintln!(
                    "oldwolf native compute upgrade failed | hash={} ms={ms:.1} words={} err={err}",
                    self.name, self.word_count,
                );
            }
        }
    }

    pub(super) fn pipeline(&self) -> Result<vk::Pipeline> {
        let raw = self.active.load(Ordering::Acquire);
        if raw != 0 {
            return Ok(vk::Handle::from_raw(raw));
        }
        let _watchdog = crate::title::watchdog::Wait::pipeline();
        if self.queued.load(Ordering::Acquire) {
            let mut stage = self.stage.lock().unwrap_or_else(|e| e.into_inner());
            while matches!(*stage, ComputeStage::Unbuilt | ComputeStage::BuildingFast) {
                stage = self.stage_cv.wait(stage).unwrap_or_else(|e| e.into_inner());
            }
        } else {
            self.build_initial(true);
        }
        let raw = self.active.load(Ordering::Acquire);
        if raw != 0 {
            return Ok(vk::Handle::from_raw(raw));
        }
        let st = self.stage.lock().unwrap_or_else(|e| e.into_inner());
        match &*st {
            ComputeStage::FastReady(p)
            | ComputeStage::Upgrading(p)
            | ComputeStage::OptimizedReady(p) => Ok(*p),
            ComputeStage::Failed(e) => Err(anyhow::Error::msg(e.clone())),
            ComputeStage::Unbuilt | ComputeStage::BuildingFast => {
                Err(anyhow::anyhow!("compute pipeline unavailable"))
            }
        }
    }
}

impl Drop for NativeCompute {
    fn drop(&mut self) {
        if crate::image_memory::scratch_budget() && self.shared.is_some() {
            COMPUTE_RECIPES.fetch_sub(1, Ordering::Relaxed);
            if self.counted.load(Ordering::Relaxed) && self.active.load(Ordering::Relaxed) != 0 {
                COMPUTE_READY.fetch_sub(1, Ordering::Relaxed);
            }
            let remaining = self.words.get_mut().unwrap_or_else(|e| e.into_inner());
            COMPUTE_WORD_BYTES.fetch_sub(remaining.as_ref().map_or(0, |words| words.capacity() as u64 * 4), Ordering::Relaxed);
        }
        let d = &self.gpu.device;
        let st = self.stage.get_mut().unwrap_or_else(|e| e.into_inner());
        match *st {
            ComputeStage::FastReady(p)
            | ComputeStage::Upgrading(p)
            | ComputeStage::OptimizedReady(p)
                if p != self.noop =>
            {
                unsafe { d.destroy_pipeline(p, None) };
            }
            _ => {}
        }
        for p in self.retired_local.get_mut().unwrap_or_else(|e| e.into_inner()).drain(..) {
            if p != self.noop {
                unsafe { d.destroy_pipeline(p, None) };
            }
        }
    }
}

#[derive(Clone)]
pub(in crate::direct) enum CompileTarget {
    VariantCompute(Arc<NativeCompute>, bool, VariantFlags),
    VariantGraphics(Arc<super::graphics::native::NativeGraphics>, VariantFlags),
    ShortGraphics(Arc<super::graphics::native::NativeGraphics>),
    Compute(Arc<NativeCompute>),
    ComputeUpgrade(Arc<NativeCompute>),
    BoundedCompute(Arc<NativeCompute>),
    Graphics(Arc<super::graphics::native::NativeGraphics>),
    GraphicsUpgrade(Arc<super::graphics::native::NativeGraphics>),
}

impl CompileTarget {
    /// Which program this is, for the line about a slow compile.
    fn label(&self) -> String {
        let compute = |kind: &str, p: &NativeCompute| {
            let file = p.cache_path.as_deref().and_then(|f| f.file_name()).map_or("?".into(), |f| f.to_string_lossy());
            format!("{kind} words={} file={file}", p.word_count())
        };
        match self {
            Self::VariantCompute(p, _, flags) => compute(flags.log_name(), p),
            Self::VariantGraphics(p, flags) => p.compile_label(flags.log_name()),
            Self::ShortGraphics(p) => p.compile_label("short graphics"),
            Self::Compute(p) => compute("compute", p),
            Self::ComputeUpgrade(p) => compute("compute upgrade", p),
            Self::BoundedCompute(p) => compute("compute bounded", p),
            Self::Graphics(p) => p.compile_label("graphics"),
            Self::GraphicsUpgrade(p) => p.compile_label("graphics upgrade"),
        }
    }
}

/// Priority entry for the background pipeline worker pool:
/// - 0: active draws and dispatches (fast first version / cache hit)
/// - 1: boot compute compiles (fast first version / cache hit)
/// - 2: background optimized upgrades (lowest priority, after boot counter clears)
/// Within each priority, smallest SPIR-V first so fast shaders finish immediately.
struct CompileJob {
    priority: u8,
    words: usize,
    seq: u64,
    target: CompileTarget,
}

impl PartialEq for CompileJob {
    fn eq(&self, other: &Self) -> bool {
        self.priority == other.priority && self.words == other.words && self.seq == other.seq
    }
}
impl Eq for CompileJob {}
impl PartialOrd for CompileJob {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for CompileJob {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        (self.priority, self.words, self.seq).cmp(&(other.priority, other.words, other.seq))
    }
}

struct CompileQueue {
    jobs: BinaryHeap<Reverse<CompileJob>>,
    seq: u64,
    closed: bool,
}

/// Dynamic background worker pool for native compute and graphics pipelines:
/// runs all free cores at normal priority while boot shaders are compiling,
/// then drops back to low priority and bounded concurrency once idle or in world.
pub(super) struct ComputeCompiler {
    world: OnceLock<Option<Arc<super::graphics::precompile::world::World>>>,
    state: Arc<(Mutex<CompileQueue>, Condvar)>,
    closed: AtomicBool,
    pending_foreground: Arc<AtomicUsize>,
    graphics_demand: Option<std::sync::mpsc::Sender<Arc<super::graphics::native::NativeGraphics>>>,
}

impl ComputeCompiler {
    pub(super) fn new() -> Self {
        let state = Arc::new((
            Mutex::new(CompileQueue {
                jobs: BinaryHeap::new(),
                seq: 0,
                closed: false,
            }),
            Condvar::new(),
        ));
        let pending_foreground = Arc::new(AtomicUsize::new(0));
        let workers = crate::pipeline_cache::compile_limiter().worker_count();
        let mut started_workers = 0;
        for i in 0..workers {
            let shared = state.clone();
            let fg = pending_foreground.clone();
            let thread = std::thread::Builder::new()
                .name(format!("oldwolf-pso-{i}"))
                .spawn(move || {
                    loop {
                        let job = {
                            let (lock, cv) = &*shared;
                            let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
                            while q.jobs.is_empty() && !q.closed {
                                q = cv.wait(q).unwrap_or_else(|e| e.into_inner());
                            }
                            if q.closed {
                                break;
                            }
                            q.jobs.pop().map(|Reverse(j)| j)
                        };
                        let Some(job) = job else { continue };
                        let is_fg = job.priority <= 1;
                        let boosted = is_fg && crate::pipeline_cache::compile_limiter().is_boosted();
                        crate::pipeline_cache::set_current_thread_boost(boosted);
                        let (told, started) = (job.target.clone(), std::time::Instant::now());
                        match job.target {
                            CompileTarget::VariantCompute(program, packed64, flags) => {
                                let limiter = crate::pipeline_cache::compile_limiter();
                                if limiter.can_afford_upgrade(job.words) {
                                    let _permit = limiter.acquire_kind(crate::pipeline_cache::CompileKind::Normal(job.words));
                                    program.build_variant(packed64, flags);
                                }
                            }
                            CompileTarget::VariantGraphics(program, flags) => {
                                let limiter = crate::pipeline_cache::compile_limiter();
                                if limiter.can_afford_upgrade(job.words) {
                                    let _permit = limiter.acquire_kind(crate::pipeline_cache::CompileKind::Normal(job.words));
                                    program.build_variant(flags);
                                }
                            }
                            // Few, and each is worth milliseconds of a frame: no
                            // look at the memory that is left, as for the others.
                            CompileTarget::ShortGraphics(program) => {
                                let _permit = crate::pipeline_cache::compile_limiter()
                                    .acquire_kind(crate::pipeline_cache::CompileKind::Normal(job.words));
                                program.build_short();
                            }
                            CompileTarget::Compute(program) => {
                                let needs_upgrade = program.build_initial(false);
                                if needs_upgrade
                                    && !program.upgrade_queued.swap(true, Ordering::Relaxed)
                                {
                                    let (lock, cv) = &*shared;
                                    let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
                                    if !q.closed {
                                        q.seq += 1;
                                        let seq = q.seq;
                                        let prio = if program.upgrade_prioritized.load(Ordering::Relaxed) {
                                            2
                                        } else {
                                            3
                                        };
                                        q.jobs.push(Reverse(CompileJob {
                                            priority: prio,
                                            words: program.word_count(),
                                            seq,
                                            target: CompileTarget::ComputeUpgrade(program),
                                        }));
                                        cv.notify_one();
                                    }
                                }
                            }
                            CompileTarget::BoundedCompute(program) => {
                                program.build_bounded();
                            }
                            CompileTarget::ComputeUpgrade(program) => {
                                program.build_optimized();
                            }
                            CompileTarget::Graphics(program) => {
                                let needs_upgrade = program.build_initial(false, false);
                                if needs_upgrade && program.claim_upgrade_queue() {
                                    let (lock, cv) = &*shared;
                                    let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
                                    if !q.closed {
                                        q.seq += 1;
                                        let seq = q.seq;
                                        q.jobs.push(Reverse(CompileJob {
                                            priority: 2,
                                            words: program.word_count(),
                                            seq,
                                            target: CompileTarget::GraphicsUpgrade(program),
                                        }));
                                        cv.notify_one();
                                    }
                                }
                            }
                            CompileTarget::GraphicsUpgrade(program) => {
                                program.build_optimized();
                            }
                        }
                        // One that takes this long stops the picture when a draw waits for it: say which, so it can be built before.
                        if started.elapsed().as_millis() >= 200 {
                            eprintln!("oldwolf slow compile | ms={} priority={} {}", started.elapsed().as_millis(), job.priority, told.label());
                        }
                        if is_fg {
                            let left = fg.fetch_sub(1, Ordering::AcqRel).saturating_sub(1);
                            if left == 0 {
                                crate::pipeline_cache::compile_limiter().set_boost_active(false);
                            }
                        }
                    }
                });
            if thread.is_ok() {
                started_workers += 1;
            }
        }
        let parallel = crate::pipeline_cache::parallel_title_pipelines();
        let closed = AtomicBool::new(false);
        if parallel {
            let (queue, _) = &*state;
            if started_workers == 0 {
                queue.lock().unwrap_or_else(|e| e.into_inner()).closed = true;
                closed.store(true, Ordering::Release);
            }
            eprintln!("oldwolf parallel pipeline pool | workers={started_workers}/{workers}");
            let state = state.clone();
            let _ = std::thread::Builder::new().name("oldwolf-pso-metrics".into()).spawn(move || {
                let limiter = crate::pipeline_cache::compile_limiter();
                loop {
                    let sample = crate::metrics::Sample::begin();
                    std::thread::sleep(std::time::Duration::from_secs(5));
                    let queued = {
                        let q = state.0.lock().unwrap_or_else(|e| e.into_inner());
                        if q.closed { break; }
                        q.jobs.len()
                    };
                    let active = limiter.active_compiles();
                    if queued != 0 || active != 0 {
                        sample.print_compile(queued, active, started_workers);
                    }
                }
            });
        }
        let graphics_demand = if !parallel && crate::pipeline_cache::demand_graphics_pso() {
            let (tx, rx) = std::sync::mpsc::channel::<Arc<super::graphics::native::NativeGraphics>>();
            let state = state.clone();
            std::thread::Builder::new().name("oldwolf-pso-demand".into()).spawn(move || {
                // This worker runs only graphics pipelines needed by a draw.
                // It owns one compile slot independently of the background pool.
                while let Ok(program) = rx.recv() {
                    if program.build_initial(false, true) && program.claim_upgrade_queue() {
                        let (lock, cv) = &*state;
                        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
                        if !q.closed {
                            q.seq += 1;
                            let seq = q.seq;
                            q.jobs.push(Reverse(CompileJob {
                                priority: 2,
                                words: program.word_count(),
                                seq,
                                target: CompileTarget::GraphicsUpgrade(program),
                            }));
                            cv.notify_one();
                        }
                    }
                }
            }).map(|_| tx).inspect_err(|error| eprintln!("oldwolf graphics demand worker: {error}")).ok()
        } else {
            None
        };
        Self { state, closed, pending_foreground, graphics_demand, world: OnceLock::new() }
    }

    pub(super) fn world(&self, gpu: &Gpu) -> Option<&Arc<super::graphics::precompile::world::World>> {
        self.world.get_or_init(|| super::graphics::precompile::world::World::open(gpu)).as_ref()
    }

    pub(super) fn warm_graphics(&self, program: &Arc<super::graphics::native::NativeGraphics>) {
        // Use background priority without setting the foreground boost. A
        // later real draw can still promote the same shared pipeline.
        if !program.ready() && program.claim_queue()
            && let Err(error) = self.queue_graphics(program, 3, "world")
        {
            eprintln!("oldwolf world PSO enqueue failed | {error:#}");
        }
    }

    // Lower priority than the original pipelines, including world warmup.
    pub(in crate::direct) fn queue_uniform(&self, words: usize, target: CompileTarget) {
        let (lock, cv) = &*self.state;
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        if q.closed || words >= crate::pipeline_cache::GIANT_WORDS {
            return;
        }
        q.seq += 1;
        let seq = q.seq;
        q.jobs.push(Reverse(CompileJob { priority: 4, words, seq, target }));
        cv.notify_one();
    }

    pub(super) fn enqueue(&self, program: Arc<NativeCompute>) {
        let (lock, cv) = &*self.state;
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        if q.closed || crate::pipeline_cache::parallel_title_pipelines()
            && program.queued.swap(true, Ordering::AcqRel)
        {
            return;
        }
        q.seq += 1;
        crate::status::count(&crate::status::SHADERS_QUEUED);
        self.pending_foreground.fetch_add(1, Ordering::AcqRel);
        crate::pipeline_cache::compile_limiter().set_boost_active(true);
        let seq = q.seq;
        q.jobs.push(Reverse(CompileJob {
            priority: 1,
            words: program.word_count(),
            seq,
            target: CompileTarget::Compute(program),
        }));
        cv.notify_one();
    }

    /// Promotes an actively dispatched compute pipeline ahead of background
    /// boot-compiled pipelines (and promotes active cold giants ahead of
    /// un-dispatched background giant upgrades).
    pub(super) fn prioritize(&self, program: &Arc<NativeCompute>) {
        if program.ready() {
            if program.needs_upgrade()
                && !program.upgrade_prioritized.swap(true, Ordering::Relaxed)
            {
                let (lock, cv) = &*self.state;
                let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
                if !q.closed {
                    q.seq += 1;
                    let seq = q.seq;
                    q.jobs.push(Reverse(CompileJob {
                        priority: 2,
                        words: program.word_count(),
                        seq,
                        target: CompileTarget::ComputeUpgrade(program.clone()),
                    }));
                    cv.notify_one();
                }
            }
            return;
        }
        if program.prioritized.swap(true, Ordering::Relaxed) {
            return;
        }
        let (lock, cv) = &*self.state;
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        if q.closed {
            return;
        }
        q.seq += 1;
        let parallel = crate::pipeline_cache::parallel_title_pipelines();
        if (parallel && !program.queued.swap(true, Ordering::AcqRel))
            || (!parallel && crate::pipeline_cache::demand_compute_pso())
        {
            crate::status::count(&crate::status::SHADERS_QUEUED);
        }
        self.pending_foreground.fetch_add(1, Ordering::AcqRel);
        crate::pipeline_cache::compile_limiter().set_boost_active(true);
        let seq = q.seq;
        q.jobs.push(Reverse(CompileJob {
            priority: 0,
            words: program.word_count(),
            seq,
            target: CompileTarget::Compute(program.clone()),
        }));
        cv.notify_one();
    }

    pub(super) fn require_workers(&self) -> Result<()> {
        anyhow::ensure!(!self.closed.load(Ordering::Acquire), "pipeline worker pool unavailable");
        Ok(())
    }

    pub(super) fn request_bounded(&self, program: &Arc<NativeCompute>) -> Result<()> {
        let (lock, cv) = &*self.state;
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        anyhow::ensure!(!q.closed, "pipeline worker pool unavailable");
        if !program.bounded_ready() && !program.bounded_queued.swap(true, Ordering::AcqRel) {
            q.seq += 1;
            let seq = q.seq;
            self.pending_foreground.fetch_add(1, Ordering::AcqRel);
            crate::pipeline_cache::compile_limiter().set_boost_active(true);
            q.jobs.push(Reverse(CompileJob {
                priority: 0, words: program.word_count(), seq,
                target: CompileTarget::BoundedCompute(program.clone()),
            }));
            cv.notify_one();
        }
        Ok(())
    }

    pub(super) fn request_graphics(&self, program: &Arc<super::graphics::native::NativeGraphics>) -> Result<()> {
        if crate::pipeline_cache::parallel_title_pipelines() {
            if !program.ready() && program.claim_demand() {
                self.queue_graphics(program, 0, "draw")?;
            }
            return Ok(());
        }
        let worker = self.graphics_demand.as_ref().context("graphics demand worker unavailable")?;
        if !program.ready() && program.claim_demand() {
            program.trace_queued("demand");
            worker.send(program.clone()).map_err(|_| anyhow::anyhow!("graphics demand worker closed"))?;
        }
        Ok(())
    }

    /// Enqueues an actively bound or drawn graphics pipeline at high priority
    /// without blocking the title thread.
    pub(super) fn enqueue_graphics(&self, program: &Arc<super::graphics::native::NativeGraphics>) {
        if program.ready() || !program.claim_queue() {
            return;
        }
        let (priority, source) = if crate::pipeline_cache::parallel_title_pipelines() {
            (1, "creation")
        } else if crate::pipeline_cache::demand_graphics_pso() {
            (3, "background")
        } else {
            (0, "background")
        };
        if let Err(error) = self.queue_graphics(program, priority, source) {
            eprintln!("oldwolf graphics enqueue failed | {} | {error:#}", program.name);
        }
    }

    fn queue_graphics(&self, program: &Arc<super::graphics::native::NativeGraphics>, priority: u8, source: &str) -> Result<()> {
        let (lock, cv) = &*self.state;
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        anyhow::ensure!(!q.closed, "pipeline worker pool unavailable");
        q.seq += 1;
        if priority <= 1 {
            self.pending_foreground.fetch_add(1, Ordering::AcqRel);
            crate::pipeline_cache::compile_limiter().set_boost_active(true);
        }
        let seq = q.seq;
        q.jobs.push(Reverse(CompileJob {
            priority,
            words: program.word_count(),
            seq,
            target: CompileTarget::Graphics(program.clone()),
        }));
        program.trace_queued(source);
        cv.notify_one();
        Ok(())
    }
}

impl Drop for ComputeCompiler {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::Release);
        let (lock, cv) = &*self.state;
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        q.closed = true;
        q.jobs.clear();
        cv.notify_all();
    }
}

#[derive(Debug)]
pub(super) struct MissingConstant {
    slot: usize,
    dword: u32,
}

impl std::fmt::Display for MissingConstant {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "required root constant was never written | slot={} dword={}",
            self.slot, self.dword
        )
    }
}

impl std::error::Error for MissingConstant {}

static RETAINED_HEAPS: AtomicU64 = AtomicU64::new(0);
static RETAINED_HEAP_BYTES: AtomicU64 = AtomicU64::new(0);

pub(super) fn retained_heap_stats() -> (u64, u64) {
    (RETAINED_HEAPS.load(Ordering::Relaxed), RETAINED_HEAP_BYTES.load(Ordering::Relaxed))
}

#[derive(Default)]
pub(in crate::direct) struct RetainedHeaps([Option<Counted<crate::com::Ref<super::ViewHeap>>>; 2]);

impl RetainedHeaps {
    pub(in crate::direct) fn new(heaps: &[Option<crate::com::Ref<super::ViewHeap>>; 2], holds: &super::held::Holds) -> Self {
        let retained = Self(heaps.each_ref().map(|heap| heap.as_ref().map(|heap| holds.of(heap))));
        if crate::gpu::memory_log_on() {
            for heap in retained.0.iter().flatten() {
                if heap.queued_roots.fetch_add(1, Ordering::AcqRel) == 0 {
                    RETAINED_HEAPS.fetch_add(1, Ordering::Relaxed);
                    RETAINED_HEAP_BYTES.fetch_add(Self::bytes(heap), Ordering::Relaxed);
                }
            }
        }
        retained
    }

    fn bytes(heap: &super::ViewHeap) -> u64 {
        u64::from(heap.desc.count) * super::descriptors::stride(heap.desc.kind).unwrap_or(0)
    }
}

impl Drop for RetainedHeaps {
    fn drop(&mut self) {
        if crate::gpu::memory_log_on() {
            for heap in self.0.iter().flatten() {
                if heap.queued_roots.fetch_sub(1, Ordering::AcqRel) == 1 {
                    RETAINED_HEAPS.fetch_sub(1, Ordering::Relaxed);
                    RETAINED_HEAP_BYTES.fetch_sub(Self::bytes(heap), Ordering::Relaxed);
                }
            }
        }
    }
}

struct InPlaceRoot {
    slot: u8,
    start: u64,
    bytes: u64,
    writable: bool,
    physical: Option<(u64, u64)>,
    arena: bool,
    lease: Option<crate::guest::AddressLease>,
    buffer: Alive,
}

#[derive(Default)]
pub(super) struct RootBuffers {
    // Root parameter, resolved address, and backing retained through submit.
    resolved: smallvec::SmallVec<[(usize, u64, Option<Counted<Arc<Buffer>>>); 3]>,
    copy_ranges: Vec<(usize, u64, u64, u64, u64, bool)>,
    in_place: smallvec::SmallVec<[InPlaceRoot; 2]>,
    uav_ranges: std::collections::BTreeMap<usize, Option<super::binding_validate::RootRange>>,
    checked: Vec<(usize, u64, Weak<Buffer>, u64, bool)>,
    invalid: bool,
    has_uav: bool,
    refused_uav: bool,
    write_ranges: Vec<(u64, u64, Option<crate::guest::AddressLease>, Weak<Buffer>)>,
    _heaps: RetainedHeaps,
}

impl RootBuffers {
    pub(in crate::direct) fn clear(&mut self) {
        self.resolved.clear();
        self.copy_ranges.clear();
        self.in_place.clear();
        if !self.uav_ranges.is_empty() {
            self.uav_ranges.clear();
        }
        self.checked.clear();
        self.invalid = false;
        self.has_uav = false;
        self.refused_uav = false;
        self.write_ranges.clear();
        self._heaps = RetainedHeaps::default();
    }

    /// # Safety
    /// Any `Held` buffers inside `other` are owned by the active `Execute` or
    /// `Segment.keep._buffers` and outlive `self` (which is cleared before the
    /// recorder returns from the segment).
    pub(in crate::direct) unsafe fn copy_from_lent(&mut self, other: &Self) {
        self.resolved.clear();
        self.resolved.reserve(other.resolved.len());
        for (slot, addr, buf) in &other.resolved {
            let lent = buf.as_ref().map(|b| unsafe { Counted::lent(&**b) });
            self.resolved.push((*slot, *addr, lent));
        }
        self.copy_ranges.clone_from(&other.copy_ranges);
        self.in_place.clear();
        self.in_place.reserve(other.in_place.len());
        for root in &other.in_place {
            let buffer = match &root.buffer {
                Alive::Weak(w) => Alive::Weak(w.clone()),
                Alive::List(b) => Alive::List(unsafe { Counted::lent(&**b) }),
            };
            self.in_place.push(InPlaceRoot {
                slot: root.slot,
                start: root.start,
                bytes: root.bytes,
                writable: root.writable,
                physical: root.physical,
                arena: root.arena,
                lease: root.lease,
                buffer,
            });
        }
        if !self.uav_ranges.is_empty() || !other.uav_ranges.is_empty() {
            self.uav_ranges.clone_from(&other.uav_ranges);
        }
        if !self.checked.is_empty() || !other.checked.is_empty() {
            self.checked.clone_from(&other.checked);
        }
        if !self.write_ranges.is_empty() || !other.write_ranges.is_empty() {
            self.write_ranges.clone_from(&other.write_ranges);
        }
        self.invalid = other.invalid;
        self.has_uav = other.has_uav;
        self.refused_uav = other.refused_uav;
        self._heaps = RetainedHeaps::default();
    }

    /// Guest-VA ranges referenced by in-place roots, copy roots, and write ranges.
    pub(super) fn visit_guest_ranges(&self, mut visit: impl FnMut(std::ops::Range<u64>)) {
        for root in &self.in_place {
            visit(root.start..root.start.saturating_add(root.bytes));
        }
        for &(_, address, _, _, bytes, _) in &self.copy_ranges {
            visit(address..address.saturating_add(bytes));
        }
        for &(addr, len, _, _) in &self.write_ranges {
            visit(addr..addr.saturating_add(len));
        }
    }

    /// The title memory behind its roots, and whether the program writes there
    /// (`may_write`: whether it writes to any). One root can be told twice.
    pub(super) fn visit_uses(&self, may_write: bool, mut visit: impl FnMut(std::ops::Range<u64>, bool)) {
        for root in &self.in_place {
            visit(root.start..root.start.saturating_add(root.bytes), may_write && root.writable);
        }
        for &(_, address, _, _, bytes, writable) in &self.copy_ranges {
            visit(address..address.saturating_add(bytes), may_write && writable);
        }
        for &(address, bytes, _, _) in &self.write_ranges {
            visit(address..address.saturating_add(bytes), may_write);
        }
        for &(slot, address, _) in &self.resolved {
            let known = self.in_place.iter().any(|root| usize::from(root.slot) == slot)
                || self.copy_ranges.iter().any(|range| range.0 == slot);
            if !known {
                visit(address..address.saturating_add(256), false);
            }
        }
    }

    /// Sound sync-tracking root enumeration: reports `None` (unknown) when a
    /// resolved root is not covered by known byte-length spans instead of
    /// guessing a 256-byte read-only range.
    pub(super) fn visit_sync_uses(&self, may_write: bool, mut visit: impl FnMut(Option<std::ops::Range<u64>>, bool)) {
        for root in &self.in_place {
            visit(Some(root.start..root.start.saturating_add(root.bytes)), may_write && root.writable);
        }
        for &(_, address, _, _, bytes, writable) in &self.copy_ranges {
            visit(Some(address..address.saturating_add(bytes)), may_write && writable);
        }
        for &(address, bytes, _, _) in &self.write_ranges {
            visit(Some(address..address.saturating_add(bytes)), may_write);
        }
        for &(slot, _, _) in &self.resolved {
            let known = self.in_place.iter().any(|root| usize::from(root.slot) == slot)
                || self.copy_ranges.iter().any(|range| range.0 == slot);
            if !known {
                visit(None, may_write);
            }
        }
    }

    /// `OLDWOLF_CORE_TRACE_HASH`: what core memory backs each root of a
    /// traced shader at record time (the first 4 KiB of a resolved root, the
    /// whole range of an in-place one).
    pub(super) fn trace_core(&self, shader: &str, label: impl FnOnce() -> String, push: &[u32]) {
        use std::fmt::Write;
        static LINES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if !crate::guest::core_memory::enabled() || !crate::guest::core_memory::traced(shader) {
            return;
        }
        let n = LINES.fetch_add(1, Ordering::Relaxed);
        if n >= 4000 {
            return;
        }
        let mut line = format!("oldwolf core trace | n={n} {} push={push:x?}", label());
        for (slot, address, buffer) in &self.resolved {
            let _ = write!(
                line,
                " | root {slot} {address:#x} backing={} {}",
                buffer.is_some(),
                crate::guest::core_memory::describe(*address, 0x1000)
            );
        }
        for root in &self.in_place {
            let _ = write!(
                line,
                " | in-place {} {:#x}+{:#x} w={} {}",
                root.slot,
                root.start,
                root.bytes,
                root.writable,
                crate::guest::core_memory::describe(root.start, root.bytes)
            );
        }
        eprintln!("{line}");
    }

    /// Address and length of what a dispatch may write through its root.
    pub(super) fn writable(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.in_place.iter().filter(|root| root.writable).map(|root| (root.start, root.bytes))
    }

    pub(super) fn trace_direct_writes(&self, shader: &str, command: usize) {
        if !crate::memory_trace::enabled() || self.in_place.is_empty() {
            return;
        }
        let Some(shader) = shader.get(..16).and_then(|hash| u64::from_str_radix(hash, 16).ok()) else { return };
        for root in self.in_place.iter().filter(|root| root.writable) {
            crate::memory_trace::root_candidate(shader, command, root.slot, root.start, root.bytes, root.physical);
        }
    }

    pub(super) fn write_span(&self, slot: u8) -> u32 {
        self.uav_ranges.get(&usize::from(slot)).and_then(|range| *range)
            .filter(|(_, _, _, raw)| raw.is_some())
            .map_or(u32::MAX, |(bytes, _, _, _)| bytes.min(u64::from(u32::MAX)) as u32)
    }

    pub(super) fn uses_in_place(&self) -> bool {
        !self.in_place.is_empty()
    }

    pub(super) fn uses_private_in_place(&self) -> bool {
        self.in_place.iter().any(|root| root.physical.is_none() && !root.arena)
            && self.in_place.iter().all(|root| root.physical.is_none())
    }

    // Create imports before resolving any push words. A read-only root in
    // an earlier slot or shader stage can then use the same live pages.
    pub(super) fn admit_in_place_roots(
        &mut self,
        device: &super::Device,
        root: &impl super::root::RootView,
        shader: &str,
        words: &[PushWord],
    ) -> Result<()> {
        if !crate::guest::root_host::enabled() || !super::title_memory::root_ranges() {
            return Ok(());
        }
        for word in words {
            let slot = usize::from(word.slot);
            if word.root != RootType::Descriptor
                || root.address_class(slot) != Some(super::root::Class::Uav)
                || self.uav_ranges.contains_key(&slot)
            {
                continue;
            }
            let Some(address) = root.address_at(slot).filter(|&address| address != 0) else { continue };
            let _time = crate::copy_backing::timing::measure(crate::copy_backing::timing::Phase::Root);
            crate::copy_backing::timing::note_root(crate::copy_backing::timing::RootNote::Admit);
            let range = super::binding_validate::root_uav_range(device, shader, slot, address);
            if let Some((len, _, _, Some(_))) = range
                && let Err(error) = crate::guest::root_host::admit(&device.gpu, address, len)
            {
                if !crate::guest::root_host::copy_on_import_miss(address) {
                    return Err(error).with_context(|| format!(
                        "root UAV in-place import shader={shader} slot={slot} address={address:#x} len={len:#x}"
                    ));
                }
                use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
                static MISSES: AtomicU64 = AtomicU64::new(0);
                let n = MISSES.fetch_add(1, Relaxed) + 1;
                if n <= 16 || n.is_power_of_two() {
                    eprintln!("oldwolf root import routed to copy | n={n} shader={shader} slot={slot} guest={address:#x}+{len:#x} {error:#}");
                }
            }
            self.uav_ranges.insert(slot, range);
        }
        Ok(())
    }

    pub(super) fn covers_store(&self, slot: u8) -> bool {
        self.copy_ranges.iter().any(|&(s, _, _, _, _, write)| write && s == usize::from(slot))
            || self.in_place.iter().any(|root| root.writable && root.slot == slot)
    }

    pub(super) fn track_copy_roots(
        &self, batch: &mut crate::copy_backing::Batch, may_write: bool, writes: Option<&super::root_writes::RootWrites>,
    ) {
        if crate::fault::enabled() && !crate::copy_backing::enabled() {
            for (_, _, buffer) in &self.resolved {
                if let Some(buffer) = buffer {
                    crate::fault::used(buffer.handle);
                }
            }
        }
        for root in &self.in_place {
            let write = may_write && root.writable;
            if root.arena {
                batch.use_arena(root.start, root.bytes, write);
            } else if crate::guest::core_memory::enabled() && root.physical.is_none() {
                batch.use_core(root.start, root.bytes, write);
            } else {
                batch.use_in_place(root.start, root.bytes, write, root.physical);
            }
        }
        for &(slot, address, id, offset, length, writable) in &self.copy_ranges {
            let writable = may_write && writable;
            if writable && crate::memory_trace::enabled() {
                let reason = match writes {
                    None => "no-root-analysis",
                    Some(w) if w.unresolved != 0 => "unresolved-pointer",
                    Some(w) if w.ranges(slot).is_none() => "dynamic-offset",
                    Some(_) => "static-ranges",
                };
                crate::memory_trace::writer_slot("root", slot, address, length, id, reason);
            }
            if writable && let Some(ranges) = writes.and_then(|writes| writes.ranges(slot)) {
                let trimmed = batch.use_root_ranges(id, offset, length, ranges);
                if trimmed != 0 {
                    crate::copy_backing::note_root_write_trim(trimmed);
                }
            } else {
                batch.use_buffer(id, offset, length, writable);
            }
        }
    }

    /// Bind overlapping roots of a dispatch to one live Vulkan buffer where
    /// they name the same guest VA range. Rebase only before command recording.
    pub(super) fn share_compute_roots(&mut self, device: &super::Device, words: &[PushWord], push: &mut [u32]) {
        if !self.has_uav || self.copy_ranges.len() < 2 {
            return;
        }
        self.copy_ranges.sort_unstable_by_key(|(_, address, ..)| *address);
        let mut first = 0;
        while first < self.copy_ranges.len() {
            let (_, base, original_id, _, size, mut writable) = self.copy_ranges[first];
            let mut edge = base + size;
            let mut last = first + 1;
            let mut different = false;
            for &(_, address, id, _, size, writes) in &self.copy_ranges[last..] {
                if address >= edge {
                    break;
                }
                edge = edge.max(address + size);
                different |= id != original_id;
                writable |= writes;
                last += 1;
            }
            let aligned = base & !4095;
            let stop = edge.next_multiple_of(4096);
            if different && writable && stop - aligned <= (4 << 20)
                && let Ok((buffer, offset)) = crate::copy_backing::resolve_root(
                    &device.gpu, base, edge - base, base, true, Some((aligned, stop)),
                )
            {
                static UNIFIED: AtomicU64 = AtomicU64::new(0);
                let n = UNIFIED.fetch_add(1, Ordering::Relaxed) + 1;
                if n <= 16 || n.is_power_of_two() {
                    let ids = self.copy_ranges[first..last].iter().map(|entry| entry.2).collect::<Vec<_>>();
                    eprintln!("oldwolf compute root alias unified | n={n} guest={base:#x}..{edge:#x} previous={ids:?} copy={}", buffer.copy_id);
                }
                for (slot, guest, id, at, bytes, _) in &mut self.copy_ranges[first..last] {
                    let local = offset + *guest - base;
                    let bda = buffer.address + local;
                    *id = buffer.copy_id;
                    *at = local;
                    for word in words.iter().filter(|word| word.root == RootType::Descriptor && usize::from(word.slot) == *slot) {
                        push[word.index as usize] = crate::buffer_views::root_word(&device.gpu, Some(&buffer), bda, word.dword);
                    }
                    if let Some((_, address, backing)) = self.resolved.iter_mut().find(|(index, ..)| index == slot) {
                        *address = bda;
                        *backing = Some(Counted::own(buffer.clone()));
                    }
                    for (address, len, _, backing) in &mut self.write_ranges {
                        if *address == *guest && *len == *bytes {
                            *backing = Arc::downgrade(&buffer);
                        }
                    }
                    if let Some((_, _, backing, address, _)) = self.checked.iter_mut().find(|(index, ..)| index == slot) {
                        *backing = Arc::downgrade(&buffer);
                        *address = bda;
                    }
                }
            }
            first = last;
        }
    }

    pub(super) fn has_uav(&self) -> bool {
        self.has_uav
    }

    pub(super) fn writable_roots_live(&self) -> bool {
        if self.refused_uav {
            return false;
        }
        for root in &self.in_place {
            if root.buffer.is_gone()
                || root.lease.is_some_and(|lease| !lease.unchanged())
            {
                super::title_memory::refused("in-place root", root.start, root.bytes, "queued import retired");
                return false;
            }
        }
        self.write_ranges.iter().all(|(address, len, lease, backing)| {
            let valid = lease.is_none_or(|lease| lease.unchanged())
                && backing.upgrade().is_some_and(|buffer| !buffer.is_dead());
            if !valid {
                super::title_memory::refused("root UAV", *address, *len, "queued root mapping or backing retired");
            }
            valid
        })
    }

    pub(super) fn retain_heaps(&mut self, heaps: &[Option<crate::com::Ref<super::ViewHeap>>; 2], holds: &super::held::Holds) {
        if crate::fault::strict_lifetime() || super::title_memory::retain_heaps() || super::binding_validate::skip_invalid_bindings() || super::binding_validate::guard_gpu_writes() {
            self._heaps = RetainedHeaps::new(heaps, holds);
        }
    }

    pub(super) fn validate(
        &self,
        device: &super::Device,
        shader: &str,
        pass: &mut super::binding_validate::ValidationPass,
    ) -> bool {
        use super::binding_validate as validation;
        let mut valid = !self.invalid;
        for (slot, guest, backing, bda, writable) in &self.checked {
            let status = pass.classify(device, *guest, 4);
            let reason = if !status.is_readable_gpu_address() || (*writable && !status.is_storage_write()) {
                status.reason()
            } else if backing.upgrade().is_none_or(|buffer| buffer.is_dead()) {
                "dead_buffer_backing"
            } else {
                continue;
            };
            validation::log_mismatch(
                "root_buffer", reason, shader, &format!("root[{slot}]"),
                &format!("live range for bda={bda:#x}"),
                &format!("guest={guest:#x}+4 {status:?}"), "skip-command",
            );
            valid = false;
        }
        valid
    }
}

/// Resolve user data from the root bindings. Tables and heaps use their
/// base's global slot, and root buffers use their device address.
/// `ranges` receives `(user_data_index, root_slot, base_handle)` for each table.
#[allow(clippy::too_many_arguments)]
/// Cache read-only root buffer resolutions (`resolve_push`) in a thread-local
/// direct-mapped table invalidated by atomic epochs + `Weak::upgrade()` +
/// `!buffer.is_dead()` + `AddressLease::unchanged()`.
/// Set `OLDWOLF_ROOT_RESOLVE_CACHE=0` to revert to uncached per-draw lookups.
/// `OLDWOLF_FAST_ROOT_CACHE=1` (default OFF): revalidate read-only root cache
/// entries across unrelated `live_res`/`mapping`/`core_memory` epoch bumps via
/// per-range `AddressLease::unchanged()` + `!buffer.is_dead()`, default to 4096
/// slots, and reuse UAV `core_memory` bindings from `admit_in_place_roots`.
pub(super) fn fast_root_cache() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    #[cfg(test)]
    if let Some(v) = TEST_FAST_ROOT_CACHE.with(Cell::get) {
        return v;
    }
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_FAST_ROOT_CACHE").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    static TEST_FAST_ROOT_CACHE: Cell<Option<bool>> = const { Cell::new(None) };
}

#[cfg(test)]
pub(super) fn set_test_fast_root_cache(val: Option<bool>) {
    TEST_FAST_ROOT_CACHE.with(|c| c.set(val));
}

pub(super) fn root_resolve_cache_on() -> bool {
    crate::live::on(crate::live::Id::RootResolveCache)
}

const ROOT_CACHE_SLOTS: usize = 128;

/// `OLDWOLF_ROOT_CACHE_SLOTS=<power of two>` (startup only): size of the
/// read-only root cache (default 128, at most 65536). fps39 had ~7k root words
/// per frame on the slow path; a direct-mapped table of 128 evicts most of them.
fn root_cache_slots() -> usize {
    static SLOTS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *SLOTS.get_or_init(|| {
        let env = std::env::var("OLDWOLF_ROOT_CACHE_SLOTS").ok();
        if env.is_none() && fast_root_cache() {
            return 4096;
        }
        root_cache_slots_from(env.as_deref())
    })
}

fn root_cache_slots_from(var: Option<&str>) -> usize {
    var.and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|n| n.is_power_of_two() && (ROOT_CACHE_SLOTS..=65536).contains(n))
        .unwrap_or(ROOT_CACHE_SLOTS)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::direct) struct RootCacheEpochs {
    mapping: u64,
    live_res: u64,
    owned_buf: u64,
    copy_evict: u64,
    root_host: u64,
    core_memory: u64,
    core_breaks: u64,
}

impl RootCacheEpochs {
    #[inline]
    pub(in crate::direct) fn current() -> Self {
        Self {
            mapping: crate::guest::mapping_epoch(),
            live_res: super::binding_validate::live_guest_resources_epoch(),
            owned_buf: super::owned_buffers_epoch(),
            copy_evict: crate::copy_backing::evict_epoch(),
            root_host: crate::guest::root_host::epoch(),
            core_memory: crate::guest::core_memory::epoch(),
            core_breaks: crate::guest::core_memory::breaks(),
        }
    }
}

#[derive(Clone)]
struct CachedRoRoot {
    device_ptr: usize,
    address: u64,
    epochs: RootCacheEpochs,
    buffer: Weak<Buffer>,
    offset: u64,
    bda: u64,
    remaining_len: u64,
    copy_bytes: u64,
    imported_range: Option<(u64, u64, Option<(u64, u64)>)>,
    lease: Option<crate::guest::AddressLease>,
}

impl CachedRoRoot {
    /// Whether the title mapped nothing where this one reads since it was
    /// found, for one that is read in place from core memory.
    fn unmoved(&self, now: &RootCacheEpochs) -> bool {
        self.epochs.core_breaks == now.core_breaks
            && self.imported_range.is_some_and(|(start, bytes, physical)| {
                physical.is_none()
                    && crate::guest::core_memory::unmoved(start, start.saturating_add(bytes), self.epochs.core_memory)
            })
    }
}

thread_local! {
    static RO_ROOT_CACHE: std::cell::RefCell<Vec<Option<CachedRoRoot>>> =
        std::cell::RefCell::new(vec![None; root_cache_slots()]);
}

#[inline]
fn root_cache_slot(address: u64) -> usize {
    root_cache_index(address, root_cache_slots())
}

#[inline]
fn root_cache_index(address: u64, slots: usize) -> usize {
    (((address >> 4) ^ (address >> 16)) as usize) & (slots - 1)
}

#[cfg(test)]
mod root_cache_slot_tests {
    use super::{root_cache_index, root_cache_slots_from, ROOT_CACHE_SLOTS};

    #[test]
    fn slots_default_and_bounds() {
        assert_eq!(root_cache_slots_from(None), ROOT_CACHE_SLOTS);
        assert_eq!(root_cache_slots_from(Some("4096")), 4096);
        assert_eq!(root_cache_slots_from(Some("1000")), ROOT_CACHE_SLOTS);
        assert_eq!(root_cache_slots_from(Some("64")), ROOT_CACHE_SLOTS);
        assert_eq!(root_cache_slots_from(Some("131072")), ROOT_CACHE_SLOTS);
    }

    #[test]
    fn default_index_matches_old_hash() {
        for address in [0u64, 0x1234_5670, 0x8_0000_0010, u64::MAX] {
            let old = (((address >> 4) ^ (address >> 16)) as usize) & (ROOT_CACHE_SLOTS - 1);
            assert_eq!(root_cache_index(address, ROOT_CACHE_SLOTS), old);
            assert!(root_cache_index(address, 4096) < 4096);
        }
    }

    #[test]
    fn buffer_effects_detects_raw_title_address_guard() {
        use crate::spirv::words::op;
        let enc = |opcode: u16, ops: &[u32]| -> Vec<u32> {
            let mut out = Vec::with_capacity(1 + ops.len());
            out.push((((1 + ops.len()) as u32) << 16) | u32::from(opcode));
            out.extend_from_slice(ops);
            out
        };
        // Minimal SPIR-V with u64 constant 0x10000 + OpUGreaterThanEqual (raw title VA guard).
        let mut with_guard = vec![0x0723_0203, 0x0001_0500, 0, 16, 0];
        with_guard.extend(enc(op::TYPE_INT, &[1, 64, 0])); // %1 = u64
        with_guard.extend(enc(op::CONSTANT, &[1, 2, 0x1_0000, 0])); // %2 = 0x10000u64
        with_guard.extend(enc(op::CONSTANT, &[1, 3, 0x2_0000, 0])); // %3 = addr
        with_guard.extend(enc(op::U_GREATER_THAN_EQUAL, &[4, 5, 3, 2])); // %5 = %3 >= 0x10000
        let fx = super::BufferEffects::from_spirv(&with_guard, false);
        assert!(fx.raw_title_address, "must detect raw title VA >= 0x10000 guard");

        // Same header without the 0x10000 raw-VA comparison must NOT trip.
        let mut plain = vec![0x0723_0203, 0x0001_0500, 0, 16, 0];
        plain.extend(enc(op::TYPE_INT, &[1, 64, 0]));
        plain.extend(enc(op::CONSTANT, &[1, 2, 0, 0]));
        plain.extend(enc(op::CONSTANT, &[1, 3, 0x2_0000, 0]));
        plain.extend(enc(op::I_NOT_EQUAL, &[4, 5, 3, 2]));
        let fx_plain = super::BufferEffects::from_spirv(&plain, false);
        assert!(!fx_plain.raw_title_address, "normal shader must not report raw_title_address");
    }
}

pub(super) fn resolve_push(
    device: &super::Device,
    views: &impl super::descriptors::HeapMap,
    root: &impl super::root::RootView,
    heaps: [u64; 2],
    shader: &str,
    words: &[PushWord],
    base: u32,
    push: &mut [u32],
    ranges: &mut Vec<(u32, usize, u64)>,
    root_buffers: &mut RootBuffers,
    holds: &super::held::Holds,
    root_writes: bool,
) -> Result<()> {
    resolve_push_with_spans(
        device,
        views,
        root,
        heaps,
        shader,
        words,
        base,
        push,
        ranges,
        root_buffers,
        holds,
        root_writes,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(in crate::direct) fn resolve_push_with_spans(
    device: &super::Device,
    views: &impl super::descriptors::HeapMap,
    root: &impl super::root::RootView,
    heaps: [u64; 2],
    shader: &str,
    words: &[PushWord],
    base: u32,
    push: &mut [u32],
    ranges: &mut Vec<(u32, usize, u64)>,
    root_buffers: &mut RootBuffers,
    holds: &super::held::Holds,
    root_writes: bool,
    mut spans: Option<&mut super::spans::Spans>,
    hoisted_epochs: Option<RootCacheEpochs>,
) -> Result<()> {
    let validate = super::binding_validate::validate_bindings();
    let guard_writes = super::binding_validate::guard_gpu_writes();
    let enforce = super::binding_validate::skip_invalid_bindings();
    let copy_enabled = crate::copy_backing::enabled();
    let core_mem = crate::guest::core_memory::enabled();
    let root_host = crate::guest::root_host::enabled();
    let root_spans_ro = crate::live::on(crate::live::Id::RootSpansRo);
    let windows = words.iter().any(|w| w.root == RootType::Descriptor && w.dword > 1);
    let retain = windows || crate::fault::strict_lifetime() || keep_root_buffers() || enforce || guard_writes || copy_enabled;
    let hoist_epochs = hoisted_epochs.is_some() || crate::live::on(crate::live::Id::SyncLaneFastFresh);
    let mut stage_epochs: Option<RootCacheEpochs> = hoisted_epochs;
    let mut last_desc: Option<(usize, u64)> = None;
    for w in words {
        let slot = usize::from(w.slot);
        let value = match w.root {
            RootType::Constants => root
                .word_at(slot, w.dword as usize)
                .ok_or(MissingConstant {
                    slot,
                    dword: w.dword,
                })?,
            RootType::Descriptor => {
                if root_spans_ro
                    && w.dword <= 1
                    && let Some((prev_slot, prev_addr)) = last_desc
                    && prev_slot == slot
                {
                    let val = crate::buffer_views::root_word(&device.gpu, None, prev_addr, w.dword);
                    let at = (base + w.index) as usize;
                    *push.get_mut(at).context("push dword past the range")? = val;
                    continue;
                }
                let class = root.address_class(slot);
                let is_uav = root_writes && class == Some(super::root::Class::Uav);
                root_buffers.has_uav |= is_uav;
                let checked = validate || (is_uav && guard_writes);
                let fallback = views.null_address(is_uav);
                let addr = if let Some((_, address, _)) = root_buffers.resolved.iter().find(|v| v.0 == slot) {
                    *address
                } else {
                    let expected = match class {
                        Some(super::root::Class::Uav) => "root-uav(live-gpu-resource)",
                        Some(super::root::Class::Srv) => "root-srv",
                        Some(super::root::Class::Cbv) => "root-cbv",
                        _ => "root-buffer",
                    };
                    let (address, buffer) = match root.address_at(slot) {
                        Some(address) if address != 0 => {
                            let is_cbv = class == Some(super::root::Class::Cbv);
                            let span_hit = if root_spans_ro {
                                if !is_uav
                                    && !checked
                                    && (is_cbv || class == Some(super::root::Class::Srv))
                                    && core_mem
                                    && root_host
                                    && !root_copy_listed(shader)
                                {
                                    spans.as_deref_mut().and_then(|s| s.find_ro_root(address, is_cbv))
                                } else {
                                    None
                                }
                            } else if !is_uav
                                && !checked
                                && is_cbv
                                && core_mem
                                && root_host
                                && !root_copy_listed(shader)
                            {
                                spans
                                    .as_deref_mut()
                                    .and_then(|s| s.find_cbv_root(address))
                                    .map(|(b, o, len)| (b, o, len, false))
                            } else {
                                None
                            };
                            if let Some((buf_arc, offset, ro_bytes, own)) = span_hit {
                                let held_buf = holds.of(buf_arc);
                                let bda = held_buf.address + offset;
                                if !own {
                                    root_buffers.in_place.push(InPlaceRoot {
                                        slot: w.slot,
                                        start: address,
                                        bytes: ro_bytes,
                                        writable: false,
                                        physical: None,
                                        arena: false,
                                        lease: None,
                                        buffer: Alive::of(&held_buf),
                                    });
                                }
                                (bda, Some(held_buf))
                            } else {
                            let use_ro_cache = !is_uav
                                && !checked
                                && copy_enabled
                                && root_resolve_cache_on();
                            let device_ptr = std::ptr::from_ref(device).addr();
                            let cache_epochs = use_ro_cache.then(|| {
                                if hoist_epochs {
                                    *stage_epochs.get_or_insert_with(RootCacheEpochs::current)
                                } else {
                                    RootCacheEpochs::current()
                                }
                            });
                            // Wait diag (copy timing `root_split`): why this word misses the cache.
                            use crate::copy_backing::timing::{note_root, RootNote};
                            let cached_hit = if let Some(epochs) = cache_epochs {
                                let idx = root_cache_slot(address);
                                let fast_rc = fast_root_cache();
                                RO_ROOT_CACHE.with(|cell| {
                                    let mut table = cell.borrow_mut();
                                    let Some(entry) = table[idx].as_mut() else {
                                        note_root(RootNote::MissSlot);
                                        return None;
                                    };
                                    if entry.device_ptr != device_ptr || entry.address != address {
                                        note_root(RootNote::MissSlot);
                                        return None;
                                    }
                                    let known = holds.known(&entry.buffer);
                                    let Some(buffer) = known.or_else(|| Some(holds.take_in(entry.buffer.upgrade()?))) else {
                                        note_root(RootNote::MissDead);
                                        return None;
                                    };
                                    if buffer.is_dead() {
                                        note_root(RootNote::MissDead);
                                        return None;
                                    }
                                    if entry.epochs != epochs {
                                        let can_revalidate = fast_rc
                                            && entry.epochs.owned_buf == epochs.owned_buf
                                            && entry.lease.is_none_or(|lease| lease.unchanged())
                                            && if buffer.copy_id == 0 {
                                                (entry.imported_range.is_none()
                                                    && entry.lease.is_none()
                                                    && buffer.direct_guest.is_none())
                                                    || (entry.epochs.root_host == epochs.root_host
                                                        && (entry.epochs.core_memory == epochs.core_memory
                                                            || crate::live::on(crate::live::Id::RootRangeEpoch)
                                                                && entry.unmoved(&epochs)))
                                            } else {
                                                entry.epochs.copy_evict == epochs.copy_evict
                                                    && entry.epochs.root_host == epochs.root_host
                                                    && crate::copy_backing::current(buffer.copy_id)
                                            };
                                        if !can_revalidate {
                                            note_root(RootNote::MissEpoch);
                                            return None;
                                        }
                                        entry.epochs = epochs;
                                    } else if entry.lease.is_some_and(|lease| !lease.unchanged()) {
                                        note_root(RootNote::MissDead);
                                        return None;
                                    }
                                    Some((
                                        buffer,
                                        entry.offset,
                                        entry.bda,
                                        entry.remaining_len,
                                        entry.copy_bytes,
                                        entry.imported_range,
                                        entry.lease,
                                    ))
                                })
                            } else {
                                note_root(if is_uav {
                                    RootNote::MissUav
                                } else if checked {
                                    RootNote::MissChecked
                                } else {
                                    RootNote::MissOff
                                });
                                None
                            };
                            if let Some((buffer, offset, bda, remaining_len, copy_bytes, imported_range, lease)) = cached_hit {
                                if let Some((start, bytes, physical)) = imported_range {
                                    root_buffers.in_place.push(InPlaceRoot {
                                        slot: w.slot, start, bytes, writable: false, physical, arena: false,
                                        lease: physical.and(lease),
                                        buffer: Alive::of(&buffer),
                                    });
                                }
                                if buffer.direct_guest.is_some() {
                                    root_buffers.in_place.push(InPlaceRoot {
                                        slot: w.slot, start: address, bytes: remaining_len, writable: false, physical: None, arena: true, lease,
                                        buffer: Alive::of(&buffer),
                                    });
                                }
                                if buffer.copy_id != 0 {
                                    root_buffers.copy_ranges.push((slot, address, buffer.copy_id, offset, copy_bytes, false));
                                }
                                (
                                    bda,
                                    imported_range
                                        .is_none_or(|(_, _, physical)| {
                                            windows || physical.is_some() || crate::guest::core_memory::enabled()
                                        })
                                        .then_some(buffer),
                                )
                            } else {
                            let _time = crate::copy_backing::timing::measure(crate::copy_backing::timing::Phase::Root);
                            let bounded = is_uav && super::title_memory::root_ranges();
                            let remaining = if bounded {
                                root_buffers.uav_ranges.get(&slot).copied().unwrap_or_else(||
                                    super::binding_validate::root_uav_range(device, shader, slot, address))
                            } else if crate::copy_backing::enabled() {
                                device.copy_root_range(address).map(|(len, guest, base)| (len, guest, base, None))
                                    .or(Some((4, true, address, None)))
                            } else { Some((4, false, address, None)) };
                            let lease = remaining.and_then(|(len, guest, _, _)|
                                guest.then(|| crate::guest::AddressLease::capture(address, len)));
                            let force_copy = root_copy_listed(shader);
                            let in_place = if crate::guest::root_host::enabled() && !force_copy {
                                let is_cbv = class == Some(super::root::Class::Cbv);
                                remaining.filter(|(_, guest, _, _)| *guest)
                                    .and_then(|(len, _, _, _)| crate::guest::root_host::lookup_root(&device.gpu, address, len, is_cbv))
                            } else { None };
                            let imported_range = in_place.as_ref().map(|binding| {
                                let mut bytes = binding.bytes;
                                if crate::guest::core_memory::enabled() && binding.physical.is_none() {
                                    if !is_uav && bytes == 4 {
                                        if let Some(rem) = crate::guest::core_memory::view_remaining(binding.guest) {
                                            bytes = if class == Some(super::root::Class::Cbv) {
                                                rem.min(65536)
                                            } else {
                                                rem
                                            };
                                        }
                                    } else if is_uav && remaining.is_some_and(|r| r.3.is_some()) {
                                        if let Some(rem) = crate::guest::core_memory::view_remaining(binding.guest) {
                                            bytes = bytes.max(rem);
                                        }
                                    }
                                }
                                (binding.guest, bytes, binding.physical)
                            });
                            let resolved = remaining.context("no live writable resource covers the root address")
                                .and_then(|(len, guest, base, raw)| {
                                    if let Some(binding) = in_place {
                                        return Ok((binding.buffer, binding.offset));
                                    }
                                    if guest && raw.is_none() && !force_copy
                                        && let Some(binding) = crate::guest::arena_backing(&device.gpu, address, len)
                                    {
                                        return Ok(binding);
                                    }
                                    anyhow::ensure!(
                                        raw.is_none() || !crate::guest::root_host::enabled()
                                            || crate::guest::root_host::copy_on_import_miss(address),
                                        "raw root is missing its in-place import",
                                    );
                                    if crate::copy_backing::enabled() && guest
                                        && device.owned_buffer_range_at(address, len).is_none()
                                    {
                                        return crate::copy_backing::resolve_root(&device.gpu, address, len, base, bounded, raw);
                                    }
                                    device.buffer_at_for(address, len, if is_uav { "root UAV" } else { "root SRV/CBV" })
                                });
                            if root_copy_traced(shader) {
                                use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
                                static N: AtomicU64 = AtomicU64::new(0);
                                if N.fetch_add(1, Relaxed) < 400 {
                                    let how = match &resolved {
                                        Ok((buffer, _)) if imported_range.is_some() => format!("in_place_import copy_id={}", buffer.copy_id),
                                        Ok((buffer, _)) if buffer.direct_guest.is_some() => "direct_arena".to_owned(),
                                        Ok((buffer, _)) => format!("copy copy_id={}", buffer.copy_id),
                                        Err(error) => format!("error {error:#}"),
                                    };
                                    eprintln!(
                                        "oldwolf root source | shader={shader} slot={slot} uav={is_uav} address={address:#x} len={:?} guest={:?} raw={} force_copy={force_copy} -> {how}",
                                        remaining.map(|r| r.0), remaining.map(|r| r.1), remaining.is_some_and(|r| r.3.is_some()),
                                    );
                                }
                            }
                            match resolved {
                                Ok((buffer, offset)) => {
                                    let buffer = holds.take_in(buffer);
                                    let bda = buffer.address + offset;
                                    if let Some((start, bytes, physical)) = imported_range {
                                        root_buffers.in_place.push(InPlaceRoot {
                                            slot: w.slot, start, bytes, writable: is_uav, physical, arena: false,
                                            lease: physical.and(lease),
                                            buffer: Alive::of(&buffer),
                                        });
                                    }
                                    if buffer.direct_guest.is_some() && let Some((len, _, _, _)) = remaining {
                                        root_buffers.in_place.push(InPlaceRoot {
                                            slot: w.slot, start: address, bytes: len, writable: is_uav, physical: None, arena: true, lease,
                                            buffer: Alive::of(&buffer),
                                        });
                                    }
                                    let mut copy_bytes = 0u64;
                                    if buffer.copy_id != 0 {
                                        let length = remaining.map_or(4, |(size, _, _, _)| size);
                                        // Root SRVs carry no size. Match the accessible
                                        // backing window when the title supplied no bound.
                                        let bytes = if !is_uav && length == 4 { buffer.size - offset } else { length };
                                        copy_bytes = bytes;
                                        root_buffers.copy_ranges.push((slot, address, buffer.copy_id, offset, bytes, is_uav));
                                    }
                                    if bounded && let Some((len, _, _, _)) = remaining {
                                        root_buffers.write_ranges.push((address, len, lease, Arc::downgrade(&buffer)));
                                    }
                                    if checked && !root_buffers.checked.iter().any(|entry| entry.0 == slot) {
                                        root_buffers.checked.push((slot, address, Arc::downgrade(&buffer), bda, is_uav));
                                    }
                                    if let Some(epochs) = cache_epochs {
                                        let idx = root_cache_slot(address);
                                        let remaining_len = remaining.map_or(4, |(len, _, _, _)| len);
                                        RO_ROOT_CACHE.with(|cell| {
                                            cell.borrow_mut()[idx] = Some(CachedRoRoot {
                                                device_ptr,
                                                address,
                                                epochs,
                                                buffer: Arc::downgrade(&buffer),
                                                offset,
                                                bda,
                                                remaining_len,
                                                copy_bytes,
                                                imported_range,
                                                lease,
                                            });
                                        });
                                    }
                                    if !is_uav
                                        && buffer.copy_id == 0
                                        && buffer.direct_guest.is_none()
                                        && let Some(s) = spans.as_deref_mut()
                                    {
                                        if imported_range.is_some_and(|(_, _, phys)| phys.is_none())
                                            && (class == Some(super::root::Class::Cbv)
                                                || (root_spans_ro && class == Some(super::root::Class::Srv)))
                                        {
                                            let _ = s.at(device, address, 4, false, "root CBV");
                                        } else if root_spans_ro
                                            && imported_range.is_none()
                                            && matches!(class, Some(super::root::Class::Cbv | super::root::Class::Srv))
                                        {
                                            let _ = s.at(device, address, 4, true, "root own");
                                        }
                                    }
                                    // A larger canonical range can supersede a smaller
                                    // section import while an earlier list still uses it,
                                    // and core memory's idle eviction relies on recorded
                                    // work retaining its `Arc<Buffer>`.
                                    (
                                        bda,
                                        imported_range
                                            .is_none_or(|(_, _, physical)| {
                                                windows
                                                    || physical.is_some()
                                                    || crate::guest::core_memory::enabled()
                                            })
                                            .then_some(buffer),
                                    )
                                }
                                Err(error) => {
                                    if bounded {
                                        root_buffers.refused_uav = true;
                                        super::title_memory::refused("root UAV", address, 4, &error.to_string());
                                        static UNRESOLVED: std::sync::Mutex<std::collections::BTreeSet<(String, u64)>> =
                                            std::sync::Mutex::new(std::collections::BTreeSet::new());
                                        let mut seen = UNRESOLVED.lock().unwrap_or_else(|e| e.into_inner());
                                        if seen.len() < 64 && seen.insert((shader.to_owned(), address)) {
                                            eprintln!("oldwolf unresolved root UAV | shader={shader} slot={slot} address={address:#x} allocation={:?} mapping={:?} | {error:#}",
                                                crate::guest::root_allocation(address), crate::guest::classify_guest_range(address, 4));
                                        }
                                    } else {
                                        note("root buffer unmapped", format_args!("address={address:#x} {error:#}"));
                                    }
                                    if checked {
                                        super::binding_validate::log_mismatch(
                                            "root_buffer", "buffer_at_failed", shader, &format!("root[{slot}]"),
                                            expected, &format!("addr={address:#x} ({error:#})"), "skip-command",
                                        );
                                        root_buffers.invalid = true;
                                    }
                                    (fallback, None)
                                }
                            }
                            }
                            }
                        }
                        _ => (fallback, None),
                    };
                    if retain || (is_uav && super::title_memory::root_ranges()) {
                        root_buffers.resolved.push((slot, address, buffer));
                    }
                    address
                };
                if root_spans_ro {
                    last_desc = Some((slot, addr));
                }
                let buffer = root_buffers.resolved.iter().filter(|_| w.dword > 1).find(|v| v.0 == slot);
                crate::buffer_views::root_word(&device.gpu, buffer.and_then(|v| v.2.as_ref()).map(|b| &***b), addr, w.dword)
            }
            RootType::Table => {
                // The user-data dword is the table's base: the program's
                // offsets count from it, whatever range the entry names.
                let resolved = root.table_at(slot)
                    .and_then(|start| views.global(start).map(|global| (start, global)));
                if let Some((start, global)) = resolved {
                    ranges.push((w.index, slot, start));
                    global
                } else if validate {
                    super::binding_validate::log_mismatch(
                        "table_base", "unbound_or_outside_heap", shader, &format!("root[{slot}]"),
                        "live shader-visible descriptor table", &format!("{:#x?}", root.table_at(slot)), "skip-command",
                    );
                    if enforce {
                        root_buffers.invalid = true;
                        0
                    } else {
                        anyhow::bail!("table {slot} unbound or outside the native set");
                    }
                } else {
                    anyhow::bail!("table {slot} unbound or outside the native set");
                }
            }
            RootType::ResourceHeap | RootType::SamplerHeap => {
                let start = heaps[usize::from(w.root == RootType::SamplerHeap)];
                if let Some(global) = (start != 0).then(|| views.global(start)).flatten() {
                    global
                } else if validate {
                    super::binding_validate::log_mismatch(
                        "descriptor_heap", "unbound_or_outside_heap", shader, &format!("{:?}", w.root),
                        "live shader-visible heap", &format!("{start:#x}"), "skip-command",
                    );
                    if enforce {
                        root_buffers.invalid = true;
                        0
                    } else {
                        anyhow::bail!("{:?} unbound or outside the native set", w.root);
                    }
                } else {
                    anyhow::bail!("{:?} unbound or outside the native set", w.root);
                }
            }
            other => anyhow::bail!("root type {other:?} pending"),
        };
        let at = (base + w.index) as usize;
        *push.get_mut(at).context("push dword past the range")? = value;
    }
    Ok(())
}

/// Slots of a table a program indexes at run time (font pages, texture
/// arrays): the whole table is brought up to date and its images readied,
/// up to this many.
pub(super) const DYNAMIC_SPAN: u32 = 256;

/// The view slots of every table a program reads at a computed index.
pub(super) fn table_may_write(root: &impl super::root::RootView, slot: usize, index: u32) -> bool {
    use super::root::Class;
    matches!(root.table_entry_class(slot, index), Some(Class::Uav) | None)
}

pub(super) fn dynamic_reads(
    root: &impl super::root::RootView,
    words: &[PushWord],
    reads: &mut Reach,
    copy_writes: &mut Reach,
) {
    let copy = crate::copy_backing::enabled();
    for w in words.iter().filter(|w| w.root == RootType::Table) {
        let slot = usize::from(w.slot);
        if let Some(start) = root.table_at(slot) {
            let span = root.indexed_table(slot, DYNAMIC_SPAN, |first, count| {
                if copy {
                    copy_writes.push_run(start + u64::from(first) * 32, count);
                }
            });
            reads.push_run(start, span);
        }
    }
}

pub(super) fn note(what: &str, detail: std::fmt::Arguments<'_>) {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n <= 16 || n.is_power_of_two() {
        eprintln!("oldwolf native {what} | n={n} {detail}");
    }
}

/// VRAM headroom at which cold lazy textures start being evicted (above
/// `image::TARGET_RESERVE` = 512 MiB so system-memory spill stays rare).
const EVICT_HEADROOM: u64 = 768 << 20;
const EVICT_TARGET: u64 = 1024 << 20;
const ACUTE_HEADROOM: u64 = 512 << 20;
const MIN_COLD_FRAMES: u64 = 60;
const ACUTE_COLD_FRAMES: u64 = 2;

const SPILL_SOFT_CAP: u64 = 512 << 20;
const SPILL_PERIODIC_INTERVAL: u64 = 8;
const SPILL_FAST_INTERVAL: u64 = 2;
const SPILL_AGE_NORMAL: u64 = 30;
const SPILL_AGE_SOFT: u64 = 16;
const SPILL_AGE_ACUTE: u64 = 8;
const SPILL_AGE_ORPHAN: u64 = 4;
const SPILL_VRAM_AGE_NORMAL: u64 = 60;
const SPILL_VRAM_AGE_SPILLING: u64 = 30;
const SPILL_SCAN_NORMAL: usize = 2048;
const SPILL_SCAN_ACUTE: usize = 4096;
const SPILL_VRAM_SCAN: usize = 1024;

/// `OLDWOLF_SPILL_RECLAIM=1`: reclaim cold system-memory-spilled (and VRAM)
/// textures on async frames using headroom above `NONLOCAL_RESERVE`, 8 MiB
/// host image pool blocks, and an O(k) FIFO clock queue. Default OFF.
pub(crate) fn spill_reclaim_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("OLDWOLF_SPILL_RECLAIM").is_some_and(|v| v == "1");
        if on {
            eprintln!(
                "oldwolf spill reclaim | enabled=1 host_block_mib={} soft_floor_mib={} acute_floor_mib={} spill_soft_cap_mib={}",
                crate::image_memory::HOST_IMAGE_BLOCK_BYTES >> 20,
                crate::image_memory::host_heap_soft_floor() >> 20,
                crate::image_memory::host_heap_acute_floor() >> 20,
                SPILL_SOFT_CAP >> 20,
            );
        }
        on
    })
}

/// Textures that lost their image since the start.
pub(super) static TEXTURES_EVICTED: AtomicU64 = AtomicU64::new(0);

/// With `TEXTURE_KEEP`: frames between two looks at how much is lacking. What
/// the last look let go of has come back by then.
const KEEP_INTERVAL: u64 = 4;
/// What is kept free on top of the reserve for the textures of the next
/// frames: as much as came in since the last look, within these.
const KEEP_LEAST: u64 = 32 << 20;
const KEEP_MOST: u64 = 192 << 20;
/// Frames without use before a texture may go.
const KEEP_AGE: u64 = 60;
/// The same for one made ahead that no shader ever sampled.
const KEEP_AGE_UNUSED: u64 = 30;

/// Textures that go for one that found no hole large enough although there was
/// room. Most are small, and what many small ones leave is no hole for it.
const KEEP_PIECES: usize = 4;

/// Bytes of textures thrown out that the GPU may still read. They are room
/// soon. A look that does not know them throws as much out once more.
static LEAVING: AtomicU64 = AtomicU64::new(0);

pub(super) struct Leaving(u64);

impl Leaving {
    fn new(bytes: u64) -> Self {
        LEAVING.fetch_add(bytes, Ordering::Relaxed);
        Self(bytes)
    }

    pub(super) fn bytes() -> u64 {
        LEAVING.load(Ordering::Relaxed)
    }
}

impl Drop for Leaving {
    fn drop(&mut self) {
        LEAVING.fetch_sub(self.0, Ordering::Relaxed);
    }
}

/// Bytes of textures that have to go. `room` is all that is free, the holes in
/// the image blocks included, `leaving` what earlier looks threw out and is not
/// free yet, and `came` what was made since the last look.
fn lacking(room: u64, leaving: u64, reserve: u64, came: u64) -> u64 {
    reserve.saturating_add(came.clamp(KEEP_LEAST, KEEP_MOST)).saturating_sub(room.saturating_add(leaving))
}

/// A texture that may go.
#[derive(Clone, Copy, Debug)]
struct Cold {
    key: usize,
    /// The title has written its memory since. Whoever samples it next needs
    /// the new bytes anyway, so nothing is lost with this image.
    old: bool,
    /// A shader has sampled it, ever.
    used: bool,
    last_used: u64,
    bytes: u64,
    /// What is free already in the block it lies in (`IMAGE_POOL_PACK`).
    left: u64,
}

/// A texture that nobody has used for so many frames is as good to throw out as
/// any other such one: those in the emptiest block go first then, and whole
/// blocks come free (`IMAGE_POOL_PACK`, and always for `HOT_VRAM_FIRST` and
/// `IDLE_TEXTURES_MIB`). And so many bytes at a look for those two.
const WHOLE_AGE: u64 = 240;
const WHOLE_MOST: u64 = 64 << 20;

impl Cold {
    fn may_go(&self, frame: u64) -> bool {
        frame.saturating_sub(self.last_used) >= if self.used { KEEP_AGE } else { KEEP_AGE_UNUSED }
    }
}

/// The ones to throw out for `bytes`: those with the bytes of before first,
/// then those nobody sampled, then by last use, the longest ago first. And a few as large as `piece`, if that is not 0.
fn choose_cold(mut cold: Vec<Cold>, bytes: u64, piece: u64) -> Vec<Cold> {
    sort_cold(&mut cold, None);
    take_cold(&mut cold, bytes, piece)
}

/// With `pack`, the frame it is, by blocks.
fn sort_cold(cold: &mut [Cold], pack: Option<u64>) {
    cold.sort_unstable_by_key(|cold| match pack {
        Some(frame) if frame.saturating_sub(cold.last_used) >= WHOLE_AGE => {
            (false, false, false, u64::MAX - cold.left, cold.last_used, cold.key)
        }
        _ => (true, !cold.old, cold.used, 0, cold.last_used, cold.key),
    });
}

/// Takes them out of the sorted `cold`.
fn take_cold(cold: &mut Vec<Cold>, bytes: u64, piece: u64) -> Vec<Cold> {
    let (mut freed, mut pieces, mut goes) = (0, 0, Vec::new());
    cold.retain(|cold| {
        let large = piece != 0 && cold.bytes >= piece && pieces < KEEP_PIECES;
        let stays = freed >= bytes && !large;
        if !stays {
            freed += cold.bytes;
            pieces += usize::from(large);
            goes.push(*cold);
        }
        stays
    });
    goes
}

fn bytes_unused_for(cold: &[Cold], frame: u64, age: u64) -> u64 {
    cold.iter().filter(|cold| frame.saturating_sub(cold.last_used) >= age).map(|cold| cold.bytes).sum()
}

/// Takes out those nobody has used for long, the emptiest blocks first, for
/// `bytes` in whole blocks.
fn take_for_blocks(cold: &mut Vec<Cold>, frame: u64, bytes: u64) -> Vec<Cold> {
    let mut old: Vec<_> = cold.extract_if(.., |cold| frame.saturating_sub(cold.last_used) >= WHOLE_AGE).collect();
    old.sort_unstable_by_key(|cold| (u64::MAX - cold.left, cold.last_used, cold.key));
    let mut freed = 0;
    let goes = old.iter().take_while(|cold| {
        let more = freed < bytes;
        freed += cold.bytes;
        more
    }).count();
    let rest = old.split_off(goes);
    // Back to the front: they were used the longest ago.
    cold.splice(..0, rest);
    old
}

/// Textures that may go, as one look found them, the first to go in front
/// (`COLD_LIST`). To look at all and to sort them took 5 ms of every frame in
/// which the card was full. Whoever takes one looks at it again.
struct ColdList {
    frame: Option<u64>,
    cold: Vec<Cold>,
}

static COLD_LIST: Mutex<ColdList> = Mutex::new(ColdList { frame: None, cold: Vec::new() });
/// Frames a list is good for, and before a new one when nothing is left in it.
const LIST_FRAMES: u64 = 16;
const LIST_LEAST: u64 = 4;

impl ColdList {
    fn age(&self, frame: u64) -> u64 {
        self.frame.map_or(u64::MAX, |at| frame.checked_sub(at).unwrap_or(u64::MAX))
    }

    /// `look` finds and sorts all there are.
    fn take(&mut self, frame: u64, look: impl Fn() -> Vec<Cold>, take: impl Fn(&mut Vec<Cold>) -> (Vec<Cold>, bool)) -> Vec<Cold> {
        if self.age(frame) >= LIST_FRAMES {
            *self = Self { frame: Some(frame), cold: look() };
        }
        let (goes, enough) = take(&mut self.cold);
        if enough || self.age(frame) < LIST_LEAST {
            return goes;
        }
        *self = Self { frame: Some(frame), cold: look() };
        take(&mut self.cold).0
    }
}

/// For the report: lists made since the start, bytes that could go at the last
/// look, bytes thrown out for whole blocks or as idle since the start, and what
/// nobody had used for [`WHOLE_AGE`] frames when it was last looked at.
pub(super) static COLD_WORK: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Bytes of textures unused for [`WHOLE_AGE`] frames that may stay whether there
/// is room or not (`IDLE_TEXTURES_MIB`).
fn idle_limit() -> Option<u64> {
    let mib = crate::live::int(crate::live::Id::IdleTexturesMib);
    (mib > 0).then_some(mib as u64 * (1 << 20))
}

#[derive(Clone, Copy, Debug)]
struct SpillEvictInputs {
    needed_bytes: u64,
    vram_room: u64,
    vram_raw_room: u64,
    vram_deficit: u64,
    vram_headroom: u64,
    vram_sampled_pressure: bool,
    nonlocal_room: Option<u64>,
    spilled_live: u64,
    private_bytes: Option<u64>,
    private_threshold: u64,
    budgeted: bool,
    spill_fix: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SpillEvictPlan {
    vram_target: u64,
    host_target: u64,
    vram_min_age: u64,
    host_min_age: u64,
    vram_scan: usize,
    host_scan: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpilledEntry {
    DropFromQueue,
    Live { last_used: u64, bytes: u64, orphan: bool },
}

#[allow(clippy::too_many_arguments)]
fn spill_reclaim_should_check(
    current_frame: u64,
    needed_bytes: u64,
    spilled_live: u64,
    host_tight: bool,
    copy_policy: bool,
    world_local_targets: bool,
    local_room: u64,
    target_reserve: u64,
) -> bool {
    if !copy_policy {
        return true;
    }
    if needed_bytes == 0 {
        let interval = if spilled_live > SPILL_SOFT_CAP || (spilled_live > 0 && host_tight) {
            SPILL_FAST_INTERVAL
        } else {
            SPILL_PERIODIC_INTERVAL
        };
        current_frame.is_multiple_of(interval)
    } else {
        let vram_acute = world_local_targets && local_room < target_reserve.saturating_add(needed_bytes);
        let host_acute = spilled_live > 0 && host_tight;
        vram_acute || host_acute
    }
}

fn plan_spill_eviction(inputs: SpillEvictInputs) -> Option<SpillEvictPlan> {
    let host_acute = inputs.spill_fix
        && inputs.spilled_live > 0
        && inputs.budgeted
        && inputs.nonlocal_room.is_some_and(|r| r < crate::image_memory::host_heap_acute_floor());
    let host_soft = inputs.spill_fix
        && inputs.spilled_live > 0
        && inputs.budgeted
        && inputs.nonlocal_room.is_some_and(|r| r < crate::image_memory::host_heap_soft_floor());
    let private_pressure = inputs.spill_fix
        && inputs.spilled_live > 0
        && inputs.private_bytes.is_some_and(|p| p >= inputs.private_threshold);
    let cap_pressure = inputs.spill_fix && inputs.spilled_live > SPILL_SOFT_CAP;
    let host_pressure = host_acute || host_soft || private_pressure || cap_pressure;

    let (host_target, host_min_age, host_scan) = if !host_pressure {
        (0, SPILL_AGE_NORMAL, 0)
    } else {
        let heap_need = inputs
            .nonlocal_room
            .map_or(0, |r| crate::image_memory::host_heap_soft_floor().saturating_sub(r));
        let cap_need = inputs.spilled_live.saturating_sub(SPILL_SOFT_CAP);
        if host_acute {
            (
                heap_need.max(128 << 20).min(512 << 20).min(inputs.spilled_live),
                SPILL_AGE_ACUTE,
                SPILL_SCAN_ACUTE,
            )
        } else if host_soft {
            (
                heap_need.max(64 << 20).min(256 << 20).min(inputs.spilled_live),
                SPILL_AGE_SOFT,
                SPILL_SCAN_NORMAL,
            )
        } else {
            (
                cap_need.max(128 << 20).min(256 << 20).min(inputs.spilled_live),
                SPILL_AGE_NORMAL,
                SPILL_SCAN_NORMAL,
            )
        }
    };

    let vram_pressure = inputs.vram_sampled_pressure
        || inputs.vram_deficit > 0
        || inputs.vram_room < inputs.vram_headroom.saturating_add(inputs.needed_bytes)
        || (inputs.spill_fix && inputs.vram_raw_room < inputs.vram_headroom.saturating_add(inputs.needed_bytes));
    let (vram_target, vram_min_age, vram_scan) = if !vram_pressure {
        (0, SPILL_VRAM_AGE_NORMAL, 0)
    } else {
        let base_room = if inputs.spill_fix {
            inputs.vram_room.min(inputs.vram_raw_room)
        } else {
            inputs.vram_room
        };
        let want = inputs
            .vram_deficit
            .saturating_add(if inputs.budgeted {
                (1280 << 20) + inputs.needed_bytes
            } else {
                EVICT_TARGET + inputs.needed_bytes
            })
            .saturating_sub(base_room);
        let vram_max = if inputs.spilled_live > 0 { 256 << 20 } else { 128 << 20 };
        let age = if inputs.spilled_live > 0 {
            SPILL_VRAM_AGE_SPILLING
        } else {
            SPILL_VRAM_AGE_NORMAL
        };
        (want.clamp(32 << 20, vram_max), age, SPILL_VRAM_SCAN)
    };

    if vram_target == 0 && host_target == 0 {
        return None;
    }
    Some(SpillEvictPlan {
        vram_target,
        host_target,
        vram_min_age,
        host_min_age,
        vram_scan,
        host_scan,
    })
}

/// O(k) FIFO second-chance clock sweep over host-spilled textures.
/// Cold/orphaned textures at the front (oldest pool blocks) are evicted first;
/// warm textures rotate to the back without sorting or freeing in-flight work.
fn select_spilled_clock(
    queue: &mut std::collections::VecDeque<usize>,
    current_frame: u64,
    host_target: u64,
    host_min_age: u64,
    orphan_min_age: u64,
    max_scan: usize,
    mut inspect: impl FnMut(usize) -> SpilledEntry,
) -> Vec<usize> {
    let mut selected = Vec::new();
    let mut freed = 0u64;
    let budget = queue.len().min(max_scan);
    for _ in 0..budget {
        if freed >= host_target {
            break;
        }
        let Some(key) = queue.pop_front() else {
            break;
        };
        match inspect(key) {
            SpilledEntry::DropFromQueue => {}
            SpilledEntry::Live { last_used, bytes, orphan } => {
                let age = current_frame.saturating_sub(last_used);
                let req = if orphan { orphan_min_age.min(host_min_age) } else { host_min_age };
                if age >= req {
                    selected.push(key);
                    freed = freed.saturating_add(bytes);
                } else {
                    queue.push_back(key);
                }
            }
        }
    }
    selected
}

/// Optional VRAM budget cap in bytes (`OLDWOLF_VRAM_BUDGET_MIB=<N>`).
fn vram_budget_cap() -> Option<u64> {
    static CAP: OnceLock<Option<u64>> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("OLDWOLF_VRAM_BUDGET_MIB")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|&mib| mib > 0)
            .map(|mib| mib << 20)
    })
}

/// Evict oldest cold resident lazy textures when VRAM headroom is below budget.
/// If `immediate_drop` is true (called between synchronous submits while the GPU
/// is idle), evicted views/images are dropped right after descriptor flush so
/// pooled VRAM is immediately reusable; otherwise they retire after the batch.
pub(super) fn evict_cold(
    device: &super::Device,
    current_frame: u64,
    needed_bytes: u64,
    immediate_drop: bool,
) -> (usize, u64) {
    evict_cold_inner(device, current_frame, needed_bytes, immediate_drop, vram_budget_cap())
}

/// Private-bytes threshold above which cold/spilled textures are evicted
/// proactively (`OLDWOLF_RAM_EVICT_MB`, default `private_budget - 1024 MiB`).
fn private_evict_threshold() -> u64 {
    static LIMIT: OnceLock<u64> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("OLDWOLF_RAM_EVICT_MB")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|&mb| mb >= 1024)
            .map(|mb| mb << 20)
            .unwrap_or_else(|| {
                crate::pipeline_cache::private_budget_bytes().saturating_sub(1024 << 20)
            })
    })
}

pub(super) fn evict_cold_inner(
    device: &super::Device,
    current_frame: u64,
    needed_bytes: u64,
    immediate_drop: bool,
    cap: Option<u64>,
) -> (usize, u64) {
    if !crate::image::lazy_textures_on() {
        return (0, 0);
    }
    if crate::fault::strict_lifetime() && cap.is_none() && RECORDING.with(Cell::get) {
        return (0, 0);
    }
    let copy_policy = crate::copy_backing::residency() && cap.is_none();
    let bounded = copy_policy && crate::image_memory::shared_budget();
    let spill_reclaim = spill_reclaim_on() && cap.is_none();
    if spill_reclaim {
        return evict_cold_spill_reclaim(device, current_frame, needed_bytes, immediate_drop, copy_policy, bounded);
    }
    // Keep eviction on the completed-frame boundary. A materialization
    // miss spills instead of repeatedly sorting the resident set.
    if copy_policy {
        if needed_bytes == 0 {
            if !immediate_drop || !current_frame.is_multiple_of(30) { return (0, 0); }
        } else {
            // Materialization runs outside the view-table lock. Under acute
            // pressure reclaim once per frame, never once per texture miss.
            if !crate::image::world_local_targets()
                || crate::copy_backing::local_room() >= crate::copy_backing::image_reserve(true) + needed_bytes
            {
                return (0, 0);
            }
            static LAST_RECLAIM: std::sync::atomic::AtomicU64 =
                std::sync::atomic::AtomicU64::new(u64::MAX);
            if LAST_RECLAIM.swap(current_frame, std::sync::atomic::Ordering::Relaxed) == current_frame {
                return (0, 0);
            }
            crate::copy_backing::reclaim_idle_buffers();
        }
    }
    let _copy_time = copy_policy.then(|| crate::copy_backing::timing::measure(
        crate::copy_backing::timing::Phase::Residency,
    ));
    let needed_bytes = if copy_policy { needed_bytes.max(crate::copy_backing::image_reclaim()) } else { needed_bytes };
    let Some((heap_idx, ty_idx)) = device.gpu.primary_vram() else {
        return (0, 0);
    };
    let Some((usage, raw_budget)) = device.gpu.heap_usage_and_budget(heap_idx) else {
        return (0, 0);
    };
    let spill_fix = crate::image::spill_fix_on();
    let budget = cap.map_or(raw_budget, |c| raw_budget.min(c));
    let pool_free = device.gpu.image_pool_free_bytes(ty_idx);
    let effective_used = usage.saturating_sub(pool_free);
    let room = budget.saturating_sub(effective_used);
    let raw_room = budget.saturating_sub(usage);
    let deficit = effective_used.saturating_sub(budget);
    let budgeted = crate::image_memory::budgeted();
    let headroom = if copy_policy { crate::copy_backing::image_reserve(true) }
        else if cap.is_some() { 0 } else if budgeted { 1024 << 20 } else { EVICT_HEADROOM };
    let vram_pressure = (bounded && crate::copy_backing::sampled_pressure(0)) || deficit > 0
        || room < headroom + needed_bytes
        || (spill_fix && cap.is_none() && raw_room < headroom + needed_bytes);
    let spilled_live = if spill_fix {
        crate::image::spilled_live_bytes()
    } else {
        0
    };
    let host_heap_pressure = budgeted && spilled_live != 0 && (0..device.gpu.memory.memory_heap_count).any(|index| {
        let heap = device.gpu.memory.memory_heaps[index as usize];
        !heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
            && device.gpu.heap_room(index).is_some_and(|room| room < (1024 << 20))
    });
    let host_pressure = spill_fix
        && cap.is_none()
        && (host_heap_pressure || !copy_policy && spilled_live > 0 && immediate_drop
            || crate::pipeline_cache::process_private_bytes()
                .is_some_and(|p| p >= private_evict_threshold()));
    if !vram_pressure && !host_pressure {
        return (0, 0);
    }
    let vram_target = if !vram_pressure {
        0
    } else if cap.is_some() {
        deficit.saturating_add(needed_bytes).max(64 << 20)
    } else {
        let base_room = if spill_fix { room.min(raw_room) } else { room };
        deficit
            .saturating_add(if budgeted { (1280 << 20) + needed_bytes } else { EVICT_TARGET + needed_bytes })
            .saturating_sub(base_room)
    };
    let vram_target = if bounded && vram_pressure {
        vram_target.clamp(32 << 20, 128 << 20)
    } else if copy_policy { vram_target.min(128 << 20) } else { vram_target };
    let host_target = if host_pressure {
        if copy_policy { spilled_live.min(64 << 20) } else { spilled_live.max(128 << 20) }
    } else {
        0
    };
    let min_age = if copy_policy { 120 } else if cap.is_some() {
        MIN_COLD_FRAMES
    } else if deficit > 0 || room < ACUTE_HEADROOM || (spill_fix && raw_room < ACUTE_HEADROOM) {
        ACUTE_COLD_FRAMES
    } else {
        MIN_COLD_FRAMES
    };
    let mut retired: Vec<Keep> = Vec::new();
    let mut evicted = 0usize;
    let mut freed_vram = 0u64;
    let mut freed_host = 0u64;
    {
        let mut views = device.views.lock().unwrap_or_else(|e| e.into_inner());
        let mut candidates = Vec::new();
        let mut consider = |&key: &usize, (tex, _): &(Arc<super::placed::Texture>, Vec<Weak<super::descriptors::View>>)| {

                if !tex.evictable() {
                    return;
                }
                let local = !spill_fix
                    || tex
                        .resident_image()
                        .is_none_or(|img| img.is_device_local());
                let age = current_frame.saturating_sub(tex.last_used());
                let req_age = if !local && !copy_policy { ACUTE_COLD_FRAMES } else { min_age };
                if age >= req_age {
                    candidates.push((local, tex.compact_residency(), tex.last_used(), key));
                }
        };
        if bounded {
            use std::ops::Bound::{Excluded, Unbounded};
            let cursor = views.texture_reclaim_cursor.unwrap_or(0);
            let mut last = None;
            for (key, value) in views.resident_placed.range((Excluded(cursor), Unbounded))
                .chain(views.resident_placed.range(..=cursor)).take(192)
            {
                consider(key, value);
                last = Some(*key);
            }
            views.texture_reclaim_cursor = last;
        } else {
            for (key, value) in &views.resident_placed {
                consider(key, value);
            }
        }
        if candidates.is_empty() {
            return (0, 0);
        }
        // Evict system-memory-spilled images first (local == false), then oldest LRU.
        candidates.sort_unstable_by_key(|&(local, compact, last_used, _)| (local, compact, last_used));
        for (local, _, _, key) in candidates {
            if freed_vram >= vram_target && freed_host >= host_target {
                break;
            }
            if local && freed_vram >= vram_target && (budgeted || !host_pressure) {
                break;
            }
            let Some((tex, weak_views)) = views.resident_placed.remove(&key) else {
                continue;
            };
            for weak in weak_views {
                if let Some(view) = weak.upgrade() {
                    if let Some(old_ov) = view.demote_to_placeholder() {
                        retired.push(Keep::ImageView(old_ov));
                    }
                    if let Some(b) = &mut views.bindless {
                        b.rebind_view(&view);
                    }
                }
            }
            if let Some(old_img) = tex.evict() {
                crate::fault::disposition(old_img.image, "evicted-texture");
                let bytes = old_img.memory_bytes();
                if !spill_fix || old_img.is_device_local() {
                    freed_vram += bytes;
                } else {
                    freed_host += bytes;
                }
                evicted += 1;
                retired.push(Keep::Image(old_img));
            }
        }
        views.flush();
        if immediate_drop && crate::fault::strict_lifetime() && cap.is_none()
            && let Some(bindless) = &views.bindless
        {
            retired.append(&mut bindless.shared.lock().unwrap_or_else(|e| e.into_inner()).retired);
        }
        if !immediate_drop
            && !retired.is_empty()
            && let Some(b) = &views.bindless
        {
            b.shared
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retired
                .extend(retired.drain(..));
        }
    }
    drop(retired);
    if bounded {
        device.gpu.trim_memory_blocks();
    }
    let freed = freed_vram + freed_host;
    if evicted > 0 {
        static TOTAL_EVICTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = TOTAL_EVICTED.fetch_add(evicted as u64, std::sync::atomic::Ordering::Relaxed) + evicted as u64;
        static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let c = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if c <= 8 || c.is_power_of_two() {
            println!(
                "oldwolf texture evict | pass={c} evicted={evicted} total={n} freed_mib={} (vram={} host={}) room_mib={} frame={current_frame}",
                freed >> 20,
                freed_vram >> 20,
                freed_host >> 20,
                (room + freed_vram) >> 20,
            );
        }
    }
    (evicted, freed)
}

/// Frames without use for which a texture of one row stays (`RAMPS_FIRST`).
const RAMP_STAYS: u64 = 6000;

/// Every texture on the card that may go. Looks next to the recorders, and aside
/// from the submit thread in parts: it wants the tables alone many times a frame.
fn cold_textures(device: &super::Device, frame: u64) -> Vec<Cold> {
    let part = if crate::live::on(crate::live::Id::EvictAside) { 512 } else { usize::MAX };
    let left = if crate::live::on(crate::live::Id::ImagePoolPack) || crate::guest::core_memory::hot::wanted() != 0 || idle_limit().is_some() {
        device.gpu.image_pool.lock().unwrap_or_else(|e| e.into_inner()).left()
    } else {
        HashMap::new()
    };
    let mut all = Vec::new();
    let ramps_stay = crate::live::on(crate::live::Id::RampsFirst);
    in_parts(part, |from| {
        let views = device.views.read().unwrap_or_else(|e| e.into_inner());
        let mut keys = (0, 0);
        for (&key, (tex, _)) in views.resident_placed.range(from..).take(part) {
            keys = (keys.0 + 1, key);
            let cold = Cold { key, old: false, used: !tex.ahead.unused(), last_used: tex.last_used(), bytes: 0, left: 0 };
            if !cold.may_go(frame) || !tex.evictable() {
                continue;
            }
            // It takes next to no room, and all that is tinted by it turns black.
            if ramps_stay && cold.last_used + RAMP_STAYS > frame && tex.is_ramp() {
                continue;
            }
            let Some(image) = tex.resident_image().filter(|image| image.is_device_local()) else { continue };
            let left = image.block().and_then(|block| left.get(&block)).copied().unwrap_or(0);
            all.push(Cold { bytes: image.memory_bytes(), old: tex.has_old_bytes(), left, ..cold });
        }
        keys
    });
    all
}

/// Goes through a map by its keys, `part` at a time. `look` starts at the key
/// it gets, and tells how many it saw and the last of them.
fn in_parts(part: usize, mut look: impl FnMut(usize) -> (usize, usize)) {
    let mut from = 0;
    loop {
        let (seen, last) = look(from);
        if seen < part || last == usize::MAX {
            return;
        }
        from = last + 1;
    }
}

/// The frame in which textures last had to go because the card was full.
pub(super) static SHORT_AT: AtomicU64 = AtomicU64::new(0);

/// Whether the card was full a moment ago.
pub(super) fn short_of_room(frame: u64) -> bool {
    let at = SHORT_AT.load(Ordering::Relaxed);
    at != 0 && frame.saturating_sub(at) < 120
}

fn evict_cold_spill_reclaim(
    device: &super::Device,
    current_frame: u64,
    needed_bytes: u64,
    immediate_drop: bool,
    copy_policy: bool,
    bounded: bool,
) -> (usize, u64) {
    static LAST_HOST_TIGHT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let spill_fix = crate::image::spill_fix_on();
    let spilled_live = if spill_fix { crate::image::spilled_live_bytes() } else { 0 };
    let host_tight = LAST_HOST_TIGHT.load(std::sync::atomic::Ordering::Relaxed);
    let keep = copy_policy && crate::live::on(crate::live::Id::TextureKeep);
    let look = keep && needed_bytes == 0 && current_frame.is_multiple_of(KEEP_INTERVAL);
    if !look && !spill_reclaim_should_check(
        current_frame,
        needed_bytes,
        spilled_live,
        host_tight,
        copy_policy,
        crate::image::world_local_targets(),
        crate::copy_backing::local_room(),
        crate::copy_backing::image_reserve(true),
    ) {
        return (0, 0);
    }
    if copy_policy && needed_bytes != 0 {
        static LAST_RECLAIM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
        if LAST_RECLAIM.swap(current_frame, std::sync::atomic::Ordering::Relaxed) == current_frame {
            return (0, 0);
        }
        crate::copy_backing::reclaim_idle_buffers();
    }
    let _copy_time = copy_policy.then(|| crate::copy_backing::timing::measure(
        crate::copy_backing::timing::Phase::Residency,
    ));
    let needed_bytes = if copy_policy {
        needed_bytes.max(crate::copy_backing::image_reclaim())
    } else {
        needed_bytes
    };
    let Some((heap_idx, ty_idx)) = device.gpu.primary_vram() else {
        return (0, 0);
    };
    let Some((usage, raw_budget)) = device.gpu.heap_usage_and_budget(heap_idx) else {
        return (0, 0);
    };
    let pool_free = device.gpu.image_pool_free_bytes(ty_idx);
    let effective_used = usage.saturating_sub(pool_free);
    let room = raw_budget.saturating_sub(effective_used);
    let mut raw_room = raw_budget.saturating_sub(usage);
    let deficit = effective_used.saturating_sub(raw_budget);
    let mut misfit = 0;
    if copy_policy && crate::live::on(crate::live::Id::TextureRoom) {
        crate::copy_backing::note_local_room(raw_room);
        // Throwing textures out makes space inside the blocks and hardly ever
        // empties one, so what is left outside them says nothing about how
        // many have to go. It counts when a texture needed space in one piece.
        misfit = crate::copy_backing::take_texture_misfit();
        if misfit == 0 {
            raw_room = room;
        }
    }
    let budgeted = crate::image_memory::budgeted();
    let headroom = if copy_policy {
        crate::copy_backing::image_reserve(true)
    } else if budgeted {
        1024 << 20
    } else {
        EVICT_HEADROOM
    };
    let nonlocal_room = if budgeted {
        (0..device.gpu.memory.memory_heap_count)
            .filter(|&index| {
                !device.gpu.memory.memory_heaps[index as usize]
                    .flags
                    .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
            })
            .filter_map(|index| device.gpu.heap_room(index))
            .min()
    } else {
        None
    };
    LAST_HOST_TIGHT.store(
        nonlocal_room.is_some_and(|r| r < crate::image_memory::host_heap_soft_floor()),
        std::sync::atomic::Ordering::Relaxed,
    );
    let inputs = SpillEvictInputs {
        needed_bytes,
        vram_room: room,
        vram_raw_room: raw_room,
        vram_deficit: deficit,
        vram_headroom: headroom,
        vram_sampled_pressure: bounded && (misfit != 0 || crate::copy_backing::sampled_pressure(0)),
        nonlocal_room,
        spilled_live,
        private_bytes: crate::pipeline_cache::process_private_bytes(),
        private_threshold: private_evict_threshold(),
        budgeted,
        spill_fix,
    };
    let mut chosen = Vec::new();
    let plan = if keep {
        static MADE_AT: AtomicU64 = AtomicU64::new(0);
        let came = if look {
            let made = crate::image::TEXTURE_BYTES_MADE.load(Ordering::Relaxed);
            made.saturating_sub(MADE_AT.swap(made, Ordering::Relaxed))
        } else {
            0
        };
        let reserve = crate::copy_backing::image_reserve(false).saturating_add(needed_bytes).saturating_add(deficit);
        let leaving = Leaving::bytes();
        if lacking(room, leaving, reserve, came) != 0 {
            SHORT_AT.store(current_frame, Ordering::Relaxed);
        }
        let reserve = reserve.saturating_add(crate::guest::core_memory::hot::claimed());
        let bytes = lacking(room, leaving, reserve, came);
        // Holes in the image blocks are no room for the pages of title memory.
        let outside = raw_budget.saturating_sub(usage).saturating_add(leaving);
        let blocks = crate::guest::core_memory::hot::wanted().saturating_sub(outside);
        let idle = idle_limit();
        if bytes != 0 || misfit != 0 || blocks != 0 || idle.is_some() {
            // Next to the recorders: they wait only for those that go.
            let look = || {
                let mut cold = cold_textures(device, current_frame);
                sort_cold(&mut cold, crate::live::on(crate::live::Id::ImagePoolPack).then_some(current_frame));
                COLD_WORK[0].fetch_add(1, Ordering::Relaxed);
                COLD_WORK[1].store(cold.iter().map(|cold| cold.bytes).sum(), Ordering::Relaxed);
                cold
            };
            let take = |cold: &mut Vec<Cold>| {
                let mut goes = take_cold(cold, bytes, misfit);
                let freed: u64 = goes.iter().map(|cold| cold.bytes).sum();
                let held = bytes_unused_for(cold, current_frame, WHOLE_AGE);
                let over = idle.map_or(0, |limit| held.saturating_sub(limit));
                let for_blocks = blocks.saturating_sub(freed).max(over).min(WHOLE_MOST);
                if for_blocks != 0 {
                    let more = take_for_blocks(cold, current_frame, for_blocks);
                    COLD_WORK[2].fetch_add(more.iter().map(|cold| cold.bytes).sum(), Ordering::Relaxed);
                    goes.extend(more);
                }
                COLD_WORK[3].store(held, Ordering::Relaxed);
                (goes, freed >= bytes)
            };
            chosen = if crate::live::on(crate::live::Id::ColdList) {
                COLD_LIST.lock().unwrap_or_else(|e| e.into_inner()).take(current_frame, look, take)
            } else {
                take(&mut look()).0
            };
        }
        // System memory has its own limits.
        plan_spill_eviction(SpillEvictInputs {
            needed_bytes: 0,
            vram_room: u64::MAX,
            vram_raw_room: u64::MAX,
            vram_deficit: 0,
            vram_sampled_pressure: false,
            ..inputs
        })
    } else {
        plan_spill_eviction(inputs)
    };
    let plan = match plan {
        Some(plan) => plan,
        None if chosen.is_empty() => return (0, 0),
        None => SpillEvictPlan::default(),
    };

    let mut retired: Vec<Keep> = Vec::new();
    let mut evicted = 0usize;
    let mut freed_vram = 0u64;
    let mut freed_host = 0u64;
    if crate::live::on(crate::live::Id::OrderLockShort)
        && !chosen.is_empty()
        && plan.host_target == 0
        && plan.vram_target == 0
    {
        // Evict in small chunks so recorders and the order thread do not spin
        // behind a single long exclusive hold on `device.views`.
        const EVICT_CHUNK: usize = 24;
        for chunk in chosen.chunks(EVICT_CHUNK) {
            let mut views = device.views.lock().unwrap_or_else(|e| e.into_inner());
            let views = &mut *views;
            let mut chunk_evicted = 0usize;
            for &cold in chunk {
                let still = |(tex, _): &(Arc<super::placed::Texture>, Vec<Weak<super::descriptors::View>>)| {
                    tex.evictable() && Cold { last_used: tex.last_used(), used: !tex.ahead.unused(), ..cold }.may_go(current_frame)
                };
                if !views.resident_placed.get(&cold.key).is_some_and(still) {
                    continue;
                }
                let Some((tex, weak_views)) = views.resident_placed.remove(&cold.key) else { continue };
                for view in weak_views.iter().filter_map(Weak::upgrade) {
                    retired.extend(view.demote_to_placeholder().map(Keep::ImageView));
                    if let Some(b) = &mut views.bindless {
                        b.rebind_view(&view);
                    }
                }
                if let Some(old_img) = tex.evict() {
                    crate::fault::disposition(old_img.image, "evicted-texture");
                    let bytes = old_img.memory_bytes();
                    freed_vram += bytes;
                    evicted += 1;
                    chunk_evicted += 1;
                    retired.push(Keep::Thrown(old_img, Leaving::new(bytes)));
                }
            }
            if chunk_evicted > 0 {
                views.flush();
                if immediate_drop && crate::fault::strict_lifetime()
                    && let Some(bindless) = &views.bindless
                {
                    retired.append(&mut bindless.shared.lock().unwrap_or_else(|e| e.into_inner()).retired);
                }
                if !immediate_drop
                    && !retired.is_empty()
                    && let Some(b) = &views.bindless
                {
                    b.shared
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .retired
                        .extend(retired.drain(..));
                }
            }
        }
    } else {
    {
        let mut views = device.views.lock().unwrap_or_else(|e| e.into_inner());
        let views = &mut *views;
        let mut host_keys = Vec::new();
        if plan.host_target > 0 && !views.spilled_queue.is_empty() {
            let resident = &views.resident_placed;
            host_keys = select_spilled_clock(
                &mut views.spilled_queue,
                current_frame,
                plan.host_target,
                plan.host_min_age,
                SPILL_AGE_ORPHAN,
                plan.host_scan,
                |key| {
                    let Some((tex, weak_views)) = resident.get(&key) else {
                        return SpilledEntry::DropFromQueue;
                    };
                    if !tex.evictable() {
                        return SpilledEntry::DropFromQueue;
                    }
                    let Some(img) = tex.resident_image() else {
                        return SpilledEntry::DropFromQueue;
                    };
                    if img.is_device_local() {
                        return SpilledEntry::DropFromQueue;
                    }
                    let orphan = weak_views.iter().all(|w| w.strong_count() == 0);
                    SpilledEntry::Live {
                        last_used: tex.last_used(),
                        bytes: img.memory_bytes(),
                        orphan,
                    }
                },
            );
        }
        for key in host_keys {
            let Some((tex, weak_views)) = views.resident_placed.remove(&key) else {
                continue;
            };
            for weak in weak_views {
                if let Some(view) = weak.upgrade() {
                    if let Some(old_ov) = view.demote_to_placeholder() {
                        retired.push(Keep::ImageView(old_ov));
                    }
                    if let Some(b) = &mut views.bindless {
                        b.rebind_view(&view);
                    }
                }
            }
            if let Some(old_img) = tex.evict() {
                crate::fault::disposition(old_img.image, "evicted-texture");
                let bytes = old_img.memory_bytes();
                if old_img.is_device_local() {
                    freed_vram += bytes;
                } else {
                    freed_host += bytes;
                }
                evicted += 1;
                retired.push(Keep::Image(old_img));
            }
        }

        for cold in chosen {
            let still = |(tex, _): &(Arc<super::placed::Texture>, Vec<Weak<super::descriptors::View>>)| {
                tex.evictable() && Cold { last_used: tex.last_used(), used: !tex.ahead.unused(), ..cold }.may_go(current_frame)
            };
            if !views.resident_placed.get(&cold.key).is_some_and(still) {
                continue;
            }
            let Some((tex, weak_views)) = views.resident_placed.remove(&cold.key) else { continue };
            for view in weak_views.iter().filter_map(Weak::upgrade) {
                retired.extend(view.demote_to_placeholder().map(Keep::ImageView));
                if let Some(b) = &mut views.bindless {
                    b.rebind_view(&view);
                }
            }
            if let Some(old_img) = tex.evict() {
                crate::fault::disposition(old_img.image, "evicted-texture");
                let bytes = old_img.memory_bytes();
                freed_vram += bytes;
                evicted += 1;
                retired.push(Keep::Thrown(old_img, Leaving::new(bytes)));
            }
        }

        if plan.vram_target > 0 {
            let mut vram_candidates = Vec::new();
            let mut consider_vram = |&key: &usize, (tex, weak_views): &(Arc<super::placed::Texture>, Vec<Weak<super::descriptors::View>>)| {
                if !tex.evictable() {
                    return;
                }
                let local = tex.resident_image().is_none_or(|img| img.is_device_local());
                if !local {
                    return;
                }
                let orphan = weak_views.iter().all(|w| w.strong_count() == 0);
                let age = current_frame.saturating_sub(tex.last_used());
                let req_age = if orphan { SPILL_AGE_ORPHAN } else { plan.vram_min_age };
                if age >= req_age {
                    vram_candidates.push((!orphan, tex.compact_residency(), tex.last_used(), key));
                }
            };
            if bounded {
                use std::ops::Bound::{Excluded, Unbounded};
                let cursor = views.texture_reclaim_cursor.unwrap_or(0);
                let mut last = None;
                for (key, value) in views
                    .resident_placed
                    .range((Excluded(cursor), Unbounded))
                    .chain(views.resident_placed.range(..=cursor))
                    .take(plan.vram_scan)
                {
                    consider_vram(key, value);
                    last = Some(*key);
                }
                views.texture_reclaim_cursor = last;
            } else {
                for (key, value) in &views.resident_placed {
                    consider_vram(key, value);
                }
            }
            vram_candidates.sort_unstable_by_key(|&(not_orphan, compact, last_used, _)| (not_orphan, compact, last_used));
            for (_, _, _, key) in vram_candidates {
                if freed_vram >= plan.vram_target {
                    break;
                }
                let Some((tex, weak_views)) = views.resident_placed.remove(&key) else {
                    continue;
                };
                for weak in weak_views {
                    if let Some(view) = weak.upgrade() {
                        if let Some(old_ov) = view.demote_to_placeholder() {
                            retired.push(Keep::ImageView(old_ov));
                        }
                        if let Some(b) = &mut views.bindless {
                            b.rebind_view(&view);
                        }
                    }
                }
                if let Some(old_img) = tex.evict() {
                    crate::fault::disposition(old_img.image, "evicted-texture");
                    let bytes = old_img.memory_bytes();
                    if old_img.is_device_local() {
                        freed_vram += bytes;
                    } else {
                        freed_host += bytes;
                    }
                    evicted += 1;
                    retired.push(Keep::Image(old_img));
                }
            }
        }

        if evicted > 0 {
            views.flush();
            if immediate_drop && crate::fault::strict_lifetime()
                && let Some(bindless) = &views.bindless
            {
                retired.append(&mut bindless.shared.lock().unwrap_or_else(|e| e.into_inner()).retired);
            }
            if !immediate_drop
                && !retired.is_empty()
                && let Some(b) = &views.bindless
            {
                b.shared
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .retired
                    .extend(retired.drain(..));
            }
        }
    }
    }
    drop(retired);
    if immediate_drop && evicted > 0 {
        device.gpu.trim_memory_blocks();
    }
    let freed = freed_vram + freed_host;
    if evicted > 0 {
        let n = TEXTURES_EVICTED.fetch_add(evicted as u64, std::sync::atomic::Ordering::Relaxed) + evicted as u64;
        static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let c = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if c <= 8 || c.is_power_of_two() {
            eprintln!(
                "oldwolf texture evict | pass={c} evicted={evicted} total={n} freed_mib={} (vram={} host={}) room_mib={} spilled_mib={} nonlocal_room_mib={:?} frame={current_frame}",
                freed >> 20,
                freed_vram >> 20,
                freed_host >> 20,
                (room + freed_vram) >> 20,
                spilled_live >> 20,
                nonlocal_room.map(|r| r >> 20),
            );
        }
    }
    (evicted, freed)
}

/// The most that goes at a time when Vulkan refuses an allocation.
const EMERGENCY_MOST: u64 = 512 << 20;

/// Emergency eviction of cold resident placed textures when Vulkan refuses an
/// allocation. Scans all resident placed textures oldest-first, up to
/// [`EMERGENCY_MOST`]. What was sampled in the last [`KEEP_AGE`] frames stays: the
/// use bits come frames later, so by a smaller age all that is on the screen would
/// go, be copied again and fill the card once more. Caller must ensure GPU is idle when `immediate_drop`
/// is true. Returns `(evicted_count, freed_bytes)`.
pub(super) fn evict_cold_emergency(
    device: &super::Device,
    current_frame: u64,
    immediate_drop: bool,
) -> (usize, u64) {
    if !crate::image::lazy_textures_on() {
        return (0, 0);
    }
    let mut retired: Vec<Keep> = Vec::new();
    let mut evicted = 0usize;
    let mut freed = 0u64;
    {
        let mut views = device.views.lock().unwrap_or_else(|e| e.into_inner());
        let mut candidates: Vec<(bool, u64, usize)> = views
            .resident_placed
            .iter()
            .filter_map(|(&key, (tex, _))| {
                if !tex.evictable() {
                    return None;
                }
                let last = tex.last_used();
                let least = if tex.ahead.unused() { KEEP_AGE_UNUSED } else { KEEP_AGE };
                if current_frame.saturating_sub(last) < least {
                    return None;
                }
                if last + RAMP_STAYS > current_frame && tex.is_ramp() && crate::live::on(crate::live::Id::RampsFirst) {
                    return None;
                }
                let local = tex.resident_image().is_none_or(|img| img.is_device_local());
                Some((local, last, key))
            })
            .collect();
        // Spilled host textures first (local == false), then oldest LRU.
        candidates.sort_unstable();
        for (_, _, key) in candidates {
            if freed >= EMERGENCY_MOST {
                break;
            }
            let Some((tex, weak_views)) = views.resident_placed.remove(&key) else {
                continue;
            };
            for weak in weak_views {
                if let Some(view) = weak.upgrade() {
                    if let Some(old_ov) = view.demote_to_placeholder() {
                        retired.push(Keep::ImageView(old_ov));
                    }
                    if let Some(b) = &mut views.bindless {
                        b.rebind_view(&view);
                    }
                }
            }
            if let Some(old_img) = tex.evict() {
                crate::fault::disposition(old_img.image, "evicted-texture-oom");
                freed = freed.saturating_add(old_img.memory_bytes());
                evicted += 1;
                retired.push(Keep::Image(old_img));
            }
        }
        if evicted > 0 {
            views.flush();
            if immediate_drop && crate::fault::strict_lifetime()
                && let Some(bindless) = &views.bindless
            {
                retired.append(&mut bindless.shared.lock().unwrap_or_else(|e| e.into_inner()).retired);
            }
            if !immediate_drop
                && !retired.is_empty()
                && let Some(b) = &views.bindless
            {
                b.shared
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .retired
                    .extend(retired.drain(..));
            }
        }
    }
    drop(retired);
    if immediate_drop && evicted > 0 {
        device.gpu.trim_memory_blocks();
    }
    if evicted > 0 {
        TEXTURES_EVICTED.fetch_add(evicted as u64, std::sync::atomic::Ordering::Relaxed);
    }
    (evicted, freed)
}

/// Textures no shader samples whose memory has another picture by now give their
/// images back, as when the card is full (`UNUSED_WAIT` = 2).
pub(super) fn let_go(device: &super::Device, textures: &[Weak<super::placed::Texture>], frame: u64) {
    let mut retired: Vec<Keep> = Vec::new();
    // Some at a time: it wants the tables alone.
    for some in textures.chunks(64) {
        let mut views = device.views.lock().unwrap_or_else(|e| e.into_inner());
        let views = &mut *views;
        for tex in some.iter().filter_map(Weak::upgrade) {
            // A shader may have come by since.
            if !tex.evictable() || !tex.has_old_bytes() || !super::tails::another(&tex, frame) {
                continue;
            }
            let Some((tex, weak_views)) = views.resident_placed.remove(&Arc::as_ptr(&tex).addr()) else { continue };
            for view in weak_views.iter().filter_map(Weak::upgrade) {
                retired.extend(view.demote_to_placeholder().map(Keep::ImageView));
                if let Some(b) = &mut views.bindless {
                    b.rebind_view(&view);
                }
            }
            if let Some(image) = tex.evict() {
                crate::fault::disposition(image.image, "evicted-texture");
                let bytes = image.memory_bytes();
                TEXTURES_EVICTED.fetch_add(1, Ordering::Relaxed);
                retired.push(Keep::Thrown(image, Leaving::new(bytes)));
            }
        }
        if !retired.is_empty() {
            views.flush();
            if let Some(b) = &views.bindless {
                b.shared.lock().unwrap_or_else(|e| e.into_inner()).retired.append(&mut retired);
            }
        }
    }
}

pub(super) fn define_first_image_use() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_DEFINE_FIRST_IMAGE_USE").is_none_or(|v| v != "0"))
}

/// The images a native program's static table reads name, as the title
/// wrote them by submission: placed textures uploaded, first uses taken
/// out of UNDEFINED. Holds them until the batch retires.
#[derive(Default)]
pub(super) struct Images {
    pub(super) world_pass: Option<Box<super::graphics::precompile::world::Pass>>,
    uploads: Vec<(Arc<super::descriptors::View>, super::placed::Upload)>,
    written: Vec<Arc<super::descriptors::View>>,
    read: Vec<Arc<super::descriptors::View>>,
    transitioned: Vec<Arc<Image>>,
    cleared: Vec<Arc<Image>>,
    depth_writes: Vec<(Arc<super::descriptors::View>, Arc<Image>)>,
    /// Placed textures already checked for title writes in this pass.
    checked: std::collections::BTreeSet<vk::Image>,
    /// Set when a writable image hit `BatchImages`'s steady-state writable cache.
    saw_written: bool,
    /// `OLDWOLF_TRACE_DESC_RACE=1`: slots read by this dispatch/pass, armed
    /// when `publish_layout_state` runs on the submit thread.
    desc_race: Option<(Mutex<Option<super::table_image_trace::PendingBatchUse>>, Shared)>,
    /// `DEPTH_UAV_DIRECT`: proven total storage-image writes issued by a direct
    /// write-only straight-line compute dispatch; skips pre-copy when >= plane texels.
    pub(super) depth_uav_write_pixels: u64,
}

thread_local! {
    static PENDING_IMAGES_SCRATCH: std::cell::RefCell<Vec<(u64, Arc<super::descriptors::View>)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

impl Images {
    pub(super) fn is_noop(&self) -> bool {
        self.world_pass.is_none()
            && self.uploads.is_empty()
            && self.written.is_empty()
            && self.read.is_empty()
            && self.transitioned.is_empty()
            && self.cleared.is_empty()
            && self.depth_writes.is_empty()
            && self.checked.is_empty()
            && !self.saw_written
            && self.desc_race.is_none()
    }

    /// SAFETY: `cmd` is open outside a render pass.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn prepare(
        &mut self,
        device: &super::Device,
        reads: &[u64],
        dynamic_sync: &[&Reach],
        frame: u64,
        cmd: vk::CommandBuffer,
        recording: &mut crate::record::Recording<'_>,
        initialized: &mut std::collections::BTreeSet<vk::Image>,
        stage: vk::PipelineStageFlags2,
        attachments: &[(vk::Image, vk::ImageSubresourceRange)],
        barriers: &mut Vec<vk::ImageMemoryBarrier2<'static>>,
        batch_images: Option<&super::descriptors::BatchImages>,
        batch_shared: Option<&Shared>,
    ) -> Result<()> {
        use vk::AccessFlags2 as Access;
        let safe = safe_records_on();
        let fast = super::pipeline::fast_dispatch_record()
            || super::graphics::native::fast_draw_record();
        let allow_ready_writable = fast
            && attachments.is_empty()
            && !super::table_image_trace::enabled()
            && !super::pipeline::cs_fill_after_enabled();
        if safe && fast && let Some(cached) = batch_images {
            if let Some(saw_written) = cached.all_ready_fast(device, reads, allow_ready_writable) {
                if saw_written {
                    self.saw_written = true;
                }
                if !DEFER_RECORD_FLUSH.with(Cell::get)
                    && let Some(shared) = batch_shared
                {
                    unsafe { flush_dirty_records(&device.gpu.device, cmd, shared, stage) };
                }
                return Ok(());
            }
        }
        let fast_images_scratch: Option<Vec<(u64, Arc<super::descriptors::View>)>>;
        let owned_shared: Option<Shared>;
        let (images_slice_len, shared_ref): (usize, Option<&Shared>) = if safe
            && let Some(cached) = batch_images
        {
            if fast {
                let mut buf = PENDING_IMAGES_SCRATCH.with(|c| std::mem::take(&mut *c.borrow_mut()));
                if cached.pending_into(device, reads, allow_ready_writable, &mut buf) {
                    self.saw_written = true;
                }
                let len = buf.len();
                fast_images_scratch = Some(buf);
                let s = if DEFER_RECORD_FLUSH.with(Cell::get) { None } else { batch_shared };
                (len, s)
            } else {
                let imgs = cached.pending(device, reads);
                let len = imgs.len();
                fast_images_scratch = Some(imgs);
                owned_shared = batch_shared.cloned();
                (len, owned_shared.as_ref())
            }
        } else {
            let mut views = device.views.lock().unwrap_or_else(|e| e.into_inner());
            // When `safe_records_on()`, `submit_commands` already synced and
            // flushed every unique static and speculative handle for this batch.
            if !safe {
                for &at in reads {
                    views.sync(device, at);
                }
                for at in dynamic_sync.iter().flat_map(|reach| reach.iter()) {
                    views.sync_speculative(device, at);
                }
                views.flush();
            }
            owned_shared = views.bindless.as_ref().map(|b| b.shared.clone());
            let mut images: Vec<(u64, Arc<super::descriptors::View>)> = Vec::with_capacity(reads.len());
            for &at in reads {
                if let Some(Slot::Image(view)) = &views.shader_slot(at)
                    && !images.iter().any(|(_, v)| Arc::ptr_eq(v, view))
                {
                    images.push((at, view.clone()));
                }
            }
            let len = images.len();
            fast_images_scratch = Some(images);
            (len, owned_shared.as_ref())
        };
        if safe
            && let Some(shared) = shared_ref
        {
            unsafe { flush_dirty_records(&device.gpu.device, cmd, shared, stage) };
        }
        if images_slice_len == 0 {
            if fast
                && let Some(mut buf) = fast_images_scratch
            {
                buf.clear();
                PENDING_IMAGES_SCRATCH.with(|c| *c.borrow_mut() = buf);
            }
            return Ok(());
        }
        let mut images = fast_images_scratch.unwrap();
        let mut rebound = false;
        let set_ready = |at| if let Some(images) = batch_images { images.set_ready(at) };
        let set_ready_writable = |at| {
            if allow_ready_writable && let Some(images) = batch_images {
                images.set_ready_writable(at);
            }
        };
        for (at, view) in images.drain(..) {
            if let Some(texture) = &view.placed {
                texture.touch(frame);
                if !texture.is_resident() {
                    evict_cold(device, frame, texture.source_bytes(), false);
                }
            }
            let (image, _, retired_old, changed) = match view.materialize_view_retiring() {
                Ok(ok) => ok,
                Err(error) => {
                    note("materialize static texture failed", format_args!("{error:#}"));
                    continue;
                }
            };
            recording.note_image(image.image);
            if let Some((primary, _)) = &view.depth_storage {
                recording.note_image(primary.image);
            }
            if changed {
                let mut views = device.views.lock().unwrap_or_else(|e| e.into_inner());
                views.note_resident(&view);
                if let Some(b) = &mut views.bindless {
                    if let Some(retired) = retired_old {
                        b.retire_image_view(retired);
                    }
                    b.rebind_view(&view);
                }
                rebound = true;
            }
            if let Some((primary, aspect)) = &view.depth_storage {
                let range = view.range();
                let overlaps = |a: u32, count: u32, b: u32, len: u32| a < b + len && b < a + count;
                anyhow::ensure!(
                    !attachments.iter().any(|(attachment, selected)| {
                        *attachment == primary.image
                            && selected.aspect_mask.contains(*aspect)
                            && overlaps(
                                selected.base_mip_level,
                                selected.level_count,
                                range.base_mip_level,
                                range.level_count,
                            )
                            && overlaps(
                                selected.base_array_layer,
                                selected.layer_count,
                                range.base_array_layer,
                                range.layer_count,
                            )
                    }),
                    "overlapping depth attachment and depth UAV access"
                );
                let mut primary_seen = initialized.contains(&primary.image) || primary.is_in_general();
                if !primary_seen && define_first_image_use() && unsafe { primary.initialize_zero(cmd) } {
                    primary_seen = true;
                    initialized.insert(primary.image);
                    self.cleared.push(primary.clone());
                    note("first-use depth plane clear", format_args!("{:?} {}x{}", primary.format, primary.extent.width, primary.extent.height));
                }
                let alias_seen = initialized.contains(&image.image) || image.is_in_general();
                let plane_pixels = {
                    let mip = range.base_mip_level;
                    u64::from((primary.extent.width >> mip).max(1))
                        * u64::from((primary.extent.height >> mip).max(1))
                        * u64::from((primary.depth >> mip).max(1))
                        * u64::from(range.layer_count)
                };
                let skip_precopy = crate::live::on(crate::live::Id::DepthUavDirect)
                    && self.depth_uav_write_pixels >= plane_pixels
                    && plane_pixels > 0;
                if primary_seen && !skip_precopy {
                    unsafe {
                        copy_depth_plane(
                            recording,
                            cmd,
                            primary,
                            &image,
                            *aspect,
                            view.range(),
                            false,
                            alias_seen,
                        )?;
                    }
                }
                let ready = [image.barrier(
                    stage,
                    Access::SHADER_STORAGE_READ | Access::SHADER_STORAGE_WRITE,
                    alias_seen || (primary_seen && !skip_precopy),
                )];
                unsafe {
                    device.gpu.device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().image_memory_barriers(&ready),
                    );
                }
                initialized.insert(image.image);
                self.depth_writes.push((view.clone(), image));
                self.written.push(view);
                continue;
            }
            if attachments
                .iter()
                .any(|(attachment, _)| *attachment == image.image)
            {
                continue;
            }
            let recorded = initialized.contains(&image.image);
            let seen = recorded || image.is_in_general();
            if view.writable {
                // An atomic or partial UAV write can consume old texels.
                if !seen {
                    let cleared = define_first_image_use() && unsafe { image.initialize_zero(cmd) };
                    if cleared { self.cleared.push(image.clone()); }
                    barriers.push(image.barrier(stage, Access::SHADER_STORAGE_READ | Access::SHADER_STORAGE_WRITE, cleared));
                }
                initialized.insert(image.image);
                self.written.push(view);
                set_ready_writable(at);
            } else if super::core2::recording() {
                // Whether the bytes are newer than the image is only known in
                // queue order: the submit thread looks, right before this body.
                if let Some(texture) = &view.placed
                    && !recorded
                    && self.checked.insert(image.image)
                {
                    super::core2::defer_refresh(texture, Some(&view));
                }
                self.read.push(view);
                set_ready(at);
            } else if let Some(texture) = &view.placed
                && !recorded
                && !(seen && view.resource.is_guest_gpu_written())
                && self.checked.insert(image.image)
                && texture.needs_upload()
            {
                match unsafe { texture.upload_sampled(&view.resource.device, &image, cmd, recording, seen) } {
                    Ok(upload) => {
                        barriers.push(image.barrier(stage, Access::SHADER_SAMPLED_READ, true));
                        initialized.insert(image.image);
                        self.uploads.push((view, upload));
                        set_ready(at);
                    }
                    Err(error) if error.is::<super::placed::SnapshotPending>() => {
                        if !seen {
                            let retired = view.demote_to_placeholder();
                            let mut views = device.views.lock().unwrap_or_else(|e| e.into_inner());
                            if let Some(b) = &mut views.bindless {
                                if let Some(retired) = retired { b.retire_image_view(retired); }
                                b.rebind_view(&view);
                            }
                            rebound = true;
                        }
                        note("placed texture awaiting complete source", format_args!("{}", texture.state()));
                    }
                    Err(error) => {
                        texture.defer_until_published();
                        note(
                            "placed texture upload skipped",
                            format_args!("{} | {error:#}", texture.state()),
                        );
                        if !seen {
                            barriers.push(image.barrier(stage, Access::SHADER_SAMPLED_READ, false));
                            self.transitioned.push(image.clone());
                            initialized.insert(image.image);
                        }
                        self.read.push(view);
                    }
                }
            } else {
                if !seen {
                    let cleared = (view.resource.desc.flags & 7 != 0
                        || view.placed.as_ref().is_some_and(|t| t.is_alias()))
                        && define_first_image_use()
                        && unsafe { image.initialize_zero(cmd) };
                    note(
                        if cleared { "first-use target clear without a recorded producer" }
                        else { "read of an image with no recorded producer" },
                        format_args!(
                            "format={:?} {}x{}",
                            image.format, image.extent.width, image.extent.height
                        ),
                    );
                    barriers.push(image.barrier(stage, Access::SHADER_SAMPLED_READ, cleared));
                    if cleared { self.cleared.push(image.clone()); }
                    else { self.transitioned.push(image.clone()); }
                    initialized.insert(image.image);
                }
                self.read.push(view);
                set_ready(at);
            }
        }
        if rebound {
            device.views.lock().unwrap_or_else(|e| e.into_inner()).flush();
        }
        if fast {
            images.clear();
            PENDING_IMAGES_SCRATCH.with(|c| *c.borrow_mut() = images);
        }
        Ok(())
    }

    pub(super) fn has_depth_writes(&self) -> bool {
        !self.depth_writes.is_empty()
    }

    /// Make storage writes visible to native depth/stencil consumers and copies.
    pub(super) unsafe fn finish_depth_writes(
        &self,
        cmd: vk::CommandBuffer,
        recording: &mut crate::record::Recording<'_>,
        initialized: &mut std::collections::BTreeSet<vk::Image>,
    ) -> Result<()> {
        for (view, image) in &self.depth_writes {
            let (primary, aspect) = view.depth_storage.as_ref().unwrap();
            let seen = initialized.contains(&primary.image) || primary.is_in_general();
            unsafe {
                copy_depth_plane(
                    recording,
                    cmd,
                    primary,
                    image,
                    *aspect,
                    view.range(),
                    true,
                    seen,
                )?;
            }
            initialized.insert(primary.image);
            super::core2::waits::note_transfer(primary.image);
            super::core2::waits::note_hidden_depth_write();
        }
        Ok(())
    }

    pub(super) fn note_storage_writers(&self, mut note: impl FnMut(vk::Image)) {
        for view in &self.written {
            if let Some(image) = view.resident_image() {
                note(image.image);
            }
        }
    }

    pub(super) fn note_storage_images(&self, mut note: impl FnMut(&Arc<Image>)) {
        for view in &self.written {
            if let Some(image) = view.resident_image() {
                note(&image);
            }
        }
    }

    /// `OLDWOLF_TRACE_TABLE_IMAGE` (log only): see `table_image_trace`.
    pub(super) fn trace_table_images(&self, shader: &str, frame: u64) {
        if !super::table_image_trace::enabled() {
            return;
        }
        if super::draw_markers::fast_draw_markers() || super::pipeline::fast_dispatch_record() {
            let is_cons = super::table_image_trace::is_consumer(shader);
            if !is_cons && (self.written.is_empty() || !super::table_image_trace::has_watched()) {
                return;
            }
        }
        let pick = |views: &[Arc<super::descriptors::View>]| -> Vec<(Arc<Image>, bool)> {
            views.iter().filter_map(|v| v.resident_image().map(|i| (i, v.placed.is_some()))).collect()
        };
        super::table_image_trace::note(
            shader,
            frame,
            &pick(&self.read),
            &pick(&self.written),
            &self.cleared,
            &self.transitioned,
        );
    }

    /// `OLDWOLF_TRACE_TABLE_IMAGE` (log only): sampled copies of a consumer's
    /// 3D tables, see `table_image_trace::copy_tables`.
    /// SAFETY: `cmd` is open outside a render pass.
    pub(super) unsafe fn copy_table_images(
        &self,
        gpu: &Arc<crate::gpu::Gpu>,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        shader: &str,
        frame: u64,
    ) {
        if !super::table_image_trace::enabled() {
            return;
        }
        if (super::draw_markers::fast_draw_markers() || super::pipeline::fast_dispatch_record())
            && !super::table_image_trace::is_consumer(shader)
        {
            return;
        }
        let read: Vec<(Arc<Image>, bool)> =
            self.read.iter().filter_map(|v| v.resident_image().map(|i| (i, v.placed.is_some()))).collect();
        unsafe { super::table_image_trace::copy_tables(gpu, device, cmd, shader, frame, &read) };
    }

    /// `OLDWOLF_TRACE_TABLE_IMAGE`: inspect specific target slots (`7b2c3c1d`
    /// `push[5]+13`, `6f225b64` `push[4]+6` & `+22`, `ps e7bdd8b0` static
    /// reads) and track buffer writers without draining. Returns any extra 3D
    /// image resolved directly from a target slot so `copy_tables` sees it
    /// even when `BatchImages` already cached the image ready.
    pub(super) fn trace_target_slots(
        &self,
        device: &super::Device,
        shader: &str,
        frame: u64,
        push: &[u32],
        reads: &[u64],
        copy_writes: &Reach,
    ) -> Vec<(Arc<Image>, bool)> {
        let mut extra_images = Vec::new();
        if !super::table_image_trace::enabled() {
            return extra_images;
        }
        let is_cons = super::table_image_trace::is_consumer(shader);
        let watch_bufs = super::table_image_trace::has_watched_buffers();
        if !is_cons && !watch_bufs {
            return extra_images;
        }
        let views = super::descriptors::Look::new(device);
        let super::descriptors::Look::Tables(tables) = views else { return extra_images };
        let Some(bindless) = tables.bindless.as_ref() else { return extra_images };
        if is_cons {
            let mut explicit: Vec<(&'static str, u32)> = Vec::new();
            if super::table_image_trace::matches_hash(shader, "7b2c3c1db2298f44")
                && let Some(&base) = push.get(5)
            {
                explicit.push(("push5+13", base.wrapping_add(13)));
            }
            if super::table_image_trace::matches_hash(shader, "6f225b641c5b0708")
                && let Some(&base) = push.get(4)
            {
                explicit.push(("push4+6", base.wrapping_add(6)));
                explicit.push(("push4+22", base.wrapping_add(22)));
            }
            for (tag, g) in explicit {
                if let Some((addr, handle, fmt, size, is_buf, img)) = bindless.describe_slot_for_trace(g) {
                    super::table_image_trace::note_slot_read(
                        shader, frame, tag, g, addr, handle, &fmt, &size, is_buf,
                    );
                    if let Some(image) = img {
                        extra_images.push((image, false));
                    }
                } else {
                    super::table_image_trace::note_slot_read(
                        shader, frame, tag, g, 0, 0, "empty", "0", false,
                    );
                }
            }
            if super::table_image_trace::matches_hash(shader, "e7bdd8b081286a92") {
                for &at in reads {
                    let Some(g) = tables.global(at) else { continue };
                    let Some((addr, handle, fmt, size, is_buf, _)) = bindless.describe_slot_for_trace(g) else {
                        continue;
                    };
                    if is_buf || size.contains('x') {
                        super::table_image_trace::note_slot_read(
                            shader, frame, "ps_read", g, addr, handle, &fmt, &size, is_buf,
                        );
                    }
                }
            }
        }
        if watch_bufs {
            use ash::vk::Handle;
            for at in copy_writes.iter() {
                if let Some(Slot::Buffer(desc)) = tables.shader_slot(at) {
                    let addr = desc.guest_address().unwrap_or(0);
                    let handle = tables
                        .global(at)
                        .and_then(|g| bindless.slots.read(g, |s| s.buffer.as_ref().map(|b| b.handle.as_raw())).flatten())
                        .unwrap_or(0);
                    super::table_image_trace::note_buffer_write(shader, frame, addr, handle, desc.byte_len());
                }
            }
        }
        extra_images
    }

    /// `OLDWOLF_TRACE_DESC_RACE=1`: capture global slots read by a dispatch or
    /// graphics pass so `publish_layout_state` registers them as submitted.
    pub(super) fn note_desc_race_use(
        &mut self,
        device: &super::Device,
        shader: &str,
        reads: &[u64],
        extra_slots: &[u32],
        batch_shared: Option<&Shared>,
    ) {
        if !super::table_image_trace::desc_race_enabled() {
            return;
        }
        let views = super::descriptors::Look::new(device);
        let super::descriptors::Look::Tables(tables) = views else { return };
        let Some(bindless) = tables.bindless.as_ref() else { return };
        let shared = batch_shared.cloned().unwrap_or_else(|| bindless.shared.clone());
        let mut slots = Vec::with_capacity(reads.len() + extra_slots.len());
        for &at in reads {
            if let Some(g) = tables.global(at) {
                slots.push(g);
            }
        }
        slots.extend_from_slice(extra_slots);
        slots.sort_unstable();
        slots.dedup();
        if !slots.is_empty() {
            self.desc_race = Some((
                Mutex::new(Some(super::table_image_trace::PendingBatchUse::new(shader, slots))),
                shared,
            ));
        }
    }

    pub(super) fn note_read_images(&self, mut note: impl FnMut(&Arc<Image>)) {
        for view in &self.read {
            if let Some(image) = view.resident_image() {
                note(&image);
            }
        }
    }

    pub(super) fn note_producers(&self, produced: &mut std::collections::BTreeSet<vk::Image>) {
        produced.extend(self.cleared.iter().map(|image| image.image));
        for view in self.written.iter().chain(self.uploads.iter().map(|(view, _)| view)) {
            if let Some(image) = view.resident_image() {
                produced.insert(image.image);
            }
        }
        for (view, _) in &self.depth_writes {
            if let Some((primary, _)) = &view.depth_storage {
                produced.insert(primary.image);
            }
        }
    }

    pub(super) fn counts(&self) -> (usize, usize, usize) {
        (self.uploads.len(), self.written.len(), self.read.len())
    }

    pub(super) fn has_written(&self) -> bool {
        self.saw_written || !self.written.is_empty() || !self.depth_writes.is_empty()
    }

    /// Publish image layout transitions and GPU-written flags at submission time
    /// so consumer lanes waking on timeline semaphores immediately observe
    /// `is_in_general() == true` and never re-clear producer outputs to zero.
    pub(super) fn publish_layout_state(&self) {
        for image in &self.cleared {
            image.initialize();
        }
        for image in &self.transitioned {
            image.mark_general();
        }
        for (view, _) in &self.depth_writes {
            view.depth_storage.as_ref().unwrap().0.initialize();
        }
        for (view, _) in &self.uploads {
            if let Some(img) = view.resident_image() {
                img.initialize();
            }
        }
        for view in &self.written {
            view.resource.mark_guest_gpu_written();
            if let Some(img) = view.resident_image() {
                img.initialize();
            }
            if let Some(texture) = &view.placed {
                texture.written();
            }
        }
        if let Some((pending, shared)) = &self.desc_race
            && let Some(use_rec) = pending.lock().unwrap_or_else(|e| e.into_inner()).take()
            && let Some(token) = super::table_image_trace::activate_batch_use(use_rec)
        {
            shared.lock().unwrap_or_else(|e| e.into_inner()).retired.push(Keep::DescRace(token));
        }
    }

    pub(super) fn collect_initialized_images(&self, out: &mut Vec<vk::Image>) {
        out.extend(self.cleared.iter().map(|image| image.image));
        out.extend(self.transitioned.iter().map(|image| image.image));
        for (view, _) in &self.depth_writes {
            out.push(view.depth_storage.as_ref().unwrap().0.image);
        }
        for (view, _) in &self.uploads {
            if let Some(img) = view.resident_image() {
                out.push(img.image);
            }
        }
        for view in &self.written {
            if let Some(img) = view.resident_image() {
                out.push(img.image);
            }
        }
    }

    /// After the batch, when submission already published what it wrote.
    pub(super) fn finish(&self) {
        if let Some(pass) = &self.world_pass {
            pass.complete();
        }
    }

    /// After the batch: uploads published, written images hold contents.
    pub(super) fn complete(&self) {
        if let Some(pass) = &self.world_pass {
            pass.complete();
        }
        for image in &self.cleared { image.initialize(); }
        for image in &self.transitioned {
            image.mark_general();
        }
        for (view, _) in &self.depth_writes {
            view.depth_storage.as_ref().unwrap().0.initialize();
        }
        for (view, upload) in &self.uploads {
            view.placed.as_ref().expect("placed upload").complete(upload);
            if let Some(img) = view.resident_image() {
                img.initialize();
            }
        }
        for view in &self.written {
            view.resource.mark_guest_gpu_written();
            if let Some(img) = view.resident_image() {
                img.initialize();
            }
            if let Some(texture) = &view.placed {
                texture.written();
            }
        }
        if let Some((pending, shared)) = &self.desc_race
            && let Some(use_rec) = pending.lock().unwrap_or_else(|e| e.into_inner()).take()
            && let Some(token) = super::table_image_trace::activate_batch_use(use_rec)
        {
            shared.lock().unwrap_or_else(|e| e.into_inner()).retired.push(Keep::DescRace(token));
        }
    }
}

/// Static SPIR-V scan for `DEPTH_UAV_DIRECT`: returns the number of `OpImageWrite`
/// instructions per thread iff the shader is a straight-line (zero loops/switches,
/// at most one conditional bounds check) write-only image shader (zero `OpImageRead`
/// and zero `OpAtomic*`). Returns 0 otherwise.
pub(super) fn static_depth_uav_writes_per_thread(words: &[u32]) -> u32 {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return 0;
    }
    let (mut writes, mut cond_branches) = (0u32, 0u32);
    let mut i = 5usize;
    while i < words.len() {
        let header = words[i];
        let len = (header >> 16) as usize;
        if len == 0 || i + len > words.len() {
            return 0;
        }
        let op = (header & 0xffff) as u16;
        match op {
            98 => return 0,         // OpImageRead
            99 => writes += 1,      // OpImageWrite
            227..=244 => return 0,  // OpAtomic*
            246 => return 0,        // OpLoopMerge
            250 => {
                cond_branches += 1;
                if cond_branches > 1 {
                    return 0;
                }
            }
            251 => return 0,        // OpSwitch
            _ => {}
        }
        i += len;
    }
    writes
}

/// Depth and storage formats are in distinct Vulkan compatibility classes.
/// Copy through tightly packed depth or stencil bytes on the GPU.
#[allow(clippy::too_many_arguments)]
unsafe fn copy_depth_plane(
    recording: &mut crate::record::Recording<'_>,
    cmd: vk::CommandBuffer,
    primary: &Image,
    alias: &Image,
    aspect: vk::ImageAspectFlags,
    range: vk::ImageSubresourceRange,
    to_depth: bool,
    destination_seen: bool,
) -> Result<()> {
    if crate::live::on(crate::live::Id::DepthUavDirect) {
        let done = if to_depth {
            unsafe {
                crate::depth_write::copy_image_to_depth(
                    cmd,
                    alias,
                    primary,
                    aspect,
                    range,
                    destination_seen,
                )?
            }
        } else {
            let copied = unsafe {
                crate::depth_write::copy_depth_to_alias(
                    cmd,
                    primary,
                    alias,
                    aspect,
                    range,
                    destination_seen,
                )?
            };
            if copied {
                recording.invalidate_compute_state();
            }
            copied
        };
        if done {
            return Ok(());
        }
    }
    use vk::ImageAspectFlags as A;
    let mip = range.base_mip_level;
    let mut region = vk::ImageCopy::default().extent(vk::Extent3D {
        width: (primary.extent.width >> mip).max(1),
        height: (primary.extent.height >> mip).max(1),
        depth: (primary.depth >> mip).max(1),
    });
    let color = vk::ImageSubresourceLayers::default()
        .aspect_mask(A::COLOR)
        .mip_level(mip)
        .base_array_layer(range.base_array_layer)
        .layer_count(range.layer_count);
    let depth = color.aspect_mask(aspect);
    let (src, dst) = if to_depth {
        region = region.src_subresource(color).dst_subresource(depth);
        (alias, primary)
    } else {
        region = region.src_subresource(depth).dst_subresource(color);
        (primary, alias)
    };
    let bytes = super::transfer::plane_texel_bytes(primary.format, aspect);
    unsafe {
        super::transfer::copy_plane(
            recording,
            cmd,
            src,
            dst,
            region,
            bytes,
            (true, destination_seen),
            true,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk::{
        AccessFlags2 as Access, ImageAspectFlags as A, ImageLayout, PipelineStageFlags2 as Stage,
    };

    #[test]
    fn noop_fast_compute_pipeline_compiles_instantly() -> Result<()> {
        let gpu = Gpu::open()?;
        let (set_layout, layout, _, _, _) = create_layout(&gpu, CANONICAL_VIEWS)?;
        let t0 = std::time::Instant::now();
        let pipe = create_noop_compute_pipeline(&gpu, layout)?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(pipe != vk::Pipeline::null());
        println!("noop fast compute pipeline | ms={ms:.3}");
        unsafe {
            gpu.device.destroy_pipeline(pipe, None);
            gpu.buffer_views.forget(&gpu.device, layout);
            gpu.device.destroy_pipeline_layout(layout, None);
            gpu.device.destroy_descriptor_set_layout(set_layout, None);
        }
        Ok(())
    }

    #[test]
    fn static_depth_uav_write_only_classifier() {
        let mk = |ops: &[u16]| -> Vec<u32> {
            let mut w = vec![0x0723_0203, 0x0001_0500, 0, 16, 0];
            for &op in ops {
                w.push((1u32 << 16) | u32::from(op));
            }
            w
        };
        assert_eq!(static_depth_uav_writes_per_thread(&mk(&[99, 99, 99, 99])), 4);
        assert_eq!(static_depth_uav_writes_per_thread(&mk(&[250, 99])), 1);
        assert_eq!(static_depth_uav_writes_per_thread(&mk(&[250, 250, 99])), 0);
        assert_eq!(static_depth_uav_writes_per_thread(&mk(&[98, 99])), 0); // OpImageRead
        assert_eq!(static_depth_uav_writes_per_thread(&mk(&[234, 99])), 0); // OpAtomicIAdd
        assert_eq!(static_depth_uav_writes_per_thread(&mk(&[246, 99])), 0); // OpLoopMerge
        assert_eq!(static_depth_uav_writes_per_thread(&mk(&[251, 99])), 0); // OpSwitch
        assert_eq!(static_depth_uav_writes_per_thread(&mk(&[])), 0);
    }

    #[test]
    fn depth_storage_planes_roundtrip_exact_bytes() -> Result<()> {
        let gpu = Gpu::open()?;
        let d = &gpu.device;
        let extent = vk::Extent3D {
            width: 3,
            height: 5,
            depth: 1,
        };
        let upload = Buffer::new(&gpu, 64, Placement::Mapped)?;
        let readback = Buffer::new(&gpu, 192, Placement::Mapped)?;
        let cases = [
            (53, 53, A::DEPTH, 0, &[0xFF, 0xFF][..], &[0x31, 0xA5][..]),
            (
                19,
                39,
                A::DEPTH,
                0,
                &[0, 0, 0x80, 0x3F],
                &[0x9A, 0x99, 0x19, 0x3F],
            ),
            (118, 53, A::DEPTH, 0, &[0xFF, 0xFF], &[0xCF, 0x25]),
            (118, 60, A::STENCIL, 1, &[0xA7], &[0x53]),
        ];
        let pool = unsafe {
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family),
                None,
            )?
        };
        let cmd = unsafe {
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            )?
        }[0];
        let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None)? };
        for (format, alias_format, aspect, plane, before, after) in cases {
            let primary = Image::new(&gpu, format, vk::ImageType::TYPE_2D, extent, 1, 2, 6)?;
            let alias = primary.storage_plane(plane, alias_format)?;
            let typed = match (alias_format, aspect) {
                (53, _) => vk::Format::R16_UNORM,
                (39, _) => vk::Format::R32_SFLOAT,
                _ => vk::Format::R8_UINT,
            };
            let view_range = alias.range(A::COLOR).base_array_layer(1).layer_count(1);
            let mut usage =
                vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::STORAGE);
            let view = unsafe {
                d.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(alias.image)
                        .format(typed)
                        .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
                        .subresource_range(view_range)
                        .push_next(&mut usage),
                    None,
                )?
            };
            // Copy only layer 1. Layer 0 must retain the original value.
            let layers = vk::ImageSubresourceLayers::default()
                .aspect_mask(aspect)
                .base_array_layer(1)
                .layer_count(1);
            let color_region = vk::BufferImageCopy::default()
                .image_extent(extent)
                .image_subresource(layers.aspect_mask(A::COLOR));
            let range = view_range;
            let bytes = after.len() * 15;
            let mut recording = crate::record::Recording::new(
                d,
                cmd,
                vk::PipelineLayout::null(),
                vk::Pipeline::null(),
                vk::QueryPool::null(),
            );
            let input = upload.mapping().unwrap().as_ptr().cast::<u8>();
            let output = readback.mapping().unwrap().as_ptr().cast::<u8>();
            unsafe {
                for texel in 0..15 {
                    std::ptr::copy_nonoverlapping(
                        after.as_ptr(),
                        input.add(texel * after.len()),
                        after.len(),
                    );
                }
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
                primary.clear_depth(
                    cmd,
                    vk::ClearDepthStencilValue {
                        depth: 1.0,
                        stencil: 0xA7,
                    },
                    primary.range(primary.aspect),
                    false,
                );
                copy_depth_plane(
                    &mut recording,
                    cmd,
                    &primary,
                    &alias,
                    aspect,
                    range,
                    false,
                    false,
                )?;
                let sync = |barriers: &[vk::ImageMemoryBarrier2<'_>]| {
                    d.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().image_memory_barriers(barriers),
                    );
                };
                sync(&[alias.barrier(Stage::COPY, Access::TRANSFER_READ, true)]);
                d.cmd_copy_image_to_buffer(
                    cmd,
                    alias.image,
                    ImageLayout::GENERAL,
                    readback.handle,
                    &[color_region],
                );
                sync(&[alias.barrier(Stage::COPY, Access::TRANSFER_WRITE, true)]);
                d.cmd_copy_buffer_to_image(
                    cmd,
                    upload.handle,
                    alias.image,
                    ImageLayout::GENERAL,
                    &[color_region],
                );
                copy_depth_plane(
                    &mut recording,
                    cmd,
                    &primary,
                    &alias,
                    aspect,
                    range,
                    true,
                    true,
                )?;
                sync(&[primary.barrier(Stage::COPY, Access::TRANSFER_READ, true)]);
                let depth_region = color_region.image_subresource(layers);
                d.cmd_copy_image_to_buffer(
                    cmd,
                    primary.image,
                    ImageLayout::GENERAL,
                    readback.handle,
                    &[
                        depth_region.buffer_offset(64),
                        depth_region
                            .buffer_offset(128)
                            .image_subresource(layers.base_array_layer(0)),
                    ],
                );
                let host_read = [vk::MemoryBarrier2::default()
                    .src_stage_mask(Stage::COPY)
                    .src_access_mask(Access::TRANSFER_WRITE)
                    .dst_stage_mask(Stage::HOST)
                    .dst_access_mask(Access::HOST_READ)];
                d.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().memory_barriers(&host_read),
                );
                d.end_command_buffer(cmd)?;
                let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                d.queue_submit2(
                    gpu.queue,
                    &[vk::SubmitInfo2::default().command_buffer_infos(&commands)],
                    fence,
                )?;
                crate::title::window_wait::vulkan_fence(d, fence)?;
                for texel in std::slice::from_raw_parts(output, bytes).chunks_exact(before.len()) {
                    assert_eq!(texel, before, "primary to storage plane {format}/{plane}");
                }
                for texel in
                    std::slice::from_raw_parts(output.add(64), bytes).chunks_exact(after.len())
                {
                    assert_eq!(texel, after, "storage to primary plane {format}/{plane}");
                }
                for texel in
                    std::slice::from_raw_parts(output.add(128), bytes).chunks_exact(before.len())
                {
                    assert_eq!(texel, before, "untouched layer of {format}/{plane}");
                }
                d.reset_fences(&[fence])?;
                d.reset_command_pool(pool, vk::CommandPoolResetFlags::empty())?;
                d.destroy_image_view(view, None);
            }
        }
        unsafe {
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
        }
        Ok(())
    }

    #[test]
    fn scan_legacy_d16_flags_only_d16_io_shaders() {
        let glsl = u32::from_le_bytes(*b"GLSL");
        let hdr = [0x0723_0203u32, 0x0001_0300, 0, 100, 0];
        let exec_mode = [(6 << 16) | 16, 1, 17, 64, 1, 1];
        let ext_import = [(5 << 16) | 11, 2, glsl, 0, 0];

        // 1) Pure FP16 math (UnpackHalf2x16 without OpImageWrite): must NOT invalidate cache
        let mut pure_fp16 = Vec::new();
        pure_fp16.extend_from_slice(&hdr);
        pure_fp16.extend_from_slice(&ext_import);
        pure_fp16.extend_from_slice(&exec_mode);
        pure_fp16.extend_from_slice(&[(6 << 16) | 12, 10, 20, 2, 62, 30]); // UnpackHalf2x16 -> %20
        pure_fp16.extend_from_slice(&[(5 << 16) | 81, 11, 21, 20, 0]);      // CompositeExtract -> %21
        assert_eq!(scan_legacy_d16_and_local_size(pure_fp16.into_iter()), ([64, 1, 1], false));

        // 2) Legacy d16 store (UnpackHalf2x16 -> Extract -> Construct -> OpImageWrite): MUST invalidate
        let mut legacy_store = Vec::new();
        legacy_store.extend_from_slice(&hdr);
        legacy_store.extend_from_slice(&ext_import);
        legacy_store.extend_from_slice(&exec_mode);
        legacy_store.extend_from_slice(&[(6 << 16) | 12, 10, 20, 2, 62, 30]); // UnpackHalf2x16 -> %20
        legacy_store.extend_from_slice(&[(5 << 16) | 81, 11, 21, 20, 0]);     // Extract -> %21
        legacy_store.extend_from_slice(&[(7 << 16) | 80, 12, 22, 21, 21, 21, 21]); // Construct -> %22
        legacy_store.extend_from_slice(&[(4 << 16) | 99, 40, 41, 22]);        // OpImageWrite(%40, %41, %22)
        assert_eq!(scan_legacy_d16_and_local_size(legacy_store.into_iter()), ([64, 1, 1], true));

        // 3) Legacy d16 load (OpImageRead -> Extract -> Construct -> PackHalf2x16): MUST invalidate
        let mut legacy_load = Vec::new();
        legacy_load.extend_from_slice(&hdr);
        legacy_load.extend_from_slice(&ext_import);
        legacy_load.extend_from_slice(&exec_mode);
        legacy_load.extend_from_slice(&[(5 << 16) | 98, 12, 50, 40, 41]);     // OpImageRead -> %50
        legacy_load.extend_from_slice(&[(5 << 16) | 81, 11, 51, 50, 0]);      // Extract -> %51
        legacy_load.extend_from_slice(&[(5 << 16) | 80, 10, 52, 51, 51]);     // Construct -> %52
        legacy_load.extend_from_slice(&[(6 << 16) | 12, 13, 53, 2, 58, 52]);  // PackHalf2x16(%52)
        assert_eq!(scan_legacy_d16_and_local_size(legacy_load.into_iter()), ([64, 1, 1], true));
    }

    #[test]
    fn mesh_replay_buffer_effects_ignores_private_header_stores() {
        use crate::spirv::words::op;
        let inst = |opcode: u16, ops: &[u32]| -> Vec<u32> {
            let mut v = Vec::with_capacity(1 + ops.len());
            v.push((((1 + ops.len()) as u32) << 16) | u32::from(opcode));
            v.extend_from_slice(ops);
            v
        };
        // Synthetic mesh replay SPIR-V:
        // %1 = u32, %2 = u64, %3 = v2u32, %4 = ptr PushConstant u32,
        // %5 = ptr PhysicalStorageBuffer u32, %6 = push var,
        // %7 = const 0, %8 = const 30 (HEADER), %9 = const 31, %10 = const 16 (u64),
        // %11..%14 = load lo/hi from PushConstant[30..31],
        // %15 = OpCompositeConstruct(%12, %14), %16 = OpBitcast u64 %15 (header),
        // %17 = OpIAdd u64 (%16, %10) (header + 16), %18 = ConvertUToPtr %17,
        // %19 = OpLoad lo, %20 = OpLoad hi, %21 = Construct, %22 = Bitcast (vertices_base),
        // %23 = OpIAdd u64 (%22, %10), %24 = ConvertUToPtr %23,
        // OpStore %24 %7
        let mut base = vec![0x0723_0203u32, 0x0001_0500, 0, 40, 0];
        base.extend(inst(op::TYPE_INT, &[1, 32, 0]));
        base.extend(inst(op::TYPE_INT, &[2, 64, 0]));
        base.extend(inst(op::TYPE_VECTOR, &[3, 1, 2]));
        base.extend(inst(op::TYPE_POINTER, &[4, 9, 1])); // PushConstant
        base.extend(inst(op::TYPE_POINTER, &[5, 5349, 1])); // PhysicalStorageBuffer
        base.extend(inst(op::VARIABLE, &[4, 6, 9])); // push var
        base.extend(inst(op::CONSTANT, &[1, 7, 0]));
        base.extend(inst(op::CONSTANT, &[1, 8, crate::spirv::lower::mesh::HEADER]));
        base.extend(inst(op::CONSTANT, &[1, 9, 31]));
        base.extend(inst(op::CONSTANT, &[2, 10, 16, 0]));
        base.extend(inst(op::ACCESS_CHAIN, &[4, 11, 6, 7, 8]));
        base.extend(inst(op::LOAD, &[1, 12, 11]));
        base.extend(inst(op::ACCESS_CHAIN, &[4, 13, 6, 7, 9]));
        base.extend(inst(op::LOAD, &[1, 14, 13]));
        base.extend(inst(op::COMPOSITE_CONSTRUCT, &[3, 15, 12, 14]));
        base.extend(inst(op::BITCAST, &[2, 16, 15]));
        base.extend(inst(op::I_ADD, &[2, 17, 16, 10]));
        base.extend(inst(op::CONVERT_U_TO_PTR, &[5, 18, 17]));
        base.extend(inst(op::LOAD, &[1, 19, 18]));
        base.extend(inst(op::LOAD, &[1, 20, 18]));
        base.extend(inst(op::COMPOSITE_CONSTRUCT, &[3, 21, 19, 20]));
        base.extend(inst(op::BITCAST, &[2, 22, 21]));
        base.extend(inst(op::I_ADD, &[2, 23, 22, 10]));
        base.extend(inst(op::CONVERT_U_TO_PTR, &[5, 24, 23]));
        base.extend(inst(op::STORE, &[24, 7]));

        // Private replay stores only: raw=false when is_mesh_replay=true, raw=true when false.
        let replay_fx = BufferEffects::from_spirv(&base, true);
        assert!(!replay_fx.raw && !replay_fx.typed && !replay_fx.image && replay_fx.physical_stores == 0);
        let non_replay_fx = BufferEffects::from_spirv(&base, false);
        assert!(non_replay_fx.raw && non_replay_fx.physical_stores == 1);

        // Adding a store through a non-header PhysicalStorageBuffer pointer (e.g. title UAV)
        // MUST still set raw=true even when is_mesh_replay=true.
        let mut with_title_uav = base.clone();
        with_title_uav.extend(inst(op::CONSTANT, &[1, 25, 4])); // push word 4 (root descriptor)
        with_title_uav.extend(inst(op::ACCESS_CHAIN, &[4, 26, 6, 7, 25]));
        with_title_uav.extend(inst(op::LOAD, &[1, 27, 26]));
        with_title_uav.extend(inst(op::COMPOSITE_CONSTRUCT, &[3, 28, 27, 27]));
        with_title_uav.extend(inst(op::BITCAST, &[2, 29, 28]));
        with_title_uav.extend(inst(op::CONVERT_U_TO_PTR, &[5, 30, 29]));
        with_title_uav.extend(inst(op::STORE, &[30, 7]));
        let uav_fx = BufferEffects::from_spirv(&with_title_uav, true);
        assert!(uav_fx.raw && uav_fx.physical_stores == 1);

        // Atomic ops on physical storage buffer pointers are never skipped.
        let mut with_atomic = base;
        with_atomic.extend(inst(234, &[1, 31, 24, 7, 7, 7])); // OpAtomicIAdd on %24
        let atomic_fx = BufferEffects::from_spirv(&with_atomic, true);
        assert!(atomic_fx.raw && atomic_fx.physical_stores == 1);
    }

    #[test]
    fn polaris_tiled_lighting_hw_probe() -> Result<()> {
        let scratch = std::path::Path::new(r"C:\dumps");
        let load_spv = |name: &str| -> Result<Vec<u32>> {
            let bytes = std::fs::read(scratch.join(name))?;
            Ok(bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
        };
        let gpu = Gpu::open()?;
        let d = &gpu.device;
        let extent = vk::Extent3D { width: 4, height: 4, depth: 1 };
        // 1) R32_UINT 2D image (dxgi 42)
        let r32u = Image::new(&gpu, 42, vk::ImageType::TYPE_2D, extent, 1, 1, 4)?;
        // 2) D16_UNORM_S8_UINT (dxgi 118) + R16_UNORM storage plane (alias base 53 -> R16_SFLOAT, view R16_UNORM)
        let d16 = Image::new(&gpu, 118, vk::ImageType::TYPE_2D, extent, 1, 1, 6)?;
        let d16_alias = d16.storage_plane(0, 53)?;
        // 3) R16G16B16A16_SFLOAT color target (dxgi 10)
        let hdr = Image::new(&gpu, 10, vk::ImageType::TYPE_2D, extent, 1, 1, 5)?;

        let out_ssbo = Buffer::new(&gpu, 64, Placement::Mapped)?;
        let rb_r32u = Buffer::new(&gpu, 64, Placement::Mapped)?;
        let rb_d16 = Buffer::new(&gpu, 64, Placement::Mapped)?;
        let rb_hdr = Buffer::new(&gpu, 256, Placement::Mapped)?;

        let mk_view = |img: &Image, fmt: vk::Format, aspect: A, usage: vk::ImageUsageFlags| -> Result<vk::ImageView> {
            let mut u = vk::ImageViewUsageCreateInfo::default().usage(usage);
            let range = img.range(aspect);
            Ok(unsafe {
                d.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(img.image)
                        .format(fmt)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .subresource_range(range)
                        .push_next(&mut u),
                    None,
                )?
            })
        };
        let v_r32u_uav = mk_view(&r32u, vk::Format::R32_UINT, A::COLOR, vk::ImageUsageFlags::STORAGE)?;
        let v_r32u_srv = mk_view(&r32u, vk::Format::R32_UINT, A::COLOR, vk::ImageUsageFlags::SAMPLED)?;
        let v_r16_uav = mk_view(&d16_alias, vk::Format::R16_UNORM, A::COLOR, vk::ImageUsageFlags::STORAGE)?;
        let v_d16_dsv = mk_view(&d16, vk::Format::D16_UNORM_S8_UINT, A::DEPTH | A::STENCIL, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)?;
        let v_hdr_rtv = mk_view(&hdr, vk::Format::R16G16B16A16_SFLOAT, A::COLOR, vk::ImageUsageFlags::COLOR_ATTACHMENT)?;

        // Descriptor set layouts & pools
        let b_write = [
            vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default().binding(1).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let b_read = [
            vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default().binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let dsl_w = unsafe { d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&b_write), None)? };
        let dsl_r = unsafe { d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&b_read), None)? };
        let pl_w = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[dsl_w]), None)? };
        let pl_r = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[dsl_r]), None)? };
        let pl_g = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)? };

        let sizes = [
            vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: 4 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: 4 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 4 },
        ];
        let dpool = unsafe { d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(4).pool_sizes(&sizes), None)? };
        let sets = unsafe { d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(dpool).set_layouts(&[dsl_w, dsl_r]))? };
        let (set_w, set_r) = (sets[0], sets[1]);

        let ii0 = [vk::DescriptorImageInfo::default().image_view(v_r32u_uav).image_layout(ImageLayout::GENERAL)];
        let ii1 = [vk::DescriptorImageInfo::default().image_view(v_r16_uav).image_layout(ImageLayout::GENERAL)];
        let ii2 = [vk::DescriptorImageInfo::default().image_view(v_r32u_srv).image_layout(ImageLayout::GENERAL)];
        let bi = [vk::DescriptorBufferInfo::default().buffer(out_ssbo.handle).offset(0).range(64)];
        let writes = [
            vk::WriteDescriptorSet::default().dst_set(set_w).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&ii0),
            vk::WriteDescriptorSet::default().dst_set(set_w).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&ii1),
            vk::WriteDescriptorSet::default().dst_set(set_r).dst_binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&ii2),
            vk::WriteDescriptorSet::default().dst_set(set_r).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi),
        ];
        unsafe { d.update_descriptor_sets(&writes, &[]) };

        let mk_mod = |name: &str| -> Result<vk::ShaderModule> {
            let words = load_spv(name)?;
            Ok(unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)? })
        };
        let m_cw = mk_mod("hw_cs_write.spv")?;
        let m_cr = mk_mod("hw_cs_read.spv")?;
        let m_vs = mk_mod("hw_vs.spv")?;
        let m_ps = mk_mod("hw_ps.spv")?;
        let p_cw = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().layout(pl_w).stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m_cw).name(c"main"))], None) }.map_err(|e| anyhow::anyhow!("{e:?}"))?[0];
        let p_cr = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().layout(pl_r).stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m_cr).name(c"main"))], None) }.map_err(|e| anyhow::anyhow!("{e:?}"))?[0];

        let stages = [
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(m_vs).name(c"main"),
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(m_ps).name(c"main"),
        ];
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp_state = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let rast = vk::PipelineRasterizationStateCreateInfo::default().polygon_mode(vk::PolygonMode::FILL).cull_mode(vk::CullModeFlags::NONE).front_face(vk::FrontFace::COUNTER_CLOCKWISE).line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let ds = vk::PipelineDepthStencilStateCreateInfo::default().depth_test_enable(true).depth_write_enable(false).depth_compare_op(vk::CompareOp::EQUAL);
        let ba = [vk::PipelineColorBlendAttachmentState::default().blend_enable(false).color_write_mask(vk::ColorComponentFlags::RGBA)];
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&ba);
        let dyns = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dyn_ci = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyns);
        let c_fmts = [vk::Format::R16G16B16A16_SFLOAT];
        let mut rend = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&c_fmts).depth_attachment_format(vk::Format::D16_UNORM_S8_UINT).stencil_attachment_format(vk::Format::D16_UNORM_S8_UINT);
        let p_gfx = unsafe {
            d.create_graphics_pipelines(vk::PipelineCache::null(), &[vk::GraphicsPipelineCreateInfo::default().stages(&stages).vertex_input_state(&vi).input_assembly_state(&ia).viewport_state(&vp_state).rasterization_state(&rast).multisample_state(&ms).depth_stencil_state(&ds).color_blend_state(&cb).dynamic_state(&dyn_ci).layout(pl_g).push_next(&mut rend)], None)
        }.map_err(|e| anyhow::anyhow!("{e:?}"))?[0];

        let pool = unsafe { d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)? };
        let cmd = unsafe { d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))? }[0];
        let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None)? };

        let mut recording = crate::record::Recording::new(d, cmd, vk::PipelineLayout::null(), vk::Pipeline::null(), vk::QueryPool::null());
        unsafe {
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            let init = [
                r32u.barrier(Stage::COMPUTE_SHADER, Access::SHADER_STORAGE_WRITE, false),
                d16_alias.barrier(Stage::COMPUTE_SHADER, Access::SHADER_STORAGE_WRITE, false),
            ];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&init));
            hdr.initialize_zero(cmd);
            d16.clear_depth(cmd, vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 }, d16.range(d16.aspect), false);

            // CS write
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, p_cw);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pl_w, 0, &[set_w], &[]);
            d.cmd_dispatch(cmd, 1, 1, 1);

            // Barrier + CS read
            let b1 = [r32u.barrier(Stage::COMPUTE_SHADER | Stage::COPY, Access::SHADER_SAMPLED_READ | Access::TRANSFER_READ, true)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b1));
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, p_cr);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pl_r, 0, &[set_r], &[]);
            d.cmd_dispatch(cmd, 1, 1, 1);

            // Copy d16_alias -> d16 via copy_depth_plane
            copy_depth_plane(&mut recording, cmd, &d16, &d16_alias, A::DEPTH, d16_alias.range(A::COLOR), true, true)?;

            // Graphics pass with depth op=EQUAL and negative-height viewport
            let b2 = [
                d16.barrier(Stage::EARLY_FRAGMENT_TESTS | Stage::LATE_FRAGMENT_TESTS, Access::DEPTH_STENCIL_ATTACHMENT_READ, true),
                hdr.barrier(Stage::COLOR_ATTACHMENT_OUTPUT, Access::COLOR_ATTACHMENT_WRITE, true),
            ];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b2));
            let c_att = [vk::RenderingAttachmentInfo::default().image_view(v_hdr_rtv).image_layout(ImageLayout::GENERAL).load_op(vk::AttachmentLoadOp::LOAD).store_op(vk::AttachmentStoreOp::STORE)];
            let d_att = vk::RenderingAttachmentInfo::default().image_view(v_d16_dsv).image_layout(ImageLayout::GENERAL).load_op(vk::AttachmentLoadOp::LOAD).store_op(vk::AttachmentStoreOp::STORE);
            d.cmd_begin_rendering(cmd, &vk::RenderingInfo::default().layer_count(1).color_attachments(&c_att).depth_attachment(&d_att).stencil_attachment(&d_att).render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: 4, height: 4 } }));
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, p_gfx);
            d.cmd_set_viewport(cmd, 0, &[vk::Viewport { x: 0.0, y: 4.0, width: 4.0, height: -4.0, min_depth: 0.0, max_depth: 1.0 }]);
            d.cmd_set_scissor(cmd, 0, &[vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: 4, height: 4 } }]);
            d.cmd_draw(cmd, 3, 1, 0, 0);
            d.cmd_end_rendering(cmd);

            // Readbacks
            let b3 = [
                r32u.barrier(Stage::COPY, Access::TRANSFER_READ, true),
                d16.barrier(Stage::COPY, Access::TRANSFER_READ, true),
                hdr.barrier(Stage::COPY, Access::TRANSFER_READ, true),
            ];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b3));
            let reg_c = vk::BufferImageCopy::default().image_extent(extent).image_subresource(vk::ImageSubresourceLayers { aspect_mask: A::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 });
            let reg_d = vk::BufferImageCopy::default().image_extent(extent).image_subresource(vk::ImageSubresourceLayers { aspect_mask: A::DEPTH, mip_level: 0, base_array_layer: 0, layer_count: 1 });
            d.cmd_copy_image_to_buffer(cmd, r32u.image, ImageLayout::GENERAL, rb_r32u.handle, &[reg_c]);
            d.cmd_copy_image_to_buffer(cmd, d16.image, ImageLayout::GENERAL, rb_d16.handle, &[reg_d]);
            d.cmd_copy_image_to_buffer(cmd, hdr.image, ImageLayout::GENERAL, rb_hdr.handle, &[reg_c]);
            let host = [vk::MemoryBarrier2::default().src_stage_mask(Stage::ALL_COMMANDS).src_access_mask(Access::MEMORY_WRITE).dst_stage_mask(Stage::HOST).dst_access_mask(Access::HOST_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&host));
            d.end_command_buffer(cmd)?;
            let ci = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&ci)], fence)?;
            d.wait_for_fences(&[fence], true, u64::MAX)?;

            let r32u_mem = *rb_r32u.mapping().unwrap().as_ptr().cast::<u32>();
            let r32u_fetched = *out_ssbo.mapping().unwrap().as_ptr().cast::<u32>();
            let d16_mem = *rb_d16.mapping().unwrap().as_ptr().cast::<u16>();
            let hdr_px = *rb_hdr.mapping().unwrap().as_ptr().cast::<[u16; 4]>();
            eprintln!("POLARIS HW PROBE | r32u_mem={r32u_mem:#x} (expect 0x21) r32u_fetched={r32u_fetched:#x} (expect 0x21) d16_mem={d16_mem} (expect 5) hdr_px={hdr_px:#x?} (expect [0x3c00,0x3800,0x3400,0x3c00])");
            assert_eq!(r32u_mem, 33, "OpImageWrite float->R32_UINT failed!");
            assert_eq!(r32u_fetched, 33, "OpImageFetch float<-R32_UINT failed!");
            assert_eq!(d16_mem, 5, "R16_UNORM -> copy_depth_plane -> D16_UNORM_S8_UINT failed!");
            assert_eq!(hdr_px, [0x3c00, 0x3800, 0x3400, 0x3c00], "D16_UNORM_S8_UINT depth op=EQUAL failed!");
        }
        Ok(())
    }

    #[test]
    fn constant_desc_enables_comparison_filter_for_shadow_samplers() {
        // Real GTA VI constant shadow samplers from samplers.txt:
        // 30b6: LESS_EQUAL (4), trilinear (0x15 -> 0x95), clamp-to-border opaque white
        let shadow_border = constant_desc([0x30b6, 0x00c0_0000, 0x1850_0000, 0x8000_0000]);
        assert_eq!(shadow_border[0], 0x95, "30b6 must set comparison filter bit 0x80");
        assert_eq!(shadow_border[6], 4, "30b6 comparison func must be LESS_EQUAL (4)");
        assert_eq!(shadow_border[1], 4, "30b6 U address must be CLAMP_TO_BORDER");
        assert_eq!(f32::from_bits(shadow_border[7]), 1.0, "30b6 border must be opaque white");

        // 3092: LESS_EQUAL (4), trilinear (0x15 -> 0x95), clamp-to-edge
        let shadow_clamp = constant_desc([0x3092, 0x00c0_0000, 0x1850_0000, 0x0]);
        assert_eq!(shadow_clamp[0], 0x95, "3092 must set comparison filter bit 0x80");
        assert_eq!(shadow_clamp[6], 4, "3092 comparison func must be LESS_EQUAL (4)");

        // Regular samplers (comparison=NEVER=1) must NOT set 0x80.
        let linear = constant_desc([0x0092, 0x00c0_0000, 0x1850_0000, 0x0]);
        assert_eq!(linear[0] & 0x180, 0, "regular linear sampler must not enable comparison");
        assert_eq!(linear[6], 1);

        // Min-reduction sampler with depth_compare bits set must keep MIN (0x100), not overwrite with 0x80.
        let min_red = constant_desc([0x2000_3003, 0x00ff_f000, 0x1850_0000, 0x8000_0000]);
        assert_eq!(min_red[0] & 0x180, 0x100, "MIN reduction sampler must preserve 0x100");
    }

    /// End-to-end RX 580 test matching GTA VI's sun shadow pipeline:
    /// depth-only D16_UNORM pass (`dxgi=53`, `flags=0x800002`, `ps=none`,
    /// `depthClampEnable=true`, `CompareOp::LESS`) -> `D16_UNORM` depth-aspect
    /// SRV in `GENERAL` layout -> compute `OpImageSampleDrefExplicitLod` with
    /// `OpTypeImage(..., depth=0, ...)` and constant sampler `30b6`.
    #[test]
    fn sun_shadow_d16_compare_and_depth_clamp_on_rx580() -> Result<()> {
        use crate::gpu::Gpu;
        use crate::image::Image;
        use crate::memory::{Buffer, Placement};
        use crate::spirv::words::{Module, Type, op};
        use vk::{AccessFlags2 as Access, ImageAspectFlags as A, ImageLayout, PipelineStageFlags2 as Stage};

        let gpu = Gpu::open()?;
        assert!(gpu.depth_clamp, "RX 580 must enable depth_clamp");
        let d = &gpu.device;
        let extent = vk::Extent3D { width: 8, height: 8, depth: 1 };

        // 1) D16_UNORM shadow atlas (dxgi=53, flags=0x800002 -> D16_UNORM, DEPTH)
        let shadow = Image::new(&gpu, 53, vk::ImageType::TYPE_2D, extent, 1, 1, 0x800002)?;
        assert_eq!(shadow.format, vk::Format::D16_UNORM);
        assert_eq!(shadow.aspect, A::DEPTH);

        let dsv = unsafe {
            let mut u = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT);
            d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(shadow.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::D16_UNORM)
                    .subresource_range(shadow.range(A::DEPTH))
                    .push_next(&mut u),
                None,
            )?
        };
        let srv = unsafe {
            let mut u = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::SAMPLED);
            d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(shadow.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::D16_UNORM)
                    .subresource_range(shadow.range(A::DEPTH))
                    .push_next(&mut u),
                None,
            )?
        };

        // Create sampler from constant_desc(30b6) using the exact same decode path
        let desc_30b6 = constant_desc([0x30b6, 0x00c0_0000, 0x1850_0000, 0x8000_0000]);
        assert_eq!(desc_30b6[0] & 0x180, 0x80);
        let samp_cmp = unsafe {
            d.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_BORDER)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_BORDER)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .border_color(vk::BorderColor::FLOAT_OPAQUE_WHITE)
                    .compare_enable(true)
                    .compare_op(vk::CompareOp::from_raw(desc_30b6[6].saturating_sub(1) as i32)),
                None,
            )?
        };

        // Depth-only vertex shader drawing 2 full-quad triangles (6 verts via VertexIndex):
        //   tri 0 (left half x in [-1, 0], y in [-1, 1]): z = 0.25
        //   tri 1 (top-right x in [0, 1], y in [0, 1] with flipped viewport -> top y=0..4): z = -0.5 (behind near plane -> clamps to 0.0!)
        let vs_words = {
            let mut m = Module::new();
            m.capability(1); // Shader
            let void = m.ty(Type::Void);
            let f32t = m.f32();
            let u32t = m.u32();
            let fvec4 = m.vec(f32t, 4);
            let k6 = m.const_u32(6);
            let a6 = m.declare(op::TYPE_ARRAY, &[fvec4, k6]);
            let fn_ty = m.ty(Type::Function(void));
            let vi_ptr = m.ty(Type::Pointer(1, u32t));
            let vi_var = m.variable(vi_ptr, 1);
            m.decorate(vi_var, &[11, 42]); // BuiltIn VertexIndex
            let pos_ptr = m.ty(Type::Pointer(3, fvec4));
            let pos_var = m.variable(pos_ptr, 3);
            m.decorate(pos_var, &[11, 0]); // BuiltIn Position
            let c = |m: &mut Module, x: f32, y: f32, z: f32| {
                let cx = m.const_f32(x);
                let cy = m.const_f32(y);
                let cz = m.const_f32(z);
                let cw = m.const_f32(1.0);
                m.composite(fvec4, &[cx, cy, cz, cw])
            };
            // Left half: covers x in [-1, 0], y in [-1, 1] at z = 0.25
            let v0 = c(&mut m, -1.0, -1.0, 0.25);
            let v1 = c(&mut m, 0.0, -1.0, 0.25);
            let v2 = c(&mut m, -1.0, 3.0, 0.25);
            // Top-right (viewport y=8, h=-8 flips NDC +y -> screen y=0): x in [0, 1], y in [0, 1], z = -0.5
            let v3 = c(&mut m, 0.0, 0.0, -0.5);
            let v4 = c(&mut m, 2.0, 0.0, -0.5);
            let v5 = c(&mut m, 0.0, 2.0, -0.5);
            let arr_const = m.composite(a6, &[v0, v1, v2, v3, v4, v5]);
            let priv_arr_ptr = m.ty(Type::Pointer(6, a6));
            let priv_elem_ptr = m.ty(Type::Pointer(6, fvec4));
            let arr_var = m.variable_init(priv_arr_ptr, 6, arr_const);
            let f = m.value(op::FUNCTION, void, &[0, fn_ty]);
            let lbl = m.id();
            m.label(lbl);
            let idx = m.value(op::LOAD, u32t, &[vi_var]);
            let ep = m.value(op::ACCESS_CHAIN, priv_elem_ptr, &[arr_var, idx]);
            let pos = m.value(op::LOAD, fvec4, &[ep]);
            m.emit(op::STORE, &[pos_var, pos]);
            m.emit(op::RETURN, &[]);
            m.emit(op::FUNCTION_END, &[]);
            m.entry_point(0, f, "main", &[vi_var, pos_var]);
            m.finish(0, 1)
        };

        // Compute shader using exact valu.rs SPIR-V shape:
        // OpTypeImage(f32, 2D, depth=0, arrayed=0, ms=0, sampled=1, Unknown)
        // + OpSampledImage + OpImageSampleDrefExplicitLod(..., 0x2, 0.0)
        let cs_words = {
            let mut m = Module::new();
            m.capability(1); // Shader
            let void = m.ty(Type::Void);
            let f32t = m.f32();
            let fvec2 = m.vec(f32t, 2);
            let img_ty = m.ty(Type::Image(f32t, 1, 0, 0, 0, 1, 0)); // depth = 0 just like valu.rs!
            let samp_ty = m.ty(Type::Sampler);
            let si_ty = m.ty(Type::SampledImage(img_ty));
            let p_img = m.ty(Type::Pointer(0, img_ty));
            let p_samp = m.ty(Type::Pointer(0, samp_ty));
            let v_img = m.variable(p_img, 0);
            m.decorate(v_img, &[34, 0]);
            m.decorate(v_img, &[33, 0]);
            let v_samp = m.variable(p_samp, 0);
            m.decorate(v_samp, &[34, 0]);
            m.decorate(v_samp, &[33, 1]);

            let out_arr = m.ty(Type::RuntimeArray(f32t));
            m.decorate(out_arr, &[6, 4]);
            let out_blk = m.declare(op::TYPE_STRUCT, &[out_arr]);
            m.decorate(out_blk, &[2]);
            m.member_decorate(out_blk, 0, &[35, 0]);
            let p_blk = m.ty(Type::Pointer(12, out_blk));
            let v_out = m.variable(p_blk, 12);
            m.decorate(v_out, &[34, 0]);
            m.decorate(v_out, &[33, 2]);
            let p_f32 = m.ty(Type::Pointer(12, f32t));

            let fn_ty = m.ty(Type::Function(void));
            let f = m.value(op::FUNCTION, void, &[0, fn_ty]);
            let lbl = m.id();
            m.label(lbl);
            let img = m.value(op::LOAD, img_ty, &[v_img]);
            let samp = m.value(op::LOAD, samp_ty, &[v_samp]);
            let combined = m.value(op::SAMPLED_IMAGE, si_ty, &[img, samp]);
            let lod0 = m.const_f32(0.0);
            let z0 = m.const_u32(0);
            let probes: [(f32, f32, f32); 5] = [
                (0.25, 0.50, 0.50), // hit z=0.25, dref=0.50 -> 0.50 <= 0.25 -> 0.0 (shadow)
                (0.25, 0.50, 0.10), // hit z=0.25, dref=0.10 -> 0.10 <= 0.25 -> 1.0 (lit)
                (0.75, 0.75, 0.50), // miss (z=1.0), dref=0.50 -> 0.50 <= 1.00 -> 1.0 (lit)
                (0.75, 0.25, 0.50), // clamped z=-0.5->0.0, dref=0.50 -> 0.50 <= 0.0 -> 0.0 (shadow)
                (1.50, 1.50, 0.50), // outside UV (opaque white border 1.0), dref=0.50 -> 1.0 (lit)
            ];
            for (idx, (u, v, dref)) in probes.iter().enumerate() {
                let cu = m.const_f32(*u);
                let cv = m.const_f32(*v);
                let uv = m.value(op::COMPOSITE_CONSTRUCT, fvec2, &[cu, cv]);
                let cd = m.const_f32(*dref);
                let res = m.value(op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD, f32t, &[combined, uv, cd, 0x2, lod0]);
                let ci = m.const_u32(idx as u32);
                let dst = m.value(op::ACCESS_CHAIN, p_f32, &[v_out, z0, ci]);
                m.emit(op::STORE, &[dst, res]);
            }
            m.emit(op::RETURN, &[]);
            m.emit(op::FUNCTION_END, &[]);
            m.entry_point(5, f, "main", &[]);
            m.execution_mode(f, &[17, 1, 1, 1]);
            m.finish(0, 1)
        };

        let vs_mod = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vs_words), None)? };
        let cs_mod = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&cs_words), None)? };
        let pl_gfx = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)? };

        let ds_bindings = [
            vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default().binding(1).descriptor_type(vk::DescriptorType::SAMPLER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default().binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let dsl_cs = unsafe { d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&ds_bindings), None)? };
        let pl_cs = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[dsl_cs]), None)? };
        let dpool = unsafe {
            d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&[
                        vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: 1 },
                        vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLER, descriptor_count: 1 },
                        vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 1 },
                    ]),
                None,
            )?
        };
        let dset = unsafe { d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(dpool).set_layouts(&[dsl_cs]))? }[0];

        let out_buf = Buffer::new(&gpu, 64, Placement::Mapped)?;
        let img_info = [vk::DescriptorImageInfo::default().image_view(srv).image_layout(ImageLayout::GENERAL)];
        let samp_info = [vk::DescriptorImageInfo::default().sampler(samp_cmp)];
        let buf_info = [vk::DescriptorBufferInfo::default().buffer(out_buf.handle).range(64)];
        unsafe {
            d.update_descriptor_sets(
                &[
                    vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&img_info),
                    vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(1).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&samp_info),
                    vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&buf_info),
                ],
                &[],
            );
        }

        // Depth-only graphics pipeline (ps=none, depthClampEnable=true, CompareOp::LESS)
        let entry = c"main";
        let g_stages = [vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vs_mod).name(entry)];
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let rast = vk::PipelineRasterizationStateCreateInfo::default()
            .depth_clamp_enable(true)
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let ds = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::LESS);
        let cb = vk::PipelineColorBlendStateCreateInfo::default();
        let dyn_st = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dyn_ci = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_st);
        let mut rend = vk::PipelineRenderingCreateInfo::default().depth_attachment_format(vk::Format::D16_UNORM);
        let p_gfx = unsafe {
            d.create_graphics_pipelines(
                vk::PipelineCache::null(),
                &[vk::GraphicsPipelineCreateInfo::default()
                    .stages(&g_stages)
                    .vertex_input_state(&vi)
                    .input_assembly_state(&ia)
                    .viewport_state(&vp)
                    .rasterization_state(&rast)
                    .multisample_state(&ms)
                    .depth_stencil_state(&ds)
                    .color_blend_state(&cb)
                    .dynamic_state(&dyn_ci)
                    .layout(pl_gfx)
                    .push_next(&mut rend)],
                None,
            )
        }.map_err(|e| anyhow::anyhow!("{e:?}"))?[0];

        let p_cs = unsafe {
            d.create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default()
                    .stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(cs_mod).name(entry))
                    .layout(pl_cs)],
                None,
            )
        }.map_err(|e| anyhow::anyhow!("{e:?}"))?[0];

        let cpool = unsafe { d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)? };
        let cmd = unsafe { d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cpool).command_buffer_count(1))? }[0];
        let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None)? };

        unsafe {
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            shadow.clear_depth(cmd, vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 }, shadow.range(A::DEPTH), false);
            let b_draw = [shadow.barrier(Stage::EARLY_FRAGMENT_TESTS | Stage::LATE_FRAGMENT_TESTS, Access::DEPTH_STENCIL_ATTACHMENT_READ | Access::DEPTH_STENCIL_ATTACHMENT_WRITE, true)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b_draw));
            let d_att = vk::RenderingAttachmentInfo::default()
                .image_view(dsv)
                .image_layout(ImageLayout::GENERAL)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE);
            d.cmd_begin_rendering(
                cmd,
                &vk::RenderingInfo::default()
                    .layer_count(1)
                    .depth_attachment(&d_att)
                    .render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: 8, height: 8 } }),
            );
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, p_gfx);
            d.cmd_set_viewport(cmd, 0, &[vk::Viewport { x: 0.0, y: 8.0, width: 8.0, height: -8.0, min_depth: 0.0, max_depth: 1.0 }]);
            d.cmd_set_scissor(cmd, 0, &[vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: 8, height: 8 } }]);
            d.cmd_draw(cmd, 6, 1, 0, 0);
            d.cmd_end_rendering(cmd);

            // As a title barrier (core2 `full_barrier`). With OLDWOLF_DEPTH_HIZ=1 a barrier on the
            // image alone, or one that names depth writes only, leaves the draws unseen on AMD 25.8.1.
            let b_cs = [vk::MemoryBarrier2::default()
                .src_stage_mask(Stage::ALL_COMMANDS)
                .src_access_mask(Access::MEMORY_WRITE)
                .dst_stage_mask(Stage::ALL_COMMANDS)
                .dst_access_mask(Access::MEMORY_READ | Access::MEMORY_WRITE)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b_cs));
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, p_cs);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pl_cs, 0, &[dset], &[]);
            d.cmd_dispatch(cmd, 1, 1, 1);

            let host = [vk::MemoryBarrier2::default()
                .src_stage_mask(Stage::COMPUTE_SHADER)
                .src_access_mask(crate::gpu::SHADER_WRITES)
                .dst_stage_mask(Stage::HOST)
                .dst_access_mask(Access::HOST_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&host));
            d.end_command_buffer(cmd)?;
            let ci = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&ci)], fence)?;
            d.wait_for_fences(&[fence], true, u64::MAX)?;

            let out = *out_buf.mapping().unwrap().as_ptr().cast::<[f32; 5]>();
            eprintln!("SUN SHADOW RX580 PROBE | results={out:?} (expect [0.0, 1.0, 1.0, 0.0, 1.0])");
            assert_eq!(out[0], 0.0, "caster z=0.25 with dref=0.50 must be in shadow (0.0)");
            assert_eq!(out[1], 1.0, "caster z=0.25 with dref=0.10 must be lit (1.0)");
            assert_eq!(out[2], 1.0, "cleared z=1.00 with dref=0.50 must be lit (1.0)");
            assert_eq!(out[3], 0.0, "near-clamped z=-0.5->0.0 with dref=0.50 must be in shadow (0.0)");
            assert_eq!(out[4], 1.0, "out-of-bounds opaque white border with dref=0.50 must be lit (1.0)");

            d.destroy_fence(fence, None);
            d.destroy_command_pool(cpool, None);
            d.destroy_pipeline(p_cs, None);
            d.destroy_pipeline(p_gfx, None);
            d.destroy_descriptor_pool(dpool, None);
            d.destroy_pipeline_layout(pl_cs, None);
            d.destroy_descriptor_set_layout(dsl_cs, None);
            d.destroy_pipeline_layout(pl_gfx, None);
            d.destroy_shader_module(cs_mod, None);
            d.destroy_shader_module(vs_mod, None);
            d.destroy_sampler(samp_cmp, None);
            d.destroy_image_view(srv, None);
            d.destroy_image_view(dsv, None);
        }
        Ok(())
    }

    #[test]
    fn root_resolve_cache_slot_and_epochs() {
        for i in 0..512u64 {
            let addr = 0x1000_0000 + i * 256;
            assert!(root_cache_slot(addr) < root_cache_slots());
        }
        let e0 = RootCacheEpochs::current();
        assert_eq!(e0, RootCacheEpochs::current());
    }
}

fn shader_prefix_list(var: &str) -> Vec<String> {
    std::env::var(var).ok().map(|v| v.split(',').map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty()).collect()).unwrap_or_default()
}

/// `OLDWOLF_ROOT_COPY_SHADERS=<hash prefix>[,...]`: root SRV/CBV/UAV of these
/// programs never bind title memory in place (host import or direct arena);
/// they read the copy-backing copy. Race test for the vs=0a2ea81c G-buffer
/// submits that run ~3.9 s on the GPU.
fn root_copy_listed(shader: &str) -> bool {
    static LIST: OnceLock<Vec<String>> = OnceLock::new();
    let list = LIST.get_or_init(|| shader_prefix_list("OLDWOLF_ROOT_COPY_SHADERS"));
    !list.is_empty() && list.iter().any(|p| shader.contains(p.as_str()))
}

/// `OLDWOLF_TRACE_ROOT_SOURCE=<hash prefix>[,...]` (and every listed copy
/// shader): log where each root of the program is read from.
fn root_copy_traced(shader: &str) -> bool {
    static LIST: OnceLock<Vec<String>> = OnceLock::new();
    let list = LIST.get_or_init(|| shader_prefix_list("OLDWOLF_TRACE_ROOT_SOURCE"));
    root_copy_listed(shader) || !list.is_empty() && list.iter().any(|p| shader.contains(p.as_str()))
}

#[cfg(test)]
mod slot_table_tests {
    use super::*;
    use std::collections::HashSet;

    /// A view for the table.
    struct Thing(u32, Marks);

    impl Marked for Thing {
        fn marks(&self) -> &Marks {
            &self.1
        }
    }

    type Obj = Arc<Thing>;

    fn things(count: u32) -> Vec<Obj> {
        (0..count).map(|n| Arc::new(Thing(n, Marks::default()))).collect()
    }

    type Table = SlotTable<Obj, Obj, Obj>;

    /// The maps `Bindless` kept per slot before the table, with the same
    /// operations, as the reference.
    #[derive(Default)]
    struct Old {
        image_slots: HashMap<u32, Obj>,
        view_to_slots: HashMap<usize, HashSet<u32>>,
        buffers: HashMap<u32, Obj>,
        copy_slots: HashMap<u32, (u64, u64, u64, bool)>,
        direct_slots: HashMap<u32, (u64, u64, bool)>,
        texel_views: HashMap<u32, Obj>,
        written_views: HashMap<u32, u32>,
    }

    impl Old {
        fn track_image_slot(&mut self, g: u32, view: Option<&Obj>) {
            if view.zip(self.image_slots.get(&g)).is_some_and(|(new, old)| Arc::ptr_eq(new, old)) {
                return;
            }
            if let Some(old) = self.image_slots.remove(&g) {
                let key = Arc::as_ptr(&old).addr();
                if let Some(list) = self.view_to_slots.get_mut(&key) {
                    list.remove(&g);
                    if list.is_empty() {
                        self.view_to_slots.remove(&key);
                    }
                }
            }
            if let Some(v) = view {
                self.image_slots.insert(g, v.clone());
                self.view_to_slots.entry(Arc::as_ptr(v).addr()).or_default().insert(g);
            }
        }

        fn keep(&mut self, g: u32, buffer: Option<Obj>) -> Option<Obj> {
            self.copy_slots.remove(&g);
            self.direct_slots.remove(&g);
            match buffer {
                Some(b) => self.buffers.insert(g, b),
                None => self.buffers.remove(&g),
            }
        }

        fn keep_view(&mut self, g: u32, view: Option<Obj>) -> Option<Obj> {
            match view {
                Some(v) => self.texel_views.insert(g, v),
                None => self.texel_views.remove(&g),
            }
        }

        fn written(&mut self, g: u32, bindings: u32) -> u32 {
            if bindings == 0 { self.written_views.remove(&g) } else { self.written_views.insert(g, bindings) }.unwrap_or(0)
        }

        fn range(&self, g: u32) -> SlotRange {
            if let Some(&(id, offset, length, writable)) = self.copy_slots.get(&g) {
                SlotRange::Copy { id, offset, length, writable }
            } else if let Some(&(address, length, writable)) = self.direct_slots.get(&g) {
                SlotRange::Direct { address, length, writable }
            } else {
                SlotRange::None
            }
        }
    }

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    fn ids(objects: &[Obj]) -> Vec<usize> {
        let mut ids: Vec<usize> = objects.iter().map(|o| Arc::as_ptr(o).addr()).collect();
        ids.sort_unstable();
        ids
    }

    fn same(a: Option<&Obj>, b: Option<&Obj>) -> bool {
        match (a, b) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        }
    }

    #[test]
    fn slot_state_fits_64_bytes() {
        assert!(std::mem::size_of::<SlotState<Arc<View>, Arc<Buffer>, Arc<OwnedBufferView>>>() <= 64);
    }

    #[test]
    fn dirty_pages_mark_and_take() {
        let mut shared = SharedState { dirty: DirtyPages::new(vec![0; 2]), ..Default::default() };
        let dirty = shared.dirty.clone();
        for page in [3, 4, 5, 64, 70, 200] {
            dirty.mark(page);
        }
        let regions = shared.take_dirty();
        let got: Vec<(u64, u64)> = regions.iter().map(|r| (r.src_offset / PAGE, r.size / PAGE)).collect();
        assert_eq!(got, [(3, 3), (64, 1), (70, 1)]);
        assert!(shared.take_dirty().is_empty());
        shared.restore_dirty(&regions, false);
        assert_eq!(shared.take_dirty().len(), 3);
    }

    /// `CORE2_VIEW_KEYS`: the lists tell the same slots as with a look at each.
    /// Prints what a view that goes round many slots costs.
    #[test]
    fn keys_tell_which_slots_hold_a_view() {
        const SLOTS: u32 = 200_000;
        let objects = things(40);
        for on in [0, 1] {
            crate::live::set_for_test(crate::live::Id::Core2ViewKeys, on);
            let table = Table::new(SLOTS);
            let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
            let mut held: Vec<Option<usize>> = vec![None; SLOTS as usize];
            let started = std::time::Instant::now();
            for _ in 0..400_000 {
                let g = rng.below(u64::from(SLOTS)) as u32;
                let view = (rng.below(8) != 0).then(|| rng.below(40) as usize);
                table.set_image(g, view.map(|at| &objects[at]));
                held[g as usize] = view;
            }
            println!("keys={on}: {} ns a slot", started.elapsed().as_nanos() / 400_000);
            for (at, view) in objects.iter().enumerate() {
                let want: Vec<u32> = (0..SLOTS).filter(|&g| held[g as usize] == Some(at)).collect();
                assert_eq!(table.slots_of(view), want, "keys={on} view {at}");
                assert_eq!(table.any_of(view), !want.is_empty());
            }
        }
    }

    /// Views that say themselves where they may be tell the slots that hold
    /// them as lists do: with several threads that write the same slots, one
    /// that asks meanwhile, and after a change from one way to the other.
    #[test]
    fn marks_tell_which_slots_hold_a_view() {
        const SLOTS: u32 = 20_000;
        let objects = things(40);
        let mut table = Table::new(SLOTS);
        for round in 0..30 {
            table.use_marks(round % 5 != 4);
            let done = AtomicBool::new(false);
            std::thread::scope(|scope| {
                let (table, objects, done) = (&table, &objects, &done);
                let asks = scope.spawn(move || {
                    while !done.load(Ordering::Relaxed) {
                        for view in objects {
                            std::hint::black_box(table.any_of(view));
                        }
                    }
                });
                let writers: Vec<_> = (0..4u64)
                    .map(|thread| {
                        scope.spawn(move || {
                            let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (round as u64) << 8 ^ thread + 1);
                            // Each thread has slots of its own next to the others':
                            // lists want to hear of a slot in order.
                            for _ in 0..6000 {
                                let g = (rng.below(u64::from(SLOTS) / 4) * 4 + thread) as u32;
                                let view = (rng.below(8) != 0).then(|| &objects[rng.below(40) as usize]);
                                table.set_image(g, view);
                                if let Some(view) = view
                                    && rng.below(64) == 0
                                {
                                    assert!(table.any_of(view), "a view just put into slot {g}");
                                }
                            }
                        })
                    })
                    .collect();
                for writer in writers {
                    writer.join().unwrap();
                }
                done.store(true, Ordering::Relaxed);
                asks.join().unwrap();
            });
            for (at, view) in objects.iter().enumerate() {
                let holds = |g: &u32| table.image(*g).is_some_and(|image| Arc::ptr_eq(&image, view));
                let want: Vec<u32> = (0..SLOTS).filter(holds).collect();
                assert_eq!(table.any_of(view), !want.is_empty(), "round {round} view {at}");
                assert_eq!(table.slots_of(view), want, "round {round} view {at}");
            }
        }
        // One that is in no slot any more has no bits left once somebody asked.
        table.use_marks(true);
        for g in 0..SLOTS {
            table.set_image(g, None);
        }
        for view in &objects {
            assert!(!table.any_of(view));
            assert!(view.1.0.get().is_none_or(|words| words.iter().all(|word| word.load(Ordering::Relaxed) == 0)));
        }
    }

    /// Random create/copy/clear/unregister/purge/rebind sequences against
    /// the old maps: same slot state, same retired objects, same rebinds.
    #[test]
    fn slot_table_matches_old_maps() {
        const SLOTS: u32 = 5000;
        let objects = things(64);
        for seed in 1..=20u64 {
            crate::live::set_for_test(crate::live::Id::Core2ViewLists, seed as i64 % 2);
            let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let new = Table::new(SLOTS);
            let mut old = Old::default();
            let pick = |rng: &mut Rng| (rng.below(3) != 0).then(|| objects[rng.below(64) as usize].clone());
            for step in 0..20000 {
                let mut retired_new = Vec::new();
                let mut retired_old = Vec::new();
                match rng.below(100) {
                    // `write`: texel view, buffer and its range, image, bindings.
                    0..=59 => {
                        let g = if rng.below(4) == 0 { rng.below(u64::from(SLOTS)) } else { rng.below(64) } as u32;
                        let texel = pick(&mut rng);
                        retired_new.extend(new.set_texel(g, texel.clone()));
                        retired_old.extend(old.keep_view(g, texel));
                        let buffer = pick(&mut rng);
                        let (id, direct) = (rng.below(3), (rng.below(2) == 0).then(|| rng.below(1 << 40)));
                        let (offset, size, writable) = (rng.below(1 << 20), rng.below(1 << 34), rng.below(2) == 0);
                        let backed = buffer.is_some();
                        retired_new.extend(new.set_buffer(g, buffer.clone()));
                        retired_old.extend(old.keep(g, buffer));
                        if backed {
                            if id != 0 {
                                let length = size.min(u64::from(u32::MAX));
                                new.set_range(g, SlotRange::Copy { id, offset, length, writable });
                            } else if let Some(base) = direct {
                                new.set_range(g, SlotRange::Direct { address: base + offset, length: size, writable });
                            }
                            if let Some(base) = direct {
                                old.direct_slots.insert(g, (base + offset, size, writable));
                            }
                            if id != 0 {
                                old.copy_slots.insert(g, (id, offset, size.min(u64::from(u32::MAX)), writable));
                            }
                        }
                        let image = pick(&mut rng);
                        new.set_image(g, image.as_ref());
                        old.track_image_slot(g, image.as_ref());
                        let bindings = rng.below(64) as u32;
                        assert_eq!(new.set_written(g, bindings), old.written(g, bindings), "seed {seed} step {step}");
                    }
                    // `clear_buffer_record` with null descriptors.
                    60..=69 => {
                        let g = rng.below(64) as u32;
                        assert_eq!(new.set_written(g, 0), old.written(g, 0));
                        retired_new.extend(new.set_texel(g, None));
                        retired_old.extend(old.keep_view(g, None));
                        new.set_image(g, None);
                        old.track_image_slot(g, None);
                        retired_new.extend(new.set_buffer(g, None));
                        retired_old.extend(old.keep(g, None));
                    }
                    // `unregister` of a heap range.
                    70..=74 => {
                        let base = rng.below(64) as u32;
                        for g in base..base + rng.below(32) as u32 {
                            let (b, t) = new.clear(g);
                            retired_new.extend(b);
                            retired_new.extend(t);
                            old.copy_slots.remove(&g);
                            old.direct_slots.remove(&g);
                            retired_old.extend(old.buffers.remove(&g));
                            retired_old.extend(old.texel_views.remove(&g));
                            old.track_image_slot(g, None);
                        }
                    }
                    // `purge_dead_buffers`: objects with an odd value are dead.
                    75..=79 => {
                        let dead = |o: &Obj| o.0 % 2 == 1;
                        let (mut slots, mut texels) = (Vec::new(), Vec::new());
                        new.for_each(|g, s| {
                            slots.extend(s.buffer.as_ref().is_some_and(dead).then_some(g));
                            texels.extend(s.texel.as_ref().is_some_and(dead).then_some(g));
                        });
                        let mut old_slots: Vec<u32> = old.buffers.iter().filter(|(_, b)| dead(b)).map(|(&g, _)| g).collect();
                        let mut old_texels: Vec<u32> = old.texel_views.iter().filter(|(_, v)| dead(v)).map(|(&g, _)| g).collect();
                        old_slots.sort_unstable();
                        old_texels.sort_unstable();
                        assert_eq!((&slots, &texels), (&old_slots, &old_texels), "seed {seed} step {step}");
                        for g in slots {
                            retired_new.extend(new.set_buffer(g, None));
                            retired_old.extend(old.keep(g, None));
                        }
                        for g in texels {
                            assert_eq!(new.set_written(g, 0), old.written(g, 0));
                            retired_new.extend(new.set_texel(g, None));
                            retired_old.extend(old.keep_view(g, None));
                        }
                    }
                    // `rebind_view`: the slots that hold a view now.
                    _ => {
                        let view = objects[rng.below(64) as usize].clone();
                        let mut want: Vec<u32> = old.view_to_slots.get(&Arc::as_ptr(&view).addr())
                            .map(|s| s.iter().copied().collect()).unwrap_or_default();
                        want.sort_unstable();
                        assert_eq!(new.slots_of(&view), want, "seed {seed} step {step}");
                    }
                }
                assert_eq!(ids(&retired_new), ids(&retired_old), "seed {seed} step {step}");
            }
            for g in 0..SLOTS {
                assert!(same(new.image(g).as_ref(), old.image_slots.get(&g)), "seed {seed} slot {g}");
                let buffer = new.read(g, |state| state.buffer.clone()).flatten();
                assert!(same(buffer.as_ref(), old.buffers.get(&g)), "seed {seed} slot {g}");
                assert_eq!(new.has_texel(g), old.texel_views.contains_key(&g));
                assert_eq!(new.range(g), old.range(g), "seed {seed} slot {g}");
                assert_eq!(new.set_written(g, 0), old.written(g, 0));
            }
            let (mut live, mut views) = (0, 0);
            for shard in &new.views {
                let shard = shard.lock().unwrap();
                live += shard.values().map(|v| v.live as usize).sum::<usize>();
                views += shard.len();
            }
            assert_eq!(live, old.image_slots.len());
            assert_eq!(views, old.view_to_slots.len());
        }
    }
}

/// `OLDWOLF_PIC_ATOMIC64_SLOTS=1`: enlarge the dedicated R64_UINT atomic
/// storage-image view pool from 256 to 4096 slots out of the bindless view
/// heap so high-churn frames do not overflow into fallback slot 0.
fn pic_atomic64_slots() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_PIC_ATOMIC64_SLOTS").is_some_and(|v| v == "1"))
}

fn atomic64_reserved(views: u32, supported: bool, expanded: bool) -> u32 {
    if !supported {
        return 0;
    }
    let cap = if expanded { 4096 } else { 256 };
    views.min(cap)
}

/// Partition `0..views` into:
/// - `[0 .. heap_capacity)`: shader-visible descriptor heaps (`Bindless::register(kind=0)`),
/// - `[atomic64_start .. guard_start)`: `atomic64` image slots (`heap_capacity == atomic64_start`),
/// - `[guard_start .. views)`: `GUARD_SLOTS` (512) permanently null guard slots.
fn view_slot_layout(views: u32, image_atomic64: bool, atomic64_expanded: bool) -> (u32, u32, u32) {
    let guard_start = views.saturating_sub(crate::buffer_views::GUARD_SLOTS);
    let atomic64_res = atomic64_reserved(guard_start, image_atomic64, atomic64_expanded);
    let atomic64_start = guard_start - atomic64_res;
    (atomic64_start, atomic64_start, guard_start)
}

/// Partition `0..samplers` into:
/// - `[0 .. heap_cap)`: shader-visible sampler heaps (`Bindless::register(kind=1)`),
/// - `[heap_cap .. samplers - CONSTANT_SAMPLERS)`: `GUARD_SLOTS` (512) permanently null guard slots,
/// - `[samplers - CONSTANT_SAMPLERS .. samplers)`: live constant samplers (indexed only by `OpConstant`).
fn sampler_heap_capacity(samplers: u32) -> u32 {
    samplers.saturating_sub(CONSTANT_SAMPLERS + crate::buffer_views::GUARD_SLOTS)
}

#[cfg(test)]
mod pic_atomic64_slots_tests {
    use super::*;

    #[test]
    fn atomic64_slot_reservation_defaults_to_256_and_expands_to_4096() {
        assert!(!pic_atomic64_slots());
        assert_eq!(atomic64_reserved(1_400_832, true, false), 256);
        assert_eq!(atomic64_reserved(1_400_832, true, true), 4096);
        assert_eq!(atomic64_reserved(1_400_832, false, true), 0);
        assert_eq!(atomic64_reserved(128, true, true), 128);
    }

    #[test]
    fn reserved_guard_slots_are_never_handed_out() {
        let guard = crate::buffer_views::GUARD_SLOTS;
        assert_eq!(guard, 512);
        // Set 0 / Set 1 view slots: heaps and atomic64 stay strictly below [views - 512 .. views)
        for (atomic64_on, expanded) in [(false, false), (true, false), (true, true)] {
            let (heap_cap, a64_start, guard_start) =
                view_slot_layout(CANONICAL_VIEWS, atomic64_on, expanded);
            assert_eq!(guard_start, CANONICAL_VIEWS - guard);
            assert!(heap_cap <= a64_start);
            assert!(a64_start <= guard_start);
            // Title view heap + native_tables::SLOTS + 16_384 headroom still fits inside heap_cap!
            assert!(
                1_245_184 + super::super::native_tables::SLOTS + 16_384 <= heap_cap,
                "canonical view headroom broken for atomic64={atomic64_on} expanded={expanded}"
            );
        }
        // Set 0 sampler slots: heap samplers stay strictly below the 512 guard slots below CONSTANT_BASE
        let samp_cap = sampler_heap_capacity(SAMPLER_SLOTS);
        assert_eq!(samp_cap, CONSTANT_BASE - guard);
        assert!(samp_cap >= 2048, "D3D12 max shader-visible sampler heap (2048) must fit easily");
        assert!(samp_cap + guard == CONSTANT_BASE);
        // Set 1 root-buffer windows: live windows stay strictly below WINDOWS - 512
        assert_eq!(crate::buffer_views::MAX_LIVE_WINDOWS, 65_536 - guard);
    }

    #[test]
    fn pic_stamps_preserve_v1_and_v2_hot_caches() {
        assert_eq!(env!("OLDWOLF_SPIRV_V2_STAMP"), "ee13a35b");
        assert_eq!(format!("{:016x}", build_stamp()), "0a8a76afe84b1bfc");
        assert_eq!(V2_FILE, ".v2-ee13a35b");
        assert_eq!(
            stage_file("7b2c3c1db2298f447e42aa69c4db9fb0"),
            "7b2c3c1db2298f447e42aa69c4db9fb0.owc"
        );
    }
}

#[cfg(test)]
mod spill_reclaim_tests {
    use super::*;
    use std::collections::{HashMap, VecDeque};

    fn base_inputs() -> SpillEvictInputs {
        SpillEvictInputs {
            needed_bytes: 0,
            vram_room: 1500 << 20,
            vram_raw_room: 1500 << 20,
            vram_deficit: 0,
            vram_headroom: 320 << 20,
            vram_sampled_pressure: false,
            nonlocal_room: Some(4600 << 20),
            spilled_live: 0,
            private_bytes: Some(12_000 << 20),
            private_threshold: 13_576 << 20,
            budgeted: true,
            spill_fix: true,
        }
    }

    /// In parts of any size every key is seen once, in order.
    #[test]
    fn a_map_is_gone_through_in_parts() {
        let map: std::collections::BTreeMap<usize, ()> = [1, 5, 6, 7, 40, 41, usize::MAX].map(|key| (key, ())).into();
        for part in [1, 2, 3, 6, 7, 8, usize::MAX] {
            for size in 0..=map.len() {
                let mut seen: Vec<usize> = Vec::new();
                in_parts(part, |from| {
                    let keys: Vec<_> = map.keys().take(size).copied().filter(|&key| key >= from).take(part).collect();
                    seen.extend(&keys);
                    (keys.len(), keys.last().copied().unwrap_or(0))
                });
                assert!(seen.iter().eq(map.keys().take(size)), "{size} keys by {part}");
            }
        }
    }

    #[test]
    fn spill_reclaim_defaults_off() {
        if std::env::var_os("OLDWOLF_SPILL_RECLAIM").is_none() {
            assert!(!spill_reclaim_on());
        } else if std::env::var_os("OLDWOLF_SPILL_RECLAIM").is_some_and(|v| v == "1") {
            assert!(spill_reclaim_on());
        }
    }

    #[test]
    fn spill_reclaim_cadence_runs_without_immediate_drop_and_speeds_up_under_pressure() {
        // Periodic (needed_bytes == 0) fires every 8 frames normally, every 2 frames when
        // spilled_live exceeds SPILL_SOFT_CAP or host heap is tight.
        assert!(spill_reclaim_should_check(8, 0, 0, false, true, true, 500 << 20, 320 << 20));
        assert!(!spill_reclaim_should_check(10, 0, 0, false, true, true, 500 << 20, 320 << 20));
        assert!(spill_reclaim_should_check(10, 0, SPILL_SOFT_CAP + 1, false, true, true, 500 << 20, 320 << 20));
        assert!(spill_reclaim_should_check(10, 0, 64 << 20, true, true, true, 500 << 20, 320 << 20));
        // On a miss (needed_bytes > 0): skipped when VRAM is above reserve and host is not tight.
        assert!(!spill_reclaim_should_check(11, 4 << 20, 64 << 20, false, true, true, 418 << 20, 320 << 20));
        // On a miss: runs when host is tight with live spill even if VRAM is above 320 MiB.
        assert!(spill_reclaim_should_check(11, 4 << 20, 64 << 20, true, true, true, 418 << 20, 320 << 20));
    }

    #[test]
    fn spill_reclaim_triggers_above_nonlocal_reserve_before_allocation_refusal() {
        let mut inputs = base_inputs();
        inputs.spilled_live = 1024 << 20;
        // Core2-28 crashed at 2048 MiB non-local room (NONLOCAL_RESERVE); soft floor is 3072 MiB
        // and acute floor is 2560 MiB, so both fire well before the 2048 MiB refusal.
        inputs.nonlocal_room = Some(2800 << 20);
        let soft = plan_spill_eviction(inputs).expect("soft host heap floor must trigger");
        assert!(soft.host_target >= (256 << 20) || soft.host_target >= (272 << 20).min(256 << 20));
        assert_eq!(soft.host_min_age, SPILL_AGE_SOFT);
        assert_eq!(soft.host_scan, SPILL_SCAN_NORMAL);

        inputs.nonlocal_room = Some(2400 << 20);
        let acute = plan_spill_eviction(inputs).expect("acute host heap floor must trigger");
        assert_eq!(acute.host_min_age, SPILL_AGE_ACUTE);
        assert_eq!(acute.host_scan, SPILL_SCAN_ACUTE);
        assert!(acute.host_target >= (128 << 20) && acute.host_target <= (512 << 20));
        assert!(acute.host_target > soft.host_target);
    }

    #[test]
    fn spill_reclaim_triggers_on_private_bytes_and_soft_cap_even_with_ample_heap() {
        // Core2-28 scenario: non-local heap still had 4+ GiB room, private bytes > 13,576 MiB.
        let mut inputs = base_inputs();
        inputs.spilled_live = 200 << 20;
        inputs.private_bytes = Some(15_000 << 20);
        let plan = plan_spill_eviction(inputs).expect("private bytes above threshold must trigger");
        assert_eq!(plan.host_target, 128 << 20);
        assert_eq!(plan.host_min_age, SPILL_AGE_NORMAL);
        assert_eq!(plan.vram_target, 0);

        // Even with low private bytes and huge heap, exceeding SPILL_SOFT_CAP triggers reclaim.
        inputs.private_bytes = Some(8_000 << 20);
        inputs.spilled_live = 700 << 20;
        let cap_plan = plan_spill_eviction(inputs).expect("spilled above soft cap must trigger");
        assert_eq!(cap_plan.host_target, 188 << 20);
        assert_eq!(cap_plan.host_min_age, SPILL_AGE_NORMAL);

        // No pressure anywhere -> returns None.
        inputs.spilled_live = 200 << 20;
        assert_eq!(plan_spill_eviction(inputs), None);
    }

    #[test]
    fn spill_reclaim_vram_pressure_tightens_age_and_budget_while_spilling() {
        let mut inputs = base_inputs();
        inputs.vram_room = 418 << 20;
        inputs.vram_raw_room = 418 << 20;
        inputs.vram_sampled_pressure = true;
        let no_spill = plan_spill_eviction(inputs).expect("vram pressure triggers");
        assert_eq!(no_spill.vram_min_age, SPILL_VRAM_AGE_NORMAL);
        assert_eq!(no_spill.vram_target, 128 << 20);

        inputs.spilled_live = 256 << 20;
        inputs.private_bytes = Some(15_000 << 20);
        let spilling = plan_spill_eviction(inputs).expect("both vram and host trigger");
        assert_eq!(spilling.vram_min_age, SPILL_VRAM_AGE_SPILLING);
        assert_eq!(spilling.vram_target, 256 << 20);
        assert_eq!(spilling.host_target, 128 << 20);
    }

    /// The city of core2-77: 394 MiB left outside the blocks and 1,638 with
    /// what was free inside them. By what is outside, textures go every eight
    /// frames for ever, since that gives no block back. `TEXTURE_ROOM` hands
    /// in the same number twice.
    #[test]
    fn space_inside_the_blocks_is_no_reason_to_throw_textures_out() {
        let mut inputs = base_inputs();
        inputs.vram_room = 1638 << 20;
        inputs.vram_raw_room = 300 << 20;
        assert_eq!(plan_spill_eviction(inputs).expect("as before").vram_target, 128 << 20);
        inputs.vram_raw_room = inputs.vram_room;
        assert_eq!(plan_spill_eviction(inputs), None);
        // A texture that found no space in one piece, or no space at all.
        inputs.vram_sampled_pressure = true;
        assert!(plan_spill_eviction(inputs).is_some_and(|plan| plan.vram_target >= 32 << 20));
        inputs.vram_sampled_pressure = false;
        (inputs.vram_room, inputs.vram_raw_room) = (200 << 20, 200 << 20);
        assert_eq!(plan_spill_eviction(inputs).expect("full").vram_target, 128 << 20);
    }

    /// `TEXTURE_KEEP`: room for what came in, and no more.
    #[test]
    fn only_what_is_lacking_goes() {
        const MIB: u64 = 1 << 20;
        // core2-95, frame 21970: 435 MiB outside the blocks and 81 in them, and
        // 150 textures a frame went. With nothing new there is enough.
        assert_eq!(lacking(516 * MIB, 0, 448 * MIB, 0), 0);
        // 80 MiB came in since the last look, so as much is kept free.
        assert_eq!(lacking(516 * MIB, 0, 448 * MIB, 80 * MIB), 12 * MIB);
        assert_eq!(lacking(448 * MIB, 0, 448 * MIB, 0), KEEP_LEAST);
        assert_eq!(lacking(448 * MIB, 0, 448 * MIB, 4096 * MIB), KEEP_MOST);
        assert_eq!(lacking(0, 0, 448 * MIB, 0), 480 * MIB);
    }

    /// core2-97, frame 8735: the driver had 366 MiB less, 116 were free in the
    /// blocks. Three looks threw 364 MiB out each before the first came back,
    /// 36,000 textures, and 1,208 MiB stood empty after that.
    #[test]
    fn what_is_on_its_way_out_does_not_go_twice() {
        const MIB: u64 = 1 << 20;
        let first = lacking(116 * MIB, 0, 448 * MIB, 0);
        assert_eq!(first, 364 * MIB);
        assert_eq!(lacking(116 * MIB, first, 448 * MIB, 0), 0);
        assert_eq!(lacking(116 * MIB + first, 0, 448 * MIB, 0), 0);
        let before = Leaving::bytes();
        let leaving = Leaving::new(64 * MIB);
        assert!(Leaving::bytes() >= before + 64 * MIB);
        drop(leaving);
    }

    /// Room, but nowhere in one piece: not many small ones, a few as large.
    #[test]
    fn a_large_texture_gets_the_place_of_large_ones() {
        let cold = |key, bytes| Cold { key, old: false, used: true, last_used: key as u64, bytes, left: 0 };
        let mut all: Vec<_> = (1..=100).map(|key| cold(key, 50)).collect();
        all.extend((101..=110).map(|key| cold(key, 6000)));
        let keys = |bytes, piece| choose_cold(all.clone(), bytes, piece).iter().map(|cold| cold.key).collect::<Vec<_>>();
        assert_eq!(keys(0, 5600), [101, 102, 103, 104]);
        assert_eq!(keys(100, 5600), [1, 2, 101, 102, 103, 104]);
        assert!(keys(0, 7000).is_empty(), "nothing as large may go");
    }

    /// The list says the same as a new look as long as nothing has changed, and
    /// is made again when it is old, or empty and not from just now.
    #[test]
    fn a_list_of_cold_textures_is_good_for_some_frames() {
        let looks = std::cell::Cell::new(0);
        let all: Vec<_> = (1..=10).map(|key| Cold { key, old: false, used: true, last_used: key as u64, bytes: 10, left: 0 }).collect();
        let mut list = ColdList { frame: None, cold: Vec::new() };
        let mut take = |frame, bytes| {
            let look = || {
                looks.set(looks.get() + 1);
                all.clone()
            };
            let goes = list.take(frame, look, |cold| {
                let goes = take_cold(cold, bytes, 0);
                let enough = goes.len() as u64 * 10 >= bytes;
                (goes, enough)
            });
            (goes.iter().map(|cold| cold.key).collect::<Vec<_>>(), looks.get())
        };
        assert_eq!(take(100, 20), (vec![1, 2], 1));
        assert_eq!(take(101, 30), (vec![3, 4, 5], 1), "goes on where it was");
        assert_eq!(take(102, 90), (vec![6, 7, 8, 9, 10], 1), "all there is, and no new look at once");
        assert_eq!(take(104, 10), (vec![1], 2));
        assert_eq!(take(119, 10), (vec![2], 2));
        assert_eq!(take(120, 10), (vec![1], 3), "too old");
        assert_eq!(take(5, 10), (vec![1], 4), "another run of frames");
    }

    #[test]
    fn whole_blocks_come_from_the_emptiest_and_long_unused() {
        let cold = |key, last_used, left| Cold { key, old: false, used: true, last_used, bytes: 10, left };
        let mut all = vec![cold(1, 100, 5), cold(2, 200, 50), cold(3, 300, 50), cold(4, 700, 90), cold(5, 128, 7)];
        sort_cold(&mut all, Some(800));
        assert_eq!(all.iter().map(|cold| cold.key).collect::<Vec<_>>(), [2, 3, 5, 1, 4]);
        sort_cold(&mut all, None);
        assert_eq!(all.iter().map(|cold| cold.key).collect::<Vec<_>>(), [1, 5, 2, 3, 4]);
        assert_eq!(bytes_unused_for(&all, 800, WHOLE_AGE), 40);
        let goes = take_for_blocks(&mut all, 800, 20);
        assert_eq!(goes.iter().map(|cold| cold.key).collect::<Vec<_>>(), [2, 3], "4 was used a moment ago");
        assert_eq!(all.iter().map(|cold| cold.key).collect::<Vec<_>>(), [5, 1, 4]);
    }

    #[test]
    fn the_longest_unused_goes_first_and_what_nobody_sampled_before_it() {
        let cold = |key, used, last_used| Cold { key, old: false, used, last_used, bytes: 10, left: 0 };
        // In the order they were made, not of their use.
        let all = vec![cold(1, true, 900), cold(2, true, 100), cold(3, false, 960), cold(4, true, 500), cold(5, false, 930)];
        let keys = |bytes| choose_cold(all.clone(), bytes, 0).iter().map(|cold| cold.key).collect::<Vec<_>>();
        assert!(keys(0).is_empty());
        assert_eq!(keys(1), [5]);
        assert_eq!(keys(20), [5, 3]);
        assert_eq!(keys(21), [5, 3, 2]);
        assert_eq!(keys(1000), [5, 3, 2, 4, 1]);
        // The picture of what was there before is worth nothing.
        let mut rewritten = all.clone();
        rewritten[3].old = true;
        assert_eq!(choose_cold(rewritten, 11, 0).iter().map(|cold| cold.key).collect::<Vec<_>>(), [4, 5]);
        // He turns away and comes back: 40 frames are no reason.
        assert!(!cold(1, true, 960).may_go(1000) && cold(1, true, 940).may_go(1000));
        assert!(!cold(1, false, 980).may_go(1000) && cold(1, false, 970).may_go(1000));
        assert!(!cold(1, true, 1001).may_go(1000), "sampled in a frame still to come");
    }

    #[test]
    fn spilled_clock_evicts_oldest_blocks_in_fifo_order_and_protects_warm_and_inflight() {
        // Keys 1..=6 represent consecutive textures allocated in block 0 (1..=3) and block 1 (4..=6).
        let mut queue = VecDeque::from([1, 2, 3, 4, 5, 6, 7]);
        let frame = 1000u64;
        let mut table: HashMap<usize, SpilledEntry> = HashMap::from([
            // Stale entry (already removed) -> pruned cleanly.
            (1, SpilledEntry::DropFromQueue),
            // Warm in-flight texture (age 1) -> must NOT be evicted, rotated to back.
            (2, SpilledEntry::Live { last_used: 999, bytes: 4 << 20, orphan: false }),
            // Cold texture (age 40 >= 30) -> evicted first.
            (3, SpilledEntry::Live { last_used: 960, bytes: 4 << 20, orphan: false }),
            // Orphaned texture (age 5 >= 4, all views dropped) -> evicted even below normal age 30.
            (4, SpilledEntry::Live { last_used: 995, bytes: 4 << 20, orphan: true }),
            // Orphaned but still possibly in-flight (age 2 < 4) -> protected!
            (5, SpilledEntry::Live { last_used: 998, bytes: 4 << 20, orphan: true }),
            // Cold texture (age 50) -> evicted, reaching 12 MiB target so key 7 is not even scanned.
            (6, SpilledEntry::Live { last_used: 950, bytes: 4 << 20, orphan: false }),
            (7, SpilledEntry::Live { last_used: 900, bytes: 4 << 20, orphan: false }),
        ]);

        let evicted = select_spilled_clock(
            &mut queue,
            frame,
            12 << 20,
            SPILL_AGE_NORMAL,
            SPILL_AGE_ORPHAN,
            100,
            |k| table.get(&k).copied().unwrap_or(SpilledEntry::DropFromQueue),
        );
        assert_eq!(evicted, vec![3, 4, 6]);
        // Key 1 pruned; keys 3,4,6 evicted; key 7 untouched at front; warm 2 & in-flight orphan 5 rotated to back.
        assert_eq!(queue, VecDeque::from([7, 2, 5]));
        // Ensure zero evicted keys were warm/in-flight.
        for k in &evicted {
            let SpilledEntry::Live { last_used, .. } = table[k] else { panic!("invalid") };
            assert!(frame - last_used >= SPILL_AGE_ORPHAN);
        }
        // Mark 7 evicted on next pass and verify bounded scan cap is respected.
        table.remove(&3);
        let second = select_spilled_clock(
            &mut queue,
            frame,
            64 << 20,
            SPILL_AGE_NORMAL,
            SPILL_AGE_ORPHAN,
            1,
            |k| table.get(&k).copied().unwrap_or(SpilledEntry::DropFromQueue),
        );
        assert_eq!(second, vec![7]);
        assert_eq!(queue, VecDeque::from([2, 5]));
    }

    #[test]
    fn require_workers_atomic_fast_path_matches_closed_state() {
        let compiler = ComputeCompiler {
            world: OnceLock::new(),
            state: Arc::new((
                Mutex::new(CompileQueue {
                    jobs: BinaryHeap::new(),
                    seq: 0,
                    closed: false,
                }),
                Condvar::new(),
            )),
            closed: AtomicBool::new(false),
            pending_foreground: Arc::new(AtomicUsize::new(0)),
            graphics_demand: None,
        };
        assert!(compiler.require_workers().is_ok());
        // Simulating shutdown marks closed atomically; require_workers fails without locking.
        let _guard = compiler.state.0.lock().unwrap();
        compiler.closed.store(true, Ordering::Release);
        assert!(compiler.require_workers().is_err());
        drop(_guard);
    }

    #[test]
    #[ignore = "requires the audited TAA2 FAST file and sibling tile"]
    fn taa_tile_pair_and_fallback() {
        let path = std::path::PathBuf::from(std::env::var_os("OLDWOLF_TAA_TEST_FAST").unwrap());
        let selected = super::Prepared::taa_sidecar(&path).expect("verified tile");
        let original = super::Prepared::read_owc_for_test(&path).unwrap().0;
        let tile = selected.cached_path().unwrap();
        assert_ne!(tile, path);
        assert_eq!(selected.words, super::Prepared::read_owc_for_test(tile).unwrap().0);
        assert_ne!(original, selected.words);

        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join(path.file_name().unwrap());
        let dst = tmp.path().join(tile.file_name().unwrap());
        std::fs::copy(&path, &src).unwrap();
        assert!(super::Prepared::taa_sidecar(&src).is_none());
        std::fs::copy(&path, &dst).unwrap();
        assert!(super::Prepared::taa_sidecar(&src).is_none());
        std::fs::copy(tile, &dst).unwrap();
        assert!(super::Prepared::taa_sidecar(&src).is_some());
        std::fs::write(&src, b"invalid source").unwrap();
        assert!(super::Prepared::taa_sidecar(&src).is_none());
    }

    #[test]
    fn fast_lower_ready_file_selection_and_live_fallback() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let dir = tmp.path().join("cache");
        let overlay = tmp.path().join("overlay");
        let fast_dir = tmp.path().join("fast_dir");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::create_dir_all(&overlay).unwrap();
        std::fs::create_dir_all(&fast_dir).unwrap();

        let base = "5cf00dc39042edaf0bce079f28f91b11.ws.v2-ee13a35b.owc";
        let fast_in_dir = fast_dir.join("5cf00dc39042edaf0bce079f28f91b11.ws.v2-ee13a35b.fast.owc");
        let fast_in_overlay = overlay.join("5cf00dc39042edaf0bce079f28f91b11.ws.v2-ee13a35b.fast.owc");
        let fast_in_cache = dir.join("5cf00dc39042edaf0bce079f28f91b11.ws.v2-ee13a35b.fast.owc");

        // 1. OLDWOLF_SPIRV_FAST=0 (listed=false): always returns None -> live form, even if files exist!
        std::fs::write(&fast_in_dir, b"fast").unwrap();
        assert_eq!(
            resolve_fast_stage_path(&dir, base, Some(&fast_in_dir), &[overlay.clone()], false, false),
            None,
            "unlisted / OLDWOLF_SPIRV_FAST=0 must keep live form"
        );

        // 2. Listed + ready file in OLDWOLF_SPIRV_FAST_DIR: picks fast_dir file!
        assert_eq!(
            resolve_fast_stage_path(&dir, base, Some(&fast_in_dir), &[overlay.clone()], true, false),
            Some(fast_in_dir.clone())
        );

        // 3. Listed + NO ready file anywhere + build=false (gameplay): returns None -> keeps live form!
        std::fs::remove_file(&fast_in_dir).unwrap();
        assert_eq!(
            resolve_fast_stage_path(&dir, base, None, &[overlay.clone()], true, false),
            None,
            "missing *.fast.owc in gameplay must keep live form and never compile at runtime"
        );

        // 4. Listed + ready file in overlay: picks overlay fast file!
        std::fs::write(&fast_in_overlay, b"fast").unwrap();
        assert_eq!(
            resolve_fast_stage_path(&dir, base, None, &[overlay.clone()], true, false),
            Some(fast_in_overlay.clone())
        );
        std::fs::remove_file(&fast_in_overlay).unwrap();

        // 5. Listed + NO ready file + build=true (offline precompile): returns target cache build path!
        assert_eq!(
            resolve_fast_stage_path(&dir, base, None, &[overlay], true, true),
            Some(fast_in_cache)
        );
    }
}
