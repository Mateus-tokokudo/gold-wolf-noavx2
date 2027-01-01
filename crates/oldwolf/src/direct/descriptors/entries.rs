//! What the tables know of every descriptor slot.
//!
//! The title fills most of its tables by copying records itself, about a
//! hundred thousand slots a frame, and each has to be brought into the native
//! set before the commands that reach it run. That was done with the tables
//! held by one recorder at a time, and the recorders spent 43 % of their time
//! waiting for each other there (run core2-07).
//!
//! So a slot has its own lock now, shared with the 63 next to it: recorders
//! hold the tables together and pass each other. A table is a run of slots, so
//! a recorder keeps the page it is in ([`Cursor`]) and pays for the lock once.
//! Whoever adds or removes heaps, moves images or drops dead memory still has
//! the tables to itself.
//!
//! `OLDWOLF_SHARED_DESCRIPTORS=0` goes back to one recorder at a time.

use std::sync::{MutexGuard, RwLockReadGuard, RwLockWriteGuard};

use super::{
    super::bindless::{HeldPage, PlainView},
    *,
};

pub(in crate::direct) const PAGE: usize = 64;

/// (kind, flags, global slot) of what a slot names.
pub(in crate::direct) type Meta = (u8, u8, u32);

pub(in crate::direct) fn side_by_side() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_SHARED_DESCRIPTORS").is_none_or(|v| v != "0"))
        && super::super::discovery_read()
}

/// The tables for a [`Cursor`], shared with everybody else's. What somebody
/// who had them alone left to be written goes out first: later it would
/// replace what we write.
pub(in crate::direct) fn shared(lock: &super::super::SpinRw<Tables>) -> RwLockReadGuard<'_, Tables> {
    let tables = lock.read().unwrap_or_else(|e| e.into_inner());
    if !tables.bindless.as_ref().is_some_and(|b| b.has_pending()) {
        return tables;
    }
    drop(tables);
    let mut tables = lock.lock().unwrap_or_else(|e| e.into_inner());
    tables.flush();
    RwLockWriteGuard::downgrade(tables)
}

/// One cache line: a recorder looks at some fifty thousand a frame, each from
/// memory, and two lines are two waits.
#[repr(align(64))]
#[derive(Default)]
pub(super) struct Entry {
    /// What the native set has for it.
    pub(super) slot: Option<Slot>,
    /// The title record and XMem mapping generation last published.
    pub(super) known: Option<Known>,
    pub(super) observed: Option<ObservedRecord>,
}

const _: () = assert!(size_of::<Entry>() == 64);

type Page = [Entry; PAGE];

/// The slots of one heap, in pages made on first use.
pub(super) struct HeapSlots {
    pub(super) start: u64,
    pub(super) end: u64,
    pub(super) width: u64,
    pub(super) kind: u32,
    /// Its first slot in the native set, if shaders see it.
    pub(super) native: Option<u32>,
    pages: Box<[OnceLock<Box<Mutex<Page>>>]>,
}

impl HeapSlots {
    pub(super) fn new(start: u64, count: u32, width: u64, kind: u32) -> Self {
        Self {
            start,
            end: start + u64::from(count) * width,
            width,
            kind,
            native: None,
            pages: (0..(count as usize).div_ceil(PAGE)).map(|_| OnceLock::new()).collect(),
        }
    }

    /// Asks for the memory of a slot that is looked at soon.
    #[inline]
    fn ahead(&self, index: usize) {
        let Some(page) = self.pages.get(index / PAGE).and_then(OnceLock::get) else { return };
        // Behind the lock. That is a guess, and a wrong one costs a request.
        let first = std::ptr::from_ref::<Mutex<Page>>(page).cast::<u8>().wrapping_add(size_of::<Mutex<Page>>() - size_of::<Page>());
        super::super::bindless::fetch(first.wrapping_add(index % PAGE * size_of::<Entry>()), size_of::<Entry>());
    }

    fn page(&self, page: usize) -> MutexGuard<'_, Page> {
        self.pages[page]
            .get_or_init(|| Box::new(Mutex::new(std::array::from_fn(|_| Entry::default()))))
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    /// Every slot something is known of, for whoever has the tables to itself.
    pub(super) fn for_each(&mut self, mut f: impl FnMut(u64, &mut Entry)) {
        for (index, page) in self.pages.iter_mut().enumerate() {
            let Some(page) = page.get_mut() else { continue };
            let page = page.get_mut().unwrap_or_else(|e| e.into_inner());
            for (at, entry) in page.iter_mut().enumerate() {
                f(self.start + (index * PAGE + at) as u64 * self.width, entry);
            }
        }
    }
}

/// One slot of a heap.
#[derive(Clone, Copy)]
pub(super) struct Place<'a> {
    pub(super) heap: &'a HeapSlots,
    index: usize,
}

impl<'a> Place<'a> {
    pub(super) fn at(self) -> u64 {
        self.heap.start + self.index as u64 * self.heap.width
    }

    /// The words the title has there.
    pub(super) fn words(self) -> [u32; 3] {
        // SAFETY: this is a slot of a registered descriptor heap, at least 16
        // bytes, and a heap is only let go of with the tables held alone.
        unsafe { (self.at() as *const [u32; 3]).read_unaligned() }
    }

    pub(super) fn global(self) -> Option<u32> {
        self.heap.native.map(|base| base + self.index as u32)
    }

    /// The same for a view, and `u32::MAX` for all else.
    pub(super) fn view_slot(self) -> u32 {
        if self.heap.kind == 0 { self.global().unwrap_or(u32::MAX) } else { u32::MAX }
    }

    pub(super) fn with<R>(self, f: impl FnOnce(&mut Entry) -> R) -> R {
        f(&mut self.heap.page(self.index / PAGE)[self.index % PAGE])
    }

    /// `f` of the slot if anything is known of its page.
    pub(super) fn read<R>(self, f: impl FnOnce(&Entry) -> R) -> Option<R> {
        let page = self.heap.pages[self.index / PAGE].get()?;
        Some(f(&page.lock().unwrap_or_else(|e| e.into_inner())[self.index % PAGE]))
    }
}

impl Tables {
    /// The slot a handle of a view or sampler heap names.
    pub(super) fn place(&self, at: u64) -> Option<Place<'_>> {
        let heaps = &self.heap_slots;
        let heap = if heaps.len() <= 8 {
            heaps.iter().find(|heap| at >= heap.start && at < heap.end)?
        } else {
            let next = heaps.partition_point(|heap| heap.start <= at);
            heaps.get(next.checked_sub(1)?).filter(|heap| at < heap.end)?
        };
        let offset = at - heap.start;
        (heap.kind < 2 && offset.is_multiple_of(heap.width))
            .then(|| Place { heap, index: (offset / heap.width) as usize })
    }

    /// What the tables have for a handle.
    pub(in crate::direct) fn slot_of(&self, at: u64) -> Option<Slot> {
        let place = self.place(at)?;
        place.read(|entry| self.light_at(place).map(slot_of_key).or_else(|| entry.slot.clone())).flatten()
    }

    /// The first slot of the page of `at`, a view, if no command has named
    /// `at` in the last `frames`.
    pub(in crate::direct) fn page_out_of_sight(&self, at: u64, frames: u32) -> Option<u64> {
        let place = self.place(at).filter(|place| place.heap.kind == 0)?;
        let now = crate::copy_backing::frame_number() as u32;
        let named = place.read(|entry| {
            entry.observed.as_ref().is_some_and(|observed| now.wrapping_sub(observed.frame) <= frames)
        });
        (named != Some(true)).then(|| place.heap.start + (place.index / PAGE * PAGE) as u64 * place.heap.width)
    }

    /// `each` slot from `first` on, up to a page of them, that has another
    /// descriptor than `keys` says, which is told the new one.
    pub(in crate::direct) fn changed_in(&self, first: u64, keys: &mut [u64; PAGE], mut each: impl FnMut(u64)) {
        let Some(Place { heap, index }) = self.place(first) else { return };
        let slots = (heap.end - first) / heap.width;
        // Nearly always nothing has changed. All of them at once, that is a few
        // instructions a slot.
        if slots >= PAGE as u64 && heap.width == 32 {
            let mut other = 0;
            for (at, key) in keys.iter().enumerate() {
                // SAFETY: a page of slots of a registered heap, see `Place::words`.
                other |= key ^ unsafe { ((first + at as u64 * 32 + 4) as *const u64).read_unaligned() };
            }
            if other == 0 {
                return;
            }
        }
        for (key, index) in keys.iter_mut().zip(index..).take(slots as usize) {
            let place = Place { heap, index };
            let [tag, lo, hi] = place.words();
            let now = if tag == RECORD_TAG { u64::from(hi) << 32 | u64::from(lo) } else { 0 };
            if std::mem::replace(key, now) != now && now != 0 {
                each(place.at());
            }
        }
    }
}

/// A key no record has: a token of generation 0.
const NOBODY: u64 = 1;

/// What a record of a view that is all in its words names.
pub(super) fn slot_of_key(key: u64) -> Slot {
    let (lo, hi) = (key as u32, (key >> 32) as u32);
    if hi >> KIND_SHIFT == CONSTANT { constant_of(lo, hi) } else { plain_of(lo, hi) }
}

impl Tables {
    /// The title's record of a slot that is kept light ([`bindless::light`]).
    #[inline]
    pub(super) fn light_at(&self, place: Place<'_>) -> Option<u64> {
        let bindless = self.bindless.as_ref().filter(|_| place.heap.kind == 0)?;
        bindless.light_view(place.global()?).map(|view| view.key())
    }

    /// The entry and the native set have the slot again. What the set reads
    /// there is still the old view, and the next record replaces or clears it.
    #[inline]
    pub(super) fn unlight(&self, place: Place<'_>, entry: &mut Entry) {
        if place.heap.kind == 0
            && let Some((g, bindless)) = place.global().zip(self.bindless.as_ref())
            && bindless.unlight(g)
        {
            entry.known = Some(Known::new(NOBODY, crate::guest::mapping_epoch()));
            entry.observed = None;
        }
    }

    /// Brings a plain view of a region up to date without its entry. `None`
    /// for all else, which goes the long way then.
    #[inline]
    fn sync_light<'a>(
        &'a self,
        place: Place<'_>,
        entry: &mut Entry,
        native: &mut Option<HeldPage<'a>>,
        out: &mut Out,
    ) -> Option<(Meta, bool)> {
        if place.heap.kind != 0 {
            return None;
        }
        let bindless = self.bindless.as_ref()?;
        let g = place.global()?;
        let was = bindless.light_view(g);
        let [tag, lo, hi] = place.words();
        let key = u64::from(hi) << 32 | u64::from(lo);
        let constant = hi >> KIND_SHIFT == CONSTANT;
        let named = (tag == RECORD_TAG && (constant || hi >> KIND_SHIFT == NULL)).then(|| slot_of_key(key));
        let view = match named {
            Some(Slot::Constant { address, size }) if address != 0 && size != 0 => (address, size, constant_row_stride()),
            Some(Slot::Plain { address, size, stride }) => (address, size, stride),
            // Most likely an image view, and [`Tables::sync_image`] sees to it.
            _ if out.writes.short_images && tag == RECORD_TAG && hi >> KIND_SHIFT == 0 => return None,
            _ => {
                if was.is_some() {
                    bindless.let_go(native);
                    self.unlight(place, entry);
                }
                return None;
            }
        };
        // One the long way has brought in already stays there until it changes.
        if was.is_none() && entry.known.is_some_and(|known| known.key() == key) {
            return None;
        }
        let (address, size, stride) = view;
        let Out { writes, spans, kept, light, .. } = out;
        let Some((buffer, offset)) = spans.steady(address, u64::from(size), constant) else {
            if was.is_some() {
                bindless.let_go(native);
                self.unlight(place, entry);
            }
            return None;
        };
        if was.is_none() {
            bindless.let_go(native);
            if !bindless.make_light(writes, g) {
                return None;
            }
            (entry.known, entry.observed) = (None, None);
            if let Some(old @ (Slot::Buffer(_) | Slot::Image(_) | Slot::Sampler(_))) = entry.slot.take() {
                writes.retire(super::super::bindless::Keep::Slot(old));
            }
        }
        bindless.keep_light(kept, buffer);
        if *light == 2 {
            // The comparison looks into the page itself.
            bindless.let_go(native);
        }
        let changed = bindless.write_light(writes, g, key, buffer, offset, size, stride, *light == 2);
        crate::copy_backing::note_descriptor_probe(!changed);
        let kind = if constant { OBS_KIND_CONSTANT } else { OBS_KIND_BUFFER };
        Some(((kind, OBS_FLAG_PLAIN, g), changed))
    }
}

impl Tables {
    /// Brings a slot up to date that the title has given another image view
    /// shaders only sample, with the page of the native set held for the next
    /// one. `None` for all else, which goes the long way then.
    ///
    /// The title goes round its heap: of each table it makes the recorders
    /// find all slots changed, and most name one of a few hundred views that
    /// this recorder has met in this frame.
    fn sync_image<'a>(
        &'a self,
        place: Place<'_>,
        entry: &mut Entry,
        native: &mut Option<HeldPage<'a>>,
        speculative: bool,
        frame: u64,
        out: &mut Out,
    ) -> Option<Meta> {
        let words @ [tag, lo, hi] = place.words();
        if tag != RECORD_TAG || hi >> KIND_SHIFT != 0 || place.heap.kind != 0 {
            return None;
        }
        let key = u64::from(hi) << 32 | u64::from(lo);
        if entry.known.is_some_and(|known| known.key() == key) {
            return None;
        }
        let bindless = self.bindless.as_ref()?;
        let g = place.global()?;
        // Before the slot is written: what is mapped meanwhile is newer.
        let epoch = crate::guest::mapping_epoch();
        let (view, record) = out.met.find_image(&self.authored, key, frame)?;
        // The next but one: a table has its textures side by side.
        bindless.image_ahead(g + 2);
        place.heap.ahead(place.index + 2);
        if let Some(Slot::Image(was)) = &entry.slot
            && !Arc::ptr_eq(was, &view)
            && (view.mip_handle.is_some() || hold::on())
        {
            bindless.let_go(native);
            hold::take_over(was, &view);
        }
        if !bindless.hold(native, g) || !bindless.write_image(&mut out.writes, native.as_mut()?, g, &view, record) {
            bindless.let_go(native);
            return None;
        }
        crate::copy_backing::note_descriptor_probe(false);
        entry.known = Some(Known::new(key, epoch));
        entry.observed = Some(ObservedRecord {
            words,
            epoch: Epoch::new(epoch),
            frame: frame as u32,
            speculative,
            is_guest_buffer: false,
            slot_kind: OBS_KIND_IMAGE,
            slot_flags: 0,
            global_slot: g,
        });
        let old = entry.slot.replace(Slot::Image(view));
        out.let_go(old);
        Some((OBS_KIND_IMAGE, 0, g))
    }
}

/// How plain views get into the native set: constant buffer views
/// (`CORE2_SLOT_LANE`) and buffer views that shaders only read
/// (`CORE2_BUFFER_LANE`). One that changed goes the way of every descriptor:
/// through the token shards, for its memory, and to a page of the native set
/// that is locked for it. But a constant buffer view is all in its words, a
/// buffer view is mostly one this recorder has just met ([`Met`]), and the
/// memory is mostly in a span it has. So both can be written at once, with the
/// page held for the next one.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum Lane {
    /// As every other.
    #[default]
    Off,
    /// At once.
    On,
    /// As every other, and compared with what would have been written.
    Check,
}

impl Lane {
    /// `spans`: whether memory is looked for in them.
    pub(super) fn chosen(spans: bool, switch: crate::live::Id) -> Self {
        if !spans || !super::super::bindless::handle_stale_records() {
            return Self::Off;
        }
        match crate::live::int(switch) {
            0 => Self::Off,
            1 => Self::On,
            _ => Self::Check,
        }
    }
}

const CONSTANTS: usize = 0;
const BUFFERS: usize = 3;
const KNOWN: usize = 6;

/// Constant buffer views written at once, compared, and found different, the
/// same for buffer views, and how often [`Met`] had one.
type Counts = [u64; 7];

static LANES: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

pub(in crate::direct) fn lane_counts() -> Counts {
    LANES.each_ref().map(|count| count.load(Ordering::Relaxed))
}

const MET_BITS: u32 = 12;

/// The buffer views a recorder met in this frame, by the words that name them.
///
/// Four of five slots that changed to a buffer view say what another slot says
/// in the same frame. What a token names stays the same while it is alive, and
/// asking for it keeps it so for some frames (`authored::GRACE`). So a recorder
/// asks once per frame, and looks only for the memory again, in its [`Spans`].
/// It holds no view here: one that nobody else has any more is not known.
#[derive(Default)]
pub(super) struct Met {
    views: Vec<MetView>,
    images: Vec<MetImage>,
    known: u64,
}

#[derive(Default)]
struct MetView {
    /// No token has the words 0.
    key: u64,
    frame: u64,
    address: u64,
    size: u32,
    stride: u32,
    view: Weak<BufferDescriptor>,
}

/// An image view a recorder met in this frame, and its record in the native set.
#[derive(Default)]
struct MetImage {
    /// No token has the words 0.
    key: u64,
    frame: u64,
    /// Nobody if the token names something else, or a view that is written.
    view: Weak<View>,
    record: ([u32; 4], u32),
}

const IMAGE_BITS: u32 = 11;

impl Met {
    /// The image view that `key` names if shaders only sample it.
    #[inline]
    fn find_image(&mut self, authored: &Authored, key: u64, frame: u64) -> Option<(Arc<View>, ([u32; 4], u32))> {
        if self.images.is_empty() {
            self.images.resize_with(1 << IMAGE_BITS, MetImage::default);
        }
        let (lo, hi) = (key as u32, (key >> 32) as u32);
        let met = &mut self.images[(lo.wrapping_mul(0x9e37_79b9) >> (32 - IMAGE_BITS)) as usize];
        if met.key == key && met.frame == frame {
            return met.view.upgrade().map(|view| (view, met.record));
        }
        let view = match authored.value_used(lo, hi, Some(frame)) {
            Ok(Slot::Image(view)) if !view.writable && view.depth_storage.is_none() => view,
            _ => {
                *met = MetImage { key, frame, ..MetImage::default() };
                return None;
            }
        };
        if met.key != key || met.view.as_ptr() != Arc::as_ptr(&view) {
            met.record = (view.descriptor_words(), view.d16_numeric_kind());
            met.view = Arc::downgrade(&view);
            met.key = key;
        }
        met.frame = frame;
        Some((view, met.record))
    }

    /// The view that `key` names with its address, size and stride if it is
    /// plain, or else what the token names.
    #[inline]
    #[allow(clippy::type_complexity)]
    fn find(
        &mut self,
        authored: &Authored,
        key: u64,
        frame: u64,
    ) -> Result<(Arc<BufferDescriptor>, (u64, u32, u32)), Result<Slot, &'static str>> {
        if self.views.is_empty() {
            self.views.resize_with(1 << MET_BITS, MetView::default);
        }
        let (lo, hi) = (key as u32, (key >> 32) as u32);
        let met = &mut self.views[(lo.wrapping_mul(0x9e37_79b9) >> (32 - MET_BITS)) as usize];
        if met.key == key
            && met.frame == frame
            && let Some(view) = met.view.upgrade()
        {
            self.known += 1;
            return Ok((view, (met.address, met.size, met.stride)));
        }
        let view = match authored.value_used(lo, hi, Some(frame)) {
            Ok(Slot::Buffer(view)) => view,
            other => return Err(other),
        };
        if met.key != key || met.view.as_ptr() != Arc::as_ptr(&view) {
            let Some((address, size, stride)) = view.plain() else { return Err(Ok(Slot::Buffer(view))) };
            *met = MetView { key, frame, address, size, stride, view: Arc::downgrade(&view) };
        }
        met.frame = frame;
        Ok((view, (met.address, met.size, met.stride)))
    }
}

/// A plain view of memory in a slot where the tables have something else.
struct Short {
    global: u32,
    key: u64,
    address: u64,
    size: u32,
    stride: u32,
    /// Where it is in the buffer the spans found last.
    offset: u64,
    value: Slot,
}

impl Short {
    /// `None` for all that goes the long way: other kinds, a slot that says
    /// what the tables have already, and memory that is not in a span or not
    /// at its own place. What a token was found to name is in `named` then.
    #[inline]
    fn find(
        tables: &Tables,
        place: Place<'_>,
        entry: &Entry,
        words: [u32; 3],
        frame: u64,
        out: &mut Out,
        named: &mut Option<Named>,
    ) -> Option<Self> {
        let [tag, lo, hi] = words;
        if tag != RECORD_TAG || place.heap.kind != 0 {
            return None;
        }
        let kind = hi >> KIND_SHIFT;
        let lane = match kind {
            CONSTANT => out.lane,
            0 => out.buffers,
            NULL if (hi & GENERATIONS, lo) != (0, 0) => out.buffers,
            _ => Lane::Off,
        };
        let key = u64::from(hi) << 32 | u64::from(lo);
        if lane == Lane::Off
            || entry.known.is_some_and(|known| known.key() == key)
            || entry.observed.as_ref().is_some_and(|observed| observed.words == words)
        {
            return None;
        }
        let global = place.global()?;
        let (value, (address, size, stride)) = if kind == CONSTANT {
            let value = constant_of(lo, hi);
            let Slot::Constant { address, size } = value else { return None };
            if address == 0 || size == 0 {
                return None;
            }
            (value, (address, size, constant_row_stride()))
        } else if kind == NULL {
            let value = plain_of(lo, hi);
            let Slot::Plain { address, size, stride } = value else { return None };
            (value, (address, size, stride))
        } else {
            match out.met.find(&tables.authored, key, frame) {
                Ok((view, memory)) => (Slot::Buffer(view), memory),
                Err(other) => {
                    *named = Some((key, other));
                    return None;
                }
            }
        };
        let offset = out.spans.find(address, u64::from(size), kind == CONSTANT).filter(|_| {
            let buffer = out.spans.buffer();
            buffer.copy_id == 0 && buffer.direct_guest.is_none() && !buffer.is_dead()
        });
        let Some(offset) = offset else {
            *named = (kind != CONSTANT).then_some((key, Ok(value)));
            return None;
        };
        Some(Self { global, key, address, size, stride, offset, value })
    }

    fn constant(&self) -> bool {
        matches!(self.value, Slot::Constant { .. })
    }

    /// `ring`: of a constant buffer view, where it is in card memory.
    fn view<'a>(&self, buffer: &'a Arc<crate::memory::Buffer>, ring: Option<(&'a Arc<crate::memory::Buffer>, u64)>) -> PlainView<'a> {
        let (buffer, offset) = ring.unwrap_or((buffer, self.offset));
        PlainView { address: self.address, size: self.size, buffer, offset, stride: self.stride }
    }

    fn meta(&self) -> Meta {
        (if self.constant() { OBS_KIND_CONSTANT } else { OBS_KIND_BUFFER }, OBS_FLAG_PLAIN, self.global)
    }

    /// What the tables have for it from now on.
    fn note(self, entry: &mut Entry, words: [u32; 3], epoch: u64, frame: u32, speculative: bool) -> Option<Slot> {
        let (slot_kind, slot_flags, global_slot) = self.meta();
        entry.known = Some(Known::new(self.key, epoch));
        entry.observed = Some(ObservedRecord {
            words,
            epoch: Epoch::new(epoch),
            frame,
            speculative,
            is_guest_buffer: true,
            slot_kind,
            slot_flags,
            global_slot,
        });
        entry.slot.replace(self.value)
    }

    /// Whether they have it so.
    fn noted(&self, entry: &Entry, words: [u32; 3], speculative: bool) -> bool {
        let same = match (&entry.slot, &self.value) {
            (Some(Slot::Constant { address, size }), Slot::Constant { .. }) => {
                (*address, *size) == (self.address, self.size)
            }
            (Some(Slot::Plain { address, size, stride }), Slot::Plain { .. }) => {
                (*address, *size, *stride) == (self.address, self.size, self.stride)
            }
            (Some(Slot::Buffer(has)), Slot::Buffer(view)) => Arc::ptr_eq(has, view),
            _ => false,
        };
        same && entry.known.is_some_and(|known| known.key() == self.key)
            && entry.observed.as_ref().is_some_and(|seen| {
                (seen.words, seen.speculative, seen.is_guest_buffer) == (words, speculative, true)
                    && (seen.slot_kind, seen.slot_flags, seen.global_slot) == self.meta()
            })
    }
}
/// Brings slots up to date side by side with other recorders: holds the page
/// of the last one, and the tables with everybody else.
pub(in crate::direct) struct Cursor<'a> {
    tables: &'a Tables,
    device: &'a Device,
    heap: Option<&'a HeapSlots>,
    page: Option<(usize, MutexGuard<'a, Page>)>,
    /// The page of the native set for [`Lane::On`], let go of before anything
    /// else looks at the native set, and before `page`.
    native: Option<HeldPage<'a>>,
    /// For [`lane_counts`].
    counts: Counts,
    out: &'a mut Out,
    /// Slots that were not as the tables had them.
    pub(in crate::direct) changed: usize,
    /// For `SLOT_CARRY`: what those had behind their record.
    carried: Option<[u64; 4]>,
    /// Current frame number and refresh flag cached once per cursor chunk.
    frame: u64,
    refresh_records: bool,
    fast_fresh: bool,
}

impl<'a> Cursor<'a> {
    pub(in crate::direct) fn new(tables: &'a Tables, device: &'a Device, out: &'a mut Out) -> Self {
        let carried = crate::live::on(crate::live::Id::SlotCarry).then_some([0; 4]);
        let frame = crate::copy_backing::frame_number();
        let refresh_records = super::super::binding_validate::refresh_buffer_records();
        let fast_fresh = crate::live::on(crate::live::Id::SyncLaneFastFresh);
        // Every other way writes the record into the slot as well.
        out.writes.short_images = crate::live::at_once(crate::live::AT_ONCE_IMAGES)
            && out.spans.on()
            && !refresh_records
            && crate::copy_backing::enabled()
            && super::super::bindless::handle_stale_records()
            && tables.bindless.as_ref().is_some_and(|bindless| bindless.takes_short_images());
        Self {
            tables,
            device,
            heap: None,
            page: None,
            native: None,
            counts: [0; 7],
            out,
            changed: 0,
            carried,
            frame,
            refresh_records,
            fast_fresh,
        }
    }

    #[inline]
    pub(in crate::direct) fn spans(&mut self) -> &mut super::super::spans::Spans {
        &mut self.out.spans
    }

    /// `at` is brought up to date a few slots from now (`CORE2_SLOTS_AHEAD`):
    /// the title's descriptor, what the tables know of it and what the native
    /// set holds for it lie in four places, all out of the caches since the
    /// title came by the last time.
    #[inline]
    pub(in crate::direct) fn ahead(&self, at: u64) {
        let Some(heap) = self.heap.filter(|heap| at >= heap.start && at < heap.end) else { return };
        let index = if heap.width == 32 { (at - heap.start) >> 5 } else { (at - heap.start) / heap.width } as usize;
        super::super::bindless::fetch(at as *const u8, 1);
        heap.ahead(index);
        if let Some((bindless, first)) = self.tables.bindless.as_ref().zip(heap.native.filter(|_| heap.kind == 0)) {
            bindless.ahead(first + index as u32);
        }
    }

    /// Brings `at` up to date. What it names, and the view if it is an image.
    #[inline]
    pub(in crate::direct) fn sync(&mut self, at: u64, speculative: bool) -> Option<(Meta, Option<&Arc<View>>)> {
        let place = match self.heap {
            Some(heap) if at >= heap.start && at < heap.end && (at - heap.start).is_multiple_of(heap.width) => {
                Place { heap, index: ((at - heap.start) / heap.width) as usize }
            }
            _ => {
                self.leave();
                let place = self.tables.place(at)?;
                self.heap = Some(place.heap);
                place
            }
        };
        let page = place.index / PAGE;
        if self.page.as_ref().is_none_or(|(held, _)| *held != page) {
            self.leave();
            self.page = Some((page, place.heap.page(page)));
        }
        let (_, entries) = self.page.as_mut().expect("just taken");
        let entry = &mut entries[place.index % PAGE];
        if self.out.light != 0
            && let Some((meta, changed)) = self.tables.sync_light(place, entry, &mut self.native, self.out)
        {
            self.changed += usize::from(changed);
            if let Some(seen) = &mut self.out.seen {
                let [_, lo, hi] = place.words();
                let kind = usize::from(meta.0 != OBS_KIND_CONSTANT);
                seen.note(speculative, changed.then_some((kind, u64::from(hi) << 32 | u64::from(lo))));
            }
            return Some((meta, None));
        }
        let short = if self.out.writes.short_images {
            let short = self.tables.sync_image(place, entry, &mut self.native, speculative, self.frame, self.out);
            if short.is_none()
                && self.tables.light_at(place).is_some()
                && let Some(bindless) = &self.tables.bindless
            {
                bindless.let_go(&mut self.native);
                self.tables.unlight(place, entry);
            }
            short
        } else {
            None
        };
        let (meta, changed) = if let Some(meta) = short {
            (meta, true)
        } else if (self.out.lane, self.out.buffers) == (Lane::Off, Lane::Off) {
            self.tables.sync_entry(self.device, place, entry, speculative, None, self.out)
        } else {
            let lane = (&mut self.native, &mut self.counts);
            sync_by_lane(
                self.tables,
                self.device,
                lane,
                place,
                entry,
                speculative,
                self.frame,
                self.refresh_records,
                self.fast_fresh,
                self.out,
            )
        };
        self.changed += usize::from(changed);
        if changed
            && let Some(carried) = &mut self.carried
            && place.heap.kind == 0
        {
            let words = place.words();
            if words[0] == RECORD_TAG {
                carried[authored::carry::look(place.at(), words)] += 1;
            }
        }
        if let Some(seen) = &mut self.out.seen {
            let [_, lo, hi] = place.words();
            let kind = kind_in_log(entry.slot.as_ref());
            seen.note(speculative, changed.then_some((kind, u64::from(hi) << 32 | u64::from(lo))));
        }
        let view = match &entry.slot {
            Some(Slot::Image(view)) => Some(view),
            Some(Slot::Constant { address, size }) => {
                self.out.ring.constant(*address, *size);
                None
            }
            Some(Slot::Plain { address, .. }) => {
                self.out.ring.plain(*address);
                None
            }
            _ => None,
        };
        Some((meta, view))
    }

    /// Lets the page go. What was written to its slots is in the set first,
    /// so that nobody can write a slot after us and have it replaced by us.
    pub(in crate::direct) fn leave(&mut self) {
        if let Some(bindless) = &self.tables.bindless {
            bindless.let_go(&mut self.native);
            bindless.send(&mut self.out.writes);
        }
        self.page = None;
    }
}

/// [`Tables::sync_entry`] with a [`Lane`] of their own for plain views.
#[allow(clippy::too_many_arguments)]
fn sync_by_lane<'a>(
    tables: &'a Tables,
    device: &Device,
    (native, counts): (&mut Option<HeldPage<'a>>, &mut Counts),
    place: Place<'_>,
    entry: &mut Entry,
    speculative: bool,
    frame: u64,
    refresh_records: bool,
    fast_fresh: bool,
    out: &mut Out,
) -> (Meta, bool) {
    let Some(bindless) = &tables.bindless else {
        return tables.sync_entry(device, place, entry, speculative, None, out);
    };
    if out.light == 0 && tables.light_at(place).is_some() {
        // Kept light before the switch went off: the short way below writes the entry and the set.
        bindless.let_go(native);
        tables.unlight(place, entry);
    }
    let words = place.words();
    // Before the memory is looked for: what is mapped meanwhile is newer.
    let epoch = crate::guest::mapping_epoch();
    if fast_fresh
        && !refresh_records
        && let Some(observed) = &entry.observed
        && observed.words == words
        && (speculative || !observed.speculative)
        && observed.epoch.get() == epoch
        && observed.frame == frame as u32
    {
        crate::copy_backing::note_descriptor_probe(true);
        return ((observed.slot_kind, observed.slot_flags, observed.global_slot), false);
    }
    let mut named = None;
    let mut short = Short::find(tables, place, entry, words, frame, out, &mut named);
    let (lane, count) = match &short {
        Some(short) if short.constant() => (out.lane, CONSTANTS),
        Some(_) => (out.buffers, BUFFERS),
        None => (Lane::Off, CONSTANTS),
    };
    if lane == Lane::On
        && let Some(short) = short.take_if(|short| bindless.hold(native, short.global))
        && let Some(held) = native
    {
        counts[count] += 1;
        crate::copy_backing::note_descriptor_probe(false);
        let ring = if short.constant() { out.ring.place(short.address, short.size) } else { None };
        let view = short.view(out.spans.buffer(), ring);
        bindless.write_plain(&mut out.writes, held, short.global, &short.value, &view);
        let meta = short.meta();
        let old = short.note(entry, words, epoch, frame as u32, speculative);
        out.let_go(old);
        return (meta, true);
    }
    bindless.let_go(native);
    let Some(short) = short.filter(|_| lane == Lane::Check) else {
        return tables.sync_entry(device, place, entry, speculative, named, out);
    };
    let buffer = out.spans.buffer().clone();
    let (meta, changed) = tables.sync_entry(device, place, entry, speculative, None, out);
    // The title may have written the slot or mapped something since, and both be right.
    if place.words() == words
        && out.spans.find(short.address, u64::from(short.size), short.constant()) == Some(short.offset)
        && Arc::ptr_eq(out.spans.buffer(), &buffer)
    {
        counts[count + 1] += 1;
        let ring = if short.constant() { super::super::ring::place(short.address, short.size) } else { None };
        let tables_same = short.noted(entry, words, speculative) && (meta, changed) == (short.meta(), true);
        let native_same = bindless.has_plain(short.global, &short.view(&buffer, ring));
        if !tables_same || !native_same {
            counts[count + 2] += 1;
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
                eprintln!(
                    "oldwolf core2 lane differs | at={:#x} global={} constant={} address={:#x} size={} tables_same={tables_same} native_same={native_same} meta={meta:?} changed={changed} speculative={speculative}",
                    place.at(), short.global, short.constant(), short.address, short.size,
                );
            }
        }
    }
    (meta, changed)
}
impl Drop for Cursor<'_> {
    fn drop(&mut self) {
        self.leave();
        if let Some(bindless) = &self.tables.bindless {
            bindless.hand_over(&mut self.out.writes);
        }
        if let Some(carried) = self.carried {
            for (all, count) in authored::carry::COUNTS[authored::carry::COPIES..].iter().zip(carried) {
                all.fetch_add(count, Ordering::Relaxed);
            }
        }
        self.counts[KNOWN] = std::mem::take(&mut self.out.met.known);
        for (all, count) in LANES.iter().zip(self.counts) {
            if count != 0 {
                all.fetch_add(count, Ordering::Relaxed);
            }
        }
    }
}
