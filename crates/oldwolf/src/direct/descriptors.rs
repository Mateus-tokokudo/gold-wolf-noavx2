use std::{
    collections::{BTreeMap, HashMap, HashSet},
    hash::{BuildHasher, Hasher},
    ptr,
    sync::{
        Arc, Mutex, OnceLock, Weak,
        atomic::{AtomicU64, Ordering},
    },
};

/// `views` access of one draw prepare. Read mode (`OLDWOLF_VIEWS_READ_FAST`,
/// default on) lets the title record threads resolve in parallel; a handle that
/// needs a real sync is deferred, and the write lock is taken only for those.
/// Write mode = the old single exclusive section.
pub(super) struct ViewsAccess<'a> {
    lock: &'a super::SpinRw<Tables>,
    read: Option<std::sync::RwLockReadGuard<'a, Tables>>,
    write: Option<std::sync::RwLockWriteGuard<'a, Tables>>,
}

impl<'a> ViewsAccess<'a> {
    pub(super) fn new(lock: &'a super::SpinRw<Tables>, read_fast: bool) -> Self {
        if read_fast {
            Self { lock, read: Some(lock.read().unwrap_or_else(|e| e.into_inner())), write: None }
        } else {
            Self { lock, read: None, write: Some(lock.lock().unwrap_or_else(|e| e.into_inner())) }
        }
    }

    /// Exclusive access; a read guard is given up first (no upgrade in std).
    pub(super) fn write(&mut self) -> &mut Tables {
        if self.write.is_none() {
            self.read = None;
            self.write = Some(self.lock.lock().unwrap_or_else(|e| e.into_inner()));
        }
        self.write.as_mut().expect("views write guard")
    }

    /// Runs `f` with the tables to itself, and shares them again behind it if
    /// it did before.
    fn exclusive<R>(&mut self, f: impl FnOnce(&mut Tables) -> R) -> R {
        if let Some(views) = &mut self.write {
            return f(views);
        }
        let result = f(self.write());
        let mut views = self.write.take().expect("just taken");
        views.flush();
        self.read = Some(std::sync::RwLockWriteGuard::downgrade(views));
        result
    }

    #[cfg(test)]
    pub(super) fn is_shared(&self) -> bool {
        self.write.is_none()
    }

    /// Sync `at` now, unless read mode sees it unchanged this frame.
    pub(super) fn sync_now(&mut self, device: &Device, at: u64) {
        if self.write.is_none() && self.fresh(at, false) {
            return;
        }
        self.exclusive(|views| views.sync_slot(device, at, false));
    }

    /// Write mode syncs at once (old order); read mode queues changed handles.
    pub(super) fn sync_or_defer(&mut self, device: &Device, at: u64, speculative: bool, stale: &mut Vec<(u64, bool)>) {
        if let Some(views) = &mut self.write {
            views.sync_slot(device, at, speculative);
        } else if !self.fresh(at, speculative) {
            stale.push((at, speculative));
        }
    }

    /// Discovery: what a descriptor names, if the tables have it as it is in
    /// title memory.
    pub(super) fn known_static(&self, at: u64) -> Option<(u8, u8, u32)> {
        self.fresh_meta(at, false)
    }

    /// The same for one the shaders may only reach.
    pub(super) fn known_dynamic(&self, at: u64, order_shader_writes: bool, want_copy: bool) -> Option<DynamicSlotMeta> {
        let meta = self.fresh_meta(at, true)?;
        Some(Tables::dynamic_meta(Some(meta), order_shader_writes, want_copy))
    }

    /// Brings descriptors up to date in one hold of the tables, which are
    /// free for others behind it.
    pub(super) fn sync_statics(&mut self, device: &Device, slots: &[u64]) -> Vec<Option<(u8, u8, u32)>> {
        self.exclusive(|views| slots.iter().map(|&at| views.sync_and_meta_static(device, at)).collect())
    }

    pub(super) fn sync_dynamics(
        &mut self,
        device: &Device,
        slots: &[u64],
        order_shader_writes: bool,
        want_copy: bool,
    ) -> Vec<DynamicSlotMeta> {
        self.exclusive(|views| {
            slots.iter().map(|&at| views.sync_and_classify_dynamic(device, at, order_shader_writes, want_copy)).collect()
        })
    }

    /// Discovery: `sync_and_meta_static` without the write lock when fresh.
    pub(super) fn meta_static(&mut self, device: &Device, at: u64) -> Option<(u8, u8, u32)> {
        if self.write.is_none() && let Some(meta) = self.fresh_meta(at, false) {
            return Some(meta);
        }
        self.exclusive(|views| views.sync_and_meta_static(device, at))
    }

    /// Discovery: `sync_and_classify_dynamic` without the write lock when fresh.
    pub(super) fn classify_dynamic(&mut self, device: &Device, at: u64, order_shader_writes: bool, want_copy: bool) -> DynamicSlotMeta {
        if self.write.is_none() && let Some(meta) = self.fresh_meta(at, true) {
            return Tables::dynamic_meta(Some(meta), order_shader_writes, want_copy);
        }
        self.exclusive(|views| views.sync_and_classify_dynamic(device, at, order_shader_writes, want_copy))
    }

    /// Flush queued descriptor writes; a reader takes the write lock only if
    /// something is queued (every writer flushes before it lets go).
    pub(super) fn flush_pending(&mut self) {
        if self.write.is_none() && !self.bindless.as_ref().is_some_and(|b| b.has_pending()) {
            return;
        }
        self.exclusive(Tables::flush);
    }

    /// Syncs the queued handles and flushes; nothing to do when all were fresh.
    pub(super) fn finish(&mut self, device: &Device, stale: &[(u64, bool)]) {
        if stale.is_empty() && self.write.is_none() {
            return;
        }
        self.exclusive(|views| {
            for &(at, speculative) in stale {
                views.sync_slot(device, at, speculative);
            }
            views.flush();
        });
    }
}

impl std::ops::Deref for ViewsAccess<'_> {
    type Target = Tables;
    fn deref(&self) -> &Tables {
        self.write.as_deref().or(self.read.as_deref()).expect("views guard")
    }
}

/// Fast non-cryptographic hasher for u64 descriptor handle tables and per-batch
/// discovery sets (avoids SipHash-1-3 across ~300k descriptor probes/frame).
#[derive(Clone, Copy, Default)]
pub(super) struct FastU64BuildHasher;

#[derive(Default)]
pub(super) struct FastU64Hasher(u64);

impl Hasher for FastU64Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        // The low bits pick the bucket, and a product has nothing in them for
        // keys that are multiples of a descriptor.
        self.0.rotate_left(26)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.write_u64(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
}

impl BuildHasher for FastU64BuildHasher {
    type Hasher = FastU64Hasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastU64Hasher(0)
    }
}

pub(super) type FastMap<K, V> = HashMap<K, V, FastU64BuildHasher>;
pub(super) type FastSet<T> = HashSet<T, FastU64BuildHasher>;

/// The images one batch reads, found by discovery, and the handles whose image
/// an earlier command of the batch already made ready for shader reads.
/// Preparing it again only repeats checks; ~13,000 commands with ~100 handles
/// each do that every world frame. A new title mapping or a new image at a
/// title address can change what a handle resolves to and starts over.
/// Set `OLDWOLF_REUSE_READY_IMAGES=0` to prepare every image per command.
#[derive(Default)]
pub(super) struct BatchImages {
    pub(super) views: FastMap<u64, Arc<View>>,
    ready: Option<std::cell::RefCell<Ready>>,
}

#[derive(Default)]
struct Ready {
    stamp: (u64, u64),
    handles: FastSet<u64>,
    writable: FastSet<u64>,
}

impl BatchImages {
    pub(super) fn new(reuse: bool) -> Self {
        Self { views: FastMap::default(), ready: reuse.then(Default::default) }
    }

    /// Room for so many: the maps grow from nothing in every segment otherwise.
    pub(super) fn reserve(&mut self, images: usize) {
        self.views.reserve(images);
        if let Some(ready) = &self.ready {
            ready.borrow_mut().handles.reserve(images);
        }
    }

    /// The views of `reads` this command still has to prepare, each once.
    pub(super) fn pending(&self, device: &Device, reads: &[u64]) -> Vec<(u64, Arc<View>)> {
        let mut ready = self.ready.as_ref().map(|ready| ready.borrow_mut());
        if let Some(ready) = &mut ready {
            let stamp = (device.address_images_gen(), crate::guest::mapping_epoch());
            if ready.stamp != stamp {
                ready.stamp = stamp;
                ready.handles.clear();
                ready.writable.clear();
            }
        }
        let mut pending: Vec<(u64, Arc<View>)> = Vec::new();
        let mut seen = FastSet::default();
        for &at in reads {
            if ready.as_ref().is_some_and(|ready| ready.handles.contains(&at)) {
                continue;
            }
            if let Some(view) = self.views.get(&at) && seen.insert(Arc::as_ptr(view).addr()) {
                pending.push((at, view.clone()));
            }
        }
        pending
    }

    /// O(1) check: returns `Some(saw_written)` when every image view in this
    /// batch is already prepared (zero handle iteration, zero hash lookups).
    pub(super) fn all_ready_fast(
        &self,
        device: &Device,
        reads: &[u64],
        allow_ready_writable: bool,
    ) -> Option<bool> {
        if reads.is_empty() || self.views.is_empty() {
            return Some(false);
        }
        if !allow_ready_writable {
            return None;
        }
        let ready = self.ready.as_ref()?.borrow();
        let stamp = (device.address_images_gen(), crate::guest::mapping_epoch());
        if ready.stamp == stamp && ready.handles.len() + ready.writable.len() >= self.views.len() {
            return Some(!ready.writable.is_empty());
        }
        None
    }

    /// Zero-alloc fast path into a caller-reused buffer (`OLDWOLF_FAST_DISPATCH_RECORD=1`
    /// or `OLDWOLF_FAST_DRAW_RECORD=1`). Checks `self.views` first (1 probe for non-images),
    /// skips already-ready read-only and (when allowed) steady-state writable UAV images,
    /// and avoids `FastSet` allocation for small pending counts.
    /// Returns `true` if any handle hit `ready.writable`.
    pub(super) fn pending_into(
        &self,
        device: &Device,
        reads: &[u64],
        allow_ready_writable: bool,
        out: &mut Vec<(u64, Arc<View>)>,
    ) -> bool {
        out.clear();
        if reads.is_empty() || self.views.is_empty() {
            return false;
        }
        let mut ready = self.ready.as_ref().map(|ready| ready.borrow_mut());
        if let Some(ready) = &mut ready {
            let stamp = (device.address_images_gen(), crate::guest::mapping_epoch());
            if ready.stamp != stamp {
                ready.stamp = stamp;
                ready.handles.clear();
                ready.writable.clear();
            } else if allow_ready_writable
                && ready.handles.len() + ready.writable.len() >= self.views.len()
            {
                return !ready.writable.is_empty();
            }
        }
        let mut saw_written = false;
        let mut seen_overflow: Option<FastSet<usize>> = None;
        for &at in reads {
            let Some(view) = self.views.get(&at) else {
                continue;
            };
            if let Some(ready) = ready.as_deref() {
                if view.writable {
                    if allow_ready_writable && ready.writable.contains(&at) {
                        saw_written = true;
                        continue;
                    }
                } else if ready.handles.contains(&at) {
                    continue;
                }
            }
            let ptr = Arc::as_ptr(view).addr();
            let dup = if let Some(seen) = seen_overflow.as_mut() {
                !seen.insert(ptr)
            } else if out.len() < 8 {
                out.iter().any(|(_, v)| Arc::as_ptr(v).addr() == ptr)
            } else {
                let mut set = FastSet::default();
                for (_, v) in out.iter() {
                    set.insert(Arc::as_ptr(v).addr());
                }
                let is_new = set.insert(ptr);
                seen_overflow = Some(set);
                !is_new
            };
            if !dup {
                out.push((at, view.clone()));
            }
        }
        saw_written
    }

    pub(super) fn set_ready(&self, at: u64) {
        if let Some(ready) = &self.ready {
            ready.borrow_mut().handles.insert(at);
        }
    }

    pub(super) fn set_ready_writable(&self, at: u64) {
        if let Some(ready) = &self.ready {
            ready.borrow_mut().writable.insert(at);
        }
    }
}

/// `OLDWOLF_FAST_DESC_SYNC=1` (default OFF): keep warm descriptor sync hits on
/// the shared read lock across frame boundaries and unrelated mapping-epoch
/// bumps by updating `ObservedRecord.{frame,epoch}` and `record_last_use`
/// atomically and validating `SlotRange::{Core,Direct}` ranges via `AddressLease`.
pub(super) fn fast_desc_sync() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    #[cfg(test)]
    if let Some(v) = TEST_FAST_DESC_SYNC.with(std::cell::Cell::get) {
        return v;
    }
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_FAST_DESC_SYNC").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    static TEST_FAST_DESC_SYNC: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) fn set_test_fast_desc_sync(val: Option<bool>) {
    TEST_FAST_DESC_SYNC.with(|c| c.set(val));
}

pub(super) fn reuse_ready_images() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_REUSE_READY_IMAGES").is_none_or(|v| v != "0"))
}

pub(super) fn coalesced_discovery() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::copy_backing::enabled()
        && *ON.get_or_init(|| std::env::var_os("OLDWOLF_COALESCED_DISCOVERY").is_none_or(|v| v != "0"))
}

/// Fuse descriptor `sync` + slot classification + global bindless slot lookup
/// into a single `ObservedRecord` lookup on warm hits (zero `find_heap`,
/// `slots.get`, or `bases.get` calls on unchanged descriptors).
/// Set `OLDWOLF_FAST_DISCOVERY=0` to revert to the multi-lookup path.
pub(super) fn fast_discovery() -> bool {
    crate::copy_backing::enabled() && crate::live::on(crate::live::Id::FastDiscovery)
}

use anyhow::{Context, Result, ensure};
use ash::vk::{self, Handle};

use crate::image::{Image, ImageMeta};

use super::{Device, Ref, Resource, ResourceDesc, This, ViewHeapDesc, placed::Texture};

mod authored;
mod entries;
pub(super) mod hold;
pub(super) mod staged;
#[cfg(test)]
mod entries_tests;
pub(super) use authored::carry;
pub(super) use authored::lazy;
pub(super) use entries::{Cursor, Meta, PAGE, lane_counts, shared, side_by_side};
use entries::{Entry, HeapSlots, Place};
pub(super) use authored::{Authored, HeapMap, Look, settle_seeing, slot_at};
#[cfg(test)]
pub(super) use authored::settle;

#[derive(Default)]
pub(super) struct Tables {
    pub(super) draw_tables: Option<Arc<super::native_tables::Pool>>,
    heaps: BTreeMap<u64, ViewHeapDesc>,
    /// Flat L1-friendly sorted mirror of `heaps`: `(start, end, stride, kind)`.
    heap_ranges: Vec<(u64, u64, u64, u32)>,
    /// The slots of those heaps, in the same order.
    heap_slots: Vec<HeapSlots>,
    /// Currently resident lazy/evictable textures (keyed by `Arc::as_ptr` addr)
    /// and the `View`s backed by each.
    pub(super) resident_placed: BTreeMap<usize, (Arc<Texture>, Vec<Weak<View>>)>,
    /// FIFO allocation-order queue of host-spilled texture keys for O(k) clock
    /// reclaim under `OLDWOLF_SPILL_RECLAIM=1`.
    pub(super) spilled_queue: std::collections::VecDeque<usize>,
    pub(super) texture_reclaim_cursor: Option<usize>,
    /// `OLDWOLF_NATIVE=1`: shader-visible descriptors also land in the
    /// shared native set (`bindless`).
    pub(super) bindless: Option<super::bindless::Bindless>,
    /// What the set is made from when the first shader-visible view heap
    /// arrives (sized to it).
    pub(super) native_setup: Option<(Arc<crate::gpu::Gpu>, super::bindless::Shared)>,
    /// What the title wrote, and what records name.
    pub(super) authored: Arc<Authored>,
}

pub(super) const OBS_KIND_NONE: u8 = 0;
pub(super) const OBS_KIND_IMAGE: u8 = 1;
pub(super) const OBS_KIND_BUFFER: u8 = 2;
pub(super) const OBS_KIND_CONSTANT: u8 = 3;

pub(super) const OBS_FLAG_WRITABLE: u8 = 1 << 0;
pub(super) const OBS_FLAG_DEPTH_STORAGE: u8 = 1 << 1;
/// Title memory the card has at its place and no shader writes through the
/// slot: who reads it leaves nothing to look after.
pub(super) const OBS_FLAG_PLAIN: u8 = 1 << 2;

/// What a writer of slots still has to send, and where it found the memory of
/// the last ones.
#[derive(Default)]
pub(super) struct Out {
    writes: super::bindless::Writes,
    spans: super::spans::Spans,
    /// Counts what is looked at, with `CORE2_REUSE_COUNT`.
    pub(super) seen: Option<Box<super::core2::reuse::Seen>>,
    /// For constant buffer views, and for buffer views.
    lane: entries::Lane,
    buffers: entries::Lane,
    met: entries::Met,
    /// `CORE2_LIGHT_SLOTS`, for the segment.
    light: i64,
    kept: super::bindless::light::Kept,
    /// Constants for the card (`RING_MIRROR`).
    pub(super) ring: super::ring::Wants,
}

/// What a token names, by its words.
type Named = (u64, Result<Slot, &'static str>);

impl Out {
    /// For the slots of one segment (`CORE2_FAST_SLOTS`).
    pub(super) fn begin(&mut self, fast: bool) {
        self.spans.set(fast);
        self.writes.in_a_row = fast;
        self.lane = entries::Lane::chosen(self.spans.on(), crate::live::Id::Core2SlotLane);
        self.buffers = entries::Lane::chosen(self.spans.on(), crate::live::Id::Core2BufferLane);
        let light = self.spans.on() && super::ring::off() && super::bindless::handle_stale_records();
        self.light = if light { crate::live::int(crate::live::Id::Core2LightSlots) } else { 0 };
    }

    /// What a slot named before it was written again.
    fn let_go(&mut self, old: Option<Slot>) {
        match old {
            // One that is all in its record has nothing to keep alive, and
            // the memory of a buffer is kept by itself. The last to hold a
            // buffer lets go of it where no slot is held.
            None | Some(Slot::Constant { .. } | Slot::Plain { .. } | Slot::Address { .. } | Slot::Null) => {}
            Some(Slot::Buffer(old)) if self.spans.on() && Arc::strong_count(&old) > 1 => {}
            Some(old) => self.writes.retire(super::bindless::Keep::Slot(old)),
        }
    }

    pub(super) fn end(&mut self) {
        self.ring.end();
        self.spans.end();
    }
}

/// A mapping epoch in four bytes. It counts the changes of the title's
/// address space, a few thousand in a run.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Epoch(std::num::NonZeroU32);

impl Epoch {
    fn new(epoch: u64) -> Self {
        Self(std::num::NonZeroU32::new((epoch + 1) as u32).expect("a mapping epoch below 2^32"))
    }

    fn get(self) -> u64 {
        u64::from(self.0.get()) - 1
    }
}

/// The record last published for a slot, and in which mapping epoch.
#[derive(Clone, Copy)]
struct Known {
    words: [u32; 2],
    epoch: Epoch,
}

impl Known {
    fn new(key: u64, epoch: u64) -> Self {
        Self { words: [key as u32, (key >> 32) as u32], epoch: Epoch::new(epoch) }
    }

    fn key(self) -> u64 {
        u64::from(self.words[1]) << 32 | u64::from(self.words[0])
    }
}

struct ObservedRecord {
    words: [u32; 3],
    epoch: Epoch,
    /// Of the frame number; it is only asked whether it is the same.
    frame: u32,
    speculative: bool,
    is_guest_buffer: bool,
    slot_kind: u8,
    slot_flags: u8,
    /// Kind-0 bindless global slot, or `u32::MAX` if not in a kind-0 shader-visible heap.
    global_slot: u32,
}

#[derive(Clone, Copy, Default)]
pub(super) struct DynamicSlotMeta {
    pub(super) depth_uav: bool,
    pub(super) storage_image: bool,
    pub(super) storage_buffer: bool,
    pub(super) copy_global: u32,
}

#[inline]
fn classify_slot(slot: Option<&Slot>) -> (u8, u8) {
    match slot {
        Some(Slot::Image(view)) => {
            let mut flags = 0u8;
            if view.writable {
                flags |= OBS_FLAG_WRITABLE;
            }
            if view.depth_storage.is_some() {
                flags |= OBS_FLAG_DEPTH_STORAGE;
            }
            (OBS_KIND_IMAGE, flags)
        }
        Some(Slot::Buffer(buffer)) => {
            let flags = if buffer.is_writable() { OBS_FLAG_WRITABLE } else { 0 };
            (OBS_KIND_BUFFER, flags)
        }
        Some(Slot::Plain { .. }) => (OBS_KIND_BUFFER, 0),
        Some(Slot::Constant { .. }) => (OBS_KIND_CONSTANT, 0),
        _ => (OBS_KIND_NONE, 0),
    }
}

/// The kind of a descriptor in `core2::reuse::KINDS`.
fn kind_in_log(slot: Option<&Slot>) -> usize {
    match slot {
        Some(Slot::Constant { .. }) => 0,
        Some(Slot::Plain { .. }) => 1,
        Some(Slot::Buffer(buffer)) if buffer.is_writable() => 3,
        Some(Slot::Buffer(buffer)) => 1 + usize::from(buffer.typed_format() != 0),
        Some(Slot::Image(view)) => 4 + usize::from(view.writable),
        Some(Slot::Sampler(_)) => 6,
        Some(Slot::Address { .. }) => 7,
        Some(Slot::Null) | None => 8,
    }
}

fn refresh_mapped_records() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_REFRESH_MAPPED_RECORDS").is_none_or(|v| v != "0"))
}

/// Like the legacy layer, every descriptor write leaves a record at its
/// handle in title memory: the tag and two words naming the slot. The
/// title fills shader-visible tables by copying those bytes itself, so a
/// table slot is found again from the record it holds ([`Tables::sync`]).
const RECORD_TAG: u32 = u32::from_le_bytes(*b"oWDe");
/// Top two bits of the second word: 0, entry `i` at that generation;
/// [`CONSTANT`], a constant buffer view whole; [`NULL`], a null slot.
const KIND_SHIFT: u32 = 30;
const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
const CONSTANT: u32 = 1;
/// A title address alone ([`Slot::Address`]).
const ADDRESS: u32 = 2;
const NULL: u32 = 3;
const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Of a [`Slot::Plain`], in units of 4 bytes, and of its element count.
const PLAIN_ADDRESS_BITS: u32 = 36;
const PLAIN_COUNT_BITS: u32 = 16;

/// Indexed constant buffer loads address 16-byte rows. Byte-offset loads
/// leave the record's stride unused. Set OLDWOLF_CBV_ROW_STRIDE=0 to replay
/// the previous zero-stride records.
fn constant_row_stride() -> u32 {
    static STRIDE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *STRIDE.get_or_init(|| {
        if std::env::var_os("OLDWOLF_CBV_ROW_STRIDE").is_some_and(|value| value == "0") {
            0
        } else {
            16
        }
    })
}

/// The record words of a constant buffer view whole, if they hold it (the
/// size has 15 bits: bytes below 16 KiB, else units of 256 bytes).
fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        u64::from(size >> 8) | 1 << 14
    } else {
        return None;
    };
    let payload = address | code << CONSTANT_ADDRESS_BITS;
    Some([payload as u32, (payload >> 32) as u32 | CONSTANT << KIND_SHIFT])
}

fn constant_of(lo: u32, hi: u32) -> Slot {
    let payload = u64::from(hi & GENERATIONS) << 32 | u64::from(lo);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
    Slot::Constant { address: payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size }
}

/// The record words of a [`Slot::Plain`] whole, if they hold it: those of a
/// null descriptor, with an address where that has nothing.
fn plain_words(address: u64, size: u32, stride: u32) -> Option<[u32; 2]> {
    let unit = if stride == 0 { 4 } else { stride };
    let count = size / unit;
    let holds = address != 0
        && address.is_multiple_of(4)
        && address >> (PLAIN_ADDRESS_BITS + 2) == 0
        && stride.is_multiple_of(4)
        && stride >> 12 == 0
        && size.is_multiple_of(unit)
        && count != 0
        && count >> PLAIN_COUNT_BITS == 0;
    let payload = address >> 2
        | u64::from(count) << PLAIN_ADDRESS_BITS
        | u64::from(stride >> 2) << (PLAIN_ADDRESS_BITS + PLAIN_COUNT_BITS);
    holds.then_some([payload as u32, (payload >> 32) as u32 | NULL << KIND_SHIFT])
}

/// What the words of kind [`NULL`] name.
fn plain_of(lo: u32, hi: u32) -> Slot {
    let payload = u64::from(hi & GENERATIONS) << 32 | u64::from(lo);
    if payload == 0 {
        return Slot::Null;
    }
    let count = (payload >> PLAIN_ADDRESS_BITS) as u32 & ((1 << PLAIN_COUNT_BITS) - 1);
    let stride = (payload >> (PLAIN_ADDRESS_BITS + PLAIN_COUNT_BITS)) as u32 * 4;
    let size = count * if stride == 0 { 4 } else { stride };
    Slot::Plain { address: (payload & ((1 << PLAIN_ADDRESS_BITS) - 1)) << 2, size, stride }
}

/// The title's memory a light slot names: address and bytes.
pub(super) fn memory_of_key(key: u64) -> Option<(u64, u32)> {
    match entries::slot_of_key(key) {
        Slot::Constant { address, size } | Slot::Plain { address, size, .. } => Some((address, size)),
        _ => None,
    }
}

/// A buffer view that a mesh draw keeps: the object, or what the record said.
#[derive(Clone)]
pub(super) enum MeshView {
    Object(Arc<BufferDescriptor>),
    Plain { address: u64, size: u32, stride: u32 },
}

impl From<Arc<BufferDescriptor>> for MeshView {
    fn from(view: Arc<BufferDescriptor>) -> Self {
        Self::Object(view)
    }
}

impl MeshView {
    pub(super) fn guest_address(&self) -> Option<u64> {
        match self {
            Self::Object(view) => view.guest_address(),
            Self::Plain { address, .. } => Some(*address),
        }
    }

    pub(super) fn byte_len(&self) -> u64 {
        match self {
            Self::Object(view) => view.byte_len(),
            Self::Plain { size, .. } => u64::from(*size),
        }
    }

    /// [`BufferDescriptor::source`].
    pub(super) fn source<'a>(
        &'a self,
        device: &Device,
        spans: &'a mut super::spans::Spans,
    ) -> Result<super::bindless::Source<'a>> {
        match self {
            Self::Object(view) => view.source(device, spans),
            Self::Plain { address, size, stride } => {
                let size = u64::from(*size);
                let (buffer, offset) = spans.at(device, *address, size, false, "buffer descriptor")?;
                Ok(super::bindless::Source { buffer, offset, size, stride: *stride, format: 0, writable: false })
            }
        }
    }

    pub(super) fn object(&self, device: &Device) -> Result<Arc<BufferDescriptor>> {
        match self {
            Self::Object(view) => Ok(view.clone()),
            Self::Plain { address, size, stride } => buffer_of(device, *address, *size, *stride),
        }
    }
}

/// A buffer object for a [`Slot::Plain`], for who needs one.
fn buffer_of(device: &Device, address: u64, size: u32, stride: u32) -> Result<Arc<BufferDescriptor>> {
    // SAFETY: a device lives inside its reference count, as for the title's calls.
    let device = unsafe { Ref::<Device>::borrow_raw(ptr::from_ref(device).cast_mut().cast()) }.context("device")?;
    let count = size / if stride == 0 { 4 } else { stride };
    let (format, raw) = if stride == 0 { (39, 1) } else { (0, 0) };
    let desc = [format, 1, 0, 0, 0, 0, count, stride, raw, 0, address as u32, (address >> 32) as u32];
    let resource = ResourceDesc {
        dimension: 1,
        width: u64::from(size),
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        sample_count: 1,
        layout: 1,
        alignment: 0,
        format: 0,
        sample_quality: 0,
        flags: 0,
    };
    placed_buffer(&device, resource, desc.as_ptr(), address, buffer_elements(desc.as_ptr(), false)?, false)
}

#[derive(Clone)]
pub(super) enum Slot {
    Constant { address: u64, size: u32 },
    /// A view of title memory that shaders only read, and not through a
    /// format (`stride` 0: raw), all in its record (`PLAIN_SLOTS`).
    Plain { address: u64, size: u32, stride: u32 },
    Buffer(Arc<BufferDescriptor>),
    Image(Arc<View>),
    Sampler(Arc<Sampler>),
    /// OW-RTMEMORY: a view with no resource whose location is a title
    /// address (a raytracing acceleration structure, dimension 11). Its
    /// record holds that address, size 0, so bounds-checked buffer access
    /// reads nothing and the traversal reads it through the title pages.
    Address { address: u64 },
    Null,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ImageViewKey {
    resource: usize,
    format: i32,
    aspect: u32,
    kind: i32,
    start_mip: u32,
    levels: u32,
    start_layer: u32,
    layers: u32,
    components: [i32; 4],
    writable: bool,
}

#[derive(Clone, Copy)]
pub(super) struct ViewSpec {
    pub(super) format: vk::Format,
    pub(super) kind: vk::ImageViewType,
    pub(super) range: vk::ImageSubresourceRange,
    pub(super) components: vk::ComponentMapping,
    pub(super) usage: vk::ImageUsageFlags,
}

pub(super) struct OwnedImageView {
    gpu: Arc<crate::gpu::Gpu>,
    pub(super) handle: vk::ImageView,
    /// Keeps the backing Vulkan image alive until after this view is destroyed.
    pub(super) image: Arc<Image>,
}

impl OwnedImageView {
    pub(super) fn new(gpu: Arc<crate::gpu::Gpu>, handle: vk::ImageView, image: Arc<Image>) -> Self {
        Self { gpu, handle, image }
    }
}

impl Drop for OwnedImageView {
    fn drop(&mut self) {
        unsafe { self.gpu.device.destroy_image_view(self.handle, None) };
    }
}

pub(super) struct View {
    pub(super) resource: Ref<Resource>,
    pub(super) writable: bool,
    pub(super) placed: Option<Arc<Texture>>,
    /// Event-driven mip handle (`OLDWOLF_MIP_EVENTS`), mutually exclusive with `placed`.
    pub(super) mip_handle: Option<u64>,
    pub(super) spec: ViewSpec,
    pub(super) depth_storage: Option<(Arc<Image>, vk::ImageAspectFlags)>,
    placeholder: vk::ImageView,
    current: AtomicU64,
    resident: Mutex<Option<Arc<OwnedImageView>>>,
    /// In place of the placeholder.
    tail: std::sync::OnceLock<TailView>,
    /// Whether somebody asked for it: [`View::NOBODY`] and what follows.
    tail_asked: std::sync::atomic::AtomicU8,
    /// It was asked for in vain, and no shader has sampled it since.
    tail_failed: std::sync::atomic::AtomicBool,
    /// It waits for its memory, see [`super::tails`].
    tail_lost: std::sync::atomic::AtomicBool,
    /// How many copies of its texture have to be through before it shows its
    /// image, or 0, and the image of another view it shows until then (`hold`).
    waits_for: AtomicU64,
    stand_in: AtomicU64,
    hold: Mutex<hold::Hold>,
    /// The slots it may be in.
    pub(super) marks: super::bindless::Marks,
}

/// The view of a small picture that is there when the image is not, see
/// [`super::tails`].
pub(super) struct TailView {
    view: OwnedImageView,
    of: Arc<super::tails::Tail>,
}

impl View {
    pub(super) fn installed_view(&self) -> Option<Arc<OwnedImageView>> {
        self.resident.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub(super) fn range(&self) -> vk::ImageSubresourceRange {
        self.spec.range
    }

    pub(super) fn spec_format(&self) -> vk::Format {
        self.spec.format
    }

    pub(super) fn d16_numeric_kind(&self) -> u32 {
        crate::image::d16_numeric_kind_vk(self.spec.format, self.spec.range.aspect_mask)
    }

    pub(super) fn handle(&self) -> vk::ImageView {
        vk::ImageView::from_raw(self.current.load(Ordering::Acquire))
    }

    /// Whether it shows the whole texture, or will when its copy is through. Its
    /// tail does not count, nor does the image of another one.
    pub(super) fn is_resident(&self) -> bool {
        if self.waits() {
            return true;
        }
        let now = self.handle();
        now != self.placeholder && now.as_raw() != self.stand_in.load(Ordering::Acquire) && self.tail.get().is_none_or(|tail| tail.view.handle != now)
    }

    /// The levels its tail would show, in the numbers of the tail.
    fn tail_part(&self) -> Option<(u32, u32)> {
        let range = self.spec.range;
        let plain = !self.writable
            && self.depth_storage.is_none()
            && matches!(self.spec.kind, vk::ImageViewType::TYPE_2D | vk::ImageViewType::TYPE_2D_ARRAY)
            && range.aspect_mask == vk::ImageAspectFlags::COLOR
            && (range.base_array_layer, range.layer_count) == (0, 1);
        let window = self.placed.as_ref().filter(|_| plain)?.tail_window()?;
        window.part(range.base_mip_level, range.level_count)
    }

    /// For the log: what it is that [`View::tail_part`] does not take.
    pub(super) fn why_no_tail(&self) -> String {
        let (range, desc) = (self.spec.range, &self.resource.desc);
        format!(
            "view={:?} mips={}+{} layers={}+{} writable={} depth={} | texture {}x{}x{} levels={} format={} dimension={} flags={:#x} placed={} sampled_only={} window={}",
            self.spec.kind, range.base_mip_level, range.level_count, range.base_array_layer, range.layer_count,
            self.writable, self.depth_storage.is_some(), desc.width, desc.height, desc.depth_or_array_size,
            desc.mip_levels, desc.format, desc.dimension, desc.flags, self.placed.is_some(),
            self.placed.as_ref().is_some_and(|texture| texture.standalone_sampled()),
            self.placed.as_ref().is_some_and(|texture| texture.tail_window().is_some()),
        )
    }

    const NOBODY: u8 = 0;
    const ASKED: u8 = 1;
    /// There was none to be had, say because its memory was not there.
    const IN_VAIN: u8 = 2;

    pub(super) fn wants_tail(&self) -> bool {
        self.tail_asked.load(Ordering::Relaxed) == Self::NOBODY && self.tail_part().is_some()
    }

    /// True for the first who asks, if it can have one.
    pub(super) fn ask_tail(&self) -> bool {
        self.wants_tail() && self.ask_tail_from(Self::NOBODY)
    }

    /// The same from who saw a shader sample it, once more if it was in vain.
    pub(super) fn ask_tail_sampled(&self) -> bool {
        self.ask_tail()
            || self.tail_asked.load(Ordering::Relaxed) == Self::IN_VAIN
                && self.tail_part().is_some()
                && self.ask_tail_from(Self::IN_VAIN)
    }

    fn ask_tail_from(&self, from: u8) -> bool {
        self.tail_asked.compare_exchange(from, Self::ASKED, Ordering::AcqRel, Ordering::Relaxed).is_ok()
    }

    /// There was none to be had.
    pub(super) fn tail_in_vain(&self) {
        self.tail_failed.store(true, Ordering::Relaxed);
        self.tail_asked.store(Self::IN_VAIN, Ordering::Release);
    }

    /// Whether it ever was in vain before the shader that samples it now. Says
    /// so once.
    pub(super) fn tail_was_in_vain(&self) -> bool {
        self.tail_failed.swap(false, Ordering::Relaxed)
    }

    /// Whether it waited until now, and whether it does from now on.
    pub(super) fn tail_lost(&self, waits: bool) -> bool {
        self.tail_lost.swap(waits, Ordering::AcqRel)
    }

    /// None when it cannot have one, and whether it was asked for.
    pub(super) fn tail_on_its_way(&self) -> Option<bool> {
        self.tail_part().map(|_| self.tail_asked.load(Ordering::Relaxed) == Self::ASKED)
    }

    /// There is something in its tail.
    pub(super) fn has_tail(&self) -> bool {
        self.filled_tail().is_some()
    }

    fn filled_tail(&self) -> Option<vk::ImageView> {
        self.tail.get().filter(|tail| tail.of.filled()).map(|tail| tail.view.handle)
    }

    /// It shows `tail` from now on while there is no image. What descriptors
    /// say is for the caller. False if it cannot.
    pub(super) fn show_tail(&self, tail: &Arc<super::tails::Tail>) -> Result<bool> {
        if self.tail.get().is_none() {
            let Some(shown) = self.tail_view(tail)? else { return Ok(false) };
            let _ = self.tail.set(shown);
        }
        let handle = self.tail.get().expect("just set").view.handle;
        let _ = self.current.compare_exchange(
            self.placeholder.as_raw(), handle.as_raw(), Ordering::AcqRel, Ordering::Relaxed,
        );
        Ok(true)
    }

    /// Nothing came into its tail: black again. True if it showed it.
    pub(super) fn hide_tail(&self) -> bool {
        self.tail.get().is_some_and(|tail| {
            self.current
                .compare_exchange(
                    tail.view.handle.as_raw(), self.placeholder.as_raw(), Ordering::AcqRel, Ordering::Relaxed,
                )
                .is_ok()
        })
    }

    fn tail_view(&self, tail: &Arc<super::tails::Tail>) -> Result<Option<TailView>> {
        let Some((first, count)) = self.tail_part() else { return Ok(None) };
        let gpu = &self.resource.device.gpu;
        let mut use_flags = vk::ImageViewUsageCreateInfo::default().usage(self.spec.usage);
        let info = vk::ImageViewCreateInfo::default()
            .image(tail.image().image)
            .view_type(self.spec.kind)
            .format(self.spec.format)
            .subresource_range(
                self.spec.range.base_mip_level(first).level_count(count).base_array_layer(tail.layer()).layer_count(1),
            )
            .components(self.spec.components)
            .push_next(&mut use_flags);
        let handle = unsafe { gpu.device.create_image_view(&info, None) }.context("create texture tail view")?;
        let view = OwnedImageView { gpu: gpu.clone(), handle, image: tail.image().clone() };
        Ok(Some(TailView { view, of: tail.clone() }))
    }

    /// Whether it shows what was in title memory before the title replaced it.
    pub(super) fn has_old_bytes(&self) -> bool {
        self.is_resident()
            && !self.writable
            && self.placed.as_ref().is_some_and(|texture| {
                texture.standalone_sampled() && texture.is_resident() && texture.has_old_bytes()
            })
    }

    pub(super) fn resident_image(&self) -> Option<Arc<Image>> {
        if self.depth_storage.is_some() {
            self.resident
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .map(|view| view.image.clone())
        } else if self.mip_handle.is_some() {
            self.resident
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .map(|view| view.image.clone())
                .or_else(|| self.stand_in_image())
        } else if let Some(placed) = &self.placed {
            placed.resident_image()
        } else {
            self.resource.image()
        }
    }

    pub(super) fn atomic64_view(&self, image: Arc<Image>) -> Result<Arc<OwnedImageView>> {
        let gpu = &self.resource.device.gpu;
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::STORAGE);
        let info = vk::ImageViewCreateInfo::default()
            .image(image.image)
            .view_type(self.spec.kind)
            .format(vk::Format::R64_UINT)
            .subresource_range(self.spec.range)
            .push_next(&mut usage);
        let handle = unsafe { gpu.device.create_image_view(&info, None)? };
        Ok(Arc::new(OwnedImageView { gpu: gpu.clone(), handle, image }))
    }

    pub(super) fn atomic64_image(&self) -> Option<Arc<Image>> {
        if self.writable && crate::image::atomic64_compatible(self.spec.format) {
            self.resident_image().filter(|image| crate::image::atomic64_compatible(image.format))
        } else {
            None
        }
    }

    /// Encode GFX10 image descriptor dimension/mip words `(d1, d2, d3, d4)` for
    /// shaders that read descriptor dwords as data (`GetDimensions`).
    pub(super) fn descriptor_words(&self) -> [u32; 4] {
        let d = &self.resource.desc;
        let mip = self.spec.range.base_mip_level;
        let width = ((d.width as u32) >> mip).max(1);
        let height = (d.height >> mip).max(1);
        let layers_or_depth = match self.spec.kind {
            vk::ImageViewType::TYPE_3D => (u32::from(d.depth_or_array_size) >> mip).max(1),
            vk::ImageViewType::TYPE_1D_ARRAY
            | vk::ImageViewType::TYPE_2D_ARRAY
            | vk::ImageViewType::CUBE
            | vk::ImageViewType::CUBE_ARRAY => self.spec.range.layer_count.max(1),
            _ => 1,
        };
        let levels = self.spec.range.level_count.max(1);
        encode_descriptor_words(
            width,
            height,
            layers_or_depth,
            levels,
            self.spec.kind,
            pic_desc_word1(),
        )
    }

    /// Ensure this view has a real Vulkan image and `vk::ImageView`.
    /// Returns `(image, handle, changed)` where `changed` is true when the
    /// handle transitioned from placeholder (or stale image) to a fresh view.
    pub(super) fn materialize_view(&self) -> Result<(Arc<Image>, vk::ImageView, bool)> {
        let (image, handle, _old, changed) = self.materialize_view_retiring()?;
        Ok((image, handle, changed))
    }

    pub(super) fn materialize_view_retiring(
        &self,
    ) -> Result<(Arc<Image>, vk::ImageView, Option<Arc<OwnedImageView>>, bool)> {
        self.materialize_view_as(true)
    }

    /// The same, and unless `at_once` its slots show it only when the first copy
    /// into it is through (`SLOTS_HOLD`). See [`hold::wait_for`].
    pub(super) fn materialize_view_as(
        &self,
        at_once: bool,
    ) -> Result<(Arc<Image>, vk::ImageView, Option<Arc<OwnedImageView>>, bool)> {
        if self.depth_storage.is_none()
            && let Some(placed) = &self.placed
        {
            let image = placed.materialize()?;
            {
                let guard = self.resident.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(ov) = guard.as_ref()
                    && Arc::ptr_eq(&ov.image, &image)
                {
                    let handle = ov.handle;
                    drop(guard);
                    // Another one was put in front of it at the same time.
                    let changed = !self.is_resident() && self.show_image();
                    return Ok((image, handle, None, changed));
                }
            }
            let mut use_flags = vk::ImageViewUsageCreateInfo::default().usage(self.spec.usage);
            let info = vk::ImageViewCreateInfo::default()
                .image(image.image)
                .view_type(self.spec.kind)
                .format(self.spec.format)
                .subresource_range(placed.native_mip_range(self.spec.range)?)
                .components(self.spec.components)
                .push_next(&mut use_flags);
            let handle = unsafe { self.resource.device.gpu.device.create_image_view(&info, None) }
                .context("create materialized Vulkan shader image view")?;
            let created = Arc::new(OwnedImageView {
                gpu: self.resource.device.gpu.clone(),
                handle,
                image: image.clone(),
            });
            let wait = if at_once { None } else { placed.waits_for_copy() };
            return Ok(match self.install(created, wait) {
                Ok(old) => (image, handle, old, true),
                Err(first) => (image, first, None, false),
            });
        }
        let image = self
            .resident_image()
            .context("shader view lost its image")?;
        if self.placed.is_none()
            && self.mip_handle.is_none()
            && self.depth_storage.is_none()
            && !self.is_resident()
        {
            let mut use_flags = vk::ImageViewUsageCreateInfo::default().usage(self.spec.usage);
            let info = vk::ImageViewCreateInfo::default()
                .image(image.image)
                .view_type(self.spec.kind)
                .format(self.spec.format)
                .subresource_range(self.spec.range)
                .components(self.spec.components)
                .push_next(&mut use_flags);
            let handle = unsafe { self.resource.device.gpu.device.create_image_view(&info, None) }
                .context("recreate resting target Vulkan shader image view")?;
            let created = Arc::new(OwnedImageView {
                gpu: self.resource.device.gpu.clone(),
                handle,
                image: image.clone(),
            });
            return Ok(match self.install(created, None) {
                Ok(old) => (image, handle, old, true),
                Err(first) => (image, first, None, false),
            });
        }
        Ok((image, self.handle(), None, false))
    }

    /// Switch this view back to its tail or its 1x1 placeholder handle and
    /// return the previous `OwnedImageView` so the caller can retire it safely.
    pub(super) fn demote_to_placeholder(&self) -> Option<Arc<OwnedImageView>> {
        let _hold = self.holding();
        self.current.store(self.standing().as_raw(), Ordering::Release);
        self.waits_for.store(0, Ordering::SeqCst);
        self.resident.lock().unwrap_or_else(|e| e.into_inner()).take()
    }
}

pub(super) struct Attachment {
    pub(super) resource: Ref<Resource>,
    image: Arc<Image>,
    pub(super) handle: vk::ImageView,
    pub(super) format: vk::Format,
    pub(super) range: vk::ImageSubresourceRange,
    pub(super) extent: vk::Extent2D,
    pub(super) read_only: u32,
}

impl Attachment {
    pub(super) fn image(&self) -> &Image {
        &self.image
    }

    pub(super) fn image_arc(&self) -> &Arc<Image> {
        &self.image
    }

    #[cfg(test)]
    pub(super) fn test_color(resource: Ref<Resource>) -> Result<Arc<Self>> {
        Ok(Arc::new(attachment(resource, std::ptr::null(), false)?))
    }

    #[cfg(test)]
    pub(super) fn test_depth(resource: Ref<Resource>) -> Result<Arc<Self>> {
        Ok(Arc::new(attachment(resource, std::ptr::null(), true)?))
    }

    fn clear_color_value(&self, color: [f32; 4]) -> vk::ClearColorValue {
        // A8 lives as R8: its one channel is the clear's alpha.
        let color = if self.resource.desc.format == 65 { [color[3], 0.0, 0.0, 0.0] } else { color };
        use vk::Format as F;
        if self.format == F::R32_UINT && self.image.format == F::E5B9G9R9_UFLOAT_PACK32 {
            let bits = crate::image::shared_exponent([color[0], color[1], color[2]]);
            return vk::ClearColorValue { uint32: [bits, 0, 0, 0] };
        }
        match self.format {
            F::R32G32B32A32_UINT
            | F::R32G32B32_UINT
            | F::R16G16B16A16_UINT
            | F::R32G32_UINT
            | F::A2B10G10R10_UINT_PACK32
            | F::R8G8B8A8_UINT
            | F::R16G16_UINT
            | F::R32_UINT
            | F::R8G8_UINT
            | F::R16_UINT
            | F::R8_UINT => vk::ClearColorValue {
                uint32: color.map(|v| v as u32),
            },
            F::R32G32B32A32_SINT
            | F::R32G32B32_SINT
            | F::R16G16B16A16_SINT
            | F::R32G32_SINT
            | F::R8G8B8A8_SINT
            | F::R16G16_SINT
            | F::R32_SINT
            | F::R8G8_SINT
            | F::R16_SINT
            | F::R8_SINT => vk::ClearColorValue {
                int32: color.map(|v| v as i32),
            },
            _ => vk::ClearColorValue { float32: color },
        }
    }

    pub(super) unsafe fn clear_color(&self, cmd: vk::CommandBuffer, color: [f32; 4], seen: bool) {
        unsafe { Self::clear_colors(cmd, &[(self, color)], seen) };
    }

    /// Clear 1..=8 same-extent, same-layer-count distinct color attachments in
    /// one batched barrier (if needed) and one dynamic render pass.
    pub(super) unsafe fn clear_colors(cmd: vk::CommandBuffer, clears: &[(&Self, [f32; 4])], seen: bool) {
        let Some(&(first, _)) = clears.first() else { return };
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        let mut barriers = Vec::new();
        let mut attachments = Vec::with_capacity(clears.len());
        for &(target, color) in clears {
            let image = target.image();
            if !seen || super::core2::waits::target_waits(image.image) {
                barriers.push(image.barrier(S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_WRITE, seen));
            }
            attachments.push(
                vk::RenderingAttachmentInfo::default()
                    .image_view(target.handle)
                    .image_layout(vk::ImageLayout::GENERAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue { color: target.clear_color_value(color) }),
            );
        }
        let info = vk::RenderingInfo::default()
            .color_attachments(&attachments)
            .layer_count(first.range.layer_count)
            .render_area(vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: first.extent,
            });
        let device = &first.image().gpu.device;
        unsafe {
            if !barriers.is_empty() {
                device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&barriers),
                );
            }
            device.cmd_begin_rendering(cmd, &info);
            device.cmd_end_rendering(cmd);
        }
    }
}

impl Drop for Attachment {
    fn drop(&mut self) {
        unsafe {
            self.resource
                .device
                .gpu
                .device
                .destroy_image_view(self.handle, None)
        };
    }
}

fn attachment(resource: Ref<Resource>, desc: *const u32, depth: bool) -> Result<Attachment> {
    use vk::{ImageType as I, ImageViewType as V};
    let image = resource.try_image()?.context("attachment requires an image")?;
    let required = if depth {
        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
    } else {
        vk::ImageUsageFlags::COLOR_ATTACHMENT
    };
    ensure!(
        image.usage.contains(required),
        "image is missing attachment usage"
    );
    let word = |index| unsafe { desc.add(index).read_unaligned() };
    let msaa = image.samples != vk::SampleCountFlags::TYPE_1;
    let array = image.layers > 1;
    let (dxgi, dim, read_only) = if desc.is_null() {
        let dim = match (image.kind, msaa, array) {
            (I::TYPE_1D, _, false) => 2,
            (I::TYPE_1D, _, true) => 3,
            (I::TYPE_2D, false, false) => 4,
            (I::TYPE_2D, false, true) => 5,
            (I::TYPE_2D, true, false) => 6,
            (I::TYPE_2D, true, true) => 7,
            (I::TYPE_3D, false, _) if !depth => 8,
            _ => anyhow::bail!("default attachment dimension is unsupported"),
        };
        (0, dim, 0)
    } else {
        (
            word(0),
            word(1) + u32::from(depth),
            if depth { word(2) } else { 0 },
        )
    };
    let (kind, backing, multisampled) = match dim {
        2 => (V::TYPE_1D, I::TYPE_1D, false),
        3 => (V::TYPE_1D_ARRAY, I::TYPE_1D, false),
        4 => (V::TYPE_2D, I::TYPE_2D, false),
        5 => (V::TYPE_2D_ARRAY, I::TYPE_2D, false),
        6 => (V::TYPE_2D, I::TYPE_2D, true),
        7 => (V::TYPE_2D_ARRAY, I::TYPE_2D, true),
        8 if !depth => (V::TYPE_2D_ARRAY, I::TYPE_3D, false),
        _ => anyhow::bail!("unsupported attachment dimension {dim}"),
    };
    ensure!(
        backing == image.kind && multisampled == msaa && read_only & !3 == 0,
        "attachment dimension or flags do not match image"
    );
    let (mut mip, mut first, mut layers, mut plane) = (0, 0, 1, 0);
    if desc.is_null() {
        layers = if dim == 8 { image.depth } else { image.layers };
    } else {
        let union = 2 + usize::from(depth);
        if !msaa {
            mip = word(union);
        }
        match dim {
            3 | 5 | 7 => {
                let array = union + usize::from(!msaa);
                first = word(array);
                layers = word(array + 1);
                if dim == 5 && !depth {
                    plane = word(array + 2);
                }
            }
            4 if !depth => plane = word(union + 1),
            8 => {
                first = word(union + 1);
                layers = word(union + 2);
            }
            _ => {}
        }
    }
    let format = if depth {
        ensure!(
            dxgi == 0
                || matches!((resource.desc.format, dxgi), (39, 40) | (53, 55))
                || crate::image::format(dxgi).is_some_and(|(f, _)| f == image.format),
            "depth attachment format {dxgi} differs from its resource"
        );
        image.format
    } else {
        crate::image::view_format(&image, resource.desc.format, dxgi, plane)
            .with_context(|| format!("render target format {dxgi} plane {plane}"))?
            .0
    };
    let format = if format == vk::Format::E5B9G9R9_UFLOAT_PACK32 {
        crate::image::target_format(67).unwrap_or(format)
    } else {
        format
    };
    let available = if dim == 8 {
        image.depth.checked_shr(mip).unwrap_or(0).max(1)
    } else {
        image.layers
    };
    if layers == u32::MAX && first < available {
        layers = available - first;
    }
    ensure!(
        mip < image.levels
            && layers > 0
            && first
                .checked_add(layers)
                .is_some_and(|end| end <= available),
        "attachment subresource is out of range"
    );
    let range = image
        .range(image.aspect)
        .base_mip_level(mip)
        .level_count(1)
        .base_array_layer(first)
        .layer_count(layers);
    let extent = vk::Extent2D {
        width: (image.extent.width >> mip).max(1),
        height: (image.extent.height >> mip).max(1),
    };
    let mut usage = vk::ImageViewUsageCreateInfo::default().usage(required);
    let info = vk::ImageViewCreateInfo::default()
        .image(image.image)
        .view_type(kind)
        .format(format)
        .subresource_range(range)
        .push_next(&mut usage);
    let handle = unsafe { image.gpu.device.create_image_view(&info, None) }
        .context("create Vulkan attachment view")?;
    Ok(Attachment {
        resource,
        image,
        handle,
        format,
        range,
        extent,
        read_only,
    })
}

#[derive(Clone)]
pub(super) enum AttachmentSlot {
    Resident(Arc<Attachment>),
    Deferred(Arc<PendingAttachment>),
}

pub(super) struct PendingAttachment {
    resource: Ref<Resource>,
    depth: bool,
    words: Option<[std::mem::MaybeUninit<u32>; 6]>,
    resolved: std::sync::Mutex<Option<Arc<Attachment>>>,
}

impl AttachmentSlot {
    fn new(resource: Ref<Resource>, desc: *const u32, depth: bool) -> Result<Self> {
        static ON: OnceLock<bool> = OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("OLDWOLF_DEFER_ATTACHMENT_VIEWS").is_none_or(|v| v != "0"))
            || !matches!(resource.allocation, super::Allocation::GuestImage { .. } | super::Allocation::DeferredImage(_))
        {
            return Ok(Self::Resident(Arc::new(attachment(resource, desc, depth)?)));
        }
        let words = (!desc.is_null()).then(|| {
            // A CreateRTV/CreateDSV descriptor has six words. Preserve unused
            // union bytes without interpreting them as initialized integers.
            let mut words = [std::mem::MaybeUninit::uninit(); 6];
            unsafe { std::ptr::copy_nonoverlapping(desc.cast(), words.as_mut_ptr(), words.len()) };
            words
        });
        Ok(Self::Deferred(Arc::new(PendingAttachment {
            resource, depth, words, resolved: std::sync::Mutex::new(None),
        })))
    }

    fn resolve(&self) -> Result<Arc<Attachment>> {
        match self {
            Self::Resident(attachment) => {
                attachment.resource.touch_attachment(Some(attachment.image()));
                Ok(attachment.clone())
            }
            Self::Deferred(pending) => {
                let mut resolved = pending.resolved.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(view) = resolved.as_ref() {
                    view.resource.touch_attachment(Some(view.image()));
                    return Ok(view.clone());
                }
                let words = pending.words.as_ref().map_or(std::ptr::null(), |words| words.as_ptr().cast());
                let view = Arc::new(attachment(pending.resource.clone(), words, pending.depth)?);
                view.resource.touch_attachment(Some(view.image()));
                *resolved = Some(view.clone());
                Ok(view)
            }
        }
    }

    pub(super) fn is_gone_target(&self) -> bool {
        match self {
            Self::Resident(attachment) => attachment.resource.is_target_gone(),
            Self::Deferred(pending) => pending.resource.is_target_gone(),
        }
    }

    pub(super) fn resident_guest_state_ptr(&self) -> Option<usize> {
        match self {
            Self::Resident(attachment) => attachment.resource.guest_state_ptr(),
            Self::Deferred(_) => None,
        }
    }

    /// Clears a deferred attachment's cached `Arc<Attachment>` if its target
    /// state is in `ptrs`, returning the old attachment so the caller can drop
    /// or retire it safely. Next `resolve()` will re-materialize it on demand.
    pub(super) fn take_deferred_for_states(
        &self,
        ptrs: &std::collections::HashSet<usize>,
    ) -> Option<Arc<Attachment>> {
        let Self::Deferred(pending) = self else {
            return None;
        };
        let ptr = pending.resource.guest_state_ptr()?;
        if !ptrs.contains(&ptr) {
            return None;
        }
        pending.resolved.lock().unwrap_or_else(|e| e.into_inner()).take()
    }

    pub(super) fn into_attachment(self) -> Option<Arc<Attachment>> {
        match self {
            Self::Resident(attachment) => Some(attachment),
            Self::Deferred(pending) => pending.resolved.lock().unwrap_or_else(|e| e.into_inner()).take(),
        }
    }
}

pub(super) fn lookup_attachment(device: &Device, handle: u64) -> Result<Arc<Attachment>> {
    let slot = device.rtvs.lock().unwrap_or_else(|e| e.into_inner())
        .get(&handle).and_then(Clone::clone).context("uninitialized render target descriptor")?;
    slot.resolve()
}

pub(super) fn update_attachment(
    this: This,
    resource: This,
    desc: *const u32,
    at: u64,
    depth: bool,
) {
    let device = unsafe { &*this.cast::<Device>() };
    let result = (|| -> Result<()> {
        let value = if resource.is_null() {
            census(if depth { 21 } else { 20 }, None, desc);
            None
        } else {
            let resource = unsafe { Ref::<Resource>::borrow_raw(resource) }
                .context("foreign attachment resource")?;
            ensure!(
                ptr::eq(&*resource.device, device),
                "attachment resource belongs to a different device"
            );
            census(if depth { 21 } else { 20 }, Some(&resource.desc), desc);
            // Lock-free title COM entry point: no rtvs/views/descriptor_gate held here.
            device.reclaim_before_new_target(&resource.desc);
            Some(AttachmentSlot::new(resource, desc, depth)?)
        };
        let mut targets = device.rtvs.lock().unwrap_or_else(|e| e.into_inner());
        *targets
            .get_mut(&at)
            .context("attachment descriptor handle is outside its heap")? = value;
        super::graphics::targets::written(at);
        Ok(())
    })();
    report(
        if depth {
            "CreateDepthStencilView"
        } else {
            "CreateRenderTargetView"
        },
        result,
    );
}

struct BufferRange {
    resource: Ref<Resource>,
    offset: u64,
    bytes: u64,
    lease: Option<crate::guest::AddressLease>,
}

impl BufferRange {
    fn new(resource: Ref<Resource>, offset: u64, bytes: u64) -> Result<Self> {
        ensure!(
            resource.buffer_size().is_some_and(|length| {
                bytes != 0 && offset.checked_add(bytes).is_some_and(|end| end <= length)
            }),
            "shader buffer range is outside its resource | offset={offset} bytes={bytes} width={}",
            resource.desc.width
        );
        let lease = resource.address_lease(offset, bytes);
        Ok(Self {
            resource,
            offset,
            bytes,
            lease,
        })
    }

    fn resolve(&self) -> Result<super::BufferView> {
        self.resource.buffer_slice_for(self.offset, self.bytes, "buffer descriptor")
    }
}

struct CachedBufferSource {
    epoch: u64,
    buffer: Weak<crate::memory::Buffer>,
    offset: u64,
}

pub(super) struct BufferDescriptor {
    data: BufferRange,
    cached_source: Mutex<Option<CachedBufferSource>>,
    counter: Option<BufferRange>,
    format: u32,
    stride: u32,
    /// Bytes per element as a native record carries it (0 raw).
    element: u32,
    writable: bool,
}

impl BufferDescriptor {
    /// Backing, byte offset, size, element stride, DXGI format (0 if raw/structured) and writable flag.
    ///
    /// [`Self::source`] for one alone.
    pub(super) fn record_source(&self) -> Result<(Arc<crate::memory::Buffer>, u64, u64, u32, u32, bool)> {
        let cache = (crate::copy_backing::enabled() && crate::fault::strict_lifetime())
            .then(|| self.cached_source.lock().unwrap_or_else(|e| e.into_inner()));
        let epoch = crate::guest::mapping_epoch();
        let typed_fmt = self.typed_format();
        if let Some(source) = cache.as_deref().and_then(Option::as_ref)
            && source.epoch == epoch
            && let Some(buffer) = source.buffer.upgrade()
            && !buffer.is_dead()
        {
            return Ok((buffer, source.offset, self.data.bytes, self.element, typed_fmt, self.writable));
        }
        if self.writable {
            let range = &self.data;
            anyhow::ensure!(super::title_memory::buffer(
                "UAV data", &range.resource, range.offset, range.bytes, range.lease, true,
            ), "UAV destination refused");
            if let Some(counter) = &self.counter {
                anyhow::ensure!(super::title_memory::buffer(
                    "UAV counter", &counter.resource, counter.offset, counter.bytes, counter.lease, true,
                ), "UAV counter refused");
            }
        }
        let view = self.data.resolve()?;
        if let Some(mut cache) = cache
            && crate::guest::mapping_epoch() == epoch
            && !view.backing.is_dead()
        {
            *cache = Some(CachedBufferSource { epoch, buffer: Arc::downgrade(&view.backing), offset: view.offset });
        }
        Ok((view.backing, view.offset, view.size, self.element, typed_fmt, self.writable))
    }

    /// Its memory for the record of a slot, found with that of the slots
    /// before it.
    pub(super) fn source<'a>(
        &'a self,
        device: &Device,
        spans: &'a mut super::spans::Spans,
    ) -> Result<super::bindless::Source<'a>> {
        let range = &self.data;
        let ((buffer, offset), size) = if !spans.on() || self.writable {
            // What shaders write is checked first, once for every mapping.
            let (buffer, offset, size, ..) = self.record_source()?;
            (spans.single((buffer, offset)), size)
        } else if let Some(base) = range.resource.guest_address() {
            (spans.at(device, base + range.offset, range.bytes, false, "buffer descriptor")?, range.bytes)
        } else {
            let view = range.resource.buffer().context("resource is not a buffer")?;
            ((&view.backing, view.offset + range.offset), range.bytes)
        };
        let (stride, format, writable) = (self.element, self.typed_format(), self.writable);
        Ok(super::bindless::Source { buffer, offset, size, stride, format, writable })
    }

    pub(super) fn may_be_written(&self) -> bool {
        self.writable
    }

    /// DXGI format, 0 if raw or structured.
    fn typed_format(&self) -> u32 {
        if self.stride == 0 && self.element != 0 { self.format } else { 0 }
    }

    pub(super) fn guest_address(&self) -> Option<u64> {
        self.data.resource.guest_address().map(|base| base + self.data.offset)
    }

    /// Its title memory (address and size) and its stride, if shaders only
    /// read it, and not through a format.
    fn plain(&self) -> Option<(u64, u32, u32)> {
        if self.writable || self.typed_format() != 0 {
            return None;
        }
        let address = self.guest_address().filter(|&address| address != 0)?;
        let size = u32::try_from(self.data.bytes).ok().filter(|&size| size != 0)?;
        Some((address, size, self.element))
    }

    pub(super) fn byte_len(&self) -> u64 {
        self.data.bytes
    }

    pub(super) fn element_stride(&self) -> u32 {
        self.element
    }

    pub(super) fn is_writable(&self) -> bool {
        self.writable
    }

    pub(super) fn has_counter(&self) -> bool {
        self.counter.is_some()
    }

    pub(super) fn counter_guest_range(&self) -> Option<(u64, u64)> {
        let counter = self.counter.as_ref()?;
        let base = counter.resource.guest_address()?;
        Some((base.saturating_add(counter.offset), counter.bytes))
    }

    pub(super) fn purge_dead(&self) {
        self.data.resource.purge_dead_guest_buffer();
        if let Some(counter) = &self.counter {
            counter.resource.purge_dead_guest_buffer();
        }
    }
}

pub(super) struct Sampler {
    gpu: Arc<crate::gpu::Gpu>,
    pub(super) handle: vk::Sampler,
}

impl Drop for Sampler {
    fn drop(&mut self) {
        unsafe { self.gpu.device.destroy_sampler(self.handle, None) };
    }
}

pub(super) fn stride(kind: u32) -> Option<u64> {
    [32, 16, 128, 128].get(kind as usize).copied()
}

impl Tables {
    pub(super) fn register(&mut self, device: &Device, start: u64, desc: ViewHeapDesc) -> bool {
        let end = start + u64::from(desc.count) * stride(desc.kind).unwrap();
        if self
            .heaps
            .range(..=start)
            .next_back()
            .is_some_and(|(&base, heap)| {
                start < base + u64::from(heap.count) * stride(heap.kind).unwrap()
            })
            || self.heaps.range(start..end).next().is_some()
        {
            return false;
        }
        self.heaps.insert(start, desc);
        self.rebuild_heap_ranges();
        let at = self.heap_slots.partition_point(|heap| heap.start < start);
        self.heap_slots.insert(at, HeapSlots::new(start, desc.count, stride(desc.kind).unwrap(), desc.kind));
        if desc.flags & 1 != 0 && desc.kind < 2 {
            if let Some(b) = &mut self.bindless {
                b.register(start, desc.kind, desc.count);
                self.heap_slots[at].native = b.base(start);
            } else if desc.kind == 0
                && let Some((gpu, shared)) = self.native_setup.take()
            {
                self.create_native(device, &gpu, shared);
            }
        }
        self.publish_shape();
        true
    }

    fn visible(&self) -> Vec<(u64, ViewHeapDesc)> {
        self.heaps
            .iter()
            .filter(|(_, h)| h.flags & 1 != 0 && h.kind < 2)
            .map(|(&s, &h)| (s, h))
            .collect()
    }

    /// The native set, sized to the shader-visible view heaps (+1/8), with
    /// every visible heap and the descriptors already in them.
    fn create_native(&mut self, device: &Device, gpu: &Arc<crate::gpu::Gpu>, shared: super::bindless::Shared) {
        let visible = self.visible();
        let views: u32 = visible.iter().filter(|(_, h)| h.kind == 0).map(|(_, h)| h.count).sum();
        let views = (views + views / 8).max(super::bindless::CANONICAL_VIEWS);
        // Native draws take their tables out of the room to spare: with another
        // count every ready pipeline is built anew (run 1820).
        let mut b = match super::bindless::Bindless::new(gpu, shared, views) {
            Ok(b) => b,
            Err(error) => {
                eprintln!("oldwolf native set unavailable | {error:#}");
                return;
            }
        };
        for &(s, h) in &visible {
            b.register(s, h.kind, h.count);
        }
        let mut written: Vec<(u64, Slot)> = Vec::new();
        for heap in &mut self.heap_slots {
            heap.native = b.base(heap.start);
            if heap.native.is_some() {
                heap.for_each(|at, entry| written.extend(entry.slot.clone().map(|slot| (at, slot))));
            }
        }
        self.bindless = Some(b);
        self.alone(|tables, out| {
            for (at, value) in &written {
                let Some(place) = tables.place(*at) else { continue };
                tables.write_through(device, place, value, false, "create_native", out);
            }
        });
        self.flush();
    }

    #[cfg(test)]
    pub(super) fn ensure_test_bindless(&mut self, device: &Device) {
        if self.bindless.is_none()
            && let Some((gpu, shared)) = self.native_setup.take()
        {
            self.create_native(device, &gpu, shared);
            self.publish_shape();
        }
    }

    pub(super) fn unregister(&mut self, start: u64) {
        if let Some(heap) = self.heaps.remove(&start) {
            self.rebuild_heap_ranges();
            let end = start + u64::from(heap.count) * stride(heap.kind).unwrap();
            let mut slots = Vec::new();
            if let Some(at) = self.heap_slots.iter().position(|heap| heap.start == start) {
                self.heap_slots.remove(at).for_each(|_, entry| slots.extend(entry.slot.take()));
            }
            if let Some(b) = &mut self.bindless {
                b.unregister(start, heap.count);
                b.own(|b, out| {
                    slots.into_iter().for_each(|slot| out.retire(super::bindless::Keep::Slot(slot)));
                    b.hand_over(out);
                });
            }
            self.publish_shape();
            self.authored.forget(start, end);
            self.authored.forget_unused();
        }
    }

    pub(super) fn view(&self, handle: u64) -> Option<Slot> {
        self.accepts(handle, 1, 0).then(|| self.slot_of(handle)).flatten()
    }

    pub(super) fn trace_copy_writers(&self, handles: impl Iterator<Item = u64>) {
        if let Some(bindless) = &self.bindless {
            for at in handles {
                if self.accepts(at, 1, 0)
                    && let Some(global) = self.global(at)
                {
                    bindless.trace_copy_writer(global);
                }
            }
        }
    }

    fn rebuild_heap_ranges(&mut self) {
        self.heap_ranges.clear();
        for (&start, &heap) in &self.heaps {
            if let Some(width) = stride(heap.kind) {
                self.heap_ranges.push((start, start + u64::from(heap.count) * width, width, heap.kind));
            }
        }
    }

    /// Copies the sorted `(start, end)` VA bounds of all live descriptor heaps.
    pub(super) fn heap_bounds(&self, out: &mut Vec<(u64, u64)>) {
        out.clear();
        out.extend(self.heap_ranges.iter().map(|&(start, end, _, _)| (start, end)));
    }

    #[inline]
    fn find_heap(&self, handle: u64) -> Option<(u64, u64, u64, u32)> {
        if self.heap_ranges.len() <= 8 {
            for &(start, end, width, kind) in &self.heap_ranges {
                if handle >= start && handle < end {
                    return Some((start, end, width, kind));
                }
            }
            None
        } else {
            let idx = self.heap_ranges.partition_point(|&(start, _, _, _)| start <= handle);
            let &(start, end, width, kind) = self.heap_ranges.get(idx.checked_sub(1)?)?;
            (handle < end).then_some((start, end, width, kind))
        }
    }

    pub(super) fn track_copy_slot(&self, at: u64, may_write: bool, batch: &mut crate::copy_backing::Batch) {
        // Only buffer and constant slots install copy or direct buffer
        // backing. Slot invalidation retires the backing in the same lock.
        let Some(place) = self.place(at) else { return };
        let buffer = |entry: &Entry| {
            matches!(entry.slot, Some(Slot::Buffer(_) | Slot::Plain { .. } | Slot::Constant { .. }))
                || self.light_at(place).is_some()
        };
        if coalesced_discovery() && !place.read(buffer).unwrap_or(false) {
            return;
        }
        if (crate::copy_backing::enabled() || crate::guest::core_memory::enabled())
            && let Some(bindless) = &self.bindless
            && place.view_slot() != u32::MAX
        {
            bindless.track_copy_slot(place.view_slot(), may_write, batch);
        }
    }

    #[inline]
    pub(super) fn track_copy_global(&self, global: u32, may_write: bool, batch: &mut crate::copy_backing::Batch) {
        if global != u32::MAX
            && let Some(bindless) = &self.bindless
        {
            bindless.track_copy_slot(global, may_write, batch);
        }
    }

    /// Fast fused sync + metadata classification for a speculative/dynamic handle.
    #[inline]
    pub(super) fn sync_and_classify_dynamic(
        &mut self,
        device: &Device,
        at: u64,
        order_shader_writes: bool,
        want_copy: bool,
    ) -> DynamicSlotMeta {
        Self::dynamic_meta(self.sync_slot_fast(device, at, true), order_shader_writes, want_copy)
    }

    pub(super) fn dynamic_meta(meta: Option<(u8, u8, u32)>, order_shader_writes: bool, want_copy: bool) -> DynamicSlotMeta {
        let Some((slot_kind, slot_flags, global_slot)) = meta else {
            return DynamicSlotMeta { copy_global: u32::MAX, ..Default::default() };
        };
        match slot_kind {
            OBS_KIND_IMAGE => DynamicSlotMeta {
                depth_uav: (slot_flags & OBS_FLAG_DEPTH_STORAGE) != 0,
                storage_image: order_shader_writes && (slot_flags & OBS_FLAG_WRITABLE) != 0,
                storage_buffer: false,
                copy_global: u32::MAX,
            },
            OBS_KIND_BUFFER => DynamicSlotMeta {
                depth_uav: false,
                storage_image: false,
                storage_buffer: order_shader_writes && (slot_flags & OBS_FLAG_WRITABLE) != 0,
                copy_global: if want_copy { global_slot } else { u32::MAX },
            },
            OBS_KIND_CONSTANT => DynamicSlotMeta {
                depth_uav: false,
                storage_image: false,
                storage_buffer: false,
                copy_global: if want_copy { global_slot } else { u32::MAX },
            },
            _ => DynamicSlotMeta { copy_global: u32::MAX, ..Default::default() },
        }
    }

    /// Fast fused sync + metadata classification for a static handle.
    /// Returns `Some((slot_kind, slot_flags, global_slot))` when valid.
    #[inline]
    pub(super) fn sync_and_meta_static(&mut self, device: &Device, at: u64) -> Option<(u8, u8, u32)> {
        self.sync_slot_fast(device, at, false)
    }

    #[inline]
    pub(super) fn image_slot_unchecked(&self, at: u64) -> Option<Arc<View>> {
        self.place(at)?.read(|entry| match &entry.slot {
            Some(Slot::Image(view)) => Some(view.clone()),
            _ => None,
        })?
    }

    pub(super) fn shader_slot(&self, handle: u64) -> Option<Slot> {
        self.slot_of(handle)
    }

    fn accepts(&self, handle: u64, count: u32, kind: u32) -> bool {
        let Some((start, end, width, heap_kind)) = self.find_heap(handle) else {
            return false;
        };
        if heap_kind != kind {
            return false;
        }
        let relative = handle - start;
        relative.is_multiple_of(width)
            && handle.saturating_add(u64::from(count) * width) <= end
    }

    fn update(&mut self, device: &Device, at: u64, kind: u32, value: Slot) -> Result<()> {
        ensure!(
            self.accepts(at, 1, kind),
            "descriptor handle {at:#x} outside heap type {kind}"
        );
        self.put(device, at, Some(value));
        self.flush();
        Ok(())
    }

    /// Record a resident placed texture and its `View` for O(#resident) LRU
    /// tracking and eviction.
    pub(super) fn note_resident(&mut self, view: &Arc<View>) {
        let Some(tex) = &view.placed else { return };
        if !tex.evictable() {
            return;
        }
        let key = Arc::as_ptr(tex).addr();
        let inserted = !self.resident_placed.contains_key(&key);
        let entry = self
            .resident_placed
            .entry(key)
            .or_insert_with(|| (tex.clone(), Vec::new()));
        let vptr = Arc::as_ptr(view).addr();
        if !entry.1.iter().any(|w| w.as_ptr().addr() == vptr) {
            entry.1.push(Arc::downgrade(view));
        }
        if inserted
            && super::bindless::spill_reclaim_on()
            && tex.resident_image().is_some_and(|img| !img.is_device_local())
        {
            self.spilled_queue.push_back(key);
        }
    }

    /// Whether [`Self::flush`] has something to do.
    pub(super) fn has_pending(&self) -> bool {
        self.bindless.as_ref().is_some_and(|b| b.has_pending())
    }

    pub(super) fn flush(&mut self) {
        if let Some(b) = &mut self.bindless {
            b.flush();
        }
    }

    /// Purges all descriptor heap slots, authored entries/tokens/standing cells,
    /// and bindless bindings referencing gone render targets.
    /// When `drop_retired_now` is false (recording/unsubmitted lists are in flight),
    /// views/attachments/images are kept in `bindless.shared.retired` until all
    /// open tickets and GPU batches complete.
    pub(super) fn purge_gone_targets_idle(
        &mut self,
        mut extra_keep: Vec<super::bindless::Keep>,
        drop_retired_now: bool,
    ) {
        let is_gone = |slot: &Slot| matches!(slot, Slot::Image(view) if view.resource.is_target_gone());
        for heap in &mut self.heap_slots {
            heap.for_each(|_, entry| {
                if entry.slot.as_ref().is_some_and(&is_gone) {
                    if !drop_retired_now && let Some(slot) = entry.slot.take() {
                        extra_keep.push(super::bindless::Keep::Slot(slot));
                    } else {
                        entry.slot = None;
                    }
                    entry.known = None;
                    entry.observed = None;
                }
            });
        }
        let gone_views = self.authored.purge_gone_targets(&is_gone);
        let left_views = hold::take_left();
        if let Some(bindless) = &mut self.bindless {
            if !drop_retired_now {
                extra_keep.extend(left_views.into_iter().map(super::bindless::Keep::ImageView));
                extra_keep.extend(gone_views.iter().cloned().map(|v| super::bindless::Keep::Slot(Slot::Image(v))));
                bindless.unbind_views_idle(&gone_views, extra_keep, false);
            } else {
                bindless.unbind_views_idle(&gone_views, Vec::new(), true);
                drop(extra_keep);
                drop(left_views);
            }
        } else {
            drop(extra_keep);
            drop(left_views);
        }
        drop(gone_views);
    }

    /// Heap start and global native slot of handle `at`, when its heap is
    /// shader visible.
    pub(super) fn global(&self, at: u64) -> Option<u32> {
        self.place(at)?.global()
    }

    pub(super) fn sampler_words(&self, sampler: &Arc<Sampler>) -> Option<[u32; 13]> {
        self.authored.samplers.lock().unwrap_or_else(|e| e.into_inner()).iter()
            .find_map(|(words, weak)| (weak.as_ptr() == Arc::as_ptr(sampler)).then_some(*words))
    }

    pub(super) fn capture_sampler(&self, slot: u32) -> Option<Arc<Sampler>> {
        self.heap_slots.iter().filter(|h| h.kind == 1).find_map(|heap| {
            let index = slot.checked_sub(heap.native?)?;
            let at = heap.start + u64::from(index) * heap.width;
            match (at < heap.end).then(|| self.slot_of(at))? {
                Some(Slot::Sampler(s)) => Some(s.clone()),
                _ => None,
            }
        })
    }

    /// Current title-side TLAS binding for comparison with a GPU slot snapshot.
    pub(super) fn ray_title(&self, global: u32) -> Option<u64> {
        self.heap_slots.iter().filter(|h| h.kind == 0).find_map(|heap| {
            let index = global.checked_sub(heap.native?)?;
            let at = heap.start + u64::from(index) * heap.width;
            match (at < heap.end).then(|| self.slot_of(at))? {
                Some(Slot::Address { address }) => Some(address),
                _ => None,
            }
        })
    }

    pub(super) fn table_handle(&self, base: u64, index: u32) -> Option<u64> {
        let (&start, heap) = self.heaps.range(..=base).next_back()?;
        let stride = stride(heap.kind)?;
        let offset = base - start;
        let slot = offset / stride + u64::from(index);
        (heap.kind < 2 && offset.is_multiple_of(stride) && slot < u64::from(heap.count)
            && self.global(base).is_some())
            .then(|| start + slot * stride)
    }

    /// `f` with the writes of whoever has the tables to itself.
    fn alone<R>(&mut self, f: impl FnOnce(&Self, &mut Out) -> R) -> R {
        let writes = self.bindless.as_mut().map(|b| b.take_own()).unwrap_or_default();
        let mut out = Out { writes, ..Out::default() };
        let result = f(self, &mut out);
        if let Some(b) = &mut self.bindless {
            b.give_own(out.writes);
        }
        result
    }

    /// Stores (or clears) handle `at`; a shader-visible slot is written
    /// through to the native set, the value it replaces retires.
    fn put(&mut self, device: &Device, at: u64, value: Option<Slot>) {
        self.alone(|tables, out| {
            if let Some(place) = tables.place(at) {
                place.with(|entry| tables.put_entry(device, place, entry, value, out));
            }
        });
    }

    fn put_entry(
        &self,
        device: &Device,
        place: Place<'_>,
        entry: &mut Entry,
        value: Option<Slot>,
        out: &mut Out,
    ) -> bool {
        self.unlight(place, entry);
        let [lo, hi] = self.authored.words_of(value.as_ref().unwrap_or(&Slot::Null));
        let words = [RECORD_TAG, lo, hi];
        // SAFETY: `at` is a slot of a registered heap, title memory or ours,
        // at least 16 bytes.
        unsafe { (place.at() as *mut [u32; 3]).write_unaligned(words) };
        let key = u64::from(hi) << 32 | u64::from(lo);
        let epoch = crate::guest::mapping_epoch();
        entry.known = Some(Known::new(key, epoch));
        let is_guest_buffer = matches!(value, Some(Slot::Constant { .. } | Slot::Plain { .. } | Slot::Buffer(_)));
        let (slot_kind, slot_flags) = classify_slot(value.as_ref());
        let plain = self.cache_slot(device, place, entry, value, "put_entry", out);
        entry.observed = crate::copy_backing::enabled().then(|| ObservedRecord {
            words,
            epoch: Epoch::new(epoch),
            frame: crate::copy_backing::frame_number() as u32,
            speculative: false,
            is_guest_buffer,
            slot_kind,
            slot_flags: if plain && is_guest_buffer { slot_flags | OBS_FLAG_PLAIN } else { slot_flags },
            global_slot: place.view_slot(),
        });
        plain
    }

    /// Whether nobody has to hear of who reads the slot.
    fn cache_slot(
        &self,
        device: &Device,
        place: Place<'_>,
        entry: &mut Entry,
        value: Option<Slot>,
        writer: &'static str,
        out: &mut Out,
    ) -> bool {
        let old = std::mem::replace(&mut entry.slot, value);
        if self.bindless.is_none() {
            return false;
        }
        if let (Some(Slot::Image(was)), Some(Slot::Image(is))) = (&old, &entry.slot) {
            hold::take_over(was, is);
        }
        let plain =
            self.write_through(device, place, entry.slot.as_ref().unwrap_or(&Slot::Null), false, writer, out);
        out.let_go(old);
        plain
    }

    /// Drops dead-section XMem host imports from bindless buffer slots and
    /// `GuestBuffer::recent` caches while the GPU is idle so Windows can
    /// release the closed XMem section's pagefile commit immediately.
    pub(super) fn purge_dead_buffers(&mut self) -> usize {
        let mut purged = 0;
        if let Some(b) = &mut self.bindless {
            purged += b.purge_dead_buffers();
        }
        for heap in &mut self.heap_slots {
            heap.for_each(|_, entry| {
                entry.observed.take_if(|observed| observed.is_guest_buffer);
                if let Some(Slot::Buffer(desc)) = &entry.slot {
                    desc.purge_dead();
                }
            });
        }
        self.authored.for_each_object(|slot| {
            if let Slot::Buffer(desc) = slot {
                desc.purge_dead();
            }
        });
        self.authored.forget_unused();
        purged
    }

    /// What the title has at a handle, for `CORE2_REUSE_COUNT`: its kind, and
    /// a number that is the same for the same view of the same memory.
    pub(super) fn named(&self, at: u64) -> (usize, u64) {
        use std::hash::{DefaultHasher, Hash, Hasher};
        let nothing = (kind_in_log(None), 0);
        let Some([tag, lo, hi]) = self.place(at).map(Place::words) else { return nothing };
        if tag != RECORD_TAG {
            return nothing;
        }
        let Ok(slot) = self.authored.value(lo, hi) else { return nothing };
        let mut hasher = DefaultHasher::new();
        match &slot {
            Slot::Constant { address, size } => (address, size).hash(&mut hasher),
            Slot::Plain { address, size, stride } => (address, size, stride).hash(&mut hasher),
            Slot::Buffer(view) => {
                let memory = |range: &BufferRange| {
                    let start = range.resource.guest_address();
                    let start = start.unwrap_or(std::ptr::from_ref::<Resource>(&range.resource).addr() as u64);
                    (start + range.offset, range.bytes)
                };
                (memory(&view.data), view.counter.as_ref().map(memory)).hash(&mut hasher);
                (view.format, view.stride, view.element, view.writable).hash(&mut hasher);
            }
            Slot::Image(view) => {
                let resource = std::ptr::from_ref::<Resource>(&view.resource).addr();
                let image = view.placed.as_ref().map_or(resource, |texture| Arc::as_ptr(texture).addr());
                let range = view.range();
                (image, view.writable, view.spec.format.as_raw(), view.spec.kind.as_raw()).hash(&mut hasher);
                (range.aspect_mask.as_raw(), range.base_mip_level, range.level_count).hash(&mut hasher);
                (range.base_array_layer, range.layer_count).hash(&mut hasher);
            }
            Slot::Sampler(sampler) => Arc::as_ptr(sampler).addr().hash(&mut hasher),
            Slot::Address { address } => address.hash(&mut hasher),
            Slot::Null => {}
        }
        (kind_in_log(Some(&slot)), hasher.finish())
    }

    /// Stores what the record at shader-visible handle `at` names, when the
    /// title copied it there itself (legacy `sync_heaps`).
    pub(super) fn sync(&mut self, device: &Device, at: u64) {
        self.sync_slot(device, at, false);
    }

    /// Probe dynamic slots without treating untouched entries as static bindings.
    pub(super) fn sync_speculative(&mut self, device: &Device, at: u64) {
        self.sync_slot(device, at, true);
    }

    pub(super) fn inspect_slot(&self, at: u64) -> Option<Slot> {
        if !(self.accepts(at, 1, 0) || self.accepts(at, 1, 1)) {
            return None;
        }
        // SAFETY: this is a registered descriptor slot.
        let [tag, lo, hi] = unsafe { (at as *const [u32; 3]).read_unaligned() };
        (tag == RECORD_TAG).then(|| self.authored.value(lo, hi).ok()).flatten()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_slot(
        &self,
        device: &Device,
        at: u64,
        shader: &str,
        slot: impl Fn() -> String,
        expected: Option<super::root::Class>,
        speculative: bool,
        pass: &mut super::binding_validate::ValidationPass,
    ) -> bool {
        use super::{binding_validate as validation, root::Class};

        let validate = validation::validate_bindings();
        let guard_writes = validation::guard_gpu_writes();
        let report = |reason, actual: &str| {
            validation::log_mismatch("table_slot", reason, shader, &slot(),
                match expected {
                    Some(Class::Cbv) => "cbv",
                    Some(Class::Srv) => "srv",
                    Some(Class::Uav) => "uav",
                    Some(Class::Sampler) => "sampler",
                    None => "live-table-slot",
                },
                actual, "skip-command");
        };
        if !(self.accepts(at, 1, 0) || self.accepts(at, 1, 1)) {
            if !speculative && validate {
                report("outside_heap", &format!("handle={at:#x}"));
                return false;
            }
            return true;
        }
        // SAFETY: this is a registered descriptor slot.
        let [tag, lo, hi] = unsafe { (at as *const [u32; 3]).read_unaligned() };
        if tag != RECORD_TAG {
            let previous = self.slot_of(at).filter(|slot| !matches!(slot, Slot::Null));
            if [tag, lo, hi] != [0; 3] && !speculative
                && (expected.is_some() || previous.is_some())
                && (validate || (guard_writes && expected == Some(Class::Uav)))
            {
                report(
                    if previous.is_some() { "untagged_overwritten" } else { "uninitialized_slot" },
                    &format!("handle={at:#x} words=({tag:#x},{lo:#x},{hi:#x}) previous={}", Self::describe_slot(previous.as_ref())),
                );
                return false;
            }
            return true;
        }

        let value = match self.authored.value(lo, hi) {
            Ok(Slot::Null) => return true,
            Ok(value) => value,
            Err(reason) if validate || (guard_writes && expected == Some(Class::Uav)) => {
                report(reason, &format!("handle={at:#x} words=({tag:#x},{lo:#x},{hi:#x})"));
                return false;
            }
            Err(_) => return true,
        };
        if (validate || (guard_writes && expected == Some(Class::Uav)))
            && let Some(class) = expected
            && !slot_matches_class(&value, class)
        {
            report("descriptor_class_mismatch", &format!("handle={at:#x} {}", Self::describe_slot(Some(&value))));
            return false;
        }

        match &value {
            Slot::Buffer(buffer) => {
                let writable = buffer.is_writable() && !matches!(expected, Some(Class::Cbv));
                if !validate && !(guard_writes && writable) {
                    return true;
                }
                let ranges = buffer.guest_address().map(|address| ("buffer", address, buffer.byte_len()))
                    .into_iter().chain(buffer.counter_guest_range().map(|(address, size)| ("counter", address, size)));
                let mut valid = true;
                for (part, address, size) in ranges {
                    let status = pass.classify(device, address, size);
                    if (writable && !status.is_storage_write()) || (validate && !status.is_readable_gpu_address()) {
                        report(status.reason(), &format!("handle={at:#x} {part} guest={address:#x}+{size:#x} {status:?}"));
                        valid = false;
                    }
                }
                valid
            }
            Slot::Constant { address, size } | Slot::Plain { address, size, .. } if validate && *size != 0 => {
                let status = pass.classify(device, *address, u64::from(*size));
                if !status.is_readable_gpu_address() {
                    report(status.reason(), &format!("handle={at:#x} memory={address:#x}+{size:#x} {status:?}"));
                    return false;
                }
                true
            }
            _ => true,
        }
    }

    /// OLDWOLF_RECORD_LOG_KEYS: a handle's raw words and what they name.
    pub(super) fn describe_handle(&self, at: u64) -> String {
        if !(self.accepts(at, 1, 0) || self.accepts(at, 1, 1)) {
            return "outside_heap slot=none".to_owned();
        }
        // SAFETY: this is a registered descriptor slot.
        let [tag, lo, hi] = unsafe { (at as *const [u32; 3]).read_unaligned() };
        format!(
            "words=({tag:#x},{lo:#x},{hi:#x}) tagged={} record={} synced={}",
            tag == RECORD_TAG,
            Self::describe_slot(self.inspect_slot(at).as_ref()),
            Self::describe_slot(self.slot_of(at).as_ref()),
        )
    }

    fn describe_slot(slot: Option<&Slot>) -> String {
        match slot {
            None => "none".to_owned(),
            Some(Slot::Null) => "null".to_owned(),
            Some(Slot::Constant { address, size }) => {
                format!("CBV(addr={address:#x} size={size})")
            }
            Some(Slot::Plain { address, size, stride }) => {
                format!("Plain(addr={address:#x} size={size} stride={stride})")
            }
            Some(Slot::Buffer(d)) => format!(
                "Buffer(resource={:p} guest={:#x?} offset={:#x} bytes={} writable={})",
                &*d.data.resource, d.guest_address(), d.data.offset,
                d.byte_len(),
                d.is_writable()
            ),
            Some(Slot::Image(v)) => format!(
                "Image(resource={:p} format={} {}x{} writable={})", &*v.resource,
                v.resource.desc.format, v.resource.desc.width, v.resource.desc.height, v.writable,
            ),
            Some(Slot::Sampler(_)) => "Sampler".to_owned(),
            Some(Slot::Address { address }) => format!("Address(title={address:#x})"),
        }
    }

    fn invalidate_cached_record(
        &self,
        device: &Device,
        place: Place<'_>,
        entry: &mut Entry,
        out: &mut Out,
    ) {
        entry.known = None;
        let global = (place.heap.kind == 0).then(|| place.global()).flatten();
        let Some(bindless) = &self.bindless else {
            entry.slot = None;
            return;
        };
        let keep_vk_view = global.is_some_and(|g| {
            matches!(entry.slot, Some(Slot::Image(_) | Slot::Sampler(_))) || bindless.has_texel_view(g)
        });
        if keep_vk_view {
            // The BDA buffer record becomes the safe null, so shaders never hit
            // the old buffer. The Vulkan views go too where the device takes
            // empty ones; elsewhere they stay valid until overwritten.
            if let Some(g) = global {
                bindless.clear_buffer_record(&mut out.writes, g, false, "invalidate_cached");
            }
            if let Some(old) = entry.slot.take() {
                out.writes.retire(super::bindless::Keep::Slot(old));
            }
        } else if entry.slot.is_some() {
            self.cache_slot(device, place, entry, None, "invalidate_cached", out);
        } else if let Some(g) = global {
            bindless.clear_buffer_record(&mut out.writes, g, false, "invalidate_cached");
        }
    }

    fn sync_slot(&mut self, device: &Device, at: u64, speculative: bool) {
        let _ = self.sync_slot_fast(device, at, speculative);
    }

    /// True when `sync_slot_fast` would return early without a change: the
    /// record words are the observed ones and still valid this frame.
    fn fresh(&self, at: u64, speculative: bool) -> bool {
        self.fresh_meta(at, speculative).is_some()
    }

    /// Whether the title has another descriptor at `at` than the tables. It
    /// copies the bytes itself, and of a large table only the first slots are
    /// looked at when a command names it.
    pub(super) fn replaced(&self, at: u64) -> bool {
        self.place(at).is_some_and(|place| {
            let [tag, lo, hi] = place.words();
            if let Some(key) = self.light_at(place) {
                return tag == RECORD_TAG && key != u64::from(hi) << 32 | u64::from(lo);
            }
            tag == RECORD_TAG
                && place.with(|entry| entry.known.is_some_and(|known| known.words != [lo, hi]))
        })
    }

    /// `fresh` plus the (kind, flags, global slot) that sync would return.
    pub(super) fn fresh_meta(&self, at: u64, speculative: bool) -> Option<Meta> {
        if !crate::copy_backing::enabled() {
            return None;
        }
        let place = self.place(at)?;
        place.with(|entry| self.fresh_entry(place, entry, place.words(), speculative))
    }

    /// What `entry` names, if the tables have it as the title does: the same
    /// words, naming memory that is mapped as it was.
    fn fresh_entry(&self, place: Place<'_>, entry: &mut Entry, words: [u32; 3], speculative: bool) -> Option<Meta> {
        let observed = entry.observed.as_mut()?;
        if observed.words != words
            || !speculative && observed.speculative
            || super::binding_validate::refresh_buffer_records()
        {
            return None;
        }
        let global = Some(observed.global_slot).filter(|&slot| slot != u32::MAX).or_else(|| place.global());
        let epoch = crate::guest::mapping_epoch();
        if observed.epoch.get() != epoch && observed.is_guest_buffer {
            let (slot, b) = global.zip(self.bindless.as_ref())?;
            let current = if fast_desc_sync() {
                b.copy_record_current_at_epoch(slot, observed.epoch.get())
            } else {
                b.copy_record_current(slot)
            };
            if !current {
                return None;
            }
        }
        let frame = crate::copy_backing::frame_number();
        if observed.frame != frame as u32 && crate::copy_backing::residency() && !crate::fault::strict_lifetime() {
            let [tag, lo, hi] = words;
            if tag == RECORD_TAG && hi >> KIND_SHIFT == 0 {
                self.authored.touch(lo, frame);
            }
            if observed.is_guest_buffer
                && global.zip(self.bindless.as_ref()).is_some_and(|(slot, b)| b.promote_copy_slot(slot))
            {
                return None;
            }
            observed.frame = frame as u32;
        }
        observed.epoch = Epoch::new(epoch);
        crate::copy_backing::note_descriptor_probe(true);
        Some((observed.slot_kind, observed.slot_flags, observed.global_slot))
    }

    fn sync_slot_fast(&mut self, device: &Device, at: u64, speculative: bool) -> Option<Meta> {
        self.alone(|tables, out| {
            let place = tables.place(at)?;
            Some(place.with(|entry| tables.sync_entry(device, place, entry, speculative, None, out)).0)
        })
    }

    /// Brings one slot up to date with what the title has there. What it
    /// names, and whether anything had to be done. `named`: what a token was
    /// just found to name.
    fn sync_entry(
        &self,
        device: &Device,
        place: Place<'_>,
        entry: &mut Entry,
        speculative: bool,
        named: Option<Named>,
        out: &mut Out,
    ) -> (Meta, bool) {
        self.unlight(place, entry);
        let words = place.words();
        if let Some(meta) = self.fresh_entry(place, entry, words, speculative) {
            return (meta, false);
        }
        let indexed = crate::copy_backing::enabled();
        let (epoch, frame) = (crate::guest::mapping_epoch(), crate::copy_backing::frame_number());
        if indexed {
            crate::copy_backing::note_descriptor_probe(false);
        }
        let used = indexed.then_some(frame);
        let plain = self.sync_record(device, place, entry, speculative, words, epoch, used, named, out);
        let (slot_kind, mut slot_flags) = classify_slot(entry.slot.as_ref());
        let global_slot = if indexed || crate::guest::core_memory::enabled() { place.view_slot() } else { u32::MAX };
        let buffer = matches!(slot_kind, OBS_KIND_CONSTANT | OBS_KIND_BUFFER);
        let set = self.bindless.as_ref().filter(|_| global_slot != u32::MAX);
        if buffer && set.is_some_and(|set| plain.unwrap_or_else(|| set.plain(global_slot))) {
            slot_flags |= OBS_FLAG_PLAIN;
        }
        if indexed {
            entry.observed = Some(ObservedRecord {
                // Non-strict synchronization can re-encode the descriptor.
                words: if super::bindless::handle_stale_records() { words } else { place.words() },
                epoch: Epoch::new(epoch),
                frame: frame as u32,
                speculative,
                is_guest_buffer: buffer,
                slot_kind,
                slot_flags,
                global_slot,
            });
        }
        ((slot_kind, slot_flags, global_slot), true)
    }

    /// Whether nobody has to hear of who reads the slot, if it was written.
    #[allow(clippy::too_many_arguments)]
    fn sync_record(
        &self,
        device: &Device,
        place: Place<'_>,
        entry: &mut Entry,
        speculative: bool,
        [tag, lo, hi]: [u32; 3],
        epoch: u64,
        used: Option<u64>,
        named: Option<Named>,
        out: &mut Out,
    ) -> Option<bool> {
        let strict = super::bindless::handle_stale_records();
        if tag != RECORD_TAG {
            // One that a shader may only reach reads zeros as well once the title cleared it.
            if !speculative || device.gpu.null_descriptors {
                if strict && (entry.slot.is_some() || entry.known.is_some()) {
                    self.invalidate_cached_record(device, place, entry, out);
                } else if !strict && !speculative {
                    super::bindless::note("table slot without a record",
                        format_args!("at={:#x} words={tag:#x} {lo:#x} {hi:#x}", place.at()));
                }
            }
            return None;
        }

        let key = u64::from(hi) << 32 | u64::from(lo);
        if let Some(previous) = entry.known
            && previous.key() == key
        {
            let previous_epoch = previous.epoch.get();
            if let Some(frame) = used
                && hi >> KIND_SHIFT == 0
            {
                self.authored.touch(lo, frame);
            }
            let force = super::binding_validate::refresh_buffer_records();
            let native = place.global().zip(self.bindless.as_ref());
            let remapped = (refresh_mapped_records() || crate::copy_backing::enabled()) && previous_epoch != epoch;
            let promote = crate::copy_backing::residency()
                && native.is_some_and(|(slot, b)| b.promote_copy_slot(slot));
            let current = remapped
                && crate::copy_backing::enabled()
                && native.is_some_and(|(slot, b)| {
                    if fast_desc_sync() {
                        b.copy_record_current_at_epoch(slot, previous_epoch)
                    } else {
                        b.copy_record_current(slot)
                    }
                });
            if (force || (remapped && !current) || promote) && let Ok(value) = self.authored.value(lo, hi) {
                let resolve = match &value {
                    Slot::Constant { .. } | Slot::Plain { .. } => true,
                    Slot::Buffer(buffer) => force || buffer.guest_address().is_some(),
                    _ => false,
                };
                entry.known = Some(Known::new(key, epoch));
                return resolve.then(|| self.write_through(device, place, &value, true, "sync_remap", out));
            } else if current {
                entry.known = Some(Known::new(key, epoch));
            }
            return None;
        }
        let value = match named {
            Some((words, value)) if words == key => value,
            _ => self.authored.value_used(lo, hi, used),
        };
        match value {
            Ok(Slot::Null) if strict => {
                if entry.slot.is_some() || entry.known.is_some() {
                    self.invalidate_cached_record(device, place, entry, out);
                }
            }
            Ok(value) if strict => {
                entry.known = Some(Known::new(key, epoch));
                let tag = if speculative { "sync_speculative" } else { "sync_record" };
                return Some(self.cache_slot(device, place, entry, Some(value), tag, out));
            }
            Ok(value) => return Some(self.put_entry(device, place, entry, Some(value), out)),
            Err("stale_record") => {
                crate::copy_backing::note_stale_descriptor(speculative, place.at(), lo, hi);
                if strict && (entry.slot.is_some() || entry.known.is_some()) {
                    self.invalidate_cached_record(device, place, entry, out);
                }
            }
            Err(_) => {}
        }
        None
    }

    /// Publish a descriptor when its heap is shader-visible. Whether nobody
    /// has to hear of who reads the slot.
    fn write_through(
        &self,
        device: &Device,
        place: Place<'_>,
        value: &Slot,
        unchanged_descriptor: bool,
        writer: &'static str,
        out: &mut Out,
    ) -> bool {
        let Some((g, bindless)) = place.global().zip(self.bindless.as_ref()) else { return true };
        let Out { writes: out, spans, ring, .. } = out;
        if let Slot::Address { address } = value {
            if super::own_memory::wanted() {
                let (address, size) = super::own_memory::scene_of(&device.gpu, *address).unwrap_or_default();
                bindless.write_title_address(out, g, address, size, writer);
            } else {
                bindless.write_title_address(out, g, *address, 0, writer);
            }
            return true;
        }
        if matches!(value, Slot::Buffer(d) if d.is_writable())
            && super::binding_validate::guard_gpu_writes()
            && let Slot::Buffer(d) = value
        {
            let ranges = d.guest_address().map(|address| (address, d.byte_len()))
                .into_iter().chain(d.counter_guest_range());
            if ranges.into_iter().any(|(address, size)| {
                !super::binding_validate::classify_gpu_address(device, address, size)
                    .is_storage_write()
            }) {
                bindless.clear_buffer_record(out, g, true, "guard_clear");
                return true;
            }
        }
        let source = match value {
            Slot::Constant { address, size } if *size != 0 => spans
                .at(device, *address, u64::from(*size), true, "CBV descriptor")
                .map(|found| ring.place(*address, *size).unwrap_or(found))
                .map(|(buffer, offset)| super::bindless::Source {
                    buffer,
                    offset,
                    size: u64::from(*size),
                    stride: constant_row_stride(),
                    format: 0,
                    writable: false,
                })
                .map_err(|e| report_once("native CBV record", &e))
                .ok(),
            Slot::Plain { address, size, stride } => spans
                .at(device, *address, u64::from(*size), false, "buffer descriptor")
                .map(|(buffer, offset)| super::bindless::Source {
                    buffer,
                    offset,
                    size: u64::from(*size),
                    stride: *stride,
                    format: 0,
                    writable: false,
                })
                .map_err(|e| report_once("native buffer record", &e))
                .ok(),
            Slot::Buffer(d) => d
                .source(device, spans)
                .map_err(|e| report_once("native buffer record", &e))
                .ok(),
            _ => None,
        };
        let resolved = !matches!(value, Slot::Buffer(_) | Slot::Plain { .. } | Slot::Constant { .. })
            || source.as_ref().is_some_and(|source| !source.buffer.is_dead());
        let kind = place.heap.kind;
        if resolved {
            if unchanged_descriptor
                && source.as_ref().is_some_and(|s| {
                    bindless.matches_buffer_record(g, s.buffer, s.offset, s.size, s.stride, s.format)
                })
            {
                return bindless.plain(g);
            }
            bindless.write_as(out, g, kind, value, source, writer)
        } else if super::binding_validate::guard_gpu_writes() || super::title_memory::buffer_ranges() {
            bindless.clear_buffer_record(out, g, matches!(value, Slot::Buffer(d) if d.is_writable()), "unresolved_clear");
            true
        } else {
            bindless.write_as(out, g, kind, value, source, writer)
        }
    }
}

fn slot_matches_class(slot: &Slot, class: super::root::Class) -> bool {
    use super::root::Class;
    match (slot, class) {
        (Slot::Null, _) | (Slot::Constant { .. } | Slot::Buffer(_), Class::Cbv)
        | (Slot::Plain { .. }, Class::Cbv | Class::Srv)
        | (Slot::Sampler(_), Class::Sampler) => true,
        (Slot::Buffer(buffer), Class::Srv) => !buffer.is_writable(),
        (Slot::Buffer(buffer), Class::Uav) => buffer.is_writable(),
        (Slot::Image(view), Class::Srv) => !view.writable,
        (Slot::Image(view), Class::Uav) => view.writable,
        _ => false,
    }
}

fn report_once(label: &str, error: &anyhow::Error) {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() {
        eprintln!("oldwolf {label} failed | n={n} {error:#}");
    }
}

fn report(label: &str, result: Result<()>) {
    if let Err(error) = result {
        eprintln!("oldwolf {label} failed | {error:#}");
    }
}

/// A descriptor the title writes at a handle of its own.
fn write(device: &Device, at: u64, kind: u32, value: Slot) -> Result<()> {
    if authored::lazy() {
        return device.authored.write(at, kind, value);
    }
    let _descriptor_gate = device.descriptor_mutation();
    device.views.lock().unwrap_or_else(|e| e.into_inner()).update(device, at, kind, value)
}

pub(super) unsafe extern "system" fn constant(this: This, desc: *const u32, at: u64) {
    let device = unsafe { &*this.cast::<Device>() };
    let value = if desc.is_null() {
        Slot::Null
    } else {
        // D3D12_CONSTANT_BUFFER_VIEW_DESC has three initialized words and
        // four bytes of trailing padding on x64.
        let [lo, hi, size] = unsafe { desc.cast::<[u32; 3]>().read_unaligned() };
        Slot::Constant {
            address: u64::from(lo) | (u64::from(hi) << 32),
            size,
        }
    };
    report("CreateConstantBufferView", write(device, at, 0, value));
}

fn swizzle(map: u32, shift: u32) -> Result<vk::ComponentSwizzle> {
    use vk::ComponentSwizzle as S;
    Ok(match (map >> shift) & 7 {
        0 => S::R,
        1 => S::G,
        2 => S::B,
        3 => S::A,
        4 => S::ZERO,
        5 => S::ONE,
        _ => anyhow::bail!("invalid shader component swizzle"),
    })
}

/// `OLDWOLF_STENCIL_GREEN=1`: the title finds the stencil of a pixel in the
/// green channel of the plane, Vulkan has it in red. Off: green reads 0.
fn stencil_in_green() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_STENCIL_GREEN").is_some_and(|v| v == "1"))
}

/// The channels of a stencil plane, (0, stencil, 0, 1), as the view picks them.
fn stencil_channels(picked: vk::ComponentMapping) -> vk::ComponentMapping {
    use vk::ComponentSwizzle as S;
    let from = |s: S, own: S| match if s == S::IDENTITY { own } else { s } {
        S::G => S::R,
        S::A | S::ONE => S::ONE,
        _ => S::ZERO,
    };
    vk::ComponentMapping::default()
        .r(from(picked.r, S::R))
        .g(from(picked.g, S::G))
        .b(from(picked.b, S::B))
        .a(from(picked.a, S::A))
}

#[derive(Clone, Copy)]
struct Subresources {
    kind: vk::ImageViewType,
    mip: u32,
    levels: u32,
    start_layer: u32,
    layers: u32,
    plane: u32,
}

fn shader_subresources(image: &ImageMeta, desc: *const u32, unordered: bool) -> Result<Subresources> {
    use vk::{ImageType as I, ImageViewType as V, SampleCountFlags as S};
    let alias = image.layers > 1;
    let msaa = image.samples != S::TYPE_1;
    let default_dim = match (image.kind, alias, msaa) {
        (I::TYPE_1D, false, _) => 2,
        (I::TYPE_1D, true, _) => 3,
        (I::TYPE_2D, false, false) => 4,
        (I::TYPE_2D, true, false) => 5,
        (I::TYPE_2D, false, true) => 6,
        (I::TYPE_2D, true, true) => 7,
        (I::TYPE_3D, _, _) => 8,
        _ => anyhow::bail!("unknown Vulkan image dimension"),
    };
    let word = |index| unsafe { desc.add(index).read_unaligned() };
    let dim = if desc.is_null() { default_dim } else { word(1) };
    let (kind, expected, multisampled) = match dim {
        2 => (V::TYPE_1D, I::TYPE_1D, false),
        3 => (V::TYPE_1D_ARRAY, I::TYPE_1D, false),
        4 => (V::TYPE_2D, I::TYPE_2D, false),
        5 => (V::TYPE_2D_ARRAY, I::TYPE_2D, false),
        6 => (V::TYPE_2D, I::TYPE_2D, true),
        7 => (V::TYPE_2D_ARRAY, I::TYPE_2D, true),
        8 => (V::TYPE_3D, I::TYPE_3D, false),
        9 => (V::CUBE, I::TYPE_2D, false),
        10 => (V::CUBE_ARRAY, I::TYPE_2D, false),
        _ => anyhow::bail!("unknown shader image view dimension {dim}"),
    };
    ensure!(
        expected == image.kind && msaa == multisampled && (!unordered || (!msaa && dim < 9)),
        "shader view dimension {dim} does not match its image"
    );
    let mut range = Subresources {
        kind,
        mip: 0,
        levels: if unordered { 1 } else { image.levels },
        start_layer: 0,
        layers: if matches!(dim, 3 | 5 | 7) {
            image.layers
        } else {
            1
        },
        plane: 0,
    };
    if !desc.is_null() {
        if unordered {
            range.mip = word(2);
            match dim {
                3 | 5 => {
                    range.start_layer = word(3);
                    range.layers = word(4);
                    if dim == 5 {
                        range.plane = word(5);
                    }
                }
                4 => range.plane = word(3),
                8 => {
                    let depth = image.depth.checked_shr(range.mip).unwrap_or(0).max(1);
                    ensure!(
                        word(3) == 0 && (word(4) == u32::MAX || word(4) == depth),
                        "Vulkan storage image requires the full 3D mip depth"
                    );
                }
                _ => {}
            }
        } else {
            if !msaa {
                range.mip = word(4);
                range.levels = word(5);
            }
            let lod_word = match dim {
                2 | 8 => Some(6),
                3 | 10 => Some(8),
                4 => {
                    range.plane = word(6);
                    Some(7)
                }
                5 => {
                    range.plane = word(8);
                    Some(9)
                }
                9 => Some(6),
                _ => None,
            };
            ensure!(
                lod_word.is_none_or(|index| f32::from_bits(word(index)) == 0.0),
                "nonzero shader view minimum LOD"
            );
            match dim {
                3 | 5 => {
                    range.start_layer = word(6);
                    range.layers = word(7);
                }
                7 => {
                    range.start_layer = word(4);
                    range.layers = word(5);
                }
                9 => range.layers = 6,
                10 => {
                    range.start_layer = word(6);
                    range.layers = word(7).checked_mul(6).context("cube layer overflow")?;
                }
                _ => {}
            }
        }
    }
    ensure!(
        range.mip < image.levels,
        "shader view base mip is out of range"
    );
    if range.levels == u32::MAX {
        range.levels = image.levels - range.mip;
    }
    if range.layers == u32::MAX && range.start_layer < image.layers {
        range.layers = image.layers - range.start_layer;
    }
    ensure!(
        range.levels > 0
            && range.levels <= image.levels - range.mip
            && range.layers > 0
            && range
                .start_layer
                .checked_add(range.layers)
                .is_some_and(|end| end <= image.layers)
            && (!matches!(dim, 9 | 10)
                || (image.extent.width == image.extent.height && range.layers.is_multiple_of(6))),
        "shader view subresource range is out of bounds"
    );
    Ok(range)
}

fn image_view(
    device: &Device,
    resource: Ref<Resource>,
    desc: *const u32,
    unordered: bool,
    placed: Option<Arc<Texture>>,
) -> Result<Arc<View>> {
    let mut eager_image = match &placed {
        Some(tex) if unordered => Some(tex.materialize()?),
        Some(tex) => tex.resident_image(),
        None => Some(resource.try_image()?.context("shader image is missing")?),
    };
    let meta = match (&eager_image, &placed) {
        (_, Some(tex)) if tex.compact_residency() => tex.meta,
        (Some(img), _) => img.meta(),
        (None, Some(tex)) => tex.meta,
        (None, None) => unreachable!(),
    };
    let range = shader_subresources(&meta, desc, unordered)?;
    let dxgi = if desc.is_null() {
        0
    } else {
        unsafe { desc.read_unaligned() }
    };
    let dxgi = if dxgi == 0 {
        placed
            .as_ref()
            .map_or(if resource.is_guest_writable() { resource.desc.format } else { 0 }, |t| t.desc.format)
    } else {
        dxgi
    };
    let dxgi = if unordered && crate::image::compatibility_on() {
        crate::image::linear_uav_format(if dxgi == 0 { resource.desc.format } else { dxgi })
    } else {
        dxgi
    };
    use vk::{Format as F, ImageAspectFlags as A};
    let mut depth_storage = None;
    let (format, aspect) = if unordered && meta.aspect.contains(A::DEPTH) {
        ensure!(
            resource.desc.flags & 4 != 0,
            "depth resource does not allow UAVs"
        );
        let (base, aspect) = match (meta.format, dxgi, range.plane) {
            (F::D16_UNORM | F::D16_UNORM_S8_UINT, 54 | 56..=59, 0) => (53, A::DEPTH),
            (F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT, 41..=43, 0)
                if !matches!(resource.desc.format, 44 | 45) =>
            {
                (39, A::DEPTH)
            }
            (_, 62, 1) if meta.aspect.contains(A::STENCIL) => (60, A::STENCIL),
            _ => anyhow::bail!(
                "unsupported depth UAV format {dxgi} plane {} on {}",
                range.plane,
                resource.desc.format
            ),
        };
        let primary = eager_image
            .take()
            .context("depth UAV needs a resident depth image")?;
        eager_image = Some(primary.storage_plane(range.plane as usize, base)?);
        depth_storage = Some((primary, aspect));
        crate::image::format(dxgi).context("unknown depth UAV color format")?
    } else {
        let allow_alias = !unordered
            && (placed.as_ref().is_some_and(|t| t.is_alias()) || resource.is_guest_writable());
        let backing_fmt = resource.guest_backing_format();
        let resolved = if allow_alias {
            crate::image::alias_view_format_meta(&meta, backing_fmt, dxgi, range.plane)
        } else {
            crate::image::view_format_meta(&meta, backing_fmt, dxgi, range.plane)
        };
        resolved.with_context(
            || {
                format!(
                    "shader view format {dxgi} plane {} for resource format {}",
                    range.plane, resource.desc.format
                )
            })?
    };
    let mut components = if !unordered && !desc.is_null() {
        let map = unsafe { desc.add(2).read_unaligned() };
        vk::ComponentMapping::default()
            .r(swizzle(map, 0)?)
            .g(swizzle(map, 3)?)
            .b(swizzle(map, 6)?)
            .a(swizzle(map, 9)?)
    } else {
        vk::ComponentMapping::default()
    };
    // A8_UNORM lives as R8: its texel is (0, 0, 0, r), so each channel the
    // view picks is taken from that (fonts sample alpha).
    if !unordered && (dxgi == 65 || (dxgi == 0 && resource.desc.format == 65)) {
        use vk::ComponentSwizzle as S;
        let alpha = |s: S| match s {
            S::IDENTITY | S::A => S::R,
            S::ONE => S::ONE,
            _ => S::ZERO,
        };
        components = vk::ComponentMapping::default()
            .r(match components.r { S::IDENTITY => S::ZERO, s => alpha(s) })
            .g(match components.g { S::IDENTITY => S::ZERO, s => alpha(s) })
            .b(match components.b { S::IDENTITY => S::ZERO, s => alpha(s) })
            .a(alpha(components.a));
    }
    if !unordered && aspect == A::STENCIL && stencil_in_green() {
        components = stencil_channels(components);
    }
    let required = if unordered {
        vk::ImageUsageFlags::STORAGE
    } else {
        vk::ImageUsageFlags::SAMPLED
    };
    ensure!(
        eager_image
            .as_ref()
            .map_or(meta.usage, |image| image.usage)
            .contains(required),
        "image was created without {required:?} | format={} flags={:#x} extent={}x{} layers={} levels={}",
        resource.desc.format,
        resource.desc.flags,
        meta.extent.width,
        meta.extent.height,
        meta.layers,
        meta.levels
    );
    let key = ImageViewKey {
        resource: (&*resource as *const Resource).addr(),
        format: format.as_raw(),
        aspect: aspect.as_raw(),
        kind: range.kind.as_raw(),
        start_mip: range.mip,
        levels: range.levels,
        start_layer: range.start_layer,
        layers: range.layers,
        components: [
            components.r.as_raw(),
            components.g.as_raw(),
            components.b.as_raw(),
            components.a.as_raw(),
        ],
        writable: unordered,
    };
    let mut image_views = device.authored.image_views.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(view) = image_views.get(&key).and_then(Weak::upgrade) {
        return Ok(view);
    }
    let vk_range = meta
        .range(aspect)
        .base_mip_level(range.mip)
        .level_count(range.levels)
        .base_array_layer(range.start_layer)
        .layer_count(range.layers);
    let spec = ViewSpec {
        format,
        kind: range.kind,
        range: vk_range,
        components,
        usage: required,
    };
    // Colours a surface has are sRGB; normals, masks and tables are not, and
    // zeros are the better guess there.
    let soft = !unordered
        && placed.is_some()
        && matches!(
            format,
            vk::Format::BC1_RGB_SRGB_BLOCK | vk::Format::BC1_RGBA_SRGB_BLOCK | vk::Format::BC2_SRGB_BLOCK
                | vk::Format::BC3_SRGB_BLOCK | vk::Format::BC7_SRGB_BLOCK
        )
        && crate::live::on(crate::live::Id::MissingSoft);
    let placeholder = soft
        .then(|| device.placeholders.soft(range.kind))
        .flatten()
        .unwrap_or_else(|| device.placeholders.get(range.kind, aspect.contains(vk::ImageAspectFlags::DEPTH)));
    let (current, resident) = if let Some(image) = eager_image {
        let mut use_flags = vk::ImageViewUsageCreateInfo::default().usage(required);
        let info = vk::ImageViewCreateInfo::default()
            .image(image.image)
            .view_type(range.kind)
            .format(format)
            .subresource_range(match &placed {
                Some(texture) => texture.native_mip_range(vk_range)?,
                None => vk_range,
            })
            .components(components)
            .push_next(&mut use_flags);
        let handle = unsafe { device.gpu.device.create_image_view(&info, None) }
            .context("create Vulkan shader image view")?;
        let owned = Arc::new(OwnedImageView {
            gpu: device.gpu.clone(),
            handle,
            image,
        });
        (handle.as_raw(), Some(owned))
    } else {
        (placeholder.as_raw(), None)
    };
    let view = Arc::new(View {
        resource,
        writable: unordered,
        placed,
        mip_handle: None,
        spec,
        depth_storage,
        placeholder,
        current: AtomicU64::new(current),
        resident: Mutex::new(resident),
        tail: std::sync::OnceLock::new(),
        tail_asked: std::sync::atomic::AtomicU8::new(View::NOBODY),
        tail_failed: std::sync::atomic::AtomicBool::new(false),
        tail_lost: std::sync::atomic::AtomicBool::new(false),
        waits_for: AtomicU64::new(0),
        stand_in: AtomicU64::new(0),
        hold: Mutex::default(),
        marks: Default::default(),
    });
    image_views.insert(key, Arc::downgrade(&view));
    Ok(view)
}

/// Every view of an image that somebody holds: in a heap, authored, or in a
/// recording. Not those of the mip events.
pub(super) fn live_image_views(device: &Device) -> Vec<Arc<View>> {
    let views = device.authored.image_views.lock().unwrap_or_else(|e| e.into_inner());
    views.values().filter_map(Weak::upgrade).collect()
}

/// Computes the Vulkan [`ViewSpec`] for a sampled SRV over a mip-event handle
/// without touching `placed::Texture`, `core_textures`, or title memory.
pub(super) fn mip_view_spec(
    device: &Device,
    res_desc: &ResourceDesc,
    desc: *const u32,
) -> Result<ViewSpec> {
    let mut clean = *res_desc;
    clean.flags = 0;
    let meta = clean.image_meta(&device.gpu)?;
    let range = shader_subresources(&meta, desc, false)?;
    let dxgi = if desc.is_null() {
        clean.format
    } else {
        let w = unsafe { desc.read_unaligned() };
        if w == 0 { clean.format } else { w }
    };
    let (format, aspect) = crate::image::view_format_meta(&meta, clean.format, dxgi, range.plane)
        .with_context(|| {
            format!(
                "mip handle view format {dxgi} plane {} for resource format {}",
                range.plane, clean.format
            )
        })?;
    let mut components = if !desc.is_null() {
        let map = unsafe { desc.add(2).read_unaligned() };
        vk::ComponentMapping::default()
            .r(swizzle(map, 0)?)
            .g(swizzle(map, 3)?)
            .b(swizzle(map, 6)?)
            .a(swizzle(map, 9)?)
    } else {
        vk::ComponentMapping::default()
    };
    if dxgi == 65 || (dxgi == 0 && clean.format == 65) {
        use vk::ComponentSwizzle as S;
        let alpha = |s: S| match s {
            S::IDENTITY | S::A => S::R,
            S::ONE => S::ONE,
            _ => S::ZERO,
        };
        components = vk::ComponentMapping::default()
            .r(match components.r { S::IDENTITY => S::ZERO, s => alpha(s) })
            .g(match components.g { S::IDENTITY => S::ZERO, s => alpha(s) })
            .b(match components.b { S::IDENTITY => S::ZERO, s => alpha(s) })
            .a(alpha(components.a));
    }
    let vk_range = meta
        .range(aspect)
        .base_mip_level(range.mip)
        .level_count(range.levels)
        .base_array_layer(range.start_layer)
        .layer_count(range.layers);
    Ok(ViewSpec {
        format,
        kind: range.kind,
        range: vk_range,
        components,
        usage: vk::ImageUsageFlags::SAMPLED,
    })
}

/// Creates a sampled [`View`] backed by an event-driven mip handle (`placed: None`).
pub(super) fn create_mip_view(
    device: &Ref<Device>,
    res_desc: ResourceDesc,
    handle: u64,
    spec: ViewSpec,
    initial: Option<Arc<OwnedImageView>>,
) -> Result<Arc<View>> {
    let resource = Ref::new(Resource {
        _logical_range: None,
        header: super::Header::new(&super::RESOURCE_METHODS),
        device: device.clone(),
        desc: res_desc,
        heap: super::HeapProperties {
            kind: 1,
            cpu_pages: 0,
            pool: 1,
            creation_nodes: 1,
            visible_nodes: 1,
        },
        heap_flags: 0,
        allocation: super::Allocation::MipHandle(handle),
    });
    let placeholder = device
        .placeholders
        .get(spec.kind, spec.range.aspect_mask.contains(vk::ImageAspectFlags::DEPTH));
    let current = initial
        .as_ref()
        .map_or(placeholder.as_raw(), |ov| ov.handle.as_raw());
    Ok(Arc::new(View {
        resource,
        writable: false,
        placed: None,
        mip_handle: Some(handle),
        spec,
        depth_storage: None,
        placeholder,
        current: AtomicU64::new(current),
        resident: Mutex::new(initial),
        tail: std::sync::OnceLock::new(),
        tail_asked: std::sync::atomic::AtomicU8::new(View::NOBODY),
        tail_failed: std::sync::atomic::AtomicBool::new(false),
        tail_lost: std::sync::atomic::AtomicBool::new(false),
        waits_for: AtomicU64::new(0),
        stand_in: AtomicU64::new(0),
        hold: Mutex::default(),
        marks: Default::default(),
    }))
}

/// Writes a mip-handle [`View`] into descriptor handle `at`.
pub(super) fn write_mip_slot(device: &Device, at: u64, view: Arc<View>) -> Result<()> {
    write(device, at, 0, Slot::Image(view))
}

struct BufferElements {
    format: u32,
    stride: u32,
    element: u32,
    raw: bool,
    offset: u64,
    bytes: u64,
}

fn buffer_elements(desc: *const u32, unordered: bool) -> Result<BufferElements> {
    ensure!(
        !desc.is_null(),
        "buffer descriptor requires an explicit range"
    );
    let word = |index| unsafe { desc.add(index).read_unaligned() };
    ensure!(word(1) == 1, "shader buffer dimension is {}", word(1));
    let format = word(0);
    let start = if unordered { 2 } else { 4 };
    let first = u64::from(word(start)) | u64::from(word(start + 1)) << 32;
    let count = word(start + 2);
    let stride = word(start + 3);
    let flags = word(8);
    let element = match (format, stride, flags) {
        (0 | 39, 0, 1) => 4,
        (0, stride, 0) if stride > 0 => stride,
        (format, 0, 0) if format != 0 => {
            super::transfer::block(format)
                .filter(|(block, _)| *block == 1)
                .with_context(|| format!("unrecognized typed buffer format {format}"))?
                .1
        }
        _ => anyhow::bail!("invalid buffer format {format}, stride {stride}, flags {flags:#x}"),
    };
    let offset = first
        .checked_mul(u64::from(element))
        .context("shader buffer offset overflow")?;
    Ok(BufferElements {
        format,
        stride,
        element,
        raw: flags & 1 != 0,
        offset,
        bytes: u64::from(count) * u64::from(element),
    })
}

#[test]
fn ray_counter_raw_typed_and_structured_extents() {
    for (format, stride, flags) in [(39, 0, 1), (42, 0, 0), (0, 4, 0)] {
        let desc = [format, 1, 3, 0, 8192, stride, 0, 0, flags];
        let view = buffer_elements(desc.as_ptr(), true).unwrap();
        assert_eq!((view.offset, view.bytes, view.element), (12, 32768, 4));
        assert_eq!(view.raw, flags == 1);
    }
}

fn buffer_descriptor(
    device: &Device,
    resource: Ref<Resource>,
    desc: *const u32,
    unordered: bool,
    counter: Option<Ref<Resource>>,
    elements: BufferElements,
) -> Result<BufferDescriptor> {
    let BufferElements {
        format,
        stride,
        element,
        raw,
        offset,
        bytes,
    } = elements;
    let data = BufferRange::new(resource, offset, bytes)?;
    let word = |index| unsafe { desc.add(index).read_unaligned() };
    let counter = counter
        .map(|resource| {
            ensure!(
                unordered && stride != 0 && ptr::eq(&*resource.device, device),
                "UAV counter must accompany a structured buffer from the same device"
            );
            let offset = u64::from(word(6)) | u64::from(word(7)) << 32;
            ensure!(offset.is_multiple_of(4), "unaligned UAV counter");
            BufferRange::new(resource, offset, 4)
        })
        .transpose()?;
    Ok(BufferDescriptor {
        cached_source: Mutex::default(),
        data,
        counter,
        format,
        stride,
        element: if raw { 0 } else { element },
        writable: unordered,
    })
}

fn update_shader_view(
    this: This,
    resource: This,
    counter: This,
    desc: *const u32,
    at: u64,
    unordered: bool,
) -> Result<()> {
    let device = unsafe { &*this.cast::<Device>() };
    let value = if resource.is_null() {
        census(if unordered { 19 } else { 18 }, None, desc);
        // OW-RTMEMORY: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE
        // has no resource; its Location (words 4/5) is the title address the
        // traversal reads, as in Classic (descriptor/host.rs view_address).
        let word = |index: usize| unsafe { desc.add(index).read_unaligned() };
        if !unordered && !desc.is_null() && word(1) == 11 && (crate::title_memory::enabled() || super::own_memory::wanted()) {
            let address = u64::from(word(4)) | u64::from(word(5)) << 32;
            if address == 0 { Slot::Null } else { Slot::Address { address } }
        } else {
            Slot::Null
        }
    } else {
        let resource = unsafe { Ref::<Resource>::borrow_raw(resource) }
            .context("foreign descriptor resource")?;
        ensure!(
            ptr::eq(&*resource.device, device),
            "descriptor uses a foreign device"
        );
        census(if unordered { 19 } else { 18 }, Some(&resource.desc), desc);
        if resource.buffer_size().is_some() {
            let counter = if counter.is_null() {
                None
            } else {
                Some(
                    unsafe { Ref::<Resource>::borrow_raw(counter) }
                        .context("foreign UAV counter")?,
                )
            };
            Slot::Buffer(Arc::new(buffer_descriptor(
                device,
                resource,
                desc,
                unordered,
                counter,
                buffer_elements(desc, unordered)?,
            )?))
        } else {
            ensure!(counter.is_null(), "image UAV supplied a buffer counter");
            // A texture at a title address the GPU never writes: read from
            // that memory like a placed one (the UI's glyph cache is
            // written there by the CPU).
            let placed = if unordered {
                None
            } else {
                guest_texture(&resource)
            };
            let target = placed
                .as_ref()
                .map_or_else(|| resource.clone(), |t| t.resource.clone());
            // Lock-free title COM entry point: no rtvs/views/descriptor_gate held here.
            device.reclaim_before_new_target(&target.desc);
            Slot::Image(image_view(device, target, desc, unordered, placed)?)
        }
    };
    write(device, at, 0, value)
}

/// The placed texture over an address resource (slot 133) that is neither a
/// render target, depth nor unordered target: its contents are the title's
/// bytes at that address.
pub(super) fn guest_texture(resource: &Ref<Resource>) -> Option<Arc<Texture>> {
    let super::Allocation::GuestImage { address, .. } = &resource.allocation else {
        return None;
    };
    if resource.desc.flags & 7 != 0 || resource.is_guest_writable() {
        return None;
    }
    let device = &resource.device;
    let key = (*address, resource.desc, 0, u32::MAX);
    let mut placed_images = device.authored.placed_images.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(texture) = placed_images.get(&key).and_then(Weak::upgrade) {
        return Some(texture);
    }
    let lazy = crate::image::lazy_textures_on();
    match Texture::new_with_mode(
        device.clone(),
        resource.desc,
        *address,
        0,
        u32::MAX,
        Some(resource.clone()),
        lazy,
    ) {
        Ok(texture) => {
            let texture = Arc::new(texture);
            placed_images.insert(key, Arc::downgrade(&texture));
            Some(texture)
        }
        Err(error) => {
            report_once("address texture", &error);
            None
        }
    }
}

/// A view of `elements` of `stride` bytes in title memory.
#[cfg(test)]
pub(super) fn title_view(device: &Ref<Device>, address: u64, elements: u32, stride: u32) -> Arc<BufferDescriptor> {
    let desc = [0u32, 1, 0, 0, 0, 0, elements, stride, 0, 0, address as u32, (address >> 32) as u32];
    let elements = buffer_elements(desc.as_ptr(), false).expect("buffer view");
    let resource = Resource::from_test_guest_buffer(device, address, elements.bytes);
    Arc::new(buffer_descriptor(device, resource, desc.as_ptr(), false, None, elements).expect("buffer view"))
}

/// The one object for a buffer view of title memory, while somebody has it.
fn placed_buffer(
    device: &Ref<Device>,
    resource: ResourceDesc,
    desc: *const u32,
    address: u64,
    elements: BufferElements,
    unordered: bool,
) -> Result<Arc<BufferDescriptor>> {
    let key = authored::PlacedBuffer {
        address,
        resource,
        offset: elements.offset,
        bytes: elements.bytes,
        format: elements.format,
        stride: elements.stride,
        raw: elements.raw,
        unordered,
    };
    if let Some(known) = device.authored.placed_buffer(&key) {
        return Ok(known);
    }
    let buffer = Ref::new(Resource {
                _logical_range: None,
        header: super::Header::new(&super::RESOURCE_METHODS),
        device: device.clone(),
        desc: resource,
        heap: super::HeapProperties {
            kind: 1,
            cpu_pages: 0,
            pool: 1,
            creation_nodes: 1,
            visible_nodes: 1,
        },
        heap_flags: 0,
        allocation: super::Allocation::GuestBuffer(super::GuestBuffer {
            address,
            recent: Default::default(),
            _registration: super::binding_validate::register_guest_resource(
                &device.live_guest_resources, address, resource.width, "placed-buffer-view", unordered,
            ),
        }),
    });
    let made = Arc::new(buffer_descriptor(device, buffer, desc, unordered, None, elements)?);
    device.authored.keep_placed_buffer(key, &made);
    Ok(made)
}

fn update_placed_view(
    this: This,
    resource: *const ResourceDesc,
    desc: *const u32,
    at: u64,
    unordered: bool,
) -> Result<()> {
    let device =
        unsafe { Ref::<Device>::borrow_raw(this) }.context("foreign placed descriptor device")?;
    ensure!(
        !resource.is_null() && !desc.is_null(),
        "null placed descriptor description"
    );
    let mut resource = unsafe { resource.read_unaligned() };
    census(if unordered { 71 } else { 70 }, Some(&resource), desc);
    let word = |index| unsafe { desc.add(index).read_unaligned() };
    let address = u64::from(word(10)) | u64::from(word(11)) << 32;
    let value = if address == 0 {
        Slot::Null
    } else if resource.dimension == 1 {
        let elements = buffer_elements(desc, unordered)?;
        if elements.bytes == 0 {
            return write(&device, at, 0, Slot::Null);
        }
        if resource.width == 0 {
            // Address-only views can omit Width. The view defines the
            // smallest logical buffer that contains every named element.
            resource.width = elements
                .offset
                .checked_add(elements.bytes)
                .context("placed buffer extent overflow")?;
        }
        ensure!(
            address.checked_add(resource.width).is_some(),
            "placed buffer address range overflow"
        );
        if !unordered
            && (elements.raw || elements.stride != 0)
            && crate::live::on(crate::live::Id::PlainSlots)
            && elements.offset.checked_add(elements.bytes).is_some_and(|end| end <= resource.width)
            && let Ok(size) = u32::try_from(elements.bytes)
        {
            let (address, stride) = (address + elements.offset, elements.stride);
            if plain_words(address, size, stride).is_some() {
                return write(&device, at, 0, Slot::Plain { address, size, stride });
            }
        }
        Slot::Buffer(placed_buffer(&device, resource, desc, address, elements, unordered)?)
    } else {
        if !unordered && super::mip_events::is_active() {
            if super::mip_events::is_handle(address) {
                let desc_words: [u32; 16] = unsafe { desc.cast::<[u32; 16]>().read_unaligned() };
                super::mip_events::view_of_device(&device, &resource.to_words(), &desc_words, at, true);
                return Ok(());
            }
            super::mip_events::note_old_placed_view();
        }
        let dim = word(1);
        let (first, count) = if resource.flags & 4 != 0 {
            // All views of a writable placement must see the same image,
            // even when they select a different mip range.
            (0, u32::MAX)
        } else if unordered {
            (word(2), 1)
        } else if matches!(dim, 6 | 7) {
            (0, 1)
        } else {
            (word(4), word(5))
        };
        let count = if count == u32::MAX && resource.mip_levels > 0 {
            u32::from(resource.mip_levels).saturating_sub(first)
        } else {
            count
        };
        let lazy = !unordered && crate::image::lazy_textures_on();
        let key = (address, resource, first, count);
        let texture = {
            let mut placed_images = device.authored.placed_images.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(texture) = placed_images.get(&key).and_then(Weak::upgrade) {
                texture
            } else {
                let texture = Arc::new(Texture::new_with_mode(device.clone(), resource, address, first, count, None, lazy)
                    .with_context(|| format!("placed view dimension={dim} format={} address={address:#x} resource={resource:?}", word(0)))?);
                placed_images.insert(key, Arc::downgrade(&texture));
                if (unordered || resource.flags & 7 != 0 || resource.format == 67 || word(0) == 67)
                    && super::log_addr_alias() {
                    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                    if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 3000 {
                        eprintln!(
                            "oldwolf placed view | address={address:#x} uav={unordered} alias={} view_fmt={} view_dim={dim} res_fmt={} {}x{}x{} mips={} flags={:#x} res_dim={} layout={} first={first} count={count}",
                            texture.is_alias(), word(0), resource.format, resource.width, resource.height, resource.depth_or_array_size,
                            resource.mip_levels, resource.flags, resource.dimension, resource.layout,
                        );
                    }
                }
                texture
            }
        };
        Slot::Image(image_view(
            &device,
            texture.resource.clone(),
            desc,
            unordered,
            Some(texture),
        )?)
    };
    write(&device, at, 0, value)
}

pub(super) unsafe extern "system" fn create_placed_srv(
    this: This,
    resource: *const ResourceDesc,
    desc: *const u32,
    at: u64,
) {
    report(
        "CreatePlacedShaderResourceView",
        update_placed_view(this, resource, desc, at, false),
    );
}

pub(super) unsafe extern "system" fn create_placed_uav(
    this: This,
    resource: *const ResourceDesc,
    desc: *const u32,
    at: u64,
) {
    report(
        "CreatePlacedUnorderedAccessView",
        update_placed_view(this, resource, desc, at, true),
    );
}

pub(super) unsafe extern "system" fn shader_view(
    this: This,
    resource: This,
    desc: *const [u32; 10],
    at: u64,
) {
    report(
        "CreateShaderResourceView",
        update_shader_view(this, resource, ptr::null_mut(), desc.cast(), at, false),
    );
}

pub(super) unsafe extern "system" fn unordered_view(
    this: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    at: u64,
) {
    report(
        "CreateUnorderedAccessView",
        update_shader_view(this, resource, counter, desc.cast(), at, true),
    );
}

pub(super) fn census(slot: u32, resource: Option<&ResourceDesc>, desc: *const u32) {
    use std::{
        collections::BTreeSet,
        sync::{Mutex, OnceLock},
    };
    static ENABLED: OnceLock<bool> = OnceLock::new();
    if !*ENABLED.get_or_init(|| std::env::var_os("OLDWOLF_DESCRIPTOR_CENSUS").is_some()) {
        return;
    }
    static SHAPES: Mutex<BTreeSet<[u32; 8]>> = Mutex::new(BTreeSet::new());
    let (format, dimension) = if desc.is_null() {
        (0, 0)
    } else {
        unsafe { (desc.read_unaligned(), desc.add(1).read_unaligned()) }
    };
    let [resource_dim, resource_format, layout, flags, samples] = resource.map_or([0; 5], |r| {
        [r.dimension, r.format, r.layout, r.flags, r.sample_count]
    });
    let shape = [
        slot,
        resource_dim,
        resource_format,
        layout,
        flags,
        samples,
        format,
        dimension,
    ];
    if SHAPES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(shape)
    {
        println!(
            "oldwolf boot descriptor | slot={slot} dimension={resource_dim} format={resource_format} layout={layout:#x} flags={flags:#x} samples={samples} view-format={format} view-dimension={dimension}"
        );
    }
}

fn address(value: u32, mirror_clamp: bool) -> Result<vk::SamplerAddressMode> {
    use vk::SamplerAddressMode as M;
    Ok(match value {
        1 => M::REPEAT,
        2 => M::MIRRORED_REPEAT,
        3 => M::CLAMP_TO_EDGE,
        4 => M::CLAMP_TO_BORDER,
        5 if mirror_clamp => M::MIRROR_CLAMP_TO_EDGE,
        _ => anyhow::bail!("unsupported sampler address mode {value}"),
    })
}

fn sampler_info(device: &Device, words: &[u32; 13]) -> Result<(vk::SamplerCreateInfo<'static>, Option<vk::SamplerReductionMode>)> {
    let filter = words[0];
    let min = if filter & 0x10 == 0 {
        vk::Filter::NEAREST
    } else {
        vk::Filter::LINEAR
    };
    let mag = if filter & 0x4 == 0 {
        vk::Filter::NEAREST
    } else {
        vk::Filter::LINEAR
    };
    let mip = if filter & 0x1 == 0 {
        vk::SamplerMipmapMode::NEAREST
    } else {
        vk::SamplerMipmapMode::LINEAR
    };
    let reduction = filter & 0x180;
    let compare_mode = u32::from(reduction == 0x80);
    let minmax = match reduction {
        0x100 => Some(vk::SamplerReductionMode::MIN),
        0x180 => Some(vk::SamplerReductionMode::MAX),
        _ => None,
    };
    ensure!(minmax.is_none() || device.gpu.filter_minmax, "minimum or maximum sampler reduction unsupported");
    let compare = vk::CompareOp::from_raw(words[6].saturating_sub(1) as i32);
    ensure!(
        compare_mode == 0 || (1..=8).contains(&words[6]),
        "invalid sampler comparison"
    );
    let mc = device.gpu.mirror_clamp;
    let modes = [address(words[1], mc)?, address(words[2], mc)?, address(words[3], mc)?];
    let border = if modes.contains(&vk::SamplerAddressMode::CLAMP_TO_BORDER) {
        match <[u32; 4]>::try_from(&words[7..11])
            .unwrap()
            .map(f32::from_bits)
        {
            [0.0, 0.0, 0.0, 0.0] => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
            [0.0, 0.0, 0.0, 1.0] => vk::BorderColor::FLOAT_OPAQUE_BLACK,
            [1.0, 1.0, 1.0, 1.0] => vk::BorderColor::FLOAT_OPAQUE_WHITE,
            _ => anyhow::bail!("custom sampler border color pending"),
        }
    } else {
        vk::BorderColor::FLOAT_TRANSPARENT_BLACK
    };
    let anisotropic = filter & 0x40 != 0;
    ensure!(
        !anisotropic || device.gpu.sampler_anisotropy,
        "anisotropic sampling is unsupported"
    );
    let max_anisotropy = (words[5] as f32)
        .max(1.0)
        .min(device.gpu.properties.limits.max_sampler_anisotropy);
    let min_lod = f32::from_bits(words[11]);
    let max_lod = f32::from_bits(words[12]);
    let bias = f32::from_bits(words[4]);
    ensure!(
        min_lod.is_finite() && max_lod >= min_lod && bias.is_finite(),
        "invalid sampler LOD"
    );
    let info = vk::SamplerCreateInfo::default()
            .mag_filter(mag)
            .min_filter(min)
            .mipmap_mode(mip)
            .address_mode_u(modes[0])
            .address_mode_v(modes[1])
            .address_mode_w(modes[2])
            .mip_lod_bias(bias.clamp(
                -device.gpu.properties.limits.max_sampler_lod_bias,
                device.gpu.properties.limits.max_sampler_lod_bias,
            ))
            .anisotropy_enable(anisotropic)
            .max_anisotropy(max_anisotropy)
            .compare_enable(compare_mode != 0)
            .compare_op(compare)
            .min_lod(min_lod)
            .max_lod(max_lod)
            .border_color(border);
    Ok((info, minmax))
}

pub(super) fn capture_sampler_info(device: &Device, words: &[u32; 13]) -> Option<[u32; 11]> {
    let (i, reduction) = sampler_info(device, words).ok()?;
    (i.compare_enable == 0 && reduction.is_none()).then_some([
        i.mag_filter.as_raw() as u32, i.min_filter.as_raw() as u32, i.mipmap_mode.as_raw() as u32,
        i.address_mode_u.as_raw() as u32, i.address_mode_v.as_raw() as u32, i.address_mode_w.as_raw() as u32,
        i.mip_lod_bias.to_bits(), i.min_lod.to_bits(), i.max_lod.to_bits(),
        if i.anisotropy_enable != 0 { i.max_anisotropy.to_bits() } else { 0 }, i.border_color.as_raw() as u32,
    ])
}

pub(super) fn sampler(device: &Device, words: &[u32; 13]) -> Result<Sampler> {
    let (mut info, minmax) = sampler_info(device, words)?;
    let mut reduce = vk::SamplerReductionModeCreateInfo::default().reduction_mode(minmax.unwrap_or_default());
    let handle = unsafe {
        if minmax.is_some() {
            info = info.push_next(&mut reduce);
        }
        device.gpu.device.create_sampler(&info, None)
    }
    .context("create Vulkan sampler")?;
    Ok(Sampler {
        gpu: device.gpu.clone(),
        handle,
    })
}

pub(super) unsafe extern "system" fn create_sampler(this: This, desc: *const [u32; 13], at: u64) {
    let device = unsafe { &*this.cast::<Device>() };
    let result = (|| -> Result<()> {
        let desc = unsafe { desc.as_ref() }.context("null sampler descriptor")?;
        let native = {
            let mut samplers = device.authored.samplers.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(cached) = samplers.get(desc).and_then(Weak::upgrade) {
                cached
            } else {
                let native = Arc::new(sampler(device, desc)?);
                samplers.insert(*desc, Arc::downgrade(&native));
                native
            }
        };
        write(device, at, 1, Slot::Sampler(native))
    })();
    report("CreateSampler", result);
}

/// Prints each different sharpness the title asks for once: its bias, the second
/// bias (which we do not apply), most samples, their bias and the faster-level part.
fn note_sampler(words: [u32; 5]) {
    static SEEN: std::sync::Mutex<Vec<[u32; 5]>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() < 48 && !seen.contains(&words) {
        seen.push(words);
        let f = f32::from_bits;
        println!(
            "oldwolf sampler | bias={} second={} aniso={} aniso_bias={} perf_mip={}",
            f(words[0]), f(words[1]), words[2], f(words[3]), words[4]
        );
    }
}

/// Both level biases of a console sampler as the one Vulkan has (bits of f32).
fn level_bias(first: u32, second: u32, both: bool) -> u32 {
    let sum = f32::from_bits(first) + f32::from_bits(second);
    if both && sum.is_finite() { sum.to_bits() } else { first }
}

#[test]
fn both_level_biases_of_a_console_sampler_count() {
    let bias = |first: f32, second: f32, both| f32::from_bits(level_bias(first.to_bits(), second.to_bits(), both));
    // What the title gives at two thirds of the size.
    assert_eq!(bias(0.0, -1.5849624, true), -1.5849624);
    assert_eq!(bias(0.5, -1.5, true), -1.0);
    assert_eq!(bias(0.5, -1.5, false), 0.5);
    assert_eq!(bias(0.5, 0.0, true), 0.5);
    // Rubbish in the second does not take the sampler away.
    assert_eq!(bias(0.5, f32::NAN, true), 0.5);
    assert_eq!(bias(0.5, f32::INFINITY, true), 0.5);
}

pub(super) unsafe extern "system" fn create_sampler_x(this: This, desc: *const u32, at: u64) {
    let result = (|| -> Result<[u32; 13]> {
        ensure!(!desc.is_null(), "null console sampler");
        let word = |index| unsafe { desc.add(index).read_unaligned() };
        let (mag, min, mip, mode) = (word(1), word(2), word(3), word(5));
        ensure!(
            mag <= 3 && min <= 3 && mip <= 2 && mode == 0,
            "unsupported console sampler reduction or filter"
        );
        let aniso = mag >= 2 || min >= 2;
        note_sampler([word(11), word(12), word(13), word(14), word(21)]);
        let filter = if aniso {
            0x55
        } else {
            (min & 1) << 4 | (mag & 1) << 2 | u32::from(mip == 2)
        };
        let compare = word(16);
        let compare_filter = if (2..=7).contains(&compare) { 0x80 } else { 0 };
        let (min_lod, max_lod) = (word(9), word(10));
        Ok([
            filter | compare_filter,
            word(6),
            word(7),
            word(8),
            level_bias(word(11), word(12), crate::live::on(crate::live::Id::SecondMipBias)),
            if aniso { word(13).clamp(1, 16) } else { 1 },
            compare,
            word(17),
            word(18),
            word(19),
            word(20),
            min_lod,
            if mip == 0 { min_lod } else { max_lod },
        ])
    })();
    match result {
        Ok(words) => unsafe { create_sampler(this, &words, at) },
        Err(error) => eprintln!("oldwolf CreateSamplerX failed | {error:#}"),
    }
}

unsafe fn ranges(
    accepts: impl Fn(u64, u32, u32) -> bool,
    kind: u32,
    count: u32,
    starts: *const u64,
    sizes: *const u32,
) -> Result<smallvec::SmallVec<[u64; 16]>> {
    let stride = stride(kind).context("unknown descriptor heap type")?;
    ensure!(count == 0 || !starts.is_null(), "null descriptor range");
    let mut handles = smallvec::SmallVec::new();
    for i in 0..count as usize {
        let start = unsafe { starts.add(i).read() };
        let amount = if sizes.is_null() {
            1
        } else {
            unsafe { sizes.add(i).read() }
        };
        ensure!(
            accepts(start, amount, kind),
            "descriptor range outside a registered heap"
        );
        handles.extend((0..u64::from(amount)).map(|index| start + index * stride));
    }
    Ok(handles)
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "system" fn copy_ranges(
    this: This,
    dst_count: u32,
    dst: *const u64,
    dst_sizes: *const u32,
    src_count: u32,
    src: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let device = unsafe { &*this.cast::<Device>() };
    let result = (|| -> Result<()> {
        if kind < 2 && authored::lazy() {
            let accepts = |at, count, kind| device.authored.accepts(at, count, kind);
            let to = unsafe { ranges(accepts, kind, dst_count, dst, dst_sizes)? };
            let from = unsafe { ranges(accepts, kind, src_count, src, src_sizes)? };
            ensure!(to.len() == from.len(), "source and destination descriptor counts differ");
            return device.authored.copy(kind, to.into_iter().zip(from));
        }
        let _descriptor_gate = device.descriptor_mutation();
        let mut tables = device.views.lock().unwrap_or_else(|e| e.into_inner());
        let to = unsafe { ranges(|at, count, kind| tables.accepts(at, count, kind), kind, dst_count, dst, dst_sizes)? };
        let from = unsafe { ranges(|at, count, kind| tables.accepts(at, count, kind), kind, src_count, src, src_sizes)? };
        ensure!(
            to.len() == from.len(),
            "source and destination descriptor counts differ"
        );
        if matches!(kind, 2 | 3) {
            let mut attachments = device.rtvs.lock().unwrap_or_else(|e| e.into_inner());
            let stored: Vec<_> = from
                .iter()
                .map(|handle| attachments.get(handle).and_then(Clone::clone))
                .collect();
            for (handle, value) in to.into_iter().zip(stored) {
                attachments.insert(handle, value);
                super::graphics::targets::written(handle);
            }
        } else {
            if super::bindless::handle_stale_records() {
                for &handle in &from {
                    tables.sync(device, handle);
                }
            }
            let stored: Vec<_> = from
                .iter()
                .map(|handle| tables.slot_of(*handle))
                .collect();
            for (handle, value) in to.into_iter().zip(stored) {
                tables.put(device, handle, value);
            }
            tables.flush();
        }
        Ok(())
    })();
    report("CopyDescriptors", result);
}

pub(super) unsafe extern "system" fn copy_simple(
    this: This,
    count: u32,
    dst: u64,
    src: u64,
    kind: u32,
) {
    if kind < 2 && authored::lazy() {
        let device = unsafe { &*this.cast::<Device>() };
        let result = (|| -> Result<()> {
            let stride = stride(kind).context("unknown descriptor heap type")?;
            ensure!(
                device.authored.accepts(dst, count, kind) && device.authored.accepts(src, count, kind),
                "descriptor range outside a registered heap"
            );
            device.authored.copy(
                kind,
                (0..u64::from(count)).map(|i| (dst + i * stride, src + i * stride)),
            )
        })();
        report("CopyDescriptorsSimple", result);
        return;
    }
    unsafe { copy_ranges(this, 1, &dst, &count, 1, &src, &count, kind) };
}

pub(super) unsafe fn verify(
    device: &Device,
    image: &Resource,
    views: u64,
    samplers: u64,
) -> Result<()> {
    let this = (device as *const Device).cast_mut().cast();
    let image = (image as *const Resource).cast_mut().cast();
    type Constant = unsafe extern "system" fn(This, *const [u32; 4], u64);
    type View = unsafe extern "system" fn(This, This, *const [u32; 10], u64);
    type Sampler = unsafe extern "system" fn(This, *const [u32; 13], u64);
    type Copy = unsafe extern "system" fn(This, u32, u64, u64, u32);
    let constant: Constant = unsafe { super::abi_method(this, 17) };
    let view: View = unsafe { super::abi_method(this, 18) };
    let make_sampler: Sampler = unsafe { super::abi_method(this, 22) };
    let copy: Copy = unsafe { super::abi_method(this, 24) };
    unsafe {
        constant(this, &[512, 1, 256, 0], views);
        view(this, image, ptr::null(), views + 32);
        copy(this, 2, views + 64, views, 0);
        let description = [0x15, 3, 3, 3, 0, 1, 1, 0, 0, 0, 0, 0, 10f32.to_bits()];
        make_sampler(this, &description, samplers);
        make_sampler(this, &description, samplers + 16);
    }
    let tables = device.views.lock().unwrap_or_else(|e| e.into_inner());
    let Some(Slot::Constant { address, size }) = tables.slot_of(views + 64) else {
        anyhow::bail!("constant buffer descriptor failed to copy");
    };
    ensure!(
        address == (1 << 32) + 512 && size == 256,
        "constant buffer descriptor fields differ"
    );
    let get_image = |handle| match tables.slot_of(handle) {
        Some(Slot::Image(view)) => Some(view.handle()),
        _ => None,
    };
    let get_sampler = |handle| match tables.slot_of(handle) {
        Some(Slot::Sampler(sampler)) => Some(sampler.handle),
        _ => None,
    };
    ensure!(
        get_image(views + 32).is_some() && get_image(views + 32) == get_image(views + 96),
        "copied image view did not retain native handle"
    );
    ensure!(
        get_sampler(samplers).is_some() && get_sampler(samplers) == get_sampler(samplers + 16),
        "identical samplers did not share the native object"
    );
    println!(
        "oldwolf descriptors verified | image handle reused by copy and identical samplers share a handle"
    );
    Ok(())
}

pub(super) unsafe fn verify_volume_uav(
    device: &Device,
    resource: &Resource,
    slot: u64,
) -> Result<()> {
    type Uav = unsafe extern "system" fn(This, This, This, *const [u32; 10], u64);
    let raw = (device as *const Device).cast_mut().cast();
    let resource = (resource as *const Resource).cast_mut().cast();
    let uav: Uav = unsafe { super::abi_method(raw, 19) };
    // A typed Texture3D UAV covering every depth slice of mip 0.
    let desc = [10, 8, 0, 0, u32::MAX, 0, 0, 0, 0, 0];
    unsafe { uav(raw, resource, ptr::null_mut(), &desc, slot) };
    let tables = device.views.lock().unwrap_or_else(|e| e.into_inner());
    ensure!(
        matches!(tables.slot_of(slot), Some(Slot::Image(view)) if view.handle() != vk::ImageView::null()),
        "Vulkan LUT storage image view was not authored"
    );
    Ok(())
}

pub(super) unsafe fn verify_boot(
    device: &Device,
    buffer: &Resource,
    depth: &Resource,
    base: u64,
) -> Result<()> {
    type Srv = unsafe extern "system" fn(This, This, *const [u32; 10], u64);
    type Uav = unsafe extern "system" fn(This, This, This, *const [u32; 10], u64);
    let this = (device as *const Device).cast_mut().cast();
    let raw = (buffer as *const Resource).cast_mut().cast();
    let dep = (depth as *const Resource).cast_mut().cast();
    unsafe {
        let srv: Srv = super::abi_method(this, 18);
        let uav: Uav = super::abi_method(this, 19);
        uav(
            this,
            raw,
            ptr::null_mut(),
            &[39, 1, 16, 0, 64, 0, 0, 0, 1, 0],
            base,
        );
        uav(
            this,
            raw,
            raw,
            &[0, 1, 3, 0, 4, 16, 4096, 0, 0, 0],
            base + 32,
        );
        srv(this, raw, &[42, 1, 5768, 0, 4, 0, 8, 0, 0, 0], base + 64);
        let tables = device.views.lock().unwrap_or_else(|e| e.into_inner());
        let get = |handle| match tables.view(handle) {
            Some(Slot::Buffer(view)) => Ok(view),
            _ => anyhow::bail!("missing typed shader buffer descriptor"),
        };
        let raw_uav = get(base)?;
        let structured = get(base + 32)?;
        let typed = get(base + 64)?;
        let view = raw_uav.data.resolve()?;
        ensure!(
            raw_uav.writable
                && raw_uav.format == 39
                && view.offset == 64
                && view.size == 256
                && raw_uav.counter.is_none(),
            "raw UAV byte range mismatch"
        );
        let count = structured
            .counter
            .as_ref()
            .context("missing native UAV counter range")?
            .resolve()?;
        ensure!(
            structured.writable
                && structured.stride == 16
                && structured.data.resolve()?.offset == 48
                && count.offset == 4096
                && count.size == 4,
            "structured UAV range or counter mismatch"
        );
        ensure!(
            !typed.writable && typed.format == 42 && typed.data.resolve()?.offset == 16,
            "typed SRV byte range mismatch"
        );
        drop(tables);
        srv(this, dep, &[21, 4, 5768, 0, 0, 1, 0, 0, 0, 0], base);
        srv(this, dep, &[22, 4, 5768, 0, 0, 1, 1, 0, 0, 0], base + 32);
        let tables = device.views.lock().unwrap_or_else(|e| e.into_inner());
        let (Some(Slot::Image(d)), Some(Slot::Image(s))) =
            (tables.view(base), tables.view(base + 32))
        else {
            anyhow::bail!("missing depth or stencil sampling view");
        };
        ensure!(
            s.handle() != d.handle(),
            "depth and stencil plane views share a Vulkan handle"
        );
    }
    println!(
        "oldwolf boot views verified | depth/stencil planes and typed, raw and counter buffer ranges"
    );
    Ok(())
}

/// `OLDWOLF_PIC_DESC_WORD1=1` (default off): populate a non-zero GFX10
/// `SQ_IMG_RSRC_WORD1.DATA_FORMAT` bit (`1 << 20`) in `View::descriptor_words()`
/// so valid views whose `(width - 1) & 3 == 0` (`width = 1, 5, 9, ..., 65, 129,
/// 257, 513`) never produce `d1 == 0`, which console `GetDimensions()` treats
/// as a null descriptor returning `(0, 0)`.
fn pic_desc_word1() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("OLDWOLF_PIC_DESC_WORD1").is_some_and(|v| v == "1");
        if on {
            eprintln!("oldwolf pic desc_word1 | enabled=1 (word1 DATA_FORMAT bit20 set on live textures)");
        }
        on
    })
}

pub(super) fn encode_descriptor_words(
    width: u32,
    height: u32,
    layers_or_depth: u32,
    levels: u32,
    kind: vk::ImageViewType,
    nonzero_format: bool,
) -> [u32; 4] {
    let w = width.saturating_sub(1);
    let h = height.saturating_sub(1);
    let dep = layers_or_depth.saturating_sub(1);
    let last = levels.saturating_sub(1);
    let ty: u32 = match kind {
        vk::ImageViewType::TYPE_1D => 8,
        vk::ImageViewType::TYPE_2D => 9,
        vk::ImageViewType::TYPE_3D => 10,
        vk::ImageViewType::CUBE => 11,
        vk::ImageViewType::TYPE_1D_ARRAY => 12,
        vk::ImageViewType::TYPE_2D_ARRAY | vk::ImageViewType::CUBE_ARRAY => 13,
        _ => 9,
    };
    let fmt_bits = if nonzero_format { 1u32 << 20 } else { 0 };
    let d1 = fmt_bits | ((w & 0x3) << 30);
    let d2 = ((w >> 2) & 0x3FFF) | ((h & 0x3FFF) << 14);
    let d3 = 0xFAC | (ty << 28) | ((last & 0xF) << 16);
    let d4 = dep & 0x1FFF;
    [d1, d2, d3, d4]
}

#[cfg(test)]
mod pic_desc_word1_tests {
    use super::*;

    /// Exact console GFX10 `GetDimensions` decode emitted by DXC
    /// (e.g. `0ede121887068a6d` / `e76fe40f0f5d8729` / `26d7e8659b72ccf0`).
    fn decode_console_get_dimensions([d1, d2, d3, _d4]: [u32; 4]) -> (u32, u32) {
        let w_lo = (d1 >> 30) & 0x3;
        let w_hi = d2 & 0x3FFF;
        let base_mip = (d3 >> 12) & 0xF;
        let width_raw = ((w_hi << 2) + (w_lo + 1)) >> base_mip;
        let height_raw = (((d2 >> 14) & 0x3FFF) + 1) >> base_mip;
        if d1 == 0 {
            (0, 0)
        } else {
            (width_raw.max(1), height_raw.max(1))
        }
    }

    #[test]
    fn descriptor_word1_preserves_width_mod_4_eq_1_and_null() {
        // Null descriptor remains [0, 0, 0, 0] -> (0, 0).
        assert_eq!(decode_console_get_dimensions([0, 0, 0, 0]), (0, 0));

        // Legacy encoding (nonzero_format = false) breaks every width % 4 == 1.
        for &(w, h) in &[(1, 1), (5, 2), (9, 5), (65, 65), (129, 129), (257, 1), (513, 513)] {
            let legacy = encode_descriptor_words(w, h, 1, 1, vk::ImageViewType::TYPE_2D, false);
            assert_eq!(legacy[0], 0, "legacy d1 unexpectedly nonzero for {w}x{h}");
            assert_eq!(decode_console_get_dimensions(legacy), (0, 0));

            let fixed = encode_descriptor_words(w, h, 1, 1, vk::ImageViewType::TYPE_2D, true);
            assert_ne!(fixed[0], 0, "fixed d1 must be nonzero for {w}x{h}");
            assert_eq!(decode_console_get_dimensions(fixed), (w, h));
        }

        // All other widths decode identically with both legacy and fixed encodings.
        for &(w, h) in &[(2, 1), (3, 3), (4, 4), (160, 90), (1280, 720), (4096, 1)] {
            let legacy = encode_descriptor_words(w, h, 1, 1, vk::ImageViewType::TYPE_2D, false);
            let fixed = encode_descriptor_words(w, h, 1, 1, vk::ImageViewType::TYPE_2D, true);
            assert_eq!(decode_console_get_dimensions(legacy), (w, h));
            assert_eq!(decode_console_get_dimensions(fixed), (w, h));
            assert_eq!(fixed[0] >> 30, legacy[0] >> 30);
            assert_eq!(fixed[1..], legacy[1..]);
        }
    }

    /// What the card gives for the stencil plane, by the title's view and by ours.
    /// `cargo test ... stencil_plane_is_green -- --ignored --nocapture`
    #[test]
    #[ignore = "GPU"]
    fn stencil_plane_is_green() -> Result<()> {
        use crate::memory::{Buffer, Placement};
        use vk::{AccessFlags2 as Access, PipelineStageFlags2 as Stage};
        const READ: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_stencil_read.spv"));
        let gpu = crate::gpu::Gpu::open()?;
        let d = &gpu.device;
        let side = 8;
        let extent = vk::Extent3D { width: side, height: side, depth: 1 };
        for format in [20, 118] {
            let image = crate::image::Image::new(&gpu, format, vk::ImageType::TYPE_2D, extent, 1, 1, 2)?;
            let out = Buffer::new(&gpu, 64, Placement::Mapped)?;
            // SAFETY: test-owned objects that live as long as the process, each
            // submission waited on.
            unsafe {
                let view = |aspect, components| {
                    d.create_image_view(
                        &vk::ImageViewCreateInfo::default()
                            .image(image.image)
                            .view_type(vk::ImageViewType::TYPE_2D)
                            .format(image.format)
                            .components(components)
                            .subresource_range(image.range(aspect)),
                        None,
                    )
                };
                let plain = vk::ComponentMapping::default();
                let target = view(image.aspect, plain)?;
                let bindings = [
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(0)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE),
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(1)
                        .descriptor_type(vk::DescriptorType::SAMPLER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE),
                ];
                let sets = [d.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )?];
                let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(8)];
                let layout = d.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&push),
                    None,
                )?;
                let words = ash::util::read_spv(&mut std::io::Cursor::new(READ))?;
                let module = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?;
                let info = vk::ComputePipelineCreateInfo::default().layout(layout).stage(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::COMPUTE)
                        .module(module)
                        .name(c"read"),
                );
                let pipeline =
                    d.create_compute_pipelines(vk::PipelineCache::null(), &[info], None).map_err(|(_, e)| e)?[0];
                let sampler = d.create_sampler(&vk::SamplerCreateInfo::default(), None)?;
                let sizes = [
                    vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: 2 },
                    vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLER, descriptor_count: 2 },
                ];
                let descriptors = d.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default().max_sets(2).pool_sizes(&sizes),
                    None,
                )?;
                let pool = d
                    .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)?;
                for (name, components) in [("the title's view", plain), ("ours", stencil_channels(plain))] {
                    let set = d.allocate_descriptor_sets(
                        &vk::DescriptorSetAllocateInfo::default().descriptor_pool(descriptors).set_layouts(&sets),
                    )?[0];
                    let images = [vk::DescriptorImageInfo::default()
                        .image_view(view(vk::ImageAspectFlags::STENCIL, components)?)
                        .image_layout(vk::ImageLayout::GENERAL)];
                    let samplers = [vk::DescriptorImageInfo::default().sampler(sampler)];
                    d.update_descriptor_sets(
                        &[
                            vk::WriteDescriptorSet::default()
                                .dst_set(set)
                                .dst_binding(0)
                                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                                .image_info(&images),
                            vk::WriteDescriptorSet::default()
                                .dst_set(set)
                                .dst_binding(1)
                                .descriptor_type(vk::DescriptorType::SAMPLER)
                                .image_info(&samplers),
                        ],
                        &[],
                    );
                    let cmd = d.allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1),
                    )?[0];
                    d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
                    let tests = Stage::EARLY_FRAGMENT_TESTS | Stage::LATE_FRAGMENT_TESTS;
                    let writes = Access::DEPTH_STENCIL_ATTACHMENT_READ | Access::DEPTH_STENCIL_ATTACHMENT_WRITE;
                    let start = [image.barrier(tests, writes, false)];
                    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&start));
                    // 0x11 everywhere, then 0x53 from (4, 4) on.
                    for (at, stencil) in [(0, 0x11), (4, 0x53)] {
                        let to = vk::RenderingAttachmentInfo::default()
                            .image_view(target)
                            .image_layout(vk::ImageLayout::GENERAL)
                            .load_op(vk::AttachmentLoadOp::CLEAR)
                            .store_op(vk::AttachmentStoreOp::STORE)
                            .clear_value(vk::ClearValue {
                                depth_stencil: vk::ClearDepthStencilValue { depth: 0.5, stencil },
                            });
                        let area = vk::Rect2D {
                            offset: vk::Offset2D { x: at, y: at },
                            extent: vk::Extent2D { width: side - at as u32, height: side - at as u32 },
                        };
                        d.cmd_begin_rendering(
                            cmd,
                            &vk::RenderingInfo::default()
                                .layer_count(1)
                                .render_area(area)
                                .depth_attachment(&to)
                                .stencil_attachment(&to),
                        );
                        d.cmd_end_rendering(cmd);
                        let next = [image.barrier(tests, writes, true)];
                        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&next));
                    }
                    let read = [image.barrier(Stage::COMPUTE_SHADER, Access::SHADER_SAMPLED_READ, true)];
                    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&read));
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                    d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
                    d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, &out.address.to_le_bytes());
                    d.cmd_dispatch(cmd, 1, 1, 1);
                    let done = [vk::MemoryBarrier2::default()
                        .src_stage_mask(Stage::COMPUTE_SHADER)
                        .src_access_mask(Access::SHADER_STORAGE_WRITE)
                        .dst_stage_mask(Stage::HOST)
                        .dst_access_mask(Access::HOST_READ)];
                    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&done));
                    d.end_command_buffer(cmd)?;
                    let cmds = [cmd];
                    let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
                    d.queue_submit(gpu.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], fence)?;
                    d.wait_for_fences(&[fence], true, 5_000_000_000)?;
                    let got = out.mapping().unwrap().cast::<[[u32; 4]; 4]>().as_ptr().read_volatile();
                    let [one, inside, corner, red] = got;
                    eprintln!("format {format} {name}: load {one:x?} green {inside:x?} corner {corner:x?} red {red:x?}");
                    if name == "ours" {
                        assert_eq!(one, [0, 0x53, 0, one[3]]);
                        assert_eq!(inside, [0x53; 4]);
                        assert_eq!(red, [0; 4]);
                    }
                }
            }
        }
        Ok(())
    }
}
