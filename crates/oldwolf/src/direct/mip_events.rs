// Event-driven mip streaming backend, ported from Mandy
// (https://github.com/MandyFR/mandy, commit 138bd8c),
// `crates/leonida-gpu/src/mips.rs` & `crates/leonida-gpu/src/texevents.rs`.
// Author: Mandy <mandy@noreply.getmandy.ch> and contributors (adapted for Oldwolf's Vulkan runtime).
// License: GPL-3.0-or-later.

//! Streamed mip levels held on the card only, under handles (`OLDWOLF_MIP_EVENTS`).
//!
//! The title's mip streaming functions are replaced whole (`crate::title::mips`)
//! and ask this module for a handle where they asked the pager for a memory
//! range. DirectStorage writes the read bytes directly into a transient buffer
//! of this module (`victory_hle::mip_events`), bypassing page watching and
//! sparse page binding. When every byte of a buffer has landed, it is detiled
//! on the worker thread into a mapped Vulkan staging buffer and queued as a
//! `vkCmdCopyBufferToImage` (plus `vkCmdCopyImage` for kept levels on in-place
//! growth/shrink).
//!
//! Visibility / `hold` invariant:
//! - A new `Hosted` Vulkan image is NEVER installed into bindless slots until
//!   its upload/copy batch has retired on the GPU (`retire.rs::finish` ->
//!   [`through`]).
//! - When a descriptor slot switches to a new mip-handle `View` whose image has
//!   not retired yet, `descriptors::hold::take_over` keeps the previous
//!   GPU-finished `OwnedImageView` standing in until [`through`] atomically
//!   rebinds the slot and retires the stand-in behind the GPU.
//!
//! Modes (`OLDWOLF_MIP_EVENTS`):
//! - `0` (default): disabled, legacy path untouched.
//! - `1`: Stage 1 — streaming mips only (`Kind::Whole`, `Kind::InPlace`), no kept cache.
//! - `2`: Stage 2 — streaming mips + kept-texture cache with small MiB cap.
//! - `3`: Stage 3 — streaming mips + kept cache + loaded textures (`tex_init_loaded_q`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock, RwLock, Weak};
use std::time::Instant;

use anyhow::Result;
use ash::vk;
use victory_formats::texture::{Dimension, Layout};

use crate::com::{Ref, This};
use crate::gpu::Gpu;
use crate::image::Image;
use crate::memory::{Buffer as VkBuffer, Placement};

use super::descriptors::{OwnedImageView, View, ViewSpec};
use super::{Device, ResourceDesc, placed};

// ---------------------------------------------------------------------------
// Startup switch & DirectStorage bridge

/// Requested `OLDWOLF_MIP_EVENTS` mode (`0|1|2|3`, default `0`).
pub(crate) fn asked_mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        std::env::var("OLDWOLF_MIP_EVENTS")
            .ok()
            .and_then(|v| v.trim().parse::<u8>().ok())
            .filter(|&m| m <= 3)
            .unwrap_or(0)
    })
}

static ACTIVE_MODE: AtomicU8 = AtomicU8::new(0);

/// Active mode (`0` when disabled or if hook installation refused).
#[inline]
pub(crate) fn active_mode() -> u8 {
    ACTIVE_MODE.load(Ordering::Acquire)
}

/// Whether mip-event streaming is active (`OLDWOLF_MIP_EVENTS=1|2|3` and all hooks installed).
#[inline]
pub(crate) fn is_active() -> bool {
    ACTIVE_MODE.load(Ordering::Relaxed) != 0
}

/// Activates mip-event streaming at `mode` (`1..=3`) and connects the
/// `victory-hle` DirectStorage bridge.
pub(crate) fn activate(mode: u8) {
    if mode == 0 {
        return;
    }
    ACTIVE_MODE.store(mode, Ordering::Release);
    victory_hle::mip_events::install(&DSTORAGE_HOOKS);
}

struct DstorageHooks;

static DSTORAGE_HOOKS: DstorageHooks = DstorageHooks;

impl victory_hle::mip_events::MipDstorageHooks for DstorageHooks {
    fn destination(&self, at: usize, len: usize) -> victory_hle::mip_events::Destination {
        match destination(at, len) {
            Destination::Title => victory_hle::mip_events::Destination::Title,
            Destination::Buffer(hold) => {
                victory_hle::mip_events::Destination::Buffer(Box::new(HoldBox(Mutex::new(Some(hold)))))
            }
            Destination::Refused => victory_hle::mip_events::Destination::Refused,
        }
    }

    fn landed(&self, hold: Box<dyn victory_hle::mip_events::MipHold>, ok: bool) {
        hold.finish(ok);
    }
}

struct HoldBox(Mutex<Option<Hold>>);

impl victory_hle::mip_events::MipHold for HoldBox {
    fn brought(&self, n: usize) {
        if let Some(hold) = self.0.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            hold.brought(n);
        }
    }

    fn finish(&self, ok: bool) {
        if let Some(hold) = self.0.lock().unwrap_or_else(|e| e.into_inner()).take() {
            landed(Destination::Buffer(hold), ok);
        }
    }
}

// ---------------------------------------------------------------------------
// Live Device & Gpu registry

static LIVE_DEVICE: RwLock<Option<usize>> = RwLock::new(None);
static LIVE_GPU: RwLock<Option<Weak<Gpu>>> = RwLock::new(None);

pub(super) fn register_device(device: &Device) {
    let ptr = std::ptr::from_ref(device).addr();
    *LIVE_DEVICE.write().unwrap_or_else(|e| e.into_inner()) = Some(ptr);
    *LIVE_GPU.write().unwrap_or_else(|e| e.into_inner()) = Some(Arc::downgrade(&device.gpu));
}

pub(super) fn unregister_device(device: &Device) {
    let ptr = std::ptr::from_ref(device).addr();
    let mut guard = LIVE_DEVICE.write().unwrap_or_else(|e| e.into_inner());
    if *guard == Some(ptr) {
        *guard = None;
        *LIVE_GPU.write().unwrap_or_else(|e| e.into_inner()) = None;
        drop(guard);
        shutdown_gpu_state();
    }
}

#[cfg(test)]
pub(super) fn set_test_gpu(gpu: Option<Weak<Gpu>>) {
    *LIVE_GPU.write().unwrap_or_else(|e| e.into_inner()) = gpu;
}

fn live_gpu() -> Option<Arc<Gpu>> {
    LIVE_GPU
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(Weak::upgrade)
}

fn live_device() -> Option<Ref<Device>> {
    let guard = LIVE_DEVICE.read().unwrap_or_else(|e| e.into_inner());
    let ptr = (*guard)?;
    // SAFETY: `LIVE_DEVICE` is cleared in `Device::drop`, and `try_borrow_raw`
    // atomically refuses to increment a zero reference count.
    unsafe { Ref::<Device>::try_borrow_raw(ptr as This) }
}

/// Releases all Vulkan resources held by this module when the `Device` drops.
fn shutdown_gpu_state() {
    {
        let mut ops = OPS.lock().unwrap_or_else(|e| e.into_inner());
        ops.clear();
        OPS_COUNT.store(0, Ordering::Release);
    }
    HANDLE_VIEWS.lock().unwrap_or_else(|e| e.into_inner()).clear();
    UPLOAD_POOL.lock().unwrap_or_else(|e| e.into_inner()).clear();
    if let Some(m) = MIPS.write().unwrap_or_else(|e| e.into_inner()).as_mut() {
        m.slots.clear();
        m.free.clear();
        m.buffers.clear();
        m.store.clear();
        BUFFERS.store(0, Ordering::Relaxed);
        KEPT_BYTES_NOW.store(0, Ordering::Relaxed);
    }
}

// ---------------------------------------------------------------------------
// Handle encoding & public title-facing types (Mandy verbatim)

/// The bit every handle has set and no address has.
pub(crate) const HANDLE: u64 = 1 << 62;

/// Whether `value`, read where the title keeps a texture's memory, is a handle.
pub(crate) const fn is_handle(value: u64) -> bool {
    value & HANDLE != 0
}

const INDEX_BITS: u32 = 24;
const GENERATION_BITS: u32 = 16;
const RECORD_BITS: u32 = INDEX_BITS + GENERATION_BITS;
const RECORD_MASK: u64 = (1 << RECORD_BITS) - 1;

fn handle_of(index: u32, generation: u16) -> u64 {
    HANDLE | u64::from(generation) << INDEX_BITS | u64::from(index)
}

fn parts(value: u64) -> Option<(u32, u16)> {
    if !is_handle(value) || value & !(HANDLE | RECORD_MASK) != 0 {
        return None;
    }
    Some(((value & ((1 << INDEX_BITS) - 1)) as u32, (value >> INDEX_BITS) as u16))
}

/// What a handle stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// A level set read whole into a range of its own (the title's fresh
    /// range): the levels from `first` on, laid out from offset 0.
    Whole,
    /// A texture's in-place memory: every level at its place in the full
    /// layout, per slice, of which the levels from `first` on are resident.
    InPlace,
}

/// A mip texture's content but its first level: the hash of its mip file's
/// path (the file record's +36) and the texinfo's index in that file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Content {
    pub path: u32,
    pub index: u32,
}

/// A range the title asks for.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Range {
    pub kind: Kind,
    pub texinfo: usize,
    pub class: u64,
    pub desc: [u32; 14],
    pub first: u32,
    pub size: u64,
    pub cpu_read: bool,
    pub shifted: bool,
    pub content: Option<Content>,
}

/// A loaded texture placed from a streaming arena chunk (Stage 3).
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Loaded {
    pub texture: usize,
    pub desc: [u32; 14],
    pub memory: usize,
    pub size: u64,
    pub row_prefix_len: usize,
}

/// A plain image of a texture's level: tight rows, slices in order.
#[derive(Clone, Debug)]
pub(crate) struct CpuImage {
    pub bytes: Arc<[u8]>,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub row_bytes: u32,
    pub rows: u32,
}

// ---------------------------------------------------------------------------
// Premises & counters

const UNKNOWN: usize = 0;
const STALE: usize = 1;
const OTHER_DESC: usize = 2;
const OUTSIDE: usize = 3;
const UNLANDED: usize = 4;
const PLACE: usize = 5;
const NO_CHANGE: usize = 6;
const OTHER_KIND: usize = 7;
const KEPT_OTHER_DESC: usize = 8;
const KEPT_READ: usize = 9;
const READ_OBJECT: usize = 10;
const NOT_READ: usize = 11;
const LAYOUT: usize = 12;
const MAPPED: usize = 13;
const PREMISE_COUNT: usize = 14;

static PREMISES: [AtomicU64; PREMISE_COUNT] = [const { AtomicU64::new(0) }; PREMISE_COUNT];
static PREMISE_SAID: [AtomicBool; PREMISE_COUNT] = [const { AtomicBool::new(false) }; PREMISE_COUNT];

const PREMISE_NAMES: [&str; PREMISE_COUNT] = [
    "unknown",
    "stale",
    "other_desc",
    "outside",
    "unlanded",
    "place",
    "no_change",
    "other_kind",
    "kept_other_desc",
    "kept_read",
    "read_object",
    "not_read",
    "layout",
    "mapped",
];

fn premise(kind: usize, message: impl FnOnce() -> String) {
    PREMISES[kind].fetch_add(1, Ordering::Relaxed);
    if !PREMISE_SAID[kind].swap(true, Ordering::Relaxed) {
        eprintln!("oldwolf mip events premise [{}] | {}", PREMISE_NAMES[kind], message());
    }
}

pub(super) fn total_premises() -> u64 {
    PREMISES.iter().map(|c| c.load(Ordering::Relaxed)).sum()
}

// Counters reported per frame in `core2::report`.
static HANDED_WHOLE: AtomicU64 = AtomicU64::new(0);
static HANDED_IN_PLACE: AtomicU64 = AtomicU64::new(0);
static GROWN: AtomicU64 = AtomicU64::new(0);
static SHRUNK: AtomicU64 = AtomicU64::new(0);
static RELEASED: AtomicU64 = AtomicU64::new(0);
static READS: AtomicU64 = AtomicU64::new(0);
static READ_BYTES: AtomicU64 = AtomicU64::new(0);
static DETILED_BYTES: AtomicU64 = AtomicU64::new(0);
static NOT_DETILED: AtomicU64 = AtomicU64::new(0);
static NO_UPLOAD: AtomicU64 = AtomicU64::new(0);
static HANDLE_VIEWS_COUNT: AtomicU64 = AtomicU64::new(0);
static HANDLE_VIEWS_DEVICE: AtomicU64 = AtomicU64::new(0);
static OLD_PLACED_VIEWS: AtomicU64 = AtomicU64::new(0);
static UPLOADS: AtomicU64 = AtomicU64::new(0);
static COPIES: AtomicU64 = AtomicU64::new(0);
static SWAPS: AtomicU64 = AtomicU64::new(0);
static HELD_VIEWS: AtomicU64 = AtomicU64::new(0);
static FROM_KEPT: AtomicU64 = AtomicU64::new(0);
static FROM_SHOWN: AtomicU64 = AtomicU64::new(0);
static NOT_FOUND: AtomicU64 = AtomicU64::new(0);
static KEPT_ENTERED: AtomicU64 = AtomicU64::new(0);
static KEPT_EVICTED: AtomicU64 = AtomicU64::new(0);
static KEPT_EVICTED_BYTES: AtomicU64 = AtomicU64::new(0);
static KEPT_BYTES_NOW: AtomicU64 = AtomicU64::new(0);
static KEPT_LIMIT_NOW: AtomicU64 = AtomicU64::new(0);
static READS_SAVED: AtomicU64 = AtomicU64::new(0);
static READ_BYTES_SAVED: AtomicU64 = AtomicU64::new(0);
static ORDER_MIP_NS: AtomicU64 = AtomicU64::new(0);
static REPAIRED: AtomicU64 = AtomicU64::new(0);
static KEPT_COMPLETE: AtomicU64 = AtomicU64::new(0);
static LOADED_HANDED: AtomicU64 = AtomicU64::new(0);
static LOADED_RELEASED: AtomicU64 = AtomicU64::new(0);
static LOADED_OBJECTS: AtomicU64 = AtomicU64::new(0);
static LOADED_CARD_READS: AtomicU64 = AtomicU64::new(0);
static LOADED_UPLOAD_READS: AtomicU64 = AtomicU64::new(0);

pub(super) fn note_old_placed_view() {
    OLD_PLACED_VIEWS.fetch_add(1, Ordering::Relaxed);
}

pub(super) fn note_held_view() {
    HELD_VIEWS.fetch_add(1, Ordering::Relaxed);
}

/// Prints the per-frame mip-events summary line (called from `core2::report`
/// when [`is_active`] is true).
pub(super) fn report(frame: u64, frames: f64, order_ms: f64) {
    if !is_active() {
        return;
    }
    static PREV: Mutex<Option<[u64; 15]>> = Mutex::new(None);
    let now = [
        HANDLE_VIEWS_COUNT.load(Ordering::Relaxed) + HANDLE_VIEWS_DEVICE.load(Ordering::Relaxed),
        OLD_PLACED_VIEWS.load(Ordering::Relaxed),
        UPLOADS.load(Ordering::Relaxed),
        COPIES.load(Ordering::Relaxed),
        SWAPS.load(Ordering::Relaxed),
        HELD_VIEWS.load(Ordering::Relaxed),
        FROM_KEPT.load(Ordering::Relaxed),
        FROM_SHOWN.load(Ordering::Relaxed),
        READ_BYTES_SAVED.load(Ordering::Relaxed),
        ORDER_MIP_NS.load(Ordering::Relaxed),
        READS.load(Ordering::Relaxed),
        READ_BYTES.load(Ordering::Relaxed),
        HANDED_WHOLE.load(Ordering::Relaxed) + HANDED_IN_PLACE.load(Ordering::Relaxed),
        RELEASED.load(Ordering::Relaxed),
        KEPT_EVICTED.load(Ordering::Relaxed),
    ];
    let mut prev = PREV.lock().unwrap_or_else(|e| e.into_inner());
    let Some(before) = *prev else {
        *prev = Some(now);
        return;
    };
    *prev = Some(now);
    drop(prev);

    let per = |i: usize| now[i].saturating_sub(before[i]) as f64 / frames;
    let [active_handles, open_buffers] = held_counts();
    let order_mip_ms = per(9) / 1e6;
    let not_read_mib = per(8) / (1024.0 * 1024.0);
    let read_mib = per(11) / (1024.0 * 1024.0);
    let kept_now_mib = KEPT_BYTES_NOW.load(Ordering::Relaxed) >> 20;
    let kept_lim_mib = KEPT_LIMIT_NOW.load(Ordering::Relaxed) >> 20;
    let loaded_live = loaded_count();
    eprintln!(
        "oldwolf mip events | frame={frame} mode={} | handle_views={:.1} old_views={:.1} uploads={:.1} copies={:.1} swaps={:.1} held={:.1} | kept_hits={:.1} (kept={:.1} shown={:.1}) evicted={:.1} kept_now_mib={kept_now_mib}/{kept_lim_mib} not_read_mib={not_read_mib:.2} read_mib={read_mib:.2} | order_mip_ms={order_mip_ms:.2} order_ms={order_ms:.2} | handles={active_handles} loaded={loaded_live} buffers={open_buffers} handed={:.1} released={:.1} premises={}",
        active_mode(),
        per(0),
        per(1),
        per(2),
        per(3),
        per(4),
        per(5),
        per(6) + per(7),
        per(6),
        per(7),
        per(14),
        per(12),
        per(13),
        total_premises(),
    );
}

// ---------------------------------------------------------------------------
// Description normalization, Shape cache & Vulkan Hosted image

/// Normalizes a 14-word D3D12 resource description by zeroing padding words
/// 1 and 13 (matching Mandy `resource.rs::placed_desc_key`).
pub(super) fn placed_desc_key(words: &[u32; 14]) -> [u32; 14] {
    let mut k = *words;
    k[1] = 0;
    k[13] = 0;
    k
}

/// First mip level referenced by a 16-word D3D12 SRV descriptor.
fn first_mip(desc: &[u32; 16]) -> u32 {
    match desc[1] {
        2 | 3 | 4 | 5 | 8 | 9 | 10 => desc[4],
        _ => 0,
    }
}

/// Builds the shifted `ResourceDesc` whose level 0 is title level `base`,
/// holding `mips - base` levels, sampled-only.
fn shifted_resource_desc(key: &[u32; 14], base: u32, mips: u32) -> ResourceDesc {
    let mut d = ResourceDesc::from_words(key);
    let levels = mips.saturating_sub(base).max(1);
    d.width = (d.width >> base).max(1);
    d.height = (d.height >> base).max(1);
    if d.dimension == 4 {
        d.depth_or_array_size = ((u32::from(d.depth_or_array_size) >> base).max(1)) as u16;
    }
    d.mip_levels = levels as u16;
    // Streamed mip textures are sampled-only; clear RT/DS/UAV/deny flags.
    d.flags = 0;
    d
}

/// Layout and Vulkan image description for a `(key, first)` mip level set.
pub(super) struct Shape {
    pub(super) base: u32,
    pub(super) held: u32,
    pub(super) desc: ResourceDesc,
    pub(super) layout: Layout,
}

impl Shape {
    fn layout(&self) -> &Layout {
        &self.layout
    }

    fn levels(&self) -> (u32, u32) {
        (self.base, self.held)
    }
}

type ShapeKey = ([u32; 14], u32);
const SHAPES_KEPT: usize = 4096;

#[derive(Default)]
struct ShapeHasher(u64);

impl Hasher for ShapeHasher {
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 32)
    }
    fn write(&mut self, bytes: &[u8]) {
        for eight in bytes.chunks(8) {
            let mut word = [0u8; 8];
            word[..eight.len()].copy_from_slice(eight);
            self.write_u64(u64::from_le_bytes(word));
        }
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0 ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
    }
    fn write_u32(&mut self, x: u32) {
        self.write_u64(u64::from(x));
    }
}

struct Shapes {
    kept: HashMap<ShapeKey, Option<Arc<Shape>>, BuildHasherDefault<ShapeHasher>>,
    order: VecDeque<ShapeKey>,
}

impl Shapes {
    const fn new() -> Self {
        Self {
            kept: HashMap::with_hasher(BuildHasherDefault::new()),
            order: VecDeque::new(),
        }
    }
}

static SHAPES: Mutex<Shapes> = Mutex::new(Shapes::new());

fn make_shape(key: &[u32; 14], first: u32) -> Option<Shape> {
    let full = ResourceDesc::from_words(key);
    let tex = placed::console_texture(&full).ok()?;
    let layout = tex.planes.into_iter().next()?.layout;
    let mips = layout.desc.mips;
    if layout.desc.swizzle.xor() || mips == 0 {
        return None;
    }
    let held = if first > 0 && first < mips { first } else { 0 };
    // Vulkan natively supports non-block-multiple extents on BC textures, so
    // `base == held` always avoids allocating finer unuploaded mip levels.
    let base = held;
    let desc = shifted_resource_desc(key, base, mips);
    Some(Shape {
        base,
        held,
        desc,
        layout,
    })
}

fn handle_shape(key: &[u32; 14], first: u32) -> Option<Arc<Shape>> {
    let id = (*key, first);
    if let Some(cached) = SHAPES.lock().unwrap_or_else(|e| e.into_inner()).kept.get(&id) {
        return cached.clone();
    }
    let made = make_shape(key, first).map(Arc::new);
    let mut shapes = SHAPES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(there) = shapes.kept.get(&id) {
        return there.clone();
    }
    let gone = if shapes.order.len() >= SHAPES_KEPT {
        shapes.order.pop_front().and_then(|oldest| shapes.kept.remove(&oldest))
    } else {
        None
    };
    shapes.order.push_back(id);
    shapes.kept.insert(id, made.clone());
    drop(shapes);
    drop(gone);
    made
}

/// A Vulkan image hosted for one mip-event change.
pub(super) struct Hosted {
    desc: ResourceDesc,
    image: OnceLock<Option<Arc<Image>>>,
    making: Mutex<()>,
    /// True once the GPU batch carrying its upload/copy has retired.
    finished: AtomicBool,
    /// True if image creation failed (e.g. out of memory).
    unmade: AtomicBool,
    bytes: AtomicU64,
}

impl Hosted {
    fn for_shape(shape: &Shape) -> Arc<Self> {
        Arc::new(Self {
            desc: shape.desc,
            image: OnceLock::new(),
            making: Mutex::new(()),
            finished: AtomicBool::new(false),
            unmade: AtomicBool::new(false),
            bytes: AtomicU64::new(0),
        })
    }

    /// Materializes the underlying Vulkan `Image` once (thread-safe).
    fn materialize(&self, gpu: &Arc<Gpu>) -> Option<Arc<Image>> {
        if let Some(opt) = self.image.get() {
            return opt.clone();
        }
        let _lock = self.making.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(opt) = self.image.get() {
            return opt.clone();
        }
        let made = match self.desc.native_image(gpu) {
            Ok(img) => {
                let bytes = img.allocated_bytes().max(self.approx_bytes());
                let img = Arc::new(img);
                self.bytes.store(bytes, Ordering::Relaxed);
                Some(img)
            }
            Err(error) => {
                self.unmade.store(true, Ordering::Release);
                static FAILS: AtomicU64 = AtomicU64::new(0);
                let n = FAILS.fetch_add(1, Ordering::Relaxed) + 1;
                if n <= 8 || n.is_power_of_two() {
                    eprintln!(
                        "oldwolf mip events image create failed | n={n} {}x{}x{} mips={} fmt={} | {error:#}",
                        self.desc.width,
                        self.desc.height,
                        self.desc.depth_or_array_size,
                        self.desc.mip_levels,
                        self.desc.format,
                    );
                }
                None
            }
        };
        let _ = self.image.set(made.clone());
        made
    }

    fn image(&self) -> Option<Arc<Image>> {
        self.image.get().and_then(Clone::clone)
    }

    fn is_finished(&self) -> bool {
        self.finished.load(Ordering::Acquire)
    }

    fn unmade(&self) -> bool {
        self.unmade.load(Ordering::Acquire)
    }

    /// GPU bytes held by this texture once materialized; `None` if never made.
    fn gpu_bytes(&self) -> Option<u64> {
        let b = self.bytes.load(Ordering::Relaxed);
        (b != 0 && !self.unmade()).then_some(b)
    }

    #[cfg(test)]
    fn for_test_bytes(desc: ResourceDesc, bytes: u64) -> Arc<Self> {
        Arc::new(Self {
            desc,
            image: OnceLock::new(),
            making: Mutex::new(()),
            finished: AtomicBool::new(true),
            unmade: AtomicBool::new(false),
            bytes: AtomicU64::new(bytes),
        })
    }

    fn approx_bytes(&self) -> u64 {
        placed::console_texture(&self.desc).map_or(0, |t| t.size)
    }
}

// ---------------------------------------------------------------------------
// Mapped Vulkan staging arena pool (for CPU detile -> vkCmdCopyBufferToImage)

/// Alignment for subresource offsets inside mapped staging buffers.
const PLACEMENT: u64 = 512;
const ARENA_SIZE: u64 = 16 << 20;
const BIG_UPLOAD_THRESHOLD: u64 = 4 << 20;
const MAX_RECYCLED_ARENAS: usize = 4;

#[derive(Default)]
struct UploadPool {
    current: Option<(Arc<VkBuffer>, u64)>,
    recycled: Vec<Arc<VkBuffer>>,
}

impl UploadPool {
    fn alloc(&mut self, gpu: &Arc<Gpu>, bytes: u64) -> Option<(Arc<VkBuffer>, u64, *mut u8)> {
        let bytes = bytes.max(1);
        if bytes > BIG_UPLOAD_THRESHOLD {
            let size = bytes.next_multiple_of(4096);
            let buf = Arc::new(VkBuffer::new(gpu, size, Placement::Mapped).ok()?);
            let ptr = buf.mapping()?.as_ptr().cast::<u8>();
            return Some((buf, 0, ptr));
        }
        if let Some((buf, offset)) = &mut self.current {
            let aligned = offset.next_multiple_of(PLACEMENT);
            if aligned.checked_add(bytes).is_some_and(|end| end <= buf.size) {
                let ptr = buf.mapping()?.as_ptr().cast::<u8>();
                *offset = aligned + bytes;
                // SAFETY: `aligned + bytes <= buf.size` inside persistent coherent mapping.
                return Some((buf.clone(), aligned, unsafe { ptr.add(aligned as usize) }));
            }
        }
        // Take a recycled arena that no GPU batch holds anymore, or allocate a new one.
        let fresh = if let Some(pos) = self.recycled.iter().position(|b| Arc::strong_count(b) == 1) {
            self.recycled.swap_remove(pos)
        } else {
            Arc::new(VkBuffer::new(gpu, ARENA_SIZE, Placement::Mapped).ok()?)
        };
        let ptr = fresh.mapping()?.as_ptr().cast::<u8>();
        self.current = Some((fresh.clone(), bytes));
        Some((fresh, 0, ptr))
    }

    fn recycle(&mut self, buffers: Vec<Arc<VkBuffer>>) {
        for buf in buffers {
            if buf.size == ARENA_SIZE
                && Arc::strong_count(&buf) == 1
                && self.recycled.len() < MAX_RECYCLED_ARENAS
            {
                self.recycled.push(buf);
            }
        }
    }

    fn clear(&mut self) {
        self.current = None;
        self.recycled.clear();
    }
}

static UPLOAD_POOL: Mutex<UploadPool> = Mutex::new(UploadPool {
    current: None,
    recycled: Vec::new(),
});

fn alloc_upload(bytes: u64) -> Option<(Arc<VkBuffer>, u64, *mut u8)> {
    let gpu = live_gpu()?;
    UPLOAD_POOL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .alloc(&gpu, bytes)
}

// ---------------------------------------------------------------------------
// Transient read buffers & ReadPool (Mandy verbatim)

struct Memory {
    at: *mut u8,
    len: usize,
    block: usize,
    unlanded: AtomicUsize,
}

// SAFETY: plain heap memory written by dstorage workers (disjoint ranges) and
// read by detiling once every byte has landed.
unsafe impl Send for Memory {}
unsafe impl Sync for Memory {}

impl Memory {
    fn zeroed(len: usize) -> Arc<Memory> {
        let at = Box::into_raw(vec![0u8; len].into_boxed_slice()).cast::<u8>();
        Arc::new(Memory {
            at,
            len,
            block: 0,
            unlanded: AtomicUsize::new(0),
        })
    }

    fn for_read(len: usize) -> Arc<Memory> {
        if let Some((class, block)) = ReadPool::class_of(len) {
            let reused = READ_POOL
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take(class, block);
            let at = match reused {
                Some(at) => {
                    READ_POOL_COUNTS[0].fetch_add(1, Ordering::Relaxed);
                    at as *mut u8
                }
                None => {
                    READ_POOL_COUNTS[1].fetch_add(1, Ordering::Relaxed);
                    let layout = ReadPool::layout(block);
                    // SAFETY: non-zero power-of-two layout; unbrought bytes are
                    // zeroed in `zero_unbrought` before detiling.
                    let at = unsafe { std::alloc::alloc(layout) };
                    if at.is_null() {
                        std::alloc::handle_alloc_error(layout);
                    }
                    at
                }
            };
            return Arc::new(Memory {
                at,
                len,
                block,
                unlanded: AtomicUsize::new(0),
            });
        }
        Memory::zeroed(len)
    }

    /// # Safety
    /// Every byte has landed; no storage request still writes this buffer.
    unsafe fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.at, self.len) }
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        if self.block != 0 {
            let kept = ReadPool::class_of(self.block).is_some_and(|(class, _)| {
                READ_POOL
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .give(class, self.block, self.at as usize)
            });
            if !kept {
                // SAFETY: allocated by `Memory::for_read` with this layout.
                unsafe { std::alloc::dealloc(self.at, ReadPool::layout(self.block)) };
            }
            return;
        }
        // SAFETY: allocated by `Memory::zeroed`.
        drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(self.at, self.len)) });
    }
}

struct ReadPool {
    free: [Vec<usize>; ReadPool::CLASSES],
    bytes: usize,
}

impl ReadPool {
    const MIN_SHIFT: u32 = 12; // 4 KiB
    const CLASSES: usize = 20; // up to 2 GiB
    const CAP: usize = 64 << 20; // 64 MiB cap
    const ALIGN: usize = 64;

    const fn new() -> Self {
        Self {
            free: [const { Vec::new() }; Self::CLASSES],
            bytes: 0,
        }
    }

    fn class_of(len: usize) -> Option<(usize, usize)> {
        let block = len.max(1).checked_next_power_of_two()?.max(1 << Self::MIN_SHIFT);
        let class = (block.trailing_zeros() - Self::MIN_SHIFT) as usize;
        (class < Self::CLASSES).then_some((class, block))
    }

    fn layout(block: usize) -> std::alloc::Layout {
        std::alloc::Layout::from_size_align(block, Self::ALIGN).expect("valid read pool layout")
    }

    fn take(&mut self, class: usize, block: usize) -> Option<usize> {
        let at = self.free.get_mut(class)?.pop()?;
        self.bytes -= block;
        Some(at)
    }

    fn give(&mut self, class: usize, block: usize, at: usize) -> bool {
        if self.bytes + block > Self::CAP {
            return false;
        }
        let Some(free) = self.free.get_mut(class) else { return false };
        free.push(at);
        self.bytes += block;
        true
    }
}

static READ_POOL: Mutex<ReadPool> = Mutex::new(ReadPool::new());
static READ_POOL_COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(crate) struct Hold {
    memory: Arc<Memory>,
    from: usize,
    len: usize,
    brought: AtomicUsize,
}

impl Hold {
    pub(crate) fn brought(&self, n: usize) {
        self.brought.store(n, Ordering::Relaxed);
    }
}

pub(crate) enum Destination {
    Title,
    Buffer(Hold),
    Refused,
}

// Thread-local fast path for `destination()` (Mandy verbatim).
#[derive(Clone, Copy)]
struct Asked {
    memory: *const Memory,
    left: usize,
}

thread_local! {
    static ASKED: std::cell::Cell<Asked> = const { std::cell::Cell::new(Asked { memory: std::ptr::null(), left: 0 }) };
}

fn asks_for(memory: &Arc<Memory>) {
    let before = ASKED.replace(Asked {
        memory: Arc::into_raw(memory.clone()),
        left: memory.len,
    });
    if before.left > 0 {
        // SAFETY: strong count kept for `Asked` while `left > 0`.
        drop(unsafe { Arc::from_raw(before.memory) });
    }
}

fn asked(at: usize, len: usize) -> Option<Hold> {
    let Asked { memory, left } = ASKED.get();
    if len == 0 || len > left {
        return None;
    }
    // SAFETY: `left > 0` guarantees a live strong count on `memory`.
    let (start, size) = unsafe { ((*memory).at as usize, (*memory).len) };
    let from = at
        .checked_sub(start)
        .filter(|from| *from <= size && len <= size - from)?;
    ASKED.set(Asked {
        memory,
        left: left - len,
    });
    // SAFETY: as above; the last bytes' hold transfers the kept count.
    let memory = unsafe {
        if left > len {
            Arc::increment_strong_count(memory);
        }
        Arc::from_raw(memory)
    };
    memory.unlanded.fetch_add(1, Ordering::Relaxed);
    Some(Hold {
        memory,
        from,
        len,
        brought: AtomicUsize::new(usize::MAX),
    })
}

static BUFFERS: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Handle table, Changes & LevelBits (Mandy verbatim)

#[derive(Default)]
struct LevelBits(Vec<u32>);

impl LevelBits {
    fn note(&mut self, pieces: impl IntoIterator<Item = (u32, u32)>, slices: u32) {
        for (level, slice) in pieces {
            let (Some(bit), true) = (1u32.checked_shl(level), slice < slices) else { continue };
            let slice = slice as usize;
            if slice >= self.0.len() {
                self.0.resize(slice + 1, 0);
            }
            self.0[slice] |= bit;
        }
    }

    fn missing(&self, levels: (u32, u32), slices: u32) -> usize {
        let (first, end) = (levels.0, levels.1.max(levels.0));
        let from = |level: u32| u32::MAX.checked_shl(level).unwrap_or(0);
        let mask = from(first) & !from(end);
        let wanted = (end - first) as usize * slices as usize;
        let noted: usize = self
            .0
            .iter()
            .take(slices as usize)
            .map(|bits| (bits & mask).count_ones() as usize)
            .sum();
        wanted - noted
    }
}

/// What names a mip handle's texture for the kept-texture cache (Stage 2,
/// Mandy `mips.rs` `Name`): file path hash, texinfo index in that file, and
/// first title mip level held.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Name {
    path: u32,
    index: u32,
    first: u32,
}

/// Default MiB cap for kept mip textures (`OLDWOLF_MIP_EVENTS>=2`) when
/// `OLDWOLF_KEPT_MIPS_MB` is unset: 128 MiB fits safely inside RX 580 8 GB
/// driving headroom (5.9–7.1 GB used).
const DEFAULT_KEPT_CAP_BYTES: u64 = 128 << 20;

/// Minimum free VRAM reserve kept before trimming kept mip textures down.
const VRAM_RESERVE_BYTES: u64 = 512 << 20;

fn parse_kept_cap(value: Option<&str>) -> Option<u64> {
    let mb: u64 = value?.trim().parse().ok()?;
    Some(mb.min(1 << 20) << 20)
}

fn configured_kept_cap() -> u64 {
    static CAP: OnceLock<u64> = OnceLock::new();
    *CAP.get_or_init(|| {
        match parse_kept_cap(std::env::var("OLDWOLF_KEPT_MIPS_MB").ok().as_deref()) {
            Some(bytes) => {
                println!(
                    "oldwolf mip events kept cap | {} MiB (OLDWOLF_KEPT_MIPS_MB)",
                    bytes >> 20
                );
                bytes
            }
            None => DEFAULT_KEPT_CAP_BYTES,
        }
    })
}

/// Computes the effective kept-texture ceiling in bytes from mode, configured
/// cap, and free VRAM headroom (`local_room`).
fn effective_kept_limit(mode: u8, cap: u64, local_room: u64, current_kept: u64) -> u64 {
    if mode < 2 || cap == 0 {
        return 0;
    }
    if local_room == u64::MAX {
        return cap;
    }
    if local_room < VRAM_RESERVE_BYTES {
        let deficit = VRAM_RESERVE_BYTES - local_room;
        current_kept.saturating_sub(deficit).min(cap)
    } else {
        cap.min(local_room - VRAM_RESERVE_BYTES)
    }
}

struct Stored {
    hosted: Arc<Hosted>,
    key: [u32; 14],
    users: u32,
    since: u64,
    bytes: u64,
}

/// Kept-texture cache indexed by [`Name`] (Stage 2, adapted from Mandy
/// `mips.rs::Store`). Holds complete textures on the card after their handles
/// release, bounded by `OLDWOLF_KEPT_MIPS_MB` (default 128 MiB) and live VRAM
/// headroom (`local_room`).
#[derive(Default)]
struct Store {
    by_name: HashMap<Name, Stored>,
    /// Least-recently-kept first: `since` tick -> `Name`.
    kept: BTreeMap<u64, Name>,
    tick: u64,
    kept_bytes: u64,
    looked: Option<u64>,
    limit: u64,
}

impl Store {
    fn clear(&mut self) {
        self.by_name.clear();
        self.kept.clear();
        self.kept_bytes = 0;
        self.looked = None;
        self.limit = 0;
    }

    fn find(&mut self, name: Name, key: &[u32; 14], texinfo: usize) -> Option<Arc<Hosted>> {
        let Some(s) = self.by_name.get_mut(&name) else {
            NOT_FOUND.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        if s.key != *key {
            let other = s.key;
            premise(KEPT_OTHER_DESC, || {
                format!(
                    "{name:?} (texinfo {texinfo:#x}) asked with desc {key:x?}; store holds {other:x?}"
                )
            });
            NOT_FOUND.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        if s.hosted.unmade() {
            NOT_FOUND.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        if s.users == 0 {
            self.kept.remove(&s.since);
            self.kept_bytes = self.kept_bytes.saturating_sub(s.bytes);
            FROM_KEPT.fetch_add(1, Ordering::Relaxed);
        } else {
            FROM_SHOWN.fetch_add(1, Ordering::Relaxed);
        }
        s.users += 1;
        Some(s.hosted.clone())
    }

    fn enter(&mut self, name: Name, key: [u32; 14], hosted: &Arc<Hosted>) -> bool {
        if let Some(s) = self.by_name.get(&name) {
            if s.users > 0 {
                return false;
            }
            self.kept.remove(&s.since);
            self.kept_bytes = self.kept_bytes.saturating_sub(s.bytes);
        }
        self.by_name.insert(
            name,
            Stored {
                hosted: hosted.clone(),
                key,
                users: 1,
                since: 0,
                bytes: 0,
            },
        );
        true
    }

    fn release(&mut self, name: Name, hosted: &Arc<Hosted>, mode: u8, cap: u64, frame: u64, local_room: u64) {
        let Some(s) = self
            .by_name
            .get_mut(&name)
            .filter(|s| Arc::ptr_eq(&s.hosted, hosted))
        else {
            return;
        };
        s.users = s.users.saturating_sub(1);
        if s.users > 0 {
            return;
        }
        let Some(bytes) = s.hosted.gpu_bytes().filter(|_| mode >= 2 && cap > 0) else {
            self.by_name.remove(&name);
            return;
        };
        self.tick += 1;
        s.since = self.tick;
        s.bytes = bytes;
        self.kept.insert(self.tick, name);
        self.kept_bytes += bytes;
        KEPT_ENTERED.fetch_add(1, Ordering::Relaxed);
        self.trim_with(mode, cap, frame, local_room, false);
    }

    fn trim_with(&mut self, mode: u8, cap: u64, frame: u64, local_room: u64, force_look: bool) {
        if force_look || self.looked != Some(frame) {
            self.looked = Some(frame);
            self.limit = effective_kept_limit(mode, cap, local_room, self.kept_bytes);
        }
        while self.limit == 0 || self.kept_bytes > self.limit {
            if self.drop_oldest().is_none() {
                break;
            }
        }
    }

    fn drop_oldest(&mut self) -> Option<u64> {
        let (_, name) = self.kept.pop_first()?;
        let s = self.by_name.remove(&name)?;
        self.kept_bytes = self.kept_bytes.saturating_sub(s.bytes);
        KEPT_EVICTED.fetch_add(1, Ordering::Relaxed);
        KEPT_EVICTED_BYTES.fetch_add(s.bytes, Ordering::Relaxed);
        Some(s.bytes)
    }

    fn drain_kept(&mut self) -> (Vec<Stored>, u64) {
        let mut dropped = Vec::with_capacity(self.kept.len());
        let mut freed = 0u64;
        while let Some((_, name)) = self.kept.pop_first() {
            if let Some(s) = self.by_name.remove(&name) {
                self.kept_bytes = self.kept_bytes.saturating_sub(s.bytes);
                KEPT_EVICTED.fetch_add(1, Ordering::Relaxed);
                KEPT_EVICTED_BYTES.fetch_add(s.bytes, Ordering::Relaxed);
                freed = freed.saturating_add(s.bytes);
                dropped.push(s);
            }
        }
        (dropped, freed)
    }
}

/// Immediately drops all kept mip textures (`users == 0`) under memory
/// exhaustion. Returns the bytes freed.
pub(crate) fn reclaim_kept(gpu: Option<&Gpu>) -> u64 {
    if KEPT_BYTES_NOW.load(Ordering::Relaxed) == 0 {
        return 0;
    }
    let (dropped, freed) = with_mips(|m| m.store.drain_kept());
    drop(dropped);
    if freed != 0
        && let Some(gpu) = gpu
    {
        gpu.trim_memory_blocks();
    }
    freed
}

/// Called once per presented frame from `core2::order::present` to trim kept
/// textures against current VRAM headroom.
pub(super) fn on_present(frame: u64) {
    let mode = active_mode();
    if mode < 2 {
        return;
    }
    let cap = configured_kept_cap();
    let room = crate::copy_backing::local_room();
    with_mips(|m| {
        m.store.trim_with(mode, cap, frame, room, true);
    });
}

struct Change {
    id: u64,
    first: u32,
    new: (u32, u32),
    shape: Option<Arc<Shape>>,
    hosted: Option<Arc<Hosted>>,
    open: u32,
    issued: bool,
    done: LevelBits,
    name: Option<Name>,
    found: bool,
}

/// A loaded handle's own state (Stage 3, Mandy `mips.rs::Loading`).
struct Loading {
    field: bool,
    told: bool,
    objects: u32,
    row_prefix: Option<Arc<[u8]>>,
    unsent: Option<Unsent>,
    sent: bool,
}

/// Detiled bytes kept until the loaded texture's upload batch retires on the GPU.
enum Unsent {
    Gpu {
        buffer: Arc<VkBuffer>,
        copies: Vec<vk::BufferImageCopy>,
    },
    Cpu(BTreeMap<u32, CpuImage>),
}

struct Record {
    range: Range,
    key: [u32; 14],
    shown: Option<(u32, Arc<Shape>, Arc<Hosted>)>,
    shown_name: Option<Name>,
    shown_whole: bool,
    target: u32,
    changes: VecDeque<Change>,
    next_change: u64,
    cpu_slices: BTreeMap<u32, Vec<u8>>,
    cpu_image: Option<CpuImage>,
    loaded: Option<Box<Loading>>,
}

struct Buffer {
    handle: u64,
    change: Option<u64>,
    offset: u64,
    memory: Arc<Memory>,
    landed: BTreeMap<usize, usize>,
    covered: usize,
    failed: bool,
    brought: BTreeMap<usize, usize>,
}

struct Slot {
    generation: u16,
    record: Option<Record>,
}

#[derive(Default)]
struct Mips {
    slots: Vec<Slot>,
    free: VecDeque<u32>,
    buffers: BTreeMap<usize, Buffer>,
    store: Store,
}

static MIPS: RwLock<Option<Mips>> = RwLock::new(None);

fn sync_kept_stats(m: &Mips) {
    KEPT_BYTES_NOW.store(m.store.kept_bytes, Ordering::Relaxed);
    KEPT_LIMIT_NOW.store(m.store.limit, Ordering::Relaxed);
}

fn with_mips<R>(f: impl FnOnce(&mut Mips) -> R) -> R {
    let mut g = MIPS.write().unwrap_or_else(|e| e.into_inner());
    let m = g.get_or_insert_with(Mips::default);
    let r = f(m);
    sync_kept_stats(m);
    r
}

fn with_mips_read<R>(f: impl FnOnce(Option<&Mips>) -> R) -> R {
    let g = MIPS.read().unwrap_or_else(|e| e.into_inner());
    f(g.as_ref())
}

fn with_mips_free(f: impl FnOnce(Option<&Mips>)) {
    match MIPS.try_read() {
        Ok(g) => f(g.as_ref()),
        Err(std::sync::TryLockError::Poisoned(e)) => f(e.into_inner().as_ref()),
        Err(std::sync::TryLockError::WouldBlock) => {}
    }
}

fn held_counts() -> [usize; 2] {
    with_mips_read(|m| {
        m.map_or([0; 2], |m| {
            [
                m.slots
                    .iter()
                    .filter(|s| s.record.as_ref().is_some_and(|r| r.loaded.is_none()))
                    .count(),
                m.buffers.len(),
            ]
        })
    })
}

fn loaded_count() -> usize {
    with_mips_read(|m| {
        m.map_or(0, |m| {
            m.slots
                .iter()
                .filter(|s| s.record.as_ref().is_some_and(|r| r.loaded.is_some()))
                .count()
        })
    })
}

fn mip_record_ref(m: &Mips, handle: u64) -> std::result::Result<&Record, usize> {
    record_ref(m, handle).and_then(|r| if r.loaded.is_some() { Err(OTHER_KIND) } else { Ok(r) })
}

fn mip_record_in(slots: &mut [Slot], handle: u64) -> std::result::Result<&mut Record, usize> {
    record_in(slots, handle).and_then(|r| if r.loaded.is_some() { Err(OTHER_KIND) } else { Ok(r) })
}

fn record_ref(m: &Mips, handle: u64) -> std::result::Result<&Record, usize> {
    let (index, generation) = parts(handle).ok_or(UNKNOWN)?;
    let slot = m.slots.get(index as usize).ok_or(UNKNOWN)?;
    if generation == 0 {
        return Err(UNKNOWN);
    }
    if slot.generation != generation {
        return Err(STALE);
    }
    slot.record.as_ref().ok_or(STALE)
}

fn record_in(slots: &mut [Slot], handle: u64) -> std::result::Result<&mut Record, usize> {
    let (index, generation) = parts(handle).ok_or(UNKNOWN)?;
    let slot = slots.get_mut(index as usize).ok_or(UNKNOWN)?;
    if generation == 0 {
        return Err(UNKNOWN);
    }
    if slot.generation != generation {
        return Err(STALE);
    }
    slot.record.as_mut().ok_or(STALE)
}

fn open_change(store: &mut Store, r: &mut Record, shape: Option<Arc<Shape>>, first: u32, new: (u32, u32)) {
    let name = r
        .range
        .content
        .filter(|_| !r.range.cpu_read && active_mode() >= 2)
        .map(|c| Name {
            path: c.path,
            index: c.index,
            first,
        });
    let found = match (&shape, name) {
        (Some(_), Some(name)) => store.find(name, &r.key, r.range.texinfo),
        _ => None,
    };
    let (hosted, found) = match found {
        Some(hosted) => (Some(hosted), true),
        None => (shape.as_deref().map(Hosted::for_shape), false),
    };
    if shape.is_none() {
        premise(PLACE, || {
            format!(
                "no console layout for texinfo {:#x} (class {:#x}): its levels are not uploaded",
                r.range.texinfo, r.range.class
            )
        });
    }
    let id = r.next_change;
    r.next_change += 1;
    r.target = first;
    r.changes.push_back(Change {
        id,
        first,
        new,
        shape,
        hosted,
        open: 0,
        issued: false,
        done: LevelBits::default(),
        name,
        found,
    });
}

fn wants_in(r: &Record) -> bool {
    !r.changes.back().is_some_and(|c| !c.issued && c.found)
}

fn let_go(store: &mut Store, r: &Record) {
    let mode = active_mode();
    let cap = configured_kept_cap();
    let frame = crate::copy_backing::frame_number();
    let room = crate::copy_backing::local_room();
    for c in r.changes.iter().filter(|c| c.found) {
        if let (Some(name), Some(hosted)) = (c.name, &c.hosted) {
            store.release(name, hosted, mode, cap, frame, room);
        }
    }
    if let (Some(name), Some((_, _, hosted))) = (r.shown_name, &r.shown) {
        store.release(name, hosted, mode, cap, frame, room);
    }
}

fn insert_record(m: &mut Mips, record: Record) -> u64 {
    let index = match m.free.pop_front() {
        Some(i) => i,
        None if m.slots.len() < 1 << INDEX_BITS => {
            m.slots.push(Slot {
                generation: 1,
                record: None,
            });
            m.slots.len() as u32 - 1
        }
        None => {
            premise(UNKNOWN, || "every handle index is in use".into());
            let_go(&mut m.store, &record);
            return HANDLE;
        }
    };
    let slot = &mut m.slots[index as usize];
    slot.record = Some(record);
    handle_of(index, slot.generation)
}

fn take_out(m: &mut Mips, handle: u64) -> Option<Option<Record>> {
    let (index, _) = parts(handle)?;
    let slot = m.slots.get_mut(index as usize)?;
    let record = slot.record.take();
    slot.generation = slot.generation.wrapping_add(1).max(1);
    m.free.push_back(index);
    Some(record)
}

// ---------------------------------------------------------------------------
// HandleViews registry (connects handles to live Oldwolf `descriptors::View`s)

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct MipViewKey {
    format: i32,
    aspect: u32,
    kind: i32,
    base_mip: u32,
    levels: u32,
    base_layer: u32,
    layers: u32,
    components: [i32; 4],
}

impl MipViewKey {
    fn from_spec(spec: &ViewSpec) -> Self {
        Self {
            format: spec.format.as_raw(),
            aspect: spec.range.aspect_mask.as_raw(),
            kind: spec.kind.as_raw(),
            base_mip: spec.range.base_mip_level,
            levels: spec.range.level_count,
            base_layer: spec.range.base_array_layer,
            layers: spec.range.layer_count,
            components: [
                spec.components.r.as_raw(),
                spec.components.g.as_raw(),
                spec.components.b.as_raw(),
                spec.components.a.as_raw(),
            ],
        }
    }
}

#[derive(Default)]
struct HandleEntry {
    /// Latest GPU-finished `(Shape, Hosted)` safe to sample on any in-flight command buffer.
    ready: Option<(Arc<Shape>, Arc<Hosted>)>,
    /// Live Oldwolf `View`s attached to this handle, deduplicated by `MipViewKey`.
    views: HashMap<MipViewKey, Weak<View>>,
}

static HANDLE_VIEWS: LazyLock<Mutex<HashMap<u64, HandleEntry>>> = LazyLock::new(Default::default);

/// Computes the Vulkan subresource range inside `hosted`'s image (whose mip 0
/// is title level `shape.base` and holds `shape.levels` mips from `shape.held`)
/// for a view requesting title subresource range `req`.
///
/// Mirrors Mandy's `texevents::from_level`.
pub(super) fn clamp_mip_range(
    mut req: vk::ImageSubresourceRange,
    base: u32,
    held: u32,
    levels: u32,
) -> vk::ImageSubresourceRange {
    let levels = levels.max(1);
    let first = req.base_mip_level;
    let count = req.level_count;
    let host_first = first.max(held).saturating_sub(base).min(levels - 1);
    let host_count = if count == u32::MAX {
        levels - host_first
    } else {
        first
            .saturating_add(count)
            .saturating_sub(base)
            .saturating_sub(host_first)
            .clamp(1, levels - host_first)
    };
    req.base_mip_level = host_first;
    req.level_count = host_count;
    req
}

fn make_owned_view(gpu: &Arc<Gpu>, spec: &ViewSpec, shape: &Shape, hosted: &Hosted) -> Option<Arc<OwnedImageView>> {
    let image = hosted.image()?;
    let range = clamp_mip_range(spec.range, shape.base, shape.held, image.levels);
    let mut use_flags = vk::ImageViewUsageCreateInfo::default().usage(spec.usage);
    let info = vk::ImageViewCreateInfo::default()
        .image(image.image)
        .view_type(spec.kind)
        .format(spec.format)
        .subresource_range(range)
        .components(spec.components)
        .push_next(&mut use_flags);
    let handle = unsafe { gpu.device.create_image_view(&info, None) }.ok()?;
    Some(Arc::new(OwnedImageView::new(gpu.clone(), handle, image)))
}

// ---------------------------------------------------------------------------
// Vulkan GPU Op queue (Upload / Copy / Shows)

pub(super) enum Op {
    Upload {
        into: Arc<Hosted>,
        buffer: Arc<VkBuffer>,
        copies: Vec<vk::BufferImageCopy>,
    },
    Copy {
        from: Arc<Hosted>,
        into: Arc<Hosted>,
        regions: Vec<vk::ImageCopy>,
    },
    Shows {
        handle: u64,
        shape: Arc<Shape>,
        hosted: Arc<Hosted>,
    },
}

static OPS: Mutex<Vec<Op>> = Mutex::new(Vec::new());
static OPS_COUNT: AtomicUsize = AtomicUsize::new(0);

fn queue_ops(ops: impl IntoIterator<Item = Op>) {
    let mut q = OPS.lock().unwrap_or_else(|e| e.into_inner());
    let before = q.len();
    q.extend(ops);
    let added = q.len() - before;
    if added > 0 {
        OPS_COUNT.fetch_add(added, Ordering::Release);
    }
}

/// Fast lock-free check used by `core2::order` before submitting or idling.
#[inline]
pub(super) fn has_pending_ops() -> bool {
    is_active() && OPS_COUNT.load(Ordering::Acquire) != 0
}

pub(super) struct PreparedOps {
    ops: Vec<Op>,
    /// `Op::Shows` for kept-cache hits whose `Hosted` image is ALREADY
    /// GPU-finished and not written by any op in this batch: can be published
    /// immediately before `descriptors` with zero `hold` delay.
    ready_shows: Vec<(u64, Arc<Shape>, Arc<Hosted>)>,
}

/// Attached to `core2::order::Batch` and processed by `core2::retire::finish`
/// AFTER `vkWaitSemaphores` completes.
pub(super) struct MipBatch {
    pub(super) wrote_cmd: bool,
    shows: Vec<(u64, Arc<Shape>, Arc<Hosted>)>,
    staging: Vec<Arc<VkBuffer>>,
    _keep_images: Vec<Arc<Image>>,
}

/// Drains pending mip ops and ensures every referenced `Hosted` image is
/// created (so it registers with `gpu.births` BEFORE `gpu.births.record`).
pub(super) fn prepare_ops(gpu: &Arc<Gpu>) -> Option<PreparedOps> {
    if !is_active() || OPS_COUNT.load(Ordering::Acquire) == 0 {
        return None;
    }
    let raw = {
        let mut q = OPS.lock().unwrap_or_else(|e| e.into_inner());
        if q.is_empty() {
            return None;
        }
        OPS_COUNT.store(0, Ordering::Release);
        std::mem::take(&mut *q)
    };
    let mut touched: HashSet<usize> = HashSet::new();
    let mut ops = Vec::with_capacity(raw.len());
    let mut ready_shows = Vec::new();
    for op in raw {
        match op {
            Op::Upload { ref into, .. } => {
                let _ = into.materialize(gpu);
                touched.insert(Arc::as_ptr(into).addr());
                ops.push(op);
            }
            Op::Copy { ref from, ref into, .. } => {
                let _ = from.materialize(gpu);
                let _ = into.materialize(gpu);
                touched.insert(Arc::as_ptr(into).addr());
                ops.push(op);
            }
            Op::Shows { handle, shape, hosted } => {
                let _ = hosted.materialize(gpu);
                if hosted.is_finished() && !touched.contains(&Arc::as_ptr(&hosted).addr()) {
                    ready_shows.push((handle, shape, hosted));
                } else {
                    ops.push(Op::Shows { handle, shape, hosted });
                }
            }
        }
    }
    Some(PreparedOps { ops, ready_shows })
}

/// Publishes already-GPU-finished kept-texture `Shows` immediately (on the
/// submit thread right before `descriptors`) so bindless slots see kept hits
/// on the very same frame without waiting a frame for retire.
pub(super) fn publish_ready_shows(owner: &Device, prepared: &mut PreparedOps) {
    if prepared.ready_shows.is_empty() {
        return;
    }
    let shows = std::mem::take(&mut prepared.ready_shows);
    apply_shows(owner, shows);
}

/// Tracks images read or written by `Op::Upload` / `Op::Copy` inside one
/// command buffer since the last `ALL_TRANSFER -> ALL_TRANSFER` barrier.
/// Guarantees RAW (`Copy A->B` then `Copy B->C`), WAW (`Upload/Copy -> Upload`
/// on the same image), and WAR (`Copy A->B` then `Upload A`) ordering.
#[derive(Default)]
struct TransferHazardTracker {
    written: HashSet<usize>,
    read: HashSet<usize>,
}

impl TransferHazardTracker {
    fn before_upload(&mut self, dst: usize) -> bool {
        let barrier = self.written.contains(&dst) || self.read.contains(&dst);
        if barrier {
            self.written.clear();
            self.read.clear();
        }
        self.written.insert(dst);
        barrier
    }

    fn before_copy(&mut self, src: usize, dst: usize) -> bool {
        let barrier =
            self.written.contains(&src) || self.written.contains(&dst) || self.read.contains(&dst);
        if barrier {
            self.written.clear();
            self.read.clear();
        }
        self.read.insert(src);
        self.written.insert(dst);
        barrier
    }
}

/// Records all prepared mip uploads and card-to-card mip copies into `cmd`
/// (right after `gpu.births.record`).
///
/// # Safety
/// `cmd` is an open command buffer submitted as batch `seq` before any draws
/// in the group, and `gpu.births.record` has already transitioned newborn
/// images to `GENERAL`.
pub(super) unsafe fn record_ops(
    d: &ash::Device,
    cmd: vk::CommandBuffer,
    _seq: u64,
    prepared: PreparedOps,
) -> Option<MipBatch> {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let started = Instant::now();
    let mut staging = Vec::new();
    let mut keep_images = Vec::new();
    let mut shows = Vec::new();
    let mut wrote_cmd = false;
    let mut hazards = TransferHazardTracker::default();

    let emit_transfer_barrier = |d: &ash::Device, cmd: vk::CommandBuffer| {
        let barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(S::ALL_TRANSFER)
            .src_access_mask(A::TRANSFER_READ | A::TRANSFER_WRITE)
            .dst_stage_mask(S::ALL_TRANSFER)
            .dst_access_mask(A::TRANSFER_READ | A::TRANSFER_WRITE)];
        unsafe {
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier));
        }
    };

    for op in prepared.ops {
        match op {
            Op::Upload { into, buffer, copies } => {
                let Some(image) = into.image() else {
                    staging.push(buffer);
                    continue;
                };
                if copies.is_empty() {
                    staging.push(buffer);
                    continue;
                }
                if !image.is_initialized() {
                    let barrier = [vk::ImageMemoryBarrier2::default()
                        .image(image.image)
                        .subresource_range(image.range(image.aspect))
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_stage_mask(S::ALL_TRANSFER)
                        .dst_access_mask(A::TRANSFER_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::GENERAL)];
                    unsafe {
                        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&barrier));
                    }
                    image.initialize();
                }
                if hazards.before_upload(Arc::as_ptr(&image).addr()) {
                    emit_transfer_barrier(d, cmd);
                }
                unsafe {
                    d.cmd_copy_buffer_to_image(
                        cmd,
                        buffer.handle,
                        image.image,
                        vk::ImageLayout::GENERAL,
                        &copies,
                    );
                }
                staging.push(buffer);
                keep_images.push(image);
                wrote_cmd = true;
                UPLOADS.fetch_add(1, Ordering::Relaxed);
            }
            Op::Copy { from, into, regions } => {
                let (Some(src), Some(dst)) = (from.image(), into.image()) else { continue };
                if regions.is_empty() {
                    continue;
                }
                if !dst.is_initialized() {
                    let barrier = [vk::ImageMemoryBarrier2::default()
                        .image(dst.image)
                        .subresource_range(dst.range(dst.aspect))
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_stage_mask(S::ALL_TRANSFER)
                        .dst_access_mask(A::TRANSFER_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::GENERAL)];
                    unsafe {
                        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&barrier));
                    }
                    dst.initialize();
                }
                if hazards.before_copy(Arc::as_ptr(&src).addr(), Arc::as_ptr(&dst).addr()) {
                    emit_transfer_barrier(d, cmd);
                }
                unsafe {
                    d.cmd_copy_image(
                        cmd,
                        src.image,
                        vk::ImageLayout::GENERAL,
                        dst.image,
                        vk::ImageLayout::GENERAL,
                        &regions,
                    );
                }
                keep_images.push(src);
                keep_images.push(dst);
                wrote_cmd = true;
                COPIES.fetch_add(1, Ordering::Relaxed);
            }
            Op::Shows { handle, shape, hosted } => {
                shows.push((handle, shape, hosted));
            }
        }
    }

    if wrote_cmd {
        let barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(S::ALL_TRANSFER)
            .src_access_mask(A::TRANSFER_WRITE)
            .dst_stage_mask(S::ALL_COMMANDS)
            .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)];
        unsafe {
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier));
        }
    }

    ORDER_MIP_NS.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);

    if !wrote_cmd && shows.is_empty() && staging.is_empty() {
        return None;
    }
    Some(MipBatch {
        wrote_cmd,
        shows,
        staging,
        _keep_images: keep_images,
    })
}

/// Completes a retired [`MipBatch`] on the retire thread AFTER `vkWaitSemaphores`.
///
/// Marks each `Hosted` texture GPU-finished, updates `HANDLE_VIEWS`, creates
/// new `OwnedImageView`s for all live `View`s attached to those handles,
/// atomically switches their bindless slots, and recycles staging arenas.
pub(super) fn through(owner: &Device, _seq: u64, batch: MipBatch, ok: bool) {
    let MipBatch {
        shows,
        staging,
        _keep_images,
        ..
    } = batch;
    // GPU is finished with these staging buffers: recycle eligible arenas.
    UPLOAD_POOL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .recycle(staging);
    drop(_keep_images);

    if !ok || shows.is_empty() {
        return;
    }
    apply_shows(owner, shows);
}

fn apply_shows(owner: &Device, shows: Vec<(u64, Arc<Shape>, Arc<Hosted>)>) {
    // Release unsent upload staging for any loaded handle whose upload retired.
    let loaded_handles: Vec<u64> = shows.iter().map(|(h, ..)| *h).collect();
    if !loaded_handles.is_empty() && active_mode() >= 3 {
        mark_loaded_sent(&loaded_handles);
    }
    // Step 1: mark Hosted finished and collect live Views to rebind (under HANDLE_VIEWS).
    let mut to_update: Vec<(Arc<View>, Arc<Shape>, Arc<Hosted>)> = Vec::new();
    {
        let mut hv = HANDLE_VIEWS.lock().unwrap_or_else(|e| e.into_inner());
        for (handle, shape, hosted) in shows {
            hosted.finished.store(true, Ordering::Release);
            let Some(entry) = hv.get_mut(&handle) else { continue };
            entry.ready = Some((shape.clone(), hosted.clone()));
            entry.views.retain(|_, weak| {
                if let Some(view) = weak.upgrade() {
                    to_update.push((view, shape.clone(), hosted.clone()));
                    true
                } else {
                    false
                }
            });
        }
    }

    if to_update.is_empty() {
        return;
    }

    // Step 2: build fresh VkImageViews outside all descriptor locks.
    let mut rebinds: Vec<(Arc<View>, Option<Arc<OwnedImageView>>)> = Vec::with_capacity(to_update.len());
    for (view, shape, hosted) in to_update {
        let Some(owned) = make_owned_view(&owner.gpu, &view.spec, &shape, &hosted) else {
            continue;
        };
        let old = view.install_mip_view(owned);
        rebinds.push((view, old));
    }

    if rebinds.is_empty() {
        return;
    }

    // Step 3: batch all bindless descriptor updates under one `owner.views` lock.
    let count = rebinds.len() as u64;
    {
        let mut views = owner.views.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(records) = &mut views.bindless {
            for (view, old) in rebinds {
                if let Some(old) = old {
                    records.retire_image_view(old);
                }
                records.rebind_view(&view);
            }
            for left in super::descriptors::hold::take_left() {
                records.retire_image_view(left);
            }
        }
        views.flush();
    }
    SWAPS.fetch_add(count, Ordering::Relaxed);
}

// ---------------------------------------------------------------------------
// Public title-facing API (called by `crate::title::mips`)

pub(crate) fn hand_out(range: &Range) -> u64 {
    hand_out_asking(range).0
}

pub(crate) fn hand_out_asking(range: &Range) -> (u64, bool) {
    if range.kind == Kind::Whole {
        HANDED_WHOLE.fetch_add(1, Ordering::Relaxed);
    } else {
        HANDED_IN_PLACE.fetch_add(1, Ordering::Relaxed);
    }
    let key = placed_desc_key(&range.desc);
    let mut record = Record {
        range: *range,
        key,
        shown: None,
        shown_name: None,
        shown_whole: false,
        target: range.first,
        changes: VecDeque::with_capacity(1),
        next_change: 0,
        cpu_slices: BTreeMap::new(),
        cpu_image: None,
        loaded: None,
    };
    let shape = handle_shape(&record.key, range.first);
    let mips = shape.as_deref().map_or(0, |s| s.layout().desc.mips);
    let (handle, wants) = with_mips(|m| {
        open_change(&mut m.store, &mut record, shape, range.first, (range.first, mips.max(range.first)));
        let wants = wants_in(&record);
        (insert_record(m, record), wants)
    });
    if handle != HANDLE {
        HANDLE_VIEWS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(handle, HandleEntry::default());
    }
    (handle, wants)
}

pub(crate) fn set_levels(handle: u64, first: u32) -> bool {
    with_mips(|m| {
        let Ok(r) = mip_record_in(&mut m.slots, handle) else {
            let kind = mip_record_ref(m, handle).err().unwrap_or(UNKNOWN);
            premise(kind, || format!("set_levels({handle:#x}, {first})"));
            return true;
        };
        let before = r.target;
        if first < before {
            GROWN.fetch_add(1, Ordering::Relaxed);
        } else {
            SHRUNK.fetch_add(1, Ordering::Relaxed);
        }
        let shape = handle_shape(&r.key, first);
        open_change(&mut m.store, r, shape, first, (first, before.max(first)));
        wants_in(r)
    })
}

pub(crate) fn wants_reads(handle: u64) -> bool {
    with_mips_read(|m| match m.map_or(Err(UNKNOWN), |m| mip_record_ref(m, handle)) {
        Ok(r) => wants_in(r),
        Err(_) => true,
    })
}

pub(crate) fn not_read(len: u64) {
    READS_SAVED.fetch_add(1, Ordering::Relaxed);
    READ_BYTES_SAVED.fetch_add(len, Ordering::Relaxed);
}

pub(crate) fn read_into(handle: u64, offset: u64, len: u64) -> *mut u8 {
    read_for(handle, offset, len, false)
}

pub(crate) fn read_last_into(handle: u64, offset: u64, len: u64) -> *mut u8 {
    read_for(handle, offset, len, true)
}

fn read_for(handle: u64, offset: u64, len: u64, last: bool) -> *mut u8 {
    if len == 0 {
        if last {
            issued(handle);
        }
        return std::ptr::NonNull::<u8>::dangling().as_ptr();
    }
    READS.fetch_add(1, Ordering::Relaxed);
    READ_BYTES.fetch_add(len, Ordering::Relaxed);
    let early = Memory::for_read(len as usize);
    with_mips(|m| {
        let change = match mip_record_in(&mut m.slots, handle) {
            Err(kind) => {
                premise(kind, || format!("read_into({handle:#x}, {offset:#x}, {len:#x})"));
                None
            }
            Ok(r) => {
                if offset.saturating_add(len) > r.range.size {
                    let size = r.range.size;
                    premise(PLACE, || {
                        format!("read {offset:#x}+{len:#x} of handle {handle:#x} runs past range {size:#x}")
                    });
                }
                match r.changes.back_mut().filter(|c| !c.issued) {
                    Some(c) if c.found => {
                        premise(KEPT_READ, || {
                            format!("read_into({handle:#x}, {offset:#x}, {len:#x}) of a change answered from kept store")
                        });
                        None
                    }
                    Some(c) => {
                        c.open += 1;
                        Some(c.id)
                    }
                    None => {
                        premise(NO_CHANGE, || {
                            format!("read_into({handle:#x}, {offset:#x}, {len:#x}) with no change open")
                        });
                        None
                    }
                }
            }
        };
        asks_for(&early);
        let at = early.at;
        m.buffers.insert(
            at as usize,
            Buffer {
                handle,
                change,
                offset,
                memory: early,
                landed: BTreeMap::new(),
                covered: 0,
                failed: false,
                brought: BTreeMap::new(),
            },
        );
        BUFFERS.fetch_add(1, Ordering::Relaxed);
        if last {
            issue(m, handle);
        }
        at
    })
}

pub(crate) fn issued(handle: u64) {
    with_mips(|m| issue(m, handle));
}

fn issue(m: &mut Mips, handle: u64) {
    let Ok(r) = mip_record_in(&mut m.slots, handle) else {
        let kind = mip_record_ref(m, handle).err().unwrap_or(UNKNOWN);
        premise(kind, || format!("issued({handle:#x})"));
        return;
    };
    match r.changes.iter_mut().rev().find(|c| !c.issued) {
        Some(c) => c.issued = true,
        None => {
            premise(NO_CHANGE, || format!("issued({handle:#x}) with no change open"));
            return;
        }
    }
    advance(&mut m.store, handle, r);
}

pub(crate) fn reads_pending(handle: u64) -> bool {
    with_mips_read(|m| match m.map_or(Err(UNKNOWN), |m| mip_record_ref(m, handle)) {
        Ok(r) => r.changes.iter().any(|c| c.open > 0),
        Err(kind) => {
            premise(kind, || format!("reads_pending({handle:#x})"));
            false
        }
    })
}

pub(crate) fn release(handle: u64) {
    let gone = with_mips(|m| {
        let pending = match mip_record_in(&mut m.slots, handle) {
            Ok(r) => r.changes.iter().any(|c| c.open > 0),
            Err(kind) => {
                premise(kind, || format!("release({handle:#x})"));
                return None;
            }
        };
        if pending {
            premise(UNLANDED, || {
                format!("handle {handle:#x} released with reads still to land")
            });
        }
        RELEASED.fetch_add(1, Ordering::Relaxed);
        if let Ok(r) = record_in(&mut m.slots, handle) {
            let_go(&mut m.store, r);
        }
        take_out(m, handle)
    });
    if let Some(record) = gone {
        HANDLE_VIEWS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&handle);
        drop(record);
    }
}

pub(crate) fn cpu_image(handle: u64) -> Option<CpuImage> {
    with_mips_read(|m| match m.map_or(Err(UNKNOWN), |m| mip_record_ref(m, handle)) {
        Ok(r) => r.cpu_image.clone(),
        Err(kind) => {
            premise(kind, || format!("cpu_image({handle:#x})"));
            None
        }
    })
}

/// View write called directly from the title's replaced view writers (`title/mips.rs`).
///
/// # Safety
/// `resource` and `desc` must be readable for the duration of the call;
/// `slot` is a descriptor slot handle or 0.
pub(crate) unsafe extern "system" fn view(resource: *const [u32; 14], desc: *const [u32; 16], slot: u64) {
    if resource.is_null() || desc.is_null() {
        premise(UNKNOWN, || "a view of a handle with no description".into());
        return;
    }
    let (resource, desc) = unsafe { (resource.read_unaligned(), desc.read_unaligned()) };
    let Some(device) = live_device() else {
        return;
    };
    view_of_device(&device, &resource, &desc, slot, false);
}

/// View write routed either from [`view`] or as a fallback from
/// `descriptors::update_placed_view` when the title passes a handle directly
/// to `ID3D12Device::CreatePlacedShaderResourceView`.
pub(super) fn view_of_device(
    device: &Ref<Device>,
    resource: &[u32; 14],
    desc: &[u32; 16],
    slot: u64,
    via_device: bool,
) {
    let handle = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
    if via_device {
        HANDLE_VIEWS_DEVICE.fetch_add(1, Ordering::Relaxed);
    } else {
        HANDLE_VIEWS_COUNT.fetch_add(1, Ordering::Relaxed);
    }
    let first = first_mip(desc);
    with_mips_free(|m| match m.map_or(Err(UNKNOWN), |m| record_ref(m, handle)) {
        Err(kind) => premise(kind, || format!("a view of {handle:#x} at slot {slot:#x}")),
        Ok(r) => {
            if placed_desc_key(resource) != r.key {
                let (texinfo, class) = (r.range.texinfo, r.range.class);
                premise(OTHER_DESC, || {
                    format!(
                        "view of handle {handle:#x} (texinfo {texinfo:#x}, class {class:#x}) with mismatched desc"
                    )
                });
            }
            if let Some((shown, ..)) = r.shown
                && first < shown
                && r.changes.iter().any(|c| c.first <= first)
            {
                premise(UNLANDED, || {
                    format!("view of handle {handle:#x} from level {first} before reads landed (shown {shown})")
                });
            }
        }
    });
    if slot == 0 {
        return;
    }
    if let Err(error) = write_mip_view_slot(device, handle, resource, desc, slot) {
        static FAILS: AtomicU64 = AtomicU64::new(0);
        let n = FAILS.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            eprintln!("oldwolf mip events view write failed | n={n} handle={handle:#x} slot={slot:#x} | {error:#}");
        }
    }
}

fn write_mip_view_slot(
    device: &Ref<Device>,
    handle: u64,
    resource: &[u32; 14],
    desc: &[u32; 16],
    slot: u64,
) -> Result<()> {
    let res_desc = ResourceDesc::from_words(resource);
    let spec = super::descriptors::mip_view_spec(device, &res_desc, desc.as_ptr())?;
    let key = MipViewKey::from_spec(&spec);

    // Check if an identical `View` is already registered for `(handle, key)`,
    // or fetch the handle's current GPU-finished `(Shape, Hosted)`.
    let ready = {
        let hv = HANDLE_VIEWS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = hv.get(&handle) {
            if let Some(existing) = entry.views.get(&key).and_then(Weak::upgrade) {
                drop(hv);
                return super::descriptors::write_mip_slot(device, slot, existing);
            }
            entry.ready.clone()
        } else {
            None
        }
    };

    // Build initial `OwnedImageView` if the handle already has a GPU-finished image.
    let initial = ready
        .as_ref()
        .filter(|(_, hosted)| hosted.is_finished())
        .and_then(|(shape, hosted)| make_owned_view(&device.gpu, &spec, shape, hosted));

    let view = super::descriptors::create_mip_view(device, res_desc, handle, spec, initial)?;

    // Register `Weak<View>` in `HANDLE_VIEWS` (checking for a concurrent `through` flip!).
    let post_ready = {
        let mut hv = HANDLE_VIEWS.lock().unwrap_or_else(|e| e.into_inner());
        let entry = hv.entry(handle).or_default();
        if let Some(existing) = entry.views.get(&key).and_then(Weak::upgrade) {
            drop(hv);
            return super::descriptors::write_mip_slot(device, slot, existing);
        }
        entry.views.insert(key, Arc::downgrade(&view));
        let became_ready = match (&ready, &entry.ready) {
            (None, Some(now)) => Some(now.clone()),
            (Some((_, old)), Some((s, now))) if !Arc::ptr_eq(old, now) => Some((s.clone(), now.clone())),
            _ => None,
        };
        became_ready
    };

    // If `through` updated `entry.ready` concurrently before we registered `view`,
    // upgrade `view` right now before writing it to the slot.
    if let Some((shape, hosted)) = post_ready
        && hosted.is_finished()
        && let Some(owned) = make_owned_view(&device.gpu, &view.spec, &shape, &hosted)
    {
        let _ = view.install_mip_view(owned);
    }

    super::descriptors::write_mip_slot(device, slot, view)
}

// ---------------------------------------------------------------------------
// Stage 3: loaded textures (`tex_init_loaded_q`, `tex_release`, CPU readers)

/// RAII guard held by `Allocation::LoadedHandle` so dropping the COM `Resource`
/// automatically decrements the loaded handle's object count.
pub(super) struct LoadedObjectGuard(pub(super) u64);

impl Drop for LoadedObjectGuard {
    fn drop(&mut self) {
        object_gone(self.0);
    }
}

/// Answer to `ID3D12Device::CreatePlacedResource` / slot 133 at a handle.
pub(super) enum AtHandle {
    Mip,
    Loaded(Arc<Image>),
    Refused,
}

fn mark_loaded_sent(handles: &[u64]) {
    let mut dropped = Vec::new();
    with_mips(|m| {
        for &handle in handles {
            if let Ok(r) = record_in(&mut m.slots, handle)
                && let Some(l) = r.loaded.as_mut()
            {
                if let Some(u) = l.unsent.take() {
                    dropped.push(u);
                }
                l.sent = true;
            }
        }
    });
    drop(dropped);
}

fn free_loaded_record(m: &mut Mips, handle: u64) -> Option<Record> {
    take_out(m, handle).flatten()
}

pub(crate) fn is_loaded(handle: u64) -> bool {
    with_mips_read(|m| m.is_some_and(|m| record_ref(m, handle).is_ok_and(|r| r.loaded.is_some())))
}

/// Hands out a handle for a loaded texture placed from a streaming arena chunk
/// (`tex_init_loaded_q`, Stage 3). Detiles its bytes on the placing thread and
/// queues upload + `Op::Shows`.
pub(crate) fn hand_out_loaded(l: &Loaded) -> u64 {
    LOADED_HANDED.fetch_add(1, Ordering::Relaxed);
    let key = placed_desc_key(&l.desc);
    let shape = handle_shape(&key, 0);
    let hosted = shape.as_deref().map(Hosted::for_shape);
    let texture = l.texture;
    let bytes: &[u8] = if l.memory == 0 || l.size == 0 {
        &[]
    } else {
        // SAFETY: title storage read filled this arena range before placement.
        unsafe { std::slice::from_raw_parts(l.memory as *const u8, l.size as usize) }
    };
    let prefix_len = l.row_prefix_len.min(bytes.len());
    let row_prefix = (prefix_len != 0).then(|| Arc::from(&bytes[..prefix_len]));
    let range = Range {
        kind: Kind::Whole,
        texinfo: l.texture,
        class: 0,
        desc: l.desc,
        first: 0,
        size: l.size,
        cpu_read: false,
        shifted: false,
        content: None,
    };
    let mut record = Record {
        range,
        key,
        shown: None,
        shown_name: None,
        shown_whole: false,
        target: 0,
        changes: VecDeque::new(),
        next_change: 0,
        cpu_slices: BTreeMap::new(),
        cpu_image: None,
        loaded: Some(Box::new(Loading {
            field: false,
            told: false,
            objects: 0,
            row_prefix,
            unsent: None,
            sent: false,
        })),
    };
    let mut ops = Vec::new();
    match (&shape, &hosted) {
        (Some(shape), Some(hosted)) if !bytes.is_empty() => {
            let layout = shape.layout();
            let mips = layout.desc.mips;
            let slices = piece_slices(shape);
            let d = detile(shape, hosted, (0, mips), 0, bytes, false, None);
            if let Some(Op::Upload { buffer, copies, .. }) = &d.upload {
                if let Some(loading) = record.loaded.as_mut() {
                    loading.unsent = Some(Unsent::Gpu {
                        buffer: buffer.clone(),
                        copies: copies.clone(),
                    });
                }
                if let Some(gpu) = live_gpu() {
                    let _ = hosted.materialize(&gpu);
                }
                ops.extend(d.upload);
                ops.push(Op::Shows {
                    handle: 0,
                    shape: shape.clone(),
                    hosted: hosted.clone(),
                });
            } else if live_gpu().is_none() {
                // CPU-only unit test path: detile levels into host memory so
                // `level_image` and `memory_start` remain testable without Vulkan.
                let mut cpu_levels = BTreeMap::new();
                let three_d = layout.desc.dimension == Dimension::Tex3d;
                for level in 0..mips.min(layout.mips.len() as u32) {
                    let m = layout.mips[level as usize];
                    let row_bytes = m.width as usize * layout.desc.element_bytes as usize;
                    let slice_bytes = row_bytes * m.height as usize;
                    let depth = if three_d { m.depth.max(1) } else { slices };
                    let mut buf = vec![0u8; slice_bytes * depth as usize];
                    let mut ok = true;
                    for slice in 0..slices {
                        let dst_off = if three_d { 0 } else { slice as usize * slice_bytes };
                        let dst_len = if three_d { buf.len() } else { slice_bytes };
                        if layout
                            .detile(bytes, level, slice, &mut buf[dst_off..dst_off + dst_len], row_bytes, slice_bytes)
                            .is_err()
                        {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        cpu_levels.insert(
                            level,
                            CpuImage {
                                bytes: buf.into(),
                                width: (layout.desc.width >> level).max(1),
                                height: (layout.desc.height >> level).max(1),
                                depth,
                                row_bytes: row_bytes as u32,
                                rows: m.height,
                            },
                        );
                    }
                }
                if let Some(loading) = record.loaded.as_mut() {
                    loading.unsent = Some(Unsent::Cpu(cpu_levels));
                }
            } else if d.misplaced {
                premise(PLACE, || {
                    format!(
                        "loaded texture {texture:#x}: bytes {:#x} do not cover layout {:#x}",
                        l.size, layout.size
                    )
                });
            }
            record.shown = Some((0, shape.clone(), hosted.clone()));
        }
        _ => premise(PLACE, || {
            format!("no console layout or empty bytes for loaded texture {texture:#x}")
        }),
    }
    let handle = with_mips(|m| insert_record(m, record));
    if handle != HANDLE {
        HANDLE_VIEWS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(handle, HandleEntry::default());
        if let Some(Op::Shows { handle: h, .. }) = ops.last_mut() {
            *h = handle;
            queue_ops(ops);
        }
    }
    handle
}

pub(crate) fn field_names(handle: u64, names: bool) {
    let gone = with_mips(|m| {
        let Ok(r) = record_in(&mut m.slots, handle) else { return None };
        let Some(l) = r.loaded.as_mut() else { return None };
        l.told = true;
        l.field = names;
        if l.field || l.objects > 0 {
            return None;
        }
        LOADED_RELEASED.fetch_add(1, Ordering::Relaxed);
        free_loaded_record(m, handle)
    });
    if let Some(rec) = gone {
        HANDLE_VIEWS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&handle);
        drop(rec);
    }
}

pub(super) fn object_asked(gpu: &Arc<Gpu>, handle: u64, words: &[u32; 14], layout: u32) -> AtHandle {
    let hosted = with_mips(|m| {
        let r = match record_in(&mut m.slots, handle) {
            Ok(r) => r,
            Err(kind) => {
                premise(kind, || format!("resource object asked at {handle:#x}"));
                return Err(AtHandle::Mip);
            }
        };
        if r.loaded.is_none() {
            return Err(AtHandle::Mip);
        }
        let texinfo = r.range.texinfo;
        let mut asked = placed_desc_key(words);
        if asked[11] == 0 {
            asked[11] = r.key[11];
        }
        if asked != r.key {
            premise(OTHER_DESC, || {
                format!(
                    "resource object at loaded handle {handle:#x} (texture {texinfo:#x}) desc mismatch"
                )
            });
            return Err(AtHandle::Refused);
        }
        const WRITES: [u32; 9] = [2, 3, 4, 8, 10, 20, 23, 26, 29];
        if WRITES.contains(&layout) {
            premise(LAYOUT, || {
                format!(
                    "resource object at loaded handle {handle:#x} (texture {texinfo:#x}) in write layout {layout}"
                )
            });
        }
        let Some((_, _, hosted)) = r.shown.clone() else {
            premise(PLACE, || format!("loaded handle {handle:#x} has no texture for resource object"));
            return Err(AtHandle::Refused);
        };
        if let Some(l) = r.loaded.as_mut() {
            l.objects += 1;
        }
        Ok(hosted)
    });
    let hosted = match hosted {
        Ok(hosted) => hosted,
        Err(ans) => return ans,
    };
    match hosted.materialize(gpu) {
        Some(image) => {
            // Invalidate original row prefix once a resource object exists.
            with_mips(|m| {
                if let Ok(r) = record_in(&mut m.slots, handle)
                    && let Some(l) = r.loaded.as_mut()
                {
                    l.row_prefix = None;
                }
            });
            LOADED_OBJECTS.fetch_add(1, Ordering::Relaxed);
            AtHandle::Loaded(image)
        }
        None => {
            premise(PLACE, || {
                format!("loaded handle {handle:#x}: failed to materialize Vulkan image for object")
            });
            object_gone(handle);
            AtHandle::Refused
        }
    }
}

pub(super) fn object_gone(handle: u64) {
    let gone = with_mips(|m| {
        let Ok(r) = record_in(&mut m.slots, handle) else { return None };
        let Some(l) = r.loaded.as_mut() else { return None };
        l.objects = l.objects.saturating_sub(1);
        if !l.told || l.field || l.objects > 0 {
            return None;
        }
        LOADED_RELEASED.fetch_add(1, Ordering::Relaxed);
        free_loaded_record(m, handle)
    });
    if let Some(rec) = gone {
        HANDLE_VIEWS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&handle);
        drop(rec);
    }
}

pub(super) fn object_mapped(handle: u64) {
    premise(MAPPED, || format!("resource object at loaded handle {handle:#x} was mapped"));
}

pub(crate) fn placed_row_prefix(handle: u64, len: usize) -> Option<Arc<[u8]>> {
    with_mips_read(|m| {
        let r = record_ref(m?, handle).ok()?;
        let bytes = r.loaded.as_ref()?.row_prefix.as_ref()?;
        (bytes.len() >= len.min(r.range.size as usize)).then(|| bytes.clone())
    })
}

/// Returns a plain tight-row image of title level `level` of loaded handle
/// `handle`: from upload staging memory if not yet retired, else via a
/// synchronous Vulkan `vkCmdCopyImageToBuffer` readback.
pub(crate) fn level_image(handle: u64, level: u32) -> Option<CpuImage> {
    enum Got {
        Ready(CpuImage),
        Card(Arc<Shape>, Arc<Hosted>),
    }
    let got = with_mips_read(|m| {
        let Some(m) = m else {
            premise(UNKNOWN, || format!("level_image({handle:#x}, {level})"));
            return None;
        };
        let r = match record_ref(m, handle) {
            Ok(r) => r,
            Err(kind) => {
                premise(kind, || format!("level_image({handle:#x}, {level})"));
                return None;
            }
        };
        let Some(l) = r.loaded.as_ref() else {
            premise(OTHER_KIND, || format!("level_image({handle:#x}, {level}) of a mip handle"));
            return None;
        };
        if l.objects > 0 {
            premise(READ_OBJECT, || {
                format!("level {level} of loaded handle {handle:#x} asked while resource object lives")
            });
            return None;
        }
        let Some((_, shape, hosted)) = r.shown.clone() else {
            premise(NOT_READ, || format!("loaded handle {handle:#x} has no texture"));
            return None;
        };
        let layout = shape.layout();
        if level >= layout.desc.mips || level as usize >= layout.mips.len() {
            premise(NOT_READ, || format!("loaded handle {handle:#x} does not hold level {level}"));
            return None;
        }
        match &l.unsent {
            Some(Unsent::Cpu(levels)) => levels.get(&level).cloned().map(Got::Ready),
            Some(Unsent::Gpu { buffer, copies }) => {
                let ptr = buffer.mapping()?.as_ptr().cast::<u8>();
                let three_d = layout.desc.dimension == Dimension::Tex3d;
                let slices = if three_d { 1 } else { layout.slices };
                let m = layout.mips[level as usize];
                let row_bytes = m.width as usize * layout.desc.element_bytes as usize;
                let slice_bytes = row_bytes * m.height as usize;
                let depth = if three_d { m.depth.max(1) } else { slices };
                let mip_in_image = level.checked_sub(shape.base)?;
                let mut out = Vec::with_capacity(slice_bytes * depth as usize);
                for slice in 0..slices {
                    let copy = copies.iter().find(|c| {
                        c.image_subresource.mip_level == mip_in_image
                            && c.image_subresource.base_array_layer == (if three_d { 0 } else { slice })
                    })?;
                    let n = if three_d {
                        slice_bytes * depth as usize
                    } else {
                        slice_bytes
                    };
                    // SAFETY: copy offset + n lies inside the live mapped upload buffer.
                    let src = unsafe { std::slice::from_raw_parts(ptr.add(copy.buffer_offset as usize), n) };
                    out.extend_from_slice(src);
                }
                LOADED_UPLOAD_READS.fetch_add(1, Ordering::Relaxed);
                Some(Got::Ready(CpuImage {
                    bytes: out.into(),
                    width: (layout.desc.width >> level).max(1),
                    height: (layout.desc.height >> level).max(1),
                    depth,
                    row_bytes: row_bytes as u32,
                    rows: m.height,
                }))
            }
            None if l.sent => Some(Got::Card(shape, hosted)),
            None => {
                premise(NOT_READ, || format!("loaded handle {handle:#x} has no upload memory"));
                None
            }
        }
    })?;
    let (shape, hosted) = match got {
        Got::Ready(img) => return Some(img),
        Got::Card(s, h) => (s, h),
    };
    readback_level_from_card(&shape, &hosted, level).or_else(|| {
        premise(NOT_READ, || format!("level {level} of loaded handle {handle:#x} readback failed"));
        None
    })
}

fn readback_level_from_card(shape: &Shape, hosted: &Hosted, level: u32) -> Option<CpuImage> {
    let gpu = live_gpu()?;
    let image = hosted.image()?;
    let layout = shape.layout();
    let mip_in_image = level.checked_sub(shape.base)?;
    if mip_in_image >= image.levels {
        return None;
    }
    let three_d = layout.desc.dimension == Dimension::Tex3d;
    let slices = if three_d { 1 } else { layout.slices };
    let m = layout.mips.get(level as usize)?;
    let row_bytes = m.width as usize * layout.desc.element_bytes as usize;
    let slice_bytes = row_bytes * m.height as usize;
    let depth = if three_d { m.depth.max(1) } else { slices };
    let total = slice_bytes * depth as usize;
    if total == 0 {
        return None;
    }

    let staging = VkBuffer::new(&gpu, total as u64, Placement::Mapped).ok()?;
    let d = &gpu.device;
    let extent = vk::Extent3D {
        width: (layout.desc.width >> level).max(1),
        height: (layout.desc.height >> level).max(1),
        depth: if three_d { m.depth.max(1) } else { 1 },
    };
    let region = [vk::BufferImageCopy {
        buffer_offset: 0,
        buffer_row_length: 0,
        buffer_image_height: 0,
        image_subresource: vk::ImageSubresourceLayers {
            aspect_mask: image.aspect,
            mip_level: mip_in_image,
            base_array_layer: 0,
            layer_count: slices,
        },
        image_offset: vk::Offset3D::default(),
        image_extent: extent,
    }];

    let pool = unsafe {
        d.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family),
            None,
        )
    }
    .ok()?;
    let result = (|| -> Option<Vec<u8>> {
        let cmd = unsafe {
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            )
        }
        .ok()?[0];
        let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }.ok()?;
        let ok = unsafe {
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .is_ok()
        };
        if !ok {
            unsafe { d.destroy_fence(fence, None) };
            return None;
        }
        unsafe {
            d.cmd_copy_image_to_buffer(cmd, image.image, vk::ImageLayout::GENERAL, staging.handle, &region);
            let ended = d.end_command_buffer(cmd).is_ok();
            let submitted = ended
                && crate::copy_backing::submit(
                    &gpu,
                    &[vk::CommandBufferSubmitInfo::default().command_buffer(cmd)],
                    fence,
                )
                .is_ok();
            let waited = submitted && d.wait_for_fences(&[fence], true, u64::MAX).is_ok();
            d.destroy_fence(fence, None);
            if !waited {
                return None;
            }
            let ptr = staging.mapping()?.as_ptr().cast::<u8>();
            Some(std::slice::from_raw_parts(ptr, total).to_vec())
        }
    })();
    unsafe { d.destroy_command_pool(pool, None) };
    let bytes = result?;
    LOADED_CARD_READS.fetch_add(1, Ordering::Relaxed);
    Some(CpuImage {
        bytes: bytes.into(),
        width: extent.width,
        height: extent.height,
        depth,
        row_bytes: row_bytes as u32,
        rows: m.height,
    })
}

/// Rebuilds the first `len` bytes of loaded handle `handle`'s console tiled
/// memory (used by `rows_from_memory` when the original prefix was invalidated).
pub(crate) fn memory_start(handle: u64, len: usize) -> Option<Vec<u8>> {
    let layout = with_mips_read(|m| {
        let r = record_ref(m?, handle).ok()?;
        r.loaded.as_ref()?;
        r.shown.as_ref().map(|(_, shape, _)| shape.layout().clone())
    });
    let Some(layout) = layout else {
        premise(NOT_READ, || format!("memory_start({handle:#x}): handle has no loaded texture"));
        return None;
    };
    let len = len.min(layout.size as usize);
    let three_d = layout.desc.dimension == Dimension::Tex3d;
    let slices = if three_d { 1 } else { layout.slices };
    let mut tiled = vec![0u8; layout.size as usize];
    for level in 0..layout.desc.mips.min(layout.mips.len() as u32) {
        let mut image = None;
        for slice in 0..slices {
            if place(&layout, level, slice).0 >= len as u64 {
                continue;
            }
            if image.is_none() {
                image = Some(level_image(handle, level)?);
            }
            let i = image.as_ref()?;
            let slice_bytes = i.row_bytes as usize * i.rows as usize;
            let rows = if three_d {
                i.bytes.get(..)
            } else {
                i.bytes.get(slice as usize * slice_bytes..slice as usize * slice_bytes + slice_bytes)
            };
            let put = rows.map(|rows| layout.tile(&mut tiled, level, slice, rows, i.row_bytes as usize, slice_bytes));
            if !matches!(put, Some(Ok(()))) {
                premise(NOT_READ, || {
                    format!("memory_start({handle:#x}): failed to retile level {level} slice {slice} ({put:?})")
                });
                return None;
            }
        }
    }
    tiled.truncate(len);
    Some(tiled)
}

// ---------------------------------------------------------------------------
// DirectStorage destination / landed & CPU detiling

pub(crate) fn destination(at: usize, len: usize) -> Destination {
    if is_handle(at as u64) {
        premise(OUTSIDE, || format!("read names handle {at:#x}+{len:#x} as destination"));
        return Destination::Refused;
    }
    if let Some(hold) = asked(at, len) {
        return Destination::Buffer(hold);
    }
    if BUFFERS.load(Ordering::Relaxed) == 0 {
        return Destination::Title;
    }
    let end = at.saturating_add(len);
    let found = with_mips(|m| {
        let before = m
            .buffers
            .range(..=at)
            .next_back()
            .filter(|&(&a, b)| a + b.memory.len > at)
            .map(|(&a, _)| a);
        let after = m.buffers.range(at..end).next().is_some_and(|(&a, _)| a > at);
        match (before, after) {
            (Some(a), false) => {
                let b = m.buffers.get(&a)?;
                if end > a + b.memory.len {
                    return None;
                }
                if len > 0 {
                    b.memory.unlanded.fetch_add(1, Ordering::Relaxed);
                }
                Some(Destination::Buffer(Hold {
                    memory: b.memory.clone(),
                    from: at - a,
                    len,
                    brought: AtomicUsize::new(usize::MAX),
                }))
            }
            (None, false) => Some(Destination::Title),
            _ => None,
        }
    });
    found.unwrap_or_else(|| {
        premise(OUTSIDE, || format!("read into {at:#x}+{len:#x} runs past mip buffer"));
        Destination::Refused
    })
}

fn cover(landed: &mut BTreeMap<usize, usize>, from: usize, to: usize) -> (usize, bool) {
    let joined: Vec<(usize, usize)> = landed
        .range(..=to)
        .rev()
        .take_while(|&(_, &end)| end >= from)
        .map(|(&s, &e)| (s, e))
        .collect();
    let (mut start, mut end, mut before, mut twice) = (from, to, 0, false);
    for (s, e) in joined {
        landed.remove(&s);
        twice |= s < to && e > from;
        before += e - s;
        start = start.min(s);
        end = end.max(e);
    }
    landed.insert(start, end);
    (end - start - before, twice)
}

fn note_brought(brought: &mut BTreeMap<usize, usize>, from: usize, len: usize, n: usize) {
    let n = n.min(len);
    if n > 0 {
        cover(brought, from, from + n);
    }
}

/// # Safety
/// Every request into `memory` has landed (`unlanded == 0`).
unsafe fn zero_unbrought(memory: &Memory, brought: &BTreeMap<usize, usize>) {
    let mut at = 0;
    for (&start, &end) in brought.range(..memory.len) {
        if start > at {
            unsafe { std::ptr::write_bytes(memory.at.add(at), 0, start - at) };
        }
        at = at.max(end);
    }
    if at < memory.len {
        unsafe { std::ptr::write_bytes(memory.at.add(at), 0, memory.len - at) };
    }
}

fn source_lacks(base: Option<u32>, whole: bool, behind: bool, from: u32) -> bool {
    !whole || behind || base.is_none_or(|base| base > from)
}

fn read_levels(r: &Record, c: &Change, shape: &Shape, offset: u64, len: usize) -> (u32, u32) {
    let layout = shape.layout();
    let whole_read = offset == 0
        && len as u64 >= layout.size
        && r.range.kind == Kind::InPlace
        && !r.range.shifted
        && matches!(layout.desc.dimension, Dimension::Tex2d | Dimension::Tex3d);
    let keeps_levels = c.new.0 < c.new.1 && c.new.1 < layout.desc.mips;
    let base = r.shown.as_ref().map(|(base, ..)| *base);
    let behind = r.changes.front().is_some_and(|front| front.id != c.id);
    if whole_read && keeps_levels && source_lacks(base, r.shown_whole, behind, c.new.1) {
        (c.first, layout.desc.mips)
    } else {
        c.new
    }
}

fn note_pieces(c: &mut Change, new: (u32, u32), slices: u32, pieces: Vec<(u32, u32)>) {
    c.done.note(pieces, slices);
    if new.1 > c.new.1 && c.done.missing(new, slices) == 0 {
        c.new = new;
        REPAIRED.fetch_add(1, Ordering::Relaxed);
    }
}

pub(crate) fn landed(into: Destination, ok: bool) {
    let Destination::Buffer(hold) = into else { return };
    if hold.len == 0 {
        return;
    }
    type ShiftedImage = Option<(Option<Layout>, u32)>;
    struct Work {
        id: u64,
        shape: Arc<Shape>,
        hosted: Arc<Hosted>,
        new: (u32, u32),
        cpu: bool,
        image: ShiftedImage,
    }
    let complete = with_mips(|m| {
        let start = hold.memory.at as usize;
        let (from, len) = (hold.from, hold.len);
        let Some(b) = m.buffers.get_mut(&start) else {
            premise(OUTSIDE, || {
                format!("request {len:#x} at {from:#x} landed after buffer {start:#x} completed")
            });
            return None;
        };
        let unlanded = b.memory.unlanded.fetch_sub(1, Ordering::Relaxed).saturating_sub(1);
        let size = b.memory.len;
        if from + len > size {
            let handle = b.handle;
            premise(OUTSIDE, || {
                format!("request {len:#x} at {from:#x} runs past handle {handle:#x}'s buffer {size:#x}")
            });
            return None;
        }
        let (added, twice) = cover(&mut b.landed, from, from + len);
        b.covered += added;
        b.failed |= !ok;
        if b.memory.block != 0 {
            note_brought(&mut b.brought, from, len, hold.brought.load(Ordering::Relaxed));
        }
        if twice {
            let handle = b.handle;
            premise(OUTSIDE, || {
                format!("overlapping requests into handle {handle:#x}'s buffer {size:#x}")
            });
        }
        if b.covered < size || (b.memory.block != 0 && unlanded > 0) {
            return None;
        }
        let b = m.buffers.remove(&start)?;
        BUFFERS.fetch_sub(1, Ordering::Relaxed);
        let handle = b.handle;
        if b.failed {
            premise(UNLANDED, || {
                format!("read into handle {handle:#x}'s buffer failed: levels not uploaded")
            });
        }
        let Ok(r) = record_in(&mut m.slots, handle) else { return Some((b, None)) };
        let Some(id) = b.change else { return Some((b, None)) };
        let cpu = r.range.cpu_read;
        let Some(at) = r.changes.iter().position(|c| c.id == id) else { return Some((b, None)) };
        let c = &r.changes[at];
        if let (Some(shape), Some(hosted), false) = (c.shape.clone(), c.hosted.clone(), b.failed) {
            let image = (r.range.shifted && c.first > 0).then(|| (shifted_layout(&r.key, c.first), c.first));
            let new = read_levels(r, c, &shape, b.offset, b.memory.len);
            return Some((
                b,
                Some(Work {
                    id,
                    shape,
                    hosted,
                    new,
                    cpu,
                    image,
                }),
            ));
        }
        r.changes[at].open -= 1;
        advance(&mut m.store, handle, r);
        Some((b, None))
    });
    let Some((b, work)) = complete else { return };
    if b.memory.block != 0 && !b.failed {
        // SAFETY: `unlanded == 0`, no request still writes `b.memory`.
        unsafe { zero_unbrought(&b.memory, &b.brought) };
    }
    let Some(work) = work else { return };
    let handle = b.handle;
    let shifted_image = match work.image {
        Some((Some(layout), first)) => Some((layout, first)),
        Some((None, first)) => {
            premise(PLACE, || {
                format!("no console layout for handle {handle:#x} shifted to level {first}")
            });
            None
        }
        None => None,
    };
    // SAFETY: every byte has landed.
    let bytes = unsafe { b.memory.bytes() };
    let d = detile(
        &work.shape,
        &work.hosted,
        work.new,
        b.offset,
        bytes,
        work.cpu,
        shifted_image.as_ref(),
    );
    // Materialize the Vulkan image ahead of time on the storage worker thread
    // (outside all locks) so the submit thread does zero `vkCreateImage` work.
    if d.upload.is_some()
        && let Some(gpu) = live_gpu()
    {
        let _ = work.hosted.materialize(&gpu);
    }
    if d.misplaced {
        let (offset, size) = (b.offset, b.memory.len);
        premise(PLACE, || {
            format!(
                "read {offset:#x}+{size:#x} of handle {handle:#x} does not hold levels {}..{} whole",
                work.new.0, work.new.1
            )
        });
    }
    drop(b);
    with_mips(|m| {
        let Ok(r) = record_in(&mut m.slots, handle) else { return };
        if let Some(upload) = d.upload {
            queue_ops([upload]);
        }
        for (slice, image) in d.cpu {
            r.cpu_slices.insert(slice, image);
        }
        if r.range.cpu_read && r.cpu_image.is_none() {
            r.cpu_image = cpu_image_of(r, &work.shape);
        }
        let Some(c) = r.changes.iter_mut().find(|c| c.id == work.id) else { return };
        let slices = c.shape.as_deref().map_or(0, piece_slices);
        note_pieces(c, work.new, slices, d.done);
        c.open -= 1;
        advance(&mut m.store, handle, r);
    });
}

fn piece_slices(shape: &Shape) -> u32 {
    let layout = shape.layout();
    if layout.desc.dimension == Dimension::Tex3d {
        1
    } else {
        layout.slices
    }
}

fn shifted_layout(key: &[u32; 14], first: u32) -> Option<Layout> {
    let mut k = *key;
    let width = ((u64::from(k[5]) << 32) | u64::from(k[4])) >> (first & 0x3F);
    k[4] = width as u32;
    k[5] = (width >> 32) as u32;
    k[6] >>= first & 0x1F;
    let levels = ((k[7] >> 16) as u16).wrapping_sub(first as u16);
    k[7] = (k[7] & 0xFFFF) | (u32::from(levels) << 16);
    let desc = ResourceDesc::from_words(&k);
    let tex = placed::console_texture(&desc).ok()?;
    tex.planes.into_iter().next().map(|p| p.layout)
}

fn place(layout: &Layout, level: u32, slice: u32) -> (u64, u64) {
    let m = &layout.mips[level as usize];
    let start = u64::from(slice) * layout.slice_size + m.offset;
    let extent = match m.tail {
        Some(_) => layout.alignment,
        None => u64::from(m.pitch) * u64::from(m.rows) * u64::from(layout.desc.element_bytes),
    };
    (start, start + extent)
}

fn relocated(
    layout: &Layout,
    slice: u32,
    offset: u64,
    len: u64,
    pieces: &[(u32, u32)],
    shift: u32,
) -> Layout {
    let mut r = layout.clone();
    r.slices = 1;
    r.slice_size = len;
    r.size = len;
    for (level, m) in r.mips.iter_mut().enumerate() {
        m.offset = if pieces.contains(&(level as u32 + shift, slice)) {
            place(layout, level as u32, slice).0 - offset
        } else {
            0
        };
    }
    r
}

struct Detiled {
    upload: Option<Op>,
    done: Vec<(u32, u32)>,
    misplaced: bool,
    cpu: Vec<(u32, Vec<u8>)>,
}

fn detile(
    shape: &Shape,
    hosted: &Arc<Hosted>,
    new: (u32, u32),
    offset: u64,
    bytes: &[u8],
    cpu: bool,
    image: Option<&(Layout, u32)>,
) -> Detiled {
    let mut d = Detiled {
        upload: None,
        done: Vec::new(),
        misplaced: false,
        cpu: Vec::new(),
    };
    let (layout, shift) = match image {
        Some((layout, shift)) => (layout, *shift),
        None => (shape.layout(), 0),
    };
    let three_d = layout.desc.dimension == Dimension::Tex3d;
    let len = bytes.len() as u64;
    let end = offset + len;
    let whole = offset == 0 && len >= layout.size;
    if !whole && (layout.thick || three_d || layout.desc.samples != 1) {
        d.misplaced = true;
        return d;
    }
    let slices = if three_d { 1 } else { layout.slices };
    let mut pieces = Vec::new();
    for level in new.0.max(shift)..new.1.min(layout.desc.mips + shift) {
        for slice in 0..slices {
            if whole {
                pieces.push((level, slice));
                continue;
            }
            let (a, b) = place(layout, level - shift, slice);
            if a >= offset && b <= end {
                pieces.push((level, slice));
            } else if a < end && b > offset {
                d.misplaced = true;
            }
        }
    }
    if pieces.is_empty() {
        d.misplaced = true;
        return d;
    }

    let aspect = crate::image::format(hosted.desc.format)
        .map_or(vk::ImageAspectFlags::COLOR, |(_, a)| a);
    let (base, held) = shape.levels();
    let img_mips = u32::from(hosted.desc.mip_levels).max(1);
    let img_layers = if three_d {
        1
    } else {
        u32::from(hosted.desc.depth_or_array_size).max(1)
    };

    struct PartInfo {
        level: u32,
        slice: u32,
        mip_in_image: u32,
        mip_in_layout: u32,
        local_offset: u64,
        row_bytes: usize,
        slice_bytes: usize,
        total_bytes: usize,
        extent: vk::Extent3D,
    }

    let mut parts = Vec::with_capacity(pieces.len());
    let mut total = 0u64;
    for &(level, slice) in &pieces {
        if level < held.max(base) || level - base >= img_mips || slice >= img_layers {
            d.misplaced = true;
            continue;
        }
        let mip_in_image = level - base;
        let mip_in_layout = level - shift;
        let Some(m) = layout.mips.get(mip_in_layout as usize) else {
            d.misplaced = true;
            continue;
        };
        let row_bytes = m.width as usize * layout.desc.element_bytes as usize;
        let slice_bytes = row_bytes * m.height as usize;
        let depth = if three_d { m.depth.max(1) as usize } else { 1 };
        let total_bytes = slice_bytes * depth;
        if total_bytes == 0 {
            d.misplaced = true;
            continue;
        }
        total = total.next_multiple_of(PLACEMENT);
        let local_offset = total;
        total += total_bytes as u64;
        let extent = vk::Extent3D {
            width: ((hosted.desc.width as u32) >> mip_in_image).max(1),
            height: (hosted.desc.height >> mip_in_image).max(1),
            depth: if three_d {
                (u32::from(hosted.desc.depth_or_array_size) >> mip_in_image).max(1)
            } else {
                1
            },
        };
        parts.push(PartInfo {
            level,
            slice,
            mip_in_image,
            mip_in_layout,
            local_offset,
            row_bytes,
            slice_bytes,
            total_bytes,
            extent,
        });
    }
    if parts.is_empty() {
        return d;
    }

    let staging = alloc_upload(total);
    let Some((buffer, at, data)) = staging else {
        // CPU-only path (e.g. unit tests without GPU, or OOM): still detile CPU
        // image if requested and note pieces when no GPU exists.
        if cpu {
            let unique_slices: BTreeSet<u32> = parts.iter().filter(|p| p.level == 0 && shift == 0).map(|p| p.slice).collect();
            for slice in unique_slices {
                let relocated_layout;
                let (r, in_layout) = if whole {
                    (layout, slice)
                } else {
                    relocated_layout = relocated(layout, slice, offset, len, &pieces, shift);
                    (&relocated_layout, 0)
                };
                let m = &layout.mips[0];
                let row_bytes = m.width as usize * layout.desc.element_bytes as usize;
                let mut image = vec![0u8; row_bytes * m.height as usize];
                let slice_bytes = image.len();
                if r.detile(bytes, 0, in_layout, &mut image, row_bytes, slice_bytes).is_ok() {
                    d.cpu.push((slice, image));
                }
            }
        }
        NO_UPLOAD.fetch_add(1, Ordering::Relaxed);
        return d;
    };

    let mut copies = Vec::with_capacity(parts.len());
    let unique_slices: BTreeSet<u32> = parts.iter().map(|p| p.slice).collect();
    for slice in unique_slices {
        let relocated_layout;
        let (r, in_layout) = if whole {
            (layout, slice)
        } else {
            relocated_layout = relocated(layout, slice, offset, len, &pieces, shift);
            (&relocated_layout, 0)
        };
        let mut slice_ok = true;
        let mut slice_cpu: Option<Vec<u8>> = None;
        for p in parts.iter().filter(|p| p.slice == slice) {
            // SAFETY: `[p.local_offset .. p.local_offset + p.total_bytes]` is
            // disjoint inside the allocated mapped staging slice.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(data.add(p.local_offset as usize), p.total_bytes)
            };
            if r.detile(bytes, p.mip_in_layout, in_layout, dst, p.row_bytes, p.slice_bytes).is_err() {
                NOT_DETILED.fetch_add(1, Ordering::Relaxed);
                slice_ok = false;
                break;
            }
            if cpu && p.level == 0 && shift == 0 && !three_d {
                slice_cpu = Some(dst.to_vec());
            }
        }
        if !slice_ok {
            continue;
        }
        for p in parts.iter().filter(|p| p.slice == slice) {
            d.done.push((p.level, p.slice));
            DETILED_BYTES.fetch_add(p.total_bytes as u64, Ordering::Relaxed);
            copies.push(vk::BufferImageCopy {
                buffer_offset: at + p.local_offset,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: aspect,
                    mip_level: p.mip_in_image,
                    base_array_layer: if three_d { 0 } else { p.slice },
                    layer_count: 1,
                },
                image_offset: vk::Offset3D::default(),
                image_extent: p.extent,
            });
        }
        if let Some(image) = slice_cpu {
            d.cpu.push((slice, image));
        }
    }

    if !copies.is_empty() {
        d.upload = Some(Op::Upload {
            into: hosted.clone(),
            buffer,
            copies,
        });
    }
    d
}

fn cpu_image_of(r: &mut Record, shape: &Shape) -> Option<CpuImage> {
    let layout = shape.layout();
    if (r.cpu_slices.len() as u32) < layout.slices {
        return None;
    }
    let m = layout.mips.first()?;
    let slices = std::mem::take(&mut r.cpu_slices);
    let bytes: Vec<u8> = slices.into_values().flatten().collect();
    Some(CpuImage {
        bytes: bytes.into(),
        width: layout.desc.width,
        height: layout.desc.height,
        depth: layout.slices,
        row_bytes: m.width * layout.desc.element_bytes,
        rows: m.height,
    })
}

fn advance(store: &mut Store, handle: u64, r: &mut Record) {
    while r.changes.front().is_some_and(|c| c.issued && c.open == 0) {
        let Some(c) = r.changes.pop_front() else { break };
        complete(store, handle, r, c);
    }
}

fn complete(store: &mut Store, handle: u64, r: &mut Record, c: Change) {
    let (Some(shape), Some(hosted)) = (c.shape, c.hosted) else { return };
    if c.found {
        let Some(name) = c.name else { return };
        if r.shown.as_ref().is_some_and(|(_, _, h)| Arc::ptr_eq(h, &hosted)) {
            let mode = active_mode();
            let cap = configured_kept_cap();
            let frame = crate::copy_backing::frame_number();
            let room = crate::copy_backing::local_room();
            store.release(name, &hosted, mode, cap, frame, room);
            return;
        }
        queue_ops([Op::Shows {
            handle,
            shape: shape.clone(),
            hosted: hosted.clone(),
        }]);
        if let (Some(old_name), Some((_, _, old))) = (r.shown_name, &r.shown) {
            let mode = active_mode();
            let cap = configured_kept_cap();
            let frame = crate::copy_backing::frame_number();
            let room = crate::copy_backing::local_room();
            store.release(old_name, old, mode, cap, frame, room);
        }
        r.shown = Some((c.first, shape, hosted));
        r.shown_name = Some(name);
        r.shown_whole = true;
        return;
    }
    let layout = shape.layout();
    let slices = piece_slices(&shape);
    let missing = c.done.missing((c.new.0, c.new.1.min(layout.desc.mips)), slices);
    if missing > 0 {
        premise(PLACE, || {
            format!(
                "handle {handle:#x}: {missing} pieces of levels {}..{} were in no read whole",
                c.new.0, c.new.1
            )
        });
    }
    if c.new.0 == c.new.1 && r.shown.as_ref().is_some_and(|(first, ..)| *first == c.first) {
        return;
    }
    let mut whole = missing == 0;
    let mut ops = Vec::new();
    let kept: Vec<u32> = (c.first..layout.desc.mips)
        .filter(|l| !(c.new.0..c.new.1).contains(l))
        .collect();
    if !kept.is_empty() {
        match &r.shown {
            Some((_, old_shape, old)) => {
                whole &= r.shown_whole;
                let aspect = crate::image::format(hosted.desc.format)
                    .map_or(vk::ImageAspectFlags::COLOR, |(_, a)| a);
                let three_d = layout.desc.dimension == Dimension::Tex3d;
                let (old_base, old_held) = old_shape.levels();
                let (new_base, new_held) = shape.levels();
                let old_mips = u32::from(old.desc.mip_levels).max(1);
                let new_mips = u32::from(hosted.desc.mip_levels).max(1);
                let mut regions = Vec::new();
                let mut lacking = 0u32;
                for &level in &kept {
                    let ok_old = level >= old_held.max(old_base) && level - old_base < old_mips;
                    let ok_new = level >= new_held.max(new_base) && level - new_base < new_mips;
                    if !ok_old || !ok_new {
                        lacking += slices;
                        continue;
                    }
                    let extent = vk::Extent3D {
                        width: (layout.desc.width >> level).max(1),
                        height: (layout.desc.height >> level).max(1),
                        depth: if three_d {
                            (layout.desc.depth >> level).max(1)
                        } else {
                            1
                        },
                    };
                    regions.push(vk::ImageCopy {
                        src_subresource: vk::ImageSubresourceLayers {
                            aspect_mask: aspect,
                            mip_level: level - old_base,
                            base_array_layer: 0,
                            layer_count: slices,
                        },
                        src_offset: vk::Offset3D::default(),
                        dst_subresource: vk::ImageSubresourceLayers {
                            aspect_mask: aspect,
                            mip_level: level - new_base,
                            base_array_layer: 0,
                            layer_count: slices,
                        },
                        dst_offset: vk::Offset3D::default(),
                        extent,
                    });
                }
                if lacking > 0 {
                    whole = false;
                    premise(PLACE, || {
                        format!("handle {handle:#x}: {lacking} kept pieces missing from previous texture")
                    });
                }
                if !regions.is_empty() {
                    ops.push(Op::Copy {
                        from: old.clone(),
                        into: hosted.clone(),
                        regions,
                    });
                }
            }
            None => {
                whole = false;
                premise(PLACE, || {
                    format!("handle {handle:#x} keeps levels {kept:?} it never held")
                });
            }
        }
    }

    // Keep complete texture shown if the incoming change is incomplete or failed allocation.
    let drop_change = r.shown.is_some() && r.shown_whole && !(whole && !hosted.unmade());
    if drop_change {
        KEPT_COMPLETE.fetch_add(1, Ordering::Relaxed);
        return;
    }

    ops.push(Op::Shows {
        handle,
        shape: shape.clone(),
        hosted: hosted.clone(),
    });
    queue_ops(ops);
    let whole_ok = whole && !hosted.unmade();
    let indexed = match c.name {
        Some(name) if whole_ok && active_mode() >= 2 => store.enter(name, r.key, &hosted).then_some(name),
        _ => None,
    };
    if let (Some(old_name), Some((_, _, old))) = (r.shown_name, &r.shown) {
        let mode = active_mode();
        let cap = configured_kept_cap();
        let frame = crate::copy_backing::frame_number();
        let room = crate::copy_backing::local_room();
        store.release(old_name, old, mode, cap, frame, room);
    }
    r.shown = Some((c.first, shape, hosted));
    r.shown_name = indexed;
    r.shown_whole = whole_ok;
}

// ---------------------------------------------------------------------------
// Unit tests (CPU-only + #[ignore] RX 580 GPU card test)

#[cfg(test)]
mod tests {
    use super::*;

    fn test_rgba_desc(w: u32, h: u32, mips: u16, slices: u16) -> [u32; 14] {
        // D3D12_RESOURCE_DESC: Tex2D (3), RGBA8_UNORM (28), SW_64KB_S (0x109)
        let mut d = ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: u64::from(w),
            height: h,
            depth_or_array_size: slices,
            mip_levels: mips,
            format: 28,
            sample_count: 1,
            sample_quality: 0,
            layout: 0x109,
            flags: 0,
        };
        let words = d.to_words();
        d = ResourceDesc::from_words(&words);
        assert_eq!(d.width, u64::from(w));
        assert_eq!(d.height, h);
        words
    }

    #[test]
    fn handle_encoding_and_generation_reuse() {
        assert!(is_handle(HANDLE));
        assert!(!is_handle(0));
        assert!(!is_handle(0x0000_7FF6_1234_5678));
        let h = handle_of(42, 7);
        assert!(is_handle(h));
        assert_eq!(parts(h), Some((42, 7)));
        // Bits above bit 39 (other than bit 62) reject unknown shape.
        assert_eq!(parts(HANDLE | (1 << 50)), None);
    }

    #[test]
    fn level_bits_matches_set() {
        let mut bits = LevelBits::default();
        assert_eq!(bits.missing((0, 0), 4), 0);
        assert_eq!(bits.missing((3, 2), 4), 0);
        bits.note([(1, 0), (1, 1), (2, 0)], 2);
        assert_eq!(bits.missing((1, 3), 2), 1); // (2, 1) missing
        bits.note([(2, 1), (0, 99)], 2);
        assert_eq!(bits.missing((1, 3), 2), 0);
        assert_eq!(bits.0.len(), 2, "out-of-range slice must not grow vec");
    }

    #[test]
    fn cover_and_zero_unbrought() {
        let mut map = BTreeMap::new();
        assert_eq!(cover(&mut map, 10, 20), (10, false));
        assert_eq!(cover(&mut map, 20, 30), (10, false));
        assert_eq!(cover(&mut map, 15, 25), (0, true));
        assert_eq!(cover(&mut map, 0, 10), (10, false));
        assert_eq!(map.len(), 1);
        assert_eq!(map.get(&0), Some(&30));

        let mem = Memory::zeroed(16);
        unsafe { std::ptr::write_bytes(mem.at, 0xCC, 16) };
        let mut brought = BTreeMap::new();
        note_brought(&mut brought, 4, 4, 4);
        note_brought(&mut brought, 12, 4, 2);
        unsafe { zero_unbrought(&mem, &brought) };
        let bytes = unsafe { mem.bytes() };
        assert_eq!(
            bytes,
            &[0, 0, 0, 0, 0xCC, 0xCC, 0xCC, 0xCC, 0, 0, 0, 0, 0xCC, 0xCC, 0, 0]
        );
    }

    #[test]
    fn clamp_mip_range_matches_mandy_from_level() {
        let base_range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 10,
            base_array_layer: 0,
            layer_count: 1,
        };
        // Handle currently holds coarse mips [3..10) -> image has 7 levels, base=3, held=3.
        let r = clamp_mip_range(base_range, 3, 3, 7);
        assert_eq!((r.base_mip_level, r.level_count), (0, 7));

        // Title asks for [5..10) while image holds [3..10).
        let sub = vk::ImageSubresourceRange {
            base_mip_level: 5,
            level_count: 5,
            ..base_range
        };
        let r = clamp_mip_range(sub, 3, 3, 7);
        assert_eq!((r.base_mip_level, r.level_count), (2, 5));

        // Title asks for [1..10) during growth while T_old still holds [3..10).
        let grow = vk::ImageSubresourceRange {
            base_mip_level: 1,
            level_count: 9,
            ..base_range
        };
        let r = clamp_mip_range(grow, 3, 3, 7);
        assert_eq!((r.base_mip_level, r.level_count), (0, 7));
    }

    #[test]
    fn default_mode_is_off() {
        if std::env::var_os("OLDWOLF_MIP_EVENTS").is_none() {
            assert_eq!(asked_mode(), 0);
        }
    }

    #[test]
    fn cpu_lifecycle_hand_out_read_land_release() {
        let desc = test_rgba_desc(64, 64, 7, 1);
        let shape = handle_shape(&placed_desc_key(&desc), 0).expect("console shape");
        let size = shape.layout().size;
        let range = Range {
            kind: Kind::Whole,
            texinfo: 0x1000,
            class: 0x2000,
            desc,
            first: 0,
            size,
            cpu_read: true,
            shifted: false,
            content: Some(Content { path: 0xABCD, index: 1 }),
        };
        let (handle, wants) = hand_out_asking(&range);
        assert!(is_handle(handle));
        assert!(wants);

        // Tile a known pattern into level 0.
        let mut tiled = vec![0u8; size as usize];
        let m0 = shape.layout().mips[0];
        let row = (m0.width * 4) as usize;
        let linear: Vec<u8> = (0..row * m0.height as usize).map(|i| (i.wrapping_mul(37) & 0xFF) as u8).collect();
        shape.layout().tile(&mut tiled, 0, 0, &linear, row, linear.len()).expect("tile");

        let dst = read_last_into(handle, 0, size);
        assert!(reads_pending(handle));

        // Split into two DirectStorage-style destination pieces.
        let half = (size as usize) / 2;
        let d1 = destination(dst as usize, half);
        let d2 = destination(dst as usize + half, size as usize - half);
        let (Destination::Buffer(h1), Destination::Buffer(h2)) = (d1, d2) else {
            panic!("expected transient buffer destinations");
        };
        unsafe {
            std::ptr::copy_nonoverlapping(tiled.as_ptr(), dst, half);
            h1.brought(half);
            std::ptr::copy_nonoverlapping(tiled.as_ptr().add(half), dst.add(half), size as usize - half);
            h2.brought(size as usize - half);
        }
        landed(Destination::Buffer(h1), true);
        assert!(reads_pending(handle));
        landed(Destination::Buffer(h2), true);
        assert!(!reads_pending(handle));

        // CPU image of level 0 was detiled bit-exact even without a GPU!
        let cpu = cpu_image(handle).expect("cpu_image");
        assert_eq!((cpu.width, cpu.height, cpu.depth), (64, 64, 1));
        assert_eq!(&*cpu.bytes, &linear);

        release(handle);
        // Drain any test ops left queued.
        let mut ops = OPS.lock().unwrap_or_else(|e| e.into_inner());
        ops.clear();
        OPS_COUNT.store(0, Ordering::Release);
    }

    /// Real RX 580 Vulkan GPU test (run by hand with `--ignored`):
    /// verifies `Kind::Whole`, `Kind::InPlace` growth (`vkCmdCopyImage` kept mips +
    /// `vkCmdCopyBufferToImage` new mips), BC7 small-top-mip support, and bit-exact
    /// texel readback from the uploaded Vulkan images.
    #[test]
    #[ignore]
    fn gpu_mip_events_stage1_upload_and_inplace_copy_bit_exact() {
        let gpu = Gpu::open().expect("open Vulkan GPU");
        set_test_gpu(Some(Arc::downgrade(&gpu)));
        ACTIVE_MODE.store(1, Ordering::Release);

        // Helper to submit recorded mip ops and wait for completion.
        let submit_and_wait = |gpu: &Arc<Gpu>| -> Option<MipBatch> {
            let prepared = prepare_ops(gpu)?;
            let d = &gpu.device;
            let pool = unsafe {
                d.create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family),
                    None,
                )
            }
            .expect("cmd pool");
            let cmd = unsafe {
                d.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(1),
                )
            }
            .expect("alloc cmd")[0];
            let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }.expect("fence");
            unsafe {
                d.begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .expect("begin");
            }
            let batch = unsafe { record_ops(d, cmd, 1, prepared) };
            unsafe {
                d.end_command_buffer(cmd).expect("end");
                let info = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                crate::copy_backing::submit(gpu, &info, fence).expect("submit");
                d.wait_for_fences(&[fence], true, u64::MAX).expect("wait fence");
                d.destroy_fence(fence, None);
                d.destroy_command_pool(pool, None);
            }
            batch
        };

        // Helper to read back a single mip level of an Image into a Vec<u8>.
        let readback_mip = |gpu: &Arc<Gpu>, image: &Image, mip: u32, width: u32, height: u32, bpp: usize| -> Vec<u8> {
            let bytes = width as usize * height as usize * bpp;
            let dst = VkBuffer::new(gpu, bytes as u64, Placement::Mapped).expect("readback buf");
            let d = &gpu.device;
            let pool = unsafe {
                d.create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family),
                    None,
                )
            }
            .expect("pool");
            let cmd = unsafe {
                d.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(1),
                )
            }
            .expect("cmd")[0];
            let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }.expect("fence");
            unsafe {
                d.begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .expect("begin");
                let region = [vk::BufferImageCopy {
                    buffer_offset: 0,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: mip,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    image_offset: vk::Offset3D::default(),
                    image_extent: vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    },
                }];
                d.cmd_copy_image_to_buffer(cmd, image.image, vk::ImageLayout::GENERAL, dst.handle, &region);
                d.end_command_buffer(cmd).expect("end");
                let info = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                crate::copy_backing::submit(gpu, &info, fence).expect("submit");
                d.wait_for_fences(&[fence], true, u64::MAX).expect("wait");
                d.destroy_fence(fence, None);
                d.destroy_command_pool(pool, None);
                let ptr = dst.mapping().expect("mapped").as_ptr().cast::<u8>();
                std::slice::from_raw_parts(ptr, bytes).to_vec()
            }
        };

        // 1. InPlace 64x64 RGBA8 (7 mips): start at first=2 (16x16..1x1), then grow to first=0!
        let desc = test_rgba_desc(64, 64, 7, 1);
        let full_shape = handle_shape(&placed_desc_key(&desc), 0).expect("shape 0");
        let full_size = full_shape.layout().size;
        let mut full_tiled = vec![0u8; full_size as usize];
        let mut expected_mips: Vec<Vec<u8>> = Vec::new();
        for mip in 0..7u32 {
            let m = full_shape.layout().mips[mip as usize];
            let row = (m.width * 4) as usize;
            let data: Vec<u8> = (0..row * m.height as usize)
                .map(|i| ((i.wrapping_mul(17) ^ (mip as usize * 53 + 11)) & 0xFF) as u8)
                .collect();
            full_shape
                .layout()
                .tile(&mut full_tiled, mip, 0, &data, row, data.len())
                .expect("tile");
            expected_mips.push(data);
        }

        let range = Range {
            kind: Kind::InPlace,
            texinfo: 0x3000,
            class: 0x4000,
            desc,
            first: 2,
            size: full_size,
            cpu_read: false,
            shifted: false,
            content: None,
        };
        let handle = hand_out(&range);
        let coarse_len = full_shape.layout().bytes_from(2);
        let dst = read_last_into(handle, 0, coarse_len);
        let d = destination(dst as usize, coarse_len as usize);
        let Destination::Buffer(h) = d else { panic!("expected buffer") };
        unsafe { std::ptr::copy_nonoverlapping(full_tiled.as_ptr(), dst, coarse_len as usize) };
        h.brought(coarse_len as usize);
        landed(Destination::Buffer(h), true);

        let batch1 = submit_and_wait(&gpu).expect("batch1");
        assert!(batch1.wrote_cmd);
        let (_, shape1, hosted1) = batch1.shows.last().expect("shows1");
        assert_eq!(shape1.base, 2);
        let img1 = hosted1.image().expect("img1");
        // Verify coarse mip 2 (image mip 0: 16x16) and mip 3 (image mip 1: 8x8) are bit-exact!
        assert_eq!(readback_mip(&gpu, &img1, 0, 16, 16, 4), expected_mips[2]);
        assert_eq!(readback_mip(&gpu, &img1, 1, 8, 8, 4), expected_mips[3]);

        // 2. Grow InPlace from first=2 to first=0 (uploads mips 0..2, GPU-copies mips 2..7 from img1!).
        assert!(set_levels(handle, 0));
        let fine_off = coarse_len;
        let fine_len = full_size - coarse_len;
        let dst2 = read_last_into(handle, fine_off, fine_len);
        let d2 = destination(dst2 as usize, fine_len as usize);
        let Destination::Buffer(h2) = d2 else { panic!("expected buffer2") };
        unsafe {
            std::ptr::copy_nonoverlapping(
                full_tiled.as_ptr().add(fine_off as usize),
                dst2,
                fine_len as usize,
            );
        }
        h2.brought(fine_len as usize);
        landed(Destination::Buffer(h2), true);

        let batch2 = submit_and_wait(&gpu).expect("batch2");
        assert!(batch2.wrote_cmd);
        let (_, shape2, hosted2) = batch2.shows.last().expect("shows2");
        assert_eq!(shape2.base, 0);
        let img2 = hosted2.image().expect("img2");
        // Both newly uploaded mips (0, 1) AND GPU-copied kept mips (2, 3, 6) must be bit-exact!
        assert_eq!(readback_mip(&gpu, &img2, 0, 64, 64, 4), expected_mips[0]);
        assert_eq!(readback_mip(&gpu, &img2, 1, 32, 32, 4), expected_mips[1]);
        assert_eq!(readback_mip(&gpu, &img2, 2, 16, 16, 4), expected_mips[2]);
        assert_eq!(readback_mip(&gpu, &img2, 3, 8, 8, 4), expected_mips[3]);
        assert_eq!(readback_mip(&gpu, &img2, 6, 1, 1, 4), expected_mips[6]);

        release(handle);
        drop(batch1);
        drop(batch2);
        shutdown_gpu_state();
        set_test_gpu(None);
    }

    #[test]
    fn kept_cap_parsing_and_vram_limit() {
        assert_eq!(parse_kept_cap(None), None);
        assert_eq!(parse_kept_cap(Some("")), None);
        assert_eq!(parse_kept_cap(Some("abc")), None);
        assert_eq!(parse_kept_cap(Some("0")), Some(0));
        assert_eq!(parse_kept_cap(Some(" 128 ")), Some(128 << 20));
        assert_eq!(parse_kept_cap(Some("256")), Some(256 << 20));

        let cap = 128 << 20;
        // Mode 1 (Stage 1) keeps nothing regardless of cap or free VRAM.
        assert_eq!(effective_kept_limit(1, cap, 2048 << 20, 0), 0);
        // Mode 2 with plenty of VRAM headroom uses the configured cap.
        assert_eq!(effective_kept_limit(2, cap, 2048 << 20, 64 << 20), cap);
        // Mode 2 with VRAM room just above reserve shrinks limit smoothly.
        assert_eq!(
            effective_kept_limit(2, cap, VRAM_RESERVE_BYTES + (40 << 20), 64 << 20),
            40 << 20
        );
        // Mode 2 under VRAM reserve sheds deficit from current kept bytes.
        assert_eq!(
            effective_kept_limit(2, cap, VRAM_RESERVE_BYTES - (30 << 20), 80 << 20),
            50 << 20
        );
        // Severe VRAM pressure drops kept limit all the way to 0.
        assert_eq!(
            effective_kept_limit(2, cap, VRAM_RESERVE_BYTES - (200 << 20), 80 << 20),
            0
        );
    }

    #[test]
    fn store_hit_lru_eviction_and_vram_pressure() {
        let desc = test_rgba_desc(64, 64, 7, 1);
        let key = placed_desc_key(&desc);
        let rd = ResourceDesc::from_words(&key);
        let mut store = Store::default();

        let n1 = Name { path: 1, index: 10, first: 0 };
        let n2 = Name { path: 1, index: 20, first: 0 };
        let n3 = Name { path: 1, index: 30, first: 0 };
        let h1 = Hosted::for_test_bytes(rd, 40 << 20);
        let h2 = Hosted::for_test_bytes(rd, 40 << 20);
        let h3 = Hosted::for_test_bytes(rd, 40 << 20);

        let cap = 80 << 20;
        let ample_room = 2048 << 20;

        assert!(store.enter(n1, key, &h1));
        // Hit while still shown (users 1 -> 2 -> 1 -> 0).
        let shown_hit = store.find(n1, &key, 0).expect("hit while shown");
        assert!(Arc::ptr_eq(&shown_hit, &h1));
        store.release(n1, &h1, 2, cap, 1, ample_room);
        assert_eq!(store.kept_bytes, 0, "still 1 active user");
        store.release(n1, &h1, 2, cap, 1, ample_room);
        assert_eq!(store.kept_bytes, 40 << 20, "moved to kept after last user released");

        // Hit from kept moves it back to shown and removes from kept_bytes.
        let kept_hit = store.find(n1, &key, 0).expect("hit from kept");
        assert!(Arc::ptr_eq(&kept_hit, &h1));
        assert_eq!(store.kept_bytes, 0);
        store.release(n1, &h1, 2, cap, 2, ample_room);
        assert_eq!(store.kept_bytes, 40 << 20);

        // Add n2 (total 80 MiB == cap), then n3 (120 MiB > 80 MiB cap): n1 evicted LRU!
        assert!(store.enter(n2, key, &h2));
        store.release(n2, &h2, 2, cap, 3, ample_room);
        assert_eq!(store.kept_bytes, 80 << 20);

        assert!(store.enter(n3, key, &h3));
        store.release(n3, &h3, 2, cap, 4, ample_room);
        assert_eq!(store.kept_bytes, 80 << 20);
        assert!(store.find(n1, &key, 0).is_none(), "n1 evicted oldest");
        assert!(store.by_name.contains_key(&n2));
        assert!(store.by_name.contains_key(&n3));

        // VRAM pressure drops room below reserve -> trims kept down to 0!
        store.trim_with(2, cap, 5, VRAM_RESERVE_BYTES - (100 << 20), true);
        assert_eq!(store.kept_bytes, 0);
        assert!(store.by_name.is_empty());
    }

    #[test]
    fn reclaim_kept_drains_unused_mip_textures_and_reports_bytes() {
        let desc = test_rgba_desc(64, 64, 7, 1);
        let key = placed_desc_key(&desc);
        let rd = ResourceDesc::from_words(&key);
        let mut store = Store::default();
        let n1 = Name { path: 77, index: 1, first: 0 };
        let n2 = Name { path: 77, index: 2, first: 0 };
        let h1 = Hosted::for_test_bytes(rd, 16 << 20);
        let h2 = Hosted::for_test_bytes(rd, 24 << 20);
        assert!(store.enter(n1, key, &h1));
        assert!(store.enter(n2, key, &h2));
        // n1 is still actively shown (users == 1); n2 is released into kept.
        store.release(n2, &h2, 2, 128 << 20, 1, 2048 << 20);
        assert_eq!(store.kept_bytes, 24 << 20);
        let (dropped, freed) = store.drain_kept();
        assert_eq!(dropped.len(), 1);
        assert_eq!(freed, 24 << 20);
        assert_eq!(store.kept_bytes, 0);
        assert!(store.by_name.contains_key(&n1), "active texture stays");
        assert!(!store.by_name.contains_key(&n2), "kept texture reclaimed");
    }

    #[test]
    fn stage1_mode_keeps_nothing() {
        let desc = test_rgba_desc(64, 64, 7, 1);
        let key = placed_desc_key(&desc);
        let rd = ResourceDesc::from_words(&key);
        let mut store = Store::default();
        let n1 = Name { path: 9, index: 1, first: 0 };
        let h1 = Hosted::for_test_bytes(rd, 16 << 20);
        assert!(store.enter(n1, key, &h1));
        store.release(n1, &h1, 1, 128 << 20, 1, 2048 << 20);
        assert_eq!(store.kept_bytes, 0);
        assert!(store.by_name.is_empty());
    }

    /// Real RX 580 Vulkan GPU test for Stage 2 (run by hand with `--ignored`):
    /// uploads a named texture, releases its handle (entering kept cache),
    /// re-requests the same `(path, index, first)` and verifies `wants_reads == false`
    /// (zero disk read / zero upload) and that `prepare_ops` immediately serves the
    /// already-GPU-finished image via `ready_shows`.
    #[test]
    #[ignore]
    fn gpu_mip_events_stage2_kept_cache_hit_and_cap() {
        let gpu = Gpu::open().expect("open Vulkan GPU");
        set_test_gpu(Some(Arc::downgrade(&gpu)));
        ACTIVE_MODE.store(2, Ordering::Release);

        let desc = test_rgba_desc(64, 64, 7, 1);
        let shape = handle_shape(&placed_desc_key(&desc), 0).expect("shape");
        let size = shape.layout().size;
        let mut tiled = vec![0u8; size as usize];
        let m0 = shape.layout().mips[0];
        let row = (m0.width * 4) as usize;
        let data: Vec<u8> = (0..row * m0.height as usize)
            .map(|i| ((i.wrapping_mul(29) + 7) & 0xFF) as u8)
            .collect();
        shape.layout().tile(&mut tiled, 0, 0, &data, row, data.len()).expect("tile");

        let range = Range {
            kind: Kind::Whole,
            texinfo: 0x5000,
            class: 0x6000,
            desc,
            first: 0,
            size,
            cpu_read: false,
            shifted: false,
            content: Some(Content { path: 0xCAFE_BABE, index: 42 }),
        };

        // First load: miss -> wants_reads == true.
        let (h1, wants1) = hand_out_asking(&range);
        assert!(wants1);
        let dst = read_last_into(h1, 0, size);
        let Destination::Buffer(hold) = destination(dst as usize, size as usize) else {
            panic!("expected buffer");
        };
        unsafe { std::ptr::copy_nonoverlapping(tiled.as_ptr(), dst, size as usize) };
        hold.brought(size as usize);
        landed(Destination::Buffer(hold), true);

        // Execute upload on RX 580 and mark finished.
        let prepared = prepare_ops(&gpu).expect("prepared1");
        let d = &gpu.device;
        let pool = unsafe {
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family),
                None,
            )
        }
        .expect("pool");
        let cmd = unsafe {
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            )
        }
        .expect("cmd")[0];
        let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }.expect("fence");
        unsafe {
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .expect("begin");
        }
        let batch = unsafe { record_ops(d, cmd, 1, prepared) }.expect("batch1");
        unsafe {
            d.end_command_buffer(cmd).expect("end");
            let info = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            crate::copy_backing::submit(&gpu, &info, fence).expect("submit");
            d.wait_for_fences(&[fence], true, u64::MAX).expect("wait");
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
        }
        let (_, _, hosted1) = batch.shows.last().expect("shows1");
        hosted1.finished.store(true, Ordering::Release);
        let img1_raw = hosted1.image().expect("img1").image;

        // Release h1: texture enters kept cache!
        release(h1);
        assert!(KEPT_BYTES_NOW.load(Ordering::Relaxed) > 0, "texture kept in cache");

        // Second request for identical content: HIT -> wants_reads == false!
        let kept_before = FROM_KEPT.load(Ordering::Relaxed);
        let (h2, wants2) = hand_out_asking(&range);
        assert!(!wants2, "second request must hit kept cache with zero disk reads");
        assert_eq!(FROM_KEPT.load(Ordering::Relaxed), kept_before + 1);
        not_read(size);
        issued(h2);

        // prepare_ops should classify the kept hit directly into `ready_shows` with zero GPU copy ops!
        let prepared2 = prepare_ops(&gpu).expect("prepared2");
        assert!(prepared2.ops.is_empty(), "zero GPU upload/copy ops on kept hit");
        assert_eq!(prepared2.ready_shows.len(), 1);
        assert_eq!(
            prepared2.ready_shows[0].2.image().expect("img2").image,
            img1_raw,
            "same VkImage reused without re-upload"
        );

        release(h2);
        drop(batch);
        shutdown_gpu_state();
        set_test_gpu(None);
    }

    #[test]
    fn loaded_rows_survive_placement_and_object_invalidation() {
        let desc = test_rgba_desc(32, 32, 6, 1);
        let shape = handle_shape(&placed_desc_key(&desc), 0).expect("shape");
        let size = shape.layout().size;
        let mut tiled = vec![0u8; size as usize];
        let m0 = shape.layout().mips[0];
        let row = (m0.width * 4) as usize;
        let linear0: Vec<u8> = (0..row * m0.height as usize)
            .map(|i| ((i.wrapping_mul(41) + 3) & 0xFF) as u8)
            .collect();
        shape.layout().tile(&mut tiled, 0, 0, &linear0, row, linear0.len()).expect("tile");

        let prefix_len = 256usize.min(tiled.len());
        let h = hand_out_loaded(&Loaded {
            texture: 0x7000,
            desc,
            memory: tiled.as_ptr() as usize,
            size,
            row_prefix_len: prefix_len,
        });
        assert!(is_handle(h));
        assert!(is_loaded(h));

        // Original row prefix survives placement even without a GPU image.
        let p = placed_row_prefix(h, prefix_len).expect("row prefix");
        assert_eq!(&*p, &tiled[..prefix_len]);
        // Request longer than prefix returns None.
        assert!(placed_row_prefix(h, prefix_len + 4).is_none());

        // Short placement supplies all its original bytes even if caller asks for more.
        let short_h = hand_out_loaded(&Loaded {
            texture: 0x7001,
            desc,
            memory: tiled.as_ptr() as usize,
            size: 64,
            row_prefix_len: 128,
        });
        let sp = placed_row_prefix(short_h, 128).expect("short prefix");
        assert_eq!(&*sp, &tiled[..64]);
        field_names(short_h, false);
        assert!(!is_loaded(short_h), "released immediately when unnamed");

        // level_image reads from unsent CPU levels bit-exact!
        let img0 = level_image(h, 0).expect("level 0");
        assert_eq!((img0.width, img0.height, img0.depth), (32, 32, 1));
        assert_eq!(&*img0.bytes, &linear0);

        // memory_start retiles the requested prefix bit-exact for level 0 bytes!
        let rebuilt = memory_start(h, size as usize).expect("memory_start");
        let mut roundtrip = vec![0u8; linear0.len()];
        shape.layout().detile(&rebuilt, 0, 0, &mut roundtrip, row, linear0.len()).expect("detile rebuilt");
        assert_eq!(roundtrip, linear0);

        // Mark field active, then clear it -> releases handle.
        field_names(h, true);
        assert!(is_loaded(h));
        field_names(h, false);
        assert!(!is_loaded(h));
    }

    /// Real RX 580 Vulkan GPU test for Stage 3 (run by hand with `--ignored`):
    /// places a loaded texture, uploads it to Vulkan, clears `unsent` (marking
    /// `sent = true`), and reads level 0 back from the GPU via `level_image`
    /// verifying bit-exact match.
    #[test]
    #[ignore]
    fn gpu_mip_events_stage3_loaded_upload_and_card_readback() {
        let gpu = Gpu::open().expect("open Vulkan GPU");
        set_test_gpu(Some(Arc::downgrade(&gpu)));
        ACTIVE_MODE.store(3, Ordering::Release);

        let desc = test_rgba_desc(64, 64, 7, 1);
        let shape = handle_shape(&placed_desc_key(&desc), 0).expect("shape");
        let size = shape.layout().size;
        let mut tiled = vec![0u8; size as usize];
        let m0 = shape.layout().mips[0];
        let row = (m0.width * 4) as usize;
        let linear0: Vec<u8> = (0..row * m0.height as usize)
            .map(|i| ((i.wrapping_mul(59) ^ 0xA5) & 0xFF) as u8)
            .collect();
        shape.layout().tile(&mut tiled, 0, 0, &linear0, row, linear0.len()).expect("tile");

        let h = hand_out_loaded(&Loaded {
            texture: 0x8000,
            desc,
            memory: tiled.as_ptr() as usize,
            size,
            row_prefix_len: 128,
        });
        field_names(h, true);
        assert!(is_loaded(h));

        // Before GPU submit: level_image serves straight from unsent staging buffer!
        let from_upload = level_image(h, 0).expect("level_image from unsent staging");
        assert_eq!(&*from_upload.bytes, &linear0);

        // Submit upload to RX 580 and wait.
        let prepared = prepare_ops(&gpu).expect("prepared");
        let d = &gpu.device;
        let pool = unsafe {
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family),
                None,
            )
        }
        .expect("pool");
        let cmd = unsafe {
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            )
        }
        .expect("cmd")[0];
        let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }.expect("fence");
        unsafe {
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .expect("begin");
        }
        let batch = unsafe { record_ops(d, cmd, 1, prepared) }.expect("batch");
        unsafe {
            d.end_command_buffer(cmd).expect("end");
            let info = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            crate::copy_backing::submit(&gpu, &info, fence).expect("submit");
            d.wait_for_fences(&[fence], true, u64::MAX).expect("wait");
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
        }

        // Simulate retirement: clear `unsent`, set `sent = true`.
        mark_loaded_sent(&[h]);

        // After retirement: level_image reads back directly from the RX 580 VkImage!
        let from_card = level_image(h, 0).expect("level_image from RX 580 card");
        assert_eq!((from_card.width, from_card.height, from_card.depth), (64, 64, 1));
        assert_eq!(&*from_card.bytes, &linear0, "GPU readback must match original texels bit-exact");

        field_names(h, false);
        assert!(!is_loaded(h));
        drop(batch);
        shutdown_gpu_state();
        set_test_gpu(None);
    }

    #[test]
    fn transfer_hazard_tracker_orders_chained_copies_and_same_image_uploads() {
        const A: usize = 0x1000;
        const B: usize = 0x2000;
        const C: usize = 0x3000;
        const D: usize = 0x4000;

        // 1. Disjoint uploads need no barrier between them.
        let mut t = TransferHazardTracker::default();
        assert!(!t.before_upload(A));
        assert!(!t.before_upload(B));

        // 2. Chained in-place growth in one batch: Upload(A) -> Copy(A->B) -> Copy(B->C)
        // requires a barrier before Copy(A->B) AND before Copy(B->C) (RAW on B!).
        let mut t = TransferHazardTracker::default();
        assert!(!t.before_upload(A));
        assert!(t.before_copy(A, B), "RAW barrier required after Upload(A) before Copy(A->B)");
        assert!(t.before_copy(B, C), "RAW barrier required after Copy(A->B) before Copy(B->C)");
        assert!(!t.before_upload(D), "unrelated image D needs no barrier");

        // 3. Repeated upload to the same image (or upload after copy into the same image)
        // requires a WAW barrier.
        let mut t = TransferHazardTracker::default();
        assert!(!t.before_upload(A));
        assert!(t.before_upload(A), "WAW barrier required before second Upload(A)");
        assert!(!t.before_copy(C, B));
        assert!(t.before_upload(B), "WAW barrier required before Upload(B) after Copy(C->B)");

        // 4. Upload overwriting an image just read by a Copy requires a WAR barrier.
        let mut t = TransferHazardTracker::default();
        assert!(!t.before_copy(A, B));
        assert!(t.before_upload(A), "WAR barrier required before Upload(A) after Copy(A->B)");

        // 5. Completely disjoint copies need no barrier.
        let mut t = TransferHazardTracker::default();
        assert!(!t.before_copy(A, B));
        assert!(!t.before_copy(C, D));
    }
}
