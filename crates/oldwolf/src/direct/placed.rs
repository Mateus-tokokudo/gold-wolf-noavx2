use std::{
    sync::{
        Arc, LazyLock, Mutex, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard,
        mpsc::{self, Receiver, SyncSender, TryRecvError},
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Instant,
};

use anyhow::{Context, Result, ensure};
use ash::vk;
use victory_formats::texture::{Dimension, Layout, Swizzle, TextureDesc};

use crate::{
    com::{Header, Ref},
    guest::{core_memory::readers::{InUse, for_a_copy}, mapped},
    image::Image,
    memory::{Buffer, Placement},
    record::{BufferSpan, Recording},
    shader_layout::ComputeProgram,
};

use super::{
    Allocation, Device, HeapProperties, RESOURCE_METHODS, Resource, ResourceDesc, This, descriptors::FastMap,
    extents::Extents, tails::{Tail, Tails, Window},
};

mod stays;
pub(super) mod swap;

const SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_detile.spv"));

pub(super) fn console_texture(desc: &ResourceDesc) -> Result<victory_formats::texture::Texture> {
    let dimension = match desc.dimension {
        2 => Dimension::Tex1d,
        3 => Dimension::Tex2d,
        4 => Dimension::Tex3d,
        _ => anyhow::bail!("invalid console texture dimension {}", desc.dimension),
    };
    let swizzle = match desc.layout {
        0 if dimension == Dimension::Tex1d => Swizzle::LINEAR,
        0 if desc.flags & 2 != 0 => Swizzle::SW_64KB_Z_X,
        0 if desc.flags & 1 != 0 => Swizzle::SW_64KB_R_X,
        0 => Swizzle::SW_4KB_S,
        1 => Swizzle::LINEAR,
        0x100..=0x1ff => Swizzle(desc.layout & 0xff),
        _ => anyhow::bail!("unknown console texture layout {:#x}", desc.layout),
    };
    victory_formats::texture::Texture::new(&TextureDesc {
        dimension,
        width: u32::try_from(desc.width)?,
        height: desc.height,
        depth_or_array: u32::from(desc.depth_or_array_size),
        mips: u32::from(desc.mip_levels),
        format: desc.format,
        samples: desc.sample_count,
        swizzle,
    })
    .map_err(|error| anyhow::anyhow!("console texture layout: {error:?}"))
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct AllocationInfo {
    pub(super) size: u64,
    alignment: u64,
}

impl AllocationInfo {
    pub(super) fn for_resource(desc: &ResourceDesc) -> Option<Self> {
        Self::for_resources(std::slice::from_ref(desc))
    }

    fn for_resources(descs: &[ResourceDesc]) -> Option<Self> {
        Self::place(descs.iter(), |_, _| ())
    }

    /// Resources one after another; `each` learns where every one goes.
    fn place<'a>(
        descs: impl Iterator<Item = &'a ResourceDesc>,
        mut each: impl FnMut(usize, AllocationInfo1),
    ) -> Option<Self> {
        let mut size = 0u64;
        let mut alignment = 0u64;
        for (i, desc) in descs.enumerate() {
            let (bytes, minimum) = if desc.dimension == 1 {
                (desc.width, super::BUFFER_PLACEMENT_ALIGNMENT)
            } else {
                let texture = console_texture(desc).ok()?;
                (texture.size, texture.alignment)
            };
            let align = desc.alignment.max(minimum);
            if bytes == 0 || !align.is_power_of_two() {
                return None;
            }
            let offset = size.checked_next_multiple_of(align)?;
            let padded = bytes.checked_next_multiple_of(align)?;
            each(i, AllocationInfo1 { offset, alignment: align, size: padded });
            size = offset.checked_add(padded)?;
            alignment = alignment.max(align);
        }
        Some(Self { size, alignment })
    }
}

/// Where one resource goes in [`allocation_info2`]'s placement.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct AllocationInfo1 {
    offset: u64,
    alignment: u64,
    size: u64,
}

/// `D3D12_RESOURCE_DESC1`: the plain description, then a sampler feedback
/// mip region not needed for sizes.
#[repr(C)]
pub(super) struct ResourceDesc1 {
    desc: ResourceDesc,
    _mip_region: [u32; 3],
}
const _: () = assert!(size_of::<ResourceDesc1>() == 72);

/// Device slot 108 (0x360): [`allocation_info`] for newer descriptions,
/// also telling where each resource goes.
pub(super) unsafe extern "system" fn allocation_info2(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    raw: *const ResourceDesc1,
    each: *mut AllocationInfo1,
) -> *mut AllocationInfo {
    let descs = if raw.is_null() || count == 0 {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(raw, count as usize) }
    };
    let total = AllocationInfo::place(descs.iter().map(|d| &d.desc), |i, info| {
        if !each.is_null() {
            // SAFETY: the title passes room for `count` entries.
            unsafe { each.add(i).write(info) };
        }
    });
    if total.is_none() {
        eprintln!("oldwolf GetResourceAllocationInfo2 failed | slot=108 count={count}");
    }
    if !out.is_null() {
        unsafe {
            out.write(total.unwrap_or(AllocationInfo { size: u64::MAX, alignment: 0 }))
        };
    }
    out
}

// Win64 returns this 16-byte aggregate by a hidden first pointer.
pub(super) unsafe extern "system" fn allocation_info(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    raw: *const ResourceDesc,
) -> *mut AllocationInfo {
    let valid = if count == 0 {
        Some(AllocationInfo {
            size: 0,
            alignment: super::BUFFER_PLACEMENT_ALIGNMENT,
        })
    } else if !raw.is_null() {
        let descs = unsafe { std::slice::from_raw_parts(raw, count as usize) };
        for desc in descs {
            super::descriptors::census(25, Some(desc), std::ptr::null());
        }
        AllocationInfo::for_resources(descs)
    } else {
        None
    };
    if !out.is_null() {
        unsafe {
            out.write(valid.unwrap_or(AllocationInfo {
                size: u64::MAX,
                alignment: 0,
            }))
        };
    }
    static LOGGED: AtomicBool = AtomicBool::new(false);
    if let Some(info) = valid {
        if !LOGGED.swap(true, Ordering::Relaxed) {
            println!(
                "oldwolf allocation info | slot=25 count={count} bytes={} alignment={:#x}",
                info.size, info.alignment
            );
        }
    } else {
        eprintln!("oldwolf GetResourceAllocationInfo failed | slot=25 count={count}");
    }
    out
}

pub(super) unsafe fn verify_allocation(
    this: This,
    color: ResourceDesc,
    buffer: ResourceDesc,
) -> Result<()> {
    type Query = unsafe extern "system" fn(
        *mut AllocationInfo,
        This,
        u32,
        u32,
        *const ResourceDesc,
    ) -> *mut AllocationInfo;
    let query: Query = unsafe { super::abi_method(this, 25) };
    let texture = ResourceDesc {
        width: 7,
        height: 5,
        format: 61,
        layout: 0x105,
        flags: 0,
        alignment: 4096,
        ..color
    };
    let buffer = ResourceDesc {
        width: 65537,
        ..buffer
    };
    let mut info = AllocationInfo {
        size: 0,
        alignment: 0,
    };
    let returned = unsafe { query(&mut info, this, 1, 1, &texture) };
    ensure!(
        returned == &raw mut info && info.size == 4096 && info.alignment == 4096,
        "slot 25 did not return the retail 4 KiB texture footprint"
    );
    unsafe { query(&mut info, this, 1, 2, [texture, buffer].as_ptr()) };
    ensure!(
        info.size == 3 * 65536 && info.alignment == 65536,
        "slot 25 did not align the buffer after the 4 KiB texture"
    );
    println!(
        "oldwolf slot 25 verified | hidden return pointer | texture=4096/4096 packed=196608/65536"
    );
    Ok(())
}

pub(super) static UPLOAD_PARTS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];

pub(super) struct Texture {
    pub(super) resource: Ref<Resource>,
    pub(super) desc: ResourceDesc,
    pub(super) meta: crate::image::ImageMeta,
    address: u64,
    layout: Layout,
    source_bytes: u64,
    mip_base: u32,
    resident_base: std::sync::atomic::AtomicU32,
    mip_stamps: Mutex<Vec<Option<Arc<crate::copy_backing::write_watch::RangeStamp>>>>,
    sampled_source: Mutex<Option<PendingSource>>,
    first: u32,
    last: u32,
    /// Resident GPU image (None until materialized on first use or after eviction).
    resident: Mutex<Option<Arc<Image>>>,
    is_resident: AtomicBool,
    last_used_frame: AtomicU64,
    /// When [`Self::quiet_for`] was first asked. 0: never.
    quiet_since: AtomicU64,
    last_refresh_frame: AtomicU64,
    queued: AtomicBool,
    publication: Mutex<Option<(Arc<AtomicU64>, u64)>>,
    uploads: AtomicU64,
    /// Of those the ones the card is done with.
    uploads_done: AtomicU64,
    /// Views that wait for that (`SLOTS_HOLD`), and how many show its image
    /// though they are of another texture.
    told: Mutex<Vec<std::sync::Weak<super::descriptors::View>>>,
    tells: AtomicBool,
    frozen: std::sync::atomic::AtomicU32,
    /// New bytes came meanwhile.
    put_off: AtomicBool,
    /// How often its image got another picture while it stood in.
    thaws: std::sync::atomic::AtomicU32,
    native_contents: AtomicBool,
    /// Content fingerprint at the last upload (0: none): the title writes
    /// some textures with the CPU after first use (the UI's glyph cache),
    /// which no event tells.
    fingerprint: AtomicU64,
    write_stamp: Mutex<Option<Arc<crate::copy_backing::write_watch::RangeStamp>>>,
    /// Core memory: the watch over its bytes in a core section; detiled from
    /// the section only when it says they were written (`core_textures`).
    core_watch: OnceLock<Option<Arc<crate::guest::core_textures::Watch>>>,
    can_alias: bool,
    has_alias: AtomicBool,
    alias_gen: AtomicU64,
    alias_state: Mutex<Option<std::sync::Weak<super::GuestImageState>>>,
    live_id: u64,
    pub(super) ahead: Ahead,
    /// In the list of those made anew in front of the next segment.
    renewing: AtomicBool,
    /// In the line of those on the screen (`CORE2_SEEN_FIRST`), beside `queued`
    /// for the line of those made ahead: it can stand in both.
    seen: AtomicBool,
    /// Its small levels, for the time it has no image (`TEXTURE_TAILS`).
    tail: OnceLock<Arc<Tail>>,
    /// Its image was filled when its memory had nothing but zeros at the start,
    /// where the small levels lie, and no shader has sampled it since.
    empty: AtomicBool,
    /// `TEXTURE_HEAL`: what [`Texture::spots`] of its bytes came to when they
    /// were copied (0: not looked at), when that was, and that they are to be
    /// copied again whatever the watches say.
    copied: AtomicU64,
    copied_at: AtomicU64,
    /// Its last copy failed: the title has no memory there, most of the time.
    copy_failed: std::sync::atomic::AtomicBool,
    again: AtomicBool,
    /// Something was put into the image it has now. `uploads` counts those of
    /// images thrown out as well.
    filled: AtomicBool,
    /// Its copy found no memory behind it, see [`Missing`].
    missing: Mutex<Option<Missing>>,
    /// Counts the writes to the bytes of its tail alone, when `core_watch`
    /// could not be had for all of it (`TEXTURE_HEAL`).
    tail_bytes: OnceLock<Arc<crate::guest::core_textures::Watch>>,
    /// How many bytes from its start the tail reads; 0 when nobody has asked.
    tail_size: AtomicU64,
    /// Hears of loads when it has no `core_watch` (`TEXTURE_WRITTEN`).
    ear: OnceLock<Arc<crate::guest::core_textures::Watch>>,
    /// The frame in which such a load was last heard of, 0 when never.
    loaded_at: AtomicU64,
    /// The frame it last got new bytes in front of a segment, times eight, and
    /// how often in it (`TEXTURE_AT_SEGMENT`).
    pieces: AtomicU64,
    /// Its core watch alone says what was written there, and `publication` only
    /// what was mapped (`TEXTURE_OWN_WRITES`).
    by_watch: AtomicBool,
    /// When a shader first sampled it without an image, see [`Wait`].
    pub(super) wait: Wait,
}

/// Where a texture stands with `CORE2_IMAGES_AHEAD`.
#[derive(Default)]
pub(super) struct Ahead(std::sync::atomic::AtomicU8, std::sync::atomic::AtomicU8);

/// Bytes of images made ahead that no shader has sampled so far.
static AHEAD_HELD: AtomicU64 = AtomicU64::new(0);

impl Ahead {
    const NEW: u8 = 0;
    const MET: u8 = 1;
    const MADE: u8 = 2;
    const DONE: u8 = 3;
    /// Made, not sampled so far, and no longer counted.
    const FORGOTTEN: u8 = 4;
    /// Made and thrown out without a shader ever sampling it.
    const WASTED: u8 = 5;

    /// Met in a heap no shader looks into, where the title makes descriptors
    /// to copy them later.
    pub(super) const IN_HEAP: u8 = 1;
    /// Met in a table a shader can look into.
    pub(super) const IN_TABLE: u8 = 2;

    /// Where the title wrote its descriptor, both when it did both.
    pub(super) fn met_in(&self, place: u8) {
        if self.1.load(Ordering::Relaxed) & place == 0 {
            self.1.fetch_or(place, Ordering::Relaxed);
        }
    }

    /// As a place in [`AHEAD_BY`]: table, heap, both.
    fn place(&self) -> usize {
        match self.1.load(Ordering::Relaxed) {
            Self::IN_HEAP => 1,
            0 | Self::IN_TABLE => 0,
            _ => 2,
        }
    }

    /// Why a texture a shader has just sampled had no image, as a place in
    /// `ahead::MISSED`: nobody met it before, it was met and not made in time,
    /// it had been sampled and was thrown out since, or (4) it was made ahead
    /// and thrown out too early.
    pub(super) fn missed(&self) -> usize {
        match self.0.load(Ordering::Relaxed) {
            Self::NEW => 0,
            Self::MET => 1,
            Self::WASTED => 4,
            _ => 2,
        }
    }

    /// Whether its image was made ahead and no shader has sampled it.
    pub(super) fn unused(&self) -> bool {
        matches!(self.0.load(Ordering::Relaxed), Self::MADE | Self::FORGOTTEN)
    }

    /// It no longer counts as held, sampled or not. True if it did.
    pub(super) fn forget(&self, bytes: u64) -> bool {
        let held = self.0.compare_exchange(Self::MADE, Self::FORGOTTEN, Ordering::AcqRel, Ordering::Relaxed).is_ok();
        if held {
            AHEAD_HELD.fetch_sub(bytes, Ordering::Relaxed);
        }
        held
    }

    /// Its image is gone. True when no shader ever sampled it.
    fn left(&self, bytes: u64) -> bool {
        self.forget(bytes);
        if self.0.compare_exchange(Self::FORGOTTEN, Self::WASTED, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
            return true;
        }
        self.done(bytes);
        false
    }

    pub(super) fn held() -> u64 {
        AHEAD_HELD.load(Ordering::Relaxed)
    }

    /// True for the first who meets the texture.
    pub(super) fn meet(&self) -> bool {
        self.0.load(Ordering::Relaxed) == Self::NEW
            && self.0.compare_exchange(Self::NEW, Self::MET, Ordering::AcqRel, Ordering::Relaxed).is_ok()
    }

    pub(super) fn made(&self, bytes: u64) {
        if self.0.compare_exchange(Self::MET, Self::MADE, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
            AHEAD_HELD.fetch_add(bytes, Ordering::Relaxed);
        }
    }

    /// It was sampled, or it goes its way like any other from now on. True
    /// when it was made ahead and is sampled for the first time.
    pub(super) fn done(&self, bytes: u64) -> bool {
        if self.0.load(Ordering::Relaxed) == Self::DONE {
            return false;
        }
        match self.0.swap(Self::DONE, Ordering::AcqRel) {
            Self::MADE => {
                AHEAD_HELD.fetch_sub(bytes, Ordering::Relaxed);
                true
            }
            Self::FORGOTTEN => true,
            _ => false,
        }
    }
}

/// How long shaders sampled a texture that had no image, and read black.
#[derive(Default)]
pub(super) struct Wait(AtomicU64);

/// Since the start: textures sampled without an image, those that got one
/// after that, and the nanoseconds in between. The time from the first sample
/// to the reading of its use bit comes on top.
pub(super) static WAITED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

impl Wait {
    fn now() -> u64 {
        static START: OnceLock<Instant> = OnceLock::new();
        START.get_or_init(Instant::now).elapsed().as_nanos() as u64 + 1
    }

    /// True when it was not waiting yet.
    pub(super) fn begin(&self) -> bool {
        let new = self.0.load(Ordering::Relaxed) == 0
            && self.0.compare_exchange(0, Self::now(), Ordering::Relaxed, Ordering::Relaxed).is_ok();
        if new {
            WAITED[0].fetch_add(1, Ordering::Relaxed);
        }
        new
    }

    /// A shader has sampled it, and it has no image yet.
    pub(super) fn waits(&self) -> bool {
        self.0.load(Ordering::Relaxed) != 0
    }

    pub(super) fn end(&self) {
        if self.waits() {
            let since = self.0.swap(0, Ordering::Relaxed);
            if since != 0 {
                WAITED[1].fetch_add(1, Ordering::Relaxed);
                WAITED[2].fetch_add(Self::now().saturating_sub(since), Ordering::Relaxed);
            }
        }
    }
}

/// Textures thrown out that were made ahead and never sampled.
pub(super) static WASTED: AtomicU64 = AtomicU64::new(0);

/// What became of those made ahead, since the start. First sampled, by where
/// the descriptor was met (table, heap, both), thrown out unused by the same,
/// then the bytes of those. First sampled within 4, 16, 60 frames after they
/// were made, or later. Thrown out unused by the longer edge: to 256, to 1024,
/// above.
pub(super) static AHEAD_BY: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];

fn count_ahead(at: usize, n: u64) {
    AHEAD_BY[at].fetch_add(n, Ordering::Relaxed);
}

/// The first of three or four classes that `n` fits in.
fn class(n: u64, edges: &[u64]) -> usize {
    edges.iter().position(|&edge| n <= edge).unwrap_or(edges.len())
}

/// Images filled with zeros because nothing was in title memory yet, and those
/// of them a shader sampled before they were filled again.
pub(super) static EMPTY: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// `TEXTURE_HEAL`: views taken off an image nothing was ever put in, textures
/// whose bytes the title wrote without a watch noticing, textures not made
/// because their memory is not there, those of them a shader sampled in that
/// time, textures that got their bytes after such a wait, and the frames all of
/// these waited.
pub(super) static HEALED: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Why a texture can have no tail for now.
#[derive(Clone, Copy)]
pub(super) enum NoTail {
    Memory,
    /// Another texture watches some of its pages.
    ReadOnly,
    Protection,
    /// Nobody has put a picture there yet.
    Zeros,
}

/// The title has nothing mapped where a texture lies. It is tried again when
/// something is mapped there, and after [`MISSING_FRAMES`] in any case.
struct Missing {
    published: Arc<AtomicU64>,
    revision: u64,
    /// Of the last try and of the first one.
    tried: u64,
    since: u64,
}

const MISSING_FRAMES: u64 = 30;

/// Frames after a copy in which a sampled texture is looked at once more.
const HEAL_FRAMES: u64 = 120;

pub(super) fn heal() -> bool {
    crate::live::on(crate::live::Id::TextureHeal)
}

/// Images made for textures that had one before.
pub(super) static MADE_AGAIN: AtomicU64 = AtomicU64::new(0);

/// The memory live textures are made from: where the title has it mapped, and
/// which XMem pages that is, because the title maps the same pages twice.
#[derive(Default)]
struct LiveTextures {
    known: FastMap<u64, Known>,
    mapped: Extents,
    physical: Extents,
    /// What was mapped when `physical` was last brought up to date.
    version: u64,
}

struct Known {
    start: u64,
    end: u64,
    /// Its parts in `physical`: section, start, end.
    parts: Vec<(u64, u64, u64)>,
}

static LIVE_TEXTURES: LazyLock<RwLock<LiveTextures>> = LazyLock::new(RwLock::default);
static LIVE_NEXT_ID: AtomicU64 = AtomicU64::new(1);

impl LiveTextures {
    fn read() -> RwLockReadGuard<'static, Self> {
        LIVE_TEXTURES.read().unwrap_or_else(|e| e.into_inner())
    }

    fn write() -> RwLockWriteGuard<'static, Self> {
        LIVE_TEXTURES.write().unwrap_or_else(|e| e.into_inner())
    }

    /// With the pages as they are mapped now. Whoever comes first looks again
    /// at the textures whose memory was mapped anew, and nobody else does.
    fn current() -> RwLockReadGuard<'static, Self> {
        let live = Self::read();
        if live.version == mapped::version() {
            return live;
        }
        drop(live);
        let mut live = Self::write();
        live.catch_up();
        RwLockWriteGuard::downgrade(live)
    }

    fn catch_up(&mut self) {
        let (version, changes) = mapped::changes_since(self.version);
        if version == self.version {
            return;
        }
        let mut ids = Vec::new();
        match changes {
            Some(ranges) => ranges.iter().for_each(|&(start, end)| self.mapped.ids(0, start, end, &mut ids)),
            None => ids.extend(self.known.keys()),
        }
        ids.sort_unstable();
        ids.dedup();
        for id in ids {
            self.place(id);
        }
        self.version = version;
    }

    /// Files the pages behind a texture.
    fn place(&mut self, id: u64) {
        let Some(known) = self.known.get_mut(&id) else { return };
        let mut parts = crate::guest::copy_physical_spans(known.start, known.end - known.start);
        parts.retain(|&(section, start, end)| section != 0 && end > start);
        if parts == known.parts {
            return;
        }
        for &(section, start, end) in &known.parts {
            self.physical.remove(section, start, end, id);
        }
        for &(section, start, end) in &parts {
            self.physical.insert(section, start, end, id);
        }
        known.parts = parts;
    }

    fn add(&mut self, id: u64, start: u64, end: u64) {
        self.known.insert(id, Known { start, end, parts: Vec::new() });
        self.mapped.insert(0, start, end, id);
        self.place(id);
    }

    fn remove(&mut self, id: u64) {
        let Some(known) = self.known.remove(&id) else { return };
        self.mapped.remove(0, known.start, known.end, id);
        for (section, start, end) in known.parts {
            self.physical.remove(section, start, end, id);
        }
    }
}

fn register_live_texture(address: u64, source_bytes: u64) -> u64 {
    let Some(end) = address.checked_add(source_bytes).filter(|_| address != 0 && source_bytes != 0) else {
        return 0;
    };
    let id = LIVE_NEXT_ID.fetch_add(1, Ordering::Relaxed);
    LiveTextures::write().add(id, address, end);
    id
}

fn unregister_live_texture(id: u64) {
    if id != 0 {
        LiveTextures::write().remove(id);
    }
}

/// Whether a texture of the title lies in `[start, end)`, by the title's addresses.
pub(super) fn lies_in(start: u64, end: u64) -> bool {
    LiveTextures::read().mapped.meets(0, start, end)
}

/// Whether `[address, address + size)` overlaps any live `placed::Texture`
/// (watched, unwatched, queued, non-core, or physically aliased via
/// `CopyPageMappingsBatchX` / `XMemMapPhysicalPages`).
pub(super) fn overlaps_texture(address: u64, size: u64) -> bool {
    if size == 0 {
        return false;
    }
    let Some(end) = address.checked_add(size) else {
        return true;
    };
    {
        let live = LiveTextures::read();
        if live.known.is_empty() {
            return false;
        }
        if live.mapped.meets(0, address, end) {
            return true;
        }
    }
    let spans = crate::guest::copy_physical_spans(address, size);
    if spans.iter().all(|&(section, start, end)| section == 0 || end <= start) {
        return false;
    }
    let live = LiveTextures::current();
    spans.iter().any(|&(section, start, end)| section != 0 && live.physical.meets(section, start, end))
}

impl Drop for Texture {
    fn drop(&mut self) {
        unregister_live_texture(self.live_id);
        self.ahead.done(self.source_bytes);
    }
}

/// Textures up to this size are fingerprinted when read
/// (`OLDWOLF_TEXTURE_RECHECK=0`: never).
const RECHECK_BYTES: u64 = 16 << 20;

fn compact_mips() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::copy_backing::residency()
        && *ON.get_or_init(|| std::env::var_os("OLDWOLF_COMPACT_MIPS").is_none_or(|v| v != "0"))
}

fn pressure_mips() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::image_memory::shared_budget() && compact_mips()
        && *ON.get_or_init(|| std::env::var_os("OLDWOLF_PRESSURE_MIPS").is_some_and(|v| v == "1"))
}

static REDUCED_TEXTURES: AtomicU64 = AtomicU64::new(0);

pub(super) fn reduced_textures() -> u64 {
    REDUCED_TEXTURES.load(Ordering::Relaxed)
}

fn stable_texture_uploads() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::copy_backing::write_watch::enabled()
        && *ON.get_or_init(|| std::env::var_os("OLDWOLF_STABLE_TEXTURE_UPLOADS").is_none_or(|v| v != "0"))
}

fn async_texture_snapshots() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::image_memory::scratch_budget()
        && stable_texture_uploads()
        && *ON.get_or_init(|| std::env::var_os("OLDWOLF_ASYNC_TEXTURE_SNAPSHOTS").is_none_or(|v| v != "0"))
}

/// First-time textures up to 256 KiB (e.g. 4 KiB 256x1 UI gradient LUTs) and
/// already-resident CPU-updated textures up to 8 MiB (e.g. the 4 MiB 2048x2048
/// A8 font glyph atlas) upload synchronously instead of returning
/// `SnapshotPending` to the background worker.
const SYNC_INITIAL_UPLOAD_BYTES: u64 = 256 << 10;
const SYNC_REFRESH_UPLOAD_BYTES: u64 = 8 << 20;

fn sync_sampled_upload(source_bytes: u64, initialized: bool) -> bool {
    if initialized {
        source_bytes <= SYNC_REFRESH_UPLOAD_BYTES
    } else {
        source_bytes <= SYNC_INITIAL_UPLOAD_BYTES
    }
}

#[derive(Debug)]
pub(super) struct SnapshotPending;

impl std::fmt::Display for SnapshotPending {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("stable placed texture source is pending")
    }
}

impl std::error::Error for SnapshotPending {}

fn recheck_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_TEXTURE_RECHECK").is_none_or(|v| v != "0"))
}

/// A fast fingerprint of committed, readable pages in `[address, address + bytes)`
/// (memory bound, four lanes); 0 if no readable committed bytes exist.
fn fingerprint_committed(address: u64, bytes: u64) -> u64 {
    use std::ffi::c_void;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery,
    };
    const K: u64 = 0x9e37_79b9_7f4a_7c15;
    let Some(end) = address.checked_add(bytes) else {
        return 0;
    };
    crate::guest::core_memory::hot::own::settle(address, bytes);
    let mut h = [K, K ^ 1, K ^ 2, K ^ 3];
    let mut hashed = 0u64;
    let mut at = address;
    while at < end {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: queries the current process's virtual address space.
        let got = unsafe {
            VirtualQuery(
                at as *const c_void,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if got == 0 {
            break;
        }
        let region_end = (info.BaseAddress as usize).saturating_add(info.RegionSize) as u64;
        let next = region_end.min(end);
        if next <= at {
            break;
        }
        if info.State == MEM_COMMIT
            && info.Protect != 0
            && (info.Protect & (PAGE_NOACCESS | PAGE_GUARD)) == 0
        {
            let len = (next - at) as usize;
            let mut bytes = vec![0u64; len.div_ceil(8)];
            // ReadProcessMemory reports a concurrent remap as a failed read.
            let slice = unsafe { std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast::<u8>(), len) };
            if crate::copy_backing::read(at, slice).is_err() {
                return 0;
            }
            let (head, words, tail) = unsafe { slice.align_to::<u64>() };
            let mut chunks = words.chunks_exact(4);
            for c in &mut chunks {
                for i in 0..4 {
                    h[i] = (h[i] ^ c[i]).wrapping_mul(K).rotate_left(31);
                }
            }
            for (i, &w) in chunks.remainder().iter().enumerate() {
                h[i] = (h[i] ^ w).wrapping_mul(K).rotate_left(31);
            }
            for &b in head.iter().chain(tail) {
                h[0] = (h[0] ^ u64::from(b)).wrapping_mul(K);
            }
            h[1] = (h[1] ^ (at - address) ^ (len as u64))
                .wrapping_mul(K)
                .rotate_left(29);
            hashed += len as u64;
        }
        at = next;
    }
    if hashed == 0 {
        return 0;
    }
    (h[0] ^ h[1].rotate_left(17) ^ h[2].rotate_left(34) ^ h[3].rotate_left(51)) | 1
}

#[repr(C)]
pub(super) struct Job {
    pub(super) source: u64,
    pub(super) destination: u64,
    pub(super) offsets: u64,
    pub(super) blocks_x: u32,
    pub(super) blocks_y: u32,
    pub(super) slices: u32,
    pub(super) element: u32,
}
const _: () = assert!(size_of::<Job>() == 40);

#[derive(Clone)]
pub(super) struct Mip {
    pub(super) width: u32,
    pub(super) height: u32,
    slices: u32,
    pub(super) first_offset: usize,
    pub(super) linear: u64,
    pub(super) region: vk::BufferImageCopy,
    level: u32,
    pub(super) source: std::ops::Range<u64>,
}

/// Levels, the table of offsets for all of them, and the bytes they take one
/// after another.
type Footprint = (Vec<Mip>, Vec<u32>, u64);

/// Textures of which [`Texture::footprint`] says the same.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Alike {
    desc: ResourceDesc,
    /// The source must reach as far as its levels from this one on.
    first: u32,
    levels: (u32, u32),
    base: u32,
    extent: (u32, u32, u32),
    layers: u32,
    volume: bool,
}

/// `DETILE_TABLES`: a table asks the layout for every row and column of every
/// level, a thousand times for a texture of 1024 x 1024, and there are some
/// hundred kinds of textures in all.
static FOOTPRINTS: LazyLock<Mutex<std::collections::HashMap<Alike, Arc<Footprint>>>> = LazyLock::new(Mutex::default);
const FOOTPRINTS_AT_MOST: usize = 4096;

const DETILE_SCRATCH_BYTES: u64 = 16 << 20;
static DETILE_JOBS: AtomicU64 = AtomicU64::new(0);
static DETILE_BYTES: AtomicU64 = AtomicU64::new(0);
static DETILE_MAX: AtomicU64 = AtomicU64::new(0);
static DETILE_STRIPES: AtomicU64 = AtomicU64::new(0);

pub(super) fn detile_stats() -> [u64; 4] {
    [&DETILE_JOBS, &DETILE_BYTES, &DETILE_MAX, &DETILE_STRIPES].map(|n| n.load(Ordering::Relaxed))
}

pub(super) fn detile_scratch(recording: &mut Recording<'_>, gpu: &Arc<crate::gpu::Gpu>, bytes: u64) -> Result<Arc<Buffer>> {
    if !crate::image_memory::scratch_budget() {
        return Buffer::scratch(gpu, bytes).map(Arc::new);
    }
    if let Some(buffer) = &recording.detile_scratch {
        return Ok(buffer.clone());
    }
    let mut size = DETILE_SCRATCH_BYTES;
    let buffer = loop {
        match Buffer::scratch(gpu, size) {
            Ok(buffer) => break Arc::new(buffer),
            Err(error) if crate::copy_backing::allocation_error(&error) && size > (256 << 10) => size /= 4,
            Err(error) => return Err(error),
        }
    };
    recording.detile_scratch = Some(buffer.clone());
    Ok(buffer)
}

/// Pooled 4 MiB mapped staging slabs for old-path texture uploads (`COPY_STAGING_SLICE`).
/// A slab is only reused once `Arc::strong_count == 1`, proving every in-flight
/// `PreparedSource` / `Upload` slice from it has retired from the GPU.
#[derive(Default)]
pub(super) struct CopySlabs {
    current: Option<(Arc<Buffer>, u64)>,
    spare: Vec<Arc<Buffer>>,
}

impl CopySlabs {
    const SLAB_BYTES: u64 = 4 << 20;
    const MAX_SLICE: u64 = 2 << 20;
    const ALIGN: u64 = 256;
    const MAX_SPARE: usize = 16;

    fn alloc(&mut self, gpu: &Arc<crate::gpu::Gpu>, size: u64) -> Result<(Arc<Buffer>, u64)> {
        if size == 0 || size > Self::MAX_SLICE {
            return Ok((Arc::new(Buffer::new(gpu, size.max(4), Placement::Mapped)?), 0));
        }
        let need = size.next_multiple_of(Self::ALIGN);
        if let Some((buf, used)) = &mut self.current {
            if *used + need <= buf.size {
                let off = *used;
                *used += need;
                return Ok((Arc::clone(buf), off));
            }
            if let Some((old, _)) = self.current.take()
                && self.spare.len() < Self::MAX_SPARE
            {
                self.spare.push(old);
            }
        }
        if let Some(pos) = self.spare.iter().position(|b| Arc::strong_count(b) == 1) {
            let buf = self.spare.swap_remove(pos);
            let out = Arc::clone(&buf);
            self.current = Some((buf, need));
            return Ok((out, 0));
        }
        let buf = Arc::new(Buffer::new(gpu, Self::SLAB_BYTES, Placement::Mapped)?);
        let out = Arc::clone(&buf);
        self.current = Some((buf, need));
        Ok((out, 0))
    }
}

/// `TABLES_KEPT`: tables of offsets in one buffer, found by what is in them.
/// Textures of a kind have the same one, and each copy made, filled and let go
/// a buffer of its own for it.
#[derive(Default)]
pub(super) struct Tables {
    buffer: Option<Arc<Buffer>>,
    /// Offsets in it, and where each table begins.
    used: usize,
    known: std::collections::HashMap<Box<[u32]>, usize>,
}

impl Tables {
    const OFFSETS: usize = 2 << 20;
    /// A longer one is of a giant in stripes, and rare.
    const LONGEST: usize = Self::OFFSETS / 16;

    /// The buffer and the address in it. `None`: such a table has a buffer of
    /// its own.
    fn find(&mut self, gpu: &Arc<crate::gpu::Gpu>, offsets: &[u32]) -> Result<Option<(Arc<Buffer>, u64)>> {
        if offsets.len() > Self::LONGEST {
            return Ok(None);
        }
        if self.buffer.is_none() || (self.used + offsets.len() > Self::OFFSETS && !self.known.contains_key(offsets)) {
            // The card may still read the old one: who copies with it holds it.
            let buffer = Buffer::new(gpu, (Self::OFFSETS * 4) as u64, Placement::Mapped)?;
            *self = Self { buffer: Some(Arc::new(buffer)), ..Self::default() };
        }
        let buffer = self.buffer.clone().context("no buffer of tables")?;
        let at = match self.known.get(offsets) {
            Some(at) => *at,
            None => {
                let map = buffer.mapping().context("the buffer of tables is not mapped")?.as_ptr().cast::<u32>();
                let at = self.used;
                // SAFETY: mapped, `OFFSETS` long, and no table reaches here yet.
                unsafe { map.add(at).copy_from_nonoverlapping(offsets.as_ptr(), offsets.len()) };
                self.used += offsets.len();
                self.known.insert(offsets.into(), at);
                at
            }
        };
        let address = buffer.address + at as u64 * 4;
        Ok(Some((buffer, address)))
    }
}

/// The table of offsets that detile shader reads, in memory of its own.
pub(super) fn offset_table(gpu: &Arc<crate::gpu::Gpu>, offsets: &[u32]) -> Result<Buffer> {
    let table = Buffer::new(gpu, (offsets.len() * 4) as u64, Placement::Mapped)?;
    let map = table.mapping().context("placed texture address table is not mapped")?;
    // SAFETY: mapped, new and that long.
    unsafe { map.as_ptr().cast::<u32>().copy_from_nonoverlapping(offsets.as_ptr(), offsets.len()) };
    Ok(table)
}

/// The same detile shader consumes a compact axis table for each oversized
/// mip stripe. Every copy uses block-aligned Y and either a layer or a Z slice.
fn detile_passes(
    mips: Vec<Mip>, offsets: &mut Vec<u32>, buffer_size: u64, linear_size: u64,
    block: u32, element: u32, volume: bool,
) -> Result<Vec<Vec<Mip>>> {
    if linear_size <= buffer_size {
        return Ok(vec![mips]);
    }
    let mut passes = Vec::new();
    for mip in mips {
        let row = u64::from((mip.width * element).next_multiple_of(4));
        let size = row * u64::from(mip.height) * u64::from(mip.slices);
        if size <= buffer_size {
            let mut mip = mip;
            mip.linear = 0;
            mip.region.buffer_offset = 0;
            passes.push(vec![mip]);
            continue;
        }
        let rows_per_pass = (buffer_size / row) as u32;
        ensure!(rows_per_pass != 0, "detile scratch cannot fit one block row");
        let x = mip.first_offset;
        let y = x + mip.width as usize;
        let z = y + mip.height as usize;
        for slice in 0..mip.slices {
            let mut start = 0;
            while start < mip.height {
                let rows = rows_per_pass.min(mip.height - start);
                let first_offset = offsets.len();
                offsets.extend_from_within(x..y);
                offsets.extend_from_within(y + start as usize..y + (start + rows) as usize);
                offsets.push(offsets[z + slice as usize]);
                let mut stripe = mip.clone();
                stripe.first_offset = first_offset;
                stripe.height = rows;
                stripe.slices = 1;
                stripe.linear = 0;
                stripe.region.buffer_offset = 0;
                stripe.region.image_offset.y = (start * block) as i32;
                stripe.region.image_extent.height = (rows * block)
                    .min(mip.region.image_extent.height - start * block);
                if volume {
                    stripe.region.image_offset.z = slice as i32;
                    stripe.region.image_extent.depth = 1;
                } else {
                    stripe.region.image_subresource.base_array_layer += slice;
                    stripe.region.image_subresource.layer_count = 1;
                }
                passes.push(vec![stripe]);
                start += rows;
            }
        }
    }
    Ok(passes)
}

pub(super) struct Upload {
    _source: Arc<Buffer>,
    /// The title's pages it reads.
    _pages: Vec<InUse>,
    _offsets: Arc<Buffer>,
    _linear: Arc<Buffer>,
    _kernel: Arc<Kernel>,
    publication: Arc<AtomicU64>,
    revision: u64,
    fingerprint: u64,
    write_stamp: Option<Arc<crate::copy_backing::write_watch::RangeStamp>>,
    mip_stamps: Option<Vec<Option<Arc<crate::copy_backing::write_watch::RangeStamp>>>>,
    snapshot_revisions: Vec<(Arc<crate::copy_backing::write_watch::RangeStamp>, u64)>,
}

type Stamp = Arc<crate::copy_backing::write_watch::RangeStamp>;
type Snapshot = crate::copy_backing::write_watch::TextureSnapshot;

struct PreparedSource {
    mips: Vec<Mip>,
    offsets: Vec<u32>,
    linear_size: u64,
    source: Arc<Buffer>,
    pages: Vec<InUse>,
    source_offset: u64,
    source_len: u64,
    publication: Arc<AtomicU64>,
    revision: u64,
    fingerprint: u64,
    write_stamp: Option<Stamp>,
    mip_stamps: Option<Vec<Option<Stamp>>>,
    snapshots: Vec<(Stamp, Snapshot)>,
    /// Core memory: the section is the source; re-armed once recorded.
    core: Option<Arc<crate::guest::core_textures::Watch>>,
}

struct PendingSource {
    mip_base: u32,
    initialized: bool,
    ready: Receiver<(Result<PreparedSource>, SnapshotBudget)>,
}

const SNAPSHOT_QUEUE: usize = 16;
const SNAPSHOT_BYTES: u64 = 128 << 20;
static SNAPSHOT_IN_FLIGHT: AtomicU64 = AtomicU64::new(0);

struct SnapshotBudget(u64);

impl SnapshotBudget {
    fn reserve(bytes: u64) -> Option<Self> {
        SNAPSHOT_IN_FLIGHT.fetch_update(Ordering::AcqRel, Ordering::Acquire,
            |used| used.checked_add(bytes).filter(|&total| total <= SNAPSHOT_BYTES)).ok()?;
        Some(Self(bytes))
    }
}

impl Drop for SnapshotBudget {
    fn drop(&mut self) {
        SNAPSHOT_IN_FLIGHT.fetch_sub(self.0, Ordering::Release);
    }
}

struct SlowTextureSource {
    step: &'static str,
    address: u64,
    bytes: u64,
    start: Instant,
}

impl SlowTextureSource {
    fn new(step: &'static str, address: u64, bytes: u64) -> Self {
        Self { step, address, bytes, start: Instant::now() }
    }
}

impl Drop for SlowTextureSource {
    fn drop(&mut self) {
        let elapsed = self.start.elapsed();
        if elapsed.as_millis() >= 50 {
            static SAMPLES: AtomicU64 = AtomicU64::new(0);
            if SAMPLES.fetch_add(1, Ordering::Relaxed) < 64 {
                eprintln!("oldwolf slow texture source | step={} address={:#x} bytes={} ms={:.3}",
                    self.step, self.address, self.bytes, elapsed.as_secs_f64() * 1000.0);
            }
        }
    }
}

fn snapshot_worker() -> Option<&'static SyncSender<Box<dyn FnOnce() + Send>>> {
    type Job = Box<dyn FnOnce() + Send>;
    static WORKER: OnceLock<Option<SyncSender<Job>>> = OnceLock::new();
    WORKER.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel::<Job>(SNAPSHOT_QUEUE);
        std::thread::Builder::new().name("oldwolf-texture-source".into()).spawn(move || {
            while let Ok(job) = rx.recv() {
                job();
            }
        }).ok()?;
        Some(tx)
    }).as_ref()
}

pub(super) type Kernel = ComputeProgram;

pub(super) fn prepare_kernel(device: &Device) -> Result<Arc<Kernel>> {
    let mut cache = device
        .detile
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    if let Some(kernel) = &*cache {
        return Ok(kernel.clone());
    }
    let path = super::pipeline::shader_pipeline_cache("oldwolf-detile.vkpso")?;
    let start = Instant::now();
    let kernel = Arc::new(ComputeProgram::compile(
        device.gpu.clone(),
        SHADER,
        &path,
        false,
        size_of::<Job>() as u32,
    )?);
    println!(
        "oldwolf detile pipeline ready | wall-ms={:.3}",
        start.elapsed().as_secs_f64() * 1000.0
    );
    *cache = Some(kernel.clone());
    Ok(kernel)
}

impl Texture {
    /// `over`: the resource whose image takes the uploads (an address
    /// resource, so the title's GPU copies into it land in the same image);
    /// otherwise an image of its own. When `lazy` is true, no Vulkan image
    /// or device memory is allocated until [`Self::materialize`] is called.
    pub(super) fn new_with_mode(
        device: Ref<Device>,
        desc: ResourceDesc,
        address: u64,
        first: u32,
        count: u32,
        over: Option<Ref<Resource>>,
        lazy: bool,
    ) -> Result<Self> {
        let tiled = console_texture(&desc)?;
        let allocation_bytes = tiled.size;
        let layout = tiled
            .planes
            .into_iter()
            .next()
            .context("missing console texture plane")?
            .layout;
        let levels = layout.desc.mips;
        ensure!(
            address != 0 && first < levels,
            "invalid placed texture address or mip"
        );
        let last = if count == u32::MAX {
            levels
        } else {
            first
                .checked_add(count)
                .context("placed texture mip range overflow")?
        };
        ensure!(
            last > first && last <= levels,
            "placed texture mip range is invalid"
        );
        let source_bytes = layout.bytes_from(first);
        let can_alias = over.is_none()
            && desc.flags & 7 == 0
            && desc.flags & 2 == 0
            && desc.sample_count <= 1
            && super::transfer::block(desc.format).is_some_and(|(b, _)| b == 1);
        let alias_gen = device.address_images_gen();
        let mut initial_alias: Option<std::sync::Weak<super::GuestImageState>> = None;
        let over = over.or_else(|| {
            if super::title_memory::share_address_images() && desc.flags & 7 != 0 {
                let allocation = device.address_image_allocation(address, desc, allocation_bytes);
                Some(Ref::new(Resource {
                    _logical_range: None,
                    header: Header::new(&RESOURCE_METHODS),
                    device: device.clone(),
                    desc,
                    heap: HeapProperties {
                        kind: 1, cpu_pages: 0, pool: 0, creation_nodes: 1, visible_nodes: 1,
                    },
                    heap_flags: 0,
                    allocation,
                }))
            } else if can_alias
                && let Some((src_desc, state)) = device.find_writable_address_alias(address, &desc)
            {
                initial_alias = Some(Arc::downgrade(&state));
                Some(Ref::new(Resource {
                    _logical_range: None,
                    header: Header::new(&RESOURCE_METHODS),
                    device: device.clone(),
                    desc: src_desc,
                    heap: HeapProperties {
                        kind: 1, cpu_pages: 0, pool: 0, creation_nodes: 1, visible_nodes: 1,
                    },
                    heap_flags: 0,
                    allocation: Allocation::GuestImage { address, state },
                }))
            } else {
                None
            }
        });
        let has_alias = initial_alias.is_some();
        // Eagerly bind already-known writable aliases so even frame-1 dynamic
        // bindless reads see the live target instead of a 1x1 placeholder.
        let lazy = if has_alias { false } else { lazy };
        // Standalone sampled placements are keyed by the published mip range.
        // Keep title coordinates in the descriptor and tile layout. The
        // Vulkan view rebases that range into its smaller physical image.
        let mip_base = if lazy && over.is_none() && compact_mips()
            && desc.dimension == 3 && desc.flags & 15 == 0 && desc.sample_count == 1
            && first != 0 && desc.width.max(u64::from(desc.height)) >= 256
        { first } else { 0 };
        let (resource, resident, meta) = if lazy {
            let meta = desc.image_meta(&device.gpu)?;
            let resource = if let Some(resource) = over {
                resource
            } else {
                Ref::new(Resource {
                    _logical_range: None,
                    header: Header::new(&RESOURCE_METHODS),
                    device,
                    desc,
                    heap: HeapProperties {
                        kind: 1,
                        cpu_pages: 0,
                        pool: 0,
                        creation_nodes: 1,
                        visible_nodes: 1,
                    },
                    heap_flags: 0,
                    allocation: Allocation::LazyPlaced,
                })
            };
            (resource, None, meta)
        } else if let Some(resource) = over {
            let img = resource.image().context("address image allocation failed")?;
            let meta = img.meta();
            (resource, Some(img), meta)
        } else {
            let img = Arc::new(desc.native_image(&device.gpu)?);
            let meta = img.meta();
            let resource = Ref::new(Resource {
                    _logical_range: None,
                header: Header::new(&RESOURCE_METHODS),
                device,
                desc,
                heap: HeapProperties {
                    kind: 1,
                    cpu_pages: 0,
                    pool: 0,
                    creation_nodes: 1,
                    visible_nodes: 1,
                },
                heap_flags: 0,
                allocation: Allocation::Image(img.clone()),
            });
            (resource, Some(img), meta)
        };
        let is_resident = resident.is_some();
        let live_id = register_live_texture(address, source_bytes);
        Ok(Self {
            resource,
            desc,
            meta,
            address,
            layout,
            source_bytes,
            mip_base,
            resident_base: std::sync::atomic::AtomicU32::new(mip_base),
            mip_stamps: Mutex::default(),
            sampled_source: Mutex::default(),
            first,
            last,
            resident: Mutex::new(resident),
            is_resident: AtomicBool::new(is_resident),
            last_used_frame: AtomicU64::new(0),
            quiet_since: AtomicU64::new(0),
            last_refresh_frame: AtomicU64::new(0),
            queued: AtomicBool::new(false),
            publication: Mutex::new(None),
            uploads: AtomicU64::new(0),
            uploads_done: AtomicU64::new(0),
            told: Mutex::default(),
            tells: AtomicBool::new(false),
            frozen: std::sync::atomic::AtomicU32::new(0),
            put_off: AtomicBool::new(false),
            thaws: std::sync::atomic::AtomicU32::new(0),
            native_contents: AtomicBool::new(false),
            fingerprint: AtomicU64::new(0),
            write_stamp: Mutex::new(None),
            core_watch: OnceLock::new(),
            can_alias,
            has_alias: AtomicBool::new(has_alias),
            alias_gen: AtomicU64::new(alias_gen),
            alias_state: Mutex::new(initial_alias),
            live_id,
            ahead: Ahead::default(),
            renewing: AtomicBool::new(false),
            seen: AtomicBool::new(false),
            tail: OnceLock::new(),
            empty: AtomicBool::new(false),
            copied: AtomicU64::new(0),
            copied_at: AtomicU64::new(0),
            copy_failed: Default::default(),
            again: AtomicBool::new(false),
            filled: AtomicBool::new(false),
            missing: Mutex::new(None),
            tail_bytes: OnceLock::new(),
            tail_size: AtomicU64::new(0),
            ear: OnceLock::new(),
            loaded_at: AtomicU64::new(0),
            pieces: AtomicU64::new(0),
            by_watch: AtomicBool::new(false),
            wait: Wait::default(),
        })
    }

    pub(super) fn is_alias(&self) -> bool {
        self.has_alias.load(Ordering::Acquire) || self.resource.is_guest_writable()
    }

    pub(super) fn needs_alias_rebind(&self) -> bool {
        self.can_alias
            && self.alias_gen.load(Ordering::Acquire) != self.resource.device.address_images_gen()
    }

    fn resolve_alias(&self) -> Option<Arc<super::GuestImageState>> {
        if !self.can_alias {
            return None;
        }
        if self.has_alias.load(Ordering::Acquire) {
            let guard = self.alias_state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(state) = guard.as_ref().and_then(std::sync::Weak::upgrade)
                .filter(|s| s.lease.unchanged())
            {
                return Some(state);
            }
            drop(guard);
            self.has_alias.store(false, Ordering::Release);
        }
        let epoch = self.resource.device.address_images_gen();
        if self.alias_gen.load(Ordering::Acquire) == epoch {
            return None;
        }
        self.alias_gen.store(epoch, Ordering::Release);
        let found = self.resource.device.find_writable_address_alias(self.address, &self.desc);
        let mut guard = self.alias_state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, state)) = found {
            *guard = Some(Arc::downgrade(&state));
            self.has_alias.store(true, Ordering::Release);
            Some(state)
        } else {
            *guard = None;
            None
        }
    }

    pub(super) fn writable_title_range(&self) -> Option<(u64, u64)> {
        let element = self.layout.desc.element_bytes;
        (self.first == 0 && self.last == self.layout.desc.mips
            && self.layout.addressable() && element >= 4 && element.is_multiple_of(4))
            .then_some((self.address, self.source_bytes))
    }

    pub(super) fn is_resident(&self) -> bool {
        self.is_resident.load(Ordering::Acquire)
    }

    pub(super) fn resident_image(&self) -> Option<Arc<Image>> {
        if !self.is_resident() {
            return None;
        }
        self.resident.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Materialize the backing Vulkan image on demand (idempotent).
    pub(super) fn materialize(&self) -> Result<Arc<Image>> {
        if let Some(state) = self.resolve_alias() {
            let img = state.materialize(&self.resource.device.gpu)?;
            crate::fault::title_range(img.image, self.address, self.source_bytes);
            let mut guard = self.resident.lock().unwrap_or_else(|e| e.into_inner());
            self.resident_base.store(0, Ordering::Release);
            *guard = Some(img.clone());
            self.is_resident.store(true, Ordering::Release);
            return Ok(img);
        }
        if self.is_resident()
            && let Some(img) = self.resident.lock().unwrap_or_else(|e| e.into_inner()).clone()
        {
            return Ok(img);
        }
        let mut base = self.mip_base;
        let created = if matches!(self.resource.allocation, Allocation::GuestImage { .. }) {
            self.resource
                .image()
                .context("materialize guest address texture image")?
        } else {
            let gpu = &self.resource.device.gpu;
            let eligible = pressure_mips() && self.standalone_sampled()
                && self.desc.dimension == 3 && self.desc.sample_count == 1
                && self.layout.addressable()
                && self.last - self.first >= if crate::image_memory::scratch_budget() { 2 } else { 3 }
                && self.desc.width.max(u64::from(self.desc.height)) >> self.first >= 256;
            let make = |base: u32| {
                let mut desc = self.desc;
                if base != 0 {
                    desc.width = (desc.width >> base).max(1);
                    desc.height = (desc.height >> base).max(1);
                    desc.mip_levels = (self.last - base) as u16;
                }
                desc.native_image(gpu).map(Arc::new)
            };
            if eligible && crate::copy_backing::sampled_pressure(self.source_bytes) {
                base = self.first + 1;
            }
            let image = match make(base) {
                Ok(image) => image,
                Err(error) if eligible && crate::copy_backing::allocation_error(&error) => {
                    base = (base + 1).max(self.first + 1).min(self.last - 1);
                    make(base).with_context(|| format!("initial sampled image allocation failed: {error:#}"))?
                }
                Err(error) => return Err(error),
            };
            if base > self.mip_base && base > self.first {
                REDUCED_TEXTURES.fetch_add(1, Ordering::Relaxed);
            }
            if self.uploads() != 0 {
                MADE_AGAIN.fetch_add(1, Ordering::Relaxed);
            }
            if base != 0 {
                static LOGGED: AtomicBool = AtomicBool::new(false);
                if !LOGGED.swap(true, Ordering::Relaxed) {
                    println!("oldwolf compact mips | guest={:#x} first={base} last={} extent={}x{} bytes={}",
                        self.address, self.last - 1, image.extent.width, image.extent.height, image.memory_bytes());
                }
            }
            image
        };
        crate::fault::title_range(created.image, self.address, self.source_bytes);
        let mut guard = self.resident.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            self.resident_base.store(base, Ordering::Release);
        }
        let img = guard.get_or_insert(created).clone();
        self.is_resident.store(true, Ordering::Release);
        Ok(img)
    }

    pub(super) fn native_mip_range(&self, mut range: vk::ImageSubresourceRange) -> Result<vk::ImageSubresourceRange> {
        let base = self.resident_base.load(Ordering::Acquire);
        if base != 0 {
            let end = range.base_mip_level + range.level_count;
            ensure!(end <= self.last, "view exceeds placed texture mip window");
            if base > self.mip_base && base > self.first {
                let first = range.base_mip_level.max(base);
                range.level_count = end.saturating_sub(first).max(1);
                range.base_mip_level = first - base;
            } else {
                ensure!(range.base_mip_level >= base, "view overlaps a missing placed texture mip");
                range.base_mip_level -= base;
            }
        }
        Ok(range)
    }

    pub(super) fn standalone_sampled(&self) -> bool {
        self.desc.flags & 15 == 0 && matches!(self.resource.allocation, Allocation::LazyPlaced)
    }

    /// A row of colours and not a picture: tints of cars, clothes and plants, a few
    /// kilobytes. It has no tail, and without it all that is tinted is black.
    pub(super) fn is_ramp(&self) -> bool {
        const MOST: u64 = 64 << 10;
        self.desc.dimension == 2 && self.standalone_sampled() && self.source_bytes() <= MOST
    }

    /// A picture whose smallest level is too large for a tail (512 x 512 with one
    /// level, 1024 x 1024 with three), and not a big one: without its image there is
    /// nothing to show in its place.
    pub(super) fn is_bare(&self) -> bool {
        const MOST: u64 = 1 << 20;
        self.desc.dimension == 3
            && self.desc.depth_or_array_size == 1
            && self.desc.sample_count == 1
            && self.standalone_sampled()
            && self.source_bytes() <= MOST
            && Window::of(self.first, self.last, self.desc.width, self.desc.height).is_none()
    }

    /// Which levels its tail has, if it can have one: the card reads them from
    /// title memory, as they are there.
    pub(super) fn tail_window(&self) -> Option<Window> {
        let plain = self.standalone_sampled()
            && self.desc.dimension == 3
            && self.desc.depth_or_array_size == 1
            && self.desc.sample_count == 1
            && self.layout.addressable()
            && !self.is_alias()
            && !self.native_contents.load(Ordering::Acquire)
            && !self.resource.is_guest_gpu_written();
        plain.then(|| Window::of(self.first, self.last, self.desc.width, self.desc.height)).flatten()
    }

    pub(super) fn tail(&self) -> Option<&Arc<Tail>> {
        self.tail.get()
    }

    /// None when its bytes are not in core memory by now: nobody counts the
    /// writes to them, or they are not there yet.
    pub(super) fn make_tail(&self, tails: &Tails) -> Result<Option<Arc<Tail>>> {
        if let Some(tail) = self.tail.get() {
            return Ok(Some(tail.clone()));
        }
        let Some(window) = self.tail_window() else { return Ok(None) };
        if !heal() && !self.tail_watch() {
            return Ok(None);
        }
        let gpu = &self.resource.device.gpu;
        let shape = tails.shape(gpu, self.desc, window, self.layout.desc.element_bytes, || {
            let size = |edge: u64| ((edge >> window.base) as u32).max(1);
            let extent = vk::Extent2D { width: size(self.desc.width), height: size(self.desc.height.into()) };
            let levels = window.base..window.base + window.levels;
            self.footprint_of(extent, 1, 1, false, window.base, levels, u32::MAX)
        })?;
        self.tail_size.store(shape.bytes(), Ordering::Relaxed);
        if heal() && !self.tail_watch_or_alone(shape.bytes()) {
            return Ok(None);
        }
        let tail = tails.tail(gpu, self.desc, window, shape)?;
        Ok(Some(self.tail.get_or_init(|| Arc::new(tail)).clone()))
    }

    fn tail_watch_or_alone(&self, tail_bytes: u64) -> bool {
        if !crate::live::on(crate::live::Id::TailWatchOnce) {
            return self.tail_watch() || self.tail_watch_alone(tail_bytes);
        }
        if let Some(watch) = self.core_watch.get() {
            if watch.as_ref().is_some_and(|w| !w.abandoned()) {
                return true;
            }
            return self.tail_watch_alone(tail_bytes);
        }
        if !crate::guest::core_textures::enabled() {
            return false;
        }
        let resolved_full = for_a_copy(|| {
            crate::guest::core_memory::resolve(&self.resource.device.gpu, self.address, self.source_bytes)
        }).0.is_some();
        if !resolved_full {
            return self.tail_watch_alone(tail_bytes);
        }
        let want_ear = self.ear.get().is_none()
            && self.standalone_sampled()
            && crate::live::on(crate::live::Id::TextureWritten);
        match crate::guest::core_textures::watch_or_listen(self.address, self.source_bytes, want_ear) {
            crate::guest::core_textures::TailEnter::Watch(watch) => {
                self.core_watch.get_or_init(|| Some(watch)).is_some()
            }
            crate::guest::core_textures::TailEnter::Ear(ear) => {
                let _ = self.ear.set(ear);
                if self.tail_bytes.get().is_some() {
                    return true;
                }
                if tail_bytes <= self.source_bytes
                    && let Some(tw) = crate::guest::core_textures::listen_known_readable(self.address, tail_bytes)
                {
                    return self.tail_bytes.set(tw).is_ok() || self.tail_bytes.get().is_some();
                }
                self.tail_watch_alone(tail_bytes)
            }
            crate::guest::core_textures::TailEnter::ReadOnly => {
                if self.tail_bytes.get().is_some() {
                    return true;
                }
                if tail_bytes <= self.source_bytes
                    && let Some(tw) = crate::guest::core_textures::listen_known_readable(self.address, tail_bytes)
                {
                    return self.tail_bytes.set(tw).is_ok() || self.tail_bytes.get().is_some();
                }
                self.tail_watch_alone(tail_bytes)
            }
            crate::guest::core_textures::TailEnter::Unreadable => self.tail_watch_alone(tail_bytes),
        }
    }

    /// Makes the watch over its bytes if there can be one. What there is not
    /// yet is left open: the first upload decides, as without a tail.
    fn tail_watch(&self) -> bool {
        if let Some(watch) = self.core_watch.get() {
            return watch.as_ref().is_some_and(|watch| !watch.abandoned());
        }
        crate::guest::core_textures::enabled()
            && for_a_copy(|| crate::guest::core_memory::resolve(&self.resource.device.gpu, self.address, self.source_bytes)).0.is_some()
            && crate::guest::core_textures::watch(self.address, self.source_bytes)
                .is_some_and(|watch| self.core_watch.get_or_init(|| Some(watch)).is_some())
    }

    /// The large levels can still be missing, or lie in pages that another
    /// texture watches: the tail reads neither.
    fn tail_watch_alone(&self, bytes: u64) -> bool {
        self.tail_bytes.get().is_some()
            || crate::guest::core_textures::enabled()
                && for_a_copy(|| crate::guest::core_memory::resolve(&self.resource.device.gpu, self.address, bytes)).0.is_some()
                && crate::guest::core_textures::listen(self.address, bytes)
                    .is_some_and(|watch| self.tail_bytes.set(watch).is_ok() || self.tail_bytes.get().is_some())
    }

    /// The bytes a tail needs, as far as that is known.
    pub(super) fn needed_for_tail(&self) -> u64 {
        match self.tail_size.load(Ordering::Relaxed) {
            0 => self.source_bytes,
            bytes => bytes,
        }
    }

    /// The title has nothing where the tail lies, or not yet for all of it.
    pub(super) fn no_memory(&self) -> bool {
        for_a_copy(|| crate::guest::core_memory::resolve(&self.resource.device.gpu, self.address, self.needed_for_tail())).0.is_none()
    }

    /// The same, or only zeros so far.
    pub(super) fn nothing_there(&self) -> bool {
        self.no_memory() || super::tails::look_at(self.address, self.needed_for_tail()).1
    }

    /// Why it has just got no tail, if the reason is its memory.
    pub(super) fn no_tail(&self) -> Option<NoTail> {
        if !crate::guest::core_textures::enabled() {
            return None;
        }
        if self.tail.get().is_some() {
            // `Tails::make` had one and did not show it.
            return self.nothing_there().then_some(NoTail::Zeros);
        }
        Some(if self.no_memory() {
            NoTail::Memory
        } else if crate::guest::core_textures::armed_over(self.address, self.needed_for_tail()) {
            NoTail::ReadOnly
        } else {
            NoTail::Protection
        })
    }

    /// How often the title has written its bytes, as far as somebody counts.
    pub(super) fn tail_version(&self) -> Option<u64> {
        self.tail_counter().map(|watch| watch.version())
    }

    pub(super) fn tail_count(&self) -> Option<crate::guest::core_textures::Count> {
        self.tail_counter().map(crate::guest::core_textures::Count::of)
    }

    fn tail_counter(&self) -> Option<&Arc<crate::guest::core_textures::Watch>> {
        // Always of the same watch, or each change of it would look like a write.
        let alone = self.tail_bytes.get();
        alone.or_else(|| self.core_watch.get()?.as_ref())
    }

    pub(super) fn tail_old(&self) -> bool {
        self.tail.get().is_some_and(|tail| self.tail_version().is_some_and(|version| tail.old(version)))
    }

    /// What is in its image comes from copies of title memory alone.
    pub(super) fn by_copy(&self) -> bool {
        self.standalone_sampled()
            && self.layout.addressable()
            && !self.is_alias()
            && !self.native_contents.load(Ordering::Acquire)
            && !self.resource.is_guest_gpu_written()
    }

    /// Everything copied into its image so far is there on the card.
    pub(super) fn is_through(&self) -> bool {
        self.filled.load(Ordering::Acquire) && self.uploads_done.load(Ordering::SeqCst) >= self.uploads()
    }

    /// How many copies have to be through until its image has the picture of
    /// now. `None` if it has, or if that is not known by copies.
    pub(super) fn waits_for_copy(&self) -> Option<u64> {
        if !super::descriptors::hold::on() || !self.by_copy() {
            return None;
        }
        let new = self.filled.load(Ordering::Acquire) && !self.has_old_bytes();
        let count = self.uploads() + u64::from(!new);
        (self.uploads_done.load(Ordering::SeqCst) < count).then_some(count)
    }

    /// `view` hears when a copy is through. Whether what it waits for is.
    pub(super) fn tell(&self, view: &Arc<super::descriptors::View>) -> bool {
        self.told.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(view));
        self.tells.store(true, Ordering::SeqCst);
        view.waited_for(self.uploads_done.load(Ordering::SeqCst))
    }

    /// The card is done with the first `n` copies. Those that waited for that go
    /// to `ready`.
    pub(super) fn through(&self, n: u64, ready: &mut Vec<Arc<super::descriptors::View>>) {
        self.uploads_done.fetch_max(n, Ordering::SeqCst);
        if !self.tells.load(Ordering::SeqCst) {
            return;
        }
        let mut told = self.told.lock().unwrap_or_else(|e| e.into_inner());
        told.retain(|view| match view.upgrade() {
            Some(view) if view.waited_for(n) => {
                ready.push(view);
                false
            }
            Some(view) => view.waits(),
            None => false,
        });
        self.tells.store(!told.is_empty(), Ordering::SeqCst);
    }

    /// As a copy of its bytes was recorded. How many that makes.
    #[cfg(test)]
    pub(super) fn copied_for_test(&self) -> u64 {
        self.defer_until_published();
        self.note_filled();
        self.uploads.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// Its image stands in for one of another texture and stays as it is.
    pub(super) fn freeze(&self) {
        self.frozen.fetch_add(1, Ordering::AcqRel);
    }

    pub(super) fn unfreeze(&self) {
        let _ = self.frozen.fetch_update(Ordering::AcqRel, Ordering::Acquire, |frozen| frozen.checked_sub(1));
    }

    /// Whoever it stands in for, now its own picture is wanted.
    pub(super) fn thaw(&self) {
        if self.frozen.swap(0, Ordering::AcqRel) != 0 {
            self.thaws.fetch_add(1, Ordering::AcqRel);
        }
    }

    pub(super) fn thaws(&self) -> u32 {
        self.thaws.load(Ordering::Acquire)
    }

    /// A copy into it has to wait. True for the first.
    pub(super) fn put_off(&self) -> bool {
        !self.put_off.swap(true, Ordering::AcqRel)
    }

    /// Whether one waits that can go now.
    pub(super) fn was_put_off(&self) -> bool {
        !self.is_frozen() && self.put_off.swap(false, Ordering::AcqRel)
    }

    pub(super) fn is_frozen(&self) -> bool {
        self.frozen.load(Ordering::Acquire) != 0
    }

    /// Nothing was put into the image it has, by the title's memory or the card.
    pub(super) fn never_filled(&self) -> bool {
        !self.filled.load(Ordering::Acquire)
            && self.standalone_sampled()
            && self.layout.addressable()
            && !self.is_alias()
            && !self.native_contents.load(Ordering::Acquire)
            && !self.resource.is_guest_gpu_written()
    }

    /// Its copy failed, and its memory is as it was then: an image would only
    /// be black.
    pub(super) fn waits_for_memory(&self, frame: u64) -> bool {
        self.never_filled() && (!self.stale() || self.is_missing(frame))
    }

    fn is_missing(&self, frame: u64) -> bool {
        self.missing.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|missing| {
            missing.published.load(Ordering::Acquire) == missing.revision
                && frame.saturating_sub(missing.tried) < MISSING_FRAMES
        })
    }

    /// Its copy failed in `frame`. Most of those errors are ones a later try
    /// can get past, so it stays stale and nothing keeps it from being made
    /// anew at once: when there is no memory at all, that is for nothing.
    pub(super) fn note_missing(&self, frame: u64) {
        use crate::guest::GuestRangeKind::{DeadXMem, Unmapped};
        let Ok(published) = crate::guest::watch_publication(self.address, self.source_bytes) else { return };
        let revision = published.load(Ordering::Acquire);
        // After the watch: what is mapped from here on is noticed.
        if !matches!(crate::guest::classify_guest_range(self.address, self.source_bytes), Unmapped | DeadXMem) {
            return;
        }
        let mut missing = self.missing.lock().unwrap_or_else(|e| e.into_inner());
        let since = missing.as_ref().map_or(frame, |missing| missing.since);
        *missing = Some(Missing { published, revision, tried: frame, since });
    }

    /// Whether its last copy was recorded in a frame behind `frame`.
    pub(super) fn copied_after(&self, frame: u64) -> bool {
        self.copied_at.load(Ordering::Relaxed) > frame
    }

    pub(super) fn note_copy_failed(&self) {
        self.copy_failed.store(true, Ordering::Relaxed);
    }

    /// The command buffer with its last copy never gets to the card: the next
    /// one is due, whatever the watches say.
    pub(super) fn copy_lost(&self) {
        self.copied.store(0, Ordering::Relaxed);
        self.again.store(true, Ordering::Release);
    }

    /// That one did not get there either. It waits for new bytes.
    pub(super) fn give_copy_up(&self) {
        self.defer_until_published();
        self.again.store(false, Ordering::Release);
        self.note_copy_failed();
    }

    /// Whether the last copy of its bytes failed.
    pub(super) fn copy_failed(&self) -> bool {
        self.copy_failed.load(Ordering::Relaxed)
    }

    /// A shader samples it, and the title has no memory there.
    pub(super) fn sampled_missing(&self, frame: u64) {
        let n = HEALED[3].fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 40 || n.is_power_of_two() {
            let since = self.missing.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|missing| missing.since);
            // How much of it is there, page by page.
            let pages = self.source_bytes.div_ceil(4096);
            let there = (0..pages.min(256)).filter(|page| {
                !matches!(
                    crate::guest::classify_guest_range(self.address + page * 4096, 4),
                    crate::guest::GuestRangeKind::Unmapped | crate::guest::GuestRangeKind::DeadXMem
                )
            }).count();
            eprintln!(
                "oldwolf texture sampled without memory | n={n} frame={frame} since={} {}x{} format={} levels={} pages={pages} there={there} {}",
                since.unwrap_or(0), self.desc.width, self.desc.height, self.desc.format, self.desc.mip_levels, self.state(),
            );
        }
    }

    /// A few words from all over its bytes; 0 when they cannot be read.
    fn spots(&self) -> u64 {
        const SPOTS: u64 = 16;
        const K: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut sum = K;
        for n in 0..SPOTS {
            let mut words = [0u8; 64];
            let last = self.source_bytes.saturating_sub(64);
            let at = last * n / (SPOTS - 1) / 64 * 64;
            let size = self.source_bytes.min(64) as usize;
            if crate::copy_backing::read(self.address + at, &mut words[..size]).is_err() {
                return 0;
            }
            for word in words.chunks_exact(8) {
                let word = u64::from_le_bytes(word.try_into().expect("eight bytes"));
                sum = (sum ^ word).wrapping_mul(K).rotate_left(31);
            }
        }
        sum | 1
    }

    /// Whether its bytes are the ones of the last copy, as far as a few words from
    /// all over it tell. A watch counts whole pages, and what lies beside it in
    /// one is written as well.
    pub(super) fn looks_the_same(&self) -> bool {
        let copied = self.copied.load(Ordering::Relaxed);
        copied != 0 && self.spots() == copied
    }

    /// Right after its copy was recorded.
    pub(super) fn note_copied(&self, frame: u64) {
        self.copied.store(if heal() && self.standalone_sampled() { self.spots() } else { 0 }, Ordering::Relaxed);
        self.copied_at.store(frame, Ordering::Relaxed);
        self.copy_failed.store(false, Ordering::Relaxed);
        if let Some(missing) = self.missing.lock().unwrap_or_else(|e| e.into_inner()).take() {
            HEALED[4].fetch_add(1, Ordering::Relaxed);
            HEALED[5].fetch_add(frame.saturating_sub(missing.since), Ordering::Relaxed);
        }
    }

    /// A shader samples it, and no watch says that its bytes are other ones
    /// than at the copy. True when they are: the next copy is due.
    pub(super) fn written_unseen(&self, frame: u64) -> bool {
        let copied = self.copied.load(Ordering::Relaxed);
        let age = frame.saturating_sub(self.copied_at.load(Ordering::Relaxed));
        if copied == 0 || age == 0 || age > HEAL_FRAMES || !heal() {
            return false;
        }
        // One late by three frames is seen soon enough: none was in run 145.
        if crate::live::on(crate::live::Id::ReadsHere) && !age.is_multiple_of(4) {
            return false;
        }
        let now = self.spots();
        // A watch that has noticed by now does it.
        if now == 0 || now == copied || self.needs_upload() || self.native_contents.load(Ordering::Acquire) {
            return false;
        }
        self.again.store(true, Ordering::Release);
        let n = HEALED[1].fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 40 || n.is_power_of_two() {
            let watch = match self.core_watch.get() {
                None => "none",
                Some(None) => "refused",
                Some(Some(watch)) if watch.abandoned() => "abandoned",
                Some(Some(_)) => "core",
            };
            eprintln!(
                "oldwolf texture written unseen | n={n} frame={frame} {}x{} format={} levels={} frames_after_copy={age} watch={watch} was_empty={} {}",
                self.desc.width, self.desc.height, self.desc.format, self.desc.mip_levels,
                u8::from(self.empty.load(Ordering::Relaxed)), self.state(),
            );
        }
        true
    }

    /// Finds who watches its bytes, for a copy to come (`COPIES_READY`). That is
    /// a look at its pages and a place in the lists of all watches.
    pub(super) fn find_watch(&self) {
        if crate::live::on(crate::live::Id::CopiesReady) && self.core_watch.get().is_none() {
            let _ = self.core_source(&self.resource.device);
        }
    }

    /// Right after it was filled.
    pub(super) fn note_empty(&self) {
        let mut lap = Instant::now();
        self.look_whether_empty();
        Self::lap(8, &mut lap);
    }

    fn look_whether_empty(&self) {
        let mut start = [0; 4096];
        let start = &mut start[..self.source_bytes.min(4096) as usize];
        // One line tells it of most.
        let line = start.len().min(64);
        let written = crate::live::on(crate::live::Id::ReadsByLine)
            && (crate::copy_backing::read(self.address, &mut start[..line]).is_err()
                || start[..line].iter().any(|&byte| byte != 0));
        let empty = !written
            && !self.native_contents.load(Ordering::Acquire)
            && crate::copy_backing::read(self.address, start).is_ok()
            && start.iter().all(|&byte| byte == 0);
        self.empty.store(empty, Ordering::Release);
        EMPTY[0].fetch_add(u64::from(empty), Ordering::Relaxed);
    }

    /// A shader sampled its image.
    pub(super) fn sampled_empty(&self) {
        if self.empty.load(Ordering::Relaxed) && self.empty.swap(false, Ordering::AcqRel) {
            EMPTY[1].fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(super) fn address(&self) -> u64 {
        self.address
    }

    pub(super) fn compact_residency(&self) -> bool {
        self.resident_base.load(Ordering::Acquire) != 0
    }

    pub(super) fn touch(&self, frame: u64) {
        self.last_used_frame.store(frame, Ordering::Relaxed);
    }

    pub(super) fn last_used(&self) -> u64 {
        self.last_used_frame.load(Ordering::Relaxed)
    }

    /// Frames since a shader last sampled it. One that is new and was not sampled
    /// yet counts from the first time this is asked.
    pub(super) fn quiet_for(&self, frame: u64) -> u64 {
        let since = match self.quiet_since.compare_exchange(0, frame.max(1), Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => frame,
            Err(since) => since,
        };
        frame.saturating_sub(since.max(self.last_used()))
    }

    pub(super) fn source_bytes(&self) -> u64 {
        self.source_bytes
    }

    pub(super) fn guest_range(&self) -> Option<std::ops::Range<u64>> {
        (self.address != 0 && self.source_bytes != 0)
            .then(|| self.address..self.address.saturating_add(self.source_bytes))
    }

    /// It wants to hear when the host loads something into its memory. For who
    /// has just made its image or its tail.
    pub(super) fn listen(self: &Arc<Self>) {
        if !crate::live::on(crate::live::Id::TextureWritten) || !crate::guest::core_textures::enabled() {
            return;
        }
        let me = || {
            let me: Arc<dyn std::any::Any + Send + Sync> = self.clone();
            Arc::downgrade(&me)
        };
        if let Some(Some(watch)) = self.core_watch.get() {
            return watch.own(me);
        }
        if self.ear.get().is_none()
            && self.standalone_sampled()
            && let Some(watch) = crate::guest::core_textures::listen(self.address, self.source_bytes)
        {
            let _ = self.ear.set(watch);
        }
        if let Some(watch) = self.ear.get() {
            watch.own(me);
        }
    }

    pub(super) fn note_loaded(&self, frame: u64) {
        self.loaded_at.store(frame.max(1), Ordering::Relaxed);
    }

    /// Whether it got new bytes before `frame` began, as far as it heard of it.
    pub(super) fn loaded_before(&self, frame: u64) -> bool {
        let at = self.loaded_at.load(Ordering::Relaxed);
        at != 0 && at < frame
    }

    /// For the log: frames since its last copy, and since it last heard of a load.
    pub(super) fn ages(&self, frame: u64) -> (u64, Option<u64>) {
        let loaded = self.loaded_at.load(Ordering::Relaxed);
        let copied = frame.saturating_sub(self.copied_at.load(Ordering::Relaxed));
        (copied, (loaded != 0).then(|| frame.saturating_sub(loaded)))
    }

    /// Whether it may be copied once more in `frame` for new bytes: one that is
    /// written piece by piece would be copied for each. Asked by one at a time.
    pub(super) fn takes_a_piece(&self, frame: u64) -> bool {
        const AT_MOST: u64 = 4;
        let known = self.pieces.load(Ordering::Relaxed);
        let so_far = if known >> 3 == frame { known & 7 } else { 0 };
        if so_far < AT_MOST {
            self.pieces.store(frame << 3 | so_far + 1, Ordering::Relaxed);
        }
        so_far < AT_MOST
    }

    /// For the log: its bytes are other ones because the title mapped other
    /// memory there, and not only because something was written.
    pub(super) fn mapped_anew(&self) -> bool {
        self.stale() || self.core_watch.get().is_some_and(|watch| watch.as_ref().is_some_and(|watch| watch.released()))
    }

    /// The host is not through with it yet.
    pub(super) fn landing(&self) -> bool {
        crate::guest::core_textures::landing(self.address, self.source_bytes)
    }

    /// The same, by what [`crate::guest::core_textures::active`] said.
    pub(super) fn landing_in(&self, active: &[(u64, u64)]) -> bool {
        crate::guest::core_textures::landing_in(active, self.address, self.source_bytes)
    }

    /// True for the first who wants it made anew at once.
    pub(super) fn renew(&self) -> bool {
        !self.renewing.swap(true, Ordering::AcqRel)
    }

    pub(super) fn renewed(&self) {
        self.renewing.store(false, Ordering::Release);
    }

    /// A shader sampled it for the first time, `frames` after it was made.
    pub(super) fn first_sampled(&self, frames: u64) {
        count_ahead(self.ahead.place(), 1);
        count_ahead(7 + class(frames, &[4, 16, 60]), 1);
    }

    /// True for the first who puts it in the line of those on the screen.
    pub(super) fn try_mark_seen(&self) -> bool {
        !self.seen.swap(true, Ordering::AcqRel)
    }

    pub(super) fn is_seen(&self) -> bool {
        self.seen.load(Ordering::Acquire)
    }

    pub(super) fn clear_seen(&self) {
        self.seen.store(false, Ordering::Release);
    }

    pub(super) fn try_mark_queued(&self) -> bool {
        !self.queued.swap(true, Ordering::AcqRel)
    }

    pub(super) fn clear_queued(&self) {
        self.queued.store(false, Ordering::Release);
    }

    /// Whether this texture's Vulkan image can be evicted and losslessly
    /// re-created from title memory on next use.
    pub(super) fn evictable(&self) -> bool {
        self.is_resident.load(Ordering::Acquire)
            && self.layout.addressable()
            && !self.native_contents.load(Ordering::Acquire)
            && !self.is_alias()
            && !self.resource.is_guest_gpu_written()
            && !(super::title_memory::share_address_images() && self.desc.flags & 7 != 0)
            && !matches!(self.resource.allocation, Allocation::Image(_))
    }

    /// Evict the resident Vulkan image, returning it so the caller can retire
    /// it once no GPU batch references it.
    pub(super) fn evict(&self) -> Option<Arc<Image>> {
        if !self.evictable() {
            return None;
        }
        let old = {
            let mut guard = self.resident.lock().unwrap_or_else(|e| e.into_inner());
            let old = guard.take()?;
            self.is_resident.store(false, Ordering::Release);
            old
        };
        if self.ahead.left(self.source_bytes) {
            WASTED.fetch_add(1, Ordering::Relaxed);
            count_ahead(3 + self.ahead.place(), 1);
            count_ahead(6, self.source_bytes);
            let edge = u64::from(self.desc.height).max(self.desc.width.into());
            count_ahead(11 + class(edge, &[256, 1024]), 1);
        }
        self.filled.store(false, Ordering::Release);
        // Who has the image keeps it as it is, and the next one is another.
        self.frozen.store(0, Ordering::Release);
        *self.publication.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.fingerprint.store(0, Ordering::Release);
        if crate::copy_backing::write_watch::indexed_textures() {
            self.mip_stamps.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        *self.write_stamp.lock().unwrap_or_else(|e| e.into_inner()) = None;
        let abandoned = self.sampled_source.lock().unwrap_or_else(|e| e.into_inner()).take();
        drop(abandoned);
        self.resource.clear_guest_image();
        Some(old)
    }

    pub(super) fn needs_upload(&self) -> bool {
        if self.resolve_alias().is_some() || self.resource.is_guest_writable() {
            return false;
        }
        if let Some(dirty) = self.core_dirty() {
            return self.layout.addressable() && (dirty || self.stale());
        }
        self.layout.addressable() && (self.stale() || (
            (!crate::image_memory::scratch_budget()
                || self.last_refresh_frame.load(Ordering::Relaxed) != crate::copy_backing::frame_number())
                && self.rewritten()
        ))
    }

    /// Whether its image has older bytes than title memory, as far as a look
    /// at a few atomics tells.
    pub(super) fn has_old_bytes(&self) -> bool {
        self.uploads() != 0
            && self.layout.addressable()
            && !self.is_alias()
            && (self.core_dirty() == Some(true) || self.stale())
    }

    /// `Some(written since the last detile)` for a texture kept by a core
    /// watch (atomics only); `None`: the old checks.
    fn core_dirty(&self) -> Option<bool> {
        let watch = self.core_watch.get()?.as_ref()?;
        if watch.abandoned() || self.native_contents.load(Ordering::Acquire) {
            return None;
        }
        Some(watch.dirty())
    }

    /// The core watch for this upload: its bytes are all in a core section
    /// and the GPU has not written them (`native_contents`). Decided at the
    /// texture's first upload.
    fn core_source(&self, device: &Device) -> Option<&Arc<crate::guest::core_textures::Watch>> {
        if !crate::guest::core_textures::enabled() || self.native_contents.load(Ordering::Acquire) {
            return None;
        }
        let find = || {
            for_a_copy(|| crate::guest::core_memory::resolve(&device.gpu, self.address, self.source_bytes)).0?;
            crate::guest::core_textures::watch(self.address, self.source_bytes)
        };
        if heal() && self.core_watch.get().is_none() {
            // Its memory can be there the next time: a no is not kept.
            let _ = self.core_watch.set(Some(find()?));
        }
        self.core_watch.get_or_init(find).as_ref().filter(|watch| !watch.abandoned())
    }

    /// Whether a refresh reads title memory with the CPU, which must then be
    /// past every GPU write to it.
    pub(super) fn read_by_cpu(&self, device: &Device) -> bool {
        self.core_source(device).is_none()
    }

    /// The watch that alone told of writes is gone for good, or the switch was
    /// turned off: the next copy goes back to the old checks.
    fn lost_its_watch(&self) -> bool {
        self.by_watch.load(Ordering::Acquire)
            && (!crate::live::on(crate::live::Id::TextureOwnWrites) || !self.core_watch.get().is_some_and(|watch| watch.as_ref().is_some_and(|watch| !watch.abandoned())))
    }

    fn stale(&self) -> bool {
        self.again.load(Ordering::Acquire) || self.lost_its_watch() || self
                .publication
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .as_ref()
                .map_or_else(
                    || !self.native_contents.load(Ordering::Acquire),
                    |(publication, revision)| publication.load(Ordering::Acquire) != *revision,
                )
    }

    /// The fingerprint of the title's bytes now, for textures small enough
    /// to check; 0 when not checked.
    fn current_fingerprint(&self) -> u64 {
        if !recheck_on() || self.source_bytes > RECHECK_BYTES || self.native_contents.load(Ordering::Acquire) {
            return 0;
        }
        fingerprint_committed(self.address, self.source_bytes)
    }

    /// Whether the title rewrote the bytes since the last upload.
    fn rewritten(&self) -> bool {
        let _time = crate::copy_backing::timing::measure(crate::copy_backing::timing::Phase::Textures);
        if crate::copy_backing::write_watch::track_textures()
            && !self.native_contents.load(Ordering::Acquire)
        {
            if let Some(stamp) = self.write_stamp.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                return stamp.changed();
            }
        }
        if crate::copy_backing::write_watch::indexed_textures()
            && !self.native_contents.load(Ordering::Acquire)
        {
            let mips = self.mip_stamps.lock().unwrap_or_else(|e| e.into_inner());
            if !mips.is_empty() {
                return mips.iter().flatten().any(|stamp| stamp.changed());
            }
        }
        let before = self.fingerprint.load(Ordering::Acquire);
        before != 0 && self.current_fingerprint() != before
    }

    pub(super) fn written(&self) {
        if let Ok(publication) = crate::guest::watch_publication(self.address, self.source_bytes) {
            let revision = publication.load(Ordering::Acquire);
            *self.publication.lock().unwrap_or_else(|e| e.into_inner()) =
                Some((publication, revision));
        }
        self.native_contents.store(true, Ordering::Release);
        let abandoned = self.sampled_source.lock().unwrap_or_else(|e| e.into_inner()).take();
        drop(abandoned);
    }

    /// Record the current virtual publication when a texture's pages are
    /// completely unmapped so we do not retry every frame; any future XMem
    /// mapping into this range bumps the revision and triggers an upload.
    pub(super) fn defer_until_published(&self) {
        if let Ok(publication) = crate::guest::watch_publication(self.address, self.source_bytes) {
            let revision = publication.load(Ordering::Acquire);
            *self.publication.lock().unwrap_or_else(|e| e.into_inner()) =
                Some((publication, revision));
        }
    }

    pub(super) fn complete(&self, upload: &Upload) {
        self.again.store(false, Ordering::Release);
        *self
            .publication
            .lock()
            .unwrap_or_else(|error| error.into_inner()) =
            Some((upload.publication.clone(), upload.revision));
        if crate::copy_backing::write_watch::track_textures() {
            *self.write_stamp.lock().unwrap_or_else(|e| e.into_inner()) = upload.write_stamp.clone();
        }
        for (stamp, revision) in &upload.snapshot_revisions {
            stamp.uploaded(*revision);
        }
        if let Some(stamps) = &upload.mip_stamps {
            self.mip_stamps.lock().unwrap_or_else(|e| e.into_inner()).clone_from(stamps);
        }
        self.fingerprint.store(upload.fingerprint, Ordering::Release);
        self.uploads.fetch_add(1, Ordering::Relaxed);
        self.note_filled();
    }

    pub(super) fn note_filled(&self) {
        self.filled.store(true, Ordering::Release);
    }

    /// Bring-up: uploads, GPU-written, fingerprint and its address.
    pub(super) fn state(&self) -> String {
        format!(
            "placed@{:#x} bytes={} uploads={} gpu={} fp={:x}",
            self.address,
            self.source_bytes,
            self.uploads.load(Ordering::Relaxed),
            self.native_contents.load(Ordering::Relaxed),
            self.fingerprint.load(Ordering::Relaxed)
        )
    }

    pub(super) fn uploads(&self) -> u64 {
        self.uploads.load(Ordering::Relaxed)
    }

    fn footprint(&self, image: &Image, dirty: u32) -> Result<Footprint> {
        let volume = image.kind == vk::ImageType::TYPE_3D;
        let base = self.resident_base.load(Ordering::Acquire);
        let levels = self.first.max(base)..self.last;
        let work_out = || self.footprint_of(image.extent, image.depth, image.layers, volume, base, levels.clone(), dirty);
        if dirty != u32::MAX || !crate::live::on(crate::live::Id::DetileTables) {
            return work_out();
        }
        // The layout comes from the description alone.
        let alike = Alike {
            desc: ResourceDesc { alignment: 0, ..self.desc },
            first: self.first,
            levels: (levels.start, levels.end),
            base,
            extent: (image.extent.width, image.extent.height, image.depth),
            layers: image.layers,
            volume,
        };
        let known = FOOTPRINTS.lock().unwrap_or_else(|e| e.into_inner()).get(&alike).cloned();
        if let Some(known) = known {
            return Ok((*known).clone());
        }
        let new = work_out()?;
        let mut all = FOOTPRINTS.lock().unwrap_or_else(|e| e.into_inner());
        if all.len() >= FOOTPRINTS_AT_MOST {
            all.clear();
        }
        all.insert(alike, Arc::new(new.clone()));
        Ok(new)
    }

    /// Where `levels` lie in title memory, and where they go in an image of
    /// this size whose first level is `base`.
    #[allow(clippy::too_many_arguments)]
    fn footprint_of(
        &self, extent: vk::Extent2D, depth: u32, layers: u32, volume: bool, base: u32, levels: std::ops::Range<u32>,
        dirty: u32,
    ) -> Result<(Vec<Mip>, Vec<u32>, u64)> {
        let block = self.layout.desc.block;
        let element = self.layout.desc.element_bytes;
        let whole = depth;
        let mut mips = Vec::with_capacity((self.last - self.first) as usize);
        let mut offsets = Vec::new();
        let mut linear = 0u64;
        for level in levels {
            if dirty & (1 << level) == 0 {
                continue;
            }
            let native_level = level - base;
            let width = (extent.width >> native_level).max(1);
            let height = (extent.height >> native_level).max(1);
            let depth = (whole >> native_level).max(1);
            let blocks_x = width.div_ceil(block);
            let blocks_y = height.div_ceil(block);
            let slices = if volume { depth } else { layers };
            let first_offset = offsets.len();
            let offset = |x, y, z| {
                self.layout.offset(level, x, y, z).map_err(|error| {
                    anyhow::anyhow!("placed texture mip {level} coordinate {x},{y},{z}: {error:?}")
                })
            };
            let origin = u32::try_from(offset(0, 0, 0)?)?;
            let mut highest = 0;
            let mut lowest = 0;
            // Addressable XSX layouts separate X, Y and Z into independent sums.
            // Store deltas for X and Z and the absolute contribution for Y.
            for (axis, length) in [blocks_x, blocks_y, slices].into_iter().enumerate() {
                let mut high = 0;
                let mut low = u32::MAX;
                for i in 0..length {
                    let mut at = [0; 3];
                    at[axis] = i;
                    let value = u32::try_from(offset(at[0], at[1], at[2])?)?;
                    high = high.max(value);
                    low = low.min(value);
                    offsets.push(if axis == 1 {
                        value
                    } else {
                        value.wrapping_sub(origin)
                    });
                }
                highest += u64::from(high);
                lowest += u64::from(low);
            }
            let start = (lowest - 2 * u64::from(origin)) & !3;
            let end = highest - 2 * u64::from(origin) + u64::from(element);
            ensure!(
                end <= self.source_bytes,
                "placed texture mip addresses exceed published range"
            );
            let row_bytes = (blocks_x * element).next_multiple_of(4);
            linear = linear.next_multiple_of(u64::from(element.max(4)));
            let region = vk::BufferImageCopy::default()
                .buffer_offset(linear)
                .buffer_row_length(row_bytes / element * block)
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .mip_level(native_level)
                        .layer_count(layers),
                )
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth,
                });
            mips.push(Mip {
                width: blocks_x,
                height: blocks_y,
                slices,
                first_offset,
                linear,
                region,
                level,
                source: start..end,
            });
            linear += u64::from(row_bytes) * u64::from(blocks_y) * u64::from(slices);
        }
        Ok((mips, offsets, linear))
    }

    pub(super) unsafe fn upload(
        &self,
        device: &Device,
        target: &Image,
        cmd: vk::CommandBuffer,
        recording: &mut Recording<'_>,
        initialized: bool,
    ) -> Result<Upload> {
        unsafe { self.upload_bytes(device, target, cmd, recording, initialized, true) }
    }

    pub(super) unsafe fn upload_bytes(
        &self,
        device: &Device,
        target: &Image,
        cmd: vk::CommandBuffer,
        recording: &mut Recording<'_>,
        initialized: bool,
        fingerprint_upload: bool,
    ) -> Result<Upload> {
        unsafe { self.upload_bytes_with_core(device, target, cmd, recording, initialized, fingerprint_upload, None) }
    }

    unsafe fn upload_bytes_with_core(
        &self,
        device: &Device,
        target: &Image,
        cmd: vk::CommandBuffer,
        recording: &mut Recording<'_>,
        initialized: bool,
        fingerprint_upload: bool,
        known_core: Option<Option<&Arc<crate::guest::core_textures::Watch>>>,
    ) -> Result<Upload> {
        ensure!(
            self.layout.addressable() && target.aspect == vk::ImageAspectFlags::COLOR,
            "placed texture upload requires an addressable single-sample color layout"
        );
        let source = self.prepare_source_with_core(device, target, initialized, fingerprint_upload, false, known_core)?;
        unsafe { self.record_source(device, target, cmd, recording, initialized, source) }
    }

    /// Bindless sampling already has a publication-pending path. Keep snapshot
    /// arming, host reads and mapped staging allocation off its submit thread
    /// for large streaming textures, while uploading small UI LUTs and small
    /// already-resident CPU-updated textures (such as the 4 MiB font glyph
    /// atlas) synchronously so dynamic glyphs and gradients never miss frames.
    pub(super) unsafe fn upload_sampled(
        self: &Arc<Self>,
        device: &Ref<Device>,
        target: &Arc<Image>,
        cmd: vk::CommandBuffer,
        recording: &mut Recording<'_>,
        initialized: bool,
    ) -> Result<Upload> {
        let fast_watch = crate::live::on(crate::live::Id::FastCoreWatch);
        let mut lap = Instant::now();
        let core = self.core_source(device);
        Self::lap(7, &mut lap);
        let has_core = if fast_watch { core.is_some() } else { self.core_source(device).is_some() };
        if !async_texture_snapshots() || !recheck_on() || self.source_bytes > 64 << 20
            || sync_sampled_upload(self.source_bytes, initialized && !(device.gpu.births.is_open() && self.uploads() == 0))
            || self.native_contents.load(Ordering::Acquire)
            || has_core
        {
            if heal() {
                // One asked for before its memory could be watched.
                drop(self.sampled_source.lock().unwrap_or_else(|e| e.into_inner()).take());
            }
            if fast_watch {
                return unsafe { self.upload_bytes_with_core(device, target, cmd, recording, initialized, true, Some(core)) };
            }
            return unsafe { self.upload(device, target, cmd, recording, initialized) };
        }
        let Some(worker) = snapshot_worker() else {
            return unsafe { self.upload(device, target, cmd, recording, initialized) };
        };
        let _time = crate::copy_backing::timing::measure(crate::copy_backing::timing::Phase::Textures);
        let mip_base = self.resident_base.load(Ordering::Acquire);
        let mut pending = self.sampled_source.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(request) = pending.as_ref() {
            match request.ready.try_recv() {
                Ok((result, _budget)) => {
                    let compatible = request.mip_base == mip_base && request.initialized == initialized;
                    *pending = None;
                    drop(pending);
                    let source = result?;
                    if !compatible
                        || source.publication.load(Ordering::Acquire) != source.revision
                        || source.snapshots.iter().any(|(_, snapshot)| snapshot.changed())
                        || source.write_stamp.as_ref().is_some_and(|stamp| stamp.changed())
                        || crate::copy_backing::write_watch::may_be_written(self.address, self.source_bytes)
                    {
                        return Err(SnapshotPending.into());
                    }
                    drop(_time);
                    return unsafe { self.record_source(device, target, cmd, recording, initialized, source) };
                }
                Err(TryRecvError::Empty) => return Err(SnapshotPending.into()),
                Err(TryRecvError::Disconnected) => *pending = None,
            }
        }

        let budget = SnapshotBudget::reserve(self.source_bytes.next_multiple_of(4)).ok_or(SnapshotPending)?;
        let (tx, ready) = mpsc::sync_channel(1);
        let device = device.clone();
        let target = target.clone();
        let texture = Arc::downgrade(self);
        let lease = crate::guest::AddressLease::capture(self.address, self.source_bytes);
        worker.try_send(Box::new(move || {
            let Some(texture) = texture.upgrade() else { return };
            let started = Instant::now();
            let result = if lease.unchanged() && texture.resident_base.load(Ordering::Acquire) == mip_base {
                texture.prepare_source(&device, &target, initialized, true, true)
            } else {
                Err(SnapshotPending.into())
            };
            let result = if lease.unchanged() { result } else { Err(SnapshotPending.into()) };
            crate::copy_backing::timing::texture_worker(started.elapsed());
            let _ = tx.try_send((result, budget));
        })).map_err(|_| SnapshotPending)?;
        *pending = Some(PendingSource { mip_base, initialized, ready });
        Err(SnapshotPending.into())
    }

    /// Nanoseconds since the start of what one copy from core memory costs the
    /// submit thread: where its levels lie, the watch on its mappings, the buffer
    /// they are in, the checks, the buffer of offsets, the commands, the watch on
    /// its bytes. Then finding that watch at first, and whether it is empty. Last,
    /// what is not from core memory: the time, how many, and how many of them
    /// because the card wrote them.
    fn lap(what: usize, since: &mut Instant) {
        let now = Instant::now();
        UPLOAD_PARTS[what].fetch_add((now - *since).as_nanos() as u64, Ordering::Relaxed);
        *since = now;
    }

    fn prepare_source(
        &self, device: &Device, target: &Image, initialized: bool, fingerprint_upload: bool, background: bool,
    ) -> Result<PreparedSource> {
        self.prepare_source_with_core(device, target, initialized, fingerprint_upload, background, None)
    }

    fn prepare_source_with_core(
        &self,
        device: &Device,
        target: &Image,
        initialized: bool,
        fingerprint_upload: bool,
        background: bool,
        known_core: Option<Option<&Arc<crate::guest::core_textures::Watch>>>,
    ) -> Result<PreparedSource> {
        let mut lap = Instant::now();
        let core = match known_core {
            Some(core) => core,
            None => self.core_source(device),
        };
        Self::lap(7, &mut lap);
        if let Some(watch) = core {
            // The GPU reads the title's bytes in place, as the console's
            // texture units do: no snapshot, staging or fingerprint.
            let (mips, offsets, linear_size) = self.footprint(target, u32::MAX)?;
            Self::lap(0, &mut lap);
            // The other one moves with every write to the 64 KiB around it, and
            // a dozen small textures lie in one such page: when one was loaded,
            // all of them were detiled again.
            let by_watch = crate::live::on(crate::live::Id::TextureOwnWrites);
            let publication = if by_watch {
                crate::guest::watch_mapping_publication(self.address, self.source_bytes)?
            } else {
                crate::guest::watch_publication(self.address, self.source_bytes)?
            };
            self.by_watch.store(by_watch, Ordering::Release);
            let revision = publication.load(Ordering::Acquire);
            Self::lap(1, &mut lap);
            let (found, pages) = for_a_copy(|| device.buffer_at_for(self.address, self.source_bytes, "texture upload"));
            let (source, source_offset) = found?;
            Self::lap(2, &mut lap);
            return Ok(PreparedSource {
                mips, offsets, linear_size, source, pages, source_offset, source_len: self.source_bytes, publication, revision,
                fingerprint: 0, write_stamp: None, mip_stamps: None, snapshots: Vec::new(), core: Some(watch.clone()),
            });
        }
        self.by_watch.store(false, Ordering::Release);
        struct Old(Instant);
        impl Drop for Old {
            fn drop(&mut self) {
                UPLOAD_PARTS[9].fetch_add(self.0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }
        let _old = (!background).then(|| {
            UPLOAD_PARTS[10].fetch_add(1, Ordering::Relaxed);
            UPLOAD_PARTS[11].fetch_add(u64::from(self.native_contents.load(Ordering::Acquire)), Ordering::Relaxed);
            Old(Instant::now())
        });
        let arm_deadline = background.then(|| Instant::now() + std::time::Duration::from_millis(16));
        let stable = fingerprint_upload && stable_texture_uploads()
            && !self.native_contents.load(Ordering::Acquire);
        let indexed = stable && recheck_on() && self.source_bytes <= 64 << 20
            && crate::copy_backing::write_watch::indexed_textures();
        let current = indexed.then(|| self.publication.lock().unwrap_or_else(|e| e.into_inner()).clone()).flatten();
        let same_publication = current.as_ref().is_some_and(|(token, revision)| token.load(Ordering::Acquire) == *revision);
        let mut publication = if same_publication {
            current.expect("unchanged texture publication").0
        } else if indexed {
            crate::guest::watch_mapping_publication(self.address, self.source_bytes)?
        } else {
            crate::guest::watch_publication(self.address, self.source_bytes)?
        };
        let mut revision = publication.load(Ordering::Acquire);
        if stable && crate::copy_backing::write_watch::is_being_written(self.address, self.source_bytes) {
            return Err(SnapshotPending.into());
        }
        let mut stamps = if indexed && initialized && same_publication {
            self.mip_stamps.lock().unwrap_or_else(|e| e.into_inner()).clone()
        } else {
            Vec::new()
        };
        let mut dirty = u32::MAX;
        if !stamps.is_empty() {
            dirty = 0;
            for (level, stamp) in stamps.iter().enumerate().skip(self.first.max(self.resident_base.load(Ordering::Acquire)) as usize) {
                if stamp.as_ref().is_none_or(|stamp| stamp.changed()) {
                    dirty |= 1 << level;
                }
            }
            if dirty == 0 {
                // A caller can request an upload explicitly even with a clean stamp.
                dirty = u32::MAX;
            }
        }
        let (mut mips, mut offsets, mut linear_size) = self.footprint(target, dirty)?;
        let mut mip_stamps = None;
        let mut snapshots = Vec::new();
        if indexed {
            let _slow = SlowTextureSource::new("arm", self.address, self.source_bytes);
            let _time = (!background).then(|| crate::copy_backing::timing::measure(crate::copy_backing::timing::Phase::Textures));
            stamps.resize_with(self.last as usize, || None);
            let mut covered = true;
            for mip in &mips {
                let slot = &mut stamps[mip.level as usize];
                if crate::image_memory::scratch_budget() {
                    if slot.is_none() {
                        *slot = crate::copy_backing::write_watch::RangeStamp::capture_until(
                            self.address + mip.source.start, mip.source.end - mip.source.start, arm_deadline,
                        ).map_err(|_| SnapshotPending)?.map(Arc::new);
                    }
                    if let Some(stamp) = slot {
                        let snapshot = stamp.refresh(arm_deadline).ok_or(SnapshotPending)?;
                        snapshots.push((stamp.clone(), snapshot));
                    } else {
                        covered = false;
                    }
                } else {
                    *slot = crate::copy_backing::write_watch::RangeStamp::capture(
                        self.address + mip.source.start, mip.source.end - mip.source.start,
                    ).map(Arc::new);
                    covered &= slot.is_some();
                }
            }
            if covered {
                mip_stamps = Some(stamps);
            } else if dirty != u32::MAX {
                // Re-establish the conservative path if a page ceased to be trackable.
                (mips, offsets, linear_size) = self.footprint(target, u32::MAX)?;
            }
        }
        if mip_stamps.is_none() {
            snapshots.clear();
        }
        if indexed && mip_stamps.is_none() {
            publication = crate::guest::watch_publication(self.address, self.source_bytes)?;
            revision = publication.load(Ordering::Acquire);
        }
        let write_stamp = if mip_stamps.is_none() && fingerprint_upload
            && recheck_on()
            && self.source_bytes <= (if stable { 64 << 20 } else { RECHECK_BYTES })
            && !self.native_contents.load(Ordering::Acquire)
            && crate::copy_backing::write_watch::track_textures()
        {
            let _time = (!background).then(|| crate::copy_backing::timing::measure(crate::copy_backing::timing::Phase::Textures));
            crate::copy_backing::write_watch::RangeStamp::capture_until(self.address, self.source_bytes, arm_deadline)
                .map_err(|_| SnapshotPending)?.map(Arc::new)
        } else {
            None
        };
        let fingerprint = if fingerprint_upload && write_stamp.is_none() && mip_stamps.is_none() {
            self.current_fingerprint()
        } else {
            0
        };
        let mut pages = Vec::new();
        let (source, source_offset, source_len) = if let Some(stamps) = &mip_stamps {
            let _time = (!background).then(|| crate::copy_backing::timing::measure(crate::copy_backing::timing::Phase::Textures));
            // Pack just the source spans that will be detiled. Each dispatch
            // uses the offset of its mip and its original guest tile geometry.
            let mut spans: Vec<_> = mips.iter().map(|mip| mip.source.clone()).collect();
            spans.sort_unstable_by_key(|span| span.start);
            let mut packed: Vec<(std::ops::Range<u64>, u64)> = Vec::new();
            for span in spans {
                if let Some((last, _)) = packed.last_mut()
                    && span.start <= last.end
                {
                    last.end = last.end.max(span.end);
                } else {
                    packed.push((span, 0));
                }
            }
            let mut packed_size = 0;
            for (span, at) in &mut packed {
                *at = packed_size;
                packed_size += (span.end - span.start).next_multiple_of(4);
            }
            let (staging, base_off) = {
                let _slow = SlowTextureSource::new("allocate", self.address, packed_size);
                if crate::live::on(crate::live::Id::CopyStagingSlice) {
                    device.copy_slabs.lock().unwrap_or_else(|e| e.into_inner()).alloc(&device.gpu, packed_size)?
                } else {
                    (Arc::new(Buffer::new(&device.gpu, packed_size, Placement::Mapped)?), 0)
                }
            };
            let ptr = staging.mapping().context("placed texture snapshot is not mapped")?;
            for (span, at) in &packed {
                let count = (span.end - span.start) as usize;
                let bytes = unsafe {
                    std::slice::from_raw_parts_mut(ptr.as_ptr().cast::<u8>().add((base_off + *at) as usize), count.next_multiple_of(4))
                };
                let _slow = SlowTextureSource::new("read", self.address + span.start, count as u64);
                crate::copy_backing::read(self.address + span.start, &mut bytes[..count])
                    .map_err(|_| SnapshotPending)?;
                bytes[count..].fill(0);
            }
            for mip in &mips {
                let (span, at) = &packed[packed.partition_point(|(span, _)| span.start <= mip.source.start) - 1];
                let bias = at.wrapping_sub(span.start) as u32;
                let y = mip.first_offset + mip.width as usize;
                for offset in &mut offsets[y..y + mip.height as usize] {
                    *offset = offset.wrapping_add(bias);
                }
            }
            if publication.load(Ordering::Acquire) != revision
                || if crate::image_memory::scratch_budget() {
                    snapshots.iter().any(|(_, snapshot)| snapshot.changed())
                } else {
                    mips.iter().any(|mip| stamps[mip.level as usize].as_ref().is_some_and(|stamp| stamp.changed()))
                }
                || crate::copy_backing::write_watch::is_being_written(self.address, self.source_bytes)
            {
                return Err(SnapshotPending.into());
            }
            (staging, base_off, packed_size)
        } else if stable && write_stamp.is_some() {
            let _time = (!background).then(|| crate::copy_backing::timing::measure(crate::copy_backing::timing::Phase::Textures));
            let size = self.source_bytes.next_multiple_of(4);
            let (staging, base_off) = {
                let _slow = SlowTextureSource::new("allocate", self.address, size);
                if crate::live::on(crate::live::Id::CopyStagingSlice) {
                    device.copy_slabs.lock().unwrap_or_else(|e| e.into_inner()).alloc(&device.gpu, size)?
                } else {
                    (Arc::new(Buffer::new(&device.gpu, size, Placement::Mapped)?), 0)
                }
            };
            let ptr = staging.mapping().context("placed texture snapshot is not mapped")?;
            let bytes = unsafe { std::slice::from_raw_parts_mut(ptr.as_ptr().cast::<u8>().add(base_off as usize), size as usize) };
            {
                let _slow = SlowTextureSource::new("read", self.address, self.source_bytes);
                crate::copy_backing::read(self.address, &mut bytes[..self.source_bytes as usize])
                    .map_err(|_| SnapshotPending)?;
            }
            bytes[self.source_bytes as usize..].fill(0);
            if publication.load(Ordering::Acquire) != revision
                || write_stamp.as_ref().is_some_and(|stamp| stamp.changed())
                || crate::copy_backing::write_watch::is_being_written(self.address, self.source_bytes)
            {
                return Err(SnapshotPending.into());
            }
            (staging, base_off, size)
        } else {
            let (found, holds) = for_a_copy(|| device.buffer_at_for(self.address, self.source_bytes, "texture upload"));
            let (buffer, offset) = found?;
            pages = holds;
            (buffer, offset, self.source_bytes)
        };
        Ok(PreparedSource {
            mips, offsets, linear_size, source, pages, source_offset, source_len, publication, revision, fingerprint,
            write_stamp, mip_stamps: indexed.then_some(mip_stamps.unwrap_or_default()), snapshots, core: None,
        })
    }

    unsafe fn record_source(
        &self, device: &Device, target: &Image, cmd: vk::CommandBuffer, recording: &mut Recording<'_>,
        initialized: bool, prepared: PreparedSource,
    ) -> Result<Upload> {
        use vk::{AccessFlags2 as Access, PipelineStageFlags2 as Stage};
        let prepared = self.swapped(device, prepared)?;
        let mut lap = Instant::now();
        let kernel = prepare_kernel(device)?;
        let PreparedSource {
            mips, mut offsets, linear_size, source, pages, source_offset, source_len, publication, revision, fingerprint,
            write_stamp, mip_stamps, snapshots, core,
        } = prepared;
        ensure!((source.address + source_offset).is_multiple_of(4), "unaligned placed texture source");
        let linear = detile_scratch(recording, &device.gpu, linear_size)?;
        let passes = detile_passes(mips, &mut offsets, linear.size, linear_size,
            self.layout.desc.block, self.layout.desc.element_bytes, target.kind == vk::ImageType::TYPE_3D)?;
        static CHECK: OnceLock<bool> = OnceLock::new();
        if *CHECK.get_or_init(|| std::env::var_os("OLDWOLF_CHECK_DETILE_DESTINATIONS").is_none_or(|v| v != "0")) {
            for mip in passes.iter().flatten() {
                let element = u64::from(self.layout.desc.element_bytes);
                let width = u64::from(mip.width);
                let pitch = width.checked_mul(element).context("detile row overflow")?.next_multiple_of(4);
                let end = pitch.checked_mul(u64::from(mip.height))
                    .and_then(|bytes| bytes.checked_mul(u64::from(mip.slices)))
                    .and_then(|bytes| mip.linear.checked_add(bytes));
                ensure!(end.is_some_and(|end| end <= linear.size), "detile output exceeds scratch");
                let table_end = mip.first_offset.checked_add(mip.width as usize)
                    .and_then(|end| end.checked_add(mip.height as usize))
                    .and_then(|end| end.checked_add(mip.slices as usize));
                ensure!(table_end.is_some_and(|end| end <= offsets.len()), "detile axes exceed address table");
                let sub = mip.region.image_subresource;
                ensure!(sub.mip_level < target.levels, "detile destination mip is outside the resident image");
                let dims = [target.extent.width, target.extent.height, target.depth]
                    .map(|size| (size >> sub.mip_level).max(1));
                let at = mip.region.image_offset;
                let size = mip.region.image_extent;
                ensure!([at.x, at.y, at.z].into_iter().zip([size.width, size.height, size.depth]).zip(dims)
                    .all(|((at, size), dim)| u32::try_from(at).ok().and_then(|at| at.checked_add(size)).is_some_and(|end| end <= dim))
                    && sub.base_array_layer.checked_add(sub.layer_count).is_some_and(|end| end <= target.layers),
                    "detile copy exceeds resident subresource");
            }
        }
        Self::lap(3, &mut lap);
        let kept = if crate::live::on(crate::live::Id::TablesKept) {
            device.detile_tables.lock().unwrap_or_else(|e| e.into_inner()).find(&device.gpu, &offsets)?
        } else {
            None
        };
        let (tables, tables_at) = match kept {
            Some(kept) => kept,
            None => {
                let own = Arc::new(offset_table(&device.gpu, &offsets)?);
                let at = own.address;
                (own, at)
            }
        };
        if crate::image_memory::scratch_budget() {
            DETILE_JOBS.fetch_add(1, Ordering::Relaxed);
            DETILE_BYTES.fetch_add(linear_size, Ordering::Relaxed);
            DETILE_MAX.fetch_max(linear_size, Ordering::Relaxed);
            DETILE_STRIPES.fetch_add(passes.len() as u64, Ordering::Relaxed);
        }
        let d = &device.gpu.device;
        unsafe {
            Self::lap(4, &mut lap);
            recording.graphics_read(
                BufferSpan::new(&source, source_offset, source_len)?,
                Stage::COMPUTE_SHADER,
                Access::SHADER_STORAGE_READ,
            );
            recording.flush_graphics_reads();
            recording.invalidate_compute_state();
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, kernel.pipeline);
            let buffer_scope = vk::BufferMemoryBarrier2::default()
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(linear.handle)
                .size(linear.size);
            // Where its part of the scratch begins, if it goes with others.
            let mut joins = None;
            if let Some(mut together) = recording.together.take() {
                let mut base = together.used.next_multiple_of(256);
                let can = passes.len() == 1
                    && crate::image_memory::scratch_budget()
                    && 256u32.is_multiple_of(self.layout.desc.element_bytes)
                    && target.usage.contains(vk::ImageUsageFlags::TRANSFER_DST);
                if !can || base + linear_size > linear.size || together.has(target.image) {
                    together.flush(d, cmd, &linear);
                    base = 0;
                }
                joins = can.then_some(base);
                recording.together = Some(together);
            }
            for (pass, mips) in passes.iter().enumerate() {
                if crate::image_memory::scratch_budget() && joins.is_none_or(|base| base == 0) {
                    let reuse = [buffer_scope.src_stage_mask(Stage::COPY)
                        .src_access_mask(Access::TRANSFER_READ)
                        .dst_stage_mask(Stage::COMPUTE_SHADER)
                        .dst_access_mask(Access::SHADER_STORAGE_WRITE)];
                    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().buffer_memory_barriers(&reuse));
                }
                for mip in mips {
                    let job = Job {
                        source: source.address + source_offset,
                        destination: linear.address + joins.unwrap_or(0) + mip.linear,
                        offsets: tables_at + (mip.first_offset as u64) * 4,
                        blocks_x: mip.width,
                        blocks_y: mip.height,
                        slices: mip.slices,
                        element: self.layout.desc.element_bytes,
                    };
                    let raw = std::slice::from_raw_parts((&raw const job).cast::<u8>(), size_of::<Job>());
                    d.cmd_push_constants(cmd, kernel.layout, vk::ShaderStageFlags::COMPUTE, 0, raw);
                    let elements_per_thread = 4 / job.element.min(4);
                    d.cmd_dispatch(cmd, mip.width.div_ceil(8 * elements_per_thread), mip.height.div_ceil(8), mip.slices);
                }
                if let (Some(base), Some(together)) = (joins, &mut recording.together) {
                    let regions = mips.iter().map(|mip| {
                        let from = mip.region.buffer_offset + base;
                        mip.region.buffer_offset(from)
                    });
                    let barrier = target.barrier(Stage::COPY, Access::TRANSFER_WRITE, initialized);
                    together.add(target.image, barrier, regions.collect(), base + linear_size);
                    continue;
                }
                let write = [buffer_scope.src_stage_mask(Stage::COMPUTE_SHADER)
                    .src_access_mask(crate::gpu::SHADER_WRITES)
                    .dst_stage_mask(Stage::COPY)
                    .dst_access_mask(Access::TRANSFER_READ)];
                let image = [target.barrier(Stage::COPY, Access::TRANSFER_WRITE, initialized)];
                let image_barriers = if pass == 0 { &image[..] } else { &[] };
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default()
                    .buffer_memory_barriers(&write).image_memory_barriers(image_barriers));
                let regions: Vec<_> = mips.iter().map(|mip| mip.region).collect();
                crate::depth_write::copy_buffer_to_image(cmd, linear.handle, linear.address, target, &regions)?;
            }
        }
        if initialized && crate::image_memory::scratch_budget() {
            self.last_refresh_frame.store(crate::copy_backing::frame_number(), Ordering::Relaxed);
        }
        Self::lap(5, &mut lap);
        if let Some(watch) = core {
            watch.detiled_aside();
            Self::lap(6, &mut lap);
        }
        Ok(Upload {
            _source: source,
            _pages: pages,
            _offsets: tables,
            _linear: linear,
            _kernel: kernel,
            publication,
            revision,
            fingerprint,
            write_stamp,
            mip_stamps,
            snapshot_revisions: snapshots.into_iter().map(|(stamp, snapshot)| (stamp, snapshot.revision)).collect(),
        })
    }
}

#[cfg(test)]
mod sync_upload_tests {
    use super::{Layout, ResourceDesc, console_texture, sync_sampled_upload};

    /// Prints what the table of one upload costs to work out.
    #[test]
    fn a_table_of_offsets_is_worth_keeping() {
        let desc = ResourceDesc {
            dimension: 3, alignment: 0, width: 1024, height: 1024, depth_or_array_size: 1, mip_levels: 11,
            format: 98, sample_count: 1, sample_quality: 0, layout: 0x105, flags: 0,
        };
        let layout: Layout = console_texture(&desc).unwrap().planes.remove(0).layout;
        assert!(layout.addressable());
        let table = || {
            let mut offsets = Vec::new();
            for level in 0..layout.desc.mips {
                let blocks = (1024u32 >> level).max(1).div_ceil(4);
                offsets.extend((0..blocks).map(|x| layout.offset(level, x, 0, 0).unwrap() as u32));
                offsets.extend((0..blocks).map(|y| layout.offset(level, 0, y, 0).unwrap() as u32));
            }
            offsets
        };
        let known = table();
        let time = |make: &dyn Fn() -> Vec<u32>| {
            let started = std::time::Instant::now();
            (0..2000).for_each(|_| drop(std::hint::black_box(make())));
            started.elapsed().as_nanos() / 2000
        };
        println!("{} offsets: worked out {} ns, copied {} ns", known.len(), time(&table), time(&|| known.clone()));
    }

    #[test]
    fn small_initial_and_resident_ui_textures_upload_synchronously() {
        // 4 KiB 256x1 UI gradient LUT: synchronous even on first upload.
        assert!(sync_sampled_upload(4096, false));
        assert!(sync_sampled_upload(256 << 10, false));
        // Large first-time streaming textures stay asynchronous.
        assert!(!sync_sampled_upload(4 << 20, false));
        assert!(!sync_sampled_upload(16 << 20, false));
        // Already-resident 4 MiB 2048x2048 font glyph atlas refreshes synchronously.
        assert!(sync_sampled_upload(4 << 20, true));
        assert!(sync_sampled_upload(8 << 20, true));
        // Very large resident textures still use the background snapshot worker.
        assert!(!sync_sampled_upload(16 << 20, true));
    }
}

#[cfg(test)]
mod live_texture_tests {
    use super::*;

    /// Addresses and sections nothing else in this run has.
    const AT: u64 = 0x7e00_0000_0000;
    const PAGES: u64 = 0x1_0000;

    fn map(page: u64, count: u64, section: u64, offset: u64) {
        let start = AT + page * PAGES;
        mapped::map(start as usize, (start + count * PAGES) as usize, u64::MAX - section, offset * PAGES);
    }

    fn unmap(page: u64) {
        mapped::unmap((AT + page * PAGES) as usize);
    }

    fn meets(page: u64) -> bool {
        overlaps_texture(AT + page * PAGES + 0x40, 0x100)
    }

    #[test]
    fn follows_the_pages_behind_a_texture() {
        // The texture is at pages 0..4; page 100 names the same memory as page 2.
        map(0, 4, 1, 10);
        map(100, 1, 1, 12);
        let id = register_live_texture(AT, 4 * PAGES);
        assert!(meets(0) && meets(3) && !meets(4));
        assert!(meets(100), "the same memory at another address");
        // The title maps something else there, and back.
        unmap(100);
        assert!(!meets(100));
        map(100, 1, 1, 14);
        assert!(!meets(100));
        map(100, 1, 1, 13);
        assert!(meets(100));
        // Now the memory of the texture changes.
        unmap(0);
        assert!(!meets(100) && meets(0));
        map(0, 2, 2, 0);
        map(2, 2, 1, 12);
        assert!(meets(100), "page 3 is that memory now");
        map(101, 1, 2, 1);
        assert!(meets(101));
        unregister_live_texture(id);
        assert!(!meets(0) && !meets(100) && !meets(101));
        [0, 2, 100, 101].into_iter().for_each(unmap);
    }

    #[test]
    fn threads_agree_while_the_title_maps() {
        let first = 0x1000;
        for page in 0..64 {
            map(first + page, 1, 3, page);
        }
        let ids: Vec<u64> =
            (0..64).step_by(2).map(|page| register_live_texture(AT + (first + page) * PAGES, PAGES)).collect();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for turn in 0..2000u64 {
                    // Others come and go.
                    map(first + 200 + turn % 8, 1, 4, turn);
                }
            });
            for _ in 0..4 {
                scope.spawn(|| {
                    for turn in 0..4000u64 {
                        assert_eq!(meets(first + turn % 64), turn % 2 == 0);
                    }
                });
            }
        });
        ids.into_iter().for_each(unregister_live_texture);
        (0..64).chain(200..208).for_each(|page| unmap(first + page));
    }
}
