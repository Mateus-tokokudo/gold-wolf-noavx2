//! Coherence for supported address-backed color textures.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, OnceLock, Weak},
};

use anyhow::{Context, Result, ensure};
use ash::vk::{self, AccessFlags2 as Access, PipelineStageFlags2 as Stage};

use crate::{
    guest::{GuestRangeKind, classify_guest_range, host_write_observed},
    image::Image,
    memory::{Buffer, Placement},
    record::{BufferSpan, Recording},
    shader_layout::ComputeProgram,
};

use super::{
    Allocation, Device, GuestImageState, Ref, Resource, ResourceDesc,
    descriptors::{Attachment, View},
    placed,
};

const EXPORT_BUDGET: u64 = 4 << 20;
const MAX_PENDING: usize = 128;

/// The water the title's CPU reads (what boats float on) and the phone
/// camera's photo. The compressed height fields are pairs: the two ends of
/// each block (128x128f36, 64x64f16) and the texels' places between them
/// (2048x128f62, 4096x64f62, 4096x64f57), made at +0x1d95df0 and read at
/// +0x47640. 256x256f54 is three of the ocean's region maps (+0x1d956e7),
/// 64x64f50 the 32 water queries' target (+0x29260e0, read at +0x1491356).
const DEFAULT_CLASSIC_KINDS: &str = "256x256f41,256x256f16,256x256f54,64x64f16,64x64f50,128x128f36,2048x128f62,4096x64f62,4096x64f57,960x536f28";

/// How often each kind went back, and how often one could not: a line for
/// the first three of a kind and then for the powers of two, so a kind that
/// is written rarely is not lost behind one that is written each frame.
fn count_kind(desc: &ResourceDesc, back: bool) -> Option<u64> {
    type Counts = BTreeMap<(u64, u32, u32, bool), u64>;
    static COUNTS: std::sync::Mutex<Counts> = std::sync::Mutex::new(BTreeMap::new());
    let mut counts = COUNTS.lock().unwrap_or_else(|error| error.into_inner());
    let n = counts.entry((desc.width, desc.height, desc.format, back)).or_default();
    *n += 1;
    (*n <= 3 || n.is_power_of_two()).then_some(*n)
}

fn parse_classic_kinds(spec: &str) -> Vec<(u64, u32, u32)> {
    let spec = if spec == "1" { DEFAULT_CLASSIC_KINDS } else { spec };
    spec.split(',')
        .filter_map(|kind| {
            let (shape, format) = kind.trim().split_once('f')?;
            let (width, height) = shape.split_once('x')?;
            Some((width.parse().ok()?, height.parse().ok()?, format.parse().ok()?))
        })
        .collect()
}

fn core2_export_enabled_from(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| v == "1")
}

fn classic_kinds_list() -> &'static [(u64, u32, u32)] {
    static KINDS: OnceLock<Vec<(u64, u32, u32)>> = OnceLock::new();
    KINDS.get_or_init(|| {
        let spec = std::env::var("VICTORY_TEXTURE_BACK").unwrap_or_else(|_| "1".into());
        parse_classic_kinds(&spec)
    })
}

fn selective_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_TEXTURE_EXPORT").is_some_and(|v| v == "1"))
}

pub(super) fn core2_export_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = core2_export_enabled_from(std::env::var_os("OLDWOLF_CORE2_TEXTURE_EXPORT").as_deref());
        if on {
            eprintln!(
                "oldwolf core2 texture export | enabled=1 kinds={:?}",
                classic_kinds_list()
            );
        }
        on
    })
}

fn classic_kind(resource: &Resource) -> bool {
    classic_kinds_list().contains(&(resource.desc.width, resource.desc.height, resource.desc.format))
}

pub(super) fn core2_export_candidate(view: &View) -> bool {
    core2_export_enabled() && mirrors_view(view) && classic_kind(&view.resource)
}

pub(super) fn core2_export_resource(resource: &Resource) -> bool {
    core2_export_enabled()
        && matches!(resource.allocation, Allocation::GuestImage { .. })
        && classic_kind(resource)
}

pub(super) fn native_candidate(view: &View) -> bool {
    mirrors_view(view) && (native_writeback() || selective_enabled() && classic_kind(&view.resource))
}

#[derive(Clone)]
struct Export {
    address: u64,
    desc: ResourceDesc,
    state: Weak<GuestImageState>,
    image: Arc<Image>,
    region: vk::BufferImageCopy,
    producer: u64,
    charge: u64,
}

impl Export {
    fn new(resource: &Resource, image: Arc<Image>, region: vk::BufferImageCopy) -> Option<Self> {
        let Allocation::GuestImage { address, state } = &resource.allocation else { return None };
        Some(Self {
            address: *address,
            desc: resource.desc,
            state: Arc::downgrade(state),
            image,
            region,
            producer: crate::fault::submission_number(),
            charge: 0,
        })
    }
}

#[derive(Default, Clone)]
pub(super) struct Exports {
    pending: Vec<Export>,
    used: u64,
}

impl Exports {
    pub(super) fn visit_pending_guest_ranges(&self, mut visit: impl FnMut(u64, Option<u64>)) {
        for entry in &self.pending {
            let bytes = super::placed::console_texture(&entry.desc).ok().map(|l| l.size);
            visit(entry.address, bytes);
        }
    }

    pub(super) fn presented(&mut self) {
        self.used = 0;
    }

    fn enqueue(&mut self, entry: Export) {
        if let Some(old) = self.pending.iter_mut().find(|old| {
            let (a, b) = (old.region, entry.region);
            let (sa, sb) = (a.image_subresource, b.image_subresource);
            old.image.image == entry.image.image
                && sa.aspect_mask == sb.aspect_mask
                && sa.mip_level == sb.mip_level
                && sa.base_array_layer == sb.base_array_layer
                && sa.layer_count == sb.layer_count
                && a.image_offset == b.image_offset && a.image_extent == b.image_extent
        }) {
            *old = entry;
        } else if self.pending.len() < MAX_PENDING {
            self.pending.push(entry);
        } else {
            super::bindless::note("texture export backlog exhausted", format_args!("limit={MAX_PENDING}"));
        }
    }
}

#[derive(Debug)]
struct ExportTooLarge(u64);

impl std::fmt::Display for ExportTooLarge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "texture export requires {} budget bytes", self.0)
    }
}

impl std::error::Error for ExportTooLarge {}

const SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_retile.spv"));

fn enabled() -> bool {
    static EXPLICIT: OnceLock<bool> = OnceLock::new();
    if *EXPLICIT.get_or_init(|| std::env::var_os("OLDWOLF_EXPLICIT_TEXTURE_READBACK").is_none_or(|v| v != "0")) {
        return false;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_TEXTURE_WRITEBACK").is_none_or(|v| v != "0"))
}

pub(super) fn native_writeback() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    enabled()
        && *ON.get_or_init(|| {
            std::env::var_os("OLDWOLF_NATIVE_TEXTURE_WRITEBACK").is_none_or(|v| v != "0")
        })
}

pub(super) fn mirrors_view(view: &View) -> bool {
    view.writable
        && view.depth_storage.is_none()
        && (view.placed.is_some()
            || matches!(view.resource.allocation, Allocation::GuestImage { .. }))
}

#[derive(Default)]
pub(super) struct Batch {
    published: Vec<(u64, u64)>,
    image_writes: Vec<ImageWrite>,
    retired_exports: Vec<(u64, u64, u64, u64)>,
    export_sources: Vec<Arc<Image>>,
    native: BTreeMap<vk::Image, Option<Mirror>>,
    selected_native: BTreeMap<vk::Image, Export>,
    pub(super) exports: Exports,
}

impl Batch {
    /// Title ranges announced once the GPU is done.
    pub(super) fn published(&self) -> &[(u64, u64)] {
        &self.published
    }

    pub(super) fn has_work(&self) -> bool {
        !self.published.is_empty()
            || !self.image_writes.is_empty()
            || !self.retired_exports.is_empty()
            || !self.export_sources.is_empty()
            || !self.native.is_empty()
            || !self.selected_native.is_empty()
    }
}

struct Mirror {
    image: Arc<Image>,
    address: u64,
    size: u64,
    _upload: placed::Upload,
    copyback: ImageWrite,
}

pub(super) struct ImageWrite {
    kind: (u64, u32, u32),
    _target: Arc<Buffer>,
    /// The title's pages it writes.
    _pages: Vec<crate::guest::core_memory::readers::InUse>,
    _offsets: Buffer,
    shader: Arc<ComputeProgram>,
    linear: BufferSpan,
    job: placed::Job,
    region: vk::BufferImageCopy,
    address: u64,
    bytes: u64,
}

/// Retiles GPU-written classic-kind textures (e.g. ocean height/displacement
/// maps read directly on the CPU) back into title memory at the end of a
/// core2 segment, gated by `OLDWOLF_CORE2_TEXTURE_EXPORT=1`.
pub(super) unsafe fn record_core2_exports(
    device: &Device,
    cmd: vk::CommandBuffer,
    recording: &mut Recording<'_>,
    targets: &[(Ref<Resource>, Arc<Image>, Option<Arc<placed::Texture>>)],
    initialized: &BTreeSet<vk::Image>,
    out_writes: &mut Vec<ImageWrite>,
    memory_writes: &mut Vec<(u64, u64)>,
) {
    let mut seen = BTreeSet::new();
    for (resource, image, placed) in targets {
        if !seen.insert(image.image) {
            continue;
        }
        if image.aspect != vk::ImageAspectFlags::COLOR
            || image.samples != vk::SampleCountFlags::TYPE_1
            || (!initialized.contains(&image.image) && !image.is_initialized())
        {
            continue;
        }
        let (address, desc) = match &resource.allocation {
            Allocation::GuestImage { address, state } if state.lease.unchanged() => (*address, resource.desc),
            _ => match placed.as_ref().and_then(|t| t.writable_title_range().map(|(a, _)| (a, t.desc))) {
                Some(pair) => pair,
                None => continue,
            },
        };
        for mip in 0..image.levels {
            let region = vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .mip_level(mip)
                        .base_array_layer(0)
                        .layer_count(image.layers),
                )
                .image_extent(vk::Extent3D {
                    width: (image.extent.width >> mip).max(1),
                    height: (image.extent.height >> mip).max(1),
                    depth: (image.depth >> mip).max(1),
                });
            match plan(device, address, &desc, region, recording, None) {
                Ok(Some(write)) => {
                    unsafe { write.record(cmd, image, recording) };
                    let written_address = write.address;
                    let written_bytes = write.bytes;
                    memory_writes.push((written_address, written_bytes));
                    out_writes.push(write);
                    if let Some(n) = count_kind(&desc, true) {
                        eprintln!(
                            "oldwolf core2 texture export | n={n} of its kind address={written_address:#x} size={}x{} format={} mip={mip} layers={} bytes={written_bytes}",
                            desc.width, desc.height, desc.format, image.layers,
                        );
                    }
                }
                refused => {
                    if let Some(n) = count_kind(&desc, false) {
                        let why = match &refused {
                            Err(error) => format!("{error:#}"),
                            Ok(_) => "layout, element size or memory not supported".into(),
                        };
                        eprintln!(
                            "oldwolf core2 texture export | REFUSED n={n} of its kind address={address:#x} size={}x{} format={} mip={mip} layout={:#x} why={why}",
                            desc.width, desc.height, desc.format, desc.layout,
                        );
                    }
                }
            }
        }
    }
}

/// The water's height field: two 16-bit ends a block, 1/2048 m a step from
/// -16 m (+0x47640). Zeros there are water 16 m down, not still water.
const HEIGHT_ENDS: (u64, u32, u32) = (128, 128, 36);

/// The lowest and the highest of the height field's numbers, in metres;
/// `None` when every one of them is zero.
fn height_ends(bytes: &[u8]) -> Option<(f32, f32)> {
    let numbers = || bytes.chunks_exact(2).map(|two| u16::from_le_bytes([two[0], two[1]]));
    let highest = numbers().max().filter(|&highest| highest != 0)?;
    let metres = |number: u16| f32::from(number) * (32.0 / 65535.0) - 16.0;
    Some((metres(numbers().min()?), metres(highest)))
}

/// Looks at the height fields that have just gone back, where the title's
/// CPU reads them: how many so far, and how many of them were all zero. A
/// line for the first three, the powers of two, and each time one of the
/// two follows the other.
pub(super) fn landed(writes: &[ImageWrite]) {
    #[derive(Default)]
    struct Seen {
        back: u64,
        zero: u64,
        unread: u64,
        turns: u32,
        last_zero: Option<bool>,
    }
    static SEEN: std::sync::Mutex<Option<Seen>> = std::sync::Mutex::new(None);
    for write in writes.iter().filter(|write| write.kind == HEIGHT_ENDS) {
        let bytes = super::net_diag::title_bytes(write.address, write.bytes as usize);
        let ends = height_ends(&bytes);
        let mut seen = SEEN.lock().unwrap_or_else(|error| error.into_inner());
        let seen = seen.get_or_insert_default();
        seen.back += 1;
        let turned = if bytes.is_empty() {
            seen.unread += 1;
            false
        } else {
            let zero = ends.is_none();
            seen.zero += u64::from(zero);
            seen.last_zero.replace(zero).is_some_and(|last| last != zero)
        };
        seen.turns += u32::from(turned);
        if seen.back <= 3 || seen.back.is_power_of_two() || turned && seen.turns <= 200 {
            let now = match ends {
                _ if bytes.is_empty() => "not readable".into(),
                None => "ALL ZERO".into(),
                Some((lowest, highest)) => format!("filled lowest={lowest:.2}m highest={highest:.2}m"),
            };
            eprintln!(
                "oldwolf water heights | 128x128 format=36 back={} all_zero={} unreadable={} this={now} address={:#x}",
                seen.back, seen.zero, seen.unread, write.address,
            );
        }
    }
}

impl Batch {
    pub(super) fn new(exports: Exports) -> Self {
        Self { exports, ..Self::default() }
    }

    pub(super) unsafe fn record_exports(
        &mut self, device: &Device, cmd: vk::CommandBuffer, recording: &mut Recording<'_>,
        initialized: &BTreeSet<vk::Image>,
    ) {
        for mut entry in std::mem::take(&mut self.exports.pending) {
            let address = entry.address;
            if !entry.state.upgrade().is_some_and(|state| state.lease.unchanged()) {
                super::bindless::note("texture export expired", format_args!("address={address:#x} producer={}", entry.producer));
                continue;
            }
            if !initialized.contains(&entry.image.image) && !entry.image.is_initialized() {
                super::bindless::note("texture export awaiting producer", format_args!("address={address:#x}"));
                continue;
            }
            let remaining = EXPORT_BUDGET - self.exports.used;
            if entry.charge > remaining {
                self.exports.enqueue(entry);
                continue;
            }
            let planned = plan(device, address, &entry.desc, entry.region, recording, Some(remaining));
            match planned {
                Ok(Some(write)) => {
                    unsafe { write.record(cmd, &entry.image, recording) };
                    self.exports.used += export_charge(write.bytes);
                    crate::memory_trace::event("texture-export-recorded", write.address, write.bytes, write._target.copy_id);
                    self.published.push((write.address, write.bytes));
                    self.retired_exports.push((write.address, write.bytes, write._target.copy_id, entry.producer));
                    self.image_writes.push(write);
                    self.export_sources.push(entry.image);
                    static LOGGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    let n = LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    if n <= 16 || n.is_power_of_two() {
                        eprintln!("oldwolf texture export | n={n} address={address:#x} size={}x{} format={} producer={} frame_budget_used={}",
                            entry.desc.width, entry.desc.height, entry.desc.format,
                            entry.producer, self.exports.used);
                    }
                }
                Err(error) if error.downcast_ref::<ExportTooLarge>().is_some_and(|size| size.0 <= EXPORT_BUDGET) => {
                    entry.charge = error.downcast_ref::<ExportTooLarge>().unwrap().0;
                    self.exports.enqueue(entry);
                }
                Ok(None) => super::bindless::note("texture export unavailable", format_args!("address={address:#x} unsupported layout or destination")),
                Err(error) => super::bindless::note("texture export unavailable", format_args!("address={address:#x} {error:#}")),
            }
        }
    }

    pub(super) fn publish_buffer(&mut self, resource: &Resource, offset: u64, size: u64) {
        if let Some(address) = resource.guest_address() {
            self.published.push((address + offset, size));
        }
    }

    pub(super) fn complete(&mut self) {
        for (address, bytes, copy, producer) in self.retired_exports.drain(..) {
            crate::memory_trace::event("texture-export-retired", address, bytes, copy);
            static LOGGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n <= 16 || n.is_power_of_two() {
                eprintln!("oldwolf texture export retired | n={n} address={address:#x} bytes={bytes} copy={copy} producer={producer}");
            }
        }
        self.published.sort_unstable();
        let mut ranges: Vec<(u64, u64)> = Vec::new();
        for (start, size) in self.published.drain(..) {
            let end = start + size;
            if let Some((_, previous_end)) = ranges.last_mut()
                && start <= *previous_end
            {
                *previous_end = (*previous_end).max(end);
            } else {
                ranges.push((start, end));
            }
        }
        for (start, end) in ranges {
            host_write_observed(start as usize, (end - start) as usize);
        }
    }

    /// A writable view can update only some texels. Seed the complete,
    /// single-subresource shadow from the title at the first use in this
    /// submission before any native draw or dispatch can change it.
    unsafe fn prepare_native(
        &mut self,
        resource: &Ref<Resource>,
        image: Arc<Image>,
        placed: Option<&Arc<placed::Texture>>,
        cmd: vk::CommandBuffer,
        recording: &mut Recording<'_>,
        initialized: &mut BTreeSet<vk::Image>,
    ) -> Option<vk::Image> {
        if image.aspect != vk::ImageAspectFlags::COLOR
            || image.samples != vk::SampleCountFlags::TYPE_1
            || image.levels != 1
            || image.layers != 1
            || image.depth != 1
        {
            return None;
        }
        let handle = image.image;
        if selective_enabled() && classic_kind(resource)
            && matches!(resource.allocation, Allocation::GuestImage { .. })
        {
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                .image_extent(vk::Extent3D { width: image.extent.width, height: image.extent.height, depth: 1 });
            if let Some(export) = Export::new(resource, image, region) {
                self.selected_native.insert(handle, export);
                return Some(handle);
            }
            return None;
        }
        if !native_writeback() {
            return None;
        }
        if let Some(cached) = self.native.get(&handle) {
            return cached.as_ref().map(|_| handle);
        }
        // The current batch may already contain a GPU producer. Its
        // partially defined result cannot be replaced by an upload.
        if initialized.contains(&handle) {
            self.native.insert(handle, None);
            return None;
        }

        let setup =
            (|| -> Result<Option<Mirror>> {
                let texture = if let Some(texture) = placed {
                    texture.clone()
                } else if let Allocation::GuestImage { address, ref state } = resource.allocation {
                    if !state.lease.unchanged() {
                        return Ok(None);
                    }
                    Arc::new(placed::Texture::new_with_mode(
                        resource.device.clone(),
                        resource.desc,
                        address,
                        0,
                        1,
                        Some(resource.clone()),
                        true,
                    )?)
                } else {
                    return Ok(None);
                };
                let Some((address, size)) = texture.writable_title_range() else {
                    return Ok(None);
                };
                if !matches!(
                    classify_guest_range(address, size),
                    GuestRangeKind::LiveXMem | GuestRangeKind::HostCommitted
                ) || self.native.values().flatten().any(|other| {
                    address < other.address + other.size && other.address < address + size
                }) {
                    return Ok(None);
                }
                let region = vk::BufferImageCopy::default()
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .layer_count(1),
                    )
                    .image_extent(vk::Extent3D {
                        width: image.extent.width,
                        height: image.extent.height,
                        depth: 1,
                    });
                let Some(copyback) =
                    plan(&resource.device, address, &texture.desc, region, recording, None)?
                else {
                    return Ok(None);
                };
                let upload = unsafe {
                    texture.upload_bytes(
                        &resource.device,
                        &image,
                        cmd,
                        recording,
                        image.is_in_general(),
                        false,
                    )
                }?;
                let barrier = [image.barrier(
                    Stage::ALL_COMMANDS,
                    Access::MEMORY_READ | Access::MEMORY_WRITE,
                    true,
                )];
                unsafe {
                    resource.device.gpu.device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().image_memory_barriers(&barrier),
                    );
                }
                initialized.insert(handle);
                Ok(Some(Mirror {
                    image,
                    address,
                    size,
                    _upload: upload,
                    copyback,
                }))
            })();
        let mirror = setup.unwrap_or_else(|error| {
            super::bindless::note(
                "title texture shadow setup failed",
                format_args!("{error:#}"),
            );
            None
        });
        let ready = mirror.is_some();
        self.native.insert(handle, mirror);
        ready.then_some(handle)
    }

    pub(super) unsafe fn prepare_views<'a>(
        &mut self,
        views: impl Iterator<Item = &'a View>,
        cmd: vk::CommandBuffer,
        recording: &mut Recording<'_>,
        initialized: &mut BTreeSet<vk::Image>,
        writes: &mut BTreeSet<vk::Image>,
    ) {
        if (super::pipeline::fast_dispatch_record() || super::graphics::native::fast_draw_record())
            && !native_writeback()
            && !selective_enabled()
        {
            return;
        }
        for view in views {
            if let Some(image) = view.resident_image()
                && let Some(key) = unsafe {
                    self.prepare_native(
                        &view.resource,
                        image,
                        view.placed.as_ref(),
                        cmd,
                        recording,
                        initialized,
                    )
                }
            {
                writes.insert(key);
            }
        }
    }

    pub(super) unsafe fn prepare_attachment(
        &mut self,
        target: &Attachment,
        cmd: vk::CommandBuffer,
        recording: &mut Recording<'_>,
        initialized: &mut BTreeSet<vk::Image>,
        writes: &mut BTreeSet<vk::Image>,
    ) {
        if (super::pipeline::fast_dispatch_record() || super::graphics::native::fast_draw_record())
            && !native_writeback()
            && !selective_enabled()
        {
            return;
        }
        let desc = &target.resource.desc;
        let classic_photo = (desc.width, desc.height, desc.format, desc.layout) == (960, 536, 28, 1)
            && classic_kind(&target.resource);
        if (native_writeback() || selective_enabled() && classic_photo)
            && matches!(target.resource.allocation, Allocation::GuestImage { .. })
            && let Some(image) = target.resource.image()
            && image.image == target.image().image
            && let Some(key) = unsafe {
                self.prepare_native(&target.resource, image, None, cmd, recording, initialized)
            }
        {
            writes.insert(key);
        }
    }

    pub(super) unsafe fn finish_native(
        &mut self,
        writes: BTreeSet<vk::Image>,
        cmd: vk::CommandBuffer,
        recording: &mut Recording<'_>,
    ) {
        for handle in writes {
            if let Some(entry) = self.selected_native.remove(&handle) {
                self.exports.enqueue(entry);
                continue;
            }
            if let Some(Some(mirror)) = self.native.get(&handle) {
                let write = &mirror.copyback;
                unsafe { write.record(cmd, &mirror.image, recording) };
                self.published.push((write.address, write.bytes));
            }
        }
    }

    pub(super) unsafe fn clear(
        &mut self,
        cmd: vk::CommandBuffer,
        target: &Attachment,
        recording: &mut Recording<'_>,
    ) {
        let region = vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .mip_level(target.range.base_mip_level)
                    .base_array_layer(target.range.base_array_layer)
                    .layer_count(target.range.layer_count),
            )
            .image_extent(vk::Extent3D {
                width: target.extent.width,
                height: target.extent.height,
                depth: 1,
            });
        unsafe { self.image(cmd, &target.resource, target.image_arc(), region, recording) };
    }

    pub(super) unsafe fn image(
        &mut self,
        cmd: vk::CommandBuffer,
        resource: &Ref<Resource>,
        image: &Arc<Image>,
        region: vk::BufferImageCopy,
        recording: &mut Recording<'_>,
    ) {
        let Allocation::GuestImage { address, state } = &resource.allocation else {
            return;
        };
        if image.aspect != vk::ImageAspectFlags::COLOR
            || region.image_subresource.aspect_mask != vk::ImageAspectFlags::COLOR
            || image.samples != vk::SampleCountFlags::TYPE_1
        {
            return;
        }
        if selective_enabled() && !enabled() {
            if let Some(export) = Export::new(resource, image.clone(), region) {
                self.exports.enqueue(export);
            }
            return;
        }
        if !enabled() || !state.lease.unchanged() {
            return;
        }
        match plan(&resource.device, *address, &resource.desc, region, recording, None) {
            Ok(Some(write)) => {
                unsafe { write.record(cmd, image, recording) };
                self.published.push((write.address, write.bytes));
                self.image_writes.push(write);
            }
            Ok(None) => {}
            Err(error) => super::bindless::note(
                "title texture copy-back unavailable",
                format_args!("address={address:#x} {error:#}"),
            ),
        }
    }
}

fn kernel(device: &Device) -> Result<Arc<ComputeProgram>> {
    let mut cached = device
        .retile
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    if let Some(kernel) = cached.as_ref() {
        return Ok(kernel.clone());
    }
    let path = super::pipeline::shader_pipeline_cache("oldwolf-retile.vkpso")?;
    let compiled = Arc::new(ComputeProgram::compile(
        device.gpu.clone(),
        SHADER,
        &path,
        false,
        size_of::<placed::Job>() as u32,
    )?);
    *cached = Some(compiled.clone());
    Ok(compiled)
}

fn export_charge(bytes: u64) -> u64 {
    // Reserve the before and after downloads even if delta readback will
    // compare on the GPU and ultimately transfer fewer bytes.
    bytes.next_multiple_of(4) * 2 + 8
}

fn plan(
    device: &Device,
    address: u64,
    desc: &super::ResourceDesc,
    region: vk::BufferImageCopy,
    recording: &mut Recording<'_>,
    budget: Option<u64>,
) -> Result<Option<ImageWrite>> {
    // A copy paints just its explicit region. Never export undefined contents
    // from other parts of the image or overwrite neighboring tiled texels.
    let tiled = placed::console_texture(desc)?;
    if tiled.planes.len() != 1 {
        return Ok(None);
    }
    let layout = &tiled.planes[0].layout;
    // The retile program stores whole words: texels of one or two bytes go as
    // many at a time as fill a word.
    let texel = layout.desc.element_bytes;
    let group = texels_per_word(texel);
    let element = texel * group;
    if !layout.addressable() || element < 4 || !element.is_multiple_of(4) {
        return Ok(None);
    }
    let sub = region.image_subresource;
    let offset = region.image_offset;
    let extent = region.image_extent;
    let block = layout.desc.block;
    let x = u32::try_from(offset.x)?;
    let y = u32::try_from(offset.y)?;
    let z = u32::try_from(offset.z)?
        .checked_add(sub.base_array_layer)
        .context("texture layer overflow")?;
    if !x.is_multiple_of(block) || !y.is_multiple_of(block) {
        return Ok(None);
    }
    let origin = [x / block, y / block, z];
    let blocks_x = extent.width.div_ceil(block);
    let blocks_y = extent.height.div_ceil(block);
    let slices = extent
        .depth
        .checked_mul(sub.layer_count)
        .context("texture slice overflow")?;
    if !blocks_x.is_multiple_of(group) || !origin[0].is_multiple_of(group) {
        return Ok(None);
    }
    let counts = [blocks_x, blocks_y, slices];
    let linear_bytes =
        u64::from(blocks_x) * u64::from(blocks_y) * u64::from(slices) * u64::from(texel);
    if let Some(remaining) = budget
        && export_charge(linear_bytes) > remaining
    {
        return Err(ExportTooLarge(export_charge(linear_bytes)).into());
    }
    let (offsets, start, bytes) = address_table(layout, sub.mip_level, origin, counts)?;
    let address = address
        .checked_add(start)
        .context("texture address overflow")?;
    if let Some(remaining) = budget
        && export_charge(bytes) > remaining
    {
        return Err(ExportTooLarge(export_charge(bytes)).into());
    }
    let kind = classify_guest_range(address, bytes);
    if kind != GuestRangeKind::LiveXMem
        && !(budget.is_none() && kind == GuestRangeKind::HostCommitted)
    {
        return Ok(None);
    }
    let (found, pages) = crate::guest::core_memory::readers::for_a_copy(|| {
        crate::guest::buffer_at_for(&device.gpu, address, bytes, "texture writeback")
    });
    let (target, relative) = found?;
    let destination = target.address + relative;
    ensure!(
        destination.is_multiple_of(4),
        "unaligned title texture write-back"
    );
    let table = Buffer::new(
        &device.gpu,
        (offsets.len() * size_of::<u32>()) as u64,
        Placement::Mapped,
    )?;
    let map = table
        .mapping()
        .context("texture write-back offset table is not mapped")?;
    let linear = recording.copy_scratch(&device.gpu, linear_bytes)?;
    let shader = kernel(device)?;
    let job = placed::Job {
        source: linear.address(),
        destination,
        offsets: table.address,
        blocks_x: blocks_x / group,
        blocks_y,
        slices,
        element,
    };
    unsafe {
        map.cast::<u32>()
            .as_ptr()
            .copy_from_nonoverlapping(offsets.as_ptr(), offsets.len())
    };
    Ok(Some(ImageWrite {
        kind: (desc.width, desc.height, desc.format),
        _target: target,
        _pages: pages,
        _offsets: table,
        shader,
        linear,
        job,
        region: region
            .buffer_offset(0)
            .buffer_row_length(0)
            .buffer_image_height(0),
        address,
        bytes,
    }))
}

/// Texels of `bytes` bytes that make up one word; one for those that are
/// whole words themselves.
fn texels_per_word(bytes: u32) -> u32 {
    match bytes {
        1 | 2 => 4 / bytes,
        _ => 1,
    }
}

/// The columns', rows' and slices' offsets from the first byte written, that
/// byte, and the bytes from there to the last one. A column is a texel, or a
/// word of texels ([`texels_per_word`]).
fn address_table(
    layout: &victory_formats::texture::Layout,
    mip: u32,
    origin: [u32; 3],
    counts: [u32; 3],
) -> Result<(Vec<u32>, u64, u64)> {
    ensure!(!counts.contains(&0), "empty write-back");
    let at = |pt: [u32; 3]| {
        layout
            .offset(mip, pt[0], pt[1], pt[2])
            .map_err(|error| anyhow::anyhow!("texture write-back layout at {pt:?}: {error:?}"))
    };
    let texel = u64::from(layout.desc.element_bytes);
    let group = texels_per_word(layout.desc.element_bytes);
    let element = texel * u64::from(group);
    let first = at(origin)?;
    let mut offsets: Vec<u64> = Vec::new();
    let mut minimum = [0u64; 3];
    let mut maximum = [0u64; 3];
    for (axis, count) in counts.into_iter().enumerate() {
        let start = offsets.len();
        for i in 0..count {
            let mut p = origin;
            p[axis] = p[axis]
                .checked_add(i)
                .context("texture coordinate overflow")?;
            offsets.push(at(p)?);
        }
        if axis == 0 && group > 1 {
            let words = offsets[start..].chunks_exact(group as usize);
            ensure!(
                words.remainder().is_empty()
                    && words.clone().all(|word| {
                        (word[0]..).step_by(texel as usize).zip(word).all(|(expected, &at)| at == expected)
                    }),
                "texels of a word lie apart in the title's layout"
            );
            let heads: Vec<u64> = words.map(|word| word[0]).collect();
            offsets.truncate(start);
            offsets.extend(heads);
        }
        let values = &mut offsets[start..];
        minimum[axis] = *values.iter().min().unwrap();
        maximum[axis] = *values.iter().max().unwrap();
        for value in values {
            *value -= minimum[axis];
        }
    }
    let start = minimum
        .into_iter()
        .sum::<u64>()
        .checked_sub(2 * first)
        .context("invalid minimum tiled address")?;
    let max = maximum
        .into_iter()
        .sum::<u64>()
        .checked_sub(2 * first)
        .context("invalid maximum tiled address")?;
    let bytes = max - start + element;
    ensure!(
        max + element <= layout.size && bytes <= u64::from(u32::MAX),
        "texture write-back exceeds the tiled allocation"
    );
    ensure!(
        offsets.iter().all(|x| x.is_multiple_of(4)),
        "unaligned title texture offsets"
    );
    Ok((
        offsets.into_iter().map(|v| v as u32).collect(),
        start,
        bytes,
    ))
}

impl ImageWrite {
    unsafe fn record(&self, cmd: vk::CommandBuffer, image: &Image, recording: &mut Recording<'_>) {
        let d = &image.gpu.device;
        recording.copies.use_buffer(self._target.copy_id, self.job.destination - self._target.address, self.bytes, true);
        use crate::guest::core_memory::hot;
        hot::written(self.address, self.address + self.bytes, hot::Cause::Card);
        unsafe {
            let image_barrier = [image.barrier(Stage::COPY, Access::TRANSFER_READ, true)];
            recording.transfer_access(self.linear, Access::TRANSFER_WRITE, true);
            d.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&image_barrier),
            );
            d.cmd_copy_image_to_buffer(
                cmd,
                image.image,
                vk::ImageLayout::GENERAL,
                self.linear.buffer(),
                &[self.region],
            );
            let before = [vk::MemoryBarrier2::default()
                .src_stage_mask(Stage::ALL_COMMANDS)
                .src_access_mask(Access::MEMORY_WRITE)
                .dst_stage_mask(Stage::COMPUTE_SHADER)
                .dst_access_mask(Access::SHADER_STORAGE_READ | Access::SHADER_STORAGE_WRITE)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&before));
            recording.invalidate_compute_state();
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.shader.pipeline);
            let raw = std::slice::from_raw_parts(
                (&raw const self.job).cast::<u8>(),
                size_of::<placed::Job>(),
            );
            d.cmd_push_constants(
                cmd,
                self.shader.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                raw,
            );
            d.cmd_dispatch(
                cmd,
                self.job.blocks_x.div_ceil(8),
                self.job.blocks_y.div_ceil(8),
                self.job.slices,
            );
            let after = [vk::MemoryBarrier2::default()
                .src_stage_mask(Stage::COMPUTE_SHADER)
                .src_access_mask(crate::gpu::SHADER_WRITES)
                .dst_stage_mask(Stage::ALL_COMMANDS | Stage::HOST)
                .dst_access_mask(Access::MEMORY_READ | Access::MEMORY_WRITE | Access::HOST_READ)];
            // This also orders the scratch read before another transfer can reuse it.
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&after));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{address_table, core2_export_enabled_from, parse_classic_kinds};
    use std::ffi::OsStr;
    use victory_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};

    #[test]
    fn core2_export_switch_defaults_off_and_matches_water_kinds() {
        assert!(!core2_export_enabled_from(None));
        assert!(!core2_export_enabled_from(Some(OsStr::new("0"))));
        assert!(core2_export_enabled_from(Some(OsStr::new("1"))));

        let defaults = parse_classic_kinds("1");
        assert!(defaults.contains(&(256, 256, 41))); // R32_FLOAT ocean height
        assert!(defaults.contains(&(256, 256, 16))); // R32G32_FLOAT ocean displacement
        assert!(defaults.contains(&(64, 64, 16)));
        assert!(defaults.contains(&(128, 128, 36)));
        assert!(defaults.contains(&(256, 256, 54)));
        assert!(defaults.contains(&(64, 64, 50)));
        assert!(defaults.contains(&(2048, 128, 62)));
        assert!(defaults.contains(&(4096, 64, 62)));
        assert!(defaults.contains(&(4096, 64, 57)));
        assert!(!defaults.contains(&(1280, 720, 28)));

        let custom = parse_classic_kinds("256x256f41, 64x64f16");
        assert_eq!(custom, vec![(256, 256, 41), (64, 64, 16)]);
    }

    #[test]
    fn water_textures_retile_address_tables_match_console_layout() {
        for swizzle in [Swizzle::SW_64KB_S, Swizzle::LINEAR] {
            for (width, height, format, element) in [
                (256u32, 256u32, 41u32, 4u64),
                (256u32, 256u32, 16u32, 8u64),
                (64u32, 64u32, 16u32, 8u64),
                (128u32, 128u32, 36u32, 4u64),
            ] {
                let texture = Texture::new(&TextureDesc {
                    dimension: Dimension::Tex2d,
                    width,
                    height,
                    depth_or_array: 1,
                    mips: 1,
                    format,
                    samples: 1,
                    swizzle,
                })
                .unwrap();
                let layout = &texture.planes[0].layout;
                assert!(layout.addressable());
                assert_eq!(u64::from(layout.desc.element_bytes), element);
                let (offsets, start, len) =
                    address_table(layout, 0, [0, 0, 0], [width, height, 1]).unwrap();
                assert_eq!(start, 0);
                for y in (0..height).step_by(7) {
                    for x in (0..width).step_by(11) {
                        let off = u64::from(
                            offsets[x as usize]
                                + offsets[(width + y) as usize]
                                + offsets[(width + height) as usize],
                        );
                        assert_eq!(start + off, layout.offset(0, x, y, 0).unwrap());
                        assert!(off + element <= len);
                    }
                }
            }
        }
    }

    #[test]
    fn zero_heights_are_told_from_still_water() {
        assert_eq!(super::height_ends(&[0; 64]), None);
        let still = 32768u16.to_le_bytes().repeat(32);
        let (lowest, highest) = super::height_ends(&still).unwrap();
        assert!(lowest.abs() < 0.01 && highest.abs() < 0.01);
        let mut one = vec![0u8; 64];
        one[62..].copy_from_slice(&65535u16.to_le_bytes());
        let (lowest, highest) = super::height_ends(&one).unwrap();
        assert!((lowest + 16.0).abs() < 1e-3 && (highest - 16.0).abs() < 1e-3);
    }

    /// Texels that do not lie side by side in the title's memory do not go
    /// back: a word of them would land on their neighbours.
    #[test]
    fn texels_that_lie_apart_are_refused() {
        let texture = Texture::new(&TextureDesc {
            dimension: Dimension::Tex2d,
            width: 64,
            height: 64,
            depth_or_array: 1,
            mips: 1,
            format: 62,
            samples: 1,
            swizzle: Swizzle::SW_4KB_S,
        })
        .unwrap();
        let layout = &texture.planes[0].layout;
        assert!(address_table(layout, 0, [0, 0, 0], [64, 64, 1]).is_ok());
        // Two bytes in, a word would hold texels of two different words.
        assert!(address_table(layout, 0, [2, 0, 0], [60, 64, 1]).is_err());
        // Not a whole number of words.
        assert!(address_table(layout, 0, [0, 0, 0], [62, 64, 1]).is_err());
    }

    /// Texels smaller than a word go back a word at a time, and every one of
    /// them lands where the console's layout has it. The title makes all five
    /// of these with layout 0x100, linear (+0xc4b030).
    #[test]
    fn small_texels_go_back_as_whole_words() {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S, Swizzle::SW_64KB_S] {
            for (width, height, format, texel) in [
                (2048u32, 128u32, 62u32, 1u32),
                (4096, 64, 62, 1),
                (4096, 64, 57, 2),
                (256, 256, 54, 2),
                (64, 64, 50, 2),
            ] {
                let texture = Texture::new(&TextureDesc {
                    dimension: Dimension::Tex2d,
                    width,
                    height,
                    depth_or_array: 1,
                    mips: 1,
                    format,
                    samples: 1,
                    swizzle,
                })
                .unwrap();
                let layout = &texture.planes[0].layout;
                assert_eq!(layout.desc.element_bytes, texel);
                let group = super::texels_per_word(texel);
                assert_eq!(group * texel, 4);
                let words = width / group;
                let (offsets, start, len) = address_table(layout, 0, [0, 0, 0], [width, height, 1]).unwrap();
                assert_eq!(offsets.len() as u32, words + height + 1);
                for y in 0..height {
                    for x in 0..width {
                        let word = u64::from(
                            offsets[(x / group) as usize]
                                + offsets[(words + y) as usize]
                                + offsets[(words + height) as usize],
                        );
                        let at = word + u64::from(x % group * texel);
                        assert_eq!(start + at, layout.offset(0, x, y, 0).unwrap());
                        assert!(at + u64::from(texel) <= len);
                    }
                }
            }
        }
    }

    #[test]
    fn writeback_subregion_keeps_original_tile_and_layer_offsets() {
        let texture = Texture::new(&TextureDesc {
            dimension: Dimension::Tex2d,
            width: 192,
            height: 128,
            depth_or_array: 4,
            mips: 3,
            format: 28,
            samples: 1,
            swizzle: Swizzle::SW_64KB_R_X,
        })
        .unwrap();
        let layout = &texture.planes[0].layout;
        let [w, h, layers] = [19, 15, 2];
        let [x0, y0, z0] = [73, 33, 1];
        let (offsets, start, len) = address_table(layout, 1, [x0, y0, z0], [w, h, layers]).unwrap();
        for z in 0..layers {
            for y in 0..h {
                for x in 0..w {
                    let offset = u64::from(
                        offsets[x as usize]
                            + offsets[(w + y) as usize]
                            + offsets[(w + h + z) as usize],
                    );
                    assert_eq!(
                        start + offset,
                        layout.offset(1, x0 + x, y0 + y, z0 + z).unwrap()
                    );
                    assert!(offset + 4 <= len);
                }
            }
        }
    }
}
