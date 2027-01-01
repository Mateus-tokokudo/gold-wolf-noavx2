//! One indexed G-buffer job. Learn the dynamically indexed descriptors first,
//! then take and check a new, self-contained snapshot at a later occurrence.
//! The first probe supplies no payload bytes to the published package.
use super::*;
use crate::{
    direct::mesh::{
        self,
        harness::{CapturedBuffer, CapturedBufferKind, MeshInputCapture},
    },
    image::Image,
    live::{self, Id},
    memory::{Buffer, Placement},
    spirv::lower::mesh::Replay,
};
use std::{collections::BTreeMap, ops::Range as Span, path::Path};
use vk::{AccessFlags2 as A, Handle, ImageAspectFlags as Aspect, PipelineStageFlags2 as S};
#[path = "tiny_publish.rs"]
mod publish;
#[path = "tiny_trace.rs"]
mod trace;

const LIMIT: u64 = 512 << 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::direct) struct Pair {
    pub vs: u64,
    pub ps: u64,
}
pub(in crate::direct) const PAIRS: [Pair; 5] = [
    Pair {
        vs: 0x0a2ea81ca59d6510,
        ps: 0x19acd330dacc8f32,
    },
    Pair {
        vs: 0xadc5c689b0552cc2,
        ps: 0x64ea0f3428db6a24,
    },
    Pair {
        vs: 0x321d411b20a35ef9,
        ps: 0x4e1ca5001eccbd27,
    },
    Pair {
        vs: 0xb7a81f5b96f4ca93,
        ps: 0x43e24028d4a1faef,
    },
    Pair {
        vs: 0xadb3ace598f95ee2,
        ps: 0x84fa3f0e36ec63f4,
    },
];
impl Pair {
    fn selected(row: i64) -> Option<Self> {
        PAIRS
            .get(usize::try_from(row).ok()?.checked_sub(1)?)
            .copied()
    }
    pub(in crate::direct) fn name(self) -> String {
        format!("vs={:016x} ps={:016x}", self.vs, self.ps)
    }
    fn dest(self) -> std::path::PathBuf {
        Path::new(r"C:\gold-wolf\.ow-shrink-stage")
            .join(format!("tiny-{:016x}-{:016x}", self.vs, self.ps))
    }
}

const PIXELS: u64 = 1280 * 720;
const FRAME: u64 = PIXELS * 29;
/// Most jobs of a pair are under 1,024 triangles, and their size is only known afterwards.
const MAX_TRIES: usize = 80;
const MAX_FRAMES: u64 = 600;
type Slots = Vec<(u32, u32)>;
type Chunk = (Span<usize>, u64, Vec<u64>);

fn raw(w: &[u32]) -> &[u8] {
    // Windows x64 is little-endian, and every byte of a word is initialized.
    unsafe { std::slice::from_raw_parts(w.as_ptr().cast(), std::mem::size_of_val(w)) }
}
fn readback(buffer: &Buffer) -> Result<&[u8]> {
    let ptr = buffer
        .coherent_address()
        .context("noncoherent staging memory")?;
    // Called by Keep::finish only after a successful fence wait.
    Ok(unsafe { std::slice::from_raw_parts(ptr.as_ptr().cast(), buffer.size as usize) })
}
fn sync(d: &ash::Device, cmd: vk::CommandBuffer) {
    let mem = [vk::MemoryBarrier2::default()
        .src_stage_mask(S::ALL_COMMANDS)
        .src_access_mask(A::MEMORY_WRITE)
        .dst_stage_mask(S::ALL_COMMANDS | S::HOST)
        .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE | A::HOST_READ)];
    unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mem)) };
}

struct Code {
    vs: Vec<u32>,
    ps: Vec<u32>,
    driver_vs: Vec<u32>,
    driver_ps: Vec<u32>,
    flags: u32,
}
#[derive(Default)]
pub(super) struct Binaries(Mutex<BTreeMap<u64, Arc<Code>>>);
pub(super) fn binaries(vs: &[u8; 32], ps: Option<&[u8; 32]>) -> Option<Box<Binaries>> {
    let ps = ps?;
    PAIRS
        .iter()
        .any(|p| vs.starts_with(&p.vs.to_be_bytes()) && ps.starts_with(&p.ps.to_be_bytes()))
        .then(Box::default)
}
impl Binaries {
    pub(super) fn remember(
        &self,
        pipe: vk::Pipeline,
        flags: vk::PipelineCreateFlags,
        vs: Vec<u32>,
        ps: Vec<u32>,
        driver_vs: Vec<u32>,
        driver_ps: Vec<u32>,
    ) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).insert(
            pipe.as_raw(),
            Arc::new(Code {
                vs,
                ps,
                driver_vs,
                driver_ps,
                flags: flags.as_raw(),
            }),
        );
    }
}

fn state(draw: &NativeDraw) -> Result<[u32; 23]> {
    let p = &draw.program;
    let r = &p.vk.recipe;
    let v = draw.viewport;
    let flipped = v.height == -720.;
    ensure!(
        v.x == 0.
            && v.width == 1280.
            && v.y == if flipped { 720. } else { 0. }
            && (flipped || v.height == 720.)
            && v.min_depth == 0.
            && v.max_depth == 1.
            && draw.extent.width == 1280
            && draw.extent.height == 720
            && draw.scissor.offset.x == 0
            && draw.scissor.offset.y == 0
            && draw.scissor.extent == draw.extent
            && draw.topology == vk::PrimitiveTopology::TRIANGLE_LIST,
        "viewport, scissor or topology"
    );
    ensure!(
        draw.mesh.as_ref().is_some_and(|m| !m.in_order)
            && draw.replay.is_none()
            && !r.rect
            && !r.dual_src
            && !r.depth_bounds
            && r.raster.depth_clamp_enable == 0
            && !p.title_memory
            && (1..=32).contains(&draw.push.len()),
        "draw outside tiny contract"
    );
    ensure!(
        r.colors
            .iter()
            .map(|f| f.as_raw())
            .eq([43, 37, 37, 37, 83, 37])
            && r.depth_format.as_raw() == 130
            && r.stencil_format == r.depth_format
            && draw.colors.len() == 6
            && draw.depth.is_some(),
        "attachment formats"
    );
    let mut s = [0; 23];
    let (cull, front, faces) = if let Some(ds) = &p.dyn_state {
        ensure!(
            ds.polygon_mode == vk::PolygonMode::FILL
                && !ds.depth_bias_enable
                && !ds.alpha_to_coverage
                && ds.sample_mask & 1 != 0
                && !ds.depth_bounds_test_enable
                && ds.depth_test_enable
                && ds.depth_write_enable
                && ds.depth_compare_op == vk::CompareOp::GREATER_OR_EQUAL
                && ds.stencil_test_enable
                && !ds.color_blend_enables.contains(&1)
                && ds.color_write_masks.len() == 6,
            "dynamic raster state"
        );
        for (word, mask) in s[17..].iter_mut().zip(&ds.color_write_masks) {
            *word = mask.as_raw();
        }
        (
            ds.cull_mode,
            ds.front_face,
            [ds.stencil_front, ds.stencil_back],
        )
    } else {
        ensure!(
            r.raster.polygon_mode == vk::PolygonMode::FILL
                && r.raster.depth_bias_enable == 0
                && !r.alpha_to_coverage
                && r.sample_mask & 1 != 0
                && r.depth.depth_test_enable != 0
                && r.depth.depth_write_enable != 0
                && r.depth.depth_compare_op == vk::CompareOp::GREATER_OR_EQUAL
                && r.depth.stencil_test_enable != 0
                && r.blend.len() == 6
                && r.blend.iter().all(|b| b.blend_enable == 0),
            "static raster state"
        );
        for (word, b) in s[17..].iter_mut().zip(&r.blend) {
            *word = b.color_write_mask.as_raw();
        }
        (
            r.raster.cull_mode,
            r.raster.front_face,
            [r.depth.front, r.depth.back],
        )
    };
    ensure!(cull.as_raw() <= 2, "unsupported cull mode");
    s[..3].copy_from_slice(&[cull.as_raw(), front.as_raw() as u32, flipped as u32]);
    for (out, f) in s[3..17].chunks_exact_mut(7).zip(faces) {
        out.copy_from_slice(&[
            f.fail_op.as_raw() as u32,
            f.pass_op.as_raw() as u32,
            f.depth_fail_op.as_raw() as u32,
            f.compare_op.as_raw() as u32,
            f.compare_mask,
            f.write_mask,
            draw.stencil_ref,
        ]);
    }
    Ok(s)
}

#[derive(Default)]
struct Session {
    target: Option<Arc<Pair>>,
    stopped: bool,
    started: Option<u64>,
    last: Option<u64>,
    attempt: usize,
    skip: usize,
    learned: Option<Learned>,
}
#[derive(Clone)]
struct Learned {
    key: u64,
    layout: vk::PipelineLayout,
    code: Arc<Code>,
    trace: Arc<trace::Trace>,
    slots: Slots,
    windows: Vec<u32>,
    state: [u32; 23],
}
static SESSION: Mutex<Option<Session>> = Mutex::new(None);
pub(crate) fn reset(automatic: bool) -> bool {
    let mut slot = SESSION.lock().unwrap_or_else(|e| e.into_inner());
    if automatic && !slot.as_ref().is_some_and(|s| s.stopped) {
        return false;
    }
    *slot = None;
    true
}
static BUSY: AtomicBool = AtomicBool::new(false);

impl Session {
    // Pointer identity distinguishes even a quick off/on of the same row.
    fn active(&self, target: &Arc<Pair>) -> bool {
        !self.stopped && self.target.as_ref().is_some_and(|t| Arc::ptr_eq(t, target))
    }
}
fn current(target: &Arc<Pair>) -> bool {
    SESSION
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|s| s.active(target))
}
fn stop(target: &Arc<Pair>, reason: &str) {
    let mut slot = SESSION.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = slot.as_mut().filter(|s| s.active(target)) else {
        return;
    };
    s.stopped = true;
    eprintln!("oldwolf tiny capture | {reason} | TINY_CAPTURE=0");
    live::disarm_tiny_capture();
}

struct Claim;
impl Drop for Claim {
    fn drop(&mut self) {
        BUSY.store(false, Ordering::Release);
    }
}

pub(super) struct Request {
    pub(super) index: usize,
    claim: Claim,
    target: Arc<Pair>,
    learned: Option<Learned>,
}

/// The same mesh in a later frame. The title puts its descriptor in another
/// place each frame, so the handle does not tell.
fn topology_key(mesh: &mesh::MeshDraw) -> Option<u64> {
    mesh.topology.guest_address()
}

fn isolate(chunks: &mut Vec<Chunk>, index: usize) -> bool {
    let Some(k) = chunks.iter().position(|c| c.0.contains(&index)) else {
        return false;
    };
    let (range, total, offsets) = chunks.remove(k);
    // Preserve every original offset and the reservation for the full chunk.
    // The existing continuation logic reloads attachments between spans.
    let split = [range.start..index, index..index + 1, index + 1..range.end];
    let pieces = split.into_iter().filter(|r| !r.is_empty()).map(|r| {
        let part = offsets[r.start - range.start..r.end - range.start].to_vec();
        (r, total, part)
    });
    drop(chunks.splice(k..k, pieces));
    true
}

pub(super) fn select(
    frame: u64,
    draws: &[&NativeDraw],
    prep: &mesh::PassPrep<'_>,
    chunks: &mut Vec<Chunk>,
) -> Option<Request> {
    if BUSY
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return None;
    }
    let claim = Claim;
    let mut session = SESSION.lock().unwrap_or_else(|e| e.into_inner());
    let s = session.get_or_insert_with(Session::default);
    let pair = Pair::selected(live::int(Id::TinyCapture))?;
    let target = s.target.get_or_insert_with(|| Arc::new(pair)).clone();
    if *target != pair {
        return None;
    }
    let start = *s.started.get_or_insert(frame);
    if s.stopped || s.last == Some(frame) {
        return None;
    }
    if frame.saturating_sub(start) >= MAX_FRAMES
        || s.attempt >= MAX_TRIES
        || (s.attempt == 0 && target.dest().exists())
    {
        let message = format!(
            "no publication, no complete matching indexed job, attempts={}, elapsed frames={}, destination exists={}",
            s.attempt,
            frame.saturating_sub(start),
            target.dest().exists()
        );
        drop(session);
        stop(&target, &message);
        return None;
    }
    let name = target.name();
    let mut candidates = Vec::new();
    for (i, d) in draws.iter().enumerate() {
        if d.program.name != name.as_str() || prep.skipped[i] {
            continue;
        }
        let (Some(m), Some(job)) = (&d.mesh, &prep.items[i]) else {
            continue;
        };
        if m.in_order
            || s.learned
                .as_ref()
                .is_some_and(|l| topology_key(m) != Some(l.key))
        {
            continue;
        }
        let (_, _, limit, _, _) = job.tiny_source(prep.scratch.handle, vk::Buffer::null());
        if limit >= 8 {
            candidates.push((i, limit));
        }
    }
    if candidates.is_empty() {
        if s.learned.is_some() && frame.saturating_sub(s.last.unwrap_or(frame)) > 30 {
            eprintln!("oldwolf tiny capture | learned topology did not recur, selecting a new job");
            s.learned = None;
            s.skip += 1;
        }
        return None;
    }
    candidates.sort_by_key(|&(_, limit)| std::cmp::Reverse(limit));
    let index = candidates[s.skip % candidates.len()].0;
    if !isolate(chunks, index) {
        return None;
    }
    s.attempt += 1;
    s.last = Some(frame);
    eprintln!(
        "oldwolf tiny capture | {name} frame={frame} attempt={} index={index} candidates={} learned={}",
        s.attempt,
        candidates.len(),
        s.learned.is_some()
    );
    Some(Request {
        index,
        claim,
        target,
        learned: s.learned.take(),
    })
}

fn retry(target: &Arc<Pair>, why: &str, learned: Option<Learned>) {
    eprintln!("oldwolf tiny capture | no files published | {why}");
    let mut slot = SESSION.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = slot.as_mut().filter(|s| s.active(target)) else {
        return;
    };
    if learned.is_none() {
        s.skip += 1;
    }
    s.learned = learned;
    if s.attempt >= MAX_TRIES {
        drop(slot);
        stop(target, "attempt limit");
    }
}

#[derive(Default)]
struct Copies {
    size: u64,
    buffers: Vec<(vk::Buffer, vk::BufferCopy)>,
    images: Vec<(Arc<Image>, Vec<vk::BufferImageCopy>, bool)>,
    held: Vec<Arc<Buffer>>,
    files: BTreeMap<String, Span<usize>>,
    meta: BTreeMap<String, Vec<u8>>,
    storage: Vec<(u32, Span<usize>, Option<[u32; 4]>)>,
    captured: BTreeMap<u32, u32>,
    sampled_records: Vec<(u32, [u32; 4])>,
}
impl Copies {
    fn reserve(&mut self, n: u64) -> Result<Span<usize>> {
        let start = self.size.next_multiple_of(16);
        ensure!(
            n != 0 && n <= LIMIT - start.min(LIMIT),
            "512 MiB staging cap, used={start} requested={n}"
        );
        self.size = start + n;
        Ok(start as usize..self.size as usize)
    }
    fn buffer(&mut self, h: vk::Buffer, offset: u64, size: u64) -> Result<Span<usize>> {
        ensure!(
            h != vk::Buffer::null() && offset % 4 == 0 && size % 4 == 0,
            "invalid copy offset={offset} bytes={size}"
        );
        let dst = self.reserve(size)?;
        self.buffers.push((
            h,
            vk::BufferCopy::default()
                .src_offset(offset)
                .dst_offset(dst.start as u64)
                .size(size),
        ));
        Ok(dst)
    }
    fn attachments(&mut self, draw: &NativeDraw, after: bool) -> Result<()> {
        let frame = self.reserve(FRAME)?;
        let mut cursor = frame.start as u64;
        for (i, view) in draw.colors.iter().chain(draw.depth.iter()).enumerate() {
            let image = view.image_arc();
            let sub = view.range;
            ensure!(
                image.samples == vk::SampleCountFlags::TYPE_1
                    && view.extent == draw.extent
                    && image.usage.contains(vk::ImageUsageFlags::TRANSFER_SRC)
                    && sub.layer_count == 1
                    && sub.level_count == 1
                    && view.format.as_raw() == [43, 37, 37, 37, 83, 37, 130][i],
                "attachment {i} not copyable"
            );
            let mut regions = Vec::new();
            let aspects: &[_] = if i == 6 {
                &[Aspect::DEPTH, Aspect::STENCIL]
            } else {
                &[Aspect::COLOR]
            };
            for &aspect in aspects {
                ensure!(
                    image.aspect.contains(aspect),
                    "attachment {i} missing plane"
                );
                regions.push(region(
                    cursor,
                    aspect,
                    sub.base_mip_level,
                    sub.base_array_layer,
                    1,
                    1280,
                    720,
                ));
                cursor += if aspect == Aspect::STENCIL {
                    PIXELS
                } else {
                    PIXELS * 4
                };
            }
            self.images.push((image.clone(), regions, after));
        }
        ensure!(cursor == frame.end as u64, "attachment byte count");
        self.files
            .insert(if after { "after.bin" } else { "before.bin" }.into(), frame);
        Ok(())
    }

    fn texture(&mut self, slot: u32, view: &crate::direct::descriptors::View) -> Result<[u32; 7]> {
        let spec = view.spec;
        let installed = view.installed_view().context("no resident sampled view")?;
        ensure!(
            installed.handle == view.handle() && view.is_resident(),
            "unresolved fallback, tail or stand-in"
        );
        let image = &installed.image;
        let r = spec.range;
        let array = spec.kind == vk::ImageViewType::TYPE_2D_ARRAY;
        let one = spec.kind == vk::ImageViewType::TYPE_1D;
        let writable = view.writable;
        ensure!(
            ((one && image.kind == vk::ImageType::TYPE_1D)
                || ((array || spec.kind == vk::ImageViewType::TYPE_2D)
                    && image.kind == vk::ImageType::TYPE_2D))
                && (!writable
                    || (!one && !array && image.usage.contains(vk::ImageUsageFlags::STORAGE)))
                && image.samples == vk::SampleCountFlags::TYPE_1
                && r.aspect_mask == Aspect::COLOR
                && image.usage.contains(vk::ImageUsageFlags::TRANSFER_SRC),
            "unsupported sampled view"
        );
        let c = spec.components;
        use vk::ComponentSwizzle as C;
        ensure!(
            [c.r, c.g, c.b, c.a]
                .into_iter()
                .zip([C::R, C::G, C::B, C::A])
                .all(|(a, b)| a == C::IDENTITY || a == b),
            "component swizzle"
        );
        let dxgi = (1..=115)
            .filter(|x| {
                !matches!(
                    *x,
                    1 | 5
                        | 9
                        | 15
                        | 19
                        | 23
                        | 27
                        | 33
                        | 39
                        | 44
                        | 48
                        | 53
                        | 60
                        | 70
                        | 73
                        | 76
                        | 79
                        | 82
                        | 90
                        | 92
                        | 94
                        | 97
                )
            })
            .find(|&x| crate::image::format(x) == Some((spec.format, Aspect::COLOR)))
            .context("unknown DXGI format")?;
        let (block, unit) = match dxgi {
            70..=72 | 79..=81 => (4, 8),
            73..=78 | 82..=84 | 94..=99 => (4, 16),
            _ => (
                1,
                crate::image::uncompressed_texel_bytes(dxgi).context("unsupported texel size")?,
            ),
        };
        let levels = r.level_count.min(
            image
                .levels
                .checked_sub(r.base_mip_level)
                .context("base mip")?,
        );
        let layers = r.layer_count.min(
            image
                .layers
                .checked_sub(r.base_array_layer)
                .context("base layer")?,
        );
        ensure!(
            (1..=16).contains(&levels) && layers > 0 && (array || layers == 1),
            "mip/layer count"
        );
        let width = (image.extent.width >> r.base_mip_level).max(1);
        let height = (image.extent.height >> r.base_mip_level).max(1);
        let mut regions = Vec::new();
        let mut length = 0;
        for mip in 0..levels {
            let (w, h) = ((width >> mip).max(1), (height >> mip).max(1));
            regions.push(region(
                length,
                Aspect::COLOR,
                r.base_mip_level + mip,
                r.base_array_layer,
                layers,
                w,
                h,
            ));
            length += (u64::from(w.div_ceil(block))
                * u64::from(h.div_ceil(block))
                * u64::from(unit)
                * u64::from(layers))
            .next_multiple_of(4);
        }
        let data = self.reserve(length)?;
        for region in &mut regions {
            region.buffer_offset += data.start as u64;
        }
        if writable {
            ensure!(
                levels == 1 && image.format == spec.format,
                "unsupported storage image"
            );
            let after = self.reserve(length)?;
            let mut post = regions.clone();
            post[0].buffer_offset = after.start as u64;
            self.images.push((image.clone(), post, true));
            self.files.insert(format!("after-image-{slot}.bin"), after);
        }
        self.images.push((image.clone(), regions, false));
        self.files.insert(format!("image-{slot}.bin"), data);
        Ok([
            slot,
            dxgi,
            width,
            height,
            levels,
            layers,
            array as u32 | ((one as u32) << 1) | ((writable as u32) << 2),
        ])
    }

    fn resources(&mut self, draw: &NativeDraw, learned: &Learned, windows: &[u32]) -> Result<()> {
        let device = &draw.device;
        let tables = device.views.read().unwrap_or_else(|e| e.into_inner());
        let b = tables.bindless.as_ref().context("missing set 0")?;
        let slots = b.capture_slots();
        ensure!(
            draw.set == b.set && slots == learned.trace.views,
            "set 0 changed, slots={slots}"
        );
        let records = b.ray_records();
        let table = self.buffer(records.handle, 0, records.size)?;
        self.files.insert("records.bin".into(), table);
        let (mut texels, mut textures, mut samplers) = (Vec::new(), Vec::new(), Vec::new());
        let mut seen_images = BTreeMap::new();
        for &(old, mask) in &learned.slots {
            // Root windows can move between the probe and capture.
            let slot = if old >= slots {
                let i = learned
                    .windows
                    .iter()
                    .position(|&v| v == old)
                    .context("unmapped root window")?;
                *windows.get(i).context("changed push layout")?
            } else {
                old
            };
            if mask & trace::STORAGE != 0 {
                let (info, record) = if slot >= slots {
                    ensure!(
                        windows.contains(&slot) && slot > slots,
                        "unavailable root window {slot}"
                    );
                    let info = device
                        .gpu
                        .buffer_views
                        .capture_window(slot)
                        .with_context(|| format!("root window {slot}"))?;
                    (info, None)
                } else {
                    let (buf, described, _) = b
                        .ray_buffer(slot)
                        .with_context(|| format!("storage slot {slot} absent"))?;
                    let words = b.read_record_words(slot).context("no buffer record")?;
                    let addr = u64::from(words[0]) | (u64::from(words[1]) << 32);
                    let offset = addr
                        .checked_sub(buf.address)
                        .with_context(|| format!("storage slot {slot} address"))?;
                    ensure!(
                        described
                            && !buf.is_dead()
                            && u64::from(words[2]) <= buf.size.saturating_sub(offset),
                        "incomplete storage slot {slot}"
                    );
                    let info = vk::DescriptorBufferInfo::default()
                        .buffer(buf.handle)
                        .offset(offset)
                        .range(u64::from(words[2]));
                    self.held.push(buf);
                    (info, Some(words))
                };
                ensure!(
                    info.range <= u64::from(device.gpu.properties.limits.max_storage_buffer_range),
                    "storage slot {slot} range {} exceeds replay device limit",
                    info.range
                );
                ensure!(self.storage.len() < 256, "more than 256 OWMC buffers");
                let r = self
                    .buffer(info.buffer, info.offset, info.range)
                    .with_context(|| format!("set 1 slot {slot}"))?;
                self.storage.push((slot, r, record));
            }
            if mask & trace::TEXEL != 0 {
                let (buf, offset, size, fmt) = b
                    .capture_texel(slot)
                    .with_context(|| format!("missing texel {slot}"))?;
                ensure!(
                    !buf.is_dead() && size <= buf.size.saturating_sub(offset),
                    "texel range {slot}"
                );
                let r = self.buffer(buf.handle, offset, size)?;
                self.held.push(buf);
                self.files.insert(format!("texel-{slot}.bin"), r);
                texels.extend([slot, fmt.as_raw() as u32]);
            }
            if mask & (trace::TEXTURE | trace::UAV) != 0 {
                let view = b
                    .image_at(slot)
                    .with_context(|| format!("missing image {slot}"))?;
                let write = mask & trace::UAV != 0;
                ensure!(
                    view.writable == write && (!write || mask & trace::TEXTURE == 0),
                    "ambiguous view {slot}"
                );
                let image = view.installed_view().context("missing view")?.image.image;
                ensure!(
                    !draw
                        .colors
                        .iter()
                        .chain(draw.depth.iter())
                        .any(|a| a.image_arc().image == image),
                    "attachment alias"
                );
                if let Some(previous) = seen_images.insert(image, write) {
                    ensure!(!write && !previous, "storage image alias");
                }
                self.sampled_records.push((slot, view.descriptor_words()));
                textures.extend(
                    self.texture(slot, &view)
                        .with_context(|| format!("image {slot}"))?,
                );
            }
            if mask & trace::SAMPLER != 0 {
                let sampler = b
                    .capture_sampler(device, &tables, slot)
                    .with_context(|| format!("sampler {slot} missing, compare or reduction"))?;
                samplers.push(slot);
                samplers.extend(sampler);
            }
            ensure!(
                self.captured.insert(slot, mask).is_none(),
                "duplicate captured slot {slot}"
            );
        }
        ensure!(
            !textures.is_empty() && !samplers.is_empty() && !self.storage.is_empty(),
            "incomplete descriptor trace"
        );
        for (name, values) in [
            ("texels.bin", texels),
            ("images.bin", textures),
            ("samplers.bin", samplers),
        ] {
            self.meta.insert(name.into(), raw(&values).to_vec());
        }
        Ok(())
    }

    fn emit(&self, d: &ash::Device, cmd: vk::CommandBuffer, staging: &Buffer, after: bool) {
        sync(d, cmd);
        unsafe {
            if !after {
                for (source, copy) in &self.buffers {
                    d.cmd_copy_buffer(cmd, *source, staging.handle, std::slice::from_ref(copy));
                }
            }
            for (img, regions, end) in &self.images {
                if *end == after {
                    d.cmd_copy_image_to_buffer(
                        cmd,
                        img.image,
                        vk::ImageLayout::GENERAL,
                        staging.handle,
                        regions,
                    );
                }
            }
        }
        sync(d, cmd);
    }
}

fn region(
    offset: u64,
    aspect: Aspect,
    mip: u32,
    layer: u32,
    layers: u32,
    width: u32,
    height: u32,
) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .buffer_offset(offset)
        .image_extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        })
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(aspect)
                .mip_level(mip)
                .base_array_layer(layer)
                .layer_count(layers),
        )
}

struct Snapshot {
    target: Arc<Pair>,
    copies: Copies,
    staging: Buffer,
    cap: u32,
    count: Option<Span<usize>>,
    commands: Span<usize>,
    indices: Option<Span<usize>>,
    trace: Arc<trace::Trace>,
    code: Arc<Code>,
    layout: vk::PipelineLayout,
    key: u64,
    windows: Vec<u32>,
    pipe: vk::Pipeline,
    valid: bool,
    push: [u32; 32],
    state: [u32; 23],
    info: String,
}
pub(in crate::direct) struct Pending {
    inner: Mutex<Option<(Claim, Snapshot)>>,
}

impl Request {
    pub(super) fn record(
        self,
        draw: &NativeDraw,
        prep: &mesh::PassPrep<'_>,
        cmd: vk::CommandBuffer,
        frame: u64,
        load: bool,
    ) -> Option<Box<Pending>> {
        match self.prepare(draw, prep, cmd, frame, load) {
            Ok(snapshot) => Some(Box::new(Pending {
                inner: Mutex::new(Some((self.claim, snapshot))),
            })),
            Err(e) => {
                retry(&self.target, &format!("frame={frame} prepare {e:#}"), None);
                None
            }
        }
    }

    fn prepare(
        &self,
        draw: &NativeDraw,
        prep: &mesh::PassPrep<'_>,
        cmd: vk::CommandBuffer,
        frame: u64,
        load: bool,
    ) -> Result<Snapshot> {
        ensure!(
            load && !prep.skipped[self.index],
            "unknown initial attachment contents or skipped job"
        );
        let state = state(draw)?;
        let mesh = prep.items[self.index]
            .as_ref()
            .context("missing prepared mesh")?;
        let p = &draw.program;
        let r = &p.vk.recipe;
        let pipe = draw.select_draw_pipeline(p.current_pipeline().context("pipeline pending")?);
        let code = r
            .tiny
            .as_ref()
            .context("pair mismatch")?
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&pipe.as_raw())
            .cloned()
            .context("active pipeline modules missing")?;
        let gpu = &p.gpu;
        let (_, set1) = gpu
            .buffer_views
            .capture_sets(draw.layout)
            .context("missing set 1")?;
        let mut push = [0; 32];
        push[..draw.push.len()].copy_from_slice(&draw.push);
        let windows: Vec<u32> = draw
            .program
            .stages
            .iter()
            .flat_map(|s| {
                s.push
                    .iter()
                    .filter(|w| {
                        w.root == victory_shader::native::RootType::Descriptor && w.dword == 2
                    })
                    .map(move |w| (w.index + s.base) as usize)
            })
            .map(|i| push.get(i).copied().context("window push index"))
            .collect::<Result<_>>()?;
        let key = topology_key(draw.mesh.as_ref().unwrap()).context("topology has no address")?;
        let scratch = prep.scratch.handle;
        let guard = prep
            .guard_staging
            .as_ref()
            .map_or(vk::Buffer::null(), |b| b.handle);
        let (commands, at, cap, count, indices) = mesh.tiny_source(scratch, guard);
        ensure!(
            cap >= 8 && (cap <= 65535 || count.is_some()),
            "draw capacity {cap} outside bounds"
        );
        let mut copies = Copies::default();
        let count = count
            .map(|(buf, off)| copies.buffer(buf, off, 4))
            .transpose()?;
        let commands = copies.buffer(commands, at, u64::from(cap.min(65535)) * 20)?;
        let previous = self.learned.as_ref().filter(|l| {
            l.trace.groups >= cap.min(65535)
                && l.layout == draw.layout
                && l.state == state
                && Arc::ptr_eq(&l.code, &code)
        });
        let slots = draw
            .device
            .views
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .bindless
            .as_ref()
            .context("missing set 0")?
            .capture_slots();
        ensure!(
            slots <= crate::direct::bindless::CANONICAL_VIEWS,
            "unexpected set size {slots}"
        );
        ensure!(
            gpu.properties.limits.standard_sample_locations != 0,
            "nonstandard sample locations"
        );
        let trace = if let Some(l) = previous {
            l.trace.clone()
        } else {
            trace::Trace::new(draw, &code, slots, cap.min(65535))?
        };
        let indices = if let Some(l) = previous {
            copies.resources(draw, l, &windows)?;
            copies.attachments(draw, false)?;
            copies.attachments(draw, true)?;
            Some(copies.buffer(indices.handle, 0, indices.size)?)
        } else {
            None
        };
        let staging = Buffer::new(gpu, copies.size, Placement::Mapped)?;
        let mapped = staging
            .coherent_address()
            .context("need coherent snapshot staging")?;
        // Only format padding is unwritten by transfer commands.
        unsafe { std::ptr::write_bytes(mapped.as_ptr().cast::<u8>(), 0, staging.size as usize) };
        let vs_marks = trace::instructions(&code.vs[5..])
            .filter(|w| w[0] as u16 == 241)
            .count();
        let name = self.target.name();
        let info = format!(
            "frame={frame}\njob={}\nprogram={name}\npipeline={:x}\nvk_key={}\nflags={:#x}\nvs_source={:?}\nps_source={:?}\nvertex_usage={}\nvertex_usage_v2={}\nvs_atomic_or={vs_marks}\ndirect_marks={}\nearly_z={}\ndepth_hiz={}\nv4_bound={}\nviews={slots}\nguard_bytes={}\npush_words={}\n",
            self.index,
            pipe.as_raw(),
            blake3::Hash::from_bytes(r.vk_key),
            code.flags,
            r.vs.cached_path(),
            r.ps.as_ref().and_then(|ps| ps.cached_path()),
            r.vertex_usage,
            r.vertex_usage_v2,
            r.direct_marks,
            r.early_z,
            crate::depth_write::enabled(),
            std::env::var_os("OLDWOLF_V4_BOUND").is_none_or(|v| v != "0"),
            crate::direct::bindless::read_guard_bytes(),
            draw.push.len()
        );
        eprintln!(
            "oldwolf tiny capture | frame={frame} stage_bytes={} vs_atomic_or={vs_marks} vertex_usage={} v2={} vs={:?} ps={:?}",
            staging.size,
            r.vertex_usage,
            r.vertex_usage_v2,
            r.vs.cached_path(),
            r.ps.as_ref().and_then(|ps| ps.cached_path())
        );
        // No fallible allocation below this point. All sources live through retirement.
        copies.emit(&gpu.device, cmd, &staging, false);
        trace.record(cmd, draw, mesh, scratch, guard, set1);
        Ok(Snapshot {
            target: self.target.clone(),
            pipe,
            valid: false,
            copies,
            staging,
            cap,
            count,
            commands,
            indices,
            trace,
            code,
            layout: draw.layout,
            key,
            windows,
            push,
            state,
            info,
        })
    }
}

impl Pending {
    pub(super) fn after(&self, d: &ash::Device, cmd: vk::CommandBuffer, bound: vk::Pipeline) {
        if let Some((_, s)) = self
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
        {
            s.valid = bound == s.pipe;
            if s.indices.is_some() {
                s.copies.emit(d, cmd, &s.staging, true);
            }
        }
    }
    pub(in crate::direct) fn complete(&self, gpu_done: bool) {
        let Some((claim, s)) = self.inner.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            return;
        };
        let target = s.target.clone();
        if !gpu_done {
            stop(&target, "GPU work not completed");
            return;
        }
        if !s.valid {
            retry(&target, "pipeline changed during recording", None);
            return;
        }
        // Keep retirement independent of hashing, disk writes and NTFS commit.
        if let Err(e) = std::thread::Builder::new()
            .name("tiny-snapshot".into())
            .spawn(move || {
                let _claim = claim;
                if !current(&s.target) {
                    return;
                }
                if let Err(e) = s.finish() {
                    retry(&s.target, &format!("{e:#}"), None);
                }
            })
        {
            stop(&target, &format!("worker unavailable {e}"))
        }
    }
}

fn word(b: &[u8]) -> u32 {
    u32::from_le_bytes(b[..4].try_into().unwrap())
}

fn triangles(commands: &[u8]) -> Result<u64> {
    let mut triangles = 0;
    for (group, cmd) in commands.chunks_exact(20).enumerate() {
        let n = word(cmd);
        ensure!(
            n <= 384
                && n % 3 == 0
                && word(&cmd[4..]) == 1
                && word(&cmd[8..]) % 384 == 0
                && word(&cmd[12..]) == 128 * group as u32
                && word(&cmd[16..]) == 0,
            "unsupported indexed command {group}"
        );
        triangles += u64::from(n / 3);
    }
    ensure!(triangles >= 1024, "only {triangles} triangles");
    Ok(triangles)
}

fn compact(commands: &mut [u8], source: &[u8]) -> Result<Vec<u8>> {
    let mut result = Vec::with_capacity(commands.len() / 20 * 384);
    for (g, cmd) in commands.chunks_exact_mut(20).enumerate() {
        let at = word(&cmd[8..]) as usize;
        let slot = source
            .get(at..at + 384)
            .with_context(|| format!("missing index slot {g} at {at}"))?;
        ensure!(
            slot[..word(cmd) as usize].iter().all(|&v| v < 128),
            "bad index in group {g}"
        );
        cmd[8..12].copy_from_slice(&(result.len() as u32).to_le_bytes());
        result.extend_from_slice(slot);
    }
    Ok(result)
}

impl Snapshot {
    fn finish(&self) -> Result<()> {
        let data = readback(&self.staging)?;
        let groups = self
            .count
            .as_ref()
            .map_or(self.cap, |r| word(&data[r.clone()]).min(self.cap));
        ensure!(groups <= 65535, "resolved draw has {groups} groups");
        let mut draws = data[self.commands.clone()][..groups as usize * 20].to_vec();
        let tris = triangles(&draws)?;
        let slots = self.trace.slots()?;
        let classes = slots.iter().fold(0, |m, (_, mask)| m | mask);
        let needed = trace::STORAGE | trace::TEXTURE | trace::SAMPLER;
        ensure!(
            classes & needed == needed,
            "missing storage, images or samplers, mask={classes:#x}"
        );
        let missing = slots.iter().find(|(slot, mask)| {
            self.copies.captured.get(slot).copied().unwrap_or(0) & mask != *mask
        });
        if let Some(&(slot, mask)) = missing {
            let why = if self.indices.is_none() {
                format!(
                    "learned {} slots for {groups} groups, {tris} triangles",
                    slots.len()
                )
            } else {
                format!("new descriptor slot={slot} mask={mask:#x}, taking a fresh snapshot")
            };
            retry(
                &self.target,
                &why,
                Some(Learned {
                    key: self.key,
                    layout: self.layout,
                    code: self.code.clone(),
                    trace: self.trace.clone(),
                    slots,
                    windows: self.windows.clone(),
                    state: self.state,
                }),
            );
            return Ok(());
        }
        let indices = compact(
            &mut draws,
            &data[self.indices.clone().context("no index copy")?],
        )?;
        let mut files: BTreeMap<String, &[u8]> = BTreeMap::new();
        for (name, r) in &self.copies.files {
            files.insert(name.clone(), &data[r.clone()]);
        }
        for (name, b) in &self.copies.meta {
            files.insert(name.clone(), b);
        }
        let before = files["before.bin"];
        let after = files["after.bin"];
        let colors = (24 * PIXELS) as usize;
        let depth = colors..(28 * PIXELS) as usize;
        ensure!(before[..colors] != after[..colors], "no colour change");
        ensure!(before[depth.clone()] != after[depth], "no depth change");
        let records = files["records.bin"];
        for (slot, words) in &self.copies.sampled_records {
            let offset = *slot as usize * 32;
            ensure!(
                records.get(offset..offset + 16) == Some(raw(words)),
                "image record changed at slot {slot}"
            );
        }
        let mut buffers = Vec::new();
        for (slot, r, record) in &self.copies.storage {
            let mut original_va = 0;
            let mut stride = 0;
            if let Some(words) = record {
                let offset = *slot as usize * 32;
                ensure!(
                    records.get(offset..offset + 16) == Some(raw(words)),
                    "GPU record changed at slot {slot}"
                );
                original_va = u64::from(words[0]) | (u64::from(words[1]) << 32);
                stride = words[3];
            }
            buffers.push(CapturedBuffer {
                kind: CapturedBufferKind::BindlessSlot,
                slot: *slot,
                original_va,
                stride,
                data: data[r.clone()].to_vec(),
            });
        }
        // Indexed jobs have no replay vertex stream.
        let capture = MeshInputCapture {
            shader_hash: format!("{:016x}", self.target.vs),
            replay: Replay {
                vertices: 128,
                primitives: 128,
                vertex_bytes: 0,
            },
            groups,
            push: self.push,
            buffers,
        }
        .encode();
        files.insert(format!("{:016x}.owmc", self.target.vs), &capture);
        let positions = self.trace.positions(groups)?;
        for (g, cmd) in draws.chunks_exact(20).enumerate() {
            for &v in &indices[g * 384..g * 384 + word(cmd) as usize] {
                let at = (128 * g + v as usize) * 20;
                ensure!(word(&positions[at + 16..]) == 1, "missing vertex {g}/{v}");
            }
        }
        files.insert("positions.bin".into(), positions);
        files.insert("draws.bin".into(), &draws);
        files.insert("indices.bin".into(), &indices);
        files.insert("state.bin".into(), raw(&self.state));
        files.insert("vs.spv".into(), raw(&self.code.vs));
        files.insert(format!("{:016x}.spv", self.target.ps), raw(&self.code.ps));
        files.insert("driver-vs.spv".into(), raw(&self.code.driver_vs));
        files.insert("driver-ps.spv".into(), raw(&self.code.driver_ps));
        let mut manifest = format!(
            "{}groups={groups}\ntriangles={tris}\nslots={slots:?}\n",
            self.info
        );
        for (name, bytes) in &files {
            use std::fmt::Write;
            writeln!(
                manifest,
                "{name} bytes={} blake3={}",
                bytes.len(),
                blake3::hash(bytes)
            )?;
        }
        files.insert("manifest.txt".into(), manifest.as_bytes());
        if !current(&self.target) {
            return Ok(());
        }
        let dest = self.target.dest();
        match publish::write(&dest, &files) {
            Ok(bytes) => stop(
                &self.target,
                &format!(
                    "saved {} bytes={bytes} groups={groups} triangles={tris}",
                    dest.display()
                ),
            ),
            Err(e) => stop(&self.target, &format!("no package {e:#}")),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiny_capture_cpu_selection() {
        let mut dirs = std::collections::HashSet::new();
        assert!(Pair::selected(0).is_none() && Pair::selected(6).is_none());
        for (i, pair) in PAIRS.into_iter().enumerate() {
            let row = i as i64 + 1;
            assert_eq!(
                live::parse_value(live::def(Id::TinyCapture).kind, &row.to_string()),
                Some(row)
            );
            assert_eq!(Pair::selected(row), Some(pair));
            assert!(dirs.insert(pair.dest()));
            let (mut vs, mut ps) = ([0; 32], [0; 32]);
            vs[..8].copy_from_slice(&pair.vs.to_be_bytes());
            ps[..8].copy_from_slice(&pair.ps.to_be_bytes());
            assert!(binaries(&vs, Some(&ps)).is_some());
            ps[7] ^= 1;
            assert!(binaries(&vs, Some(&ps)).is_none());
            let target = Arc::new(pair);
            let s = Session {
                target: Some(target.clone()),
                ..Session::default()
            };
            assert!(s.active(&target));
            assert!(!s.active(&Arc::new(pair)));
        }
    }

    #[test]
    fn tiny_capture_cpu_contract() -> Result<()> {
        let mut chunks = vec![(12..16, 256, vec![0, 48, 96, 144])];
        assert!(isolate(&mut chunks, 14));
        assert_eq!(
            chunks,
            vec![
                (12..14, 256, vec![0, 48]),
                (14..15, 256, vec![96]),
                (15..16, 256, vec![144])
            ]
        );
        let mut copies = Copies::default();
        copies.reserve(LIMIT)?;
        assert!(copies.reserve(1).is_err());
        let mut commands = Vec::new();
        for group in 0..8 {
            commands.extend_from_slice(raw(&[384, 1, 384 * (7 - group), 128 * group, 0]));
        }
        assert_eq!(triangles(&commands)?, 1024);
        assert!(triangles(&commands[..7 * 20]).is_err());
        assert!(compact(&mut commands.clone(), &[128; 384 * 8]).is_err());
        assert!(compact(&mut commands.clone(), &[0; 384 * 7]).is_err());
        let source: Vec<_> = (0..8).flat_map(|i| [i; 384]).collect();
        let packed = compact(&mut commands, &source)?;
        assert_eq!(word(&commands[8..]), 0);
        assert_eq!(word(&commands[7 * 20 + 8..]), 7 * 384);
        assert_eq!((packed[0], packed[384 * 7]), (7, 0));
        Ok(())
    }

    #[test]
    fn tiny_capture_cpu_modules() -> Result<()> {
        use std::{
            io::Write,
            process::{Command, Stdio},
        };
        let Some(path) = std::env::var_os("TINY_CPU_MODULES") else {
            return Ok(());
        };
        use crate::direct::early_z::vertex_usage;
        let module = |name: &str| -> Result<Vec<u32>> {
            let bytes = std::fs::read(Path::new(&path).join(format!("{name}.spv")))?;
            Ok(bytes.chunks_exact(4).map(word).collect())
        };
        for pair in PAIRS {
            let (v, p) = (format!("{:016x}", pair.vs), format!("{:016x}", pair.ps));
            let (vs, ps) = (module(&v)?, module(&p)?);
            let mut variants = vec![("raw", vs.clone(), ps.clone())];
            let (mut a, mut b) = (vs.clone(), ps.clone());
            if vertex_usage::apply(&mut a, &mut b).is_some() {
                variants.push(("usage", a, b));
            }
            let (mut a, mut b) = (vs, ps);
            if vertex_usage::apply_v2(&mut a, &mut b).is_some() {
                variants.push(("usage-v2", a, b));
            }
            for (variant, vs, ps) in variants {
                for (name, mut w) in [(&v, vs), (&p, ps)] {
                    for bound in [false, true] {
                        if bound {
                            crate::buffer_views::bound_tables(
                                &mut w,
                                crate::direct::bindless::CANONICAL_VIEWS,
                                crate::direct::bindless::SAMPLER_SLOTS,
                            );
                        }
                        if name == &v && bound {
                            let script = Path::new(env!("CARGO_MANIFEST_DIR"))
                                .join("src/direct/mesh/tiny_slice.py");
                            for count in [false, true] {
                                let mut cmd = Command::new("py");
                                cmd.arg("-3").arg(&script).arg("-");
                                if count {
                                    cmd.arg("--count");
                                }
                                let mut child =
                                    cmd.stdin(Stdio::piped()).stdout(Stdio::null()).spawn()?;
                                child.stdin.take().unwrap().write_all(raw(&w))?;
                                ensure!(
                                    child.wait()?.success(),
                                    "invalid slice {name} {variant} count={count}"
                                );
                            }
                        }
                        let output =
                            trace::traced(&w, crate::direct::bindless::CANONICAL_VIEWS, 64)?;
                        let mut child = Command::new("spirv-val")
                            .args(["--target-env", "vulkan1.3", "--skip-block-layout", "-"])
                            .stdin(Stdio::piped())
                            .spawn()?;
                        child.stdin.take().unwrap().write_all(raw(&output))?;
                        ensure!(
                            child.wait()?.success(),
                            "invalid probe {name} bound={bound}"
                        );
                        eprintln!(
                            "validated probe {variant} {name} bound={bound} atomic_or={} bytes={}",
                            trace::instructions(&w[5..])
                                .filter(|i| i[0] as u16 == 241)
                                .count(),
                            output.len() * 4
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
