//! One captured indexed G-buffer draw. See tiny.md for the input contract.
//! No fallback to fake inputs, previously transformed vertices or a stand-in PS.
use super::{CapturedBufferKind, MeshInputCapture, bindless};
use crate::{
    direct::graphics::native::tiny_capture::PAIRS,
    gpu::Gpu,
    image::Image,
    memory::{Buffer, Placement},
};
use anyhow::{Context, Result, ensure};
use ash::vk::{self, AccessFlags2 as A, ImageAspectFlags as Aspect, PipelineStageFlags2 as S};
use std::{fs, path::Path, sync::Arc};

const W: u32 = 1280;
const H: u32 = 720;
const PIXELS: usize = (W * H) as usize;
const MARKS: usize = 1 << 20;
const HEADER: usize = MARKS + 32;
const COUNTERS: usize = 3 * 4;
const COLOR: usize = PIXELS * 24;
const DEPTH: usize = PIXELS * 4;
const FRAME: usize = COLOR + DEPTH + PIXELS;
const GENERAL: vk::ImageLayout = vk::ImageLayout::GENERAL;
const ALL: vk::ShaderStageFlags = vk::ShaderStageFlags::ALL;
const GRAPHICS: vk::PipelineBindPoint = vk::PipelineBindPoint::GRAPHICS;
const COMPUTE: vk::PipelineBindPoint = vk::PipelineBindPoint::COMPUTE;

fn read(dir: &Path, name: &str) -> Result<Vec<u8>> {
    let path = dir.join(name);
    fs::read(&path).with_context(|| format!("missing draw input {}", path.display()))
}

fn words(bytes: &[u8]) -> Result<Vec<u32>> {
    ensure!(bytes.len() % 4 == 0, "unaligned word array");
    Ok(bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect())
}

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn visit(
    commands: &[u8],
    source: &[u8],
    mut group: impl FnMut(usize, &[u8]) -> Result<()>,
) -> Result<u64> {
    ensure!(
        !commands.is_empty()
            && commands.len() % 20 == 0
            && source.len() == commands.len() / 20 * 384,
        "bad command or index file"
    );
    let mut triangles = 0;
    for (g, c) in words(commands)?.chunks_exact(5).enumerate() {
        let (n, first) = (c[0] as usize, c[2] as usize);
        ensure!(
            n <= 384
                && n % 3 == 0
                && first % 384 == 0
                && c[1] == 1
                && c[3] == 128 * g as u32
                && c[4] == 0,
            "unsupported expand command {g}"
        );
        let corners = source.get(first..first + n).context("index range")?;
        ensure!(
            corners.iter().all(|&i| i < 128),
            "invalid vertex in group {g}"
        );
        group(g, corners)?;
        triangles += n as u64 / 3;
    }
    ensure!(
        triangles >= 1024,
        "need a heavy draw, got {triangles} triangles"
    );
    Ok(triangles)
}

#[path = "tiny_count.rs"]
mod count;

struct Draw {
    capture: MeshInputCapture,
    state: Vec<u32>,
    vs: Vec<u32>,
    ps: Vec<u32>,
    cs: Vec<u32>,
    counted: Vec<u32>,
    initial: Vec<u8>,
    work: Vec<u8>,
    indices: usize,
    filtered: usize,
    triangles: u64,
}

impl Draw {
    fn load(dir: &Path) -> Result<Self> {
        let manifest = fs::read_to_string(dir.join("manifest.txt"))?;
        // Fail before opening Vulkan if any part of the recorded job changed.
        for line in manifest.lines() {
            if let Some((file, rest)) = line.split_once(" bytes=") {
                let (len, digest) = rest.split_once(" blake3=").context("invalid manifest")?;
                let data = read(dir, file)?;
                ensure!(
                    data.len() == len.parse::<usize>()?
                        && blake3::hash(&data).to_hex().as_str() == digest,
                    "corrupt input {file}"
                );
            }
        }
        let name = manifest
            .lines()
            .find_map(|l| l.strip_prefix("program="))
            .context("missing program")?;
        let pair = PAIRS
            .iter()
            .find(|p| p.name() == name)
            .context("unknown shader pair")?;
        println!("{} {name}", dir.display());
        let hash = format!("{:016x}", pair.vs);
        let capture = MeshInputCapture::decode(&read(dir, &format!("{hash}.owmc"))?)?;
        ensure!(
            capture.shader_hash == hash
                && (1..=65535).contains(&capture.groups)
                && !capture.buffers.is_empty(),
            "indexed draw does not match manifest"
        );
        let state = words(&read(dir, "state.bin")?)?;
        ensure!(
            state.len() == 23
                && state[0] <= 2
                && state[1] <= 1
                && state[2] <= 1
                && state[17..].iter().all(|&x| x <= 15),
            "unsupported raster state"
        );
        let initial = read(dir, "before.bin")?;
        ensure!(
            initial.len() == FRAME,
            "need six G-buffer planes plus D32 and S8"
        );
        let commands = read(dir, "draws.bin")?;
        let source = read(dir, "indices.bin")?;
        ensure!(
            commands.len() == capture.groups as usize * 20 && source.len() % 384 == 0,
            "bad draw slots"
        );
        let triangles = visit(&commands, &source, |_, _| Ok(()))?;
        let indices = HEADER + commands.len();
        let filtered = indices + source.len();
        let output = filtered + commands.len();
        let counters = output + 384 * capture.groups as usize;
        let size = counters + COUNTERS;
        ensure!(size <= 128 << 20, "workspace exceeds 128 MiB");
        let mut work = vec![0; size];
        let offsets = [HEADER, indices, filtered, output].map(|x| (x / 4) as u32);
        work[MARKS..MARKS + 16].copy_from_slice(&bytes(&offsets));
        work[MARKS + 16..MARKS + 28].copy_from_slice(&bytes(&state[..3]));
        work[MARKS + 28..HEADER].copy_from_slice(&((counters / 4) as u32).to_le_bytes());
        work[HEADER..indices].copy_from_slice(&commands);
        work[indices..filtered].copy_from_slice(&source);
        // Use the installed modules, including the selected variant, bounds
        // and every residency OR. No second translation or bounds pass.
        let vs = words(&read(dir, "driver-vs.spv")?)?;
        let ps = words(&read(dir, "driver-ps.spv")?)?;
        let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/direct/mesh/tiny_slice.py");
        let slice = |count: bool| -> Result<Vec<u32>> {
            let mut cmd = std::process::Command::new("py");
            cmd.arg("-3").arg(&script).arg(dir.join("driver-vs.spv"));
            if count {
                cmd.arg("--count");
            }
            let out = cmd.output()?;
            ensure!(
                out.status.success(),
                "position slice: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            words(&out.stdout)
        };
        let cs = slice(false)?;
        let counted = slice(true)?;
        Ok(Self {
            capture,
            state,
            vs,
            ps,
            cs,
            counted,
            initial,
            work,
            indices,
            filtered,
            triangles,
        })
    }
}

fn sync(d: &ash::Device, cmd: vk::CommandBuffer, src: S, write: A, dst: S, access: A) {
    let barrier = [vk::MemoryBarrier2::default()
        .src_stage_mask(src)
        .src_access_mask(write)
        .dst_stage_mask(dst)
        .dst_access_mask(access)];
    unsafe {
        d.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&barrier),
        )
    };
}

fn mapped(gpu: &Arc<Gpu>, data: &[u8]) -> Result<Buffer> {
    let buf = Buffer::new(gpu, data.len() as u64, Placement::Mapped)?;
    let ptr = buf.coherent_address().context("coherent upload")?;
    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.as_ptr().cast(), data.len()) };
    Ok(buf)
}

struct Queue {
    gpu: Arc<Gpu>,
    pool: vk::CommandPool,
}

impl Queue {
    fn run(&self, f: impl FnOnce(&ash::Device, vk::CommandBuffer) -> Result<()>) -> Result<()> {
        let d = &self.gpu.device;
        // All recording and queue access in this test is single threaded.
        unsafe {
            let cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.pool)
                    .command_buffer_count(1),
            )?[0];
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            f(d, cmd)?;
            sync(
                d,
                cmd,
                S::ALL_COMMANDS,
                A::MEMORY_WRITE,
                S::ALL_COMMANDS | S::HOST,
                A::MEMORY_READ | A::MEMORY_WRITE | A::HOST_READ,
            );
            d.end_command_buffer(cmd)?;
            let list = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            d.queue_submit2(
                self.gpu.queue,
                &[vk::SubmitInfo2::default().command_buffer_infos(&list)],
                vk::Fence::null(),
            )?;
            d.queue_wait_idle(self.gpu.queue)?;
            d.free_command_buffers(self.pool, &[cmd]);
        }
        Ok(())
    }

    fn upload(&self, data: &[u8]) -> Result<Buffer> {
        ensure!(!data.is_empty() && data.len() % 4 == 0, "bad upload length");
        let src = mapped(&self.gpu, data)?;
        let dst = Buffer::with_usage(
            &self.gpu,
            data.len() as u64,
            Placement::Local,
            vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER,
        )?;
        self.run(|d, cmd| {
            unsafe {
                d.cmd_copy_buffer(
                    cmd,
                    src.handle,
                    dst.handle,
                    &[vk::BufferCopy::default().size(data.len() as u64)],
                )
            };
            Ok(())
        })?;
        Ok(dst)
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        unsafe { self.gpu.device.destroy_command_pool(self.pool, None) }
    }
}

struct Plane {
    image: Image,
    view: vk::ImageView,
    regions: Vec<vk::BufferImageCopy>,
}

impl Drop for Plane {
    fn drop(&mut self) {
        unsafe { self.image.gpu.device.destroy_image_view(self.view, None) }
    }
}

impl Plane {
    fn new(
        q: &Queue,
        image: Image,
        array: bool,
        regions: Vec<vk::BufferImageCopy>,
    ) -> Result<Self> {
        let range = image.range(image.aspect);
        let kind = if image.kind == vk::ImageType::TYPE_1D {
            vk::ImageViewType::TYPE_1D
        } else if array {
            vk::ImageViewType::TYPE_2D_ARRAY
        } else {
            vk::ImageViewType::TYPE_2D
        };
        q.run(|d, cmd| {
            let transitions = [vk::ImageMemoryBarrier2::default()
                .image(image.image)
                .subresource_range(range)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(GENERAL)
                .dst_stage_mask(S::ALL_COMMANDS)
                .dst_access_mask(A::MEMORY_WRITE | A::MEMORY_READ)];
            unsafe {
                d.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&transitions),
                )
            };
            Ok(())
        })?;
        let view = unsafe {
            q.gpu.device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image.image)
                    .format(image.format)
                    .view_type(kind)
                    .subresource_range(range),
                None,
            )
        }?;
        Ok(Self {
            image,
            view,
            regions,
        })
    }

    fn restore(&self, cmd: vk::CommandBuffer, src: &Buffer) -> Result<()> {
        unsafe {
            crate::depth_write::copy_buffer_to_image(
                cmd,
                src.handle,
                src.address,
                &self.image,
                &self.regions,
            )
        }
    }
}

fn region(
    at: usize,
    aspect: Aspect,
    extent: vk::Extent3D,
    mip: u32,
    layers: u32,
) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .buffer_offset(at as u64)
        .image_extent(extent)
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(aspect)
                .mip_level(mip)
                .layer_count(layers),
        )
}

fn targets(q: &Queue) -> Result<Vec<Plane>> {
    let extent = vk::Extent3D {
        width: W,
        height: H,
        depth: 1,
    };
    let mut result = Vec::new();
    for (i, dxgi) in [29, 28, 28, 28, 34, 28, 20].into_iter().enumerate() {
        let depth = i == 6;
        let image = Image::new(
            &q.gpu,
            dxgi,
            vk::ImageType::TYPE_2D,
            extent,
            1,
            1,
            if depth { 2 } else { 1 },
        )?;
        let regions = if depth {
            vec![
                region(COLOR, Aspect::DEPTH, extent, 0, 1),
                region(COLOR + DEPTH, Aspect::STENCIL, extent, 0, 1),
            ]
        } else {
            vec![region(i * 4 * PIXELS, Aspect::COLOR, extent, 0, 1)]
        };
        result.push(Plane::new(q, image, false, regions)?);
    }
    Ok(result)
}

struct StoragePlane {
    slot: u32,
    plane: Plane,
    before: Buffer,
    expected: Vec<u8>,
}

struct Bindings {
    gpu: Arc<Gpu>,
    pool: vk::DescriptorPool,
    first: vk::DescriptorSetLayout,
    plain: vk::PipelineLayout,
    layout: vk::PipelineLayout,
    sets: [vk::DescriptorSet; 2],
    buffers: Vec<Buffer>,
    views: Vec<vk::BufferView>,
    textures: Vec<Plane>,
    storage: Vec<StoragePlane>,
    samplers: Vec<vk::Sampler>,
}

impl Drop for Bindings {
    fn drop(&mut self) {
        let d = &self.gpu.device;
        unsafe {
            d.destroy_descriptor_pool(self.pool, None);
            self.gpu.buffer_views.forget(d, self.plain);
            d.destroy_pipeline_layout(self.plain, None);
            d.destroy_descriptor_set_layout(self.first, None);
            for &v in &self.views {
                d.destroy_buffer_view(v, None);
            }
            for &s in &self.samplers {
                d.destroy_sampler(s, None);
            }
        }
    }
}

impl Bindings {
    fn new(q: &Queue, dir: &Path, draw: &Draw, work: &Buffer) -> Result<Self> {
        use vk::DescriptorType as T;
        let gpu = &q.gpu;
        let d = &gpu.device;
        let (first, plain, slots, samplers, _) =
            bindless::create_layout(gpu, bindless::CANONICAL_VIEWS)?;
        let layout = gpu
            .buffer_views
            .layout_for(gpu, plain, &[&draw.vs, &draw.ps])?;
        ensure!(layout != plain, "expected set 1 vertex inputs");
        let second = gpu
            .buffer_views
            .make_set(gpu, plain)?
            .context("missing set 1")?;
        let size = |ty, descriptor_count| vk::DescriptorPoolSize {
            ty,
            descriptor_count,
        };
        let sizes = [
            size(T::STORAGE_BUFFER, 2),
            size(T::SAMPLED_IMAGE, slots),
            size(T::STORAGE_IMAGE, slots),
            size(T::SAMPLER, samplers),
            size(T::UNIFORM_TEXEL_BUFFER, slots),
            size(T::STORAGE_TEXEL_BUFFER, slots),
        ];
        let pool = unsafe {
            d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
                    .max_sets(1)
                    .pool_sizes(&sizes),
                None,
            )
        }?;
        let set = unsafe {
            d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&[first]),
            )?[0]
        };
        let mut result = Self {
            gpu: gpu.clone(),
            pool,
            first,
            plain,
            layout,
            sets: [set, second],
            buffers: Vec::new(),
            views: Vec::new(),
            textures: Vec::new(),
            storage: Vec::new(),
            samplers: Vec::new(),
        };
        let write = |set, binding, slot, ty| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(binding)
                .dst_array_element(slot)
                .descriptor_type(ty)
        };
        let storage = |buf: &Buffer| {
            [vk::DescriptorBufferInfo::default()
                .buffer(buf.handle)
                .range(vk::WHOLE_SIZE)]
        };
        let table = read(dir, "records.bin")?;
        ensure!(
            table.len() == slots as usize * 32 + bindless::read_guard_bytes() as usize,
            "wrong records size (slots={slots})"
        );
        let records = q.upload(&table)?;
        unsafe {
            d.update_descriptor_sets(
                &[
                    write(set, 0, 0, T::STORAGE_BUFFER).buffer_info(&storage(&records)),
                    write(set, 6, 0, T::STORAGE_BUFFER).buffer_info(&storage(work)),
                ],
                &[],
            )
        };
        result.buffers.push(records);
        let mut seen = std::collections::HashSet::new();
        for b in &draw.capture.buffers {
            ensure!(
                b.kind == CapturedBufferKind::BindlessSlot
                    && b.slot < slots + 65536
                    && seen.insert(b.slot)
                    && b.data.len() <= gpu.properties.limits.max_storage_buffer_range as usize,
                "invalid set 1 slot {}",
                b.slot
            );
            let buf = q.upload(&b.data)?;
            unsafe {
                d.update_descriptor_sets(
                    &[write(second, 0, b.slot, T::STORAGE_BUFFER).buffer_info(&storage(&buf))],
                    &[],
                )
            };
            result.buffers.push(buf);
        }

        let texels = words(&read(dir, "texels.bin")?)?;
        ensure!(texels.len() % 2 == 0, "bad texel table");
        for row in texels.chunks_exact(2) {
            let [slot, format] = [row[0], row[1]];
            ensure!(slot < slots, "texel slot");
            let buf = q.upload(&read(dir, &format!("texel-{slot}.bin"))?)?;
            let view = unsafe {
                d.create_buffer_view(
                    &vk::BufferViewCreateInfo::default()
                        .buffer(buf.handle)
                        .format(vk::Format::from_raw(format as i32))
                        .range(vk::WHOLE_SIZE),
                    None,
                )
            }?;
            unsafe {
                d.update_descriptor_sets(
                    &[write(set, 4, slot, T::UNIFORM_TEXEL_BUFFER).texel_buffer_view(&[view])],
                    &[],
                )
            };
            result.views.push(view);
            result.buffers.push(buf);
        }

        let textures = words(&read(dir, "images.bin")?)?;
        ensure!(
            !textures.is_empty() && textures.len() % 7 == 0,
            "bad texture table"
        );
        for row in textures.chunks_exact(7) {
            let [slot, dxgi, width, height, levels, layers, kind]: [u32; 7] = row.try_into()?;
            let writable = kind == 4;
            ensure!(
                slot < slots
                    && width > 0
                    && height > 0
                    && levels > 0
                    && levels <= 16
                    && layers > 0
                    && (kind == 1 || (matches!(kind, 0 | 2 | 4) && layers == 1))
                    && (kind != 2 || height == 1)
                    && (!writable || levels == 1),
                "bad texture shape"
            );
            let extent = vk::Extent3D {
                width,
                height,
                depth: 1,
            };
            let ty = if kind == 2 {
                vk::ImageType::TYPE_1D
            } else {
                vk::ImageType::TYPE_2D
            };
            let img = Image::new(
                gpu,
                dxgi,
                ty,
                extent,
                levels,
                layers,
                if writable { 4 } else { 0 },
            )?;
            let mut regions = Vec::new();
            let (block, unit) = match dxgi {
                70..=72 | 79..=81 => (4, 8),
                73..=78 | 82..=84 | 94..=99 => (4, 16),
                _ => (
                    1,
                    crate::image::uncompressed_texel_bytes(dxgi)
                        .context("unsupported texture format")?,
                ),
            };
            let mut at = 0;
            for mip in 0..levels {
                let size = vk::Extent3D {
                    width: (width >> mip).max(1),
                    height: (height >> mip).max(1),
                    depth: 1,
                };
                regions.push(region(at, Aspect::COLOR, size, mip, layers));
                at += (size.width.div_ceil(block) as usize
                    * size.height.div_ceil(block) as usize
                    * unit as usize
                    * layers as usize)
                    .next_multiple_of(4);
            }
            let raw = read(dir, &format!("image-{slot}.bin"))?;
            ensure!(raw.len() == at, "texture {slot} needs {at} bytes");
            let staging = mapped(gpu, &raw)?;
            let plane = Plane::new(q, img, kind == 1, regions)?;
            q.run(|_, cmd| plane.restore(cmd, &staging))?;
            let image = [vk::DescriptorImageInfo::default()
                .image_view(plane.view)
                .image_layout(GENERAL)];
            let (binding, ty) = if writable {
                (2, T::STORAGE_IMAGE)
            } else {
                (1, T::SAMPLED_IMAGE)
            };
            unsafe {
                d.update_descriptor_sets(&[write(set, binding, slot, ty).image_info(&image)], &[])
            };
            if writable {
                let expected = read(dir, &format!("after-image-{slot}.bin"))?;
                ensure!(expected.len() == at, "bad storage image {slot}");
                result.storage.push(StoragePlane {
                    slot,
                    plane,
                    before: staging,
                    expected,
                });
            } else {
                result.textures.push(plane);
            }
        }
        let data = words(&read(dir, "samplers.bin")?)?;
        ensure!(
            !data.is_empty() && data.len() % 12 == 0,
            "bad sampler table"
        );
        for s in data.chunks_exact(12) {
            ensure!(s[0] < samplers, "sampler slot");
            let mode = |x: u32| vk::SamplerAddressMode::from_raw(x as i32);
            let aniso = f32::from_bits(s[10]);
            let info = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::from_raw(s[1] as i32))
                .min_filter(vk::Filter::from_raw(s[2] as i32))
                .mipmap_mode(vk::SamplerMipmapMode::from_raw(s[3] as i32))
                .address_mode_u(mode(s[4]))
                .address_mode_v(mode(s[5]))
                .address_mode_w(mode(s[6]))
                .mip_lod_bias(f32::from_bits(s[7]))
                .min_lod(f32::from_bits(s[8]))
                .max_lod(f32::from_bits(s[9]))
                .anisotropy_enable(aniso > 0.)
                .max_anisotropy(aniso)
                .border_color(vk::BorderColor::from_raw(s[11] as i32));
            let sampler = unsafe { d.create_sampler(&info, None) }?;
            result.samplers.push(sampler);
            let image = [vk::DescriptorImageInfo::default().sampler(sampler)];
            unsafe {
                d.update_descriptor_sets(&[write(set, 3, s[0], T::SAMPLER).image_info(&image)], &[])
            };
        }
        Ok(result)
    }
}

fn area() -> vk::Rect2D {
    vk::Rect2D::default().extent(vk::Extent2D {
        width: W,
        height: H,
    })
}

fn graphics(bind: &Bindings, draw: &Draw, targets: &[Plane]) -> Result<vk::Pipeline> {
    let d = &bind.gpu.device;
    let s = &draw.state;
    let flip = s[2] != 0;
    let vp = [vk::Viewport {
        x: 0.,
        y: if flip { H as f32 } else { 0. },
        width: W as f32,
        height: if flip { -(H as f32) } else { H as f32 },
        min_depth: 0.,
        max_depth: 1.,
    }];
    let sc = [area()];
    let viewport = vk::PipelineViewportStateCreateInfo::default()
        .viewports(&vp)
        .scissors(&sc);
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .line_width(1.)
        .cull_mode(vk::CullModeFlags::from_raw(s[0]))
        .front_face(vk::FrontFace::from_raw(s[1] as i32));
    let face = |i: usize| {
        vk::StencilOpState::default()
            .fail_op(vk::StencilOp::from_raw(s[i] as i32))
            .pass_op(vk::StencilOp::from_raw(s[i + 1] as i32))
            .depth_fail_op(vk::StencilOp::from_raw(s[i + 2] as i32))
            .compare_op(vk::CompareOp::from_raw(s[i + 3] as i32))
            .compare_mask(s[i + 4])
            .write_mask(s[i + 5])
            .reference(s[i + 6])
    };
    let depth = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::GREATER_OR_EQUAL)
        .stencil_test_enable(true)
        .front(face(3))
        .back(face(10));
    let vi = vk::PipelineVertexInputStateCreateInfo::default();
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let ms = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let colors: Vec<_> = targets[..6].iter().map(|t| t.image.format).collect();
    let masks: Vec<_> = s[17..]
        .iter()
        .map(|&m| {
            vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::from_raw(m))
        })
        .collect();
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&masks);
    let ds = targets[6].image.format;
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&colors)
        .depth_attachment_format(ds)
        .stencil_attachment_format(ds);
    unsafe {
        let module = |code: &[u32]| {
            d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None)
        };
        let (vs, ps) = (module(&draw.vs)?, module(&draw.ps)?);
        let stage = |module, stage| {
            vk::PipelineShaderStageCreateInfo::default()
                .module(module)
                .stage(stage)
                .name(c"main")
        };
        let stages = [
            stage(vs, vk::ShaderStageFlags::VERTEX),
            stage(ps, vk::ShaderStageFlags::FRAGMENT),
        ];
        let ci = vk::GraphicsPipelineCreateInfo::default()
            .layout(bind.layout)
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&ms)
            .depth_stencil_state(&depth)
            .color_blend_state(&blend)
            .push_next(&mut rendering);
        let pipelines = d.create_graphics_pipelines(vk::PipelineCache::null(), &[ci], None);
        d.destroy_shader_module(vs, None);
        d.destroy_shader_module(ps, None);
        Ok(pipelines.map_err(|(_, err)| err)?[0])
    }
}

struct Trial<'a> {
    q: &'a Queue,
    draw: &'a Draw,
    bindings: Bindings,
    targets: Vec<Plane>,
    work: Buffer,
    saved: Buffer,
    before: Buffer,
    after: Buffer,
    timestamps: vk::QueryPool,
    stats: vk::QueryPool,
    filter: vk::Pipeline,
    counted: vk::Pipeline,
    graphics: vk::Pipeline,
}

impl Drop for Trial<'_> {
    fn drop(&mut self) {
        let d = &self.q.gpu.device;
        unsafe {
            d.destroy_pipeline(self.filter, None);
            d.destroy_pipeline(self.counted, None);
            d.destroy_pipeline(self.graphics, None);
            d.destroy_query_pool(self.timestamps, None);
            d.destroy_query_pool(self.stats, None);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Original,
    Prepared,
    EachTime,
}

impl<'a> Trial<'a> {
    fn new(q: &'a Queue, dir: &Path, draw: &'a Draw) -> Result<Self> {
        let gpu = &q.gpu;
        let d = &gpu.device;
        let work = q.upload(&draw.work)?;
        let saved = Buffer::with_usage(
            gpu,
            (draw.work.len() - draw.filtered) as u64,
            Placement::Local,
            vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER,
        )?;
        let before = q.upload(&draw.initial)?;
        let bindings = Bindings::new(q, dir, draw, &work)?;
        let extra: usize = bindings.storage.iter().map(|s| s.expected.len()).sum();
        let after = Buffer::new(gpu, (FRAME + MARKS + extra) as u64, Placement::Mapped)?;
        let targets = targets(q)?;
        let graphics = graphics(&bindings, draw, &targets)?;
        // The sliced VS is already bounded. Use the graphics layout even
        // when the position calculation needs only a subset of its sets.
        let compute = |words: &[u32]| -> Result<vk::Pipeline> {
            unsafe {
                let module = d.create_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(words),
                    None,
                )?;
                let ci = vk::ComputePipelineCreateInfo::default()
                    .layout(bindings.layout)
                    .stage(
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(vk::ShaderStageFlags::COMPUTE)
                            .module(module)
                            .name(c"main"),
                    );
                let result = d.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None);
                d.destroy_shader_module(module, None);
                Ok(result.map_err(|(_, e)| e)?[0])
            }
        };
        let filter = compute(&draw.cs)?;
        let counted = compute(&draw.counted)?;
        let timestamps = unsafe {
            d.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(2),
                None,
            )
        }?;
        use vk::QueryPipelineStatisticFlags as P;
        let stats = unsafe {
            d.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::PIPELINE_STATISTICS)
                    .query_count(1)
                    .pipeline_statistics(
                        P::INPUT_ASSEMBLY_PRIMITIVES | P::VERTEX_SHADER_INVOCATIONS,
                    ),
                None,
            )
        }?;
        Ok(Self {
            q,
            draw,
            bindings,
            targets,
            work,
            saved,
            before,
            after,
            timestamps,
            stats,
            filter,
            counted,
            graphics,
        })
    }

    fn dispatch(&self, d: &ash::Device, cmd: vk::CommandBuffer, pipeline: vk::Pipeline) {
        unsafe {
            d.cmd_bind_pipeline(cmd, COMPUTE, pipeline);
            d.cmd_bind_descriptor_sets(
                cmd,
                COMPUTE,
                self.bindings.layout,
                0,
                &self.bindings.sets,
                &[],
            );
            d.cmd_dispatch(cmd, self.draw.capture.groups, 1, 1);
        }
    }

    // Keep an independent copy for B. Poison C's output before every trial.
    fn prepare(&self) -> Result<[u32; 3]> {
        let counts = Buffer::new(&self.q.gpu, COUNTERS as u64, Placement::Mapped)?;
        self.q.run(|d, cmd| {
            unsafe {
                d.cmd_push_constants(
                    cmd,
                    self.bindings.layout,
                    ALL,
                    0,
                    &bytes(&self.draw.capture.push),
                )
            };
            self.dispatch(d, cmd, self.counted);
            sync(
                d,
                cmd,
                S::COMPUTE_SHADER,
                A::SHADER_WRITE,
                S::COPY,
                A::TRANSFER_READ,
            );
            let region = vk::BufferCopy::default()
                .src_offset(self.draw.filtered as u64)
                .size((self.draw.work.len() - self.draw.filtered) as u64);
            unsafe {
                d.cmd_copy_buffer(cmd, self.work.handle, self.saved.handle, &[region]);
                d.cmd_copy_buffer(
                    cmd,
                    self.work.handle,
                    counts.handle,
                    &[vk::BufferCopy::default()
                        .src_offset((self.draw.work.len() - COUNTERS) as u64)
                        .size(COUNTERS as u64)],
                );
            }
            Ok(())
        })?;
        let ptr = counts.coherent_address().context("counter readback")?;
        Ok(unsafe { ptr.as_ptr().cast::<[u32; 3]>().read_unaligned() })
    }

    fn run(&self, mode: Mode, inspect: bool) -> Result<f64> {
        let draw = self.draw;
        let targets: Vec<_> = self
            .targets
            .iter()
            .map(|p| {
                vk::RenderingAttachmentInfo::default()
                    .image_view(p.view)
                    .image_layout(GENERAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE)
            })
            .collect();
        let info = vk::RenderingInfo::default()
            .layer_count(1)
            .render_area(area())
            .color_attachments(&targets[..6])
            .depth_attachment(&targets[6])
            .stencil_attachment(&targets[6]);
        let (buf, at) = match mode {
            Mode::Original => (self.work.handle, HEADER),
            Mode::Prepared => (self.saved.handle, 0),
            Mode::EachTime => (self.work.handle, draw.filtered),
        };
        let index_at = at + draw.indices - HEADER;
        let push = bytes(&draw.capture.push);
        let layout = self.bindings.layout;
        self.q.run(|d, cmd| {
            // Restore all eight planes before timing. Depth can require its own
            // graphics pipeline, so bind the captured draw only afterwards.
            for s in &self.bindings.storage {
                s.plane.restore(cmd, &s.before)?;
            }
            for target in &self.targets {
                target.restore(cmd, &self.before)?;
            }
            unsafe {
                d.cmd_fill_buffer(cmd, self.work.handle, 0, MARKS as u64, 0);
                d.cmd_fill_buffer(
                    cmd,
                    self.work.handle,
                    draw.filtered as u64,
                    vk::WHOLE_SIZE,
                    0,
                );
                d.cmd_reset_query_pool(cmd, self.timestamps, 0, 2);
                if inspect {
                    d.cmd_reset_query_pool(cmd, self.stats, 0, 1);
                }
                sync(
                    d,
                    cmd,
                    S::ALL_COMMANDS,
                    A::MEMORY_WRITE,
                    S::ALL_COMMANDS,
                    A::MEMORY_READ | A::MEMORY_WRITE,
                );
                d.cmd_push_constants(cmd, layout, ALL, 0, &push);
                d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, self.timestamps, 0);
                if mode == Mode::EachTime {
                    self.dispatch(d, cmd, self.filter);
                    sync(
                        d,
                        cmd,
                        S::COMPUTE_SHADER,
                        A::SHADER_WRITE,
                        S::INDEX_INPUT | S::DRAW_INDIRECT | S::VERTEX_SHADER | S::FRAGMENT_SHADER,
                        A::INDEX_READ | A::INDIRECT_COMMAND_READ | A::SHADER_READ | A::SHADER_WRITE,
                    );
                }
                d.cmd_begin_rendering(cmd, &info);
                d.cmd_bind_pipeline(cmd, GRAPHICS, self.graphics);
                d.cmd_bind_descriptor_sets(cmd, GRAPHICS, layout, 0, &self.bindings.sets, &[]);
                d.cmd_bind_index_buffer(cmd, buf, index_at as u64, vk::IndexType::UINT8_EXT);
                if inspect {
                    d.cmd_begin_query(cmd, self.stats, 0, vk::QueryControlFlags::empty());
                }
                d.cmd_draw_indexed_indirect(cmd, buf, at as u64, draw.capture.groups, 20);
                if inspect {
                    d.cmd_end_query(cmd, self.stats, 0);
                }
                d.cmd_end_rendering(cmd);
                d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, self.timestamps, 1);
                if inspect {
                    sync(
                        d,
                        cmd,
                        S::ALL_COMMANDS,
                        A::MEMORY_WRITE,
                        S::COPY,
                        A::TRANSFER_READ,
                    );
                    let mut offset = (FRAME + MARKS) as u64;
                    for s in &self.bindings.storage {
                        let region = s.plane.regions[0].buffer_offset(offset);
                        d.cmd_copy_image_to_buffer(
                            cmd,
                            s.plane.image.image,
                            GENERAL,
                            self.after.handle,
                            &[region],
                        );
                        offset += s.expected.len() as u64;
                    }
                    for t in &self.targets {
                        d.cmd_copy_image_to_buffer(
                            cmd,
                            t.image.image,
                            GENERAL,
                            self.after.handle,
                            &t.regions,
                        );
                    }
                    d.cmd_copy_buffer(
                        cmd,
                        self.work.handle,
                        self.after.handle,
                        &[vk::BufferCopy::default()
                            .dst_offset(FRAME as u64)
                            .size(MARKS as u64)],
                    );
                }
            }
            Ok(())
        })?;
        let mut times = [0u64; 2];
        let gpu = &self.q.gpu;
        unsafe {
            gpu.device.get_query_pool_results(
                self.timestamps,
                0,
                &mut times,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        }?;
        let mask = u64::MAX >> (64 - gpu.timestamp_bits);
        Ok(
            (times[1].wrapping_sub(times[0]) & mask) as f64
                * f64::from(gpu.timestamp_period)
                * 1e-6,
        )
    }

    fn inspect(&self, mode: Mode) -> Result<([u64; 2], Vec<u8>)> {
        self.run(mode, true)?;
        let mut counts = [[0u64; 2]];
        let ptr = self.after.coherent_address().context("coherent readback")?;
        unsafe {
            self.q.gpu.device.get_query_pool_results(
                self.stats,
                0,
                &mut counts,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )?;
            let data =
                std::slice::from_raw_parts(ptr.as_ptr().cast::<u8>(), self.after.size as usize);
            Ok((counts[0], data.to_vec()))
        }
    }
}

fn different(a: &[u8], b: &[u8]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

fn marks(a: &[u8], b: &[u8]) -> (u32, u32) {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold((0, 0), |(lost, added), (&x, &y)| {
        (lost + (x & !y).count_ones(), added + (y & !x).count_ones())
    })
}

fn compare(
    label: &str,
    a: &[u8],
    b: &[u8],
    storage: &[StoragePlane],
    captured: bool,
) -> Result<bool> {
    let mut total = 0;
    let mut plane = |name: &str, x: &[u8], y: &[u8]| {
        let n = different(x, y);
        println!("{label} {name} different_bytes={n}");
        total += n;
    };
    ensure!(
        b.len() >= FRAME + MARKS && a.len() == if captured { FRAME } else { b.len() },
        "plane size mismatch"
    );
    for i in 0..6 {
        let r = i * DEPTH..(i + 1) * DEPTH;
        plane(&format!("colour{i}"), &a[r.clone()], &b[r]);
    }
    plane("depth", &a[COLOR..COLOR + DEPTH], &b[COLOR..COLOR + DEPTH]);
    plane(
        "stencil",
        &a[COLOR + DEPTH..FRAME],
        &b[COLOR + DEPTH..FRAME],
    );
    if !captured {
        let (x, y) = (&a[FRAME..FRAME + MARKS], &b[FRAME..FRAME + MARKS]);
        plane("usage", x, y);
        let (lost, added) = marks(x, y);
        println!("{label} lost_marks={lost} added_marks={added}");
    }
    let mut at = FRAME + MARKS;
    for s in storage {
        let end = at + s.expected.len();
        let expected = if captured {
            &s.expected[..]
        } else {
            &a[at..end]
        };
        plane(&format!("storage[{}]", s.slot), expected, &b[at..end]);
        at = end;
    }
    ensure!(at == b.len(), "unaccounted readback bytes");
    Ok(total == 0)
}

fn summary(mut s: Vec<f64>) -> [f64; 3] {
    assert_eq!(s.len(), 30);
    s.sort_by(f64::total_cmp);
    [s[0], (s[14] + s[15]) / 2., s[29]]
}

#[test]
fn tiny_cpu_differences() {
    assert_eq!(marks(&[0b1111, 128], &[0b1100, 129]), (2, 1));
    assert_eq!(different(&[0b1111, 128], &[0b1100, 129]), 2);
    assert_eq!(marks(&[255], &[0]), (8, 0));
    assert_eq!(
        summary((1..=30).rev().map(f64::from).collect()),
        [1., 15.5, 30.]
    );
}

#[test]
#[ignore = "requires one complete indexed G-buffer snapshot and the RX 580"]
fn tiny_triangles_real_draw() -> Result<()> {
    let path = std::env::var_os("OLDWOLF_TINY_DRAW")
        .context("set OLDWOLF_TINY_DRAW to the complete draw directory (tiny.md)")?;
    let dir = Path::new(&path);
    let draw = Draw::load(dir)?;
    let gpu = crate::spirv::with_v2(true, Gpu::open)?;
    ensure!(
        gpu.index_uint8
            && gpu.timestamp_bits > 0
            && gpu.properties.limits.standard_sample_locations != 0
            && gpu.properties.limits.sub_pixel_precision_bits >= 8
            && draw.capture.groups <= gpu.properties.limits.max_draw_indirect_count,
        "need byte indices, timestamps, standard sample locations, 8 subpixel bits and multi-draw"
    );
    let pool = unsafe {
        gpu.device.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family),
            None,
        )
    }?;
    let q = Queue { gpu, pool };
    let test = Trial::new(&q, dir, &draw)?;
    let [outside, no_sample, culled] = test.prepare()?;
    let left = draw
        .triangles
        .checked_sub(u64::from(outside) + u64::from(no_sample) + u64::from(culled))
        .context("invalid reason counts")?;
    println!(
        "triangles in={} culled_face={culled} cull_mode={} outside={outside} no_sample={no_sample} left={left}",
        draw.triangles, draw.state[0]
    );
    let modes = [Mode::Original, Mode::Prepared, Mode::EachTime];
    let (base, reference) = test.inspect(modes[0])?;
    println!("Original triangles={} vs={}", base[0], base[1]);
    ensure!(
        base[0] == draw.triangles && base[1] > 0,
        "empty or incorrect baseline"
    );
    ensure!(
        draw.initial[..COLOR] != reference[..COLOR]
            && draw.initial[COLOR..COLOR + DEPTH] != reference[COLOR..COLOR + DEPTH],
        "inconclusive draw: colour and depth must both change"
    );
    let storage = &test.bindings.storage;
    let mut equal = compare(
        "capture/A",
        &read(dir, "after.bin")?,
        &reference,
        storage,
        true,
    )?;
    let set = reference[FRAME..FRAME + MARKS]
        .iter()
        .map(|x| x.count_ones())
        .sum::<u32>();
    println!("Original marks={set}");
    for mode in [Mode::Prepared, Mode::EachTime] {
        let (counts, data) = test.inspect(mode)?;
        println!("{mode:?} triangles={} vs={}", counts[0], counts[1]);
        equal &= compare(&format!("A/{mode:?}"), &reference, &data, storage, false)?;
        if counts[0] != left {
            println!(
                "STOP: {mode:?} expected {left} triangles, got {}",
                counts[0]
            );
            equal = false;
        }
    }
    // Counter queries are never active in the timed runs. Rotate A/B/C.
    let mut samples: [Vec<f64>; 3] = Default::default();
    for round in 0..36 {
        for j in 0..3 {
            let i = (round + j) % 3;
            let ms = test.run(modes[i], false)?;
            if round >= 6 {
                samples[i].push(ms);
            }
        }
    }
    let stats = samples.map(summary);
    for (mode, [min, median, max]) in modes.into_iter().zip(stats) {
        println!("{mode:?} ms n=30 median={median:.6} min={min:.6} max={max:.6}");
    }
    ensure!(
        equal,
        "STOP: different bytes, usage marks or triangle counts. Timings are diagnostic only"
    );
    let [a, b, c] = stats.map(|s| s[1]);
    ensure!(a > 0. && b > 0. && c > 0., "invalid timestamps");
    let saved = a - b;
    let cost = c - b;
    println!(
        "median ms original={a:.6} prepared={b:.6} each_time={c:.6} saved={saved:.6} ({:.2}%) filter_delta={cost:.6}",
        100. * saved / a
    );
    if saved < 0.25 * a || cost > 0.5 * saved {
        println!("STOP: failed draw saving or filter budget");
    } else if cost < 0. {
        println!("INCONCLUSIVE: negative filter delta, repeat before deciding");
    } else {
        println!("PASS: timing thresholds and bit comparison for this capture only");
    }
    Ok(())
}
