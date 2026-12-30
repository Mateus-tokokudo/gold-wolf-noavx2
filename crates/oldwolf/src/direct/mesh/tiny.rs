//! One captured indexed G-buffer draw. See tiny.md for the input contract.
//! No fallback to fake inputs, previously transformed vertices or a stand-in PS.
use super::{CapturedBufferKind, MeshInputCapture, bindless};
use crate::{
    direct::mesh::replay,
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

struct Draw {
    capture: MeshInputCapture,
    state: Vec<u32>,
    vs: Vec<u32>,
    ps: Vec<u32>,
    cs: Vec<u32>,
    initial: Vec<u8>,
    work: Vec<u8>,
    indices: usize,
    filtered: usize,
    triangles: u64,
}

impl Draw {
    fn load(dir: &Path) -> Result<Self> {
        let capture = MeshInputCapture::decode(&read(dir, "0a2ea81ca59d6510.owmc")?)?;
        ensure!(
            capture.shader_hash == "0a2ea81ca59d6510"
                && (1..=65535).contains(&capture.groups)
                && !capture.buffers.is_empty(),
            "need a real indexed 0a2ea81c draw"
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
        let mut triangles = 0;
        for (g, c) in words(&commands)?.chunks_exact(5).enumerate() {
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
            triangles += n as u64 / 3;
        }
        ensure!(
            triangles >= 1024,
            "need a heavy draw, got {triangles} triangles"
        );
        let indices = HEADER + commands.len();
        let filtered = indices + source.len();
        let output = filtered + commands.len();
        let size = output + 384 * capture.groups as usize;
        ensure!(size <= 128 << 20, "workspace exceeds 128 MiB");
        let mut work = vec![0; size];
        let offsets = [HEADER, indices, filtered, output].map(|x| (x / 4) as u32);
        work[MARKS..MARKS + 16].copy_from_slice(&bytes(&offsets));
        work[MARKS + 16..MARKS + 28].copy_from_slice(&bytes(&state[..3]));
        work[HEADER..indices].copy_from_slice(&commands);
        work[indices..filtered].copy_from_slice(&source);
        let vs = words(&read(dir, "vs.spv")?)?;
        let ps = words(&read(dir, "19acd330dacc8f32.spv")?)?;
        let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/direct/mesh/tiny_slice.py");
        let out = std::process::Command::new("py")
            .arg("-3")
            .arg(script)
            .arg(dir.join("vs.spv"))
            .output()?;
        ensure!(
            out.status.success(),
            "position slice: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let cs = words(&out.stdout)?;
        Ok(Self {
            capture,
            state,
            vs,
            ps,
            cs,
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
        let kind = if array {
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
            let [slot, dxgi, width, height, levels, layers, array]: [u32; 7] = row.try_into()?;
            ensure!(
                slot < slots
                    && width > 0
                    && height > 0
                    && levels > 0
                    && levels <= 16
                    && layers > 0
                    && (array == 1 || (array == 0 && layers == 1)),
                "bad texture shape"
            );
            let extent = vk::Extent3D {
                width,
                height,
                depth: 1,
            };
            let img = Image::new(gpu, dxgi, vk::ImageType::TYPE_2D, extent, levels, layers, 0)?;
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
            let plane = Plane::new(q, img, array != 0, regions)?;
            q.run(|_, cmd| plane.restore(cmd, &staging))?;
            let image = [vk::DescriptorImageInfo::default()
                .image_view(plane.view)
                .image_layout(GENERAL)];
            unsafe {
                d.update_descriptor_sets(
                    &[write(set, 1, slot, T::SAMPLED_IMAGE).image_info(&image)],
                    &[],
                )
            };
            result.textures.push(plane);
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
    graphics: vk::Pipeline,
}

impl Drop for Trial<'_> {
    fn drop(&mut self) {
        let d = &self.q.gpu.device;
        unsafe {
            d.destroy_pipeline(self.filter, None);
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
        let after = Buffer::new(gpu, (FRAME + MARKS) as u64, Placement::Mapped)?;
        let bindings = Bindings::new(q, dir, draw, &work)?;
        let targets = targets(q)?;
        let graphics = graphics(&bindings, draw, &targets)?;
        let filter = replay::create_pipeline(
            gpu,
            bindings.plain,
            vk::PipelineCache::null(),
            &draw.cs,
            c"main",
            vk::PipelineCreateFlags::empty(),
        )?;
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
            graphics,
        })
    }

    fn dispatch(&self, d: &ash::Device, cmd: vk::CommandBuffer) {
        unsafe {
            d.cmd_bind_pipeline(cmd, COMPUTE, self.filter);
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
    fn prepare(&self) -> Result<()> {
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
            self.dispatch(d, cmd);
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
            unsafe { d.cmd_copy_buffer(cmd, self.work.handle, self.saved.handle, &[region]) };
            Ok(())
        })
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
                    self.dispatch(d, cmd);
                    sync(
                        d,
                        cmd,
                        S::COMPUTE_SHADER,
                        A::SHADER_WRITE,
                        S::INDEX_INPUT | S::DRAW_INDIRECT | S::FRAGMENT_SHADER,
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
            let data = std::slice::from_raw_parts(ptr.as_ptr().cast::<u8>(), FRAME + MARKS);
            Ok((counts[0], data.to_vec()))
        }
    }
}

fn compare(a: &[u8], b: &[u8]) -> Result<()> {
    ensure!(a.len() == b.len(), "different capture sizes");
    for (plane, range) in [
        ("colour", 0..COLOR),
        ("depth", COLOR..COLOR + DEPTH),
        ("stencil", COLOR + DEPTH..FRAME),
        ("usage", FRAME..a.len()),
    ] {
        if let Some(i) = range.clone().find(|&i| a[i] != b[i]) {
            anyhow::bail!(
                "STOP {plane} byte {}: {:02x} != {:02x}",
                i - range.start,
                a[i],
                b[i]
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires one complete indexed 0a2ea81c G-buffer snapshot and the RX 580"]
fn tiny_triangles_real_draw() -> Result<()> {
    let path = std::env::var_os("OLDWOLF_TINY_DRAW")
        .context("set OLDWOLF_TINY_DRAW to the complete draw directory (tiny.md)")?;
    let dir = Path::new(&path);
    let mut draw = Draw::load(dir)?;
    let gpu = crate::spirv::with_v2(true, Gpu::open)?;
    ensure!(
        gpu.index_uint8
            && gpu.timestamp_bits > 0
            && gpu.properties.limits.standard_sample_locations != 0
            && gpu.properties.limits.sub_pixel_precision_bits >= 8
            && draw.capture.groups <= gpu.properties.limits.max_draw_indirect_count,
        "need byte indices, timestamps, standard sample locations, 8 subpixel bits and multi-draw"
    );
    gpu.buffer_views.bound(&mut draw.vs);
    gpu.buffer_views.bound(&mut draw.ps);
    let pool = unsafe {
        gpu.device.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family),
            None,
        )
    }?;
    let q = Queue { gpu, pool };
    let test = Trial::new(&q, dir, &draw)?;
    test.prepare()?;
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
    if dir.join("after.bin").exists() {
        compare(&read(dir, "after.bin")?, &reference[..FRAME])?;
    }
    let mut prepared = None;
    for mode in [Mode::Prepared, Mode::EachTime] {
        let (counts, data) = test.inspect(mode)?;
        println!("{mode:?} triangles={} vs={}", counts[0], counts[1]);
        compare(&reference, &data)?;
        ensure!(
            counts[0] <= base[0] && *prepared.get_or_insert(counts[0]) == counts[0],
            "inconsistent filter"
        );
        println!("{mode:?} colour/depth/stencil/usage identical");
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
    let [a, b, c] = samples.map(|mut s| {
        s.sort_by(f64::total_cmp);
        (s[14] + s[15]) / 2.
    });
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
