//! Offline parser and RX 580 raster runner for captured `OWMESH1` terrain exports.
//! Uses the exact `Replay::vertex_shader` SPIR-V and `vkCmdDrawIndexedIndirect`
//! path used by live native mesh replay without launching the title.

use std::{path::Path, sync::Arc};

use anyhow::{Context, Result, ensure};
use ash::vk;

use crate::{
    gpu::Gpu,
    image::Image,
    memory::{Buffer, Placement},
    spirv::{
        lower::mesh::{DRAW_BYTES, HEADER_BYTES, Replay},
        words::{Module, Type, glsl, op},
    },
};

const MAGIC: &[u8; 8] = b"OWMESH1\0";
const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;

#[allow(dead_code)]
pub(crate) struct OwMesh {
    pub batch: u64,
    pub sequence: u64,
    pub lane: u64,
    pub groups: u32,
    pub replay: Replay,
    pub indirect_args: Option<[u32; 3]>,
    pub commands: Vec<u8>,
    pub vertices: Vec<u8>,
    pub indices: Vec<u8>,
}

fn read_u32(bytes: &[u8], off: usize) -> Result<u32> {
    let slice = bytes.get(off..off + 4).context("unexpected EOF reading u32")?;
    Ok(u32::from_le_bytes(slice.try_into()?))
}

fn read_u64(bytes: &[u8], off: usize) -> Result<u64> {
    let slice = bytes.get(off..off + 8).context("unexpected EOF reading u64")?;
    Ok(u64::from_le_bytes(slice.try_into()?))
}

pub(crate) fn parse_owmesh(bytes: &[u8]) -> Result<OwMesh> {
    ensure!(bytes.len() >= 52, "OWMESH1 file shorter than 52-byte header");
    ensure!(&bytes[..8] == MAGIC, "invalid OWMESH1 magic");
    let batch = read_u64(bytes, 8)?;
    let sequence = read_u64(bytes, 16)?;
    let lane = read_u64(bytes, 24)?;
    let groups = read_u32(bytes, 32)?;
    let vertices = read_u32(bytes, 36)?;
    let primitives = read_u32(bytes, 40)?;
    let vertex_bytes = read_u32(bytes, 44)?;
    let indirect = read_u32(bytes, 48)?;
    ensure!(groups > 0, "OWMESH1 contains 0 workgroups");
    ensure!(vertices > 0 && primitives > 0 && vertex_bytes >= 16, "invalid OWMESH1 replay shape");

    let mut off = 52usize;
    let indirect_args = if indirect != 0 {
        let args = [read_u32(bytes, off)?, read_u32(bytes, off + 4)?, read_u32(bytes, off + 8)?];
        off += 12;
        Some(args)
    } else {
        None
    };

    let cmd_bytes = usize::try_from(u64::from(groups) * u64::from(DRAW_BYTES))?;
    let vtx_per_group = u64::from(vertices + 1) * u64::from(vertex_bytes);
    let vtx_bytes = usize::try_from(u64::from(groups) * vtx_per_group)?;
    let idx_per_group = u64::from(primitives) * 12;
    let idx_bytes = usize::try_from(u64::from(groups) * idx_per_group)?;
    let expected = off + cmd_bytes + vtx_bytes + idx_bytes;
    ensure!(
        bytes.len() == expected,
        "OWMESH1 payload size mismatch: got {} bytes, expected {expected}",
        bytes.len(),
    );

    let commands = bytes[off..off + cmd_bytes].to_vec();
    let vtx_slice = bytes[off + cmd_bytes..off + cmd_bytes + vtx_bytes].to_vec();
    let idx_slice = bytes[off + cmd_bytes + vtx_bytes..expected].to_vec();

    let total_indices = (idx_bytes / 4) as u64;
    let mut active_draws = 0u32;
    for chunk in commands.chunks_exact(DRAW_BYTES as usize) {
        let count = u32::from_le_bytes(chunk[0..4].try_into()?);
        let instances = u32::from_le_bytes(chunk[4..8].try_into()?);
        let first = u32::from_le_bytes(chunk[8..12].try_into()?);
        if count != 0 {
            ensure!(
                u64::from(first) + u64::from(count) <= total_indices,
                "OWMESH1 draw exceeds index buffer (first={first} count={count} total={total_indices})",
            );
            if instances != 0 {
                active_draws += 1;
            }
        }
    }
    ensure!(active_draws > 0, "OWMESH1 has no active indexed draws");

    Ok(OwMesh {
        batch,
        sequence,
        lane,
        groups,
        replay: Replay { vertices, primitives, vertex_bytes },
        indirect_args,
        commands,
        vertices: vtx_slice,
        indices: idx_slice,
    })
}

/// Minimal SPIR-V 1.3 fragment shader shading terrain triangles from screen-space
/// depth derivatives (`dFdx`/`dFdy` of `gl_FragCoord.z`) + screen coordinates so
/// every triangle face and potential 8x8 tile artifact is immediately visible.
fn diagnostic_fragment_shader() -> Vec<u32> {
    const INPUT: u32 = 1;
    const OUTPUT: u32 = 3;
    const BUILT_IN: u32 = 11;
    const LOCATION: u32 = 30;
    let mut m = Module::new();
    m.capability(1); // Shader
    let f = m.f32();
    let f4 = m.vec(f, 4);
    let in_ptr = m.ty(Type::Pointer(INPUT, f4));
    let out_ptr = m.ty(Type::Pointer(OUTPUT, f4));
    let frag_coord = m.variable(in_ptr, INPUT);
    m.decorate(frag_coord, &[BUILT_IN, 15]); // FragCoord
    let color_out = m.variable(out_ptr, OUTPUT);
    m.decorate(color_out, &[LOCATION, 0]);

    let void = m.ty(Type::Void);
    let fn_ty = m.ty(Type::Function(void));
    let func = m.id();
    m.emit(op::FUNCTION, &[void, func, 0, fn_ty]);
    let entry = m.id();
    m.label(entry);

    let fc = m.value(op::LOAD, f4, &[frag_coord]);
    let fx = m.value(op::COMPOSITE_EXTRACT, f, &[fc, 0]);
    let fy = m.value(op::COMPOSITE_EXTRACT, f, &[fc, 1]);
    let fz = m.value(op::COMPOSITE_EXTRACT, f, &[fc, 2]);
    let dx = m.value(op::DPDX, f, &[fz]);
    let dy = m.value(op::DPDY, f, &[fz]);
    let adx = m.ext(f, glsl::FABS, &[dx]);
    let ady = m.ext(f, glsl::FABS, &[dy]);
    let slope = m.value(op::F_ADD, f, &[adx, ady]);

    let zero = m.const_f32(0.0);
    let one = m.const_f32(1.0);
    let scale_s = m.const_f32(120000.0);
    let scale_z = m.const_f32(1000.0);
    let inv_w = m.const_f32(1.0 / WIDTH as f32);
    let inv_h = m.const_f32(1.0 / HEIGHT as f32);
    let base_g = m.const_f32(0.35);
    let half = m.const_f32(0.5);

    let s = m.value(op::F_MUL, f, &[slope, scale_s]);
    let s = m.ext(f, glsl::FCLAMP, &[s, zero, one]);
    let z = m.value(op::F_MUL, f, &[fz, scale_z]);
    let z = m.ext(f, glsl::FCLAMP, &[z, zero, one]);
    let u = m.value(op::F_MUL, f, &[fx, inv_w]);
    let v = m.value(op::F_MUL, f, &[fy, inv_h]);

    let uh = m.value(op::F_MUL, f, &[u, half]);
    let zh = m.value(op::F_MUL, f, &[z, half]);
    let vh = m.value(op::F_MUL, f, &[v, half]);
    let sh = m.value(op::F_MUL, f, &[s, half]);
    let r = m.value(op::F_ADD, f, &[s, uh]);
    let r = m.ext(f, glsl::FCLAMP, &[r, zero, one]);
    let g = m.value(op::F_ADD, f, &[base_g, zh]);
    let g = m.ext(f, glsl::FCLAMP, &[g, zero, one]);
    let b = m.value(op::F_ADD, f, &[vh, sh]);
    let b = m.ext(f, glsl::FCLAMP, &[b, zero, one]);

    let rgba = m.value(op::COMPOSITE_CONSTRUCT, f4, &[r, g, b, one]);
    m.emit(op::STORE, &[color_out, rgba]);
    m.emit(op::RETURN, &[]);
    m.emit(op::FUNCTION_END, &[]);
    m.entry_point(4, func, "main", &[frag_coord, color_out]); // Fragment
    m.execution_mode(func, &[7]); // OriginUpperLeft
    m.finish(1, 1) // Simple GLSL450
}

#[allow(dead_code)]
pub(crate) struct RenderSummary {
    pub width: u32,
    pub height: u32,
    pub shaded_pixels: usize,
    pub zero_alpha_pixels: usize,
    pub bbox: Option<(u32, u32, u32, u32)>,
    pub phase_8x8_min_max: (usize, usize),
}

pub(crate) fn run(path: &Path, out_bmp: Option<&Path>, present: bool) -> Result<RenderSummary> {
    let raw = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let mesh = parse_owmesh(&raw)?;
    println!(
        "oldwolf probe-owmesh | file={} batch={} seq={} groups={} replay={}x{}x{} indirect={:?}",
        path.display(),
        mesh.batch,
        mesh.sequence,
        mesh.groups,
        mesh.replay.vertices,
        mesh.replay.primitives,
        mesh.replay.vertex_bytes,
        mesh.indirect_args,
    );

    let gpu = Gpu::open()?;
    let d = &gpu.device;

    // Upload captured buffers + 48-byte ReplayHeader (offset +16 = vertices GPU VA).
    let header_buf = Buffer::new(&gpu, u64::from(HEADER_BYTES), Placement::Mapped)?;
    let cmd_buf = Buffer::with_usage(
        &gpu,
        mesh.commands.len() as u64,
        Placement::Mapped,
        vk::BufferUsageFlags::INDIRECT_BUFFER,
    )?;
    let vtx_buf = Buffer::new(&gpu, mesh.vertices.len() as u64, Placement::Mapped)?;
    let idx_buf = Buffer::with_usage(
        &gpu,
        mesh.indices.len() as u64,
        Placement::Mapped,
        vk::BufferUsageFlags::INDEX_BUFFER,
    )?;
    let readback = Buffer::new(&gpu, u64::from(WIDTH) * u64::from(HEIGHT) * 4, Placement::Mapped)?;

    unsafe {
        let hptr = header_buf.coherent_address().context("header not coherent")?.as_ptr().cast::<u8>();
        std::ptr::write_bytes(hptr, 0, HEADER_BYTES as usize);
        std::ptr::copy_nonoverlapping(mesh.groups.to_le_bytes().as_ptr(), hptr, 4);
        std::ptr::copy_nonoverlapping(vtx_buf.address.to_le_bytes().as_ptr(), hptr.add(16), 8);
        std::ptr::copy_nonoverlapping(idx_buf.address.to_le_bytes().as_ptr(), hptr.add(24), 8);
        std::ptr::copy_nonoverlapping(cmd_buf.address.to_le_bytes().as_ptr(), hptr.add(32), 8);

        std::ptr::copy_nonoverlapping(
            mesh.commands.as_ptr(),
            cmd_buf.coherent_address().unwrap().as_ptr().cast::<u8>(),
            mesh.commands.len(),
        );
        std::ptr::copy_nonoverlapping(
            mesh.vertices.as_ptr(),
            vtx_buf.coherent_address().unwrap().as_ptr().cast::<u8>(),
            mesh.vertices.len(),
        );
        std::ptr::copy_nonoverlapping(
            mesh.indices.as_ptr(),
            idx_buf.coherent_address().unwrap().as_ptr().cast::<u8>(),
            mesh.indices.len(),
        );
    }

    // Create 1920x1080 R8G8B8A8_UNORM color + D32_SFLOAT depth targets via Gold Wolf's Image.
    let color = Image::new(
        &gpu,
        28, // R8G8B8A8_UNORM
        vk::ImageType::TYPE_2D,
        vk::Extent3D { width: WIDTH, height: HEIGHT, depth: 1 },
        1,
        1,
        1, // render target
    )?;
    let depth = Image::new(
        &gpu,
        40, // D32_SFLOAT
        vk::ImageType::TYPE_2D,
        vk::Extent3D { width: WIDTH, height: HEIGHT, depth: 1 },
        1,
        1,
        2, // depth target
    )?;
    let color_view = unsafe {
        d.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(color.image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                }),
            None,
        )
    }?;
    let depth_view = unsafe {
        d.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(depth.image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk::Format::D32_SFLOAT)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::DEPTH,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                }),
            None,
        )
    }?;

    // Exact production `Replay::vertex_shader` (position only; fragment reads FragCoord).
    let vs_words = mesh.replay.vertex_shader(&[]);
    let ps_words = diagnostic_fragment_shader();
    let vs_mod = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vs_words), None) }?;
    let ps_mod = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&ps_words), None) }?;

    let push_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::VERTEX)
        .offset(0)
        .size(8)];
    let layout = unsafe {
        d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push_ranges), None)
    }?;

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vs_mod)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(ps_mod)
            .name(c"main"),
    ];
    let vi = vk::PipelineVertexInputStateCreateInfo::default();
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport = vk::Viewport {
        x: 0.0,
        y: HEIGHT as f32,
        width: WIDTH as f32,
        height: -(HEIGHT as f32),
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let scissor = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D { width: WIDTH, height: HEIGHT },
    };
    let vp_state = vk::PipelineViewportStateCreateInfo::default()
        .viewports(std::slice::from_ref(&viewport))
        .scissors(std::slice::from_ref(&scissor));
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::CLOCKWISE)
        .line_width(1.0);
    let ms = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let ds = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::GREATER_OR_EQUAL); // Reverse-Z
    let blend_att = vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA);
    let blend = vk::PipelineColorBlendStateCreateInfo::default()
        .attachments(std::slice::from_ref(&blend_att));
    let color_formats = [vk::Format::R8G8B8A8_UNORM];
    let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&color_formats)
        .depth_attachment_format(vk::Format::D32_SFLOAT);
    let pipe_info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vi)
        .input_assembly_state(&ia)
        .viewport_state(&vp_state)
        .rasterization_state(&raster)
        .multisample_state(&ms)
        .depth_stencil_state(&ds)
        .color_blend_state(&blend)
        .layout(layout)
        .push_next(&mut rendering_info);
    let pipeline = unsafe { d.create_graphics_pipelines(vk::PipelineCache::null(), &[pipe_info], None) }
        .map_err(|(_, e)| e)
        .context("create owmesh raster pipeline")?[0];

    let pool = unsafe {
        d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)
    }?;
    let cmd = unsafe {
        d.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        )
    }?[0];
    let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }?;

    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    unsafe {
        d.begin_command_buffer(
            cmd,
            &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;
        let img_barriers = [
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(S::TOP_OF_PIPE)
                .dst_stage_mask(S::COLOR_ATTACHMENT_OUTPUT)
                .dst_access_mask(A::COLOR_ATTACHMENT_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(color.image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                }),
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(S::TOP_OF_PIPE)
                .dst_stage_mask(S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS)
                .dst_access_mask(A::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(depth.image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::DEPTH,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                }),
        ];
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&img_barriers));

        let clear_color = vk::ClearValue {
            color: vk::ClearColorValue { float32: [16.0 / 255.0, 24.0 / 255.0, 40.0 / 255.0, 1.0] },
        };
        let clear_depth = vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 },
        };
        let color_att = vk::RenderingAttachmentInfo::default()
            .image_view(color_view)
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(clear_color);
        let depth_att = vk::RenderingAttachmentInfo::default()
            .image_view(depth_view)
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(clear_depth);
        let begin_info = vk::RenderingInfo::default()
            .render_area(scissor)
            .layer_count(1)
            .color_attachments(std::slice::from_ref(&color_att))
            .depth_attachment(&depth_att);
        d.cmd_begin_rendering(cmd, &begin_info);
        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
        d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::VERTEX, 0, &header_buf.address.to_le_bytes());
        d.cmd_bind_index_buffer(cmd, idx_buf.handle, 0, vk::IndexType::UINT32);
        d.cmd_draw_indexed_indirect(cmd, cmd_buf.handle, 0, mesh.groups, DRAW_BYTES);
        d.cmd_end_rendering(cmd);

        let to_copy = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(S::COLOR_ATTACHMENT_OUTPUT)
            .src_access_mask(A::COLOR_ATTACHMENT_WRITE)
            .dst_stage_mask(S::COPY)
            .dst_access_mask(A::TRANSFER_READ)
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .image(color.image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })];
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_copy));

        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D { width: WIDTH, height: HEIGHT, depth: 1 });
        d.cmd_copy_image_to_buffer(cmd, color.image, vk::ImageLayout::GENERAL, readback.handle, &[region]);

        let to_host = [vk::MemoryBarrier2::default()
            .src_stage_mask(S::COPY)
            .src_access_mask(A::TRANSFER_WRITE)
            .dst_stage_mask(S::HOST)
            .dst_access_mask(A::HOST_READ)];
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&to_host));
        d.end_command_buffer(cmd)?;

        let cmds = [cmd];
        d.queue_submit(gpu.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], fence)?;
        d.wait_for_fences(&[fence], true, u64::MAX)?;
    }

    let pixels = unsafe {
        std::slice::from_raw_parts(
            readback.coherent_address().unwrap().as_ptr().cast::<u8>(),
            (WIDTH * HEIGHT * 4) as usize,
        )
    };
    let bg = [16u8, 24, 40, 255];
    let mut shaded = 0usize;
    let mut zero_alpha = 0usize;
    let mut min_x = WIDTH;
    let mut max_x = 0u32;
    let mut min_y = HEIGHT;
    let mut max_y = 0u32;
    let mut phases = [0usize; 64];

    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let i = ((y * WIDTH + x) * 4) as usize;
            let px = [pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3]];
            if px[3] == 0 {
                zero_alpha += 1;
            }
            if px != bg {
                shaded += 1;
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
                let phase = (((y / 8) % 8) * 8 + ((x / 8) % 8)) as usize;
                phases[phase] += 1;
            }
        }
    }
    let bbox = (shaded > 0).then_some((min_x, min_y, max_x, max_y));
    let phase_min = phases.iter().copied().min().unwrap_or(0);
    let phase_max = phases.iter().copied().max().unwrap_or(0);
    println!(
        "oldwolf probe-owmesh result | {}x{} shaded_pixels={shaded} zero_alpha={zero_alpha} bbox={bbox:?} phase_8x8_min_max=({phase_min}, {phase_max})",
        WIDTH, HEIGHT,
    );

    if let Some(bmp_path) = out_bmp {
        let full_bmp = crate::wsi::frame_capture::encode_bmp_24_from_rgba8(WIDTH, HEIGHT, pixels);
        std::fs::write(bmp_path, &full_bmp)?;
        println!("oldwolf probe-owmesh wrote full BMP | {}", bmp_path.display());

        if let Some((x0, y0, x1, y1)) = bbox {
            let pad = 24u32;
            let cx0 = x0.saturating_sub(pad);
            let cy0 = y0.saturating_sub(pad);
            let cx1 = (x1 + pad).min(WIDTH - 1);
            let cy1 = (y1 + pad).min(HEIGHT - 1);
            let cw = cx1 - cx0 + 1;
            let ch = cy1 - cy0 + 1;
            let mut crop = Vec::with_capacity((cw * ch * 4) as usize);
            for y in cy0..=cy1 {
                let row_start = ((y * WIDTH + cx0) * 4) as usize;
                crop.extend_from_slice(&pixels[row_start..row_start + (cw * 4) as usize]);
            }
            let crop_path = bmp_path.with_file_name(format!(
                "{}_crop.bmp",
                bmp_path.file_stem().and_then(|s| s.to_str()).unwrap_or("owmesh"),
            ));
            let crop_bmp = crate::wsi::frame_capture::encode_bmp_24_from_rgba8(cw, ch, &crop);
            std::fs::write(&crop_path, &crop_bmp)?;
            println!("oldwolf probe-owmesh wrote crop BMP ({cw}x{ch}) | {}", crop_path.display());
        }
    }

    if present {
        let window = crate::present_probe::Window::new_visible()?;
        let mut presenter = unsafe { crate::wsi::Presenter::new(gpu.clone(), window.0)? };
        println!("oldwolf probe-owmesh presenting | close the window to exit");
        let color_arc = Arc::new(color);
        window.show_until_closed(|| unsafe { presenter.blit(&color_arc, false) })?;
    }

    unsafe {
        d.destroy_fence(fence, None);
        d.destroy_command_pool(pool, None);
        d.destroy_pipeline(pipeline, None);
        d.destroy_pipeline_layout(layout, None);
        d.destroy_shader_module(ps_mod, None);
        d.destroy_shader_module(vs_mod, None);
        d.destroy_image_view(depth_view, None);
        d.destroy_image_view(color_view, None);
    }

    Ok(RenderSummary {
        width: WIDTH,
        height: HEIGHT,
        shaded_pixels: shaded,
        zero_alpha_pixels: zero_alpha,
        bbox,
        phase_8x8_min_max: (phase_min, phase_max),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_owmesh_rejects_bad_magic_and_truncation() {
        assert!(parse_owmesh(b"BADMAGIC").is_err());
        let mut hdr = vec![0u8; 52];
        hdr[..8].copy_from_slice(MAGIC);
        hdr[32..36].copy_from_slice(&1u32.to_le_bytes());
        hdr[36..40].copy_from_slice(&128u32.to_le_bytes());
        hdr[40..44].copy_from_slice(&128u32.to_le_bytes());
        hdr[44..48].copy_from_slice(&128u32.to_le_bytes());
        assert!(parse_owmesh(&hdr).is_err());
    }
}
