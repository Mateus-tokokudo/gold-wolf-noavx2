use anyhow::{Context, Result, ensure};
use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};

use crate::{
    gpu::Gpu,
    image::Image,
    memory::{Buffer, Placement},
};

const DECODE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_mesh_indices.spv"));
const DRAWS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_mesh_draws.spv"));
const VS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_mesh_probe.vs.spv"));
const PS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_mesh_probe.ps.spv"));
const WIDTH: u32 = 96;
const HEIGHT: u32 = 32;
const MESHLETS: u32 = 5;
const GROUPS: [u32; 6] = [2, 0, 1, 99, 3, 4];
const TRIANGLES: [&[[u8; 3]]; 4] = [
    &[[0, 2, 1], [0, 1, 2]],
    &[[0, 1, 99], [0, 0, 0], [0, 1, 2], [3, 4, 5], [6, 7, 8]],
    &[[0, 1, 2]],
    &[[127, 1, 2]],
];
const VERTICES: [u8; 4] = [3, 9, 3, 128];

fn source() -> Vec<u32> {
    // A nonzero arena-relative base and sparse triangle offsets. Meshlet 3
    // sets the high bit of the 17-bit triangle offset. Meshlet 4 runs past EOF.
    let mut data = vec![0; 66_100];
    data[0] = 32;
    for (id, (triangles, &vertices)) in TRIANGLES.iter().zip(&VERTICES).enumerate() {
        let first = [3, 127, 159, 65_539][id];
        let header = 4 * id + 3;
        data[header] =
            u32::from(vertices - 1) | ((triangles.len() as u32 - 1) << 7) | ((first >> 16) << 15);
        data[header + 1] = (first & 0xffff) << 16;
        for (i, &[a, b, c]) in triangles.iter().enumerate() {
            data[131 + first as usize + i] =
                u32::from(a) + 128 * u32::from(b) + 16_384 * u32::from(c) + (0x5a3 << 21);
        }
    }
    data[19] = 0x8000 | (127 << 7) | 127;
    data[20] = 0xffff_0000;
    data
}

#[derive(Default)]
struct Handles<'a> {
    device: Option<&'a ash::Device>,
    pool: vk::CommandPool,
    fence: vk::Fence,
    queries: vk::QueryPool,
    layout: vk::PipelineLayout,
    compute: [vk::Pipeline; 2],
    graphics: vk::Pipeline,
    views: [vk::ImageView; 2],
    modules: [vk::ShaderModule; 4],
}

impl Drop for Handles<'_> {
    fn drop(&mut self) {
        let Some(d) = self.device else { return };
        unsafe {
            for p in self.compute.into_iter().chain([self.graphics]) {
                d.destroy_pipeline(p, None);
            }
            for view in self.views {
                d.destroy_image_view(view, None);
            }
            for module in self.modules {
                d.destroy_shader_module(module, None);
            }
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_query_pool(self.queries, None);
            d.destroy_fence(self.fence, None);
            d.destroy_command_pool(self.pool, None);
        }
    }
}

pub(super) fn run() -> Result<()> {
    let gpu = Gpu::open()?;
    ensure!(
        gpu.index_uint8 && gpu.indexed_indirect_count && gpu.geometry,
        "mesh probe needs uint8 indices, multiDrawIndirect, drawIndirectCount and fragment PrimitiveId"
    );
    let d = &gpu.device;
    let data = source();
    let mut upload = Buffer::new(&gpu, (data.len() * 4) as u64, Placement::Mapped)?;
    let mut selection = Buffer::with_usage(
        &gpu,
        32,
        Placement::Mapped,
        vk::BufferUsageFlags::INDIRECT_BUFFER,
    )?;
    let mut indices = Buffer::with_usage(
        &gpu,
        u64::from(MESHLETS * 384),
        Placement::Mapped,
        vk::BufferUsageFlags::INDEX_BUFFER,
    )?;
    let mut counts = Buffer::new(&gpu, u64::from(MESHLETS * 4), Placement::Mapped)?;
    let mut commands = Buffer::with_usage(
        &gpu,
        (20 * GROUPS.len()) as u64,
        Placement::Mapped,
        vk::BufferUsageFlags::INDIRECT_BUFFER,
    )?;
    let mut pixels = Buffer::new(&gpu, u64::from(WIDTH * HEIGHT * 4), Placement::Mapped)?;
    let extent = vk::Extent3D {
        width: WIDTH,
        height: HEIGHT,
        depth: 1,
    };
    let color = Image::new(&gpu, 42, vk::ImageType::TYPE_2D, extent, 1, 1, 1)?;
    let depth = Image::new(&gpu, 40, vk::ImageType::TYPE_2D, extent, 1, 1, 2)?;
    let mut h = Handles {
        device: Some(d),
        ..Default::default()
    };
    let stage = vk::ShaderStageFlags::COMPUTE;
    unsafe {
        upload.host_words().copy_from_slice(&data);
        selection.host_words()[..GROUPS.len()].copy_from_slice(&GROUPS);
        selection.host_words()[GROUPS.len()] = 7;
        indices.host_words().fill(0xcdcd_cdcd);
        let push = [vk::PushConstantRange::default().stage_flags(stage).size(48)];
        h.layout = d.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
            None,
        )?;
        for (dst, bytes) in h.modules.iter_mut().zip([DECODE, DRAWS, VS, PS]) {
            let words = ash::util::read_spv(&mut std::io::Cursor::new(bytes))?;
            *dst =
                d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?;
        }
        for (i, name) in [c"decode", c"draws"].into_iter().enumerate() {
            let ci = vk::ComputePipelineCreateInfo::default()
                .layout(h.layout)
                .stage(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(stage)
                        .module(h.modules[i])
                        .name(name),
                );
            h.compute[i] = d
                .create_compute_pipelines(vk::PipelineCache::null(), &[ci], None)
                .map_err(|(_, e)| e)?[0];
        }
        for (dst, image) in h.views.iter_mut().zip([&color, &depth]) {
            *dst = d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(image.format)
                    .subresource_range(image.range(image.aspect)),
                None,
            )?;
        }
        h.graphics = graphics_pipeline(d, &h, color.format, depth.format)?;
        h.pool = d.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family),
            None,
        )?;
        let cmd = d.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(h.pool)
                .command_buffer_count(1),
        )?[0];
        h.fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
        h.queries = d.create_query_pool(
            &vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(4),
            None,
        )?;
        d.begin_command_buffer(
            cmd,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;
        d.cmd_reset_query_pool(cmd, h.queries, 0, 4);
        let decode = push_constants(
            [upload.address, indices.address, counts.address, 0],
            &[upload.size as u32, MESHLETS],
        );
        d.cmd_write_timestamp2(cmd, S::TOP_OF_PIPE, h.queries, 0);
        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, h.compute[0]);
        d.cmd_push_constants(cmd, h.layout, stage, 0, &decode);
        d.cmd_dispatch(cmd, MESHLETS.div_ceil(2), 1, 1);
        d.cmd_write_timestamp2(cmd, S::COMPUTE_SHADER, h.queries, 1);
        memory_barrier(
            d,
            cmd,
            S::COMPUTE_SHADER,
            A::SHADER_STORAGE_WRITE,
            S::COMPUTE_SHADER,
            A::SHADER_STORAGE_READ,
        );
        let x_offset = (GROUPS.len() * 4) as u64;
        let draws = push_constants(
            [
                counts.address,
                selection.address,
                commands.address,
                selection.address + x_offset,
            ],
            &[GROUPS.len() as u32, MESHLETS, u32::MAX, GROUPS.len() as u32],
        );
        d.cmd_write_timestamp2(cmd, S::COMPUTE_SHADER, h.queries, 2);
        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, h.compute[1]);
        d.cmd_push_constants(cmd, h.layout, stage, 0, &draws);
        d.cmd_dispatch(cmd, (GROUPS.len() as u32).div_ceil(64), 1, 1);
        d.cmd_write_timestamp2(cmd, S::COMPUTE_SHADER, h.queries, 3);
        memory_barrier(
            d,
            cmd,
            S::COMPUTE_SHADER,
            A::SHADER_STORAGE_WRITE,
            S::DRAW_INDIRECT | S::INDEX_INPUT | S::HOST,
            A::INDIRECT_COMMAND_READ | A::INDEX_READ | A::HOST_READ,
        );
        let images = [
            color.barrier(S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_WRITE, false),
            depth.barrier(
                S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
                A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
                false,
            ),
        ];
        d.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&images),
        );
        let rt = [vk::RenderingAttachmentInfo::default()
            .image_view(h.views[0])
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue { uint32: [0; 4] },
            })];
        let ds = vk::RenderingAttachmentInfo::default()
            .image_view(h.views[1])
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::DONT_CARE)
            .clear_value(vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 1.0,
                    stencil: 0,
                },
            });
        d.cmd_begin_rendering(
            cmd,
            &vk::RenderingInfo::default()
                .render_area(render_area())
                .layer_count(1)
                .color_attachments(&rt)
                .depth_attachment(&ds),
        );
        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, h.graphics);
        d.cmd_bind_index_buffer(cmd, indices.handle, 0, vk::IndexType::UINT8_EXT);
        d.cmd_draw_indexed_indirect_count(
            cmd,
            commands.handle,
            0,
            selection.handle,
            x_offset,
            GROUPS.len() as u32,
            20,
        );
        d.cmd_end_rendering(cmd);
        memory_barrier(
            d,
            cmd,
            S::COLOR_ATTACHMENT_OUTPUT,
            A::COLOR_ATTACHMENT_WRITE,
            S::COPY,
            A::TRANSFER_READ,
        );
        let region = vk::BufferImageCopy::default()
            .image_extent(extent)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(color.aspect)
                    .layer_count(1),
            );
        d.cmd_copy_image_to_buffer(
            cmd,
            color.image,
            vk::ImageLayout::GENERAL,
            pixels.handle,
            &[region],
        );
        memory_barrier(d, cmd, S::COPY, A::TRANSFER_WRITE, S::HOST, A::HOST_READ);
        d.end_command_buffer(cmd)?;
        let command = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        d.queue_submit2(
            gpu.queue,
            &[vk::SubmitInfo2::default().command_buffer_infos(&command)],
            h.fence,
        )?;
        d.wait_for_fences(&[h.fence], true, u64::MAX)?;

        let mut ticks = [0u64; 4];
        d.get_query_pool_results(h.queries, 0, &mut ticks, vk::QueryResultFlags::TYPE_64)?;
        let elapsed_ms = |lo: usize, hi: usize| {
            let mask = u64::MAX >> (64 - gpu.timestamp_bits);
            (ticks[hi].wrapping_sub(ticks[lo]) & mask) as f64 * f64::from(gpu.timestamp_period)
                / 1e6
        };
        verify(&indices, &mut counts, &mut commands, &mut pixels)?;
        println!(
            "oldwolf mesh probe verified | meshlets={MESHLETS} groups={} decode-ms={:.4} commands-ms={:.4} center-primitives=[1, 2, 3]",
            GROUPS.len(),
            elapsed_ms(0, 1),
            elapsed_ms(2, 3)
        );
    }
    Ok(())
}

unsafe fn graphics_pipeline(
    d: &ash::Device,
    h: &Handles<'_>,
    color: vk::Format,
    depth: vk::Format,
) -> Result<vk::Pipeline> {
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(h.modules[2])
            .name(c"vertex"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(h.modules[3])
            .name(c"fragment"),
    ];
    let input = vk::PipelineVertexInputStateCreateInfo::default();
    let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport = [vk::Viewport::default()
        .width(WIDTH as f32)
        .height(HEIGHT as f32)
        .max_depth(1.0)];
    let scissor = [render_area()];
    let viewport = vk::PipelineViewportStateCreateInfo::default()
        .viewports(&viewport)
        .scissors(&scissor);
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .line_width(1.0)
        .cull_mode(vk::CullModeFlags::BACK)
        .front_face(vk::FrontFace::CLOCKWISE);
    let samples = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let ds = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::LESS);
    let blend = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::R)];
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend);
    let colors = [color];
    let mut formats = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&colors)
        .depth_attachment_format(depth);
    let ci = vk::GraphicsPipelineCreateInfo::default()
        .layout(h.layout)
        .stages(&stages)
        .vertex_input_state(&input)
        .input_assembly_state(&assembly)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .multisample_state(&samples)
        .depth_stencil_state(&ds)
        .color_blend_state(&blend)
        .push_next(&mut formats);
    Ok(
        unsafe { d.create_graphics_pipelines(vk::PipelineCache::null(), &[ci], None) }
            .map_err(|(_, e)| e)?[0],
    )
}

fn render_area() -> vk::Rect2D {
    vk::Rect2D::default().extent(vk::Extent2D {
        width: WIDTH,
        height: HEIGHT,
    })
}

fn push_constants(addresses: impl IntoIterator<Item = u64>, words: &[u32]) -> Vec<u8> {
    addresses
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .chain(words.iter().copied().flat_map(u32::to_le_bytes))
        .collect()
}

unsafe fn memory_barrier(
    d: &ash::Device,
    cmd: vk::CommandBuffer,
    src: S,
    write: A,
    dst: S,
    read: A,
) {
    let dependency = [vk::MemoryBarrier2::default()
        .src_stage_mask(src)
        .src_access_mask(write)
        .dst_stage_mask(dst)
        .dst_access_mask(read)];
    unsafe {
        d.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&dependency),
        )
    };
}

unsafe fn verify(
    indices: &Buffer,
    counts: &mut Buffer,
    commands: &mut Buffer,
    pixels: &mut Buffer,
) -> Result<()> {
    let expected_counts = [2, 5, 1, 1, 0];
    unsafe {
        let observed_counts = counts.host_words();
        ensure!(
            observed_counts == expected_counts,
            "meshlet counts differ: {observed_counts:?}"
        );
        let cache = std::slice::from_raw_parts(
            indices
                .mapping()
                .context("index cache is unmapped")?
                .as_ptr()
                .cast::<u8>(),
            indices.size as usize,
        );
        for (id, (triangles, &vertices)) in TRIANGLES.iter().zip(&VERTICES).enumerate() {
            for (i, &corners) in triangles.iter().enumerate() {
                let expected = if corners.iter().all(|&v| v < vertices) {
                    corners
                } else {
                    [0; 3]
                };
                let at = id * 384 + i * 3;
                ensure!(
                    cache[at..at + 3] == expected,
                    "meshlet {id} triangle {i} has different corners"
                );
            }
        }
        ensure!(
            cache[4 * 384..].iter().all(|&b| b == 0xcd),
            "invalid source modified the index cache"
        );
        for (group, (&meshlet, command)) in GROUPS
            .iter()
            .zip(commands.host_words().chunks_exact(5))
            .enumerate()
        {
            let expected = expected_counts
                .get(meshlet as usize)
                .map_or([0, 0], |&n| [3 * n, 384 * meshlet]);
            ensure!(
                command == [expected[0], 1, expected[1], group as u32 * 128, 0],
                "indirect command {group} differs: {command:?}"
            );
        }
        let row = &pixels.host_words()[((HEIGHT / 2) * WIDTH) as usize..][..WIDTH as usize];
        let center = [row[16], row[48], row[80]];
        ensure!(
            center == [1, 2, 3],
            "indexed raster primitive IDs differ: {center:?}"
        );
    }
    Ok(())
}
