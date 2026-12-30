//! What one mesh draw that the title left empty costs the card, by what is
//! recorded for it. `cargo test ... empty_draw_costs -- --ignored --nocapture`

use super::*;
use ash::vk::{AccessFlags2 as A, PipelineStageFlags2 as S};

const VS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_empty_draw.vs.spv"));
const PS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_empty_draw.ps.spv"));
const DRAWS: u32 = 8192;

#[derive(Clone, Copy)]
struct Mode {
    name: &'static str,
    index: bool,
    /// Push constant dwords that change from draw to draw.
    push: u32,
    /// The count in system memory.
    far: bool,
    /// One command without a count.
    plain: bool,
}

#[test]
#[ignore = "GPU, timing"]
fn empty_draw_costs() -> Result<()> {
    let gpu = Gpu::open()?;
    let d = &gpu.device;
    let extent = vk::Extent3D { width: 1280, height: 720, depth: 1 };
    let color = crate::image::Image::new(&gpu, 42, vk::ImageType::TYPE_2D, extent, 1, 1, 1)?;
    let usage = vk::BufferUsageFlags::INDIRECT_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER;
    let near = Buffer::with_usage(&gpu, 1 << 20, Placement::Local, usage)?;
    let far = Buffer::with_usage(&gpu, 1 << 20, Placement::Mapped, usage)?;
    // SAFETY: test-owned objects that live as long as the process, each
    // submission waited on.
    unsafe {
        far.mapping().unwrap().as_ptr().write_bytes(0, 1 << 20);
        let view = d.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(color.image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(color.format)
                .subresource_range(color.range(color.aspect)),
            None,
        )?;
        let ranges = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::ALL).size(128)];
        let layout =
            d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges), None)?;
        let module = |bytes: &[u8]| -> Result<vk::ShaderModule> {
            let words = ash::util::read_spv(&mut std::io::Cursor::new(bytes))?;
            Ok(d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?)
        };
        let stage = |stage, module, name| vk::PipelineShaderStageCreateInfo::default().stage(stage).module(module).name(name);
        let stages = [
            stage(vk::ShaderStageFlags::VERTEX, module(VS)?, c"vertex"),
            stage(vk::ShaderStageFlags::FRAGMENT, module(PS)?, c"fragment"),
        ];
        let input = vk::PipelineVertexInputStateCreateInfo::default();
        let assembly =
            vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = [vk::Viewport::default().width(1280.0).height(720.0).max_depth(1.0)];
        let area = [vk::Rect2D::default().extent(vk::Extent2D { width: 1280, height: 720 })];
        let viewport = vk::PipelineViewportStateCreateInfo::default().viewports(&vp).scissors(&area);
        let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
        let samples =
            vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let blend = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend);
        let colors = [color.format];
        let mut formats = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&colors);
        let ci = vk::GraphicsPipelineCreateInfo::default()
            .layout(layout)
            .stages(&stages)
            .vertex_input_state(&input)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&samples)
            .color_blend_state(&blend)
            .push_next(&mut formats);
        let pipeline = d.create_graphics_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|(_, e)| e)?[0];
        let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)?;
        let queries = d.create_query_pool(
            &vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2),
            None,
        )?;
        let run = |mode: Mode| -> Result<f64> {
            let cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1),
            )?[0];
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            d.cmd_reset_query_pool(cmd, queries, 0, 2);
            d.cmd_fill_buffer(cmd, near.handle, 0, vk::WHOLE_SIZE, 0);
            let ready = [vk::MemoryBarrier2::default()
                .src_stage_mask(S::ALL_COMMANDS)
                .src_access_mask(A::MEMORY_WRITE)
                .dst_stage_mask(S::ALL_COMMANDS)
                .dst_access_mask(A::MEMORY_READ)];
            let target = [color.barrier(S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_WRITE, false)];
            d.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&ready).image_memory_barriers(&target),
            );
            let attachment = [vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::GENERAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)];
            d.cmd_begin_rendering(
                cmd,
                &vk::RenderingInfo::default().layer_count(1).render_area(area[0]).color_attachments(&attachment),
            );
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            let mut words = [7u32; 32];
            let push = |words: &[u32; 32], count: u32| {
                let bytes = std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), count as usize * 4);
                d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::ALL, 0, bytes);
            };
            push(&words, 32);
            d.cmd_bind_index_buffer(cmd, near.handle, 0, vk::IndexType::UINT8_EXT);
            d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, queries, 0);
            for i in 0..DRAWS {
                if mode.push > 0 {
                    words[..mode.push as usize].fill(i);
                    push(&words, mode.push);
                }
                if mode.index {
                    d.cmd_bind_index_buffer(cmd, near.handle, u64::from(i % 64) * 1024, vk::IndexType::UINT8_EXT);
                }
                let commands = (512 << 10) + u64::from(i % 1024) * 256;
                if mode.plain {
                    d.cmd_draw_indexed_indirect(cmd, near.handle, commands, 1, 20);
                } else {
                    let counts = if mode.far { far.handle } else { near.handle };
                    d.cmd_draw_indexed_indirect_count(cmd, near.handle, commands, counts, u64::from(i) * 16, 1024, 20);
                }
            }
            d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, queries, 1);
            d.cmd_end_rendering(cmd);
            d.end_command_buffer(cmd)?;
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let cmds = [cmd];
            d.queue_submit(gpu.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], fence)?;
            d.wait_for_fences(&[fence], true, u64::MAX)?;
            d.destroy_fence(fence, None);
            let mut ticks = [0u64; 2];
            d.get_query_pool_results(queries, 0, &mut ticks, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)?;
            let mask = u64::MAX >> (64 - gpu.timestamp_bits);
            Ok((ticks[1].wrapping_sub(ticks[0]) & mask) as f64 * f64::from(gpu.timestamp_period) / 1e6)
        };
        let mode = |name, index, push, far, plain| Mode { name, index, push, far, plain };
        for m in [
            mode("count alone", false, 0, false, false),
            mode("+ index buffer", true, 0, false, false),
            mode("+ 4 push dwords", false, 4, false, false),
            mode("+ 32 push dwords", false, 32, false, false),
            mode("+ index buffer + 32 push dwords (the game)", true, 32, false, false),
            mode("the game, count in system memory", true, 32, true, false),
            mode("the game, one empty command, no count", true, 32, false, true),
        ] {
            let mut ms = (0..15).map(|_| run(m)).collect::<Result<Vec<_>>>()?;
            ms.sort_by(f64::total_cmp);
            println!("{:.3} us/draw | {}", ms[7] * 1000.0 / f64::from(DRAWS), m.name);
        }
    }
    Ok(())
}
