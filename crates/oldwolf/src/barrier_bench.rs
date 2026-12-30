//! GPU cost of the per-pass target barrier (`Image::barrier` with
//! src = ALL_COMMANDS) against an attachment-only source and no barrier.
//! `cargo test --release -p oldwolf --bin oldwolf pass_barrier_cost -- --ignored --nocapture`
use anyhow::Result;
use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};

use crate::{gpu::Gpu, image::Image};

const VS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_mesh_probe.vs.spv"));
const PS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_mesh_probe.ps.spv"));
const W: u32 = 1920;
const H: u32 = 1080;
const PASSES: u32 = 2000;

#[derive(Clone, Copy, Debug)]
enum Mode {
    AllCommands,
    Attachment,
    None,
}

#[test]
#[ignore]
fn pass_barrier_cost() -> Result<()> {
    let gpu = Gpu::open()?;
    let d = &gpu.device;
    let extent = vk::Extent3D { width: W, height: H, depth: 1 };
    let color = Image::new(&gpu, 42, vk::ImageType::TYPE_2D, extent, 1, 1, 1)?;
    let depth = Image::new(&gpu, 40, vk::ImageType::TYPE_2D, extent, 1, 1, 2)?;
    unsafe {
        let view = |image: &Image| {
            d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(image.format)
                    .subresource_range(image.range(image.aspect)),
                None,
            )
        };
        let views = [view(&color)?, view(&depth)?];
        let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)?;
        let module = |bytes: &[u8]| -> Result<vk::ShaderModule> {
            let words = ash::util::read_spv(&mut std::io::Cursor::new(bytes))?;
            Ok(d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?)
        };
        let modules = [module(VS)?, module(PS)?];
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(modules[0])
                .name(c"vertex"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(modules[1])
                .name(c"fragment"),
        ];
        let input = vk::PipelineVertexInputStateCreateInfo::default();
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = [vk::Viewport::default().width(W as f32).height(H as f32).max_depth(1.0)];
        let area = vk::Rect2D::default().extent(vk::Extent2D { width: W, height: H });
        let sc = [area];
        let viewport = vk::PipelineViewportStateCreateInfo::default().viewports(&vp).scissors(&sc);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .line_width(1.0)
            .cull_mode(vk::CullModeFlags::NONE);
        let samples = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let ds = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::ALWAYS);
        let blend = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::R)];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend);
        let colors = [color.format];
        let mut formats = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&colors)
            .depth_attachment_format(depth.format);
        let ci = vk::GraphicsPipelineCreateInfo::default()
            .layout(layout)
            .stages(&stages)
            .vertex_input_state(&input)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&samples)
            .depth_stencil_state(&ds)
            .color_blend_state(&blend)
            .push_next(&mut formats);
        let pipeline = d
            .create_graphics_pipelines(vk::PipelineCache::null(), &[ci], None)
            .map_err(|(_, e)| e)?[0];
        let pool = d.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family),
            None,
        )?;
        let queries = d.create_query_pool(
            &vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2),
            None,
        )?;
        let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
        let mask = u64::MAX >> (64 - gpu.timestamp_bits);

        let mut run = |mode: Mode, draws_per_pass: u32| -> Result<f64> {
            let cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1),
            )?[0];
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            d.cmd_reset_query_pool(cmd, queries, 0, 2);
            // First use: define both targets.
            let init = [
                color.barrier(S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_WRITE, false),
                depth.barrier(S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS, A::DEPTH_STENCIL_ATTACHMENT_WRITE, false),
            ];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&init));
            d.cmd_write_timestamp2(cmd, S::TOP_OF_PIPE, queries, 0);
            for _ in 0..PASSES {
                let cs = S::COLOR_ATTACHMENT_OUTPUT;
                let ca = A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE;
                let ds_ = S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS;
                let da = A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE;
                match mode {
                    Mode::AllCommands => {
                        let b = [color.barrier(cs, ca, true), depth.barrier(ds_, da, true)];
                        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b));
                    }
                    Mode::Attachment => {
                        let b = [
                            color.barrier(cs, ca, true).src_stage_mask(cs).src_access_mask(A::COLOR_ATTACHMENT_WRITE),
                            depth.barrier(ds_, da, true).src_stage_mask(ds_).src_access_mask(A::DEPTH_STENCIL_ATTACHMENT_WRITE),
                        ];
                        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b));
                    }
                    Mode::None => {}
                }
                let rt = [vk::RenderingAttachmentInfo::default()
                    .image_view(views[0])
                    .image_layout(vk::ImageLayout::GENERAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE)];
                let dsa = vk::RenderingAttachmentInfo::default()
                    .image_view(views[1])
                    .image_layout(vk::ImageLayout::GENERAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE);
                d.cmd_begin_rendering(
                    cmd,
                    &vk::RenderingInfo::default()
                        .render_area(area)
                        .layer_count(1)
                        .color_attachments(&rt)
                        .depth_attachment(&dsa),
                );
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
                for _ in 0..draws_per_pass {
                    d.cmd_draw(cmd, 384, 1, 0, 0);
                }
                d.cmd_end_rendering(cmd);
            }
            d.cmd_write_timestamp2(cmd, S::BOTTOM_OF_PIPE, queries, 1);
            d.end_command_buffer(cmd)?;
            let c = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&c)], fence)?;
            d.wait_for_fences(&[fence], true, u64::MAX)?;
            d.reset_fences(&[fence])?;
            let mut ticks = [0u64; 2];
            d.get_query_pool_results(queries, 0, &mut ticks, vk::QueryResultFlags::TYPE_64)?;
            d.free_command_buffers(pool, &[cmd]);
            Ok((ticks[1].wrapping_sub(ticks[0]) & mask) as f64 * f64::from(gpu.timestamp_period) / 1e6)
        };
        for draws in [1u32, 6] {
            for mode in [Mode::AllCommands, Mode::Attachment, Mode::None] {
                run(mode, draws)?; // warm
                let mut best = f64::MAX;
                for _ in 0..5 {
                    best = best.min(run(mode, draws)?);
                }
                println!(
                    "pass barrier cost | passes={PASSES} draws/pass={draws} target={W}x{H} mode={mode:?} gpu_ms={best:.2} per_pass_us={:.1}",
                    best * 1000.0 / f64::from(PASSES)
                );
            }
        }
        d.destroy_fence(fence, None);
        d.destroy_query_pool(queries, None);
        d.destroy_command_pool(pool, None);
        d.destroy_pipeline(pipeline, None);
        for m in modules {
            d.destroy_shader_module(m, None);
        }
        d.destroy_pipeline_layout(layout, None);
        for v in views {
            d.destroy_image_view(v, None);
        }
    }
    Ok(())
}
