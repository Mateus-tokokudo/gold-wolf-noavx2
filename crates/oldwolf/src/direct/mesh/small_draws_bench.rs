//! Do small draws whose pixel program waits for a chain of reads run side by side? On a roof in
//! the city 362 draws of 1 to 1,000 pixels take 7 ms, 20 to 130 us each, those without a pixel
//! half a us. `OW_SMALL` = folder with v.spv and p1/p2 (plain), u1/u2 (writes a buffer as well),
//! e1/e2 (the same, tests first).

use super::*;
use ash::vk::{AccessFlags2 as A, DescriptorType as T, PipelineStageFlags2 as S};

const DRAWS: u32 = 64;
const DATA: u64 = 64 << 20;

fn words(path: &str) -> Result<Vec<u32>> {
    let bytes = std::fs::read(path).with_context(|| path.to_string())?;
    Ok(bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
}

#[test]
#[ignore = "GPU, timing"]
fn small_draws_side_by_side() -> Result<()> {
    let gpu = Gpu::open()?;
    let d = &gpu.device;
    let far = Buffer::new(&gpu, DATA, Placement::Mapped)?;
    let near = Buffer::new(&gpu, DATA, Placement::Local)?;
    let written = Buffer::new(&gpu, 4096, Placement::Local)?;
    let heat = Buffer::new(&gpu, 64 << 20, Placement::Local)?;
    let all = vk::ShaderStageFlags::ALL;
    let dir = std::env::var("OW_SMALL")?;
    // SAFETY: test-owned objects that live as long as the process, each submission waited on.
    unsafe {
        let at = far.mapping().unwrap().as_ptr().cast::<u32>();
        for i in 0..(DATA / 4) as u32 {
            at.add(i as usize).write(i.wrapping_mul(0x9E37_79B1) >> 8);
        }
        let binds = [0, 6].map(|b| vk::DescriptorSetLayoutBinding::default().binding(b).descriptor_type(T::STORAGE_BUFFER).descriptor_count(1).stage_flags(all));
        let set_layout = d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds), None)?;
        let sizes = [vk::DescriptorPoolSize::default().ty(T::STORAGE_BUFFER).descriptor_count(4)];
        let pool = d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(2).pool_sizes(&sizes), None)?;
        let set = |from: &Buffer| -> Result<vk::DescriptorSet> {
            let set = d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[set_layout]))?[0];
            for (binding, buffer) in [(0, from), (6, &written)] {
                let info = [vk::DescriptorBufferInfo::default().buffer(buffer.handle).range(vk::WHOLE_SIZE)];
                d.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(set).dst_binding(binding).descriptor_type(T::STORAGE_BUFFER).buffer_info(&info)], &[]);
            }
            Ok(set)
        };
        let sets = [set(&near)?, set(&far)?];
        let push = [vk::PushConstantRange::default().stage_flags(all).size(16)];
        let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[set_layout]).push_constant_ranges(&push), None)?;
        let area = vk::Rect2D::default().extent(vk::Extent2D { width: 1280, height: 720 });
        let target = crate::image::Image::new(&gpu, 28, vk::ImageType::TYPE_2D, vk::Extent3D { width: 1280, height: 720, depth: 1 }, 1, 1, 1)?;
        let view = d.create_image_view(
            &vk::ImageViewCreateInfo::default().image(target.image).view_type(vk::ImageViewType::TYPE_2D).format(target.format).subresource_range(
                vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1),
            ),
            None,
        )?;
        let pipeline = |ps: &str, blend: bool| -> Result<vk::Pipeline> {
            let module = |code: &[u32]| d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None);
            let stage = |s, m| vk::PipelineShaderStageCreateInfo::default().stage(s).module(m).name(c"main");
            let stages = [
                stage(vk::ShaderStageFlags::VERTEX, module(&words(&format!("{dir}/v.spv"))?)?),
                stage(vk::ShaderStageFlags::FRAGMENT, module(&words(&format!("{dir}/{ps}.spv"))?)?),
            ];
            let input = vk::PipelineVertexInputStateCreateInfo::default();
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let (vp, sc) = ([vk::Viewport::default().width(1280.0).height(720.0).max_depth(1.0)], [area]);
            let viewport = vk::PipelineViewportStateCreateInfo::default().viewports(&vp).scissors(&sc);
            let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
            let samples = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let mask = [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA)
                .blend_enable(blend)
                .src_color_blend_factor(vk::BlendFactor::ONE)
                .dst_color_blend_factor(vk::BlendFactor::ONE)];
            let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&mask);
            let colors = [target.format];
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
            Ok(d.create_graphics_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|(_, e)| e)?[0])
        };
        let commands = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)?;
        let times = d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2 + DRAWS), None)?;
        let counts = d.create_query_pool(
            &vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::PIPELINE_STATISTICS)
                .pipeline_statistics(vk::QueryPipelineStatisticFlags::FRAGMENT_SHADER_INVOCATIONS)
                .query_count(DRAWS),
            None,
        )?;
        // `recorded`: with the questions the frame recorder asks around each draw.
        let run = |pipes: &[vk::Pipeline], set: vk::DescriptorSet, steps: u32, same: bool, recorded: bool, draws: u32| -> Result<f64> {
            let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(commands).command_buffer_count(1))?[0];
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            d.cmd_reset_query_pool(cmd, times, 0, 2 + DRAWS);
            d.cmd_reset_query_pool(cmd, counts, 0, DRAWS);
            d.cmd_copy_buffer(cmd, far.handle, near.handle, &[vk::BufferCopy::default().size(DATA)]);
            let full = [vk::MemoryBarrier2::default()
                .src_stage_mask(S::ALL_COMMANDS)
                .src_access_mask(A::MEMORY_WRITE)
                .dst_stage_mask(S::ALL_COMMANDS)
                .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)];
            let wait = vk::DependencyInfo::default().memory_barriers(&full);
            let open = [target.barrier(S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_WRITE, false)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&open));
            for _ in 0..100 {
                d.cmd_pipeline_barrier2(cmd, &wait);
                d.cmd_fill_buffer(cmd, heat.handle, 0, vk::WHOLE_SIZE, 1);
            }
            d.cmd_pipeline_barrier2(cmd, &wait);
            let color = [vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::GENERAL)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)];
            d.cmd_begin_rendering(cmd, &vk::RenderingInfo::default().layer_count(1).render_area(area).color_attachments(&color));
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, layout, 0, &[set], &[]);
            let push: Vec<u8> = [steps, u32::from(same), (DATA / 4) as u32 - 1, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
            d.cmd_push_constants(cmd, layout, all, 0, &push);
            d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, times, 0);
            for i in 0..draws {
                if i == 0 || pipes.len() > 1 {
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipes[i as usize % pipes.len()]);
                }
                if recorded {
                    d.cmd_begin_query(cmd, counts, i, vk::QueryControlFlags::empty());
                }
                d.cmd_draw(cmd, 3, 1, 0, i);
                if recorded {
                    d.cmd_end_query(cmd, counts, i);
                    d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, times, 2 + i);
                }
            }
            d.cmd_end_rendering(cmd);
            d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, times, 1);
            d.end_command_buffer(cmd)?;
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            d.queue_submit(gpu.queue, &[vk::SubmitInfo::default().command_buffers(&[cmd])], fence)?;
            d.wait_for_fences(&[fence], true, 10_000_000_000)?;
            d.destroy_fence(fence, None);
            let mut ticks = [0u64; 2];
            d.get_query_pool_results(times, 0, &mut ticks, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)?;
            let mask = u64::MAX >> (64 - gpu.timestamp_bits);
            Ok((ticks[1].wrapping_sub(ticks[0]) & mask) as f64 * f64::from(gpu.timestamp_period) / 1e3)
        };
        for steps in [1, 40] {
            for (place, name) in sets.iter().zip(["card memory", "system memory"]) {
                for (kind, what) in [("p", "plain"), ("u", "writes too"), ("e", "writes, tests first")] {
                    for blend in [false, true] {
                        let pipes = [pipeline(&format!("{kind}1"), blend)?, pipeline(&format!("{kind}2"), blend)?];
                        let middle = |pipes: &[vk::Pipeline], same, recorded, draws| -> Result<f64> {
                            let mut us = (0..5).map(|_| run(pipes, *place, steps, same, recorded, draws)).collect::<Result<Vec<_>>>()?;
                            us.sort_by(f64::total_cmp);
                            Ok(us[2])
                        };
                        println!(
                            "  {steps:2} reads {name:13} {what:19} blend={} | 1 draw {:7.1} us | {DRAWS} draws: one program {:7.1}, two in turn {:7.1}, all on one spot {:7.1}, with the recorder {:7.1}",
                            u8::from(blend),
                            middle(&pipes[..1], false, false, 1)?,
                            middle(&pipes[..1], false, false, DRAWS)?,
                            middle(&pipes, false, false, DRAWS)?,
                            middle(&pipes, true, false, DRAWS)?,
                            middle(&pipes, false, true, DRAWS)?,
                        );
                    }
                }
            }
        }
    }
    Ok(())
}
