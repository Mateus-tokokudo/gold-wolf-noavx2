//! What a run of a real vertex program costs by where its data lies and by how often the card
//! runs it again: meshlets as the title has them, in our order (`MESH_ORDER`), each as a draw of
//! its own and all in one. `OW_MARKS_PAIRS` = `vs.spv|ps.spv;...`. With a third file, the
//! filter that `tiny_slice.py` makes of the vertex program: what it costs to look at each
//! triangle first and draw one in five.
//! `OW_FEW_PIXELS` = a vertex program for small triangles: the pixel programs of the pairs, 64
//! draws of some 20 pixels each, the time each draw ends.
//! `cargo test ... vertex_reuse_cost -- --ignored --nocapture`, the game closed.

use super::*;
use ash::vk::{AccessFlags2 as A, DescriptorType as T, PipelineStageFlags2 as S};

const COUNT: u32 = 2048;
const USAGE: u64 = 16 << 20;
/// Where the filter's words begin in the usage buffer, its commands and its triangles.
const FILTER: [u32; 3] = [262_144, 524_288, 1 << 20];
const DATA: u64 = 64 << 20;
const MESHLETS: u32 = 4096;
const TRIANGLES: usize = 96;

/// 9 x 7 vertices, its triangles in runs of a few as an exporter leaves them.
fn meshlet(seed: u32) -> Vec<[u8; 3]> {
    let mut t = Vec::new();
    for y in 0..6u8 {
        for x in 0..8u8 {
            let a = y * 9 + x;
            t.push([a, a + 1, a + 9]);
            t.push([a + 1, a + 10, a + 9]);
        }
    }
    let mut runs: Vec<Vec<[u8; 3]>> = t.chunks(4).map(|c| c.to_vec()).collect();
    let mut s = seed.wrapping_mul(0x9E37_79B9) | 1;
    for i in (1..runs.len()).rev() {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        runs.swap(i, s as usize % (i + 1));
    }
    runs.concat()
}

fn words(path: &str) -> Result<Vec<u32>> {
    let bytes = std::fs::read(path).with_context(|| path.to_string())?;
    Ok(bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
}

#[test]
#[ignore = "GPU, timing"]
fn vertex_reuse_cost() -> Result<()> {
    let gpu = Gpu::open()?;
    let d = &gpu.device;
    let data = Buffer::new(&gpu, DATA, Placement::Mapped)?;
    let near = Buffer::new(&gpu, DATA, Placement::Local)?;
    let usage = Buffer::new(&gpu, USAGE, Placement::Local)?;
    let flags = vk::BufferUsageFlags::INDIRECT_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER;
    let index = Buffer::with_usage(&gpu, 32 << 20, Placement::Mapped, flags)?;
    let near_index = Buffer::with_usage(&gpu, 32 << 20, Placement::Local, flags)?;
    let all = vk::ShaderStageFlags::ALL;
    // SAFETY: test-owned objects that live as long as the process, each submission waited on.
    unsafe {
        let at = data.mapping().unwrap().as_ptr().cast::<u32>();
        let spread = std::env::var_os("OW_SPREAD").is_some();
        for i in 0..(DATA / 4) as usize {
            // Neighbours point at neighbours; as a float it is 0, so no triangle has a size.
            // `OW_SPREAD`: each line points somewhere else, as the pools of a city do.
            let line = (i as u32 >> 4).wrapping_mul(0x9E37_79B1) >> 12;
            at.add(i).write(if spread { line & !15 | i as u32 & 15 } else { i as u32 & 0xF_FFFF });
        }
        use vk::DescriptorBindingFlags as F;
        let late = F::UPDATE_AFTER_BIND | F::PARTIALLY_BOUND;
        let set_layout = |b: &[(u32, T, u32)]| -> Result<vk::DescriptorSetLayout> {
            let binds: Vec<_> = b
                .iter()
                .map(|&(i, t, n)| vk::DescriptorSetLayoutBinding::default().binding(i).descriptor_type(t).descriptor_count(n).stage_flags(all))
                .collect();
            let flags = vec![late; b.len()];
            let mut f = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
            let ci = vk::DescriptorSetLayoutCreateInfo::default()
                .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                .bindings(&binds)
                .push_next(&mut f);
            Ok(d.create_descriptor_set_layout(&ci, None)?)
        };
        let layouts = [
            set_layout(&[
                (0, T::STORAGE_BUFFER, 1),
                (1, T::SAMPLED_IMAGE, 64),
                (3, T::SAMPLER, 64),
                (4, T::UNIFORM_TEXEL_BUFFER, COUNT),
                (6, T::STORAGE_BUFFER, 1),
            ])?,
            set_layout(&[(0, T::STORAGE_BUFFER, COUNT)])?,
        ];
        let sizes = [
            vk::DescriptorPoolSize::default().ty(T::STORAGE_BUFFER).descriptor_count(2 * COUNT + 4),
            vk::DescriptorPoolSize::default().ty(T::SAMPLED_IMAGE).descriptor_count(128),
            vk::DescriptorPoolSize::default().ty(T::SAMPLER).descriptor_count(128),
            vk::DescriptorPoolSize::default().ty(T::UNIFORM_TEXEL_BUFFER).descriptor_count(2 * COUNT),
        ];
        let pool = d.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default().flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND).max_sets(4).pool_sizes(&sizes),
            None,
        )?;
        let info = |b: &Buffer| vk::DescriptorBufferInfo::default().buffer(b.handle).range(vk::WHOLE_SIZE);
        let sets = |from: &Buffer| -> Result<Vec<vk::DescriptorSet>> {
            let sets = d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts))?;
            let texel = d.create_buffer_view(
                &vk::BufferViewCreateInfo::default().buffer(from.handle).format(vk::Format::R32_SFLOAT).range(vk::WHOLE_SIZE),
                None,
            )?;
            let (one, marks) = ([info(from)], [info(&usage)]);
            let many = vec![info(from); COUNT as usize];
            let texels = vec![texel; COUNT as usize];
            let w = |set: usize, binding: u32| vk::WriteDescriptorSet::default().dst_set(sets[set]).dst_binding(binding);
            d.update_descriptor_sets(
                &[
                    w(0, 0).descriptor_type(T::STORAGE_BUFFER).buffer_info(&one),
                    w(0, 6).descriptor_type(T::STORAGE_BUFFER).buffer_info(&marks),
                    w(0, 4).descriptor_type(T::UNIFORM_TEXEL_BUFFER).texel_buffer_view(&texels),
                    w(1, 0).descriptor_type(T::STORAGE_BUFFER).buffer_info(&many),
                ],
                &[],
            );
            Ok(sets)
        };
        let places = [sets(&near)?, sets(&data)?];
        // 0 and 1: bytes a meshlet, title's order and ours. 2 and 3: the same as one list of 32 bits.
        // Behind them one command a meshlet for each, then one for everything.
        let to = index.mapping().unwrap().as_ptr().cast::<u8>();
        let bytes = MESHLETS as usize * TRIANGLES * 3;
        let list = |k: usize| k * 8 << 20;
        let calls = (list(3), list(3) + (1 << 20));
        for m in 0..MESHLETS as usize {
            let title = meshlet(m as u32);
            for (k, t) in [order::ordered(&title), title].iter().rev().enumerate() {
                for (i, v) in t.iter().flatten().enumerate() {
                    to.add(k * (bytes + 4096) / 4096 * 4096 + m * TRIANGLES * 3 + i).write(*v);
                    to.add(list(1 + k)).cast::<u32>().add(m * TRIANGLES * 3 + i).write(m as u32 * 128 + u32::from(*v));
                }
            }
            let c = [TRIANGLES as u32 * 3, 1, (m * TRIANGLES * 3) as u32, m as u32 * 128, 0u32];
            to.add(calls.0).cast::<[u32; 5]>().add(m).write(c);
        }
        to.add(calls.1).cast::<[u32; 5]>().write([MESHLETS * TRIANGLES as u32 * 3, 1, 0, 0, 0]);
        let ranges = [vk::PushConstantRange::default().stage_flags(all).size(128)];
        let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&ranges), None)?;
        let area = vk::Rect2D::default().extent(vk::Extent2D { width: 1280, height: 720 });
        let extent = vk::Extent3D { width: 1280, height: 720, depth: 1 };
        let targets: Vec<_> = (0..6).map(|_| crate::image::Image::new(&gpu, 28, vk::ImageType::TYPE_2D, extent, 1, 1, 1)).collect::<Result<_>>()?;
        let views = targets
            .iter()
            .map(|t| {
                let ci = vk::ImageViewCreateInfo::default()
                    .image(t.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(t.format)
                    .subresource_range(t.range(t.aspect));
                d.create_image_view(&ci, None)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let few = std::env::var("OW_FEW_PIXELS").ok();
        let pipeline = |vs: &[u32], ps: &[u32]| -> Result<vk::Pipeline> {
            let module = |code: &[u32]| d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None);
            let stage = |s, m| vk::PipelineShaderStageCreateInfo::default().stage(s).module(m).name(c"main");
            let stages = [stage(vk::ShaderStageFlags::VERTEX, module(vs)?), stage(vk::ShaderStageFlags::FRAGMENT, module(ps)?)];
            let input = vk::PipelineVertexInputStateCreateInfo::default();
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let (vp, sc) = ([vk::Viewport::default().width(1280.0).height(720.0).max_depth(1.0)], [area]);
            let viewport = vk::PipelineViewportStateCreateInfo::default().viewports(&vp).scissors(&sc);
            let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0).cull_mode(if few.is_some() { vk::CullModeFlags::NONE } else { vk::CullModeFlags::FRONT_AND_BACK });
            let samples = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let masks = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA); 6];
            let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&masks);
            let colors = [targets[0].format; 6];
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
        let filter = |code: &[u32]| -> Result<vk::Pipeline> {
            let module = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None)?;
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            let ci = vk::ComputePipelineCreateInfo::default().layout(layout).stage(stage);
            Ok(d.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|(_, e)| e)?[0])
        };
        let heat = Buffer::new(&gpu, 64 << 20, Placement::Local)?;
        let commands = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)?;
        let queries = d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None)?;
        let counter = d.create_query_pool(
            &vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::PIPELINE_STATISTICS)
                .pipeline_statistics(vk::QueryPipelineStatisticFlags::VERTEX_SHADER_INVOCATIONS)
                .query_count(1),
            None,
        )?;
        // One run: the time in ms and the runs of the vertex program. With a filter it goes
        // over the meshlets first, `seen`: 0 all stay, 1 one triangle in
        // five, 2 the first fifth of each meshlet, 3 none; 4 looks and draws nothing at all.
        let run = |pipe: vk::Pipeline, sets: &[vk::DescriptorSet], ours: bool, joined: bool, filter: Option<(vk::Pipeline, u32)>| -> Result<(f64, u64)> {
            let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(commands).command_buffer_count(1))?[0];
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            d.cmd_reset_query_pool(cmd, queries, 0, 2);
            d.cmd_reset_query_pool(cmd, counter, 0, 1);
            d.cmd_copy_buffer(cmd, index.handle, near_index.handle, &[vk::BufferCopy::default().size(32 << 20)]);
            d.cmd_copy_buffer(cmd, data.handle, near.handle, &[vk::BufferCopy::default().size(DATA)]);
            d.cmd_fill_buffer(cmd, usage.handle, 0, vk::WHOLE_SIZE, u32::MAX);
            let full = [vk::MemoryBarrier2::default()
                .src_stage_mask(S::ALL_COMMANDS)
                .src_access_mask(A::MEMORY_WRITE)
                .dst_stage_mask(S::ALL_COMMANDS)
                .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)];
            let open: Vec<_> = targets.iter().map(|t| t.barrier(S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_WRITE, false)).collect();
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&open));
            let wait = vk::DependencyInfo::default().memory_barriers(&full);
            let attachments: Vec<_> = views
                .iter()
                .map(|v| {
                    vk::RenderingAttachmentInfo::default()
                        .image_view(*v)
                        .image_layout(vk::ImageLayout::GENERAL)
                        .load_op(vk::AttachmentLoadOp::CLEAR)
                        .store_op(vk::AttachmentStoreOp::STORE)
                })
                .collect();
            let push: Vec<u8> = (0..32u32).flat_map(|k| (k * 3).to_le_bytes()).collect();
            let at = if ours { (bytes + 4096) / 4096 * 4096 } else { 0 };
            if let Some((_, seen)) = filter {
                // The commands and the title's bytes as words of the same buffer: source, then result.
                let (from, to) = (FILTER[1], FILTER[2]);
                let copy = |src: usize, dst: u32, size: usize| {
                    d.cmd_copy_buffer(cmd, index.handle, usage.handle, &[vk::BufferCopy::default().src_offset(src as u64).dst_offset(u64::from(dst) * 4).size(size as u64)]);
                };
                d.cmd_pipeline_barrier2(cmd, &wait);
                copy(calls.0, from, MESHLETS as usize * 20);
                copy(at, from + 65_536, bytes);
                let head = [from, from + 65_536, to, to + 65_536, 0, 0, 0, seen];
                let head: Vec<u8> = head.iter().flat_map(|w| w.to_le_bytes()).collect();
                d.cmd_update_buffer(cmd, usage.handle, u64::from(FILTER[0]) * 4, &head);
            }
            d.cmd_pipeline_barrier2(cmd, &wait);
            // The card at the clock it has in a game.
            for _ in 0..120 {
                d.cmd_fill_buffer(cmd, heat.handle, 0, vk::WHOLE_SIZE, 1);
                d.cmd_pipeline_barrier2(cmd, &wait);
            }
            d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, queries, 0);
            if let Some((look, _)) = filter {
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, look);
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, sets, &[]);
                d.cmd_push_constants(cmd, layout, all, 0, &push);
                d.cmd_dispatch(cmd, MESHLETS, 1, 1);
                d.cmd_pipeline_barrier2(cmd, &wait);
            }
            d.cmd_begin_rendering(cmd, &vk::RenderingInfo::default().layer_count(1).render_area(area).color_attachments(&attachments));
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, layout, 0, sets, &[]);
            d.cmd_push_constants(cmd, layout, all, 0, &push);
            d.cmd_begin_query(cmd, counter, 0, vk::QueryControlFlags::empty());
            if matches!(filter, Some((_, 4))) {
            } else if filter.is_some() {
                let to = u64::from(FILTER[2]) * 4;
                d.cmd_bind_index_buffer(cmd, usage.handle, to + 65_536 * 4, vk::IndexType::UINT8_EXT);
                d.cmd_draw_indexed_indirect(cmd, usage.handle, to, MESHLETS, 20);
            } else if joined {
                d.cmd_bind_index_buffer(cmd, near_index.handle, list(1 + usize::from(ours)) as u64, vk::IndexType::UINT32);
                d.cmd_draw_indexed_indirect(cmd, near_index.handle, calls.1 as u64, 1, 20);
            } else {
                d.cmd_bind_index_buffer(cmd, near_index.handle, at as u64, vk::IndexType::UINT8_EXT);
                d.cmd_draw_indexed_indirect(cmd, near_index.handle, calls.0 as u64, MESHLETS, 20);
            }
            d.cmd_end_query(cmd, counter, 0);
            d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, queries, 1);
            d.cmd_end_rendering(cmd);
            d.cmd_pipeline_barrier2(cmd, &wait);
            d.end_command_buffer(cmd)?;
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            d.queue_submit(gpu.queue, &[vk::SubmitInfo::default().command_buffers(&[cmd])], fence)?;
            d.wait_for_fences(&[fence], true, 10_000_000_000)?;
            d.destroy_fence(fence, None);
            let mut ticks = [0u64; 2];
            d.get_query_pool_results(queries, 0, &mut ticks, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)?;
            let mask = u64::MAX >> (64 - gpu.timestamp_bits);
            let ms = (ticks[1].wrapping_sub(ticks[0]) & mask) as f64 * f64::from(gpu.timestamp_period) / 1e6;
            let mut seen = [0u64; 1];
            d.get_query_pool_results(counter, 0, &mut seen, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)?;
            Ok((ms, seen[0]))
        };
        if let Some(v) = &few {
            const DRAWS: u32 = 64;
            let ends = d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(DRAWS + 1), None)?;
            let text = std::env::var("OW_MARKS_PAIRS")?;
            let names: Vec<_> = text.split(';').map(|p| p.split('|').nth(1).unwrap_or(p)).collect();
            let pipes = names.iter().map(|p| pipeline(&words(v)?, &words(p)?)).collect::<Result<Vec<_>>>()?;
            let run = |pipes: &[vk::Pipeline], sets: &[vk::DescriptorSet], draws: u32| -> Result<Vec<f64>> {
                let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(commands).command_buffer_count(1))?[0];
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
                d.cmd_reset_query_pool(cmd, ends, 0, DRAWS + 1);
                d.cmd_copy_buffer(cmd, data.handle, near.handle, &[vk::BufferCopy::default().size(DATA)]);
                let full = [vk::MemoryBarrier2::default()
                    .src_stage_mask(S::ALL_COMMANDS)
                    .src_access_mask(A::MEMORY_WRITE)
                    .dst_stage_mask(S::ALL_COMMANDS)
                    .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)];
                let wait = vk::DependencyInfo::default().memory_barriers(&full);
                let open: Vec<_> = targets.iter().map(|t| t.barrier(S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_WRITE, false)).collect();
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&open));
                for _ in 0..100 {
                    d.cmd_pipeline_barrier2(cmd, &wait);
                    d.cmd_fill_buffer(cmd, heat.handle, 0, vk::WHOLE_SIZE, 1);
                }
                d.cmd_pipeline_barrier2(cmd, &wait);
                let attachments: Vec<_> = views
                    .iter()
                    .map(|v| vk::RenderingAttachmentInfo::default().image_view(*v).image_layout(vk::ImageLayout::GENERAL).load_op(vk::AttachmentLoadOp::LOAD).store_op(vk::AttachmentStoreOp::STORE))
                    .collect();
                d.cmd_begin_rendering(cmd, &vk::RenderingInfo::default().layer_count(1).render_area(area).color_attachments(&attachments));
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, layout, 0, sets, &[]);
                let push: Vec<u8> = (0..32u32).flat_map(|k| (if k == 1 { 0 } else { k * 3 }).to_le_bytes()).collect();
                d.cmd_push_constants(cmd, layout, all, 0, &push);
                d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, ends, 0);
                for i in 0..draws {
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipes[i as usize % pipes.len()]);
                    d.cmd_draw(cmd, 3, 1, 0, i);
                    d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, ends, 1 + i);
                }
                d.cmd_end_rendering(cmd);
                d.end_command_buffer(cmd)?;
                let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
                d.queue_submit(gpu.queue, &[vk::SubmitInfo::default().command_buffers(&[cmd])], fence)?;
                d.wait_for_fences(&[fence], true, 10_000_000_000)?;
                d.destroy_fence(fence, None);
                let mut ticks = vec![0u64; draws as usize + 1];
                d.get_query_pool_results(ends, 0, &mut ticks, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)?;
                Ok(ticks[1..].iter().map(|t| t.wrapping_sub(ticks[0]) as f64 * f64::from(gpu.timestamp_period) / 1e3).collect())
            };
            let middle = |pipes: &[vk::Pipeline], sets: &[vk::DescriptorSet], draws| -> Result<Vec<f64>> {
                let mut all = (0..5).map(|_| run(pipes, sets, draws)).collect::<Result<Vec<_>>>()?;
                all.sort_by(|a, b| a.last().unwrap().total_cmp(b.last().unwrap()));
                Ok(all.swap_remove(2))
            };
            for (place, name) in places.iter().zip(["card memory", "system memory"]) {
                for (i, pipe) in pipes.iter().enumerate() {
                    let (one, many) = (middle(&[*pipe], place, 1)?, middle(&[*pipe], place, DRAWS)?);
                    println!("  {name:13} {} | 1 draw {:6.1} us | {DRAWS} draws {:6.1} us", names[i].rsplit(['/', '\\']).next().unwrap_or(""), one[0], many[DRAWS as usize - 1]);
                }
                let turn = middle(&pipes, place, DRAWS)?;
                println!("  {name:13} all in turn {:6.1} us, each ends at {:.0?}", turn[DRAWS as usize - 1], turn);
            }
            return Ok(());
        }
        for pair in std::env::var("OW_MARKS_PAIRS")?.split(';') {
            let mut files = pair.split('|');
            let (v, p) = (files.next().context("vs")?, files.next().context("ps")?);
            let look = files.next().map(|f| filter(&words(f)?)).transpose()?;
            let pipe = pipeline(&words(v)?, &words(p)?)?;
            println!("{} | {} triangles", v.rsplit(['/', '\\']).next().unwrap_or(v), MESHLETS as usize * TRIANGLES);
            for (place, name) in places.iter().zip(["card memory", "system memory"]) {
                if let Some(look) = look {
                    let middle = |how: Option<(vk::Pipeline, u32)>| -> Result<(f64, u64)> {
                        let mut ms = (0..7).map(|_| run(pipe, place, true, false, how)).collect::<Result<Vec<_>>>()?;
                        ms.sort_by(|a, b| a.0.total_cmp(&b.0));
                        Ok(ms[3])
                    };
                    print!("  {name:13} all {:.3} ms {} runs", middle(None)?.0, middle(None)?.1);
                    for (seen, what) in ["all stay", "one in five", "first fifth", "none", "only looking"].iter().enumerate() {
                        let (ms, runs) = middle(Some((look, seen as u32)))?;
                        print!(" | {what} {ms:.3} {runs}");
                    }
                    println!();
                    continue;
                }
                for (joined, form) in [(false, "a draw each"), (true, "one list")] {
                    let mut out = [(0.0, 0u64); 2];
                    for (k, o) in out.iter_mut().enumerate() {
                        let mut ms = (0..9).map(|_| run(pipe, place, k == 1, joined, None)).collect::<Result<Vec<_>>>()?;
                        ms.sort_by(|a, b| a.0.total_cmp(&b.0));
                        *o = ms[4];
                    }
                    let n = (MESHLETS as usize * TRIANGLES) as f64;
                    println!(
                        "  {name:13} {form:11} title's order {:6.3} ms {:.2} runs/tri {:5.2} ns/run | ours {:6.3} ms {:.2} runs/tri {:5.2} ns/run",
                        out[0].0, out[0].1 as f64 / n, out[0].0 * 1e6 / out[0].1.max(1) as f64,
                        out[1].0, out[1].1 as f64 / n, out[1].0 * 1e6 / out[1].1.max(1) as f64
                    );
                }
            }
        }
    }
    Ok(())
}
