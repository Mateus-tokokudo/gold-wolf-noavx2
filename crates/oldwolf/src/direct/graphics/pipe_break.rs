//! `PIPE_BREAK`: makes the driver send its pipeline state again between two
//! draws. A surface loses its colour, not its depth, when the draw before it
//! used a pipeline much like its own, even one that covers no pixel.

use std::{
    collections::HashMap,
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use anyhow::Result;
use ash::vk;

use crate::gpu::Gpu;

const NEUTRAL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_pipe_break_neutral.spv"));

type Key = (Vec<vk::Format>, vk::Format, vk::Format, bool);

/// A pipeline without a pixel shader for each set of attachment formats. They
/// live as long as the device.
#[derive(Default)]
pub(in crate::direct) struct PipeBreakCache(Mutex<HashMap<Key, Option<vk::Pipeline>>>);

impl PipeBreakCache {
    pub(super) fn get(
        &self,
        gpu: &Gpu,
        layout: vk::PipelineLayout,
        colors: &[vk::Format],
        depth: vk::Format,
        stencil: vk::Format,
        keep: bool,
    ) -> Option<vk::Pipeline> {
        let mut known = self.0.lock().unwrap();
        *known.entry((colors.to_vec(), depth, stencil, keep)).or_insert_with(|| {
            neutral(gpu, layout, colors, depth, stencil, keep)
                .inspect_err(|e| eprintln!("oldwolf pipe break | no neutral pipeline: {e:#}"))
                .ok()
        })
    }
}

/// `keep`: all its state is dynamic, so it disturbs none that is set.
fn neutral(
    gpu: &Gpu,
    layout: vk::PipelineLayout,
    colors: &[vk::Format],
    depth: vk::Format,
    stencil: vk::Format,
    keep: bool,
) -> Result<vk::Pipeline> {
    let d = &gpu.device;
    let words = ash::util::read_spv(&mut std::io::Cursor::new(NEUTRAL))?;
    // SAFETY: the module outlives the creation of the pipeline.
    let module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)? };
    let stages = [vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::VERTEX)
        .module(module)
        .name(c"neutral")];
    let input = vk::PipelineVertexInputStateCreateInfo::default();
    let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let view = [vk::Viewport::default().width(1.0).height(1.0).max_depth(1.0)];
    let area = [vk::Rect2D::default().extent(vk::Extent2D { width: 1, height: 1 })];
    let viewport = vk::PipelineViewportStateCreateInfo::default().viewports(&view).scissors(&area);
    let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
    let samples = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let masks = vec![vk::PipelineColorBlendAttachmentState::default(); colors.len()];
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&masks);
    let depth_state = vk::PipelineDepthStencilStateCreateInfo::default();
    let states = if keep {
        super::native::dynamic_states(gpu, true, gpu.eds3_caps.blend_full(), false, false)
    } else {
        Vec::new()
    };
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&states);
    let mut formats = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(colors)
        .depth_attachment_format(depth)
        .stencil_attachment_format(stencil);
    let info = vk::GraphicsPipelineCreateInfo::default()
        .layout(layout)
        .stages(&stages)
        .vertex_input_state(&input)
        .input_assembly_state(&assembly)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .multisample_state(&samples)
        .color_blend_state(&blend)
        .depth_stencil_state(&depth_state)
        .dynamic_state(&dynamic)
        .push_next(&mut formats);
    // SAFETY: everything `info` points at is alive here.
    let made = unsafe { d.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) };
    unsafe { d.destroy_shader_module(module, None) };
    Ok(made.map_err(|(_, e)| e)?[0])
}

/// Counts the breaks and prints those of one frame in 256. `closing`: at the
/// end of a pass.
pub(super) fn note(frame: u64, mode: i64, closing: bool) {
    static FRAME: AtomicU64 = AtomicU64::new(0);
    static COUNT: AtomicU64 = AtomicU64::new(0);
    static CLOSING: AtomicU64 = AtomicU64::new(0);
    if FRAME.swap(frame, Ordering::Relaxed) != frame {
        let count = COUNT.swap(0, Ordering::Relaxed);
        let ends = CLOSING.swap(0, Ordering::Relaxed);
        if frame % 256 == 0 {
            eprintln!(
                "oldwolf pipe break | frame={frame} mode={mode} breaks since the last frame={count} at the end of a pass={ends}"
            );
        }
    }
    let counter = if closing { &CLOSING } else { &COUNT };
    counter.fetch_add(1, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{Buffer, Placement};
    use ash::vk::{AccessFlags2 as A, PipelineStageFlags2 as S};

    const COVER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_pipe_break_cover.spv"));
    const ROAD: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_pipe_break_road.spv"));
    const GRASS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_pipe_break_grass.spv"));
    const SIZE: u32 = 64;
    const TARGETS: usize = 6;

    #[derive(Clone, Copy, Debug)]
    enum Before {
        Nothing,
        /// The twin, off the screen.
        Twin,
        /// The twin, off the screen, with other write masks.
        TwinOtherMasks,
        /// The twin, on the screen and behind.
        TwinBehind,
    }

    /// Does a pipeline lose its colour after one that is much like it?
    /// `cargo test ... pipe_break_twins -- --ignored --nocapture`
    /// The lines with `next pass` have the twin as the last draw of one pass and
    /// the road as the first of the next, as on the black road of core2-157;
    /// with OLDWOLF_PIPE_BREAK_NEXT set nothing else goes to the card.
    #[test]
    #[ignore = "GPU"]
    fn pipe_break_twins() -> Result<()> {
        let gpu = Gpu::open()?;
        let d = &gpu.device;
        let caps = gpu.eds3_caps;
        eprintln!("eds3={} blend_full={}", gpu.eds3.is_some(), caps.blend_full());
        let extent = vk::Extent3D { width: SIZE, height: SIZE, depth: 1 };
        let image = |format, flags| crate::image::Image::new(&gpu, format, vk::ImageType::TYPE_2D, extent, 1, 1, flags);
        let colors = (0..TARGETS).map(|i| image(if i == 0 { 29 } else { 28 }, 1)).collect::<Result<Vec<_>>>()?;
        let depth = image(20, 2)?;
        let readback = Buffer::new(&gpu, 4096, Placement::Mapped)?;
        // SAFETY: test-owned objects that live as long as the process, each
        // submission waited on.
        unsafe {
            let view = |image: &crate::image::Image| {
                d.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image.image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(image.format)
                        .subresource_range(image.range(image.aspect)),
                    None,
                )
            };
            let views = colors.iter().map(view).collect::<std::result::Result<Vec<_>, _>>()?;
            let depth_view = view(&depth)?;
            let formats: Vec<_> = colors.iter().map(|c| c.format).collect();
            let ranges = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::ALL).size(128)];
            let layout =
                d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges), None)?;
            let module = |bytes: &[u8]| -> Result<vk::ShaderModule> {
                let words = ash::util::read_spv(&mut std::io::Cursor::new(bytes))?;
                Ok(d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?)
            };
            let states = super::super::native::dynamic_states(&gpu, true, caps.blend_full(), false, false);
            let pipeline = |ps: &[u8], name: &std::ffi::CStr| -> Result<vk::Pipeline> {
                let stages = [
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::VERTEX)
                        .module(module(COVER)?)
                        .name(c"cover"),
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::FRAGMENT)
                        .module(module(ps)?)
                        .name(name),
                ];
                let input = vk::PipelineVertexInputStateCreateInfo::default();
                let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                    .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
                let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
                let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
                let samples = vk::PipelineMultisampleStateCreateInfo::default()
                    .rasterization_samples(vk::SampleCountFlags::TYPE_1);
                let all = [vk::PipelineColorBlendAttachmentState::default()
                    .color_write_mask(vk::ColorComponentFlags::RGBA); TARGETS];
                let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&all);
                let depth_state = vk::PipelineDepthStencilStateCreateInfo::default();
                let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&states);
                let mut rendering = vk::PipelineRenderingCreateInfo::default()
                    .color_attachment_formats(&formats)
                    .depth_attachment_format(depth.format)
                    .stencil_attachment_format(depth.format);
                let info = vk::GraphicsPipelineCreateInfo::default()
                    .layout(layout)
                    .stages(&stages)
                    .vertex_input_state(&input)
                    .input_assembly_state(&assembly)
                    .viewport_state(&viewport)
                    .rasterization_state(&raster)
                    .multisample_state(&samples)
                    .color_blend_state(&blend)
                    .depth_stencil_state(&depth_state)
                    .dynamic_state(&dynamic)
                    .push_next(&mut rendering);
                Ok(d.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None).map_err(|(_, e)| e)?[0])
            };
            let road = pipeline(ROAD, c"road")?;
            let grass = pipeline(GRASS, c"grass")?;
            let breaks = PipeBreakCache::default();
            let pool =
                d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)?;
            let area = vk::Rect2D::default().extent(vk::Extent2D { width: SIZE, height: SIZE });
            let between = vk::MemoryBarrier2::default()
                .src_stage_mask(S::ALL_COMMANDS)
                .src_access_mask(A::MEMORY_WRITE)
                .dst_stage_mask(S::ALL_COMMANDS)
                .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE);
            // `passes`: the road opens a pass of its own, after a neutral draw
            // at the end of the one before it or not.
            let run = |before: Before, mode: i64, resend: bool, passes: Option<bool>| -> Result<[u32; TARGETS]> {
                let info = vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1);
                let cmd = d.allocate_command_buffers(&info)?[0];
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
                let mut targets: Vec<_> =
                    colors.iter().map(|c| c.barrier(S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_WRITE, false)).collect();
                targets.push(depth.barrier(
                    S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
                    A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    false,
                ));
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&targets));
                let to = |view| {
                    vk::RenderingAttachmentInfo::default()
                        .image_view(view)
                        .image_layout(vk::ImageLayout::GENERAL)
                        .load_op(vk::AttachmentLoadOp::CLEAR)
                        .store_op(vk::AttachmentStoreOp::STORE)
                };
                let attachments: Vec<_> = views.iter().map(|&v| to(v)).collect();
                let z = to(depth_view);
                d.cmd_begin_rendering(
                    cmd,
                    &vk::RenderingInfo::default()
                        .layer_count(1)
                        .render_area(area)
                        .color_attachments(&attachments)
                        .depth_attachment(&z)
                        .stencil_attachment(&z),
                );
                let size = SIZE as f32;
                let set = |masks: [vk::ColorComponentFlags; TARGETS]| {
                    d.cmd_set_viewport(cmd, 0, &[vk::Viewport::default().width(size).height(size).max_depth(1.0)]);
                    d.cmd_set_scissor(cmd, 0, &[area]);
                    d.cmd_set_primitive_topology(cmd, vk::PrimitiveTopology::TRIANGLE_LIST);
                    d.cmd_set_blend_constants(cmd, &[0.0; 4]);
                    d.cmd_set_stencil_reference(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, 0);
                    d.cmd_set_front_face(cmd, vk::FrontFace::CLOCKWISE);
                    d.cmd_set_depth_bias_enable(cmd, false);
                    d.cmd_set_depth_bias(cmd, 0.0, 0.0, 0.0);
                    d.cmd_set_stencil_test_enable(cmd, true);
                    let keep = vk::StencilOp::KEEP;
                    d.cmd_set_stencil_op(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, keep, keep, keep, vk::CompareOp::ALWAYS);
                    d.cmd_set_stencil_compare_mask(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, 0xff);
                    d.cmd_set_stencil_write_mask(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, 0xff);
                    if gpu.depth_bounds {
                        d.cmd_set_depth_bounds_test_enable(cmd, false);
                        d.cmd_set_depth_bounds(cmd, 0.0, 1.0);
                    }
                    if let Some(eds3) = &gpu.eds3 {
                        if caps.polygon_mode {
                            eds3.cmd_set_polygon_mode(cmd, vk::PolygonMode::FILL);
                        }
                        if caps.sample_mask {
                            eds3.cmd_set_sample_mask(cmd, vk::SampleCountFlags::TYPE_1, &[u32::MAX]);
                        }
                        if caps.alpha_to_coverage {
                            eds3.cmd_set_alpha_to_coverage_enable(cmd, false);
                        }
                    }
                    d.cmd_set_cull_mode(cmd, vk::CullModeFlags::NONE);
                    d.cmd_set_depth_test_enable(cmd, true);
                    d.cmd_set_depth_write_enable(cmd, true);
                    d.cmd_set_depth_compare_op(cmd, vk::CompareOp::GREATER_OR_EQUAL);
                    if let Some(eds3) = gpu.eds3.as_ref().filter(|_| caps.blend_full()) {
                        eds3.cmd_set_color_blend_enable(cmd, 0, &[vk::FALSE; TARGETS]);
                        eds3.cmd_set_color_blend_equation(cmd, 0, &[vk::ColorBlendEquationEXT::default(); TARGETS]);
                        eds3.cmd_set_color_write_mask(cmd, 0, &masks);
                    }
                };
                let masks = [15, 15, 15, 15, 3, 0].map(vk::ColorComponentFlags::from_raw);
                let draw = |x: f32| {
                    let at: Vec<u8> = [x, 0.0, 0.0, 0.0f32].iter().flat_map(|v| v.to_le_bytes()).collect();
                    d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::ALL, 0, &at);
                    d.cmd_draw(cmd, 3, 1, 0, 0);
                };
                if !matches!(before, Before::Nothing) {
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, grass);
                    set(if matches!(before, Before::TwinOtherMasks) {
                        [vk::ColorComponentFlags::RGBA; TARGETS]
                    } else {
                        masks
                    });
                    draw(if matches!(before, Before::TwinBehind) { 0.0 } else { 100.0 });
                    if (1..=3).contains(&mode) {
                        let pipe = breaks.get(&gpu, layout, &formats, depth.format, depth.format, mode == 3).unwrap();
                        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
                        d.cmd_draw(cmd, if mode == 1 { 3 } else { 0 }, 1, 0, 0);
                    }
                    if let Some(close) = passes {
                        if close {
                            let pipe = breaks.get(&gpu, layout, &formats, depth.format, depth.format, false).unwrap();
                            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
                            d.cmd_draw(cmd, 3, 1, 0, 0);
                        }
                        d.cmd_end_rendering(cmd);
                        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&[between]));
                        let again: Vec<_> = attachments.iter().map(|a| a.load_op(vk::AttachmentLoadOp::LOAD)).collect();
                        let z = z.load_op(vk::AttachmentLoadOp::LOAD);
                        d.cmd_begin_rendering(
                            cmd,
                            &vk::RenderingInfo::default()
                                .layer_count(1)
                                .render_area(area)
                                .color_attachments(&again)
                                .depth_attachment(&z)
                                .stencil_attachment(&z),
                        );
                    }
                }
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, road);
                if resend || !matches!(before, Before::Twin | Before::TwinBehind) {
                    set(masks);
                }
                // Without a neutral pipeline: one state is set to something
                // else and back, so the driver takes it for new.
                if let Some(eds3) = gpu.eds3.as_ref().filter(|_| caps.blend_full()) {
                    match mode {
                        4 => {
                            eds3.cmd_set_color_write_mask(cmd, 0, &[vk::ColorComponentFlags::R; TARGETS]);
                            eds3.cmd_set_color_write_mask(cmd, 0, &masks);
                        }
                        5 => {
                            eds3.cmd_set_color_blend_enable(cmd, 0, &[vk::TRUE; TARGETS]);
                            eds3.cmd_set_color_blend_enable(cmd, 0, &[vk::FALSE; TARGETS]);
                        }
                        6 => {
                            d.cmd_set_depth_write_enable(cmd, false);
                            d.cmd_set_depth_write_enable(cmd, true);
                        }
                        _ => {}
                    }
                }
                draw(0.0);
                d.cmd_end_rendering(cmd);
                let done: Vec<_> = colors.iter().map(|c| c.barrier(S::COPY, A::TRANSFER_READ, true)).collect();
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&done));
                for (i, c) in colors.iter().enumerate() {
                    let region = vk::BufferImageCopy::default()
                        .buffer_offset(i as u64 * 4)
                        .image_subresource(
                            vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1),
                        )
                        .image_offset(vk::Offset3D { x: 32, y: 32, z: 0 })
                        .image_extent(vk::Extent3D { width: 1, height: 1, depth: 1 });
                    d.cmd_copy_image_to_buffer(cmd, c.image, vk::ImageLayout::GENERAL, readback.handle, &[region]);
                }
                d.end_command_buffer(cmd)?;
                let list = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&list)], vk::Fence::null())?;
                d.queue_wait_idle(gpu.queue)?;
                Ok(readback.coherent_address().unwrap().as_ptr().cast::<[u32; TARGETS]>().read())
            };
            let right = run(Before::Nothing, 0, true, None)?;
            assert_ne!(right[0], 0);
            let only_next = std::env::var_os("OLDWOLF_PIPE_BREAK_NEXT").is_some();
            for before in [Before::Twin, Before::TwinBehind, Before::TwinOtherMasks] {
                for (mode, resend) in [(0, false), (0, true), (1, true), (2, true), (3, false), (4, false), (5, false), (6, false)] {
                    if only_next {
                        break;
                    }
                    let got = run(before, mode, resend, None)?;
                    eprintln!(
                        "pipe break | before={before:?} mode={mode} resend={resend} {} {got:08x?}",
                        if got == right { "right" } else { "WRONG" }
                    );
                }
                for (close, resend) in [(false, false), (false, true), (true, true)] {
                    let got = run(before, 0, resend, Some(close))?;
                    eprintln!(
                        "pipe break | next pass before={before:?} neutral at the end={close} resend={resend} {} {got:08x?}",
                        if got == right { "right" } else { "WRONG" }
                    );
                }
            }
            eprintln!("pipe break | right={right:08x?}");
        }
        Ok(())
    }
}
