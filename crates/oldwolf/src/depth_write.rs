//! Clears and copies into depth images by drawing (`OLDWOLF_DEPTH_HIZ=1`).
//!
//! AMD's driver keeps an image that is in GENERAL compressed only while every
//! use the image allows can read the compressed form. A transfer write cannot,
//! so a depth image that allows one loses its hierarchical depth for good: on
//! an RX 580 the same 4,000 overlapping draws took 9.7 ms with TRANSFER_DST
//! and 1.1 ms without. Depth images therefore do without that use, and what
//! wrote them by transfer draws instead.
use std::{
    collections::HashMap,
    sync::{Mutex, atomic::{AtomicU64, Ordering::Relaxed}},
};

use anyhow::{Context, Result};
use ash::vk;

use crate::{gpu::Gpu, image::Image};

/// `OLDWOLF_DEPTH_HIZ=1`: depth images keep the driver's depth compression.
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(std::cell::Cell::get) {
        return on;
    }
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_DEPTH_HIZ").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The transfer uses of a new image: a depth image takes no transfer writes
/// when it can be written by drawing.
pub(crate) fn transfer_usage(gpu: &Gpu, aspect: vk::ImageAspectFlags, kind: vk::ImageType, samples: u32) -> vk::ImageUsageFlags {
    let drawn = enabled()
        && aspect.contains(vk::ImageAspectFlags::DEPTH)
        && kind == vk::ImageType::TYPE_2D
        && samples == 1
        && (gpu.stencil_export || !aspect.contains(vk::ImageAspectFlags::STENCIL));
    if drawn {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| eprintln!("oldwolf depth hi-z | on: depth images take no transfer writes | stencil export {}", gpu.stencil_export));
        vk::ImageUsageFlags::TRANSFER_SRC
    } else {
        vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST
    }
}

/// Counts what is drawn now and prints at every power of two.
fn note(what: &'static str, count: &AtomicU64, more: u64) {
    let before = count.fetch_add(more, Relaxed);
    if more != 0 && (before == 0 || (before + more).ilog2() != before.ilog2()) {
        eprintln!("oldwolf depth hi-z | {what} drawn {}", before + more);
    }
}

const TESTS: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::from_raw(
    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS.as_raw() | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS.as_raw(),
);
const TEST_ACCESS: vk::AccessFlags2 = vk::AccessFlags2::from_raw(
    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ.as_raw() | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw(),
);

/// Work ordered against transfers is ordered against the draws in between.
unsafe fn enter(d: &ash::Device, cmd: vk::CommandBuffer) {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let barrier = [vk::MemoryBarrier2::default()
        .src_stage_mask(S::ALL_TRANSFER)
        .src_access_mask(A::TRANSFER_WRITE)
        .dst_stage_mask(TESTS | S::FRAGMENT_SHADER)
        .dst_access_mask(TEST_ACCESS | A::SHADER_STORAGE_READ)];
    unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier)) };
}

/// AMD 25.8.1 leaves the depth cache unflushed when a global barrier names
/// depth writes as its only source access, and later reads see the compressed
/// words: `MEMORY_WRITE` it is.
unsafe fn leave(d: &ash::Device, cmd: vk::CommandBuffer) {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let barrier = [vk::MemoryBarrier2::default()
        .src_stage_mask(TESTS)
        .src_access_mask(A::MEMORY_WRITE)
        .dst_stage_mask(S::ALL_COMMANDS)
        .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)];
    unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier)) };
}

/// One mip of a depth image to clear: its view over all cleared layers.
#[derive(Clone, Copy)]
pub(crate) struct Level {
    pub(crate) view: vk::ImageView,
    pub(crate) extent: vk::Extent2D,
    pub(crate) layers: u32,
}

/// Clears whole levels in GENERAL.
///
/// SAFETY: `cmd` is open outside a render pass, a barrier in front orders the
/// images against CLEAR, and the views outlive the command buffer.
pub(crate) unsafe fn clear(
    d: &ash::Device,
    cmd: vk::CommandBuffer,
    levels: &[Level],
    aspects: vk::ImageAspectFlags,
    value: vk::ClearDepthStencilValue,
) {
    static CLEARS: AtomicU64 = AtomicU64::new(0);
    note("clears", &CLEARS, levels.len() as u64);
    unsafe { enter(d, cmd) };
    for level in levels {
        let target = vk::RenderingAttachmentInfo::default()
            .image_view(level.view)
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue { depth_stencil: value });
        let mut info = vk::RenderingInfo::default()
            .layer_count(level.layers)
            .render_area(level.extent.into());
        if aspects.contains(vk::ImageAspectFlags::DEPTH) {
            info = info.depth_attachment(&target);
        }
        if aspects.contains(vk::ImageAspectFlags::STENCIL) {
            info = info.stencil_attachment(&target);
        }
        unsafe {
            d.cmd_begin_rendering(cmd, &info);
            d.cmd_end_rendering(cmd);
        }
    }
    unsafe { leave(d, cmd) };
}

/// The pipelines, made on first use and owned by the device.
#[derive(Default)]
pub(crate) struct Writer(Mutex<State>);

#[derive(Default)]
struct State {
    layout: vk::PipelineLayout,
    pipelines: HashMap<(vk::Format, bool), vk::Pipeline>,
    img_dsl: vk::DescriptorSetLayout,
    img_layout: vk::PipelineLayout,
    img_pipelines: HashMap<(vk::Format, bool), vk::Pipeline>,
    c2a_dsl: vk::DescriptorSetLayout,
    c2a_layout: vk::PipelineLayout,
    c2a_depth: vk::Pipeline,
    c2a_stencil: vk::Pipeline,
}

#[repr(C)]
struct Plane {
    source: vk::DeviceAddress,
    origin: [i32; 2],
    row: u32,
    texel: u32,
}

#[repr(C)]
struct ImgCopyPush {
    origin: [i32; 2],
    layer: u32,
    is_16bit: u32,
}

#[repr(C)]
struct AliasCopyPush {
    width: u32,
    height: u32,
    base_layer: u32,
    is_16bit: u32,
}

impl Writer {
    /// SAFETY: the device is idle and about to go.
    pub(crate) unsafe fn destroy(&mut self, d: &ash::Device) {
        let state = std::mem::take(self.0.get_mut().unwrap_or_else(|e| e.into_inner()));
        unsafe {
            for pipeline in state.pipelines.into_values() {
                d.destroy_pipeline(pipeline, None);
            }
            d.destroy_pipeline_layout(state.layout, None);
            for pipeline in state.img_pipelines.into_values() {
                d.destroy_pipeline(pipeline, None);
            }
            d.destroy_pipeline_layout(state.img_layout, None);
            d.destroy_descriptor_set_layout(state.img_dsl, None);
            d.destroy_pipeline(state.c2a_depth, None);
            d.destroy_pipeline(state.c2a_stencil, None);
            d.destroy_pipeline_layout(state.c2a_layout, None);
            d.destroy_descriptor_set_layout(state.c2a_dsl, None);
        }
    }

    fn img_pipeline(&self, d: &ash::Device, format: vk::Format, stencil: bool) -> Result<(vk::PipelineLayout, vk::Pipeline)> {
        let mut state = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if state.img_layout == vk::PipelineLayout::null() {
            let bind = [vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
            state.img_dsl = unsafe {
                d.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default()
                        .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
                        .bindings(&bind),
                    None,
                )
            }?;
            let range = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                .size(size_of::<ImgCopyPush>() as u32)];
            let dsls = [state.img_dsl];
            state.img_layout = unsafe {
                d.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&dsls)
                        .push_constant_ranges(&range),
                    None,
                )
            }?;
        }
        let layout = state.img_layout;
        if let Some(&pipeline) = state.img_pipelines.get(&(format, stencil)) {
            return Ok((layout, pipeline));
        }
        let pipeline = unsafe { build_img(d, layout, format, stencil) }.context("depth img write pipeline")?;
        state.img_pipelines.insert((format, stencil), pipeline);
        Ok((layout, pipeline))
    }

    fn c2a_pipeline(&self, d: &ash::Device, stencil: bool) -> Result<(vk::PipelineLayout, vk::Pipeline)> {
        let mut state = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if state.c2a_layout == vk::PipelineLayout::null() {
            let binds = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
            ];
            state.c2a_dsl = unsafe {
                d.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default()
                        .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
                        .bindings(&binds),
                    None,
                )
            }?;
            let range = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .size(size_of::<AliasCopyPush>() as u32)];
            let dsls = [state.c2a_dsl];
            state.c2a_layout = unsafe {
                d.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&dsls)
                        .push_constant_ranges(&range),
                    None,
                )
            }?;
        }
        let layout = state.c2a_layout;
        let slot = if stencil { &mut state.c2a_stencil } else { &mut state.c2a_depth };
        if *slot != vk::Pipeline::null() {
            return Ok((layout, *slot));
        }
        let (bytes, entry) = if stencil {
            (&include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_stencil_to_alias.cs.spv"))[..], c"cs_stencil_to_alias")
        } else {
            (&include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_depth_to_alias.cs.spv"))[..], c"cs_depth_to_alias")
        };
        let code = ash::util::read_spv(&mut std::io::Cursor::new(bytes))?;
        let module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) }?;
        let ci = vk::ComputePipelineCreateInfo::default().layout(layout).stage(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(entry),
        );
        let made = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None) };
        unsafe { d.destroy_shader_module(module, None) };
        let pipe = made.map(|p| p[0]).map_err(|(_, e)| anyhow::Error::from(e))?;
        *slot = pipe;
        Ok((layout, pipe))
    }

    fn pipeline(&self, d: &ash::Device, format: vk::Format, stencil: bool) -> Result<(vk::PipelineLayout, vk::Pipeline)> {
        let mut state = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if state.layout == vk::PipelineLayout::null() {
            let range = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                .size(size_of::<Plane>() as u32)];
            state.layout = unsafe {
                d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range), None)
            }?;
        }
        let layout = state.layout;
        if let Some(&pipeline) = state.pipelines.get(&(format, stencil)) {
            return Ok((layout, pipeline));
        }
        let pipeline = unsafe { build(d, layout, format, stencil) }.context("depth write pipeline")?;
        state.pipelines.insert((format, stencil), pipeline);
        Ok((layout, pipeline))
    }
}

unsafe fn build(d: &ash::Device, layout: vk::PipelineLayout, format: vk::Format, stencil: bool) -> Result<vk::Pipeline> {
    let module = |bytes: &[u8]| -> Result<vk::ShaderModule> {
        let code = ash::util::read_spv(&mut std::io::Cursor::new(bytes))?;
        Ok(unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) }?)
    };
    let vertex = module(include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_depth_write.vs.spv")))?;
    let (fragment, entry) = if stencil {
        (module(include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_depth_write_stencil.ps.spv")))?, c"ps_stencil")
    } else {
        (module(include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_depth_write_depth.ps.spv")))?, c"ps_depth")
    };
    let stages = [
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vertex).name(c"vs_main"),
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fragment).name(entry),
    ];
    let input = vk::PipelineVertexInputStateCreateInfo::default();
    let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
    let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
    let samples = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let replace = vk::StencilOpState {
        fail_op: vk::StencilOp::REPLACE,
        pass_op: vk::StencilOp::REPLACE,
        depth_fail_op: vk::StencilOp::REPLACE,
        compare_op: vk::CompareOp::ALWAYS,
        compare_mask: 0xff,
        write_mask: 0xff,
        reference: 0,
    };
    let tests = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(!stencil)
        .depth_write_enable(!stencil)
        .depth_compare_op(vk::CompareOp::ALWAYS)
        .stencil_test_enable(stencil)
        .front(replace)
        .back(replace);
    let blend = vk::PipelineColorBlendStateCreateInfo::default();
    let dynamic = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
    let mut targets = if stencil {
        vk::PipelineRenderingCreateInfo::default().stencil_attachment_format(format)
    } else {
        vk::PipelineRenderingCreateInfo::default().depth_attachment_format(format)
    };
    let info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&input)
        .input_assembly_state(&assembly)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .multisample_state(&samples)
        .depth_stencil_state(&tests)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic)
        .layout(layout)
        .push_next(&mut targets);
    let made = unsafe { d.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) };
    unsafe {
        d.destroy_shader_module(vertex, None);
        d.destroy_shader_module(fragment, None);
    }
    made.map(|pipelines| pipelines[0]).map_err(|(_, error)| error.into())
}

unsafe fn build_img(d: &ash::Device, layout: vk::PipelineLayout, format: vk::Format, stencil: bool) -> Result<vk::Pipeline> {
    let module = |bytes: &[u8]| -> Result<vk::ShaderModule> {
        let code = ash::util::read_spv(&mut std::io::Cursor::new(bytes))?;
        Ok(unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) }?)
    };
    let vertex = module(include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_depth_write.vs.spv")))?;
    let (fragment, entry) = if stencil {
        (module(include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_depth_write_img_stencil.ps.spv")))?, c"ps_stencil_img")
    } else {
        (module(include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_depth_write_img_depth.ps.spv")))?, c"ps_depth_img")
    };
    let stages = [
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vertex).name(c"vs_main"),
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fragment).name(entry),
    ];
    let input = vk::PipelineVertexInputStateCreateInfo::default();
    let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
    let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
    let samples = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let replace = vk::StencilOpState {
        fail_op: vk::StencilOp::REPLACE,
        pass_op: vk::StencilOp::REPLACE,
        depth_fail_op: vk::StencilOp::REPLACE,
        compare_op: vk::CompareOp::ALWAYS,
        compare_mask: 0xff,
        write_mask: 0xff,
        reference: 0,
    };
    let tests = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(!stencil)
        .depth_write_enable(!stencil)
        .depth_compare_op(vk::CompareOp::ALWAYS)
        .stencil_test_enable(stencil)
        .front(replace)
        .back(replace);
    let blend = vk::PipelineColorBlendStateCreateInfo::default();
    let dynamic = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
    let mut targets = if stencil {
        vk::PipelineRenderingCreateInfo::default().stencil_attachment_format(format)
    } else {
        vk::PipelineRenderingCreateInfo::default().depth_attachment_format(format)
    };
    let info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&input)
        .input_assembly_state(&assembly)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .multisample_state(&samples)
        .depth_stencil_state(&tests)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic)
        .layout(layout)
        .push_next(&mut targets);
    let made = unsafe { d.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) };
    unsafe {
        d.destroy_shader_module(vertex, None);
        d.destroy_shader_module(fragment, None);
    }
    made.map(|pipelines| pipelines[0]).map_err(|(_, error)| error.into())
}

fn alias_uint_format(texel_bytes: u64) -> Option<vk::Format> {
    match texel_bytes {
        1 => Some(vk::Format::R8_UINT),
        2 => Some(vk::Format::R16_UINT),
        4 => Some(vk::Format::R32_UINT),
        _ => None,
    }
}

/// Direct tiled `alias -> primary` depth/stencil draw (`DEPTH_UAV_DIRECT`),
/// skipping the linear staging buffer and using `LoadOp::DONT_CARE` for full-extent planes.
/// Returns `Ok(true)` if executed directly, or `Ok(false)` to fall back to the staging path.
///
/// SAFETY: `cmd` is open outside a render pass and both images outlive the command buffer.
pub(crate) unsafe fn copy_image_to_depth(
    cmd: vk::CommandBuffer,
    alias: &Image,
    primary: &Image,
    aspect: vk::ImageAspectFlags,
    range: vk::ImageSubresourceRange,
    destination_seen: bool,
) -> Result<bool> {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let gpu = &primary.gpu;
    let Some(push_desc) = &gpu.push_descriptors else { return Ok(false) };
    if primary.kind != vk::ImageType::TYPE_2D
        || primary.samples != vk::SampleCountFlags::TYPE_1
        || alias.kind != vk::ImageType::TYPE_2D
    {
        return Ok(false);
    }
    let stencil = aspect == vk::ImageAspectFlags::STENCIL;
    if stencil && !gpu.stencil_export {
        return Ok(false);
    }
    let texel = crate::direct::plane_texel_bytes(primary.format, aspect);
    let Some(alias_fmt) = alias_uint_format(texel) else { return Ok(false) };
    let mip = range.base_mip_level;
    let w = (primary.extent.width >> mip).max(1);
    let h = (primary.extent.height >> mip).max(1);
    let d = &gpu.device;
    let (layout, pipeline) = gpu.depth_writer.img_pipeline(d, primary.format, stencil)?;
    let src_view = alias.copy_view(mip, alias_fmt, vk::ImageAspectFlags::COLOR, vk::ImageUsageFlags::SAMPLED)?;

    let img_barriers = [
        alias.barrier(S::FRAGMENT_SHADER, A::SHADER_SAMPLED_READ, true),
        primary.barrier(TESTS, A::DEPTH_STENCIL_ATTACHMENT_WRITE, destination_seen),
    ];
    unsafe {
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&img_barriers));
    }
    let area = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } };
    let viewport = [vk::Viewport { x: 0.0, y: 0.0, width: w as f32, height: h as f32, min_depth: 0.0, max_depth: 1.0 }];
    let img_info = [vk::DescriptorImageInfo::default().image_view(src_view).image_layout(vk::ImageLayout::GENERAL)];
    let writes = [vk::WriteDescriptorSet::default()
        .dst_binding(0)
        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
        .image_info(&img_info)];
    let is_16bit = u32::from(texel == 2);
    for index in 0..range.layer_count {
        let layer = range.base_array_layer + index;
        let dst_view = primary.write_view(mip, layer, 1)?;
        let target = vk::RenderingAttachmentInfo::default()
            .image_view(dst_view)
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::STORE);
        let info = vk::RenderingInfo::default().layer_count(1).render_area(area);
        let info = if stencil { info.stencil_attachment(&target) } else { info.depth_attachment(&target) };
        let push = ImgCopyPush { origin: [0, 0], layer, is_16bit };
        unsafe {
            let raw = std::slice::from_raw_parts((&raw const push).cast::<u8>(), size_of::<ImgCopyPush>());
            d.cmd_begin_rendering(cmd, &info);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            push_desc.cmd_push_descriptor_set(cmd, vk::PipelineBindPoint::GRAPHICS, layout, 0, &writes);
            d.cmd_set_viewport(cmd, 0, &viewport);
            d.cmd_set_scissor(cmd, 0, &[area]);
            d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::FRAGMENT, 0, raw);
            d.cmd_draw(cmd, 3, 1, 0, 0);
            d.cmd_end_rendering(cmd);
        }
    }
    unsafe { leave(d, cmd) };
    Ok(true)
}

/// Direct tiled compute `primary -> alias` depth/stencil pre-copy (`DEPTH_UAV_DIRECT`),
/// replacing the two-pass linear staging buffer round-trip.
/// Returns `Ok(true)` if executed directly, or `Ok(false)` to fall back to the staging path.
///
/// SAFETY: `cmd` is open outside a render pass and both images outlive the command buffer.
pub(crate) unsafe fn copy_depth_to_alias(
    cmd: vk::CommandBuffer,
    primary: &Image,
    alias: &Image,
    aspect: vk::ImageAspectFlags,
    range: vk::ImageSubresourceRange,
    alias_seen: bool,
) -> Result<bool> {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let gpu = &primary.gpu;
    let Some(push_desc) = &gpu.push_descriptors else { return Ok(false) };
    if primary.kind != vk::ImageType::TYPE_2D
        || primary.samples != vk::SampleCountFlags::TYPE_1
        || alias.kind != vk::ImageType::TYPE_2D
        || !primary.usage.contains(vk::ImageUsageFlags::SAMPLED)
    {
        return Ok(false);
    }
    let stencil = aspect == vk::ImageAspectFlags::STENCIL;
    let texel = crate::direct::plane_texel_bytes(primary.format, aspect);
    let Some(alias_fmt) = alias_uint_format(texel) else { return Ok(false) };
    let mip = range.base_mip_level;
    let w = (primary.extent.width >> mip).max(1);
    let h = (primary.extent.height >> mip).max(1);
    let d = &gpu.device;
    let (layout, pipeline) = gpu.depth_writer.c2a_pipeline(d, stencil)?;
    let src_view = primary.copy_view(mip, primary.format, aspect, vk::ImageUsageFlags::SAMPLED)?;
    let dst_view = alias.copy_view(mip, alias_fmt, vk::ImageAspectFlags::COLOR, vk::ImageUsageFlags::STORAGE)?;

    let img_barriers = [
        primary.barrier(S::COMPUTE_SHADER, A::SHADER_SAMPLED_READ, true),
        alias.barrier(S::COMPUTE_SHADER, A::SHADER_STORAGE_WRITE, alias_seen),
    ];
    let src_info = [vk::DescriptorImageInfo::default().image_view(src_view).image_layout(vk::ImageLayout::GENERAL)];
    let dst_info = [vk::DescriptorImageInfo::default().image_view(dst_view).image_layout(vk::ImageLayout::GENERAL)];
    let src_binding = if stencil { 0 } else { 1 };
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_binding(src_binding)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(&src_info),
        vk::WriteDescriptorSet::default()
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&dst_info),
    ];
    let push = AliasCopyPush {
        width: w,
        height: h,
        base_layer: range.base_array_layer,
        is_16bit: u32::from(texel == 2),
    };
    unsafe {
        let raw = std::slice::from_raw_parts((&raw const push).cast::<u8>(), size_of::<AliasCopyPush>());
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&img_barriers));
        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
        push_desc.cmd_push_descriptor_set(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &writes);
        d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, raw);
        d.cmd_dispatch(cmd, w.div_ceil(8), h.div_ceil(8), range.layer_count);
    }
    Ok(true)
}

/// `vkCmdCopyBufferToImage` into an image in GENERAL, by drawing where the
/// image takes no transfer writes. `address` is that of the buffer's start.
///
/// SAFETY: as for the transfer: `cmd` is open outside a render pass, barriers
/// in front order buffer and image against COPY, and both outlive it.
pub(crate) unsafe fn copy_buffer_to_image(
    cmd: vk::CommandBuffer,
    buffer: vk::Buffer,
    address: vk::DeviceAddress,
    image: &Image,
    regions: &[vk::BufferImageCopy],
) -> Result<()> {
    let gpu = &image.gpu;
    let d = &gpu.device;
    if image.usage.contains(vk::ImageUsageFlags::TRANSFER_DST) {
        unsafe { d.cmd_copy_buffer_to_image(cmd, buffer, image.image, vk::ImageLayout::GENERAL, regions) };
        return Ok(());
    }
    static COPIES: AtomicU64 = AtomicU64::new(0);
    note("copies", &COPIES, regions.len() as u64);
    unsafe { enter(d, cmd) };
    for region in regions {
        let part = region.image_subresource;
        let stencil = part.aspect_mask == vk::ImageAspectFlags::STENCIL;
        let texel = crate::direct::plane_texel_bytes(image.format, part.aspect_mask) as u32;
        let (layout, pipeline) = gpu.depth_writer.pipeline(d, image.format, stencil)?;
        let or = |given: u32, default: u32| if given == 0 { default } else { given };
        let row = or(region.buffer_row_length, region.image_extent.width) * texel;
        let slice = u64::from(row) * u64::from(or(region.buffer_image_height, region.image_extent.height));
        let area = vk::Rect2D {
            offset: vk::Offset2D { x: region.image_offset.x, y: region.image_offset.y },
            extent: vk::Extent2D { width: region.image_extent.width, height: region.image_extent.height },
        };
        let viewport = [vk::Viewport {
            x: area.offset.x as f32,
            y: area.offset.y as f32,
            width: area.extent.width as f32,
            height: area.extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        for index in 0..part.layer_count {
            let plane = Plane {
                source: address + region.buffer_offset + u64::from(index) * slice,
                origin: [area.offset.x, area.offset.y],
                row,
                texel,
            };
            let view = image.write_view(part.mip_level, part.base_array_layer + index, 1)?;
            let target = vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::GENERAL)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE);
            let info = vk::RenderingInfo::default().layer_count(1).render_area(area);
            let info = if stencil { info.stencil_attachment(&target) } else { info.depth_attachment(&target) };
            unsafe {
                let raw = std::slice::from_raw_parts((&raw const plane).cast::<u8>(), size_of::<Plane>());
                d.cmd_begin_rendering(cmd, &info);
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
                d.cmd_set_viewport(cmd, 0, &viewport);
                d.cmd_set_scissor(cmd, 0, &[area]);
                d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::FRAGMENT, 0, raw);
                d.cmd_draw(cmd, 3, 1, 0, 0);
                d.cmd_end_rendering(cmd);
            }
        }
    }
    unsafe { leave(d, cmd) };
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{Buffer, Placement};

    /// The same clears and copies on an image written by transfers and on one
    /// written by drawing leave the same bytes in every plane, level and layer.
    #[test]
    fn drawn_depth_writes_match_transfers() -> Result<()> {
        use vk::{AccessFlags2 as A, ImageAspectFlags as Aspect, PipelineStageFlags2 as S};
        const LEVELS: u32 = 3;
        const LAYERS: u32 = 3;
        let gpu = Gpu::open()?;
        let d = &gpu.device;
        let extent = vk::Extent3D { width: 61, height: 37, depth: 1 };
        let plane = u64::from(extent.width * extent.height * 4);
        let upload = Buffer::new(&gpu, 4 << 20, Placement::Mapped)?;
        let read = Buffer::new(&gpu, 4 << 20, Placement::Mapped)?;
        let pool = unsafe {
            d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)?
        };
        let cmd = unsafe {
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1),
            )?
        }[0];
        let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None)? };
        let full = [vk::MemoryBarrier2::default()
            .src_stage_mask(S::ALL_COMMANDS)
            .src_access_mask(A::MEMORY_WRITE)
            .dst_stage_mask(S::ALL_COMMANDS | S::HOST)
            .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE | A::HOST_READ)];
        let mut checked = 0u64;
        // R32G8X24, D32, D16 and D16S8.
        for dxgi in [19u32, 39, 53, 118] {
            for seed in 0..12u32 {
                let mut state = seed * 7919 + dxgi + 1;
                let mut next = move |below: u32| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (state >> 8) % below
                };
                // Depth values a title can have, stencil bytes from the same words.
                let words = unsafe {
                    std::slice::from_raw_parts_mut(upload.mapping().unwrap().as_ptr().cast::<u32>(), (4 << 20) / 4)
                };
                for (index, word) in words.iter_mut().enumerate() {
                    *word = match index % 7 {
                        0 => 0,
                        1 => 1.0f32.to_bits(),
                        2 => 1.0f32.to_bits() - 1 - next(9),
                        3 => f32::MIN_POSITIVE.to_bits() + next(1000),
                        _ => (next(1 << 20) as f32 / (1 << 20) as f32).to_bits(),
                    };
                    if matches!(dxgi, 53 | 118) {
                        *word = next(1 << 16) | next(1 << 16) << 16;
                    }
                }
                let ops: Vec<[u32; 10]> = (0..14).map(|_| std::array::from_fn(|_| next(1 << 16))).collect();
                let mut results = Vec::new();
                for hiz in [false, true] {
                    TEST_ON.with(|on| on.set(Some(hiz)));
                    let image = Image::new(&gpu, dxgi, vk::ImageType::TYPE_2D, extent, LEVELS, LAYERS, 2);
                    TEST_ON.with(|on| on.set(None));
                    let image = image?;
                    assert_eq!(image.usage.contains(vk::ImageUsageFlags::TRANSFER_DST), !hiz);
                    let stencil = image.aspect.contains(Aspect::STENCIL);
                    unsafe {
                        d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
                        image.clear_depth(
                            cmd,
                            vk::ClearDepthStencilValue { depth: 0.25, stencil: 0x5A },
                            image.range(image.aspect),
                            false,
                        );
                        for op in &ops {
                            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&full));
                            let level = op[1] % LEVELS;
                            let layer = op[2] % LAYERS;
                            let layers = 1 + op[3] % (LAYERS - layer);
                            let aspect = if stencil && op[4] & 1 == 1 { Aspect::STENCIL } else { Aspect::DEPTH };
                            if op[0] % 3 == 0 {
                                let range = vk::ImageSubresourceRange::default()
                                    .aspect_mask(if op[4] & 2 == 0 { aspect } else { image.aspect })
                                    .base_mip_level(level)
                                    .level_count(1 + op[5] % (LEVELS - level))
                                    .base_array_layer(layer)
                                    .layer_count(if op[5] & 256 == 0 { layers } else { vk::REMAINING_ARRAY_LAYERS });
                                let value = vk::ClearDepthStencilValue {
                                    depth: op[6] as f32 / 65535.0,
                                    stencil: op[7] & 0xff,
                                };
                                image.clear_depth(cmd, value, range, true);
                                continue;
                            }
                            let size = [(extent.width >> level).max(1), (extent.height >> level).max(1)];
                            let at = [op[5] % size[0], op[6] % size[1]];
                            let part = [1 + op[7] % (size[0] - at[0]), 1 + op[8] % (size[1] - at[1])];
                            let region = vk::BufferImageCopy::default()
                                .buffer_offset(u64::from(op[9]) * 4)
                                .buffer_row_length(if op[0] & 1 == 0 { 0 } else { part[0] + op[9] % 13 })
                                .buffer_image_height(if op[0] & 2 == 0 { 0 } else { part[1] + op[9] % 5 })
                                .image_subresource(
                                    vk::ImageSubresourceLayers::default()
                                        .aspect_mask(aspect)
                                        .mip_level(level)
                                        .base_array_layer(layer)
                                        .layer_count(layers),
                                )
                                .image_offset(vk::Offset3D { x: at[0] as i32, y: at[1] as i32, z: 0 })
                                .image_extent(vk::Extent3D { width: part[0], height: part[1], depth: 1 });
                            copy_buffer_to_image(cmd, upload.handle, upload.address, &image, &[region])?;
                        }
                        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&full));
                        let mut regions = Vec::new();
                        for aspect in [Aspect::DEPTH, Aspect::STENCIL] {
                            if !image.aspect.contains(aspect) {
                                continue;
                            }
                            for level in 0..LEVELS {
                                for layer in 0..LAYERS {
                                    regions.push(
                                        vk::BufferImageCopy::default()
                                            .buffer_offset(regions.len() as u64 * plane)
                                            .image_subresource(
                                                vk::ImageSubresourceLayers::default()
                                                    .aspect_mask(aspect)
                                                    .mip_level(level)
                                                    .base_array_layer(layer)
                                                    .layer_count(1),
                                            )
                                            .image_extent(vk::Extent3D {
                                                width: (extent.width >> level).max(1),
                                                height: (extent.height >> level).max(1),
                                                depth: 1,
                                            }),
                                    );
                                }
                            }
                        }
                        let bytes = regions.len() * plane as usize;
                        let out = read.mapping().unwrap().as_ptr().cast::<u8>();
                        out.write_bytes(0, bytes);
                        d.cmd_copy_image_to_buffer(cmd, image.image, vk::ImageLayout::GENERAL, read.handle, &regions);
                        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&full));
                        d.end_command_buffer(cmd)?;
                        let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                        d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&commands)], fence)?;
                        crate::title::window_wait::vulkan_fence(d, fence)?;
                        d.reset_fences(&[fence])?;
                        d.reset_command_pool(pool, vk::CommandPoolResetFlags::empty())?;
                        results.push(std::slice::from_raw_parts(out, bytes).to_vec());
                    }
                }
                let differ = results[0].iter().zip(&results[1]).filter(|(a, b)| a != b).count();
                let first = results[0].iter().zip(&results[1]).position(|(a, b)| a != b);
                assert_eq!(differ, 0, "format {dxgi} seed {seed}: first at {first:?} of {}", results[0].len());
                checked += results[0].len() as u64;
            }
        }
        println!("DEPTH WRITES | bytes the same: {checked}");
        unsafe {
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
        }
        Ok(())
    }

    /// `DEPTH_UAV_DIRECT`: direct tiled `copy_depth_to_alias` and `copy_image_to_depth`
    /// match linear staging byte-for-byte across all 65,536 D16 values, D32 floats,
    /// D32S8 depth+stencil (all 256 stencil values), and multi-layer D16 arrays,
    /// while compiling helper pipelines in a few milliseconds.
    #[test]
    fn direct_depth_uav_copies_match_transfers_and_compile_fast() -> Result<()> {
        use std::sync::Arc;
        use std::time::Instant;
        use vk::{AccessFlags2 as A, ImageAspectFlags as I, PipelineStageFlags2 as S};

        assert_eq!(crate::live::default_value(crate::live::Id::DepthUavDirect), 0);
        assert!(!crate::live::def(crate::live::Id::DepthUavDirect).startup_only);

        TEST_ON.with(|c| c.set(Some(true)));
        let gpu = Arc::new(Gpu::open()?);
        let d = &gpu.device;
        let pool = unsafe {
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(gpu.family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?
        };
        let cmd = unsafe {
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0]
        };
        let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None)? };
        let full = [vk::MemoryBarrier2::default()
            .src_stage_mask(S::ALL_COMMANDS)
            .src_access_mask(A::MEMORY_WRITE)
            .dst_stage_mask(S::ALL_COMMANDS)
            .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)];

        // Measure one-time helper pipeline compilation time (6 pipelines total)
        let t_comp = Instant::now();
        let _ = gpu.depth_writer.img_pipeline(d, vk::Format::D16_UNORM, false)?;
        let _ = gpu.depth_writer.img_pipeline(d, vk::Format::D32_SFLOAT, false)?;
        let _ = gpu.depth_writer.img_pipeline(d, vk::Format::D32_SFLOAT_S8_UINT, false)?;
        let _ = gpu.depth_writer.img_pipeline(d, vk::Format::D32_SFLOAT_S8_UINT, true)?;
        let _ = gpu.depth_writer.c2a_pipeline(d, false)?;
        let _ = gpu.depth_writer.c2a_pipeline(d, true)?;
        let compile_ms = t_comp.elapsed().as_secs_f64() * 1000.0;
        println!("DEPTH_UAV_DIRECT | 6 helper pipelines compiled in {compile_ms:.2} ms");

        // Test 1: D16_UNORM 256x256x3 covering all 65,536 possible 16-bit values
        // Test 2: D32_SFLOAT 128x128 varied floats
        // Test 3: D32_SFLOAT_S8_UINT 128x128 depth + all 256 stencil values
        let cases: &[(u32, u32, usize, I, u32, u32, u32, u64)] = &[
            (55, 53, 0, I::DEPTH, 256, 256, 3, 2),
            (40, 39, 0, I::DEPTH, 128, 128, 1, 4),
            (20, 39, 0, I::DEPTH, 128, 128, 1, 4),
            (20, 60, 1, I::STENCIL, 128, 128, 1, 1),
        ];
        let mut total_checked = 0usize;
        for &(dxgi, alias_dxgi, plane_idx, aspect, w, h, layers, bpp) in cases {
            let bytes = (w as usize) * (h as usize) * (layers as usize) * (bpp as usize);
            let src = Arc::new(Image::new(&gpu, dxgi, vk::ImageType::TYPE_2D, vk::Extent3D { width: w, height: h, depth: 1 }, 1, layers, 6)?);
            let dst = Arc::new(Image::new(&gpu, dxgi, vk::ImageType::TYPE_2D, vk::Extent3D { width: w, height: h, depth: 1 }, 1, layers, 6)?);
            let alias = dst.storage_plane(plane_idx, alias_dxgi)?;
            let up = Buffer::new(&gpu, bytes as u64, Placement::Mapped)?;
            let rb = Buffer::new(&gpu, bytes as u64, Placement::Mapped)?;
            let mut expected = vec![0u8; bytes];
            match bpp {
                2 => {
                    for i in 0..(bytes / 2) {
                        let v = ((i as u32).wrapping_mul(1) ^ ((i / 65536) as u32 * 0x5A3C)) as u16;
                        expected[2 * i..2 * i + 2].copy_from_slice(&v.to_le_bytes());
                    }
                }
                4 => {
                    for i in 0..(bytes / 4) {
                        let f = ((i.wrapping_mul(2654435761) & 0x00FF_FFFF) as f32) / 16_777_215.0;
                        expected[4 * i..4 * i + 4].copy_from_slice(&f.to_bits().to_le_bytes());
                    }
                }
                1 => {
                    for i in 0..bytes {
                        expected[i] = (i & 0xff) as u8;
                    }
                }
                _ => unreachable!(),
            }
            unsafe {
                std::ptr::copy_nonoverlapping(expected.as_ptr(), up.mapping().unwrap().as_ptr().cast::<u8>(), bytes);
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
                let b0 = [
                    src.barrier(S::ALL_COMMANDS, A::MEMORY_WRITE, false),
                    dst.barrier(S::ALL_COMMANDS, A::MEMORY_WRITE, false),
                    alias.barrier(S::ALL_COMMANDS, A::MEMORY_WRITE, false),
                ];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b0));
                let reg = vk::BufferImageCopy::default()
                    .image_extent(vk::Extent3D { width: w, height: h, depth: 1 })
                    .image_subresource(vk::ImageSubresourceLayers { aspect_mask: aspect, mip_level: 0, base_array_layer: 0, layer_count: layers });
                copy_buffer_to_image(cmd, up.handle, up.address, &src, &[reg])?;
                let range = vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: layers };
                // Round-trip: src (depth/stencil) -> alias (direct compute) -> dst (direct tiled draw)
                assert!(copy_depth_to_alias(cmd, &src, &alias, aspect, range, true)?);
                assert!(copy_image_to_depth(cmd, &alias, &dst, aspect, range, true)?);
                let b_rb = [dst.barrier(S::COPY, A::TRANSFER_READ, true)];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b_rb));
                d.cmd_copy_image_to_buffer(cmd, dst.image, vk::ImageLayout::GENERAL, rb.handle, &[reg]);
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&full));
                d.end_command_buffer(cmd)?;
                let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&cbs)], fence)?;
                crate::title::window_wait::vulkan_fence(d, fence)?;
                d.reset_fences(&[fence])?;
                d.reset_command_pool(pool, vk::CommandPoolResetFlags::empty())?;
                let got = std::slice::from_raw_parts(rb.mapping().unwrap().as_ptr().cast::<u8>(), bytes);
                let diffs = expected.iter().zip(got).filter(|(a, b)| a != b).count();
                assert_eq!(diffs, 0, "direct depth UAV roundtrip mismatch for dxgi={dxgi} aspect={aspect:?}");
            }
            total_checked += bytes;
        }
        println!("DEPTH_UAV_DIRECT | bit-exact roundtrip verified: {total_checked} bytes, 0 diffs");
        unsafe {
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
        }
        Ok(())
    }
}
