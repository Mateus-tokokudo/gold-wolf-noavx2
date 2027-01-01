//! Card benchmark for color and depth clear paths on the real `Image::new`
//! targets from `roof247`, measuring clear, first draw, and first sampled read
//! with ABBA interleaved medians and bit-exact readback verification.
//!
//! Run on the card:
//! `cargo test -p oldwolf --bin oldwolf -- clear_bench::clear_paths_bench --ignored --nocapture`

use std::time::Instant;

use anyhow::{Context, Result, ensure};
use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};

use crate::{
    gpu::Gpu,
    image::Image,
    memory::{Buffer, Placement},
};

const PRESENT_VS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_present_draw.vs.spv"));
const PRESENT_PS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_present_draw.ps.spv"));

const WARMUP_ROUNDS: usize = 2;
const ABBA_PAIRS: usize = 7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ClearWay {
    BeginRenderingGeneral,
    CmdClearImageGeneral,
    OptimalClearToGeneral,
    FoldedLoadOpClear,
}

impl ClearWay {
    const ALL: [Self; 4] = [
        Self::BeginRenderingGeneral,
        Self::CmdClearImageGeneral,
        Self::OptimalClearToGeneral,
        Self::FoldedLoadOpClear,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::BeginRenderingGeneral => "begin_rendering_general",
            Self::CmdClearImageGeneral => "cmd_clear_image_general",
            Self::OptimalClearToGeneral => "optimal_clear_to_general",
            Self::FoldedLoadOpClear => "folded_load_op_clear",
        }
    }
}

#[derive(Clone, Copy)]
struct TargetSpec {
    name: &'static str,
    dxgi: u32,
    width: u32,
    height: u32,
    flags: u32,
    count: usize,
    is_depth: bool,
    texel_bytes: usize,
}

const TARGETS: [TargetSpec; 4] = [
    TargetSpec {
        name: "3840x2160 R8G8B8A8_UNORM (RTV)",
        dxgi: 28,
        width: 3840,
        height: 2160,
        flags: 1,
        count: 1,
        is_depth: false,
        texel_bytes: 4,
    },
    TargetSpec {
        name: "1280x720 R32G32B32A32_SFLOAT (RTV+UAV)",
        dxgi: 2,
        width: 1280,
        height: 720,
        flags: 1 | 4,
        count: 1,
        is_depth: false,
        texel_bytes: 16,
    },
    TargetSpec {
        name: "8x 1280x720 R8G8B8A8_UNORM (8-MRT RTV)",
        dxgi: 28,
        width: 1280,
        height: 720,
        flags: 1,
        count: 8,
        is_depth: false,
        texel_bytes: 4,
    },
    TargetSpec {
        name: "3840x2160 D32_SFLOAT_S8_UINT (DSV)",
        dxgi: 20,
        width: 3840,
        height: 2160,
        flags: 2,
        count: 1,
        is_depth: true,
        texel_bytes: 4,
    },
];

#[derive(Clone, Copy, Default)]
struct SampleUs {
    clear: f64,
    first_draw: f64,
    first_sample: f64,
}

/// Emits a minimal valid SPIR-V 1.0 fragment shader writing distinct non-zero
/// constant `vec4` colors to `Location 0..target_count`.
fn solid_color_fs_spv(target_count: usize, base: [f32; 4]) -> Vec<u32> {
    assert!((1..=8).contains(&target_count));
    let mut w = Vec::with_capacity(128);
    let op = |w: &mut Vec<u32>, opcode: u32, operands: &[u32]| {
        w.push((((operands.len() + 1) as u32) << 16) | opcode);
        w.extend_from_slice(operands);
    };

    // ID layout:
    // 1 = main, 2 = void, 3 = fn_ty, 4 = f32, 5 = v4f32, 6 = ptr_out_v4, 7 = entry_label
    // For i in 0..target_count, block starts at base_id = 8 + i*6:
    //   +0 = c_r, +1 = c_g, +2 = c_b, +3 = c_a, +4 = c_vec, +5 = out_var
    let main_id = 1u32;
    let void_id = 2u32;
    let fn_ty_id = 3u32;
    let f32_id = 4u32;
    let v4_id = 5u32;
    let ptr_out_id = 6u32;
    let entry_id = 7u32;
    let bound = 8 + (target_count as u32) * 6;
    let out_id = |i: usize| 8 + (i as u32) * 6 + 5;
    let cv_id = |i: usize| 8 + (i as u32) * 6 + 4;

    // Header
    w.extend_from_slice(&[0x0723_0203, 0x0001_0000, 0, bound, 0]);
    // OpCapability Shader
    op(&mut w, 17, &[1]);
    // OpMemoryModel Logical GLSL450
    op(&mut w, 14, &[0, 1]);
    // OpEntryPoint Fragment %main "fs_main" %out0 ...
    let mut ep = vec![4, main_id, u32::from_le_bytes(*b"fs_m"), u32::from_le_bytes(*b"ain\0")];
    for i in 0..target_count {
        ep.push(out_id(i));
    }
    op(&mut w, 15, &ep);
    // OpExecutionMode %main OriginUpperLeft
    op(&mut w, 16, &[main_id, 7]);
    // OpDecorate %out_i Location i
    for i in 0..target_count {
        op(&mut w, 71, &[out_id(i), 30, i as u32]);
    }
    // Types
    op(&mut w, 19, &[void_id]);
    op(&mut w, 33, &[fn_ty_id, void_id]);
    op(&mut w, 22, &[f32_id, 32]);
    op(&mut w, 23, &[v4_id, f32_id, 4]);
    op(&mut w, 32, &[ptr_out_id, 3, v4_id]); // Output = 3
    // Constants and output variables
    for i in 0..target_count {
        let b = 8 + (i as u32) * 6;
        let shift = (i as f32) * 0.0625;
        let rgba = [
            (base[0] + shift).min(1.0),
            (base[1] + shift * 0.5).min(1.0),
            (base[2] - shift * 0.25).max(0.0),
            base[3],
        ];
        op(&mut w, 43, &[f32_id, b, rgba[0].to_bits()]);
        op(&mut w, 43, &[f32_id, b + 1, rgba[1].to_bits()]);
        op(&mut w, 43, &[f32_id, b + 2, rgba[2].to_bits()]);
        op(&mut w, 43, &[f32_id, b + 3, rgba[3].to_bits()]);
        op(&mut w, 44, &[v4_id, b + 4, b, b + 1, b + 2, b + 3]);
        op(&mut w, 59, &[ptr_out_id, b + 5, 3]); // Output = 3
    }
    // Function
    op(&mut w, 54, &[void_id, main_id, 0, fn_ty_id]);
    op(&mut w, 248, &[entry_id]);
    for i in 0..target_count {
        op(&mut w, 62, &[out_id(i), cv_id(i)]);
    }
    op(&mut w, 253, &[]);
    op(&mut w, 56, &[]);
    w
}

unsafe fn full_barrier(d: &ash::Device, cmd: vk::CommandBuffer) {
    let mb = [vk::MemoryBarrier2::default()
        .src_stage_mask(S::ALL_COMMANDS)
        .src_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)
        .dst_stage_mask(S::ALL_COMMANDS)
        .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)];
    unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb)) };
}

unsafe fn image_layout_barrier(
    d: &ash::Device,
    cmd: vk::CommandBuffer,
    images: &[&Image],
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_stage: S,
    src_access: A,
    dst_stage: S,
    dst_access: A,
) {
    let barriers: Vec<_> = images
        .iter()
        .map(|img| {
            vk::ImageMemoryBarrier2::default()
                .image(img.image)
                .subresource_range(img.range(img.aspect))
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .old_layout(old_layout)
                .new_layout(new_layout)
                .src_stage_mask(src_stage)
                .src_access_mask(src_access)
                .dst_stage_mask(dst_stage)
                .dst_access_mask(dst_access)
        })
        .collect();
    unsafe {
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&barriers));
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        0.5 * (values[mid - 1] + values[mid])
    }
}

unsafe fn submit_and_wait(gpu: &Gpu, cmd: vk::CommandBuffer) -> Result<()> {
    let d = &gpu.device;
    let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None)? };
    let cmds = [cmd];
    let res = unsafe {
        d.queue_submit(gpu.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], fence)?;
        d.wait_for_fences(&[fence], true, u64::MAX)
    };
    unsafe { d.destroy_fence(fence, None) };
    res.context("wait for clear_bench submit")
}

unsafe fn copy_image_to_staging(
    gpu: &Gpu,
    pool: vk::CommandPool,
    img: &Image,
    aspect: vk::ImageAspectFlags,
    staging: &Buffer,
    byte_len: usize,
) -> Result<Vec<u8>> {
    let d = &gpu.device;
    unsafe {
        d.reset_command_pool(pool, vk::CommandPoolResetFlags::empty())?;
        let cmd = d.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .command_buffer_count(1),
        )?[0];
        d.begin_command_buffer(
            cmd,
            &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;
        full_barrier(d, cmd);
        let region = [vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: aspect,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: img.extent.width,
                height: img.extent.height,
                depth: 1,
            })];
        d.cmd_copy_image_to_buffer(cmd, img.image, vk::ImageLayout::GENERAL, staging.handle, &region);
        let host = [vk::MemoryBarrier2::default()
            .src_stage_mask(S::TRANSFER)
            .src_access_mask(A::TRANSFER_WRITE)
            .dst_stage_mask(S::HOST)
            .dst_access_mask(A::HOST_READ)];
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&host));
        d.end_command_buffer(cmd)?;
        submit_and_wait(gpu, cmd)?;
        let ptr = staging.mapping().context("staging buffer mapping")?.as_ptr().cast::<u8>();
        Ok(std::slice::from_raw_parts(ptr, byte_len).to_vec())
    }
}

fn count_diff_bytes(a: &[u8], b: &[u8]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).filter(|(x, y)| x != y).count()
}

#[test]
#[ignore = "GPU, timing"]
fn clear_paths_bench() -> Result<()> {
    let start_all = Instant::now();
    let gpu = Gpu::open()?;
    let d = &gpu.device;
    let tick_us = f64::from(gpu.timestamp_period) / 1_000.0;
    let mask = u64::MAX >> (64 - gpu.timestamp_bits);

    // 34 MiB host-visible staging buffer covers 4K RGBA8 / 4K D32 readbacks cleanly.
    let staging = Buffer::with_usage(
        &gpu,
        34 << 20,
        Placement::Mapped,
        vk::BufferUsageFlags::TRANSFER_DST,
    )?;

    unsafe {
        let pool = d.create_command_pool(
            &vk::CommandPoolCreateInfo::default()
                .queue_family_index(gpu.family)
                .flags(vk::CommandPoolCreateFlags::TRANSIENT),
            None,
        )?;
        let queries = d.create_query_pool(
            &vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(4),
            None,
        )?;
        let sampler = d.create_sampler(
            &vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::NEAREST)
                .min_filter(vk::Filter::NEAREST)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE),
            None,
        )?;
        let ds_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let sample_ds_layout = d.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&ds_bindings),
            None,
        )?;
        let sample_pipe_layout = d.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().set_layouts(&[sample_ds_layout]),
            None,
        )?;
        let draw_pipe_layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)?;

        let make_module_bytes = |bytes: &[u8]| -> Result<vk::ShaderModule> {
            let words = ash::util::read_spv(&mut std::io::Cursor::new(bytes))?;
            Ok(d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?)
        };
        let make_module_words = |words: &[u32]| -> Result<vk::ShaderModule> {
            Ok(d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)?)
        };
        let vs_mod = make_module_bytes(PRESENT_VS)?;
        let sample_ps_mod = make_module_bytes(PRESENT_PS)?;

        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(16),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLER)
                .descriptor_count(16),
        ];
        let ds_pool = d.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .max_sets(16)
                .pool_sizes(&pool_sizes),
            None,
        )?;

        println!(
            "clear_paths_bench | warmup={WARMUP_ROUNDS} abba_pairs={ABBA_PAIRS} ({} samples/way) | timestamp_period={}ns",
            ABBA_PAIRS * 2,
            gpu.timestamp_period
        );

        for spec in TARGETS {
            let extent = vk::Extent3D { width: spec.width, height: spec.height, depth: 1 };
            let extent2d = vk::Extent2D { width: spec.width, height: spec.height };
            let images: Vec<Image> = (0..spec.count)
                .map(|_| Image::new(&gpu, spec.dxgi, vk::ImageType::TYPE_2D, extent, 1, 1, spec.flags))
                .collect::<Result<_>>()?;
            let img_refs: Vec<&Image> = images.iter().collect();
            let sink = Image::new(&gpu, 28, vk::ImageType::TYPE_2D, extent, 1, 1, 1)?;

            let att_views: Vec<vk::ImageView> = images
                .iter()
                .map(|img| {
                    d.create_image_view(
                        &vk::ImageViewCreateInfo::default()
                            .image(img.image)
                            .view_type(vk::ImageViewType::TYPE_2D)
                            .format(img.format)
                            .subresource_range(img.range(img.aspect)),
                        None,
                    )
                })
                .collect::<std::result::Result<_, _>>()?;
            let srv_aspect = if spec.is_depth {
                vk::ImageAspectFlags::DEPTH
            } else {
                vk::ImageAspectFlags::COLOR
            };
            let srv_views: Vec<vk::ImageView> = images
                .iter()
                .map(|img| {
                    d.create_image_view(
                        &vk::ImageViewCreateInfo::default()
                            .image(img.image)
                            .view_type(vk::ImageViewType::TYPE_2D)
                            .format(img.format)
                            .subresource_range(img.range(srv_aspect)),
                        None,
                    )
                })
                .collect::<std::result::Result<_, _>>()?;
            let sink_view = d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(sink.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(sink.format)
                    .subresource_range(sink.range(sink.aspect)),
                None,
            )?;

            d.reset_descriptor_pool(ds_pool, vk::DescriptorPoolResetFlags::empty())?;
            let layouts = vec![sample_ds_layout; spec.count];
            let sample_sets = d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(ds_pool)
                    .set_layouts(&layouts),
            )?;
            for (i, &set) in sample_sets.iter().enumerate() {
                let img_info = [vk::DescriptorImageInfo::default()
                    .image_view(srv_views[i])
                    .image_layout(vk::ImageLayout::GENERAL)];
                let smp_info = [vk::DescriptorImageInfo::default().sampler(sampler)];
                let writes = [
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&img_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::SAMPLER)
                        .image_info(&smp_info),
                ];
                d.update_descriptor_sets(&writes, &[]);
            }

            // Build dirty + first-draw + first-sample pipelines.
            let vp = [vk::Viewport::default()
                .width(spec.width as f32)
                .height(spec.height as f32)
                .max_depth(1.0)];
            let full_scissor = [vk::Rect2D::default().extent(extent2d)];
            // Leave a 64-px right strip untouched by first_draw so readback proves
            // BOTH clear (right strip) and first_draw (left 95-98%) bit-exactness.
            let draw_scissor = [vk::Rect2D::default().extent(vk::Extent2D {
                width: spec.width.saturating_sub(64),
                height: spec.height,
            })];
            let input = vk::PipelineVertexInputStateCreateInfo::default();
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
            let samples = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);

            let (dirty_fs_mod, draw_fs_mod, dirty_pipe, draw_pipe) = if spec.is_depth {
                let stage = [vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(vs_mod)
                    .name(c"vs_main")];
                let ds = vk::PipelineDepthStencilStateCreateInfo::default()
                    .depth_test_enable(true)
                    .depth_write_enable(true)
                    .depth_compare_op(vk::CompareOp::LESS);
                let vp_state = vk::PipelineViewportStateCreateInfo::default()
                    .viewports(&vp)
                    .scissors(&draw_scissor);
                let mut fmt = vk::PipelineRenderingCreateInfo::default()
                    .depth_attachment_format(images[0].format)
                    .stencil_attachment_format(images[0].format);
                let ci = vk::GraphicsPipelineCreateInfo::default()
                    .layout(draw_pipe_layout)
                    .stages(&stage)
                    .vertex_input_state(&input)
                    .input_assembly_state(&assembly)
                    .viewport_state(&vp_state)
                    .rasterization_state(&raster)
                    .multisample_state(&samples)
                    .depth_stencil_state(&ds)
                    .push_next(&mut fmt);
                let pipe = d
                    .create_graphics_pipelines(vk::PipelineCache::null(), &[ci], None)
                    .map_err(|(_, e)| e)?[0];
                (vk::ShaderModule::null(), vk::ShaderModule::null(), vk::Pipeline::null(), pipe)
            } else {
                let dirty_mod = make_module_words(&solid_color_fs_spv(spec.count, [0.875, 0.125, 0.25, 0.5]))?;
                let draw_mod = make_module_words(&solid_color_fs_spv(spec.count, [0.25, 0.5, 0.75, 1.0]))?;
                let color_fmts = vec![images[0].format; spec.count];
                let blend_atts = vec![
                    vk::PipelineColorBlendAttachmentState::default()
                        .color_write_mask(vk::ColorComponentFlags::RGBA);
                    spec.count
                ];
                let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_atts);
                let make_color_pipe = |fs_mod: vk::ShaderModule, scissor: &[vk::Rect2D; 1]| -> Result<vk::Pipeline> {
                    let stages = [
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(vk::ShaderStageFlags::VERTEX)
                            .module(vs_mod)
                            .name(c"vs_main"),
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(vk::ShaderStageFlags::FRAGMENT)
                            .module(fs_mod)
                            .name(c"fs_main"),
                    ];
                    let vp_state = vk::PipelineViewportStateCreateInfo::default()
                        .viewports(&vp)
                        .scissors(scissor);
                    let mut fmt = vk::PipelineRenderingCreateInfo::default()
                        .color_attachment_formats(&color_fmts);
                    let ci = vk::GraphicsPipelineCreateInfo::default()
                        .layout(draw_pipe_layout)
                        .stages(&stages)
                        .vertex_input_state(&input)
                        .input_assembly_state(&assembly)
                        .viewport_state(&vp_state)
                        .rasterization_state(&raster)
                        .multisample_state(&samples)
                        .color_blend_state(&blend)
                        .push_next(&mut fmt);
                    Ok(d.create_graphics_pipelines(vk::PipelineCache::null(), &[ci], None)
                        .map_err(|(_, e)| e)?[0])
                };
                let dp = make_color_pipe(dirty_mod, &full_scissor)?;
                let fp = make_color_pipe(draw_mod, &draw_scissor)?;
                (dirty_mod, draw_mod, dp, fp)
            };

            let sample_pipe = {
                let stages = [
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::VERTEX)
                        .module(vs_mod)
                        .name(c"vs_main"),
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::FRAGMENT)
                        .module(sample_ps_mod)
                        .name(c"ps_main"),
                ];
                let vp_state = vk::PipelineViewportStateCreateInfo::default()
                    .viewports(&vp)
                    .scissors(&full_scissor);
                let blend_att = [vk::PipelineColorBlendAttachmentState::default()
                    .color_write_mask(vk::ColorComponentFlags::RGBA)];
                let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
                let sink_fmts = [sink.format];
                let mut fmt = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&sink_fmts);
                let ci = vk::GraphicsPipelineCreateInfo::default()
                    .layout(sample_pipe_layout)
                    .stages(&stages)
                    .vertex_input_state(&input)
                    .input_assembly_state(&assembly)
                    .viewport_state(&vp_state)
                    .rasterization_state(&raster)
                    .multisample_state(&samples)
                    .color_blend_state(&blend)
                    .push_next(&mut fmt);
                d.create_graphics_pipelines(vk::PipelineCache::null(), &[ci], None)
                    .map_err(|(_, e)| e)?[0]
            };

            // One-time transition of targets + sink from UNDEFINED -> GENERAL.
            d.reset_command_pool(pool, vk::CommandPoolResetFlags::empty())?;
            let init_cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            )?[0];
            d.begin_command_buffer(
                init_cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            let mut all_imgs = img_refs.clone();
            all_imgs.push(&sink);
            image_layout_barrier(
                d,
                init_cmd,
                &all_imgs,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::GENERAL,
                S::TOP_OF_PIPE,
                A::empty(),
                S::ALL_COMMANDS,
                A::MEMORY_READ | A::MEMORY_WRITE,
            );
            d.end_command_buffer(init_cmd)?;
            submit_and_wait(&gpu, init_cmd)?;

            let clear_color = vk::ClearColorValue { float32: [0.125, 0.25, 0.5, 1.0] };
            let clear_depth = vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 };
            let dirty_depth = vk::ClearDepthStencilValue { depth: 0.25, stencil: 0x5A };
            let has_transfer_dst = images[0].usage.contains(vk::ImageUsageFlags::TRANSFER_DST);

            let record_and_run = |way: ClearWay, do_draw: bool, do_sample: bool| -> Result<SampleUs> {
                d.reset_command_pool(pool, vk::CommandPoolResetFlags::empty())?;
                let cmd = d.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(1),
                )?[0];
                d.begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
                d.cmd_reset_query_pool(cmd, queries, 0, 4);

                // Dirty the target(s) before timing so fast-clear/DCC/HTILE starts in a realistic dirty state.
                if spec.is_depth {
                    let att = vk::RenderingAttachmentInfo::default()
                        .image_view(att_views[0])
                        .image_layout(vk::ImageLayout::GENERAL)
                        .load_op(vk::AttachmentLoadOp::CLEAR)
                        .store_op(vk::AttachmentStoreOp::STORE)
                        .clear_value(vk::ClearValue { depth_stencil: dirty_depth });
                    d.cmd_begin_rendering(
                        cmd,
                        &vk::RenderingInfo::default()
                            .render_area(full_scissor[0])
                            .layer_count(1)
                            .depth_attachment(&att)
                            .stencil_attachment(&att),
                    );
                    d.cmd_end_rendering(cmd);
                } else {
                    let atts: Vec<_> = att_views
                        .iter()
                        .map(|&view| {
                            vk::RenderingAttachmentInfo::default()
                                .image_view(view)
                                .image_layout(vk::ImageLayout::GENERAL)
                                .load_op(vk::AttachmentLoadOp::DONT_CARE)
                                .store_op(vk::AttachmentStoreOp::STORE)
                        })
                        .collect();
                    d.cmd_begin_rendering(
                        cmd,
                        &vk::RenderingInfo::default()
                            .render_area(full_scissor[0])
                            .layer_count(1)
                            .color_attachments(&atts),
                    );
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, dirty_pipe);
                    d.cmd_draw(cmd, 3, 1, 0, 0);
                    d.cmd_end_rendering(cmd);
                }
                full_barrier(d, cmd);

                // t0: start of clear phase
                d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, queries, 0);

                match way {
                    ClearWay::BeginRenderingGeneral => {
                        if spec.is_depth {
                            let att = vk::RenderingAttachmentInfo::default()
                                .image_view(att_views[0])
                                .image_layout(vk::ImageLayout::GENERAL)
                                .load_op(vk::AttachmentLoadOp::CLEAR)
                                .store_op(vk::AttachmentStoreOp::STORE)
                                .clear_value(vk::ClearValue { depth_stencil: clear_depth });
                            d.cmd_begin_rendering(
                                cmd,
                                &vk::RenderingInfo::default()
                                    .render_area(full_scissor[0])
                                    .layer_count(1)
                                    .depth_attachment(&att)
                                    .stencil_attachment(&att),
                            );
                            d.cmd_end_rendering(cmd);
                        } else {
                            let atts: Vec<_> = att_views
                                .iter()
                                .map(|&view| {
                                    vk::RenderingAttachmentInfo::default()
                                        .image_view(view)
                                        .image_layout(vk::ImageLayout::GENERAL)
                                        .load_op(vk::AttachmentLoadOp::CLEAR)
                                        .store_op(vk::AttachmentStoreOp::STORE)
                                        .clear_value(vk::ClearValue { color: clear_color })
                                })
                                .collect();
                            d.cmd_begin_rendering(
                                cmd,
                                &vk::RenderingInfo::default()
                                    .render_area(full_scissor[0])
                                    .layer_count(1)
                                    .color_attachments(&atts),
                            );
                            d.cmd_end_rendering(cmd);
                        }
                        full_barrier(d, cmd);
                    }
                    ClearWay::CmdClearImageGeneral => {
                        for img in &images {
                            if spec.is_depth {
                                d.cmd_clear_depth_stencil_image(
                                    cmd,
                                    img.image,
                                    vk::ImageLayout::GENERAL,
                                    &clear_depth,
                                    &[img.range(img.aspect)],
                                );
                            } else {
                                d.cmd_clear_color_image(
                                    cmd,
                                    img.image,
                                    vk::ImageLayout::GENERAL,
                                    &clear_color,
                                    &[img.range(img.aspect)],
                                );
                            }
                        }
                        full_barrier(d, cmd);
                    }
                    ClearWay::OptimalClearToGeneral => {
                        let opt_layout = if spec.is_depth {
                            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                        } else {
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                        };
                        let (att_stage, att_access) = if spec.is_depth {
                            (
                                S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
                                A::DEPTH_STENCIL_ATTACHMENT_WRITE,
                            )
                        } else {
                            (S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_WRITE)
                        };
                        image_layout_barrier(
                            d,
                            cmd,
                            &img_refs,
                            vk::ImageLayout::UNDEFINED,
                            opt_layout,
                            S::ALL_COMMANDS,
                            A::MEMORY_READ | A::MEMORY_WRITE,
                            att_stage,
                            att_access,
                        );
                        if spec.is_depth {
                            let att = vk::RenderingAttachmentInfo::default()
                                .image_view(att_views[0])
                                .image_layout(opt_layout)
                                .load_op(vk::AttachmentLoadOp::CLEAR)
                                .store_op(vk::AttachmentStoreOp::STORE)
                                .clear_value(vk::ClearValue { depth_stencil: clear_depth });
                            d.cmd_begin_rendering(
                                cmd,
                                &vk::RenderingInfo::default()
                                    .render_area(full_scissor[0])
                                    .layer_count(1)
                                    .depth_attachment(&att)
                                    .stencil_attachment(&att),
                            );
                            d.cmd_end_rendering(cmd);
                        } else {
                            let atts: Vec<_> = att_views
                                .iter()
                                .map(|&view| {
                                    vk::RenderingAttachmentInfo::default()
                                        .image_view(view)
                                        .image_layout(opt_layout)
                                        .load_op(vk::AttachmentLoadOp::CLEAR)
                                        .store_op(vk::AttachmentStoreOp::STORE)
                                        .clear_value(vk::ClearValue { color: clear_color })
                                })
                                .collect();
                            d.cmd_begin_rendering(
                                cmd,
                                &vk::RenderingInfo::default()
                                    .render_area(full_scissor[0])
                                    .layer_count(1)
                                    .color_attachments(&atts),
                            );
                            d.cmd_end_rendering(cmd);
                        }
                        image_layout_barrier(
                            d,
                            cmd,
                            &img_refs,
                            opt_layout,
                            vk::ImageLayout::GENERAL,
                            att_stage,
                            att_access,
                            S::ALL_COMMANDS,
                            A::MEMORY_READ | A::MEMORY_WRITE,
                        );
                    }
                    ClearWay::FoldedLoadOpClear => {
                        // No standalone clear pass: folded directly into first_draw below.
                    }
                }

                // t1: end of standalone clear / start of first_draw
                d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, queries, 1);

                if do_draw {
                    let load_op = if way == ClearWay::FoldedLoadOpClear {
                        vk::AttachmentLoadOp::CLEAR
                    } else {
                        vk::AttachmentLoadOp::LOAD
                    };
                    if spec.is_depth {
                        let att = vk::RenderingAttachmentInfo::default()
                            .image_view(att_views[0])
                            .image_layout(vk::ImageLayout::GENERAL)
                            .load_op(load_op)
                            .store_op(vk::AttachmentStoreOp::STORE)
                            .clear_value(vk::ClearValue { depth_stencil: clear_depth });
                        d.cmd_begin_rendering(
                            cmd,
                            &vk::RenderingInfo::default()
                                .render_area(full_scissor[0])
                                .layer_count(1)
                                .depth_attachment(&att)
                                .stencil_attachment(&att),
                        );
                        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, draw_pipe);
                        d.cmd_draw(cmd, 3, 1, 0, 0);
                        d.cmd_end_rendering(cmd);
                    } else {
                        let atts: Vec<_> = att_views
                            .iter()
                            .map(|&view| {
                                vk::RenderingAttachmentInfo::default()
                                    .image_view(view)
                                    .image_layout(vk::ImageLayout::GENERAL)
                                    .load_op(load_op)
                                    .store_op(vk::AttachmentStoreOp::STORE)
                                    .clear_value(vk::ClearValue { color: clear_color })
                            })
                            .collect();
                        d.cmd_begin_rendering(
                            cmd,
                            &vk::RenderingInfo::default()
                                .render_area(full_scissor[0])
                                .layer_count(1)
                                .color_attachments(&atts),
                        );
                        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, draw_pipe);
                        d.cmd_draw(cmd, 3, 1, 0, 0);
                        d.cmd_end_rendering(cmd);
                    }
                    full_barrier(d, cmd);
                }

                // t2: end of first_draw / start of first_sample
                d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, queries, 2);

                if do_sample {
                    let sink_att = [vk::RenderingAttachmentInfo::default()
                        .image_view(sink_view)
                        .image_layout(vk::ImageLayout::GENERAL)
                        .load_op(vk::AttachmentLoadOp::DONT_CARE)
                        .store_op(vk::AttachmentStoreOp::STORE)];
                    d.cmd_begin_rendering(
                        cmd,
                        &vk::RenderingInfo::default()
                            .render_area(full_scissor[0])
                            .layer_count(1)
                            .color_attachments(&sink_att),
                    );
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, sample_pipe);
                    for &set in &sample_sets {
                        d.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            sample_pipe_layout,
                            0,
                            &[set],
                            &[],
                        );
                        d.cmd_draw(cmd, 3, 1, 0, 0);
                    }
                    d.cmd_end_rendering(cmd);
                }

                // t3: end of first_sample
                d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, queries, 3);
                d.end_command_buffer(cmd)?;
                submit_and_wait(&gpu, cmd)?;

                let mut ticks = [0u64; 4];
                d.get_query_pool_results(
                    queries,
                    0,
                    &mut ticks,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )?;
                let dt = |a: u64, b: u64| (b.wrapping_sub(a) & mask) as f64 * tick_us;
                Ok(SampleUs {
                    clear: dt(ticks[0], ticks[1]),
                    first_draw: dt(ticks[1], ticks[2]),
                    first_sample: dt(ticks[2], ticks[3]),
                })
            };

            let supported: Vec<ClearWay> = ClearWay::ALL
                .into_iter()
                .filter(|&w| w != ClearWay::CmdClearImageGeneral || has_transfer_dst)
                .collect();

            println!(
                "\n=== {} | format={:?} usage={:?} ===",
                spec.name, images[0].format, images[0].usage
            );

            // 1. Bit-exact readback verification: after clear (standalone ways), after clear+draw (all ways), and after first sample (all ways).
            let plane_bytes = (spec.width as usize) * (spec.height as usize) * spec.texel_bytes;
            let stencil_bytes = (spec.width as usize) * (spec.height as usize);
            let sink_bytes = (spec.width as usize) * (spec.height as usize) * 4;

            let mut ref_clear: Vec<Vec<u8>> = Vec::new();
            let mut ref_clear_stencil: Vec<u8> = Vec::new();
            let mut ref_draw: Vec<Vec<u8>> = Vec::new();
            let mut ref_draw_stencil: Vec<u8> = Vec::new();
            let mut ref_sample: Vec<u8> = Vec::new();

            for &way in &supported {
                if way != ClearWay::FoldedLoadOpClear {
                    let _ = record_and_run(way, false, false)?;
                    let mut planes = Vec::with_capacity(spec.count);
                    for img in &images {
                        planes.push(copy_image_to_staging(&gpu, pool, img, srv_aspect, &staging, plane_bytes)?);
                    }
                    let stencil = if spec.is_depth {
                        copy_image_to_staging(&gpu, pool, &images[0], vk::ImageAspectFlags::STENCIL, &staging, stencil_bytes)?
                    } else {
                        Vec::new()
                    };
                    if ref_clear.is_empty() {
                        ref_clear = planes;
                        ref_clear_stencil = stencil;
                    } else {
                        let diffs: usize = ref_clear
                            .iter()
                            .zip(planes.iter())
                            .map(|(a, b)| count_diff_bytes(a, b))
                            .sum();
                        let sdiffs = if spec.is_depth {
                            count_diff_bytes(&ref_clear_stencil, &stencil)
                        } else {
                            0
                        };
                        ensure!(
                            diffs == 0 && sdiffs == 0,
                            "post-clear readback mismatch for {} on {}: diffs={diffs} stencil_diffs={sdiffs}",
                            way.name(),
                            spec.name
                        );
                    }
                }

                let _ = record_and_run(way, true, true)?;
                let mut planes = Vec::with_capacity(spec.count);
                for img in &images {
                    planes.push(copy_image_to_staging(&gpu, pool, img, srv_aspect, &staging, plane_bytes)?);
                }
                let stencil = if spec.is_depth {
                    copy_image_to_staging(&gpu, pool, &images[0], vk::ImageAspectFlags::STENCIL, &staging, stencil_bytes)?
                } else {
                    Vec::new()
                };
                let sink_data =
                    copy_image_to_staging(&gpu, pool, &sink, vk::ImageAspectFlags::COLOR, &staging, sink_bytes)?;
                if ref_draw.is_empty() {
                    ref_draw = planes;
                    ref_draw_stencil = stencil;
                    ref_sample = sink_data;
                } else {
                    let diffs: usize = ref_draw
                        .iter()
                        .zip(planes.iter())
                        .map(|(a, b)| count_diff_bytes(a, b))
                        .sum();
                    let sdiffs = if spec.is_depth {
                        count_diff_bytes(&ref_draw_stencil, &stencil)
                    } else {
                        0
                    };
                    let sample_diffs = count_diff_bytes(&ref_sample, &sink_data);
                    ensure!(
                        diffs == 0 && sdiffs == 0 && sample_diffs == 0,
                        "post-draw/sample readback mismatch for {} on {}: draw={diffs} stencil={sdiffs} sample={sample_diffs}",
                        way.name(),
                        spec.name
                    );
                }
            }
            // Confirm first_draw actually differed from post-clear (proving non-trivial draw + clear).
            ensure!(
                ref_clear[0] != ref_draw[0],
                "post-clear and post-draw buffers are unexpectedly identical on {}",
                spec.name
            );
            println!("  readback: bit-exact (0 diffs across clear, clear+draw, and first_sample)");

            // 2. Warmup + ABBA interleaved timing.
            for _ in 0..WARMUP_ROUNDS {
                for &way in &supported {
                    let _ = record_and_run(way, true, true)?;
                }
            }
            let mut by_way: Vec<(ClearWay, Vec<SampleUs>)> =
                supported.iter().map(|&w| (w, Vec::with_capacity(ABBA_PAIRS * 2))).collect();
            for _ in 0..ABBA_PAIRS {
                for idx in 0..supported.len() {
                    by_way[idx].1.push(record_and_run(supported[idx], true, true)?);
                }
                for idx in (0..supported.len()).rev() {
                    by_way[idx].1.push(record_and_run(supported[idx], true, true)?);
                }
            }

            println!(
                "  {:<26} {:>9} {:>10} {:>11} {:>12} {:>10}",
                "way", "clear_us", "draw_us", "clr+drw_us", "sample_us", "total_us"
            );
            for (way, samples) in &by_way {
                let clear_m = median(samples.iter().map(|s| s.clear).collect());
                let draw_m = median(samples.iter().map(|s| s.first_draw).collect());
                let cd_m = median(samples.iter().map(|s| s.clear + s.first_draw).collect());
                let sample_m = median(samples.iter().map(|s| s.first_sample).collect());
                let total_m = median(samples.iter().map(|s| s.clear + s.first_draw + s.first_sample).collect());
                println!(
                    "  {:<26} {:>9.2} {:>10.2} {:>11.2} {:>12.2} {:>10.2}",
                    way.name(),
                    clear_m,
                    draw_m,
                    cd_m,
                    sample_m,
                    total_m
                );
            }
            if !has_transfer_dst {
                println!("  {:<26} (skipped: Image::new omitted TRANSFER_DST)", ClearWay::CmdClearImageGeneral.name());
            }

            // Per-target cleanup.
            d.destroy_pipeline(sample_pipe, None);
            d.destroy_pipeline(draw_pipe, None);
            if dirty_pipe != vk::Pipeline::null() {
                d.destroy_pipeline(dirty_pipe, None);
            }
            if dirty_fs_mod != vk::ShaderModule::null() {
                d.destroy_shader_module(dirty_fs_mod, None);
            }
            if draw_fs_mod != vk::ShaderModule::null() {
                d.destroy_shader_module(draw_fs_mod, None);
            }
            d.destroy_image_view(sink_view, None);
            for v in att_views {
                d.destroy_image_view(v, None);
            }
            for v in srv_views {
                d.destroy_image_view(v, None);
            }
        }

        d.destroy_descriptor_pool(ds_pool, None);
        d.destroy_shader_module(sample_ps_mod, None);
        d.destroy_shader_module(vs_mod, None);
        d.destroy_pipeline_layout(draw_pipe_layout, None);
        d.destroy_pipeline_layout(sample_pipe_layout, None);
        d.destroy_descriptor_set_layout(sample_ds_layout, None);
        d.destroy_sampler(sampler, None);
        d.destroy_query_pool(queries, None);
        d.destroy_command_pool(pool, None);
    }

    println!("\nclear_paths_bench finished in {:.2}s", start_all.elapsed().as_secs_f64());
    Ok(())
}

#[test]
fn clear_bench_spirv_valid() {
    for count in [1usize, 8] {
        let words = solid_color_fs_spv(count, [0.25, 0.5, 0.75, 1.0]);
        assert_eq!(words[0], 0x0723_0203);
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let path = std::env::temp_dir().join(format!("oldwolf_clear_bench_fs_{count}.spv"));
        std::fs::write(&path, &bytes).expect("write temp spv");
        let output = std::process::Command::new("spirv-val").arg(&path).output();
        let _ = std::fs::remove_file(&path);
        match output {
            Ok(out) => {
                assert!(
                    out.status.success(),
                    "spirv-val failed for {count}-RT shader: {}",
                    String::from_utf8_lossy(&out.stderr)
                );
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                // Allow environments without Vulkan SDK CLI tools on PATH.
            }
            Err(err) => panic!("failed to invoke spirv-val: {err}"),
        }
    }
}
