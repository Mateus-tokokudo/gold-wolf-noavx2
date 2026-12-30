//! `probe-native-lut <container>`: the menu LUT program through this
//! compiler on the GPU, with the inputs of `probe-lut` (the qualified
//! dxil-spirv artifact): both print a hash of the output texels.
//! `OLDWOLF_LUT_PATTERN=1` fills the constants with a pattern in both.

use std::sync::Arc;

use anyhow::{Context, Result, anyhow, ensure};
use ash::vk;

use crate::{
    gpu::Gpu,
    image::Image,
    memory::{Buffer, Placement},
};

const SIDE: u32 = 8;
const TEXELS: usize = (SIDE * SIDE) as usize;

/// The constants both LUT probes upload: 8 KiB, the table's two buffers at
/// 256 and 4096.
pub(crate) fn lut_constants(bytes: &mut [u8]) {
    bytes.fill(0);
    if std::env::var_os("OLDWOLF_LUT_PATTERN").is_some() {
        // The first 256 bytes are the qualified artifact's selector: zero.
        for (i, w) in bytes.chunks_mut(4).enumerate().skip(64) {
            let f = ((i * 37 % 101) as f32) / 101.0;
            w.copy_from_slice(&f.to_le_bytes());
        }
    }
    bytes[4096 + 114 * 16..4096 + 114 * 16 + 4].copy_from_slice(&(1.0f32 / 32.0).to_le_bytes());
}

pub(crate) fn texel_hash(texels: &[[u16; 4]]) -> String {
    let bytes: Vec<u8> = texels.iter().flatten().flat_map(|c| c.to_le_bytes()).collect();
    blake3::hash(&bytes).to_hex()[..16].to_owned()
}

pub fn run(container: &std::path::Path) -> Result<()> {
    let bytes = std::fs::read(container)?;
    let mut slot = |_: [u32; 4]| 0u32;
    let c = super::lower::compile(&bytes, &mut slot).map_err(|e| anyhow!(e))?;
    let gpu = Gpu::open()?;
    let device = &gpu.device;
    let sample_image = Image::new(&gpu, 2, vk::ImageType::TYPE_2D, vk::Extent3D { width: 2, height: 2, depth: 1 }, 1, 1, 0)?;
    let lut = Image::new(&gpu, 10, vk::ImageType::TYPE_3D, vk::Extent3D { width: SIDE, height: SIDE, depth: 1 }, 1, 1, 4)?;
    let uniform = Buffer::with_usage(&gpu, 8192, Placement::Mapped, vk::BufferUsageFlags::UNIFORM_BUFFER)?;
    let record_guard = crate::direct::bindless::read_guard_bytes();
    let records = Buffer::new(&gpu, 4 * 32 + record_guard, Placement::Mapped)?;
    crate::direct::bindless::initialize_read_guard(&records, &records)?;
    let readback = Buffer::new(&gpu, (TEXELS * 8) as u64, Placement::Mapped)?;
    unsafe {
        let u = std::slice::from_raw_parts_mut(uniform.mapping().context("unmapped")?.as_ptr().cast::<u8>(), 8192);
        lut_constants(u);
        let r = std::slice::from_raw_parts_mut(records.mapping().context("unmapped")?.as_ptr().cast::<u32>(), 32);
        r.fill(0);
        for (slot, offset) in [(2usize, 256u64), (3, 4096)] {
            let a = uniform.address + offset;
            r[slot * 8] = a as u32;
            r[slot * 8 + 1] = (a >> 32) as u32;
            r[slot * 8 + 2] = 4096;
        }
        readback.mapping().unwrap().as_ptr().cast::<u8>().write_bytes(0xff, TEXELS * 8);
    }
    let stage = vk::ShaderStageFlags::COMPUTE;
    let bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(super::lower::BINDING_RECORDS)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(stage),
        vk::DescriptorSetLayoutBinding::default()
            .binding(super::lower::BINDING_SAMPLED)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(4)
            .stage_flags(stage),
        vk::DescriptorSetLayoutBinding::default()
            .binding(super::lower::BINDING_STORAGE)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(4)
            .stage_flags(stage),
    ];
    let flags = [vk::DescriptorBindingFlags::PARTIALLY_BOUND; 3];
    let mut binding_flags = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
    unsafe {
        let set_layout = device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings).push_next(&mut binding_flags),
            None,
        )?;
        let ranges = [vk::PushConstantRange::default().stage_flags(stage).size(4 * c.push_dwords)];
        let layout = device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(std::slice::from_ref(&set_layout))
                .push_constant_ranges(&ranges),
            None,
        )?;
        let module = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&c.words), None)?;
        let clock = std::time::Instant::now();
        let pipeline = device
            .create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default()
                    .stage(vk::PipelineShaderStageCreateInfo::default().stage(stage).module(module).name(c"main"))
                    .layout(layout)
                    .flags(crate::direct::bindless::compute_pipeline_flags())],
                None,
            )
            .map_err(|(_, e)| e)?[0];
        let compile_ms = clock.elapsed().as_secs_f64() * 1000.0;
        let sizes = [
            vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 1 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: 4 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: 4 },
        ];
        let pool = device.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes),
            None,
        )?;
        let set = device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(std::slice::from_ref(&set_layout)),
        )?[0];
        let view = |image: &Image, kind| {
            vk::ImageViewCreateInfo::default()
                .image(image.image)
                .view_type(kind)
                .format(image.format)
                .subresource_range(image.range(image.aspect))
        };
        let sampled = device.create_image_view(&view(&sample_image, vk::ImageViewType::TYPE_2D), None)?;
        let storage = device.create_image_view(&view(&lut, vk::ImageViewType::TYPE_3D), None)?;
        let rec = [vk::DescriptorBufferInfo::default().buffer(records.handle).range(vk::WHOLE_SIZE)];
        let si = [vk::DescriptorImageInfo::default().image_view(sampled).image_layout(vk::ImageLayout::GENERAL)];
        let ui = [vk::DescriptorImageInfo::default().image_view(storage).image_layout(vk::ImageLayout::GENERAL)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(super::lower::BINDING_RECORDS)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&rec),
            // Table slot 0: the sampled image; slot 1: the storage image.
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(super::lower::BINDING_SAMPLED)
                .dst_array_element(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&si),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(super::lower::BINDING_STORAGE)
                .dst_array_element(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&ui),
        ];
        device.update_descriptor_sets(&writes, &[]);
        let commands = device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)?;
        let cmd = device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default().command_pool(commands).command_buffer_count(1),
        )?[0];
        let done = device.create_fence(&vk::FenceCreateInfo::default(), None)?;
        device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        sample_image.clear(cmd, [0.0; 4], false);
        let before = [
            sample_image.barrier(S::COMPUTE_SHADER, A::SHADER_SAMPLED_READ, true),
            lut.barrier(S::COMPUTE_SHADER, A::SHADER_STORAGE_WRITE, false),
        ];
        device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&before));
        device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
        device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
        // The table's user-data dword holds slot 0.
        let push = vec![0u32; c.push_dwords as usize];
        let push_bytes: Vec<u8> = push.iter().flat_map(|w| w.to_le_bytes()).collect();
        device.cmd_push_constants(cmd, layout, stage, 0, &push_bytes);
        device.cmd_dispatch(cmd, 1, 1, 1);
        let after = [vk::MemoryBarrier2::default()
            .src_stage_mask(S::COMPUTE_SHADER)
            .src_access_mask(A::SHADER_STORAGE_WRITE)
            .dst_stage_mask(S::COPY)
            .dst_access_mask(A::TRANSFER_READ)];
        device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&after));
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(lut.aspect).layer_count(1))
            .image_extent(vk::Extent3D { width: SIDE, height: SIDE, depth: 1 });
        device.cmd_copy_image_to_buffer(cmd, lut.image, vk::ImageLayout::GENERAL, readback.handle, &[region]);
        let host = [vk::MemoryBarrier2::default()
            .src_stage_mask(S::COPY)
            .src_access_mask(A::TRANSFER_WRITE)
            .dst_stage_mask(S::HOST)
            .dst_access_mask(A::HOST_READ)];
        device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&host));
        device.end_command_buffer(cmd)?;
        let infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        device.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&infos)], done)?;
        device.wait_for_fences(&[done], true, 5_000_000_000).context("native LUT dispatch did not retire")?;
        let texels = std::slice::from_raw_parts(readback.mapping().unwrap().as_ptr().cast::<[u16; 4]>(), TEXELS);
        ensure!(
            texels.iter().all(|t| t.iter().all(|c| c & 0x7c00 != 0x7c00)),
            "native LUT output had unwritten or nonfinite texels"
        );
        println!(
            "oldwolf native LUT | hash={} first={:04x?} last={:04x?} words={} pipeline-ms={compile_ms:.1}",
            texel_hash(texels),
            texels[0],
            texels[TEXELS - 1],
            c.words.len()
        );
        device.destroy_fence(done, None);
        device.destroy_command_pool(commands, None);
        device.destroy_image_view(sampled, None);
        device.destroy_image_view(storage, None);
        device.destroy_descriptor_pool(pool, None);
        device.destroy_pipeline(pipeline, None);
        device.destroy_shader_module(module, None);
        device.destroy_pipeline_layout(layout, None);
        device.destroy_descriptor_set_layout(set_layout, None);
    }
    let _ = Arc::strong_count(&gpu);
    Ok(())
}
