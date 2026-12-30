use std::sync::Arc;

use crate::{
    gpu::Gpu,
    image::Image,
    memory::{Buffer, Placement},
    metrics::{Sample, gpu_span},
};
use anyhow::{Context, Result, ensure};
use ash::vk;

const SIDE: u32 = 8;
const TEXELS: usize = (SIDE * SIDE) as usize;
const READBACK_BYTES: u64 = (TEXELS * 8) as u64;

pub(crate) struct Descriptors {
    gpu: Arc<Gpu>,
    pool: vk::DescriptorPool,
    sets: [vk::DescriptorSet; 2],
}

impl Drop for Descriptors {
    fn drop(&mut self) {
        unsafe { self.gpu.device.destroy_descriptor_pool(self.pool, None) };
    }
}

impl Descriptors {
    pub(crate) fn new(
        gpu: &Arc<Gpu>,
        layouts: &[vk::DescriptorSetLayout],
        selector: vk::DescriptorBufferInfo,
        constants: [vk::DescriptorBufferInfo; 2],
        sampled_view: vk::ImageView,
        storage_view: vk::ImageView,
    ) -> Result<Self> {
        let device = &gpu.device;
        let sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(8),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(4),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(4),
        ];
        unsafe {
            let pool = device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(2)
                    .pool_sizes(&sizes),
                None,
            )?;
            let mut descriptors = Self {
                gpu: gpu.clone(),
                pool,
                sets: [vk::DescriptorSet::null(); 2],
            };
            descriptors.sets.copy_from_slice(
                &device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&[layouts[0], layouts[5]]),
                )?,
            );
            let sets = descriptors.sets;
            let cbvs = [selector, selector, constants[0], constants[1]];
            let selector = [selector; 4];
            let sampled = [vk::DescriptorImageInfo::default()
                .image_view(sampled_view)
                .image_layout(vk::ImageLayout::GENERAL); 4];
            let writable = [vk::DescriptorImageInfo::default()
                .image_view(storage_view)
                .image_layout(vk::ImageLayout::GENERAL); 4];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[0])
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&cbvs),
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[0])
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&sampled),
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[0])
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&writable),
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[1])
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&selector),
            ];
            device.update_descriptor_sets(&writes, &[]);
            Ok(descriptors)
        }
    }

    /// SAFETY: all descriptor contents remain resident until execution has completed.
    pub(crate) unsafe fn bind(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        layout: vk::PipelineLayout,
    ) {
        unsafe {
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                layout,
                0,
                &self.sets[..1],
                &[],
            );
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                layout,
                5,
                &self.sets[1..],
                &[],
            );
            // Zero selector index and compact heap base resolve the known LUT
            // byte-addressed slots to bindings 0 through 3.
            device.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, &[0; 32]);
        }
    }
}
struct Fixture<'a> {
    gpu: &'a Gpu,

    sampled: vk::ImageView,
    storage: vk::ImageView,
    commands: vk::CommandPool,
    done: vk::Fence,
    times: vk::QueryPool,
}

impl Drop for Fixture<'_> {
    fn drop(&mut self) {
        let device = &self.gpu.device;
        unsafe {
            device.destroy_query_pool(self.times, None);
            device.destroy_fence(self.done, None);
            device.destroy_command_pool(self.commands, None);

            device.destroy_image_view(self.sampled, None);
            device.destroy_image_view(self.storage, None);
        }
    }
}

pub(super) fn verify(
    gpu: &Arc<Gpu>,
    sets: &[vk::DescriptorSetLayout],
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
) -> Result<()> {
    use vk::{AccessFlags2 as Access, PipelineStageFlags2 as Stage};
    let device = &gpu.device;
    let sample_image = Image::new(
        gpu,
        2,
        vk::ImageType::TYPE_2D,
        vk::Extent3D {
            width: 2,
            height: 2,
            depth: 1,
        },
        1,
        1,
        0,
    )?;
    let lut = Image::new(
        gpu,
        10,
        vk::ImageType::TYPE_3D,
        vk::Extent3D {
            width: SIDE,
            height: SIDE,
            depth: 1,
        },
        1,
        1,
        4,
    )?;
    let uniform = Buffer::with_usage(
        gpu,
        8192,
        Placement::Mapped,
        vk::BufferUsageFlags::UNIFORM_BUFFER,
    )?;
    let readback = Buffer::new(gpu, READBACK_BYTES, Placement::Mapped)?;
    let constants = uniform
        .mapping()
        .context("LUT constants are not host visible")?
        .as_ptr()
        .cast::<u8>();
    let readback_ptr = readback
        .mapping()
        .context("LUT readback is not host visible")?
        .as_ptr()
        .cast::<u16>();
    // Descriptor indices reproduce the shader's selector. The first buffer
    // selects base 0; the second leaves the optional grading branch disabled.
    // The final buffer supplies the LUT input scale.
    unsafe {
        crate::spirv::probe::lut_constants(std::slice::from_raw_parts_mut(constants, 8192));
        readback_ptr.write_bytes(0xff, TEXELS * 4);
    }
    let mut fixture = Fixture {
        gpu,

        sampled: vk::ImageView::null(),
        storage: vk::ImageView::null(),
        commands: vk::CommandPool::null(),
        done: vk::Fence::null(),
        times: vk::QueryPool::null(),
    };
    let view = |image: &Image, kind| {
        vk::ImageViewCreateInfo::default()
            .image(image.image)
            .view_type(kind)
            .format(image.format)
            .subresource_range(image.range(image.aspect))
    };
    let presample = Sample::begin();
    let (gpu_time, record_time, submit_time);
    unsafe {
        fixture.sampled =
            device.create_image_view(&view(&sample_image, vk::ImageViewType::TYPE_2D), None)?;
        fixture.storage =
            device.create_image_view(&view(&lut, vk::ImageViewType::TYPE_3D), None)?;
        let uniform_info = |offset| {
            vk::DescriptorBufferInfo::default()
                .buffer(uniform.handle)
                .offset(offset)
                .range(4096)
        };
        let bindings = Descriptors::new(
            gpu,
            sets,
            uniform_info(0),
            [uniform_info(256), uniform_info(4096)],
            fixture.sampled,
            fixture.storage,
        )?;
        fixture.commands = device.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family),
            None,
        )?;
        let cmd = device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(fixture.commands)
                .command_buffer_count(1),
        )?[0];
        fixture.done = device.create_fence(&vk::FenceCreateInfo::default(), None)?;
        fixture.times = device.create_query_pool(
            &vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(2),
            None,
        )?;
        let recording = std::time::Instant::now();
        device.begin_command_buffer(
            cmd,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;
        device.cmd_reset_query_pool(cmd, fixture.times, 0, 2);
        sample_image.clear(cmd, [0.0; 4], false);
        let before = [
            sample_image.barrier(Stage::COMPUTE_SHADER, Access::SHADER_SAMPLED_READ, true),
            lut.barrier(Stage::COMPUTE_SHADER, Access::SHADER_STORAGE_WRITE, false),
        ];
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&before),
        );
        device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
        bindings.bind(device, cmd, layout);
        device.cmd_write_timestamp2(cmd, Stage::COMPUTE_SHADER, fixture.times, 0);
        device.cmd_dispatch(cmd, 1, 1, 1);
        device.cmd_write_timestamp2(cmd, Stage::COMPUTE_SHADER, fixture.times, 1);
        let after = vk::ImageMemoryBarrier2::default()
            .image(lut.image)
            .subresource_range(lut.range(lut.aspect))
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .src_stage_mask(Stage::COMPUTE_SHADER)
            .src_access_mask(crate::gpu::SHADER_WRITES)
            .dst_stage_mask(Stage::COPY)
            .dst_access_mask(Access::TRANSFER_READ);
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&[after]),
        );
        let region = vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(lut.aspect)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width: SIDE,
                height: SIDE,
                depth: 1,
            });
        device.cmd_copy_image_to_buffer(
            cmd,
            lut.image,
            vk::ImageLayout::GENERAL,
            readback.handle,
            &[region],
        );
        let host_ready = vk::MemoryBarrier2::default()
            .src_stage_mask(Stage::COPY)
            .src_access_mask(Access::TRANSFER_WRITE)
            .dst_stage_mask(Stage::HOST)
            .dst_access_mask(Access::HOST_READ);
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().memory_barriers(&[host_ready]),
        );
        device.end_command_buffer(cmd)?;
        record_time = recording.elapsed();
        let submitting = std::time::Instant::now();
        let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        device.queue_submit2(
            gpu.queue,
            &[vk::SubmitInfo2::default().command_buffer_infos(&commands)],
            fixture.done,
        )?;
        if let Err(error) = device.wait_for_fences(&[fixture.done], true, 5_000_000_000) {
            eprintln!("oldwolf LUT dispatch did not retire | {error:?}");
            std::process::exit(3);
        }
        submit_time = submitting.elapsed();
        let mut times = [0u64; 2];
        device.get_query_pool_results(
            fixture.times,
            0,
            &mut times,
            vk::QueryResultFlags::TYPE_64,
        )?;
        gpu_time = gpu_span(gpu, times);
        let pixels = std::slice::from_raw_parts(readback_ptr.cast::<[u16; 4]>(), TEXELS);
        ensure!(
            pixels
                .iter()
                .all(|texel| texel.iter().all(|channel| channel & 0x7c00 != 0x7c00)),
            "LUT output had unwritten or nonfinite texels"
        );
        println!(
            "oldwolf title LUT dispatch verified | texels={TEXELS} hash={} first={:04x?} last={:04x?} kernel-ms={:.3}",
            crate::spirv::probe::texel_hash(pixels),
            pixels[0],
            pixels[TEXELS - 1],
            gpu_time.as_secs_f64() * 1000.0
        );
    }
    presample.print("menu-LUT-fixture", 1, gpu_time, record_time, submit_time);
    Ok(())
}
