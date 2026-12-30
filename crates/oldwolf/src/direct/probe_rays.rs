//! Sky light that leaves and walls keep out (`SKY_RAYS_STOP`).
//!
//! `CS_ScreenProbe_RayMiss` gives the sky's light to every ray of the screen
//! probes, for without raytracing none of them hit anything. Right after it
//! [`State::record`] follows the rays through the depth picture and takes the
//! light from those that something stops (`oldwolf_probe_rays.hlsl`).

use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering},
};

use anyhow::Result;
use ash::vk;

use super::{Device, ambient, descriptors};
use crate::gpu::Gpu;

const SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_probe_rays.spv"));
/// `CS_ScreenProbe_RayMiss`, by the first digits of its container's hash.
pub(super) const PROGRAM: &str = "b48d48f8304e5bd3";
const SETS: usize = 64;
const RAYS_A_PROBE: u64 = 128;
const PROBE_BYTES: u64 = 12;
/// What a stopped ray keeps at `SKY_RAYS_STOP=100`: what stops it is lit too.
const LEAST_LEFT: f32 = 0.15;

/// Root table and dword of each, as b48d48f8 reads them.
const RAYS: (usize, u32) = (0, 0xE0 / 4);
const PROBES: (usize, u32) = (1, 0x180 / 4);
const FAR: (usize, u32) = (1, 0x1A0 / 4);
const LIGHT: (usize, u32) = (1, 0x1C0 / 4);
const CAMERA: (usize, u32) = (1, 0x120 / 4);
/// Where the camera's constants have one over the size of the picture.
const INVERSE_SIZE: usize = 0x4C;
const CONSTANT_BYTES: usize = INVERSE_SIZE + 8;

const R32_UINT: u32 = 42;
const R16_FLOAT: u32 = 54;
const R9G9B9E5: u32 = 67;

fn share() -> f32 {
    crate::live::int(crate::live::Id::SkyRaysStop) as f32 / 100.0
}

pub(super) struct Handles {
    rays: u64,
    probes: u64,
    far: u64,
    light: u64,
    camera: u64,
    depth: [Option<u64>; 2],
}

impl Handles {
    pub(super) fn capture(root: &super::root::Bound) -> Option<Self> {
        if share() <= 0.0 {
            return None;
        }
        let at = |(slot, dword): (usize, u32)| root.table_at(slot)?.checked_add(u64::from(dword) * 4);
        Some(Self {
            rays: at(RAYS)?,
            probes: at(PROBES)?,
            far: at(FAR)?,
            light: at(LIGHT)?,
            camera: at(CAMERA)?,
            depth: [at(ambient::DEPTH), at(ambient::DEPTH_LEGACY)],
        })
    }

    /// The depth is the only one the title's program does not name itself.
    pub(super) fn add_reads(&self, reads: &mut impl Extend<u64>) {
        reads.extend(self.depth.into_iter().flatten());
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Push {
    camera: [[f32; 3]; 3],
    inverse: [f32; 2],
    near_plane: f32,
    left: f32,
    probes: u32,
    rays_bda: u64,
    probes_bda: u64,
    light_bda: u64,
    far_bda: u64,
}

const _: () = assert!(std::mem::size_of::<Push>() == 88 && std::mem::offset_of!(Push, rays_bda) == 56);

struct Pass {
    gpu: Arc<Gpu>,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pool: vk::DescriptorPool,
    sets: Vec<vk::DescriptorSet>,
    next: AtomicUsize,
    pipeline: vk::Pipeline,
}

impl Drop for Pass {
    fn drop(&mut self) {
        let d = &self.gpu.device;
        unsafe {
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

impl Pass {
    fn new(gpu: &Arc<Gpu>) -> Result<Self> {
        let d = &gpu.device;
        let binding = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)];
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(std::mem::size_of::<Push>() as u32)];
        let size = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(SETS as u32)];
        unsafe {
            let set_layout = d
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding), None)?;
            let layouts = [set_layout];
            let layout = d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&push),
                None,
            )?;
            let pool = d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default().max_sets(SETS as u32).pool_sizes(&size),
                None,
            )?;
            let all = vec![set_layout; SETS];
            let sets = d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&all),
            )?;
            let pipeline = ambient::compile_spv(d, layout, SPV, c"main")?;
            Ok(Self { gpu: gpu.clone(), set_layout, layout, pool, sets, next: AtomicUsize::new(0), pipeline })
        }
    }

    unsafe fn record(&self, cmd: vk::CommandBuffer, depth: vk::ImageView, push: &Push) {
        let d = &self.gpu.device;
        let set = self.sets[self.next.fetch_add(1, Ordering::Relaxed) % SETS];
        let image =
            [vk::DescriptorImageInfo::default().image_view(depth).image_layout(vk::ImageLayout::GENERAL)];
        let write = [vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(&image)];
        unsafe {
            let bytes = std::slice::from_raw_parts((push as *const Push).cast::<u8>(), std::mem::size_of::<Push>());
            d.update_descriptor_sets(&write, &[]);
            ambient::compute_barrier(d, cmd);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[set], &[]);
            d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, bytes);
            d.cmd_dispatch(cmd, push.probes, 1, 1);
            ambient::compute_barrier(d, cmd);
        }
    }
}

#[derive(Default)]
pub(super) struct State {
    pass: OnceLock<std::result::Result<Pass, String>>,
    times: AtomicU64,
    refused: AtomicU32,
}

impl State {
    fn refuse(&self, why: std::fmt::Arguments<'_>) {
        if self.refused.fetch_add(1, Ordering::Relaxed) < 8 {
            eprintln!("oldwolf sky rays | not followed: {why}");
        }
    }

    pub(super) unsafe fn record(
        &self,
        device: &Device,
        cmd: vk::CommandBuffer,
        at: &Handles,
        batch_images: Option<&descriptors::BatchImages>,
    ) {
        let share = share();
        if share <= 0.0 {
            return;
        }
        let buffer = |what: &str, at: u64, formats: &[u32]| -> Option<(u64, u64)> {
            match descriptors::slot_at(device, at) {
                Some(descriptors::Slot::Plain { address, size, .. }) if formats.is_empty() => {
                    Some((address, u64::from(size)))
                }
                Some(descriptors::Slot::Buffer(view)) => match view.record_source() {
                    Ok((backing, offset, bytes, _, format, _)) if formats.is_empty() || formats.contains(&format) => {
                        Some((backing.address + offset, bytes))
                    }
                    Ok((.., format, _)) => {
                        self.refuse(format_args!("{what} has format {format}"));
                        None
                    }
                    Err(e) => {
                        self.refuse(format_args!("{what}: {e:#}"));
                        None
                    }
                },
                _ => {
                    self.refuse(format_args!("{what} is no buffer"));
                    None
                }
            }
        };
        let Some(rays) = buffer("rays", at.rays, &[R32_UINT]) else { return };
        let Some(probes) = buffer("probes", at.probes, &[]) else { return };
        let Some(light) = buffer("light", at.light, &[R32_UINT, R9G9B9E5]) else { return };
        let Some(far) = buffer("distance", at.far, &[R16_FLOAT]) else { return };
        // Never past the end of any of the four.
        let count = (rays.1 / 4).min(light.1 / 4).min(far.1 / 2) / RAYS_A_PROBE;
        let count = count.min(probes.1 / PROBE_BYTES).min(65535) as u32;
        if count == 0 || [rays.0, probes.0, light.0, far.0].iter().any(|a| *a == 0 || a % 4 != 0) {
            return self.refuse(format_args!("{count} probes, {rays:x?} {probes:x?} {light:x?} {far:x?}"));
        }

        let constants = match descriptors::slot_at(device, at.camera) {
            Some(
                descriptors::Slot::Constant { address, size } | descriptors::Slot::Plain { address, size, .. },
            ) if size as usize >= CONSTANT_BYTES => super::net_diag::title_bytes(address, CONSTANT_BYTES),
            _ => Vec::new(),
        };
        let inverse = |o: usize| {
            let v = f32::from_le_bytes(constants.get(o..o + 4)?.try_into().ok()?);
            (1e-4..0.1).contains(&v).then_some(v)
        };
        let (Some(camera), Some(x), Some(y)) =
            (ambient::camera(&constants), inverse(INVERSE_SIZE), inverse(INVERSE_SIZE + 4))
        else {
            return self.refuse(format_args!("no camera in {} bytes", constants.len()));
        };

        let view = |at: u64| match batch_images {
            Some(images) => images.views.get(&at).cloned(),
            None => match descriptors::slot_at(device, at) {
                Some(descriptors::Slot::Image(view)) => Some(view),
                _ => None,
            },
        };
        // The depth of the picture the probes' places are counted in, no other.
        let depth = at.depth.into_iter().flatten().filter_map(view).filter_map(|v| v.installed_view()).find(|d| {
            let e = d.image.extent;
            (e.width as f32 * x - 1.0).abs() < 0.02 && (e.height as f32 * y - 1.0).abs() < 0.02
        });
        let Some(depth) = depth else {
            return self.refuse(format_args!("no depth of {:.0}x{:.0}", 1.0 / x, 1.0 / y));
        };
        let pass = match self.pass.get_or_init(|| Pass::new(&device.gpu).map_err(|e| format!("{e:#}"))) {
            Ok(pass) => pass,
            Err(e) => return self.refuse(format_args!("{e}")),
        };
        let push = Push {
            camera,
            inverse: [x, y],
            near_plane: ambient::near_plane(&constants).unwrap_or(ambient::NEAR_PLANE),
            left: 1.0 + (LEAST_LEFT - 1.0) * share.min(1.0),
            probes: count,
            rays_bda: rays.0,
            probes_bda: probes.0,
            light_bda: light.0,
            far_bda: far.0,
        };
        unsafe { pass.record(cmd, depth.handle, &push) };
        let times = self.times.fetch_add(1, Ordering::Relaxed) + 1;
        if times == 1 || times % 1000 == 0 {
            println!(
                "oldwolf sky rays | followed {times} times, {count} probes, depth {}x{}, left {:.2}",
                depth.image.extent.width, depth.image.extent.height, push.left
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        image::Image,
        memory::{Buffer, Placement},
    };

    /// A point 5 m away in the left half, a wall a little nearer in the right
    /// half, open country behind: only the ray to the right is stopped.
    #[test]
    fn a_wall_keeps_the_sky_from_the_rays_it_stops() -> Result<()> {
        const SIZE: [u32; 2] = [64, 36];
        const LIGHT: u32 = 24 << 27 | 100 << 18 | 200 << 9 | 300;
        const FAR: u16 = 0x63D0; // 1000.0
        const NEAR: u16 = 0x4200; // 3.0
        let gpu = Gpu::open()?;
        let d = &gpu.device;
        let pass = Pass::new(&gpu)?;
        let extent = vk::Extent3D { width: SIZE[0], height: SIZE[1], depth: 1 };
        let image = Image::new(&gpu, 41, vk::ImageType::TYPE_2D, extent, 1, 1, 0)?;
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let view = unsafe {
            d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R32_SFLOAT)
                    .subresource_range(range),
                None,
            )?
        };
        let depth = Buffer::new(&gpu, 1 << 16, Placement::Mapped)?;
        let data = Buffer::new(&gpu, 1 << 16, Placement::Mapped)?;
        let words = |b: &Buffer| unsafe {
            std::slice::from_raw_parts_mut(b.mapping().unwrap().as_ptr().cast::<u32>(), 1 << 14)
        };
        for (i, texel) in words(&depth)[..(SIZE[0] * SIZE[1]) as usize].iter_mut().enumerate() {
            let ahead = if i as u32 % SIZE[0] >= 32 { 4.8f32 } else { 50.0 };
            *texel = (ambient::NEAR_PLANE / ahead).to_bits();
        }
        // Rays at 0, light at 1024, distances at 2048, probes at 3072 (words).
        // Along x, back along x, up, along x but stopped before, no ray.
        let rays = [0x1FFF | 4096 << 13, 4096 << 13, 4096 | 4096 << 13, 0x1FFF | 4096 << 13, u32::MAX, 0];
        let was = words(&data);
        was.fill(0);
        was[..6].copy_from_slice(&rays);
        was[1024..1152].fill(LIGHT);
        was[2048] = u32::from(FAR) | u32::from(FAR) << 16;
        was[2049] = u32::from(FAR) | u32::from(NEAR) << 16;
        was[2050] = u32::from(FAR) | u32::from(NEAR) << 16;
        was[3072] = 24 | 18 << 13;
        was[3073] = 5f32.to_bits();
        let push = Push {
            // The world is x to the right, y ahead, z up.
            camera: [[1.0, 0.0, 0.0], [0.0, 0.0, 0.5625], [0.0, 1.0, 0.0]],
            inverse: [1.0 / SIZE[0] as f32, 1.0 / SIZE[1] as f32],
            near_plane: ambient::NEAR_PLANE,
            left: 0.25,
            probes: 1,
            rays_bda: data.address,
            light_bda: data.address + 4096,
            far_bda: data.address + 8192,
            probes_bda: data.address + 12288,
        };
        let full = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::HOST_READ)];
        let made = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
            .new_layout(vk::ImageLayout::GENERAL)
            .image(image.image)
            .subresource_range(range)];
        unsafe {
            let pool =
                d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)?;
            let cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1),
            )?[0];
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&made));
            let region = [vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1),
                )
                .image_extent(extent)];
            d.cmd_copy_buffer_to_image(cmd, depth.handle, image.image, vk::ImageLayout::GENERAL, &region);
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&full));
            pass.record(cmd, view, &push);
            // A second time over the same rays must change nothing more.
            pass.record(cmd, view, &push);
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&full));
            d.end_command_buffer(cmd)?;
            let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&commands)], fence)?;
            d.wait_for_fences(&[fence], true, 5_000_000_000)?;
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
            d.destroy_image_view(view, None);
        }
        let now = words(&data);
        let light = |v: u32| {
            [v & 511, v >> 9 & 511, v >> 18 & 511].map(|m| m as f32 * 2f32.powi((v >> 27) as i32 - 24))
        };
        for (got, want) in light(now[1024]).iter().zip([75.0, 50.0, 25.0]) {
            assert!((got - want).abs() < 0.5, "stopped once: {got} for {want}");
        }
        assert_eq!(now[1025..1030], [LIGHT; 5], "all others keep the sky");
        let came = half(now[2048] as u16);
        assert!((1.0..2.0).contains(&came), "stopped after {came} m");
        assert_eq!(now[2048] >> 16, u32::from(FAR));
        assert_eq!(now[2049], u32::from(FAR) | u32::from(NEAR) << 16);
        assert_eq!(now[2050], u32::from(FAR) | u32::from(NEAR) << 16);
        Ok(())
    }

    fn half(v: u16) -> f32 {
        (1.0 + f32::from(v & 1023) / 1024.0) * 2f32.powi(i32::from(v >> 10 & 31) - 15)
    }
}
