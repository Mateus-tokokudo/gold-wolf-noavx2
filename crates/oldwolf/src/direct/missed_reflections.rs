//! Reflections for the rays that found nothing (`MISSED_REFLECTIONS`).
//!
//! `CS_RayMiss` gives the sky to every reflected ray that the title's short way
//! over the screen lost, for without raytracing nothing else is found. After
//! `CS_ResolveScreenSpace`, which gives the found ones their light, and with
//! its own tables, [`State::record`] follows the lost ones farther
//! (`oldwolf_missed_reflections.hlsl`).

use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering},
};

use anyhow::{Context, Result};
use ash::vk;

use super::{Device, ambient, descriptors};
use crate::{
    gpu::Gpu,
    guest::core_memory,
    memory::{Buffer, Placement},
};

const SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_missed_reflections.spv"));
/// `CS_ResolveScreenSpace`, by the first digits of its container's hash.
pub(super) const PROGRAM: &str = "130d3d04172e5456";
const ROOM_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_missed_reflections_room.spv"));
/// The light of the room, a color for each of the two pictures of light, the
/// camera's side, and what was seen through glass: 64 x 36 bits for two kinds.
const ROOM_BYTES: u64 = 48 + 2 * 64 * 8;
#[cfg(test)]
const SIDE_AT: u64 = 32;
const SETS: usize = 64;
const SAMPLED: usize = 6;
const BINDINGS: usize = SAMPLED + 2;
/// Per kind of rays: followed, without a camera, found, written. Then the rays
/// that got the light of the room, that light, the rays of glass, those of them
/// on the room's side, and the rays of no glass for kind 0 and 1.
const COUNTS: usize = 18;
/// Every so many dispatches one is counted.
const COUNTED: u64 = 61;

/// Root table and byte of each, as 130d3d04 reads them.
const NORMALS: (usize, u64) = (1, 0x160);
const STARTS: (usize, u64) = (1, 0x1E0);
const FOUND: (usize, u64) = (1, 0x100);
const DISTANCES: (usize, u64) = (1, 0x1A0);
const LIGHT_NOW: (usize, u64) = (1, 0x180);
const LIGHT_BEFORE: (usize, u64) = (1, 0x140);
const MOVED: (usize, u64) = (0, 0x840);
const RESULT: (usize, u64) = (1, 0x200);
const CAMERA: (usize, u64) = (1, 0xA0);
const SCALE_NOW: (usize, u64) = (0, 0x2C0);
const SCALE_BEFORE: (usize, u64) = (0, 0x440);
/// The root constant with the kind of the rays: 0 takes the last picture.
const KIND: (usize, usize) = (2, 0);

fn share() -> f32 {
    crate::live::int(crate::live::Id::MissedReflections) as f32 / 100.0
}

/// Whether rays lost indoors get the light of the room.
pub(super) fn room_on() -> bool {
    crate::live::on(crate::live::Id::RoomReflections)
}

pub(super) struct Handles {
    kind: u32,
    sampled: [u64; SAMPLED],
    result: u64,
    camera: u64,
    light_scale: u64,
    out_scale: u64,
}

impl Handles {
    /// All of them are named by the title's program itself.
    pub(super) fn capture(root: &super::root::Bound) -> Option<Self> {
        if share() <= 0.0 && !room_on() {
            return None;
        }
        let at = |(slot, byte): (usize, u64)| root.table_at(slot)?.checked_add(byte);
        let kind = root.word_at(KIND.0, KIND.1)?;
        let (light, scale) = if kind == 0 { (LIGHT_BEFORE, SCALE_BEFORE) } else { (LIGHT_NOW, SCALE_NOW) };
        Some(Self {
            kind,
            sampled: [at(NORMALS)?, at(STARTS)?, at(FOUND)?, at(DISTANCES)?, at(light)?, at(MOVED)?],
            result: at(RESULT)?,
            camera: at(CAMERA)?,
            light_scale: at(scale)?,
            out_scale: at(SCALE_NOW)?,
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Push {
    camera_bda: u64,
    light_scale_bda: u64,
    out_scale_bda: u64,
    share: f32,
    kind: u32,
    turn: u32,
    count: u32,
    /// 0: not known where the picture is indoors.
    interior_bda: u64,
    room_bda: u64,
}

const _: () = assert!(std::mem::size_of::<Push>() == 56 && std::mem::offset_of!(Push, share) == 24);
/// Of the camera's constants, as far as the shader reads them.
const CAMERA_BYTES: u64 = 0x34;

struct Pass {
    gpu: Arc<Gpu>,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pool: vk::DescriptorPool,
    sets: Vec<vk::DescriptorSet>,
    next: AtomicUsize,
    pipeline: vk::Pipeline,
    room_pipeline: vk::Pipeline,
    counts: Buffer,
    room: Buffer,
    /// Whether `room` has been set to nothing.
    room_clear: AtomicBool,
}

impl Drop for Pass {
    fn drop(&mut self) {
        let d = &self.gpu.device;
        unsafe {
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline(self.room_pipeline, None);
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

fn kind_of(binding: usize) -> vk::DescriptorType {
    match binding {
        ..SAMPLED => vk::DescriptorType::SAMPLED_IMAGE,
        SAMPLED => vk::DescriptorType::STORAGE_IMAGE,
        _ => vk::DescriptorType::STORAGE_BUFFER,
    }
}

impl Pass {
    fn new(gpu: &Arc<Gpu>) -> Result<Self> {
        let d = &gpu.device;
        let bindings: [_; BINDINGS] = std::array::from_fn(|i| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i as u32)
                .descriptor_type(kind_of(i))
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        });
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(std::mem::size_of::<Push>() as u32)];
        let sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count((SETS * SAMPLED) as u32),
            vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(SETS as u32),
            vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(SETS as u32),
        ];
        let counts = Buffer::new(gpu, (COUNTS * 4) as u64, Placement::Mapped)?;
        // SAFETY: mapped, of that size, and not yet used by the card.
        unsafe { counts.mapping().context("counts")?.as_ptr().cast::<u8>().write_bytes(0, COUNTS * 4) };
        unsafe {
            let set_layout = d
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)?;
            let layouts = [set_layout];
            let layout = d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&push),
                None,
            )?;
            let pool = d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default().max_sets(SETS as u32).pool_sizes(&sizes),
                None,
            )?;
            let all = vec![set_layout; SETS];
            let sets = d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&all),
            )?;
            let pipeline = ambient::compile_spv(d, layout, SPV, c"main")?;
            let room_pipeline = ambient::compile_spv(d, layout, ROOM_SPV, c"room")?;
            Ok(Self {
                gpu: gpu.clone(),
                set_layout,
                layout,
                pool,
                sets,
                next: AtomicUsize::new(0),
                pipeline,
                room_pipeline,
                counts,
                room: Buffer::new(gpu, ROOM_BYTES, Placement::Local)?,
                room_clear: AtomicBool::new(false),
            })
        }
    }

    /// Of all counted dispatches the card is done with, as [`COUNTS`] has them.
    fn counted(&self) -> [u32; COUNTS] {
        let at = self.counts.mapping().map(|at| at.as_ptr().cast::<u32>().cast_const());
        // SAFETY: mapped as long as `self`, whole aligned words.
        std::array::from_fn(|i| at.map_or(0, |at| unsafe { at.add(i).read_volatile() }))
    }

    /// `views`: the sampled ones in the order of their bindings, then the result.
    unsafe fn record(
        &self,
        cmd: vk::CommandBuffer,
        views: [vk::ImageView; SAMPLED + 1],
        rays: vk::Extent2D,
        push: &Push,
    ) {
        let d = &self.gpu.device;
        let set = self.sets[self.next.fetch_add(1, Ordering::Relaxed) % SETS];
        let images = views.map(|view| {
            [vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL)]
        });
        let counts = [vk::DescriptorBufferInfo::default().buffer(self.counts.handle).range(vk::WHOLE_SIZE)];
        let writes: [_; BINDINGS] = std::array::from_fn(|i| {
            let write = vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(i as u32)
                .descriptor_type(kind_of(i));
            match images.get(i) {
                Some(image) => write.image_info(image),
                None => write.buffer_info(&counts),
            }
        });
        unsafe {
            let bytes = std::slice::from_raw_parts((push as *const Push).cast::<u8>(), std::mem::size_of::<Push>());
            d.update_descriptor_sets(&writes, &[]);
            if push.interior_bda != 0 && !self.room_clear.swap(true, Ordering::AcqRel) {
                d.cmd_fill_buffer(cmd, self.room.handle, 0, ROOM_BYTES, 0);
                let after = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&after));
            }
            ambient::compute_barrier(d, cmd);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[set], &[]);
            d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, bytes);
            if push.interior_bda != 0 {
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.room_pipeline);
                d.cmd_dispatch(cmd, 1, 1, 1);
                ambient::compute_barrier(d, cmd);
            }
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            d.cmd_dispatch(cmd, rays.width.div_ceil(8), rays.height.div_ceil(8), 1);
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
            eprintln!("oldwolf missed reflections | not followed: {why}");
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
        // Water has the sky over it, or what `share` finds.
        let interior_bda = if room_on() && at.kind != 2 { device.ambient.interior_map().unwrap_or(0) } else { 0 };
        if share <= 0.0 && interior_bda == 0 {
            return;
        }
        let view = |at: u64| {
            let view = match batch_images {
                Some(images) => images.views.get(&at).cloned(),
                None => match descriptors::slot_at(device, at) {
                    Some(descriptors::Slot::Image(view)) => Some(view),
                    _ => None,
                },
            }?;
            Some((view.spec_format(), view.installed_view()?))
        };
        let mut sampled = at.sampled.map(view);
        if at.kind != 0 && sampled[5].is_none() {
            // Not read then, but its place wants a picture.
            sampled[5] = sampled[3].clone();
        }
        if let Some(i) = sampled.iter().position(Option::is_none) {
            return self.refuse(format_args!("kind {}, no picture {i}", at.kind));
        }
        let sampled = sampled.map(Option::unwrap);
        let Some(result) = view(at.result) else {
            return self.refuse(format_args!("kind {}, no result", at.kind));
        };
        let rays = result.1.image.extent;
        let same = |i: usize| {
            let e: vk::Extent2D = sampled[i].1.image.extent;
            (e.width, e.height) == (rays.width, rays.height)
        };
        if sampled[0].0 != vk::Format::R32_UINT || !(0..3).all(same) {
            return self.refuse(format_args!(
                "kind {}, rays {:?} of {}x{} for {}x{}",
                at.kind, sampled[0].0, sampled[0].1.image.extent.width, sampled[0].1.image.extent.height,
                rays.width, rays.height
            ));
        }

        // The card writes the brightness, so it may be any kind of buffer.
        let place = |what: &str, handle: u64, least: u64| {
            use descriptors::Slot;
            // These two name the title's memory, which the card has elsewhere.
            let card = |address: u64, size: u32| {
                core_memory::resolve_cbv(&device.gpu, address, u64::from(size))
                    .map_or(0, |(buffer, offset)| buffer.address + offset)
            };
            let (address, size, sort) = match descriptors::slot_at(device, handle) {
                Some(Slot::Constant { address, size }) => (card(address, size), u64::from(size), "constants"),
                Some(Slot::Plain { address, size, .. }) => (card(address, size), u64::from(size), "plain"),
                Some(Slot::Buffer(view)) => match view.record_source() {
                    Ok((backing, offset, bytes, ..)) => (backing.address + offset, bytes, "buffer"),
                    Err(_) => (0, 0, "a buffer without memory"),
                },
                Some(Slot::Image(_)) => (0, 0, "a picture"),
                Some(Slot::Null) => (0, 0, "null"),
                Some(_) => (0, 0, "something else"),
                None => (0, 0, "an empty place"),
            };
            let good = address != 0 && address % 4 == 0 && size >= least;
            if !good {
                self.refuse(format_args!("kind {}, {what}: {sort} at {address:#x}, {size} bytes", at.kind));
            }
            good.then_some(address)
        };
        let (Some(camera_bda), Some(light_scale_bda), Some(out_scale_bda)) = (
            place("camera", at.camera, CAMERA_BYTES),
            place("brightness of the light", at.light_scale, 4),
            place("brightness of the result", at.out_scale, 8),
        ) else {
            return;
        };
        let pass = match self.pass.get_or_init(|| Pass::new(&device.gpu).map_err(|e| format!("{e:#}"))) {
            Ok(pass) => pass,
            Err(e) => return self.refuse(format_args!("{e}")),
        };
        let times = self.times.fetch_add(1, Ordering::Relaxed) + 1;
        let push = Push {
            camera_bda,
            light_scale_bda,
            out_scale_bda,
            share,
            kind: at.kind,
            turn: times as u32 & 1023,
            count: u32::from(times % COUNTED == 0),
            interior_bda,
            room_bda: pass.room.address,
        };
        let handles = std::array::from_fn(|i| if i < SAMPLED { sampled[i].1.handle } else { result.1.handle });
        unsafe { pass.record(cmd, handles, rays, &push) };
        if times == 1 || times % 1000 == 0 {
            println!(
                "oldwolf missed reflections | followed {times} times, kind {}, {}x{} rays, distances {:?} {}x{}, light {:?}, result {:?} | of one in {COUNTED}, per kind [followed, no camera, found, written]: {:?}",
                at.kind, rays.width, rays.height, sampled[3].0, sampled[3].1.image.extent.width,
                sampled[3].1.image.extent.height, sampled[4].0, result.0,
                &pass.counted().as_chunks::<4>().0[..3]
            );
            let counts = pass.counted();
            println!(
                "oldwolf room reflections | indoors known={} rays that got the room's light={} light={:.4} | of glass={} in a room={} | of no glass={:?}",
                interior_bda != 0, counts[12], f32::from_bits(counts[13]), counts[14], counts[15], &counts[16..]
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

    const W: usize = 64;
    const H: usize = 36;
    const UP: f32 = 0.5625;
    const WALL: f32 = 20.0;
    const SKY_SEEN: [f32; 4] = [0.5, 0.5, 0.5, 0.0];

    /// Water 1.5 m below the camera, a red wall 20 m ahead up to `top` metres,
    /// sky above it. A beam 2.5 m ahead hides the picture's heights in `beam`.
    /// Gives what the rays from the water found, by row.
    fn mirrored(gpu: &Arc<Gpu>, normal: u32, top: f32, beam: std::ops::Range<f32>) -> Result<Vec<[f32; 4]>> {
        let (got, counts) = scene(gpu, normal, top, beam, 2, false)?;
        assert!(counts[8] > 0 && counts[9] == 0 && counts[11] <= counts[10], "of water: {counts:?}");
        assert_eq!(counts[..8], [0; 8]);
        Ok(got)
    }

    /// The same for rays of any kind; `indoor`: all but the sky is a room.
    fn scene(
        gpu: &Arc<Gpu>,
        normal: u32,
        top: f32,
        beam: std::ops::Range<f32>,
        kind: u32,
        indoor: bool,
    ) -> Result<(Vec<[f32; 4]>, [u32; COUNTS])> {
        scene_to(gpu, normal, top, beam, kind, indoor, WALL, None, None)
    }

    /// The same with the wall `far` metres ahead. `glass`: the rays start at a
    /// pane half as far as the picture, and how much of what is beside it is
    /// indoors. All that is seen through it says the contrary. `was`: the side
    /// the camera was on before.
    fn scene_to(
        gpu: &Arc<Gpu>,
        normal: u32,
        top: f32,
        beam: std::ops::Range<f32>,
        kind: u32,
        indoor: bool,
        far: f32,
        glass: Option<f32>,
        was: Option<f32>,
    ) -> Result<(Vec<[f32; 4]>, [u32; COUNTS])> {
        let d = &gpu.device;
        let pass = Pass::new(gpu)?;
        let extent = vk::Extent3D { width: W as u32, height: H as u32, depth: 1 };
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        // As the shader has them; the formats of the title's console kind.
        let formats = [
            (42, vk::Format::R32_UINT, 1),
            (41, vk::Format::R32_SFLOAT, 1),
            (41, vk::Format::R32_SFLOAT, 1),
            (41, vk::Format::R32_SFLOAT, 1),
            (2, vk::Format::R32G32B32A32_SFLOAT, 4),
            (16, vk::Format::R32G32_SFLOAT, 2),
            (2, vk::Format::R32G32B32A32_SFLOAT, 4),
        ];
        let mut images = Vec::new();
        for (kind, format, _) in formats {
            let image = Image::new(gpu, kind, vk::ImageType::TYPE_2D, extent, 1, 1, 4)?;
            let view = unsafe {
                d.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image.image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(format)
                        .subresource_range(range),
                    None,
                )?
            };
            images.push((image, view));
        }
        const PART: usize = 1 << 16;
        let data = Buffer::new(gpu, (PART * 11) as u64, Placement::Mapped)?;
        let words = unsafe {
            std::slice::from_raw_parts_mut(data.mapping().unwrap().as_ptr().cast::<u32>(), PART * 11 / 4)
        };
        let there = |y: f32| {
            let water = if y < 0.0 { 1.5 / (-y * UP) } else { f32::MAX };
            let (ahead, color) = if beam.contains(&y) {
                (2.5, [0.0, 0.0, 3.0])
            } else if water < far {
                (water, [0.0, 7.0, 0.0])
            } else if y * UP * far < top {
                (far, [2.0, 0.0, 0.0])
            } else {
                (1.27e7, [0.0, 0.0, 9.0]) // the game's own sky
            };
            (water, ahead, color)
        };
        for i in 0..160 * 90 {
            let (water, ahead, _) = there(1.0 - (i / 160) as f32 * 2.0 / 90.0 - 1.0 / 90.0);
            words[PART * 9 / 4 + i * 2] = ahead.to_bits();
            words[PART * 9 / 4 + i * 2 + 1] = if ahead > far { 0.0f32 } else { 1.0 }.to_bits();
            if let Some(beside) = glass {
                let inside = if water < far { 1.0 - beside } else { beside };
                words[PART * 9 / 4 + i * 2 + 1] = inside.to_bits();
            }
        }
        for i in 0..W * H {
            let (water, ahead, color) = there(1.0 - (i / W) as f32 * 2.0 / H as f32 - 1.0 / H as f32);
            // The first column's rays are none, the second's have found something.
            let word = normal | if i % W == 0 { 1 << 30 } else { ((i % W % 2) as u32) << 31 };
            let put = |words: &mut [u32], part: usize, n: usize, v: &[f32]| {
                for (k, v) in v.iter().enumerate() {
                    words[part * PART / 4 + i * n + k] = v.to_bits();
                }
            };
            words[i] = if water < far { word } else { u32::MAX };
            put(words, 1, 1, &[if glass.is_some() { ahead.min(100.0) * 0.5 } else { ahead }]);
            put(words, 2, 1, &[if i % W == 1 { 3.0 } else { -1.0 }]);
            put(words, 3, 1, &[if i % 2 == 0 { ahead } else { -ahead }]);
            put(words, 4, 4, &[color[0], color[1], color[2], 1.0]);
            put(words, 5, 2, &[0.0, 0.0]);
            put(words, 6, 4, &SKY_SEEN);
        }
        let scales = PART * 7 / 4;
        words[scales] = 2f32.to_bits();
        words[scales + 1] = 0.5f32.to_bits();
        // The world is x to the right, y ahead, z up: of each what the
        // picture's right, up and straight ahead have.
        for (i, v) in [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, UP, 0.0f32].into_iter().enumerate() {
            words[scales + 64 + 4 + i] = v.to_bits();
        }
        let push = Push {
            camera_bda: data.address + (PART * 7 + 256) as u64,
            light_scale_bda: data.address + (PART * 7) as u64,
            out_scale_bda: data.address + (PART * 7) as u64,
            share: 1.0,
            kind,
            turn: 5,
            count: 1,
            interior_bda: if indoor { data.address + (PART * 9) as u64 } else { 0 },
            room_bda: pass.room.address,
        };
        let full = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::HOST)
            .dst_access_mask(
                vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::HOST_READ,
            )];
        let made: Vec<_> = images
            .iter()
            .map(|(image, _)| {
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .image(image.image)
                    .subresource_range(range)
            })
            .collect();
        let region = |part: usize| {
            [vk::BufferImageCopy::default()
                .buffer_offset((part * PART) as u64)
                .image_subresource(
                    vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1),
                )
                .image_extent(extent)]
        };
        let general = vk::ImageLayout::GENERAL;
        unsafe {
            let pool =
                d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)?;
            let cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1),
            )?[0];
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&made));
            for (i, (image, _)) in images.iter().enumerate() {
                d.cmd_copy_buffer_to_image(cmd, data.handle, image.image, general, &region(i));
            }
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&full));
            if let Some(was) = was {
                pass.room_clear.store(true, Ordering::Relaxed);
                d.cmd_fill_buffer(cmd, pass.room.handle, 0, ROOM_BYTES, 0);
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&full));
                let side: Vec<u8> = [was, 1.0].iter().flat_map(|v| v.to_le_bytes()).collect();
                d.cmd_update_buffer(cmd, pass.room.handle, SIDE_AT, &side);
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&full));
            }
            pass.record(cmd, std::array::from_fn(|i| images[i].1), vk::Extent2D { width: W as u32, height: H as u32 }, &push);
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&full));
            d.cmd_copy_image_to_buffer(cmd, images[SAMPLED].0.image, general, data.handle, &region(8));
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&full));
            d.end_command_buffer(cmd)?;
            let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&commands)], fence)?;
            d.wait_for_fences(&[fence], true, 5_000_000_000)?;
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
            for (_, view) in &images {
                d.destroy_image_view(*view, None);
            }
        }
        let out = &words[PART * 8 / 4..];
        let got = (0..W * H).map(|i| std::array::from_fn(|k| f32::from_bits(out[i * 4 + k]))).collect();
        Ok((got, pass.counted()))
    }

    fn row(y: f32) -> usize {
        ((1.0 - y) * 0.5 * H as f32) as usize
    }

    #[test]
    fn water_mirrors_the_wall_and_keeps_the_sky_above_it() -> Result<()> {
        let gpu = Gpu::open()?;
        let red = |v: &[f32; 4]| v[0] == 2.0 && v[1] == 0.0 && v[2] == 0.0;
        // Straight up.
        let got = mirrored(&gpu, 2047 | 2047 << 12, 5.0, 0.0..0.0)?;
        let at = |y: f32| &got[row(y) * W..][..W];
        let wall = at(-0.4)[2..].iter().filter(|v| red(v)).count();
        assert!(wall >= W - 4, "the wall is seen in {wall} of {} rays: {:?}", W - 2, at(-0.4)[9]);
        assert!(at(-0.95).iter().all(|v| *v == SKY_SEEN), "over the wall there is sky: {:?}", at(-0.95)[9]);
        assert_eq!(at(-0.4)[..2], [SKY_SEEN; 2], "no ray, and one that has its light");
        assert!(got[..row(0.0) * W].iter().all(|v| *v == SKY_SEEN), "nothing where no water is");
        assert!(got.iter().all(|v| *v == SKY_SEEN || red(v)), "water does not mirror itself");

        // Leaning to the camera: the rays leave the picture at its top, over a
        // wall that goes on there.
        let got = mirrored(&gpu, 2047 | 1746 << 12, 1000.0, 0.0..0.0)?;
        let wall = got[row(-0.5) * W..][2..W].iter().filter(|v| red(v)).count();
        assert!(wall > W * 3 / 4, "beyond the edge the wall is seen in {wall} rays");
        Ok(())
    }

    /// Far islands: over 400 m the water goes on in a few big steps.
    #[test]
    fn water_mirrors_a_far_shore_and_keeps_the_sky_above_it() -> Result<()> {
        let gpu = Gpu::open()?;
        let red = |v: &[f32; 4]| v[0] == 2.0 && v[1] == 0.0 && v[2] == 0.0;
        for far in [600.0f32, 1500.0, 5000.0] {
            let (got, _) = scene_to(&gpu, 2047 | 2047 << 12, far * 0.4, 0.0..0.0, 2, false, far, None, None)?;
            let shore = got[row(-0.4) * W..][2..W].iter().filter(|v| red(v)).count();
            assert!(shore >= W - 6, "the shore {far} m away is seen in {shore} of {} rays", W - 2);
            let over = got[row(-0.95) * W..][..W].iter().filter(|v| **v != SKY_SEEN).count();
            assert_eq!(over, 0, "over the shore {far} m away there is sky");
        }
        Ok(())
    }

    #[test]
    fn a_ray_lost_indoors_takes_the_rooms_light_and_not_the_windows() -> Result<()> {
        let gpu = Gpu::open()?;
        let up = 2047 | 2047 << 12;
        // These went over the wall, to the blue sky.
        let lost = row(-0.95) * W + 2..row(-0.95) * W + W;
        let (outdoors, counts) = scene(&gpu, up, 5.0, 0.0..0.0, 1, false)?;
        assert!(outdoors[lost.clone()].iter().all(|v| *v == SKY_SEEN), "not known to be indoors: {:?}", outdoors[lost.start]);
        assert_eq!(counts[12], 0);

        let (got, counts) = scene(&gpu, up, 5.0, 0.0..0.0, 1, true)?;
        let light = |v: &[f32; 4]| 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2];
        for v in &got[lost] {
            // Between the wall and the floor, and nothing of the window's blue.
            assert!(light(v) > 0.426 && light(v) < 5.0 && v[2] == 0.0, "the light of the room: {v:?}");
        }
        assert!(counts[12] > 0 && (0.426..5.0).contains(&f32::from_bits(counts[13])), "{counts:?}");
        assert_eq!(got[row(-0.95) * W..][..2], [SKY_SEEN; 2], "no ray, and one that has its light");
        // Water is not indoors, whatever the map has, and what it found it keeps.
        let (water, _) = scene(&gpu, up, 5.0, 0.0..0.0, 2, true)?;
        let red = |v: &[f32; 4]| v[0] == 2.0 && v[1] == 0.0;
        assert_eq!(water[row(-0.95) * W + 9], SKY_SEEN);
        assert!(water[row(-0.4) * W..][2..W].iter().filter(|v| red(v)).count() >= W - 4);
        Ok(())
    }

    /// A pane before a room: from the street it has the sky whole, and in a
    /// room the room's light whole, whatever is seen through it.
    #[test]
    fn glass_goes_by_the_cameras_side_of_it() -> Result<()> {
        let gpu = Gpu::open()?;
        let up = 2047 | 2047 << 12;
        let (street, counts) = scene_to(&gpu, up, 5.0, 0.0..0.0, 1, true, WALL, Some(0.0), None)?;
        assert_eq!(counts[12], 0, "no ray of the pane takes the room's light in the street");
        assert!(street.iter().any(|v| *v == SKY_SEEN));
        let (hall, counts) = scene_to(&gpu, up, 5.0, 0.0..0.0, 1, true, WALL, Some(1.0), None)?;
        assert!(counts[12] > 0 && counts[14] > 0 && counts[15] == counts[14], "{counts:?}");
        let sky = (0..W * H).filter(|i| i % W >= 2 && hall[*i] == SKY_SEEN && street[*i] == SKY_SEEN).filter(|i| i / W > row(-0.2)).count();
        assert_eq!(sky, 0, "no piece of the pane keeps the sky in a room");
        // Close to a door from the street: the frame is the room's, the rest is
        // seen through the pane. And no single picture takes the camera out.
        let (door, counts) = scene_to(&gpu, up, 5.0, 0.0..0.0, 1, true, WALL, Some(1.0), Some(0.0))?;
        assert!(counts[12] == 0 && counts[14] > 0 && counts[15] == 0, "{counts:?}");
        assert!(door == street, "the whole pane has the sky");
        let (_, counts) = scene_to(&gpu, up, 5.0, 0.0..0.0, 1, true, WALL, Some(0.0), Some(1.0))?;
        assert!(counts[14] > 0 && counts[15] == counts[14], "{counts:?}");
        Ok(())
    }

    /// A door's pane that is itself in the picture of distances is no glass by
    /// that, and the map has it in the room: seen from the street it has the sky
    /// all the same, the floor behind it the room's light, and so both inside.
    #[test]
    fn what_stands_upright_before_a_room_mirrors_the_street() -> Result<()> {
        let gpu = Gpu::open()?;
        let (up, to_camera) = (2047 | 2047 << 12, 2047);
        for kind in [0, 1] {
            let lit = |normal, was| -> Result<u32> {
                let (_, counts) = scene_to(&gpu, normal, 5.0, 0.0..0.0, kind, true, WALL, None, Some(was))?;
                assert_eq!(counts[14], 0, "none of them counts as glass");
                Ok(counts[12])
            };
            assert_eq!(lit(to_camera, 0.0)?, 0, "kind {kind}: the door from the street");
            assert!(lit(up, 0.0)? > 0, "kind {kind}: the floor from the street");
            assert!(lit(to_camera, 1.0)? > 0, "kind {kind}: a wall in the room");
        }
        Ok(())
    }

    /// The driver of an RX 580 once took every ray's surface for one that looks
    /// down (see `main` of the shader): only water, which knows its up, found things.
    #[test]
    fn rays_that_are_not_from_water_find_the_wall_too() -> Result<()> {
        let gpu = Gpu::open()?;
        for kind in [0, 1] {
            let (_, counts) = scene(&gpu, 2047 | 2047 << 12, 1000.0, 0.0..0.0, kind, false)?;
            let [followed, _, found, _] = std::array::from_fn(|i| counts[kind as usize * 4 + i]);
            assert!(followed > 0 && found == followed, "kind {kind}: {counts:?}");
        }
        // A floor that leans a lot sends them elsewhere.
        let (straight, _) = scene(&gpu, 2047 | 2047 << 12, 5.0, 0.0..0.0, 1, false)?;
        let (leaning, _) = scene(&gpu, 2047 | 1500 << 12, 5.0, 0.0..0.0, 1, false)?;
        assert!(straight != leaning, "the surface's way counts");
        Ok(())
    }

    #[test]
    fn a_ray_hidden_to_its_end_takes_what_it_came_closest_to() -> Result<()> {
        let gpu = Gpu::open()?;
        let red = |v: &[f32; 4]| v[0] == 2.0 && v[1] == 0.0 && v[2] == 0.0;
        // Where such a ray meets the wall the beam is before it; it comes out
        // over the beam when it is behind the wall already.
        let got = mirrored(&gpu, 2047 | 2047 << 12, 1000.0, -0.1..0.2)?;
        let line = &got[row(-0.4) * W..][2..W];
        let wall = line.iter().filter(|v| red(v)).count();
        assert!(wall >= W - 4, "the wall is seen in {wall} of {} rays: {:?}", W - 2, line[9]);
        // Nothing but the beam far before the ray: not known, it keeps the sky.
        let got = mirrored(&gpu, 2047 | 2047 << 12, 1000.0, -0.1..1.0)?;
        let line = &got[row(-0.4) * W..][..W];
        assert!(line.iter().all(|v| *v == SKY_SEEN), "the beam is not mirrored from behind: {:?}", line[9]);
        Ok(())
    }
}
