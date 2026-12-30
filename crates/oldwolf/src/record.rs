use std::ops::Range;

use anyhow::{Context, Result, ensure};
use ash::vk::{self, AccessFlags2 as Access, PipelineStageFlags2 as Stage};

use crate::memory::Buffer;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Scope {
    stages: Stage,
    access: Access,
}

impl Scope {
    fn new(stages: Stage, access: Access) -> Self {
        Self { stages, access }
    }

    fn or(self, other: Self) -> Self {
        Self::new(self.stages | other.stages, self.access | other.access)
    }

    fn includes(self, other: Self) -> bool {
        self.stages.contains(other.stages) && self.access.contains(other.access)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct AccessState {
    write: Scope,
    reads: Scope,
    visible_to: Scope,
}

impl AccessState {
    fn change(&mut self, usage: Scope, writes: bool) -> Scope {
        if writes {
            let prior = self.write.or(self.reads);
            *self = Self {
                write: usage,
                ..Self::default()
            };
            return prior;
        }
        self.reads = self.reads.or(usage);
        if self.visible_to.includes(usage) {
            return Scope::default();
        }
        // Vulkan dependencies pair a stage with its access. Retain the latest
        // destination scope without combining it with a different pair.
        self.visible_to = usage;
        self.write
    }
}

#[derive(Clone)]
struct Segment {
    range: Range<u64>,
    access: AccessState,
}

#[derive(Default)]
struct Ranges(Vec<Segment>);

impl Ranges {
    /// Each segment records hazards for a non-overlapping range. Splitting on
    /// partial access keeps disjoint work independent, including in one slab.
    fn use_range(
        &mut self,
        range: Range<u64>,
        scope: Scope,
        writes: bool,
        update: &mut Vec<Segment>,
        mut barrier: impl FnMut(Range<u64>, Scope),
    ) {
        let first = self.0.partition_point(|s| s.range.end <= range.start);
        let last = self.0.partition_point(|s| s.range.start < range.end);
        let mut at = range.start;
        update.clear();
        let need = last - first + 2;
        if update.capacity() < need {
            update.reserve(need - update.len());
        }
        let mut join = |range: Range<u64>, state: AccessState| {
            if let Some(Segment { range: old, access }) = update.last_mut()
                && old.end == range.start
                && *access == state
            {
                old.end = range.end;
            } else {
                update.push(Segment {
                    range,
                    access: state,
                });
            }
        };
        let mut apply = |range: Range<u64>, mut state: AccessState| {
            let prior = state.change(scope, writes);
            if !prior.stages.is_empty() {
                barrier(range.clone(), prior);
            }
            (range, state)
        };
        for original in &self.0[first..last] {
            let lo = original.range.start.max(range.start);
            let hi = original.range.end.min(range.end);
            if original.range.start < lo {
                join(original.range.start..lo, original.access);
            }
            if at < lo {
                let (range, state) = apply(at..lo, AccessState::default());
                join(range, state);
            }
            let (range, state) = apply(lo..hi, original.access);
            join(range, state);
            at = hi;
            if hi < original.range.end {
                join(hi..original.range.end, original.access);
            }
        }
        if at < range.end {
            let (range, state) = apply(at..range.end, AccessState::default());
            join(range, state);
        }
        self.0.splice(first..last, update.drain(..));
    }
}

#[derive(Clone, Copy)]
pub(crate) struct BufferSpan {
    buffer: vk::Buffer,
    copy_id: u64,
    direct_guest: Option<u64>,
    start: u64,
    size: u64,
    address: vk::DeviceAddress,
}

impl BufferSpan {
    pub(crate) fn buffer(self) -> vk::Buffer {
        self.buffer
    }

    pub(crate) fn address(self) -> vk::DeviceAddress {
        self.address
    }

    pub(crate) fn offset(self) -> u64 {
        self.start
    }

    pub(crate) fn new(buffer: &Buffer, offset: u64, size: u64) -> Result<Self> {
        ensure!(
            size != 0
                && offset
                    .checked_add(size)
                    .is_some_and(|end| end <= buffer.size),
            "command span is outside its backing buffer",
        );
        let address = buffer
            .address
            .checked_add(offset)
            .context("buffer address overflow")?;
        Ok(Self {
            buffer: buffer.handle,
            copy_id: buffer.copy_id,
            direct_guest: buffer.direct_guest.map(|base| base + offset),
            start: offset,
            size,
            address,
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Packet {
    HostWrite(BufferSpan),
    Copy {
        source: BufferSpan,
        destination: BufferSpan,
    },
    ComputeCopy {
        source: BufferSpan,
        destination: BufferSpan,
        salt: u32,
    },
    HostRead(BufferSpan),
}

/// Image barriers in one call at most. AMD's driver copies the list of a call to
/// a stack of 256 KiB that the command buffer has, 72 bytes each, with more
/// beside it: 3,520 went through and 4,266 did not (see `image::Births`). When
/// the list gets its room and the rest does not, nothing is said at the call,
/// and the end of the command buffer is "out of host memory".
const BARRIERS_AT_ONCE: usize = 256;

/// The most textures whose copies went behind one barrier, since the start.
pub(crate) static MOST_TOGETHER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Copies of tiled textures whose detiling is recorded and whose part into the
/// image is not (`COPIES_TOGETHER`): one barrier for all of them, where each had
/// two and the card stood still at both.
#[derive(Default)]
pub(crate) struct Together {
    /// Bytes of the detile scratch that are taken.
    pub(crate) used: u64,
    images: Vec<vk::ImageMemoryBarrier2<'static>>,
    copies: Vec<(vk::Image, Vec<vk::BufferImageCopy>)>,
}

impl Together {
    pub(crate) fn has(&self, image: vk::Image) -> bool {
        self.copies.iter().any(|(at, _)| *at == image)
    }

    pub(crate) fn add(
        &mut self, image: vk::Image, barrier: vk::ImageMemoryBarrier2<'static>, regions: Vec<vk::BufferImageCopy>,
        used: u64,
    ) {
        self.images.push(barrier);
        self.copies.push((image, regions));
        self.used = used;
    }

    /// Records the copies out of `scratch`. Who writes to it next has to wait
    /// for them.
    ///
    /// SAFETY: `cmd` is open outside a render pass, the detiling is recorded in
    /// it, and scratch and images live until the card is past it.
    pub(crate) unsafe fn flush(&mut self, d: &ash::Device, cmd: vk::CommandBuffer, scratch: &Buffer) {
        if !self.copies.is_empty() {
            let detiled = [vk::BufferMemoryBarrier2::default()
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(scratch.handle)
                .size(scratch.size)
                .src_stage_mask(Stage::COMPUTE_SHADER)
                .src_access_mask(crate::gpu::SHADER_WRITES)
                .dst_stage_mask(Stage::COPY)
                .dst_access_mask(Access::TRANSFER_READ)];
            MOST_TOGETHER.fetch_max(self.images.len() as u64, std::sync::atomic::Ordering::Relaxed);
            let mut lots = self.images.chunks(BARRIERS_AT_ONCE);
            let before = vk::DependencyInfo::default()
                .buffer_memory_barriers(&detiled)
                .image_memory_barriers(lots.next().unwrap_or_default());
            unsafe {
                d.cmd_pipeline_barrier2(cmd, &before);
                for lot in lots {
                    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(lot));
                }
                for (image, regions) in &self.copies {
                    d.cmd_copy_buffer_to_image(cmd, scratch.handle, *image, vk::ImageLayout::GENERAL, regions);
                }
            }
        }
        self.images.clear();
        self.copies.clear();
        self.used = 0;
    }
}

pub(crate) struct Recording<'a> {
    device: &'a ash::Device,
    command: vk::CommandBuffer,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    timestamps: vk::QueryPool,
    timestamp_pending: bool,
    ranges: crate::by_number::Map<vk::Buffer, Ranges>,
    range_scratch: Vec<Segment>,
    fault_images: crate::by_number::Set<vk::Image>,
    barriers: Vec<vk::BufferMemoryBarrier2<'static>>,
    pub(crate) copy_scratch: Vec<Buffer>,
    pub(crate) depth_scratch: Option<std::sync::Arc<Buffer>>,
    pub(crate) depth_trace_batch: Option<u64>,
    pub(crate) detile_scratch: Option<std::sync::Arc<Buffer>>,
    pub(crate) together: Option<Together>,
    pub(crate) copies: crate::copy_backing::Batch,
    pub(crate) compute_bind_reuse: bool,
    /// More light of particles is written behind this command (`direct::ambient`).
    pub(crate) sparks_follow: bool,
    compute_pipeline: vk::Pipeline,
    compute_set: (vk::PipelineLayout, vk::DescriptorSet),
    compute_push_layout: vk::PipelineLayout,
    compute_push_len: u8,
    compute_push: [u32; 32],
    // A counted mesh call may span several render passes when an attachment
    // aliases a UAV. All of its draws consume the same GPU count snapshot.
}

impl<'a> Recording<'a> {
    pub(crate) fn new(
        device: &'a ash::Device,
        command: vk::CommandBuffer,
        layout: vk::PipelineLayout,
        pipeline: vk::Pipeline,
        timestamps: vk::QueryPool,
    ) -> Self {
        Self {
            device,
            command,
            layout,
            pipeline,
            timestamps,
            timestamp_pending: true,
            ranges: Default::default(),
            range_scratch: Vec::new(),
            fault_images: Default::default(),
            barriers: Vec::new(),
            copy_scratch: Vec::new(),
            depth_scratch: None,
            depth_trace_batch: None,
            detile_scratch: None,
            together: None,
            copies: Default::default(),
            compute_bind_reuse: false,
            sparks_follow: false,
            compute_pipeline: vk::Pipeline::null(),
            compute_set: (vk::PipelineLayout::null(), vk::DescriptorSet::null()),
            compute_push_layout: vk::PipelineLayout::null(),
            compute_push_len: 0,
            compute_push: [0; 32],
        }
    }

    pub(crate) fn reset_for(
        &mut self,
        command: vk::CommandBuffer,
        layout: vk::PipelineLayout,
        pipeline: vk::Pipeline,
        timestamps: vk::QueryPool,
    ) {
        self.command = command;
        self.layout = layout;
        self.pipeline = pipeline;
        self.timestamps = timestamps;
        self.timestamp_pending = true;
        self.ranges.clear();
        self.range_scratch.clear();
        self.fault_images.clear();
        self.barriers.clear();
        self.copy_scratch.clear();
        self.depth_scratch = None;
        self.depth_trace_batch = None;
        self.detile_scratch = None;
        self.together = None;
        self.copies = Default::default();
        self.compute_bind_reuse = false;
        self.sparks_follow = false;
        self.invalidate_compute_state();
    }

    #[inline]
    pub(crate) fn invalidate_compute_state(&mut self) {
        self.compute_pipeline = vk::Pipeline::null();
        self.compute_set = (vk::PipelineLayout::null(), vk::DescriptorSet::null());
        self.compute_push_layout = vk::PipelineLayout::null();
        self.compute_push_len = 0;
    }

    /// One contiguous push, even when several disjoint words differ.
    /// The old slice must be valid for this layout and command buffer.
    #[inline]
    fn changed_words(old: &[u32], new: &[u32]) -> std::ops::Range<usize> {
        let mut start = 0;
        let mut end = new.len();
        while start < end && start < old.len() && old[start] == new[start] {
            start += 1;
        }
        if end <= old.len() {
            while end > start && old[end - 1] == new[end - 1] {
                end -= 1;
            }
        }
        start..end
    }

    /// SAFETY: caller owns the open `cmd` matching `self.command`.
    #[inline]
    pub(crate) unsafe fn bind_compute_state(
        &mut self,
        d: &ash::Device,
        cmd: vk::CommandBuffer,
        pipeline: vk::Pipeline,
        layout: vk::PipelineLayout,
        set: vk::DescriptorSet,
        push: &[u32],
    ) -> (bool, bool, usize) {
        let bind_pipeline = self.compute_pipeline != pipeline;
        let bind_set = self.compute_set != (layout, set);
        let mut words = 0;
        unsafe {
            if bind_pipeline {
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                self.compute_pipeline = pipeline;
            }
            if bind_set {
                crate::buffer_views::bind(d, cmd, vk::PipelineBindPoint::COMPUTE, layout, set);
                self.compute_set = (layout, set);
            }
            if !push.is_empty() {
                let len = push.len();
                let old = &self.compute_push[..usize::from(self.compute_push_len)];
                let range = if self.compute_push_layout != layout || len > self.compute_push.len() {
                    0..len
                } else if self.compute_bind_reuse {
                    Self::changed_words(old, push)
                } else if old == push {
                    0..0
                } else {
                    0..len
                };
                if !range.is_empty() {
                    words = range.len();
                    let offset = (range.start * 4) as u32;
                    let bytes = std::slice::from_raw_parts(push[range.clone()].as_ptr().cast::<u8>(), words * 4);
                    d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::ALL, offset, bytes);
                    if len <= self.compute_push.len() {
                        self.compute_push_layout = layout;
                        self.compute_push_len = len as u8;
                        self.compute_push[range.clone()].copy_from_slice(&push[range]);
                    } else {
                        self.compute_push_layout = vk::PipelineLayout::null();
                        self.compute_push_len = 0;
                    }
                }
            }
        }
        (bind_pipeline, bind_set, words)
    }

    pub(crate) fn copy_scratch(
        &mut self,
        gpu: &std::sync::Arc<crate::gpu::Gpu>,
        bytes: u64,
    ) -> Result<BufferSpan> {
        if self
            .copy_scratch
            .last()
            .is_none_or(|buffer| buffer.size < bytes)
        {
            self.copy_scratch.push(Buffer::new(
                gpu,
                bytes.next_multiple_of(4096),
                crate::memory::Placement::Local,
            )?);
        }
        BufferSpan::new(self.copy_scratch.last().unwrap(), 0, bytes)
    }

    /// SAFETY: caller owns the open command buffer and keeps backing alive.
    pub(crate) unsafe fn fill_zero(&mut self, span: BufferSpan) {
        self.access(span, Stage::CLEAR, Access::TRANSFER_WRITE, true);
        unsafe {
            self.sync();
            self.device.cmd_fill_buffer(self.command, span.buffer, span.start, span.size, 0);
        }
    }

    /// SAFETY: caller owns the open command buffer and keeps backing alive.
    pub(crate) unsafe fn transfer_access(
        &mut self,
        span: BufferSpan,
        access: Access,
        writes: bool,
    ) {
        self.access(span, Stage::COPY, access, writes);
        unsafe { self.sync() };
    }

    /// SAFETY: caller owns the open command buffer and keeps backing alive.
    pub(crate) unsafe fn compute_uniforms(&mut self, uniforms: &[BufferSpan]) {
        for &span in uniforms {
            self.access(span, Stage::COMPUTE_SHADER, Access::UNIFORM_READ, false);
        }
        unsafe { self.sync() };
    }

    pub(crate) fn graphics_read(&mut self, span: BufferSpan, stage: Stage, access: Access) {
        self.access(span, stage, access, false);
    }

    pub(crate) unsafe fn flush_graphics_reads(&mut self) {
        unsafe { self.sync() };
    }

    // SAFETY: Recording's caller owns the open command buffer and keeps every
    // backing and pipeline live through completion of the resulting submission.
    pub(crate) unsafe fn record(&mut self, packets: &[Packet]) -> Result<()> {
        for packet in packets {
            match *packet {
                Packet::HostWrite(span) => self.access(span, Stage::HOST, Access::HOST_WRITE, true),
                Packet::HostRead(span) => {
                    self.access(span, Stage::HOST, Access::HOST_READ, false);
                    unsafe { self.sync() };
                }
                Packet::Copy {
                    source,
                    destination,
                } => {
                    validate_copy(source, destination)?;
                    self.access(source, Stage::COPY, Access::TRANSFER_READ, false);
                    self.access(destination, Stage::COPY, Access::TRANSFER_WRITE, true);
                    unsafe {
                        self.sync();
                        let region = vk::BufferCopy::default()
                            .src_offset(source.start)
                            .dst_offset(destination.start)
                            .size(source.size);
                        self.device.cmd_copy_buffer(
                            self.command,
                            source.buffer,
                            destination.buffer,
                            &[region],
                        );
                    }
                }
                Packet::ComputeCopy {
                    source,
                    destination,
                    salt,
                } => {
                    validate_copy(source, destination)?;
                    ensure!(
                        source.size.is_multiple_of(4)
                            && source.address.is_multiple_of(4)
                            && destination.address.is_multiple_of(4)
                            && source.size / 4 <= 65_535 * 64,
                        "compute copy needs word-aligned ranges and at most 65,535 groups",
                    );
                    self.access(
                        source,
                        Stage::COMPUTE_SHADER,
                        Access::SHADER_STORAGE_READ,
                        false,
                    );
                    self.access(
                        destination,
                        Stage::COMPUTE_SHADER,
                        crate::gpu::SHADER_WRITES,
                        true,
                    );
                    let words = (source.size / 4) as u32;
                    let mut constants = [0; 24];
                    constants[..8].copy_from_slice(&source.address.to_le_bytes());
                    constants[8..16].copy_from_slice(&destination.address.to_le_bytes());
                    constants[16..20].copy_from_slice(&words.to_le_bytes());
                    constants[20..].copy_from_slice(&salt.to_le_bytes());
                    unsafe {
                        self.sync();
                        self.invalidate_compute_state();
                        self.device.cmd_bind_pipeline(
                            self.command,
                            vk::PipelineBindPoint::COMPUTE,
                            self.pipeline,
                        );
                        self.device.cmd_push_constants(
                            self.command,
                            self.layout,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            &constants,
                        );
                        if self.timestamp_pending {
                            self.device.cmd_write_timestamp2(
                                self.command,
                                Stage::COMPUTE_SHADER,
                                self.timestamps,
                                0,
                            );
                        }
                        self.device
                            .cmd_dispatch(self.command, words.div_ceil(64), 1, 1);
                        if self.timestamp_pending {
                            self.device.cmd_write_timestamp2(
                                self.command,
                                Stage::COMPUTE_SHADER,
                                self.timestamps,
                                1,
                            );
                            self.timestamp_pending = false;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    pub(crate) fn note_image(&mut self, image: vk::Image) {
        if crate::fault::enabled() && self.fault_images.insert(image) {
            crate::fault::used(image);
        }
    }

    fn access(&mut self, span: BufferSpan, stages: Stage, access: Access, writes: bool) {
        if let Some(address) = span.direct_guest {
            self.copies.use_arena(address, span.size, writes);
        } else {
            self.copies.use_transfer(span.copy_id, span.start, span.size, writes);
        }
        self.ranges.entry(span.buffer).or_insert_with(|| {
            crate::fault::used(span.buffer);
            Ranges::default()
        }).use_range(
            span.start..span.start + span.size,
            Scope::new(stages, access),
            writes,
            &mut self.range_scratch,
            |bytes, prior| {
                self.barriers.push(
                    vk::BufferMemoryBarrier2::default()
                        .src_stage_mask(prior.stages)
                        .src_access_mask(prior.access)
                        .dst_stage_mask(stages)
                        .dst_access_mask(access)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(span.buffer)
                        .offset(bytes.start)
                        .size(bytes.end - bytes.start),
                );
            },
        );
    }

    unsafe fn sync(&mut self) {
        if !self.barriers.is_empty() {
            // SAFETY: all hazards name valid ranges in this live command buffer.
            unsafe {
                self.device.cmd_pipeline_barrier2(
                    self.command,
                    &vk::DependencyInfo::default().buffer_memory_barriers(&self.barriers),
                );
            }
            self.barriers.clear();
        }
    }
}

fn validate_copy(source: BufferSpan, destination: BufferSpan) -> Result<()> {
    ensure!(
        source.size == destination.size,
        "copy spans have different sizes"
    );
    ensure!(
        source.buffer != destination.buffer
            || source.start + source.size <= destination.start
            || destination.start + destination.size <= source.start,
        "copy spans overlap",
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_bind_reuse_updates_only_the_changed_span() {
        let old = [1, 2, 3, 4, 5];
        assert_eq!(Recording::changed_words(&old, &[1, 8, 3, 9, 5]), 1..4);
        assert_eq!(Recording::changed_words(&old, &[1, 2, 7]), 2..3);
        assert_eq!(Recording::changed_words(&old[..2], &old), 2..5);
        assert_eq!(Recording::changed_words(&[], &old), 0..5);
        assert!(Recording::changed_words(&old, &old).is_empty());
        assert!(Recording::changed_words(&old, &old[..3]).is_empty());

        // Every changed word, including a new tail, must reach the device.
        for len in 0..=32 {
            let before = [0_u32; 32];
            for start in 0..=len {
                let mut after = before;
                after[start..len].fill(1);
                for previous in 0..=32 {
                    let change = Recording::changed_words(&before[..previous], &after[..len]);
                    let mut device = [u32::MAX; 32];
                    device[..previous].fill(0);
                    device[change.clone()].copy_from_slice(&after[change]);
                    assert_eq!(&device[..len], &after[..len]);
                }
            }
        }
    }

    #[test]
    fn partial_read_tracks_its_writer_for_other_stages() {
        let copy = Scope::new(Stage::COPY, Access::TRANSFER_WRITE);
        let compute = Scope::new(Stage::COMPUTE_SHADER, Access::SHADER_STORAGE_READ);
        let host = Scope::new(Stage::HOST, Access::HOST_READ);
        let mut ranges = Ranges::default();
        let mut seen = Vec::new();
        let mut collect = |range, scope| seen.push((range, scope));
        let mut scratch = Vec::new();
        ranges.use_range(0..64, copy, true, &mut scratch, &mut collect);
        ranges.use_range(16..32, compute, false, &mut scratch, &mut collect);
        ranges.use_range(16..32, compute, false, &mut scratch, &mut collect);
        ranges.use_range(32..48, host, false, &mut scratch, &mut collect);
        ranges.use_range(8..16, host, false, &mut scratch, &mut collect);
        ranges.use_range(64..96, compute, false, &mut scratch, &mut collect);
        assert_eq!(seen, [(16..32, copy), (32..48, copy), (8..16, copy)]);
    }

    /// The driver takes a command buffer with the copies of 5,000 small textures.
    /// Only recorded: the card gets nothing.
    #[test]
    fn gpu_five_thousand_small_textures_are_recorded_together() {
        let gpu = crate::gpu::Gpu::open().expect("a card");
        let d = &gpu.device;
        let extent = vk::Extent3D { width: 4, height: 4, depth: 1 };
        let image = crate::image::Image::new(&gpu, 28, vk::ImageType::TYPE_2D, extent, 1, 1, 1).expect("an image");
        let scratch = Buffer::scratch(&gpu, 1 << 20).expect("a buffer");
        let region = vk::BufferImageCopy::default().image_extent(extent).image_subresource(
            vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1),
        );
        unsafe {
            let info = vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family);
            let pool = d.create_command_pool(&info, None).expect("a pool");
            let info = vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1);
            let cmd = d.allocate_command_buffers(&info).expect("a command buffer")[0];
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).expect("begin");
            let mut together = Together::default();
            for _ in 0..5000 {
                let barrier = image.barrier(Stage::COPY, Access::TRANSFER_WRITE, true);
                together.add(image.image, barrier, vec![region], 64);
            }
            together.flush(d, cmd, &scratch);
            let end = d.end_command_buffer(cmd);
            d.destroy_command_pool(pool, None);
            assert_eq!(end, Ok(()));
        }
    }

    #[test]
    fn overwrite_waits_for_readers_of_only_the_overlap() {
        let copy = Scope::new(Stage::COPY, Access::TRANSFER_WRITE);
        let compute = Scope::new(Stage::COMPUTE_SHADER, Access::SHADER_STORAGE_READ);
        let mut ranges = Ranges::default();
        let mut scratch = Vec::new();
        ranges.use_range(0..64, copy, true, &mut scratch, |_, _| unreachable!());
        ranges.use_range(10..42, compute, false, &mut scratch, |_, _| {});
        let mut conflicts = Vec::new();
        ranges.use_range(32..64, copy, true, &mut scratch, |bytes, scope| {
            conflicts.push((bytes, scope))
        });
        assert_eq!(conflicts, [(32..42, copy.or(compute)), (42..64, copy)]);
    }
}
