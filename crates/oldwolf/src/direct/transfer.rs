use super::{
    BufferSpan, BufferView, Command, Device, List, Ref, Resource, ResourceDesc, This,
    com,
};
use crate::record::Recording;
use anyhow::{Context, Result, ensure};
use ash::vk;

#[derive(Clone, Copy)]
#[repr(C)]
pub(super) struct Footprint {
    offset: u64,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    pitch: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
union LocationData {
    subresource: u32,
    footprint: Footprint,
}

#[repr(C)]
pub(super) struct Location {
    resource: This,
    kind: u32,
    data: LocationData,
}

const _: () = assert!(size_of::<Footprint>() == 32 && size_of::<Location>() == 48);

const INVALID: Footprint = Footprint {
    offset: u64::MAX,
    format: u32::MAX,
    width: u32::MAX,
    height: u32::MAX,
    depth: u32::MAX,
    pitch: u32::MAX,
};

/// Bytes per compressed block, or per texel for an uncompressed format.
pub(super) fn block(format: u32) -> Option<(u32, u32)> {
    Some(match format {
        1..=4 => (1, 16),
        5..=8 => (1, 12),
        9..=18 => (1, 8),
        23..=43 | 67 | 87..=93 => (1, 4),
        48..=59 | 85 | 86 | 115 => (1, 2),
        60..=65 => (1, 1),
        70..=72 | 79..=81 => (4, 8),
        73..=78 | 82..=84 | 94..=99 => (4, 16),
        _ => return None,
    })
}

fn layout(desc: &ResourceDesc, subresource: u32, base: u64) -> Option<(Footprint, u32, u64, u64)> {
    let levels = if desc.dimension == 1 {
        1
    } else {
        desc.image_geometry().ok()?.2
    };
    let slices = if desc.dimension == 4 {
        1
    } else {
        u32::from(desc.depth_or_array_size)
    };
    let per_plane = levels.checked_mul(slices)?;
    let combined = matches!(desc.format, 19 | 20 | 44 | 45 | 118);
    let (format, pitch_alignment) = match (desc.format, subresource.checked_div(per_plane)?) {
        (19 | 20 | 44 | 45, 0) => (39, 512),
        (118, 0) => (53, 512),
        (_, 1) if combined => (60, 512),
        (_, 0) => (desc.format, 256),
        _ => return None,
    };
    if !(1..=4).contains(&desc.dimension)
        || desc.width == 0
        || desc.height == 0
        || desc.sample_count != 1
    {
        return None;
    }
    let level = subresource % levels;
    let width = (u32::try_from(desc.width).ok()?.checked_shr(level)?).max(1);
    let height = (desc.height.checked_shr(level)?).max(1);
    let depth = if desc.dimension == 4 {
        (u32::from(desc.depth_or_array_size).checked_shr(level)?).max(1)
    } else {
        1
    };
    let (group, bytes) = if desc.dimension == 1 {
        (1, 1)
    } else {
        block(format)?
    };
    let rows = height.div_ceil(group);
    let row_bytes = u64::from(width.div_ceil(group)) * u64::from(bytes);
    let pitch = u32::try_from(row_bytes.checked_next_multiple_of(pitch_alignment)?).ok()?;
    let offset = base.checked_next_multiple_of(512)?;
    let len = (u64::from(rows) * u64::from(depth) - 1)
        .checked_mul(u64::from(pitch))?
        .checked_add(row_bytes)?;
    let footprint = Footprint {
        offset,
        format,
        width,
        height,
        depth,
        pitch,
    };
    Some((footprint, rows, row_bytes, offset.checked_add(len)?))
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "system" fn footprints(
    _: This,
    desc: *const ResourceDesc,
    first: u32,
    count: u32,
    base: u64,
    output: *mut Footprint,
    rows: *mut u32,
    row_bytes: *mut u64,
    total: *mut u64,
) {
    let desc = unsafe { desc.as_ref() };
    let mut cursor = base;
    let mut valid = desc.is_some();
    for i in 0..count {
        let shape = desc.and_then(|desc| layout(desc, first.checked_add(i)?, cursor));
        let (entry, row_count, row_size, end) =
            shape.unwrap_or((INVALID, u32::MAX, u64::MAX, cursor));
        cursor = end;
        valid &= shape.is_some();
        let i = i as usize;
        unsafe {
            if !output.is_null() {
                output.add(i).write(entry);
            }
            if !rows.is_null() {
                rows.add(i).write(row_count);
            }
            if !row_bytes.is_null() {
                row_bytes.add(i).write(row_size);
            }
        }
    }
    if !total.is_null() {
        unsafe { total.write(if valid { cursor - base } else { u64::MAX }) };
    }
}

/// Allow `CopyTextureRegion` subresource-to-subresource (`kind 0 -> 0`) copies
/// via `vkCmdCopyImage`. Set `OLDWOLF_TEX_COPY_SUBRESOURCE=0` to restore the
/// legacy error path.
fn subresource_copy_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("OLDWOLF_TEX_COPY_SUBRESOURCE").is_none_or(|v| v != "0")
    })
}

pub(super) struct ImageCopy {
    pub(super) src: Ref<Resource>,
    pub(super) dst: Ref<Resource>,
    regions: Vec<vk::ImageCopy>,
    staged_texel_bytes: Option<u64>,
}

impl ImageCopy {
    pub(super) unsafe fn writeback(
        &self,
        batch: &mut super::writeback::Batch,
        cmd: vk::CommandBuffer,
        recording: &mut Recording<'_>,
    ) {
        if let super::Allocation::GuestImage { .. } = self.dst.allocation
            && let Some(image) = self.dst.image()
        {
            for region in &self.regions {
                let written = vk::BufferImageCopy::default()
                    .image_subresource(region.dst_subresource)
                    .image_offset(region.dst_offset)
                    .image_extent(region.extent);
                unsafe { batch.image(cmd, &self.dst, &image, written, recording) };
            }
        }
    }

    pub(super) fn whole(src: Ref<Resource>, dst: Ref<Resource>) -> Result<Self> {
        let log_e5 = dst.desc.format == 67 && super::log_addr_alias();
        let source = src.try_image()?.context("whole copy source is not an image")?;
        let target = dst
            .image()
            .context("whole copy destination is not an image")?;
        let format_ok = source.format == target.format
            || (source.aspect == vk::ImageAspectFlags::COLOR
                && target.aspect == vk::ImageAspectFlags::COLOR
                && block(src.desc.format)
                    .zip(block(dst.desc.format))
                    .is_some_and(|((sb, sbytes), (db, dbytes))| sb == 1 && db == 1 && sbytes == dbytes));
        if log_e5 {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
                eprintln!(
                    "oldwolf e5 copy | op=CopyResource src_fmt={}({:?}) dst_fmt={}({:?}) {}x{}x{} format_ok={format_ok}",
                    src.desc.format, source.format, dst.desc.format, target.format,
                    target.extent.width, target.extent.height, target.depth
                );
            }
        }
        ensure!(
            source.image != target.image
                && source.kind == target.kind
                && source.extent == target.extent
                && source.depth == target.depth
                && format_ok
                && source.samples == target.samples
                && source.layers == target.layers
                && source.levels == target.levels,
            "whole image copy shape or format mismatch"
        );
        let mut regions = Vec::new();
        for aspect in [
            vk::ImageAspectFlags::COLOR,
            vk::ImageAspectFlags::DEPTH,
            vk::ImageAspectFlags::STENCIL,
        ] {
            if source.aspect.contains(aspect) {
                for mip in 0..source.levels {
                    let subresource = vk::ImageSubresourceLayers::default()
                        .aspect_mask(aspect)
                        .mip_level(mip)
                        .layer_count(source.layers);
                    regions.push(
                        vk::ImageCopy::default()
                            .src_subresource(subresource)
                            .dst_subresource(subresource)
                            .extent(vk::Extent3D {
                                width: (source.extent.width >> mip).max(1),
                                height: (source.extent.height >> mip).max(1),
                                depth: (source.depth >> mip).max(1),
                            }),
                    );
                }
            }
        }
        Ok(Self {
            src,
            dst,
            regions,
            staged_texel_bytes: None,
        })
    }

    /// SAFETY: the caller owns the command buffer and retains these objects
    /// through GPU completion.
    pub(super) unsafe fn record(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        recording: &mut Recording<'_>,
        initialized: &mut std::collections::BTreeSet<vk::Image>,
    ) -> Result<()> {
        use vk::{AccessFlags2 as Access, PipelineStageFlags2 as Stage};
        let src = self.src.try_image()?.context("image copy lost its source image")?;
        let dst = self.dst.try_image()?.context("image copy lost its destination image")?;
        let src_seen = initialized.contains(&src.image) || src.is_in_general();
        let dst_seen = initialized.contains(&dst.image) || dst.is_in_general();
        if let Some(texel_bytes) = self.staged_texel_bytes {
            unsafe {
                copy_plane(
                    recording,
                    cmd,
                    &src,
                    &dst,
                    self.regions[0],
                    texel_bytes,
                    (src_seen, dst_seen),
                    false,
                )?;
            }
            initialized.extend([src.image, dst.image]);
            return Ok(());
        }
        if !dst.usage.contains(vk::ImageUsageFlags::TRANSFER_DST) {
            let mut seen = (src_seen, dst_seen);
            for region in &self.regions {
                let texel_bytes = plane_texel_bytes(dst.format, region.dst_subresource.aspect_mask);
                unsafe { copy_plane(recording, cmd, &src, &dst, *region, texel_bytes, seen, false)? };
                seen = (true, true);
            }
            initialized.extend([src.image, dst.image]);
            return Ok(());
        }
        unsafe {
            if src.image == dst.image {
                let barrier = [src.barrier(
                    Stage::COPY,
                    Access::TRANSFER_READ | Access::TRANSFER_WRITE,
                    src_seen || dst_seen,
                )];
                device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&barrier),
                );
            } else {
                let barriers = [
                    src.barrier(Stage::COPY, Access::TRANSFER_READ, src_seen),
                    dst.barrier(Stage::COPY, Access::TRANSFER_WRITE, dst_seen),
                ];
                device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&barriers),
                );
            }
            device.cmd_copy_image(
                cmd,
                src.image,
                vk::ImageLayout::GENERAL,
                dst.image,
                vk::ImageLayout::GENERAL,
                &self.regions,
            );
        }
        initialized.insert(src.image);
        initialized.insert(dst.image);
        Ok(())
    }
}

/// Materialize an address-backed copy source from its published title pages.
pub(super) unsafe fn prepare_guest_source(
    resource: &Ref<Resource>,
    cmd: vk::CommandBuffer,
    recording: &mut Recording<'_>,
    initialized: &mut std::collections::BTreeSet<vk::Image>,
) -> Result<
    Option<(
        std::sync::Arc<super::placed::Texture>,
        super::placed::Upload,
    )>,
> {
    if resource.is_guest_gpu_written() {
        return Ok(None);
    }
    let Some(texture) = super::descriptors::guest_texture(resource) else {
        return Ok(None);
    };
    let image = texture.materialize()?;
    if super::core2::recording() {
        if !initialized.contains(&image.image) {
            super::core2::defer_refresh(&texture, None);
        }
        return Ok(None);
    }
    if initialized.contains(&image.image) || !texture.needs_upload() {
        return Ok(None);
    }
    let upload = unsafe {
        texture.upload(
            &resource.device,
            &image,
            cmd,
            recording,
            image.is_in_general(),
        )
    }?;
    initialized.insert(image.image);
    Ok(Some((texture, upload)))
}

/// Buffer copies access just the selected aspect. This is also how storage
/// images exchange the exact depth/stencil bits with an attachment.
pub(crate) fn plane_texel_bytes(format: vk::Format, aspect: vk::ImageAspectFlags) -> u64 {
    use vk::{Format as F, ImageAspectFlags as A};
    match (aspect, format) {
        (A::STENCIL, _) => 1,
        (A::DEPTH, F::D16_UNORM | F::D16_UNORM_S8_UINT) => 2,
        _ => 4,
    }
}

pub(super) const DEPTH_SCRATCH_BYTES: u64 = 8 << 20;

fn fits_depth_scratch(depth_uav: bool, bytes: u64) -> bool {
    depth_uav && (1..=DEPTH_SCRATCH_BYTES).contains(&bytes)
}

// Recordings have separate hazard books. Order even the first overwrite of
// each command buffer after earlier copies and the depth writer's fragment
// reads on the same queue. Reads need only the execution dependency.
fn depth_overwrite(buffer: vk::Buffer, bytes: u64) -> vk::BufferMemoryBarrier2<'static> {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    vk::BufferMemoryBarrier2::default()
        .src_stage_mask(S::COPY | S::FRAGMENT_SHADER)
        .src_access_mask(A::TRANSFER_WRITE)
        .dst_stage_mask(S::COPY)
        .dst_access_mask(A::TRANSFER_WRITE)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .buffer(buffer)
        .size(bytes)
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn copy_plane(
    recording: &mut Recording<'_>,
    cmd: vk::CommandBuffer,
    source: &crate::image::Image,
    destination: &crate::image::Image,
    region: vk::ImageCopy,
    bytes_per_texel: u64,
    (source_seen, destination_seen): (bool, bool),
    depth_uav: bool,
) -> Result<()> {
    use vk::{AccessFlags2 as Access, ImageLayout, PipelineStageFlags2 as Stage};
    let extent = region.extent;
    let bytes = u64::from(extent.width)
        * u64::from(extent.height)
        * u64::from(extent.depth)
        * u64::from(region.src_subresource.layer_count)
        * bytes_per_texel;
    let shared = recording.depth_scratch.as_ref().filter(|_| fits_depth_scratch(depth_uav, bytes));
    let trace = recording.depth_trace_batch.filter(|_| depth_uav);
    let note = |batch: u64, path: &str, buffer: &crate::memory::Buffer| {
        eprintln!(
            "oldwolf depth plane | batch={batch} path={path} bytes={bytes} memory={:?} kind={:?} src={:?} dst={:?}",
            buffer.device_memory(), buffer.allocation_kind, source.image, destination.image,
        );
    };
    let (scratch, overwrite) = if let Some(buffer) = shared {
        if let Some(batch) = trace {
            note(batch, "shared", buffer);
        }
        (BufferSpan::new(buffer, 0, bytes)?, Some(depth_overwrite(buffer.handle, bytes)))
    } else {
        let span = recording.copy_scratch(&source.gpu, bytes)?;
        if let Some(batch) = trace {
            note(batch, "batch", recording.copy_scratch.last().unwrap());
        }
        (span, None)
    };
    let footprint = |subresource, offset| {
        vk::BufferImageCopy::default()
            .image_extent(extent)
            .image_subresource(subresource)
            .image_offset(offset)
    };
    let barriers = [
        source.barrier(Stage::COPY, Access::TRANSFER_READ, source_seen),
        destination.barrier(Stage::COPY, Access::TRANSFER_WRITE, destination_seen),
    ];
    let device = &source.gpu.device;
    unsafe {
        let dependency = vk::DependencyInfo::default().image_memory_barriers(&barriers);
        if let Some(barrier) = &overwrite {
            device.cmd_pipeline_barrier2(cmd, &dependency.buffer_memory_barriers(std::slice::from_ref(barrier)));
        } else {
            device.cmd_pipeline_barrier2(cmd, &dependency);
        }
        recording.transfer_access(scratch, Access::TRANSFER_WRITE, true);
        device.cmd_copy_image_to_buffer(
            cmd,
            source.image,
            ImageLayout::GENERAL,
            scratch.buffer(),
            &[footprint(region.src_subresource, region.src_offset)],
        );
        recording.transfer_access(scratch, Access::TRANSFER_READ, false);
        crate::depth_write::copy_buffer_to_image(
            cmd,
            scratch.buffer(),
            scratch.address() - scratch.offset(),
            destination,
            &[footprint(region.dst_subresource, region.dst_offset)],
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod depth_scratch_tests {
    use super::*;
    use vk::{AccessFlags2 as A, Format as F, Handle, ImageAspectFlags as I, PipelineStageFlags2 as S};

    #[test]
    fn defaults_preserve_existing_recording_and_timing() {
        use crate::live::{Id, default_value, def};
        for id in [Id::DepthScratch, Id::DepthScratchTrace] {
            assert_eq!(default_value(id), 0);
            assert!(!def(id).startup_only);
        }
    }

    #[test]
    fn whole_planes_fit_or_use_the_original_path() {
        let d32s8 = plane_texel_bytes(F::D32_SFLOAT_S8_UINT, I::DEPTH);
        let d16 = plane_texel_bytes(F::D16_UNORM, I::DEPTH);
        assert_eq!((d32s8, d16), (4, 2));
        assert!(fits_depth_scratch(true, 1920 * 1080 * d32s8));
        assert!(fits_depth_scratch(true, 1536 * 1536 * d16));
        assert!(fits_depth_scratch(true, 768 * 768 * 3 * d16));
        assert!(fits_depth_scratch(true, 2048 * 2048 * d16));
        assert!(!fits_depth_scratch(true, DEPTH_SCRATCH_BYTES + 1));
        assert!(!fits_depth_scratch(true, 1024 * 1024 * 6 * d16));
        assert!(!fits_depth_scratch(true, 0));
        assert!(!fits_depth_scratch(false, 4096));
    }

    #[test]
    fn overwrite_waits_for_both_readers_and_prior_writes() {
        let handle = vk::Buffer::from_raw(7);
        for bytes in [4096, DEPTH_SCRATCH_BYTES, 8192] {
            let b = depth_overwrite(handle, bytes);
            assert_eq!((b.buffer, b.offset, b.size), (handle, 0, bytes));
            assert_eq!(b.src_stage_mask, S::COPY | S::FRAGMENT_SHADER);
            assert_eq!(b.src_access_mask, A::TRANSFER_WRITE);
            assert_eq!((b.dst_stage_mask, b.dst_access_mask), (S::COPY, A::TRANSFER_WRITE));
            assert_eq!(b.src_queue_family_index, vk::QUEUE_FAMILY_IGNORED);
            assert_eq!(b.dst_queue_family_index, vk::QUEUE_FAMILY_IGNORED);
        }
    }
}

fn subresource_layer(
    img: &crate::image::Image,
    index: u32,
) -> Result<(vk::ImageSubresourceLayers, [u32; 3])> {
    let per_plane = img
        .levels
        .checked_mul(img.layers)
        .context("subresource plane count overflow")?;
    let has_both = img
        .aspect
        .contains(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL);
    let (aspect, rem) = if has_both {
        let plane = index / per_plane;
        ensure!(plane < 2, "invalid depth/stencil subresource plane");
        let asp = if plane == 0 {
            vk::ImageAspectFlags::DEPTH
        } else {
            vk::ImageAspectFlags::STENCIL
        };
        (asp, index % per_plane)
    } else {
        ensure!(index < per_plane, "invalid texture subresource index");
        (img.aspect, index)
    };
    let mip = rem % img.levels;
    let layer = rem / img.levels;
    let size = [
        (img.extent.width >> mip).max(1),
        (img.extent.height >> mip).max(1),
        (img.depth >> mip).max(1),
    ];
    let layers = vk::ImageSubresourceLayers::default()
        .aspect_mask(aspect)
        .mip_level(mip)
        .base_array_layer(layer)
        .layer_count(1);
    Ok((layers, size))
}

pub(super) struct Transfer {
    pub(super) image: Ref<Resource>,
    buffer: Ref<Resource>,
    region: vk::BufferImageCopy,
    offset: u64,
    bytes: u64,
    pub(super) upload: bool,
    row_bytes: u64,
    row_pitch: u64,
    rows: u32,
    rows_per_slice: u32,
    buffer_lease: Option<crate::guest::AddressLease>,
}

fn zero_unwritten_readback() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("OLDWOLF_ZERO_UNWRITTEN_READBACK").is_none_or(|v| v != "0"))
}

impl Transfer {
    pub(super) fn guest_buffer_range(&self) -> Option<std::ops::Range<u64>> {
        self.buffer
            .guest_address()
            .map(|addr| addr.saturating_add(self.offset)..addr.saturating_add(self.offset).saturating_add(self.bytes))
    }

    pub(super) fn authorized(&self) -> bool {
        let path = if self.upload { "texture upload source" } else { "texture readback" };
        super::title_memory::buffer(path, &self.buffer, self.offset, self.bytes, self.buffer_lease, !self.upload)
    }

    pub(super) unsafe fn writeback(
        &self,
        batch: &mut super::writeback::Batch,
        cmd: vk::CommandBuffer,
        image: &std::sync::Arc<crate::image::Image>,
        recording: &mut Recording<'_>,
    ) {
        if self.upload {
            unsafe { batch.image(cmd, &self.image, image, self.region, recording) };
        } else {
            batch.publish_buffer(&self.buffer, self.offset, self.bytes);
        }
    }

    pub(super) fn validate(&self, device: &Device) -> bool {
        use super::binding_validate as validation;
        let (usage, slot) = if self.upload {
            (vk::ImageUsageFlags::TRANSFER_DST, "destination image")
        } else {
            (vk::ImageUsageFlags::TRANSFER_SRC, "source image")
        };
        let image = (!self.upload && !validation::validate_bindings())
            || validation::check_image(&self.image, usage, "CopyTextureRegion", slot);
        let buffer = validation::check_buffer(device, &self.buffer, self.offset, self.bytes, !self.upload,
            if self.upload { "copy_src" } else { "copy_dst" }, "CopyTextureRegion", "placed footprint");
        image && buffer
    }

    /// SAFETY: the caller owns the command buffer and retains these objects
    /// through GPU completion. The image is GENERAL if already initialized.
    pub(super) unsafe fn record(
        &self,
        recording: &mut Recording<'_>,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        initialized: bool,
        written: bool,
    ) -> Result<(BufferView, bool)> {
        use vk::{AccessFlags2 as Access, PipelineStageFlags2 as Stage};
        let buffer = self.buffer.buffer_slice_for(self.offset, self.bytes, "texture copy footprint")?;
        let span: BufferSpan = buffer.span(0, self.bytes)?;
        let region = self.region.buffer_offset(span.offset());
        let image = self
            .image
            .image()
            .context("texture transfer lost its image")?;
        ensure!(
            region.image_subresource.aspect_mask == vk::ImageAspectFlags::COLOR
                || span.offset().is_multiple_of(4),
            "depth/stencil copy requires a four-byte aligned buffer offset"
        );
        if !self.upload && !written && zero_unwritten_readback() {
            let zeros = recording.copy_scratch(&image.gpu, self.row_bytes.next_multiple_of(4))?;
            let depth = region.image_extent.depth;
            let mut rows = Vec::with_capacity(self.rows as usize * depth as usize);
            for slice in 0..depth {
                for row in 0..self.rows {
                    let index = u64::from(slice) * u64::from(self.rows_per_slice) + u64::from(row);
                    rows.push(vk::BufferCopy {
                        src_offset: zeros.offset(),
                        dst_offset: span.offset() + index * self.row_pitch,
                        size: self.row_bytes,
                    });
                }
            }
            unsafe {
                recording.fill_zero(zeros);
                recording.transfer_access(zeros, Access::TRANSFER_READ, false);
                recording.transfer_access(span, Access::TRANSFER_WRITE, true);
                device.cmd_copy_buffer(cmd, zeros.buffer(), span.buffer(), &rows);
                if buffer.mapping().is_some() {
                    recording.record(&[crate::record::Packet::HostRead(span)])?;
                }
            }
            return Ok((buffer, false));
        }
        let (buffer_access, image_access) = if self.upload {
            (Access::TRANSFER_READ, Access::TRANSFER_WRITE)
        } else {
            (Access::TRANSFER_WRITE, Access::TRANSFER_READ)
        };
        let image_barriers = [image.barrier(Stage::COPY, image_access, initialized)];
        unsafe {
            recording.transfer_access(span, buffer_access, !self.upload);
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&image_barriers),
            );
            if self.upload {
                crate::depth_write::copy_buffer_to_image(
                    cmd,
                    buffer.backing.handle,
                    buffer.backing.address,
                    &image,
                    &[region],
                )?;
            } else {
                device.cmd_copy_image_to_buffer(
                    cmd,
                    image.image,
                    vk::ImageLayout::GENERAL,
                    buffer.backing.handle,
                    &[region],
                );
                if buffer.mapping().is_some() {
                    recording.record(&[crate::record::Packet::HostRead(span)])?;
                }
            }
        }
        Ok((buffer, true))
    }
}

pub(super) unsafe extern "system" fn copy(
    this: This,
    dst: *const Location,
    x: u32,
    y: u32,
    z: u32,
    src: *const Location,
    source_box: *const [u32; 6],
) {
    let list = unsafe { &*this.cast::<List>() };
    let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
    let result = (|| -> Result<Option<Command>> {
        ensure!(!state.closed, "texture copy into closed list");
        let src = unsafe { src.as_ref() }.context("null texture copy source")?;
        let dst = unsafe { dst.as_ref() }.context("null texture copy destination")?;
        let source = unsafe { Ref::<Resource>::borrow_raw(src.resource) }
            .context("invalid source resource")?;
        let target = unsafe { Ref::<Resource>::borrow_raw(dst.resource) }
            .context("invalid destination resource")?;
        if target.desc.format == 67 && super::log_addr_alias() {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
                eprintln!(
                    "oldwolf e5 copy | op=CopyTextureRegion kind={}->{} src_fmt={} dst_fmt={} {}x{}x{}",
                    src.kind, dst.kind, source.desc.format, target.desc.format,
                    target.desc.width, target.desc.height, target.desc.depth_or_array_size
                );
            }
        }
        let device = &*list.device as *const Device;
        ensure!(
            std::ptr::eq(&*source.device, device) && std::ptr::eq(&*target.device, device),
            "foreign texture copy resource"
        );
        if src.kind == 0 && dst.kind == 0 && subresource_copy_on() {
            let src_img = source.try_image()?.context("texture copy source needs an image")?;
            let dst_img = target.try_image()?.context("texture copy destination needs an image")?;
            let src_idx = unsafe { src.data.subresource };
            let dst_idx = unsafe { dst.data.subresource };
            let (src_sub, src_size) = subresource_layer(&src_img, src_idx)?;
            let (dst_sub, dst_size) = subresource_layer(&dst_img, dst_idx)?;
            ensure!(
                src_img.samples == dst_img.samples && src_sub.aspect_mask == dst_sub.aspect_mask,
                "texture copy aspect or sample count mismatch"
            );
            let depth_or_stencil = src_sub.aspect_mask != vk::ImageAspectFlags::COLOR;
            let staged_texel_bytes = if depth_or_stencil && src_img.format != dst_img.format {
                let src_bytes = plane_texel_bytes(src_img.format, src_sub.aspect_mask);
                let dst_bytes = plane_texel_bytes(dst_img.format, dst_sub.aspect_mask);
                ensure!(
                    src_img.samples == vk::SampleCountFlags::TYPE_1
                        && src_bytes == dst_bytes
                        && (src_sub.aspect_mask == vk::ImageAspectFlags::STENCIL
                            || !(matches!(source.desc.format, 44 | 45)
                                || matches!(target.desc.format, 44 | 45))),
                    "texture copy requires incompatible plane representations {} -> {}",
                    source.desc.format,
                    target.desc.format
                );
                Some(src_bytes)
            } else {
                None
            };
            // Source / destination block sizes in texels. A block-compressed
            // texture and an uncompressed one with the same bytes per block
            // copy block for texel (the title compresses on the GPU into
            // R32G32_UINT / R32G32B32A32_UINT, then copies into BC1 / BC3 /
            // BC7); Vulkan takes the extent in source texels.
            let (sb, db) = if depth_or_stencil {
                (1, 1)
            } else if src_img.format == dst_img.format {
                let b = block(source.desc.format).map_or(1, |(b, _)| b);
                (b, b)
            } else {
                let (sb, sbytes) = block(source.desc.format).with_context(|| {
                    format!("unknown texture copy source format {}", source.desc.format)
                })?;
                let (db, dbytes) = block(target.desc.format).with_context(|| {
                    format!(
                        "unknown texture copy destination format {}",
                        target.desc.format
                    )
                })?;
                ensure!(
                    sbytes == dbytes && (sb == db || sb == 1 || db == 1),
                    "incompatible texture copy formats {} -> {}",
                    source.desc.format,
                    target.desc.format
                );
                (sb, db)
            };
            let [left, top, front, right, bottom, back] = unsafe { source_box.as_ref() }
                .copied()
                .unwrap_or([0, 0, 0, src_size[0], src_size[1], src_size[2]]);
            ensure!(
                left <= right && top <= bottom && front <= back,
                "inverted source box"
            );
            if left == right || top == bottom || front == back {
                return Ok(None);
            }
            let (width, height, depth) = (right - left, bottom - top, back - front);
            // The destination span of `n` source texels, and its end allowed
            // up to the destination's last whole block (mip tails).
            let span = |n: u32| n.div_ceil(sb) * db;
            let fits = |at: u32, n: u32, size: u32| at.checked_add(span(n)).is_some_and(|end| end <= size.next_multiple_of(db));
            ensure!(
                right <= src_size[0]
                    && bottom <= src_size[1]
                    && back <= src_size[2]
                    && fits(x, width, dst_size[0])
                    && fits(y, height, dst_size[1])
                    && z.checked_add(depth).is_some_and(|end| end <= dst_size[2]),
                "texture copy outside source or destination"
            );
            ensure!(
                left.is_multiple_of(sb)
                    && top.is_multiple_of(sb)
                    && x.is_multiple_of(db)
                    && y.is_multiple_of(db)
                    && (width.is_multiple_of(sb) || right == src_size[0])
                    && (height.is_multiple_of(sb) || bottom == src_size[1]),
                "unaligned compressed texture copy"
            );
            let region = vk::ImageCopy::default()
                .src_subresource(src_sub)
                .src_offset(vk::Offset3D {
                    x: i32::try_from(left)?,
                    y: i32::try_from(top)?,
                    z: i32::try_from(front)?,
                })
                .dst_subresource(dst_sub)
                .dst_offset(vk::Offset3D {
                    x: i32::try_from(x)?,
                    y: i32::try_from(y)?,
                    z: i32::try_from(z)?,
                })
                .extent(vk::Extent3D {
                    width,
                    height,
                    depth,
                });
            return Ok(Some(Command::ImageCopy(ImageCopy {
                src: source,
                dst: target,
                regions: vec![region],
                staged_texel_bytes,
            })));
        }
        let upload = match (src.kind, dst.kind) {
            (1, 0) => true,
            (0, 1) => false,
            _ => anyhow::bail!("texture copy kind {} -> {} pending", src.kind, dst.kind),
        };
        let (image, buffer, image_loc, buffer_loc) = if upload {
            (target, source, dst, src)
        } else {
            (source, target, src, dst)
        };
        let Some(texture) = image.image() else {
            anyhow::bail!("texture copy needs an image");
        };
        // Bring-up: copies into textures at title addresses (the UI's glyph
        // cache), once per target.
        if upload && let super::Allocation::GuestImage { address, .. } = &image.allocation {
            static SEEN: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            if seen.len() < 64 && !seen.contains(address) {
                seen.push(*address);
                println!(
                    "oldwolf copy into address texture | at={address:#x} format={} {}x{}",
                    image.desc.format, image.desc.width, image.desc.height
                );
            }
        }
        let buffer_size = buffer
            .buffer_size()
            .context("texture copy needs a buffer footprint")?;
        let index = unsafe { image_loc.data.subresource };
        let fp = unsafe { buffer_loc.data.footprint };
        let (subresource, image_size) = subresource_layer(&texture, index)?;
        let format_matches = match subresource.aspect_mask {
            vk::ImageAspectFlags::DEPTH => match texture.format {
                vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT => {
                    matches!(fp.format, 53 | 55 | 56 | 119)
                }
                _ if matches!(image.desc.format, 44 | 45) => false,
                _ => matches!(fp.format, 39..=41 | 21),
            },
            vk::ImageAspectFlags::STENCIL => matches!(fp.format, 22 | 47 | 60 | 62 | 120),
            _ => fp.format == image.desc.format,
        };
        let (block, bytes) = match fp.format {
            21 => (1, 4),
            22 | 47 | 120 => (1, 1),
            119 => (1, 2),
            format => block(format)
                .with_context(|| format!("unknown texture copy footprint format {format}"))?,
        };
        ensure!(
            fp.depth > 0
                && fp.pitch.is_multiple_of(bytes)
                && texture.samples == vk::SampleCountFlags::TYPE_1
                && format_matches
                && fp.offset.is_multiple_of(512)
                && fp.pitch.is_multiple_of(256)
                && u64::from(fp.width.div_ceil(block)) * u64::from(bytes) <= u64::from(fp.pitch),
            "texture footprint is incompatible with image"
        );
        let host_size = [fp.width, fp.height, fp.depth];
        let (source_size, target_size) = if upload {
            (host_size, image_size)
        } else {
            (image_size, host_size)
        };
        let [left, top, front, right, bottom, back] = unsafe { source_box.as_ref() }
            .copied()
            .unwrap_or([0, 0, 0, source_size[0], source_size[1], source_size[2]]);
        ensure!(
            left <= right && top <= bottom && front <= back,
            "inverted source box"
        );
        if left == right || top == bottom || front == back {
            return Ok(None);
        }
        let (width, height, depth) = (right - left, bottom - top, back - front);
        ensure!(
            right <= source_size[0]
                && bottom <= source_size[1]
                && back <= source_size[2]
                && x.checked_add(width)
                    .is_some_and(|end| end <= target_size[0])
                && y.checked_add(height)
                    .is_some_and(|end| end <= target_size[1])
                && z.checked_add(depth)
                    .is_some_and(|end| end <= target_size[2]),
            "texture copy outside source or destination"
        );
        let (host, tex) = if upload {
            ([left, top, front], [x, y, z])
        } else {
            ([x, y, z], [left, top, front])
        };
        ensure!(
            host[0].is_multiple_of(block)
                && host[1].is_multiple_of(block)
                && tex[0].is_multiple_of(block)
                && tex[1].is_multiple_of(block)
                && (width.is_multiple_of(block) || tex[0] + width == image_size[0])
                && (height.is_multiple_of(block) || tex[1] + height == image_size[1]),
            "unaligned compressed texture transfer"
        );
        let pitch = u64::from(fp.pitch);
        let slice_rows = fp.height.div_ceil(block);
        let row = u64::from(host[2]) * u64::from(slice_rows) + u64::from(host[1] / block);
        let offset = row
            .checked_mul(pitch)
            .and_then(|row| fp.offset.checked_add(row))
            .and_then(|offset| offset.checked_add(u64::from(host[0] / block) * u64::from(bytes)))
            .context("texture footprint offset overflow")?;
        let rows = u64::from(depth - 1) * u64::from(slice_rows) + u64::from(height.div_ceil(block));
        let length = (rows - 1)
            .checked_mul(pitch)
            .and_then(|len| len.checked_add(u64::from(width.div_ceil(block)) * u64::from(bytes)))
            .context("texture copy size overflow")?;
        ensure!(
            offset
                .checked_add(length)
                .is_some_and(|end| end <= buffer_size),
            "texture copy footprint exceeds the buffer"
        );
        let buffer_height = if depth > 1 {
            slice_rows
                .checked_mul(block)
                .context("slice height overflow")?
        } else {
            0
        };
        let region = vk::BufferImageCopy::default()
            .buffer_row_length(
                (fp.pitch / bytes)
                    .checked_mul(block)
                    .context("row texel count overflow")?,
            )
            .buffer_image_height(buffer_height)
            .image_subresource(subresource)
            .image_offset(vk::Offset3D {
                x: i32::try_from(tex[0])?,
                y: i32::try_from(tex[1])?,
                z: i32::try_from(tex[2])?,
            })
            .image_extent(vk::Extent3D {
                width,
                height,
                depth,
            });
        let buffer_lease = buffer.address_lease(offset, length);
        Ok(Some(Command::TextureTransfer(Transfer {
            buffer_lease,
            image,
            buffer,
            region,
            offset,
            bytes: length,
            upload,
            row_bytes: u64::from(width.div_ceil(block)) * u64::from(bytes),
            row_pitch: pitch,
            rows: height.div_ceil(block),
            rows_per_slice: slice_rows,
        })))
    })();
    match result {
        Ok(Some(command)) => state.commands.push(command),
        Ok(None) => {}
        Err(error) => {
            eprintln!("oldwolf texture copy failed | {error:#}");
            // Only this copy is left out: failing the list would also drop
            // its fence and memory writes, and the title waits on those
            // until its watchdog ends it. `OLDWOLF_COPY_FAIL_DROPS_LIST=1`:
            // fail the list, as before.
            if copy_fail_drops_list() {
                state.error = Some(com::NOT_IMPLEMENTED);
            }
        }
    }
}

fn copy_fail_drops_list() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_COPY_FAIL_DROPS_LIST").is_some_and(|v| v == "1"))
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "system" fn copy_x(
    this: This,
    dst: *const Location,
    x: u32,
    y: u32,
    z: u32,
    src: *const Location,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    unsafe { copy(this, dst, x, y, z, src, source_box) };
}

/// Read the whole cleared render target through the retail placed-footprint
/// ABI. The caller owns both references when these pointers are used.
pub(super) unsafe fn probe_readback(
    device: This,
    list: This,
    target: &Resource,
    output: &Resource,
) -> Result<()> {
    type GetFootprints = unsafe extern "system" fn(
        This,
        *const ResourceDesc,
        u32,
        u32,
        u64,
        *mut Footprint,
        *mut u32,
        *mut u64,
        *mut u64,
    );
    type Copy = unsafe extern "system" fn(
        This,
        *const Location,
        u32,
        u32,
        u32,
        *const Location,
        *const [u32; 6],
    );
    let mut footprint = INVALID;
    let mut total = 0;
    let get: GetFootprints = unsafe { super::abi_method(device, 38) };
    unsafe {
        get(
            device,
            &target.desc,
            0,
            1,
            0,
            &mut footprint,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &mut total,
        )
    };
    ensure!(
        footprint.pitch == 1280 && total == 1280 * 180,
        "wrong color footprint"
    );
    let src = Location {
        resource: (target as *const Resource).cast_mut().cast(),
        kind: 0,
        data: LocationData { subresource: 0 },
    };
    let dst = Location {
        resource: (output as *const Resource).cast_mut().cast(),
        kind: 1,
        data: LocationData { footprint },
    };
    let call: Copy = unsafe { super::abi_method(list, 16) };
    unsafe { call(list, &dst, 0, 0, 0, &src, std::ptr::null()) };
    Ok(())
}

pub(super) struct CopyFixture {
    footprint: Footprint,
    rows: usize,
    row_bytes: usize,
}

impl CopyFixture {
    fn locations(&self) -> impl Iterator<Item = (usize, u8)> + '_ {
        let pitch = self.footprint.pitch as usize;
        (0..self.rows * self.footprint.depth as usize).flat_map(move |row| {
            (0..self.row_bytes).map(move |x| (row * pitch + x, (x ^ row) as u8))
        })
    }

    pub(super) unsafe fn verify(&self, readback: &Resource) -> Result<()> {
        let data = readback
            .buffer()
            .and_then(super::BufferView::mapping)
            .context("no image readback mapping")?
            .as_ptr()
            .cast::<u8>();
        for (offset, expected) in self.locations() {
            let byte = unsafe { data.add(offset).read() };
            ensure!(byte == expected, "image readback differs at byte {offset}");
        }
        Ok(())
    }
}

pub(super) unsafe fn probe_roundtrip(
    list: This,
    texture: &Resource,
    upload: &Resource,
    readback: &Resource,
    index: u32,
) -> Result<CopyFixture> {
    let (footprint, rows, bytes, total) =
        layout(&texture.desc, index, 0).context("no texture footprint")?;
    let upload_view = upload.buffer().context("no texture upload buffer")?;
    ensure!(
        total <= upload_view.size && total <= readback.desc.width,
        "texture roundtrip footprint does not fit"
    );
    let upload_data = upload_view
        .mapping()
        .context("no texture upload mapping")?
        .as_ptr()
        .cast::<u8>();
    let fixture = CopyFixture {
        footprint,
        rows: rows as usize,
        row_bytes: bytes as usize,
    };
    for (offset, value) in fixture.locations() {
        unsafe { upload_data.add(offset).write(value) };
    }
    let resource = |value: &Resource| (value as *const Resource).cast_mut().cast();
    let texture = Location {
        resource: resource(texture),
        kind: 0,
        data: LocationData { subresource: index },
    };
    let upload = Location {
        resource: resource(upload),
        kind: 1,
        data: LocationData { footprint },
    };
    let readback = Location {
        resource: resource(readback),
        kind: 1,
        data: LocationData { footprint },
    };
    type Copy = unsafe extern "system" fn(
        This,
        *const Location,
        u32,
        u32,
        u32,
        *const Location,
        *const [u32; 6],
        u32,
    );
    let copy: Copy = unsafe { super::abi_method(list, 85) };
    unsafe {
        copy(list, &texture, 0, 0, 0, &upload, std::ptr::null(), 0);
        copy(list, &readback, 0, 0, 0, &texture, std::ptr::null(), 0);
    }
    Ok(fixture)
}

pub(super) unsafe fn volume_readback(
    list: This,
    source: &Resource,
    target: &Resource,
) -> Result<()> {
    let (footprint, _, _, total) =
        layout(&source.desc, 0, 0).context("invalid volume footprint")?;
    ensure!(
        total <= target.desc.width,
        "volume readback buffer too small"
    );
    let handle = |resource: &Resource| (resource as *const Resource).cast_mut().cast();
    let from = Location {
        resource: handle(source),
        kind: 0,
        data: LocationData { subresource: 0 },
    };
    let to = Location {
        resource: handle(target),
        kind: 1,
        data: LocationData { footprint },
    };
    type Copy = unsafe extern "system" fn(
        This,
        *const Location,
        u32,
        u32,
        u32,
        *const Location,
        *const [u32; 6],
    );
    let call: Copy = unsafe { super::abi_method(list, 16) };
    unsafe { call(list, &to, 0, 0, 0, &from, std::ptr::null()) };
    Ok(())
}

/// `CopyTextureRegion` of a whole subresource zero. A side with an offset is
/// a buffer that holds the image from there on.
#[cfg(test)]
pub(super) unsafe fn test_copy(list: This, dst: (&Resource, Option<u64>), src: (&Resource, Option<u64>)) {
    let image = if dst.1.is_none() { dst.0 } else { src.0 };
    let place = |(resource, offset): (&Resource, Option<u64>)| Location {
        resource: (resource as *const Resource).cast_mut().cast(),
        kind: u32::from(offset.is_some()),
        data: match offset {
            Some(offset) => LocationData { footprint: layout(&image.desc, 0, offset).expect("footprint").0 },
            None => LocationData { subresource: 0 },
        },
    };
    unsafe { copy(list, &place(dst), 0, 0, 0, &place(src), std::ptr::null()) };
}

#[cfg(test)]
pub(super) unsafe fn probe_subresource_copy(
    list: This,
    src: &Resource,
    dst: &Resource,
    upload: &Resource,
    readback: &Resource,
    src_subresource: u32,
    dst_subresource: u32,
) -> Result<CopyFixture> {
    let (footprint, rows, bytes, total) =
        layout(&src.desc, src_subresource, 0).context("no texture footprint")?;
    let upload_view = upload.buffer().context("no texture upload buffer")?;
    ensure!(
        total <= upload_view.size && total <= readback.desc.width,
        "subresource copy footprint does not fit"
    );
    let upload_data = upload_view
        .mapping()
        .context("no texture upload mapping")?
        .as_ptr()
        .cast::<u8>();
    let fixture = CopyFixture {
        footprint,
        rows: rows as usize,
        row_bytes: bytes as usize,
    };
    for (offset, value) in fixture.locations() {
        unsafe { upload_data.add(offset).write(value) };
    }
    let handle = |value: &Resource| (value as *const Resource).cast_mut().cast();
    let src_loc = Location {
        resource: handle(src),
        kind: 0,
        data: LocationData { subresource: src_subresource },
    };
    let dst_loc = Location {
        resource: handle(dst),
        kind: 0,
        data: LocationData { subresource: dst_subresource },
    };
    let up_loc = Location {
        resource: handle(upload),
        kind: 1,
        data: LocationData { footprint },
    };
    let rb_loc = Location {
        resource: handle(readback),
        kind: 1,
        data: LocationData { footprint },
    };
    type Copy = unsafe extern "system" fn(
        This,
        *const Location,
        u32,
        u32,
        u32,
        *const Location,
        *const [u32; 6],
    );
    let call: Copy = unsafe { super::abi_method(list, 16) };
    unsafe {
        call(list, &src_loc, 0, 0, 0, &up_loc, std::ptr::null());
        call(list, &dst_loc, 0, 0, 0, &src_loc, std::ptr::null());
        call(list, &rb_loc, 0, 0, 0, &dst_loc, std::ptr::null());
    }
    Ok(fixture)
}
