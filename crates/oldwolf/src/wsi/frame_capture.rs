//! Opt-in multi-point frame capture diagnostic for isolating world-frame corruption.
//!
//! Captures up to three points of the same world frame without adding synchronous GPU
//! waits to the normal render path:
//! 1. `world_pre_post`: world color target before post-processing (via shared-code hook API).
//! 2. `present_source`: final present source image immediately before the swapchain blit.
//! 3. `swapchain_after_blit`: swapchain image immediately after the blit (when `TRANSFER_SRC`
//!    is supported).
//!
//! Everything is strictly opt-in via `OLDWOLF_FRAME_CAPTURE` (disabled by default -> zero
//! allocations, zero copies, zero extra barriers on normal frames).

use std::{
    fmt::Write as _,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU32, Ordering},
    },
};

use ash::vk::{self, AccessFlags2 as Access, Handle, PipelineStageFlags2 as Stage};

use crate::{
    gpu::Gpu,
    memory::{Buffer, Placement},
};

const DEFAULT_MAX_FRAMES: u32 = 3;
const MAX_ALLOWED_FRAMES: u32 = 16;
const MAX_WORLD_CAPTURES_PER_FRAME: u32 = 4;

#[derive(Clone, Debug)]
struct Config {
    enabled: bool,
    output_dir: PathBuf,
    max_frames: u32,
    start_frame: Option<u64>,
    loading_frame: Option<u64>,
    world_only: bool,
    world_filter: Option<String>,
}

fn parse_config_from(
    capture: Option<&str>,
    dir_override: Option<&str>,
    max_frames: Option<&str>,
    start_frame: Option<&str>,
    loading_frame: Option<&str>,
    capture_all: Option<&str>,
    world_filter: Option<&str>,
    fault_path: Option<&str>,
) -> Config {
    let capture = capture.map(str::trim).filter(|s| !s.is_empty());
    let enabled = capture.is_some_and(|v| v != "0" && !v.eq_ignore_ascii_case("false"));
    let output_dir = if let Some(dir) = dir_override.map(str::trim).filter(|s| !s.is_empty()) {
        PathBuf::from(dir)
    } else if let Some(val) = capture.filter(|&v| v != "1" && !v.eq_ignore_ascii_case("true")) {
        PathBuf::from(val)
    } else if let Some(parent) = fault_path
        .map(Path::new)
        .and_then(Path::parent)
        .filter(|p| !p.as_os_str().is_empty())
    {
        parent.join("frame-captures")
    } else {
        PathBuf::from("frame-captures")
    };
    let max_frames = max_frames
        .and_then(|s| s.trim().parse::<u32>().ok())
        .map_or(DEFAULT_MAX_FRAMES, |n| n.clamp(1, MAX_ALLOWED_FRAMES));
    let start_frame = start_frame.and_then(|s| s.trim().parse::<u64>().ok());
    let loading_frame = loading_frame.and_then(|s| s.trim().parse::<u64>().ok()).filter(|&n| n > 0);
    let world_only = capture_all.is_none_or(|s| {
        let s = s.trim();
        s == "0" || s.eq_ignore_ascii_case("false")
    });
    let world_filter = world_filter
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
        .map(str::to_ascii_uppercase);
    Config {
        enabled,
        output_dir,
        max_frames,
        start_frame,
        loading_frame,
        world_only,
        world_filter,
    }
}

fn config() -> &'static Config {
    static CFG: OnceLock<Config> = OnceLock::new();
    CFG.get_or_init(|| {
        let env = |k: &str| std::env::var(k).ok();
        let cfg = parse_config_from(
            env("OLDWOLF_FRAME_CAPTURE").as_deref(),
            env("OLDWOLF_FRAME_CAPTURE_DIR").as_deref(),
            env("OLDWOLF_FRAME_CAPTURE_MAX").as_deref(),
            env("OLDWOLF_FRAME_CAPTURE_START").as_deref(),
            env("OLDWOLF_FRAME_CAPTURE_LOADING_FRAME").as_deref(),
            env("OLDWOLF_FRAME_CAPTURE_ALL").as_deref(),
            env("OLDWOLF_FRAME_CAPTURE_WORLD_FILTER").as_deref(),
            env("OLDWOLF_DEVICE_FAULT_PATH").as_deref(),
        );
        if cfg.enabled {
            eprintln!(
                "oldwolf frame capture enabled | dir={} max_frames={} start_frame={:?} loading_frame={:?} world_only={} world_filter={:?}",
                cfg.output_dir.display(),
                cfg.max_frames,
                cfg.start_frame,
                cfg.loading_frame,
                cfg.world_only,
                cfg.world_filter,
            );
        }
        cfg
    })
}

static CAPTURED_FRAMES: AtomicU32 = AtomicU32::new(0);
static LOADING_CAPTURED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn active() -> bool {
    let cfg = config();
    cfg.enabled
        && (CAPTURED_FRAMES.load(Ordering::Acquire) < cfg.max_frames
            || (cfg.loading_frame.is_some() && !LOADING_CAPTURED.load(Ordering::Acquire)))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CaptureStage {
    WorldPrePost,
    PresentSource,
    SwapchainAfterBlit,
    OffscreenAfterBlit,
}

impl CaptureStage {
    fn file_tag(self) -> &'static str {
        match self {
            Self::WorldPrePost => "01_world_pre_post",
            Self::PresentSource => "02_present_source",
            Self::SwapchainAfterBlit => "03_swapchain_after_blit",
            Self::OffscreenAfterBlit => "04_offscreen_after_blit",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::WorldPrePost => "world_pre_post",
            Self::PresentSource => "present_source",
            Self::SwapchainAfterBlit => "swapchain_after_blit",
            Self::OffscreenAfterBlit => "offscreen_after_blit",
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct CaptureMeta {
    pub(crate) frame_id: u64,
    pub(crate) batch_id: u64,
    pub(crate) stage: CaptureStage,
    pub(crate) vk_image: u64,
    pub(crate) format: vk::Format,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) bytes_per_pixel: u32,
    pub(crate) row_pitch: u32,
    pub(crate) byte_len: u64,
    pub(crate) note: String,
}

#[derive(Clone, Debug)]
struct PixelStats {
    blake3_hex: String,
    pixel_count: u64,
    zero_rgb_pixels: u64,
    zero_alpha_pixels: u64,
    nan_or_inf_channels: u64,
    sample_pixels: Vec<[u8; 4]>,
    parity_1x1_diff: f64,
    parity_2x2_diff: f64,
    parity_4x4_diff: f64,
    parity_8x8_diff: f64,
    parity_16x16_diff: f64,
}

pub(crate) fn format_bytes_per_pixel(format: vk::Format) -> Option<u32> {
    use vk::Format as F;
    Some(match format {
        F::R8_UNORM | F::R8_SNORM | F::R8_UINT | F::R8_SINT => 1,
        F::R8G8_UNORM
        | F::R8G8_SNORM
        | F::R8G8_UINT
        | F::R8G8_SINT
        | F::R16_UNORM
        | F::R16_SNORM
        | F::R16_UINT
        | F::R16_SINT
        | F::R16_SFLOAT
        | F::R5G6B5_UNORM_PACK16
        | F::A1R5G5B5_UNORM_PACK16
        | F::A4R4G4B4_UNORM_PACK16 => 2,
        F::R8G8B8A8_UNORM
        | F::R8G8B8A8_SRGB
        | F::R8G8B8A8_SNORM
        | F::R8G8B8A8_UINT
        | F::R8G8B8A8_SINT
        | F::B8G8R8A8_UNORM
        | F::B8G8R8A8_SRGB
        | F::A2B10G10R10_UNORM_PACK32
        | F::A2B10G10R10_UINT_PACK32
        | F::A2R10G10B10_UNORM_PACK32
        | F::B10G11R11_UFLOAT_PACK32
        | F::E5B9G9R9_UFLOAT_PACK32
        | F::R16G16_UNORM
        | F::R16G16_SNORM
        | F::R16G16_UINT
        | F::R16G16_SINT
        | F::R16G16_SFLOAT
        | F::R32_UINT
        | F::R32_SINT
        | F::R32_SFLOAT => 4,
        F::R16G16B16A16_UNORM
        | F::R16G16B16A16_SNORM
        | F::R16G16B16A16_UINT
        | F::R16G16B16A16_SINT
        | F::R16G16B16A16_SFLOAT
        | F::R32G32_UINT
        | F::R32G32_SINT
        | F::R32G32_SFLOAT => 8,
        F::R32G32B32A32_UINT | F::R32G32B32A32_SINT | F::R32G32B32A32_SFLOAT => 16,
        _ => return None,
    })
}

fn tight_layout(format: vk::Format, extent: vk::Extent2D) -> Option<(u32, u32, u64)> {
    let bpp = format_bytes_per_pixel(format)?;
    if extent.width == 0 || extent.height == 0 {
        return None;
    }
    let row_pitch = extent.width.checked_mul(bpp)?;
    let byte_len = u64::from(row_pitch).checked_mul(u64::from(extent.height))?;
    Some((bpp, row_pitch, byte_len))
}

fn ensure_staging_buffer(slot: &mut Option<Buffer>, gpu: &Arc<Gpu>, bytes: u64) -> Option<vk::Buffer> {
    let need_alloc = slot.as_ref().is_none_or(|b| b.size < bytes);
    if need_alloc {
        match Buffer::new(gpu, bytes, Placement::Mapped) {
            Ok(buffer) => *slot = Some(buffer),
            Err(error) => {
                eprintln!("oldwolf frame capture staging alloc failed | bytes={bytes} error={error:#}");
                return None;
            }
        }
    }
    slot.as_ref().map(|b| b.handle)
}

fn full_copy_region(extent: vk::Extent2D) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .buffer_offset(0)
        .buffer_row_length(0)
        .buffer_image_height(0)
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .mip_level(0)
                .base_array_layer(0)
                .layer_count(1),
        )
        .image_offset(vk::Offset3D::default())
        .image_extent(vk::Extent3D {
            width: extent.width,
            height: extent.height,
            depth: 1,
        })
}

struct OffscreenTarget {
    gpu: Arc<Gpu>,
    image: vk::Image,
    view: vk::ImageView,
    memory: vk::DeviceMemory,
    bytes: u64,
    format: vk::Format,
    extent: vk::Extent2D,
}

impl OffscreenTarget {
    fn new(gpu: &Arc<Gpu>, format: vk::Format, extent: vk::Extent2D) -> Option<Self> {
        let device = &gpu.device;
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(
                vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = match unsafe { device.create_image(&info, None) } {
            Ok(img) => img,
            Err(error) => {
                eprintln!(
                    "oldwolf frame capture offscreen image failed | format={format:?} extent={}x{} error={error:?}",
                    extent.width, extent.height
                );
                return None;
            }
        };
        let req = unsafe { device.get_image_memory_requirements(image) };
        let types = &gpu.memory.memory_types[..gpu.memory.memory_type_count as usize];
        let local_type = (0..types.len()).find(|&i| {
            req.memory_type_bits & (1 << i) != 0
                && types[i]
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        });
        let host_type = (0..types.len()).find(|&i| {
            req.memory_type_bits & (1 << i) != 0
                && !types[i]
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        });
        let prefer_host = local_type.is_some_and(|i| {
            crate::copy_backing::vram_headroom_active()
                && gpu.heap_room(types[i].heap_index).is_some_and(|room| {
                    !crate::copy_backing::headroom_floor_allows(
                        room,
                        req.size,
                        crate::copy_backing::vram_floor(),
                    )
                })
        });
        let mem_type = if prefer_host {
            host_type.or(local_type)
        } else {
            local_type.or(host_type)
        };
        let Some(mem_type) = mem_type else {
            unsafe { device.destroy_image(image, None) };
            return None;
        };
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type as u32)
            .push_next(&mut dedicated);
        let memory = match unsafe { gpu.allocate_memory(&alloc, crate::gpu::AllocationKind::Image) }
        {
            Ok(mem) => mem,
            Err(error) => {
                eprintln!(
                    "oldwolf frame capture offscreen alloc failed | bytes={} error={error:#}",
                    req.size
                );
                unsafe { device.destroy_image(image, None) };
                return None;
            }
        };
        if let Err(error) = unsafe { device.bind_image_memory(image, memory, 0) } {
            eprintln!("oldwolf frame capture offscreen bind failed | error={error:?}");
            unsafe {
                device.destroy_image(image, None);
                gpu.free_memory(memory, crate::gpu::AllocationKind::Image, req.size);
            }
            return None;
        }
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(super::color_range());
        let view = match unsafe { device.create_image_view(&view_info, None) } {
            Ok(v) => v,
            Err(error) => {
                eprintln!("oldwolf frame capture offscreen view failed | error={error:?}");
                unsafe {
                    device.destroy_image(image, None);
                    gpu.free_memory(memory, crate::gpu::AllocationKind::Image, req.size);
                }
                return None;
            }
        };
        Some(Self {
            gpu: gpu.clone(),
            image,
            view,
            memory,
            bytes: req.size,
            format,
            extent,
        })
    }
}

impl Drop for OffscreenTarget {
    fn drop(&mut self) {
        unsafe {
            self.gpu.device.destroy_image_view(self.view, None);
            self.gpu.device.destroy_image(self.image, None);
            self.gpu
                .free_memory(self.memory, crate::gpu::AllocationKind::Image, self.bytes);
        }
    }
}

/// Presenter-side state owning reusable coherent staging buffers for Points 2, 3, and 4.
#[derive(Default)]
pub(crate) struct PresentCapture {
    present_staging: Option<Buffer>,
    swapchain_staging: Option<Buffer>,
    offscreen_staging: Option<Buffer>,
    offscreen_target: Option<OffscreenTarget>,
    active_frame: Option<ActivePresent>,
}

struct ActivePresent {
    frame_id: u64,
    source_image: vk::Image,
    is_loading_bonus: bool,
    present_meta: Option<CaptureMeta>,
    swapchain_meta: Option<CaptureMeta>,
    offscreen_meta: Option<CaptureMeta>,
    swapchain_transfer_src: bool,
    present_path: &'static str,
}

/// Handles passed into `Presenter::draw`'s recording closure.
#[derive(Clone, Copy, Default)]
pub(crate) struct PresentRecordPlan {
    pub(crate) present_buffer: Option<vk::Buffer>,
    pub(crate) swapchain_buffer: Option<vk::Buffer>,
    pub(crate) offscreen_image: Option<vk::Image>,
    pub(crate) offscreen_view: Option<vk::ImageView>,
    pub(crate) offscreen_buffer: Option<vk::Buffer>,
}

impl PresentCapture {
    pub(crate) fn should_capture_frame(frame_id: u64, is_world_frame: bool) -> (bool, bool) {
        let cfg = config();
        if !cfg.enabled {
            return (false, false);
        }
        if !is_world_frame
            && let Some(loading_target) = cfg.loading_frame
            && frame_id >= loading_target
            && !LOADING_CAPTURED.load(Ordering::Acquire)
        {
            return (true, true);
        }
        if CAPTURED_FRAMES.load(Ordering::Acquire) >= cfg.max_frames {
            return (false, false);
        }
        if let Some(start) = cfg.start_frame {
            if frame_id < start {
                return (false, false);
            }
            if cfg.world_only && !is_world_frame {
                return (false, false);
            }
            return (true, false);
        }
        (!cfg.world_only || is_world_frame, false)
    }

    pub(crate) fn note_black_present(&mut self, frame_id: u64) {
        if active() {
            eprintln!(
                "oldwolf frame capture note | frame={frame_id} stage=present_black reason=uninitialized_source"
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare(
        &mut self,
        gpu: &Arc<Gpu>,
        frame_id: u64,
        is_world_frame: bool,
        source: &crate::image::Image,
        swapchain_format: vk::Format,
        swapchain_extent: vk::Extent2D,
        swapchain_transfer_src: bool,
        present_path: &'static str,
        filter_label: &'static str,
    ) -> PresentRecordPlan {
        self.active_frame = None;
        let (capture_now, is_loading_bonus) = Self::should_capture_frame(frame_id, is_world_frame);
        if !capture_now {
            if !active() {
                self.release_buffers();
            }
            return PresentRecordPlan::default();
        }
        let batch_id = crate::fault::submission_number();

        let (present_buffer, present_meta) = if !source.usage.contains(vk::ImageUsageFlags::TRANSFER_SRC) {
            eprintln!(
                "oldwolf frame capture skip | frame={frame_id} stage=present_source reason=missing_TRANSFER_SRC format={:?} extent={}x{}",
                source.format, source.extent.width, source.extent.height
            );
            (None, None)
        } else if let Some((bpp, row_pitch, byte_len)) = tight_layout(source.format, source.extent) {
            let handle = ensure_staging_buffer(&mut self.present_staging, gpu, byte_len);
            let meta = handle.map(|_| CaptureMeta {
                frame_id,
                batch_id,
                stage: CaptureStage::PresentSource,
                vk_image: source.image.as_raw(),
                format: source.format,
                width: source.extent.width,
                height: source.extent.height,
                bytes_per_pixel: bpp,
                row_pitch,
                byte_len,
                note: format!(
                    "world_frame={is_world_frame} initialized={} general={} levels={} layers={} samples={:?} present_path={present_path}",
                    source.is_initialized(),
                    source.is_in_general(),
                    source.levels,
                    source.layers,
                    source.samples,
                ),
            });
            (handle, meta)
        } else {
            eprintln!(
                "oldwolf frame capture skip | frame={frame_id} stage=present_source reason=unsupported_format format={:?} extent={}x{}",
                source.format, source.extent.width, source.extent.height
            );
            (None, None)
        };

        let (swapchain_buffer, swapchain_meta) = if !swapchain_transfer_src {
            (None, None)
        } else if let Some((bpp, row_pitch, byte_len)) = tight_layout(swapchain_format, swapchain_extent) {
            let handle = ensure_staging_buffer(&mut self.swapchain_staging, gpu, byte_len);
            let meta = handle.map(|_| CaptureMeta {
                frame_id,
                batch_id,
                stage: CaptureStage::SwapchainAfterBlit,
                vk_image: 0,
                format: swapchain_format,
                width: swapchain_extent.width,
                height: swapchain_extent.height,
                bytes_per_pixel: bpp,
                row_pitch,
                byte_len,
                note: format!(
                    "swapchain_transfer_src=true present_path={present_path} src_extent={}x{} filter={filter_label}",
                    source.extent.width, source.extent.height
                ),
            });
            (handle, meta)
        } else {
            (None, None)
        };

        let (offscreen_image, offscreen_view, offscreen_buffer, offscreen_meta) =
            if let Some((bpp, row_pitch, byte_len)) = tight_layout(swapchain_format, swapchain_extent) {
                let need_target = self.offscreen_target.as_ref().is_none_or(|t| {
                    t.format != swapchain_format || t.extent != swapchain_extent
                });
                if need_target {
                    self.offscreen_target = OffscreenTarget::new(gpu, swapchain_format, swapchain_extent);
                }
                let buf = self
                    .offscreen_target
                    .as_ref()
                    .and_then(|_| ensure_staging_buffer(&mut self.offscreen_staging, gpu, byte_len));
                if let (Some(target), Some(handle)) = (self.offscreen_target.as_ref(), buf) {
                    let meta = CaptureMeta {
                        frame_id,
                        batch_id,
                        stage: CaptureStage::OffscreenAfterBlit,
                        vk_image: target.image.as_raw(),
                        format: swapchain_format,
                        width: swapchain_extent.width,
                        height: swapchain_extent.height,
                        bytes_per_pixel: bpp,
                        row_pitch,
                        byte_len,
                        note: format!(
                            "src_image={:?} present_path={present_path} src_extent={}x{} filter={filter_label} clear_rgba=ff00ffff",
                            source.image, source.extent.width, source.extent.height
                        ),
                    };
                    (Some(target.image), Some(target.view), Some(handle), Some(meta))
                } else {
                    (None, None, None, None)
                }
            } else {
                (None, None, None, None)
            };

        if present_buffer.is_some() || swapchain_buffer.is_some() || offscreen_buffer.is_some() {
            self.active_frame = Some(ActivePresent {
                frame_id,
                source_image: source.image,
                is_loading_bonus,
                present_meta,
                swapchain_meta,
                offscreen_meta,
                swapchain_transfer_src,
                present_path,
            });
        }
        PresentRecordPlan {
            present_buffer,
            swapchain_buffer,
            offscreen_image,
            offscreen_view,
            offscreen_buffer,
        }
    }

    /// Record Point 2 (`present_source`) copy before `cmd_blit_image`.
    ///
    /// SAFETY: `cmd` is open, `source.image` is in `GENERAL` layout and visible to
    /// `Stage::COPY / Access::TRANSFER_READ`, and `buffer` stays alive until the draw fence retires.
    pub(crate) unsafe fn record_present_source_copy(
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        source: &crate::image::Image,
        buffer: vk::Buffer,
    ) {
        let region = full_copy_region(source.extent);
        unsafe {
            device.cmd_copy_image_to_buffer(
                cmd,
                source.image,
                vk::ImageLayout::GENERAL,
                buffer,
                &[region],
            );
            crate::copy_backing::barrier(
                device,
                cmd,
                Stage::COPY,
                Access::TRANSFER_WRITE,
                Stage::HOST,
                Access::HOST_READ,
            );
        }
    }

    /// Record Point 3 (`swapchain_after_blit`) copy right after `cmd_blit_image`.
    /// Leaves `swapchain_image` transitioned from `TRANSFER_DST_OPTIMAL` -> `TRANSFER_SRC_OPTIMAL`
    /// -> `COLOR_ATTACHMENT_OPTIMAL` and makes the staging buffer visible to `HOST_READ`.
    ///
    /// SAFETY: `cmd` is open, `swapchain_image` is in `TRANSFER_DST_OPTIMAL` with `TRANSFER_SRC`
    /// usage, and `buffer` stays alive until the draw fence retires.
    pub(crate) unsafe fn record_swapchain_after_blit_copy(
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        swapchain_image: vk::Image,
        extent: vk::Extent2D,
        buffer: vk::Buffer,
    ) {
        let to_src = [vk::ImageMemoryBarrier2::default()
            .image(swapchain_image)
            .subresource_range(super::color_range())
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .src_stage_mask(Stage::BLIT)
            .src_access_mask(Access::TRANSFER_WRITE)
            .dst_stage_mask(Stage::COPY)
            .dst_access_mask(Access::TRANSFER_READ)];
        let region = full_copy_region(extent);
        let back = [vk::ImageMemoryBarrier2::default()
            .image(swapchain_image)
            .subresource_range(super::color_range())
            .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .src_stage_mask(Stage::COPY)
            .src_access_mask(Access::TRANSFER_READ)
            .dst_stage_mask(Stage::COLOR_ATTACHMENT_OUTPUT)
            .dst_access_mask(Access::COLOR_ATTACHMENT_WRITE)];
        let host = [vk::MemoryBarrier2::default()
            .src_stage_mask(Stage::COPY)
            .src_access_mask(Access::TRANSFER_WRITE)
            .dst_stage_mask(Stage::HOST)
            .dst_access_mask(Access::HOST_READ)];
        unsafe {
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&to_src),
            );
            device.cmd_copy_image_to_buffer(
                cmd,
                swapchain_image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                buffer,
                &[region],
            );
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default()
                    .image_memory_barriers(&back)
                    .memory_barriers(&host),
            );
        }
    }

    /// Record Point 3 (`swapchain_after_blit`) copy right after fullscreen draw rendering.
    /// Leaves `swapchain_image` transitioned from `COLOR_ATTACHMENT_OPTIMAL` -> `TRANSFER_SRC_OPTIMAL`
    /// -> `COLOR_ATTACHMENT_OPTIMAL` and makes the staging buffer visible to `HOST_READ`.
    pub(crate) unsafe fn record_swapchain_after_draw_copy(
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        swapchain_image: vk::Image,
        extent: vk::Extent2D,
        buffer: vk::Buffer,
    ) {
        let to_src = [vk::ImageMemoryBarrier2::default()
            .image(swapchain_image)
            .subresource_range(super::color_range())
            .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .src_stage_mask(Stage::COLOR_ATTACHMENT_OUTPUT)
            .src_access_mask(Access::COLOR_ATTACHMENT_WRITE)
            .dst_stage_mask(Stage::COPY)
            .dst_access_mask(Access::TRANSFER_READ)];
        let region = full_copy_region(extent);
        let back = [vk::ImageMemoryBarrier2::default()
            .image(swapchain_image)
            .subresource_range(super::color_range())
            .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .src_stage_mask(Stage::COPY)
            .src_access_mask(Access::TRANSFER_READ)
            .dst_stage_mask(Stage::COLOR_ATTACHMENT_OUTPUT)
            .dst_access_mask(Access::COLOR_ATTACHMENT_WRITE)];
        let host = [vk::MemoryBarrier2::default()
            .src_stage_mask(Stage::COPY)
            .src_access_mask(Access::TRANSFER_WRITE)
            .dst_stage_mask(Stage::HOST)
            .dst_access_mask(Access::HOST_READ)];
        unsafe {
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&to_src),
            );
            device.cmd_copy_image_to_buffer(
                cmd,
                swapchain_image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                buffer,
                &[region],
            );
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default()
                    .image_memory_barriers(&back)
                    .memory_barriers(&host),
            );
        }
    }

    /// Clear the offscreen sentinel target to solid magenta `[1, 0, 1, 1]` and transition
    /// it to `dst_layout` ready for the active present transfer (`blit` or `draw`).
    pub(crate) unsafe fn record_offscreen_clear_magenta(
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        offscreen_image: vk::Image,
        dst_layout: vk::ImageLayout,
        dst_stage: Stage,
        dst_access: Access,
    ) {
        let to_clear = [vk::ImageMemoryBarrier2::default()
            .image(offscreen_image)
            .subresource_range(super::color_range())
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .src_stage_mask(Stage::NONE)
            .src_access_mask(Access::NONE)
            .dst_stage_mask(Stage::CLEAR)
            .dst_access_mask(Access::TRANSFER_WRITE)];
        let to_dst = [vk::ImageMemoryBarrier2::default()
            .image(offscreen_image)
            .subresource_range(super::color_range())
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(dst_layout)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .src_stage_mask(Stage::CLEAR)
            .src_access_mask(Access::TRANSFER_WRITE)
            .dst_stage_mask(dst_stage)
            .dst_access_mask(dst_access)];
        let clear = vk::ClearColorValue {
            float32: [1.0, 0.0, 1.0, 1.0],
        };
        unsafe {
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&to_clear),
            );
            device.cmd_clear_color_image(
                cmd,
                offscreen_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &clear,
                &[super::color_range()],
            );
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&to_dst),
            );
        }
    }

    /// Copy the offscreen sentinel target into host-readable staging memory.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn record_offscreen_readback(
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        offscreen_image: vk::Image,
        src_layout: vk::ImageLayout,
        src_stage: Stage,
        src_access: Access,
        extent: vk::Extent2D,
        buffer: vk::Buffer,
    ) {
        let to_src = [vk::ImageMemoryBarrier2::default()
            .image(offscreen_image)
            .subresource_range(super::color_range())
            .old_layout(src_layout)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(Stage::COPY)
            .dst_access_mask(Access::TRANSFER_READ)];
        let region = full_copy_region(extent);
        let host = [vk::MemoryBarrier2::default()
            .src_stage_mask(Stage::COPY)
            .src_access_mask(Access::TRANSFER_WRITE)
            .dst_stage_mask(Stage::HOST)
            .dst_access_mask(Access::HOST_READ)];
        unsafe {
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&to_src),
            );
            device.cmd_copy_image_to_buffer(
                cmd,
                offscreen_image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                buffer,
                &[region],
            );
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&host),
            );
        }
    }

    /// Flush completed Point 1 (if staged for this frame), Point 2, Point 3, and Point 4 to disk
    /// right after `Presenter::draw`'s fence has already completed.
    pub(crate) fn finish(&mut self, swapchain_image: vk::Image) {
        let Some(mut active_frame) = self.active_frame.take() else {
            return;
        };
        let cfg = config();
        let frame_id = active_frame.frame_id;
        if let Err(error) = std::fs::create_dir_all(&cfg.output_dir) {
            eprintln!(
                "oldwolf frame capture mkdir failed | dir={} error={error:#}",
                cfg.output_dir.display()
            );
            return;
        }

        let mut summary = String::new();
        let _ = writeln!(summary, "frame_id={frame_id}");
        let _ = writeln!(summary, "present_path={}", active_frame.present_path);
        let _ = writeln!(
            summary,
            "swapchain_transfer_src={}",
            active_frame.swapchain_transfer_src
        );

        // Point 1: flush staged pre-post world target for this same frame if hooked.
        if let Some((meta, raw)) = take_staged_world_for_frame(frame_id, active_frame.source_image) {
            let stats = write_capture_files(&cfg.output_dir, &meta, &raw);
            append_summary_line(&mut summary, &meta, stats.as_ref());
        } else {
            let _ = writeln!(
                summary,
                "stage=world_pre_post status=not_recorded note=requires_shared_hook_in_direct_rs"
            );
        }

        // Point 2: present source before present transfer.
        if let Some(meta) = active_frame.present_meta.take()
            && let Some(raw) = buffer_slice(self.present_staging.as_ref(), meta.byte_len)
        {
            let stats = write_capture_files(&cfg.output_dir, &meta, raw);
            append_summary_line(&mut summary, &meta, stats.as_ref());
        }

        // Point 3: swapchain image after present transfer.
        let mut swapchain_bytes: Option<(u32, Vec<u8>)> = None;
        if let Some(mut meta) = active_frame.swapchain_meta.take() {
            meta.vk_image = swapchain_image.as_raw();
            if let Some(raw) = buffer_slice(self.swapchain_staging.as_ref(), meta.byte_len) {
                let stats = write_capture_files(&cfg.output_dir, &meta, raw);
                append_summary_line(&mut summary, &meta, stats.as_ref());
                swapchain_bytes = Some((meta.bytes_per_pixel, raw.to_vec()));
            }
        } else if !active_frame.swapchain_transfer_src {
            let _ = writeln!(
                summary,
                "stage=swapchain_after_blit status=unsupported reason=swapchain_lacks_TRANSFER_SRC"
            );
        }

        // Point 4: magenta-cleared offscreen target after the exact same present transfer.
        if let Some(meta) = active_frame.offscreen_meta.take()
            && let Some(raw) = buffer_slice(self.offscreen_staging.as_ref(), meta.byte_len)
        {
            let stats = write_capture_files(&cfg.output_dir, &meta, raw);
            append_summary_line(&mut summary, &meta, stats.as_ref());
            let (magenta_px, total_px) = count_sentinel_magenta_pixels(raw, meta.bytes_per_pixel);
            let magenta_pct = if total_px == 0 {
                0.0
            } else {
                magenta_px as f64 * 100.0 / total_px as f64
            };
            let compare_line = if let Some((swap_bpp, swap_raw)) = swapchain_bytes.as_ref()
                && *swap_bpp == meta.bytes_per_pixel
                && swap_raw.len() == raw.len()
            {
                let (matched, total) = compare_raw_pixels(swap_raw, raw, meta.bytes_per_pixel);
                let match_pct = if total == 0 {
                    0.0
                } else {
                    matched as f64 * 100.0 / total as f64
                };
                format!(
                    "compare present_path={} offscreen_magenta={magenta_px}/{total_px} ({magenta_pct:.2}%) swapchain_vs_offscreen_match={matched}/{total} ({match_pct:.2}%)",
                    active_frame.present_path
                )
            } else {
                format!(
                    "compare present_path={} offscreen_magenta={magenta_px}/{total_px} ({magenta_pct:.2}%)",
                    active_frame.present_path
                )
            };
            let _ = writeln!(summary, "{compare_line}");
            eprintln!("oldwolf frame capture compare | frame={frame_id} {compare_line}");
        }

        let summary_path = cfg.output_dir.join(format!("frame_{frame_id:06}_summary.txt"));
        if let Err(error) = std::fs::write(&summary_path, summary.as_bytes()) {
            eprintln!(
                "oldwolf frame capture summary write failed | path={} error={error:#}",
                summary_path.display()
            );
        }

        if active_frame.is_loading_bonus {
            LOADING_CAPTURED.store(true, Ordering::Release);
            eprintln!(
                "oldwolf frame capture loading complete | frame={frame_id} dir={}",
                cfg.output_dir.display()
            );
        } else {
            let captured = CAPTURED_FRAMES.fetch_add(1, Ordering::AcqRel) + 1;
            eprintln!(
                "oldwolf frame capture complete | frame={frame_id} captured={captured}/{} dir={}",
                cfg.max_frames,
                cfg.output_dir.display()
            );
        }
        if !active() {
            self.release_buffers();
            clear_staged_world();
        }
    }

    pub(crate) fn abort(&mut self) {
        self.active_frame = None;
    }

    pub(crate) fn release_buffers(&mut self) {
        self.present_staging = None;
        self.swapchain_staging = None;
        self.offscreen_staging = None;
        self.offscreen_target = None;
    }
}

pub(crate) fn count_sentinel_magenta_pixels(raw: &[u8], bpp: u32) -> (u64, u64) {
    if bpp != 4 {
        return (0, 0);
    }
    let total = (raw.len() / 4) as u64;
    let magenta = raw
        .chunks_exact(4)
        .filter(|px| *px == [0xFF, 0x00, 0xFF, 0xFF])
        .count() as u64;
    (magenta, total)
}

pub(crate) fn compare_raw_pixels(a: &[u8], b: &[u8], bpp: u32) -> (u64, u64) {
    let step = bpp as usize;
    if step == 0 || a.len() != b.len() {
        return (0, 0);
    }
    let total = (a.len() / step) as u64;
    let matched = a
        .chunks_exact(step)
        .zip(b.chunks_exact(step))
        .filter(|(p, q)| p == q)
        .count() as u64;
    (matched, total)
}

fn buffer_slice(buffer: Option<&Buffer>, byte_len: u64) -> Option<&[u8]> {
    let buffer = buffer?;
    let len = usize::try_from(byte_len).ok()?;
    if buffer.size < byte_len {
        return None;
    }
    let mapping = buffer.mapping()?;
    // SAFETY: `Placement::Mapped` is host-coherent and the caller waits on the GPU fence first.
    Some(unsafe { std::slice::from_raw_parts(mapping.as_ptr().cast::<u8>(), len) })
}

// ---------------------------------------------------------------------------
// Point 1 (World color target before post-processing) shared-hook API
// ---------------------------------------------------------------------------

/// Token returned by `record_world_color_target` and finalized after `NativeQueue::submit_commands`'s
/// existing fence retires. Kept ready for integration into `direct.rs`.
#[allow(dead_code)]
pub(crate) struct PendingWorldCapture {
    staging: Buffer,
    meta: CaptureMeta,
    has_mesh: bool,
    score: u32,
}

#[derive(Default)]
struct StagedWorld {
    frame_id: u64,
    /// Distinct candidate images captured in this frame (most recent pre-post snapshot per image).
    candidates: Vec<(CaptureMeta, Vec<u8>, bool, u32)>,
}

static STAGED_WORLD: Mutex<Option<StagedWorld>> = Mutex::new(None);
static WORLD_FRAME_BUDGET: Mutex<(u64, u32)> = Mutex::new((0, 0));

fn take_world_capture_slot(frame_id: u64) -> bool {
    let mut guard = WORLD_FRAME_BUDGET.lock().unwrap_or_else(|e| e.into_inner());
    if guard.0 != frame_id {
        *guard = (frame_id, 0);
    }
    if guard.1 >= MAX_WORLD_CAPTURES_PER_FRAME {
        return false;
    }
    guard.1 += 1;
    true
}

fn clear_staged_world() {
    *STAGED_WORLD.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

fn take_staged_world_for_frame(frame_id: u64, present_source: vk::Image) -> Option<(CaptureMeta, Vec<u8>)> {
    let mut guard = STAGED_WORLD.lock().unwrap_or_else(|e| e.into_inner());
    let staged = guard.as_mut()?;
    if staged.frame_id != frame_id || staged.candidates.is_empty() {
        return None;
    }
    let candidates = std::mem::take(&mut staged.candidates);
    // Prefer a world color target distinct from the final present source, ranked by
    // (distinct_from_present, has_mesh, format_score, area).
    let best_idx = candidates
        .iter()
        .enumerate()
        .max_by_key(|(_, (meta, _, has_mesh, score))| {
            (
                meta.vk_image != present_source.as_raw(),
                *has_mesh,
                *score,
                u64::from(meta.width) * u64::from(meta.height),
            )
        })
        .map(|(i, _)| i)?;
    let (mut meta, raw, _, _) = candidates.into_iter().nth(best_idx)?;
    if meta.vk_image == present_source.as_raw() {
        meta.note.push_str(" in_place_present_source=true");
    }
    Some((meta, raw))
}

/// Heuristic ranking for identifying the pre-post world color target among color attachments.
pub(crate) fn world_target_score(format: vk::Format, extent: vk::Extent2D, has_mesh: bool) -> u32 {
    if extent.width < 640 || extent.height < 360 {
        return 0;
    }
    let fmt_score = match format {
        vk::Format::B10G11R11_UFLOAT_PACK32 | vk::Format::R16G16B16A16_SFLOAT => 40,
        vk::Format::A2B10G10R10_UNORM_PACK32 | vk::Format::A2R10G10B10_UNORM_PACK32 => 30,
        vk::Format::R8G8B8A8_UNORM
        | vk::Format::R8G8B8A8_SRGB
        | vk::Format::B8G8R8A8_UNORM
        | vk::Format::B8G8R8A8_SRGB => 20,
        _ => 10,
    };
    fmt_score + if has_mesh { 50 } else { 0 }
}

/// Shared-code hook for Point 1 (`world_pre_post`): records a non-blocking GPU copy of a
/// color attachment after a world render pass completes (or right before post-processing reads it).
///
/// SAFETY: `cmd` is open outside a render pass, `image` is in `GENERAL` layout, and the caller
/// must keep the returned `PendingWorldCapture` alive until the submission fence retires.
#[allow(dead_code)]
pub(crate) unsafe fn record_world_color_target(
    gpu: &Arc<Gpu>,
    cmd: vk::CommandBuffer,
    frame_id: u64,
    batch_id: u64,
    image: &crate::image::Image,
    has_mesh: bool,
    pass_name: &str,
) -> Option<PendingWorldCapture> {
    if !active() {
        return None;
    }
    let cfg = config();
    if let Some(start) = cfg.start_frame
        && frame_id < start
    {
        return None;
    }
    if image.aspect != vk::ImageAspectFlags::COLOR
        || image.kind != vk::ImageType::TYPE_2D
        || image.samples != vk::SampleCountFlags::TYPE_1
        || !image.usage.contains(vk::ImageUsageFlags::TRANSFER_SRC)
    {
        return None;
    }
    if let Some(filter) = &cfg.world_filter {
        let desc = format!("{:?} {}x{}", image.format, image.extent.width, image.extent.height)
            .to_ascii_uppercase();
        if !desc.contains(filter.as_str()) {
            return None;
        }
    } else if !has_mesh
        && !matches!(
            image.format,
            vk::Format::B10G11R11_UFLOAT_PACK32
                | vk::Format::R16G16B16A16_SFLOAT
                | vk::Format::A2B10G10R10_UNORM_PACK32
                | vk::Format::A2R10G10B10_UNORM_PACK32
        )
    {
        return None;
    }
    let score = world_target_score(image.format, image.extent, has_mesh);
    if score == 0 || !take_world_capture_slot(frame_id) {
        return None;
    }
    let (bpp, row_pitch, byte_len) = tight_layout(image.format, image.extent)?;
    let staging = Buffer::new(gpu, byte_len, Placement::Mapped).ok()?;
    let device = &gpu.device;
    let barrier = [image.barrier(Stage::COPY, Access::TRANSFER_READ, true)];
    let region = full_copy_region(image.extent);
    unsafe {
        device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&barrier),
        );
        device.cmd_copy_image_to_buffer(
            cmd,
            image.image,
            vk::ImageLayout::GENERAL,
            staging.handle,
            &[region],
        );
        crate::copy_backing::barrier(
            device,
            cmd,
            Stage::COPY,
            Access::TRANSFER_WRITE,
            Stage::HOST,
            Access::HOST_READ,
        );
    }
    Some(PendingWorldCapture {
        staging,
        meta: CaptureMeta {
            frame_id,
            batch_id,
            stage: CaptureStage::WorldPrePost,
            vk_image: image.image.as_raw(),
            format: image.format,
            width: image.extent.width,
            height: image.extent.height,
            bytes_per_pixel: bpp,
            row_pitch,
            byte_len,
            note: format!("has_mesh={has_mesh} pass={pass_name}"),
        },
        has_mesh,
        score,
    })
}

/// Finalizes Point 1 captures after `NativeQueue::submit_commands`'s existing fence retires.
/// Copies bytes out of the staging buffer so the Vulkan staging memory is freed immediately.
#[allow(dead_code)]
pub(crate) fn finish_world_batch(pending: Vec<PendingWorldCapture>) {
    if pending.is_empty() || !active() {
        return;
    }
    let mut guard = STAGED_WORLD.lock().unwrap_or_else(|e| e.into_inner());
    for item in pending {
        let Some(slice) = buffer_slice(Some(&item.staging), item.meta.byte_len) else {
            continue;
        };
        let bytes = slice.to_vec();
        let entry = guard.get_or_insert_with(|| StagedWorld {
            frame_id: item.meta.frame_id,
            candidates: Vec::new(),
        });
        if entry.frame_id != item.meta.frame_id {
            entry.frame_id = item.meta.frame_id;
            entry.candidates.clear();
        }
        if let Some(existing) = entry
            .candidates
            .iter_mut()
            .find(|(m, _, _, _)| m.vk_image == item.meta.vk_image)
        {
            *existing = (item.meta, bytes, item.has_mesh, item.score);
        } else if entry.candidates.len() < 4 {
            entry
                .candidates
                .push((item.meta, bytes, item.has_mesh, item.score));
        }
    }
}

// ---------------------------------------------------------------------------
// Offline analysis, BMP preview encoder, and metadata writer
// ---------------------------------------------------------------------------

fn append_summary_line(out: &mut String, meta: &CaptureMeta, stats: Option<&PixelStats>) {
    let _ = write!(
        out,
        "stage={} vk_image={:#x} format={:?} raw_format={} dims={}x{} bpp={} row_pitch={} bytes={}",
        meta.stage.label(),
        meta.vk_image,
        meta.format,
        meta.format.as_raw(),
        meta.width,
        meta.height,
        meta.bytes_per_pixel,
        meta.row_pitch,
        meta.byte_len,
    );
    if let Some(s) = stats {
        let total = s.pixel_count.max(1) as f64;
        let _ = write!(
            out,
            " blake3={} zero_rgb_pct={:.2} zero_alpha_pct={:.2} nan_inf={} parity_diff=[1x1:{:.2},2x2:{:.2},4x4:{:.2},8x8:{:.2},16x16:{:.2}]",
            &s.blake3_hex[..16],
            (s.zero_rgb_pixels as f64 * 100.0) / total,
            (s.zero_alpha_pixels as f64 * 100.0) / total,
            s.nan_or_inf_channels,
            s.parity_1x1_diff,
            s.parity_2x2_diff,
            s.parity_4x4_diff,
            s.parity_8x8_diff,
            s.parity_16x16_diff,
        );
    }
    if !meta.note.is_empty() {
        let _ = write!(out, " note=\"{}\"", meta.note);
    }
    let _ = writeln!(out);
}

fn write_capture_files(dir: &Path, meta: &CaptureMeta, raw: &[u8]) -> Option<PixelStats> {
    let stem = format!("frame_{:06}_{}", meta.frame_id, meta.stage.file_tag());
    let raw_path = dir.join(format!("{stem}.raw"));
    let bmp_path = dir.join(format!("{stem}.bmp"));
    let meta_path = dir.join(format!("{stem}.meta.txt"));

    if let Err(error) = std::fs::write(&raw_path, raw) {
        eprintln!(
            "oldwolf frame capture raw write failed | path={} error={error:#}",
            raw_path.display()
        );
    }

    let (stats, bmp_written) = match decode_rgba8_and_stats(meta.format, meta.width, meta.height, raw) {
        Some((rgba, stats)) => {
            let bmp = encode_bmp_24_from_rgba8(meta.width, meta.height, &rgba);
            let ok = match std::fs::write(&bmp_path, &bmp) {
                Ok(()) => true,
                Err(error) => {
                    eprintln!(
                        "oldwolf frame capture bmp write failed | path={} error={error:#}",
                        bmp_path.display()
                    );
                    false
                }
            };
            (Some(stats), ok)
        }
        None => (None, false),
    };

    let mut text = String::new();
    let _ = writeln!(text, "frame_id={}", meta.frame_id);
    let _ = writeln!(text, "batch_id={}", meta.batch_id);
    let _ = writeln!(text, "stage={}", meta.stage.label());
    let _ = writeln!(text, "vk_image={:#x}", meta.vk_image);
    let _ = writeln!(text, "format={:?}", meta.format);
    let _ = writeln!(text, "vk_format_raw={}", meta.format.as_raw());
    let _ = writeln!(text, "width={}", meta.width);
    let _ = writeln!(text, "height={}", meta.height);
    let _ = writeln!(text, "bytes_per_pixel={}", meta.bytes_per_pixel);
    let _ = writeln!(text, "row_pitch={}", meta.row_pitch);
    let _ = writeln!(text, "byte_len={}", meta.byte_len);
    let _ = writeln!(text, "raw_file={}", raw_path.file_name().unwrap().to_string_lossy());
    let _ = writeln!(
        text,
        "bmp_file={}",
        if bmp_written {
            bmp_path.file_name().unwrap().to_string_lossy().into_owned()
        } else {
            "none".to_owned()
        }
    );
    let _ = writeln!(text, "note={}", meta.note);
    if let Some(s) = &stats {
        let total = s.pixel_count.max(1) as f64;
        let _ = writeln!(text, "blake3={}", s.blake3_hex);
        let _ = writeln!(text, "pixel_count={}", s.pixel_count);
        let _ = writeln!(
            text,
            "zero_rgb_pixels={} ({:.2}%)",
            s.zero_rgb_pixels,
            (s.zero_rgb_pixels as f64 * 100.0) / total
        );
        let _ = writeln!(
            text,
            "zero_alpha_pixels={} ({:.2}%)",
            s.zero_alpha_pixels,
            (s.zero_alpha_pixels as f64 * 100.0) / total
        );
        let _ = writeln!(text, "nan_or_inf_channels={}", s.nan_or_inf_channels);
        let _ = writeln!(text, "parity_1x1_diff={:.3}", s.parity_1x1_diff);
        let _ = writeln!(text, "parity_2x2_diff={:.3}", s.parity_2x2_diff);
        let _ = writeln!(text, "parity_4x4_diff={:.3}", s.parity_4x4_diff);
        let _ = writeln!(text, "parity_8x8_diff={:.3}", s.parity_8x8_diff);
        let _ = writeln!(text, "parity_16x16_diff={:.3}", s.parity_16x16_diff);
        let _ = writeln!(text, "sample_rgba_25_50_75={:02x?}", s.sample_pixels);
    }
    if let Err(error) = std::fs::write(&meta_path, text.as_bytes()) {
        eprintln!(
            "oldwolf frame capture meta write failed | path={} error={error:#}",
            meta_path.display()
        );
    }

    if let Some(s) = &stats {
        let total = s.pixel_count.max(1) as f64;
        eprintln!(
            "oldwolf frame capture | frame={} stage={} format={:?} dims={}x{} pitch={} zero_rgb={:.1}% zero_a={:.1}% nan_inf={} parity=[1:{:.1},2:{:.1},4:{:.1},8:{:.1},16:{:.1}] hash={}",
            meta.frame_id,
            meta.stage.label(),
            meta.format,
            meta.width,
            meta.height,
            meta.row_pitch,
            (s.zero_rgb_pixels as f64 * 100.0) / total,
            (s.zero_alpha_pixels as f64 * 100.0) / total,
            s.nan_or_inf_channels,
            s.parity_1x1_diff,
            s.parity_2x2_diff,
            s.parity_4x4_diff,
            s.parity_8x8_diff,
            s.parity_16x16_diff,
            &s.blake3_hex[..16],
        );
    } else {
        eprintln!(
            "oldwolf frame capture | frame={} stage={} format={:?} dims={}x{} pitch={} raw_only=true",
            meta.frame_id,
            meta.stage.label(),
            meta.format,
            meta.width,
            meta.height,
            meta.row_pitch,
        );
    }
    stats
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x03ff);
    let out = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal half-float
            let val = (frac as f32) * (2.0f32).powi(-24);
            return if sign != 0 { -val } else { val };
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(out)
}

fn ufloat_to_f32(bits: u32, mantissa_bits: u32) -> f32 {
    let exp = (bits >> mantissa_bits) & 0x1f;
    let frac = bits & ((1u32 << mantissa_bits) - 1);
    if exp == 0 {
        (frac as f32) * 2.0f32.powi(-(14 + mantissa_bits as i32))
    } else if exp == 31 {
        if frac == 0 { f32::INFINITY } else { f32::NAN }
    } else {
        let mant = 1.0 + (frac as f32) / ((1u32 << mantissa_bits) as f32);
        mant * 2.0f32.powi(exp as i32 - 15)
    }
}

fn hdr_channel_to_u8(v: f32, nan_inf: &mut u64) -> u8 {
    if !v.is_finite() {
        *nan_inf += 1;
        return 255;
    }
    let clamped = v.max(0.0);
    // Simple Reinhard + gamma 2.2 preview tonemap for HDR formats.
    let mapped = clamped / (1.0 + clamped);
    let srgb = mapped.powf(1.0 / 2.2).clamp(0.0, 1.0);
    (srgb * 255.0 + 0.5) as u8
}

fn decode_rgba8_and_stats(
    format: vk::Format,
    width: u32,
    height: u32,
    raw: &[u8],
) -> Option<(Vec<u8>, PixelStats)> {
    use vk::Format as F;
    let bpp = format_bytes_per_pixel(format)? as usize;
    let pixels = (width as usize).checked_mul(height as usize)?;
    if raw.len() < pixels.checked_mul(bpp)? {
        return None;
    }
    let mut rgba = vec![0u8; pixels * 4];
    let mut nan_inf = 0u64;
    let mut zero_rgb = 0u64;
    let mut zero_alpha = 0u64;

    // Parity accumulators for tile sizes 1, 2, 4, 8, 16 (even vs odd tile luminance).
    const SHIFTS: [u32; 5] = [0, 1, 2, 3, 4];
    let mut sum = [[0u64; 2]; 5];
    let mut cnt = [[0u64; 2]; 5];

    for y in 0..height {
        let row_idx = y as usize * width as usize;
        for x in 0..width {
            let idx = row_idx + x as usize;
            let off = idx * bpp;
            let px: [u8; 4] = match format {
                F::R8G8B8A8_UNORM | F::R8G8B8A8_SRGB => [raw[off], raw[off + 1], raw[off + 2], raw[off + 3]],
                F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB => [raw[off + 2], raw[off + 1], raw[off], raw[off + 3]],
                F::A2B10G10R10_UNORM_PACK32 => {
                    let w = u32::from_le_bytes(raw[off..off + 4].try_into().ok()?);
                    let r = ((w & 0x3ff) * 255 / 1023) as u8;
                    let g = (((w >> 10) & 0x3ff) * 255 / 1023) as u8;
                    let b = (((w >> 20) & 0x3ff) * 255 / 1023) as u8;
                    let a = (((w >> 30) & 0x3) * 85) as u8;
                    [r, g, b, a]
                }
                F::A2R10G10B10_UNORM_PACK32 => {
                    let w = u32::from_le_bytes(raw[off..off + 4].try_into().ok()?);
                    let b = ((w & 0x3ff) * 255 / 1023) as u8;
                    let g = (((w >> 10) & 0x3ff) * 255 / 1023) as u8;
                    let r = (((w >> 20) & 0x3ff) * 255 / 1023) as u8;
                    let a = (((w >> 30) & 0x3) * 85) as u8;
                    [r, g, b, a]
                }
                F::B10G11R11_UFLOAT_PACK32 => {
                    let w = u32::from_le_bytes(raw[off..off + 4].try_into().ok()?);
                    let r = ufloat_to_f32(w & 0x7ff, 6);
                    let g = ufloat_to_f32((w >> 11) & 0x7ff, 6);
                    let b = ufloat_to_f32((w >> 22) & 0x3ff, 5);
                    [
                        hdr_channel_to_u8(r, &mut nan_inf),
                        hdr_channel_to_u8(g, &mut nan_inf),
                        hdr_channel_to_u8(b, &mut nan_inf),
                        255,
                    ]
                }
                F::E5B9G9R9_UFLOAT_PACK32 => {
                    let w = u32::from_le_bytes(raw[off..off + 4].try_into().ok()?);
                    let exp = ((w >> 27) & 0x1f) as i32 - 15 - 9;
                    let scale = 2.0f32.powi(exp);
                    let r = (w & 0x1ff) as f32 * scale;
                    let g = ((w >> 9) & 0x1ff) as f32 * scale;
                    let b = ((w >> 18) & 0x1ff) as f32 * scale;
                    [
                        hdr_channel_to_u8(r, &mut nan_inf),
                        hdr_channel_to_u8(g, &mut nan_inf),
                        hdr_channel_to_u8(b, &mut nan_inf),
                        255,
                    ]
                }
                F::R16G16B16A16_SFLOAT => {
                    let r = f16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]]));
                    let g = f16_to_f32(u16::from_le_bytes([raw[off + 2], raw[off + 3]]));
                    let b = f16_to_f32(u16::from_le_bytes([raw[off + 4], raw[off + 5]]));
                    let a = f16_to_f32(u16::from_le_bytes([raw[off + 6], raw[off + 7]]));
                    let a8 = if a.is_finite() {
                        (a.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
                    } else {
                        nan_inf += 1;
                        255
                    };
                    [
                        hdr_channel_to_u8(r, &mut nan_inf),
                        hdr_channel_to_u8(g, &mut nan_inf),
                        hdr_channel_to_u8(b, &mut nan_inf),
                        a8,
                    ]
                }
                F::R16G16B16A16_UNORM => [raw[off + 1], raw[off + 3], raw[off + 5], raw[off + 7]],
                F::R32G32B32A32_SFLOAT => {
                    let r = f32::from_le_bytes(raw[off..off + 4].try_into().ok()?);
                    let g = f32::from_le_bytes(raw[off + 4..off + 8].try_into().ok()?);
                    let b = f32::from_le_bytes(raw[off + 8..off + 12].try_into().ok()?);
                    let a = f32::from_le_bytes(raw[off + 12..off + 16].try_into().ok()?);
                    let a8 = if a.is_finite() {
                        (a.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
                    } else {
                        nan_inf += 1;
                        255
                    };
                    [
                        hdr_channel_to_u8(r, &mut nan_inf),
                        hdr_channel_to_u8(g, &mut nan_inf),
                        hdr_channel_to_u8(b, &mut nan_inf),
                        a8,
                    ]
                }
                _ => return None,
            };
            let dst = idx * 4;
            rgba[dst..dst + 4].copy_from_slice(&px);
            if px[0] == 0 && px[1] == 0 && px[2] == 0 {
                zero_rgb += 1;
            }
            if px[3] == 0 {
                zero_alpha += 1;
            }
            let luma = u64::from(px[0]) + u64::from(px[1]) + u64::from(px[2]);
            for (i, &shift) in SHIFTS.iter().enumerate() {
                let p = (((x >> shift) ^ (y >> shift)) & 1) as usize;
                sum[i][p] += luma;
                cnt[i][p] += 1;
            }
        }
    }

    let parity_diff = |i: usize| -> f64 {
        let a = if cnt[i][0] > 0 {
            sum[i][0] as f64 / (cnt[i][0] as f64 * 3.0)
        } else {
            0.0
        };
        let b = if cnt[i][1] > 0 {
            sum[i][1] as f64 / (cnt[i][1] as f64 * 3.0)
        } else {
            0.0
        };
        (a - b).abs()
    };

    let sample_pixels = [1u32, 2, 3]
        .into_iter()
        .map(|part| {
            let sx = ((width * part) / 4).min(width - 1) as usize;
            let sy = ((height * part) / 4).min(height - 1) as usize;
            let o = (sy * width as usize + sx) * 4;
            [rgba[o], rgba[o + 1], rgba[o + 2], rgba[o + 3]]
        })
        .collect();

    let stats = PixelStats {
        blake3_hex: blake3::hash(&raw[..pixels * bpp]).to_hex().to_string(),
        pixel_count: pixels as u64,
        zero_rgb_pixels: zero_rgb,
        zero_alpha_pixels: zero_alpha,
        nan_or_inf_channels: nan_inf,
        sample_pixels,
        parity_1x1_diff: parity_diff(0),
        parity_2x2_diff: parity_diff(1),
        parity_4x4_diff: parity_diff(2),
        parity_8x8_diff: parity_diff(3),
        parity_16x16_diff: parity_diff(4),
    };
    Some((rgba, stats))
}

/// Encodes a standard 24-bit BGR BMP (bottom-up rows, 4-byte row alignment) so RGB channels
/// are directly inspectable in any image viewer regardless of alpha values.
pub(crate) fn encode_bmp_24_from_rgba8(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    let row_bytes = (width as usize * 3).next_multiple_of(4);
    let pixel_bytes = row_bytes * height as usize;
    let file_size = 54 + pixel_bytes;
    let mut out = vec![0u8; file_size];
    // BITMAPFILEHEADER (14 bytes)
    out[0..2].copy_from_slice(b"BM");
    out[2..6].copy_from_slice(&(file_size as u32).to_le_bytes());
    out[10..14].copy_from_slice(&54u32.to_le_bytes());
    // BITMAPINFOHEADER (40 bytes)
    out[14..18].copy_from_slice(&40u32.to_le_bytes());
    out[18..22].copy_from_slice(&(width as i32).to_le_bytes());
    out[22..26].copy_from_slice(&(height as i32).to_le_bytes());
    out[26..28].copy_from_slice(&1u16.to_le_bytes());
    out[28..30].copy_from_slice(&24u16.to_le_bytes());
    out[34..38].copy_from_slice(&(pixel_bytes as u32).to_le_bytes());

    for y in 0..height as usize {
        let src_row = (height as usize - 1 - y) * width as usize * 4;
        let dst_row = 54 + y * row_bytes;
        for x in 0..width as usize {
            let s = src_row + x * 4;
            let d = dst_row + x * 3;
            out[d] = rgba[s + 2]; // B
            out[d + 1] = rgba[s + 1]; // G
            out[d + 2] = rgba[s]; // R
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_is_opt_in_by_default_and_clamps_frame_limit() {
        let off = parse_config_from(None, None, None, None, None, None, None, None);
        assert!(!off.enabled);
        assert_eq!(off.max_frames, DEFAULT_MAX_FRAMES);
        assert_eq!(off.loading_frame, None);
        assert!(off.world_only);

        let on = parse_config_from(
            Some("1"),
            Some("C:/tmp/captures"),
            Some("99"),
            Some("6912"),
            Some("200"),
            Some("1"),
            Some("r16g16b16a16"),
            None,
        );
        assert!(on.enabled);
        assert_eq!(on.output_dir, PathBuf::from("C:/tmp/captures"));
        assert_eq!(on.max_frames, MAX_ALLOWED_FRAMES);
        assert_eq!(on.start_frame, Some(6912));
        assert_eq!(on.loading_frame, Some(200));
        assert!(!on.world_only);
        assert_eq!(on.world_filter.as_deref(), Some("R16G16B16A16"));
    }

    #[test]
    fn checkerboard_stats_detect_2x2_and_1x1_patterns() {
        let (w, h) = (16u32, 16u32);
        let mut raw = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize * 4;
                if ((x >> 1) ^ (y >> 1)) & 1 == 0 {
                    raw[idx..idx + 4].copy_from_slice(&[200, 180, 160, 255]);
                } else {
                    raw[idx..idx + 4].copy_from_slice(&[0, 0, 0, 0]);
                }
            }
        }
        let (rgba, stats) = decode_rgba8_and_stats(vk::Format::R8G8B8A8_UNORM, w, h, &raw).unwrap();
        assert_eq!(stats.pixel_count, 256);
        assert_eq!(stats.zero_rgb_pixels, 128);
        assert_eq!(stats.zero_alpha_pixels, 128);
        assert!(stats.parity_2x2_diff > 170.0, "expected strong 2x2 parity diff, got {}", stats.parity_2x2_diff);
        assert!(stats.parity_1x1_diff < 1.0, "expected ~0 1x1 diff for 2x2 tiles, got {}", stats.parity_1x1_diff);

        let bmp = encode_bmp_24_from_rgba8(w, h, &rgba);
        assert_eq!(&bmp[0..2], b"BM");
        assert_eq!(bmp.len(), 54 + (w as usize * 3).next_multiple_of(4) * h as usize);
        // Bottom-left pixel in BMP is (0, h-1); for y=15, x=0 -> (0>>1)^(15>>1) = 0^7 = 1 (black).
        assert_eq!(&bmp[54..57], &[0, 0, 0]);
        // Top-left pixel (0, 0) is stored in the last BMP row; BGR = [160, 180, 200].
        let top_row = 54 + (h as usize - 1) * (w as usize * 3).next_multiple_of(4);
        assert_eq!(&bmp[top_row..top_row + 3], &[160, 180, 200]);
    }

    #[test]
    fn hdr_decoders_handle_r16g16b16a16_sfloat_and_b10g11r11() {
        // 1x1 R16G16B16A16_SFLOAT: (1.0, 0.0, NaN, 1.0)
        let f16_one: u16 = 0x3c00;
        let f16_zero: u16 = 0x0000;
        let f16_nan: u16 = 0x7e00;
        let mut raw = Vec::new();
        for v in [f16_one, f16_zero, f16_nan, f16_one] {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let (rgba, stats) = decode_rgba8_and_stats(vk::Format::R16G16B16A16_SFLOAT, 1, 1, &raw).unwrap();
        assert_eq!(stats.nan_or_inf_channels, 1);
        assert!(rgba[0] > 170 && rgba[0] < 200);
        assert_eq!(rgba[1], 0);
        assert_eq!(rgba[2], 255);
        assert_eq!(rgba[3], 255);

        // 1x1 B10G11R11_UFLOAT_PACK32: R=1.0 (exp=15, mant=0 -> 15<<6), G=0, B=1.0 (15<<5)
        let packed: u32 = (15 << 6) | ((15 << 5) << 22);
        let (rgba2, stats2) = decode_rgba8_and_stats(
            vk::Format::B10G11R11_UFLOAT_PACK32,
            1,
            1,
            &packed.to_le_bytes(),
        )
        .unwrap();
        assert_eq!(stats2.nan_or_inf_channels, 0);
        assert!(rgba2[0] > 170 && rgba2[0] < 200);
        assert_eq!(rgba2[1], 0);
        assert!(rgba2[2] > 170 && rgba2[2] < 200);
        assert_eq!(rgba2[3], 255);
    }

    #[test]
    fn tight_layout_and_world_target_scoring() {
        let (bpp, pitch, bytes) = tight_layout(
            vk::Format::R8G8B8A8_UNORM,
            vk::Extent2D { width: 3840, height: 2160 },
        )
        .unwrap();
        assert_eq!((bpp, pitch, bytes), (4, 15_360, 33_177_600));
        assert!(
            world_target_score(
                vk::Format::R16G16B16A16_SFLOAT,
                vk::Extent2D { width: 2560, height: 1440 },
                true
            ) > world_target_score(
                vk::Format::R8G8B8A8_UNORM,
                vk::Extent2D { width: 3840, height: 2160 },
                false
            )
        );
        assert_eq!(
            world_target_score(
                vk::Format::R16G16B16A16_SFLOAT,
                vk::Extent2D { width: 256, height: 256 },
                true
            ),
            0
        );
    }

    #[test]
    fn write_capture_files_emits_raw_bmp_and_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let meta = CaptureMeta {
            frame_id: 6912,
            batch_id: 27643,
            stage: CaptureStage::PresentSource,
            vk_image: 0x1234,
            format: vk::Format::R8G8B8A8_UNORM,
            width: 4,
            height: 2,
            bytes_per_pixel: 4,
            row_pitch: 16,
            byte_len: 32,
            note: "test".into(),
        };
        let raw = vec![0x80u8; 32];
        let stats = write_capture_files(dir.path(), &meta, &raw).unwrap();
        assert_eq!(stats.pixel_count, 8);
        assert!(dir.path().join("frame_006912_02_present_source.raw").exists());
        assert!(dir.path().join("frame_006912_02_present_source.bmp").exists());
        let meta_txt = std::fs::read_to_string(dir.path().join("frame_006912_02_present_source.meta.txt")).unwrap();
        assert!(meta_txt.contains("frame_id=6912"));
        assert!(meta_txt.contains("row_pitch=16"));
        assert!(meta_txt.contains("format=R8G8B8A8_UNORM"));
        assert!(meta_txt.contains("width=4"));
        assert!(meta_txt.contains("height=2"));
    }

    #[test]
    fn staged_world_prefers_pre_post_target_distinct_from_present_source() {
        let present_handle = vk::Image::from_raw(0x2000);
        let world_handle = vk::Image::from_raw(0x1000);
        let mk = |img: u64, fmt: vk::Format, w: u32, h: u32| CaptureMeta {
            frame_id: 6912,
            batch_id: 27643,
            stage: CaptureStage::WorldPrePost,
            vk_image: img,
            format: fmt,
            width: w,
            height: h,
            bytes_per_pixel: 4,
            row_pitch: w * 4,
            byte_len: u64::from(w * h * 4),
            note: "pass".into(),
        };
        {
            let mut guard = STAGED_WORLD.lock().unwrap_or_else(|e| e.into_inner());
            *guard = Some(StagedWorld {
                frame_id: 6912,
                candidates: vec![
                    (mk(present_handle.as_raw(), vk::Format::R8G8B8A8_UNORM, 3840, 2160), vec![1; 4], true, 70),
                    (mk(world_handle.as_raw(), vk::Format::B10G11R11_UFLOAT_PACK32, 2560, 1440), vec![2; 4], true, 90),
                ],
            });
        }
        let (chosen, bytes) = take_staged_world_for_frame(6912, present_handle).unwrap();
        assert_eq!(chosen.vk_image, world_handle.as_raw());
        assert_eq!(chosen.format, vk::Format::B10G11R11_UFLOAT_PACK32);
        assert_eq!(bytes, vec![2; 4]);
        assert!(!chosen.note.contains("in_place_present_source"));
    }

    #[test]
    fn sentinel_magenta_and_pixel_comparison_counts_are_exact() {
        let offscreen = [
            0xFF, 0x00, 0xFF, 0xFF, // sentinel magenta
            0x00, 0x00, 0x00, 0x00, // black
            0x20, 0x40, 0x60, 0xFF, // valid
            0xFF, 0x00, 0xFF, 0xFF, // sentinel magenta
        ];
        let swapchain = [
            0x20, 0x40, 0x60, 0xFF,
            0x00, 0x00, 0x00, 0x00,
            0x20, 0x40, 0x60, 0xFF,
            0x10, 0x10, 0x10, 0xFF,
        ];
        assert_eq!(count_sentinel_magenta_pixels(&offscreen, 4), (2, 4));
        assert_eq!(compare_raw_pixels(&swapchain, &offscreen, 4), (2, 4));
        assert_eq!(compare_raw_pixels(&offscreen, &offscreen, 4), (4, 4));
    }
}
