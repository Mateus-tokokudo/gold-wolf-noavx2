use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicU8, AtomicU64, Ordering},
};

use anyhow::{Context, Result, ensure};
use ash::vk;

use crate::{gpu::Gpu, image_memory::ImageMemory};

pub(crate) fn compatibility_on() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("OLDWOLF_IMAGE_COMPAT").is_none_or(|value| value != "0"))
}

/// VRAM kept free for render, depth and storage targets once sampled
/// images start spilling to system memory.
const TARGET_RESERVE: u64 = 512 << 20;

/// OLDWOLF_DISABLE_DCC=1: force AMD Polaris (GFX8) drivers to disable DCC on
/// optimal color images by omitting VkImageFormatListCreateInfo, setting
/// MUTABLE_FORMAT | EXTENDED_USAGE, and adding STORAGE on 1x color attachments
/// when supported.
pub(crate) fn disable_dcc() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_DISABLE_DCC").is_some_and(|v| v == "1"))
}

/// OLDWOLF_IMAGE_SPILL=0: images never leave VRAM (allocation fails instead).
fn spill_on() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("OLDWOLF_IMAGE_SPILL").is_none_or(|value| value != "0"))
}

/// OLDWOLF_RAM_SPILL_FIX=0: restore legacy system-memory image pooling and
/// VRAM-only eviction (may over-commit 64 MiB host blocks and spill textures
/// into system RAM under world load).
pub(crate) fn spill_fix_on() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("OLDWOLF_RAM_SPILL_FIX").is_none_or(|value| value != "0"))
}

static SPILLED_LIVE_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static COPIED_IMAGES: [[std::sync::atomic::AtomicU64; 2]; 2] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 2];

static IMAGE_CATEGORIES: [[std::sync::atomic::AtomicU64; 2]; 2] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 2];

/// Images only sampled that were made since the start: on the card, and in
/// system memory.
pub(crate) static TEXTURES_MADE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Bytes of those on the card.
pub(crate) static TEXTURE_BYTES_MADE: AtomicU64 = AtomicU64::new(0);

/// A target of this size has its memory to itself, so that it can rest.
const RESTS_FROM: u64 = 1 << 20;

fn target_usage(usage: vk::ImageUsageFlags) -> bool {
    use vk::ImageUsageFlags as U;
    usage.intersects(U::COLOR_ATTACHMENT | U::DEPTH_STENCIL_ATTACHMENT | U::STORAGE)
}

pub(crate) fn budget_image_bytes(target: bool) -> (u64, u64) {
    let [local, host] = IMAGE_CATEGORIES[usize::from(target)].each_ref().map(|bytes| bytes.load(Ordering::Relaxed));
    (local, host)
}

pub(crate) fn copied_image_stats() -> [[u64; 2]; 2] {
    COPIED_IMAGES.each_ref().map(|group| group.each_ref().map(|n| n.load(Ordering::Relaxed)))
}

/// Current live bytes of optimal-tiled images residing in host system memory.
pub(crate) fn spilled_live_bytes() -> u64 {
    SPILLED_LIVE_BYTES.load(Ordering::Relaxed)
}

/// OLDWOLF_LAZY_TEXTURES=0: allocate placed/address texture Vulkan images
/// eagerly at view creation time (old path).
pub(crate) fn lazy_textures_on() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("OLDWOLF_LAZY_TEXTURES").is_none_or(|value| value != "0"))
}

/// Pure-CPU metadata for an image, sufficient to validate shader views
/// without creating a Vulkan image or allocating device memory.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ImageMeta {
    pub(crate) format: vk::Format,
    pub(crate) extent: vk::Extent2D,
    pub(crate) depth: u32,
    pub(crate) kind: vk::ImageType,
    pub(crate) samples: vk::SampleCountFlags,
    pub(crate) aspect: vk::ImageAspectFlags,
    pub(crate) levels: u32,
    pub(crate) layers: u32,
    pub(crate) usage: vk::ImageUsageFlags,
    pub(crate) alias_mutable: bool,
}

impl ImageMeta {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn validate(
        gpu: &Gpu,
        dxgi: u32,
        kind: vk::ImageType,
        extent: vk::Extent3D,
        levels: u32,
        layers: u32,
        flags: u32,
        sample_count: u32,
    ) -> Result<Self> {
        use vk::{ImageAspectFlags as A, ImageUsageFlags as U};
        let (format, aspect) = match (dxgi, flags & 2 != 0) {
            (39, true) => (vk::Format::D32_SFLOAT, A::DEPTH),
            (53, true) => (vk::Format::D16_UNORM, A::DEPTH),
            _ => format(dxgi).with_context(|| format!("unsupported DXGI format {dxgi}"))?,
        };
        let depth = aspect.contains(A::DEPTH);
        ensure!(
            levels > 0 && layers > 0 && ((flags & 2) != 0) == depth,
            "image attachment flags do not match DXGI format {dxgi}"
        );
        let mut usage = crate::depth_write::transfer_usage(gpu, aspect, kind, sample_count);
        if flags & 8 == 0 {
            usage |= U::SAMPLED;
        }
        if flags & 1 != 0 {
            usage |= U::COLOR_ATTACHMENT;
        }
        if flags & 2 != 0 {
            usage |= U::DEPTH_STENCIL_ATTACHMENT;
        }
        if flags & 4 != 0 && !depth {
            usage |= U::STORAGE;
        }
        let samples = vk::SampleCountFlags::from_raw(sample_count);
        let max_dim = extent.width.max(extent.height).max(extent.depth);
        ensure!(
            extent.width != 0
                && extent.height != 0
                && extent.depth != 0
                && (kind == vk::ImageType::TYPE_3D || extent.depth == 1)
                && (kind != vk::ImageType::TYPE_3D || layers == 1)
                && sample_count.is_power_of_two()
                && levels <= u32::BITS - max_dim.leading_zeros(),
            "image {:?} has an invalid size or subresource count",
            extent
        );
        let alias_mutable = !depth
            && sample_count == 1
            && (typeless(dxgi) || alias_mutable_candidate(dxgi, flags));
        Ok(Self {
            format,
            extent: vk::Extent2D {
                width: extent.width,
                height: extent.height,
            },
            depth: extent.depth,
            kind,
            samples,
            aspect,
            levels,
            layers,
            usage,
            alias_mutable,
        })
    }

    pub(crate) fn range(&self, aspect: vk::ImageAspectFlags) -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange::default()
            .aspect_mask(aspect)
            .level_count(self.levels)
            .layer_count(self.layers)
    }
}

/// Shared 1x1 zero-initialized placeholder images and views (one per view
/// dimension, color + depth) bound while a lazy texture is not yet resident.
pub(crate) struct Placeholders {
    gpu: Arc<Gpu>,
    _images: Vec<Image>,
    color: [vk::ImageView; 7],
    depth: [vk::ImageView; 3],
    /// A dark grey that alpha tests throw away, 2D and 2D array (`MISSING_SOFT`).
    soft: [vk::ImageView; 2],
}

/// Linear, about what streets and walls have.
const SOFT: [f32; 4] = [0.18, 0.18, 0.18, 0.0];

impl Placeholders {
    pub(crate) fn new(gpu: &Arc<Gpu>) -> Result<Self> {
        use vk::{ImageType as T, ImageViewType as V};
        let specs = [
            (28u32, T::TYPE_1D, 1u32, 0u32, V::TYPE_1D, vk::ImageAspectFlags::COLOR),
            (28, T::TYPE_1D, 1, 0, V::TYPE_1D_ARRAY, vk::ImageAspectFlags::COLOR),
            (28, T::TYPE_2D, 1, 0, V::TYPE_2D, vk::ImageAspectFlags::COLOR),
            (28, T::TYPE_2D, 1, 0, V::TYPE_2D_ARRAY, vk::ImageAspectFlags::COLOR),
            (28, T::TYPE_3D, 1, 0, V::TYPE_3D, vk::ImageAspectFlags::COLOR),
            (28, T::TYPE_2D, 6, 0, V::CUBE, vk::ImageAspectFlags::COLOR),
            (28, T::TYPE_2D, 6, 0, V::CUBE_ARRAY, vk::ImageAspectFlags::COLOR),
            (40, T::TYPE_2D, 1, 2, V::TYPE_2D, vk::ImageAspectFlags::DEPTH),
            (40, T::TYPE_2D, 1, 2, V::TYPE_2D_ARRAY, vk::ImageAspectFlags::DEPTH),
            (40, T::TYPE_2D, 6, 2, V::CUBE, vk::ImageAspectFlags::DEPTH),
            (28, T::TYPE_2D, 1, 0, V::TYPE_2D, vk::ImageAspectFlags::COLOR),
            (28, T::TYPE_2D, 1, 0, V::TYPE_2D_ARRAY, vk::ImageAspectFlags::COLOR),
        ];
        const FIRST_SOFT: usize = 10;
        let mut images = Vec::with_capacity(specs.len());
        let mut views = Vec::with_capacity(specs.len());
        let extent = vk::Extent3D { width: 1, height: 1, depth: 1 };
        for &(dxgi, kind, layers, flags, vtype, aspect) in &specs {
            let img = Image::new(gpu, dxgi, kind, extent, 1, layers, flags)?;
            let range = img.range(aspect);
            let mut use_flags = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::SAMPLED);
            let info = vk::ImageViewCreateInfo::default()
                .image(img.image)
                .view_type(vtype)
                .format(img.format)
                .subresource_range(range)
                .push_next(&mut use_flags);
            let view = unsafe { gpu.device.create_image_view(&info, None) }
                .context("create placeholder image view")?;
            images.push(img);
            views.push(view);
        }
        // Clear and transition all 12 tiny 1x1 placeholders to GENERAL once.
        let d = &gpu.device;
        unsafe {
            let pool = d.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family),
                None,
            )?;
            let cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            )?[0];
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            // `OLDWOLF_MISSING_PINK=1`: a 2D texture that is not there yet shows
            // pink, so what is still black on the screen has another cause.
            // `OLDWOLF_MISSING_GREY=1`: it shows a middle grey instead of black (as a
            // normal map that is a flat surface). Pink wins when both are set.
            let set = |name| std::env::var_os(name).is_some_and(|v| v == "1");
            let missing = if set("OLDWOLF_MISSING_PINK") {
                Some([1.0, 0.0, 1.0, 1.0])
            } else if set("OLDWOLF_MISSING_GREY") {
                Some([0.5, 0.5, 0.5, 1.0])
            } else {
                None
            };
            for (index, (img, spec)) in images.iter().zip(&specs).enumerate() {
                let missing = missing.or((index >= FIRST_SOFT).then_some(SOFT));
                let plain = spec.1 == T::TYPE_2D && spec.2 == 1 && spec.5 == vk::ImageAspectFlags::COLOR;
                match missing {
                    Some(colour) if plain => img.clear(cmd, colour, false),
                    _ => {
                        img.initialize_zero(cmd);
                    }
                }
            }
            let barriers: Vec<_> = images
                .iter()
                .map(|img| {
                    img.barrier(
                        vk::PipelineStageFlags2::ALL_COMMANDS,
                        vk::AccessFlags2::SHADER_SAMPLED_READ,
                        true,
                    )
                })
                .collect();
            d.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&barriers),
            );
            d.end_command_buffer(cmd)?;
            let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            crate::copy_backing::submit(gpu, &cmds, fence)?;
            {
                let _watchdog = crate::title::watchdog::Wait::fence();
                crate::title::window_wait::vulkan_fence(d, fence)?;
            }
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
        }
        for img in &images {
            img.initialize();
        }
        Ok(Self {
            gpu: gpu.clone(),
            _images: images,
            color: views[0..7].try_into().unwrap(),
            depth: views[7..10].try_into().unwrap(),
            soft: views[FIRST_SOFT..].try_into().unwrap(),
        })
    }

    /// The one for the colours of a surface, if there is one for `kind`.
    pub(crate) fn soft(&self, kind: vk::ImageViewType) -> Option<vk::ImageView> {
        match kind {
            vk::ImageViewType::TYPE_2D => Some(self.soft[0]),
            vk::ImageViewType::TYPE_2D_ARRAY => Some(self.soft[1]),
            _ => None,
        }
    }

    pub(crate) fn get(&self, kind: vk::ImageViewType, depth: bool) -> vk::ImageView {
        use vk::ImageViewType as V;
        if depth {
            return match kind {
                V::TYPE_2D_ARRAY => self.depth[1],
                V::CUBE | V::CUBE_ARRAY => self.depth[2],
                _ => self.depth[0],
            };
        }
        match kind {
            V::TYPE_1D => self.color[0],
            V::TYPE_1D_ARRAY => self.color[1],
            V::TYPE_2D => self.color[2],
            V::TYPE_2D_ARRAY => self.color[3],
            V::TYPE_3D => self.color[4],
            V::CUBE => self.color[5],
            V::CUBE_ARRAY => self.color[6],
            _ => self.color[2],
        }
    }
}

impl Drop for Placeholders {
    fn drop(&mut self) {
        for v in self.color.into_iter().chain(self.depth).chain(self.soft) {
            unsafe { self.gpu.device.destroy_image_view(v, None) };
        }
    }
}

/// Storage accesses use linear bytes. Sampled and attachment views retain
/// the format the title requested.
pub(crate) fn linear_uav_format(dxgi: u32) -> u32 {
    match dxgi {
        29 => 28,
        91 => 87,
        93 => 88,
        _ => dxgi,
    }
}

pub(crate) struct Image {
    pub(crate) gpu: Arc<Gpu>,
    pub(crate) image: vk::Image,
    pub(crate) format: vk::Format,
    pub(crate) extent: vk::Extent2D,
    pub(crate) depth: u32,
    pub(crate) kind: vk::ImageType,
    pub(crate) samples: vk::SampleCountFlags,
    pub(crate) aspect: vk::ImageAspectFlags,
    pub(crate) levels: u32,
    pub(crate) layers: u32,
    pub(crate) usage: vk::ImageUsageFlags,
    pub(crate) alias_mutable: bool,
    storage_planes: [std::sync::Mutex<Option<Arc<Image>>>; 2],
    memory: Option<ImageMemory>,
    /// Attachment views of a depth image that is written by drawing.
    write_views: std::sync::Mutex<Vec<((u32, u32, u32), vk::ImageView)>>,
    /// Sampled / storage 2D-array views used by direct depth-UAV copies (`DEPTH_UAV_DIRECT`).
    copy_views: std::sync::Mutex<Vec<((u32, vk::Format, vk::ImageAspectFlags, vk::ImageUsageFlags), vk::ImageView)>>,
    state: AtomicU8,
    /// Core 2: the submission that holds this image's first transition, zero
    /// until one does.
    birth: Option<Arc<AtomicU64>>,
    /// Nobody uses it for now, see [`crate::gpu::Resting`].
    rests: std::sync::atomic::AtomicBool,
}

/// First transitions of title images, owned by the submit thread of core 2.
///
/// A new image is UNDEFINED until some command moves it out of that layout,
/// and which recorded command that is depends on the order batches reach the
/// queue. Recorders cannot know the order, so they no longer decide: a title
/// image is listed here when it is made and counts as defined from then on,
/// and the next submission starts with the transition (and the zero clear a
/// target gets). Nothing that names the image can be submitted before that.
#[derive(Default)]
pub(crate) struct Births {
    open: std::sync::atomic::AtomicBool,
    state: std::sync::Mutex<BirthState>,
}

#[derive(Default)]
struct BirthState {
    waiting: Vec<Newborn>,
    /// Images dropped while the submission with their first transition is
    /// still on the GPU.
    graves: Vec<Grave>,
    retired: u64,
}

struct Newborn {
    birth: Arc<AtomicU64>,
    image: vk::Image,
    range: vk::ImageSubresourceRange,
    clear: bool,
    /// Set if the clear is drawn.
    levels: Vec<crate::depth_write::Level>,
}

struct Grave {
    seq: u64,
    image: vk::Image,
    memory: Option<ImageMemory>,
    views: Vec<vk::ImageView>,
}

/// The most images that began in one submission.
pub(crate) static BORN_AT_ONCE: AtomicU64 = AtomicU64::new(0);

/// Barriers in one call. Runs core2-99 and 100 crashed in the driver, writing
/// to address 0 under the call with those of all new images, after the title
/// had sent nothing for a while and thousands were made ahead meanwhile. So did
/// 152: it copies them, 72 bytes each, to a stack of its own that ends (at 256
/// KiB, it seems), and does not look whether it got the room. 152 had 4,266 of
/// them, 151 came through with 3,520.
/// With `BIRTHS_SPLIT` 256, else all of them.
fn barriers_at_once() -> usize {
    if crate::live::on(crate::live::Id::BirthsSplit) { 256 } else { usize::MAX }
}

impl Births {
    /// From now on title images of this device are born through the list.
    pub(crate) fn open(&self) {
        self.open.store(true, Ordering::Release);
    }

    pub(crate) fn is_open(&self) -> bool {
        self.open.load(Ordering::Acquire)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, BirthState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn any(&self) -> bool {
        !self.lock().waiting.is_empty()
    }

    /// Records the first transition of every waiting image into `cmd`, the
    /// first command buffer of submission `seq`. Returns how many there were.
    ///
    /// SAFETY: `cmd` is open outside a render pass and is submitted, as `seq`,
    /// before any command that uses one of these images.
    pub(crate) unsafe fn record(&self, device: &ash::Device, cmd: vk::CommandBuffer, seq: u64) -> usize {
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        let born = {
            let mut state = self.lock();
            for newborn in &state.waiting {
                newborn.birth.store(seq, Ordering::Release);
            }
            std::mem::take(&mut state.waiting)
        };
        if born.is_empty() {
            return 0;
        }
        let barriers: Vec<_> = born
            .iter()
            .map(|newborn| {
                let (stage, access) = if newborn.clear {
                    (S::CLEAR, A::TRANSFER_WRITE)
                } else {
                    (S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE)
                };
                vk::ImageMemoryBarrier2::default()
                    .image(newborn.image)
                    .subresource_range(newborn.range)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_stage_mask(stage)
                    .dst_access_mask(access)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::GENERAL)
            })
            .collect();
        BORN_AT_ONCE.fetch_max(barriers.len() as u64, Ordering::Relaxed);
        unsafe {
            for barriers in barriers.chunks(barriers_at_once()) {
                device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(barriers));
            }
            let mut cleared = false;
            for newborn in born.iter().filter(|newborn| newborn.clear) {
                cleared = true;
                if newborn.range.aspect_mask.contains(vk::ImageAspectFlags::COLOR) {
                    device.cmd_clear_color_image(cmd, newborn.image, vk::ImageLayout::GENERAL,
                        &vk::ClearColorValue { float32: [0.0; 4] }, &[newborn.range]);
                } else if !newborn.levels.is_empty() {
                    crate::depth_write::clear(device, cmd, &newborn.levels, newborn.range.aspect_mask,
                        vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 });
                } else {
                    device.cmd_clear_depth_stencil_image(cmd, newborn.image, vk::ImageLayout::GENERAL,
                        &vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 }, &[newborn.range]);
                }
            }
            if cleared {
                let done = [vk::MemoryBarrier2::default()
                    .src_stage_mask(S::CLEAR)
                    .src_access_mask(A::TRANSFER_WRITE)
                    .dst_stage_mask(S::ALL_COMMANDS)
                    .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)];
                device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&done));
            }
        }
        born.len()
    }

    /// Submission `seq` and all before it have finished on the GPU.
    pub(crate) fn retired(&self, gpu: &Gpu, seq: u64) {
        let done: Vec<Grave> = {
            let mut state = self.lock();
            state.retired = state.retired.max(seq);
            if state.graves.is_empty() {
                return;
            }
            let retired = state.retired;
            let (done, waiting) = std::mem::take(&mut state.graves).into_iter().partition(|grave| grave.seq <= retired);
            state.graves = waiting;
            done
        };
        for grave in done {
            unsafe {
                for view in grave.views {
                    gpu.device.destroy_image_view(view, None);
                }
                gpu.device.destroy_image(grave.image, None);
            }
            if let Some(memory) = grave.memory {
                unsafe { memory.release(gpu) };
            }
        }
    }
}

pub(crate) fn format(dxgi: u32) -> Option<(vk::Format, vk::ImageAspectFlags)> {
    use vk::{Format as F, ImageAspectFlags as A};
    let found = match dxgi {
        1 | 2 => F::R32G32B32A32_SFLOAT,
        3 => F::R32G32B32A32_UINT,
        4 => F::R32G32B32A32_SINT,
        5 | 6 => F::R32G32B32_SFLOAT,
        7 => F::R32G32B32_UINT,
        8 => F::R32G32B32_SINT,
        9 | 10 => F::R16G16B16A16_SFLOAT,
        11 => F::R16G16B16A16_UNORM,
        12 => F::R16G16B16A16_UINT,
        13 => F::R16G16B16A16_SNORM,
        14 => F::R16G16B16A16_SINT,
        15 | 16 => F::R32G32_SFLOAT,
        17 => F::R32G32_UINT,
        18 => F::R32G32_SINT,
        19 | 20 => return Some((F::D32_SFLOAT_S8_UINT, A::DEPTH | A::STENCIL)),
        23 | 24 => F::A2B10G10R10_UNORM_PACK32,
        25 => F::A2B10G10R10_UINT_PACK32,
        26 => F::B10G11R11_UFLOAT_PACK32,
        27 | 28 => F::R8G8B8A8_UNORM,
        29 => F::R8G8B8A8_SRGB,
        30 => F::R8G8B8A8_UINT,
        31 => F::R8G8B8A8_SNORM,
        32 => F::R8G8B8A8_SINT,
        33 | 34 => F::R16G16_SFLOAT,
        35 => F::R16G16_UNORM,
        36 => F::R16G16_UINT,
        37 => F::R16G16_SNORM,
        38 => F::R16G16_SINT,
        40 => return Some((F::D32_SFLOAT, A::DEPTH)),
        39 | 41 => F::R32_SFLOAT,
        42 => F::R32_UINT,
        43 => F::R32_SINT,
        44 | 45 => return Some((F::D32_SFLOAT_S8_UINT, A::DEPTH | A::STENCIL)),
        118 => return Some((F::D16_UNORM_S8_UINT, A::DEPTH | A::STENCIL)),
        48 | 49 => F::R8G8_UNORM,
        50 => F::R8G8_UINT,
        51 => F::R8G8_SNORM,
        52 => F::R8G8_SINT,
        53 | 54 => F::R16_SFLOAT,
        55 => return Some((F::D16_UNORM, A::DEPTH)),
        56 => F::R16_UNORM,
        57 => F::R16_UINT,
        58 => F::R16_SNORM,
        59 => F::R16_SINT,
        60 | 61 => F::R8_UNORM,
        62 => F::R8_UINT,
        63 => F::R8_SNORM,
        64 => F::R8_SINT,
        // A8_UNORM: same bytes as R8; views that sample it still need an
        // alpha swizzle (pending).
        65 => F::R8_UNORM,
        85 => F::R5G6B5_UNORM_PACK16,
        86 => F::A1R5G5B5_UNORM_PACK16,
        // B4G4R4A4 (2560x1440 at boot): same bit order as A4R4G4B4_PACK16.
        115 => F::A4R4G4B4_UNORM_PACK16,
        88 | 92 => F::B8G8R8A8_UNORM,
        93 => F::B8G8R8A8_SRGB,
        67 => F::E5B9G9R9_UFLOAT_PACK32,
        70 | 71 => F::BC1_RGBA_UNORM_BLOCK,
        72 => F::BC1_RGBA_SRGB_BLOCK,
        73 | 74 => F::BC2_UNORM_BLOCK,
        75 => F::BC2_SRGB_BLOCK,
        76 | 77 => F::BC3_UNORM_BLOCK,
        78 => F::BC3_SRGB_BLOCK,
        79 | 80 => F::BC4_UNORM_BLOCK,
        81 => F::BC4_SNORM_BLOCK,
        82 | 83 => F::BC5_UNORM_BLOCK,
        84 => F::BC5_SNORM_BLOCK,
        87 | 90 => F::B8G8R8A8_UNORM,
        91 => F::B8G8R8A8_SRGB,
        94 | 95 => F::BC6H_UFLOAT_BLOCK,
        96 => F::BC6H_SFLOAT_BLOCK,
        97 | 98 => F::BC7_UNORM_BLOCK,
        99 => F::BC7_SRGB_BLOCK,
        _ => return None,
    };
    Some((found, A::COLOR))
}

/// Numeric interpretation for RDNA2 `d16` packed 16-bit buffer/image I/O.
/// `0` = float/unorm/snorm (FP16), `1` = unsigned int (U16), `2` = signed int (S16).
pub(crate) fn d16_numeric_kind(dxgi: u32) -> u32 {
    match dxgi {
        3 | 7 | 12 | 17 | 22 | 25 | 30 | 36 | 42 | 47 | 50 | 57 | 62 | 120 => 1,
        4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => 2,
        _ => 0,
    }
}

pub(crate) fn d16_numeric_kind_vk(fmt: vk::Format, aspect: vk::ImageAspectFlags) -> u32 {
    use vk::Format as F;
    if aspect == vk::ImageAspectFlags::STENCIL {
        return 1;
    }
    match fmt {
        F::R32G32B32A32_UINT
        | F::R32G32B32_UINT
        | F::R16G16B16A16_UINT
        | F::R32G32_UINT
        | F::A2B10G10R10_UINT_PACK32
        | F::R8G8B8A8_UINT
        | F::R16G16_UINT
        | F::R32_UINT
        | F::R8G8_UINT
        | F::R16_UINT
        | F::R8_UINT
        | F::R64_UINT => 1,
        F::R32G32B32A32_SINT
        | F::R32G32B32_SINT
        | F::R16G16B16A16_SINT
        | F::R32G32_SINT
        | F::R8G8B8A8_SINT
        | F::R16G16_SINT
        | F::R32_SINT
        | F::R8G8_SINT
        | F::R16_SINT
        | F::R8_SINT => 2,
        _ => 0,
    }
}

fn typeless(dxgi: u32) -> bool {
    matches!(
        dxgi,
        1 | 5
            | 9
            | 15
            | 19
            | 23
            | 27
            | 33
            | 39
            | 44
            | 48
            | 53
            | 60
            | 70
            | 73
            | 76
            | 79
            | 82
            | 90
            | 94
            | 97
    )
}

/// The UNORM and sRGB formats of a typed format with a twin.
fn srgb_twins(dxgi: u32) -> Option<[vk::Format; 2]> {
    use vk::Format as F;
    Some(match dxgi {
        28 | 29 => [F::R8G8B8A8_UNORM, F::R8G8B8A8_SRGB],
        87 | 91 => [F::B8G8R8A8_UNORM, F::B8G8R8A8_SRGB],
        71 | 72 => [F::BC1_RGBA_UNORM_BLOCK, F::BC1_RGBA_SRGB_BLOCK],
        74 | 75 => [F::BC2_UNORM_BLOCK, F::BC2_SRGB_BLOCK],
        77 | 78 => [F::BC3_UNORM_BLOCK, F::BC3_SRGB_BLOCK],
        98 | 99 => [F::BC7_UNORM_BLOCK, F::BC7_SRGB_BLOCK],
        _ => return None,
    })
}

pub(crate) fn view_format(
    image: &Image,
    backing: u32,
    view: u32,
    plane: u32,
) -> Option<(vk::Format, vk::ImageAspectFlags)> {
    view_format_meta(&image.meta(), backing, view, plane)
}

/// Uncompressed color texel size in bytes (None for compressed or unknown).
pub(crate) fn uncompressed_texel_bytes(dxgi: u32) -> Option<u32> {
    Some(match dxgi {
        1..=4 => 16,
        5..=8 => 12,
        9..=18 => 8,
        23..=43 | 67 | 87..=93 => 4,
        48..=59 | 85 | 86 | 115 => 2,
        60..=65 => 1,
        _ => return None,
    })
}

/// `OLDWOLF_E5_TARGET=1`: draws into R9G9B9E5 write its bits through an
/// `R32_UINT` view. A card before RDNA 2 cannot draw into the format itself.
/// The title's one pixel program that does so (PS_HairCopy `f79e8a2e`) packs
/// its color in the pipeline for such a target (`picture::e5_pack`).
pub(crate) fn draws_shared_exponent() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("OLDWOLF_E5_TARGET")
            .map_or_else(crate::programs::enabled, |v| v == "1")
    })
}

/// The format a color target of the title's `dxgi` is drawn in.
pub(crate) fn target_format(dxgi: u32) -> Option<vk::Format> {
    if dxgi == 67 && draws_shared_exponent() {
        return Some(vk::Format::R32_UINT);
    }
    format(dxgi).map(|(f, _)| f)
}

/// Whether the driver has a picture of R9G9B9E5 that is drawn into and stored
/// to as its bits, which is what the title wants of FSR.
pub(crate) fn shared_exponent_target(gpu: &Gpu) -> Result<()> {
    use vk::{ImageCreateFlags as C, ImageUsageFlags as U};
    let (kind, aspect) = (vk::ImageType::TYPE_2D, vk::ImageAspectFlags::COLOR);
    let usage = crate::depth_write::transfer_usage(gpu, aspect, kind, 1) | U::SAMPLED | U::COLOR_ATTACHMENT | U::STORAGE;
    // SAFETY: a question about a live physical device.
    unsafe {
        gpu.instance.get_physical_device_image_format_properties(
            gpu.physical, vk::Format::E5B9G9R9_UFLOAT_PACK32, kind, vk::ImageTiling::OPTIMAL, usage,
            C::MUTABLE_FORMAT | C::EXTENDED_USAGE,
        )
    }
    .map(drop)
    .context("the driver has no R9G9B9E5 picture that can be written")
}

/// `OLDWOLF_E5_BY_TARGET=0`: the hair copy writes R9G9B9E5's bits into every
/// target, as it did until build 237. People glow red without FSR.
pub(crate) fn shared_exponent_by_target() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_E5_BY_TARGET").is_none_or(|v| v != "0"))
}

/// The bits of a color in R9G9B9E5.
pub(crate) fn shared_exponent(color: [f32; 3]) -> u32 {
    let c = color.map(|v| if v > 0.0 { v.min(65408.0) } else { 0.0 });
    let top = c[0].max(c[1]).max(c[2]).max(1.0 / 65536.0);
    let mut e = (top.to_bits() >> 23) as i32 - 127 + 16;
    let mut up = 2f32.powi(24 - e);
    if (top * up + 0.5).floor() >= 512.0 {
        up *= 0.5;
        e += 1;
    }
    let m = c.map(|v| (v * up + 0.5) as u32);
    m[0] | m[1] << 9 | m[2] << 18 | (e as u32) << 27
}

/// Whether a writable non-depth color image should carry `MUTABLE_FORMAT |
/// EXTENDED_USAGE` (without a format list) so placed SRVs in another same-bpp
/// color format (notably `R9G9B9E5` over `R32_UINT`) can view it zero-copy.
/// Keeps AMD's DCC intact on sRGB-twin render targets (`R8G8B8A8`, `B8G8R8A8`).
pub(crate) fn alias_mutable_candidate(dxgi: u32, flags: u32) -> bool {
    if dxgi == 67 && flags & 1 != 0 && draws_shared_exponent() {
        return true;
    }
    let depth = (flags & 2) != 0 || matches!(dxgi, 19 | 20 | 40 | 44 | 45 | 55 | 118);
    if depth || uncompressed_texel_bytes(dxgi).is_none() {
        return false;
    }
    let integer_target = matches!(
        dxgi,
        3 | 4 | 12 | 14 | 17 | 18 | 30 | 32 | 36 | 38 | 42 | 43 | 50 | 52 | 57 | 59 | 62 | 64
    );
    ((flags & 4) != 0 && srgb_twins(dxgi).is_none()) || (integer_target && (flags & 7) != 0)
}

/// Whether a placed SRV format `view` can view a backing image of format `backing`.
pub(crate) fn can_alias_view_format(backing: u32, backing_flags: u32, view: u32) -> bool {
    if backing == view || view == 0 {
        return true;
    }
    let Some(b_bytes) = uncompressed_texel_bytes(backing) else {
        return false;
    };
    let Some(v_bytes) = uncompressed_texel_bytes(view) else {
        return false;
    };
    if b_bytes != v_bytes {
        return false;
    }
    if typeless(backing) || alias_mutable_candidate(backing, backing_flags) {
        return true;
    }
    if let (Some(twins), Some((vf, _))) = (srgb_twins(backing), format(view)) {
        return twins.contains(&vf);
    }
    false
}

/// View format resolution for placed SRVs that may alias a writable image of a
/// different same-texel-width color format (e.g., `E5B9G9R9` over `R32_UINT`).
pub(crate) fn alias_view_format_meta(
    image: &ImageMeta,
    backing: u32,
    view: u32,
    plane: u32,
) -> Option<(vk::Format, vk::ImageAspectFlags)> {
    if let Some(found) = view_format_meta(image, backing, view, plane) {
        return Some(found);
    }
    if plane != 0 || image.aspect.contains(vk::ImageAspectFlags::DEPTH) || !image.alias_mutable || view == 0 {
        return None;
    }
    let (fmt, aspect) = format(view)?;
    if aspect.contains(vk::ImageAspectFlags::DEPTH) {
        return None;
    }
    let b_bytes = uncompressed_texel_bytes(backing)?;
    let v_bytes = uncompressed_texel_bytes(view)?;
    (b_bytes == v_bytes).then_some((fmt, aspect))
}

pub(crate) fn view_format_meta(
    image: &ImageMeta,
    backing: u32,
    view: u32,
    plane: u32,
) -> Option<(vk::Format, vk::ImageAspectFlags)> {
    use vk::ImageAspectFlags as A;
    if image.aspect.contains(A::DEPTH) {
        let aspect = match (image.format, view, plane) {
            (vk::Format::D32_SFLOAT_S8_UINT, 21 | 46, 0)
            | (vk::Format::D16_UNORM_S8_UINT, 119, 0)
            | (vk::Format::D32_SFLOAT, 41, 0)
            | (vk::Format::D16_UNORM, 56, 0) => A::DEPTH,
            (vk::Format::D32_SFLOAT_S8_UINT, 22 | 47, 1)
            | (vk::Format::D16_UNORM_S8_UINT, 120, 1) => A::STENCIL,
            (_, 0, 0) => A::DEPTH,
            _ => return None,
        };
        return Some((image.format, aspect));
    }
    if plane != 0 {
        return None;
    }
    if view == 0 {
        return Some((image.format, image.aspect));
    }
    let (format, aspect) = format(view)?;
    let same_family = match backing {
        1 => matches!(view, 1..=4),
        5 => matches!(view, 5..=8),
        9 => matches!(view, 9..=14),
        15 => matches!(view, 15..=18),
        23 => matches!(view, 23..=25),
        27 => matches!(view, 27..=32),
        33 => matches!(view, 33..=38),
        39 => matches!(view, 39 | 41..=43),
        48 => matches!(view, 48..=52),
        53 => matches!(view, 53 | 54 | 56..=59),
        60 => matches!(view, 60..=64),
        70 | 73 | 76 | 79 | 82 | 94 | 97 => (backing..=backing + 2).contains(&view),
        90 => matches!(view, 87 | 90 | 91),
        _ => srgb_twins(backing).is_some_and(|twins| twins.contains(&format)),
    };
    (format == image.format || same_family).then_some((format, aspect))
}

pub(crate) fn world_local_targets() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::copy_backing::enabled()
        && *ON.get_or_init(|| std::env::var_os("OLDWOLF_LOCAL_ATTACHMENTS").is_none_or(|v| v != "0"))
}

pub(crate) fn atomic64_compatible(format: vk::Format) -> bool {
    matches!(format, vk::Format::R32G32_UINT | vk::Format::R32G32_SINT | vk::Format::R32G32_SFLOAT)
}

impl Image {
    pub(crate) fn new(
        gpu: &Arc<Gpu>,
        dxgi: u32,
        kind: vk::ImageType,
        extent: vk::Extent3D,
        levels: u32,
        layers: u32,
        flags: u32,
    ) -> Result<Self> {
        Self::with_samples(gpu, dxgi, kind, extent, levels, layers, flags, 1)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn with_samples(
        gpu: &Arc<Gpu>,
        dxgi: u32,
        kind: vk::ImageType,
        extent: vk::Extent3D,
        levels: u32,
        layers: u32,
        flags: u32,
        sample_count: u32,
    ) -> Result<Self> {
        use vk::{ImageAspectFlags as A, ImageUsageFlags as U};
        let (format, aspect) = match (dxgi, flags & 2 != 0) {
            (39, true) => (vk::Format::D32_SFLOAT, A::DEPTH),
            (53, true) => (vk::Format::D16_UNORM, A::DEPTH),
            _ => format(dxgi).with_context(|| format!("unsupported DXGI format {dxgi}"))?,
        };
        if format == vk::Format::E5B9G9R9_UFLOAT_PACK32
            && crate::direct::log_addr_alias()
        {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
                let bt = std::backtrace::Backtrace::force_capture().to_string();
                let frames: Vec<&str> = bt
                    .lines()
                    .filter(|l| l.contains("oldwolf::") && !l.contains("backtrace"))
                    .take(10)
                    .map(|l| l.trim())
                    .collect();
                eprintln!(
                    "oldwolf e5 image | dxgi={dxgi} {}x{}x{} levels={levels} layers={layers} flags={flags:#x} at={}",
                    extent.width, extent.height, extent.depth, frames.join(" <- ")
                );
            }
        }
        let device = &gpu.device;
        let mut usage = crate::depth_write::transfer_usage(gpu, aspect, kind, sample_count);
        let depth = aspect.contains(A::DEPTH);
        ensure!(
            levels > 0 && layers > 0 && ((flags & 2) != 0) == depth,
            "image attachment flags do not match DXGI format {dxgi}"
        );
        if flags & 8 == 0 {
            usage |= U::SAMPLED;
        }
        if flags & 1 != 0 {
            usage |= U::COLOR_ATTACHMENT;
        }
        if flags & 2 != 0 {
            usage |= U::DEPTH_STENCIL_ATTACHMENT;
        }
        if flags & 4 != 0 && !depth {
            usage |= U::STORAGE;
        }
        let mut create_flags = vk::ImageCreateFlags::empty();
        if (typeless(dxgi) && !depth)
            || gpu.image_atomic64 && usage.contains(U::STORAGE) && atomic64_compatible(format)
        {
            create_flags |=
                vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
        }
        // Typed UNORM/sRGB images the title views as their twin (format 29
        // read as 28 at the intro). The two-entry list keeps AMD's DCC.
        let dcc_disabled = disable_dcc() && !depth;
        let twins = (!typeless(dxgi) && !dcc_disabled)
            .then(|| srgb_twins(dxgi))
            .flatten();
        if twins.is_some() {
            create_flags |=
                vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
        }
        if twins.is_none()
            && !dcc_disabled
            && sample_count == 1
            && alias_mutable_candidate(dxgi, flags)
            && !create_flags.contains(vk::ImageCreateFlags::MUTABLE_FORMAT)
        {
            let probe_flags = create_flags
                | vk::ImageCreateFlags::MUTABLE_FORMAT
                | vk::ImageCreateFlags::EXTENDED_USAGE;
            if unsafe {
                gpu.instance.get_physical_device_image_format_properties(
                    gpu.physical,
                    format,
                    kind,
                    vk::ImageTiling::OPTIMAL,
                    usage,
                    probe_flags,
                )
            }
            .is_ok()
            {
                create_flags = probe_flags;
            }
        }
        let twin_list = twins.unwrap_or_default();
        let mut format_list = vk::ImageFormatListCreateInfo::default().view_formats(&twin_list);
        if kind == vk::ImageType::TYPE_3D && flags & 1 != 0 {
            create_flags |= vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;
        }
        if kind == vk::ImageType::TYPE_2D
            && layers >= 6
            && extent.width == extent.height
            && sample_count == 1
        {
            create_flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }
        if dcc_disabled {
            let mut probe_flags = create_flags
                | vk::ImageCreateFlags::MUTABLE_FORMAT
                | vk::ImageCreateFlags::EXTENDED_USAGE;
            if unsafe {
                gpu.instance.get_physical_device_image_format_properties(
                    gpu.physical,
                    format,
                    kind,
                    vk::ImageTiling::OPTIMAL,
                    usage,
                    probe_flags,
                )
            }
            .is_ok()
            {
                create_flags = probe_flags;
            }
            if usage.contains(U::COLOR_ATTACHMENT) && sample_count == 1 && !usage.contains(U::STORAGE)
            {
                let probe_usage = usage | U::STORAGE;
                probe_flags = create_flags;
                if unsafe {
                    gpu.instance.get_physical_device_image_format_properties(
                        gpu.physical,
                        format,
                        kind,
                        vk::ImageTiling::OPTIMAL,
                        probe_usage,
                        probe_flags,
                    )
                }
                .is_ok()
                {
                    usage = probe_usage;
                }
            }
            static LOGGED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !LOGGED.swap(true, Ordering::Relaxed) {
                eprintln!(
                    "oldwolf image dcc disabled | first={format:?} {extent:?} usage={usage:?} flags={create_flags:?}"
                );
            }
        }
        let samples = vk::SampleCountFlags::from_raw(sample_count);
        let properties = unsafe {
            gpu.instance.get_physical_device_image_format_properties(
                gpu.physical,
                format,
                kind,
                vk::ImageTiling::OPTIMAL,
                usage,
                create_flags,
            )
        }
        .with_context(|| format!("Vulkan image format {format:?} does not support {usage:?}"))?;
        ensure!(
            extent.width != 0
                && extent.height != 0
                && extent.width <= properties.max_extent.width
                && extent.height <= properties.max_extent.height
                && extent.depth != 0
                && extent.depth <= properties.max_extent.depth
                && (kind == vk::ImageType::TYPE_3D || extent.depth == 1)
                && (kind != vk::ImageType::TYPE_3D || layers == 1)
                && sample_count.is_power_of_two()
                && properties.sample_counts.contains(samples)
                && levels <= properties.max_mip_levels
                && levels
                    <= u32::BITS
                        - extent
                            .width
                            .max(extent.height)
                            .max(extent.depth)
                            .leading_zeros()
                && layers <= properties.max_array_layers,
            "image {:?} has an invalid size or subresource count",
            extent
        );
        let mut info = vk::ImageCreateInfo::default();
        if twins.is_some() {
            info = info.push_next(&mut format_list);
        }
        // The driver may keep an image of one family in a form that a queue of
        // another cannot read.
        let families = [gpu.family, gpu.lanes.map_or(gpu.family, |(_, family)| family)];
        if gpu.images_for_lanes {
            info = info.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&families);
        }
        let info = info
            .flags(create_flags)
            .image_type(kind)
            .format(format)
            .extent(extent)
            .mip_levels(levels)
            .array_layers(layers)
            .samples(samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: the extent and format are validated by Vulkan. The resource
        // owns the device and is retired only after the last synchronous submit.
        let image =
            unsafe { device.create_image(&info, None) }.context("create title color image")?;
        let mut resource = Self {
            gpu: gpu.clone(),
            image,
            format,
            extent: vk::Extent2D {
                width: extent.width,
                height: extent.height,
            },
            depth: extent.depth,
            kind,
            samples,
            aspect,
            levels,
            layers,
            usage,
            alias_mutable: create_flags.contains(vk::ImageCreateFlags::MUTABLE_FORMAT)
                && twins.is_none(),
            storage_planes: Default::default(),
            memory: None,
            write_views: Default::default(),
            copy_views: Default::default(),
            state: AtomicU8::new(0),
            birth: None,
            rests: Default::default(),
        };
        let mut dedicated = vk::MemoryDedicatedRequirements::default();
        let mut requirements = vk::MemoryRequirements2::default().push_next(&mut dedicated);
        unsafe {
            device.get_image_memory_requirements2(
                &vk::ImageMemoryRequirementsInfo2::default().image(image),
                &mut requirements,
            );
        }
        let requirements = requirements.memory_requirements;
        let types = &gpu.memory.memory_types[..gpu.memory.memory_type_count as usize];
        let allowed = |i: usize, local: bool| {
            requirements.memory_type_bits & (1 << i) != 0
                && types[i].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) == local
        };
        let budgeted = crate::image_memory::budgeted();
        let local = if budgeted {
            (0..types.len()).filter(|&i| allowed(i, true)).max_by_key(|&i| (
                gpu.memory.memory_heaps[types[i].heap_index as usize].size,
                !types[i].property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE),
            ))
        } else {
            (0..types.len()).find(|&i| allowed(i, true))
        }.context("no device-local memory type for title color image")?;
        let host = (0..types.len()).find(|&i| allowed(i, false));
        // Over budget, sampled-only images go to system memory (what WDDM
        // demotion did for the D3D12 path); targets keep VRAM and a reserve.
        let target = target_usage(usage);
        let is_attachment = usage.intersects(U::COLOR_ATTACHMENT | U::DEPTH_STENCIL_ATTACHMENT);
        let floor = crate::copy_backing::vram_floor();
        let headroom_active = crate::copy_backing::vram_headroom_active();
        let effective_floor = effective_headroom_floor(is_attachment, headroom_active, floor);
        let has_to_be_alone = dedicated.requires_dedicated_allocation != 0;
        let dedicated = has_to_be_alone
            || target && gpu.resting.is_some() && requirements.size >= RESTS_FROM;
        let pool_has_room = !dedicated
            && requirements.size <= if crate::image_memory::shared_budget() { 64 << 20 } else { 32 << 20 }
            && gpu.image_pool_can_fit(local as u32, requirements.size, requirements.alignment);
        let strict_placement = budgeted && crate::copy_backing::enabled();
        let target_reserve = if is_attachment && headroom_active {
            effective_floor
        } else if crate::copy_backing::residency() {
            crate::copy_backing::image_reserve(target)
        } else if strict_placement && target {
            384 << 20
        } else if budgeted { 768 << 20 } else { TARGET_RESERVE };
        let growth = if strict_placement && !dedicated && requirements.size <= (32 << 20) {
            64 << 20
        } else {
            requirements.size
        };
        let local_room = gpu.heap_room(types[local].heap_index);
        if let Some(room) = local_room {
            crate::copy_backing::observe_local_room(gpu, types[local].heap_index, room);
        }
        let target_pressure = target_pressure_triggered(
            target,
            crate::image_memory::scratch_budget(),
            headroom_active,
            crate::image::budget_image_bytes(true).0,
            requirements.size,
            pool_has_room,
            growth,
            local_room,
            effective_floor,
        );
        let local_only = target && world_local_targets() && !target_pressure;
        let category_pressure = !target && crate::copy_backing::sampled_pressure(requirements.size);
        // While the title has two sets of targets the old one is about to go.
        // What went to system memory now would stay there; on the card Windows
        // moves out what rests.
        let spill = host.is_some()
            && !local_only
            && !(target && crate::title_look::remaking())
            && (!target || strict_placement)
            && spill_on()
            && (category_pressure || (!pool_has_room && local_room
                .is_some_and(|room| room < growth.saturating_add(target_reserve))));
        if spill && !target && !category_pressure && crate::live::on(crate::live::Id::TextureRoom) {
            crate::copy_backing::note_texture_misfit(requirements.size);
        }
        let bind = |memory_type: usize| {
            // SAFETY: a new image of this device, and one that failed to get memory has none.
            unsafe { ImageMemory::bind(gpu, image, memory_type as u32, requirements, dedicated) }.or_else(|error| {
                // Alone it could rest later. With no memory left for that a place
                // between the textures will do: a PC with 16 GB went without targets
                // of 4 MiB while 185 MiB of the blocks were free.
                let hole = into_a_hole(has_to_be_alone, dedicated, crate::copy_backing::allocation_error(&error), || {
                    gpu.image_pool_can_fit(memory_type as u32, requirements.size, requirements.alignment)
                });
                if !hole {
                    return Err(error);
                }
                static HOLES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let n = HOLES.fetch_add(1, Ordering::Relaxed) + 1;
                if n <= 4 || n.is_power_of_two() {
                    eprintln!("oldwolf target between the textures | n={n} bytes={} {format:?} {extent:?} | {error:#}", requirements.size);
                }
                // SAFETY: as above.
                unsafe { ImageMemory::bind(gpu, image, memory_type as u32, requirements, false) }
            })
        };
        let memory = match (spill, host) {
            (true, Some(host)) if budgeted => bind(host).or_else(|host_error| {
                if crate::image_memory::shared_budget() && crate::guest::is_device_lost(&host_error) {
                    return Err(host_error);
                }
                // A failed placement did not bind the image. Keep the title
                // running on compatible VRAM if system-memory placement fails.
                unsafe { ImageMemory::bind_without_floor(gpu, image, local as u32, requirements, dedicated) }
                    .with_context(|| format!("system-memory image placement failed: {host_error:#}"))
            }),
            (true, Some(host)) => bind(host),
            (_, host) => bind(local).or_else(|error| match host {
                Some(host) if (!local_only || headroom_active) && spill_on()
                    && (!crate::image_memory::shared_budget() || !crate::guest::is_device_lost(&error)) => bind(host),
                _ => Err(error),
            }),
        }
        .with_context(|| format!("bind {format:?} image ({extent:?}, {levels} mips, {layers} layers)"))?;
        if !types[memory.memory_type() as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) {
            let live = SPILLED_LIVE_BYTES.fetch_add(memory.bytes(), Ordering::Relaxed) + memory.bytes();
            static SPILLED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let bytes = SPILLED.fetch_add(requirements.size, Ordering::Relaxed) + requirements.size;
            static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = COUNT.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 4 || n.is_power_of_two() {
                eprintln!("oldwolf image in system memory | n={n} total_mib={} live_mib={} last={format:?} {extent:?} usage={usage:?}", bytes >> 20, live >> 20);
            }
        }
        if crate::copy_backing::enabled() {
            let host = !types[memory.memory_type() as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
            COPIED_IMAGES[usize::from(host)][0].fetch_add(1, Ordering::Relaxed);
            COPIED_IMAGES[usize::from(host)][1].fetch_add(memory.bytes(), Ordering::Relaxed);
            if crate::image_memory::shared_budget() {
                IMAGE_CATEGORIES[usize::from(target)][usize::from(host)].fetch_add(memory.bytes(), Ordering::Relaxed);
            }
        }
        if !target {
            let host = !types[memory.memory_type() as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
            TEXTURES_MADE[usize::from(host)].fetch_add(1, Ordering::Relaxed);
            if !host {
                TEXTURE_BYTES_MADE.fetch_add(memory.bytes(), Ordering::Relaxed);
            }
        }
        crate::fault::created(image, 0, memory.bytes(), if types[memory.memory_type() as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) { "image-local" } else { "image-host" });
        memory.note_fault_binding(image);
        resource.memory = Some(memory);
        Ok(resource)
    }

    /// Bytes of device or host memory bound to this image.
    pub(crate) fn allocated_bytes(&self) -> u64 {
        self.memory.as_ref().map_or(0, ImageMemory::bytes)
    }

    /// All UAVs of a depth/stencil plane share one storage image.
    pub(crate) fn storage_plane(&self, index: usize, dxgi: u32) -> Result<Arc<Self>> {
        ensure!(
            self.samples == vk::SampleCountFlags::TYPE_1,
            "multisampled depth storage view"
        );
        let mut plane = self.storage_planes[index]
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if let Some(image) = plane.as_ref() {
            return Ok(image.clone());
        }
        let mut image = Self::new(
            &self.gpu,
            dxgi,
            self.kind,
            vk::Extent3D {
                width: self.extent.width,
                height: self.extent.height,
                depth: self.depth,
            },
            self.levels,
            self.layers,
            4,
        )?;
        image.expect_birth();
        let image = Arc::new(image);
        *plane = Some(image.clone());
        Ok(image)
    }

    /// A title image: under core 2 its first transition belongs to the submit
    /// thread ([`Births`]), and everyone else may take it as defined.
    pub(crate) fn expect_birth(&mut self) {
        if !self.gpu.births.is_open() || self.birth.is_some() {
            return;
        }
        let compressed = (vk::Format::BC1_RGB_UNORM_BLOCK.as_raw()..=vk::Format::BC7_SRGB_BLOCK.as_raw())
            .contains(&self.format.as_raw());
        let birth = Arc::new(AtomicU64::new(0));
        self.gpu.births.lock().waiting.push(Newborn {
            birth: birth.clone(),
            image: self.image,
            range: self.range(self.aspect),
            clear: !compressed && target_usage(self.usage),
            levels: self.write_levels(self.range(self.aspect)).unwrap_or_default(),
        });
        self.birth = Some(birth);
        self.initialize();
    }

    pub(crate) fn meta(&self) -> ImageMeta {
        ImageMeta {
            format: self.format,
            extent: self.extent,
            depth: self.depth,
            kind: self.kind,
            samples: self.samples,
            aspect: self.aspect,
            levels: self.levels,
            layers: self.layers,
            usage: self.usage,
            alias_mutable: self.alias_mutable,
        }
    }

    pub(crate) fn rests(&self) -> bool {
        self.rests.load(Ordering::Relaxed)
    }

    /// Lets it rest, or takes it back into use. `true`: it changed.
    pub(crate) fn set_resting(&self, rests: bool) -> bool {
        if self.rests() == rests {
            return false;
        }
        let (Some(resting), Some(memory)) = (&self.gpu.resting, &self.memory) else { return false };
        let Some(alone) = memory.alone().filter(|_| self.is_device_local()) else { return false };
        if self.rests.swap(rests, Ordering::AcqRel) == rests {
            return false;
        }
        resting.set(alone, memory.bytes(), rests);
        true
    }

    /// Diagnostic only. Do not force creation of a plane.
    pub(crate) fn local_plane_bytes(&self) -> u64 {
        self.storage_planes.iter().map(|slot| {
            let plane = slot.lock().unwrap_or_else(|e| e.into_inner());
            plane.as_ref().filter(|image| image.is_device_local()).map_or(0, |image| image.memory_bytes())
        }).sum()
    }

    /// Already-created depth/stencil UAV storage-plane handles (never allocates).
    pub(crate) fn storage_plane_handles(&self) -> [Option<vk::Image>; 2] {
        [0, 1].map(|i| {
            let plane = self.storage_planes[i].lock().unwrap_or_else(|e| e.into_inner());
            plane.as_ref().map(|image| image.image)
        })
    }

    pub(crate) fn memory_bytes(&self) -> u64 {
        self.memory.as_ref().map_or(0, |m| m.bytes())
    }

    /// The block of the pool it lies in, if it does.
    pub(crate) fn block(&self) -> Option<vk::DeviceMemory> {
        self.memory.as_ref()?.block()
    }

    pub(crate) fn is_device_local(&self) -> bool {
        let Some(m) = self.memory.as_ref() else {
            return true;
        };
        let types = &self.gpu.memory.memory_types[..self.gpu.memory.memory_type_count as usize];
        types
            .get(m.memory_type() as usize)
            .is_some_and(|t| t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL))
    }

    pub(crate) fn range(&self, aspect: vk::ImageAspectFlags) -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange::default()
            .aspect_mask(aspect)
            .level_count(self.levels)
            .layer_count(self.layers)
    }

    /// SAFETY: a depth-stencil image, open command buffer and serialized use.
    pub(crate) unsafe fn clear_depth(
        &self,
        cmd: vk::CommandBuffer,
        value: vk::ClearDepthStencilValue,
        range: vk::ImageSubresourceRange,
        initialized: bool,
    ) {
        unsafe { self.clear_depth_with_barrier(cmd, value, range, initialized, true) };
    }

    /// Like [`Self::clear_depth`], omitting the pre-clear barrier only when the
    /// caller guarantees an immediately preceding full barrier and `GENERAL` layout.
    pub(crate) unsafe fn clear_depth_with_barrier(
        &self,
        cmd: vk::CommandBuffer,
        value: vk::ClearDepthStencilValue,
        range: vk::ImageSubresourceRange,
        initialized: bool,
        needs_barrier: bool,
    ) {
        let device = &self.gpu.device;
        unsafe {
            if needs_barrier || !initialized {
                let barrier = [self.prepare_write(vk::PipelineStageFlags2::CLEAR, initialized)];
                device.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&barrier),
                );
            }
            if !self.usage.contains(vk::ImageUsageFlags::TRANSFER_DST) {
                match self.write_levels(range) {
                    Ok(levels) => crate::depth_write::clear(device, cmd, &levels, range.aspect_mask, value),
                    Err(error) => eprintln!("oldwolf depth clear lost | {error:#}"),
                }
                return;
            }
            device.cmd_clear_depth_stencil_image(
                cmd,
                self.image,
                vk::ImageLayout::GENERAL,
                &value,
                &[range],
            );
        }
    }

    /// The view that draws into these layers of one level of a depth image.
    pub(crate) fn write_view(&self, level: u32, layer: u32, layers: u32) -> Result<vk::ImageView> {
        let mut views = self.write_views.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, view)) = views.iter().find(|(key, _)| *key == (level, layer, layers)) {
            return Ok(*view);
        }
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(self.aspect)
            .base_mip_level(level)
            .level_count(1)
            .base_array_layer(layer)
            .layer_count(layers);
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT);
        let info = vk::ImageViewCreateInfo::default()
            .image(self.image)
            .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
            .format(self.format)
            .subresource_range(range)
            .push_next(&mut usage);
        let view = unsafe { self.gpu.device.create_image_view(&info, None) }.context("depth write view")?;
        views.push(((level, layer, layers), view));
        Ok(view)
    }

    /// Cached 2D-array view of one mip level across all layers for direct depth-UAV copies.
    pub(crate) fn copy_view(
        &self,
        level: u32,
        format: vk::Format,
        aspect: vk::ImageAspectFlags,
        usage: vk::ImageUsageFlags,
    ) -> Result<vk::ImageView> {
        let key = (level, format, aspect, usage);
        let mut views = self.copy_views.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, view)) = views.iter().find(|(k, _)| *k == key) {
            return Ok(*view);
        }
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(aspect)
            .base_mip_level(level)
            .level_count(1)
            .base_array_layer(0)
            .layer_count(self.layers);
        let mut usage_ci = vk::ImageViewUsageCreateInfo::default().usage(usage);
        let info = vk::ImageViewCreateInfo::default()
            .image(self.image)
            .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
            .format(format)
            .subresource_range(range)
            .push_next(&mut usage_ci);
        let view = unsafe { self.gpu.device.create_image_view(&info, None) }.context("depth copy view")?;
        views.push((key, view));
        Ok(view)
    }

    /// The levels of `range`, for an image whose clears are drawn.
    fn write_levels(&self, range: vk::ImageSubresourceRange) -> Result<Vec<crate::depth_write::Level>> {
        if self.usage.contains(vk::ImageUsageFlags::TRANSFER_DST) {
            return Ok(Vec::new());
        }
        let left = |count: u32, all: u32, base: u32| if count == u32::MAX { all - base } else { count };
        let layers = left(range.layer_count, self.layers, range.base_array_layer);
        (range.base_mip_level..range.base_mip_level + left(range.level_count, self.levels, range.base_mip_level))
            .map(|level| {
                Ok(crate::depth_write::Level {
                    view: self.write_view(level, range.base_array_layer, layers)?,
                    extent: vk::Extent2D {
                        width: (self.extent.width >> level).max(1),
                        height: (self.extent.height >> level).max(1),
                    },
                    layers,
                })
            })
            .collect()
    }

    pub(crate) fn is_in_general(&self) -> bool {
        self.state.load(Ordering::Acquire) != 0
    }

    pub(crate) fn is_initialized(&self) -> bool {
        self.state.load(Ordering::Acquire) == 2
    }

    pub(crate) fn mark_general(&self) {
        self.state.fetch_max(1, Ordering::Release);
    }

    pub(crate) fn initialize(&self) {
        self.state.store(2, Ordering::Release);
    }

    pub(crate) fn define_new_targets() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("OLDWOLF_CLEAR_FRESH_TARGETS").is_none_or(|v| v != "0"))
    }

    /// Clear a fresh image before its first shader access. Compressed
    /// placed textures are initialized by their guest-memory upload.
    pub(crate) unsafe fn initialize_zero(&self, cmd: vk::CommandBuffer) -> bool {
        if (vk::Format::BC1_RGB_UNORM_BLOCK.as_raw()..=vk::Format::BC7_SRGB_BLOCK.as_raw())
            .contains(&self.format.as_raw())
        {
            return false;
        }
        if self.aspect != vk::ImageAspectFlags::COLOR && crate::direct::needs_main_queue() {
            return false;
        }
        unsafe {
            if self.aspect.contains(vk::ImageAspectFlags::DEPTH) {
                self.clear_depth(
                    cmd,
                    vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 },
                    self.range(self.aspect),
                    false,
                );
            } else {
                self.clear(cmd, [0.0; 4], false);
            }
        }
        true
    }

    /// # Safety
    /// Command buffer and image share the device and no conflicting
    /// accesses can be recorded on another queue.
    pub(crate) unsafe fn clear(&self, cmd: vk::CommandBuffer, color: [f32; 4], initialized: bool) {
        let before = self.prepare_write(vk::PipelineStageFlags2::CLEAR, initialized);
        let device = &self.gpu.device;
        unsafe {
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&[before]),
            );
            device.cmd_clear_color_image(
                cmd,
                self.image,
                vk::ImageLayout::GENERAL,
                &vk::ClearColorValue { float32: color },
                &[self.range(vk::ImageAspectFlags::COLOR)],
            );
        }
    }

    fn prepare_write(
        &self,
        stage: vk::PipelineStageFlags2,
        initialized: bool,
    ) -> vk::ImageMemoryBarrier2<'static> {
        self.barrier(stage, vk::AccessFlags2::TRANSFER_WRITE, initialized)
    }

    pub(crate) fn barrier(
        &self,
        stage: vk::PipelineStageFlags2,
        access: vk::AccessFlags2,
        initialized: bool,
    ) -> vk::ImageMemoryBarrier2<'static> {
        use vk::{AccessFlags2 as Access, PipelineStageFlags2 as Stage};
        let mut barrier = vk::ImageMemoryBarrier2::default()
            .image(self.image)
            .subresource_range(self.range(self.aspect))
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_stage_mask(stage)
            .dst_access_mask(access)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL);
        if initialized {
            barrier = barrier
                .src_stage_mask(Stage::ALL_COMMANDS)
                .src_access_mask(Access::MEMORY_READ | Access::MEMORY_WRITE)
                .old_layout(vk::ImageLayout::GENERAL);
        }
        barrier
    }

    pub(crate) fn require_presentable(&self, destination: vk::Format) -> Result<()> {
        ensure!(
            self.is_initialized()
                && self.kind == vk::ImageType::TYPE_2D
                && self.levels == 1
                && self.layers == 1
                && self.aspect == vk::ImageAspectFlags::COLOR,
            "PresentX source has no completed GPU rendering"
        );
        let properties = |format| unsafe { self.gpu.instance.get_physical_device_format_properties(self.gpu.physical, format) }.optimal_tiling_features;
        ensure!(
            properties(self.format).contains(vk::FormatFeatureFlags::BLIT_SRC)
                && properties(destination).contains(vk::FormatFeatureFlags::BLIT_DST),
            "driver cannot blit the title format {:?} to {:?}",
            self.format,
            destination
        );
        Ok(())
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        crate::fault::destroyed(self.image);
        self.set_resting(false);
        let spilled_bytes = (!self.is_device_local()).then(|| self.memory_bytes()).unwrap_or(0);
        // The first transition may still be waiting, or be on the GPU with
        // nothing else to keep the image alive.
        let mut grave = None;
        if let Some(birth) = self.birth.take() {
            let mut state = self.gpu.births.lock();
            match birth.load(Ordering::Acquire) {
                0 => state.waiting.retain(|newborn| !Arc::ptr_eq(&newborn.birth, &birth)),
                seq if seq > state.retired => grave = Some(seq),
                _ => {}
            }
        }
        let mut views: Vec<_> = std::mem::take(self.write_views.get_mut().unwrap_or_else(|e| e.into_inner()))
            .into_iter()
            .map(|(_, view)| view)
            .chain(
                std::mem::take(self.copy_views.get_mut().unwrap_or_else(|e| e.into_inner()))
                    .into_iter()
                    .map(|(_, view)| view),
            )
            .collect();
        unsafe {
            if grave.is_none() {
                for view in views.drain(..) {
                    self.gpu.device.destroy_image_view(view, None);
                }
                self.gpu.device.destroy_image(self.image, None);
            }
            if let Some(memory) = self.memory.take() {
                if crate::copy_backing::enabled() {
                    let group = &COPIED_IMAGES[usize::from(spilled_bytes != 0)];
                    group[0].fetch_sub(1, Ordering::Relaxed);
                    group[1].fetch_sub(memory.bytes(), Ordering::Relaxed);
                    if crate::image_memory::shared_budget() {
                        IMAGE_CATEGORIES[usize::from(target_usage(self.usage))][usize::from(spilled_bytes != 0)]
                            .fetch_sub(memory.bytes(), Ordering::Relaxed);
                    }
                }
                match grave {
                    Some(seq) => self.gpu.births.lock().graves.push(Grave { seq, image: self.image, memory: Some(memory), views }),
                    None => memory.release(&self.gpu),
                }
            } else if let Some(seq) = grave {
                self.gpu.births.lock().graves.push(Grave { seq, image: self.image, memory: None, views });
            }
        }
        if spilled_bytes != 0 {
            SPILLED_LIVE_BYTES.fetch_sub(spilled_bytes, Ordering::Relaxed);
        }
    }
}

/// Color and depth attachments (e.g. 2560x1440 HDR targets blended 180+
/// times/frame) suffer 10-100x slowdowns if spilled over PCIe. Give attachments
/// priority down to half the headroom floor (bounded below by `VRAM_FLOOR`).
fn effective_headroom_floor(is_attachment: bool, headroom_active: bool, floor: u64) -> u64 {
    if is_attachment && headroom_active {
        (floor / 2).max(crate::copy_backing::VRAM_FLOOR)
    } else {
        floor
    }
}

/// Whether an image that got no memory of its own goes into a hole of the pool:
/// only if it was to be alone by our own wish.
fn into_a_hole(has_to_be_alone: bool, alone: bool, no_memory: bool, fits: impl FnOnce() -> bool) -> bool {
    alone && !has_to_be_alone && no_memory && fits()
}

#[test]
fn only_an_image_that_was_alone_by_our_wish_goes_into_a_hole() {
    assert!(into_a_hole(false, true, true, || true));
    assert!(!into_a_hole(false, true, true, || false), "no hole is large enough");
    assert!(!into_a_hole(true, true, true, || panic!("the driver wants it alone")));
    assert!(!into_a_hole(false, false, true, || panic!("the pool was asked already")));
    assert!(!into_a_hole(false, true, false, || panic!("not for want of memory")));
}

#[allow(clippy::too_many_arguments)]
fn target_pressure_triggered(
    target: bool,
    scratch_budget: bool,
    headroom_active: bool,
    target_bytes: u64,
    req_size: u64,
    pool_has_room: bool,
    growth: u64,
    room: Option<u64>,
    floor: u64,
) -> bool {
    if !target || !scratch_budget {
        return false;
    }
    if headroom_active && pool_has_room {
        return false;
    }
    let over_policy = headroom_active
        || target_bytes.saturating_add(req_size) > crate::copy_backing::TARGET_BUDGET;
    let needed = if headroom_active && !pool_has_room { growth } else { req_size };
    over_policy && room.is_some_and(|r| !crate::copy_backing::headroom_floor_allows(r, needed, floor))
}

#[cfg(test)]
mod vram_headroom_tests {
    use super::*;

    #[test]
    fn target_pressure_uses_growth_when_pool_cannot_fit_and_reuses_free_pool_holes() {
        let floor = 1024 << 20;
        let req = 4 << 20;
        let growth = 64 << 20;
        // In the [floor + req, floor + growth) band with no free pool hole,
        // target_pressure must trigger so the image spills instead of taking a dedicated VRAM block.
        assert!(target_pressure_triggered(
            true, true, true, 0, req, false, growth, Some(floor + req + (8 << 20)), floor
        ));
        // When an existing VRAM pool hole fits the target, no new VRAM block is allocated.
        assert!(!target_pressure_triggered(
            true, true, true, 0, req, true, growth, Some(floor - (128 << 20)), floor
        ));
        // Above floor + growth, local placement stays allowed.
        assert!(!target_pressure_triggered(
            true, true, true, 0, req, false, growth, Some(floor + growth), floor
        ));
        // Without headroom active, behavior matches the original req_size + TARGET_BUDGET rule.
        assert!(!target_pressure_triggered(
            true, true, false, 0, req, false, growth, Some(floor - 1), floor
        ));
    }

    #[test]
    fn attachments_keep_vram_priority_down_to_half_headroom_floor() {
        let floor = 1024 << 20;
        let att_floor = effective_headroom_floor(true, true, floor);
        let uav_floor = effective_headroom_floor(false, true, floor);
        assert_eq!(att_floor, 512 << 20);
        assert_eq!(uav_floor, floor);
        // Never drop below VRAM_FLOOR even if headroom floor is small.
        assert_eq!(
            effective_headroom_floor(true, true, 512 << 20),
            crate::copy_backing::VRAM_FLOOR
        );
        // With 768 MiB free, a 64 MiB attachment stays in VRAM while a 64 MiB UAV spills.
        let room = 768 << 20;
        let req = 64 << 20;
        assert!(!target_pressure_triggered(
            true, true, true, 0, req, false, req, Some(room), att_floor
        ));
        assert!(target_pressure_triggered(
            true, true, true, 0, req, false, req, Some(room), uav_floor
        ));
    }
}
