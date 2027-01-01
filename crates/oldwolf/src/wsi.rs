pub(crate) mod frame_capture;
#[cfg(test)]
mod frame_pace;
#[cfg(test)]
mod window_binds;

use std::{
    sync::{Arc, OnceLock},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, ensure};
use ash::vk;
use windows_sys::Win32::{
    Foundation::{HWND, RECT},
    UI::WindowsAndMessaging::{GWLP_HINSTANCE, GetClientRect, GetWindowLongPtrW},
};

use crate::{gpu::Gpu, metrics::QueueTimes};

const PRESENT_DRAW_VS: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_present_draw.vs.spv"));
const PRESENT_DRAW_PS: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_present_draw.ps.spv"));
const LOOK_PS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_look.ps.spv"));

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PresentPath {
    Blit,
    Draw,
}

impl PresentPath {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Blit => "blit",
            Self::Draw => "draw",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PresentFilter {
    Nearest,
    Linear,
}

impl PresentFilter {
    fn vk(self) -> vk::Filter {
        match self {
            Self::Nearest => vk::Filter::NEAREST,
            Self::Linear => vk::Filter::LINEAR,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Nearest => "NEAREST",
            Self::Linear => "LINEAR",
        }
    }
}

fn parse_present_path(value: Option<&str>) -> PresentPath {
    match value.map(str::trim) {
        Some(v) if v.eq_ignore_ascii_case("draw") || v.eq_ignore_ascii_case("shader") => {
            PresentPath::Draw
        }
        _ => PresentPath::Blit,
    }
}

fn parse_present_filter(value: Option<&str>) -> PresentFilter {
    match value.map(str::trim) {
        Some(v) if v.eq_ignore_ascii_case("nearest") => PresentFilter::Nearest,
        _ => PresentFilter::Linear,
    }
}

fn configured_present_path() -> PresentPath {
    static PATH: OnceLock<PresentPath> = OnceLock::new();
    *PATH.get_or_init(|| {
        let raw = std::env::var("OLDWOLF_PRESENT_PATH").ok();
        let path = parse_present_path(raw.as_deref());
        if path != PresentPath::Blit {
            eprintln!("oldwolf present path | mode={}", path.label());
        }
        path
    })
}

fn configured_present_filter() -> PresentFilter {
    static FILTER: OnceLock<PresentFilter> = OnceLock::new();
    *FILTER.get_or_init(|| {
        let raw = std::env::var("OLDWOLF_PRESENT_FILTER").ok();
        parse_present_filter(raw.as_deref())
    })
}

fn source_supports_present_draw(gpu: &Gpu, source: &crate::image::Image, filter: PresentFilter) -> (bool, PresentFilter) {
    if !source.usage.contains(vk::ImageUsageFlags::SAMPLED) {
        return (false, PresentFilter::Nearest);
    }
    let features = unsafe {
        gpu.instance
            .get_physical_device_format_properties(gpu.physical, source.format)
    }
    .optimal_tiling_features;
    if !features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE) {
        return (false, PresentFilter::Nearest);
    }
    let effective_filter = if filter == PresentFilter::Linear
        && features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR)
    {
        PresentFilter::Linear
    } else {
        PresentFilter::Nearest
    };
    (true, effective_filter)
}

fn source_supports_linear_blit(gpu: &Gpu, source: &crate::image::Image) -> bool {
    let features = unsafe {
        gpu.instance
            .get_physical_device_format_properties(gpu.physical, source.format)
    }
    .optimal_tiling_features;
    features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR)
}

/// What a [`PresentDraw`] does with its picture.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Paint {
    /// As it is.
    Copy,
    /// Over what the target holds, colour already times alpha.
    Over,
    /// As `look.rs` says.
    Look,
}

/// Self-contained Vulkan 1.3 dynamic-rendering fullscreen triangle sampler for
/// opt-in `OLDWOLF_PRESENT_PATH=draw`, avoiding `vkCmdBlitImage` on Polaris.
struct PresentDraw {
    gpu: Arc<Gpu>,
    format: vk::Format,
    filter: PresentFilter,
    descriptor_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set: vk::DescriptorSet,
    sampler: vk::Sampler,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl PresentDraw {
    fn new(gpu: Arc<Gpu>, format: vk::Format, filter: PresentFilter, paint: Paint) -> Result<Self> {
        let vert = ash::util::read_spv(&mut std::io::Cursor::new(PRESENT_DRAW_VS))
            .context("read present draw vertex SPIR-V")?;
        let frag = ash::util::read_spv(&mut std::io::Cursor::new(if paint == Paint::Look { LOOK_PS } else { PRESENT_DRAW_PS }))
            .context("read present draw fragment SPIR-V")?;
        let mut out = Self {
            gpu,
            format,
            filter,
            descriptor_layout: vk::DescriptorSetLayout::null(),
            descriptor_pool: vk::DescriptorPool::null(),
            descriptor_set: vk::DescriptorSet::null(),
            sampler: vk::Sampler::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
        };
        let device = &out.gpu.device;
        unsafe {
            let bindings = [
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
            out.descriptor_layout = device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            let pool_sizes = [
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(1),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::SAMPLER)
                    .descriptor_count(1),
            ];
            out.descriptor_pool = device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&pool_sizes),
                None,
            )?;
            let set_layouts = [out.descriptor_layout];
            out.descriptor_set = device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(out.descriptor_pool)
                    .set_layouts(&set_layouts),
            )?[0];
            let vk_filter = filter.vk();
            out.sampler = device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk_filter)
                    .min_filter(vk_filter)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .min_lod(0.0)
                    .max_lod(0.0),
                None,
            )?;
            let constants = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::FRAGMENT).size(crate::look::SIZE)];
            out.pipeline_layout = device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts).push_constant_ranges(&constants),
                None,
            )?;
            let vertex_module = device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vert), None)?;
            let fragment_module = match device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&frag), None)
            {
                Ok(m) => m,
                Err(error) => {
                    device.destroy_shader_module(vertex_module, None);
                    return Err(error).context("create present draw fragment shader");
                }
            };
            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(vertex_module)
                    .name(c"vs_main"),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(fragment_module)
                    .name(c"ps_main"),
            ];
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
            let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport_state = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let raster = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .line_width(1.0);
            let samples = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let color = [vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(paint == Paint::Over)
                .src_color_blend_factor(vk::BlendFactor::ONE)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .src_alpha_blend_factor(vk::BlendFactor::ZERO)
                .dst_alpha_blend_factor(vk::BlendFactor::ONE)
                .color_write_mask(vk::ColorComponentFlags::RGBA)];
            let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&color);
            let dynamic = vk::PipelineDynamicStateCreateInfo::default()
                .dynamic_states(&[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR]);
            let formats = [format];
            let mut rendering =
                vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
            let info = vk::GraphicsPipelineCreateInfo::default()
                .layout(out.pipeline_layout)
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_assembly)
                .viewport_state(&viewport_state)
                .rasterization_state(&raster)
                .multisample_state(&samples)
                .color_blend_state(&blend)
                .dynamic_state(&dynamic)
                .push_next(&mut rendering);
            let compiled =
                device.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None);
            device.destroy_shader_module(vertex_module, None);
            device.destroy_shader_module(fragment_module, None);
            match compiled {
                Ok(pipelines) => out.pipeline = pipelines[0],
                Err((pipelines, error)) => {
                    for pipeline in pipelines {
                        device.destroy_pipeline(pipeline, None);
                    }
                    return Err(error).context("create Oldwolf present draw pipeline");
                }
            }
            let sampler_info = [vk::DescriptorImageInfo::default().sampler(out.sampler)];
            let sampler_write = [vk::WriteDescriptorSet::default()
                .dst_set(out.descriptor_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(&sampler_info)];
            device.update_descriptor_sets(&sampler_write, &[]);
        }
        Ok(out)
    }

    /// Bind `source_view` (in `layout`) to binding 0.
    /// SAFETY: no GPU submission referencing `self.descriptor_set` is in flight.
    unsafe fn bind_source(&self, source_view: vk::ImageView, layout: vk::ImageLayout) {
        let image_info = [vk::DescriptorImageInfo::default()
            .image_view(source_view)
            .image_layout(layout)];
        let write = [vk::WriteDescriptorSet::default()
            .dst_set(self.descriptor_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(&image_info)];
        unsafe {
            self.gpu.device.update_descriptor_sets(&write, &[]);
        }
    }

    /// Record fullscreen triangle draw into `dst_view` (`COLOR_ATTACHMENT_OPTIMAL`).
    /// SAFETY: `cmd` is open, `dst_view` matches `self.format` and `extent`, and the bound
    /// source image is in `SHADER_READ_ONLY_OPTIMAL`.
    unsafe fn record_draw(
        &self,
        cmd: vk::CommandBuffer,
        dst_view: vk::ImageView,
        extent: vk::Extent2D,
        load_op: vk::AttachmentLoadOp,
        look: Option<&crate::look::Values>,
    ) {
        let rect = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent,
        };
        let color = [vk::RenderingAttachmentInfo::default()
            .image_view(dst_view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(load_op)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 1.0],
                },
            })];
        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: extent.width as f32,
            height: extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let device = &self.gpu.device;
        unsafe {
            device.cmd_begin_rendering(
                cmd,
                &vk::RenderingInfo::default()
                    .render_area(rect)
                    .layer_count(1)
                    .color_attachments(&color),
            );
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            device.cmd_set_viewport(cmd, 0, &[viewport]);
            device.cmd_set_scissor(cmd, 0, &[rect]);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline_layout,
                0,
                &[self.descriptor_set],
                &[],
            );
            if let Some(look) = look {
                // SAFETY: plain floats of exactly this size.
                let bytes = std::slice::from_raw_parts(std::ptr::from_ref(look).cast::<u8>(), crate::look::SIZE as usize);
                device.cmd_push_constants(cmd, self.pipeline_layout, vk::ShaderStageFlags::FRAGMENT, 0, bytes);
            }
            device.cmd_draw(cmd, 3, 1, 0, 0);
            device.cmd_end_rendering(cmd);
        }
    }
}

impl Drop for PresentDraw {
    fn drop(&mut self) {
        let device = &self.gpu.device;
        unsafe {
            if self.pipeline != vk::Pipeline::null() {
                device.destroy_pipeline(self.pipeline, None);
            }
            if self.pipeline_layout != vk::PipelineLayout::null() {
                device.destroy_pipeline_layout(self.pipeline_layout, None);
            }
            if self.sampler != vk::Sampler::null() {
                device.destroy_sampler(self.sampler, None);
            }
            if self.descriptor_pool != vk::DescriptorPool::null() {
                device.destroy_descriptor_pool(self.descriptor_pool, None);
            }
            if self.descriptor_layout != vk::DescriptorSetLayout::null() {
                device.destroy_descriptor_set_layout(self.descriptor_layout, None);
            }
        }
    }
}

/// The second plane of a frame (the interface on Series S), drawn over the
/// scene, or the scene itself with a look. One per frame slot, so no frame waits
/// for the one before it.
struct Over {
    draw: PresentDraw,
    look: Option<crate::look::Values>,
    /// What the slot's last frame read; kept until its fence is through.
    held: Option<(vk::ImageView, Arc<crate::image::Image>)>,
}

impl Over {
    /// SAFETY: no GPU submission of this slot is in flight.
    unsafe fn release(&mut self) {
        if let Some((view, _)) = self.held.take() {
            unsafe { self.draw.gpu.device.destroy_image_view(view, None) };
        }
    }

    /// SAFETY: as [`Over::release`].
    unsafe fn hold(&mut self, image: &Arc<crate::image::Image>) -> Result<()> {
        unsafe {
            self.release();
            let view = self.draw.gpu.device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(image.format)
                    .subresource_range(color_range()),
                None,
            )
            .context("create second plane view")?;
            self.held = Some((view, image.clone()));
            self.draw.bind_source(view, vk::ImageLayout::GENERAL);
        }
        Ok(())
    }

    /// SAFETY: `cmd` is open and `view` is a colour attachment of `extent`.
    unsafe fn record(&self, cmd: vk::CommandBuffer, view: vk::ImageView, extent: vk::Extent2D) {
        use vk::{AccessFlags2 as Access, PipelineStageFlags2 as Stage};
        let device = &self.draw.gpu.device;
        unsafe {
            crate::copy_backing::barrier(device, cmd, Stage::ALL_COMMANDS, Access::MEMORY_WRITE,
                Stage::FRAGMENT_SHADER, Access::SHADER_SAMPLED_READ);
            let load = if self.look.is_some() { vk::AttachmentLoadOp::DONT_CARE } else { vk::AttachmentLoadOp::LOAD };
            self.draw.record_draw(cmd, view, extent, load, self.look.as_ref());
        }
    }
}

impl Drop for Over {
    fn drop(&mut self) {
        // The Presenter waits for the queue before it goes.
        unsafe { self.release() };
    }
}

fn async_present() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_ASYNC_PRESENT").is_none_or(|v| v != "0"))
}

/// How the last swapchain was made: 0 none yet, 1 in a window, 2 over the whole
/// monitor and shared, 3 over the whole monitor and the driver may have it alone.
static SCREEN: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

pub(crate) fn screen_now() -> &'static str {
    ["none", "window", "shared", "alone"][usize::from(SCREEN.load(std::sync::atomic::Ordering::Relaxed)).min(3)]
}

/// `WINDOW_AT_ONCE`: a picture for a window goes to the desktop when it is ready, and the
/// desktop shows it with its own next one, whole. The driver has nothing to wait for.
/// Over the whole monitor when exclusive, pictures could be torn, so there it stays FIFO.
/// When `PRESENT_READY` is on and the screen is already shared with DWM (`screen_shared`),
/// DWM composites fullscreen whole without tearing too, avoiding FIFO acquire/submit waits.
fn at_once(covers: bool, screen_shared: bool) -> bool {
    let shared_at_once = screen_shared && crate::live::on(crate::live::Id::PresentReady);
    (!covers || shared_at_once) && crate::live::on(crate::live::Id::WindowAtOnce)
}

fn images_wanted() -> u32 {
    crate::live::int(crate::live::Id::SwapchainImages) as u32
}

/// `least` and `most` are the surface's (`most` 0: no limit), `wanted` 0: one
/// more than it needs.
fn images_to_ask(least: u32, most: u32, wanted: u32) -> u32 {
    let ask = if wanted == 0 { least + 1 } else { wanted.max(least) };
    if most == 0 { ask } else { ask.min(most) }
}

struct PresentSlot {
    acquired: vk::Semaphore,
    fence: vk::Fence,
    pool: vk::CommandPool,
    command: vk::CommandBuffer,
    queries: vk::QueryPool,
    pending: bool,
    hud_drew: bool,
    hud_cpu_us: u64,
    index: u32,
    done: vk::Semaphore,
}

impl Default for PresentSlot {
    fn default() -> Self {
        Self {
            acquired: vk::Semaphore::null(),
            fence: vk::Fence::null(),
            pool: vk::CommandPool::null(),
            command: vk::CommandBuffer::null(),
            queries: vk::QueryPool::null(),
            pending: false,
            hud_drew: false,
            hud_cpu_us: 0,
            index: 0,
            done: vk::Semaphore::null(),
        }
    }
}

/// Owns the WSI surface and a 2-frame command ring. Calls
/// are made while holding the renderer's exclusive lock on this VkQueue.
pub(crate) struct Presenter {
    gpu: Arc<Gpu>,
    surface_api: ash::khr::surface::Instance,
    swapchain_api: ash::khr::swapchain::Device,
    surface: vk::SurfaceKHR,
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    views: Vec<vk::ImageView>,
    present_wait: Vec<vk::Semaphore>,
    frames: [PresentSlot; 2],
    frame_cursor: usize,
    pub(crate) format: vk::Format,
    pub(crate) extent: vk::Extent2D,
    pub(crate) totals: QueueTimes,
    pub(crate) acquire_wall: Duration,
    pub(crate) present_wall: Duration,
    pending_fence_wait: Option<Duration>,
    hwnd: usize,
    client_extent: Option<vk::Extent2D>,
    /// `SWAPCHAIN_IMAGES` as it was when the swapchain was made.
    images_wanted: u32,
    /// [`Presenter::shares_screen`] as it was when the swapchain was made.
    screen_shared: bool,
    /// [`at_once`] as it was then.
    at_once: bool,
    sample: Option<crate::memory::Buffer>,
    swapchain_transfer_src: bool,
    present_frame: u64,
    capture: frame_capture::PresentCapture,
    present_draw: Option<PresentDraw>,
    overs: [Option<Over>; 2],
    looks: [Option<Over>; 2],
    shots: [Option<crate::shot::Shot>; 2],
    /// Planes of the coming present that `VALUE_DIAG` asked for.
    pub(crate) planes_taken: Vec<(bool, Arc<crate::image::Image>)>,
    hud: Option<crate::hud::HudRenderer>,
    /// There while `FRAME_GEN` is on.
    frame_gen: Option<crate::frame_gen::FrameGen>,
    /// Last core work timeline value seen at present, used by `PRESENT_READY`
    /// to pace slightly ahead of frame completion without draining CPU-bound frames.
    last_work_end: u64,
}

impl Presenter {
    /// # Safety
    /// The caller keeps hwnd alive until Presenter is dropped and owns
    /// every use of this device queue for Presenter operations.
    pub(crate) unsafe fn new(gpu: Arc<Gpu>, hwnd: HWND) -> Result<Self> {
        ensure!(!hwnd.is_null(), "presentation window has not been created");
        let entry = gpu.entry();
        let surface_api = ash::khr::surface::Instance::new(entry, &gpu.instance);
        let win32 = ash::khr::win32_surface::Instance::new(entry, &gpu.instance);
        let swapchain_api = ash::khr::swapchain::Device::new(&gpu.instance, &gpu.device);
        let module = unsafe { GetWindowLongPtrW(hwnd, GWLP_HINSTANCE) };
        let info = vk::Win32SurfaceCreateInfoKHR::default()
            .hwnd(hwnd as isize)
            .hinstance(module);
        let surface = unsafe { win32.create_win32_surface(&info, None) }
            .context("create title HWND surface")?;
        let mut out = Self {
            gpu,
            surface_api,
            swapchain_api,
            surface,
            swapchain: vk::SwapchainKHR::null(),
            images: Vec::new(),
            views: Vec::new(),
            present_wait: Vec::new(),
            frames: [PresentSlot::default(), PresentSlot::default()],
            frame_cursor: 0,
            format: vk::Format::UNDEFINED,
            extent: vk::Extent2D::default(),
            totals: QueueTimes::default(),
            acquire_wall: Duration::ZERO,
            present_wall: Duration::ZERO,
            pending_fence_wait: None,
            hwnd: hwnd as usize,
            client_extent: None,
            images_wanted: 0,
            screen_shared: false,
            at_once: false,
            sample: None,
            swapchain_transfer_src: false,
            present_frame: 1,
            capture: frame_capture::PresentCapture::default(),
            present_draw: None,
            overs: [None, None],
            looks: [None, None],
            shots: [None, None],
            planes_taken: Vec::new(),
            hud: None,
            frame_gen: None,
            last_work_end: 0,
        };
        let family = out.gpu.family;
        ensure!(
            unsafe {
                out.surface_api.get_physical_device_surface_support(
                    out.gpu.physical,
                    family,
                    surface,
                )?
            },
            "selected Vulkan graphics queue does not support this HWND"
        );
        let device = &out.gpu.device;
        // SAFETY: all objects remain owned here and are released on partial creation.
        unsafe {
            for slot in &mut out.frames {
                slot.acquired = device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?;
                slot.fence = device.create_fence(&vk::FenceCreateInfo::default(), None)?;
                slot.pool = device.create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(family),
                    None,
                )?;
                slot.command = device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(slot.pool)
                        .command_buffer_count(1),
                )?[0];
                slot.queries = device.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(4),
                    None,
                )?;
            }
            out.make_swapchain()?;
        }
        out.client_extent = out.window_extent();
        crate::hud::start_keepalive(out.hwnd, out.gpu.clone());
        Ok(out)
    }

    /// A minimized window has no picture to show: the frame counts as shown.
    pub(crate) fn hidden(hwnd: usize) -> bool {
        unsafe { windows_sys::Win32::UI::WindowsAndMessaging::IsIconic(hwnd as HWND) != 0 }
    }

    fn window_extent(&self) -> Option<vk::Extent2D> {
        let mut rect = RECT::default();
        let ok = unsafe { GetClientRect(self.hwnd as HWND, &mut rect) } != 0;
        let (width, height) = (rect.right - rect.left, rect.bottom - rect.top);
        (ok && width > 0 && height > 0).then_some(vk::Extent2D { width: width as u32, height: height as u32 })
    }

    /// The window covers its monitor.
    fn covers_monitor(&self) -> bool {
        use windows_sys::Win32::Graphics::Gdi::{GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow};
        // SAFETY: plain questions about our window and its monitor.
        let monitor = unsafe {
            let mut info: MONITORINFO = std::mem::zeroed();
            info.cbSize = size_of::<MONITORINFO>() as u32;
            if GetMonitorInfoW(MonitorFromWindow(self.hwnd as HWND, MONITOR_DEFAULTTONEAREST), &mut info) == 0 {
                return false;
            }
            info.rcMonitor
        };
        self.window_extent().is_some_and(|window| {
            window.width as i32 >= monitor.right - monitor.left && window.height as i32 >= monitor.bottom - monitor.top
        })
    }

    /// `SCREEN_SHARED`: the driver may not take the screen for itself. Where it did in the
    /// runs of 2026-12-31 (F11, RX 580, 25.8.1) it mostly held some 850 MiB more of the card,
    /// until the window was small again or was made with this choice.
    ///
    /// The frame generation shows its pictures in a window above the title's. Once the
    /// title covers its monitor (F11) the driver shows the title's pictures alone, without
    /// that window, unless it is told not to. `OLDWOLF_FRAME_GEN_FULL=0`: it is not told.
    /// The same goes for a trainer with a window of its own.
    fn shares_screen(&self) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        self.gpu.full_screen_choice
            && (crate::live::on(crate::live::Id::ScreenShared)
                || crate::trainer::has_window()
                || crate::live::int(crate::live::Id::FrameGen) >= 2
                    && *ON.get_or_init(|| std::env::var_os("OLDWOLF_FRAME_GEN_FULL").is_none_or(|v| v != "0")))
    }

    unsafe fn refresh_extent(&mut self) -> Result<()> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("OLDWOLF_REFRESH_SWAPCHAIN_EXTENT").is_none_or(|v| v != "0")) {
            return Ok(());
        }
        let Some(extent) = self.window_extent() else { return Ok(()) };
        let same_size = (self.client_extent.replace(extent) == Some(extent) || extent == self.extent)
            && self.swapchain != vk::SwapchainKHR::null();
        if same_size
            && self.images_wanted == images_wanted()
            && self.screen_shared == self.shares_screen()
            && self.at_once == at_once(self.covers_monitor(), self.shares_screen())
        {
            return Ok(());
        }
        let previous = self.extent;
        let _watchdog = crate::title::watchdog::Wait::fence();
        unsafe {
            self.finish_slot(0)?;
            self.finish_slot(1)?;
            let _queue = crate::guest::core_memory::hot::own::queue();
            self.gpu.device.queue_wait_idle(self.gpu.queue)?;
            self.destroy_swapchain();
            self.make_swapchain()?;
        }
        eprintln!("oldwolf swapchain resize | was={previous:?} client={extent:?} actual={:?} images={}", self.extent, self.images.len());
        Ok(())
    }

    unsafe fn destroy_swapchain(&mut self) {
        let device = &self.gpu.device;
        unsafe {
            for view in self.views.drain(..) {
                device.destroy_image_view(view, None);
            }
            for sem in self.present_wait.drain(..) {
                device.destroy_semaphore(sem, None);
            }
            self.swapchain_api.destroy_swapchain(self.swapchain, None);
        }
        self.swapchain = vk::SwapchainKHR::null();
        self.images.clear();
    }

    unsafe fn make_swapchain(&mut self) -> Result<()> {
        let physical = self.gpu.physical;
        let caps = unsafe {
            self.surface_api
                .get_physical_device_surface_capabilities(physical, self.surface)?
        };
        let formats = unsafe {
            self.surface_api
                .get_physical_device_surface_formats(physical, self.surface)?
        };
        let srgb = vk::ColorSpaceKHR::SRGB_NONLINEAR;
        let formats = [vk::Format::R8G8B8A8_UNORM, vk::Format::B8G8R8A8_UNORM]
            .into_iter()
            .find_map(|wanted| {
                formats
                    .iter()
                    .copied()
                    .find(|f| f.format == wanted && f.color_space == srgb)
            })
            .context("SDR UNORM surface format unavailable")?;
        let required = vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::COLOR_ATTACHMENT;
        ensure!(
            caps.supported_usage_flags.contains(required),
            "surface cannot receive color rendering and transfers"
        );
        let swapchain_transfer_src = caps
            .supported_usage_flags
            .contains(vk::ImageUsageFlags::TRANSFER_SRC);
        let usage = if swapchain_transfer_src {
            required | vk::ImageUsageFlags::TRANSFER_SRC
        } else {
            required
        };
        let extent = if caps.current_extent.width == u32::MAX {
            let mut rect = RECT::default();
            ensure!(
                unsafe { GetClientRect(self.hwnd as HWND, &mut rect) } != 0,
                "read title viewport"
            );
            vk::Extent2D {
                width: (rect.right - rect.left).max(1) as u32,
                height: (rect.bottom - rect.top).max(1) as u32,
            }
        } else {
            caps.current_extent
        };
        ensure!(
            extent.width != 0 && extent.height != 0,
            "presentation window is minimized"
        );
        let extent = vk::Extent2D {
            width: extent
                .width
                .clamp(caps.min_image_extent.width, caps.max_image_extent.width),
            height: extent
                .height
                .clamp(caps.min_image_extent.height, caps.max_image_extent.height),
        };
        self.images_wanted = images_wanted();
        let image_count = images_to_ask(caps.min_image_count, caps.max_image_count, self.images_wanted);
        let alpha = [
            vk::CompositeAlphaFlagsKHR::OPAQUE,
            vk::CompositeAlphaFlagsKHR::INHERIT,
            vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
            vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
        ]
        .into_iter()
        .find(|a| caps.supported_composite_alpha.contains(*a))
        .context("surface alpha mode")?;
        let modes = unsafe {
            self.surface_api
                .get_physical_device_surface_present_modes(physical, self.surface)?
        };
        let covers = self.covers_monitor();
        self.screen_shared = self.shares_screen();
        self.at_once = at_once(covers, self.screen_shared);
        let first = if self.at_once { vk::PresentModeKHR::IMMEDIATE } else { vk::PresentModeKHR::MAILBOX };
        let present_mode = [first, vk::PresentModeKHR::MAILBOX, vk::PresentModeKHR::FIFO]
            .into_iter()
            .find(|m| modes.contains(m))
            .context("surface present mode")?;
        let screen_is = match (covers, self.screen_shared) {
            (false, _) => 1,
            (true, true) => 2,
            (true, false) => 3,
        };
        SCREEN.store(screen_is, std::sync::atomic::Ordering::Relaxed);
        let mut screen = vk::SurfaceFullScreenExclusiveInfoEXT::default()
            .full_screen_exclusive(vk::FullScreenExclusiveEXT::DISALLOWED);
        let mut info = vk::SwapchainCreateInfoKHR::default()
            .surface(self.surface)
            .min_image_count(image_count)
            .image_format(formats.format)
            .image_color_space(formats.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(alpha)
            .present_mode(present_mode)
            .clipped(true);
        if self.screen_shared {
            info = info.push_next(&mut screen);
        }
        if std::env::var_os("OLDWOLF_SWAPCHAIN_MUTABLE_FORMAT").is_none_or(|value| value != "0") {
            eprintln!("oldwolf swapchain request | app_flags={:#x} format={:?} extent={}x{}", info.flags.as_raw(), formats.format, extent.width, extent.height);
        }
        self.swapchain = unsafe { self.swapchain_api.create_swapchain(&info, None)? };
        self.format = formats.format;
        self.extent = extent;
        self.swapchain_transfer_src = swapchain_transfer_src;
        self.images = unsafe { self.swapchain_api.get_swapchain_images(self.swapchain)? };
        for &image in &self.images {
            let view = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(self.format)
                .subresource_range(color_range());
            self.views
                .push(unsafe { self.gpu.device.create_image_view(&view, None)? });
            self.present_wait.push(unsafe {
                self.gpu
                    .device
                    .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?
            });
        }
        println!(
            "oldwolf swapchain | {}x{} {:?} {:?} | images={} screen_shared={}",
            extent.width,
            extent.height,
            self.format,
            present_mode,
            self.images.len(),
            self.screen_shared
        );
        Ok(())
    }

    pub(crate) fn take_fence_wait(&mut self) -> Option<Duration> {
        self.pending_fence_wait.take()
    }

    unsafe fn finish_slot(&mut self, slot_idx: usize) -> Result<()> {
        if !self.frames[slot_idx].pending {
            return Ok(());
        }
        let fence = self.frames[slot_idx].fence;
        let queries = self.frames[slot_idx].queries;
        let acquired = self.frames[slot_idx].acquired;
        let done = self.frames[slot_idx].done;
        let index = self.frames[slot_idx].index;
        let hud_drew = self.frames[slot_idx].hud_drew;
        let hud_cpu_us = self.frames[slot_idx].hud_cpu_us;
        let device = &self.gpu.device;
        let wait_start = Instant::now();
        let mut timeouts = 0u64;
        loop {
            match crate::title::window_wait::vulkan_fence(device, fence) {
                Ok(()) => break,
                Err(vk::Result::TIMEOUT) if crate::title::window_wait::keep_pending_fences() => {
                    timeouts += 1;
                    if timeouts == 1 || timeouts.is_multiple_of(6) {
                        eprintln!("oldwolf pending presentation | image={index} elapsed_s={} fence={:?} acquire={:?} present_wait={done:?} semaphores=binary", timeouts * 5, fence, acquired);
                        crate::fence::dump_pending();
                    }
                }
                Err(error) => {
                    if error == vk::Result::ERROR_DEVICE_LOST {
                        self.gpu.faults.report("vkWaitForFences(present)", |out| {
                            let _ = writeln!(out, "present image={index} acquire={:?} done={done:?} fence={:?}", acquired, fence);
                        });
                    }
                    eprintln!("oldwolf presentation submission wait failed | {error:?}");
                    std::process::exit(3);
                }
            }
        }
        let wait_elapsed = wait_start.elapsed();
        self.totals.submit_wait += wait_elapsed;
        if crate::direct::checkpoints::wait_diag_enabled() {
            *self.pending_fence_wait.get_or_insert(Duration::ZERO) += wait_elapsed;
        }
        self.frames[slot_idx].pending = false;
        if let Some(shot) = self.shots[slot_idx].take() {
            shot.keep();
        }
        unsafe {
            if hud_drew {
                let mut times = [0u64; 4];
                device.get_query_pool_results(
                    queries,
                    0,
                    &mut times,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )?;
                self.totals.gpu += crate::metrics::gpu_span(&self.gpu, [times[0], times[1]]);
                let hud_gpu_us = crate::metrics::gpu_span(&self.gpu, [times[2], times[3]]).as_micros() as u64;
                if let Some(ref mut hud) = self.hud {
                    hud.drop_staging_after_submit();
                }
                crate::hud::record_cost(true, hud_cpu_us, Some(hud_gpu_us));
            } else {
                let mut times = [0u64; 2];
                device.get_query_pool_results(
                    queries,
                    0,
                    &mut times,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )?;
                self.totals.gpu += crate::metrics::gpu_span(&self.gpu, times);
                crate::hud::record_cost(false, hud_cpu_us, None);
            }
        }
        self.totals.batches += 1;
        Ok(())
    }

    /// # Safety
    /// render fills the acquired image in COLOR_ATTACHMENT_OPTIMAL. Resources
    /// it uses stay live until this synchronous call returns.
    pub(crate) unsafe fn draw(
        &mut self,
        render: impl FnMut(vk::CommandBuffer, vk::Image, vk::ImageView, vk::Extent2D),
    ) -> Result<()> {
        unsafe { self.draw_inner(true, render) }
    }

    /// Starts or ends the frame generation as its switch says.
    unsafe fn switch_frame_gen(&mut self) -> Result<()> {
        use crate::live::{self, Id};
        let on = live::int(Id::FrameGen) >= 2 && self.swapchain_transfer_src;
        if on == self.frame_gen.is_some() {
            return Ok(());
        }
        if on {
            match crate::frame_gen::FrameGen::start(&self.gpu, self.hwnd) {
                Ok(new) => self.frame_gen = Some(new),
                Err(error) => {
                    println!("oldwolf frame gen | not started: {error:#}");
                    let _ = live::request(Id::FrameGen, 0, live::Source::Code);
                }
            }
        } else {
            // What they copied to goes with it.
            unsafe {
                self.finish_slot(0)?;
                self.finish_slot(1)?;
            }
            self.frame_gen = None;
        }
        Ok(())
    }

    unsafe fn draw_inner(
        &mut self,
        sync_after: bool,
        mut render: impl FnMut(vk::CommandBuffer, vk::Image, vk::ImageView, vk::Extent2D),
    ) -> Result<()> {
        use vk::{AccessFlags2 as Access, PipelineStageFlags2 as Stage};
        let _watchdog = crate::title::watchdog::Wait::fence();
        let present_ready = crate::live::on(crate::live::Id::PresentReady);
        let work_end = if present_ready {
            crate::guest::core_memory::last_work_value(&self.gpu)
        } else {
            0
        };
        let frame_batches = if present_ready && self.last_work_end != 0 {
            work_end.saturating_sub(self.last_work_end)
        } else {
            0
        };
        if present_ready {
            self.last_work_end = work_end;
        }
        let frame_idx = self.frame_cursor;
        self.frame_cursor = (self.frame_cursor + 1) & 1;
        unsafe {
            self.finish_slot(frame_idx)?;
            // The wait for our own last picture, as the one above but a frame later.
            if crate::live::on(crate::live::Id::WindowPaced) && screen_now() != "alone" {
                self.finish_slot(frame_idx ^ 1)?;
            }
            self.switch_frame_gen()?;
        }

        let frame_acquired = self.frames[frame_idx].acquired;
        let frame_fence = self.frames[frame_idx].fence;
        let frame_pool = self.frames[frame_idx].pool;
        let cmd = self.frames[frame_idx].command;
        let frame_queries = self.frames[frame_idx].queries;

        let acquiring = Instant::now();
        let keep_pending = crate::title::window_wait::keep_pending_fences();
        let paint_while_acquiring = keep_pending && crate::title::window_wait::on_window_thread();
        let acquire_timeout = if paint_while_acquiring { 16_000_000 } else { 2_000_000_000 };
        let mut next_report = 2;
        let index = loop {
            match unsafe {
                self.swapchain_api.acquire_next_image(
                    self.swapchain,
                    acquire_timeout,
                    frame_acquired,
                    vk::Fence::null(),
                )
            } {
                Ok((index, _)) => break index,
                Err(vk::Result::TIMEOUT | vk::Result::NOT_READY)
                    if keep_pending || acquiring.elapsed().as_secs() < 30 =>
                {
                    if paint_while_acquiring { crate::direct::service_window_paint(); }
                    let elapsed = acquiring.elapsed();
                    if elapsed.as_secs() >= next_report {
                        eprintln!("oldwolf window image pending | waited_ms={} acquire={:?} semaphore=binary", elapsed.as_millis(), frame_acquired);
                        next_report = elapsed.as_secs() + 30;
                    }
                }
                Err(error) => {
                    if error == vk::Result::ERROR_DEVICE_LOST {
                        self.gpu.faults.report("vkAcquireNextImageKHR", |_| {});
                    }
                    return Err(error).context("acquire window image");
                }
            }
        };
        self.acquire_wall += acquiring.elapsed();
        let slot = index as usize;
        let image = self.images[slot];

        let hud_t0 = Instant::now();
        crate::hud::note_present();
        crate::hud::poll_hotkeys(self.hwnd);
        let hud_on = crate::hud::is_enabled();
        if hud_on && self.hud.as_ref().is_none_or(|h| h.format() != self.format) {
            match crate::hud::HudRenderer::new(self.gpu.clone(), self.format) {
                Ok(renderer) => self.hud = Some(renderer),
                Err(error) => eprintln!("oldwolf hud init failed | {error:#}"),
            }
        }
        let mut hud_drew = false;
        let mut hud_cpu_us = 0u64;
        let device = &self.gpu.device;

        // SAFETY: the acquire semaphore guards the swapchain image, and
        // finish_slot(frame_idx) retired this frame slot's previous fence.
        unsafe {
            let recording = Instant::now();
            device.reset_fences(&[frame_fence])?;
            device.reset_command_pool(frame_pool, vk::CommandPoolResetFlags::empty())?;
            device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            device.cmd_reset_query_pool(cmd, frame_queries, 0, 4);
            let begin = vk::ImageMemoryBarrier2::default()
                .image(image)
                .subresource_range(color_range())
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .src_stage_mask(Stage::COLOR_ATTACHMENT_OUTPUT)
                .dst_stage_mask(Stage::COLOR_ATTACHMENT_OUTPUT)
                .dst_access_mask(Access::COLOR_ATTACHMENT_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&[begin]),
            );
            device.cmd_write_timestamp2(cmd, Stage::ALL_COMMANDS, frame_queries, 0);
            render(cmd, image, self.views[slot], self.extent);
            let mut hud_bounds = [0.0; 4];
            if hud_on {
                if let Some(ref mut hud) = self.hud {
                    device.cmd_write_timestamp2(cmd, Stage::ALL_COMMANDS, frame_queries, 2);
                    let (drew, us) = hud.record(cmd, self.views[slot], self.extent);
                    device.cmd_write_timestamp2(cmd, Stage::ALL_COMMANDS, frame_queries, 3);
                    hud_drew = drew;
                    hud_cpu_us = us;
                    hud_bounds = hud.bounds;
                }
            } else {
                hud_cpu_us = hud_t0.elapsed().as_micros() as u64;
            }
            let picture = self
                .frame_gen
                .as_mut()
                .and_then(|f| f.record(cmd, image, self.extent, self.format, hud_bounds));
            let mut finished = match picture {
                Some(_) => vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                None => vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            };
            if self.swapchain_transfer_src {
                self.shots[frame_idx] = crate::shot::Shot::record(&self.gpu, cmd, image, finished, self.extent, self.format);
                if self.shots[frame_idx].is_some() {
                    finished = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
                }
            }
            device.cmd_write_timestamp2(cmd, Stage::ALL_COMMANDS, frame_queries, 1);
            let end = vk::ImageMemoryBarrier2::default()
                .image(image)
                .subresource_range(color_range())
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .src_stage_mask(Stage::ALL_COMMANDS)
                .src_access_mask(Access::MEMORY_WRITE)
                .old_layout(finished)
                .new_layout(vk::ImageLayout::PRESENT_SRC_KHR);
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&[end]),
            );
            device.end_command_buffer(cmd)?;
            self.totals.record += recording.elapsed();

            // Re-acquiring this same index retires its earlier presentation.
            let done = self.present_wait[slot];
            let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            let waits = [vk::SemaphoreSubmitInfo::default()
                .semaphore(frame_acquired)
                .stage_mask(Stage::ALL_COMMANDS)];
            let signal = vk::SemaphoreSubmitInfo::default().stage_mask(Stage::ALL_COMMANDS);
            let mut signals = [signal.semaphore(done); 2];
            if let (Some(f), Some(p)) = (&self.frame_gen, &picture) {
                signals[1] = signal.semaphore(f.copied()).value(p.value);
            }
            let submit_info = [vk::SubmitInfo2::default()
                .command_buffer_infos(&commands)
                .wait_semaphore_infos(&waits)
                .signal_semaphore_infos(&signals[..1 + usize::from(picture.is_some())])];
            let submission = if present_ready {
                crate::copy_backing::submit_present(&self.gpu, &submit_info, frame_fence)
            } else {
                crate::copy_backing::submit_infos(&self.gpu, &submit_info, frame_fence)
            };
            if submission == Err(vk::Result::ERROR_DEVICE_LOST) {
                self.gpu.faults.report("vkQueueSubmit2(present)", |out| {
                    let _ = writeln!(out, "present image={index} fence={:?}", frame_fence);
                });
            }
            submission?;
            if let (Some(f), Some(p)) = (&self.frame_gen, picture) {
                f.submitted(p);
            }
            let presenting = Instant::now();
            let _queue = crate::guest::core_memory::hot::own::queue();
            let result = self.swapchain_api.queue_present(
                self.gpu.queue,
                &vk::PresentInfoKHR::default()
                    .wait_semaphores(&[done])
                    .swapchains(&[self.swapchain])
                    .image_indices(&[index]),
            );
            self.present_wall += presenting.elapsed();
            if result.is_ok() {
                crate::copy_backing::presented(&self.gpu);
            }
            if result == Err(vk::Result::ERROR_DEVICE_LOST) {
                self.gpu.faults.report("vkQueuePresentKHR", |out| {
                    let _ = writeln!(out, "present image={index} fence={:?}", frame_fence);
                });
            }
            self.frames[frame_idx].pending = true;
            self.frames[frame_idx].hud_drew = hud_drew;
            self.frames[frame_idx].hud_cpu_us = hud_cpu_us;
            self.frames[frame_idx].index = index;
            self.frames[frame_idx].done = done;
            // With `PRESENT_READY`, pace the main queue to ~87.5% of this frame's
            // submitted batches (leaving ~12.5% in flight on the GPU). On CPU-bound
            // frames that milestone is already finished (`0 ms` wait, zero slowdown);
            // on GPU-bound or balanced frames the CPU wakes early enough to feed
            // frame k+1 before the GPU goes idle, while bounding any WDDM waiting-bind
            // drain to ~1.13x instead of a 2.0x double frame.
            if sync_after || !async_present() {
                self.finish_slot(frame_idx)?;
            } else if present_ready {
                if frame_batches >= 2 {
                    let margin = (frame_batches / 8).clamp(1, frame_batches - 1);
                    let target = work_end - margin;
                    match crate::guest::core_memory::wait_work_value(&self.gpu, target) {
                        Ok(Some(waited)) => self.totals.submit_wait += waited,
                        Ok(None) => {}
                        Err(error) => {
                            if error == vk::Result::ERROR_DEVICE_LOST {
                                self.gpu.faults.report("vkWaitSemaphores(present_ready)", |out| {
                                    let _ = writeln!(out, "target={target} work_end={work_end}");
                                });
                            }
                            return Err(error).context("wait for frame work milestone");
                        }
                    }
                } else if frame_batches == 1 {
                    self.finish_slot(frame_idx)?;
                }
            }
            result.context("Vulkan present")?;
            crate::hud::note_present();
        }
        Ok(())
    }
    fn current_frame_id(&self) -> u64 {
        if crate::copy_backing::enabled() {
            crate::copy_backing::frame_number()
        } else {
            self.present_frame
        }
    }

    /// # Safety
    /// The caller owns the graphics queue. There is no title source image.
    pub(crate) unsafe fn black(&mut self) -> Result<()> {
        unsafe { self.refresh_extent()? };
        let frame_id = self.current_frame_id();
        self.capture.note_black_present(frame_id);
        let gpu = self.gpu.clone();
        unsafe {
            self.draw(|cmd, _, view, extent| {
                let attachments = [vk::RenderingAttachmentInfo::default()
                    .image_view(view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } })];
                gpu.device.cmd_begin_rendering(cmd, &vk::RenderingInfo::default()
                    .render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent })
                    .layer_count(1)
                    .color_attachments(&attachments));
                gpu.device.cmd_end_rendering(cmd);
            })?;
        }
        self.present_frame += 1;
        Ok(())
    }

    /// # Safety
    /// The source image stays resident and the caller owns the graphics queue.
    pub(crate) unsafe fn blit(&mut self, source: &crate::image::Image, diagnose: bool) -> Result<()> {
        unsafe { self.blit_over(source, None, None, diagnose) }
    }

    /// What the frame slot of the next frame draws `image` with: over the scene, or
    /// with `look` as the scene. Good until the slot's next turn.
    /// SAFETY: the caller owns the graphics queue.
    unsafe fn prepare_over(&mut self, image: &Arc<crate::image::Image>, look: Option<crate::look::Values>) -> Result<*const Over> {
        let (supported, filter) = source_supports_present_draw(&self.gpu, image, configured_present_filter());
        ensure!(supported, "the plane cannot be sampled | format={:?} usage={:?}", image.format, image.usage);
        let at = self.frame_cursor;
        unsafe { self.finish_slot(at)? };
        let (slot, paint) = if look.is_some() { (&mut self.looks[at], Paint::Look) } else { (&mut self.overs[at], Paint::Over) };
        if slot.as_ref().is_none_or(|o| o.draw.format != self.format || o.draw.filter != filter) {
            *slot = None;
            *slot = Some(Over { draw: PresentDraw::new(self.gpu.clone(), self.format, filter, paint)?, look, held: None });
        }
        let drawn = slot.as_mut().unwrap();
        drawn.look = look;
        unsafe { drawn.hold(image)? };
        Ok(std::ptr::from_ref(drawn))
    }

    /// The scene with the player's look (`LOOK_STYLE`). `None`: it is copied as it is,
    /// also where it cannot be read as it has to be.
    /// SAFETY: as [`Presenter::prepare_over`].
    unsafe fn prepare_look(&mut self, scene: &Arc<crate::image::Image>) -> Option<*const Over> {
        let look = crate::look::now([scene.extent.width, scene.extent.height])?;
        // These two turn colours into light on the way, which the look does not expect.
        let light = |f| matches!(f, vk::Format::R8G8B8A8_SRGB | vk::Format::B8G8R8A8_SRGB | vk::Format::R16G16B16A16_SFLOAT);
        let drawn = if light(scene.format) || light(self.format) {
            Err(anyhow::anyhow!("scene {:?}, window {:?}", scene.format, self.format))
        } else {
            unsafe { self.prepare_over(scene, Some(look)) }
        };
        static SAID: std::sync::Once = std::sync::Once::new();
        drawn.inspect_err(|error| SAID.call_once(|| println!("oldwolf look | not drawn: {error:#}"))).ok()
    }

    /// `scene`: `source` once more if the player's look may go on it.
    /// `over`: the second plane, its colour already times its alpha, scaled to
    /// the window over the scene as the console's display does.
    ///
    /// # Safety
    /// As [`Presenter::blit`], for both images.
    pub(crate) unsafe fn blit_over(
        &mut self,
        source: &crate::image::Image,
        scene: Option<&Arc<crate::image::Image>>,
        over: Option<&Arc<crate::image::Image>>,
        diagnose: bool,
    ) -> Result<()> {
        use vk::{AccessFlags2 as Access, PipelineStageFlags2 as Stage};
        unsafe { self.refresh_extent()? };
        let over = match over {
            Some(over) => Some(unsafe { self.prepare_over(over, None)? }),
            None => None,
        };
        let look = match scene {
            Some(scene) if !diagnose && !frame_capture::active() => unsafe { self.prepare_look(scene) },
            _ => None,
        };
        source.require_presentable(self.format)?;
        let gpu = self.gpu.clone();
        let frame_id = self.current_frame_id();

        let requested_path = configured_present_path();
        let requested_filter = configured_present_filter();
        let blit_filter = if requested_filter == PresentFilter::Linear
            && (source.extent.width != self.extent.width
                || source.extent.height != self.extent.height)
            && source_supports_linear_blit(&gpu, source)
        {
            PresentFilter::Linear
        } else {
            PresentFilter::Nearest
        };
        let (active_path, active_filter) = if requested_path == PresentPath::Draw {
            let (supported, eff_filter) = source_supports_present_draw(&gpu, source, requested_filter);
            if supported {
                (PresentPath::Draw, eff_filter)
            } else {
                static LOGGED: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    eprintln!(
                        "oldwolf present draw fallback to blit | format={:?} usage={:?}",
                        source.format, source.usage
                    );
                }
                (PresentPath::Blit, blit_filter)
            }
        } else {
            (PresentPath::Blit, blit_filter)
        };

        let mut source_view = vk::ImageView::null();
        let present_draw_ptr = if active_path == PresentPath::Draw {
            let need_rebuild = self
                .present_draw
                .as_ref()
                .is_none_or(|pd| pd.format != self.format || pd.filter != active_filter);
            if need_rebuild {
                self.present_draw = Some(PresentDraw::new(gpu.clone(), self.format, active_filter, Paint::Copy)?);
            }
            let view_info = vk::ImageViewCreateInfo::default()
                .image(source.image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(source.format)
                .subresource_range(color_range());
            source_view = unsafe { gpu.device.create_image_view(&view_info, None) }
                .context("create present draw source view")?;
            let draw = self.present_draw.as_ref().unwrap();
            unsafe { draw.bind_source(source_view, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL) };
            Some(draw as *const PresentDraw)
        } else {
            None
        };

        let capture_plan = if frame_capture::active() {
            self.capture.prepare(
                &gpu,
                frame_id,
                diagnose,
                source,
                self.format,
                self.extent,
                self.swapchain_transfer_src,
                active_path.label(),
                active_filter.label(),
            )
        } else {
            frame_capture::PresentRecordPlan::default()
        };
        let diagnose = diagnose && matches!(source.format,
            vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB | vk::Format::B8G8R8A8_UNORM
            | vk::Format::B8G8R8A8_SRGB | vk::Format::A2B10G10R10_UNORM_PACK32
            | vk::Format::A2R10G10B10_UNORM_PACK32);
        if diagnose && self.sample.is_none() {
            self.sample = crate::memory::Buffer::new(&gpu, 12, crate::memory::Placement::Mapped).ok();
        }
        let sample = diagnose.then(|| self.sample.as_ref().map(|buffer| buffer.handle)).flatten();
        let sync_present = diagnose
            || sample.is_some()
            || source_view != vk::ImageView::null()
            || capture_plan.present_buffer.is_some()
            || capture_plan.swapchain_buffer.is_some()
            || capture_plan.offscreen_buffer.is_some();
        let mut captured_swapchain_image = vk::Image::null();
        let mut planes_taken = std::mem::take(&mut self.planes_taken);
        unsafe {
            let draw_result = self.draw_inner(sync_present, |cmd, image, view, size| {
                if !planes_taken.is_empty() {
                    let planes = std::mem::take(&mut planes_taken);
                    crate::direct::value_diag::record(&gpu, &gpu.device, cmd, "present-planes", frame_id, planes);
                }
                captured_swapchain_image = image;
                let barrier = |image, old_layout, new_layout| {
                    vk::ImageMemoryBarrier2::default()
                        .image(image)
                        .subresource_range(color_range())
                        .old_layout(old_layout)
                        .new_layout(new_layout)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                };
                let device = &gpu.device;
                let layer = vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1);

                if let Some(look) = look {
                    // SAFETY: `looks` is not touched before this call returns.
                    (*look).record(cmd, view, size);
                } else if let Some(pd_ptr) = present_draw_ptr {
                    // Opt-in native fullscreen sample/draw present path:
                    // 1) Optional diagnostic readback in GENERAL layout before sampling.
                    if sample.is_some() || capture_plan.present_buffer.is_some() {
                        let pre_read = [barrier(
                            source.image,
                            vk::ImageLayout::GENERAL,
                            vk::ImageLayout::GENERAL,
                        )
                        .src_stage_mask(Stage::ALL_COMMANDS)
                        .src_access_mask(Access::MEMORY_WRITE)
                        .dst_stage_mask(Stage::COPY)
                        .dst_access_mask(Access::TRANSFER_READ)];
                        device.cmd_pipeline_barrier2(
                            cmd,
                            &vk::DependencyInfo::default().image_memory_barriers(&pre_read),
                        );
                        if let Some(buffer) = sample {
                            let regions = [1, 2, 3].map(|part| vk::BufferImageCopy::default()
                                .buffer_offset(u64::from(part - 1) * 4)
                                .image_subresource(layer)
                                .image_offset(vk::Offset3D {
                                    x: (source.extent.width * part / 4) as i32,
                                    y: (source.extent.height * part / 4) as i32,
                                    z: 0,
                                })
                                .image_extent(vk::Extent3D { width: 1, height: 1, depth: 1 }));
                            device.cmd_copy_image_to_buffer(cmd, source.image, vk::ImageLayout::GENERAL, buffer, &regions);
                            crate::copy_backing::barrier(device, cmd, Stage::COPY, Access::TRANSFER_WRITE,
                                Stage::HOST, Access::HOST_READ);
                        }
                        if let Some(buffer) = capture_plan.present_buffer {
                            frame_capture::PresentCapture::record_present_source_copy(device, cmd, source, buffer);
                        }
                    }

                    // 2) Explicit source transition GENERAL -> SHADER_READ_ONLY_OPTIMAL.
                    let to_sample = [barrier(
                        source.image,
                        vk::ImageLayout::GENERAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    )
                    .src_stage_mask(Stage::ALL_COMMANDS)
                    .src_access_mask(Access::MEMORY_WRITE)
                    .dst_stage_mask(Stage::FRAGMENT_SHADER)
                    .dst_access_mask(Access::SHADER_SAMPLED_READ)];
                    device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().image_memory_barriers(&to_sample),
                    );

                    // 3) Draw directly into the swapchain's COLOR_ATTACHMENT_OPTIMAL view.
                    let pd = &*pd_ptr;
                    pd.record_draw(cmd, view, size, vk::AttachmentLoadOp::CLEAR, None);

                    if let Some(buffer) = capture_plan.swapchain_buffer {
                        frame_capture::PresentCapture::record_swapchain_after_draw_copy(
                            device, cmd, image, size, buffer,
                        );
                    }

                    // 4) Optional diagnostic offscreen sentinel target through the exact same draw path.
                    if let (Some(off_img), Some(off_view), Some(off_buf)) = (
                        capture_plan.offscreen_image,
                        capture_plan.offscreen_view,
                        capture_plan.offscreen_buffer,
                    ) {
                        frame_capture::PresentCapture::record_offscreen_clear_magenta(
                            device,
                            cmd,
                            off_img,
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                            Stage::COLOR_ATTACHMENT_OUTPUT,
                            Access::COLOR_ATTACHMENT_READ | Access::COLOR_ATTACHMENT_WRITE,
                        );
                        pd.record_draw(cmd, off_view, size, vk::AttachmentLoadOp::LOAD, None);
                        frame_capture::PresentCapture::record_offscreen_readback(
                            device,
                            cmd,
                            off_img,
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                            Stage::COLOR_ATTACHMENT_OUTPUT,
                            Access::COLOR_ATTACHMENT_WRITE,
                            size,
                            off_buf,
                        );
                    }

                    // 5) Restore source image to GENERAL layout for subsequent title batches.
                    let back_general = [barrier(
                        source.image,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::ImageLayout::GENERAL,
                    )
                    .src_stage_mask(Stage::FRAGMENT_SHADER)
                    .src_access_mask(Access::SHADER_SAMPLED_READ)
                    .dst_stage_mask(Stage::ALL_COMMANDS)
                    .dst_access_mask(Access::MEMORY_READ | Access::MEMORY_WRITE)];
                    device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().image_memory_barriers(&back_general),
                    );
                } else {
                    // Existing vkCmdBlitImage path (default / baseline A).
                    let start = [
                        barrier(
                            source.image,
                            vk::ImageLayout::GENERAL,
                            vk::ImageLayout::GENERAL,
                        )
                        .src_stage_mask(Stage::ALL_COMMANDS)
                        .src_access_mask(Access::MEMORY_WRITE)
                        .dst_stage_mask(Stage::BLIT | Stage::COPY)
                        .dst_access_mask(Access::TRANSFER_READ),
                        barrier(
                            image,
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        )
                        .src_stage_mask(Stage::COLOR_ATTACHMENT_OUTPUT)
                        .dst_stage_mask(Stage::BLIT)
                        .dst_access_mask(Access::TRANSFER_WRITE),
                    ];
                    device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().image_memory_barriers(&start),
                    );
                    if let Some(buffer) = sample {
                        let regions = [1, 2, 3].map(|part| vk::BufferImageCopy::default()
                            .buffer_offset(u64::from(part - 1) * 4)
                            .image_subresource(layer)
                            .image_offset(vk::Offset3D {
                                x: (source.extent.width * part / 4) as i32,
                                y: (source.extent.height * part / 4) as i32,
                                z: 0,
                            })
                            .image_extent(vk::Extent3D { width: 1, height: 1, depth: 1 }));
                        device.cmd_copy_image_to_buffer(cmd, source.image, vk::ImageLayout::GENERAL, buffer, &regions);
                        crate::copy_backing::barrier(device, cmd, Stage::COPY, Access::TRANSFER_WRITE,
                            Stage::HOST, Access::HOST_READ);
                    }
                    if let Some(buffer) = capture_plan.present_buffer {
                        frame_capture::PresentCapture::record_present_source_copy(device, cmd, source, buffer);
                    }
                    let region = vk::ImageBlit::default()
                        .src_subresource(layer)
                        .dst_subresource(layer)
                        .src_offsets([
                            vk::Offset3D::default(),
                            vk::Offset3D {
                                x: source.extent.width as i32,
                                y: source.extent.height as i32,
                                z: 1,
                            },
                        ])
                        .dst_offsets([
                            vk::Offset3D::default(),
                            vk::Offset3D {
                                x: size.width as i32,
                                y: size.height as i32,
                                z: 1,
                            },
                        ]);
                    device.cmd_blit_image(
                        cmd,
                        source.image,
                        vk::ImageLayout::GENERAL,
                        image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[region],
                        active_filter.vk(),
                    );
                    if let Some(buffer) = capture_plan.swapchain_buffer {
                        frame_capture::PresentCapture::record_swapchain_after_blit_copy(
                            device,
                            cmd,
                            image,
                            size,
                            buffer,
                        );
                    } else {
                        let end = [barrier(
                            image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        )
                        .src_stage_mask(Stage::BLIT)
                        .src_access_mask(Access::TRANSFER_WRITE)
                        .dst_stage_mask(Stage::COLOR_ATTACHMENT_OUTPUT)
                        .dst_access_mask(Access::COLOR_ATTACHMENT_WRITE)];
                        device.cmd_pipeline_barrier2(
                            cmd,
                            &vk::DependencyInfo::default().image_memory_barriers(&end),
                        );
                    }
                    if let (Some(off_img), Some(off_buf)) =
                        (capture_plan.offscreen_image, capture_plan.offscreen_buffer)
                    {
                        frame_capture::PresentCapture::record_offscreen_clear_magenta(
                            device,
                            cmd,
                            off_img,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            Stage::BLIT,
                            Access::TRANSFER_WRITE,
                        );
                        device.cmd_blit_image(
                            cmd,
                            source.image,
                            vk::ImageLayout::GENERAL,
                            off_img,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &[region],
                            active_filter.vk(),
                        );
                        frame_capture::PresentCapture::record_offscreen_readback(
                            device,
                            cmd,
                            off_img,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            Stage::BLIT,
                            Access::TRANSFER_WRITE,
                            size,
                            off_buf,
                        );
                    }
                }
                // SAFETY: `overs` is not touched before this call returns.
                if let Some(over) = over {
                    (*over).record(cmd, view, size);
                }
            });
            if source_view != vk::ImageView::null() {
                gpu.device.destroy_image_view(source_view, None);
            }
            if let Err(error) = draw_result {
                self.capture.abort();
                return Err(error);
            }
            self.present_frame += 1;
            if capture_plan.present_buffer.is_some()
                || capture_plan.swapchain_buffer.is_some()
                || capture_plan.offscreen_buffer.is_some()
            {
                self.capture.finish(captured_swapchain_image);
            }
            if sample.is_some()
                && let Some(mapped) = self.sample.as_ref().and_then(|buffer| buffer.mapping())
            {
                let pixels = mapped.as_ptr().cast::<[u32; 3]>().read_unaligned();
                eprintln!("oldwolf present source pixels | image={:?} format={:?} pixels={pixels:08x?}", source.image, source.format);
            }
        }
        Ok(())
    }
}

impl Drop for Presenter {
    fn drop(&mut self) {
        // Retire presentation engine access before destroying WSI objects.
        let _watchdog = crate::title::watchdog::Wait::fence();
        unsafe {
            {
                let _submit = crate::guest::core_memory::queue_idle_lock();
                let _ = self.gpu.device.queue_wait_idle(self.gpu.queue);
            }
            self.capture.release_buffers();
            self.present_draw = None;
            self.overs = [None, None];
            self.looks = [None, None];
            self.destroy_swapchain();
            let device = &self.gpu.device;
            for slot in &self.frames {
                device.destroy_semaphore(slot.acquired, None);
                device.destroy_fence(slot.fence, None);
                device.destroy_query_pool(slot.queries, None);
                device.destroy_command_pool(slot.pool, None);
            }
            self.surface_api.destroy_surface(self.surface, None);
        }
    }
}

pub(crate) fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_window_gets_as_many_pictures_as_asked_for() {
        assert_eq!([images_to_ask(1, 16, 0), images_to_ask(1, 1, 0), images_to_ask(2, 0, 0)], [2, 1, 3], "as before the switch");
        assert_eq!([images_to_ask(1, 16, 3), images_to_ask(3, 0, 2), images_to_ask(1, 2, 4)], [3, 3, 2]);
    }

    #[test]
    fn present_path_and_filter_env_parsing() {
        assert_eq!(parse_present_path(None), PresentPath::Blit);
        assert_eq!(parse_present_path(Some("")), PresentPath::Blit);
        assert_eq!(parse_present_path(Some("blit")), PresentPath::Blit);
        assert_eq!(parse_present_path(Some("draw")), PresentPath::Draw);
        assert_eq!(parse_present_path(Some(" DRAW ")), PresentPath::Draw);
        assert_eq!(parse_present_path(Some("shader")), PresentPath::Draw);

        assert_eq!(parse_present_filter(None), PresentFilter::Linear);
        assert_eq!(parse_present_filter(Some("nearest")), PresentFilter::Nearest);
        assert_eq!(parse_present_filter(Some(" NEAREST ")), PresentFilter::Nearest);
        assert_eq!(parse_present_filter(Some("linear")), PresentFilter::Linear);
        assert_eq!(parse_present_filter(Some(" LINEAR ")), PresentFilter::Linear);
    }

    /// The driver takes "do not have the screen alone" with `SCREEN_SHARED` or while the
    /// frame generation is on, and the swapchain is made anew when that changes. A hidden window.
    #[test]
    fn gpu_the_screen_is_shared_when_asked_and_while_frames_are_made() {
        use windows_sys::Win32::UI::WindowsAndMessaging::{CreateWindowExW, DestroyWindow, WS_POPUP};
        let gpu = Gpu::open().expect("Vulkan device");
        if !gpu.full_screen_choice {
            println!("this driver has no such choice");
            return;
        }
        let class: Vec<u16> = "STATIC\0".encode_utf16().collect();
        let nobody = std::ptr::null_mut();
        // SAFETY: a hidden window of our own that outlives the presenter.
        unsafe {
            let hwnd = CreateWindowExW(0, class.as_ptr(), class.as_ptr(), WS_POPUP, 0, 0, 320, 180, nobody, nobody, nobody, std::ptr::null());
            let before = [crate::live::Id::FrameGen, crate::live::Id::ScreenShared].map(|id| (id, crate::live::int(id)));
            crate::live::set_for_test(crate::live::Id::FrameGen, 0);
            crate::live::set_for_test(crate::live::Id::ScreenShared, 0);
            let mut presenter = Presenter::new(gpu, hwnd).unwrap();
            for (value, asked, shared) in [(0, 0, false), (2, 0, true), (2, 1, true), (0, 1, true), (0, 0, false)] {
                crate::live::set_for_test(crate::live::Id::FrameGen, value);
                crate::live::set_for_test(crate::live::Id::ScreenShared, asked);
                presenter.refresh_extent().unwrap();
                assert_eq!((presenter.screen_shared, presenter.images.is_empty()), (shared, false), "FRAME_GEN={value} SCREEN_SHARED={asked}");
            }
            for (id, value) in before {
                crate::live::set_for_test(id, value);
            }
            drop(presenter);
            DestroyWindow(hwnd);
        }
    }

    /// The interface over the scene: its colour as it is, the scene through what
    /// its alpha leaves.
    #[test]
    fn gpu_the_second_plane_goes_over_the_scene() {
        use vk::{AccessFlags2 as Access, ImageLayout as Layout, PipelineStageFlags2 as Stage};
        let gpu = Gpu::open().expect("Vulkan device");
        let image = |side| {
            let extent = vk::Extent3D { width: side, height: side, depth: 1 };
            Arc::new(crate::image::Image::new(&gpu, 28, vk::ImageType::TYPE_2D, extent, 1, 1, 1).unwrap())
        };
        // The interface is the larger one, as on the console.
        let (scene, over) = (image(4), image(8));
        let out = crate::memory::Buffer::new(&gpu, 64, crate::memory::Placement::Mapped).unwrap();
        let mut second = Over {
            draw: PresentDraw::new(gpu.clone(), scene.format, PresentFilter::Linear, Paint::Over).unwrap(),
            look: None,
            held: None,
        };
        let d = &gpu.device;
        unsafe {
            second.hold(&over).unwrap();
            let view = d.create_image_view(&vk::ImageViewCreateInfo::default().image(scene.image)
                .view_type(vk::ImageViewType::TYPE_2D).format(scene.format).subresource_range(color_range()), None).unwrap();
            let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None).unwrap();
            let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).unwrap()[0];
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
            scene.clear(cmd, [0.0, 0.8, 0.4, 1.0], false);
            over.clear(cmd, [0.2, 0.0, 0.0, 0.5], false);
            let turn = |from, to| {
                let barrier = [vk::ImageMemoryBarrier2::default().image(scene.image).subresource_range(color_range())
                    .old_layout(from).new_layout(to)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .src_stage_mask(Stage::ALL_COMMANDS).src_access_mask(Access::MEMORY_WRITE)
                    .dst_stage_mask(Stage::ALL_COMMANDS).dst_access_mask(Access::MEMORY_READ | Access::MEMORY_WRITE)];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&barrier));
            };
            turn(Layout::GENERAL, Layout::COLOR_ATTACHMENT_OPTIMAL);
            second.record(cmd, view, vk::Extent2D { width: 4, height: 4 });
            turn(Layout::COLOR_ATTACHMENT_OPTIMAL, Layout::GENERAL);
            let layer = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
            d.cmd_copy_image_to_buffer(cmd, scene.image, Layout::GENERAL, out.handle, &[vk::BufferImageCopy::default()
                .image_subresource(layer).image_extent(vk::Extent3D { width: 4, height: 4, depth: 1 })]);
            crate::copy_backing::barrier(d, cmd, Stage::COPY, Access::TRANSFER_WRITE, Stage::HOST, Access::HOST_READ);
            d.end_command_buffer(cmd).unwrap();
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
            let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            crate::copy_backing::submit(&gpu, &commands, fence).unwrap();
            d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
            let pixels = out.mapping().unwrap().as_ptr().cast::<[[u8; 4]; 16]>().read_unaligned();
            for pixel in pixels {
                for (got, want) in pixel.into_iter().zip([51u8, 102, 51, 255]) {
                    assert!(got.abs_diff(want) <= 1, "{pixel:?}");
                }
            }
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
            d.destroy_image_view(view, None);
        }
    }

    /// Each look on the card. With `OLDWOLF_LOOK_SHOTS`=folder `scene.rgba` there
    /// (1920x1080) is the picture, and `look-<n>.rgba` and the times come out.
    #[test]
    fn gpu_a_look_goes_on_the_scene() {
        use vk::{AccessFlags2 as Access, ImageLayout as Layout, PipelineStageFlags2 as Stage};
        let gpu = Gpu::open().expect("Vulkan device");
        let dir = std::env::var_os("OLDWOLF_LOOK_SHOTS").map(std::path::PathBuf::from);
        let (w, h) = if dir.is_some() { (1920u32, 1080u32) } else { (64, 36) };
        let bytes = (w * h * 4) as usize;
        let picture = dir.as_ref().map_or_else(|| [90u8, 120, 60, 255].repeat(bytes / 4), |d| std::fs::read(d.join("scene.rgba")).unwrap());
        let extent = vk::Extent3D { width: w, height: h, depth: 1 };
        let image = || Arc::new(crate::image::Image::new(&gpu, 28, vk::ImageType::TYPE_2D, extent, 1, 1, 1).unwrap());
        let (scene, target) = (image(), image());
        let buffer = || crate::memory::Buffer::new(&gpu, bytes as u64, crate::memory::Placement::Mapped).unwrap();
        let (from, out) = (buffer(), buffer());
        let mut drawn = Over {
            draw: PresentDraw::new(gpu.clone(), target.format, PresentFilter::Linear, Paint::Look).unwrap(),
            look: None,
            held: None,
        };
        let d = &gpu.device;
        let set = |id, v| crate::live::set_for_test(id, v);
        unsafe {
            from.mapping().unwrap().as_ptr().cast::<u8>().copy_from_nonoverlapping(picture.as_ptr(), bytes);
            drawn.hold(&scene).unwrap();
            let view = d.create_image_view(&vk::ImageViewCreateInfo::default().image(target.image)
                .view_type(vk::ImageViewType::TYPE_2D).format(target.format).subresource_range(color_range()), None).unwrap();
            let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None).unwrap();
            let times = d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(4), None).unwrap();
            let tick = gpu.instance.get_physical_device_properties(gpu.physical).limits.timestamp_period;
            let layer = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
            let whole = [vk::BufferImageCopy::default().image_subresource(layer).image_extent(extent)];
            for style in 0..6 {
                set(crate::live::Id::LookStyle, style);
                drawn.look = crate::look::now([w, h]);
                assert_eq!(drawn.look.is_some(), style != 0);
                let Some(look) = drawn.look else { continue };
                let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).unwrap()[0];
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
                d.cmd_reset_query_pool(cmd, times, 0, 4);
                // `Image` gives both their first layout here.
                scene.clear(cmd, [0.0; 4], false);
                target.clear(cmd, [0.0; 4], false);
                let all = |from, to| crate::copy_backing::barrier(d, cmd, Stage::ALL_COMMANDS, from, Stage::ALL_COMMANDS, to);
                all(Access::MEMORY_WRITE, Access::MEMORY_WRITE);
                d.cmd_copy_buffer_to_image(cmd, from.handle, scene.image, Layout::GENERAL, &whole);
                let turn = |from, to| {
                    let barrier = [vk::ImageMemoryBarrier2::default().image(target.image).subresource_range(color_range())
                        .old_layout(from).new_layout(to)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .src_stage_mask(Stage::ALL_COMMANDS).src_access_mask(Access::MEMORY_WRITE)
                        .dst_stage_mask(Stage::ALL_COMMANDS).dst_access_mask(Access::MEMORY_READ | Access::MEMORY_WRITE)];
                    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&barrier));
                };
                turn(Layout::GENERAL, Layout::COLOR_ATTACHMENT_OPTIMAL);
                d.cmd_write_timestamp2(cmd, Stage::ALL_COMMANDS, times, 0);
                // Many, so that the card is at its full clock; then the copy they take the place of.
                let rounds = if dir.is_some() { 200 } else { 1 };
                for _ in 0..rounds {
                    drawn.record(cmd, view, vk::Extent2D { width: w, height: h });
                    all(Access::MEMORY_WRITE, Access::MEMORY_READ | Access::MEMORY_WRITE);
                }
                d.cmd_write_timestamp2(cmd, Stage::ALL_COMMANDS, times, 1);
                turn(Layout::COLOR_ATTACHMENT_OPTIMAL, Layout::GENERAL);
                d.cmd_copy_image_to_buffer(cmd, target.image, Layout::GENERAL, out.handle, &whole);
                crate::copy_backing::barrier(d, cmd, Stage::COPY, Access::TRANSFER_WRITE, Stage::HOST, Access::HOST_READ);
                let corner = [vk::Offset3D::default(), vk::Offset3D { x: w as i32, y: h as i32, z: 1 }];
                let copy = [vk::ImageBlit::default().src_subresource(layer).dst_subresource(layer).src_offsets(corner).dst_offsets(corner)];
                all(Access::MEMORY_WRITE, Access::MEMORY_WRITE);
                d.cmd_write_timestamp2(cmd, Stage::ALL_COMMANDS, times, 2);
                for _ in 0..rounds {
                    d.cmd_blit_image(cmd, scene.image, Layout::GENERAL, target.image, Layout::GENERAL, &copy, vk::Filter::NEAREST);
                    all(Access::MEMORY_WRITE, Access::MEMORY_READ | Access::MEMORY_WRITE);
                }
                d.cmd_write_timestamp2(cmd, Stage::ALL_COMMANDS, times, 3);
                d.end_command_buffer(cmd).unwrap();
                let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
                crate::copy_backing::submit(&gpu, &[vk::CommandBufferSubmitInfo::default().command_buffer(cmd)], fence).unwrap();
                d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
                d.destroy_fence(fence, None);
                let mut at = [0u64; 4];
                d.get_query_pool_results(times, 0, &mut at, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).unwrap();
                let ms = |i: usize| (at[i + 1] - at[i]) as f32 * tick / 1e6 / rounds as f32;
                println!("look {style}: {:.3} ms, the copy {:.3} ms at {w}x{h}", ms(0), ms(2));
                let got = std::slice::from_raw_parts(out.mapping().unwrap().as_ptr().cast::<u8>(), bytes);
                if let Some(dir) = &dir {
                    std::fs::write(dir.join(format!("look-{style}.rgba")), got).unwrap();
                }
                let middle = &got[(h as usize / 2 * w as usize + w as usize / 2) * 4..][..4];
                assert!(dir.is_some() || middle[3] == 255 && middle[..3] != picture[..3] && middle[1] > 60 && middle[1] < 200, "{style} {middle:?} {look:?}");
            }
            set(crate::live::Id::LookStyle, 0);
            d.destroy_query_pool(times, None);
            d.destroy_command_pool(pool, None);
            d.destroy_image_view(view, None);
        }
    }

    #[test]
    fn present_draw_spirv_modules_parse_cleanly() {
        let vs = ash::util::read_spv(&mut std::io::Cursor::new(PRESENT_DRAW_VS))
            .expect("present draw vertex SPIR-V must be valid");
        let ps = ash::util::read_spv(&mut std::io::Cursor::new(PRESENT_DRAW_PS))
            .expect("present draw fragment SPIR-V must be valid");
        assert!(!vs.is_empty());
        assert!(!ps.is_empty());
        assert_eq!(vs[0], 0x0723_0203);
        assert_eq!(ps[0], 0x0723_0203);
    }

    #[test]
    fn fullscreen_triangle_uv_matches_vulkan_ndc_without_y_flip() {
        // Matches `vs_main`: uv = ((id & 1) * 2, id & 2), pos = uv * 2 - 1.
        let verts: [([f32; 2], [f32; 2]); 3] = [0u32, 1, 2].map(|id| {
            let u = ((id & 1) * 2) as f32;
            let v = (id & 2) as f32;
            ([u * 2.0 - 1.0, v * 2.0 - 1.0], [u, v])
        });
        // Check exact barycentric interpolation at all 4 Vulkan NDC screen corners:
        // top-left (-1,-1)->(0,0), top-right (1,-1)->(1,0), bottom-left (-1,1)->(0,1), bottom-right (1,1)->(1,1).
        let eval_uv = |x: f32, y: f32| {
            let w1 = (x + 1.0) / 4.0;
            let w2 = (y + 1.0) / 4.0;
            let w0 = 1.0 - w1 - w2;
            [
                w0 * verts[0].1[0] + w1 * verts[1].1[0] + w2 * verts[2].1[0],
                w0 * verts[0].1[1] + w1 * verts[1].1[1] + w2 * verts[2].1[1],
            ]
        };
        assert_eq!(eval_uv(-1.0, -1.0), [0.0, 0.0]);
        assert_eq!(eval_uv(1.0, -1.0), [1.0, 0.0]);
        assert_eq!(eval_uv(-1.0, 1.0), [0.0, 1.0]);
        assert_eq!(eval_uv(1.0, 1.0), [1.0, 1.0]);
    }
}
