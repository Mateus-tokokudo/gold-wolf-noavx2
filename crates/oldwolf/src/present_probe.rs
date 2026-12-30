use std::{path::Path, ptr, sync::Arc, time::Duration};

use anyhow::{Context, Result, ensure};
use ash::vk;
use windows_sys::Win32::{
    Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM},
    System::LibraryLoader::GetModuleHandleW,
    UI::WindowsAndMessaging::{
        AdjustWindowRectEx, CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW,
        IsIconic, PeekMessageW, RegisterClassW, ShowWindow, TranslateMessage, CW_USEDEFAULT,
        MSG, PM_REMOVE, SW_SHOWNORMAL, WM_CLOSE, WM_ERASEBKGND, WM_QUIT, WNDCLASSW, WS_CAPTION,
        WS_OVERLAPPED, WS_POPUP, WS_SYSMENU,
    },
};
use windows_sys::core::w;

use crate::{
    gpu::Gpu,
    memory::{Buffer, Placement},
    metrics::Sample,
    wsi::{Presenter, color_range},
};

const VS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_present_probe.vs.spv"));
const PS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_present_probe.ps.spv"));

pub(crate) fn run(external_pair: Option<(&Path, &Path)>) -> Result<()> {
    let window = Window::new()?;
    let gpu = Gpu::open()?;
    // SAFETY: the window outlives the presenter and this probe is the sole queue user.
    let mut presenter = unsafe { Presenter::new(gpu.clone(), window.0)? };
    let sources = external_pair
        .map(|(vertex, fragment)| -> Result<_> {
            Ok((
                std::fs::read(vertex).context("read menu vertex SPIR-V")?,
                std::fs::read(fragment).context("read menu fragment SPIR-V")?,
            ))
        })
        .transpose()?;
    let fixture = sources
        .as_ref()
        .map(|_| BlitFixture::new(gpu.clone()))
        .transpose()?;
    let pipeline = Pipeline::new(
        gpu.clone(),
        presenter.format,
        sources.as_ref(),
        fixture.as_ref(),
    )?;
    let readback = Buffer::new(&gpu, 64, Placement::Mapped)?;
    let device = &gpu.device;

    // SAFETY: pipeline and buffer are held for the entire draw and wait.
    unsafe {
        presenter.draw(|cmd, image, view, size| {
            pipeline.record(cmd, view, size, fixture.as_ref());
            let to_copy = image_barrier(
                image,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_READ,
            );
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&[to_copy]),
            );
            let texel = vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1),
                )
                .image_offset(vk::Offset3D {
                    x: size.width as i32 / 2,
                    y: size.height as i32 / 2,
                    z: 0,
                })
                .image_extent(vk::Extent3D {
                    width: 1,
                    height: 1,
                    depth: 1,
                });
            device.cmd_copy_image_to_buffer(
                cmd,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                readback.handle,
                &[texel],
            );
            let back = image_barrier(
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_READ,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            );
            let cpu = vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ);
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default()
                    .image_memory_barriers(&[back])
                    .memory_barriers(&[cpu]),
            );
        })?;
    }

    // SAFETY: host mapping refers to coherent storage and the draw fence passed.
    let actual = unsafe {
        readback
            .mapping()
            .context("color readback has no mapping")?
            .as_ptr()
            .cast::<[u8; 4]>()
            .read()
    };
    let target: [u8; 4] = if presenter.format == vk::Format::B8G8R8A8_UNORM {
        [191, 128, 64, 255]
    } else {
        [64, 128, 191, 255]
    };
    ensure!(
        actual
            .iter()
            .zip(target)
            .all(|(got, want)| got.abs_diff(want) <= 1),
        "Vulkan window center pixel {actual:?} expected {target:?}"
    );
    println!(
        "oldwolf verified presented center pixel | rgba_bytes={actual:?} | menu_blit_pair={}",
        fixture.is_some()
    );

    // Qualify the presentation lane under more than one buffer reuse.
    presenter.totals = Default::default();
    presenter.acquire_wall = Default::default();
    presenter.present_wall = Default::default();
    let sample = Sample::begin();
    for _ in 0..64 {
        unsafe {
            presenter
                .draw(|cmd, _, view, size| pipeline.record(cmd, view, size, fixture.as_ref()))?
        };
    }
    let times = presenter.totals;
    sample.print(
        "window-draw",
        times.batches,
        times.gpu,
        times.record,
        times.submit_wait,
    );
    println!(
        "oldwolf window pacing | acquire_wall_ms={:.3} present_wall_ms={:.3}",
        presenter.acquire_wall.as_secs_f64() * 1000.0,
        presenter.present_wall.as_secs_f64() * 1000.0
    );
    println!("oldwolf Vulkan presentation probe passed");
    Ok(())
}

fn image_barrier(
    image: vk::Image,
    before: vk::ImageLayout,
    after: vk::ImageLayout,
    src: vk::PipelineStageFlags2,
    read: vk::AccessFlags2,
    dst: vk::PipelineStageFlags2,
    write: vk::AccessFlags2,
) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .image(image)
        .subresource_range(color_range())
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .src_stage_mask(src)
        .src_access_mask(read)
        .dst_stage_mask(dst)
        .dst_access_mask(write)
        .old_layout(before)
        .new_layout(after)
}

struct Pipeline {
    gpu: Arc<Gpu>,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl Pipeline {
    fn new(
        gpu: Arc<Gpu>,
        format: vk::Format,
        sources: Option<&(Vec<u8>, Vec<u8>)>,
        fixture: Option<&BlitFixture>,
    ) -> Result<Self> {
        let (vertex_code, fragment_code, vertex_entry, fragment_entry) = sources
            .map_or((VS, PS, c"vs_main", c"ps_main"), |(vertex, fragment)| {
                (vertex.as_slice(), fragment.as_slice(), c"main", c"main")
            });
        let mut result = Self {
            gpu,
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
        };
        let device = &result.gpu.device;
        let vert = ash::util::read_spv(&mut std::io::Cursor::new(vertex_code))
            .context("read vertex SPIR-V")?;
        let frag = ash::util::read_spv(&mut std::io::Cursor::new(fragment_code))
            .context("read fragment SPIR-V")?;
        // SAFETY: module and pipeline parents are live; all parameter arrays
        // stay live for the call and temporary modules are released explicitly.
        unsafe {
            let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
            let range = [vk::PushConstantRange::default()
                .stage_flags(stages)
                .size(32)];
            let desc = vk::PipelineLayoutCreateInfo::default();
            result.layout = if let Some(fixture) = fixture {
                let sets = [
                    fixture.layout,
                    fixture.empty,
                    fixture.empty,
                    fixture.empty,
                    fixture.empty,
                    fixture.layout,
                ];
                device.create_pipeline_layout(
                    &desc.set_layouts(&sets).push_constant_ranges(&range),
                    None,
                )?
            } else {
                device.create_pipeline_layout(&desc, None)?
            };
            let vertex = device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vert), None)?;
            let fragment = match device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&frag), None)
            {
                Ok(module) => module,
                Err(error) => {
                    device.destroy_shader_module(vertex, None);
                    return Err(error).context("create present fragment module");
                }
            };
            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(vertex)
                    .name(vertex_entry),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(fragment)
                    .name(fragment_entry),
            ];
            let bindings = [vk::VertexInputBindingDescription::default().stride(36)];
            let attributes = [
                vk::VertexInputAttributeDescription::default()
                    .location(0)
                    .format(vk::Format::R32G32B32_SFLOAT),
                vk::VertexInputAttributeDescription::default()
                    .location(1)
                    .format(vk::Format::R32G32B32A32_SFLOAT)
                    .offset(12),
                vk::VertexInputAttributeDescription::default()
                    .location(2)
                    .format(vk::Format::R32G32_SFLOAT)
                    .offset(28),
            ];
            let vertex = vk::PipelineVertexInputStateCreateInfo::default();
            let vertex = if fixture.is_some() {
                vertex
                    .vertex_binding_descriptions(&bindings)
                    .vertex_attribute_descriptions(&attributes)
            } else {
                vertex
            };
            let input = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let raster = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .line_width(1.0);
            let samples = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let color = [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA)];
            let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&color);
            let dynamic = vk::PipelineDynamicStateCreateInfo::default()
                .dynamic_states(&[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR]);
            let formats = [format];
            let mut rendering =
                vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
            let info = vk::GraphicsPipelineCreateInfo::default()
                .layout(result.layout)
                .stages(&stages)
                .vertex_input_state(&vertex)
                .input_assembly_state(&input)
                .viewport_state(&viewport)
                .rasterization_state(&raster)
                .multisample_state(&samples)
                .color_blend_state(&blend)
                .dynamic_state(&dynamic)
                .push_next(&mut rendering);
            let compiled =
                device.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None);
            device.destroy_shader_module(stages[0].module, None);
            device.destroy_shader_module(stages[1].module, None);
            match compiled {
                Ok(pipelines) => result.pipeline = pipelines[0],
                Err((pipelines, error)) => {
                    for pipeline in pipelines {
                        device.destroy_pipeline(pipeline, None);
                    }
                    return Err(error).context("create Oldwolf present pipeline");
                }
            }
        }
        Ok(result)
    }

    unsafe fn record(
        &self,
        cmd: vk::CommandBuffer,
        view: vk::ImageView,
        size: vk::Extent2D,
        fixture: Option<&BlitFixture>,
    ) {
        let rect = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: size,
        };
        let color = [vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 1.0],
                },
            })];
        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: size.width as f32,
            height: size.height as f32,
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
            if let Some(fixture) = fixture {
                device.cmd_bind_vertex_buffers(cmd, 0, &[fixture.vertices.handle], &[0]);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.layout,
                    0,
                    &fixture.sets[..1],
                    &[],
                );
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.layout,
                    5,
                    &fixture.sets[1..],
                    &[],
                );
                device.cmd_push_constants(
                    cmd,
                    self.layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    &[0; 32],
                );
            }
            device.cmd_draw(cmd, 3, 1, 0, 0);
            device.cmd_end_rendering(cmd);
        }
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        unsafe {
            self.gpu.device.destroy_pipeline(self.pipeline, None);
            self.gpu.device.destroy_pipeline_layout(self.layout, None);
        }
    }
}

/// Resources for the two title shaders in the boot blit's captured ABI.
/// The vertices and uniform values here are synthetic verification inputs.
struct BlitFixture {
    gpu: Arc<Gpu>,
    vertices: Buffer,
    constants: Buffer,
    empty: vk::DescriptorSetLayout,
    layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    sets: Vec<vk::DescriptorSet>,
}

impl BlitFixture {
    fn new(gpu: Arc<Gpu>) -> Result<Self> {
        let vertices = Buffer::with_usage(
            &gpu,
            108,
            Placement::Mapped,
            vk::BufferUsageFlags::VERTEX_BUFFER,
        )?;
        let constants = Buffer::with_usage(
            &gpu,
            512,
            Placement::Mapped,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
        )?;
        let mut fixture = Self {
            gpu,
            vertices,
            constants,
            empty: vk::DescriptorSetLayout::null(),
            layout: vk::DescriptorSetLayout::null(),
            pool: vk::DescriptorPool::null(),
            sets: Vec::new(),
        };
        let device = &fixture.gpu.device;
        // Win10/Polaris's alignment is read from Vulkan. A second buffer
        // offset must be independently aligned even for this tiny fixture.
        let offset = fixture
            .gpu
            .properties
            .limits
            .min_uniform_buffer_offset_alignment
            .max(64);
        ensure!(
            offset + 48 <= 512,
            "menu fixture uniform alignment exceeds test allocation"
        );
        const DATA: [f32; 27] = [
            -1.0, -1.0, 0.0, 0.25, 0.5, 0.75, 1.0, 0.0, 0.0, 3.0, -1.0, 0.0, 0.25, 0.5, 0.75, 1.0,
            1.0, 0.0, -1.0, 3.0, 0.0, 0.25, 0.5, 0.75, 1.0, 0.0, 1.0,
        ];
        // SAFETY: these mapped buffers are new, in bounds and contain no in-flight work.
        unsafe {
            fixture
                .vertices
                .mapping()
                .context("map boot blit vertices")?
                .as_ptr()
                .cast::<[f32; 27]>()
                .write(DATA);
            let constants = fixture
                .constants
                .mapping()
                .context("map boot blit uniforms")?
                .as_ptr()
                .cast::<u8>();
            constants.write_bytes(0, 512);
            constants.add(32).cast::<[f32; 4]>().write([1.0; 4]);
            // The set at index 5 gives the guest descriptor byte offset, zero
            // for this fixture. The indexed CBV array at set 0 holds element 0.
            let bindings = [vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
            fixture.layout = device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            fixture.empty = device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default(),
                None,
            )?;
            let sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(2)];
            fixture.pool = device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(2)
                    .pool_sizes(&sizes),
                None,
            )?;
            fixture.sets = device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(fixture.pool)
                    .set_layouts(&[fixture.layout, fixture.layout]),
            )?;
            let buffers = [
                [vk::DescriptorBufferInfo::default()
                    .buffer(fixture.constants.handle)
                    .range(48)],
                [vk::DescriptorBufferInfo::default()
                    .buffer(fixture.constants.handle)
                    .offset(offset)
                    .range(48)],
            ];
            let writes = [0, 1].map(|i| {
                vk::WriteDescriptorSet::default()
                    .dst_set(fixture.sets[i])
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&buffers[i])
            });
            device.update_descriptor_sets(&writes, &[]);
        }
        Ok(fixture)
    }
}

impl Drop for BlitFixture {
    fn drop(&mut self) {
        // SAFETY: synchronous submit completed, and the pipeline layout was destroyed first.
        unsafe {
            self.gpu.device.destroy_descriptor_pool(self.pool, None);
            self.gpu
                .device
                .destroy_descriptor_set_layout(self.layout, None);
            self.gpu
                .device
                .destroy_descriptor_set_layout(self.empty, None);
        }
    }
}

pub(crate) struct Window(pub(crate) HWND);

unsafe extern "system" fn fixture_window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if message == WM_ERASEBKGND {
        // Vulkan owns the client area, including its background.
        return 1;
    }
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

impl Window {
    pub(crate) fn new() -> Result<Self> {
        Self::create(w!("STATIC"), w!("Oldwolf presentation probe"), WS_POPUP, 0, 0, 320, 180)
    }

    pub(crate) fn new_visible() -> Result<Self> {
        let class = w!("OldWolfVulkanFixture");
        let window_class = WNDCLASSW {
            lpfnWndProc: Some(fixture_window_proc),
            hInstance: unsafe { GetModuleHandleW(ptr::null()) },
            lpszClassName: class,
            ..Default::default()
        };
        // SAFETY: class and callback live for the lifetime of the process.
        ensure!(
            unsafe { RegisterClassW(&window_class) } != 0,
            "register graphics fixture window: {}",
            std::io::Error::last_os_error(),
        );
        let style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU;
        let mut rect = RECT { left: 0, top: 0, right: 960, bottom: 540 };
        // SAFETY: rect is live, and the style is the same one used below.
        ensure!(
            unsafe { AdjustWindowRectEx(&mut rect, style, 0, 0) } != 0,
            "size graphics fixture window: {}",
            std::io::Error::last_os_error(),
        );
        let window = Self::create(
            class,
            w!("OldWolf Vulkan Test Scene"),
            style,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            rect.right - rect.left,
            rect.bottom - rect.top,
        )?;
        // SAFETY: the window belongs to this thread.
        unsafe { ShowWindow(window.0, SW_SHOWNORMAL) };
        Ok(window)
    }

    fn create(
        class: *const u16,
        title: *const u16,
        style: u32,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
    ) -> Result<Self> {
        // SAFETY: class is registered, and both strings are NUL-terminated.
        let hwnd = unsafe {
            CreateWindowExW(
                0,
                class,
                title,
                style,
                x,
                y,
                width,
                height,
                ptr::null_mut(),
                ptr::null_mut(),
                GetModuleHandleW(ptr::null()),
                ptr::null(),
            )
        };
        ensure!(
            !hwnd.is_null(),
            "create probe window: {}",
            std::io::Error::last_os_error()
        );
        Ok(Self(hwnd))
    }

    pub(crate) fn show_until_closed(&self, mut present: impl FnMut() -> Result<()>) -> Result<()> {
        let mut msg = MSG::default();
        loop {
            // SAFETY: this is the thread that owns the fixture window.
            while unsafe { PeekMessageW(&mut msg, ptr::null_mut(), 0, 0, PM_REMOVE) } != 0 {
                if msg.message == WM_QUIT || (msg.hwnd == self.0 && msg.message == WM_CLOSE) {
                    return Ok(());
                }
                unsafe {
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }
            if unsafe { IsIconic(self.0) } == 0 {
                present()?;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}
impl Drop for Window {
    fn drop(&mut self) {
        unsafe { DestroyWindow(self.0) };
    }
}
