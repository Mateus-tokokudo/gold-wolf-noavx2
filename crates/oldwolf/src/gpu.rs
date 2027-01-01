use std::sync::{
    Arc, Mutex, OnceLock,
    atomic::{AtomicU64, Ordering::Relaxed},
};

use anyhow::{Context, Result, bail, ensure};
use ash::{Entry, Instance, vk};

/// Allocation count where proactive non-blocking reclaim kicks in so live
/// `vkAllocateMemory` objects stay well clear of the driver's limit (4096).
pub(crate) fn allocation_high_water(limit: u64) -> u64 {
    limit.saturating_mul(7) / 8
}

pub(crate) fn memory_log_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_GPU_MEMORY_LOG").is_none_or(|v| v != "0"))
}

pub(crate) fn validation_fixes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_VK_VALIDATION_FIXES").is_none_or(|v| v != "0"))
}

/// What shaders write, as a barrier's source. AMD's driver (25.8.1, RX 580)
/// takes no notice of `SHADER_STORAGE_WRITE` alone: whatever reads next,
/// shader, copy or indirect arguments, sees what was there before the write.
pub(crate) const SHADER_WRITES: vk::AccessFlags2 =
    vk::AccessFlags2::from_raw(vk::AccessFlags2::SHADER_WRITE.as_raw() | vk::AccessFlags2::SHADER_STORAGE_WRITE.as_raw());

pub(crate) struct Gpu {
    pub(crate) device: ash::Device,
    pub(crate) instance: Instance,
    pub(crate) physical: vk::PhysicalDevice,
    pub(crate) queue: vk::Queue,
    pub(crate) family: u32,
    /// A queue beside the main one, of a family without graphics, and that
    /// family: only for `core_memory::hot::own`.
    pub(crate) side: Option<(vk::Queue, u32)>,
    /// The next queue of that family: the title's compute queues with
    /// `SIDE_QUEUE`, under the submit lock of core memory.
    pub(crate) lanes: Option<(vk::Queue, u32)>,
    /// `SIDE_QUEUE` was on when the device was made: its images belong to
    /// both families, and only then may that queue use them.
    pub(crate) images_for_lanes: bool,
    pub(crate) properties: vk::PhysicalDeviceProperties,
    pub(crate) pipeline_cache_control: bool,
    pub(crate) null_descriptors: bool,
    pub(crate) faults: crate::fault::Reporter,
    address_messenger: Option<crate::fault::Messenger>,
    pub(crate) image_atomic64: bool,
    pub(crate) sampler_anisotropy: bool,
    pub(crate) dual_src_blend: bool,
    pub(crate) independent_blend: bool,
    pub(crate) depth_bounds: bool,
    pub(crate) depth_clamp: bool,
    pub(crate) depth_bias_clamp: bool,
    pub(crate) shader_resource_min_lod: bool,
    /// Geometry programs (the console's rectangle lists).
    pub(crate) geometry: bool,
    pub(crate) subgroup_size: u32,
    pub(crate) index_uint8: bool,
    pub(crate) indexed_indirect_count: bool,
    pub(crate) draw_indirect_first_instance: bool,
    /// D3D's mirror-once address mode.
    pub(crate) mirror_clamp: bool,
    /// Minimum and maximum sampler reduction.
    pub(crate) filter_minmax: bool,
    pub(crate) push_descriptors: Option<ash::khr::push_descriptor::Device>,
    pub(crate) eds3: Option<ash::ext::extended_dynamic_state3::Device>,
    pub(crate) eds3_caps: Eds3Caps,
    /// VK_AMD_buffer_marker, only with OLDWOLF_DRAW_MARKERS=1 (names the draw a GPU hang stops in).
    pub(crate) buffer_marker: Option<ash::amd::buffer_marker::Device>,
    /// VK_AMD_shader_info (enabled in tests or with OLDWOLF_SHADER_INFO=1) for driver VGPR/LDS/occupancy queries.
    pub(crate) shader_info: Option<ash::amd::shader_info::Device>,
    pub(crate) timestamp_bits: u32,
    pub(crate) timestamp_period: f32,
    pub(crate) host_alignment: Option<usize>,
    /// Sparse buffer binding on the main queue (core memory model only).
    pub(crate) sparse_binding: bool,
    /// Sparse residency buffers enabled (pages may stay unbound).
    pub(crate) sparse_residency: bool,
    pub(crate) memory: vk::PhysicalDeviceMemoryProperties,
    pub(crate) image_pool: Mutex<crate::image_memory::ImagePool>,
    pub(crate) local_buffer_pool: Mutex<crate::image_memory::LocalBufferPool>,
    /// First transitions of title images (core 2).
    pub(crate) births: crate::image::Births,
    /// Fragment shaders can write the stencil value.
    pub(crate) stencil_export: bool,
    /// Early tests before and after a program that writes depth (`OLDWOLF_PS_DEPTH_BOUND`).
    pub(crate) early_and_late: bool,
    pub(crate) depth_writer: crate::depth_write::Writer,
    pub(crate) buffer_views: crate::buffer_views::BufferViews,
    memory_budget: bool,
    /// The driver can be told not to take the whole screen for a window that covers it.
    pub(crate) full_screen_choice: bool,
    pub(crate) resting: Option<Resting>,
    allocations: [AllocationCounter; 9],
    budgeted_import_bytes: AtomicU64,
    device_allocations: AtomicU64,
    host_scratch_reserved: AtomicU64,
    nonlocal_admission: Mutex<()>,
    host_scratch_peak: AtomicU64,
    _loader: Option<Entry>,
}

/// Memory of the card that nobody uses for now (`OLDWOLF_PAGEABLE=1`).
///
/// On a full card Windows puts what is new into system memory, whatever lies
/// idle on the card. Told that a piece is worth nothing, it takes that one out
/// instead, contents and handles as they were (tools evict-1224: new
/// memory read at 93 GB/s instead of 11). So what rests counts as free.
pub(crate) struct Resting {
    device: ash::ext::pageable_device_local_memory::Device,
    /// All we have of the card's memory, by handle, and the sum.
    ours: Mutex<std::collections::HashMap<u64, u64>>,
    bytes: AtomicU64,
    /// What the driver counted besides, when it last counted all of ours.
    beside: AtomicU64,
    pub(crate) idle: AtomicU64,
}

impl Resting {
    /// Only for a dedicated allocation kept busy throughout the frame.
    pub(crate) fn prefer(&self, memory: vk::DeviceMemory) {
        // SAFETY: the owner holds the allocation and has not published it yet.
        unsafe { (self.device.fp().set_device_memory_priority_ext)(self.device.device(), memory, 1.0) };
    }

    /// Tells what `memory` is worth: nothing, or as much as all other.
    pub(crate) fn set(&self, memory: vk::DeviceMemory, bytes: u64, idle: bool) {
        // SAFETY: the caller keeps the memory.
        unsafe {
            (self.device.fp().set_device_memory_priority_ext)(self.device.device(), memory, if idle { 0.0 } else { 0.5 });
        }
        if idle {
            self.idle.fetch_add(bytes, Relaxed);
        } else {
            self.idle.fetch_sub(bytes, Relaxed);
        }
    }

    pub(crate) fn totals(&self) -> [u64; 3] {
        [self.bytes.load(Relaxed), self.beside.load(Relaxed), self.idle.load(Relaxed)]
    }

    /// What is in use of the card, from what the driver says is on it.
    /// `shared_room`: what Windows can still move into system memory.
    fn in_use(&self, on_card: u64, shared_room: u64) -> u64 {
        let ours = self.bytes.load(Relaxed);
        if on_card >= ours {
            self.beside.store(on_card - ours, Relaxed);
        }
        let all = ours + self.beside.load(Relaxed);
        all.saturating_sub(resting_free(all, on_card, self.idle.load(Relaxed), shared_room))
    }
}

/// How much of what rests counts as free. Windows makes room on the card by
/// moving it into the memory shared with the processor, so only what is out
/// already or fits there. On a PC with 16 GB that memory is full as well: 979
/// MiB rested, all counted as free, and the card refused 50 KiB for ever.
fn resting_free(all: u64, on_card: u64, idle: u64, shared_room: u64) -> u64 {
    idle.min(all.saturating_sub(on_card).saturating_add(shared_room))
}

/// `OLDWOLF_REST_NEEDS_ROOM=0`: all that rests counts as free, as before.
fn rest_needs_room() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_REST_NEEDS_ROOM").is_none_or(|v| v != "0"))
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Eds3Caps {
    pub(crate) polygon_mode: bool,
    pub(crate) sample_mask: bool,
    pub(crate) alpha_to_coverage: bool,
    pub(crate) color_blend_enable: bool,
    pub(crate) color_blend_equation: bool,
    pub(crate) color_write_mask: bool,
}

impl Eds3Caps {
    pub(crate) fn any(&self) -> bool {
        self.polygon_mode
            || self.sample_mask
            || self.alpha_to_coverage
            || self.color_blend_enable
            || self.color_blend_equation
            || self.color_write_mask
    }

    pub(crate) fn blend_full(&self) -> bool {
        self.color_blend_enable && self.color_blend_equation && self.color_write_mask
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AllocationKind {
    HostImport,
    MappedBuffer,
    LocalBuffer,
    Image,
    HostCopy,
    Scratch,
    ScratchHost,
    /// A core memory section import (`OLDWOLF_CORE_MEMORY=1`): the title's
    /// own committed pages, imported once. Not under the copy path's
    /// `HOST_IMPORT_LIMIT`: it creates no copy and its size is the title's.
    CoreImport,
    /// Compact indirect staging, never pooled with unrelated buffers.
    Guard,
}

#[derive(Default)]
struct AllocationCounter {
    live: AtomicU64,
    bytes: AtomicU64,
}

/// When the memory was last refused, in ms of `now_ms`. 0: never.
static LAST_REFUSED_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn now_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1
}

/// The graphics memory was asked for and refused in the last 3 seconds.
pub(crate) fn memory_refused_lately() -> bool {
    let last = LAST_REFUSED_MS.load(Relaxed);
    last != 0 && now_ms().saturating_sub(last) < 3000
}

impl Gpu {
    pub(crate) fn entry(&self) -> &Entry {
        self._loader.as_ref().expect("Vulkan loader")
    }

    pub(crate) fn open() -> Result<Arc<Self>> {
        Self::open_instance(false)
    }

    pub(crate) fn open_validated() -> Result<Arc<Self>> {
        Self::open_instance(true)
    }

    fn open_instance(validation: bool) -> Result<Arc<Self>> {
        // SAFETY: the loader remains alive until after the instance and device.
        let loader = unsafe { Entry::load() }.context("load the system Vulkan loader")?;
        let app = vk::ApplicationInfo::default()
            .application_name(c"Oldwolf")
            .api_version(vk::API_VERSION_1_3);
        let mut extensions = vec![ash::khr::surface::NAME.as_ptr(), ash::khr::win32_surface::NAME.as_ptr()];
        let surface_choices = unsafe { loader.enumerate_instance_extension_properties(None)? }.iter()
            .any(|ext| ext.extension_name_as_c_str().ok() == Some(ash::khr::get_surface_capabilities2::NAME));
        if surface_choices {
            extensions.push(ash::khr::get_surface_capabilities2::NAME.as_ptr());
        }
        let address_diagnostics = crate::fault::enabled()
            && unsafe { loader.enumerate_instance_extension_properties(None)? }.iter()
                .any(|ext| ext.extension_name_as_c_str().ok() == Some(ash::ext::debug_utils::NAME));
        if address_diagnostics {
            extensions.push(ash::ext::debug_utils::NAME.as_ptr());
        }
        let validation_layer = c"VK_LAYER_KHRONOS_validation";
        let layers = [validation_layer.as_ptr()];
        if validation {
            ensure!(unsafe { loader.enumerate_instance_layer_properties()? }.iter().any(
                |layer| layer.layer_name_as_c_str().ok() == Some(validation_layer)
            ), "VK_LAYER_KHRONOS_validation is unavailable (set VK_LAYER_PATH to the SDK Bin directory)");
        }
        let mut info = vk::InstanceCreateInfo::default()
            .application_info(&app)
            .enabled_extension_names(&extensions);
        if validation {
            info = info.enabled_layer_names(&layers);
        }
        // SAFETY: creation options and names are valid for this call.
        let instance =
            unsafe { loader.create_instance(&info, crate::heap::of_driver()) }.context("create Vulkan 1.3 instance")?;
        let messenger = address_diagnostics.then(|| crate::fault::Messenger::new(&loader, &instance)).flatten();
        match Self::open_device(&instance, messenger.is_some(), surface_choices) {
            Ok(mut gpu) => {
                gpu.address_messenger = messenger;
                gpu._loader = Some(loader);
                Ok(Arc::new(gpu))
            }
            Err(error) => {
                drop(messenger);
                // SAFETY: no device survived open_device.
                unsafe { instance.destroy_instance(crate::heap::of_driver()) };
                Err(error)
            }
        }
    }

    fn open_device(instance: &Instance, address_diagnostics: bool, surface_choices: bool) -> Result<Self> {
        let mut candidates = Vec::new();
        for physical in unsafe { instance.enumerate_physical_devices()? } {
            let props = unsafe { instance.get_physical_device_properties(physical) };
            if props.api_version < vk::API_VERSION_1_3 || props.device_type == vk::PhysicalDeviceType::CPU {
                continue;
            }
            let mut driver = vk::PhysicalDeviceDriverProperties::default();
            let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
            let mut query = vk::PhysicalDeviceProperties2::default()
                .push_next(&mut driver).push_next(&mut subgroup);
            unsafe { instance.get_physical_device_properties2(physical, &mut query) };
            if driver.driver_id == vk::DriverId::MESA_DOZEN {
                continue;
            }
            let polaris = props.vendor_id == 0x1002 && props.device_id == 0x67df;
            let discrete = props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
            candidates.push(((polaris, discrete), physical, props, driver, subgroup.subgroup_size));
        }
        candidates.sort_by_key(|candidate| std::cmp::Reverse(candidate.0));

        let mut rejected = Vec::new();
        for (_, physical, properties, driver, subgroup_size) in candidates {
            let name = properties.device_name_as_c_str()?.to_string_lossy();
            let driver_name = driver.driver_info_as_c_str()?.to_string_lossy();
            match Self::open_candidate(instance, physical, properties, subgroup_size, address_diagnostics, surface_choices) {
                Ok(gpu) => {
                    println!("oldwolf gpu {name} | {driver_name} | subgroup={subgroup_size} host-import={} push-descriptors={} eds3={}",
                        gpu.host_alignment.is_some(), gpu.push_descriptors.is_some(), gpu.eds3.is_some());
                    crate::loading::card(&name);
                    if first_rdna(properties.vendor_id, properties.device_id) {
                        PLAIN_TABLES.store(true, std::sync::atomic::Ordering::Relaxed);
                        println!("oldwolf gpu | RX 5000 series: UNIFORM_TABLES and BOUND_BASE_CLAMP stay off");
                    }
                    return Ok(gpu);
                }
                Err(error) => rejected.push(format!("{name}: {error:#}")),
            }
        }
        bail!("no compatible native Vulkan 1.3 GPU | {}", rejected.join(" | "));
    }

    fn open_candidate(instance: &Instance, physical: vk::PhysicalDevice,
        properties: vk::PhysicalDeviceProperties,
        subgroup_size: u32,
        address_diagnostics: bool,
        surface_choices: bool,
    ) -> Result<Self>
    {
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut features = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut f11)
            .push_next(&mut f12)
            .push_next(&mut f13);
        unsafe { instance.get_physical_device_features2(physical, &mut features) };
        let supported = features.features;
        let validation_fixes = validation_fixes();
        let shader_resource_min_lod = validation_fixes && supported.shader_resource_min_lod == vk::TRUE;
        let depth_bias_clamp = validation_fixes && supported.depth_bias_clamp == vk::TRUE;
        let depth_clamp = supported.depth_clamp == vk::TRUE
            && std::env::var_os("OLDWOLF_DEPTH_CLAMP").is_none_or(|v| v != "0");
        let device_scope = validation_fixes && f12.vulkan_memory_model_device_scope == vk::TRUE;
        let dual_src_blend = supported.dual_src_blend == vk::TRUE;
        let independent_blend = supported.independent_blend == vk::TRUE;
        if validation_fixes {
            eprintln!("oldwolf Vulkan features | depth_clamp={depth_clamp} depth_bias_clamp={depth_bias_clamp} resource_min_lod={shader_resource_min_lod} memory_model_device_scope={device_scope} dual_src_blend={dual_src_blend} independent_blend={independent_blend}");
        }
        let pipeline_cache_control = f13.pipeline_creation_cache_control == vk::TRUE;
        ensure!(
            supported.shader_int64 == vk::TRUE
                && supported.shader_uniform_buffer_array_dynamic_indexing == vk::TRUE
                && f12.buffer_device_address == vk::TRUE
                && f12.timeline_semaphore == vk::TRUE
                && f12.runtime_descriptor_array == vk::TRUE
                && f12.vulkan_memory_model == vk::TRUE
                && f13.synchronization2 == vk::TRUE
                && f13.dynamic_rendering == vk::TRUE,
            "Vulkan device needs shaderInt64, bufferDeviceAddress, timelineSemaphore, runtimeDescriptorArray, Vulkan memory model, synchronization2 and dynamicRendering",
        );
        let families =
            unsafe { instance.get_physical_device_queue_family_properties(physical) };
        let (family, queue_props) = families
            .iter()
            .enumerate()
            .find(|(_, p)| {
                p.queue_flags
                    .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
                    && p.timestamp_valid_bits != 0
            })
            .context("find a timestamp-capable graphics/compute queue")?;
        let family = family as u32;
        let side = families
            .iter()
            .position(|p| p.queue_flags.contains(vk::QueueFlags::COMPUTE) && !p.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .map(|i| i as u32);
        let extensions = unsafe { instance.enumerate_device_extension_properties(physical)? };
        let offers = |name: &std::ffi::CStr| extensions.iter().any(|ext| ext.extension_name_as_c_str().ok() == Some(name));
        let mut fault_feature = vk::PhysicalDeviceFaultFeaturesEXT::default();
        let device_fault = crate::fault::enabled() && offers(ash::ext::device_fault::NAME) && {
            let mut query = vk::PhysicalDeviceFeatures2::default().push_next(&mut fault_feature);
            unsafe { instance.get_physical_device_features2(physical, &mut query) };
            fault_feature.device_fault == vk::TRUE
        };
        let mut addresses = vk::PhysicalDeviceAddressBindingReportFeaturesEXT::default();
        let address_reporting = address_diagnostics && offers(ash::ext::device_address_binding_report::NAME) && {
            let mut query = vk::PhysicalDeviceFeatures2::default().push_next(&mut addresses);
            unsafe { instance.get_physical_device_features2(physical, &mut query) };
            addresses.report_address_binding == vk::TRUE
        };
        let external_host = extensions.iter().any(|ext| {
            ext.extension_name_as_c_str().ok() == Some(ash::ext::external_memory_host::NAME)
        });
        let push_descriptors = extensions.iter().any(|ext| {
            ext.extension_name_as_c_str().ok() == Some(ash::khr::push_descriptor::NAME)
        });
        let memory_budget = extensions.iter().any(|ext| {
            ext.extension_name_as_c_str().ok() == Some(ash::ext::memory_budget::NAME)
        });
        let has_eds3 = extensions.iter().any(|ext| {
            ext.extension_name_as_c_str().ok() == Some(ash::ext::extended_dynamic_state3::NAME)
        });
        let eds3_caps = if has_eds3 {
            let mut q3 = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default();
            let mut query = vk::PhysicalDeviceFeatures2::default().push_next(&mut q3);
            unsafe { instance.get_physical_device_features2(physical, &mut query) };
            Eds3Caps {
                polygon_mode: q3.extended_dynamic_state3_polygon_mode == vk::TRUE,
                sample_mask: q3.extended_dynamic_state3_sample_mask == vk::TRUE,
                alpha_to_coverage: q3.extended_dynamic_state3_alpha_to_coverage_enable == vk::TRUE,
                color_blend_enable: q3.extended_dynamic_state3_color_blend_enable == vk::TRUE,
                color_blend_equation: q3.extended_dynamic_state3_color_blend_equation == vk::TRUE,
                color_write_mask: q3.extended_dynamic_state3_color_write_mask == vk::TRUE,
            }
        } else {
            Eds3Caps::default()
        };
        let enable_eds3 = eds3_caps.any();
        let mut robustness = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        // Keep the legacy device feature chain for the existing pipeline cache.
        // nullDescriptor changes driver pipeline compilation (warm cache misses), so typed nulls
        // are opt-in; strict lifetime then pins the installed owner until the entry is overwritten.
        let null_descriptors = (crate::fault::strict_lifetime() && std::env::var_os("OLDWOLF_NULL_DESCRIPTORS").is_some_and(|v| v == "1"))
            || std::env::var_os("OLDWOLF_CLEAR_REPLACED_VIEWS").is_some_and(|v| v == "1");
        // A table slot the title empties reads zeros on the console. Here it kept the view it had
        // before, and a shader that found a light list there walked through another picture. The
        // empty views need no feature on AMD's own driver: `gpu_an_emptied_slot_reads_zeros` looks.
        let mut driver = vk::PhysicalDeviceDriverProperties::default();
        let mut query = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
        unsafe { instance.get_physical_device_properties2(physical, &mut query) };
        let amd = driver.driver_id == vk::DriverId::AMD_PROPRIETARY;
        let empty_views = std::env::var_os("OLDWOLF_EMPTY_VIEWS").is_some_and(|v| v == "1");
        let nulls = (null_descriptors || !amd && (empty_views || crate::direct::bindless::second_translation()))
            && extensions.iter().any(|ext| ext.extension_name_as_c_str().ok() == Some(ash::ext::robustness2::NAME))
            && {
                let mut query = vk::PhysicalDeviceFeatures2::default().push_next(&mut robustness);
                unsafe { instance.get_physical_device_features2(physical, &mut query) };
                robustness.null_descriptor == vk::TRUE
            };
        let mut robustness = vk::PhysicalDeviceRobustness2FeaturesEXT::default().null_descriptor(nulls);
        let null_descriptors = null_descriptors && nulls || empty_views && (amd || nulls);
        if empty_views {
            eprintln!("oldwolf empty views | on={null_descriptors}: a table slot the title empties reads zeros");
        }
        let mut uint8 = vk::PhysicalDeviceIndexTypeUint8FeaturesKHR::default();
        let index_uint8 = if extensions.iter().any(|ext| {
            ext.extension_name_as_c_str().ok() == Some(ash::ext::index_type_uint8::NAME)
        }) {
            let mut query = vk::PhysicalDeviceFeatures2::default().push_next(&mut uint8);
            unsafe { instance.get_physical_device_features2(physical, &mut query) };
            uint8.index_type_uint8 == vk::TRUE
        } else {
            false
        };
        let indexed_indirect_count = supported.multi_draw_indirect == vk::TRUE
            && f12.draw_indirect_count == vk::TRUE;
        let host_alignment = if external_host {
            let mut host = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
            let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut host);
            unsafe { instance.get_physical_device_properties2(physical, &mut props) };
            let align = usize::try_from(host.min_imported_host_pointer_alignment)?;
            ensure!(
                align.is_power_of_two(),
                "invalid imported host alignment {align}"
            );
            Some(align)
        } else {
            None
        };

        let mut atomic64 = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default();
        let image_atomic64 = crate::spirv::repair_gaps() && extensions.iter().any(|ext| {
            ext.extension_name_as_c_str().ok() == Some(ash::ext::shader_image_atomic_int64::NAME)
        }) && {
            let mut query = vk::PhysicalDeviceFeatures2::default().push_next(&mut atomic64);
            unsafe { instance.get_physical_device_features2(physical, &mut query) };
            atomic64.shader_image_int64_atomics == vk::TRUE
        };
        atomic64.sparse_image_int64_atomics = vk::FALSE;
        let pri = [1.0; 2];
        let two = side.is_some_and(|f| families[f as usize].queue_count >= 2 && families[f as usize].timestamp_valid_bits != 0);
        let queues: Vec<_> = std::iter::once((family, 1))
            .chain(side.map(|f| (f, 1 + usize::from(two))))
            .map(|(f, n)| vk::DeviceQueueCreateInfo::default().queue_family_index(f).queue_priorities(&pri[..n]))
            .collect();
        let mut extensions = vec![ash::khr::swapchain::NAME.as_ptr()];
        let mutable_swapchain = std::env::var_os("OLDWOLF_SWAPCHAIN_MUTABLE_FORMAT")
            .is_none_or(|value| value != "0") && offers(ash::khr::swapchain_mutable_format::NAME);
        if mutable_swapchain {
            extensions.push(ash::khr::swapchain_mutable_format::NAME.as_ptr());
        }
        let full_screen_choice = surface_choices && offers(ash::ext::full_screen_exclusive::NAME);
        if full_screen_choice {
            extensions.push(ash::ext::full_screen_exclusive::NAME.as_ptr());
        }
        eprintln!("oldwolf swapchain device extension | mutable_format={mutable_swapchain} full_screen_choice={full_screen_choice}");
        if device_fault { extensions.push(ash::ext::device_fault::NAME.as_ptr()); }
        if address_reporting { extensions.push(ash::ext::device_address_binding_report::NAME.as_ptr()); }
        if image_atomic64 {
            extensions.push(ash::ext::shader_image_atomic_int64::NAME.as_ptr());
        }
        if external_host {
            extensions.push(ash::ext::external_memory_host::NAME.as_ptr());
        }
        if push_descriptors {
            extensions.push(ash::khr::push_descriptor::NAME.as_ptr());
        }
        if memory_budget {
            extensions.push(ash::ext::memory_budget::NAME.as_ptr());
        }
        if index_uint8 {
            extensions.push(ash::ext::index_type_uint8::NAME.as_ptr());
        }
        if nulls {
            extensions.push(ash::ext::robustness2::NAME.as_ptr());
        }
        if enable_eds3 {
            extensions.push(ash::ext::extended_dynamic_state3::NAME.as_ptr());
        }
        let stencil_export = offers(ash::ext::shader_stencil_export::NAME);
        let early_and_late = (crate::direct::early_z::bounds_wanted() || crate::direct::early_z::both_enabled())
            && offers(ash::amd::shader_early_and_late_fragment_tests::NAME);
        if early_and_late {
            extensions.push(ash::amd::shader_early_and_late_fragment_tests::NAME.as_ptr());
        }
        let mut both_tests =
            vk::PhysicalDeviceShaderEarlyAndLateFragmentTestsFeaturesAMD::default().shader_early_and_late_fragment_tests(true);
        if stencil_export {
            extensions.push(ash::ext::shader_stencil_export::NAME.as_ptr());
        }
        let buffer_marker = std::env::var_os("OLDWOLF_DRAW_MARKERS").is_some_and(|v| v == "1")
            && offers(ash::amd::buffer_marker::NAME);
        if buffer_marker {
            extensions.push(ash::amd::buffer_marker::NAME.as_ptr());
        }
        let shader_info = (cfg!(test)
            || std::env::var_os("OLDWOLF_SHADER_INFO").is_some_and(|v| v == "1"))
            && offers(ash::amd::shader_info::NAME);
        if shader_info {
            extensions.push(ash::amd::shader_info::NAME.as_ptr());
        }
        let pageable = memory_budget
            && std::env::var_os("OLDWOLF_PAGEABLE").is_some_and(|v| v == "1")
            && offers(ash::ext::memory_priority::NAME)
            && offers(ash::ext::pageable_device_local_memory::NAME);
        if pageable {
            extensions.push(ash::ext::memory_priority::NAME.as_ptr());
            extensions.push(ash::ext::pageable_device_local_memory::NAME.as_ptr());
        }
        let mut priority = vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default().memory_priority(true);
        let mut movable =
            vk::PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT::default().pageable_device_local_memory(true);
        let sparse_binding = crate::guest::core_memory::enabled()
            && supported.sparse_binding == vk::TRUE
            && queue_props.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING);
        let sparse_residency = sparse_binding && supported.sparse_residency_buffer == vk::TRUE;
        let core = vk::PhysicalDeviceFeatures::default()
            .shader_int64(true)
            .shader_float64(supported.shader_float64 == vk::TRUE)
            .dual_src_blend(dual_src_blend)
            .independent_blend(independent_blend)
            .image_cube_array(supported.image_cube_array == vk::TRUE)
            .sample_rate_shading(supported.sample_rate_shading == vk::TRUE)
            .shader_storage_image_extended_formats(
                supported.shader_storage_image_extended_formats == vk::TRUE,
            )
            .shader_storage_image_multisample(supported.shader_storage_image_multisample == vk::TRUE)
            .shader_resource_min_lod(supported.shader_resource_min_lod == vk::TRUE)
            .depth_bounds(supported.depth_bounds == vk::TRUE)
            .depth_clamp(depth_clamp)
            .geometry_shader(supported.geometry_shader == vk::TRUE)
            .pipeline_statistics_query(supported.pipeline_statistics_query == vk::TRUE)
            .multi_draw_indirect(indexed_indirect_count)
            .draw_indirect_first_instance(supported.draw_indirect_first_instance == vk::TRUE)
            .robust_buffer_access(supported.robust_buffer_access == vk::TRUE)
            .sparse_binding(sparse_binding)
            .sparse_residency_buffer(sparse_residency)
            .sampler_anisotropy(supported.sampler_anisotropy == vk::TRUE)
            .depth_bias_clamp(depth_bias_clamp)
            .shader_resource_min_lod(shader_resource_min_lod)
            .shader_image_gather_extended(supported.shader_image_gather_extended == vk::TRUE)
            .shader_storage_image_write_without_format(
                supported.shader_storage_image_write_without_format == vk::TRUE,
            )
            .shader_storage_image_read_without_format(
                supported.shader_storage_image_read_without_format == vk::TRUE,
            )
            .shader_sampled_image_array_dynamic_indexing(
                supported.shader_sampled_image_array_dynamic_indexing == vk::TRUE,
            )
            .shader_storage_image_array_dynamic_indexing(
                supported.shader_storage_image_array_dynamic_indexing == vk::TRUE,
            )
            .texture_compression_bc(supported.texture_compression_bc == vk::TRUE)
            .vertex_pipeline_stores_and_atomics(supported.vertex_pipeline_stores_and_atomics == vk::TRUE)
            .fragment_stores_and_atomics(supported.fragment_stores_and_atomics == vk::TRUE)
            .shader_storage_buffer_array_dynamic_indexing(
                supported.shader_storage_buffer_array_dynamic_indexing == vk::TRUE,
            )
            .shader_uniform_buffer_array_dynamic_indexing(true);
        // Bindless tables for native shaders (`spirv`): partially bound,
        // updated after bind, indexed per lane.
        let (mirror_clamp, filter_minmax) = (
            f12.sampler_mirror_clamp_to_edge == vk::TRUE,
            f12.sampler_filter_minmax == vk::TRUE,
        );
        // Byte and short memory accesses of translated shaders.
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default()
            .storage_buffer16_bit_access(f11.storage_buffer16_bit_access == vk::TRUE);
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
            .timeline_semaphore(true)
            .storage_buffer8_bit_access(f12.storage_buffer8_bit_access == vk::TRUE)
            .draw_indirect_count(indexed_indirect_count)
            .buffer_device_address(true)
            .runtime_descriptor_array(true)
            .vulkan_memory_model(true)
            .vulkan_memory_model_device_scope(device_scope)
            .subgroup_broadcast_dynamic_id(validation_fixes && f12.subgroup_broadcast_dynamic_id == vk::TRUE)
            .descriptor_indexing(f12.descriptor_indexing == vk::TRUE)
            .descriptor_binding_partially_bound(f12.descriptor_binding_partially_bound == vk::TRUE)
            .descriptor_binding_sampled_image_update_after_bind(
                f12.descriptor_binding_sampled_image_update_after_bind == vk::TRUE,
            )
            .descriptor_binding_storage_image_update_after_bind(
                f12.descriptor_binding_storage_image_update_after_bind == vk::TRUE,
            )
            .descriptor_binding_storage_buffer_update_after_bind(
                f12.descriptor_binding_storage_buffer_update_after_bind == vk::TRUE,
            )
            .descriptor_binding_uniform_texel_buffer_update_after_bind(
                f12.descriptor_binding_uniform_texel_buffer_update_after_bind == vk::TRUE,
            )
            .descriptor_binding_storage_texel_buffer_update_after_bind(
                f12.descriptor_binding_storage_texel_buffer_update_after_bind == vk::TRUE,
            )
            .descriptor_binding_update_unused_while_pending(
                f12.descriptor_binding_update_unused_while_pending == vk::TRUE,
            )
            .shader_sampled_image_array_non_uniform_indexing(
                f12.shader_sampled_image_array_non_uniform_indexing == vk::TRUE,
            )
            .shader_storage_image_array_non_uniform_indexing(
                f12.shader_storage_image_array_non_uniform_indexing == vk::TRUE,
            )
            .shader_uniform_texel_buffer_array_dynamic_indexing(
                f12.shader_uniform_texel_buffer_array_dynamic_indexing == vk::TRUE,
            )
            .shader_storage_texel_buffer_array_dynamic_indexing(
                f12.shader_storage_texel_buffer_array_dynamic_indexing == vk::TRUE,
            )
            .shader_uniform_texel_buffer_array_non_uniform_indexing(
                f12.shader_uniform_texel_buffer_array_non_uniform_indexing == vk::TRUE,
            )
            .shader_storage_texel_buffer_array_non_uniform_indexing(
                f12.shader_storage_texel_buffer_array_non_uniform_indexing == vk::TRUE,
            )
            .sampler_mirror_clamp_to_edge(mirror_clamp)
            .sampler_filter_minmax(filter_minmax);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
            .synchronization2(true)
            .dynamic_rendering(true)
            .robust_image_access(f13.robust_image_access == vk::TRUE)
            .pipeline_creation_cache_control(pipeline_cache_control);
        let mut eds3_features = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default()
            .extended_dynamic_state3_polygon_mode(eds3_caps.polygon_mode)
            .extended_dynamic_state3_sample_mask(eds3_caps.sample_mask)
            .extended_dynamic_state3_alpha_to_coverage_enable(eds3_caps.alpha_to_coverage)
            .extended_dynamic_state3_color_blend_enable(eds3_caps.color_blend_enable)
            .extended_dynamic_state3_color_blend_equation(eds3_caps.color_blend_equation)
            .extended_dynamic_state3_color_write_mask(eds3_caps.color_write_mask);
        let mut info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&extensions)
            .enabled_features(&core)
            .push_next(&mut f11)
            .push_next(&mut f12)
            .push_next(&mut f13);
        if device_fault { info = info.push_next(&mut fault_feature); }
        if address_reporting { info = info.push_next(&mut addresses); }
        if index_uint8 {
            info = info.push_next(&mut uint8);
        }
        if enable_eds3 {
            info = info.push_next(&mut eds3_features);
        }
        if nulls {
            info = info.push_next(&mut robustness);
        }
        if image_atomic64 {
            info = info.push_next(&mut atomic64);
        }
        if early_and_late {
            info = info.push_next(&mut both_tests);
        }
        if pageable {
            info = info.push_next(&mut priority).push_next(&mut movable);
        }
        let device = unsafe { instance.create_device(physical, &info, crate::heap::of_driver()) }
            .context("create Vulkan device")?;
        let mut faults = crate::fault::Reporter::default();
        faults.extension = device_fault.then(|| ash::ext::device_fault::Device::new(instance, &device));
        if crate::fault::enabled() {
            eprintln!("oldwolf GPU fault diagnostics | device_fault={device_fault} vendor_binary={} address_binding={address_reporting}", fault_feature.device_fault_vendor_binary == vk::TRUE);
        }
        let queue = unsafe { device.get_device_queue(family, 0) };
        // SAFETY: made with the device, one of its family.
        let (side, lanes) = (
            side.map(|f| (unsafe { device.get_device_queue(f, 0) }, f)),
            side.filter(|_| two).map(|f| (unsafe { device.get_device_queue(f, 1) }, f)),
        );
        let push_descriptors =
            push_descriptors.then(|| ash::khr::push_descriptor::Device::new(instance, &device));
        let eds3 = enable_eds3
            .then(|| ash::ext::extended_dynamic_state3::Device::new(instance, &device));
        let buffer_marker = buffer_marker.then(|| ash::amd::buffer_marker::Device::new(instance, &device));
        let shader_info = shader_info.then(|| ash::amd::shader_info::Device::new(instance, &device));
        let resting = pageable.then(|| Resting {
            device: ash::ext::pageable_device_local_memory::Device::new(instance, &device),
            ours: Default::default(),
            bytes: AtomicU64::new(0),
            beside: AtomicU64::new(0),
            idle: AtomicU64::new(0),
        });
        let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
        let shared = memory.memory_heaps_as_slice().iter().filter(|heap| !heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL));
        if let Some(bytes) = shared.map(|heap| heap.size).max() {
            crate::image_memory::size_nonlocal_reserve(bytes);
        }
        let buffer_views = crate::buffer_views::BufferViews::new(&device, &memory, nulls || amd)?;
        Ok(Self {
            device,
            instance: instance.clone(),
            physical,
            queue,
            family,
            side,
            lanes,
            images_for_lanes: lanes.is_some() && crate::live::int(crate::live::Id::SideQueue) != 0,
            properties,
            pipeline_cache_control,
            null_descriptors,
            faults,
            address_messenger: None,
            image_atomic64,
            sampler_anisotropy: supported.sampler_anisotropy == vk::TRUE,
            dual_src_blend,
            independent_blend,
            depth_bounds: supported.depth_bounds == vk::TRUE,
            depth_clamp,
            depth_bias_clamp,
            shader_resource_min_lod,
            geometry: supported.geometry_shader == vk::TRUE,
            subgroup_size,
            index_uint8,
            indexed_indirect_count,
            draw_indirect_first_instance: supported.draw_indirect_first_instance == vk::TRUE,
            mirror_clamp,
            filter_minmax,
            push_descriptors,
            eds3,
            eds3_caps,
            buffer_marker,
            shader_info,
            timestamp_bits: queue_props.timestamp_valid_bits,
            timestamp_period: properties.limits.timestamp_period,
            host_alignment,
            sparse_binding,
            sparse_residency,
            memory,
            image_pool: Default::default(),
            local_buffer_pool: Default::default(),
            births: Default::default(),
            stencil_export,
            early_and_late,
            depth_writer: Default::default(),
            buffer_views,
            memory_budget,
            full_screen_choice,
            resting,
            allocations: Default::default(),
            budgeted_import_bytes: AtomicU64::new(0),
            device_allocations: AtomicU64::new(0),
            host_scratch_reserved: AtomicU64::new(0),
            nonlocal_admission: Mutex::new(()),
            host_scratch_peak: AtomicU64::new(0),
            _loader: None,
        })
    }

    pub(crate) fn format_supports_blend(&self, format: vk::Format) -> bool {
        if format == vk::Format::UNDEFINED {
            return false;
        }
        let props = unsafe {
            self.instance
                .get_physical_device_format_properties(self.physical, format)
        };
        props
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND)
    }

    pub(crate) unsafe fn allocate_memory(
        &self,
        info: &vk::MemoryAllocateInfo<'_>,
        kind: AllocationKind,
    ) -> Result<vk::DeviceMemory> {
        let bounded = crate::copy_backing::enabled() && matches!(kind, AllocationKind::HostImport);
        let bytes = info.allocation_size;
        let scratch_budget = crate::image_memory::scratch_budget();
        let heap = self.memory.memory_types[info.memory_type_index as usize].heap_index;
        let nonlocal = !self.memory.memory_heaps[heap as usize].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
        let _admission = (scratch_budget && nonlocal)
            .then(|| self.nonlocal_admission.lock().unwrap_or_else(|e| e.into_inner()));
        let short = || self.heap_room(heap).is_some_and(|room|
            room < crate::image_memory::nonlocal_reserve().saturating_add(bytes));
        if scratch_budget && nonlocal && short() {
            self.trim_memory_blocks();
            if !crate::image_memory::may_use_reserve(kind) && short() {
                return Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY).context("non-local heap reserve");
            }
        }
        let capped_scratch = scratch_budget && kind == AllocationKind::ScratchHost;
        if capped_scratch {
            let reserve = || self.host_scratch_reserved.fetch_update(Relaxed, Relaxed, |used| {
                used.checked_add(bytes).filter(|&total| total <= crate::image_memory::HOST_SCRATCH_LIMIT)
            });
            if reserve().is_err() {
                self.trim_memory_blocks();
                reserve().map_err(|_| vk::Result::ERROR_OUT_OF_HOST_MEMORY).context("host scratch limit")?;
            }
        }
        if bounded {
            self.budgeted_import_bytes.fetch_update(Relaxed, Relaxed, |used|
                used.checked_add(bytes).filter(|&next| next <= crate::copy_backing::HOST_IMPORT_LIMIT)
            ).map_err(|used| anyhow::anyhow!(
                "host import budget exceeded | live={used} requested={bytes} limit={}", crate::copy_backing::HOST_IMPORT_LIMIT
            ))?;
        }
        let limit = u64::from(self.properties.limits.max_memory_allocation_count);
        let pooled = crate::image_memory::shared_budget();
        let allocate = || {
            self.device_allocations.fetch_update(Relaxed, Relaxed, |live|
                (!pooled || live < limit).then_some(live + 1))
                .map_err(|_| vk::Result::ERROR_TOO_MANY_OBJECTS)?;
            let result = unsafe { self.device.allocate_memory(info, None) };
            if result.is_err() {
                self.device_allocations.fetch_sub(1, Relaxed);
            }
            result
        };
        if pooled && self.allocation_count() >= limit.min(900) {
            self.trim_memory_blocks();
        }
        let high_water = allocation_high_water(limit);
        if crate::image_memory::small_buffer_pool_on() && self.allocation_count() >= high_water {
            self.reclaim_idle_copies();
            self.trim_memory_blocks();
        }
        let mut allocated = allocate();
        if allocated.as_ref().is_err_and(|&err| crate::image_memory::allocation_pressure(err))
            && (crate::image_memory::shared_budget() || crate::image_memory::small_buffer_pool_on())
        {
            if crate::image_memory::small_buffer_pool_on() {
                self.reclaim_idle_copies();
            }
            self.trim_memory_blocks();
            allocated = allocate();
        }
        if capped_scratch && allocated.is_err() {
            self.host_scratch_reserved.fetch_sub(bytes, Relaxed);
        }
        if bounded && allocated.is_err() {
            self.budgeted_import_bytes.fetch_sub(bytes, Relaxed);
        }
        let memory = allocated.with_context(|| {
            if !bounded {
                self.report_memory("vkAllocateMemory");
            }
            format!(
                "vkAllocateMemory {kind:?} bytes={} type={}",
                info.allocation_size, info.memory_type_index,
            )
        })?;
        let stats = &self.allocations[kind as usize];
        stats.live.fetch_add(1, Relaxed);
        let live_bytes = stats.bytes.fetch_add(bytes, Relaxed) + bytes;
        if capped_scratch {
            self.host_scratch_peak.fetch_max(live_bytes, Relaxed);
        }
        if let Some(resting) = &self.resting
            && self.primary_vram().is_some_and(|(primary, _)| primary == heap)
        {
            if kind == AllocationKind::Guard {
                resting.prefer(memory);
            }
            resting.ours.lock().unwrap_or_else(|e| e.into_inner()).insert(vk::Handle::as_raw(memory), bytes);
            resting.bytes.fetch_add(bytes, Relaxed);
        }
        crate::copy_backing::local_allocated(self, info.memory_type_index, bytes);
        Ok(memory)
    }

    pub(crate) unsafe fn free_memory(
        &self,
        memory: vk::DeviceMemory,
        kind: AllocationKind,
        bytes: u64,
    ) {
        if let Some(resting) = &self.resting {
            let mut ours = resting.ours.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(bytes) = ours.remove(&vk::Handle::as_raw(memory)) {
                resting.bytes.fetch_sub(bytes, Relaxed);
            }
        }
        unsafe { self.device.free_memory(memory, None) };
        self.device_allocations.fetch_sub(1, Relaxed);
        if crate::image_memory::scratch_budget() && kind == AllocationKind::ScratchHost {
            self.host_scratch_reserved.fetch_sub(bytes, Relaxed);
        }
        if crate::copy_backing::enabled() && matches!(kind, AllocationKind::HostImport) {
            self.budgeted_import_bytes.fetch_sub(bytes, Relaxed);
        }
        let stats = &self.allocations[kind as usize];
        stats.live.fetch_sub(1, Relaxed);
        stats.bytes.fetch_sub(bytes, Relaxed);
    }

    /// Whether nobody, this thread included, holds a memory pool right now.
    pub(crate) fn pools_unlocked(&self) -> bool {
        use std::sync::TryLockError::WouldBlock;
        !matches!(self.local_buffer_pool.try_lock(), Err(WouldBlock))
            && !matches!(self.image_pool.try_lock(), Err(WouldBlock))
    }

    /// Lets idle copy buffers go. A pool asks for its blocks with itself
    /// locked, and a buffer that goes locks the pool to give its span back:
    /// from in there it would wait for itself for ever, so nothing goes then.
    fn reclaim_idle_copies(&self) {
        if self.pools_unlocked() {
            crate::copy_backing::try_reclaim_idle_buffers();
        }
    }

    pub(crate) fn trim_memory_blocks(&self) {
        // Allocation retries can originate inside either pool.
        if let Ok(mut buffers) = self.local_buffer_pool.try_lock() {
            buffers.trim(self);
        }
        if let Ok(mut images) = self.image_pool.try_lock() {
            images.trim(self);
        }
    }

    pub(crate) fn allocation_count(&self) -> u64 {
        self.device_allocations.load(Relaxed)
    }

    /// Bytes left in `heap` under the driver's budget (None without
    /// VK_EXT_memory_budget).
    pub(crate) fn heap_room(&self, heap: u32) -> Option<u64> {
        let (usage, budget) = self.heap_usage_and_budget(heap)?;
        Some(budget.saturating_sub(usage))
    }

    /// `(usage, budget)` in bytes for `heap`. The hot title pages live inside
    /// the headroom the others keep free, so what they hold is left out here:
    /// no image or copy has to give way for them.
    pub(crate) fn heap_usage_and_budget(&self, heap: u32) -> Option<(u64, u64)> {
        let (usage, budget) = self.driver_usage_and_budget(heap)?;
        let lent = crate::guest::core_memory::hot::lent();
        let here = lent != 0 && self.primary_vram().is_some_and(|(primary, _)| primary == heap);
        Some((if here { usage.saturating_sub(lent) } else { usage }, budget))
    }

    /// `(usage, budget)` as the driver counts them, via `VK_EXT_memory_budget`,
    /// without what rests ([`Resting`]).
    pub(crate) fn driver_usage_and_budget(&self, heap: u32) -> Option<(u64, u64)> {
        let now = self.raw_budgets()?;
        let (usage, budget) = (now.heap_usage[heap as usize], now.heap_budget[heap as usize]);
        match &self.resting {
            Some(resting) if self.primary_vram().is_some_and(|(primary, _)| primary == heap) => {
                let shared_room = self.memory.memory_heaps_as_slice().iter().enumerate()
                    .filter(|(_, heap)| !heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
                    .max_by_key(|(_, heap)| heap.size)
                    .filter(|_| rest_needs_room())
                    .map_or(u64::MAX, |(shared, _)| now.heap_budget[shared]
                        .saturating_sub(now.heap_usage[shared])
                        .saturating_sub(crate::image_memory::nonlocal_reserve()));
                Some((resting.in_use(usage, shared_room), budget))
            }
            _ => Some((usage, budget)),
        }
    }

    /// Unadjusted heap estimate. Does not identify resident allocations.
    pub(crate) fn raw_heap_budget(&self, heap: u32) -> Option<(u64, u64)> {
        let now = self.raw_budgets()?;
        Some((now.heap_usage[heap as usize], now.heap_budget[heap as usize]))
    }

    fn raw_budgets(&self) -> Option<vk::PhysicalDeviceMemoryBudgetPropertiesEXT<'static>> {
        if !self.memory_budget {
            return None;
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut info = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        unsafe { self.instance.get_physical_device_memory_properties2(self.physical, &mut info) };
        budget.p_next = std::ptr::null_mut();
        Some(budget)
    }

    /// Primary device-local `(heap_index, memory_type_index)` (largest VRAM heap).
    pub(crate) fn primary_vram(&self) -> Option<(u32, u32)> {
        let heaps = &self.memory.memory_heaps[..self.memory.memory_heap_count as usize];
        let types = &self.memory.memory_types[..self.memory.memory_type_count as usize];
        let (heap_idx, _) = heaps
            .iter()
            .enumerate()
            .filter(|(_, h)| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .max_by_key(|(_, h)| h.size)?;
        let ty_idx = types
            .iter()
            .enumerate()
            .find(|(_, t)| {
                t.heap_index == heap_idx as u32
                    && t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })?
            .0;
        Some((heap_idx as u32, ty_idx as u32))
    }

    pub(crate) fn host_scratch_peak(&self) -> u64 {
        self.host_scratch_peak.load(Relaxed)
    }

    pub(crate) fn allocation_bytes(&self, kind: AllocationKind) -> u64 {
        self.allocations[kind as usize].bytes.load(Relaxed)
    }

    pub(crate) fn allocation_live(&self, kind: AllocationKind) -> u64 {
        self.allocations[kind as usize].live.load(Relaxed)
    }

    pub(crate) fn image_pool_free_bytes(&self, memory_type: u32) -> u64 {
        self.image_pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .free_bytes(memory_type)
    }

    pub(crate) fn image_pool_can_fit(&self, memory_type: u32, bytes: u64, alignment: u64) -> bool {
        self.image_pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .can_fit(memory_type, bytes, alignment)
    }

    /// What the memory holds, at the first refusals and then ever more rarely: a card that
    /// stays full is asked thousands of times (200 MB of these lines in 3 minutes).
    pub(crate) fn report_memory(&self, operation: &str) {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if !operation.starts_with("periodic") {
            LAST_REFUSED_MS.store(now_ms(), Relaxed);
        }
        let n = N.fetch_add(1, Relaxed) + 1;
        if n > 8 && !n.is_power_of_two() {
            return;
        }
        let groups = self.allocations.each_ref().map(|stats| {
            (stats.live.load(Relaxed), stats.bytes.load(Relaxed))
        });
        eprintln!(
            "oldwolf Vulkan memory | n={n} {operation} live={} limit={} imports={:?} mapped={:?} buffers={:?} images={:?} host_copies={:?} scratch_local={:?} scratch_host={:?} (count, bytes)",
            self.allocation_count(),
            self.properties.limits.max_memory_allocation_count,
            groups[0], groups[1], groups[2], groups[3], groups[4], groups[5], groups[6],
        );
        if self.memory_budget {
            let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let mut info = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
            unsafe { self.instance.get_physical_device_memory_properties2(self.physical, &mut info) };
            for i in 0..self.memory.memory_heap_count as usize {
                eprintln!(
                    "oldwolf Vulkan heap | index={i} flags={:?} size={} usage={} budget={}",
                    self.memory.memory_heaps[i].flags,
                    self.memory.memory_heaps[i].size,
                    budget.heap_usage[i], budget.heap_budget[i],
                );
            }
        }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        self.births.retired(self, u64::MAX);
        let mut buffers = std::mem::take(self.local_buffer_pool.get_mut().unwrap_or_else(|e| e.into_inner()));
        buffers.trim(self);
        let pool = self.image_pool.get_mut().unwrap_or_else(|error| error.into_inner());
        let mut pool = std::mem::take(pool);
        // SAFETY: images hold this device alive. Only empty pool blocks remain.
        unsafe {
            pool.release_all(self);
            self.depth_writer.destroy(&self.device);
            self.buffer_views.destroy(&self.device);
            self.device.destroy_device(crate::heap::of_driver());
            drop(self.address_messenger.take());
            self.instance.destroy_instance(crate::heap::of_driver());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::resting_free;

    #[test]
    fn what_rests_is_free_only_where_windows_can_move_it() {
        const MIB: u64 = 1 << 20;
        // 32 GB of RAM: room for all of it, as before.
        assert_eq!(resting_free(7171 * MIB, 7171 * MIB, 1303 * MIB, 5000 * MIB), 1303 * MIB);
        // 16 GB, both full: nothing is free.
        assert_eq!(resting_free(7171 * MIB, 7171 * MIB, 979 * MIB, 0), 0);
        // Part of it is in system memory already, and 100 MiB more fit.
        assert_eq!(resting_free(7171 * MIB, 6771 * MIB, 979 * MIB, 100 * MIB), 500 * MIB);
        assert_eq!(resting_free(0, 7171 * MIB, 979 * MIB, u64::MAX), 979 * MIB);
    }
}

/// The card draws coloured squares on water with the programs of
/// `UNIFORM_TABLES` (RX 5700 XT, seen by a player and gone with the switch
/// off; the same squares on an RX 5600 XT). `BOUND_BASE_CLAMP` changes the
/// same table bases and nobody has looked at it on such a card.
static PLAIN_TABLES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn plain_tables() -> bool {
    PLAIN_TABLES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Navi 10, 14 and 12: RX 5300 to RX 5700 XT and their Pro and mobile forms.
fn first_rdna(vendor: u32, device: u32) -> bool {
    vendor == 0x1002 && matches!(device, 0x7310..=0x731f | 0x7340..=0x734f | 0x7360..=0x7362)
}

#[cfg(test)]
mod first_rdna_tests {
    #[test]
    fn only_the_rx_5000_series_is_meant() {
        for card in [0x731f, 0x7340, 0x7360] {
            assert!(super::first_rdna(0x1002, card));
        }
        // RX 580, Vega 64, RX 6800, RX 6600, RX 7600; another maker's number.
        for card in [0x67df, 0x687f, 0x73bf, 0x73ff, 0x7480] {
            assert!(!super::first_rdna(0x1002, card));
        }
        assert!(!super::first_rdna(0x10de, 0x731f));
    }
}
