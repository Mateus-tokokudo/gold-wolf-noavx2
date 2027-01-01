use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    ffi::c_void,
    mem::{offset_of, size_of},
    os::windows::io::{FromRawHandle, OwnedHandle},
    ptr,
    sync::{
        Arc, Mutex, RwLock, Weak,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use crate::{
    com::{self, HResult, Header, Iid, Ref, Table, This, guid},
    fence::{self, Fence},
    frame::Clock,
    gpu::Gpu,
    image::Image,
    memory::{Buffer, Placement},
    metrics::{self, QueueTimes, Sample},
    record::{BufferSpan, Packet, Recording},
    wsi::Presenter,
};
use anyhow::{Context, Result, bail, ensure};
use ash::vk;
use windows_sys::Win32::{
    Foundation::{WAIT_OBJECT_0, WAIT_TIMEOUT},
    System::Threading::{CreateEventW, WaitForSingleObject},
};

pub(crate) mod binding_validate;
pub(crate) mod bindless;
pub(crate) mod ambient;
#[cfg(test)]
mod clear_bench;
#[cfg(test)]
mod driver_try;
mod missed_reflections;
mod probe_rays;
pub(crate) mod skip;
mod root_writes;
mod root_bounds;
pub(crate) mod pack64;
pub(crate) mod gpu_fps;
pub(crate) mod vgpr_opt;
pub(crate) mod tiled_light_opt;
pub(crate) mod quad_shuffle_opt;
#[cfg(test)]
mod gpu_shader_proof;
pub(crate) mod labels;
pub(crate) mod checkpoints;
mod pass_input;
mod world_profile;
pub(crate) mod draw_markers;
pub(crate) mod early_z;
mod halves;
mod packed_fields;
mod descriptors;
mod native_tables;
pub(crate) mod graphics;
pub(crate) mod indirect_guard;
mod indirect;
mod octa_diag;
mod ray_diag;
pub(crate) mod value_diag;
mod net_diag;
pub(crate) mod shader_archive;
pub(crate) mod mesh;
pub(crate) mod pipeline;
mod extents;
mod live_ranges;
pub(crate) mod own_memory;
pub(crate) mod mip_events;
mod placed;
mod held;
mod reach;
mod ring;
mod spans;
mod spares;
mod shadow_bound;
mod table_image_trace;
mod writeback;
mod title_memory;
pub(crate) use title_memory::{cpu_access, service_window_paint};
pub(crate) mod sync_scope;
mod tails;
pub(crate) mod compute_files;
mod core2;

/// What the card has not finished, for the log, without waiting for anything.
pub(crate) fn unfinished_batch() -> String {
    core2::unfinished_batch()
}


/// For a command that only a queue with graphics knows. `true`: the segment
/// was for the one beside it, and is recorded again for the main one.
pub(crate) fn needs_main_queue() -> bool {
    core2::waits::back()
}

mod core_threads;
#[cfg(test)]
mod record_bench;
pub(crate) fn core2_enabled() -> bool {
    core2::enabled()
}

pub(crate) fn core_label_sched() -> bool {
    core_threads::core_label_sched() || core2::enabled()
}
mod root;
mod scheduler;

use scheduler::{Lane, Scheduler, Work};
mod transfer;
mod upload;
pub(crate) mod upscale;

pub(crate) use transfer::plane_texel_bytes;

pub(crate) const EXPORT: &str = "D3D12XboxCreateDevice";
pub(crate) static BASE_IID: Iid = guid(
    0x189819f1,
    0x1db6,
    0x4b57,
    [0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7],
);
const DEVICE11: Iid = guid(
    0x5405c344,
    0xd457,
    0x444e,
    [0xb4, 0xdd, 0x23, 0x66, 0xe4, 0x5a, 0xee, 0x39],
);
const QUEUE: Iid = guid(
    0x0ec870a6,
    0x5d7e,
    0x4c22,
    [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
);
const ALLOCATOR: Iid = guid(
    0x6102dee4,
    0xaf59,
    0x4b09,
    [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
);
const LIST: Iid = guid(
    0x5b160d0f,
    0xac1b,
    0x4185,
    [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
);
const RETAIL_LIST6: Iid = guid(
    0xc3827890,
    0x4024,
    0x474c,
    [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
);
const RESOURCE: Iid = guid(
    0x696442be,
    0xa72e,
    0x4059,
    [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
);
const HEAP: Iid = guid(
    0x8efb471d,
    0x616c,
    0x4f49,
    [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
);
const RESOURCE_HEAP: Iid = guid(
    0x6b3b2502,
    0x6e51,
    0x45b3,
    [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3],
);
const RTV_SIZE: u64 = 128;
const BUFFER_PLACEMENT_ALIGNMENT: u64 = 64 * 1024;
const VERSION: u32 = 0x0002_0004;
const DEVICE_REMOVED: HResult = 0x887a_0005u32 as i32;

#[repr(C)]
pub(crate) struct Device {
    header: Header,
    null_cbv: u64,
    inline_control: [u32; 16],
    gpu: Arc<Gpu>,
    native_queue: Mutex<NativeQueue>,
    queue_ingress: Mutex<VecDeque<(Arc<Lane>, Work)>>,
    removed: AtomicBool,
    clock: Clock,
    rtvs: Mutex<BTreeMap<u64, Option<descriptors::AttachmentSlot>>>,
    views: SpinRw<descriptors::Tables>,
    authored: Arc<descriptors::Authored>,
    descriptor_gate: Mutex<()>,
    buffers: RwLock<BTreeMap<u64, Weak<Buffer>>>,
    owned_min: AtomicU64,
    owned_max: AtomicU64,
    lut: Mutex<Option<Arc<pipeline::LutProgram>>>,
    /// Native compute programs by container hash (failures too).
    native: Mutex<std::collections::HashMap<[u8; 32], Result<Arc<bindless::NativeCompute>, String>>>,
    /// Native graphics pipelines by stream state (failures too).
    native_graphics: Mutex<std::collections::HashMap<[u8; 32], Result<Arc<graphics::native::NativeGraphics>, String>>>,
    /// Stream states whose programs wait for their first draw (`graphics::native::late`).
    late_graphics: Mutex<std::collections::HashMap<[u8; 32], Arc<graphics::native::late::LateGraphics>>>,
    /// Deduplicated Vulkan graphics pipeline handles (EDS 1/2/3).
    native_graphics_vk: Mutex<std::collections::HashMap<[u8; 32], Arc<graphics::native::VkGraphicsHandle>>>,
    /// Vertex and pixel programs by container hash, shared by the many
    /// pipeline states that use them (failures too).
    native_programs: Mutex<std::collections::HashMap<[u8; 32], Result<Arc<bindless::Prepared>, String>>>,
    graphics: Mutex<BTreeMap<graphics::Recipe, Arc<graphics::Program>>>,
    detile: Mutex<Option<Arc<placed::Kernel>>>,
    detile_tables: Mutex<placed::Tables>,
    copy_slabs: Mutex<placed::CopySlabs>,
    retile: Mutex<Option<Arc<placed::Kernel>>>,
    mesh: Mutex<Option<mesh::Runtime>>,
    pipeline_cache: Option<Arc<crate::pipeline_cache::SharedPipelineCache>>,
    compute_compiler: bindless::ComputeCompiler,
    placeholders: Arc<crate::image::Placeholders>,
    indirect_guard: Mutex<Option<indirect_guard::Runtime>>,
    live_guest_resources: Arc<live_ranges::LiveGuestResources>,
    address_images: Mutex<std::collections::BTreeMap<(u64, ResourceDesc), std::sync::Weak<GuestImageState>>>,
    address_images_gen: AtomicU64,
    gone_resident_targets: AtomicU64,
    reclaim_lock: Mutex<()>,
    ambient: ambient::AmbientState,
    probe_rays: probe_rays::State,
    missed_reflections: missed_reflections::State,
    core_threads: std::sync::OnceLock<Arc<core_threads::CoreThreads>>,
    core2: std::sync::OnceLock<Arc<core2::Core>>,
    pipe_break: graphics::pipe_break::PipeBreakCache,
}
const _: () = assert!(offset_of!(Device, gpu) == 0x58);

impl Drop for Device {
    fn drop(&mut self) {
        mip_events::unregister_device(self);
        if let Some(core) = self.core_threads.get() {
            core.shutdown();
        }
        if let Some(core) = self.core2.get() {
            core.shutdown();
        }
    }
}

#[repr(C)]
struct Allocator {
    header: Header,
    kind: u32,
    device: Ref<Device>,
    open_list: AtomicBool,
    /// List slot 148 memory, held until the allocator is reset.
    uploads: Mutex<Vec<upload::Upload>>,
}
const _: () = assert!(offset_of!(Allocator, kind) == 0x10);

#[repr(C)]
struct List {
    header: Header,
    kind: u32,
    // The title's inline packet writers use these limit pointers and later
    // scratch fields. Zero limits route every call to the retail vtable.
    limits: [u64; 5],
    inline_area: [u8; 0xa00],
    device: Ref<Device>,
    state: Mutex<ListState>,
}
const _: () = assert!(offset_of!(List, limits) == 0x18);
const _: () = assert!(offset_of!(List, device) >= 0x960);

struct ListState {
    allocator: Option<Ref<Allocator>>,
    commands: Vec<Command>,
    recorded: Option<Arc<RecordedList>>,
    label_trace_id: Option<u64>,
    uploads: Vec<upload::Upload>,
    roots: [root::Bound; 2],
    pipeline: Option<Ref<pipeline::Pipeline>>,
    graphics: graphics::State,
    bound_heaps: [Option<Ref<ViewHeap>>; 2],
    heaps_epoch: u32,
    vb_cache: spans::ListBufferCache,
    deferred: graphics::native::deferred::ListDraws,
    /// What `commands` use.
    holds: held::Holds,
    native_draws: u64,
    native_dispatches: u64,
    error: Option<HResult>,
    closed: bool,
}

struct RecordedList {
    commands: Vec<Command>,
    deferred: graphics::native::deferred::ListDraws,
    labels: Vec<(u64, usize, u64, usize)>,
    waits: Vec<usize>,
    origin_list: usize,
    label_trace_id: Option<u64>,
    _uploads: Vec<upload::Upload>,
    _held: held::ForCommands,
}

impl RecordedList {
    fn new(
        commands: Vec<Command>, uploads: Vec<upload::Upload>, origin_list: usize,
        label_trace_id: Option<u64>,
    ) -> Self {
        let mut labels: Vec<_> = if scheduler::prioritize_producers() || labels::trace_signal_origin() {
            commands.iter().enumerate().filter_map(|(index, command)| {
                if let Command::Write { address, value: Written::Value(value), bytes, .. } = *command
                    && command.label_signal()
                {
                    Some((address, index, value, bytes))
                } else {
                    None
                }
            }).collect()
        } else {
            Vec::new()
        };
        labels.sort_unstable();
        let waits = if scheduler::reachable_producers() {
            commands.iter().enumerate().filter_map(|(index, command)| {
                matches!(command, Command::WaitValue { .. }).then_some(index)
            }).collect()
        } else {
            Vec::new()
        };
        Self {
            commands,
            deferred: Default::default(),
            labels,
            waits,
            origin_list,
            label_trace_id,
            _uploads: uploads,
            _held: Default::default(),
        }
    }
}

impl Drop for RecordedList {
    fn drop(&mut self) {
        spares::give(std::mem::take(&mut self.commands));
        graphics::native::deferred::give_spares(std::mem::take(&mut self.deferred));
    }
}

impl std::ops::Deref for RecordedList {
    type Target = [Command];
    fn deref(&self) -> &[Command] {
        &self.commands
    }
}

impl ListState {
    fn close(&mut self, origin_list: usize) -> HResult {
        if let Some(id) = self.label_trace_id {
            eprintln!("oldwolf label lifecycle close | id={id} list={origin_list:#x} closed={} error={:x?} commands={}", self.closed, self.error, self.commands.len());
        }
        if self.closed {
            return com::FAIL;
        }
        self.closed = true;
        self.vb_cache.clear();
        self.graphics.closed();
        if self.native_draws != 0 {
            crate::status::NATIVE_DRAWS.fetch_add(std::mem::take(&mut self.native_draws), Ordering::Relaxed);
        }
        if self.native_dispatches != 0 {
            pipeline::flush_native_dispatches(std::mem::take(&mut self.native_dispatches));
        }
        // The call that failed is not among the commands. The others go on: the
        // signals of a list that was dropped whole are waited for for good
        // (run 1754).
        if let Some(error) = self.error.take() {
            static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 40 || n.is_power_of_two() {
                eprintln!("oldwolf list goes on without a failed call | n={n} error={error:#x} commands={}", self.commands.len());
            }
        }
        if !self.commands.is_empty() {
            let mut recorded = RecordedList::new(
                std::mem::take(&mut self.commands), std::mem::take(&mut self.uploads), origin_list,
                self.label_trace_id,
            );
            recorded.deferred = std::mem::take(&mut self.deferred);
            recorded._held = self.holds.take();
            self.recorded = Some(Arc::new(recorded));
        } else {
            self.deferred.clear();
        }
        if let Some(allocator) = &self.allocator {
            allocator.open_list.store(false, Ordering::Release);
        }
        com::OK
    }
}

impl Drop for ListState {
    fn drop(&mut self) {
        if let Some(id) = self.label_trace_id {
            eprintln!("oldwolf label lifecycle drop | id={id} closed={} recorded={}", self.closed, self.recorded.is_some());
        }
        if !self.closed {
            self.close(0);
        }
    }
}

struct Copy {
    src: Ref<Resource>,
    src_offset: u64,
    dst: Ref<Resource>,
    dst_offset: u64,
    size: u64,
    src_lease: Option<crate::guest::AddressLease>,
    dst_lease: Option<crate::guest::AddressLease>,
}

struct QueryWrite {
    dst: Ref<Resource>,
    offset: u64,
    count: u32,
    stride: u64,
    value: Written,
    lease: Option<crate::guest::AddressLease>,
}

impl QueryWrite {
    fn bytes(&self) -> u64 {
        u64::from(self.count) * self.stride
    }

    fn cpu_address(&self) -> Option<u64> {
        let base = match &self.dst.allocation {
            Allocation::GuestBuffer(buffer) => buffer.address,
            Allocation::Buffer(view) => view.mapping()?.as_ptr() as u64,
            _ => return None,
        };
        base.checked_add(self.offset)
    }

    fn store(&self, ticks: u64) {
        let Some(address) = self.cpu_address() else { return };
        let bytes = self.bytes();
        if title_memory::query_ranges()
            && !title_memory::authorize_cpu("ResolveQueryData", address, bytes, self.lease, true)
        {
            return;
        }
        let value = match self.value {
            Written::Value(value) => value,
            Written::GpuTimestamp => ticks,
            Written::SystemTimestamp => return,
        };
        // SAFETY: the destination resource and its original mapping are
        // retained, and the caller serializes title remaps through the batch.
        unsafe {
            for index in 0..u64::from(self.count) {
                let at = (address + index * self.stride) as *mut u64;
                at.write_volatile(value);
                if self.stride > 8 {
                    at.add(1).write_bytes(0, (self.stride / 8 - 1) as usize);
                }
            }
        }
        crate::guest::host_write_observed(address as usize, bytes as usize);
    }

    unsafe fn record_gpu(
        &self, recording: &mut Recording<'_>, device: &ash::Device, cmd: vk::CommandBuffer,
        timestamps: vk::QueryPool, query: u32, dst: &BufferView,
    ) -> Result<()> {
        use vk::AccessFlags2 as Access;
        let span = dst.span(0, self.bytes())?;
        unsafe {
            match self.value {
                Written::Value(0) => recording.fill_zero(span),
                Written::Value(value) => {
                    recording.transfer_access(span, Access::TRANSFER_WRITE, true);
                    let word = value.to_le_bytes();
                    let mut payload = vec![0; self.bytes().min(65536) as usize];
                    for row in payload.chunks_exact_mut(self.stride as usize) {
                        row[..8].copy_from_slice(&word);
                    }
                    // All supported nonzero results are one 64-bit word.
                    for offset in (0..self.bytes()).step_by(payload.len()) {
                        let len = (self.bytes() - offset).min(payload.len() as u64) as usize;
                        device.cmd_update_buffer(cmd, span.buffer(), span.offset() + offset, &payload[..len]);
                    }
                }
                Written::GpuTimestamp => {
                    recording.transfer_access(span, Access::TRANSFER_WRITE, true);
                    for index in 0..u64::from(self.count) {
                        device.cmd_copy_query_pool_results(cmd, timestamps, query, 1, span.buffer(),
                            span.offset() + index * 8, 8, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT);
                    }
                }
                Written::SystemTimestamp => {}
            }
        }
        Ok(())
    }
}

enum Command {
    Copy(Copy),
    PipelineSync(sync_scope::SyncScope),
    Dispatch(pipeline::Dispatch),
    /// Apart, like the draws: a list is an array of the largest of these (1,248
    /// bytes while this one lay in it), and most commands are draws.
    NativeDispatch(Box<pipeline::NativeDispatch>),
    NativeDraw(Box<graphics::native::NativeDraw>),
    /// Thin draw / mesh state in `RecordedList::deferred` (`CORE2_DEFER_DRAWS`).
    DeferredDraw(u32),
    Draw(Box<graphics::Draw>),
    ClearDepth {
        target: Arc<descriptors::Attachment>,
        value: vk::ClearDepthStencilValue,
        aspects: vk::ImageAspectFlags,
    },
    TextureTransfer(transfer::Transfer),
    ImageCopy(transfer::ImageCopy),
    Clear {
        target: Arc<descriptors::Attachment>,
        value: [f32; 4],
    },
    /// Bottom-of-pipe value write (list slots 71/72): stored once the
    /// batch has completed, which the synchronous submit waits for.
    Write { address: u64, value: Written, bytes: usize, lease: crate::guest::AddressLease },
    ResolveQueries(QueryWrite),
    /// `CopyMemoryToMemoryX`: title memory to title memory, done with the
    /// batch's writes once the GPU work before it has finished.
    CopyMemory { dst: u64, src: u64, bytes: usize, leases: [crate::guest::AddressLease; 2] },
    /// Bytes we made in place of a library of the title (core2 only).
    Own(Arc<own_memory::Own>),
    /// A frame for FSR in place of the title's own upscaler (core2 only).
    Upscale(Box<upscale::Upscale>),
    /// A command-list memory dependency. Copy mode resolves it at a
    /// submission cut on the CPU before the dependent prefix can record.
    WaitValue { address: u64, comparison: u32, reference: u64, wide: bool },
}

impl Command {
    fn native_dispatch(dispatch: pipeline::NativeDispatch) -> Self {
        Self::NativeDispatch(Box::new(dispatch))
    }

    fn validate_other_bindings(&self, device: &Device) -> bool {
        use binding_validate as validation;
        use vk::ImageUsageFlags as Usage;
        match self {
            Self::Copy(copy) => {
                let src = validation::check_buffer(device, &copy.src, copy.src_offset, copy.size, false,
                    "copy_src", "CopyBufferRegion", "source");
                let dst = validation::check_buffer(device, &copy.dst, copy.dst_offset, copy.size, true,
                    "copy_dst", "CopyBufferRegion", "destination");
                src && dst
            }
            Self::TextureTransfer(transfer) => transfer.validate(device),
            Self::ImageCopy(copy) => {
                let src = !validation::validate_bindings() || validation::check_image(
                    &copy.src, Usage::TRANSFER_SRC, "CopyTextureRegion", "source");
                let dst = validation::check_image(&copy.dst, Usage::TRANSFER_DST, "CopyTextureRegion", "destination");
                src && dst
            }
            Self::Clear { target, .. } | Self::ClearDepth { target, .. } => {
                validation::check_attachment(target, "Clear", 0)
            }
            Self::Draw(draw) => draw.validate_bindings(device),
            Self::Dispatch(dispatch) => dispatch.validate_bindings(device),
            _ => true,
        }
    }

    fn wait_load(address: u64, wide: bool) -> Option<u64> {
        let bytes = if wide { 8 } else { 4 };
        if address == 0 || !address.is_multiple_of(bytes) {
            return None;
        }
        // The kernel safely handles an unmapped or remapped address. A
        // protection query per poll can traverse a very large Win32 region.
        let mut value = [0; 8];
        crate::copy_backing::read(address, &mut value[..bytes as usize]).ok()?;
        Some(u64::from_le_bytes(value))
    }

    fn wait_read(address: u64, wide: bool) -> u64 {
        Self::wait_load(address, wide).unwrap_or(0)
    }

    fn wait_met(address: u64, comparison: u32, reference: u64, wide: bool) -> bool {
        address == 0 || Self::wait_load(address, wide).is_some_and(|value|
            Self::wait_value_matches(value, comparison, reference, wide))
    }

    fn wait_met_gpu(address: u64, comparison: u32, reference: u64, wide: bool) -> bool {
        if Self::wait_met(address, comparison, reference, wide) {
            return true;
        }
        labels::inflight_value(address)
            .is_some_and(|value| Self::wait_value_matches(value, comparison, reference, wide))
    }

    fn wait_value_matches(value: u64, comparison: u32, reference: u64, wide: bool) -> bool {
        let reference = if wide { reference } else { reference & 0xFFFF_FFFF };
        let value = if wide { value } else { value & 0xFFFF_FFFF };
        match comparison {
            1 => false,
            2 => value < reference,
            3 => value == reference,
            4 => value <= reference,
            5 => value > reference,
            6 => value != reference,
            7 => value >= reference,
            _ => true,
        }
    }

    fn label_signal(&self) -> bool {
        if !labels::enabled() {
            return false;
        }
        match *self {
            Self::Write { address, bytes, .. } => labels::intersects(address, bytes as u64),
            Self::CopyMemory { dst, bytes, .. } => labels::intersects(dst, bytes as u64),
            Self::Copy(ref copy) => copy.dst.guest_address().is_some_and(|base|
                labels::intersects(base + copy.dst_offset, copy.size)),
            _ => false,
        }
    }

}

#[derive(Clone, Copy)]
enum Written {
    Value(u64),
    GpuTimestamp,
    SystemTimestamp,
}

#[repr(C)]
struct Queue {
    header: Header,
    kind: u32,
    desc: QueueDesc,
    device: Ref<Device>,
    lane: Arc<Lane>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QueueDesc {
    kind: u32,
    priority: i32,
    flags: u32,
    nodes: u32,
}

#[repr(C)]
struct QueueDescX {
    kind: u32,
    flags: u32,
    engine_or_pipe: u32,
    queue: u32,
}

#[repr(C)]
struct ListDescX {
    kind: u32,
    flags: u32,
    nodes: u32,
    barrier_batch: u32,
}

#[repr(C)]
struct Resource {
    header: Header,
    device: Ref<Device>,
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    allocation: Allocation,
    _logical_range: Option<binding_validate::GuestResourceToken>,
}

enum Allocation {
    Buffer(BufferView),
    GuestBuffer(GuestBuffer),
    Image(Arc<Image>),
    DeferredImage(DeferredImage),
    /// Created on first use; read-only textures can be evicted and re-created.
    GuestImage {
        address: u64,
        state: Arc<GuestImageState>,
    },
    /// Placed read-only texture whose GPU Image lives in `placed::Texture`
    /// and is materialized on demand.
    LazyPlaced,
    /// Event-driven mip handle (`OLDWOLF_MIP_EVENTS`).
    MipHandle(u64),
    /// Event-driven loaded-texture resource object (`OLDWOLF_MIP_EVENTS=3`).
    LoadedHandle {
        handle: u64,
        image: Arc<Image>,
        _guard: mip_events::LoadedObjectGuard,
    },
}

static DEFERRED_TARGETS: AtomicU64 = AtomicU64::new(0);
static MATERIALIZED_TARGETS: AtomicU64 = AtomicU64::new(0);

struct DeferredImage {
    image: Mutex<Option<Arc<Image>>>,
    held: AtomicU64,
    gone: AtomicBool,
}

impl DeferredImage {
    fn new() -> Self {
        Self {
            image: Mutex::new(None),
            held: AtomicU64::new(1),
            gone: AtomicBool::new(false),
        }
    }

    fn hold(&self) {
        if self.held.fetch_add(1, Ordering::AcqRel) == 0 {
            self.gone.store(false, Ordering::Release);
        }
    }

    fn let_go(&self, device: &Device) {
        if self.held.fetch_sub(1, Ordering::AcqRel) != 1 {
            return;
        }
        self.gone.store(true, Ordering::Release);
        if self.image.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
            device.gone_resident_targets.fetch_add(1, Ordering::Release);
        }
    }
}

impl Drop for DeferredImage {
    fn drop(&mut self) {
        if self.image.get_mut().unwrap_or_else(|e| e.into_inner()).is_some() {
            MATERIALIZED_TARGETS.fetch_sub(1, Ordering::Relaxed);
        } else {
            DEFERRED_TARGETS.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

fn defer_targets() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::image_memory::scratch_budget()
        && *ENABLED.get_or_init(|| std::env::var_os("OLDWOLF_DEFER_TARGETS").is_none_or(|v| v != "0"))
}

/// What of the title's lies in a piece of its memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lies {
    /// A live texture and no live buffer.
    Textures,
    Buffer,
    /// Neither, as far as we know.
    Unknown,
}

/// The live buffers of the device made last.
static TITLE_BUFFERS: Mutex<Weak<live_ranges::LiveGuestResources>> = Mutex::new(Weak::new());

fn title_buffers() -> Arc<live_ranges::LiveGuestResources> {
    let buffers = Arc::default();
    *TITLE_BUFFERS.lock().unwrap_or_else(|e| e.into_inner()) = Arc::downgrade(&buffers);
    buffers
}

/// What lies in `[start, end)`, by the title's addresses.
pub(crate) fn lies_at(start: u64, end: u64) -> Lies {
    let buffers = TITLE_BUFFERS.lock().unwrap_or_else(|e| e.into_inner()).upgrade();
    let Some(buffers) = buffers else { return Lies::Unknown };
    if buffers.meets(start, end) {
        Lies::Buffer
    } else if placed::lies_in(start, end) {
        Lies::Textures
    } else {
        Lies::Unknown
    }
}

pub(crate) fn target_stats() -> (u64, u64) {
    (DEFERRED_TARGETS.load(Ordering::Relaxed), MATERIALIZED_TARGETS.load(Ordering::Relaxed))
}

/// Reclaims idle host-side upload arenas and command-list spares when memory is full.
pub(crate) fn reclaim_spare_host_buffers() -> u64 {
    upload::trim_all_idle_arenas().saturating_add(spares::clear())
}

pub(super) struct GuestImageState {
    pub(super) desc: ResourceDesc,
    image: Mutex<Option<Arc<Image>>>,
    gpu_written: AtomicBool,
    pub(super) lease: crate::guest::AddressLease,
    /// [`LOOK`] at the last command that named it: a barrier, a clear, a copy,
    /// an attachment or a new view. Not one that only samples it.
    named: AtomicU64,
    /// The same at the last time a shader was seen to sample it.
    sampled: AtomicU64,
    /// The title's own references to resources of it.
    held: AtomicU64,
    /// The title has let go of the last one. Views in its descriptor heaps hold
    /// the image on until it writes over them, which takes half a minute.
    gone: AtomicBool,
    /// [`LOOK`] at the last time it was drawn into, whatever
    /// `TARGETS_WAKE_ATTACHMENTS` says.
    attached: AtomicU64,
    /// Its image went because the memory was full, and its views show nothing.
    given_back: AtomicBool,
}

/// Targets that gave their images back and have new ones, for
/// [`Device::show_targets_again`].
static AGAIN: Mutex<Vec<std::sync::Weak<GuestImageState>>> = Mutex::new(Vec::new());
static ANY_AGAIN: AtomicBool = AtomicBool::new(false);
/// Since the start: targets whose images went because the memory was full, and
/// those of them that were wanted again.
static TARGETS_GIVEN_BACK: AtomicU64 = AtomicU64::new(0);
static TARGETS_BACK_AGAIN: AtomicU64 = AtomicU64::new(0);

/// Bytes of idle targets that go in one go: what is asked for is a few MiB, and
/// a picture that is not there any more has to be drawn again.
const IDLE_AT_ONCE: u64 = 512 << 20;

/// A target with an image, for [`choose_idle_targets`].
struct IdleTarget {
    from: u64,
    end: u64,
    /// [`LOOK`] at its last use.
    last: u64,
    rests: bool,
    bytes: u64,
}

/// Which targets lose their images for `most` bytes, the first to go in front:
/// those with a newer one in their place in title memory (what was in them is
/// gone for the title too), then those that rest (half a minute), then those
/// nobody used for 10 s. Small ones stay unless they are of the first kind: they
/// give next to nothing, and what lies in them for long (exposure, lists of
/// lights) is not drawn again.
fn choose_idle_targets(all: &[IdleTarget], look: u64, most: u64) -> Vec<usize> {
    // Used in this report or the one before: in use. The targets of one frame lie
    // over each other, and a report may begin between two of them.
    const IN_USE: u64 = 2;
    const STALE: u64 = 5;
    const SMALL: u64 = 1 << 20;
    let mut goes: Vec<(u8, u64, usize)> = all
        .iter()
        .enumerate()
        .filter_map(|(at, old)| {
            let ago = look.saturating_sub(old.last);
            if ago < IN_USE {
                return None;
            }
            let covered = old.end > old.from
                && all.iter().any(|new| new.last > old.last && new.from < old.end && old.from < new.end);
            let kind = if covered {
                0
            } else if old.bytes < SMALL {
                return None;
            } else if old.rests {
                1
            } else if ago >= STALE {
                2
            } else {
                return None;
            };
            Some((kind, old.last, at))
        })
        .collect();
    goes.sort_unstable();
    let mut bytes = 0;
    goes.into_iter()
        .take_while(|&(_, _, at)| {
            let more = bytes < most;
            bytes += all[at].bytes;
            more
        })
        .map(|(_, _, at)| at)
        .collect()
}

/// Counts the reports of core 2, one in about two seconds.
static LOOK: AtomicU64 = AtomicU64::new(0);

/// Targets that were wanted again after they had been let rest.
static WOKEN: AtomicU64 = AtomicU64::new(0);
/// Targets woken or kept awake specifically via `TARGETS_WAKE_ATTACHMENTS`.
static ATTACHMENTS_WOKEN: AtomicU64 = AtomicU64::new(0);
/// Targets the title let go of that views of ours still held.
static GONE: AtomicU64 = AtomicU64::new(0);

impl GuestImageState {
    fn hold(&self) {
        if self.held.fetch_add(1, Ordering::AcqRel) == 0 {
            self.gone.store(false, Ordering::Release);
        }
    }

    /// With the title's last reference the image rests at once: its next
    /// targets need the room now.
    fn let_go(&self, device: &Device) {
        if self.held.fetch_sub(1, Ordering::AcqRel) != 1 {
            return;
        }
        self.gone.store(true, Ordering::Release);
        let guard = self.image.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(image) = guard.as_ref() {
            device.gone_resident_targets.fetch_add(1, Ordering::Release);
            if crate::live::on(crate::live::Id::TargetsRest) && image.set_resting(true) {
                GONE.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn wake(image: &Image) {
        if image.rests() && image.set_resting(false) {
            WOKEN.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn last_use(&self) -> u64 {
        [&self.named, &self.sampled, &self.attached].map(|at| at.load(Ordering::Relaxed)).into_iter().max().unwrap_or(0)
    }

    /// Its views have to be put on its image.
    fn show_again(self: &Arc<Self>) {
        AGAIN.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(self));
        ANY_AGAIN.store(true, Ordering::Release);
    }

    /// A shader reaches it: if its image went, it gets another.
    pub(super) fn bring_back(self: &Arc<Self>, gpu: &Arc<Gpu>) {
        if self.given_back.load(Ordering::Relaxed)
            && let Err(error) = self.materialize(gpu)
        {
            bindless::note("target not back yet", format_args!("{error:#}"));
        }
    }

    /// An active RTV/DSV attachment used this image (`TARGETS_WAKE_ATTACHMENTS`).
    /// Lock-free when `image` is already held by `Attachment` or `named` is fresh.
    pub(super) fn touch_attachment(&self, image: Option<&Image>) {
        let look = LOOK.load(Ordering::Relaxed);
        if self.attached.load(Ordering::Relaxed) != look {
            self.attached.store(look, Ordering::Relaxed);
        }
        if !crate::live::on(crate::live::Id::TargetsWakeAttachments) {
            return;
        }
        let stale = self.named.load(Ordering::Relaxed) != look;
        if stale {
            self.named.store(look, Ordering::Relaxed);
        }
        if let Some(image) = image {
            if image.rests() && image.set_resting(false) {
                WOKEN.fetch_add(1, Ordering::Relaxed);
                ATTACHMENTS_WOKEN.fetch_add(1, Ordering::Relaxed);
            }
            return;
        }
        if stale
            && let Some(image) = self.image.lock().unwrap_or_else(|e| e.into_inner()).as_ref()
            && image.rests()
            && image.set_resting(false)
        {
            WOKEN.fetch_add(1, Ordering::Relaxed);
            ATTACHMENTS_WOKEN.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// A shader sampled it.
    pub(super) fn sampled(self: &Arc<Self>, gpu: &Arc<Gpu>) {
        self.bring_back(gpu);
        let look = LOOK.load(Ordering::Relaxed);
        if self.sampled.load(Ordering::Relaxed) == look {
            return;
        }
        self.sampled.store(look, Ordering::Relaxed);
        if let Some(image) = self.image.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            Self::wake(image);
        }
    }

    pub(super) fn materialize(self: &Arc<Self>, gpu: &Arc<Gpu>) -> Result<Arc<Image>> {
        let look = LOOK.load(Ordering::Relaxed);
        if self.named.load(Ordering::Relaxed) != look {
            self.named.store(look, Ordering::Relaxed);
        }
        {
            let guard = self.image.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = guard.as_ref() {
                Self::wake(existing);
                return Ok(existing.clone());
            }
        }
        let created = Arc::new(self.desc.native_image(gpu)?);
        let mut guard = self.image.lock().unwrap_or_else(|e| e.into_inner());
        let image = guard.get_or_insert(created).clone();
        if self.given_back.swap(false, Ordering::AcqRel) {
            TARGETS_BACK_AGAIN.fetch_add(1, Ordering::Relaxed);
            self.show_again();
        }
        Ok(image)
    }
}

pub(super) fn placed_alias_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_PLACED_ALIAS").is_none_or(|v| v != "0"))
}

struct GuestBuffer {
    address: u64,
    recent: Mutex<[Option<Arc<Buffer>>; 2]>,
    _registration: Option<binding_validate::GuestResourceToken>,
}

impl GuestBuffer {
    fn resolve(&self, gpu: &Arc<Gpu>, offset: u64, size: u64, owner: &'static str) -> Result<(Arc<Buffer>, u64)> {
        // Resolve against today's page mapping before retaining the import.
        // Pin the last two windows so repeating a copy does not import again.
        let (backing, relative) = crate::guest::buffer_at_for(gpu, self.address + offset, size, owner)?;
        if crate::guest::compact_imports() || crate::copy_backing::enabled() {
            return Ok((backing, relative));
        }
        let mut recent = self
            .recent
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        for slot in &mut *recent {
            if slot.as_ref().is_some_and(|b| b.is_dead()) {
                *slot = None;
            }
        }
        if recent[0]
            .as_ref()
            .is_some_and(|last| Arc::ptr_eq(last, &backing))
        {
            return Ok((backing, relative));
        }
        recent[1] = recent[0].replace(backing.clone());
        Ok((backing, relative))
    }

    fn purge_dead(&self) {
        let mut recent = self
            .recent
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        for slot in &mut *recent {
            if slot.as_ref().is_some_and(|b| b.is_dead()) {
                *slot = None;
            }
        }
    }
}

struct BufferView {
    backing: Arc<Buffer>,
    offset: u64,
    size: u64,
}

impl BufferView {
    fn span(&self, offset: u64, size: u64) -> Result<BufferSpan> {
        ensure!(
            offset.checked_add(size).is_some_and(|end| end <= self.size),
            "copy outside buffer view"
        );
        BufferSpan::new(&self.backing, self.offset + offset, size)
    }

    fn mapping(&self) -> Option<std::ptr::NonNull<c_void>> {
        let offset = usize::try_from(self.offset).ok()?;
        self.backing.coherent_address().map(|base| {
            // SAFETY: the view is contained in this persistent coherent mapping.
            unsafe { base.byte_add(offset) }
        })
    }
}

#[repr(C)]
struct ResourceHeap {
    header: Header,
    desc: HeapDesc,
    device: Ref<Device>,
    backing: Arc<Buffer>,
}

#[derive(Clone, Copy)]
#[repr(C)]
struct HeapDesc {
    size: u64,
    properties: HeapProperties,
    alignment: u64,
    flags: u32,
}

const _: () = assert!(size_of::<HeapDesc>() == 48);

impl Resource {
    fn buffer(&self) -> Option<&BufferView> {
        match &self.allocation {
            Allocation::Buffer(buffer) => Some(buffer),
            _ => None,
        }
    }

    fn buffer_size(&self) -> Option<u64> {
        match &self.allocation {
            Allocation::Buffer(view) => Some(view.size),
            Allocation::GuestBuffer(_) => Some(self.desc.width),
            Allocation::Image(_)
            | Allocation::DeferredImage(_)
            | Allocation::GuestImage { .. }
            | Allocation::LazyPlaced
            | Allocation::MipHandle(_)
            | Allocation::LoadedHandle { .. } => None,
        }
    }

    fn guest_address(&self) -> Option<u64> {
        match &self.allocation {
            Allocation::GuestBuffer(buffer) => Some(buffer.address),
            _ => None,
        }
    }

    #[cfg(test)]
    fn from_test_guest_buffer(device: &Ref<Device>, address: u64, bytes: u64) -> Ref<Self> {
        let mut ptr: This = ptr::null_mut();
        let hr = unsafe {
            output(
                Self {
                    _logical_range: None,
                    header: Header::new(&RESOURCE_METHODS),
                    device: device.clone(),
                    desc: ResourceDesc {
                        dimension: 1,
                        alignment: 0,
                        width: bytes,
                        height: 1,
                        depth_or_array_size: 1,
                        mip_levels: 1,
                        format: 0,
                        sample_count: 1,
                        sample_quality: 0,
                        layout: 1,
                        flags: 0,
                    },
                    heap: HeapProperties { kind: 2, cpu_pages: 0, pool: 0, creation_nodes: 1, visible_nodes: 1 },
                    heap_flags: 0,
                    allocation: Allocation::GuestBuffer(GuestBuffer {
                        address,
                        recent: Mutex::default(),
                        _registration: None,
                    }),
                },
                &mut ptr,
            )
        };
        assert_eq!(hr, com::OK);
        let res = unsafe { Ref::<Self>::borrow_raw(ptr) }.expect("guest resource ref");
        unsafe { com::release::<Self>(ptr) };
        res
    }

    /// The GPU reads these guest bytes in place from the direct title arena
    /// (what `GuestBuffer::resolve` picks first), not from a copy.
    fn arena_read(&self, offset: u64, size: u64) -> bool {
        match &self.allocation {
            Allocation::GuestBuffer(buffer) => buffer.address.checked_add(offset)
                .is_some_and(|at| crate::guest::arena_backing(&self.device.gpu, at, size).is_some()),
            _ => false,
        }
    }

    pub(super) fn guest_image_range(&self) -> Option<Option<std::ops::Range<u64>>> {
        match &self.allocation {
            Allocation::GuestImage { address, .. } => {
                let range = placed::console_texture(&self.desc)
                    .ok()
                    .map(|layout| *address..address.saturating_add(layout.size));
                Some(range)
            }
            _ => None,
        }
    }

    pub(super) fn purge_dead_guest_buffer(&self) {
        if let Allocation::GuestBuffer(buffer) = &self.allocation {
            buffer.purge_dead();
        }
    }

    fn address_lease(&self, offset: u64, bytes: u64) -> Option<crate::guest::AddressLease> {
        self.guest_address()?.checked_add(offset).map(|address| crate::guest::AddressLease::capture(address, bytes))
    }

    fn buffer_slice(&self, offset: u64, size: u64) -> Result<BufferView> {
        self.buffer_slice_for(offset, size, "resource buffer")
    }

    fn buffer_slice_for(&self, offset: u64, size: u64, owner: &'static str) -> Result<BufferView> {
        let length = self.buffer_size().context("resource is not a buffer")?;
        ensure!(
            size != 0 && offset.checked_add(size).is_some_and(|end| end <= length),
            "access is outside the buffer"
        );
        let (backing, offset) = match &self.allocation {
            Allocation::Buffer(view) => (view.backing.clone(), view.offset + offset),
            Allocation::GuestBuffer(buffer) => buffer.resolve(&self.device.gpu, offset, size, owner)?,
            Allocation::Image(_)
            | Allocation::DeferredImage(_)
            | Allocation::GuestImage { .. }
            | Allocation::LazyPlaced
            | Allocation::MipHandle(_)
            | Allocation::LoadedHandle { .. } => {
                unreachable!("validated buffer dimension")
            }
        };
        Ok(BufferView {
            backing,
            offset,
            size,
        })
    }

    fn is_target_gone(&self) -> bool {
        match &self.allocation {
            Allocation::GuestImage { state, .. } => state.gone.load(Ordering::Acquire),
            Allocation::DeferredImage(deferred) => deferred.gone.load(Ordering::Acquire),
            _ => false,
        }
    }

    pub(super) fn guest_state_ptr(&self) -> Option<usize> {
        match &self.allocation {
            Allocation::GuestImage { state, .. } => Some(Arc::as_ptr(state).addr()),
            _ => None,
        }
    }

    fn try_image(&self) -> Result<Option<Arc<Image>>> {
        if let Allocation::DeferredImage(deferred) = &self.allocation {
            let mut resident = deferred.image.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = &*resident {
                return Ok(Some(existing.clone()));
            }
            let created = Arc::new(self.desc.native_image(&self.device.gpu)?);
            *resident = Some(created.clone());
            DEFERRED_TARGETS.fetch_sub(1, Ordering::Relaxed);
            MATERIALIZED_TARGETS.fetch_add(1, Ordering::Relaxed);
            return Ok(Some(created));
        }
        Ok(self.image())
    }

    fn image(&self) -> Option<Arc<Image>> {
        match &self.allocation {
            Allocation::DeferredImage(_) => self.try_image().ok().flatten(),
            Allocation::Image(image) | Allocation::LoadedHandle { image, .. } => Some(image.clone()),
            Allocation::GuestImage { state, .. } => {
                match state.materialize(&self.device.gpu) {
                    Ok(image) => Some(image),
                    Err(error) => {
                        static FAILS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                        let n = FAILS.fetch_add(1, Ordering::Relaxed) + 1;
                        if n <= 4 || n.is_power_of_two() {
                            eprintln!("oldwolf address image allocation failed | n={n} {error:#}");
                        }
                        None
                    }
                }
            }
            Allocation::LazyPlaced
            | Allocation::MipHandle(_)
            | Allocation::Buffer(_)
            | Allocation::GuestBuffer(_) => None,
        }
    }

    fn mark_guest_gpu_written(&self) {
        if let Allocation::GuestImage { state, .. } = &self.allocation {
            state.gpu_written.store(true, Ordering::Release);
        }
    }

    fn is_guest_gpu_written(&self) -> bool {
        matches!(
            &self.allocation,
            Allocation::GuestImage { state, .. } if state.gpu_written.load(Ordering::Acquire)
        )
    }

    fn is_guest_writable(&self) -> bool {
        matches!(
            &self.allocation,
            Allocation::GuestImage { state, .. } if state.desc.flags & 7 != 0
        )
    }

    fn guest_backing_format(&self) -> u32 {
        match &self.allocation {
            Allocation::GuestImage { state, .. } => state.desc.format,
            _ => self.desc.format,
        }
    }

    fn clear_guest_image(&self) {
        if let Allocation::GuestImage { state, .. } = &self.allocation {
            *state.image.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
    }

    fn color(&self) -> Option<Arc<Image>> {
        self.image()
            .filter(|image| image.aspect == vk::ImageAspectFlags::COLOR)
    }

    pub(super) fn touch_attachment(&self, image: Option<&Image>) {
        if let Allocation::GuestImage { state, .. } = &self.allocation {
            state.touch_attachment(image);
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
struct ViewHeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RetailViewHeapDesc {
    desc: ViewHeapDesc,
    address: u64,
    bytes: u64,
}

const _: () = {
    assert!(offset_of!(RetailViewHeapDesc, address) == 0x10);
    assert!(offset_of!(RetailViewHeapDesc, bytes) == 0x18);
    assert!(size_of::<RetailViewHeapDesc>() == 0x20);
};

#[repr(C)]
struct ViewHeap {
    header: Header,
    draw_tables: Option<Arc<native_tables::Pool>>,
    desc: ViewHeapDesc,
    start: u64,
    device: Ref<Device>,
    _storage: Option<Box<[u64]>>,
    queued_roots: std::sync::atomic::AtomicU32,
}

impl Drop for ViewHeap {
    fn drop(&mut self) {
        let _descriptor_gate = self.device.descriptor_mutation();
        let mut views = self.device.views.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(self.desc.kind, 2 | 3) {
            let mut rtvs = self.device.rtvs.lock().unwrap_or_else(|e| e.into_inner());
            for i in 0..self.desc.count {
                rtvs.remove(&(self.start + u64::from(i) * RTV_SIZE));
                graphics::targets::written(self.start + u64::from(i) * RTV_SIZE);
            }
        }
        views.unregister(self.start);
    }
}

#[repr(C)]
struct PresentPlane {
    frame_token: u64,
    count: u32,
    resources: *const This,
    source_rects: *const c_void,
    destination: *const c_void,
    color_space: u32,
    scale_filter: u32,
    extended_count: u32,
    extended: *const c_void,
    flags: u32,
}
// D3D12XBOX_PRESENT_PLANE_PARAMETERS; the second plane starts there.
const _: () = assert!(size_of::<PresentPlane>() == 72);

#[repr(C)]
#[derive(Clone, Copy)]
struct HeapProperties {
    kind: u32,
    cpu_pages: u32,
    pool: u32,
    creation_nodes: u32,
    visible_nodes: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct ResourceDesc {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
}
const _: () = assert!(size_of::<ResourceDesc>() == 56);

impl ResourceDesc {
    pub(super) fn from_words(words: &[u32; 14]) -> Self {
        Self {
            dimension: words[0],
            alignment: u64::from(words[2]) | (u64::from(words[3]) << 32),
            width: u64::from(words[4]) | (u64::from(words[5]) << 32),
            height: words[6],
            depth_or_array_size: words[7] as u16,
            mip_levels: (words[7] >> 16) as u16,
            format: words[8],
            sample_count: words[9],
            sample_quality: words[10],
            layout: words[11],
            flags: words[12],
        }
    }

    pub(super) fn to_words(&self) -> [u32; 14] {
        [
            self.dimension,
            0,
            self.alignment as u32,
            (self.alignment >> 32) as u32,
            self.width as u32,
            (self.width >> 32) as u32,
            self.height,
            u32::from(self.depth_or_array_size) | (u32::from(self.mip_levels) << 16),
            self.format,
            self.sample_count,
            self.sample_quality,
            self.layout,
            self.flags,
            0,
        ]
    }

    fn image_geometry(&self) -> Result<(vk::ImageType, vk::Extent3D, u32, u32)> {
        let kind = match self.dimension {
            2 => vk::ImageType::TYPE_1D,
            3 => vk::ImageType::TYPE_2D,
            4 => vk::ImageType::TYPE_3D,
            _ => bail!("unsupported native image dimension {}", self.dimension),
        };
        let volume = kind == vk::ImageType::TYPE_3D;
        let depth_or_layers = u32::from(self.depth_or_array_size);
        let extent = vk::Extent3D {
            width: u32::try_from(self.width)?,
            height: self.height,
            depth: if volume { depth_or_layers } else { 1 },
        };
        let levels = if self.mip_levels == 0 {
            u32::BITS
                - extent
                    .width
                    .max(extent.height)
                    .max(extent.depth)
                    .leading_zeros()
        } else {
            u32::from(self.mip_levels)
        };
        Ok((kind, extent, levels, if volume { 1 } else { depth_or_layers }))
    }

    pub(super) fn image_meta(&self, gpu: &Gpu) -> Result<crate::image::ImageMeta> {
        let (kind, extent, levels, layers) = self.image_geometry()?;
        crate::image::ImageMeta::validate(
            gpu,
            self.format,
            kind,
            extent,
            levels,
            layers,
            self.flags,
            self.sample_count,
        )
    }

    pub(super) fn native_image(&self, gpu: &Arc<Gpu>) -> Result<Image> {
        let (kind, extent, levels, layers) = self.image_geometry()?;
        let mut image = Image::with_samples(
            gpu,
            self.format,
            kind,
            extent,
            levels,
            layers,
            self.flags,
            self.sample_count,
        )?;
        image.expect_birth();
        Ok(image)
    }
}

// Every type below begins with Header and owns one static vtable.
macro_rules! interface {
    ($type:ty, $table:ident, $($iid:expr),+) => {
        unsafe impl com::Object for $type {
            const IIDS: &'static [Iid] = &[$($iid),+];
            fn matches_table(table: *const *const ()) -> bool {
                table == $table.0.as_ptr()
            }
        }
    }
}
interface!(Device, DEVICE_METHODS, DEVICE11, BASE_IID);
interface!(Queue, QUEUE_METHODS, QUEUE);
interface!(Allocator, ALLOCATOR_METHODS, ALLOCATOR);
interface!(List, LIST_METHODS, LIST, RETAIL_LIST6);
interface!(Resource, RESOURCE_METHODS, RESOURCE);
interface!(ResourceHeap, RESOURCE_HEAP_METHODS, RESOURCE_HEAP);

static RESOURCE_HEAP_METHODS: Table<24> = {
    let mut t = com::base::<ResourceHeap, 24, 8>();
    t[7] = resource_heap_parent as *const ();
    t[8] = resource_heap_desc as *const ();
    Table(t)
};
interface!(ViewHeap, VIEW_HEAP_METHODS, HEAP);

static DEVICE_METHODS: Table<160> = {
    let mut t = com::base::<Device, 160, 1>();
    t[7] = node_count as *const ();
    t[8] = create_queue as *const ();
    t[9] = create_allocator as *const ();
    t[11] = pipeline::compute as *const ();
    t[12] = create_list as *const ();
    t[14] = create_retail_view_heap as *const ();
    t[15] = view_increment as *const ();
    t[16] = root::create as *const ();
    t[17] = descriptors::constant as *const ();
    t[18] = descriptors::shader_view as *const ();
    t[19] = descriptors::unordered_view as *const ();
    t[22] = descriptors::create_sampler as *const ();
    t[23] = descriptors::copy_ranges as *const ();
    t[24] = descriptors::copy_simple as *const ();
    t[25] = placed::allocation_info as *const ();
    t[20] = create_rtv as *const ();
    t[21] = create_dsv as *const ();
    t[26] = custom_heap_properties as *const ();
    t[27] = create_committed as *const ();
    t[28] = create_resource_heap as *const ();
    t[29] = create_placed_buffer as *const ();
    t[36] = fence::create as *const ();
    t[39] = crate::query::create as *const ();
    t[55] = pipeline::slot55 as *const ();
    t[41] = crate::signature::create as *const ();
    t[108] = placed::allocation_info2 as *const ();
    t[74] = crate::pages::register as *const ();
    t[75] = crate::pages::unregister as *const ();
    t[37] = removed as *const ();
    t[38] = transfer::footprints as *const ();
    t[48] = create_queue_x as *const ();
    t[57] = pipeline::native::graphics as *const ();
    t[61] = descriptors::create_sampler_x as *const ();
    t[62] = pipeline::compute_x as *const ();
    t[67] = pipeline::native::compute as *const ();
    t[70] = descriptors::create_placed_srv as *const ();
    t[71] = descriptors::create_placed_uav as *const ();
    t[73] = create_list_x as *const ();
    t[76] = create_committed as *const ();
    t[78] = set_frame_interval as *const ();
    t[79] = schedule_frame_event as *const ();
    t[80] = wait_frame_event as *const ();
    t[81] = frame_statistics as *const ();
    t[86] = pipeline::stream as *const ();
    t[127] = create_committed3 as *const ();
    t[133] = create_resource_at as *const ();
    Table(t)
};
static QUEUE_METHODS: Table<36> = {
    let mut t = com::base::<Queue, 36, 2>();
    t[7] = queue_parent as *const ();
    t[10] = execute as *const ();
    t[16] = queue_signal as *const ();
    t[17] = queue_wait as *const ();
    t[18] = timestamp_frequency as *const ();
    t[23] = queue_suspend as *const ();
    t[24] = queue_resume as *const ();
    t[28] = queue_desc as *const ();
    t[31] = crate::pages::copy_mappings as *const ();
    // SetMarker, BeginEvent, EndEvent: debugger annotations, no effect.
    t[11] = ignored_state as *const ();
    t[12] = ignored_state as *const ();
    t[13] = ignored_state as *const ();
    t[32] = present_x as *const ();
    t[34] = queue_signal_x as *const ();
    t[35] = execute_x as *const ();
    Table(t)
};
static ALLOCATOR_METHODS: Table<12> = {
    let mut t = com::base::<Allocator, 12, 3>();
    t[7] = allocator_parent as *const ();
    t[8] = reset_allocator as *const ();
    t[9] = allocator_callback as *const ();
    Table(t)
};

/// Allocator slot 9 (0x48), the console's allocation callback: our
/// allocators own their memory, so like the legacy layer it is accepted.
unsafe extern "system" fn allocator_callback(_: This, _: *const c_void, _: *const c_void) -> HResult {
    com::OK
}
static LIST_METHODS: Table<160> = {
    let mut t = com::base::<List, 160, 4>();
    t[7] = list_parent as *const ();
    t[8] = list_kind as *const ();
    t[9] = close_list as *const ();
    t[10] = reset_list as *const ();
    t[12] = graphics::draw as *const ();
    t[13] = graphics::draw_indexed as *const ();
    t[20] = graphics::topology as *const ();
    t[21] = graphics::viewport as *const ();
    t[22] = graphics::scissor as *const ();
    t[70] = graphics::depth_bounds as *const ();
    t[47] = graphics::index_buffer as *const ();
    t[48] = graphics::vertex_buffers as *const ();
    t[50] = graphics::targets as *const ();
    t[14] = pipeline::dispatch as *const ();
    t[15] = copy_buffer as *const ();
    t[25] = pipeline::set as *const ();
    t[26] = resource_barriers as *const ();
    t[80] = pipeline::dispatch_x as *const ();
    t[16] = transfer::copy as *const ();
    t[85] = transfer::copy_x as *const ();
    t[17] = copy_resource as *const ();
    t[86] = copy_resource_x as *const ();
    t[131] = pipeline_sync::<false> as *const ();
    t[132] = pipeline_sync::<true> as *const ();
    t[139] = reset_list_x as *const ();
    t[32] = root::set_heaps as *const ();
    t[33] = root::set_signature::<false> as *const ();
    t[34] = root::set_signature::<true> as *const ();
    t[35] = root::set_table::<false> as *const ();
    t[36] = root::set_table::<true> as *const ();
    t[37] = root::set_constant::<false> as *const ();
    t[38] = root::set_constant::<true> as *const ();
    t[39] = root::set_constants::<false> as *const ();
    t[40] = root::set_constants::<true> as *const ();
    t[41] = root::set_address::<false, 0> as *const ();
    t[42] = root::set_address::<true, 0> as *const ();
    t[43] = root::set_address::<false, 1> as *const ();
    t[44] = root::set_address::<true, 1> as *const ();
    t[45] = root::set_address::<false, 2> as *const ();
    t[46] = root::set_address::<true, 2> as *const ();
    t[51] = clear_dsv as *const ();
    t[52] = clear_rtv as *const ();
    t[30] = resolve_queries as *const ();
    t[71] = write32 as *const ();
    t[72] = write64 as *const ();
    t[73] = wait_value as *const ();
    t[74] = wait_value64 as *const ();
    t[146] = barrier_groups as *const ();
    t[23] = graphics::blend_factor as *const ();
    t[24] = graphics::stencil_ref as *const ();
    // Accepted without effect, as in the legacy layer: Begin/EndQuery (28,
    // 29; results come from resolving), pixel shader depth order (75),
    // shading rate (126, 128; none on Polaris), 142.
    let ignored = [28, 29, 75, 126, 128, 142];
    let mut i = 0;
    while i < ignored.len() {
        t[ignored[i]] = ignored_state as *const ();
        i += 1;
    }
    t[101] = driver_hint as *const ();
    t[61] = mesh::execute_indirect as *const ();
    t[62] = copy_memory as *const ();
    t[148] = allocate_upload as *const ();
    t[100] = mesh::dispatch_x as *const ();
    t[129] = mesh::dispatch as *const ();
    Table(t)
};
/// Updates the title's own reference count on a render-target resource.
///
/// # Safety
/// `this` is a [`Resource`] with a reference held.
unsafe fn target_hold(this: This) {
    // SAFETY: per the caller.
    match unsafe { &(*this.cast::<Resource>()).allocation } {
        Allocation::GuestImage { state, .. } => state.hold(),
        Allocation::DeferredImage(deferred) => deferred.hold(),
        _ => {}
    }
}

/// Decrements the title's own reference count on a render-target resource.
///
/// # Safety
/// `this` is a [`Resource`] with a reference held.
unsafe fn target_let_go(this: This) {
    // SAFETY: per the caller.
    let res = unsafe { &*this.cast::<Resource>() };
    match &res.allocation {
        Allocation::GuestImage { state, .. } => state.let_go(&res.device),
        Allocation::DeferredImage(deferred) => deferred.let_go(&res.device),
        _ => {}
    }
}

// The title's own references to a target are counted besides, see
// [`GuestImageState::let_go`]; ours do not come through here.
unsafe extern "system" fn resource_query(this: This, iid: *const Iid, out: *mut This) -> HResult {
    // SAFETY: as the title called us.
    let result = unsafe { com::query::<Resource>(this, iid, out) };
    if result == com::OK {
        unsafe { target_hold(this) };
    }
    result
}

unsafe extern "system" fn resource_add_ref(this: This) -> u32 {
    // SAFETY: as the title called us.
    unsafe { target_hold(this) };
    unsafe { com::add_ref(this) }
}

unsafe extern "system" fn resource_release(this: This) -> u32 {
    // SAFETY: as the title called us; its reference goes only after this.
    unsafe { target_let_go(this) };
    unsafe { com::release::<Resource>(this) }
}

static RESOURCE_METHODS: Table<32> = {
    let mut t = com::base::<Resource, 32, 5>();
    t[0] = resource_query as *const ();
    t[1] = resource_add_ref as *const ();
    t[2] = resource_release as *const ();
    t[7] = resource_parent as *const ();
    t[8] = map as *const ();
    t[9] = unmap as *const ();
    t[10] = resource_desc as *const ();
    t[11] = gpu_address as *const ();
    t[14] = resource_heap_properties as *const ();
    Table(t)
};

static VIEW_HEAP_METHODS: Table<24> = {
    let mut t = com::base::<ViewHeap, 24, 7>();
    t[7] = heap_parent as *const ();
    t[8] = view_heap_desc as *const ();
    t[9] = view_heap_start as *const ();
    t[10] = view_heap_gpu_start as *const ();
    Table(t)
};

pub(crate) unsafe extern "system" fn create(
    _adapter: *const c_void,
    parameters: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HResult {
    if !out.is_null() {
        unsafe { out.write(ptr::null_mut()) };
    }
    if parameters.is_null() || iid.is_null() {
        return com::INVALID_ARGUMENT;
    }
    if unsafe { parameters.read() } != VERSION || unsafe { *iid } != DEVICE11 {
        return com::NO_INTERFACE;
    }
    let result = (|| -> Result<Device> {
        let gpu = Gpu::open()?;
        crate::title_look::card(&gpu);
        if core2::enabled() {
            gpu.births.open();
        }
        let shared = bindless::Shared::default();
        let native_queue = NativeQueue::new(gpu.clone(), shared.clone())?;
        let mut tables = descriptors::Tables::default();
        if bindless::enabled() {
            tables.native_setup = Some((gpu.clone(), shared));
        }
        let mut inline_control = [0; 16];
        inline_control[0] = 1;
        let pipeline_cache = pipeline::shader_cache_directory()
            .ok()
            .and_then(|dir| {
                crate::pipeline_cache::SharedPipelineCache::open_live(
                    gpu.clone(),
                    dir.join("native").join("oldwolf-native.vkpso"),
                )
                .map_err(|e| eprintln!("oldwolf native pipeline cache open failed | {e:#}"))
                .ok()
            })
            .map(Arc::new);
        let compute_compiler = bindless::ComputeCompiler::new();
        let placeholders = Arc::new(crate::image::Placeholders::new(&gpu)?);
        Ok(Device {
            header: Header::new(&DEVICE_METHODS),
            null_cbv: 0,
            inline_control,
            gpu,
            native_queue: Mutex::new(native_queue),
            queue_ingress: Mutex::default(),
            removed: AtomicBool::new(false),
            clock: Clock::new(),
            rtvs: Mutex::new(BTreeMap::new()),
            authored: tables.authored.clone(),
            views: SpinRw(std::sync::RwLock::new(tables)),
            descriptor_gate: Mutex::new(()),
            buffers: RwLock::default(),
            owned_min: AtomicU64::new(u64::MAX),
            owned_max: AtomicU64::new(0),
            lut: Mutex::default(),
            native: Mutex::default(),
            native_graphics: Mutex::default(),
            late_graphics: Mutex::default(),
            native_graphics_vk: Mutex::default(),
            native_programs: Mutex::default(),
            graphics: Mutex::default(),
            detile: Mutex::default(),
            detile_tables: Mutex::default(),
            copy_slabs: Mutex::default(),
            retile: Mutex::default(),
            mesh: Mutex::default(),
            pipeline_cache,
            compute_compiler,
            placeholders,
            indirect_guard: Mutex::default(),
            live_guest_resources: title_buffers(),
            address_images: Mutex::default(),
            address_images_gen: AtomicU64::new(0),
            gone_resident_targets: AtomicU64::new(0),
            reclaim_lock: Mutex::new(()),
            ambient: ambient::AmbientState::default(),
            probe_rays: probe_rays::State::default(),
            missed_reflections: missed_reflections::State::default(),
            core_threads: std::sync::OnceLock::new(),
            core2: std::sync::OnceLock::new(),
            pipe_break: graphics::pipe_break::PipeBreakCache::default(),
        })
    })();
    match result {
        Ok(device) if !out.is_null() => {
            let boxed = Ref::new(device);
            mip_events::register_device(&boxed);
            unsafe { out.write(boxed.into_raw()) };
            println!("oldwolf device | retail 2.4 | ID3D12Device11 | native Vulkan");
            com::OK
        }
        Ok(_) => com::FALSE,
        Err(error) => {
            eprintln!("oldwolf device creation failed | {error:#}");
            com::FAIL
        }
    }
}

unsafe extern "system" fn set_frame_interval(
    this: This,
    _output: This,
    micros: u32,
    _period: u32,
    flags: u32,
) -> HResult {
    if flags != 0 {
        return com::NOT_IMPLEMENTED;
    }
    unsafe { &*this.cast::<Device>() }
        .clock
        .set_interval(micros);
    com::OK
}

unsafe extern "system" fn schedule_frame_event(
    this: This,
    kind: u32,
    offset: u32,
    list: *const c_void,
    flags: u32,
) -> HResult {
    if !list.is_null() || flags != 0 {
        return com::NOT_IMPLEMENTED;
    }
    unsafe { &*this.cast::<Device>() }
        .clock
        .schedule(kind, offset)
}

unsafe extern "system" fn wait_frame_event(
    this: This,
    kind: u32,
    timeout: u32,
    list: *const c_void,
    flags: u32,
    token: *mut u64,
) -> HResult {
    if !list.is_null() {
        return com::NOT_IMPLEMENTED;
    }
    let (hr, new_token) = unsafe { &*this.cast::<Device>() }
        .clock
        .wait(kind, timeout, flags);
    if let Some(new_token) = new_token
        && !token.is_null()
    {
        unsafe { token.write(new_token) };
    }
    hr
}

unsafe extern "system" fn frame_statistics(
    _: This,
    _token: u64,
    _kinds: u32,
    count: *mut u32,
    _out: *mut c_void,
) -> HResult {
    if count.is_null() {
        return com::POINTER;
    }
    // No display timing feedback is exposed by the current WSI path.
    unsafe { count.write(0) };
    com::OK
}

unsafe extern "system" fn node_count(_: This) -> u32 {
    1
}
unsafe extern "system" fn removed(this: This) -> HResult {
    let device = unsafe { &*this.cast::<Device>() };
    if device.removed.load(Ordering::Acquire) {
        DEVICE_REMOVED
    } else {
        com::OK
    }
}

fn valid_kind(kind: u32) -> bool {
    matches!(kind, 0 | 2 | 3)
}

unsafe fn output<T: com::Object>(object: T, out: *mut This) -> HResult {
    if out.is_null() {
        return com::FALSE;
    }
    unsafe { out.write(Ref::new(object).into_raw()) };
    com::OK
}

unsafe fn validate_creation<T: com::Object>(
    iid: *const Iid,
    out: *mut This,
) -> Result<(), HResult> {
    if !out.is_null() {
        unsafe { out.write(ptr::null_mut()) };
    }
    unsafe { com::supports::<T>(iid) }
        .then_some(())
        .ok_or(com::NO_INTERFACE)
}

unsafe extern "system" fn create_queue(
    this: This,
    desc: *const QueueDesc,
    iid: *const Iid,
    out: *mut This,
) -> HResult {
    if let Err(hr) = unsafe { validate_creation::<Queue>(iid, out) } {
        return hr;
    }
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return com::INVALID_ARGUMENT;
    };
    let Some(device) = (unsafe { Ref::<Device>::borrow_raw(this) }) else {
        return com::INVALID_ARGUMENT;
    };
    if !valid_kind(desc.kind) || desc.nodes > 1 || desc.flags != 0 {
        return com::INVALID_ARGUMENT;
    }
    let lane: Arc<Lane> = Arc::default();
    lane.2.store(desc.kind == 2, Ordering::Relaxed);
    eprintln!("oldwolf title queue | lane={:#x} kind={} priority={}", Arc::as_ptr(&lane).addr(), desc.kind, desc.priority);
    unsafe {
        output(
            Queue {
                header: Header::new(&QUEUE_METHODS),
                kind: desc.kind,
                desc,
                device,
                lane,
            },
            out,
        )
    }
}

unsafe extern "system" fn create_queue_x(
    this: This,
    desc: *const QueueDescX,
    iid: *const Iid,
    out: *mut This,
) -> HResult {
    let Some(x) = (unsafe { desc.as_ref() }) else {
        return com::INVALID_ARGUMENT;
    };
    let desc = QueueDesc {
        kind: x.kind,
        priority: 0,
        flags: x.flags,
        nodes: 1,
    };
    unsafe { create_queue(this, &desc, iid, out) }
}

unsafe extern "system" fn create_allocator(
    this: This,
    kind: u32,
    iid: *const Iid,
    out: *mut This,
) -> HResult {
    if let Err(hr) = unsafe { validate_creation::<Allocator>(iid, out) } {
        return hr;
    }
    let Some(device) = (unsafe { Ref::<Device>::borrow_raw(this) }) else {
        return com::INVALID_ARGUMENT;
    };
    if !valid_kind(kind) {
        return com::INVALID_ARGUMENT;
    }
    unsafe {
        output(
            Allocator {
                header: Header::new(&ALLOCATOR_METHODS),
                kind,
                device,
                open_list: AtomicBool::new(false),
                uploads: Mutex::default(),
            },
            out,
        )
    }
}

unsafe extern "system" fn create_list(
    this: This,
    nodes: u32,
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HResult {
    if let Err(hr) = unsafe { validate_creation::<List>(iid, out) } {
        return hr;
    }
    let Some(device) = (unsafe { Ref::<Device>::borrow_raw(this) }) else {
        return com::INVALID_ARGUMENT;
    };
    let Some(allocator) = (unsafe { Ref::<Allocator>::borrow_raw(allocator) }) else {
        return com::INVALID_ARGUMENT;
    };
    if nodes > 1
        || !valid_kind(kind)
        || allocator.kind != kind
        || !ptr::eq(&*allocator.device, &*device)
    {
        return com::INVALID_ARGUMENT;
    }
    let pipeline = match unsafe { pipeline::Pipeline::from_raw(pipeline, &device) } {
        Ok(pipeline) => pipeline,
        Err(_) => return com::INVALID_ARGUMENT,
    };
    if allocator.open_list.swap(true, Ordering::AcqRel) {
        return com::FAIL;
    }
    let state = ListState {
        allocator: Some(allocator),
        commands: Vec::new(),
        recorded: None,
        label_trace_id: None,
        uploads: Vec::new(),
        roots: Default::default(),
        pipeline,
        graphics: Default::default(),
        bound_heaps: Default::default(),
        heaps_epoch: 0,
        vb_cache: Default::default(),
        deferred: Default::default(),
        holds: held::Holds::begin(),
        native_draws: 0,
        native_dispatches: 0,
        error: None,
        closed: false,
    };
    unsafe {
        output(
            List {
                header: Header::new(&LIST_METHODS),
                kind,
                limits: [0; 5],
                inline_area: [0; 0xa00],
                device,
                state: Mutex::new(state),
            },
            out,
        )
    }
}

unsafe extern "system" fn create_list_x(
    this: This,
    desc: *const ListDescX,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HResult {
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return com::INVALID_ARGUMENT;
    };
    unsafe { create_list(this, desc.nodes, desc.kind, allocator, pipeline, iid, out) }
}

unsafe extern "system" fn reset_allocator(this: This) -> HResult {
    let allocator = unsafe { &*this.cast::<Allocator>() };
    if allocator.open_list.load(Ordering::Acquire) {
        com::FAIL
    } else {
        // The title resets an allocator only after its work retired.
        allocator.uploads.lock().unwrap_or_else(|e| e.into_inner()).clear();
        com::OK
    }
}

/// List slot 148 (0x4a0) `(size, alignment) -> pointer`: memory the title
/// writes and its shaders read by address, owned by the list's allocator.
unsafe extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return ptr::null_mut();
    }
    let list = unsafe { &*this.cast::<List>() };
    let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
    if state.closed || state.allocator.is_none() {
        return ptr::null_mut();
    }
    let Some(block) = upload::Upload::new(len) else {
        return ptr::null_mut();
    };
    let at = block.start().next_multiple_of(align);
    if upload::list_lifetime() {
        state.uploads.push(block);
    } else if let Some(allocator) = &state.allocator {
        allocator.uploads.lock().unwrap_or_else(|e| e.into_inner()).push(block);
    }
    at as *mut u8
}

unsafe extern "system" fn list_kind(this: This) -> u32 {
    unsafe { (*this.cast::<List>()).kind }
}
unsafe extern "system" fn close_list(this: This) -> HResult {
    let list = unsafe { &*this.cast::<List>() };
    list.state.lock().unwrap_or_else(|e| e.into_inner()).close(this.addr())
}

unsafe extern "system" fn reset_list(this: This, allocator: This, pipeline: This) -> HResult {
    let list = unsafe { &*this.cast::<List>() };
    let Some(allocator) = (unsafe { Ref::<Allocator>::borrow_raw(allocator) }) else {
        return com::INVALID_ARGUMENT;
    };
    if allocator.kind != list.kind || !ptr::eq(&*allocator.device, &*list.device) {
        return com::INVALID_ARGUMENT;
    }
    let pipeline = match unsafe { pipeline::Pipeline::from_raw(pipeline, &list.device) } {
        Ok(pipeline) => pipeline,
        Err(_) => return com::INVALID_ARGUMENT,
    };
    let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
    if !state.closed || allocator.open_list.swap(true, Ordering::AcqRel) {
        return com::FAIL;
    }
    if let Some(id) = state.label_trace_id.take() {
        eprintln!("oldwolf label lifecycle reset | id={id} list={:#x} recorded={}", this.addr(), state.recorded.is_some());
    }
    if let Some(recorded) = state.recorded.take()
        && let Ok(mut recorded) = Arc::try_unwrap(recorded)
    {
        state.commands = std::mem::take(&mut recorded.commands);
        state.deferred = std::mem::take(&mut recorded.deferred);
    }
    state.commands.clear();
    if state.commands.capacity() == 0 {
        state.commands = spares::take();
    }
    state.deferred.clear();
    if state.deferred.is_empty() && crate::live::on(crate::live::Id::Core2DeferDraws) {
        let mut spare = graphics::native::deferred::take_spares();
        if std::mem::size_of_val(&spare) > 0 {
            // Only replace when we didn't already keep an arena from `recorded`.
            std::mem::swap(&mut state.deferred, &mut spare);
            if !spare.is_empty() {
                graphics::native::deferred::give_spares(spare);
            }
        }
    }
    state.error = None;
    state.allocator = Some(allocator);
    state.closed = false;
    state.uploads.clear();
    state.roots = Default::default();
    state.pipeline = pipeline;
    state.graphics = Default::default();
    state.bound_heaps = Default::default();
    state.heaps_epoch = 0;
    state.vb_cache.clear();
    // Behind the commands, which are gone by now.
    state.holds = held::Holds::begin();
    state.native_draws = 0;
    state.native_dispatches = 0;
    com::OK
}

unsafe extern "system" fn reset_list_x(
    this: This,
    allocator: This,
    pipeline: This,
    _flags: u32,
) -> HResult {
    // The flags select console command memory behavior. Oldwolf's allocator
    // owns its recorded operations directly.
    unsafe { reset_list(this, allocator, pipeline) }
}

fn push_sync(commands: &mut Vec<Command>, scope: sync_scope::SyncScope) {
    if let Some(Command::PipelineSync(prev)) = commands.last_mut() {
        *prev = prev.fold_next(scope);
    } else {
        commands.push(Command::PipelineSync(scope));
    }
}

/// Puts `scope` ahead of the draw recorded since the list was `before` long,
/// or last if none was: a draw can be left out on purpose without a command.
fn sync_ahead(commands: &mut Vec<Command>, before: usize, scope: sync_scope::SyncScope) {
    let draw = if commands.len() > before { commands.pop() } else { None };
    push_sync(commands, scope);
    commands.extend(draw);
}

unsafe extern "system" fn pipeline_sync<const IS_BOP: bool>(
    this: This,
    flags: u32,
    cache: u32,
    address: u64,
    size: u64,
) {
    note_flush("pipeline", cache, flags);
    let list = unsafe { &*this.cast::<List>() };
    let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
    if state.closed || size == 0 || address.checked_add(size).is_none() {
        state.error = Some(com::INVALID_ARGUMENT);
        return;
    }
    let scope = sync_scope::SyncScope::from_xbox_sync(flags, cache, IS_BOP);
    push_sync(&mut state.commands, scope);
}

#[repr(C)]
struct ResourceBarrier {
    kind: u32,
    flags: u32,
    operands: [u64; 3],
}

unsafe extern "system" fn resource_barriers(
    this: This,
    count: u32,
    barriers: *const ResourceBarrier,
) -> u32 {
    if count == 0 {
        return 0;
    }
    let list = unsafe { &*this.cast::<List>() };
    let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
    if state.closed || barriers.is_null() {
        state.error = Some(com::INVALID_ARGUMENT);
        return 0;
    }
    let mut folded: Option<sync_scope::SyncScope> = None;
    for index in 0..count as usize {
        let raw = unsafe { barriers.add(index).read_unaligned() };
        if raw.kind > 2 || raw.flags > 2 || (raw.kind != 0 && raw.flags != 0) {
            state.error = Some(com::INVALID_ARGUMENT);
            return 0;
        }
        // Split transitions (`BEGIN_ONLY == 1`) take their full dependency at `END_ONLY`.
        if raw.kind == 0 && raw.flags == 1 {
            continue;
        }
        let scope = match raw.kind {
            0 => {
                // `D3D12_RESOURCE_TRANSITION_BARRIER` at +8:
                // pResource (u64) = operands[0],
                // Subresource (u32) = operands[1] low32,
                // StateBefore (u32) = operands[1] high32,
                // StateAfter (u32) = operands[2] low32.
                let before = (raw.operands[1] >> 32) as u32;
                let after = raw.operands[2] as u32;
                sync_scope::SyncScope::from_transition(before, after)
            }
            1 => sync_scope::SyncScope::from_aliasing(),
            2 => sync_scope::SyncScope::from_uav(),
            _ => sync_scope::SyncScope::FULL,
        };
        folded = Some(match folded {
            Some(prev) => prev.fold_next(scope),
            None => scope,
        });
    }
    if let Some(scope) = folded {
        push_sync(&mut state.commands, scope);
    }
    0
}

/// List slot 146 (0x490): enhanced barriers `(group count, groups)`, 16-byte
/// `D3D12_BARRIER_GROUP` entries `(type, count, barriers)`.
unsafe extern "system" fn barrier_groups(
    this: This,
    count: u32,
    groups: *const sync_scope::BarrierGroup,
) {
    let list = unsafe { &*this.cast::<List>() };
    let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
    if state.closed || (count != 0 && groups.is_null()) {
        state.error = Some(com::INVALID_ARGUMENT);
        return;
    }
    match unsafe { fold_barriers(count, groups) } {
        Some(Some(scope)) => push_sync(&mut state.commands, scope),
        Some(None) => {}
        None => state.error = Some(com::INVALID_ARGUMENT),
    }
}

unsafe fn fold_barriers(
    count: u32,
    groups: *const sync_scope::BarrierGroup,
) -> Option<Option<sync_scope::SyncScope>> {
    let mut folded: Option<sync_scope::SyncScope> = None;
    for i in 0..count as usize {
        // SAFETY: the title passes `count` `D3D12_BARRIER_GROUP` entries.
        let group = unsafe { groups.add(i).read_unaligned() };
        if group.count == 0 {
            continue;
        }
        if group.ptr.is_null() {
            return None;
        }
        let stride = match group.kind {
            0 => size_of::<sync_scope::GlobalBarrier>(),
            1 => size_of::<sync_scope::TextureBarrier>(),
            2 => size_of::<sync_scope::BufferBarrier>(),
            _ => {
                folded = Some(sync_scope::SyncScope::FULL);
                continue;
            }
        };
        for j in 0..group.count as usize {
            // SAFETY: every enhanced barrier struct begins with the four 32-bit
            // fields `(SyncBefore, SyncAfter, AccessBefore, AccessAfter)`.
            let header = unsafe {
                group
                    .ptr
                    .add(j * stride)
                    .cast::<sync_scope::GlobalBarrier>()
                    .read_unaligned()
            };
            let scope = sync_scope::SyncScope::from_enhanced(
                header.sync_before,
                header.sync_after,
                header.access_before,
                header.access_after,
            );
            folded = Some(match folded {
                Some(prev) => prev.fold_next(scope),
                None => scope,
            });
        }
    }
    Some(folded)
}

#[cfg(test)]
#[test]
fn native_draw_barriers_match_the_console_scope_and_keep_command_order() {
    use sync_scope::{BarrierGroup, SyncScope};
    let records = [
        [0x100u32, 0x80, 0x10, 0x80, 0, 0, 0, 0, 0, 0],
        [0x80, 0x100, 0x80, 0x10, 0, 0, 0, 0, 0, 0],
    ];
    let mut group = BarrierGroup {
        kind: 2,
        count: 2,
        ptr: records.as_ptr().cast(),
    };
    let expected = SyncScope::from_enhanced(0x100, 0x80, 0x10, 0x80)
        .fold_next(SyncScope::from_enhanced(0x80, 0x100, 0x80, 0x10));
    let scope = unsafe { fold_barriers(1, &group) }.unwrap().unwrap();
    assert_eq!(scope, expected);
    let mut commands = vec![Command::DeferredDraw(0)];
    push_sync(&mut commands, scope);
    commands.push(Command::DeferredDraw(1));
    assert!(
        matches!(commands.as_slice(), [Command::DeferredDraw(0), Command::PipelineSync(s),
        Command::DeferredDraw(1)] if *s == expected)
    );
    // The same by length: a draw left out leaves the one before it in place.
    let mut commands = vec![Command::DeferredDraw(0)];
    sync_ahead(&mut commands, 1, scope);
    assert!(matches!(commands.as_slice(), [Command::DeferredDraw(0), Command::PipelineSync(_)]));
    commands.push(Command::DeferredDraw(1));
    sync_ahead(&mut commands, 2, scope);
    assert!(matches!(
        commands.as_slice(),
        [Command::DeferredDraw(0), Command::PipelineSync(_), Command::DeferredDraw(1)]
    ));
    group.ptr = std::ptr::null();
    assert!(unsafe { fold_barriers(1, &group) }.is_none());
    assert_eq!(unsafe { fold_barriers(0, &group) }, Some(None));
}

unsafe extern "system" fn copy_resource(this: This, dst: This, src: This) {
    let list = unsafe { &*this.cast::<List>() };
    let both = unsafe { Ref::<Resource>::borrow_raw(src).zip(Ref::<Resource>::borrow_raw(dst)) };
    let Some((src_ref, dst_ref)) = both else {
        list.state.lock().unwrap_or_else(|e| e.into_inner()).error = Some(com::INVALID_ARGUMENT);
        return;
    };
    if let Some((source, destination)) = src_ref.buffer_size().zip(dst_ref.buffer_size())
        && source == destination
    {
        unsafe { copy_buffer(this, dst, 0, src, 0, source) };
        return;
    }
    let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
    if state.closed
        || !ptr::eq(&*src_ref.device, &*list.device)
        || !ptr::eq(&*dst_ref.device, &*list.device)
        || src == dst
    {
        state.error = Some(com::INVALID_ARGUMENT);
        return;
    }
    match transfer::ImageCopy::whole(src_ref, dst_ref) {
        Ok(copy) => state.commands.push(Command::ImageCopy(copy)),
        Err(error) => {
            eprintln!("oldwolf CopyResource failed | {error:#}");
            state.error = Some(com::INVALID_ARGUMENT);
        }
    }
}

unsafe extern "system" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    unsafe { copy_resource(this, dst, src) };
}

unsafe extern "system" fn copy_buffer(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    size: u64,
) {
    let list = unsafe { &*this.cast::<List>() };
    let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
    let valid = (|| {
        let dst = unsafe { Ref::<Resource>::borrow_raw(dst) }?;
        let src = unsafe { Ref::<Resource>::borrow_raw(src) }?;
        let source = src.buffer_size()?;
        let destination = dst.buffer_size()?;
        if state.closed
            || size == 0
            || !ptr::eq(&*src.device, &*list.device)
            || !ptr::eq(&*dst.device, &*list.device)
            || src_offset.checked_add(size)? > source
            || dst_offset.checked_add(size)? > destination
        {
            return None;
        }
        match (&src.allocation, &dst.allocation) {
            (Allocation::Buffer(src), Allocation::Buffer(dst))
                if Arc::ptr_eq(&src.backing, &dst.backing) =>
            {
                let read = src.offset + src_offset;
                let write = dst.offset + dst_offset;
                if read < write + size && write < read + size {
                    return None;
                }
            }
            (Allocation::GuestBuffer(src), Allocation::GuestBuffer(dst)) => {
                let read = src.address + src_offset;
                let write = dst.address + dst_offset;
                if read < write + size && write < read + size {
                    return None;
                }
            }
            _ => {}
        }
        Some(Copy {
            src_lease: src.address_lease(src_offset, size),
            dst_lease: dst.address_lease(dst_offset, size),
            src,
            src_offset,
            dst,
            dst_offset,
            size,
        })
    })();
    if let Some(copy) = valid {
        state.commands.push(Command::Copy(copy));
    } else {
        state.error = Some(com::INVALID_ARGUMENT);
    }
}

// The retail Win64 call uses a hidden first output pointer for the 20-byte
// return value. The title asks for DEFAULT, UPLOAD and READBACK in order.
unsafe extern "system" fn custom_heap_properties(
    out: *mut HeapProperties,
    _: This,
    nodes: u32,
    heap_type: u32,
) -> *mut HeapProperties {
    let cpu_pages = match heap_type {
        1 => 1,     // NOT_AVAILABLE. Oldwolf places this storage in local VRAM.
        2 | 3 => 3, // WRITE_BACK. Host-visible, coherent Windows memory.
        _ => 0,
    };
    if let Some(out) = unsafe { out.as_mut() } {
        *out = HeapProperties {
            kind: 4,
            cpu_pages,
            pool: u32::from(cpu_pages != 0),
            creation_nodes: nodes.max(1),
            visible_nodes: nodes.max(1),
        };
    }
    out
}

fn heap_placement(heap: &HeapProperties) -> Option<Placement> {
    match (heap.kind, heap.cpu_pages) {
        (1, _) | (4, 1) => Some(Placement::Local),
        (2 | 3, _) | (4, 2 | 3) => Some(Placement::Mapped),
        _ => None,
    }
}

unsafe extern "system" fn create_committed(
    this: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    _state: u32,
    _clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HResult {
    if let Err(hr) = unsafe { validate_creation::<Resource>(iid, out) } {
        return hr;
    }
    let Some(heap) = (unsafe { heap.as_ref() }) else {
        return com::INVALID_ARGUMENT;
    };
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return com::INVALID_ARGUMENT;
    };
    let Some(device) = (unsafe { Ref::<Device>::borrow_raw(this) }) else {
        return com::INVALID_ARGUMENT;
    };
    // Placement hints a committed resource can ignore: deny buffers (0x4),
    // allow display (0x8, the back buffers), deny RT/DS or non-RT/DS
    // (0x40, 0x80), shader atomics (0x400), not resident (0x800), not
    // zeroed (0x1000). Sharing, protection and write watch are not served.
    const IGNORED_HEAP_FLAGS: u32 = 0x4 | 0x8 | 0x40 | 0x80 | 0x400 | 0x800 | 0x1000;
    if heap_flags & !IGNORED_HEAP_FLAGS != 0 || desc.width == 0 || desc.height == 0 {
        eprintln!(
            "oldwolf committed resource rejected | heap_flags={heap_flags:#x} dim={} format={} {}x{}",
            desc.dimension, desc.format, desc.width, desc.height
        );
        return com::INVALID_ARGUMENT;
    }
    if out.is_null() {
        return com::FALSE;
    }
    if desc.dimension != 1 && desc.width >= 320 && log_addr_alias() {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 2000 {
            eprintln!("oldwolf committed texture | fmt={} {}x{}x{} mips={} flags={:#x} heap_flags={heap_flags:#x}",
                desc.format, desc.width, desc.height, desc.depth_or_array_size, desc.mip_levels, desc.flags);
        }
    }
    let result = match desc.dimension {
        1 if buffer_description(&desc) => {
            let Some(placement) = heap_placement(heap) else {
                return com::NOT_IMPLEMENTED;
            };
            allocate_buffer(&device.gpu, desc.width, placement).map(|backing| {
                device.track_buffer(&backing);
                Allocation::Buffer(BufferView {
                    backing,
                    offset: 0,
                    size: desc.width,
                })
            })
        }
        2..=4 if heap_placement(heap) == Some(Placement::Local) && desc.flags & 7 != 0 && defer_targets() => {
            // Lock-free title COM entry point: no rtvs/views/descriptor_gate held here.
            device.reclaim_before_new_target(&desc);
            desc.image_meta(&device.gpu).map(|_| {
                DEFERRED_TARGETS.fetch_add(1, Ordering::Relaxed);
                Allocation::DeferredImage(DeferredImage::new())
            })
        }
        2..=4 if heap_placement(heap) == Some(Placement::Local) => {
            // Lock-free title COM entry point: no rtvs/views/descriptor_gate held here.
            device.reclaim_before_new_target(&desc);
            desc.native_image(&device.gpu).map(Arc::new).map(Allocation::Image)
        }
        _ => {
            eprintln!(
                "oldwolf resource creation pending | dimension={} format={} heap_flags={heap_flags:#x}",
                desc.dimension, desc.format
            );
            return com::NOT_IMPLEMENTED;
        }
    };
    let Ok(allocation) =
        result.inspect_err(|e| eprintln!("oldwolf resource creation failed | {e:#}"))
    else {
        return com::NOT_IMPLEMENTED;
    };
    let logical_range = match &allocation {
        Allocation::Buffer(view) => binding_validate::register_guest_resource(
            &device.live_guest_resources, view.backing.address + view.offset, view.size,
            "owned-buffer", desc.flags & 4 != 0,
        ),
        _ => None,
    };
    unsafe {
        output(
            Resource {
                _logical_range: logical_range,
                header: Header::new(&RESOURCE_METHODS),
                device,
                desc,
                heap: *heap,
                heap_flags,
                allocation,
            },
            out,
        )
    }
}

#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn create_committed3(
    this: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    protected: This,
    castable_count: u32,
    _castable: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HResult {
    if !protected.is_null() || castable_count != 0 {
        if !out.is_null() {
            unsafe { out.write(ptr::null_mut()) };
        }
        return com::NOT_IMPLEMENTED;
    }
    unsafe { create_committed(this, heap, heap_flags, desc, layout, clear, iid, out) }
}

unsafe extern "system" fn create_resource_at(
    this: This,
    address: u64,
    desc: *const ResourceDesc,
    _layout: u32,
    _clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HResult {
    let status = unsafe { create_address_resource_with_layout(this, address, desc, _layout, iid, out) };
    if status < 0 {
        let requested = unsafe { desc.as_ref() };
        eprintln!(
            "oldwolf address resource rejected | slot=133 address={address:#x} layout={_layout:#x} status={status:#010x} desc={requested:?}"
        );
    }
    status
}

#[cfg(test)]
unsafe fn create_address_resource(
    this: This,
    address: u64,
    desc: *const ResourceDesc,
    iid: *const Iid,
    out: *mut This,
) -> HResult {
    unsafe { create_address_resource_with_layout(this, address, desc, 0, iid, out) }
}

unsafe fn create_address_resource_with_layout(
    this: This,
    address: u64,
    desc: *const ResourceDesc,
    layout: u32,
    iid: *const Iid,
    out: *mut This,
) -> HResult {
    if let Err(hr) = unsafe { validate_creation::<Resource>(iid, out) } {
        return hr;
    }
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return com::INVALID_ARGUMENT;
    };
    let Some(device) = (unsafe { Ref::<Device>::borrow_raw(this) }) else {
        return com::INVALID_ARGUMENT;
    };
    let buffer = buffer_description(&desc);
    if mip_events::is_active() && mip_events::is_handle(address) {
        if buffer {
            return com::INVALID_ARGUMENT;
        }
        if out.is_null() {
            return com::FALSE;
        }
        let allocation = match mip_events::object_asked(&device.gpu, address, &desc.to_words(), layout) {
            mip_events::AtHandle::Mip => Allocation::MipHandle(address),
            mip_events::AtHandle::Loaded(image) => Allocation::LoadedHandle {
                handle: address,
                image,
                _guard: mip_events::LoadedObjectGuard(address),
            },
            mip_events::AtHandle::Refused => return com::INVALID_ARGUMENT,
        };
        return unsafe {
            output(
                Resource {
                    _logical_range: None,
                    header: Header::new(&RESOURCE_METHODS),
                    device,
                    desc,
                    heap: HeapProperties {
                        kind: 1,
                        cpu_pages: 0,
                        pool: 0,
                        creation_nodes: 1,
                        visible_nodes: 1,
                    },
                    heap_flags: 0,
                    allocation,
                },
                out,
            )
        };
    }
    let bytes = if buffer {
        desc.width
    } else if let Some(footprint) = placed::AllocationInfo::for_resource(&desc) {
        footprint.size
    } else {
        return com::INVALID_ARGUMENT;
    };
    if address == 0 || address.checked_add(bytes).is_none() {
        return com::INVALID_ARGUMENT;
    }
    if out.is_null() {
        return com::FALSE;
    }
    let allocation = if buffer {
        static BUFFERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = BUFFERS.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 4 || n.is_power_of_two() {
            println!("oldwolf address buffer registered | slot=133 address={address:#x} bytes={bytes} deferred=true");
        }
        let registration = binding_validate::register_guest_resource(
            &device.live_guest_resources,
            address,
            bytes,
            "slot133-buffer",
            desc.flags & 4 != 0,
        );
        crate::guest::register_direct_arena(&device.gpu, address, bytes);
        Allocation::GuestBuffer(GuestBuffer {
            address,
            recent: Mutex::default(),
            _registration: registration,
        })
    } else {
        if desc.dimension == 1 {
            return com::INVALID_ARGUMENT;
        }
        static IMAGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = IMAGES.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            println!(
                "oldwolf address image registered | slot=133 address={address:#x} bytes={bytes} width={} height={} format={} flags={:#x}",
                desc.width, desc.height, desc.format, desc.flags
            );
        }
        // Lock-free title COM entry point: no rtvs/views/descriptor_gate held here.
        device.reclaim_before_new_target(&desc);
        let allocation = device.address_image_allocation(address, desc, bytes);
        if let Allocation::GuestImage { state, .. } = &allocation {
            state.hold();
        }
        allocation
    };
    unsafe {
        output(
            Resource {
                _logical_range: None,
                header: Header::new(&RESOURCE_METHODS),
                device,
                desc,
                heap: HeapProperties {
                    kind: 1,
                    cpu_pages: 0,
                    pool: 0,
                    creation_nodes: 1,
                    visible_nodes: 1,
                },
                heap_flags: 0,
                allocation,
            },
            out,
        )
    }
}

fn buffer_description(desc: &ResourceDesc) -> bool {
    desc.dimension == 1
        && desc.width > 0
        && desc.height == 1
        && desc.depth_or_array_size == 1
        && desc.mip_levels == 1
        && desc.format == 0
        && desc.sample_count == 1
}

fn allocate_buffer(gpu: &Arc<Gpu>, size: u64, placement: Placement) -> Result<Arc<Buffer>> {
    Ok(Arc::new(Buffer::with_usage(
        gpu,
        size,
        placement,
        vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | vk::BufferUsageFlags::UNIFORM_BUFFER,
    )?))
}

unsafe extern "system" fn create_resource_heap(
    this: This,
    desc: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HResult {
    if let Err(hr) = unsafe { validate_creation::<ResourceHeap>(iid, out) } {
        return hr;
    }
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return com::INVALID_ARGUMENT;
    };
    let Some(device) = (unsafe { Ref::<Device>::borrow_raw(this) }) else {
        return com::INVALID_ARGUMENT;
    };
    if desc.size == 0 || (desc.alignment != 0 && !desc.alignment.is_power_of_two()) {
        return com::INVALID_ARGUMENT;
    }
    // Shared, tile-pool, display and cross-adapter backing need different
    // Vulkan allocation semantics. Honor only buffer-capable general heaps.
    const DENY_RT_DS_TEXTURES: u32 = 0x40;
    const DENY_NON_RT_DS_TEXTURES: u32 = 0x80;
    if desc.flags & !(DENY_RT_DS_TEXTURES | DENY_NON_RT_DS_TEXTURES) != 0 {
        return com::NOT_IMPLEMENTED;
    }
    let Some(placement) = heap_placement(&desc.properties) else {
        return com::NOT_IMPLEMENTED;
    };
    if out.is_null() {
        return com::FALSE;
    }
    match allocate_buffer(&device.gpu, desc.size, placement) {
        Ok(backing) => unsafe {
            device.track_buffer(&backing);
            output(
                ResourceHeap {
                    header: Header::new(&RESOURCE_HEAP_METHODS),
                    device,
                    desc,
                    backing,
                },
                out,
            )
        },
        Err(error) => {
            eprintln!(
                "oldwolf buffer heap allocation failed | size={} | {error:#}",
                desc.size
            );
            com::FAIL
        }
    }
}

unsafe extern "system" fn resource_heap_desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        unsafe { out.write((*this.cast::<ResourceHeap>()).desc) };
    }
}

unsafe extern "system" fn create_placed_buffer(
    this: This,
    heap: This,
    offset: u64,
    desc: *const ResourceDesc,
    _state: u32,
    _clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HResult {
    if let Err(hr) = unsafe { validate_creation::<Resource>(iid, out) } {
        return hr;
    }
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return com::INVALID_ARGUMENT;
    };
    let Some(heap) = (unsafe { Ref::<ResourceHeap>::borrow_raw(heap) }) else {
        return com::INVALID_ARGUMENT;
    };
    if this != (&*heap.device as *const Device).cast_mut().cast() {
        return com::INVALID_ARGUMENT;
    }
    if !buffer_description(&desc) {
        // Textures get their own Vulkan image for now; the heap range is only
        // checked, not aliased (back buffers and render targets of the menu).
        let fits = placed::AllocationInfo::for_resource(&desc).is_some_and(|info| {
            offset.checked_add(info.size).is_some_and(|end| end <= heap.desc.size)
        });
        if desc.dimension == 1 || !fits {
            eprintln!(
                "oldwolf placed texture rejected | slot=29 offset={offset:#x} heap-bytes={} dim={} format={} {}x{}",
                heap.desc.size, desc.dimension, desc.format, desc.width, desc.height
            );
            return com::INVALID_ARGUMENT;
        }
        if log_addr_alias() {
            use std::collections::HashMap;
            static SEEN: Mutex<Option<HashMap<usize, Vec<(u64, u64, u32, u64, u32, u32)>>>> = Mutex::new(None);
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let size = placed::AllocationInfo::for_resource(&desc).map_or(0, |i| i.size);
            let key = (&*heap as *const ResourceHeap) as usize;
            let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            let list = g.get_or_insert_with(HashMap::new).entry(key).or_default();
            if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4000 {
                eprintln!(
                    "oldwolf heap texture | heap={key:#x} heap_bytes={:#x} offset={offset:#x} size={size:#x} fmt={} {}x{}x{} mips={} flags={:#x} overlaps={}",
                    heap.desc.size, desc.format, desc.width, desc.height, desc.depth_or_array_size, desc.mip_levels, desc.flags,
                    list.iter().filter(|e| e.0 < offset + size && offset < e.0 + e.1).count(),
                );
                for e in list.iter().filter(|e| e.0 < offset + size && offset < e.0 + e.1).take(6) {
                    eprintln!("oldwolf heap overlap | heap={key:#x} new_off={offset:#x} new_fmt={} {}x{} <-> old_off={:#x} size={:#x} fmt={} {}x{} flags={:#x}",
                        desc.format, desc.width, desc.height, e.0, e.1, e.2, e.3, e.4, e.5);
                }
            }
            list.push((offset, size, desc.format, desc.width, desc.height, desc.flags));
        }
        let image = match desc.native_image(&heap.device.gpu) {
            Ok(image) => image,
            Err(error) => {
                eprintln!("oldwolf placed texture allocation failed | {error:#}");
                return com::FAIL;
            }
        };
        static IMAGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = IMAGES.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            println!(
                "oldwolf placed texture | slot=29 offset={offset:#x} {}x{} format={} flags={:#x} unaliased=true",
                desc.width, desc.height, desc.format, desc.flags
            );
        }
        return unsafe {
            output(
                Resource {
                    _logical_range: None,
                    header: Header::new(&RESOURCE_METHODS),
                    device: heap.device.clone(),
                    desc,
                    heap: heap.desc.properties,
                    heap_flags: heap.desc.flags,
                    allocation: Allocation::Image(Arc::new(image)),
                },
                out,
            )
        };
    }
    let alignment = desc.alignment.max(BUFFER_PLACEMENT_ALIGNMENT);
    if !alignment.is_power_of_two()
        || !offset.is_multiple_of(alignment)
        || !offset
            .checked_add(desc.width)
            .is_some_and(|end| end <= heap.desc.size)
    {
        return com::INVALID_ARGUMENT;
    }
    unsafe {
        output(
            Resource {
                _logical_range: binding_validate::register_guest_resource(
                    &heap.device.live_guest_resources, heap.backing.address + offset, desc.width,
                    "owned-buffer", desc.flags & 4 != 0,
                ),
                header: Header::new(&RESOURCE_METHODS),
                device: heap.device.clone(),
                desc,
                heap: heap.desc.properties,
                heap_flags: heap.desc.flags,
                allocation: Allocation::Buffer(BufferView {
                    backing: heap.backing.clone(),
                    offset,
                    size: desc.width,
                }),
            },
            out,
        )
    }
}

unsafe extern "system" fn resource_desc(this: This, out: *mut ResourceDesc) {
    if !out.is_null() {
        unsafe { out.write((*this.cast::<Resource>()).desc) };
    }
}

unsafe extern "system" fn resource_heap_properties(
    this: This,
    properties: *mut HeapProperties,
    flags: *mut u32,
) -> HResult {
    let resource = unsafe { &*this.cast::<Resource>() };
    unsafe {
        if !properties.is_null() {
            properties.write(resource.heap);
        }
        if !flags.is_null() {
            flags.write(resource.heap_flags);
        }
    }
    com::OK
}

unsafe extern "system" fn gpu_address(this: This) -> u64 {
    match &unsafe { &*this.cast::<Resource>() }.allocation {
        Allocation::Buffer(view) => view.backing.address + view.offset,
        Allocation::GuestBuffer(buffer) => buffer.address,
        Allocation::GuestImage { address, .. } => *address,
        Allocation::MipHandle(handle) | Allocation::LoadedHandle { handle, .. } => *handle,
        Allocation::Image(_) | Allocation::DeferredImage(_) | Allocation::LazyPlaced => 0,
    }
}
unsafe extern "system" fn map(
    this: This,
    subresource: u32,
    _read: *const c_void,
    out: *mut This,
) -> HResult {
    if subresource != 0 {
        return com::INVALID_ARGUMENT;
    }
    let resource = unsafe { &*this.cast::<Resource>() };
    let address = match &resource.allocation {
        Allocation::GuestBuffer(buffer) => {
            std::ptr::NonNull::new(buffer.address as usize as *mut c_void)
        }
        Allocation::Buffer(view) => view.mapping(),
        Allocation::GuestImage { address, .. } => std::ptr::NonNull::new(*address as usize as *mut c_void),
        Allocation::LoadedHandle { handle, .. } => {
            mip_events::object_mapped(*handle);
            None
        }
        Allocation::Image(_)
        | Allocation::DeferredImage(_)
        | Allocation::LazyPlaced
        | Allocation::MipHandle(_) => None,
    };
    let Some(address) = address else {
        return com::FAIL;
    };
    if !out.is_null() {
        unsafe { out.write(address.as_ptr()) };
    }
    com::OK
}
unsafe extern "system" fn unmap(this: This, subresource: u32, written: *const c_void) {
    if !title_memory::publish_unmap() || subresource != 0 {
        return;
    }
    let resource = unsafe { &*this.cast::<Resource>() };
    let (base, bytes) = match &resource.allocation {
        Allocation::GuestBuffer(buffer) => (buffer.address, resource.desc.width),
        Allocation::GuestImage { address, .. } => {
            let Ok(texture) = placed::console_texture(&resource.desc) else { return };
            (*address, texture.size)
        }
        _ => return,
    };
    let [begin, end] = unsafe { written.cast::<[u64; 2]>().as_ref() }.copied().unwrap_or([0, bytes]);
    if begin > end || end > bytes {
        title_memory::refused("Unmap written range", base, bytes, "outside resource");
        return;
    }
    if begin != end {
        crate::guest::host_write_observed((base + begin) as usize, (end - begin) as usize);
    }
}

macro_rules! parent_query {
    ($name:ident, $type:ty) => {
        unsafe extern "system" fn $name(this: This, iid: *const Iid, out: *mut This) -> HResult {
            let object = unsafe { &*this.cast::<$type>() };
            let device = &*object.device as *const Device as This;
            unsafe { com::query::<Device>(device, iid, out) }
        }
    };
}
parent_query!(queue_parent, Queue);
parent_query!(allocator_parent, Allocator);
parent_query!(list_parent, List);
parent_query!(resource_parent, Resource);
parent_query!(resource_heap_parent, ResourceHeap);
parent_query!(heap_parent, ViewHeap);

unsafe fn create_view_heap(
    this: This,
    desc: *const ViewHeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HResult {
    let retail = unsafe { desc.as_ref() }.map(|&desc| RetailViewHeapDesc {
        desc,
        address: 0,
        bytes: 0,
    });
    unsafe {
        create_retail_view_heap(
            this,
            retail.as_ref().map_or(ptr::null(), ptr::from_ref),
            iid,
            out,
        )
    }
}

unsafe extern "system" fn create_retail_view_heap(
    this: This,
    retail: *const RetailViewHeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HResult {
    if let Err(hr) = unsafe { validate_creation::<ViewHeap>(iid, out) } {
        return hr;
    }
    let Some(&RetailViewHeapDesc {
        desc,
        address,
        bytes,
    }) = (unsafe { retail.as_ref() })
    else {
        return com::INVALID_ARGUMENT;
    };
    let Some(device) = (unsafe { Ref::<Device>::borrow_raw(this) }) else {
        return com::INVALID_ARGUMENT;
    };
    let Some(stride) = descriptors::stride(desc.kind) else {
        return com::INVALID_ARGUMENT;
    };
    if desc.flags & !1 != 0
        || (desc.flags != 0 && desc.kind >= 2)
        || desc.nodes > 1
        || desc.count == 0
    {
        return com::INVALID_ARGUMENT;
    }
    let expected_bytes = stride * u64::from(desc.count);
    // The plain and placed descriptions share the slot: like the legacy
    // layer, the trailing address counts only when its size matches the
    // count; otherwise it is the caller's stack after a plain description.
    let address = if address != 0 && bytes == expected_bytes { address } else { 0 };
    if address.checked_add(bytes).is_none() {
        eprintln!(
            "oldwolf descriptor heap placement rejected | slot=14 address={address:#x} bytes={bytes} expected={expected_bytes}"
        );
        return com::INVALID_ARGUMENT;
    }
    if out.is_null() {
        return com::FALSE;
    }
    let (start, storage) = if address == 0 {
        let slots = (expected_bytes / 8) as usize;
        let mut storage = Vec::new();
        if storage.try_reserve_exact(slots).is_err() {
            return com::OUT_OF_MEMORY;
        }
        storage.resize(slots, 0u64);
        let mut storage = storage.into_boxed_slice();
        (storage.as_mut_ptr().addr() as u64, Some(storage))
    } else {
        (address, None)
    };
    let mut draw_tables = None;
    {
        let _descriptor_gate = device.descriptor_mutation();
        let mut views = device.views.lock().unwrap_or_else(|e| e.into_inner());
        if !views.register(&device, start, desc) {
            eprintln!(
                "oldwolf descriptor heap placement overlaps a live heap | slot=14 address={start:#x} bytes={expected_bytes}"
            );
            return com::INVALID_ARGUMENT;
        }
        if desc.kind == 0 && desc.flags & 1 != 0 && crate::title_look::native_draws::active() {
            draw_tables = native_tables::Pool::register(&device, &mut views);
        }
        if matches!(desc.kind, 2 | 3) {
            let mut rtvs = device.rtvs.lock().unwrap_or_else(|e| e.into_inner());
            for i in 0..desc.count {
                rtvs.insert(start + u64::from(i) * stride, None);
                graphics::targets::written(start + u64::from(i) * stride);
            }
        }
    }
    if address != 0 {
        let gpu = if desc.flags & 1 != 0 { start } else { 0 };
        println!(
            "oldwolf descriptor heap placed | slot=14 kind={} cpu={start:#x} gpu={gpu:#x} bytes={bytes} descriptors={}",
            desc.kind, desc.count
        );
    }
    unsafe {
        output(
            ViewHeap {
                header: Header::new(&VIEW_HEAP_METHODS),
                draw_tables,
                desc,
                start,
                device,
                _storage: storage,
                queued_roots: std::sync::atomic::AtomicU32::new(0),
            },
            out,
        )
    }
}

unsafe extern "system" fn view_heap_desc(this: This, out: *mut ViewHeapDesc) {
    if !out.is_null() {
        unsafe { out.write((*this.cast::<ViewHeap>()).desc) };
    }
}

unsafe extern "system" fn view_heap_start(this: This) -> u64 {
    unsafe { (*this.cast::<ViewHeap>()).start }
}

unsafe extern "system" fn view_heap_gpu_start(this: This) -> u64 {
    let heap = unsafe { &*this.cast::<ViewHeap>() };
    if heap.desc.flags & 1 != 0 {
        heap.start
    } else {
        0
    }
}

unsafe extern "system" fn view_increment(_: This, kind: u32) -> u32 {
    descriptors::stride(kind).unwrap_or(0) as u32
}

unsafe extern "system" fn create_rtv(
    this: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    descriptors::update_attachment(this, resource, desc.cast(), handle, false);
}

unsafe extern "system" fn create_dsv(
    this: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    descriptors::update_attachment(this, resource, desc.cast(), handle, true);
}

#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    _rects: *const c_void,
) {
    let list = unsafe { &*this.cast::<List>() };
    let target = descriptors::lookup_attachment(&list.device, handle).ok();
    let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
    let mut aspects = vk::ImageAspectFlags::empty();
    if flags & 1 != 0 {
        aspects |= vk::ImageAspectFlags::DEPTH;
    }
    if flags & 2 != 0 {
        aspects |= vk::ImageAspectFlags::STENCIL;
    }
    if !state.closed
        && count == 0
        && (1..=3).contains(&flags)
        && (flags & 1 == 0 || (0.0..=1.0).contains(&depth))
        && let Some(target) = target
        && target.image().aspect.contains(aspects)
        && target.read_only & flags == 0
    {
        state.commands.push(Command::ClearDepth {
            target,
            value: vk::ClearDepthStencilValue {
                depth,
                stencil: u32::from(stencil),
            },
            aspects,
        });
    } else {
        state.error = Some(com::INVALID_ARGUMENT);
    }
}

unsafe extern "system" fn clear_rtv(
    this: This,
    handle: u64,
    value: *const [f32; 4],
    count: u32,
    _rects: *const c_void,
) {
    let list = unsafe { &*this.cast::<List>() };
    let target = descriptors::lookup_attachment(&list.device, handle).ok();
    let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
    if !state.closed
        && count == 0
        && let (Some(target), Some(&value)) = (target, unsafe { value.as_ref() })
        && target.image().aspect == vk::ImageAspectFlags::COLOR
    {
        state.commands.push(Command::Clear { target, value });
    } else {
        state.error = Some(com::INVALID_ARGUMENT);
    }
}

/// List slots 71/72 (0x238/0x240): bottom-of-pipe writes `(address, value,
/// flush, flags)`. In the 64-bit form flag 1 writes the GPU timestamp, flag 2
/// the system timestamp.
/// Whether `[address, address + bytes)` is committed memory.
fn committed(address: u64, bytes: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let end = address.saturating_add(bytes as u64);
    let mut at = address;
    while at < end {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let got = unsafe { VirtualQuery(at as *const c_void, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
        if got == 0 || info.State != MEM_COMMIT {
            return false;
        }
        at = info.BaseAddress as u64 + info.RegionSize as u64;
    }
    true
}

/// List slot 62 (0x1f0), `CopyMemoryToMemoryX(destination, source, size, flags)`.
unsafe extern "system" fn copy_memory(this: This, dst: u64, src: u64, bytes: u64, _flags: u32) {
    let list = unsafe { &*this.cast::<List>() };
    let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
    if state.closed {
        state.error = Some(com::INVALID_ARGUMENT);
        return;
    }
    if dst != 0 && src != 0 && bytes != 0 {
        state.commands.push(Command::CopyMemory {
            dst, src, bytes: bytes as usize,
            leases: [crate::guest::AddressLease::capture(dst, bytes), crate::guest::AddressLease::capture(src, bytes)],
        });
    }
}

/// `OLDWOLF_TRACE_SYNC=1`: log the first use of each address by a
/// bottom-of-pipe write, an applied write and a memory wait.
fn trace_sync_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_TRACE_SYNC").is_some_and(|v| v == "1"))
}

fn trace_sync(kind: &str, address: u64, detail: std::fmt::Arguments) {
    if !trace_sync_enabled() {
        return;
    }
    static SEEN: std::sync::Mutex<Vec<(u8, u64)>> = std::sync::Mutex::new(Vec::new());
    let tag = kind.as_bytes()[0];
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() >= 4096 || seen.contains(&(tag, address)) {
        return;
    }
    seen.push((tag, address));
    drop(seen);
    eprintln!("oldwolf sync trace | {kind} address={address:#x} {detail}");
}

fn push_write(this: This, address: u64, value: Written, bytes: usize) {
    trace_sync("record-write", address, format_args!("bytes={bytes} value={}", match value {
        Written::Value(v) => format!("{v:#x}"),
        Written::GpuTimestamp => "gpu-time".into(),
        Written::SystemTimestamp => "system-time".into(),
    }));
    let list = unsafe { &*this.cast::<List>() };
    let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
    if state.closed || address == 0 || !address.is_multiple_of(bytes as u64) {
        state.error = Some(com::INVALID_ARGUMENT);
        return;
    }
    // A title may record a signal before it records its first wait on that
    // address. Capture the write here, before the observed-label filter.
    if labels::trace_lifecycle() && let Written::Value(value) = value {
        static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let id = *state.label_trace_id.get_or_insert_with(|| NEXT_ID.fetch_add(1, Ordering::Relaxed));
        let thread = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        eprintln!("oldwolf label lifecycle record | id={id} list={:#x} thread={thread} command={} address={address:#x} value={value:#x} bytes={bytes} error={:x?}", this.addr(), state.commands.len(), state.error);
    }
    labels::record_write(address, bytes, value, this.addr(), state.commands.len());
    state.commands.push(Command::Write {
        address, value, bytes, lease: crate::guest::AddressLease::capture(address, bytes as u64),
    });
}

/// What the title asks a store or a flush to do besides, each kind once.
fn note_flush(what: &'static str, flush: u32, flags: u32) {
    static SEEN: std::sync::Mutex<Vec<(&str, u32, u32)>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() < 64 && !seen.contains(&(what, flush, flags)) {
        seen.push((what, flush, flags));
        eprintln!("oldwolf title flush | {what} flush={flush:#x} flags={flags:#x}");
    }
}

unsafe extern "system" fn write32(this: This, address: u64, value: u32, flush: u32, flags: u32) {
    note_flush("write32", flush, flags);
    push_write(this, address, Written::Value(u64::from(value)), 4);
}

unsafe extern "system" fn write64(this: This, address: u64, value: u64, flush: u32, flags: u32) {
    note_flush("write64", flush, flags);
    let value = match flags {
        1 => Written::GpuTimestamp,
        2 => Written::SystemTimestamp,
        _ => Written::Value(value),
    };
    push_write(this, address, value, 8);
}

/// `ResolveQueryData(heap, type, first, count, buffer, offset)` (slot 30).
/// No query runs: once the list has run each result is a plausible value,
/// occlusion passes (nothing is culled by a query), timestamps are the GPU
/// clock, pipeline statistics zero.
unsafe extern "system" fn resolve_queries(
    this: This, heap: This, kind: u32, first: u32, count: u32, buffer: This, offset: u64,
) {
    if count == 0 { return }
    let list = unsafe { &*this.cast::<List>() };
    let Some(dst) = (unsafe { Ref::<Resource>::borrow_raw(buffer) }) else { return };
    if !ptr::eq(&*dst.device, &*list.device) { return }
    let (value, stride) = match kind {
        0 => (Written::Value(1 << 20), 8),
        1 => (Written::Value(1), 8),
        2 => (Written::GpuTimestamp, 8),
        3 => (Written::Value(0), 88),
        _ if !title_memory::query_ranges() => (Written::Value(0), 16),
        _ => {
            title_memory::refused("ResolveQueryData", dst.guest_address().unwrap_or(0), 0, "unknown result layout");
            return;
        }
    };
    let bytes = u64::from(count) * stride;
    let valid_heap = !title_memory::query_ranges()
        || (unsafe { Ref::<crate::query::QueryHeap>::borrow_raw(heap) }).is_some_and(|heap|
            heap.accepts(&list.device, kind, first, count));
    if !offset.is_multiple_of(8) || !valid_heap ||
        !dst.buffer_size().is_some_and(|len| offset.checked_add(bytes).is_some_and(|end| end <= len)) {
        title_memory::refused("ResolveQueryData", dst.guest_address().unwrap_or(0), bytes, "invalid heap range or destination");
        return;
    }
    let lease = dst.address_lease(offset, bytes);
    let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
    if state.closed {
        state.error = Some(com::INVALID_ARGUMENT);
    } else {
        state.commands.push(Command::ResolveQueries(QueryWrite { dst, offset, count, stride, value, lease }));
    }
}

/// List state the native path has no use for yet: any arguments, nothing
/// returned (the caller cleans its own stack on Win64).
unsafe extern "system" fn ignored_state(_: This) {}

unsafe extern "system" fn skipped_work<const SLOT: usize>(_: This) {
    if SLOT == 61 {
        crate::status::skip(&crate::status::SKIPPED_INDIRECT, "indirect_unimplemented_slot");
    } else {
        crate::status::skip(&crate::status::SKIPPED_MESH, "mesh_unimplemented_slot");
    }
    static SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = SKIPPED.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 4 || n.is_power_of_two() {
        println!("oldwolf GPU-generated work skipped | slot={SLOT} n={n}");
    }
}

/// List slot 101 (0x328), `DriverHintX(feature, value)`: no hints.
unsafe extern "system" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    0
}

pub(crate) fn has_observed_wait(address: u64, bytes: u64) -> bool {
    labels::intersects(address, bytes)
}

pub(crate) fn note_wait_write(address: u64, bytes: u64, source: &'static str) {
    labels::note_write(address, bytes, source, None);
}

fn push_wait(this: This, address: u64, comparison: u32, reference: u64, wide: bool) {
    labels::observe(address, wide);
    if trace_sync_enabled() {
        trace_sync("wait", address, format_args!(
            "comparison={comparison} reference={reference} wide={wide} current={:#x}",
            Command::wait_read(address, wide)
        ));
    }
    let list = unsafe { &*this.cast::<List>() };
    let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
    if state.closed {
        state.error = Some(com::INVALID_ARGUMENT);
        return;
    }
    state.commands.push(Command::WaitValue { address, comparison, reference, wide });
    if wait_acquire() {
        push_sync(&mut state.commands, sync_scope::SyncScope::FULL);
    }
}

/// D3D12.X orders shader memory only where the title asks (ResourceBarrier,
/// FlushPipelineX, the flush of Write*BottomOfPipeX before a Wait*X). With
/// `OLDWOLF_SYNC_SHADER_BUFFERS=0` our own barrier after every writer is gone,
/// so the consumer side of a label wait takes one full dependency here: work
/// after the wait sees everything submitted before it on the queue.
/// `OLDWOLF_WAIT_ACQUIRE=0|1` overrides; default = on exactly when the own
/// writer barriers are off.
fn wait_acquire() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| wait_acquire_from(std::env::var_os("OLDWOLF_WAIT_ACQUIRE").as_deref(), sync_shader_buffers()))
}

fn wait_acquire_from(var: Option<&std::ffi::OsStr>, own_writer_barriers: bool) -> bool {
    match var {
        Some(v) => v != "0",
        None => !own_writer_barriers,
    }
}

/// List slots 73/74 (0x248/0x250): wait on a 32 or 64-bit value.
unsafe extern "system" fn wait_value(this: This, address: u64, comparison: u32, reference: u64) {
    push_wait(this, address, comparison, reference, false);
}

unsafe extern "system" fn wait_value64(this: This, address: u64, comparison: u32, reference: u64) {
    push_wait(this, address, comparison, reference, true);
}

unsafe extern "system" fn present_x(
    this: This,
    plane_count: u32,
    plane: *const PresentPlane,
    _parameters: *const c_void,
) -> HResult {
    // One plane, or on Series S the scene and the interface over it.
    if !(1..=2).contains(&plane_count) {
        eprintln!("oldwolf present of so many planes is not there | planes={plane_count}");
        return com::NOT_IMPLEMENTED;
    }
    if plane.is_null() {
        return com::INVALID_ARGUMENT;
    }
    let queue = unsafe { &*this.cast::<Queue>() };
    let planes = unsafe { std::slice::from_raw_parts(plane, plane_count as usize) };
    let shown = |plane: &PresentPlane| {
        if plane.count != 1 || plane.resources.is_null() {
            return None;
        }
        unsafe { Ref::<Resource>::borrow_raw(plane.resources.read()) }
            .filter(|resource| ptr::eq(&*queue.device, &*resource.device))
    };
    let plane = &planes[0];
    let Some(resource) = shown(plane) else {
        return com::INVALID_ARGUMENT;
    };
    let over = match planes.get(1) {
        Some(second) => {
            let Some(over) = shown(second) else {
                return com::INVALID_ARGUMENT;
            };
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                let say = |r: &Resource| format!("{}x{} format={}", r.desc.width, r.desc.height, r.desc.format);
                println!(
                    "oldwolf present of two planes | scene {} | over it {} color_space={} rects={} placed={}",
                    say(&resource), say(&over), second.color_space,
                    !second.source_rects.is_null(), !second.destination.is_null()
                );
            });
            Some(over)
        }
        None => None,
    };
    let Some(hwnd) = victory_hle::oldwolf_graphics::title_window() else {
        return com::FAIL;
    };
    crate::status::watch(hwnd as usize);
    queue.schedule(Work::Present {
        source: resource,
        over,
        hwnd,
        token: plane.frame_token,
    })
}

impl Queue {
    fn schedule(&self, work: Work) -> HResult {
        if self.device.removed.load(Ordering::Acquire) {
            return DEVICE_REMOVED;
        }
        if core_threads::enabled() {
            return self.device.schedule_core_threads(&self.lane, work);
        }
        let asynchronous = crate::title::window_wait::offload_window_queue()
            || labels::async_ingress() && work.can_publish_label();
        // Admit all calls before acquiring the native lock. A later async
        // signal must be ordered behind an earlier synchronous execute.
        {
            let mut ingress = self.device.queue_ingress.lock().unwrap_or_else(|e| e.into_inner());
            if let Work::Signal(fence, value) = &work {
                fence.note_queue_signal(Arc::as_ptr(&self.lane).addr(), *value);
            }
            if labels::trace_lifecycle() && let Work::Execute(lists) = &work {
                for list in lists {
                    if let Some(id) = list.label_trace_id {
                        eprintln!("oldwolf label lifecycle ingress | id={id} list={:#x} lane={:#x}", list.origin_list, Arc::as_ptr(&self.lane).addr());
                    }
                }
            }
            if labels::enabled() && let Work::Execute(lists) = &work {
                for list in lists {
                    for &(address, _, value, _) in &list.labels {
                        labels::note_executed(address, value);
                    }
                }
            }
            ingress.push_back((self.lane.clone(), work));
        }
        if asynchronous {
            scheduler::note_pending(&self.device);
            return com::OK;
        }
        // fps8-01 trace: the title's Execute thread waited ~0.9 s per frame
        // here while the pump thread submitted the previous lists. The work is
        // already in ingress and the holder (or the pending ticker within 1 ms)
        // runs it, as for the window thread and label lists.
        let mut native = if async_when_busy() && !crate::title::window_wait::on_window_thread() {
            match self.device.native_queue.try_lock() {
                Ok(native) => native,
                Err(std::sync::TryLockError::Poisoned(poison)) => poison.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    scheduler::note_pending(&self.device);
                    return com::OK;
                }
            }
        } else {
            crate::title::window_wait::lock(&self.device.native_queue, "native queue schedule lock")
        };
        if self.device.removed.load(Ordering::Acquire) {
            return DEVICE_REMOVED;
        }
        let result = Scheduler::pump(&self.device, &mut native);
        match result {
            Ok(()) => com::OK,
            Err(error) if crate::image_memory::scratch_budget() && crate::copy_backing::allocation_error(&error) => {
                eprintln!("oldwolf queue memory exhausted | {error:#}");
                com::OUT_OF_MEMORY
            }
            Err(error) => {
                self.device.removed.store(true, Ordering::Release);
                eprintln!("oldwolf queue work failed | {error:#}");
                DEVICE_REMOVED
            }
        }
    }
}

static OWNED_BUFFERS_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub(super) fn owned_buffers_epoch() -> u64 {
    OWNED_BUFFERS_EPOCH.load(Ordering::Acquire)
}

impl Device {
    fn track_buffer(&self, buffer: &Arc<Buffer>) {
        self.owned_min.fetch_min(buffer.address, Ordering::Relaxed);
        self.owned_max
            .fetch_max(buffer.address.saturating_add(buffer.size), Ordering::Relaxed);
        self.buffers
            .write()
            .unwrap_or_else(|error| error.into_inner())
            .insert(buffer.address, Arc::downgrade(buffer));
        OWNED_BUFFERS_EPOCH.fetch_add(1, Ordering::Release);
    }

    #[inline]
    pub(super) fn may_be_owned_buffer(&self, address: u64) -> bool {
        let min = self.owned_min.load(Ordering::Relaxed);
        address >= min && address < self.owned_max.load(Ordering::Relaxed)
    }

    pub(super) fn owned_buffer_at(&self, address: u64) -> Option<Arc<Buffer>> {
        let buffers = self.buffers.read().unwrap_or_else(|error| error.into_inner());
        let (&base, weak) = buffers.range(..=address).next_back()?;
        let buffer = weak.upgrade()?;
        (address - base < buffer.size).then_some(buffer)
    }

    pub(super) fn has_gone_resident_targets(&self) -> bool {
        self.gone_resident_targets.load(Ordering::Acquire) != 0
    }

    /// Called ONLY from verified lock-free title COM API entry points
    /// (`create_committed_resource`, `create_placed_resource`, `update_attachment`,
    /// `update_shader_view`) — never while holding `rtvs`, `views`, `descriptor_gate`,
    /// or `native_queue`, and never from recorder or core2 order threads.
    pub(super) fn reclaim_before_new_target(&self, desc: &ResourceDesc) {
        if desc.flags & 7 != 0
            && crate::title_look::remaking()
            && !core2::recording()
            && !core2::on_order_thread()
            && self.has_gone_resident_targets()
        {
            self.reclaim_gone_targets("before new target");
        }
    }

    /// Counts currently materialized render targets in `address_images`: `(images, bytes)`.
    pub(super) fn active_target_stats(&self) -> (u64, u64) {
        let states: Vec<_> = {
            let images = self.address_images.lock().unwrap_or_else(|e| e.into_inner());
            images.values().filter_map(std::sync::Weak::upgrade).collect()
        };
        let mut count = 0u64;
        let mut bytes = 0u64;
        for state in states {
            if let Some(img) = state.image.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                count += 1;
                bytes = bytes.saturating_add(img.memory_bytes());
            }
        }
        (count, bytes)
    }

    /// Waits for all in-flight GPU work to finish, then destroys (or defers via
    /// `retired` if recorded-but-unsubmitted lists exist) all render targets that
    /// the title has already released.
    pub(super) fn reclaim_gone_targets(&self, why: &'static str) -> (u64, u64) {
        if let Some(core) = self.core2.get() {
            return core.reclaim_targets(why);
        }
        if let Ok(mut queue) = self.native_queue.lock() {
            let _ = queue.drain_all(self, why);
        }
        unsafe {
            let _ = self.gpu.device.device_wait_idle();
        }
        self.reclaim_gone_targets_idle(why, true)
    }

    /// Purges all released render targets (`state.gone == true`) along with any
    /// lingering RTV/DSV, shader view, authored descriptor, and bindless references.
    /// When `drop_retired_now` is true (GPU idle AND no recording/unsubmitted
    /// command lists exist), old images/views are destroyed immediately and empty
    /// pool blocks are returned to Vulkan. Otherwise they are kept alive in
    /// `bindless.shared.retired` until all open tickets and batches complete.
    pub(super) fn reclaim_gone_targets_idle(&self, _why: &'static str, drop_retired_now: bool) -> (u64, u64) {
        let _guard = self.reclaim_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.gone_resident_targets.store(0, Ordering::Release);

        let gone_states: Vec<Arc<GuestImageState>> = {
            let mut images = self.address_images.lock().unwrap_or_else(|e| e.into_inner());
            let mut gone = Vec::new();
            images.retain(|_, weak| {
                let Some(state) = weak.upgrade() else {
                    return false;
                };
                if state.gone.load(Ordering::Acquire) {
                    gone.push(state);
                    false
                } else {
                    true
                }
            });
            gone
        };

        let mut purged_images = 0u64;
        let mut purged_bytes = 0u64;
        for state in &gone_states {
            if let Some(img) = state.image.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                purged_images += 1;
                purged_bytes = purged_bytes.saturating_add(img.memory_bytes());
            }
        }

        // 1. Remove all RTV/DSV attachment slots pointing to released targets.
        let mut extra_keep: Vec<bindless::Keep> = Vec::new();
        {
            let mut rtvs = self.rtvs.lock().unwrap_or_else(|e| e.into_inner());
            for (&handle, slot) in rtvs.iter_mut() {
                if slot.as_ref().is_some_and(descriptors::AttachmentSlot::is_gone_target) {
                    if let Some(removed) = slot.take()
                        && let Some(att) = removed.into_attachment()
                    {
                        if !drop_retired_now {
                            extra_keep.push(bindless::Keep::Attachment(att));
                        }
                    }
                    graphics::targets::written(handle);
                }
            }
        }

        // 2. Clear the backing Vulkan images on every released GuestImageState.
        for state in gone_states {
            if let Some(img) = state.image.lock().unwrap_or_else(|e| e.into_inner()).take()
                && !drop_retired_now
            {
                extra_keep.push(bindless::Keep::Image(img));
            }
        }

        // 3. Purge all shader views, standing cells, authored tokens, and bindless bindings.
        {
            let _descriptor_gate = self.descriptor_mutation();
            let mut tables = self.views.lock().unwrap_or_else(|e| e.into_inner());
            tables.purge_gone_targets_idle(extra_keep, drop_retired_now);
        }

        // 4. Return empty pooled memory blocks to Vulkan immediately when fully quiet.
        if drop_retired_now {
            self.gpu.trim_memory_blocks();
        }

        if purged_images > 0 || purged_bytes > 0 {
            crate::title_look::note_reclaimed(purged_images, purged_bytes);
        }
        (purged_images, purged_bytes)
    }

    /// Reclaims gone targets first, then takes the images of targets that nobody
    /// has used for a while ([`choose_idle_targets`]), [`IDLE_AT_ONCE`] at a time.
    /// Their views show a placeholder until a command or a shader names the target
    /// again: then it has a new image, all zero, and the next submission begins
    /// with its views on it ([`Self::show_targets_again`]).
    ///
    /// Not those with a view that holds its image in another way: a depth plane
    /// written as storage, 64 bit atomics, a texture that lies on the target.
    ///
    /// With `drop_retired_now` the caller has seen to it that the card is through
    /// with everything and that nobody records.
    pub(super) fn reclaim_resting_targets_idle(&self, drop_retired_now: bool) -> (u64, u64) {
        use std::collections::HashSet;
        let (gone_images, gone_bytes) = self.reclaim_gone_targets_idle("memory full", drop_retired_now);
        let _guard = self.reclaim_lock.lock().unwrap_or_else(|e| e.into_inner());
        let look = LOOK.load(Ordering::Relaxed);
        let (states, all): (Vec<Arc<GuestImageState>>, Vec<IdleTarget>) = {
            let images = self.address_images.lock().unwrap_or_else(|e| e.into_inner());
            images
                .iter()
                .filter_map(|(&(from, _), weak)| {
                    let state = weak.upgrade()?;
                    if state.gone.load(Ordering::Acquire) {
                        return None;
                    }
                    let (rests, bytes) = {
                        let image = state.image.lock().unwrap_or_else(|e| e.into_inner());
                        let image = image.as_ref()?;
                        (image.rests(), image.memory_bytes())
                    };
                    let end = from.saturating_add(state.lease.bytes());
                    let target = IdleTarget { from, end, last: state.last_use(), rests, bytes };
                    Some((state, target))
                })
                .unzip()
        };
        let chosen = choose_idle_targets(&all, look, IDLE_AT_ONCE);
        if chosen.is_empty() {
            return (gone_images, gone_bytes);
        }
        let views = descriptors::live_image_views(self);
        let (mut pinned, mut pinned_images) = (HashSet::new(), HashSet::new());
        for view in &views {
            if view.depth_storage.is_some()
                || view.writable && crate::image::atomic64_compatible(view.spec_format())
            {
                pinned.extend(view.resource.guest_state_ptr());
            }
            if let Some(image) = view.placed.as_ref().and_then(|texture| texture.resident_image()) {
                pinned_images.insert(Arc::as_ptr(&image).addr());
            }
        }
        for slot in self.rtvs.lock().unwrap_or_else(|e| e.into_inner()).values().flatten() {
            pinned.extend(slot.resident_guest_state_ptr());
        }

        let mut taken: Vec<Arc<Image>> = Vec::new();
        let mut taken_states: HashSet<usize> = HashSet::new();
        for at in chosen {
            let state = &states[at];
            if pinned.contains(&Arc::as_ptr(state).addr()) {
                continue;
            }
            let mut held = state.image.lock().unwrap_or_else(|e| e.into_inner());
            // Whoever wants the image says so first and then takes this lock.
            let free = held.as_ref().is_some_and(|image| !pinned_images.contains(&Arc::as_ptr(image).addr()))
                && state.last_use() == all[at].last;
            if free && let Some(image) = held.take() {
                state.given_back.store(true, Ordering::Release);
                taken_states.insert(Arc::as_ptr(state).addr());
                taken.push(image);
            }
        }
        if taken.is_empty() {
            return (gone_images, gone_bytes);
        }
        let images = taken.len() as u64;
        let bytes: u64 = taken.iter().map(|image| image.memory_bytes()).sum();
        TARGETS_GIVEN_BACK.fetch_add(images, Ordering::Relaxed);
        let was: HashSet<usize> = taken.iter().map(|image| Arc::as_ptr(image).addr()).collect();
        let mut keep: Vec<bindless::Keep> = Vec::new();
        for slot in self.rtvs.lock().unwrap_or_else(|e| e.into_inner()).values().flatten() {
            keep.extend(slot.take_deferred_for_states(&taken_states).map(bindless::Keep::Attachment));
        }
        {
            let _descriptor_gate = self.descriptor_mutation();
            let mut tables = self.views.lock().unwrap_or_else(|e| e.into_inner());
            for view in views.iter().filter(|view| view.placed.is_none()) {
                let shows = view.installed_view().is_some_and(|shown| was.contains(&Arc::as_ptr(&shown.image).addr()));
                if !shows {
                    continue;
                }
                keep.extend(view.demote_to_placeholder().map(bindless::Keep::ImageView));
                if let Some(b) = &mut tables.bindless {
                    b.rebind_view(view);
                }
            }
            tables.flush();
            keep.extend(taken.into_iter().map(bindless::Keep::Image));
            if let Some(b) = &tables.bindless {
                let mut shared = b.shared.lock().unwrap_or_else(|e| e.into_inner());
                if drop_retired_now {
                    keep.append(&mut shared.retired);
                } else {
                    shared.retired.append(&mut keep);
                }
            }
        }
        drop(keep);
        if drop_retired_now {
            self.gpu.trim_memory_blocks();
        }
        (gone_images + images, gone_bytes.saturating_add(bytes))
    }

    /// The targets that gave their images back and have new ones: their views show
    /// those from now on. For the submit thread, before a submission: what uses
    /// the new image is in this one or comes later.
    pub(super) fn show_targets_again(&self) {
        if !ANY_AGAIN.swap(false, Ordering::AcqRel) {
            return;
        }
        let states = std::mem::take(&mut *AGAIN.lock().unwrap_or_else(|e| e.into_inner()));
        let states: Vec<Arc<GuestImageState>> = states.iter().filter_map(std::sync::Weak::upgrade).collect();
        let theirs: std::collections::HashSet<usize> = states.iter().map(|state| Arc::as_ptr(state).addr()).collect();
        let views: Vec<_> = descriptors::live_image_views(self)
            .into_iter()
            .filter(|view| view.placed.is_none() && view.resource.guest_state_ptr().is_some_and(|ptr| theirs.contains(&ptr)))
            .collect();
        let mut retired = Vec::new();
        for view in &views {
            match view.materialize_view_retiring() {
                Ok((_, _, old, _)) => retired.extend(old),
                Err(error) => {
                    bindless::note("target view failed", format_args!("{error:#}"));
                    // Once more before the next submission.
                    if let Allocation::GuestImage { state, .. } = &view.resource.allocation {
                        state.show_again();
                    }
                }
            }
        }
        let _descriptor_gate = self.descriptor_mutation();
        let mut tables = self.views.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(b) = &mut tables.bindless {
            for view in &views {
                b.rebind_view(view);
            }
            for old in retired {
                b.retire_image_view(old);
            }
        }
        tables.flush();
    }

    pub(super) fn address_images_gen(&self) -> u64 {
        self.address_images_gen.load(Ordering::Acquire)
    }

    pub(super) fn find_writable_address_alias(
        &self,
        address: u64,
        desc: &ResourceDesc,
    ) -> Option<(ResourceDesc, Arc<GuestImageState>)> {
        if !title_memory::share_address_images()
            || !placed_alias_on()
            || address == 0
            || !(2..=4).contains(&desc.dimension)
            || desc.sample_count > 1
            || desc.flags & 7 != 0
            || desc.flags & 2 != 0
        {
            return None;
        }
        let (1, dst_bytes) = transfer::block(desc.format)? else {
            return None;
        };
        let (dst_kind, dst_ext, dst_levels, dst_layers) = desc.image_geometry().ok()?;
        let min_desc = ResourceDesc {
            dimension: 0,
            alignment: 0,
            width: 0,
            height: 0,
            depth_or_array_size: 0,
            mip_levels: 0,
            format: 0,
            sample_count: 0,
            sample_quality: 0,
            layout: 0,
            flags: 0,
        };
        let images = self.address_images.lock().unwrap_or_else(|e| e.into_inner());
        let range = if let Some(next) = address.checked_add(1) {
            images.range((
                std::ops::Bound::Included((address, min_desc)),
                std::ops::Bound::Excluded((next, min_desc)),
            ))
        } else {
            images.range((
                std::ops::Bound::Included((address, min_desc)),
                std::ops::Bound::Unbounded,
            ))
        };
        for ((_, src_desc), weak) in range {
            let Some(state) = weak.upgrade().filter(|s| s.lease.unchanged()) else {
                continue;
            };
            if src_desc.flags & 2 != 0 || src_desc.flags & 8 != 0 || src_desc.sample_count > 1 {
                continue;
            }
            let Ok((src_kind, src_ext, src_levels, src_layers)) = src_desc.image_geometry() else {
                continue;
            };
            if src_kind != dst_kind
                || src_ext != dst_ext
                || src_levels != dst_levels
                || src_layers != dst_layers
            {
                continue;
            }
            if crate::image::can_alias_view_format(src_desc.format, src_desc.flags, desc.format) {
                static LOGGED: Mutex<Option<std::collections::BTreeSet<[u32; 7]>>> = Mutex::new(None);
                let key = [
                    src_desc.format,
                    desc.format,
                    dst_ext.width,
                    dst_ext.height,
                    dst_ext.depth,
                    dst_levels,
                    dst_layers,
                ];
                let mut seen = LOGGED.lock().unwrap_or_else(|e| e.into_inner());
                let set = seen.get_or_insert_with(std::collections::BTreeSet::new);
                if set.len() < 128 && set.insert(key) {
                    eprintln!(
                        "oldwolf placed alias | address={address:#x} src_fmt={} flags={:#x} -> view_fmt={} {}x{}x{} levels={} layers={}",
                        src_desc.format, src_desc.flags, desc.format,
                        dst_ext.width, dst_ext.height, dst_ext.depth, dst_levels, dst_layers
                    );
                }
                return Some((*src_desc, state));
            } else if transfer::block(src_desc.format) == Some((1, dst_bytes))
                && log_addr_alias()
            {
                static MISS: Mutex<Option<std::collections::BTreeSet<[u32; 5]>>> = Mutex::new(None);
                let key = [src_desc.format, src_desc.flags, desc.format, dst_ext.width, dst_ext.height];
                let mut seen = MISS.lock().unwrap_or_else(|e| e.into_inner());
                let set = seen.get_or_insert_with(std::collections::BTreeSet::new);
                if set.len() < 64 && set.insert(key) {
                    eprintln!(
                        "oldwolf placed alias skipped | address={address:#x} src_fmt={} flags={:#x} -> view_fmt={} {}x{}x{}",
                        src_desc.format, src_desc.flags, desc.format,
                        dst_ext.width, dst_ext.height, dst_ext.depth
                    );
                }
            }
        }
        None
    }

    fn address_image_allocation(&self, address: u64, mut desc: ResourceDesc, bytes: u64) -> Allocation {
        if desc.width >= 320 && log_addr_alias() {
            static M: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if M.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 6000 {
                eprintln!(
                    "oldwolf addr image | address={address:#x} bytes={bytes:#x} fmt={} {}x{}x{} mips={} flags={:#x} dim={} layout={} shared={}",
                    desc.format, desc.width, desc.height, desc.depth_or_array_size, desc.mip_levels, desc.flags, desc.dimension, desc.layout,
                    title_memory::share_address_images() && desc.flags & 7 != 0,
                );
            }
        }
        let fresh = |canonical: ResourceDesc| Arc::new(GuestImageState {
            desc: canonical,
            image: Mutex::new(None),
            gpu_written: AtomicBool::new(false),
            lease: crate::guest::AddressLease::capture(address, bytes),
            named: AtomicU64::new(0),
            sampled: AtomicU64::new(0),
            held: AtomicU64::new(0),
            gone: AtomicBool::new(false),
            attached: AtomicU64::new(0),
            given_back: AtomicBool::new(false),
        });
        let state = if title_memory::share_address_images() && desc.flags & 7 != 0 {
            desc.alignment = 0;
            let mut images = self.address_images.lock().unwrap_or_else(|e| e.into_inner());
            let key = (address, desc);
            if let Some(existing) = images.get(&key).and_then(std::sync::Weak::upgrade)
                .filter(|state| state.lease.unchanged()) {
                existing
            } else {
                if images.len() >= 4096 && images.len().is_power_of_two() {
                    images.retain(|_, state| state.strong_count() != 0);
                }
                if log_addr_alias() {
                    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                    for ((a, other), weak) in images.iter() {
                        if *a == address && *other != desc && weak.strong_count() != 0
                            && N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 600 {
                            eprintln!(
                                "oldwolf addr alias | address={address:#x} new=[fmt={} {}x{}x{} mips={} flags={:#x} dim={} layout={}] old=[fmt={} {}x{}x{} mips={} flags={:#x} dim={} layout={}]",
                                desc.format, desc.width, desc.height, desc.depth_or_array_size, desc.mip_levels, desc.flags, desc.dimension, desc.layout,
                                other.format, other.width, other.height, other.depth_or_array_size, other.mip_levels, other.flags, other.dimension, other.layout,
                            );
                        }
                    }
                }
                let state = fresh(desc);
                images.insert(key, Arc::downgrade(&state));
                drop(images);
                self.address_images_gen.fetch_add(1, Ordering::Release);
                state
            }
        } else if let Some((_, aliased)) = self.find_writable_address_alias(address, &desc) {
            aliased
        } else {
            fresh(desc)
        };
        Allocation::GuestImage { address, state }
    }

    pub(super) fn owned_buffer_range_at(&self, address: u64, size: u64) -> Option<(u64, u64)> {
        let buffers = self.buffers.read().unwrap_or_else(|error| error.into_inner());
        let (&base, weak) = buffers.range(..=address).next_back()?;
        let buffer = weak.upgrade()?;
        (address - base).checked_add(size)
            .is_some_and(|end| end <= buffer.size)
            .then_some((base, buffer.size))
    }

    fn copy_root_range(&self, address: u64) -> Option<(u64, bool, u64)> {
        let (kind, base, size, _) = self.live_guest_resources.find_covering(address, 4)?;
        let end = base.checked_add(size)?;
        let len = end.checked_sub(address)?;
        let guest = kind != "owned-buffer";
        if guest && !crate::guest::root_range_access(address, len, false) { return None; }
        Some((len, guest, base))
    }

    fn buffer_at_for(&self, address: u64, size: u64, owner: &'static str) -> Result<(Arc<Buffer>, u64)> {
        let buffers = self.buffers.read().unwrap_or_else(|error| error.into_inner());
        let near = buffers.range(..=address).next_back().map(|(&base, weak)| (base, weak.upgrade()));
        drop(buffers);
        match near {
            Some((base, Some(buffer))) if (address - base).checked_add(size).is_some_and(|end| end <= buffer.size) => {
                return Ok((buffer, address - base));
            }
            Some((base, None)) => {
                let mut buffers = self.buffers.write().unwrap_or_else(|error| error.into_inner());
                if buffers.get(&base).is_some_and(|weak| weak.strong_count() == 0) {
                    buffers.remove(&base);
                }
            }
            _ => {}
        }
        crate::guest::buffer_at_for(&self.gpu, address, size, owner)
    }

    fn descriptor_mutation(&self) -> Option<std::sync::MutexGuard<'_, ()>> {
        (crate::fault::strict_lifetime() && descriptor_gate_on()).then(|| {
            if spin_descriptor_gate() && !crate::title::window_wait::on_window_thread() {
                // fps8-01 trace: the 5 title record threads wait 85 % of the time
                // here while the gate is held only ~30 %: each handoff parks and
                // wakes a thread (~tens of us) for ~30 us of work. Spin up to
                // ~25 us (i5-9600K PAUSE ~140 cycles) before parking.
                for round in 0..16u32 {
                    match self.descriptor_gate.try_lock() {
                        Ok(gate) => return gate,
                        Err(std::sync::TryLockError::Poisoned(poison)) => return poison.into_inner(),
                        Err(std::sync::TryLockError::WouldBlock) => {}
                    }
                    for _ in 0..(1u32 << round.min(6)) {
                        std::hint::spin_loop();
                    }
                }
            }
            crate::title::window_wait::lock(&self.descriptor_gate, "descriptor publication fence")
        })
    }

    fn core_threads_runtime(&self) -> Result<&Arc<core_threads::CoreThreads>> {
        if let Some(rt) = self.core_threads.get() {
            return Ok(rt);
        }
        let created = core_threads::CoreThreads::new(self)?;
        let _ = self.core_threads.set(created);
        Ok(self.core_threads.get().expect("initialized core_threads"))
    }

    fn core2_runtime(&self) -> Result<&Arc<core2::Core>> {
        if let Some(core) = self.core2.get() {
            return Ok(core);
        }
        let _starting = self.queue_ingress.lock().unwrap_or_else(|e| e.into_inner());
        if self.core2.get().is_none() {
            let _ = self.core2.set(core2::Core::new(self)?);
        }
        Ok(self.core2.get().expect("just started"))
    }

    fn schedule_core_threads(&self, lane: &Arc<Lane>, work: Work) -> HResult {
        if core2::enabled() {
            return match self.core2_runtime() {
                Ok(core) => core.schedule(lane, work),
                Err(error) => {
                    self.removed.store(true, Ordering::Release);
                    eprintln!("oldwolf core2 init failed | {error:#}");
                    DEVICE_REMOVED
                }
            };
        }
        match self.core_threads_runtime() {
            Ok(rt) => rt.schedule(lane, work),
            Err(error) => {
                self.removed.store(true, Ordering::Release);
                eprintln!("oldwolf core_threads init failed | {error:#}");
                DEVICE_REMOVED
            }
        }
    }

    /// Runs queued work whose memory wait is now met (or given up), unless
    /// a submit holds the queue (it pumps when done).
    pub(super) fn poke_waits(&self) {
        if core_threads::enabled() {
            if let Some(rt) = self.core_threads.get() {
                rt.wake_waiters();
            }
            if let Some(core) = self.core2.get() {
                core.poke();
            }
            return;
        }
        if crate::title::window_wait::offload_window_queue() {
            return;
        }
        let Ok(mut native) = self.native_queue.try_lock() else {
            return;
        };
        if !self.removed.load(Ordering::Acquire)
            && let Err(error) = Scheduler::pump(self, &mut native)
        {
            if !crate::image_memory::scratch_budget() || !crate::copy_backing::allocation_error(&error) {
                self.removed.store(true, Ordering::Release);
            }
            eprintln!("oldwolf queue work after a memory wait failed | {error:#}");
        }
    }

    pub(crate) fn signal_fence(&self, fence: &Fence, value: u64) -> HResult {
        if core_threads::enabled() {
            if self.removed.load(Ordering::Acquire) {
                return DEVICE_REMOVED;
            }
            fence.set(value, "Fence::Signal");
            if let Some(rt) = self.core_threads.get() {
                rt.notify_cpu_fence(fence.address(), value);
            }
            if let Some(core) = self.core2.get() {
                core.poke();
            }
            return com::OK;
        }
        if scheduler::async_cpu_fence_signal() {
            if self.removed.load(Ordering::Acquire) { return DEVICE_REMOVED; }
            fence.set(value, "Fence::Signal");
            scheduler::note_pending(self);
            self.poke_waits();
            return com::OK;
        }
        let mut native = crate::title::window_wait::lock(&self.native_queue, "CPU fence signal queue lock");
        if self.removed.load(Ordering::Acquire) {
            return DEVICE_REMOVED;
        }
        fence.set(value, "Fence::Signal");
        match Scheduler::pump(self, &mut native) {
            Ok(()) => com::OK,
            Err(error) => {
                self.removed.store(true, Ordering::Release);
                eprintln!("oldwolf CPU fence signal released failed queue work | {error:#}");
                DEVICE_REMOVED
            }
        }
    }
}

fn present_resource(queue: &Queue, resource: &Resource, hwnd: usize) -> Result<()> {
    ensure!(
        ptr::eq(&*queue.device, &*resource.device),
        "present source belongs to another device"
    );
    crate::title::window_wait::lock(&queue.device.native_queue, "present queue lock").present(resource, hwnd)
}

/// Whether a queue maps pages for the GPU in its order.
pub(crate) fn pages_in_order() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    core2::enabled() && *ON.get_or_init(|| std::env::var_os("OLDWOLF_PAGES_IN_ORDER").is_none_or(|v| v != "0"))
}

/// Queues the page binds kept under `id`.
///
/// # Safety
/// `queue` is one of our queues.
pub(crate) unsafe fn queue_pages(queue: This, id: u64) -> HResult {
    unsafe { &*queue.cast::<Queue>() }.schedule(Work::Pages(id))
}

unsafe extern "system" fn queue_signal(this: This, fence: This, value: u64) -> HResult {
    let queue = unsafe { &*this.cast::<Queue>() };
    let Some(fence) = (unsafe { Ref::<Fence>::borrow_raw(fence) }) else {
        return com::INVALID_ARGUMENT;
    };
    if !fence.belongs_to(&queue.device) {
        return com::INVALID_ARGUMENT;
    }
    queue.schedule(Work::Signal(fence, value))
}

unsafe extern "system" fn queue_signal_x(
    this: This,
    fence: This,
    value: u64,
    _bottom: *const u8,
    _top: *const u8,
) -> HResult {
    unsafe { queue_signal(this, fence, value) }
}

unsafe extern "system" fn queue_wait(this: This, fence: This, value: u64) -> HResult {
    let queue = unsafe { &*this.cast::<Queue>() };
    let Some(fence) = (unsafe { Ref::<Fence>::borrow_raw(fence) }) else {
        return com::INVALID_ARGUMENT;
    };
    if !fence.belongs_to(&queue.device) {
        return com::INVALID_ARGUMENT;
    }
    queue.schedule(Work::Wait(fence, value))
}

/// `ID3D12CommandQueue::SuspendX(Flags)`: the console stops the queue while the
/// title is in the background. Here the title keeps its device, so its work
/// simply stays queued in order; nothing needs saving or restoring.
unsafe extern "system" fn queue_suspend(_: This, flags: u32) -> HResult {
    eprintln!("oldwolf queue suspend | flags={flags:#x}");
    com::OK
}

unsafe extern "system" fn queue_resume(_: This) -> HResult {
    eprintln!("oldwolf queue resume");
    com::OK
}

unsafe extern "system" fn queue_desc(this: This, out: *mut QueueDesc) {
    if !out.is_null() {
        unsafe { out.write((*this.cast::<Queue>()).desc) };
    }
}

unsafe extern "system" fn timestamp_frequency(this: This, out: *mut u64) -> HResult {
    if out.is_null() {
        return com::POINTER;
    }
    let queue = unsafe { &*this.cast::<Queue>() };
    unsafe { out.write((1e9f64 / f64::from(queue.device.gpu.timestamp_period)).round() as u64) };
    com::OK
}

unsafe extern "system" fn execute(this: This, count: u32, lists: *const This) {
    if count == 0 {
        return;
    }
    let queue = unsafe { &*this.cast::<Queue>() };
    let result = (|| -> Result<Vec<Arc<RecordedList>>> {
        ensure!(!lists.is_null(), "null list array");
        let mut recorded = Vec::with_capacity(count as usize);
        for &pointer in unsafe { std::slice::from_raw_parts(lists, count as usize) } {
            let list =
                unsafe { Ref::<List>::borrow_raw(pointer) }.context("unknown command list")?;
            ensure!(
                list.kind == queue.kind && ptr::eq(&*list.device, &*queue.device),
                "incompatible queue and list"
            );
            let state = list.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(id) = state.label_trace_id {
                eprintln!("oldwolf label lifecycle execute | id={id} list={:#x} lane={:#x} closed={} error={:x?} recorded={}", pointer.addr(), Arc::as_ptr(&queue.lane).addr(), state.closed, state.error, state.recorded.is_some());
            }
            ensure!(
                state.closed && state.error.is_none(),
                "list is open or contains errors"
            );
            if let Some(commands) = &state.recorded {
                recorded.push(commands.clone());
            }
        }
        Ok(recorded)
    })();
    match result {
        Ok(recorded) if !recorded.is_empty() => {
            queue.schedule(Work::Execute(recorded));
        }
        Ok(_) => {}
        Err(error) => {
            queue.device.removed.store(true, Ordering::Release);
            eprintln!("oldwolf submitted command list failed | {error:#}");
        }
    }
}
unsafe extern "system" fn execute_x(
    this: This,
    count: u32,
    lists: *const This,
    _token: u64,
    _flags: u32,
) {
    unsafe { execute(this, count, lists) };
}

pub(crate) fn log_addr_alias() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_non_zero_env(std::env::var_os("OLDWOLF_LOG_ADDR_ALIAS").as_deref()))
}

fn parse_non_zero_env(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| v != "0")
}

/// Maximum dynamic lazy textures materialized per frame (spreads creation and
/// detile upload work smoothly across frames without stutter).
const MAX_DYNAMIC_UPLOADS_PER_FRAME: u32 = 64;

fn max_dynamic_bytes_per_frame() -> u64 {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("OLDWOLF_LAZY_BUDGET_MIB")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|&mib| mib > 0)
            .map_or(32 << 20, |mib| mib << 20)
    })
}

enum SubmitStop {
    Wait(usize),
    Memory(usize),
    Pipeline(usize),
    Yield(usize),
}

const ASYNC_RING_MAX_SLOTS: usize = 6;

fn smart_mesh_budget() -> bool {
    crate::live::on(crate::live::Id::SmartMeshBudget)
}

fn smart_mesh_max_per_submit() -> Option<usize> {
    let val = crate::live::int(crate::live::Id::SmartMeshMaxPerSubmit) as usize;
    (val > 0).then_some(val)
}

fn smart_mesh_light_max() -> Option<usize> {
    let val = crate::live::int(crate::live::Id::SmartMeshLightMax) as usize;
    (val > 0).then_some(val)
}

fn coalesce_met_waits() -> bool {
    crate::live::on(crate::live::Id::CoalesceMetWaits)
}

fn async_submit_ring() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_ASYNC_SUBMIT_RING").is_none_or(|v| v != "0"))
}

/// Startup-only in `crate::live`: the slots are made once.
fn async_ring_depth() -> usize {
    (crate::live::int(crate::live::Id::AsyncRingDepth) as usize).clamp(1, ASYNC_RING_MAX_SLOTS)
}

/// Release `descriptor_fence`, `_descriptor_gate`, and `_mappings` across sync
/// `vkWaitForFences` and `copy_delta` gather GPU fence waits so title threads
/// are never stalled on descriptor or XMem locks while the GPU executes.
/// Set `OLDWOLF_RELEASE_LOCKS_ON_WAIT=0` to keep the legacy lock scope.
fn release_locks_on_wait() -> bool {
    crate::live::on(crate::live::Id::ReleaseLocksOnWait)
}

/// `OLDWOLF_SUBMIT_HOLDS_GATE=1` = old path: the submit thread holds
/// `descriptor_gate` for the whole batch record, so no title thread can create
/// or copy a descriptor meanwhile. fps8-01 trace: the 5 title record threads
/// wait ~4.7 s / 21 s each on that, and the next frame cannot record while a
/// batch is submitted. Not needed: discovery, record reads and the record
/// snapshot take `views`; a slot replaced mid-record retires through
/// `native.retired` into a later batch (freed after this one), and the title
/// does not rewrite descriptors that submitted work uses.
fn submit_holds_gate() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_SUBMIT_HOLDS_GATE").is_some_and(|v| v == "1"))
}

/// `OLDWOLF_ASYNC_BUSY_QUEUE=1`: when another thread holds the native queue, a
/// title queue call returns after ingress; the holder or the pending ticker runs
/// it in order. Off by default: fps14-01 measured no gain (the title then waits
/// on the producer label instead), 1.62 s vs 1.43 s world frames.
fn async_when_busy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_ASYNC_BUSY_QUEUE").is_some_and(|v| v == "1"))
}

/// `OLDWOLF_DESCRIPTOR_GATE=1` = old path: a second lock around every descriptor
/// create/copy, heap create/drop, eviction and graphics draw prepare. Every one
/// of those holders also takes `views` for the same work (compute dispatch
/// prepare never took the gate), so the gate only doubled the lock handoffs of
/// the 5 title record threads (fps8-01: 85 % of their time waiting, work inside
/// tiny). On the console these calls are plain memory writes with no lock
/// (GDKX d3d12_xs.h: inline CreateConstantBufferView = two u64 stores,
/// CopyDescriptorsSimple = an SSE copy loop).
fn descriptor_gate_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_DESCRIPTOR_GATE").is_some_and(|v| v == "1"))
}

/// `views` lock: a reader/writer lock that spins briefly before parking
/// (`OLDWOLF_SPIN_VIEWS=0` = park at once). `lock()` is the exclusive side, so
/// every old call site keeps its meaning; draw prepares read in parallel
/// (`descriptors::ViewsAccess`). Holders run for microseconds, so a park/wake
/// handoff costs more than the work; with 5 record threads that chain was the frame.
pub(crate) struct SpinRw<T>(std::sync::RwLock<T>);

// Parallel readers are sound only if the tables have no hidden `&self` mutation.
const _: fn() = || {
    fn sync<T: Sync>() {}
    sync::<descriptors::Tables>();
};

macro_rules! spin_acquire {
    ($try:expr) => {
        if spin_views() {
            for round in 0..12u32 {
                match $try {
                    Ok(guard) => return Ok(guard),
                    Err(std::sync::TryLockError::Poisoned(poison)) => return Err(poison),
                    Err(std::sync::TryLockError::WouldBlock) => {}
                }
                for _ in 0..(1u32 << round.min(6)) {
                    std::hint::spin_loop();
                }
            }
        }
    };
}

impl<T> SpinRw<T> {
    #[inline]
    pub(crate) fn lock(&self) -> std::sync::LockResult<std::sync::RwLockWriteGuard<'_, T>> {
        spin_acquire!(self.0.try_write());
        self.0.write()
    }

    #[inline]
    pub(crate) fn read(&self) -> std::sync::LockResult<std::sync::RwLockReadGuard<'_, T>> {
        spin_acquire!(self.0.try_read());
        self.0.read()
    }
}

/// `OLDWOLF_VIEWS_READ_FAST=0` = draw prepare holds `views` exclusively (old).
pub(super) fn views_read_fast() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_VIEWS_READ_FAST").is_none_or(|v| v != "0"))
}

/// Batch discovery reads `views` shared and takes it exclusively only for a
/// handle that changed (`OLDWOLF_DISCOVERY_READ=0` = exclusive, old). It held
/// `views` 118-200 ms per world frame (fps20..fps30), blocking every draw prepare.
fn discovery_read() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| views_read_fast() && std::env::var_os("OLDWOLF_DISCOVERY_READ").is_none_or(|v| v != "0"))
}

/// `OLDWOLF_DISCOVERY_CHUNK=<n>`: batch discovery gives up `views` every n
/// commands (default 64; 0 = hold it for the whole batch, old path).
fn discovery_chunk() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("OLDWOLF_DISCOVERY_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(64))
}

fn spin_views() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_SPIN_VIEWS").is_none_or(|v| v != "0"))
}

/// `OLDWOLF_SPIN_DESCRIPTOR_GATE=1`: spin ~25 us on a busy gate before parking.
/// Off by default: with it on (fps15-01, fps17-01) the faster title hit the
/// vs=0a2ea81c G-buffer stalls and a device loss in the first world frames.
fn spin_descriptor_gate() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_SPIN_DESCRIPTOR_GATE").is_some_and(|v| v == "1"))
}

/// With `release_locks_on_wait`, keep the title-memory mapping lock across the
/// GPU wait (`OLDWOLF_RELEASE_KEEP_MAPPINGS=0` = drop it too, as before). Only
/// the descriptor locks stall title recording; a remap while the batch reads
/// imported title memory is the suspect of the fps9-01 hang.
fn release_keeps_mappings() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_RELEASE_KEEP_MAPPINGS").is_none_or(|v| v != "0"))
}

#[derive(Clone, Copy)]
enum DeferredCpuOp {
    Write {
        address: u64,
        value: Written,
        bytes: usize,
        lease: crate::guest::AddressLease,
        is_label: bool,
    },
    CopyMemory {
        dst: u64,
        src: u64,
        bytes: usize,
        leases: [crate::guest::AddressLease; 2],
    },
}

struct SubmitSlot {
    pool: vk::CommandPool,
    command: vk::CommandBuffer,
    copy_commands: Option<[vk::CommandBuffer; 2]>,
    delta_command: vk::CommandBuffer,
    fence: vk::Fence,
    timestamps: vk::QueryPool,
    /// Private descriptor record snapshot pages (`slot_record_snapshot`).
    records_arena: Option<Buffer>,
    in_flight: Option<InFlightSubmission>,
}

struct InFlightSubmission {
    seq: u64,
    batch_number: u64,
    frame: u64,
    cut: &'static str,
    cmd_count: usize,
    submitting_at: Instant,
    submitted_at: Instant,
    prepare_elapsed: Duration,
    has_copy_writes: bool,
    written_copy_ids: Vec<u64>,
    /// GPU times the title asked for inside this batch (`read_title_times`).
    title_times: u32,
    /// Title pages the GPU writes; later batches that touch them wait.
    gpu_written: CpuRanges,
    /// The same writes by copy, and those that bypass the copies
    /// (`OLDWOLF_SAME_COPY_NO_DRAIN` only, else empty).
    copy_writers: crate::copy_backing::CopyWriters,
    bypass_writes: crate::copy_backing::WrittenRanges,
    /// Submitted with `OLDWOLF_SAME_COPY_NO_DRAIN` on: `copy_writers` and
    /// `bypass_writes` are filled, so drain may skip it.
    tracked: bool,
    has_non_label_cpu_ops: bool,
    has_descriptor_copies: bool,
    cpu_ranges: CpuRanges,
    batch_queries: vk::QueryPool,
    trace: checkpoints::Trace,
    copy_batch: Option<(vk::CommandBuffer, vk::CommandBuffer, crate::copy_backing::Prepared)>,
    direct_writes: Vec<(u64, u64)>,
    guest_writes: writeback::Batch,
    copy_uploads: Vec<(Arc<placed::Texture>, placed::Upload)>,
    dynamic_uploads: Vec<(Arc<descriptors::View>, placed::Upload)>,
    dispatched: Vec<pipeline::RecordedDispatch>,
    native_done: Vec<pipeline::RecordedNative>,
    resolved_buffers: Vec<BufferView>,
    copy_scratch: Vec<Buffer>,
    detile_scratch: Option<Arc<Buffer>>,
    retired_views: Vec<bindless::Keep>,
    cpu_ops: Vec<DeferredCpuOp>,
    pending_signals: Vec<(Ref<Fence>, u64)>,
    keep_lists: Vec<Arc<RecordedList>>,
    slow_summary: (usize, usize, Option<String>, Option<String>),
    /// GPU marker sequence range [from, to) this batch recorded (`draw_markers`).
    marker_range: (u32, u32),
}

struct NativeQueue {
    submission_lane: (usize, u64),
    mesh_indirect: Option<indirect::MeshSnapshot>,
    texture_exports: writeback::Exports,
    gpu: Arc<Gpu>,
    slots: Vec<SubmitSlot>,
    in_flight_order: VecDeque<usize>,
    next_submit_seq: u64,
    copy_delta: Option<crate::copy_backing::delta::Runtime>,
    copy_staging: Vec<Arc<Buffer>>,
    last_batch_start: Option<u64>,
    last_pending_checkpoint: Option<(u64, Vec<u8>)>,
    totals: QueueTimes,
    presenter: Option<Presenter>,
    scheduler: Scheduler,
    frames: Option<metrics::TitleFrames>,
    /// Descriptors overwritten since the last batch; this queue waits for
    /// each batch, so they are freed when the next one starts.
    native: bindless::Shared,
    frame_index: u64,
    materialize_queue: VecDeque<Arc<descriptors::View>>,
    copy_scratch: Vec<Buffer>,
    detile_scratch: Option<Arc<Buffer>>,
    frame_upload_count: u32,
    frame_upload_bytes: u64,
    frame_budget_reset: Instant,
    frame_native_draws: u32,
    frame_mesh_draws: u32,
    prev_frame_mesh_draws: u32,
    frame_dispatches: u32,
    frame_submits: u32,
    frame_has_mesh: bool,
    world_streak: u8,
    usage_readback_frame: u64,
    last_dead_section_epoch: u64,
    ram_high_gib: u64,
    last_pool_release: Instant,
    largest_batch_commands: usize,
    present_samples: u32,
    present_producers: std::collections::HashMap<vk::Image, u64>,
    trace_present_writes: bool,
    present_writes: PresentWrites,
    discovery_static: descriptors::FastMap<u64, usize>,
    discovery_dynamic: descriptors::FastMap<u64, usize>,
    discovery_writes: descriptors::FastMap<u64, usize>,
    discovery_copy_candidates: Vec<(u64, u32)>,
    world_profile: checkpoints::WorldProfile,
    wait_diag: checkpoints::WaitDiag,
    wait_diag_frame_start: Instant,
    wait_diag_prev_gpu: std::time::Duration,
}

#[derive(Default)]
struct PresentWrites(std::collections::HashMap<vk::Image, VecDeque<PresentWrite>>);

struct PresentWrite {
    batch: u64,
    command: usize,
    operation: String,
}

impl PresentWrites {
    fn note(
        &mut self,
        image: vk::Image,
        batch: u64,
        command: usize,
        operation: impl FnOnce() -> String,
    ) {
        if self.0.len() >= 4096 && !self.0.contains_key(&image) {
            return;
        }
        let writes = self.0.entry(image).or_default();
        if writes.len() == 3 {
            writes.pop_front();
        }
        writes.push_back(PresentWrite { batch, command, operation: operation() });
    }
}

fn order_host_commands() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("OLDWOLF_ORDER_HOST_COMMANDS").is_none_or(|v| v != "0"))
}

pub(in crate::direct) fn sync_shader_buffers() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("OLDWOLF_SYNC_SHADER_BUFFERS").is_none_or(|v| v != "0"))
}

fn batch_image_cache_on() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("OLDWOLF_BATCH_IMAGE_CACHE").is_none_or(|v| v != "0"))
}

fn sync_shader_buffers_strict() -> bool {
    static STRICT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *STRICT.get_or_init(|| {
        std::env::var_os("OLDWOLF_SYNC_SHADER_BUFFERS")
            .is_some_and(|v| v.eq_ignore_ascii_case("strict") || v.eq_ignore_ascii_case("all"))
    })
}

fn fold_uav_barriers() -> bool {
    crate::live::on(crate::live::Id::FoldUavBarriers)
}

/// Narrow shader-write barriers and render-pass splitting to shaders that
/// actually write shader memory (`may_write_shader_memory`), and elide
/// redundant shader barriers immediately followed by `Command::PipelineSync`.
/// Set `OLDWOLF_PRECISE_SHADER_BARRIERS=0` to revert to unconditional barriers.
fn precise_shader_barriers() -> bool {
    crate::live::on(crate::live::Id::PreciseShaderBarriers)
}

/// Returns the folded [`sync_scope::SyncScope`] when the next GPU-executed
/// command starting at `next_idx` (skipping CPU-only post-fence
/// `Write`/`CopyMemory`) is `Command::PipelineSync`.
fn next_gpu_command_pipeline_sync(
    cmds: &[&Command],
    next_idx: Option<usize>,
) -> Option<sync_scope::SyncScope> {
    let start = next_idx?;
    let fold = fold_uav_barriers();
    let mut folded: Option<sync_scope::SyncScope> = None;
    for &cmd in &cmds[start..] {
        match cmd {
            Command::Write { .. } | Command::CopyMemory { .. } => {
                if folded.is_some() {
                    break;
                }
                continue;
            }
            Command::PipelineSync(scope) => {
                folded = Some(match folded {
                    Some(prev) => prev.fold_next(*scope),
                    None => *scope,
                });
                if !fold {
                    break;
                }
            }
            _ => break,
        }
    }
    folded
}

/// True when the next GPU-executed command starting at `next_idx` is a
/// `Command::PipelineSync` whose recorded scope covers the preceding shader
/// writes (so an extra runtime `shader_writes` barrier is redundant).
fn next_gpu_command_covers_shader_writes(
    cmds: &[&Command],
    next_idx: Option<usize>,
    wrote_compute: bool,
    wrote_graphics: bool,
    strict: bool,
) -> bool {
    let Some(scope) = next_gpu_command_pipeline_sync(cmds, next_idx) else {
        return false;
    };
    if !sync_scope::narrow_barriers() {
        return true;
    }
    scope.covers_shader_writes(wrote_compute, wrote_graphics, strict)
}

#[derive(Clone, Default)]
struct CpuRanges {
    writes: Vec<std::ops::Range<u64>>,
    reads: Vec<std::ops::Range<u64>>,
    phys_writes: Vec<(u64, u64, u64)>,
    phys_reads: Vec<(u64, u64, u64)>,
}

impl CpuRanges {
    fn from_ops(ops: &[DeferredCpuOp], resolve_phys: bool) -> Self {
        let mut out = Self::default();
        let push_phys = |dst: &mut Vec<(u64, u64, u64)>, addr: u64, bytes: u64| {
            if !resolve_phys || bytes == 0 {
                return;
            }
            for (sec, start, stop) in crate::guest::copy_physical_spans(addr, bytes) {
                if sec != 0 {
                    dst.push((sec, start, stop));
                }
            }
        };
        for op in ops {
            match *op {
                DeferredCpuOp::Write { address, bytes, is_label, .. } if !is_label => {
                    let len = bytes as u64;
                    out.writes.push(address..address.saturating_add(len));
                    push_phys(&mut out.phys_writes, address, len);
                }
                DeferredCpuOp::CopyMemory { dst, src, bytes, .. } => {
                    let len = bytes as u64;
                    out.writes.push(dst..dst.saturating_add(len));
                    out.reads.push(src..src.saturating_add(len));
                    push_phys(&mut out.phys_writes, dst, len);
                    push_phys(&mut out.phys_reads, src, len);
                }
                DeferredCpuOp::Write { .. } => {}
            }
        }
        crate::copy_backing::merge_sorted_ranges(&mut out.writes);
        crate::copy_backing::merge_sorted_ranges(&mut out.reads);
        crate::copy_backing::merge_sorted_phys(&mut out.phys_writes);
        crate::copy_backing::merge_sorted_phys(&mut out.phys_reads);
        out
    }

    fn is_empty(&self) -> bool {
        self.writes.is_empty()
            && self.reads.is_empty()
            && self.phys_writes.is_empty()
            && self.phys_reads.is_empty()
    }

    fn overlaps_read(&self, start: u64, bytes: u64, resolve_phys: bool) -> bool {
        if bytes == 0 || (self.writes.is_empty() && self.phys_writes.is_empty()) {
            return false;
        }
        let range = start..start.saturating_add(bytes);
        if crate::copy_backing::ranges_overlap(&self.writes, &range) {
            return true;
        }
        if resolve_phys && !self.phys_writes.is_empty() {
            for (sec, begin, end) in crate::guest::copy_physical_spans(start, bytes) {
                if sec != 0 && crate::copy_backing::phys_ranges_overlap(&self.phys_writes, sec, begin, end) {
                    return true;
                }
            }
        }
        false
    }

    fn overlaps_write(&self, start: u64, bytes: u64, resolve_phys: bool) -> bool {
        if bytes == 0 || self.is_empty() {
            return false;
        }
        let range = start..start.saturating_add(bytes);
        if crate::copy_backing::ranges_overlap(&self.writes, &range)
            || crate::copy_backing::ranges_overlap(&self.reads, &range)
        {
            return true;
        }
        if resolve_phys && (!self.phys_writes.is_empty() || !self.phys_reads.is_empty()) {
            for (sec, begin, end) in crate::guest::copy_physical_spans(start, bytes) {
                if sec != 0
                    && (crate::copy_backing::phys_ranges_overlap(&self.phys_writes, sec, begin, end)
                        || crate::copy_backing::phys_ranges_overlap(&self.phys_reads, sec, begin, end))
                {
                    return true;
                }
            }
        }
        false
    }

    fn overlaps_guest_image(&self, resource: &Resource, write: bool, resolve_phys: bool) -> bool {
        match resource.guest_image_range() {
            None => false,
            Some(None) => true,
            Some(Some(range)) => {
                let len = range.end.saturating_sub(range.start);
                if write {
                    self.overlaps_write(range.start, len, resolve_phys)
                } else {
                    self.overlaps_read(range.start, len, resolve_phys)
                }
            }
        }
    }

    fn overlaps_descriptor_handles(&self, cmds: &[&Command], resolve_phys: bool) -> bool {
        if self.writes.is_empty() && self.phys_writes.is_empty() {
            return false;
        }
        const DESCRIPTOR_RECORD_BYTES: u64 = 32;
        let lists = || cmds.iter().filter_map(|&command| match command {
            Command::NativeDispatch(d) => Some((d.static_sync_handles(), d.dynamic_sync_handles())),
            Command::NativeDraw(d) => Some((d.static_sync_handles(), d.dynamic_sync_handles())),
            _ => None,
        });
        for &command in cmds {
            if let Command::NativeDraw(d) = command {
                for at in d.mesh_descriptor_handles().into_iter().flatten() {
                    if self.overlaps_read(at, DESCRIPTOR_RECORD_BYTES, resolve_phys) {
                        return true;
                    }
                }
            }
        }
        // The lists are sorted: one look at the span they cover settles the
        // usual case, a marker far away from every descriptor heap.
        let span = lists()
            .flat_map(|(list, reach)| [list.first().copied().zip(list.last().copied()), reach.bounds()])
            .flatten()
            .reduce(|(low, high), (first, last)| (low.min(first), high.max(last)));
        let Some((low, high)) = span else { return false };
        if !self.overlaps_read(low, high - low + DESCRIPTOR_RECORD_BYTES, resolve_phys) {
            return false;
        }
        for (list, reach) in lists() {
            debug_assert!(list.is_sorted());
            for at in list.iter().copied().chain(reach.iter()) {
                if self.overlaps_read(at, DESCRIPTOR_RECORD_BYTES, resolve_phys) {
                    return true;
                }
            }
        }
        false
    }

    /// Whether any CPU-side submit-time consumer of the next batch (copy_backing
    /// uploads, placed texture uploads/materializations, mirror views, or texture
    /// exports) overlaps this batch's inline GPU host writes.
    fn overlaps_host_consumers(
        &self,
        copy_uses: &crate::copy_backing::Batch,
        sampled_uploads: &VecDeque<Arc<descriptors::View>>,
        materialize_queue: &VecDeque<Arc<descriptors::View>>,
        mirror_views: &descriptors::FastMap<u64, Arc<descriptors::View>>,
        texture_exports: &writeback::Exports,
        resolve_phys: bool,
    ) -> bool {
        if self.is_empty() {
            return false;
        }
        if copy_uses.intersects_cpu_ranges(&self.writes, &self.reads, &self.phys_writes, &self.phys_reads) {
            return true;
        }
        for view in sampled_uploads.iter().chain(materialize_queue.iter()) {
            if let Some(tex) = &view.placed
                && let Some(range) = tex.guest_range()
                && self.overlaps_read(range.start, range.end.saturating_sub(range.start), resolve_phys)
            {
                return true;
            }
        }
        for view in mirror_views.values() {
            if let Some(tex) = &view.placed {
                if let Some(range) = tex.guest_range()
                    && self.overlaps_write(range.start, range.end.saturating_sub(range.start), resolve_phys)
                {
                    return true;
                }
            } else if self.overlaps_guest_image(&view.resource, true, resolve_phys) {
                return true;
            }
        }
        let mut export_hit = false;
        texture_exports.visit_pending_guest_ranges(|address, bytes| {
            export_hit |= match bytes {
                Some(len) => self.overlaps_write(address, len, resolve_phys),
                None => true,
            };
        });
        export_hit
    }

    fn overlaps_batch(
        &self,
        cmds: &[&Command],
        copy_uses: &crate::copy_backing::Batch,
        sampled_uploads: &VecDeque<Arc<descriptors::View>>,
        materialize_queue: &VecDeque<Arc<descriptors::View>>,
        mirror_views: &descriptors::FastMap<u64, Arc<descriptors::View>>,
        texture_exports: &writeback::Exports,
        resolve_phys: bool,
    ) -> bool {
        self.overlaps_batch_reason(cmds, copy_uses, sampled_uploads, materialize_queue, mirror_views, texture_exports, resolve_phys, false)
            .is_some()
    }

    /// Which use of the next batch first meets this batch's writes, for wait diag.
    fn overlaps_batch_reason(
        &self,
        cmds: &[&Command],
        copy_uses: &crate::copy_backing::Batch,
        sampled_uploads: &VecDeque<Arc<descriptors::View>>,
        materialize_queue: &VecDeque<Arc<descriptors::View>>,
        mirror_views: &descriptors::FastMap<u64, Arc<descriptors::View>>,
        texture_exports: &writeback::Exports,
        resolve_phys: bool,
        // Leave the copy uses out: the caller checks them another way.
        skip_copies: bool,
    ) -> Option<&'static str> {
        if self.is_empty() {
            return None;
        }
        if !skip_copies && copy_uses.intersects_cpu_ranges(&self.writes, &self.reads, &self.phys_writes, &self.phys_reads) {
            return Some("drain_touch.cpu_op");
        }
        let check_indirect = |batch: &indirect::Batch| -> bool {
            if let Some(addr) = batch.arguments.guest_address()
                && self.overlaps_read(addr.saturating_add(batch.offset), batch.bytes(), resolve_phys)
            {
                return true;
            }
            if let Some((counter, offset)) = &batch.count
                && let Some(addr) = counter.guest_address()
                && self.overlaps_read(addr.saturating_add(*offset), 4, resolve_phys)
            {
                return true;
            }
            false
        };
        let fifo = fifo_cpu_ops();
        let gpu_write = core_threads::gpu_host_ops_active();
        let gpu_copy_mem = core_threads::gpu_copy_mem_active();
        for &command in cmds {
            match *command {
                Command::PipelineSync(_) | Command::Own(_) | Command::Upscale(_) | Command::DeferredDraw(_) => {}
                // Runs at retire, after every older batch's own writes (only when NOT executed inline on GPU).
                Command::Write { .. } if fifo && !gpu_write => {}
                Command::CopyMemory { .. } if fifo && !gpu_copy_mem => {}
                Command::Write { address, bytes, .. } => {
                    if self.overlaps_write(address, bytes as u64, resolve_phys) {
                        return Some("drain_touch.write");
                    }
                }
                Command::CopyMemory { dst, src, bytes, .. } => {
                    if self.overlaps_read(src, bytes as u64, resolve_phys)
                        || self.overlaps_write(dst, bytes as u64, resolve_phys)
                    {
                        return Some("drain_touch.copy_memory");
                    }
                }
                Command::WaitValue { address, wide, .. } => {
                    if self.overlaps_read(address, if wide { 8 } else { 4 }, resolve_phys) {
                        return Some("drain_touch.wait_value");
                    }
                }
                Command::Copy(ref copy) => {
                    if let Some(src) = copy.src.guest_address()
                        && self.overlaps_read(src.saturating_add(copy.src_offset), copy.size, resolve_phys)
                    {
                        return Some("drain_touch.copy_src");
                    }
                    if let Some(dst) = copy.dst.guest_address()
                        && self.overlaps_write(dst.saturating_add(copy.dst_offset), copy.size, resolve_phys)
                    {
                        return Some("drain_touch.copy_dst");
                    }
                }
                Command::TextureTransfer(ref transfer) => {
                    if let Some(range) = transfer.guest_buffer_range() {
                        let len = range.end.saturating_sub(range.start);
                        let hit = if transfer.upload {
                            self.overlaps_read(range.start, len, resolve_phys)
                        } else {
                            self.overlaps_write(range.start, len, resolve_phys)
                        };
                        if hit {
                            return Some("drain_touch.texture_transfer");
                        }
                    }
                    if self.overlaps_guest_image(&transfer.image, transfer.upload, resolve_phys) {
                        return Some("drain_touch.texture_transfer_image");
                    }
                }
                Command::ImageCopy(ref copy) => {
                    if self.overlaps_guest_image(&copy.src, false, resolve_phys)
                        || self.overlaps_guest_image(&copy.dst, true, resolve_phys)
                    {
                        return Some("drain_touch.image_copy");
                    }
                }
                Command::ResolveQueries(ref query) => {
                    if let Some(addr) = query.cpu_address().or_else(|| {
                        query.dst.guest_address().and_then(|base| base.checked_add(query.offset))
                    }) && self.overlaps_write(addr, query.bytes(), resolve_phys)
                    {
                        return Some("drain_touch.resolve_queries");
                    }
                }
                Command::NativeDispatch(ref d) => {
                    if let Some(batch) = d.indirect_batch()
                        && check_indirect(batch)
                    {
                        return Some("drain_touch.dispatch_indirect");
                    }
                    let mut hit = false;
                    d.visit_guest_ranges(|range| {
                        let len = range.end.saturating_sub(range.start);
                        if len != 0 {
                            hit |= self.overlaps_read(range.start, len, resolve_phys)
                                || (d.may_write_shader_memory()
                                    && self.overlaps_write(range.start, len, resolve_phys));
                        }
                    });
                    if hit {
                        return Some("drain_touch.dispatch_buffer");
                    }
                }
                Command::NativeDraw(ref d) => {
                    let mut hit = false;
                    d.visit_guest_reads(|range| {
                        hit |= match range {
                            None => true,
                            Some(r) => self.overlaps_read(r.start, r.end.saturating_sub(r.start), resolve_phys),
                        };
                    });
                    let root_writes = d.has_root_uav();
                    d.visit_root_ranges(|r| {
                        let len = r.end.saturating_sub(r.start);
                        if len != 0 {
                            hit |= self.overlaps_read(r.start, len, resolve_phys)
                                || (root_writes && self.overlaps_write(r.start, len, resolve_phys));
                        }
                    });
                    if hit {
                        return Some("drain_touch.draw_read");
                    }
                    for target in d.targets() {
                        if self.overlaps_guest_image(&target.resource, true, resolve_phys) {
                            return Some("drain_touch.draw_target");
                        }
                    }
                }
                Command::Clear { ref target, .. } | Command::ClearDepth { ref target, .. } => {
                    if self.overlaps_guest_image(&target.resource, true, resolve_phys) {
                        return Some("drain_touch.clear");
                    }
                }
                Command::Draw(_) | Command::Dispatch(_) => return Some("drain_touch.legacy"),
            }
        }
        let core_exact = core_exact_overlap() && crate::guest::core_memory::enabled();
        for view in sampled_uploads.iter().chain(materialize_queue.iter()) {
            if let Some(tex) = &view.placed
                && (core_exact || tex.needs_upload())
                && let Some(range) = tex.guest_range()
                && self.overlaps_read(range.start, range.end.saturating_sub(range.start), resolve_phys)
            {
                return Some("drain_touch.texture_upload");
            }
        }
        for view in mirror_views.values() {
            if let Some(tex) = &view.placed {
                if let Some(range) = tex.guest_range()
                    && self.overlaps_write(range.start, range.end.saturating_sub(range.start), resolve_phys)
                {
                    return Some("drain_touch.mirror_view");
                }
            } else if self.overlaps_guest_image(&view.resource, true, resolve_phys) {
                return Some("drain_touch.mirror_image");
            }
        }
        let mut export_hit = false;
        texture_exports.visit_pending_guest_ranges(|address, bytes| {
            export_hit |= match bytes {
                Some(len) => self.overlaps_write(address, len, resolve_phys),
                None => true,
            };
        });
        export_hit.then_some("drain_touch.export")
    }
}

/// Only drain in-flight slots with deferred non-label CPU ops when the next
/// batch actually touches their ranges. Set `OLDWOLF_PRECISE_CPU_DRAIN=0` to
/// restore the unconditional `drain_through_non_copy_writers`.
fn precise_cpu_drain() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_PRECISE_CPU_DRAIN").is_none_or(|v| v != "0"))
}

/// Replace the blanket `core_memory` non-label CPU-op drain with exact
/// guest-range overlap checks (table CBVs/SRVs/UAVs, roots, placed textures,
/// and descriptor-heap handles). Default OFF (= blanket drain unchanged).
pub(super) fn core_exact_overlap() -> bool {
    #[cfg(test)]
    if core_threads::tests_force_exact_overlap() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("OLDWOLF_CORE_EXACT_OVERLAP").is_some_and(|v| v != "0" && !v.is_empty())
    })
}

/// A buffer copy or texture export into title memory only has to be announced
/// after its GPU work. The batch keeps that list until it retires, and later
/// batches that touch the same bytes wait for it. `OLDWOLF_ASYNC_GUEST_WRITES=0`
/// waits for the GPU right after such a submit, as before.
fn async_guest_writes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::copy_backing::precise_copy_drain()
        && *ON.get_or_init(|| std::env::var_os("OLDWOLF_ASYNC_GUEST_WRITES").is_none_or(|v| v != "0"))
}

/// CPU memory commands run when their batch retires, and batches retire in
/// submit order, so two of them never need a GPU wait between them. The title
/// rewrites one pass marker per lane all frame long and hit this every time.
/// Set `OLDWOLF_FIFO_CPU_OPS=0` to wait as before.
fn fifo_cpu_ops() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_FIFO_CPU_OPS").is_none_or(|v| v != "0"))
}

/// `OLDWOLF_SAME_COPY_NO_DRAIN=1`: do not wait for an in-flight batch when the
/// next batch meets its GPU writes only by reading, through the same copy,
/// bytes that copy wrote. The in-order queue and the full barrier at batch
/// start give the new bytes. Just before submit, any batch whose pages would
/// be uploaded again over those writes is waited for after all.
/// Live: a batch keeps whether it was submitted with this on (`tracked`);
/// only tracked batches, whose copy and bypass writes were kept, can be
/// skipped.
fn same_copy_no_drain() -> bool {
    crate::live::on(crate::live::Id::SameCopyNoDrain)
}

/// Snapshot dirty descriptor record pages into the submit slot's own arena,
/// so CPU descriptor writes never wait for in-flight batches
/// (`drain_descriptor_copy`). Set `OLDWOLF_SLOT_RECORD_SNAPSHOT=0` to copy
/// from the shared staging and drain as before.
fn slot_record_snapshot() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_SLOT_RECORD_SNAPSHOT").is_none_or(|v| v != "0"))
}

/// Skip batch discovery of a command whose handle lists equal the previous
/// command's. `OLDWOLF_SKIP_REPEAT_DISCOVERY=0` = walk every command.
fn skip_repeat_discovery() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_SKIP_REPEAT_DISCOVERY").is_none_or(|v| v != "0"))
}

/// Clears the batch arena from the shared descriptor state on every exit.
struct RecordArena(bindless::Shared);

impl Drop for RecordArena {
    fn drop(&mut self) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).arena = None;
    }
}

/// Cut once right before the first conflicting command on `CopyAlias` instead
/// of halving the batch recursively. Set `OLDWOLF_COPY_ALIAS_EXACT_CUT=0` to
/// restore the halving fallback.
fn copy_alias_exact_cut() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_COPY_ALIAS_EXACT_CUT").is_none_or(|v| v != "0"))
}

fn gpu_host_visibility() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("OLDWOLF_GPU_HOST_VISIBILITY").is_none_or(|v| v != "0"))
}

/// The existing batch executes CPU mutations after its GPU fence. Keep
/// them at the tail so later GPU work sees them in guest command order.
/// When `coalesce` is enabled:
/// - Already-met `WaitValue` commands do not force a submit boundary unless an
///   earlier command in this prefix writes that same address.
/// - `TITLE_LABELS` writes (`label_signal()`) only force a submit boundary when
///   another lane is waiting on that specific label address (`waited_labels`).
/// The title writes small pass markers and GPU times between its passes, and
/// each one used to end the batch: ~60 of ~197 submits per world frame
/// (fps29). They run at retire anyway, so the batch may go on as long as none
/// of its GPU commands touches the written bytes (`folded_write_conflict`).
/// Set `OLDWOLF_FOLD_HOST_WRITES=0` to cut as before.
/// Startup-only in `crate::live`: a batch decides folding while it is built
/// and checks the conflicts later.
fn fold_host_writes() -> bool {
    fifo_cpu_ops() && precise_cpu_drain() && crate::copy_backing::enabled()
        && !crate::guest::core_memory::enabled()
        && crate::live::on(crate::live::Id::FoldHostWrites)
}

/// Original command index of each of `len` recorded commands, the index copy
/// uses are tagged with: `filtered` when validation dropped commands, else
/// `kept`, else the position itself.
fn batch_orig_indices(len: usize, filtered: Option<&[usize]>, kept: Option<&[usize]>) -> Vec<usize> {
    (0..len)
        .map(|index| match (filtered, kept) {
            (Some(f), _) => f[index],
            (None, Some(k)) => k[index],
            (None, None) => index,
        })
        .collect()
}

#[cfg(test)]
mod batch_orig_indices_tests {
    use super::batch_orig_indices;

    #[test]
    fn maps_filtered_then_kept_then_identity() {
        assert_eq!(batch_orig_indices(2, Some(&[3, 7]), Some(&[0, 1, 2])), vec![3, 7]);
        assert_eq!(batch_orig_indices(3, None, Some(&[1, 4, 9])), vec![1, 4, 9]);
        assert_eq!(batch_orig_indices(3, None, None), vec![0, 1, 2]);
    }
}

/// Blocks where a folded write met a GPU access: writes there cut again.
static UNFOLDED_BLOCKS: Mutex<BTreeSet<u64>> = Mutex::new(BTreeSet::new());
const UNFOLDED_BLOCK: u64 = 4096;

fn folds_host_write(address: u64) -> bool {
    fold_host_writes()
        && !UNFOLDED_BLOCKS.lock().unwrap_or_else(|e| e.into_inner()).contains(&(address / UNFOLDED_BLOCK))
}

/// A batch must be cut after the host write before `split_at`.
#[derive(Debug)]
struct HostWriteBoundary {
    split_at: usize,
}

impl std::fmt::Display for HostWriteBoundary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GPU work uses a host write of its own batch, cut at {}", self.split_at)
    }
}

impl std::error::Error for HostWriteBoundary {}

/// Title GPU times one batch can take at their own place; later ones get the
/// batch end, as every time did before batches went past host writes.
const TITLE_TIMES: usize = 64;

/// Title times follow the batch, checkpoint and gather queries of a slot.
fn first_title_time() -> u32 {
    checkpoints::query_count() + 2
}

fn title_times(cmds: &[&Command]) -> u32 {
    if !fold_host_writes() {
        return 0;
    }
    cmds.iter().filter(|c| matches!(c, Command::Write { value: Written::GpuTimestamp, .. }))
        .count().min(TITLE_TIMES) as u32
}

/// The GPU time a title write asks for: its own, or the batch end.
fn own_time(value: Written, times: &mut impl Iterator<Item = u64>, end: u64) -> u64 {
    if matches!(value, Written::GpuTimestamp) { times.next().unwrap_or(end) } else { end }
}

/// Values of the first `count` title times of a finished batch.
unsafe fn read_title_times(device: &ash::Device, pool: vk::QueryPool, count: u32, mask: u64) -> Result<Vec<u64>> {
    let mut times = vec![0u64; count as usize];
    if count != 0 {
        unsafe {
            device.get_query_pool_results(pool, first_title_time(), &mut times,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)?;
        }
        times.iter_mut().for_each(|time| *time &= mask);
    }
    Ok(times)
}

fn ordered_prefix_len(
    cmds: &[&Command],
    split_waits: bool,
    waited_labels: &[u64],
    coalesce: bool,
    folds: impl Fn(u64) -> bool,
) -> usize {
    let label_waited = |command: &Command| -> bool {
        if !command.label_signal() {
            return false;
        }
        if !coalesce {
            return true;
        }
        match *command {
            Command::Write { address, .. } => waited_labels.contains(&(address & !7)),
            _ => !waited_labels.is_empty(),
        }
    };
    let host = |command: &Command| {
        if coalesce && command.label_signal() && !label_waited(command) {
            return false;
        }
        if matches!(*command, Command::Write { address, .. } if folds(address)) {
            return false;
        }
        matches!(command, Command::Write { .. } | Command::CopyMemory { .. } | Command::ResolveQueries(_))
    };
    let mut written_labels: Vec<u64> = Vec::new();
    for (idx, window) in cmds.windows(2).enumerate() {
        if coalesce && let Command::Write { address, .. } = *window[0] {
            written_labels.push(address & !7);
        }
        let split_wait = split_waits
            && match *window[1] {
                Command::WaitValue { address, comparison, reference, wide } => {
                    if !coalesce {
                        true
                    } else {
                        let written_here = written_labels.contains(&(address & !7));
                        written_here || !Command::wait_met_gpu(address, comparison, reference, wide)
                    }
                }
                _ => false,
            };
        let split_label = label_waited(window[0]);
        let split_host = host(window[0]) && !host(window[1]);
        if split_wait || split_label || split_host {
            return idx + 1;
        }
    }
    cmds.len()
}

#[cfg(test)]
#[test]
fn ordered_submissions_keep_host_writes_before_gpu_consumers() {
    let gpu = Command::PipelineSync(sync_scope::SyncScope::FULL);
    let lease = crate::guest::AddressLease::capture(4, 4);
    let write = Command::Write { address: 4, value: Written::Value(1), bytes: 4, lease };
    let copy = Command::CopyMemory { dst: 8, src: 4, bytes: 4, leases: [lease; 2] };
    let wait = Command::WaitValue { address: 8, comparison: 0, reference: 1, wide: false };
    assert_eq!(ordered_prefix_len(&[&gpu, &write, &copy, &gpu, &wait], true, &[], false, |_| false), 3);
    assert_eq!(ordered_prefix_len(&[&gpu, &wait, &gpu], true, &[], false, |_| false), 1);
    assert_eq!(ordered_prefix_len(&[&gpu, &wait, &gpu], false, &[], false, |_| false), 3);
    assert_eq!(ordered_prefix_len(&[&write, &copy], true, &[], false, |_| false), 2);
    // Coalesce mode: non-label host writes still split before later GPU work.
    assert_eq!(ordered_prefix_len(&[&gpu, &write, &copy, &gpu], true, &[], true, |_| false), 3);
    // Coalesce mode: already-met WaitValue (address=0 is always met) does not split.
    let met_wait = Command::WaitValue { address: 0, comparison: 7, reference: 1, wide: false };
    assert_eq!(ordered_prefix_len(&[&gpu, &met_wait, &gpu], true, &[], true, |_| false), 3);
    // A folded host write stays inside the batch; a memory copy and a wait on
    // the written address still split, and so does a write that may not fold.
    assert_eq!(ordered_prefix_len(&[&gpu, &write, &gpu], true, &[], true, |_| true), 3);
    assert_eq!(ordered_prefix_len(&[&gpu, &write, &gpu], true, &[], true, |at| at != 4), 2);
    assert_eq!(ordered_prefix_len(&[&gpu, &write, &copy, &gpu], true, &[], true, |_| true), 3);
    let own_wait = Command::WaitValue { address: 4, comparison: 3, reference: 1, wide: false };
    assert_eq!(ordered_prefix_len(&[&gpu, &write, &gpu, &own_wait, &gpu], true, &[], true, |_| true), 3);
}

pub(crate) fn pressure_mip_images() -> u64 {
    placed::reduced_textures()
}

pub(crate) fn detile_stats() -> [u64; 4] {
    placed::detile_stats()
}

pub(crate) fn compute_memory_stats() -> [u64; 3] {
    bindless::compute_memory_stats()
}

pub(crate) fn report_memory_tick(gpu: &Gpu, elapsed_s: u64) {
    gpu.report_memory(&format!("periodic elapsed_s={elapsed_s}"));
    let (xe, xb, he, hb) = crate::guest::import_stats();
    let (retired, retired_bytes, exclusive, exclusive_bytes) = crate::guest::deferred_stats();
    let (upload_lists, upload_live, upload_arenas) = upload::stats();
    let (heaps, heap_bytes) = bindless::retained_heap_stats();
    let [host, xmem, stitched] = crate::memory::title_import_stats();
    eprintln!(
        "oldwolf Vulkan memory holders | private_mib={} ordinary_host={host:?} xmem_contiguous={xmem:?} xmem_stitched={stitched:?} xmem_cache=({xe}, {xb}) host_cache=({he}, {hb}) deferred=({retired}, {retired_bytes}) deferred_only=({exclusive}, {exclusive_bytes}) queued_heaps=({heaps}, {heap_bytes}) upload_list_bytes={upload_lists} upload_live_bytes={upload_live} upload_arena_bytes={upload_arenas} spilled_image_bytes={}",
        crate::pipeline_cache::process_private_bytes().unwrap_or(0) >> 20,
        crate::image::spilled_live_bytes(),
    );
    crate::memory::report_largest_title_imports();
    crate::copy_backing::report(gpu);
}

fn start_memory_reporter(gpu: &Arc<Gpu>) {
    if !crate::gpu::memory_log_on() {
        return;
    }
    let gpu = Arc::downgrade(gpu);
    let spawn = std::thread::Builder::new().name("oldwolf-vulkan-memory".into()).spawn(move || {
        let start = Instant::now();
        loop {
            std::thread::sleep(Duration::from_secs(30));
            let Some(gpu) = gpu.upgrade() else { break };
            report_memory_tick(&gpu, start.elapsed().as_secs());
        }
    });
    if let Err(error) = spawn {
        eprintln!("oldwolf Vulkan memory reporter unavailable | {error}");
    }
}

// The caller has completed every previous GPU command. Keep guest remaps
// out of the segment until the copy and publication both finish.
fn copy_large_guest_buffer(copy: &Copy) -> bool {
    let _mapping = victory_hle::oldwolf_graphics::lock_title_memory();
    let (Some(src), Some(dst)) = (copy.src.guest_address(), copy.dst.guest_address()) else {
        return false;
    };
    let src = src + copy.src_offset;
    let dst = dst + copy.dst_offset;
    if !title_memory::authorize_cpu("large CopyBufferRegion source", src, copy.size, copy.src_lease, false)
        || !title_memory::authorize_cpu("large CopyBufferRegion destination", dst, copy.size, copy.dst_lease, true)
        || src < dst + copy.size && dst < src + copy.size
        || crate::guest::physical_copy_overlap(src, dst, copy.size)
    {
        return false;
    }
    // SAFETY: both CPU ranges are current, disjoint, and verified for access.
    unsafe { ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, copy.size as usize) };
    crate::guest::host_write_observed(dst as usize, copy.size as usize);
    note_wait_write(dst, copy.size, "CopyBufferRegion CPU copy");
    static COPIES: AtomicU64 = AtomicU64::new(0);
    let n = COPIES.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() {
        eprintln!("oldwolf imported memory copy avoided | n={n} source={src:#x} destination={dst:#x} bytes={}", copy.size);
    }
    true
}

struct PendingDescriptorCopies<'a> {
    shared: &'a bindless::Shared,
    regions: Vec<vk::BufferCopy>,
    reset_usage: bool,
    submitted: bool,
}

impl Drop for PendingDescriptorCopies<'_> {
    fn drop(&mut self) {
        if !self.submitted && crate::guest::recover_imports() {
            self.shared.lock().unwrap_or_else(|e| e.into_inner())
                .restore_dirty(&self.regions, self.reset_usage);
        }
    }
}

impl NativeQueue {
    fn new(gpu: Arc<Gpu>, native: bindless::Shared) -> Result<Self> {
        let mut queue = Self {
            submission_lane: (0, 0),
            mesh_indirect: None,
            texture_exports: writeback::Exports::default(),
            gpu,
            native,
            slots: Vec::new(),
            in_flight_order: VecDeque::new(),
            next_submit_seq: 1,
            copy_delta: None,
            copy_staging: Vec::new(),
            last_batch_start: None,
            last_pending_checkpoint: None,
            totals: QueueTimes::default(),
            presenter: None,
            scheduler: Scheduler::default(),
            frames: None,
            frame_index: 1,
            materialize_queue: VecDeque::new(),
            copy_scratch: Vec::new(),
            detile_scratch: None,
            frame_upload_count: 0,
            frame_upload_bytes: 0,
            frame_budget_reset: Instant::now(),
            frame_native_draws: 0,
            frame_mesh_draws: 0,
            prev_frame_mesh_draws: 0,
            frame_dispatches: 0,
            frame_submits: 0,
            frame_has_mesh: false,
            world_streak: 0,
            usage_readback_frame: 0,
            last_dead_section_epoch: crate::guest::dead_section_epoch(),
            ram_high_gib: 7,
            last_pool_release: Instant::now(),
            largest_batch_commands: 0,
            present_samples: 0,
            present_producers: std::collections::HashMap::new(),
            trace_present_writes: std::env::var_os("OLDWOLF_TRACE_PRESENT_WRITES")
                .is_some_and(|value| value == "1"),
            present_writes: PresentWrites::default(),
            discovery_static: descriptors::FastMap::default(),
            discovery_dynamic: descriptors::FastMap::default(),
            discovery_writes: descriptors::FastMap::default(),
            discovery_copy_candidates: Vec::new(),
            world_profile: checkpoints::WorldProfile::default(),
            wait_diag: checkpoints::WaitDiag::default(),
            wait_diag_frame_start: Instant::now(),
            wait_diag_prev_gpu: std::time::Duration::ZERO,
        };
        let slot_count = if async_submit_ring() { async_ring_depth() } else { 1 };
        let have_copy = crate::copy_backing::enabled();
        let mut have_delta = false;
        if have_copy && crate::copy_backing::delta::enabled() {
            match crate::copy_backing::delta::Runtime::new(&queue.gpu) {
                Ok(runtime) => {
                    queue.copy_delta = Some(runtime);
                    have_delta = true;
                }
                Err(error) => eprintln!("oldwolf copy delta unavailable | {error:#}"),
            }
        }
        let device = &queue.gpu.device;
        unsafe {
            for _ in 0..slot_count {
                let pool = device.create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(queue.gpu.family),
                    None,
                )?;
                let command = device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(1),
                )?[0];
                let copy_commands = if have_copy {
                    let buffers = device.allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_pool(pool)
                            .command_buffer_count(2),
                    )?;
                    Some([buffers[0], buffers[1]])
                } else {
                    None
                };
                let delta_command = if have_delta {
                    device.allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_pool(pool)
                            .command_buffer_count(1),
                    )?[0]
                } else {
                    vk::CommandBuffer::null()
                };
                let fence = device.create_fence(&vk::FenceCreateInfo::default(), None)?;
                let timestamps = device.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(first_title_time() + TITLE_TIMES as u32),
                    None,
                )?;
                queue.slots.push(SubmitSlot {
                    pool,
                    command,
                    copy_commands,
                    delta_command,
                    fence,
                    timestamps,
                    records_arena: None,
                    in_flight: None,
                });
            }
        }
        crate::guest::note_queue_alive(true);
        start_memory_reporter(&queue.gpu);
        Ok(queue)
    }

    pub(super) fn has_inflight(&self) -> bool {
        !self.in_flight_order.is_empty()
    }

    pub(super) fn signal_fence(&mut self, device: &Device, fence: Ref<Fence>, value: u64) {
        let _ = self.poll_retired(device);
        if let Some(&slot_idx) = self.in_flight_order.back()
            && let Some(inflight) = self.slots[slot_idx].in_flight.as_mut()
        {
            fence.note_gpu_submitted(value);
            inflight.pending_signals.push((fence, value));
            scheduler::note_pending(device);
            return;
        }
        fence.set(value, "CommandQueue::Signal");
    }

    pub(super) fn poll_retired(&mut self, owner: &Device) -> Result<()> {
        while let Some(&slot_idx) = self.in_flight_order.front() {
            if !self.retire_slot(owner, slot_idx, false, false, "")? {
                break;
            }
            self.in_flight_order.pop_front();
        }
        Ok(())
    }

    fn retire_oldest(&mut self, owner: &Device, mappings_held: bool, cause: &'static str) -> Result<()> {
        if let Some(slot_idx) = self.in_flight_order.pop_front() {
            let _ = self.retire_slot(owner, slot_idx, true, mappings_held, cause)?;
        }
        Ok(())
    }

    fn drain_all(&mut self, owner: &Device, cause: &'static str) -> Result<()> {
        while let Some(slot_idx) = self.in_flight_order.pop_front() {
            let _ = self.retire_slot(owner, slot_idx, true, false, cause)?;
        }
        Ok(())
    }

    fn drain_through_non_copy_writers(&mut self, owner: &Device) -> Result<()> {
        let last_writer_pos = self.in_flight_order.iter().rposition(|&idx| {
            self.slots[idx].in_flight.as_ref().is_some_and(|inf| {
                inf.has_non_label_cpu_ops || inf.has_descriptor_copies
            })
        });
        if let Some(pos) = last_writer_pos {
            for _ in 0..=pos {
                self.retire_oldest(owner, false, "drain_non_copy_writer")?;
            }
        }
        Ok(())
    }

    fn drain_before_discovery(&mut self, owner: &Device, cmds: &[&Command]) -> Result<()> {
        if !precise_cpu_drain() {
            return self.drain_through_non_copy_writers(owner);
        }
        // Descriptor copies read from the single shared `Bindless::records`
        // staging buffer, which `purge_dead_buffers` and `views.sync*` can
        // overwrite during discovery before `take_dirty` inspects regions.
        let last_desc_pos = self.in_flight_order.iter().rposition(|&idx| {
            self.slots[idx].in_flight.as_ref().is_some_and(|inf| inf.has_descriptor_copies)
        });
        if let Some(pos) = last_desc_pos {
            checkpoints::note_ring_event("drain_descriptor_copy");
            for _ in 0..=pos {
                self.retire_oldest(owner, false, "drain_descriptor_copy")?;
            }
        }
        let resolve_phys = crate::copy_backing::enabled();
        let last_cpu_pos = self.in_flight_order.iter().rposition(|&idx| {
            self.slots[idx].in_flight.as_ref().is_some_and(|inf| {
                !inf.cpu_ranges.is_empty() && inf.cpu_ranges.overlaps_descriptor_handles(cmds, resolve_phys)
            })
        });
        if let Some(pos) = last_cpu_pos {
            checkpoints::note_ring_event("drain_cpu_dep");
            for _ in 0..=pos {
                self.retire_oldest(owner, false, "drain_cpu_dep")?;
            }
        }
        Ok(())
    }

    /// The first host write inside the batch whose bytes its GPU commands use.
    /// Writes after the last GPU command run after the batch either way.
    fn folded_write_conflict(
        &self,
        cmds: &[&Command],
        copy_uses: &crate::copy_backing::Batch,
        sampled_uploads: &VecDeque<Arc<descriptors::View>>,
        mirror_views: &descriptors::FastMap<u64, Arc<descriptors::View>>,
    ) -> Option<usize> {
        if !fold_host_writes() {
            return None;
        }
        let last = cmds.iter().rposition(|c| !matches!(c, Command::Write { .. } | Command::CopyMemory { .. }
            | Command::PipelineSync(_) | Command::WaitValue { .. }))?;
        let writes: Vec<(usize, DeferredCpuOp)> = cmds[..last].iter().enumerate().filter_map(|(index, command)| match **command {
            Command::Write { address, value, bytes, lease } if !command.label_signal() =>
                Some((index, DeferredCpuOp::Write { address, value, bytes, lease, is_label: false })),
            _ => None,
        }).collect();
        let conflicts = |ops: &[DeferredCpuOp]| {
            let ranges = CpuRanges::from_ops(ops, true);
            ranges.overlaps_descriptor_handles(cmds, true)
                || ranges.overlaps_batch(cmds, copy_uses, sampled_uploads, &self.materialize_queue,
                    mirror_views, &self.texture_exports, true)
        };
        let ops: Vec<_> = writes.iter().map(|&(_, op)| op).collect();
        if ops.is_empty() || !conflicts(&ops) {
            return None;
        }
        let &(index, op) = writes.iter().find(|&&(_, op)| conflicts(&[op]))?;
        if let DeferredCpuOp::Write { address, .. } = op {
            let mut blocks = UNFOLDED_BLOCKS.lock().unwrap_or_else(|e| e.into_inner());
            if blocks.insert(address / UNFOLDED_BLOCK) && blocks.len().is_power_of_two() {
                eprintln!("oldwolf host write cuts its batch | blocks={} address={address:#x}", blocks.len());
            }
        }
        Some(index)
    }

    fn drain_conflicting_cpu_ops(
        &mut self,
        owner: &Device,
        cmds: &[&Command],
        copy_uses: &crate::copy_backing::Batch,
        sampled_uploads: &VecDeque<Arc<descriptors::View>>,
        mirror_views: &descriptors::FastMap<u64, Arc<descriptors::View>>,
        mappings_held: bool,
    ) -> Result<()> {
        if !precise_cpu_drain() {
            return Ok(());
        }
        let resolve_phys = crate::copy_backing::enabled()
            || (core_exact_overlap() && crate::guest::core_memory::enabled());
        let core_mem = crate::guest::core_memory::enabled();
        let blanket_core_drain = core_mem && !core_exact_overlap();
        let has_native_shader = blanket_core_drain
            && cmds.iter().any(|c| matches!(c, Command::NativeDraw(_) | Command::NativeDispatch(_)));
        let last_conflict = self.in_flight_order.iter().rposition(|&idx| {
            self.slots[idx].in_flight.as_ref().is_some_and(|inf| {
                (has_native_shader && inf.has_non_label_cpu_ops)
                    || (core_exact_overlap()
                        && inf.cpu_ranges.overlaps_descriptor_handles(cmds, resolve_phys))
                    || inf.cpu_ranges.overlaps_batch(
                        cmds,
                        copy_uses,
                        sampled_uploads,
                        &self.materialize_queue,
                        mirror_views,
                        &self.texture_exports,
                        resolve_phys,
                    )
            })
        });
        if let Some(pos) = last_conflict {
            checkpoints::note_ring_event("drain_cpu_dep");
            for _ in 0..=pos {
                self.retire_oldest(owner, mappings_held, "drain_cpu_dep")?;
            }
        }
        Ok(())
    }

    fn drain_conflicting_copy_writers(
        &mut self,
        owner: &Device,
        cmds: &[&Command],
        next: &crate::copy_backing::Batch,
        sampled_uploads: &VecDeque<Arc<descriptors::View>>,
        mirror_views: &descriptors::FastMap<u64, Arc<descriptors::View>>,
        mappings_held: bool,
        // Original command index of each entry of `cmds`: the index copy
        // uses were tagged with (`set_command`). Empty = unknown.
        orig_indices: &[usize],
    ) -> Result<()> {
        let next_writes = next.has_writes();
        if crate::copy_backing::precise_copy_drain() {
            let skip_own = same_copy_no_drain();
            let mut skipped = 0u32;
            // Wait diag: the rule that kept the newest conflicting batch from
            // being skipped (`skip_refused.*`).
            let diag = skip_own && checkpoints::wait_diag_enabled();
            let mut refused: Option<&'static str> = None;
            let last = self.in_flight_order.iter().rposition(|&idx| {
                self.slots[idx].in_flight.as_ref().is_some_and(|inf| {
                    let written = &inf.gpu_written;
                    if !written.overlaps_batch(
                        cmds,
                        next,
                        sampled_uploads,
                        &self.materialize_queue,
                        mirror_views,
                        &self.texture_exports,
                        true,
                    ) {
                        return false;
                    }
                    if skip_own && inf.tracked {
                        let other = written.overlaps_batch_reason(
                            cmds,
                            next,
                            sampled_uploads,
                            &self.materialize_queue,
                            mirror_views,
                            &self.texture_exports,
                            true,
                            true,
                        );
                        // OLDWOLF_GPU_READ_NO_DRAIN: a GPU read (draw, indirect
                        // dispatch, buffer copy source) whose guest bytes, where they
                        // meet the in-flight writes, all go through copy uses recorded
                        // for that same command is left to those uses' rules below.
                        // In-place reads never count as covered. `orig` is the index
                        // copy uses were tagged with (set_command); unknown = wait.
                        // OLDWOLF_ARENA_READ_NO_DRAIN: a read the GPU does in
                        // place from the direct title arena, where no in-flight
                        // copy wrote (so every in-flight write there went
                        // straight into guest memory on the GPU), is ordered by
                        // the queue and the batch-start barrier.
                        fn gpu_read_backed(
                            written: &CpuRanges,
                            command: &Command,
                            orig: Option<usize>,
                            next: &crate::copy_backing::Batch,
                            copies: &crate::copy_backing::CopyWriters,
                            arena_ok: bool,
                        ) -> bool {
                            let bypass_only = |start: u64, len: u64| {
                                let range = start..start.saturating_add(len);
                                let phys: Vec<(u64, u64, u64)> = if copies.physical.is_empty() {
                                    Vec::new()
                                } else {
                                    crate::guest::copy_physical_spans(start, len).into_iter().collect()
                                };
                                !copies.meets(&range, &phys)
                            };
                            let backed_src = |start: u64, len: u64, arena: bool| {
                                !written.overlaps_read(start, len, true)
                                    || orig.is_some_and(|orig| next.command_covers_va(orig, start..start.saturating_add(len)))
                                    || (arena_ok && arena && bypass_only(start, len))
                            };
                            if orig.is_none() && !arena_ok {
                                return false;
                            }
                            let backed = |start: u64, len: u64| backed_src(start, len, false);
                            match *command {
                                Command::NativeDraw(ref d) => {
                                    let mut ok = true;
                                    d.visit_guest_read_sources(|range, arena| {
                                        ok &= range.is_some_and(|r| backed_src(r.start, r.end.saturating_sub(r.start), arena));
                                    });
                                    for target in d.targets() {
                                        ok &= !written.overlaps_guest_image(&target.resource, true, true);
                                    }
                                    ok
                                }
                                Command::NativeDispatch(ref d) => d.indirect_batch().is_none_or(|b| {
                                    b.arguments.guest_address().is_none_or(|a| {
                                        backed_src(a.saturating_add(b.offset), b.bytes(), arena_ok && b.arguments.arena_read(b.offset, b.bytes()))
                                    })
                                        && b.count.as_ref().is_none_or(|(counter, offset)| {
                                            counter.guest_address().is_none_or(|a| {
                                                backed_src(a.saturating_add(*offset), 4, arena_ok && counter.arena_read(*offset, 4))
                                            })
                                        })
                                }),
                                Command::Copy(ref copy) => {
                                    copy.src.guest_address().is_none_or(|s| backed(s.saturating_add(copy.src_offset), copy.size))
                                        && copy.dst.guest_address().is_none_or(|d| {
                                            !written.overlaps_write(d.saturating_add(copy.dst_offset), copy.size, true)
                                        })
                                }
                                _ => false,
                            }
                        }
                        let other = match other {
                            Some("drain_touch.draw_read" | "drain_touch.dispatch_indirect" | "drain_touch.copy_src")
                                if crate::copy_backing::gpu_read_no_drain() =>
                            {
                                // The filtered `cmds` index differs from the tagged
                                // index when commands were dropped before recording:
                                // map it back; no map = wait.
                                let orig_of = |index: usize| -> Option<usize> { orig_indices.get(index).copied() };
                                let kept: Vec<&Command> = cmds
                                    .iter()
                                    .copied()
                                    .enumerate()
                                    .filter(|&(i, c)| {
                                        !gpu_read_backed(written, c, orig_of(i), next, &inf.copy_writers, crate::copy_backing::arena_read_no_drain() && wait_acquire())
                                    })
                                    .map(|(_, c)| c)
                                    .collect();
                                written.overlaps_batch_reason(
                                    &kept,
                                    next,
                                    sampled_uploads,
                                    &self.materialize_queue,
                                    mirror_views,
                                    &self.texture_exports,
                                    true,
                                    true,
                                )
                            }
                            other => other,
                        };
                        // Wait diag: name the non-copy use that refused.
                        fn other_use(reason: &str) -> &'static str {
                            match reason {
                                "drain_touch.write" => "skip_refused.other_use.write",
                                "drain_touch.copy_memory" => "skip_refused.other_use.copy_memory",
                                "drain_touch.wait_value" => "skip_refused.other_use.wait_value",
                                "drain_touch.copy_src" => "skip_refused.other_use.copy_src",
                                "drain_touch.copy_dst" => "skip_refused.other_use.copy_dst",
                                "drain_touch.texture_transfer" => "skip_refused.other_use.texture_transfer",
                                "drain_touch.texture_transfer_image" => "skip_refused.other_use.texture_transfer_image",
                                "drain_touch.texture_upload" => "skip_refused.other_use.texture_upload",
                                "drain_touch.image_copy" => "skip_refused.other_use.image_copy",
                                "drain_touch.clear" => "skip_refused.other_use.clear",
                                "drain_touch.draw_read" => "skip_refused.other_use.draw_read",
                                "drain_touch.draw_target" => "skip_refused.other_use.draw_target",
                                "drain_touch.dispatch_indirect" => "skip_refused.other_use.dispatch_indirect",
                                "drain_touch.resolve_queries" => "skip_refused.other_use.resolve_queries",
                                "drain_touch.mirror_image" => "skip_refused.other_use.mirror_image",
                                "drain_touch.mirror_view" => "skip_refused.other_use.mirror_view",
                                "drain_touch.export" => "skip_refused.other_use.export",
                                "drain_touch.legacy" => "skip_refused.other_use.legacy",
                                _ => "skip_refused.other_use",
                            }
                        }
                        let why = match other {
                            Some(reason) => Some(other_use(reason)),
                            None => next.own_writes_refusal(
                                &written.writes,
                                &written.reads,
                                &written.phys_writes,
                                &written.phys_reads,
                                &inf.copy_writers,
                                &inf.bypass_writes.va,
                                &inf.bypass_writes.physical,
                            ),
                        };
                        match why {
                            None => {
                                skipped += 1;
                                return false;
                            }
                            Some(reason) if diag => refused = Some(reason),
                            Some(_) => {}
                        }
                    }
                    true
                })
            });
            if last.is_none() && skipped != 0 && checkpoints::wait_diag_enabled() {
                self.wait_diag.record("drain_touch.skip_same_copy", std::time::Duration::ZERO);
            }
            let refused = if last.is_some() { refused } else { None };
            if let Some(pos) = last {
                checkpoints::note_ring_event("drain_touch");
                // OLDWOLF_WAIT_DIAG: also split the wait by the use that caused it.
                let reason = checkpoints::wait_diag_enabled().then(|| {
                    let idx = self.in_flight_order[pos];
                    self.slots[idx].in_flight.as_ref().and_then(|inf| inf.gpu_written.overlaps_batch_reason(
                        cmds,
                        next,
                        sampled_uploads,
                        &self.materialize_queue,
                        mirror_views,
                        &self.texture_exports,
                        true,
                        false,
                    ))
                }).flatten();
                let started = std::time::Instant::now();
                for _ in 0..=pos {
                    self.retire_oldest(owner, mappings_held, "drain_touch")?;
                }
                if let Some(reason) = reason {
                    self.wait_diag.record(reason, started.elapsed());
                }
                if let Some(why) = refused {
                    self.wait_diag.record(why, started.elapsed());
                }
            }
            // Each batch in flight keeps its own baseline blocks: bound them.
            const LENT_LIMIT: u64 = 96 << 20;
            while next_writes && self.has_inflight()
                && self.copy_delta.as_ref().is_some_and(|delta| delta.lent_bytes() > LENT_LIMIT)
            {
                checkpoints::note_ring_event("drain_write");
                self.retire_oldest(owner, mappings_held, "drain_write")?;
            }
            return Ok(());
        }
        let mut conflict_kind = "";
        let last_conflict = self.in_flight_order.iter().rposition(|&idx| {
            self.slots[idx].in_flight.as_ref().is_some_and(|inf| {
                if !inf.has_copy_writes {
                    return false;
                }
                if next.touches_any(&inf.written_copy_ids) {
                    conflict_kind = "drain_touch";
                    true
                } else if next_writes {
                    conflict_kind = "drain_write";
                    true
                } else {
                    false
                }
            })
        });
        if let Some(pos) = last_conflict {
            checkpoints::note_ring_event(conflict_kind);
            for _ in 0..=pos {
                self.retire_oldest(owner, mappings_held, conflict_kind)?;
            }
        }
        Ok(())
    }

    fn acquire_free_slot(&mut self, owner: &Device) -> Result<usize> {
        self.poll_retired(owner)?;
        if let Some(idx) = self.slots.iter().position(|s| s.in_flight.is_none()) {
            return Ok(idx);
        }
        self.retire_oldest(owner, false, "ring_full")?;
        self.slots
            .iter()
            .position(|s| s.in_flight.is_none())
            .context("no free submit slot after retiring oldest")
    }

    fn present(&mut self, resource: &Resource, hwnd: usize) -> Result<()> {
        self.present_over(resource, None, hwnd)
    }

    fn present_black(&mut self, hwnd: usize) -> Result<()> {
        if Presenter::hidden(hwnd) {
            return Ok(());
        }
        if self.presenter.is_none() {
            self.presenter = Some(unsafe { Presenter::new(self.gpu.clone(), hwnd as _)? });
        }
        unsafe { self.presenter.as_mut().unwrap().black() }
    }

    /// `over`: the second plane (the interface on Series S).
    fn present_over(&mut self, resource: &Resource, over: Option<&Resource>, hwnd: usize) -> Result<()> {
        if Presenter::hidden(hwnd) {
            return Ok(());
        }
        if crate::title_look::blanking() {
            return self.present_black(hwnd);
        }
        match self.present_shown(resource, over, hwnd) {
            // Minimized in between.
            Err(error) if Presenter::hidden(hwnd) => {
                eprintln!("oldwolf present skipped, the window is minimized | {error:#}");
                Ok(())
            }
            result => result,
        }
    }

    fn present_shown(&mut self, resource: &Resource, over: Option<&Resource>, hwnd: usize) -> Result<()> {
        let mut image = resource
            .color()
            .context("present source is not a color image")?;
        let mut over = over.and_then(Resource::color).filter(|over| over.is_initialized());
        // No scene yet: the interface alone, as over black.
        if !image.is_initialized() && let Some(alone) = over.take() {
            image = alone;
        }
        if !image.is_initialized() && crate::image::Image::define_new_targets() {
            if self.presenter.is_none() {
                self.presenter = Some(unsafe { Presenter::new(self.gpu.clone(), hwnd as _)? });
            }
            return unsafe { self.presenter.as_mut().unwrap().black() };
        }
        if !image.is_initialized() {
            // Bring-up (OLDWOLF_STUB=1): skipped draws leave the back buffer
            // unwritten; present it anyway so the title keeps running.
            ensure!(pipeline::stubbing(), "present source is uninitialized");
            static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !LOGGED.swap(true, Ordering::Relaxed) {
                println!("oldwolf present of an unwritten back buffer (stub mode)");
            }
        }
        if self.presenter.is_none() {
            // The WSI calls share ownership of the native queue with submit.
            self.presenter = Some(unsafe { Presenter::new(self.gpu.clone(), hwnd as _)? });
        }
        let diagnose = crate::copy_backing::enabled()
            && self.present_samples < 8
            && (self.frame_has_mesh || self.frame_native_draws >= 300);
        if diagnose {
            self.present_samples += 1;
            let producer = self.present_producers.get(&image.image);
            eprintln!("oldwolf present source | frame={} image={:?} guest={:#x?} initialized={} general={} producer_batch={producer:?} native_draws={} mesh={}",
                self.frame_index, image.image, resource.guest_address(), image.is_initialized(),
                image.is_in_general(), self.frame_native_draws, self.frame_has_mesh);
            if self.trace_present_writes {
                if let Some(writes) = self.present_writes.0.get(&image.image) {
                    for write in writes {
                        eprintln!(
                            "oldwolf present writer | frame={} image={:?} batch={} command={} {}",
                            self.frame_index, image.image, write.batch, write.command, write.operation,
                        );
                    }
                } else {
                    eprintln!("oldwolf present writer | frame={} image={:?} no recorded writer",
                        self.frame_index, image.image);
                }
            }
        }
        if self.world_profile.is_capturing() {
            self.drain_all(&resource.device, "drain_all:world_profile_present")?;
            self.world_profile.note_target(&image, || "presented backbuffer".to_owned());
            let slot = &self.slots[0];
            self.world_profile.finish(&self.gpu, slot.pool, slot.command, slot.fence, self.frame_index);
        } else if diagnose || crate::wsi::frame_capture::active() {
            self.drain_all(&resource.device, "drain_all:present_diag")?;
        } else {
            self.poll_retired(&resource.device)?;
        }
        if value_diag::wants("present-planes") {
            self.presenter.as_mut().unwrap().planes_taken =
                std::iter::once(image.clone()).chain(over.clone()).map(|i| (false, i)).collect();
        }
        let result = unsafe { self.presenter.as_mut().unwrap().blit_over(&image, Some(&image), over.as_ref(), diagnose) };
        if checkpoints::wait_diag_enabled()
            && let Some(presenter) = self.presenter.as_mut()
            && let Some(wait) = presenter.take_fence_wait()
        {
            self.wait_diag.record("present_fence", wait);
        }
        result
    }

    fn on_present(&mut self, device: &Device) -> bool {
        let gpu_idle = !self.has_inflight();
        self.on_present_with_idle(device, gpu_idle, true)
    }

    /// Without `evict` the caller sees to the textures that have to go.
    fn on_present_with_idle(&mut self, device: &Device, gpu_idle: bool, evict: bool) -> bool {
        self.present_producers.clear();
        self.present_writes.0.clear();
        self.frame_index += 1;
        self.texture_exports.presented();
        crate::fault::frame(self.frame_index);
        self.frame_upload_count = 0;
        self.frame_upload_bytes = 0;
        self.frame_budget_reset = Instant::now();
        let world_draw_threshold = std::env::var("OLDWOLF_PSO_WORLD_DRAWS")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(80);
        if self.frame_has_mesh || self.frame_native_draws >= world_draw_threshold {
            self.world_streak = self.world_streak.saturating_add(1);
            if self.world_streak >= 3 {
                crate::pipeline_cache::compile_limiter().mark_world_active();
            }
            if !core_threads::enabled()
                && !self.world_profile.is_done()
                && checkpoints::world_profile_target_streak() == Some(self.world_streak)
            {
                self.world_profile.start();
            }
        } else {
            self.world_streak = 0;
        }
        let world = self.frame_has_mesh && self.frame_native_draws >= 300;
        if core_threads::enabled() {
            world_profile::on_present(
                self.frame_index.saturating_sub(1),
                self.frame_index,
                self.world_streak,
                world,
            );
        }
        let _ = mesh::stats::on_present(world, self.frame_index);
        let draws_this_frame = self.frame_native_draws;
        crate::loading::frame(draws_this_frame.saturating_add(self.frame_mesh_draws));
        checkpoints::flush_frame_diag(
            self.frame_index,
            draws_this_frame,
            self.frame_mesh_draws,
            self.frame_dispatches,
            self.frame_submits,
        );
        if checkpoints::wait_diag_enabled() {
            let now = Instant::now();
            let wall = now.saturating_duration_since(self.wait_diag_frame_start);
            self.wait_diag_frame_start = now;
            let gpu = self.totals.gpu.saturating_sub(self.wait_diag_prev_gpu);
            self.wait_diag_prev_gpu = self.totals.gpu;
            self.wait_diag.flush_and_print(self.frame_index, wall, gpu);
        }
        if checkpoints::take_capture_request() {
            self.world_profile.start_manual();
        }
        self.prev_frame_mesh_draws = self.frame_mesh_draws;
        self.frame_native_draws = 0;
        self.frame_mesh_draws = 0;
        self.frame_dispatches = 0;
        self.frame_submits = 0;
        self.frame_has_mesh = false;
        if crate::image_memory::scratch_budget() && self.largest_batch_commands >= 256
            && self.last_pool_release.elapsed() >= Duration::from_secs(2)
        {
            // Release driver storage on idle command pools only.
            for slot in &self.slots {
                if slot.in_flight.is_none()
                    && let Err(error) = unsafe { self.gpu.device.reset_command_pool(slot.pool, vk::CommandPoolResetFlags::RELEASE_RESOURCES) }
                {
                    eprintln!("oldwolf command pool release failed | {error:?}");
                }
            }
            self.largest_batch_commands = 0;
            self.last_pool_release = Instant::now();
        }
        if evict {
            let _descriptor_gate = device.descriptor_mutation();
            bindless::evict_cold(device, self.frame_index, 0, gpu_idle);
        }
        crate::copy_backing::trim(&self.gpu);
        crate::copy_backing::frame(world);
        crate::title_look::frame(&self.gpu);
        if device.core2.get().is_none() {
            if crate::title_look::rescale_ready() {
                let _ = self.drain_all(device, "live rescale start");
                unsafe { let _ = self.gpu.device.device_wait_idle(); }
                device.reclaim_gone_targets_idle("live rescale start", true);
                crate::title_look::begin_rescale(&self.gpu, device.active_target_stats());
            } else if crate::title_look::poll_rescale_done() {
                let _ = self.drain_all(device, "live rescale finish");
                unsafe { let _ = self.gpu.device.device_wait_idle(); }
                device.reclaim_gone_targets_idle("live rescale finish", true);
                crate::title_look::finish_rescale(&self.gpu, device.active_target_stats());
            }
        }
        crate::guest::advance_fence_retire();
        upload::trim_idle_arenas();
        if self.frame_index.is_multiple_of(30)
            && let Some(priv_bytes) = crate::pipeline_cache::process_private_bytes()
        {
            let gib = priv_bytes >> 30;
            let verbose = std::env::var_os("OLDWOLF_RAM_LOG").is_some_and(|v| v != "0");
            if gib > self.ram_high_gib || (verbose && self.frame_index.is_multiple_of(150)) {
                if gib > self.ram_high_gib {
                    self.ram_high_gib = gib;
                }
                let (vram_u, vram_b) = device
                    .gpu
                    .primary_vram()
                    .and_then(|(h, _)| device.gpu.driver_usage_and_budget(h))
                    .unwrap_or((0, 0));
                let (xe, xb, he, hb) = crate::guest::import_stats();
                let spilled = crate::image::spilled_live_bytes();
                let vk_imp_live = device.gpu.allocation_live(crate::gpu::AllocationKind::HostImport);
                let vk_img_mib = device.gpu.allocation_bytes(crate::gpu::AllocationKind::Image) >> 20;
                println!(
                    "oldwolf ram | frame={} private_mib={} vram_mib={}/{} spilled_mib={} vk_img_mib={} vk_imports={} xmem_cache={}/{}MiB host_cache={}/{}MiB",
                    self.frame_index,
                    priv_bytes >> 20,
                    vram_u >> 20,
                    vram_b >> 20,
                    spilled >> 20,
                    vk_img_mib,
                    vk_imp_live,
                    xe,
                    xb >> 20,
                    he,
                    hb >> 20,
                );
            }
        }
        world
    }

    fn record_title_frame(&mut self, world: bool) {
        let presenter = self
            .presenter
            .as_ref()
            .expect("completed title presentation");
        let snapshot = metrics::PresentSnapshot {
            render: self.totals,
            present: presenter.totals,
            acquire: presenter.acquire_wall,
            pacing: presenter.present_wall,
            wait_stall: scheduler::wait_stall_total(),
        };
        match &mut self.frames {
            Some(frames) => frames.advance(snapshot, world),
            None => self.frames = Some(metrics::TitleFrames::begin(snapshot)),
        }
    }

    /// Records and runs the commands of `lists` from flat index `from` up to
    /// the first memory wait that is not met yet. Returns that wait's index:
    /// the scheduler keeps the rest in its queue, so the queue that writes
    /// the value can run meanwhile (one native queue serves all of them).
    fn submit(&mut self, owner: &Device, lists: &[Arc<RecordedList>], from: usize) -> Result<Option<SubmitStop>> {
        if order_host_commands() || crate::copy_backing::enabled() || crate::pipeline_cache::demand_graphics_pso() {
            let cmds: Vec<_> = lists.iter().flat_map(|list| list.iter()).skip(from).collect();
            let split_waits = scheduler::split_waits() || crate::copy_backing::enabled();
            let coalesce = coalesce_met_waits();
            let smart_budget = smart_mesh_budget();
            let mut at = 0;
            while let Some(command) = cmds.get(at) {
                if split_waits
                    && let Command::WaitValue { address, comparison, reference, wide } = **command
                {
                    if !Command::wait_met_gpu(address, comparison, reference, wide) {
                        return Ok(Some(SubmitStop::Wait(from + at)));
                    }
                    #[cfg(test)]
                    core_threads::trace::push(
                        self.submission_lane.0,
                        core_threads::RecordedOp::WaitValue { address, comparison, reference, wide },
                    );
                    at += 1;
                    continue;
                }
                let waited_labels = self.scheduler.waiting_label_addresses();
                let label_waiters = !waited_labels.is_empty();
                let mut end = at + ordered_prefix_len(&cmds[at..], split_waits, &waited_labels, coalesce, folds_host_write);
                let mut cut = if end < cmds.len() { "wait_or_host_command" } else { "execute_end" };
                if let Some(offset) = cmds[at..end].iter().position(|command| {
                    match command {
                        Command::NativeDraw(draw) => draw.pipeline_pending(),
                        Command::NativeDispatch(dispatch) => dispatch.pipeline_pending(),
                        _ => false,
                    }
                }) {
                    if offset == 0 {
                        return Ok(Some(SubmitStop::Pipeline(from + at)));
                    }
                    end = at + offset;
                    cut = "pipeline_pending";
                }
                let mut bounded = false;
                let other_ready = !smart_budget || self.scheduler.has_ready_other_lane(self.submission_lane.0);
                let active_limit = if !labels::enabled() {
                    None
                } else if self.world_streak < 2 {
                    labels::mesh_submit_limit()
                } else if smart_budget && self.prev_frame_mesh_draws < 3000 {
                    smart_mesh_light_max()
                } else if label_waiters && other_ready {
                    labels::world_mesh_submit_limit()
                } else if smart_budget {
                    smart_mesh_max_per_submit()
                } else {
                    None
                };
                if let Some(limit) = active_limit {
                    static BATCH_DIRECT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    let batch_direct = crate::guest::root_host::direct_xmem() && *BATCH_DIRECT.get_or_init(||
                        std::env::var_os("OLDWOLF_BATCH_DIRECT_ROOTS").is_none_or(|v| v != "0"));
                    let mut remaining = limit.saturating_mul(16);
                    for (index, command) in cmds[at..end].iter().enumerate() {
                        let cost = match command {
                            Command::NativeDraw(draw) if draw.is_mesh_draw() => 16,
                            Command::NativeDispatch(dispatch) if batch_direct && dispatch.small_direct_dispatch() => 1,
                            Command::NativeDraw(_) | Command::NativeDispatch(_)
                            | Command::Draw(_) | Command::Dispatch(_) => 4,
                            _ => 0,
                        };
                        if remaining < cost {
                            end = at + index;
                            bounded = true;
                            cut = "mesh_budget";
                            break;
                        }
                        remaining -= cost;
                    }
                }
                let signal = cmds[end - 1].label_signal();
                let waited_signal = signal
                    && (!coalesce
                        || match *cmds[end - 1] {
                            Command::Write { address, .. } => waited_labels.contains(&(address & !7)),
                            _ => label_waiters,
                        });
                if waited_signal {
                    cut = "label_signal";
                }
                if let Some(blocked) = self.submit_recoverable(owner, lists, &cmds[at..end], cut)? {
                    return Ok(Some(SubmitStop::Memory(from + at + blocked)));
                }
                at = end;
                if at < cmds.len() && crate::copy_backing::enabled() {
                    self.scheduler.accept_ingress(owner);
                    let yield_target = if smart_budget {
                        self.scheduler.has_ready_other_lane(self.submission_lane.0)
                    } else {
                        self.scheduler.has_pending_lane()
                    };
                    if (bounded || waited_signal) && yield_target
                        || matches!(cmds[at-1], Command::Write { .. } | Command::CopyMemory { .. })
                            && self.scheduler.has_ready_resume()
                    {
                        return Ok(Some(SubmitStop::Yield(from + at)));
                    }
                }
            }
            return Ok(None);
        }
        let mut stop = None;
        let cmds: Vec<&Command> = lists
            .iter()
            .flat_map(|list| list.iter())
            .enumerate()
            .skip(from)
            .take_while(|&(i, c)| match *c {
                Command::WaitValue { address, comparison, reference, wide }
                    if scheduler::split_waits()
                        && !Command::wait_met_gpu(address, comparison, reference, wide) =>
                {
                    stop = Some(i);
                    false
                }
                _ => true,
            })
            .map(|(_, c)| c)
            .collect();
        if !cmds.is_empty()
            && let Some(blocked) = self.submit_recoverable(owner, lists, &cmds, "execute_end")?
        {
            return Ok(Some(SubmitStop::Memory(from + blocked)));
        }
        Ok(stop.map(SubmitStop::Wait))
    }

    fn submit_recoverable(&mut self, owner: &Device, lists: &[Arc<RecordedList>], cmds: &[&Command], cut: &'static str) -> Result<Option<usize>> {
        if crate::copy_backing::enabled() {
            if cmds.iter().all(|cmd| matches!(cmd,
                Command::CopyMemory { .. } | Command::Write { value: Written::Value(_), .. }))
            {
                // If all commands are TITLE_LABELS writes and a GPU batch is already
                // in flight, attach them to that slot instead of draining the GPU.
                #[cfg(test)]
                for &cmd in cmds {
                    match *cmd {
                        Command::Write { address, value: Written::Value(v), bytes, .. } => {
                            core_threads::trace::push(
                                self.submission_lane.0,
                                core_threads::RecordedOp::WriteValue { address, value: v, bytes },
                            );
                        }
                        Command::CopyMemory { dst, src, bytes, .. } => {
                            core_threads::trace::push(
                                self.submission_lane.0,
                                core_threads::RecordedOp::CopyMemory { dst, src, bytes },
                            );
                        }
                        _ => {}
                    }
                }
                if async_submit_ring()
                    && labels::gpu_inflight_enabled()
                    && cmds.iter().all(|c| c.label_signal())
                    && let Some(&slot_idx) = self.in_flight_order.back()
                    && let Some(inflight) = self.slots[slot_idx].in_flight.as_mut()
                {
                    let seq = inflight.seq;
                    for &cmd in cmds {
                        if let Command::Write { address, value, bytes, lease } = *cmd {
                            if let Written::Value(v) = value {
                                labels::note_inflight(address, v, seq);
                            }
                            inflight.cpu_ops.push(DeferredCpuOp::Write {
                                address,
                                value,
                                bytes,
                                lease,
                                is_label: true,
                            });
                        }
                    }
                    crate::copy_backing::note_cpu_prefix(cmds.len());
                    return Ok(None);
                }
                if self.has_inflight() {
                    self.drain_all(owner, "drain_all:cpu_only")?;
                }
                let _mappings = victory_hle::oldwolf_graphics::lock_title_memory();
                if cmds.iter().any(|command| command.label_signal()) {
                    crate::fault::begin_submission();
                }
                unsafe { Self::publish_cpu_commands(cmds, 0, &[])? };
                crate::copy_backing::note_cpu_prefix(cmds.len());
                return Ok(None);
            }
            let mut start = 0;
            for (index, command) in cmds.iter().enumerate() {
                let Command::Copy(copy) = command else { continue };
                if copy.size < (8 << 20)
                    || copy.src.guest_address().is_none() || copy.dst.guest_address().is_none()
                {
                    continue;
                }
                if start != index
                    && let Some(blocked) = self.submit_recorded(owner, lists, &cmds[start..index], "large_cpu_copy")?
                {
                    return Ok(Some(start + blocked));
                }
                if self.has_inflight() {
                    self.drain_all(owner, "drain_all:large_copy")?;
                }
                if !copy_large_guest_buffer(copy)
                    && self.submit_recorded(owner, lists, &cmds[index..=index], "large_gpu_copy")?.is_some()
                {
                    return Ok(Some(index));
                }
                start = index + 1;
            }
            if start == cmds.len() {
                return Ok(None);
            }
            return Ok(self.submit_recorded(owner, lists, &cmds[start..], cut)?.map(|blocked| start + blocked));
        }
        self.submit_recorded(owner, lists, cmds, cut)
    }

    fn submit_recorded(&mut self, owner: &Device, lists: &[Arc<RecordedList>], cmds: &[&Command], cut: &'static str) -> Result<Option<usize>> {
        let result = self.submit_commands(owner, lists, cmds, cut);
        mesh::finish_decodes(result.is_ok());
        if let Err(error) = &result {
            let pressure = crate::image_memory::scratch_budget() && crate::copy_backing::allocation_error(error);
            if (crate::copy_backing::is_submission_boundary(error) || error.is::<HostWriteBoundary>() || pressure
                || crate::guest::can_recover_import(error)) && cmds.len() > 1 {
                let split = if copy_alias_exact_cut()
                    && let Some(alias) = error.downcast_ref::<crate::copy_backing::CopyAlias>()
                    && let Some(k) = alias.split_at()
                    && k > 0 && k < cmds.len()
                {
                    k
                } else if let Some(write) = error.downcast_ref::<HostWriteBoundary>()
                    && write.split_at < cmds.len()
                {
                    write.split_at
                } else {
                    cmds.len() / 2
                };
                let (first, second) = cmds.split_at(split);
                let boundary = if error.is::<crate::copy_backing::CopyAlias>() {
                    "copy_alias"
                } else if error.is::<HostWriteBoundary>() {
                    "host_write"
                } else if crate::copy_backing::is_submission_boundary(error) {
                    "copy_label"
                } else if pressure {
                    "memory_pressure"
                } else {
                    "guest_import"
                };
                if let Some(blocked) = self.submit_recorded(owner, lists, first, boundary)? {
                    return Ok(Some(blocked));
                }
                return Ok(self.submit_recorded(owner, lists, second, cut)?.map(|blocked| first.len() + blocked));
            }
            if pressure {
                // No title work from this recording was submitted. Reclaim
                // now, and preserve this command and all later lane entries.
                self.drain_all(owner, "drain_all:memory_pressure")?;
                crate::copy_backing::reclaim_idle_buffers();
                self.gpu.trim_memory_blocks();
                crate::copy_backing::note_memory_wait(error);
                return Ok(Some(0));
            }
        }
        // Name the lost command: a dropped setup dispatch breaks later draws.
        if let (Err(error), &[command]) = (&result, cmds) && crate::guest::can_recover_import(error) {
            static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
                eprintln!("oldwolf command dropped | {}", checkpoints::command_label(0, command));
            }
        }
        crate::guest::skip_failed_import(result, "unsubmitted command")?;
        Ok(None)
    }

    fn submit_commands(&mut self, owner: &Device, lists: &[Arc<RecordedList>], cmds: &[&Command], cut: &'static str) -> Result<()> {
        if checkpoints::wait_diag_enabled() {
            self.wait_diag.note_submit_start(self.in_flight_order.len());
        }
        // Pipeline compilation can wait for a driver worker. Finish demanded
        // compute before taking the descriptor and title mapping locks.
        if crate::pipeline_cache::demand_compute_pso() {
            for &command in cmds {
                if let Command::NativeDispatch(dispatch) = command {
                    dispatch.prepare_pipeline()?;
                }
            }
        }
        for &command in cmds {
            if let Command::NativeDraw(draw) = command {
                draw.check_pipeline()?;
            }
        }
        self.drain_before_discovery(owner, cmds)?;
        if self.world_profile.is_capturing() && self.has_inflight() {
            self.drain_all(owner, "drain_all:world_profile_submit")?;
        }
        let slot_idx = self.acquire_free_slot(owner)?;
        let slot_pool = self.slots[slot_idx].pool;
        let cmd = self.slots[slot_idx].command;
        let slot_copy_commands = self.slots[slot_idx].copy_commands;
        let slot_fence = self.slots[slot_idx].fence;
        let slot_timestamps = self.slots[slot_idx].timestamps;

        let mut descriptor_gate = Some(if submit_holds_gate() { owner.descriptor_mutation() } else { None });
        let marker_from = draw_markers::next_seq();
        let _recording = bindless::RecordingGuard::new();
        crate::fault::begin_submission();
        self.frame_submits = self.frame_submits.saturating_add(1);
        checkpoints::note_submit_cut(cut);
        self.largest_batch_commands = self.largest_batch_commands.max(cmds.len());
        let want_mappings = crate::copy_backing::enabled() || ((crate::fault::strict_lifetime()
            || title_memory::mapping_lock()) && !cmds.iter().any(|command| matches!(command, Command::WaitValue { .. })));
        let mut mappings = want_mappings.then(victory_hle::oldwolf_graphics::lock_title_memory);
        let record = std::time::Instant::now();
        let mut trace = checkpoints::Trace::new_for(self.world_profile.is_capturing());
        let mut initialized = BTreeSet::new();
        // Speculative recordings may fail alias checks or allocation. Only
        // a retired GPU submission can publish a new indirect snapshot.
        let mut mesh_indirect = self.mesh_indirect.clone();
        let submission = indirect::Submission {
            batch: crate::fault::submission_number(),
            lane: self.submission_lane.0,
            sequence: self.submission_lane.1,
            cut,
        };
        let mut skipped_import_commands = BTreeSet::new();
        let mut skipped_import_draws = BTreeSet::new();
        let mut produced = BTreeSet::new();
        let require_producer = title_memory::readback_producer();
        let mut present_writes = (self.trace_present_writes && self.present_samples < 8)
            .then(PresentWrites::default);
        let mut dispatched = Vec::new();
        let mut native_done = Vec::new();
        let mut drawn = Vec::new();
        let mut dynamic_uploads: Vec<(Arc<descriptors::View>, placed::Upload)> = Vec::new();
        let mut copy_uploads = Vec::new();
        let mut guest_writes = writeback::Batch::new(self.texture_exports.clone());
        let mut world_captures = Vec::new();
        if self.frame_budget_reset.elapsed() >= Duration::from_millis(33) {
            self.frame_upload_count = 0;
            self.frame_upload_bytes = 0;
            self.frame_budget_reset = Instant::now();
        }
        // Keep retired descriptor objects alive until this slot's fence completes
        // when prior GPU batches may still be in flight or strict lifetime is active.
        let retired_views = {
            let taken = {
                let mut native = self.native.lock().unwrap_or_else(|e| e.into_inner());
                std::mem::take(&mut native.retired)
            };
            if self.has_inflight() || crate::fault::strict_lifetime() || async_submit_ring() {
                taken
            } else {
                drop(taken);
                Vec::new()
            }
        };
        if crate::guest::import_cleanup_on() {
            let epoch = crate::guest::dead_section_epoch();
            if epoch != self.last_dead_section_epoch {
                self.last_dead_section_epoch = epoch;
                let purged = owner
                    .views
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .purge_dead_buffers();
                if purged > 0 {
                    static PURGED_TOTAL: AtomicU64 = AtomicU64::new(0);
                    let total = PURGED_TOTAL.fetch_add(purged as u64, Ordering::Relaxed) + purged as u64;
                    static CALLS: AtomicU64 = AtomicU64::new(0);
                    let c = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
                    if c <= 8 || c.is_power_of_two() {
                        println!(
                            "oldwolf dead section purge | pass={c} purged={purged} total={total}"
                        );
                    }
                }
            }
        }
        let mut blocked_roots = BTreeSet::new();
        if title_memory::root_ranges() {
            for (index, command) in cmds.iter().enumerate() {
                let counter = match command {
                    Command::NativeDraw(draw) if !draw.writable_roots_live() =>
                        (&crate::status::SKIPPED_DRAWS, "graphics_root_unavailable"),
                    Command::NativeDispatch(dispatch) if !dispatch.writable_roots_live() => {
                        if crate::guest::root_host::direct_xmem() && dispatch.uses_in_place() {
                            bail!("direct-root dispatch lost its title mapping before execution");
                        }
                        (&crate::status::SKIPPED_DISPATCHES, "compute_root_unavailable")
                    }
                    _ => continue,
                };
                crate::status::skip(counter.0, counter.1);
                blocked_roots.insert(index);
            }
        }
        if !blocked_roots.is_empty() {
            static REJECTED_ROOTS: AtomicU64 = AtomicU64::new(0);
            let count = blocked_roots.len() as u64;
            let previous = REJECTED_ROOTS.fetch_add(count, Ordering::Relaxed);
            let total = previous + count;
            if previous == 0 || total.ilog2() != previous.ilog2() {
                eprintln!("oldwolf refused root work | frame={} batch_rejected={count} total={total}", self.frame_index);
            }
        }
        let kept;
        let (cmds, kept_indices): (&[&Command], Option<Vec<usize>>) = if blocked_roots.is_empty() {
            (cmds, None)
        } else {
            let mut kept_cmds = Vec::with_capacity(cmds.len() - blocked_roots.len());
            let mut indices = Vec::with_capacity(cmds.len() - blocked_roots.len());
            for (i, &command) in cmds.iter().enumerate() {
                if !blocked_roots.contains(&i) {
                    kept_cmds.push(command);
                    indices.push(i);
                }
            }
            kept = kept_cmds;
            (&kept, Some(indices))
        };
        let mut depth_uavs = descriptors::FastSet::default();
        let mut mirror_views = descriptors::FastMap::default();
        let mut storage_images = descriptors::FastSet::default();
        let mut storage_buffers = descriptors::FastSet::default();
        let mut batch_images = descriptors::BatchImages::new(
            descriptors::reuse_ready_images() && !self.world_profile.is_capturing(),
        );
        let mut batch_shared: Option<bindless::Shared> = None;
        let mut sampled_uploads = std::collections::VecDeque::new();
        let order_shader_writes = sync_shader_buffers();
        let strict_shader_barriers = sync_shader_buffers_strict();
        let validate = binding_validate::validate_bindings() || binding_validate::guard_gpu_writes();
        let enforce = binding_validate::skip_invalid_bindings();
        let use_batch_image_cache = bindless::safe_records_on() && batch_image_cache_on();
        let mut filtered = Vec::new();
        let mut filtered_indices = Vec::new();
        let mut copy_uses = crate::copy_backing::Batch::default();
        {
            let safe_records = bindless::safe_records_on() || binding_validate::refresh_buffer_records();
            let frame_index = self.frame_index;
            let seen_static = &mut self.discovery_static;
            let seen_dynamic = &mut self.discovery_dynamic;
            let write_handles = &mut self.discovery_writes;
            let copy_candidates = &mut self.discovery_copy_candidates;
            seen_static.clear();
            seen_dynamic.clear();
            write_handles.clear();
            copy_candidates.clear();
            let track_copy = crate::copy_backing::enabled();
            let coalesced = descriptors::coalesced_discovery();
            let fast_disc = safe_records && coalesced && descriptors::fast_discovery();
            let mut pass = binding_validate::ValidationPass::default();
            let mut views = {
                let _wait = crate::copy_backing::timing::measure(
                    crate::copy_backing::timing::Phase::DescriptorWait,
                );
                descriptors::ViewsAccess::new(&owner.views, discovery_read())
            };
            let _discovery = crate::copy_backing::timing::measure(
                crate::copy_backing::timing::Phase::Discovery,
            );
            if use_batch_image_cache {
                batch_shared = views.bindless.as_ref().map(|b| b.shared.clone());
            }
            let defer_speculative = coalesced && !validate && !enforce
                && bindless::handle_stale_records();
            let discover_dynamic = |views: &mut descriptors::ViewsAccess<'_>, at,
                                        depth_uavs: &mut descriptors::FastSet<u64>,
                                        storage_images: &mut descriptors::FastSet<u64>,
                                        storage_buffers: &mut descriptors::FastSet<u64>,
                                        copy_candidates: &mut Vec<(u64, u32)>| {
                if fast_disc {
                    let meta = views.classify_dynamic(
                        owner,
                        at,
                        order_shader_writes,
                        track_copy,
                    );
                    if meta.depth_uav {
                        depth_uavs.insert(at);
                    }
                    if meta.storage_image {
                        storage_images.insert(at);
                    }
                    if meta.storage_buffer {
                        storage_buffers.insert(at);
                    }
                    if meta.copy_global != u32::MAX {
                        copy_candidates.push((at, meta.copy_global));
                    }
                    return;
                }
                if safe_records {
                    views.write().sync_speculative(owner, at);
                }
                match &views.shader_slot(at) {
                    Some(descriptors::Slot::Image(view)) => {
                        if view.depth_storage.is_some() {
                            depth_uavs.insert(at);
                        }
                        if order_shader_writes && view.writable {
                            storage_images.insert(at);
                        }
                    }
                    Some(descriptors::Slot::Buffer(buffer)) => {
                        if order_shader_writes && buffer.is_writable() {
                            storage_buffers.insert(at);
                        }
                        if track_copy && coalesced {
                            copy_candidates.push((at, u32::MAX));
                        }
                    }
                    Some(descriptors::Slot::Constant { .. }) => {
                        if track_copy && coalesced {
                            copy_candidates.push((at, u32::MAX));
                        }
                    }
                    _ => {}
                }
            };
            let mut prev_lists: Option<(&[u64], &reach::Reach, &reach::Reach)> = None;
            for (index, &command) in cmds.iter().enumerate() {
                let orig = kept_indices.as_ref().map_or(index, |v| v[index]);
                copy_uses.set_command(Some(orig));
                let _origin = crate::memory_trace::operation(|| checkpoints::command_label(index, command));
                let mut valid = true;
                let (statics, dynamics, writes) = match command {
                    Command::NativeDispatch(d) => {
                        if validate {
                            valid &= d.validate_bindings(&views, &mut pass);
                        }
                        d.track_copy_roots(&mut copy_uses);
                        (d.static_sync_handles(), d.dynamic_sync_handles(), d.copy_write_handles())
                    }
                    Command::NativeDraw(d) => {
                        if validate {
                            valid &= d.validate_bindings(&views, &mut pass);
                            for (slot, target) in d.targets().enumerate() {
                                valid &= binding_validate::check_attachment(target, d.shader_name(), slot);
                            }
                        }
                        d.track_copy_roots(&mut copy_uses);
                        (d.static_sync_handles(), d.dynamic_sync_handles(), d.copy_write_handles())
                    }
                    _ => {
                        if enforce {
                            filtered.push(command);
                            filtered_indices.push(orig);
                        }
                        continue;
                    }
                };
                if enforce && !valid {
                    continue;
                }
                // The same handle lists as the previous command change nothing:
                // every handle is already seen with an earlier command index.
                let repeat = skip_repeat_discovery()
                    && prev_lists.is_some_and(|(s, d, w)| s == statics && d == dynamics && w == writes);
                prev_lists = Some((statics, dynamics, writes));
                if !repeat {
                for at in writes.iter() {
                    write_handles.entry(at).or_insert(orig);
                }
                for &at in statics {
                    if let std::collections::hash_map::Entry::Vacant(slot) = seen_static.entry(at) {
                        let first = seen_dynamic.remove(&at).map_or(orig, |d| d.min(orig));
                        slot.insert(first);
                        if fast_disc {
                            if let Some((slot_kind, slot_flags, global_slot)) = views.meta_static(owner, at) {
                                match slot_kind {
                                    descriptors::OBS_KIND_IMAGE => {
                                        if let Some(view) = &views.image_slot_unchecked(at) {
                                            if use_batch_image_cache {
                                                batch_images.views.insert(at, view.clone());
                                            }
                                            if crate::copy_backing::residency() && let Some(tex) = &view.placed {
                                                tex.touch(frame_index);
                                            }
                                            if crate::fault::strict_lifetime() && !view.is_resident()
                                                && view.placed.as_ref().is_some_and(|tex| tex.standalone_sampled())
                                            {
                                                sampled_uploads.push_back(view.clone());
                                            }
                                            if writeback::native_candidate(view) {
                                                mirror_views.insert(at, view.clone());
                                            }
                                            if (slot_flags & descriptors::OBS_FLAG_DEPTH_STORAGE) != 0 {
                                                depth_uavs.insert(at);
                                            }
                                            if order_shader_writes && (slot_flags & descriptors::OBS_FLAG_WRITABLE) != 0 {
                                                storage_images.insert(at);
                                            }
                                        }
                                    }
                                    descriptors::OBS_KIND_BUFFER => {
                                        if order_shader_writes && (slot_flags & descriptors::OBS_FLAG_WRITABLE) != 0 {
                                            storage_buffers.insert(at);
                                        }
                                        if track_copy && global_slot != u32::MAX {
                                            copy_candidates.push((at, global_slot));
                                        }
                                    }
                                    descriptors::OBS_KIND_CONSTANT => {
                                        if track_copy && global_slot != u32::MAX {
                                            copy_candidates.push((at, global_slot));
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            continue;
                        }
                        if safe_records {
                            views.write().sync(owner, at);
                        }
                        match &views.shader_slot(at) {
                            Some(descriptors::Slot::Image(view)) => {
                                if use_batch_image_cache {
                                    batch_images.views.insert(at, view.clone());
                                }
                                if crate::copy_backing::residency() && let Some(tex) = &view.placed {
                                    tex.touch(frame_index);
                                }
                                if crate::fault::strict_lifetime() && !view.is_resident()
                                    && view.placed.as_ref().is_some_and(|tex| tex.standalone_sampled())
                                {
                                    sampled_uploads.push_back(view.clone());
                                }
                                if writeback::native_candidate(view) {
                                    mirror_views.insert(at, view.clone());
                                }
                                if view.depth_storage.is_some() {
                                    depth_uavs.insert(at);
                                }
                                if order_shader_writes && view.writable {
                                    storage_images.insert(at);
                                }
                            }
                            Some(descriptors::Slot::Buffer(buffer)) => {
                                if order_shader_writes && buffer.is_writable() {
                                    storage_buffers.insert(at);
                                }
                                if track_copy && coalesced {
                                    copy_candidates.push((at, u32::MAX));
                                }
                            }
                            Some(descriptors::Slot::Constant { .. }) => {
                                if track_copy && coalesced {
                                    copy_candidates.push((at, u32::MAX));
                                }
                            }
                            _ => {}
                        }
                    }
                }
                for at in dynamics.iter() {
                    if !seen_static.contains_key(&at) {
                        let inserted = match seen_dynamic.entry(at) {
                            std::collections::hash_map::Entry::Vacant(slot) => {
                                slot.insert(orig);
                                true
                            }
                            std::collections::hash_map::Entry::Occupied(_) => false,
                        };
                        if inserted && !defer_speculative {
                            discover_dynamic(&mut views, at, &mut depth_uavs, &mut storage_images, &mut storage_buffers, copy_candidates);
                        }
                    }
                }
                }
                if crate::memory_trace::enabled() {
                    views.trace_copy_writers(writes.iter());
                }
                if enforce {
                    filtered.push(command);
                    filtered_indices.push(orig);
                }
                // Let the title record threads in between chunks: discovery
                // held `views` 118-200 ms per world frame (fps20..fps30 copy timing),
                // and every draw prepare needs it. A slot rewritten between
                // chunks is the same case as one rewritten after discovery.
                let chunk = discovery_chunk();
                if chunk != 0 && index % chunk == chunk - 1 {
                    views.flush_pending();
                    drop(views);
                    views = descriptors::ViewsAccess::new(&owner.views, discovery_read());
                }
            }
            if defer_speculative {
                // Static references have first claim on a slot across the
                // entire batch. Probe only the remaining speculative slots.
                for &at in seen_dynamic.keys() {
                    discover_dynamic(&mut views, at, &mut depth_uavs, &mut storage_images, &mut storage_buffers, copy_candidates);
                }
            }
            if track_copy {
                let (static_count, dynamic_count) = (seen_static.len(), seen_dynamic.len());
                if coalesced {
                    for &(at, global_slot) in copy_candidates.iter() {
                        let first_cmd = seen_static.get(&at).or_else(|| seen_dynamic.get(&at)).copied();
                        let write_cmd = write_handles.get(&at).copied();
                        copy_uses.set_commands(first_cmd, write_cmd);
                        if global_slot != u32::MAX {
                            views.track_copy_global(global_slot, write_cmd.is_some(), &mut copy_uses);
                        } else {
                            views.track_copy_slot(at, write_cmd.is_some(), &mut copy_uses);
                        }
                    }
                } else {
                    for (&at, &first_cmd) in seen_static.iter().chain(seen_dynamic.iter()) {
                        let write_cmd = write_handles.get(&at).copied();
                        copy_uses.set_commands(Some(first_cmd), write_cmd);
                        views.track_copy_slot(at, write_cmd.is_some(), &mut copy_uses);
                    }
                }
                copy_uses.note_discovery(cmds.len(), static_count, dynamic_count);
            }
            copy_uses.clear_command();
            if safe_records {
                views.flush_pending();
            }
        }
        let cached_images = use_batch_image_cache.then_some(&batch_images);
        let cached_shared = batch_shared.as_ref();
        let cmds = if enforce {
            let mut keep = 0usize;
            for read in 0..filtered.len() {
                if filtered[read].validate_other_bindings(owner) {
                    filtered.swap(keep, read);
                    filtered_indices.swap(keep, read);
                    keep += 1;
                }
            }
            filtered.truncate(keep);
            filtered_indices.truncate(keep);
            filtered.as_slice()
        } else {
            if validate {
                for command in cmds {
                    command.validate_other_bindings(owner);
                }
            }
            cmds
        };
        if validate {
            binding_validate::write_summary(false);
        }
        if cmds.len() > 1 {
            copy_uses.check_aliases(false).map_err(|error| {
                if crate::copy_backing::is_submission_boundary(&error) { error } else { crate::guest::copy_error(error) }
            })?;
            copy_uses.check_label_boundary()?;
            if let Some(index) = self.folded_write_conflict(cmds, &copy_uses, &sampled_uploads, &mirror_views) {
                checkpoints::note_ring_event("host_write_cut");
                return Err(HostWriteBoundary {
                    split_at: if enforce { filtered_indices[index] } else {
                        kept_indices.as_ref().map_or(index, |kept| kept[index])
                    } + 1,
                }.into());
            }
        }
        self.drain_conflicting_cpu_ops(
            owner,
            cmds,
            &copy_uses,
            &sampled_uploads,
            &mirror_views,
            mappings.is_some(),
        )?;
        let drain_orig_indices: Vec<usize> = if crate::copy_backing::gpu_read_no_drain() {
            batch_orig_indices(cmds.len(), enforce.then_some(filtered_indices.as_slice()), kept_indices.as_deref())
        } else {
            Vec::new()
        };
        self.drain_conflicting_copy_writers(
            owner,
            cmds,
            &copy_uses,
            &sampled_uploads,
            &mirror_views,
            mappings.is_some(),
            &drain_orig_indices,
        )?;
        let written_copy_ids = copy_uses.written_ids();
        let _record_arena = if slot_record_snapshot() {
            let need = self.native.lock().unwrap_or_else(|e| e.into_inner()).arena_need;
            let want = need.max(256 << 10).next_power_of_two();
            let slot = &mut self.slots[slot_idx];
            if slot.records_arena.as_ref().is_none_or(|arena| arena.size < want) {
                slot.records_arena = None;
                slot.records_arena = Some(Buffer::new(&self.gpu, want, Placement::Mapped)?);
            }
            let arena = slot.records_arena.as_ref().expect("records arena");
            let base = arena.mapping().context("records arena unmapped")?.as_ptr().addr();
            let mut native = self.native.lock().unwrap_or_else(|e| e.into_inner());
            native.arena = Some((arena.handle, base, arena.size, 0));
            native.shared_copy = false;
            Some(RecordArena(self.native.clone()))
        } else {
            None
        };
        let (_, regions, usage, need_initial_clear) = {
            let mut native = self.native.lock().unwrap_or_else(|e| e.into_inner());
            let need_clear = native.usage.is_some() && !native.usage_cleared;
            if need_clear {
                native.usage_cleared = true;
            }
            (native.records, native.take_dirty(), native.usage.clone(), need_clear)
        };
        // Own handles, so the upload guard below may retire a batch.
        let native_shared = self.native.clone();
        let gpu_shared = self.gpu.clone();
        let mut descriptor_copies = PendingDescriptorCopies {
            shared: &native_shared,
            regions,
            reset_usage: need_initial_clear,
            submitted: false,
        };
        let mut resolved_buffers = Vec::new();
        let mut gpu_queries = Vec::new();
        let mut ran_native = false;
        let current_frame = self.frame_index;
        let device = &gpu_shared.device;
        // All logical queues share this queue and mutex. This bring-up path
        // waits before releasing recorded references or resetting the pool.
        unsafe {
            device.reset_command_pool(slot_pool, vk::CommandPoolResetFlags::empty())
                .context("vkResetCommandPool (title queue)")?;
            device.reset_fences(&[slot_fence])?;
            device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            ).context("vkBeginCommandBuffer (title queue)")?;
            if !descriptor_copies.regions.is_empty() {
                self.native.lock().unwrap_or_else(|e| e.into_inner())
                    .copy_records(device, cmd, &descriptor_copies.regions);
            }
            if need_initial_clear
                && let Some((ref usage_gpu, _, usage_bytes)) = usage
            {
                device.cmd_fill_buffer(cmd, usage_gpu.handle, 0, usage_bytes, 0);
            }
            // Separate batches can consume earlier transfer and compute writes.
            // Exact buffer ranges within the batch are tracked by Recording.
            let prior = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
            device
                .cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&prior));
            let batch_queries = self.world_profile.query_pool(&self.gpu, slot_timestamps);
            device.cmd_reset_query_pool(cmd, batch_queries, 0, trace.reset_count(cmds.len()));
            let title_times = title_times(cmds);
            let mut title_times_taken = 0;
            if title_times != 0 {
                device.cmd_reset_query_pool(cmd, slot_timestamps, first_title_time(), title_times);
            }
            device.cmd_write_timestamp2(
                cmd,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                batch_queries,
                0,
            );
            let mut recording = Recording::new(
                device,
                cmd,
                vk::PipelineLayout::null(),
                vk::Pipeline::null(),
                vk::QueryPool::null(),
            );
            recording.copies = copy_uses;
            recording.copy_scratch = std::mem::take(&mut self.copy_scratch);
            recording.detile_scratch.clone_from(&self.detile_scratch);
            // The whole batch sees the final bindless descriptor contents.
            // Prepare newly referenced standalone sampled images at the head
            // so an earlier dynamic access can use them in GENERAL layout.
            if !sampled_uploads.is_empty() || !self.materialize_queue.is_empty() {
                let max_bytes = max_dynamic_bytes_per_frame();
                let mut dyn_barriers = Vec::new();
                let mut pending_memory = Vec::new();
                let mut rebound = false;
                loop {
                    let (view, budgeted) = if let Some(view) = sampled_uploads.pop_front() {
                        (view, false)
                    } else if self.frame_upload_count < MAX_DYNAMIC_UPLOADS_PER_FRAME
                        && (self.frame_upload_bytes < max_bytes || self.frame_upload_count == 0)
                        && let Some(view) = self.materialize_queue.pop_front()
                    {
                        (view, true)
                    } else {
                        break;
                    };
                    let Some(tex) = view.placed.clone() else {
                        continue;
                    };
                    tex.clear_queued();
                    if view.is_resident() && !tex.needs_upload() && !tex.needs_alias_rebind() {
                        continue;
                    }
                    let bytes = tex.source_bytes();
                    bindless::evict_cold(owner, current_frame, bytes, !self.has_inflight());
                    let (image, _, retired_old, changed) = match view.materialize_view_retiring() {
                        Ok(ok) => ok,
                        Err(error) => {
                            if crate::image_memory::shared_budget() && crate::copy_backing::allocation_error(&error)
                                && tex.try_mark_queued()
                            {
                                pending_memory.push(view);
                            }
                            bindless::note("materialize dynamic texture failed", format_args!("{error:#}"));
                            continue;
                        }
                    };
                    tex.touch(current_frame);
                    recording.note_image(image.image);
                    if changed {
                        let mut views = owner.views.lock().unwrap_or_else(|e| e.into_inner());
                        views.note_resident(&view);
                        if let Some(b) = &mut views.bindless {
                            if let Some(retired) = retired_old {
                                b.retire_image_view(retired);
                            }
                            b.rebind_view(&view);
                        }
                        rebound = true;
                    }
                    if !initialized.contains(&image.image) && tex.needs_upload()
                        && !tex.resource.is_guest_gpu_written()
                    {
                        match tex.upload_sampled(&view.resource.device, &image, cmd, &mut recording, image.is_in_general())
                        {
                            Ok(upload) => {
                                dyn_barriers.push(image.barrier(
                                    vk::PipelineStageFlags2::ALL_GRAPHICS
                                        | vk::PipelineStageFlags2::COMPUTE_SHADER,
                                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                                    true,
                                ));
                                initialized.insert(image.image);
                                if require_producer {
                                    produced.insert(image.image);
                                }
                                dynamic_uploads.push((view, upload));
                            }
                            Err(error) if error.is::<placed::SnapshotPending>() => {
                                if !image.is_in_general() {
                                    let retired = view.demote_to_placeholder();
                                    let mut views = owner.views.lock().unwrap_or_else(|e| e.into_inner());
                                    if let Some(b) = &mut views.bindless {
                                        if let Some(retired) = retired { b.retire_image_view(retired); }
                                        b.rebind_view(&view);
                                    }
                                    rebound = true;
                                }
                                if tex.try_mark_queued() {
                                    pending_memory.push(view);
                                }
                                bindless::note("dynamic texture awaiting complete source", format_args!("{}", tex.state()));
                            }
                            Err(error) => {
                                if crate::image_memory::shared_budget() && crate::copy_backing::allocation_error(&error) {
                                    if tex.try_mark_queued() {
                                        pending_memory.push(view);
                                    }
                                } else if !crate::guest::can_recover_import(&error) {
                                    tex.defer_until_published();
                                }
                                bindless::note("dynamic texture upload failed", format_args!("{error:#}"));
                            }
                        }
                    } else if !initialized.contains(&image.image) && !image.is_in_general() && tex.is_alias() {
                        let cleared = bindless::define_first_image_use() && image.initialize_zero(cmd);
                        dyn_barriers.push(image.barrier(
                            vk::PipelineStageFlags2::ALL_GRAPHICS
                                | vk::PipelineStageFlags2::COMPUTE_SHADER,
                            vk::AccessFlags2::SHADER_SAMPLED_READ,
                            cleared,
                        ));
                        initialized.insert(image.image);
                        if cleared {
                            image.initialize();
                        } else {
                            image.mark_general();
                        }
                    }
                    if budgeted {
                        self.frame_upload_count += 1;
                        self.frame_upload_bytes += bytes;
                    }
                }
                self.materialize_queue.extend(pending_memory);
                if rebound {
                    owner.views.lock().unwrap_or_else(|e| e.into_inner()).flush();
                }
                if !dyn_barriers.is_empty() {
                    device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().image_memory_barriers(&dyn_barriers),
                    );
                }
            }
            indirect_guard::begin_batch_with_idle(owner, !self.has_inflight());
            if wait_acquire() {
                // Without the own per-writer barrier nothing else orders an
                // earlier batch's shader writes before this batch's reads when
                // copy prepare is skipped (in-place-only batches): one full
                // dependency per batch, scope = everything submitted before.
                let all = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
                device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&all));
            }
            let _ = trace.mark(device, cmd, batch_queries, || "batch uploads and descriptor copies".to_owned());
            let orig_index = |index: usize| {
                if enforce {
                    filtered_indices[index]
                } else {
                    kept_indices.as_ref().map_or(index, |v| v[index])
                }
            };
            let mut commands = cmds.iter().copied().enumerate().peekable();
            while let Some((index, command)) = commands.next() {
                let orig = orig_index(index);
                recording.copies.set_command(Some(orig));
                let _origin = crate::memory_trace::operation(|| checkpoints::command_label(index, command));
                let mut wrote_shader_memory = false;
                let mut wrote_from_graphics = false;
                let mut wrote_from_compute = false;
                match command {
                    // Core 2 alone makes them.
                    Command::Own(_) | Command::Upscale(_) | Command::DeferredDraw(_) => {}
                    Command::Copy(copy) => {
                        #[cfg(test)]
                        core_threads::trace::push(
                            self.submission_lane.0,
                            core_threads::RecordedOp::Copy {
                                src_off: copy.src_offset,
                                dst_off: copy.dst_offset,
                                size: copy.size,
                            },
                        );
                        if !title_memory::buffer("CopyBufferRegion", &copy.dst, copy.dst_offset, copy.size, copy.dst_lease, true)
                            || !title_memory::buffer("CopyBufferRegion source", &copy.src, copy.src_offset, copy.size, copy.src_lease, false)
                        {
                            continue;
                        }
                        let views = copy.src.buffer_slice_for(copy.src_offset, copy.size, "buffer copy source").and_then(|src|
                            copy.dst.buffer_slice_for(copy.dst_offset, copy.size, "buffer copy destination").map(|dst| (src, dst)));
                        let Some((src, dst)) = crate::guest::skip_failed_import(views, "CopyBufferRegion")? else {
                            continue;
                        };
                        let source = src.span(0, copy.size)?;
                        let destination = dst.span(0, copy.size)?;
                        let overlap = title_memory::alias_copy() && copy.src.guest_address().zip(copy.dst.guest_address())
                            .is_some_and(|(src, dst)| crate::guest::physical_copy_overlap(
                                src + copy.src_offset, dst + copy.dst_offset, copy.size));
                        if overlap {
                            static STAGED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
                            STAGED.get_or_init(|| eprintln!("oldwolf memory copy | staged overlapping XMem aliases"));
                            let staging = recording.copy_scratch(&self.gpu, copy.size)?;
                            recording.record(&[
                                Packet::Copy { source, destination: staging },
                                Packet::Copy { source: staging, destination },
                            ])?;
                        } else {
                            recording.record(&[Packet::Copy { source, destination }])?;
                        }
                        if dst.mapping().is_some() {
                            recording.record(&[Packet::HostRead(destination)])?;
                        }
                        guest_writes.publish_buffer(&copy.dst, copy.dst_offset, copy.size);
                        resolved_buffers.extend([src, dst]);
                    }
                    Command::PipelineSync(scope) => {
                        #[cfg(test)]
                        core_threads::trace::push(
                            self.submission_lane.0,
                            core_threads::RecordedOp::PipelineSync,
                        );
                        let mut scope = *scope;
                        if fold_uav_barriers() {
                            while let Some(&(_, Command::PipelineSync(next))) = commands.peek() {
                                scope = scope.fold_next(*next);
                                commands.next();
                            }
                        }
                        let scopes = [if sync_scope::narrow_barriers() {
                            scope.to_vk_barrier()
                        } else {
                            sync_scope::SyncScope::FULL.to_vk_barrier()
                        }];
                        device.cmd_pipeline_barrier2(
                            cmd,
                            &vk::DependencyInfo::default().memory_barriers(&scopes),
                        );
                    }
                    Command::TextureTransfer(transfer) => {
                        if !transfer.authorized() {
                            continue;
                        }
                        let uploaded = if !transfer.upload {
                            let upload = transfer::prepare_guest_source(
                                &transfer.image, cmd, &mut recording, &mut initialized,
                            );
                            let Some(upload) = crate::guest::skip_failed_import(upload, "CopyTextureRegion source")? else {
                                skipped_import_commands.insert(std::ptr::from_ref(command));
                                continue;
                            };
                            let uploaded = upload.is_some();
                            copy_uploads.extend(upload);
                            uploaded
                        } else { false };
                        let image = transfer
                            .image
                            .image()
                            .context("texture copy lost its image")?;
                        recording.note_image(image.image);
                        let seen = initialized.contains(&image.image) || image.is_in_general();
                        let transfer_outcome = transfer.record(
                            &mut recording,
                            device,
                            cmd,
                            seen,
                            image.is_initialized() || uploaded || if require_producer {
                                produced.contains(&image.image)
                            } else {
                                initialized.contains(&image.image)
                            },
                        );
                        let Some((buffer, touched_image)) = crate::guest::skip_failed_import(transfer_outcome, "CopyTextureRegion footprint")? else {
                            skipped_import_commands.insert(std::ptr::from_ref(command));
                            continue;
                        };
                        resolved_buffers.push(buffer);
                        if touched_image {
                            initialized.insert(image.image);
                        }
                        if require_producer && (transfer.upload || uploaded) {
                            produced.insert(image.image);
                        }
                        if let Some(writes) = &mut present_writes
                            && (transfer.upload && touched_image || uploaded)
                        {
                            writes.note(image.image, submission.batch, index, || "buffer image upload".into());
                        }
                        transfer.writeback(&mut guest_writes, cmd, &image, &mut recording);
                    }
                    Command::ImageCopy(copy) => {
                        let upload = transfer::prepare_guest_source(&copy.src, cmd, &mut recording, &mut initialized);
                        let Some(upload) = crate::guest::skip_failed_import(upload, "image copy source")? else {
                            skipped_import_commands.insert(std::ptr::from_ref(command));
                            continue;
                        };
                        copy_uploads.extend(upload);
                        copy.record(device, cmd, &mut recording, &mut initialized)?;
                        if require_producer && let Some(image) = copy.dst.image() {
                            produced.insert(image.image);
                        }
                        if let Some(writes) = &mut present_writes
                            && let Some(dst) = copy.dst.image()
                        {
                            writes.note(dst.image, submission.batch, index, || {
                                format!("image copy src={:?}", copy.src.image().map(|src| src.image))
                            });
                        }
                        copy.writeback(&mut guest_writes, cmd, &mut recording);
                    }
                    Command::ClearDepth {
                        target,
                        value,
                        aspects,
                    } => {
                        let image = target.image();
                        let seen = !initialized.insert(image.image) || image.is_in_general();
                        image.clear_depth(cmd, *value, target.range.aspect_mask(*aspects), seen);
                        if require_producer {
                            produced.insert(image.image);
                        }
                    }
                    Command::Dispatch(dispatch) => {
                        dispatched.push(dispatch.record(
                            device,
                            cmd,
                            &mut recording,
                            &mut initialized,
                        )?);
                    }
                    Command::NativeDispatch(dispatch) => {
                        ran_native = true;
                        self.frame_dispatches = self.frame_dispatches.saturating_add(1);
                        let mut writes = BTreeSet::new();
                        guest_writes.prepare_views(
                            dispatch.static_sync_handles().iter().filter_map(|at|
                                mirror_views.get(at).map(Arc::as_ref)),
                            cmd, &mut recording, &mut initialized, &mut writes,
                        );
                        if self.world_profile.is_capturing()
                            && dispatch.checkpoint_label().contains("5fe725d5302be56c")
                        {
                            let views = owner.views.lock().unwrap_or_else(|e| e.into_inner());
                            let mut captured = 0usize;
                            for (ri, &at) in dispatch.static_sync_handles().iter().enumerate() {
                                if captured >= 10 {
                                    break;
                                }
                                if let Some(descriptors::Slot::Buffer(buf)) = &views.shader_slot(at)
                                    && let Ok((src, off, size, stride, _fmt, writable)) = buf.record_source()
                                    && size <= 65536
                                {
                                    self.world_profile.capture_buffer_words(
                                        &self.gpu,
                                        cmd,
                                        format!("cs[5fe725d5302be56c] read#{ri}"),
                                        at,
                                        &src,
                                        off,
                                        size,
                                        stride,
                                        writable,
                                        buf.guest_address(),
                                    );
                                    captured += 1;
                                }
                            }
                        }
                        recording.sparks_follow = dispatch.lights_particles()
                            && ambient::sparks_go_on(cmds[index + 1..].iter().map(|&next| ambient::Next::of(next)));
                        let outcome = dispatch.record(
                            device, cmd, &mut recording, &mut initialized, current_frame, cached_images, cached_shared, None,
                        );
                        let Some(done) = crate::guest::skip_failed_import(outcome, "indirect dispatch arguments")? else {
                            continue;
                        };
                        if require_producer {
                            done.note_producers(&mut produced);
                        }
                        if let Some(writes) = &mut present_writes {
                            done.note_storage_writers(|image| {
                                writes.note(image, submission.batch, index, || dispatch.checkpoint_label());
                            });
                        }
                        if self.world_profile.is_capturing() {
                            done.note_read_images(|image| {
                                self.world_profile.capture_io(&self.gpu, cmd, image, "R", || dispatch.checkpoint_label());
                            });
                            done.note_storage_images(|image| {
                                self.world_profile.note_target(image, || dispatch.checkpoint_label());
                                self.world_profile.capture_hdr_write(&self.gpu, cmd, image, || dispatch.checkpoint_label());
                                self.world_profile.capture_io(&self.gpu, cmd, image, "W", || dispatch.checkpoint_label());
                            });
                        }
                        dispatch.trace_direct_writes(index);
                        let dispatch_writes = !precise_shader_barriers() || dispatch.may_write_shader_memory();
                        wrote_shader_memory = order_shader_writes && dispatch_writes;
                        wrote_from_compute = dispatch_writes;
                        native_done.push(done);
                        guest_writes.finish_native(writes, cmd, &mut recording);
                    }
                    Command::NativeDraw(first) => {
                        ran_native = true;
                        let mut draws = vec![first.as_ref()];
                        let mut draw_indices = vec![orig];
                        let precise_barriers = precise_shader_barriers();
                        let needs_storage_dependency = |draw: &graphics::native::NativeDraw| {
                            let uses = |slots: &descriptors::FastSet<u64>| {
                                draw.static_sync_handles().iter().any(|at| slots.contains(at))
                                    || draw.dynamic_sync_handles().touches(slots)
                            };
                            if precise_barriers && !draw.may_write_shader_memory() {
                                return !depth_uavs.is_empty() && uses(&depth_uavs);
                            }
                            (order_shader_writes && draw.has_root_uav())
                                || (!depth_uavs.is_empty() && uses(&depth_uavs))
                                || (!storage_images.is_empty() && uses(&storage_images))
                                || (!storage_buffers.is_empty() && if crate::copy_backing::enabled() {
                                    draw.copy_write_handles().touches(&storage_buffers)
                                } else {
                                    uses(&storage_buffers)
                                })
                        };
                        use graphics::native::pass_stats;
                        if needs_storage_dependency(first) {
                            pass_stats::split("storage_first");
                        } else {
                            let max_pass_indirect_staging = graphics::native::max_pass_staging();
                            let mut indirect_bytes = first.indirect_staging_bytes();
                            while let Some(&(next_idx, next_command)) = commands.peek() {
                                let Command::NativeDraw(next) = next_command else {
                                    pass_stats::split(match next_command {
                                        Command::PipelineSync(_) => "sync",
                                        Command::Write { .. } => "write",
                                        Command::WaitValue { .. } => "wait",
                                        Command::NativeDispatch(_) | Command::Dispatch(_) => "dispatch",
                                        Command::Clear { .. } | Command::ClearDepth { .. } => "clear",
                                        Command::Copy(_) | Command::CopyMemory { .. } | Command::ImageCopy(_)
                                        | Command::TextureTransfer(_) => "copy",
                                        _ => "other",
                                    });
                                    break;
                                };
                                let next_indirect = next.indirect_staging_bytes();
                                let split = first.pass_split(next).or_else(|| {
                                    if needs_storage_dependency(next) {
                                        Some("storage")
                                    } else if indirect_bytes.saturating_add(next_indirect) > max_pass_indirect_staging {
                                        Some("staging")
                                    } else {
                                        None
                                    }
                                });
                                if let Some(reason) = split {
                                    pass_stats::split(reason);
                                    break;
                                }
                                indirect_bytes = indirect_bytes.saturating_add(next_indirect);
                                draws.push(next.as_ref());
                                draw_indices.push(orig_index(next_idx));
                                commands.next();
                            }
                        }
                        pass_stats::pass(draws.len());
                        #[cfg(test)]
                        core_threads::trace::push(
                            self.submission_lane.0,
                            core_threads::RecordedOp::NativeDrawPass { draws: draws.len() },
                        );
                        let mut writes = BTreeSet::new();
                        for target in first.targets() {
                            guest_writes.prepare_attachment(
                                target, cmd, &mut recording, &mut initialized, &mut writes,
                            );
                        }
                        guest_writes.prepare_views(
                            draws.iter().flat_map(|draw| draw.static_sync_handles().iter())
                                .filter_map(|at| mirror_views.get(at).map(Arc::as_ref)),
                            cmd, &mut recording, &mut initialized, &mut writes,
                        );
                        if self.world_profile.is_capturing() {
                            let views = owner.views.lock().unwrap_or_else(|e| e.into_inner());
                            first.probe_hdr_writer(&self.gpu, cmd, &views, &mut self.world_profile);
                        }
                        let outcome = graphics::native::NativeDraw::record_pass(
                            cmd,
                            &mut recording,
                            &mut initialized,
                            current_frame,
                            &draws,
                            &draw_indices,
                            &mut mesh_indirect,
                            submission,
                            cached_images,
                            cached_shared,
                        );
                        let Some((pass_images, pass_mesh)) = crate::guest::skip_failed_import(outcome, "indirect draw arguments")? else {
                            skipped_import_draws.extend(draws.iter().map(|draw| std::ptr::from_ref(*draw)));
                            continue;
                        };
                        self.frame_native_draws = self.frame_native_draws.saturating_add(draws.len() as u32);
                        let has_mesh = !pass_mesh.is_empty();
                        if has_mesh {
                            self.frame_has_mesh = true;
                            self.frame_mesh_draws = self.frame_mesh_draws.saturating_add(pass_mesh.len() as u32);
                        }
                        if require_producer {
                            produced.extend(first.targets().map(|target| target.image().image));
                            pass_images.note_producers(&mut produced);
                        }
                        if let Some(writes) = &mut present_writes {
                            let last = draws.last().copied().unwrap_or(first.as_ref());
                            for target in first.color_targets() {
                                writes.note(target.image().image, submission.batch, index, || {
                                    format!("{} draws={} last={}", first.checkpoint_label(), draws.len(), last.shader_name())
                                });
                            }
                            pass_images.note_storage_writers(|image| {
                                writes.note(image, submission.batch, index, || {
                                    format!("{} storage draws={} last={}", first.checkpoint_label(), draws.len(), last.shader_name())
                                });
                            });
                        }
                        if self.world_profile.is_capturing() {
                            let last = draws.last().copied().unwrap_or(first.as_ref());
                            for target in first.color_targets() {
                                if let Some(img) = target.resource.image() {
                                    self.world_profile.note_target(&img, || {
                                        format!("{} draws={} last={}", first.checkpoint_label(), draws.len(), last.shader_name())
                                    });
                                    self.world_profile.capture_hdr_write(&self.gpu, cmd, &img, || {
                                        format!("{} draws={} last={}", first.checkpoint_label(), draws.len(), last.shader_name())
                                    });
                                    self.world_profile.capture_io(&self.gpu, cmd, &img, "W", || {
                                        format!("{} draws={} last={}", first.checkpoint_label(), draws.len(), last.shader_name())
                                    });
                                }
                            }
                            pass_images.note_read_images(|image| {
                                self.world_profile.capture_io(&self.gpu, cmd, image, "R", || {
                                    format!("{} draws={} last={}", first.checkpoint_label(), draws.len(), last.shader_name())
                                });
                            });
                            pass_images.note_storage_images(|image| {
                                self.world_profile.capture_io(&self.gpu, cmd, image, "W", || {
                                    format!("{} storage draws={} last={}", first.checkpoint_label(), draws.len(), last.shader_name())
                                });
                                self.world_profile.note_target(image, || {
                                    format!("{} storage draws={} last={}", first.checkpoint_label(), draws.len(), last.shader_name())
                                });
                                self.world_profile.capture_hdr_write(&self.gpu, cmd, image, || {
                                    format!("{} storage draws={} last={}", first.checkpoint_label(), draws.len(), last.shader_name())
                                });
                            });
                        }
                        if crate::wsi::frame_capture::active() && world_captures.len() < 4 {
                            let batch_id = crate::fault::submission_number();
                            for target in first.color_targets() {
                                let img = target.image();
                                // Skip square shadow/probe targets (e.g. 2048x2048) so Point 1
                                // captures the main widescreen world color target (e.g. 2560x1440).
                                if img.extent.width == img.extent.height || img.extent.width < 1280 {
                                    continue;
                                }
                                if let Some(pending) = crate::wsi::frame_capture::record_world_color_target(
                                    &self.gpu,
                                    cmd,
                                    current_frame,
                                    batch_id,
                                    img,
                                    has_mesh,
                                    first.shader_name(),
                                ) {
                                    world_captures.push(pending);
                                }
                            }
                        }
                        if order_shader_writes
                            && (strict_shader_barriers
                                || pass_images.has_written()
                                || draws.iter().any(|draw| draw.may_write_shader_memory()))
                        {
                            wrote_shader_memory = true;
                            wrote_from_graphics = true;
                            wrote_from_compute = has_mesh;
                        }
                        native_done.push(pipeline::RecordedNative::from_pass(pass_images, pass_mesh));
                        guest_writes.finish_native(writes, cmd, &mut recording);
                    }
                    Command::Draw(first) => {
                        let mut draws = vec![first.as_ref()];
                        while let Some((_, Command::Draw(next))) = commands.peek() {
                            if !first.shares_pass(next) {
                                break;
                            }
                            draws.push(next.as_ref());
                            commands.next();
                        }
                        drawn.extend(graphics::Draw::record_pass(
                            cmd,
                            &mut recording,
                            &mut initialized,
                            draws,
                        )?);
                    }
                    Command::Clear { target, value } => {
                        #[cfg(test)]
                        core_threads::trace::push(
                            self.submission_lane.0,
                            core_threads::RecordedOp::ClearColor,
                        );
                        let image = target.image();
                        let seen = !initialized.insert(image.image) || image.is_in_general();
                        target.clear_color(cmd, *value, seen);
                        if require_producer {
                            produced.insert(image.image);
                        }
                        if let Some(writes) = &mut present_writes {
                            writes.note(image.image, submission.batch, index, || format!("clear color={value:?}"));
                        }
                        if self.world_profile.is_capturing()
                            && let Some(img) = target.resource.image()
                        {
                            self.world_profile.note_target(&img, || format!("clear color={value:?}"));
                            self.world_profile.capture_hdr_write(&self.gpu, cmd, &img, || format!("clear color={value:?}"));
                        self.world_profile.capture_io(&self.gpu, cmd, &img, "W", || format!("clear color={value:?}"));
                        }
                        guest_writes.clear(cmd, target, &mut recording);
                    }
                    Command::ResolveQueries(query) => {
                        if title_memory::query_ranges() && query.cpu_address().is_none() {
                            let buffer = query.dst.buffer_slice_for(query.offset, query.bytes(), "query destination");
                            if let Some(buffer) = crate::guest::skip_failed_import(buffer, "ResolveQueryData")? {
                                gpu_queries.push((query, buffer));
                            }
                        }
                    }
                    Command::Write { value: Written::GpuTimestamp, .. } if title_times_taken < title_times => {
                        #[cfg(test)]
                        core_threads::trace::push(
                            self.submission_lane.0,
                            core_threads::RecordedOp::WriteTimestamp,
                        );
                        device.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS,
                            slot_timestamps, first_title_time() + title_times_taken);
                        title_times_taken += 1;
                    }
                    Command::Write { address, value: Written::Value(v), bytes, .. } => {
                        #[cfg(test)]
                        core_threads::trace::push(
                            self.submission_lane.0,
                            core_threads::RecordedOp::WriteValue { address: *address, value: *v, bytes: *bytes },
                        );
                        let _ = (address, v, bytes);
                    }
                    Command::Write { .. } => {}
                    Command::CopyMemory { dst, src, bytes, .. } => {
                        #[cfg(test)]
                        core_threads::trace::push(
                            self.submission_lane.0,
                            core_threads::RecordedOp::CopyMemory { dst: *dst, src: *src, bytes: *bytes },
                        );
                        let _ = (dst, src, bytes);
                    }
                    &Command::WaitValue { address, comparison, reference, wide } => {
                        #[cfg(test)]
                        core_threads::trace::push(
                            self.submission_lane.0,
                            core_threads::RecordedOp::WaitValue { address, comparison, reference, wide },
                        );
                        if Command::wait_met_gpu(address, comparison, reference, wide) {
                            continue;
                        }
                        let class = labels::wait_class(address, comparison, reference, wide);
                        let start = std::time::Instant::now();
                        let limit = scheduler::wait_give_up();
                        let mut warned = false;
                        while !Command::wait_met_gpu(address, comparison, reference, wide) {
                            let waited = start.elapsed();
                            if limit.is_some_and(|l| waited > l) {
                                static UNMET: std::sync::atomic::AtomicU64 =
                                    std::sync::atomic::AtomicU64::new(0);
                                let n = UNMET.fetch_add(1, Ordering::Relaxed) + 1;
                                if n <= 4 || n.is_power_of_two() {
                                    let cur = Command::wait_read(address, wide);
                                    eprintln!(
                                        "oldwolf memory wait unmet after {:.1} ms | n={n} address={address:#x} current={cur:#x} comparison={comparison} reference={reference}",
                                        waited.as_secs_f64() * 1000.0
                                    );
                                }
                                break;
                            }
                            if !warned && waited >= Duration::from_secs(5) {
                                warned = true;
                                let cur = Command::wait_read(address, wide);
                                eprintln!(
                                    "oldwolf memory wait pending after {:.1} ms | address={address:#x} current={cur:#x} comparison={comparison} reference={reference} wide={wide}",
                                    waited.as_secs_f64() * 1000.0
                                );
                            }
                            std::thread::sleep(std::time::Duration::from_micros(200));
                        }
                        let waited = start.elapsed();
                        if checkpoints::wait_diag_enabled() {
                            self.wait_diag.record("label_wait", waited);
                            self.wait_diag.record(class, waited);
                        }
                        if waited >= std::time::Duration::from_micros(100) {
                            scheduler::record_wait_stall(waited);
                        }
                    }
                }
                if order_shader_writes
                    && wrote_shader_memory
                    && !(precise_shader_barriers()
                        && next_gpu_command_covers_shader_writes(
                            cmds,
                            commands.peek().map(|&(i, _)| i),
                            wrote_from_compute,
                            wrote_from_graphics,
                            strict_shader_barriers,
                        ))
                {
                    let writes = if strict_shader_barriers {
                        [vk::MemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::ALL_GRAPHICS)
                            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::MEMORY_WRITE)
                            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)]
                    } else {
                        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
                        let mut src_stage = S::empty();
                        if wrote_from_compute {
                            src_stage |= S::COMPUTE_SHADER;
                        }
                        if wrote_from_graphics {
                            src_stage |= S::ALL_GRAPHICS;
                        }
                        [vk::MemoryBarrier2::default()
                            .src_stage_mask(src_stage)
                            .src_access_mask(crate::gpu::SHADER_WRITES)
                            .dst_stage_mask(S::COMPUTE_SHADER | S::ALL_GRAPHICS | S::DRAW_INDIRECT | S::COPY)
                            .dst_access_mask(
                                A::SHADER_READ
                                    | A::SHADER_STORAGE_WRITE
                                    | A::INDIRECT_COMMAND_READ
                                    | A::VERTEX_ATTRIBUTE_READ
                                    | A::INDEX_READ
                                    | A::UNIFORM_READ
                                    | A::TRANSFER_READ
                                    | A::TRANSFER_WRITE,
                            )]
                    };
                    device.cmd_pipeline_barrier2(
                        cmd, &vk::DependencyInfo::default().memory_barriers(&writes),
                    );
                }
                let marks_root = matches!(command, Command::NativeDispatch(dispatch) if dispatch.uses_in_place());
                let marked = trace.mark(device, cmd, batch_queries, || {
                    checkpoints::command_label(index, command)
                });
                if marks_root && marked {
                    trace.note_root_dispatch();
                }
            }
            recording.copies.clear_command();
            guest_writes.record_exports(owner, cmd, &mut recording, &initialized);
            let want_usage_readback = !async_submit_ring()
                || self.world_streak < 2
                || self.usage_readback_frame != current_frame;
            let copied_usage = if ran_native
                && want_usage_readback
                && crate::image::lazy_textures_on()
                && let Some((ref usage_gpu, ref usage_readback, usage_bytes)) = usage
            {
                use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
                let pre = [vk::BufferMemoryBarrier2::default()
                    .src_stage_mask(S::ALL_COMMANDS)
                    .src_access_mask(crate::gpu::SHADER_WRITES)
                    .dst_stage_mask(S::COPY)
                    .dst_access_mask(A::TRANSFER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(usage_gpu.handle)
                    .offset(0)
                    .size(usage_bytes)];
                device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().buffer_memory_barriers(&pre));
                device.cmd_copy_buffer(
                    cmd,
                    usage_gpu.handle,
                    usage_readback.handle,
                    &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: usage_bytes }],
                );
                let mid = [
                    vk::BufferMemoryBarrier2::default()
                        .src_stage_mask(S::COPY)
                        .src_access_mask(A::TRANSFER_READ)
                        .dst_stage_mask(S::CLEAR)
                        .dst_access_mask(A::TRANSFER_WRITE)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(usage_gpu.handle)
                        .offset(0)
                        .size(usage_bytes),
                    vk::BufferMemoryBarrier2::default()
                        .src_stage_mask(S::COPY)
                        .src_access_mask(A::TRANSFER_WRITE)
                        .dst_stage_mask(S::HOST)
                        .dst_access_mask(A::HOST_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(usage_readback.handle)
                        .offset(0)
                        .size(usage_bytes),
                ];
                device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().buffer_memory_barriers(&mid));
                device.cmd_fill_buffer(cmd, usage_gpu.handle, 0, usage_bytes, 0);
                true
            } else {
                false
            };
            let direct_writes = recording.copies.in_place_writes();
            if gpu_host_visibility() || recording.copies.has_in_place_writes() {
                let host_visibility = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                    .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                device.cmd_pipeline_barrier2(
                    cmd, &vk::DependencyInfo::default().memory_barriers(&host_visibility),
                );
            }
            device.cmd_write_timestamp2(
                cmd,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                batch_queries,
                1,
            );
            for (query, buffer) in &gpu_queries {
                query.record_gpu(&mut recording, device, cmd, batch_queries, 1, buffer)?;
            }
            device.end_command_buffer(cmd).context("vkEndCommandBuffer (title queue)")?;
            self.totals.record += record.elapsed();
            let detile_scratch = recording.detile_scratch.take();
            let copy_scratch = std::mem::take(&mut recording.copy_scratch);
            let waiting = std::time::Instant::now();
            // Copy commands add their buffers while recording: take it here.
            let mut written_ranges = if crate::copy_backing::precise_copy_drain() {
                recording.copies.written_ranges()
            } else {
                Default::default()
            };
            // One read per submit: drain only skips batches marked `tracked`.
            let track_own = same_copy_no_drain() && crate::copy_backing::precise_copy_drain();
            let any_tracked = self.in_flight_order.iter()
                .any(|&idx| self.slots[idx].in_flight.as_ref().is_some_and(|inf| inf.tracked));
            let copy_writers = if (track_own || any_tracked) && crate::copy_backing::precise_copy_drain() {
                // A batch not waited for in drain_conflicting_copy_writers must
                // not get guest bytes uploaded over its unpublished writes.
                let last = self.in_flight_order.iter().rposition(|&idx| {
                    self.slots[idx].in_flight.as_ref()
                        .is_some_and(|inf| inf.tracked && recording.copies.uploads_into(&inf.gpu_written.writes))
                });
                if let Some(pos) = last {
                    checkpoints::note_ring_event("drain_touch");
                    let started = Instant::now();
                    for _ in 0..=pos {
                        self.retire_oldest(owner, mappings.is_some(), "drain_touch")?;
                    }
                    if checkpoints::wait_diag_enabled() {
                        self.wait_diag.record("drain_touch.upload_guard", started.elapsed());
                    }
                }
                if track_own { recording.copies.writes_by_copy() } else { Default::default() }
            } else {
                Default::default()
            };
            let mut copy_batch = if let Some([before, after]) = slot_copy_commands
                && (!crate::copy_backing::write_watch::enabled() || !recording.copies.is_empty())
            {
                let prepared = std::mem::take(&mut recording.copies).prepare(&self.gpu, before, after, &mut self.copy_staging, self.copy_delta.as_mut(), cmds.len() == 1)
                    .map_err(|error| if crate::copy_backing::is_submission_boundary(&error) {
                        error
                    } else {
                        crate::guest::copy_error(error)
                    })?;
                Some((before, after, prepared))
            } else { None };
            let handles = copy_batch.as_ref().map(|(before, after, prepared)| {
                if crate::copy_backing::write_watch::enabled() {
                    prepared.commands(*before, cmd, *after)
                } else {
                    ([*before, cmd, *after], 0..3)
                }
            });
            let commands = handles.as_ref().map_or(std::slice::from_ref(&cmd), |(list, used)| &list[used.clone()]);
            let buffers: Vec<_> = commands.iter().map(|&command_buffer|
                vk::CommandBufferSubmitInfo::default().command_buffer(command_buffer)).collect();
            // Descriptor API mutations are frozen from recording onward.
            // Also exclude sampler publication by pipeline workers while the set is pending.
            let mut descriptor_fence = crate::fault::strict_lifetime()
                .then(|| owner.views.lock().unwrap_or_else(|e| e.into_inner()));
            if let Some(views) = &mut descriptor_fence { views.flush(); }
            let submitting_at = Instant::now();
            let submission = crate::copy_backing::submit(&self.gpu, &buffers, slot_fence);
            let submitted_at = Instant::now();
            if submission == Err(vk::Result::ERROR_DEVICE_LOST) {
                self.gpu.faults.report("vkQueueSubmit2", |out| {
                    let _ = writeln!(out, "title frame={current_frame} commands={}", cmds.len());
                    if let Some((batch, ref checkpoint)) = self.last_pending_checkpoint {
                        let _ = writeln!(out, "preceding pending fence checkpoint batch={batch}");
                        let _ = out.write_all(checkpoint);
                    }
                    trace.write_report(out, device, slot_timestamps, self.last_batch_start, current_frame, cmds.len());
                });
            }
            submission.with_context(|| {
                if submission != Err(vk::Result::ERROR_DEVICE_LOST) {
                    self.gpu.report_memory("vkQueueSubmit2 (title queue)");
                }
                format!("vkQueueSubmit2 (title queue, {} commands)", cmds.len())
            }).map_err(|error| {
                if crate::copy_backing::enabled() && error.chain().any(|e| matches!(
                    e.downcast_ref::<vk::Result>(),
                    Some(&vk::Result::ERROR_OUT_OF_HOST_MEMORY | &vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
                )) {
                    crate::guest::copy_error(error)
                } else {
                    error
                }
            })?;
            descriptor_copies.submitted = true;
            let has_descriptor_copies = if slot_record_snapshot() {
                self.native.lock().unwrap_or_else(|e| e.into_inner()).shared_copy
            } else {
                !descriptor_copies.regions.is_empty()
            };
            drop(descriptor_copies);
            if copied_usage {
                self.usage_readback_frame = current_frame;
            }
            let has_resolve_queries = cmds.iter().any(|c| matches!(c, Command::ResolveQueries(_)));
            let sync_required = !async_submit_ring()
                || self.world_streak < 2
                || self.world_profile.is_capturing()
                || crate::wsi::frame_capture::active()
                || copied_usage
                || !copy_uploads.is_empty()
                || !dynamic_uploads.is_empty()
                || guest_writes.has_work() && !async_guest_writes()
                || !drawn.is_empty()
                || !world_captures.is_empty()
                || !gpu_queries.is_empty()
                || has_resolve_queries;
            if !sync_required {
                checkpoints::note_ring_event("async");
                if checkpoints::wait_diag_enabled() {
                    self.wait_diag.note_async_submit();
                }
                static ASYNC_LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !ASYNC_LOGGED.swap(true, Ordering::Relaxed) {
                    eprintln!(
                        "oldwolf async submit ring active | frame={current_frame} slots={} world_streak={}",
                        self.slots.len(),
                        self.world_streak,
                    );
                }
                drop(descriptor_fence);
                self.texture_exports = std::mem::take(&mut guest_writes.exports);
                self.mesh_indirect = mesh_indirect;
                for &command in cmds {
                    if skipped_import_commands.contains(&std::ptr::from_ref(command)) {
                        continue;
                    }
                    match command {
                        Command::ClearDepth { target, .. } | Command::Clear { target, .. } => {
                            target.image().initialize();
                            target.resource.mark_guest_gpu_written();
                        }
                        Command::TextureTransfer(transfer) => {
                            if transfer.upload {
                                transfer.image.mark_guest_gpu_written();
                            }
                            if let Some(image) = transfer.image.image() {
                                if transfer.upload {
                                    image.initialize();
                                } else if initialized.contains(&image.image) {
                                    image.mark_general();
                                }
                            }
                        }
                        Command::ImageCopy(copy) => {
                            copy.dst.mark_guest_gpu_written();
                            if let Some(image) = copy.src.image() {
                                image.mark_general();
                            }
                            if let Some(image) = copy.dst.image() {
                                image.initialize();
                            }
                        }
                        Command::NativeDraw(draw) => {
                            if skipped_import_draws.contains(&std::ptr::from_ref(draw.as_ref())) {
                                continue;
                            }
                            for t in draw.targets() {
                                t.image().initialize();
                                t.resource.mark_guest_gpu_written();
                            }
                        }
                        _ => {}
                    }
                }
                if crate::copy_backing::enabled() && self.present_samples < 8
                    && self.present_producers.len() < 4096
                {
                    let batch = crate::fault::submission_number();
                    self.present_producers.extend(produced.into_iter().map(|image| (image, batch)));
                }
                if let Some(writes) = present_writes {
                    for (image, history) in writes.0 {
                        for write in history {
                            self.present_writes.note(image, write.batch, write.command, || write.operation);
                        }
                    }
                }
                let seq = self.next_submit_seq;
                self.next_submit_seq = self.next_submit_seq.wrapping_add(1).max(1);
                let mut cpu_ops = Vec::new();
                let mut has_non_label_cpu_ops = false;
                let mut draws_n = 0usize;
                let mut dispatches_n = 0usize;
                let mut first_shader: Option<String> = None;
                let mut last_shader: Option<String> = None;
                for (i, &command) in cmds.iter().enumerate() {
                    match *command {
                        Command::Write { address, value, bytes, lease } => {
                            let is_label = command.label_signal();
                            if is_label {
                                if let Written::Value(v) = value {
                                    labels::note_inflight(address, v, seq);
                                }
                            } else {
                                has_non_label_cpu_ops = true;
                            }
                            cpu_ops.push(DeferredCpuOp::Write { address, value, bytes, lease, is_label });
                        }
                        Command::CopyMemory { dst, src, bytes, leases } => {
                            has_non_label_cpu_ops = true;
                            cpu_ops.push(DeferredCpuOp::CopyMemory { dst, src, bytes, leases });
                        }
                        Command::NativeDraw(_) => {
                            draws_n += 1;
                            if first_shader.is_none() {
                                first_shader = Some(checkpoints::command_label(i, command));
                            }
                            last_shader = Some(checkpoints::command_label(i, command));
                        }
                        Command::NativeDispatch(_) => {
                            dispatches_n += 1;
                            if first_shader.is_none() {
                                first_shader = Some(checkpoints::command_label(i, command));
                            }
                            last_shader = Some(checkpoints::command_label(i, command));
                        }
                        _ => {}
                    }
                }
                let prepare_elapsed = submitting_at.saturating_duration_since(waiting);
                self.totals.prepare += prepare_elapsed;
                self.totals.submit_wait += submitted_at.saturating_duration_since(waiting);
                let mut bypass_writes = crate::copy_backing::WrittenRanges::default();
                if track_own {
                    bypass_writes.add(guest_writes.published());
                }
                written_ranges.add(guest_writes.published());
                let has_copy_writes = copy_batch.as_ref().is_some_and(|(_, _, p)| p.has_gpu_writes());
                let cpu_ranges = if precise_cpu_drain() {
                    CpuRanges::from_ops(&cpu_ops, crate::copy_backing::enabled())
                } else {
                    CpuRanges::default()
                };
                self.slots[slot_idx].in_flight = Some(InFlightSubmission {
                    seq,
                    batch_number: crate::fault::submission_number(),
                    frame: current_frame,
                    cut,
                    cmd_count: cmds.len(),
                    submitting_at,
                    submitted_at,
                    prepare_elapsed,
                    has_copy_writes,
                    written_copy_ids,
                    title_times,
                    gpu_written: CpuRanges {
                        writes: written_ranges.va,
                        phys_writes: written_ranges.physical,
                        ..CpuRanges::default()
                    },
                    copy_writers,
                    bypass_writes,
                    tracked: track_own,
                    has_non_label_cpu_ops,
                    has_descriptor_copies,
                    cpu_ranges,
                    batch_queries,
                    trace,
                    copy_batch,
                    direct_writes,
                    guest_writes,
                    copy_uploads,
                    dynamic_uploads,
                    dispatched,
                    native_done,
                    resolved_buffers,
                    copy_scratch,
                    detile_scratch,
                    retired_views,
                    cpu_ops,
                    pending_signals: Vec::new(),
                    keep_lists: lists.to_vec(),
                    slow_summary: (draws_n, dispatches_n, first_shader, last_shader),
                    marker_range: (marker_from, draw_markers::next_seq()),
                });
                self.in_flight_order.push_back(slot_idx);
                scheduler::note_pending(owner);
                return Ok(());
            }
            let (sync_why, sync_wait_cause) = if !async_submit_ring() {
                ("sync_off", "sync:sync_off")
            } else if self.world_streak < 2 {
                ("sync_streak", "sync:sync_streak")
            } else if self.world_profile.is_capturing() {
                ("sync_prof", "sync:sync_prof")
            } else if copied_usage {
                ("sync_usage", "sync:sync_usage")
            } else if !copy_uploads.is_empty() {
                ("sync_copy_up", "sync:sync_copy_up")
            } else if !dynamic_uploads.is_empty() {
                ("sync_dyn_up", "sync:sync_dyn_up")
            } else if guest_writes.has_work() {
                ("sync_guest", "sync:sync_guest")
            } else if !drawn.is_empty() {
                ("sync_drawn", "sync:sync_drawn")
            } else if !gpu_queries.is_empty() || has_resolve_queries {
                ("sync_query", "sync:sync_query")
            } else {
                ("sync_other", "sync:sync_other")
            };
            checkpoints::note_ring_event(sync_why);
            if checkpoints::wait_diag_enabled() {
                self.wait_diag.note_sync_submit();
            }
            self.detile_scratch = detile_scratch;
            for scratch in copy_scratch {
                if self.copy_scratch.len() < 4 {
                    self.copy_scratch.push(scratch);
                }
            }
            let release_locks = release_locks_on_wait();
            if release_locks {
                drop(descriptor_fence.take());
                drop(descriptor_gate.take());
                if !release_keeps_mappings() {
                    drop(mappings.take());
                }
            }
            let sync_wait_start = checkpoints::wait_diag_enabled().then(Instant::now);
            let fence_result = {
                let _watchdog = crate::title::watchdog::Wait::fence();
                let mut timeouts = 0u64;
                loop {
                    let result = crate::title::window_wait::vulkan_fence(device, slot_fence);
                    if result != Err(vk::Result::TIMEOUT) || !crate::title::window_wait::keep_pending_fences() {
                        break result;
                    }
                    timeouts += 1;
                    if timeouts == 1 || timeouts.is_multiple_of(6) {
                        eprintln!("oldwolf pending title submission | frame={current_frame} elapsed_s={} fence={:?} wait_semaphores=[] signal_semaphores=[] command_buffers={commands:?}", timeouts * 5, slot_fence);
                        trace.report(device, slot_timestamps, self.last_batch_start, current_frame, cmds.len());
                        draw_markers::report(&format!("pending frame={current_frame}"));
                        self.last_pending_checkpoint = Some((crate::fault::submission_number(), trace.last_report()));
                        self.scheduler.accept_ingress(owner);
                        for (index, command) in cmds.iter().enumerate() {
                            scheduler::dump_memory_op("active submission", index, command);
                        }
                        self.scheduler.dump_pending();
                        crate::fence::dump_pending();
                    }
                }
            };
            let sync_wait_elapsed = sync_wait_start.map(|t| t.elapsed());
            drop(descriptor_fence);
            drop(retired_views);
            if let Err(error) = fence_result {
                if error == vk::Result::ERROR_DEVICE_LOST {
                    self.gpu.faults.report("vkWaitForFences(title)", |out| {
                        let _ = writeln!(out, "title frame={current_frame} commands={}", cmds.len());
                        trace.write_report(out, device, slot_timestamps, self.last_batch_start, current_frame, cmds.len());
                    });
                }
                if let Some((i, shader_work)) = cmds.iter().enumerate().rev().find(|(_, command)|
                    matches!(command, Command::NativeDraw(_) | Command::NativeDispatch(_)))
                {
                    eprintln!("oldwolf last queued shader | {}", checkpoints::command_label(i, shader_work));
                }
                eprintln!("oldwolf queue wait failed with pending objects | {error:?}");
                if error == vk::Result::TIMEOUT {
                    indirect_guard::flush_logs(owner, current_frame, true);
                    trace.report(device, slot_timestamps, self.last_batch_start, current_frame, cmds.len());
                }
                binding_validate::write_summary(true);
                std::process::exit(3);
            }
            let retiring_at = Instant::now();
            if let Some(elapsed) = sync_wait_elapsed {
                self.wait_diag.record(sync_wait_cause, elapsed);
            }
            self.totals.prepare += submitting_at.saturating_duration_since(waiting);
            self.totals.fence += retiring_at.saturating_duration_since(submitting_at);
            indirect_guard::flush_logs(owner, current_frame, false);
            let gather_start = Instant::now();
            let slot_delta_command = self.slots[slot_idx].delta_command;
            if let (Some((_, _, copied)), Some(runtime)) = (&mut copy_batch, &mut self.copy_delta) {
                let bounded = crate::image_memory::scratch_budget();
                let queries = crate::copy_backing::delta::timed_gather()
                    .then(|| (slot_timestamps, checkpoints::query_count()));
                let reset_pool = || {
                    let mut recover: Option<crate::copy_backing::MemoryRecover> = None;
                    loop {
                        match device.reset_command_pool(slot_pool, vk::CommandPoolResetFlags::empty()) {
                            Ok(()) => {
                                if let Some(r) = recover.take() {
                                    r.log(None);
                                }
                                break Ok(true);
                            }
                            Err(error) if bounded && crate::image_memory::allocation_pressure(error) => {
                                let r = recover.get_or_insert_with(|| crate::copy_backing::MemoryRecover::new(false));
                                if !crate::copy_backing::wait_for_memory_recover(
                                    &self.gpu,
                                    &error.into(),
                                    r,
                                    "copy_delta_reset_pool",
                                ) {
                                    break Ok(false);
                                }
                            }
                            Err(error) => break Err(error),
                        }
                    }
                };
                let mut delta_fence_waits = Vec::new();
                let gather_result = (|| -> Result<()> {
                    let mut gather_recover: Option<crate::copy_backing::MemoryRecover> = None;
                    loop {
                        match copied.gather(&self.gpu, slot_delta_command, runtime, queries) {
                            Ok(false) => {
                                if let Some(r) = gather_recover.take() {
                                    r.log(None);
                                }
                                return Ok(());
                            }
                            Ok(true) => {
                                if let Some(r) = gather_recover.take() {
                                    r.log(None);
                                }
                            }
                            Err(error) if bounded && crate::copy_backing::allocation_error(&error) => {
                                let r = gather_recover.get_or_insert_with(|| crate::copy_backing::MemoryRecover::new(false));
                                if !crate::copy_backing::wait_for_memory_recover(
                                    &self.gpu,
                                    &error,
                                    r,
                                    "copy_delta_gather",
                                ) {
                                    return Ok(());
                                }
                                if !reset_pool()? {
                                    return Ok(());
                                }
                                continue;
                            }
                            Err(error) => return Err(error),
                        }
                        let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(slot_delta_command)];
                        device.reset_fences(&[slot_fence])?;
                        let mut submit_recover: Option<crate::copy_backing::MemoryRecover> = None;
                        let mut submitted = true;
                        loop {
                            match crate::copy_backing::submit(&self.gpu, &commands, slot_fence) {
                                Ok(()) => {
                                    if let Some(r) = submit_recover.take() {
                                        r.log(None);
                                    }
                                    break;
                                }
                                Err(error) if bounded && crate::image_memory::allocation_pressure(error) => {
                                    let r = submit_recover.get_or_insert_with(|| crate::copy_backing::MemoryRecover::new(false));
                                    if !crate::copy_backing::wait_for_memory_recover(
                                        &self.gpu,
                                        &error.into(),
                                        r,
                                        "copy_delta_submit",
                                    ) {
                                        submitted = false;
                                        break;
                                    }
                                }
                                Err(error) => return Err(error.into()),
                            }
                        }
                        if !submitted {
                            return Ok(());
                        }
                        {
                            let _watchdog = crate::title::watchdog::Wait::fence();
                            let t0 = checkpoints::wait_diag_enabled().then(Instant::now);
                            loop {
                                let result = crate::title::window_wait::vulkan_fence(device, slot_fence);
                                if result != Err(vk::Result::TIMEOUT) || !crate::title::window_wait::keep_pending_fences() {
                                    result?;
                                    break;
                                }
                            }
                            if let Some(t0) = t0 {
                                delta_fence_waits.push(t0.elapsed());
                            }
                        }
                        if !bounded {
                            return Ok(());
                        }
                        if let Some(queries) = queries {
                            self.totals.gather_gpu += runtime.finish_gather_timing(queries)?;
                        }
                        let _publish_mappings = (release_locks && want_mappings && mappings.is_none())
                            .then(victory_hle::oldwolf_graphics::lock_title_memory);
                        copied.publish_gather();
                        drop(_publish_mappings);
                        if !reset_pool()? {
                            return Ok(());
                        }
                    }
                })();
                for elapsed in delta_fence_waits {
                    self.wait_diag.record("other_fence", elapsed);
                }
                if let Err(error) = gather_result {
                    if crate::guest::is_device_lost(&error) {
                        self.gpu.faults.report("copy delta gather", |out| {
                            let _ = writeln!(out, "title frame={current_frame} commands={}", cmds.len());
                            let (regions, bytes) = runtime.last_gather();
                            let _ = writeln!(out, "delta gather regions={regions} bytes={bytes}");
                            trace.write_report(out, device, slot_timestamps, self.last_batch_start, current_frame, cmds.len());
                        });
                    }
                    // Main GPU work already ran. Its readback may not be replayed
                    // through the scheduler's unsubmitted-command recovery.
                    eprintln!("oldwolf copy delta gather failed | {error:#}");
                    std::process::exit(3);
                }
            }
            self.totals.gather += gather_start.elapsed();
            let publish_start = Instant::now();
            if release_locks && want_mappings && mappings.is_none() {
                mappings = Some(victory_hle::oldwolf_graphics::lock_title_memory());
            }
            if let Some((_, _, copied)) = copy_batch {
                copied.complete(&mut self.copy_staging);
            }
            for (address, bytes) in direct_writes {
                if crate::guest::root_host::direct_xmem() || crate::guest::direct_arena_enabled() {
                    crate::guest::direct_write_observed(address, bytes);
                } else {
                    crate::fence::memory_written(address as usize, bytes as usize);
                }
            }
            guest_writes.complete();
            crate::wsi::frame_capture::finish_world_batch(world_captures);
            self.texture_exports = std::mem::take(&mut guest_writes.exports);
            self.mesh_indirect = mesh_indirect;
            let mut stamps = [0u64; 2];
            device.get_query_pool_results(
                batch_queries,
                0,
                &mut stamps,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )?;
            self.last_batch_start = Some(stamps[0]);
            let mask = u64::MAX >> (64 - self.gpu.timestamp_bits);
            let times = read_title_times(device, slot_timestamps, title_times, mask)?;
            // Older batches already finished (one queue); their writes go first.
            while fifo_cpu_ops() && self.has_inflight() {
                self.retire_oldest(owner, mappings.is_some(), "publish_order")?;
            }
            Self::publish_cpu_commands(cmds, stamps[1] & mask, &times)?;
            if release_locks {
                drop(mappings.take());
            }
            let fence_ms = retiring_at.saturating_duration_since(submitting_at).as_secs_f64() * 1000.0;
            let gpu_ms = ((stamps[1].wrapping_sub(stamps[0])) & mask) as f64
                * f64::from(self.gpu.timestamp_period)
                / 1_000_000.0;
            static SLOW_SUBMIT_MS: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
            let slow_threshold = *SLOW_SUBMIT_MS.get_or_init(|| {
                std::env::var("OLDWOLF_SLOW_SUBMIT_MS")
                    .ok()
                    .and_then(|v| v.trim().parse::<f64>().ok())
                    .filter(|v| v.is_finite() && *v >= 0.0)
                    .unwrap_or(1000.0)
            });
            if slow_threshold > 0.0 && (fence_ms >= slow_threshold || gpu_ms >= slow_threshold) {
                let batch = crate::fault::submission_number();
                let mut draws = 0usize;
                let mut dispatches = 0usize;
                let mut first_shader: Option<String> = None;
                let mut last_shader: Option<String> = None;
                for (i, command) in cmds.iter().enumerate() {
                    match command {
                        Command::NativeDraw(_) => {
                            draws += 1;
                            if first_shader.is_none() {
                                first_shader = Some(checkpoints::command_label(i, command));
                            }
                            last_shader = Some(checkpoints::command_label(i, command));
                        }
                        Command::NativeDispatch(_) => {
                            dispatches += 1;
                            if first_shader.is_none() {
                                first_shader = Some(checkpoints::command_label(i, command));
                            }
                            last_shader = Some(checkpoints::command_label(i, command));
                        }
                        _ => {}
                    }
                }
                let first = first_shader.as_deref().unwrap_or("none");
                let last = last_shader.as_deref().unwrap_or("none");
                crate::hud::note_alert(
                    "SLOW SUBMIT",
                    current_frame,
                    format!("{fence_ms:.0}MS (GPU {gpu_ms:.0}MS)"),
                );
                eprintln!(
                    "oldwolf slow submit | frame={current_frame} batch={batch} fence_ms={fence_ms:.1} gpu_ms={gpu_ms:.1} cmds={} draws={draws} dispatches={dispatches} cut={cut} first=[{first}] last=[{last}]",
                    cmds.len(),
                );
                draw_markers::dump_range(&format!("slow batch={batch}"), marker_from, draw_markers::next_seq());
            }
            trace.completed_timing(
                &self.gpu, batch_queries, stamps, submitting_at - waiting,
                submitted_at - submitting_at, retiring_at - submitted_at, retiring_at.elapsed(),
            );
            trace.collect_world_profile(&self.gpu, batch_queries, stamps, &mut self.world_profile);
            if crate::fault::strict_lifetime() && !self.has_inflight() {
                let retired = std::mem::take(&mut self.native.lock().unwrap_or_else(|e| e.into_inner()).retired);
                drop(retired);
            }
            let _ = self.poll_retired_inner(owner, mappings.is_some())?;
            crate::guest::advance_fence_retire();
            for (texture, upload) in &copy_uploads {
                texture.complete(upload);
                if let Some(image) = texture.resident_image() {
                    image.initialize();
                }
            }
            self.totals.publish += publish_start.elapsed();
            for &command in cmds {
                if skipped_import_commands.contains(&std::ptr::from_ref(command)) {
                    continue;
                }
                match command {
                    Command::ClearDepth { target, .. } | Command::Clear { target, .. } => {
                        target.image().initialize();
                        target.resource.mark_guest_gpu_written();
                    }
                    Command::TextureTransfer(transfer) => {
                        if transfer.upload {
                            transfer.image.mark_guest_gpu_written();
                        }
                        if let Some(image) = transfer.image.image() {
                            if transfer.upload {
                                image.initialize();
                            } else if initialized.contains(&image.image) {
                                image.mark_general();
                            }
                        }
                    }
                    Command::ImageCopy(copy) => {
                        copy.dst.mark_guest_gpu_written();
                        if let Some(image) = copy.src.image() {
                            image.mark_general();
                        }
                        if let Some(image) = copy.dst.image() {
                            image.initialize();
                        }
                    }
                    Command::NativeDraw(draw) => {
                        if skipped_import_draws.contains(&std::ptr::from_ref(draw.as_ref())) {
                            continue;
                        }
                        for t in draw.targets() {
                            t.image().initialize();
                            t.resource.mark_guest_gpu_written();
                        }
                    }
                    Command::Draw(draw) => {
                        draw.target().mark_guest_gpu_written();
                        draw.target()
                            .image()
                            .expect("validated render target")
                            .initialize();
                        if let Some(target) = draw.depth_target() {
                            target.mark_guest_gpu_written();
                            if let Some(image) = target.image() {
                                image.initialize();
                            }
                        }
                    }
                    _ => {}
                }
            }
            for (view, upload) in &dynamic_uploads {
                if let Some(tex) = &view.placed {
                    tex.complete(upload);
                }
                if let Some(img) = view.resident_image() {
                    img.initialize();
                }
            }
            for binding in &dispatched {
                binding.complete();
            }
            for done in &native_done {
                done.complete();
            }
            for draw in &drawn {
                draw.complete();
            }
            // Step D: scan the 171 KiB GPU usage bitset (~10 us) to touch hot
            // resident textures and enqueue newly-referenced lazy textures.
            if copied_usage
                && let Some((_, ref usage_readback, usage_bytes)) = usage
                && let Some(ptr) = usage_readback.mapping()
            {
                let words = std::slice::from_raw_parts(
                    ptr.as_ptr().cast::<u64>(),
                    (usage_bytes / 8) as usize,
                );
                let mut touched: Vec<u32> = Vec::new();
                for (wi, &word) in words.iter().enumerate() {
                    let mut bits = word;
                    while bits != 0 {
                        let bit = bits.trailing_zeros();
                        bits &= bits - 1;
                        touched.push((wi as u32) * 64 + bit);
                    }
                }
                if !touched.is_empty() {
                    let _usage_gate = release_locks.then(|| owner.descriptor_mutation());
                    let mut views = owner.views.lock().unwrap_or_else(|e| e.into_inner());
                    let mut synced = false;
                    for g in touched {
                        let mut view = views.bindless.as_ref().and_then(|b| b.image_at(g));
                        if view.is_none()
                            && let Some(at) = views.bindless.as_ref().and_then(|b| b.handle_of(g))
                        {
                            views.sync(owner, at);
                            synced = true;
                            view = views.bindless.as_ref().and_then(|b| b.image_at(g));
                        }
                        if let Some(view) = view
                            && let Some(tex) = &view.placed
                        {
                            tex.touch(current_frame);
                            if (!view.is_resident() || tex.needs_upload() || tex.needs_alias_rebind()) && tex.try_mark_queued() {
                                self.materialize_queue.push_back(view);
                            }
                        }
                    }
                    if synced {
                        views.flush();
                    }
                }
            }
            if crate::copy_backing::enabled() && self.present_samples < 8
                && self.present_producers.len() < 4096
            {
                let batch = crate::fault::submission_number();
                self.present_producers.extend(produced.into_iter().map(|image| (image, batch)));
            }
            if let Some(writes) = present_writes {
                for (image, history) in writes.0 {
                    for write in history {
                        self.present_writes.note(image, write.batch, write.command, || write.operation);
                    }
                }
            }
            self.totals.submit_wait += waiting.elapsed();
            let ticks = stamps[1].wrapping_sub(stamps[0]) & mask;
            self.totals.gpu += std::time::Duration::from_secs_f64(
                ticks as f64 * f64::from(self.gpu.timestamp_period) * 1e-9,
            );
            self.totals.batches += 1;
        }
        Ok(())
    }
    /// The caller holds the title mapping lock and any preceding GPU work
    /// on this lane has completed.
    unsafe fn publish_cpu_commands(cmds: &[&Command], timestamp: u64, times: &[u64]) -> Result<()> {
        let mut times = times.iter().copied();
        let trace_labels = labels::trace_lifecycle();
        unsafe {
            for (index, &command) in cmds.iter().enumerate() {
                let _origin = crate::memory_trace::operation(|| checkpoints::command_label(index, command));
                if let Command::CopyMemory { dst, src, bytes, leases } = *command {
                    let ok = if title_memory::cpu_ranges() {
                        title_memory::authorize_cpu("CopyMemoryToMemoryX", dst, bytes as u64, Some(leases[0]), true) &&
                            title_memory::authorize_cpu("CopyMemoryToMemoryX source", src, bytes as u64, Some(leases[1]), false)
                    } else {
                        committed(src, bytes) && committed(dst, bytes)
                    };
                    if ok {
                        // SAFETY: both ranges are committed title memory.
                        if src != dst && title_memory::alias_copy() && crate::guest::physical_copy_overlap(src, dst, bytes as u64) {
                            let mut temporary = Vec::<u8>::new();
                            if temporary.try_reserve_exact(bytes).is_err() {
                                title_memory::refused("CopyMemoryToMemoryX", dst, bytes as u64, "could not stage overlapping XMem aliases");
                                continue;
                            }
                            ptr::copy_nonoverlapping(src as *const u8, temporary.as_mut_ptr(), bytes);
                            ptr::copy_nonoverlapping(temporary.as_ptr(), dst as *mut u8, bytes);
                        } else {
                            ptr::copy(src as *const u8, dst as *mut u8, bytes);
                        }
                        note_wait_write(dst, bytes as u64, "CopyMemoryToMemoryX");
                        crate::guest::host_write_observed(dst as usize, bytes);
                    }
                    // Bring-up: where memory copies go (the UI glyph cache).
                    static COPIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    let n = COPIES.fetch_add(1, Ordering::Relaxed) + 1;
                    if n <= 32 || n.is_power_of_two() || !ok {
                        println!("oldwolf memory copy | n={n} dst={dst:#x} src={src:#x} bytes={bytes} done={ok}");
                    }
                    continue;
                }
                if let Command::ResolveQueries(query) = command {
                    query.store(timestamp);
                    continue;
                }
                if let Command::Write { address, value, bytes, lease } = *command {
                    let timestamp = own_time(value, &mut times, timestamp);
                    if title_memory::cpu_ranges() {
                        if command.label_signal() {
                            ensure!(lease.unchanged() && labels::writable(address, bytes as u64),
                                "bottom-of-pipe label mapping retired at {address:#x}");
                        } else if !title_memory::authorize_cpu("WriteBottomOfPipe", address, bytes as u64, Some(lease), true) {
                            if trace_labels && let Written::Value(value) = value {
                                let batch = crate::fault::submission_number();
                                eprintln!("oldwolf label lifecycle rejected | address={address:#x} value={value:#x} bytes={bytes} batch={batch}");
                            }
                            continue;
                        }
                    }
                    let trace_value = trace_labels && matches!(value, Written::Value(_));
                    let value = match value {
                        Written::Value(value) => value,
                        Written::GpuTimestamp => timestamp,
                        Written::SystemTimestamp => {
                            let mut now = 0i64;
                            windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut now);
                            now as u64
                        }
                    };
                    trace_sync("applied-write", address, format_args!("bytes={bytes} value={value:#x}"));
                    // SAFETY: the title's own address, written as its GPU would.
                    match bytes {
                        4 => std::sync::atomic::AtomicU32::from_ptr(address as *mut u32)
                            .store(value as u32, Ordering::Release),
                        _ => AtomicU64::from_ptr(address as *mut u64).store(value, Ordering::Release),
                    }
                    if trace_value {
                        let batch = crate::fault::submission_number();
                        eprintln!("oldwolf label lifecycle applied | address={address:#x} value={value:#x} bytes={bytes} batch={batch}");
                    }
                    note_wait_write(address, bytes as u64, "WriteBottomOfPipe");
                    crate::guest::host_write_observed(address as usize, bytes);
                }
            }
        }
        Ok(())
    }

    fn poll_retired_inner(&mut self, owner: &Device, mappings_held: bool) -> Result<()> {
        while let Some(&slot_idx) = self.in_flight_order.front() {
            if !self.retire_slot(owner, slot_idx, false, mappings_held, "")? {
                break;
            }
            self.in_flight_order.pop_front();
        }
        Ok(())
    }

    fn retire_slot(
        &mut self, owner: &Device, slot_idx: usize, wait: bool, mappings_held: bool, cause: &'static str,
    ) -> Result<bool> {
        let Some(slot_ref) = self.slots.get(slot_idx) else {
            return Ok(true);
        };
        if slot_ref.in_flight.is_none() {
            return Ok(true);
        }
        let slot_pool = slot_ref.pool;
        let slot_fence = slot_ref.fence;
        let slot_delta_command = slot_ref.delta_command;
        let slot_timestamps = slot_ref.timestamps;
        let device = &self.gpu.device;

        let wait_start = Instant::now();
        if !wait {
            match unsafe { device.get_fence_status(slot_fence) } {
                Ok(false) => return Ok(false),
                Ok(true) => {}
                Err(error) => {
                    let inflight = self.slots[slot_idx].in_flight.take().unwrap();
                    if error == vk::Result::ERROR_DEVICE_LOST {
                        self.gpu.faults.report("vkGetFenceStatus(title)", |out| {
                            let _ = writeln!(out, "title frame={} commands={}", inflight.frame, inflight.cmd_count);
                            unsafe { inflight.trace.write_report(out, device, slot_timestamps, self.last_batch_start, inflight.frame, inflight.cmd_count); }
                        });
                    }
                    eprintln!("oldwolf async fence status failed | {error:?}");
                    binding_validate::write_summary(true);
                    std::process::exit(3);
                }
            }
        } else {
            let fence_result = {
                let _watchdog = crate::title::watchdog::Wait::fence();
                let mut timeouts = 0u64;
                loop {
                    let result = crate::title::window_wait::vulkan_fence(device, slot_fence);
                    if result != Err(vk::Result::TIMEOUT) || !crate::title::window_wait::keep_pending_fences() {
                        break result;
                    }
                    timeouts += 1;
                    if timeouts == 1 || timeouts.is_multiple_of(6) {
                        let frame = self.slots[slot_idx].in_flight.as_ref().map_or(0, |i| i.frame);
                        let count = self.slots[slot_idx].in_flight.as_ref().map_or(0, |i| i.cmd_count);
                        eprintln!("oldwolf pending async title submission | frame={frame} elapsed_s={} fence={:?}", timeouts * 5, slot_fence);
                        if let Some(inf) = self.slots[slot_idx].in_flight.as_ref() {
                            unsafe { inf.trace.report(device, slot_timestamps, self.last_batch_start, frame, count); }
                            draw_markers::report(&format!("pending async frame={frame}"));
                            self.last_pending_checkpoint = Some((inf.batch_number, inf.trace.last_report()));
                        }
                        self.scheduler.accept_ingress(owner);
                        self.scheduler.dump_pending();
                        crate::fence::dump_pending();
                    }
                }
            };
            if let Err(error) = fence_result {
                let inflight = self.slots[slot_idx].in_flight.take().unwrap();
                if error == vk::Result::ERROR_DEVICE_LOST {
                    self.gpu.faults.report("vkWaitForFences(title-async)", |out| {
                        let _ = writeln!(out, "title frame={} commands={}", inflight.frame, inflight.cmd_count);
                        unsafe { inflight.trace.write_report(out, device, slot_timestamps, self.last_batch_start, inflight.frame, inflight.cmd_count); }
                    });
                }
                eprintln!("oldwolf async queue wait failed with pending objects | {error:?}");
                if error == vk::Result::TIMEOUT {
                    indirect_guard::flush_logs(owner, inflight.frame, true);
                    unsafe { inflight.trace.report(device, slot_timestamps, self.last_batch_start, inflight.frame, inflight.cmd_count); }
                }
                binding_validate::write_summary(true);
                std::process::exit(3);
            }
        }
        let wait_elapsed = wait_start.elapsed();
        let retiring_at = Instant::now();
        let mut inflight = self.slots[slot_idx].in_flight.take().expect("checked in_flight");
        self.totals.fence += wait_elapsed;
        if wait && checkpoints::wait_diag_enabled() {
            self.wait_diag.record(cause, wait_elapsed);
        }
        if self.slots.iter().all(|s| s.in_flight.is_none()) {
            indirect_guard::flush_logs(owner, inflight.frame, false);
        }

        let gather_start = Instant::now();
        if let (Some((_, _, copied)), Some(runtime)) = (&mut inflight.copy_batch, &mut self.copy_delta) {
            let bounded = crate::image_memory::scratch_budget();
            let queries = crate::copy_backing::delta::timed_gather()
                .then(|| (slot_timestamps, checkpoints::query_count()));
            let reset_pool = || {
                let mut recover: Option<crate::copy_backing::MemoryRecover> = None;
                loop {
                    match unsafe { device.reset_command_pool(slot_pool, vk::CommandPoolResetFlags::empty()) } {
                        Ok(()) => {
                            if let Some(r) = recover.take() {
                                r.log(None);
                            }
                            break Ok(true);
                        }
                        Err(error) if bounded && crate::image_memory::allocation_pressure(error) => {
                            let r = recover.get_or_insert_with(|| crate::copy_backing::MemoryRecover::new(false));
                            if !crate::copy_backing::wait_for_memory_recover(
                                &self.gpu,
                                &error.into(),
                                r,
                                "copy_delta_reset_pool",
                            ) {
                                break Ok(false);
                            }
                        }
                        Err(error) => break Err(error),
                    }
                }
            };
            let mut delta_fence_waits = Vec::new();
            let gather_result = (|| -> Result<()> {
                let mut gather_recover: Option<crate::copy_backing::MemoryRecover> = None;
                loop {
                    match copied.gather(&self.gpu, slot_delta_command, runtime, queries) {
                        Ok(false) => {
                            if let Some(r) = gather_recover.take() {
                                r.log(None);
                            }
                            return Ok(());
                        }
                        Ok(true) => {
                            if let Some(r) = gather_recover.take() {
                                r.log(None);
                            }
                        }
                        Err(error) if bounded && crate::copy_backing::allocation_error(&error) => {
                            let r = gather_recover.get_or_insert_with(|| crate::copy_backing::MemoryRecover::new(false));
                            if !crate::copy_backing::wait_for_memory_recover(
                                &self.gpu,
                                &error,
                                r,
                                "copy_delta_gather",
                            ) {
                                return Ok(());
                            }
                            if !reset_pool()? {
                                return Ok(());
                            }
                            continue;
                        }
                        Err(error) => return Err(error),
                    }
                    let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(slot_delta_command)];
                    unsafe { device.reset_fences(&[slot_fence])? };
                    let mut submit_recover: Option<crate::copy_backing::MemoryRecover> = None;
                    let mut submitted = true;
                    loop {
                        match unsafe { crate::copy_backing::submit(&self.gpu, &commands, slot_fence) } {
                            Ok(()) => {
                                if let Some(r) = submit_recover.take() {
                                    r.log(None);
                                }
                                break;
                            }
                            Err(error) if bounded && crate::image_memory::allocation_pressure(error) => {
                                let r = submit_recover.get_or_insert_with(|| crate::copy_backing::MemoryRecover::new(false));
                                if !crate::copy_backing::wait_for_memory_recover(
                                    &self.gpu,
                                    &error.into(),
                                    r,
                                    "copy_delta_submit",
                                ) {
                                    submitted = false;
                                    break;
                                }
                            }
                            Err(error) => return Err(error.into()),
                        }
                    }
                    if !submitted {
                        return Ok(());
                    }
                    {
                        let _watchdog = crate::title::watchdog::Wait::fence();
                        let t0 = checkpoints::wait_diag_enabled().then(Instant::now);
                        loop {
                            let result = crate::title::window_wait::vulkan_fence(device, slot_fence);
                            if result != Err(vk::Result::TIMEOUT) || !crate::title::window_wait::keep_pending_fences() {
                                result?;
                                break;
                            }
                        }
                        if let Some(t0) = t0 {
                            delta_fence_waits.push(t0.elapsed());
                        }
                    }
                    if !bounded {
                        return Ok(());
                    }
                    if let Some(queries) = queries {
                        self.totals.gather_gpu += runtime.finish_gather_timing(queries)?;
                    }
                    copied.publish_gather();
                    if !reset_pool()? {
                        return Ok(());
                    }
                }
            })();
            for elapsed in delta_fence_waits {
                self.wait_diag.record("other_fence", elapsed);
            }
            if let Err(error) = gather_result {
                if crate::guest::is_device_lost(&error) {
                    self.gpu.faults.report("copy delta gather (async)", |out| {
                        let _ = writeln!(out, "title frame={} commands={}", inflight.frame, inflight.cmd_count);
                        let (regions, bytes) = runtime.last_gather();
                        let _ = writeln!(out, "delta gather regions={regions} bytes={bytes}");
                        unsafe { inflight.trace.write_report(out, device, slot_timestamps, self.last_batch_start, inflight.frame, inflight.cmd_count); }
                    });
                }
                eprintln!("oldwolf copy delta gather failed (async) | {error:#}");
                std::process::exit(3);
            }
        }
        let gather_elapsed = gather_start.elapsed();
        self.totals.gather += gather_elapsed;

        let publish_start = Instant::now();
        {
            let _mappings = (!mappings_held && crate::copy_backing::enabled())
                .then(victory_hle::oldwolf_graphics::lock_title_memory);
            if let Some((_, _, copied)) = inflight.copy_batch.take() {
                copied.complete(&mut self.copy_staging);
            }
            for (address, bytes) in inflight.direct_writes {
                if crate::guest::root_host::direct_xmem() || crate::guest::direct_arena_enabled() {
                    crate::guest::direct_write_observed(address, bytes);
                } else {
                    crate::fence::memory_written(address as usize, bytes as usize);
                }
            }
            inflight.guest_writes.complete();
            let mut stamps = [0u64; 2];
            unsafe {
                device.get_query_pool_results(
                    inflight.batch_queries,
                    0,
                    &mut stamps,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )?;
            }
            self.last_batch_start = Some(stamps[0]);
            let mask = u64::MAX >> (64 - self.gpu.timestamp_bits);
            unsafe {
                let times = read_title_times(device, slot_timestamps, inflight.title_times, mask)?;
                Self::publish_deferred_cpu_ops(&inflight.cpu_ops, stamps[1] & mask, &times)?;
            }
            labels::retire_inflight(inflight.seq);
            let gpu_ms = ((stamps[1].wrapping_sub(stamps[0])) & mask) as f64
                * f64::from(self.gpu.timestamp_period)
                / 1_000_000.0;
            let wait_ms = wait_elapsed.as_secs_f64() * 1000.0;
            static SLOW_SUBMIT_MS: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
            let slow_threshold = *SLOW_SUBMIT_MS.get_or_init(|| {
                std::env::var("OLDWOLF_SLOW_SUBMIT_MS")
                    .ok()
                    .and_then(|v| v.trim().parse::<f64>().ok())
                    .filter(|v| v.is_finite() && *v >= 0.0)
                    .unwrap_or(1000.0)
            });
            if slow_threshold > 0.0 && (wait_ms >= slow_threshold || gpu_ms >= slow_threshold) {
                let (draws, dispatches, first_s, last_s) = &inflight.slow_summary;
                crate::hud::note_alert(
                    "SLOW SUBMIT",
                    inflight.frame,
                    format!("{wait_ms:.0}MS (GPU {gpu_ms:.0}MS)"),
                );
                eprintln!(
                    "oldwolf slow submit | frame={} batch={} fence_ms={wait_ms:.1} gpu_ms={gpu_ms:.1} cmds={} draws={draws} dispatches={dispatches} cut={} first=[{}] last=[{}]",
                    inflight.frame,
                    inflight.batch_number,
                    inflight.cmd_count,
                    inflight.cut,
                    first_s.as_deref().unwrap_or("none"),
                    last_s.as_deref().unwrap_or("none"),
                );
                draw_markers::dump_range(&format!("slow batch={}", inflight.batch_number), inflight.marker_range.0, inflight.marker_range.1);
            }
            inflight.trace.completed_timing(
                &self.gpu,
                inflight.batch_queries,
                stamps,
                inflight.prepare_elapsed,
                inflight.submitted_at.saturating_duration_since(inflight.submitting_at),
                wait_elapsed,
                retiring_at.elapsed(),
            );
            let ticks = stamps[1].wrapping_sub(stamps[0]) & mask;
            self.totals.gpu += std::time::Duration::from_secs_f64(
                ticks as f64 * f64::from(self.gpu.timestamp_period) * 1e-9,
            );
            self.totals.batches += 1;
        }
        crate::guest::advance_fence_retire();
        for (fence, value) in inflight.pending_signals {
            fence.set(value, "CommandQueue::Signal");
        }
        for (texture, upload) in &inflight.copy_uploads {
            texture.complete(upload);
            if let Some(image) = texture.resident_image() {
                image.initialize();
            }
        }
        for (view, upload) in &inflight.dynamic_uploads {
            if let Some(tex) = &view.placed {
                tex.complete(upload);
            }
            if let Some(img) = view.resident_image() {
                img.initialize();
            }
        }
        for binding in &inflight.dispatched {
            binding.complete();
        }
        for done in &inflight.native_done {
            done.complete();
        }
        if let Some(detile) = inflight.detile_scratch {
            self.detile_scratch = Some(detile);
        }
        for scratch in inflight.copy_scratch {
            if self.copy_scratch.len() < 4 {
                self.copy_scratch.push(scratch);
            }
        }
        let had_retired = !inflight.retired_views.is_empty();
        drop(inflight.retired_views);
        if had_retired && bindless::spill_reclaim_on() {
            self.gpu.trim_memory_blocks();
        }
        drop(inflight.resolved_buffers);
        drop(inflight.keep_lists);
        crate::guest::advance_fence_retire();
        let publish_elapsed = publish_start.elapsed();
        self.totals.publish += publish_elapsed;
        self.totals.submit_wait += wait_elapsed + gather_elapsed + publish_elapsed;
        Ok(true)
    }

    unsafe fn publish_deferred_cpu_ops(ops: &[DeferredCpuOp], timestamp: u64, times: &[u64]) -> Result<()> {
        let mut times = times.iter().copied();
        let trace_labels = labels::trace_lifecycle();
        unsafe {
            for op in ops {
                match *op {
                    DeferredCpuOp::CopyMemory { dst, src, bytes, leases } => {
                        let ok = if title_memory::cpu_ranges() {
                            title_memory::authorize_cpu("CopyMemoryToMemoryX", dst, bytes as u64, Some(leases[0]), true)
                                && title_memory::authorize_cpu("CopyMemoryToMemoryX source", src, bytes as u64, Some(leases[1]), false)
                        } else {
                            committed(src, bytes) && committed(dst, bytes)
                        };
                        if ok {
                            if src != dst && title_memory::alias_copy() && crate::guest::physical_copy_overlap(src, dst, bytes as u64) {
                                let mut temporary = Vec::<u8>::new();
                                if temporary.try_reserve_exact(bytes).is_err() {
                                    title_memory::refused("CopyMemoryToMemoryX", dst, bytes as u64, "could not stage overlapping XMem aliases");
                                    continue;
                                }
                                ptr::copy_nonoverlapping(src as *const u8, temporary.as_mut_ptr(), bytes);
                                ptr::copy_nonoverlapping(temporary.as_ptr(), dst as *mut u8, bytes);
                            } else {
                                ptr::copy(src as *const u8, dst as *mut u8, bytes);
                            }
                            note_wait_write(dst, bytes as u64, "CopyMemoryToMemoryX");
                            crate::guest::host_write_observed(dst as usize, bytes);
                        }
                    }
                    DeferredCpuOp::Write { address, value, bytes, lease, is_label } => {
                        let timestamp = own_time(value, &mut times, timestamp);
                        if title_memory::cpu_ranges() {
                            if is_label {
                                ensure!(lease.unchanged() && labels::writable(address, bytes as u64),
                                    "bottom-of-pipe label mapping retired at {address:#x}");
                            } else if !title_memory::authorize_cpu("WriteBottomOfPipe", address, bytes as u64, Some(lease), true) {
                                continue;
                            }
                        }
                        let trace_value = trace_labels && matches!(value, Written::Value(_));
                        let value = match value {
                            Written::Value(value) => value,
                            Written::GpuTimestamp => timestamp,
                            Written::SystemTimestamp => {
                                let mut now = 0i64;
                                windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut now);
                                now as u64
                            }
                        };
                        trace_sync("applied-write", address, format_args!("bytes={bytes} value={value:#x}"));
                        match bytes {
                            4 => std::sync::atomic::AtomicU32::from_ptr(address as *mut u32)
                                .store(value as u32, Ordering::Release),
                            _ => AtomicU64::from_ptr(address as *mut u64).store(value, Ordering::Release),
                        }
                        if trace_value {
                            let batch = crate::fault::submission_number();
                            eprintln!("oldwolf label lifecycle applied | address={address:#x} value={value:#x} bytes={bytes} batch={batch}");
                        }
                        note_wait_write(address, bytes as u64, "WriteBottomOfPipe");
                        crate::guest::host_write_observed(address as usize, bytes);
                    }
                }
            }
        }
        Ok(())
    }

}

impl Drop for NativeQueue {
    fn drop(&mut self) {
        crate::guest::note_queue_alive(false);
        unsafe {
            let _ = self.gpu.device.queue_wait_idle(self.gpu.queue);
            for slot in &mut self.slots {
                slot.in_flight = None;
                self.gpu.device.destroy_query_pool(slot.timestamps, None);
                self.gpu.device.destroy_fence(slot.fence, None);
                self.gpu.device.destroy_command_pool(slot.pool, None);
            }
        }
    }
}

pub(crate) fn verify(address: usize) -> Result<()> {
    type Create =
        unsafe extern "system" fn(*const c_void, *const u32, *const Iid, *mut This) -> HResult;
    let factory: Create = unsafe { std::mem::transmute(address) };
    let mut ptr = ptr::null_mut();
    let status = unsafe { factory(ptr::null(), &VERSION, &DEVICE11, &mut ptr) };
    ensure!(
        status == com::OK && !ptr.is_null(),
        "retail factory returned {status:#x}"
    );
    let dev =
        unsafe { Ref::<Device>::borrow_raw(ptr) }.context("factory returned a foreign object")?;
    unsafe { com::release::<Device>(ptr) };
    if !unsafe { verify_copy(&dev) }? {
        bail!("ABI copy did not return the recorded bytes");
    }
    println!(
        "oldwolf retail graphics ABI passed | device, queue, allocator, list and Vulkan buffer copy"
    );
    unsafe { verify_placed_view_heap(&dev)? };
    unsafe { verify_rtv(&dev)? };
    crate::guest::verify_partitions(&dev.gpu, |base, size| unsafe {
        verify_address_buffer(&dev, base, size)
    })
}

unsafe fn abi_method<T>(object: This, slot: usize) -> T {
    let table = unsafe { *object.cast::<*const *const ()>() };
    unsafe { std::mem::transmute_copy::<*const (), T>(&*table.add(slot)) }
}

unsafe fn verify_placed_view_heap(device: &Device) -> Result<()> {
    type Create = unsafe extern "system" fn(
        This,
        *const RetailViewHeapDesc,
        *const Iid,
        *mut This,
    ) -> HResult;
    type GetDesc = unsafe extern "system" fn(This, *mut ViewHeapDesc);
    type GetHandle = unsafe extern "system" fn(This) -> u64;
    type Write = unsafe extern "system" fn(This, *const u32, u64);
    type Copy = unsafe extern "system" fn(This, u32, u64, u64, u32);

    let dev = (device as *const Device).cast_mut().cast();
    let bytes = 0x2600000u64;
    let mut backing = vec![0u64; bytes as usize / 8].into_boxed_slice();
    backing[0] = 0x1234;
    *backing.last_mut().unwrap() = 0xabcd;
    let address = backing.as_mut_ptr().addr() as u64;
    let last = address + bytes - 32;
    let retail = RetailViewHeapDesc {
        desc: ViewHeapDesc {
            kind: 0,
            count: (bytes / 32) as u32,
            flags: 1,
            nodes: 1,
        },
        address,
        bytes,
    };
    unsafe {
        let create: Create = abi_method(dev, 14);
        let mut raw_heap = ptr::null_mut();
        let t = std::time::Instant::now();
        let hr = create(dev, &retail, &HEAP, &mut raw_heap);
        let placed_ms = t.elapsed().as_secs_f64() * 1000.0;
        ensure!(
            hr == com::OK && !raw_heap.is_null(),
            "placed heap returned {hr:#x}"
        );
        let heap = Ref::<ViewHeap>::borrow_raw(raw_heap).context("invalid placed heap")?;
        com::release::<ViewHeap>(raw_heap);
        let cpu: GetHandle = abi_method(raw_heap, 9);
        let gpu: GetHandle = abi_method(raw_heap, 10);
        let get_desc: GetDesc = abi_method(raw_heap, 8);
        let mut actual = ViewHeapDesc {
            count: 0,
            ..retail.desc
        };
        get_desc(raw_heap, &mut actual);
        ensure!(
            cpu(raw_heap) == address
                && gpu(raw_heap) == address
                && actual == retail.desc
                && heap._storage.is_none(),
            "placed heap changed the retail address or description"
        );
        let write: Write = abi_method(dev, 17);
        let copy: Copy = abi_method(dev, 24);
        write(dev, [0x20000u32, 0, 256].as_ptr(), address);
        copy(dev, 1, last, address, 0);
        let lookup = |handle| {
            matches!(
                device
                    .views
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .view(handle),
                Some(descriptors::Slot::Constant {
                    address: 0x20000,
                    size: 256
                })
            )
        };
        ensure!(
            lookup(address) && lookup(last),
            "placed descriptor write or copy was lost"
        );
        drop(heap);
        ensure!(
            !lookup(address)
                && !lookup(last)
                && backing[0] == 0x1234
                && backing.last() == Some(&0xabcd),
            "placed heap release did not preserve guest ownership"
        );

        let ordinary = RetailViewHeapDesc {
            address: 0,
            ..retail
        };
        raw_heap = ptr::null_mut();
        let t = std::time::Instant::now();
        let hr = create(dev, &ordinary, &HEAP, &mut raw_heap);
        let owned_ms = t.elapsed().as_secs_f64() * 1000.0;
        ensure!(
            hr == com::OK && !raw_heap.is_null(),
            "owned heap returned {hr:#x}"
        );
        let owned = Ref::<ViewHeap>::borrow_raw(raw_heap).context("invalid owned heap")?;
        com::release::<ViewHeap>(raw_heap);
        ensure!(
            cpu(raw_heap) != 0
                && gpu(raw_heap) == cpu(raw_heap)
                && owned
                    ._storage
                    .as_ref()
                    .is_some_and(|s| s.len() as u64 * 8 == bytes),
            "zero placement address did not create owned storage"
        );
        println!(
            "oldwolf slot 14 verified | bytes={bytes} descriptors={} cpu-gpu-match=true copy=true guest-owned=true placed-ms={placed_ms:.3} owned-ms={owned_ms:.3}",
            retail.desc.count
        );
    }
    Ok(())
}

unsafe fn verify_address_buffer(device: &Ref<Device>, base: u64, size: u64) -> Result<()> {
    fn raw<T: com::Object>(object: &Ref<T>) -> This {
        (&**object as *const T).cast_mut().cast()
    }
    fn object<T: com::Object>(call: impl FnOnce(*mut This) -> HResult) -> Result<Ref<T>> {
        let mut output = ptr::null_mut();
        let hr = call(&mut output);
        ensure!(
            hr == com::OK,
            "partitioned ABI object creation returned {hr:#x}"
        );
        let retained =
            unsafe { Ref::<T>::borrow_raw(output) }.context("invalid partitioned ABI object")?;
        unsafe { com::release::<T>(output) };
        Ok(retained)
    }
    type Register = unsafe extern "system" fn(
        This,
        u64,
        *const ResourceDesc,
        u32,
        *const c_void,
        *const Iid,
        *mut This,
    ) -> HResult;
    type Map = unsafe extern "system" fn(This, u32, *const c_void, *mut This) -> HResult;
    type Address = unsafe extern "system" fn(This) -> u64;
    type Copy = unsafe extern "system" fn(This, This, u64, This, u64, u64);
    unsafe {
        let dev = raw(device);
        let register: Register = abi_method(dev, 133);
        let mut desc = ResourceDesc {
            dimension: 1,
            alignment: 0,
            width: size * 2,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
        };
        let declared = object::<Resource>(|out| {
            register(dev, base, &desc, u32::MAX, ptr::null(), &RESOURCE, out)
        })?;
        ensure!(
            declared.buffer_size() == Some(size * 2),
            "slot 133 truncated a deferred address range"
        );
        desc.width = size;
        let buffer = object::<Resource>(|out| {
            register(dev, base, &desc, u32::MAX, ptr::null(), &RESOURCE, out)
        })?;
        let res = raw(&buffer);
        let map_range: Map = abi_method(res, 8);
        let get_address: Address = abi_method(res, 11);
        let mut mapping = ptr::null_mut();
        ensure!(
            map_range(res, 0, ptr::null(), &mut mapping) == com::OK
                && mapping.addr() as u64 == base
                && get_address(res) == base,
            "slot 133 lost the original title VA"
        );
        let queue = object::<Queue>(|out| {
            create_queue(
                dev,
                &QueueDesc {
                    kind: 0,
                    priority: 0,
                    flags: 0,
                    nodes: 1,
                },
                &QUEUE,
                out,
            )
        })?;
        let allocator = object::<Allocator>(|out| create_allocator(dev, 0, &ALLOCATOR, out))?;
        let list = object::<List>(|out| {
            create_list(dev, 0, 0, raw(&allocator), ptr::null_mut(), &LIST, out)
        })?;
        let cmd = raw(&list);
        let copy: Copy = abi_method(cmd, 15);
        let midpoint = size / 2;
        // The original first and second halves have different contents.
        copy(cmd, res, midpoint, res, 0, midpoint);
        ensure!(
            close_list(cmd) == com::OK,
            "partitioned buffer copy did not close"
        );
        execute(raw(&queue), 1, &cmd);
        ensure!(removed(dev) == com::OK, "partitioned buffer copy failed");
        let from = std::slice::from_raw_parts(mapping.cast::<u8>(), midpoint as usize);
        let to = std::slice::from_raw_parts(
            mapping.cast::<u8>().add(midpoint as usize),
            midpoint as usize,
        );
        ensure!(
            from == to,
            "GPU partitioned copy did not reach the original title mappings"
        );
        let before = Arc::downgrade(&buffer.buffer_slice(0, midpoint)?.backing);
        execute(raw(&queue), 1, &cmd);
        ensure!(
            removed(dev) == com::OK
                && before.ptr_eq(&Arc::downgrade(&buffer.buffer_slice(0, midpoint)?.backing)),
            "replaying the partitioned copy did not reuse its Vulkan import"
        );
        println!(
            "oldwolf slot 133 verified | deferred oversized registration, original VA and cross-partition Vulkan copy | bytes={midpoint} replay-import-reused=true"
        );
    }
    Ok(())
}

unsafe fn verify_copy(dev: &Ref<Device>) -> Result<bool> {
    type CreateQueue =
        unsafe extern "system" fn(This, *const QueueDesc, *const Iid, *mut This) -> HResult;
    type CreateAllocator = unsafe extern "system" fn(This, u32, *const Iid, *mut This) -> HResult;
    type CreateList =
        unsafe extern "system" fn(This, u32, u32, This, This, *const Iid, *mut This) -> HResult;
    type CreateBuffer = unsafe extern "system" fn(
        This,
        *const HeapProperties,
        u32,
        *const ResourceDesc,
        u32,
        *const c_void,
        *const Iid,
        *mut This,
    ) -> HResult;
    type CopyBuffer = unsafe extern "system" fn(This, This, u64, This, u64, u64);
    type Close = unsafe extern "system" fn(This) -> HResult;
    type Execute = unsafe extern "system" fn(This, u32, *const This);

    unsafe fn make<T: com::Object>(call: impl FnOnce(*mut This) -> HResult) -> Result<Ref<T>> {
        let mut p = ptr::null_mut();
        let hr = call(&mut p);
        ensure!(hr == com::OK, "ABI object creation returned {hr:#x}");
        let value = unsafe { Ref::<T>::borrow_raw(p) }.context("invalid ABI object")?;
        unsafe { com::release::<T>(p) };
        Ok(value)
    }
    fn raw<T: com::Object>(object: &Ref<T>) -> This {
        (&**object as *const T).cast_mut().cast()
    }

    unsafe {
        let device = raw(dev);
        // Exercise the actual 20-byte structure return ABI used at title
        // RVA 0x247870d rather than calling the Rust function directly.
        type CustomHeap =
            unsafe extern "system" fn(*mut HeapProperties, This, u32, u32) -> *mut HeapProperties;
        let heap_query: CustomHeap = abi_method(device, 26);
        for (kind, want) in [
            (1, Placement::Local),
            (2, Placement::Mapped),
            (3, Placement::Mapped),
        ] {
            let mut value = std::mem::MaybeUninit::<HeapProperties>::uninit();
            ensure!(
                heap_query(value.as_mut_ptr(), device, 1, kind) == value.as_mut_ptr(),
                "heap result pointer"
            );
            let value = value.assume_init();
            ensure!(
                heap_placement(&value) == Some(want) && value.visible_nodes == 1,
                "heap properties for type {kind}"
            );
        }
        let queue_fn: CreateQueue = abi_method(device, 8);
        let allocator_fn: CreateAllocator = abi_method(device, 9);
        let list_fn: CreateList = abi_method(device, 12);
        let buffer_fn: CreateBuffer = abi_method(device, 27);
        let queue = make::<Queue>(|out| {
            queue_fn(
                device,
                &QueueDesc {
                    kind: 0,
                    priority: 0,
                    flags: 0,
                    nodes: 1,
                },
                &QUEUE,
                out,
            )
        })?;
        let allocator = make::<Allocator>(|out| allocator_fn(device, 0, &ALLOCATOR, out))?;
        let list = make::<List>(|out| {
            list_fn(device, 0, 0, raw(&allocator), ptr::null_mut(), &LIST, out)
        })?;
        let create_resource = |kind| {
            make::<Resource>(|out| {
                buffer_fn(
                    device,
                    &HeapProperties {
                        kind,
                        cpu_pages: 0,
                        pool: 0,
                        creation_nodes: 1,
                        visible_nodes: 1,
                    },
                    0,
                    &ResourceDesc {
                        dimension: 1,
                        alignment: 0,
                        width: 64 * 1024,
                        height: 1,
                        depth_or_array_size: 1,
                        mip_levels: 1,
                        format: 0,
                        sample_count: 1,
                        sample_quality: 0,
                        layout: 1,
                        flags: 0,
                    },
                    0,
                    ptr::null(),
                    &RESOURCE,
                    out,
                )
            })
        };
        type CreateHeap =
            unsafe extern "system" fn(This, *const HeapDesc, *const Iid, *mut This) -> HResult;
        type CreatePlaced = unsafe extern "system" fn(
            This,
            This,
            u64,
            *const ResourceDesc,
            u32,
            *const c_void,
            *const Iid,
            *mut This,
        ) -> HResult;
        let create_heap: CreateHeap = abi_method(device, 28);
        let create_placed: CreatePlaced = abi_method(device, 29);
        let heap = make::<ResourceHeap>(|out| {
            create_heap(
                device,
                &HeapDesc {
                    size: 2 * BUFFER_PLACEMENT_ALIGNMENT,
                    properties: HeapProperties {
                        kind: 2,
                        cpu_pages: 0,
                        pool: 0,
                        creation_nodes: 1,
                        visible_nodes: 1,
                    },
                    alignment: 0,
                    flags: 0xc0,
                },
                &RESOURCE_HEAP,
                out,
            )
        })?;
        let committed = create_resource(2)?;
        let upload = make::<Resource>(|out| {
            create_placed(
                device,
                raw(&heap),
                BUFFER_PLACEMENT_ALIGNMENT,
                &committed.desc,
                0,
                ptr::null(),
                &RESOURCE,
                out,
            )
        })?;
        ensure!(
            gpu_address(raw(&upload)) == heap.backing.address + BUFFER_PLACEMENT_ALIGNMENT,
            "placed buffer device address differs from its heap offset"
        );
        drop(heap);
        let vram = create_resource(1)?;
        let readback = create_resource(3)?;
        let host = upload
            .buffer()
            .and_then(BufferView::mapping)
            .context("upload is not mapped")?
            .as_ptr()
            .cast::<u32>();
        for i in 0..16384 {
            host.add(i).write(i as u32 ^ 0x9876_dead);
        }
        let copy: CopyBuffer = abi_method(raw(&list), 15);
        let close: Close = abi_method(raw(&list), 9);
        let submit: Execute = abi_method(raw(&queue), 10);
        copy(raw(&list), raw(&vram), 0, raw(&upload), 0, 65536);
        copy(raw(&list), raw(&readback), 0, raw(&vram), 0, 65536);
        ensure!(close(raw(&list)) == com::OK, "close copy list failed");
        let metrics = Sample::begin();
        for _ in 0..512 {
            submit(raw(&queue), 1, &raw(&list));
        }
        let totals = dev
            .native_queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .totals;
        metrics.print(
            "ABI-copy",
            totals.batches,
            totals.gpu,
            totals.record,
            totals.submit_wait,
        );
        ensure!(
            removed(device) == com::OK,
            "ABI queue submission has failed"
        );
        let output = readback
            .buffer()
            .and_then(BufferView::mapping)
            .context("readback is not mapped")?
            .as_ptr()
            .cast::<u32>();
        ensure!(
            (0..16384).all(|i| output.add(i).read() == i as u32 ^ 0x9876_dead),
            "queued Vulkan copy readback differs"
        );
        let producer = make::<Queue>(|out| {
            queue_fn(
                device,
                &QueueDesc {
                    kind: 2,
                    ..queue.desc
                },
                &QUEUE,
                out,
            )
        })?;
        let gate = make::<Fence>(|out| fence::create(device, 0, 0, &fence::IID, out))?;
        let completed = make::<Fence>(|out| fence::create(device, 0, 0, &fence::IID, out))?;
        type QueueFence = unsafe extern "system" fn(This, This, u64) -> HResult;
        type CpuFence = unsafe extern "system" fn(This, u64) -> HResult;
        let wait: QueueFence = abi_method(raw(&queue), 17);
        let signal: QueueFence = abi_method(raw(&queue), 16);
        let cpu_signal: CpuFence = abi_method(raw(&gate), 10);
        for (value, first_word) in [(2, 0x9a11_f07b), (3, 0x108a_f9b7)] {
            let before = output.read();
            host.write(first_word);
            ensure!(
                wait(raw(&queue), raw(&gate), value) == com::OK,
                "queue wait rejected a future fence"
            );
            submit(raw(&queue), 1, &raw(&list));
            ensure!(
                signal(raw(&queue), raw(&completed), value) == com::OK,
                "queue did not retain the signal behind its wait"
            );
            ensure!(
                completed.value() < value && output.read() == before,
                "blocked GPU work ran before its producer"
            );
            let status = if value == 2 {
                signal(raw(&producer), raw(&gate), value)
            } else {
                cpu_signal(raw(&gate), value)
            };
            ensure!(
                status == com::OK && completed.value() == value && output.read() == first_word,
                "forward wait did not release GPU work and the following signal"
            );
        }
        println!(
            "oldwolf forward queue waits verified | producer queue and CPU signal | readback and completion ordered"
        );
        Ok(true)
    }
}

unsafe fn verify_rtv(dev: &Ref<Device>) -> Result<()> {
    // SAFETY: every pointer below either owns the initial returned reference
    // or borrows from a COM reference held for the whole test.
    unsafe fn make<T: com::Object>(call: impl FnOnce(*mut This) -> HResult) -> Result<Ref<T>> {
        let mut pointer = ptr::null_mut();
        let hr = call(&mut pointer);
        ensure!(
            hr == com::OK,
            "color presentation ABI creation returned {hr:#x}"
        );
        let object = unsafe { Ref::<T>::borrow_raw(pointer) }
            .context("invalid color presentation ABI object")?;
        unsafe { com::release::<T>(pointer) };
        Ok(object)
    }
    fn raw<T: com::Object>(r: &Ref<T>) -> This {
        (&**r as *const T).cast_mut().cast()
    }
    let window = crate::present_probe::Window::new()?;
    unsafe {
        let device = raw(dev);
        let queue = make::<Queue>(|out| {
            create_queue(
                device,
                &QueueDesc {
                    kind: 0,
                    priority: 0,
                    flags: 0,
                    nodes: 1,
                },
                &QUEUE,
                out,
            )
        })?;
        let allocator = make::<Allocator>(|out| create_allocator(device, 0, &ALLOCATOR, out))?;
        let list = make::<List>(|out| {
            create_list(
                device,
                0,
                0,
                raw(&allocator),
                ptr::null_mut(),
                &RETAIL_LIST6,
                out,
            )
        })?;
        let heap = make::<ViewHeap>(|out| {
            create_view_heap(
                device,
                &ViewHeapDesc {
                    kind: 2,
                    count: 2,
                    flags: 0,
                    nodes: 1,
                },
                &HEAP,
                out,
            )
        })?;
        let image = make::<Resource>(|out| {
            create_committed(
                device,
                &HeapProperties {
                    kind: 1,
                    cpu_pages: 0,
                    pool: 0,
                    creation_nodes: 1,
                    visible_nodes: 1,
                },
                0,
                &ResourceDesc {
                    dimension: 3,
                    alignment: 0,
                    width: 320,
                    height: 180,
                    depth_or_array_size: 1,
                    mip_levels: 1,
                    format: 28,
                    sample_count: 1,
                    sample_quality: 0,
                    layout: 0,
                    flags: 1,
                },
                0,
                ptr::null(),
                &RESOURCE,
                out,
            )
        })?;
        let view_heap = make::<ViewHeap>(|out| {
            create_view_heap(
                device,
                &ViewHeapDesc {
                    kind: 0,
                    count: 4,
                    flags: 1,
                    nodes: 1,
                },
                &HEAP,
                out,
            )
        })?;
        let sampler_heap = make::<ViewHeap>(|out| {
            create_view_heap(
                device,
                &ViewHeapDesc {
                    kind: 1,
                    count: 2,
                    flags: 1,
                    nodes: 1,
                },
                &HEAP,
                out,
            )
        })?;
        let views = view_heap_gpu_start(raw(&view_heap));
        let samplers = view_heap_gpu_start(raw(&sampler_heap));
        descriptors::verify(dev, &image, views, samplers)?;
        root::verify(device, &list, &view_heap)?;
        let target = view_heap_start(raw(&heap)) + RTV_SIZE;
        create_rtv(device, raw(&image), ptr::null(), target);
        type Sync = unsafe extern "system" fn(This, u32, u32, u64, u64);
        let wait_pipe: Sync = abi_method(raw(&list), 132);
        let cache_sync: Sync = abi_method(raw(&list), 131);
        wait_pipe(raw(&list), 0x700000, 0, 0, 0xffffffffff00);
        clear_rtv(raw(&list), target, &[0.5, 0.25, 0.75, 1.0], 0, ptr::null());
        cache_sync(raw(&list), 0xc3c0, 0x80020000, 0, 0xffffffffff00);
        type Schedule = unsafe extern "system" fn(This, u32, u32, *const c_void, u32) -> HResult;
        let schedule: Schedule = abi_method(device, 79);
        ensure!(
            schedule(device, 2, 0, ptr::null(), 0) == com::OK,
            "schedule flip event"
        );
        let readback = make::<Resource>(|out| {
            create_committed(
                device,
                &HeapProperties {
                    kind: 3,
                    cpu_pages: 0,
                    pool: 0,
                    creation_nodes: 1,
                    visible_nodes: 1,
                },
                0,
                &ResourceDesc {
                    dimension: 1,
                    alignment: 0,
                    width: 1280 * 180,
                    height: 1,
                    depth_or_array_size: 1,
                    mip_levels: 1,
                    format: 0,
                    sample_count: 1,
                    sample_quality: 0,
                    layout: 1,
                    flags: 0,
                },
                0,
                ptr::null(),
                &RESOURCE,
                out,
            )
        })?;
        let depth = make::<Resource>(|out| {
            create_committed(
                device,
                &image.heap,
                0,
                &ResourceDesc {
                    format: 19,
                    flags: 2,
                    ..image.desc
                },
                0,
                ptr::null(),
                &RESOURCE,
                out,
            )
        })?;
        let depth_heap = make::<ViewHeap>(|out| {
            create_view_heap(
                device,
                &ViewHeapDesc {
                    kind: 3,
                    count: 1,
                    flags: 0,
                    nodes: 1,
                },
                &HEAP,
                out,
            )
        })?;
        type CreateDsv = unsafe extern "system" fn(This, This, *const [u32; 6], u64);
        type ClearDsv = unsafe extern "system" fn(This, u64, u32, f32, u8, u32, *const c_void);
        let create_dsv: CreateDsv = abi_method(device, 21);
        let clear_dsv: ClearDsv = abi_method(raw(&list), 51);
        let dsv = view_heap_start(raw(&depth_heap));
        create_dsv(device, raw(&depth), &[20, 3, 0, 0, 0, 0], dsv);
        clear_dsv(raw(&list), dsv, 3, 0.5, 7, 0, ptr::null());
        placed::verify_allocation(device, image.desc, readback.desc)?;
        descriptors::verify_boot(dev, &readback, &depth, views)?;
        let bc7 = make::<Resource>(|out| {
            create_committed(
                device,
                &image.heap,
                0,
                &ResourceDesc {
                    width: 64,
                    height: 32,
                    depth_or_array_size: 2,
                    mip_levels: 3,
                    format: 98,
                    flags: 0,
                    ..image.desc
                },
                0,
                ptr::null(),
                &RESOURCE,
                out,
            )
        })?;
        let upload = make::<Resource>(|out| {
            create_committed(
                device,
                &HeapProperties {
                    kind: 2,
                    ..image.heap
                },
                0,
                &ResourceDesc {
                    width: 4096,
                    ..readback.desc
                },
                0,
                ptr::null(),
                &RESOURCE,
                out,
            )
        })?;
        let bc_readback = make::<Resource>(|out| {
            create_committed(
                device,
                &readback.heap,
                0,
                &ResourceDesc {
                    width: 4096,
                    ..readback.desc
                },
                0,
                ptr::null(),
                &RESOURCE,
                out,
            )
        })?;
        let bc_fixture = transfer::probe_roundtrip(raw(&list), &bc7, &upload, &bc_readback, 4)?;
        let volume = make::<Resource>(|out| {
            create_committed(
                device,
                &image.heap,
                0,
                &ResourceDesc {
                    dimension: 4,
                    width: 8,
                    height: 4,
                    depth_or_array_size: 3,
                    mip_levels: 1,
                    format: 10,
                    flags: 4,
                    ..image.desc
                },
                0,
                ptr::null(),
                &RESOURCE,
                out,
            )
        })?;
        let (volume_upload, volume_readback) = {
            let buffer = |heap| {
                make::<Resource>(|out| {
                    create_committed(
                        device,
                        heap,
                        0,
                        &ResourceDesc {
                            width: 4096,
                            ..readback.desc
                        },
                        0,
                        ptr::null(),
                        &RESOURCE,
                        out,
                    )
                })
            };
            (buffer(&upload.heap)?, buffer(&readback.heap)?)
        };
        let lut_fixture =
            transfer::probe_roundtrip(raw(&list), &volume, &volume_upload, &volume_readback, 0)?;
        descriptors::verify_volume_uav(dev, &volume, views)?;
        transfer::probe_readback(device, raw(&list), &image, &readback)?;
        ensure!(close_list(raw(&list)) == com::OK, "close RTV test list");
        execute(raw(&queue), 1, &raw(&list));
        ensure!(removed(device) == com::OK, "RTV submission failed");
        let bytes = readback
            .buffer()
            .and_then(BufferView::mapping)
            .context("no coherent texture readback mapping")?
            .as_ptr()
            .cast::<[u8; 4]>();
        let expected = [128, 64, 191, 255];
        ensure!(
            (0..320 * 180).all(|i| bytes.add(i).read() == expected),
            "texture readback pixels differ from {expected:?}, first pixel {:?}",
            bytes.read()
        );
        println!("oldwolf texture readback verified | 57600 pixels through retail slots 38 and 16");
        bc_fixture.verify(&bc_readback)?;
        lut_fixture.verify(&volume_readback)?;
        println!(
            "oldwolf image ABI verified | native depth/stencil clear, BC7 mip/layer and LUT volume roundtrips"
        );
        type CreateFence =
            unsafe extern "system" fn(This, u64, u32, *const Iid, *mut This) -> HResult;
        type Signal = unsafe extern "system" fn(This, This, u64) -> HResult;
        type Completed = unsafe extern "system" fn(This) -> u64;
        type RegisterEvent = unsafe extern "system" fn(This, u64, *mut c_void) -> HResult;
        type Flags = unsafe extern "system" fn(This) -> u32;
        let create: CreateFence = abi_method(device, 36);
        let fence = make::<Fence>(|out| create(device, 0, fence::SHARED, &fence::IID, out))?;
        let mut fence1 = ptr::null_mut();
        ensure!(
            com::query::<Fence>(raw(&fence), &fence::IID1, &mut fence1) == com::OK
                && fence1 == raw(&fence),
            "ID3D12Fence1 query failed"
        );
        let flags: Flags = abi_method(fence1, 11);
        let creation_flags = flags(fence1);
        com::release::<Fence>(fence1);
        ensure!(
            creation_flags == fence::SHARED,
            "shared fence lost its creation flag"
        );
        let pending: Completed = abi_method(raw(&fence), 8);
        ensure!(pending(raw(&fence)) == 0, "unexpected initial fence value");
        let event = CreateEventW(ptr::null(), 0, 0, ptr::null());
        ensure!(!event.is_null(), "completion event creation failed");
        let _event = OwnedHandle::from_raw_handle(event);
        let on_completion: RegisterEvent = abi_method(raw(&fence), 9);
        ensure!(
            on_completion(raw(&fence), 1, event) == com::OK
                && WaitForSingleObject(event, 0) == WAIT_TIMEOUT,
            "completion event fired before the queue signaled"
        );
        let signal: Signal = abi_method(raw(&queue), 16);
        ensure!(
            signal(raw(&queue), raw(&fence), 1) == com::OK
                && pending(raw(&fence)) == 1
                && WaitForSingleObject(event, 0) == WAIT_OBJECT_0,
            "shared completion fence did not signal"
        );
        println!(
            "oldwolf fence ABI verified | base IID, shared flag, queue signal and Win32 event"
        );
        let sample = Sample::begin();
        for _ in 0..64 {
            present_resource(&queue, &image, window.0 as usize)?;
        }
        // Explicitly drop Vulkan WSI before this helper releases its HWND.
        let mut native = dev.native_queue.lock().unwrap_or_else(|e| e.into_inner());
        let presenter = native
            .presenter
            .take()
            .context("RTV probe did not create WSI")?;
        let totals = presenter.totals;
        sample.print(
            "ABI-present-blit",
            totals.batches,
            totals.gpu,
            totals.record,
            totals.submit_wait,
        );
        println!(
            "oldwolf RTV present probe passed | title image cleared, signaled and blitted | acquire_wall_ms={:.3}",
            presenter.acquire_wall.as_secs_f64() * 1000.0
        );
        drop(presenter);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wait_acquire_follows_own_writer_barriers() {
        use std::ffi::OsStr;
        assert!(!wait_acquire_from(None, true), "own writer barriers on: no extra acquire");
        assert!(wait_acquire_from(None, false), "own writer barriers off: acquire after every wait");
        assert!(!wait_acquire_from(Some(OsStr::new("0")), false));
        assert!(wait_acquire_from(Some(OsStr::new("1")), true));
    }

    #[test]
    fn gpu_lazy_textures_eviction_and_buffer_view_cache() {
        let mut dev_ptr = ptr::null_mut();
        let hr = unsafe { create(ptr::null(), &VERSION, &DEVICE11, &mut dev_ptr) };
        assert_eq!(hr, com::OK, "create Device");
        let device = unsafe { Ref::<Device>::borrow_raw(dev_ptr) }.expect("device ref");
        unsafe { com::release::<Device>(dev_ptr) };
        let dev_raw = (&*device as *const Device).cast_mut().cast();

        // Register a 4096-slot shader-visible view heap and initialize Bindless.
        let heap_storage = vec![0u8; 4096 * 32];
        let heap_start = heap_storage.as_ptr() as u64;
        {
            let mut tables = device.views.lock().unwrap();
            let shared = device.native_queue.lock().unwrap().native.clone();
            tables.native_setup = Some((device.gpu.clone(), shared));
            assert!(tables.register(
                &device,
                heap_start,
                ViewHeapDesc { kind: 0, count: 4096, flags: 1, nodes: 1 },
            ));
        }

        // 1. Create 1,000 placed 512x512 BC7 (8 mips, ~352 KiB each = ~352 MiB eager) SRVs.
        let before_img_bytes = device.gpu.allocation_bytes(crate::gpu::AllocationKind::Image);
        let desc = ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 512,
            height: 512,
            depth_or_array_size: 1,
            mip_levels: 8,
            format: 98, // BC7_UNORM
            sample_count: 1,
            sample_quality: 0,
            layout: 0x105,
            flags: 0,
        };
        let placeholder_2d = device.placeholders.get(vk::ImageViewType::TYPE_2D, false);
        for k in 0..1000u64 {
            let fake_addr = 0x1_0000_0000u64 + k * 0x10_0000;
            let mut srv_words = [0u32; 16];
            srv_words[0] = 98; // BC7_UNORM
            srv_words[1] = 4;  // TEXTURE2D
            srv_words[2] = 5768; // default component mapping
            srv_words[4] = 0;  // most detailed mip
            srv_words[5] = 8;  // mip levels
            srv_words[10] = fake_addr as u32;
            srv_words[11] = (fake_addr >> 32) as u32;
            unsafe {
                descriptors::create_placed_srv(dev_raw, &desc, srv_words.as_ptr(), heap_start + k * 32);
            }
        }
        let after_create_bytes = device.gpu.allocation_bytes(crate::gpu::AllocationKind::Image);
        assert_eq!(
            after_create_bytes, before_img_bytes,
            "1,000 lazy placed BC7 SRVs must allocate 0 bytes of Vulkan image memory"
        );

        // Verify all 1,000 views hold the valid 1x1 2D placeholder.
        descriptors::settle(&device);
        let mut sample_views = Vec::new();
        {
            let tables = device.views.lock().unwrap();
            for k in 0..20u64 {
                let Some(descriptors::Slot::Image(v)) = tables.view(heap_start + k * 32) else {
                    panic!("missing placed SRV {k}");
                };
                assert_eq!(v.handle(), placeholder_2d, "unmaterialized view must use 2D placeholder");
                assert!(!v.is_resident());
                sample_views.push(v.clone());
            }
        }

        // 2. Materialize 20 textures: first 10 cold (frame 1), last 10 hot (frame 100).
        let (_, vram_ty) = device.gpu.primary_vram().expect("RX 580 VRAM type");
        let free_before_mat = device.gpu.image_pool_free_bytes(vram_ty);
        let mut mat_bytes = 0u64;
        for (i, v) in sample_views.iter().enumerate() {
            let (img, handle, changed) = v.materialize_view().expect("materialize BC7");
            assert!(changed);
            assert_ne!(handle, placeholder_2d);
            assert!(v.is_resident());
            assert!(img.memory_bytes() >= 300_000);
            mat_bytes += img.memory_bytes();
            let tex = v.placed.as_ref().unwrap();
            tex.touch(if i < 10 { 1 } else { 100 });
            let mut tables = device.views.lock().unwrap();
            tables.note_resident(v);
            if let Some(b) = &mut tables.bindless {
                b.rebind_view(v);
            }
            tables.flush();
        }
        let free_after_mat = device.gpu.image_pool_free_bytes(vram_ty);
        let used_delta = free_before_mat.saturating_sub(free_after_mat);
        assert!(used_delta >= 20 * 300_000, "pool free delta={used_delta} mat_bytes={mat_bytes}");

        // 3. Evict cold textures under a tight budget cap (1 byte cap forces eviction of all cold >= 60 frames).
        let (evicted, freed) = bindless::evict_cold_inner(&device, 100, 0, true, Some(1));
        assert_eq!(evicted, 10, "only the 10 cold textures must be evicted");
        assert!(freed >= 10 * 300_000, "freed bytes={freed}");
        // The descriptors that were replaced keep the images until the batch
        // after the eviction is done. There is none here, so it is now.
        let kept = {
            let tables = device.views.lock().unwrap();
            let shared = tables.bindless.as_ref().unwrap().shared.clone();
            std::mem::take(&mut shared.lock().unwrap().retired)
        };
        drop(kept);
        let free_after_evict = device.gpu.image_pool_free_bytes(vram_ty);
        assert!(
            free_after_evict >= free_after_mat + freed,
            "evicted bytes must immediately return to ImagePool (after_mat={free_after_mat}, after_evict={free_after_evict}, freed={freed})"
        );
        for (i, v) in sample_views.iter().enumerate() {
            if i < 10 {
                assert!(!v.is_resident(), "cold texture {i} must be evicted");
                assert_eq!(v.handle(), placeholder_2d, "evicted view {i} must revert to placeholder");
            } else {
                assert!(v.is_resident(), "hot texture {i} must remain resident");
                assert_ne!(v.handle(), placeholder_2d);
            }
        }
        // Re-materializing an evicted texture succeeds cleanly.
        let (_, new_handle, changed) = sample_views[0].materialize_view().expect("re-materialize evicted texture");
        assert!(changed && new_handle != placeholder_2d && sample_views[0].is_resident());

        // 4. Verify Bindless VkBufferView cache deduplicates identical typed buffer writes.
        let buf = Arc::new(Buffer::new(&device.gpu, 4096, Placement::Mapped).unwrap());
        {
            let mut tables = device.views.lock().unwrap();
            let b = tables.bindless.as_mut().unwrap();
            for s in 2000..2100u32 {
                b.own(|b, out| b.write(out, s, 0, &descriptors::Slot::Null, Some((buf.clone(), 0, 4096, 4, 42, false))));
            }
            b.flush();
            assert_eq!(b.buffer_view_cache_len(), 1, "100 identical typed buffer writes must reuse 1 VkBufferView");
        }

        eprintln!(
            "OW3D3_LAZY_TEST | 1000_views_img_bytes_delta=0 materialized_20_kib={} evicted_cold=10 freed_kib={} pool_reclaimed_kib={} buffer_view_cache=1/100",
            mat_bytes >> 10,
            freed >> 10,
            (free_after_evict - free_after_mat) >> 10,
        );
        drop(heap_storage);
    }

    /// Verifies 20 consecutive live resolution changes: on every step, old
    /// render targets (held by RTVs, SRVs, Authored tokens/standing cells, and
    /// Bindless slots) are destroyed BEFORE the new targets are allocated, and
    /// live image count and Vulkan image memory return cleanly to initial baseline.
    #[test]
    fn idle_targets_go_the_dead_ones_first_and_not_all_at_once() {
        const MIB: u64 = 1 << 20;
        let target = |from: u64, last: u64, rests: bool, mib: u64| IdleTarget { from: from * MIB, end: (from + mib) * MIB, last, rests, bytes: mib * MIB };
        let small = IdleTarget { from: 900 * MIB, end: 900 * MIB + 4096, last: 0, rests: true, bytes: 4096 };
        let all = [
            target(0, 100, false, 8),    // in use
            target(0, 99, false, 8),     // of the same frames, under the one above
            target(100, 60, true, 200),  // rests
            target(400, 95, false, 200), // nobody used it for 10 s
            target(700, 97, false, 64),  // not long enough
            target(800, 90, true, 40),   // rests, and a newer one lies there
            target(800, 100, false, 40), // the newer one
            small,
        ];
        assert_eq!(choose_idle_targets(&all, 100, u64::MAX), [5, 2, 3]);
        assert_eq!(choose_idle_targets(&all, 100, 100 * MIB), [5, 2], "no more than it takes");
        assert_eq!(choose_idle_targets(&all, 100, 1), [5]);
        assert!(choose_idle_targets(&all[..2], 100, u64::MAX).is_empty(), "a report began between two of one frame");
    }

    /// A target gives its image back while nobody uses it. Drawn into again it has
    /// a new one, and the view the title made long ago shows that one.
    #[test]
    fn gpu_a_target_that_gave_its_image_back_comes_back_in_its_views() {
        let mut dev_ptr = ptr::null_mut();
        let hr = unsafe { create(ptr::null(), &VERSION, &DEVICE11, &mut dev_ptr) };
        assert_eq!(hr, com::OK, "create Device");
        let device = unsafe { Ref::<Device>::borrow_raw(dev_ptr) }.expect("device ref");
        unsafe { com::release::<Device>(dev_ptr) };
        let dev_raw = (&*device as *const Device).cast_mut().cast();
        let heap_storage = vec![0u8; 64 * 32];
        let heap = heap_storage.as_ptr() as u64;
        {
            let mut tables = device.views.lock().unwrap();
            let shared = device.native_queue.lock().unwrap().native.clone();
            tables.native_setup = Some((device.gpu.clone(), shared));
            assert!(tables.register(&device, heap, ViewHeapDesc { kind: 0, count: 64, flags: 1, nodes: 1 }));
        }
        let rtv = 0x7100_0000u64;
        for i in 0..2 {
            device.rtvs.lock().unwrap().insert(rtv + i * RTV_SIZE, None);
        }
        let make = |i: u64| {
            let desc = ResourceDesc {
                dimension: 3, alignment: 0, width: 1024, height: 1024, depth_or_array_size: 1, mip_levels: 1,
                format: 28, sample_count: 1, sample_quality: 0, layout: 0, flags: 1,
            };
            let allocation = device.address_image_allocation(0x5_0000_0000 + i * 0x100_0000, desc, 4 << 20);
            let Allocation::GuestImage { state, .. } = &allocation else { unreachable!() };
            let state = state.clone();
            state.hold();
            let raw = Ref::new(Resource {
                header: Header::new(&RESOURCE_METHODS),
                device: device.clone(),
                desc,
                heap: HeapProperties { kind: 1, cpu_pages: 0, pool: 1, creation_nodes: 1, visible_nodes: 1 },
                heap_flags: 0,
                allocation,
                _logical_range: None,
            }).into_raw();
            unsafe {
                descriptors::update_attachment(dev_raw, raw, ptr::null(), rtv + i * RTV_SIZE, false);
                let _ = descriptors::lookup_attachment(&device, rtv + i * RTV_SIZE).expect("resolve RTV");
                descriptors::shader_view(dev_raw, raw, ptr::null(), heap + i * 32);
            }
            (raw, state)
        };
        let (idle, idle_state) = make(0);
        let (used, used_state) = make(1);
        descriptors::settle(&device);
        let view = |state: &Arc<GuestImageState>| {
            let ptr = Some(Arc::as_ptr(state).addr());
            let mut views = descriptors::live_image_views(&device);
            views.retain(|view| view.resource.guest_state_ptr() == ptr);
            assert_eq!(views.len(), 1);
            views.remove(0)
        };
        let (idle_view, used_view) = (view(&idle_state), view(&used_state));
        assert!(idle_view.is_resident() && used_view.is_resident());
        let was = Arc::downgrade(&idle_view.installed_view().unwrap().image);

        let look = LOOK.fetch_add(40, Ordering::Relaxed) + 40;
        used_state.touch_attachment(None);
        assert_eq!(used_state.last_use(), look);
        let (images, bytes) = device.reclaim_resting_targets_idle(true);
        assert!(images == 1 && bytes >= 4 << 20, "{images} {bytes}");
        assert!(!idle_view.is_resident() && used_view.is_resident());
        assert!(was.upgrade().is_none(), "its memory is free");
        assert_eq!(device.reclaim_resting_targets_idle(true), (0, 0), "nothing left that nobody uses");

        // The title draws into it again.
        let attachment = descriptors::lookup_attachment(&device, rtv).expect("resolve once more");
        assert!(!idle_view.is_resident());
        device.show_targets_again();
        let shown = idle_view.installed_view().expect("an image");
        assert!(idle_view.is_resident() && idle_view.handle() == shown.handle);
        assert!(Arc::ptr_eq(&shown.image, attachment.image_arc()), "the one that is drawn into");

        // And the same when a shader is the first to want it, with recordings about.
        drop((shown, attachment));
        LOOK.fetch_add(40, Ordering::Relaxed);
        used_state.touch_attachment(None);
        assert_eq!(device.reclaim_resting_targets_idle(false).0, 1);
        assert!(!idle_view.is_resident());
        idle_state.sampled(&device.gpu);
        device.show_targets_again();
        assert!(idle_view.is_resident());
        unsafe { device.gpu.device.device_wait_idle() }.unwrap();
        drop((idle_view, used_view, idle_state, used_state));
        unsafe {
            resource_release(idle);
            resource_release(used);
        }
    }

    #[test]
    fn live_rescale_20_changes_reclaims_old_targets_before_new() {
        let mut dev_ptr = ptr::null_mut();
        let hr = unsafe { create(ptr::null(), &VERSION, &DEVICE11, &mut dev_ptr) };
        assert_eq!(hr, com::OK, "create Device");
        let device = unsafe { Ref::<Device>::borrow_raw(dev_ptr) }.expect("device ref");
        unsafe { com::release::<Device>(dev_ptr) };
        let dev_raw = (&*device as *const Device).cast_mut().cast();

        // Register a shader-visible SRV/UAV heap and an RTV descriptor heap.
        let heap_storage = vec![0u8; 512 * 32];
        let heap_start = heap_storage.as_ptr() as u64;
        {
            let mut tables = device.views.lock().unwrap();
            let shared = device.native_queue.lock().unwrap().native.clone();
            tables.native_setup = Some((device.gpu.clone(), shared));
            assert!(tables.register(
                &device,
                heap_start,
                ViewHeapDesc { kind: 0, count: 512, flags: 1, nodes: 1 },
            ));
        }
        let rtv_base = 0x7000_0000u64;
        {
            let mut rtvs = device.rtvs.lock().unwrap();
            for i in 0..16u64 {
                rtvs.insert(rtv_base + i * RTV_SIZE, None);
            }
        }

        device.gpu.trim_memory_blocks();
        let base_live_allocs = device.gpu.allocation_live(crate::gpu::AllocationKind::Image);
        let base_live_bytes = device.gpu.allocation_bytes(crate::gpu::AllocationKind::Image);
        assert_eq!(device.active_target_stats(), (0, 0));

        // 20 consecutive resolution changes across all allowed scales, ending back at 1280x720.
        let sizes: [(u64, u32); 20] = [
            (1280, 720), (960, 540), (640, 360), (384, 216), (1408, 792),
            (1920, 1080), (1280, 720), (640, 360), (1408, 792), (960, 540),
            (384, 216), (1920, 1080), (1280, 720), (960, 540), (1408, 792),
            (640, 360), (384, 216), (1920, 1080), (960, 540), (1280, 720),
        ];

        const TARGETS_PER_SET: usize = 6;
        let mut current_targets: Vec<This> = Vec::new();
        let mut prev_bytes = 0u64;
        let mut total_purged_images = 0u64;
        let mut total_purged_bytes = 0u64;
        let mut peak_live_bytes = base_live_bytes;

        crate::title_look::set_remaking_for_test(true);

        for (step, &(w, h)) in sizes.iter().enumerate() {
            // 1. Release all old targets via COM Release (leaves stale RTVs, SRVs, Bindless slots behind!).
            for raw in current_targets.drain(..) {
                unsafe { resource_release(raw) };
            }
            if step > 0 {
                assert!(
                    device.has_gone_resident_targets(),
                    "step {step}: releasing old targets must arm gone_resident_targets"
                );
            }

            // 2. Create new target resources for the new resolution.
            // The very first materialization (via CreateSRV / try_image) must automatically
            // trigger reclaim_gone_targets BEFORE allocating the new Vulkan image!
            let base_addr = 0x2_0000_0000u64 + (step as u64 + 1) * 0x1000_0000;
            let mut next_targets = Vec::with_capacity(TARGETS_PER_SET);
            for i in 0..TARGETS_PER_SET {
                let desc = ResourceDesc {
                    dimension: 3,
                    alignment: 0,
                    width: w,
                    height: h,
                    depth_or_array_size: 1,
                    mip_levels: 1,
                    format: 28, // R8G8B8A8_UNORM
                    sample_count: 1,
                    sample_quality: 0,
                    layout: 0,
                    flags: 1, // ALLOW_RENDER_TARGET
                };
                let bytes = w * u64::from(h) * 4;
                let allocation = device.address_image_allocation(base_addr + (i as u64) * 0x200_0000, desc, bytes);
                if let Allocation::GuestImage { state, .. } = &allocation {
                    state.hold();
                }
                let res = Ref::new(Resource {
                    header: Header::new(&RESOURCE_METHODS),
                    device: device.clone(),
                    desc,
                    heap: HeapProperties {
                        kind: 1,
                        cpu_pages: 0,
                        pool: 1,
                        creation_nodes: 1,
                        visible_nodes: 1,
                    },
                    heap_flags: 0,
                    allocation,
                    _logical_range: None,
                });
                let raw = res.into_raw();

                // Before the first new target materializes on step > 0, check that
                // creating its SRV (which calls try_image -> reclaim_before_materialize)
                // purges ALL old targets first!
                let rtv_handle = rtv_base + ((step % 2) * TARGETS_PER_SET + i) as u64 * RTV_SIZE;
                let srv_handle = heap_start + (((step % 4) * TARGETS_PER_SET + i) as u64) * 32;
                unsafe {
                    descriptors::update_attachment(dev_raw, raw, ptr::null(), rtv_handle, false);
                    let _ = descriptors::lookup_attachment(&device, rtv_handle).expect("resolve RTV");
                    descriptors::shader_view(dev_raw, raw, ptr::null(), srv_handle);
                }
                descriptors::settle(&device);
                if step > 0 && i == 0 {
                    assert!(
                        !device.has_gone_resident_targets(),
                        "step {step}: gone old targets must be destroyed before first new target finishes"
                    );
                    let (active_n, _) = device.active_target_stats();
                    assert_eq!(
                        active_n, 1,
                        "step {step}: only the 1 newly created target may be live (all {TARGETS_PER_SET} old ones must be gone)"
                    );
                }
                next_targets.push(raw);
            }

            let (active_n, active_b) = device.active_target_stats();
            assert_eq!(active_n, TARGETS_PER_SET as u64, "step {step}: exact target count");
            assert!(active_b > 0, "step {step}: active target bytes > 0");
            if step > 0 {
                total_purged_images += TARGETS_PER_SET as u64;
                total_purged_bytes += prev_bytes;
            }
            prev_bytes = active_b;
            let cur_live_bytes = device.gpu.allocation_bytes(crate::gpu::AllocationKind::Image);
            peak_live_bytes = peak_live_bytes.max(cur_live_bytes);
            current_targets = next_targets;
        }

        // Release the final set and reclaim, verifying exact return to initial baseline!
        for raw in current_targets.drain(..) {
            unsafe { resource_release(raw) };
        }
        let (final_purged_n, final_purged_b) = device.reclaim_gone_targets("test final");
        crate::title_look::set_remaking_for_test(false);

        assert_eq!(final_purged_n, TARGETS_PER_SET as u64);
        assert_eq!(final_purged_b, prev_bytes);
        total_purged_images += final_purged_n;
        total_purged_bytes += final_purged_b;

        let end_live_allocs = device.gpu.allocation_live(crate::gpu::AllocationKind::Image);
        let end_live_bytes = device.gpu.allocation_bytes(crate::gpu::AllocationKind::Image);
        let (end_active_n, end_active_b) = device.active_target_stats();
        let lingering_rtvs = device
            .rtvs
            .lock()
            .unwrap()
            .values()
            .filter(|slot| slot.is_some())
            .count();

        assert_eq!(end_active_n, 0, "no active targets may remain");
        assert_eq!(end_active_b, 0, "no active target bytes may remain");
        assert_eq!(lingering_rtvs, 0, "no stale RTVs may remain");
        assert_eq!(
            end_live_allocs, base_live_allocs,
            "Vulkan Image allocation count must return to baseline (base={base_live_allocs}, end={end_live_allocs})"
        );
        assert_eq!(
            end_live_bytes, base_live_bytes,
            "Vulkan Image allocation bytes must return to baseline (base={base_live_bytes}, end={end_live_bytes})"
        );

        eprintln!(
            "LIVE_RESCALE_20_TEST | steps=20 purged_images={total_purged_images} purged_mib={} base_bytes={base_live_bytes} peak_mib={} end_bytes={end_live_bytes} base_allocs={base_live_allocs} end_allocs={end_live_allocs}",
            total_purged_bytes >> 20,
            peak_live_bytes >> 20,
        );
        drop(heap_storage);
    }

    /// Verifies that when a recorded-but-unsubmitted command list still holds a
    /// live reference to an old render target during a resolution change
    /// (`drop_retired_now = false`), its Vulkan image and image views remain
    /// alive in `bindless.shared.retired` until that pending list finishes, and
    /// are destroyed completely once retired.
    #[test]
    fn live_rescale_defers_destroy_while_recorded_list_unsubmitted() {
        let mut dev_ptr = ptr::null_mut();
        let hr = unsafe { create(ptr::null(), &VERSION, &DEVICE11, &mut dev_ptr) };
        assert_eq!(hr, com::OK, "create Device");
        let device = unsafe { Ref::<Device>::borrow_raw(dev_ptr) }.expect("device ref");
        unsafe { com::release::<Device>(dev_ptr) };
        let dev_raw = (&*device as *const Device).cast_mut().cast();

        let heap_storage = vec![0u8; 256 * 32];
        let heap_start = heap_storage.as_ptr() as u64;
        {
            let mut tables = device.views.lock().unwrap();
            let shared = device.native_queue.lock().unwrap().native.clone();
            tables.native_setup = Some((device.gpu.clone(), shared));
            assert!(tables.register(
                &device,
                heap_start,
                ViewHeapDesc { kind: 0, count: 256, flags: 1, nodes: 1 },
            ));
        }
        let rtv_handle = 0x7100_0000u64;
        device.rtvs.lock().unwrap().insert(rtv_handle, None);

        device.gpu.trim_memory_blocks();
        let base_allocs = device.gpu.allocation_live(crate::gpu::AllocationKind::Image);
        let base_bytes = device.gpu.allocation_bytes(crate::gpu::AllocationKind::Image);

        let desc = ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 1280,
            height: 720,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 1,
        };
        let allocation = device.address_image_allocation(0x3_0000_0000, desc, 1280 * 720 * 4);
        if let Allocation::GuestImage { state, .. } = &allocation {
            state.hold();
        }
        let res = Ref::new(Resource {
            header: Header::new(&RESOURCE_METHODS),
            device: device.clone(),
            desc,
            heap: HeapProperties { kind: 1, cpu_pages: 0, pool: 1, creation_nodes: 1, visible_nodes: 1 },
            heap_flags: 0,
            allocation,
            _logical_range: None,
        });
        let raw = res.into_raw();

        let srv_handle = heap_start;
        unsafe {
            descriptors::update_attachment(dev_raw, raw, ptr::null(), rtv_handle, false);
            let _ = descriptors::lookup_attachment(&device, rtv_handle).expect("resolve RTV");
            descriptors::shader_view(dev_raw, raw, ptr::null(), srv_handle);
        }
        descriptors::settle(&device);

        // Grab weak refs to the backing Image and OwnedImageView to prove they stay
        // alive while an unsubmitted recorded list is pending, and drop afterwards.
        let (weak_img, weak_ov) = {
            let tables = device.views.lock().unwrap();
            let Some(descriptors::Slot::Image(v)) = tables.view(srv_handle) else {
                panic!("missing SRV");
            };
            let ov = v.installed_view().expect("installed OwnedImageView");
            (Arc::downgrade(&ov.image), Arc::downgrade(&ov))
        };
        assert_eq!(device.active_target_stats().0, 1);

        // Title releases the old target, then live rescale runs while an unsubmitted
        // recorded command list is still pending (`drop_retired_now = false`).
        unsafe { resource_release(raw) };
        let (purged_n, purged_b) = device.reclaim_gone_targets_idle("unsubmitted list pending", false);
        assert_eq!(purged_n, 1);
        assert!(purged_b > 0);

        // Descriptors/rtvs/address_images are unbound immediately, BUT the VkImage &
        // VkImageView MUST STILL BE ALIVE in `bindless.shared.retired`!
        assert_eq!(device.active_target_stats().0, 0);
        assert!(device.rtvs.lock().unwrap().get(&rtv_handle).unwrap().is_none());
        assert!(weak_img.upgrade().is_some(), "VkImage must stay alive while unsubmitted list is pending");
        assert!(weak_ov.upgrade().is_some(), "VkImageView must stay alive while unsubmitted list is pending");

        // Now simulate the unsubmitted list completing on the GPU and retiring its views.
        let retired = {
            let tables = device.views.lock().unwrap();
            let shared = tables.bindless.as_ref().unwrap().shared.clone();
            std::mem::take(&mut shared.lock().unwrap().retired)
        };
        assert!(!retired.is_empty(), "retired list must hold the deferred image/views");
        drop(retired);
        device.gpu.trim_memory_blocks();

        assert!(weak_img.upgrade().is_none(), "VkImage must be destroyed once pending list retires");
        assert!(weak_ov.upgrade().is_none(), "VkImageView must be destroyed once pending list retires");
        assert_eq!(device.gpu.allocation_live(crate::gpu::AllocationKind::Image), base_allocs);
        assert_eq!(device.gpu.allocation_bytes(crate::gpu::AllocationKind::Image), base_bytes);

        eprintln!(
            "LIVE_RESCALE_UNSUBMITTED_LIST_TEST | deferred_alive=true retired_freed=true base_bytes={base_bytes} end_bytes={}",
            device.gpu.allocation_bytes(crate::gpu::AllocationKind::Image)
        );
        drop(heap_storage);
    }

    #[test]
    fn gpu_shared_pipeline_cache_speedup() {
        let gpu = Gpu::open().expect("open RX 580");
        let dir = std::path::Path::new(
            r"C:\gold-wolf\oldwolf-special-target\dump-gfx-06",
        );
        let mut spirvs = Vec::new();
        if dir.exists() {
            let mut entries: Vec<_> = std::fs::read_dir(dir)
                .unwrap()
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|e| e == "xbox-dxbc"))
                .collect();
            entries.sort();
            for path in entries {
                if let Ok(bytes) = std::fs::read(&path) {
                    let mut slot = |_: [u32; 4]| 0u32;
                    if let Ok(c) = crate::spirv::lower::compile(&bytes, &mut slot)
                        && c.stage == victory_shader::native::HwStage::Cs
                        && c.words.len() >= 1000
                        && c.words.len() <= 20000
                    {
                        spirvs.push(c.words);
                        if spirvs.len() >= 10 {
                            break;
                        }
                    }
                }
            }
        }
        if spirvs.is_empty() {
            return;
        }
        let shared = bindless::Shared::default();
        let bl = bindless::Bindless::new(&gpu, shared, 4096).unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let cache_path = tmp.path().join("test-native.vkpso");

        let compile_all = |cache: vk::PipelineCache| -> std::time::Duration {
            let t0 = Instant::now();
            for words in &spirvs {
                unsafe {
                    let m = gpu.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None).unwrap();
                    let p = gpu.device.create_compute_pipelines(
                        cache,
                        &[vk::ComputePipelineCreateInfo::default()
                            .stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main"))
                            .layout(bl.layout)],
                        None,
                    ).unwrap()[0];
                    gpu.device.destroy_shader_module(m, None);
                    gpu.device.destroy_pipeline(p, None);
                }
            }
            t0.elapsed()
        };

        let cache1 = crate::pipeline_cache::SharedPipelineCache::open(gpu.clone(), cache_path.clone()).unwrap();
        let cold = compile_all(cache1.handle());
        let saved_bytes = cache1.save().unwrap();
        drop(cache1);

        let cache2 = crate::pipeline_cache::SharedPipelineCache::open(gpu.clone(), cache_path).unwrap();
        let warm = compile_all(cache2.handle());
        drop(cache2);

        eprintln!(
            "OW3D3_PSO_CACHE | shaders={} saved_bytes={} cold_ms={:.2} warm_ms={:.2} speedup={:.2}x",
            spirvs.len(),
            saved_bytes,
            cold.as_secs_f64() * 1000.0,
            warm.as_secs_f64() * 1000.0,
            cold.as_secs_f64() / warm.as_secs_f64().max(1e-9),
        );
    }

    pub(super) fn build_records_copy_spirv() -> Vec<u32> {
        use crate::spirv::words::{Module, Type, op};
        let mut m = Module::new();
        m.capability(1); // Shader
        m.capability(11); // Int64
        m.capability(5347); // PhysicalStorageBufferAddresses

        let void = m.ty(Type::Void);
        let u32t = m.ty(Type::Int(32, false));
        let u64t = m.ty(Type::Int(64, false));
        let uvec2 = m.ty(Type::Vector(u32t, 2));
        let words_st = m.ty_words_struct();

        let psb_st = m.ty(Type::Pointer(5349, words_st)); // PhysicalStorageBuffer
        let psb_u32 = m.ty(Type::Pointer(5349, u32t));

        let k2 = m.const_u32(2);
        let push_arr = m.declare(op::TYPE_ARRAY, &[u32t, k2]);
        m.decorate(push_arr, &[6, 4]);
        let push_st = m.declare(op::TYPE_STRUCT, &[push_arr]);
        m.decorate(push_st, &[2]);
        m.member_decorate(push_st, 0, &[35, 0]);
        let push_ptr = m.ty(Type::Pointer(9, push_st)); // PushConstant
        let push_elem = m.ty(Type::Pointer(9, u32t));
        let push_var = m.variable(push_ptr, 9);

        let rec_ptr = m.ty(Type::Pointer(12, words_st)); // StorageBuffer
        let rec_elem = m.ty(Type::Pointer(12, u32t));
        let rec_var = m.variable(rec_ptr, 12);
        m.decorate(rec_var, &[34, 0]); // DescriptorSet 0
        m.decorate(rec_var, &[33, 0]); // Binding 0
        m.decorate(rec_var, &[24]); // NonWritable

        let fn_ty = m.ty(Type::Function(void));
        let main = m.id();
        let entry = m.id();
        m.emit(op::FUNCTION, &[void, main, 0, fn_ty]);
        m.label(entry);

        let k0 = m.const_u32(0);
        let k1 = m.const_u32(1);
        let k3 = m.const_u32(3);
        let load_rec_addr = |m: &mut Module, slot_id: u32| -> u32 {
            let base = m.value(op::SHIFT_LEFT_LOGICAL, u32t, &[slot_id, k3]);
            let p_lo = m.value(op::ACCESS_CHAIN, rec_elem, &[rec_var, k0, base]);
            let lo = m.value(op::LOAD, u32t, &[p_lo]);
            let i_hi = m.value(op::I_ADD, u32t, &[base, k1]);
            let p_hi = m.value(op::ACCESS_CHAIN, rec_elem, &[rec_var, k0, i_hi]);
            let hi = m.value(op::LOAD, u32t, &[p_hi]);
            let pair = m.value(op::COMPOSITE_CONSTRUCT, uvec2, &[lo, hi]);
            m.value(op::BITCAST, u64t, &[pair])
        };

        let p0 = m.value(op::ACCESS_CHAIN, push_elem, &[push_var, k0, k0]);
        let src_slot = m.value(op::LOAD, u32t, &[p0]);
        let p1 = m.value(op::ACCESS_CHAIN, push_elem, &[push_var, k0, k1]);
        let dst_slot = m.value(op::LOAD, u32t, &[p1]);

        let src_addr = load_rec_addr(&mut m, src_slot);
        let src_ptr = m.value(op::CONVERT_U_TO_PTR, psb_st, &[src_addr]);
        let src_w0 = m.value(op::ACCESS_CHAIN, psb_u32, &[src_ptr, k0, k0]);
        let val = m.id();
        m.emit(op::LOAD, &[u32t, val, src_w0, 2, 4]); // Aligned 4

        let dst_addr = load_rec_addr(&mut m, dst_slot);
        let dst_ptr = m.value(op::CONVERT_U_TO_PTR, psb_st, &[dst_addr]);
        let dst_w0 = m.value(op::ACCESS_CHAIN, psb_u32, &[dst_ptr, k0, k0]);
        m.emit(op::STORE, &[dst_w0, val, 2, 4]); // Aligned 4

        m.emit(op::RETURN, &[]);
        m.emit(op::FUNCTION_END, &[]);
        m.entry_point(5, main, "main", &[push_var, rec_var]); // GLCompute
        m.execution_mode(main, &[17, 1, 1, 1]); // LocalSize 1 1 1
        m.finish(5348, 1) // PhysicalStorageBuffer64, GLSL450
    }

    /// Cost of one descriptor the title copied over a table slot. World frames
    /// do ~145,000 of these (fps29 `descriptor_probes_miss_hit`).
    #[test]
    #[ignore = "offline benchmark, run alone with OLDWOLF_COPY_BACKING=1"]
    fn descriptor_sync_cost() {
        assert!(crate::copy_backing::enabled(), "set OLDWOLF_COPY_BACKING=1");
        let mut dev_ptr = ptr::null_mut();
        assert_eq!(unsafe { create(ptr::null(), &VERSION, &DEVICE11, &mut dev_ptr) }, com::OK);
        let device = unsafe { Ref::<Device>::borrow_raw(dev_ptr) }.expect("device ref");
        unsafe { com::release::<Device>(dev_ptr) };
        let dev_raw: This = (&*device as *const Device).cast_mut().cast();
        const COUNT: u64 = 16384;
        const KINDS: u64 = 256;
        let mut gpu_heap = vec![0u8; COUNT as usize * 32];
        let mut cpu_heap = vec![0u8; 2 * KINDS as usize * 32];
        let gpu_start = gpu_heap.as_mut_ptr() as u64;
        let cpu_start = cpu_heap.as_mut_ptr() as u64;
        let shared = device.native_queue.lock().unwrap().native.clone();
        {
            let mut tables = device.views.lock().unwrap();
            tables.native_setup = Some((device.gpu.clone(), shared.clone()));
            for (start, count, flags) in [(gpu_start, COUNT, 1), (cpu_start, 2 * KINDS, 0)] {
                assert!(tables.register(&device, start, ViewHeapDesc { kind: 0, count: count as u32, flags, nodes: 1 }));
            }
        }
        let desc = ResourceDesc {
            dimension: 3, alignment: 0, width: 512, height: 512, depth_or_array_size: 1, mip_levels: 8,
            format: 98, sample_count: 1, sample_quality: 0, layout: 0x105, flags: 0,
        };
        let constants = vec![1u8; KINDS as usize * 256 + 256];
        let first_constant = (constants.as_ptr() as u64).next_multiple_of(256);
        for k in 0..KINDS {
            let address = 0x1_0000_0000u64 + k * 0x10_0000;
            let mut srv = [0u32; 16];
            (srv[0], srv[1], srv[2], srv[5]) = (98, 4, 5768, 8);
            (srv[10], srv[11]) = (address as u32, (address >> 32) as u32);
            let at = first_constant + k * 256;
            let cbv = [at as u32, (at >> 32) as u32, 256u32];
            unsafe {
                descriptors::create_placed_srv(dev_raw, &desc, srv.as_ptr(), cpu_start + k * 32);
                descriptors::constant(dev_raw, cbv.as_ptr(), cpu_start + (KINDS + k) * 32);
            }
        }
        for (name, from) in [("texture", 0), ("constant", KINDS)] {
            let (mut miss, mut flush, mut hit) = (Duration::ZERO, Duration::ZERO, Duration::ZERO);
            const ROUNDS: u64 = 8;
            for round in 0..ROUNDS + 1 {
                for slot in 0..COUNT {
                    let source = cpu_start + (from + (slot * 7 + round * 13) % KINDS) * 32;
                    unsafe { ptr::copy_nonoverlapping(source as *const u8, (gpu_start + slot * 32) as *mut u8, 32) };
                }
                let mut views = device.views.lock().unwrap();
                let start = Instant::now();
                for slot in 0..COUNT {
                    views.sync(&device, gpu_start + slot * 32);
                }
                let synced = Instant::now();
                views.flush();
                let flushed = Instant::now();
                drop(views);
                let views = device.views.read().unwrap();
                let reading = Instant::now();
                let fresh = (0..COUNT).filter(|slot| views.fresh_meta(gpu_start + slot * 32, false).is_some()).count();
                let read = reading.elapsed();
                assert_eq!(fresh as u64, COUNT);
                shared.lock().unwrap().retired.clear();
                // The first round fills empty slots.
                if round != 0 {
                    miss += synced - start;
                    flush += flushed - synced;
                    hit += read;
                }
            }
            let each = |time: Duration| time.as_nanos() as f64 / (COUNT * ROUNDS) as f64;
            println!("descriptor cost | {name} changed={:.0}ns flush={:.0}ns unchanged={:.0}ns", each(miss), each(flush), each(hit));
        }
        let mut tables = device.views.lock().unwrap();
        tables.unregister(gpu_start);
        tables.unregister(cpu_start);
    }

    /// One batch of commands that share textures, prepared per command (old)
    /// and once per batch (new): same uploads, barriers and layouts.
    #[test]
    #[ignore = "GPU allocations and timing, run alone with OLDWOLF_COPY_BACKING=1"]
    fn ready_images_are_prepared_once_per_batch() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        assert!(crate::copy_backing::enabled(), "set OLDWOLF_COPY_BACKING=1");
        let mut dev_ptr = ptr::null_mut();
        assert_eq!(unsafe { create(ptr::null(), &VERSION, &DEVICE11, &mut dev_ptr) }, com::OK);
        let device = unsafe { Ref::<Device>::borrow_raw(dev_ptr) }.expect("device ref");
        unsafe { com::release::<Device>(dev_ptr) };
        let dev_raw: This = (&*device as *const Device).cast_mut().cast();
        const COUNT: u64 = 96;
        const SPAN: u64 = 1 << 20;
        const COMMANDS: usize = 64;
        let texels = unsafe {
            VirtualAlloc(ptr::null(), (2 * COUNT * SPAN) as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as u64;
        assert_ne!(texels, 0);
        crate::copy_backing::write_watch::register_private(texels as usize, (2 * COUNT * SPAN) as usize);
        let mut gpu_heap = vec![0u8; 2 * COUNT as usize * 32];
        let mut cpu_heap = vec![0u8; 2 * COUNT as usize * 32];
        let (gpu_start, cpu_start) = (gpu_heap.as_mut_ptr() as u64, cpu_heap.as_mut_ptr() as u64);
        {
            let mut tables = device.views.lock().unwrap();
            let shared = device.native_queue.lock().unwrap().native.clone();
            tables.native_setup = Some((device.gpu.clone(), shared));
            for (start, flags) in [(gpu_start, 1), (cpu_start, 0)] {
                assert!(tables.register(&device, start, ViewHeapDesc { kind: 0, count: 2 * COUNT as u32, flags, nodes: 1 }));
            }
        }
        let desc = ResourceDesc {
            dimension: 3, alignment: 0, width: 512, height: 512, depth_or_array_size: 1, mip_levels: 8,
            format: 98, sample_count: 1, sample_quality: 0, layout: 0x105, flags: 0,
        };
        for k in 0..2 * COUNT {
            let address = texels + k * SPAN;
            let mut srv = [0u32; 16];
            (srv[0], srv[1], srv[2], srv[5]) = (98, 4, 5768, 8);
            (srv[10], srv[11]) = (address as u32, (address >> 32) as u32);
            unsafe {
                descriptors::create_placed_srv(dev_raw, &desc, srv.as_ptr(), cpu_start + k * 32);
                ptr::copy_nonoverlapping((cpu_start + k * 32) as *const u8, (gpu_start + k * 32) as *mut u8, 32);
            }
        }
        let mut results = Vec::new();
        // Each path gets textures of its own, so both start without images.
        for (path, reuse) in [(0u64, false), (1, true)] {
            let handles: Vec<u64> = (0..COUNT).map(|k| gpu_start + (path * COUNT + k) * 32).collect();
            let mut batch = descriptors::BatchImages::new(reuse);
            {
                let mut views = device.views.lock().unwrap();
                for &at in &handles {
                    views.sync(&device, at);
                    let Some(descriptors::Slot::Image(view)) = &views.shader_slot(at) else { panic!("no image slot") };
                    batch.views.insert(at, view.clone());
                }
                views.flush();
            }
            let vk = &device.gpu.device;
            let pool = unsafe {
                vk.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(device.gpu.family), None)
            }.unwrap();
            let cmd = unsafe {
                vk.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))
            }.unwrap()[0];
            unsafe { vk.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()) }.unwrap();
            let mut recording = Recording::new(vk, cmd, vk::PipelineLayout::null(), vk::Pipeline::null(), vk::QueryPool::null());
            let mut initialized = BTreeSet::new();
            let mut kept = Vec::new();
            let mut prepare = |reads: &[u64]| {
                let mut images = bindless::Images::default();
                let mut barriers = Vec::new();
                let start = Instant::now();
                unsafe {
                    images.prepare(&device, reads, &[], 1, cmd, &mut recording, &mut initialized,
                        vk::PipelineStageFlags2::FRAGMENT_SHADER, &[], &mut barriers, Some(&batch), None)
                }.expect("prepare");
                let elapsed = start.elapsed();
                let uploads = images.counts().0;
                kept.push(images);
                (uploads, barriers.len(), elapsed)
            };
            // Workers detile in the background: a texture that is not ready
            // yet must be tried again by every later command.
            let mut first_use = (0, 0);
            let deadline = Instant::now() + Duration::from_secs(20);
            while first_use.0 < COUNT as usize && Instant::now() < deadline {
                let (uploads, barriers, _) = prepare(&handles);
                first_use = (first_use.0 + uploads, first_use.1 + barriers);
                std::thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(first_use.0, COUNT as usize, "every texture uploads exactly once");
            let mut rest = Duration::ZERO;
            for command in 0..COMMANDS {
                let first = command * (COUNT as usize / 2) / COMMANDS;
                let (uploads, barriers, elapsed) = prepare(&handles[first..first + COUNT as usize / 2]);
                assert_eq!((uploads, barriers), (0, 0), "a ready image needs nothing more");
                rest += elapsed;
            }
            println!("ready images | reuse={reuse} {:.2} us per command of {} textures", rest.as_secs_f64() * 1e6 / COMMANDS as f64, COUNT / 2);
            for at in &handles {
                assert!(batch.views[at].resident_image().is_some_and(|image| initialized.contains(&image.image)));
            }
            results.push(first_use);
            unsafe {
                vk.end_command_buffer(cmd).unwrap();
                drop(kept);
                vk.destroy_command_pool(pool, None);
            }
        }
        assert_eq!(results[0], results[1], "uploads and barriers of the whole batch");
        let mut tables = device.views.lock().unwrap();
        tables.unregister(gpu_start);
        tables.unregister(cpu_start);
    }

    /// Core memory textures: the GPU detiles straight from the section the
    /// title wrote (no CPU copy), and the image matches the old path's image
    /// byte for byte. A CPU write to the texels faults once, marks the
    /// texture, and the next use detiles the new bytes; an unchanged texture
    /// uploads nothing.
    #[test]
    #[ignore = "GPU, run alone with OLDWOLF_COPY_BACKING=1"]
    fn gpu_core_texture_detile_matches_old_path() {
        use windows_sys::Win32::{
            Foundation::INVALID_HANDLE_VALUE,
            System::Memory::{
                CreateFileMappingW, FILE_MAP_WRITE, MEM_COMMIT, MEM_RESERVE, MapViewOfFile, PAGE_READWRITE,
                SEC_COMMIT, VirtualAlloc,
            },
        };
        assert!(crate::copy_backing::enabled(), "set OLDWOLF_COPY_BACKING=1");
        crate::guest::core_memory::tests::FORCE.with(|f| f.set(true));
        let mut dev_ptr = ptr::null_mut();
        assert_eq!(unsafe { create(ptr::null(), &VERSION, &DEVICE11, &mut dev_ptr) }, com::OK);
        let device = unsafe { Ref::<Device>::borrow_raw(dev_ptr) }.expect("device ref");
        unsafe { com::release::<Device>(dev_ptr) };
        let dev_raw: This = (&*device as *const Device).cast_mut().cast();
        const SPAN: usize = 1 << 20;
        const MIPS: [(u32, u64); 3] = [(256, 65536), (128, 16384), (64, 4096)];

        // Core texels: a pagefile section the title sees at its view.
        let (section, core) = unsafe {
            let handle = CreateFileMappingW(INVALID_HANDLE_VALUE, ptr::null(), PAGE_READWRITE | SEC_COMMIT, 0, SPAN as u32, ptr::null());
            assert!(!handle.is_null());
            let view = MapViewOfFile(handle, FILE_MAP_WRITE, 0, 0, SPAN);
            assert!(!view.Value.is_null());
            (handle, view.Value as u64)
        };
        crate::guest::core_memory::section_opened(section as usize, SPAN as u64, true);
        crate::guest::core_memory::view_mapped(core as usize, SPAN, section as usize, 0);
        // Old-path texels: plain private memory, two textures.
        let private = unsafe { VirtualAlloc(ptr::null(), 2 * SPAN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        assert_ne!(private, 0);
        crate::copy_backing::write_watch::register_private(private as usize, 2 * SPAN);
        let fill = |at: u64, seed: u32| {
            let mut x = seed;
            for i in 0..(SPAN / 4) {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                unsafe { (at as *mut u32).add(i).write_volatile(x) };
            }
        };
        fill(core, 0x1234_5678);
        fill(private, 0x1234_5678);
        fill(private + SPAN as u64, 0x0bad_f00d);

        let mut gpu_heap = vec![0u8; 3 * 32];
        let mut cpu_heap = vec![0u8; 3 * 32];
        let (gpu_start, cpu_start) = (gpu_heap.as_mut_ptr() as u64, cpu_heap.as_mut_ptr() as u64);
        {
            let mut tables = device.views.lock().unwrap();
            let shared = device.native_queue.lock().unwrap().native.clone();
            tables.native_setup = Some((device.gpu.clone(), shared));
            for (start, flags) in [(gpu_start, 1), (cpu_start, 0)] {
                assert!(tables.register(&device, start, ViewHeapDesc { kind: 0, count: 3, flags, nodes: 1 }));
            }
        }
        let desc = ResourceDesc {
            dimension: 3, alignment: 0, width: 256, height: 256, depth_or_array_size: 1, mip_levels: 3,
            format: 98, sample_count: 1, sample_quality: 0, layout: 0x105, flags: 0,
        };
        for (k, address) in [core, private, private + SPAN as u64].into_iter().enumerate() {
            let k = k as u64;
            let mut srv = [0u32; 16];
            (srv[0], srv[1], srv[2], srv[5]) = (98, 4, 5768, 3);
            (srv[10], srv[11]) = (address as u32, (address >> 32) as u32);
            unsafe {
                descriptors::create_placed_srv(dev_raw, &desc, srv.as_ptr(), cpu_start + k * 32);
                ptr::copy_nonoverlapping((cpu_start + k * 32) as *const u8, (gpu_start + k * 32) as *mut u8, 32);
            }
        }
        let handles: Vec<u64> = (0..3).map(|k| gpu_start + k * 32).collect();
        let mut slots = Vec::new();
        {
            let mut views = device.views.lock().unwrap();
            for &at in &handles {
                views.sync(&device, at);
                let Some(descriptors::Slot::Image(view)) = &views.shader_slot(at) else { panic!("no image slot") };
                slots.push((at, view.clone()));
            }
            views.flush();
        }
        let total: u64 = MIPS.iter().map(|&(_, bytes)| bytes).sum();
        let out = Buffer::new(&device.gpu, total, Placement::Mapped).unwrap();
        // One submission per call, as in a frame: a fresh batch and a fresh
        // set of images recorded. Uploads what `reads` need (old-path uploads
        // may take a few tries), then reads back the image of `read`.
        let prepare_ns = std::cell::Cell::new(0u128);
        let run = |reads: &[u64], read: u64| -> (usize, Vec<u8>) {
            let mut batch = descriptors::BatchImages::new(false);
            for (at, view) in &slots {
                batch.views.insert(*at, view.clone());
            }
            let mut initialized = BTreeSet::new();
            let vk = &device.gpu.device;
            let pool = unsafe {
                vk.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(device.gpu.family), None)
            }.unwrap();
            let cmd = unsafe {
                vk.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))
            }.unwrap()[0];
            unsafe { vk.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()) }.unwrap();
            let mut recording = Recording::new(vk, cmd, vk::PipelineLayout::null(), vk::Pipeline::null(), vk::QueryPool::null());
            let mut kept = Vec::new();
            let mut uploads = 0;
            let deadline = Instant::now() + Duration::from_secs(20);
            loop {
                let mut images = bindless::Images::default();
                let mut barriers = Vec::new();
                let started = Instant::now();
                unsafe {
                    images.prepare(&device, reads, &[], 1, cmd, &mut recording, &mut initialized,
                        vk::PipelineStageFlags2::FRAGMENT_SHADER, &[], &mut barriers, Some(&batch), None)
                }.expect("prepare");
                prepare_ns.set(prepare_ns.get() + started.elapsed().as_nanos());
                uploads += images.counts().0;
                kept.push(images);
                let ready = reads.iter().all(|at| {
                    let view = &batch.views[at];
                    view.resident_image().is_some_and(|image| {
                        initialized.contains(&image.image) || !view.placed.as_ref().unwrap().needs_upload()
                    })
                });
                if ready || Instant::now() > deadline {
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            let image = batch.views[&read].resident_image().expect("resident image");
            let mut regions = Vec::new();
            let mut offset = 0;
            for (mip, &(size, bytes)) in MIPS.iter().enumerate() {
                regions.push(vk::BufferImageCopy::default()
                    .buffer_offset(offset)
                    .image_subresource(vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR).mip_level(mip as u32).layer_count(1))
                    .image_extent(vk::Extent3D { width: size, height: size, depth: 1 }));
                offset += bytes;
            }
            unsafe {
                use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
                let barrier = [vk::MemoryBarrier2::default()
                    .src_stage_mask(S::ALL_COMMANDS).src_access_mask(A::MEMORY_WRITE)
                    .dst_stage_mask(S::COPY).dst_access_mask(A::TRANSFER_READ)];
                vk.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier));
                vk.cmd_copy_image_to_buffer(cmd, image.image, vk::ImageLayout::GENERAL, out.handle, &regions);
                let host = [vk::MemoryBarrier2::default()
                    .src_stage_mask(S::COPY).src_access_mask(A::TRANSFER_WRITE)
                    .dst_stage_mask(S::HOST).dst_access_mask(A::HOST_READ)];
                vk.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&host));
                vk.end_command_buffer(cmd).unwrap();
                let fence = vk.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
                let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                vk.queue_submit2(device.gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&commands)], fence).unwrap();
                vk.wait_for_fences(&[fence], true, u64::MAX).unwrap();
                vk.destroy_fence(fence, None);
                // Retire, as the submit thread does once the GPU is done.
                for images in &kept {
                    images.complete();
                }
                let bytes = std::slice::from_raw_parts(out.mapping().unwrap().as_ptr().cast::<u8>(), total as usize).to_vec();
                drop(kept);
                vk.destroy_command_pool(pool, None);
                (uploads, bytes)
            }
        };

        let detiles = crate::guest::core_textures::DETILES.load(std::sync::atomic::Ordering::Relaxed);
        // Warm-up (detile kernel build, scratch) on the third texture, so the
        // timed uploads below are steady-state.
        let _ = run(&handles[2..3], handles[2]);
        // The section's one Vulkan import happens at allocation in the game;
        // do it here too, so the timed core upload is the texture's own cost.
        let import = Instant::now();
        let _imported = crate::guest::core_memory::resolve(&device.gpu, core, 256).expect("section import");
        let import_us = import.elapsed().as_secs_f64() * 1e6;
        prepare_ns.set(0);
        let (_, old) = run(&handles[1..2], handles[1]);
        let old_upload_us = prepare_ns.replace(0) as f64 / 1e3;
        let (uploads, new) = run(&handles[..1], handles[0]);
        let core_upload_us = prepare_ns.replace(0) as f64 / 1e3;
        assert_eq!(uploads, 1, "core texture uploads once");
        assert!(old.iter().any(|&b| b != 0), "old path image has data");
        assert!(old == new, "core detile matches the old path byte for byte");
        let (uploads, again) = run(&handles[..1], handles[0]);
        assert_eq!(uploads, 0, "unchanged core texture uploads nothing");
        assert!(again == new);
        // Bench: the per-use check of an unchanged texture, old vs core.
        const CHECKS: u32 = 100_000;
        let check_ns = |at: usize| {
            let texture = slots[at].1.placed.clone().unwrap();
            let started = Instant::now();
            for _ in 0..CHECKS {
                std::hint::black_box(texture.needs_upload());
            }
            started.elapsed().as_nanos() as f64 / f64::from(CHECKS)
        };
        let (old_check, core_check) = (check_ns(1), check_ns(0));
        println!(
            "core texture bench | section_import_us={import_us:.1} (once per 1 MiB section) first_upload_prepare_us old={old_upload_us:.1} core={core_upload_us:.1} unchanged_check_ns old={old_check:.0} core={core_check:.0}"
        );

        // The title rewrites the texels: one fault, then the next use detiles
        // the new bytes, matching the old path on the same bytes.
        let faults = crate::guest::core_textures::FAULTS.load(std::sync::atomic::Ordering::Relaxed);
        fill(core, 0x0bad_f00d);
        assert_eq!(crate::guest::core_textures::FAULTS.load(std::sync::atomic::Ordering::Relaxed), faults + 1, "one fault per rewrite");
        let (_, old2) = run(&handles[2..3], handles[2]);
        let (uploads, new2) = run(&handles[..1], handles[0]);
        assert_eq!(uploads, 1, "rewritten core texture uploads once more");
        assert!(old2 != old, "second pattern differs");
        assert!(old2 == new2, "re-detile matches the old path on the new bytes");
        let detiled = crate::guest::core_textures::DETILES.load(std::sync::atomic::Ordering::Relaxed) - detiles;
        println!("core texture | bytes={} detiles={detiled} faults=1 match=old_path", old.len());

        drop(slots);
        {
            let mut tables = device.views.lock().unwrap();
            tables.unregister(gpu_start);
            tables.unregister(cpu_start);
        }
        crate::guest::core_memory::view_unmapping(core as usize, SPAN);
        crate::guest::core_memory::tests::FORCE.with(|f| f.set(false));
        // The section stays mapped until the process ends (its import may
        // still be cached by core memory).
        let _ = section;
    }

    /// Cost of rechecking one unchanged descriptor: same frame, next frame,
    /// and after the title mapped memory. Discovery does ~139,000 per world frame.
    #[test]
    #[ignore = "offline benchmark, run alone with OLDWOLF_COPY_BACKING=1"]
    fn descriptor_recheck_cost() {
        assert!(crate::copy_backing::enabled(), "set OLDWOLF_COPY_BACKING=1");
        let mut dev_ptr = ptr::null_mut();
        assert_eq!(unsafe { create(ptr::null(), &VERSION, &DEVICE11, &mut dev_ptr) }, com::OK);
        let device = unsafe { Ref::<Device>::borrow_raw(dev_ptr) }.expect("device ref");
        unsafe { com::release::<Device>(dev_ptr) };
        let dev_raw: This = (&*device as *const Device).cast_mut().cast();
        const COUNT: u64 = 65536;
        const COPIES: u64 = 2048;
        const SPAN: u64 = 65536;
        let mut gpu_heap = vec![0u8; COUNT as usize * 32];
        let mut cpu_heap = vec![0u8; COPIES as usize * 32];
        let gpu_start = gpu_heap.as_mut_ptr() as u64;
        let cpu_start = cpu_heap.as_mut_ptr() as u64;
        let shared = device.native_queue.lock().unwrap().native.clone();
        {
            let mut tables = device.views.lock().unwrap();
            tables.native_setup = Some((device.gpu.clone(), shared.clone()));
            for (start, count, flags) in [(gpu_start, COUNT, 1), (cpu_start, COPIES, 0)] {
                assert!(tables.register(&device, start, ViewHeapDesc { kind: 0, count: count as u32, flags, nodes: 1 }));
            }
        }
        let constants = vec![1u8; (COPIES * SPAN + SPAN) as usize];
        let first = (constants.as_ptr() as u64).next_multiple_of(SPAN);
        for k in 0..COPIES {
            let at = first + k * SPAN;
            let cbv = [at as u32, (at >> 32) as u32, 256u32];
            unsafe { descriptors::constant(dev_raw, cbv.as_ptr(), cpu_start + k * 32) };
        }
        for slot in 0..COUNT {
            let source = cpu_start + (slot * 7 % COPIES) * 32;
            unsafe { ptr::copy_nonoverlapping(source as *const u8, (gpu_start + slot * 32) as *mut u8, 32) };
        }
        // Batches visit slots out of order.
        let order: Vec<u64> = (0..COUNT).map(|i| gpu_start + (i * 40_503 % COUNT) * 32).collect();
        let pass = || {
            let mut views = descriptors::ViewsAccess::new(&device.views, false);
            let start = Instant::now();
            for &at in &order {
                std::hint::black_box(views.meta_static(&device, at));
            }
            start.elapsed().as_nanos() as f64 / COUNT as f64
        };
        let track = || {
            let views = device.views.read().unwrap();
            let mut batch = crate::copy_backing::Batch::default();
            let start = Instant::now();
            for &at in &order {
                views.track_copy_slot(at, false, &mut batch);
            }
            start.elapsed().as_nanos() as f64 / COUNT as f64
        };
        println!("descriptor recheck | fill={:.0}ns", pass());
        for _ in 0..3 {
            let same = pass();
            crate::copy_backing::advance_test_frame();
            let frame = pass();
            crate::guest::advance_test_epoch();
            let epoch = pass();
            println!("descriptor recheck | same={same:.0}ns next_frame={frame:.0}ns mapped={epoch:.0}ns track={:.0}ns", track());
        }
        // Five record threads preparing draws on the shared lock after a mapping.
        for _ in 0..3 {
            crate::guest::advance_test_epoch();
            let start = Instant::now();
            std::thread::scope(|scope| {
                for thread in 0..5usize {
                    let (device, order) = (&device, &order);
                    scope.spawn(move || {
                        let views = device.views.read().unwrap();
                        for i in 0..order.len() {
                            assert!(views.fresh_meta(order[(i + thread * 9973) % order.len()], false).is_some());
                        }
                    });
                }
            });
            println!("descriptor recheck | 5 threads mapped={:.0}ns per slot and thread", start.elapsed().as_nanos() as f64 / COUNT as f64);
        }
        shared.lock().unwrap().retired.clear();
        let mut tables = device.views.lock().unwrap();
        tables.unregister(gpu_start);
        tables.unregister(cpu_start);
    }

    /// The shared (read mode) descriptor path against the exclusive one.
    #[test]
    #[ignore = "run alone with OLDWOLF_COPY_BACKING=1 (the fast path needs it)"]
    fn views_read_mode_matches_exclusive_sync() {
        use descriptors::{Slot, ViewsAccess};
        assert!(crate::copy_backing::enabled(), "set OLDWOLF_COPY_BACKING=1");
        let mut dev_ptr = ptr::null_mut();
        assert_eq!(unsafe { create(ptr::null(), &VERSION, &DEVICE11, &mut dev_ptr) }, com::OK);
        let device = unsafe { Ref::<Device>::borrow_raw(dev_ptr) }.expect("device ref");
        unsafe { com::release::<Device>(dev_ptr) };
        let dev_at = (&*device as *const Device).addr();
        const COUNT: u64 = 4096;
        let mut gpu_heap = vec![0u8; COUNT as usize * 32];
        let mut cpu_heap = vec![0u8; COUNT as usize * 32];
        let gpu_start = gpu_heap.as_mut_ptr() as u64;
        let cpu_start = cpu_heap.as_mut_ptr() as u64;
        {
            let mut tables = device.views.lock().unwrap();
            let shared = device.native_queue.lock().unwrap().native.clone();
            tables.native_setup = Some((device.gpu.clone(), shared));
            for (start, flags) in [(gpu_start, 1), (cpu_start, 0)] {
                assert!(tables.register(&device, start, ViewHeapDesc { kind: 0, count: COUNT as u32, flags, nodes: 1 }));
            }
        }
        // A CBV in the CPU heap, then the title's own memcpy of the record.
        let write = |slot: u64, address: u64| {
            let desc = [address as u32, (address >> 32) as u32, 256u32];
            unsafe {
                descriptors::constant(std::ptr::with_exposed_provenance_mut(dev_at), desc.as_ptr(), cpu_start + slot * 32);
                ptr::copy_nonoverlapping((cpu_start + slot * 32) as *const u8, (gpu_start + slot * 32) as *mut u8, 32);
            }
        };
        let address_of = |views: &descriptors::Tables, at: u64| match &views.shader_slot(at) {
            Some(Slot::Constant { address, .. }) => *address,
            _ => 0,
        };
        let at = gpu_start + 10 * 32;
        assert!(device.views.read().unwrap().fresh_meta(at, true).is_none(), "never observed");
        for address in [0x1_0000_0100u64, 0x1_0000_0200] {
            write(10, address);
            assert!(device.views.read().unwrap().fresh_meta(at, false).is_none(), "changed words must not be fresh");
            let mut first = ViewsAccess::new(&device.views, true);
            let slow = first.meta_static(&device, at);
            assert!(!first.is_shared(), "a changed record takes the exclusive lock");
            assert_eq!(address_of(&first, at), address);
            drop(first);
            let mut second = ViewsAccess::new(&device.views, true);
            let fast = second.meta_static(&device, at);
            assert!(second.is_shared(), "an unchanged record stays on the shared lock");
            drop(second);
            let mut old = ViewsAccess::new(&device.views, false);
            assert_eq!((slow, slow), (fast, old.meta_static(&device, at)));
            assert!(fast.is_some());
        }
        // Observed only speculatively: not enough for a static use.
        write(20, 0x1_0000_0300);
        let at = gpu_start + 20 * 32;
        device.views.lock().unwrap().sync_speculative(&device, at);
        {
            let views = device.views.read().unwrap();
            assert!(views.fresh_meta(at, true).is_some() && views.fresh_meta(at, false).is_none());
        }
        // Five recording threads, each rewriting and preparing its own slots.
        let (shared, exclusive) = (std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0));
        std::thread::scope(|scope| {
            for thread in 0..5u64 {
                let (write, address_of, device, shared, exclusive) = (&write, &address_of, &device, &shared, &exclusive);
                scope.spawn(move || {
                    for round in 0..400u64 {
                        let slots = 100 + thread * 64..100 + thread * 64 + 64;
                        let value = |slot: u64, round: u64| 0x2_0000_0000 + ((slot << 12 | round / 4) << 8);
                        if round % 4 == 0 {
                            slots.clone().for_each(|slot| write(slot, value(slot, round)));
                        }
                        let mut stale = Vec::new();
                        let mut views = ViewsAccess::new(&device.views, true);
                        for slot in slots.clone() {
                            views.sync_or_defer(device, gpu_start + slot * 32, false, &mut stale);
                        }
                        views.finish(device, &stale);
                        if views.is_shared() { shared } else { exclusive }.fetch_add(1, Ordering::Relaxed);
                        for slot in slots {
                            assert_eq!(address_of(&views, gpu_start + slot * 32), value(slot, round));
                        }
                    }
                });
            }
        });
        let counts = (shared.into_inner(), exclusive.into_inner());
        eprintln!("views read mode | shared={} exclusive={}", counts.0, counts.1);
        assert_eq!(counts, (1500, 500), "only the rewrite rounds need the exclusive lock");
        let mut tables = device.views.lock().unwrap();
        let at = gpu_start + 100 * 32;
        assert!(tables.fresh_meta(at, false).is_some());
        tables.unregister(gpu_start);
        assert!(tables.fresh_meta(at, false).is_none(), "a released heap is never read");
        tables.unregister(cpu_start);
    }

    #[test]
    fn gpu_volatile_dispatch_records_sync_and_null_guard() {
        let mut dev_ptr = ptr::null_mut();
        let hr = unsafe { create(ptr::null(), &VERSION, &DEVICE11, &mut dev_ptr) };
        assert_eq!(hr, com::OK, "create Device");
        let device = unsafe { Ref::<Device>::borrow_raw(dev_ptr) }.expect("device ref");
        unsafe { com::release::<Device>(dev_ptr) };
        let dev_raw = (&*device as *const Device).cast_mut().cast();

        // Register a shader-visible view heap and a CPU staging heap.
        let mut gpu_heap = vec![0u8; 4096 * 32];
        let mut cpu_heap = vec![0u8; 64 * 32];
        let gpu_start = gpu_heap.as_mut_ptr() as u64;
        let cpu_start = cpu_heap.as_mut_ptr() as u64;
        let (set, layout, null_addr) = {
            let mut tables = device.views.lock().unwrap();
            let shared = device.native_queue.lock().unwrap().native.clone();
            tables.native_setup = Some((device.gpu.clone(), shared));
            assert!(tables.register(
                &device,
                gpu_start,
                ViewHeapDesc { kind: 0, count: 4096, flags: 1, nodes: 1 },
            ));
            assert!(tables.register(
                &device,
                cpu_start,
                ViewHeapDesc { kind: 0, count: 64, flags: 0, nodes: 1 },
            ));
            let b = tables.bindless.as_ref().expect("bindless");
            (b.set, b.layout, b.null_address)
        };
        assert_ne!(null_addr, 0, "null guard buffer must have non-zero GPU VA");

        // Create input (CBV) and output (UAV) committed buffers via the D3D12 ABI.
        let buf_desc = ResourceDesc {
            dimension: 1,
            alignment: 0,
            width: 256,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
        };
        let upload_heap = HeapProperties { kind: 2, cpu_pages: 0, pool: 0, creation_nodes: 1, visible_nodes: 1 };
        let mut src_ptr = ptr::null_mut();
        let mut dst_ptr = ptr::null_mut();
        assert_eq!(
            unsafe { create_committed(dev_raw, &upload_heap, 0, &buf_desc, 0, ptr::null(), &RESOURCE, &mut src_ptr) },
            com::OK
        );
        assert_eq!(
            unsafe { create_committed(dev_raw, &upload_heap, 0, &buf_desc, 0, ptr::null(), &RESOURCE, &mut dst_ptr) },
            com::OK
        );
        let src_res = unsafe { Ref::<Resource>::borrow_raw(src_ptr) }.unwrap();
        let dst_res = unsafe { Ref::<Resource>::borrow_raw(dst_ptr) }.unwrap();
        unsafe {
            com::release::<Resource>(src_ptr);
            com::release::<Resource>(dst_ptr);
        }
        let src_va = unsafe { gpu_address((&*src_res as *const Resource).cast_mut().cast()) };
        let dst_va = unsafe { gpu_address((&*dst_res as *const Resource).cast_mut().cast()) };
        let src_map = src_res.buffer().unwrap().mapping().unwrap().as_ptr().cast::<u32>();
        let dst_map = dst_res.buffer().unwrap().mapping().unwrap().as_ptr().cast::<u32>();
        unsafe {
            src_map.write(0xCAFE_BABE);
            dst_map.write(0x1111_2222);
        }

        // Write CBV descriptors into the CPU staging heap ONLY (not yet in the GPU heap).
        let src_cbv = [src_va as u32, (src_va >> 32) as u32, 256u32];
        let dst_cbv = [dst_va as u32, (dst_va >> 32) as u32, 256u32];
        unsafe {
            descriptors::constant(dev_raw, src_cbv.as_ptr(), cpu_start);
            descriptors::constant(dev_raw, dst_cbv.as_ptr(), cpu_start + 32);
        }

        let spv = build_records_copy_spirv();
        let prog = bindless::NativeCompute::test_from_spirv(device.gpu.clone(), layout, spv);

        // Case 1: Record NativeDispatch BEFORE copying volatile descriptors into gpu_heap.
        let src_gpu_at = gpu_start + 10 * 32;
        let dst_gpu_at = gpu_start + 11 * 32;
        let (src_g, dst_g) = {
            let tables = device.views.lock().unwrap();
            (tables.global(src_gpu_at).unwrap(), tables.global(dst_gpu_at).unwrap())
        };
        let dispatch1 = pipeline::NativeDispatch::test_with_reads(
            device.clone(),
            prog.clone(),
            set,
            layout,
            vec![src_g, dst_g],
            vec![src_gpu_at, dst_gpu_at],
        );
        // Now simulate the title memcpy-ing volatile descriptors into the shader-visible heap
        // AFTER recording Dispatch and BEFORE ExecuteCommandLists (submit).
        gpu_heap[10 * 32..11 * 32].copy_from_slice(&cpu_heap[0..32]);
        gpu_heap[11 * 32..12 * 32].copy_from_slice(&cpu_heap[32..64]);

        let t0 = Instant::now();
        {
            let mut nq = device.native_queue.lock().unwrap();
            nq.submit(&device, &[Arc::new(RecordedList::new(vec![Command::native_dispatch(dispatch1)], Vec::new(), 0, None))], 0)
                .expect("RX 580 volatile dispatch submit");
            nq.drain_all(&device, "drain_all:test").expect("drain volatile dispatch");
        }
        let case1_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let got1 = unsafe { dst_map.read_volatile() };
        assert_eq!(got1, 0xCAFE_BABE, "volatile CBV record must be synced to records_gpu before vkCmdDispatch");

        // Case 2: Read an empty/null slot (slot 12, never populated -> null guard buffer VA).
        // Even an unguarded PhysicalStorageBuffer load must read 0 cleanly without GPU page fault.
        unsafe { dst_map.write(0xDEAD_BEEF) };
        let null_g = {
            let tables = device.views.lock().unwrap();
            tables.global(gpu_start + 12 * 32).unwrap()
        };
        let dispatch2 = pipeline::NativeDispatch::test_with_reads(
            device.clone(),
            prog.clone(),
            set,
            layout,
            vec![null_g, dst_g],
            vec![dst_gpu_at],
        ).test_indirect(src_res.clone(), 32);
        // Supply zero on the CPU and replace it on the GPU before the
        // indirect dispatch. The copy must be visible to the argument fetch.
        unsafe {
            src_map.add(8).write(0);
            src_map.add(16).copy_from_nonoverlapping([1; 3].as_ptr(), 3);
        }
        let args_copy = Command::Copy(Copy {
            src_lease: None,
            dst_lease: None,
            src: src_res.clone(), src_offset: 64, dst: src_res.clone(), dst_offset: 32, size: 12,
        });
        let t1 = Instant::now();
        {
            let mut nq = device.native_queue.lock().unwrap();
            nq.submit(&device, &[Arc::new(RecordedList::new(vec![args_copy, Command::native_dispatch(dispatch2)], Vec::new(), 0, None))], 0)
                .expect("RX 580 null-guard dispatch submit");
            nq.drain_all(&device, "drain_all:test").expect("drain null-guard dispatch");
        }
        let case2_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let got2 = unsafe { dst_map.read_volatile() };
        assert_eq!(got2, 0, "empty/null slot must read 0 from zeroed null guard buffer without faulting");

        // Case 2b: TITLE_DISPATCH_ARGS. The GPU writes the size, the title waits,
        // the card reads it from there. Checked or not, one group writes and
        // none leaves the memory alone.
        let id = crate::live::Id::TitleDispatchArgs;
        for (unchecked, groups) in [(0, 1u32), (1, 1), (0, 0), (1, 0), (1, 1)] {
            crate::live::set_for_test(id, unchecked);
            unsafe {
                dst_map.write(0xDEAD_BEEF);
                src_map.add(8).copy_from_nonoverlapping([1 - groups, 1, 1].as_ptr(), 3);
                src_map.add(16).copy_from_nonoverlapping([groups, 1, 1].as_ptr(), 3);
            }
            let write_size = Command::Copy(Copy {
                src_lease: None,
                dst_lease: None,
                src: src_res.clone(), src_offset: 64, dst: src_res.clone(), dst_offset: 32, size: 12,
            });
            let dispatch = pipeline::NativeDispatch::test_with_reads(
                device.clone(), prog.clone(), set, layout, vec![null_g, dst_g], vec![dst_gpu_at],
            ).test_indirect(src_res.clone(), 32);
            let list = vec![write_size, Command::PipelineSync(sync_scope::SyncScope::FULL), Command::native_dispatch(dispatch)];
            {
                let mut nq = device.native_queue.lock().unwrap();
                nq.submit(&device, &[Arc::new(RecordedList::new(list, Vec::new(), 0, None))], 0).expect("submit");
                nq.drain_all(&device, "drain_all:test").expect("drain");
            }
            let want = if groups == 0 { 0xDEAD_BEEF } else { 0 };
            assert_eq!(unsafe { dst_map.read_volatile() }, want, "unchecked={unchecked} groups={groups}");
        }
        crate::live::set_for_test(id, 0);

        // Case 3: Verify guarded SPIR-V of key retail shaders compiles to RX 580 compute pipelines.
        let dump = std::path::Path::new(
            r"C:\gold-wolf\oldwolf-special-target\dump-gfx-06",
        );
        let mut compiled_retail = 0usize;
        if dump.exists() {
            for prefix in ["8bb272e763f76148", "02384a60fda6f2d0", "4c0ac499ad613809"] {
                if let Some(path) = std::fs::read_dir(dump)
                    .ok()
                    .and_then(|rd| {
                        rd.filter_map(|e| e.ok().map(|e| e.path()))
                            .find(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(prefix)))
                    })
                {
                    let bytes = std::fs::read(&path).unwrap();
                    let mut slot = |_: [u32; 4]| 0u32;
                    let c = crate::spirv::lower::compile(&bytes, &mut slot).expect("compile retail cs");
                    let p = bindless::NativeCompute::test_from_spirv(device.gpu.clone(), layout, c.words);
                    p.pipeline().expect("create RX 580 compute pipeline");
                    compiled_retail += 1;
                }
            }
        }
        eprintln!(
            "OW3D4_RECORDS_TEST | case1_volatile_ms={case1_ms:.2} val={got1:#x} case2_null_guard_ms={case2_ms:.2} val={got2:#x} retail_pso_ok={compiled_retail}"
        );
        drop(gpu_heap);
        drop(cpu_heap);
    }

    /// OW-RTMEMORY live path: a ray-tracing structure in committed host
    /// memory, named by a dim 11 SRV made through the ABI, copied CPU heap
    /// -> GPU heap, read by a title-memory program like rtsuntrace
    /// (descriptor from a table, `& 0xffff`, root at +48, bvh64 at the
    /// base >> 8). First dispatch notes the page, `prepare` maps it through
    /// copy_backing, the second matches `victory_shader::bvh`. Without the
    /// record (Location 0, the old null path) only the flag is set.
    /// Needs OLDWOLF_TITLE_MEMORY=1 OLDWOLF_COPY_BACKING=1.
    #[test]
    fn gpu_title_memory_dim11_live_path() {
        use crate::title_memory::{STATS, test_mapped};
        use std::sync::atomic::Ordering::Relaxed;
        use victory_shader::bvh::{self, Ray};
        use victory_shader::native::{
            ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
        };
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        if !crate::title_memory::enabled() || !crate::copy_backing::enabled() {
            eprintln!("dim11 live path skipped: needs OLDWOLF_TITLE_MEMORY=1 OLDWOLF_COPY_BACKING=1");
            return;
        }

        // The structure: committed host memory below 2^37 (the directory's
        // reach), as the title's own allocations are.
        const BYTES: usize = 4 << 20;
        let mut tlas = 0u64;
        for at in [0x7_4000_0000u64, 0x9_0000_0000, 0xB_0000_0000, 0x6_0000_0000] {
            let p = unsafe { VirtualAlloc(at as *const _, BYTES, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
            if !p.is_null() {
                tlas = p as u64;
                break;
            }
        }
        assert_ne!(tlas, 0, "VirtualAlloc at a low address");
        assert_eq!(tlas >> 37, 0);
        let word = |a: u64| a as *mut u32;
        let box32 = |boxes: [[f32; 6]; 4]| -> [u32; 32] {
            let mut w = [0x7fc0_deadu32; 32];
            w[..4].copy_from_slice(&[0x105, 0x20c, 0x304, 0x400]);
            for (b, bx) in boxes.iter().enumerate() {
                for (k, x) in bx.iter().enumerate() {
                    w[4 + 6 * b + k] = x.to_bits();
                }
            }
            w
        };
        let node = box32([
            [-1.0, -1.0, 4.0, 1.0, 1.0, 6.0],
            [-1.0, -1.0, 9.0, 1.0, 1.0, 11.0],
            [-0.5, -0.5, 14.0, 0.5, 0.5, 16.0],
            [-1.0, -1.0, 19.0, 1.0, 1.0, 21.0],
        ]);
        let node_at = tlas + 0x100;
        let root = ((node_at - tlas) >> 6) << 3 | 5; // box node, relative to the base
        unsafe {
            word(tlas + 48).write(root as u32);
            word(tlas + 52).write(0);
            for (k, x) in node.iter().enumerate() {
                word(node_at + 4 * k as u64).write(*x);
            }
        }
        let rays = [
            Ray::new([0.25, 0.1, 0.0], [0.0, 0.0, 1.0], 1000.0),
            Ray::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1000.0),
            Ray::new([0.5, -0.5, -3.0], [0.0, 0.0, 2.0], 7.0),
            Ray::new([3.0, 3.0, 0.0], [-0.2, -0.2, 1.0], 100.0),
            Ray::new([0.0, 0.0, 30.0], [0.0, 0.0, -1.0], 1000.0),
            Ray::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 4.0),
        ];
        let words28: [u32; 28] = std::array::from_fn(|k| node[k]);
        let mut ray_words = vec![0u32; 32 * 16];
        let mut want = vec![[0u32; 4]; 32];
        for t in 0..32usize {
            let ray = rays[t % rays.len()];
            let r = &mut ray_words[t * 16..t * 16 + 16];
            r[2] = ray.extent.to_bits();
            for a in 0..3 {
                r[3 + a] = ray.origin[a].to_bits();
                r[6 + a] = ray.direction[a].to_bits();
                r[9 + a] = ray.inverse[a].to_bits();
            }
            want[t] = bvh::intersect(&words28, 5, &ray, true);
        }

        let mut dev_ptr = ptr::null_mut();
        assert_eq!(unsafe { create(ptr::null(), &VERSION, &DEVICE11, &mut dev_ptr) }, com::OK);
        let device = unsafe { Ref::<Device>::borrow_raw(dev_ptr) }.expect("device ref");
        unsafe { com::release::<Device>(dev_ptr) };
        let dev_raw = (&*device as *const Device).cast_mut().cast();
        let gpu_heap = vec![0u8; 4096 * 32];
        let cpu_heap = vec![0u8; 64 * 32];
        let gpu_start = gpu_heap.as_ptr() as u64;
        let cpu_start = cpu_heap.as_ptr() as u64;
        let (set, layout) = {
            let mut tables = device.views.lock().unwrap();
            let shared = device.native_queue.lock().unwrap().native.clone();
            tables.native_setup = Some((device.gpu.clone(), shared));
            assert!(tables.register(&device, gpu_start, ViewHeapDesc { kind: 0, count: 4096, flags: 1, nodes: 1 }));
            assert!(tables.register(&device, cpu_start, ViewHeapDesc { kind: 0, count: 64, flags: 0, nodes: 1 }));
            let b = tables.bindless.as_ref().expect("bindless");
            (b.set, b.layout)
        };

        // Output (UAV) and rays (SRV) as committed buffers through the ABI.
        let heap = HeapProperties { kind: 2, cpu_pages: 0, pool: 0, creation_nodes: 1, visible_nodes: 1 };
        let mk = |bytes: u64| -> Ref<Resource> {
            let desc = ResourceDesc {
                dimension: 1, alignment: 0, width: bytes, height: 1, depth_or_array_size: 1, mip_levels: 1,
                format: 0, sample_count: 1, sample_quality: 0, layout: 1, flags: 4,
            };
            let mut p = ptr::null_mut();
            assert_eq!(unsafe { create_committed(dev_raw, &heap, 0, &desc, 0, ptr::null(), &RESOURCE, &mut p) }, com::OK);
            let r = unsafe { Ref::<Resource>::borrow_raw(p) }.unwrap();
            unsafe { com::release::<Resource>(p) };
            r
        };
        let out = mk(32 * 32);
        let ray_buf = mk(32 * 64);
        let out_map = out.buffer().unwrap().mapping().unwrap().as_ptr().cast::<u32>();
        let ray_map = ray_buf.buffer().unwrap().mapping().unwrap().as_ptr().cast::<u32>();
        unsafe { ray_map.copy_from_nonoverlapping(ray_words.as_ptr(), ray_words.len()) };
        let out_raw = (&*out as *const Resource).cast_mut().cast();
        let ray_raw = (&*ray_buf as *const Resource).cast_mut().cast();

        // The program: s[4:5] the table (slot 0 out, 1 structure, 2 rays).
        let mut w: Vec<u32> = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0302, 0xFA00_0000, // s_load_dwordx4 s[12:15], s[4:5], 0x0 (out)
            0xF408_0202, 0xFA00_0040, // s_load_dwordx4 s[8:11], s[4:5], 0x40 (rays)
            0xF408_0602, 0xFA00_0020, // s_load_dwordx4 s[24:27], s[4:5], 0x20 (structure)
            0x8719_FF19, 0x0000_FFFF, // s_and_b32 s25, s25, 0xffff
            0xF400_078C, 0xFA00_0030, // s_load_dword s30, s[24:25], 48 (root)
            0x90A0_8818, // s_lshr_b64 s[32:33], s[24:25], 8
            // The base's high byte is 0 below 2^40: the code sets word 1 as
            // flags only, as rtsuntrace does (its numbers name the type).
            0xBEA1_0B81, // s_brev_b32 s33, 1 (sorted boxes)
            0xBEA2_03C1, // s_mov_b32 s34, -1
            0xBEA3_03FF, 0x8900_03FF, // s_mov_b32 s35, 0x890003ff
            0x3428_0086, // v_lshlrev_b32 v20, 6, v0
            0xE038_1000, 0x8002_0114, // buffer_load_dwordx4 v[1:4], v20, s[8:11], 0 offen
            0xE038_1010, 0x8002_0514, // offset:16 -> v[5:8]
            0xE038_1020, 0x8002_0914, // offset:32 -> v[9:12]
            0x7E02_021E, // v_mov_b32 v1, s30
            0x7E04_0280, // v_mov_b32 v2, 0
        ];
        // image_bvh64_intersect_ray v[13:16], [v1 .. v12], s[32:35]
        w.extend([0xF19C_9F07, 0x0000_0D01 | (32 >> 2) << 16, 0x0504_0302, 0x0908_0706, 0x000C_0B0A]);
        w.extend([
            0x342A_0084, // v_lshlrev_b32 v21, 4, v0
            0xE078_1000, 0x8003_0D15, // buffer_store_dwordx4 v[13:16], v21, s[12:15], 0 offen
            0xE070_1200, 0x8003_0115, // buffer_store_dword v1, v21, s[12:15], 0 offen offset:512 (the root read)
            0x7E2C_0220, // v_mov_b32 v22, s32 (the base word)
            0xE070_1204, 0x8003_1615, // buffer_store_dword v22, v21, s[12:15], 0 offen offset:516
            0x7E2E_0219, // v_mov_b32 v23, s25 (the record's high word)
            0xE070_1208, 0x8003_1715, // buffer_store_dword v23, v21, s[12:15], 0 offen offset:520
            0xBF81_0000, // s_endpgm
        ]);
        let entry = |kind, off, stride| UsedResource {
            kind, root: RootType::Table, table_offset_dwords: off, lower_bound: 0, stride, dwords: 4, user_data: 4, slot: 1,
        };
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 24,
            layout: vec![
                RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
                RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
            ],
            used: vec![entry(ResourceType::Uav, 0, 4), entry(ResourceType::Srv, 8, 4), entry(ResourceType::Srv, 16, 4)],
            io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [32, 1, 1] }),
            code: w.iter().flat_map(|x| x.to_le_bytes()).collect(),
        };
        if std::env::var_os("OLDWOLF_DIM11_DISASM").is_some() {
            for i in victory_shader::gfx10::decode(&native.code).unwrap() {
                eprintln!("DIM11 isa {:04x}: {}", i.offset, i.text(false));
            }
        }
        let mut slot = |_: [u32; 4]| 0u32;
        let c = crate::spirv::with_title_memory(true, || crate::spirv::lower::compile_native(&native, &mut slot))
            .expect("compile the structure program");
        let program = bindless::NativeCompute::test_from_spirv_with(
            device.gpu.clone(),
            layout,
            c.words,
            Some(std::env::temp_dir().join("owtest-rtmem-dim11.tmem.owc")),
            c.push_dwords.max(5),
        );
        assert!(program.title_memory(), "a title-memory program");

        // Views through the ABI into the CPU heap, copied to the GPU heap.
        let table = gpu_start + 20 * 32;
        let views = |location: u64| unsafe {
            let uav = [39u32, 1, 0, 0, 32 * 8, 0, 0, 0, 1, 0];
            descriptors::unordered_view(dev_raw, out_raw, ptr::null_mut(), &uav, cpu_start);
            let srv = [0u32, 11, 0x1688, 0, location as u32, (location >> 32) as u32, 0, 0, 0, 0];
            descriptors::shader_view(dev_raw, ptr::null_mut(), &srv, cpu_start + 32);
            let rays = [39u32, 1, 0x1688, 0, 0, 0, 32 * 16, 0, 1, 0];
            descriptors::shader_view(dev_raw, ray_raw, &rays, cpu_start + 64);
            descriptors::copy_simple(dev_raw, 3, table, cpu_start, 0);
        };
        let g_table = device.views.lock().unwrap().global(table).unwrap();
        let run = || {
            unsafe { out_map.write_bytes(0xCC, 32 * 8) };
            let dispatch = pipeline::NativeDispatch::test_with_reads(
                device.clone(), program.clone(), set, layout, vec![0, 0, 0, 0, g_table],
                vec![table, table + 32, table + 64],
            );
            let mut nq = device.native_queue.lock().unwrap();
            nq.submit(&device, &[Arc::new(RecordedList::new(vec![Command::native_dispatch(dispatch)], Vec::new(), 0, None))], 0)
                .expect("RX 580 structure dispatch submit");
            nq.drain_all(&device, "drain_all:test").expect("drain structure dispatch");
            drop(nq);
            let lane0: Vec<u32> = (0..3).map(|k| unsafe { out_map.add(128 + k).read_volatile() }).collect();
            eprintln!("DIM11 lane0 root/base/hi {:x?}", lane0);
            (0..32).map(|t| unsafe { std::array::from_fn::<u32, 4, _>(|k| out_map.add(4 * t + k).read_volatile()) }).collect::<Vec<_>>()
        };
        let n = |a: &std::sync::atomic::AtomicU64| a.load(Relaxed);
        let page = (tlas >> 16) as u32;

        // 1. The record: first dispatch notes the page, prepare maps it.
        views(tlas);
        let (flags0, mapped0, fetch0) = (n(&STATS.flags), n(&STATS.mapped), n(&STATS.fetches));
        let _ = run();
        crate::title_memory::prepare();
        let (flags1, mapped1) = (n(&STATS.flags), n(&STATS.mapped));
        eprintln!("DIM11 first | {}", crate::title_memory::summary());
        assert!(flags1 > flags0, "first dispatch sets the fault flag");
        assert!(n(&STATS.fetches) > fetch0, "node fetches go through the directory");
        assert!(mapped1 > mapped0 && test_mapped(page), "prepare maps the structure page {page:#x}");

        // 2. Second dispatch: the hits match the CPU reference.
        let got = run();
        crate::title_memory::prepare();
        eprintln!("DIM11 second | {}", crate::title_memory::summary());
        for t in 0..32 {
            assert_eq!(got[t], want[t], "thread {t}: ray {}", t % rays.len());
        }

        // 3. Without the record (Location 0: the null path dim 11 took
        // before): the table entry holds the null guard's device address,
        // which the directory cannot map (refused), so every ray misses.
        views(0);
        let refused0 = n(&STATS.refused);
        let got = run();
        crate::title_memory::prepare();
        eprintln!("DIM11 null | {}", crate::title_memory::summary());
        assert!(n(&STATS.refused) > refused0, "no dim 11 record: the page is refused");
        // The root reads 0 there: a triangle at the base that is not mapped.
        let miss = bvh::MISS.map(f32::to_bits);
        assert!(got.iter().all(|h| *h == miss), "no dim 11 record: no hits (no sun): {:x?}", &got[..2]);

        eprintln!("OW_RTMEMORY_DIM11 | tlas={tlas:#x} page={page:#x} hits_ok=32 root={root:#x}");
        drop(gpu_heap);
        drop(cpu_heap);
        unsafe { VirtualFree(tlas as *mut _, 0, MEM_RELEASE) };
    }

    /// World-frame submits (async ring) on title memory: a batch that reads
    /// what the batch before it wrote, an independent one, and the pass marker
    /// the title rewrites after each of them.
    #[test]
    #[ignore = "GPU, run alone with OLDWOLF_COPY_BACKING=1"]
    fn async_ring_orders_title_copies_and_markers() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        assert!(crate::copy_backing::enabled() && async_submit_ring(), "set OLDWOLF_COPY_BACKING=1");
        let mut dev_ptr = ptr::null_mut();
        assert_eq!(unsafe { create(ptr::null(), &VERSION, &DEVICE11, &mut dev_ptr) }, com::OK);
        let device = unsafe { Ref::<Device>::borrow_raw(dev_ptr) }.unwrap();
        unsafe { com::release::<Device>(dev_ptr) };
        let dev_raw: This = (&*device as *const Device).cast_mut().cast();
        const STEP: usize = 256 << 10;
        // Ends inside a page whose last bytes hold the marker.
        const BYTES: usize = STEP - 256;
        let base = unsafe { VirtualAlloc(ptr::null(), 4 * STEP, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        assert_ne!(base, 0);
        crate::copy_backing::write_watch::register_private(base as usize, 4 * STEP);
        let marker = base + BYTES as u64 + 64;
        let buffers: Vec<Ref<Resource>> = (0..4u64).map(|i| {
            let desc = ResourceDesc {
                dimension: 1, alignment: 0, width: BYTES as u64, height: 1, depth_or_array_size: 1, mip_levels: 1,
                format: 0, sample_count: 1, sample_quality: 0, layout: 1, flags: 0,
            };
            let mut p = ptr::null_mut();
            assert_eq!(
                unsafe { create_resource_at(dev_raw, base + i * STEP as u64, &desc, 0, ptr::null(), &RESOURCE, &mut p) },
                com::OK
            );
            let r = unsafe { Ref::<Resource>::borrow_raw(p) }.unwrap();
            unsafe { com::release::<Resource>(p) };
            r
        }).collect();
        let copy = |src: usize, dst: usize| Command::Copy(Copy {
            src: buffers[src].clone(), src_offset: 0, dst: buffers[dst].clone(), dst_offset: 0, size: BYTES as u64,
            src_lease: None, dst_lease: None,
        });
        let mark = |value: u64| Command::Write {
            address: marker, value: Written::Value(value), bytes: 4, lease: crate::guest::AddressLease::capture(marker, 4),
        };
        let words = |buffer: usize| unsafe {
            std::slice::from_raw_parts_mut((base + (buffer * STEP) as u64) as *mut u32, BYTES / 4)
        };
        let mut queue = device.native_queue.lock().unwrap();
        let mut deepest = 0;
        for round in 1..=60u32 {
            for (i, word) in words(0).iter_mut().enumerate() {
                // Some rounds change one page only, so most pages stay clean.
                if round % 3 == 1 || i / 1024 == round as usize % 60 {
                    *word = (i as u32).wrapping_mul(0x9e37_79b1) ^ round << 16;
                }
            }
            let batches = [vec![copy(0, 1), mark(10)], vec![copy(1, 2), mark(20)], vec![copy(0, 3), mark(30 + u64::from(round))]];
            for commands in batches {
                queue.world_streak = 5;
                queue.submit(&device, &[Arc::new(RecordedList::new(commands, Vec::new(), 0, None))], 0).expect("async submit");
                deepest = deepest.max(queue.in_flight_order.len());
            }
            queue.drain_all(&device, "drain_all:test").expect("drain");
            for buffer in 1..4 {
                let wrong = words(buffer).iter().zip(words(0)).position(|(a, b)| a != b);
                assert_eq!(wrong, None, "round {round}: buffer {buffer} differs at this word");
            }
            assert_eq!(unsafe { (marker as *const u32).read() }, 30 + round, "round {round}: marker order");
        }
        println!("async ring | deepest in flight={deepest}");
        if async_guest_writes() && fifo_cpu_ops() {
            assert!(deepest >= 2, "independent batches must overlap");
        }
    }

    /// Host writes between GPU commands: one batch when nothing in it uses the
    /// written bytes, a cut when a later command reads or overwrites them.
    #[test]
    #[ignore = "GPU, run alone with OLDWOLF_COPY_BACKING=1"]
    fn host_writes_fold_only_when_no_gpu_command_uses_them() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        assert!(crate::copy_backing::enabled() && async_submit_ring(), "set OLDWOLF_COPY_BACKING=1");
        let mut dev_ptr = ptr::null_mut();
        assert_eq!(unsafe { create(ptr::null(), &VERSION, &DEVICE11, &mut dev_ptr) }, com::OK);
        let device = unsafe { Ref::<Device>::borrow_raw(dev_ptr) }.unwrap();
        unsafe { com::release::<Device>(dev_ptr) };
        let dev_raw: This = (&*device as *const Device).cast_mut().cast();
        const BYTES: usize = 64 << 10;
        let base = unsafe { VirtualAlloc(ptr::null(), 5 * BYTES, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        assert_ne!(base, 0);
        crate::copy_backing::write_watch::register_private(base as usize, 5 * BYTES);
        let buffers: Vec<Ref<Resource>> = (0..4u64).map(|i| {
            let desc = ResourceDesc {
                dimension: 1, alignment: 0, width: BYTES as u64, height: 1, depth_or_array_size: 1, mip_levels: 1,
                format: 0, sample_count: 1, sample_quality: 0, layout: 1, flags: 0,
            };
            let mut p = ptr::null_mut();
            assert_eq!(unsafe {
                create_resource_at(dev_raw, base + i * BYTES as u64, &desc, 0, ptr::null(), &RESOURCE, &mut p)
            }, com::OK);
            let r = unsafe { Ref::<Resource>::borrow_raw(p) }.unwrap();
            unsafe { com::release::<Resource>(p) };
            r
        }).collect();
        let copy = |src: usize, dst: usize| Command::Copy(Copy {
            src: buffers[src].clone(), src_offset: 0, dst: buffers[dst].clone(), dst_offset: 0, size: BYTES as u64,
            src_lease: None, dst_lease: None,
        });
        let write = |address: u64, value: Written, bytes: usize| Command::Write {
            address, value, bytes, lease: crate::guest::AddressLease::capture(address, bytes as u64),
        };
        let at = |buffer: usize, word: usize| base + (buffer * BYTES + word * 4) as u64;
        let read = |address: u64| unsafe { (address as *const u32).read_volatile() };
        // Markers and times live in a block of their own.
        let (marker, time) = (at(4, 0), at(4, 1024));
        let mut queue = device.native_queue.lock().unwrap();
        for round in 1..=20u32 {
            for word in 0..BYTES / 4 {
                unsafe { (at(0, word) as *mut u32).write(word as u32 ^ round << 20) };
            }
            let mut run = |commands: Vec<Command>| {
                queue.world_streak = 5;
                let before = queue.frame_submits;
                queue.submit(&device, &[Arc::new(RecordedList::new(commands, Vec::new(), 0, None))], 0).expect("submit");
                let submits = queue.frame_submits - before;
                queue.drain_all(&device, "drain_all:test").expect("drain");
                submits
            };
            let submits = run(vec![
                write(time, Written::GpuTimestamp, 8), copy(0, 1), write(marker, Written::Value(u64::from(round)), 4),
                write(time + 8, Written::GpuTimestamp, 8), copy(0, 2), write(marker + 4, Written::Value(7), 4),
                copy(0, 3), write(time + 16, Written::GpuTimestamp, 8),
            ]);
            assert_eq!(submits, if fold_host_writes() { 1 } else { 4 }, "round {round}");
            assert_eq!((read(marker), read(marker + 4)), (round, 7));
            let times = [0u64, 8, 16].map(|offset| unsafe { ((time + offset) as *const u64).read() });
            assert!(times[0] <= times[1] && times[1] < times[2], "GPU times keep their order: {times:?}");
            for buffer in 1..4 {
                assert!((0..BYTES / 4).all(|word| read(at(buffer, word)) == read(at(0, word))), "buffer {buffer}");
            }
            // The copy after the write must read it, the one before must not.
            let old = read(at(0, 5));
            run(vec![copy(0, 1), write(at(0, 5), Written::Value(0xabc0_0000 + u64::from(round)), 4), copy(0, 2)]);
            assert_eq!((read(at(1, 5)), read(at(2, 5))), (old, 0xabc0_0000 + round), "round {round}");
            // A copy over the written word wins when it comes later.
            run(vec![copy(0, 2), write(at(3, 9), Written::Value(1), 4), copy(0, 3)]);
            assert_eq!(read(at(3, 9)), read(at(0, 9)), "round {round}");
        }
        println!("host writes | fold={} cut blocks={}", fold_host_writes(), UNFOLDED_BLOCKS.lock().unwrap().len());
    }

    #[test]
    fn gpu_texture_copy_subresource_0_to_0() {
        let mut dev_ptr = ptr::null_mut();
        assert_eq!(unsafe { create(ptr::null(), &VERSION, &DEVICE11, &mut dev_ptr) }, com::OK);
        let device = unsafe { Ref::<Device>::borrow_raw(dev_ptr) }.unwrap();
        unsafe { com::release::<Device>(dev_ptr) };
        let dev_raw = (&*device as *const Device).cast_mut().cast();

        let tex_desc = ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 64,
            height: 64,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28, // R8G8B8A8_UNORM
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 0,
        };
        let buf_desc = ResourceDesc {
            dimension: 1,
            alignment: 0,
            width: 64 * 512,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
        };
        let def_heap = HeapProperties { kind: 1, cpu_pages: 0, pool: 0, creation_nodes: 1, visible_nodes: 1 };
        let up_heap = HeapProperties { kind: 2, cpu_pages: 0, pool: 0, creation_nodes: 1, visible_nodes: 1 };
        let rb_heap = HeapProperties { kind: 3, cpu_pages: 0, pool: 0, creation_nodes: 1, visible_nodes: 1 };
        let mk = |heap: &HeapProperties, desc: &ResourceDesc| -> Ref<Resource> {
            let mut p = ptr::null_mut();
            assert_eq!(
                unsafe { create_committed(dev_raw, heap, 0, desc, 0, ptr::null(), &RESOURCE, &mut p) },
                com::OK
            );
            let r = unsafe { Ref::<Resource>::borrow_raw(p) }.unwrap();
            unsafe { com::release::<Resource>(p) };
            r
        };
        let upload = mk(&up_heap, &buf_desc);
        let readback = mk(&rb_heap, &buf_desc);
        let output = readback.buffer().unwrap().mapping().unwrap();
        for (from, to, plane) in [(28, 28, 0), (55, 118, 0), (19, 118, 1)] {
            unsafe { output.as_ptr().cast::<u8>().write_bytes(0xCC, buf_desc.width as usize) };
            let flags = if from == 28 { 0 } else { 2 };
            let src_tex = mk(
                &def_heap,
                &ResourceDesc {
                    format: from,
                    flags,
                    ..tex_desc
                },
            );
            let dst_tex = mk(
                &def_heap,
                &ResourceDesc {
                    format: to,
                    flags,
                    ..tex_desc
                },
            );
            let mut alloc_ptr = ptr::null_mut();
            assert_eq!(
                unsafe { create_allocator(dev_raw, 0, &ALLOCATOR, &mut alloc_ptr) },
                com::OK
            );
            let mut list_ptr = ptr::null_mut();
            assert_eq!(
                unsafe {
                    create_list(
                        dev_raw,
                        0,
                        0,
                        alloc_ptr,
                        ptr::null_mut(),
                        &LIST,
                        &mut list_ptr,
                    )
                },
                com::OK
            );
            let fixture = unsafe {
                transfer::probe_subresource_copy(
                    list_ptr, &src_tex, &dst_tex, &upload, &readback, plane, plane,
                )
            }
            .expect("record subresource copy");
            assert_eq!(unsafe { close_list(list_ptr) }, com::OK);
            let commands = {
                let list = unsafe { &*list_ptr.cast::<List>() };
                let state = list.state.lock().unwrap();
                state.recorded.clone().expect("recorded commands")
            };
            device
                .native_queue
                .lock()
                .unwrap()
                .submit(&device, &[commands], 0)
                .expect("RX 580 subresource copy submit");
            unsafe { fixture.verify(&readback) }.unwrap_or_else(|error| {
                panic!("format {from} -> {to} subresource {plane}: {error:#}");
            });
            unsafe {
                com::release::<List>(list_ptr);
                com::release::<Allocator>(alloc_ptr);
            }
        }
    }

    #[test]
    fn placed_srv_e5b9g9r9_aliases_r32_uint_on_rx580() {
        let mut dev_ptr = ptr::null_mut();
        assert_eq!(unsafe { create(ptr::null(), &VERSION, &DEVICE11, &mut dev_ptr) }, com::OK);
        let device = unsafe { Ref::<Device>::borrow_raw(dev_ptr) }.unwrap();
        unsafe { com::release::<Device>(dev_ptr) };
        let dev_raw = (&*device as *const Device).cast_mut().cast();

        // 1. Verify R32_UINT (dxgi 42) 2D UAV, 2D RTV+UAV, 3D volume, and 2D cube/array
        //    all create MUTABLE_FORMAT | EXTENDED_USAGE images and accept an
        //    E5B9G9R9_UFLOAT_PACK32 SAMPLED image view cleanly under Vulkan validation.
        let shapes = [
            (vk::ImageType::TYPE_2D, vk::Extent3D { width: 16, height: 16, depth: 1 }, 1u32, 1u32, 0x300004u32, vk::ImageViewType::TYPE_2D),
            (vk::ImageType::TYPE_2D, vk::Extent3D { width: 16, height: 16, depth: 1 }, 1u32, 1u32, 0x300005u32, vk::ImageViewType::TYPE_2D),
            (vk::ImageType::TYPE_3D, vk::Extent3D { width: 16, height: 16, depth: 8 }, 1u32, 1u32, 0x300004u32, vk::ImageViewType::TYPE_3D),
            (vk::ImageType::TYPE_2D, vk::Extent3D { width: 16, height: 16, depth: 1 }, 1u32, 6u32, 0x300004u32, vk::ImageViewType::CUBE),
        ];
        for (kind, extent, levels, layers, flags, vtype) in shapes {
            let img = crate::image::Image::new(&device.gpu, 42, kind, extent, levels, layers, flags)
                .expect("create R32_UINT image");
            assert!(img.alias_mutable, "R32_UINT flags={flags:#x} must be alias_mutable");
            let mut use_flags = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::SAMPLED);
            let info = vk::ImageViewCreateInfo::default()
                .image(img.image)
                .view_type(vtype)
                .format(vk::Format::E5B9G9R9_UFLOAT_PACK32)
                .subresource_range(img.range(vk::ImageAspectFlags::COLOR))
                .push_next(&mut use_flags);
            let view = unsafe { device.gpu.device.create_image_view(&info, None) }
                .expect("create E5B9G9R9 view over R32_UINT image");
            unsafe { device.gpu.device.destroy_image_view(view, None) };
        }

        // 2. Verify CreateResourceAt (R32_UINT UAV) + CreatePlacedShaderResourceView (E5B9G9R9)
        //    share the exact same VkImage in BOTH Order A (writer first) and Order B (reader first).
        let mut heap_ptr = ptr::null_mut();
        let vh_desc = RetailViewHeapDesc {
            desc: ViewHeapDesc { kind: 0, count: 8, flags: 1, nodes: 1 },
            address: 0,
            bytes: 0,
        };
        assert_eq!(
            unsafe { create_retail_view_heap(dev_raw, &vh_desc, &HEAP, &mut heap_ptr) },
            com::OK
        );
        let heap = unsafe { Ref::<ViewHeap>::borrow_raw(heap_ptr) }.unwrap();
        unsafe { com::release::<ViewHeap>(heap_ptr) };
        let base_handle = heap.start;
        let stride = u64::from(unsafe { view_increment(dev_raw, 0) });

        let backing_a = vec![0u8; 256 * 1024];
        let addr_a = (backing_a.as_ptr() as u64 + 4095) & !4095;
        let backing_b = vec![0u8; 256 * 1024];
        let addr_b = (backing_b.as_ptr() as u64 + 4095) & !4095;

        let uav_desc = ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 32,
            height: 32,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 42, // R32_UINT
            sample_count: 1,
            sample_quality: 0,
            layout: 258,
            flags: 0x300004,
        };
        let srv_res_desc = ResourceDesc {
            format: 67, // R9G9B9E5_SHAREDEXP
            flags: 0x300000,
            ..uav_desc
        };
        let make_srv_words = |addr: u64| -> [u32; 12] {
            [
                67, // format = R9G9B9E5_SHAREDEXP
                4,  // dim = TEXTURE2D
                0x1688, // D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING
                0,
                0, // MostDetailedMip
                1, // MipLevels
                0, // PlaneSlice
                0, // ResourceMinLODClamp (0.0)
                0,
                0,
                addr as u32,
                (addr >> 32) as u32,
            ]
        };

        // Order A: CreateResourceAt(R32_UINT) first, then CreatePlacedShaderResourceView(E5B9G9R9)
        let mut res_a_ptr = ptr::null_mut();
        assert_eq!(
            unsafe { create_resource_at(dev_raw, addr_a, &uav_desc, 0, ptr::null(), &RESOURCE, &mut res_a_ptr) },
            com::OK
        );
        let res_a = unsafe { Ref::<Resource>::borrow_raw(res_a_ptr) }.unwrap();
        unsafe { com::release::<Resource>(res_a_ptr) };
        let img_a_writer = res_a.image().expect("writer A image");

        let srv_a_words = make_srv_words(addr_a);
        unsafe {
            descriptors::create_placed_srv(dev_raw, &srv_res_desc, srv_a_words.as_ptr(), base_handle);
        }
        descriptors::settle(&device);
        let view_a = {
            let views = device.views.lock().unwrap();
            match views.shader_slot(base_handle) {
                Some(descriptors::Slot::Image(v)) => v.clone(),
                _ => panic!("Order A placed SRV missing"),
            }
        };
        assert_eq!(view_a.spec_format(), vk::Format::E5B9G9R9_UFLOAT_PACK32);
        let (img_a_reader, _, _) = view_a.materialize_view().expect("Order A materialize");
        assert_eq!(img_a_writer.image, img_a_reader.image, "Order A must share VkImage");
        assert!(!view_a.placed.as_ref().unwrap().needs_upload(), "Order A alias must not upload from CPU RAM");

        // Order B: CreatePlacedShaderResourceView(E5B9G9R9) first, then CreateResourceAt(R32_UINT)
        let srv_b_words = make_srv_words(addr_b);
        let handle_b = base_handle + stride;
        unsafe {
            descriptors::create_placed_srv(dev_raw, &srv_res_desc, srv_b_words.as_ptr(), handle_b);
        }
        let mut res_b_ptr = ptr::null_mut();
        assert_eq!(
            unsafe { create_resource_at(dev_raw, addr_b, &uav_desc, 0, ptr::null(), &RESOURCE, &mut res_b_ptr) },
            com::OK
        );
        let res_b = unsafe { Ref::<Resource>::borrow_raw(res_b_ptr) }.unwrap();
        unsafe { com::release::<Resource>(res_b_ptr) };
        let img_b_writer = res_b.image().expect("writer B image");

        descriptors::settle(&device);
        let view_b = {
            let views = device.views.lock().unwrap();
            match views.shader_slot(handle_b) {
                Some(descriptors::Slot::Image(v)) => v.clone(),
                _ => panic!("Order B placed SRV missing"),
            }
        };
        assert_eq!(view_b.spec_format(), vk::Format::E5B9G9R9_UFLOAT_PACK32);
        let (img_b_reader, _, changed_b) = view_b.materialize_view().expect("Order B materialize");
        assert!(changed_b, "Order B must rebind onto newly created writable VkImage");
        assert_eq!(img_b_writer.image, img_b_reader.image, "Order B must share VkImage");
        assert!(!view_b.placed.as_ref().unwrap().needs_upload(), "Order B alias must not upload from CPU RAM");

        // 3. Also verify cross-format CopyResource (R32_UINT -> E5B9G9R9) succeeds on RX 580.
        let def_heap = HeapProperties { kind: 1, cpu_pages: 0, pool: 0, creation_nodes: 1, visible_nodes: 1 };
        let mk = |desc: &ResourceDesc| -> Ref<Resource> {
            let mut p = ptr::null_mut();
            assert_eq!(
                unsafe { create_committed(dev_raw, &def_heap, 0, desc, 0, ptr::null(), &RESOURCE, &mut p) },
                com::OK
            );
            let r = unsafe { Ref::<Resource>::borrow_raw(p) }.unwrap();
            unsafe { com::release::<Resource>(p) };
            r
        };
        let src_r32 = mk(&ResourceDesc { layout: 0, ..uav_desc });
        let dst_e5 = mk(&ResourceDesc { layout: 0, ..srv_res_desc });
        let copy = transfer::ImageCopy::whole(src_r32, dst_e5).expect("cross-format R32_UINT -> E5B9G9R9 CopyResource");
        let _ = (copy, backing_a, backing_b);
    }

    #[test]
    fn next_gpu_command_is_pipeline_sync_skips_cpu_only_ops() {
        let lease = crate::guest::AddressLease::capture(0x1000, 8);
        let write = Command::Write {
            address: 0x1000,
            value: Written::Value(1),
            bytes: 8,
            lease,
        };
        let copy_mem = Command::CopyMemory {
            dst: 0x1000,
            src: 0x2000,
            bytes: 8,
            leases: [lease, lease],
        };
        let sync = Command::PipelineSync(sync_scope::SyncScope::FULL);
        let wait = Command::WaitValue {
            address: 0x1000,
            reference: 1,
            comparison: 0,
            wide: false,
        };

        let seq_direct = [&sync];
        assert!(next_gpu_command_pipeline_sync(&seq_direct, Some(0)).is_some());
        assert!(next_gpu_command_pipeline_sync(&seq_direct, None).is_none());

        let seq_cpu_then_sync = [&write, &copy_mem, &sync];
        assert!(next_gpu_command_pipeline_sync(&seq_cpu_then_sync, Some(0)).is_some());
        assert!(next_gpu_command_pipeline_sync(&seq_cpu_then_sync, Some(1)).is_some());

        let seq_wait_before_sync = [&write, &wait, &sync];
        assert!(next_gpu_command_pipeline_sync(&seq_wait_before_sync, Some(0)).is_none());

        let seq_only_cpu = [&write, &copy_mem];
        assert!(next_gpu_command_pipeline_sync(&seq_only_cpu, Some(0)).is_none());

        // Folding consecutive narrow PipelineSync commands in lookahead:
        let bop_cs = Command::PipelineSync(sync_scope::SyncScope::from_xbox_sync(0x0010_0000, 0, true));
        let top_pfp = Command::PipelineSync(sync_scope::SyncScope::from_xbox_sync(0x0000_c3c0, 0x8002_0000, false));
        let seq_pair = [&write, &bop_cs, &top_pfp];
        let folded = next_gpu_command_pipeline_sync(&seq_pair, Some(0)).expect("folded sync");
        assert!(folded.covers_shader_writes(true, false, false));
        assert!(!folded.covers_shader_writes(true, true, false));
        let uav = Command::PipelineSync(sync_scope::SyncScope::from_uav());
        let seq_uav = [&uav];
        let uav_scope = next_gpu_command_pipeline_sync(&seq_uav, Some(0)).expect("uav sync");
        assert!(!uav_scope.covers_shader_writes(true, false, false));
    }

    #[test]
    fn fast_u32_map_and_epoch_tracking() {
        let mut map: descriptors::FastMap<u32, u64> = descriptors::FastMap::default();
        for g in 0..4096u32 {
            map.insert(g, u64::from(g) * 31 + 7);
        }
        assert_eq!(map.len(), 4096);
        for g in 0..4096u32 {
            assert_eq!(map.get(&g), Some(&(u64::from(g) * 31 + 7)));
        }
        for g in (0..4096u32).step_by(2) {
            assert_eq!(map.remove(&g), Some(u64::from(g) * 31 + 7));
        }
        assert_eq!(map.len(), 2048);

        let before = owned_buffers_epoch();
        OWNED_BUFFERS_EPOCH.fetch_add(1, Ordering::Release);
        assert!(owned_buffers_epoch() > before);
    }

    #[test]
    fn precise_cpu_drain_ranges_track_disjoint_and_overlapping_ops() {
        let lease = crate::guest::AddressLease::capture(0x1000, 0x1000);
        let ops = vec![
            DeferredCpuOp::Write {
                address: 0x1000,
                value: Written::Value(1),
                bytes: 8,
                lease,
                is_label: true,
            },
            DeferredCpuOp::Write {
                address: 0x2000,
                value: Written::Value(2),
                bytes: 4,
                lease,
                is_label: false,
            },
            DeferredCpuOp::Write {
                address: 0x2004,
                value: Written::Value(3),
                bytes: 4,
                lease,
                is_label: false,
            },
            DeferredCpuOp::CopyMemory {
                dst: 0x4000,
                src: 0x3000,
                bytes: 16,
                leases: [lease, lease],
            },
        ];
        let ranges = CpuRanges::from_ops(&ops, false);
        assert!(!ranges.is_empty());
        // Label writes are excluded; adjacent non-label writes merge to 0x2000..0x2008.
        assert_eq!(ranges.writes, vec![0x2000..0x2008, 0x4000..0x4010]);
        assert_eq!(ranges.reads, vec![0x3000..0x3010]);

        // Disjoint reads/writes do not trigger drain.
        assert!(!ranges.overlaps_read(0x1000, 8, false));
        assert!(!ranges.overlaps_read(0x2008, 64, false));
        assert!(!ranges.overlaps_read(0x3000, 16, false));
        assert!(!ranges.overlaps_write(0x2100, 64, false));

        // Reading a deferred write or writing a deferred read/write triggers drain.
        assert!(ranges.overlaps_read(0x2006, 4, false));
        assert!(ranges.overlaps_read(0x4008, 4, false));
        assert!(ranges.overlaps_write(0x2000, 4, false));
        assert!(ranges.overlaps_write(0x3008, 8, false));
        assert!(ranges.overlaps_write(0x400c, 8, false));

        let cmd_write = Command::Write {
            address: 0x3004,
            value: Written::Value(9),
            bytes: 4,
            lease,
        };
        let cmd_wait_clean = Command::WaitValue {
            address: 0x5000,
            comparison: 0,
            reference: 1,
            wide: false,
        };
        let cmd_wait_hit = Command::WaitValue {
            address: 0x2004,
            comparison: 0,
            reference: 1,
            wide: false,
        };
        let empty_copy_uses = crate::copy_backing::Batch::default();
        let empty_views = VecDeque::new();
        let empty_mirrors = descriptors::FastMap::default();
        let empty_exports = writeback::Exports::default();

        assert!(!ranges.overlaps_batch(
            &[&cmd_wait_clean],
            &empty_copy_uses,
            &empty_views,
            &empty_views,
            &empty_mirrors,
            &empty_exports,
            false,
        ));
        assert!(ranges.overlaps_batch(
            &[&cmd_wait_hit],
            &empty_copy_uses,
            &empty_views,
            &empty_views,
            &empty_mirrors,
            &empty_exports,
            false,
        ));
        // Both run at retire in submit order: no GPU wait between them.
        assert!(!ranges.overlaps_batch(
            &[&cmd_write],
            &empty_copy_uses,
            &empty_views,
            &empty_views,
            &empty_mirrors,
            &empty_exports,
            false,
        ));
        // A GPU read of the same bytes still waits.
        let mut gpu_read = crate::copy_backing::Batch::default();
        gpu_read.use_in_place(0x2000, 8, false, None);
        assert!(ranges.overlaps_batch(
            &[&cmd_write],
            &gpu_read,
            &empty_views,
            &empty_views,
            &empty_mirrors,
            &empty_exports,
            false,
        ));
    }
}

#[cfg(test)]
mod spin_rw_tests {
    use super::SpinRw;

    #[test]
    fn cached_env_flag_matches_raw_parsing() {
        use std::ffi::OsStr;
        assert!(!super::parse_non_zero_env(None));
        assert!(!super::parse_non_zero_env(Some(OsStr::new("0"))));
        assert!(super::parse_non_zero_env(Some(OsStr::new("1"))));
        assert!(super::parse_non_zero_env(Some(OsStr::new("true"))));
        assert_eq!(super::log_addr_alias(), super::log_addr_alias());
    }

    #[test]
    fn readers_share_writer_excludes() {
        let lock = SpinRw(std::sync::RwLock::new(5u32));
        let a = lock.read().unwrap();
        let b = lock.read().unwrap();
        assert_eq!(*a + *b, 10);
        assert!(lock.0.try_write().is_err());
        drop((a, b));
        *lock.lock().unwrap() += 1;
        assert!(lock.0.try_read().is_ok());
        assert_eq!(*lock.read().unwrap(), 6);
    }

    #[test]
    fn writer_waits_for_reader_across_threads() {
        let lock = std::sync::Arc::new(SpinRw(std::sync::RwLock::new(0u32)));
        let r = lock.read().unwrap();
        let l2 = lock.clone();
        let t = std::thread::spawn(move || *l2.lock().unwrap() = 7);
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert_eq!(*r, 0);
        drop(r);
        t.join().unwrap();
        assert_eq!(*lock.read().unwrap(), 7);
    }
}
