//! What is told to Vulkan, written down: every command that goes into a
//! command buffer, and what the descriptor sets have at the end.
//!
//! For tests that want two ways of recording to give the same commands,
//! bindings and barriers. The functions of a device are replaced by ones that
//! write down what they are given and go on to the driver. A command without
//! one of those ends the test, so that nothing is left out unnoticed.

use std::{
    collections::BTreeMap,
    ffi::{CStr, c_char, c_void},
    sync::{
        Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use ash::vk;

/// The name of a command and all it was given, without the command buffer.
pub(super) type Command = (&'static str, Vec<u64>);

#[derive(Default, Clone, PartialEq)]
pub(super) struct Told {
    pub(super) commands: Vec<Command>,
    /// What was written last to an element: set, binding, element; type and what it leads to.
    pub(super) sets: BTreeMap<(u64, u32, u32), Vec<u64>>,
}

static ON: AtomicBool = AtomicBool::new(false);
static TOLD: Mutex<Told> = Mutex::new(Told { commands: Vec::new(), sets: BTreeMap::new() });
static REAL_LOOKUP: AtomicUsize = AtomicUsize::new(0);

fn bytes_of<T: Copy>(value: &T, into: &mut Vec<u64>) {
    many(std::ptr::from_ref(value), 1, into);
}

/// `count` of a kind without padding or pointers.
fn many<T: Copy>(values: *const T, count: u32, into: &mut Vec<u64>) {
    if values.is_null() {
        into.push(u64::MAX);
        return;
    }
    // SAFETY: the caller of Vulkan says there are so many.
    let bytes = unsafe { std::slice::from_raw_parts(values.cast::<u8>(), count as usize * size_of::<T>()) };
    into.push(u64::from(count));
    for eight in bytes.chunks(8) {
        let mut word = [0; 8];
        word[..eight.len()].copy_from_slice(eight);
        into.push(u64::from_le_bytes(word));
    }
}

fn note(name: &'static str, words: Vec<u64>) {
    TOLD.lock().unwrap().commands.push((name, words));
}

macro_rules! commands {
    ($($hook:ident = $name:literal ($($arg:ident: $ty:ty),*) $(|$words:ident| $deep:block)?;)*) => {
        $(mod $hook {
            #[allow(unused_imports)]
            use super::*;
            pub(super) static REAL: AtomicUsize = AtomicUsize::new(0);
            #[allow(clippy::too_many_arguments)]
            pub(super) unsafe extern "system" fn told(cmd: vk::CommandBuffer $(, $arg: $ty)*) {
                if ON.load(Ordering::Relaxed) {
                    #[allow(unused_mut)]
                    let mut words: Vec<u64> = Vec::new();
                    commands!(@words words ($($arg),*) $(|$words| $deep)?);
                    note($name, words);
                }
                // SAFETY: the driver's own function of this name, with what we were given.
                unsafe {
                    let real: unsafe extern "system" fn(vk::CommandBuffer $(, $ty)*) =
                        std::mem::transmute(REAL.load(Ordering::Relaxed));
                    real(cmd $(, $arg)*)
                }
            }
        })*
        fn hook_of(name: &str) -> Option<(&'static AtomicUsize, usize)> {
            match name {
                $($name => Some((&$hook::REAL, $hook::told as *const () as usize)),)*
                _ => None,
            }
        }
    };
    (@words $all:ident ($($arg:ident),*)) => { $(bytes_of(&$arg, &mut $all);)* };
    (@words $all:ident ($($arg:ident),*) |$words:ident| $deep:block) => {{ let $words = &mut $all; $deep }};
}

commands! {
    bind_pipeline = "vkCmdBindPipeline"(point: vk::PipelineBindPoint, pipeline: vk::Pipeline);
    bind_sets = "vkCmdBindDescriptorSets"(point: vk::PipelineBindPoint, layout: vk::PipelineLayout, first: u32, count: u32, sets: *const vk::DescriptorSet, offsets: u32, at: *const u32) |w| {
        bytes_of(&point, w); bytes_of(&layout, w); w.push(first.into()); many(sets, count, w); many(at, offsets, w);
    };
    push = "vkCmdPushConstants"(layout: vk::PipelineLayout, stages: vk::ShaderStageFlags, offset: u32, size: u32, values: *const c_void) |w| {
        bytes_of(&layout, w); bytes_of(&stages, w); w.push(offset.into()); many(values.cast::<u8>(), size, w);
    };
    viewport = "vkCmdSetViewport"(first: u32, count: u32, values: *const vk::Viewport) |w| { w.push(first.into()); many(values, count, w); };
    scissor = "vkCmdSetScissor"(first: u32, count: u32, values: *const vk::Rect2D) |w| { w.push(first.into()); many(values, count, w); };
    blend_constants = "vkCmdSetBlendConstants"(values: *const f32) |w| { many(values, 4, w); };
    depth_bounds = "vkCmdSetDepthBounds"(min: f32, max: f32);
    stencil_reference = "vkCmdSetStencilReference"(faces: vk::StencilFaceFlags, value: u32);
    stencil_compare = "vkCmdSetStencilCompareMask"(faces: vk::StencilFaceFlags, value: u32);
    stencil_write = "vkCmdSetStencilWriteMask"(faces: vk::StencilFaceFlags, value: u32);
    depth_bias = "vkCmdSetDepthBias"(constant: f32, clamp: f32, slope: f32);
    cull_mode = "vkCmdSetCullMode"(value: vk::CullModeFlags);
    front_face = "vkCmdSetFrontFace"(value: vk::FrontFace);
    topology = "vkCmdSetPrimitiveTopology"(value: vk::PrimitiveTopology);
    depth_test = "vkCmdSetDepthTestEnable"(value: vk::Bool32);
    depth_write = "vkCmdSetDepthWriteEnable"(value: vk::Bool32);
    depth_compare = "vkCmdSetDepthCompareOp"(value: vk::CompareOp);
    depth_bounds_test = "vkCmdSetDepthBoundsTestEnable"(value: vk::Bool32);
    stencil_test = "vkCmdSetStencilTestEnable"(value: vk::Bool32);
    stencil_op = "vkCmdSetStencilOp"(faces: vk::StencilFaceFlags, fail: vk::StencilOp, pass: vk::StencilOp, depth: vk::StencilOp, compare: vk::CompareOp);
    depth_bias_enable = "vkCmdSetDepthBiasEnable"(value: vk::Bool32);
    polygon_mode = "vkCmdSetPolygonModeEXT"(value: vk::PolygonMode);
    sample_mask = "vkCmdSetSampleMaskEXT"(samples: vk::SampleCountFlags, mask: *const u32) |w| { bytes_of(&samples, w); many(mask, 1, w); };
    alpha_to_coverage = "vkCmdSetAlphaToCoverageEnableEXT"(value: vk::Bool32);
    blend_enable = "vkCmdSetColorBlendEnableEXT"(first: u32, count: u32, values: *const vk::Bool32) |w| { w.push(first.into()); many(values, count, w); };
    blend_equation = "vkCmdSetColorBlendEquationEXT"(first: u32, count: u32, values: *const vk::ColorBlendEquationEXT) |w| { w.push(first.into()); many(values, count, w); };
    write_mask = "vkCmdSetColorWriteMaskEXT"(first: u32, count: u32, values: *const vk::ColorComponentFlags) |w| { w.push(first.into()); many(values, count, w); };
    index_buffer = "vkCmdBindIndexBuffer"(buffer: vk::Buffer, offset: u64, kind: vk::IndexType);
    vertex_buffers = "vkCmdBindVertexBuffers"(first: u32, count: u32, buffers: *const vk::Buffer, offsets: *const u64) |w| {
        w.push(first.into()); many(buffers, count, w); many(offsets, count, w);
    };
    vertex_buffers2 = "vkCmdBindVertexBuffers2"(first: u32, count: u32, buffers: *const vk::Buffer, offsets: *const u64, sizes: *const u64, strides: *const u64) |w| {
        w.push(first.into()); many(buffers, count, w); many(offsets, count, w); many(sizes, count, w); many(strides, count, w);
    };
    draw = "vkCmdDraw"(vertices: u32, instances: u32, first: u32, instance: u32);
    draw_indexed = "vkCmdDrawIndexed"(indices: u32, instances: u32, first: u32, base: i32, instance: u32);
    draw_indirect = "vkCmdDrawIndirect"(buffer: vk::Buffer, offset: u64, count: u32, stride: u32);
    draw_indexed_indirect = "vkCmdDrawIndexedIndirect"(buffer: vk::Buffer, offset: u64, count: u32, stride: u32);
    draw_indexed_count = "vkCmdDrawIndexedIndirectCount"(buffer: vk::Buffer, offset: u64, count: vk::Buffer, at: u64, most: u32, stride: u32);
    dispatch = "vkCmdDispatch"(x: u32, y: u32, z: u32);
    dispatch_indirect = "vkCmdDispatchIndirect"(buffer: vk::Buffer, offset: u64);
    fill = "vkCmdFillBuffer"(buffer: vk::Buffer, offset: u64, size: u64, value: u32);
    update = "vkCmdUpdateBuffer"(buffer: vk::Buffer, offset: u64, size: u64, values: *const c_void) |w| {
        bytes_of(&buffer, w); w.push(offset); many(values.cast::<u8>(), size as u32, w);
    };
    copy = "vkCmdCopyBuffer"(from: vk::Buffer, to: vk::Buffer, count: u32, parts: *const vk::BufferCopy) |w| {
        bytes_of(&from, w); bytes_of(&to, w); many(parts, count, w);
    };
    reset_queries = "vkCmdResetQueryPool"(pool: vk::QueryPool, first: u32, count: u32);
    timestamp = "vkCmdWriteTimestamp2"(stage: vk::PipelineStageFlags2, pool: vk::QueryPool, query: u32);
    end_rendering = "vkCmdEndRendering"();
    begin_rendering = "vkCmdBeginRendering"(info: *const vk::RenderingInfo<'static>) |w| {
        // SAFETY: as Vulkan asks of who calls.
        let info = unsafe { &*info };
        bytes_of(&info.flags, w); bytes_of(&info.render_area, w); w.push(info.layer_count.into()); w.push(info.view_mask.into());
        w.push(info.color_attachment_count.into());
        let colors = (0..info.color_attachment_count as usize).map(|at| unsafe { info.p_color_attachments.add(at) });
        for attachment in colors.chain([info.p_depth_attachment, info.p_stencil_attachment]) {
            let Some(a) = (unsafe { attachment.as_ref() }) else { w.push(u64::MAX); continue };
            bytes_of(&a.image_view, w); bytes_of(&a.image_layout, w); bytes_of(&a.resolve_mode, w);
            bytes_of(&a.load_op, w); bytes_of(&a.store_op, w);
            if a.load_op == vk::AttachmentLoadOp::CLEAR { bytes_of(&a.clear_value, w); }
        }
    };
    barrier = "vkCmdPipelineBarrier2"(info: *const vk::DependencyInfo<'static>) |w| {
        // SAFETY: as Vulkan asks of who calls.
        let info = unsafe { &*info };
        bytes_of(&info.dependency_flags, w);
        w.push(info.memory_barrier_count.into());
        for at in 0..info.memory_barrier_count as usize {
            let b = unsafe { &*info.p_memory_barriers.add(at) };
            bytes_of(&b.src_stage_mask, w); bytes_of(&b.src_access_mask, w); bytes_of(&b.dst_stage_mask, w); bytes_of(&b.dst_access_mask, w);
        }
        w.push(info.buffer_memory_barrier_count.into());
        for at in 0..info.buffer_memory_barrier_count as usize {
            let b = unsafe { &*info.p_buffer_memory_barriers.add(at) };
            bytes_of(&b.src_stage_mask, w); bytes_of(&b.src_access_mask, w); bytes_of(&b.dst_stage_mask, w); bytes_of(&b.dst_access_mask, w);
            bytes_of(&b.buffer, w); w.extend([b.offset, b.size]); w.extend([b.src_queue_family_index, b.dst_queue_family_index].map(u64::from));
        }
        w.push(info.image_memory_barrier_count.into());
        for at in 0..info.image_memory_barrier_count as usize {
            let b = unsafe { &*info.p_image_memory_barriers.add(at) };
            bytes_of(&b.src_stage_mask, w); bytes_of(&b.src_access_mask, w); bytes_of(&b.dst_stage_mask, w); bytes_of(&b.dst_access_mask, w);
            bytes_of(&b.old_layout, w); bytes_of(&b.new_layout, w); bytes_of(&b.image, w); bytes_of(&b.subresource_range, w);
            w.extend([b.src_queue_family_index, b.dst_queue_family_index].map(u64::from));
        }
    };
}

static REAL_UPDATE: AtomicUsize = AtomicUsize::new(0);

unsafe extern "system" fn update_sets(
    device: vk::Device,
    count: u32,
    writes: *const vk::WriteDescriptorSet<'static>,
    copies: u32,
    from: *const vk::CopyDescriptorSet<'static>,
) {
    use ash::vk::Handle;
    if ON.load(Ordering::Relaxed) {
        assert_eq!(copies, 0, "descriptors copied from set to set");
        let mut told = TOLD.lock().unwrap();
        for at in 0..count as usize {
            // SAFETY: as Vulkan asks of who calls.
            unsafe {
                let write = &*writes.add(at);
                for n in 0..write.descriptor_count as usize {
                    let mut words = vec![write.descriptor_type.as_raw() as u64];
                    use vk::DescriptorType as Type;
                    match write.descriptor_type {
                        Type::SAMPLER | Type::COMBINED_IMAGE_SAMPLER | Type::SAMPLED_IMAGE | Type::STORAGE_IMAGE => {
                            let info = &*write.p_image_info.add(n);
                            words.extend([info.sampler.as_raw(), info.image_view.as_raw(), info.image_layout.as_raw() as u64]);
                        }
                        Type::UNIFORM_TEXEL_BUFFER | Type::STORAGE_TEXEL_BUFFER => {
                            words.push((*write.p_texel_buffer_view.add(n)).as_raw());
                        }
                        _ => {
                            let info = &*write.p_buffer_info.add(n);
                            words.extend([info.buffer.as_raw(), info.offset, info.range]);
                        }
                    }
                    told.sets.insert((write.dst_set.as_raw(), write.dst_binding, write.dst_array_element + n as u32), words);
                }
            }
        }
    }
    // SAFETY: the driver's own, with what we were given.
    unsafe {
        let real: vk::PFN_vkUpdateDescriptorSets = std::mem::transmute(REAL_UPDATE.load(Ordering::Relaxed));
        real(device, count, writes, copies, from)
    }
}

/// The commands that are not in the list above, and one function for each.
static OTHERS: Mutex<Vec<String>> = Mutex::new(Vec::new());

unsafe extern "system" fn other<const N: usize>() {
    eprintln!("record_told: {} was recorded and is not written down; see `commands!`", OTHERS.lock().unwrap()[N]);
    std::process::abort();
}

fn not_written_down(name: &str) -> usize {
    macro_rules! sixteen {
        ($($from:literal)*) => { [$(
            other::<{ $from }>, other::<{ $from + 1 }>, other::<{ $from + 2 }>, other::<{ $from + 3 }>,
            other::<{ $from + 4 }>, other::<{ $from + 5 }>, other::<{ $from + 6 }>, other::<{ $from + 7 }>,
            other::<{ $from + 8 }>, other::<{ $from + 9 }>, other::<{ $from + 10 }>, other::<{ $from + 11 }>,
            other::<{ $from + 12 }>, other::<{ $from + 13 }>, other::<{ $from + 14 }>, other::<{ $from + 15 }>,
        )*] };
    }
    let all: [unsafe extern "system" fn(); 128] = sixteen!(0 16 32 48 64 80 96 112);
    let mut others = OTHERS.lock().unwrap();
    others.push(name.to_owned());
    all[others.len() - 1] as *const () as usize
}

unsafe extern "system" fn look_up(device: vk::Device, name: *const c_char) -> vk::PFN_vkVoidFunction {
    // SAFETY: a name of Vulkan, and the function that had this place before.
    let (text, real) = unsafe {
        let real: vk::PFN_vkGetDeviceProcAddr = std::mem::transmute(REAL_LOOKUP.load(Ordering::Relaxed));
        (CStr::from_ptr(name).to_str().unwrap_or_default(), real(device, name))
    };
    let real = real? as *const () as usize;
    let ours = if text == "vkUpdateDescriptorSets" {
        REAL_UPDATE.store(real, Ordering::Relaxed);
        update_sets as *const () as usize
    } else if let Some((place, hook)) = hook_of(text) {
        place.store(real, Ordering::Relaxed);
        hook
    } else if text.starts_with("vkCmd") {
        not_written_down(text)
    } else {
        real
    };
    // SAFETY: a function either way.
    unsafe { std::mem::transmute::<usize, vk::PFN_vkVoidFunction>(ours) }
}

/// From here on all that is told to `gpu` goes through here. Nobody else may
/// use it meanwhile, or have a copy of its functions.
pub(super) fn listen(gpu: &crate::gpu::Gpu) {
    let mut functions = gpu.instance.fp_v1_0().clone();
    REAL_LOOKUP.store(functions.get_device_proc_addr as *const () as usize, Ordering::Relaxed);
    functions.get_device_proc_addr = look_up;
    let instance = ash::Instance::from_parts_1_3(
        gpu.instance.handle(),
        functions.clone(),
        gpu.instance.fp_v1_1().clone(),
        gpu.instance.fp_v1_3().clone(),
    );
    // SAFETY: the same device with other functions, put where the old ones
    // were while nobody looks.
    unsafe {
        let device = ash::Device::load(&functions, gpu.device.handle());
        let eds3 = gpu.eds3.as_ref().map(|_| ash::ext::extended_dynamic_state3::Device::new(&instance, &device));
        std::ptr::from_ref(&gpu.device).cast_mut().write(device);
        std::ptr::from_ref(&gpu.eds3).cast_mut().write(eds3);
    }
}

pub(super) fn start() {
    *TOLD.lock().unwrap() = Told::default();
    ON.store(true, Ordering::SeqCst);
}

pub(super) fn stop() -> Told {
    ON.store(false, Ordering::SeqCst);
    std::mem::take(&mut *TOLD.lock().unwrap())
}
