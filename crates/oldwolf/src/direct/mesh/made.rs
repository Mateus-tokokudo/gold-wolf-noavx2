//! The vertex path of mesh draws against the compute replay on the GPU, over
//! made-up inputs: both must draw the same triangles, in order, with the same
//! outputs. The second test times a batch of draws either way.
//!
//! `OLDWOLF_MESH_MADE=<directory of mesh containers>` turns the tests on, with
//! `OLDWOLF_CORE_MEMORY=1` for the sparse window. `OLDWOLF_MESH_MADE_OUT` is
//! the report, `_ONLY` a list of name prefixes, `_PART=<i>/<n>` a share of the
//! shaders and `_SEEDS` how many inputs each gets.

use std::{collections::HashMap, fmt::Write as _, io::Write as _};

use super::*;
use crate::{
    direct::bindless::{self, CANONICAL_VIEWS},
    spirv::{
        self,
        lower::{BINDING_TEXEL_SAMPLED, BINDING_TEXEL_STORAGE, Compiled, PushWord, mesh::{GROUP_BASE, HEADER, HEADER_BYTES, Replay}},
        mesh::vertex::{ConstExpr, copies::Listing},
        words::{Module, Type, op, push, string},
    },
};
use victory_shader::native::RootType;

/// Every address a program computes from a base in the middle of the window
/// and a 32-bit offset is inside it. The window repeats `POOL` bytes.
const WINDOW: u64 = 8 << 30;
const MIDDLE: u64 = 2 << 30;
const POOL: u64 = 64 << 20;
/// Bytes of one buffer of a scene (topology, list, record, index).
const REGION: u64 = 64 << 10;
const REGIONS: u64 = 5;
const MAX_GROUPS: u32 = 12;
/// Vertices of one group in the capture buffer.
const GROUP_VERTICES: u32 = 128;
const MARKER: u32 = 0xdead_beef;
const TABLES: u32 = 17 * 0x1000;
const HEAP: u32 = 0x10_0000;

fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn mix2(a: u64, b: u64) -> u64 {
    mix(a.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ mix(b.wrapping_add(0x123_4567)))
}

/// Small integers, pairs of halves and small floats.
fn made_word(at: u64) -> u32 {
    let r = mix2(3, at);
    let (x, pick) = (r >> 32, r & 0xff);
    if pick < 130 {
        [0, 1, 2, 3, 4, 0x1_0001, 0x2_0003, 0x100_0000, 8, 40][(x % 10) as usize]
    } else if pick < 150 {
        // Halves between 1/2 and 2, of either sign.
        let half = |x: u64| (0x3800 + (x % 0x800) as u32) | ((x >> 11) as u32 & 1) << 15;
        half(x) | half(x >> 12) << 16
    } else {
        ((x % 4001) as f32 / 1000.0 - 1.0).to_bits()
    }
}

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u32) -> u32 {
        self.0 = self.0.wrapping_add(1);
        ((mix2(17, self.0) >> 20) % u64::from(n)) as u32
    }
}

fn mapped(buffer: &Buffer) -> *mut u32 {
    buffer.mapping().expect("mapped buffer").as_ptr().cast()
}

struct World {
    gpu: Arc<Gpu>,
    layout: vk::PipelineLayout,
    set: vk::DescriptorSet,
    capture_set: vk::DescriptorSet,
    records: Buffer,
    window: Buffer,
    special: Arc<Buffer>,
    capture: Buffer,
    floats: vk::BufferView,
    /// The `R32_UINT` view of each region of `special`.
    lists: Vec<vk::BufferView>,
    commands: vk::CommandPool,
    fence: vk::Fence,
    queries: vk::QueryPool,
    views: u32,
    /// Record slots a scene has replaced.
    replaced: Vec<(u32, bool)>,
    _held: Vec<Buffer>,
}

impl World {
    fn new(gpu: &Arc<Gpu>, scenes: u64) -> Result<Self> {
        let d = &gpu.device;
        let pool = Buffer::new(gpu, POOL, Placement::Mapped)?;
        for at in 0..POOL / 4 {
            // SAFETY: inside the mapping.
            unsafe { mapped(&pool).add(at as usize).write(made_word(at)) };
        }
        let window = Buffer::sparse(gpu, WINDOW, false)?;
        let binds: Vec<_> = (0..WINDOW / POOL)
            .map(|i| vk::SparseMemoryBind {
                resource_offset: i * POOL,
                size: POOL,
                memory: pool.device_memory(),
                memory_offset: 0,
                flags: vk::SparseMemoryBindFlags::empty(),
            })
            .collect();
        let special = Arc::new(Buffer::new(gpu, scenes * REGIONS * REGION, Placement::Mapped)?);
        let capture = Buffer::new(gpu, 16 << 20, Placement::Mapped)?;
        let zeros = Buffer::new(gpu, 65_536, Placement::Mapped)?;
        // SAFETY: test-owned objects, waited on before their next use. They
        // live as long as the test process.
        unsafe {
            mapped(&zeros).write_bytes(0, 16_384);
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let buffer_binds = [vk::SparseBufferMemoryBindInfo::default().buffer(window.handle).binds(&binds)];
            d.queue_bind_sparse(gpu.queue, &[vk::BindSparseInfo::default().buffer_binds(&buffer_binds)], fence)?;
            d.wait_for_fences(&[fence], true, u64::MAX)?;
            d.reset_fences(&[fence])?;

            let (set_layout, unused, views, samplers, _) = bindless::create_layout(gpu, CANONICAL_VIEWS)?;
            gpu.buffer_views.forget(d, unused);
            d.destroy_pipeline_layout(unused, None);
            let binding = [vk::DescriptorSetLayoutBinding::default()
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX)];
            let capture_layout =
                d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding), None)?;
            let ranges = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::ALL).size(128)];
            let layout = d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[set_layout, capture_layout])
                    .push_constant_ranges(&ranges),
                None,
            )?;
            let size = |ty, descriptor_count| vk::DescriptorPoolSize { ty, descriptor_count };
            let sizes = [
                size(vk::DescriptorType::STORAGE_BUFFER, 3),
                size(vk::DescriptorType::SAMPLED_IMAGE, views),
                size(vk::DescriptorType::STORAGE_IMAGE, views),
                size(vk::DescriptorType::SAMPLER, samplers),
                size(vk::DescriptorType::UNIFORM_TEXEL_BUFFER, views),
                size(vk::DescriptorType::STORAGE_TEXEL_BUFFER, views),
            ];
            let sets = d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
                    .max_sets(2)
                    .pool_sizes(&sizes),
                None,
            )?;
            let sets = d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(sets)
                    .set_layouts(&[set_layout, capture_layout]),
            )?;
            // The words after the records name the page that reads past a buffer go to.
            let record_bytes = u64::from(views) * 32 + 8;
            let records = Buffer::new(gpu, record_bytes, Placement::Mapped)?;
            mapped(&records).add(views as usize * 8).cast::<u64>().write_unaligned(zeros.address);
            let usage = Buffer::new(gpu, u64::from(views.div_ceil(32)) * 4 + 8, Placement::Mapped)?;
            let view = |buffer: vk::Buffer, format, offset, range| {
                let info = vk::BufferViewCreateInfo::default().buffer(buffer).format(format).offset(offset).range(range);
                d.create_buffer_view(&info, None)
            };
            let floats = view(pool.handle, vk::Format::R32G32B32A32_SFLOAT, 0, 1 << 20)?;
            let lists = (0..scenes * REGIONS)
                .map(|i| view(special.handle, vk::Format::R32_UINT, i * REGION, REGION))
                .collect::<Result<Vec<_>, _>>()?;
            let whole = |buffer: &Buffer| [vk::DescriptorBufferInfo::default().buffer(buffer.handle).range(vk::WHOLE_SIZE)];
            let all = vec![floats; views as usize];
            let write = |set, binding, ty| {
                vk::WriteDescriptorSet::default().dst_set(set).dst_binding(binding).descriptor_type(ty)
            };
            d.update_descriptor_sets(
                &[
                    write(sets[0], 0, vk::DescriptorType::STORAGE_BUFFER).buffer_info(&whole(&records)),
                    write(sets[0], 6, vk::DescriptorType::STORAGE_BUFFER).buffer_info(&whole(&usage)),
                    write(sets[1], 0, vk::DescriptorType::STORAGE_BUFFER).buffer_info(&whole(&capture)),
                    write(sets[0], BINDING_TEXEL_SAMPLED, vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                        .texel_buffer_view(&all),
                    write(sets[0], BINDING_TEXEL_STORAGE, vk::DescriptorType::STORAGE_TEXEL_BUFFER)
                        .texel_buffer_view(&all),
                ],
                &[],
            );
            let world = Self {
                gpu: gpu.clone(),
                layout,
                set: sets[0],
                capture_set: sets[1],
                records,
                window,
                special,
                capture,
                floats,
                lists,
                commands: d.create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
                        .queue_family_index(gpu.family),
                    None,
                )?,
                fence,
                queries: d.create_query_pool(
                    &vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2),
                    None,
                )?,
                views,
                replaced: Vec::new(),
                _held: vec![pool, zeros, usage],
            };
            for slot in 0..views {
                world.record(slot, world.default_record(slot));
            }
            Ok(world)
        }
    }

    fn default_record(&self, slot: u32) -> [u32; 8] {
        let r = mix2(77, u64::from(slot));
        if r % 16 == 0 {
            return [0; 8];
        }
        let base = self.window.address + MIDDLE + (r >> 24) % POOL / 16 * 16;
        let size = if r % 16 == 1 { 64 } else { 0x8_0000 };
        let stride = [4, 16, 32, 64][(r >> 8) as usize % 4];
        [base as u32, (base >> 32) as u32, size, stride, 0, (r >> 12) as u32 % 3, 0, 0]
    }

    fn record(&self, slot: u32, words: [u32; 8]) {
        assert!(slot < self.views, "record {slot:#x} outside the table");
        // SAFETY: inside the mapping; no work that reads it is pending.
        unsafe { mapped(&self.records).add(slot as usize * 8).cast::<[u32; 8]>().write(words) };
    }

    fn texels(&self, slot: u32, view: vk::BufferView) {
        let views = [view];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.set)
            .dst_binding(BINDING_TEXEL_SAMPLED)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
            .texel_buffer_view(&views);
        // SAFETY: no work that reads the descriptor is pending.
        unsafe { self.gpu.device.update_descriptor_sets(&[write], &[]) };
    }

    fn restore(&mut self) {
        for (slot, texels) in std::mem::take(&mut self.replaced) {
            self.record(slot, self.default_record(slot));
            if texels {
                self.texels(slot, self.floats);
            }
        }
    }

    /// Records, submits and waits. Returns the milliseconds between the two
    /// timestamps, if `work` writes them, and those of the recording.
    fn run(&self, work: impl FnOnce(&ash::Device, vk::CommandBuffer) -> Result<()>) -> Result<(f64, f64)> {
        let d = &self.gpu.device;
        // SAFETY: test-owned objects, waited on here.
        unsafe {
            let info = vk::CommandBufferAllocateInfo::default().command_pool(self.commands).command_buffer_count(1);
            let cmd = d.allocate_command_buffers(&info)?[0];
            let start = std::time::Instant::now();
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            d.cmd_reset_query_pool(cmd, self.queries, 0, 2);
            d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, self.queries, 0);
            work(d, cmd)?;
            d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, self.queries, 1);
            let host = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&host));
            d.end_command_buffer(cmd)?;
            let recorded = start.elapsed().as_secs_f64() * 1e3;
            let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            d.queue_submit2(self.gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&commands)], self.fence)?;
            d.wait_for_fences(&[self.fence], true, 20_000_000_000).context("GPU work of a mesh test")?;
            d.reset_fences(&[self.fence])?;
            let mut stamps = [0u64; 2];
            d.get_query_pool_results(self.queries, 0, &mut stamps, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)?;
            d.free_command_buffers(self.commands, &[cmd]);
            let ticks = stamps[1].saturating_sub(stamps[0]) as f64;
            Ok((ticks * f64::from(self.gpu.timestamp_period) * 1e-6, recorded))
        }
    }
}

fn compile(container: &[u8], v2: bool, replay: bool) -> Result<Compiled, String> {
    let mut sampler = |_: [u32; 4]| 0;
    spirv::with_replay_only(replay, || {
        spirv::with_v2(v2, || spirv::with_wave_sections(true, || spirv::lower::compile(container, &mut sampler)))
    })
}

fn instructions(words: &[u32]) -> impl Iterator<Item = &[u32]> {
    let mut at = 5;
    std::iter::from_fn(move || {
        let head = *words.get(at)?;
        let inst = &words[at..at + (head >> 16) as usize];
        at += inst.len();
        Some(inst)
    })
}

/// The program with floats too small for the usual form made zero, as the
/// console's are. Vulkan leaves that to the driver, and AMD's does it in
/// vertex shaders and not in compute shaders. `OLDWOLF_MESH_MADE_TINY=1`
/// leaves it at that. With `OLDWOLF_MESH_MADE_APART=1` no product is fused with
/// a sum, which the driver otherwise does as it likes in each program.
fn flushed(words: &[u32]) -> Vec<u32> {
    if std::env::var_os("OLDWOLF_MESH_MADE_TINY").is_some() {
        return words.to_vec();
    }
    let mut out = words[..5].to_vec();
    push(&mut out, op::CAPABILITY, &[4465]); // DenormFlushToZero
    let apart = std::env::var_os("OLDWOLF_MESH_MADE_APART").is_some();
    let sums = [op::F_ADD, op::F_SUB, op::F_MUL];
    let (mut named, mut main, mut done, mut typed) = (false, 0, false, false);
    for inst in instructions(words) {
        let code = inst[0] as u16;
        if apart && (op::TYPE_VOID..=op::TYPE_FUNCTION).contains(&code) && !std::mem::replace(&mut typed, true) {
            for sum in instructions(words).filter(|i| sums.contains(&(i[0] as u16))) {
                push(&mut out, op::DECORATE, &[sum[2], 42]); // NoContraction
            }
        }
        if code != op::CAPABILITY && !std::mem::replace(&mut named, true) {
            push(&mut out, op::EXTENSION, &string("SPV_KHR_float_controls"));
        }
        if code == op::ENTRY_POINT {
            main = inst[2];
        } else if main != 0 && !std::mem::replace(&mut done, true) {
            push(&mut out, op::EXECUTION_MODE, &[main, 4460, 32]);
        }
        out.extend(inst);
    }
    out
}

/// Why the made-up inputs do not suit a program.
fn unsuited(program: &Compiled) -> Option<&'static str> {
    for inst in instructions(&program.words) {
        match inst[0] as u16 {
            op::TYPE_IMAGE if inst[3] != 5 => return Some("samples images"),
            op::LOOP_MERGE => return Some("loops over its data"),
            _ => {}
        }
    }
    program.push.iter().any(|p| p.index >= GROUP_BASE).then_some("more root words than fit beside the group")
}

/// Rows of the vertex program's outputs.
fn rows(program: &Compiled) -> Vec<u32> {
    program.io_vars.iter().filter(|v| !v.1).map(|v| v.2).collect()
}

const INPUT: u32 = 1;
const OUTPUT: u32 = 3;
const LOCATION: u32 = 30;
const BUILT_IN: u32 = 11;

/// The vertex program with its outputs also written to the capture buffer, by
/// vertex index. (A geometry shader that reads them gets zeros for some rows
/// of a few vertices on this driver, even of rows that are the same for all.)
fn captured(words: &[u32], rows: &[u32], stride: u32) -> Vec<u32> {
    let find = |code: u16, tail: &[u32]| {
        let all = instructions(words).filter(move |inst| inst[0] as u16 == code);
        all.filter(|inst| inst[2..] == *tail).map(|inst| inst[1]).next()
    };
    let u = find(op::TYPE_INT, &[32, 0]).expect("u32");
    let f = find(op::TYPE_FLOAT, &[32]).expect("f32");
    let f4 = find(op::TYPE_VECTOR, &[f, 4]).expect("vec4");
    // Output and input variables by location or built-in.
    let classes: HashMap<u32, u32> =
        instructions(words).filter(|i| i[0] as u16 == op::VARIABLE).map(|i| (i[2], i[3])).collect();
    let named = |class: u32, kind: u32, value: u32| {
        instructions(words)
            .filter(|i| i[0] as u16 == op::DECORATE && i[2..] == [kind, value])
            .find(|i| classes.get(&i[1]) == Some(&class))
            .map(|i| i[1])
    };
    let index = named(INPUT, BUILT_IN, 42).expect("VertexIndex");
    let mut outputs: Vec<_> = rows.iter().map(|&row| (named(OUTPUT, LOCATION, row).expect("an output row"), row + 1)).collect();
    outputs.push((named(OUTPUT, BUILT_IN, 0).expect("Position"), 0));

    let mut next = words[3];
    let mut id = || {
        next += 1;
        next - 1
    };
    let [list, block, ptr, capture] = [id(), id(), id(), id()];
    let mut types = Vec::new();
    push(&mut types, op::TYPE_RUNTIME_ARRAY, &[list, f4]);
    push(&mut types, op::TYPE_STRUCT, &[block, list]);
    push(&mut types, op::TYPE_POINTER, &[ptr, 12, block]); // StorageBuffer
    let slot = find(op::TYPE_POINTER, &[12, f4]).unwrap_or_else(|| {
        let slot = id();
        push(&mut types, op::TYPE_POINTER, &[slot, 12, f4]);
        slot
    });
    push(&mut types, op::VARIABLE, &[ptr, capture, 12]);
    let mut constant = |value: u32| {
        let c = id();
        push(&mut types, op::CONSTANT, &[u, c, value]);
        c
    };
    let (zero, step) = (constant(0), constant(stride));
    let places: Vec<_> = outputs.iter().map(|&(var, row)| (var, constant(row))).collect();
    let mut named = Vec::new();
    for tail in [
        &[list, 6, 16][..],  // ArrayStride
        &[block, 2],         // Block
        &[capture, 34, 1],   // DescriptorSet
        &[capture, 33, 0],   // Binding
    ] {
        push(&mut named, op::DECORATE, tail);
    }
    push(&mut named, op::MEMBER_DECORATE, &[block, 0, 35, 0]); // Offset

    let mut out = words[..5].to_vec();
    let (mut main, mut inside, mut typed, mut bodies) = (0, false, false, false);
    for inst in instructions(words) {
        let code = inst[0] as u16;
        if (op::TYPE_VOID..=op::TYPE_FUNCTION).contains(&code) && !std::mem::replace(&mut typed, true) {
            out.extend(&named);
        }
        if code == op::FUNCTION {
            if !std::mem::replace(&mut bodies, true) {
                out.extend(&types);
            }
            inside = inst[2] == main;
        }
        if code == op::ENTRY_POINT {
            main = inst[2];
            let mut operands = inst[1..].to_vec();
            operands.push(capture);
            push(&mut out, code, &operands);
            continue;
        }
        if code == op::RETURN && inside {
            let [i, base] = [id(), id()];
            push(&mut out, op::LOAD, &[u, i, index]);
            push(&mut out, op::I_MUL, &[u, base, i, step]);
            for &(var, row) in &places {
                let [value, at, to] = [id(), id(), id()];
                push(&mut out, op::LOAD, &[f4, value, var]);
                push(&mut out, op::I_ADD, &[u, at, base, row]);
                push(&mut out, op::ACCESS_CHAIN, &[slot, to, capture, zero, at]);
                push(&mut out, op::STORE, &[to, value]);
            }
        }
        out.extend(inst);
    }
    out[3] = next;
    out
}

/// Reads every row, so that no path may leave one out.
fn sum_shader(rows: &[u32]) -> Vec<u32> {
    let mut m = Module::new();
    m.capability(1);
    m.capability(11);
    let f = m.f32();
    let f4 = m.vec(f, 4);
    let (in_f4, out_f4) = (m.ty(Type::Pointer(INPUT, f4)), m.ty(Type::Pointer(OUTPUT, f4)));
    let color = m.variable(out_f4, OUTPUT);
    m.decorate(color, &[LOCATION, 0]);
    let mut interface = vec![color];
    let inputs: Vec<_> = rows
        .iter()
        .map(|&row| {
            let var = m.variable(in_f4, INPUT);
            m.decorate(var, &[LOCATION, row]);
            interface.push(var);
            var
        })
        .collect();
    let void = m.ty(Type::Void);
    let ty = m.ty(Type::Function(void));
    let main = m.id();
    m.emit(op::FUNCTION, &[void, main, 0, ty]);
    let entry = m.id();
    m.label(entry);
    let one = m.const_f32(1.0);
    let mut sum = m.value(op::COMPOSITE_CONSTRUCT, f4, &[one, one, one, one]);
    for var in inputs {
        let value = m.value(op::LOAD, f4, &[var]);
        sum = m.value(op::F_ADD, f4, &[sum, value]);
    }
    m.emit(op::STORE, &[color, sum]);
    m.emit(op::RETURN, &[]);
    m.emit(op::FUNCTION_END, &[]);
    m.entry_point(4, main, "main", &interface);
    m.execution_mode(main, &[7]); // OriginUpperLeft
    m.finish(0, 1)
}

const COLOR: vk::Format = vk::Format::R16G16B16A16_SFLOAT;

/// Without a pixel shader nothing is rasterized; with one each triangle
/// covers at most the one pixel of the scissor.
fn graphics_pipeline(world: &World, vertex: &[u32], pixel: Option<&[u32]>) -> Result<vk::Pipeline> {
    let d = &world.gpu.device;
    // SAFETY: plain creation; the modules end with this call.
    unsafe {
        let module = |words: &[u32]| d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None);
        let modules: Vec<_> = std::iter::once(vertex).chain(pixel).map(module).collect::<Result<_, _>>()?;
        let stage = |module, stage| vk::PipelineShaderStageCreateInfo::default().stage(stage).module(module).name(c"main");
        let both = [vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT];
        let stages: Vec<_> = modules.iter().zip(both).map(|(&module, at)| stage(module, at)).collect();
        let input = vk::PipelineVertexInputStateCreateInfo::default();
        let assembly =
            vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewports = [vk::Viewport { x: 0.0, y: 0.0, width: 64.0, height: 64.0, min_depth: 0.0, max_depth: 1.0 }];
        let scissors = [vk::Rect2D { offset: vk::Offset2D { x: 32, y: 32 }, extent: vk::Extent2D { width: 1, height: 1 } }];
        let viewport = vk::PipelineViewportStateCreateInfo::default().viewports(&viewports).scissors(&scissors);
        let raster = vk::PipelineRasterizationStateCreateInfo::default().rasterizer_discard_enable(pixel.is_none()).line_width(1.0);
        let samples = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let blends = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blends);
        let formats = [COLOR];
        let mut rendering = vk::PipelineRenderingCreateInfo::default();
        if pixel.is_some() {
            rendering = rendering.color_attachment_formats(&formats);
        }
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&input)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&samples)
            .layout(world.layout)
            .push_next(&mut rendering);
        if pixel.is_some() {
            info = info.color_blend_state(&blend);
        }
        let made = d.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None);
        for module in modules {
            d.destroy_shader_module(module, None);
        }
        Ok(made.map_err(|(_, e)| e)?[0])
    }
}

/// One draw: the root words of either program and what the runtime made of it.
struct Scene {
    groups: u32,
    meshlets: u32,
    old: [u32; 32],
    new: [u32; 32],
    prepared: PreparedMesh<'static>,
    what: String,
}

struct Slots {
    tables: u32,
    heap: u32,
    seed: u64,
    consts: HashMap<(u8, u32), u32>,
}

impl Slots {
    fn constant(&self, slot: u8, dword: u32) -> u32 {
        self.consts
            .get(&(slot, dword))
            .copied()
            .unwrap_or((mix2(self.seed ^ 5, u64::from(slot) << 32 | u64::from(dword)) as u32) & 0x7c)
    }

    fn eval(&self, e: ConstExpr) -> u32 {
        e.eval(self.constant(e.slot, e.dword))
    }

    fn table(&self, slot: u8) -> u32 {
        self.tables + 0x1000 * u32::from(slot)
    }

    fn of(&self, descriptor: MeshDescriptor) -> u32 {
        match descriptor {
            MeshDescriptor::Table { slot, byte_offset } => self.table(slot) + byte_offset / 32,
            MeshDescriptor::Heap { byte_offset } => self.heap + byte_offset / 32,
            MeshDescriptor::Indexed { table_slot, heap, expr, byte_offset } => {
                (if heap { self.heap } else { self.table(table_slot) }) + (self.eval(expr) + byte_offset) / 32
            }
        }
    }

    fn push(&self, world: &World, program: &Compiled) -> [u32; 32] {
        let mut words = [0; 32];
        for p in &program.push {
            words[p.index as usize] = self.root(world, p);
        }
        words
    }

    fn root(&self, world: &World, p: &PushWord) -> u32 {
        match p.root {
            RootType::Table => self.table(p.slot),
            RootType::ResourceHeap => self.heap,
            RootType::SamplerHeap => 0x800,
            RootType::Constants => self.constant(p.slot, p.dword),
            _ => {
                let r = mix2(self.seed ^ 9, u64::from(p.slot));
                let address = world.window.address + MIDDLE + r % POOL / 256 * 256;
                if p.dword == 0 { address as u32 } else { (address >> 32) as u32 }
            }
        }
    }
}

/// Makes the inputs of one draw in the regions of `place`.
fn scene(
    world: &mut World,
    runtime: &mut Runtime,
    replay: &Compiled,
    program: &Compiled,
    meta: MeshMeta,
    seed: u64,
    place: u64,
    fixed_groups: Option<u32>,
) -> Result<Scene> {
    let mut r = Rng(mix(seed));
    let mut slots = Slots {
        tables: r.below(HEAP - TABLES) & !0xf,
        heap: HEAP + (r.below(0x4_0000) & !0xf),
        seed,
        consts: HashMap::new(),
    };
    let mut meshlets = 1 + r.below(6);
    let mut groups = fixed_groups.unwrap_or_else(|| 1 + r.below(MAX_GROUPS));
    let (mut shift, mut listing, mut recorded) = (0, false, false);
    match meta.selection {
        MeshSelection::Copies(c) => {
            if seed % 3 != 0 {
                shift = 1 + r.below(5);
            }
            if shift != 0 || r.below(3) == 0 {
                meshlets = 1;
            }
            recorded = seed % 8 != 7;
            listing = c.lists.is_some() && r.below(4) != 0;
            let rest = if recorded { r.below(64) } else { r.below(32) << 10 | r.below(16) };
            let word = shift << 29 | u32::from(listing) << 28 | u32::from(recorded) << 27 | rest;
            slots.consts.insert((c.slot, c.dword), word);
        }
        MeshSelection::FlaggedList { flag_slot, flag_dword, flag_mask, list_when_nonzero, direct_mod, .. } => {
            listing = r.below(2) == 1;
            let flag = if listing == list_when_nonzero { flag_mask } else { 0 };
            slots.consts.insert((flag_slot, flag_dword), flag | (r.below(32) << 10 | r.below(16)) & !flag_mask);
            if !listing && !direct_mod {
                groups = groups.min(meshlets);
            }
        }
        MeshSelection::Direct => groups = groups.min(meshlets),
        _ => {}
    }

    let mut regions: Vec<u32> = Vec::new();
    let mut region = |world: &mut World, slot: u32| -> Result<u64> {
        if let Some(i) = regions.iter().position(|&s| s == slot) {
            return Ok((place * REGIONS + i as u64) * REGION);
        }
        ensure!((regions.len() as u64) < REGIONS, "more buffers than a scene has");
        ensure!(!world.replaced.iter().any(|&(s, _)| s == slot), "another scene's descriptor");
        let offset = (place * REGIONS + regions.len() as u64) * REGION;
        regions.push(slot);
        for i in 0..REGION / 4 {
            // SAFETY: inside the mapping; no work that reads it is pending.
            unsafe { mapped(&world.special).add((offset / 4 + i) as usize).write(made_word(mix2(seed, i) & 0xff_ffff)) };
        }
        let address = world.special.address + offset;
        world.record(slot, [address as u32, (address >> 32) as u32, REGION as u32, 4, 0, 0, 0, 0]);
        world.replaced.push((slot, false));
        Ok(offset)
    };
    let special = world.special.clone();
    let poke = |region: u64, at: u32, word: u32| {
        assert!(u64::from(at) + 4 <= REGION, "a made-up input past its buffer");
        // SAFETY: inside the mapping; no work that reads it is pending.
        unsafe { mapped(&special).add((region / 4) as usize + at as usize / 4).write(word) };
    };

    // The topology: a header per meshlet, the triangles, the vertex indices.
    let max = 128 >> shift;
    let low = max.min(3);
    let topology = region(world, slots.of(meta.topology))?;
    // To time: every triangle of a grid eight vertices wide, row by row, as a
    // mesh has them. Corners at random find nothing in the vertex cache.
    let grid = fixed_groups.is_some() && std::env::var_os("OLDWOLF_MESH_MADE_RANDOM").is_none();
    let counts: Vec<_> = (0..meshlets)
        .map(|_| {
            let (v, t) = (low + r.below(max + 1 - low), 1 + r.below(max));
            match v.min(80) {
                _ if !grid => (v, t),
                v @ 16.. => (v / 8 * 8, max.min(14 * (v / 8 - 1))),
                v => (v, v - 2),
            }
        })
        .collect();
    let triangles: u32 = counts.iter().map(|c| c.1).sum();
    poke(topology, 0, meshlets);
    poke(topology, 4, triangles);
    let start = meshlets * 16 + 12;
    let (mut t0, mut v0) = (0, 0);
    for (m, &(v, t)) in counts.iter().enumerate() {
        let at = 12 + 16 * m as u32;
        poke(topology, at, (v - 1) | (t - 1) << 7);
        poke(topology, at + 4, v0 | t0 << 16);
        for k in 0..t {
            let [a, b, c] = if grid && v >= 16 {
                let cell = k / 2;
                let a = cell / 7 * 8 + cell % 7;
                if k % 2 == 0 { [a, a + 1, a + 8] } else { [a + 1, a + 9, a + 8] }
            } else if grid {
                [k, k + 1, k + 2]
            } else {
                [r.below(v), r.below(v), r.below(v)]
            };
            poke(topology, start + (t0 + k) * 4, a | b << 7 | c << 14);
        }
        t0 += t;
        v0 += v;
    }
    for k in 0..v0.div_ceil(2) {
        poke(topology, start + (t0 + k) * 4, r.below(1000) | r.below(1000) << 16);
    }

    // The list, as the runtime would find it.
    let mut list = None;
    let mut record = None;
    let mut near = |source: ListSource| {
        let base = source.base_elem.map_or(0, |e| slots.eval(e)).wrapping_add(source.base_const);
        list = Some((slots.of(source.descriptor), base, source.entry_mask));
    };
    let mut direct_mod = false;
    let copies = match meta.selection {
        MeshSelection::Direct => None,
        MeshSelection::DirectMod => {
            direct_mod = true;
            None
        }
        MeshSelection::List(source) => {
            near(source);
            None
        }
        MeshSelection::FlaggedList { list: source, direct_mod: wraps, .. } => {
            if listing {
                near(source);
            } else {
                direct_mod = wraps;
            }
            None
        }
        MeshSelection::Copies(c) => {
            direct_mod = true;
            Some(c)
        }
    };
    if let Some(c) = copies
        && let Some(lists) = c.lists
    {
        let word = slots.constant(c.slot, c.dword);
        ensure!(u32::from(c.shift(word)) == shift, "another word for the copies");
        match c.listing(word) {
            Listing::None => {}
            Listing::Near => near(lists.near),
            Listing::Recorded => {
                let first = if r.below(5) == 0 { 0x7fff } else { r.below(100) };
                let elements = r.below((groups << shift) + 3);
                let at = region(world, slots.of(lists.record))?;
                let offset = slots.eval(lists.record_at);
                poke(at, offset, elements << 15 | first);
                record = Some(at + u64::from(offset));
                let index = 40 + r.below(20);
                let at = region(world, slots.of(lists.index))?;
                poke(at, lists.index_at, index);
                let MeshDescriptor::Indexed { table_slot, heap, .. } = lists.near.descriptor else {
                    anyhow::bail!("unqualified copy list descriptor")
                };
                let table = if heap { slots.heap } else { slots.table(table_slot) };
                list = Some((table + index, 0, lists.near.entry_mask));
            }
        }
    }
    let list = match list {
        None => None,
        Some((slot, base, mask)) => {
            let at = region(world, slot)?;
            for e in 0..(REGION / 4) as u32 {
                let h = mix2(seed ^ 21, u64::from(e)) >> 20;
                let entry = if h % 5 == 0 { u32::MAX } else { (h >> 8) as u32 % meshlets | (h >> 30) as u32 % 50 << 16 };
                poke(at, e * 4, entry);
            }
            world.texels(slot, world.lists[(at / REGION) as usize]);
            world.replaced.push((slot, true));
            let skip = u64::from(base) * 4;
            ensure!(skip + 4096 <= REGION, "the list starts too far in: {base}");
            Some((world.special.clone(), at + skip, REGION - skip, ((REGION - skip) / 4) as u32, mask))
        }
    };

    // From here on as `prepare_pass`.
    let source = world.special.clone();
    let topo = runtime.get_or_create_topology(&source, topology, REGION, None, 0)?;
    let mut table = None;
    let mut kept = false;
    let mut planned = "own".to_owned();
    if copies.is_some() || direct_mod && copies::tables() {
        let declared = declared_meshlets(&source, topology, REGION);
        ensure!(declared == Some(meshlets), "declared {declared:?} of {meshlets} meshlets");
        let plan = copies::plan(shift as u8, list.is_some() && shift == 0, declared, Some(groups))?;
        planned = format!("{plan:?}");
        match plan {
            copies::Plan::Meshlets => kept = true,
            copies::Plan::Table { groups } => {
                kept = true;
                let address = source.address + topology;
                table = Some(runtime.get_or_create_table(&topo, address, shift as u8, groups, None, 0)?);
            }
            copies::Plan::PerDraw => {}
        }
    }
    let list = list.filter(|_| shift == 0);
    let elements = copies.is_some() && !kept;
    let max_groups = match &list {
        _ if kept => 0,
        None if elements || direct_mod && groups > meshlets => groups,
        None => 0,
        Some((_, _, _, limit, _)) => groups.min(*limit),
    };
    let what = format!("groups {groups} meshlets {meshlets} shift {shift} listing {listing} recorded {recorded} {planned}");
    let prepared = PreparedMesh {
        topology: topo,
        source: (source.clone(), topology, REGION),
        guest: None,
        list,
        direct_mod,
        table,
        elements,
        record: record.filter(|_| elements).map(|at| (source, at)),
        args: None,
        direct_groups: groups,
        max_groups,
        scratch_offset: place * u64::from(MAX_GROUPS) * 20,
        label: Default::default(),
        guard_count_cap: 0,
        guard_count_offset: None,
        count_slot: None,
    };
    Ok(Scene { groups, meshlets, old: slots.push(world, replay), new: slots.push(world, program), prepared, what })
}

fn barrier(d: &ash::Device, cmd: vk::CommandBuffer) {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let written = [vk::MemoryBarrier2::default()
        .src_stage_mask(S::COMPUTE_SHADER)
        .src_access_mask(SHADER_WRITES)
        .dst_stage_mask(S::COMPUTE_SHADER | S::VERTEX_SHADER | S::INDEX_INPUT | S::DRAW_INDIRECT)
        .dst_access_mask(A::SHADER_STORAGE_READ | A::INDEX_READ | A::INDIRECT_COMMAND_READ)];
    // SAFETY: recording into the caller's command buffer.
    unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&written)) };
}

/// The dispatches that `record_chunk_prep` puts before the draw: the mesh's
/// own, if `decode`, or the draw's.
fn prepare(runtime: &Runtime, d: &ash::Device, cmd: vk::CommandBuffer, mesh: &PreparedMesh<'_>, decode: bool) {
    let dispatch = |pipeline, push: &[u8], groups| {
        // SAFETY: recording into the caller's command buffer.
        unsafe {
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            d.cmd_push_constants(cmd, runtime.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            d.cmd_dispatch(cmd, groups, 1, 1);
        }
    };
    if decode {
        for kept in std::iter::once(&mesh.topology).chain(&mesh.table) {
            let (by_group, push, groups) = mesh.decode_job(kept);
            dispatch(if by_group { runtime.copies_pipeline } else { runtime.decode_pipeline }, &push, groups);
        }
    } else if mesh.max_groups > 0 {
        let (listed, push) = mesh.draws_job(runtime.scratch.address + mesh.scratch_offset, 0).expect("a draw's commands");
        let pipeline = if listed { runtime.elements_pipeline } else { runtime.draws_pipeline };
        dispatch(pipeline, &push, mesh.max_groups.div_ceil(64));
    }
}

fn bytes(words: &[u32; 32]) -> [u8; 128] {
    let mut out = [0; 128];
    for (to, word) in out.chunks_exact_mut(4).zip(words) {
        to.copy_from_slice(&word.to_le_bytes());
    }
    out
}

/// Where a replay writes a draw: header, commands, indices, vertices.
struct ReplayPlace {
    groups: u32,
    header: u64,
    draws: u64,
    indices: u64,
    first_index: u32,
    vertices: u64,
}

impl ReplayPlace {
    fn bytes(replay: Replay, groups: u32) -> [u64; 3] {
        let g = u64::from(groups);
        [
            g * 20,
            g * u64::from(replay.primitives) * 12,
            (g * u64::from(replay.vertices + 1) * u64::from(replay.vertex_bytes)).next_multiple_of(16),
        ]
    }

    /// The words of the header at `HEADER`.
    fn header(&self) -> [u32; HEADER_BYTES as usize / 4] {
        let half = |a: u64| [a as u32, (a >> 32) as u32];
        let ([a, b], [c, d], [e, f]) = (half(self.vertices), half(self.indices), half(self.draws));
        [self.groups, 1, 1, self.first_index, a, b, c, d, e, f, 0, 0]
    }

    fn push(&self, words: &[u32; 32]) -> [u8; 128] {
        let mut words = *words;
        words[GROUP_BASE as usize] = 0;
        words[HEADER as usize] = self.header as u32;
        words[HEADER as usize + 1] = (self.header >> 32) as u32;
        bytes(&words)
    }
}

#[derive(Default)]
struct Tally {
    draws: u32,
    groups: u32,
    triangles: u64,
    empty: u32,
    values: u64,
    /// Zeros of the other sign, and NaNs of other bits.
    alike: u64,
    /// A NaN or an infinity on one side only.
    odd: u64,
    /// Values with other bits, by distance in units in the last place.
    near: [u64; 4],
    wrong: u32,
    first: Option<String>,
}

fn distance(a: u32, b: u32) -> u32 {
    let order = |x: u32| if x >> 31 == 1 { 0x8000_0000 - i64::from(x & 0x7fff_ffff) } else { 0x8000_0000 + i64::from(x) };
    (order(a) - order(b)).unsigned_abs().min(u64::from(u32::MAX)) as u32
}

impl Tally {
    fn value(&mut self, a: u32, b: u32, place: impl Fn() -> String) {
        self.values += 1;
        if a == b {
            return;
        }
        let nan = |x: u32| x & 0x7fff_ffff > 0x7f80_0000;
        if (a | b) << 1 == 0 || nan(a) && nan(b) {
            self.alike += 1;
            return;
        }
        let odd = !f32::from_bits(a).is_finite() || !f32::from_bits(b).is_finite();
        if odd {
            self.odd += 1;
        } else {
            let ulps = distance(a, b);
            self.near[[1, 16, 4096].iter().position(|&n| ulps <= n).unwrap_or(3)] += 1;
        }
        self.first.get_or_insert_with(|| {
            format!("{}: {a:08x} {} / {b:08x} {}", place(), f32::from_bits(a), f32::from_bits(b))
        });
    }
}

struct Shader {
    name: String,
    replay: Compiled,
    shape: Replay,
    program: Compiled,
    meta: MeshMeta,
    rows: Vec<u32>,
}

/// The mesh containers to test, or why one is left out.
fn shaders(dir: &str) -> Result<Vec<(String, Result<Shader, String>)>> {
    let only = std::env::var("OLDWOLF_MESH_MADE_ONLY").ok();
    let part = std::env::var("OLDWOLF_MESH_MADE_PART").unwrap_or_else(|_| "0/1".into());
    let (part, parts) = part.split_once('/').context("OLDWOLF_MESH_MADE_PART=<i>/<n>")?;
    let (part, parts): (usize, usize) = (part.parse()?, parts.parse()?);
    let mut files: Vec<_> = std::fs::read_dir(dir)?.map(|f| Ok(f?.path())).collect::<Result<_>>()?;
    files.sort();
    let mut out = Vec::new();
    for (i, file) in files.iter().enumerate() {
        let name = file.file_stem().context("unnamed file")?.to_string_lossy()[..16].to_owned();
        if i % parts != part || only.as_ref().is_some_and(|only| !only.split(',').any(|o| name.starts_with(o))) {
            continue;
        }
        let container = std::fs::read(file)?;
        let shader = (|| {
            let replay = compile(&container, false, true)?;
            let program = compile(&container, true, false)?;
            let shape = replay.mesh_replay.ok_or("no compute replay")?;
            let meta = program.mesh.ok_or("draws by the replay")?;
            for one in [&program, &replay] {
                if let Some(why) = unsuited(one) {
                    return Err(why.to_owned());
                }
            }
            let rows = rows(&program);
            Ok(Shader { name: name.clone(), replay, shape, program, meta, rows })
        })();
        out.push((name, shader));
    }
    Ok(out)
}

fn compare(world: &mut World, runtime: &mut Runtime, shader: &Shader, seeds: u64) -> Result<Tally> {
    let d = world.gpu.device.clone();
    let stride = shader.rows.iter().max().map_or(1, |r| r + 2);
    ensure!(stride * 16 <= shader.shape.vertex_bytes, "{stride} rows of a {} byte vertex", shader.shape.vertex_bytes);
    let size = u64::from(MAX_GROUPS * GROUP_VERTICES * stride) * 16;
    ensure!(size <= world.capture.size, "capture of {size} bytes");
    let replay = super::replay::create_pipeline(
        &world.gpu, world.layout, vk::PipelineCache::null(), &flushed(&shader.replay.words), c"main", vk::PipelineCreateFlags::empty(),
    )?;
    let draw = graphics_pipeline(world, &captured(&flushed(&shader.program.words), &shader.rows, stride), None)?;
    let sizes = ReplayPlace::bytes(shader.shape, MAX_GROUPS);
    let out = Buffer::new(&world.gpu, 64 + sizes.iter().map(|s| s.next_multiple_of(64)).sum::<u64>(), Placement::Mapped)?;
    let words = (out.size / 4) as usize;
    // The runtime's commands, and from `INDICES` on its indices.
    const INDICES: u64 = 4096;
    let used = Buffer::new(&world.gpu, INDICES + 384 * 256, Placement::Mapped)?;
    let mut tally = Tally::default();
    for seed in 0..seeds {
        runtime.cache.clear();
        runtime.cached_bytes = 0;
        let made = scene(world, runtime, &shader.replay, &shader.program, shader.meta, seed * 7919 + 13, 0, None);
        let scene = match made {
            Ok(scene) => scene,
            Err(error) => {
                world.restore();
                return Err(error);
            }
        };
        let place = ReplayPlace {
            groups: scene.groups,
            header: out.address,
            draws: out.address + 64,
            indices: out.address + 64 + sizes[0].next_multiple_of(64),
            first_index: 0,
            vertices: out.address + 64 + sizes[0].next_multiple_of(64) + sizes[1].next_multiple_of(64),
        };
        // SAFETY: both mappings are whole; the last submission has ended.
        unsafe {
            for at in 0..words {
                mapped(&out).add(at).write(MARKER);
            }
            mapped(&out).cast::<[u32; HEADER_BYTES as usize / 4]>().write(place.header());
            for at in 0..(size / 4) as usize {
                mapped(&world.capture).add(at).write(MARKER);
            }
        }
        world.run(|d, cmd| {
            let stages = vk::ShaderStageFlags::ALL;
            // SAFETY: recording test-owned objects.
            unsafe {
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, world.layout, 0, &[world.set], &[]);
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, replay);
                d.cmd_push_constants(cmd, world.layout, stages, 0, &place.push(&scene.old));
                d.cmd_dispatch(cmd, scene.groups, 1, 1);
                prepare(runtime, d, cmd, &scene.prepared, true);
                barrier(d, cmd);
                prepare(runtime, d, cmd, &scene.prepared, false);
                barrier(d, cmd);
                let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: 64, height: 64 } };
                d.cmd_begin_rendering(cmd, &vk::RenderingInfo::default().render_area(area).layer_count(1));
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, draw);
                let sets = [world.set, world.capture_set];
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, world.layout, 0, &sets, &[]);
                d.cmd_bind_index_buffer(cmd, scene.prepared.indices(), 0, vk::IndexType::UINT8_EXT);
                let (commands, offset, limit) = scene.prepared.source(runtime.scratch.handle);
                d.cmd_push_constants(cmd, world.layout, stages, 0, &bytes(&scene.new));
                let groups = scene.groups.min(limit);
                d.cmd_draw_indexed_indirect(cmd, commands, offset, groups, 20);
                d.cmd_end_rendering(cmd);
                let part = |src_offset, dst_offset, size| [vk::BufferCopy { src_offset, dst_offset, size }];
                d.cmd_copy_buffer(cmd, commands, used.handle, &part(offset, 0, u64::from(groups) * 20));
                let indices = 384 * u64::from(scene.meshlets);
                d.cmd_copy_buffer(cmd, scene.prepared.indices(), used.handle, &part(0, INDICES, indices));
            }
            Ok(())
        })?;
        world.restore();
        let drawn_groups = scene.groups.min(scene.prepared.source(runtime.scratch.handle).2);
        // SAFETY: the submission has ended; the slices are inside mappings.
        let (from, shot, commands, indices) = unsafe {
            (
                std::slice::from_raw_parts(mapped(&out), words),
                std::slice::from_raw_parts(mapped(&world.capture), (size / 4) as usize),
                std::slice::from_raw_parts(mapped(&used), INDICES as usize / 4),
                std::slice::from_raw_parts(mapped(&used).cast::<u8>().add(INDICES as usize), 384 * 256),
            )
        };
        tally.draws += 1;
        tally.groups += scene.groups;
        let base = |address: u64| ((address - out.address) / 4) as usize;
        for group in 0..scene.groups {
            let command = &from[base(place.draws) + group as usize * 5..][..5];
            ensure!(command[0] <= 3 * shader.shape.primitives, "the replay drew {command:x?}");
            let corners = &from[base(place.indices) + command[2] as usize..][..command[0] as usize];
            let base_vertex = command[3] as usize;
            let stop = shader.shape.vertices;
            let mut drawn = corners.chunks_exact(3).filter(|c| {
                c.iter().all(|&i| (base_vertex as u32 + i) % (stop + 1) != stop)
            });
            // The runtime's triangles, but for those moved out of the picture.
            let row = |vertex: usize| &shot[vertex * 4 * stride as usize..][..4 * stride as usize];
            let command = if group < drawn_groups { &commands[group as usize * 5..][..5] } else { &[0, 1, 0, 0, 0] };
            ensure!(command[0] <= 384 && command[1] == 1, "the vertex path drew {command:x?}");
            let mut shown = indices[command[2] as usize..][..command[0] as usize]
                .chunks_exact(3)
                .map(|c| [0, 1, 2].map(|k| command[3] as usize + usize::from(c[k])))
                .filter(|c| !c.iter().any(|&v| row(v)[..4] == [2.0f32, 2.0, 0.0, 1.0].map(f32::to_bits)));
            let mut count = 0;
            loop {
                match (drawn.next(), shown.next()) {
                    (None, None) => break,
                    (Some(corners), Some(triangle)) => {
                        count += 1;
                        for (c, &corner) in corners.iter().enumerate() {
                            let vertex = base(place.vertices)
                                + (base_vertex + corner as usize) * shader.shape.vertex_bytes as usize / 4;
                            let mine = row(triangle[c]);
                            for row in std::iter::once(0).chain(shader.rows.iter().map(|r| r + 1)) {
                                for k in 0..4 {
                                    let a = from[vertex + row as usize * 4 + k];
                                    let b = mine[row as usize * 4 + k];
                                    if a != MARKER {
                                        tally.value(a, b, || format!(
                                            "seed {seed} group {group} triangle {} corner {c} row {row}.{k} ({})", count - 1, scene.what,
                                        ));
                                    }
                                }
                            }
                        }
                    }
                    (left, _) => {
                        tally.wrong += 1;
                        let more = if left.is_some() { "replay" } else { "vertex path" };
                        tally.first = Some(format!(
                            "seed {seed} group {group}: the {more} draws more than {count} triangles ({})", scene.what,
                        ));
                        break;
                    }
                }
            }
            tally.triangles += count;
            tally.empty += u32::from(count == 0);
        }
    }
    // SAFETY: no work is pending.
    unsafe {
        d.destroy_pipeline(replay, None);
        d.destroy_pipeline(draw, None);
    }
    Ok(tally)
}

fn setup(scenes: impl FnOnce(usize) -> usize) -> Result<Option<(World, Runtime, Vec<(String, Result<Shader, String>)>, std::fs::File)>> {
    let Ok(dir) = std::env::var("OLDWOLF_MESH_MADE") else { return Ok(None) };
    let out = std::env::var("OLDWOLF_MESH_MADE_OUT").context("OLDWOLF_MESH_MADE_OUT unset")?;
    let shaders = std::thread::Builder::new()
        .stack_size(256 << 20)
        .spawn(move || shaders(&dir))?
        .join()
        .map_err(|_| anyhow::anyhow!("translation failed"))??;
    let gpu = Gpu::open()?;
    let world = World::new(&gpu, scenes(shaders.iter().filter(|s| s.1.is_ok()).count()) as u64)?;
    Ok(Some((world, Runtime::new(&gpu)?, shaders, std::fs::File::create(out)?)))
}

#[test]
fn made_meshes_draw_what_the_replay_draws() -> Result<()> {
    let Some((mut world, mut runtime, shaders, mut out)) = setup(|_| 1)? else { return Ok(()) };
    let seeds = std::env::var("OLDWOLF_MESH_MADE_SEEDS").map_or(Ok(8), |s| s.parse())?;
    let (mut compared, mut differ) = (0, 0);
    for (name, shader) in &shaders {
        let line = match shader {
            Err(why) => format!("{name} left out: {why}"),
            Ok(shader) => match compare(&mut world, &mut runtime, shader, seeds) {
                Err(error) => {
                    if error.root_cause().downcast_ref::<vk::Result>().is_some() {
                        writeln!(out, "{name} stopped: {error:#}")?;
                        return Err(error);
                    }
                    format!("{name} left out: {error:#}")
                }
                Ok(t) => {
                    compared += 1;
                    let exact = t.wrong == 0 && t.odd == 0 && t.near == [0; 4];
                    differ += u32::from(!exact);
                    let kind = match shader.meta.selection {
                        MeshSelection::Copies(c) if c.lists.is_some() => "copies+lists",
                        MeshSelection::Copies(_) => "copies",
                        MeshSelection::Direct => "direct",
                        MeshSelection::DirectMod => "wraps",
                        MeshSelection::List(_) => "list",
                        MeshSelection::FlaggedList { .. } => "flagged",
                    };
                    let mut line = format!(
                        "{name} {} {kind} draws {} groups {} empty {} triangles {} values {} alike {} odd {} ulp<=1 {} <=16 {} <=4096 {} more {} wrong {}",
                        if exact { "same" } else { "DIFFERS" },
                        t.draws, t.groups, t.empty, t.triangles, t.values, t.alike, t.odd, t.near[0], t.near[1], t.near[2], t.near[3], t.wrong,
                    );
                    if let Some(first) = t.first {
                        write!(line, " | {first}")?;
                    }
                    line
                }
            },
        };
        writeln!(out, "{line}")?;
    }
    writeln!(out, "END compared {compared} differ {differ} of {}", shaders.len())?;
    Ok(())
}

/// One pixel is drawn into it.
fn target(gpu: &Gpu) -> Result<(vk::Image, vk::ImageView)> {
    let d = &gpu.device;
    // SAFETY: plain creation; the objects live as long as the test process.
    unsafe {
        let image = d.create_image(
            &vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(COLOR)
                .extent(vk::Extent3D { width: 64, height: 64, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT),
            None,
        )?;
        let needs = d.get_image_memory_requirements(image);
        let memory = d.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(needs.size)
                .memory_type_index(needs.memory_type_bits.trailing_zeros()),
            None,
        )?;
        d.bind_image_memory(image, memory, 0)?;
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let view = d.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(COLOR)
                .subresource_range(range),
            None,
        )?;
        Ok((image, view))
    }
}

/// `OLDWOLF_MESH_MADE_DRAWS` draws (2,000), each of another mesh and shader,
/// by the replay and by the vertex path.
#[test]
fn made_meshes_timed() -> Result<()> {
    if std::env::var_os("OLDWOLF_MESH_MADE_TIMED").is_none() {
        return Ok(());
    }
    // Meshes per shader.
    let meshes: usize = std::env::var("OLDWOLF_MESH_MADE_MESHES").map_or(Ok(1), |s| s.parse())?;
    let Some((mut world, mut runtime, shaders, mut out)) = setup(|n| n * meshes)? else { return Ok(()) };
    let draws: usize = std::env::var("OLDWOLF_MESH_MADE_DRAWS").map_or(Ok(2_000), |s| s.parse())?;
    let wanted: u32 = std::env::var("OLDWOLF_MESH_MADE_GROUPS").map_or(Ok(2), |s| s.parse())?;
    let gpu = world.gpu.clone();
    struct Case {
        name: String,
        rows: usize,
        scene: Scene,
        shape: Replay,
        compute: vk::Pipeline,
        replayed: vk::Pipeline,
        vertex: vk::Pipeline,
    }
    let mut cases: Vec<Case> = Vec::new();
    for shader in shaders.iter().filter_map(|s| s.1.as_ref().ok()) {
        let first = cases.len();
        for _ in 0..meshes {
            // A seed whose descriptors no other scene has.
            let place = cases.len() as u64;
            let kept = world.replaced.len();
            let made = (0..64).find_map(|seed| {
                let seed = mix2(place, seed);
                let made = scene(&mut world, &mut runtime, &shader.replay, &shader.program, shader.meta, seed, place, Some(wanted));
                if made.is_err() {
                    let mut own = world.replaced.split_off(kept);
                    std::mem::swap(&mut world.replaced, &mut own);
                    world.restore();
                    world.replaced = own;
                }
                made.ok()
            });
            let Some(scene) = made else { break };
            let [compute, replayed, vertex] = match cases.get(first) {
                Some(case) => [case.compute, case.replayed, case.vertex],
                None => {
                    let rows = shader.program.io_vars.clone();
                    let second = sum_shader(&shader.rows);
                    let (none, no_flags) = (vk::PipelineCache::null(), vk::PipelineCreateFlags::empty());
                    [
                        super::replay::create_pipeline(&gpu, world.layout, none, &shader.replay.words, c"main", no_flags)?,
                        graphics_pipeline(&world, &shader.shape.vertex_shader(&rows), Some(&second))?,
                        graphics_pipeline(&world, &shader.program.words, Some(&second))?,
                    ]
                }
            };
            let (name, rows) = (shader.name.clone(), shader.rows.len());
            cases.push(Case { name, rows, scene, shape: shader.shape, compute, replayed, vertex });
        }
        if cases.len() - first < meshes {
            writeln!(out, "{} left out: no inputs of its own", shader.name)?;
            ensure!(cases.len() == first, "some meshes of a shader and not others");
        }
    }
    ensure!(!cases.is_empty(), "nothing to time");
    let (image, view) = target(&gpu)?;
    let attachment = [vk::RenderingAttachmentInfo::default()
        .image_view(view)
        .image_layout(vk::ImageLayout::GENERAL)
        .load_op(vk::AttachmentLoadOp::DONT_CARE)
        .store_op(vk::AttachmentStoreOp::STORE)];
    let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: 64, height: 64 } };
    let rendering = vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&attachment);
    let stages = vk::ShaderStageFlags::ALL;

    // The meshes' own indices and commands, once per mesh.
    let (decode_ms, _) = world.run(|d, cmd| {
        let to = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .new_layout(vk::ImageLayout::GENERAL)
            .image(image)
            .subresource_range(
                vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1),
            )];
        // SAFETY: recording test-owned objects.
        unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to)) };
        for case in &cases {
            prepare(&runtime, d, cmd, &case.scene.prepared, true);
        }
        Ok(())
    })?;

    // The replay's scratch, as large as the runtime's, filled in chunks.
    let scratch = Buffer::with_usage(
        &gpu, super::replay::REPLAY_SCRATCH_BYTES, Placement::Local,
        vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER,
    )?;
    let headers = Buffer::new(&gpu, (draws as u64) * 64, Placement::Mapped)?;
    // Where the replay of draw `i`, of case `pick(i)`, keeps what it makes.
    let places = |pick: &dyn Fn(usize) -> usize| {
        let mut chunks: Vec<Vec<(usize, ReplayPlace)>> = vec![Vec::new()];
        let mut used = 0;
        for i in 0..draws {
            let case = &cases[pick(i)];
            let [a, b, c] = ReplayPlace::bytes(case.shape, case.scene.groups).map(|s| s.next_multiple_of(64));
            if used + a + b + c > super::replay::REPLAY_POOL_BUDGET
                || chunks.last().is_some_and(|c| c.len() == super::replay::REPLAY_MAX_CHUNK_DRAWS)
            {
                chunks.push(Vec::new());
                used = 0;
            }
            let place = ReplayPlace {
                groups: case.scene.groups,
                header: headers.address + i as u64 * 64,
                draws: scratch.address + used,
                indices: scratch.address,
                first_index: ((used + a) / 4) as u32,
                vertices: scratch.address + used + a + b,
            };
            // SAFETY: inside the mapping; no work that reads it is pending.
            unsafe { mapped(&headers).add(i * 16).cast::<[u32; HEADER_BYTES as usize / 4]>().write(place.header()) };
            chunks.last_mut().unwrap().push((pick(i), place));
            used += a + b + c;
        }
        chunks
    };
    let replay = |chunks: &[Vec<(usize, ReplayPlace)>]| world.run(|d, cmd| {
        // SAFETY: recording test-owned objects.
        unsafe {
            for (n, chunk) in chunks.iter().enumerate() {
                if n > 0 {
                    let reuse = [vk::MemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::VERTEX_SHADER | vk::PipelineStageFlags2::INDEX_INPUT | vk::PipelineStageFlags2::DRAW_INDIRECT)
                        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                        .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)];
                    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&reuse));
                }
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, world.layout, 0, &[world.set], &[]);
                for (case, place) in chunk {
                    let case = &cases[*case];
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, case.compute);
                    d.cmd_push_constants(cmd, world.layout, stages, 0, &place.push(&case.scene.old));
                    d.cmd_dispatch(cmd, place.groups, 1, 1);
                }
                barrier(d, cmd);
                d.cmd_begin_rendering(cmd, &rendering);
                d.cmd_bind_index_buffer(cmd, scratch.handle, 0, vk::IndexType::UINT32);
                for (case, place) in chunk {
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, cases[*case].replayed);
                    d.cmd_push_constants(cmd, world.layout, stages, 0, &place.header.to_le_bytes());
                    d.cmd_draw_indexed_indirect(cmd, scratch.handle, place.draws - scratch.address, place.groups, 20);
                }
                d.cmd_end_rendering(cmd);
            }
        }
        Ok(())
    });
    // As the runtime does it: no dispatch where the mesh's own commands do.
    let vertex = |pick: &dyn Fn(usize) -> usize, all_listed: bool| world.run(|d, cmd| {
        let mine = |i: usize| &cases[pick(i)];
        if all_listed {
            for i in 0..draws {
                prepare(&runtime, d, cmd, &mine(i).scene.prepared, false);
            }
            barrier(d, cmd);
        }
        // SAFETY: recording test-owned objects.
        unsafe {
            d.cmd_begin_rendering(cmd, &rendering);
            let sets = [world.set];
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, world.layout, 0, &sets, &[]);
            for i in 0..draws {
                let case = mine(i);
                let (commands, offset, limit) = case.scene.prepared.source(runtime.scratch.handle);
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, case.vertex);
                d.cmd_push_constants(cmd, world.layout, stages, 0, &bytes(&case.scene.new));
                d.cmd_bind_index_buffer(cmd, case.scene.prepared.indices(), 0, vk::IndexType::UINT8_EXT);
                d.cmd_draw_indexed_indirect(cmd, commands, offset, case.scene.groups.min(limit), 20);
            }
            d.cmd_end_rendering(cmd);
        }
        Ok(())
    });
    let median = |mut runs: Vec<(f64, f64)>| {
        runs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let gpu = runs[runs.len() / 2].0;
        runs.sort_by(|a, b| a.1.total_cmp(&b.1));
        format!("GPU {gpu:.3} ms (lowest {:.3}), recording {:.3} ms", runs.iter().map(|r| r.0).fold(f64::MAX, f64::min), runs[runs.len() / 2].1)
    };
    // Every shader by itself, the lowest of five.
    if std::env::var_os("OLDWOLF_MESH_MADE_EACH").is_some() {
        for (n, case) in cases.iter().enumerate() {
            let chunks = places(&|_| n);
            let (mut old, mut new) = (f64::MAX, f64::MAX);
            for _ in 0..5 {
                old = old.min(replay(&chunks)?.0);
                new = new.min(vertex(&|_| n, true)?.0);
            }
            writeln!(
                out, "EACH {} rows {} groups {} replay {old:.3} vertex {new:.3} | {}",
                case.name, case.rows, case.scene.groups, case.scene.what,
            )?;
        }
        return Ok(());
    }
    let listed = (0..draws).filter(|i| cases[i % cases.len()].scene.prepared.max_groups > 0).count();
    let groups: u32 = (0..draws).map(|i| cases[i % cases.len()].scene.groups).sum();
    writeln!(out, "draws {draws} meshes {} shaders {} groups {groups} with a dispatch of their own {listed}", cases.len(), cases.len() / meshes)?;
    // The meshes of a shader one after another, and the shaders by turns.
    let together = |i: usize| i % cases.len();
    let apart = |i: usize| i % (cases.len() / meshes) * meshes + i / (cases.len() / meshes) % meshes;
    let orders: [(&str, &dyn Fn(usize) -> usize); 2] = [("together", &together), ("apart", &apart)];
    for (order, pick) in &orders[if meshes == 1 { 1 } else { 0 }..] {
        let chunks = places(pick);
        // Each after a run of its own kind, which has the clocks up.
        let (mut old, mut new, mut kept) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..15 {
            replay(&chunks)?;
            old.push(replay(&chunks)?);
            vertex(pick, true)?;
            new.push(vertex(pick, true)?);
            vertex(pick, false)?;
            kept.push(vertex(pick, false)?);
        }
        writeln!(out, "{order}: replay ({} chunks): {}", chunks.len(), median(old))?;
        writeln!(out, "{order}: vertex: {}", median(new))?;
        writeln!(out, "{order}: vertex without the lists' dispatches: {}", median(kept))?;
    }
    writeln!(out, "decode of {} meshes, once: GPU {decode_ms:.3} ms", cases.len())?;
    writeln!(out, "END")?;
    Ok(())
}
