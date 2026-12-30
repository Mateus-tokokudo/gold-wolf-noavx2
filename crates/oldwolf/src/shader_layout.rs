use std::{collections::BTreeMap, path::Path};

use anyhow::{Context, Result, bail, ensure};
use ash::vk;

pub(crate) mod lut;

/// Binding numbers shared by prepared shaders and the Vulkan descriptor tables.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
#[repr(u32)]
enum Binding {
    Uniform = 0,
    SampledImage = 1,
    StorageImage = 2,
    Sampler = 3,
    Storage = 4,
    UniformTexel = 5,
    StorageTexel = 6,
    Combined = 7,
}

impl Binding {
    fn descriptor_type(self) -> vk::DescriptorType {
        use vk::DescriptorType as T;
        match self {
            Self::Uniform => T::UNIFORM_BUFFER,
            Self::SampledImage => T::SAMPLED_IMAGE,
            Self::StorageImage => T::STORAGE_IMAGE,
            Self::Sampler => T::SAMPLER,
            Self::Storage => T::STORAGE_BUFFER,
            Self::UniformTexel => T::UNIFORM_TEXEL_BUFFER,
            Self::StorageTexel => T::STORAGE_TEXEL_BUFFER,
            Self::Combined => T::COMBINED_IMAGE_SAMPLER,
        }
    }
}

#[derive(Clone, Copy)]
enum Type {
    Sequence(u32),
    Pointer(u32),
    Image { dim: u32, sampled: u32 },
    Sampler,
    Combined,
    Struct,
}

#[derive(Default)]
struct Decorations {
    set: Option<u32>,
    binding: Option<usize>,
    buffer_block: bool,
}

struct Layout {
    bindings: BTreeMap<(u32, Binding), u32>,
}

fn element(types: &BTreeMap<u32, Type>, mut id: u32) -> Result<(u32, Type)> {
    // SPIR-V logical descriptor type graphs are acyclic.
    for _ in 0..types.len() {
        match types
            .get(&id)
            .copied()
            .context("descriptor type is absent")?
        {
            Type::Pointer(inner) | Type::Sequence(inner) => id = inner,
            kind => return Ok((id, kind)),
        }
    }
    bail!("recursive SPIR-V descriptor type");
}

fn descriptor(storage: u32, element: Type, buffer_block: bool) -> Result<Binding> {
    Ok(match (storage, element) {
        (2, Type::Struct) if buffer_block => Binding::Storage,
        (2, Type::Struct) => Binding::Uniform,
        (12, Type::Struct) => Binding::Storage,
        (0, Type::Image { dim: 5, sampled: 1 }) => Binding::UniformTexel,
        (0, Type::Image { dim: 5, sampled: 2 }) => Binding::StorageTexel,
        (0, Type::Image { dim: 6, .. }) => bail!("input attachment requires a render pass"),
        (0, Type::Image { sampled: 1, .. }) => Binding::SampledImage,
        (0, Type::Image { sampled: 2, .. }) => Binding::StorageImage,
        (0, Type::Sampler) => Binding::Sampler,
        (0, Type::Combined) => Binding::Combined,
        _ => bail!("unsupported descriptor storage class or type"),
    })
}

/// dxil-spirv's standalone bindless CLI uses binding 0 for each descriptor
/// class. Assign distinct typed bindings while preserving set, array index,
/// access chain and all shader instructions.
fn prepare(words: &mut [u32]) -> Result<Layout> {
    const MAGIC: u32 = 0x0723_0203;
    ensure!(
        words.len() >= 5 && words[0] == MAGIC,
        "invalid SPIR-V header"
    );
    let mut types = BTreeMap::new();
    let mut decor = BTreeMap::<u32, Decorations>::new();
    let mut variables = BTreeMap::new();
    let mut offset = 5usize;
    while offset < words.len() {
        let token = words[offset];
        let length = (token >> 16) as usize;
        let opcode = token & 0xffff;
        ensure!(length > 0, "zero-sized SPIR-V instruction");
        let tail = words
            .get(offset + 1..offset + length)
            .context("truncated SPIR-V instruction")?;
        match (opcode, tail) {
            // OpTypeImage result, sampled type, dimensionality, depth,
            // arrayed, multisampled, Sampled, format.
            (25, &[id, _, dim, _, _, _, sampled, _, ..]) => {
                types.insert(id, Type::Image { dim, sampled });
            }
            (26, &[id]) => {
                types.insert(id, Type::Sampler);
            }
            (27, &[id, _]) => {
                types.insert(id, Type::Combined);
            }
            (28 | 29, &[id, inner, ..]) => {
                types.insert(id, Type::Sequence(inner));
            }
            (30, &[id, ..]) => {
                types.insert(id, Type::Struct);
            }
            (32, &[id, _, inner]) => {
                types.insert(id, Type::Pointer(inner));
            }
            (59, &[ty, id, storage, ..]) => {
                variables.insert(id, (ty, storage));
            }
            (71, &[id, 3]) => {
                decor.entry(id).or_default().buffer_block = true;
            }
            (71, &[id, 33, _]) => {
                ensure!(
                    decor
                        .entry(id)
                        .or_default()
                        .binding
                        .replace(offset + 3)
                        .is_none(),
                    "duplicate binding decoration"
                );
            }
            (71, &[id, 34, set]) => {
                ensure!(
                    decor.entry(id).or_default().set.replace(set).is_none(),
                    "duplicate set decoration"
                );
            }
            _ => {}
        }
        offset += length;
    }
    let mut bindings = BTreeMap::new();
    for (id, info) in &decor {
        let Some(index) = info.binding else { continue };
        let set = info.set.context("descriptor binding lacks a set")?;
        let (ty, storage) = variables
            .get(id)
            .copied()
            .context("descriptor binding lacks a variable")?;
        let (element_id, ty) = element(&types, ty)?;
        let buffer_block = decor.get(&element_id).is_some_and(|desc| desc.buffer_block);
        let kind = descriptor(storage, ty, buffer_block)?;
        // Use this rule only on modules produced by the offline bindless
        // converter. A different source binding has a different contract.
        ensure!(
            words[index] == 0,
            "unexpected input binding {} in set {set}",
            words[index]
        );
        words[index] = kind as u32;
        *bindings.entry((set, kind)).or_insert(0) += 1;
    }
    Ok(Layout { bindings })
}

pub(crate) fn run(input: &Path, output: &Path) -> Result<()> {
    let input = std::fs::File::open(input).context("open input SPIR-V")?;
    let mut words =
        ash::util::read_spv(&mut std::io::BufReader::new(input)).context("read SPIR-V")?;
    let layout = prepare(&mut words)?;
    let encoded: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    std::fs::write(output, encoded).context("write prepared SPIR-V")?;
    for ((set, binding), variables) in layout.bindings {
        println!(
            "oldwolf shader binding | set={set} binding={} type={:?} variables={variables}",
            binding as u32,
            binding.descriptor_type()
        );
    }
    Ok(())
}

pub(crate) fn menu_graphics(input: &[u8], selector: u32) -> Result<Vec<u32>> {
    let mut words = ash::util::read_spv(&mut std::io::Cursor::new(input))?;
    prepare(&mut words)?;
    let mut cursor = 5;
    let mut selectors = std::collections::BTreeSet::new();
    let mut bindings = BTreeMap::new();
    let mut variables = BTreeMap::new();
    let mut pointers = BTreeMap::new();
    let mut runtime_arrays = std::collections::BTreeSet::new();
    let mut uint = None;
    while cursor < words.len() {
        let token = words[cursor];
        let length = (token >> 16) as usize;
        ensure!(length != 0, "zero-sized graphics SPIR-V instruction");
        let operands = words
            .get_mut(cursor + 1..cursor + length)
            .context("truncated graphics SPIR-V instruction")?;
        match (token & 0xffff, operands) {
            (21, [id, 32, 0]) => uint = Some(*id),
            (29, [id, _]) => {
                runtime_arrays.insert(*id);
            }
            (32, [id, _, inner]) => {
                pointers.insert(*id, *inner);
            }
            (59, [ty, id, _, ..]) => {
                variables.insert(*id, *ty);
            }
            (71, operands) => match operands {
                [id, 34, set @ 5] => {
                    *set = 0;
                    selectors.insert(*id);
                }
                [_, 34, 0] => {}
                [_, 34, set] => bail!("unexpected menu graphics descriptor set {set}"),
                [id, 33, _] => {
                    bindings.insert(*id, cursor + 3);
                }
                _ => {}
            },
            _ => {}
        }
        cursor += length;
    }
    for id in &selectors {
        let index = *bindings
            .get(id)
            .context("graphics selector missing binding")?;
        ensure!(words[index] == 0, "unexpected graphics selector binding");
        words[index] = selector;
    }
    if runtime_arrays.is_empty() {
        return Ok(words);
    }
    let array_variables: BTreeMap<_, _> = bindings
        .keys()
        .filter_map(|id| {
            let ty = *pointers.get(variables.get(id)?)?;
            runtime_arrays.contains(&ty).then_some((*id, ty))
        })
        .collect();
    ensure!(
        array_variables
            .values()
            .copied()
            .collect::<std::collections::BTreeSet<_>>()
            == runtime_arrays,
        "menu graphics artifact has a runtime array outside its descriptor variables"
    );
    let uint = uint.context("descriptor specialization needs uint32")?;
    let zero = words[3];
    let one = zero.checked_add(1).context("SPIR-V id overflow")?;
    let mut compact = words[..5].to_vec();
    compact[3] = one.checked_add(1).context("SPIR-V id overflow")?;
    let mut constants_written = false;
    cursor = 5;
    while cursor < words.len() {
        let token = words[cursor];
        let length = (token >> 16) as usize;
        let opcode = token & 0xffff;
        let operands = &words[cursor + 1..cursor + length];
        match (opcode, operands) {
            (17, [5302]) => {} // RuntimeDescriptorArray
            (29, [id, element]) => {
                if !constants_written {
                    compact.extend_from_slice(&[(4 << 16) | 43, uint, zero, 0]);
                    compact.extend_from_slice(&[(4 << 16) | 43, uint, one, 1]);
                    constants_written = true;
                }
                compact.extend_from_slice(&[(4 << 16) | 28, *id, *element, one]);
            }
            (65 | 66, [ty, id, base, _, indices @ ..]) if array_variables.contains_key(base) => {
                compact.extend_from_slice(&[token, *ty, *id, *base, zero]);
                compact.extend_from_slice(indices);
            }
            _ => compact.extend_from_slice(&words[cursor..cursor + length]),
        }
        cursor += length;
    }
    Ok(compact)
}

use crate::{gpu::Gpu, pipeline_cache::PipelineCache};
use std::sync::Arc;

pub(crate) struct ComputeProgram {
    pub(crate) gpu: Arc<Gpu>,
    pub(crate) sets: Vec<vk::DescriptorSetLayout>,
    pub(crate) layout: vk::PipelineLayout,
    pub(crate) pipeline: vk::Pipeline,
}

/// The name of the entry point: the driver crashes when asked for one that
/// is not in the module.
fn entry_name(words: &[u32]) -> Result<std::ffi::CString> {
    let mut at = 5;
    while let Some(&token) = words.get(at) {
        let length = (token >> 16) as usize;
        if token & 0xffff == 15 {
            let name = words.get(at + 3..at + length).context("truncated entry point")?;
            let bytes = name.iter().flat_map(|word| word.to_le_bytes()).take_while(|&byte| byte != 0);
            return std::ffi::CString::new(bytes.collect::<Vec<u8>>()).context("entry point name");
        }
        at += length.max(1);
    }
    bail!("compute SPIR-V has no entry point")
}

struct Module<'a>(&'a ash::Device, vk::ShaderModule);

impl Drop for Module<'_> {
    fn drop(&mut self) {
        unsafe { self.0.destroy_shader_module(self.1, None) };
    }
}

impl Drop for ComputeProgram {
    fn drop(&mut self) {
        let device = &self.gpu.device;
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            for set in self.sets.drain(..) {
                device.destroy_descriptor_set_layout(set, None);
            }
        }
    }
}

impl ComputeProgram {
    pub(crate) fn compile(
        gpu: Arc<Gpu>,
        input: &[u8],
        cache_path: &Path,
        lut_layout: bool,
        push_bytes: u32,
    ) -> Result<Self> {
        let mut words =
            ash::util::read_spv(&mut std::io::Cursor::new(input)).context("read compute SPIR-V")?;
        let Layout { bindings } = prepare(&mut words)?;
        let entry = entry_name(&words)?;
        if lut_layout {
            ensure!(
                bindings.keys().copied().eq([
                    (0, Binding::Uniform),
                    (0, Binding::SampledImage),
                    (0, Binding::StorageImage),
                    (5, Binding::Uniform),
                ]),
                "shader does not match the menu LUT binding layout"
            );
        }
        let cache = PipelineCache::open(&gpu, cache_path)?;
        let device = &gpu.device;
        let mut program = Self {
            gpu: gpu.clone(),
            sets: Vec::new(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
        };
        let last = bindings.keys().map(|(set, _)| *set).max().unwrap_or(0);
        ensure!(
            last < gpu.properties.limits.max_bound_descriptor_sets,
            "SPIR-V requires too many descriptor sets"
        );
        let stage = vk::ShaderStageFlags::COMPUTE;
        unsafe {
            for set in 0..=last {
                let entries: Vec<_> = bindings
                    .keys()
                    .filter(|&&(id, _)| id == set)
                    .map(|&(_, kind)| {
                        vk::DescriptorSetLayoutBinding::default()
                            .binding(kind as u32)
                            .descriptor_type(kind.descriptor_type())
                            .descriptor_count(4)
                            .stage_flags(stage)
                    })
                    .collect();
                program.sets.push(device.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&entries),
                    None,
                )?);
            }
            let ranges = [vk::PushConstantRange::default()
                .stage_flags(stage)
                .size(push_bytes)];
            program.layout = device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&program.sets)
                    .push_constant_ranges(&ranges),
                None,
            )?;
            let module = Module(
                device,
                device.create_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(&words),
                    None,
                )?,
            );
            let desc = vk::ComputePipelineCreateInfo::default()
                .stage(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(stage)
                        .module(module.1)
                        .name(&entry),
                )
                .layout(program.layout);
            let key = crate::pipeline_journal::compute_key(&words, &entry);
            let mut cache_only = cache.restored_bytes != 0 && gpu.pipeline_cache_control;
            let clock = std::time::Instant::now();
            let hit = loop {
                let flags = if cache_only {
                    vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED
                } else {
                    vk::PipelineCreateFlags::empty()
                };
                let mut feedback = vk::PipelineCreationFeedback::default();
                let mut report = vk::PipelineCreationFeedbackCreateInfo::default()
                    .pipeline_creation_feedback(&mut feedback);
                let recipe = desc.flags(flags).push_next(&mut report);
                let created = crate::pipeline_journal::compute(device, cache.handle, key, "typed compute", &recipe)?;
                match crate::pipeline_journal::pipeline_result(device, created) {
                    Ok(pipeline) => {
                        program.pipeline = pipeline;
                        break feedback.flags.contains(
                            vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT,
                        );
                    }
                    Err(error) => {
                        if cache_only && error == vk::Result::PIPELINE_COMPILE_REQUIRED {
                            cache_only = false;
                        } else {
                            return Err(error).context("create Oldwolf menu compute pipeline");
                        }
                    }
                }
            };
            let elapsed = clock.elapsed().as_secs_f64() * 1000.0;
            let bytes = if cache_only {
                cache.restored_bytes
            } else {
                cache.save()?
            };
            println!(
                "oldwolf compute pipeline compiled | typed-bindings={} cache-bytes={bytes} cache-only={cache_only} app-hit={hit} wall-ms={elapsed:.3}",
                bindings.len(),
            );
        }
        Ok(program)
    }
}

pub(crate) fn probe_compute(input: &Path, dispatch_lut: bool) -> Result<()> {
    let bytes = std::fs::read(input).context("read compute shader SPIR-V")?;
    let gpu = Gpu::open()?;
    let program = ComputeProgram::compile(
        gpu,
        &bytes,
        &input.with_extension("oldwolf-compute.vkpso"),
        dispatch_lut,
        32,
    )?;
    if dispatch_lut {
        lut::verify(
            &program.gpu,
            &program.sets,
            program.layout,
            program.pipeline,
        )?;
    }
    Ok(())
}
