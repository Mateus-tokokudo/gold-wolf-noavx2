use std::{path::Path, sync::Arc, time::Instant};

use anyhow::{Context, Result, bail, ensure};
use ash::vk;

use crate::{
    gpu::Gpu,
    memory::{Buffer, Placement},
    pipeline_cache::PipelineCache,
    shader_layout,
};

use super::super::Device;
use super::super::pipeline::shader_directory;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::direct) enum Pair {
    Blit,
    Textured,
    Batch,
}

struct Stage {
    name: &'static str,
    digest: &'static str,
}

impl Pair {
    pub(in crate::direct) fn identify(vertex: &str, pixel: &str) -> Option<Self> {
        match (vertex, pixel) {
            ("58d926085fca4999", "edc1cad8ffb79bc9") => Some(Self::Blit),
            ("bbc8a9d9207f6dcf", "82ba5eae46a856a4") => Some(Self::Textured),
            ("5b78f46254d0a0f7", "013b71326830b11b") => Some(Self::Batch),
            _ => None,
        }
    }

    pub(super) fn binding_shader_name(self) -> &'static str {
        match self {
            Self::Blit => "vs=58d926085fca4999 ps=edc1cad8ffb79bc9",
            Self::Textured => "vs=bbc8a9d9207f6dcf ps=82ba5eae46a856a4",
            Self::Batch => "vs=5b78f46254d0a0f7 ps=013b71326830b11b",
        }
    }

    fn stages(self) -> [Stage; 2] {
        let make = |name, digest| Stage { name, digest };
        match self {
            Self::Blit => [
                make(
                    "58d926085fca4999",
                    "24365da6528f7b77fce242fb188769b3676e798b2a5bd357c429a700cf32e103",
                ),
                make(
                    "edc1cad8ffb79bc9",
                    "2c6b944c2c23f1e4213ef30082e581a596f25811ae4b302a333e6013d1d8746b",
                ),
            ],
            Self::Textured => [
                make(
                    "bbc8a9d9207f6dcf",
                    "45115880424cb01fd7eeabeadf6be1f7e32644e01c50a63b0e3e41d88887ce5a",
                ),
                make(
                    "82ba5eae46a856a4",
                    "6521eb7e2d53268bacd96b6238f8685ad398cefe42efd325dc2d2381f90bd4be",
                ),
            ],
            Self::Batch => [
                make(
                    "5b78f46254d0a0f7",
                    "1c453673427e6cfc0d057fb092dc3ff0ee9b5e8ae48547c836cf2c5589a1eed0",
                ),
                make(
                    "013b71326830b11b",
                    "ff52f38915b15c9dce8adf1bf962830095915d4886bd268bf84e98251356e1f1",
                ),
            ],
        }
    }

    pub(in crate::direct) fn location(self, name: &str, index: u32) -> Option<u32> {
        let names: &[(&str, u32)] = match self {
            Self::Blit => &[("POSITION", 0), ("COLOR", 0), ("TEXCOORD", 0)],
            Self::Textured => &[("COLOR", 0), ("POSITION", 0)],
            Self::Batch => &[("COLOR", 0), ("COLOR", 1), ("POSITION", 0)],
        };
        names
            .iter()
            .position(|&(semantic, i)| i == index && semantic.eq_ignore_ascii_case(name))
            .map(|position| position as u32)
    }
}

impl Stage {
    fn read(&self, directory: &Path, selector: u32) -> Result<Vec<u32>> {
        let path = directory.join(format!("{}.spv", self.name));
        let code = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
        ensure!(
            blake3::hash(&code).to_hex().as_str() == self.digest,
            "unqualified shader artifact {}",
            self.name
        );
        shader_layout::menu_graphics(&code, selector)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::direct) struct Attribute {
    pub location: u32,
    pub slot: u32,
    pub format: i32,
    pub offset: u32,
    pub end: u32,
    pub instance: bool,
}

impl Attribute {
    pub(in crate::direct) fn new(
        location: u32,
        slot: u32,
        dxgi: u32,
        offset: u32,
        instance: bool,
    ) -> Result<Self> {
        use vk::Format as F;
        let (format, size) = match dxgi {
            2 => (F::R32G32B32A32_SFLOAT, 16),
            6 => (F::R32G32B32_SFLOAT, 12),
            10 => (F::R16G16B16A16_SFLOAT, 8),
            11 => (F::R16G16B16A16_UNORM, 8),
            13 => (F::R16G16B16A16_SNORM, 8),
            16 => (F::R32G32_SFLOAT, 8),
            24 => (F::A2B10G10R10_UNORM_PACK32, 4),
            28 => (F::R8G8B8A8_UNORM, 4),
            31 => (F::R8G8B8A8_SNORM, 4),
            34 => (F::R16G16_SFLOAT, 4),
            35 => (F::R16G16_UNORM, 4),
            37 => (F::R16G16_SNORM, 4),
            41 => (F::R32_SFLOAT, 4),
            54 => (F::R16_SFLOAT, 2),
            _ => bail!("unsupported graphics vertex input DXGI format {dxgi}"),
        };
        let end = offset
            .checked_add(size)
            .context("vertex attribute offset overflow")?;
        Ok(Self {
            location,
            slot,
            format: format.as_raw(),
            offset,
            end,
            instance,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::direct) struct Recipe {
    pub pair: Pair,
    pub attributes: Vec<Attribute>,
    pub color: u32,
    pub depth: u32,
    pub mask: u32,
    pub cull: u32,
    pub ccw: bool,
    pub blend: u32,
    pub writes: u32,
    pub depth_control: u32,
}

pub(in crate::direct) struct Program {
    pub recipe: Recipe,
    pub gpu: Arc<Gpu>,
    pub handle: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    set: vk::DescriptorSetLayout,
    pub selector: Option<Buffer>,
    pub pixel_selector: Option<Buffer>,
}

struct Module<'a>(&'a ash::Device, vk::ShaderModule);
impl Drop for Module<'_> {
    fn drop(&mut self) {
        unsafe { self.0.destroy_shader_module(self.1, None) };
    }
}

fn factor(value: u32) -> Result<vk::BlendFactor> {
    use vk::BlendFactor as B;
    Ok(match value {
        0 => B::ZERO,
        1 => B::ONE,
        2 => B::SRC_COLOR,
        3 => B::ONE_MINUS_SRC_COLOR,
        4 => B::SRC_ALPHA,
        5 => B::ONE_MINUS_SRC_ALPHA,
        6 => B::DST_ALPHA,
        7 => B::ONE_MINUS_DST_ALPHA,
        8 => B::DST_COLOR,
        9 => B::ONE_MINUS_DST_COLOR,
        10 => B::SRC_ALPHA_SATURATE,
        _ => bail!("unsupported menu blend factor {value}"),
    })
}

fn op(value: u32) -> Result<vk::BlendOp> {
    use vk::BlendOp as B;
    Ok(match value {
        0 => B::ADD,
        1 => B::SUBTRACT,
        2 => B::MIN,
        3 => B::MAX,
        4 => B::REVERSE_SUBTRACT,
        _ => bail!("unsupported menu blend operation {value}"),
    })
}

fn blend_state(writes: u32, bits: u32) -> Result<vk::PipelineColorBlendAttachmentState> {
    let mut desc = vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::from_raw(writes));
    if bits & (1 << 30) != 0 {
        let color = (bits & 31, (bits >> 5) & 7, (bits >> 8) & 31);
        let alpha = if bits & (1 << 29) != 0 {
            ((bits >> 16) & 31, (bits >> 21) & 7, (bits >> 24) & 31)
        } else {
            color
        };
        desc = desc
            .blend_enable(true)
            .src_color_blend_factor(factor(color.0)?)
            .color_blend_op(op(color.1)?)
            .dst_color_blend_factor(factor(color.2)?)
            .src_alpha_blend_factor(factor(alpha.0)?)
            .alpha_blend_op(op(alpha.1)?)
            .dst_alpha_blend_factor(factor(alpha.2)?);
    }
    Ok(desc)
}

fn selector(gpu: &Arc<Gpu>, byte_base: u32) -> Result<Buffer> {
    let buffer = Buffer::with_usage(
        gpu,
        48,
        Placement::Mapped,
        vk::BufferUsageFlags::UNIFORM_BUFFER,
    )?;
    let bytes = buffer
        .mapping()
        .context("selector is not mapped")?
        .as_ptr()
        .cast::<u8>();
    unsafe {
        bytes.write_bytes(0, 48);
        bytes.add(32).cast::<u32>().write(byte_base);
    }
    Ok(buffer)
}

impl Program {
    pub(in crate::direct) fn get(device: &Device, recipe: Recipe) -> Result<Arc<Self>> {
        let mut programs = device
            .graphics
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if let Some(program) = programs.get(&recipe) {
            return Ok(program.clone());
        }
        if recipe.pair == Pair::Textured {
            super::super::placed::prepare_kernel(device)?;
        }
        let program = Arc::new(Self::compile(
            device.gpu.clone(),
            recipe.clone(),
            &shader_directory()?,
        )?);
        programs.insert(recipe, program.clone());
        Ok(program)
    }

    fn compile(gpu: Arc<Gpu>, recipe: Recipe, directory: &Path) -> Result<Self> {
        ensure!(
            gpu.push_descriptors.is_some(),
            "Vulkan graphics requires push descriptors"
        );
        let pair = recipe.pair;
        let mut built = Self {
            recipe,
            gpu,
            handle: vk::Pipeline::null(),
            layout: vk::PipelineLayout::null(),
            set: vk::DescriptorSetLayout::null(),
            selector: None,
            pixel_selector: None,
        };
        let d = &built.gpu.device;
        let recipe = &built.recipe;
        let stage = if pair == Pair::Blit {
            vk::ShaderStageFlags::FRAGMENT
        } else {
            vk::ShaderStageFlags::VERTEX
        };
        let info = |binding, ty, stage| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(ty)
                .descriptor_count(1)
                .stage_flags(stage)
        };
        let mut bindings = vec![
            info(0, vk::DescriptorType::UNIFORM_BUFFER, stage),
            info(
                if pair == Pair::Blit { 6 } else { 5 },
                vk::DescriptorType::UNIFORM_BUFFER,
                stage,
            ),
        ];
        if pair == Pair::Textured {
            for (binding, ty) in [
                (1, vk::DescriptorType::SAMPLED_IMAGE),
                (3, vk::DescriptorType::SAMPLER),
                (6, vk::DescriptorType::UNIFORM_BUFFER),
            ] {
                bindings.push(info(binding, ty, vk::ShaderStageFlags::FRAGMENT));
            }
        }
        if pair != Pair::Blit {
            // Textured VS adds 32 bytes to its selector. Rebase it to the
            // one compact CBV at index zero, preserving its shader math.
            built.selector = Some(selector(
                &built.gpu,
                if pair == Pair::Textured {
                    0u32.wrapping_sub(32)
                } else {
                    0
                },
            )?);
        }
        if pair != Pair::Batch {
            built.pixel_selector = Some(selector(&built.gpu, 0)?);
        }
        let all = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
        let push = [vk::PushConstantRange::default().size(32).stage_flags(all)];
        let [vertex, pixel] = pair.stages();
        let vertex_words = vertex.read(directory, 5)?;
        let pixel_words = pixel.read(directory, 6)?;
        let module = |words: &[u32]| -> Result<Module<'_>> {
            let handle = unsafe {
                d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)
            }?;
            Ok(Module(d, handle))
        };
        let vs = module(&vertex_words)?;
        let ps = module(&pixel_words)?;
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vs.1)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(ps.1)
                .name(c"main"),
        ];
        let mut slots = std::collections::BTreeMap::new();
        let mut attributes = Vec::with_capacity(recipe.attributes.len());
        let limits = &built.gpu.properties.limits;
        for attr in &recipe.attributes {
            ensure!(
                attr.slot < limits.max_vertex_input_bindings
                    && attr.offset <= limits.max_vertex_input_attribute_offset,
                "vertex input exceeds Vulkan hardware limits"
            );
            let rate = if attr.instance {
                vk::VertexInputRate::INSTANCE
            } else {
                vk::VertexInputRate::VERTEX
            };
            ensure!(
                !slots
                    .insert(attr.slot, rate)
                    .is_some_and(|previous| previous != rate),
                "mixed vertex rates at one slot"
            );
            attributes.push(
                vk::VertexInputAttributeDescription::default()
                    .binding(attr.slot)
                    .format(vk::Format::from_raw(attr.format))
                    .location(attr.location)
                    .offset(attr.offset),
            );
        }
        let vertex_bindings: Vec<_> = slots
            .into_iter()
            .map(|(slot, rate)| {
                vk::VertexInputBindingDescription::default()
                    .binding(slot)
                    .input_rate(rate)
            })
            .collect();
        let vertex = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&vertex_bindings)
            .vertex_attribute_descriptions(&attributes);
        let input = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::from_raw(recipe.cull))
            .front_face(if recipe.ccw {
                vk::FrontFace::COUNTER_CLOCKWISE
            } else {
                vk::FrontFace::CLOCKWISE
            })
            .line_width(1.0);
        let sample_mask = [recipe.mask];
        let samples = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1)
            .sample_mask(&sample_mask);
        let colors = [blend_state(recipe.writes, recipe.blend)?];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&colors);
        let depth_bounds = recipe.depth_control & 8 != 0;
        ensure!(
            !depth_bounds || built.gpu.depth_bounds,
            "graphics PSO requires Vulkan depth bounds"
        );
        let depth = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(recipe.depth_control & 2 != 0)
            .depth_write_enable(recipe.depth_control & 4 != 0)
            .depth_bounds_test_enable(depth_bounds)
            .depth_compare_op(vk::CompareOp::from_raw(
                ((recipe.depth_control >> 4) & 7) as i32,
            ));
        let mut states = vec![
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE,
        ];
        if depth_bounds {
            states.push(vk::DynamicState::DEPTH_BOUNDS);
        }
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&states);
        let color_formats = [crate::image::format(recipe.color)
            .context("unknown color target format")?
            .0];
        let (depth_fmt, depth_aspect) = if recipe.depth == 0 {
            (vk::Format::UNDEFINED, vk::ImageAspectFlags::empty())
        } else {
            crate::image::format(recipe.depth).context("unknown depth target format")?
        };
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&color_formats)
            .depth_attachment_format(depth_fmt)
            .stencil_attachment_format(if depth_aspect.contains(vk::ImageAspectFlags::STENCIL) {
                depth_fmt
            } else {
                vk::Format::UNDEFINED
            });
        let cache = PipelineCache::open(
            &built.gpu,
            &super::super::pipeline::shader_pipeline_cache(&format!("oldwolf-{pair:?}.vkpso"))?,
        )?;
        let start = Instant::now();
        unsafe {
            built.set = d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
                    .bindings(&bindings),
                None,
            )?;
            built.layout = d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[built.set])
                    .push_constant_ranges(&push),
                None,
            )?;
            let mut hit = vk::PipelineCreationFeedback::default();
            let mut feedback = vk::PipelineCreationFeedbackCreateInfo::default()
                .pipeline_creation_feedback(&mut hit);
            let info = vk::GraphicsPipelineCreateInfo::default()
                .layout(built.layout)
                .stages(&stages)
                .vertex_input_state(&vertex)
                .input_assembly_state(&input)
                .viewport_state(&viewport)
                .rasterization_state(&raster)
                .multisample_state(&samples)
                .color_blend_state(&blend)
                .depth_stencil_state(&depth)
                .dynamic_state(&dynamic)
                .push_next(&mut rendering)
                .push_next(&mut feedback);
            let mut identity = blake3::Hasher::new();
            identity.update(format!("{recipe:?}").as_bytes());
            identity.update(crate::pipeline_journal::compute_key(&vertex_words, c"main").as_bytes());
            identity.update(crate::pipeline_journal::compute_key(&pixel_words, c"main").as_bytes());
            let crash_key = crate::pipeline_journal::graphics_key(identity.finalize().as_bytes());
            let mut cache_only = cache.restored_bytes != 0 && built.gpu.pipeline_cache_control;
            loop {
                let try_info = if cache_only {
                    info.flags(vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED)
                } else {
                    info
                };
                let created = crate::pipeline_journal::graphics(
                    d, cache.handle, crash_key, "qualified graphics", &try_info,
                )?;
                match crate::pipeline_journal::pipeline_result(d, created) {
                    Ok(handle) => {
                        built.handle = handle;
                        break;
                    }
                    Err(error) => {
                        if cache_only && error == vk::Result::PIPELINE_COMPILE_REQUIRED {
                            cache_only = false;
                            continue;
                        }
                        return Err(error).context("create Oldwolf graphics PSO");
                    }
                }
            }
            let elapsed = start.elapsed().as_secs_f64() * 1000.0;
            let bytes = if cache_only {
                cache.restored_bytes
            } else {
                cache.save()?
            };
            let app_hit = hit
                .flags
                .contains(vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT);
            println!(
                "oldwolf graphics pipeline compiled | pair={pair:?} cache-only={cache_only} app-hit={app_hit} cache-bytes={bytes} wall-ms={elapsed:.3}"
            );
        }
        drop((vs, ps, cache));
        Ok(built)
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        let d = &self.gpu.device;
        unsafe {
            d.destroy_pipeline(self.handle, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set, None);
        }
    }
}
