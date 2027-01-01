//! FSR 3.1's upscaler on the title's own Vulkan device.
//!
//! The shaders are AMD's (FidelityFX SDK 1.1.4, MIT), made into SPIR-V by
//! `fsr3/shaders.sh`; this is the part of `ffx_fsr3upscaler.cpp` around them:
//! its textures, its constants and the order of its passes. All of its images
//! stay in the general layout, and everything is recorded into the title's
//! command buffer, so nothing waits.

use std::sync::{Mutex, PoisonError};

use anyhow::{Context, Result};
use ash::vk::{self, AccessFlags2 as Access, DescriptorType as Kind, Format, PipelineStageFlags2 as Stage};

/// The pictures of a frame, whoever scales it up: views of images in the
/// general layout.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pictures {
    pub(crate) color: vk::ImageView,
    pub(crate) depth: vk::ImageView,
    /// To where a pixel was, in units of `1 / motion_scale`.
    pub(crate) motion: vk::ImageView,
    pub(crate) exposure: Option<vk::ImageView>,
    pub(crate) reactive: Option<vk::ImageView>,
    pub(crate) transparency: Option<vk::ImageView>,
    /// Of 32 bit integers if the shape is `packed`.
    pub(crate) output: vk::ImageView,
}

/// The numbers of a frame, whoever scales it up.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Numbers {
    /// In pixels of the drawn size.
    pub(crate) jitter: [f32; 2],
    pub(crate) motion_scale: [f32; 2],
    pub(crate) drawn: [u32; 2],
    pub(crate) shown: [u32; 2],
    pub(crate) frame_ms: f32,
    pub(crate) pre_exposure: f32,
    /// Near and far plane, in either order, and the vertical field of view.
    pub(crate) planes: [f32; 2],
    pub(crate) fov: f32,
    pub(crate) to_meters: f32,
    /// 0 to 1; none: no sharpening pass.
    pub(crate) sharpness: Option<f32>,
    /// The picture has nothing to do with the last one.
    pub(crate) reset: bool,
}

/// How many jittered pictures make a full one.
pub(crate) fn jitter_phases(drawn: u32, shown: u32) -> i32 {
    ((8.0 * (shown as f32 / drawn.max(1) as f32).powi(2)) as i32).max(1)
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Constants {
    drawn: [i32; 2],
    drawn_before: [i32; 2],
    shown: [i32; 2],
    shown_before: [i32; 2],
    most_drawn: [i32; 2],
    most_shown: [i32; 2],
    to_view_depth: [f32; 4],
    jitter: [f32; 2],
    jitter_before: [f32; 2],
    motion_scale: [f32; 2],
    downscale: [f32; 2],
    motion_jitter: [f32; 2],
    tan_half_fov: f32,
    jitter_phases: f32,
    seconds: f32,
    exposure_change: f32,
    to_meters: f32,
    frame: f32,
    velocity: f32,
    reactiveness: f32,
    shading_change: f32,
    added_a_frame: f32,
    least_after_disocclusion: f32,
    _pad: [f32; 3],
}

const CONSTANTS: u64 = 0;
const PYRAMID: u64 = 256;
const SHARPEN: u64 = 512;
const BUFFER: u64 = 768;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Size {
    Drawn,
    HalfDrawn,
    Shown,
    One,
}

/// Its own images. Those in pairs change places every frame: first the one
/// that is read on even frames.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
enum Own {
    Accumulation,
    Accumulation2,
    Luma,
    Luma2,
    Upscaled,
    Upscaled2,
    History,
    History2,
    /// The farthest depth, then how unsteady the luma is.
    Scratch,
    ShadingChange,
    Locks,
    Mips,
    FarMip,
    Masks,
    Depth,
    Motion,
    DepthBefore,
    FrameInfo,
    Counter,
    NoMask,
    NoExposure,
}

use Own::*;

const OWN: [(Own, Format, Size); 21] = [
    (Accumulation, Format::R8_UNORM, Size::Drawn),
    (Accumulation2, Format::R8_UNORM, Size::Drawn),
    (Luma, Format::R16_SFLOAT, Size::Drawn),
    (Luma2, Format::R16_SFLOAT, Size::Drawn),
    (Upscaled, Format::R16G16B16A16_SFLOAT, Size::Shown),
    (Upscaled2, Format::R16G16B16A16_SFLOAT, Size::Shown),
    (History, Format::R16G16B16A16_SFLOAT, Size::Drawn),
    (History2, Format::R16G16B16A16_SFLOAT, Size::Drawn),
    (Scratch, Format::R16_SFLOAT, Size::Drawn),
    (ShadingChange, Format::R8_UNORM, Size::HalfDrawn),
    (Locks, Format::R8_UNORM, Size::Shown),
    (Mips, Format::R16G16_SFLOAT, Size::HalfDrawn),
    (FarMip, Format::R16_SFLOAT, Size::HalfDrawn),
    (Masks, Format::R8G8B8A8_UNORM, Size::Drawn),
    (Depth, Format::R32_SFLOAT, Size::Drawn),
    (Motion, Format::R16G16_SFLOAT, Size::Drawn),
    (DepthBefore, Format::R32_UINT, Size::Drawn),
    (FrameInfo, Format::R32G32B32A32_SFLOAT, Size::One),
    (Counter, Format::R32_UINT, Size::One),
    (NoMask, Format::R8_UNORM, Size::One),
    (NoExposure, Format::R32G32_SFLOAT, Size::One),
];

/// What a binding of a pass gets.
#[derive(Clone, Copy)]
enum Bind {
    Color,
    TitleDepth,
    TitleMotion,
    Exposure,
    Reactive,
    Transparency,
    Output,
    /// One of its own to read, and to write.
    In(Own),
    Out(Own),
    /// Of a pair: the last frame's to read, this frame's to read, and to write.
    Last(Own),
    Now(Own),
    OutNow(Own),
    Mip(usize),
    Block(u64, u64),
    Linear,
}

use Bind::*;

impl Bind {
    fn kind(self) -> Kind {
        match self {
            Color | TitleDepth | TitleMotion | Exposure | Reactive | Transparency | In(_) | Last(_) | Now(_) => Kind::SAMPLED_IMAGE,
            Output | Out(_) | OutNow(_) | Mip(_) => Kind::STORAGE_IMAGE,
            Block(..) => Kind::UNIFORM_BUFFER,
            Linear => Kind::SAMPLER,
        }
    }
}

struct Pass {
    /// In a frame dump.
    name: &'static str,
    code: &'static [u8],
    binds: &'static [(u32, Bind)],
}

macro_rules! pass {
    ($name:literal, $($at:literal: $bind:expr),* $(,)?) => {
        Pass { name: concat!("fsr ", $name), code: include_bytes!(concat!("fsr3/", $name, ".spv")), binds: &[$(($at, $bind)),*] }
    };
}

const FRAME: Bind = Block(CONSTANTS, size_of::<Constants>() as u64);
const SPD: Bind = Block(PYRAMID, 32);

const PASSES: usize = 9;
/// In the order they run. After `luma_instability` it is `accumulate` alone,
/// or `accumulate_sharpen` and `rcas`.
static PASS: [Pass; PASSES] = [
    pass!("prepare_inputs", 0: TitleMotion, 1: TitleDepth, 2: Color, 3: Out(Motion), 4: Out(Depth),
        5: Out(DepthBefore), 6: Out(Scratch), 7: OutNow(Luma), 8: FRAME),
    pass!("luma_pyramid", 0: Now(Luma), 1: In(Scratch), 2: Out(Counter), 3: Out(FrameInfo), 9: Mip(5),
        10: Out(FarMip), 11: FRAME, 12: SPD),
    pass!("shading_change_pyramid", 0: Now(Luma), 1: Last(Luma), 2: In(Motion), 3: Exposure, 4: Out(Counter), 5: Mip(0),
        6: Mip(1), 7: Mip(2), 8: Mip(3), 9: Mip(4), 10: Mip(5), 11: FRAME, 12: SPD),
    pass!("shading_change", 0: In(Mips), 1: Out(ShadingChange), 2: FRAME, 1001: Linear),
    pass!("prepare_reactivity", 0: In(DepthBefore), 1: In(Motion), 2: In(Depth), 3: Reactive, 4: Transparency,
        5: Last(Accumulation), 6: In(ShadingChange), 7: Now(Luma), 8: Exposure, 9: Out(Masks), 10: Out(Locks),
        11: OutNow(Accumulation), 12: FRAME, 1001: Linear),
    pass!("luma_instability", 0: Exposure, 1: In(Masks), 2: In(Motion), 4: Last(History), 6: Now(Luma),
        7: OutNow(History), 8: Out(Scratch), 9: FRAME, 1001: Linear),
    pass!("accumulate", 0: Exposure, 1: In(Masks), 2: In(Motion), 3: Last(Upscaled), 5: In(FarMip), 7: In(Scratch),
        8: Color, 9: OutNow(Upscaled), 10: Output, 11: Out(Locks), 12: FRAME, 1001: Linear),
    pass!("accumulate_sharpen", 0: Exposure, 1: In(Masks), 2: In(Motion), 3: Last(Upscaled), 5: In(FarMip),
        7: In(Scratch), 8: Color, 9: OutNow(Upscaled), 11: Out(Locks), 12: FRAME, 1001: Linear),
    pass!("rcas", 0: Exposure, 1: Now(Upscaled), 2: Output, 4: Block(SHARPEN, 16)),
];
const CHANGES: usize = 2;
const PLAIN: usize = 6;
const SHARP: usize = 7;
const RCAS: usize = 8;

/// The passes that write the output, for one that holds R9G9B9E5.
fn packed(index: usize) -> Option<&'static [u8]> {
    match index {
        PLAIN => Some(include_bytes!("fsr3/accumulate_packed.spv")),
        RCAS => Some(include_bytes!("fsr3/rcas_packed.spv")),
        _ => None,
    }
}

// The filter center is floor((pixel + 0.5) * downscale), with a one-texel
// border on each side. For eight lanes, 7 * 0.70 = 4.9. Even rounding both
// f32 products at 16384 leaves their difference below 5. Thus the floors
// span at most five steps and the border fits in eight slots. This includes
// the padded lanes of the last workgroup. Jitter only reverses tap order.
fn tile_fits(drawn: [u32; 2], shown: [u32; 2]) -> bool {
    drawn.into_iter().zip(shown).all(|(d, s)| {
        (1..=16384).contains(&s) && d > 0 && u64::from(d) * 10 <= u64::from(s) * 7
    })
}

/// Bits of a way to run a pass: `tile.py`'s module, `short.py`'s, or that of both.
/// A pass need not have each.
const TILE: usize = 1;
const SHORT: usize = 2;
const WAYS: usize = 4;

/// The other ways to the same picture; 0 is the pass's own code.
fn way_code(index: usize, packed: bool, way: usize) -> Option<&'static [u8]> {
    macro_rules! ways {
        ($name:literal) => {
            match way {
                TILE => Some(include_bytes!(concat!("fsr3/", $name, "_tile.spv")).as_slice()),
                SHORT => Some(include_bytes!(concat!("fsr3/", $name, "_short.spv")).as_slice()),
                3 => Some(include_bytes!(concat!("fsr3/", $name, "_tile_short.spv")).as_slice()),
                _ => None,
            }
        };
    }
    match (index, packed) {
        (PLAIN, true) => ways!("accumulate_packed"),
        (PLAIN, false) => ways!("accumulate"),
        (SHARP, _) => ways!("accumulate_sharpen"),
        (CHANGES, _) if way == SHORT => Some(include_bytes!("fsr3/shading_change_pyramid_short.spv")),
        _ => None,
    }
}

struct Made {
    image: vk::Image,
    /// All its levels, then each of the first six.
    view: vk::ImageView,
    levels: Vec<vk::ImageView>,
}

struct Pipe {
    set: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    /// Null for a way there is not.
    ways: [vk::Pipeline; WAYS],
}

impl Pipe {
    /// The way asked for, or what comes nearest.
    fn way(&self, way: usize) -> vk::Pipeline {
        [way, way & TILE, way & SHORT].map(|w| self.ways[w]).into_iter().find(|p| *p != vk::Pipeline::null()).unwrap_or(self.ways[0])
    }
}

/// What it is made for. Smaller drawn sizes work too.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct Shape {
    pub(crate) drawn: [u32; 2],
    pub(crate) shown: [u32; 2],
    /// The far plane is endless.
    pub(crate) endless: bool,
    /// It finds the exposure by itself.
    pub(crate) own_exposure: bool,
    /// The output is to be R9G9B9E5. A card before RDNA 2 cannot store to
    /// that format, and what a shader stores is lost, so the last pass makes
    /// its bits and stores them through a view of 32 bit integers.
    pub(crate) packed: bool,
}

/// What the next frame needs of the ones before it.
struct Past {
    constants: Constants,
    pre_exposure: f32,
    /// Which of each pair is written next.
    odd: bool,
    fresh: bool,
}

/// One frame's place in the row of them, taken with [`Fsr3::next`].
pub(crate) struct Frame {
    constants: Constants,
    drawn: [u32; 2],
    shown: [u32; 2],
    sharpness: Option<f32>,
    odd: bool,
    /// The first of all, and one without a past.
    fresh: bool,
    reset: bool,
}

pub(crate) struct Fsr3 {
    device: ash::Device,
    push: ash::khr::push_descriptor::Device,
    shape: Shape,
    own: Vec<Made>,
    memory: vk::DeviceMemory,
    buffer: vk::Buffer,
    buffer_memory: vk::DeviceMemory,
    linear: vk::Sampler,
    pipes: Vec<Pipe>,
    past: Mutex<Past>,
}

impl Fsr3 {
    /// # Safety
    /// The device has push descriptors and every feature the shaders need, and
    /// outlives this.
    pub(crate) unsafe fn new(
        device: &ash::Device, push: &ash::khr::push_descriptor::Device, memory: &vk::PhysicalDeviceMemoryProperties,
        cache: vk::PipelineCache, shape: Shape,
    ) -> Result<Self> {
        let mut new = Self {
            device: device.clone(),
            push: push.clone(),
            shape,
            own: Vec::with_capacity(OWN.len()),
            memory: vk::DeviceMemory::null(),
            buffer: vk::Buffer::null(),
            buffer_memory: vk::DeviceMemory::null(),
            linear: vk::Sampler::null(),
            pipes: Vec::with_capacity(PASSES),
            past: Mutex::new(Past { constants: Constants {
                most_drawn: shape.drawn.map(|v| v as i32),
                most_shown: shape.shown.map(|v| v as i32),
                velocity: 1.0,
                reactiveness: 1.0,
                shading_change: 1.0,
                added_a_frame: 1.0 / 3.0,
                least_after_disocclusion: -1.0 / 3.0,
                ..Constants::default()
            }, pre_exposure: 0.0, odd: false, fresh: true }),
        };
        // SAFETY: the caller's; what was made before a failure goes with `new`.
        unsafe {
            new.make_images(memory)?;
            new.make_buffer(memory)?;
            let clamp = vk::SamplerAddressMode::CLAMP_TO_EDGE;
            let linear = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                .address_mode_u(clamp)
                .address_mode_v(clamp)
                .address_mode_w(clamp)
                .max_lod(vk::LOD_CLAMP_NONE);
            new.linear = device.create_sampler(&linear, None)?;
            for (index, pass) in PASS.iter().enumerate() {
                let code = if shape.packed { packed(index) } else { None };
                new.make_pipe(index, pass, code.unwrap_or(pass.code), cache)?;
            }
        }
        Ok(new)
    }

    fn size(&self, size: Size) -> vk::Extent2D {
        let [w, h] = match size {
            Size::Drawn => self.shape.drawn,
            Size::HalfDrawn => self.shape.drawn.map(|v| (v / 2).max(1)),
            Size::Shown => self.shape.shown,
            Size::One => [1, 1],
        };
        vk::Extent2D { width: w, height: h }
    }

    unsafe fn make_images(&mut self, memory: &vk::PhysicalDeviceMemoryProperties) -> Result<()> {
        let d = self.device.clone();
        let mut places = Vec::with_capacity(OWN.len());
        let (mut bytes, mut types) = (0u64, !0u32);
        for (own, format, size) in OWN {
            let extent = self.size(size);
            let levels = if own == Mips { extent.width.max(extent.height).ilog2() + 1 } else { 1 };
            let info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(extent.into())
                .mip_levels(levels)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST);
            let image = unsafe { d.create_image(&info, None)? };
            self.own.push(Made { image, view: vk::ImageView::null(), levels: Vec::new() });
            let needs = unsafe { d.get_image_memory_requirements(image) };
            bytes = bytes.next_multiple_of(needs.alignment);
            places.push((bytes, levels));
            bytes += needs.size;
            types &= needs.memory_type_bits;
        }
        self.memory = unsafe { allocate(&d, memory, bytes, types).context("memory for the upscaler's images")? };
        for (made, ((_, format, _), (at, levels))) in self.own.iter_mut().zip(OWN.into_iter().zip(places)) {
            unsafe { d.bind_image_memory(made.image, self.memory, at)? };
            let view = |first, count| {
                let range = vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .base_mip_level(first)
                    .level_count(count)
                    .layer_count(1);
                let info = vk::ImageViewCreateInfo::default()
                    .image(made.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(range);
                // SAFETY: a live image of this device, bound above.
                unsafe { d.create_image_view(&info, None) }
            };
            made.view = view(0, levels)?;
            // The passes always name six; past the last it is that one again.
            for level in 0..if levels > 1 { 6 } else { 0 } {
                made.levels.push(view(level.min(levels - 1), 1)?);
            }
        }
        Ok(())
    }

    unsafe fn make_buffer(&mut self, memory: &vk::PhysicalDeviceMemoryProperties) -> Result<()> {
        let d = &self.device;
        let info = vk::BufferCreateInfo::default()
            .size(BUFFER)
            .usage(vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::TRANSFER_DST);
        unsafe {
            self.buffer = d.create_buffer(&info, None)?;
            let needs = d.get_buffer_memory_requirements(self.buffer);
            self.buffer_memory = allocate(d, memory, needs.size, needs.memory_type_bits)?;
            d.bind_buffer_memory(self.buffer, self.buffer_memory, 0)?;
        }
        Ok(())
    }

    unsafe fn make_pipe(&mut self, index: usize, pass: &Pass, code: &[u8], cache: vk::PipelineCache) -> Result<()> {
        let d = &self.device;
        let binds: Vec<_> = pass
            .binds
            .iter()
            .map(|&(at, bind)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(at)
                    .descriptor_type(bind.kind())
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        self.pipes.push(Pipe {
            set: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            ways: [vk::Pipeline::null(); WAYS],
        });
        let pipe = self.pipes.last_mut().context("just pushed")?;
        unsafe {
            let set = vk::DescriptorSetLayoutCreateInfo::default()
                .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
                .bindings(&binds);
            pipe.set = d.create_descriptor_set_layout(&set, None)?;
            pipe.layout =
                d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[pipe.set]), None)?;
            let make = |code: &[u8]| -> Result<vk::Pipeline> {
                let words: Vec<u32> = code.chunks_exact(4)
                    .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                    .collect();
                let module = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?;
                let stage = vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main");
                let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(pipe.layout);
                let key = crate::pipeline_journal::compute_key(&words, c"main");
                let made = crate::pipeline_journal::compute(d, cache, key, "compute fsr", &info);
                d.destroy_shader_module(module, None);
                Ok(crate::pipeline_journal::pipeline_result(d, made?)?)
            };
            pipe.ways[0] = make(code)?;
            for way in 1..WAYS {
                if let Some(code) = way_code(index, self.shape.packed, way) {
                    match make(code) {
                        Ok(pipeline) => pipe.ways[way] = pipeline,
                        Err(error) => eprintln!("oldwolf fsr | {} goes without way {way}: {error:#}", PASS[index].name),
                    }
                }
            }
        }
        Ok(())
    }

    /// Takes the next frame's place. Frames are taken in the order they run in;
    /// they may be recorded in any.
    pub(crate) fn next(&self, inputs: &Numbers) -> Frame {
        let mut past = self.past.lock().unwrap_or_else(PoisonError::into_inner);
        let past = &mut *past;
        let reset = inputs.reset || past.fresh;
        self.next_constants(past, inputs, reset);
        let frame = Frame {
            constants: past.constants,
            drawn: inputs.drawn,
            shown: inputs.shown,
            sharpness: inputs.sharpness,
            odd: past.odd,
            fresh: past.fresh,
            reset,
        };
        past.odd = !past.odd;
        past.fresh = false;
        frame
    }

    /// The passes of one frame. The title's images have to be finished and
    /// visible to compute shaders before it; the output is written by them.
    /// `after` is called behind each pass, with its name.
    ///
    /// # Safety
    /// `cmd` is open outside a render pass, and the views are of live images
    /// in the general layout.
    pub(crate) unsafe fn record(
        &self, cmd: vk::CommandBuffer, frame: &Frame, pictures: &Pictures, after: &mut dyn FnMut(vk::CommandBuffer, &'static str),
    ) {
        unsafe {
            self.prepare(cmd, frame);
            after(cmd, "fsr clears");
            let [w, h] = frame.drawn;
            let eighths = |v: u32| v.div_ceil(8);
            let drawn = [eighths(w), eighths(h)];
            let shown = frame.shown.map(eighths);
            let tiles = [w.div_ceil(64), h.div_ceil(64)];
            let half = [eighths(w / 2), eighths(h / 2)];
            for (index, groups) in [drawn, tiles, tiles, half, drawn, drawn].into_iter().enumerate() {
                self.pass(cmd, index, groups, frame, pictures);
                after(cmd, PASS[index].name);
            }
            if frame.sharpness.is_some() {
                self.pass(cmd, SHARP, shown, frame, pictures);
                after(cmd, PASS[SHARP].name);
                self.pass(cmd, RCAS, frame.shown.map(|v| v.div_ceil(16)), frame, pictures);
                after(cmd, PASS[RCAS].name);
            } else {
                self.pass(cmd, PLAIN, shown, frame, pictures);
                after(cmd, PASS[PLAIN].name);
            }
        }
    }

    fn next_constants(&self, past: &mut Past, inputs: &Numbers, reset: bool) {
        let c = &mut past.constants;
        let ints = |v: [u32; 2]| v.map(|v| v as i32);
        let floats = |v: [u32; 2]| v.map(|v| v as f32);
        (c.drawn_before, c.drawn) = (c.drawn, ints(inputs.drawn));
        (c.shown_before, c.shown) = (c.shown, ints(inputs.shown));
        (c.jitter_before, c.jitter) = (c.jitter, inputs.jitter);
        let ([w, h], [sw, sh]) = (floats(inputs.drawn), floats(inputs.shown));
        c.motion_scale = [inputs.motion_scale[0] / w, inputs.motion_scale[1] / h];
        c.downscale = [w / sw, h / sh];

        let tan = (0.5 * inputs.fov).tan();
        c.tan_half_fov = tan * w / h;
        c.to_meters = if inputs.to_meters > 0.0 { inputs.to_meters } else { 1.0 };
        // Of a depth that is 1 at the near plane.
        let [near, far] = [inputs.planes[0].min(inputs.planes[1]), inputs.planes[0].max(inputs.planes[1])];
        let q = near / (far - near);
        c.to_view_depth = if self.shape.endless {
            [-f32::EPSILON, near, tan * w / h, tan]
        } else {
            [-q, q * far, tan * w / h, tan]
        };

        let now = if inputs.pre_exposure == 0.0 { 1.0 } else { inputs.pre_exposure };
        c.exposure_change = if past.pre_exposure > 0.0 { now / past.pre_exposure } else { 1.0 };
        past.pre_exposure = now;

        let phases = jitter_phases(inputs.drawn[0], inputs.shown[0]) as f32;
        c.jitter_phases = if reset || c.jitter_phases == 0.0 {
            phases
        } else {
            c.jitter_phases + (phases - c.jitter_phases).clamp(-1.0, 1.0)
        };
        c.seconds = (inputs.frame_ms / 1000.0).clamp(0.0, 1.0);
        c.frame = if reset { 0.0 } else { c.frame + 1.0 };
    }

    /// Clears what has to start clean, and hands over the constants.
    unsafe fn prepare(&self, cmd: vk::CommandBuffer, frame: &Frame) {
        let d = &self.device;
        let all = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(vk::REMAINING_MIP_LEVELS)
            .layer_count(1);
        let general = vk::ImageLayout::GENERAL;
        let clear = |own: Own, color: [f32; 4]| {
            let color = vk::ClearColorValue { float32: color };
            // SAFETY: the caller's; the image is in the general layout.
            unsafe { d.cmd_clear_color_image(cmd, self.own[own as usize].image, general, &color, &[all]) };
        };
        unsafe {
            if frame.fresh {
                let born: Vec<_> = self
                    .own
                    .iter()
                    .map(|made| {
                        vk::ImageMemoryBarrier2::default()
                            .image(made.image)
                            .subresource_range(all)
                            .new_layout(general)
                            .dst_stage_mask(Stage::CLEAR)
                            .dst_access_mask(Access::TRANSFER_WRITE)
                    })
                    .collect();
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&born));
                for (own, ..) in OWN {
                    clear(own, [0.0; 4]);
                }
            } else {
                self.barrier(cmd, Stage::COMPUTE_SHADER, Stage::CLEAR | Stage::COPY);
            }
            if frame.reset {
                if !frame.fresh {
                    for own in [Accumulation, Accumulation2, Luma, Luma2, Upscaled, Upscaled2, History, History2] {
                        clear(own, [0.0; 4]);
                    }
                }
                clear(FrameInfo, [-1.0, 1.0, 0.0, 0.0]);
            }
            for own in [DepthBefore, Counter, Mips] {
                clear(own, [0.0; 4]);
            }
            let c = &frame.constants;
            // SAFETY: plain numbers without gaps.
            let bytes = std::slice::from_raw_parts((&raw const *c).cast::<u8>(), size_of::<Constants>());
            d.cmd_update_buffer(cmd, self.buffer, CONSTANTS, bytes);
            let [w, h] = frame.drawn;
            let pyramid = [w.max(h).ilog2().min(12), w.div_ceil(64) * h.div_ceil(64), 0, 0, w, h, 0, 0];
            d.cmd_update_buffer(cmd, self.buffer, PYRAMID, &bytes_of(pyramid));
            if let Some(sharp) = frame.sharpness {
                let sharp = (-(2.0 - 2.0 * sharp.clamp(0.0, 1.0))).exp2();
                // The second is for 16 bit shaders, which these are not.
                let sharpen = [sharp.to_bits(), 0, 0, 0];
                d.cmd_update_buffer(cmd, self.buffer, SHARPEN, &bytes_of(sharpen));
            }
            self.barrier(cmd, Stage::CLEAR | Stage::COPY, Stage::COMPUTE_SHADER);
        }
    }

    unsafe fn barrier(&self, cmd: vk::CommandBuffer, from: Stage, to: Stage) {
        let all = [vk::MemoryBarrier2::default()
            .src_stage_mask(from)
            .src_access_mask(Access::MEMORY_WRITE)
            .dst_stage_mask(to)
            .dst_access_mask(Access::MEMORY_READ | Access::MEMORY_WRITE)];
        unsafe { self.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&all)) };
    }

    fn view(&self, bind: Bind, frame: &Frame, pictures: &Pictures) -> vk::ImageView {
        let own = |own: Own| self.own[own as usize].view;
        let pair = |own: Own, second: bool| self.own[own as usize + usize::from(second)].view;
        match bind {
            Color => pictures.color,
            TitleDepth => pictures.depth,
            TitleMotion => pictures.motion,
            Exposure if self.shape.own_exposure => own(FrameInfo),
            Exposure => pictures.exposure.unwrap_or_else(|| own(NoExposure)),
            Reactive => pictures.reactive.unwrap_or_else(|| own(NoMask)),
            Transparency => pictures.transparency.unwrap_or_else(|| own(NoMask)),
            Output => pictures.output,
            In(o) | Out(o) => own(o),
            Last(o) => pair(o, frame.odd),
            Now(o) | OutNow(o) => pair(o, !frame.odd),
            Mip(level) => self.own[Mips as usize].levels[level],
            Block(..) | Linear => vk::ImageView::null(),
        }
    }

    unsafe fn pass(&self, cmd: vk::CommandBuffer, index: usize, groups: [u32; 2], frame: &Frame, pictures: &Pictures) {
        let (d, pipe, pass) = (&self.device, &self.pipes[index], &PASS[index]);
        let point = vk::PipelineBindPoint::COMPUTE;
        let images: Vec<_> = pass
            .binds
            .iter()
            .map(|&(_, bind)| {
                [vk::DescriptorImageInfo::default()
                    .sampler(self.linear)
                    .image_view(self.view(bind, frame, pictures))
                    .image_layout(vk::ImageLayout::GENERAL)]
            })
            .collect();
        let blocks: Vec<_> = pass
            .binds
            .iter()
            .map(|&(_, bind)| {
                let (at, size) = if let Block(at, size) = bind { (at, size) } else { (0, 0) };
                [vk::DescriptorBufferInfo::default().buffer(self.buffer).offset(at).range(size)]
            })
            .collect();
        let writes: Vec<_> = pass
            .binds
            .iter()
            .zip(images.iter().zip(&blocks))
            .map(|(&(at, bind), (image, block))| {
                let new = vk::WriteDescriptorSet::default().dst_binding(at).descriptor_type(bind.kind());
                if matches!(bind, Block(..)) { new.buffer_info(block) } else { new.image_info(image) }
            })
            .collect();
        unsafe {
            let on = |id| usize::from(crate::live::on(id));
            let tile = on(crate::live::Id::FsrTile) * usize::from(tile_fits(frame.drawn, frame.shown));
            let way = tile * TILE | on(crate::live::Id::FsrShort) * SHORT;
            d.cmd_bind_pipeline(cmd, point, pipe.way(way));
            self.push.cmd_push_descriptor_set(cmd, point, pipe.layout, 0, &writes);
            d.cmd_dispatch(cmd, groups[0], groups[1], 1);
            self.barrier(cmd, Stage::COMPUTE_SHADER, Stage::COMPUTE_SHADER);
        }
    }
}

impl Drop for Fsr3 {
    fn drop(&mut self) {
        let d = &self.device;
        // SAFETY: the owner waited for the frames that use them; null is fine.
        unsafe {
            for pipe in &self.pipes {
                for pipeline in pipe.ways {
                    d.destroy_pipeline(pipeline, None);
                }
                d.destroy_pipeline_layout(pipe.layout, None);
                d.destroy_descriptor_set_layout(pipe.set, None);
            }
            for made in &self.own {
                for &view in made.levels.iter().chain([&made.view]) {
                    d.destroy_image_view(view, None);
                }
                d.destroy_image(made.image, None);
            }
            d.destroy_sampler(self.linear, None);
            d.destroy_buffer(self.buffer, None);
            d.free_memory(self.memory, None);
            d.free_memory(self.buffer_memory, None);
        }
    }
}

fn bytes_of<const N: usize>(words: [u32; N]) -> Vec<u8> {
    words.into_iter().flat_map(u32::to_le_bytes).collect()
}

unsafe fn allocate(
    d: &ash::Device, memory: &vk::PhysicalDeviceMemoryProperties, size: u64, types: u32,
) -> Result<vk::DeviceMemory> {
    let kinds = memory.memory_types_as_slice();
    let index = kinds
        .iter()
        .enumerate()
        .position(|(i, kind)| types & 1 << i != 0 && kind.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL))
        .context("the card has no memory for it")?;
    let info = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(index as u32);
    // SAFETY: a live device.
    Ok(unsafe { d.allocate_memory(&info, None)? })
}

#[cfg(test)]
mod card_test;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fsr_tile_selection() {
        assert!(tile_fits([1280, 720], [1920, 1080]));
        assert!(tile_fits([7, 7], [10, 10]));
        assert!(!tile_fits([8, 7], [10, 10]));
        assert!(!tile_fits([7, 8], [10, 10]));
        assert!(!tile_fits([0, 1], [2, 2]));
        assert!(!tile_fits([1, 1], [16385, 2]));
        assert!(!tile_fits([u32::MAX, 1], [16384, 2]));
        for i in 0..PASSES {
            for packed in [false, true] {
                assert!(way_code(i, packed, 0).is_none());
                for way in 1..WAYS {
                    assert_eq!(way_code(i, packed, way).is_some(), matches!(i, PLAIN | SHARP) || i == CHANGES && way == SHORT);
                }
            }
        }
        for way in 1..WAYS {
            assert_ne!(way_code(PLAIN, true, way), way_code(PLAIN, false, way));
            assert_eq!(way_code(SHARP, true, way), way_code(SHARP, false, way));
        }
    }

    #[test]
    fn a_way_that_is_not_there_gives_the_nearest() {
        use ash::vk::Handle;
        let made = |there: [u64; WAYS]| Pipe {
            set: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            ways: there.map(vk::Pipeline::from_raw),
        };
        let picks = |there| std::array::from_fn(|way| made(there).way(way).as_raw());
        assert_eq!(picks([9, 1, 2, 3]), [9, 1, 2, 3]);
        assert_eq!(picks([9, 1, 2, 0]), [9, 1, 2, 1]);
        assert_eq!(picks([9, 0, 2, 0]), [9, 9, 2, 2]);
        assert_eq!(picks([9, 0, 0, 0]), [9; WAYS]);
    }

    /// `short.py` leaves out twelve weights, two sines and two divisions each, and
    /// nothing else; in the pyramid it changes only how five numbers are kept.
    #[test]
    fn the_short_ways_read_what_the_long_ones_do() {
        let count = |code: &[u8]| {
            let words: Vec<u32> = code.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
            let (mut at, mut sines, mut divisions, mut fetches) = (5, 0, 0, 0);
            while at < words.len() {
                match words[at] & 0xffff {
                    12 if words[at + 4] == 13 => sines += 1,
                    136 => divisions += 1,
                    87..=98 => fetches += 1,
                    _ => {}
                }
                at += (words[at] >> 16) as usize;
            }
            (sines, divisions, fetches)
        };
        for (index, packed) in [(PLAIN, false), (PLAIN, true), (SHARP, false)] {
            let own = if packed { super::packed(index) } else { None }.unwrap_or(PASS[index].code);
            for (long, way) in [(own, SHORT), (way_code(index, packed, TILE).unwrap(), TILE | SHORT)] {
                let (sines, divisions, fetches) = count(long);
                assert_eq!(sines, 40);
                assert_eq!(count(way_code(index, packed, way).unwrap()), (16, divisions - 24, fetches));
            }
        }
        assert_eq!(PASS[CHANGES].name, "fsr shading_change_pyramid");
        assert_eq!(count(way_code(CHANGES, false, SHORT).unwrap()), count(PASS[CHANGES].code));
    }

    // The two axes are independent. Compare the original ordered taps with
    // what the corresponding tile slots contain, including all padded lanes.
    #[test]
    fn fsr_tile_same_ordered_texels() {
        let check = |drawn: i32, shown: i32| {
            let factor = drawn as f32 / shown as f32;
            let center = |pixel: i32| ((pixel as f32 + 0.5) * factor).floor() as i32;
            for start in (0..shown).step_by(8) {
                let origin = center(start) - 1;
                let shared: [i32; 8] = std::array::from_fn(|i| (origin + i as i32).clamp(0, drawn - 1));
                for pixel in start..start + 8 {
                    for reverse in [false, true] {
                        for tap in 0..3 {
                            let original = center(pixel) + if reverse { -2 + (3 - tap) } else { -1 + tap };
                            let slot = center(pixel) - origin + if reverse { 1 - tap } else { tap - 1 };
                            assert_eq!(shared[slot as usize], original.clamp(0, drawn - 1));
                        }
                    }
                }
            }
        };
        for shown in 2..=192 {
            for drawn in 1..=shown * 7 / 10 {
                check(drawn, shown);
            }
        }
        for (d, s) in [(1280, 1920), (720, 1080), (1, 16384), (11468, 16384), (11466, 16381)] {
            check(d, s);
        }
    }
}
