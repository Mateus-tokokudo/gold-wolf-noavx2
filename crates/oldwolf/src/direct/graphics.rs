use std::{
    collections::{BTreeMap, BTreeSet},
    ptr,
    sync::Arc,
};

use anyhow::{Context, Result, bail, ensure};
use ash::vk;

use crate::{
    com::{self, Ref, This},
    image::Image,
    memory::Buffer,
    record::{BufferSpan, Recording},
};

use super::{
    Command, Device, List, Resource, ViewHeap,
    descriptors::{Attachment, Sampler, Slot, View},
    held::Held,
    root::Class,
};

pub(in crate::direct) mod group;
pub(crate) mod native;
pub(in crate::direct) mod pipe_break;
pub(crate) mod precompile;
pub(crate) mod probe;
mod program;
pub(in crate::direct) mod targets;
pub(super) use program::{Pair, Program, Recipe};

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct BufferBinding {
    address: u64,
    size: u32,
    stride_or_format: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Viewport {
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    min: f32,
    max: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Scissor {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

#[derive(Default)]
pub(super) struct State {
    topology: u32,
    viewport: Option<Viewport>,
    scissor: Option<Scissor>,
    depth_bounds: Option<[f32; 2]>,
    /// Output merger blend factor (list slot 23); `None` is the default.
    pub(super) blend_factor: Option<[f32; 4]>,
    /// Output merger stencil reference (list slot 24).
    pub(super) stencil_ref: u32,
    vertices: [Option<BufferBinding>; 32],
    index: Option<BufferBinding>,
    targets: Targets,
    kept: targets::Kept<Targets>,
    pub(in crate::direct::graphics) pass_epoch: u32,
}

impl State {
    pub(super) fn target_formats(&self) -> impl ExactSizeIterator<Item = vk::Format> + Clone + '_ {
        self.targets.colors.iter().map(|view| view.format)
    }
}

/// What the list draws to.
#[derive(Default)]
struct Targets {
    color: Option<Arc<Attachment>>,
    /// All bound render targets, in order (native pipelines).
    colors: smallvec::SmallVec<[Arc<Attachment>; 8]>,
    depth: Option<Arc<Attachment>>,
}

impl Targets {
    fn look(device: &Device, colors: impl Iterator<Item = u64>, depth: Option<u64>) -> Result<Self> {
        let lookup = |handle| super::descriptors::lookup_attachment(device, handle);
        let colors = colors.map(lookup).collect::<Result<smallvec::SmallVec<[_; 8]>>>()?;
        Ok(Self { color: colors.first().cloned(), colors, depth: depth.map(lookup).transpose()? })
    }
}

impl State {
    fn preview(&self) -> Self {
        Self {
            topology: self.topology,
            viewport: self.viewport,
            scissor: self.scissor,
            depth_bounds: self.depth_bounds,
            blend_factor: self.blend_factor,
            stencil_ref: self.stencil_ref,
            vertices: self.vertices,
            index: self.index,
            targets: Targets {
                color: self.targets.color.clone(),
                colors: self.targets.colors.clone(),
                depth: self.targets.depth.clone(),
            },
            pass_epoch: self.pass_epoch,
            ..Self::default()
        }
    }

    fn apply_engine(
        &mut self,
        fixed: Option<&crate::title_look::native_draws::inputs::Fixed>,
        targets: Option<Targets>,
    ) {
        if fixed.is_none() && targets.is_none() {
            return;
        }
        if let Some(t) = targets {
            self.kept.forget();
            self.targets = t;
        }
        if let Some(f) = fixed {
            use crate::title_look::native_draws::inputs::Buffer;
            let binding = |Buffer(address, size, stride_or_format)| BufferBinding {
                address,
                size,
                stride_or_format,
            };
            let [x, y, width, height, min, max] = f.viewport;
            self.viewport = Some(Viewport {
                x,
                y,
                width,
                height,
                min,
                max,
            });
            let [left, top, right, bottom] = f.scissor;
            self.scissor = Some(Scissor {
                left,
                top,
                right,
                bottom,
            });
            self.stencil_ref = f.stencil;
            self.depth_bounds = Some(f.bounds);
            self.blend_factor = Some(f.blend);
            self.topology = f.topology;
            self.index = f.index.map(binding);
            for (dst, &src) in self.vertices.iter_mut().zip(&f.vertices[..f.count]) {
                *dst = Some(binding(src));
            }
        }
        self.pass_epoch = self.pass_epoch.wrapping_add(1);
    }

    /// The list is closed: it needs no target but those its commands hold.
    pub(super) fn closed(&mut self) {
        self.kept.forget();
    }
}

#[cfg(test)]
#[test]
fn native_draw_then_console_then_native_uses_the_same_state() {
    use crate::title_look::native_draws::inputs::{Buffer, Fixed};
    let mut g = State::default();
    let mut f = Fixed {
        viewport: [0., 0., 256., 320., 0., 1.],
        scissor: [3, 7, 140, 180],
        topology: 4,
        stencil: 32,
        index: Some(Buffer(0x4000, 1024, 42)),
        ..Default::default()
    };
    f.vertices[0] = Buffer(0x8000, 512, 16);
    f.count = 1;
    g.apply_engine(Some(&f), None);
    assert_eq!(g.stencil_ref, 32);
    assert_eq!(g.vertices[0].unwrap().stride_or_format, 16);
    assert_eq!(g.index.unwrap().address, 0x4000);
    // An untaken call updates the same fields as write_state.
    g.stencil_ref = 77;
    g.pass_epoch += 1;
    g.apply_engine(None, None);
    assert_eq!(g.pass_epoch, 2);
    assert_eq!(g.stencil_ref, 77);
    assert_eq!(g.viewport.unwrap().height, 320.);
    let mut shadow = g.preview();
    shadow.apply_engine(Some(&f), None);
    assert_eq!(shadow.stencil_ref, 32);
    assert_eq!(g.stencil_ref, 77);
}

fn write_state(this: This, call: impl FnOnce(&List, &mut State) -> Result<()>) {
    let list = unsafe { &*this.cast::<List>() };
    let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
    let result = if state.closed || list.kind != 0 {
        Err(anyhow::anyhow!(
            "graphics state requires an open direct list"
        ))
    } else {
        call(list, &mut state.graphics)
    };
    if let Err(error) = result {
        state.error = Some(com::INVALID_ARGUMENT);
        eprintln!("oldwolf graphics state rejected | {error:#}");
    }
}

pub(super) unsafe extern "system" fn topology(this: This, value: u32) {
    write_state(this, |_, state| {
        state.topology = value;
        Ok(())
    });
}

pub(super) unsafe extern "system" fn depth_bounds(this: This, min: f32, max: f32) {
    write_state(this, |_, state| {
        ensure!(
            min >= 0.0 && max <= 1.0 && min <= max,
            "draw depth bounds are out of range"
        );
        state.depth_bounds = Some([min, max]);
        state.pass_epoch = state.pass_epoch.wrapping_add(1);
        Ok(())
    });
}

/// List slot 23: a null factor is 1, 1, 1, 1.
pub(super) unsafe extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
    write_state(this, |_, state| {
        state.blend_factor = unsafe { factor.as_ref() }.copied();
        state.pass_epoch = state.pass_epoch.wrapping_add(1);
        Ok(())
    });
}

/// List slot 24.
pub(super) unsafe extern "system" fn stencil_ref(this: This, reference: u32) {
    write_state(this, |_, state| {
        state.stencil_ref = reference;
        state.pass_epoch = state.pass_epoch.wrapping_add(1);
        Ok(())
    });
}

pub(super) unsafe extern "system" fn viewport(this: This, count: u32, raw: *const Viewport) {
    write_state(this, |_, state| {
        ensure!(
            count <= 1 && (count == 0 || !raw.is_null()),
            "multiple viewports pending"
        );
        state.viewport = (count != 0).then(|| unsafe { raw.read_unaligned() });
        state.pass_epoch = state.pass_epoch.wrapping_add(1);
        Ok(())
    });
}

pub(super) unsafe extern "system" fn scissor(this: This, count: u32, raw: *const Scissor) {
    write_state(this, |_, state| {
        ensure!(
            count <= 1 && (count == 0 || !raw.is_null()),
            "multiple scissor rectangles pending"
        );
        state.scissor = (count != 0).then(|| unsafe { raw.read_unaligned() });
        state.pass_epoch = state.pass_epoch.wrapping_add(1);
        Ok(())
    });
}

pub(super) unsafe extern "system" fn index_buffer(this: This, raw: *const BufferBinding) {
    write_state(this, |_, state| {
        state.index = (!raw.is_null()).then(|| unsafe { raw.read_unaligned() });
        Ok(())
    });
}

pub(super) unsafe extern "system" fn vertex_buffers(
    this: This,
    first: u32,
    count: u32,
    raw: *const BufferBinding,
) {
    write_state(this, |_, state| {
        let last = first
            .checked_add(count)
            .context("vertex binding range overflow")?;
        let bindings = state
            .vertices
            .get_mut(first as usize..last as usize)
            .context("too many vertex bindings")?;
        for (i, dst) in bindings.iter_mut().enumerate() {
            *dst = (!raw.is_null()).then(|| unsafe { raw.add(i).read_unaligned() });
        }
        Ok(())
    });
}

pub(super) unsafe extern "system" fn targets(
    this: This,
    count: u32,
    raw: *const u64,
    range: i32,
    depth: *const u64,
) {
    write_state(this, |list, state| {
        ensure!(
            count <= 8 && (count == 0 || !raw.is_null()),
            "{count} color targets"
        );
        // One handle and its neighbours (a range), or one handle each.
        let colors = (0..count as usize).map(|i| {
            if range != 0 {
                (unsafe { raw.read_unaligned() }) + i as u64 * super::RTV_SIZE
            } else {
                unsafe { raw.add(i).read_unaligned() }
            }
        });
        let depth = (!depth.is_null()).then(|| unsafe { depth.read_unaligned() });
        state.pass_epoch = state.pass_epoch.wrapping_add(1);
        if crate::live::on(crate::live::Id::TargetsKept) {
            return state.kept.bind(&mut state.targets, targets::Names::new(colors, depth), |names| {
                Targets::look(&list.device, names.colors().iter().copied(), names.depth())
            });
        }
        state.kept.forget();
        state.targets = Targets::look(&list.device, colors, depth)?;
        Ok(())
    });
}

#[derive(Clone, Copy, Debug)]
enum Arguments {
    Linear {
        count: u32,
        instances: u32,
        start: u32,
        instance: u32,
    },
    Indexed {
        count: u32,
        instances: u32,
        start: u32,
        vertex: i32,
        instance: u32,
    },
}

struct Range {
    address: u64,
    buffer: Held<Arc<Buffer>>,
    offset: u64,
    size: u64,
}

impl Range {
    fn new(device: &Device, address: u64, size: u32) -> Result<Self> {
        let (buffer, offset) = device.buffer_at_for(address, u64::from(size), "vertex/index view")?;
        Ok(Self {
            address,
            buffer: Held::own(buffer),
            offset,
            size: u64::from(size),
        })
    }

    fn new_cached(
        device: &Device,
        cache: &mut super::spans::ListBufferCache,
        holds: &super::held::Holds,
        address: u64,
        size: u32,
    ) -> Result<Self> {
        let (buffer, offset) = cache.lookup(device, holds, address, u64::from(size), "vertex/index view")?;
        Ok(Self {
            address,
            buffer,
            offset,
            size: u64::from(size),
        })
    }

    fn validate(&self, device: &Device, shader: &str, slot: &str) -> bool {
        let status = super::binding_validate::classify_gpu_address(device, self.address, self.size);
        let valid = status.is_readable_gpu_address() && !self.buffer.is_dead();
        if !valid {
            super::binding_validate::log_mismatch(
                "graphics_buffer", if status.is_readable_gpu_address() { "dead_buffer_backing" } else { status.reason() },
                shader, slot, "live input buffer", &format!("address={:#x}+{:#x} {status:?}", self.address, self.size), "skip-command",
            );
        }
        valid
    }

    fn span(&self) -> Result<BufferSpan> {
        BufferSpan::new(&self.buffer, self.offset, self.size)
    }

    fn uniform(&self) -> vk::DescriptorBufferInfo {
        vk::DescriptorBufferInfo::default()
            .buffer(self.buffer.handle)
            .offset(self.offset)
            .range(self.size)
    }
}

enum Descriptor {
    Fixed(Slot),
    Volatile { address: u64, _heap: Ref<ViewHeap> },
}

impl Descriptor {
    fn read(device: &Device, address: u64) -> Result<Slot> {
        super::descriptors::slot_at(device, address)
            .with_context(|| format!("unwritten graphics heap slot {address:#x}"))
    }

    fn slot(&self, device: &Device) -> Result<Slot> {
        match self {
            Self::Fixed(slot) => Ok(slot.clone()),
            Self::Volatile { address, .. } => Self::read(device, *address),
        }
    }
}

struct Uniform {
    descriptor: Descriptor,
    bytes: u32,
}

impl Uniform {
    fn get(&self, device: &Device) -> Result<Range> {
        let Slot::Constant { address, size } = self.descriptor.slot(device)? else {
            bail!("graphics uniform is not a CBV")
        };
        ensure!(
            size >= self.bytes,
            "graphics CBV range {size} is smaller than {}",
            self.bytes
        );
        let range = Range::new(device, address, self.bytes)?;
        ensure!(
            range.offset.is_multiple_of(
                device
                    .gpu
                    .properties
                    .limits
                    .min_uniform_buffer_offset_alignment
                    .max(1)
            ),
            "graphics CBV address is not aligned for Vulkan"
        );
        Ok(range)
    }
}

pub(super) struct Draw {
    program: Arc<Program>,
    target: Arc<Attachment>,
    depth: Option<Arc<Attachment>>,
    viewport: vk::Viewport,
    scissor: vk::Rect2D,
    depth_bounds: [f32; 2],
    vertices: Vec<(u32, Range, u64)>,
    index: Option<(Range, vk::IndexType)>,
    uniform: Uniform,
    texture: Option<(Descriptor, Descriptor)>,
    arguments: Arguments,
}

fn scissor_rect(scissor: Scissor, extent: vk::Extent2D) -> vk::Rect2D {
    let x = scissor.left.max(0).min(extent.width as i32);
    let y = scissor.top.max(0).min(extent.height as i32);
    let r = scissor.right.max(x).min(extent.width as i32);
    let b = scissor.bottom.max(y).min(extent.height as i32);
    vk::Rect2D {
        offset: vk::Offset2D { x, y },
        extent: vk::Extent2D {
            width: (r - x) as u32,
            height: (b - y) as u32,
        },
    }
}

impl Draw {
    fn prepare(
        list: &List,
        state: &super::ListState,
        arguments: Arguments,
    ) -> Result<Option<Self>> {
        let (count, instances) = match arguments {
            Arguments::Linear {
                count, instances, ..
            }
            | Arguments::Indexed {
                count, instances, ..
            } => (count, instances),
        };
        if count == 0 || instances == 0 {
            return Ok(None);
        }
        let graphics = &state.graphics;
        ensure!(
            list.kind == 0 && !state.closed,
            "draw requires an open direct list"
        );
        ensure!(
            graphics.topology == 4,
            "only triangle-list menu draw topology is implemented"
        );
        let program = state
            .pipeline
            .as_ref()
            .context("draw without a pipeline")?
            .graphics()?
            .clone();
        let target = graphics.targets.color.clone().context("draw has no color target")?;
        let target_image = target.image();
        let (expected_color, _) =
            crate::image::format(program.recipe.color).context("PSO lacks a color format")?;
        ensure!(
            target.format == expected_color && target_image.samples == vk::SampleCountFlags::TYPE_1,
            "draw color format differs from the PSO"
        );
        let depth = graphics.targets.depth.clone();
        if let Some(depth) = &depth {
            let image = depth.image();
            let (format, _) =
                crate::image::format(program.recipe.depth).context("PSO lacks a depth format")?;
            ensure!(
                image.aspect.contains(vk::ImageAspectFlags::DEPTH)
                    && depth.format == format
                    && depth.extent == target.extent
                    && depth.range.layer_count == target.range.layer_count
                    && depth.image().samples == target_image.samples
                    && (depth.read_only & 1 == 0 || program.recipe.depth_control & 4 == 0),
                "draw depth format or extent differs from the PSO"
            );
        } else {
            ensure!(
                program.recipe.depth_control & 2 == 0,
                "draw has depth testing and no depth attachment"
            );
        }
        let Viewport {
            x,
            y,
            width,
            height,
            min,
            max,
        } = graphics.viewport.context("draw has no viewport")?;
        let limits = &list.device.gpu.properties.limits;
        ensure!(
            [x, y, width, height, min, max]
                .into_iter()
                .all(f32::is_finite)
                && width > 0.0
                && height > 0.0
                && min >= 0.0
                && max <= 1.0
                && min <= max
                && width <= limits.max_viewport_dimensions[0] as f32
                && height <= limits.max_viewport_dimensions[1] as f32,
            "invalid draw viewport"
        );
        // D3D NDC positive Y points toward the top of the target.
        let viewport = vk::Viewport {
            x,
            y: y + height,
            width,
            height: -height,
            min_depth: min,
            max_depth: max,
        };
        let scissor = scissor_rect(
            graphics.scissor.context("draw has no scissor")?,
            target.extent,
        );
        if scissor.extent.width == 0 || scissor.extent.height == 0 {
            return Ok(None);
        }
        let mut slots = BTreeMap::new();
        for attribute in &program.recipe.attributes {
            let current = slots
                .entry(attribute.slot)
                .or_insert((0, attribute.instance));
            current.0 = current.0.max(attribute.end);
        }
        let mut vertices = Vec::with_capacity(slots.len());
        for (slot, (end, per_instance)) in slots {
            let buffer = graphics.vertices[slot as usize].context("missing vertex buffer")?;
            let stride = buffer.stride_or_format;
            ensure!(
                stride <= limits.max_vertex_input_binding_stride && (stride == 0 || stride >= end),
                "vertex binding stride is incompatible with the PSO"
            );
            let last = match (per_instance, arguments) {
                (
                    true,
                    Arguments::Linear { instance, .. } | Arguments::Indexed { instance, .. },
                ) => Some(u64::from(instance) + u64::from(instances) - 1),
                (false, Arguments::Linear { start, .. }) => {
                    Some(u64::from(start) + u64::from(count) - 1)
                }
                _ => None,
            };
            ensure!(
                last.is_none_or(|last| last
                    .checked_mul(u64::from(stride))
                    .and_then(|offset| offset.checked_add(u64::from(end)))
                    .is_some_and(|offset| offset <= u64::from(buffer.size))),
                "draw vertex range is outside its bound buffer"
            );
            vertices.push((
                slot,
                Range::new(&list.device, buffer.address, buffer.size)?,
                u64::from(stride),
            ));
        }
        let index = if let Arguments::Indexed { start, .. } = arguments {
            let BufferBinding {
                address,
                size,
                stride_or_format,
            } = graphics.index.context("draw has no index buffer")?;
            let (bytes, kind) = match stride_or_format {
                42 => (4, vk::IndexType::UINT32),
                57 => (2, vk::IndexType::UINT16),
                _ => bail!("unsupported draw index DXGI format {stride_or_format}"),
            };
            let range = Range::new(&list.device, address, size)?;
            ensure!(
                (u64::from(start) + u64::from(count)) * bytes <= u64::from(size)
                    && range.offset.is_multiple_of(bytes),
                "draw index range is outside its bound buffer"
            );
            Some((range, kind))
        } else {
            None
        };
        let root = &state.roots[1];
        let descriptor = |offset, class| -> Result<Descriptor> {
            let (address, volatile) =
                root.table_descriptor(0, offset, class).with_context(|| {
                    format!("missing {class:?} at menu root table slot 0 offset {offset}")
                })?;
            if volatile {
                Ok(Descriptor::Volatile {
                    address,
                    _heap: state.bound_heaps[0]
                        .clone()
                        .context("volatile graphics table lacks its view heap")?,
                })
            } else {
                Ok(Descriptor::Fixed(Descriptor::read(&list.device, address)?))
            }
        };
        let (offset, bytes) = match program.recipe.pair {
            Pair::Blit => (0, 48),
            Pair::Textured => (1, 64),
            Pair::Batch => (0, 768),
        };
        let uniform = Uniform {
            descriptor: descriptor(offset, Class::Cbv)?,
            bytes,
        };
        let texture = if program.recipe.pair == Pair::Textured {
            // The original pixel shader reads this inline word as the
            // shader-visible sampler heap index, then clamps it to 2047.
            let index = root
                .word_at(1, 0)
                .context("missing menu sampler index in root constants")?;
            let index = (index & 0x0fff_ffff).min(2047);
            let heap = state.bound_heaps[1]
                .clone()
                .context("menu sampler heap is unbound")?;
            ensure!(
                index < heap.desc.count,
                "menu sampler index {index} exceeds its heap"
            );
            let address = heap.start + u64::from(index) * super::descriptors::stride(1).unwrap();
            Some((
                descriptor(0, Class::Srv)?,
                Descriptor::Volatile {
                    address,
                    _heap: heap,
                },
            ))
        } else {
            None
        };
        Ok(Some(Self {
            program,
            target,
            depth,
            viewport,
            scissor,
            depth_bounds: graphics.depth_bounds.unwrap_or([0.0, 1.0]),
            vertices,
            index,
            uniform,
            texture,
            arguments,
        }))
    }

    pub(super) fn validate_bindings(&self, device: &Device) -> bool {
        use super::binding_validate as validation;
        let shader = self.program.recipe.pair.binding_shader_name();
        let mut valid = validation::check_attachment(&self.target, shader, 0);
        if let Some(depth) = &self.depth {
            valid &= validation::check_attachment(depth, shader, 1);
        }
        if !validation::validate_bindings() {
            return valid;
        }
        for (slot, range, _) in &self.vertices {
            valid &= range.validate(device, shader, &format!("vertex[{slot}]"));
        }
        if let Some((range, _)) = &self.index {
            valid &= range.validate(device, shader, "index");
        }
        let inspect = |descriptor: &Descriptor| match descriptor {
            Descriptor::Fixed(slot) => Some(slot.clone()),
            Descriptor::Volatile { address, .. } => device.views.lock().unwrap_or_else(|e| e.into_inner())
                .inspect_slot(*address),
        };
        match inspect(&self.uniform.descriptor) {
            Some(Slot::Constant { address, size }) => {
                let status = validation::classify_gpu_address(device, address, u64::from(size));
                if size < self.uniform.bytes || !status.is_readable_gpu_address() {
                    validation::log_mismatch("legacy_cbv", "invalid_cbv", shader, "cbv",
                        "live constant buffer", &format!("address={address:#x}+{size:#x} {status:?}"),
                        "skip-command");
                    valid = false;
                }
            }
            Some(Slot::Null) => {}
            _ => {
                validation::log_mismatch("legacy_cbv", "missing_cbv", shader, "cbv",
                    "constant buffer descriptor", "unavailable or incompatible descriptor", "skip-command");
                valid = false;
            }
        }
        if let Some((srv, sampler)) = &self.texture {
            let srv_ok = match inspect(srv) {
                Some(Slot::Image(view)) => !view.writable,
                Some(Slot::Null) => true,
                _ => false,
            };
            let sampler_ok = matches!(inspect(sampler), Some(Slot::Sampler(_) | Slot::Null));
            if !srv_ok || !sampler_ok {
                validation::log_mismatch("legacy_texture", "invalid_sampled_binding", shader, "texture/sampler",
                    "sampled image and sampler", "missing or incompatible descriptor", "skip-command");
                valid = false;
            }
        }
        valid
    }

    pub(super) fn shares_pass(&self, next: &Self) -> bool {
        ptr::eq(&*self.target, &*next.target)
            && self.depth.as_deref().map(ptr::from_ref) == next.depth.as_deref().map(ptr::from_ref)
    }

    pub(super) fn target(&self) -> &Resource {
        &self.target.resource
    }

    pub(super) fn depth_target(&self) -> Option<&Resource> {
        self.depth.as_ref().map(|attachment| &*attachment.resource)
    }

    pub(super) fn outputs(&self) -> impl Iterator<Item = &crate::com::Ref<Resource>> {
        std::iter::once(&self.target.resource).chain(self.depth.as_ref().map(|depth| &depth.resource))
    }

    pub(super) unsafe fn record_pass<'a>(
        cmd: vk::CommandBuffer,
        recording: &mut Recording<'_>,
        initialized: &mut BTreeSet<vk::Image>,
        draws: impl IntoIterator<Item = &'a Draw>,
    ) -> Result<Vec<BoundDraw<'a>>> {
        use vk::{AccessFlags2 as Access, PipelineStageFlags2 as Stage};
        let mut draws = draws.into_iter().peekable();
        let first = *draws.peek().context("empty render pass")?;
        let device = &first.target.resource.device;
        let d = &device.gpu.device;
        let target = first.target.image();
        let depth = first.depth.as_ref().map(|view| view.image());
        let is_initialized =
            |image: &Image| initialized.contains(&image.image) || image.is_in_general();
        let seen = is_initialized(target);
        let mut barriers = vec![target.barrier(
            Stage::COLOR_ATTACHMENT_OUTPUT,
            Access::COLOR_ATTACHMENT_READ | Access::COLOR_ATTACHMENT_WRITE,
            seen,
        )];
        let mut sampled = BTreeSet::new();
        let mut uploaded = BTreeSet::new();
        let mut bound = Vec::new();
        for draw in draws {
            let uniform = draw.uniform.get(device)?;
            let mut upload = None;
            let texture = if let Some((srv, sampler)) = &draw.texture {
                let (Slot::Image(view), Slot::Sampler(sampler)) =
                    (srv.slot(device)?, sampler.slot(device)?)
                else {
                    bail!("draw does not have a sampled image and sampler");
                };
                let (image, _, _) = view.materialize_view().context("sampled view has no image")?;
                ensure!(
                    !view.writable
                        && image.image != target.image
                        && depth.is_none_or(|depth| image.image != depth.image),
                    "draw samples a storage view or an active attachment"
                );
                if sampled.insert(image.image) {
                    let seen = is_initialized(&image);
                    if super::core2::recording() {
                        if let Some(placed) = &view.placed
                            && !initialized.contains(&image.image)
                        {
                            super::core2::defer_refresh(placed, Some(&view));
                        }
                    } else if let Some(placed) = &view.placed
                        && !initialized.contains(&image.image)
                        && !view.resource.is_guest_gpu_written()
                        && placed.needs_upload()
                    {
                        match unsafe { placed.upload(device, &image, cmd, recording, seen) } {
                            Ok(done) => {
                                upload = Some(done);
                                uploaded.insert(image.image);
                            }
                            Err(error) if seen => {
                                placed.defer_until_published();
                                super::bindless::note(
                                    "menu placed texture upload skipped",
                                    format_args!("{} | {error:#}", placed.state()),
                                );
                            }
                            Err(error) => return Err(error),
                        }
                    } else {
                        ensure!(seen, "draw samples an uninitialized image");
                    }
                    barriers.push(image.barrier(
                        Stage::FRAGMENT_SHADER,
                        Access::SHADER_SAMPLED_READ,
                        true,
                    ));
                }
                Some((view, sampler))
            } else {
                None
            };
            {
                for (_, range, _) in &draw.vertices {
                    recording.graphics_read(
                        range.span()?,
                        Stage::VERTEX_ATTRIBUTE_INPUT,
                        Access::VERTEX_ATTRIBUTE_READ,
                    );
                }
                if let Some((range, _)) = &draw.index {
                    recording.graphics_read(range.span()?, Stage::INDEX_INPUT, Access::INDEX_READ);
                }
                recording.graphics_read(
                    uniform.span()?,
                    Stage::VERTEX_SHADER | Stage::FRAGMENT_SHADER,
                    Access::UNIFORM_READ,
                );
            }
            bound.push(BoundDraw {
                draw,
                uniform,
                texture,
                _upload: upload,
            });
        }
        let depth_seen = depth.is_some_and(is_initialized);
        if let Some(image) = depth {
            barriers.push(image.barrier(
                Stage::EARLY_FRAGMENT_TESTS | Stage::LATE_FRAGMENT_TESTS,
                Access::DEPTH_STENCIL_ATTACHMENT_READ | Access::DEPTH_STENCIL_ATTACHMENT_WRITE,
                depth_seen,
            ));
        }
        let attachment = |view: &Attachment, seen| {
            vk::RenderingAttachmentInfo::default()
                .image_view(view.handle)
                .image_layout(vk::ImageLayout::GENERAL)
                .load_op(if seen {
                    vk::AttachmentLoadOp::LOAD
                } else {
                    vk::AttachmentLoadOp::DONT_CARE
                })
                .store_op(vk::AttachmentStoreOp::STORE)
        };
        let colors = [attachment(&first.target, seen)];
        let depth_attachment = first
            .depth
            .as_ref()
            .map(|view| attachment(view, depth_seen));
        let mut info = vk::RenderingInfo::default()
            .layer_count(first.target.range.layer_count)
            .color_attachments(&colors)
            .render_area(vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: first.target.extent,
            });
        if let Some(attachment) = &depth_attachment {
            info = info.depth_attachment(attachment);
            if depth.is_some_and(|image| image.aspect.contains(vk::ImageAspectFlags::STENCIL)) {
                info = info.stencil_attachment(attachment);
            }
        }
        unsafe {
            recording.flush_graphics_reads();
            d.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&barriers),
            );
            d.cmd_begin_rendering(cmd, &info);
            let mut pipeline = vk::Pipeline::null();
            for draw in &bound {
                draw.emit(cmd, &mut pipeline);
            }
            d.cmd_end_rendering(cmd);
        }
        initialized.insert(target.image);
        initialized.extend(uploaded);
        if let Some(image) = depth {
            initialized.insert(image.image);
        }
        Ok(bound)
    }
}

pub(super) struct BoundDraw<'a> {
    draw: &'a Draw,
    uniform: Range,
    texture: Option<(Arc<View>, Arc<Sampler>)>,
    _upload: Option<super::placed::Upload>,
}

/// What a recorded draw needs until the GPU is done, without the draw.
pub(super) struct DrawKeep {
    _uniform: Range,
    _texture: Option<(Arc<View>, Arc<Sampler>)>,
}

impl BoundDraw<'_> {
    pub(super) fn keep(self) -> DrawKeep {
        DrawKeep { _uniform: self.uniform, _texture: self.texture }
    }

    pub(super) fn complete(&self) {
        if let (Some((view, _)), Some(upload)) = (&self.texture, &self._upload) {
            view.placed
                .as_ref()
                .expect("validated placed upload")
                .complete(upload);
            view.resident_image()
                .expect("validated placed image")
                .initialize();
        }
    }
    unsafe fn emit(&self, cmd: vk::CommandBuffer, current: &mut vk::Pipeline) {
        let draw = self.draw;
        let program = &draw.program;
        let d = &program.gpu.device;
        let push = program
            .gpu
            .push_descriptors
            .as_ref()
            .expect("qualified push descriptor path");
        let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
        let uniform = [self.uniform.uniform()];
        let selectors = [&program.selector, &program.pixel_selector].map(|buffer| {
            [buffer
                .as_ref()
                .map_or(vk::DescriptorBufferInfo::default(), |buffer| {
                    vk::DescriptorBufferInfo::default()
                        .buffer(buffer.handle)
                        .range(buffer.size)
                })]
        });
        let ubo = |binding| {
            vk::WriteDescriptorSet::default()
                .dst_binding(binding)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
        };
        let mut writes = [vk::WriteDescriptorSet::default(); 5];
        writes[0] = ubo(0).buffer_info(&uniform);
        let mut count = 1;
        for (i, buffer) in selectors.iter().enumerate() {
            if buffer[0].buffer != vk::Buffer::null() {
                writes[count] = ubo(5 + i as u32).buffer_info(buffer);
                count += 1;
            }
        }
        let images;
        let samplers;
        if let Some((view, sampler)) = &self.texture {
            images = [vk::DescriptorImageInfo::default()
                .image_view(view.handle())
                .image_layout(vk::ImageLayout::GENERAL)];
            samplers = [vk::DescriptorImageInfo::default().sampler(sampler.handle)];
            writes[count] = vk::WriteDescriptorSet::default()
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&images);
            writes[count + 1] = vk::WriteDescriptorSet::default()
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(&samplers);
            count += 2;
        }
        unsafe {
            if *current != program.handle {
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, program.handle);
                d.cmd_push_constants(cmd, program.layout, stages, 0, &[0; 32]);
                *current = program.handle;
            }
            push.cmd_push_descriptor_set(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                program.layout,
                0,
                &writes[..count],
            );
            d.cmd_set_viewport(cmd, 0, &[draw.viewport]);
            d.cmd_set_scissor(cmd, 0, &[draw.scissor]);
            if program.recipe.depth_control & 8 != 0 {
                let [min, max] = draw.depth_bounds;
                d.cmd_set_depth_bounds(cmd, min, max);
            }
            for (slot, range, stride) in &draw.vertices {
                d.cmd_bind_vertex_buffers2(
                    cmd,
                    *slot,
                    &[range.buffer.handle],
                    &[range.offset],
                    Some(&[range.size]),
                    Some(&[*stride]),
                );
            }
            match draw.arguments {
                Arguments::Linear {
                    count,
                    instances,
                    start,
                    instance,
                } => {
                    let (count, instances) =
                        super::indirect_guard::clamp_direct_draw(count, instances, "legacy-draw");
                    if count > 0 && instances > 0 {
                        d.cmd_draw(cmd, count, instances, start, instance);
                    }
                }
                Arguments::Indexed {
                    count,
                    instances,
                    start,
                    vertex,
                    instance,
                } => {
                    let (count, instances) =
                        super::indirect_guard::clamp_direct_draw(count, instances, "legacy-indexed");
                    if count > 0 && instances > 0 {
                        let (range, kind) = draw.index.as_ref().expect("qualified index draw");
                        d.cmd_bind_index_buffer(cmd, range.buffer.handle, range.offset, *kind);
                        d.cmd_draw_indexed(cmd, count, instances, start, vertex, instance);
                    }
                }
            }
        }
    }
}

pub(super) fn draw_indirect(list: &List, batch: super::indirect::Batch) -> Result<bool> {
    unsafe { crate::title_look::native_draws::register(list as *const List as usize, native::deferred::engine_draw) };
    let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
    if state.closed || list.kind != 0 {
        return Ok(false);
    }
    let Some(program_arc) = state.pipeline.as_ref().and_then(|pipeline| pipeline.native_graphics()).cloned() else {
        let late = state.pipeline.as_ref().is_some_and(|pipeline| pipeline.is_late());
        if late {
            native::late::left_out();
        }
        return Ok(late);
    };
    let program_arc = program_arc.fitting(&list.device, state.graphics.target_formats());
    if let Some(result) = native::deferred::try_capture_indirect(list, &mut state, &program_arc, batch.clone()) {
        let _ = result?;
        return Ok(true);
    }
    let program = state.holds.of(&program_arc);
    if let Some(draw) = native::NativeDraw::prepare_indirect(list, &mut state, program, batch)? {
        state.native_draws += 1;
        state.commands.push(Command::NativeDraw(Box::new(draw)));
    }
    Ok(true)
}


fn push_draw(this: This, arguments: Arguments) {
    let list = unsafe { &*this.cast::<List>() };
    unsafe { crate::title_look::native_draws::register(list as *const List as usize, native::deferred::engine_draw) };
    let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
    // Bring-up (OLDWOLF_STUB=1): a draw with a stub pipeline, or one the
    // native path cannot express yet, is counted and skipped, not an error.
    if let Some(program_arc) = state.pipeline.as_ref().and_then(|p| p.native_graphics()).cloned() {
        let program_arc = program_arc.fitting(&list.device, state.graphics.target_formats());
        if let Some(result) = native::deferred::try_capture_draw(list, &mut state, &program_arc, arguments) {
            if let Err(error) = result {
                skipped_draw(&format!("native: {error:#}"));
            }
            return;
        }
        let program = state.holds.of(&program_arc);
        match native::NativeDraw::prepare(list, &mut state, program, arguments) {
            Ok(Some(draw)) => {
                state.native_draws += 1;
                state.commands.push(Command::NativeDraw(Box::new(draw)))
            }
            Ok(None) => {}
            Err(error) => skipped_draw(&format!("native: {error:#}")),
        }
        return;
    }
    if state.pipeline.as_ref().is_some_and(|pipeline| pipeline.is_late()) {
        native::late::left_out();
        return;
    }
    if super::pipeline::stubbing()
        && state.pipeline.as_ref().is_none_or(|pipeline| pipeline.is_stub())
    {
        let why = state.pipeline.as_ref().and_then(|p| p.stub_reason()).map_or("no pipeline", |w| &**w);
        skipped_draw(&format!("stub pipeline | {why}"));
        return;
    }
    match Draw::prepare(list, &state, arguments) {
        Ok(Some(draw)) => {
            crate::status::count(&crate::status::FALLBACK_DRAWS);
            state.commands.push(Command::Draw(Box::new(draw)));
        }
        Ok(None) => {}
        Err(error) if super::pipeline::stubbing() => skipped_draw(&format!("{error:#}")),
        Err(error) => {
            state.error = Some(com::NOT_IMPLEMENTED);
            eprintln!("oldwolf draw rejected | {error:#}");
        }
    }
}

fn skipped_draw(why: &str) {
    // Each reason once, then the running count.
    static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.len() < 256 && !seen.iter().any(|s| s == why) {
            seen.push(why.to_owned());
            println!("oldwolf draw skipped first | {why}");
        }
    }
    static SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = SKIPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    crate::status::skip(&crate::status::SKIPPED_DRAWS, "draw_recording");
    if n <= 4 || n.is_power_of_two() {
        println!("oldwolf draw skipped | n={n} | {why}");
    }
}

pub(super) unsafe extern "system" fn draw(
    this: This,
    count: u32,
    instances: u32,
    start: u32,
    instance: u32,
) {
    push_draw(
        this,
        Arguments::Linear {
            count,
            instances,
            start,
            instance,
        },
    );
}

pub(super) unsafe extern "system" fn draw_indexed(
    this: This,
    count: u32,
    instances: u32,
    start: u32,
    vertex: i32,
    instance: u32,
) {
    push_draw(
        this,
        Arguments::Indexed {
            count,
            instances,
            start,
            vertex,
            instance,
        },
    );
}
