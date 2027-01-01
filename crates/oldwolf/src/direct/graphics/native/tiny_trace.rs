//! A read-only raster probe. Run just before the chosen job. Redirect the
//! shader's residency writes to a private buffer, and OR descriptor classes
//! per slot in a second buffer. No changes to the game's pipeline or sets.
use super::*;
use std::collections::HashMap;

pub(super) const STORAGE: u32 = 1;
pub(super) const TEXEL: u32 = 2;
pub(super) const TEXTURE: u32 = 4;
pub(super) const SAMPLER: u32 = 8;
pub(super) const UAV: u32 = 16;
const MARK_BYTES: u64 = 1 << 20;

pub(super) fn instructions(mut code: &[u32]) -> impl Iterator<Item = &[u32]> {
    std::iter::from_fn(move || {
        let n = (*code.first()? >> 16) as usize;
        if n == 0 {
            return None;
        }
        let (a, b) = code.split_at_checked(n)?;
        code = b;
        Some(a)
    })
}

fn inst(dst: &mut Vec<u32>, op: u32, args: &[u32]) {
    dst.push(((args.len() + 1) as u32) << 16 | op);
    dst.extend_from_slice(args);
}

pub(super) fn traced(words: &[u32], slots: u32, groups: u32) -> Result<Vec<u32>> {
    ensure!(
        words.len() >= 5 && words[0] == 0x07230203 && words[1] >= 0x10400,
        "unsupported module"
    );
    let mut sets = HashMap::new();
    let mut bindings = HashMap::new();
    let mut vertex = None;
    let mut position = None;
    let mut float = None;
    let mut vec4 = None;
    let mut glsl = None;
    let mut uint = None;
    let mut pointers = HashMap::new();
    let mut local = std::collections::HashSet::new();
    let mut storage_ptr = None;
    let all: Vec<_> = instructions(&words[5..]).collect();
    for w in &all {
        match (w[0] as u16, &w[1..]) {
            (71, [id, 34, n]) => {
                sets.insert(*id, *n);
            }
            (71, [id, 33, n]) => {
                bindings.insert(*id, *n);
            }
            (71, [id, 11, 42]) => vertex = Some(*id), // BuiltIn VertexIndex
            (71, [id, 11, 0]) => position = Some(*id),
            (22, [id, 32]) => float = Some(*id),
            (23, [id, ty, 4]) if Some(*ty) == float => vec4 = Some(*id),
            (11, [id, name, ..]) if *name == u32::from_le_bytes(*b"GLSL") => glsl = Some(*id),
            (21, [id, 32, 0]) => uint = Some(*id),
            (32, [id, space, t]) => {
                pointers.insert(*id, *space);
                if *space == 12 && Some(*t) == uint {
                    storage_ptr = Some(*id);
                }
            }
            (59 | 65 | 66, [ty, id, ..]) if matches!(pointers.get(ty), Some(3 | 6 | 7)) => {
                local.insert(*id);
            }
            (62, [id, ..]) if !local.contains(id) => bail!("external store via {id}"),
            (63 | 64 | 67 | 70 | 98 | 120 | 227..=240 | 242 | 318 | 319, _) => {
                bail!("unsupported memory operation {}", w[0] as u16)
            }
            _ => {}
        }
    }
    let uint = uint.context("missing uint")?;
    let glsl = glsl.context("no GLSL import")?;
    let mut next = words[3];
    let mut id = || {
        next += 1;
        next - 1
    };
    let array = id();
    let block = id();
    let ptr = id();
    let log = id();
    let elem = storage_ptr.unwrap_or_else(&mut id);
    let constants = [id(), id(), id(), id(), id(), id()];
    let overflow = id();
    let mut annotations = Vec::new();
    inst(&mut annotations, 71, &[array, 6, 4]);
    inst(&mut annotations, 71, &[block, 2]);
    inst(&mut annotations, 72, &[block, 0, 35, 0]);
    inst(&mut annotations, 71, &[log, 34, 2]);
    inst(&mut annotations, 71, &[log, 33, 1]);
    let mut decl = Vec::new();
    inst(&mut decl, 29, &[array, uint]);
    inst(&mut decl, 30, &[block, array]);
    inst(&mut decl, 32, &[ptr, 12, block]);
    if storage_ptr.is_none() {
        inst(&mut decl, 32, &[elem, 12, uint]);
    }
    inst(&mut decl, 59, &[ptr, log, 12]);
    for (i, k) in [0, 1, 2, 4, 8, 16].into_iter().enumerate() {
        inst(&mut decl, 43, &[uint, constants[i], k]);
    }
    inst(&mut decl, 43, &[uint, overflow, slots + 65536]);
    // The descriptor log ends in an overflow sentinel. Follow it with
    // five words per vertex (clip.xyzw bits and a presence flag). Repeated
    // invocations of the same index OR the same bits into zeroed storage.
    let mut export = Vec::new();
    if let Some(index) = vertex {
        let pos = position.context("missing Position")?;
        let vec4 = vec4.context("missing float4")?;
        let float = float.context("missing float")?;
        let [limit, stride, base, v, bounded, offset, start, clip] = std::array::from_fn(|_| id());
        inst(&mut decl, 43, &[uint, limit, groups * 128]); // one extra row for invalid indices
        inst(&mut decl, 43, &[uint, stride, 5]);
        inst(&mut decl, 43, &[uint, base, slots + 65537]);
        inst(&mut export, 61, &[uint, v, index]);
        inst(&mut export, 12, &[uint, bounded, glsl, 38, v, limit]);
        inst(&mut export, 132, &[uint, offset, bounded, stride]);
        inst(&mut export, 128, &[uint, start, offset, base]);
        inst(&mut export, 61, &[vec4, clip, pos]);
        let mut at = start;
        for k in 0..5 {
            let bits = if k < 4 {
                let (component, bits) = (id(), id());
                inst(&mut export, 81, &[float, component, clip, k]);
                inst(&mut export, 124, &[uint, bits, component]);
                bits
            } else {
                constants[1]
            };
            let dst = id();
            inst(&mut export, 65, &[elem, dst, log, constants[0], at]);
            inst(
                &mut export,
                241,
                &[uint, id(), dst, constants[1], constants[0], bits],
            );
            if k < 4 {
                let add = id();
                inst(&mut export, 128, &[uint, add, at, constants[1]]);
                at = add;
            }
        }
        ensure!(
            all.iter().filter(|w| w[0] as u16 == 253).count() == 1,
            "multiple VS exits"
        );
    }
    let mut out = words[..5].to_vec();
    let mut marked = 0;
    let mut usage = std::collections::HashSet::new();
    for w in all {
        let op = w[0] as u16;
        if op == 71 {
            out.append(&mut annotations);
        }
        if op == 54 {
            out.append(&mut decl);
        }
        if op == 15 {
            out.push(w[0] + (1 << 16));
            out.extend_from_slice(&w[1..]);
            out.push(log);
            continue;
        }
        if op == 71 && sets.get(&w[1]) == Some(&0) && bindings.get(&w[1]) == Some(&6) {
            if w[2] == 34 {
                inst(&mut out, 71, &[w[1], 34, 2]);
                continue;
            }
            if w[2] == 33 {
                inst(&mut out, 71, &[w[1], 33, 0]);
                continue;
            }
        }
        if matches!(op, 65 | 66)
            && w.len() >= 5
            && let Some(&binding) = bindings.get(&w[3])
        {
            let class = match (sets[&w[3]], binding) {
                (1, 0) => 1,
                (0, 4) => 2,
                (0, 1) => 3,
                (0, 3) => 4,
                (0, 2) => 5,
                (0, 6) => {
                    usage.insert(w[2]);
                    0
                }
                (0, 0) => 0,
                pair => bail!("unsupported descriptor {pair:?}"),
            };
            if class != 0 {
                let at = id();
                // Bound the diagnostic write independently of the runtime
                // table pass. The last word signals an invalid descriptor.
                let bounded = id();
                inst(&mut out, 12, &[uint, bounded, glsl, 38, w[4], overflow]);
                inst(&mut out, 65, &[elem, at, log, constants[0], bounded]);
                inst(
                    &mut out,
                    241,
                    &[uint, id(), at, constants[1], constants[0], constants[class]],
                );
                marked += 1;
            }
        }
        // The probe only learns descriptors. Never let the second pair
        // write the live UAV twice. The real PS and replay still write it.
        if op == 99 {
            continue;
        }
        if op == 253 {
            out.append(&mut export);
        }
        if op == 241 {
            ensure!(usage.contains(&w[3]), "atomic outside usage buffer");
        }
        out.extend_from_slice(w);
    }
    ensure!(
        marked != 0 && decl.is_empty() && annotations.is_empty(),
        "no traceable descriptors"
    );
    out[3] = next;
    Ok(out)
}

pub(super) struct Trace {
    pub(super) views: u32,
    pub(super) groups: u32,
    gpu: Arc<Gpu>,
    storage: Buffer,
    host: Buffer,
    third: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    pipe: vk::Pipeline,
}

impl Drop for Trace {
    fn drop(&mut self) {
        let d = &self.gpu.device;
        unsafe {
            d.destroy_pipeline(self.pipe, None);
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.third, None);
        }
    }
}

impl Trace {
    pub(super) fn new(
        draw: &NativeDraw,
        code: &Code,
        slots: u32,
        groups: u32,
    ) -> Result<Arc<Self>> {
        let gpu = &draw.program.gpu;
        let d = &gpu.device;
        let (layouts, _) = gpu
            .buffer_views
            .capture_sets(draw.layout)
            .context("missing native descriptor sets")?;
        let vs = traced(&code.driver_vs, slots, groups)?;
        let ps = traced(&code.driver_ps, slots, groups)?;
        let bytes = (u64::from(slots) + 65537) * 4 + (u64::from(groups) * 128 + 1) * 20;
        ensure!(
            bytes <= gpu.properties.limits.max_storage_buffer_range as u64,
            "probe too large"
        );
        let mut this = Self {
            views: slots,
            groups,
            gpu: gpu.clone(),
            storage: Buffer::new(gpu, MARK_BYTES + bytes, Placement::Local)?,
            host: Buffer::new(gpu, bytes, Placement::Mapped)?,
            third: Default::default(),
            layout: Default::default(),
            pool: Default::default(),
            set: Default::default(),
            pipe: Default::default(),
        };
        let all = vk::ShaderStageFlags::ALL;
        let ty = vk::DescriptorType::STORAGE_BUFFER;
        let bindings = [0, 1].map(|b| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(b)
                .descriptor_type(ty)
                .descriptor_count(1)
                .stage_flags(all)
        });
        unsafe {
            this.third = d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            this.layout = d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[layouts[0], layouts[1], this.third])
                    .push_constant_ranges(&[vk::PushConstantRange::default()
                        .size(128)
                        .stage_flags(all)]),
                None,
            )?;
            this.pool = d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&[vk::DescriptorPoolSize {
                        ty,
                        descriptor_count: 2,
                    }]),
                None,
            )?;
            this.set = d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(this.pool)
                    .set_layouts(&[this.third]),
            )?[0];
            let info = |offset, range| {
                [vk::DescriptorBufferInfo::default()
                    .buffer(this.storage.handle)
                    .offset(offset)
                    .range(range)]
            };
            let write = |b| {
                vk::WriteDescriptorSet::default()
                    .dst_set(this.set)
                    .dst_binding(b)
                    .descriptor_type(ty)
            };
            d.update_descriptor_sets(
                &[
                    write(0).buffer_info(&info(0, MARK_BYTES)),
                    write(1).buffer_info(&info(MARK_BYTES, bytes)),
                ],
                &[],
            );
        }
        this.pipe = pipeline(d, this.layout, draw, &vs, &ps)?;
        Ok(Arc::new(this))
    }

    pub(super) fn record(
        &self,
        cmd: vk::CommandBuffer,
        draw: &NativeDraw,
        mesh: &mesh::PreparedMesh<'_>,
        scratch: vk::Buffer,
        guard: vk::Buffer,
        set1: vk::DescriptorSet,
    ) {
        let d = &self.gpu.device;
        let attachment = |a: &Attachment| {
            vk::RenderingAttachmentInfo::default()
                .image_view(a.handle)
                .image_layout(vk::ImageLayout::GENERAL)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)
        };
        let colors: Vec<_> = draw.colors.iter().map(|a| attachment(a)).collect();
        let depth = attachment(draw.depth.as_ref().unwrap());
        let render = vk::RenderingInfo::default()
            .layer_count(1)
            .render_area(vk::Rect2D::default().extent(draw.extent))
            .color_attachments(&colors)
            .depth_attachment(&depth)
            .stencil_attachment(&depth);
        unsafe {
            d.cmd_fill_buffer(cmd, self.storage.handle, 0, vk::WHOLE_SIZE, 0);
            sync(d, cmd);
            d.cmd_begin_rendering(cmd, &render);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipe);
            d.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.layout,
                0,
                &[draw.set, set1, self.set],
                &[],
            );
            d.cmd_push_constants(
                cmd,
                self.layout,
                vk::ShaderStageFlags::ALL,
                0,
                raw(&draw.push),
            );
            mesh.emit(d, cmd, scratch, guard);
            d.cmd_end_rendering(cmd);
            sync(d, cmd);
            d.cmd_copy_buffer(
                cmd,
                self.storage.handle,
                self.host.handle,
                &[vk::BufferCopy::default()
                    .src_offset(MARK_BYTES)
                    .size(self.host.size)],
            );
            sync(d, cmd);
        }
    }

    pub(super) fn positions(&self, groups: u32) -> Result<&[u8]> {
        let tail = &readback(&self.host)?[(self.views as usize + 65537) * 4..];
        ensure!(word(&tail[tail.len() - 4..]) == 0, "vertex index overflow");
        tail.get(..groups as usize * 128 * 20)
            .context("missing positions")
    }

    pub(super) fn slots(&self) -> Result<Vec<(u32, u32)>> {
        let bytes = &readback(&self.host)?[..(self.views as usize + 65537) * 4];
        ensure!(
            word(&bytes[bytes.len() - 4..]) == 0,
            "probe descriptor out of range"
        );
        let list: Vec<_> = bytes
            .chunks_exact(4)
            .enumerate()
            .filter_map(|(slot, word)| {
                let mask = u32::from_le_bytes(word.try_into().unwrap());
                (mask != 0).then_some((slot as u32, mask))
            })
            .collect();
        ensure!(
            list.len() <= 512 && list.iter().all(|(_, mask)| *mask < 32),
            "invalid trace or more than 512 descriptors"
        );
        Ok(list)
    }
}

fn pipeline(
    d: &ash::Device,
    layout: vk::PipelineLayout,
    draw: &NativeDraw,
    vs: &[u32],
    ps: &[u32],
) -> Result<vk::Pipeline> {
    let state = state(draw)?;
    let viewports = [draw.viewport];
    let scissors = [draw.scissor];
    let vp = vk::PipelineViewportStateCreateInfo::default()
        .viewports(&viewports)
        .scissors(&scissors);
    let vi = vk::PipelineVertexInputStateCreateInfo::default();
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let rs = vk::PipelineRasterizationStateCreateInfo::default()
        .line_width(1.)
        .cull_mode(vk::CullModeFlags::from_raw(state[0]))
        .front_face(vk::FrontFace::from_raw(state[1] as i32));
    let ms = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    // Ignore depth and stencil for the probe so even a stencil transition
    // within the job cannot hide a descriptor. This can over-report reads.
    let depth = vk::PipelineDepthStencilStateCreateInfo::default();
    let masks = [vk::PipelineColorBlendAttachmentState::default(); 6];
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&masks);
    let r = &draw.program.vk.recipe;
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&r.colors)
        .depth_attachment_format(r.depth_format)
        .stencil_attachment_format(r.stencil_format);
    unsafe {
        let module = |w: &[u32]| {
            d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(w), None)
        };
        let vertex = module(vs)?;
        let pixel = match module(ps) {
            Ok(p) => p,
            Err(e) => {
                d.destroy_shader_module(vertex, None);
                return Err(e.into());
            }
        };
        let stage = |module, stage| {
            vk::PipelineShaderStageCreateInfo::default()
                .module(module)
                .stage(stage)
                .name(c"main")
        };
        let stages = [
            stage(vertex, vk::ShaderStageFlags::VERTEX),
            stage(pixel, vk::ShaderStageFlags::FRAGMENT),
        ];
        let info = vk::GraphicsPipelineCreateInfo::default()
            .layout(layout)
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .depth_stencil_state(&depth)
            .color_blend_state(&blend)
            .push_next(&mut rendering);
        let result = d.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None);
        d.destroy_shader_module(vertex, None);
        d.destroy_shader_module(pixel, None);
        Ok(result.map_err(|(_, e)| e)?[0])
    }
}
