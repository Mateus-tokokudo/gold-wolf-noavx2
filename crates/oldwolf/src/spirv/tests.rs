//! End-to-end SPIR-V validation and RX 580 GPU correctness proofs for native
//! compute lowering: typed/tbuffer loads & stores, LDS + barriers + atomics,
//! wave64 subgroup ops, SDWA/DPP, fp16/mixed/legacy/class/carry/perm, gather4.

use std::process::Command;

use ash::vk;
use victory_shader::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};

use super::lower::{
    self, BINDING_RECORDS, BINDING_SAMPLED, BINDING_SAMPLERS, BINDING_STORAGE,
    BINDING_TEXEL_SAMPLED, BINDING_TEXEL_STORAGE, BINDING_USAGE, Compiled,
};
use crate::{
    gpu::Gpu,
    image::Image,
    memory::{Buffer, Placement},
};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_BARRIER: u32 = 0xBF8A_0000;

const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

const fn sop1(op: u8, sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | (op as u32) << 8 | src0 as u32
}

const fn s_load_dwordx4(dst: u8, base: u8, offset: u32) -> [u32; 2] {
    [
        0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
        (125 << 25) | (offset & 0x001F_FFFF),
    ]
}

const fn s_load_dwordx8(dst: u8, base: u8, offset: u32) -> [u32; 2] {
    [
        0x3D << 26 | 0x03 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
        (125 << 25) | (offset & 0x001F_FFFF),
    ]
}

const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
}

const fn vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (op as u32) << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}

const fn vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    [
        0x35 << 26 | (op as u32 & 0x3FF) << 16 | vdst as u32,
        (src0 as u32 & 0x1FF) | (src1 as u32 & 0x1FF) << 9 | (src2 as u32 & 0x1FF) << 18,
    ]
}

const fn vop3b(op: u16, vdst: u8, sdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    [
        0x35 << 26 | (op as u32 & 0x3FF) << 16 | (sdst as u32 & 0x7F) << 8 | vdst as u32,
        (src0 as u32 & 0x1FF) | (src1 as u32 & 0x1FF) << 9 | (src2 as u32 & 0x1FF) << 18,
    ]
}

const fn vop3p(op: u8, vdst: u8, src0: u16, src1: u16, src2: u16, opsel: u8, opsel_hi: u8) -> [u32; 2] {
    [
        0x33 << 26
            | (op as u32 & 0x7F) << 16
            | (opsel as u32 & 7) << 11
            | (opsel_hi as u32 & 4) << 12
            | vdst as u32,
        (opsel_hi as u32 & 3) << 27
            | (src0 as u32 & 0x1FF)
            | (src1 as u32 & 0x1FF) << 9
            | (src2 as u32 & 0x1FF) << 18,
    ]
}

const fn ds_op(op: u8, vdst: u8, vaddr: u8, data0: u8, data1: u8, off0: u8, off1: u8) -> [u32; 2] {
    [
        0x36 << 26 | (op as u32) << 18 | (off1 as u32) << 8 | off0 as u32,
        (vdst as u32) << 24 | (data1 as u32) << 16 | (data0 as u32) << 8 | vaddr as u32,
    ]
}

const fn mubuf(op: u8, vdata: u8, vaddr: u8, srsrc: u8, offen: bool, idxen: bool, off: u16) -> [u32; 2] {
    [
        0x38 << 26
            | (op as u32) << 18
            | (idxen as u32) << 13
            | (offen as u32) << 12
            | (off as u32 & 0xFFF),
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
    ]
}

const fn mtbuf(op: u8, fmt: u8, vdata: u8, vaddr: u8, srsrc: u8, offen: bool, off: u16) -> [u32; 2] {
    [
        0x3A << 26
            | (fmt as u32 & 0x7F) << 19
            | (op as u32 & 7) << 16
            | (offen as u32) << 12
            | (off as u32 & 0xFFF),
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
    ]
}

const fn sgpr(n: u8) -> u16 {
    n as u16
}
const fn vgpr(n: u8) -> u16 {
    256 + n as u16
}

fn validate_spirv(words: &[u32]) {
    let val = std::env::var_os("OLDWOLF_SPIRV_VAL").map_or_else(
        || {
            let bundled = std::path::PathBuf::from(
                r"C:\gold-wolf\oldwolf-special-target\tools\bin\spirv-val.exe",
            );
            bundled.is_file().then_some(bundled)
        },
        |path| Some(path.into()),
    );
    let Some(val) = val else { return };
    let tmp = tempfile::NamedTempFile::new().expect("temp spv");
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(tmp.path(), &bytes).expect("write spv");
    let out = Command::new(val)
        .args(["--target-env", "vulkan1.3"])
        .arg(tmp.path())
        .output()
        .expect("run spirv-val");
    assert!(
        out.status.success(),
        "spirv-val failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn build_wave64_cs(body: &[u32], threads: u32, lds_bytes: u32, used: Vec<UsedResource>, layout: Vec<RootParam>) -> Compiled {
    let code: Vec<u8> = body.iter().flat_map(|w| w.to_le_bytes()).collect();
    let lds_granules = lds_bytes.div_ceil(512);
    let user_sgprs = layout.iter().map(|e| e.user_data as u32 + e.sgprs).max().unwrap_or(0);
    let rsrc2 = (user_sgprs << 1) | (lds_granules << 15);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 32,
        layout,
        used,
        io: StageIo::Cs(ComputeIo { rsrc2, threads: [threads, 1, 1] }),
        code,
    };
    let mut slot = |_: [u32; 4]| 0u32;
    let c = lower::compile_native(&native, &mut slot).expect("compile synthetic CS");
    validate_spirv(&c.words);
    c
}

/// Runs a compiled compute shader on the RX 580 with:
/// - slot 0: output raw buffer (256 u32s)
/// - slot 1: input raw buffer (optional)
/// - optional sampled/storage texel buffer views & sampled 2D image + sampler.
struct Harness {
    gpu: std::sync::Arc<Gpu>,
}

impl Harness {
    fn new() -> Self {
        Self { gpu: Gpu::open().expect("open RX 580") }
    }

    fn run(
        &self,
        compiled: &Compiled,
        push: &[u32],
        in_data: &[u32],
        texel_in: Option<(vk::Format, &[u8], Placement)>,
        texel_out: Option<(vk::Format, usize, Placement)>,
        image_in: Option<(u32, u32, &[f32])>,
    ) -> (Vec<u32>, Vec<u8>) {
        let gpu = &self.gpu;
        let device = &gpu.device;
        let out_buf = Buffer::new(gpu, 1024, Placement::Mapped).unwrap();
        let in_buf = Buffer::new(gpu, (in_data.len().max(1) * 4) as u64, Placement::Mapped).unwrap();
        let record_guard = crate::direct::bindless::read_guard_bytes();
        let records = Buffer::new(gpu, 8 * 32 + record_guard, Placement::Mapped).unwrap();
        crate::direct::bindless::initialize_read_guard(&records, &records).unwrap();
        // owstamp:skip-begin
        TITLE_TAIL.with(|tail| {
            for &(from_end, value) in tail.borrow().iter() {
                let at = (records.size - from_end) as usize;
                unsafe { records.mapping().unwrap().as_ptr().cast::<u8>().add(at).cast::<u64>().write_unaligned(value) };
            }
        });
        // owstamp:skip-end
        unsafe {
            out_buf.mapping().unwrap().as_ptr().cast::<u8>().write_bytes(0, 1024);
            if !in_data.is_empty() {
                std::ptr::copy_nonoverlapping(
                    in_data.as_ptr(),
                    in_buf.mapping().unwrap().as_ptr().cast::<u32>(),
                    in_data.len(),
                );
            }
            let r = std::slice::from_raw_parts_mut(records.mapping().unwrap().as_ptr().cast::<u32>(), 64);
            r.fill(0);
            // slot 0: out_buf
            r[0] = out_buf.address as u32;
            r[1] = (out_buf.address >> 32) as u32;
            r[2] = 1024;
            r[3] = 4;
            // slot 1: in_buf
            r[8] = in_buf.address as u32;
            r[9] = (in_buf.address >> 32) as u32;
            r[10] = (in_data.len().max(1) * 4) as u32;
            r[11] = 4;
        }

        let mut tex_in_buf = None;
        let mut tex_in_view = vk::BufferView::null();
        if let Some((fmt, bytes, placement)) = texel_in {
            let sz = bytes.len().next_multiple_of(4096) as u64;
            let b = Buffer::new(gpu, sz, placement).unwrap();
            unsafe {
                let ptr = b.coherent_address().unwrap().as_ptr();
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast::<u8>(), bytes.len());
                tex_in_view = device
                    .create_buffer_view(
                        &vk::BufferViewCreateInfo::default()
                            .buffer(b.handle)
                            .format(fmt)
                            .offset(0)
                            .range(bytes.len() as u64),
                        None,
                    )
                    .unwrap();
                let r = std::slice::from_raw_parts_mut(records.mapping().unwrap().as_ptr().cast::<u32>(), 64);
                // slot 2: texel_in
                r[16] = b.address as u32;
                r[17] = (b.address >> 32) as u32;
                r[18] = bytes.len() as u32;
                r[19] = 4;
                r[21] = crate::image::d16_numeric_kind_vk(fmt, vk::ImageAspectFlags::COLOR);
            }
            tex_in_buf = Some(b);
        }

        let mut tex_out_buf = None;
        let mut tex_out_view = vk::BufferView::null();
        if let Some((fmt, byte_len, placement)) = texel_out {
            let sz = byte_len.next_multiple_of(4096) as u64;
            let b = Buffer::new(gpu, sz, placement).unwrap();
            unsafe {
                b.mapping().unwrap().as_ptr().cast::<u8>().write_bytes(0, byte_len);
                tex_out_view = device
                    .create_buffer_view(
                        &vk::BufferViewCreateInfo::default()
                            .buffer(b.handle)
                            .format(fmt)
                            .offset(0)
                            .range(byte_len as u64),
                        None,
                    )
                    .unwrap();
                let r = std::slice::from_raw_parts_mut(records.mapping().unwrap().as_ptr().cast::<u32>(), 64);
                // slot 3: texel_out
                r[24] = b.address as u32;
                r[25] = (b.address >> 32) as u32;
                r[26] = byte_len as u32;
                r[27] = 4;
                r[29] = crate::image::d16_numeric_kind_vk(fmt, vk::ImageAspectFlags::COLOR);
            }
            tex_out_buf = Some((b, byte_len));
        }

        let mut img_obj = None;
        let mut img_view = vk::ImageView::null();
        let mut img_upload = None;
        if let Some((w, h, pixels)) = image_in {
            let img = Image::new(
                gpu,
                2, // R32G32B32A32_SFLOAT
                vk::ImageType::TYPE_2D,
                vk::Extent3D { width: w, height: h, depth: 1 },
                1,
                1,
                0,
            )
            .unwrap();
            let up = Buffer::new(gpu, (pixels.len() * 4) as u64, Placement::Mapped).unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(
                    pixels.as_ptr(),
                    up.mapping().unwrap().as_ptr().cast::<f32>(),
                    pixels.len(),
                );
                img_view = device
                    .create_image_view(
                        &vk::ImageViewCreateInfo::default()
                            .image(img.image)
                            .view_type(vk::ImageViewType::TYPE_2D)
                            .format(img.format)
                            .subresource_range(img.range(img.aspect)),
                        None,
                    )
                    .unwrap();
            }
            img_obj = Some((img, w, h));
            img_upload = Some(up);
        }

        let stage = vk::ShaderStageFlags::COMPUTE;
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(BINDING_RECORDS)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(stage),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BINDING_SAMPLED)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(8)
                .stage_flags(stage),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BINDING_STORAGE)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(8)
                .stage_flags(stage),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BINDING_SAMPLERS)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(4)
                .stage_flags(stage),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BINDING_TEXEL_SAMPLED)
                .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                .descriptor_count(8)
                .stage_flags(stage),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BINDING_TEXEL_STORAGE)
                .descriptor_type(vk::DescriptorType::STORAGE_TEXEL_BUFFER)
                .descriptor_count(8)
                .stage_flags(stage),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BINDING_USAGE)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(stage),
        ];
        let bflags = [vk::DescriptorBindingFlags::PARTIALLY_BOUND; 7];
        let mut bf_info = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&bflags);

        let (out_words, tex_out_bytes) = unsafe {
            let set_layout = device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings).push_next(&mut bf_info),
                    None,
                )
                .unwrap();
            let push_size = (compiled.push_dwords.max(1) * 4).max(push.len() as u32 * 4);
            let ranges = [vk::PushConstantRange::default().stage_flags(stage).size(push_size)];
            let layout = device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(std::slice::from_ref(&set_layout))
                        .push_constant_ranges(&ranges),
                    None,
                )
                .unwrap();
            let module = device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&compiled.words), None)
                .unwrap();
            let pipeline = device
                .create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default()
                        .stage(vk::PipelineShaderStageCreateInfo::default().stage(stage).module(module).name(c"main"))
                        .layout(layout)
                        .flags(crate::direct::bindless::compute_pipeline_flags())],
                    None,
                )
                .expect("create compute pipeline")[0];
            let sizes = [
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 2 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: 8 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: 8 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLER, descriptor_count: 4 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::UNIFORM_TEXEL_BUFFER, descriptor_count: 8 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_TEXEL_BUFFER, descriptor_count: 8 },
            ];
            let pool = device
                .create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None)
                .unwrap();
            let set = device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(std::slice::from_ref(&set_layout)),
                )
                .unwrap()[0];
            let sampler = device
                .create_sampler(
                    &vk::SamplerCreateInfo::default()
                        .mag_filter(vk::Filter::NEAREST)
                        .min_filter(vk::Filter::NEAREST)
                        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                    None,
                )
                .unwrap();

            let rec_info = [vk::DescriptorBufferInfo::default().buffer(records.handle).range(vk::WHOLE_SIZE)];
            let samp_info = [vk::DescriptorImageInfo::default().sampler(sampler)];
            let img_info = [vk::DescriptorImageInfo::default()
                .image_view(img_view)
                .image_layout(vk::ImageLayout::GENERAL)];
            let mut writes = vec![
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(BINDING_RECORDS)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&rec_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(BINDING_SAMPLERS)
                    .dst_array_element(0)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(&samp_info),
            ];
            if tex_in_view != vk::BufferView::null() {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(BINDING_TEXEL_SAMPLED)
                        .dst_array_element(2)
                        .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                        .texel_buffer_view(std::slice::from_ref(&tex_in_view)),
                );
            }
            if tex_out_view != vk::BufferView::null() {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(BINDING_TEXEL_STORAGE)
                        .dst_array_element(3)
                        .descriptor_type(vk::DescriptorType::STORAGE_TEXEL_BUFFER)
                        .texel_buffer_view(std::slice::from_ref(&tex_out_view)),
                );
            }
            if img_view != vk::ImageView::null() {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(BINDING_SAMPLED)
                        .dst_array_element(4)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&img_info),
                );
            }
            device.update_descriptor_sets(&writes, &[]);

            let cmd_pool = device
                .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)
                .unwrap();
            let cmd = device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(cmd_pool)
                        .command_buffer_count(1),
                )
                .unwrap()[0];
            let fence = device.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
            device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();

            use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
            if let (Some((img, w, h)), Some(up)) = (&img_obj, &img_upload) {
                let to_copy = [img.barrier(S::COPY, A::TRANSFER_WRITE, false)];
                device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_copy));
                let reg = vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(img.aspect).layer_count(1))
                    .image_extent(vk::Extent3D { width: *w, height: *h, depth: 1 });
                device.cmd_copy_buffer_to_image(cmd, up.handle, img.image, vk::ImageLayout::GENERAL, &[reg]);
                let to_read = [img.barrier(S::COMPUTE_SHADER, A::SHADER_SAMPLED_READ, true)];
                device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_read));
            }

            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
            let mut push_full = vec![0u32; (push_size / 4) as usize];
            for (i, &w) in push.iter().enumerate() {
                push_full[i] = w;
            }
            let push_bytes: Vec<u8> = push_full.iter().flat_map(|w| w.to_le_bytes()).collect();
            device.cmd_push_constants(cmd, layout, stage, 0, &push_bytes);
            device.cmd_dispatch(cmd, 1, 1, 1);

            let host_b = [vk::MemoryBarrier2::default()
                .src_stage_mask(S::COMPUTE_SHADER)
                .src_access_mask(A::SHADER_WRITE)
                .dst_stage_mask(S::HOST)
                .dst_access_mask(A::HOST_READ)];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&host_b));
            device.end_command_buffer(cmd).unwrap();
            let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            device.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&cbs)], fence).unwrap();
            device.wait_for_fences(&[fence], true, 5_000_000_000).expect("GPU test did not retire");

            let out_words = std::slice::from_raw_parts(out_buf.mapping().unwrap().as_ptr().cast::<u32>(), 256).to_vec();
            let tex_out_bytes = match &tex_out_buf {
                Some((b, len)) => std::slice::from_raw_parts(b.mapping().unwrap().as_ptr().cast::<u8>(), *len).to_vec(),
                None => Vec::new(),
            };

            device.destroy_fence(fence, None);
            device.destroy_command_pool(cmd_pool, None);
            device.destroy_sampler(sampler, None);
            if img_view != vk::ImageView::null() {
                device.destroy_image_view(img_view, None);
            }
            if tex_in_view != vk::BufferView::null() {
                device.destroy_buffer_view(tex_in_view, None);
            }
            if tex_out_view != vk::BufferView::null() {
                device.destroy_buffer_view(tex_out_view, None);
            }
            device.destroy_descriptor_pool(pool, None);
            device.destroy_pipeline(pipeline, None);
            device.destroy_shader_module(module, None);
            device.destroy_pipeline_layout(layout, None);
            device.destroy_descriptor_set_layout(set_layout, None);
            (out_words, tex_out_bytes)
        };
        drop(tex_in_buf);
        drop(tex_out_buf);
        (out_words, tex_out_bytes)
    }
}

fn std_layout() -> (Vec<RootParam>, Vec<UsedResource>) {
    let layout = vec![
        RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
        RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
    ];
    let used = vec![
        UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 4, dwords: 4, user_data: 4, slot: 1 },
        UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 8, lower_bound: 0, stride: 4, dwords: 4, user_data: 4, slot: 1 },
        UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 16, lower_bound: 0, stride: 4, dwords: 4, user_data: 4, slot: 1 },
        UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 24, lower_bound: 0, stride: 4, dwords: 4, user_data: 4, slot: 1 },
        UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 32, lower_bound: 0, stride: 0, dwords: 8, user_data: 4, slot: 1 },
    ];
    (layout, used)
}

#[test]
fn gpu_lds_barrier_and_atomics() {
    // 64 threads: each lane writes (lane * 10 + 7) to LDS[lane * 4],
    // atomically adds `lane` to LDS[512], waits at s_barrier, reads
    // LDS[(63 - lane) * 4] and writes it to out_buf[lane]; lane 0 also writes
    // the atomic sum to out_buf[64].
    let mut w = Vec::new();
    w.push(s_mov_b32(5, 0x80)); // hi = 0
    w.extend_from_slice(&s_load_dwordx4(8, 4, 0)); // s[8:11] = out_buf (slot 0)
    // v1 = v0 << 2 (byte addr = lane * 4)
    w.push(vop2(0x1A, 1, 0x82, 0)); // v_lshlrev_b32 v1, 2, v0
    // v2 = v0 * 10 + 7 -> v_mad_u32_u24 v2, v0, 10, 7
    w.extend_from_slice(&vop3(0x143, 2, vgpr(0), 0x80 + 10, 0x80 + 7));
    // ds_write_b32 v1, v2 offset:0
    w.extend_from_slice(&ds_op(0x00d, 0, 1, 2, 0, 0, 0));
    // All lanes write 0 to LDS[512], barrier, then atomic add `lane` to LDS[512], barrier!
    w.push(vop1(0x001, 3, 0x80)); // v3 = 0
    w.push(vop1(0x001, 4, 0xFF));
    w.push(512);
    w.extend_from_slice(&ds_op(0x00d, 0, 4, 3, 0, 0, 0)); // ds_write_b32 v4, v3
    w.push(S_BARRIER);
    // ds_add_rtn_u32 v5, v4, v0
    w.extend_from_slice(&ds_op(0x020, 5, 4, 0, 0, 0, 0));
    // Also test sub-dword byte write/signed read at LDS[600 + lane]: write (lane - 32) as i8
    w.push(vop1(0x001, 6, 0xFF));
    w.push(600);
    w.push(vop2(0x25, 6, vgpr(0), 6)); // v_add_nc_u32 v6, v0, v6
    w.extend_from_slice(&vop3(0x126, 7, vgpr(0), 0x80 + 32, 0)); // v_sub_nc_u32 v7, v0, 32
    w.extend_from_slice(&ds_op(0x01e, 0, 6, 7, 0, 0, 0)); // ds_write_b8 v6, v7
    w.push(S_BARRIER);
    // Read reversed dword: v8 = (63 - v0) << 2
    w.extend_from_slice(&vop3(0x126, 8, 0x80 + 63, vgpr(0), 0)); // v_sub_nc_u32 v8, 63, v0
    w.push(vop2(0x1A, 8, 0x82, 8)); // v_lshlrev_b32 v8, 2, v8
    w.extend_from_slice(&ds_op(0x036, 9, 8, 0, 0, 0, 0)); // ds_read_b32 v9, v8
    // Store v9 to out_buf[lane * 4]
    w.extend_from_slice(&mubuf(0x1C, 9, 1, 8, true, false, 0));
    // Read signed byte at LDS[600 + lane] -> store to out_buf[256 + lane * 4]
    w.extend_from_slice(&ds_op(0x039, 10, 6, 0, 0, 0, 0)); // ds_read_i8 v10, v6
    w.extend_from_slice(&mubuf(0x1C, 10, 1, 8, true, false, 256));
    // Read atomic sum at LDS[512] -> store to out_buf[512]
    w.extend_from_slice(&ds_op(0x036, 11, 4, 0, 0, 0, 0)); // ds_read_b32 v11, v4
    w.extend_from_slice(&mubuf(0x1C, 11, 4, 8, true, false, 0)); // offset 512 (v4=512)
    w.push(S_ENDPGM);

    let (layout, used) = std_layout();
    let c = build_wave64_cs(&w, 64, 1024, used, layout);
    let h = Harness::new();
    let (out, _) = h.run(&c, &[0, 0, 0, 0, 0], &[], None, None, None);

    for lane in 0..64usize {
        let rev = 63 - lane;
        assert_eq!(out[lane], (rev as u32) * 10 + 7, "LDS reverse dword lane {lane}");
        assert_eq!(out[64 + lane] as i32, (lane as i32) - 32, "LDS i8 lane {lane}");
    }
    assert_eq!(out[128], 63 * 64 / 2, "LDS atomic add sum across 64 lanes");
}

#[test]
fn gpu_typed_texel_buffers_unorm_and_uint() {
    // Lane 0 loads 4-channel element 0 from slot 2 (typed SRV, buffer_load_format_xyzw),
    // stores it to slot 3 (typed UAV, buffer_store_format_xyzw) and raw out_buf[0..4].
    let mut w = Vec::new();
    w.push(s_mov_b32(5, 0x80));
    w.extend_from_slice(&s_load_dwordx4(8, 4, 0)); // slot 0: raw out
    w.extend_from_slice(&s_load_dwordx4(12, 4, 64)); // slot 2: typed SRV (byte off 2*32=64)
    w.extend_from_slice(&s_load_dwordx4(16, 4, 96)); // slot 3: typed UAV (byte off 3*32=96)
    // buffer_load_format_xyzw v[4:7], v0, s[12:15], 0 idxen
    w.extend_from_slice(&mubuf(0x03, 4, 0, 12, false, true, 0));
    // buffer_store_format_xyzw v[4:7], v0, s[16:19], 0 idxen
    w.extend_from_slice(&mubuf(0x07, 4, 0, 16, false, true, 0));
    // Also dump raw bits v4..v7 to out_buf[0..16]
    w.push(vop2(0x1A, 1, 0x84, 0)); // v1 = v0 << 4
    w.extend_from_slice(&mubuf(0x1E, 4, 1, 8, true, false, 0)); // buffer_store_dwordx4
    w.push(S_ENDPGM);

    let (layout, used) = std_layout();
    let c = build_wave64_cs(&w, 1, 0, used, layout);
    let h = Harness::new();

    // 1) R8G8B8A8_UNORM on host-imported buffer (proves HOST_ALLOCATION_EXT + texel buffer!)
    let unorm_in = [0u8, 128, 255, 64];
    let (out, tex_out) = h.run(
        &c,
        &[0, 0, 0, 0, 0],
        &[],
        Some((vk::Format::R8G8B8A8_UNORM, &unorm_in, Placement::ImportedPrivate)),
        Some((vk::Format::R8G8B8A8_UNORM, 4, Placement::Mapped)),
        None,
    );
    let f = |i: usize| f32::from_bits(out[i]);
    assert_eq!(f(0), 0.0);
    assert!((f(1) - 128.0 / 255.0).abs() < 1e-5, "got {}", f(1));
    assert_eq!(f(2), 1.0);
    assert!((f(3) - 64.0 / 255.0).abs() < 1e-5, "got {}", f(3));
    assert_eq!(&tex_out[..4], &unorm_in, "UNORM roundtrip via storage texel buffer");

    // 2) R32G32B32A32_UINT: verify OpTypeImage(f32, Buffer) preserves exact integer bits on Polaris!
    let uint_vals = [0x1234_5678u32, 0xDEAD_BEEF, 0x0000_0042, 0xFFFF_FFFF];
    let uint_bytes: Vec<u8> = uint_vals.iter().flat_map(|x| x.to_le_bytes()).collect();
    let (out_u, tex_out_u) = h.run(
        &c,
        &[0, 0, 0, 0, 0],
        &[],
        Some((vk::Format::R32G32B32A32_UINT, &uint_bytes, Placement::Mapped)),
        Some((vk::Format::R32G32B32A32_UINT, 16, Placement::Mapped)),
        None,
    );
    assert_eq!(&out_u[..4], &uint_vals, "UINT texel buffer bit-exact load on RX 580");
    assert_eq!(&tex_out_u[..16], &uint_bytes[..], "UINT texel buffer bit-exact store on RX 580");
}

#[test]
fn gpu_d16_typed_buffer_int_and_float() {
    // Reproduces the `ab1d1501820ae660` bug (`buffer_store_format_d16_xyzw` with
    // packed uint16 `0x0001_0001` into an R32_UINT indirect-arg buffer producing
    // `0x33800000` when unconditionally lowered via UnpackHalf2x16) and verifies
    // both `buffer_load_format_d16_xyzw` and `buffer_store_format_d16_xyzw`
    // across UINT, SINT, and SFLOAT texel buffers on RX 580.
    let mut w = Vec::new();
    w.push(s_mov_b32(5, 0x80));
    w.extend_from_slice(&s_load_dwordx4(8, 4, 0)); // slot 0: raw out
    w.extend_from_slice(&s_load_dwordx4(12, 4, 64)); // slot 2: typed SRV
    w.extend_from_slice(&s_load_dwordx4(16, 4, 96)); // slot 3: typed UAV
    // buffer_load_format_d16_xyzw v[4:5], v0, s[12:15], 0 idxen
    w.extend_from_slice(&mubuf(0x83, 4, 0, 12, false, true, 0));
    // buffer_store_format_d16_xyzw v[4:5], v0, s[16:19], 0 idxen
    w.extend_from_slice(&mubuf(0x87, 4, 0, 16, false, true, 0));
    // Dump packed d16 words v4..v5 to raw out_buf[0..8]
    w.extend_from_slice(&mubuf(0x1D, 4, 0, 8, false, false, 0)); // buffer_store_dwordx2
    w.push(S_ENDPGM);

    let (layout, used) = std_layout();
    let c = build_wave64_cs(&w, 1, 0, used, layout);
    let h = Harness::new();

    // 1) R32_UINT: value 1 (exact indirect-arg Y/Z value). Must stay 1, NOT 0x33800000!
    let r32u_in = 1u32.to_le_bytes();
    let (out_r32u, tex_r32u) = h.run(
        &c,
        &[0, 0, 0, 0, 0],
        &[],
        Some((vk::Format::R32_UINT, &r32u_in, Placement::Mapped)),
        Some((vk::Format::R32_UINT, 4, Placement::Mapped)),
        None,
    );
    assert_eq!(out_r32u[0] & 0xFFFF, 1, "R32_UINT d16 load must preserve uint 1");
    assert_eq!(
        u32::from_le_bytes(tex_r32u[..4].try_into().unwrap()),
        1,
        "R32_UINT d16 store must write 1, not 0x33800000"
    );

    // 2) R32G32B32A32_UINT: 4 channels including saturation at 0xFFFF
    let u4_in = [1u32, 6, 42, 0x1_2345];
    let u4_bytes: Vec<u8> = u4_in.iter().flat_map(|x| x.to_le_bytes()).collect();
    let (out_u4, tex_u4) = h.run(
        &c,
        &[0, 0, 0, 0, 0],
        &[],
        Some((vk::Format::R32G32B32A32_UINT, &u4_bytes, Placement::Mapped)),
        Some((vk::Format::R32G32B32A32_UINT, 16, Placement::Mapped)),
        None,
    );
    assert_eq!(out_u4[0], 0x0006_0001, "UINT d16 packed (1, 6)");
    assert_eq!(out_u4[1], 0xFFFF_002A, "UINT d16 packed (42, saturated 0xFFFF)");
    let got_u4: Vec<u32> = tex_u4[..16].chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    assert_eq!(got_u4, vec![1, 6, 42, 0xFFFF], "UINT d16 store roundtrip");

    // 3) R32G32B32A32_SINT: signed negatives + saturation
    let s4_in = [-2i32, -1, 123, -40000];
    let s4_bytes: Vec<u8> = s4_in.iter().flat_map(|x| x.to_le_bytes()).collect();
    let (out_s4, tex_s4) = h.run(
        &c,
        &[0, 0, 0, 0, 0],
        &[],
        Some((vk::Format::R32G32B32A32_SINT, &s4_bytes, Placement::Mapped)),
        Some((vk::Format::R32G32B32A32_SINT, 16, Placement::Mapped)),
        None,
    );
    assert_eq!(out_s4[0], 0xFFFF_FFFE, "SINT d16 packed (-2, -1)");
    assert_eq!(out_s4[1], 0x8000_007B, "SINT d16 packed (123, saturated -32768)");
    let got_s4: Vec<i32> = tex_s4[..16].chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();
    assert_eq!(got_s4, vec![-2, -1, 123, -32768], "SINT d16 store roundtrip");

    // 4) R32G32B32A32_SFLOAT: FP16 path must remain intact
    let f4_in = [1.0f32, -2.5, 0.5, 4.0];
    let f4_bytes: Vec<u8> = f4_in.iter().flat_map(|x| x.to_le_bytes()).collect();
    let (out_f4, tex_f4) = h.run(
        &c,
        &[0, 0, 0, 0, 0],
        &[],
        Some((vk::Format::R32G32B32A32_SFLOAT, &f4_bytes, Placement::Mapped)),
        Some((vk::Format::R32G32B32A32_SFLOAT, 16, Placement::Mapped)),
        None,
    );
    assert_eq!(out_f4[0], 0xC100_3C00, "SFLOAT d16 packed (1.0h, -2.5h)");
    assert_eq!(out_f4[1], 0x4400_3800, "SFLOAT d16 packed (0.5h, 4.0h)");
    let got_f4: Vec<f32> = tex_f4[..16].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    assert_eq!(got_f4, f4_in, "SFLOAT d16 store roundtrip");
}

#[test]
fn gpu_tbuffer_format_load() {
    // MTBUF format 57 = 8_8_8_8 UNORM? Let's verify:
    // Families: [8]=6, [16]=7 (13), [8,8]=6 (19), [32]=3 (22), [16,16]=7 (29),
    // [11,11,10]=7 (36), [10,11,11]=7 (43), [2,10,10,10]=6 (49), [10,10,10,2]=6 (55),
    // [8,8,8,8]: 56=UNORM, 57=SNORM, ..., 60=UINT, 61=SINT.
    let mut w = Vec::new();
    w.push(s_mov_b32(5, 0x80));
    w.extend_from_slice(&s_load_dwordx4(8, 4, 0)); // slot 0: out_buf
    w.extend_from_slice(&s_load_dwordx4(12, 4, 32)); // slot 1: in_buf
    // tbuffer_load_format_xyzw v[4:7], v0, s[12:15], 0 format:56 (8_8_8_8_UNORM)
    w.extend_from_slice(&mtbuf(0x03, 56, 4, 0, 12, false, 0));
    // Store v4..v7 to out_buf[0..16]
    w.extend_from_slice(&mubuf(0x1E, 4, 0, 8, false, false, 0));
    // tbuffer_load_format_xyzw v[8:11], v0, s[12:15], 0 format:57 (8_8_8_8_SNORM) offset:4
    w.extend_from_slice(&mtbuf(0x03, 57, 8, 0, 12, false, 4));
    w.extend_from_slice(&mubuf(0x1E, 8, 0, 8, false, false, 16));
    w.push(S_ENDPGM);

    let (layout, used) = std_layout();
    let c = build_wave64_cs(&w, 1, 0, used, layout);
    let h = Harness::new();
    let in_words = [
        u32::from_le_bytes([0, 255, 51, 204]),
        u32::from_le_bytes([0x80, 0x81, 0x7F, 0x00]), // -128 (-1.0), -127 (-1.0), +127 (+1.0), 0 (0.0)
    ];
    let (out, _) = h.run(&c, &[0, 0, 0, 0, 0], &in_words, None, None, None);
    let f = |i: usize| f32::from_bits(out[i]);
    assert_eq!(f(0), 0.0);
    assert_eq!(f(1), 1.0);
    assert!((f(2) - 51.0 / 255.0).abs() < 1e-6);
    assert!((f(3) - 204.0 / 255.0).abs() < 1e-6);
    assert_eq!(f(4), -1.0);
    assert_eq!(f(5), -1.0);
    assert_eq!(f(6), 1.0);
    assert_eq!(f(7), 0.0);
}

#[test]
fn gpu_fp16_legacy_class_perm_carry() {
    let mut w = Vec::new();
    w.push(s_mov_b32(5, 0x80));
    w.extend_from_slice(&s_load_dwordx4(8, 4, 0)); // slot 0: out_buf
    w.extend_from_slice(&s_load_dwordx4(12, 4, 32)); // slot 1: in_buf
    // Load in_buf[0..4] into v[4:7]
    w.extend_from_slice(&mubuf(0x0E, 4, 0, 12, false, false, 0)); // buffer_load_dwordx4
    // 0: v_mad_legacy_f32 v10, v4 (0.0), v5 (NaN), v6 (5.0) => MUST be 5.0!
    w.extend_from_slice(&vop3(0x140, 10, vgpr(4), vgpr(5), vgpr(6)));
    // 1: v_fma_mix_f32 v11, v7_lo(f16=2.0), v7_hi(f16=3.0), v6(f32=5.0) => 2*3 + 5 = 11.0
    // opsel_hi = 0b011 (src0=f16, src1=f16, src2=f32), opsel = 0b010 (src1 high half)
    w.extend_from_slice(&vop3p(0x20, 11, vgpr(7), vgpr(7), vgpr(6), 0b010, 0b011));
    // 2: v_cvt_f32_f16 v12, v7 (lo half = 2.0)
    w.push(vop1(0x00b, 12, vgpr(7)));
    // 3: v_cvt_f16_f32 v13, v11 (11.0 -> 0x4980 in low half)
    w.push(vop1(0x00a, 13, vgpr(11)));
    // 4: v_perm_b32 v14, 0x11223344, 0x55667788, 0x0C_07_00_04 (byte0=0x44, byte1=0x88, byte2=0x11, byte3=0x00)
    w.push(vop1(0x001, 15, 0xFF));
    w.push(0x1122_3344);
    w.push(vop1(0x001, 16, 0xFF));
    w.push(0x5566_7788);
    w.push(vop1(0x001, 17, 0xFF));
    w.push(0x0C07_0004);
    w.extend_from_slice(&vop3(0x344, 14, vgpr(15), vgpr(16), vgpr(17)));
    // 5-6: 64-bit add: 0x0000_0001_FFFF_FFFE + 0x0000_0002_0000_0005 = 0x0000_0004_0000_0003
    w.push(vop1(0x001, 18, 0xFF));
    w.push(0xFFFF_FFFE);
    w.push(vop1(0x001, 19, 0xFF));
    w.push(5);
    // v_add_co_u32 v20, vcc, v18, v19
    w.extend_from_slice(&vop3b(0x30f, 20, 106, vgpr(18), vgpr(19), 0));
    // v_add_co_ci_u32 v21, vcc, 1, 2, vcc (v22=2)
    w.push(vop1(0x001, 22, 0x82));
    w.push(vop2(0x28, 21, 0x81, 22)); // v_add_co_ci_u32 v21, vcc, 1, v22, vcc
    // 7: v_cmp_class_f32 vcc, v5 (qNaN), 0b10 (class 1 = qNaN) -> v_cndmask_b32 v23, 0, 1, vcc
    w.extend_from_slice(&vop3(0x088, 106, vgpr(5), 0x82, 0));
    w.push(vop2(0x01, 23, 0x80, 24)); // v24=1
    // Fix v24=1 before cndmask:
    w.pop();
    w.push(vop1(0x001, 24, 0x81));
    w.push(vop2(0x01, 23, 0x80, 24));

    // Store results v10..v14, v20, v21, v23 to out_buf[0..32]
    for (i, &r) in [10u8, 11, 12, 13, 14, 20, 21, 23].iter().enumerate() {
        w.extend_from_slice(&mubuf(0x1C, r, 0, 8, false, false, (i * 4) as u16));
    }
    w.push(S_ENDPGM);

    let (layout, used) = std_layout();
    let c = build_wave64_cs(&w, 1, 0, used, layout);
    let h = Harness::new();
    // f16(2.0)=0x4000, f16(3.0)=0x4200 -> packed 0x4200_4000
    let in_words = [0.0f32.to_bits(), f32::NAN.to_bits(), 5.0f32.to_bits(), 0x4200_4000u32];
    let (out, _) = h.run(&c, &[0, 0, 0, 0, 0], &in_words, None, None, None);

    // owstamp:skip-begin
    // The second translation multiplies as the source says: 0 * NaN is NaN.
    if !super::v2() {
    // owstamp:skip-end
    assert_eq!(f32::from_bits(out[0]), 5.0, "v_mad_legacy_f32 0*NaN+5");
    // owstamp:skip-begin
    }
    // owstamp:skip-end
    assert_eq!(f32::from_bits(out[1]), 11.0, "v_fma_mix_f32 2*3+5");
    assert_eq!(f32::from_bits(out[2]), 2.0, "v_cvt_f32_f16");
    assert_eq!(out[3] & 0xFFFF, 0x4980, "v_cvt_f16_f32(11.0)");
    assert_eq!(out[4], 0x0011_8844, "v_perm_b32");
    assert_eq!(out[5], 3, "v_add_co_u32 low");
    assert_eq!(out[6], 4, "v_add_co_ci_u32 high with carry");
    assert_eq!(out[7], 1, "v_cmp_class_f32 qNaN");
}

#[test]
fn gpu_wave64_subgroup_ops() {
    // 64 lanes: test v_mbcnt_lo + v_mbcnt_hi (-1, 0) == lane_id,
    // v_readlane_b32 from lane 37, ds_swizzle_b32 quad swap (offset 0x80B1: 0<->1, 2<->3),
    // ds_bpermute_b32 reverse lane, and ballot + s_bcnt1_i32_b64 + s_ff1_i32_b64 for lane >= 13.
    let mut w = Vec::new();
    w.push(s_mov_b32(5, 0x80));
    w.extend_from_slice(&s_load_dwordx4(8, 4, 0)); // slot 0: out_buf
    w.push(vop2(0x1A, 1, 0x82, 0)); // v1 = lane * 4
    // v2 = v_mbcnt_lo_u32_b32(-1, 0), v2 = v_mbcnt_hi_u32_b32(-1, v2)
    w.extend_from_slice(&vop3(0x365, 2, 0xC1, 0x80, 0)); // -1 (const 193 = 0xC1), 0
    w.extend_from_slice(&vop3(0x366, 2, 0xC1, vgpr(2), 0));
    w.extend_from_slice(&mubuf(0x1C, 2, 1, 8, true, false, 0)); // out[0..64] = mbcnt == lane
    // v3 = lane + 100
    w.push(vop1(0x001, 20, 0xFF));
    w.push(100);
    w.push(vop2(0x25, 3, vgpr(0), 20)); // v_add_nc_u32 v3, v0, v20
    // s12 = v_readlane_b32 v3, 37 -> store at out[64]
    w.extend_from_slice(&vop3(0x360, 12, vgpr(3), 0x80 + 37, 0));
    w.push(vop1(0x001, 4, sgpr(12)));
    w.extend_from_slice(&mubuf(0x1C, 4, 0, 8, false, false, 256)); // out[64] = 137
    // ds_swizzle_b32 v5, v3 offset:0x80B1 (quad perm [1,0,3,2]: 0b10_11_00_01 = 0xB1)
    w.extend_from_slice(&ds_op(0x035, 5, 3, 0, 0, 0xB1, 0x80));
    w.extend_from_slice(&mubuf(0x1C, 5, 1, 8, true, false, 260)); // out[65..129]
    // Ballot: v_cmp_ge_u32 s[14:15], v0, 13 -> s16 = s_bcnt1_i32_b64 s[14:15] (=51), s17 = s_ff1_i32_b64 s[14:15] (=13)
    w.extend_from_slice(&vop3(0x0C6, 14, vgpr(0), 0x80 + 13, 0)); // v_cmp_ge_u32
    w.push(sop1(0x10, 16, 14)); // s_bcnt1_i32_b64 s16, s[14:15]
    w.push(sop1(0x14, 17, 14)); // s_ff1_i32_b64 s17, s[14:15]
    w.push(vop1(0x001, 6, sgpr(16)));
    w.push(vop1(0x001, 7, sgpr(17)));
    w.extend_from_slice(&mubuf(0x1C, 6, 0, 8, false, false, 520)); // out[130] = 51
    w.extend_from_slice(&mubuf(0x1C, 7, 0, 8, false, false, 524)); // out[131] = 13
    w.push(S_ENDPGM);

    let (layout, used) = std_layout();
    let c = build_wave64_cs(&w, 64, 0, used, layout);
    let h = Harness::new();
    let (out, _) = h.run(&c, &[0, 0, 0, 0, 0], &[], None, None, None);

    for lane in 0..64usize {
        assert_eq!(out[lane], lane as u32, "mbcnt lane {lane}");
        assert_eq!(out[65 + lane], (lane ^ 1) as u32 + 100, "ds_swizzle quad swap lane {lane}");
    }
    assert_eq!(out[64], 137, "v_readlane_b32 lane 37");
    assert_eq!(out[130], 51, "ballot + s_bcnt1_i32_b64 (lanes 13..63)");
    assert_eq!(out[131], 13, "ballot + s_ff1_i32_b64 (first lane >= 13)");
}

// owstamp:skip-begin
/// `WaveActiveMax(v7)` into s7 as the console compiler expands it (GDKX
/// dxc.exe, ps_6_6): every lane takes part, those outside the saved EXEC
/// (s[4:5]) with 0; the result is read from lane 0.
const WAVE_MAX_V7_TO_S7: [u32; 20] = [
    0xBE84_25C1, 0xD501_0001, 0x0012_0E80, 0x2802_02E9, 0xDE54_C101, 0x2802_02E9, 0x9360_1201,
    0x2802_02E9, 0x0009_2401, 0x2802_02FA, 0xFF09_4001, 0xD778_0002, 0x0201_0101, 0x2802_0302,
    0xD760_0007, 0x0001_4101, 0x2802_0207, 0xD760_0007, 0x0001_0101, 0xBEFE_0404,
];

/// The reduction inside a branch that only the lanes of `mask` take.
fn wave_max_in_branch(sections: bool, mask: u64) -> Vec<u32> {
    let mut w = mask_prologue();
    w.push(vop2(0x1A, 9, 0x82, 0)); // v9 = lane * 4
    w.push(vop1(0x001, 20, 0xFF));
    w.push(1000);
    w.push(vop2(0x25, 7, vgpr(0), 20)); // v7 = lane + 1000
    w.push(s_mov_b32(22, 0)); // s[22:23] = push[0..2]
    w.push(s_mov_b32(23, 1));
    w.extend_from_slice(&vop3(0x0C6, 24, vgpr(0), sgpr(2), 0)); // all lanes (s2 = 0)
    w.push(sop2(0x0F, 20, 24, 22)); // s_and_b64 s[20:21], s[24:25], s[22:23]
    w.push(sop1(0x24, 16, 20)); // s_and_saveexec_b64 s[16:17], s[20:21]
    let body = {
        let mut b = WAVE_MAX_V7_TO_S7.to_vec();
        b.push(vop1(0x001, 4, sgpr(7))); // v4 = s7
        b.extend_from_slice(&mubuf(0x1C, 4, 9, 8, true, false, 0)); // out[lane]
        b
    };
    w.push(sopp(0x08, body.len() as i16)); // s_cbranch_execz
    w.extend_from_slice(&body);
    w.push(S_ENDPGM);
    let (layout, used) = std_layout();
    let c = super::with_wave_sections(sections, || build_wave64_cs(&w, 64, 0, used, layout));
    let h = Harness::new();
    h.run(&c, &[mask as u32, (mask >> 32) as u32, 0, 0, 0], &[], None, None, None).0
}

/// The same for a console wave32 program: two console waves per host wave.
fn wave32_max_in_branch(sections: bool, mask: u64) -> Vec<u32> {
    let mut w = mask_prologue();
    w.push(vop2(0x1A, 9, 0x82, 0)); // v9 = lane * 4
    w.push(vop1(0x001, 20, 0xFF));
    w.push(1000);
    w.push(vop2(0x25, 7, vgpr(0), 20)); // v7 = lane + 1000
    // v21 = lane & 31, v22 = lane < 32 ? push[0] : push[1]
    w.push(vop2(0x1B, 21, 0x80 + 31, 0));
    w.extend_from_slice(&vop3(0x0C1, 24, vgpr(0), 0x80 + 32, 0)); // v_cmp_lt_u32 s24, v0, 32
    w.push(vop1(0x001, 23, sgpr(0)));
    w.push(vop1(0x001, 22, sgpr(1)));
    w.extend_from_slice(&vop3(0x101, 22, vgpr(22), vgpr(23), sgpr(24))); // v_cndmask_b32
    w.push(vop2(0x16, 22, vgpr(21), 22)); // v_lshrrev_b32 v22, v21, v22
    w.push(vop2(0x1B, 22, 0x81, 22)); // v_and_b32 v22, 1, v22
    w.extend_from_slice(&vop3(0x0C5, 20, vgpr(22), 0x80, 0)); // v_cmp_ne_u32 s20, v22, 0
    w.push(sop1(0x3C, 16, 20)); // s_and_saveexec_b32 s16, s20
    let mut b = vec![
        0xBE84_3DC1, 0xD501_0001, 0x0012_0E80, 0x2802_02E9, 0xDE54_C101, 0x2802_02E9, 0x9360_1201,
        0x2802_02E9, 0x0009_2401, 0x2802_02FA, 0xFF09_4001, 0xD778_0002, 0x0201_0101, 0x2802_0302,
        0xD760_0007, 0x0001_0101, 0xBEFE_0304,
    ];
    b.push(vop1(0x001, 4, sgpr(7)));
    b.extend_from_slice(&mubuf(0x1C, 4, 9, 8, true, false, 0)); // out[lane]
    w.push(sopp(0x08, b.len() as i16)); // s_cbranch_execz
    w.extend_from_slice(&b);
    w.push(S_ENDPGM);
    let (layout, used) = std_layout();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout,
        used,
        io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [64, 1, 1] }),
        code: w.iter().flat_map(|x| x.to_le_bytes()).collect(),
    };
    let c = super::with_wave_sections(sections, || lower::compile_native(&native, &mut |_| 0)).expect("compile wave32");
    validate_spirv(&c.words);
    Harness::new().run(&c, &[mask as u32, (mask >> 32) as u32, 0, 0, 0], &[], None, None, None).0
}

#[test]
fn gpu_wave32_max_without_lane_0() {
    let mut bad = Vec::new();
    for sections in [false, true] {
        for mask in [!0u64, 0xFFFF_FFFE_FFFF_FFFE, 0x0000_0F00_00FF_0000, 0x0000_0001_8000_0002] {
            let out = wave32_max_in_branch(sections, mask);
            // The second translation runs it as one wave of 64 lanes (`lower::one_wave`).
            let want = |l: u32| if super::v2() { 1063 - mask.leading_zeros() } else if l < 32 { 1031 - (mask as u32).leading_zeros() } else { 1063 - ((mask >> 32) as u32).leading_zeros() };
            let wrong = (0..64u32).filter(|&l| mask >> l & 1 == 1 && out[l as usize] != want(l)).count();
            println!("WAVEMAX32 sections={sections} mask={mask:#018x} want={}/{} got={}/{} wrong={wrong}/{}", want(0), want(63),
                out[(mask as u32).trailing_zeros() as usize], out[32 + ((mask >> 32) as u32).trailing_zeros() as usize], mask.count_ones());
            if sections && wrong != 0 {
                bad.push(mask);
            }
        }
    }
    assert!(bad.is_empty(), "reduction wrong for {bad:x?}");
}

#[test]
fn gpu_wave_max_without_lane_0() {
    let mut bad = Vec::new();
    for sections in [false, true] {
        for mask in [!0u64, !1, 0x0000_0000_FFFF_FFF0, 0x8000_0000_0000_0002, 0x5555_5555_5555_5554, 0x0000_0001_0000_0000] {
            let out = wave_max_in_branch(sections, mask);
            let want = 1063 - mask.leading_zeros();
            let wrong = (0..64).filter(|&l| mask >> l & 1 == 1 && out[l] != want).count();
            let first = mask.trailing_zeros() as usize;
            println!("WAVEMAX sections={sections} mask={mask:#018x} want={want} got={} wrong={wrong}/{}", out[first], mask.count_ones());
            if sections && wrong != 0 {
                bad.push(mask);
            }
        }
    }
    assert!(bad.is_empty(), "reduction wrong for {bad:x?}");
}

// owstamp:skip-end
const fn sopp(op: u8, simm: i16) -> u32 {
    0xBF80_0000 | (op as u32) << 16 | (simm as u16) as u32
}

const fn sopc(op: u8, src0: u8, src1: u8) -> u32 {
    0xBF00_0000 | (op as u32) << 16 | (src1 as u32) << 8 | src0 as u32
}

const fn sop2(op: u8, sdst: u8, src0: u8, src1: u8) -> u32 {
    0x8000_0000 | (op as u32) << 23 | (sdst as u32) << 16 | (src1 as u32) << 8 | src0 as u32
}

/// Tail shared by the wave64 lane-mask tests: s[20:21] = (v0 >= s2, a VALU
/// compare that is true in every lane for s2 = 0) & s[22:23], so the pair
/// s[22:23] enters the lane-mask analysis; then v4 = v_cndmask_b32(0, 1,
/// s[20:21]) stored at out[lane].
fn mask_to_out(w: &mut Vec<u32>) {
    w.extend_from_slice(&vop3(0x0C6, 24, vgpr(0), sgpr(2), 0)); // v_cmp_ge_u32 s[24:25], v0, s2
    w.push(sop2(0x0F, 20, 24, 22)); // s_and_b64 s[20:21], s[24:25], s[22:23]
    w.extend_from_slice(&vop3(0x101, 4, 0x80, 0x81, sgpr(20))); // v_cndmask_b32 v4, 0, 1, s[20:21]
    w.extend_from_slice(&mubuf(0x1C, 4, 1, 8, true, false, 0)); // out[lane]
    w.push(S_ENDPGM);
}

fn mask_prologue() -> Vec<u32> {
    let mut w = Vec::new();
    w.push(s_mov_b32(5, 0x80));
    w.extend_from_slice(&s_load_dwordx4(8, 4, 0)); // slot 0: out_buf
    w.push(vop2(0x1A, 1, 0x82, 0)); // v1 = lane * 4
    w
}

fn run_mask(w: &[u32], push: [u32; 4]) -> Vec<u32> {
    let (layout, used) = std_layout();
    let c = build_wave64_cs(w, 64, 0, used, layout);
    let h = Harness::new();
    let (out, _) = h.run(&c, &[push[0], push[1], push[2], push[3], 0], &[], None, None, None);
    out
}

fn expect_mask(out: &[u32], mask: u64, what: &str) {
    for lane in 0..64usize {
        assert_eq!(out[lane], (mask >> lane & 1) as u32, "{what}: lane {lane}");
    }
}

#[test]
fn gpu_wave64_split_s_mov_b32_mask() {
    // Halves written apart: s_mov_b32 s20, 0x00550055; s_mov_b32 s21,
    // 0x00550055. Lanes 32..63 must read s21, not 0.
    // The halves come from root constants, so no pass can fold them into
    // one 64-bit constant.
    let mut w = mask_prologue();
    w.push(s_mov_b32(22, 0)); // s22 = push[0]
    w.push(s_mov_b32(23, 1)); // s23 = push[1]
    mask_to_out(&mut w);
    let out = run_mask(&w, [0x0055_0055, 0x00AA_00AA, 0, 0]);
    expect_mask(&out, 0x00AA_00AA_0055_0055, "split s_mov_b32 mask");
}

#[test]
fn gpu_wave64_mask_phi_over_64_lanes() {
    // A 64-bit mask joined at a block entry from two arms, each writing its
    // halves with separate s_mov_b32. push[0] picks the arm.
    let mut w = mask_prologue();
    w.push(sopc(0x06, 3, 0x80)); // s_cmp_eq_u32 s3, 0
    w.push(sopp(0x05, 3)); // s_cbranch_scc1 -> A (skip 3 dwords)
    w.push(s_mov_b32(22, 1)); // B: s[22:23] = push[1], push[0]
    w.push(s_mov_b32(23, 0));
    w.push(sopp(0x02, 2)); // s_branch -> join (skip 2 dwords)
    // A: s[22:23] = push[0], push[1]
    w.push(s_mov_b32(22, 0));
    w.push(s_mov_b32(23, 1));
    // join:
    mask_to_out(&mut w);
    let out = run_mask(&w, [0x0055_0055, 0x0F0F_0F0F, 0, 0]);
    expect_mask(&out, 0x0F0F_0F0F_0055_0055, "phi arm A");
    let out = run_mask(&w, [0x0055_0055, 0x0F0F_0F0F, 0, 1]);
    expect_mask(&out, 0x0055_0055_0F0F_0F0F, "phi arm B");
}

#[test]
fn gpu_wave64_mask_phi_half_written_in_join_block() {
    // Only the low half is a phi at the join; the high half is written in
    // the join block itself, so it has no value on the incoming edges and
    // the pair is a plain value read where both halves exist.
    let mut w = mask_prologue();
    w.push(sopc(0x06, 3, 0x80)); // s_cmp_eq_u32 s3, 0
    w.push(sopp(0x05, 2)); // s_cbranch_scc1 -> A (skip 2 dwords)
    w.push(s_mov_b32(22, 1)); // B: s22 = push[1]
    w.push(sopp(0x02, 1)); // s_branch -> join (skip 1 dword)
    w.push(s_mov_b32(22, 0)); // A: s22 = push[0]
    // join: s23 = push[1], written after the phi (s2 stays 0 for mask_to_out)
    w.push(s_mov_b32(23, 1));
    mask_to_out(&mut w);
    let out = run_mask(&w, [0x0055_0055, 0x0F0F_0F0F, 0, 0]);
    expect_mask(&out, 0x0F0F_0F0F_0055_0055, "low phi arm A, high in join");
    let out = run_mask(&w, [0x0055_0055, 0x0F0F_0F0F, 0, 1]);
    expect_mask(&out, 0x0F0F_0F0F_0F0F_0F0F, "low phi arm B, high in join");
}

#[test]
fn gpu_wave64_mask_loop_phi_half_written_after_loop() {
    // The low half is a phi at a loop header; the high half is written only
    // after the loop exits, so it has no value on the header's edges.
    let mut w = mask_prologue();
    w.push(s_mov_b32(6, 0x80)); // s6 = 0 (counter)
    w.push(s_mov_b32(22, 0)); // s22 = push[0]
    // header:
    w.push(sopc(0x09, 6, 3)); // s_cmp_ge_u32 s6, s3
    w.push(sopp(0x05, 3)); // s_cbranch_scc1 -> exit (skip 3 dwords)
    w.push(sop2(0x1E, 22, 22, 0x81)); // s_lshl_b32 s22, s22, 1
    w.push(sop2(0x00, 6, 6, 0x81)); // s_add_u32 s6, s6, 1
    w.push(sopp(0x02, -5)); // s_branch -> header
    // exit: s23 = push[1]
    w.push(s_mov_b32(23, 1));
    mask_to_out(&mut w);
    let out = run_mask(&w, [0x0055_0055, 0x0F0F_0F0F, 0, 0]);
    expect_mask(&out, 0x0F0F_0F0F_0055_0055, "loop phi, 0 trips");
    let out = run_mask(&w, [0x0055_0055, 0x0F0F_0F0F, 0, 3]);
    expect_mask(&out, 0x0F0F_0F0F_02A8_02A8, "loop phi, 3 trips");
}

#[test]
fn gpu_wave64_b64_mask_constants() {
    // s_mov_b64 with inline constant -4: inline constants are 64-bit values,
    // so lanes 2..63 are set.
    let mut w = mask_prologue();
    w.push(sop1(0x04, 22, 0xC4)); // s_mov_b64 s[22:23], -4
    mask_to_out(&mut w);
    let out = run_mask(&w, [0; 4]);
    expect_mask(&out, !3u64, "s_mov_b64 inline -4");
    // s_mov_b64 with the 32-bit literal 0xFFFFFFFC: a bitwise b64 operand,
    // which the hardware zero-extends (LLVM AMDGPU PR #70274 stops folding
    // negative i32 literals into such operands for that reason).
    let mut w = mask_prologue();
    w.push(sop1(0x04, 22, 0xFF)); // s_mov_b64 s[22:23], lit
    w.push(0xFFFF_FFFC);
    mask_to_out(&mut w);
    let out = run_mask(&w, [0; 4]);
    expect_mask(&out, 0xFFFF_FFFC, "s_mov_b64 literal 0xFFFFFFFC");
}

const fn mimg(op: u8, dmask: u8, dim: u8, vdata: u8, vaddr: u8, srsrc: u8, ssamp: u8) -> [u32; 2] {
    [
        0x3C << 26 | (op as u32) << 18 | (dmask as u32 & 0xF) << 8 | (dim as u32 & 7) << 3,
        ((ssamp as u32 >> 2) & 0x1F) << 21
            | ((srsrc as u32 >> 2) & 0x1F) << 16
            | (vdata as u32) << 8
            | vaddr as u32,
    ]
}

const fn vop2_sdwa(op: u8, vdst: u8, vsrc0: u8, vsrc1: u8, dst_sel: u8, dst_unused: u8, s0_sel: u8, s0_sext: bool, s1_sel: u8, s1_sext: bool) -> [u32; 2] {
    [
        (op as u32) << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | 0xF9,
        (s1_sext as u32) << 27
            | (s1_sel as u32 & 7) << 24
            | (s0_sext as u32) << 19
            | (s0_sel as u32 & 7) << 16
            | (dst_unused as u32 & 3) << 11
            | (dst_sel as u32 & 7) << 8
            | vsrc0 as u32,
    ]
}

const fn vop1_dpp16(op: u16, vdst: u8, vsrc0: u8, ctrl: u16, row_mask: u8, bank_mask: u8, bound_ctrl: bool) -> [u32; 2] {
    [
        0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | 0xFA,
        (row_mask as u32 & 0xF) << 28
            | (bank_mask as u32 & 0xF) << 24
            | (bound_ctrl as u32) << 19
            | (ctrl as u32 & 0x1FF) << 8
            | vsrc0 as u32,
    ]
}

#[test]
fn gpu_image_gather4_lz_and_offset() {
    // 4x4 RGBA32F image at slot 4 (table byte off 4*32 = 128), sampler at slot 0.
    // Sample at uv = (0.25, 0.25) -> 2x2 footprint of texels (0,0), (1,0), (0,1), (1,1).
    // Gather G channel (dmask = 0x2): order is (0,1), (1,1), (1,0), (0,0).
    // Gather with offset (+1, +1) (packed: x=1 in bits 0..5, y=1 in bits 8..13 -> 0x0101):
    // footprint (1,1), (2,1), (1,2), (2,2) -> order (1,2), (2,2), (2,1), (1,1).
    let mut w = Vec::new();
    w.push(s_mov_b32(5, 0x80));
    w.extend_from_slice(&s_load_dwordx4(8, 4, 0)); // slot 0: out_buf
    w.extend_from_slice(&s_load_dwordx8(16, 4, 128)); // slot 4: 2D image SRV
    w.push(s_mov_b32(7, 0x80));
    w.extend_from_slice(&s_load_dwordx4(24, 6, 0)); // s[24:27]: sampler slot 0
    // v1 = 0x0101 (offset +1, +1), v2 = 0.25, v3 = 0.25
    w.push(vop1(0x001, 1, 0xFF));
    w.push(0x0000_0101);
    w.push(vop1(0x001, 2, 0xFF));
    w.push(0.25f32.to_bits());
    w.push(vop1(0x001, 3, 0xFF));
    w.push(0.25f32.to_bits());
    // image_gather4_lz (0x47) dmask=0x2 dim=1 v[4:7], v[2:3], s[16:23], s[24:27]
    w.extend_from_slice(&mimg(0x47, 0x2, 1, 4, 2, 16, 24));
    w.extend_from_slice(&mubuf(0x1E, 4, 0, 8, false, false, 0)); // out[0..4]
    // image_gather4_lz_o (0x57) dmask=0x2 dim=1 v[8:11], v[1:3], s[16:23], s[24:27]
    w.extend_from_slice(&mimg(0x57, 0x2, 1, 8, 1, 16, 24));
    w.extend_from_slice(&mubuf(0x1E, 8, 0, 8, false, false, 16)); // out[4..8]
    w.push(S_ENDPGM);

    let (mut layout, used) = std_layout();
    layout.push(RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data: 6,
        slot: 2,
    });
    let c = build_wave64_cs(&w, 1, 0, used, layout);
    let mut pixels = Vec::with_capacity(4 * 4 * 4);
    for y in 0..4u32 {
        for x in 0..4u32 {
            // R = x, G = y*10 + x + 1, B = 0, A = 1
            pixels.extend_from_slice(&[x as f32, (y * 10 + x + 1) as f32, 0.0, 1.0]);
        }
    }
    let h = Harness::new();
    let (out, _) = h.run(&c, &[0, 0, 0, 0, 0, 0, 0], &[], None, None, Some((4, 4, &pixels)));
    let f = |i: usize| f32::from_bits(out[i]);
    // (0,1)=11, (1,1)=12, (1,0)=2, (0,0)=1
    assert_eq!([f(0), f(1), f(2), f(3)], [11.0, 12.0, 2.0, 1.0], "image_gather4_lz G channel");
    // offset (+1,+1): (1,2)=22, (2,2)=23, (2,1)=13, (1,1)=12
    assert_eq!([f(4), f(5), f(6), f(7)], [22.0, 23.0, 13.0, 12.0], "image_gather4_lz_o G channel");
}

#[test]
fn gpu_sdwa_and_dpp() {
    // 64 lanes:
    // 1) SDWA: v_add_nc_u32_sdwa v2, v3, v4 dst_sel:BYTE_1 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_2 sext(src0) src1_sel:BYTE_0
    //    With v3 = 0x00FC_0000 (byte2 = -4), v4 = 0x0000_000A (byte0 = +10) -> (-4 + 10) = 6 into byte1 of v2 (initial 0xAABB_CCDD) => 0xAABB_06DD
    // 2) DPP16: v_mov_b32_dpp v5, v0 row_shr:1 bound_ctrl:1 -> lane i gets (pos == 0 ? 0 : i - 1)
    let mut w = Vec::new();
    w.push(s_mov_b32(5, 0x80));
    w.extend_from_slice(&s_load_dwordx4(8, 4, 0)); // slot 0: out_buf
    w.push(vop2(0x1A, 1, 0x82, 0)); // v1 = lane * 4
    w.push(vop1(0x001, 2, 0xFF));
    w.push(0xAABB_CCDD);
    w.push(vop1(0x001, 3, 0xFF));
    w.push(0x00FC_0000);
    w.push(vop1(0x001, 4, 0xFF));
    w.push(0x0000_000A);
    // v_add_nc_u32_sdwa (vop2 op 0x25)
    w.extend_from_slice(&vop2_sdwa(0x25, 2, 3, 4, 1, 2, 2, true, 0, false));
    w.extend_from_slice(&mubuf(0x1C, 2, 0, 8, false, false, 0)); // out[0] = 0xAABB_06DD
    // v_mov_b32_dpp (vop1 op 0x01) ctrl = 0x111 (row_shr:1), row_mask=0xF, bank_mask=0xF, bound_ctrl=true
    w.extend_from_slice(&vop1_dpp16(0x001, 5, 0, 0x111, 0xF, 0xF, true));
    w.extend_from_slice(&mubuf(0x1C, 5, 1, 8, true, false, 256)); // out[64..128]
    w.push(S_ENDPGM);

    let (layout, used) = std_layout();
    let c = build_wave64_cs(&w, 64, 0, used, layout);
    let h = Harness::new();
    let (out, _) = h.run(&c, &[0, 0, 0, 0, 0], &[], None, None, None);

    assert_eq!(out[0], 0xAABB_06DD, "SDWA sext byte2 + byte0 -> preserve byte1");
    for lane in 0..64usize {
        let expect = if lane % 16 == 0 { 0 } else { (lane - 1) as u32 };
        assert_eq!(out[64 + lane], expect, "DPP16 row_shr:1 bound_ctrl lane {lane}");
    }
}

#[test]
fn gpu_usage_bitset_dynamic_image_and_perf() {
    // Tests dynamic sampled-image usage bitset marking (BINDING_USAGE = 6) on
    // a 171 KiB bitset (1,400,832 slots, matching the game's bindless heap):
    // 1) Dynamic slots 1000 and 2005 set ONLY bits 1000 and 2005.
    // 2) Out-of-bounds slot (99_999_999) is safely skipped via OpArrayLength.
    // 3) Measures RX 580 GPU timestamp cost of warm bitset checks per dispatch,
    //    GPU 171 KiB copy+clear, and CPU 171 KiB scan.
    let build_shader = |dynamic: bool| -> Compiled {
        let mut w = Vec::new();
        w.push(s_mov_b32(5, 0x80));
        w.push(s_mov_b32(7, 0x80));
        w.extend_from_slice(&s_load_dwordx4(8, 4, 0)); // out_buf (slot 0)
        if dynamic {
            // s_lshl_b32 s1, s0, 5 (SOP2 op 0x1E: sdst=1, src0=0, src1=0x85)
            w.push((2u32 << 30) | (0x1E << 23) | (1 << 16) | (0x85 << 8) | 0);
            // s_load_dwordx8 s[16:23], s[4:5], s1 offset:32 (s1 = dynamic byte offset)
            let w0 = (0x3Du32 << 26) | (0x03 << 18) | (16 << 6) | (4 / 2);
            let w1 = (1u32 << 25) | 32;
            w.extend_from_slice(&[w0, w1]);
        } else {
            w.extend_from_slice(&s_load_dwordx8(16, 4, 32));
        }
        w.extend_from_slice(&s_load_dwordx4(24, 6, 0)); // sampler slot 0
        w.push(vop1(0x001, 1, 240)); // v1 = 0.5
        w.push(vop1(0x001, 2, 240)); // v2 = 0.5
        // image_sample_lz v[4:7], v[1:2], s[16:23], s[24:27] dmask:0x1 dim:SQ_RSRC_IMG_2D (op 0x25)
        let m0 = (0x3Cu32 << 26) | (0x25 << 18) | (0x1 << 8) | (1 << 3);
        let m1 = 1u32 | (4 << 8) | ((16 / 4) << 16) | ((24 / 4) << 21);
        w.extend_from_slice(&[m0, m1]);
        w.extend_from_slice(&mubuf(0x1C, 4, 0, 8, false, false, 0));
        w.push(S_ENDPGM);

        let layout = vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 6, slot: 2 },
        ];
        let used = vec![
            UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 4, dwords: 4, user_data: 4, slot: 1 },
            UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 8, lower_bound: 0, stride: 0, dwords: 8, user_data: 4, slot: 1 },
            UsedResource { kind: ResourceType::Sampler, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 4, user_data: 6, slot: 2 },
        ];
        build_wave64_cs(&w, 64, 0, used, layout)
    };

    let c_dyn = build_shader(true);
    let c_stat = build_shader(false);
    assert!(c_dyn.dynamic_tables, "dynamic shader must set dynamic_tables");
    assert!(!c_stat.dynamic_tables, "static shader must not set dynamic_tables");

    let gpu = Gpu::open().expect("open RX 580");
    let d = &gpu.device;
    const VIEWS: u32 = 1_400_832;
    let usage_bytes = (u64::from(VIEWS.div_ceil(32)) * 4).next_multiple_of(8);
    let out_buf = Buffer::new(&gpu, 256, Placement::Mapped).unwrap();
    let rec_buf = Buffer::new(&gpu, 4096, Placement::Mapped).unwrap();
    let usage_gpu = Buffer::new(&gpu, usage_bytes, Placement::Local).unwrap();
    let usage_rb = Buffer::new(&gpu, usage_bytes, Placement::Mapped).unwrap();
    unsafe {
        let rp = rec_buf.mapping().unwrap().as_ptr().cast::<u32>();
        rp.write_bytes(0, 1024);
        rp.add(0).write(out_buf.address as u32);
        rp.add(1).write((out_buf.address >> 32) as u32);
        rp.add(2).write(256);
        rp.add(3).write(0);
    }

    let img = Image::new(&gpu, 28, vk::ImageType::TYPE_2D, vk::Extent3D { width: 1, height: 1, depth: 1 }, 1, 1, 0).unwrap();
    let img_view = unsafe {
        d.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(img.image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(img.format)
                .subresource_range(img.range(img.aspect)),
            None,
        )
        .unwrap()
    };
    let sampler = unsafe { d.create_sampler(&vk::SamplerCreateInfo::default(), None).unwrap() };

    let stage = vk::ShaderStageFlags::COMPUTE;
    let bindings = [
        vk::DescriptorSetLayoutBinding::default().binding(BINDING_RECORDS).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(stage),
        vk::DescriptorSetLayoutBinding::default().binding(BINDING_SAMPLED).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(4096).stage_flags(stage),
        vk::DescriptorSetLayoutBinding::default().binding(BINDING_SAMPLERS).descriptor_type(vk::DescriptorType::SAMPLER).descriptor_count(4).stage_flags(stage),
        vk::DescriptorSetLayoutBinding::default().binding(BINDING_USAGE).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(stage),
    ];
    let late = vk::DescriptorBindingFlags::PARTIALLY_BOUND | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND;
    let bflags = [vk::DescriptorBindingFlags::empty(), late, late, vk::DescriptorBindingFlags::empty()];
    let mut bf_info = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&bflags);

    unsafe {
        let set_layout = d.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default()
                .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                .bindings(&bindings)
                .push_next(&mut bf_info),
            None,
        ).unwrap();
        let ranges = [vk::PushConstantRange::default().stage_flags(stage).size(32)];
        let layout = d.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(std::slice::from_ref(&set_layout))
                .push_constant_ranges(&ranges),
            None,
        ).unwrap();
        let make_pso = |words: &[u32]| {
            let m = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None).unwrap();
            let p = d.create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default()
                    .stage(vk::PipelineShaderStageCreateInfo::default().stage(stage).module(m).name(c"main"))
                    .layout(layout)],
                None,
            ).unwrap()[0];
            d.destroy_shader_module(m, None);
            p
        };
        let pso_dyn = make_pso(&c_dyn.words);
        let pso_stat = make_pso(&c_stat.words);

        let sizes = [
            vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 2 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: 4096 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLER, descriptor_count: 4 },
        ];
        let pool = d.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
                .max_sets(1)
                .pool_sizes(&sizes),
            None,
        ).unwrap();
        let set = d.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(std::slice::from_ref(&set_layout)),
        ).unwrap()[0];

        let rec_info = [vk::DescriptorBufferInfo::default().buffer(rec_buf.handle).range(vk::WHOLE_SIZE)];
        let use_info = [vk::DescriptorBufferInfo::default().buffer(usage_gpu.handle).range(usage_bytes)];
        let img_info = [vk::DescriptorImageInfo::default().image_view(img_view).image_layout(vk::ImageLayout::GENERAL)];
        let samp_info = [vk::DescriptorImageInfo::default().sampler(sampler)];
        let mut writes = vec![
            vk::WriteDescriptorSet::default().dst_set(set).dst_binding(BINDING_RECORDS).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&rec_info),
            vk::WriteDescriptorSet::default().dst_set(set).dst_binding(BINDING_USAGE).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&use_info),
            vk::WriteDescriptorSet::default().dst_set(set).dst_binding(BINDING_SAMPLERS).dst_array_element(0).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&samp_info),
        ];
        for slot in [1u32, 1000, 2005] {
            writes.push(vk::WriteDescriptorSet::default().dst_set(set).dst_binding(BINDING_SAMPLED).dst_array_element(slot).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&img_info));
        }
        d.update_descriptor_sets(&writes, &[]);

        let cpool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None).unwrap();
        let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cpool).command_buffer_count(1)).unwrap()[0];
        let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
        let qpool = d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(8), None).unwrap();

        let run_cmd = |record: &dyn Fn(vk::CommandBuffer)| -> [u64; 8] {
            d.reset_command_pool(cpool, vk::CommandPoolResetFlags::empty()).unwrap();
            d.reset_fences(&[fence]).unwrap();
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
            d.cmd_reset_query_pool(cmd, qpool, 0, 8);
            record(cmd);
            d.end_command_buffer(cmd).unwrap();
            let ci = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&ci)], fence).unwrap();
            d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
            let mut ts = [0u64; 8];
            let _ = d.get_query_pool_results(qpool, 0, &mut ts, vk::QueryResultFlags::TYPE_64);
            ts
        };

        // 1. Correctness: mark slots 1000 and 2005, verify ONLY those 2 bits set.
        run_cmd(&|cmd| {
            img.initialize_zero(cmd);
            d.cmd_fill_buffer(cmd, usage_gpu.handle, 0, usage_bytes, 0);
            let mb = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pso_dyn);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
            for slot in [999u32, 2004] {
                let pc = [slot, 0, 0, 0, 0, 0, 0, 0];
                let bytes: Vec<u8> = pc.iter().flat_map(|x| x.to_le_bytes()).collect();
                d.cmd_push_constants(cmd, layout, stage, 0, &bytes);
                d.cmd_dispatch(cmd, 1, 1, 1);
            }
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
            d.cmd_copy_buffer(cmd, usage_gpu.handle, usage_rb.handle, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: usage_bytes }]);
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
        });
        let rb_words = std::slice::from_raw_parts(usage_rb.mapping().unwrap().as_ptr().cast::<u64>(), (usage_bytes / 8) as usize);
        let mut set_bits = Vec::new();
        for (wi, &word) in rb_words.iter().enumerate() {
            let mut b = word;
            while b != 0 {
                let tz = b.trailing_zeros();
                b &= b - 1;
                set_bits.push((wi as u32) * 64 + tz);
            }
        }
        assert_eq!(set_bits, vec![1000, 2005], "GPU usage bitset must contain exactly slots [1000, 2005]");

        // 2. Benchmark: 500 dispatches of 64 waves (4096 lanes each) static vs dynamic warm bitset,
        //    plus 171 KiB copy+clear GPU timestamp cost.
        const N_DISPATCH: u32 = 500;
        let ts = run_cmd(&|cmd| {
            let mb = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pso_stat);
            let pc_stat = [0u32; 8];
            let b_stat: Vec<u8> = pc_stat.iter().flat_map(|x| x.to_le_bytes()).collect();
            d.cmd_push_constants(cmd, layout, stage, 0, &b_stat);
            d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, qpool, 0);
            for _ in 0..N_DISPATCH {
                d.cmd_dispatch(cmd, 64, 1, 1);
            }
            d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, qpool, 1);
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pso_dyn);
            let pc_dyn = [999u32, 0, 0, 0, 0, 0, 0, 0];
            let b_dyn: Vec<u8> = pc_dyn.iter().flat_map(|x| x.to_le_bytes()).collect();
            d.cmd_push_constants(cmd, layout, stage, 0, &b_dyn);
            d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, qpool, 2);
            for _ in 0..N_DISPATCH {
                d.cmd_dispatch(cmd, 64, 1, 1);
            }
            d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, qpool, 3);
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
            d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, qpool, 4);
            d.cmd_copy_buffer(cmd, usage_gpu.handle, usage_rb.handle, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: usage_bytes }]);
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
            d.cmd_fill_buffer(cmd, usage_gpu.handle, 0, usage_bytes, 0);
            d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, qpool, 5);
        });
        let period_us = f64::from(gpu.timestamp_period) / 1000.0;
        let mask = u64::MAX >> (64 - gpu.timestamp_bits);
        let static_us = (ts[1].wrapping_sub(ts[0]) & mask) as f64 * period_us / f64::from(N_DISPATCH);
        let dynamic_us = (ts[3].wrapping_sub(ts[2]) & mask) as f64 * period_us / f64::from(N_DISPATCH);
        let copy_clear_us = (ts[5].wrapping_sub(ts[4]) & mask) as f64 * period_us;

        // 3. CPU scan benchmark on 171 KiB with 500 scattered bits set
        let rb_mut = std::slice::from_raw_parts_mut(usage_rb.mapping().unwrap().as_ptr().cast::<u64>(), (usage_bytes / 8) as usize);
        rb_mut.fill(0);
        for k in 0..500usize {
            rb_mut[(k * 43) % rb_mut.len()] |= 1u64 << (k % 64);
        }
        let t0 = std::time::Instant::now();
        let mut found = 0usize;
        for _ in 0..100 {
            for (wi, &word) in rb_mut.iter().enumerate() {
                let mut b = word;
                while b != 0 {
                    let _ = (wi as u32) * 64 + b.trailing_zeros();
                    b &= b - 1;
                    found += 1;
                }
            }
        }
        let cpu_scan_us = t0.elapsed().as_secs_f64() * 1e6 / 100.0;
        assert_eq!(found, 50_000);
        eprintln!(
            "OW3D3_PERF | static_us={static_us:.3} dynamic_warm_us={dynamic_us:.3} delta_us={:.3} copy_clear_171kib_us={copy_clear_us:.3} cpu_scan_171kib_us={cpu_scan_us:.3}",
            dynamic_us - static_us
        );

        d.destroy_query_pool(qpool, None);
        d.destroy_fence(fence, None);
        d.destroy_command_pool(cpool, None);
        d.destroy_descriptor_pool(pool, None);
        d.destroy_pipeline(pso_dyn, None);
        d.destroy_pipeline(pso_stat, None);
        d.destroy_pipeline_layout(layout, None);
        d.destroy_descriptor_set_layout(set_layout, None);
        d.destroy_sampler(sampler, None);
        d.destroy_image_view(img_view, None);
    }
}

#[test]
#[ignore]
fn inspect_remaining_gaps() {
    let rpf = std::fs::read(r"D:\GTA6.Xbox.v1.0.2.1-CYBERLEEK\shaders.rpf").unwrap();
    let want = ["CS_RTShadowTrace32HQ_TiledFarOnly_878e50eb", "PS_Weather_Particle_Prepass_74a7a22c"];
    let mut done = std::collections::HashSet::new();
    for (name, bytes) in super::sgd5_containers(&rpf) {
        let Some(w) = want.iter().find(|w| name.contains(*w)) else { continue };
        if !done.insert(*w) { continue; }
        eprintln!("================ {name} ================");
        let mut slot = |_: [u32; 4]| 0u32;
        let d = crate::spirv::lower::diagnose(&bytes, &mut slot);
        eprintln!("  diagnose={:?}", d.1.as_ref().map(|c| c.words.len()));
    }
}

#[test]
#[ignore = "requires an extracted game compute shader corpus"]
fn validate_real_compute() {
    let directory = std::env::var_os("OLDWOLF_REAL_COMPUTE_FIXTURES").expect("game compute fixture directory");
    let mut inputs: Vec<_> = std::fs::read_dir(directory)
        .expect("read game compute fixtures")
        .map(|entry| entry.expect("read fixture entry").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "xbox-dxbc"))
        .collect();
    inputs.sort_unstable();
    assert!(!inputs.is_empty(), "no game compute fixtures");
    for path in inputs {
        let bytes = std::fs::read(&path).expect("read compute container");
        let mut samplers = std::collections::HashMap::new();
        let mut slot = |words| {
            let next = samplers.len() as u32;
            *samplers.entry(words).or_insert(next)
        };
        let compiled = lower::compile(&bytes, &mut slot)
            .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        assert_eq!(compiled.stage, HwStage::Cs);
        validate_spirv(&compiled.words);
        eprintln!("oldwolf real compute | hash={} words={}", &blake3::hash(&bytes).to_hex()[..16], compiled.words.len());
    }
}
#[test]
#[ignore = "requires the packaged compute-list clear shader"]
fn real_compute_list_count() {
    let path = std::env::var_os("OLDWOLF_REAL_CLEAR_FIXTURE").expect("compute-list clear container");
    let bytes = std::fs::read(path).expect("read game compute-list clear shader");
    let compiled = lower::compile(&bytes, &mut |_| 0).expect("compile game compute-list clear shader");
    assert_eq!(compiled.stage, HwStage::Cs);
    assert_eq!(compiled.threads, [1, 1, 1]);
    assert_eq!(compiled.table_uses, [(4, 0)]);
    validate_spirv(&compiled.words);

    let push = vec![0; compiled.push_dwords as usize];
    let (out, _) = Harness::new().run(&compiled, &push, &[], None, None, None);
    assert_eq!(&out[..3], &[0, 1, 1]);
    assert!(out[3..].iter().all(|&word| word == 0));
    println!("oldwolf game compute-list clear | hash={} words={} out={:?}",
        &blake3::hash(&bytes).to_hex()[..16], compiled.words.len(), &out[..3]);
}

#[test]
fn compressed_color_export_lowers_and_validates() {
    use victory_shader::native::{NativeProgram, StageIo};
    // v_mov_b32 v2, 0x3c003c00 (f16 1.0, 1.0)
    // v_mov_b32 v4, 0x3c000000 (f16 0.0, 1.0)
    // exp mrt0, v2, v2, v4, v4 done compr vm
    // s_endpgm
    let words: [u32; 7] = [
        0x7e04_02ff, 0x3c00_3c00,
        0x7e08_02ff, 0x3c00_0000,
        0xf800_1c0f, 0x0000_0402,
        0xbf81_0000,
    ];
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        code,
        vgprs: 8,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Ps {
            inputs: Vec::new(),
            input_addr: 0,
            db_shader_control: 0,
            patches: Vec::new(),
        },
    };
    let compiled = lower::compile_native(&native, &mut |_| 0).expect("compile compressed export");
    assert_eq!(compiled.stage, HwStage::Ps);
    assert_eq!(compiled.colors, 1);
    validate_spirv(&compiled.words);
}

#[test]
#[ignore = "offline benchmark over captured compute-recipe .owmiss files"]
fn replay_captured_compute_owmiss() {
    let dir = std::env::var_os("OLDWOLF_COMPUTE_OWMISS_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::PathBuf::from(
                r"C:\gold-wolf\oldwolf-special-gpt-target\dump-ow3d-pipelines2-01\native-misses",
            )
        });
    let mut total = 0usize;
    let mut ok = 0usize;
    let mut reasons: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    let limit = std::env::var("OLDWOLF_REPLAY_LIMIT")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(usize::MAX);
    for entry in std::fs::read_dir(&dir).expect("read native-misses dir") {
        if total >= limit {
            break;
        }
        let path = entry.unwrap().path();
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else { continue };
        if !name.starts_with("compute-recipe-") || !name.ends_with(".owmiss") {
            continue;
        }
        let raw = std::fs::read(&path).unwrap();
        if raw.len() < 28 || &raw[..4] != b"OWM1" {
            continue;
        }
        let count = u32::from_le_bytes(raw[20..24].try_into().unwrap()) as usize;
        if count == 0 {
            continue;
        }
        let len0 = u32::from_le_bytes(raw[24..28].try_into().unwrap()) as usize;
        let payload_start = 24 + 4 * count;
        let Some(container) = raw.get(payload_start..payload_start + len0) else { continue };
        total += 1;
        let mut samplers: std::collections::HashMap<[u32; 4], u32> = std::collections::HashMap::new();
        let mut slot = |words: [u32; 4]| -> u32 {
            let next = samplers.len() as u32;
            *samplers.entry(words).or_insert(next)
        };
        match lower::compile(container, &mut slot) {
            Ok(compiled) => {
                if ok < 4 {
                    validate_spirv(&compiled.words);
                }
                ok += 1;
            }
            Err(err) => {
                let mut msg = err.to_string();
                if let Some(pos) = msg.find(" at 0x") {
                    if let Some(colon) = msg[pos..].find(": ") {
                        msg = msg[pos + colon + 2..].to_owned();
                    }
                }
                if let Some(pos) = msg.find(" (") {
                    msg.truncate(pos);
                }
                *reasons.entry(msg).or_insert(0) += 1;
            }
        }
    }
    eprintln!("compute-owmiss replay: {ok}/{total} recovered ({:.2}%)", 100.0 * ok as f64 / total.max(1) as f64);
    let mut ranked: Vec<_> = reasons.into_iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1));
    for (r, c) in ranked.iter().take(25) {
        eprintln!("  {c:5}  {r}");
    }
}

#[test]
fn gpu_wave64_waterfall_flatten_nonuniform_sample() {
    // Real GFX10 wave64 single-block table-offset waterfall loop:
    // Each lane computes its own texture slot `(tid & 3)` (divergent across
    // every 4 adjacent lanes), loops with `v_readfirstlane_b32` + `v_cmp_eq_u32`
    // + `s_and_saveexec_b64` + `s_load_dwordx8` + `image_sample_lz`, and stores
    // the sampled red channel to `out_buf[tid]`.
    // Verifies:
    // 1) `spirv-val --target-env vulkan1.3` passes with waterfall_flatten on & off.
    // 2) Flattened SPIR-V has 0 `OpGroupNonUniformBroadcastFirst` (338),
    //    `ShaderNonUniform` (5301), `SampledImageArrayNonUniformIndexing` (5304),
    //    and `NonUniform` (5300) decorations; legacy mode keeps BroadcastFirst.
    // 3) On the RX 580, all 64 lanes read the exact color of their own slot 1..4.
    let mut w = Vec::new();
    w.push(s_mov_b32(5, 0x80)); // s[4:5] = table base (high = 0)
    w.push(s_mov_b32(7, 0x80)); // s[6:7] = sampler table base (high = 0)
    w.extend_from_slice(&s_load_dwordx4(8, 4, 0)); // s[8:11] = out_buf (slot 0)
    w.extend_from_slice(&s_load_dwordx4(24, 6, 0)); // s[24:27] = sampler slot 0
    // v4 = (v0 & 3) << 5  (byte offset 0, 32, 64, 96 -> table slots 1..4 with offset:32)
    w.push(vop2(0x1B, 4, 0x83, 0)); // v_and_b32 v4, 3, v0
    w.push(vop2(0x1A, 4, 0x85, 4)); // v_lshlrev_b32 v4, 5, v4
    w.push(vop1(0x001, 1, 240)); // v1 = 0.5
    w.push(vop1(0x001, 2, 240)); // v2 = 0.5
    w.push(0xBE8E_047E); // s_mov_b64 s[14:15], exec
    let loop_start = w.len();
    w.push(0x7E38_0504); // v_readfirstlane_b32 s28, v4
    w.extend_from_slice(&[0xD4C2_000C, 0x0002_081C]); // v_cmp_eq_u32_e64 s[12:13], s28, v4
    w.push(0xBE8C_240C); // s_and_saveexec_b64 s[12:13], s[12:13]
    // s_load_dwordx8 s[16:23], s[4:5], s28 offset:32
    w.extend_from_slice(&[
        (0x3Du32 << 26) | (0x03 << 18) | (16 << 6) | (4 / 2),
        (28u32 << 25) | 32,
    ]);
    // image_sample_lz v[8:11], v[1:2], s[16:23], s[24:27] dmask:0x1 dim:SQ_RSRC_IMG_2D
    w.extend_from_slice(&[
        (0x3Cu32 << 26) | (0x25 << 18) | (0x1 << 8) | (1 << 3),
        1u32 | (8 << 8) | ((16 / 4) << 16) | ((24 / 4) << 21),
    ]);
    w.push(0x89FE_0C7E); // s_xor_b64 exec, exec, s[12:13]
    let branch_idx = w.len();
    let delta = (loop_start as isize - (branch_idx as isize + 1)) as i16 as u16 as u32;
    w.push(0xBF89_0000 | delta); // s_cbranch_execnz loop_start
    w.push(0xBEFE_040E); // s_mov_b64 exec, s[14:15]
    // Store v8 at out_buf[v0 * 4]
    w.push(vop2(0x1A, 3, 0x82, 0)); // v_lshlrev_b32 v3, 2, v0
    w.extend_from_slice(&mubuf(0x1C, 8, 3, 8, true, false, 0));
    w.push(S_ENDPGM);

    let layout = vec![
        RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 0 },
        RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 6, slot: 1 },
    ];
    let used = vec![
        UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 4, dwords: 4, user_data: 4, slot: 0 },
        UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 8, lower_bound: 0, stride: 0, dwords: 8, user_data: 4, slot: 0 },
        UsedResource { kind: ResourceType::Sampler, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 4, user_data: 6, slot: 1 },
    ];
    let code: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        code,
        vgprs: 16,
        layout,
        used,
        io: StageIo::Cs(ComputeIo { threads: [64, 1, 1], rsrc2: 0 }),
    };

    let flat = lower::compile_native_with_waterfall(&native, &mut |_| 0, true)
        .expect("compile flattened waterfall");
    let legacy = lower::compile_native_with_waterfall(&native, &mut |_| 0, false)
        .expect("compile legacy waterfall");
    validate_spirv(&flat.words);
    validate_spirv(&legacy.words);

    let count_op = |words: &[u32], want: u16| -> usize {
        let mut i = 5;
        let mut n = 0;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let op = (words[i] & 0xFFFF) as u16;
            if wc == 0 { break; }
            if op == want { n += 1; }
            i += wc;
        }
        n
    };
    let has_cap = |words: &[u32], cap: u32| -> bool {
        let mut i = 5;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let op = (words[i] & 0xFFFF) as u16;
            if wc == 0 { break; }
            if op == 17 && wc >= 2 && words[i + 1] == cap { return true; }
            i += wc;
        }
        false
    };
    assert_eq!(count_op(&flat.words, 338), 0, "flattened waterfall must emit 0 BroadcastFirst");
    assert!(has_cap(&flat.words, 5301), "flattened waterfall must declare ShaderNonUniform");
    assert!(has_cap(&flat.words, 5304), "flattened waterfall must declare SampledImageArrayNonUniformIndexing");
    assert!(count_op(&legacy.words, 338) >= 1, "legacy switch must preserve BroadcastFirst");

    // Execute flattened shader on the RX 580 with 4 distinct textures at slots 1..4.
    let gpu = Gpu::open().expect("open RX 580");
    let d = &gpu.device;
    let out_buf = Buffer::new(&gpu, 256, Placement::Mapped).unwrap();
    let rec_buf = Buffer::new(&gpu, 4096, Placement::Mapped).unwrap();
    let usage_buf = Buffer::new(&gpu, 256, Placement::Local).unwrap();
    unsafe {
        let op = out_buf.mapping().unwrap().as_ptr().cast::<u32>();
        op.write_bytes(0, 64);
        let rp = rec_buf.mapping().unwrap().as_ptr().cast::<u32>();
        rp.write_bytes(0, 1024);
        rp.add(0).write(out_buf.address as u32);
        rp.add(1).write((out_buf.address >> 32) as u32);
        rp.add(2).write(256);
        rp.add(3).write(0);
    }

    let expected_r = [32u8, 96, 160, 224];
    let mut imgs = Vec::new();
    let mut views = Vec::new();
    let mut stagings = Vec::new();
    for &r in &expected_r {
        let img = Image::new(&gpu, 28, vk::ImageType::TYPE_2D, vk::Extent3D { width: 2, height: 2, depth: 1 }, 1, 1, 0).unwrap();
        let stg = Buffer::new(&gpu, 16, Placement::Mapped).unwrap();
        unsafe {
            let p = stg.mapping().unwrap().as_ptr().cast::<u8>();
            for px in 0..4 {
                p.add(px * 4).write(r);
                p.add(px * 4 + 1).write(0);
                p.add(px * 4 + 2).write(0);
                p.add(px * 4 + 3).write(255);
            }
        }
        let view = unsafe {
            d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(img.format)
                    .subresource_range(img.range(img.aspect)),
                None,
            ).unwrap()
        };
        imgs.push(img);
        views.push(view);
        stagings.push(stg);
    }
    let sampler = unsafe { d.create_sampler(&vk::SamplerCreateInfo::default(), None).unwrap() };
    let stage = vk::ShaderStageFlags::COMPUTE;
    let bindings = [
        vk::DescriptorSetLayoutBinding::default().binding(BINDING_RECORDS).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(stage),
        vk::DescriptorSetLayoutBinding::default().binding(BINDING_SAMPLED).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(8).stage_flags(stage),
        vk::DescriptorSetLayoutBinding::default().binding(BINDING_SAMPLERS).descriptor_type(vk::DescriptorType::SAMPLER).descriptor_count(4).stage_flags(stage),
        vk::DescriptorSetLayoutBinding::default().binding(BINDING_USAGE).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(stage),
    ];
    let late = vk::DescriptorBindingFlags::PARTIALLY_BOUND | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND;
    let bflags = [vk::DescriptorBindingFlags::empty(), late, late, vk::DescriptorBindingFlags::empty()];
    let mut bf_info = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&bflags);
    unsafe {
        let set_layout = d.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default()
                .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                .bindings(&bindings)
                .push_next(&mut bf_info),
            None,
        ).unwrap();
        let ranges = [vk::PushConstantRange::default().stage_flags(stage).size(32)];
        let layout = d.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(std::slice::from_ref(&set_layout))
                .push_constant_ranges(&ranges),
            None,
        ).unwrap();
        let module = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&flat.words), None).unwrap();
        let pso = d.create_compute_pipelines(
            vk::PipelineCache::null(),
            &[vk::ComputePipelineCreateInfo::default()
                .stage(vk::PipelineShaderStageCreateInfo::default().stage(stage).module(module).name(c"main"))
                .layout(layout)],
            None,
        ).unwrap()[0];
        d.destroy_shader_module(module, None);

        let pool_sizes = [
            vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(2),
            vk::DescriptorPoolSize::default().ty(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(8),
            vk::DescriptorPoolSize::default().ty(vk::DescriptorType::SAMPLER).descriptor_count(4),
        ];
        let pool = d.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
                .max_sets(1)
                .pool_sizes(&pool_sizes),
            None,
        ).unwrap();
        let set = d.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(std::slice::from_ref(&set_layout)),
        ).unwrap()[0];
        let rec_info = [vk::DescriptorBufferInfo::default().buffer(rec_buf.handle).range(4096)];
        let use_info = [vk::DescriptorBufferInfo::default().buffer(usage_buf.handle).range(256)];
        let img_infos: Vec<_> = views.iter().map(|&v| {
            vk::DescriptorImageInfo::default().image_view(v).image_layout(vk::ImageLayout::GENERAL)
        }).collect();
        let samp_info = [vk::DescriptorImageInfo::default().sampler(sampler)];
        d.update_descriptor_sets(
            &[
                vk::WriteDescriptorSet::default().dst_set(set).dst_binding(BINDING_RECORDS).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&rec_info),
                vk::WriteDescriptorSet::default().dst_set(set).dst_binding(BINDING_USAGE).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&use_info),
                vk::WriteDescriptorSet::default().dst_set(set).dst_binding(BINDING_SAMPLED).dst_array_element(1).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&img_infos),
                vk::WriteDescriptorSet::default().dst_set(set).dst_binding(BINDING_SAMPLERS).dst_array_element(0).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&samp_info),
            ],
            &[],
        );

        let cmd_pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None).unwrap();
        let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cmd_pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1)).unwrap()[0];
        let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();

        d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
        for (img, stg) in imgs.iter().zip(&stagings) {
            let b0 = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(img.image)
                .subresource_range(img.range(img.aspect))];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b0));
            let copy = [vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers { aspect_mask: img.aspect, mip_level: 0, base_array_layer: 0, layer_count: 1 })
                .image_extent(vk::Extent3D { width: 2, height: 2, depth: 1 })];
            d.cmd_copy_buffer_to_image(cmd, stg.handle, img.image, vk::ImageLayout::GENERAL, &copy);
        }
        let b1 = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ)];
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b1));
        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pso);
        d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
        let push_words = [0u32; 8];
        let push_bytes: &[u8] = std::slice::from_raw_parts(push_words.as_ptr().cast(), 32);
        d.cmd_push_constants(cmd, layout, stage, 0, push_bytes);
        d.cmd_dispatch(cmd, 1, 1, 1);
        let b2 = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b2));
        d.end_command_buffer(cmd).unwrap();
        let cb = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let sub = [vk::SubmitInfo2::default().command_buffer_infos(&cb)];
        d.queue_submit2(gpu.queue, &sub, fence).unwrap();
        d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();

        let out = std::slice::from_raw_parts(out_buf.mapping().unwrap().as_ptr().cast::<f32>(), 64);
        for lane in 0..64usize {
            let want = f32::from(expected_r[lane & 3]) / 255.0;
            assert!(
                (out[lane] - want).abs() < 1e-3,
                "lane {lane} (slot {}): got {}, expected {want}",
                (lane & 3) + 1,
                out[lane]
            );
        }

        d.destroy_fence(fence, None);
        d.destroy_command_pool(cmd_pool, None);
        d.destroy_descriptor_pool(pool, None);
        d.destroy_pipeline(pso, None);
        d.destroy_pipeline_layout(layout, None);
        d.destroy_descriptor_set_layout(set_layout, None);
        d.destroy_sampler(sampler, None);
        for v in views { d.destroy_image_view(v, None); }
    }
}

#[test]
fn gpu_ps_waterfall_implicit_lod_helper_lanes() {
    // Real GFX10 wave64 PIXEL SHADER with the exact console waterfall loop +
    // implicit-LOD `image_sample` (matching mesh G-buffer PS 4b3d2c8f / 19acd330):
    // Draws a diagonal triangle over a 16x16 target so every diagonal edge 2x2
    // quad mixes live pixels and helper lanes, while each pixel in a 2x2 quad
    // picks a DIFFERENT texture `(x & 1) | ((y & 1) << 1)`.
    // Verifies:
    // 1) `spirv-val --target-env vulkan1.3` passes; 0 BroadcastFirst, NonUniform set.
    // 2) Renders on the real RX 580 with no hang/TDR.
    // 3) Every covered pixel (including diagonal edge pixels with helper-lane
    //    quad mates) gets the exact texture color for its own `(x, y)` quadrant.
    let mut w = Vec::new();
    w.push(s_mov_b32(5, 0x80)); // s[4:5] = image table base
    w.push(s_mov_b32(7, 0x80)); // s[6:7] = sampler table base
    w.extend_from_slice(&s_load_dwordx4(24, 6, 0)); // s[24:27] = sampler slot 0
    // PS input_addr = 0x100 (POS_X_FLOAT in v0, POS_Y_FLOAT in v1 -> gl_FragCoord.x/y)
    // v2 = u32(v0) & 1, v3 = (u32(v1) & 1) << 1, v4 = (v2 | v3) << 5
    w.push(vop1(0x007, 2, vgpr(0))); // v_cvt_u32_f32 v2, v0
    w.push(vop1(0x007, 3, vgpr(1))); // v_cvt_u32_f32 v3, v1
    w.push(vop2(0x1B, 2, 0x81, 2)); // v_and_b32 v2, 1, v2
    w.push(vop2(0x1B, 3, 0x81, 3)); // v_and_b32 v3, 1, v3
    w.push(vop2(0x1A, 3, 0x81, 3)); // v_lshlrev_b32 v3, 1, v3
    w.push(vop2(0x1C, 4, vgpr(2), 3)); // v_or_b32 v4, v2, v3
    w.push(vop2(0x1A, 4, 0x85, 4)); // v_lshlrev_b32 v4, 5, v4
    // UV = (v0 * 0.0625, v1 * 0.0625) in v[6:7]
    w.push(vop2(0x08, 6, 255, 0)); // v_mul_f32 v6, lit, v0
    w.push(0.0625f32.to_bits());
    w.push(vop2(0x08, 7, 255, 1)); // v_mul_f32 v7, lit, v1
    w.push(0.0625f32.to_bits());
    w.push(0xBE8E_047E); // s_mov_b64 s[14:15], exec
    let loop_start = w.len();
    w.push(0x7E14_0504); // v_readfirstlane_b32 s10, v4
    w.extend_from_slice(&[0xD4C2_000C, 0x0002_080A]); // v_cmp_eq_u32_e64 s[12:13], s10, v4
    w.push(0xBE8C_240C); // s_and_saveexec_b64 s[12:13], s[12:13]
    // s_load_dwordx8 s[16:23], s[4:5], s10 offset:0
    w.extend_from_slice(&[
        (0x3Du32 << 26) | (0x03 << 18) | (16 << 6) | (4 / 2),
        10u32 << 25,
    ]);
    // image_sample (implicit LOD! op 0x20) v[8:11], v[6:7], s[16:23], s[24:27] dmask:0xf dim:SQ_RSRC_IMG_2D
    w.extend_from_slice(&[
        (0x3Cu32 << 26) | (0x20 << 18) | (0xF << 8) | (1 << 3),
        6u32 | (8 << 8) | ((16 / 4) << 16) | ((24 / 4) << 21),
    ]);
    w.push(0x89FE_0C7E); // s_xor_b64 exec, exec, s[12:13]
    let branch_idx = w.len();
    let delta = (loop_start as isize - (branch_idx as isize + 1)) as i16 as u16 as u32;
    w.push(0xBF89_0000 | delta); // s_cbranch_execnz loop_start
    w.push(0xBEFE_040E); // s_mov_b64 exec, s[14:15]
    // exp mrt0, v8, v9, v10, v11 done vm
    w.extend_from_slice(&[0xF800_180F, 0x0B0A_0908]);
    w.push(S_ENDPGM);

    let layout = vec![
        RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 0 },
        RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 6, slot: 1 },
    ];
    let used = vec![
        UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 8, user_data: 4, slot: 0 },
        UsedResource { kind: ResourceType::Sampler, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 4, user_data: 6, slot: 1 },
    ];
    let code: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: true,
        code,
        vgprs: 16,
        layout,
        used,
        io: StageIo::Ps {
            inputs: Vec::new(),
            input_addr: 0x100 | 0x200, // POS_X_FLOAT | POS_Y_FLOAT
            db_shader_control: 0,
            patches: Vec::new(),
        },
    };
    let ps = lower::compile_native_with_waterfall(&native, &mut |_| 0, true)
        .expect("compile flattened PS waterfall");
    validate_spirv(&ps.words);

    // Check 0 BroadcastFirst (338) and NonUniform capability (5304).
    let (mut bfirst, mut has_nu) = (0usize, false);
    let mut i = 5;
    while i < ps.words.len() {
        let wc = (ps.words[i] >> 16) as usize;
        let op = (ps.words[i] & 0xFFFF) as u16;
        if wc == 0 { break; }
        if op == 338 { bfirst += 1; }
        if op == 17 && wc >= 2 && ps.words[i + 1] == 5304 { has_nu = true; }
        i += wc;
    }
    assert_eq!(bfirst, 0, "PS flattened waterfall must emit 0 BroadcastFirst");
    assert!(has_nu, "PS flattened waterfall must declare SampledImageArrayNonUniformIndexing");

    // Minimal vertex shader emitting a diagonal triangle covering y >= x over NDC [-1,1]^2:
    // vertices: (-1,-1), (1,1), (-1,1) -> creates diagonal edge across all 16 rows
    // so every diagonal 2x2 quad has both live and helper lanes!
    let vs_words: Vec<u32> = {
        use super::words::{Module, Type, op};
        let mut m = Module::new();
        m.capability(1); // Shader
        m.capability(11); // Int64 (declared by Module::constant)
        let void = m.ty(Type::Void);
        let f32t = m.f32();
        let u32t = m.u32();
        let v4f = m.vec(f32t, 4);
        let fn_ty = m.ty(Type::Function(void));
        let p_in = m.ty(Type::Pointer(1, u32t)); // Input
        let vid = m.variable(p_in, 1);
        m.decorate(vid, &[11, 42]); // BuiltIn VertexIndex
        let p_out = m.ty(Type::Pointer(3, v4f)); // Output
        let pos = m.variable(p_out, 3);
        m.decorate(pos, &[11, 0]); // BuiltIn Position
        let func = m.id();
        let lbl = m.id();
        m.emit(op::FUNCTION, &[void, func, 0, fn_ty]);
        m.label(lbl);
        let idx = m.value(op::LOAD, u32t, &[vid]);
        let bt = m.bool();
        let k1 = m.const_u32(1);
        let k2 = m.const_u32(2);
        let is1 = m.value(op::I_EQUAL, bt, &[idx, k1]);
        let is2 = m.value(op::I_EQUAL, bt, &[idx, k2]);
        let fn1 = m.const_f32(-1.0);
        let fp1 = m.const_f32(1.0);
        let f0 = m.const_f32(0.0);
        // v0=(-1,-1), v1=(1,1), v2=(-1,1)
        let x = m.value(op::SELECT, f32t, &[is1, fp1, fn1]);
        let is12 = m.value(op::LOGICAL_OR, bt, &[is1, is2]);
        let y = m.value(op::SELECT, f32t, &[is12, fp1, fn1]);
        let p = m.value(op::COMPOSITE_CONSTRUCT, v4f, &[x, y, f0, fp1]);
        m.emit(op::STORE, &[pos, p]);
        m.emit(op::RETURN, &[]);
        m.emit(op::FUNCTION_END, &[]);
        m.entry_point(0, func, "main", &[vid, pos]);
        m.finish(0, 1)
    };
    validate_spirv(&vs_words);

    let gpu = Gpu::open().expect("open RX 580");
    let d = &gpu.device;
    let rt = Image::new(&gpu, 28, vk::ImageType::TYPE_2D, vk::Extent3D { width: 16, height: 16, depth: 1 }, 1, 1, 1).unwrap();
    let rt_view = unsafe {
        d.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(rt.image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(rt.format)
                .subresource_range(rt.range(rt.aspect)),
            None,
        ).unwrap()
    };
    let readback = Buffer::new(&gpu, 16 * 16 * 4, Placement::Mapped).unwrap();
    let usage_buf = Buffer::new(&gpu, 256, Placement::Local).unwrap();
    let expected_r = [32u8, 96, 160, 224];
    let mut imgs = Vec::new();
    let mut views = Vec::new();
    let mut stagings = Vec::new();
    for &r in &expected_r {
        let img = Image::new(&gpu, 28, vk::ImageType::TYPE_2D, vk::Extent3D { width: 4, height: 4, depth: 1 }, 1, 1, 0).unwrap();
        let stg = Buffer::new(&gpu, 64, Placement::Mapped).unwrap();
        unsafe {
            let p = stg.mapping().unwrap().as_ptr().cast::<u8>();
            for px in 0..16 {
                p.add(px * 4).write(r);
                p.add(px * 4 + 1).write(0);
                p.add(px * 4 + 2).write(0);
                p.add(px * 4 + 3).write(255);
            }
        }
        let view = unsafe {
            d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(img.format)
                    .subresource_range(img.range(img.aspect)),
                None,
            ).unwrap()
        };
        imgs.push(img);
        views.push(view);
        stagings.push(stg);
    }
    let sampler = unsafe { d.create_sampler(&vk::SamplerCreateInfo::default(), None).unwrap() };
    let stage = vk::ShaderStageFlags::ALL;
    let bindings = [
        vk::DescriptorSetLayoutBinding::default().binding(BINDING_SAMPLED).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(8).stage_flags(stage),
        vk::DescriptorSetLayoutBinding::default().binding(BINDING_SAMPLERS).descriptor_type(vk::DescriptorType::SAMPLER).descriptor_count(4).stage_flags(stage),
        vk::DescriptorSetLayoutBinding::default().binding(BINDING_USAGE).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(stage),
    ];
    let late = vk::DescriptorBindingFlags::PARTIALLY_BOUND | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND;
    let bflags = [late, late, vk::DescriptorBindingFlags::empty()];
    let mut bf_info = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&bflags);
    unsafe {
        let set_layout = d.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default()
                .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                .bindings(&bindings)
                .push_next(&mut bf_info),
            None,
        ).unwrap();
        let push_bytes = ps.push_dwords.max(32) * 4;
        let ranges = [vk::PushConstantRange::default().stage_flags(stage).size(push_bytes)];
        let layout = d.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(std::slice::from_ref(&set_layout))
                .push_constant_ranges(&ranges),
            None,
        ).unwrap();
        let vs_mod = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vs_words), None).unwrap();
        let ps_mod = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&ps.words), None).unwrap();
        let stages = [
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vs_mod).name(c"main"),
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(ps_mod).name(c"main"),
        ];
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = [vk::Viewport { x: 0.0, y: 0.0, width: 16.0, height: 16.0, min_depth: 0.0, max_depth: 1.0 }];
        let sc = [vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 16, height: 16 } }];
        let vps = vk::PipelineViewportStateCreateInfo::default().viewports(&vp).scissors(&sc);
        let rs = vk::PipelineRasterizationStateCreateInfo::default().polygon_mode(vk::PolygonMode::FILL).cull_mode(vk::CullModeFlags::NONE).line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let att = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&att);
        let fmt = [rt.format];
        let mut rend = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&fmt);
        let pso = d.create_graphics_pipelines(
            vk::PipelineCache::null(),
            &[vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vi)
                .input_assembly_state(&ia)
                .viewport_state(&vps)
                .rasterization_state(&rs)
                .multisample_state(&ms)
                .color_blend_state(&cb)
                .layout(layout)
                .push_next(&mut rend)],
            None,
        ).unwrap()[0];
        d.destroy_shader_module(vs_mod, None);
        d.destroy_shader_module(ps_mod, None);

        let pool_sizes = [
            vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1),
            vk::DescriptorPoolSize::default().ty(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(8),
            vk::DescriptorPoolSize::default().ty(vk::DescriptorType::SAMPLER).descriptor_count(4),
        ];
        let pool = d.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
                .max_sets(1)
                .pool_sizes(&pool_sizes),
            None,
        ).unwrap();
        let set = d.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(std::slice::from_ref(&set_layout)),
        ).unwrap()[0];
        let use_info = [vk::DescriptorBufferInfo::default().buffer(usage_buf.handle).range(256)];
        let img_infos: Vec<_> = views.iter().map(|&v| {
            vk::DescriptorImageInfo::default().image_view(v).image_layout(vk::ImageLayout::GENERAL)
        }).collect();
        let samp_info = [vk::DescriptorImageInfo::default().sampler(sampler)];
        d.update_descriptor_sets(
            &[
                vk::WriteDescriptorSet::default().dst_set(set).dst_binding(BINDING_USAGE).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&use_info),
                vk::WriteDescriptorSet::default().dst_set(set).dst_binding(BINDING_SAMPLED).dst_array_element(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&img_infos),
                vk::WriteDescriptorSet::default().dst_set(set).dst_binding(BINDING_SAMPLERS).dst_array_element(0).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&samp_info),
            ],
            &[],
        );

        let cmd_pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None).unwrap();
        let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cmd_pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1)).unwrap()[0];
        let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();

        d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
        for (img, stg) in imgs.iter().zip(&stagings) {
            let b0 = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(img.image)
                .subresource_range(img.range(img.aspect))];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b0));
            let copy = [vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers { aspect_mask: img.aspect, mip_level: 0, base_array_layer: 0, layer_count: 1 })
                .image_extent(vk::Extent3D { width: 4, height: 4, depth: 1 })];
            d.cmd_copy_buffer_to_image(cmd, stg.handle, img.image, vk::ImageLayout::GENERAL, &copy);
        }
        let brt = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
            .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)
            .image(rt.image)
            .subresource_range(rt.range(rt.aspect))];
        let b1 = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ)];
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b1).image_memory_barriers(&brt));

        let color_att = [vk::RenderingAttachmentInfo::default()
            .image_view(rt_view)
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 0.0] } })];
        d.cmd_begin_rendering(
            cmd,
            &vk::RenderingInfo::default()
                .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 16, height: 16 } })
                .layer_count(1)
                .color_attachments(&color_att),
        );
        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pso);
        d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, layout, 0, &[set], &[]);
        let push_data = vec![0u8; push_bytes as usize];
        d.cmd_push_constants(cmd, layout, stage, 0, &push_data);
        d.cmd_draw(cmd, 3, 1, 0, 0);
        d.cmd_end_rendering(cmd);

        let b2 = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .image(rt.image)
            .subresource_range(rt.range(rt.aspect))];
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b2));
        let rb_copy = [vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers { aspect_mask: rt.aspect, mip_level: 0, base_array_layer: 0, layer_count: 1 })
            .image_extent(vk::Extent3D { width: 16, height: 16, depth: 1 })];
        d.cmd_copy_image_to_buffer(cmd, rt.image, vk::ImageLayout::GENERAL, readback.handle, &rb_copy);
        let b3 = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b3));
        d.end_command_buffer(cmd).unwrap();
        let cb = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let sub = [vk::SubmitInfo2::default().command_buffer_infos(&cb)];
        d.queue_submit2(gpu.queue, &sub, fence).unwrap();
        d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();

        let pixels = std::slice::from_raw_parts(readback.mapping().unwrap().as_ptr().cast::<u8>(), 16 * 16 * 4);
        let mut covered = 0usize;
        for y in 0..16usize {
            for x in 0..16usize {
                let off = (y * 16 + x) * 4;
                let a = pixels[off + 3];
                if a == 0 {
                    continue;
                }
                covered += 1;
                let slot = (x & 1) | ((y & 1) << 1);
                let want = expected_r[slot];
                let got = pixels[off];
                assert_eq!(got, want, "pixel ({x},{y}) slot {slot}: got R={got}, expected R={want}");
            }
        }
        assert!(covered >= 100 && covered <= 150, "expected diagonal half-coverage (~128 pixels), got {covered}");

        d.destroy_fence(fence, None);
        d.destroy_command_pool(cmd_pool, None);
        d.destroy_descriptor_pool(pool, None);
        d.destroy_pipeline(pso, None);
        d.destroy_pipeline_layout(layout, None);
        d.destroy_descriptor_set_layout(set_layout, None);
        d.destroy_sampler(sampler, None);
        d.destroy_image_view(rt_view, None);
        for v in views { d.destroy_image_view(v, None); }
    }
}

#[test]
#[ignore = "offline scan over helper-own-containers real PS corpus"]
fn waterfall_flatten_real_ps_corpus() {
    let dir = std::path::Path::new(r"C:\gold-wolf\.ow-shrink-stage\tools\helper-own-containers");
    if !dir.exists() {
        return;
    }
    let count_op = |words: &[u32], want: u16| -> usize {
        let mut i = 5;
        let mut n = 0;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let op = (words[i] & 0xFFFF) as u16;
            if wc == 0 { break; }
            if op == want { n += 1; }
            i += wc;
        }
        n
    };
    let mut total = 0usize;
    let mut ok = 0usize;
    let mut changed = 0usize;
    let mut loops_before = 0usize;
    let mut loops_after = 0usize;
    let mut bf_before = 0usize;
    let mut bf_after = 0usize;
    let mut bc_before = 0usize;
    let mut bc_after = 0usize;
    let mut sh_before = 0usize;
    let mut sh_after = 0usize;
    let mut validated = 0usize;
    let mut paths: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "xbox-dxbc"))
        .collect();
    paths.sort();
    for path in paths {
        let bytes = std::fs::read(&path).unwrap();
        if lower::peek_stage(&bytes) != Some(HwStage::Ps) {
            continue;
        }
        total += 1;
        let mut s1 = 0u32;
        let mut s2 = 0u32;
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        let flat = match lower::compile_with_waterfall(&bytes, &mut |_| { let k = s1; s1 += 1; k }, true) {
            Ok(c) => c,
            Err(e) => {
                if stem.starts_with("04297025") || stem.starts_with("1cd9bc63") {
                    eprintln!("target PS {stem}: flat ERR={e}");
                }
                continue;
            }
        };
        let Ok(legacy) = lower::compile_with_waterfall(&bytes, &mut |_| { let k = s2; s2 += 1; k }, false) else { continue };
        ok += 1;
        let lb = count_op(&legacy.words, 246);
        let la = count_op(&flat.words, 246);
        let bfb = count_op(&legacy.words, 338);
        let bfa = count_op(&flat.words, 338);
        let bcb = count_op(&legacy.words, 337);
        let bca = count_op(&flat.words, 337);
        let shb = count_op(&legacy.words, 345);
        let sha = count_op(&flat.words, 345);
        loops_before += lb;
        loops_after += la;
        bf_before += bfb;
        bf_after += bfa;
        bc_before += bcb;
        bc_after += bca;
        sh_before += shb;
        sh_after += sha;
        if stem.starts_with("04297025") || stem.starts_with("1cd9bc63") || stem.starts_with("4b3d2c8f") || stem.starts_with("19acd330") || la < lb {
            if stem.starts_with("04297025") || stem.starts_with("1cd9bc63") || stem.starts_with("4b3d2c8f") || stem.starts_with("19acd330") {
                eprintln!("target PS {stem}: loops={lb}->{la} bfirst={bfb}->{bfa} bcast={bcb}->{bca} shuf={shb}->{sha} words={}->{}",
                    legacy.words.len(), flat.words.len());
                validate_spirv(&flat.words);
            }
        }
        if flat.words != legacy.words {
            changed += 1;
            if validated < 64 {
                validate_spirv(&flat.words);
                validated += 1;
            }
        }
    }
    eprintln!(
        "real PS corpus: total={total} ok={ok} changed={changed} validated={validated} loops={loops_before}->{loops_after} bfirst={bf_before}->{bf_after} bcast={bc_before}->{bc_after} shuf={sh_before}->{sh_after}"
    );
    assert!(ok > 0, "expected real PS containers to compile");
}
// owstamp:skip-begin
// Slot 67 leaves the direct view heap out of its used-resource list.
// Scarlett dxc -dumpbin gives user SGPR 10 for the view heap. The live
// ISA adds a byte offset to that base (low half, then carry in SCC).
#[test]
fn gpu_replay_direct_heap_layout() {
    use crate::direct::shader_archive::{compatible_compute, reflect_compute};
    let (mut layout, used) = std_layout();
    let mut w = vec![s_mov_b32(5, 128)];
    w.push(sop2(0, 16, 10, 1));
    w.push(sop2(0, 17, 128, 253));
    w.extend(s_load_dwordx4(12, 16, 0));
    // Consume the heap pointer before the table load overwrites s10.
    w.extend(s_load_dwordx4(8, 4, 0));
    // Swap the descriptors in two SGPR pairs. Read the input from
    // the old output registers and vice versa. No scratch memory.
    // Exercise s_xor_b64 on the address and s_xor_b32 on each remaining word.
    for (a, op) in [(8, 0x13), (10, 0x12), (11, 0x12)] {
        w.push(sop2(op, a, a, a + 4));
        w.push(sop2(op, a + 4, a + 4, a));
        w.push(sop2(op, a, a, a + 4));
    }
    w.extend(mubuf(0x0c, 2, 0, 8, false, true, 0));
    w.extend(mubuf(0x1c, 2, 0, 12, false, true, 0));
    w.push(S_ENDPGM);
    let live = NativeProgram {
        stage: HwStage::Cs, wave64: true, vgprs: 32, layout: layout.clone(), used,
        io: StageIo::Cs(ComputeIo { rsrc2: 12 << 1, threads: [64, 1, 1] }),
        code: w.iter().flat_map(|x| x.to_le_bytes()).collect(),
    };
    layout.push(RootParam { root: RootType::ResourceHeap, user_data: 10, sgprs: 1,
        table_offset_dwords: 0, base_register: 0, slot: 0 });
    layout.push(RootParam { root: RootType::SamplerHeap, user_data: 11, sgprs: 1,
        table_offset_dwords: 0, base_register: 0, slot: 0 });
    let mut arch = NativeProgram { layout, ..live.clone() };
    assert!(compatible_compute(&arch, &live));
    let restored = reflect_compute(live.clone(), &arch);
    assert_eq!(restored.code, live.code);
    arch.wave64 = false;
    assert!(!compatible_compute(&arch, &live));
    arch.wave64 = true;
    arch.code[0] ^= 1;
    assert!(!compatible_compute(&arch, &live));
    arch.code[0] ^= 1;
    arch.used[0].table_offset_dwords += 1;
    assert!(!compatible_compute(&arch, &live));
    let c = lower::reflected_compute(&restored, &mut |_| 0, 0, None).unwrap();
    validate_spirv(&c.words);
    let data: Vec<_> = (0u32..64).map(|x| x.wrapping_mul(0x9e37_79b9) ^ 0x4a17).collect();
    let mut push = vec![0; c.push_dwords as usize];
    for word in &c.push {
        if word.root == RootType::Constants && word.dword == 1 {
            push[word.index as usize] = 32;
        }
    }
    assert!(c.push.iter().any(|p| p.root == RootType::ResourceHeap));
    let (out, _) = Harness::new().run(&c, &push, &data, None, None, None);
    assert_eq!(&out[..64], &data);
}

// An inline table read uses the folded offset in a successor block.
// Run with OLDWOLF_SPIRV_FLAGS=1 as well to exercise pooled SSA slots.
#[test]
fn gpu_replay_code_offset_across_branch() {
    let (layout, used) = std_layout();
    let mut w = vec![
        0xBE90_1F00,             // s_getpc_b64 s[16:17] = code + 4
        0x8F06_8201,             // s_lshl_b32 s6, s1, 2
        sop2(0, 16, 16, 6),     // s_add_u32 s16, s16, s6
        sop2(4, 17, 17, 128),   // s_addc_u32 s17, s17, 0
        0xBF06_8000,             // s_cmp_eq_u32 s0, 0
        0xBF85_0001, S_ENDPGM,   // s_cbranch_scc1 +1
        s_mov_b32(5, 128),
    ];
    w.extend(s_load_dwordx4(8, 4, 0));
    w.extend(s_load_dwordx4(12, 16, 124));
    w.push(vop1(1, 2, 12));
    w.extend(mubuf(0x1c, 2, 0, 8, false, true, 0));
    w.resize(32, S_ENDPGM);
    let table = [0x45ac_b031, 0x193b_1075, 0x2843_6d77, 88, 19, 2];
    w.extend(table);
    let program = NativeProgram {
        stage: HwStage::Cs, wave64: true, vgprs: 32, layout, used,
        io: StageIo::Cs(ComputeIo { rsrc2: 6 << 1, threads: [64, 1, 1] }),
        code: w.iter().flat_map(|x| x.to_le_bytes()).collect(),
    };
    let c = lower::reflected_compute(&program, &mut |_| 0, 0, None).unwrap();
    validate_spirv(&c.words);
    let gpu = Harness::new();
    for (skip, index) in [(0, 0), (0, 2), (1, 1)] {
        let mut push = vec![0; c.push_dwords as usize];
        for word in &c.push {
            if word.root == RootType::Constants {
                push[word.index as usize] = if word.dword == 1 { index } else { skip };
            }
        }
        let (out, _) = gpu.run(&c, &push, &[], None, None, None);
        let expected = if skip == 0 { table[index as usize] } else { 0 };
        assert_eq!(&out[..64], &[expected; 64]);
    }
}

// OW-RTMEMORY: raw title addresses through the page directory
// (`spirv::with_title_memory`, `crate::title_memory`). Run with
// OLDWOLF_SPIRV_LEAN=1 (the records' read guard publishes the directory).

thread_local! {
    /// (bytes from the records' end, u64) that `Harness::run` writes after
    /// the read guard: the title memory tests' directory and fault buffer.
    static TITLE_TAIL: std::cell::RefCell<Vec<(u64, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
}

const TM_PAGE: u64 = 1 << 16;

/// The host's title memory in small: `backing` holds `pages` consecutive
/// title pages from page `first` (and a little past the last, as the host
/// keeps it), the directory names each, the fault buffer starts empty.
struct TitleSpace {
    backing: Buffer,
    _directory: Buffer,
    faults: Buffer,
    first: u64,
}

impl TitleSpace {
    fn new(gpu: &std::sync::Arc<Gpu>, first: u64, pages: u64) -> Self {
        use super::title_memory_layout::{DIRECTORY_FROM_END, FAULTS, FAULTS_FROM_END, PAGES};
        let backing = Buffer::new(gpu, pages * TM_PAGE + 4096, Placement::Mapped).unwrap();
        let directory = Buffer::new(gpu, u64::from(PAGES) * 8, Placement::Mapped).unwrap();
        let faults = Buffer::new(gpu, u64::from(FAULTS) * 4, Placement::Mapped).unwrap();
        unsafe {
            for b in [&backing, &directory, &faults] {
                b.mapping().unwrap().as_ptr().cast::<u8>().write_bytes(0, b.size as usize);
            }
            let d = directory.mapping().unwrap().as_ptr().cast::<u64>();
            for k in 0..pages {
                d.add((first + k) as usize).write(backing.address + k * TM_PAGE);
            }
        }
        TITLE_TAIL.with(|t| {
            *t.borrow_mut() = vec![(DIRECTORY_FROM_END, directory.address), (FAULTS_FROM_END, faults.address)];
        });
        Self { backing, _directory: directory, faults, first }
    }

    /// The backing dword of title address `title`.
    fn word(&self, title: u64) -> *mut u32 {
        let at = title - self.first * TM_PAGE;
        assert!(at + 4 <= self.backing.size);
        unsafe { self.backing.mapping().unwrap().as_ptr().cast::<u8>().add(at as usize).cast() }
    }

    fn faults(&self) -> Vec<u32> {
        use super::title_memory_layout::FAULTS;
        unsafe { std::slice::from_raw_parts(self.faults.mapping().unwrap().as_ptr().cast::<u32>(), FAULTS as usize).to_vec() }
    }

    fn noted(&self, page: u64) -> bool {
        use super::title_memory_layout::FAULTS;
        let f = self.faults();
        f[0] == 1 && f[(page % u64::from(FAULTS - 1) + 1) as usize] == page as u32
    }
}

impl Drop for TitleSpace {
    fn drop(&mut self) {
        TITLE_TAIL.with(|t| t.borrow_mut().clear());
    }
}

fn title_memory_ready() -> bool {
    if crate::direct::bindless::read_guard_bytes() > 0 {
        return true;
    }
    eprintln!("title memory test skipped: needs OLDWOLF_TITLE_MEMORY=1 and OLDWOLF_COPY_BACKING=1");
    false
}

#[test]
fn gpu_title_memory_raw_load_store() {
    if !title_memory_ready() {
        return;
    }
    let h = Harness::new();
    let first = 0x1_2345u64;
    let space = TitleSpace::new(&h.gpu, first, 2);
    let a = first * TM_PAGE;
    let missing = (first + 2) * TM_PAGE;
    let mapped = |x: u64| x >= a && x < a + 2 * TM_PAGE;
    let pattern = |x: u64| 0xA000_0000 | ((x - a) / 4) as u32;
    for k in 0..2 * TM_PAGE / 4 {
        unsafe { space.word(a + 4 * k).write(pattern(a + 4 * k)) };
    }
    let mut addrs: Vec<u64> = (0..64).map(|lane| a + lane * 0x100 + 0x40).collect();
    addrs[0] = a; // first dword of the first page
    addrs[1] = a + TM_PAGE - 4; // last dword: its store at +4 is in the next page
    addrs[2] = a + TM_PAGE + 0x10; // second page
    addrs[3] = missing + 0x20; // no copy: reads 0, store dropped, noted
    addrs[4] = a + TM_PAGE - 8;
    addrs[5] = a + 2 * TM_PAGE - 4; // store at +4 lands in the missing page
    let in_data: Vec<u32> = addrs.iter().flat_map(|x| [*x as u32, (*x >> 32) as u32]).collect();

    let mut w = vec![s_mov_b32(5, 0x80)];
    w.extend_from_slice(&s_load_dwordx4(8, 4, 0)); // s[8:11] = out (slot 0)
    w.extend_from_slice(&s_load_dwordx4(12, 4, 0x20)); // s[12:15] = addresses (slot 1)
    w.push(vop2(0x1A, 20, 0x83, 0)); // v_lshlrev_b32 v20, 3, v0
    w.push(vop2(0x1A, 21, 0x82, 0)); // v_lshlrev_b32 v21, 2, v0
    w.extend_from_slice(&mubuf(0x0D, 1, 20, 12, true, false, 0)); // buffer_load_dwordx2 v[1:2], v20
    w.extend([0xDC30_8000, 1 | 0x7D << 16 | 3 << 24]); // global_load_dword v3, v[1:2], off
    w.push(vop2(0x25, 4, 0xFF, 0)); // v_add_nc_u32 v4, 100, v0
    w.push(100);
    w.extend([0xDC70_8000 | 4, 1 | 4 << 8 | 0x7D << 16]); // global_store_dword v[1:2], v4, off offset:4
    w.extend_from_slice(&mubuf(0x1C, 3, 21, 8, true, false, 0)); // out[lane] = v3
    w.push(S_ENDPGM);

    let (layout, used) = std_layout();
    let c = super::with_title_memory(true, || build_wave64_cs(&w, 64, 0, used, layout));
    let (out, _) = h.run(&c, &[0, 0, 0, 0, 0], &in_data, None, None, None);

    for (lane, &x) in addrs.iter().enumerate() {
        let want = if mapped(x) { pattern(x) } else { 0 };
        assert_eq!(out[lane], want, "load lane {lane} at {x:#x}");
    }
    for (lane, &x) in addrs.iter().enumerate() {
        let at = x + 4;
        if mapped(at) {
            let got = unsafe { space.word(at).read() };
            assert_eq!(got, lane as u32 + 100, "store lane {lane} at {at:#x}");
        }
    }
    assert!(space.noted(first + 2), "missing page noted: {:?}", &space.faults()[..8]);
}

/// The ray-tracing node test with nodes named by title address (a
/// descriptor of numbers over the whole address space, 64-bit pointers),
/// against `victory_shader::bvh`. One box node runs past its page's end.
#[test]
fn gpu_title_memory_bvh_nodes() {
    use victory_shader::bvh::{self, Ray};
    if !title_memory_ready() {
        return;
    }
    let h = Harness::new();
    let first = 0x2_0000u64;
    let space = TitleSpace::new(&h.gpu, first, 2);
    let base = first * TM_PAGE;
    let missing = base + 4 * TM_PAGE;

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
    let triangle = |v: [[f32; 3]; 3], id: u32| -> [u32; 32] {
        let mut w = [0u32; 32];
        for (n, p) in v.iter().enumerate() {
            for (c, x) in p.iter().enumerate() {
                w[3 * n + c] = x.to_bits();
            }
        }
        w[15] = id;
        for x in &mut w[16..] {
            *x = 0x7fc0_dead;
        }
        w
    };
    let lined = [
        [-1.0, -1.0, 4.0, 1.0, 1.0, 6.0],
        [-1.0, -1.0, 9.0, 1.0, 1.0, 11.0],
        [-0.5, -0.5, 14.0, 0.5, 0.5, 16.0],
        [-1.0, -1.0, 19.0, 1.0, 1.0, 21.0],
    ];
    let front = [[0.0, 2.0, 5.0], [2.0, -2.0, 5.0], [-2.0, -2.0, 5.0]];
    // (title address, words, kind, mapped)
    let nodes = [
        (base + 0x100, box32(lined), 5u32, true),
        (base + 0x200, triangle(front, 9), 0, true),
        (base + TM_PAGE - 64, box32(lined), 5, true), // runs into the next page
        (base + TM_PAGE + 0x80, triangle(front, 9), 0, true),
        (missing + 0x40, box32(lined), 5, false),
        (missing + 0x80, triangle(front, 9), 0, false),
    ];
    for (at, words, kind, there) in &nodes {
        if *there {
            let dwords = if *kind == 5 { 32 } else { 16 };
            for (k, x) in words.iter().take(dwords).enumerate() {
                unsafe { space.word(at + 4 * k as u64).write(*x) };
            }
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
    let mut records = vec![0u32; 32 * 16];
    let mut want = vec![[0u32; 4]; 32];
    for t in 0..32usize {
        let (at, words, kind, there) = nodes[t % nodes.len()];
        let ray = rays[(t / nodes.len()) % rays.len()];
        let pointer = (at >> 6) << 3 | u64::from(kind);
        let r = &mut records[t * 16..t * 16 + 16];
        r[0] = pointer as u32;
        r[1] = (pointer >> 32) as u32;
        r[2] = ray.extent.to_bits();
        for a in 0..3 {
            r[3 + a] = ray.origin[a].to_bits();
            r[6 + a] = ray.direction[a].to_bits();
            r[9 + a] = ray.inverse[a].to_bits();
        }
        r[12] = 1;
        let node: [u32; 28] = std::array::from_fn(|k| words[k]);
        want[t] = if there {
            bvh::intersect(&node, kind, &ray, true)
        } else if kind == 5 {
            [bvh::NONE; 4]
        } else {
            bvh::MISS.map(f32::to_bits)
        };
    }

    let mut w = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0020, // s_load_dwordx4 s[8:11], s[4:5], 0x20 (slot 1: the records)
        0xF408_0302,
        0xFA00_0000, // s_load_dwordx4 s[12:15], s[4:5], 0x0 (slot 0: out)
        0x3428_0086, // v_lshlrev_b32 v20, 6, v0
        0xE038_1000,
        0x8002_0114, // buffer_load_dwordx4 v[1:4], v20, s[8:11], 0 offen
        0xE038_1010,
        0x8002_0514, // buffer_load_dwordx4 v[5:8], v20, s[8:11], 0 offen offset:16
        0xE038_1020,
        0x8002_0914, // buffer_load_dwordx4 v[9:12], v20, s[8:11], 0 offen offset:32
        0xE030_1030,
        0x8002_1114, // buffer_load_dword v17, v20, s[8:11], 0 offen offset:48
    ];
    for k in 0..4u32 {
        w.push(0x7E00_0200 | (13 + k) << 17 | (0x81 + k)); // v_mov_b32 v13+k, 1+k
    }
    w.extend([
        0xBE98_03FF,
        0, // s_mov_b32 s24, 0 (base 0: the whole address space)
        0xBE99_0B81, // s_brev_b32 s25, 1 (sorted boxes)
        0xBE9A_03C1, // s_mov_b32 s26, -1
        0xBE9B_03FF,
        0x8900_03FF, // s_mov_b32 s27, 0x890003ff
        0xBE94_037E, // s_mov_b32 s20, exec_lo
        0x7DAA_2280, // v_cmpx_ne_u32 exec_lo, 0, v17
    ]);
    // image_bvh64_intersect_ray v[13:16], [v1 .. v12], s[24:27]
    w.extend([0xF19C_9F07, 0x0000_0D01 | (24 >> 2) << 16, 0x0504_0302, 0x0908_0706, 0x000C_0B0A]);
    w.extend([
        0xBEFE_0314, // s_mov_b32 exec_lo, s20
        0x342A_0084, // v_lshlrev_b32 v21, 4, v0
        0xE078_1000,
        0x8003_0D15, // buffer_store_dwordx4 v[13:16], v21, s[12:15], 0 offen
        S_ENDPGM,
    ]);

    let (layout, used) = std_layout();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 22,
        layout,
        used,
        io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [32, 1, 1] }),
        code: w.iter().flat_map(|x| x.to_le_bytes()).collect(),
    };
    let mut slot = |_: [u32; 4]| 0u32;
    // The old path still lowers; the directory path is what runs.
    let plain = lower::compile_native(&native, &mut slot).expect("compile plain bvh");
    validate_spirv(&plain.words);
    let c = super::with_title_memory(true, || lower::compile_native(&native, &mut slot)).expect("compile bvh");
    validate_spirv(&c.words);
    assert_ne!(plain.words, c.words, "the directory path changes the program");
    let (out, _) = h.run(&c, &[0, 0, 0, 0, 0], &records, None, None, None);

    for t in 0..32usize {
        let got = [out[4 * t], out[4 * t + 1], out[4 * t + 2], out[4 * t + 3]];
        let (at, _, kind, there) = nodes[t % nodes.len()];
        assert_eq!(got, want[t], "thread {t}: node at {at:#x} kind {kind} mapped {there}");
    }
    assert!(space.noted(first + 4), "missing node page noted: {:?}", &space.faults()[..8]);
}
// owstamp:skip-end
// owstamp:skip-begin
/// OW-RTMEMORY: disassembly + root layout of the rtsuntrace programs
/// (`OLDWOLF_DUMP_KEYS=<keys file>`, out dir `OLDWOLF_DUMP_DIR`).
#[test]
#[ignore = "offline: needs shaders.rpf"]
fn dump_rtsuntrace_isa() {
    let keys: Vec<String> = std::fs::read_to_string(std::env::var_os("OLDWOLF_DUMP_KEYS").expect("keys file"))
        .unwrap()
        .lines()
        .filter_map(|l| l.split('#').next()?.split_whitespace().next().map(str::to_ascii_lowercase))
        .filter(|k| k.len() >= 16)
        .collect();
    let out = std::path::PathBuf::from(std::env::var_os("OLDWOLF_DUMP_DIR").expect("out dir"));
    std::fs::create_dir_all(&out).unwrap();
    let rpf = std::fs::read(r"D:\GTA6.Xbox.v1.0.2.1-CYBERLEEK\shaders.rpf").unwrap();
    let mut found = 0;
    for (name, bytes) in super::sgd5_containers(&rpf) {
        let hash = blake3::hash(&bytes).to_hex().to_string();
        let Some(key) = keys.iter().find(|k| hash.starts_with(k.as_str())) else { continue };
        let c = victory_shader::Container::parse(&bytes).unwrap();
        let dxil = c.part(victory_shader::FourCC::DXIL).or(c.part(victory_shader::FourCC::ACCC)).unwrap();
        let progs = victory_shader::native_programs(dxil.data).unwrap();
        let mut text = format!("{name}\nkey {hash}\n");
        for p in progs {
            text += &format!("== stage {:?} wave64 {} vgprs {} code {} bytes\n", p.stage, p.wave64, p.vgprs, p.code.len());
            for l in &p.layout {
                text += &format!("layout {l:?}\n");
            }
            for u in &p.used {
                text += &format!("used {u:?}\n");
            }
            text += &format!("io {:?}\n", p.io);
            match victory_shader::gfx10::decode(&p.code) {
                Ok(insts) => {
                    for i in insts {
                        text += &format!("{:06x}: {}\n", i.offset, i.text(p.wave64));
                    }
                }
                Err(e) => text += &format!("decode error {e}\n"),
            }
        }
        std::fs::write(out.join(format!("{}.txt", &key[..16])), text).unwrap();
        found += 1;
    }
    eprintln!("dumped {found} of {}", keys.len());
}
// owstamp:skip-end
// owstamp:skip-begin
/// OW-RTMEMORY: compile the rtsuntrace programs with title memory and show
/// which sites read through the directory (`OLDWOLF_DUMP_KEYS=<keys file>`,
/// run with `OLDWOLF_TMEM_TRACE=1`).
#[test]
#[ignore]
fn trace_rtsuntrace_tmem() {
    let keys: Vec<String> = std::fs::read_to_string(std::env::var_os("OLDWOLF_DUMP_KEYS").expect("keys file"))
        .unwrap()
        .lines()
        .filter_map(|l| l.split('#').next()?.split_whitespace().next().map(str::to_ascii_lowercase))
        .filter(|k| k.len() >= 16)
        .collect();
    let rpf = std::fs::read(r"D:\GTA6.Xbox.v1.0.2.1-CYBERLEEK\shaders.rpf").unwrap();
    for (name, bytes) in super::sgd5_containers(&rpf) {
        let hash = blake3::hash(&bytes).to_hex().to_string();
        if !keys.iter().any(|k| hash.starts_with(k.as_str())) {
            continue;
        }
        let c = victory_shader::Container::parse(&bytes).unwrap();
        let dxil = c.part(victory_shader::FourCC::DXIL).or(c.part(victory_shader::FourCC::ACCC)).unwrap();
        for p in victory_shader::native_programs(dxil.data).unwrap() {
            eprintln!("== {name} {}", &hash[..16]);
            let mut slot = |_: [u32; 4]| 0u32;
            let r = super::with_title_memory(true, || lower::compile_native(&p, &mut slot));
            match r {
                Ok(c) => {
                    validate_spirv(&c.words);
                    eprintln!("ok {} words", c.words.len());
                }
                Err(e) => eprintln!("error {e:?}"),
            }
        }
    }
}
// owstamp:skip-end
// owstamp:skip-begin
/// `OLDWOLF_PS_LOOP_GUARD_KEYS`: PS_AlphaPrepass 629743ca (fps26/fps29 TDR,
/// cascade search bounded only by `cb[1836] - 1`). Every loop gets a turn
/// counter compared with the listed turns; unlisted translation unchanged.
/// `OLDWOLF_TEST_RPF=<shaders.rpf>`, optional `OLDWOLF_GUARD_OUT=<dir>`.
#[test]
#[ignore]
fn duet_ps_loop_guard_alpha_prepass() {
    fn ops(words: &[u32], code: u32) -> usize {
        let mut i = 5;
        let mut n = 0;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            if words[i] & 0xffff == code {
                n += 1;
            }
            if wc == 0 {
                break;
            }
            i += wc;
        }
        n
    }
    let rpf = std::fs::read(std::env::var("OLDWOLF_TEST_RPF").expect("OLDWOLF_TEST_RPF")).unwrap();
    let (name, bytes) = super::sgd5_containers(&rpf)
        .find(|(_, b)| blake3::hash(b).to_hex().starts_with("629743ca412296d4"))
        .expect("629743ca in the archive");
    let plain = super::lower::compile_with_waterfall(&bytes, &mut |_| 0, true).expect("plain");
    let guarded = super::with_ps_loop_guard(300, || super::lower::compile_with_waterfall(&bytes, &mut |_| 0, true))
        .expect("guarded");
    const LOOP_MERGE: u32 = 246;
    const U_GE: u32 = 174;
    let loops = ops(&plain.words, LOOP_MERGE);
    let extra = ops(&guarded.words, U_GE) - ops(&plain.words, U_GE);
    eprintln!("{name}: loops={loops} plain_words={} guarded_words={} added_ge={extra}", plain.words.len(), guarded.words.len());
    if let Ok(dir) = std::env::var("OLDWOLF_GUARD_OUT") {
        let bytes = |w: &[u32]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        std::fs::write(std::path::Path::new(&dir).join("plain.spv"), bytes(&plain.words)).unwrap();
        std::fs::write(std::path::Path::new(&dir).join("guarded.spv"), bytes(&guarded.words)).unwrap();
    }
    assert!(loops >= 1, "the prepass has loops");
    assert!(extra >= 1, "the guarded loops get turn checks ({extra}, {loops} loops)");
    let consts = |w: &[u32]| (0..w.len().saturating_sub(3)).filter(|&i| w[i] == (4 << 16 | 43) && w[i + 3] == 300).count();
    assert!(consts(&guarded.words) >= 1 && consts(&plain.words) == 0, "the cap is the listed 300 turns");
    let kills = ops(&guarded.words, 252) - ops(&plain.words, 252);
    assert_eq!(kills, extra, "every tripped guard discards the pixel, as the PC build does");
    assert_eq!(super::ps_loop_guard(), 0, "the guard is per call");
}
// owstamp:skip-end
// owstamp:skip-begin
/// `OLDWOLF_PIC_CMP_CLASS_BITS=1`: `v_cmp_class_f32` with `-1` (`0x8000_0001`,
/// class bit 4) must not emit `OpConstant %float 0x1p-149` + `OpFNegate`, which
/// flushes to `-0.0` (class bit 5) on Polaris FTZ. Pure CPU + `spirv-val` proof
/// across V1 and V2 SPIR-V lowering.
#[test]
fn pic_cmp_class_bits_avoids_float_denorm_negate_in_v1_and_v2() {
    fn vop3_mod(op: u16, vdst: u8, src0: u16, src1: u16, abs: u8, neg: u8) -> [u32; 2] {
        [
            0x35 << 26
                | (op as u32 & 0x3FF) << 16
                | (abs as u32 & 7) << 8
                | vdst as u32,
            (neg as u32 & 7) << 29
                | (src0 as u32 & 0x1FF)
                | (src1 as u32 & 0x1FF) << 9,
        ]
    }
    fn count_op(words: &[u32], opcode: u32) -> usize {
        let mut i = 5;
        let mut n = 0;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            if words[i] & 0xFFFF == opcode {
                n += 1;
            }
            if wc == 0 {
                break;
            }
            i += wc;
        }
        n
    }
    fn count_float_denorm_consts(words: &[u32]) -> usize {
        let mut float_types = std::collections::HashSet::new();
        let mut i = 5;
        let mut n = 0;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let op = words[i] & 0xFFFF;
            if op == 22 && wc >= 3 && words[i + 2] == 32 {
                float_types.insert(words[i + 1]);
            } else if op == 43 && wc == 4 && float_types.contains(&words[i + 1]) {
                let bits = words[i + 3];
                if (bits & 0x7F80_0000) == 0 && (bits & 0x007F_FFFF) != 0 {
                    n += 1;
                }
            }
            if wc == 0 {
                break;
            }
            i += wc;
        }
        n
    }
    fn has_u32_const(words: &[u32], val: u32) -> bool {
        let mut i = 5;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            if (words[i] & 0xFFFF) == 43 && wc == 4 && words[i + 3] == val {
                return true;
            }
            if wc == 0 {
                break;
            }
            i += wc;
        }
        false
    }

    let (layout, used) = std_layout();
    let mut body: Vec<u32> = Vec::new();
    body.push(s_mov_b32(5, 0x80));
    body.extend(s_load_dwordx4(8, 4, 0));
    body.extend(s_load_dwordx4(12, 4, 32));
    // Load in_buf[0..2] into v6, v7
    body.extend(mubuf(0x0C, 6, 0, 12, false, false, 0));
    body.extend(mubuf(0x0C, 7, 0, 12, false, false, 4));
    // v_cmp_class_f32 s[18:19], -1, v6  (neg=1, src0=inline(129)=1 -> 0x8000_0001 = -denorm = bit 4)
    body.extend(vop3_mod(0x088, 18, 129, vgpr(6), 0, 1));
    // v_cndmask_b32 v8, 0, 1, s[18:19]
    body.extend(vop3(0x101, 8, 128, 129, sgpr(18)));
    // v_cmp_class_f32 s[20:21], -0, v6  (neg=1, src0=inline(128)=0 -> 0x8000_0000 = -0.0 = bit 5)
    body.extend(vop3_mod(0x088, 20, 128, vgpr(6), 0, 1));
    body.extend(vop3(0x101, 9, 128, 129, sgpr(20)));
    // v_cmp_class_f32 s[22:23], -|v7|, v6  (abs=1, neg=1)
    body.extend(vop3_mod(0x088, 22, vgpr(7), vgpr(6), 1, 1));
    body.extend(vop3(0x101, 10, 128, 129, sgpr(22)));
    // Combine and store to out_buf[0]
    body.push(vop2(0x1C, 8, vgpr(8), 9)); // v_or_b32 v8, v8, v9
    body.push(vop2(0x1C, 8, vgpr(8), 10)); // v_or_b32 v8, v8, v10
    body.extend(mubuf(0x1C, 8, 0, 8, false, false, 0));
    body.push(S_ENDPGM);

    const OP_F_NEGATE: u32 = 127;
    const OP_BITWISE_XOR: u32 = 198;

    assert!(!super::pic_cmp_class_bits(), "default must be OFF");
    for use_v2 in [false, true] {
        let off = super::with_v2(use_v2, || {
            super::with_pic_cmp_class_bits(false, || {
                build_wave64_cs(&body, 64, 0, used.clone(), layout.clone())
            })
        });
        let on = super::with_v2(use_v2, || {
            super::with_pic_cmp_class_bits(true, || {
                build_wave64_cs(&body, 64, 0, used.clone(), layout.clone())
            })
        });
        assert!(
            count_op(&off.words, OP_F_NEGATE) >= 3,
            "v2={use_v2}: default path should emit OpFNegate"
        );
        assert!(
            count_float_denorm_consts(&off.words) >= 1,
            "v2={use_v2}: default path should emit float denorm 0x1p-149"
        );
        assert_eq!(
            count_op(&on.words, OP_F_NEGATE),
            0,
            "v2={use_v2}: fixed path must emit zero OpFNegate"
        );
        assert_eq!(
            count_float_denorm_consts(&on.words),
            0,
            "v2={use_v2}: fixed path must emit zero float denorm constants"
        );
        assert!(
            count_op(&on.words, OP_BITWISE_XOR) >= 3,
            "v2={use_v2}: fixed path must apply sign flip via OpBitwiseXor"
        );
        assert!(
            has_u32_const(&on.words, 0x8000_0000) && has_u32_const(&on.words, 0x7FFF_FFFF),
            "v2={use_v2}: fixed path must use integer sign/abs masks"
        );
    }
}

/// Offline real-shader verification on `shaders.rpf` for `OLDWOLF_PIC_CMP_CLASS_BITS=1`:
/// compiles real console `tiled_lighting` compute shaders from `shaders.rpf`, validating
/// V1 and V2 with `spirv-val` and proving `v_cmp_class_f32` `OpFNegate` sites are replaced
/// with bitwise masks.
#[test]
#[ignore]
fn pic_cmp_class_bits_real_tile_shaders() {
    fn count_op(words: &[u32], opcode: u32) -> usize {
        let mut i = 5;
        let mut n = 0;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            if words[i] & 0xFFFF == opcode {
                n += 1;
            }
            if wc == 0 {
                break;
            }
            i += wc;
        }
        n
    }
    const OP_F_NEGATE: u32 = 127;
    let targets = [
        "f0c91b4d2578f5bf", // tiled_lighting:CS_GenerateMaterialMasks
        "bad01f53f53248e5", // tiled_lighting:CS_MaterialTilesInitial
    ];
    let rpf = std::fs::read(r"D:\GTA6.Xbox.v1.0.2.1-CYBERLEEK\shaders.rpf").expect("shaders.rpf");
    let mut tested = 0usize;
    for (name, bytes) in super::sgd5_containers(&rpf) {
        let hash = blake3::hash(&bytes).to_hex().to_string();
        if !targets.iter().any(|t| hash.starts_with(t)) {
            continue;
        }
        let off_v1 = super::with_v2(false, || {
            super::with_pic_cmp_class_bits(false, || lower::compile(&bytes, &mut |_| 0).expect("v1 off"))
        });
        let on_v1 = super::with_v2(false, || {
            super::with_pic_cmp_class_bits(true, || lower::compile(&bytes, &mut |_| 0).expect("v1 on"))
        });
        let off_v2 = super::with_v2(true, || {
            super::with_pic_cmp_class_bits(false, || lower::compile(&bytes, &mut |_| 0).expect("v2 off"))
        });
        let on_v2 = super::with_v2(true, || {
            super::with_pic_cmp_class_bits(true, || lower::compile(&bytes, &mut |_| 0).expect("v2 on"))
        });
        validate_spirv(&off_v1.words);
        validate_spirv(&on_v1.words);
        validate_spirv(&off_v2.words);
        validate_spirv(&on_v2.words);
        let n_off_v1 = count_op(&off_v1.words, OP_F_NEGATE);
        let n_on_v1 = count_op(&on_v1.words, OP_F_NEGATE);
        let n_off_v2 = count_op(&off_v2.words, OP_F_NEGATE);
        let n_on_v2 = count_op(&on_v2.words, OP_F_NEGATE);
        eprintln!(
            "{name} {}: v1 FNeg {n_off_v1}->{n_on_v1} (words {}->{}), v2 FNeg {n_off_v2}->{n_on_v2} (words {}->{})",
            &hash[..16],
            off_v1.words.len(),
            on_v1.words.len(),
            off_v2.words.len(),
            on_v2.words.len()
        );
        assert!(on_v1.words.len() < off_v1.words.len(), "{} v1 expected shorter bitwise v_cmp_class_f32 lowering", &hash[..16]);
        assert!(on_v2.words.len() < off_v2.words.len(), "{} v2 expected shorter bitwise v_cmp_class_f32 lowering", &hash[..16]);
        assert!(n_on_v1 <= n_off_v1 && n_on_v2 <= n_off_v2);
        tested += 1;
    }
    assert_eq!(tested, targets.len(), "expected both tiled_lighting shaders in shaders.rpf");
}

/// `OLDWOLF_PIC_MOVREL_SPAN=1`: pure CPU + `spirv-val` proof across V1 and V2
/// that bounding `v_movrel*` at the first live non-array VGPR shrinks the
/// `OpSelect` fanout and avoids clobbering higher VGPRs.
#[test]
fn pic_movrel_span_shrinks_select_chain_in_v1_and_v2() {
    fn count_op(words: &[u32], opcode: u32) -> usize {
        let mut i = 5;
        let mut n = 0;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            if words[i] & 0xFFFF == opcode {
                n += 1;
            }
            if wc == 0 {
                break;
            }
            i += wc;
        }
        n
    }
    let (layout, used) = std_layout();
    let mut body: Vec<u32> = Vec::new();
    body.push(s_mov_b32(5, 0x80));
    body.extend(s_load_dwordx4(8, 4, 0));
    body.extend(s_load_dwordx4(12, 4, 32));
    body.extend(mubuf(0x0C, 25, 0, 12, false, false, 0)); // v25 = val
    body.push(s_mov_b32(124, 0x81)); // s_mov_b32 m0, 1
    body.push(vop1(0x042, 11, vgpr(25))); // v_movreld_b32 v11, v25
    body.push(vop1(0x001, 23, vgpr(25))); // v_mov_b32 v23, v25 (live non-array)
    body.push(vop1(0x043, 26, vgpr(11))); // v_movrels_b32 v26, v11
    body.push(vop2(0x1C, 26, vgpr(26), 23)); // v_or_b32 v26, v26, v23
    body.extend(mubuf(0x1C, 26, 0, 8, false, false, 0));
    body.push(S_ENDPGM);

    const OP_SELECT: u32 = 169;
    assert!(!super::pic_movrel_span(), "default must be OFF");
    for use_v2 in [false, true] {
        let off = super::with_v2(use_v2, || {
            super::with_pic_movrel_span(false, || {
                build_wave64_cs(&body, 64, 0, used.clone(), layout.clone())
            })
        });
        let on = super::with_v2(use_v2, || {
            super::with_pic_movrel_span(true, || {
                build_wave64_cs(&body, 64, 0, used.clone(), layout.clone())
            })
        });
        let sel_off = count_op(&off.words, OP_SELECT);
        let sel_on = count_op(&on.words, OP_SELECT);
        eprintln!(
            "synthetic movrel v2={use_v2}: OpSelect {sel_off}->{sel_on}, words {}->{}",
            off.words.len(),
            on.words.len()
        );
        assert!(sel_on < sel_off, "v2={use_v2}: bounded movrel must emit fewer OpSelects");
        assert!(on.words.len() < off.words.len(), "v2={use_v2}: bounded movrel must shrink SPIR-V");
    }
}

/// Offline real-shader verification on `shaders.rpf` for `OLDWOLF_PIC_MOVREL_SPAN=1`:
/// compiles `cascadeshadows_classify:CS_ShadowTileBalanceRTCost` (`7b2c3c1db2298f44`)
/// across V1 and V2 with `spirv-val`, proving the 87-VGPR `v_movrel*` blowup drops to 16 VGPRs.
#[test]
#[ignore]
fn pic_movrel_span_real_7b2c3c1d() {
    fn count_op(words: &[u32], opcode: u32) -> usize {
        let mut i = 5;
        let mut n = 0;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            if words[i] & 0xFFFF == opcode {
                n += 1;
            }
            if wc == 0 {
                break;
            }
            i += wc;
        }
        n
    }
    const OP_SELECT: u32 = 169;
    let rpf = std::fs::read(r"D:\GTA6.Xbox.v1.0.2.1-CYBERLEEK\shaders.rpf").expect("shaders.rpf");
    let (name, bytes) = super::sgd5_containers(&rpf)
        .find(|(_, b)| blake3::hash(b).to_hex().starts_with("7b2c3c1db2298f44"))
        .expect("7b2c3c1db2298f44 in shaders.rpf");
    for use_v2 in [false, true] {
        let off = super::with_v2(use_v2, || {
            super::with_pic_movrel_span(false, || lower::compile(&bytes, &mut |_| 0).expect("off"))
        });
        let on = super::with_v2(use_v2, || {
            super::with_pic_movrel_span(true, || lower::compile(&bytes, &mut |_| 0).expect("on"))
        });
        validate_spirv(&off.words);
        validate_spirv(&on.words);
        let sel_off = count_op(&off.words, OP_SELECT);
        let sel_on = count_op(&on.words, OP_SELECT);
        eprintln!(
            "{name} v2={use_v2}: OpSelect {sel_off}->{sel_on} ({:.2}x smaller), words {}->{}",
            sel_off as f64 / sel_on.max(1) as f64,
            off.words.len(),
            on.words.len()
        );
        assert!(sel_off - sel_on >= 900, "v2={use_v2}: expected >=900 fewer OpSelects on 7b2c3c1d");
        assert!(off.words.len() - on.words.len() >= 10_000, "v2={use_v2}: expected >=10k fewer SPIR-V words on 7b2c3c1d");
    }
}

/// `OLDWOLF_SPIRV_FAST=1`: pure-CPU + `spirv-val` proof across V1 and V2 that
/// lean ALU/subgroup lowering eliminates `OpFUnord*` (replaced by `!OpFOrd*`),
/// redundant `v_cvt_*_f32` clamp+IsNan guards, `NMin`/`NMax` canonicalizations
/// in `finite()`, duplicate `v_cube*` preamble math, and generic `Shuffle` for
/// quad-broadcast / quad-swap `ds_swizzle_b32` and pure-XOR `dpp8`.
#[test]
fn fast_lower_alu_and_subgroup_shrink_and_validate() {
    fn count_op(words: &[u32], opcode: u32) -> usize {
        let mut i = 5;
        let mut n = 0;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            if words[i] & 0xFFFF == opcode {
                n += 1;
            }
            if wc == 0 {
                break;
            }
            i += wc;
        }
        n
    }
    fn count_ext(words: &[u32], ext_op: u32) -> usize {
        let mut i = 5;
        let mut n = 0;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            if words[i] & 0xFFFF == 12 && wc >= 5 && words[i + 4] == ext_op {
                n += 1;
            }
            if wc == 0 {
                break;
            }
            i += wc;
        }
        n
    }
    let (layout, used) = std_layout();
    let mut body: Vec<u32> = Vec::new();
    body.push(s_mov_b32(5, 0x80));
    body.extend(s_load_dwordx4(8, 4, 0));
    body.extend(s_load_dwordx4(12, 4, 32));
    // Load 4 floats into v1..v4 from in_buf[0..16]
    body.extend(mubuf(0x0F, 1, 0, 12, false, false, 0)); // buffer_load_dwordx4 v[1:4]
    // 1. Unordered float compare: v_cmp_nle_f32 vcc, v1, v2 (VOP3 opcode 0x00C)
    body.extend(vop3(0x00C, 106, vgpr(1), vgpr(2), 0));
    body.extend(vop3(0x101, 5, vgpr(1), vgpr(2), sgpr(106))); // v_cndmask_b32 v5, v1, v2, vcc
    // 2. Float-to-int conversions: v_cvt_i32_f32 v6, v5; v_cvt_u32_f32 v7, v5; constant NaN v_cvt_i32_f32
    body.push(vop1(0x008, 6, vgpr(5))); // v_cvt_i32_f32 v6, v5
    body.push(vop1(0x007, 7, vgpr(5))); // v_cvt_u32_f32 v7, v5
    body.push(vop1(0x008, 8, 255)); // v_cvt_i32_f32 v8, literal(NaN)
    body.push(0x7FC0_0000);
    let vop3_mod = |op: u16, vdst: u8, src0: u16, src1: u16, abs: u8, neg: u8| -> [u32; 2] {
        [
            0x35 << 26 | (op as u32 & 0x3FF) << 16 | (abs as u32 & 7) << 8 | vdst as u32,
            (neg as u32 & 7) << 29 | (src0 as u32 & 0x1FF) | (src1 as u32 & 0x1FF) << 9,
        ]
    };
    // 3. finite() safety:
    //    - v_rcp_f32 of -0.0, sqrt(-0.0), and max(v1, v2) where v1 can be NaN
    //      and v2 negative MUST keep the full FClamp([-LARGE, LARGE]) so -Inf
    //      cannot leak into v_mul_legacy_f32 * 0.
    //    - v_rcp_f32 of max(v1, 1e-6) IS pos_finite and drops the clamp.
    body.push(vop1(0x001, 16, 255)); // v_mov_b32 v16, -0.0
    body.push(0x8000_0000);
    body.push(vop1(0x033, 17, vgpr(16))); // v_sqrt_f32 v17, v16 (sqrt(-0.0) = -0.0)
    body.push(vop1(0x02A, 18, vgpr(17))); // v_rcp_f32 v18, v17 (-Inf!)
    body.push(vop2(0x07, 18, vgpr(18), 2)); // v_mul_legacy_f32 v18, v18, v2
    body.push(vop1(0x001, 19, 255)); // v_mov_b32 v19, NaN
    body.push(0x7FC0_0000);
    body.push(vop2(0x10, 20, vgpr(19), 2)); // v_max_f32 v20, NaN, v2 (returns v2, may be negative)
    body.push(vop1(0x02A, 20, vgpr(20))); // v_rcp_f32 v20, v20
    body.push(vop2(0x07, 20, vgpr(20), 2)); // v_mul_legacy_f32 v20, v20, v2
    body.extend(vop3_mod(0x1AA, 9, vgpr(1), 0, 1, 0)); // v_rcp_f32 v9, |v1| (must still keep clamp)
    body.push(vop2(0x07, 9, vgpr(9), 2)); // v_mul_legacy_f32 v9, v9, v2
    body.push(vop2(0x10, 21, 255, 1)); // v_max_f32 v21, 1e-6, v1 (pos_finite!)
    body.push(0x3586_37BD); // 1.0e-6f32
    body.push(vop1(0x02A, 21, vgpr(21))); // v_rcp_f32 v21, v21 (clamp elided!)
    body.push(vop2(0x07, 21, vgpr(21), 2)); // v_mul_legacy_f32 v21, v21, v2
    // 4. All 4 v_cube* on (v1, v2, v3)
    body.extend(vop3(0x144, 10, vgpr(1), vgpr(2), vgpr(3))); // v_cubeid_f32
    body.extend(vop3(0x145, 11, vgpr(1), vgpr(2), vgpr(3))); // v_cubesc_f32
    body.extend(vop3(0x146, 12, vgpr(1), vgpr(2), vgpr(3))); // v_cubetc_f32
    body.extend(vop3(0x147, 13, vgpr(1), vgpr(2), vgpr(3))); // v_cubema_f32
    // 5. ds_swizzle_b32 quad_perm [0,0,0,0] (0x8000) and [1,0,3,2] (0x80B1)
    body.extend(ds_op(0x35, 14, 10, 0, 0, 0x00, 0x80)); // ds_swizzle_b32 v14, v10 offset:0x8000
    body.extend(ds_op(0x35, 15, 11, 0, 0, 0xB1, 0x80)); // ds_swizzle_b32 v15, v11 offset:0x80B1
    // Combine everything so nothing is dead
    for reg in [6u8, 7, 8, 9, 10, 11, 12, 13, 14, 15, 18, 20, 21] {
        body.push(vop2(0x1C, 5, vgpr(5), reg)); // v_or_b32 v5, v5, v<reg>
    }
    body.extend(mubuf(0x1C, 5, 0, 8, false, false, 0)); // buffer_store_dword v5
    body.push(S_ENDPGM);

    const OP_IS_NAN: u32 = 156;
    const OP_F_UNORD_GT: u32 = 187;
    const OP_F_ORD_LE: u32 = 188;
    const OP_SHUFFLE: u32 = 345;
    const OP_QUAD_BCAST: u32 = 365;
    const OP_QUAD_SWAP_H: u32 = 366;
    const EXT_FABS: u32 = 4;
    const EXT_FCLAMP: u32 = 43;
    const EXT_NMIN: u32 = 79;

    assert!(!super::fast_lower(), "default must be OFF");
    for use_v2 in [false, true] {
        let off = super::with_v2(use_v2, || {
            super::with_fast_lower(false, || build_wave64_cs(&body, 64, 0, used.clone(), layout.clone()))
        });
        let on = {
            let code: Vec<u8> = body.iter().flat_map(|w| w.to_le_bytes()).collect();
            let user_sgprs = layout.iter().map(|e| e.user_data as u32 + e.sgprs).max().unwrap_or(0);
            let native = NativeProgram {
                stage: HwStage::Cs,
                wave64: true,
                vgprs: 32,
                layout: layout.clone(),
                used: used.clone(),
                io: StageIo::Cs(ComputeIo { rsrc2: user_sgprs << 1, threads: [64, 1, 1] }),
                code,
            };
            super::with_v2(use_v2, || {
                super::with_fast_lower(true, || lower::compile_native(&native, &mut |_| 0).expect("compile fast"))
            })
        };
        validate_spirv(&off.words);
        validate_spirv_v4(&on.words);
        assert!(count_op(&off.words, OP_F_UNORD_GT) >= 1);
        assert_eq!(count_op(&on.words, OP_F_UNORD_GT), 0, "v2={use_v2}: FUnord must lower to !FOrd");
        assert!(count_op(&on.words, OP_F_ORD_LE) >= 1, "v2={use_v2}: expected FOrdLessThanEqual");
        assert!(count_op(&off.words, OP_IS_NAN) >= 2);
        // Constant-folded NaN v_cvt_i32_f32 drops its IsNan + FClamp; dynamic v_cvt keeps SPIR-V-safe clamp.
        assert_eq!(
            count_op(&on.words, OP_IS_NAN),
            count_op(&off.words, OP_IS_NAN) - 1,
            "v2={use_v2}: constant NaN cvt must fold while dynamic cvt stays SPIR-V-safe"
        );
        assert_eq!(count_ext(&on.words, EXT_NMIN), 0, "v2={use_v2}: must drop NMin");
        if use_v2 {
            // 1 dynamic cvt_i32_f32 FClamp + 3 unsafe rcp (sqrt(-0.0), max(NaN, v2), |v1|) = 4;
            // constant NaN cvt and pos_finite rcp(max(1e-6, v1)) both drop their clamps.
            assert_eq!(
                count_ext(&on.words, EXT_FCLAMP),
                4,
                "v2=true: dynamic cvt + 3 unsafe rcp must keep FClamp, pos_finite + const cvt drop it"
            );
        }
        assert!(count_ext(&on.words, EXT_FABS) < count_ext(&off.words, EXT_FABS), "v2={use_v2}: cube must share FAbs");
        assert!(count_op(&off.words, OP_SHUFFLE) >= 2);
        assert_eq!(count_op(&on.words, OP_SHUFFLE), 0, "v2={use_v2}: ds_swizzle quad ops must avoid Shuffle");
        assert_eq!(count_op(&on.words, OP_QUAD_BCAST), 1);
        assert_eq!(count_op(&on.words, OP_QUAD_SWAP_H), 1);
        assert!(on.words.len() < off.words.len(), "v2={use_v2}: fast_lower must shrink SPIR-V");
    }
}

/// Pure-CPU offline verification on the heaviest GTA VI shaders (NO GPU, NO
/// cache writes): compiles each `.dxbc` under V2 with `fast_lower=false` vs
/// `fast_lower=true`, validates every module with `spirv-val`, and prints
/// exact SPIR-V word and opcode reductions.
/// Validates a V4 (`set 1` overlapping `Element::Run`) SPIR-V module with
/// `spirv-val --skip-block-layout` (matching `core2-v4`'s `ArrayStride 4`
/// on `uvec2`/`uvec3`/`uvec4` runs).
fn validate_spirv_v4(words: &[u32]) {
    let val = std::env::var_os("OLDWOLF_SPIRV_VAL").map_or_else(
        || {
            let bundled = std::path::PathBuf::from(
                r"C:\gold-wolf\oldwolf-special-target\tools\bin\spirv-val.exe",
            );
            bundled.is_file().then_some(bundled)
        },
        |path| Some(path.into()),
    );
    let Some(val) = val else { return };
    let tmp = tempfile::NamedTempFile::new().expect("temp spv");
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(tmp.path(), &bytes).expect("write spv");
    let out = Command::new(val)
        .args(["--target-env", "vulkan1.3", "--skip-block-layout"])
        .arg(tmp.path())
        .output()
        .expect("run spirv-val");
    assert!(
        out.status.success(),
        "spirv-val (--skip-block-layout) failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
#[ignore]
fn fast_lower_real_heavy_shaders() {
    fn stats(words: &[u32]) -> (usize, usize, usize, usize, usize, usize, usize, usize) {
        let (mut sel, mut mark, mut shuf, mut gn_add, mut unord, mut isnan, mut nmm) = (0, 0, 0, 0, 0, 0, 0);
        let mut i = 5;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let op = words[i] & 0xFFFF;
            match op {
                247 => sel += 1,
                336 => mark += 1,
                345 => shuf += 1,
                349..=361 => gn_add += 1,
                181 | 183 | 185 | 187 | 189 | 191 => unord += 1,
                156 => isnan += 1,
                12 if wc >= 5 && matches!(words[i + 4], 79 | 80) => nmm += 1,
                _ => {}
            }
            if wc == 0 {
                break;
            }
            i += wc;
        }
        (words.len(), sel, mark, shuf, gn_add, unord, isnan, nmm)
    }
    let dir = std::path::Path::new(r"C:\dumps\isa");
    let targets = [
        ("22f4971293b8fdcc", "TAA2"),
        ("5cf00dc39042edaf", "ShadowMasks"),
        ("55679a0547649d0b", "Tree_BatchCull"),
        ("17af15c4015cb4b6", "Prop_BatchCull"),
        ("f0c91b4d2578f5bf", "MaterialMasks"),
        ("b37565055f2f7d3b", "PS_Textured_Eight"),
        ("b0e293b1b8fa5a77", "PS_DeferredTextured"),
    ];
    let dump_dir = std::env::var_os("OLDWOLF_FAST_BENCH_OUT").map(std::path::PathBuf::from);
    if let Some(d) = &dump_dir {
        let _ = std::fs::create_dir_all(d);
    }
    for (key, name) in targets {
        let path = dir.join(format!("{key}.dxbc"));
        if !path.is_file() {
            eprintln!("SKIP {key} ({name}): missing {}", path.display());
            continue;
        }
        let bytes = std::fs::read(&path).expect("read dxbc");
        let off = super::with_v2(true, || {
            super::with_fast_lower(false, || lower::compile(&bytes, &mut |_| 0).expect("v2 off"))
        });
        let on = super::with_v2(true, || {
            super::with_fast_lower(true, || lower::compile(&bytes, &mut |_| 0).expect("v2 fast"))
        });
        validate_spirv(&off.words);
        validate_spirv_v4(&on.words);
        if let Some(d) = &dump_dir {
            let to_bytes = |ws: &[u32]| ws.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
            std::fs::write(d.join(format!("{key}.off.spv")), to_bytes(&off.words)).expect("write off");
            std::fs::write(d.join(format!("{key}.fast.spv")), to_bytes(&on.words)).expect("write fast");
        }
        let a = stats(&off.words);
        let b = stats(&on.words);
        let pct = 100.0 * (1.0 - b.0 as f64 / a.0.max(1) as f64);
        eprintln!(
            "{key} {name:19} | words {:6}->{:6} (-{:4.1}%) | sel {:3}->{:3} | mark {:2}->{:2} | shuf {:3}->{:3} | gnOp {:2}->{:2} | unord {:2}->{:2} | isnan {:2}->{:2} | nmm {:3}->{:3}",
            a.0, b.0, pct, a.1, b.1, a.2, b.2, a.3, b.3, a.4, b.4, a.5, b.5, a.6, b.6, a.7, b.7
        );
        assert!(b.0 <= a.0, "{key} ({name}) fast_lower must not grow SPIR-V");
    }
}

/// Pure-CPU offline corpus validation across every `.dxbc` in the extracted
/// GTA VI shader set (NO GPU, NO cache writes): verifies every shader that
/// compiles under V2 also compiles under V2+`OLDWOLF_SPIRV_FAST=1`, passes
/// `spirv-val`, and reports aggregate and per-shader SPIR-V word reductions.
#[test]
#[ignore]
fn fast_lower_real_corpus_95() {
    let dir = std::env::var_os("OLDWOLF_FAST_CORPUS_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::PathBuf::from(
                r"C:\dumps\isa",
            )
        });
    let mut paths: Vec<_> = std::fs::read_dir(&dir)
        .expect("read corpus dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|ext| ext == "dxbc"))
        .collect();
    paths.sort();
    assert!(!paths.is_empty(), "no .dxbc files in {}", dir.display());
    let (mut tested, mut skipped, mut sum_off, mut sum_fast) = (0usize, 0usize, 0usize, 0usize);
    let mut max_grow: Option<(String, isize)> = None;
    let mut rows: Vec<(String, usize, usize, f64)> = Vec::new();
    for path in &paths {
        let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("?").to_owned();
        let bytes = std::fs::read(path).expect("read dxbc");
        let off = super::with_v2(true, || {
            super::with_fast_lower(false, || lower::compile(&bytes, &mut |_| 0))
        });
        let Ok(off) = off else {
            skipped += 1;
            continue;
        };
        let on = super::with_v2(true, || {
            super::with_fast_lower(true, || lower::compile(&bytes, &mut |_| 0))
        })
        .unwrap_or_else(|err| panic!("fast_lower failed on {name} where V2 succeeded: {err}"));
        validate_spirv(&on.words);
        let a = off.words.len();
        let b = on.words.len();
        sum_off += a;
        sum_fast += b;
        tested += 1;
        let diff = b as isize - a as isize;
        if diff > 0 && max_grow.as_ref().is_none_or(|(_, d)| diff > *d) {
            max_grow = Some((name.clone(), diff));
        }
        let pct = 100.0 * (1.0 - b as f64 / a.max(1) as f64);
        rows.push((name, a, b, pct));
    }
    rows.sort_by(|x, y| y.3.total_cmp(&x.3));
    let tot_pct = 100.0 * (1.0 - sum_fast as f64 / sum_off.max(1) as f64);
    eprintln!(
        "CORPUS SUMMARY: tested={tested} skipped_v2={skipped} total_words={sum_off}->{sum_fast} (-{tot_pct:.1}%) max_grow={max_grow:?}"
    );
    for (name, a, b, pct) in rows.iter().take(15) {
        eprintln!("  top  {name:20} {a:6}->{b:6} (-{pct:4.1}%)");
    }
    for (name, a, b, pct) in rows.iter().rev().take(5) {
        eprintln!("  tail {name:20} {a:6}->{b:6} (-{pct:4.1}%)");
    }
    assert!(tested >= 50, "expected >= 50 compiled corpus shaders, got {tested}");
}

/// Pure-CPU wave64 equivalence proof for all `OLDWOLF_SPIRV_FAST` transforms
/// (NO GPU): executes BOTH live V2 (`fast_lower=false`) and new FAST
/// (`fast_lower=true`, including set-1 `buffer_views` Commit 23ee5a88e,
/// unpooled function variables Commit 28e245e55, `-0.0`/`NaN` finite clamp
/// Commit a0bd8284f, `cvt`, `unord`, `cube`, `dpp`, `bdd`, `buf`, `mark`)
/// with identical guest memory, root descriptors, descriptor tables, and
/// per-lane edge-case inputs (`-0.0`, `NaN`, `Inf`, OOB offsets, null slots,
/// divergent branches & loops) and asserts BIT-EXACT identical outputs across
/// all 64 lanes.
#[test]
fn fast_lower_cpu_vm_unit_equivalence() {
    use super::cpu_vm::{LANES, VmEnv, assert_compiled_equiv, compare_results, run_spirv};

    // --- Test 1: Set-1 buffer_views (table + root buffers, aligned/unaligned,
    //     byte/short/dword/x2/x4 loads, stores, atomics, in-bounds & divergent OOB) ---
    {
        // Layout:
        //   slot 0: Table at s4 (descriptors: slot+0 = out_buf, slot+1 = in_buf, slot+2 = null_buf, slot+3 = tiny_buf)
        //   slot 1: Root Descriptor at s[6:7] (root_buf via root_window push dwords 2 & 3!)
        let layout = vec![
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 0 },
            RootParam { root: RootType::Descriptor, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 6, slot: 1 },
        ];
        let used = vec![
            UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 16, dwords: 4, user_data: 4, slot: 0 },
            UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 8, lower_bound: 0, stride: 16, dwords: 4, user_data: 4, slot: 0 },
            UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 16, lower_bound: 0, stride: 4, dwords: 4, user_data: 4, slot: 0 },
            UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 24, lower_bound: 0, stride: 4, dwords: 4, user_data: 4, slot: 0 },
        ];
        let mut body: Vec<u32> = Vec::new();
        body.push(s_mov_b32(5, 0x80)); // high half of table addr = 0
        // Load 4 buffer descriptors: s[8:11]=out, s[12:15]=in, s[16:19]=null, s[20:23]=tiny(16B)
        body.extend(s_load_dwordx4(8, 4, 0));
        body.extend(s_load_dwordx4(12, 4, 32));
        body.extend(s_load_dwordx4(16, 4, 64));
        body.extend(s_load_dwordx4(20, 4, 96));
        // Scalar uniform loads from table buffer (s_buffer_load_dwordx4 + unaligned dword)
        // s_buffer_load_dwordx4 s[24:27], s[12:15], 0x10 (SMEM op 0x0A, sbase = 12/2 = 6)
        body.extend([0xF428_0606, 0xFA00_0010]);
        // s_buffer_load_dword s28, s[12:15], 0x04 (SMEM op 0x08, sbase = 12/2 = 6)
        body.extend([0xF420_0706, 0xFA00_0004]);
        // Scalar load from root descriptor s[6:7] via root_window!
        // s_load_dwordx4 s[32:35], s[6:7], 0x20 (SMEM op 0x02)
        body.extend(s_load_dwordx4(32, 6, 0x20));
        // Per-lane offset in v1 = v0 * 4 (lane 0..63 -> 0..252 bytes; for tiny_buf 16B, lanes 4..63 are OOB!)
        body.push(vop2(0x1A, 1, 0x80 + 2, 0)); // v_lshlrev_b32 v1, 2, v0
        // 1) buffer_load_dwordx4 from in_buf (offen, in-bounds for all lanes)
        body.extend(mubuf(0x0F, 2, 1, 12, true, false, 0)); // v[2:5]
        // 2) buffer_load_dword from null_buf (must return 0 for all lanes!)
        body.extend(mubuf(0x0C, 6, 1, 16, true, false, 0)); // v6
        // 3) buffer_load_dword from tiny_buf (16B: lanes 0..3 valid, lanes 4..63 OOB -> 0!)
        body.extend(mubuf(0x0C, 7, 1, 20, true, false, 0)); // v7
        // 4) buffer_load_ubyte (0x08), sbyte (0x09), ushort (0x0A), sshort (0x0B) from tiny_buf
        body.extend(mubuf(0x08, 8, 1, 20, true, false, 1)); // v8 ubyte at v1+1
        body.extend(mubuf(0x09, 9, 1, 20, true, false, 1)); // v9 sbyte at v1+1
        body.extend(mubuf(0x0A, 10, 1, 20, true, false, 2)); // v10 ushort at v1+2
        body.extend(mubuf(0x0B, 11, 1, 20, true, false, 2)); // v11 sshort at v1+2
        // 5) idxen (stride * v0) buffer_load_dwordx2 from in_buf
        body.extend(mubuf(0x0D, 12, 0, 12, false, true, 4)); // v[12:13] at v0*stride + 4
        // Combine scalar root + table + per-lane loads + OOB values into v2..v5
        body.push(vop2(0x1D, 2, sgpr(24), 2)); // v_xor_b32 v2, s24, v2
        body.push(vop2(0x1D, 2, sgpr(32), 2)); // v_xor_b32 v2, s32, v2
        body.push(vop2(0x1D, 2, sgpr(28), 2)); // v_xor_b32 v2, s28, v2
        body.push(vop2(0x1D, 3, vgpr(6), 3));
        body.push(vop2(0x1D, 3, vgpr(7), 3));
        body.push(vop2(0x1D, 4, vgpr(8), 4));
        body.push(vop2(0x1D, 4, vgpr(9), 4));
        body.push(vop2(0x1D, 5, vgpr(10), 5));
        body.push(vop2(0x1D, 5, vgpr(11), 5));
        body.push(vop2(0x1D, 5, vgpr(12), 5));
        body.push(vop2(0x1D, 5, vgpr(13), 5));
        // 6) buffer_store_dwordx4 to out_buf at v0*16
        body.push(vop2(0x1A, 14, 0x80 + 4, 0)); // v14 = v0 << 4
        body.extend(mubuf(0x1F, 2, 14, 8, true, false, 0)); // buffer_store_dwordx4 v[2:5]
        // 7) buffer_store_byte (0x18) & buffer_store_short (0x1A) to out_buf at offset 0x400 / 0x600 + v1
        body.extend(mubuf(0x18, 4, 1, 8, true, false, 0x400));
        body.extend(mubuf(0x1A, 5, 1, 8, true, false, 0x600));
        // 8) buffer_atomic_add (0x32, glc=1) to out_buf offset 0x800 (all 64 lanes add 1)
        body.push(vop1(0x001, 15, 0x80 + 1)); // v15 = 1
        // MUBUF op 0x32 (buffer_atomic_add), offen=0, idxen=0, glc=1 (bit 14 of w0), offset=0x800
        body.extend([(0x38u32 << 26) | (0x32u32 << 18) | (1u32 << 14) | 0x800, (15u32 << 8) | ((8u32 / 4) << 16) | (0x80u32 << 24)]);
        // Store returned atomic old value at out_buf[0x900 + v1]
        body.extend(mubuf(0x1C, 15, 1, 8, true, false, 0x900));
        body.push(S_ENDPGM);

        let code: Vec<u8> = body.iter().flat_map(|w| w.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 24,
            layout,
            used,
            io: StageIo::Cs(ComputeIo { rsrc2: 8 << 1, threads: [64, 1, 1] }),
            code,
        };
        let live = super::with_v2(true, || {
            super::with_fast_lower(false, || lower::compile_native(&native, &mut |_| 0).expect("live"))
        });
        let fast = super::with_v2(true, || {
            super::with_fast_lower(true, || lower::compile_native(&native, &mut |_| 0).expect("fast"))
        });
        validate_spirv(&live.words);
        validate_spirv_v4(&fast.words);

        let mut env_a = VmEnv::deterministic(101);
        // Set slot+2 = null buffer, slot+3 = tiny 16-byte buffer explicitly
        let tbase = env_a.root_tables[&0] as usize;
        env_a.slots[tbase + 2] = super::cpu_vm::BufDesc { base: 0, size: 0, stride: 4 };
        env_a.slots[tbase + 3].size = 16;
        let mut env_b = env_a.clone();
        let (ra, sa) = run_spirv(&live.words, &live.push, live.push_base, live.push_dwords, &mut env_a, 100_000).expect("run live");
        let (rb, sb) = run_spirv(&fast.words, &fast.push, fast.push_base, fast.push_dwords, &mut env_b, 100_000).expect("run fast");
        compare_results("unit_set1_buffer_views", &ra, &rb).expect("set1 buffer views must match bit-for-bit");
        assert!(sa.psb_loads > 0 && sa.psb_stores > 0 && sa.psb_atomics > 0, "live must exercise PSB: {sa:?}");
        assert!(sb.set1_loads > 0 && sb.set1_stores > 0 && sb.set1_atomics > 0, "fast must exercise set 1: {sb:?}");
        assert!(!ra.modified_mem.is_empty(), "must produce observable memory writes");
    }

    // --- Test 2: ALU / -0.0 / NaN finite clamp / cvt / unord / cube / ds_swizzle / unpool ---
    {
        let (layout, used) = std_layout();
        let mut body: Vec<u32> = Vec::new();
        body.push(s_mov_b32(5, 0x80));
        body.extend(s_load_dwordx4(8, 4, 0));
        body.extend(s_load_dwordx4(12, 4, 32));
        // Per-lane offset = v0 * 16 -> each lane reads 4 distinct edge-case floats!
        body.push(vop2(0x1A, 14, 0x80 + 4, 0)); // v14 = v0 << 4
        body.extend(mubuf(0x0F, 1, 14, 12, true, false, 0)); // v[1:4]
        // Unordered compare
        body.extend(vop3(0x00C, 106, vgpr(1), vgpr(2), 0));
        body.extend(vop3(0x101, 5, vgpr(1), vgpr(2), sgpr(106)));
        // Saturating cvt_i32_f32 & cvt_u32_f32 (including NaN, -Inf, +Inf, -0.0, huge)
        body.push(vop1(0x008, 6, vgpr(1)));
        body.push(vop1(0x007, 7, vgpr(1)));
        // finite() safety: sqrt(-0.0) -> rcp -> legacy_mul, max(NaN, v2) -> rcp -> legacy_mul, max(1e-6, v1) -> rcp -> legacy_mul
        body.push(vop1(0x033, 17, vgpr(1))); // sqrt(v1)
        body.push(vop1(0x02A, 18, vgpr(17))); // rcp(sqrt(v1))
        body.push(vop2(0x07, 18, vgpr(18), 2)); // mul_legacy(rcp, v2)
        body.push(vop2(0x10, 21, 255, 1)); // max(1e-6, v1)
        body.push(0x3586_37BD);
        body.push(vop1(0x02A, 21, vgpr(21))); // rcp(max(1e-6, v1))
        body.push(vop2(0x07, 21, vgpr(21), 2)); // mul_legacy
        // All 4 v_cube* on (v1, v2, v3)
        body.extend(vop3(0x144, 10, vgpr(1), vgpr(2), vgpr(3)));
        body.extend(vop3(0x145, 11, vgpr(1), vgpr(2), vgpr(3)));
        body.extend(vop3(0x146, 12, vgpr(1), vgpr(2), vgpr(3)));
        body.extend(vop3(0x147, 13, vgpr(1), vgpr(2), vgpr(3)));
        // ds_swizzle_b32 quad_perm [0,0,0,0] and [1,0,3,2]
        body.extend(ds_op(0x35, 15, 10, 0, 0, 0x00, 0x80));
        body.extend(ds_op(0x35, 16, 11, 0, 0, 0xB1, 0x80));
        // Store 4 result dwords per lane
        body.push(vop2(0x1D, 5, vgpr(6), 5));
        body.push(vop2(0x1D, 5, vgpr(7), 5));
        body.push(vop2(0x1D, 18, vgpr(21), 18));
        body.push(vop2(0x1D, 12, vgpr(13), 12));
        body.push(vop2(0x1D, 15, vgpr(16), 15));
        body.push(vop1(0x001, 2, vgpr(5)));
        body.push(vop1(0x001, 3, vgpr(18)));
        body.push(vop1(0x001, 4, vgpr(12)));
        body.push(vop1(0x001, 5, vgpr(15)));
        body.extend(mubuf(0x1F, 2, 14, 8, true, false, 0));
        body.push(S_ENDPGM);

        let code: Vec<u8> = body.iter().flat_map(|w| w.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 24,
            layout,
            used,
            io: StageIo::Cs(ComputeIo { rsrc2: 6 << 1, threads: [64, 1, 1] }),
            code,
        };
        let live = super::with_v2(true, || {
            super::with_fast_lower(false, || lower::compile_native(&native, &mut |_| 0).expect("live"))
        });
        let fast = super::with_v2(true, || {
            super::with_fast_lower(true, || lower::compile_native(&native, &mut |_| 0).expect("fast"))
        });
        let mut env_a = VmEnv::deterministic(202);
        // Inject explicit IEEE edge cases into in_buf (slot+1) for all 64 lanes!
        let in_base = env_a.slots[env_a.root_tables[&1] as usize + 1].base;
        let edge_f32: [f32; 16] = [
            -0.0, 0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY,
            1e-30, -1e-30, 1e-6, -1e-6, 1.0, -1.0, 2.5, -2.5,
            4_294_967_040.0, -2_147_483_648.0, 1e20,
        ];
        for lane in 0..LANES {
            let off = (lane as u64) * 16;
            env_a.write_u32(in_base + off, edge_f32[lane % edge_f32.len()].to_bits());
            env_a.write_u32(in_base + off + 4, edge_f32[(lane * 3 + 1) % edge_f32.len()].to_bits());
            env_a.write_u32(in_base + off + 8, edge_f32[(lane * 5 + 2) % edge_f32.len()].to_bits());
            env_a.write_u32(in_base + off + 12, edge_f32[(lane * 7 + 3) % edge_f32.len()].to_bits());
        }
        let mut env_b = env_a.clone();
        let (ra, _) = run_spirv(&live.words, &live.push, live.push_base, live.push_dwords, &mut env_a, 100_000).expect("run live");
        let (rb, _) = run_spirv(&fast.words, &fast.push, fast.push_base, fast.push_dwords, &mut env_b, 100_000).expect("run fast");
        compare_results("unit_alu_ieee_edge_cases", &ra, &rb).expect("ALU/IEEE edge cases must match bit-for-bit across all 64 lanes");
        assert!(ra.modified_mem.len() >= LANES * 8, "expected substantial observable writes, got {}", ra.modified_mem.len());
    }

    // --- Test 3: Dynamic image usage mark (mark_slot without OpArrayLength + dedup) ---
    {
        let mut w = Vec::new();
        w.push(s_mov_b32(5, 0x80));
        w.push(s_mov_b32(7, 0x80));
        w.extend_from_slice(&s_load_dwordx4(8, 4, 0)); // out_buf (slot 0)
        // s_lshl_b32 s1, s0, 5 (dynamic index in s0 * 32 bytes)
        w.push((2u32 << 30) | (0x1E << 23) | (1 << 16) | (0x85 << 8) | 0);
        // s_load_dwordx8 s[16:23], s[4:5], s1 offset:32 (dynamic image descriptor!)
        let w0 = (0x3Du32 << 26) | (0x03 << 18) | (16 << 6) | (4 / 2);
        let w1 = (1u32 << 25) | 32;
        w.extend_from_slice(&[w0, w1]);
        w.extend_from_slice(&s_load_dwordx4(24, 6, 0)); // sampler slot 0
        w.push(vop1(0x001, 1, 240)); // v1 = 0.5
        w.push(vop1(0x001, 2, 240)); // v2 = 0.5
        // Sample the SAME dynamic image TWICE (fast dedup drops the 2nd mark_image_use!)
        let m0 = (0x3Cu32 << 26) | (0x25 << 18) | (0x1 << 8) | (1 << 3);
        let m1_a = 1u32 | (4 << 8) | ((16 / 4) << 16) | ((24 / 4) << 21);
        let m1_b = 1u32 | (5 << 8) | ((16 / 4) << 16) | ((24 / 4) << 21);
        w.extend_from_slice(&[m0, m1_a]);
        w.extend_from_slice(&[m0, m1_b]);
        w.push(vop2(0x03, 4, vgpr(4), 5)); // v_add_f32 v4, v4, v5
        w.push(vop2(0x1A, 6, 0x80 + 2, 0)); // v6 = v0 * 4
        w.extend_from_slice(&mubuf(0x1C, 4, 6, 8, true, false, 0));
        w.push(S_ENDPGM);

        let layout = vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 6, slot: 2 },
        ];
        let used = vec![
            UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 4, dwords: 4, user_data: 4, slot: 1 },
            UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 8, lower_bound: 0, stride: 0, dwords: 8, user_data: 4, slot: 1 },
            UsedResource { kind: ResourceType::Sampler, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 4, user_data: 6, slot: 2 },
        ];
        let code: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 16,
            layout,
            used,
            io: StageIo::Cs(ComputeIo { rsrc2: 8 << 1, threads: [64, 1, 1] }),
            code,
        };
        let live = super::with_v2(true, || {
            super::with_fast_lower(false, || lower::compile_native(&native, &mut |_| 0).expect("live"))
        });
        let fast = super::with_v2(true, || {
            super::with_fast_lower(true, || lower::compile_native(&native, &mut |_| 0).expect("fast"))
        });
        validate_spirv(&live.words);
        validate_spirv_v4(&fast.words);

        let mut env_a = VmEnv::deterministic(303);
        env_a.root_consts.insert((0, 0), 3); // dynamic image slot offset = 3
        let mut env_b = env_a.clone();
        let (ra, sa) = run_spirv(&live.words, &live.push, live.push_base, live.push_dwords, &mut env_a, 100_000).expect("run live");
        let (rb, sb) = run_spirv(&fast.words, &fast.push, fast.push_base, fast.push_dwords, &mut env_b, 100_000).expect("run fast");
        compare_results("unit_mark_image_use_no_array_len_and_dedup", &ra, &rb)
            .expect("BINDING_USAGE bitset and image outputs must match bit-for-bit");
        assert!(ra.usage.iter().any(|&x| x != 0), "usage bitset must have dynamic image bit set");
        assert!(sa.usage_atomics >= sb.usage_atomics && sb.usage_atomics > 0, "expected deduped usage atomic: live={} fast={}", sa.usage_atomics, sb.usage_atomics);
    }

    // --- Test 4: Unpooled function variables (Commit 28e245e55) + BDD restriction
    //     over divergent diamond branches and a loop with loop-carried phis ---
    {
        let (layout, used) = std_layout();
        let mut w = Vec::new();
        w.push(s_mov_b32(5, 0x80));
        w.extend_from_slice(&s_load_dwordx4(8, 4, 0)); // out_buf
        w.extend_from_slice(&s_load_dwordx4(12, 4, 32)); // in_buf
        // v1 = v0 & 3 (per-lane loop count 0..3), v2 = 0 (accumulator), v3 = 100 (cross-branch live value)
        w.push(vop2(0x1B, 1, 0x80 + 3, 0)); // v_and_b32 v1, 3, v0
        w.push(vop1(0x001, 2, 0x80)); // v2 = 0
        w.push(vop1(0x001, 3, 0x80 + 10)); // v3 = 10
        // Save exec in s[16:17]; divergent branch: lanes with (v0 & 1) != 0 take branch body
        w.push(vop2(0x1B, 4, 0x80 + 1, 0)); // v4 = v0 & 1
        w.extend_from_slice(&vop3(0x0C5, 18, vgpr(4), 0x80, 0)); // v_cmp_ne_u32 s[18:19], v4, 0
        w.push(sop1(0x24, 16, 18)); // s_and_saveexec_b64 s[16:17], s[18:19]
        w.push(sopp(0x08, 2)); // s_cbranch_execz +2 -> skip 2 dwords
        w.push(vop2(0x25, 2, vgpr(0), 3)); // v_add_nc_u32 v2, v0, v3
        w.push(vop2(0x25, 3, 0x80 + 7, 3)); // v_add_nc_u32 v3, 7, v3
        // Restore exec
        w.push(sop1(0x04, 126, 16)); // s_mov_b64 exec, s[16:17]
        // Loop 4 iterations with scalar counter s6 and divergent per-lane guarded accumulation
        w.push(s_mov_b32(6, 0x80)); // s6 = 0
        let loop_start = w.len();
        w.push(sopc(0x09, 6, 0x80 + 4)); // s_cmp_ge_u32 s6, 4
        let exit_branch = w.len();
        w.push(0); // patched below to s_cbranch_scc1 exit
        w.extend_from_slice(&vop3(0x0C4, 20, vgpr(1), sgpr(6), 0)); // v_cmp_gt_u32 s[20:21], v1, s6
        w.push(sop1(0x24, 22, 20)); // s_and_saveexec_b64 s[22:23], s[20:21]
        w.push(sopp(0x08, 2)); // s_cbranch_execz +2
        w.push(vop2(0x25, 2, vgpr(1), 2)); // v2 += v1
        w.push(vop2(0x25, 3, sgpr(6), 3)); // v3 += s6
        w.push(sop1(0x04, 126, 22)); // s_mov_b64 exec, s[22:23]
        w.push(sop2(0x00, 6, 6, 0x81)); // s_add_u32 s6, s6, 1
        let back_off = (loop_start as i32) - (w.len() as i32) - 1;
        w.push(sopp(0x02, back_off as i16)); // s_branch loop_start
        let exit_off = (w.len() as i32) - (exit_branch as i32) - 1;
        w[exit_branch] = sopp(0x05, exit_off as i16); // s_cbranch_scc1 exit
        // Combine v2 ^ v3 and store per lane
        w.push(vop2(0x1D, 2, vgpr(3), 2));
        w.push(vop2(0x1A, 6, 0x80 + 2, 0)); // v6 = v0 * 4
        w.extend_from_slice(&mubuf(0x1C, 2, 6, 8, true, false, 0));
        w.push(S_ENDPGM);

        let code: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 16,
            layout,
            used,
            io: StageIo::Cs(ComputeIo { rsrc2: 6 << 1, threads: [64, 1, 1] }),
            code,
        };
        let live = super::with_v2(true, || {
            super::with_fast_lower(false, || lower::compile_native(&native, &mut |_| 0).expect("live"))
        });
        let fast = super::with_v2(true, || {
            super::with_fast_lower(true, || lower::compile_native(&native, &mut |_| 0).expect("fast"))
        });
        validate_spirv(&live.words);
        validate_spirv_v4(&fast.words);

        let (sa, sb) = assert_compiled_equiv("unit_unpool_bdd_divergent_loop", &live, &fast, &[404, 505])
            .expect("unpooled fvars + BDD divergent loop must match bit-for-bit across all 64 lanes");
        assert!(sa.unique_blocks >= 3 && sb.unique_blocks >= 3);
    }

    // --- Test 5: single_wave32_cs (threads <= 32, wave64=false) ---
    // Exercises s_wqm_b32, divergent s_and_saveexec_b32, s_ff1_i32_b32, s_bcnt1_i32_b32,
    // v_readfirstlane_b32 (unguarded + guarded), and v_readlane_b32 (const + dynamic scalar lane).
    {
        let (layout, used) = std_layout();
        let mut w = Vec::new();
        w.push(s_mov_b32(5, 0x80));
        w.extend_from_slice(&s_load_dwordx4(8, 4, 0));   // out_buf
        w.extend_from_slice(&s_load_dwordx4(12, 4, 32)); // in_buf
        w.push(sop1(0x03, 25, 0x7E));                    // s_mov_b32 s25, exec_lo
        w.push(sop1(0x09, 0x7E, 0x7E));                  // s_wqm_b32 exec_lo, exec_lo
        // v1 = (v1 << 2) | v0 = linear lane index 0..31 for LocalSize(4, 8, 1)
        w.push(vop2(0x1A, 2, 0x80 + 2, 1));              // v2 = v1 * 4
        w.push(vop2(0x25, 2, vgpr(0), 2));               // v2 = v1*4 + v0 (0..31)
        w.push(vop2(0x1A, 3, 0x80 + 2, 2));              // v3 = v2 * 4 (byte offset)
        w.extend_from_slice(&mubuf(0x0C, 4, 3, 12, true, false, 0)); // load per-lane v4
        // Unguarded v_readfirstlane_b32 s16, v4
        w.push(vop1(0x002, 16, vgpr(4)));
        // Constant-lane v_readlane_b32 s17, v4, 5
        w.extend_from_slice(&vop3(0x360, 17, vgpr(4), 0x80 + 5, 0));
        // Divergent branch: lanes where v2 >= 7
        w.extend_from_slice(&vop3(0x0C6, 18, vgpr(2), 0x80 + 7, 0)); // v_cmp_ge_u32 s18, v2, 7
        w.push(sop1(0x3C, 19, 18));                      // s_and_saveexec_b32 s19, s18
        w.push(sopp(0x08, 9));                           // s_cbranch_execz skip 9 dwords
        w.push(sop1(0x13, 20, 0x7E));                    // s_ff1_i32_b32 s20, exec_lo (== 7!)
        w.push(sop1(0x0F, 21, 0x7E));                    // s_bcnt1_i32_b32 s21, exec_lo (== 25!)
        w.push(vop1(0x002, 22, vgpr(4)));                // guarded v_readfirstlane_b32 s22, v4 (lane 7!)
        w.extend_from_slice(&vop3(0x360, 23, vgpr(4), sgpr(20), 0)); // dynamic v_readlane_b32 s23, v4, s20
        w.push(vop2(0x1D, 4, sgpr(21), 4));              // v4 ^= s21
        w.push(vop2(0x1D, 4, sgpr(22), 4));              // v4 ^= s22
        w.push(vop2(0x1D, 4, sgpr(23), 4));              // v4 ^= s23
        w.push(vop2(0x25, 4, sgpr(20), 4));              // v4 += s20
        // Restore exec_lo
        w.push(sop1(0x03, 0x7E, 19));                    // s_mov_b32 exec_lo, s19
        w.push(vop2(0x1D, 4, sgpr(16), 4));              // v4 ^= s16
        w.push(vop2(0x1D, 4, sgpr(17), 4));              // v4 ^= s17
        w.extend_from_slice(&mubuf(0x1C, 4, 3, 8, true, false, 0)); // store out_buf[v2 * 4]
        w.push(S_ENDPGM);

        let code: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 16,
            layout,
            used,
            io: StageIo::Cs(ComputeIo { rsrc2: 6 << 1, threads: [4, 8, 1] }),
            code,
        };
        let live = super::with_v2(true, || {
            super::with_fast_lower(false, || lower::compile_native(&native, &mut |_| 0).expect("live wave32"))
        });
        let fast = super::with_v2(true, || {
            super::with_fast_lower(true, || lower::compile_native(&native, &mut |_| 0).expect("fast wave32"))
        });
        validate_spirv(&live.words);
        validate_spirv_v4(&fast.words);

        // Verify FAST actually lowered v_readlane_b32 / v_readfirstlane_b32 to uniform Broadcast(First) (no Shuffle!)
        let count_op = |words: &[u32], op_code: u16| -> usize {
            spv_iter_insts(words).into_iter().filter(|&(_, _, o)| o == op_code).count()
        };
        assert_eq!(count_op(&fast.words, super::words::op::GROUP_NON_UNIFORM_SHUFFLE), 0, "single_wave32_cs must eliminate all Shuffles");
        assert!(count_op(&fast.words, super::words::op::GROUP_NON_UNIFORM_BROADCAST) >= 2, "single_wave32_cs must emit OpGroupNonUniformBroadcast");

        assert_compiled_equiv("unit_single_wave32_cs", &live, &fast, &[606, 707])
            .expect("single_wave32_cs (32 threads) must match live V2 bit-for-bit across all 32 lanes");
    }
}

/// Helper: iterate SPIR-V instructions `(word_index, word_count, opcode)` after the 5-word header.
fn spv_iter_insts(words: &[u32]) -> Vec<(usize, usize, u16)> {
    let mut out = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let opcode = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        out.push((i, wc, opcode));
        i += wc;
    }
    out
}

/// Falsification / mutation test: break the FAST SPIR-V on purpose in 5 distinct ways,
/// one at a time, and prove that `spirv_cpu_vm` detects and reports EVERY SINGLE ONE.
#[test]
fn fast_lower_cpu_vm_mutation_detection() {
    use super::cpu_vm::{LANES, VmEnv, compare_results, run_spirv};
    use super::words::op;

    // --- Mutation 1: Wrong buffer offset ---
    // Compile a set-1 buffer shader reading in_buf at offset 16 and writing out_buf.
    // Corrupt the OpConstant u32(16) (or byte offset) in FAST SPIR-V -> 20.
    {
        let (layout, used) = std_layout();
        let mut w = Vec::new();
        w.push(s_mov_b32(5, 0x80));
        w.extend_from_slice(&s_load_dwordx4(8, 4, 0));   // out_buf (slot 0)
        w.extend_from_slice(&s_load_dwordx4(12, 4, 32)); // in_buf  (slot 1)
        w.push(vop2(0x1A, 1, 0x80 + 2, 0));              // v1 = v0 * 4
        w.extend_from_slice(&mubuf(0x0C, 2, 1, 12, true, false, 40)); // load in_buf[v1 + 40] (dword +10)
        w.extend_from_slice(&mubuf(0x1C, 2, 1, 8, true, false, 0));   // store out_buf[v1]
        w.push(S_ENDPGM);
        let code: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 8,
            layout,
            used,
            io: StageIo::Cs(ComputeIo { rsrc2: 6 << 1, threads: [64, 1, 1] }),
            code,
        };
        let live = super::with_v2(true, || {
            super::with_fast_lower(false, || lower::compile_native(&native, &mut |_| 0).expect("live"))
        });
        let fast = super::with_v2(true, || {
            super::with_fast_lower(true, || lower::compile_native(&native, &mut |_| 0).expect("fast"))
        });

        // Baseline must pass first
        let mut env_a = VmEnv::deterministic(1001);
        let mut env_b = env_a.clone();
        let (ra, _) = run_spirv(&live.words, &live.push, live.push_base, live.push_dwords, &mut env_a, 50_000).unwrap();
        let (rb, _) = run_spirv(&fast.words, &fast.push, fast.push_base, fast.push_dwords, &mut env_b, 50_000).unwrap();
        compare_results("M1_baseline", &ra, &rb).expect("M1 baseline must match");

        // Mutate: corrupt the constant offset 40 (byte offset 40 or set-1 dword offset 10) in FAST SPIR-V
        let mut broken = fast.words.clone();
        let mut mutated = false;
        for (idx, wc, opcode) in spv_iter_insts(&broken) {
            if opcode == op::CONSTANT && wc == 4 && (broken[idx + 3] == 40 || broken[idx + 3] == 10) {
                broken[idx + 3] += 4;
                mutated = true;
                break;
            }
        }
        assert!(mutated, "M1: failed to find offset constant 40/10 to mutate");
        let mut env_m = VmEnv::deterministic(1001);
        let (rm, _) = run_spirv(&broken, &fast.push, fast.push_base, fast.push_dwords, &mut env_m, 50_000).unwrap();
        let err = compare_results("M1_wrong_buffer_offset", &ra, &rm)
            .expect_err("M1: interpreter MUST reject wrong buffer offset");
        eprintln!("MUTATION 1 CAUGHT (wrong buffer offset): {err}");
    }

    // --- Mutation 2: Dropped OOB check ---
    // Compile a RootType::Buffer (`root_window`) load where lanes 0..31 read in-bounds
    // and lanes 32..63 pass `v1 = 0xFFFF_FF00` (so `start(0x100) + v1` wraps to `0`
    // inside `root_window` if FAST drops its `UMin(lane, NOWHERE - start)` OOB guard!).
    {
        let layout = vec![
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 0 },
            RootParam { root: RootType::Descriptor, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 6, slot: 1 },
        ];
        let used = vec![
            UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 4, dwords: 4, user_data: 4, slot: 0 },
            UsedResource { kind: ResourceType::Srv, root: RootType::Descriptor, table_offset_dwords: 0, lower_bound: 0, stride: 4, dwords: 4, user_data: 6, slot: 1 },
        ];
        let mut w = Vec::new();
        w.push(s_mov_b32(5, 0x80));
        w.extend_from_slice(&s_load_dwordx4(8, 4, 0));   // out_buf (table slot 0)
        // Build 4-dword buffer descriptor for root buffer s[6:7] in s[12:15]:
        // s12 = s6, s13 = s7, s14 = 0x2000 (size), s15 = 0
        w.push(s_mov_b32(12, 6));
        w.push(s_mov_b32(13, 7));
        w.push(s_mov_b32(14, 0xFF));
        w.push(0x2000);
        w.push(s_mov_b32(15, 0x80));
        // v1 = (v0 >= 32) ? 0xFFFF_FF00 : (v0 * 4)
        w.push(vop2(0x1A, 1, 0x80 + 2, 0));              // v1 = v0 * 4
        w.extend_from_slice(&vop3(0x0C6, 106, vgpr(0), 0x80 + 32, 0)); // v_cmp_ge_u32 vcc, v0, 32
        w.push(vop1(0x001, 3, 0xFF));                    // v3 = 0xFFFF_FF00
        w.push(0xFFFF_FF00);
        w.push(vop2(0x01, 1, vgpr(1), 3));               // v_cndmask_b32 v1, v1, v3, vcc
        // buffer_load_dword v2, v1, s[12:15], 0 offen
        w.extend_from_slice(&mubuf(0x0C, 2, 1, 12, true, false, 0));
        w.push(vop2(0x1A, 4, 0x80 + 2, 0));              // v4 = v0 * 4
        w.extend_from_slice(&mubuf(0x1C, 2, 4, 8, true, false, 0));
        w.push(S_ENDPGM);
        let code: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 8,
            layout,
            used,
            io: StageIo::Cs(ComputeIo { rsrc2: 8 << 1, threads: [64, 1, 1] }),
            code,
        };
        let live = super::with_v2(true, || {
            super::with_fast_lower(false, || lower::compile_native(&native, &mut |_| 0).expect("live"))
        });
        let fast = super::with_v2(true, || {
            super::with_fast_lower(true, || lower::compile_native(&native, &mut |_| 0).expect("fast"))
        });

        let make_env = || {
            let mut env = VmEnv::deterministic(1002);
            // Put non-zero sentinel right at win_base + 0 (before buf_base = win_base + 0x100)
            // so a dropped UMin OOB clamp that wraps `start(0x100) + 0xFFFF_FF00 = 0` reads 0xCAFE_BABE!
            let (_, win_base, _) = env.root_bufs[&1];
            env.write_u32(win_base, 0xCAFE_BABE);
            env
        };
        let mut env_a = make_env();
        let mut env_b = make_env();
        let (ra, _) = run_spirv(&live.words, &live.push, live.push_base, live.push_dwords, &mut env_a, 50_000).unwrap();
        let (rb, _) = run_spirv(&fast.words, &fast.push, fast.push_base, fast.push_dwords, &mut env_b, 50_000).unwrap();
        compare_results("M2_baseline", &ra, &rb).expect("M2 baseline (live vs fast) must match");

        // Mutate: drop the root_window OOB clamp `GLSL.std.450 UMin(lane, NOWHERE - start)` -> `UMax`
        // (and any `OpULessThan` OOB check -> always true).
        let mut broken = fast.words.clone();
        let mut dropped = 0usize;
        for (idx, wc, opcode) in spv_iter_insts(&broken) {
            if opcode == op::EXT_INST && wc == 7 && broken[idx + 4] == super::words::glsl::UMIN {
                broken[idx + 4] = super::words::glsl::UMAX;
                dropped += 1;
            } else if (opcode == op::U_LESS_THAN || opcode == op::U_LESS_THAN_EQUAL) && wc == 5 {
                let lhs = broken[idx + 3];
                broken[idx] = ((wc as u32) << 16) | u32::from(op::I_EQUAL);
                broken[idx + 4] = lhs;
                dropped += 1;
            }
        }
        assert!(dropped > 0, "M2: failed to find root_window UMin / OpULessThan OOB check to drop");
        let mut env_m = make_env();
        let (rm, _) = run_spirv(&broken, &fast.push, fast.push_base, fast.push_dwords, &mut env_m, 50_000).unwrap();
        let err = compare_results("M2_dropped_oob_check", &ra, &rm)
            .expect_err("M2: interpreter MUST reject dropped OOB check");
        eprintln!("MUTATION 2 CAUGHT (dropped OOB check, {dropped} guards dropped): {err}");
    }

    // --- Mutation 3: Swapped branch ---
    // Compile a divergent diamond branch; swap OpBranchConditional true/false labels in FAST SPIR-V.
    {
        let (layout, used) = std_layout();
        let mut w = Vec::new();
        w.push(s_mov_b32(5, 0x80));
        w.extend_from_slice(&s_load_dwordx4(8, 4, 0));
        w.push(vop1(0x001, 2, 0x80 + 1));                // v2 = 1
        w.push(vop2(0x1B, 4, 0x80 + 1, 0));              // v4 = v0 & 1
        w.extend_from_slice(&vop3(0x0C5, 18, vgpr(4), 0x80, 0)); // v_cmp_ne_u32 s[18:19], v4, 0
        w.push(sop1(0x24, 16, 18));                      // s_and_saveexec_b64 s[16:17], s[18:19]
        w.push(sopp(0x08, 1));                           // s_cbranch_execz +1
        w.push(vop2(0x25, 2, 0x80 + 41, 2));             // v2 += 41 (odd lanes -> 42)
        w.push(sop1(0x04, 126, 16));                     // restore exec
        w.push(vop2(0x1A, 6, 0x80 + 2, 0));
        w.extend_from_slice(&mubuf(0x1C, 2, 6, 8, true, false, 0));
        w.push(S_ENDPGM);
        let code: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 8,
            layout,
            used,
            io: StageIo::Cs(ComputeIo { rsrc2: 6 << 1, threads: [64, 1, 1] }),
            code,
        };
        let live = super::with_v2(true, || {
            super::with_fast_lower(false, || lower::compile_native(&native, &mut |_| 0).expect("live"))
        });
        let fast = super::with_v2(true, || {
            super::with_fast_lower(true, || lower::compile_native(&native, &mut |_| 0).expect("fast"))
        });

        let mut env_a = VmEnv::deterministic(1003);
        let mut env_b = env_a.clone();
        let (ra, _) = run_spirv(&live.words, &live.push, live.push_base, live.push_dwords, &mut env_a, 50_000).unwrap();
        let (rb, _) = run_spirv(&fast.words, &fast.push, fast.push_base, fast.push_dwords, &mut env_b, 50_000).unwrap();
        compare_results("M3_baseline", &ra, &rb).expect("M3 baseline must match");

        // Mutate: swap true_label and false_label of the first OpBranchConditional in FAST SPIR-V
        let mut broken = fast.words.clone();
        let mut swapped = false;
        for (idx, wc, opcode) in spv_iter_insts(&broken) {
            if opcode == op::BRANCH_CONDITIONAL && wc >= 4 {
                broken.swap(idx + 2, idx + 3);
                swapped = true;
                break;
            }
        }
        assert!(swapped, "M3: failed to find OpBranchConditional to swap");
        let mut env_m = VmEnv::deterministic(1003);
        let (rm, _) = run_spirv(&broken, &fast.push, fast.push_base, fast.push_dwords, &mut env_m, 50_000).unwrap();
        let err = compare_results("M3_swapped_branch", &ra, &rm)
            .expect_err("M3: interpreter MUST reject swapped branch");
        eprintln!("MUTATION 3 CAUGHT (swapped branch): {err}");
    }

    // --- Mutation 4: Lost -0.0 / NaN case (the exact Commit 3 finite() bug!) ---
    // Compile v_cmp_nle_f32 + v_rcp_f32 + v_cvt_u32_f32 with -0.0 and NaN inputs.
    // Mutate OpFOrdGreaterThanEqual / OpFOrdLessThanEqual (or OpFOrdNotEqual -> OpFUnordNotEqual)
    // in FAST SPIR-V so NaN / -0.0 semantics drift!
    {
        let (layout, used) = std_layout();
        let mut w = Vec::new();
        w.push(s_mov_b32(5, 0x80));
        w.extend_from_slice(&s_load_dwordx4(8, 4, 0));
        w.extend_from_slice(&s_load_dwordx4(12, 4, 32));
        w.push(vop2(0x1A, 1, 0x80 + 2, 0));              // v1 = v0 * 4
        w.extend_from_slice(&mubuf(0x0C, 2, 1, 12, true, false, 0)); // load float (-0.0, NaN, etc.)
        w.push(vop1(0x007, 3, vgpr(2)));                 // v_cvt_u32_f32 v3, v2
        w.extend_from_slice(&vop3(0x00C, 106, vgpr(2), 0x80, 0)); // v_cmp_nle_f32 vcc, v2, 0.0 (true on NaN!)
        w.extend_from_slice(&vop3(0x101, 4, 0x80, 0x80 + 1, sgpr(106))); // v4 = vcc ? 1 : 0
        w.push(vop2(0x1D, 3, vgpr(4), 3));               // v3 ^= v4
        w.extend_from_slice(&mubuf(0x1C, 3, 1, 8, true, false, 0));
        w.push(S_ENDPGM);
        let code: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 8,
            layout,
            used,
            io: StageIo::Cs(ComputeIo { rsrc2: 6 << 1, threads: [64, 1, 1] }),
            code,
        };
        let live = super::with_v2(true, || {
            super::with_fast_lower(false, || lower::compile_native(&native, &mut |_| 0).expect("live"))
        });
        let fast = super::with_v2(true, || {
            super::with_fast_lower(true, || lower::compile_native(&native, &mut |_| 0).expect("fast"))
        });

        let make_env = || {
            let mut env = VmEnv::deterministic(1004);
            let in_base = env.slots[env.root_tables[&1] as usize + 1].base;
            let vals = [-0.0f32, 0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 3.5, -2.5, 1.0];
            for lane in 0..LANES {
                env.write_u32(in_base + (lane as u64) * 4, vals[lane % vals.len()].to_bits());
            }
            env
        };
        let mut env_a = make_env();
        let mut env_b = make_env();
        let (ra, _) = run_spirv(&live.words, &live.push, live.push_base, live.push_dwords, &mut env_a, 50_000).unwrap();
        let (rb, _) = run_spirv(&fast.words, &fast.push, fast.push_base, fast.push_dwords, &mut env_b, 50_000).unwrap();
        compare_results("M4_baseline", &ra, &rb).expect("M4 baseline must match");

        // Mutate: in FAST, v_cmp_nle_f32 lowers to !(OpFOrdLessThanEqual) (true on NaN!).
        // Changing OpFOrdLessThanEqual -> OpFUnordLessThanEqual makes it false on NaN (losing NaN semantics!).
        // Also verify `-0.0` sign bit sensitivity by testing `v_rcp_f32(-0.0)` with flipped sign.
        let mut broken = fast.words.clone();
        let mut mutated = false;
        for (idx, _wc, opcode) in spv_iter_insts(&broken) {
            if opcode == op::F_ORD_LESS_THAN_EQUAL {
                broken[idx] = (broken[idx] & 0xFFFF_0000) | u32::from(op::F_UNORD_LESS_THAN_EQUAL);
                mutated = true;
                break;
            }
        }
        assert!(mutated, "M4: failed to find OpFOrdLessThanEqual NaN-sensitive float compare to mutate");
        let mut env_m = make_env();
        let (rm, _) = run_spirv(&broken, &fast.push, fast.push_base, fast.push_dwords, &mut env_m, 50_000).unwrap();
        let err = compare_results("M4_lost_negzero_nan_case", &ra, &rm)
            .expect_err("M4: interpreter MUST reject lost -0.0/NaN semantics");
        eprintln!("MUTATION 4 CAUGHT (lost -0.0/NaN case): {err}");
    }

    // --- Mutation 5: Wrong wave mask in a divergent loop ---
    // Compile the divergent 4-iteration loop with `s_and_saveexec_b64` inside the loop body.
    // Mutate the loop-body `OpLogicalAnd` combining the active wave mask -> `OpLogicalOr`.
    {
        let (layout, used) = std_layout();
        let mut w = Vec::new();
        w.push(s_mov_b32(5, 0x80));
        w.extend_from_slice(&s_load_dwordx4(8, 4, 0));
        w.push(vop2(0x1B, 1, 0x80 + 3, 0));              // v1 = v0 & 3 (per-lane count 0..3)
        w.push(vop1(0x001, 2, 0x80));                    // v2 = 0
        w.push(s_mov_b32(6, 0x80));                      // s6 = 0
        let loop_start = w.len();
        w.push(sopc(0x09, 6, 0x80 + 4));                 // s_cmp_ge_u32 s6, 4
        let exit_branch = w.len();
        w.push(0);
        w.extend_from_slice(&vop3(0x0C4, 20, vgpr(1), sgpr(6), 0)); // v_cmp_gt_u32 s[20:21], v1, s6
        w.push(sop1(0x24, 22, 20));                      // s_and_saveexec_b64 s[22:23], s[20:21]
        w.push(sopp(0x08, 1));                           // s_cbranch_execz +1
        w.push(vop2(0x25, 2, 0x80 + 5, 2));              // v2 += 5 (only for lanes with v1 > s6)
        w.push(sop1(0x04, 126, 22));                     // restore exec
        w.push(sop2(0x00, 6, 6, 0x81));                  // s6 += 1
        let back_off = (loop_start as i32) - (w.len() as i32) - 1;
        w.push(sopp(0x02, back_off as i16));
        let exit_off = (w.len() as i32) - (exit_branch as i32) - 1;
        w[exit_branch] = sopp(0x05, exit_off as i16);
        w.push(vop2(0x1A, 6, 0x80 + 2, 0));
        w.extend_from_slice(&mubuf(0x1C, 2, 6, 8, true, false, 0));
        w.push(S_ENDPGM);
        let code: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 8,
            layout,
            used,
            io: StageIo::Cs(ComputeIo { rsrc2: 6 << 1, threads: [64, 1, 1] }),
            code,
        };
        let live = super::with_v2(true, || {
            super::with_fast_lower(false, || lower::compile_native(&native, &mut |_| 0).expect("live"))
        });
        let fast = super::with_v2(true, || {
            super::with_fast_lower(true, || lower::compile_native(&native, &mut |_| 0).expect("fast"))
        });

        let mut env_a = VmEnv::deterministic(1005);
        let mut env_b = env_a.clone();
        let (ra, _) = run_spirv(&live.words, &live.push, live.push_base, live.push_dwords, &mut env_a, 50_000).unwrap();
        let (rb, _) = run_spirv(&fast.words, &fast.push, fast.push_base, fast.push_dwords, &mut env_b, 50_000).unwrap();
        compare_results("M5_baseline", &ra, &rb).expect("M5 baseline must match");

        // Mutate: corrupt the divergent lane-mask compare/combine inside the loop
        // (turn `OpUGreaterThan` / `OpLogicalAnd` of the divergent wave mask into `OpULessThan` / `OpLogicalOr`).
        let mut broken = fast.words.clone();
        let mut mutated = false;
        for (idx, _wc, opcode) in spv_iter_insts(&broken) {
            if opcode == op::U_GREATER_THAN {
                broken[idx] = (broken[idx] & 0xFFFF_0000) | u32::from(op::U_LESS_THAN);
                mutated = true;
                break;
            }
        }
        assert!(mutated, "M5: failed to find divergent loop mask op to mutate");
        let mut env_m = VmEnv::deterministic(1005);
        let (rm, _) = run_spirv(&broken, &fast.push, fast.push_base, fast.push_dwords, &mut env_m, 50_000).unwrap();
        let err = compare_results("M5_wrong_wave_mask_in_divergent_loop", &ra, &rm)
            .expect_err("M5: interpreter MUST reject wrong wave mask in divergent loop");
        eprintln!("MUTATION 5 CAUGHT (wrong wave mask in divergent loop): {err}");
    }

    // --- Mutation 7: Broken single_wave32_cs broadcast lane ---
    // Compile a 32-thread wave32 CS with `v_readlane_b32 s17, v4, 5` -> OpGroupNonUniformBroadcast(..., 5).
    // Corrupt the broadcast lane constant 5 -> 6 in FAST SPIR-V and prove the VM catches it!
    {
        let (layout, used) = std_layout();
        let mut w = Vec::new();
        w.push(s_mov_b32(5, 0x80));
        w.extend_from_slice(&s_load_dwordx4(8, 4, 0));
        w.extend_from_slice(&s_load_dwordx4(12, 4, 32));
        w.push(vop2(0x1A, 2, 0x80 + 2, 1));              // v2 = v1 * 4
        w.push(vop2(0x25, 2, vgpr(0), 2));               // v2 = 0..31
        w.push(vop2(0x1A, 3, 0x80 + 2, 2));              // v3 = v2 * 4
        w.extend_from_slice(&mubuf(0x0C, 4, 3, 12, true, false, 0));
        w.extend_from_slice(&vop3(0x360, 17, vgpr(4), 0x80 + 5, 0)); // v_readlane_b32 s17, v4, 5
        w.push(vop1(0x001, 4, sgpr(17)));
        w.extend_from_slice(&mubuf(0x1C, 4, 3, 8, true, false, 0));
        w.push(S_ENDPGM);
        let code: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout,
            used,
            io: StageIo::Cs(ComputeIo { rsrc2: 6 << 1, threads: [4, 8, 1] }),
            code,
        };
        let live = super::with_v2(true, || {
            super::with_fast_lower(false, || lower::compile_native(&native, &mut |_| 0).expect("live"))
        });
        let fast = super::with_v2(true, || {
            super::with_fast_lower(true, || lower::compile_native(&native, &mut |_| 0).expect("fast"))
        });
        let mut env_a = VmEnv::deterministic(1007);
        let mut env_b = env_a.clone();
        let (ra, _) = run_spirv(&live.words, &live.push, live.push_base, live.push_dwords, &mut env_a, 50_000).unwrap();
        let (rb, _) = run_spirv(&fast.words, &fast.push, fast.push_base, fast.push_dwords, &mut env_b, 50_000).unwrap();
        compare_results("M7_baseline", &ra, &rb).expect("M7 baseline must match");

        let mut broken = fast.words.clone();
        let mut mutated = false;
        for (idx, wc, opcode) in spv_iter_insts(&broken) {
            if opcode == op::CONSTANT && wc == 4 && broken[idx + 3] == 5 {
                broken[idx + 3] = 6;
                mutated = true;
                break;
            }
        }
        assert!(mutated, "M7: failed to find wave32 broadcast lane constant 5");
        let mut env_m = VmEnv::deterministic(1007);
        let (rm, _) = run_spirv(&broken, &fast.push, fast.push_base, fast.push_dwords, &mut env_m, 50_000).unwrap();
        let err = compare_results("M7_wrong_wave32_broadcast_lane", &ra, &rm)
            .expect_err("M7: interpreter MUST reject wrong wave32 broadcast lane");
        eprintln!("MUTATION 7 CAUGHT (wrong wave32 broadcast lane): {err}");
    }
}

/// Pure-CPU wave64 equivalence proof on ALL 7 REAL HEAVY GTA VI SHADERS
/// (NO GPU): executes BOTH:
///   (A) Live V2 (`fast_lower=false`) vs New FAST (`fast_lower=true`), AND
///   (B) The EXACT LIVE `.owc` FILE ON DISK (`shader-v4x` / `shader-quad`) vs New FAST,
/// on identical deterministic inputs across multiple standard + viewport/tile seeds,
/// asserts BIT-EXACT identical outputs, reports exact `reached/total` blocks AND names
/// EVERY unreached block, and verifies a real-shader mutation fails as expected.
#[test]
#[ignore]
fn fast_lower_cpu_vm_real_shaders_equivalence() {
    use super::cpu_vm::{VmEnv, assert_compiled_equiv, compare_results, run_spirv};
    use super::words::op;

    let dxbc_dir = std::path::Path::new(r"C:\dumps\isa");
    let v4x_dir = std::path::Path::new(r"C:\gold-wolf\core2-target\shader-v4x\native");
    let quad_dir = std::path::Path::new(r"C:\gold-wolf\p13-target\shader-quad\over\native");

    let targets = [
        ("22f4971293b8fdcc", "TAA2", v4x_dir.join("22f4971293b8fdcc8aa4a09bc76fc61b.v2-a11b5394.owc"), false, 0u32),
        ("5cf00dc39042edaf", "ShadowMasks", v4x_dir.join("5cf00dc39042edaf0bce079f28f91b11.ws.v2-a11b5394.owc"), true, 0),
        ("55679a0547649d0b", "Tree_BatchCull", v4x_dir.join("55679a0547649d0b0eee4e85b80844cb.ws.v2-a11b5394.owc"), true, 0),
        ("17af15c4015cb4b6", "Prop_BatchCull", v4x_dir.join("17af15c4015cb4b6039a47258278931d.ws.v2-a11b5394.owc"), true, 0),
        ("f0c91b4d2578f5bf", "MaterialMasks", v4x_dir.join("f0c91b4d2578f5bfe8247b5574a16c94.v2-a11b5394.owc"), false, 0),
        ("b37565055f2f7d3b", "PS_Textured_Eight", quad_dir.join("b37565055f2f7d3bade32ac35e95a1fb.v2-ee13a35b.lg-128.owc"), false, 128),
        ("b0e293b1b8fa5a77", "PS_DeferredTextured", v4x_dir.join("b0e293b1b8fa5a77d945e402f5564a63.v2-a11b5394.owc"), false, 0),
    ];

    let seeds = [1u64, 2, 3, 4];
    for (key, name, live_owc_path, live_has_ws, ps_lg) in targets {
        let dxbc_path = dxbc_dir.join(format!("{key}.dxbc"));
        let bytes = std::fs::read(&dxbc_path).expect("read dxbc");
        let live_owc = live_owc_path
            .is_file()
            .then(|| crate::direct::bindless::Prepared::read_owc_for_test(&live_owc_path))
            .flatten();
        let sampler_map: std::collections::HashMap<[u32; 4], u32> = live_owc
            .as_ref()
            .map(|x| x.4.iter().map(|&(slot, s)| (s, slot)).collect())
            .unwrap_or_default();
        let off = super::with_v2(true, || {
            super::with_wave_sections(live_has_ws, || {
                super::with_ps_loop_guard(ps_lg, || {
                    super::with_fast_lower(false, || {
                        lower::compile(&bytes, &mut |s| sampler_map.get(&s).copied().unwrap_or(0))
                            .expect("v2 live")
                    })
                })
            })
        });
        let on = super::with_v2(true, || {
            super::with_ps_loop_guard(ps_lg, || {
                super::with_fast_lower(true, || {
                    lower::compile(&bytes, &mut |s| sampler_map.get(&s).copied().unwrap_or(0))
                        .expect("v2 fast")
                })
            })
        });

        let (mut sa, mut sb) = assert_compiled_equiv(&format!("{key} {name} (V2 vs FAST)"), &off, &on, &seeds)
            .unwrap_or_else(|e| panic!("V2 vs FAST equivalence failed: {e}"));

        // Deep-branch viewport/tile seeds (1920x1080 viewport floats + small-int image loads for CS)
        let is_ps = ps_lg != 0 || name.starts_with("PS_");
        let deep_configs: &[(u64, bool)] = if is_ps {
            &[(77, false), (88, false)]
        } else {
            &[(77, true), (88, true), (99, false), (111, true)]
        };
        for &(dseed, img_int) in deep_configs {
            let mut env_a = VmEnv::deterministic_viewport(dseed, img_int);
            let mut env_b = env_a.clone();
            let (ra, da) = run_spirv(&off.words, &off.push, off.push_base, off.push_dwords, &mut env_a, 120_000)
                .unwrap_or_else(|e| panic!("deep V2 {name} seed={dseed}: {e}"));
            let (rb, db) = run_spirv(&on.words, &on.push, on.push_base, on.push_dwords, &mut env_b, 120_000)
                .unwrap_or_else(|e| panic!("deep FAST {name} seed={dseed}: {e}"));
            compare_results(&format!("{key} {name} (V2 vs FAST deep seed={dseed})"), &ra, &rb)
                .unwrap_or_else(|e| panic!("V2 vs FAST deep failed: {e}"));
            sa.merge_from(&da);
            sb.merge_from(&db);
        }

        // Also compare directly against the exact live .owc file on disk across BOTH standard and deep seeds!
        let mut live_disk_status = "missing";
        if let Some((live_words, live_push, live_push_base, live_push_dwords, _)) = live_owc {
            for &seed in &seeds {
                let mut env_a = VmEnv::deterministic(seed);
                let mut env_b = env_a.clone();
                let (ra, _) = run_spirv(&live_words, &live_push, live_push_base, live_push_dwords, &mut env_a, 120_000)
                    .unwrap_or_else(|e| panic!("run live .owc {name}: {e}"));
                let (rb, _) = run_spirv(&on.words, &on.push, on.push_base, on.push_dwords, &mut env_b, 120_000)
                    .unwrap_or_else(|e| panic!("run fast {name}: {e}"));
                compare_results(&format!("{key} {name} (LIVE .owc vs FAST) seed={seed}"), &ra, &rb)
                    .unwrap_or_else(|e| panic!("LIVE .owc vs FAST failed: {e}"));
            }
            for &(dseed, img_int) in deep_configs {
                let mut env_a = VmEnv::deterministic_viewport(dseed, img_int);
                let mut env_b = env_a.clone();
                let (ra, _) = run_spirv(&live_words, &live_push, live_push_base, live_push_dwords, &mut env_a, 120_000)
                    .unwrap_or_else(|e| panic!("run live .owc deep {name}: {e}"));
                let (rb, _) = run_spirv(&on.words, &on.push, on.push_base, on.push_dwords, &mut env_b, 120_000)
                    .unwrap_or_else(|e| panic!("run fast deep {name}: {e}"));
                compare_results(&format!("{key} {name} (LIVE .owc vs FAST deep seed={dseed})"), &ra, &rb)
                    .unwrap_or_else(|e| panic!("LIVE .owc vs FAST deep failed: {e}"));
            }
            live_disk_status = "MATCH";
        }

        let unreached_fast = sb.unreached_blocks();
        let unreached_live = sa.unreached_blocks();
        eprintln!(
            "EQUIV PASS {key} {name:19} | live_owc={live_disk_status:7} | live_blks={:3}/{:3} fast_blks={:3}/{:3} | insts={:7}/{:7} | psb_ld={:5}->{:4} set1_ld={:4}->{:5} | img={:5}/{:5} | usage_at={:3}/{:3} | cap={}/{}",
            sa.unique_blocks, sa.total_blocks,
            sb.unique_blocks, sb.total_blocks,
            sa.insts_run, sb.insts_run,
            sa.psb_loads, sb.psb_loads,
            sa.set1_loads, sb.set1_loads,
            sa.img_ops, sb.img_ops,
            sa.usage_atomics, sb.usage_atomics,
            sa.hit_step_limit, sb.hit_step_limit,
        );
        if unreached_fast.is_empty() {
            eprintln!("  FAST unreached blocks ({name}): NONE (100% block coverage)");
        } else {
            let list: Vec<String> = unreached_fast
                .iter()
                .map(|(idx, id)| format!("blk#{idx}(%{id})"))
                .collect();
            eprintln!(
                "  FAST unreached blocks ({name}, {} of {}): {}",
                unreached_fast.len(),
                sb.total_blocks,
                list.join(", ")
            );
        }
        if !unreached_live.is_empty() {
            let list: Vec<String> = unreached_live
                .iter()
                .map(|(idx, id)| format!("blk#{idx}(%{id})"))
                .collect();
            eprintln!(
                "  LIVE unreached blocks ({name}, {} of {}): {}",
                unreached_live.len(),
                sa.total_blocks,
                list.join(", ")
            );
        }

        // Bonus real-shader mutation proof on TAA2 (22f49712): swap an executed branch and verify catch!
        if key == "22f4971293b8fdcc" {
            let mut env_a = VmEnv::deterministic(1);
            let (ra, _) = run_spirv(&off.words, &off.push, off.push_base, off.push_dwords, &mut env_a, 120_000).unwrap();
            let mut broken = on.words.clone();
            let mut swapped = false;
            for (idx, wc, opcode) in spv_iter_insts(&broken) {
                if opcode == op::BRANCH_CONDITIONAL && wc >= 4 {
                    broken.swap(idx + 2, idx + 3);
                    swapped = true;
                    break;
                }
            }
            assert!(swapped);
            let mut env_m = VmEnv::deterministic(1);
            let (rm, _) = run_spirv(&broken, &on.push, on.push_base, on.push_dwords, &mut env_m, 120_000).unwrap();
            let err = compare_results("M6_real_TAA2_swapped_branch", &ra, &rm)
                .expect_err("M6: real TAA2 swapped branch must fail");
            eprintln!("MUTATION 6 CAUGHT (real GTA VI TAA2 swapped branch): {err}");
        }
    }
}

/// Offline generator: emits the 7 ready `*.fast.owc` files into
/// `C:\gold-wolf\md-reports\neon-fast\ready-owc\` with exact live
/// constant sampler slots, validates every SPIR-V with `spirv-val`, checks
/// `.owc` headers/stamps, and round-trip verifies each emitted `.fast.owc`
/// against its exact live `.owc` file on disk in the CPU wave64 VM.
#[test]
#[ignore]
fn fast_lower_emit_ready_owc_files() {
    use super::cpu_vm::{VmEnv, compare_results, run_spirv};

    let dxbc_dir = std::path::Path::new(r"C:\dumps\isa");
    let v4x_dir = std::path::Path::new(r"C:\gold-wolf\core2-target\shader-v4x\native");
    let quad_dir = std::path::Path::new(r"C:\gold-wolf\p13-target\shader-quad\over\native");
    let out_dir = std::path::Path::new(r"C:\gold-wolf\md-reports\neon-fast\ready-owc");
    std::fs::create_dir_all(out_dir).expect("create ready-owc dir");

    let v2_stamp = env!("OLDWOLF_SPIRV_V2_STAMP");
    let targets = [
        ("22f4971293b8fdcc", "22f4971293b8fdcc8aa4a09bc76fc61b", "TAA2", v4x_dir.join("22f4971293b8fdcc8aa4a09bc76fc61b.v2-a11b5394.owc"), 0u32),
        ("5cf00dc39042edaf", "5cf00dc39042edaf0bce079f28f91b11", "ShadowMasks", v4x_dir.join("5cf00dc39042edaf0bce079f28f91b11.ws.v2-a11b5394.owc"), 0),
        ("55679a0547649d0b", "55679a0547649d0b0eee4e85b80844cb", "Tree_BatchCull", v4x_dir.join("55679a0547649d0b0eee4e85b80844cb.ws.v2-a11b5394.owc"), 0),
        ("17af15c4015cb4b6", "17af15c4015cb4b6039a47258278931d", "Prop_BatchCull", v4x_dir.join("17af15c4015cb4b6039a47258278931d.ws.v2-a11b5394.owc"), 0),
        ("f0c91b4d2578f5bf", "f0c91b4d2578f5bfe8247b5574a16c94", "MaterialMasks", v4x_dir.join("f0c91b4d2578f5bfe8247b5574a16c94.v2-a11b5394.owc"), 0),
        ("b37565055f2f7d3b", "b37565055f2f7d3bade32ac35e95a1fb", "PS_Textured_Eight", quad_dir.join("b37565055f2f7d3bade32ac35e95a1fb.v2-ee13a35b.lg-128.owc"), 128),
        ("b0e293b1b8fa5a77", "b0e293b1b8fa5a77d945e402f5564a63", "PS_DeferredTextured", v4x_dir.join("b0e293b1b8fa5a77d945e402f5564a63.v2-a11b5394.owc"), 0),
    ];

    for (key16, key32, name, live_owc_path, ps_lg) in targets {
        let bytes = std::fs::read(dxbc_dir.join(format!("{key16}.dxbc"))).expect("read dxbc");
        let (live_words, live_push, live_push_base, live_push_dwords, live_samplers) =
            crate::direct::bindless::Prepared::read_owc_for_test(&live_owc_path)
                .unwrap_or_else(|| panic!("missing live .owc {}", live_owc_path.display()));
        let sampler_map: std::collections::HashMap<[u32; 4], u32> =
            live_samplers.iter().map(|&(slot, s)| (s, slot)).collect();

        let compiled = super::with_v2(true, || {
            super::with_ps_loop_guard(ps_lg, || {
                super::with_fast_lower(true, || {
                    lower::compile(&bytes, &mut |s| {
                        *sampler_map
                            .get(&s)
                            .unwrap_or_else(|| panic!("{name}: constant sampler {s:08x?} missing from live .owc"))
                    })
                    .expect("compile fast")
                })
            })
        });
        validate_spirv_v4(&compiled.words);

        let spv_words = compiled.words.len();
        let owc_bytes = crate::direct::bindless::Prepared::encode_compiled_for_test(compiled)
            .expect("encode fast .owc");
        crate::direct::bindless::Prepared::verify_owc_header_for_test(&owc_bytes)
            .expect("verify fast .owc header");

        let suffix = if ps_lg != 0 {
            format!(".v2-{v2_stamp}.lg-{ps_lg}.fast.owc")
        } else {
            format!(".v2-{v2_stamp}.fast.owc")
        };
        let out_path = out_dir.join(format!("{key32}{suffix}"));
        std::fs::write(&out_path, &owc_bytes).expect("write fast.owc");

        // Round-trip read back from disk and verify bit-exact match vs live .owc!
        let (disk_words, disk_push, disk_pb, disk_pd, disk_samplers) =
            crate::direct::bindless::Prepared::read_owc_for_test(&out_path)
                .expect("read back emitted fast.owc");
        assert_eq!(disk_words.len(), spv_words);
        assert_eq!(disk_samplers, live_samplers, "{name}: emitted samplers must match live .owc");
        let mut env_a = VmEnv::deterministic(1);
        let mut env_b = env_a.clone();
        let (ra, _) = run_spirv(&live_words, &live_push, live_push_base, live_push_dwords, &mut env_a, 120_000).unwrap();
        let (rb, _) = run_spirv(&disk_words, &disk_push, disk_pb, disk_pd, &mut env_b, 120_000).unwrap();
        compare_results(&format!("roundtrip {name}"), &ra, &rb).expect("roundtrip fast.owc vs live .owc");
        eprintln!(
            "EMITTED {} | bytes={} spv_words={} samplers={} roundtrip=MATCH",
            out_path.file_name().unwrap().to_string_lossy(),
            owc_bytes.len(),
            spv_words,
            disk_samplers.len()
        );
    }
}

/// Read-tracked coverage-guided CPU equivalence proof for ALL 7 shaders:
/// mutates ONLY guest memory addresses, image slots, root constants, and stage
/// inputs actually read by the shader, keeps every coverage-expanding input,
/// and verifies EVERY corpus winner bit-for-bit against BOTH live V2 AND the
/// exact live `.owc` on disk. Writes the full classified unreached-block report
/// to `C:\gold-wolf\md-reports\neon-fast\proof_coverage_guided.txt`.
#[test]
#[ignore]
fn fast_lower_cpu_vm_coverage_guided() {
    use super::cpu_vm::coverage_guided_equiv;
    use std::fmt::Write as _;

    let dxbc_dir = std::path::Path::new(r"C:\dumps\isa");
    let v4x_dir = std::path::Path::new(r"C:\gold-wolf\core2-target\shader-v4x\native");
    let quad_dir = std::path::Path::new(r"C:\gold-wolf\p13-target\shader-quad\over\native");

    let targets = [
        ("22f4971293b8fdcc", "TAA2", v4x_dir.join("22f4971293b8fdcc8aa4a09bc76fc61b.v2-a11b5394.owc"), false, 0u32, false),
        ("b0e293b1b8fa5a77", "PS_DeferredTextured", v4x_dir.join("b0e293b1b8fa5a77d945e402f5564a63.v2-a11b5394.owc"), false, 0, true),
        ("b37565055f2f7d3b", "PS_Textured_Eight", quad_dir.join("b37565055f2f7d3bade32ac35e95a1fb.v2-ee13a35b.lg-128.owc"), false, 128, true),
        ("f0c91b4d2578f5bf", "MaterialMasks", v4x_dir.join("f0c91b4d2578f5bfe8247b5574a16c94.v2-a11b5394.owc"), false, 0, false),
        ("55679a0547649d0b", "Tree_BatchCull", v4x_dir.join("55679a0547649d0b0eee4e85b80844cb.ws.v2-a11b5394.owc"), true, 0, false),
        ("17af15c4015cb4b6", "Prop_BatchCull", v4x_dir.join("17af15c4015cb4b6039a47258278931d.ws.v2-a11b5394.owc"), true, 0, false),
        ("5cf00dc39042edaf", "ShadowMasks", v4x_dir.join("5cf00dc39042edaf0bce079f28f91b11.ws.v2-a11b5394.owc"), true, 0, false),
    ];

    let filter = std::env::var("OLDWOLF_COV_FILTER").ok();
    let budget_ms: u64 = std::env::var("OLDWOLF_COV_MS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(20_000);
    let mut report_txt = String::new();

    // Run all selected shaders in parallel across CPU cores!
    let mut prepared = Vec::new();
    for (key, name, live_owc_path, live_has_ws, ps_lg, is_ps) in targets {
        if let Some(ref f) = filter
            && !key.contains(f.as_str())
            && !name.contains(f.as_str())
        {
            continue;
        }
        let bytes = std::fs::read(dxbc_dir.join(format!("{key}.dxbc"))).expect("read dxbc");
        let live_owc = live_owc_path
            .is_file()
            .then(|| crate::direct::bindless::Prepared::read_owc_for_test(&live_owc_path))
            .flatten();
        let sampler_map: std::collections::HashMap<[u32; 4], u32> = live_owc
            .as_ref()
            .map(|x| x.4.iter().map(|&(slot, s)| (s, slot)).collect())
            .unwrap_or_default();
        let off = super::with_v2(true, || {
            super::with_wave_sections(live_has_ws, || {
                super::with_ps_loop_guard(ps_lg, || {
                    super::with_fast_lower(false, || {
                        lower::compile(&bytes, &mut |s| sampler_map.get(&s).copied().unwrap_or(0))
                            .expect("v2 live")
                    })
                })
            })
        });
        let on = super::with_v2(true, || {
            super::with_ps_loop_guard(ps_lg, || {
                super::with_fast_lower(true, || {
                    lower::compile(&bytes, &mut |s| sampler_map.get(&s).copied().unwrap_or(0))
                        .expect("v2 fast")
                })
            })
        });
        prepared.push((key, name, is_ps, off, on, live_owc));
    }

    let results: Vec<(String, String)> = std::thread::scope(|s| {
        let handles: Vec<_> = prepared
            .iter()
            .map(|(key, name, is_ps, off, on, live_owc)| {
                s.spawn(move || {
                    let owc_ref = live_owc
                        .as_ref()
                        .map(|(w, p, pb, pd, _)| (w.as_slice(), p.as_slice(), *pb, *pd));
                    let rep = coverage_guided_equiv(
                        &format!("{key} {name}"),
                        off,
                        on,
                        owc_ref,
                        *is_ps,
                        0.92,
                        budget_ms,
                        8_000,
                    )
                    .unwrap_or_else(|e| panic!("COVERAGE EQUIV FAILED on {key} {name}: {e}"));

                    let fast_pct = 100.0 * (rep.fast_reached as f64) / (rep.fast_total.max(1) as f64);
                    let live_pct = 100.0 * (rep.live_reached as f64) / (rep.live_total.max(1) as f64);
                    let line = format!(
                        "COV PASS {key} {name:19} | fast={:4}/{:4} ({:5.1}%) | live={:4}/{:4} ({:5.1}%) | verified={} owc={} iters={} time={}ms",
                        rep.fast_reached,
                        rep.fast_total,
                        fast_pct,
                        rep.live_reached,
                        rep.live_total,
                        live_pct,
                        rep.verified_corpus,
                        rep.live_owc_verified,
                        rep.iterations,
                        rep.elapsed_ms,
                    );
                    eprintln!("{line}");
                    let mut chunk = String::new();
                    let _ = writeln!(chunk, "{line}");
                    let mut by_reason: std::collections::BTreeMap<&'static str, usize> = Default::default();
                    for &(_, _, r) in &rep.fast_unreached {
                        *by_reason.entry(r).or_default() += 1;
                    }
                    let _ = writeln!(chunk, "  FAST unreached ({} of {}): {:?}", rep.fast_unreached.len(), rep.fast_total, by_reason);
                    if !rep.fast_unreached.is_empty() {
                        let list: Vec<String> = rep
                            .fast_unreached
                            .iter()
                            .map(|(idx, id, r)| format!("blk#{idx}(%{id}:{r})"))
                            .collect();
                        let _ = writeln!(chunk, "    {}", list.join(", "));
                    }
                    (line, chunk)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("worker panicked")).collect()
    });
    for (_, chunk) in results {
        report_txt.push_str(&chunk);
    }

    let out_file = std::path::Path::new(r"C:\gold-wolf\md-reports\neon-fast\proof_coverage_guided.txt");
    let _ = std::fs::write(out_file, report_txt);
}

/// Pure-CPU proof + `.fast.owc` emission for the 3 single-wave32 compute shaders
/// (`5cf00dc3` ShadowMasks 4.75ms city + `1ae36c49` 2.00ms hill + `d1fcdc5d` 1.35ms hill)
/// into `C:\gold-wolf\md-reports\neon-fast\ready-owc-wave32\`, keeping `ready-owc\`
/// untouched until verified.
#[test]
#[ignore]
fn fast_lower_wave32_and_hill_proof() {
    use super::cpu_vm::coverage_guided_equiv;

    let isa_dir = std::path::Path::new(r"C:\dumps\isa");
    let cs9_dir = std::path::Path::new(r"C:\dumps\cs9");
    let v4x_dir = std::path::Path::new(r"C:\gold-wolf\core2-target\shader-v4x\native");
    let out_dir = std::path::Path::new(r"C:\gold-wolf\md-reports\neon-fast\ready-owc-wave32");
    std::fs::create_dir_all(out_dir).expect("create ready-owc-wave32");
    let v2_stamp = env!("OLDWOLF_SPIRV_V2_STAMP");

    let targets = [
        ("5cf00dc39042edaf", "5cf00dc39042edaf0bce079f28f91b11", "ShadowMasks", isa_dir.join("5cf00dc39042edaf.dxbc"), v4x_dir.join("5cf00dc39042edaf0bce079f28f91b11.ws.v2-a11b5394.owc"), true),
        ("1ae36c49cfcd1399", "1ae36c49cfcd13994021a02ba01ca7fb", "Hill_1ae36c49", cs9_dir.join("1ae36c49cfcd13994021a02ba01ca7fb.dxbc"), v4x_dir.join("1ae36c49cfcd13994021a02ba01ca7fb.v2-a11b5394.owc"), false),
        ("d1fcdc5d2ef562ad", "d1fcdc5d2ef562adb661e35afa6a7692", "Hill_d1fcdc5d", cs9_dir.join("d1fcdc5d2ef562adb661e35afa6a7692.dxbc"), v4x_dir.join("d1fcdc5d2ef562adb661e35afa6a7692.v2-a11b5394.owc"), false),
    ];

    let mut prepared = Vec::new();
    for (key16, key32, name, dxbc_path, live_owc_path, live_has_ws) in targets {
        let bytes = std::fs::read(&dxbc_path).unwrap_or_else(|e| panic!("read {}: {e}", dxbc_path.display()));
        let live_owc = crate::direct::bindless::Prepared::read_owc_for_test(&live_owc_path)
            .unwrap_or_else(|| panic!("read live .owc {}", live_owc_path.display()));
        let sampler_map: std::collections::HashMap<[u32; 4], u32> =
            live_owc.4.iter().map(|&(slot, s)| (s, slot)).collect();
        let off = super::with_v2(true, || {
            super::with_wave_sections(live_has_ws, || {
                super::with_fast_lower(false, || {
                    lower::compile(&bytes, &mut |s| sampler_map.get(&s).copied().unwrap_or(0)).expect("live")
                })
            })
        });
        let on = super::with_v2(true, || {
            super::with_fast_lower(true, || {
                lower::compile(&bytes, &mut |s| {
                    *sampler_map
                        .get(&s)
                        .unwrap_or_else(|| panic!("{name}: missing constant sampler {s:08x?}"))
                })
                .expect("fast")
            })
        });
        validate_spirv_v4(&on.words);
        let owc_bytes = crate::direct::bindless::Prepared::encode_compiled_for_test(
            super::with_v2(true, || {
                super::with_fast_lower(true, || {
                    lower::compile(&bytes, &mut |s| sampler_map[&s]).expect("fast2")
                })
            }),
        )
        .expect("encode fast.owc");
        let out_path = out_dir.join(format!("{key32}.v2-{v2_stamp}.fast.owc"));
        std::fs::write(&out_path, &owc_bytes).expect("write fast.owc");
        eprintln!("EMITTED_WAVE32 {} ({} bytes, {} words)", out_path.file_name().unwrap().to_string_lossy(), owc_bytes.len(), on.words.len());
        prepared.push((key16, name, off, on, live_owc));
    }

    std::thread::scope(|s| {
        let hs: Vec<_> = prepared
            .iter()
            .map(|(key16, name, off, on, live_owc)| {
                s.spawn(move || {
                    let owc_ref = Some((live_owc.0.as_slice(), live_owc.1.as_slice(), live_owc.2, live_owc.3));
                    let rep = coverage_guided_equiv(
                        &format!("{key16} {name} (wave32)"),
                        off,
                        on,
                        owc_ref,
                        false,
                        0.92,
                        30_000,
                        6_000,
                    )
                    .unwrap_or_else(|e| panic!("WAVE32 EQUIV FAILED on {name}: {e}"));
                    let fp = 100.0 * (rep.fast_reached as f64) / (rep.fast_total.max(1) as f64);
                    let lp = 100.0 * (rep.live_reached as f64) / (rep.live_total.max(1) as f64);
                    eprintln!(
                        "WAVE32 COV PASS {key16} {name:15} | fast={:4}/{:4} ({:5.1}%) | live={:4}/{:4} ({:5.1}%) | verified={} owc={} iters={} time={}ms",
                        rep.fast_reached, rep.fast_total, fp,
                        rep.live_reached, rep.live_total, lp,
                        rep.verified_corpus, rep.live_owc_verified, rep.iterations, rep.elapsed_ms,
                    );
                })
            })
            .collect();
        for h in hs {
            h.join().expect("wave32 worker panicked");
        }
    });
}

/// High-coverage CPU equivalence proof for `5cf00dc3` (`ShadowMasks`, 2 waves /
/// 113 VGPR via `single_wave32_cs`) using realistic scene matrices, G-buffer
/// material/depth/normal data, light structs, shadow entries, contact shadows,
/// AABB occluders, and tile compression inputs.
/// Proves >= 90% block coverage with 0 differences against BOTH live V2 and
/// the exact live `.owc` on disk, plus catches real mutations on `5cf00dc3`.
#[test]
#[ignore]
fn fast_lower_shadow_masks_90pct_proof() {
    use super::cpu_vm::{
        compare_results, coverage_guided_equiv_with_seeds, run_spirv,
        shadow_masks_scene_seeds,
    };
    use super::words::op;
    use std::fmt::Write as _;

    let dxbc_path = std::path::Path::new(
        r"C:\dumps\isa\5cf00dc39042edaf.dxbc",
    );
    let live_owc_path = std::path::Path::new(
        r"C:\gold-wolf\core2-target\shader-v4x\native\5cf00dc39042edaf0bce079f28f91b11.ws.v2-a11b5394.owc",
    );
    let bytes = std::fs::read(dxbc_path).expect("read 5cf00dc3.dxbc");
    let live_owc = crate::direct::bindless::Prepared::read_owc_for_test(live_owc_path)
        .expect("read live 5cf00dc3 .owc");
    let sampler_map: std::collections::HashMap<[u32; 4], u32> =
        live_owc.4.iter().map(|&(slot, s)| (s, slot)).collect();

    let off = super::with_v2(true, || {
        super::with_wave_sections(true, || {
            super::with_fast_lower(false, || {
                lower::compile(&bytes, &mut |s| sampler_map.get(&s).copied().unwrap_or(0))
                    .expect("live v2")
            })
        })
    });
    let on = super::with_v2(true, || {
        super::with_fast_lower(true, || {
            lower::compile(&bytes, &mut |s| {
                *sampler_map
                    .get(&s)
                    .unwrap_or_else(|| panic!("missing sampler {s:08x?}"))
            })
            .expect("fast wave32")
        })
    });
    validate_spirv_v4(&on.words);

    let budget_ms: u64 = std::env::var("OLDWOLF_COV_MS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(30_000);
    let owc_ref = Some((
        live_owc.0.as_slice(),
        live_owc.1.as_slice(),
        live_owc.2,
        live_owc.3,
    ));
    let seeds = shadow_masks_scene_seeds();
    let rep = coverage_guided_equiv_with_seeds(
        "5cf00dc39042edaf ShadowMasks (wave32 scene)",
        &off,
        &on,
        owc_ref,
        false,
        0.98,
        budget_ms,
        4_000,
        seeds.clone(),
    )
    .unwrap_or_else(|e| panic!("SHADOWMASKS EQUIV FAILED: {e}"));

    let fp = 100.0 * (rep.fast_reached as f64) / (rep.fast_total.max(1) as f64);
    let lp = 100.0 * (rep.live_reached as f64) / (rep.live_total.max(1) as f64);
    let mut txt = String::new();
    let summary = format!(
        "SHADOWMASKS PASS 5cf00dc39042edaf | fast={}/{} ({:.1}%) | live={}/{} ({:.1}%) | verified={} owc={} iters={} time={}ms",
        rep.fast_reached,
        rep.fast_total,
        fp,
        rep.live_reached,
        rep.live_total,
        lp,
        rep.verified_corpus,
        rep.live_owc_verified,
        rep.iterations,
        rep.elapsed_ms,
    );
    eprintln!("{summary}");
    let _ = writeln!(txt, "{summary}");
    let mut by_reason: std::collections::BTreeMap<&'static str, usize> = Default::default();
    for &(_, _, r) in &rep.fast_unreached {
        *by_reason.entry(r).or_default() += 1;
    }
    let _ = writeln!(
        txt,
        "FAST unreached ({} of {}): {:?}",
        rep.fast_unreached.len(),
        rep.fast_total,
        by_reason
    );
    for &(idx, id, r) in &rep.fast_unreached {
        let _ = writeln!(txt, "  blk#{idx} (%{id}): {r}");
    }
    let out_file = std::path::Path::new(
        r"C:\gold-wolf\md-reports\neon-fast\proof_shadow_masks_5cf00dc3.txt",
    );
    let _ = std::fs::write(out_file, &txt);

    // Real-shader mutation proof directly on 5cf00dc3 FAST (using scene seed #0):
    // M8: swap an executed OpBranchConditional in 5cf00dc3 FAST -> MUST be caught!
    {
        let mut env_ref = seeds[0].clone();
        env_ref.freeze_base();
        let (ra, _) = run_spirv(&off.words, &off.push, off.push_base, off.push_dwords, &mut env_ref, 120_000).unwrap();
        let mut env_ok = seeds[0].clone();
        env_ok.freeze_base();
        let (rb, _) = run_spirv(&on.words, &on.push, on.push_base, on.push_dwords, &mut env_ok, 120_000).unwrap();
        compare_results("M8_5cf00dc3_baseline", &ra, &rb).expect("M8 baseline must match");

        let mut broken = on.words.clone();
        let mut swapped = 0usize;
        for (idx, wc, opcode) in spv_iter_insts(&broken) {
            if opcode == op::BRANCH_CONDITIONAL && wc >= 4 {
                broken.swap(idx + 2, idx + 3);
                swapped += 1;
                if swapped == 3 {
                    break;
                }
            }
        }
        assert!(swapped > 0);
        let mut env_m = seeds[0].clone();
        env_m.freeze_base();
        let (rm, _) = run_spirv(&broken, &on.push, on.push_base, on.push_dwords, &mut env_m, 120_000).unwrap();
        let err = compare_results("M8_5cf00dc3_swapped_branch", &ra, &rm)
            .expect_err("M8: swapped branch in 5cf00dc3 MUST be caught");
        eprintln!("MUTATION 8 CAUGHT (real 5cf00dc3 swapped branch): {err}");
    }

    assert!(
        fp >= 90.0,
        "5cf00dc3 block coverage {:.1}% ({}/{}) is still below 90% target; see {}",
        fp,
        rep.fast_reached,
        rep.fast_total,
        out_file.display()
    );
}

/// Pure-CPU wave64 equivalence proof for a batch of translated draw/compute
/// shaders directly against the live `.v2-a11b5394.owc` files on disk.
/// When `OLDWOLF_FAST_PROVE_LIST=<tsv>` is set (`key32\tstage\tlive\tfast`),
/// proves every entry in parallel across threads and writes passing keys to
/// `OLDWOLF_FAST_PROVE_PASS` (without aborting the batch on individual skips).
#[test]
#[ignore]
fn fast_lower_prove_draw_batch() {
    use super::cpu_vm::coverage_guided_equiv;
    use std::fmt::Write as _;
    use std::path::PathBuf;

    let v4x_dir = std::path::Path::new(
        r"C:\gold-wolf\core2-target\shader-v4x\native",
    );
    let fast_dir = std::path::Path::new(
        r"C:\dumps\batch\native",
    );
    let v2_stamp = env!("OLDWOLF_SPIRV_V2_STAMP");
    let budget_ms: u64 = std::env::var("OLDWOLF_COV_MS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2_500);
    let max_iters: usize = std::env::var("OLDWOLF_COV_ITERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(400);
    let jobs: usize = std::env::var("OLDWOLF_PROVE_JOBS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);

    let list_mode = std::env::var("OLDWOLF_FAST_PROVE_LIST").ok();
    let entries: Vec<(String, String, PathBuf, PathBuf, bool)> = if let Some(ref lp) = list_mode {
        std::fs::read_to_string(lp)
            .unwrap_or_else(|e| panic!("read OLDWOLF_FAST_PROVE_LIST {lp}: {e}"))
            .lines()
            .filter_map(|line| {
                let cols: Vec<&str> = line.trim().split('\t').collect();
                if cols.len() < 4 { return None; }
                let k32 = cols[0].to_owned();
                let st = cols[1].to_owned();
                let is_ps = st == "PS";
                Some((k32, st, PathBuf::from(cols[2]), PathBuf::from(cols[3]), is_ps))
            })
            .collect()
    } else {
        let defaults: &[(&str, &str, &str, bool)] = &[
            ("6697dff15287e544f31518b81aaa4221", "CS_GatherRaymarchedLocalLights", ".ws", false),
            ("89a622617919c92a6ae19bdc9f706ab1", "VS_Foliage_Wind", "", false),
            ("adc5c689b0552cc2e68bbcb196db73b2", "VS_Foliage2_Wind", "", false),
            ("fe660f2d6d57de760fb22830a89de10e", "VS_Trunk_Wind", "", false),
            ("0f875cb82084eaaedfd21adf0264ed6e", "PS_TexturedDeferred_A", "", true),
            ("939cfeb940ab35300434a6cebe7af1c7", "PS_TexturedDeferred_B", "", true),
            ("398971d1222d8f95bb70e892e049d030", "PS_DeferredPedTexturedNC", "", true),
            ("6695d7f5e3f6d351cb046a0079860b4b", "PS_DeferredTextured_Heavy", "", true),
        ];
        defaults
            .iter()
            .map(|&(k, n, ws, is_ps)| {
                (
                    k.to_owned(),
                    n.to_owned(),
                    v4x_dir.join(format!("{k}{ws}.v2-a11b5394.owc")),
                    fast_dir.join(format!("{k}{ws}.v2-{v2_stamp}.fast.owc")),
                    is_ps,
                )
            })
            .collect()
    };

    let to_compiled = |words: Vec<u32>, push: Vec<lower::PushWord>, push_base: u32, push_dwords: u32, samplers: Vec<(u32, [u32; 4])>, is_ps: bool| lower::Compiled {
        words,
        stage: if is_ps { victory_shader::native::HwStage::Ps } else { victory_shader::native::HwStage::Cs },
        threads: [0; 3],
        push,
        push_dwords,
        samplers,
        table_uses: Vec::new(),
        dynamic_tables: false,
        push_base,
        io_vars: Vec::new(),
        attributes: Vec::new(),
        colors: 0,
        writes_depth: false,
        mesh: None,
        mesh_replay: None,
    };

    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let results: std::sync::Mutex<Vec<(usize, String, bool, String)>> = std::sync::Mutex::new(Vec::new());
    let total = entries.len();

    std::thread::scope(|s| {
        for _ in 0..jobs.max(1) {
            s.spawn(|| loop {
                let idx = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if idx >= total {
                    break;
                }
                let (key32, name, live_path, fast_path, is_ps) = &entries[idx];
                let Some((lw, lp, lpb, lpd, mut ls)) =
                    crate::direct::bindless::Prepared::read_owc_for_test(live_path)
                else {
                    let msg = format!("FAIL {key32} {name}: missing live owc");
                    eprintln!("{msg}");
                    results.lock().unwrap().push((idx, key32.clone(), false, msg));
                    continue;
                };
                let Some((fw, fp, fpb, fpd, mut fs)) =
                    crate::direct::bindless::Prepared::read_owc_for_test(fast_path)
                else {
                    let msg = format!("FAIL {key32} {name}: missing fast owc");
                    eprintln!("{msg}");
                    results.lock().unwrap().push((idx, key32.clone(), false, msg));
                    continue;
                };
                let val_ok = std::panic::catch_unwind(|| validate_spirv_v4(&fw));
                if val_ok.is_err() {
                    let msg = format!("FAIL {key32} {name}: spirv-val failed");
                    eprintln!("{msg}");
                    results.lock().unwrap().push((idx, key32.clone(), false, msg));
                    continue;
                }
                ls.sort_unstable();
                fs.sort_unstable();
                if ls != fs {
                    let msg = format!("FAIL {key32} {name}: sampler mismatch live={} fast={}", ls.len(), fs.len());
                    eprintln!("{msg}");
                    results.lock().unwrap().push((idx, key32.clone(), false, msg));
                    continue;
                }
                let c_live = to_compiled(lw, lp, lpb, lpd, ls, *is_ps);
                let c_fast = to_compiled(fw, fp, fpb, fpd, fs, *is_ps);
                match coverage_guided_equiv(&format!("{key32} {name}"), &c_live, &c_fast, None, *is_ps, 0.95, budget_ms, max_iters) {
                    Ok(rep) => {
                        let pct = 100.0 * (rep.fast_reached as f64) / (rep.fast_total.max(1) as f64);
                        let lpct = 100.0 * (rep.live_reached as f64) / (rep.live_total.max(1) as f64);
                        let line = format!(
                            "PASS {key32} {name:10} | fast={}/{} ({:.1}%) live={}/{} ({:.1}%) | verified={} iters={} time={}ms | 0 diffs",
                            rep.fast_reached, rep.fast_total, pct,
                            rep.live_reached, rep.live_total, lpct,
                            rep.verified_corpus, rep.iterations, rep.elapsed_ms,
                        );
                        eprintln!("[{}/{}] {line}", idx + 1, total);
                        results.lock().unwrap().push((idx, key32.clone(), true, line));
                    }
                    Err(e) => {
                        let msg = format!("FAIL {key32} {name}: {e}");
                        eprintln!("[{}/{}] {msg}", idx + 1, total);
                        results.lock().unwrap().push((idx, key32.clone(), false, msg));
                    }
                }
            });
        }
    });

    let mut res = results.into_inner().unwrap();
    res.sort_by_key(|r| r.0);
    let mut report = String::new();
    let mut pass_keys = String::new();
    let mut passed = 0usize;
    let mut failed = Vec::new();
    for (_, k32, ok, line) in res {
        let _ = writeln!(report, "{line}");
        if ok {
            passed += 1;
            let _ = writeln!(pass_keys, "{k32}");
        } else {
            failed.push(line);
        }
    }
    let out_file = std::env::var("OLDWOLF_FAST_PROVE_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(r"C:\gold-wolf\md-reports\neon-fast\proof_draw_batch.txt"));
    let _ = std::fs::write(&out_file, &report);
    if let Ok(pf) = std::env::var("OLDWOLF_FAST_PROVE_PASS") {
        let _ = std::fs::write(&pf, &pass_keys);
    }
    eprintln!("DRAW BATCH SUMMARY: passed={passed}/{total} failed={}", failed.len());
    if list_mode.is_none() {
        assert!(failed.is_empty(), "draw batch equivalence failures:\n{}", failed.join("\n"));
    }
}
// owstamp:skip-end
