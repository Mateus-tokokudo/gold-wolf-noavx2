//! Runs small programs given as files on the card, to see what its driver makes
//! of them: `OLDWOLF_TRY_SPV=a.spv;b.spv <test exe> --ignored try_programs --nocapture`.
//! Each has a push constant with an address: 64 words in, then 64 words out.
//! `OLDWOLF_TRY_PLAIN=1`: built without the driver's optimizer.

use anyhow::Result;
use ash::vk;

use crate::{
    gpu::Gpu,
    memory::{Buffer, Placement},
};

#[test]
#[ignore = "a tool, needs OLDWOLF_TRY_SPV"]
fn try_programs() -> Result<()> {
    let gpu = Gpu::open()?;
    let d = &gpu.device;
    let data = Buffer::new(&gpu, 512, Placement::Mapped)?;
    let words = unsafe { std::slice::from_raw_parts_mut(data.mapping().unwrap().as_ptr().cast::<u32>(), 128) };
    let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(8)];
    let layout =
        unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push), None)? };
    let pool = unsafe {
        d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)?
    };
    let flags = if std::env::var_os("OLDWOLF_TRY_PLAIN").is_some() {
        vk::PipelineCreateFlags::DISABLE_OPTIMIZATION
    } else {
        vk::PipelineCreateFlags::empty()
    };
    for file in std::env::var("OLDWOLF_TRY_SPV")?.split(';') {
        for (i, word) in words.iter_mut().enumerate() {
            // Like the title's: directions, the mark of no ray, all bits.
            *word = match i {
                64.. => 0xDEAD,
                _ if i % 8 == 7 => u32::MAX,
                _ if i % 8 == 6 => 1 << 30 | i as u32,
                _ if i % 8 == 5 => 0,
                _ => 0x7F_F7FF + i as u32,
            };
        }
        unsafe {
            let code = ash::util::read_spv(&mut std::io::Cursor::new(std::fs::read(file)?))?;
            let module = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout).flags(flags)];
            let made = d.create_compute_pipelines(vk::PipelineCache::null(), &info, None);
            let pipeline = made.map_err(|(_, e)| e)?[0];
            d.destroy_shader_module(module, None);
            let cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1),
            )?[0];
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, &data.address.to_le_bytes());
            d.cmd_dispatch(cmd, 1, 1, 1);
            let done = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&done));
            d.end_command_buffer(cmd)?;
            let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&commands)], fence)?;
            d.wait_for_fences(&[fence], true, 5_000_000_000)?;
            d.destroy_fence(fence, None);
            d.destroy_pipeline(pipeline, None);
        }
        eprintln!("TRIED {file} {:x?} -> {:x?}", &words[..8], &words[64..72]);
    }
    unsafe {
        d.destroy_command_pool(pool, None);
        d.destroy_pipeline_layout(layout, None);
    }
    Ok(())
}
