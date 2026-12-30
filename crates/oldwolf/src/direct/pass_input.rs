//! In a dumped frame: what the card reads for a pass that is timed apart
//! (`OLDWOLF_SPLIT_CS`), written next to the frame dump as
//! `oldwolf-pass-input-<shader>-<n>.bin`.
//!
//! 0x0000 push constants; 0x1000 / 0x2000 the 64 records from push[4] /
//! push[5] on the card, 0x3000 / 0x4000 the same ones the CPU holds. For the
//! passes in `FOLLOW` also the memory behind their buffer records.

use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicU32, Ordering},
};

use anyhow::{Context, Result};
use ash::vk;

use super::bindless::Shared;
use crate::{
    gpu::Gpu,
    memory::{Buffer, Placement},
};

const BYTES: u64 = 0x40000;
const RECORDS: u64 = 64 * 32;
/// (shader, record inside 0x1000.., bytes, place): buffer records only.
const FOLLOW: [(&str, u64, u32, u64); 3] = [
    ("19e89ccf3d258209", 0x1000, 0x1000, 0x8000),
    ("19e89ccf3d258209", 0x2000, 0x1000, 0xa000),
    ("19e89ccf3d258209", 0x2020, 0x4000, 0x10000),
];

#[repr(C)]
struct Push {
    record: u64,
    to: u64,
    words: u32,
    pad: u32,
}

fn pipeline(gpu: &Gpu) -> Option<(vk::PipelineLayout, vk::Pipeline)> {
    static MADE: OnceLock<Option<(vk::PipelineLayout, vk::Pipeline)>> = OnceLock::new();
    *MADE.get_or_init(|| {
        let make = || -> Result<_> {
            let d = &gpu.device;
            let spv = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_pass_input.spv"));
            let words = ash::util::read_spv(&mut std::io::Cursor::new(&spv[..]))?;
            let stage = vk::ShaderStageFlags::COMPUTE;
            let push = [vk::PushConstantRange::default().stage_flags(stage).size(size_of::<Push>() as u32)];
            // SAFETY: the create infos outlive the calls; the objects live as long as the device.
            unsafe {
                let layout =
                    d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push), None)?;
                let module = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?;
                let info = vk::ComputePipelineCreateInfo::default()
                    .layout(layout)
                    .stage(vk::PipelineShaderStageCreateInfo::default().stage(stage).module(module).name(c"main"));
                let made = d.create_compute_pipelines(vk::PipelineCache::null(), &[info], None);
                d.destroy_shader_module(module, None);
                Ok((layout, made.map_err(|(_, e)| e)?[0]))
            }
        };
        make().inspect_err(|e| eprintln!("oldwolf pass input pipeline failed | {e:#}")).ok()
    })
}

/// Records the copies. The caller's compute state is gone afterwards.
pub(super) unsafe fn record(
    gpu: &Arc<Gpu>,
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    shader: &str,
    push: &[u32],
    shared: &Shared,
) -> Result<Option<Moved>> {
    let out = Arc::new(Buffer::new(gpu, BYTES, Placement::Mapped)?);
    let map = out.mapping().context("pass input is not mapped")?.as_ptr().cast::<u8>();
    let (card, host) = {
        let s = shared.lock().unwrap_or_else(|e| e.into_inner());
        (s.records.context("no records")?.1, s.records_host)
    };
    let bases = [push.get(4), push.get(5)];
    let mut copies = Vec::new();
    // SAFETY: `out` is BYTES long and outlives the batch (dropped after the
    // read below); a record base in the push constants is inside the table.
    unsafe {
        map.write_bytes(0, BYTES as usize);
        map.cast::<u32>().copy_from_nonoverlapping(push.as_ptr(), push.len().min(1024));
        for (i, base) in bases.into_iter().enumerate() {
            let Some(&base) = base.filter(|&&b| b > 0 && b + 64 <= super::bindless::CANONICAL_VIEWS) else { continue };
            let (from, i) = (u64::from(base) * 32, i as u64);
            copies.push(vk::BufferCopy { src_offset: from, dst_offset: 0x1000 + 0x1000 * i, size: RECORDS });
            map.add(0x3000 + 0x1000 * i as usize)
                .copy_from_nonoverlapping((host + from as usize) as *const u8, RECORDS as usize);
        }
        let all = |device: &ash::Device| {
            let barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier));
        };
        all(device);
        if !copies.is_empty() {
            device.cmd_copy_buffer(cmd, card, out.handle, &copies);
        }
        all(device);
        if let Some((layout, pipeline)) = pipeline(gpu) {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            for (_, record, bytes, to) in FOLLOW.iter().filter(|f| super::table_image_trace::matches_hash(shader, f.0)) {
                let words = bytes / 4;
                let push = Push { record: out.address + record, to: out.address + to, words, pad: 0 };
                let bytes = std::slice::from_raw_parts((&raw const push).cast::<u8>(), size_of::<Push>());
                device.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, bytes);
                device.cmd_dispatch(cmd, words.div_ceil(64), 1, 1);
            }
        }
        all(device);
    }
    // SAFETY: as above, `cmd` is open and the followed memory is in `out`.
    let moved = unsafe { Moved::new(gpu, device, cmd, shader, push, card, &out)? };
    static N: AtomicU32 = AtomicU32::new(0);
    let name = format!("oldwolf-pass-input-{}-{}.bin", shader, N.fetch_add(1, Ordering::Relaxed));
    std::thread::spawn(move || {
        // Far longer than a batch waits: the card is done with `out`.
        std::thread::sleep(std::time::Duration::from_secs(10));
        let folder = crate::live::live_file_path().and_then(|p| p.parent().map(std::path::Path::to_owned)).unwrap_or_default();
        let Some(map) = out.mapping() else { return };
        // SAFETY: mapped for BYTES, no writer left.
        let bytes = unsafe { std::slice::from_raw_parts(map.as_ptr().cast::<u8>(), BYTES as usize) };
        match std::fs::write(folder.join(&name), bytes) {
            Ok(()) => eprintln!("oldwolf pass input | {name}"),
            Err(e) => eprintln!("oldwolf pass input failed | {name} {e}"),
        }
    });
    Ok(moved)
}

/// The followed memory once more, on the card, for a run that reads it there.
pub(super) struct Moved {
    card: vk::Buffer,
    /// (place in the record table, the title's address, the copy's).
    records: Vec<(u64, [u32; 2], [u32; 2])>,
}

impl Moved {
    unsafe fn new(
        gpu: &Arc<Gpu>,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        shader: &str,
        push: &[u32],
        card: vk::Buffer,
        out: &Buffer,
    ) -> Result<Option<Self>> {
        // The list copy holds 20 volumes.
        if !super::table_image_trace::matches_hash(shader, FOLLOW[0].0) || push.get(6).is_none_or(|&n| n > 20) {
            return Ok(None);
        }
        // Kept for good: a few dumps of BYTES each.
        let local = std::mem::ManuallyDrop::new(Buffer::new(gpu, BYTES, Placement::Local)?);
        let map = out.mapping().context("pass input is not mapped")?.as_ptr().cast::<u8>();
        let records = FOLLOW
            .iter()
            .map(|&(_, record, _, to)| {
                let (word, slot) = (if record < 0x2000 { 4 } else { 5 }, (record & 0xfff) / 32);
                let at = (u64::from(push[word]) + slot) * 32;
                // SAFETY: the CPU's copy of the record, inside `out`.
                let old = unsafe { map.add(record as usize + 0x2000).cast::<[u32; 2]>().read() };
                let new = local.address + to;
                (at, old, [new as u32, (new >> 32) as u32 | old[1] & 0xffff_0000])
            })
            .collect();
        // SAFETY: both buffers are BYTES long; the caller's barrier follows.
        unsafe {
            device.cmd_copy_buffer(cmd, out.handle, local.handle, &[vk::BufferCopy::default().size(BYTES)]);
        }
        Ok(Some(Self { card, records }))
    }

    /// Points the records at the copy, or back at the title's memory.
    pub(super) unsafe fn point(&self, device: &ash::Device, cmd: vk::CommandBuffer, at_copy: bool) {
        for (at, old, new) in &self.records {
            let words = if at_copy { new } else { old };
            // SAFETY: eight bytes of a record, outside a render pass.
            unsafe {
                let bytes = std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), 8);
                device.cmd_update_buffer(cmd, self.card, *at, bytes);
            }
        }
    }
}
