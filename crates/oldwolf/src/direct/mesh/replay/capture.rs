//! One opt-in snapshot of the terrain mesh exports consumed by rasterization.
//! The file stores buffer-relative indices and contains no Vulkan addresses.

use std::{
    fs::OpenOptions,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    sync::{Arc, OnceLock, atomic::{AtomicBool, Ordering::{AcqRel, Relaxed, Release}}},
};

use anyhow::Context;

use super::{
    Buffer, DRAW_BYTES, Gpu, HEADER_BYTES, Placement, Prepared, Replay, Result,
    create_pipeline, ensure, push_bytes, vk,
};
use crate::direct::indirect::Submission;

pub(super) const SHADERS: &str = "vs=a6a6702e5c2a8ba9 ps=43fc2af1f70920f1";
const TARGET_REPLAY: Replay = Replay { vertices: 128, primitives: 128, vertex_bytes: 128 };
const SELECT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_mesh_select.spv"));
const COPY_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_mesh_copy.spv"));
const MAX_COPY_BYTES: u64 = 16 << 20;
const OUTPUT_START: u64 = 32;
const VERTEX_BYTES: u64 = 129 * 128;
const INDEX_BYTES: u64 = 128 * 12;
const GROUP_BYTES: u64 = VERTEX_BYTES + INDEX_BYTES + DRAW_BYTES as u64;
const MAX_STAGING_GROUPS: u32 = ((MAX_COPY_BYTES - OUTPUT_START) / GROUP_BYTES) as u32;
const MAGIC: &[u8; 8] = b"OWMESH1\0";

static PENDING: AtomicBool = AtomicBool::new(false);
static SAVED: AtomicBool = AtomicBool::new(false);

fn path() -> Option<&'static Path> {
    static PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
    PATH.get_or_init(|| std::env::var_os("OLDWOLF_MESH_OUTPUT_CAPTURE")
        .filter(|value| !value.is_empty() && value != "0").map(PathBuf::from)).as_deref()
}

pub(super) fn armed() -> bool {
    path().is_some() && !SAVED.load(Relaxed) && !PENDING.load(Relaxed)
}

pub(super) struct Pipelines {
    gpu: Arc<Gpu>,
    pub(super) select: vk::Pipeline,
    pub(super) copy: vk::Pipeline,
}

impl Pipelines {
    pub(super) fn new(gpu: &Arc<Gpu>, layout: vk::PipelineLayout) -> Result<Self> {
        let select_words = ash::util::read_spv(&mut std::io::Cursor::new(SELECT_SPV))?;
        let copy_words = ash::util::read_spv(&mut std::io::Cursor::new(COPY_SPV))?;
        let select = create_pipeline(
            gpu, layout, vk::PipelineCache::null(), &select_words,
            c"select_mesh", vk::PipelineCreateFlags::empty(),
        )?;
        let copy = match create_pipeline(
            gpu, layout, vk::PipelineCache::null(), &copy_words,
            c"copy_mesh", vk::PipelineCreateFlags::empty(),
        ) {
            Ok(pipeline) => pipeline,
            Err(error) => {
                unsafe { gpu.device.destroy_pipeline(select, None) };
                return Err(error);
            }
        };
        Ok(Self { gpu: gpu.clone(), select, copy })
    }
}

impl Drop for Pipelines {
    fn drop(&mut self) {
        unsafe {
            self.gpu.device.destroy_pipeline(self.select, None);
            self.gpu.device.destroy_pipeline(self.copy, None);
        }
    }
}

struct Reservation;

impl Drop for Reservation {
    fn drop(&mut self) {
        PENDING.store(false, Release);
    }
}

struct CandidateMeta {
    max_groups: u32,
    indirect: bool,
}

pub(in crate::direct) struct Pending {
    _reservation: Reservation,
    path: &'static Path,
    staging: Buffer,
    submission: Submission,
    candidates: Vec<CandidateMeta>,
}

fn matches_target(job: &Prepared) -> bool {
    job.label == SHADERS
        && job.draw.replay.vertices == TARGET_REPLAY.vertices
        && job.draw.replay.primitives == TARGET_REPLAY.primitives
        && job.draw.replay.vertex_bytes == TARGET_REPLAY.vertex_bytes
}

/// Called after the mesh shader dispatches, outside rendering. Selects the
/// first non-empty target draw on the GPU and copies only its exact commands,
/// vertices, and indices into `staging` so empty draws never burn the capture.
pub(super) unsafe fn record(
    gpu: &Arc<Gpu>,
    cmd: vk::CommandBuffer,
    scratch: &Buffer,
    layout: vk::PipelineLayout,
    select: vk::Pipeline,
    copy: vk::Pipeline,
    draws: &[Option<Prepared>],
    submission: Submission,
    pool_end: u64,
) -> Result<Option<Pending>> {
    let Some(path) = path() else { return Ok(None) };
    let jobs: Vec<&Prepared> = draws.iter().flatten().filter(|job| matches_target(job)).collect();
    if jobs.is_empty() {
        return Ok(None);
    }
    if PENDING.swap(true, AcqRel) {
        return Ok(None);
    }
    let reservation = Reservation;
    if SAVED.load(Relaxed) {
        return Ok(None);
    }
    let pool_end_u32 = u32::try_from(pool_end).context("mesh replay pool exceeds 4 GiB")?;
    let max_groups = jobs.iter().map(|job| job.max_groups.min(MAX_STAGING_GROUPS)).max().unwrap_or(0);
    if max_groups == 0 {
        return Ok(None);
    }
    let staging_bytes = OUTPUT_START + u64::from(max_groups) * GROUP_BYTES;
    let staging = Buffer::with_usage(
        gpu,
        staging_bytes,
        Placement::Mapped,
        vk::BufferUsageFlags::INDIRECT_BUFFER,
    )?;
    let mapped = staging.coherent_address().context("mesh output staging is not coherent")?;
    unsafe {
        std::ptr::write_bytes(mapped.as_ptr().cast::<u8>(), 0, OUTPUT_START as usize);
    }

    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let d = &gpu.device;
    let to_select = [vk::MemoryBarrier2::default()
        .src_stage_mask(S::COMPUTE_SHADER | S::ALL_TRANSFER | S::HOST)
        .src_access_mask(A::SHADER_STORAGE_WRITE | A::TRANSFER_WRITE | A::HOST_WRITE | A::MEMORY_WRITE)
        .dst_stage_mask(S::COMPUTE_SHADER)
        .dst_access_mask(A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE | A::MEMORY_READ)];
    let select_to_copy = [vk::MemoryBarrier2::default()
        .src_stage_mask(S::COMPUTE_SHADER)
        .src_access_mask(A::SHADER_STORAGE_WRITE | A::MEMORY_WRITE)
        .dst_stage_mask(S::COMPUTE_SHADER | S::DRAW_INDIRECT)
        .dst_access_mask(A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE | A::INDIRECT_COMMAND_READ | A::MEMORY_READ)];
    let copy_to_next = [vk::MemoryBarrier2::default()
        .src_stage_mask(S::COMPUTE_SHADER)
        .src_access_mask(A::SHADER_STORAGE_WRITE | A::MEMORY_WRITE)
        .dst_stage_mask(S::COMPUTE_SHADER)
        .dst_access_mask(A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE | A::MEMORY_READ)];
    let to_host = [vk::MemoryBarrier2::default()
        .src_stage_mask(S::COMPUTE_SHADER)
        .src_access_mask(A::SHADER_STORAGE_WRITE | A::MEMORY_WRITE)
        .dst_stage_mask(S::ALL_COMMANDS | S::HOST)
        .dst_access_mask(A::HOST_READ | A::MEMORY_READ)];

    let mut candidates = Vec::with_capacity(jobs.len());
    unsafe {
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&to_select));
        for (idx, job) in jobs.iter().enumerate() {
            let cap = job.max_groups.min(MAX_STAGING_GROUPS);
            if cap == 0 || job.header_offset + u64::from(HEADER_BYTES) > pool_end || job.draws_offset >= pool_end {
                continue;
            }
            let job_id = u32::try_from(candidates.len() + 1).context("too many capture candidates")?;
            let indirect = job.indirect();
            candidates.push(CandidateMeta { max_groups: cap, indirect });
            let push = push_bytes(
                &[
                    scratch.address,
                    staging.address,
                    scratch.address + job.header_offset,
                    scratch.address + job.draws_offset,
                ],
                &[pool_end_u32, cap, job_id, u32::from(indirect)],
            );
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, select);
            d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
            d.cmd_dispatch(cmd, 1, 1, 1);
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&select_to_copy));
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, copy);
            d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
            d.cmd_dispatch_indirect(cmd, staging.handle, 0);
            if idx + 1 < jobs.len() {
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&copy_to_next));
            }
        }
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&to_host));
    }
    if candidates.is_empty() {
        return Ok(None);
    }
    Ok(Some(Pending { _reservation: reservation, path, staging, submission, candidates }))
}

struct StagedExport<'a> {
    groups: u32,
    indirect: bool,
    args: &'a [u8],
    payload: &'a [u8],
}

fn parse_staged<'a>(candidates: &[CandidateMeta], bytes: &'a [u8]) -> Result<Option<StagedExport<'a>>> {
    ensure!(bytes.len() >= OUTPUT_START as usize, "mesh output staging shorter than header");
    let selected = u32::from_le_bytes(bytes[12..16].try_into()?);
    if selected == 0 {
        return Ok(None);
    }
    let meta = candidates
        .get(selected.saturating_sub(1) as usize)
        .context("selected mesh capture candidate out of range")?;
    let groups = u32::from_le_bytes(bytes[28..32].try_into()?);
    ensure!(groups > 0 && groups <= meta.max_groups, "selected mesh window has {groups} workgroups");
    let payload_len = usize::try_from(u64::from(groups) * GROUP_BYTES)?;
    let start = OUTPUT_START as usize;
    let end = start.checked_add(payload_len).context("mesh capture payload overflow")?;
    let payload = bytes.get(start..end).context("mesh capture staging truncated")?;
    let cmd_len = usize::try_from(u64::from(groups) * u64::from(DRAW_BYTES))?;
    let index_words = u64::from(groups) * u64::from(TARGET_REPLAY.primitives) * 3;
    let mut has_draw = false;
    for command in payload[..cmd_len].chunks_exact(DRAW_BYTES as usize) {
        let count = u32::from_le_bytes(command[..4].try_into()?);
        let instances = u32::from_le_bytes(command[4..8].try_into()?);
        if count != 0 {
            let first = u32::from_le_bytes(command[8..12].try_into()?);
            ensure!(u64::from(first) + u64::from(count) <= index_words, "rebased mesh draw exceeds index buffer");
            if instances != 0 {
                has_draw = true;
            }
        }
    }
    ensure!(has_draw, "selected mesh capture contained no active indexed draws");
    let args = if meta.indirect { &bytes[16..28] } else { &[] };
    Ok(Some(StagedExport { groups, indirect: meta.indirect, args, payload }))
}

impl Pending {
    pub(in crate::direct) fn complete(&self) {
        match self.save() {
            Ok(Some(groups)) => {
                SAVED.store(true, Relaxed);
                eprintln!(
                    "oldwolf mesh output captured | groups={groups} batch={} path={}",
                    self.submission.batch, self.path.display(),
                );
            }
            Ok(None) => {
                static EMPTY_LOGGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let n = EMPTY_LOGGED.fetch_add(1, Relaxed) + 1;
                if n <= 4 || n.is_power_of_two() {
                    eprintln!(
                        "oldwolf mesh output capture | batch={} | no non-empty draws across {} candidates (n={n})",
                        self.submission.batch, self.candidates.len(),
                    );
                }
            }
            Err(error) => eprintln!("oldwolf mesh output capture | batch={} | {error:#}", self.submission.batch),
        }
    }

    fn save(&self) -> Result<Option<u32>> {
        let address = self.staging.coherent_address().context("mesh output staging is not coherent")?;
        // Completion only runs after the submission fence has signaled.
        let bytes = unsafe { std::slice::from_raw_parts(address.as_ptr().cast::<u8>(), self.staging.size as usize) };
        let Some(export) = parse_staged(&self.candidates, bytes)? else {
            return Ok(None);
        };
        let file = OpenOptions::new().write(true).create_new(true).open(self.path)?;
        let result = (|| -> Result<()> {
            let mut file = BufWriter::new(file);
            file.write_all(MAGIC)?;
            for value in [self.submission.batch, self.submission.sequence, self.submission.lane as u64] {
                file.write_all(&value.to_le_bytes())?;
            }
            for value in [
                export.groups, TARGET_REPLAY.vertices, TARGET_REPLAY.primitives,
                TARGET_REPLAY.vertex_bytes, u32::from(export.indirect),
            ] {
                file.write_all(&value.to_le_bytes())?;
            }
            file.write_all(export.args)?;
            file.write_all(export.payload)?;
            file.flush()?;
            Ok(())
        })();
        if result.is_err() {
            let _ = std::fs::remove_file(self.path);
        }
        result?;
        Ok(Some(export.groups))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_select_and_copy_skips_empty_candidates_and_rebases_indices() -> Result<()> {
        let gpu = Gpu::open()?;
        let d = &gpu.device;
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(48)];
        let layout = unsafe {
            d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push), None)
        }?;
        let pipelines = Pipelines::new(&gpu, layout)?;

        // Build a synthetic scratch buffer with 4 candidates:
        // 1: 0 workgroups (skipped)
        // 2: 1 workgroup with 0 indices (skipped)
        // 3: 1 workgroup with 3 indices at base first_index (selected!)
        // 4: 1 workgroup with 3 indices (must not overwrite #3)
        let pool_end = 128 * 1024u64;
        let scratch = Buffer::new(&gpu, pool_end + 16, Placement::Mapped)?;
        let scratch_ptr = scratch.coherent_address().unwrap().as_ptr().cast::<u8>();
        let staging_bytes = OUTPUT_START + 2 * GROUP_BYTES;
        let staging = Buffer::with_usage(
            &gpu, staging_bytes, Placement::Mapped, vk::BufferUsageFlags::INDIRECT_BUFFER,
        )?;
        let staging_ptr = staging.coherent_address().unwrap().as_ptr().cast::<u8>();

        let write_u32 = |base: *mut u8, off: u64, val: u32| unsafe {
            std::ptr::copy_nonoverlapping(val.to_le_bytes().as_ptr(), base.add(off as usize), 4);
        };
        let write_u64 = |base: *mut u8, off: u64, val: u64| unsafe {
            std::ptr::copy_nonoverlapping(val.to_le_bytes().as_ptr(), base.add(off as usize), 8);
        };
        unsafe {
            std::ptr::write_bytes(scratch_ptr, 0, scratch.size as usize);
            std::ptr::write_bytes(staging_ptr, 0, staging.size as usize);
        }

        // Write indirect args snapshot at pool_end
        write_u32(scratch_ptr, pool_end, 7);
        write_u32(scratch_ptr, pool_end + 4, 1);
        write_u32(scratch_ptr, pool_end + 8, 1);

        let setup_candidate = |hdr_off: u64, cmd_off: u64, vtx_off: u64, groups: u32, idx_count: u32, fill: u8| {
            let idx_off = vtx_off + u64::from(groups.max(1)) * VERTEX_BYTES;
            let first_index = (idx_off / 4) as u32;
            write_u32(scratch_ptr, hdr_off, groups);
            write_u32(scratch_ptr, hdr_off + 12, first_index);
            write_u64(scratch_ptr, hdr_off + 16, scratch.address + vtx_off);
            write_u64(scratch_ptr, hdr_off + 24, scratch.address + idx_off);
            write_u64(scratch_ptr, hdr_off + 32, scratch.address + cmd_off);
            if groups > 0 {
                write_u32(scratch_ptr, cmd_off, idx_count);
                write_u32(scratch_ptr, cmd_off + 4, if idx_count > 0 { 1 } else { 0 });
                write_u32(scratch_ptr, cmd_off + 8, first_index + 3);
                unsafe {
                    std::ptr::write_bytes(scratch_ptr.add(vtx_off as usize), fill, VERTEX_BYTES as usize);
                }
                write_u32(scratch_ptr, idx_off + 12, 10);
                write_u32(scratch_ptr, idx_off + 16, 20);
                write_u32(scratch_ptr, idx_off + 20, 30);
            }
        };

        let cands = [
            (0u64, 256u64, 4096u64, 0u32, 0u32, 0x11u8),
            (64, 320, 4096, 1, 0, 0x22),
            (128, 384, 32768, 1, 3, 0x5a),
            (192, 448, 65536, 1, 3, 0x77),
        ];
        for &(h, c, v, g, ic, fill) in &cands {
            setup_candidate(h, c, v, g, ic, fill);
        }

        let pool = unsafe {
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None,
            )
        }?;
        let cmd = unsafe {
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }?[0];
        let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }?;
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        let select_to_copy = [vk::MemoryBarrier2::default()
            .src_stage_mask(S::COMPUTE_SHADER)
            .src_access_mask(A::SHADER_STORAGE_WRITE | A::MEMORY_WRITE)
            .dst_stage_mask(S::COMPUTE_SHADER | S::DRAW_INDIRECT)
            .dst_access_mask(A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE | A::INDIRECT_COMMAND_READ | A::MEMORY_READ)];
        let copy_to_next = [vk::MemoryBarrier2::default()
            .src_stage_mask(S::COMPUTE_SHADER)
            .src_access_mask(A::SHADER_STORAGE_WRITE | A::MEMORY_WRITE)
            .dst_stage_mask(S::COMPUTE_SHADER)
            .dst_access_mask(A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE | A::MEMORY_READ)];
        unsafe {
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            for (i, &(h, c, _, _, _, _)) in cands.iter().enumerate() {
                let push_data = push_bytes(
                    &[scratch.address, staging.address, scratch.address + h, scratch.address + c],
                    &[pool_end as u32, 2, (i + 1) as u32, 1],
                );
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipelines.select);
                d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, &push_data);
                d.cmd_dispatch(cmd, 1, 1, 1);
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&select_to_copy));
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipelines.copy);
                d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, &push_data);
                d.cmd_dispatch_indirect(cmd, staging.handle, 0);
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&copy_to_next));
            }
            d.end_command_buffer(cmd)?;
            let cmds = [cmd];
            let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
            d.queue_submit(gpu.queue, &submit, fence)?;
            d.wait_for_fences(&[fence], true, u64::MAX)?;
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
            drop(pipelines);
            d.destroy_pipeline_layout(layout, None);
        }

        let staged = unsafe { std::slice::from_raw_parts(staging_ptr, staging.size as usize) };
        let metas = vec![
            CandidateMeta { max_groups: 2, indirect: true },
            CandidateMeta { max_groups: 2, indirect: true },
            CandidateMeta { max_groups: 2, indirect: true },
            CandidateMeta { max_groups: 2, indirect: true },
        ];
        assert_eq!(u32::from_le_bytes(staged[12..16].try_into()?), 3, "must pick candidate #3");
        let export = parse_staged(&metas, staged)?.expect("candidate #3 must be captured");
        assert_eq!(export.groups, 1);
        assert_eq!(export.args, &[7, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
        // Rebased firstIndex: (first_index + 3) - first_index == 3
        assert_eq!(u32::from_le_bytes(export.payload[0..4].try_into()?), 3);
        assert_eq!(u32::from_le_bytes(export.payload[8..12].try_into()?), 3);
        // Vertices filled with 0x5a from candidate #3 (not 0x77 from #4)
        let v_start = DRAW_BYTES as usize;
        assert_eq!(&export.payload[v_start..v_start + 16], &[0x5a; 16]);
        // Indices start at v_start + VERTEX_BYTES
        let i_start = v_start + VERTEX_BYTES as usize;
        assert_eq!(u32::from_le_bytes(export.payload[i_start + 12..i_start + 16].try_into()?), 10);
        assert_eq!(u32::from_le_bytes(export.payload[i_start + 16..i_start + 20].try_into()?), 20);
        assert_eq!(u32::from_le_bytes(export.payload[i_start + 20..i_start + 24].try_into()?), 30);
        Ok(())
    }

    #[test]
    fn parse_staged_rejects_empty_and_invalid_windows() -> Result<()> {
        let metas = [CandidateMeta { max_groups: 2, indirect: false }];
        let empty = vec![0u8; OUTPUT_START as usize];
        assert!(parse_staged(&metas, &empty)?.is_none());

        // Selected candidate out of range
        let mut bad_sel = vec![0u8; OUTPUT_START as usize + GROUP_BYTES as usize];
        bad_sel[12..16].copy_from_slice(&2u32.to_le_bytes());
        assert!(parse_staged(&metas, &bad_sel).is_err());

        // Selected candidate with truncated payload
        let mut trunc = vec![0u8; OUTPUT_START as usize + 64];
        trunc[12..16].copy_from_slice(&1u32.to_le_bytes());
        trunc[28..32].copy_from_slice(&1u32.to_le_bytes());
        assert!(parse_staged(&metas, &trunc).is_err());

        // Selected candidate with 0 active draws
        let mut no_draw = vec![0u8; OUTPUT_START as usize + GROUP_BYTES as usize];
        no_draw[12..16].copy_from_slice(&1u32.to_le_bytes());
        no_draw[28..32].copy_from_slice(&1u32.to_le_bytes());
        assert!(parse_staged(&metas, &no_draw).is_err());
        Ok(())
    }
}
