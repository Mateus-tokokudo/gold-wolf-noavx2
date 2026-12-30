//! Vulkan compute and indexed raster passes for original NGG exports.

use super::*;
use crate::spirv::lower::mesh::{DRAW_BYTES, GROUP_BASE, HEADER, HEADER_BYTES, Replay};

pub(in crate::direct) mod capture;
pub(crate) mod owmesh_runner;

const DISPATCH_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_mesh_replay_dispatch.spv"));
const MAX_X: u32 = 65_535;
pub(in crate::direct) const MAX_INDIRECT_GROUPS: u32 = 32_768;
const JOB_BYTES: u64 = 48;
pub(in crate::direct) const MAX_INDIRECT_SNAPSHOT_SLOTS: usize = 64;
const SNAPSHOT_SLOT_BYTES: u64 = 16;
const SNAPSHOT_BYTES: u64 = MAX_INDIRECT_SNAPSHOT_SLOTS as u64 * SNAPSHOT_SLOT_BYTES;
pub(in crate::direct) const REPLAY_SCRATCH_BYTES: u64 = 96 << 20;
pub(in crate::direct) const REPLAY_DRAWS_BUDGET: u64 = 24 << 20;
pub(in crate::direct) const REPLAY_POOL_BUDGET: u64 = REPLAY_SCRATCH_BYTES - REPLAY_DRAWS_BUDGET - (1 << 20);
pub(in crate::direct) const REPLAY_MAX_CHUNK_DRAWS: usize = 512;

pub(in crate::direct) fn indirect_batch_limit() -> usize {
    static LIMIT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("OLDWOLF_REPLAY_INDIRECT_BATCH")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|n| n.clamp(1, MAX_INDIRECT_SNAPSHOT_SLOTS))
            .unwrap_or(16)
    })
}

/// Shaders whose groups once did not fit beside those of other draws.
static ALONE: std::sync::RwLock<std::collections::BTreeSet<String>> =
    std::sync::RwLock::new(std::collections::BTreeSet::new());

/// The planner ran out of pool for a draw of `label`.
pub(in crate::direct) fn keep_alone(label: &str) {
    if ALONE.write().unwrap_or_else(|e| e.into_inner()).insert(label.to_owned()) {
        eprintln!("oldwolf mesh replay | pool full, in windows of its own from now on: {label}");
    }
}

// NativeDraw isolates each indirect job in its own chunk. Its draw array
// needs at most 32768 * 20 bytes. Leave 4 MiB for that array, headers and
// the pass allocator's 2 MiB margin, even alongside a 65535-group direct draw.
const INDIRECT_POOL: u64 = REPLAY_SCRATCH_BYTES - (4 << 20);

fn indirect_window(group_bytes: u64, limit: u32) -> u32 {
    limit.min(((INDIRECT_POOL - 32) / group_bytes) as u32)
}

pub(super) struct Scratch {
    gpu: Arc<Gpu>,
    pub(super) buffer: Arc<Buffer>,
    indirect: vk::Pipeline,
    capture: Option<capture::Pipelines>,
}

impl Drop for Scratch {
    fn drop(&mut self) {
        unsafe { self.gpu.device.destroy_pipeline(self.indirect, None) };
    }
}

pub(in crate::direct) struct Draw {
    replay: Replay,
    set: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    push: [u32; 32],
    pub(in crate::direct) launch: MeshLaunch,
}

pub(in crate::direct) struct Prepared {
    draw: Draw,
    pipeline: vk::Pipeline,
    args: Option<(Arc<Buffer>, u64)>,
    pub(in crate::direct) batched_origin: Option<(super::super::indirect::ArgumentSource, super::super::indirect::Submission)>,
    label: String,
    pub(in crate::direct) max_groups: u32,
    total_groups: u32,
    pub(in crate::direct) pool_bytes: u64,
    pub(in crate::direct) draws_bytes: u64,
    pub(in crate::direct) header_offset: u64,
    pub(in crate::direct) draws_offset: u64,
}

fn allocate(gpu: &Arc<Gpu>, bytes: u64) -> Result<Arc<Buffer>> {
    Ok(Arc::new(Buffer::with_usage(
        gpu,
        bytes,
        Placement::Local,
        vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER,
    )?))
}

pub(in crate::direct) fn create_pipeline(
    gpu: &Gpu,
    layout: vk::PipelineLayout,
    cache: vk::PipelineCache,
    words: &[u32],
    entry: &std::ffi::CStr,
    flags: vk::PipelineCreateFlags,
) -> Result<vk::Pipeline> {
    let d = &gpu.device;
    let mut words = words.to_vec();
    gpu.buffer_views.bound(&mut words);
    let words = &words[..];
    let module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None) }?;
    let info = vk::ComputePipelineCreateInfo::default()
        .flags(flags)
        .layout(gpu.buffer_views.layout_for(gpu, layout, &[words])?)
        .stage(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(entry),
        );
    let key = crate::pipeline_journal::compute_key(words, entry);
    let created = unsafe { crate::pipeline_journal::compute(d, cache, key, "mesh replay compute", &info) };
    unsafe { d.destroy_shader_module(module, None) };
    let (result, pipeline) = created?;
    if result == vk::Result::SUCCESS && pipeline != vk::Pipeline::null() {
        Ok(pipeline)
    } else {
        if pipeline != vk::Pipeline::null() {
            unsafe { d.destroy_pipeline(pipeline, None) };
        }
        let error = if result == vk::Result::SUCCESS { vk::Result::ERROR_UNKNOWN } else { result };
        Err(error).context("create mesh compute pipeline")
    }
}

impl Draw {
    pub(in crate::direct) fn push(&self) -> &[u32] {
        &self.push
    }

    pub(in crate::direct) fn new(
        replay: Replay,
        set: vk::DescriptorSet,
        layout: vk::PipelineLayout,
        push: [u32; 32],
        launch: MeshLaunch,
    ) -> Self {
        Self { replay, set, layout, push, launch }
    }

    pub(in crate::direct) fn prepare(
        &self, gpu: &Gpu, pipeline: vk::Pipeline, label: &str, staged: Option<&(Arc<Buffer>, u64)>,
        copies: &mut crate::copy_backing::Batch,
    ) -> Result<Prepared> {
        let guard_on = crate::direct::indirect_guard::enabled();
        let limit = gpu
            .properties
            .limits
            .max_compute_work_group_count[0]
            .min(gpu.properties.limits.max_draw_indirect_count)
            .min(MAX_X);
        let (mut max_groups, args) = match &self.launch {
            MeshLaunch::Direct { groups } => {
                let g = if guard_on {
                    crate::direct::indirect_guard::clamp_direct_mesh_groups(*groups, label)
                        .min(limit)
                        .min(crate::direct::indirect_guard::max_replay_groups())
                } else {
                    ensure!(*groups <= limit, "mesh dispatch exceeds Vulkan group or draw limit");
                    *groups
                };
                (g, None)
            }
            MeshLaunch::Indirect { .. } | MeshLaunch::Batched { .. } => {
                let args = self.launch.arguments(staged)?;
                copies.use_buffer(args.0.copy_id, args.1, 12, false);
                (limit.min(MAX_INDIRECT_GROUPS), Some(args))
            }
        };
        let replay = self.replay;
        let v_group = u64::from(replay.vertices + 1) * u64::from(replay.vertex_bytes);
        let i_group = u64::from(replay.primitives) * 12;
        let total_cap = if guard_on {
            MAX_INDIRECT_GROUPS.min(crate::direct::indirect_guard::max_replay_groups())
        } else {
            MAX_INDIRECT_GROUPS
        };
        let total_groups = if args.is_some() {
            // The shader uses a local group for scratch addressing and
            // GROUP_BASE for the original title dispatch index.
            let group_bytes = v_group + i_group;
            ensure!(group_bytes != 0, "empty mesh replay group");
            max_groups = indirect_window(group_bytes, total_cap);
            ensure!(max_groups != 0, "mesh replay group cannot fit in scratch");
            total_cap
        } else {
            max_groups
        };
        let pool_bytes = (u64::from(max_groups) * v_group).next_multiple_of(16)
            + (u64::from(max_groups) * i_group).next_multiple_of(16);
        let draws_bytes = (u64::from(max_groups) * u64::from(DRAW_BYTES)).next_multiple_of(16);
        Ok(Prepared {
            draw: Draw::new(replay, self.set, self.layout, self.push, self.launch.clone()),
            pipeline,
            args,
            batched_origin: None,
            label: label.to_owned(),
            max_groups,
            total_groups,
            pool_bytes,
            draws_bytes,
            header_offset: 0,
            draws_offset: 0,
        })
    }
}

impl Prepared {
    pub(in crate::direct) fn label(&self) -> &str {
        &self.label
    }

    pub(in crate::direct) fn replay_shape(&self) -> Replay {
        self.draw.replay
    }

    pub(in crate::direct) fn push_words(&self) -> [u32; 32] {
        self.draw.push
    }

    pub(in crate::direct) fn indirect(&self) -> bool {
        self.args.is_some()
    }

    /// Lets the job share the pool with others (`REPLAY_BATCH`): all its groups
    /// in one window. The planner gives each job what its group count needs,
    /// which is far below the limit that windows are made for.
    pub(in crate::direct) fn gather(&mut self) {
        if self.indirect() && !ALONE.read().unwrap_or_else(|e| e.into_inner()).contains(&self.label) {
            self.max_groups = self.total_groups;
            self.draws_bytes = (u64::from(self.max_groups) * u64::from(DRAW_BYTES)).next_multiple_of(16);
        }
    }

    pub(in crate::direct) fn is_single_window(&self) -> bool {
        self.total_groups <= self.max_groups
    }

    pub(in crate::direct) fn group_bases(&self) -> std::iter::StepBy<std::ops::Range<u32>> {
        (0..self.total_groups.max(1)).step_by(self.max_groups.max(1) as usize)
    }

    pub(in crate::direct) unsafe fn snapshot_chunk_args(
        d: &ash::Device,
        cmd: vk::CommandBuffer,
        recording: &mut Recording<'_>,
        pass: &Pass,
        draws: &[Option<Prepared>],
    ) -> Result<()> {
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        let mut copies = Vec::new();
        let snapshot_base = pass.buffer.size - SNAPSHOT_BYTES;
        let mut slot = 0u64;
        for job in draws.iter().flatten() {
            if let Some((buffer, offset)) = &job.args {
                ensure!(
                    (slot as usize) < MAX_INDIRECT_SNAPSHOT_SLOTS,
                    "mesh replay indirect snapshot slots exhausted"
                );
                let source = BufferSpan::new(buffer, *offset, 12)?;
                let destination = BufferSpan::new(
                    &pass.buffer,
                    snapshot_base + slot * SNAPSHOT_SLOT_BYTES,
                    12,
                )?;
                copies.push(crate::record::Packet::Copy { source, destination });
                slot += 1;
            }
        }
        if copies.is_empty() {
            return Ok(());
        }
        let producer = [vk::MemoryBarrier2::default()
            .src_stage_mask(S::COMPUTE_SHADER | S::ALL_GRAPHICS | S::ALL_TRANSFER)
            .src_access_mask(SHADER_WRITES | A::TRANSFER_WRITE)
            .dst_stage_mask(S::COPY)
            .dst_access_mask(A::TRANSFER_READ)];
        unsafe {
            // Physical shader writes may reach the source through a different
            // buffer view. Include them as well as tracked transfer writes.
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&producer));
            recording.record(&copies)
        }
    }

    pub(in crate::direct) unsafe fn emit(&self, d: &ash::Device, cmd: vk::CommandBuffer, scratch: &Buffer) {
        let header_address = (scratch.address + self.header_offset).to_le_bytes();
        unsafe {
            // Write ReplayHeader address at push offset 0..8, completely disjoint
            // from pixel shader push constants (bytes 64..128).
            d.cmd_push_constants(cmd, self.draw.layout, vk::ShaderStageFlags::ALL, 0, &header_address);
            d.cmd_bind_index_buffer(cmd, scratch.handle, 0, vk::IndexType::UINT32);
            d.cmd_draw_indexed_indirect_count(
                cmd,
                scratch.handle,
                self.draws_offset,
                scratch.handle,
                self.header_offset,
                self.max_groups,
                DRAW_BYTES,
            );
        }
    }
}

pub(in crate::direct) struct Pass {
    pub(in crate::direct) buffer: Arc<Buffer>,
    prep_layout: vk::PipelineLayout,
    indirect: vk::Pipeline,
    capture: Option<(vk::Pipeline, vk::Pipeline)>,
}

pub(in crate::direct) fn prepare_pass(device: &Device, bytes: u64) -> Result<Pass> {
    let mut guard = device.mesh.lock().unwrap_or_else(|e| e.into_inner());
    let runtime = match &mut *guard {
        Some(rt) => rt,
        slot @ None => slot.insert(Runtime::new(&device.gpu)?),
    };
    let want = bytes.max(REPLAY_SCRATCH_BYTES);
    if let Some(scratch) = &mut runtime.replay {
        if scratch.buffer.size < want {
            scratch.buffer = allocate(&device.gpu, want)?;
        }
    } else {
        let buffer = allocate(&device.gpu, want)?;
        let words = ash::util::read_spv(&mut std::io::Cursor::new(DISPATCH_SPV))?;
        let indirect = create_pipeline(
            &device.gpu,
            runtime.layout,
            vk::PipelineCache::null(),
            &words,
            c"replay_dispatch",
            vk::PipelineCreateFlags::empty(),
        )?;
        runtime.replay = Some(Scratch { gpu: device.gpu.clone(), buffer, indirect, capture: None });
    }
    let scratch = runtime.replay.as_mut().unwrap();
    if capture::armed() && scratch.capture.is_none() {
        scratch.capture = Some(capture::Pipelines::new(&device.gpu, runtime.layout)?);
    }
    let capture = scratch.capture.as_ref().map(|p| (p.select, p.copy));
    Ok(Pass { buffer: scratch.buffer.clone(), prep_layout: runtime.layout, indirect: scratch.indirect, capture })
}

// Match replay_dispatch's ReplayHeader ABI. For direct jobs the group
// count and both aligned spans are known before recording.
fn direct_header(
    scratch: u64, vertex_offset: u64, draws_offset: u64, groups: u32, vertex_stride: u32,
) -> Result<[u8; HEADER_BYTES as usize]> {
    let index_offset = vertex_offset + (u64::from(groups) * u64::from(vertex_stride)).next_multiple_of(16);
    let first_index = u32::try_from(index_offset / 4)?;
    let mut header = [0; HEADER_BYTES as usize];
    header[0..4].copy_from_slice(&groups.to_le_bytes());
    header[4..8].copy_from_slice(&1u32.to_le_bytes());
    header[8..12].copy_from_slice(&1u32.to_le_bytes());
    header[12..16].copy_from_slice(&first_index.to_le_bytes());
    header[16..24].copy_from_slice(&(scratch + vertex_offset).to_le_bytes());
    header[24..32].copy_from_slice(&(scratch + index_offset).to_le_bytes());
    header[32..40].copy_from_slice(&(scratch + draws_offset).to_le_bytes());
    Ok(header)
}

pub(in crate::direct) unsafe fn record(
    device: &Device,
    d: &ash::Device,
    cmd: vk::CommandBuffer,
    recording: &mut Recording<'_>,
    pass: &Pass,
    draws: &mut [Option<Prepared>],
    keeps: &mut Vec<Keep>,
    snapshot: Option<&super::super::indirect::MeshSnapshot>,
    submission: super::super::indirect::Submission,
    group_base: u32,
    mut stats: Option<&mut super::stats::ChunkRecorder>,
) -> Result<()> {
    use super::super::indirect::ArgumentSource;
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let started = TRACE.get_or_init(|| std::env::var_os("OLDWOLF_TRACE_REPLAY_COST").is_some_and(|v| v == "1"))
        .then(std::time::Instant::now);
    let mut count = 0;
    let mut indirect = false;
    let mut draw_bytes = 0;
    for job in draws.iter().flatten() {
        count += 1;
        indirect |= job.indirect();
        draw_bytes += job.draws_bytes;
    }
    if count == 0 {
        return Ok(());
    }
    ensure!(count <= REPLAY_MAX_CHUNK_DRAWS, "too many mesh replay jobs");
    let guard_on = crate::direct::indirect_guard::enabled();
    let scratch = &pass.buffer;
    let jobs_offset = 0u64;
    let jobs_bytes = (count as u64 * JOB_BYTES).next_multiple_of(16);
    let headers_offset = jobs_offset + jobs_bytes;
    let headers_bytes = (count as u64 * u64::from(HEADER_BYTES)).next_multiple_of(16);
    let draws_start = headers_offset + headers_bytes;
    let mut draws_cursor = draws_start;
    let pool_offset = draws_start + draw_bytes;
    let pool_end = scratch.size - SNAPSHOT_BYTES;
    ensure!(pool_offset < pool_end, "mesh replay scratch exhausted by draw headers");
    let mut vertex_offset = pool_offset;

    let mut job_bytes = Vec::with_capacity(count * JOB_BYTES as usize);
    let mut log_addr = 0u64;
    let mut idx = 0u64;
    let mut snapshot_slot = 0u64;
    let snapshot_base = scratch.size - SNAPSHOT_BYTES;
    for job in draws.iter_mut().flatten() {
        let mut site_id = 0u32;
        let mut args_addr = 0u64;
        if let Some((buffer, offset)) = &job.args {
            ensure!(
                (snapshot_slot as usize) < MAX_INDIRECT_SNAPSHOT_SLOTS,
                "mesh replay indirect snapshot slots exhausted"
            );
            let snapshot_off = snapshot_base + snapshot_slot * SNAPSHOT_SLOT_BYTES;
            snapshot_slot += 1;
            args_addr = scratch.address + snapshot_off;
            let args = BufferSpan::new(scratch, snapshot_off, 12)?;
            recording.graphics_read(args, S::COMPUTE_SHADER, A::SHADER_STORAGE_READ);
            if guard_on && group_base == 0 {
                let (source, staging) = match &job.draw.launch {
                    MeshLaunch::Indirect { arguments, offset: resource_offset } => (
                        ArgumentSource::new(buffer, *offset, arguments.guest_address().map(|base| base + resource_offset)),
                        None,
                    ),
                    MeshLaunch::Batched { batch, index } => {
                        if let Some((src, sub)) = job.batched_origin {
                            (src, Some(sub))
                        } else {
                            let cached = snapshot.expect("staged replay argument origin");
                            (cached.source.at(u64::from(batch.stride) * u64::from(*index)), Some(cached.submission))
                        }
                    }
                    MeshLaunch::Direct { .. } => unreachable!("direct replay has no indirect argument"),
                };
                let (addr, sid) = crate::direct::indirect_guard::register_replay_site(
                    device, &job.label, source, submission, staging,
                )?;
                log_addr = addr;
                site_id = sid;
            }
        }
        keeps.push(Keep {
            _args: job.args.as_ref().map(|(b, _)| b.clone()),
            _scratch: Some(scratch.clone()),
            ..Keep::default()
        });
        job.header_offset = headers_offset + idx * u64::from(HEADER_BYTES);
        job.draws_offset = draws_cursor;
        draws_cursor += job.draws_bytes;
        idx += 1;

        let draws_addr = scratch.address + job.draws_offset;
        let v_group = (job.draw.replay.vertices + 1) * job.draw.replay.vertex_bytes;
        if !indirect {
            job_bytes.extend_from_slice(&direct_header(
                scratch.address, vertex_offset, job.draws_offset, job.max_groups, v_group,
            )?);
            vertex_offset += job.pool_bytes;
            continue;
        }
        let i_group = job.draw.replay.primitives * 12;
        job_bytes.extend_from_slice(&args_addr.to_le_bytes());
        job_bytes.extend_from_slice(&draws_addr.to_le_bytes());
        job_bytes.extend_from_slice(&job.max_groups.to_le_bytes());
        job_bytes.extend_from_slice(&v_group.to_le_bytes());
        job_bytes.extend_from_slice(&i_group.to_le_bytes());
        job_bytes.extend_from_slice(&site_id.to_le_bytes());
        job_bytes.extend_from_slice(&group_base.to_le_bytes());
        job_bytes.extend_from_slice(&job.total_groups.to_le_bytes());
        let threshold = if guard_on { crate::direct::indirect_guard::garbage_threshold() } else { u32::MAX };
        job_bytes.extend_from_slice(&threshold.to_le_bytes());
        job_bytes.extend_from_slice(&u32::from(crate::direct::indirect_guard::mesh_x_only()).to_le_bytes());
    }
    ensure!(vertex_offset <= pool_end, "mesh replay direct pool overflow");
    let pool_bytes = u32::try_from((pool_end - pool_offset).min(u64::from(u32::MAX))).unwrap();

    let barrier = |src, src_access: A, dst, dst_access: A| {
        if crate::direct::indirect_guard::sync_enabled() {
            let mem = [vk::MemoryBarrier2::default()
                .src_stage_mask(src)
                .src_access_mask(src_access | A::MEMORY_WRITE)
                .dst_stage_mask(dst)
                .dst_access_mask(dst_access | A::MEMORY_READ)];
            unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mem)) };
            return;
        }
        let barrier = [vk::BufferMemoryBarrier2::default()
            .src_stage_mask(src)
            .src_access_mask(src_access)
            .dst_stage_mask(dst)
            .dst_access_mask(dst_access)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(scratch.handle)
            .size(vk::WHOLE_SIZE)];
        unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().buffer_memory_barriers(&barrier)) };
    };
    unsafe {
        recording.flush_graphics_reads();
        crate::direct::indirect_guard::emit_sync_barrier(d, cmd);
        barrier(
            S::COMPUTE_SHADER | S::VERTEX_SHADER | S::INDEX_INPUT | S::DRAW_INDIRECT | S::TRANSFER,
            SHADER_WRITES | A::SHADER_STORAGE_READ | A::INDEX_READ | A::INDIRECT_COMMAND_READ | A::TRANSFER_WRITE,
            S::TRANSFER | S::COMPUTE_SHADER,
            A::TRANSFER_WRITE | SHADER_WRITES,
        );
        if indirect {
            d.cmd_update_buffer(cmd, scratch.handle, jobs_offset, &job_bytes);
            barrier(
                S::TRANSFER,
                A::TRANSFER_WRITE,
                S::COMPUTE_SHADER,
                A::SHADER_STORAGE_READ | SHADER_WRITES,
            );

            // Plan all draws in this chunk into the shared vertex+index pool.
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pass.indirect);
            let plan_push = push_bytes(
                &[
                    scratch.address + jobs_offset,
                    scratch.address + headers_offset,
                    scratch.address + pool_offset,
                    scratch.address,
                ],
                &[
                    pool_bytes,
                    count as u32,
                    log_addr as u32,
                    (log_addr >> 32) as u32,
                ],
            );
            d.cmd_push_constants(cmd, pass.prep_layout, vk::ShaderStageFlags::COMPUTE, 0, &plan_push);
            d.cmd_dispatch(cmd, 1, 1, 1);
            barrier(
                S::COMPUTE_SHADER,
                SHADER_WRITES,
                S::COMPUTE_SHADER | S::DRAW_INDIRECT,
                A::SHADER_STORAGE_READ | SHADER_WRITES | A::INDIRECT_COMMAND_READ,
            );
        } else {
            d.cmd_update_buffer(cmd, scratch.handle, headers_offset, &job_bytes);
            // Preserve the planner's zero commands for groups with no exports.
            if draw_bytes != 0 {
                d.cmd_fill_buffer(cmd, scratch.handle, draws_start, draw_bytes, 0);
            }
            barrier(
                S::TRANSFER,
                A::TRANSFER_WRITE,
                S::COMPUTE_SHADER | S::VERTEX_SHADER | S::DRAW_INDIRECT,
                A::SHADER_STORAGE_READ | SHADER_WRITES | A::INDIRECT_COMMAND_READ,
            );
        }

        if let Some(st) = stats.as_deref_mut() {
            st.begin_replay_compute(d, cmd);
        }
        let mut bound = vk::Pipeline::null();
        let mut set = vk::DescriptorSet::null();
        for job in draws.iter().flatten() {
            let draw = &job.draw;
            if bound != job.pipeline {
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, job.pipeline);
                bound = job.pipeline;
            }
            if set != draw.set {
                crate::buffer_views::bind(d, cmd, vk::PipelineBindPoint::COMPUTE, draw.layout, draw.set);
                set = draw.set;
            }
            let mut push = draw.push;
            push[GROUP_BASE as usize] = group_base;
            let header_addr = scratch.address + job.header_offset;
            push[HEADER as usize] = header_addr as u32;
            push[HEADER as usize + 1] = (header_addr >> 32) as u32;
            let mut bytes = [0; 128];
            for (dst, word) in bytes.chunks_exact_mut(4).zip(push) {
                dst.copy_from_slice(&word.to_le_bytes());
            }
            let draw_stat_idx = stats.as_deref_mut().map(|st| {
                st.begin_replay_dispatch(
                    d,
                    cmd,
                    &job.label,
                    indirect,
                    job.max_groups,
                    draw.replay.vertices,
                    draw.replay.primitives,
                )
            });
            d.cmd_push_constants(cmd, draw.layout, vk::ShaderStageFlags::ALL, 0, &bytes);
            if indirect {
                d.cmd_dispatch_indirect(cmd, scratch.handle, job.header_offset);
            } else {
                d.cmd_dispatch(cmd, job.max_groups, 1, 1);
            }
            if let (Some(st), Some(sidx)) = (stats.as_deref_mut(), draw_stat_idx) {
                st.end_replay_dispatch(d, cmd, sidx, scratch.handle, job.header_offset);
            }
        }
        if let Some(st) = stats.as_deref_mut() {
            st.end_replay_compute(d, cmd);
        }
        barrier(
            S::COMPUTE_SHADER,
            SHADER_WRITES,
            S::VERTEX_SHADER | S::INDEX_INPUT | S::DRAW_INDIRECT,
            A::SHADER_STORAGE_READ | A::INDEX_READ | A::INDIRECT_COMMAND_READ,
        );
        if group_base == 0 && capture::armed()
            && let Some((select, copy)) = pass.capture
        {
            match capture::record(
                &device.gpu, cmd, scratch, pass.prep_layout, select, copy, draws, submission, pool_end,
            ) {
                Ok(Some(snapshot)) => keeps.push(Keep::capture(snapshot)),
                Ok(None) => {}
                Err(error) => eprintln!("oldwolf mesh output capture | {error:#}"),
            }
        }
    }
    if let Some(started) = started {
        let cpu_us = started.elapsed().as_secs_f64() * 1e6;
        let reserved: u64 = draws.iter().flatten().map(|job| job.pool_bytes).sum();
        eprintln!("oldwolf replay cost | batch={} jobs={count} indirect={indirect} group_base={group_base} pool_reserved={reserved} draws_reserved={draw_bytes} scratch={} replay_barriers={} record_us={cpu_us:.2}",
            submission.batch, scratch.size, if indirect { 4 } else { 3 });
    }
    Ok(())
}

#[cfg(test)]
mod tests;
