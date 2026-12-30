//! Cheap live mesh-path counters and GPU timestamp profiling (`OLDWOLF_MESH_STATS=1`,
//! default OFF). Works identically under `OLDWOLF_CORE_THREADS=1` and the legacy queue
//! because each recorded chunk carries its own recycled `VkQueryPool` + 4 KiB mapped
//! indirect-group readback buffer and resolves inside `Keep::complete()` on GPU retire.

use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

use ash::vk;

use crate::{
    gpu::Gpu,
    memory::{Buffer, Placement},
};

const POOL_QUERIES: u32 = 512;
const MAX_DRAW_TIMERS: usize = ((POOL_QUERIES as usize) - 6) / 2;
const MAX_INDIRECT_COUNT_SLOTS: usize = 256;
const COUNTS_BUFFER_BYTES: u64 = (MAX_INDIRECT_COUNT_SLOTS as u64) * 4;
const REPORT_STRIDE_FRAMES: u64 = 30;

#[cfg(test)]
static TEST_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cfg(test)]
pub(crate) fn set_test_override(val: Option<bool>) {
    TEST_OVERRIDE.store(
        match val {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Ordering::Release,
    );
}

pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    match TEST_OVERRIDE.load(Ordering::Acquire) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_MESH_STATS").is_some_and(|v| v == "1"))
}

/// Extract the mesh/vertex shader hash from a `NativeGraphics` label (`"vs=<hash> ps=..."`).
pub(crate) fn mesh_hash_from_label(label: &str) -> &str {
    let s = label.strip_prefix("vs=").unwrap_or(label);
    s.split_whitespace().next().unwrap_or(s)
}

/// Recycled GPU timestamp query pool + tiny mapped staging buffer for indirect group counts.
struct QueryBlock {
    gpu: Arc<Gpu>,
    pool: vk::QueryPool,
    counts: Option<Buffer>,
}

impl QueryBlock {
    fn new(gpu: &Arc<Gpu>) -> Option<Self> {
        let pool = unsafe {
            gpu.device.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(POOL_QUERIES),
                None,
            )
        }
        .ok()?;
        let counts = Buffer::new(gpu, COUNTS_BUFFER_BYTES, Placement::Mapped).ok();
        Some(Self {
            gpu: gpu.clone(),
            pool,
            counts,
        })
    }
}

impl Drop for QueryBlock {
    fn drop(&mut self) {
        unsafe { self.gpu.device.destroy_query_pool(self.pool, None) };
    }
}

fn block_pool() -> &'static Mutex<Vec<QueryBlock>> {
    static POOL: OnceLock<Mutex<Vec<QueryBlock>>> = OnceLock::new();
    POOL.get_or_init(|| Mutex::new(Vec::new()))
}

fn acquire_block(gpu: &Arc<Gpu>) -> Option<QueryBlock> {
    let mut guard = block_pool().lock().unwrap_or_else(|e| e.into_inner());
    // Match the exact VkDevice so unit tests opening distinct Gpu instances never cross-pollute.
    if let Some(pos) = guard
        .iter()
        .position(|b| b.gpu.device.handle() == gpu.device.handle())
    {
        return Some(guard.swap_remove(pos));
    }
    drop(guard);
    QueryBlock::new(gpu)
}

fn recycle_block(block: QueryBlock) {
    let mut guard = block_pool().lock().unwrap_or_else(|e| e.into_inner());
    if guard.len() < 32 {
        guard.push(block);
    }
}

#[derive(Clone)]
struct DrawSample {
    shader_hash: String,
    indirect: bool,
    direct_groups: u32,
    count_slot: Option<usize>,
    max_vertices: u32,
    max_primitives: u32,
    compute_q_pair: Option<(u32, u32)>,
}

/// Active per-chunk timestamp & counter recorder. Lives on the stack during
/// command-buffer recording and converts into [`PendingChunk`] attached to `mesh::Keep`.
pub(in crate::direct) struct ChunkRecorder {
    block: Option<QueryBlock>,
    next_query: u32,
    next_count_slot: usize,
    is_replay: bool,
    compute_span: Option<(u32, u32)>,
    raster_span: Option<(u32, u32)>,
    draws: Vec<DrawSample>,
    cached_draws_direct: u64,
    cached_draws_indirect: u64,
    cached_shader_weights: Vec<(String, u64)>,
}

impl ChunkRecorder {
    /// Start recording mesh stats for one graphics pass chunk.
    /// Must be called outside any dynamic rendering pass so `vkCmdResetQueryPool` is valid.
    pub(in crate::direct) unsafe fn begin(
        gpu: &Arc<Gpu>,
        d: &ash::Device,
        cmd: vk::CommandBuffer,
        is_replay: bool,
    ) -> Option<Self> {
        if !enabled() {
            return None;
        }
        let block = acquire_block(gpu);
        if let Some(b) = &block {
            unsafe { d.cmd_reset_query_pool(cmd, b.pool, 0, POOL_QUERIES) };
        }
        Some(Self {
            block,
            next_query: 0,
            next_count_slot: 0,
            is_replay,
            compute_span: None,
            raster_span: None,
            draws: Vec::new(),
            cached_draws_direct: 0,
            cached_draws_indirect: 0,
            cached_shader_weights: Vec::new(),
        })
    }

    fn alloc_query(&mut self) -> Option<u32> {
        if self.block.is_some() && self.next_query < POOL_QUERIES {
            let q = self.next_query;
            self.next_query += 1;
            Some(q)
        } else {
            None
        }
    }

    pub(in crate::direct) unsafe fn begin_replay_compute(
        &mut self,
        d: &ash::Device,
        cmd: vk::CommandBuffer,
    ) {
        if let (Some(q), Some(b)) = (self.alloc_query(), &self.block) {
            unsafe {
                d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::TOP_OF_PIPE, b.pool, q);
            }
            self.compute_span = Some((q, q));
        }
    }

    /// Record timestamps before a single replay compute dispatch. Returns the
    /// index into `self.draws` to pass into [`end_replay_dispatch`].
    pub(in crate::direct) unsafe fn begin_replay_dispatch(
        &mut self,
        d: &ash::Device,
        cmd: vk::CommandBuffer,
        label: &str,
        indirect: bool,
        direct_groups: u32,
        max_vertices: u32,
        max_primitives: u32,
    ) -> usize {
        let q_start = if self.draws.len() < MAX_DRAW_TIMERS && self.next_query + 4 <= POOL_QUERIES {
            self.alloc_query()
        } else {
            None
        };
        if let (Some(q), Some(b)) = (q_start, &self.block) {
            unsafe {
                d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::TOP_OF_PIPE, b.pool, q);
            }
        }
        let idx = self.draws.len();
        self.draws.push(DrawSample {
            shader_hash: mesh_hash_from_label(label).to_owned(),
            indirect,
            direct_groups,
            count_slot: None,
            max_vertices,
            max_primitives,
            compute_q_pair: q_start.map(|q| (q, q)),
        });
        idx
    }

    /// Record timestamp after a single replay compute dispatch and, for indirect
    /// jobs, copy the 4-byte GPU-evaluated group count out of `ReplayHeader`.
    pub(in crate::direct) unsafe fn end_replay_dispatch(
        &mut self,
        d: &ash::Device,
        cmd: vk::CommandBuffer,
        draw_idx: usize,
        scratch: vk::Buffer,
        header_offset: u64,
    ) {
        let Some((q_pair, indirect)) = self
            .draws
            .get(draw_idx)
            .map(|s| (s.compute_q_pair, s.indirect))
        else {
            return;
        };
        let new_pair = if let Some((q0, _)) = q_pair {
            if let Some(q1) = self.alloc_query() {
                if let Some(b) = &self.block {
                    unsafe {
                        d.cmd_write_timestamp2(
                            cmd,
                            vk::PipelineStageFlags2::COMPUTE_SHADER,
                            b.pool,
                            q1,
                        );
                    }
                }
                Some((q0, q1))
            } else {
                None
            }
        } else {
            None
        };
        let count_slot = if indirect && self.next_count_slot < MAX_INDIRECT_COUNT_SLOTS {
            if let Some(counts) = self.block.as_ref().and_then(|b| b.counts.as_ref()) {
                let slot = self.next_count_slot;
                self.next_count_slot += 1;
                let region = [vk::BufferCopy::default()
                    .src_offset(header_offset)
                    .dst_offset((slot as u64) * 4)
                    .size(4)];
                unsafe {
                    d.cmd_copy_buffer(cmd, scratch, counts.handle, &region);
                }
                Some(slot)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(sample) = self.draws.get_mut(draw_idx) {
            sample.compute_q_pair = new_pair;
            sample.count_slot = count_slot;
        }
    }

    pub(in crate::direct) unsafe fn end_replay_compute(
        &mut self,
        d: &ash::Device,
        cmd: vk::CommandBuffer,
    ) {
        if let Some((q0, _)) = self.compute_span {
            if let Some(q1) = self.alloc_query() {
                if let Some(b) = &self.block {
                    unsafe {
                        d.cmd_write_timestamp2(
                            cmd,
                            vk::PipelineStageFlags2::COMPUTE_SHADER,
                            b.pool,
                            q1,
                        );
                    }
                }
                self.compute_span = Some((q0, q1));
            }
        }
    }

    /// Record non-replay (index-cache + VS) draw count for this chunk.
    pub(in crate::direct) fn note_cached_draw(&mut self, label: &str, indirect: bool, weight: u64) {
        if indirect {
            self.cached_draws_indirect += 1;
        } else {
            self.cached_draws_direct += 1;
        }
        self.cached_shader_weights
            .push((mesh_hash_from_label(label).to_owned(), weight.max(1)));
    }

    pub(in crate::direct) unsafe fn begin_raster(
        &mut self,
        d: &ash::Device,
        cmd: vk::CommandBuffer,
    ) {
        if let (Some(q), Some(b)) = (self.alloc_query(), &self.block) {
            unsafe {
                d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::TOP_OF_PIPE, b.pool, q);
            }
            self.raster_span = Some((q, q));
        }
    }

    pub(in crate::direct) unsafe fn end_raster(
        &mut self,
        d: &ash::Device,
        cmd: vk::CommandBuffer,
    ) {
        if let Some((q0, _)) = self.raster_span {
            if let Some(q1) = self.alloc_query() {
                if let Some(b) = &self.block {
                    unsafe {
                        d.cmd_write_timestamp2(
                            cmd,
                            vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                            b.pool,
                            q1,
                        );
                    }
                }
                self.raster_span = Some((q0, q1));
            }
        }
    }

    pub(in crate::direct) fn finish(self) -> PendingChunk {
        PendingChunk {
            inner: Mutex::new(Some(self)),
        }
    }
}

/// Held inside `mesh::Keep` until the submission fence completes, then resolved on retire.
pub(in crate::direct) struct PendingChunk {
    inner: Mutex<Option<ChunkRecorder>>,
}

impl PendingChunk {
    pub(in crate::direct) fn complete(&self) {
        let Some(rec) = self.inner.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            return;
        };
        let mut timestamps = Vec::new();
        let mut period_ms = 0.0f64;
        let mut indirect_counts = Vec::new();
        if let Some(block) = rec.block {
            if rec.next_query > 0 {
                let mut raw = vec![0u64; rec.next_query as usize];
                let ok = unsafe {
                    block.gpu.device.get_query_pool_results(
                        block.pool,
                        0,
                        &mut raw,
                        vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                    )
                }
                .is_ok();
                if ok {
                    timestamps = raw;
                    period_ms = f64::from(block.gpu.timestamp_period) * 1e-6;
                }
            }
            if rec.next_count_slot > 0
                && let Some(counts) = block.counts.as_ref().and_then(Buffer::coherent_address)
            {
                let ptr = counts.as_ptr().cast::<u32>();
                for i in 0..rec.next_count_slot {
                    indirect_counts.push(unsafe { ptr.add(i).read_unaligned() });
                }
            }
            recycle_block(block);
        }

        let delta_ms = |span: Option<(u32, u32)>| -> f64 {
            let Some((q0, q1)) = span else { return 0.0 };
            if q1 <= q0 {
                return 0.0;
            }
            let (Some(&t0), Some(&t1)) = (timestamps.get(q0 as usize), timestamps.get(q1 as usize))
            else {
                return 0.0;
            };
            t1.saturating_sub(t0) as f64 * period_ms
        };

        let compute_ms = delta_ms(rec.compute_span);
        let raster_ms = delta_ms(rec.raster_span);

        let mut agg = aggregator().lock().unwrap_or_else(|e| e.into_inner());
        agg.window_had_mesh = true;
        if rec.is_replay {
            agg.replay_compute_ms += compute_ms;
            agg.replay_raster_ms += raster_ms;
            let mut total_weight = 0u64;
            let mut resolved: Vec<(usize, u32)> = Vec::with_capacity(rec.draws.len());
            for (i, d) in rec.draws.iter().enumerate() {
                let groups = if d.indirect {
                    d.count_slot
                        .and_then(|s| indirect_counts.get(s).copied())
                        .unwrap_or(0)
                } else {
                    d.direct_groups
                };
                total_weight += u64::from(groups.max(1));
                resolved.push((i, groups));
            }
            for (i, groups) in resolved {
                let d = &rec.draws[i];
                let draw_compute_ms = delta_ms(d.compute_q_pair);
                let weight = u64::from(groups.max(1));
                let draw_raster_ms = if total_weight > 0 {
                    raster_ms * (weight as f64 / total_weight as f64)
                } else {
                    0.0
                };
                if d.indirect {
                    agg.draws_indirect += 1;
                } else {
                    agg.draws_direct += 1;
                }
                agg.replay_dispatches += 1;
                let g64 = u64::from(groups);
                let verts = g64 * u64::from(d.max_vertices);
                let prims = g64 * u64::from(d.max_primitives);
                agg.replay_groups += g64;
                agg.vertices_materialized += verts;
                agg.primitives_materialized += prims;
                let entry = agg.by_shader.entry(d.shader_hash.clone()).or_default();
                if d.indirect {
                    entry.draws_indirect += 1;
                } else {
                    entry.draws_direct += 1;
                }
                entry.groups += g64;
                entry.verts += verts;
                entry.prims += prims;
                entry.compute_ms += draw_compute_ms;
                entry.raster_ms += draw_raster_ms;
            }
        } else {
            agg.cached_raster_ms += raster_ms;
            agg.draws_direct += rec.cached_draws_direct;
            agg.draws_indirect += rec.cached_draws_indirect;
            let total_w: u64 = rec.cached_shader_weights.iter().map(|(_, w)| *w).sum();
            for (hash, w) in rec.cached_shader_weights {
                let share = if total_w > 0 {
                    raster_ms * (w as f64 / total_w as f64)
                } else {
                    0.0
                };
                let entry = agg.by_shader.entry(hash).or_default();
                entry.raster_ms += share;
            }
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ShaderMeshStats {
    pub(crate) draws_direct: u64,
    pub(crate) draws_indirect: u64,
    pub(crate) groups: u64,
    pub(crate) verts: u64,
    pub(crate) prims: u64,
    pub(crate) compute_ms: f64,
    pub(crate) raster_ms: f64,
}

impl ShaderMeshStats {
    pub(crate) fn total_ms(&self) -> f64 {
        self.compute_ms + self.raster_ms
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct WindowSummary {
    pub(crate) world_frame: u64,
    pub(crate) window_frames: u64,
    pub(crate) draws_direct: u64,
    pub(crate) draws_indirect: u64,
    pub(crate) replay_dispatches: u64,
    pub(crate) replay_groups: u64,
    pub(crate) vertices_materialized: u64,
    pub(crate) primitives_materialized: u64,
    pub(crate) index_cache_hits: u64,
    pub(crate) index_cache_misses: u64,
    pub(crate) replay_compute_ms: f64,
    pub(crate) replay_raster_ms: f64,
    pub(crate) cached_raster_ms: f64,
    pub(crate) top20: Vec<(String, ShaderMeshStats)>,
}

#[derive(Default)]
struct Aggregator {
    world_frames_total: u64,
    window_frames: u64,
    window_had_mesh: bool,
    draws_direct: u64,
    draws_indirect: u64,
    replay_dispatches: u64,
    replay_groups: u64,
    vertices_materialized: u64,
    primitives_materialized: u64,
    replay_compute_ms: f64,
    replay_raster_ms: f64,
    cached_raster_ms: f64,
    by_shader: HashMap<String, ShaderMeshStats>,
}

static INDEX_CACHE_HITS: AtomicU64 = AtomicU64::new(0);
static INDEX_CACHE_MISSES: AtomicU64 = AtomicU64::new(0);

pub(in crate::direct) fn note_index_cache(hit: bool) {
    if !enabled() {
        return;
    }
    if hit {
        INDEX_CACHE_HITS.fetch_add(1, Ordering::Relaxed);
    } else {
        INDEX_CACHE_MISSES.fetch_add(1, Ordering::Relaxed);
    }
}

fn aggregator() -> &'static Mutex<Aggregator> {
    static AGG: OnceLock<Mutex<Aggregator>> = OnceLock::new();
    AGG.get_or_init(|| Mutex::new(Aggregator::default()))
}

#[cfg(test)]
pub(crate) fn reset_for_test() {
    *aggregator().lock().unwrap_or_else(|e| e.into_inner()) = Aggregator::default();
    INDEX_CACHE_HITS.store(0, Ordering::Relaxed);
    INDEX_CACHE_MISSES.store(0, Ordering::Relaxed);
}

/// Called once per presented frame from `NativeQueue::on_present_with_idle`
/// (fires on both legacy and `OLDWOLF_CORE_THREADS=1`). Prints one summary
/// line + top-20 shader table every 30 world frames.
pub(in crate::direct) fn on_present(world: bool, frame_index: u64) -> Option<WindowSummary> {
    if !enabled() {
        return None;
    }
    let mut agg = aggregator().lock().unwrap_or_else(|e| e.into_inner());
    let has_mesh = agg.window_had_mesh;
    agg.window_had_mesh = false;
    if !world && !has_mesh {
        return None;
    }
    agg.world_frames_total += 1;
    agg.window_frames += 1;
    if agg.window_frames < REPORT_STRIDE_FRAMES {
        return None;
    }
    let wf = agg.window_frames.max(1);
    let hits = INDEX_CACHE_HITS.swap(0, Ordering::Relaxed);
    let misses = INDEX_CACHE_MISSES.swap(0, Ordering::Relaxed);
    let mut ranked: Vec<(String, ShaderMeshStats)> = agg.by_shader.drain().collect();
    ranked.sort_by(|a, b| {
        b.1.total_ms()
            .total_cmp(&a.1.total_ms())
            .then_with(|| b.1.groups.cmp(&a.1.groups))
    });
    ranked.truncate(20);
    let summary = WindowSummary {
        world_frame: agg.world_frames_total,
        window_frames: wf,
        draws_direct: agg.draws_direct,
        draws_indirect: agg.draws_indirect,
        replay_dispatches: agg.replay_dispatches,
        replay_groups: agg.replay_groups,
        vertices_materialized: agg.vertices_materialized,
        primitives_materialized: agg.primitives_materialized,
        index_cache_hits: hits,
        index_cache_misses: misses,
        replay_compute_ms: agg.replay_compute_ms,
        replay_raster_ms: agg.replay_raster_ms,
        cached_raster_ms: agg.cached_raster_ms,
        top20: ranked,
    };
    agg.window_frames = 0;
    agg.draws_direct = 0;
    agg.draws_indirect = 0;
    agg.replay_dispatches = 0;
    agg.replay_groups = 0;
    agg.vertices_materialized = 0;
    agg.primitives_materialized = 0;
    agg.replay_compute_ms = 0.0;
    agg.replay_raster_ms = 0.0;
    agg.cached_raster_ms = 0.0;
    drop(agg);

    let f = summary.window_frames as f64;
    let total_gpu = summary.replay_compute_ms + summary.replay_raster_ms + summary.cached_raster_ms;
    eprintln!(
        "oldwolf mesh stats | frame={frame_index} world_frame={} window={} | draws/f={:.1} (direct={:.1} indirect={:.1}) replay_dispatches/f={:.1} groups/f={:.1} verts/f={:.0} prims/f={:.0} index_cache(hit={} miss={}) gpu_ms/f(replay_compute={:.3} replay_raster={:.3} cached_raster={:.3} total={:.3})",
        summary.world_frame,
        summary.window_frames,
        (summary.draws_direct + summary.draws_indirect) as f64 / f,
        summary.draws_direct as f64 / f,
        summary.draws_indirect as f64 / f,
        summary.replay_dispatches as f64 / f,
        summary.replay_groups as f64 / f,
        summary.vertices_materialized as f64 / f,
        summary.primitives_materialized as f64 / f,
        summary.index_cache_hits,
        summary.index_cache_misses,
        summary.replay_compute_ms / f,
        summary.replay_raster_ms / f,
        summary.cached_raster_ms / f,
        total_gpu / f,
    );
    for (rank, (hash, s)) in summary.top20.iter().enumerate() {
        eprintln!(
            "oldwolf mesh top20 | #{:02} hash={hash} total_ms/f={:.3} (compute={:.3} raster={:.3}) draws/f={:.1} (d={} i={}) groups/f={:.1} verts/f={:.0} prims/f={:.0}",
            rank + 1,
            s.total_ms() / f,
            s.compute_ms / f,
            s.raster_ms / f,
            (s.draws_direct + s.draws_indirect) as f64 / f,
            s.draws_direct,
            s.draws_indirect,
            s.groups as f64 / f,
            s.verts as f64 / f,
            s.prims as f64 / f,
        );
    }
    Some(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;

    struct ResetStats;
    impl Drop for ResetStats {
        fn drop(&mut self) {
            set_test_override(None);
            reset_for_test();
        }
    }

    #[test]
    fn gpu_mesh_stats_timestamps_and_top20() -> Result<()> {
        let _reset = ResetStats;
        if std::env::var_os("OLDWOLF_MESH_STATS").is_none() {
            assert!(!enabled());
        }
        set_test_override(Some(true));
        reset_for_test();

        let gpu = Gpu::open()?;
        let d = &gpu.device;
        let pool = unsafe {
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family),
                None,
            )?
        };
        let cmd = unsafe {
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            )?[0]
        };
        let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None)? };

        // Scratch buffer holding a 4-byte indirect group count (42 groups) at offset 0.
        let scratch = Buffer::new(&gpu, 256, Placement::Mapped)?;
        unsafe {
            scratch
                .coherent_address()
                .unwrap()
                .as_ptr()
                .cast::<u32>()
                .write(42);
        }

        // Record a real GPU command buffer with timestamps + indirect group count readback.
        unsafe {
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            let mut rec = ChunkRecorder::begin(&gpu, d, cmd, true).expect("stats enabled");
            rec.begin_replay_compute(d, cmd);
            let d0 = rec.begin_replay_dispatch(
                d,
                cmd,
                "vs=aaaa111122223333 ps=0000",
                false,
                16,
                128,
                128,
            );
            d.cmd_fill_buffer(cmd, scratch.handle, 64, 192, 0x1234_5678);
            rec.end_replay_dispatch(d, cmd, d0, scratch.handle, 0);

            let d1 = rec.begin_replay_dispatch(
                d,
                cmd,
                "vs=bbbb444455556666 ps=0000",
                true,
                0,
                64,
                64,
            );
            d.cmd_fill_buffer(cmd, scratch.handle, 64, 192, 0x9abc_def0);
            rec.end_replay_dispatch(d, cmd, d1, scratch.handle, 0);
            rec.end_replay_compute(d, cmd);

            rec.begin_raster(d, cmd);
            d.cmd_fill_buffer(cmd, scratch.handle, 64, 192, 0);
            rec.end_raster(d, cmd);
            d.end_command_buffer(cmd)?;

            let pending = rec.finish();
            let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            d.queue_submit2(
                gpu.queue,
                &[vk::SubmitInfo2::default().command_buffer_infos(&cmds)],
                fence,
            )?;
            d.wait_for_fences(&[fence], true, u64::MAX)?;
            pending.complete();
        }

        note_index_cache(true);
        note_index_cache(true);
        note_index_cache(false);

        let mut summary = None;
        for f in 1..=REPORT_STRIDE_FRAMES {
            if let Some(s) = on_present(true, f) {
                summary = Some(s);
            }
        }
        let s = summary.expect("30th world frame must emit summary");
        assert_eq!(s.window_frames, 30);
        assert_eq!(s.draws_direct, 1);
        assert_eq!(s.draws_indirect, 1);
        assert_eq!(s.replay_dispatches, 2);
        assert_eq!(s.replay_groups, 16 + 42);
        assert_eq!(s.vertices_materialized, 16 * 128 + 42 * 64);
        assert_eq!(s.primitives_materialized, 16 * 128 + 42 * 64);
        assert_eq!(s.index_cache_hits, 2);
        assert_eq!(s.index_cache_misses, 1);
        assert_eq!(s.top20.len(), 2);
        assert!(s.replay_compute_ms >= 0.0 && s.replay_raster_ms >= 0.0);
        println!(
            "MESH_STATS TEST | groups={} verts={} prims={} cache=({}/{}) compute_ms={:.4} raster_ms={:.4} top0={}",
            s.replay_groups,
            s.vertices_materialized,
            s.primitives_materialized,
            s.index_cache_hits,
            s.index_cache_misses,
            s.replay_compute_ms,
            s.replay_raster_ms,
            s.top20[0].0,
        );

        unsafe {
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
        }
        Ok(())
    }
}
