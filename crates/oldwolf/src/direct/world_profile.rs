//! Parallel-safe world GPU profiler for `OLDWOLF_CORE_THREADS=1`.
//!
//! Each recorded batch acquires a recycled `VkQueryPool`, writes one
//! `vkCmdWriteTimestamp2` per command/shader-group boundary, and resolves the
//! queries when the batch completes on `retire_loop`.
//!
//! Switches (all default OFF, zero overhead when off):
//! - `OLDWOLF_WORLD_PROFILE=<streak>`: one-shot capture at world streak
//!   (`1` => streak 4, `N >= 2` => streak N).
//! - `OLDWOLF_WORLD_PROFILE_EVERY=<N>`: capture every Nth world frame (`0` => off).
//! - live switch `FRAME_DUMP=<N>`: the next frame's work in order, one line per
//!   run of draws with one pipeline or per command, with its time and pipeline
//!   statistics, in `oldwolf-frame-dump-N.tsv` next to the live file.
//! - `OLDWOLF_WORLD_PROFILE_SLOW_MS=<ms>`: capture every world frame cheaply and
//!   print the top-30 breakdown ONLY for frames whose GPU time exceeds `<ms>`.

use std::{
    collections::{BTreeMap, HashMap},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicI64, AtomicU8, AtomicU64, Ordering},
    },
};

use ash::vk;

use crate::gpu::Gpu;

use super::descriptors::FastMap;

/// Maximum timestamp queries per recycled batch pool (slot 0 = batch start anchor).
const POOL_QUERIES: u32 = 2048;
/// The same for a dumped frame.
const DUMP_QUERIES: u32 = 16384;
/// Maximum idle pools kept cached per Vulkan device.
const MAX_POOLED: usize = 128;
/// Top shaders/op groups printed per captured frame; a one-shot prints all.
const TOP_SHADERS: usize = 30;
/// Maximum number of slowest batches printed per captured frame.
const TOP_BATCHES: usize = 10;

const NO_FRAME: u64 = u64::MAX;

const MODE_OFF: u8 = 0;
const MODE_SINGLE_FRAME: u8 = 1;
const MODE_ALL_WORLD: u8 = 2;

const REASON_ONE_SHOT: u8 = 1 << 0;
const REASON_PERIODIC: u8 = 1 << 1;
const REASON_SLOW: u8 = 1 << 2;

static MODE: AtomicU8 = AtomicU8::new(MODE_OFF);
static ARMED_FRAME: AtomicU64 = AtomicU64::new(NO_FRAME);
/// The frame to dump, and the number its file gets.
static DUMP_FRAME: AtomicU64 = AtomicU64::new(NO_FRAME);
static DUMP_NUMBER: AtomicI64 = AtomicI64::new(0);
/// A dump was asked for and is not written yet.
static DUMP_BUSY: AtomicBool = AtomicBool::new(false);

const NO_STATS: u16 = u16::MAX;
pub(super) const STATS: vk::QueryPipelineStatisticFlags = vk::QueryPipelineStatisticFlags::from_raw(
    vk::QueryPipelineStatisticFlags::INPUT_ASSEMBLY_VERTICES.as_raw()
        | vk::QueryPipelineStatisticFlags::VERTEX_SHADER_INVOCATIONS.as_raw()
        | vk::QueryPipelineStatisticFlags::CLIPPING_INVOCATIONS.as_raw()
        | vk::QueryPipelineStatisticFlags::CLIPPING_PRIMITIVES.as_raw()
        | vk::QueryPipelineStatisticFlags::FRAGMENT_SHADER_INVOCATIONS.as_raw()
        | vk::QueryPipelineStatisticFlags::COMPUTE_SHADER_INVOCATIONS.as_raw(),
);

/// What a dumped batch records on top of the times.
struct Dump {
    stats: vk::QueryPool,
    next: u16,
    /// The query that counts now.
    open: Option<u16>,
    /// The one that ended for the next span.
    ended: u16,
    texts: Vec<String>,
    /// Texts of the scope and of the run being recorded.
    pass: u32,
    run: u32,
    compute: ComputeInfo,
}

/// Keep numeric data during recording. Format only when the TSV is written.
#[derive(Clone, Copy, Default)]
struct ComputeInfo {
    threads: u16,
    words: u8,
    pushed: u8,
    pipeline: bool,
    set: bool,
}

impl Dump {
    unsafe fn start(&mut self, d: &ash::Device, cmd: vk::CommandBuffer) {
        if u32::from(self.next) < DUMP_QUERIES {
            unsafe { d.cmd_begin_query(cmd, self.stats, u32::from(self.next), vk::QueryControlFlags::empty()) };
            self.open = Some(self.next);
            self.next += 1;
        }
    }

    unsafe fn stop(&mut self, d: &ash::Device, cmd: vk::CommandBuffer) {
        if let Some(query) = self.open.take() {
            unsafe { d.cmd_end_query(cmd, self.stats, u32::from(query)) };
            self.ended = query;
        }
    }

    fn text(&mut self, text: String) -> u32 {
        if let Some(at) = self.texts.iter().rposition(|t| *t == text) {
            return at as u32;
        }
        self.texts.push(text);
        self.texts.len() as u32 - 1
    }
}

/// What the segments of the dumped frame use, see [`super::core2::uses`].
static USES: Mutex<Vec<String>> = Mutex::new(Vec::new());

pub(super) fn note_uses(rows: String) {
    USES.lock().unwrap_or_else(|e| e.into_inner()).push(rows);
}

/// Whether `name` is in the comma list of `var`, read once.
fn listed(list: &OnceLock<Vec<String>>, var: &str, name: &str) -> bool {
    list.get_or_init(|| {
        let text = std::env::var(var).unwrap_or_default();
        text.split(',').map(|s| s.trim().to_owned()).filter(|s| !s.is_empty()).collect()
    })
    .iter()
    .any(|hash| super::table_image_trace::matches_hash(name, hash))
}

/// `OLDWOLF_SPLIT_TWICE=<hashes>`: a split dispatch also runs a second time.
pub(super) fn repeats(name: &str) -> bool {
    static LIST: OnceLock<Vec<String>> = OnceLock::new();
    listed(&LIST, "OLDWOLF_SPLIT_TWICE", name)
}

/// A new `FRAME_DUMP` number since the last call.
fn dump_wanted() -> bool {
    static LAST: AtomicI64 = AtomicI64::new(0);
    let number = crate::live::int(crate::live::Id::FrameDump);
    if number == LAST.swap(number, Ordering::Relaxed) || number == 0 {
        return false;
    }
    DUMP_NUMBER.store(number, Ordering::Relaxed);
    DUMP_BUSY.store(true, Ordering::Relaxed);
    true
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Config {
    pub(super) one_shot_streak: Option<u8>,
    pub(super) every: u64,
    pub(super) slow_ms: f64,
}

impl Config {
    #[inline]
    fn enabled(self) -> bool {
        self.one_shot_streak.is_some() || self.every > 0 || self.slow_ms > 0.0
    }

    fn from_env() -> Self {
        let one_shot_streak = std::env::var("OLDWOLF_WORLD_PROFILE")
            .ok()
            .and_then(|raw| {
                let n = raw.trim().parse::<u32>().ok()?;
                if n == 0 {
                    None
                } else if n == 1 {
                    Some(4u8)
                } else {
                    Some(n.min(u8::MAX as u32) as u8)
                }
            });
        let every = std::env::var("OLDWOLF_WORLD_PROFILE_EVERY")
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok())
            .unwrap_or(0);
        let slow_ms = std::env::var("OLDWOLF_WORLD_PROFILE_SLOW_MS")
            .ok()
            .and_then(|raw| raw.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(0.0);
        Self { one_shot_streak, every, slow_ms }
    }
}

#[cfg(test)]
static TEST_CONFIG: Mutex<Option<Config>> = Mutex::new(None);

#[cfg(test)]
static CAPTURED_REPORTS: Mutex<Vec<Vec<String>>> = Mutex::new(Vec::new());

fn config() -> Config {
    #[cfg(test)]
    if let Some(cfg) = *TEST_CONFIG.lock().unwrap_or_else(|e| e.into_inner()) {
        return cfg;
    }
    static CFG: OnceLock<Config> = OnceLock::new();
    *CFG.get_or_init(Config::from_env)
}

#[cfg(test)]
#[inline]
pub(super) fn configured() -> bool {
    config().enabled()
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(in crate::direct) enum OpKind {
    Compute = 0,
    Mesh = 1,
    Draw = 2,
    Copy = 3,
    Clear = 4,
    Other = 5,
}

impl OpKind {
    const COUNT: usize = 6;

    const fn as_str(self) -> &'static str {
        match self {
            Self::Compute => "compute",
            Self::Mesh => "mesh",
            Self::Draw => "draw",
            Self::Copy => "copy",
            Self::Clear => "clear",
            Self::Other => "other",
        }
    }
}

struct QueryPoolBlock {
    gpu: Arc<Gpu>,
    pool: vk::QueryPool,
}

unsafe impl Send for QueryPoolBlock {}

impl QueryPoolBlock {
    fn new(gpu: &Arc<Gpu>, count: u32) -> Option<Self> {
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(count);
        let pool = unsafe { gpu.device.create_query_pool(&info, None) }.ok()?;
        Some(Self { gpu: gpu.clone(), pool })
    }
}

impl Drop for QueryPoolBlock {
    fn drop(&mut self) {
        unsafe {
            self.gpu.device.destroy_query_pool(self.pool, None);
        }
    }
}

fn pool_cache() -> &'static Mutex<Vec<QueryPoolBlock>> {
    static CACHE: OnceLock<Mutex<Vec<QueryPoolBlock>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

fn acquire_pool(gpu: &Arc<Gpu>) -> Option<QueryPoolBlock> {
    let target = gpu.device.handle();
    {
        let mut guard = pool_cache().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = guard.iter().position(|b| b.gpu.device.handle() == target) {
            return Some(guard.swap_remove(pos));
        }
    }
    QueryPoolBlock::new(gpu, POOL_QUERIES)
}

fn recycle_pool(block: QueryPoolBlock) {
    let dev = block.gpu.device.handle();
    let mut guard = pool_cache().lock().unwrap_or_else(|e| e.into_inner());
    // Evict blocks from dead/replaced devices (e.g. across unit tests).
    guard.retain(|b| b.gpu.device.handle() == dev);
    if guard.len() < MAX_POOLED {
        guard.push(block);
    }
}

#[derive(Clone, Copy)]
enum NameRef {
    Static(&'static str),
    Interned(u16),
}

#[derive(Clone, Copy)]
struct OpSpan {
    start_q: u16,
    end_q: u16,
    kind: OpKind,
    count: u32,
    name: NameRef,
    /// Statistics query, scope text, run text and pipeline, for a dump.
    dump: (u16, u32, u32, u32),
    compute: ComputeInfo,
}

/// Active per-batch GPU timestamp recorder used on parallel recording lanes.
/// Zero allocations per command once a shader has been seen in the batch.
pub(in crate::direct) struct BatchRecorder {
    block: QueryPoolBlock,
    frame: u64,
    prev_q: u16,
    next_q: u16,
    truncated: bool,
    spans: Vec<OpSpan>,
    names_buf: String,
    name_spans: Vec<(u32, u32)>,
    ptr_to_name: FastMap<usize, u16>,
    limit: u32,
    dump: Option<Box<Dump>>,
}

impl BatchRecorder {
    /// Start profiling a command buffer on a lane. Must be called outside any
    /// dynamic rendering pass (right after `vkBeginCommandBuffer`).
    /// Returns `None` in a single relaxed atomic load when inactive.
    #[inline]
    pub(in crate::direct) unsafe fn begin(
        gpu: &Arc<Gpu>,
        d: &ash::Device,
        cmd: vk::CommandBuffer,
        frame: u64,
    ) -> Option<Self> {
        let mode = MODE.load(Ordering::Relaxed);
        if mode == MODE_OFF {
            return None;
        }
        if mode == MODE_SINGLE_FRAME && ARMED_FRAME.load(Ordering::Relaxed) != frame {
            return None;
        }
        unsafe { Self::begin_active(gpu, d, cmd, frame) }
    }

    #[cold]
    #[inline(never)]
    unsafe fn begin_active(
        gpu: &Arc<Gpu>,
        d: &ash::Device,
        cmd: vk::CommandBuffer,
        frame: u64,
    ) -> Option<Self> {
        let dumped = DUMP_FRAME.load(Ordering::Relaxed) == frame;
        let limit = if dumped { DUMP_QUERIES } else { POOL_QUERIES };
        let block = if dumped { QueryPoolBlock::new(gpu, limit)? } else { acquire_pool(gpu)? };
        let mut dump = None;
        if dumped {
            let info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::PIPELINE_STATISTICS)
                .pipeline_statistics(STATS)
                .query_count(limit);
            if let Ok(stats) = unsafe { d.create_query_pool(&info, None) } {
                unsafe { d.cmd_reset_query_pool(cmd, stats, 0, limit) };
                dump = Some(Box::new(Dump {
                    stats, next: 0, open: None, ended: NO_STATS, texts: vec![String::new()], pass: 0, run: 0,
                    compute: ComputeInfo::default(),
                }));
            }
        }
        unsafe {
            d.cmd_reset_query_pool(cmd, block.pool, 0, limit);
            d.cmd_write_timestamp2(
                cmd,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                block.pool,
                0,
            );
            if let Some(dump) = &mut dump {
                dump.start(d, cmd);
            }
        }
        Some(Self {
            block,
            frame,
            prev_q: 0,
            next_q: 1,
            truncated: false,
            spans: Vec::with_capacity(64),
            names_buf: String::with_capacity(512),
            name_spans: Vec::with_capacity(32),
            ptr_to_name: FastMap::default(),
            limit,
            dump,
        })
    }

    #[inline]
    fn intern_name(&mut self, ptr_key: usize, name: &str) -> NameRef {
        if ptr_key != 0
            && let Some(&idx) = self.ptr_to_name.get(&ptr_key)
        {
            return NameRef::Interned(idx);
        }
        if self.name_spans.len() >= u16::MAX as usize {
            return NameRef::Static("overflow");
        }
        let start = self.names_buf.len() as u32;
        self.names_buf.push_str(name);
        let len = name.len() as u32;
        let idx = self.name_spans.len() as u16;
        self.name_spans.push((start, len));
        if ptr_key != 0 {
            self.ptr_to_name.insert(ptr_key, idx);
        }
        NameRef::Interned(idx)
    }

    #[inline]
    unsafe fn write_span(
        &mut self,
        d: &ash::Device,
        cmd: vk::CommandBuffer,
        kind: OpKind,
        name: NameRef,
        count: u32,
        pipeline: u32,
    ) {
        if let Some(dump) = &mut self.dump {
            unsafe { dump.stop(d, cmd) };
        }
        if u32::from(self.next_q) >= self.limit {
            self.truncated = true;
            return;
        }
        let q = self.next_q;
        self.next_q += 1;
        unsafe {
            d.cmd_write_timestamp2(
                cmd,
                vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                self.block.pool,
                u32::from(q),
            );
        }
        self.spans.push(OpSpan {
            start_q: self.prev_q,
            end_q: q,
            kind,
            count,
            name,
            compute: self.dump.as_mut().map(|d| std::mem::take(&mut d.compute)).unwrap_or_default(),
            dump: self.dump.as_mut().map_or((NO_STATS, 0, 0, 0), |dump| {
                (std::mem::replace(&mut dump.ended, NO_STATS), dump.pass, std::mem::take(&mut dump.run), pipeline)
            }),
        });
        self.prev_q = q;
        if let Some(dump) = &mut self.dump {
            unsafe { dump.start(d, cmd) };
        }
    }

    /// Record a shader-attributed command or contiguous shader run.
    #[inline]
    pub(in crate::direct) unsafe fn mark_shader(
        &mut self,
        d: &ash::Device,
        cmd: vk::CommandBuffer,
        kind: OpKind,
        ptr_key: usize,
        name: &str,
        count: u32,
    ) {
        let name_ref = self.intern_name(ptr_key, name);
        unsafe { self.write_span(d, cmd, kind, name_ref, count, (ptr_key >> 4) as u32) };
    }

    /// Record a non-shader command (`copy`, `clear`, `pipeline barrier`, etc.).
    #[inline]
    pub(in crate::direct) unsafe fn mark_static(
        &mut self,
        d: &ash::Device,
        cmd: vk::CommandBuffer,
        kind: OpKind,
        label: &'static str,
        count: u32,
    ) {
        unsafe { self.write_span(d, cmd, kind, NameRef::Static(label), count, 0) };
    }

    /// `OLDWOLF_SPLIT_CS=<hashes>`: in a dumped frame, these dispatches are
    /// timed apart from what is recorded in front of them.
    pub(in crate::direct) fn splits(&self, name: &str) -> bool {
        static LIST: OnceLock<Vec<String>> = OnceLock::new();
        self.dump.is_some() && listed(&LIST, "OLDWOLF_SPLIT_CS", name)
    }

    /// This is the frame that is dumped.
    pub(in crate::direct) fn dumps(&self) -> bool {
        self.dump.is_some()
    }

    /// Everything earlier is finished and flushed at this mark.
    pub(in crate::direct) unsafe fn drain(&mut self, d: &ash::Device, cmd: vk::CommandBuffer, label: &'static str) {
        let all = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
        unsafe {
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&all));
            self.mark_static(d, cmd, OpKind::Other, label, 1);
        }
    }

    /// Before the command buffer ends.
    pub(in crate::direct) unsafe fn close(&mut self, d: &ash::Device, cmd: vk::CommandBuffer) {
        if let Some(dump) = &mut self.dump {
            unsafe { dump.stop(d, cmd) };
        }
    }

    /// In front of a rendering scope. A statistics query that starts inside
    /// one has to end there.
    pub(in crate::direct) unsafe fn enter_scope(&mut self, d: &ash::Device, cmd: vk::CommandBuffer) {
        if self.dump.is_some() {
            unsafe { self.write_span(d, cmd, OpKind::Other, NameRef::Static("before scope"), 1, 0) };
            if let Some(dump) = &mut self.dump {
                unsafe { dump.stop(d, cmd) };
                dump.ended = NO_STATS;
            }
        }
    }

    /// The scope has begun.
    pub(in crate::direct) unsafe fn in_scope(&mut self, d: &ash::Device, cmd: vk::CommandBuffer, text: impl FnOnce() -> String) {
        if let Some(dump) = &mut self.dump {
            dump.pass = dump.text(text());
            unsafe { dump.start(d, cmd) };
        }
    }

    /// The scope is about to end; the next mark is that of its last run.
    pub(in crate::direct) unsafe fn leave_scope(&mut self, d: &ash::Device, cmd: vk::CommandBuffer) {
        if let Some(dump) = &mut self.dump {
            unsafe { dump.stop(d, cmd) };
        }
    }

    pub(in crate::direct) fn compute_binds(
        &mut self,
        threads: [u32; 3],
        words: usize,
        (pipeline, set, pushed): (bool, bool, usize),
    ) {
        if let Some(dump) = &mut self.dump {
            dump.compute = ComputeInfo {
                threads: threads.into_iter().product::<u32>() as u16,
                words: words as u8,
                pushed: pushed as u8,
                pipeline,
                set,
            };
        }
    }

    /// The state of the run that the next mark ends.
    pub(in crate::direct) fn describe(&mut self, text: impl FnOnce() -> String) {
        if let Some(dump) = &mut self.dump {
            dump.run = dump.text(text());
        }
    }

    /// Freeze this recorder into a `PendingBatch` attached to `RecordedBatch`.
    pub(in crate::direct) fn finish(self) -> PendingBatch {
        PendingBatch {
            dump: self.dump,
            block: Some(self.block),
            frame: self.frame,
            used_queries: u32::from(self.next_q),
            truncated: self.truncated,
            spans: self.spans,
            names_buf: self.names_buf,
            name_spans: self.name_spans,
        }
    }
}

/// Completed-recording timestamp payload carried through `RecordedBatch` -> `RetireItem`
/// and resolved once the batch's timeline semaphore retires on `retire_loop`.
pub(in crate::direct) struct PendingBatch {
    block: Option<QueryPoolBlock>,
    frame: u64,
    used_queries: u32,
    truncated: bool,
    spans: Vec<OpSpan>,
    names_buf: String,
    name_spans: Vec<(u32, u32)>,
    dump: Option<Box<Dump>>,
}

impl PendingBatch {
    #[cfg(test)]
    pub(super) fn recycle_unsubmitted(mut self) {
        if let Some(block) = self.block.take() {
            if let Some(dump) = self.dump.take() {
                unsafe { block.gpu.device.destroy_query_pool(dump.stats, None) };
                return;
            }
            recycle_pool(block);
        }
    }

    /// The batch's lines for the dump, once its times are known.
    fn dump_lines(&self, dump: &Dump, gpu: &Gpu, batch: u64, time: impl Fn(u16) -> f64) -> String {
        use std::fmt::Write;
        let mut counts = vec![[0u64; 6]; usize::from(dump.next)];
        let read = dump.next == 0
            || unsafe {
                gpu.device.get_query_pool_results(
                    dump.stats, 0, &mut counts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
            }
            .is_ok();
        let mut out = String::new();
        for (index, span) in self.spans.iter().enumerate() {
            let (query, pass, run, pipeline) = span.dump;
            let c = counts.get(usize::from(query)).filter(|_| read).copied().unwrap_or_default();
            let _ = write!(
                out,
                "{batch}\t{index}\t{:.4}\t{:.4}\t{}\t{}\t{}\t{pipeline:x}\t{}\t",
                time(span.start_q),
                time(span.end_q),
                span.kind.as_str(),
                span.count,
                self.resolve_name(span.name),
                dump.texts[pass as usize],
            );
            let info = span.compute;
            if info.threads != 0 {
                let _ = write!(out, "threads={} pipeline={} set={} push={}/{}",
                    info.threads, info.pipeline as u8, info.set as u8, info.pushed, info.words);
            } else {
                out.push_str(&dump.texts[run as usize]);
            }
            let _ = writeln!(out, "\t{}\t{}\t{}\t{}\t{}\t{}", c[0], c[1], c[2], c[3], c[4], c[5]);
        }
        out
    }

    fn resolve_name(&self, name: NameRef) -> &str {
        match name {
            NameRef::Static(s) => s,
            NameRef::Interned(idx) => {
                let &(start, len) = &self.name_spans[idx as usize];
                &self.names_buf[start as usize..(start + len) as usize]
            }
        }
    }

    /// Read back GPU timestamps after `vkWaitSemaphores` succeeds, recycle the
    /// `VkQueryPool`, and fold the results into the frame accumulator.
    pub(in crate::direct) fn complete(mut self, batch_number: u64, batch_gpu_ms: f64) {
        let Some(block) = self.block.take() else {
            return;
        };
        let period_ns = f64::from(block.gpu.timestamp_period);
        let mask = u64::MAX >> (64 - block.gpu.timestamp_bits);
        let count = self.used_queries as usize;
        let mut stamps = vec![0u64; count];
        let ok = count >= 2
            && unsafe {
                block.gpu.device.get_query_pool_results(
                    block.pool,
                    0,
                    &mut stamps,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
            }
            .is_ok();
        let dump_lines = self.dump.take().map(|dump| {
            let lines = ok.then(|| {
                let zero = stamps[0] & mask;
                self.dump_lines(&dump, &block.gpu, batch_number, |query| {
                    let ticks = (stamps[usize::from(query)] & mask).wrapping_sub(zero) & mask;
                    if ticks > mask >> 1 { 0.0 } else { ticks as f64 * period_ns / 1e6 }
                })
            });
            unsafe { block.gpu.device.destroy_query_pool(dump.stats, None) };
            DumpBatch {
                at: stamps[0] & mask,
                period_ns,
                mask,
                batch: batch_number,
                lines: lines.unwrap_or_default(),
            }
        });
        if dump_lines.is_none() {
            recycle_pool(block);
        }

        let mut ops_ms = 0.0f64;
        let mut cat_ms = [0.0f64; OpKind::COUNT];
        let mut local_shaders: HashMap<(OpKind, &str), ShaderAccum> = HashMap::new();

        if ok {
            let half_mask = mask >> 1;
            for span in &self.spans {
                let s = stamps[span.start_q as usize] & mask;
                let e = stamps[span.end_q as usize] & mask;
                let diff = e.wrapping_sub(s) & mask;
                // Guard against minor out-of-order / wrapped timestamps producing
                // bogus multi-second spikes.
                let dt_ms = if diff > half_mask {
                    0.0
                } else {
                    (diff as f64 * period_ns) / 1_000_000.0
                };
                ops_ms += dt_ms;
                cat_ms[span.kind as usize] += dt_ms;
                let key = (span.kind, self.resolve_name(span.name));
                let entry = local_shaders.entry(key).or_default();
                entry.total_ms += dt_ms;
                entry.count = entry.count.saturating_add(u64::from(span.count.max(1)));
                if dt_ms > entry.max_ms {
                    entry.max_ms = dt_ms;
                }
            }
        }

        let effective_batch_ms = if batch_gpu_ms > 0.0 { batch_gpu_ms } else { ops_ms };
        let top_shader = local_shaders
            .iter()
            .max_by(|a, b| a.1.total_ms.total_cmp(&b.1.total_ms))
            .map(|((kind, name), acc)| {
                format!("{} {} ({:.3}ms)", kind.as_str(), name, acc.total_ms)
            })
            .unwrap_or_else(|| "none".to_owned());

        let summary = BatchSummary {
            batch_number,
            gpu_ms: effective_batch_ms,
            ops_ms,
            ops: self.spans.len() as u32,
            truncated: self.truncated,
            top_shader,
        };

        let owned_shaders: Vec<((OpKind, String), ShaderAccum)> = local_shaders
            .into_iter()
            .map(|((k, s), acc)| ((k, s.to_owned()), acc))
            .collect();

        let ready = {
            let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
            let default_reason = st.default_reason_for(self.frame);
            let frame_acc = st
                .frames
                .entry(self.frame)
                .or_insert_with(|| FrameAccum::new(self.frame, default_reason));
            frame_acc.batches_retired += 1;
            frame_acc.batches_total_gpu_ms += effective_batch_ms;
            frame_acc.ops_gpu_ms += ops_ms;
            if self.truncated {
                frame_acc.truncated_batches += 1;
            }
            if let Some(batch) = dump_lines {
                frame_acc.dump.push(batch);
            }
            for (dst, &src) in frame_acc.category_ms.iter_mut().zip(&cat_ms) {
                *dst += src;
            }
            for ((kind, name), acc) in owned_shaders {
                let dst = frame_acc.by_shader.entry((kind, name)).or_default();
                dst.total_ms += acc.total_ms;
                dst.count = dst.count.saturating_add(acc.count);
                if acc.max_ms > dst.max_ms {
                    dst.max_ms = acc.max_ms;
                }
            }
            frame_acc.batches.push(summary);
            if frame_acc.ready_to_flush() {
                st.frames.remove(&self.frame)
            } else {
                None
            }
        };

        if let Some(frame_acc) = ready {
            emit_frame(frame_acc, config());
        }
    }
}

#[derive(Default, Clone, Copy)]
struct ShaderAccum {
    total_ms: f64,
    count: u64,
    max_ms: f64,
}

struct BatchSummary {
    batch_number: u64,
    gpu_ms: f64,
    ops_ms: f64,
    ops: u32,
    truncated: bool,
    top_shader: String,
}

struct DumpBatch {
    at: u64,
    period_ns: f64,
    mask: u64,
    batch: u64,
    lines: String,
}

struct FrameAccum {
    frame: u64,
    reason: u8,
    present_seen: bool,
    batches_submitted: u32,
    batches_retired: u32,
    truncated_batches: u32,
    batches_total_gpu_ms: f64,
    ops_gpu_ms: f64,
    category_ms: [f64; OpKind::COUNT],
    by_shader: HashMap<(OpKind, String), ShaderAccum>,
    batches: Vec<BatchSummary>,
    dump: Vec<DumpBatch>,
}

impl FrameAccum {
    fn new(frame: u64, reason: u8) -> Self {
        Self {
            frame,
            reason,
            present_seen: false,
            batches_submitted: 0,
            batches_retired: 0,
            truncated_batches: 0,
            batches_total_gpu_ms: 0.0,
            ops_gpu_ms: 0.0,
            category_ms: [0.0; OpKind::COUNT],
            by_shader: HashMap::new(),
            batches: Vec::new(),
            dump: Vec::new(),
        }
    }

    fn ready_to_flush(&self) -> bool {
        self.present_seen && self.batches_retired >= self.batches_submitted
    }
}

#[derive(Default)]
struct ProfilerState {
    one_shot_done: bool,
    world_frames: u64,
    last_armed_frame: u64,
    last_armed_reason: u8,
    frames: BTreeMap<u64, FrameAccum>,
}

impl ProfilerState {
    fn default_reason_for(&self, frame: u64) -> u8 {
        if frame == self.last_armed_frame {
            self.last_armed_reason
        } else {
            REASON_SLOW
        }
    }
}

fn state() -> &'static Mutex<ProfilerState> {
    static STATE: OnceLock<Mutex<ProfilerState>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(ProfilerState::default()))
}

/// Record that a profiled batch for `frame` was submitted to Vulkan.
pub(in crate::direct) fn note_submitted(frame: u64) {
    let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
    let reason = st.default_reason_for(frame);
    let entry = st
        .frames
        .entry(frame)
        .or_insert_with(|| FrameAccum::new(frame, reason));
    entry.batches_submitted += 1;
}

/// Called from `NativeQueue::on_present_with_idle` (before `frame_index` advances
/// to `next_frame` on `core_threads`). Marks `presented_frame` presented, flushes
/// completed frames, and arms/disarms `next_frame` according to the switches.
pub(super) fn on_present(presented_frame: u64, next_frame: u64, world_streak: u8, _world: bool) {
    let cfg = config();
    let dump = dump_wanted();
    if !cfg.enabled() && !dump && !DUMP_BUSY.load(Ordering::Relaxed) {
        return;
    }

    let mut to_emit = Vec::new();
    {
        let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(acc) = st.frames.get_mut(&presented_frame) {
            acc.present_seen = true;
            if acc.ready_to_flush()
                && let Some(done) = st.frames.remove(&presented_frame)
            {
                to_emit.push(done);
            }
        }

        // Bound retained in-flight frames in case a frame never retired cleanly.
        let cutoff = presented_frame.saturating_sub(4);
        let stale_keys: Vec<u64> = st
            .frames
            .keys()
            .copied()
            .take_while(|&k| k < cutoff)
            .collect();
        for key in stale_keys {
            if let Some(done) = st.frames.remove(&key) {
                to_emit.push(done);
            }
        }

        // Decide whether to arm `next_frame`.
        let in_world = world_streak >= 1;
        let mut next_reason = 0u8;
        if !st.one_shot_done && cfg.one_shot_streak == Some(world_streak) {
            next_reason |= REASON_ONE_SHOT;
            st.one_shot_done = true;
        }
        if dump {
            next_reason |= REASON_ONE_SHOT;
            DUMP_FRAME.store(next_frame, Ordering::Relaxed);
            super::graphics::native::town_probe::arm(next_frame, DUMP_NUMBER.load(Ordering::Relaxed));
        }
        if cfg.every > 0 && in_world {
            st.world_frames = st.world_frames.saturating_add(1);
            if st.world_frames.is_multiple_of(cfg.every) {
                next_reason |= REASON_PERIODIC;
            }
        }
        if cfg.slow_ms > 0.0 && in_world {
            next_reason |= REASON_SLOW;
        }

        st.last_armed_frame = if next_reason != 0 { next_frame } else { NO_FRAME };
        st.last_armed_reason = next_reason;

        if next_reason != 0 {
            st.frames
                .entry(next_frame)
                .and_modify(|f| f.reason |= next_reason)
                .or_insert_with(|| FrameAccum::new(next_frame, next_reason));
        }

        if (cfg.slow_ms > 0.0 || cfg.every == 1) && in_world {
            ARMED_FRAME.store(next_frame, Ordering::Relaxed);
            MODE.store(MODE_ALL_WORLD, Ordering::Release);
        } else if next_reason != 0 {
            ARMED_FRAME.store(next_frame, Ordering::Relaxed);
            MODE.store(MODE_SINGLE_FRAME, Ordering::Release);
        } else {
            ARMED_FRAME.store(NO_FRAME, Ordering::Relaxed);
            MODE.store(MODE_OFF, Ordering::Release);
        }
    }

    for frame_acc in to_emit {
        emit_frame(frame_acc, cfg);
    }
}

fn format_trigger(reason: u8, slow_triggered: bool, slow_ms: f64) -> String {
    let mut parts = Vec::new();
    if reason & REASON_ONE_SHOT != 0 {
        parts.push("one_shot".to_owned());
    }
    if reason & REASON_PERIODIC != 0 {
        parts.push("every".to_owned());
    }
    if slow_triggered {
        parts.push(format!("slow>={slow_ms:.1}ms"));
    }
    if parts.is_empty() {
        "manual".to_owned()
    } else {
        parts.join("+")
    }
}

fn format_frame_report(mut acc: FrameAccum, cfg: Config) -> Option<Vec<String>> {
    let total_gpu_ms = acc.batches_total_gpu_ms.max(acc.ops_gpu_ms);
    let unconditional = (acc.reason & (REASON_ONE_SHOT | REASON_PERIODIC)) != 0;
    let slow_triggered = (acc.reason & REASON_SLOW) != 0 && cfg.slow_ms > 0.0 && total_gpu_ms >= cfg.slow_ms;
    if !unconditional && !slow_triggered {
        return None;
    }

    let trigger = format_trigger(acc.reason, slow_triggered, cfg.slow_ms);
    let mut lines = Vec::with_capacity(1 + TOP_BATCHES + TOP_SHADERS);
    lines.push(format!(
        "oldwolf world gpu profile | frame={} trigger={trigger} batches={} total_gpu_ms={:.3} ops_gpu_ms={:.3} compute_ms={:.3} mesh_ms={:.3} draw_ms={:.3} copy_ms={:.3} clear_ms={:.3} other_ms={:.3} truncated_batches={}",
        acc.frame,
        acc.batches.len(),
        acc.batches_total_gpu_ms,
        acc.ops_gpu_ms,
        acc.category_ms[OpKind::Compute as usize],
        acc.category_ms[OpKind::Mesh as usize],
        acc.category_ms[OpKind::Draw as usize],
        acc.category_ms[OpKind::Copy as usize],
        acc.category_ms[OpKind::Clear as usize],
        acc.category_ms[OpKind::Other as usize],
        acc.truncated_batches,
    ));

    acc.batches.sort_by(|a, b| b.gpu_ms.total_cmp(&a.gpu_ms));
    for (rank, b) in acc.batches.iter().take(TOP_BATCHES).enumerate() {
        let trunc = if b.truncated { " truncated=1" } else { "" };
        lines.push(format!(
            "oldwolf world gpu batch | frame={} #{} batch={} gpu_ms={:.3} ops_ms={:.3} ops={}{trunc} top=[{}]",
            acc.frame,
            rank + 1,
            b.batch_number,
            b.gpu_ms,
            b.ops_ms,
            b.ops,
            b.top_shader,
        ));
    }

    let denom = if acc.ops_gpu_ms > 0.0 {
        acc.ops_gpu_ms
    } else if acc.batches_total_gpu_ms > 0.0 {
        acc.batches_total_gpu_ms
    } else {
        1.0
    };
    let mut ranked: Vec<((OpKind, String), ShaderAccum)> = acc.by_shader.into_iter().collect();
    ranked.sort_by(|a, b| b.1.total_ms.total_cmp(&a.1.total_ms));
    let shown = if acc.reason & REASON_ONE_SHOT != 0 { usize::MAX } else { TOP_SHADERS };
    for (rank, ((kind, key), stats)) in ranked.into_iter().take(shown).enumerate() {
        let avg = if stats.count > 0 {
            stats.total_ms / stats.count as f64
        } else {
            0.0
        };
        let pct = 100.0 * stats.total_ms / denom;
        lines.push(format!(
            "oldwolf world gpu top | frame={} #{} total_ms={:.3} pct={:.1}% count={} max_ms={:.3} avg_ms={:.3} | {} {key}",
            acc.frame,
            rank + 1,
            stats.total_ms,
            pct,
            stats.count,
            stats.max_ms,
            avg,
            kind.as_str(),
        ));
    }
    Some(lines)
}

fn format_dump_tsv(batches: &mut [DumpBatch]) -> String {
    use std::fmt::Write;
    batches.sort_by_key(|d| (d.at, d.batch));
    let origin = batches.first().map_or(0, |d| d.at);
    let mut text = String::from(
        "batch\tindex\tfrom_ms\tto_ms\tkind\tcount\tname\tpipeline\tscope\tstate\tia_vertices\tvs\tclip_in\tclip_out\tps\tcs\tbatch_at_ms\n",
    );
    for d in batches.iter() {
        let ticks = d.at.wrapping_sub(origin) & d.mask;
        let at_ms = if ticks > (d.mask >> 1) {
            0.0
        } else {
            ticks as f64 * d.period_ns / 1e6
        };
        for line in d.lines.lines() {
            let _ = writeln!(text, "{line}\t{at_ms:.4}");
        }
    }
    text
}

/// Writes the dump of `acc`, its batches in the order the GPU began them.
fn write_dump(acc: &mut FrameAccum) {
    if DUMP_FRAME.load(Ordering::Relaxed) != acc.frame {
        return;
    }
    DUMP_FRAME.store(NO_FRAME, Ordering::Relaxed);
    DUMP_BUSY.store(false, Ordering::Relaxed);
    let text = format_dump_tsv(&mut acc.dump);
    let folder = crate::live::live_file_path().and_then(|p| p.parent().map(std::path::Path::to_owned)).unwrap_or_default();
    let path = folder.join(format!("oldwolf-frame-dump-{}.tsv", DUMP_NUMBER.load(Ordering::Relaxed)));
    match std::fs::write(&path, &text) {
        Ok(()) => eprintln!(
            "oldwolf frame dump | frame={} batches={} of {} lines={} path={}",
            acc.frame, acc.dump.len(), acc.batches_submitted, text.lines().count() - 1, path.display(),
        ),
        Err(error) => eprintln!("oldwolf frame dump failed | {} {error}", path.display()),
    }
    let uses = std::mem::take(&mut *USES.lock().unwrap_or_else(|e| e.into_inner()));
    if !uses.is_empty() {
        let path = folder.join(format!("oldwolf-frame-uses-{}.tsv", DUMP_NUMBER.load(Ordering::Relaxed)));
        let text = super::core2::uses::HEAD.to_owned() + &uses.concat();
        match std::fs::write(&path, &text) {
            Ok(()) => eprintln!("oldwolf frame uses | segments={} bytes={}", uses.len(), text.len()),
            Err(error) => eprintln!("oldwolf frame uses failed | {error}"),
        }
    }
}

fn emit_frame(mut acc: FrameAccum, cfg: Config) {
    write_dump(&mut acc);
    let Some(lines) = format_frame_report(acc, cfg) else {
        return;
    };
    for line in &lines {
        eprintln!("{line}");
    }
    #[cfg(test)]
    CAPTURED_REPORTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(lines);
}

#[cfg(test)]
pub(super) struct TestGuard;

#[cfg(test)]
impl TestGuard {
    pub(super) fn install(cfg: Config) -> Self {
        *TEST_CONFIG.lock().unwrap_or_else(|e| e.into_inner()) = Some(cfg);
        CAPTURED_REPORTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
        *st = ProfilerState::default();
        ARMED_FRAME.store(NO_FRAME, Ordering::Relaxed);
        MODE.store(MODE_OFF, Ordering::Release);
        Self
    }

    pub(super) fn arm_frame_for_bench(&self, frame: u64) {
        ARMED_FRAME.store(frame, Ordering::Relaxed);
        MODE.store(MODE_ALL_WORLD, Ordering::Release);
    }

    pub(super) fn take_reports(&self) -> Vec<Vec<String>> {
        std::mem::take(&mut *CAPTURED_REPORTS.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

#[cfg(test)]
impl Drop for TestGuard {
    fn drop(&mut self) {
        *TEST_CONFIG.lock().unwrap_or_else(|e| e.into_inner()) = None;
        CAPTURED_REPORTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        let mut st = state().lock().unwrap_or_else(|e| e.into_inner());
        *st = ProfilerState::default();
        ARMED_FRAME.store(NO_FRAME, Ordering::Relaxed);
        MODE.store(MODE_OFF, Ordering::Release);
        pool_cache().lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dump_batches_include_relative_start_ms() {
        let mut batches = vec![
            DumpBatch {
                at: 2_500_000,
                period_ns: 40.0,
                mask: u64::MAX,
                batch: 20,
                lines: "20\t0\t0.0000\t0.5000\tcompute\t1\t8a906655\t0\t\t\t0\t0\t0\t0\t0\t0\n".to_owned(),
            },
            DumpBatch {
                at: 1_000_000,
                period_ns: 40.0,
                mask: u64::MAX,
                batch: 10,
                lines: "10\t0\t0.0000\t1.0000\tdraw\t1\tfirst\t0\t\t\t0\t0\t0\t0\t0\t0\n".to_owned(),
            },
        ];
        let tsv = format_dump_tsv(&mut batches);
        let lines: Vec<&str> = tsv.lines().collect();
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0].matches('\t').count(), 16);
        assert!(lines[0].ends_with("\tbatch_at_ms"));
        // Batch 10 started first -> 0.0000 ms; batch 20 started 1_500_000 ticks * 40ns = 60.0000 ms later.
        assert!(lines[1].starts_with("10\t0\t") && lines[1].ends_with("\t0.0000"));
        assert!(lines[2].starts_with("20\t0\t") && lines[2].ends_with("\t60.0000"));
    }

    #[test]
    fn defaults_off_and_zero_overhead_when_disabled() {
        let _guard = TestGuard::install(Config::default());
        assert!(!configured());
        assert_eq!(MODE.load(Ordering::Relaxed), MODE_OFF);
        on_present(0, 1, 4, true);
        assert_eq!(MODE.load(Ordering::Relaxed), MODE_OFF);
        assert_eq!(ARMED_FRAME.load(Ordering::Relaxed), NO_FRAME);
    }

    #[test]
    fn one_shot_every_and_slow_ms_gating_and_top30_ranking() {
        // 1. One-shot streak=4 arms frame 5 only once, then returns to MODE_OFF.
        {
            let guard = TestGuard::install(Config {
                one_shot_streak: Some(4),
                every: 0,
                slow_ms: 0.0,
            });
            on_present(2, 3, 3, true);
            assert_eq!(MODE.load(Ordering::Relaxed), MODE_OFF);
            on_present(3, 4, 4, true);
            assert_eq!(MODE.load(Ordering::Relaxed), MODE_SINGLE_FRAME);
            assert_eq!(ARMED_FRAME.load(Ordering::Relaxed), 4);
            // Frame 4 presented (0 batches submitted -> immediately emits).
            on_present(4, 5, 5, true);
            assert_eq!(MODE.load(Ordering::Relaxed), MODE_OFF);
            let reports = guard.take_reports();
            assert_eq!(reports.len(), 1);
            assert!(reports[0][0].contains("frame=4 trigger=one_shot"));
        }

        // 2. Periodic every=3 arms every 3rd world frame.
        {
            let _guard = TestGuard::install(Config {
                one_shot_streak: None,
                every: 3,
                slow_ms: 0.0,
            });
            on_present(0, 1, 1, true);
            assert_eq!(MODE.load(Ordering::Relaxed), MODE_OFF);
            on_present(1, 2, 2, true);
            assert_eq!(MODE.load(Ordering::Relaxed), MODE_OFF);
            on_present(2, 3, 3, true);
            assert_eq!(MODE.load(Ordering::Relaxed), MODE_SINGLE_FRAME);
            assert_eq!(ARMED_FRAME.load(Ordering::Relaxed), 3);
            on_present(3, 4, 4, true);
            assert_eq!(MODE.load(Ordering::Relaxed), MODE_OFF);
        }

        // 3. Slow-frame filter suppresses fast frames and prints top 30 on slow frames.
        {
            let cfg = Config {
                one_shot_streak: None,
                every: 0,
                slow_ms: 500.0,
            };
            let mut fast = FrameAccum::new(10, REASON_SLOW);
            fast.batches_total_gpu_ms = 22.5;
            fast.ops_gpu_ms = 21.0;
            assert!(
                format_frame_report(fast, cfg).is_none(),
                "fast frame under slow_ms threshold must not print"
            );

            let mut slow = FrameAccum::new(11, REASON_SLOW);
            slow.batches_total_gpu_ms = 1850.0;
            slow.ops_gpu_ms = 1840.0;
            slow.category_ms[OpKind::Compute as usize] = 1200.0;
            slow.category_ms[OpKind::Mesh as usize] = 400.0;
            slow.category_ms[OpKind::Draw as usize] = 200.0;
            slow.category_ms[OpKind::Copy as usize] = 25.0;
            slow.category_ms[OpKind::Clear as usize] = 10.0;
            slow.category_ms[OpKind::Other as usize] = 5.0;
            slow.batches.push(BatchSummary {
                batch_number: 77,
                gpu_ms: 1500.0,
                ops_ms: 1495.0,
                ops: 40,
                truncated: false,
                top_shader: "compute deadbeef00000001 (1200.000ms)".to_owned(),
            });
            for i in 0..40u32 {
                let kind = if i == 0 {
                    OpKind::Compute
                } else if i == 1 {
                    OpKind::Mesh
                } else {
                    OpKind::Draw
                };
                slow.by_shader.insert(
                    (kind, format!("shader_{i:02}")),
                    ShaderAccum {
                        total_ms: 100.0 - f64::from(i),
                        count: u64::from(i + 1),
                        max_ms: 50.0,
                    },
                );
            }
            let lines = format_frame_report(slow, cfg).expect("slow frame must emit");
            assert!(lines[0].contains("frame=11 trigger=slow>=500.0ms"));
            assert!(lines[0].contains("compute_ms=1200.000 mesh_ms=400.000 draw_ms=200.000"));
            let top_lines: Vec<&String> = lines
                .iter()
                .filter(|l| l.starts_with("oldwolf world gpu top |"))
                .collect();
            assert_eq!(top_lines.len(), TOP_SHADERS, "must cap at top 30");
            assert!(top_lines[0].contains("#1 total_ms=100.000"));
            assert!(top_lines[0].contains("| compute shader_00"));
            assert!(top_lines[1].contains("| mesh shader_01"));
        }
    }

    #[test]
    fn rx580_world_profile_captures_real_timestamps_and_slow_filter() {
        let gpu = Gpu::open().expect("RX 580 Vulkan device");
        let d = &gpu.device;

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(gpu.family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let cmd_pool = unsafe { d.create_command_pool(&pool_info, None) }.expect("cmd pool");
        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe { d.allocate_command_buffers(&alloc) }.expect("cmd")[0];
        let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }.expect("fence");

        // Allocate two small buffers to run real GPU copies inside a profiled batch.
        let src = crate::memory::Buffer::new(&gpu, 256 << 10, crate::memory::Placement::Mapped)
            .expect("src buf");
        let dst = crate::memory::Buffer::new(&gpu, 256 << 10, crate::memory::Placement::Mapped)
            .expect("dst buf");

        let guard = TestGuard::install(Config {
            one_shot_streak: None,
            every: 0,
            // Tiny positive threshold so our real GPU work triggers slow_ms report.
            slow_ms: 0.0001,
        });
        // Enter world mode on frame 0 -> arms frame 1 with MODE_ALL_WORLD.
        on_present(0, 1, 1, true);
        assert_eq!(MODE.load(Ordering::Relaxed), MODE_ALL_WORLD);

        unsafe {
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .expect("begin");
            let mut rec = BatchRecorder::begin(&gpu, d, cmd, 1).expect("recorder active");
            let region = [vk::BufferCopy { src_offset: 0, dst_offset: 0, size: 256 << 10 }];
            d.cmd_copy_buffer(cmd, src.handle, dst.handle, &region);
            rec.mark_static(d, cmd, OpKind::Copy, "buffer copy", 1);
            d.cmd_fill_buffer(cmd, dst.handle, 0, 256 << 10, 0x1234_5678);
            rec.mark_static(d, cmd, OpKind::Clear, "color clear", 1);
            d.cmd_copy_buffer(cmd, dst.handle, src.handle, &region);
            rec.mark_shader(d, cmd, OpKind::Compute, 0x1001, "aabbccdd00112233", 4);
            d.cmd_copy_buffer(cmd, src.handle, dst.handle, &region);
            rec.mark_shader(d, cmd, OpKind::Mesh, 0x2002, "vs=1122334455667788 ps=8877665544332211", 2);
            d.end_command_buffer(cmd).expect("end");

            let pending = rec.finish();
            note_submitted(1);
            let info = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            crate::copy_backing::submit(&gpu, &info, fence).expect("submit");
            d.wait_for_fences(&[fence], true, u64::MAX).expect("wait");

            // Simulate present arriving before retire completes, then retire flushing frame 1.
            on_present(1, 2, 2, true);
            assert!(guard.take_reports().is_empty(), "must wait for retiring batch");
            pending.complete(42, 0.0);
        }

        let reports = guard.take_reports();
        assert_eq!(reports.len(), 1, "frame 1 should flush once last batch retires");
        let header = &reports[0][0];
        assert!(header.contains("oldwolf world gpu profile | frame=1"));
        assert!(header.contains("batches=1"));
        assert!(
            reports[0]
                .iter()
                .any(|l| l.contains("oldwolf world gpu top |") && l.contains("compute aabbccdd00112233"))
        );
        assert!(
            reports[0].iter().any(|l| l.contains("oldwolf world gpu top |")
                && l.contains("mesh vs=1122334455667788 ps=8877665544332211"))
        );

        unsafe {
            d.destroy_fence(fence, None);
            d.destroy_command_pool(cmd_pool, None);
        }
    }
}
