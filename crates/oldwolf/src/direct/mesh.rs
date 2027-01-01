//! Live native mesh replay (uint8 index cache, direct/indirect draw arguments)
//! and ABI tracing for slots 61, 100 and 129.

use std::{
    borrow::Cow,
    path::PathBuf,
    sync::{
        Arc, OnceLock, Weak,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Instant,
};

use anyhow::{Context, Result, ensure};
use ash::vk;

use crate::{
    com::{Ref, This},
    gpu::Gpu,
    memory::{Buffer, Placement},
    record::{BufferSpan, Recording},
    signature::Signature,
    spirv::mesh::vertex::{ListSource, MeshDescriptor, MeshMeta, MeshSelection},
};

use super::{
    Command, Device, List, Resource,
    descriptors::{BufferDescriptor, FastMap, FastSet, Look, MeshView, Slot, Tables},
    reach::Reach,
    spans::Spans,
};

mod copies;
pub(crate) mod harness;
#[cfg(test)]
mod empty_draws;
#[cfg(test)]
mod reuse_bench;
#[cfg(test)]
mod small_draws_bench;
#[cfg(test)]
mod expand_tests;
#[cfg(test)]
mod made;
pub(super) mod order;
pub(crate) mod replay;
#[cfg(test)]
mod short_tests;
pub(crate) mod stats;

const DECODE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_mesh_indices.spv"));
const DRAWS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_mesh_draws.spv"));
const EXPAND_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_mesh_expand.spv"));
/// One job of `expand`: the push constants of the draw, then which part of it.
const EXPAND_JOB_BYTES: usize = 80;

/// Reusable device-local scratch buffer for GPU-built `VkDrawIndexedIndirectCommand` records.
pub(super) const SCRATCH_BYTES: u64 = 32 << 20;
const CACHE_BUDGET_BYTES: u64 = 128 << 20;

/// What the topology cache did since the start, for the reports of core 2:
/// meshes made and the nanoseconds that took, meshes thrown out, looks for
/// old ones and the nanoseconds of those. Then what it holds: bytes, meshes.
pub(super) static CACHE_WORK: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
pub(super) static CACHE_HELD: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn count(what: usize, n: u64) {
    CACHE_WORK[what].fetch_add(n, Ordering::Relaxed);
}

/// When the topology cache is full, and what stays then.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct CacheLimits {
    most: u64,
    keep: u64,
    /// One look for old meshes per frame at most. When all are in use there is
    /// nothing to find, and each new mesh would look again.
    once: bool,
}

impl CacheLimits {
    /// Of `MESH_CACHE_MIB`, where 0 is the way it was.
    fn of(mib: i64) -> Self {
        if mib == 0 {
            return Self { most: CACHE_BUDGET_BYTES, keep: CACHE_BUDGET_BYTES * 3 / 4, once: false };
        }
        let most = (mib.clamp(64, 1024) as u64) << 20;
        // A quarter at once is a burst of meshes made again.
        Self { most, keep: most - most / 16, once: true }
    }

    /// Whether to look for old meshes with `held` bytes in frame `frame`,
    /// when the last look was in `looked`.
    fn look(self, held: u64, frame: u64, looked: Option<u64>) -> bool {
        held > self.most && !(self.once && looked == Some(frame))
    }
}
const MAX_DEVICE_LOCAL_MESHLETS: u32 = 16_384;
const MAX_INDIRECT_LIST_GROUPS: u32 = 32_768;
const MIN_INDIRECT_LIST_GROUPS: u32 = 1_024;
const MAX_DRAWS_WORKGROUPS: u32 = 32;

struct Settings {
    off: Option<PathBuf>,
    replay: bool,
    trace: bool,
}

static SETTINGS: OnceLock<Settings> = OnceLock::new();
static ACTIVE: AtomicBool = AtomicBool::new(false);
static DIRECT: AtomicU64 = AtomicU64::new(0);
static DIRECT_X: AtomicU64 = AtomicU64::new(0);
static RECORDED_DIRECT: AtomicU64 = AtomicU64::new(0);
static RECORDED_INDIRECT: AtomicU64 = AtomicU64::new(0);

fn settings() -> &'static Settings {
    SETTINGS.get_or_init(|| {
        let replay = std::env::var_os("OLDWOLF_MESH").is_none_or(|x| x != "0");
        let trace = std::env::var_os("OLDWOLF_MESH_TRACE").is_some_and(|x| x == "1");
        let off = (replay || trace)
            .then(std::env::current_exe)
            .and_then(Result::ok)
            .map(|exe| exe.with_file_name("oldwolf-mesh.off"));
        ACTIVE.store(
            off.as_ref().is_none_or(|sentinel| !sentinel.exists()),
            Ordering::Relaxed,
        );
        Settings { off, replay, trace }
    })
}

fn tracing() -> bool {
    settings().trace && ACTIVE.load(Ordering::Relaxed)
}

pub(super) fn configured() -> bool {
    settings().replay
}

pub(super) fn enabled() -> bool {
    settings().replay && ACTIVE.load(Ordering::Relaxed)
}

pub(crate) fn refresh() {
    if let Some(sentinel) = SETTINGS.get().and_then(|settings| settings.off.as_ref()) {
        let active = !sentinel.exists();
        if ACTIVE.swap(active, Ordering::Relaxed) != active {
            println!("oldwolf mesh path | enabled={active}");
        }
    }
}

pub(super) fn stream_stage(tag: u32, code: &[u8]) {
    static TAGS: [AtomicBool; 2] = [const { AtomicBool::new(false) }; 2];
    if !tracing() || TAGS[(tag - 23) as usize].swap(true, Ordering::Relaxed) {
        return;
    }
    let stage = victory_shader::Container::parse(code)
        .ok()
        .and_then(|container| {
            let part = container.part(victory_shader::FourCC::DXIL)?;
            let version = part.data.get(0..4)?.try_into().ok()?;
            (part.data.get(8..12) == Some(b"DXIL")).then(|| u32::from_le_bytes(version) >> 16)
        });
    println!(
        "oldwolf mesh stream | tag={tag} program-kind={stage:?} bytes={}",
        code.len()
    );
}

// ---- Live runtime & decoded topology cache ----

pub(super) struct TopologyCache {
    pub(super) indices: Buffer,
    pub(super) counts: Buffer,
    pub(super) direct_draws: Buffer,
    pub(super) meshlets: u32,
    pub(super) source_size: u32,
    /// How many commands `direct_draws` holds.
    commands: u32,
    /// Set for a table of commands per group rather than per meshlet, whose
    /// groups hold `1 << shift` copies (see [`copies`]).
    shift: Option<u8>,
    bytes: u64,
    publication: Option<(Arc<AtomicU64>, AtomicU64)>,
    decoded: AtomicBool,
    last_used_frame: AtomicU64,
    order: order::Order,
}

impl TopologyCache {
    fn new(
        gpu: &Arc<Gpu>,
        meshlets: u32,
        source_size: u32,
        publication: Option<Arc<AtomicU64>>,
        frame: u64,
    ) -> Result<Self> {
        Self::sized(gpu, meshlets, None, meshlets, source_size, publication, frame)
    }

    /// `commands` commands, one per group, for groups that wrap around the
    /// meshlets or hold copies of the only one.
    fn table(
        gpu: &Arc<Gpu>,
        meshlets: u32,
        shift: u8,
        commands: u32,
        source_size: u32,
        publication: Option<Arc<AtomicU64>>,
        frame: u64,
    ) -> Result<Self> {
        Self::sized(gpu, meshlets, Some(shift), commands, source_size, publication, frame)
    }

    fn sized(
        gpu: &Arc<Gpu>,
        meshlets: u32,
        shift: Option<u8>,
        commands: u32,
        source_size: u32,
        publication: Option<Arc<AtomicU64>>,
        frame: u64,
    ) -> Result<Self> {
        // A table that wraps draws the mesh's own indices.
        let (idx_bytes, cnt_bytes) = match shift {
            None => (u64::from(meshlets) * 384, u64::from(meshlets) * 4),
            Some(0) => (16, 16),
            Some(_) => (384, 16),
        };
        let draw_bytes = u64::from(commands) * 20;
        let indices = Buffer::with_usage(
            gpu,
            idx_bytes,
            Placement::Local,
            vk::BufferUsageFlags::INDEX_BUFFER,
        )?;
        let counts = Buffer::new(gpu, cnt_bytes, Placement::Local)?;
        let direct_draws = Buffer::with_usage(
            gpu,
            draw_bytes,
            Placement::Local,
            vk::BufferUsageFlags::INDIRECT_BUFFER,
        )?;
        let pub_state = publication.map(|p| {
            let rev = p.load(Ordering::Acquire);
            (p, AtomicU64::new(rev))
        });
        Ok(Self {
            indices,
            counts,
            direct_draws,
            meshlets,
            source_size,
            commands,
            shift,
            bytes: idx_bytes + cnt_bytes + draw_bytes,
            publication: pub_state,
            decoded: AtomicBool::new(false),
            last_used_frame: AtomicU64::new(frame),
            order: order::Order::default(),
        })
    }

    fn publication_stale(&self) -> bool {
        self.publication
            .as_ref()
            .is_some_and(|(p, last)| p.load(Ordering::Acquire) != last.load(Ordering::Acquire))
    }

    fn needs_decode(&self) -> bool {
        !self.decoded.load(Ordering::Acquire) || self.publication_stale() || self.order.undo()
    }

    fn mark_decoded(&self) {
        if let Some((p, last)) = &self.publication {
            last.store(p.load(Ordering::Acquire), Ordering::Release);
        }
        self.order.made();
        self.decoded.store(true, Ordering::Release);
    }
}

// Topologies whose decode the batch being recorded holds. Recording marks
// them decoded so later passes of the batch skip the work, but the batch can
// still fail before `vkQueueSubmit2` and be recorded again in halves. The mark
// must not outlive it: the draws would then read index and instance counts
// from memory no decode ever wrote (fps19-01 frames 1750-1753: constant
// 3.45 s batches of 8 small loop-free commands, then a TDR).
thread_local! {
    static RECORDED_DECODES: std::cell::RefCell<Vec<Arc<TopologyCache>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Ends the decodes of one submission attempt: kept, or owed again.
pub(super) fn finish_decodes(submitted: bool) {
    let recorded = RECORDED_DECODES.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
    if submitted || recorded.is_empty() {
        return;
    }
    for topology in &recorded {
        topology.decoded.store(false, Ordering::Release);
    }
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() {
        eprintln!("oldwolf mesh decode owed again | n={n} topologies={} (batch not submitted)", recorded.len());
    }
}

/// A decode a segment of core 2 relies on. Segments are recorded side by
/// side and join the queue in another order, so whether the mesh is decoded
/// is known only there: a recorder that took another one's word for it drew
/// with counts no decode had written yet (run core2-03, a GPU hang).
pub(super) struct DecodeJob {
    topology: Arc<TopologyCache>,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    push: PushBytes,
    groups: u32,
    /// What puts its triangles in order later on.
    order: vk::Pipeline,
}

impl DecodeJob {
    /// Asked on the submit thread, after everything in front joined.
    pub(super) fn needed(&self) -> bool {
        self.topology.needs_decode()
    }

    /// SAFETY: `cmd` is open, with all earlier writes visible to it; the
    /// caller makes the decode visible to what follows.
    pub(super) unsafe fn record(&self, d: &ash::Device, cmd: vk::CommandBuffer, bound: &mut vk::Pipeline) {
        unsafe {
            if std::mem::replace(bound, self.pipeline) != self.pipeline {
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            }
            d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &self.push);
            d.cmd_dispatch(cmd, self.groups, 1, 1);
        }
        self.topology.mark_decoded();
    }
}

#[derive(Default)]
struct Deferred {
    jobs: Vec<DecodeJob>,
    seen: FastSet<usize>,
    /// Title memory the segment itself writes: a mesh in it is decoded in
    /// the segment, behind the write.
    writes: Vec<(u64, u64)>,
    /// From the first byte of `writes` to the last.
    written: Option<(u64, u64)>,
    /// Where the views of the segment's meshes are (`MESH_PREP_SHORT`).
    spans: Option<Spans>,
}

impl Deferred {
    fn write(&mut self, address: u64, bytes: u64) {
        let (from, to) = self.written.unwrap_or((address, address + bytes));
        self.written = Some((from.min(address), to.max(address + bytes)));
        self.writes.push((address, bytes));
    }

    fn writes_in(&self, from: u64, to: u64) -> bool {
        self.written.is_some_and(|(first, last)| first < to && from < last)
            && self.writes.iter().any(|&(at, bytes)| at < to && from < at + bytes)
    }
}

thread_local! {
    static DEFERRED: std::cell::RefCell<Option<Deferred>> = const { std::cell::RefCell::new(None) };
}

/// From here on this thread leaves decodes to the submit thread.
pub(super) fn defer_decodes(writes: Vec<(u64, u64)>) {
    let mut deferred = Deferred { spans: short_spans(), ..Deferred::default() };
    writes.into_iter().for_each(|(address, bytes)| deferred.write(address, bytes));
    DEFERRED.with(|slot| *slot.borrow_mut() = Some(deferred));
}

/// For the segment that begins, if its passes go the short way
/// ([`prepare_pass_short`]).
fn short_spans() -> Option<Spans> {
    use super::binding_validate as validation;
    if !crate::live::on(crate::live::Id::MeshPrepShort)
        || validation::refresh_buffer_records()
        || validation::validate_bindings()
    {
        return None;
    }
    let mut spans = Spans::default();
    spans.set(true);
    spans.on().then_some(spans)
}

/// `f` with the spans of the segment, if its passes go the short way.
fn with_spans<R>(f: impl FnOnce(&mut Spans) -> R) -> Option<R> {
    let mut spans = DEFERRED.with(|slot| slot.borrow_mut().as_mut()?.spans.take())?;
    let result = f(&mut spans);
    DEFERRED.with(|slot| {
        if let Some(deferred) = &mut *slot.borrow_mut() {
            deferred.spans = Some(spans);
        }
    });
    Some(result)
}

/// The segment being recorded writes this memory from here on.
pub(super) fn segment_writes(address: u64, bytes: u64) {
    DEFERRED.with(|slot| {
        if let Some(deferred) = &mut *slot.borrow_mut() {
            deferred.write(address, bytes);
        }
    });
}

/// The decodes since [`defer_decodes`], which ends here.
pub(super) fn take_decodes() -> Vec<DecodeJob> {
    let Some(mut deferred) = DEFERRED.with(|slot| slot.borrow_mut().take()) else { return Vec::new() };
    if let Some(spans) = &mut deferred.spans {
        spans.end();
    }
    deferred.jobs
}

/// Address and size of the mesh, and 0 or `1 + shift` for a table.
type CacheKey = (u64, u64, u8);

pub(super) struct Runtime {
    gpu: Arc<Gpu>,
    pub(super) layout: vk::PipelineLayout,
    pub(super) decode_pipeline: vk::Pipeline,
    pub(super) draws_pipeline: vk::Pipeline,
    copies_pipeline: vk::Pipeline,
    elements_pipeline: vk::Pipeline,
    expand_pipeline: vk::Pipeline,
    order_pipeline: vk::Pipeline,
    pub(super) scratch: Arc<Buffer>,
    cache: FastMap<CacheKey, Arc<TopologyCache>>,
    cached_bytes: u64,
    /// The frame of the last look for old meshes.
    looked: Option<u64>,
    /// Thrown out, to be freed when the runtime is let go ([`with_runtime`]).
    gone: Vec<Arc<TopologyCache>>,
    replay: Option<replay::Scratch>,
}

pub(super) fn work_bytes(device: &Device) -> Option<u64> {
    let guard = device.mesh.try_lock().ok()?;
    Some(guard.as_ref().map_or(0, |rt| {
        rt.scratch.size + rt.replay.as_ref().map_or(0, |replay| replay.buffer.size)
    }))
}

/// Evicts every decoded mesh that nobody holds and that was not drawn in the
/// newest two frames, and any deferred drops, under memory exhaustion: those on
/// the screen would only be decoded again at once. Returns the bytes freed.
pub(super) fn evict_all_idle(device: &Device) -> u64 {
    let mut dropped = Vec::new();
    let mut freed = 0u64;
    if let Ok(mut guard) = device.mesh.try_lock()
        && let Some(rt) = guard.as_mut()
    {
        for old in rt.gone.drain(..) {
            freed = freed.saturating_add(old.bytes);
            dropped.push(old);
        }
        let newest = rt.cache.values().map(|v| v.last_used_frame.load(Ordering::Relaxed)).max().unwrap_or(0);
        let keys: Vec<(CacheKey, u64)> = rt
            .cache
            .iter()
            .filter(|(_, v)| newest.saturating_sub(v.last_used_frame.load(Ordering::Relaxed)) >= 2)
            .filter_map(|(&k, v)| (Arc::strong_count(v) == 1).then_some((k, v.bytes)))
            .collect();
        for (k, bytes) in keys {
            if let Some(old) = rt.cache.remove(&k) {
                rt.cached_bytes = rt.cached_bytes.saturating_sub(bytes);
                freed = freed.saturating_add(bytes);
                count(2, 1);
                dropped.push(old);
            }
        }
        CACHE_HELD[0].store(rt.cached_bytes, Ordering::Relaxed);
        CACHE_HELD[1].store(rt.cache.len() as u64, Ordering::Relaxed);
    }
    drop(dropped);
    if freed != 0 {
        device.gpu.trim_memory_blocks();
    }
    freed
}

impl Drop for Runtime {
    fn drop(&mut self) {
        let d = &self.gpu.device;
        unsafe {
            d.destroy_pipeline(self.decode_pipeline, None);
            d.destroy_pipeline(self.draws_pipeline, None);
            d.destroy_pipeline(self.copies_pipeline, None);
            d.destroy_pipeline(self.elements_pipeline, None);
            d.destroy_pipeline(self.expand_pipeline, None);
            d.destroy_pipeline(self.order_pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
        }
    }
}

impl Runtime {
    pub(super) fn new(gpu: &Arc<Gpu>) -> Result<Self> {
        let d = &gpu.device;
        let stage = vk::ShaderStageFlags::COMPUTE;
        let push = [vk::PushConstantRange::default().stage_flags(stage).size(64)];
        let layout = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
                None,
            )
        }
        .context("create mesh runtime pipeline layout")?;
        let make = |bytes: &[u8], entry: &std::ffi::CStr| -> Result<vk::Pipeline> {
            let words = ash::util::read_spv(&mut std::io::Cursor::new(bytes))?;
            let module = unsafe {
                d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
            }?;
            let ci = vk::ComputePipelineCreateInfo::default()
                .layout(layout)
                .stage(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(stage)
                        .module(module)
                        .name(entry),
                );
            let key = crate::pipeline_journal::compute_key(&words, entry);
            let created = unsafe {
                crate::pipeline_journal::compute(d, vk::PipelineCache::null(), key, "mesh utility", &ci)
            };
            unsafe { d.destroy_shader_module(module, None) };
            unsafe { crate::pipeline_journal::pipeline_result(d, created?) }
                .context("create mesh utility pipeline")
        };
        let mut made = Vec::new();
        let ready = (|| -> Result<Arc<Buffer>> {
            for (code, entry) in [
                (DECODE_SPV, c"decode"),
                (DRAWS_SPV, c"draws"),
                (copies::COPIES_SPV, c"copies"),
                (copies::ELEMENTS_SPV, c"elements"),
                (EXPAND_SPV, c"expand"),
            ] {
                made.push(make(code, entry)?);
            }
            Ok(Arc::new(Buffer::with_usage(
                gpu,
                SCRATCH_BYTES,
                Placement::Local,
                vk::BufferUsageFlags::INDIRECT_BUFFER,
            )?))
        })();
        let scratch = match ready {
            Ok(scratch) => scratch,
            Err(error) => {
                unsafe {
                    for pipeline in made {
                        d.destroy_pipeline(pipeline, None);
                    }
                    d.destroy_pipeline_layout(layout, None);
                }
                return Err(error);
            }
        };
        // Meshes are drawn without it too, in the title's order.
        let (code, entry) = order::program(gpu.subgroup_size);
        let order_pipeline = make(code, entry).unwrap_or_else(|error| {
            eprintln!("oldwolf mesh order | no program, the title's order stays: {error:#}");
            vk::Pipeline::null()
        });
        Ok(Self {
            gpu: gpu.clone(),
            layout,
            decode_pipeline: made[0],
            draws_pipeline: made[1],
            copies_pipeline: made[2],
            elements_pipeline: made[3],
            expand_pipeline: made[4],
            order_pipeline,
            scratch,
            cache: FastMap::default(),
            cached_bytes: 0,
            looked: None,
            gone: Vec::new(),
            replay: None,
        })
    }

    fn get_or_create_topology(
        &mut self,
        source: &Arc<Buffer>,
        offset: u64,
        size: u64,
        guest_addr: Option<u64>,
        frame: u64,
    ) -> Result<Arc<TopologyCache>> {
        let declared = declared_meshlets(source, offset, size);
        self.topology_at(source.address + offset, size, declared, guest_addr, frame)
    }

    /// The same, for who has read the meshlet count.
    fn topology_at(
        &mut self,
        addr: u64,
        size: u64,
        declared: Option<u32>,
        guest_addr: Option<u64>,
        frame: u64,
    ) -> Result<Arc<TopologyCache>> {
        ensure!(size >= 28 && size <= u64::from(u32::MAX), "invalid mesh topology size {size}");
        ensure!(addr.is_multiple_of(4), "unaligned mesh topology address");
        let max_by_size = ((size - 12) / 16).min(0x1_ffff) as u32;
        let key = (addr, size, 0);
        if let Some(existing) = self.cache.get(&key) {
            let fits = declared.is_none_or(|n| n <= existing.meshlets);
            if fits {
                existing.last_used_frame.store(frame, Ordering::Relaxed);
                return Ok(existing.clone());
            }
            if let Some(old) = self.cache.remove(&key) {
                self.cached_bytes = self.cached_bytes.saturating_sub(old.bytes);
            }
        }
        let meshlets = match declared {
            Some(0) => anyhow::bail!("empty mesh topology"),
            Some(n) => {
                ensure!(
                    u64::from(n) * 16 + 12 <= size,
                    "mesh topology header count {n} exceeds buffer size {size}"
                );
                n
            }
            None => max_by_size.min(MAX_DEVICE_LOCAL_MESHLETS),
        };
        let meshlets = super::indirect_guard::clamp_topology_meshlets(meshlets, "mesh-topology");
        ensure!(meshlets > 0, "zero meshlets");
        let started = Instant::now();
        let publication = guest_addr.and_then(|ga| crate::guest::watch_publication(ga, size).ok());
        self.reclaim_for_allocation_pressure(frame);
        let entry = match TopologyCache::new(
            &self.gpu,
            meshlets,
            size as u32,
            publication.clone(),
            frame,
        ) {
            Ok(entry) => Arc::new(entry),
            Err(error)
                if crate::image_memory::small_buffer_pool_on()
                    && crate::copy_backing::allocation_error(&error)
                    && self.evict_idle_now(frame) > 0 =>
            {
                Arc::new(TopologyCache::new(
                    &self.gpu,
                    meshlets,
                    size as u32,
                    publication,
                    frame,
                )?)
            }
            Err(error) => return Err(error),
        };
        self.keep(key, &entry, started, frame);
        Ok(entry)
    }

    /// Puts a mesh into the cache that was begun at `started`.
    fn keep(&mut self, key: CacheKey, entry: &Arc<TopologyCache>, started: Instant, frame: u64) {
        self.cached_bytes += entry.bytes;
        self.cache.insert(key, entry.clone());
        count(0, 1);
        count(1, started.elapsed().as_nanos() as u64);
        self.evict_if_needed(frame);
        CACHE_HELD[0].store(self.cached_bytes, Ordering::Relaxed);
        CACHE_HELD[1].store(self.cache.len() as u64, Ordering::Relaxed);
    }

    /// The mesh's commands for draws of up to `groups` groups that wrap around
    /// its meshlets, or that hold `1 << shift` copies of its only one.
    fn get_or_create_table(
        &mut self,
        topology: &TopologyCache,
        address: u64,
        shift: u8,
        groups: u32,
        guest_addr: Option<u64>,
        frame: u64,
    ) -> Result<Arc<TopologyCache>> {
        let size = u64::from(topology.source_size);
        let key = (address, size, 1 + shift);
        if let Some(existing) = self.cache.get(&key) {
            if existing.commands >= groups && existing.meshlets == topology.meshlets {
                existing.last_used_frame.store(frame, Ordering::Relaxed);
                return Ok(existing.clone());
            }
            if let Some(old) = self.cache.remove(&key) {
                self.cached_bytes = self.cached_bytes.saturating_sub(old.bytes);
            }
        }
        let started = Instant::now();
        let publication = guest_addr.and_then(|ga| crate::guest::watch_publication(ga, size).ok());
        let commands = copies::table_size(groups);
        self.reclaim_for_allocation_pressure(frame);
        let entry = match TopologyCache::table(
            &self.gpu, topology.meshlets, shift, commands, topology.source_size, publication.clone(), frame,
        ) {
            Ok(entry) => Arc::new(entry),
            Err(error)
                if crate::image_memory::small_buffer_pool_on()
                    && crate::copy_backing::allocation_error(&error)
                    && self.evict_idle_now(frame) > 0 =>
            {
                Arc::new(TopologyCache::table(
                    &self.gpu, topology.meshlets, shift, commands, topology.source_size, publication, frame,
                )?)
            }
            Err(error) => return Err(error),
        };
        self.keep(key, &entry, started, frame);
        Ok(entry)
    }

    /// Proactively evicts idle mesh topologies when `vkAllocateMemory` count
    /// approaches the device limit, preventing freezes near 4096 allocations.
    fn reclaim_for_allocation_pressure(&mut self, frame: u64) {
        if !crate::image_memory::small_buffer_pool_on() {
            return;
        }
        let limit = u64::from(self.gpu.properties.limits.max_memory_allocation_count);
        if self.gpu.allocation_count() >= crate::gpu::allocation_high_water(limit) {
            let _ = self.evict_idle_now(frame);
        }
    }

    fn evict_idle_now(&mut self, frame: u64) -> usize {
        let mut dropped = std::mem::take(&mut self.gone);
        let keys: Vec<(CacheKey, u64)> = self
            .cache
            .iter()
            .filter_map(|(&k, v)| {
                let last = v.last_used_frame.load(Ordering::Relaxed);
                (frame.saturating_sub(last) >= 2 && Arc::strong_count(v) == 1)
                    .then_some((k, v.bytes))
            })
            .collect();
        for (k, bytes) in keys {
            if let Some(old) = self.cache.remove(&k) {
                self.cached_bytes = self.cached_bytes.saturating_sub(bytes);
                count(2, 1);
                dropped.push(old);
            }
        }
        let evicted = dropped.len();
        CACHE_HELD[0].store(self.cached_bytes, Ordering::Relaxed);
        CACHE_HELD[1].store(self.cache.len() as u64, Ordering::Relaxed);
        drop(dropped);
        if evicted > 0 {
            self.gpu.trim_memory_blocks();
        }
        evicted
    }

    fn evict_if_needed(&mut self, frame: u64) {
        let limits = CacheLimits::of(crate::live::int(crate::live::Id::MeshCacheMib));
        if !limits.look(self.cached_bytes, frame, self.looked) {
            return;
        }
        let started = Instant::now();
        self.looked = Some(frame);
        let mut entries: Vec<(CacheKey, u64, u64)> = self
            .cache
            .iter()
            .filter_map(|(&k, v)| {
                let last = v.last_used_frame.load(Ordering::Relaxed);
                (frame.saturating_sub(last) >= 2 && Arc::strong_count(v) == 1)
                    .then_some((k, last, v.bytes))
            })
            .collect();
        entries.sort_unstable_by_key(|&(_, last, _)| last);
        for (k, _, bytes) in entries {
            if self.cached_bytes <= limits.keep {
                break;
            }
            if let Some(old) = self.cache.remove(&k) {
                self.cached_bytes = self.cached_bytes.saturating_sub(bytes);
                count(2, 1);
                if limits.once {
                    self.gone.push(old);
                }
            }
        }
        count(3, 1);
        count(4, started.elapsed().as_nanos() as u64);
    }
}

/// The mesh's own meshlet count, where the CPU can read it.
fn declared_meshlets(source: &Buffer, offset: u64, size: u64) -> Option<u32> {
    let base = source.coherent_address().filter(|_| size >= 28)?;
    let off = usize::try_from(offset).ok()?;
    // SAFETY: `[offset, offset + size)` is within the coherent buffer and `size >= 28`.
    let word0 = unsafe { base.byte_add(off).cast::<u32>().as_ptr().read_unaligned() };
    Some(word0 & 0x1_ffff)
}

/// Retains GPU buffers used by mesh draws until the submission fence completes.
#[derive(Default)]
pub(super) struct Keep {
    _topology: Option<Arc<TopologyCache>>,
    _table: Option<Arc<TopologyCache>>,
    _record: Option<Arc<Buffer>>,
    _source: Option<Arc<Buffer>>,
    _list: Option<Arc<Buffer>>,
    _args: Option<Arc<Buffer>>,
    _scratch: Option<Arc<Buffer>>,
    /// Those of a whole pass ([`PassPrep::into_keeps`]).
    _meshes: Vec<MeshMemory>,
    capture: Option<replay::capture::Pending>,
    stats: Option<stats::PendingChunk>,
    input_capture: Option<InputCapture>,
}

enum InputCapture {
    Replay(harness::PendingInputCapture),
    Indexed(Box<super::graphics::native::tiny_capture::Pending>),
    Town(Box<super::graphics::native::town_probe::Probe>),
}

/// What one draw reads.
struct MeshMemory {
    _topology: Arc<TopologyCache>,
    _table: Option<Arc<TopologyCache>>,
    _source: Arc<Buffer>,
    /// Its list, its copy record and its arguments.
    _others: [Option<Arc<Buffer>>; 3],
}

impl Keep {
    pub(super) fn indirect(inputs: super::indirect::Inputs, staging: Arc<Buffer>) -> Self {
        Self {
            _source: Some(inputs.arguments.backing),
            _list: inputs.count.map(|count| count.backing),
            _scratch: Some(staging),
            ..Self::default()
        }
    }

    pub(super) fn capture(snapshot: replay::capture::Pending) -> Self {
        Self { capture: Some(snapshot), ..Self::default() }
    }

    pub(super) fn stats(pending: stats::PendingChunk) -> Self {
        Self { stats: Some(pending), ..Self::default() }
    }

    pub(super) fn input_capture(pending: harness::PendingInputCapture) -> Self {
        Self { input_capture: Some(InputCapture::Replay(pending)), ..Self::default() }
    }
    pub(super) fn tiny(pending: Box<super::graphics::native::tiny_capture::Pending>) -> Self {
        Self { input_capture: Some(InputCapture::Indexed(pending)), ..Self::default() }
    }
    pub(super) fn town(probe: Box<super::graphics::native::town_probe::Probe>) -> Self {
        Self { input_capture: Some(InputCapture::Town(probe)), ..Self::default() }
    }
    pub(super) fn complete(&self) {
        self.finish(true);
    }

    pub(super) fn finish(&self, gpu_done: bool) {
        if let Some(snapshot) = &self.capture {
            snapshot.complete();
        }
        if let Some(stats) = &self.stats {
            stats.complete();
        }
        match &self.input_capture {
            Some(InputCapture::Replay(input)) => input.complete(),
            Some(InputCapture::Indexed(input)) => input.complete(gpu_done),
            Some(InputCapture::Town(probe)) => probe.complete(gpu_done),
            None => {}
        }
    }
}

#[derive(Clone)]
pub(in crate::direct) enum MeshLaunch {
    Direct { groups: u32 },
    Indirect { arguments: Ref<Resource>, offset: u64 },
    Batched { batch: Arc<super::indirect::Batch>, index: u32 },
}

impl MeshLaunch {
    pub(super) fn arguments(&self, staged: Option<&(Arc<Buffer>, u64)>) -> Result<(Arc<Buffer>, u64)> {
        match self {
            Self::Indirect { arguments, offset } => {
                if let Some(view) = staged {
                    return Ok(view.clone());
                }
                let view = arguments.buffer_slice_for(*offset, 12, "mesh indirect arguments")?;
                Ok((view.backing, view.offset))
            }
            Self::Batched { .. } => staged.cloned().context("missing staged mesh arguments"),
            Self::Direct { .. } => anyhow::bail!("direct mesh launch has no argument buffer"),
        }
    }
}

#[derive(Clone)]
pub(in crate::direct) struct MeshListBinding {
    pub(super) handle: u64,
    pub(super) descriptor: MeshView,
    pub(super) base_elem: u32,
    pub(super) entry_mask: u32,
}

pub(in crate::direct) struct MeshDraw {
    pub(super) topology_handle: u64,
    pub(super) topology: MeshView,
    pub(super) list: Option<MeshListBinding>,
    pub(super) direct_mod: bool,
    pub(super) copies: Option<copies::CopiesDraw>,
    pub(super) launch: MeshLaunch,
    /// Which of two triangles comes first shows in the picture.
    pub(super) in_order: bool,
}

impl MeshDraw {
    pub(in crate::direct) fn with_launch(&self, launch: MeshLaunch) -> Self {
        Self {
            topology_handle: self.topology_handle,
            topology: self.topology.clone(),
            list: self.list.clone(),
            direct_mod: self.direct_mod,
            copies: self.copies.clone(),
            launch,
            in_order: self.in_order,
        }
    }

    fn record(&self) -> Option<&copies::Record> {
        self.copies.as_ref()?.record.as_ref()
    }

    pub(in crate::direct) fn record_handle(&self) -> Option<u64> {
        self.record().map(|record| record.handle)
    }

    /// The bytes the GPU takes the list's first entry from.
    pub(in crate::direct) fn record_range(&self) -> Option<std::ops::Range<u64>> {
        let record = self.record()?;
        let start = record.descriptor.guest_address()? + record.offset;
        Some(start..start + 4)
    }

    pub(super) fn validate(
        &self, device: &Device, views: &Tables, shader: &str,
        pass: &mut super::binding_validate::ValidationPass,
    ) -> bool {
        use super::binding_validate as validation;
        let mut valid = true;
        for (slot, handle) in std::iter::once(("topology", self.topology_handle))
            .chain(self.list.iter().map(|list| ("meshlet list", list.handle)))
            .chain(self.record().map(|record| ("copy record", record.handle)))
        {
            let sync = views.check_slot(device, handle, shader, || slot.to_owned(),
                Some(super::root::Class::Srv), false, pass);
            let buffer = match views.inspect_slot(handle) {
                Some(Slot::Null) => true,
                Some(Slot::Buffer(d)) => !d.is_writable(),
                _ => false,
            };
            if !buffer {
                validation::log_mismatch("mesh_buffer", "missing_mesh_buffer", shader, slot,
                    "readonly buffer descriptor", &format!("descriptor={handle:#x}"), "skip-command");
            }
            valid &= sync && buffer;
        }
        valid
    }
}

pub(super) struct PreparedMesh<'a> {
    topology: Arc<TopologyCache>,
    source: (Arc<Buffer>, u64, u64),
    guest: Option<u64>,
    list: Option<(Arc<Buffer>, u64, u64, u32, u32)>,
    direct_mod: bool,
    /// Commands per group, where the draw does not use the meshlets' own.
    table: Option<Arc<TopologyCache>>,
    /// The commands made for this draw follow a list of elements, whose
    /// first entry a record may give.
    elements: bool,
    record: Option<(Arc<Buffer>, u64)>,
    args: Option<(Arc<Buffer>, u64)>,
    direct_groups: u32,
    pub(super) max_groups: u32,
    pub(super) scratch_offset: u64,
    label: Cow<'a, str>,
    guard_count_cap: u32,
    guard_count_offset: Option<u64>,
    /// OLDWOLF_DRAW_MARKERS: slot of this draw's copied guest args + guarded count.
    pub(super) count_slot: Option<u32>,
}

impl PreparedMesh<'_> {
    pub(super) fn is_indirect(&self) -> bool {
        self.args.is_some()
    }

    pub(super) fn octa_args(&self) -> Option<(&Arc<Buffer>, u64, Option<u64>)> {
        let (buf, off) = self.args.as_ref()?;
        Some((buf, *off, self.guard_count_offset))
    }

    fn indices(&self) -> vk::Buffer {
        // A table of copies has indices of its own.
        match &self.table {
            Some(table) if table.shift != Some(0) => table.indices.handle,
            _ => self.topology.indices.handle,
        }
    }

    /// The commands the draw reads, one per group: buffer, offset, how many.
    pub(in crate::direct) fn tiny_source(&self, scratch: vk::Buffer, guard: vk::Buffer)
        -> (vk::Buffer, u64, u32, Option<(vk::Buffer, u64)>, &Buffer) {
        let (commands, offset, limit) = self.source(scratch);
        let (cap, count) = match (&self.args, self.guard_count_offset) {
            (None, _) => (self.direct_groups.min(limit), None),
            (Some(_), Some(at)) if guard != vk::Buffer::null() => (self.guard_count_cap, Some((guard, at))),
            (Some((buf, at)), _) => (limit, Some((buf.handle, *at))),
        };
        let indices = match &self.table {
            Some(t) if t.shift != Some(0) => &t.indices,
            _ => &self.topology.indices,
        };
        (commands, offset, cap, count, indices)
    }

    fn source(&self, scratch: vk::Buffer) -> (vk::Buffer, u64, u32) {
        if self.max_groups > 0 {
            return (scratch, self.scratch_offset, self.max_groups);
        }
        let kept = self.table.as_ref().unwrap_or(&self.topology);
        (kept.direct_draws.handle, 0, kept.commands)
    }

    /// What fills `kept`, the mesh's own cache or its table: whether by the
    /// copies pipeline, the push constants and the workgroups.
    fn decode_job(&self, kept: &TopologyCache) -> (bool, PushBytes, u32) {
        let addresses = [
            self.source.0.address + self.source.1,
            kept.indices.address,
            kept.counts.address,
            kept.direct_draws.address,
        ];
        match kept.shift {
            None => (false, push_bytes(&addresses, &[kept.source_size, kept.meshlets]), kept.meshlets.div_ceil(2)),
            Some(shift) => (
                true,
                push_bytes(&addresses, &[kept.source_size, kept.commands, u32::from(shift), kept.meshlets]),
                kept.commands.div_ceil(32),
            ),
        }
    }

    /// What builds the draw's own commands at `out`, for the group count at
    /// `args`: whether by the elements pipeline, and the push constants.
    fn draws_job(&self, out: u64, args: u64) -> Option<(bool, PushBytes)> {
        let (list, mask, limit) = match &self.list {
            Some((buffer, offset, _, limit, mask)) => (buffer.address + *offset, *mask, *limit),
            None if self.direct_mod => (0, u32::MAX, self.max_groups),
            None => return None,
        };
        let addresses = [self.topology.counts.address, list, out, args];
        let meshlets = self.topology.meshlets;
        if !self.elements {
            return Some((false, push_bytes(&addresses, &[self.max_groups, meshlets, mask, limit])));
        }
        let mesh = self.source.0.address + self.source.1;
        let record = self.record.as_ref().map_or(0, |(buffer, offset)| buffer.address + *offset);
        let mut push = push_bytes(&addresses, &[]);
        push.add(&push_bytes(&[mesh, record], &[self.max_groups, meshlets, limit, 0]));
        Some((true, push))
    }

    pub(super) fn scratch_bytes(&self) -> u64 {
        u64::from(self.max_groups) * 20
    }

    /// Launch shape for OLDWOLF_DRAW_MARKERS labels.
    pub(super) fn describe(&self) -> String {
        format!(
            "meshlets={} table={} elements={} list={:?} direct_mod={} indirect={} direct_groups={} max_groups={} count_cap={} guarded={} cslot={}",
            self.topology.meshlets, self.table.as_ref().map_or(0, |t| t.commands), self.elements,
            self.list.as_ref().map(|l| l.3), self.direct_mod, self.args.is_some(),
            self.direct_groups, self.max_groups, self.guard_count_cap, self.guard_count_offset.is_some(),
            self.count_slot.map_or(-1, i64::from),
        )
    }

    pub(super) unsafe fn emit(
        &self,
        d: &ash::Device,
        cmd: vk::CommandBuffer,
        scratch: vk::Buffer,
        guard_staging: vk::Buffer,
    ) {
        let (commands, offset, limit) = self.source(scratch);
        unsafe {
            d.cmd_bind_index_buffer(cmd, self.indices(), 0, vk::IndexType::UINT8_EXT);
            match &self.args {
                None => {
                    let count = self.direct_groups.min(limit);
                    if count > 0 {
                        d.cmd_draw_indexed_indirect(cmd, commands, offset, count, 20);
                    }
                }
                Some((args_buf, args_off)) => {
                    let (count_buf, count_off, max_draws) =
                        match (guard_staging != vk::Buffer::null(), self.guard_count_offset) {
                            (true, Some(goff)) => (guard_staging, goff, self.guard_count_cap),
                            _ => (args_buf.handle, *args_off, limit),
                        };
                    if max_draws > 0 {
                        d.cmd_draw_indexed_indirect_count(
                            cmd, commands, offset, count_buf, count_off, max_draws, 20,
                        );
                    }
                }
            }
        }
    }
}

pub(super) struct PassPrep<'a> {
    pub(super) layout: vk::PipelineLayout,
    pub(super) decode_pipeline: vk::Pipeline,
    pub(super) draws_pipeline: vk::Pipeline,
    copies_pipeline: vk::Pipeline,
    elements_pipeline: vk::Pipeline,
    expand_pipeline: vk::Pipeline,
    order_pipeline: vk::Pipeline,
    pub(super) scratch: Arc<Buffer>,
    pub(super) guard_staging: Option<Arc<Buffer>>,
    pub(super) items: Vec<Option<PreparedMesh<'a>>>,
    pub(super) skipped: Vec<bool>,
    pub(super) keeps: Vec<Keep>,
    pub(super) frame: u64,
    /// Earlier draws may still read the part of `scratch` the next chunk writes.
    pub(super) scratch_read: bool,
    /// Whether only `items` keep what the draws read.
    short: bool,
}

impl PassPrep<'_> {
    fn new(runtime: &Runtime, draws: usize, frame: u64, short: bool) -> Self {
        Self {
            layout: runtime.layout,
            decode_pipeline: runtime.decode_pipeline,
            draws_pipeline: runtime.draws_pipeline,
            copies_pipeline: runtime.copies_pipeline,
            elements_pipeline: runtime.elements_pipeline,
            expand_pipeline: runtime.expand_pipeline,
            order_pipeline: runtime.order_pipeline,
            scratch: runtime.scratch.clone(),
            guard_staging: None,
            items: Vec::with_capacity(draws),
            skipped: vec![false; draws],
            keeps: Vec::with_capacity(if short { 2 } else { draws + 1 }),
            frame,
            scratch_read: true,
            short,
        }
    }

    /// What has to live as long as the work of the pass, once it is recorded.
    pub(super) fn into_keeps(self) -> Vec<Keep> {
        let Self { mut keeps, items, scratch, short, .. } = self;
        if short {
            let meshes = items.into_iter().flatten().map(|item| MeshMemory {
                _topology: item.topology,
                _table: item.table,
                _source: item.source.0,
                _others: [item.list.map(|list| list.0), item.record.map(|record| record.0), item.args.map(|args| args.0)],
            });
            keeps.push(Keep { _meshes: meshes.collect(), _scratch: Some(scratch), ..Keep::default() });
        }
        keeps
    }
}

/// `f` with the runtime, which is made on first use.
fn with_runtime<R>(device: &Device, f: impl FnOnce(&mut Runtime) -> R) -> Result<R> {
    let mut guard = device.mesh.lock().unwrap_or_else(|e| e.into_inner());
    let runtime = match &mut *guard {
        Some(runtime) => runtime,
        slot @ None => slot.insert(Runtime::new(&device.gpu)?),
    };
    let made = f(runtime);
    let gone = std::mem::take(&mut runtime.gone);
    // Three buffers of each mesh go back to the driver. The other recorders
    // need not wait for that.
    drop(guard);
    drop(gone);
    Ok(made)
}

/// What the draws of a pass with arguments of their own take their group
/// counts from. Early, because an import may record an upload.
pub(super) fn own_arguments<'a>(
    device: &Device,
    launches: impl Iterator<Item = Option<&'a MeshLaunch>> + Clone,
) -> Result<Vec<Option<(Arc<Buffer>, u64)>>> {
    let short = with_spans(|spans| {
        let near = |launch: Option<&MeshLaunch>| -> Result<Option<(Arc<Buffer>, u64)>> {
            let Some(launch @ MeshLaunch::Indirect { arguments, offset }) = launch else { return Ok(None) };
            let inside = offset.checked_add(12).is_some_and(|end| end <= arguments.desc.width);
            let Some(base) = arguments.guest_address().filter(|_| inside) else {
                return launch.arguments(None).map(Some);
            };
            let (buffer, at) = spans.at(device, base + offset, 12, false, "mesh indirect arguments")?;
            Ok(Some((buffer.clone(), at)))
        };
        launches.clone().map(near).collect()
    });
    short.unwrap_or_else(|| {
        launches
            .map(|launch| match launch {
                Some(launch @ MeshLaunch::Indirect { .. }) => launch.arguments(None).map(Some),
                _ => Ok(None),
            })
            .collect()
    })
}

/// Resolve all mesh draws in a graphics pass against the device's topology
/// cache. The short way takes the arguments out of `staged`.
pub(super) fn prepare_pass<'a>(
    device: &Device,
    meshes: &[Option<(&MeshDraw, &'a str)>],
    staged: &mut [Option<(Arc<Buffer>, u64)>],
    frame: u64,
    copies: &mut crate::copy_backing::Batch,
    draw_indices: &[usize],
) -> Result<PassPrep<'a>> {
    let short = with_spans(|spans| prepare_pass_short(device, meshes, staged, frame, copies, draw_indices, spans));
    match short {
        Some(prep) => prep,
        None => with_runtime(device, |runtime| {
            prepare_pass_held(device, runtime, meshes, staged, frame, copies, draw_indices)
        }),
    }
}

fn note_skipped(error: &anyhow::Error) {
    static SUBMIT_SKIPPED: AtomicU64 = AtomicU64::new(0);
    if let Some(n) = sample(&SUBMIT_SKIPPED) {
        println!("oldwolf mesh draw skipped at submit | n={n} | {error:#}");
    }
}

fn group_cap() -> u32 {
    if super::indirect_guard::enabled() { super::indirect_guard::max_mesh_groups() } else { u32::MAX }
}

/// Shaders of whose lists the card found more entries than were guessed, and
/// how many to make room for (`MESH_LISTS_GROW`). Seldom more than a few.
static LONG_LISTS: std::sync::RwLock<Vec<(String, u32)>> = std::sync::RwLock::new(Vec::new());
static ANY_LONG_LIST: AtomicBool = AtomicBool::new(false);

/// The card cut the draw of a list short: `groups` were asked for.
pub(super) fn list_was_cut(label: &str, groups: u32) {
    let room = groups.clamp(1, MAX_INDIRECT_LIST_GROUPS).next_power_of_two();
    let mut lists = LONG_LISTS.write().unwrap_or_else(|p| p.into_inner());
    match lists.iter().position(|(known, _)| known == label) {
        Some(at) => lists[at].1 = lists[at].1.max(room),
        None if lists.len() < 64 => lists.push((label.to_owned(), room)),
        None => return,
    }
    ANY_LONG_LIST.store(true, Ordering::Release);
}

fn list_room(label: &str) -> u32 {
    if !ANY_LONG_LIST.load(Ordering::Acquire) || !crate::live::on(crate::live::Id::MeshListsGrow) {
        return 0;
    }
    let lists = LONG_LISTS.read().unwrap_or_else(|p| p.into_inner());
    lists.iter().find(|(known, _)| known == label).map_or(0, |known| known.1)
}

/// What decides how many commands a draw needs of its own.
struct Need {
    /// Kept commands do.
    kept: bool,
    elements: bool,
    direct_mod: bool,
    /// Entries its list has room for.
    list: Option<u32>,
    indirect: bool,
    direct_groups: u32,
    meshlets: u32,
    /// Those the draw may have at most, whoever makes them.
    cap: u32,
    /// What its list is known to need, where the card says how long it is.
    known: u32,
}

impl Need {
    fn commands(&self) -> u32 {
        let Self { direct_groups, meshlets, cap, .. } = *self;
        let guess = || meshlets.saturating_mul(16).clamp(MIN_INDIRECT_LIST_GROUPS, MAX_INDIRECT_LIST_GROUPS).max(self.known);
        match (self.list, self.indirect, self.direct_mod) {
            _ if self.kept => 0,
            (None, false, _) if self.elements => direct_groups.min(MAX_INDIRECT_LIST_GROUPS).min(cap),
            (None, _, false) => 0,
            (None, false, true) if direct_groups <= meshlets => 0,
            (None, false, true) => direct_groups.min(MAX_INDIRECT_LIST_GROUPS).min(cap),
            (None, true, true) => guess().min(cap),
            (Some(limit), false, _) => direct_groups.min(limit).min(MAX_INDIRECT_LIST_GROUPS).min(cap),
            (Some(limit), true, _) => limit.min(guess()).min(cap),
        }
    }
}

/// The meshes a recorder has met. All recorders share the runtime, and it is
/// asked only for one that is not known here or has more meshlets now.
#[derive(Default)]
struct Topologies {
    met: FastMap<CacheKey, Weak<TopologyCache>>,
    sweep_at: usize,
}

thread_local! {
    static TOPOLOGIES: std::cell::RefCell<Topologies> = std::cell::RefCell::default();
}

impl Topologies {
    fn find(
        &mut self,
        key: CacheKey,
        frame: u64,
        fits: impl Fn(&TopologyCache) -> bool,
        ask: impl FnOnce() -> Result<Arc<TopologyCache>>,
    ) -> Result<Arc<TopologyCache>> {
        if let Some(met) = self.met.get(&key).and_then(Weak::upgrade).filter(|met| fits(met)) {
            if met.last_used_frame.load(Ordering::Relaxed) != frame {
                met.last_used_frame.store(frame, Ordering::Relaxed);
            }
            return Ok(met);
        }
        let found = ask()?;
        if self.met.len() >= self.sweep_at.max(4096) {
            self.met.retain(|_, met| met.strong_count() > 0);
            self.sweep_at = 2 * self.met.len();
        }
        self.met.insert(key, Arc::downgrade(&found));
        Ok(found)
    }
}

/// [`prepare_pass`] of a recorder that knows most meshes itself
/// (`MESH_PREP_SHORT`). It finds the memory of views and arguments in the
/// spans of its segment and holds the runtime only for what it has not met.
/// The draws themselves keep what they read ([`PassPrep::into_keeps`]).
fn prepare_pass_short<'a>(
    device: &Device,
    meshes: &[Option<(&MeshDraw, &'a str)>],
    staged: &mut [Option<(Arc<Buffer>, u64)>],
    frame: u64,
    copies: &mut crate::copy_backing::Batch,
    draw_indices: &[usize],
    spans: &mut Spans,
) -> Result<PassPrep<'a>> {
    let mut prep = with_runtime(device, |runtime| PassPrep::new(runtime, meshes.len(), frame, true))?;
    let cap = group_cap();
    let mut view = |of: &MeshView| -> Result<(Arc<Buffer>, u64, u64, u32)> {
        let super::bindless::Source { buffer, offset, size, stride, .. } = of.source(device, spans)?;
        ensure!(!buffer.is_dead(), "the memory of a mesh view is gone");
        Ok((buffer.clone(), offset, size, stride))
    };
    TOPOLOGIES.with(|topologies| {
        let topologies = &mut *topologies.borrow_mut();
        for (idx, mesh) in meshes.iter().enumerate() {
            copies.set_command(draw_indices.get(idx).copied());
            let Some((draw, label)) = *mesh else {
                prep.items.push(None);
                continue;
            };
            let resolved = (|| -> Result<PreparedMesh<'a>> {
                let (buffer, offset, size, _) = view(&draw.topology)?;
                copies.use_buffer(buffer.copy_id, offset, size, false);
                let guest = draw.topology.guest_address();
                let address = buffer.address + offset;
                let declared = declared_meshlets(&buffer, offset, size);
                let topology = topologies.find(
                    (address, size, 0),
                    frame,
                    |met| declared.is_none_or(|n| n <= met.meshlets),
                    || with_runtime(device, |runtime| runtime.topology_at(address, size, declared, guest, frame))?,
                )?;
                if draw.in_order {
                    topology.order.keep();
                }
                let list = match &draw.list {
                    None => None,
                    Some(binding) => {
                        let (buffer, offset, size, stride) = view(&binding.descriptor)?;
                        copies.use_buffer(buffer.copy_id, offset, size, false);
                        ensure!(stride == 0 || stride == 4, "mesh list buffer element size {stride}");
                        let skip = u64::from(binding.base_elem) * 4;
                        let rest = size.saturating_sub(skip);
                        let limit = (rest / 4).min(u64::from(u32::MAX)) as u32;
                        Some((buffer, offset + skip, rest, limit, binding.entry_mask))
                    }
                };
                let (args, direct_groups) = match &draw.launch {
                    MeshLaunch::Direct { groups } => {
                        (None, super::indirect_guard::clamp_direct_mesh_groups(*groups, label))
                    }
                    MeshLaunch::Indirect { .. } | MeshLaunch::Batched { .. } => {
                        let args = match staged[idx].take() {
                            Some(args) => args,
                            None => draw.launch.arguments(None)?,
                        };
                        copies.use_buffer(args.0.copy_id, args.1, 12, false);
                        (Some(args), 0)
                    }
                };
                let shift = draw.copies.as_ref().map_or(0, |c| c.shift);
                let mut table = None;
                let mut kept = false;
                if draw.copies.is_some() || draw.direct_mod && copies::tables() {
                    let groups = args.is_none().then_some(direct_groups);
                    let unlisted = draw.copies.as_ref().and_then(|c| c.unlisted.as_deref());
                    let plan = copies::plan(shift, list.is_some() || unlisted.is_some(), declared, groups)?;
                    if draw.copies.is_some() {
                        copies::note(plan, shift, label, declared, groups);
                    }
                    match plan {
                        copies::Plan::Meshlets => kept = true,
                        copies::Plan::Table { groups } => {
                            kept = true;
                            let ask = |runtime: &mut Runtime| {
                                runtime.get_or_create_table(&topology, address, shift, groups, guest, frame)
                            };
                            table = Some(topologies.find(
                                (address, u64::from(topology.source_size), 1 + shift),
                                frame,
                                |met| met.commands >= groups && met.meshlets == topology.meshlets,
                                || with_runtime(device, ask)?,
                            )?);
                        }
                        copies::Plan::PerDraw => {
                            if let Some(why) = unlisted {
                                anyhow::bail!("copies of a list out of reach: {why}");
                            }
                        }
                    }
                }
                if draw.in_order && let Some(table) = &table {
                    table.order.keep();
                }
                let elements = draw.copies.is_some() && !kept;
                let record = match draw.record().filter(|_| elements) {
                    Some(record) => {
                        let (buffer, offset, size, _) = view(&record.descriptor)?;
                        ensure!(record.offset + 4 <= size, "copy record outside its buffer");
                        copies.use_buffer(buffer.copy_id, offset + record.offset, 4, false);
                        Some((buffer, offset + record.offset))
                    }
                    None => None,
                };
                let need = Need {
                    kept,
                    elements,
                    direct_mod: draw.direct_mod,
                    list: list.as_ref().map(|list| list.3),
                    indirect: args.is_some(),
                    direct_groups,
                    meshlets: topology.meshlets,
                    cap,
                    known: if list.is_some() && args.is_some() { list_room(label) } else { 0 },
                };
                let max_groups = need.commands();
                let kept_commands = table.as_ref().map_or(topology.meshlets, |table| table.commands);
                Ok(PreparedMesh {
                    topology,
                    source: (buffer, offset, size),
                    guest,
                    list,
                    direct_mod: draw.direct_mod,
                    table,
                    elements,
                    record,
                    args,
                    direct_groups,
                    max_groups,
                    scratch_offset: 0,
                    label: Cow::Borrowed(label),
                    guard_count_cap: if max_groups > 0 { max_groups } else { kept_commands.min(cap) },
                    guard_count_offset: None,
                    count_slot: None,
                })
            })();
            prep.items.push(match resolved {
                Ok(item) => Some(item),
                Err(error) => {
                    note_skipped(&error);
                    prep.skipped[idx] = true;
                    None
                }
            });
        }
    });
    Ok(prep)
}

/// [`prepare_pass`] with the runtime held for the whole pass.
fn prepare_pass_held<'a>(
    device: &Device,
    runtime: &mut Runtime,
    meshes: &[Option<(&MeshDraw, &'a str)>],
    staged: &[Option<(Arc<Buffer>, u64)>],
    frame: u64,
    copies: &mut crate::copy_backing::Batch,
    draw_indices: &[usize],
) -> PassPrep<'a> {
    let mut prep = PassPrep::new(runtime, meshes.len(), frame, false);
    let global_cap = group_cap();
    for (idx, mesh) in meshes.iter().enumerate() {
        copies.set_command(draw_indices.get(idx).copied());
        let Some((draw, label)) = mesh else {
            prep.items.push(None);
            continue;
        };
        let resolved = (|| -> Result<(PreparedMesh<'a>, Keep)> {
            let views = super::binding_validate::refresh_buffer_records()
                .then(|| device.views.lock().unwrap_or_else(|e| e.into_inner()));
            let resolve = |handle, original: &MeshView| -> Result<Arc<BufferDescriptor>> {
                if let Some(views) = &views {
                    let now = match views.shader_slot(handle) {
                        Some(Slot::Buffer(buffer)) => MeshView::Object(buffer.clone()),
                        Some(Slot::Plain { address, size, stride }) => MeshView::Plain { address, size, stride },
                        _ => anyhow::bail!("mesh input at {handle:#x} no longer names a buffer"),
                    };
                    now.object(device)
                } else {
                    original.object(device)
                }
            };
            let topology = resolve(draw.topology_handle, &draw.topology)?;
            let (src_buf, src_off, src_size, _, _, _) = topology.record_source()?;
            copies.use_buffer(src_buf.copy_id, src_off, src_size, false);
            let topo = runtime.get_or_create_topology(
                &src_buf,
                src_off,
                src_size,
                topology.guest_address(),
                frame,
            )?;
            if draw.in_order {
                topo.order.keep();
            }
            let list = match &draw.list {
                None => None,
                Some(binding) => {
                    let (lbuf, loff, lsize, elem, _, _) = resolve(binding.handle, &binding.descriptor)?.record_source()?;
                    copies.use_buffer(lbuf.copy_id, loff, lsize, false);
                    ensure!(
                        elem == 0 || elem == 4,
                        "mesh list buffer element size {elem}"
                    );
                    let byte_skip = u64::from(binding.base_elem) * 4;
                    if super::binding_validate::validate_bindings() && byte_skip >= lsize {
                        super::binding_validate::log_mismatch(
                            "mesh_list", "offset_outside_resource", label, "meshlet list",
                            "offset inside live meshlet list", &format!("descriptor={:#x} offset={byte_skip:#x} bytes={lsize:#x}", binding.handle),
                            "skip-command",
                        );
                        if super::binding_validate::skip_invalid_bindings() {
                            anyhow::bail!("meshlet list offset outside descriptor");
                        }
                    }
                    let rem = lsize.saturating_sub(byte_skip);
                    let limit = (rem / 4).min(u64::from(u32::MAX)) as u32;
                    Some((lbuf, loff + byte_skip, rem, limit, binding.entry_mask))
                }
            };
            let (args, direct_groups) = match &draw.launch {
                MeshLaunch::Direct { groups } => (
                    None,
                    super::indirect_guard::clamp_direct_mesh_groups(*groups, label),
                ),
                MeshLaunch::Indirect { .. } | MeshLaunch::Batched { .. } => {
                    let args = draw.launch.arguments(staged[idx].as_ref())?;
                    copies.use_buffer(args.0.copy_id, args.1, 12, false);
                    (Some(args), 0)
                }
            };
            // Kept commands where the mesh alone decides them.
            let shift = draw.copies.as_ref().map_or(0, |c| c.shift);
            let mut table = None;
            let mut kept = false;
            if draw.copies.is_some() || draw.direct_mod && copies::tables() {
                let declared = declared_meshlets(&src_buf, src_off, src_size);
                let groups = args.is_none().then_some(direct_groups);
                let unlisted = draw.copies.as_ref().and_then(|c| c.unlisted.as_deref());
                let plan = copies::plan(shift, list.is_some() || unlisted.is_some(), declared, groups)?;
                if draw.copies.is_some() {
                    copies::note(plan, shift, label, declared, groups);
                }
                match plan {
                    copies::Plan::Meshlets => kept = true,
                    copies::Plan::Table { groups } => {
                        kept = true;
                        table = Some(runtime.get_or_create_table(
                            &topo, src_buf.address + src_off, shift, groups, topology.guest_address(), frame,
                        )?);
                    }
                    copies::Plan::PerDraw => {
                        if let Some(why) = unlisted {
                            anyhow::bail!("copies of a list out of reach: {why}");
                        }
                    }
                }
            }
            if draw.in_order && let Some(table) = &table {
                table.order.keep();
            }
            let elements = draw.copies.is_some() && !kept;
            let record = match draw.record().filter(|_| elements) {
                Some(record) => {
                    let (buffer, offset, bytes, ..) = resolve(record.handle, &record.descriptor)?.record_source()?;
                    ensure!(record.offset + 4 <= bytes, "copy record outside its buffer");
                    copies.use_buffer(buffer.copy_id, offset + record.offset, 4, false);
                    Some((buffer, offset + record.offset))
                }
                None => None,
            };
            let need = Need {
                kept,
                elements,
                direct_mod: draw.direct_mod,
                list: list.as_ref().map(|list| list.3),
                indirect: args.is_some(),
                direct_groups,
                meshlets: topo.meshlets,
                cap: global_cap,
                known: if list.is_some() && args.is_some() { list_room(label) } else { 0 },
            };
            let max_groups = need.commands();
            let guard_count_cap = if max_groups > 0 {
                max_groups
            } else {
                table.as_ref().map_or(topo.meshlets, |t| t.commands).min(global_cap)
            };
            if super::indirect_guard::mesh_traced(label) {
                static PREPS: AtomicU64 = AtomicU64::new(0);
                if PREPS.fetch_add(1, Ordering::Relaxed) < 256 {
                    eprintln!(
                        "oldwolf mesh prep trace | frame={frame} {label} meshlets={} list_limit={:?} direct_mod={} direct_groups={direct_groups} indirect={} max_groups={max_groups} count_cap={guard_count_cap}",
                        topo.meshlets, list.as_ref().map(|l| l.3), draw.direct_mod, args.is_some(),
                    );
                }
            }
            let keep = Keep {
                _topology: Some(topo.clone()),
                _table: table.clone(),
                _record: record.as_ref().map(|r| r.0.clone()),
                _source: Some(src_buf.clone()),
                _list: list.as_ref().map(|l| l.0.clone()),
                _args: args.as_ref().map(|a| a.0.clone()),
                _scratch: (max_groups > 0).then(|| runtime.scratch.clone()),
                ..Keep::default()
            };
            let prepared = PreparedMesh {
                topology: topo,
                source: (src_buf, src_off, src_size),
                guest: topology.guest_address(),
                list,
                direct_mod: draw.direct_mod,
                table,
                elements,
                record,
                args,
                direct_groups,
                max_groups,
                scratch_offset: 0,
                label: Cow::Owned((*label).to_owned()),
                guard_count_cap,
                guard_count_offset: None,
                count_slot: None,
            };
            Ok((prepared, keep))
        })();
        match resolved {
            Ok((prepared, keep)) => {
                prep.keeps.push(keep);
                prep.items.push(Some(prepared));
            }
            Err(error) => {
                note_skipped(&error);
                prep.skipped[idx] = true;
                prep.items.push(None);
            }
        }
    }
    prep
}
/// Leaves the decodes of one draw to the submit thread, if this thread does
/// ([`defer_decodes`]). `now` gets those that cannot wait: the segment itself
/// writes the mesh.
fn defer(prep: &PassPrep<'_>, item: &PreparedMesh<'_>, mut now: impl FnMut(&Arc<TopologyCache>)) -> bool {
    DEFERRED.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some(deferred) = slot.as_mut() else {
            return false;
        };
        let written = item.guest.is_some_and(|at| deferred.writes_in(at, at + item.source.2));
        for topology in std::iter::once(&item.topology).chain(&item.table) {
            if written {
                now(topology);
            } else if deferred.seen.insert(Arc::as_ptr(topology) as usize) {
                let (by_group, push, groups) = item.decode_job(topology);
                deferred.jobs.push(DecodeJob {
                    topology: topology.clone(),
                    layout: prep.layout,
                    pipeline: if by_group { prep.copies_pipeline } else { prep.decode_pipeline },
                    push,
                    groups,
                    order: prep.order_pipeline,
                });
            }
        }
        true
    })
}

pub(super) use crate::gpu::SHADER_WRITES;

/// Record pre-render-pass `decode` (on cache misses), global indirect count
/// validation, and `draws` (for list-mode mesh draws) compute dispatches plus
/// Vulkan sync2 barriers for one chunk.
pub(super) unsafe fn record_chunk_prep(
    device: &Device,
    d: &ash::Device,
    cmd: vk::CommandBuffer,
    recording: &mut Recording<'_>,
    prep: &mut PassPrep<'_>,
    range: std::ops::Range<usize>,
) -> Result<()> {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let guard_on = super::indirect_guard::enabled();

    // 1. Collect decode misses, sync spans, and indirect count guard jobs.
    let mut to_decode: Vec<(usize, Arc<TopologyCache>)> = Vec::new();
    let mut seen_topo: FastSet<usize> = FastSet::default();
    let mut guard_indices: Vec<usize> = Vec::new();
    for idx in range.clone() {
        let Some(item) = prep.items[idx].as_ref() else {
            continue;
        };
        let deferred = defer(prep, item, |topology| {
            if seen_topo.insert(Arc::as_ptr(topology) as usize) {
                to_decode.push((idx, topology.clone()));
            }
        });
        for topology in std::iter::once(&item.topology).chain(&item.table).filter(|_| !deferred) {
            let ptr = Arc::as_ptr(topology) as usize;
            if topology.needs_decode() {
                if seen_topo.insert(ptr) {
                    stats::note_index_cache(false);
                    to_decode.push((idx, topology.clone()));
                }
            } else {
                stats::note_index_cache(true);
            }
        }
        if let Some((buffer, offset)) = &item.record {
            recording.graphics_read(
                BufferSpan::new(buffer, *offset, 4)?,
                S::COMPUTE_SHADER | S::VERTEX_SHADER,
                A::SHADER_STORAGE_READ,
            );
        }
        // Vertex shader reads the topology buffer via BDA as well.
        recording.graphics_read(
            BufferSpan::new(&item.source.0, item.source.1, item.source.2)?,
            S::COMPUTE_SHADER | S::VERTEX_SHADER,
            A::SHADER_STORAGE_READ,
        );
        if let Some((lbuf, loff, lsize, _, _)) = &item.list
            && *lsize > 0
        {
            recording.graphics_read(
                BufferSpan::new(lbuf, *loff, *lsize)?,
                S::COMPUTE_SHADER | S::VERTEX_SHADER,
                A::SHADER_STORAGE_READ | A::SHADER_SAMPLED_READ,
            );
        }
        if let Some((abuf, aoff)) = &item.args {
            let uses_compute = guard_on || item.max_groups > 0;
            let stages = if uses_compute {
                S::COMPUTE_SHADER | S::DRAW_INDIRECT
            } else {
                S::DRAW_INDIRECT
            };
            let access = if uses_compute {
                A::SHADER_STORAGE_READ | A::INDIRECT_COMMAND_READ
            } else {
                A::INDIRECT_COMMAND_READ
            };
            recording.graphics_read(BufferSpan::new(abuf, *aoff, 12)?, stages, access);
            if guard_on {
                guard_indices.push(idx);
            }
        }
    }
    let has_scratch_draws = prep.items[range.clone()]
        .iter()
        .flatten()
        .any(|item| item.max_groups > 0);
    unsafe {
        recording.flush_graphics_reads();
        // Outside title-only mode this can be the only wait for what a shader
        // wrote through an address.
        if !guard_indices.is_empty()
            || !to_decode.is_empty()
            || has_scratch_draws
            || !super::core2::waits::title_only()
        {
            super::indirect_guard::emit_sync_barrier(d, cmd);
        }
    }

    // 1b. Globally validate and clamp all indirect draw counts in this chunk.
    if guard_on && !guard_indices.is_empty() {
        let batch: Vec<(u64, u32, u64, &str)> = guard_indices
            .iter()
            .map(|&idx| {
                let item = prep.items[idx].as_ref().unwrap();
                let (abuf, aoff) = item.args.as_ref().unwrap();
                (abuf.address + *aoff, item.guard_count_cap, *aoff, &*item.label)
            })
            .collect();
        let (staging, offsets) =
            unsafe { super::indirect_guard::record_mesh_count_batch(device, d, cmd, &batch)? };
        let mut traced_counts: Vec<(u64, String)> = Vec::new();
        for (&idx, off) in guard_indices.iter().zip(offsets) {
            if let Some(item) = prep.items[idx].as_mut() {
                item.guard_count_offset = Some(off);
                if super::indirect_guard::mesh_traced(&item.label) {
                    traced_counts.push((off, item.label.clone().into_owned()));
                }
            }
        }
        if device.gpu.buffer_marker.is_some() {
            let entries: Vec<(vk::Buffer, u64, vk::Buffer, u64)> = guard_indices
                .iter()
                .filter_map(|&idx| {
                    let item = prep.items[idx].as_ref()?;
                    let (abuf, aoff) = item.args.as_ref()?;
                    Some((abuf.handle, *aoff, staging.handle, item.guard_count_offset?))
                })
                .collect();
            let slots = unsafe { super::draw_markers::capture_counts(&device.gpu, d, cmd, &entries) };
            let mut slots = slots.into_iter();
            for &idx in &guard_indices {
                if let Some(item) = prep.items[idx].as_mut()
                    && item.args.is_some()
                    && item.guard_count_offset.is_some()
                {
                    item.count_slot = slots.next().flatten();
                }
            }
        }
        if !traced_counts.is_empty() {
            let refs: Vec<(u64, &str)> = traced_counts.iter().map(|(o, s)| (*o, s.as_str())).collect();
            unsafe {
                super::indirect_guard::trace_indirect_mesh_counts(
                    device, d, cmd, &staging, &refs, prep.frame,
                );
            }
        }
        // A later chunk may have grown the slot's indirect buffer. Earlier
        // draws retain their recorded handle through keeps.
        if prep.guard_staging.as_ref().is_none_or(|old| !Arc::ptr_eq(old, &staging)) {
            prep.keeps.push(Keep { _scratch: Some(staging.clone()), ..Keep::default() });
            prep.guard_staging = Some(staging);
        }
    }

    if !to_decode.is_empty() {
        unsafe {
            let mut bound = vk::Pipeline::null();
            for (idx, topo) in &to_decode {
                let (by_group, push, groups) = prep.items[*idx].as_ref().unwrap().decode_job(topo);
                let pipeline = if by_group { prep.copies_pipeline } else { prep.decode_pipeline };
                if std::mem::replace(&mut bound, pipeline) != pipeline {
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                }
                d.cmd_push_constants(cmd, prep.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
                d.cmd_dispatch(cmd, groups, 1, 1);
                if DEFERRED.with(|slot| slot.borrow().is_none()) {
                    topo.mark_decoded();
                    RECORDED_DECODES.with(|cell| cell.borrow_mut().push(topo.clone()));
                }
            }
            let (src_acc, dst_acc) = if super::indirect_guard::sync_enabled() {
                (
                    SHADER_WRITES | A::MEMORY_WRITE,
                    A::SHADER_STORAGE_READ | A::INDEX_READ | A::INDIRECT_COMMAND_READ | A::MEMORY_READ,
                )
            } else {
                (
                    SHADER_WRITES,
                    A::SHADER_STORAGE_READ | A::INDEX_READ | A::INDIRECT_COMMAND_READ,
                )
            };
            let barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(S::COMPUTE_SHADER)
                .src_access_mask(src_acc)
                .dst_stage_mask(S::COMPUTE_SHADER | S::INDEX_INPUT | S::DRAW_INDIRECT)
                .dst_access_mask(dst_acc)];
            d.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().memory_barriers(&barrier),
            );
        }
    }

    // 2. Build VkDrawIndexedIndirectCommand records for list-mode or instanced-modulo draws in this chunk.
    if has_scratch_draws {
        let guard_staging_addr = prep.guard_staging.as_ref().map(|b| b.address);
        unsafe {
            // Prevent WAR hazard if a previous chunk/pass read from the same scratch buffer.
            if prep.scratch_read {
                let pre = [vk::BufferMemoryBarrier2::default()
                    .src_stage_mask(S::DRAW_INDIRECT | S::COMPUTE_SHADER)
                    .src_access_mask(A::INDIRECT_COMMAND_READ | SHADER_WRITES)
                    .dst_stage_mask(S::COMPUTE_SHADER)
                    .dst_access_mask(SHADER_WRITES)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(prep.scratch.handle)
                    .offset(0)
                    .size(SCRATCH_BYTES)];
                d.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().buffer_memory_barriers(&pre),
                );
            }
            let mut bound = vk::Pipeline::null();
            let expand = crate::live::on(crate::live::Id::MeshExpandBatch);
            let mut jobs = Vec::new();
            for item in prep.items[range].iter().flatten() {
                if item.max_groups == 0 {
                    continue;
                }
                let args_addr = match (guard_staging_addr, item.guard_count_offset) {
                    (Some(base), Some(goff)) => base + goff,
                    _ => item
                        .args
                        .as_ref()
                        .map_or(0, |(abuf, aoff)| abuf.address + *aoff),
                };
                let Some((listed, push)) = item.draws_job(prep.scratch.address + item.scratch_offset, args_addr) else { continue };
                if expand {
                    expand_jobs(listed, &push, item.max_groups, args_addr != 0, &mut jobs);
                    continue;
                }
                let pipeline = if listed { prep.elements_pipeline } else { prep.draws_pipeline };
                if std::mem::replace(&mut bound, pipeline) != pipeline {
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                }
                d.cmd_push_constants(cmd, prep.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
                let _marker = super::draw_markers::begin(&device.gpu, cmd, || format!(
                    "mesh-expand {} meshlets={} max_groups={} list_limit={:?} cslot={}",
                    item.label, item.topology.meshlets, item.max_groups, item.list.as_ref().map(|l| l.3),
                    item.count_slot.map_or(-1, i64::from),
                ));
                d.cmd_dispatch(cmd, item.max_groups.div_ceil(64).min(MAX_DRAWS_WORKGROUPS), 1, 1);
            }
            for upload in jobs.chunks(super::indirect_guard::JOB_UPLOAD_BYTES / EXPAND_JOB_BYTES * EXPAND_JOB_BYTES) {
                let at = super::indirect_guard::upload_jobs(device, d, cmd, upload)?;
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, prep.expand_pipeline);
                d.cmd_push_constants(cmd, prep.layout, vk::ShaderStageFlags::COMPUTE, 0, &at.to_le_bytes());
                d.cmd_dispatch(cmd, (upload.len() / EXPAND_JOB_BYTES) as u32, 1, 1);
            }
            if super::indirect_guard::sync_enabled() {
                let post = [vk::MemoryBarrier2::default()
                    .src_stage_mask(S::COMPUTE_SHADER)
                    .src_access_mask(SHADER_WRITES | A::MEMORY_WRITE)
                    .dst_stage_mask(S::DRAW_INDIRECT | S::COMPUTE_SHADER)
                    .dst_access_mask(A::INDIRECT_COMMAND_READ | A::MEMORY_READ)];
                d.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().memory_barriers(&post),
                );
            } else {
                let post = [vk::BufferMemoryBarrier2::default()
                    .src_stage_mask(S::COMPUTE_SHADER)
                    .src_access_mask(SHADER_WRITES)
                    .dst_stage_mask(S::DRAW_INDIRECT)
                    .dst_access_mask(A::INDIRECT_COMMAND_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(prep.scratch.handle)
                    .offset(0)
                    .size(SCRATCH_BYTES)];
                d.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().buffer_memory_barriers(&post),
                );
            }
        }
    }
    Ok(())
}

/// The push constants of one `draws` or `elements` dispatch as jobs of `expand`.
fn expand_jobs(elements: bool, push: &[u8], max_groups: u32, indirect: bool, jobs: &mut Vec<u8>) {
    // A known group count gets the waves it fills. An unknown one is nearly
    // always small or zero: a wave per 4096 groups of the limit.
    let parts = if indirect {
        max_groups.div_ceil(4096).max(1)
    } else {
        max_groups.div_ceil(64).clamp(1, MAX_DRAWS_WORKGROUPS)
    };
    for part in 0..parts {
        jobs.extend_from_slice(&push[..32]);
        if !elements {
            jobs.extend_from_slice(&[0; 16]);
        }
        jobs.extend_from_slice(&push[32..]);
        jobs.extend_from_slice(&push_bytes(&[], &[part, parts, u32::from(elements), 0]));
    }
}

/// Push constants of a dispatch of ours, in place: each mesh of a segment
/// makes some.
#[derive(Clone, Copy)]
struct PushBytes {
    bytes: [u8; 64],
    len: usize,
}

impl PushBytes {
    fn add(&mut self, more: &[u8]) {
        self.bytes[self.len..self.len + more.len()].copy_from_slice(more);
        self.len += more.len();
    }
}

impl std::ops::Deref for PushBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.bytes[..self.len]
    }
}

fn push_bytes(addresses: &[u64], words: &[u32]) -> PushBytes {
    let mut push = PushBytes { bytes: [0; 64], len: 0 };
    addresses.iter().for_each(|address| push.add(&address.to_le_bytes()));
    words.iter().for_each(|word| push.add(&word.to_le_bytes()));
    push
}

// ---- Descriptor & selection resolution at draw preparation time ----

fn resolve_descriptor(desc: MeshDescriptor, root: &impl super::root::RootView, heaps: [u64; 2]) -> Result<u64> {
    match desc {
        MeshDescriptor::Table { slot, byte_offset } => {
            let start = root
                .table_at(usize::from(slot))
                .with_context(|| format!("mesh descriptor table {slot} unbound"))?;
            Ok(start + u64::from(byte_offset))
        }
        MeshDescriptor::Heap { byte_offset } => {
            ensure!(heaps[0] != 0, "mesh descriptor heap unbound");
            Ok(heaps[0] + u64::from(byte_offset))
        }
        MeshDescriptor::Indexed {
            table_slot,
            heap,
            expr,
            byte_offset,
        } => {
            let base = if heap {
                ensure!(heaps[0] != 0, "mesh descriptor heap unbound");
                heaps[0]
            } else {
                root.table_at(usize::from(table_slot))
                    .with_context(|| format!("mesh descriptor table {table_slot} unbound"))?
            };
            let word = root
                .word_at(usize::from(expr.slot), expr.dword as usize)
                .with_context(|| {
                    format!("mesh root constant {}:{} unbound", expr.slot, expr.dword)
                })?;
            Ok(base + u64::from(expr.eval(word)) + u64::from(byte_offset))
        }
    }
}

fn resolve_buffer_slot(
    device: &Device,
    views: &mut Look<'_>,
    handle: u64,
    dynamic_sync: &mut Reach,
) -> Result<MeshView> {
    views.sync_now(device, handle);
    dynamic_sync.push(handle);
    match views.slot(handle) {
        Some(Slot::Buffer(bd)) => Ok(MeshView::Object(bd)),
        Some(Slot::Plain { address, size, stride }) => Ok(MeshView::Plain { address, size, stride }),
        Some(Slot::Null) => anyhow::bail!("mesh descriptor at {handle:#x} is null"),
        Some(_) => anyhow::bail!("mesh descriptor at {handle:#x} is not a buffer"),
        None => anyhow::bail!("mesh descriptor at {handle:#x} is missing"),
    }
}

fn resolve_list(
    ls: ListSource,
    device: &Device,
    views: &mut Look<'_>,
    root: &impl super::root::RootView,
    heaps: [u64; 2],
    dynamic_sync: &mut Reach,
) -> Result<MeshListBinding> {
    let handle = resolve_descriptor(ls.descriptor, root, heaps)?;
    let descriptor = resolve_buffer_slot(device, views, handle, dynamic_sync)?;
    let dyn_base = match ls.base_elem {
        None => 0,
        Some(expr) => {
            let word = root
                .word_at(usize::from(expr.slot), expr.dword as usize)
                .with_context(|| {
                    format!("mesh list base constant {}:{} unbound", expr.slot, expr.dword)
                })?;
            expr.eval(word)
        }
    };
    Ok(MeshListBinding {
        handle,
        descriptor,
        base_elem: dyn_base.wrapping_add(ls.base_const),
        entry_mask: ls.entry_mask,
    })
}

pub(in crate::direct) fn resolve_mesh_draw(
    meta: MeshMeta,
    device: &Device,
    views: &mut Look<'_>,
    root: &impl super::root::RootView,
    heaps: [u64; 2],
    launch: MeshLaunch,
    in_order: bool,
    dynamic_sync: &mut Reach,
) -> Result<MeshDraw> {
    let topo_handle = resolve_descriptor(meta.topology, root, heaps)?;
    let topology = resolve_buffer_slot(device, views, topo_handle, dynamic_sync)?;
    let mut held = None;
    let (list, direct_mod) = match meta.selection {
        MeshSelection::Copies(c) => {
            let (list, draw) = copies::resolve(c, device, views, root, heaps, dynamic_sync)?;
            held = Some(draw);
            (list, true)
        }
        MeshSelection::Direct => (None, false),
        MeshSelection::DirectMod => (None, true),
        MeshSelection::List(ls) => (
            Some(resolve_list(ls, device, views, root, heaps, dynamic_sync)?),
            false,
        ),
        MeshSelection::FlaggedList {
            flag_slot,
            flag_dword,
            flag_mask,
            list_when_nonzero,
            direct_mod,
            list: ls,
        } => {
            let word = root
                .word_at(usize::from(flag_slot), flag_dword as usize)
                .unwrap_or(0);
            if ((word & flag_mask) != 0) == list_when_nonzero {
                (
                    Some(resolve_list(ls, device, views, root, heaps, dynamic_sync)?),
                    false,
                )
            } else {
                (None, direct_mod)
            }
        }
    };
    Ok(MeshDraw {
        topology_handle: topo_handle,
        topology,
        list,
        direct_mod,
        copies: held,
        launch,
        in_order,
    })
}

// ---- Command-list vtable entry points (slots 129, 100, 61) ----


/// Whether the pipeline that is set still waits for its programs: the draw is
/// left out.
fn leaves_out(state: &super::ListState) -> bool {
    let late = state.pipeline.as_ref().is_some_and(|pipeline| pipeline.native_graphics().is_none() && pipeline.is_late());
    if late {
        super::graphics::native::late::left_out();
    }
    late
}

fn try_record_mesh(list: &List, launch: MeshLaunch, slot: u32) -> bool {
    unsafe { crate::title_look::native_draws::register(list as *const List as usize, super::graphics::native::deferred::engine_draw) };
    let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
    if state.closed || list.kind != 0 {
        return false;
    }
    if leaves_out(&state) {
        return true;
    }
    let Some(program_arc) = state
        .pipeline
        .as_ref()
        .and_then(|p| p.native_graphics())
        .filter(|p| p.mesh.is_some() || p.mesh_replay.is_some())
        .cloned()
    else {
        return false;
    };
    let program_arc = program_arc.fitting(&list.device, state.graphics.target_formats());
    let is_indirect = matches!(launch, MeshLaunch::Indirect { .. });
    if let Some(result) = super::graphics::native::deferred::try_capture_mesh(list, &mut state, &program_arc, &launch) {
        return match result {
            Ok(true) => {
                let counter = if is_indirect { &RECORDED_INDIRECT } else { &RECORDED_DIRECT };
                if let Some(n) = sample(counter) {
                    let has_list = program_arc
                        .mesh
                        .is_some_and(|m| !matches!(m.selection, MeshSelection::Direct | MeshSelection::DirectMod));
                    println!(
                        "oldwolf mesh draw recorded | slot={slot} n={n} indirect={is_indirect} list={has_list}",
                    );
                }
                true
            }
            Ok(false) => true,
            Err(error) => {
                static SKIPPED_DEF: AtomicU64 = AtomicU64::new(0);
                if let Some(n) = sample(&SKIPPED_DEF) {
                    println!("oldwolf mesh draw skipped | slot={slot} n={n} | {error:#}");
                }
                false
            }
        };
    }
    let program = state.holds.of(&program_arc);
    match super::graphics::native::NativeDraw::prepare_mesh(list, &mut state, program, launch) {
        Ok(Some(draw)) => {
            state.native_draws += 1;
            let counter = if is_indirect {
                &RECORDED_INDIRECT
            } else {
                &RECORDED_DIRECT
            };
            if let Some(n) = sample(counter) {
                println!(
                    "oldwolf mesh draw recorded | slot={slot} n={n} indirect={is_indirect} list={}",
                    draw.has_mesh_list()
                );
            }
            state.commands.push(Command::NativeDraw(Box::new(draw)));
            true
        }
        Ok(None) => true,
        Err(error) => {
            static SKIPPED: AtomicU64 = AtomicU64::new(0);
            if let Some(n) = sample(&SKIPPED) {
                println!("oldwolf mesh draw skipped | slot={slot} n={n} | {error:#}");
            }
            false
        }
    }
}

pub(super) unsafe extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
    if tracing()
        && let Some(n) = sample(&DIRECT)
    {
        println!("oldwolf mesh dispatch | slot=129 n={n} groups={x}x{y}x{z}");
    }
    if enabled() {
        if x == 0 || y == 0 || z == 0 {
            return;
        }
        if y == 1 && z == 1 {
            let list = unsafe { &*this.cast::<List>() };
            if try_record_mesh(list, MeshLaunch::Direct { groups: x }, 129) {
                return;
            }
        }
    }
    unsafe { super::skipped_work::<129>(this) };
}

pub(super) unsafe extern "system" fn dispatch_x(
    this: This,
    x: u32,
    flags: u64,
    indirect: u64,
    payload: u64,
) {
    if tracing()
        && let Some(n) = sample(&DIRECT_X)
    {
        println!(
            "oldwolf mesh dispatch | slot=100 n={n} groups-x={x} flags={flags:#x} indirect={indirect:#x} payload={payload:#x}"
        );
    }
    if enabled() && indirect == 0 && payload == 0 {
        if x == 0 {
            return;
        }
        let list = unsafe { &*this.cast::<List>() };
        if try_record_mesh(list, MeshLaunch::Direct { groups: x }, 100) {
            return;
        }
    }
    unsafe { super::skipped_work::<100>(this) };
}

fn record_mesh_batch(list: &List, batch: super::indirect::Batch) -> Result<bool> {
    if !enabled() {
        return Ok(false);
    }
    if batch.max == 1 && batch.count.is_none() {
        return Ok(try_record_mesh(list, MeshLaunch::Indirect {
            arguments: batch.arguments, offset: batch.offset,
        }, 61));
    }

    let mut state = list.state.lock().unwrap_or_else(|error| error.into_inner());
    if state.closed || list.kind != 0 {
        return Ok(false);
    }
    if leaves_out(&state) {
        return Ok(true);
    }
    let Some(program) = state.pipeline.as_ref().and_then(|pipeline| pipeline.native_graphics())
        .filter(|program| program.mesh.is_some() || program.mesh_replay.is_some()).cloned()
    else {
        return Ok(false);
    };
    let program = program.fitting(&list.device, state.graphics.target_formats());
    if let Some(result) = super::graphics::native::deferred::try_capture_mesh_batch(list, &mut state, &program, &batch) {
        return result;
    }
    let batch = Arc::new(batch);
    let mut commands = Vec::new();
    for index in 0..batch.max {
        let launch = MeshLaunch::Batched { batch: batch.clone(), index };
        let one = state.holds.of(&program);
        if let Some(draw) = super::graphics::native::NativeDraw::prepare_mesh(list, &mut state, one, launch)? {
            commands.push(Command::NativeDraw(Box::new(draw)));
        }
    }
    state.native_draws += commands.len() as u64;
    state.commands.extend(commands);
    Ok(true)
}

pub(super) unsafe extern "system" fn execute_indirect(
    this: This,
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    if max == 0 {
        return;
    }
    use crate::signature::IndirectKind;
    let list = unsafe { &*this.cast::<List>() };
    let result = (|| -> Result<bool> {
        let signature = unsafe { Ref::<Signature>::borrow_raw(signature) }.context("missing command signature")?;
        let kind = signature.kind(&list.device).context("unsupported indirect signature")?;
        let arguments = unsafe { Ref::<Resource>::borrow_raw(arguments) }.context("missing indirect arguments")?;
        let count = if count.is_null() {
            None
        } else {
            Some((unsafe { Ref::<Resource>::borrow_raw(count) }.context("missing indirect count resource")?, count_offset))
        };
        let batch = super::indirect::Batch { kind, stride: signature.stride, max, arguments, offset, count };
        batch.check_layout(&list.device)?;
        match kind {
            IndirectKind::Draw | IndirectKind::DrawIndexed => super::graphics::draw_indirect(list, batch),
            IndirectKind::Dispatch => super::pipeline::dispatch_indirect(list, batch),
            IndirectKind::Mesh => record_mesh_batch(list, batch),
        }
    })();
    if matches!(result, Ok(true)) {
        return;
    }
    static REJECTED: AtomicU64 = AtomicU64::new(0);
    if let Some(n) = sample(&REJECTED) {
        let why = result.as_ref().err().map_or_else(|| "no compatible native pipeline".to_owned(), |error| format!("{error:#}"));
        eprintln!("oldwolf ExecuteIndirect skipped | n={n} max={max} counted={} offset={offset:#x} | {why}", !count.is_null());
    }
    let reason = if result.is_err() { "indirect_invalid_arguments" } else { "indirect_no_compatible_pipeline" };
    crate::status::skip(&crate::status::SKIPPED_INDIRECT, reason);
}

fn sample(counter: &AtomicU64) -> Option<u64> {
    let n = counter.fetch_add(1, Ordering::Relaxed) + 1;
    (n <= 4 || n.is_power_of_two()).then_some(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `MESH_CACHE_MIB=0` is the old way. Any other size empties less at once,
    /// and does not look again in a frame where it has looked.
    #[test]
    fn a_full_mesh_cache_is_looked_through_once_a_frame() {
        let old = CacheLimits::of(0);
        assert_eq!(old, CacheLimits { most: 128 << 20, keep: 96 << 20, once: false });
        assert!(!old.look(128 << 20, 5, None) && old.look((128 << 20) + 1, 5, Some(5)));
        let new = CacheLimits::of(256);
        assert_eq!(new, CacheLimits { most: 256 << 20, keep: 240 << 20, once: true });
        assert!(!new.look(256 << 20, 5, None));
        assert!(new.look((256 << 20) + 1, 5, None) && new.look((256 << 20) + 1, 5, Some(4)));
        assert!(!new.look(900 << 20, 5, Some(5)), "one look a frame");
        assert_eq!(CacheLimits::of(1).most, 64 << 20);
        assert_eq!(CacheLimits::of(9000).most, 1024 << 20);
    }

    /// The oldest go, no more than needed, never one that is still held, and
    /// what goes is freed outside the runtime.
    #[test]
    fn gpu_a_full_mesh_cache_lets_the_oldest_go() -> Result<()> {
        let gpu = Gpu::open()?;
        let mut runtime = Runtime::new(&gpu)?;
        crate::live::set_for_test(crate::live::Id::MeshCacheMib, 64);
        let result = (|| -> Result<()> {
            let size = 16 * 16_000 + 12;
            let made = |runtime: &mut Runtime, n: u64, frame: u64| {
                runtime.topology_at(n << 24, size, Some(16_000), None, frame)
            };
            let first = made(&mut runtime, 1, 1)?;
            let each = first.bytes;
            let fit = (64 << 20) / each;
            for n in 2..=fit {
                made(&mut runtime, n, n)?;
            }
            ensure!(runtime.cache.len() as u64 == fit && runtime.gone.is_empty(), "nothing goes while there is room");
            let frame = fit + 10;
            made(&mut runtime, fit + 1, frame)?;
            let keep = CacheLimits::of(64).keep;
            ensure!(runtime.cached_bytes <= keep && runtime.cached_bytes + each > keep, "no more than needed");
            ensure!(runtime.cache.contains_key(&(1 << 24, size, 0)), "the oldest is held by a segment");
            ensure!(!runtime.cache.contains_key(&(2 << 24, size, 0)), "the oldest nobody holds goes first");
            ensure!(runtime.cache.contains_key(&((fit + 1) << 24, size, 0)));
            let gone = runtime.gone.len();
            ensure!(gone > 0, "kept until the runtime is let go");
            // Full again in the same frame: no second look.
            for n in 0..=gone as u64 {
                made(&mut runtime, fit + 2 + n, frame)?;
            }
            ensure!(runtime.gone.len() == gone && runtime.cached_bytes > 64 << 20);
            made(&mut runtime, fit + 100, frame + 1)?;
            ensure!(runtime.gone.len() > gone && runtime.cached_bytes <= 64 << 20);
            drop(first);
            Ok(())
        })();
        crate::live::set_for_test(crate::live::Id::MeshCacheMib, 0);
        runtime.cache.clear();
        runtime.gone.clear();
        result
    }

    /// Three recorders draw one mesh, and the segments join in another order
    /// than they were recorded in. Whichever is first must decode it, the
    /// next must not, and a mesh the segment writes itself is not left out.
    #[test]
    fn a_mesh_is_decoded_by_the_segment_that_joins_first() -> Result<()> {
        let gpu = Gpu::open()?;
        let mut runtime = Runtime::new(&gpu)?;
        let source = Arc::new(Buffer::new(&gpu, 4096, Placement::Mapped)?);
        // SAFETY: a mapped buffer of that size, not in use yet.
        unsafe { source.coherent_address().context("mapped")?.as_ptr().cast::<u32>().write_bytes(0, 1024) };
        let topology = Arc::new(TopologyCache::new(&gpu, 4, 4096, None, 1)?);
        const GUEST: u64 = 0x10_0000;
        let prep = PassPrep::new(&runtime, 0, 1, false);
        let item = PreparedMesh {
            topology: topology.clone(),
            source: (source.clone(), 0, 4096),
            guest: Some(GUEST),
            list: None,
            direct_mod: false,
            table: None,
            elements: false,
            record: None,
            args: None,
            direct_groups: 4,
            max_groups: 0,
            scratch_offset: 0,
            label: Cow::default(),
            guard_count_cap: 0,
            guard_count_offset: None,
            count_slot: None,
        };
        let segment = |writes: Vec<(u64, u64)>| {
            defer_decodes(writes);
            let mut now = 0;
            // Two draws of the mesh in the segment.
            for _ in 0..2 {
                assert!(defer(&prep, &item, |_| now += 1));
            }
            (take_decodes(), now)
        };
        let segments = [segment(Vec::new()).0, segment(Vec::new()).0, segment(Vec::new()).0];
        assert!(segments.iter().all(|jobs| jobs.len() == 1), "each segment names it, once");
        assert!(topology.needs_decode(), "recording decides nothing");
        assert!(!defer(&prep, &item, |_| unreachable!()), "and ends with the segment");

        let d = &gpu.device;
        unsafe {
            let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)?;
            let cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1),
            )?[0];
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            let mut decoded = Vec::new();
            for at in [2, 0, 1] {
                let mut bound = vk::Pipeline::null();
                for job in segments[at].iter().filter(|job| job.needed()) {
                    job.record(d, cmd, &mut bound);
                    decoded.push(at);
                }
            }
            d.end_command_buffer(cmd)?;
            d.destroy_command_pool(pool, None);
            assert_eq!(decoded, [2], "the first to join, and only it");
        }
        assert_eq!((segment(vec![(GUEST + 4095, 8)]).0.len(), segment(vec![(GUEST + 4095, 8)]).1), (0, 2));
        assert_eq!((segment(vec![(GUEST + 4096, 8)]).0.len(), segment(vec![(GUEST + 4096, 8)]).1), (1, 0));
        drop(item);
        runtime.cache.clear();
        Ok(())
    }
}

#[cfg(test)]
mod list_room_tests {
    use super::*;

    #[test]
    fn a_list_cut_short_gets_room_for_all_of_it() {
        let need = |known, list| {
            Need { kept: false, elements: false, direct_mod: false, list: Some(list), indirect: true, direct_groups: 0, meshlets: 128, cap: 16_384, known }.commands()
        };
        assert_eq!(need(0, 65_536), 2048);
        list_was_cut("vs=of_this_test ps=none", 2652);
        list_was_cut("vs=of_this_test ps=none", 2100);
        let known = LONG_LISTS.read().unwrap().iter().find(|l| l.0 == "vs=of_this_test ps=none").unwrap().1;
        assert_eq!(known, 4096);
        assert_eq!(need(known, 65_536), 4096);
        // Never more than the list has, nor than any draw may.
        assert_eq!(need(known, 3000), 3000);
        list_was_cut("vs=of_this_test ps=none", u32::MAX);
        assert_eq!(LONG_LISTS.read().unwrap().iter().find(|l| l.0 == "vs=of_this_test ps=none").unwrap().1, 32_768);
        assert_eq!(need(32_768, 65_536), 16_384);
        assert_eq!(list_room("vs=another ps=none"), 0);
    }
}
