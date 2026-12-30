//! Compare on the device. Cached destinations can supply the changed after
//! bytes directly once the host-read barrier and submission fence complete.
use super::*;

const SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_copy_delta.spv"));
const SPV_COMPACT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_copy_delta_compact.spv"));
/// Packed tiles per job: 68 bytes each (offset + before + after).
const PACK_MAX: u64 = 16384;
/// Storage buffer descriptor offsets: the largest alignment Vulkan allows.
const PACK_ALIGN: u64 = 256;
static FOLDED_JOBS: AtomicU64 = AtomicU64::new(0);
static FOLD_OVERFLOWS: AtomicU64 = AtomicU64::new(0);
const MIN_BYTES: u64 = 4096;
const MAX_BASELINES: u64 = 96 << 20;
const TILE: u64 = 32;
const GROUP: u64 = 32 * TILE;

pub(crate) fn timed_gather() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    enabled() && crate::image_memory::scratch_budget()
        && *ON.get_or_init(|| std::env::var_os("OLDWOLF_TIMED_DELTA_GATHER").is_some_and(|v| v == "1"))
}

struct GatherBudget {
    regions: usize,
    samples: u64,
    last_regions: usize,
    last_bytes: u64,
}

impl Default for GatherBudget {
    fn default() -> Self {
        Self { regions: 128, samples: 0, last_regions: 0, last_bytes: 0 }
    }
}

impl GatherBudget {
    fn observe(&mut self, ms: f64) {
        let previous = self.regions;
        if ms >= 16.0 {
            self.regions = (previous / 2).max(16);
        } else if ms < 4.0 && self.last_regions == previous {
            self.regions = (previous + previous / 4).min(1024);
        }
        self.samples += 1;
        if self.samples.is_power_of_two() || ms >= 16.0 {
            eprintln!(
                "oldwolf delta gather timing | batch={} sample={} gpu_ms={ms:.3} regions={} bytes={} region_limit={previous} next_limit={}",
                crate::fault::submission_number(), self.samples, self.last_regions, self.last_bytes, self.regions,
            );
        }
    }
}

pub(super) fn host_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_HOST_DELTA").is_some_and(|v| v == "1"))
}

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    write_watch::enabled()
        && *ON.get_or_init(|| std::env::var_os("OLDWOLF_COPY_DELTA").is_none_or(|v| v != "0"))
}

/// `OLDWOLF_FOLD_DELTA_GATHER=1`: the compare also packs the changed tiles
/// into host-visible memory inside the same batch, so retiring the batch
/// reads them with no gather submission and fence wait (wait diag
/// `other_fence`). A job whose changes overflow its room keeps the bitmap
/// gather.
/// Live (`crate::live`): the compact pipeline is made whenever push
/// descriptors exist, and each job decides when it is recorded.
pub(crate) fn fold_gather() -> bool {
    crate::live::on(crate::live::Id::FoldDeltaGather)
}

struct Compact {
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl Compact {
    fn new(device: &ash::Device) -> Result<Self> {
        let words = ash::util::read_spv(&mut std::io::Cursor::new(SPV_COMPACT))?;
        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)];
        let push_ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(32)];
        unsafe {
            let set_layout = device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
                    .bindings(&bindings),
                None,
            )?;
            let set_layouts = [set_layout];
            let layout = match device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&push_ranges),
                None,
            ) {
                Ok(layout) => layout,
                Err(error) => {
                    device.destroy_descriptor_set_layout(set_layout, None);
                    return Err(error.into());
                }
            };
            let pipeline = (|| -> Result<vk::Pipeline> {
                let module = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?;
                let stage = vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main");
                let result = device.create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default().layout(layout).stage(stage)],
                    None,
                );
                device.destroy_shader_module(module, None);
                result.map(|mut pipelines| pipelines.remove(0)).map_err(|(_, error)| error.into())
            })();
            match pipeline {
                Ok(pipeline) => Ok(Self { set_layout, layout, pipeline }),
                Err(error) => {
                    device.destroy_pipeline_layout(layout, None);
                    device.destroy_descriptor_set_layout(set_layout, None);
                    Err(error)
                }
            }
        }
    }
}

// Keep enough local blocks for a 10.5 MiB destination even across small
// intervening batches. Never allocate under pressure just to warm the pool.
const HOT_BLOCKS: usize = 3;
const HOST_BLOCKS: usize = 16;

fn local_baselines() -> bool {
    static LOCAL: OnceLock<bool> = OnceLock::new();
    crate::image_memory::shared_budget() && *LOCAL.get_or_init(||
        std::env::var_os("OLDWOLF_LOCAL_DELTA_BASELINES").is_none_or(|v| v != "0"))
}

#[derive(Default)]
struct HostPool {
    blocks: Vec<Arc<Vec<u8>>>,
    used: usize,
}

impl HostPool {
    fn snapshot(&mut self, data: &[u8]) -> Option<Arc<Vec<u8>>> {
        if self.used >= HOST_BLOCKS || data.len() > STAGE_BLOCK as usize {
            return None;
        }
        if self.used == self.blocks.len() {
            self.blocks.push(Arc::new(Vec::new()));
        }
        let block = &mut self.blocks[self.used];
        // A previous submission may still hold this block. Never overwrite it.
        let bytes = Arc::get_mut(block)?;
        bytes.clear();
        bytes.try_reserve_exact(data.len()).ok()?;
        bytes.extend_from_slice(data);
        self.used += 1;
        Some(block.clone())
    }
}

pub(crate) struct Runtime {
    host: HostPool,
    gpu: Arc<Gpu>,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    baselines: Vec<Arc<Buffer>>,
    /// Blocks a batch in flight still reads at its gather.
    lent: Vec<Arc<Buffer>>,
    gather_arena: Option<Arc<Buffer>>,
    gather_budget: GatherBudget,
    next: u64,
    compact: Option<Compact>,
}

impl Runtime {
    pub(crate) fn new(gpu: &Arc<Gpu>) -> Result<Self> {
        let gather_arena = if crate::image_memory::scratch_budget() {
            match Buffer::new(gpu, STAGE_BLOCK, Placement::Mapped) {
                Ok(arena) => Some(Arc::new(arena)),
                Err(error) if allocation_error(&error) => None,
                Err(error) => return Err(error),
            }
        } else {
            None
        };
        let baselines = Self::warm_local(gpu)?;
        let words = ash::util::read_spv(&mut std::io::Cursor::new(SPV))?;
        let device = &gpu.device;
        let push_ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(28)];
        unsafe {
            let layout = device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push_ranges),
                None,
            )?;
            let result = (|| -> Result<vk::Pipeline> {
                let module = device.create_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(&words),
                    None,
                )?;
                let stage = vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main");
                let result = device.create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default()
                        .layout(layout)
                        .stage(stage)],
                    None,
                );
                device.destroy_shader_module(module, None);
                match result {
                    Ok(mut pipelines) => Ok(pipelines.remove(0)),
                    Err((pipelines, error)) => {
                        for pipeline in pipelines.into_iter().filter(|p| *p != vk::Pipeline::null())
                        {
                            device.destroy_pipeline(pipeline, None);
                        }
                        Err(error.into())
                    }
                }
            })();
            let compact = match &result {
                Ok(_) if gpu.push_descriptors.is_some() => match Compact::new(device) {
                    Ok(compact) => Some(compact),
                    Err(error) => {
                        eprintln!("oldwolf delta fold off | {error:#}");
                        None
                    }
                },
                _ => None,
            };
            match result {
                Ok(pipeline) => Ok(Self {
                    gpu: gpu.clone(),
                    layout,
                    pipeline,
                    host: HostPool::default(),
                    baselines,
                    lent: Vec::new(),
                    gather_arena,
                    gather_budget: GatherBudget::default(),
                    next: 0,
                    compact,
                }),
                Err(error) => {
                    device.destroy_pipeline_layout(layout, None);
                    Err(error)
                }
            }
        }
    }

    fn warm_local(gpu: &Arc<Gpu>) -> Result<Vec<Arc<Buffer>>> {
        let mut blocks = Vec::new();
        if local_baselines() && crate::image_memory::scratch_budget()
            && headroom_floor_allows(refresh_local_room(gpu), 32 << 20, vram_floor().max(128 << 20))
        {
            for _ in 0..HOT_BLOCKS {
                match Buffer::new(gpu, STAGE_BLOCK, Placement::Scratch) {
                    Ok(buffer) => blocks.push(Arc::new(buffer)),
                    Err(error) if allocation_error(&error) => break,
                    Err(error) => return Err(error),
                }
            }
        }
        Ok(blocks)
    }

    pub(super) fn host_snapshot(&mut self, data: &[u8]) -> Option<Arc<Vec<u8>>> {
        self.host.snapshot(data)
    }

    pub(super) fn reset(&mut self) {
        self.host.used = 0;
        let previous_blocks = self.next.div_ceil(STAGE_BLOCK) as usize;
        if super::precise_copy_drain() {
            let blocks = std::mem::take(&mut self.baselines).into_iter().chain(std::mem::take(&mut self.lent));
            (self.lent, self.baselines) = blocks.partition(|block| Arc::strong_count(block) > 1);
        }
        self.baselines.truncate(previous_blocks.max(HOT_BLOCKS));
        self.next = 0;
    }

    /// Baseline bytes batches in flight still hold.
    pub(crate) fn lent_bytes(&self) -> u64 {
        self.baselines.iter().chain(&self.lent).filter(|block| Arc::strong_count(block) > 1).count() as u64
            * STAGE_BLOCK
    }

    fn baseline(&mut self, len: u64) -> Result<Slice> {
        let within = self.next % STAGE_BLOCK;
        if within + len > STAGE_BLOCK {
            self.next += STAGE_BLOCK - within;
        }
        static WIDE: OnceLock<bool> = OnceLock::new();
        let budget = if !crate::image_memory::shared_budget() {
            MAX_BASELINES
        } else if *WIDE.get_or_init(|| std::env::var_os("OLDWOLF_COPY_WIDE_DELTA").is_none_or(|v| v != "0")) {
            // One 174 MiB title arena and the observed 10.5 MiB peer fit,
            // including block alignment. Avoid exact before/after PCIe reads.
            192 << 20
        } else {
            160 << 20
        };
        ensure!(self.next + len <= budget, "GPU copy baseline budget");
        let block = (self.next / STAGE_BLOCK) as usize;
        if block == self.baselines.len() {
            // Use the existing local scratch reserve before falling back to
            // system memory. Leave 128 MiB (or active VRAM headroom floor) free.
            let (room, floor) = if vram_headroom_active() {
                (refresh_local_room(&self.gpu), vram_floor().max(128 << 20))
            } else {
                (local_room(), 128 << 20)
            };
            let local = local_baselines()
                && headroom_floor_allows(room, STAGE_BLOCK, floor)
                && self.gpu.allocation_bytes(crate::gpu::AllocationKind::Scratch) + STAGE_BLOCK <= SCRATCH_BUDGET;
            let buffer = if local {
                match Buffer::new(&self.gpu, STAGE_BLOCK, Placement::Scratch) {
                    Ok(buffer) => buffer,
                    Err(error) if allocation_error(&error) => Buffer::scratch(&self.gpu, STAGE_BLOCK)?,
                    Err(error) => return Err(error),
                }
            } else {
                Buffer::scratch(&self.gpu, STAGE_BLOCK)?
            };
            self.baselines.push(Arc::new(buffer));
        }
        let offset = self.next % STAGE_BLOCK;
        self.next += len;
        Ok(Slice {
            buffer: self.baselines[block].clone(),
            offset,
        })
    }

    pub(super) fn add(
        &mut self,
        entry: &Arc<Entry>,
        buffer: &Arc<Buffer>,
        range: Range<u64>,
        prepared: &mut Prepared,
    ) -> Result<u64> {
        if range.end - range.start < MIN_BYTES
            || (crate::image_memory::scratch_budget() && self.gather_arena.is_none())
        {
            return Ok(range.start);
        }
        let mut start = range.start;
        while start < range.end {
            let at = start & !3;
            let end = range.end.min(at + STAGE_BLOCK);
            let len = end.next_multiple_of(4) - at;
            let Ok(before) = self.baseline(len) else {
                break;
            };
            let bitmap_bytes = len.div_ceil(GROUP) * 4;
            let bitmap = prepared.take(&self.gpu, bitmap_bytes)?;
            prepared.readback += bitmap_bytes;
            prepared.bitmap_download += bitmap_bytes;
            prepared.compared += len;
            let packed = if self.compact.is_some() && fold_gather() {
                let tiles = len.div_ceil(TILE);
                // fps37-01: overflowing jobs changed 7-15 % of their tiles (2048 of
                // ~12.6k jobs overflowed at 1/32); 1/8 with a 256-tile floor.
                let capacity = tiles.div_ceil(8).max(256).min(PACK_MAX).min(tiles);
                let slice = prepared.take(&self.gpu, 16 + capacity * 68 + PACK_ALIGN)?;
                let slice = Slice { offset: slice.offset.next_multiple_of(PACK_ALIGN), buffer: slice.buffer };
                // The batch's submission makes this host write visible.
                unsafe { slice.pointer().cast::<u32>().write_volatile(0) };
                prepared.readback += 16;
                Some((slice, capacity as u32))
            } else {
                None
            };
            prepared.delta.push(Job {
                entry: entry.clone(),
                buffer: buffer.clone(),
                declared: start..end,
                at,
                len,
                before,
                bitmap,
                packed,
                folded: false,
            });
            start = end;
        }
        Ok(start)
    }

    pub(super) fn record(&self, jobs: &[Job], before: vk::CommandBuffer, after: vk::CommandBuffer) {
        if jobs.is_empty() {
            return;
        }
        let _time = timing::measure(timing::Phase::Readbacks);
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        let d = &self.gpu.device;
        unsafe {
            // Snapshot after all guest uploads. Complete reads before title writes.
            barrier(
                d,
                before,
                S::COPY,
                A::TRANSFER_WRITE,
                S::COPY,
                A::TRANSFER_READ,
            );
            barrier(
                d,
                after,
                S::ALL_COMMANDS,
                A::MEMORY_WRITE,
                S::COMPUTE_SHADER,
                A::SHADER_STORAGE_READ,
            );
            let mut bound = vk::Pipeline::null();
            for job in jobs {
                copy(
                    d,
                    before,
                    job.buffer.handle,
                    job.at,
                    job.before.buffer.handle,
                    job.before.offset,
                    job.len,
                );
                let before_address = job.before.buffer.address + job.before.offset;
                let bitmap_address = job.bitmap.buffer.address + job.bitmap.offset;
                if let (Some((packed, capacity)), Some(compact), Some(push)) =
                    (&job.packed, &self.compact, &self.gpu.push_descriptors)
                {
                    if bound != compact.pipeline {
                        d.cmd_bind_pipeline(after, vk::PipelineBindPoint::COMPUTE, compact.pipeline);
                        bound = compact.pipeline;
                    }
                    let info = [vk::DescriptorBufferInfo {
                        buffer: packed.buffer.handle,
                        offset: packed.offset,
                        range: 16 + u64::from(*capacity) * 68,
                    }];
                    let writes = [vk::WriteDescriptorSet::default()
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&info)];
                    push.cmd_push_descriptor_set(after, vk::PipelineBindPoint::COMPUTE, compact.layout, 0, &writes);
                    let mut constants = [0; 32];
                    constants[0..8].copy_from_slice(&before_address.to_ne_bytes());
                    constants[8..16].copy_from_slice(&(job.buffer.address + job.at).to_ne_bytes());
                    constants[16..24].copy_from_slice(&bitmap_address.to_ne_bytes());
                    constants[24..28].copy_from_slice(&((job.len / 4) as u32).to_ne_bytes());
                    constants[28..32].copy_from_slice(&capacity.to_ne_bytes());
                    d.cmd_push_constants(after, compact.layout, vk::ShaderStageFlags::COMPUTE, 0, &constants);
                    d.cmd_dispatch(after, job.len.div_ceil(GROUP) as u32, 1, 1);
                    continue;
                }
                if bound != self.pipeline {
                    d.cmd_bind_pipeline(after, vk::PipelineBindPoint::COMPUTE, self.pipeline);
                    bound = self.pipeline;
                }
                self.dispatch(after, before_address, job.buffer.address + job.at, bitmap_address, job.len);
            }
            barrier(
                d,
                before,
                S::COPY,
                A::TRANSFER_READ,
                S::ALL_COMMANDS,
                A::MEMORY_WRITE,
            );
        }
    }

    unsafe fn dispatch(&self, cmd: vk::CommandBuffer, before: u64, after: u64, bitmap: u64, len: u64) {
        let mut push = [0; 28];
        push[0..8].copy_from_slice(&before.to_ne_bytes());
        push[8..16].copy_from_slice(&after.to_ne_bytes());
        push[16..24].copy_from_slice(&bitmap.to_ne_bytes());
        push[24..28].copy_from_slice(&((len / 4) as u32).to_ne_bytes());
        let d = &self.gpu.device;
        unsafe {
            d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
            d.cmd_dispatch(cmd, len.div_ceil(GROUP) as u32, 1, 1);
        }
    }
}

#[cfg(test)]
mod tests;

impl Drop for Runtime {
    fn drop(&mut self) {
        unsafe {
            self.gpu.device.destroy_pipeline(self.pipeline, None);
            self.gpu.device.destroy_pipeline_layout(self.layout, None);
            if let Some(compact) = self.compact.take() {
                self.gpu.device.destroy_pipeline(compact.pipeline, None);
                self.gpu.device.destroy_pipeline_layout(compact.layout, None);
                self.gpu.device.destroy_descriptor_set_layout(compact.set_layout, None);
            }
        }
    }
}

pub(super) struct Job {
    entry: Arc<Entry>,
    buffer: Arc<Buffer>,
    declared: Range<u64>,
    at: u64,
    len: u64,
    before: Slice,
    bitmap: Slice,
    /// `OLDWOLF_FOLD_DELTA_GATHER`: room for the changed tiles, in tiles.
    packed: Option<(Slice, u32)>,
    /// Its changes were taken from `packed`: no gather.
    folded: bool,
}

/// `OLDWOLF_FOLD_DELTA_GATHER`: turns each packed job's tiles into changes
/// with no GPU work (the batch fence has completed). A job whose changes
/// overflowed its room stays for the bitmap gather.
pub(super) fn take_folded(prepared: &mut Prepared) {
    for (index, job) in prepared.delta.iter_mut().enumerate() {
        let Some((packed, capacity)) = &job.packed else { continue };
        if job.folded {
            continue;
        }
        let base = packed.pointer();
        let count = unsafe { base.cast::<u32>().read_volatile() };
        if count > *capacity {
            let n = FOLD_OVERFLOWS.fetch_add(1, Relaxed) + 1;
            if n.is_power_of_two() {
                eprintln!(
                    "oldwolf delta fold overflow | n={n} folded_jobs={} tiles={count} room={capacity} bytes={}",
                    FOLDED_JOBS.load(Relaxed), job.len,
                );
            }
            continue;
        }
        job.folded = true;
        FOLDED_JOBS.fetch_add(1, Relaxed);
        if count == 0 || !job.entry.unchanged_data(job.declared.clone()) {
            continue;
        }
        let capacity = u64::from(*capacity);
        let offsets = unsafe { std::slice::from_raw_parts(base.add(16).cast::<u32>(), count as usize) };
        let mut slot = 0;
        while slot < offsets.len() {
            let start = u64::from(offsets[slot]);
            let mut end = slot + 1;
            while end < offsets.len() && u64::from(offsets[end]) == start + (end - slot) as u64 * TILE {
                end += 1;
            }
            let len = ((end - slot) as u64 * TILE).min(job.len.saturating_sub(start));
            if len != 0 {
                prepared.changed.push(Changed {
                    job: index,
                    start: job.at + start,
                    len,
                    before: Slice { buffer: packed.buffer.clone(), offset: packed.offset + 16 + capacity * 4 + slot as u64 * TILE },
                    after: Slice { buffer: packed.buffer.clone(), offset: packed.offset + 16 + capacity * 36 + slot as u64 * TILE },
                });
                prepared.gathered += 2 * len;
            }
            slot = end;
        }
    }
}

pub(super) struct Changed {
    job: usize,
    start: u64,
    len: u64,
    before: Slice,
    after: Slice,
}

impl Job {
    pub(super) fn host_baseline_bytes(&self) -> u64 {
        if self.before.buffer.is_host_scratch() { self.len } else { 0 }
    }

    fn spans(&self, start_at: u64) -> impl Iterator<Item = Range<u64>> + '_ {
        let len = self.len;
        let words = unsafe {
            std::slice::from_raw_parts(
                self.bitmap.pointer().cast::<u32>(),
                len.div_ceil(GROUP) as usize,
            )
        };
        words.iter().enumerate().skip((start_at / GROUP) as usize).flat_map(move |(group, &word)| {
            let mut remaining = word;
            std::iter::from_fn(move || {
                if remaining == 0 {
                    return None;
                }
                let first = remaining.trailing_zeros();
                let length = (remaining >> first).trailing_ones();
                remaining &= !((((1u64 << length) - 1) as u32) << first);
                let start = group as u64 * GROUP + u64::from(first) * TILE;
                Some(start..(start + u64::from(length) * TILE).min(len))
            })
        }).filter_map(move |span| {
            let start = span.start.max(start_at);
            (start < span.end).then_some(start..span.end)
        })
    }
}

impl Runtime {
    pub(super) fn gather_bounded(
        &mut self,
        prepared: &mut Prepared,
        cmd: vk::CommandBuffer,
        queries: Option<(vk::QueryPool, u32)>,
    ) -> Result<bool> {
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        let Some(arena) = &self.gather_arena else { return Ok(false) };
        let _time = timing::measure(timing::Phase::Readbacks);
        let d = &self.gpu.device;
        let mut used = 0;
        let limit = queries.map_or(usize::MAX, |_| self.gather_budget.regions);
        let mut regions = 0;
        let mut before_regions = Vec::new();
        let mut after_regions = Vec::new();
        while let Some(job) = prepared.delta.get(prepared.gather_job) {
            if job.folded || !job.entry.unchanged_data(job.declared.clone()) {
                prepared.gather_job += 1;
                prepared.gather_at = 0;
                continue;
            }
            // The destination is stable until publication. The ordinary
            // post-submit host barrier covers it even when there is no
            // CPU snapshot. Always fetch the pre-dispatch bytes for CAS.
            let mapped = job.entry.host_mapped() && !job.entry.raw_root && job.buffer.cached_system_mapping;
            let copies = if mapped { 1 } else { 2 };
            let spans = job.spans(prepared.gather_at);
            let mut merged: Option<Range<u64>> = None;
            for next in spans.map(Some).chain(std::iter::once(None)) {
                if let Some(run) = &mut merged
                    && let Some(next) = &next
                    && run.end == next.start
                {
                    run.end = next.end;
                    continue;
                }
                let Some(run) = std::mem::replace(&mut merged, next) else { continue };
                let size = (run.end - run.start).min((arena.size - used) / (4 * copies) * 4);
                if used == 0 {
                    unsafe {
                        d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
                        if let Some((pool, at)) = queries {
                            d.cmd_reset_query_pool(cmd, pool, at, 2);
                            d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, pool, at);
                        }
                        barrier(d, cmd, S::ALL_COMMANDS, A::MEMORY_WRITE, S::COPY, A::TRANSFER_READ);
                    }
                }
                let before = Slice { buffer: arena.clone(), offset: used };
                let after = if mapped {
                    Slice { buffer: job.buffer.clone(), offset: job.at + run.start }
                } else {
                    Slice { buffer: arena.clone(), offset: used + size }
                };
                if queries.is_some() {
                    before_regions.push(vk::BufferCopy {
                        src_offset: job.before.offset + run.start, dst_offset: before.offset, size,
                    });
                    if !mapped {
                        after_regions.push(vk::BufferCopy {
                            src_offset: job.at + run.start, dst_offset: after.offset, size,
                        });
                    }
                } else {
                    unsafe {
                        copy(d, cmd, job.before.buffer.handle, job.before.offset + run.start,
                            arena.handle, before.offset, size);
                        if !mapped {
                            copy(d, cmd, job.buffer.handle, job.at + run.start,
                                arena.handle, after.offset, size);
                        }
                    }
                }
                prepared.changed.push(Changed {
                    job: prepared.gather_job,
                    start: job.at + run.start,
                    len: size,
                    before,
                    after,
                });
                prepared.readback += copies * size;
                prepared.gathered += copies * size;
                prepared.gather_at = run.start + size;
                used += copies * size;
                regions += 1;
                if arena.size - used < 8 || regions == limit {
                    break;
                }
            }
            // Each job has one source per side, with disjoint destinations.
            unsafe {
                if !before_regions.is_empty() {
                    d.cmd_copy_buffer(cmd, job.before.buffer.handle, arena.handle, &before_regions);
                    before_regions.clear();
                }
                if !after_regions.is_empty() {
                    d.cmd_copy_buffer(cmd, job.buffer.handle, arena.handle, &after_regions);
                    after_regions.clear();
                }
            }
            if arena.size - used < 8 || regions == limit {
                break;
            }
            prepared.gather_job += 1;
            prepared.gather_at = 0;
        }
        if used == 0 {
            return Ok(false);
        }
        unsafe {
            barrier(d, cmd, S::COPY, A::TRANSFER_WRITE, S::HOST, A::HOST_READ);
            if let Some((pool, at)) = queries {
                d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, pool, at + 1);
            }
            d.end_command_buffer(cmd)?;
        }
        self.gather_budget.last_regions = regions;
        self.gather_budget.last_bytes = used;
        Ok(true)
    }

    pub(crate) fn finish_gather_timing(&mut self, (pool, at): (vk::QueryPool, u32)) -> Result<std::time::Duration> {
        let mut stamps = [0u64; 2];
        unsafe {
            self.gpu.device.get_query_pool_results(
                pool, at, &mut stamps, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )?;
        }
        let gpu = crate::metrics::gpu_span(&self.gpu, stamps);
        self.gather_budget.observe(gpu.as_secs_f64() * 1000.0);
        Ok(gpu)
    }

    pub(crate) fn last_gather(&self) -> (usize, u64) {
        (self.gather_budget.last_regions, self.gather_budget.last_bytes)
    }
}

pub(super) fn gather(
    prepared: &mut Prepared,
    gpu: &Arc<Gpu>,
    cmd: vk::CommandBuffer,
) -> Result<bool> {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    if prepared.delta.is_empty() {
        return Ok(false);
    }
    let _time = timing::measure(timing::Phase::Readbacks);
    let d = &gpu.device;
    let jobs = std::mem::take(&mut prepared.delta);
    let mut started = false;
    for (index, job) in jobs.iter().enumerate() {
        if job.folded || !job.entry.unchanged_data(job.declared.clone()) {
            continue;
        }
        let spans = job.spans(0);
        let mut merged: Option<Range<u64>> = None;
        for span in spans.map(Some).chain(std::iter::once(None)) {
            if let Some(current) = &mut merged
                && let Some(next) = &span
                && current.end == next.start
            {
                current.end = next.end;
                continue;
            }
            let Some(run) = std::mem::replace(&mut merged, span) else {
                continue;
            };
            if !started {
                unsafe {
                    d.begin_command_buffer(
                        cmd,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )?;
                    barrier(
                        d,
                        cmd,
                        S::ALL_COMMANDS,
                        A::MEMORY_WRITE,
                        S::COPY,
                        A::TRANSFER_READ,
                    );
                }
                started = true;
            }
            let len = run.end - run.start;
            let before = prepared.take(gpu, len)?;
            let after = prepared.take(gpu, len)?;
            unsafe {
                copy(
                    d,
                    cmd,
                    job.before.buffer.handle,
                    job.before.offset + run.start,
                    before.buffer.handle,
                    before.offset,
                    len,
                );
                copy(
                    d,
                    cmd,
                    job.buffer.handle,
                    job.at + run.start,
                    after.buffer.handle,
                    after.offset,
                    len,
                );
            }
            prepared.readback += 2 * len;
            prepared.gathered += 2 * len;
            prepared.changed.push(Changed {
                job: index,
                start: job.at + run.start,
                len,
                before,
                after,
            });
        }
    }
    prepared.delta = jobs;
    if started {
        unsafe {
            barrier(d, cmd, S::COPY, A::TRANSFER_WRITE, S::HOST, A::HOST_READ);
            d.end_command_buffer(cmd)?;
        }
    }
    Ok(started)
}

impl Changed {
    pub(super) fn publish(self, jobs: &[Job], publication: &mut dirty::Publication, roots: &mut raw_root::Seeds) {
        let job = &jobs[self.job];
        let start = self.start.max(job.declared.start);
        let end = (self.start + self.len).min(job.declared.end);
        if start >= end || !job.entry.unchanged_data(start..end) {
            return;
        }
        let skip = (start - self.start) as usize;
        let len = (end - start) as usize;
        let before = unsafe { std::slice::from_raw_parts(self.before.pointer().add(skip), len) };
        let after = unsafe { std::slice::from_raw_parts(self.after.pointer().add(skip), len) };
        let address = job.entry.base + start;
        if let Some(seed) = roots.get_mut(&job.buffer.copy_id) {
            seed.publish(start, before, after, publication);
        } else {
            publication.write(address, after, before);
        }
        crate::memory_trace::event("gpu-copy-delta-difference", address, len as u64, job.buffer.copy_id);
    }
}
