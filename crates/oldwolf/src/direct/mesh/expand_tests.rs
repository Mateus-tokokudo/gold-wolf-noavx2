//! `expand` against the dispatches per draw that it takes the place of.

use super::*;
use ash::vk::{AccessFlags2 as A, PipelineStageFlags2 as S};

const MESHLETS: u32 = 200;
const LIST: u32 = 3000;
/// Where the pieces of the input buffer lie.
const LIST_AT: u64 = 4096;
const SOURCE_AT: u64 = 32 << 10;
const RECORD_AT: u64 = 33 << 10;
const ARGS_AT: u64 = 64 << 10;
const JOBS_AT: u64 = 256 << 10;
const OUT_BYTES: u64 = 64 << 20;

struct Case {
    elements: bool,
    push: PushBytes,
    max_groups: u32,
    indirect: bool,
}

struct Bench {
    gpu: Arc<Gpu>,
    runtime: Runtime,
    input: Buffer,
    pool: vk::CommandPool,
    queries: vk::QueryPool,
}

impl Bench {
    fn open() -> Result<Self> {
        let gpu = Gpu::open()?;
        let runtime = Runtime::new(&gpu)?;
        let input = Buffer::new(&gpu, 4 << 20, Placement::Mapped)?;
        let d = &gpu.device;
        // SAFETY: test-owned objects that live as long as the process.
        let (pool, queries) = unsafe {
            (
                d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)?,
                d.create_query_pool(
                    &vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2),
                    None,
                )?,
            )
        };
        let bench = Self { gpu, runtime, input, pool, queries };
        for i in 0..MESHLETS {
            bench.word(u64::from(i) * 4, 1 + i % 124);
        }
        for i in 0..LIST {
            // Past the meshlets, flagged and negative entries as well.
            bench.word(LIST_AT + u64::from(i) * 4, i.wrapping_mul(2_654_435_761) % 260 | (i % 5 / 4) << 31 | (i % 7 / 6) << 20);
        }
        bench.word(SOURCE_AT, 150);
        bench.word(RECORD_AT, 3);
        bench.word(RECORD_AT + 4, 0x7fff);
        Ok(bench)
    }

    fn word(&self, at: u64, value: u32) {
        // SAFETY: inside the mapping, before the GPU reads it.
        unsafe { self.input.mapping().unwrap().as_ptr().cast::<u32>().add(at as usize / 4).write(value) };
    }

    fn case(&self, n: u32, out: u64, elements: bool, list: bool, record: Option<u64>, max_groups: u32, count: Option<u32>) -> Case {
        let at = self.input.address;
        let args = ARGS_AT + u64::from(n) * 16;
        self.word(args, count.unwrap_or(0));
        let addresses = [at, if list { at + LIST_AT } else { 0 }, out, if count.is_some() { at + args } else { 0 }];
        let push = if elements {
            let mut push = push_bytes(&addresses, &[]);
            push.add(&push_bytes(&[at + SOURCE_AT, record.map_or(0, |r| at + RECORD_AT + r)], &[max_groups, MESHLETS, LIST, 0]));
            push
        } else {
            push_bytes(&addresses, &[max_groups, MESHLETS, 0x1ffff, LIST])
        };
        Case { elements, push, max_groups, indirect: count.is_some() }
    }

    /// Milliseconds on the card; `out` is cleared before.
    fn run(&self, cases: &[Case], out: &Buffer, batch: bool) -> Result<f64> {
        let (d, runtime) = (&self.gpu.device, &self.runtime);
        // SAFETY: recorded, submitted and waited on here.
        unsafe {
            let cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1),
            )?[0];
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            d.cmd_reset_query_pool(cmd, self.queries, 0, 2);
            d.cmd_fill_buffer(cmd, out.handle, 0, vk::WHOLE_SIZE, 0xdead_beef);
            let filled = [vk::MemoryBarrier2::default()
                .src_stage_mask(S::ALL_TRANSFER)
                .src_access_mask(A::TRANSFER_WRITE)
                .dst_stage_mask(S::COMPUTE_SHADER)
                .dst_access_mask(A::SHADER_STORAGE_WRITE)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&filled));
            d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, self.queries, 0);
            if batch {
                let mut jobs = Vec::new();
                for c in cases {
                    expand_jobs(c.elements, &c.push, c.max_groups, c.indirect, &mut jobs);
                }
                ensure!(JOBS_AT + jobs.len() as u64 <= self.input.size, "too many jobs");
                self.input.mapping().unwrap().as_ptr().add(JOBS_AT as usize).copy_from(jobs.as_ptr().cast(), jobs.len());
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, runtime.expand_pipeline);
                let at = self.input.address + JOBS_AT;
                d.cmd_push_constants(cmd, runtime.layout, vk::ShaderStageFlags::COMPUTE, 0, &at.to_le_bytes());
                d.cmd_dispatch(cmd, (jobs.len() / EXPAND_JOB_BYTES) as u32, 1, 1);
            } else {
                let mut bound = vk::Pipeline::null();
                for c in cases {
                    let pipeline = if c.elements { runtime.elements_pipeline } else { runtime.draws_pipeline };
                    if std::mem::replace(&mut bound, pipeline) != pipeline {
                        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                    }
                    d.cmd_push_constants(cmd, runtime.layout, vk::ShaderStageFlags::COMPUTE, 0, &c.push);
                    d.cmd_dispatch(cmd, c.max_groups.div_ceil(64).min(MAX_DRAWS_WORKGROUPS), 1, 1);
                }
            }
            d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, self.queries, 1);
            let written = [vk::MemoryBarrier2::default()
                .src_stage_mask(S::COMPUTE_SHADER)
                .src_access_mask(SHADER_WRITES)
                .dst_stage_mask(S::HOST)
                .dst_access_mask(A::HOST_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&written));
            d.end_command_buffer(cmd)?;
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let cmds = [cmd];
            d.queue_submit(self.gpu.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], fence)?;
            d.wait_for_fences(&[fence], true, u64::MAX)?;
            d.destroy_fence(fence, None);
            let mut ticks = [0u64; 2];
            d.get_query_pool_results(self.queries, 0, &mut ticks, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)?;
            let mask = u64::MAX >> (64 - self.gpu.timestamp_bits);
            Ok((ticks[1].wrapping_sub(ticks[0]) & mask) as f64 * f64::from(self.gpu.timestamp_period) / 1e6)
        }
    }
}

#[test]
#[ignore = "GPU"]
fn expand_makes_the_commands_of_the_dispatch_per_draw() -> Result<()> {
    let bench = Bench::open()?;
    let mut read = Vec::new();
    for batch in [false, true] {
        let out = Buffer::new(&bench.gpu, OUT_BYTES, Placement::Mapped)?;
        let (mut cases, mut at) = (Vec::new(), out.address);
        for (max, count) in [
            (1, None), (64, None), (65, None), (700, None), (2048, None),
            (1024, Some(0)), (1024, Some(1)), (1024, Some(63)), (1024, Some(64)), (1024, Some(777)), (1024, Some(5000)),
            (4097, Some(4097)), (32_768, Some(0)), (32_768, Some(5)), (32_768, Some(20_000)), (32_768, Some(40_000)),
        ] {
            for (elements, list, record) in [
                (false, false, None), (false, true, None),
                (true, false, None), (true, true, None), (true, true, Some(0)), (true, true, Some(4)), (true, false, Some(0)),
            ] {
                cases.push(bench.case(cases.len() as u32, at, elements, list, record, max, count));
                at += u64::from(max) * 20;
            }
        }
        ensure!(at - out.address <= OUT_BYTES, "output too small");
        bench.run(&cases, &out, batch)?;
        // SAFETY: the card is done with it.
        read.push(unsafe { std::slice::from_raw_parts(out.mapping().unwrap().as_ptr().cast::<u32>(), (at - out.address) as usize / 4) }.to_vec());
    }
    let made = read[0].iter().filter(|&&w| w != 0xdead_beef).count();
    println!("words {} written {made}", read[0].len());
    ensure!(made > 100_000, "the old path wrote nothing");
    let differ = read[0].iter().zip(&read[1]).position(|(a, b)| a != b);
    ensure!(differ.is_none(), "word {differ:?} differs");
    Ok(())
}

#[test]
#[ignore = "GPU, timing"]
fn expand_costs() -> Result<()> {
    let bench = Bench::open()?;
    let out = Buffer::new(&bench.gpu, OUT_BYTES, Placement::Local)?;
    // The street of dump 412: 3,622 draws, few of them with any group.
    for (name, count) in [("all empty", [0; 8]), ("1 of 4 with 1-40 groups", [0, 0, 0, 12, 0, 0, 0, 40]), ("all with 20", [20; 8])] {
        let cases: Vec<_> = (0..3622u32)
            .map(|n| {
                let at = out.address + u64::from(n % 3200) * 1024 * 20;
                bench.case(n, at, n % 2 == 0, true, None, 1024, Some(count[n as usize % 8]))
            })
            .collect();
        let mut ms = [Vec::new(), Vec::new()];
        for _ in 0..15 {
            for (i, ms) in ms.iter_mut().enumerate() {
                ms.push(bench.run(&cases, &out, i == 1)?);
            }
        }
        for m in &mut ms {
            m.sort_by(f64::total_cmp);
        }
        println!("{name}: per draw {:.3} ms, one go {:.3} ms (median of 15)", ms[0][7], ms[1][7]);
    }
    Ok(())
}
