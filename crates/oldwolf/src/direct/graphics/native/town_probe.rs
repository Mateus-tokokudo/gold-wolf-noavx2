//! Measure profiler perturbation on live six-target mesh chunks. No replay.
//! OLDWOLF_TOWN_PROBE=1 arms a bounded series after a normal FRAME_DUMP.
//! Both outer timestamps and pool reset sizes are common to every variant.
use super::{Gpu, NativeDraw};
use ash::vk;
use std::{
    fmt::Write,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

const TIME: u64 = 1;
const COUNTS: u64 = 2;
const BOTH: u64 = TIME | COUNTS;
const FRAMES: u64 = 48;
const LIMIT: Duration = Duration::from_secs(20);
static ACTIVE: AtomicBool = AtomicBool::new(false);
static SERIES: Mutex<Option<(u64, i64, Instant)>> = Mutex::new(None);

pub(in crate::direct) fn arm(frame: u64, dump: i64) {
    if std::env::var_os("OLDWOLF_TOWN_PROBE").is_some_and(|v| v == "1") {
        let start = frame.saturating_add(8);
        *SERIES.lock().unwrap_or_else(|e| e.into_inner()) = Some((start, dump, Instant::now()));
        ACTIVE.store(true, Ordering::Release);
        eprintln!("oldwolf town armed | dump={dump} start={start} frames={FRAMES} limit_s=20");
    }
}

// Two frames per leg. Compare full instrumentation against bare, times
// alone, then counters alone. Repeat the three ABBA blocks in round two.
fn mode(slot: u64) -> u64 {
    if matches!(slot % 8, 2..=5) {
        (slot / 8) % 3
    } else {
        BOTH
    }
}

struct Run {
    name: String,
    draws: usize,
    switched: bool,
    state_changed: bool,
    push_changed: bool,
}

pub(in crate::direct) struct Probe {
    gpu: Arc<Gpu>,
    time: vk::QueryPool,
    stats: vk::QueryPool,
    tag: String,
    mode: u64,
    detail: bool,
    run_count: usize,
    runs: Vec<Run>,
    state: String,
    push: Vec<u32>,
    done: AtomicBool,
}

impl Drop for Probe {
    fn drop(&mut self) {
        unsafe {
            self.gpu.device.destroy_query_pool(self.stats, None);
            self.gpu.device.destroy_query_pool(self.time, None);
        }
    }
}

impl Probe {
    pub(super) fn begin(
        gpu: &Arc<Gpu>,
        cmd: vk::CommandBuffer,
        frame: u64,
        batch: u64,
        draws: &[&NativeDraw],
    ) -> Option<Box<Self>> {
        if !ACTIVE.load(Ordering::Acquire) {
            return None;
        }
        let first = *draws.first()?;
        if (first.extent.width, first.extent.height) != (1280, 720)
            || first.colors.len() != 6
            || gpu.timestamp_bits == 0
        {
            return None;
        }
        let (dump, slot) = {
            let series = SERIES.lock().unwrap_or_else(|e| e.into_inner());
            let (start, dump, when) = (*series)?;
            let slot = frame.checked_sub(start)?;
            if slot >= FRAMES || when.elapsed() >= LIMIT {
                ACTIVE.store(false, Ordering::Release);
                return None;
            }
            (dump, slot)
        };
        let n = 1 + draws
            .windows(2)
            .filter(|p| !Arc::ptr_eq(&p[0].program, &p[1].program))
            .count();
        if n > 1024 {
            return None;
        }
        let count = n as u32;
        let d = &gpu.device;
        let ts = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(count + 1);
        let ps = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::PIPELINE_STATISTICS)
            .pipeline_statistics(crate::direct::world_profile::STATS)
            .query_count(count);
        let time = unsafe { d.create_query_pool(&ts, None) }.ok()?;
        let Ok(stats) = (unsafe { d.create_query_pool(&ps, None) }) else {
            unsafe { d.destroy_query_pool(time, None) };
            return None;
        };
        let mode = mode(slot);
        let fmt = first.colors[4].image().format.as_raw();
        let tag = format!(
            "dump={dump} slot={slot} mode={mode} frame={frame} batch={batch} fmt={fmt} draws={} runs={n}",
            draws.len()
        );
        let p = Box::new(Self {
            gpu: gpu.clone(),
            time,
            stats,
            tag,
            mode,
            detail: matches!(slot % 24, 8 | 10 | 16 | 18),
            run_count: n,
            runs: Vec::with_capacity(n),
            state: String::new(),
            push: Vec::new(),
            done: AtomicBool::new(false),
        });
        unsafe {
            d.cmd_reset_query_pool(cmd, time, 0, count + 1);
            d.cmd_reset_query_pool(cmd, stats, 0, count);
            d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::BOTTOM_OF_PIPE, time, 0);
        }
        Some(p)
    }

    pub(super) fn start_run(&self, cmd: vk::CommandBuffer) {
        if self.mode & COUNTS != 0 {
            unsafe {
                self.gpu.device.cmd_begin_query(
                    cmd,
                    self.stats,
                    self.runs.len() as u32,
                    vk::QueryControlFlags::empty(),
                )
            };
        }
    }

    pub(super) fn end_run(
        &mut self,
        cmd: vk::CommandBuffer,
        draws: &[&NativeDraw],
        before: vk::Pipeline,
        after: vk::Pipeline,
    ) {
        let i = self.runs.len();
        if self.mode & COUNTS != 0 {
            unsafe { self.gpu.device.cmd_end_query(cmd, self.stats, i as u32) };
        }
        // The last run ends at the common timestamp outside rendering.
        if self.mode & TIME != 0 && i + 1 < self.run_count {
            unsafe {
                self.gpu.device.cmd_write_timestamp2(
                    cmd,
                    vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                    self.time,
                    i as u32 + 1,
                )
            };
        }
        let draw = draws[0];
        let state_text = |draw: &NativeDraw| {
            format!(
                "{:?}/{:?}/{:?}/{:?}/{:?}/{:?}/{}",
                draw.program.dyn_state,
                draw.viewport,
                draw.scissor,
                draw.topology,
                draw.depth_bounds,
                draw.blend_factor,
                draw.stencil_ref
            )
        };
        let state = if self.detail {
            state_text(draw)
        } else {
            String::new()
        };
        self.runs.push(Run {
            name: draw.program.name.clone(),
            draws: draws.len(),
            switched: before != after,
            state_changed: self.state != state,
            push_changed: self.push.as_slice() != draw.push.as_slice(),
        });
        if self.detail {
            let last = draws[draws.len() - 1];
            self.state = if draws.len() == 1 {
                state
            } else {
                state_text(last)
            };
            self.push.clear();
            self.push.extend_from_slice(&last.push);
        }
    }

    pub(super) fn finish(&mut self, cmd: vk::CommandBuffer) {
        let last = if self.mode & TIME != 0 {
            self.runs.len() as u32
        } else {
            1
        };
        unsafe {
            self.gpu.device.cmd_write_timestamp2(
                cmd,
                vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                self.time,
                last,
            )
        };
    }

    pub(in crate::direct) fn complete(&self, gpu_done: bool) {
        if !gpu_done || self.done.swap(true, Ordering::Relaxed) {
            return;
        }
        let n = self.runs.len();
        let mut ts = vec![0u64; if self.mode & TIME != 0 { n + 1 } else { 2 }];
        let mut counts = vec![[0u64; 6]; n];
        let d = &self.gpu.device;
        let flags = vk::QueryResultFlags::TYPE_64;
        // Retire follows the submission fence. Never wait on a missing sample.
        if unsafe { d.get_query_pool_results(self.time, 0, &mut ts, flags) }.is_err()
            || (self.mode & COUNTS != 0
                && unsafe { d.get_query_pool_results(self.stats, 0, &mut counts, flags) }.is_err())
        {
            eprintln!("oldwolf town missing | {}", self.tag);
            return;
        }
        let mask = u64::MAX >> (64 - self.gpu.timestamp_bits);
        let ns = |a: u64, b: u64| {
            ((b.wrapping_sub(a) & mask) as f64 * f64::from(self.gpu.timestamp_period)).round()
                as u64
        };
        let mut log = format!(
            "oldwolf town scope | {} ns={} vs={} pixels={} first=[{}]",
            self.tag,
            ns(ts[0], ts[ts.len() - 1]),
            counts.iter().map(|c| c[1]).sum::<u64>(),
            counts.iter().map(|c| c[4]).sum::<u64>(),
            self.runs[0].name
        );
        if self.detail {
            for (i, run) in self.runs.iter().enumerate() {
                let [_, v, _, out, ps, _] = counts[i];
                if self.mode == TIME || (v > 0 && out < 1000) {
                    fn ps_key(s: &Run) -> Option<&str> {
                        s.name.split_once(" ps=").map(|(_, p)| p)
                    }
                    let key = ps_key(run);
                    let recent = (i.saturating_sub(5)..i)
                        .any(|j| counts[j][4] > 0 && key.is_some() && ps_key(&self.runs[j]) == key);
                    let _ = write!(
                        log,
                        "\noldwolf town row | {} i={i} n={} bind={} state={} push={} recent={} v={v} out={out} pixels={ps} ns={} {}",
                        self.tag,
                        run.draws,
                        run.switched as u8,
                        run.state_changed as u8,
                        run.push_changed as u8,
                        recent as u8,
                        if self.mode & TIME != 0 {
                            ns(ts[i], ts[i + 1])
                        } else {
                            0
                        },
                        run.name
                    );
                }
            }
        }
        eprintln!("{log}");
    }
}

#[cfg(test)]
#[test]
fn town_query_schedule() {
    for round in [0, 24] {
        for other in [0, TIME, COUNTS] {
            let start = round + other * 8;
            assert_eq!(
                std::array::from_fn(|i| mode(start + i as u64)),
                [BOTH, BOTH, other, other, other, other, BOTH, BOTH]
            );
        }
    }
}
