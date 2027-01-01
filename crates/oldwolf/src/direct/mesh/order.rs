//! Puts the triangles of each meshlet into an order the card draws with fewer
//! runs of the vertex shader (`MESH_ORDER`).
//!
//! The title's mesh shader runs once for each vertex of a meshlet, whatever
//! the order of the triangles. Here a meshlet is an indexed draw, and the card
//! runs the vertex shader again for every corner that is not among the last
//! [`REUSE`] it ran. With the title's order that is 1.3 to 1.8 runs for each
//! triangle (frame dumps 142 to 147), with a good one some 0.7.
//!
//! The index lists of a mesh stay on the card and are drawn frame after frame.
//! They are put in order there, in place, once they have been in use for a
//! while and so many meshlets a frame. No triangle changes, and none its first
//! corner. Draws that show which of two triangles came first (blended ones,
//! and those that do not write the depth they test) get the lists as the title
//! has them.

use std::sync::atomic::AtomicU32;

use super::*;

const ORDER_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_mesh_order.spv"));
const ORDER64_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_mesh_order64.spv"));

/// The program for a card with waves of `lanes`. The one for 64 does the same
/// in a fraction of the time.
pub(super) fn program(lanes: u32) -> (&'static [u8], &'static std::ffi::CStr) {
    // `OW_ORDER_ANY`: the other one, to test it here.
    let any = cfg!(test) && std::env::var_os("OW_ORDER_ANY").is_some();
    if lanes == 64 && !any { (ORDER64_SPV, c"order64") } else { (ORDER_SPV, c"order") }
}

/// Vertices the card keeps at hand, as the shader has it.
#[cfg(test)]
const REUSE: u32 = 14;
/// Frames in use before a list is put in order: many are drawn only once.
const SETTLED: u64 = 30;

/// Since the start: meshlets put in order, meshes finished, lists put back.
static WORK: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Meshlets to put in order in a frame; 0 is off.
fn limit() -> u32 {
    crate::live::int(crate::live::Id::MeshOrder).clamp(0, 1 << 14) as u32
}

/// How far the index lists of one mesh are.
#[derive(Default)]
pub(super) struct Order {
    /// So many of its meshlets are in our order.
    done: AtomicU32,
    /// The first frame it was drawn in, plus 1.
    since: AtomicU64,
    /// A draw shows the order the title gave.
    shown: AtomicBool,
}

impl Order {
    /// Some draw needs the title's order.
    pub(super) fn keep(&self) {
        if !self.shown.load(Ordering::Relaxed) {
            self.shown.store(true, Ordering::Release);
        }
    }

    /// Whether the lists have to be made again as the title has them.
    pub(super) fn undo(&self) -> bool {
        self.done.load(Ordering::Relaxed) != 0 && (self.shown.load(Ordering::Acquire) || limit() == 0)
    }

    /// The lists are the title's again.
    pub(super) fn made(&self) {
        if self.done.swap(0, Ordering::Relaxed) != 0 {
            WORK[2].fetch_add(1, Ordering::Relaxed);
        }
        self.since.store(0, Ordering::Relaxed);
    }
}

impl TopologyCache {
    /// The index lists it has: one for each meshlet, or the one of a table
    /// whose groups hold copies. A table that wraps has none of its own.
    fn lists(&self) -> u32 {
        match self.shift {
            None => self.meshlets,
            Some(0) => 0,
            Some(_) => 1,
        }
    }
}

/// Some meshlets of one mesh.
pub(in crate::direct) struct OrderJob {
    topology: Arc<TopologyCache>,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    first: u32,
    count: u32,
}

/// What is left of a frame's limit, on the submit thread.
#[derive(Default)]
struct Budget {
    frame: u64,
    left: u32,
    opened: bool,
}

thread_local! {
    static BUDGET: std::cell::RefCell<Budget> = std::cell::RefCell::default();
}

/// What to put in order in front of a segment that draws the meshes of
/// `jobs`. `open`: work goes in front of it anyway. Without that it is done
/// once a frame, for each time stops the card.
pub(in crate::direct) fn pick(jobs: &[DecodeJob], frame: u64, open: impl FnOnce() -> bool) -> Vec<OrderJob> {
    let limit = limit();
    if limit == 0 || jobs.is_empty() {
        return Vec::new();
    }
    BUDGET.with(|budget| {
        let budget = &mut *budget.borrow_mut();
        // Segments of two frames can join mixed: an older one takes from the
        // newer frame's limit and does not begin another.
        if frame > budget.frame {
            *budget = Budget { frame, left: limit, opened: false };
        }
        let open = open();
        let mut picked = Vec::new();
        for job in jobs {
            let topology = &job.topology;
            let order = &topology.order;
            let done = order.done.load(Ordering::Relaxed);
            let lists = topology.lists();
            if done >= lists || order.shown.load(Ordering::Acquire) || job.order == vk::Pipeline::null() {
                continue;
            }
            if topology.needs_decode() {
                continue;
            }
            let since = order.since.load(Ordering::Relaxed);
            if since == 0 {
                order.since.store(frame + 1, Ordering::Relaxed);
            }
            if since == 0 || frame + 1 < since + SETTLED || budget.left == 0 || budget.opened && !open {
                continue;
            }
            let count = budget.left.min(lists - done);
            budget.left -= count;
            picked.push(OrderJob {
                topology: topology.clone(),
                layout: job.layout,
                pipeline: job.order,
                first: done,
                count,
            });
        }
        budget.opened |= !picked.is_empty() && !open;
        picked
    })
}

impl OrderJob {
    /// SAFETY: `cmd` is open, all earlier work of the queue is done with the
    /// lists, and the caller makes them visible to what follows.
    pub(in crate::direct) unsafe fn record(&self, d: &ash::Device, cmd: vk::CommandBuffer, bound: &mut vk::Pipeline) {
        let topology = &*self.topology;
        let push = push_bytes(&[topology.indices.address, topology.counts.address], &[self.first]);
        unsafe {
            if std::mem::replace(bound, self.pipeline) != self.pipeline {
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            }
            d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
            d.cmd_dispatch(cmd, self.count, 1, 1);
        }
        let done = self.first + self.count;
        topology.order.done.store(done, Ordering::Relaxed);
        WORK[0].fetch_add(u64::from(self.count), Ordering::Relaxed);
        WORK[1].fetch_add(u64::from(done >= topology.lists()), Ordering::Relaxed);
    }
}

/// For the reports of core 2: over the `frames` since the last one.
pub(in crate::direct) fn report(frame: u64, frames: f64) {
    let [meshlets, meshes, back] = WORK.each_ref().map(|work| work.swap(0, Ordering::Relaxed));
    let limit = limit();
    if limit != 0 || meshlets + back != 0 {
        eprintln!(
            "oldwolf core2 mesh order per frame | frame={frame} limit={limit} | put in order meshlets={:.1} meshes={:.2} | put back meshes={:.2}",
            meshlets as f64 / frames, meshes as f64 / frames, back as f64 / frames,
        );
    }
}

/// What the shader does to one meshlet.
#[cfg(test)]
pub(super) fn ordered(triangles: &[[u8; 3]]) -> Vec<[u8; 3]> {
    let mut left = [0u32; 128];
    triangles.iter().flatten().for_each(|&v| left[usize::from(v)] += 1);
    let mut at = [0u32; 128];
    let mut runs = 0u32;
    let age = |at: &[u32; 128], runs: u32, v: u8| match at[usize::from(v)] {
        0 => REUSE,
        at => (runs + 1 - at).min(REUSE),
    };
    let mut waiting: Vec<_> = triangles.iter().copied().enumerate().collect();
    let mut order = Vec::new();
    while !waiting.is_empty() {
        let worth = |triangle: &[u8; 3]| {
            triangle.iter().fold([0; 3], |[hits, ages, rare], &v| {
                let since = age(&at, runs, v);
                let hit = since < REUSE;
                [hits + u32::from(hit), ages + if hit { since } else { 0 }, rare + 8u32.saturating_sub(left[usize::from(v)])]
            })
        };
        let next = (0..waiting.len())
            .max_by_key(|&i| {
                let [hits, ages, rare] = worth(&waiting[i].1);
                (hits * 128 + rare * 4 + ages, std::cmp::Reverse(waiting[i].0))
            })
            .expect("not empty");
        let (_, triangle) = waiting.swap_remove(next);
        for v in triangle {
            left[usize::from(v)] -= 1;
            if age(&at, runs, v) >= REUSE {
                runs += 1;
                at[usize::from(v)] = runs;
            }
        }
        order.push(triangle);
    }
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs of the vertex shader with `reuse` vertices at hand.
    fn runs(triangles: &[[u8; 3]], reuse: u32) -> u32 {
        let mut at = [0u32; 128];
        let mut runs = 0;
        for &v in triangles.iter().flatten() {
            let at = &mut at[usize::from(v)];
            if *at == 0 || runs + 1 - *at >= reuse {
                runs += 1;
                *at = runs;
            }
        }
        runs
    }

    fn shuffle<T>(items: &mut [T], seed: u32) {
        let mut x = seed | 1;
        for i in (1..items.len()).rev() {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            items.swap(i, (x >> 8) as usize % (i + 1));
        }
    }

    /// `width` by `height` quads, in any order.
    fn patch(width: u8, height: u8, seed: u32) -> Vec<[u8; 3]> {
        let row = width + 1;
        let mut triangles: Vec<_> = (0..height)
            .flat_map(|y| (0..width).map(move |x| y * row + x))
            .flat_map(|a| [[a, a + 1, a + row], [a + 1, a + row + 1, a + row]])
            .collect();
        shuffle(&mut triangles, seed);
        triangles
    }

    #[test]
    fn a_meshlet_in_order_needs_half_the_vertices() {
        for (width, height) in [(8, 8), (7, 9), (10, 6), (4, 4), (62, 1)] {
            for seed in 1..6 {
                let title = patch(width, height, seed);
                let ours = ordered(&title);
                let sorted = |triangles: &[[u8; 3]]| {
                    let mut all = triangles.to_vec();
                    all.sort_unstable();
                    all
                };
                assert_eq!(sorted(&title), sorted(&ours), "the same triangles with the same first corners");
                // The card may keep 30 on this generation; then it has to be
                // as good.
                for reuse in [14, 30] {
                    let (before, after) = (runs(&title, reuse), runs(&ours, reuse));
                    println!("{width}x{height} seed={seed} reuse={reuse} triangles={} runs {before} -> {after}", title.len());
                    assert!(after <= before);
                    if width > 6 && width < 60 {
                        assert!(f64::from(after) <= 0.86 * title.len() as f64);
                    }
                }
            }
        }
        assert!(ordered(&[]).is_empty());
        assert_eq!(ordered(&[[0; 3]; 5]), [[0; 3]; 5]);
    }

    /// The shader against [`ordered`], in place, for a mesh in two parts. The
    /// meshlets beside it and the bytes behind each list stay as they are.
    #[test]
    #[ignore = "GPU"]
    fn gpu_the_shader_puts_meshlets_in_order() -> Result<()> {
        let gpu = Gpu::open()?;
        let runtime = Runtime::new(&gpu)?;
        ensure!(runtime.order_pipeline != vk::Pipeline::null(), "the program was not built");
        let mut meshlets: Vec<Vec<[u8; 3]>> = vec![Vec::new(), vec![[3, 4, 5]], vec![[0; 3]; 7]];
        // `OW_ORDER_SEEDS`: two meshlets for each, to see what many cost.
        let seeds = std::env::var("OW_ORDER_SEEDS").ok().and_then(|n| n.parse().ok()).unwrap_or(60);
        for seed in 1..seeds {
            let mut some = patch(8, 8, seed);
            some.truncate(129 - 2 * (seed % 60) as usize);
            meshlets.push(some);
            meshlets.push(patch(4 + (seed % 5) as u8, 6, seed));
        }
        let number = meshlets.len() as u32;
        let topology = TopologyCache::new(&gpu, number, 4096, None, 1)?;
        let bytes = u64::from(number) * 384;
        let counts_at = bytes.next_multiple_of(256);
        let staging = Buffer::new(&gpu, counts_at + u64::from(number) * 4, Placement::Mapped)?;
        // SAFETY: a mapped buffer of that size, not in use before the submit.
        let mapped = unsafe {
            std::slice::from_raw_parts_mut(staging.mapping().context("mapped")?.as_ptr().cast::<u8>(), staging.size as usize)
        };
        mapped.fill(0xa5);
        for (n, meshlet) in meshlets.iter().enumerate() {
            mapped[n * 384..][..meshlet.len() * 3].copy_from_slice(meshlet.as_flattened());
            mapped[counts_at as usize + n * 4..][..4].copy_from_slice(&(meshlet.len() as u32).to_le_bytes());
        }
        // The last three are not asked for.
        let asked = number - 3;
        let mut wanted = mapped[..bytes as usize].to_vec();
        for (n, meshlet) in meshlets.iter().enumerate().take(asked as usize) {
            // Whole words are written: the triangles up to the next four are 0.
            let end = meshlet.len().next_multiple_of(4) * 3;
            wanted[n * 384..][..end].fill(0);
            wanted[n * 384..][..meshlet.len() * 3].copy_from_slice(ordered(meshlet).as_flattened());
        }

        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        let d = &gpu.device;
        let heat = Buffer::new(&gpu, 64 << 20, Placement::Local)?;
        // SAFETY: recorded, submitted and waited on here.
        let ms = unsafe {
            let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)?;
            let queries = d.create_query_pool(
                &vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2),
                None,
            )?;
            let cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1),
            )?[0];
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            d.cmd_reset_query_pool(cmd, queries, 0, 2);
            let all = |cmd| {
                let barrier = [vk::MemoryBarrier2::default()
                    .src_stage_mask(S::ALL_COMMANDS)
                    .src_access_mask(A::MEMORY_WRITE)
                    .dst_stage_mask(S::ALL_COMMANDS | S::HOST)
                    .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE | A::HOST_READ)];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier));
            };
            let copy = |from: &Buffer, src, to: &Buffer, dst, size| {
                let region = [vk::BufferCopy::default().src_offset(src).dst_offset(dst).size(size)];
                d.cmd_copy_buffer(cmd, from.handle, to.handle, &region);
            };
            copy(&staging, 0, &topology.indices, 0, bytes);
            copy(&staging, counts_at, &topology.counts, 0, u64::from(number) * 4);
            all(cmd);
            // The card at the clock it has in a game.
            for _ in 0..400 {
                d.cmd_fill_buffer(cmd, heat.handle, 0, vk::WHOLE_SIZE, 1);
                all(cmd);
            }
            d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, queries, 0);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, runtime.order_pipeline);
            for (first, count) in [(0, 50), (50, asked - 50)] {
                let push = push_bytes(&[topology.indices.address, topology.counts.address], &[first]);
                d.cmd_push_constants(cmd, runtime.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
                d.cmd_dispatch(cmd, count, 1, 1);
            }
            d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, queries, 1);
            all(cmd);
            copy(&topology.indices, 0, &staging, 0, bytes);
            all(cmd);
            d.end_command_buffer(cmd)?;
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let cmds = [cmd];
            d.queue_submit(gpu.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], fence)?;
            d.wait_for_fences(&[fence], true, u64::MAX)?;
            let mut ticks = [0u64; 2];
            d.get_query_pool_results(queries, 0, &mut ticks, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)?;
            d.destroy_fence(fence, None);
            d.destroy_query_pool(queries, None);
            d.destroy_command_pool(pool, None);
            let mask = u64::MAX >> (64 - gpu.timestamp_bits);
            (ticks[1].wrapping_sub(ticks[0]) & mask) as f64 * f64::from(gpu.timestamp_period) / 1e6
        };
        println!("{asked} meshlets in {ms:.3} ms");
        for n in 0..number as usize {
            let at = n * 384..(n + 1) * 384;
            ensure!(mapped[at.clone()] == wanted[at], "meshlet {n} with {} triangles differs", meshlets[n].len());
        }
        Ok(())
    }
}