//! Offline RX 580 microbenchmark for OW-REC-1: measures every phase of a
//! settled city frame at live counts (2,640 draws in 320 passes, 2,600 compute
//! dispatches, 126 submits, 59,000 descriptor probes, 10,000 root buffer words)
//! through the real record code (`NativeDraw::record_pass`, `NativeDispatch::record`,
//! `Images::prepare`, `resolve_push`, `ViewsAccess`, `writeback`, `draw_markers`).

use std::{
    collections::BTreeSet,
    ptr,
    sync::{Arc, Barrier},
    time::Instant,
};

use ash::vk;

use crate::{
    com::{self, Ref, This},
    record::Recording,
};

use super::{
    Device, HeapProperties, Resource, ResourceDesc, ViewHeapDesc,
    bindless::{self, RootBuffers},
    descriptors::{self, BatchImages, FastMap, ViewsAccess},
    graphics,
    pipeline::NativeDispatch,
    root, writeback,
};

const LIVE_DRAWS: usize = 2_640;
const LIVE_PASSES: usize = 320;
const LIVE_DISPATCHES: usize = 2_600;
const LIVE_SUBMITS: usize = 126;
const LIVE_LANES: usize = 4;
const LIVE_DESC_PROBES: usize = 59_000;
const LIVE_ROOT_WORDS: usize = 10_000;

pub(super) fn make_bench_device() -> Ref<Device> {
    let mut ptr: This = ptr::null_mut();
    let hr = unsafe { super::create(ptr::null(), &super::VERSION, &super::DEVICE11, &mut ptr) };
    assert_eq!(hr, com::OK, "create Device failed");
    let dev = unsafe { Ref::<Device>::borrow_raw(ptr) }.expect("device ref");
    unsafe { com::release::<Device>(ptr) };
    dev
}

pub(super) fn make_rt(dev: &Ref<Device>, width: u64, height: u32, flags: u32) -> Ref<Resource> {
    let dev_raw: This = (&**dev as *const Device).cast_mut().cast();
    let mut ptr: This = ptr::null_mut();
    let heap = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    let desc = ResourceDesc {
        dimension: 3,
        alignment: 0,
        width,
        height,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 28,
        sample_count: 1,
        sample_quality: 0,
        layout: 0,
        flags,
    };
    let hr = unsafe {
        super::create_committed(
            dev_raw,
            &heap,
            0,
            &desc,
            0,
            ptr::null(),
            &super::RESOURCE,
            &mut ptr,
        )
    };
    assert_eq!(hr, com::OK, "create_committed texture");
    let res = unsafe { Ref::<Resource>::borrow_raw(ptr) }.expect("resource ref");
    unsafe { com::release::<Resource>(ptr) };
    res
}

pub(super) fn make_buf(dev: &Ref<Device>, bytes: u64) -> Ref<Resource> {
    let dev_raw: This = (&**dev as *const Device).cast_mut().cast();
    let mut ptr: This = ptr::null_mut();
    let heap = HeapProperties {
        kind: 2,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    let desc = ResourceDesc {
        dimension: 1,
        alignment: 0,
        width: bytes,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_count: 1,
        sample_quality: 0,
        layout: 1,
        flags: 0,
    };
    let hr = unsafe {
        super::create_committed(
            dev_raw,
            &heap,
            0,
            &desc,
            0,
            ptr::null(),
            &super::RESOURCE,
            &mut ptr,
        )
    };
    assert_eq!(hr, com::OK, "create_committed buffer");
    let res = unsafe { Ref::<Resource>::borrow_raw(ptr) }.expect("resource ref");
    unsafe { com::release::<Resource>(ptr) };
    res
}

pub(super) fn minimal_compute_spirv() -> Vec<u32> {
    use crate::spirv::words::{Module, Type, op};
    let mut m = Module::new();
    m.capability(1);
    let void = m.ty(Type::Void);
    let fn_ty = m.ty(Type::Function(void));
    let func = m.id();
    let lbl = m.id();
    m.emit(op::FUNCTION, &[void, func, 0, fn_ty]);
    m.label(lbl);
    m.emit(op::RETURN, &[]);
    m.emit(op::FUNCTION_END, &[]);
    m.entry_point(5, func, "main", &[]);
    m.execution_mode(func, &[17, 1, 1, 1]);
    m.finish(0, 1)
}

#[derive(Default, Clone, Copy)]
struct PhaseTimes {
    vk_lifecycle_ns: u64,
    writeback_ns: u64,
    gfx_pass_ns: u64,
    dispatch_ns: u64,
    total_cpu_ns: u64,
    wall_ns: u64,
}

fn median_ms(mut samples: Vec<u64>) -> f64 {
    samples.sort_unstable();
    let mid = samples[samples.len() / 2];
    mid as f64 / 1_000_000.0
}

#[test]
fn bench_record_frame_phases_rx580() {
    let dev = make_bench_device();
    let dev_raw: This = (&*dev as *const Device).cast_mut().cast();
    let gpu = &dev.gpu;
    let d = &gpu.device;

    // 1. Register a realistic shader-visible descriptor heap (16384 slots,
    //    matching live settled-city descriptor working set).
    const HEAP_SLOTS: u32 = 16384;
    let mut heap_mem = vec![0u8; HEAP_SLOTS as usize * 32];
    let heap_start = heap_mem.as_mut_ptr() as u64;
    let native_shared = dev.native_queue.lock().unwrap().native.clone();
    let (set, layout) = {
        let mut tables = dev.views.lock().unwrap();
        tables.native_setup = Some((gpu.clone(), native_shared.clone()));
        assert!(tables.register(
            &dev,
            heap_start,
            ViewHeapDesc { kind: 0, count: HEAP_SLOTS, flags: 1, nodes: 1 },
        ));
        let b = tables.bindless.as_ref().expect("bindless");
        (b.set, b.layout)
    };

    // 2. Populate realistic SRV images, UAV images, and CBV buffer descriptors.
    let mut srv_textures = Vec::new();
    let mut uav_textures = Vec::new();
    let mut buffers = Vec::new();
    let mut srv_handles = Vec::new();
    let mut uav_handles = Vec::new();
    let mut cbv_handles = Vec::new();

    for i in 0..32u32 {
        let tex = make_rt(&dev, 64, 64, 1);
        tex.image().unwrap().initialize();
        let at = heap_start + u64::from(i) * 32;
        unsafe {
            descriptors::shader_view(
                dev_raw,
                (&*tex as *const Resource).cast_mut().cast(),
                ptr::null(),
                at,
            );
        }
        srv_handles.push(at);
        srv_textures.push(tex);
    }
    for i in 0..16u32 {
        let tex = make_rt(&dev, 64, 64, 4);
        tex.image().unwrap().initialize();
        let at = heap_start + u64::from(32 + i) * 32;
        unsafe {
            descriptors::unordered_view(
                dev_raw,
                (&*tex as *const Resource).cast_mut().cast(),
                ptr::null_mut(),
                ptr::null(),
                at,
            );
        }
        uav_handles.push(at);
        uav_textures.push(tex);
    }
    let mut buf_vas = Vec::new();
    for i in 0..256u32 {
        let buf = make_buf(&dev, 4096);
        let va = unsafe { super::gpu_address((&*buf as *const Resource).cast_mut().cast()) };
        if i < 64 {
            let at = heap_start + u64::from(48 + i) * 32;
            let cbv = [va as u32, (va >> 32) as u32, 4096u32];
            unsafe { descriptors::constant(dev_raw, cbv.as_ptr(), at) };
            cbv_handles.push(at);
        }
        buf_vas.push(va);
        buffers.push(buf);
    }
    // Fill extra heap slots with copies of real descriptor records so the 59k
    // probe benchmark spans a realistic 16384-slot working set across frames.
    for slot in 112..HEAP_SLOTS {
        let src_slot = slot % 112;
        let src_off = src_slot as usize * 32;
        let dst_off = slot as usize * 32;
        let bytes: [u8; 32] = heap_mem[src_off..src_off + 32].try_into().unwrap();
        heap_mem[dst_off..dst_off + 32].copy_from_slice(&bytes);
    }
    let all_probe_handles: Vec<u64> = (0..HEAP_SLOTS)
        .map(|s| heap_start + u64::from(s) * 32)
        .collect();
    // Warm up descriptor sync once.
    {
        let mut views = ViewsAccess::new(&dev.views, true);
        for &at in &all_probe_handles {
            let _ = views.meta_static(&dev, at);
        }
        views.flush_pending();
    }

    // 3. Build 8 real RX 580 graphics pipelines (EDS3, 6 sharing DynamicState
    //    and 2 with different cull mode, matching world G-buffer/shadow passes)
    //    and 8 real RX 580 compute pipelines.
    let rt_res = make_rt(&dev, 1280, 720, 1);
    rt_res.image().unwrap().initialize();
    let rt = descriptors::Attachment::test_color(rt_res.clone()).expect("rt");

    let mut gfx_progs = Vec::new();
    for v in 0..8u32 {
        let cull = if v < 6 { 1 } else { 2 };
        let (prog, _, _) =
            graphics::native::NativeDraw::test_bench_program(&dev, &rt, v, cull).expect("gfx pso");
        gfx_progs.push(prog);
    }
    let cs_words = minimal_compute_spirv();
    let mut cs_progs = Vec::new();
    for _ in 0..8 {
        let prog = bindless::NativeCompute::test_from_spirv_with(
            gpu.clone(),
            layout,
            cs_words.clone(),
            None,
            16,
        );
        let _ = prog.pipeline().expect("cs pso");
        cs_progs.push(prog);
    }

    // 4. Construct the exact settled-city frame command mix:
    //    2,640 draws in 320 render passes + 2,600 compute dispatches across 126 submits.
    let mut draws: Vec<graphics::native::NativeDraw> = Vec::with_capacity(LIVE_DRAWS);
    for i in 0..LIVE_DRAWS {
        let prog = gfx_progs[(i / 2) % gfx_progs.len()].clone();
        let mut reads = Vec::with_capacity(20);
        for j in 0..6 {
            reads.push(srv_handles[(i + j) % srv_handles.len()]);
        }
        for j in 0..14 {
            reads.push(cbv_handles[(i + j) % cbv_handles.len()]);
        }
        reads.sort_unstable();
        reads.dedup();
        let push = vec![i as u32; 16];
        draws.push(graphics::native::NativeDraw::test_bench_draw(
            &dev,
            prog,
            rt.clone(),
            set,
            layout,
            push,
            reads,
        ));
    }
    // Group 2,640 draws into 320 passes: ~180 single-draw passes + ~140 multi-draw passes (~18 draws each).
    let mut pass_ranges: Vec<std::ops::Range<usize>> = Vec::with_capacity(LIVE_PASSES);
    let mut cursor = 0usize;
    for p in 0..LIVE_PASSES {
        let rem_passes = LIVE_PASSES - p;
        let rem_draws = LIVE_DRAWS - cursor;
        let len = if p < 180 {
            1
        } else if rem_passes == 1 {
            rem_draws
        } else {
            (rem_draws / rem_passes).max(1)
        };
        pass_ranges.push(cursor..cursor + len);
        cursor += len;
    }
    assert_eq!(cursor, LIVE_DRAWS);

    let mut dispatches: Vec<NativeDispatch> = Vec::with_capacity(LIVE_DISPATCHES);
    for i in 0..LIVE_DISPATCHES {
        // Consecutive pairs often share pipelines (e.g., tile/cascade passes).
        let prog = cs_progs[(i / 4) % cs_progs.len()].clone();
        let mut reads = Vec::with_capacity(22);
        for j in 0..4 {
            reads.push(srv_handles[(i + j) % srv_handles.len()]);
        }
        for j in 0..2 {
            reads.push(uav_handles[(i + j) % uav_handles.len()]);
        }
        for j in 0..16 {
            reads.push(cbv_handles[(i + j) % cbv_handles.len()]);
        }
        reads.sort_unstable();
        reads.dedup();
        let push = vec![(i / 2) as u32; 16];
        dispatches.push(NativeDispatch::test_with_reads(
            dev.clone(),
            prog,
            set,
            layout,
            push,
            reads,
        ));
    }

    // Partition 320 passes + 2,600 dispatches across 126 submits (4 lanes).
    struct SubmitSlice {
        passes: std::ops::Range<usize>,
        dispatches: std::ops::Range<usize>,
    }
    let mut submits: Vec<SubmitSlice> = Vec::with_capacity(LIVE_SUBMITS);
    let (mut p_cur, mut d_cur) = (0usize, 0usize);
    for s in 0..LIVE_SUBMITS {
        let rem = LIVE_SUBMITS - s;
        let p_len = (LIVE_PASSES - p_cur).div_ceil(rem);
        let d_len = (LIVE_DISPATCHES - d_cur).div_ceil(rem);
        submits.push(SubmitSlice {
            passes: p_cur..p_cur + p_len,
            dispatches: d_cur..d_cur + d_len,
        });
        p_cur += p_len;
        d_cur += d_len;
    }

    // Create 4 lane command pools + 126 command buffers + query pools.
    let mut lane_pools = Vec::with_capacity(LIVE_LANES);
    let mut lane_cmds: Vec<Vec<(vk::CommandBuffer, vk::QueryPool)>> = Vec::with_capacity(LIVE_LANES);
    for l in 0..LIVE_LANES {
        let pool = unsafe {
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(gpu.family)
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                None,
            )
            .expect("create_command_pool")
        };
        let count = (0..LIVE_SUBMITS).filter(|s| s % LIVE_LANES == l).count();
        let cmds = unsafe {
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(count as u32),
            )
            .expect("alloc cmdbufs")
        };
        let mut pairs = Vec::with_capacity(count);
        for c in cmds {
            let qp = unsafe {
                d.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(2),
                    None,
                )
                .expect("create_query_pool")
            };
            pairs.push((c, qp));
        }
        lane_pools.push(pool);
        lane_cmds.push(pairs);
    }

    // Build shared BatchImages prototype view map once per batch (mimicking discovery).
    let proto_views: FastMap<u64, Arc<descriptors::View>> = {
        let tables = dev.views.read().unwrap();
        let mut m = FastMap::default();
        for &at in srv_handles.iter().chain(&uav_handles) {
            if let Some(descriptors::Slot::Image(v)) = tables.shader_slot(at) {
                m.insert(at, v.clone());
            }
        }
        m
    };

    // Helper: record one full frame across 4 parallel lanes.
    let record_frame = |frame: u64, parallel: bool| -> PhaseTimes {
        let wall_t0 = Instant::now();
        let run_lane = |lane_idx: usize| -> PhaseTimes {
            let _defer = bindless::ScopedDeferRecordFlush::enter();
            let mut t = PhaseTimes::default();
            let pool = lane_pools[lane_idx];
            let pairs = &lane_cmds[lane_idx];
            let mut recording = Recording::new(
                d,
                vk::CommandBuffer::null(),
                vk::PipelineLayout::null(),
                vk::Pipeline::null(),
                vk::QueryPool::null(),
            );
            let mut initialized: BTreeSet<vk::Image> = BTreeSet::new();
            let empty_mirrors: FastMap<u64, Arc<descriptors::View>> = FastMap::default();
            let mut snapshot = None;
            let submission = super::indirect::Submission {
                batch: frame,
                lane: lane_idx,
                sequence: frame,
                cut: "bench",
            };
            let mut pass_draws: Vec<&graphics::native::NativeDraw> = Vec::with_capacity(64);
            let mut pass_indices: Vec<usize> = Vec::with_capacity(64);

            let t_reset = Instant::now();
            unsafe {
                d.reset_command_pool(pool, vk::CommandPoolResetFlags::empty())
                    .expect("reset pool");
            }
            t.vk_lifecycle_ns += t_reset.elapsed().as_nanos() as u64;

            let mut local_idx = 0usize;
            for (sub_idx, sub) in submits.iter().enumerate() {
                if sub_idx % LIVE_LANES != lane_idx {
                    continue;
                }
                let (cmd, qp) = pairs[local_idx];
                local_idx += 1;
                let sub_t0 = Instant::now();

                let t_life = Instant::now();
                unsafe {
                    d.begin_command_buffer(
                        cmd,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .expect("begin");
                    let prior = [vk::MemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .dst_access_mask(
                            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                        )];
                    d.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().memory_barriers(&prior),
                    );
                    d.cmd_reset_query_pool(cmd, qp, 0, 2);
                    d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, qp, 0);
                }
                recording.reset_for(
                    cmd,
                    vk::PipelineLayout::null(),
                    vk::Pipeline::null(),
                    vk::QueryPool::null(),
                );
                t.vk_lifecycle_ns += t_life.elapsed().as_nanos() as u64;

                let mut batch_images = BatchImages::new(descriptors::reuse_ready_images());
                batch_images.views = proto_views.clone();
                let mut guest_writes = writeback::Batch::default();

                // Record compute dispatches in this submit.
                for di in sub.dispatches.clone() {
                    let disp = &dispatches[di];
                    let t_wb = Instant::now();
                    let mut writes = BTreeSet::new();
                    unsafe {
                        guest_writes.prepare_views(
                            disp.static_sync_handles()
                                .iter()
                                .filter_map(|at| empty_mirrors.get(at).map(Arc::as_ref)),
                            cmd,
                            &mut recording,
                            &mut initialized,
                            &mut writes,
                        );
                    }
                    t.writeback_ns += t_wb.elapsed().as_nanos() as u64;

                    let t_d = Instant::now();
                    let done = unsafe {
                        disp.record(
                            d,
                            cmd,
                            &mut recording,
                            &mut initialized,
                            frame,
                            Some(&batch_images),
                            Some(&native_shared),
                            None,
                        )
                        .expect("dispatch record")
                    };
                    t.dispatch_ns += t_d.elapsed().as_nanos() as u64;

                    let t_wb2 = Instant::now();
                    unsafe { guest_writes.finish_native(writes, cmd, &mut recording) };
                    drop(done);
                    t.writeback_ns += t_wb2.elapsed().as_nanos() as u64;
                }

                // Record graphics passes in this submit.
                for pi in sub.passes.clone() {
                    let range = pass_ranges[pi].clone();
                    pass_draws.clear();
                    pass_indices.clear();
                    for idx in range {
                        pass_draws.push(&draws[idx]);
                        pass_indices.push(idx);
                    }
                    let first = pass_draws[0];
                    let t_wb = Instant::now();
                    let mut writes = BTreeSet::new();
                    for target in first.targets() {
                        unsafe {
                            guest_writes.prepare_attachment(
                                target,
                                cmd,
                                &mut recording,
                                &mut initialized,
                                &mut writes,
                            );
                        }
                    }
                    unsafe {
                        guest_writes.prepare_views(
                            pass_draws
                                .iter()
                                .flat_map(|dr| dr.static_sync_handles().iter())
                                .filter_map(|at| empty_mirrors.get(at).map(Arc::as_ref)),
                            cmd,
                            &mut recording,
                            &mut initialized,
                            &mut writes,
                        );
                    }
                    t.writeback_ns += t_wb.elapsed().as_nanos() as u64;

                    let t_p = Instant::now();
                    let (pass_images, _mesh) = unsafe {
                        graphics::native::NativeDraw::record_pass(
                            cmd,
                            &mut recording,
                            &mut initialized,
                            frame,
                            &pass_draws,
                            &pass_indices,
                            &mut snapshot,
                            submission,
                            Some(&batch_images),
                            Some(&native_shared),
                        )
                        .expect("record_pass")
                    };
                    t.gfx_pass_ns += t_p.elapsed().as_nanos() as u64;

                    let t_wb2 = Instant::now();
                    unsafe { guest_writes.finish_native(writes, cmd, &mut recording) };
                    drop(pass_images);
                    t.writeback_ns += t_wb2.elapsed().as_nanos() as u64;
                }

                // End-of-batch barrier + timestamp + end_command_buffer.
                let t_end = Instant::now();
                unsafe {
                    let post = [vk::MemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                        .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                    d.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().memory_barriers(&post),
                    );
                    d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, qp, 1);
                    d.end_command_buffer(cmd).expect("end");
                }
                t.vk_lifecycle_ns += t_end.elapsed().as_nanos() as u64;
                t.total_cpu_ns += sub_t0.elapsed().as_nanos() as u64;
            }
            t
        };

        let mut acc = PhaseTimes::default();
        if parallel {
            let barrier = Barrier::new(LIVE_LANES);
            let results: Vec<PhaseTimes> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(LIVE_LANES);
                for lane in 0..LIVE_LANES {
                    let b = &barrier;
                    handles.push(s.spawn(move || {
                        b.wait();
                        run_lane(lane)
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for r in results {
                acc.vk_lifecycle_ns += r.vk_lifecycle_ns;
                acc.writeback_ns += r.writeback_ns;
                acc.gfx_pass_ns += r.gfx_pass_ns;
                acc.dispatch_ns += r.dispatch_ns;
                acc.total_cpu_ns += r.total_cpu_ns;
            }
        } else {
            for lane in 0..LIVE_LANES {
                let r = run_lane(lane);
                acc.vk_lifecycle_ns += r.vk_lifecycle_ns;
                acc.writeback_ns += r.writeback_ns;
                acc.gfx_pass_ns += r.gfx_pass_ns;
                acc.dispatch_ns += r.dispatch_ns;
                acc.total_cpu_ns += r.total_cpu_ns;
            }
        }
        acc.wall_ns = wall_t0.elapsed().as_nanos() as u64;
        acc
    };

    // 5. Measure Descriptor Sync (59,000 probes/frame across 4 parallel lanes
    //    with frame_number advancing each frame + 20 unrelated mapping_epoch
    //    bumps/frame, reproducing the live 59,350 misses/frame in tile-prof-03).
    let bench_desc_sync = |iters: usize| -> (f64, f64) {
        let mut wall_samples = Vec::with_capacity(iters);
        let mut cpu_samples = Vec::with_capacity(iters);
        let per_lane = LIVE_DESC_PROBES / LIVE_LANES;
        for _ in 0..iters {
            // Advance frame number like a real frame boundary.
            crate::copy_backing::end_frame_for_test();
            let barrier = Barrier::new(LIVE_LANES);
            let t0 = Instant::now();
            let lane_ns: Vec<u64> = std::thread::scope(|s| {
                let mut hs = Vec::with_capacity(LIVE_LANES);
                for lane in 0..LIVE_LANES {
                    let b = &barrier;
                    let dev_ref = &dev;
                    let handles_ref = &all_probe_handles;
                    hs.push(s.spawn(move || {
                        b.wait();
                        let lt0 = Instant::now();
                        let mut views = ViewsAccess::new(&dev_ref.views, true);
                        let mut sum = 0u64;
                        for i in 0..per_lane {
                            if lane == 0 && i > 0 && i % (per_lane / 20) == 0 {
                                crate::guest::advance_test_epoch();
                            }
                            let at = handles_ref[(lane * 4096 + i) % handles_ref.len()];
                            if let Some((k, f, g)) = views.meta_static(dev_ref, at) {
                                sum = sum.wrapping_add(u64::from(k) + u64::from(f) + u64::from(g));
                            }
                            if i % 64 == 63 {
                                views.flush_pending();
                                drop(views);
                                views = ViewsAccess::new(&dev_ref.views, true);
                            }
                        }
                        views.flush_pending();
                        std::hint::black_box(sum);
                        lt0.elapsed().as_nanos() as u64
                    }));
                }
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            wall_samples.push(t0.elapsed().as_nanos() as u64);
            cpu_samples.push(lane_ns.iter().sum());
        }
        (median_ms(wall_samples), median_ms(cpu_samples))
    };

    // 6. Measure Root Resolution (10,000 root buffer words/frame with 40
    //    unrelated resource-epoch bumps per frame, matching live 87% MissEpoch).
    let bench_root_resolve = |iters: usize| -> f64 {
        let mut bound = root::Bound::default();
        let words: Vec<crate::spirv::lower::PushWord> = (0..4)
            .flat_map(|slot| {
                [
                    crate::spirv::lower::PushWord {
                        index: slot * 2,
                        root: victory_shader::native::RootType::Descriptor,
                        slot: slot as u8,
                        dword: 0,
                        offset: 0,
                    },
                    crate::spirv::lower::PushWord {
                        index: slot * 2 + 1,
                        root: victory_shader::native::RootType::Descriptor,
                        slot: slot as u8,
                        dword: 1,
                        offset: 0,
                    },
                ]
            })
            .collect();
        let mut samples = Vec::with_capacity(iters);
        let views = ViewsAccess::new(&dev.views, true);
        let mut push = [0u32; 8];
        let mut ranges = Vec::new();
        for _ in 0..iters {
            let t0 = Instant::now();
            let calls = LIVE_ROOT_WORDS / 4;
            for c in 0..calls {
                if c % 60 == 0 {
                    // Simulate unrelated guest resource create/destroy bumping live_res epoch.
                    super::binding_validate::bump_live_guest_resources_epoch_for_test();
                }
                for slot in 0..4 {
                    let va = buf_vas[(c + slot) % buf_vas.len()];
                    bound.test_set_address(slot, va);
                }
                ranges.clear();
                let mut rb = RootBuffers::default();
                bindless::resolve_push(
                    &dev,
                    &views,
                    &bound,
                    [0, 0],
                    "bench_shader",
                    &words,
                    0,
                    &mut push,
                    &mut ranges,
                    &mut rb,
                    &super::held::Holds::default(),
                    false,
                )
                .expect("resolve_push");
                std::hint::black_box(&push);
            }
            samples.push(t0.elapsed().as_nanos() as u64);
        }
        median_ms(samples)
    };

    // Warmup 3 frames, then time 10 frames.
    for w in 0..3 {
        let _ = record_frame(100 + w, true);
    }
    let _ = crate::copy_backing::timing::reset_and_take_totals();
    const ITERS: usize = 10;
    let mut par_samples = Vec::with_capacity(ITERS);
    for i in 0..ITERS {
        par_samples.push(record_frame(200 + i as u64, true));
    }
    let sub_totals = crate::copy_backing::timing::reset_and_take_totals();
    let (desc_wall_ms, desc_cpu_ms) = bench_desc_sync(ITERS);
    let root_ms = bench_root_resolve(ITERS);

    let markers_on = gpu.buffer_marker.is_some();
    let vk_life = median_ms(par_samples.iter().map(|s| s.vk_lifecycle_ns).collect());
    let wb = median_ms(par_samples.iter().map(|s| s.writeback_ns).collect());
    let gfx = median_ms(par_samples.iter().map(|s| s.gfx_pass_ns).collect());
    let disp = median_ms(par_samples.iter().map(|s| s.dispatch_ns).collect());
    let total_cpu = median_ms(par_samples.iter().map(|s| s.total_cpu_ns).collect());
    let wall = median_ms(par_samples.iter().map(|s| s.wall_ns).collect());

    eprintln!(
        "=== OW-REC-1 RX 580 BENCH (draws={LIVE_DRAWS} passes={LIVE_PASSES} dispatches={LIVE_DISPATCHES} submits={LIVE_SUBMITS} lanes={LIVE_LANES} markers={markers_on} switches=[desc={},root={},disp={},draw={},fast_mk={}]) ===",
        descriptors::fast_desc_sync() as u8,
        bindless::fast_root_cache() as u8,
        super::pipeline::fast_dispatch_record() as u8,
        graphics::native::fast_draw_record() as u8,
        super::draw_markers::fast_draw_markers() as u8,
    );
    eprintln!(
        "  record_cmdbuf_sum_cpu : {total_cpu:.3} ms  (4-lane wall: {wall:.3} ms)"
    );
    eprintln!("    vk_lifecycle        : {vk_life:.3} ms");
    eprintln!("    gfx_record_pass     : {gfx:.3} ms");
    eprintln!("    compute_dispatch    : {disp:.3} ms");
    eprintln!("    writeback_hooks     : {wb:.3} ms");
    let sub_str: Vec<String> = sub_totals
        .iter()
        .filter(|&&(_, ns)| ns > 0)
        .map(|&(name, ns)| format!("{name}={:.3}ms", ns as f64 / (ITERS as f64 * 1_000_000.0)))
        .collect();
    eprintln!("    sub_phases (avg/fr) : {}", sub_str.join(" "));
    eprintln!(
        "  desc_sync (59k probes): wall={desc_wall_ms:.3} ms  sum_cpu={desc_cpu_ms:.3} ms"
    );
    eprintln!("  root_resolve (10k)    : {root_ms:.3} ms");
    eprintln!(
        "  COMBINED WALL (record + desc_sync + root): {:.3} ms | COMBINED SUM_CPU: {:.3} ms",
        wall + desc_wall_ms + root_ms,
        total_cpu + desc_cpu_ms + root_ms
    );

    // Cleanup Vulkan pools.
    for (pool, pairs) in lane_pools.into_iter().zip(lane_cmds) {
        unsafe {
            for (_, qp) in pairs {
                d.destroy_query_pool(qp, None);
            }
            d.destroy_command_pool(pool, None);
        }
    }
}

#[test]
fn test_rec1_switches_default_off_and_correctness() {
    // 1. Verify every new switch defaults to OFF when env var is unset.
    if std::env::var_os("OLDWOLF_FAST_DESC_SYNC").is_none() {
        assert!(!descriptors::fast_desc_sync());
    }
    if std::env::var_os("OLDWOLF_FAST_ROOT_CACHE").is_none() {
        assert!(!bindless::fast_root_cache());
    }
    if std::env::var_os("OLDWOLF_FAST_DISPATCH_RECORD").is_none() {
        assert!(!super::pipeline::fast_dispatch_record());
    }
    if std::env::var_os("OLDWOLF_FAST_DRAW_RECORD").is_none() {
        assert!(!graphics::native::fast_draw_record());
    }
    if std::env::var_os("OLDWOLF_FAST_DRAW_MARKERS").is_none() {
        assert!(!super::draw_markers::fast_draw_markers());
    }

    // 2. Verify FAST_DESC_SYNC keeps warm probes on the shared read lock across
    //    frame boundaries and unrelated mapping_epoch bumps, while still detecting
    //    actual descriptor record mutations.
    let dev = make_bench_device();
    let dev_raw: This = (&*dev as *const Device).cast_mut().cast();
    let native_shared = dev.native_queue.lock().unwrap().native.clone();
    let mut heap_mem = vec![0u8; 64 * 32];
    let heap_start = heap_mem.as_mut_ptr() as u64;
    {
        let mut tables = dev.views.lock().unwrap();
        tables.native_setup = Some((dev.gpu.clone(), native_shared));
        assert!(tables.register(
            &dev,
            heap_start,
            ViewHeapDesc { kind: 0, count: 64, flags: 1, nodes: 1 },
        ));
    }
    let tex = make_rt(&dev, 32, 32, 1);
    let buf = make_buf(&dev, 1024);
    let buf_va = unsafe { super::gpu_address((&*buf as *const Resource).cast_mut().cast()) };
    let cbv = [buf_va as u32, (buf_va >> 32) as u32, 1024u32];
    let img_at = heap_start;
    let buf_at = heap_start + 32;
    unsafe {
        descriptors::shader_view(
            dev_raw,
            (&*tex as *const Resource).cast_mut().cast(),
            ptr::null(),
            img_at,
        );
        descriptors::constant(dev_raw, cbv.as_ptr(), buf_at);
    }

    struct ResetSwitches;
    impl Drop for ResetSwitches {
        fn drop(&mut self) {
            descriptors::set_test_fast_desc_sync(None);
            bindless::set_test_fast_root_cache(None);
            super::pipeline::set_test_fast_dispatch_record(None);
            graphics::native::set_test_fast_draw_record(None);
            super::draw_markers::set_test_fast_draw_markers(None);
        }
    }
    let _reset = ResetSwitches;

    descriptors::set_test_fast_desc_sync(Some(true));
    if crate::copy_backing::enabled() {
        crate::copy_backing::end_frame_for_test();
        crate::guest::advance_test_epoch();
        let mut views = ViewsAccess::new(&dev.views, true);
        assert!(views.meta_static(&dev, img_at).is_some());
        assert!(views.meta_static(&dev, buf_at).is_some());
        assert!(
            views.is_shared(),
            "FAST_DESC_SYNC must stay on shared read lock across frame & unrelated epoch bumps"
        );
        // Mutating descriptor bytes in title memory must still invalidate.
        drop(views);
        let zero = [0u32; 3];
        unsafe { (img_at as *mut [u32; 3]).write_unaligned(zero) };
        let mut views = ViewsAccess::new(&dev.views, true);
        assert!(views.fresh_meta(img_at, false).is_none(), "mutated descriptor is stale");
        let _ = views.meta_static(&dev, img_at);
        assert!(views.fresh_meta(img_at, false).is_some(), "and synced again");
    }

    // 3. Verify FAST_ROOT_CACHE returns identical BDA across unrelated live_res epoch bumps.
    bindless::set_test_fast_root_cache(Some(true));
    let mut bound = root::Bound::default();
    bound.test_set_address(0, buf_va);
    let words = [
        crate::spirv::lower::PushWord {
            index: 0,
            root: victory_shader::native::RootType::Descriptor,
            slot: 0,
            dword: 0,
            offset: 0,
        },
        crate::spirv::lower::PushWord {
            index: 1,
            root: victory_shader::native::RootType::Descriptor,
            slot: 0,
            dword: 1,
            offset: 0,
        },
    ];
    let views = ViewsAccess::new(&dev.views, true);
    let mut p1 = [0u32; 2];
    let mut p2 = [0u32; 2];
    let mut ranges = Vec::new();
    let mut rb1 = RootBuffers::default();
    bindless::resolve_push(
        &dev, &views, &bound, [0, 0], "test_rc", &words, 0, &mut p1, &mut ranges, &mut rb1, &super::held::Holds::default(), false,
    )
    .expect("resolve 1");
    super::binding_validate::bump_live_guest_resources_epoch_for_test();
    ranges.clear();
    let mut rb2 = RootBuffers::default();
    bindless::resolve_push(
        &dev, &views, &bound, [0, 0], "test_rc", &words, 0, &mut p2, &mut ranges, &mut rb2, &super::held::Holds::default(), false,
    )
    .expect("resolve 2");
    assert_eq!(p1, p2, "FAST_ROOT_CACHE must return identical BDA after epoch bump");
}

#[test]
fn test_ow_tool1_memory_reporter_tick_bench() {
    // 1. Verify OLDWOLF_MEMORY_CENSUS defaults to OFF when unset.
    if std::env::var_os("OLDWOLF_MEMORY_CENSUS").is_none() {
        assert!(
            !crate::memory_census::enabled(),
            "OLDWOLF_MEMORY_CENSUS must default to OFF"
        );
    }

    let dev = make_bench_device();
    let gpu = &dev.gpu;
    // Warm up Vulkan memory budget queries once.
    {
        let _off = crate::memory_census::TestEnabledGuard::set(false);
        super::report_memory_tick(gpu, 30);
    }

    // Measure 10 reporter ticks with OLDWOLF_MEMORY_CENSUS=0 (default).
    let mut off_ns = Vec::with_capacity(10);
    {
        let _off = crate::memory_census::TestEnabledGuard::set(false);
        for i in 0..10u64 {
            let t0 = Instant::now();
            super::report_memory_tick(gpu, (i + 1) * 30);
            off_ns.push(t0.elapsed().as_nanos() as u64);
        }
    }
    // Measure 5 reporter ticks with OLDWOLF_MEMORY_CENSUS=1 (opt-in census).
    let mut on_ns = Vec::with_capacity(5);
    let mut census_only_ns = Vec::with_capacity(5);
    {
        let _on = crate::memory_census::TestEnabledGuard::set(true);
        for i in 0..5u64 {
            let t0 = Instant::now();
            super::report_memory_tick(gpu, (i + 1) * 30);
            on_ns.push(t0.elapsed().as_nanos() as u64);

            let c0 = Instant::now();
            let _ = crate::memory_census::sample();
            census_only_ns.push(c0.elapsed().as_nanos() as u64);
        }
    }

    let off_med = median_ms(off_ns.clone());
    let off_max = *off_ns.iter().max().unwrap() as f64 / 1_000_000.0;
    let on_med = median_ms(on_ns.clone());
    let on_max = *on_ns.iter().max().unwrap() as f64 / 1_000_000.0;
    let census_med = median_ms(census_only_ns);
    eprintln!(
        "OW-TOOL-1 memory reporter tick | census=0 median={off_med:.3}ms max={off_max:.3}ms | census=1 median={on_med:.3}ms max={on_max:.3}ms (census_sample_median={census_med:.3}ms)"
    );
    assert!(
        off_med < 5.0,
        "30 s reporter tick with OLDWOLF_MEMORY_CENSUS=0 must be fast (got {off_med:.3}ms)"
    );
}

#[test]
fn test_ow_tool1_world_profile_rx580_multishader_and_overhead() {
    use super::world_profile::{self, BatchRecorder, Config, OpKind, TestGuard};

    let dev = make_bench_device();
    let gpu = dev.gpu.clone();
    let d = &gpu.device;
    let dev_raw: This = (&*dev as *const Device).cast_mut().cast();

    let native_shared = dev.native_queue.lock().unwrap().native.clone();
    let mut heap_mem = vec![0u8; 64 * 32];
    let heap_start = heap_mem.as_mut_ptr() as u64;
    let (set, layout) = {
        let mut tables = dev.views.lock().unwrap();
        tables.native_setup = Some((gpu.clone(), native_shared.clone()));
        assert!(tables.register(
            &dev,
            heap_start,
            ViewHeapDesc { kind: 0, count: 64, flags: 1, nodes: 1 },
        ));
        let b = tables.bindless.as_ref().expect("bindless");
        (b.set, b.layout)
    };
    let srv_tex = make_rt(&dev, 64, 64, 1);
    srv_tex.image().unwrap().initialize();
    let srv_at = heap_start;
    unsafe {
        descriptors::shader_view(
            dev_raw,
            (&*srv_tex as *const Resource).cast_mut().cast(),
            ptr::null(),
            srv_at,
        );
    }
    {
        let mut views = ViewsAccess::new(&dev.views, true);
        let _ = views.meta_static(&dev, srv_at);
        views.flush_pending();
    }

    let rt_res = make_rt(&dev, 256, 256, 1);
    let rt_img = rt_res.image().unwrap();
    let rt = descriptors::Attachment::test_color(rt_res.clone()).expect("rt");

    let (gfx_a, _, _) =
        graphics::native::NativeDraw::test_bench_program(&dev, &rt, 10, 1).expect("gfx_a");
    let (gfx_b, _, _) =
        graphics::native::NativeDraw::test_bench_program(&dev, &rt, 11, 1).expect("gfx_b");
    let cs_words = minimal_compute_spirv();
    let cs_a = bindless::NativeCompute::test_from_spirv_with(
        gpu.clone(),
        layout,
        cs_words.clone(),
        None,
        16,
    );
    let _ = cs_a.pipeline().expect("cs_a");

    // --- Part 1: Real RX 580 multi-shader pass + compute timestamp verification ---
    let draw_a1 = graphics::native::NativeDraw::test_bench_draw(
        &dev,
        gfx_a.clone(),
        rt.clone(),
        set,
        layout,
        vec![1u32; 16],
        vec![srv_at],
    );
    let draw_a2 = graphics::native::NativeDraw::test_bench_draw(
        &dev,
        gfx_a.clone(),
        rt.clone(),
        set,
        layout,
        vec![2u32; 16],
        vec![srv_at],
    );
    let draw_b1 = graphics::native::NativeDraw::test_bench_draw(
        &dev,
        gfx_b.clone(),
        rt.clone(),
        set,
        layout,
        vec![3u32; 16],
        vec![srv_at],
    );
    let draw_b2 = graphics::native::NativeDraw::test_bench_draw(
        &dev,
        gfx_b.clone(),
        rt.clone(),
        set,
        layout,
        vec![4u32; 16],
        vec![srv_at],
    );
    let disp_a = NativeDispatch::test_with_reads(
        dev.clone(),
        cs_a.clone(),
        set,
        layout,
        vec![5u32; 16],
        vec![srv_at],
    );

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

    for dump in [0, 7] {
        let guard = TestGuard::install(Config {
            one_shot_streak: (dump == 0).then_some(4),
            every: 0,
            slow_ms: 0.0,
        });
        crate::live::set_for_test(crate::live::Id::FrameDump, dump);
        unsafe { d.reset_fences(&[fence]) }.expect("reset fence");
        // Streak 4 on frame 9 arms frame 10 for one-shot capture; so does a
        // new dump number.
        world_profile::on_present(9, 10, 4, true);

        let mut initialized = BTreeSet::new();
        let mut recording = Recording::new(
            d,
            cmd,
            vk::PipelineLayout::null(),
            vk::Pipeline::null(),
            vk::QueryPool::null(),
        );
        let mut snapshot = None;
        let submission = super::indirect::Submission {
            batch: 1,
            lane: 0,
            sequence: 10,
            cut: "bench",
        };
        let pass_draws = [&draw_a1, &draw_a2, &draw_b1, &draw_b2];
        let pass_indices = [0usize, 1, 2, 3];

        unsafe {
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .expect("begin");
            // Transition RT to GENERAL once so dynamic rendering is valid.
            rt_img.initialize_zero(cmd);
            initialized.insert(rt_img.image);

            let mut wp = BatchRecorder::begin(&gpu, d, cmd, 10).expect("armed for frame 10");
            let done_c = disp_a
                .record(d, cmd, &mut recording, &mut initialized, 10, None, Some(&native_shared), None)
                .expect("dispatch");
            wp.mark_shader(d, cmd, OpKind::Compute, disp_a.program_key(), disp_a.shader_name(), 1);
            let (pass_images, _mesh) = graphics::native::NativeDraw::record_pass_profiled(
                cmd,
                &mut recording,
                &mut initialized,
                10,
                &pass_draws,
                &pass_indices,
                &mut snapshot,
                submission,
                None,
                Some(&native_shared),
                Some(&mut wp),
            )
            .expect("record_pass_profiled");
            wp.close(d, cmd);
            d.end_command_buffer(cmd).expect("end");

            let pending = wp.finish();
            world_profile::note_submitted(10);
            let info = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            crate::copy_backing::submit(&gpu, &info, fence).expect("submit");
            d.wait_for_fences(&[fence], true, u64::MAX).expect("wait");
            drop((done_c, pass_images));

            pending.complete(101, 0.0);
            world_profile::on_present(10, 11, 5, true);
        }

        let reports = guard.take_reports();
        assert_eq!(reports.len(), 1, "one-shot frame 10 must emit 1 report");
        let lines = &reports[0];
        assert!(lines[0].contains("frame=10 trigger=one_shot batches=1"));
        assert!(
            lines
                .iter()
                .any(|l| l.contains("oldwolf world gpu top |") && l.contains(&gfx_a.name)),
            "multi-shader pass must report shader A ({}): {lines:#?}",
            gfx_a.name
        );
        assert!(
            lines
                .iter()
                .any(|l| l.contains("oldwolf world gpu top |") && l.contains(&gfx_b.name)),
            "multi-shader pass must report shader B ({}): {lines:#?}",
            gfx_b.name
        );
        assert!(
            lines
                .iter()
                .any(|l| l.contains("oldwolf world gpu top |") && l.contains(disp_a.shader_name())),
            "must report compute shader: {lines:#?}"
        );
        if dump != 0 {
            let path = crate::live::live_file_path().expect("live file").with_file_name("oldwolf-frame-dump-7.tsv");
            let text = std::fs::read_to_string(&path).expect("dump file");
            let _ = std::fs::remove_file(&path);
            println!("{text}");
            let rows: Vec<Vec<&str>> = text.lines().skip(1).map(|l| l.split('\t').collect()).collect();
            assert!(rows.iter().all(|r| r.len() == 16), "{text}");
            let find = |name: &str| rows.iter().find(|r| r[6] == name).unwrap_or_else(|| panic!("{name} in {text}"));
            let number = |row: &[&str], at: usize| row[at].parse::<u64>().expect("count");
            assert!(number(find(disp_a.shader_name()), 15) > 0, "compute invocations {text}");
            for name in [&gfx_a.name, &gfx_b.name] {
                let row = find(name);
                assert_eq!(row[5], "2", "draws of the run");
                assert!(number(row, 11) > 0, "vertex invocations {text}");
                assert!(row[8].contains(" c"), "scope {text}");
                assert_eq!(number(row, 15), 0, "no compute in a scope {text}");
            }
            assert!(rows.iter().any(|r| r[6] == "before scope"));
        }
    }
    crate::live::set_for_test(crate::live::Id::FrameDump, 0);

    // --- Part 2: Live-count RX 580 CPU overhead bench (OFF vs ON, 4 lanes, 126 submits) ---
    let mut gfx_progs = Vec::new();
    for v in 0..8u32 {
        let (p, _, _) =
            graphics::native::NativeDraw::test_bench_program(&dev, &rt, 20 + v, 1).expect("pso");
        gfx_progs.push(p);
    }
    let mut cs_progs = Vec::new();
    for _ in 0..8 {
        let p = bindless::NativeCompute::test_from_spirv_with(
            gpu.clone(),
            layout,
            cs_words.clone(),
            None,
            16,
        );
        let _ = p.pipeline().expect("cs");
        cs_progs.push(p);
    }
    let draws: Vec<graphics::native::NativeDraw> = (0..LIVE_DRAWS)
        .map(|i| {
            graphics::native::NativeDraw::test_bench_draw(
                &dev,
                gfx_progs[(i / 4) % gfx_progs.len()].clone(),
                rt.clone(),
                set,
                layout,
                vec![i as u32; 16],
                vec![srv_at],
            )
        })
        .collect();
    let dispatches: Vec<NativeDispatch> = (0..LIVE_DISPATCHES)
        .map(|i| {
            NativeDispatch::test_with_reads(
                dev.clone(),
                cs_progs[(i / 4) % cs_progs.len()].clone(),
                set,
                layout,
                vec![i as u32; 16],
                vec![srv_at],
            )
        })
        .collect();
    let mut pass_ranges = Vec::with_capacity(LIVE_PASSES);
    let mut cursor = 0usize;
    for p in 0..LIVE_PASSES {
        let rem_p = LIVE_PASSES - p;
        let rem_d = LIVE_DRAWS - cursor;
        let len = if p < 180 { 1 } else if rem_p == 1 { rem_d } else { (rem_d / rem_p).max(1) };
        pass_ranges.push(cursor..cursor + len);
        cursor += len;
    }

    let mut lane_pools = Vec::with_capacity(LIVE_LANES);
    let mut lane_cmds: Vec<Vec<vk::CommandBuffer>> = Vec::with_capacity(LIVE_LANES);
    let subs_per_lane = LIVE_SUBMITS.div_ceil(LIVE_LANES);
    for _ in 0..LIVE_LANES {
        let p = unsafe { d.create_command_pool(&pool_info, None) }.expect("lane pool");
        let a = vk::CommandBufferAllocateInfo::default()
            .command_pool(p)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(subs_per_lane as u32);
        let cbs = unsafe { d.allocate_command_buffers(&a) }.expect("lane cmds");
        lane_pools.push(p);
        lane_cmds.push(cbs);
    }

    let run_once = |armed: bool, iter: u64| -> (u64, u64) {
        let guard = TestGuard::install(Config {
            one_shot_streak: None,
            every: 0,
            slow_ms: if armed { 500.0 } else { 0.0 },
        });
        let barrier = Barrier::new(LIVE_LANES);
        let frame = 100 + iter;
        if armed {
            guard.arm_frame_for_bench(frame);
        }
        let t_wall = Instant::now();
        let lane_cpu: Vec<u64> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(LIVE_LANES);
            for lane in 0..LIVE_LANES {
                let b = &barrier;
                let cbs = &lane_cmds[lane];
                let gpu_ref = &gpu;
                let draws_ref = &draws;
                let disps_ref = &dispatches;
                let pr_ref = &pass_ranges;
                let ns_ref = &native_shared;
                let rt_handle = rt_img.image;
                handles.push(s.spawn(move || {
                    let d = &gpu_ref.device;
                    let mut pass_draws: Vec<&graphics::native::NativeDraw> = Vec::new();
                    let mut pass_indices: Vec<usize> = Vec::new();
                    let mut snapshot = None;
                    let submission = super::indirect::Submission {
                        batch: 1,
                        lane,
                        sequence: frame,
                        cut: "bench",
                    };
                    let mut pendings = Vec::with_capacity(subs_per_lane);
                    b.wait();
                    let t0 = Instant::now();
                    for sub_idx in 0..LIVE_SUBMITS {
                        if sub_idx % LIVE_LANES != lane {
                            continue;
                        }
                        let local = sub_idx / LIVE_LANES;
                        let cmd = cbs[local];
                        let d_start = sub_idx * LIVE_DISPATCHES / LIVE_SUBMITS;
                        let d_end = (sub_idx + 1) * LIVE_DISPATCHES / LIVE_SUBMITS;
                        let p_start = sub_idx * LIVE_PASSES / LIVE_SUBMITS;
                        let p_end = (sub_idx + 1) * LIVE_PASSES / LIVE_SUBMITS;
                        let mut initialized = BTreeSet::new();
                        initialized.insert(rt_handle);
                        let mut recording = Recording::new(
                            d,
                            cmd,
                            vk::PipelineLayout::null(),
                            vk::Pipeline::null(),
                            vk::QueryPool::null(),
                        );
                        unsafe {
                            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                                .expect("reset");
                            d.begin_command_buffer(
                                cmd,
                                &vk::CommandBufferBeginInfo::default()
                                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                            )
                            .expect("begin");
                            let mut wp = BatchRecorder::begin(gpu_ref, d, cmd, frame);
                            for di in d_start..d_end {
                                let disp = &disps_ref[di];
                                let _ = disp
                                    .record(d, cmd, &mut recording, &mut initialized, frame, None, Some(ns_ref), None)
                                    .expect("disp");
                                if let Some(wp) = &mut wp {
                                    wp.mark_shader(
                                        d,
                                        cmd,
                                        OpKind::Compute,
                                        disp.program_key(),
                                        disp.shader_name(),
                                        1,
                                    );
                                }
                            }
                            for pi in p_start..p_end {
                                pass_draws.clear();
                                pass_indices.clear();
                                for idx in pr_ref[pi].clone() {
                                    pass_draws.push(&draws_ref[idx]);
                                    pass_indices.push(idx);
                                }
                                let _ = graphics::native::NativeDraw::record_pass_profiled(
                                    cmd,
                                    &mut recording,
                                    &mut initialized,
                                    frame,
                                    &pass_draws,
                                    &pass_indices,
                                    &mut snapshot,
                                    submission,
                                    None,
                                    Some(ns_ref),
                                    wp.as_mut(),
                                )
                                .expect("pass");
                            }
                            d.end_command_buffer(cmd).expect("end");
                            if let Some(wp) = wp {
                                pendings.push(wp.finish());
                            }
                        }
                    }
                    let cpu_ns = t0.elapsed().as_nanos() as u64;
                    for p in pendings {
                        p.recycle_unsubmitted();
                    }
                    cpu_ns
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let wall_ns = t_wall.elapsed().as_nanos() as u64;
        let sum_cpu_ns: u64 = lane_cpu.into_iter().sum();
        (wall_ns, sum_cpu_ns)
    };

    // Warm up query pools, caches, and one-time log counters before alternating A/B.
    let _ = run_once(false, 0);
    let _ = run_once(true, 1);
    let _ = run_once(false, 2);
    let _ = run_once(true, 3);
    let mut off_wall_s = Vec::with_capacity(9);
    let mut off_cpu_s = Vec::with_capacity(9);
    let mut on_wall_s = Vec::with_capacity(9);
    let mut on_cpu_s = Vec::with_capacity(9);
    for i in 0..9u64 {
        let (ow, oc) = run_once(false, 10 + i * 2);
        let (nw, nc) = run_once(true, 11 + i * 2);
        off_wall_s.push(ow);
        off_cpu_s.push(oc);
        on_wall_s.push(nw);
        on_cpu_s.push(nc);
    }
    let (off_wall, off_cpu) = (median_ms(off_wall_s), median_ms(off_cpu_s));
    let (on_wall, on_cpu) = (median_ms(on_wall_s), median_ms(on_cpu_s));
    eprintln!(
        "OW-TOOL-1 world profile RX 580 overhead (2640 draws / 320 passes / 2600 dispatches / 126 submits, 4 lanes):"
    );
    eprintln!("  OFF : wall={off_wall:.3}ms  sum_cpu={off_cpu:.3}ms");
    eprintln!(
        "  ON  : wall={on_wall:.3}ms  sum_cpu={on_cpu:.3}ms  (delta wall={:+.3}ms, sum_cpu={:+.3}ms)",
        on_wall - off_wall,
        on_cpu - off_cpu
    );

    unsafe {
        for p in lane_pools {
            d.destroy_command_pool(p, None);
        }
        d.destroy_fence(fence, None);
        d.destroy_command_pool(cmd_pool, None);
    }
}
