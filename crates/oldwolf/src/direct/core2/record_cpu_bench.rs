//! Offline CPU benchmark for core2 deferred-draw recording (`deferred draw ->
//! discover_shared_fused -> DrawPool::prepare_one -> Body::record -> vkCmd*`)
//! configured to match `paket-dev238\GoldWolf\data\live.txt` and frame 21881
//! (`4,240` draws across `106` segments, ~`124` passes, `~1,776` pass snaps,
//! `~4,174` root snaps, `~42,400` descriptor syncs, 70% indexed + 30% mesh).
//!
//! Never calls `vkQueueSubmit`: pure CPU recording + driver `vkCmd*` path.
//!
//! Run:
//! `cargo test -p oldwolf --bin oldwolf -- record_cpu_bench::bench_recorder_deferred_draws --ignored --nocapture`

use std::{
    collections::BTreeSet,
    ptr,
    time::Instant,
};

use anyhow::Result;
use ash::vk;

use crate::{
    com::{self, Ref, This},
    live::{self, Id as LiveId, Source},
    spirv::{
        lower::PushWord,
        mesh::vertex::{MeshDescriptor, MeshMeta, MeshSelection},
    },
};
use victory_shader::native::RootType;

use super::{
    Body, Handles, Recorder,
    super::{
        Core,
        super::{
            Command, Device, HeapProperties, RecordedList, Resource, ResourceDesc, ViewHeapDesc,
            descriptors::{self, Attachment, BatchImages},
            graphics::native::{NativeDraw, StageUse, deferred::ListDraws},
            held::ForCommands,
            record_bench::{make_bench_device, make_buf, make_rt},
            root,
        },
    },
};

pub(in crate::direct) mod bench_split {
    use std::{
        cell::{Cell, RefCell},
        time::Instant,
    };

    #[derive(Clone, Copy, Debug)]
    #[repr(usize)]
    pub(in crate::direct) enum Part {
        FillAndAdmit = 0,
        ResolvePush = 1,
        TableUsesSync = 2,
        DynamicAndMesh = 3,
        DiscoverTail = 4,
        VkBeginEnd = 5,
        PassGroup = 6,
        PassPrepImages = 7,
        PassMeshPrep = 8,
        VkEmit = 9,
        Cleanup = 10,
        SegmentBegin = 11,
        SegmentMiddle = 12,
        SegmentEnd = 13,
        Settle = 14,
        DiscoverWhole = 15,
        BodyWhole = 16,
    }

    pub(in crate::direct) const COUNT: usize = 17;
    pub(in crate::direct) const NAMES: [&str; COUNT] = [
        "prepare_fill_admit",
        "prepare_resolve_push",
        "prepare_table_sync",
        "prepare_dyn_mesh",
        "discover_tail",
        "vk_begin_end",
        "pass_group",
        "pass_prep_images",
        "pass_mesh_prep",
        "vk_emit",
        "cleanup",
        "segment_begin",
        "segment_middle",
        "segment_end",
        "settle",
        "discover",
        "body",
    ];

    thread_local! {
        static ACTIVE: Cell<bool> = const { Cell::new(false) };
        static NS: RefCell<[u64; COUNT]> = const { RefCell::new([0; COUNT]) };
    }

    pub(in crate::direct) struct Span {
        part: Part,
        start: Instant,
    }

    impl Drop for Span {
        #[inline]
        fn drop(&mut self) {
            let dt = self.start.elapsed().as_nanos() as u64;
            NS.with(|c| c.borrow_mut()[self.part as usize] += dt);
        }
    }

    #[inline]
    pub(in crate::direct) fn enter(part: Part) -> Option<Span> {
        if ACTIVE.with(Cell::get) {
            Some(Span { part, start: Instant::now() })
        } else {
            None
        }
    }

    pub(in crate::direct) fn begin_frame() {
        NS.with(|c| *c.borrow_mut() = [0; COUNT]);
        ACTIVE.with(|a| a.set(true));
    }

    pub(in crate::direct) fn end_frame() -> [u64; COUNT] {
        ACTIVE.with(|a| a.set(false));
        NS.with(|c| *c.borrow())
    }
}

pub(super) struct LiveGuard {
    saved: Vec<(LiveId, i64)>,
}

impl LiveGuard {
    pub(super) fn apply_live_txt(extra: &[(LiveId, i64)]) -> Self {
        let base: &[(LiveId, i64)] = &[
            (LiveId::Core2DeferDraws, 1),
            (LiveId::Core2TitleSync, 1),
            (LiveId::Core2FastSlots, 1),
            (LiveId::Core2SlotPages, 1),
            (LiveId::Core2SlotMasks, 1),
            (LiveId::Core2SpanFirst, 1),
            (LiveId::Core2SpanRows, 1),
            (LiveId::Core2SpanTable, 1),
            (LiveId::Core2SpanKeep, 1),
            (LiveId::Core2ViewLists, 1),
            (LiveId::Core2TablesOnce, 1),
            (LiveId::Core2TablesGroup, 1),
            (LiveId::Core2LightSlots, 1),
            (LiveId::Core2SlotLane, 0),
            (LiveId::Core2BufferLane, 1),
            (LiveId::PlainSlots, 1),
            (LiveId::SlotsInPlace, 1),
            (LiveId::SlotsHold, 1),
            (LiveId::SettleTogether, 1),
            (LiveId::TablesKept, 1),
            (LiveId::DrawChecksOnce, 1),
            (LiveId::UnifiedPass, 1),
            (LiveId::GroupDraws, 3),
            (LiveId::RootResolveCache, 1),
            (LiveId::FastDiscovery, 1),
            (LiveId::FastDispatchPrep, 1),
            (LiveId::PipeBreak, 5),
            (LiveId::ListSpares, 1),
            (LiveId::ElideRedundantSync, 1),
            (LiveId::ClearBatch, 1),
            (LiveId::SegmentEndLight, 1),
            (LiveId::MeshPrepShort, 1),
            (LiveId::SyncElideDisjoint, 0),
            (LiveId::SyncLaneFastFresh, 0),
            (LiveId::Core2PlainImages, 0),
            (LiveId::Core2ReuseCount, 0),
            (LiveId::FrameUses, 0),
        ];
        let mut saved = Vec::with_capacity(base.len() + extra.len());
        for &(id, val) in base.iter().chain(extra.iter()) {
            if !saved.iter().any(|(k, _)| *k == id) {
                saved.push((id, live::int(id)));
            }
            let _ = live::request(id, val, Source::Code);
        }
        live::frame_boundary();
        Self { saved }
    }
}

impl Drop for LiveGuard {
    fn drop(&mut self) {
        for &(id, val) in &self.saved {
            let _ = live::request(id, val, Source::Code);
        }
        live::frame_boundary();
    }
}

pub(super) fn make_depth_rt(dev: &Ref<Device>, width: u64, height: u32) -> Ref<Resource> {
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
        format: 20,
        sample_count: 1,
        sample_quality: 0,
        layout: 0,
        flags: 2,
    };
    let hr = unsafe {
        crate::direct::create_committed(
            dev_raw,
            &heap,
            0,
            &desc,
            0,
            ptr::null(),
            &crate::direct::RESOURCE,
            &mut ptr,
        )
    };
    assert_eq!(hr, com::OK, "create_committed depth");
    let res = unsafe { Ref::<Resource>::borrow_raw(ptr) }.expect("depth ref");
    unsafe { com::release::<Resource>(ptr) };
    res
}

fn build_stages(dynamic_ps: bool) -> (Vec<StageUse>, Vec<bool>, u32) {
    // VS stage: 4 root constants (slot 0, dwords 0..4), 1 root CBV (slot 1, lo/hi),
    // 1 root SRV (slot 2, lo/hi), 1 descriptor table (slot 3 -> index 0).
    let vs_push = vec![
        PushWord { index: 0, root: RootType::Constants, slot: 0, dword: 0, offset: 0 },
        PushWord { index: 1, root: RootType::Constants, slot: 0, dword: 1, offset: 0 },
        PushWord { index: 2, root: RootType::Constants, slot: 0, dword: 2, offset: 0 },
        PushWord { index: 3, root: RootType::Constants, slot: 0, dword: 3, offset: 0 },
        PushWord { index: 4, root: RootType::Descriptor, slot: 1, dword: 0, offset: 0 },
        PushWord { index: 5, root: RootType::Descriptor, slot: 1, dword: 1, offset: 0 },
        PushWord { index: 6, root: RootType::Descriptor, slot: 2, dword: 0, offset: 0 },
        PushWord { index: 7, root: RootType::Descriptor, slot: 2, dword: 1, offset: 0 },
        PushWord { index: 8, root: RootType::Table, slot: 3, dword: 0, offset: 0 },
    ];
    let vs_table_uses = vec![(8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5)];
    // PS stage: 4 root constants (slot 0, dwords 4..8), 1 descriptor table (slot 4 -> index 9).
    let ps_push = vec![
        PushWord { index: 9, root: RootType::Constants, slot: 0, dword: 4, offset: 0 },
        PushWord { index: 10, root: RootType::Constants, slot: 0, dword: 5, offset: 0 },
        PushWord { index: 11, root: RootType::Constants, slot: 0, dword: 6, offset: 0 },
        PushWord { index: 12, root: RootType::Constants, slot: 0, dword: 7, offset: 0 },
        PushWord { index: 13, root: RootType::Table, slot: 4, dword: 0, offset: 0 },
    ];
    let ps_table_uses = vec![
        (13, 0), (13, 1), (13, 2), (13, 3),
        (13, 4), (13, 5), (13, 6), (13, 7),
    ];
    (
        vec![
            StageUse { push: vs_push, base: 0, table_uses: vs_table_uses },
            StageUse { push: ps_push, base: 0, table_uses: ps_table_uses },
        ],
        vec![false, dynamic_ps],
        16,
    )
}

pub(super) fn median_f64(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

const SEGMENTS: usize = 106;
const DRAWS_PER_SEG: usize = 40;
const TOTAL_DRAWS: usize = SEGMENTS * DRAWS_PER_SEG; // 4,240 (frame 21881 = 4,243)
const HEAP_SLOTS: u32 = 16_384;

pub(super) struct CoreMemGuard {
    prev_core2: Option<bool>,
    prev_mem: bool,
}

impl CoreMemGuard {
    pub(super) fn enter() -> Self {
        let prev_core2 = super::super::TEST.with(std::cell::Cell::get);
        let prev_mem = crate::guest::core_memory::tests::FORCE.with(std::cell::Cell::get);
        super::super::TEST.with(|c| c.set(Some(true)));
        crate::guest::core_memory::tests::FORCE.with(|c| c.set(true));
        Self { prev_core2, prev_mem }
    }
}

impl Drop for CoreMemGuard {
    fn drop(&mut self) {
        super::super::TEST.with(|c| c.set(self.prev_core2));
        crate::guest::core_memory::tests::FORCE.with(|c| c.set(self.prev_mem));
    }
}

#[test]
#[ignore = "CPU, timing"]
fn bench_recorder_deferred_draws() -> Result<()> {
    run_bench(None)
}

#[test]
#[ignore = "CPU, timing"]
fn bench_abba_root_spans_ro() -> Result<()> {
    run_bench(Some(LiveId::RootSpansRo))
}

#[test]
#[ignore = "CPU, timing"]
fn bench_abba_group_draws_fast() -> Result<()> {
    run_bench(Some(LiveId::GroupDrawsFast))
}

fn run_bench(abba_switch: Option<LiveId>) -> Result<()> {
    let _core_mem = CoreMemGuard::enter();
    let _live = LiveGuard::apply_live_txt(&[]);
    let dev = make_bench_device();
    let dev_raw: This = (&*dev as *const Device).cast_mut().cast();
    let gpu = &dev.gpu;
    let d = &gpu.device;

    // 1. Register a 16,384-slot shader-visible descriptor heap.
    let mut heap_mem = vec![0u8; HEAP_SLOTS as usize * 32];
    let heap_start = heap_mem.as_mut_ptr() as u64;
    let native_shared = dev.native_queue.lock().unwrap().native.clone();
    {
        let mut tables = dev.views.lock().unwrap();
        tables.native_setup = Some((gpu.clone(), native_shared.clone()));
        assert!(tables.register(
            &dev,
            heap_start,
            ViewHeapDesc { kind: 0, count: HEAP_SLOTS, flags: 1, nodes: 1 },
        ));
    }

    // 2. Populate realistic SRV images, CBV buffers, SRV buffers, and mesh topology buffers.
    let mut srv_textures = Vec::new();
    let mut buffers = Vec::new();
    let mut buf_vas = Vec::new();
    let mut cbv_templates: Vec<[u8; 32]> = Vec::new();
    let mut srv_img_templates: Vec<[u8; 32]> = Vec::new();
    let mut topo_template = [0u8; 32];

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
        let off = i as usize * 32;
        srv_img_templates.push(heap_mem[off..off + 32].try_into().unwrap());
        srv_textures.push(tex);
    }

    // 4 large 4 MiB arena buffers sliced into 256 x 4 KiB sub-ranges (matching real
    // sub-allocated ring/arena buffers so `Spans` hits with no_span=0 like frame 21881).
    let mut big_buffers = Vec::new();
    for b in 0..4u32 {
        let buf = make_buf(&dev, 4 << 20);
        if let Some(mem) = buf.buffer().and_then(|bv| bv.backing.mapping()) {
            unsafe {
                for slice in 0..64usize {
                    let p = mem.as_ptr().cast::<u8>().add(slice * 4096).cast::<u32>();
                    p.write_unaligned(4);
                }
            }
        }
        let base_va = unsafe { crate::direct::gpu_address((&*buf as *const Resource).cast_mut().cast()) };
        for s in 0..64u32 {
            let i = b * 64 + s;
            let va = base_va + u64::from(s) * 4096;
            if i < 64 {
                let at = heap_start + u64::from(32 + i) * 32;
                let cbv = [va as u32, (va >> 32) as u32, 4096u32];
                unsafe { descriptors::constant(dev_raw, cbv.as_ptr(), at) };
                let off = (32 + i) as usize * 32;
                cbv_templates.push(heap_mem[off..off + 32].try_into().unwrap());
            }
            if i == 0 {
                let at = heap_start + 96u64 * 32;
                let mut srv_desc = [0u32; 10];
                srv_desc[0] = 0;
                srv_desc[1] = 1;
                srv_desc[2] = 5768;
                srv_desc[6] = 1024;
                srv_desc[7] = 4;
                unsafe {
                    descriptors::shader_view(
                        dev_raw,
                        (&*buf as *const Resource).cast_mut().cast(),
                        &srv_desc,
                        at,
                    );
                }
                let off = 96 * 32;
                topo_template.copy_from_slice(&heap_mem[off..off + 32]);
                assert_ne!(topo_template, [0u8; 32], "topology SRV descriptor must be populated");
            }
            buf_vas.push(va);
        }
        big_buffers.push(buf);
    }
    buffers.extend(big_buffers);

    // Populate the 16,384-slot heap in 16-slot tables:
    //   [0..4] = CBV, [4] = mesh topology buffer SRV, [5..16] = SRV images / CBVs.
    for slot in 0..HEAP_SLOTS as usize {
        let local = slot % 16;
        let bytes = if local < 4 {
            cbv_templates[(slot / 16 + local) % cbv_templates.len()]
        } else if local == 4 {
            topo_template
        } else if local < 12 {
            srv_img_templates[(slot / 16 + local) % srv_img_templates.len()]
        } else {
            cbv_templates[(slot / 16 + local) % cbv_templates.len()]
        };
        heap_mem[slot * 32..(slot + 1) * 32].copy_from_slice(&bytes);
    }

    // 3. Create render targets (color + depth), root signature, and 16 realistic pipelines:
    //    12 indexed (2 cull modes, 3 with dynamic PS tables) + 4 mesh (MeshSelection::Direct).
    let rt_a_res = make_rt(&dev, 1280, 720, 1);
    rt_a_res.image().unwrap().initialize();
    let rt_a = Attachment::test_color(rt_a_res.clone())?;
    let rt_b_res = make_rt(&dev, 1280, 720, 1);
    rt_b_res.image().unwrap().initialize();
    let rt_b = Attachment::test_color(rt_b_res.clone())?;
    let dsv_res = make_depth_rt(&dev, 1280, 720);
    dsv_res.image().unwrap().initialize();
    let dsv = Attachment::test_depth(dsv_res.clone())?;

    let sig = root::Signature::test_bench_signature(&dev);

    let mut indexed_progs = Vec::new();
    for v in 0..12u32 {
        let (stages, dynamic, push_dwords) = build_stages(v % 4 == 0);
        let cull = if v % 3 == 0 { 2 } else { 1 };
        let (prog, _, _) = NativeDraw::test_bench_program_with_stages(
            &dev,
            &rt_a,
            Some(&dsv),
            v,
            cull,
            stages,
            dynamic,
            push_dwords,
            vec![0, 1],
            None,
        )?;
        indexed_progs.push(prog);
    }
    let mesh_meta = MeshMeta {
        topology: MeshDescriptor::Table { slot: 3, byte_offset: 4 * 32 },
        selection: MeshSelection::Direct,
    };
    let mut mesh_progs = Vec::new();
    for v in 0..4u32 {
        let (stages, dynamic, push_dwords) = build_stages(v == 0);
        let (prog, _, _) = NativeDraw::test_bench_program_with_stages(
            &dev,
            &rt_a,
            Some(&dsv),
            100 + v,
            1,
            stages,
            dynamic,
            push_dwords,
            Vec::new(),
            Some(mesh_meta),
        )?;
        mesh_progs.push(prog);
    }

    // Shared vertex/index buffers for indexed draws.
    let vb0 = buffers[0].buffer().expect("vb0").backing.clone();
    let vb1 = buffers[1].buffer().expect("vb1").backing.clone();
    let ib = buffers[2].buffer().expect("ib").backing.clone();
    let vbs = [
        (0u32, vb0.clone(), buf_vas[0], 0u64, 4096u64, 32u64),
        (1u32, vb1.clone(), buf_vas[1], 0u64, 4096u64, 16u64),
    ];

    // 4. Build 106 RecordedLists (segments) x 40 deferred draws = 4,240 draws:
    //    ~17 PassSnaps/segment (~1,802 total vs 1,776 live),
    //    ~39 RootSnaps/segment (~4,134 total vs 4,174 live),
    //    ~1.2 render passes/segment (~127 passes vs 124 live),
    //    70% indexed + 30% mesh.
    let extent = vk::Extent2D { width: 1280, height: 720 };
    let heaps = [heap_start, 0];
    let mut lists: Vec<RecordedList> = Vec::with_capacity(SEGMENTS);
    let mut total_pass_snaps = 0usize;
    let mut total_root_snaps = 0usize;
    let mut total_mesh = 0usize;
    let mut total_indexed = 0usize;

    for seg in 0..SEGMENTS {
        let mut deferred = ListDraws::default();
        deferred.test_set_device(&dev);
        let mut commands = Vec::with_capacity(DRAWS_PER_SEG);
        let mut cur_pass = 0u32;
        let mut cur_root = 0u32;
        // Split every 5th segment into 2 render passes (rt_a -> rt_b) -> ~127 passes total.
        let split_at = if seg % 5 == 0 { DRAWS_PER_SEG / 2 } else { DRAWS_PER_SEG };

        for i in 0..DRAWS_PER_SEG {
            let global_draw = seg * DRAWS_PER_SEG + i;
            let use_rt_b = i >= split_at;
            // New PassSnap every ~2.35 draws (plus at pass split) -> ~1,780 PassSnaps/frame.
            if i == 0 || i == split_at || (global_draw % 7) < 3 {
                let color = if use_rt_b { rt_b.clone() } else { rt_a.clone() };
                cur_pass = deferred.test_add_pass(color, Some(dsv.clone()), extent, heaps);
                total_pass_snaps += 1;
            }
            // New RootSnap on 98.4% of draws (4,174 / 4,243).
            if i == 0 || (global_draw % 64) != 63 {
                let tbl_idx = (global_draw * 16) % (HEAP_SLOTS as usize - 16);
                let vs_table = heap_start + (tbl_idx as u64) * 32;
                let ps_table = heap_start + ((tbl_idx + 8) as u64) * 32;
                let consts = [
                    global_draw as u32,
                    seg as u32,
                    i as u32,
                    0x3f80_0000,
                    (global_draw ^ 0x55aa) as u32,
                    1,
                    2,
                    3,
                ];
                let cbv_addr = buf_vas[(global_draw * 3) % buf_vas.len()];
                let srv_addr = buf_vas[(global_draw * 3 + 1) % buf_vas.len()];
                cur_root = deferred.test_add_root(&sig, &consts, cbv_addr, srv_addr, vs_table, ps_table);
                total_root_snaps += 1;
            }

            let is_mesh = (i % 10) >= 7; // 30% mesh, 70% indexed
            let draw_idx = if is_mesh {
                total_mesh += 1;
                let prog = mesh_progs[(i / 2) % mesh_progs.len()].clone();
                deferred.test_add_mesh_draw(prog, cur_pass, cur_root, extent, true, 4)
            } else {
                total_indexed += 1;
                let prog = indexed_progs[(i / 2) % indexed_progs.len()].clone();
                deferred.test_add_indexed_draw(
                    prog,
                    cur_pass,
                    cur_root,
                    extent,
                    true,
                    &vbs,
                    (ib.clone(), buf_vas[2], 0, 4096),
                    36,
                )
            };
            commands.push(Command::DeferredDraw(draw_idx));
        }
        lists.push(RecordedList {
            commands,
            deferred,
            labels: Vec::new(),
            waits: Vec::new(),
            origin_list: seg,
            label_trace_id: None,
            _uploads: Vec::new(),
            _held: ForCommands::default(),
        });
    }

    // 5. Create Core2 + Recorder + Vulkan recording command pool/buffer/queries (NO vkQueueSubmit!).
    let core = Core::new(&dev)?;
    let mut recorder = Recorder::new(&core.shared);
    let pool = unsafe {
        d.create_command_pool(
            &vk::CommandPoolCreateInfo::default()
                .queue_family_index(gpu.family)
                .flags(vk::CommandPoolCreateFlags::TRANSIENT),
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
    let times = unsafe {
        d.create_query_pool(
            &vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(64),
            None,
        )?
    };

    // Mutate ~10 descriptors per draw (~10,240 unique slots rotated across the heap per frame,
    // matching frame 21881's synced ~43k / settled descriptor churn).
    let mutate_descriptors = |heap: &mut [u8], frame_no: u64| {
        let shift = (frame_no as usize) % cbv_templates.len();
        let img_shift = (frame_no as usize) % srv_img_templates.len();
        // Touch 10 slots out of every 16-slot block across the 16,384-slot heap (= 10,240 slots).
        for block in 0..(HEAP_SLOTS as usize / 16) {
            let base = block * 16;
            for local in 0..4 {
                let s = base + local;
                let t = &cbv_templates[(block + local + shift) % cbv_templates.len()];
                heap[s * 32..(s + 1) * 32].copy_from_slice(t);
            }
            for local in 5..11 {
                let s = base + local;
                let t = &srv_img_templates[(block + local + img_shift) % srv_img_templates.len()];
                heap[s * 32..(s + 1) * 32].copy_from_slice(t);
            }
        }
    };

    let mut run_frame = |frame_no: u64, heap: &mut [u8]| -> Result<(u64, u64, u64, [u64; bench_split::COUNT], u64, u32, u32, usize)> {
        mutate_descriptors(heap, frame_no);
        let synced_before = core.shared.stats.synced.load(std::sync::atomic::Ordering::Relaxed);
        bench_split::begin_frame();
        let t_frame = Instant::now();
        let mut discover_ns = 0u64;
        let mut body_ns = 0u64;
        let mut rec_draws = 0u32;
        let mut rec_meshes = 0u32;
        let mut rec_skipped = 0usize;

        for (seg_idx, list) in lists.iter().enumerate() {
            let _guard = super::super::super::bindless::RecordingGuard::new();
            let _defer = super::super::super::bindless::ScopedDeferRecordFlush::enter();
            let _deferred = super::super::refresh::Deferring::enter();
            let _waits = super::super::waits::Recording::enter();
            let raw: Vec<(&RecordedList, &Command)> =
                list.commands.iter().map(|c| (list, c)).collect();
            recorder.scratch.clear();
            recorder.draw_pool.begin(raw.len());
            let mut images = BatchImages::new(descriptors::reuse_ready_images());
            let mut copies = crate::copy_backing::Batch::default();
            let mut skip = BTreeSet::new();

            let t_disc = Instant::now();
            let shared_records = recorder.discover_shared_fused(
                &raw,
                frame_no,
                &mut images,
                &mut copies,
                &mut skip,
                false,
            )?;
            discover_ns += t_disc.elapsed().as_nanos() as u64;
            rec_skipped += skip.len();
            let segment_buffers = recorder.segment_holds.take_buffers();
            let commands_vec: Vec<&Command> = raw
                .iter()
                .enumerate()
                .map(|(i, &(_, c))| recorder.draw_pool.command_or(i, c))
                .collect();

            let mut body = Body {
                stats: &core.shared.stats,
                lane: 0,
                number: frame_no * 1000 + seg_idx as u64,
                cut: "bench",
                frame: frame_no,
                cached_images: super::super::super::batch_image_cache_on().then_some(&images),
                cached_records: shared_records.as_ref(),
                slot: Handles { pool, cmd, timestamps: times },
                trace: super::super::super::checkpoints::Trace::new_for(false),
                profile: None,
                mesh_indirect: None,
                feeds: false,
                ends_at_store: false,
                written: Vec::new(),
                has_native: false,
                native: Vec::new(),
                dispatched: Vec::new(),
                drawn: Vec::new(),
                title_writes: Vec::new(),
                memory_writes: Vec::new(),
                story: Vec::new(),
                host_ops: Vec::new(),
                views: Vec::new(),
                buffers: segment_buffers,
                export_targets: Vec::new(),
                exported: false,
                writebacks: Vec::new(),
                times: 0,
                draws: 0,
                mesh_draws: 0,
                dispatches: 0,
            };
            recorder.recording.reset_for(
                cmd,
                vk::PipelineLayout::null(),
                vk::Pipeline::null(),
                vk::QueryPool::null(),
            );
            recorder.recording.copies = copies;
            let t_body = Instant::now();
            let _used = unsafe {
                body.record(
                    recorder.owner,
                    &mut recorder.recording,
                    &mut recorder.scratch,
                    &commands_vec,
                    &skip,
                )?
            };
            body_ns += t_body.elapsed().as_nanos() as u64;
            rec_draws += body.draws;
            rec_meshes += body.mesh_draws;
            let _t_clean = bench_split::enter(bench_split::Part::Cleanup);
            drop(commands_vec);
            drop(body);
            recorder.reset_draw_pool();
        }

        let wall_ns = t_frame.elapsed().as_nanos() as u64;
        let parts = bench_split::end_frame();
        let synced_delta = core.shared.stats.synced.load(std::sync::atomic::Ordering::Relaxed) - synced_before;
        Ok((wall_ns, discover_ns, body_ns, parts, synced_delta, rec_draws, rec_meshes, rec_skipped))
    };

    // Warmup 2 frames, then measure.
    for w in 1..=2u64 {
        let _ = run_frame(w, &mut heap_mem)?;
    }

    if let Some(sw) = abba_switch {
        let set_sw = |val: i64| {
            let _ = live::request(sw, val, Source::Code);
            live::frame_boundary();
        };
        // Warmup ON as well.
        set_sw(1);
        let _ = run_frame(3, &mut heap_mem)?;
        set_sw(0);

        const ABBA_ROUNDS: usize = 6;
        let mut off_wall = Vec::with_capacity(ABBA_ROUNDS * 2);
        let mut on_wall = Vec::with_capacity(ABBA_ROUNDS * 2);
        let mut off_parts: [Vec<f64>; bench_split::COUNT] = std::array::from_fn(|_| Vec::with_capacity(ABBA_ROUNDS * 2));
        let mut on_parts: [Vec<f64>; bench_split::COUNT] = std::array::from_fn(|_| Vec::with_capacity(ABBA_ROUNDS * 2));
        let mut frame_no = 10u64;
        for _ in 0..ABBA_ROUNDS {
            for &val in &[0i64, 1, 1, 0] {
                set_sw(val);
                let (wall_ns, _d, _b, parts, _s, rd, rm, sk) = run_frame(frame_no, &mut heap_mem)?;
                assert_eq!(rd, TOTAL_DRAWS as u32);
                assert_eq!(rm, total_mesh as u32);
                assert_eq!(sk, 0);
                frame_no += 1;
                let us = wall_ns as f64 / (TOTAL_DRAWS as f64 * 1_000.0);
                if val == 0 {
                    off_wall.push(us);
                    for p in 0..bench_split::COUNT {
                        off_parts[p].push(parts[p] as f64 / (TOTAL_DRAWS as f64 * 1_000.0));
                    }
                } else {
                    on_wall.push(us);
                    for p in 0..bench_split::COUNT {
                        on_parts[p].push(parts[p] as f64 / (TOTAL_DRAWS as f64 * 1_000.0));
                    }
                }
            }
        }
        set_sw(0);
        let off_m = median_f64(off_wall);
        let on_m = median_f64(on_wall);
        let save_us = off_m - on_m;
        let save_pct = save_us * 100.0 / off_m;
        println!(
            "\n=== ABBA {} (old/new/new/old x {ABBA_ROUNDS} = {} samples each, draws={TOTAL_DRAWS}) ===",
            live::def(sw).name,
            ABBA_ROUNDS * 2,
        );
        println!(
            "  TOTAL: OFF={off_m:.3} us/draw -> ON={on_m:.3} us/draw | delta={:+.3} us/draw ({:+.2}%)",
            -save_us, -save_pct
        );
        println!("  {:<24} {:>9} {:>9} {:>9}", "part", "off_us", "on_us", "delta_us");
        for p in 0..bench_split::COUNT {
            let a = median_f64(off_parts[p].clone());
            let b = median_f64(on_parts[p].clone());
            println!("  {:<24} {:>9.3} {:>9.3} {:>+9.3}", bench_split::NAMES[p], a, b, b - a);
        }
    } else {
    const ROUNDS: usize = 7;
    let mut wall_us_per_draw = Vec::with_capacity(ROUNDS);
    let mut disc_us_per_draw = Vec::with_capacity(ROUNDS);
    let mut body_us_per_draw = Vec::with_capacity(ROUNDS);
    let mut part_us_per_draw: [Vec<f64>; bench_split::COUNT] = std::array::from_fn(|_| Vec::with_capacity(ROUNDS));
    let mut last_synced = 0u64;
    let mut last_draws = 0u32;
    let mut last_meshes = 0u32;
    let mut last_skipped = 0usize;
    for r in 0..ROUNDS {
        let (wall_ns, d_ns, b_ns, parts, synced, rd, rm, sk) = run_frame(10 + r as u64, &mut heap_mem)?;
        last_synced = synced;
        last_draws = rd;
        last_meshes = rm;
        last_skipped = sk;
        wall_us_per_draw.push(wall_ns as f64 / (TOTAL_DRAWS as f64 * 1_000.0));
        disc_us_per_draw.push(d_ns as f64 / (TOTAL_DRAWS as f64 * 1_000.0));
        body_us_per_draw.push(b_ns as f64 / (TOTAL_DRAWS as f64 * 1_000.0));
        for p in 0..bench_split::COUNT {
            part_us_per_draw[p].push(parts[p] as f64 / (TOTAL_DRAWS as f64 * 1_000.0));
        }
    }

    let total_med = median_f64(wall_us_per_draw);
    let disc_med = median_f64(disc_us_per_draw);
    let body_med = median_f64(body_us_per_draw);
    let part_meds: [f64; bench_split::COUNT] = std::array::from_fn(|p| median_f64(part_us_per_draw[p].clone()));
    let disc_sub: f64 = part_meds[0..=4].iter().sum();
    let body_sub: f64 = part_meds[5..=9].iter().sum();
    let disc_other = (disc_med - disc_sub).max(0.0);
    let body_other = (body_med - body_sub).max(0.0);

    println!(
        "\n=== RECORDER CPU BENCH (draws={TOTAL_DRAWS} recorded={last_draws} meshes={last_meshes} skipped={last_skipped} indexed={total_indexed} mesh_in={total_mesh} segs={SEGMENTS} pass_snaps={total_pass_snaps} root_snaps={total_root_snaps} synced={last_synced} rounds={ROUNDS}) ==="
    );
    println!("  {:<24} {:>10} {:>8}", "part", "us/draw", "%total");
    for p in 0..=4 {
        println!(
            "  {:<24} {:>10.3} {:>7.1}%",
            bench_split::NAMES[p],
            part_meds[p],
            part_meds[p] * 100.0 / total_med
        );
    }
    println!("  {:<24} {:>10.3} {:>7.1}%", "discover_loop_other", disc_other, disc_other * 100.0 / total_med);
    for p in 5..=9 {
        println!(
            "  {:<24} {:>10.3} {:>7.1}%",
            bench_split::NAMES[p],
            part_meds[p],
            part_meds[p] * 100.0 / total_med
        );
    }
    println!("  {:<24} {:>10.3} {:>7.1}%", "body_pass_other", body_other, body_other * 100.0 / total_med);
    println!(
        "  {:<24} {:>10.3} {:>7.1}%",
        bench_split::NAMES[10],
        part_meds[10],
        part_meds[10] * 100.0 / total_med
    );
    println!("  -------------------------------------------");
    println!(
        "  SUMMARY: discover={disc_med:.3} ({:.1}%) | body={body_med:.3} ({:.1}%) | cleanup={:.3} ({:.1}%)",
        disc_med * 100.0 / total_med,
        body_med * 100.0 / total_med,
        part_meds[10],
        part_meds[10] * 100.0 / total_med,
    );
    println!(
        "  TOTAL: {:.3} us/draw ({:.2} core-ms / {TOTAL_DRAWS} draws) | share of 15.0 us/draw live target: {:.1}%",
        total_med,
        total_med * TOTAL_DRAWS as f64 / 1_000.0,
        total_med * 100.0 / 15.0
    );
    }

    unsafe {
        d.destroy_query_pool(times, None);
        d.destroy_command_pool(pool, None);
    }
    drop(recorder);
    drop(core);
    Ok(())
}

#[test]
fn test_root_spans_ro_equiv() -> Result<()> {
    // Verify switch defaults OFF.
    assert!(!live::on(LiveId::RootSpansRo));
    assert_eq!(live::def(LiveId::RootSpansRo).name, "ROOT_SPANS_RO");

    let _core_mem = CoreMemGuard::enter();
    let _live = LiveGuard::apply_live_txt(&[]);
    let dev = make_bench_device();
    let dev_raw: This = (&*dev as *const Device).cast_mut().cast();
    let gpu = &dev.gpu;

    let mut heap_mem = vec![0u8; 256 * 32];
    let heap_start = heap_mem.as_mut_ptr() as u64;
    let native_shared = dev.native_queue.lock().unwrap().native.clone();
    {
        let mut tables = dev.views.lock().unwrap();
        tables.native_setup = Some((gpu.clone(), native_shared.clone()));
        assert!(tables.register(
            &dev,
            heap_start,
            ViewHeapDesc { kind: 0, count: 256, flags: 1, nodes: 1 },
        ));
    }

    let tex = make_rt(&dev, 64, 64, 1);
    tex.image().unwrap().initialize();
    for s in 0..32u64 {
        unsafe {
            descriptors::shader_view(
                dev_raw,
                (&*tex as *const Resource).cast_mut().cast(),
                ptr::null(),
                heap_start + s * 32,
            );
        }
    }
    let buf = make_buf(&dev, 1 << 20);
    let base_va = unsafe { crate::direct::gpu_address((&*buf as *const Resource).cast_mut().cast()) };
    for s in 0..32u64 {
        let va = base_va + s * 4096;
        let cbv = [va as u32, (va >> 32) as u32, 4096u32];
        unsafe { descriptors::constant(dev_raw, cbv.as_ptr(), heap_start + (32 + s) * 32) };
    }

    let rt_res = make_rt(&dev, 1280, 720, 1);
    rt_res.image().unwrap().initialize();
    let rt = Attachment::test_color(rt_res)?;
    let sig = root::Signature::test_bench_signature(&dev);
    let (stages, dynamic, push_dwords) = build_stages(false);
    let (prog, _, _) = NativeDraw::test_bench_program_with_stages(
        &dev,
        &rt,
        None,
        555,
        1,
        stages,
        dynamic,
        push_dwords,
        vec![0],
        None,
    )?;

    let vb0 = buf.buffer().expect("vb").backing.clone();
    let vbs = [(0u32, vb0.clone(), base_va, 0u64, 4096u64, 32u64)];
    let extent = vk::Extent2D { width: 1280, height: 720 };
    let mut deferred = ListDraws::default();
    deferred.test_set_device(&dev);
    let pass_id = deferred.test_add_pass(rt.clone(), None, extent, [heap_start, 0]);
    let mut commands = Vec::new();
    for i in 0..32u32 {
        let consts = [i, i * 2, i * 3, 4, 5, 6, 7, 8];
        let cbv_addr = base_va + u64::from(i) * 256;
        let srv_addr = base_va + 0x20000 + u64::from(i) * 512;
        let root_id = deferred.test_add_root(
            &sig,
            &consts,
            cbv_addr,
            srv_addr,
            heap_start + 32 * 32,
            heap_start,
        );
        let draw_idx = deferred.test_add_indexed_draw(
            prog.clone(),
            pass_id,
            root_id,
            extent,
            false,
            &vbs,
            (vb0.clone(), base_va, 0, 4096),
            36,
        );
        commands.push(Command::DeferredDraw(draw_idx));
    }
    let list = RecordedList {
        commands,
        deferred,
        labels: Vec::new(),
        waits: Vec::new(),
        origin_list: 0,
        label_trace_id: None,
        _uploads: Vec::new(),
        _held: ForCommands::default(),
    };

    let core = Core::new(&dev)?;
    let mut recorder = Recorder::new(&core.shared);
    let mut capture = |sw_on: bool| -> Result<Vec<(Vec<u32>, Vec<u64>)>> {
        let _ = live::request(LiveId::RootSpansRo, i64::from(sw_on), Source::Code);
        live::frame_boundary();
        let raw: Vec<(&RecordedList, &Command)> = list.commands.iter().map(|c| (&list, c)).collect();
        recorder.scratch.clear();
        recorder.draw_pool.begin(raw.len());
        let mut images = BatchImages::new(descriptors::reuse_ready_images());
        let mut copies = crate::copy_backing::Batch::default();
        let mut skip = BTreeSet::new();
        let _ = recorder.discover_shared_fused(&raw, 100, &mut images, &mut copies, &mut skip, false)?;
        assert!(skip.is_empty());
        let mut out = Vec::with_capacity(raw.len());
        for i in 0..raw.len() {
            let Command::NativeDraw(d) = recorder.draw_pool.command_or(i, raw[i].1) else {
                anyhow::bail!("expected NativeDraw");
            };
            out.push((d.test_push().to_vec(), d.static_sync_handles().to_vec()));
        }
        recorder.reset_draw_pool();
        Ok(out)
    };

    let ref_off = capture(false)?;
    let got_on = capture(true)?;
    let _ = live::request(LiveId::RootSpansRo, 0, Source::Code);
    live::frame_boundary();
    assert_eq!(ref_off, got_on, "ROOT_SPANS_RO=1 must produce identical push constants and reads");
    drop(recorder);
    drop(core);
    Ok(())
}
