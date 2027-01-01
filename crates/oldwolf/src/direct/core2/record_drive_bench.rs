//! The recorders' work for a frame of the dense city drive, without the game
//! and without a submit.
//!
//! `record_cpu_bench` has the draws, and little of what makes them dear: it
//! was run as a debug build, its start switches were off, one recorder wrote
//! the same 16,384 slots again and again out of the cache, and its memory was
//! in no region. Here
//! - the whole of [`Recorder::segment`] runs, on as many recorders as asked,
//! - descriptors go round a heap of the title's size, written by other threads,
//! - views and root addresses lie in a region of 4,096 mapped pages,
//! - draws, programs, tables and passes are spread as in a frame of a dump
//!   (`oldwolf-frame-uses-303.tsv`) and in `run-20270101-163821.log`,
//!   frame 15288: 6,782 draws, 56 segments, 118 passes, 74,026 changed slots.
//!
//! What counts is the processor time of the recorders (thread cycles), and
//! next to it the time they say themselves (`record_ms`).
//!
//! `DRIVE_THREADS` recorders (6), `DRIVE_LIVE` a file of live switches.
//! Run: `<test exe> --ignored --exact --nocapture --test-threads 1
//! direct::core2::record::record_drive_bench::drive` (an optimized build).

use std::{
    ptr,
    sync::{
        Arc, Barrier, Mutex,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::Instant,
};

use anyhow::{Context, Result};
use ash::vk;

use super::{
    Recorder, Segment,
    record_cpu_bench::{CoreMemGuard, LiveGuard, bench_split, make_depth_rt, median_f64},
    record_told::{self, Told},
    super::{
        Core, Execute,
        super::{
            Command, Device, RecordedList, Resource, ResourceDesc, ViewHeapDesc,
            descriptors::{self, Attachment},
            graphics::native::{NativeDraw, NativeGraphics, StageUse, deferred},
            held::ForCommands,
            record_bench::{make_bench_device, make_buf, make_rt},
            root::{self, SnapBinding},
        },
    },
};
use crate::{
    com::{Ref, This},
    guest::core_memory,
    live::{self, Id as LiveId, Source},
    spirv::{
        lower::PushWord,
        mesh::vertex::{MeshDescriptor, MeshMeta, MeshSelection},
    },
};
use victory_shader::native::RootType;

const SEGMENTS: usize = 53;
const DRAWS: usize = 128;
/// As the title's.
const HEAP_SLOTS: usize = 1_245_184;
/// The table all draws share, at the front of the heap.
const SHARED: usize = 232;
const VS_SLOTS: usize = 8;
const PS_SLOTS: usize = 10;
/// Slots a segment's tables may take: 1,472 of them in the middle.
const TABLES: usize = 1700;
const TOPOLOGY: usize = 4;
const PROGRAMS: usize = 192;
const PAGE: usize = 64 << 10;
const REGION_PAGES: usize = 4096;
const REGION: usize = 0x30_0000_0000;
const SECTION: usize = 64 << 20;

const IMAGES: usize = 96;
const TOPOLOGIES: usize = 16;
const COMMON: usize = 320;
const PLAIN: usize = 16_384;
const CONSTANTS: usize = 8_192;

/// Shared with the threads of a run, which take turns.
struct Everybody<T>(T);
// SAFETY: barriers keep the title's threads and the recorders apart, and what
// both read at once is made for that in the game.
unsafe impl<T> Sync for Everybody<T> {}
unsafe impl<T> Send for Everybody<T> {}

impl<T> Everybody<T> {
    /// By a call: a closure takes all of it along then, not the field.
    fn get(&self) -> &T {
        &self.0
    }
}

#[derive(Clone, Copy)]
struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

type Handle = *mut core::ffi::c_void;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentThread() -> Handle;
    fn QueryThreadCycleTime(thread: Handle, cycles: *mut u64) -> i32;
    fn OpenThread(access: u32, inherit: i32, id: u32) -> Handle;
    fn GetCurrentThreadId() -> u32;
    fn GetCurrentThreadStackLimits(low: *mut usize, high: *mut usize);
    fn SuspendThread(thread: Handle) -> u32;
    fn ResumeThread(thread: Handle) -> u32;
    fn GetThreadContext(thread: Handle, context: *mut ThreadContext) -> i32;
    fn GetModuleHandleW(name: *const u16) -> Handle;
    fn GetModuleHandleExW(flags: u32, address: *const u16, module: *mut Handle) -> i32;
    fn GetModuleFileNameW(module: Handle, name: *mut u16, most: u32) -> u32;
}

/// What the processor did for this thread, in time stamp counts.
fn cycles() -> u64 {
    let mut count = 0;
    // SAFETY: our own thread and a place for the answer.
    unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut count) };
    count
}

/// `indexed`: they pick from the table all draws share by an index of their
/// own, and with it from the whole heap, as 24 of 25 draws of the title do.
fn stages(indexed: bool) -> Vec<StageUse> {
    let word = |index, root, slot, dword| PushWord { index, root, slot, dword, offset: 0 };
    let mut vs = vec![
        word(0, RootType::Constants, 0, 0),
        word(1, RootType::Constants, 0, 1),
        word(2, RootType::Constants, 0, 2),
        word(3, RootType::Constants, 0, 3),
        word(4, RootType::Descriptor, 1, 0),
        word(5, RootType::Descriptor, 1, 1),
        word(6, RootType::Descriptor, 2, 0),
        word(7, RootType::Descriptor, 2, 1),
        word(8, RootType::Table, 3, 0),
        word(9, RootType::Table, 5, 0),
    ];
    let mut ps = vec![
        word(10, RootType::Constants, 0, 4),
        word(11, RootType::Constants, 0, 5),
        word(12, RootType::Table, 4, 0),
        word(13, RootType::Table, 5, 0),
    ];
    if indexed {
        vs.push(word(14, RootType::ResourceHeap, 0, 0));
        ps.push(word(15, RootType::ResourceHeap, 0, 0));
    }
    let vs_uses = (0..VS_SLOTS as u32).map(|at| (8, at)).chain([(9, 3), (9, 17)]).collect();
    let ps_uses = (0..PS_SLOTS as u32).map(|at| (12, at)).chain([(13, 5), (13, 40), (13, 41)]).collect();
    vec![
        StageUse { push: vs, base: 0, table_uses: vs_uses },
        StageUse { push: ps, base: 0, table_uses: ps_uses },
    ]
}

/// The title of the bench: its memory, its descriptors and its programs.
struct World {
    heap: Vec<[u64; 4]>,
    source: Vec<[u64; 4]>,
    signature: Ref<root::Signature>,
    indexed: Vec<Arc<NativeGraphics>>,
    meshes: Vec<Arc<NativeGraphics>>,
    targets: [Arc<Attachment>; 2],
    depth: Arc<Attachment>,
    region: Arc<crate::memory::Buffer>,
    _made: Vec<Ref<Resource>>,
    _section: core_memory::tests::TestSection,
    /// Where the next table goes.
    ring: usize,
    device: Ref<Device>,
}

impl World {
    fn new(told: bool) -> Result<Self> {
        let device = make_bench_device();
        if told {
            record_told::listen(&device.gpu);
        }
        let raw: This = (&*device as *const Device).cast_mut().cast();
        let section = core_memory::tests::TestSection::new(SECTION)?;
        core_memory::section_opened(section.handle, SECTION as u64, true);
        core_memory::reserved(REGION, REGION_PAGES * PAGE);
        for page in 0..REGION_PAGES {
            let offset = page * PAGE % SECTION;
            core_memory::view_mapped(REGION + page * PAGE, PAGE, section.handle, offset as u64);
        }
        let heap = vec![[0u64; 4]; HEAP_SLOTS];
        let source = vec![[0u64; 4]; IMAGES + TOPOLOGIES + COMMON + PLAIN + CONSTANTS];
        {
            let shared = device.native_queue.lock().unwrap().native.clone();
            let mut tables = device.views.lock().unwrap();
            tables.native_setup = Some((device.gpu.clone(), shared));
            for (heap, flags) in [(&heap, 1), (&source, 0)] {
                let desc = ViewHeapDesc { kind: 0, count: heap.len() as u32, flags, nodes: 1 };
                assert!(tables.register(&device, heap.as_ptr() as u64, desc));
            }
        }
        let mut made = Vec::new();
        let at = |index: usize| source.as_ptr() as u64 + index as u64 * 32;
        for index in 0..IMAGES {
            let image = make_rt(&device, 64, 64, 1);
            image.image().unwrap().initialize();
            let resource = (&*image as *const Resource).cast_mut().cast();
            unsafe { descriptors::shader_view(raw, resource, ptr::null(), at(index)) };
            made.push(image);
        }
        let buffer = make_buf(&device, 1 << 20);
        let bytes = buffer.buffer().and_then(|b| b.backing.mapping()).context("mapped buffer")?;
        for slice in 0..256usize {
            // SAFETY: inside the buffer.
            unsafe { bytes.as_ptr().cast::<u8>().add(slice * 4096).cast::<u32>().write_unaligned(4) };
        }
        for index in 0..TOPOLOGIES {
            let mut desc = [0u32; 10];
            (desc[1], desc[2], desc[4], desc[6], desc[7]) = (1, 5768, index as u32 * 1024, 16, 4);
            let resource = (&*buffer as *const Resource).cast_mut().cast();
            unsafe { descriptors::shader_view(raw, resource, &desc, at(IMAGES + index)) };
            assert_ne!(source[IMAGES + index], [0; 4], "topology view");
        }
        made.push(buffer);
        for index in 0..COMMON + PLAIN {
            // What many draws share is large and all over, a draw's own is small and side by side.
            let (address, count) = if index < COMMON {
                (REGION + index * 11 * PAGE, 256 + index as u32 % 7 * 512)
            } else {
                (REGION + (REGION_PAGES - 256) * PAGE + (index - COMMON) * 256, 8)
            };
            let desc = [0u32, 1, 0, 0, 0, 0, count, 16, 0, 0, address as u32, (address as u64 >> 32) as u32];
            let resource = ResourceDesc {
                dimension: 1,
                alignment: 0,
                width: u64::from(count) * 16,
                height: 1,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: 0,
                sample_count: 1,
                sample_quality: 0,
                layout: 1,
                flags: 0,
            };
            unsafe { descriptors::create_placed_srv(raw, &resource, desc.as_ptr(), at(IMAGES + TOPOLOGIES + index)) };
        }
        for index in 0..CONSTANTS {
            let address = REGION + (REGION_PAGES - 384) * PAGE + index * 512;
            let desc = [address as u32, (address as u64 >> 32) as u32, 480];
            unsafe { descriptors::constant(raw, desc.as_ptr(), at(IMAGES + TOPOLOGIES + COMMON + PLAIN + index)) };
        }
        let target = |device: &Ref<Device>| -> Result<Arc<Attachment>> {
            let image = make_rt(device, 1280, 720, 1);
            image.image().unwrap().initialize();
            Attachment::test_color(image)
        };
        let targets = [target(&device)?, target(&device)?];
        let deep = make_depth_rt(&device, 1280, 720);
        deep.image().unwrap().initialize();
        let depth = Attachment::test_depth(deep)?;
        let meta = MeshMeta {
            topology: MeshDescriptor::Table { slot: 3, byte_offset: TOPOLOGY as u32 * 32 },
            selection: MeshSelection::Direct,
        };
        let program = |variant: usize, mesh: Option<MeshMeta>| -> Result<Arc<NativeGraphics>> {
            let inputs = if mesh.is_some() { Vec::new() } else { vec![0, 1] };
            let cull = 1 + u32::from(variant % 3 == 0);
            let (program, _, _) = NativeDraw::test_bench_program_with_stages(
                &device, &targets[0], Some(&depth), 1000 + variant as u32, cull, stages(variant % 25 != 0), vec![variant % 25 != 0; 2], 16, inputs, mesh,
            )?;
            NativeDraw::test_writes_nothing(&program);
            Ok(program)
        };
        let indexed = (0..PROGRAMS * 3 / 4).map(|n| program(n, None)).collect::<Result<_>>()?;
        let meshes = (PROGRAMS * 3 / 4..PROGRAMS).map(|n| program(n, Some(meta))).collect::<Result<_>>()?;
        let signature = root::Signature::test_drive_signature(&device);
        let (region, _) = core_memory::resolve(&device.gpu, REGION as u64, 1 << 20).context("the region's buffer")?;
        let mut world = Self {
            heap, source, signature, indexed, meshes, targets, depth, region, _made: made, _section: section,
            ring: SHARED, device,
        };
        for slot in 0..SHARED {
            world.heap[slot] = match slot % 3 {
                0 => world.source[slot % IMAGES],
                _ => world.source[IMAGES + TOPOLOGIES + slot],
            };
        }
        Ok(world)
    }

    /// Where the tables of each segment of the next frame begin.
    fn plan(&mut self) -> Vec<usize> {
        let segment = |_| {
            if self.ring + TABLES > HEAP_SLOTS {
                self.ring = SHARED;
            }
            let first = self.ring;
            self.ring += TABLES;
            first
        };
        (0..SEGMENTS).map(segment).collect()
    }

    /// The same places in every frame, with one of two contents by turns.
    fn plan_same(&self, frame: u64) -> Vec<usize> {
        (0..SEGMENTS).map(|segment| SHARED + (segment + frame as usize % 2 * 7) % SEGMENTS * TABLES).collect()
    }

    /// What the card has of all tables of such frames.
    fn slots(&self) -> Vec<[u32; 8]> {
        let tables = self.device.views.lock().unwrap();
        let bindless = tables.bindless.as_ref().expect("native set");
        let first = bindless.base(self.heap.as_ptr() as u64).expect("the heap is in the native set");
        bindless.test_slots(first, first + (SHARED + SEGMENTS * TABLES) as u32).into_iter().map(|slot| slot.0).collect()
    }

    /// One command list as the title records it, with its tables from `first` on.
    fn list(&self, segment: usize, first: usize) -> Arc<RecordedList> {
        let heap = self.heap.as_ptr() as u64;
        let slots = self.heap.as_ptr().cast_mut();
        let mut next = first;
        // SAFETY: each segment has slots of its own, and nobody reads them yet.
        let mut put = |kind: usize| {
            unsafe { slots.add(next).write(self.source[kind]) };
            next += 1;
        };
        let mut random = Random(0x9e37_79b9_7f4a_7c15 ^ (segment as u64 + 1) << 20);
        let mut draws = deferred::take_spares();
        draws.test_set_device(&self.device);
        let mut commands = Vec::with_capacity(DRAWS);
        let (common, views, constants) =
            (IMAGES + TOPOLOGIES, IMAGES + TOPOLOGIES + COMMON, IMAGES + TOPOLOGIES + COMMON + PLAIN);
        let extent = vk::Extent2D { width: 1280, height: 720 };
        let (mut left, mut program, mut mesh) = (0, 0, false);
        let (mut pass, mut material, mut at) = (0, 0, first);
        for draw in 0..DRAWS {
            let global = segment * DRAWS + draw;
            let half = usize::from(draw >= DRAWS / 2);
            if left == 0 {
                left = [1, 1, 1, 1, 1, 2, 3, 4, 7, 12][random.below(10)];
                mesh = random.below(10) < 3;
                program = random.below(if mesh { self.meshes.len() } else { self.indexed.len() });
            }
            left -= 1;
            if draw % (DRAWS / 2) == 0 || random.below(100) < 40 {
                pass = draws.test_add_pass(self.targets[half].clone(), Some(self.depth.clone()), extent, [heap, 0]);
            }
            // Its own constants and views, the rest named by others as well.
            let vs = at;
            put(constants + global % CONSTANTS);
            put(constants + random.below(64));
            put(views + global * 2 % PLAIN);
            put(common + random.below(COMMON));
            put(IMAGES + random.below(TOPOLOGIES));
            put(views + (global * 2 + 1) % PLAIN);
            put(common + random.below(COMMON));
            put(common + random.below(24));
            at += VS_SLOTS;
            if draw == 0 || random.below(100) < 35 {
                material = at;
                for _ in 0..7 {
                    put(random.below(IMAGES));
                }
                put(common + random.below(COMMON));
                put(constants + 64 + random.below(1024));
                put(constants + random.below(64));
                at += PS_SLOTS;
            }
            let words = [global as u32, segment as u32, draw as u32, 0x3f80_0000, 7, 1, 2, 3];
            let of = |page: usize, within: usize| (REGION + page * PAGE + within) as u64;
            let entries = [
                SnapBinding::Address(of(3600, global * 256)),
                SnapBinding::Address(of(64 + random.below(40) * 16, 0)),
                SnapBinding::Table(heap + vs as u64 * 32),
                SnapBinding::Table(heap + material as u64 * 32),
                SnapBinding::Table(heap),
            ];
            let root = draws.test_add_entries(&self.signature, &words, &entries);
            let index = if mesh {
                draws.test_add_mesh_draw(self.meshes[program].clone(), pass, root, extent, true, 4)
            } else {
                let model = random.below(900) * 2 * PAGE;
                let buffer = |slot: u32, more: usize, stride: u64| {
                    (slot, self.region.clone(), (REGION + model + more) as u64, (model + more) as u64, 4096u64, stride)
                };
                draws.test_add_indexed_draw(
                    self.indexed[program].clone(), pass, root, extent, true,
                    &[buffer(0, 0, 32), buffer(1, 8192, 16)],
                    (self.region.clone(), (REGION + model + 20480) as u64, (model + 20480) as u64, 8192), 36,
                )
            };
            commands.push(Command::DeferredDraw(index));
        }
        assert!(at - first <= TABLES, "tables of a segment run into the next");
        Arc::new(RecordedList {
            commands, deferred: draws, labels: Vec::new(), waits: Vec::new(), origin_list: segment, label_trace_id: None,
            _uploads: Vec::new(), _held: ForCommands::default(),
        })
    }
}

/// Of one frame.
#[derive(Clone, Copy, Default)]
struct Took {
    /// Cycles of all recorders, and what they say themselves.
    cycles: u64,
    recorded_ns: u64,
    wall_ns: u64,
    synced: u64,
    draws: u64,
    parts: [u64; bench_split::COUNT],
}

/// Runs `legs`: each with the switches to set and how many frames. Gives what
/// the frames took.
fn run(threads: usize, legs: &[(Vec<(LiveId, i64)>, usize)], split: bool, sampler: Option<&Sampler>) -> Result<Vec<Vec<Took>>> {
    run_told(threads, legs, split, sampler, None)
}

/// What came out of a frame.
struct Out {
    told: Told,
    slots: Vec<[u32; 8]>,
    segments: Vec<String>,
}

/// [`run`], and what came out of every frame, which then all use the same slots.
fn run_told(
    threads: usize,
    legs: &[(Vec<(LiveId, i64)>, usize)],
    split: bool,
    sampler: Option<&Sampler>,
    mut told_all: Option<&mut Vec<Vec<Out>>>,
) -> Result<Vec<Vec<Took>>> {
    let _memory = CoreMemGuard::enter();
    let mut world = World::new(told_all.is_some())?;
    let core = Core::new(&world.device)?;
    let (begin, finish) = (Barrier::new(threads + 1), Barrier::new(threads + 1));
    let (next, over) = (AtomicUsize::new(0), AtomicBool::new(false));
    let execute: Everybody<Mutex<Vec<Arc<Execute>>>> = Everybody(Mutex::new(Vec::new()));
    let (spent, told, drawn) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    let parts = Mutex::new([0u64; bench_split::COUNT]);
    let done: Everybody<Mutex<Vec<Box<Segment>>>> = Everybody(Mutex::new(Vec::new()));
    let shared = Everybody(&core.shared);
    let error = Mutex::new(None);
    let mut all = Vec::new();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let (begin, finish, next, over, execute, spent, told, drawn, parts, done, shared, error) =
                (&begin, &finish, &next, &over, &execute, &spent, &told, &drawn, &parts, &done, &shared, &error);
            scope.spawn(move || {
                let _memory = CoreMemGuard::enter();
                let mut recorder = Recorder::new(shared.get());
                if let Some(sampler) = sampler {
                    sampler.watch();
                }
                loop {
                    begin.wait();
                    if over.load(Ordering::Acquire) {
                        return;
                    }
                    let work = execute.get().lock().unwrap().clone();
                    let mut own = Vec::with_capacity(SEGMENTS);
                    if split {
                        bench_split::begin_frame();
                    }
                    let before = cycles();
                    loop {
                        let segment = next.fetch_add(1, Ordering::AcqRel);
                        let Some(execute) = work.get(segment) else { break };
                        recorder.title_frame = execute.title_frame;
                        match recorder.segment(0, execute, 0..execute.len, segment as u64, "bench") {
                            Ok((Some(segment), _)) => own.push(segment),
                            Ok((None, _)) => {}
                            Err(why) => *error.lock().unwrap() = Some(why),
                        }
                    }
                    spent.fetch_add(cycles() - before, Ordering::Relaxed);
                    if split {
                        let took = bench_split::end_frame();
                        parts.lock().unwrap().iter_mut().zip(took).for_each(|(all, one)| *all += one);
                    }
                    told.fetch_add(own.iter().map(|s| s.recorded_in.as_nanos() as u64).sum(), Ordering::Relaxed);
                    drawn.fetch_add(own.iter().map(|s| u64::from(s.draws)).sum(), Ordering::Relaxed);
                    drop(work);
                    done.get().lock().unwrap().append(&mut own);
                    finish.wait();
                }
            });
        }
        let mut frame = 0u64;
        'legs: for (switches, frames) in legs {
            for &(id, value) in switches {
                let _ = live::request(id, value, Source::Code);
            }
            live::frame_boundary();
            // As some call of the title does soon after a switch.
            world.device.views.lock().unwrap().bindless.as_mut().expect("native set").flush();
            let mut leg = Vec::new();
            let mut outs = Vec::new();
            for _ in 0..*frames {
                frame += 1;
                crate::copy_backing::advance_test_frame();
                core.shared.frame.fetch_add(1, Ordering::AcqRel);
                let tables = if told_all.is_some() { world.plan_same(frame) } else { world.plan() };
                let title = Everybody(&world);
                let lists: Everybody<Mutex<Vec<(usize, Arc<RecordedList>)>>> = Everybody(Mutex::new(Vec::new()));
                std::thread::scope(|scope| {
                    for thread in 0..3 {
                        let (title, lists, tables) = (&title, &lists, &tables);
                        scope.spawn(move || {
                            let _memory = CoreMemGuard::enter();
                            for segment in (thread..SEGMENTS).step_by(3) {
                                let list = title.get().list(segment, tables[segment]);
                                lists.get().lock().unwrap().push((segment, list));
                            }
                        });
                    }
                });
                let mut lists = lists.0.into_inner().unwrap();
                lists.sort_by_key(|(segment, _)| *segment);
                *execute.get().lock().unwrap() =
                    lists.into_iter().map(|(_, list)| Arc::new(Execute::new(vec![list], frame))).collect();
                for count in [&spent, &told, &drawn] {
                    count.store(0, Ordering::Relaxed);
                }
                next.store(0, Ordering::Release);
                let synced = core.shared.stats.synced.load(Ordering::Relaxed);
                if told_all.is_some() {
                    record_told::start();
                }
                let started = Instant::now();
                RECORDING.store(true, Ordering::Relaxed);
                begin.wait();
                finish.wait();
                RECORDING.store(false, Ordering::Relaxed);
                leg.push(Took {
                    wall_ns: started.elapsed().as_nanos() as u64,
                    cycles: spent.load(Ordering::Relaxed),
                    recorded_ns: told.load(Ordering::Relaxed),
                    synced: core.shared.stats.synced.load(Ordering::Relaxed) - synced,
                    draws: drawn.load(Ordering::Relaxed),
                    parts: std::mem::take(&mut *parts.lock().unwrap()),
                });
                if told_all.is_some() {
                    let told = record_told::stop();
                    let segments = done.get().lock().unwrap().iter().map(|segment| outcome(segment)).collect();
                    outs.push(Out { told, slots: world.slots(), segments });
                }
                world.device.views.lock().unwrap().bindless.as_ref().expect("native set").test_drop_retired();
                // Nothing was submitted: the command buffers can be used at once.
                execute.get().lock().unwrap().clear();
                for segment in done.get().lock().unwrap().drain(..) {
                    let Segment { slot, .. } = *segment;
                    core.shared.give_slot(slot);
                }
                if error.lock().unwrap().is_some() {
                    break 'legs;
                }
            }
            all.push(leg);
            if let Some(told_all) = told_all.as_deref_mut() {
                told_all.push(outs);
            }
        }
        over.store(true, Ordering::Release);
        begin.wait();
    });
    if let Some(error) = error.into_inner().unwrap() {
        return Err(error.context("a segment of the bench"));
    }
    drop(core);
    Ok(all)
}

/// What a segment tells those behind the recorder.
fn outcome(segment: &Segment) -> String {
    let Segment { refresh, decodes, written, has_native, native, dispatched, title_writes, memory_writes, commands, .. } = segment;
    format!(
        "{} {} {} {} {} {} {} {commands} {} {} {} {has_native} {memory_writes:x?}",
        refresh.len(), decodes.len(), written.len(), native.len(), dispatched.len(), title_writes.len(), segment.host_ops.len(),
        segment.draws, segment.mesh_draws, segment.dispatches,
    )
}

/// The same commands, bindings and barriers come out with `DRIVE_SWITCH` on and off.
#[test]
#[ignore = "needs a card"]
fn drive_same() -> Result<()> {
    let _live = LiveGuard::apply_live_txt(&live_file());
    let pairs = switches()?;
    let set = |on: bool| pairs.iter().map(|&(id, value)| (id, if on { value } else { 0 })).collect::<Vec<_>>();
    // By turns, so that each way goes on from what the other left.
    let ways = [false, false, true, true, false, true, false];
    let mut legs = vec![(set(false), 6)];
    legs.extend(ways.map(|on| (set(on), 2)));
    let mut all = Vec::new();
    run_told(1, &legs, false, None, Some(&mut all))?;
    let (first, rest) = all[1..].split_first().expect("legs");
    let mut wrong = 0;
    for (out, half) in first.iter().zip(["first", "second"]) {
        let kinds = out.told.commands.iter().fold(std::collections::BTreeMap::new(), |mut kinds, (name, _)| {
            *kinds.entry(*name).or_insert(0) += 1;
            kinds
        });
        println!(
            "drive same | {half} frame: {} commands, {} elements of sets, {} slots, {} segments | {kinds:?}",
            out.told.commands.len(), out.told.sets.len(), out.slots.len(), out.segments.len(),
        );
        assert!(kinds.contains_key("vkCmdDrawIndexed") && !out.told.sets.is_empty(), "nothing was written down");
    }
    for ((leg, on), frame) in rest.iter().zip(&ways[1..]).flat_map(|leg| [(leg, 0), (leg, 1)]) {
        let (old, new) = (&first[frame], &leg[frame]);
        let commands = old.told.commands.iter().zip(&new.told.commands).filter(|(a, b)| a != b).collect::<Vec<_>>();
        let length = old.told.commands.len().abs_diff(new.told.commands.len());
        let sets = old.told.sets.iter().filter(|(at, what)| new.told.sets.get(at) != Some(what)).count()
            + new.told.sets.keys().filter(|at| !old.told.sets.contains_key(at)).count();
        let slots = old.slots.iter().zip(&new.slots).filter(|(a, b)| a != b).count();
        let segments = old.segments.iter().zip(&new.segments).filter(|(a, b)| a != b).count();
        println!("drive same | switch {} frame {frame}: {} commands differ, {length} more or less, {sets} elements, {slots} slots, {segments} segments", u8::from(*on), commands.len());
        for ((name, a), (other, b)) in commands.iter().take(6) {
            println!("  {name} {a:x?}\n  {other} {b:x?}");
        }
        wrong += commands.len() + length + sets + slots + segments;
    }
    assert_eq!(wrong, 0);
    Ok(())
}

/// `DRIVE_SWITCH` NAME[=VALUE][,NAME...].
fn switches() -> Result<Vec<(LiveId, i64)>> {
    let text = std::env::var("DRIVE_SWITCH").context("DRIVE_SWITCH")?;
    text.split(',')
        .map(|one| {
            let (name, value) = one.split_once('=').unwrap_or((one, "1"));
            Ok((live::find(name).with_context(|| format!("no switch {name}"))?, value.parse()?))
        })
        .collect()
}

fn threads() -> usize {
    std::env::var("DRIVE_THREADS").ok().and_then(|n| n.parse().ok()).unwrap_or(6)
}

/// The live switches of a file, like the game's own `live.txt`.
fn live_file() -> Vec<(LiveId, i64)> {
    let Some(path) = std::env::var_os("DRIVE_LIVE") else { return Vec::new() };
    let text = std::fs::read_to_string(path).expect("DRIVE_LIVE");
    let (pairs, _) = live::parse_file(&text);
    pairs.into_iter().filter(|(id, _)| !live::def(*id).startup_only).collect()
}

/// Time stamp counts in a microsecond.
fn rate() -> f64 {
    let count = || unsafe { core::arch::x86_64::_rdtsc() };
    let (started, from) = (Instant::now(), count());
    std::thread::sleep(std::time::Duration::from_millis(50));
    (count() - from) as f64 / started.elapsed().as_secs_f64() / 1e6
}

fn per_draw(took: &[Took], of: impl Fn(&Took) -> f64) -> f64 {
    median_f64(took.iter().map(|one| of(one) / one.draws.max(1) as f64).collect())
}

/// How long until the heap has gone round once and more.
const LAP: usize = 24;

/// Where the time of a draw goes.
#[test]
#[ignore = "offline benchmark"]
fn drive() -> Result<()> {
    let _live = LiveGuard::apply_live_txt(&live_file());
    let (threads, rate) = (threads(), rate());
    let legs = vec![(Vec::new(), LAP), (Vec::new(), 21)];
    let whole = run(threads, &legs, false, None)?;
    let split = run(threads, &legs, true, None)?;
    let (whole, split) = (&whole[1], &split[1]);
    let one = |took: &[Took]| per_draw(took, |t| t.cycles as f64 / rate);
    let last = whole.last().unwrap();
    println!(
        "\ndrive | recorders={threads} draws={} segments={SEGMENTS} changed slots={} | us a draw: processor={:.2} as the recorders say={:.2} (timed by part {:.2}) | frame: recorders {:.1} ms, wall {:.1} ms",
        last.draws, last.synced, one(whole), per_draw(whole, |t| t.recorded_ns as f64 / 1e3), one(split),
        median_f64(whole.iter().map(|t| t.cycles as f64 / rate / 1e3).collect()),
        median_f64(whole.iter().map(|t| t.wall_ns as f64 / 1e6).collect()),
    );
    use bench_split::Part;
    let took = |part: usize| per_draw(split, |t| t.parts[part] as f64 / 1e3);
    let say = |name: &str, us: f64| println!("drive part | {name:<26} {us:>7.3} us a draw {:>5.1} %", us * 100.0 / per_draw(split, |t| t.recorded_ns as f64 / 1e3));
    let whole_of = [Part::DiscoverWhole as usize, Part::BodyWhole as usize];
    let inside = [0..5usize, 5..10];
    let mut sum = 0.0;
    for (part, name) in bench_split::NAMES.iter().enumerate().filter(|(part, _)| !whole_of.contains(part)) {
        say(name, took(part));
        sum += took(part);
    }
    for (whole, inside) in whole_of.into_iter().zip(inside) {
        let rest = took(whole) - inside.map(took).sum::<f64>();
        say(&format!("rest of {}", bench_split::NAMES[whole]), rest);
        sum += rest;
    }
    println!("drive part | sum {sum:.2} of {:.2} us, both by the clock on the wall", per_draw(split, |t| t.recorded_ns as f64 / 1e3));
    Ok(())
}

/// Old against new: `DRIVE_SWITCH` NAME[=VALUE][,NAME...], off is 0.
#[test]
#[ignore = "offline benchmark"]
fn drive_abba() -> Result<()> {
    let _live = LiveGuard::apply_live_txt(&live_file());
    let text = std::env::var("DRIVE_SWITCH").unwrap_or_default();
    let pairs = switches()?;
    let (threads, rate) = (threads(), rate());
    let set = |on: bool| pairs.iter().map(|&(id, value)| (id, if on { value } else { 0 })).collect::<Vec<_>>();
    const ROUNDS: usize = 7;
    const FRAMES: usize = 6;
    let mut legs = vec![(set(false), LAP), (set(true), LAP)];
    for _ in 0..ROUNDS {
        legs.extend([false, true, true, false].map(|on| (set(on), FRAMES)));
    }
    let took = run(threads, &legs, false, None)?;
    let mut sides = [const { Vec::new() }; 2];
    let mut told = [const { Vec::new() }; 2];
    for (at, leg) in took[2..].iter().enumerate() {
        let on = usize::from(matches!(at % 4, 1 | 2));
        // The first frame of a leg still has the slots of the other way.
        sides[on].push(per_draw(&leg[1..], |t| t.cycles as f64 / rate));
        told[on].push(per_draw(&leg[1..], |t| t.recorded_ns as f64 / 1e3));
    }
    let [old, new] = sides.clone().map(median_f64);
    let [old_told, new_told] = told.map(median_f64);
    println!(
        "\ndrive abba | {text} recorders={threads} rounds={ROUNDS} x old/new/new/old | processor us a draw: old={old:.3} new={new:.3} ({:+.1} %) | as the recorders say: old={old_told:.3} new={new_told:.3} ({:+.1} %)",
        (new - old) * 100.0 / old, (new_told - old_told) * 100.0 / old_told,
    );
    for (name, side) in ["old", "new"].iter().zip(&sides) {
        println!("drive abba | {name} legs: {}", side.iter().map(|us| format!("{us:.2}")).collect::<Vec<_>>().join(" "));
    }
    Ok(())
}

/// A frame is being recorded.
static RECORDING: AtomicBool = AtomicBool::new(false);

/// Looks where the recorders are, some thousand times a second.
struct Sampler {
    /// Handles, and where their stacks end.
    threads: Mutex<Vec<(usize, usize)>>,
    stop: AtomicBool,
}

/// As much of CONTEXT as is needed: 1,232 bytes, rsp and rip by their place.
#[repr(C, align(16))]
struct ThreadContext([u64; 154]);

impl Sampler {
    fn watch(&self) {
        // SAFETY: a handle of our own thread, kept for the rest of the test.
        let thread = unsafe { OpenThread(0x1F_FFFF, 0, GetCurrentThreadId()) };
        let (mut low, mut high) = (0, 0);
        unsafe { GetCurrentThreadStackLimits(&mut low, &mut high) };
        self.threads.lock().unwrap().push((thread as usize, high));
    }

    /// Places in our program: the instruction, or who called what is outside
    /// and where that is.
    fn look(&self) -> (Vec<(usize, usize)>, usize) {
        let base = unsafe { GetModuleHandleW(ptr::null()) } as usize;
        // SAFETY: the headers of our own program. The code is its first section.
        let (start, size) = unsafe {
            let pe = base + ((base + 0x3c) as *const u32).read() as usize;
            let section = pe + 24 + usize::from(((pe + 20) as *const u16).read());
            (base + ((section + 12) as *const u32).read() as usize, ((section + 8) as *const u32).read() as usize)
        };
        let (mut found, mut idle, mut turn) = (Vec::with_capacity(1 << 20), 0, 0usize);
        let mut context = Box::new(ThreadContext([0; 154]));
        while !self.stop.load(Ordering::Relaxed) {
            let next = Instant::now() + std::time::Duration::from_micros(60);
            while Instant::now() < next {
                std::hint::spin_loop();
            }
            let threads = self.threads.lock().unwrap();
            if threads.is_empty() || !RECORDING.load(Ordering::Relaxed) {
                continue;
            }
            turn += 1;
            let (thread, end) = threads[turn % threads.len()];
            let thread = thread as Handle;
            // Control and integer registers.
            context.0[6] = 0x0010_0003;
            let mut stack = [0usize; 200];
            // SAFETY: a thread of ours that stands still meanwhile. Nothing here
            // takes a lock it may hold, the buffers are made before.
            unsafe {
                if SuspendThread(thread) == u32::MAX {
                    continue;
                }
                GetThreadContext(thread, &mut *context);
                let rsp = context.0[0x98 / 8] as usize;
                if rsp != 0 {
                    let most = (end - rsp) / 8 - 1;
                    for (at, word) in stack.iter_mut().enumerate().take(most) {
                        *word = ((rsp & !7) as *const usize).add(at).read_volatile();
                    }
                }
                ResumeThread(thread);
            }
            let rip = context.0[0xF8 / 8] as usize;
            if (start..start + size).contains(&rip) {
                found.push((rip - base, 0));
            } else if let Some(&caller) = stack.iter().find(|&&word| (start..start + size).contains(&word)) {
                found.push((caller - base, rip));
            } else {
                idle += 1;
            }
        }
        (found, idle)
    }
}

/// The file an address is in.
fn module_of(at: usize) -> String {
    let (mut module, mut name) = (ptr::null_mut(), [0u16; 260]);
    // SAFETY: places for the answers. By address, and without holding on to it.
    let length = unsafe {
        if GetModuleHandleExW(6, at as *const u16, &mut module) == 0 {
            return "?".into();
        }
        GetModuleFileNameW(module, name.as_mut_ptr(), 260)
    };
    let name = String::from_utf16_lossy(&name[..length as usize]);
    format!("{}+{:#x}", name.rsplit('\\').next().unwrap_or_default(), at - module as usize)
}

/// Which lines the recorders are at. Writes `place\toutside` to `DRIVE_SAMPLES`.
#[test]
#[ignore = "offline benchmark"]
fn drive_samples() -> Result<()> {
    let _live = LiveGuard::apply_live_txt(&live_file());
    let sampler = Sampler { threads: Mutex::default(), stop: AtomicBool::new(false) };
    let legs = vec![(Vec::new(), LAP + 200)];
    let (found, idle) = std::thread::scope(|scope| {
        let looks = scope.spawn(|| sampler.look());
        let took = run(threads().min(5), &legs, false, Some(&sampler));
        sampler.stop.store(true, Ordering::Relaxed);
        took.map(|_| looks.join().expect("sampler"))
    })?;
    let path = std::env::var("DRIVE_SAMPLES").unwrap_or_else(|_| "drive-samples.txt".into());
    let text: String = found.iter().map(|&(at, out)| format!("{at:#x}\t{}\n", if out == 0 { String::new() } else { module_of(out) })).collect();
    std::fs::write(&path, text)?;
    println!("drive samples | {} places, {idle} elsewhere, in {path}", found.len());
    Ok(())
}
