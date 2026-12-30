//! One world frame without the game, through the core the environment picks.
//!
//! The shape is the one of the settled city frames in the live logs: draws in
//! hundreds of passes and as many dispatches on a graphics and a compute
//! queue that wait for each other with labels, textures the title fills again
//! every frame, and small stores, copies and times in title memory all along
//! the way. The title keeps two frames in flight. `OLDWOLF_CORE2=1` or `=0`
//! gives the same bytes to the new or the old core.
//!
//! * `OLDWOLF_FRAME_DRAWS`: draws of each run (`40,2640,9000`)
//! * `OLDWOLF_FRAME_COUNT`: frames that are timed (60)
//! * `OLDWOLF_FRAME_LOAD`: 32 MiB copies per section, as work for the GPU (0)
//! * `OLDWOLF_FRAME_STORES`: stores in the middle of the long lists, for each
//!   frame (0); about 90 in the live one
//! * `OLDWOLF_FRAME_FRESH`: descriptors of each command that the title makes
//!   anew for every frame (0); about 8 in the live one
//! * `OLDWOLF_FRAME_MAPS`: times a frame that the title maps a page of its own
//!   anew, where nobody reads (0); 19 to 62 in the live one
//! * `OLDWOLF_FRAME_SIDE`: height of the targets (720); small ones leave the
//!   processor as the only limit

use super::{super::super::graphics::native::NativeDraw, *};
use windows_sys::Win32::{
    Foundation::FILETIME,
    System::Threading::{GetCurrentProcess, GetCurrentThread, GetProcessTimes, GetThreadTimes},
};

const SECTIONS: usize = 9;
const TARGETS: usize = 4;

struct World {
    title: Title,
    /// Lists of the graphics and the compute queue for every section, one set
    /// for each half of the ring.
    lists: Vec<Vec<[Vec<Arc<RecordedList>>; 2]>>,
    fresh: Fresh,
    _heap: Vec<u64>,
    _keep: Vec<Ref<Resource>>,
}

/// Slots that stand for the whole run, in front of the ring.
const STANDING: usize = 128;

/// Descriptors made anew for every frame. The title writes them where no
/// shader looks and copies the bytes into its ring, one half of it for each
/// of the two frames in flight.
struct Fresh {
    /// What it copies from: images, constant buffers, buffer views.
    from: Vec<[u64; 4]>,
    ring: u64,
    /// Slots of one frame.
    slots: usize,
}

impl Fresh {
    const IMAGES: usize = 48;
    const CONSTANTS: usize = 4096;

    fn at(&self, source: usize) -> u64 {
        self.from.as_ptr().addr() as u64 + source as u64 * 32
    }

    fn new(title: &Title, images: u64, ring: u64, slots: usize) -> Self {
        let count = Self::IMAGES + Self::CONSTANTS + slots / 4 + 1;
        let fresh = Self { from: vec![[0; 4]; count], ring, slots };
        let device = &title.device;
        {
            let mut tables = device.views.lock().unwrap_or_else(|e| e.into_inner());
            let desc = ViewHeapDesc { kind: 0, count: count as u32, flags: 0, nodes: 1 };
            assert!(tables.register(device, fresh.at(0), desc));
        }
        // SAFETY: slots of the two heaps.
        unsafe { std::ptr::copy_nonoverlapping(images as *const u64, fresh.at(0) as *mut u64, Self::IMAGES * 4) };
        for k in 0..Self::CONSTANTS {
            let address = title.base() + at::BUFFER + k as u64 * 32 % (BUFFERS as u64 * IMAGE) / 256 * 256;
            let desc = [address as u32, (address >> 32) as u32, 256 + (k as u32 % 8) * 256];
            unsafe { descriptors::constant(raw(device), desc.as_ptr(), fresh.at(Self::IMAGES + k)) };
        }
        fresh
    }

    /// Of twenty slots two are images, five buffer views, three of them new
    /// ones, and the rest constant buffers.
    fn fill(&self, title: &Title, f: u64) {
        let resource = ResourceDesc { dimension: 1, width: IMAGE, height: 1, format: 0, layout: 1, ..image_desc(0) };
        let (f, views) = (f as usize, Self::IMAGES + Self::CONSTANTS);
        for b in 0..self.slots / 4 {
            if f < 2 || b % 5 < 3 {
                let address = title.base() + at::BUFFER;
                let turn = if b % 5 < 3 { f } else { 0 };
                let mut desc = [0u32; 16];
                (desc[1], desc[2], desc[4]) = (1, 0x1688, (b % 2048) as u32);
                (desc[6], desc[7]) = ((b / 2048 * 64 + turn % 64) as u32 + 1, 16);
                (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
                // SAFETY: a slot of the heap, and what the call writes there.
                unsafe {
                    descriptors::create_placed_srv(raw(&title.device), &resource, desc.as_ptr(), self.at(views + b));
                }
            }
        }
        let half = self.ring + (f % 2 * self.slots) as u64 * 32;
        for j in 0..self.slots {
            let source = match j % 20 {
                0 | 10 => (j / 10 + f) % Self::IMAGES,
                k @ 1..=5 => views + j / 20 * 5 + k - 1,
                _ => Self::IMAGES + (j * 7 + f * 13) % Self::CONSTANTS,
            };
            // SAFETY: slots of the two heaps; nothing in flight uses this half.
            unsafe {
                std::ptr::copy_nonoverlapping(self.at(source) as *const u64, (half + j as u64 * 32) as *mut u64, 4)
            };
        }
    }
}

impl World {
    fn new(draws: usize, load: usize, stores: usize, fresh: usize) -> Self {
        let title = Title::new(false);
        let device = &title.device;
        let this = |resource: &Ref<Resource>| (&**resource as *const Resource).cast_mut().cast();
        let made_as = |kind: u32, desc: &ResourceDesc| {
            let heap = super::super::super::HeapProperties {
                kind,
                cpu_pages: 0,
                pool: 0,
                creation_nodes: 1,
                visible_nodes: 1,
            };
            let mut out: This = std::ptr::null_mut();
            let status =
                unsafe { create_committed(raw(device), &heap, 0, desc, 0, std::ptr::null(), &RESOURCE, &mut out) };
            assert_eq!(status, com::OK, "resource");
            made(out)
        };
        // 2,640 draws are 320 passes and 2,600 dispatches in the live frame.
        let passes = (draws * 320).div_ceil(2640).min(800);
        let dispatches = (draws * 2600).div_ceil(2640).min(4500);
        let part = (draws + dispatches) * fresh;
        let count = STANDING + 2 * part;
        let heap = vec![0u64; count * 4];
        let start = heap.as_ptr().addr() as u64;
        let slot = |index: usize| start + index as u64 * 32;
        let native = device.native_queue.lock().unwrap_or_else(|e| e.into_inner()).native.clone();
        let (set, layout) = {
            let mut tables = device.views.lock().unwrap_or_else(|e| e.into_inner());
            tables.native_setup = Some((device.gpu.clone(), native));
            assert!(tables.register(device, start, ViewHeapDesc { kind: 0, count: count as u32, flags: 1, nodes: 1 }));
            let bindless = tables.bindless.as_ref().expect("bindless set");
            (bindless.set, bindless.layout)
        };
        let mut keep = Vec::new();
        let small = ResourceDesc { width: 64, height: 64, ..image_desc(1) };
        for at in 0..48 {
            let image = made_as(1, &ResourceDesc { flags: if at < 32 { 1 } else { 4 }, ..small });
            unsafe {
                if at < 32 {
                    descriptors::shader_view(raw(device), this(&image), std::ptr::null(), slot(at));
                } else {
                    let null = std::ptr::null_mut();
                    descriptors::unordered_view(raw(device), this(&image), null, std::ptr::null(), slot(at));
                }
            }
            keep.push(image);
        }
        let constants = ResourceDesc { dimension: 1, width: 4096, height: 1, format: 0, layout: 1, ..image_desc(0) };
        for at in 48..112 {
            let buffer = made_as(2, &constants);
            let address = unsafe { super::super::super::gpu_address(this(&buffer)) };
            let desc = [address as u32, (address >> 32) as u32, 4096];
            unsafe { descriptors::constant(raw(device), desc.as_ptr(), slot(at)) };
            keep.push(buffer);
        }
        let targets: Vec<_> = (0..TARGETS)
            .map(|_| {
                let height = number("OLDWOLF_FRAME_SIDE", 720) as u32;
                let image = made_as(1, &ResourceDesc { width: u64::from(height) * 16 / 9, height, ..image_desc(1) });
                keep.push(image.clone());
                descriptors::Attachment::test_color(image).expect("target")
            })
            .collect();
        let programs: Vec<_> = (0..8)
            .map(|v| {
                NativeDraw::test_bench_program(device, &targets[0], v, if v < 6 { 1 } else { 2 }).expect("program").0
            })
            .collect();
        let computes: Vec<_> = (0..8)
            .map(|_| {
                let words = super::super::super::record_bench::minimal_compute_spirv();
                let made = bindless::NativeCompute::test_from_spirv_with(device.gpu.clone(), layout, words, None, 16);
                made.pipeline().expect("compute pipeline");
                made
            })
            .collect();
        // `n` is the command's place in the frame, for its part of the ring.
        let reads = |half: usize, n: usize, i: usize, images: usize, writes: usize, constants: usize| {
            let mut reads: Vec<u64> = (0..images).map(|j| slot((i + j) % 32)).collect();
            reads.extend((0..writes).map(|j| slot(32 + (i + j) % 16)));
            reads.extend((0..constants).map(|j| slot(48 + (i + j) % 64)));
            reads.extend((0..fresh).map(|j| slot(STANDING + half * part + n * fresh + j)));
            reads
        };
        let draw = |half: usize, i: usize, pass: usize| {
            Command::NativeDraw(Box::new(NativeDraw::test_bench_draw(
                device,
                programs[i / 2 % programs.len()].clone(),
                targets[pass % TARGETS].clone(),
                set,
                layout,
                vec![i as u32; 16],
                reads(half, i, i, 6, 0, 14),
            )))
        };
        let dispatch = |half: usize, i: usize| {
            Command::native_dispatch(pipeline::NativeDispatch::test_with_reads(
                device.clone(),
                computes[i / 4 % computes.len()].clone(),
                set,
                layout,
                vec![i as u32 / 2; 16],
                reads(half, draws + i, i, 4, 2, 16),
            ))
        };
        let heavy = || {
            Command::Copy(Copy {
                src: title.heavy[0].clone(),
                src_offset: 0,
                dst: title.heavy[1].clone(),
                dst_offset: 0,
                size: 32 << 20,
                src_lease: None,
                dst_lease: None,
            })
        };
        let list = |commands| Arc::new(RecordedList::new(commands, Vec::new(), 0, None));
        let share = |all: usize, at: usize| all * at / SECTIONS..all * (at + 1) / SECTIONS;
        // Half of the stores on each queue, behind the `at`th of `all` pieces.
        let store = |lane: u64, at: usize, all: usize| {
            let due = |at: usize| at * (stores / 2) / all;
            (due(at + 1) != due(at))
                .then(|| title.store(at::PROGRESS + 0x800 + lane * 8, Written::Value(at as u64 + 1), 8))
        };
        let section = |half: usize, s: usize| {
            let section = share(passes, s);
            let middle = section.start + section.len() / 2;
            let graphics = [section.start..middle, middle..section.end].map(|passes_here| {
                let mut commands = Vec::new();
                for pass in passes_here {
                    commands.push(Command::PipelineSync(super::super::super::sync_scope::SyncScope::FULL));
                    commands.extend((draws * pass / passes..draws * (pass + 1) / passes).map(|i| draw(half, i, pass)));
                    commands.extend(store(0, pass, passes));
                }
                list(commands)
            });
            let work = share(dispatches, s);
            let middle = work.start + work.len() * 2 / 5;
            let mut own: Vec<_> = (work.start..middle).map(|i| dispatch(half, i)).collect();
            own.extend((0..load).map(|_| heavy()));
            let mut compute = Vec::new();
            for i in middle..work.end {
                if i % 8 == 0 {
                    compute.push(Command::PipelineSync(super::super::super::sync_scope::SyncScope::FULL));
                }
                compute.push(dispatch(half, i));
                compute.extend(store(1, i, dispatches));
            }
            let [first, second] = graphics;
            [vec![first, second, list(own)], vec![list(compute)]]
        };
        let halves = if fresh == 0 { 1 } else { 2 };
        let lists = (0..halves).map(|half| (0..SECTIONS).map(|s| section(half, s)).collect()).collect();
        let fresh = Fresh::new(&title, start, slot(STANDING), part);
        Self { title, lists, fresh, _heap: heap, _keep: keep }
    }

    /// The queue calls of frame `f`, as the title makes them.
    fn calls(&self, f: u64, mut call: impl FnMut(usize, Vec<Arc<RecordedList>>)) {
        let title = &self.title;
        let list = |commands| Arc::new(RecordedList::new(commands, Vec::new(), 0, None));
        let value = |s: usize| f * SECTIONS as u64 + s as u64 + 1;
        let label = |lane: usize| at::LABELS + lane as u64 * 8;
        for (s, [graphics, compute]) in self.lists[f as usize % self.lists.len()].iter().enumerate() {
            // Graphics uses what compute made two sections ago.
            if s >= 2 {
                call(0, vec![list(vec![title.wait(label(1), value(s - 2))])]);
            }
            call(0, vec![graphics[0].clone()]);
            let turn = f as usize + s;
            let mut small = vec![Command::PipelineSync(super::super::super::sync_scope::SyncScope::FULL)];
            title.commands(Op::Fill { texture: s % TEXTURES, solid: turn % SOLIDS, memory: s % 3 == 0 }, &mut small);
            small.push(Command::PipelineSync(super::super::super::sync_scope::SyncScope::FULL));
            title.commands(Op::Sample { texture: s % TEXTURES, image: s % IMAGES }, &mut small);
            for k in 0..2 {
                small.push(title.store(at::PROGRESS + (s * 2 + k) as u64 * 8, Written::Value(value(s)), 8));
                let from = (turn * 8 + k * 64) as u64 % 0x400;
                small.push(title.memory_copy(at::SMALL + from, at::SMALL + 0x800 + (s * 2 + k) as u64 * 64, 64));
            }
            small.push(title.store(at::TIMES + s as u64 * 8, Written::GpuTimestamp, 8));
            call(0, vec![list(small)]);
            call(0, vec![graphics[1].clone(), graphics[2].clone()]);
            call(0, vec![list(vec![title.store(label(0), Written::Value(value(s)), 8)])]);
            call(1, vec![list(vec![title.wait(label(0), value(s))]), compute[0].clone()]);
            call(
                1,
                vec![list(vec![
                    title.store(at::PROGRESS + (32 + s) as u64 * 8, Written::Value(value(s)), 8),
                    title.store(label(1), Written::Value(value(s)), 8),
                ])],
            );
        }
    }
}

impl Drop for World {
    fn drop(&mut self) {
        let device = &self.title.device;
        if let Some(core) = device.core2.get() {
            core.shutdown();
        }
        if let Some(core) = device.core_threads.get() {
            core.shutdown();
        }
        let mut tables = device.views.lock().unwrap_or_else(|e| e.into_inner());
        tables.unregister(self._heap.as_ptr().addr() as u64);
        tables.unregister(self.fresh.at(0));
    }
}

/// Processor time of the process and of this thread, in milliseconds.
fn processor() -> [f64; 2] {
    let mut t = [[FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 }; 4]; 2];
    let [p, h] = &mut t;
    unsafe {
        GetProcessTimes(GetCurrentProcess(), &mut p[0], &mut p[1], &mut p[2], &mut p[3]);
        GetThreadTimes(GetCurrentThread(), &mut h[0], &mut h[1], &mut h[2], &mut h[3]);
    }
    let ms = |t: FILETIME| ((u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime)) as f64 / 1e4;
    t.map(|times| ms(times[2]) + ms(times[3]))
}

fn middle(mut times: Vec<f64>) -> f64 {
    times.sort_unstable_by(f64::total_cmp);
    times[times.len() / 2]
}

#[test]
#[ignore = "a measurement"]
fn gpu_frame() {
    let _watchdog = Watchdog::new();
    let _serial = core_memory::tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    assert!(core_memory::enabled(), "needs OLDWOLF_CORE_MEMORY=1 and the switches of the live run");
    let name = if super::super::enabled() { "new" } else { "old" };
    let list = std::env::var("OLDWOLF_FRAME_DRAWS").unwrap_or_else(|_| "40,2640,9000".into());
    crate::live::init();
    let (count, load) = (number("OLDWOLF_FRAME_COUNT", 60), number("OLDWOLF_FRAME_LOAD", 0) as usize);
    let (stores, fresh) = (number("OLDWOLF_FRAME_STORES", 0) as usize, number("OLDWOLF_FRAME_FRESH", 0) as usize);
    let maps = number("OLDWOLF_FRAME_MAPS", 0) as usize;
    let warm = 20;
    for draws in list.split(',').filter_map(|v| v.trim().parse::<usize>().ok()) {
        let world = World::new(draws, load, stores, fresh);
        let device = &world.title.device;
        let mut elsewhere = (maps != 0).then(|| Elsewhere::new(&world.title, 2048));
        let mut in_frame = 0;
        world.calls(0, |_, _| in_frame += 1);
        let lanes = [Arc::new(Lane::default()), Arc::new(Lane::default())];
        lanes[1].2.store(true, Ordering::Relaxed);
        let fences = [fence(device), fence(device)];
        let mut calls = 0u64;
        let mut started = Instant::now();
        let mut before = processor();
        let mut begun: BTreeMap<u64, Instant> = BTreeMap::new();
        let (mut latency, mut title_ms) = (Vec::new(), 0.0);
        let mut done = 0;
        let mut wait = |until: u64, begun: &mut BTreeMap<u64, Instant>, latency: &mut Vec<f64>| {
            let give_up = Instant::now() + Duration::from_secs(20);
            loop {
                let value = fences[0].value().min(fences[1].value());
                while done < value {
                    done += 1;
                    if let Some(at) = begun.remove(&done) {
                        latency.push(at.elapsed().as_secs_f64() * 1e3);
                    }
                }
                if value >= until {
                    return;
                }
                assert!(Instant::now() < give_up && !device.removed.load(Ordering::Acquire), "frame {until} not done");
                std::thread::sleep(Duration::from_micros(100));
            }
        };
        let metrics = || {
            let mut native = device.native_queue.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(core) = device.core2.get() {
                core.shared.metrics.flush_into_native_queue(&mut native);
            } else if let Some(core) = device.core_threads.get() {
                core.test_metrics().flush_into_native_queue(&mut native);
            }
            let totals = std::mem::take(&mut native.totals);
            (totals, native.wait_diag.format_and_reset(0, Duration::ZERO, Duration::ZERO))
        };
        let recorders = || {
            let Some(core) = device.core2.get() else { return [0; 6] };
            let s = &core.shared.stats;
            let part = |part| &s.parts[part as usize];
            use super::super::Part::{JobRun, Settle};
            [&s.segments, &s.record_ns, &s.order_ns, part(JobRun), part(Settle), &s.synced]
                .map(|n| n.load(Ordering::Relaxed))
        };
        let mut recorded = [0; 6];
        for f in 0..warm + count {
            // The numbers of a frame are its place, from one.
            wait((f + 1).saturating_sub(2), &mut begun, &mut latency);
            if f == warm {
                wait(f, &mut begun, &mut latency);
                let _ = metrics();
                recorded = recorders();
                latency.clear();
                (calls, title_ms) = (0, 0.0);
                (started, before) = (Instant::now(), processor());
            }
            crate::copy_backing::end_frame_for_test();
            world.fresh.fill(&world.title, f);
            begun.insert(f + 1, Instant::now());
            let own = processor()[1];
            let (mut call, mut mapped) = (0, 0);
            world.calls(f, |lane, lists| {
                calls += 1;
                call += 1;
                while let Some(pages) = elsewhere.as_mut().filter(|_| mapped * in_frame < maps * call) {
                    pages.map();
                    mapped += 1;
                }
                assert_eq!(device.schedule_core_threads(&lanes[lane], Work::Execute(lists)), com::OK);
            });
            for (lane, fence) in fences.iter().enumerate() {
                assert_eq!(device.schedule_core_threads(&lanes[lane], Work::Signal(fence.clone(), f + 1)), com::OK);
            }
            title_ms += processor()[1] - own;
        }
        wait(warm + count, &mut begun, &mut latency);
        let n = count as f64;
        let wall = started.elapsed().as_secs_f64() * 1e3 / n;
        let after = processor();
        let (totals, causes) = metrics();
        let now = recorders();
        let [segments, record, order, job, settle, synced] = std::array::from_fn(|i| (now[i] - recorded[i]) as f64 / n);
        let ms = |d: Duration| d.as_secs_f64() * 1e3 / n;
        println!("side queue {}: {} batches", crate::live::int(crate::live::Id::SideQueue), super::super::ASIDE_EVER.swap(0, Ordering::Relaxed));
        println!(
            "frame {name} | draws={draws} load={load} stores={stores} fresh={fresh} maps={maps} synced={synced:.0} calls={:.0} wall_ms={wall:.2} latency_ms={:.2} gpu_ms={:.2} cpu_ms={:.2} title_ms={:.2} submits={:.1} segments={segments:.0} recorders_ms={:.2} of_it_segments_ms={:.2} settle_ms={:.2} order_ms={:.2} record_ms={:.2} prepare_ms={:.2} publish_ms={:.2} submit_wait_ms={:.2} | all {count} frames: {causes}",
            calls as f64 / n,
            middle(latency),
            ms(totals.gpu),
            (after[0] - before[0] - (after[1] - before[1])) / n,
            title_ms / n,
            totals.batches as f64 / n,
            job / 1e6,
            record / 1e6,
            settle / 1e6,
            order / 1e6,
            ms(totals.record),
            ms(totals.prepare),
            ms(totals.publish),
            ms(totals.submit_wait),
        );
    }
}
