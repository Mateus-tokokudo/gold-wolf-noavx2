//! Recorders bring the same descriptors up to date at the same time.

use std::{ptr, time::Instant};

use super::{
    super::{
        ViewHeapDesc, gpu_address,
        record_bench::{make_bench_device, make_buf, make_rt},
    },
    entries::Lane,
    *,
};
use crate::{
    com::This,
    guest::core_memory::{self, tests::TestSection},
};

const IMAGES: u64 = 48;
const SOURCES: u64 = 160;
/// Bytes of a buffer view of title memory.
const VIEW: u64 = 64;

/// A table shaders see, whose last slots are for comparison, and one that
/// they do not, with the descriptors the title copies from: [`SOURCES`] of
/// all kinds, an empty one, and buffer views of title memory.
struct World {
    device: Ref<Device>,
    table: Vec<[u64; 4]>,
    source: Vec<[u64; 4]>,
    _made: Vec<Ref<Resource>>,
    memory: Option<TitleMemory>,
}

/// And the turn of the tests that map something.
struct TitleMemory(TestSection, std::sync::MutexGuard<'static, ()>);

// SAFETY: threads that share a world leave the section alone.
unsafe impl Sync for TitleMemory {}

impl World {
    fn new(slots: u64) -> Self {
        Self::with_views(slots, 0)
    }

    fn with_views(slots: u64, views: u64) -> Self {
        let device = make_bench_device();
        let table = vec![[0u64; 4]; (slots + SOURCES + 1 + views) as usize];
        let source = vec![[0u64; 4]; (SOURCES + 1 + views) as usize];
        let mut world = Self { device, table, source, _made: Vec::new(), memory: None };
        let raw: This = (&*world.device as *const Device).cast_mut().cast();
        {
            let shared = world.device.native_queue.lock().unwrap().native.clone();
            let mut tables = world.device.views.lock().unwrap();
            tables.native_setup = Some((world.device.gpu.clone(), shared));
            for (heap, flags) in [(&world.table, 1), (&world.source, 0)] {
                let desc = ViewHeapDesc { kind: 0, count: heap.len() as u32, flags, nodes: 1 };
                assert!(tables.register(&world.device, heap.as_ptr() as u64, desc));
            }
        }
        for index in 0..SOURCES {
            let at = world.source.as_ptr() as u64 + index * 32;
            let made = if index < IMAGES {
                let storage = index % 3 == 0;
                let image = make_rt(&world.device, 16, 16, if storage { 4 } else { 1 });
                image.image().unwrap().initialize();
                let resource = (&*image as *const Resource).cast_mut().cast();
                unsafe {
                    if storage {
                        unordered_view(raw, resource, ptr::null_mut(), ptr::null(), at);
                    } else {
                        shader_view(raw, resource, ptr::null(), at);
                    }
                }
                image
            } else {
                let buffer = make_buf(&world.device, 4096);
                let resource: This = (&*buffer as *const Resource).cast_mut().cast();
                let address = unsafe { gpu_address(resource) };
                if index % 2 == 0 {
                    let size = 256 + (index as u32 % 8) * 256;
                    let desc = [address as u32, (address >> 32) as u32, size];
                    unsafe { constant(raw, desc.as_ptr(), at) };
                } else {
                    // R32_UINT elements from the fourth on.
                    let desc = [42u32, 1, 4, 0, 64 + index as u32, 0, 0, 0, 0, 0];
                    unsafe { unordered_view(raw, resource, ptr::null_mut(), desc.as_ptr().cast(), at) };
                }
                buffer
            };
            world._made.push(made);
        }
        if views != 0 {
            world.view_memory(views);
        }
        world
    }

    /// Structured buffer views, one behind the other in a section, each twice:
    /// with an object, and all in its record (`PLAIN_SLOTS`).
    fn view_memory(&mut self, views: u64) {
        let serial = core_memory::tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let size = (views * VIEW).next_multiple_of(64 << 10) as usize;
        let section = TestSection::new(size).unwrap();
        let base = section.title().as_ptr() as u64;
        core_memory::section_opened(section.handle, size as u64, true);
        core_memory::view_mapped(base as usize, size, section.handle, 0);
        let raw: This = (&*self.device as *const Device).cast_mut().cast();
        let resource = ResourceDesc {
            dimension: 1,
            alignment: 0,
            width: VIEW,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
        };
        for view in 0..views {
            let address = base + view / 2 * VIEW;
            crate::live::set_for_test(crate::live::Id::PlainSlots, (view % 2) as i64);
            let desc = [0u32, 1, 0, 0, 0, 0, VIEW as u32 / 16, 16, 0, 0, address as u32, (address >> 32) as u32];
            let at = self.source.as_ptr() as u64 + (SOURCES + 1 + view) * 32;
            unsafe { create_placed_srv(raw, &resource, desc.as_ptr(), at) };
        }
        crate::live::set_for_test(crate::live::Id::PlainSlots, 0);
        self.memory = Some(TitleMemory(section, serial));
    }

    /// Lets go of the tables and of all that was replaced in them.
    fn end(&self) {
        let mut tables = self.device.views.lock().unwrap();
        tables.unregister(self.at(0));
        tables.unregister(self.source.as_ptr() as u64);
        drop(tables);
        self.device.native_queue.lock().unwrap().native.lock().unwrap().retired.clear();
    }

    fn at(&self, slot: u64) -> u64 {
        self.table.as_ptr() as u64 + slot * 32
    }

    /// The title copies a record itself, or clears the slot.
    fn copy(&self, slot: u64, source: u64) {
        // SAFETY: both are slots of our heaps; nobody else writes this one.
        unsafe {
            ptr::copy_nonoverlapping(
                (self.source.as_ptr() as u64 + source * 32) as *const u64,
                self.at(slot) as *mut u64,
                4,
            );
        }
    }
}

impl Drop for World {
    fn drop(&mut self) {
        let Some(TitleMemory(section, _serial)) = self.memory.take() else { return };
        let title = section.title();
        core_memory::view_unmapping(title.as_ptr().addr(), title.len());
        core_memory::flush_binds(&self.device.gpu);
        // SAFETY: nothing else is on this device.
        let _ = unsafe { self.device.gpu.device.device_wait_idle() };
    }
}

struct Random(u64);

impl Random {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) % n
    }
}

#[test]
fn gpu_recorders_sync_the_same_slots_side_by_side() {
    const SLOTS: u64 = 4096;
    let title_views = if core_memory::enabled() { 96 } else { 0 };
    let world = World::with_views(SLOTS, title_views);
    let sources = SOURCES + 1 + title_views;
    let device = &world.device;
    let mut random = Random(0x5eed_1234_5678_9abc);
    let lanes = super::super::bindless::handle_stale_records();
    let mut spans = Out::default();
    spans.begin(true);
    let lanes = lanes && spans.spans.on();
    if !lanes {
        println!("the short ways of plain views are NOT TRIED: set OLDWOLF_CORE_MEMORY=1 and OLDWOLF_COPY_BACKING=1");
    }
    let lanes_before = lane_counts();
    let light_before = super::super::bindless::light::counts();
    let mut expected = vec![SOURCES; SLOTS as usize];
    // What one recorder that has the tables to itself makes of each source.
    for source in 0..sources {
        world.copy(SLOTS + source, source);
    }
    let reference: Vec<_> = {
        let mut tables = device.views.lock().unwrap();
        let metas = (0..sources).map(|source| tables.sync_and_meta_static(device, world.at(SLOTS + source))).collect();
        tables.flush();
        metas
    };
    let views: Vec<Arc<View>> = {
        let tables = device.views.read().unwrap();
        (0..IMAGES).map(|source| tables.image_slot_unchecked(world.at(SLOTS + source)).expect("an image")).collect()
    };
    {
        let tables = device.views.read().unwrap();
        let bindless = tables.bindless.as_ref().unwrap();
        let slot = |view: u64| world.at(SLOTS + SOURCES + 1 + view);
        for view in (0..title_views).step_by(2) {
            assert!(matches!(tables.slot_of(slot(view)), Some(Slot::Buffer(_))), "view {view}");
            assert!(matches!(tables.slot_of(slot(view + 1)), Some(Slot::Plain { .. })), "view {view}");
            let words = |view| bindless.words_at(bindless.global(world.at(0), slot(view), 32).unwrap());
            assert_eq!(words(view), words(view + 1), "view {view}");
            let metas = [view, view + 1].map(|view| reference[(SOURCES + 1 + view) as usize].map(|(a, b, _)| (a, b)));
            assert_eq!(metas[0], metas[1], "view {view}");
        }
    }
    // What the recorders keep from round to round.
    let mut outs: Vec<Out> = (0..4).map(|_| Out::default()).collect();
    for round in 0..40 {
        for _ in 0..1500 {
            let (slot, source) = (random.below(SLOTS), random.below(sources));
            world.copy(slot, source);
            expected[slot as usize] = source;
        }
        if round % 3 == 0 {
            crate::copy_backing::advance_test_frame();
        }
        if round % 7 == 0 {
            crate::guest::advance_test_epoch();
        }
        let whole = round % 5 == 4;
        let seeds: Vec<u64> = (0..4).map(|_| random.0 ^ random.below(u64::MAX)).collect();
        let seen: Vec<Vec<(u64, Meta, usize)>> = std::thread::scope(|scope| {
            let threads: Vec<_> = seeds.into_iter().zip(&mut outs).map(|(seed, out)| {
                let (world, expected) = (&world, &expected);
                scope.spawn(move || {
                    let mut random = Random(seed | 1);
                    let mut seen = Vec::new();
                    let shift = random.below(SLOTS);
                    for run in 0..if whole { 64 } else { 40 } {
                        let tables = shared(&device.views);
                        out.begin(run % 4 != 0);
                        // Every way for plain views, next to the others.
                        if lanes && out.spans.on() {
                            const LANES: [Lane; 3] = [Lane::Off, Lane::On, Lane::Check];
                            out.lane = LANES[run as usize % 3];
                            out.buffers = LANES[run as usize / 3 % 3];
                            // Two of three runs keep them light, the others take them back.
                            out.light = run as i64 / 2 % 3;
                        }
                        let mut cursor = Cursor::new(&tables, device, out);
                        let start = if whole { shift + run * 64 } else { random.below(SLOTS) };
                        for slot in (start..start + 64).map(|slot| slot % SLOTS) {
                            let speculative = !whole && random.below(8) == 0;
                            let (meta, view) = cursor.sync(world.at(slot), speculative).expect("a slot");
                            // One that a shader may only reach keeps what it had when it is cleared.
                            if !speculative || expected[slot as usize] != SOURCES {
                                seen.push((slot, meta, view.map_or(0, |view| Arc::as_ptr(view).addr())));
                            }
                        }
                    }
                    out.end();
                    seen
                })
            }).collect();
            // Somebody who has them alone writes images again meanwhile, and
            // leaves it to the next one to send that.
            for view in &views {
                let mut tables = device.views.lock().unwrap();
                tables.bindless.as_mut().unwrap().rebind_view(view);
            }
            threads.into_iter().map(|thread| thread.join().expect("a recorder")).collect()
        });
        let tables = shared(&device.views);
        let bindless = tables.bindless.as_ref().unwrap();
        for (slot, meta, view) in seen.into_iter().flatten() {
            let source = expected[slot as usize];
            let global = bindless.global(world.at(0), world.at(slot), 32).unwrap();
            let (kind, flags, _) = reference[source as usize].unwrap();
            assert_eq!((meta.0, meta.1), (kind, flags), "round {round} slot {slot} source {source}");
            assert!(meta.2 == global || meta.2 == u32::MAX, "round {round} slot {slot}");
            let image = views.get(source as usize).map_or(0, |view| Arc::as_ptr(view).addr());
            assert_eq!(view, image, "round {round} slot {slot} source {source}");
            assert_eq!(
                bindless.words_at(global),
                bindless.words_at(bindless.global(world.at(0), world.at(SLOTS + source), 32).unwrap()),
                "round {round} slot {slot} source {source}"
            );
        }
        if whole {
            let first = bindless.global(world.at(0), world.at(0), 32).unwrap();
            for (source, view) in views.iter().enumerate() {
                // The image of a cleared slot may stay until something else goes there.
                let mut held: Vec<u64> =
                    bindless.slots_with(view).into_iter().map(|global| u64::from(global - first)).collect();
                held.retain(|&slot| slot >= SLOTS || expected[slot as usize] != SOURCES);
                let slots = (0..SLOTS).filter(|&slot| expected[slot as usize] == source as u64);
                assert_eq!(held, slots.chain([SLOTS + source as u64]).collect::<Vec<_>>(), "round {round} source {source}");
            }
        }
    }
    let counts = lane_counts();
    let [constants, constants_compared, _, buffers, buffers_compared, _, known] =
        std::array::from_fn(|at| counts[at] - lanes_before[at]);
    println!(
        "constant buffer views | written at once={constants} compared={constants_compared} different={}",
        counts[2],
    );
    println!(
        "buffer views | written at once={buffers} compared={buffers_compared} different={} met before in the frame={known}",
        counts[5],
    );
    assert_eq!((counts[2], counts[5]), (0, 0));
    let light = super::super::bindless::light::counts();
    let [same, written, came, went, compared, _] = std::array::from_fn(|at| light[at] - light_before[at]);
    println!(
        "light slots | as they were={same} written={written} became light={came} went back={went} compared={compared} different={}",
        light[5],
    );
    assert_eq!(light[5], 0);
    assert!(!lanes || came > 0 && went > 0 && compared > 0, "no slot was light");
    if lanes {
        assert!(constants > 0 && constants_compared > 0, "no constant buffer view went the short way");
        assert!(title_views == 0 || buffers > 0 && buffers_compared > 0, "no buffer view went the short way");
    }
    drop(outs);
    world.end();
}

/// What a shader sees in a slot after the title emptied it, or put something of another kind there:
/// zeros, as on the console, not the view that was there before.
#[test]
fn gpu_an_emptied_slot_reads_zeros() {
    const TEXTURE: u64 = 1;
    const STORAGE: u64 = 0;
    const TYPED: u64 = IMAGES + 1;
    const CONSTANTS: u64 = IMAGES;
    let world = World::new(64);
    let device = &world.device;
    let gpu = &device.gpu;
    if !gpu.null_descriptors {
        eprintln!("no empty views on this device");
        return;
    }
    let d = &gpu.device;
    let out = crate::memory::Buffer::new(gpu, 4096, crate::memory::Placement::Mapped).unwrap();
    let (layout, set) = {
        let mut tables = device.views.lock().unwrap();
        tables.sync(device, world.at(0));
        let bindless = tables.bindless.as_ref().unwrap();
        (bindless.layout, bindless.set)
    };
    let (module, pipeline, pool, cmd) = unsafe {
        let module = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&SIZES), None).unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let info = [vk::ComputePipelineCreateInfo::default().layout(layout).stage(stage)];
        let pipeline = d.create_compute_pipelines(vk::PipelineCache::null(), &info, None).unwrap()[0];
        let flags = vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER;
        let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family).flags(flags), None).unwrap();
        let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).unwrap()[0];
        (module, pipeline, pool, cmd)
    };
    // Widths of the sampled and the storage image, sizes of the texel buffers to read and to write,
    // and a texel of each that can be read.
    let look = |slot: u64, speculative: bool| -> [u32; 6] {
        let global = {
            let mut tables = device.views.lock().unwrap();
            if speculative {
                tables.sync_speculative(device, world.at(slot));
            } else {
                tables.sync(device, world.at(slot));
            }
            tables.flush();
            tables.global(world.at(slot)).unwrap()
        };
        let push = [out.address as u32, (out.address >> 32) as u32, global];
        unsafe {
            out.mapping().unwrap().as_ptr().write_bytes(0xAA, 24);
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
            d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::ALL, 0, std::slice::from_raw_parts(push.as_ptr().cast(), 12));
            d.cmd_dispatch(cmd, 1, 1, 1);
            d.end_command_buffer(cmd).unwrap();
            d.queue_submit(gpu.queue, &[vk::SubmitInfo::default().command_buffers(&[cmd])], vk::Fence::null()).unwrap();
            d.queue_wait_idle(gpu.queue).unwrap();
            out.mapping().unwrap().as_ptr().cast::<[u32; 6]>().read_volatile()
        }
    };
    let holds = |source: u64, seen: [u32; 6]| {
        let elements = 64 + TYPED as u32;
        let sizes = match source {
            TEXTURE => [16, 0, 0, 0],
            STORAGE => [0, 16, 0, 0],
            TYPED => [0, 0, elements, elements],
            _ => [0; 4],
        };
        assert_eq!(seen[..4], sizes, "source {source}");
        if source != TEXTURE {
            assert_eq!(seen[4], 0, "source {source}: a texel of no image");
        }
        if source != TYPED {
            assert_eq!(seen[5], 0, "source {source}: a texel of no buffer");
        }
    };
    let empty = |slot: u64, null: bool| {
        if null {
            device.authored.write(world.at(slot), 0, Slot::Null).unwrap();
        } else {
            world.copy(slot, SOURCES);
        }
    };
    let mut slot = 0;
    for speculative in [false, true] {
        for first in [TEXTURE, STORAGE, TYPED, CONSTANTS] {
            for null in [false, true] {
                world.copy(slot, first);
                holds(first, look(slot, false));
                empty(slot, null);
                holds(SOURCES, look(slot, speculative));
                world.copy(slot, first);
                holds(first, look(slot, speculative));
                slot += 1;
            }
            for next in [TEXTURE, STORAGE, TYPED, CONSTANTS] {
                world.copy(slot, first);
                holds(first, look(slot, false));
                world.copy(slot, next);
                holds(next, look(slot, speculative));
            }
            slot += 1;
        }
    }
    unsafe {
        d.destroy_command_pool(pool, None);
        d.destroy_pipeline(pipeline, None);
        d.destroy_shader_module(module, None);
    }
    let mut tables = device.views.lock().unwrap();
    tables.unregister(world.at(0));
    tables.unregister(world.source.as_ptr() as u64);
}

/// `slot` of each view binding: its size, and a texel of those that are read (GLSL, by address).
const SIZES: [u32; 498] = [
    0x7230203, 0x10600, 0x8000b, 0x6a, 0x0, 0x20011, 0x1, 0x20011, 0x2e, 0x20011, 0x2f, 0x20011,
    0x32, 0x20011, 0x14b6, 0x20011, 0x14b8, 0x20011, 0x14b9, 0x20011, 0x14e3, 0x6000b, 0x1, 0x4c534c47,
    0x6474732e, 0x3035342e, 0x0, 0x3000e, 0x14e4, 0x1, 0xa000f, 0x5, 0x4, 0x6e69616d, 0x0, 0xc,
    0x16, 0x2a, 0x3a, 0x49, 0x60010, 0x4, 0x11, 0x1, 0x1, 0x1, 0x30047, 0x8,
    0x2, 0x50048, 0x8, 0x0, 0x23, 0x0, 0x50048, 0x8, 0x1, 0x23, 0x8, 0x40047,
    0x9, 0x6, 0x4, 0x30047, 0xa, 0x2, 0x50048, 0xa, 0x0, 0x23, 0x0, 0x40047,
    0x16, 0x21, 0x1, 0x40047, 0x16, 0x22, 0x0, 0x30047, 0x2a, 0x19, 0x40047, 0x2a,
    0x21, 0x2, 0x40047, 0x2a, 0x22, 0x0, 0x40047, 0x3a, 0x21, 0x4, 0x40047, 0x3a,
    0x22, 0x0, 0x30047, 0x49, 0x19, 0x40047, 0x49, 0x21, 0x5, 0x40047, 0x49, 0x22,
    0x0, 0x20013, 0x2, 0x30021, 0x3, 0x2, 0x30027, 0x6, 0x14e5, 0x40015, 0x7, 0x20,
    0x0, 0x4001e, 0x8, 0x6, 0x7, 0x3001d, 0x9, 0x7, 0x3001e, 0xa, 0x9, 0x40020,
    0x6, 0x14e5, 0xa, 0x40020, 0xb, 0x9, 0x8, 0x4003b, 0xb, 0xc, 0x9, 0x40015,
    0xd, 0x20, 0x1, 0x4002b, 0xd, 0xe, 0x0, 0x40020, 0xf, 0x9, 0x6, 0x30016,
    0x12, 0x20, 0x90019, 0x13, 0x12, 0x1, 0x0, 0x0, 0x0, 0x1, 0x0, 0x3001d,
    0x14, 0x13, 0x40020, 0x15, 0x0, 0x14, 0x4003b, 0x15, 0x16, 0x0, 0x4002b, 0xd,
    0x17, 0x1, 0x40020, 0x18, 0x9, 0x7, 0x40020, 0x1b, 0x0, 0x13, 0x40017, 0x1e,
    0xd, 0x2, 0x40020, 0x23, 0x14e5, 0x7, 0x90019, 0x27, 0x12, 0x1, 0x0, 0x0,
    0x0, 0x2, 0x0, 0x3001d, 0x28, 0x27, 0x40020, 0x29, 0x0, 0x28, 0x4003b, 0x29,
    0x2a, 0x0, 0x40020, 0x2d, 0x0, 0x27, 0x4002b, 0xd, 0x36, 0x2, 0x90019, 0x37,
    0x7, 0x5, 0x0, 0x0, 0x0, 0x1, 0x0, 0x3001d, 0x38, 0x37, 0x40020, 0x39,
    0x0, 0x38, 0x4003b, 0x39, 0x3a, 0x0, 0x40020, 0x3d, 0x0, 0x37, 0x4002b, 0xd,
    0x45, 0x3, 0x90019, 0x46, 0x7, 0x5, 0x0, 0x0, 0x0, 0x2, 0x0, 0x3001d,
    0x47, 0x46, 0x40020, 0x48, 0x0, 0x47, 0x4003b, 0x48, 0x49, 0x0, 0x40020, 0x4c,
    0x0, 0x46, 0x4002b, 0xd, 0x54, 0x4, 0x5002c, 0x1e, 0x59, 0x45, 0x36, 0x40017,
    0x5a, 0x12, 0x4, 0x4002b, 0xd, 0x61, 0x5, 0x40017, 0x66, 0x7, 0x4, 0x50036,
    0x2, 0x4, 0x0, 0x3, 0x200f8, 0x5, 0x50041, 0xf, 0x10, 0xc, 0xe, 0x4003d,
    0x6, 0x11, 0x10, 0x50041, 0x18, 0x19, 0xc, 0x17, 0x4003d, 0x7, 0x1a, 0x19,
    0x50041, 0x1b, 0x1c, 0x16, 0x1a, 0x4003d, 0x13, 0x1d, 0x1c, 0x50067, 0x1e, 0x1f,
    0x1d, 0xe, 0x50051, 0xd, 0x21, 0x1f, 0x0, 0x4007c, 0x7, 0x22, 0x21, 0x60041,
    0x23, 0x24, 0x11, 0xe, 0xe, 0x5003e, 0x24, 0x22, 0x2, 0x4, 0x50041, 0x2d,
    0x2e, 0x2a, 0x1a, 0x4003d, 0x27, 0x2f, 0x2e, 0x40068, 0x1e, 0x30, 0x2f, 0x50051,
    0xd, 0x31, 0x30, 0x0, 0x4007c, 0x7, 0x32, 0x31, 0x60041, 0x23, 0x33, 0x11,
    0xe, 0x17, 0x5003e, 0x33, 0x32, 0x2, 0x4, 0x50041, 0x3d, 0x3e, 0x3a, 0x1a,
    0x4003d, 0x37, 0x3f, 0x3e, 0x40068, 0xd, 0x40, 0x3f, 0x4007c, 0x7, 0x41, 0x40,
    0x60041, 0x23, 0x42, 0x11, 0xe, 0x36, 0x5003e, 0x42, 0x41, 0x2, 0x4, 0x50041,
    0x4c, 0x4d, 0x49, 0x1a, 0x4003d, 0x46, 0x4e, 0x4d, 0x40068, 0xd, 0x4f, 0x4e,
    0x4007c, 0x7, 0x50, 0x4f, 0x60041, 0x23, 0x51, 0x11, 0xe, 0x45, 0x5003e, 0x51,
    0x50, 0x2, 0x4, 0x7005f, 0x5a, 0x5b, 0x1d, 0x59, 0x2, 0xe, 0x50051, 0x12,
    0x5c, 0x5b, 0x0, 0x4007c, 0x7, 0x5d, 0x5c, 0x60041, 0x23, 0x5e, 0x11, 0xe,
    0x54, 0x5003e, 0x5e, 0x5d, 0x2, 0x4, 0x6005f, 0x66, 0x67, 0x3f, 0x45, 0x2000,
    0x50051, 0x7, 0x68, 0x67, 0x0, 0x60041, 0x23, 0x69, 0x11, 0xe, 0x61, 0x5003e,
    0x69, 0x68, 0x2, 0x4, 0x100fd, 0x10038,
];

/// What it costs to bring a descriptor up to date that the title wrote over,
/// for one recorder and for three, one at a time and side by side.
#[test]
#[ignore = "offline benchmark, run alone with the live settings"]
fn gpu_descriptor_sync_cost() {
    const SLOTS: u64 = 60 * 1024;
    const RUN: u64 = 48;
    // Of 72,600 slots that changed to a buffer view in a frame of core2-47,
    // 15,600 named one that no other did.
    const VIEWS: u64 = 13_000;
    let title_views = if core_memory::enabled() { VIEWS } else { 0 };
    let world = World::with_views(SLOTS, title_views);
    let device = &world.device;
    let runs: Vec<u64> = (0..SLOTS / RUN).map(|run| run * 1021 % (SLOTS / RUN) * RUN).collect();
    let alone = |runs: &[u64]| {
        let mut views = ViewsAccess::new(&device.views, true);
        let slots: Vec<u64> = runs.iter().flat_map(|run| (*run..run + RUN).map(|slot| world.at(slot))).collect();
        let stale: Vec<u64> = slots.into_iter().filter(|&at| views.known_static(at).is_none()).collect();
        for slots in stale.chunks(64) {
            std::hint::black_box(views.sync_statics(device, slots));
        }
    };
    let at_once = std::sync::atomic::AtomicBool::new(false);
    let light = std::sync::atomic::AtomicBool::new(false);
    let lanes = super::super::bindless::handle_stale_records();
    let together = |runs: &[u64]| {
        let mut out = Out::default();
        out.begin(crate::live::on(crate::live::Id::Core2FastSlots));
        let on = at_once.load(Ordering::Relaxed) && lanes && out.spans.on();
        out.lane = if on { Lane::On } else { Lane::Off };
        out.buffers = out.lane;
        out.light = i64::from(light.load(Ordering::Relaxed) && lanes && out.spans.on());
        for runs in runs.chunks(64) {
            let tables = shared(&device.views);
            let mut cursor = Cursor::new(&tables, device, &mut out);
            for slot in runs.iter().flat_map(|run| *run..run + RUN) {
                std::hint::black_box(cursor.sync(world.at(slot), false).is_some());
            }
        }
    };
    let mut turn = 0;
    // What the slots are written over with: all there is, or one kind.
    let from = std::cell::Cell::new((0, SOURCES, 1));
    let mut pass = |threads: usize, rewrite: bool, sync: &(dyn Fn(&[u64]) + Sync)| {
        if rewrite {
            turn += 1;
            let (first, count, step) = from.get();
            for slot in 0..SLOTS {
                world.copy(slot, first + (slot * 7 + turn) % count * step);
            }
        }
        crate::copy_backing::advance_test_frame();
        let started = Instant::now();
        std::thread::scope(|scope| {
            for runs in runs.chunks(runs.len().div_ceil(threads)) {
                scope.spawn(move || sync(runs));
            }
        });
        started.elapsed().as_nanos() as f64 / SLOTS as f64
    };
    pass(1, true, &together);
    for _ in 0..3 {
        println!(
            "descriptor sync | written over, ns per slot: alone 1={:.0} 3={:.0}, side by side 1={:.0} 3={:.0} | as before: alone {:.0} {:.0}, side by side {:.0} {:.0}",
            pass(1, true, &alone),
            pass(3, true, &alone),
            pass(1, true, &together),
            pass(3, true, &together),
            pass(1, false, &alone),
            pass(3, false, &alone),
            pass(1, false, &together),
            pass(3, false, &together),
        );
        device.native_queue.lock().unwrap().native.lock().unwrap().retired.clear();
    }
    let rest = (SOURCES - IMAGES) / 2;
    let mut kinds = vec![
        ("all kinds", (0, SOURCES, 1)),
        ("images", (0, IMAGES, 1)),
        ("constant buffers", (IMAGES, rest, 2)),
        ("typed buffers to write", (IMAGES + 1, rest, 2)),
    ];
    if title_views != 0 {
        kinds.push(("64 buffer views", (SOURCES + 1, 64, 1)));
        kinds.push(("13,000 buffer views", (SOURCES + 1, VIEWS, 1)));
    }
    for (name, sources) in kinds {
        from.set(sources);
        for (on, thin) in [(false, false), (true, false), (true, true)] {
            at_once.store(on, Ordering::Relaxed);
            light.store(thin, Ordering::Relaxed);
            // The first goes over slots of another kind.
            pass(1, true, &together);
            let [one, three] = [1, 3].map(|threads| {
                let mut times: Vec<f64> = (0..5).map(|_| pass(threads, true, &together)).collect();
                times.sort_unstable_by(f64::total_cmp);
                times[2]
            });
            pass(3, false, &together);
            let again = pass(3, false, &together);
            println!("descriptor sync | {name} over the same, plain views at once={on} light={thin}, ns per slot: 1={one:.0} 3={three:.0}, not written over 3={again:.0}");
            device.native_queue.lock().unwrap().native.lock().unwrap().retired.clear();
        }
    }
    world.end();
}

/// What a buffer view of title memory costs the title's threads, a third of
/// them the same as a frame before and the rest at new addresses: about what a
/// frame of the world writes.
#[test]
#[ignore = "offline benchmark, run alone with the live settings"]
fn gpu_placed_view_cost() {
    const THREADS: u64 = 6;
    const VIEWS: u64 = 3_700;
    const FRAMES: u64 = 30;
    const BYTES: u64 = 64;
    let world = World::new(THREADS * VIEWS);
    let memory = TestSection::new(((4 * FRAMES * THREADS * VIEWS + 4) * BYTES) as usize).unwrap();
    let base = (memory.title().as_ptr() as u64).next_multiple_of(256);
    let raw = (&*world.device as *const Device).addr();
    let views = |thread: u64, frame: u64| {
        let raw = raw as This;
        for index in 0..VIEWS {
            let turn = if index % 3 == 0 { 0 } else { frame };
            let address = base + ((turn * THREADS + thread) * VIEWS + index) * BYTES;
            let resource = ResourceDesc {
                dimension: 1,
                alignment: 0,
                width: BYTES,
                height: 1,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: 0,
                sample_count: 1,
                sample_quality: 0,
                layout: 1,
                flags: 0,
            };
            let desc = [0u32, 1, 0, 0, 0, 0, 4, 16, 0, 0, address as u32, (address >> 32) as u32];
            unsafe { create_placed_srv(raw, &resource, desc.as_ptr(), world.at(thread * VIEWS + index)) };
        }
    };
    for (what, threads, first, plain) in [
        ("one thread", 1, 0, 0),
        ("six threads", THREADS, FRAMES, 0),
        ("one thread, all in the record", 1, 2 * FRAMES, 1),
        ("six threads, all in the record", THREADS, 3 * FRAMES, 1),
    ] {
        crate::live::set_for_test(crate::live::Id::PlainSlots, plain);
        let mut best = f64::MAX;
        for frame in first..first + FRAMES {
            let started = Instant::now();
            std::thread::scope(|scope| {
                for thread in 0..threads {
                    let views = &views;
                    scope.spawn(move || views(thread, frame));
                }
            });
            let ns = started.elapsed().as_nanos() as f64 / VIEWS as f64;
            if frame >= first + FRAMES / 2 {
                best = best.min(ns);
            }
            settle(&world.device);
            crate::copy_backing::advance_test_frame();
        }
        println!("placed view | {what}: {best:.0} ns each, counts {:?}", world.device.authored.counts());
    }
    crate::live::set_for_test(crate::live::Id::PlainSlots, 0);
    let mut tables = world.device.views.lock().unwrap();
    tables.unregister(world.at(0));
    tables.unregister(world.source.as_ptr() as u64);
}

#[test]
fn a_plain_view_is_all_in_its_record() {
    let views = [(0x9_0123_4560, 64, 16), (4, 4, 0), ((1 << 38) - 4, 65_535 * 4, 0), (0x9_0000_0004, 65_535 * 4092, 4092)];
    for (address, size, stride) in views {
        let [lo, hi] = plain_words(address, size, stride).expect("one that fits");
        assert_eq!(hi >> KIND_SHIFT, NULL);
        let Slot::Plain { address: a, size: b, stride: c } = plain_of(lo, hi) else { panic!("{address:#x}") };
        assert_eq!((a, b, c), (address, size, stride));
    }
    for (address, size, stride) in [
        (0, 64, 16), (2, 64, 16), (1 << 38, 64, 16), (64, 0, 16), (64, 60, 16), (64, 6, 0), (64, 65_536 * 4, 0), (64, 6, 6), (64, 4096, 4096),
    ] {
        assert_eq!(plain_words(address, size, stride), None, "{address:#x} {size} {stride}");
    }
    assert!(matches!(plain_of(0, NULL << KIND_SHIFT), Slot::Null));
}

/// No device: only what the title has in its slots.
#[test]
fn known_bits_of_a_page_tell_which_slots_the_title_wrote_again() {
    let mut heap = vec![[0u32; 8]; PAGE + 3];
    heap[1] = [RECORD_TAG, 7, 0, 0, 0, 0, 0, 0];
    heap[PAGE + 2] = [RECORD_TAG, 9, 1, 0, 0, 0, 0, 0];
    let start = heap.as_ptr() as u64;
    let mut tables = Tables::default();
    tables.heap_slots.push(entries::HeapSlots::new(start, heap.len() as u32, 32, 0));
    let changed = |tables: &Tables, page: usize, keys: &mut [u64; PAGE]| {
        let mut slots = Vec::new();
        tables.changed_in(start + (page * PAGE * 32) as u64, keys, |at| slots.push((at - start) / 32));
        slots
    };
    let (mut first, mut last) = ([0; PAGE], [0; PAGE]);
    assert_eq!(changed(&tables, 0, &mut first), [1]);
    assert_eq!(changed(&tables, 1, &mut last), [PAGE as u64 + 2], "the page ends with the heap");
    assert!(changed(&tables, 0, &mut first).is_empty(), "nothing is new");
    // Another one, and one that is cleared.
    let words = heap.as_mut_ptr();
    unsafe {
        words.add(5).write_volatile([RECORD_TAG, 8, 0, 0, 0, 0, 0, 0]);
        words.add(1).write_volatile([0; 8]);
    }
    assert_eq!(changed(&tables, 0, &mut first), [5]);
    unsafe { words.add(1).write_volatile([RECORD_TAG, 7, 0, 0, 0, 0, 0, 0]) };
    assert_eq!(changed(&tables, 0, &mut first), [1], "the same as before it was cleared");
    assert_eq!(tables.page_out_of_sight(start + 5 * 32, 16), Some(start), "no command has named it");
    assert_eq!(tables.page_out_of_sight(start + (PAGE as u64 + 2) * 32, 16), Some(start + PAGE as u64 * 32));
}
