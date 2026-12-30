//! Tests of core 2 on the real GPU.
//!
//! [`fuzz`] makes random title programs for four queues that are correct on
//! the console: whatever one queue needs from another is waited for with a
//! label or a fence, and work on one queue is separated by barriers. What
//! such a program leaves in memory does not depend on timing, so plain CPU
//! code says what must be there, byte for byte. Threads pause at random and
//! recordings are thrown away at random.

mod frame;

use std::{
    cell::Cell,
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use super::super::{
    ALLOCATOR, Command, Copy, DEVICE11, Device, LIST, List, RESOURCE, RecordedList, Resource, ResourceDesc, This,
    VERSION, ViewHeapDesc, Written, bindless, com, core_threads, create, create_address_resource, create_allocator,
    create_committed, create_list, descriptors, labels, pipeline, placed, scheduler::{Lane, Work}, transfer,
};
use victory_hle::oldwolf_graphics::MemoryEvent;
use windows_sys::Win32::System::Memory::{
    FILE_MAP_ALL_ACCESS, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, UnmapViewOfFile,
};

use crate::{
    com::Ref,
    fence::Fence,
    guest::{
        AddressLease,
        core_memory::{self, tests::TestSection},
    },
};

thread_local! {
    static SEGMENT: Cell<Option<usize>> = const { Cell::new(None) };
}

pub(super) fn segment_work() -> Option<usize> {
    SEGMENT.with(Cell::get)
}

/// The test switches of the thread that made a core, for its own threads.
#[derive(Clone, Copy)]
pub(super) struct Flags {
    core2: Option<bool>,
    memory: bool,
}

impl Flags {
    pub(super) fn here() -> Self {
        Self { core2: super::TEST.with(Cell::get), memory: core_memory::tests::FORCE.with(Cell::get) }
    }

    pub(super) fn enter(self) {
        super::TEST.with(|on| on.set(self.core2));
        core_memory::tests::FORCE.with(|on| on.set(self.memory));
    }
}

/// Core 2 on this thread and on the threads of devices it makes.
struct On(Flags);

impl On {
    fn new() -> Self {
        let before = Flags::here();
        Flags { core2: Some(true), memory: true }.enter();
        Self(before)
    }
}

impl Drop for On {
    fn drop(&mut self) {
        self.0.enter();
        SEGMENT.with(|work| work.set(None));
        DISTURB.store(0, Ordering::Relaxed);
        THROW.store(0, Ordering::Relaxed);
    }
}

/// The timelines of the cores there are, for [`Watchdog`].
pub(super) static TIMELINES: std::sync::Mutex<Vec<(ash::Device, [ash::vk::Semaphore; 2])>> =
    std::sync::Mutex::new(Vec::new());

/// Ends the process when a test takes too long (`OLDWOLF_TEST_SECONDS`, 100).
/// Work that waits for a value nobody gives stays in the driver after the
/// process and keeps its memory, so first every value is given.
struct Watchdog(Arc<AtomicBool>);

impl Watchdog {
    fn new() -> Self {
        let done = Arc::new(AtomicBool::new(false));
        let (seen, limit) = (done.clone(), number("OLDWOLF_TEST_SECONDS", 100));
        std::thread::spawn(move || {
            let until = Instant::now() + Duration::from_secs(limit);
            while Instant::now() < until {
                if seen.load(Ordering::Relaxed) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            give_up(&format!("{limit} s are over"));
        });
        Self(done)
    }
}

/// Lets the card out of every wait there may be and ends the process.
fn give_up(why: &str) -> ! {
    eprintln!("WATCHDOG: {why}");
    for (device, semaphores) in TIMELINES.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        for &semaphore in semaphores {
            // SAFETY: a core takes its own out before it goes.
            let said = unsafe {
                let now = device.get_semaphore_counter_value(semaphore);
                let info = ash::vk::SemaphoreSignalInfo::default().semaphore(semaphore).value(1 << 40);
                (now, device.signal_semaphore(&info))
            };
            eprintln!("WATCHDOG: timeline was at {said:?}");
        }
    }
    std::thread::sleep(Duration::from_secs(4));
    std::process::exit(3);
}

impl Drop for Watchdog {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// `OLDWOLF_FUZZ_SHOW=1` prints what joins the queue, in that order.
fn show() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_FUZZ_SHOW").is_some_and(|v| v == "1"))
}

static BASE: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

fn describe(command: &Command) -> String {
    let short = |address: u64| {
        let from = BASE.iter().map(|base| base.load(Ordering::Relaxed));
        let (view, at) = from.map(|base| address.wrapping_sub(base)).enumerate().min_by_key(|&(_, at)| at).expect("two");
        format!("{at:#x}{}", if view == 0 { "" } else { "'" })
    };
    match command {
        Command::Copy(copy) => format!("copy {:#x} -> {:#x} +{:#x}", copy.src_offset, copy.dst_offset, copy.size),
        Command::Write { address, value: Written::Value(value), bytes, .. } => {
            format!("store {} = {value:#x} ({bytes})", short(*address))
        }
        Command::Write { address, .. } => format!("time {}", short(*address)),
        Command::CopyMemory { dst, src, bytes, .. } => format!("move {} -> {} +{bytes:#x}", short(*src), short(*dst)),
        Command::WaitValue { address, reference, .. } => format!("wait {} >= {reference}", short(*address)),
        Command::TextureTransfer(transfer) => {
            format!("{} {:p}", if transfer.upload { "upload" } else { "readback" }, &*transfer.image)
        }
        Command::ImageCopy(copy) => format!("image {:p} -> {:p}", &*copy.src, &*copy.dst),
        Command::Clear { target, value } => format!("clear {:p} {}", &*target.resource, value[0]),
        Command::PipelineSync(_) => "sync".into(),
        Command::NativeDispatch(_) => "dispatch".into(),
        _ => "other".into(),
    }
}

pub(super) fn joined(lane: usize, segment: &super::Segment) {
    if !show() {
        return;
    }
    let Some(execute) = &segment.keep._execute else { return };
    println!(
        "join {}lane {:x} segment {} first {} cut {} refresh {} title {} memory {} host {}",
        if segment.aside { "aside " } else { "" },
        lane & 0xffff,
        segment.number,
        segment.first,
        segment.cut,
        segment.refresh.len(),
        segment.title_writes.len(),
        segment.memory_writes.len(),
        segment.host_ops.len()
    );
    for at in segment.first..segment.first + segment.commands {
        println!("    {}", describe(execute.command(at)));
    }
}

pub(super) fn trace(_lane: usize, _command: &Command) {}

/// Longest random pause where threads hand over, in microseconds.
static DISTURB: AtomicU64 = AtomicU64::new(0);
/// One recording in this many is thrown away and made again.
static THROW: AtomicU64 = AtomicU64::new(0);

fn chance() -> u64 {
    static SEED: AtomicU64 = AtomicU64::new(0);
    mix(SEED.fetch_add(1, Ordering::Relaxed))
}

fn mix(seed: u64) -> u64 {
    let mut x = seed.wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

pub(super) fn disturb() {
    let most = DISTURB.load(Ordering::Relaxed);
    if most != 0 && chance() % 3 == 0 {
        std::thread::sleep(Duration::from_micros(chance() % most));
    }
}

pub(super) fn throw_away() -> bool {
    let one = THROW.load(Ordering::Relaxed);
    one != 0 && chance() % one == 0
}

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 += 1;
        mix(self.0)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn device() -> Ref<Device> {
    let mut out: This = std::ptr::null_mut();
    unsafe {
        assert_eq!(create(std::ptr::null(), &VERSION, &DEVICE11, &mut out), com::OK, "device");
        let device = Ref::<Device>::borrow_raw(out).expect("device");
        com::release::<Device>(out);
        device
    }
}

fn raw(device: &Ref<Device>) -> This {
    (&**device as *const Device).cast_mut().cast()
}

fn made(out: This) -> Ref<Resource> {
    unsafe {
        let resource = Ref::<Resource>::borrow_raw(out).expect("resource");
        com::release::<Resource>(out);
        resource
    }
}

fn fence(device: &Ref<Device>) -> Ref<Fence> {
    let mut out: This = std::ptr::null_mut();
    unsafe {
        assert_eq!(crate::fence::create(raw(device), 0, 0, &crate::fence::IID, &mut out), com::OK);
        let fence = Ref::<Fence>::borrow_raw(out).expect("fence");
        com::release::<Fence>(out);
        fence
    }
}

const SIDE: u32 = 128;
/// One image: 128 x 128 x 4, also what its tiled form takes.
const IMAGE: u64 = 0x1_0000;
const TEXTURES: usize = 4;
const IMAGES: usize = 5;
const BUFFERS: usize = 4;
const SOLIDS: usize = 16;
const NOTES: usize = 48;
const NOTE: u64 = 0x1000;
const LANES: usize = 4;
/// Images only shaders write, and the words in a buffer only shaders write.
const PAINTS: usize = 3;
const WORDS: usize = 8;
const WORD: u64 = 0x1100;

fn image_desc(flags: u32) -> ResourceDesc {
    ResourceDesc {
        dimension: 3,
        alignment: 0,
        width: u64::from(SIDE),
        height: SIDE,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 28,
        sample_count: 1,
        sample_quality: 0,
        layout: 0,
        flags,
    }
}

/// Where things are in the title section.
mod at {
    use super::*;
    pub(super) const LABELS: u64 = 0;
    pub(super) const PROGRESS: u64 = 0x1000;
    pub(super) const TIMES: u64 = 0x2000;
    pub(super) const SMALL: u64 = 0x3000;
    pub(super) const SMALL_BYTES: u64 = 0x1000;
    pub(super) const TEXTURE: u64 = 0x1_0000;
    pub(super) const BUFFER: u64 = TEXTURE + TEXTURES as u64 * IMAGE;
    pub(super) const SOLID: u64 = BUFFER + BUFFERS as u64 * IMAGE;
    pub(super) const NOTES_AT: u64 = SOLID + SOLIDS as u64 * IMAGE;
    pub(super) const RESULTS: u64 = NOTES_AT + NOTES as u64 * NOTE;
    pub(super) const END: u64 = (RESULTS + (TEXTURES + IMAGES) as u64 * IMAGE).next_multiple_of(0x1_0000);
}

/// What an operation touches, for order between queues.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Thing {
    Texture(usize),
    Image(usize),
    Paint(usize),
    Buffer(usize),
    Small,
    Note(usize),
    Result(usize),
    Time,
}

#[derive(Clone, Copy, Debug)]
enum Op {
    /// New bytes for a texture, by a buffer copy or a memory copy.
    Fill { texture: usize, solid: usize, memory: bool },
    /// New bytes for a texture, by a copy of an image into its memory.
    Bake { texture: usize, value: u8 },
    Sample { texture: usize, image: usize },
    Clear { image: usize, value: u8 },
    Image { from: usize, to: usize },
    Load { buffer: usize, image: usize },
    Save { image: usize, buffer: usize },
    SaveTexture { texture: usize, buffer: usize },
    Buffer { from: usize, to: usize, start: u64, end: u64 },
    Store { at: u64, value: u64, wide: bool },
    Move { from: u64, to: u64, bytes: u64 },
    /// Data, then the value that says it is there.
    Note { slot: usize, solid: usize },
    Time { slot: usize },
    Result { thing: Thing, slot: usize },
    /// A shader writes the first texel of an image.
    Paint { paint: usize, value: u32 },
    /// A shader reads the first texel and writes it into a buffer.
    Peek { paint: usize, buffer: usize, word: usize },
    /// The same from a texture in title memory.
    Fetch { texture: usize, buffer: usize, word: usize },
}

impl Op {
    fn random(r: &mut Random, notes: &mut usize, times: &mut usize, shaders: bool) -> Self {
        let (t, i, b) = (r.below(TEXTURES), r.below(IMAGES), r.below(BUFFERS));
        if shaders && r.below(4) == 0 {
            let (paint, word) = (r.below(PAINTS), r.below(WORDS));
            return match r.below(5) {
                0..2 => Op::Paint { paint, value: r.next() as u32 },
                2 => Op::Peek { paint, buffer: b, word },
                _ => Op::Fetch { texture: t, buffer: b, word },
            };
        }
        match r.below(100) {
            0..9 => Op::Fill { texture: t, solid: r.below(SOLIDS), memory: r.below(4) == 0 },
            9..18 => Op::Bake { texture: t, value: r.below(16) as u8 },
            18..38 => Op::Sample { texture: t, image: i },
            38..44 => Op::Clear { image: i, value: r.below(16) as u8 },
            44..56 => Op::Image { from: i, to: (i + 1 + r.below(IMAGES - 1)) % IMAGES },
            56..60 => Op::Load { buffer: b, image: i },
            60..66 => Op::Save { image: i, buffer: b },
            66..72 => Op::SaveTexture { texture: t, buffer: b },
            72..78 => {
                let start = r.below(0x4000) as u64 * 4;
                let end = start + 4 * (1 + r.below(((IMAGE - start) / 4) as usize) as u64);
                Op::Buffer { from: b, to: (b + 1 + r.below(BUFFERS - 1)) % BUFFERS, start, end }
            }
            78..86 => {
                let wide = r.below(2) == 0;
                let at = if wide { r.below(0x100) as u64 * 8 } else { r.below(0x200) as u64 * 4 };
                Op::Store { at, value: r.next(), wide }
            }
            86..90 => {
                let bytes = 4 * (1 + r.below(64) as u64);
                Op::Move { from: r.below(0x180) as u64 * 4, to: 0x800 + r.below(0x180) as u64 * 4, bytes }
            }
            90..96 if *notes < NOTES => {
                *notes += 1;
                Op::Note { slot: *notes - 1, solid: r.below(SOLIDS) }
            }
            _ if *times < 256 => {
                *times += 1;
                Op::Time { slot: *times - 1 }
            }
            _ => Op::Clear { image: i, value: r.below(16) as u8 },
        }
    }

    fn reads(&self) -> Option<Thing> {
        match *self {
            Op::Sample { texture, .. } | Op::SaveTexture { texture, .. } | Op::Fetch { texture, .. } => {
                Some(Thing::Texture(texture))
            }
            Op::Peek { paint, .. } => Some(Thing::Paint(paint)),
            Op::Image { from, .. } => Some(Thing::Image(from)),
            Op::Load { buffer, .. } => Some(Thing::Buffer(buffer)),
            Op::Save { image, .. } => Some(Thing::Image(image)),
            Op::Buffer { from, .. } => Some(Thing::Buffer(from)),
            Op::Result { thing, .. } => Some(thing),
            _ => None,
        }
    }

    fn writes(&self) -> Thing {
        match *self {
            Op::Fill { texture, .. } | Op::Bake { texture, .. } => Thing::Texture(texture),
            Op::Sample { image, .. } | Op::Clear { image, .. } | Op::Load { image, .. } => Thing::Image(image),
            Op::Image { to, .. } => Thing::Image(to),
            Op::Paint { paint, .. } => Thing::Paint(paint),
            Op::Save { buffer, .. }
            | Op::SaveTexture { buffer, .. }
            | Op::Peek { buffer, .. }
            | Op::Fetch { buffer, .. } => Thing::Buffer(buffer),
            Op::Buffer { to, .. } => Thing::Buffer(to),
            Op::Store { .. } | Op::Move { .. } => Thing::Small,
            Op::Note { slot, .. } => Thing::Note(slot),
            Op::Time { .. } => Thing::Time,
            Op::Result { slot, .. } => Thing::Result(slot),
        }
    }
}

fn solid(k: usize) -> u32 {
    0x0101_0101u32.wrapping_mul(0x10 + k as u32 * 11)
}

/// The same program on plain memory.
struct Model {
    memory: Vec<u8>,
    images: Vec<Vec<u8>>,
    paints: [u32; PAINTS],
}

impl Model {
    fn range(&mut self, at: u64, bytes: u64) -> &mut [u8] {
        &mut self.memory[at as usize..(at + bytes) as usize]
    }

    fn copy(&mut self, from: u64, to: u64, bytes: u64) {
        self.memory.copy_within(from as usize..(from + bytes) as usize, to as usize);
    }

    /// Textures only ever hold one value, so tiling does not matter.
    fn texture(&self, t: usize) -> Vec<u8> {
        let at = (at::TEXTURE + t as u64 * IMAGE) as usize;
        self.memory[at..at + 4].repeat(IMAGE as usize / 4)
    }

    fn run(&mut self, op: Op) {
        let buffer = |b: usize| at::BUFFER + b as u64 * IMAGE;
        match op {
            Op::Fill { texture, solid, .. } => {
                self.copy(at::SOLID + solid as u64 * IMAGE, at::TEXTURE + texture as u64 * IMAGE, IMAGE);
            }
            Op::Bake { texture, value } => self.range(at::TEXTURE + texture as u64 * IMAGE, IMAGE).fill(value * 17),
            Op::Sample { texture, image } => self.images[image] = self.texture(texture),
            Op::Clear { image, value } => self.images[image].fill(value * 17),
            Op::Image { from, to } => self.images[to] = self.images[from].clone(),
            Op::Load { buffer: b, image } => self.images[image] = self.range(buffer(b), IMAGE).to_vec(),
            Op::Save { image, buffer: b } => {
                let image = self.images[image].clone();
                self.range(buffer(b), IMAGE).copy_from_slice(&image);
            }
            Op::SaveTexture { texture, buffer: b } => {
                let image = self.texture(texture);
                self.range(buffer(b), IMAGE).copy_from_slice(&image);
            }
            Op::Buffer { from, to, start, end } => self.copy(buffer(from) + start, buffer(to) + start, end - start),
            Op::Store { at, value, wide } => {
                let bytes = if wide { 8 } else { 4 };
                self.range(at::SMALL + at, bytes).copy_from_slice(&value.to_le_bytes()[..bytes as usize]);
            }
            Op::Move { from, to, bytes } => self.copy(at::SMALL + from, at::SMALL + to, bytes),
            Op::Note { slot, solid } => {
                self.copy(at::SOLID + solid as u64 * IMAGE, at::NOTES_AT + slot as u64 * NOTE, NOTE);
                self.range(at::PROGRESS + slot as u64 * 8, 8).copy_from_slice(&(solid as u64 + 1).to_le_bytes());
            }
            Op::Time { .. } => {}
            Op::Paint { paint, value } => self.paints[paint] = value,
            Op::Peek { paint, buffer: b, word } => {
                let value = self.paints[paint];
                self.range(buffer(b) + word as u64 * WORD, 4).copy_from_slice(&value.to_le_bytes());
            }
            Op::Fetch { texture, buffer: b, word } => {
                self.copy(at::TEXTURE + texture as u64 * IMAGE, buffer(b) + word as u64 * WORD, 4);
            }
            Op::Result { thing, slot } => {
                let image = match thing {
                    Thing::Texture(t) => self.texture(t),
                    Thing::Image(i) => self.images[i].clone(),
                    _ => unreachable!(),
                };
                self.range(at::RESULTS + slot as u64 * IMAGE, IMAGE).copy_from_slice(&image);
            }
        }
    }
}

/// The title's shaders and its descriptor heap.
struct Shaders {
    heap: Vec<u64>,
    /// A heap no shader sees.
    side: Vec<u64>,
    /// The next slot of the ring behind the standing descriptors.
    next: std::cell::Cell<usize>,
    base: u64,
    textures: Vec<Ref<Resource>>,
    set: ash::vk::DescriptorSet,
    layout: ash::vk::PipelineLayout,
    paint: Arc<bindless::NativeCompute>,
    peek: Arc<bindless::NativeCompute>,
    fetch: Arc<bindless::NativeCompute>,
    paints: Vec<Ref<Resource>>,
}

impl Shaders {
    const SLOTS: u32 = 128;
    const RING: u32 = 4096;
    const SIDE: u32 = 16;
    const STRIDE: u64 = 32;

    fn new(device: &Ref<Device>, base: u64, textures: &[Ref<Resource>], paints: Vec<Ref<Resource>>) -> Self {
        let memory = |slots: u32| vec![0u64; (u64::from(slots) * Self::STRIDE / 8) as usize];
        let (heap, side) = (memory(Self::SLOTS + Self::RING), memory(Self::SIDE));
        let start = heap.as_ptr().addr() as u64;
        let native = device.native_queue.lock().unwrap_or_else(|e| e.into_inner()).native.clone();
        let (set, layout) = {
            let mut tables = device.views.lock().unwrap_or_else(|e| e.into_inner());
            tables.native_setup = Some((device.gpu.clone(), native));
            let desc = ViewHeapDesc { kind: 0, count: Self::SLOTS + Self::RING, flags: 1, nodes: 1 };
            assert!(tables.register(device, start, desc), "descriptor heap");
            let desc = ViewHeapDesc { kind: 0, count: Self::SIDE, flags: 0, nodes: 1 };
            assert!(tables.register(device, side.as_ptr().addr() as u64, desc), "side heap");
            let bindless = tables.bindless.as_ref().expect("bindless set");
            (bindless.set, bindless.layout)
        };
        let program = |words, push| bindless::NativeCompute::test_from_spirv_with(device.gpu.clone(), layout, words, None, push);
        let made = Self {
            heap,
            set,
            layout,
            paint: program(core_threads::tests::build_uav_store_and_usage_spirv(), 3),
            peek: program(core_threads::tests::build_srv_fetch_to_buf_spirv(false), 2),
            fetch: program(core_threads::tests::build_srv_fetch_to_buf_spirv(true), 2),
            side,
            next: std::cell::Cell::new(0),
            base,
            textures: textures.to_vec(),
            paints,
        };
        let standing = 2 * PAINTS + textures.len() + BUFFERS * WORDS;
        assert!(standing <= Self::SLOTS as usize);
        for index in 0..standing {
            made.author(device, index, made.slot(index));
        }
        made
    }

    /// Writes the standing descriptor `index` at a handle.
    fn author(&self, device: &Ref<Device>, index: usize, handle: u64) {
        let this = |resource: &Ref<Resource>| (&**resource as *const Resource).cast_mut().cast();
        let null = std::ptr::null_mut;
        // SAFETY: a slot of one of the heaps, and resources of the device.
        unsafe {
            if let Some(paint) = self.paints.get(index) {
                descriptors::unordered_view(raw(device), this(paint), null(), std::ptr::null(), handle);
            } else if let Some(paint) = self.paints.get(index - PAINTS) {
                descriptors::shader_view(raw(device), this(paint), std::ptr::null(), handle);
            } else if let Some(texture) = self.textures.get(index - 2 * PAINTS) {
                descriptors::shader_view(raw(device), this(texture), std::ptr::null(), handle);
            } else {
                let word = (index - 2 * PAINTS - TEXTURES) as u64;
                let (buffer, word) = (word / WORDS as u64, word % WORDS as u64);
                let address = self.base + at::BUFFER + buffer * IMAGE + word * WORD;
                let desc = [address as u32, (address >> 32) as u32, 0x100];
                descriptors::constant(raw(device), desc.as_ptr(), handle);
            }
        }
    }

    /// The descriptor at `standing` in a slot of its own, brought there in
    /// one of the ways a title has.
    fn fresh(&self, device: &Ref<Device>, standing: u64) -> u64 {
        let n = self.next.replace(self.next.get() + 1);
        let handle = self.slot(Self::SLOTS as usize + n % Self::RING as usize);
        let index = ((standing - self.slot(0)) / Self::STRIDE) as usize;
        let side = self.side.as_ptr().addr() as u64 + (n % Self::SIDE as usize) as u64 * Self::STRIDE;
        let copy = |from: u64| {
            // SAFETY: both are slots of our heaps.
            unsafe { std::ptr::copy_nonoverlapping(from as *const u8, handle as *mut u8, Self::STRIDE as usize) };
        };
        match n % 4 {
            0 => unsafe { descriptors::copy_simple(raw(device), 1, handle, standing, 0) },
            1 => self.author(device, index, handle),
            2 => {
                self.author(device, index, side);
                copy(side);
                // And the source holds something else before anyone looks.
                self.author(device, n % PAINTS, side);
            }
            _ => copy(standing),
        }
        handle
    }

    fn slot(&self, index: usize) -> u64 {
        self.heap.as_ptr().addr() as u64 + index as u64 * Self::STRIDE
    }

    fn write(&self, paint: usize) -> u64 {
        self.slot(paint)
    }

    fn read(&self, paint: usize) -> u64 {
        self.slot(PAINTS + paint)
    }

    fn texture(&self, texture: usize) -> u64 {
        self.slot(2 * PAINTS + texture)
    }

    fn word(&self, buffer: usize, word: usize) -> u64 {
        self.slot(2 * PAINTS + TEXTURES + buffer * WORDS + word)
    }

    /// `push` starts with the global numbers of `slots`.
    fn dispatch(
        &self,
        device: &Ref<Device>,
        program: &Arc<bindless::NativeCompute>,
        slots: &[u64],
        push: &[u32],
    ) -> Command {
        let slots: Vec<u64> = slots.iter().map(|&at| self.fresh(device, at)).collect();
        let mut words: Vec<u32> = {
            let tables = device.views.lock().unwrap_or_else(|e| e.into_inner());
            slots.iter().map(|&at| tables.global(at).expect("a descriptor")).collect()
        };
        words.extend(push);
        Command::native_dispatch(pipeline::NativeDispatch::test_with_reads(
            device.clone(),
            program.clone(),
            self.set,
            self.layout,
            words,
            slots,
        ))
    }
}

/// The title: its memory and what it made from it.
struct Title {
    device: Ref<Device>,
    section: TestSection,
    /// The same memory at a second address, as the title has it too.
    alias: MEMORY_MAPPED_VIEW_ADDRESS,
    memory: Ref<Resource>,
    /// Textures some descriptor keeps; the others are made when used.
    _kept: Vec<Arc<placed::Texture>>,
    textures: Vec<Ref<Resource>>,
    images: Vec<Ref<Resource>>,
    targets: Vec<Arc<descriptors::Attachment>>,
    heavy: [Ref<Resource>; 2],
    shaders: Option<Shaders>,
    list: This,
    allocator: This,
}

impl Title {
    fn new(shaders: bool) -> Self {
        core_memory::clear_test_device_caches();
        let device = device();
        let section = TestSection::new(at::END as usize).expect("section");
        section.title().fill(0);
        for k in 0..SOLIDS {
            let from = (at::SOLID + k as u64 * IMAGE) as usize;
            for word in section.title()[from..from + IMAGE as usize].chunks_exact_mut(4) {
                word.copy_from_slice(&solid(k).to_le_bytes());
            }
        }
        let alias = unsafe { MapViewOfFile(section.handle as _, FILE_MAP_ALL_ACCESS, 0, 0, at::END as usize) };
        assert!(!alias.Value.is_null(), "second view");
        let base = section.title().as_ptr().addr();
        crate::guest::host_mapping_event(MemoryEvent::SectionOpened {
            handle: section.handle,
            size: at::END,
            committed: true,
        });
        for address in [base, alias.Value.addr()] {
            crate::guest::host_mapping_event(MemoryEvent::ViewMapped {
                address,
                size: at::END as usize,
                section: section.handle,
                offset: 0,
            });
        }
        let _ = core_memory::flush_binds(&device.gpu);
        let memory = Resource::from_test_guest_buffer(&device, base as u64, at::END);
        let textures: Vec<_> = (0..TEXTURES)
            .map(|t| {
                let mut out: This = std::ptr::null_mut();
                let status = unsafe {
                    create_address_resource(
                        raw(&device),
                        base as u64 + at::TEXTURE + t as u64 * IMAGE,
                        &image_desc(0),
                        &RESOURCE,
                        &mut out,
                    )
                };
                assert_eq!(status, com::OK, "title texture");
                made(out)
            })
            .collect();
        let default = super::super::HeapProperties {
            kind: 1,
            cpu_pages: 0,
            pool: 0,
            creation_nodes: 1,
            visible_nodes: 1,
        };
        let committed = |desc: &ResourceDesc| {
            let mut out: This = std::ptr::null_mut();
            let status = unsafe {
                create_committed(raw(&device), &default, 0, desc, 0, std::ptr::null(), &RESOURCE, &mut out)
            };
            assert_eq!(status, com::OK, "committed resource");
            made(out)
        };
        // The last ones hold what goes into the textures.
        let images: Vec<_> = (0..IMAGES + TEXTURES).map(|_| committed(&image_desc(1))).collect();
        let targets = images
            .iter()
            .map(|image| descriptors::Attachment::test_color(image.clone()).expect("target"))
            .collect();
        let big = ResourceDesc { dimension: 1, width: 32 << 20, height: 1, format: 0, layout: 1, ..image_desc(0) };
        let heavy = [committed(&big), committed(&big)];
        let (mut allocator, mut list): (This, This) = (std::ptr::null_mut(), std::ptr::null_mut());
        unsafe {
            assert_eq!(create_allocator(raw(&device), 0, &ALLOCATOR, &mut allocator), com::OK);
            assert_eq!(
                create_list(raw(&device), 0, 0, allocator, std::ptr::null_mut(), &LIST, &mut list),
                com::OK
            );
        }
        let shaders = shaders.then(|| {
            // One 32-bit number per texel, written by shaders only.
            let desc = ResourceDesc { format: 42, ..image_desc(4) };
            Shaders::new(&device, base as u64, &textures, (0..PAINTS).map(|_| committed(&desc)).collect())
        });
        let kept = textures[..TEXTURES / 2].iter().filter_map(descriptors::guest_texture).collect::<Vec<_>>();
        assert_eq!(kept.len(), TEXTURES / 2);
        Self { device, section, alias, memory, _kept: kept, textures, images, targets, heavy, shaders, list, allocator }
    }

    /// One of the two addresses of `at`.
    fn either(&self, at: u64, second: bool) -> u64 {
        if second { self.alias.Value.addr() as u64 + at } else { self.base() + at }
    }

    fn base(&self) -> u64 {
        self.section.title().as_ptr().addr() as u64
    }

    fn copied(&self, dst: (&Resource, Option<u64>), src: (&Resource, Option<u64>)) -> Command {
        unsafe { transfer::test_copy(self.list, dst, src) };
        let list = unsafe { &*self.list.cast::<List>() };
        let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
        state.commands.pop().expect("texture copy refused")
    }

    fn buffer_copy(&self, from: u64, to: u64, bytes: u64) -> Command {
        Command::Copy(Copy {
            src: self.memory.clone(),
            src_offset: from,
            dst: self.memory.clone(),
            dst_offset: to,
            size: bytes,
            src_lease: Some(AddressLease::capture(self.base() + from, bytes)),
            dst_lease: Some(AddressLease::capture(self.base() + to, bytes)),
        })
    }

    fn store(&self, at: u64, value: Written, bytes: usize) -> Command {
        let address = self.base() + at;
        Command::Write { address, value, bytes, lease: AddressLease::capture(address, bytes as u64) }
    }

    fn wait(&self, at: u64, value: u64) -> Command {
        let address = self.either(at, value % 3 == 0);
        labels::observe(address, true);
        Command::WaitValue { address, comparison: 7, reference: value, wide: true }
    }

    fn memory_copy(&self, from: u64, to: u64, bytes: u64) -> Command {
        let (src, dst) = (self.either(from, bytes % 16 == 0), self.either(to, from / 4 % 2 == 0));
        Command::CopyMemory {
            dst,
            src,
            bytes: bytes as usize,
            leases: [AddressLease::capture(dst, bytes), AddressLease::capture(src, bytes)],
        }
    }

    fn commands(&self, op: Op, out: &mut Vec<Command>) {
        let buffer = |b: usize| at::BUFFER + b as u64 * IMAGE;
        let command = match op {
            Op::Fill { texture, solid, memory } => {
                let (from, to) = (at::SOLID + solid as u64 * IMAGE, at::TEXTURE + texture as u64 * IMAGE);
                if memory { self.memory_copy(from, to, IMAGE) } else { self.buffer_copy(from, to, IMAGE) }
            }
            Op::Bake { texture, value } => {
                let image = IMAGES + texture;
                out.push(Command::Clear {
                    target: self.targets[image].clone(),
                    value: [f32::from(value) / 15.0; 4],
                });
                let to = at::TEXTURE + texture as u64 * IMAGE;
                self.copied((&self.memory, Some(to)), (&self.images[image], None))
            }
            Op::Sample { texture, image } => self.copied((&self.images[image], None), (&self.textures[texture], None)),
            Op::Clear { image, value } => Command::Clear {
                target: self.targets[image].clone(),
                value: [f32::from(value) / 15.0; 4],
            },
            Op::Image { from, to } => self.copied((&self.images[to], None), (&self.images[from], None)),
            Op::Load { buffer: b, image } => {
                self.copied((&self.images[image], None), (&self.memory, Some(buffer(b))))
            }
            Op::Save { image, buffer: b } => {
                self.copied((&self.memory, Some(buffer(b))), (&self.images[image], None))
            }
            Op::SaveTexture { texture, buffer: b } => {
                self.copied((&self.memory, Some(buffer(b))), (&self.textures[texture], None))
            }
            Op::Buffer { from, to, start, end } => {
                self.buffer_copy(buffer(from) + start, buffer(to) + start, end - start)
            }
            Op::Store { at, value, wide } => {
                self.store(at::SMALL + at, Written::Value(value), if wide { 8 } else { 4 })
            }
            Op::Move { from, to, bytes } => self.memory_copy(at::SMALL + from, at::SMALL + to, bytes),
            Op::Note { slot, solid } => {
                out.push(self.buffer_copy(
                    at::SOLID + solid as u64 * IMAGE,
                    at::NOTES_AT + slot as u64 * NOTE,
                    NOTE,
                ));
                self.store(at::PROGRESS + slot as u64 * 8, Written::Value(solid as u64 + 1), 8)
            }
            Op::Paint { paint, value } => {
                let s = self.shaders.as_ref().expect("shaders");
                s.dispatch(&self.device, &s.paint, &[s.write(paint)], &[value, 0])
            }
            Op::Peek { paint, buffer: b, word } => {
                let s = self.shaders.as_ref().expect("shaders");
                s.dispatch(&self.device, &s.peek, &[s.read(paint), s.word(b, word)], &[])
            }
            Op::Fetch { texture, buffer: b, word } => {
                let s = self.shaders.as_ref().expect("shaders");
                s.dispatch(&self.device, &s.fetch, &[s.texture(texture), s.word(b, word)], &[])
            }
            Op::Time { slot } => self.store(at::TIMES + slot as u64 * 8, Written::GpuTimestamp, 8),
            Op::Result { thing, slot } => {
                let image = match thing {
                    Thing::Texture(t) => &self.textures[t],
                    Thing::Image(i) => &self.images[i],
                    _ => unreachable!(),
                };
                self.copied((&self.memory, Some(at::RESULTS + slot as u64 * IMAGE)), (image, None))
            }
        };
        out.push(command);
    }
}

impl Drop for Title {
    fn drop(&mut self) {
        unsafe {
            com::release::<List>(self.list);
            com::release::<super::super::Allocator>(self.allocator);
        }
        if let Some(core) = self.device.core2.get() {
            core.shutdown();
        }
        if let Some(core) = self.device.core_threads.get() {
            core.shutdown();
        }
        if let Some(shaders) = &self.shaders {
            let mut tables = self.device.views.lock().unwrap_or_else(|e| e.into_inner());
            tables.unregister(shaders.slot(0));
            tables.unregister(shaders.side.as_ptr().addr() as u64);
        }
        for address in [self.alias.Value.addr(), self.base() as usize] {
            crate::guest::host_mapping_event(MemoryEvent::ViewUnmapping { address, size: at::END as usize });
        }
        crate::guest::host_mapping_event(MemoryEvent::SectionClosed { handle: self.section.handle });
        unsafe { UnmapViewOfFile(self.alias) };
    }
}

/// Calls of the title on its queues, in the order it makes them.
enum Call {
    Execute(Vec<Command>),
    Signal(usize, u64),
    Wait(usize, u64),
}

/// The program for the queues, with everything between them waited for.
fn schedule(title: &Title, ops: &[Op], r: &mut Random) -> Vec<(usize, Call)> {
    let lanes: Vec<usize> = ops.iter().map(|_| r.below(LANES)).collect();
    // Who has to be past what, on another queue.
    let mut written: BTreeMap<Thing, usize> = BTreeMap::new();
    let mut read: BTreeMap<Thing, Vec<usize>> = BTreeMap::new();
    let mut needs: Vec<Vec<usize>> = Vec::with_capacity(ops.len());
    for (at, op) in ops.iter().enumerate() {
        let mut need = Vec::new();
        if let Some(thing) = op.reads() {
            need.extend(written.get(&thing));
            read.entry(thing).or_default().push(at);
        }
        let thing = op.writes();
        if thing != Thing::Time {
            need.extend(written.insert(thing, at));
            need.extend(read.remove(&thing).into_iter().flatten().filter(|&reader| reader != at));
        }
        need.sort_unstable();
        need.dedup();
        needs.push(need);
    }
    let mut announced = vec![false; ops.len()];
    for (at, need) in needs.iter().enumerate() {
        for &before in need {
            announced[before] |= lanes[before] != lanes[at];
        }
    }
    let mut calls: Vec<(usize, Call)> = Vec::new();
    let mut open: Vec<Vec<Command>> = (0..LANES).map(|_| Vec::new()).collect();
    // Newest operation of each queue its own barrier or another queue's
    // wait has put behind us.
    let mut past = [[0usize; LANES]; LANES];
    let mut signaled = [0usize; LANES];
    let mut flush = |lane: usize, open: &mut Vec<Vec<Command>>, calls: &mut Vec<(usize, Call)>| {
        if !open[lane].is_empty() {
            calls.push((lane, Call::Execute(std::mem::take(&mut open[lane]))));
        }
    };
    for (at, &op) in ops.iter().enumerate() {
        let lane = lanes[at];
        for &before in &needs[at] {
            let from = lanes[before];
            if past[lane][from] > before {
                continue;
            }
            if from == lane {
                open[lane].push(Command::PipelineSync(super::super::sync_scope::SyncScope::FULL));
            } else if signaled[from] > before && r.below(2) == 0 {
                flush(lane, &mut open, &mut calls);
                calls.push((lane, Call::Wait(from, before as u64 + 1)));
            } else {
                open[lane].push(title.wait(at::LABELS + from as u64 * 8, before as u64 + 1));
            }
            past[lane][from] = before + 1;
        }
        title.commands(op, &mut open[lane]);
        if announced[at] {
            open[lane].push(title.store(at::LABELS + lane as u64 * 8, Written::Value(at as u64 + 1), 8));
        }
        if r.below(12) == 0 {
            // A place for each queue: nothing puts these in an order.
            let part = (32 << 20) / LANES as u64;
            open[lane].push(Command::Copy(Copy {
                src: title.heavy[0].clone(),
                src_offset: lane as u64 * part,
                dst: title.heavy[1].clone(),
                dst_offset: lane as u64 * part,
                size: part,
                src_lease: None,
                dst_lease: None,
            }));
            open[lane].push(Command::PipelineSync(super::super::sync_scope::SyncScope::FULL));
        }
        if r.below(9) == 0 {
            let lane = r.below(LANES);
            flush(lane, &mut open, &mut calls);
            if r.below(2) == 0 {
                calls.push((lane, Call::Signal(lane, at as u64 + 1)));
                signaled[lane] = at + 1;
            }
        }
    }
    for lane in 0..LANES {
        flush(lane, &mut open, &mut calls);
        calls.push((lane, Call::Signal(lane, u64::MAX / 2)));
    }
    calls
}

/// Whether the environment picks the core instead of the test, to run the
/// same programs on the old one.
fn from_environment() -> bool {
    std::env::var_os("OLDWOLF_FUZZ_CORE").is_some_and(|v| v == "env")
}

fn number(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Pages the title maps where nothing of ours looks: all of them once, then
/// the next one each time.
struct Elsewhere {
    section: usize,
    pages: usize,
    next: usize,
}

impl Elsewhere {
    const AT: usize = 0x7a20_0000_0000;
    const PAGE: usize = 0x1_0000;

    fn new(title: &Title, pages: usize) -> Self {
        let mut elsewhere = Self { section: title.section.handle, pages, next: 0 };
        (0..pages).for_each(|_| elsewhere.map());
        elsewhere
    }

    fn map(&mut self) {
        let address = Self::AT + self.next % self.pages * Self::PAGE;
        self.next += 1;
        crate::guest::host_mapping_event(MemoryEvent::ViewUnmapping { address, size: Self::PAGE });
        crate::guest::host_mapping_event(MemoryEvent::ViewMapped {
            address,
            size: Self::PAGE,
            section: self.section,
            offset: 0,
        });
    }
}

impl Drop for Elsewhere {
    fn drop(&mut self) {
        crate::guest::host_mapping_event(MemoryEvent::ViewUnmapping {
            address: Self::AT,
            size: self.pages * Self::PAGE,
        });
    }
}

/// One random program; what is wrong afterwards.
fn fuzz(seed: u64, count: usize, shaders: bool) -> Vec<String> {
    // Both ways of putting new textures into the tables.
    crate::live::set_for_test(crate::live::Id::Core2TablesOnce, (seed % 2) as i64);
    // And images made when a recorder meets them, or when the card asks.
    crate::live::set_for_test(crate::live::Id::Core2ImagesAhead, [0, 256][(seed / 2 % 2) as usize]);
    crate::live::set_for_test(crate::live::Id::TextureRoom, (seed / 4 % 2) as i64);
    crate::live::set_for_test(crate::live::Id::TextureFresh, (seed / 8 % 2) as i64);
    crate::live::set_for_test(crate::live::Id::Core2AheadNewest, ((seed / 2 + seed / 8) % 2) as i64);
    crate::live::set_for_test(crate::live::Id::Core2SeenFirst, ((seed / 2 + seed / 4) % 2) as i64);
    crate::live::set_for_test(crate::live::Id::TextureKeep, ((seed / 4 + seed / 8) % 2) as i64);
    crate::live::set_for_test(crate::live::Id::TextureTails, ((seed + seed / 2) % 2) as i64);
    crate::live::set_for_test(crate::live::Id::TextureTailsOld, ((seed + seed / 4) % 2) as i64);
    crate::live::set_for_test(crate::live::Id::TextureHeal, (seed / 3 % 2) as i64);
    crate::live::set_for_test(crate::live::Id::TextureWritten, ((seed + seed / 5) % 2) as i64);
    crate::live::set_for_test(crate::live::Id::EvictAside, ((seed + seed / 8) % 2) as i64);
    crate::live::set_for_test(crate::live::Id::Core2FlushPending, ((seed / 2 + seed / 8) % 2) as i64);
    // As on a full card.
    crate::live::set_for_test(crate::live::Id::TailsFirst, ((seed / 2 + seed / 4 + seed / 8) % 2) as i64);
    crate::live::set_for_test(crate::live::Id::SideQueue, number("OLDWOLF_FUZZ_ASIDE", seed / 3 % 3) as i64);
    super::super::bindless::SHORT_AT.store(u64::MAX, Ordering::Relaxed);
    let mut r = Random(seed << 32);
    let title = Title::new(shaders);
    let mut model = Model {
        memory: title.section.title().to_vec(),
        images: vec![vec![0; IMAGE as usize]; IMAGES],
        paints: [0; PAINTS],
    };
    let mut ops = Vec::new();
    // Every texture and image starts with known contents.
    for t in 0..TEXTURES {
        ops.push(Op::Fill { texture: t, solid: t, memory: false });
    }
    for i in 0..IMAGES {
        ops.push(Op::Clear { image: i, value: i as u8 });
    }
    let paints = if shaders { PAINTS } else { 0 };
    for paint in 0..paints {
        ops.push(Op::Paint { paint, value: paint as u32 + 1 });
    }
    let (mut notes, mut times) = (0, 0);
    while ops.len() < count {
        ops.push(Op::random(&mut r, &mut notes, &mut times, shaders));
    }
    for t in 0..TEXTURES {
        ops.push(Op::Result { thing: Thing::Texture(t), slot: t });
    }
    for i in 0..IMAGES {
        ops.push(Op::Result { thing: Thing::Image(i), slot: TEXTURES + i });
    }
    for paint in 0..paints {
        ops.push(Op::Peek { paint, buffer: 0, word: paint });
    }
    for &op in &ops {
        model.run(op);
    }
    let calls = schedule(&title, &ops, &mut r);
    if show() {
        BASE[0].store(title.base(), Ordering::Relaxed);
        BASE[1].store(title.alias.Value.addr() as u64, Ordering::Relaxed);
        for (at, op) in ops.iter().enumerate() {
            println!("op {} {op:?}", at + 1);
        }
        for (t, texture) in title.textures.iter().enumerate() {
            println!("texture {t} {:p}", &**texture);
        }
        for (i, image) in title.images.iter().enumerate() {
            println!("image {i} {:p}", &**image);
        }
        for (lane, call) in &calls {
            match call {
                Call::Execute(commands) => {
                    println!("lane {lane} execute");
                    commands.iter().for_each(|command| println!("    {}", describe(command)));
                }
                Call::Signal(fence, value) => println!("lane {lane} signal {fence} {value}"),
                Call::Wait(fence, value) => println!("lane {lane} wait {fence} {value}"),
            }
        }
    }
    let lanes: Vec<_> = (0..LANES).map(|_| Arc::new(Lane::default())).collect();
    // The first one is for graphics.
    lanes[1..].iter().for_each(|lane| lane.2.store(true, Ordering::Relaxed));
    let fences: Vec<_> = (0..LANES).map(|_| fence(&title.device)).collect();

    // The title's CPU: a value it sees must not be ahead of its data.
    let early = Arc::new(AtomicU64::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let watcher = {
        let (early, stop, base) = (early.clone(), stop.clone(), title.base());
        std::thread::spawn(move || {
            let mut seen = [false; NOTES];
            while !stop.load(Ordering::Acquire) {
                for (slot, seen) in seen.iter_mut().enumerate().filter(|(_, seen)| !**seen) {
                    let progress = base + at::PROGRESS + slot as u64 * 8;
                    let value = unsafe { (*(progress as *const AtomicU64)).load(Ordering::Acquire) };
                    if value == 0 {
                        continue;
                    }
                    *seen = true;
                    let data = (base + at::NOTES_AT + slot as u64 * NOTE) as *const u32;
                    let wanted = solid(value as usize - 1);
                    if (0..NOTE as usize / 4).any(|w| unsafe { data.add(w).read_volatile() } != wanted) {
                        early.fetch_add(1, Ordering::Relaxed);
                    }
                }
                std::hint::spin_loop();
            }
        })
    };
    let mut errors = Vec::new();
    // Mappings change all the time, under every lease that was taken.
    let mut elsewhere = Elsewhere::new(&title, 16);
    for (lane, call) in calls {
        (0..r.below(3)).for_each(|_| elsewhere.map());
        let work = match call {
            Call::Execute(commands) => {
                Work::Execute(vec![Arc::new(RecordedList::new(commands, Vec::new(), 0, None))])
            }
            Call::Signal(fence, value) => Work::Signal(fences[fence].clone(), value),
            Call::Wait(fence, value) => Work::Wait(fences[fence].clone(), value),
        };
        if title.device.schedule_core_threads(&lanes[lane], work) != com::OK {
            errors.push("a queue call was refused".into());
            break;
        }
        disturb();
    }
    let until = Instant::now() + Duration::from_secs(20);
    while fences.iter().any(|fence| fence.value() < u64::MAX / 2) {
        if Instant::now() > until || title.device.removed.load(Ordering::Acquire) {
            errors.push(format!(
                "not finished: fences {:x?} labels {:?} removed {}",
                fences.iter().map(|fence| fence.value()).collect::<Vec<_>>(),
                (0..LANES)
                    .map(|l| unsafe { *((title.base() + at::LABELS + l as u64 * 8) as *const u64) })
                    .collect::<Vec<_>>(),
                title.device.removed.load(Ordering::Acquire)
            ));
            // Taking the title down would wait for the card without an end,
            // and the next program must not go to a card that hangs.
            give_up(&format!("seed {seed}: {}", errors.join(", ")));
        }
        std::thread::sleep(Duration::from_micros(200));
    }
    stop.store(true, Ordering::Release);
    watcher.join().expect("watcher");
    let early = early.load(Ordering::Relaxed);
    if early != 0 {
        errors.push(format!("{early} values seen before their data"));
    }
    if errors.is_empty() {
        let memory = title.section.title();
        let mut compare = |name: String, at: u64, bytes: u64| {
            let (at, end) = (at as usize, (at + bytes) as usize);
            let wrong = memory[at..end].iter().zip(&model.memory[at..end]).filter(|(a, b)| a != b).count();
            if wrong != 0 {
                let first = (at..end).find(|&i| memory[i] != model.memory[i]).expect("a difference") & !3;
                let word = |from: &[u8]| u32::from_le_bytes(from[first..first + 4].try_into().expect("four bytes"));
                errors.push(format!(
                    "{name}: {wrong} bytes wrong, first at {:#x}: {:08x} instead of {:08x}",
                    first - at,
                    word(memory),
                    word(&model.memory)
                ));
            }
        };
        compare("progress".into(), at::PROGRESS, NOTES as u64 * 8);
        compare("small".into(), at::SMALL, at::SMALL_BYTES);
        for t in 0..TEXTURES {
            compare(format!("texture {t} memory"), at::TEXTURE + t as u64 * IMAGE, IMAGE);
            compare(format!("texture {t} sampled"), at::RESULTS + t as u64 * IMAGE, IMAGE);
        }
        for i in 0..IMAGES {
            compare(format!("image {i}"), at::RESULTS + (TEXTURES + i) as u64 * IMAGE, IMAGE);
        }
        for b in 0..BUFFERS {
            compare(format!("buffer {b}"), at::BUFFER + b as u64 * IMAGE, IMAGE);
        }
        compare("notes".into(), at::NOTES_AT, NOTES as u64 * NOTE);
        for slot in 0..times {
            let time = unsafe { *((title.base() + at::TIMES + slot as u64 * 8) as *const u64) };
            if time == 0 {
                errors.push(format!("time {slot} was never written"));
            }
        }
    }
    errors
}

/// The title makes the same buffer view again and again. It names one object
/// for as long as the memory behind it stays as it is, and not longer.
#[test]
fn a_buffer_view_made_again_is_the_same_until_its_memory_moves() {
    let _serial = core_memory::tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _on = On::new();
    let title = Title::new(true);
    let shaders = title.shaders.as_ref().expect("shaders");
    let resource = ResourceDesc { dimension: 1, width: IMAGE, height: 1, format: 0, layout: 1, ..image_desc(0) };
    let make = |at: usize, address: u64, first: u32| {
        let mut desc = [0u32; 16];
        (desc[1], desc[2], desc[4], desc[6], desc[7]) = (1, 0x1688, first, 16, 16);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        let handle = shaders.slot(Shaders::SLOTS as usize + at);
        // SAFETY: a slot of the heap, and what the call writes there.
        unsafe {
            descriptors::create_placed_srv(raw(&title.device), &resource, desc.as_ptr(), handle);
            (handle as *const [u32; 3]).read_unaligned()
        }
    };
    let (near, far) = (title.base() + at::BUFFER, title.alias.Value.addr() as u64 + at::BUFFER);
    let first = make(0, near, 0);
    if !descriptors::lazy() {
        return;
    }
    assert_eq!(make(1, near, 0), first);
    assert_ne!(make(2, near, 1), first, "another element");
    assert_ne!(make(3, near + IMAGE, 0), first, "another address");
    let other = make(4, far, 0);
    assert_ne!(other, first, "the same memory at another address");
    // Something else is mapped: neither of them moved.
    crate::guest::advance_test_epoch();
    assert_eq!((make(5, near, 0), make(6, far, 0)), (first, other));
    let view = |address: u64| MemoryEvent::ViewMapped {
        address: (address - at::BUFFER) as usize,
        size: at::END as usize,
        section: title.section.handle,
        offset: 0,
    };
    crate::guest::host_mapping_event(MemoryEvent::ViewUnmapping {
        address: title.alias.Value.addr(),
        size: at::END as usize,
    });
    crate::guest::host_mapping_event(view(far));
    assert_eq!(make(7, near, 0), first, "this one stays");
    let moved = make(8, far, 0);
    assert_ne!(moved, other, "and this one is made again");
    assert_eq!(make(9, far, 0), moved);
}

/// Five threads write descriptors as the title does: a constant buffer and a
/// buffer view in turn, each thread into its part of the ring.
#[test]
#[ignore = "a measurement"]
fn descriptor_writers() {
    let _serial = core_memory::tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _on = On::new();
    let title = Title::new(true);
    let shaders = title.shaders.as_ref().expect("shaders");
    const THREADS: usize = 5;
    let (part, rounds) = (Shaders::RING as usize / THREADS, 40);
    let device = raw(&title.device).addr();
    let resource = ResourceDesc { dimension: 1, width: IMAGE, height: 1, format: 0, layout: 1, ..image_desc(0) };
    let (ring, base) = (shaders.slot(Shaders::SLOTS as usize), title.base() + at::BUFFER);
    for _ in 0..3 {
        let flags = Flags::here();
        let started = Instant::now();
        std::thread::scope(|scope| {
            for thread in 0..THREADS {
                scope.spawn(move || {
                    flags.enter();
                    let device = device as This;
                    for n in 0..part * rounds {
                        let handle = ring + ((thread * part + n % part) as u64) * Shaders::STRIDE;
                        // SAFETY: a slot of the heap, and memory of the title.
                        unsafe {
                            if n % 2 == 0 {
                                let desc = [(base + (n as u64 % 16) * 256) as u32, (base >> 32) as u32, 256];
                                descriptors::constant(device, desc.as_ptr(), handle);
                            } else {
                                let mut desc = [0u32; 16];
                                (desc[1], desc[2], desc[6], desc[7]) = (1, 0x1688, 64, 16);
                                (desc[10], desc[11]) = (base as u32, (base >> 32) as u32);
                                descriptors::create_placed_srv(device, &resource, desc.as_ptr(), handle);
                            }
                        }
                    }
                });
            }
        });
        let wrote = started.elapsed();
        let settled = descriptors::settle(&title.device);
        println!(
            "descriptor writers | lazy={} threads={THREADS} writes={} wall_ms={:.2} ns_per_write={:.0} settled={settled} settle_ms={:.2}",
            descriptors::lazy(), THREADS * part * rounds, wrote.as_secs_f64() * 1e3,
            wrote.as_nanos() as f64 / (part * rounds) as f64, (started.elapsed() - wrote).as_secs_f64() * 1e3,
        );
    }
}

/// A tail has the small levels of its texture, byte for byte as the title's
/// memory has them. The view shows it while there is no image and again when
/// the image is gone, and it follows what the title writes.
#[test]
fn gpu_a_tail_is_the_small_levels() {
    use super::super::tails::{self, Tails};
    use ash::vk;
    let _serial = core_memory::tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    crate::live::init();
    let _on = On::new();
    let title = Title::new(false);
    let device = &title.device;
    let from = at::TEXTURE as usize;
    let mut random = Random(7);
    let mut write = |salt: u64| {
        for word in title.section.title()[from..from + TEXTURES * IMAGE as usize].chunks_exact_mut(8) {
            word.copy_from_slice(&(random.next() ^ salt).to_le_bytes());
        }
    };
    write(0);
    // Blocks of 16 bytes, texels of 4 and of 1, and a side that is no power of
    // two. Each in 128 KiB of its own.
    let descs = [(98, 256, 256, 9), (28, 128, 64, 8), (61, 200, 120, 5)].map(|(format, width, height, mips)| {
        ResourceDesc { format, width, height, mip_levels: mips, layout: 0x105, ..image_desc(0) }
    });
    let heap = vec![0u8; descs.len() * 32];
    let start = heap.as_ptr() as u64;
    {
        let shared = device.native_queue.lock().unwrap().native.clone();
        let mut tables = device.views.lock().unwrap();
        tables.native_setup = Some((device.gpu.clone(), shared));
        let count = descs.len() as u32;
        assert!(tables.register(device, start, ViewHeapDesc { kind: 0, count, flags: 1, nodes: 1 }));
    }
    let places: Vec<u64> = (0..descs.len() as u64).map(|k| title.base() + at::TEXTURE + k * 0x1_4000).collect();
    for (k, desc) in descs.iter().enumerate() {
        let mut words = [0u32; 16];
        (words[0], words[1], words[2], words[5]) = (desc.format, 4, 5768, u32::from(desc.mip_levels));
        (words[10], words[11]) = (places[k] as u32, (places[k] >> 32) as u32);
        unsafe { descriptors::create_placed_srv(raw(device), desc, words.as_ptr(), start + k as u64 * 32) };
    }
    descriptors::settle(device);
    let views: Vec<_> = {
        let tables = device.views.lock().unwrap();
        (0..descs.len() as u64)
            .map(|k| match tables.view(start + k * 32) {
                Some(descriptors::Slot::Image(view)) => view.clone(),
                _ => panic!("no view {k}"),
            })
            .collect()
    };
    let black: Vec<_> = views.iter().map(|view| view.handle()).collect();
    let tails = Tails::default();
    for (view, black) in views.iter().zip(&black) {
        assert!(view.ask_tail() && !view.ask_tail(), "asked for once");
        assert!(tails.attend(view), "a tail");
        // Descriptors written from now on name it, and it is filled before they are used.
        assert!(view.handle() != *black && !view.has_tail() && !view.is_resident());
        assert!(view.hide_tail() && view.handle() == *black && !view.hide_tail(), "black again if that fails");
        assert!(view.show_tail(view.placed.as_ref().unwrap().tail().unwrap()).unwrap() && view.handle() != *black);
    }
    let vk = &device.gpu.device;
    let out = crate::memory::Buffer::new(&device.gpu, 3 << 16, crate::memory::Placement::Mapped).unwrap();
    // Fills what waits, and reads the levels of all of them back.
    let fill = |seq: u64| {
        let mut changed = Vec::new();
        unsafe {
            let family = vk::CommandPoolCreateInfo::default().queue_family_index(device.gpu.family);
            let pool = vk.create_command_pool(&family, None).unwrap();
            let one = vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1);
            let cmd = vk.allocate_command_buffers(&one).unwrap()[0];
            vk.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
            device.gpu.births.record(vk, cmd, seq);
            let mut recording = crate::record::Recording::new(
                vk, cmd, vk::PipelineLayout::null(), vk::Pipeline::null(), vk::QueryPool::null(),
            );
            super::record::full_barrier(vk, cmd);
            let kept = tails::fill(device, &mut recording, cmd, tails.take(), &mut changed, &mut Vec::new());
            super::record::full_barrier(vk, cmd);
            let mut offset = 0;
            for (view, desc) in views.iter().zip(&descs) {
                let tail = view.placed.as_ref().unwrap().tail().expect("a tail");
                let regions: Vec<_> = (0..tail.window.levels)
                    .map(|level| {
                        let at = tail.window.base + level;
                        let region = vk::BufferImageCopy::default()
                            .buffer_offset(offset)
                            .image_subresource(
                                vk::ImageSubresourceLayers::default()
                                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                                    .mip_level(level)
                                    .base_array_layer(tail.layer())
                                    .layer_count(1),
                            )
                            .image_extent(vk::Extent3D {
                                width: (desc.width as u32 >> at).max(1),
                                height: (desc.height >> at).max(1),
                                depth: 1,
                            });
                        offset += 0x4000;
                        region
                    })
                    .collect();
                offset = offset.next_multiple_of(0x1_0000);
                vk.cmd_copy_image_to_buffer(cmd, tail.image().image, vk::ImageLayout::GENERAL, out.handle, &regions);
            }
            super::record::full_barrier(vk, cmd);
            vk.end_command_buffer(cmd).unwrap();
            let done = vk.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
            let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            let submit = [vk::SubmitInfo2::default().command_buffer_infos(&commands)];
            vk.queue_submit2(device.gpu.queue, &submit, done).unwrap();
            vk.wait_for_fences(&[done], true, u64::MAX).unwrap();
            vk.destroy_fence(done, None);
            vk.destroy_command_pool(pool, None);
            drop(kept);
        }
        changed
    };
    let compare = |when: &str| {
        let read = unsafe { std::slice::from_raw_parts(out.mapping().unwrap().as_ptr().cast::<u8>(), 3 << 16) };
        for (k, (view, desc)) in views.iter().zip(&descs).enumerate() {
            let window = view.placed.as_ref().unwrap().tail().unwrap().window;
            let layout = placed::console_texture(desc).unwrap().planes.into_iter().next().unwrap().layout;
            let memory = (places[k] - title.base()) as usize;
            let tiled = title.section.title()[memory..memory + layout.size as usize].to_vec();
            for level in 0..window.levels {
                let at = window.base + level;
                let block = layout.desc.block;
                let across = (desc.width as u32 >> at).max(1).div_ceil(block) as usize;
                let down = (desc.height >> at).max(1).div_ceil(block) as usize;
                let pitch = across * layout.desc.element_bytes as usize;
                let mut wanted = vec![0; pitch * down];
                layout.detile(&tiled, at, 0, &mut wanted, pitch, pitch * down).expect("detile");
                let from = k * 0x1_0000 + level as usize * 0x4000;
                assert!(read[from..from + wanted.len()] == wanted[..], "{when}: texture {k} level {at}");
            }
        }
    };
    let changed = fill(1);
    assert_eq!(changed.len(), views.len(), "each shows its tail now");
    compare("first");
    let mut standing = Vec::new();
    for (view, black) in views.iter().zip(&black) {
        assert!(view.has_tail() && !view.is_resident() && view.handle() != *black, "a tail is no image");
        standing.push(view.handle());
    }
    // An image takes its place, and leaves it again.
    let (_, whole, changed) = views[0].materialize_view().expect("image");
    assert!(changed && views[0].is_resident() && whole != standing[0]);
    drop(views[0].demote_to_placeholder());
    assert!(!views[0].is_resident() && views[0].handle() == standing[0], "the tail again");
    // The title writes other bytes, and says so as the host does.
    let textures: Vec<_> = views.iter().map(|view| view.placed.clone().unwrap()).collect();
    assert!(textures.iter().all(|texture| !texture.tail_old()));
    write(0x5a5a);
    crate::guest::core_textures::host_write(title.base() as usize + from, TEXTURES * IMAGE as usize, None);
    for texture in &textures {
        assert!(texture.tail_old(), "written since");
        tails.again(texture);
        tails.again(texture);
    }
    assert!(fill(2).is_empty(), "no descriptor changes");
    compare("written again");
    assert!(textures.iter().all(|texture| !texture.tail_old()));
    drop((textures, views));
    device.views.lock().unwrap().unregister(start);
}

/// The title writes the descriptor first and the picture later: the tail is
/// there with the picture, and no shader has to have sampled it before.
#[test]
fn gpu_a_tail_comes_with_its_bytes() {
    use super::super::tails::{Tails, Tended};
    let _serial = core_memory::tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    crate::live::init();
    let _on = On::new();
    crate::live::set_for_test(crate::live::Id::TextureHeal, 1);
    let title = Title::new(false);
    let device = &title.device;
    let from = at::TEXTURE as usize;
    title.section.title()[from..from + TEXTURES * IMAGE as usize].fill(0);
    let desc = ResourceDesc { format: 98, width: 256, height: 256, mip_levels: 9, layout: 0x105, ..image_desc(0) };
    let heap = vec![0u8; 32];
    let start = heap.as_ptr() as u64;
    {
        let shared = device.native_queue.lock().unwrap().native.clone();
        let mut tables = device.views.lock().unwrap();
        tables.native_setup = Some((device.gpu.clone(), shared));
        assert!(tables.register(device, start, ViewHeapDesc { kind: 0, count: 1, flags: 1, nodes: 1 }));
    }
    let place = title.base() + at::TEXTURE;
    let mut words = [0u32; 16];
    (words[0], words[1], words[2], words[5]) = (desc.format, 4, 5768, u32::from(desc.mip_levels));
    (words[10], words[11]) = (place as u32, (place >> 32) as u32);
    unsafe { descriptors::create_placed_srv(raw(device), &desc, words.as_ptr(), start) };
    descriptors::settle(device);
    let view = match device.views.lock().unwrap().view(start) {
        Some(descriptors::Slot::Image(view)) => view.clone(),
        _ => panic!("no view"),
    };
    let black = view.handle();
    let (tails, mut tended) = (Tails::default(), Tended::default());
    assert!(view.ask_tail() && !tails.attend(&view), "there is no picture yet");
    assert!(view.handle() == black && tended.waits(&tails), "nothing is shown, and it waits");
    tended.found(&tails);
    tended.found(&tails);
    assert!(!tails.any() && view.handle() == black && tended.waits(&tails), "still none");
    title.section.title()[from..from + 0x1000].fill(0x5a);
    crate::guest::host_write_observed(place as usize, 0x1000);
    tended.found(&tails);
    assert!(!tended.waits(&tails), "it waits no more");
    assert_eq!(tails.take().len(), 1, "to be filled in front of the next submission");
    assert!(view.handle() != black && !view.is_resident(), "and shown");
    crate::live::set_for_test(crate::live::Id::TextureHeal, 0);
    drop(view);
    device.views.lock().unwrap().unregister(start);
}

#[test]
fn gpu_random_programs_leave_what_the_model_says() {
    let _watchdog = Watchdog::new();
    let _serial = core_memory::tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    // The live switches as the environment has them.
    crate::live::init();
    let _on = (!from_environment()).then(On::new);
    if from_environment() && !core_memory::enabled() {
        panic!("OLDWOLF_FUZZ_CORE=env needs OLDWOLF_CORE_MEMORY=1");
    }
    let (first, seeds) = (number("OLDWOLF_FUZZ_FIRST", 1), number("OLDWOLF_FUZZ_SEEDS", 8));
    let count = number("OLDWOLF_FUZZ_OPS", 160) as usize;
    let mut failed = 0;
    for seed in first..first + seeds {
        // The programs with shaders leave their device behind, with about
        // 330 MB of the card. Twenty of them filled it (24 Dec, seed 48).
        let living = TIMELINES.lock().unwrap_or_else(|e| e.into_inner()).len();
        if living >= 3 {
            println!("stopped in front of seed {seed}: {living} devices are left, go on in a new process");
            break;
        }
        DISTURB.store([0, 300, 3000][seed as usize % 3], Ordering::Relaxed);
        THROW.store([0, 5, 3][seed as usize % 3], Ordering::Relaxed);
        SEGMENT.with(|work| work.set(Some([1, 4, 16, 512][seed as usize % 4])));
        let started = Instant::now();
        // Descriptors keep every texture, so only some programs have them.
        let shaders = number("OLDWOLF_FUZZ_SHADERS", seed / 2 % 2) != 0;
        let errors = fuzz(seed, count, shaders);
        println!(
            "seed {seed}: {} in {} ms, side queue {} with {} batches",
            if errors.is_empty() { "ok" } else { "WRONG" },
            started.elapsed().as_millis(),
            crate::live::int(crate::live::Id::SideQueue),
            super::ASIDE_EVER.swap(0, Ordering::Relaxed),
        );
        for error in &errors {
            println!("  {error}");
        }
        failed += usize::from(!errors.is_empty());
    }
    assert_eq!(failed, 0, "{failed} of {seeds} programs");
}

/// Writes `value` after `turns` rounds of a generator to dword x of the
/// address, for each lane: (address, value, turns) in the push constants.
#[rustfmt::skip]
const WRITER: [u32; 266] = [
    0x7230203, 0x10600, 0x70000, 0x2d, 0x0, 0x20011, 0x1, 0x20011, 0x14e3, 0x9000a,
    0x5f565053, 0x5f52484b, 0x73796870, 0x6c616369, 0x6f74735f, 0x65676172, 0x6675625f, 0x726566, 0x3000e, 0x14e4,
    0x1, 0x7000f, 0x5, 0x1, 0x6e69616d, 0x0, 0x2, 0x3, 0x60010, 0x1,
    0x11, 0x40, 0x1, 0x1, 0x40047, 0x2, 0xb, 0x1c, 0x30047, 0x4,
    0x2, 0x50048, 0x4, 0x0, 0x23, 0x0, 0x50048, 0x4, 0x1, 0x23,
    0x8, 0x50048, 0x4, 0x2, 0x23, 0xc, 0x40047, 0x5, 0x6, 0x4,
    0x30047, 0x6, 0x2, 0x50048, 0x6, 0x0, 0x23, 0x0, 0x20013, 0x7,
    0x30021, 0x8, 0x7, 0x40015, 0x9, 0x20, 0x0, 0x20014, 0xa, 0x40017,
    0xb, 0x9, 0x2, 0x40017, 0xc, 0x9, 0x3, 0x40020, 0xd, 0x1,
    0xc, 0x4003b, 0xd, 0x2, 0x1, 0x5001e, 0x4, 0xb, 0x9, 0x9,
    0x40020, 0xe, 0x9, 0x4, 0x4003b, 0xe, 0x3, 0x9, 0x40020, 0xf,
    0x9, 0xb, 0x40020, 0x10, 0x9, 0x9, 0x3001d, 0x5, 0x9, 0x3001e,
    0x6, 0x5, 0x40020, 0x11, 0x14e5, 0x6, 0x40020, 0x12, 0x14e5, 0x9,
    0x4002b, 0x9, 0x13, 0x0, 0x4002b, 0x9, 0x14, 0x1, 0x4002b, 0x9,
    0x15, 0x2, 0x4002b, 0x9, 0x16, 0x19660d, 0x4002b, 0x9, 0x17, 0x3c6ef35f,
    0x50036, 0x7, 0x1, 0x0, 0x8, 0x200f8, 0x18, 0x50041, 0xf, 0x19,
    0x3, 0x13, 0x4003d, 0xb, 0x1a, 0x19, 0x50041, 0x10, 0x1b, 0x3,
    0x14, 0x4003d, 0x9, 0x1c, 0x1b, 0x50041, 0x10, 0x1d, 0x3, 0x15,
    0x4003d, 0x9, 0x1e, 0x1d, 0x4003d, 0xc, 0x1f, 0x2, 0x50051, 0x9,
    0x20, 0x1f, 0x0, 0x4007c, 0x11, 0x21, 0x1a, 0x200f9, 0x22, 0x200f8,
    0x22, 0x700f5, 0x9, 0x23, 0x13, 0x18, 0x24, 0x25, 0x700f5, 0x9,
    0x26, 0x1c, 0x18, 0x27, 0x25, 0x500b0, 0xa, 0x28, 0x23, 0x1e,
    0x400f6, 0x29, 0x25, 0x0, 0x400fa, 0x28, 0x2a, 0x29, 0x200f8, 0x2a,
    0x50084, 0x9, 0x2b, 0x26, 0x16, 0x50080, 0x9, 0x27, 0x2b, 0x17,
    0x200f9, 0x25, 0x200f8, 0x25, 0x50080, 0x9, 0x24, 0x23, 0x14, 0x200f9,
    0x22, 0x200f8, 0x29, 0x60041, 0x12, 0x2c, 0x21, 0x13, 0x20, 0x5003e,
    0x2c, 0x26, 0x2, 0x4, 0x100fd, 0x10038,
];

#[test]
fn compute_barrier_src_preserves_consumers_and_fallbacks() {
    use super::record::title_dependency;
    use ash::vk::{AccessFlags2 as A, PipelineStageFlags2 as S};

    for enabled in [false, true] {
        for graphics in [false, true] {
            for depth in [false, true] {
                let b = title_dependency(enabled, graphics, depth)[0];
                assert_eq!(b.dst_stage_mask, S::ALL_COMMANDS);
                assert_eq!(b.dst_access_mask, A::MEMORY_READ | A::MEMORY_WRITE);
                if enabled && !graphics && !depth {
                    assert_eq!(b.src_stage_mask, S::COMPUTE_SHADER | S::DRAW_INDIRECT | S::ALL_TRANSFER);
                    assert_eq!(b.src_access_mask, A::SHADER_WRITE | A::TRANSFER_WRITE);
                } else {
                    assert_eq!(b.src_stage_mask, S::ALL_COMMANDS);
                    assert_eq!(b.src_access_mask, A::MEMORY_WRITE);
                }
            }
        }
    }
}

/// Both compute and transfer produce indirect arguments. The indirect
/// dispatches write different lengths, then a copy reads the whole result.
#[test]
fn gpu_compute_barrier_src_matches_full() {
    compare_compute(false);
}

#[test]
fn gpu_compute_bind_reuse_matches_full() {
    compare_compute(true);
}

// Each test varies just one switch against the same fully bound reference.
fn compare_compute(test_bind_reuse: bool) {
    use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};
    use crate::memory::{Buffer, Placement};
    const ROW: u64 = 512;
    let gpu = crate::gpu::Gpu::open().unwrap();
    let d = &gpu.device;
    let out = Buffer::new(&gpu, 4 * ROW, Placement::Mapped).unwrap();
    let scratch = Buffer::with_usage(
        &gpu, 8 * ROW, Placement::Local, vk::BufferUsageFlags::INDIRECT_BUFFER,
    ).unwrap();
    // SAFETY: each run owns four scratch rows and two readback rows.
    // All resources stay live through fence completion.
    unsafe {
        let sets = [d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default(), None).unwrap()];
        let pool_info = vk::DescriptorPoolCreateInfo::default().max_sets(1);
        let descriptors = d.create_descriptor_pool(&pool_info, None).unwrap();
        let set_info = vk::DescriptorSetAllocateInfo::default().descriptor_pool(descriptors).set_layouts(&sets);
        let set = d.allocate_descriptor_sets(&set_info).unwrap()[0];
        let range = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::ALL).size(16)];
        let layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&range);
        let layout = d.create_pipeline_layout(&layout_info, None).unwrap();
        let module_info = vk::ShaderModuleCreateInfo::default().code(&WRITER);
        let module = d.create_shader_module(&module_info, None).unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let info = [vk::ComputePipelineCreateInfo::default().layout(layout).stage(stage)];
        let pipeline = d.create_compute_pipelines(vk::PipelineCache::null(), &info, None).unwrap()[0];
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family);
        let pool = d.create_command_pool(&pool_info, None).unwrap();
        let alloc = vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1);
        let cmd = d.allocate_command_buffers(&alloc).unwrap()[0];
        d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
        let mut recording = crate::record::Recording::new(
            d, cmd, vk::PipelineLayout::null(), vk::Pipeline::null(), vk::QueryPool::null(),
        );
        d.cmd_fill_buffer(cmd, scratch.handle, 0, 8 * ROW, 0);
        super::record::full_barrier(d, cmd);
        for enabled in [false, true] {
            let row = u64::from(enabled) * 4;
            recording.compute_bind_reuse = test_bind_reuse && enabled;
            let mut push = |at: u64, value: u32| {
                let addr = scratch.address + at * ROW;
                let words = [addr as u32, (addr >> 32) as u32, value, 0];
                if recording.compute_bind_reuse {
                    let binds = recording.bind_compute_state(d, cmd, pipeline, layout, set, &words);
                    assert_eq!(binds, if at == row { (true, true, 4) } else { (false, false, 3) });
                } else {
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                    crate::buffer_views::bind(d, cmd, vk::PipelineBindPoint::COMPUTE, layout, set);
                    let bytes = std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), 16);
                    d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::ALL, 0, bytes);
                }
            };
            let dep = super::record::title_dependency(!test_bind_reuse && enabled, false, false);
            let sync = || d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(dep));
            push(row, 1); // [1, 1, 1] in the first three words
            d.cmd_dispatch(cmd, 1, 1, 1);
            let args = [2, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0];
            d.cmd_update_buffer(cmd, scratch.handle, (row + 1) * ROW, &args);
            sync();
            push(row + 2, 17);
            d.cmd_dispatch_indirect(cmd, scratch.handle, row * ROW);
            push(row + 3, 29);
            d.cmd_dispatch_indirect(cmd, scratch.handle, (row + 1) * ROW);
            sync();
            let copy = vk::BufferCopy::default()
                .src_offset((row + 2) * ROW)
                .dst_offset(u64::from(enabled) * 2 * ROW)
                .size(2 * ROW);
            d.cmd_copy_buffer(cmd, scratch.handle, out.handle, &[copy]);
        }
        super::record::barrier(d, cmd, (S::ALL_TRANSFER, A::TRANSFER_WRITE), (S::HOST, A::HOST_READ));
        d.end_command_buffer(cmd).unwrap();
        let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
        let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        crate::copy_backing::submit(&gpu, &commands, fence).unwrap();
        d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
        d.destroy_fence(fence, None);
        d.destroy_command_pool(pool, None);
        d.destroy_pipeline(pipeline, None);
        d.destroy_shader_module(module, None);
        d.destroy_pipeline_layout(layout, None);
        d.destroy_descriptor_pool(descriptors, None);
        d.destroy_descriptor_set_layout(sets[0], None);
    }
    // SAFETY: the host barrier and fence cover the entire mapped buffer.
    let ptr = out.coherent_address().unwrap().as_ptr().cast::<u8>();
    let bytes = unsafe { std::slice::from_raw_parts(ptr, 4 * ROW as usize) };
    let (off, on) = bytes.split_at(2 * ROW as usize);
    assert_eq!(off, on);
    for (i, word) in on.chunks_exact(4).enumerate() {
        let expected: u32 = match i { 0..64 => 17, 64..128 => 0, _ => 29 };
        assert_eq!(word, expected.to_le_bytes(), "word {i}");
    }
}

/// The title frees what the GPU wrote as soon as it reads the label behind
/// it, and the memory goes to something else at once. So the writes have to
/// be in memory before the label is, not at the end of the command buffer,
/// and the GPU must not have the old pages under an address given new ones:
/// run core2-13 found acceleration structure nodes over the title's objects.
#[test]
fn gpu_a_label_shows_after_the_writes_in_front_of_it() {
    let wrong: usize = [Pages::Whole, Pages::Paged, Pages::Moved].into_iter().map(label_rounds).sum();
    assert_eq!(wrong, 0, "dwords not as the title may expect them behind a label");
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Pages {
    /// The GPU has the section as one buffer.
    Whole,
    /// A sparse buffer with the pages the title maps.
    Paged,
    /// The same, with other pages in it behind every label.
    Moved,
}

/// Dwords found wrong; none is counted with `OLDWOLF_LABEL_OLD`, which takes
/// the barrier in front of the label as it was, for a look at both.
fn label_rounds(kind: Pages) -> usize {
    use ash::vk::{self, PipelineStageFlags2 as S};
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree};
    const PAGE: usize = 64 << 10;
    const PAGES: usize = 8;
    const POOL: usize = 7 * PAGES;
    const SIZE: usize = (POOL + 1) * PAGE;
    let _serial = core_memory::tests::SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    core_memory::tests::FORCE.with(|f| f.set(true));
    let gpu = crate::gpu::Gpu::open().unwrap();
    let section = TestSection::new(SIZE).unwrap();
    core_memory::section_opened(section.handle, SIZE as u64, true);
    let base = section.title().as_mut_ptr();
    // The label is behind the pages, in one that stays.
    let (at, label_at) = if kind == Pages::Whole {
        core_memory::view_mapped(base as usize, SIZE, section.handle, 0);
        (base as usize, base as usize + POOL * PAGE)
    } else {
        let bytes = (PAGES + 1) * PAGE;
        // SAFETY: plain reservation, released below.
        let at = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert!(at != 0);
        core_memory::reserved(at, bytes);
        core_memory::view_mapped(at, PAGES * PAGE, section.handle, 0);
        core_memory::view_mapped(at + PAGES * PAGE, PAGE, section.handle, (POOL * PAGE) as u64);
        (at, at + PAGES * PAGE)
    };
    let (buffer, offset) = core_memory::resolve(&gpu, at as u64, (PAGES * PAGE) as u64).expect("import");
    let (label_buffer, label_offset) = core_memory::resolve(&gpu, label_at as u64, 4).expect("import");
    let other = crate::memory::Buffer::new(&gpu, 1 << 16, crate::memory::Placement::Local).unwrap();
    let label = unsafe { base.add(POOL * PAGE) }.cast::<u32>();
    let page = |page: usize| unsafe { std::slice::from_raw_parts_mut(base.add(page * PAGE).cast::<u32>(), PAGE / 4) };
    let d = &gpu.device;
    let rounds = number("OLDWOLF_LABEL_ROUNDS", 400) as u32;
    let old = std::env::var_os("OLDWOLF_LABEL_OLD").is_some();
    let mut holds = [0u32; POOL];
    let (mut late, mut foreign, mut early) = (0, 0, 0);
    unsafe {
        let range = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(16)];
        let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range), None).unwrap();
        let module = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&WRITER), None).unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let info = [vk::ComputePipelineCreateInfo::default().layout(layout).stage(stage)];
        let pipeline = d.create_compute_pipelines(vk::PipelineCache::null(), &info, None).unwrap()[0];
        let flags = vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER;
        let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family).flags(flags), None).unwrap();
        // Two in turn: the end of a round runs into the next one.
        let cmds = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(2)).unwrap();
        let fences = [(); 2].map(|()| d.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None).unwrap());
        for round in 1..=rounds {
            let (cmd, fence) = (cmds[round as usize % 2], fences[round as usize % 2]);
            d.wait_for_fences(&[fence], true, u64::MAX).unwrap();
            d.reset_fences(&[fence]).unwrap();
            let first = if kind == Pages::Moved { round as usize % (POOL / PAGES) * PAGES } else { 0 };
            if kind == Pages::Moved {
                core_memory::view_mapped(at, PAGES * PAGE, section.handle, (first * PAGE) as u64);
            }
            let run = |address: u64, value: u32, turns: u32, groups: u32| {
                let push = [address as u32, (address >> 32) as u32, value, turns];
                let bytes = std::slice::from_raw_parts(push.as_ptr().cast::<u8>(), 16);
                d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, bytes);
                d.cmd_dispatch(cmd, groups, 1, 1);
            };
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
            super::record::full_barrier(d, cmd);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            run(buffer.address + offset, round, 0, (PAGES * PAGE / 256) as u32);
            if old {
                super::record::barrier(d, cmd, (S::ALL_COMMANDS, super::record::ANY), (S::ALL_TRANSFER, super::record::MOVES));
            } else {
                super::record::before_store(d, cmd);
            }
            d.cmd_update_buffer(cmd, label_buffer.handle, label_offset, &round.to_le_bytes());
            super::record::after_store(d, cmd);
            // The rest of the command buffer: work that writes nothing here.
            run(other.address, 1, 1 << 17, 64);
            d.end_command_buffer(cmd).unwrap();
            let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            crate::copy_backing::submit(&gpu, &commands, fence).unwrap();
            while label.read_volatile() != round {
                std::hint::spin_loop();
            }
            early += u32::from(!d.get_fence_status(fence).unwrap());
            let written = first..first + PAGES;
            holds[written.clone()].fill(round);
            for at in 0..POOL {
                let wrong = page(at).iter().filter(|&&word| word != holds[at]).count();
                if written.contains(&at) { late += wrong } else { foreign += wrong }
                if wrong != 0 {
                    page(at).fill(holds[at]);
                }
            }
            if kind == Pages::Moved {
                core_memory::view_unmapping(at, PAGES * PAGE);
                for at in written {
                    holds[at] = !round;
                    page(at).fill(!round);
                }
            }
        }
        d.queue_wait_idle(gpu.queue).unwrap();
        let _ = fences.map(|fence| d.destroy_fence(fence, None));
        d.destroy_command_pool(pool, None);
        d.destroy_pipeline(pipeline, None);
        d.destroy_shader_module(module, None);
        d.destroy_pipeline_layout(layout, None);
    }
    println!("label test | {kind:?} old={old} rounds={rounds} before the end={early} dwords late={late} in others' pages={foreign}");
    drop((buffer, label_buffer));
    if kind == Pages::Whole {
        core_memory::view_unmapping(at, SIZE);
    } else {
        core_memory::view_unmapping(at, (PAGES + 1) * PAGE);
        core_memory::freeing(at, 0);
        let _ = core_memory::flush_binds(&gpu);
        // SAFETY: our own reservation, no work left on the queue.
        unsafe {
            d.device_wait_idle().unwrap();
            VirtualFree(at as _, 0, MEM_RELEASE);
        }
    }
    core_memory::tests::FORCE.with(|f| f.set(false));
    if old { 0 } else { late + foreign }
}

/// Pages of a pool the title maps at one address on a queue, between work of
/// that queue that uses the address: every copy has to go through the pages
/// mapped in front of it, however far behind the calls the GPU is.
#[test]
fn gpu_pages_change_in_the_order_of_their_queue() {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree};
    const PAGE: usize = 64 << 10;
    /// Pages at the address, sets of them, inputs and rounds.
    const PAGES: usize = 4;
    const SETS: usize = 5;
    const ROUNDS: usize = 48;
    const SET: usize = PAGES * PAGE;
    const INPUTS: usize = SETS * SET;
    const OUTPUTS: usize = INPUTS + ROUNDS * SET;
    const SIZE: usize = OUTPUTS + ROUNDS * SET;
    let _serial = core_memory::tests::SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    let _on = On::new();
    core_memory::clear_test_device_caches();
    // As it was before: the pages change when the title calls.
    let old = std::env::var_os("OLDWOLF_PAGES_IN_ORDER").is_some_and(|v| v == "0");
    let device = device();
    let section = TestSection::new(SIZE).expect("section");
    core_memory::section_opened(section.handle, SIZE as u64, true);
    let base = section.title().as_ptr().addr();
    core_memory::view_mapped(base, SIZE, section.handle, 0);
    // SAFETY: a plain reservation, released below.
    let at = unsafe { VirtualAlloc(std::ptr::null(), SET, MEM_RESERVE, PAGE_NOACCESS) }.addr();
    assert!(at != 0);
    core_memory::reserved(at, SET);
    core_memory::view_mapped(at, SET, section.handle, 0);
    core_memory::resolve(&device.gpu, at as u64, SET as u64).expect("pages the GPU can use");
    let views = [(base, SIZE), (at, SET)];
    for (at, bytes) in views {
        crate::guest::test_view(at, bytes, true);
    }
    let number = |round: usize, word: usize| ((round + 1) << 20 | word) as u32;
    let words = |from: usize| {
        // SAFETY: inside the section; the GPU is not at it when this is used.
        unsafe { std::slice::from_raw_parts_mut((base + from) as *mut u32, SET / 4) }
    };
    for round in 0..ROUNDS {
        for (word, to) in words(INPUTS + round * SET).iter_mut().enumerate() {
            *to = number(round, word);
        }
    }
    let default = super::super::HeapProperties { kind: 1, cpu_pages: 0, pool: 0, creation_nodes: 1, visible_nodes: 1 };
    let big = ResourceDesc { dimension: 1, width: 32 << 20, height: 1, format: 0, layout: 1, ..image_desc(0) };
    let heavy = [(); 2].map(|()| {
        let mut out: This = std::ptr::null_mut();
        let status =
            unsafe { create_committed(raw(&device), &default, 0, &big, 0, std::ptr::null(), &RESOURCE, &mut out) };
        assert_eq!(status, com::OK, "committed buffer");
        made(out)
    });
    let copy = |dst: usize, src: usize| Command::CopyMemory {
        dst: dst as u64,
        src: src as u64,
        bytes: SET,
        leases: [AddressLease::capture(dst as u64, SET as u64), AddressLease::capture(src as u64, SET as u64)],
    };
    let slow = || {
        Command::Copy(Copy {
            src: heavy[0].clone(),
            src_offset: 0,
            dst: heavy[1].clone(),
            dst_offset: 0,
            size: 32 << 20,
            src_lease: None,
            dst_lease: None,
        })
    };
    let lane = Arc::new(Lane::default());
    let done = fence(&device);
    let queue = |work| assert_eq!(device.schedule_core_threads(&lane, work), com::OK);
    // Which round each set holds, and what each round finds.
    let mut holds = [None; SETS];
    let mut finds = [None; ROUNDS];
    let mut set = 0;
    for (round, finds) in finds.iter_mut().enumerate() {
        let next = (round * 2 + 1) % SETS;
        let commands = vec![
            slow(),
            Command::PipelineSync(super::super::sync_scope::SyncScope::FULL),
            copy(at, base + INPUTS + round * SET),
            Command::PipelineSync(super::super::sync_scope::SyncScope::FULL),
        ];
        queue(Work::Execute(vec![Arc::new(RecordedList::new(commands, Vec::new(), 0, None))]));
        holds[set] = Some(round);
        set = next;
        let map = || core_memory::view_mapped(at, SET, section.handle, (set * SET) as u64);
        if old {
            map();
        } else {
            let ((), id) = core_memory::in_order([(at as u64, SET as u64)].into_iter(), map);
            queue(Work::Pages(id.expect("binds that wait")));
        }
        let commands = vec![copy(base + OUTPUTS + round * SET, at), Command::PipelineSync(super::super::sync_scope::SyncScope::FULL)];
        queue(Work::Execute(vec![Arc::new(RecordedList::new(commands, Vec::new(), 0, None))]));
        *finds = holds[set];
    }
    queue(Work::Signal(done.clone(), 1));
    let until = Instant::now() + Duration::from_secs(20);
    while done.value() < 1 {
        assert!(Instant::now() < until && !device.removed.load(Ordering::Acquire), "not finished");
        std::thread::sleep(Duration::from_micros(200));
    }
    let wrong = |from: usize, round: Option<usize>| {
        let is = words(from).iter().enumerate();
        is.filter(|&(word, &is)| is != round.map_or(0, |round| number(round, word))).count()
    };
    let kept: usize = holds.iter().enumerate().map(|(set, &round)| wrong(set * SET, round)).sum();
    let found: usize = finds.iter().enumerate().map(|(round, &from)| wrong(OUTPUTS + round * SET, from)).sum();
    println!("page order test | old={old} rounds={ROUNDS} dwords wrong: in the pages={kept} read from them={found}");
    drop(lane);
    drop(device);
    for (at, bytes) in views {
        crate::guest::test_view(at, bytes, false);
    }
    core_memory::view_unmapping(at, SET);
    core_memory::freeing(at, 0);
    core_memory::view_unmapping(base, SIZE);
    // SAFETY: our own reservation; the device and its work are gone.
    unsafe { VirtualFree(at as _, 0, MEM_RELEASE) };
    if !old {
        assert_eq!((kept, found), (0, 0), "copies went through other pages");
    }
}

/// A page mapped anew out of the middle of a view, which the title's memory
/// unmaps whole and maps again on both sides. Work in front of that writes
/// the page and the one behind it: neither may be missing for it, though the
/// page changes long before the GPU is there.
#[test]
fn gpu_pages_out_of_a_view_stay_until_their_queue_is_there() {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree};
    const PAGE: usize = 64 << 10;
    const ROUNDS: usize = 24;
    /// Pages of the view; behind them in the section one new page for each
    /// round, two pages of input and one of output.
    const PAGES: usize = 2 * ROUNDS + 1;
    const NEW: usize = PAGES;
    const INPUTS: usize = NEW + ROUNDS;
    const OUTPUTS: usize = INPUTS + 2 * ROUNDS;
    const SIZE: usize = (OUTPUTS + ROUNDS) * PAGE;
    let _serial = core_memory::tests::SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    let _on = On::new();
    core_memory::clear_test_device_caches();
    let device = device();
    let section = TestSection::new(SIZE).expect("section");
    core_memory::section_opened(section.handle, SIZE as u64, true);
    let base = section.title().as_ptr().addr();
    core_memory::view_mapped(base, SIZE, section.handle, 0);
    // SAFETY: a plain reservation, released below.
    let at = unsafe { VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE, PAGE_NOACCESS) }.addr();
    assert!(at != 0);
    core_memory::reserved(at, PAGES * PAGE);
    core_memory::view_mapped(at, PAGES * PAGE, section.handle, 0);
    core_memory::resolve(&device.gpu, at as u64, (PAGES * PAGE) as u64).expect("pages the GPU can use");
    let views = [(base, SIZE), (at, PAGES * PAGE)];
    for (at, bytes) in views {
        crate::guest::test_view(at, bytes, true);
    }
    let number = |page: usize, word: usize| ((page + 1) << 16 | word) as u32;
    let words = |page: usize| {
        // SAFETY: inside the section; the GPU is not at it when this is used.
        unsafe { std::slice::from_raw_parts_mut((base + page * PAGE) as *mut u32, PAGE / 4) }
    };
    for page in NEW..OUTPUTS {
        words(page).iter_mut().enumerate().for_each(|(word, to)| *to = number(page, word));
    }
    let default = super::super::HeapProperties { kind: 1, cpu_pages: 0, pool: 0, creation_nodes: 1, visible_nodes: 1 };
    let big = ResourceDesc { dimension: 1, width: 32 << 20, height: 1, format: 0, layout: 1, ..image_desc(0) };
    let heavy = [(); 2].map(|()| {
        let mut out: This = std::ptr::null_mut();
        let status =
            unsafe { create_committed(raw(&device), &default, 0, &big, 0, std::ptr::null(), &RESOURCE, &mut out) };
        assert_eq!(status, com::OK, "committed buffer");
        made(out)
    });
    let slow = || {
        Command::Copy(Copy {
            src: heavy[0].clone(),
            src_offset: 0,
            dst: heavy[1].clone(),
            dst_offset: 0,
            size: 32 << 20,
            src_lease: None,
            dst_lease: None,
        })
    };
    let copy = |dst: usize, src: usize, pages: usize| Command::CopyMemory {
        dst: dst as u64,
        src: src as u64,
        bytes: pages * PAGE,
        leases: [dst, src].map(|at| AddressLease::capture(at as u64, (pages * PAGE) as u64)),
    };
    let lane = Arc::new(Lane::default());
    let done = fence(&device);
    let queue = |work| assert_eq!(device.schedule_core_threads(&lane, work), com::OK);
    let run = |commands| queue(Work::Execute(vec![Arc::new(RecordedList::new(commands, Vec::new(), 0, None))]));
    for round in 0..ROUNDS {
        let (first, page) = (2 * round, 2 * round + 1);
        let there = at + page * PAGE;
        run(vec![
            slow(),
            Command::PipelineSync(super::super::sync_scope::SyncScope::FULL),
            copy(there, base + (INPUTS + 2 * round) * PAGE, 2),
            Command::PipelineSync(super::super::sync_scope::SyncScope::FULL),
        ]);
        let ((), id) = core_memory::in_order([(there as u64, PAGE as u64)].into_iter(), || {
            let view = |from: usize, to: usize, shows: usize| {
                core_memory::view_mapped(at + from * PAGE, (to - from) * PAGE, section.handle, (shows * PAGE) as u64);
            };
            core_memory::view_unmapping(at + first * PAGE, (PAGES - first) * PAGE);
            view(first, page, first);
            view(page + 1, PAGES, page + 1);
            view(page, page + 1, NEW + round);
        });
        queue(Work::Pages(id.expect("binds that wait")));
        run(vec![copy(base + (OUTPUTS + round) * PAGE, there, 1), Command::PipelineSync(super::super::sync_scope::SyncScope::FULL)]);
    }
    queue(Work::Signal(done.clone(), 1));
    let until = Instant::now() + Duration::from_secs(20);
    while done.value() < 1 {
        assert!(Instant::now() < until && !device.removed.load(Ordering::Acquire), "not finished");
        std::thread::sleep(Duration::from_micros(200));
    }
    let wrong = |page: usize, from: usize| {
        words(page).iter().enumerate().filter(|&(word, &is)| is != number(from, word)).count()
    };
    let changed: usize = (0..ROUNDS).map(|r| wrong(2 * r + 1, INPUTS + 2 * r)).sum();
    let beside: usize = (0..ROUNDS).map(|r| wrong(2 * r + 2, INPUTS + 2 * r + 1)).sum();
    let new: usize = (0..ROUNDS).map(|r| wrong(OUTPUTS + r, NEW + r)).sum();
    println!("page out of a view test | rounds={ROUNDS} dwords wrong: in the page={changed} beside it={beside} in the new one={new}");
    drop(lane);
    drop(device);
    for (at, bytes) in views {
        crate::guest::test_view(at, bytes, false);
    }
    core_memory::view_unmapping(at, PAGES * PAGE);
    core_memory::freeing(at, 0);
    core_memory::view_unmapping(base, SIZE);
    // SAFETY: our own reservation; the device and its work are gone.
    unsafe { VirtualFree(at as _, 0, MEM_RELEASE) };
    assert_eq!((changed, beside, new), (0, 0, 0), "work found other pages");
}

/// A mapping the title makes itself is newer than one that still waits for
/// its queue, for the pages it covers; the rest of that one stays.
#[test]
fn a_newer_mapping_cuts_the_ones_that_wait() {
    core_memory::tests::newer_mapping_cuts_the_ones_that_wait();
}
