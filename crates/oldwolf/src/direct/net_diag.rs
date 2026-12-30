//! A run of the title's face network, as raw memory on disk
//! (`OLDWOLF_VALUE_DIAG=face-network` + live `VALUE_DIAG`).
//!
//! The network is a list of some 480 small programs (`compute_graph_ops`) over a
//! few buffers, and ends with copies of its result. Each new number of
//! `VALUE_DIAG` takes the next [`RUNS`] of those lists:
//!
//! * `net-<number>-<run>.txt`: every program with its groups, push words and
//!   table, every copy, and what lies where in the other file.
//! * `net-<number>-<run>.bin`: the memory the tables name, before the first
//!   program that names it and again before the first copy; the target of each
//!   copy behind it, as the card and as the title's CPU see it.
//!
//! So the network can be run again somewhere else and compared.
//!
//! With `ray-chain` in the same setting, the way of the rays that hit goes down
//! as well, one frame for each number, as `ray-<number>-0`: the memory of each of
//! [`RAYS`] before the first program that names it, and all of it once more in
//! front of every step that takes over from another.
//!
//! `head-chain` does the same for [`HEADS`], from the network's result to the
//! skin, two frames in a row, as `head-<number>-<run>`.

//!
//! `tables` takes the memory of every other program of the setting (its images
//! are [`super::value_diag`]'s): what each push word names if it is a slot, up
//! to [`TABLE_SLOTS`] slots on, and the title's bytes at each pair of words that
//! is an address. As `table-<number>-0`, two dispatches of each program; of those
//! in [`BY_SLOT`] a few slots only, but of every emitter.

use std::{
    collections::HashSet,
    fmt::Write as _,
    sync::{Arc, Mutex, OnceLock},
    thread::ThreadId,
    time::{Duration, Instant},
};

use ash::vk;

use crate::{
    gpu::Gpu,
    memory::{Buffer, Placement},
    record::BufferSpan,
};

const RUNS: u32 = 3;
const RANGE_MAX: u64 = 64 << 20;
const RUN_MAX: u64 = 160 << 20;
const WAY_RUN_MAX: u64 = 512 << 20;

const TABLE_SLOTS: u32 = 128;
const TABLE_RANGE_MAX: u64 = 4 << 20;
const TABLE_RUN_MAX: u64 = 256 << 20;
const TABLE_TITLE_BYTES: usize = 4096;

/// Of these only the slots named behind the first push word, but of many
/// dispatches: a frame runs them once for each emitter.
const BY_SLOT: [(&str, &[u32], usize); 1] = [
    // An emitter's constants (0x180 bytes; 0xcc and 0xdc say how far a grain is
    // drawn out and how much it fades for it), its rules and its state.
    ("c9da71da", &[12, 14, 15], 96),
];

/// The programs, by the front of their hash.
#[rustfmt::skip]
const PROGRAMS: [&str; 64] = [
    "024d63b1", "0aa79340", "15fb861c", "198c75c8", "1a775656", "2237a96e", "249c659a", "270b90b0", "2b7dfbf6",
    "2d90f68d", "2e403fd3", "2fa1e239", "3266503a", "32af97f8", "35f25ca0", "38d68dd8", "3b41dde3",
    "401b08e8", "4628c7af", "470170c7", "4aeff8cc", "5afc64c6", "5fc322e4", "5fd609bf", "607e5c98",
    "6b8240f4", "6f449279", "7eaf154a", "81b4a76c", "8359c6e2", "85f844c9", "87cdaa5a", "8f50c4ee",
    "94b5ee04", "994cc958", "a0b47cba", "a577dc63", "a9cd2a93", "ae2d46a1", "b49bcf6e", "b803a795",
    "b9133360", "b9ccebe1", "ba2f24f2", "ba7a005a", "bcf26307", "bd597a08", "c222f3c1", "cfe11521",
    "cff6579a", "cff9c226", "d400a596", "dc6eba4b", "e11498b3", "e18c34ae", "e633907d", "e68076c0",
    "e6e98886", "e9f7f7c0", "f063d949", "f08b43fd", "f15c7bed", "f53d8b04", "f86c257c",
];

/// What a program of the rays names: the push word with a table's first slot,
/// and the slots of that table.
type Names = &'static [(usize, &'static [u32])];

/// A program, and whether all memory goes down again in front of it.
type Step = (&'static str, bool, Names);

/// The programs between a ray that hits and the light it leaves, in the order
/// they run.
#[rustfmt::skip]
const RAYS: [Step; 11] = [
    // The rays of the world's light probes, and of the fog's.
    ("3592426e", false, &[(0, &[0, 5, 7, 8, 9, 10, 11, 12, 13, 14, 16])]),
    ("36f04a4e", false, &[(0, &[0, 4, 5, 6, 7, 8, 9, 10, 13])]),
    // Counts of hits for each material to the arguments of its resolve.
    ("097a7974", true, &[(4, &[0, 1, 2, 3, 4, 5, 6, 7, 8]), (5, &[36])]),
    ("de2be799", false, &[(2, &[0, 1])]),
    ("24184b35", true, &[(1, &[0, 1, 2, 3, 4, 5, 6])]),
    // The grey resolve, in place of the materials' own.
    ("38b8a084", true, &[(2, &[0, 2, 3, 5, 6, 7, 8, 9, 10, 11, 15, 16, 17, 18, 22, 23]), (3, &[36, 49, 52])]),
    // Light on what they hit, and that light into the probes.
    ("2fe07814", true, &[(1, &[0, 1, 3, 7, 8, 12, 15, 16, 17])]),
    ("5ed77e9e", true, &[(0, &[0, 1, 6]), (1, &[17, 20])]),
    // The probes for the rays of the reflections and of the screen, which miss.
    ("06bb6e72", false, &[(2, &[0, 1, 3, 5, 7, 8, 9, 10, 14, 15, 16])]),
    ("b48d48f8", false, &[(1, &[0, 1, 4, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18])]),
    ("b80cd30e", true, &[(1, &[0, 2, 4, 7, 13, 14, 15])]),
];

/// The same between the face network's result and the skin.
#[rustfmt::skip]
const HEADS: [Step; 5] = [
    // The result onto the vertices of a head; then its lips and its normals, in place.
    ("f1ce9783", false, &[(2, &[0, 1, 2, 3, 4, 5, 6, 7])]),
    ("6aa3755d", true, &[(1, &[0, 1, 2, 3])]),
    ("d409d864", false, &[(0, &[0, 1, 2, 3, 4])]),
    // The skin, which takes a vertex from there or from the mesh.
    ("36e010b5", true, &[(0, &[0, 3, 5, 8, 9]), (1, &[0, 1, 6, 9, 24, 25])]),
    // Whatever comes next, for what the skin left.
    ("62edd3e6", true, &[]),
];

/// A list of steps that is taken frame by frame.
struct Way {
    kind: &'static str,
    steps: &'static [Step],
    /// A run begins with one of so many first steps, and ends with the next of
    /// them behind step `last`.
    firsts: usize,
    last: usize,
    runs: u32,
    state: Mutex<Option<Runs>>,
}

static WAYS: [Way; 2] = [
    Way { kind: "ray", steps: &RAYS, firsts: 2, last: 6, runs: 1, state: Mutex::new(None) },
    Way { kind: "head", steps: &HEADS, firsts: 1, last: 3, runs: 2, state: Mutex::new(None) },
];

/// Where a program's table is: the push word with its first slot, and how
/// many slots to look at.
fn table(program: &str) -> Option<(usize, u32)> {
    let hash = program.get(..8)?;
    PROGRAMS.binary_search(&hash).ok()?;
    Some(match hash {
        // Two root constants come first.
        "32af97f8" => (2, 1),
        // Four of them: where each tensor starts, and how many there are.
        "470170c7" | "8f50c4ee" | "a9cd2a93" | "bcf26307" | "e18c34ae" | "e68076c0" => (4, 4),
        "0aa79340" => (0, 9),
        _ => (0, 5),
    })
}

/// Whether the network goes down, and which of [`WAYS`].
fn wanted() -> [bool; 4] {
    static WANTED: OnceLock<[bool; 4]> = OnceLock::new();
    *WANTED.get_or_init(|| {
        let set = std::env::var("OLDWOLF_VALUE_DIAG").unwrap_or_default();
        ["face-network", "ray-chain", "head-chain", "tables"].map(|name| set.split(',').any(|k| k.trim() == name))
    })
}

pub(super) fn on() -> bool {
    wanted() != [false; 4] && crate::live::int(crate::live::Id::ValueDiag) != 0
}

struct Piece {
    line: String,
    bytes: Bytes,
}

enum Bytes {
    Card { host: Buffer, bytes: usize },
    /// Read when the card is done.
    Title { address: u64, bytes: usize },
}

struct Range {
    buffer: Arc<Buffer>,
    offset: u64,
    bytes: u64,
}

struct Run {
    number: i64,
    run: u32,
    thread: ThreadId,
    cmd: vk::CommandBuffer,
    text: String,
    ranges: Vec<Range>,
    seen: HashSet<(vk::Buffer, u64, u64)>,
    pieces: Vec<Piece>,
    bytes: u64,
    programs: u32,
    copies: u32,
    /// How often the card has to write `done`, and how often it did.
    marks: u32,
    done: Buffer,
    touched: Instant,
}

#[derive(Default)]
struct Runs {
    number: i64,
    started: u32,
    open: Option<Run>,
    waiting: Vec<Run>,
}

static STATE: Mutex<Option<Runs>> = Mutex::new(None);
static TABLES: Mutex<Option<Runs>> = Mutex::new(None);

unsafe fn barrier(d: &ash::Device, cmd: vk::CommandBuffer, before: bool) {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let all = (S::ALL_COMMANDS | S::HOST, A::MEMORY_READ | A::MEMORY_WRITE | A::HOST_READ);
    let (from, to) = if before {
        ((S::ALL_COMMANDS, A::MEMORY_WRITE), (S::ALL_TRANSFER, A::TRANSFER_READ | A::TRANSFER_WRITE))
    } else {
        ((S::ALL_TRANSFER, A::TRANSFER_WRITE), all)
    };
    let b = [vk::MemoryBarrier2::default()
        .src_stage_mask(from.0)
        .src_access_mask(from.1)
        .dst_stage_mask(to.0)
        .dst_access_mask(to.1)];
    unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b)) };
}

impl Run {
    fn new(gpu: &Arc<Gpu>, number: i64, run: u32, cmd: vk::CommandBuffer) -> Option<Self> {
        let done = Buffer::new(gpu, 16, Placement::Mapped).ok()?;
        unsafe { done.mapping()?.as_ptr().cast::<u32>().write_volatile(0) };
        Some(Self {
            number,
            run,
            thread: std::thread::current().id(),
            cmd,
            text: String::new(),
            ranges: Vec::new(),
            seen: HashSet::new(),
            pieces: Vec::new(),
            bytes: 0,
            programs: 0,
            copies: 0,
            marks: 0,
            done,
            touched: Instant::now(),
        })
    }

    /// Between two [`barrier`]s, behind the last [`Run::take`].
    unsafe fn mark(&mut self, gpu: &Gpu, cmd: vk::CommandBuffer) {
        self.marks += 1;
        unsafe { gpu.device.cmd_fill_buffer(cmd, self.done.handle, 0, 4, self.marks) };
    }

    /// Between two [`barrier`]s.
    unsafe fn take(&mut self, gpu: &Arc<Gpu>, cmd: vk::CommandBuffer, most: u64, line: String, buffer: vk::Buffer, offset: u64, bytes: u64) {
        let host = (bytes != 0 && bytes <= RANGE_MAX && self.bytes + bytes <= most)
            .then(|| Buffer::new(gpu, bytes.next_multiple_of(16), Placement::Mapped).ok())
            .flatten();
        let Some(host) = host else {
            let _ = writeln!(self.text, "left out {line}");
            return;
        };
        let region = [vk::BufferCopy { src_offset: offset, dst_offset: 0, size: bytes }];
        unsafe { gpu.device.cmd_copy_buffer(cmd, buffer, host.handle, &region) };
        self.bytes += bytes;
        self.pieces.push(Piece { line, bytes: Bytes::Card { host, bytes: bytes as usize } });
    }
}

/// What lies behind `slots` and was not seen yet, with a line for each slot.
fn look(device: &super::Device, run: &mut Run, line: &mut String, slots: impl Iterator<Item = u32>) -> Vec<Range> {
    let mut new = Vec::new();
    let views = device.views.lock().unwrap_or_else(|e| e.into_inner());
    let Some(b) = views.bindless.as_ref() else { return new };
    for slot in slots.filter(|&slot| slot < b.capture_slots()) {
        let words = b.words_at(slot);
        let _ = write!(line, "\n slot {slot} record={words:x?}");
        let texel = b.capture_texel(slot).map(|(buffer, offset, bytes, format)| {
            let _ = write!(line, " texel={format:?}");
            (buffer, offset, bytes)
        });
        let plain = || {
            let (buffer, ..) = b.ray_buffer(slot)?;
            let at = u64::from(words[0]) | u64::from(words[1]) << 32;
            let offset = at.checked_sub(buffer.address)?;
            let bytes = u64::from(words[2]).min(buffer.size.checked_sub(offset)?);
            Some((buffer, offset, bytes))
        };
        if let Some((buffer, offset, bytes)) = texel.or_else(plain).filter(|r| r.2 != 0 && !r.0.is_dead()) {
            let _ = write!(line, " range={:x?}+{offset:x}+{bytes:x} card={:x}", buffer.handle, buffer.address + offset);
            if run.seen.insert((buffer.handle, offset, bytes)) {
                new.push(Range { buffer, offset, bytes });
            }
        }
    }
    new
}

/// Goes in front of each compute program, bound or not.
pub(super) unsafe fn dispatch(
    device: &super::Device,
    cmd: vk::CommandBuffer,
    program: &str,
    groups: Option<[u32; 3]>,
    push: &[u32],
) {
    let [network, ways @ .., tables] = wanted();
    if tables && super::value_diag::listed(program) {
        unsafe { table_dispatch(device, cmd, program, groups, push) };
    }
    if network && let Some((word, count)) = table(program) {
        unsafe { network_dispatch(device, cmd, program, groups, push, word, count) };
    }
    for (way, _) in WAYS.iter().zip(ways).filter(|w| w.1) {
        if let Some(step) = way.step(program) {
            unsafe { way.dispatch(device, cmd, groups, push, step) };
        }
    }
}

unsafe fn table_dispatch(device: &super::Device, cmd: vk::CommandBuffer, program: &str, groups: Option<[u32; 3]>, push: &[u32]) {
    let gpu = &device.gpu;
    let mut state = TABLES.lock().unwrap_or_else(|e| e.into_inner());
    let state = state.get_or_insert_default();
    let number = crate::live::int(crate::live::Id::ValueDiag);
    if state.number != number {
        (state.number, state.started) = (number, 0);
        state.waiting.extend(state.open.take());
    }
    if state.open.is_none() && state.started == 0 {
        let Some(run) = Run::new(gpu, number, 0, cmd) else { return };
        state.open = Some(run);
        state.started = 1;
    }
    let Some(run) = state.open.as_mut() else { return };
    let hash = &program[..program.len().min(8)];
    let few = BY_SLOT.iter().find(|f| f.0 == hash);
    if run.text.lines().filter(|l| l.starts_with("program ") && l.contains(hash)).count() >= few.map_or(2, |f| f.2) {
        return;
    }
    let at = run.programs;
    let mut line = format!(
        "program {at} {hash} frame={} groups={groups:?} push={push:x?}",
        crate::copy_backing::frame_number(),
    );
    let mut slots: Vec<u32> = match few {
        Some(f) => push.first().into_iter().flat_map(|&w| f.1.iter().map(move |&k| w.saturating_add(k))).collect(),
        None => push.iter().filter(|&&w| w != 0).flat_map(|&w| (0..TABLE_SLOTS).map(move |k| w.saturating_add(k))).collect(),
    };
    slots.sort_unstable();
    slots.dedup();
    // The same memory again for each program: it is written in between.
    run.seen.clear();
    let new = look(device, run, &mut line, slots.into_iter());
    let _ = writeln!(run.text, "{line}");
    for (word, pair) in push.windows(2).enumerate().filter(|_| few.is_none()) {
        let address = u64::from(pair[0]) | u64::from(pair[1]) << 32;
        if pair[1] != 0 && pair[1] < 0x8000 && address % 4 == 0 {
            run.pieces.push(Piece {
                line: format!("title at push word {word} of program {at} {hash} {address:x}"),
                bytes: Bytes::Title { address, bytes: TABLE_TITLE_BYTES },
            });
        }
    }
    unsafe { barrier(&gpu.device, cmd, true) };
    for range in new {
        let line = format!("before program {at} {hash} {:x?}+{:x}", range.buffer.handle, range.offset);
        unsafe { run.take(gpu, cmd, TABLE_RUN_MAX, line, range.buffer.handle, range.offset, range.bytes.min(TABLE_RANGE_MAX)) };
        run.ranges.push(range);
    }
    unsafe {
        run.mark(gpu, cmd);
        barrier(&gpu.device, cmd, false);
    }
    run.programs += 1;
    run.touched = Instant::now();
}

unsafe fn network_dispatch(
    device: &super::Device,
    cmd: vk::CommandBuffer,
    program: &str,
    groups: Option<[u32; 3]>,
    push: &[u32],
    word: usize,
    count: u32,
) {
    let gpu = &device.gpu;
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = state.get_or_insert_default();
    let number = crate::live::int(crate::live::Id::ValueDiag);
    if state.number != number {
        (state.number, state.started) = (number, 0);
    }
    let thread = std::thread::current().id();
    // The next list begins.
    if state.open.as_ref().is_some_and(|r| r.thread == thread && r.copies != 0) {
        state.waiting.extend(state.open.take());
    }
    if state.open.is_none() && state.started < RUNS {
        let Some(run) = Run::new(gpu, number, state.started, cmd) else { return };
        state.open = Some(run);
        state.started += 1;
    }
    let Some(run) = state.open.as_mut().filter(|r| r.thread == thread) else { return };
    let mut line = format!("program {} {} groups={groups:?} push={push:?}", run.programs, &program[..program.len().min(16)]);
    if cmd != run.cmd {
        line.push_str(" other command buffer");
        run.cmd = cmd;
    }
    let slots = push.get(word).into_iter().flat_map(|&first| (0..count).map(move |k| first.saturating_add(k)));
    let new = look(device, run, &mut line, slots);
    let _ = writeln!(run.text, "{line}");
    if !new.is_empty() {
        unsafe { barrier(&gpu.device, cmd, true) };
        for range in new {
            let line = format!("before program {} {:x?}+{:x}", run.programs, range.buffer.handle, range.offset);
            unsafe { run.take(gpu, cmd, RUN_MAX, line, range.buffer.handle, range.offset, range.bytes) };
            run.ranges.push(range);
        }
        unsafe { barrier(&gpu.device, cmd, false) };
    }
    run.programs += 1;
    run.touched = Instant::now();
}

impl Way {
    fn step(&self, program: &str) -> Option<usize> {
        let hash = program.get(..8)?;
        self.steps.iter().position(|s| s.0 == hash)
    }

    /// Whoever records it: the parts of a frame may come from several threads.
    unsafe fn dispatch(
        &self,
        device: &super::Device,
        cmd: vk::CommandBuffer,
        groups: Option<[u32; 3]>,
        push: &[u32],
        step: usize,
    ) {
        let gpu = &device.gpu;
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let state = state.get_or_insert_default();
        let number = crate::live::int(crate::live::Id::ValueDiag);
        if state.number != number {
            (state.number, state.started) = (number, 0);
        }
        if step < self.firsts {
            if state.open.as_ref().is_some_and(|r| r.copies != 0) {
                state.waiting.extend(state.open.take());
            }
            if state.open.is_none() && state.started < self.runs {
                let Some(run) = Run::new(gpu, number, state.started, cmd) else { return };
                state.open = Some(run);
                state.started += 1;
            }
        }
        let Some(run) = state.open.as_mut() else { return };
        let (hash, again, names) = self.steps[step];
        // `copies` says that the last step was there: the next first one is the next frame's.
        run.copies |= u32::from(step >= self.last);
        let mut line = format!(
            "program {} {hash} frame={} groups={groups:?} push={push:x?}",
            run.programs,
            crate::copy_backing::frame_number(),
        );
        if cmd != run.cmd {
            line.push_str(" other command buffer");
            run.cmd = cmd;
        }
        let slots = names.iter().flat_map(|&(word, slots)| {
            push.get(word).into_iter().flat_map(move |&first| slots.iter().map(move |&k| first.saturating_add(k)))
        });
        let new = look(device, run, &mut line, slots);
        // Only where another step was in front: the resolves are some hundreds.
        let again = again && !run.text.lines().rfind(|l| l.starts_with("program ")).is_some_and(|l| l.contains(hash));
        let _ = writeln!(run.text, "{line}");
        let known = if again { std::mem::take(&mut run.ranges) } else { Vec::new() };
        if !new.is_empty() || !known.is_empty() {
            unsafe { barrier(&gpu.device, cmd, true) };
            for range in known.into_iter().chain(new) {
                let line = format!("before program {} {hash} {:x?}+{:x}", run.programs, range.buffer.handle, range.offset);
                if !range.buffer.is_dead() {
                    unsafe { run.take(gpu, cmd, WAY_RUN_MAX, line, range.buffer.handle, range.offset, range.bytes) };
                }
                run.ranges.push(range);
            }
            unsafe {
                run.mark(gpu, cmd);
                barrier(&gpu.device, cmd, false);
            }
        }
        run.programs += 1;
        run.touched = Instant::now();
    }
}

/// In front of a copy: whether it is one of the network's results.
pub(super) unsafe fn before_copy(gpu: &Arc<Gpu>, cmd: vk::CommandBuffer) -> bool {
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(run) = state.as_mut().and_then(|s| s.open.as_mut()) else { return false };
    if run.thread != std::thread::current().id() || run.cmd != cmd {
        return false;
    }
    if run.copies == 0 {
        let ranges = std::mem::take(&mut run.ranges);
        unsafe { barrier(&gpu.device, cmd, true) };
        for range in &ranges {
            let line = format!("after all {:x?}+{:x}", range.buffer.handle, range.offset);
            unsafe { run.take(gpu, cmd, RUN_MAX, line, range.buffer.handle, range.offset, range.bytes) };
        }
        unsafe { barrier(&gpu.device, cmd, false) };
        run.ranges = ranges;
    }
    true
}

/// Behind it, with the title's addresses of both ends.
pub(super) unsafe fn after_copy(
    gpu: &Arc<Gpu>,
    cmd: vk::CommandBuffer,
    [from, to]: [BufferSpan; 2],
    title: [Option<u64>; 2],
    bytes: u64,
) {
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(run) = state.as_mut().and_then(|s| s.open.as_mut()) else { return };
    let n = run.copies;
    let _ = writeln!(
        run.text,
        "copy {n} bytes={bytes:x} from {:x?}+{:x} title={:x?} to {:x?}+{:x} title={:x?}",
        from.buffer(), from.offset(), title[0], to.buffer(), to.offset(), title[1],
    );
    run.copies += 1;
    unsafe {
        barrier(&gpu.device, cmd, true);
        run.take(gpu, cmd, RUN_MAX, format!("copy {n} card"), to.buffer(), to.offset(), bytes);
        run.mark(gpu, cmd);
        barrier(&gpu.device, cmd, false);
    }
    if let Some(address) = title[1] {
        run.pieces.push(Piece { line: format!("copy {n} title"), bytes: Bytes::Title { address, bytes: bytes as usize } });
    }
    run.touched = Instant::now();
}

pub(super) fn title_bytes(address: u64, bytes: usize) -> Vec<u8> {
    use windows_sys::Win32::System::{Diagnostics::Debug::ReadProcessMemory, Threading::GetCurrentProcess};
    let mut out = vec![0; bytes];
    let mut read = 0;
    let ok = unsafe {
        ReadProcessMemory(GetCurrentProcess(), address as *const _, out.as_mut_ptr().cast(), bytes, &mut read)
    };
    out.truncate(if ok == 0 { 0 } else { read });
    out
}

/// Writes the runs the card is done with. Called with the other recorders' logs.
pub(super) fn flush() {
    if !on() {
        return;
    }
    write_done(&STATE, "net");
    write_done(&TABLES, "table");
    for way in &WAYS {
        write_done(&way.state, way.kind);
    }
}

fn write_done(state: &Mutex<Option<Runs>>, kind: &str) {
    let finished: Vec<Run> = {
        let mut state = state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(state) = state.as_mut() else { return };
        let old = |r: &Run| r.touched.elapsed() > Duration::from_secs(1);
        if state.open.as_ref().is_some_and(old) {
            state.waiting.extend(state.open.take());
        }
        state
            .waiting
            .extract_if(.., |r| {
                let done = r.done.mapping().map_or(0, |p| unsafe { p.as_ptr().cast::<u32>().read_volatile() });
                done == r.marks && old(r)
            })
            .collect()
    };
    for mut run in finished {
        let folder = crate::live::live_file_path().and_then(|p| p.parent().map(std::path::Path::to_path_buf)).unwrap_or_default();
        let name = format!("{kind}-{}-{}", run.number, run.run);
        let mut all = Vec::with_capacity(run.bytes as usize);
        for piece in &run.pieces {
            let at = all.len();
            match &piece.bytes {
                Bytes::Card { host, bytes } => {
                    let Some(p) = host.mapping() else { continue };
                    all.extend_from_slice(unsafe { std::slice::from_raw_parts(p.as_ptr().cast::<u8>().cast_const(), *bytes) });
                }
                Bytes::Title { address, bytes } => all.extend(title_bytes(*address, *bytes)),
            }
            let _ = writeln!(run.text, "bytes {at:x}+{:x} {}", all.len() - at, piece.line);
        }
        eprintln!("oldwolf value diag | {name} programs={} copies={} mib={:.1}", run.programs, run.copies, all.len() as f64 / 1048576.0);
        let text = run.text;
        std::thread::spawn(move || {
            let result = std::fs::write(folder.join(format!("{name}.bin")), all)
                .and_then(|()| std::fs::write(folder.join(format!("{name}.txt")), text));
            if let Err(e) = result {
                eprintln!("oldwolf value diag | {name}: {e}");
            }
        });
    }
}

#[test]
fn the_networks_programs_are_known_by_their_hash() {
    assert!(PROGRAMS.is_sorted());
    assert_eq!(table("32af97f8673cb2e1"), Some((2, 1)));
    assert_eq!(table("470170c712ac53dc"), Some((4, 4)));
    assert_eq!(table("0aa7934094794dbf"), Some((0, 9)));
    assert_eq!(table("81b4a76cd35d4c88"), Some((0, 5)));
    assert_eq!([table("7fb270d9e8a126f8"), table("short"), table("")], [None; 3]);
}

#[test]
fn the_ways_steps_are_known_and_none_is_the_networks() {
    let [rays, heads] = &WAYS;
    assert_eq!(["3592426e3e9142d8", "2fe078146e7045ff", "011b1368"].map(|p| rays.step(p)), [Some(0), Some(6), None]);
    assert_eq!(["f1ce9783f963216a", "36e010b53acffd77"].map(|p| heads.step(p)), [Some(0), Some(3)]);
    for way in &WAYS {
        assert!(way.steps[..way.firsts].iter().all(|s| !s.1) && way.firsts <= way.last);
        assert!(way.steps.iter().all(|s| table(s.0).is_none() && s.0.len() == 8));
    }
}
