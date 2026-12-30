//! The console's audio decoder (`xapu.dll`): Opus packets in, float PCM out.
//!
//! A title connects once for one kind of processing, gets a block of memory
//! for its packets and output, and then queues per-stream commands
//! (activate, process, reset, deactivate) and dequeues one result per
//! command. A thread of the connection carries the commands out, as the
//! console's decoder does beside the title: decoded where they were queued,
//! they were a third of the work of the title's mixer thread.
//! `VICTORY_OPUS_ASYNC=0`: decoded when queued, the result ready at once.
//! The order of results is the order of commands either way.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::Layout;
use std::collections::{HashSet, VecDeque};
use std::ffi::c_void;
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;

use opus_pure::OpusDecoder;
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent};

use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
const QUEUE_FULL: HRESULT = 0x8AC8_1000_u32 as i32;
/// No result yet, which titles poll for.
pub(crate) const PENDING_RESULTS: HRESULT = 0x8AC8_1001_u32 as i32;
const INVALID_COMMAND: HRESULT = 0x8AC8_1002_u32 as i32;
const INVALID_STREAM: HRESULT = 0x8AC8_1003_u32 as i32;
const ALREADY_ACTIVE: HRESULT = 0x8AC8_1005_u32 as i32;
const BAD_PACKET: HRESULT = 0x8AC8_1008_u32 as i32;

/// Processing kinds; only plain decoding is implemented.
const DECODE_OPUS: u32 = 1;

const ACTIVATE: u32 = 1;
const DEACTIVATE: u32 = 2;
const PROCESS: u32 = 3;
const NOTIFY: u32 = 4;
const RESET: u32 = 5;

/// Command option: signal the connection's event when the result is ready.
const SIGNAL: u32 = 1;
/// Connect options.
const DEINTERLEAVED_OUTPUT: u32 = 4;
const RESULT_EVENT: u32 = 8;

/// The longest Opus packet duration at 48 kHz (120 ms).
const MAX_FRAMES: usize = 5760;

#[repr(C)]
pub struct ConnectInput {
    process: u32,
    streams: u32,
    commands_per_stream: u32,
    memory: u32,
    frames_per_output: u32,
    options: u32,
}

#[repr(C)]
pub struct ConnectOutput {
    memory: *mut c_void,
    result_event: HANDLE,
}

/// What every command starts with, and what its result echoes.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct CommandId {
    kind: u32,
    stream: u32,
    sequence: u32,
    options: u32,
    context: u64,
}

#[repr(C, packed)]
struct Activate {
    id: CommandId,
    channels: u32,
    init_length: u32,
    init: *const c_void,
    start_pitch: f32,
    processing_length: u32,
    processing: *mut c_void,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Process {
    id: CommandId,
    pitch_ramp: f32,
    target_pitch: f32,
    first_frame: u32,
    frame_count: u32,
    input_length: u32,
    input: *const u8,
    output_length: u32,
    output: *mut u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ApuResult {
    id: CommandId,
    state: u32,
    state_data: u64,
    usec: u64,
    error: HRESULT,
    frames: u32,
    output_length: u32,
    output: *mut u8,
    pitch: f32,
    input_length: u32,
    input: *const u8,
}

// SAFETY: the raw pointers are title addresses carried through, never
// dereferenced after the result is made.
unsafe impl Send for ApuResult {}

pub struct Connection {
    memory: *mut u8,
    layout: Layout,
    per_stream: u32,
    shared: Arc<Shared>,
    /// The thread that carries out the commands, and the way to it.
    worker: Option<(mpsc::Sender<Work>, std::thread::JoinHandle<()>)>,
}

/// Bounded history size for Opus repeat-rate measurement (per kind).
const REPEAT_CAP: usize = 16_384;
/// Interval between `victory opus repeat |` summary lines on stderr.
const REPEAT_LOG_SECS: f64 = 10.0;

#[inline]
fn fnv_seed(channels: usize) -> u64 {
    0xcbf2_9ce4_8422_2325_u64 ^ (channels as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

#[inline]
fn fnv_step(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^= bytes.len() as u64;
    h.wrapping_mul(0x0000_0100_0000_01b3)
}

struct StreamSlot {
    decoder: OpusDecoder,
    prefix_hash: u64,
    packets_in_stream: u32,
}

impl StreamSlot {
    fn new(decoder: OpusDecoder) -> Self {
        let prefix_hash = fnv_seed(decoder.channels());
        Self { decoder, prefix_hash, packets_in_stream: 0 }
    }

    fn reset_hash(&mut self) {
        self.prefix_hash = fnv_seed(self.decoder.channels());
        self.packets_in_stream = 0;
    }
}

struct BoundedSeen {
    set: HashSet<u64>,
    order: VecDeque<u64>,
}

impl BoundedSeen {
    fn new() -> Self {
        Self { set: HashSet::new(), order: VecDeque::new() }
    }

    /// Returns `true` if `key` was already seen; otherwise records it, evicting
    /// the oldest key once `REPEAT_CAP` is reached.
    fn check_and_insert(&mut self, key: u64) -> bool {
        if self.set.contains(&key) {
            return true;
        }
        if self.order.len() >= REPEAT_CAP
            && let Some(old) = self.order.pop_front()
        {
            self.set.remove(&old);
        }
        self.set.insert(key);
        self.order.push_back(key);
        false
    }
}

struct RepeatStats {
    seen_prefix: BoundedSeen,
    seen_raw: BoundedSeen,
    window_start: Instant,
    packets: u64,
    decode_ns: u64,
    prefix_hits: u64,
    prefix_decode_ns: u64,
    raw_hits: u64,
    raw_decode_ns: u64,
    starts: u64,
    repeat_starts: u64,
    #[cfg(test)]
    total_packets: u64,
    #[cfg(test)]
    total_prefix_hits: u64,
    #[cfg(test)]
    total_raw_hits: u64,
    #[cfg(test)]
    total_prefix_decode_ns: u64,
}

impl RepeatStats {
    fn new() -> Self {
        Self {
            seen_prefix: BoundedSeen::new(),
            seen_raw: BoundedSeen::new(),
            window_start: Instant::now(),
            packets: 0,
            decode_ns: 0,
            prefix_hits: 0,
            prefix_decode_ns: 0,
            raw_hits: 0,
            raw_decode_ns: 0,
            starts: 0,
            repeat_starts: 0,
            #[cfg(test)]
            total_packets: 0,
            #[cfg(test)]
            total_prefix_hits: 0,
            #[cfg(test)]
            total_raw_hits: 0,
            #[cfg(test)]
            total_prefix_decode_ns: 0,
        }
    }

    fn record(&mut self, prefix_hash: u64, raw_hash: u64, is_start: bool, decode_ns: u64) {
        let prefix_hit = self.seen_prefix.check_and_insert(prefix_hash);
        let raw_hit = self.seen_raw.check_and_insert(raw_hash);
        self.packets += 1;
        self.decode_ns += decode_ns;
        if is_start {
            self.starts += 1;
            if prefix_hit {
                self.repeat_starts += 1;
            }
        }
        if prefix_hit {
            self.prefix_hits += 1;
            self.prefix_decode_ns += decode_ns;
        }
        if raw_hit {
            self.raw_hits += 1;
            self.raw_decode_ns += decode_ns;
        }
        #[cfg(test)]
        {
            self.total_packets += 1;
            if prefix_hit {
                self.total_prefix_hits += 1;
                self.total_prefix_decode_ns += decode_ns;
            }
            if raw_hit {
                self.total_raw_hits += 1;
            }
        }
        if self.packets & 255 == 0 {
            let secs = self.window_start.elapsed().as_secs_f64();
            if secs >= REPEAT_LOG_SECS {
                let pct = |n: u64, d: u64| if d == 0 { 0.0 } else { n as f64 * 100.0 / d as f64 };
                eprintln!(
                    "victory opus repeat | s={secs:.1} pkts={} decode_ms={:.1} | prefix_repeat={} ({:.1}%) repeat_decode_ms={:.1} ({:.1}%) | raw_repeat={} ({:.1}%) raw_decode_ms={:.1} | starts={} repeat_starts={} | seen_prefix={}",
                    self.packets,
                    self.decode_ns as f64 / 1e6,
                    self.prefix_hits,
                    pct(self.prefix_hits, self.packets),
                    self.prefix_decode_ns as f64 / 1e6,
                    pct(self.prefix_decode_ns, self.decode_ns),
                    self.raw_hits,
                    pct(self.raw_hits, self.packets),
                    self.raw_decode_ns as f64 / 1e6,
                    self.starts,
                    self.repeat_starts,
                    self.seen_prefix.set.len(),
                );
                self.window_start = Instant::now();
                self.packets = 0;
                self.decode_ns = 0;
                self.prefix_hits = 0;
                self.prefix_decode_ns = 0;
                self.raw_hits = 0;
                self.raw_decode_ns = 0;
                self.starts = 0;
                self.repeat_starts = 0;
            }
        }
    }
}

struct Decoders {
    slots: Vec<Option<StreamSlot>>,
    repeats: RepeatStats,
}

struct Shared {
    event: HANDLE,
    options: u32,
    /// Locked by whoever carries out commands alone.
    decoders: Mutex<Decoders>,
    state: Mutex<State>,
}

// SAFETY: the event is a kernel object, closed after the worker ended.
unsafe impl Send for Shared {}
// SAFETY: as above.
unsafe impl Sync for Shared {}

/// A command to carry out.
struct Work {
    result: ApuResult,
    /// Of an activate command.
    channels: u32,
    /// Of a process command.
    process: Option<Process>,
}

// SAFETY: the pointers are into the connection's memory, which outlives the
// worker; the title leaves a command's buffers alone until its result.
unsafe impl Send for Work {}

struct State {
    /// Results not yet dequeued, per stream.
    queued: Vec<u32>,
    results: VecDeque<ApuResult>,
    commands: u32,
    dequeued: u32,
}

fn lock(c: &Connection) -> std::sync::MutexGuard<'_, State> {
    c.shared.state.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether commands are carried out by a thread of their own
/// (`VICTORY_OPUS_ASYNC=0`: where they are queued).
fn opus_async() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_OPUS_ASYNC").is_none_or(|v| v != "0"))
}

/// Priority of the Opus decoder thread (`OPUS_PRIORITY`, the host's live switch):
/// 0 = time-critical (legacy), 1 = highest, 2 = above normal, 3 = normal.
pub static PRIORITY: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cfg(windows)]
fn priority_value(level: u8) -> i32 {
    use windows_sys::Win32::System::Threading::{
        THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_HIGHEST, THREAD_PRIORITY_NORMAL,
        THREAD_PRIORITY_TIME_CRITICAL,
    };
    match level {
        1 => THREAD_PRIORITY_HIGHEST,
        2 => THREAD_PRIORITY_ABOVE_NORMAL,
        3 => THREAD_PRIORITY_NORMAL,
        _ => THREAD_PRIORITY_TIME_CRITICAL,
    }
}

#[cfg(windows)]
fn follow_priority(current: &mut u8) {
    let wanted = PRIORITY.load(std::sync::atomic::Ordering::Relaxed).min(3);
    if wanted != *current {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
        // SAFETY: this thread's own priority.
        unsafe { SetThreadPriority(GetCurrentThread(), priority_value(wanted)) };
        *current = wanted;
    }
}

/// Starts the thread that carries out a connection's commands; without one
/// they are carried out where they are queued.
fn start_worker(shared: &Arc<Shared>) -> Option<(mpsc::Sender<Work>, std::thread::JoinHandle<()>)> {
    let (sender, work) = mpsc::channel::<Work>();
    let shared = Arc::clone(shared);
    std::thread::Builder::new()
        .name("victory Opus decoder".into())
        .spawn(move || {
            // As the XMA decoder's: the console decodes in hardware.
            #[cfg(windows)]
            let mut prio = u8::MAX;
            #[cfg(windows)]
            follow_priority(&mut prio);
            for work in work {
                #[cfg(windows)]
                follow_priority(&mut prio);
                carry_out(&shared, work);
            }
        })
        .ok()
        .map(|thread| (sender, thread))
}

/// Carries a command out and queues its result.
fn carry_out(shared: &Shared, work: Work) {
    let Work { mut result, channels, process: command } = work;
    let id = result.id;
    {
        let mut decoders = shared.decoders.lock().unwrap_or_else(|e| e.into_inner());
        let Decoders { slots, repeats } = &mut *decoders;
        let slot = &mut slots[id.stream as usize];
        match id.kind {
            ACTIVATE => {
                result.error = if slot.is_some() {
                    ALREADY_ACTIVE
                } else if !(1..=2).contains(&channels) {
                    E_INVALIDARG
                } else {
                    match OpusDecoder::new(48_000, channels as usize) {
                        Ok(d) => {
                            *slot = Some(StreamSlot::new(d));
                            S_OK
                        }
                        Err(_) => E_INVALIDARG,
                    }
                };
            }
            DEACTIVATE => *slot = None,
            RESET => {
                if let Some(s) = slot {
                    let _ = s.decoder.reset_state();
                    s.reset_hash();
                }
            }
            PROCESS => match (slot, &command) {
                (Some(s), Some(command)) => process(s, repeats, shared.options, command, &mut result),
                _ => result.error = INVALID_STREAM,
            },
            // Nothing to do but answer; other kinds are refused when queued.
            NOTIFY => {}
            _ => unreachable!("refused when queued"),
        }
    }
    shared.state.lock().unwrap_or_else(|e| e.into_inner()).results.push_back(result);
    if id.options & SIGNAL != 0 && !shared.event.is_null() {
        // SAFETY: our event.
        unsafe { SetEvent(shared.event) };
    }
}

pub extern "system" fn XApuConnect(
    input: *const ConnectInput,
    output: *mut ConnectOutput,
    handle: *mut *mut Connection,
) -> HRESULT {
    if input.is_null() || output.is_null() || handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    let input = unsafe { &*input };
    if !(1..=500).contains(&input.streams)
        || !(1..=16).contains(&input.commands_per_stream)
        || input.memory == 0
    {
        return E_INVALIDARG;
    }
    if input.process != DECODE_OPUS {
        // shortcut: rate conversion (decode-convert, PCM convert) is not
        // implemented; add a resampler if a title connects for it.
        tracing::warn!(
            process = input.process,
            "audio decoder: processing kind not implemented"
        );
        return E_NOTIMPL;
    }
    if input.frames_per_output != 0 {
        return E_INVALIDARG;
    }
    let Ok(layout) = Layout::from_size_align(input.memory as usize, 16) else {
        return E_INVALIDARG;
    };
    // SAFETY: non-zero size.
    let memory = unsafe { std::alloc::alloc_zeroed(layout) };
    if memory.is_null() {
        return E_OUTOFMEMORY;
    }
    let event = if input.options & RESULT_EVENT != 0 {
        // SAFETY: plain auto-reset event, no name.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        if event.is_null() {
            // SAFETY: allocated above with `layout`.
            unsafe { std::alloc::dealloc(memory, layout) };
            return E_OUTOFMEMORY;
        }
        event
    } else {
        std::ptr::null_mut()
    };
    let streams = input.streams as usize;
    tracing::info!(
        streams,
        memory = input.memory,
        options = input.options,
        "audio decoder connected"
    );
    let shared = Arc::new(Shared {
        event,
        options: input.options,
        decoders: Mutex::new(Decoders {
            slots: (0..streams).map(|_| None).collect(),
            repeats: RepeatStats::new(),
        }),
        state: Mutex::new(State {
            queued: vec![0; streams],
            results: VecDeque::new(),
            commands: 0,
            dequeued: 0,
        }),
    });
    let worker = if opus_async() { start_worker(&shared) } else { None };
    let connection = Box::new(Connection { memory, layout, per_stream: input.commands_per_stream, shared, worker });
    // SAFETY: checked non-null.
    unsafe {
        output.write(ConnectOutput {
            memory: memory.cast(),
            result_event: event,
        });
        handle.write(Box::into_raw(connection));
    }
    S_OK
}

pub extern "system" fn XApuDisconnect(handle: *mut Connection) -> HRESULT {
    if handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XApuConnect`; disconnected once.
    let mut connection = unsafe { Box::from_raw(handle) };
    if let Some((sender, thread)) = connection.worker.take() {
        // Nothing more comes: it ends when what was queued is done.
        drop(sender);
        let _ = thread.join();
    }
    let event = connection.shared.event;
    if !event.is_null() {
        // SAFETY: our event.
        unsafe { CloseHandle(event) };
    }
    // SAFETY: allocated in `XApuConnect` with this layout.
    unsafe { std::alloc::dealloc(connection.memory, connection.layout) };
    S_OK
}

pub extern "system" fn XApuEnqueueCommand(
    handle: *mut Connection,
    command: *const CommandId,
    total: *mut u32,
) -> HRESULT {
    if handle.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a connection from `XApuConnect`; every command starts with an id.
    let (connection, id) = unsafe { (&*handle, command.read_unaligned()) };
    let mut state = lock(connection);
    let stream = id.stream as usize;
    if stream >= state.queued.len() {
        return INVALID_STREAM;
    }
    if state.queued[stream] >= connection.per_stream {
        return QUEUE_FULL;
    }
    let kind = id.kind;
    if !(ACTIVATE..=RESET).contains(&kind) {
        return INVALID_COMMAND;
    }
    let result = ApuResult {
        id,
        state: 0,
        state_data: 0,
        usec: 0,
        error: S_OK,
        frames: 0,
        output_length: 0,
        output: std::ptr::null_mut(),
        pitch: 1.0,
        input_length: 0,
        input: std::ptr::null(),
    };
    let channels = if id.kind == ACTIVATE {
        // SAFETY: an activate command is this struct.
        let channels = unsafe { command.cast::<Activate>().read_unaligned() }.channels;
        tracing::debug!(stream, channels, "Opus stream activated");
        channels
    } else {
        0
    };
    // SAFETY: a process command is this struct.
    let process = (id.kind == PROCESS).then(|| unsafe { command.cast::<Process>().read_unaligned() });
    state.queued[stream] += 1;
    state.commands = state.commands.wrapping_add(1);
    if !total.is_null() {
        // SAFETY: optional out parameter.
        unsafe { total.write(state.commands) };
    }
    let work = Work { result, channels, process };
    match &connection.worker {
        // (Sent with the lock held: the order of two threads' commands is
        // the order they were counted in. A worker that died carries out
        // nothing: the command comes back and is carried out here.)
        Some((sender, _)) => {
            if let Err(back) = sender.send(work) {
                drop(state);
                carry_out(&connection.shared, back.0);
            }
        }
        None => {
            drop(state);
            carry_out(&connection.shared, work);
        }
    }
    S_OK
}

/// Sample count at 48 kHz from an Opus packet's RFC 6716 TOC byte without
/// running the decoder.
fn opus_packet_samples(packet: &[u8]) -> usize {
    let Some(&toc) = packet.first() else {
        return 0;
    };
    let config = (toc >> 3) as usize;
    let frame_samples: usize = match config {
        0..=11 => [480, 960, 1920, 2880][config & 3],
        12..=15 => [480, 960][config & 1],
        _ => [120, 240, 480, 960][config & 3],
    };
    let num_frames = match toc & 3 {
        0 => 1,
        1 | 2 => 2,
        _ => packet.get(1).map_or(1, |&b| (b & 0x3f) as usize),
    };
    frame_samples.saturating_mul(num_frames).min(MAX_FRAMES)
}

/// Decodes one packet into the command's output buffer, keeping the frames
/// from `first_frame` on, at most `frame_count` of them.
fn process(
    slot: &mut StreamSlot,
    repeats: &mut RepeatStats,
    options: u32,
    command: &Process,
    result: &mut ApuResult,
) {
    let channels = slot.decoder.channels();
    let (input, input_length) = (command.input, command.input_length);
    let (output, output_length) = (command.output, command.output_length);
    result.input = input;
    result.input_length = input_length;
    result.output = output;
    if input.is_null() || output.is_null() || input_length == 0 {
        result.error = E_INVALIDARG;
        return;
    }
    // SAFETY: the title's packet in its connection memory.
    let packet = unsafe { std::slice::from_raw_parts(input, input_length as usize) };
    if !crate::graphics::audio_enabled() {
        let decoded = opus_packet_samples(packet);
        let first = (command.first_frame as usize).min(decoded);
        let frames = (decoded - first)
            .min(command.frame_count as usize)
            .min(output_length as usize / (4 * channels));
        let bytes = frames * channels * 4;
        if bytes > 0 {
            // SAFETY: `output` is non-null and holds at least `bytes <= output_length` bytes.
            let out = unsafe { std::slice::from_raw_parts_mut(output, bytes) };
            out.fill(0);
        }
        result.frames = frames as u32;
        result.output_length = bytes as u32;
        return;
    }
    // Room for what the packet holds: most are 20 ms, a sixth of the most.
    let room = match opus_packet_samples(packet) {
        0 => MAX_FRAMES,
        n => n,
    };
    let mut pcm = vec![0f32; room * channels];
    let is_start = slot.packets_in_stream == 0;
    slot.prefix_hash = fnv_step(slot.prefix_hash, packet);
    slot.packets_in_stream = slot.packets_in_stream.saturating_add(1);
    let raw_hash = fnv_step(fnv_seed(channels), packet);
    let t0 = Instant::now();
    let decoded = match slot.decoder.decode(packet, room, &mut pcm) {
        Ok(n) => n,
        Err(_) => {
            result.error = BAD_PACKET;
            return;
        }
    };
    repeats.record(slot.prefix_hash, raw_hash, is_start, t0.elapsed().as_nanos() as u64);
    let first = (command.first_frame as usize).min(decoded);
    let frames = (decoded - first)
        .min(command.frame_count as usize)
        .min(output_length as usize / (4 * channels));
    let kept = &pcm[first * channels..(first + frames) * channels];
    let bytes = frames * channels * 4;
    if bytes > 0 {
        // SAFETY: `output` is non-null and holds at least `bytes <= output_length` bytes;
        // writing raw bytes avoids requiring 4-byte alignment on the title's `*mut u8`.
        let out = unsafe { std::slice::from_raw_parts_mut(output, bytes) };
        if options & DEINTERLEAVED_OUTPUT != 0 && channels == 2 {
            let (left, right) = out.split_at_mut(frames * 4);
            let (left, _) = left.as_chunks_mut::<4>();
            let (right, _) = right.as_chunks_mut::<4>();
            for (i, frame) in kept.as_chunks::<2>().0.iter().enumerate() {
                left[i] = frame[0].to_le_bytes();
                right[i] = frame[1].to_le_bytes();
            }
        } else {
            for (dst, &sample) in out.as_chunks_mut::<4>().0.iter_mut().zip(kept) {
                *dst = sample.to_le_bytes();
            }
        }
    }
    result.frames = frames as u32;
    result.output_length = bytes as u32;
}

pub extern "system" fn XApuDequeueResult(handle: *mut Connection, out: *mut ApuResult) -> HRESULT {
    if handle.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a connection from `XApuConnect`.
    let mut state = lock(unsafe { &*handle });
    let Some(result) = state.results.pop_front() else {
        return PENDING_RESULTS;
    };
    let stream = result.id.stream as usize;
    state.queued[stream] -= 1;
    state.dequeued = state.dequeued.wrapping_add(1);
    // SAFETY: the title passes room for one result.
    unsafe { out.write_unaligned(result) };
    S_OK
}

pub extern "system" fn XApuGetResultCount(handle: *mut Connection, total: *mut u32) -> u32 {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: a connection from `XApuConnect`.
    let state = lock(unsafe { &*handle });
    if !total.is_null() {
        // SAFETY: optional out parameter.
        unsafe { total.write(state.dequeued) };
    }
    state.results.len() as u32
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "apu",
        dlls: &["xapu.dll"],
        exports: vec![
            hle_export!(XApuConnect),
            hle_export!(XApuDisconnect),
            hle_export!(XApuEnqueueCommand),
            hle_export!(XApuDequeueResult),
            hle_export!(XApuGetResultCount),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use opus_pure::{Application, OpusEncoder};

    fn id(kind: u32, stream: u32) -> CommandId {
        CommandId {
            kind,
            stream,
            sequence: 7,
            options: 0,
            context: 0x1234,
        }
    }

    /// Dequeues the next result, which may still be on its way.
    fn dequeue(handle: *mut Connection, out: *mut ApuResult) -> HRESULT {
        wait_for(handle, 1);
        XApuDequeueResult(handle, out)
    }

    fn wait_for(handle: *mut Connection, results: u32) {
        let start = std::time::Instant::now();
        while XApuGetResultCount(handle, std::ptr::null_mut()) < results {
            assert!(start.elapsed().as_secs() < 10, "no result came");
            std::thread::yield_now();
        }
    }

    #[test]
    fn decodes_opus_as_the_title_drives_it() {
        assert_eq!(size_of::<ApuResult>(), 0x50);
        // 256 mono/stereo streams, two commands each, as the title connects.
        let input = ConnectInput {
            process: DECODE_OPUS,
            streams: 256,
            commands_per_stream: 2,
            memory: 0x10_4000,
            frames_per_output: 0,
            options: 1,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
        let base = output.memory.cast::<u8>();

        let activate = Activate {
            id: id(ACTIVATE, 3),
            channels: 2,
            init_length: 0,
            init: std::ptr::null(),
            start_pitch: 1.0,
            processing_length: 0,
            processing: std::ptr::null_mut(),
        };
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()),
            S_OK
        );

        // A 20 ms stereo packet of a 440 Hz tone.
        let tone: Vec<f32> = (0..960 * 2)
            .map(|i| ((i / 2) as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5)
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();
        // SAFETY: inside the connection memory.
        unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
        let process = Process {
            id: id(PROCESS, 3),
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: 960,
            input_length: n as u32,
            input: base,
            output_length: 0xf00 * 2,
            output: base.wrapping_add(0x14000),
        };
        let mut total = 0;
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const process).cast(), &mut total),
            S_OK
        );
        assert_eq!(total, 2);
        // Two results queued for stream 3: its queue is full.
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const process).cast(), &mut total),
            QUEUE_FULL
        );
        wait_for(handle, 2);

        let mut result = std::mem::MaybeUninit::<ApuResult>::zeroed();
        assert_eq!(dequeue(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let first = unsafe { result.assume_init() };
        let (kind, error, context) = (first.id.kind, first.error, first.id.context);
        assert_eq!((kind, error, context), (ACTIVATE, S_OK, 0x1234));
        assert_eq!(dequeue(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let decoded = unsafe { result.assume_init() };
        let (kind, error, frames, length) = (
            decoded.id.kind,
            decoded.error,
            decoded.frames,
            decoded.output_length,
        );
        assert_eq!((kind, error, frames, length), (PROCESS, S_OK, 960, 960 * 8));
        // SAFETY: the decoder wrote 960 stereo frames there.
        let pcm =
            unsafe { std::slice::from_raw_parts(base.wrapping_add(0x14000).cast::<f32>(), 1920) };
        let energy: f32 = pcm.iter().map(|s| s * s).sum::<f32>() / 1920.0;
        assert!(energy > 0.01, "decoded a tone, energy {energy}");
        assert_eq!(
            XApuDequeueResult(handle, result.as_mut_ptr()),
            PENDING_RESULTS
        );
        let mut dequeued = 0;
        assert_eq!(XApuGetResultCount(handle, &mut dequeued), 0);
        assert_eq!(dequeued, 2);

        // A process on a stream that was never activated fails in its result.
        let mut stray = process;
        stray.id.stream = 4;
        stray.id.kind = 9;
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const stray).cast(), &mut total),
            INVALID_COMMAND
        );
        stray.id.kind = PROCESS;
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const stray).cast(), &mut total),
            S_OK
        );
        assert_eq!(dequeue(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let error = unsafe { result.assume_init() }.error;
        assert_eq!(error, INVALID_STREAM);
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    #[test]
    fn a_buffer_of_the_packets_size_changes_no_sample() {
        for channels in [1usize, 2] {
            for size in [120usize, 240, 480, 960, 1920, 2880] {
                let mut encoder = OpusEncoder::new(48_000, channels as _, Application::Audio).unwrap();
                let mut short = OpusDecoder::new(48_000, channels as _).unwrap();
                let mut long = OpusDecoder::new(48_000, channels as _).unwrap();
                for turn in 0..6 {
                    let tone: Vec<f32> = (0..size * channels)
                        .map(|i| {
                            let at = (turn * size + i / channels) as f32 / 48_000.0;
                            (at * (300.0 + 200.0 * (i % channels) as f32) * std::f32::consts::TAU).sin() * 0.4
                        })
                        .collect();
                    let mut packet = [0u8; 4000];
                    let n = encoder.encode(&tone, size, &mut packet).unwrap();
                    // The fourth is a packet of its first byte alone: no sound sent.
                    let packet = &packet[..if turn == 3 { 1 } else { n }];
                    let room = opus_packet_samples(packet);
                    let (mut a, mut b) = (vec![0f32; room * channels], vec![0f32; MAX_FRAMES * channels]);
                    let (x, y) = (short.decode(packet, room, &mut a), long.decode(packet, MAX_FRAMES, &mut b));
                    assert_eq!(x.is_ok(), y.is_ok(), "size {size} channels {channels} turn {turn}");
                    if let (Ok(x), Ok(y)) = (x, y) {
                        assert_eq!(x, y, "size {size} channels {channels} turn {turn}");
                        let bits = |v: &[f32]| v.iter().map(|s| s.to_bits()).collect::<Vec<_>>();
                        assert_eq!(bits(&a[..x * channels]), bits(&b[..y * channels]));
                    }
                }
            }
        }
    }

    #[test]
    fn decodes_into_unaligned_output_interleaved_and_deinterleaved() {
        let tone: Vec<f32> = (0..960 * 2)
            .map(|i| {
                let phase = (i / 2) as f32 * std::f32::consts::TAU / 48_000.0;
                if i % 2 == 0 {
                    (phase * 440.0).sin() * 0.5
                } else {
                    (phase * 880.0).sin() * 0.25
                }
            })
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();

        for (options, deinterleaved) in [(0u32, false), (DEINTERLEAVED_OUTPUT, true)] {
            let input = ConnectInput {
                process: DECODE_OPUS,
                streams: 4,
                commands_per_stream: 4,
                memory: 0x4_0000,
                frames_per_output: 0,
                options,
            };
            let mut output = ConnectOutput {
                memory: std::ptr::null_mut(),
                result_event: std::ptr::null_mut(),
            };
            let mut handle = std::ptr::null_mut();
            assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
            let base = output.memory.cast::<u8>();

            // Invalid channel counts fail cleanly without activating the stream.
            for bad_channels in [0u32, 3, u32::MAX] {
                let bad = Activate {
                    id: id(ACTIVATE, 0),
                    channels: bad_channels,
                    init_length: 0,
                    init: std::ptr::null(),
                    start_pitch: 1.0,
                    processing_length: 0,
                    processing: std::ptr::null_mut(),
                };
                assert_eq!(
                    XApuEnqueueCommand(handle, (&raw const bad).cast(), std::ptr::null_mut()),
                    S_OK
                );
                let mut res = std::mem::MaybeUninit::<ApuResult>::zeroed();
                assert_eq!(dequeue(handle, res.as_mut_ptr()), S_OK);
                // SAFETY: written by `XApuDequeueResult`.
                let err = unsafe { res.assume_init() }.error;
                assert_eq!(err, E_INVALIDARG, "channels={bad_channels}");
            }

            // Activate two identical stereo decoders so aligned and unaligned outputs match bit-for-bit.
            for stream in [0u32, 1] {
                let activate = Activate {
                    id: id(ACTIVATE, stream),
                    channels: 2,
                    init_length: 0,
                    init: std::ptr::null(),
                    start_pitch: 1.0,
                    processing_length: 0,
                    processing: std::ptr::null_mut(),
                };
                assert_eq!(
                    XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()),
                    S_OK
                );
                let mut res = std::mem::MaybeUninit::<ApuResult>::zeroed();
                assert_eq!(dequeue(handle, res.as_mut_ptr()), S_OK);
                // SAFETY: written by `XApuDequeueResult`.
                let err = unsafe { res.assume_init() }.error;
                assert_eq!(err, S_OK);
            }

            // SAFETY: inside the connection memory.
            unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
            let aligned_out = base.wrapping_add(0x10000);
            let unaligned_out = base.wrapping_add(0x20001); // 1 mod 4: misaligned for f32

            for (stream, out_ptr, frame_count) in [
                (0u32, aligned_out, 960u32),
                (1u32, unaligned_out, 960u32),
                (1u32, base.wrapping_add(0x30003), 0u32), // zero frames at misaligned ptr
            ] {
                let proc_cmd = Process {
                    id: id(PROCESS, stream),
                    pitch_ramp: 0.0,
                    target_pitch: 1.0,
                    first_frame: 0,
                    frame_count,
                    input_length: n as u32,
                    input: base,
                    output_length: 960 * 8,
                    output: out_ptr,
                };
                assert_eq!(
                    XApuEnqueueCommand(handle, (&raw const proc_cmd).cast(), std::ptr::null_mut()),
                    S_OK
                );
                let mut res = std::mem::MaybeUninit::<ApuResult>::zeroed();
                assert_eq!(dequeue(handle, res.as_mut_ptr()), S_OK);
                // SAFETY: written by `XApuDequeueResult`.
                let decoded = unsafe { res.assume_init() };
                let (err, frames, len) = (decoded.error, decoded.frames, decoded.output_length);
                assert_eq!((err, frames, len), (S_OK, frame_count, frame_count * 8));
            }

            // SAFETY: both output regions are inside connection memory and hold 960 * 8 bytes.
            let (aligned_bytes, unaligned_bytes) = unsafe {
                (
                    std::slice::from_raw_parts(aligned_out, 960 * 8),
                    std::slice::from_raw_parts(unaligned_out, 960 * 8),
                )
            };
            assert_eq!(
                unaligned_bytes, aligned_bytes,
                "unaligned output must match aligned output (deinterleaved={deinterleaved})"
            );
            let samples: Vec<f32> = unaligned_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            let energy: f32 = samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32;
            assert!(
                energy > 0.01,
                "expected decoded tone (deinterleaved={deinterleaved}), energy={energy}"
            );
            assert_eq!(XApuDisconnect(handle), S_OK);
        }
    }

    #[cfg(windows)]
    #[test]
    fn opus_priority_levels_map_cleanly() {
        use windows_sys::Win32::System::Threading::{
            THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_HIGHEST, THREAD_PRIORITY_NORMAL,
            THREAD_PRIORITY_TIME_CRITICAL,
        };
        assert_eq!(priority_value(0), THREAD_PRIORITY_TIME_CRITICAL);
        assert_eq!(priority_value(1), THREAD_PRIORITY_HIGHEST);
        assert_eq!(priority_value(2), THREAD_PRIORITY_ABOVE_NORMAL);
        assert_eq!(priority_value(3), THREAD_PRIORITY_NORMAL);
        assert_eq!(priority_value(99), THREAD_PRIORITY_TIME_CRITICAL);
    }

    #[test]
    fn opus_repeat_counter_tracks_stateful_prefixes_and_decode_time() {
        let mut enc = OpusEncoder::new(48_000, 1, Application::Audio).expect("encoder");
        let make_pkt = |enc: &mut OpusEncoder, freq: f32| {
            let pcm: Vec<f32> = (0..960)
                .map(|i| (2.0 * std::f32::consts::PI * freq * i as f32 / 48_000.0).sin() * 0.4)
                .collect();
            let mut buf = vec![0u8; 4000];
            let n = enc.encode(&pcm, 960, &mut buf).expect("encode");
            buf.truncate(n);
            buf
        };
        let p0 = make_pkt(&mut enc, 440.0);
        let p1 = make_pkt(&mut enc, 660.0);

        let mut repeats = RepeatStats::new();
        let mut s0 = StreamSlot::new(OpusDecoder::new(48_000, 1).expect("dec"));
        let mut out = vec![0u8; 960 * 4];
        let run_one = |slot: &mut StreamSlot, repeats: &mut RepeatStats, pkt: &[u8], out: &mut [u8]| {
            let cmd = Process {
                id: id(PROCESS, 0),
                pitch_ramp: 0.0,
                target_pitch: 1.0,
                first_frame: 0,
                frame_count: 960,
                input_length: pkt.len() as u32,
                input: pkt.as_ptr(),
                output_length: out.len() as u32,
                output: out.as_mut_ptr(),
            };
            let mut res = ApuResult {
                id: id(PROCESS, 0),
                state: 0,
                state_data: 0,
                usec: 0,
                error: S_OK,
                frames: 0,
                output_length: 0,
                output: std::ptr::null_mut(),
                pitch: 1.0,
                input_length: 0,
                input: std::ptr::null(),
            };
            process(slot, repeats, 0, &cmd, &mut res);
            let err = res.error;
            assert_eq!(err, S_OK);
        };

        // First playback of (p0, p1): 0 repeats.
        run_one(&mut s0, &mut repeats, &p0, &mut out);
        run_one(&mut s0, &mut repeats, &p1, &mut out);
        assert_eq!((repeats.total_packets, repeats.total_prefix_hits, repeats.total_raw_hits), (2, 0, 0));

        // Second playback from fresh stream (same prefix): 2 stateful prefix repeats.
        let mut s1 = StreamSlot::new(OpusDecoder::new(48_000, 1).expect("dec"));
        run_one(&mut s1, &mut repeats, &p0, &mut out);
        run_one(&mut s1, &mut repeats, &p1, &mut out);
        assert_eq!((repeats.total_packets, repeats.total_prefix_hits, repeats.total_raw_hits), (4, 2, 2));

        // Playing p1 first on a fresh stream: raw packet matches, but stateful prefix does NOT.
        let mut s2 = StreamSlot::new(OpusDecoder::new(48_000, 1).expect("dec"));
        run_one(&mut s2, &mut repeats, &p1, &mut out);
        assert_eq!((repeats.total_packets, repeats.total_prefix_hits, repeats.total_raw_hits), (5, 2, 3));
    }
}
