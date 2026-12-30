//! OLDWOLF_DRAW_MARKERS=1: per-draw GPU progress through VK_AMD_buffer_marker.
//! Each native draw writes its sequence number into slot 0 when it reaches the
//! top of the pipe and into slot 1 when it leaves the bottom. After a GPU hang
//! the two slots name the draw that started and never finished, so a hung
//! render pass is narrowed to one draw (shader pair, launch kind, group cap).
//! Off: no extension, no buffer, one atomic load per draw.
use std::sync::{
    Mutex, OnceLock,
    atomic::{AtomicU32, Ordering::Relaxed},
};

use ash::vk;

use crate::gpu::Gpu;
use crate::memory::{Buffer, Placement};

/// `OLDWOLF_DRAW_MARKER_STEP`: every how many draws the GPU writes its progress
/// (16; 1 = every draw, with the counts of indirect ones). A marker is an
/// end-of-pipe event: two a draw took 0.33 us, 6 ms of an 18,000 draw frame,
/// and copying the counts emptied the GPU in front of each mesh pass. Labels are
/// kept for all draws, so a report names the draws up to the next mark.
fn step() -> u32 {
    static STEP: OnceLock<u32> = OnceLock::new();
    *STEP.get_or_init(|| {
        let default = if cfg!(test) { 1 } else { 16 };
        std::env::var("OLDWOLF_DRAW_MARKER_STEP").ok().and_then(|v| v.trim().parse().ok()).filter(|&n| n > 0).unwrap_or(default)
    })
}

/// `HANG_MARKS`: the same while the title runs, 0 for none at all. The
/// extension has to be there from the start (`OLDWOLF_DRAW_MARKERS=1`).
fn every() -> u32 {
    if cfg!(test) {
        return step();
    }
    match crate::live::int(crate::live::Id::HangMarks) {
        n if n <= 0 => 0,
        16 => step(),
        n => n as u32,
    }
}

/// Labels kept for the last RING draws. Sized above multiple full frames of
/// parallel lane recording so a hung draw's label is never overwritten before
/// timeout diagnostics run.
const RING: u32 = 65536;
const SHARDS: usize = 64;
const SHARD_LEN: usize = (RING as usize) / SHARDS;

/// `OLDWOLF_FAST_DRAW_MARKERS=1` (default OFF): zero-alloc structured marker
/// ring with 64-way sharded locks and deferred text formatting (formats only
/// on timeout/device-loss `report()` or `dump_range()`, never per draw).
pub(crate) fn fast_draw_markers() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    #[cfg(test)]
    if let Some(v) = TEST_FAST_DRAW_MARKERS.with(std::cell::Cell::get) {
        return v;
    }
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_FAST_DRAW_MARKERS").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    static TEST_FAST_DRAW_MARKERS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(in crate::direct) fn set_test_fast_draw_markers(val: Option<bool>) {
    TEST_FAST_DRAW_MARKERS.with(|c| c.set(val));
}

#[derive(Clone, Copy)]
pub(in crate::direct) enum FastEntry {
    Empty,
    DrawLinear {
        count: u32,
        instances: u32,
        start: u32,
        instance: u32,
        ez_code: u8,
        zt: u8,
        zw: u8,
        zop: i32,
    },
    DrawIndexed {
        count: u32,
        instances: u32,
        start: u32,
        vertex: i32,
        instance: u32,
        ez_code: u8,
        zt: u8,
        zw: u8,
        zop: i32,
    },
    DrawIndirect {
        max: u32,
        ez_code: u8,
        zt: u8,
        zw: u8,
        zop: i32,
    },
    DrawReplay {
        ez_code: u8,
        zt: u8,
        zw: u8,
        zop: i32,
    },
    DispatchDirect {
        groups: [u32; 3],
    },
    DispatchIndirect {
        max: u32,
        has_count: bool,
        guarded: bool,
    },
    InlineText {
        len: u8,
        buf: [u8; 192],
    },
}

#[derive(Clone, Copy)]
struct FastSlot {
    seq: u32,
    name_len: u8,
    name: [u8; 44],
    entry: FastEntry,
}

impl Default for FastSlot {
    fn default() -> Self {
        Self {
            seq: 0,
            name_len: 0,
            name: [0; 44],
            entry: FastEntry::Empty,
        }
    }
}

impl FastSlot {
    fn set_name(&mut self, s: &str) {
        let bytes = s.as_bytes();
        let n = bytes.len().min(self.name.len());
        self.name[..n].copy_from_slice(&bytes[..n]);
        self.name_len = n as u8;
    }

    fn format(&self) -> String {
        let name = std::str::from_utf8(&self.name[..usize::from(self.name_len)]).unwrap_or("");
        match self.entry {
            FastEntry::Empty => String::new(),
            FastEntry::DrawLinear { count, instances, start, instance, ez_code, zt, zw, zop } => {
                let ez = super::early_z::Verdict::name_from_code(ez_code);
                format!(
                    "{name} Linear {{ count: {count}, instances: {instances}, start: {start}, instance: {instance} }} ez={ez} zt={zt} zw={zw} zop={zop}"
                )
            }
            FastEntry::DrawIndexed { count, instances, start, vertex, instance, ez_code, zt, zw, zop } => {
                let ez = super::early_z::Verdict::name_from_code(ez_code);
                format!(
                    "{name} Indexed {{ count: {count}, instances: {instances}, start: {start}, vertex: {vertex}, instance: {instance} }} ez={ez} zt={zt} zw={zw} zop={zop}"
                )
            }
            FastEntry::DrawIndirect { max, ez_code, zt, zw, zop } => {
                let ez = super::early_z::Verdict::name_from_code(ez_code);
                format!("{name} indirect max={max} ez={ez} zt={zt} zw={zw} zop={zop}")
            }
            FastEntry::DrawReplay { ez_code, zt, zw, zop } => {
                let ez = super::early_z::Verdict::name_from_code(ez_code);
                format!("{name} replay ez={ez} zt={zt} zw={zw} zop={zop}")
            }
            FastEntry::DispatchDirect { groups } => {
                format!("cs={name} direct groups={groups:?}")
            }
            FastEntry::DispatchIndirect { max, has_count, guarded } => {
                format!("cs={name} indirect max={max} count={has_count} guarded={guarded}")
            }
            FastEntry::InlineText { len, buf } => {
                String::from_utf8_lossy(&buf[..usize::from(len)]).into_owned()
            }
        }
    }
}

struct Markers {
    buffer: Buffer,
    labels: Mutex<Vec<String>>,
    fast_shards: Box<[Mutex<Vec<FastSlot>>; SHARDS]>,
    next: AtomicU32,
    /// Per mesh draw: guest args x,y,z + guarded count (16 B a slot), copied before the pass.
    counts: Buffer,
    next_count: AtomicU32,
}

static MARKERS: OnceLock<Option<Markers>> = OnceLock::new();

fn markers(gpu: &std::sync::Arc<Gpu>) -> Option<&'static Markers> {
    MARKERS
        .get_or_init(|| {
            gpu.buffer_marker.as_ref()?;
            let usage = vk::BufferUsageFlags::TRANSFER_DST;
            let buffer = Buffer::with_usage(gpu, 16, Placement::Mapped, usage).ok()?;
            let counts = Buffer::with_usage(gpu, u64::from(RING) * 16, Placement::Mapped, usage).ok()?;
            unsafe {
                std::ptr::write_bytes(buffer.coherent_address()?.as_ptr().cast::<u8>(), 0, 16);
                std::ptr::write_bytes(counts.coherent_address()?.as_ptr().cast::<u8>(), 0xFF, RING as usize * 16);
            }
            let fast_shards = Box::new(std::array::from_fn(|_| {
                Mutex::new(vec![FastSlot::default(); SHARD_LEN])
            }));
            eprintln!("oldwolf draw markers | on ring={RING}");
            Some(Markers {
                buffer,
                labels: Mutex::new(vec![String::new(); RING as usize]),
                fast_shards,
                next: AtomicU32::new(1),
                counts,
                next_count: AtomicU32::new(0),
            })
        })
        .as_ref()
}

/// Copy each guarded mesh draw's guest args (12 B) and guarded count (4 B) into
/// the count ring before the render pass. Returns the ring slot per entry
/// (`None` with markers off). Entries: (args buffer, offset, guard staging, offset).
pub(in crate::direct) unsafe fn capture_counts(
    gpu: &std::sync::Arc<Gpu>,
    d: &ash::Device,
    cmd: vk::CommandBuffer,
    entries: &[(vk::Buffer, u64, vk::Buffer, u64)],
) -> Vec<Option<u32>> {
    let on = gpu.buffer_marker.as_ref().filter(|_| step() == 1);
    let Some(m) = on.and(markers(gpu)) else { return vec![None; entries.len()] };
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let barrier = [vk::MemoryBarrier2::default()
        .src_stage_mask(S::ALL_COMMANDS)
        .src_access_mask(A::MEMORY_WRITE)
        .dst_stage_mask(S::COPY)
        .dst_access_mask(A::TRANSFER_READ)];
    unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier)) };
    entries
        .iter()
        .map(|&(args, args_off, guard, guard_off)| {
            let slot = m.next_count.fetch_add(1, Relaxed) % RING;
            let dst = u64::from(slot) * 16;
            unsafe {
                d.cmd_copy_buffer(cmd, args, m.counts.handle, &[vk::BufferCopy { src_offset: args_off, dst_offset: dst, size: 12 }]);
                d.cmd_copy_buffer(cmd, guard, m.counts.handle, &[vk::BufferCopy { src_offset: guard_off, dst_offset: dst + 12, size: 4 }]);
            }
            Some(slot)
        })
        .collect()
}

/// The copied counts of the slot a label names (`cslot=N`), as text.
fn counts_of(m: &Markers, label: &str) -> String {
    let Some(slot) = label.split("cslot=").nth(1).and_then(|s| s.split_whitespace().next()).and_then(|s| s.parse::<u32>().ok()) else {
        return String::new();
    };
    let Some(base) = m.counts.coherent_address() else { return String::new() };
    let w = unsafe {
        let p = base.as_ptr().cast::<u32>().add(slot as usize * 4);
        [0, 1, 2, 3].map(|i| std::ptr::read_volatile(p.add(i)))
    };
    format!(" guest_args=({},{},{}) guarded_count={}", w[0], w[1], w[2], w[3])
}

/// Write the "finished" marker of a draw when dropped (every exit of `emit`).
pub(in crate::direct) struct End<'a> {
    write: Option<(&'a ash::amd::buffer_marker::Device, vk::CommandBuffer, vk::Buffer, u32)>,
}

impl Drop for End<'_> {
    fn drop(&mut self) {
        if let Some((ext, cmd, buffer, seq)) = self.write {
            unsafe { ext.cmd_write_buffer_marker(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, buffer, 4, seq) };
        }
    }
}

/// Zero-alloc structured marker recording (`OLDWOLF_FAST_DRAW_MARKERS=1`).
pub(in crate::direct) unsafe fn begin_fast<'a>(
    gpu: &'a std::sync::Arc<Gpu>,
    cmd: vk::CommandBuffer,
    name: &str,
    entry: FastEntry,
) -> End<'a> {
    let Some(ext) = gpu.buffer_marker.as_ref() else { return End { write: None } };
    let every = every();
    if every == 0 {
        return End { write: None };
    }
    let _timed = crate::copy_backing::timing::measure(crate::copy_backing::timing::Phase::RecordMarkers);
    let Some(m) = markers(gpu) else { return End { write: None } };
    let seq = m.next.fetch_add(1, Relaxed);
    let idx = (seq % RING) as usize;
    let shard = idx & (SHARDS - 1);
    let pos = idx / SHARDS;
    let mut slot = FastSlot { seq, name_len: 0, name: [0; 44], entry };
    slot.set_name(name);
    m.fast_shards[shard].lock().unwrap_or_else(|e| e.into_inner())[pos] = slot;
    if seq % every != 0 {
        return End { write: None };
    }
    unsafe { ext.cmd_write_buffer_marker(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, m.buffer.handle, 0, seq) };
    End { write: Some((ext, cmd, m.buffer.handle, seq)) }
}

/// Record the "started" marker of one draw; the returned guard records "finished".
pub(in crate::direct) unsafe fn begin<'a>(
    gpu: &'a std::sync::Arc<Gpu>,
    cmd: vk::CommandBuffer,
    label: impl FnOnce() -> String,
) -> End<'a> {
    let Some(ext) = gpu.buffer_marker.as_ref() else { return End { write: None } };
    let every = every();
    if every == 0 {
        return End { write: None };
    }
    let _timed = crate::copy_backing::timing::measure(crate::copy_backing::timing::Phase::RecordMarkers);
    let Some(m) = markers(gpu) else { return End { write: None } };
    let seq = m.next.fetch_add(1, Relaxed);
    if fast_draw_markers() {
        let text = label();
        let bytes = text.as_bytes();
        let len = bytes.len().min(192);
        let mut buf = [0u8; 192];
        buf[..len].copy_from_slice(&bytes[..len]);
        let idx = (seq % RING) as usize;
        let shard = idx & (SHARDS - 1);
        let pos = idx / SHARDS;
        m.fast_shards[shard].lock().unwrap_or_else(|e| e.into_inner())[pos] = FastSlot {
            seq,
            name_len: 0,
            name: [0; 44],
            entry: FastEntry::InlineText { len: len as u8, buf },
        };
    } else {
        m.labels.lock().unwrap_or_else(|e| e.into_inner())[(seq % RING) as usize] = label();
    }
    if seq % every != 0 {
        return End { write: None };
    }
    unsafe { ext.cmd_write_buffer_marker(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, m.buffer.handle, 0, seq) };
    End { write: Some((ext, cmd, m.buffer.handle, seq)) }
}

fn read_label(m: &Markers, seq: u32, recorded: u32) -> String {
    if seq == 0 || recorded.saturating_sub(seq) >= RING {
        return "-".to_owned();
    }
    let idx = (seq % RING) as usize;
    let shard = idx & (SHARDS - 1);
    let pos = idx / SHARDS;
    let fast = m.fast_shards[shard].lock().unwrap_or_else(|e| e.into_inner())[pos];
    if fast.seq == seq {
        return fast.format();
    }
    m.labels.lock().unwrap_or_else(|e| e.into_inner())[idx].clone()
}

/// The sequence number the next marker gets (0 with markers off).
pub(crate) fn next_seq() -> u32 {
    match MARKERS.get() {
        Some(Some(m)) => m.next.load(Relaxed),
        _ => 0,
    }
}

/// Print the markers one batch recorded, `[from, to)`, with each mesh draw's
/// copied guest args and guarded group count: names what a slow batch ran.
pub(crate) fn dump_range(tag: &str, from: u32, to: u32) {
    let Some(Some(m)) = MARKERS.get() else { return };
    if to <= from || to - from > RING {
        return;
    }
    let recorded = m.next.load(Relaxed).saturating_sub(1);
    let total = to - from;
    for (n, seq) in (from..to).enumerate() {
        if n >= 48 {
            eprintln!("oldwolf draw markers | {tag} ... {} more", total - 48);
            break;
        }
        let label = read_label(m, seq, recorded);
        eprintln!("oldwolf draw markers | {tag} seq={seq} [{label}{}]", counts_of(m, &label));
    }
}

/// Print the last finished draw and the draws started after it (call after a fence timeout or device loss).
pub(crate) fn report(tag: &str) {
    let Some(Some(m)) = MARKERS.get() else { return };
    let Some(base) = m.buffer.coherent_address() else { return };
    let (started, finished) = unsafe {
        let p = base.as_ptr().cast::<u32>();
        (std::ptr::read_volatile(p), std::ptr::read_volatile(p.add(1)))
    };
    let recorded = m.next.load(Relaxed).saturating_sub(1);
    let last_finished = read_label(m, finished, recorded);
    eprintln!(
        "oldwolf draw markers | {tag} recorded={recorded} started={started} finished={finished} last_finished=[{}{}]",
        last_finished, counts_of(m, &last_finished)
    );
    if started == finished {
        // Only every `step()`-th draw writes: the one that hangs is among the next ones.
        for seq in finished.saturating_add(1)..=finished.saturating_add(2 * step()).min(recorded) {
            let lbl = read_label(m, seq, recorded);
            eprintln!("oldwolf draw markers | {tag} next seq={seq} [{lbl}{}]", counts_of(m, &lbl));
        }
    }
    if started != 0 && started != finished {
        if started > finished {
            let cap = (started + step() - 1).min(finished.saturating_add(8.max(2 * step())));
            for seq in finished.saturating_add(1)..=cap {
                let lbl = read_label(m, seq, recorded);
                eprintln!("oldwolf draw markers | {tag} unfinished seq={seq} [{lbl}{}]", counts_of(m, &lbl));
            }
            if started > cap {
                let lbl = read_label(m, started, recorded);
                eprintln!("oldwolf draw markers | {tag} unfinished seq={started} [{lbl}{}]", counts_of(m, &lbl));
            }
        } else {
            // Parallel lane recording can submit a lower-seq draw after a higher-seq draw finished.
            let lbl = read_label(m, started, recorded);
            eprintln!("oldwolf draw markers | {tag} unfinished seq={started} [{lbl}{}]", counts_of(m, &lbl));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::direct::bindless::{CANONICAL_VIEWS, create_layout};
    use crate::image::Image;
    use crate::spirv::lower::{BINDING_RECORDS, BINDING_SAMPLED, BINDING_SAMPLERS, BINDING_USAGE};
    use crate::spirv::words::{Module, Type, op};

    fn make_fullscreen_vs() -> Vec<u32> {
        let mut m = Module::new();
        m.capability(1); // Shader
        m.capability(11); // Int64
        let void = m.ty(Type::Void);
        let f32t = m.f32();
        let u32t = m.u32();
        let v4f = m.vec(f32t, 4);
        let fn_ty = m.ty(Type::Function(void));
        let p_in = m.ty(Type::Pointer(1, u32t));
        let vid = m.variable(p_in, 1);
        m.decorate(vid, &[11, 42]); // BuiltIn VertexIndex
        let p_out = m.ty(Type::Pointer(3, v4f));
        let pos = m.variable(p_out, 3);
        m.decorate(pos, &[11, 0]); // BuiltIn Position

        // Push constant block matching bindless layout (32 x u32):
        // push[0] = mode (0=normal, 1=tiny 16x16 corner, 2=huge coords 1e6, 3=tiny w 1e-6)
        // push[1] = uv_scale as f32 bits
        let k32 = m.const_u32(32);
        let arr = m.declare(op::TYPE_ARRAY, &[u32t, k32]);
        m.decorate(arr, &[6, 4]); // ArrayStride 4
        let st = m.declare(op::TYPE_STRUCT, &[arr]);
        m.decorate(st, &[2]); // Block
        m.member_decorate(st, 0, &[35, 0]); // Offset 0
        let p_pc = m.ty(Type::Pointer(9, st));
        let pc = m.variable(p_pc, 9);
        let p_pc_u32 = m.ty(Type::Pointer(9, u32t));

        let mut outs = Vec::new();
        for loc in 1..=12u32 {
            let v = m.variable(p_out, 3);
            m.decorate(v, &[30, loc]); // Location
            if loc == 3 {
                m.decorate(v, &[14]); // Flat
            }
            outs.push(v);
        }

        let func = m.id();
        let lbl = m.id();
        m.emit(op::FUNCTION, &[void, func, 0, fn_ty]);
        m.label(lbl);
        let idx = m.value(op::LOAD, u32t, &[vid]);
        let k0 = m.const_u32(0);
        let k1 = m.const_u32(1);
        let k2 = m.const_u32(2);
        let k3 = m.const_u32(3);
        let mode_ptr = m.value(op::ACCESS_CHAIN, p_pc_u32, &[pc, k0, k0]);
        let mode = m.value(op::LOAD, u32t, &[mode_ptr]);
        let uv_ptr = m.value(op::ACCESS_CHAIN, p_pc_u32, &[pc, k0, k1]);
        let uv_bits = m.value(op::LOAD, u32t, &[uv_ptr]);
        let uv_s = m.value(op::BITCAST, f32t, &[uv_bits]);

        let corner = m.value(op::U_MOD, u32t, &[idx, k3]);
        let bt = m.bool();
        let is1 = m.value(op::I_EQUAL, bt, &[corner, k1]);
        let is2 = m.value(op::I_EQUAL, bt, &[corner, k2]);
        let fn1 = m.const_f32(-1.0);
        let fp3 = m.const_f32(3.0);
        let f0 = m.const_f32(0.0);
        let fp1 = m.const_f32(1.0);
        let f_tiny = m.const_f32(-0.975);
        let f_huge = m.const_f32(1e6);
        let f_smallw = m.const_f32(1e-6);

        let is_tiny = m.value(op::I_EQUAL, bt, &[mode, k1]);
        let is_huge = m.value(op::I_EQUAL, bt, &[mode, k2]);
        let is_smallw = m.value(op::I_EQUAL, bt, &[mode, k3]);
        let hi_xy = m.value(op::SELECT, f32t, &[is_tiny, f_tiny, fp3]);
        let hi_xy = m.value(op::SELECT, f32t, &[is_huge, f_huge, hi_xy]);
        let w = m.value(op::SELECT, f32t, &[is_smallw, f_smallw, fp1]);

        let x = m.value(op::SELECT, f32t, &[is1, hi_xy, fn1]);
        let y = m.value(op::SELECT, f32t, &[is2, hi_xy, fn1]);
        let p = m.value(op::COMPOSITE_CONSTRUCT, v4f, &[x, y, f0, w]);
        m.emit(op::STORE, &[pos, p]);

        let u = m.value(op::F_MUL, f32t, &[x, uv_s]);
        let v = m.value(op::F_MUL, f32t, &[y, uv_s]);
        let attr = m.value(op::COMPOSITE_CONSTRUCT, v4f, &[u, v, fp1, fp1]);
        for &ov in &outs {
            m.emit(op::STORE, &[ov, attr]);
        }
        m.emit(op::RETURN, &[]);
        m.emit(op::FUNCTION_END, &[]);
        let mut iface = vec![vid, pos, pc];
        iface.extend_from_slice(&outs);
        m.entry_point(0, func, "main", &iface);
        m.finish(0, 1)
    }

    /// Inject `OpExecutionMode <entry> EarlyFragmentTests` (opcode 16, mode 9)
    /// into a Fragment SPIR-V module if it has no OpKill/OpDemote/FragDepth/EarlyFragmentTests.
    fn inject_early_fragment_tests(words: &[u32]) -> Option<Vec<u32>> {
        const OP_ENTRY_POINT: u16 = 15;
        const OP_EXECUTION_MODE: u16 = 16;
        const OP_KILL: u16 = 252;
        const OP_DEMOTE: u16 = 238;
        const OP_DECORATE: u16 = 71;
        const EXEC_MODEL_FRAGMENT: u32 = 4;
        const MODE_EARLY_FRAGMENT_TESTS: u32 = 9;
        const MODE_DEPTH_REPLACING: u32 = 12;
        const DEC_BUILT_IN: u32 = 11;
        const BUILTIN_FRAG_DEPTH: u32 = 22;

        if words.len() < 5 || words[0] != 0x0723_0203 {
            return None;
        }
        let mut entry_id = None;
        let mut insert_at = None;
        let mut i = 5;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let op = (words[i] & 0xFFFF) as u16;
            if wc == 0 || i + wc > words.len() {
                return None;
            }
            match op {
                OP_ENTRY_POINT if wc >= 3 && words[i + 1] == EXEC_MODEL_FRAGMENT => {
                    entry_id = Some(words[i + 2]);
                    insert_at = Some(i + wc);
                }
                OP_EXECUTION_MODE if wc >= 3 => {
                    if Some(words[i + 1]) == entry_id {
                        insert_at = Some(i + wc);
                        if words[i + 2] == MODE_EARLY_FRAGMENT_TESTS || words[i + 2] == MODE_DEPTH_REPLACING {
                            return None;
                        }
                    }
                }
                OP_DECORATE if wc >= 4 && words[i + 2] == DEC_BUILT_IN && words[i + 3] == BUILTIN_FRAG_DEPTH => {
                    return None;
                }
                OP_KILL | OP_DEMOTE => return None,
                _ => {}
            }
            i += wc;
        }
        let (entry, at) = (entry_id?, insert_at?);
        let mut out = Vec::with_capacity(words.len() + 3);
        out.extend_from_slice(&words[..at]);
        out.push((3u32 << 16) | u32::from(OP_EXECUTION_MODE));
        out.push(entry);
        out.push(MODE_EARLY_FRAGMENT_TESTS);
        out.extend_from_slice(&words[at..]);
        Some(out)
    }

    #[test]
    #[ignore]
    fn probe_rx580_part_b() {
        let gpu = Gpu::open().expect("open RX 580");
        let d = &gpu.device;
        let (set_layout, layout, views, samplers, _push_bytes) = create_layout(&gpu, CANONICAL_VIEWS).expect("create_layout");

        let w = 1280u32;
        let h = 720u32;
        let mut rts = Vec::new();
        let mut rt_views = Vec::new();
        for _ in 0..6 {
            let img = Image::new(&gpu, 28, vk::ImageType::TYPE_2D, vk::Extent3D { width: w, height: h, depth: 1 }, 1, 1, 1).unwrap();
            let view = unsafe {
                d.create_image_view(&vk::ImageViewCreateInfo::default()
                    .image(img.image).view_type(vk::ImageViewType::TYPE_2D)
                    .format(img.format).subresource_range(img.range(img.aspect)), None).unwrap()
            };
            rts.push(img);
            rt_views.push(view);
        }
        // Depth buffer (D32_SFLOAT, DXGI format 40 = D32_FLOAT)
        let depth_img = Image::new(&gpu, 40, vk::ImageType::TYPE_2D, vk::Extent3D { width: w, height: h, depth: 1 }, 1, 1, 2).unwrap();
        let depth_view = unsafe {
            d.create_image_view(&vk::ImageViewCreateInfo::default()
                .image(depth_img.image).view_type(vk::ImageViewType::TYPE_2D)
                .format(depth_img.format).subresource_range(depth_img.range(depth_img.aspect)), None).unwrap()
        };

        let tex2d = Image::new(&gpu, 28, vk::ImageType::TYPE_2D, vk::Extent3D { width: 4, height: 4, depth: 1 }, 1, 1, 0).unwrap();
        let tex2d_view = unsafe {
            d.create_image_view(&vk::ImageViewCreateInfo::default()
                .image(tex2d.image).view_type(vk::ImageViewType::TYPE_2D)
                .format(tex2d.format).subresource_range(tex2d.range(tex2d.aspect)), None).unwrap()
        };
        let null_data = Buffer::new(&gpu, 64 * 1024, Placement::Mapped).unwrap();
        unsafe { null_data.mapping().unwrap().as_ptr().cast::<u8>().write_bytes(0, 64 * 1024) };
        let rec_bytes = u64::from(views) * 32;
        let rec_buf = Buffer::new(&gpu, rec_bytes, Placement::Mapped).unwrap();
        unsafe {
            let p = rec_buf.mapping().unwrap().as_ptr().cast::<u32>();
            let lo = null_data.address as u32;
            let hi = (null_data.address >> 32) as u32;
            for g in 0..views as usize {
                let at = p.add(g * 8);
                at.write(lo);
                at.add(1).write(hi);
                at.add(2).write(65536);
                at.add(3).write(4);
                at.add(4).write(0);
                at.add(5).write(0);
                at.add(6).write(0);
                at.add(7).write(0);
            }
        }
        let usage_bytes = (u64::from(views.div_ceil(32)) * 4).next_multiple_of(8);
        let usage_buf = Buffer::new(&gpu, usage_bytes, Placement::Local).unwrap();
        let sampler = unsafe { d.create_sampler(&vk::SamplerCreateInfo::default(), None).unwrap() };

        let vs_words = make_fullscreen_vs();
        let spv_19ac = ash::util::read_spv(&mut std::io::Cursor::new(
            std::fs::read(r"C:\dumps\19ac\19acd330dacc8f325d8385f839ef8697\m0.spv").unwrap()
        )).unwrap();
        let spv_19ac_earlyz = inject_early_fragment_tests(&spv_19ac).expect("inject early-z 19ac");
        let spv_19ac_opt = ash::util::read_spv(&mut std::io::Cursor::new(
            std::fs::read(r"C:\dumps\opt\19ac_opt.spv").unwrap()
        )).unwrap();
        let spv_19ac_opt_earlyz = inject_early_fragment_tests(&spv_19ac_opt).expect("inject early-z 19ac_opt");
        let spv_2af1 = ash::util::read_spv(&mut std::io::Cursor::new(
            std::fs::read(r"C:\dumps\2af1\pipe1-25ce9a399c729fbc\m0.spv").unwrap()
        )).unwrap();
        let spv_2af1_earlyz = inject_early_fragment_tests(&spv_2af1).expect("inject early-z 2af1");
        let spv_4b3d = ash::util::read_spv(&mut std::io::Cursor::new(
            std::fs::read(r"C:\dumps\19ac\4b3d2c8f7a15e7a116d03cd21483ad8d\m0.spv").unwrap()
        )).unwrap();
        let spv_4b3d_earlyz = inject_early_fragment_tests(&spv_4b3d).expect("inject early-z 4b3d");
        let spv_9a32_old = ash::util::read_spv(&mut std::io::Cursor::new(
            std::fs::read(r"C:\dumps\9a32\old\m0.spv").unwrap()
        )).unwrap();
        let spv_9a32_new = ash::util::read_spv(&mut std::io::Cursor::new(
            std::fs::read(r"C:\dumps\9a32\new\m0.spv").unwrap()
        )).unwrap();

        unsafe {
            let sizes = [
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 2 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: views },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: views },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLER, descriptor_count: samplers },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::UNIFORM_TEXEL_BUFFER, descriptor_count: views },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_TEXEL_BUFFER, descriptor_count: views },
            ];
            let pool = d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default()
                .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND).max_sets(1).pool_sizes(&sizes), None).unwrap();
            let set = d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool).set_layouts(std::slice::from_ref(&set_layout))).unwrap()[0];

            let rec_info = [vk::DescriptorBufferInfo::default().buffer(rec_buf.handle).range(vk::WHOLE_SIZE)];
            let use_info = [vk::DescriptorBufferInfo::default().buffer(usage_buf.handle).range(usage_bytes)];
            let img_infos = vec![vk::DescriptorImageInfo::default().image_view(tex2d_view).image_layout(vk::ImageLayout::GENERAL); 256];
            let samp_infos = vec![vk::DescriptorImageInfo::default().sampler(sampler); 256];
            d.update_descriptor_sets(&[
                vk::WriteDescriptorSet::default().dst_set(set).dst_binding(BINDING_RECORDS).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&rec_info),
                vk::WriteDescriptorSet::default().dst_set(set).dst_binding(BINDING_USAGE).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&use_info),
                vk::WriteDescriptorSet::default().dst_set(set).dst_binding(BINDING_SAMPLED).dst_array_element(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&img_infos),
                vk::WriteDescriptorSet::default().dst_set(set).dst_binding(BINDING_SAMPLERS).dst_array_element(0).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&samp_infos),
            ], &[]);

            let make_pso = |ps_words: &[u32], depth_test: bool| -> vk::Pipeline {
                let vs_mod = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vs_words), None).unwrap();
                let ps_mod = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(ps_words), None).unwrap();
                let stages = [
                    vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vs_mod).name(c"main"),
                    vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(ps_mod).name(c"main"),
                ];
                let vi = vk::PipelineVertexInputStateCreateInfo::default();
                let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
                let vp = [vk::Viewport { x: 0.0, y: 0.0, width: w as f32, height: h as f32, min_depth: 0.0, max_depth: 1.0 }];
                let sc = [vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } }];
                let vps = vk::PipelineViewportStateCreateInfo::default().viewports(&vp).scissors(&sc);
                let rs = vk::PipelineRasterizationStateCreateInfo::default().polygon_mode(vk::PolygonMode::FILL).cull_mode(vk::CullModeFlags::NONE).line_width(1.0);
                let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
                let ds = vk::PipelineDepthStencilStateCreateInfo::default()
                    .depth_test_enable(depth_test)
                    .depth_write_enable(depth_test)
                    .depth_compare_op(vk::CompareOp::LESS);
                let atts = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA); 6];
                let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&atts);
                let fmts = [rts[0].format; 6];
                let mut rend = vk::PipelineRenderingCreateInfo::default()
                    .color_attachment_formats(&fmts)
                    .depth_attachment_format(depth_img.format);
                let pso = d.create_graphics_pipelines(vk::PipelineCache::null(), &[vk::GraphicsPipelineCreateInfo::default()
                    .stages(&stages).vertex_input_state(&vi).input_assembly_state(&ia)
                    .viewport_state(&vps).rasterization_state(&rs).multisample_state(&ms)
                    .depth_stencil_state(&ds).color_blend_state(&cb).layout(layout).push_next(&mut rend)], None).unwrap()[0];
                d.destroy_shader_module(vs_mod, None);
                d.destroy_shader_module(ps_mod, None);
                pso
            };

            let cpool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None).unwrap();
            let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cpool).command_buffer_count(1)).unwrap()[0];
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
            let qpool = d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(4), None).unwrap();

            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
            tex2d.initialize_zero(cmd);
            for rt in &rts { rt.initialize_zero(cmd); }
            depth_img.initialize_zero(cmd);
            d.cmd_fill_buffer(cmd, usage_buf.handle, 0, usage_bytes, 0);
            d.end_command_buffer(cmd).unwrap();
            let cbi = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&cbi)], fence).unwrap();
            d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();

            let period_ms = f64::from(gpu.timestamp_period) / 1_000_000.0;
            let mask = u64::MAX >> (64 - gpu.timestamp_bits);

            let run_pso = |name: &str, pso: vk::Pipeline, tris: u32, clear_depth: f32| {
                d.reset_command_pool(cpool, vk::CommandPoolResetFlags::empty()).unwrap();
                d.reset_fences(&[fence]).unwrap();
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
                d.cmd_reset_query_pool(cmd, qpool, 0, 4);
                let color_atts: Vec<_> = rt_views.iter().map(|&v| {
                    vk::RenderingAttachmentInfo::default().image_view(v).image_layout(vk::ImageLayout::GENERAL)
                        .load_op(vk::AttachmentLoadOp::DONT_CARE).store_op(vk::AttachmentStoreOp::STORE)
                }).collect();
                let depth_att = vk::RenderingAttachmentInfo::default()
                    .image_view(depth_view).image_layout(vk::ImageLayout::GENERAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: clear_depth, stencil: 0 } });
                d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, qpool, 0);
                d.cmd_begin_rendering(cmd, &vk::RenderingInfo::default()
                    .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } })
                    .layer_count(1).color_attachments(&color_atts).depth_attachment(&depth_att));
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pso);
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, layout, 0, &[set], &[]);
                let mut pc = [0u32; 32];
                pc[1] = 1.0f32.to_bits();
                let pc_bytes: Vec<u8> = pc.iter().flat_map(|x| x.to_le_bytes()).collect();
                d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::ALL, 0, &pc_bytes);
                d.cmd_draw(cmd, tris * 3, 1, 0, 0);
                d.cmd_end_rendering(cmd);
                d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, qpool, 1);
                d.end_command_buffer(cmd).unwrap();
                let cbi = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                let t0 = std::time::Instant::now();
                d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&cbi)], fence).unwrap();
                let res = d.wait_for_fences(&[fence], true, 5_000_000_000);
                let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
                if let Err(e) = res {
                    eprintln!("PROBE_EARLYZ | {name}: WAIT ERR={e:?} wall_ms={wall_ms:.2}");
                    return;
                }
                let mut ts = [0u64; 2];
                d.get_query_pool_results(qpool, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).unwrap();
                let gpu_ms = (ts[1].wrapping_sub(ts[0]) & mask) as f64 * period_ms;
                eprintln!("PROBE_EARLYZ | {name}: tris={tris} gpu_ms={gpu_ms:.3} wall_ms={wall_ms:.3}");
            };

            // Depth clear = 1.0, VS outputs z = 0.0 -> tri 0 PASSES (0.0 < 1.0) and writes 0.0,
            // tris 1..N-1 FAIL (0.0 < 0.0 is false!).
            // Depth clear = 0.0 -> ALL tris FAIL (0.0 < 0.0 is false!) (simulates occluded mesh behind Z-prepass).
            for (tag, words) in [
                ("19ac_raw", spv_19ac.as_slice()),
                ("19ac_earlyz", spv_19ac_earlyz.as_slice()),
                ("19ac_opt", spv_19ac_opt.as_slice()),
                ("19ac_opt_earlyz", spv_19ac_opt_earlyz.as_slice()),
                ("2af1_raw", spv_2af1.as_slice()),
                ("2af1_earlyz", spv_2af1_earlyz.as_slice()),
                ("4b3d_raw", spv_4b3d.as_slice()),
                ("4b3d_earlyz", spv_4b3d_earlyz.as_slice()),
                ("9a32_old", spv_9a32_old.as_slice()),
                ("9a32_new", spv_9a32_new.as_slice()),
            ] {
                let pso = make_pso(words, true);
                run_pso(&format!("{tag}_1tri_pass"), pso, 1, 1.0);
                run_pso(&format!("{tag}_128tri_1pass_127fail"), pso, 128, 1.0);
                run_pso(&format!("{tag}_512tri_all_occluded"), pso, 512, 0.0);
                d.destroy_pipeline(pso, None);
            }

            d.destroy_query_pool(qpool, None);
            d.destroy_fence(fence, None);
            d.destroy_command_pool(cpool, None);
            d.destroy_descriptor_pool(pool, None);
            gpu.buffer_views.forget(d, layout);
            d.destroy_pipeline_layout(layout, None);
            d.destroy_descriptor_set_layout(set_layout, None);
            d.destroy_sampler(sampler, None);
            d.destroy_image_view(tex2d_view, None);
            d.destroy_image_view(depth_view, None);
            for v in rt_views { d.destroy_image_view(v, None); }
        }
    }
}
