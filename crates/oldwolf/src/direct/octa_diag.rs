//! Live diagnostic recorder for octahedral imposter draws and tree batch-cull
//! dispatches (`OLDWOLF_OCTA_DIAG=1` or `<vs1,vs2,...>` + live `OCTA_DIAG`).
//!
//! Default OFF (zero work when `OLDWOLF_OCTA_DIAG` is unset or `0`).
//! Each new nonzero `OCTA_DIAG` value captures on the GPU:
//! - Up to 16 matching Octa draws: exact raw argument words (and count word)
//!   as the card reads them, guarded argument words, addresses, and draw limits.
//! - Up to 8 `CS_Tree_BatchCull` / `CS_Tree_BatchCull_ImposterOnly` dispatches:
//!   root slot addresses/sizes, imposter distance table (`r0+0x320`), imposter
//!   IDs (`r0+0xb20`), batch header words (`r0+0xac0`), and pre/post output
//!   counters (`r1+0x020`, `r1+0x080`, `r0+0x1720`).
//! - From `OCTA_DIAG=100` on, also every input buffer of the first two of those
//!   dispatches, for an offline run of the program: `octa-snap-<ask>-<n>.txt`
//!   and `.bin` next to the live file. Needs up to 200 MB of memory each.

use std::sync::{Arc, Mutex, OnceLock};

use ash::vk;

use crate::{
    gpu::Gpu,
    memory::{Buffer, Placement},
};

use super::{
    descriptors::{Look, Slot},
    indirect,
    mesh::{MeshLaunch, PreparedMesh},
};

const MAX_DRAWS_PER_ASK: u32 = 16;
const MAX_CULLS_PER_ASK: u32 = 8;
const SENTINEL: u32 = 0x55AA_55AA;
/// `OCTA_DIAG` values from here on write snapshots.
const SNAP_FROM: i64 = 100;
const SNAPS_PER_ASK: u32 = 2;
/// No single buffer of a snapshot is longer.
const SNAP_MAX: u64 = 256 << 20;

const DEFAULT_OCTA_VS: &[&str] = &[
    "b3ba0ef9ee352720", // VS_OctaWind
    "4e35b816f2f91d68", // VS_OctaVsplitWind
    "ec6e4c363cf9ef2b", // VS_OctaWindOrtho
    "5d627391703fcb4c", // VS_OctaVsplitWindOrtho
    "c89489afd89ee7f0", // MS_VS_OctaSLODWind
    "63083c777948927a", // MS_VS_OctaSLODWindFire
];

const TREE_CULL_CS: &[&str] = &[
    "55679a0547649d0b", // CS_Tree_BatchCull
    "89d08e561897d4e5", // CS_Tree_BatchCull_ImposterOnly
];

/// `OCTA_DIAG` from here on takes the program below in place of the tree culls.
const HIZ_FROM: i64 = 1000;
/// CS_InitDepthPyramidWithCpuOcclusion3x3: root table 4 has the constants and
/// the image of the title's CPU occluders, table 5 the size and the depth.
const HIZ_CS: &[&str] = &["03447d6560cfe6c3"];

fn diag_keys() -> &'static [String] {
    static KEYS: OnceLock<Vec<String>> = OnceLock::new();
    KEYS.get_or_init(|| {
        let Some(raw) = std::env::var_os("OLDWOLF_OCTA_DIAG") else {
            return Vec::new();
        };
        let s = raw.to_string_lossy();
        let trimmed = s.trim();
        if trimmed.is_empty() || trimmed == "0" {
            return Vec::new();
        }
        let keys: Vec<String> = if trimmed == "1" {
            DEFAULT_OCTA_VS.iter().map(|k| (*k).to_owned()).collect()
        } else {
            trimmed
                .split(|c: char| c == ',' || c == ';' || c.is_whitespace())
                .filter_map(|tok| {
                    let t = tok.trim();
                    let t = t.strip_prefix("vs=").or_else(|| t.strip_prefix("VS=")).unwrap_or(t);
                    if t.len() >= 16 && t.as_bytes()[..16].iter().all(u8::is_ascii_hexdigit) {
                        Some(t[..16].to_ascii_lowercase())
                    } else {
                        None
                    }
                })
                .collect()
        };
        if !keys.is_empty() {
            eprintln!("oldwolf octa diag | enabled vs={keys:?}");
        }
        keys
    })
}

pub(super) fn enabled() -> bool {
    !diag_keys().is_empty()
}

pub(super) fn active() -> bool {
    enabled() && crate::live::int(crate::live::Id::OctaDiag) != 0
}

fn vs_key_of(name: &str) -> &str {
    name.split("vs=")
        .nth(1)
        .and_then(|s| s.get(..16))
        .unwrap_or("none")
}

fn draw_needed() -> bool {
    let asked = crate::live::int(crate::live::Id::OctaDiag);
    if asked == 0 {
        return false;
    }
    let g = gate().lock().unwrap_or_else(|e| e.into_inner());
    g.asked != asked || g.draws < MAX_DRAWS_PER_ASK
}

fn cull_needed() -> bool {
    let asked = crate::live::int(crate::live::Id::OctaDiag);
    if asked == 0 {
        return false;
    }
    let g = gate().lock().unwrap_or_else(|e| e.into_inner());
    g.asked != asked || g.culls < MAX_CULLS_PER_ASK
}

pub(super) fn match_vs(name: &str) -> Option<&'static str> {
    if !enabled() || !draw_needed() {
        return None;
    }
    let vs = vs_key_of(name);
    diag_keys().iter().find(|k| k.as_str() == vs).map(String::as_str)
}

pub(super) fn cull_active(program_name: &str) -> bool {
    if !enabled() || !cull_needed() {
        return false;
    }
    let Some(h) = program_name.get(..16) else {
        return false;
    };
    let wanted = if crate::live::int(crate::live::Id::OctaDiag) >= HIZ_FROM { HIZ_CS } else { TREE_CULL_CS };
    wanted.iter().any(|&k| k.eq_ignore_ascii_case(h))
}

struct Gate {
    asked: i64,
    draws: u32,
    culls: u32,
}

fn gate() -> &'static Mutex<Gate> {
    static GATE: OnceLock<Mutex<Gate>> = OnceLock::new();
    GATE.get_or_init(|| Mutex::new(Gate { asked: 0, draws: 0, culls: 0 }))
}

fn claim_draw() -> Option<(i64, u32)> {
    let asked = crate::live::int(crate::live::Id::OctaDiag);
    if asked == 0 {
        return None;
    }
    let mut g = gate().lock().unwrap_or_else(|e| e.into_inner());
    if g.asked != asked {
        *g = Gate { asked, draws: 0, culls: 0 };
    }
    if g.draws >= MAX_DRAWS_PER_ASK {
        return None;
    }
    let idx = g.draws;
    g.draws += 1;
    Some((asked, idx))
}

fn claim_cull() -> Option<(i64, u32)> {
    let asked = crate::live::int(crate::live::Id::OctaDiag);
    if asked == 0 {
        return None;
    }
    let mut g = gate().lock().unwrap_or_else(|e| e.into_inner());
    if g.asked != asked {
        *g = Gate { asked, draws: 0, culls: 0 };
    }
    if g.culls >= MAX_CULLS_PER_ASK {
        return None;
    }
    let idx = g.culls;
    g.culls += 1;
    Some((asked, idx))
}

#[cfg(windows)]
fn read_guest_words<const N: usize>(va: u64) -> Option<[u32; N]> {
    if va == 0 {
        return None;
    }
    crate::guest::core_memory::hot::own::settle(va, std::mem::size_of::<[u32; N]>() as u64);
    let mut out = [0u32; N];
    let mut got = 0usize;
    let ok = unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            va as *const std::ffi::c_void,
            out.as_mut_ptr().cast::<std::ffi::c_void>(),
            std::mem::size_of::<[u32; N]>(),
            &mut got,
        )
    };
    (ok != 0 && got == std::mem::size_of::<[u32; N]>()).then_some(out)
}

#[cfg(not(windows))]
fn read_guest_words<const N: usize>(_va: u64) -> Option<[u32; N]> {
    None
}

enum Pending {
    Draw {
        ask: i64,
        seq: u32,
        frame: u64,
        vs: String,
        kind: &'static str,
        max: u32,
        stride: u32,
        args_off: u64,
        args_va: Option<u64>,
        args_dev: u64,
        cnt_va: Option<u64>,
        has_cnt: bool,
        limits: [u32; 2],
        idx_info: String,
        vtx_cnt: usize,
        rec_raw: Option<[u32; 5]>,
        host: Buffer,
        _keeps: Vec<Arc<Buffer>>,
    },
    Cull {
        ask: i64,
        seq: u32,
        frame: u64,
        cs: String,
        groups: String,
        push: Vec<u32>,
        ac0_off: u64,
        slots: CullSlotsMeta,
        snap: Option<(Buffer, String)>,
        host: Buffer,
        _keeps: Vec<Arc<Buffer>>,
    },
}

fn pending_queue() -> &'static Mutex<Vec<Pending>> {
    static Q: OnceLock<Mutex<Vec<Pending>>> = OnceLock::new();
    Q.get_or_init(|| Mutex::new(Vec::new()))
}

unsafe fn emit_barrier(d: &ash::Device, cmd: vk::CommandBuffer, src_stage: vk::PipelineStageFlags2, src_access: vk::AccessFlags2, dst_stage: vk::PipelineStageFlags2, dst_access: vk::AccessFlags2) {
    let mb = [vk::MemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)];
    unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb)) };
}

unsafe fn emit_sentinel(d: &ash::Device, cmd: vk::CommandBuffer, host: &Buffer, off: u64) {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    unsafe {
        emit_barrier(d, cmd, S::COPY, A::TRANSFER_WRITE, S::ALL_TRANSFER, A::TRANSFER_WRITE);
        d.cmd_fill_buffer(cmd, host.handle, off, 4, SENTINEL);
        emit_barrier(d, cmd, S::ALL_TRANSFER, A::TRANSFER_WRITE, S::HOST, A::HOST_READ);
    }
}

#[allow(clippy::too_many_arguments)]
fn copy_buf_slice(
    d: &ash::Device,
    cmd: vk::CommandBuffer,
    src: &Arc<Buffer>,
    src_off: u64,
    dst: vk::Buffer,
    dst_off: u64,
    want: u64,
    keeps: &mut Vec<Arc<Buffer>>,
) {
    if src_off >= src.size {
        return;
    }
    let len = want.min(src.size - src_off) & !3u64;
    if len == 0 {
        return;
    }
    unsafe {
        d.cmd_copy_buffer(
            cmd,
            src.handle,
            dst,
            &[vk::BufferCopy { src_offset: src_off, dst_offset: dst_off, size: len }],
        );
    }
    keeps.push(src.clone());
}

/// Record GPU-time readback of raw + guarded arguments for an indirect non-mesh
/// Octa draw (`VS_OctaWind`, `VS_OctaVsplitWind`, `*Ortho`).
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn record_draw_indirect(
    gpu: &Arc<Gpu>,
    d: &ash::Device,
    cmd: vk::CommandBuffer,
    frame: u64,
    shader_name: &str,
    batch: &indirect::Batch,
    inputs: &indirect::Inputs,
    staging: &Arc<Buffer>,
    staging_off: u64,
    limits: [u32; 2],
    idx_info: String,
    vtx_cnt: usize,
) {
    let Some(vs) = match_vs(shader_name) else {
        return;
    };
    let Some((ask, seq)) = claim_draw() else {
        return;
    };
    let Ok(host) = Buffer::new(gpu, 64, Placement::Mapped) else {
        return;
    };
    let Some(base) = host.coherent_address() else {
        return;
    };
    unsafe { std::ptr::write_bytes(base.as_ptr().cast::<u8>(), 0xFF, 64) };

    use crate::signature::IndirectKind;
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let mut keeps = Vec::with_capacity(3);
    let raw_bytes = batch.bytes().min(20);
    unsafe {
        emit_barrier(
            d,
            cmd,
            S::COMPUTE_SHADER,
            crate::gpu::SHADER_WRITES,
            S::COPY,
            A::TRANSFER_READ,
        );
        copy_buf_slice(
            d,
            cmd,
            &inputs.arguments.backing,
            inputs.arguments.offset,
            host.handle,
            0,
            raw_bytes,
            &mut keeps,
        );
        if let Some(cnt) = &inputs.count {
            copy_buf_slice(d, cmd, &cnt.backing, cnt.offset, host.handle, 20, 4, &mut keeps);
        }
        copy_buf_slice(d, cmd, staging, staging_off, host.handle, 24, 20, &mut keeps);
        emit_sentinel(d, cmd, &host, 60);
    }

    let args_va = batch.arguments.guest_address().map(|a| a.wrapping_add(batch.offset));
    let cnt_va = batch.count.as_ref().and_then(|(r, off)| r.guest_address().map(|a| a.wrapping_add(*off)));
    let rec_raw = args_va.and_then(read_guest_words::<5>);
    let kind = match batch.kind {
        IndirectKind::Draw => "Draw",
        IndirectKind::DrawIndexed => "DrawIndexed",
        IndirectKind::Dispatch => "Dispatch",
        IndirectKind::Mesh => "Mesh",
    };

    pending_queue().lock().unwrap_or_else(|e| e.into_inner()).push(Pending::Draw {
        ask,
        seq,
        frame,
        vs: vs.to_owned(),
        kind,
        max: batch.max,
        stride: batch.stride,
        args_off: batch.offset,
        args_va,
        args_dev: inputs.arguments.backing.address + inputs.arguments.offset,
        cnt_va,
        has_cnt: inputs.count.is_some(),
        limits,
        idx_info,
        vtx_cnt,
        rec_raw,
        host,
        _keeps: keeps,
    });
}

/// Record GPU-time readback of raw + guarded group counts for an indirect mesh
/// Octa draw (`MS_VS_OctaSLODWind`, `MS_VS_OctaSLODWindFire`).
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn record_mesh_indirect(
    gpu: &Arc<Gpu>,
    d: &ash::Device,
    cmd: vk::CommandBuffer,
    frame: u64,
    shader_name: &str,
    launch: Option<&MeshLaunch>,
    prep: Option<&PreparedMesh<'_>>,
    guard_staging: Option<&Arc<Buffer>>,
) {
    let Some(vs) = match_vs(shader_name) else {
        return;
    };
    let Some((ask, seq)) = claim_draw() else {
        return;
    };
    let Ok(host) = Buffer::new(gpu, 64, Placement::Mapped) else {
        return;
    };
    let Some(base) = host.coherent_address() else {
        return;
    };
    unsafe { std::ptr::write_bytes(base.as_ptr().cast::<u8>(), 0xFF, 64) };

    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let mut keeps = Vec::with_capacity(2);
    let (args_off, args_va, kind, max, stride) = match launch {
        Some(MeshLaunch::Indirect { arguments, offset }) => (
            *offset,
            arguments.guest_address().map(|a| a.wrapping_add(*offset)),
            "MeshIndirect",
            1,
            16,
        ),
        Some(MeshLaunch::Batched { batch, index }) => {
            let off = batch.offset + u64::from(*index) * u64::from(batch.stride);
            (
                off,
                batch.arguments.guest_address().map(|a| a.wrapping_add(off)),
                "MeshBatched",
                batch.max,
                batch.stride,
            )
        }
        Some(MeshLaunch::Direct { groups }) => (0, None, "MeshDirect", *groups, 0),
        None => (0, None, "MeshNone", 0, 0),
    };
    let mut args_dev = 0u64;
    let mut limit_cap = 0u32;
    unsafe {
        emit_barrier(
            d,
            cmd,
            S::COMPUTE_SHADER,
            crate::gpu::SHADER_WRITES,
            S::COPY,
            A::TRANSFER_READ,
        );
        if let Some(p) = prep {
            limit_cap = p.max_groups;
            if let Some((raw_buf, raw_off, guard_off)) = p.octa_args() {
                args_dev = raw_buf.address + raw_off;
                copy_buf_slice(d, cmd, raw_buf, raw_off, host.handle, 0, 16, &mut keeps);
                if let (Some(gs), Some(goff)) = (guard_staging, guard_off) {
                    copy_buf_slice(d, cmd, gs, goff, host.handle, 24, 16, &mut keeps);
                }
            }
        }
        emit_sentinel(d, cmd, &host, 60);
    }
    let rec_raw = args_va.and_then(read_guest_words::<5>);

    pending_queue().lock().unwrap_or_else(|e| e.into_inner()).push(Pending::Draw {
        ask,
        seq,
        frame,
        vs: vs.to_owned(),
        kind,
        max,
        stride,
        args_off,
        args_va,
        args_dev,
        cnt_va: None,
        has_cnt: false,
        limits: [limit_cap, 0],
        idx_info: "mesh".to_owned(),
        vtx_cnt: 0,
        rec_raw,
        host,
        _keeps: keeps,
    });
}

#[derive(Clone)]
struct SlotSnap {
    va: u64,
    dev: u64,
    size: u64,
    stride: u32,
    buf: Option<(Arc<Buffer>, u64)>,
    cpu4: Option<[u32; 4]>,
}

impl SlotSnap {
    fn capture(views: &Look<'_>, base: Option<u64>, byte_off: u64) -> Self {
        let Some(b) = base else {
            return Self::empty();
        };
        let at = b.wrapping_add(byte_off);
        match views.slot(at) {
            Some(Slot::Buffer(desc)) => {
                let va = desc.guest_address().unwrap_or(0);
                let size = desc.byte_len();
                let stride = desc.element_stride();
                let (buf, dev) = match desc.record_source() {
                    Ok((b, off, ..)) => {
                        let dev = b.address.wrapping_add(off);
                        (Some((b, off)), dev)
                    }
                    Err(_) => (None, 0),
                };
                Self { va, dev, size, stride, buf, cpu4: None }
            }
            Some(Slot::Plain { address, size, stride }) => Self {
                va: address,
                dev: address,
                size: u64::from(size),
                stride,
                buf: None,
                cpu4: read_guest_words::<4>(address),
            },
            Some(Slot::Constant { address, size }) => Self {
                va: address,
                dev: address,
                size: u64::from(size),
                stride: 16,
                buf: None,
                cpu4: read_guest_words::<4>(address),
            },
            _ => Self::empty(),
        }
    }

    fn empty() -> Self {
        Self { va: 0, dev: 0, size: 0, stride: 0, buf: None, cpu4: None }
    }

    fn meta(&self) -> SlotMeta {
        SlotMeta { va: self.va, dev: self.dev, size: self.size, stride: self.stride, cpu4: self.cpu4 }
    }
}

#[derive(Clone, Copy)]
struct SlotMeta {
    va: u64,
    dev: u64,
    size: u64,
    stride: u32,
    cpu4: Option<[u32; 4]>,
}

struct CullSlotsMeta {
    r0_1720: SlotMeta,
    r0_ac0: SlotMeta,
    r0_320: SlotMeta,
    r0_b20: SlotMeta,
    r0_120: SlotMeta,
    r0_200: SlotMeta,
    r1_000: SlotMeta,
    r1_020: SlotMeta,
    r1_060: SlotMeta,
    r1_080: SlotMeta,
    r1_0a0: SlotMeta,
}

pub(super) struct CullCapture {
    /// Name, table slot and memory.
    snap: Vec<(String, u32, SlotSnap)>,
    cs: String,
    groups: String,
    push: Vec<u32>,
    r0_1720: SlotSnap,
    r0_ac0: SlotSnap,
    r0_320: SlotSnap,
    r0_b20: SlotSnap,
    r0_120: SlotSnap,
    r0_200: SlotSnap,
    r1_000: SlotSnap,
    r1_020: SlotSnap,
    r1_060: SlotSnap,
    r1_080: SlotSnap,
    r1_0a0: SlotSnap,
}

pub(super) struct CullActive {
    snap: Option<(Buffer, String)>,
    ask: i64,
    seq: u32,
    frame: u64,
    ac0_off: u64,
    host: Buffer,
    keeps: Vec<Arc<Buffer>>,
}

#[allow(clippy::too_many_arguments)]
fn copy_slot(
    d: &ash::Device,
    cmd: vk::CommandBuffer,
    slot: &SlotSnap,
    rel_off: u64,
    dst: vk::Buffer,
    dst_off: u64,
    want: u64,
    keeps: &mut Vec<Arc<Buffer>>,
) {
    let Some((buf, base_off)) = &slot.buf else {
        return;
    };
    if rel_off >= slot.size {
        return;
    }
    let max_len = slot.size - rel_off;
    let Some(buf_off) = base_off.checked_add(rel_off) else {
        return;
    };
    if buf_off >= buf.size {
        return;
    }
    let len = want.min(max_len).min(buf.size - buf_off) & !3u64;
    if len == 0 {
        return;
    }
    unsafe {
        d.cmd_copy_buffer(
            cmd,
            buf.handle,
            dst,
            &[vk::BufferCopy { src_offset: buf_off, dst_offset: dst_off, size: len }],
        );
    }
    keeps.push(buf.clone());
}

impl CullCapture {
    pub(super) fn capture(
        program_name: &str,
        ranges: &[(u32, usize, u64)],
        views: &Look<'_>,
        push: &[u32],
        groups: String,
    ) -> Option<Box<Self>> {
        if !cull_active(program_name) {
            return None;
        }
        // In CS_Tree_BatchCull / CS_Tree_BatchCull_ImposterOnly SPIR-V:
        // push[1] is the per-batch table (0x000, 0x020, 0x060, 0x080, 0x0a0)
        // push[2] is the global tree/instance table (0x120, 0x200, 0x320, 0xac0, 0xb20, 0x1720).
        let t1 = ranges.iter().find(|r| r.0 == 1).map(|r| r.2);
        let t2 = ranges.iter().find(|r| r.0 == 2).map(|r| r.2);
        let asked = crate::live::int(crate::live::Id::OctaDiag);
        let snap = if asked >= HIZ_FROM {
            let mut out = Vec::new();
            for table in [4u32, 5] {
                let (base, first) = (ranges.iter().find(|r| r.0 == table).map(|r| r.2), push.get(table as usize).copied().unwrap_or(0));
                for slot in 0..2u32 {
                    out.push((format!("T{table}@{}", slot * 32), first + slot, SlotSnap::capture(views, base, u64::from(slot) * 32)));
                }
            }
            out
        } else if asked >= SNAP_FROM {
            snap_inputs(views, push, t1, t2)
        } else {
            Vec::new()
        };
        Some(Box::new(Self {
            snap,
            cs: program_name.chars().take(16).collect(),
            groups,
            push: push.to_vec(),
            r0_1720: SlotSnap::capture(views, t2, 0x1720),
            r0_ac0: SlotSnap::capture(views, t2, 0x0ac0),
            r0_320: SlotSnap::capture(views, t2, 0x0320),
            r0_b20: SlotSnap::capture(views, t2, 0x0b20),
            r0_120: SlotSnap::capture(views, t2, 0x0120),
            r0_200: SlotSnap::capture(views, t2, 0x0200),
            r1_000: SlotSnap::capture(views, t1, 0x0000),
            r1_020: SlotSnap::capture(views, t1, 0x0020),
            r1_060: SlotSnap::capture(views, t1, 0x0060),
            r1_080: SlotSnap::capture(views, t1, 0x0080),
            r1_0a0: SlotSnap::capture(views, t1, 0x00a0),
        }))
    }

    pub(super) unsafe fn record_pre(
        &self,
        gpu: &Arc<Gpu>,
        d: &ash::Device,
        cmd: vk::CommandBuffer,
        frame: u64,
        table: &dyn Fn(u32) -> Option<[u32; 4]>,
    ) -> Option<CullActive> {
        let (ask, seq) = claim_cull()?;
        let host = Buffer::new(gpu, 512, Placement::Mapped).ok()?;
        let base = host.coherent_address()?;
        unsafe { std::ptr::write_bytes(base.as_ptr().cast::<u8>(), 0xFF, 512) };

        let hdr0 = read_guest_words::<1>(self.r1_000.va).map(|w| u64::from(w[0]));
        let ac0_off = hdr0
            .filter(|&h| h.saturating_add(96) <= self.r0_ac0.size)
            .map_or(0, |h| h + 32);

        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        let mut keeps = Vec::with_capacity(12);
        unsafe {
            emit_barrier(d, cmd, S::COMPUTE_SHADER, crate::gpu::SHADER_WRITES, S::COPY, A::TRANSFER_READ);
            copy_slot(d, cmd, &self.r1_000, 0, host.handle, 0, 16, &mut keeps);
            copy_slot(d, cmd, &self.r0_320, 0, host.handle, 16, 152, &mut keeps);
            copy_slot(d, cmd, &self.r0_b20, 0, host.handle, 168, 32, &mut keeps);
            copy_slot(d, cmd, &self.r0_120, 0, host.handle, 200, 16, &mut keeps);
            copy_slot(d, cmd, &self.r0_200, 0, host.handle, 216, 16, &mut keeps);
            copy_slot(d, cmd, &self.r1_0a0, 0, host.handle, 232, 16, &mut keeps);
            copy_slot(d, cmd, &self.r1_020, 0, host.handle, 248, 16, &mut keeps);
            copy_slot(d, cmd, &self.r1_080, 0, host.handle, 264, 16, &mut keeps);
            copy_slot(d, cmd, &self.r0_ac0, ac0_off, host.handle, 280, 64, &mut keeps);
            emit_barrier(d, cmd, S::COPY, A::TRANSFER_READ, S::COMPUTE_SHADER, A::SHADER_STORAGE_WRITE);
        }
        let snap = if ask >= SNAP_FROM && seq < SNAPS_PER_ASK {
            unsafe { self.record_snap(gpu, d, cmd, frame, table, &mut keeps) }
        } else {
            None
        };
        Some(CullActive { snap, ask, seq, frame, ac0_off, host, keeps })
    }

    /// Copies the inputs one behind the other; the text says where each is.
    unsafe fn record_snap(
        &self,
        gpu: &Arc<Gpu>,
        d: &ash::Device,
        cmd: vk::CommandBuffer,
        frame: u64,
        table: &dyn Fn(u32) -> Option<[u32; 4]>,
        keeps: &mut Vec<Arc<Buffer>>,
    ) -> Option<(Buffer, String)> {
        use std::fmt::Write;
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        let room = |s: &SlotSnap| if s.buf.is_some() { s.size.min(SNAP_MAX).next_multiple_of(16) } else { 0 };
        let total: u64 = self.snap.iter().map(|(.., s)| room(s)).sum();
        let host = Buffer::new(gpu, total.max(16), Placement::Mapped).ok()?;
        let mut text = format!("cs={} groups={} frame={frame} push={:?}\n", self.cs, self.groups, self.push);
        let mut at = 0;
        unsafe { emit_barrier(d, cmd, S::ALL_COMMANDS, A::MEMORY_WRITE, S::COPY, A::TRANSFER_READ | A::TRANSFER_WRITE) };
        for (name, slot, s) in &self.snap {
            let record = table(*slot);
            let len = room(s);
            let _ = writeln!(text, "{name} slot={slot} record={record:x?} va={:#x} dev={:#x} size={} stride={} at={at} len={len} cpu={}",
                s.va, s.dev, s.size, s.stride,
                if s.buf.is_none() && s.va != 0 {
                    read_guest_words::<512>(s.va)
                        .map(|w| w.to_vec())
                        .or_else(|| read_guest_words::<128>(s.va).map(|w| w.to_vec()))
                        .or_else(|| read_guest_words::<4>(s.va).map(|w| w.to_vec()))
                        .map_or_else(|| "-".to_owned(), |w| w.iter().map(|x| format!("{x:x}")).collect::<Vec<_>>().join(","))
                } else {
                    "-".to_owned()
                });
            if len > 0 {
                copy_slot(d, cmd, s, 0, host.handle, at, len, keeps);
                at += len;
            }
        }
        unsafe { emit_barrier(d, cmd, S::COPY, A::TRANSFER_READ | A::TRANSFER_WRITE, S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE) };
        Some((host, text))
    }

    pub(super) unsafe fn record_post(
        &self,
        d: &ash::Device,
        cmd: vk::CommandBuffer,
        mut act: CullActive,
    ) {
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        unsafe {
            emit_barrier(d, cmd, S::COMPUTE_SHADER, crate::gpu::SHADER_WRITES, S::COPY, A::TRANSFER_READ);
            copy_slot(d, cmd, &self.r1_020, 0, act.host.handle, 344, 16, &mut act.keeps);
            copy_slot(d, cmd, &self.r1_080, 0, act.host.handle, 360, 16, &mut act.keeps);
            copy_slot(d, cmd, &self.r0_1720, 0, act.host.handle, 376, 80, &mut act.keeps);
            copy_slot(d, cmd, &self.r1_060, 0, act.host.handle, 456, 32, &mut act.keeps);
            emit_sentinel(d, cmd, &act.host, 508);
        }
        pending_queue().lock().unwrap_or_else(|e| e.into_inner()).push(Pending::Cull {
            ask: act.ask,
            seq: act.seq,
            frame: act.frame,
            cs: self.cs.clone(),
            groups: self.groups.clone(),
            push: self.push.clone(),
            ac0_off: act.ac0_off,
            slots: CullSlotsMeta {
                r0_1720: self.r0_1720.meta(),
                r0_ac0: self.r0_ac0.meta(),
                r0_320: self.r0_320.meta(),
                r0_b20: self.r0_b20.meta(),
                r0_120: self.r0_120.meta(),
                r0_200: self.r0_200.meta(),
                r1_000: self.r1_000.meta(),
                r1_020: self.r1_020.meta(),
                r1_060: self.r1_060.meta(),
                r1_080: self.r1_080.meta(),
                r1_0a0: self.r1_0a0.meta(),
            },
            snap: act.snap,
            host: act.host,
            _keeps: act.keeps,
        });
    }
}

/// All tables the two programs read: by root table 1, by table 2, and the heap
/// entries that hold the instances of the batches of this dispatch.
fn snap_inputs(views: &Look<'_>, push: &[u32], t1: Option<u64>, t2: Option<u64>) -> Vec<(String, u32, SlotSnap)> {
    let (Some(a1), Some(a2), Some(&g1), Some(&g2)) = (t1, t2, push.get(1), push.get(2)) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for slot in 0..8u32 {
        out.push((format!("T1@{}", slot * 32), g1 + slot, SlotSnap::capture(views, Some(a1), u64::from(slot) * 32)));
    }
    for byte in [288u32, 512, 800, 2752, 2848, 5920] {
        out.push((format!("T2@{byte}"), g2 + byte / 32, SlotSnap::capture(views, Some(a2), u64::from(byte))));
    }
    let table = |name: &str| out.iter().find(|(n, ..)| n == name).map(|(.., s)| (s.va, s.size));
    let (Some((heads, heads_len)), Some((data, data_len))) = (table("T1@0"), table("T2@2752")) else {
        return out;
    };
    let mut seen = std::collections::BTreeSet::new();
    for i in 0..(heads_len / 4).min(256) {
        let Some([head]) = read_guest_words::<1>(heads + i * 4) else { break };
        let head = u64::from(head);
        if head + 64 > data_len {
            continue;
        }
        if let Some([entry]) = read_guest_words::<1>(data + head + 40)
            && entry != 0
            && seen.len() < 48
        {
            seen.insert(entry);
        }
    }
    let base = push.get(3).copied().unwrap_or(0);
    for entry in seen {
        let g = base.wrapping_add(entry);
        // Both by way of the slot the program reads, and what the title has there.
        let at = a2.wrapping_sub(u64::from(g2.wrapping_sub(g)) * 32);
        let mut s = SlotSnap::capture(views, Some(at), 0);
        s.size = s.size.min(16 << 20);
        out.push((format!("heap:{entry}"), g, s));
    }
    out
}

fn write_snap(ask: i64, seq: u32, buffer: Buffer, text: String) {
    std::thread::spawn(move || {
        let stem = format!("octa-snap-{ask}-{seq}");
        let folder = crate::live::live_file_path().and_then(|p| p.parent().map(std::path::Path::to_path_buf)).unwrap_or_default();
        let bytes = buffer.mapping().map(|p| unsafe { std::slice::from_raw_parts(p.as_ptr().cast::<u8>().cast_const(), buffer.size as usize) });
        let done = std::fs::write(folder.join(format!("{stem}.txt")), text)
            .and_then(|()| std::fs::write(folder.join(format!("{stem}.bin")), bytes.unwrap_or_default()));
        eprintln!("oldwolf octa snap | {stem} {} bytes {done:?}", buffer.size);
    });
}

fn fmt_f32_pair(w0: u32, w1: u32) -> String {
    format!("[{:.3},{:.3}]", f32::from_bits(w0), f32::from_bits(w1))
}

fn fmt_f32x4_u32(w: &[u32]) -> String {
    format!(
        "[{:.3},{:.3},{:.3},{:.3}]",
        f32::from_bits(w[0]),
        f32::from_bits(w[1]),
        f32::from_bits(w[2]),
        f32::from_bits(w[3]),
    )
}

/// Print completed GPU readbacks. Called from `indirect_guard::flush_logs`.
pub(super) fn flush() {
    if !enabled() {
        return;
    }
    let mut q = pending_queue().lock().unwrap_or_else(|e| e.into_inner());
    q.retain_mut(|item| match item {
        Pending::Draw {
            ask, seq, frame, vs, kind, max, stride, args_off, args_va, args_dev,
            cnt_va, has_cnt, limits, idx_info, vtx_cnt, rec_raw, host, ..
        } => {
            let Some(base) = host.coherent_address() else { return false };
            let ptr = base.as_ptr().cast::<u32>();
            let done = unsafe { std::ptr::read_volatile(ptr.add(15)) };
            if done != SENTINEL {
                return true;
            }
            let w = unsafe { std::slice::from_raw_parts(ptr, 16) };
            let raw = [w[0], w[1], w[2], w[3], w[4]];
            let cnt = if *has_cnt { Some(w[5]) } else { None };
            let grd = [w[6], w[7], w[8], w[9], w[10]];
            eprintln!(
                "oldwolf octa draw | ask={ask} #{seq} frame={frame} vs={vs} kind={kind} max={max} stride={stride} off={args_off:#x} va={args_va:#x?} dev={args_dev:#x} cnt_va={cnt_va:#x?} cnt={cnt:?} limits={limits:?} idx=({idx_info}) vtx={vtx_cnt} rec={rec_raw:?} gpu_raw={raw:?} gpu_grd={grd:?}"
            );
            false
        }
        Pending::Cull {
            ask, seq, frame, cs, groups, push, ac0_off, slots, snap, host, ..
        } => {
            let Some(base) = host.coherent_address() else { return false };
            let ptr = base.as_ptr().cast::<u32>();
            let done = unsafe { std::ptr::read_volatile(ptr.add(127)) };
            if done != SENTINEL {
                return true;
            }
            let w = unsafe { std::slice::from_raw_parts(ptr, 128) };
            eprintln!(
                "oldwolf octa cull | ask={ask} #{seq} frame={frame} cs={cs} groups={groups} push={push:x?} r0_1720=(va={:#x} dev={:#x} sz={:#x}) r0_ac0=(va={:#x} sz={:#x}) r0_320=(va={:#x} sz={:#x} st={}) r0_b20=(va={:#x} sz={:#x}) r0_120=(va={:#x} sz={:#x}) r0_200=(va={:#x} sz={:#x}) r1_000=(va={:#x} sz={:#x}) r1_020=(va={:#x} sz={:#x}) r1_060=(va={:#x} sz={:#x}) r1_080=(va={:#x} sz={:#x}) r1_0a0=(va={:#x} sz={:#x})",
                slots.r0_1720.va, slots.r0_1720.dev, slots.r0_1720.size,
                slots.r0_ac0.va, slots.r0_ac0.size,
                slots.r0_320.va, slots.r0_320.size, slots.r0_320.stride,
                slots.r0_b20.va, slots.r0_b20.size,
                slots.r0_120.va, slots.r0_120.size,
                slots.r0_200.va, slots.r0_200.size,
                slots.r1_000.va, slots.r1_000.size,
                slots.r1_020.va, slots.r1_020.size,
                slots.r1_060.va, slots.r1_060.size,
                slots.r1_080.va, slots.r1_080.size,
                slots.r1_0a0.va, slots.r1_0a0.size,
            );
            if let Some((buffer, text)) = snap.take() {
                write_snap(*ask, *seq, buffer, text);
            }
            let c120 = slots.r0_120.cpu4.map(|a| fmt_f32x4_u32(&a)).unwrap_or_else(|| fmt_f32x4_u32(&w[50..54]));
            let c200 = slots.r0_200.cpu4.map(|a| fmt_f32x4_u32(&a)).unwrap_or_else(|| fmt_f32x4_u32(&w[54..58]));
            let c0a0 = slots.r1_0a0.cpu4.map(|a| fmt_f32x4_u32(&a)).unwrap_or_else(|| fmt_f32x4_u32(&w[58..62]));
            eprintln!(
                "oldwolf octa cull data | ask={ask} #{seq} cs={cs} hdr0..3={:?} tbl320[0]=(f52/56={} u68={}) tbl320[1]=(f52/56={} u68={}) b20={:x?} c120={c120} c200={c200} r1_0a0={c0a0} r1_020=(pre={:?} post={:?}) r1_080=(pre={:x?} post={:x?}) r1_060={:?} ac0@{ac0_off:#x}={:x?} out1720_0={:?} out1720_1={:?} out1720_2={:?} out1720_3={:?}",
                &w[0..4],
                fmt_f32_pair(w[17], w[18]), w[21],
                fmt_f32_pair(w[36], w[37]), w[40],
                &w[42..50],
                &w[62..66], &w[86..90],
                &w[66..70], &w[90..94],
                &w[114..122],
                &w[70..86],
                &w[94..99], &w[99..104], &w[104..109], &w[109..114],
            );
            false
        }
    });
}
