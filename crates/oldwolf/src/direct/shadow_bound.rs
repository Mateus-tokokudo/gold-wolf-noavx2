//! Safety-belt SPIR-V loop bounds for per-frame light-list compute shaders.
//!
//! These switches are OFF by default and are safety belts, not root-cause fixes:
//! - `OLDWOLF_WATER_LIGHT_BOUND=1`: bounds `6f225b641c5b0708`
//!   (`water_shading:CS_TransmissionVolumetrics_Tiled_LocalLights`) light word
//!   loop (`min>>5 .. max>>5`) using the real Vulkan `VkBufferView` size
//!   (`OpImageQuerySize`) of the bitmask buffer (`push[4]+22`) and the shader's
//!   13-word cluster stride (`1` summary + `12` bitmask words, `w <= 11`).
//!
//! When a bound clamps an out-of-range value on the GPU, the shader increments
//! a small host-mapped counter buffer whose 64-bit device address is published
//! in the `BINDING_RECORDS` read-guard page (`end - 64`). CPU dispatch code
//! polls those counters with volatile reads (zero drains) and logs triggers.

use std::sync::{
    Arc, Mutex, OnceLock, Weak,
    atomic::{AtomicU32, AtomicU64, Ordering},
};

use anyhow::{Context, Result};

use crate::{
    gpu::Gpu,
    memory::{Buffer, Placement},
};

/// Byte offset from the end of `BINDING_RECORDS` (inside the 4 KiB read-guard
/// page) where the 64-bit BDA of the 32-byte host-mapped trigger-counter buffer
/// is published. `end - 8` is the zero read-guard, `end - 16` is title-memory
/// directory, `end - 24` is title-memory faults.
pub(crate) const BOUND_LOG_FROM_END: u64 = 64;

const WATER_HASH: &str = "6f225b641c5b0708";
const COUNTER_BYTES: u64 = 32;

/// Counter layout inside the 32-byte host-mapped buffer:
/// - `[0]`: shadow `7b2c3c1d` `hi > 11` clamp hits
/// - `[1]`: shadow `7b2c3c1d` max raw `hi`
/// - `[2]`: water `6f225b64` `max>>5` clamp hits
/// - `[3]`: water `6f225b64` max raw `max>>5`
const IDX_WATER_HITS: usize = 2;
const IDX_WATER_MAX: usize = 3;

pub(crate) fn water_light_bound_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("OLDWOLF_WATER_LIGHT_BOUND").is_some_and(|v| v == "1");
        if on {
            eprintln!(
                "oldwolf water light_bound | enabled=1 target={WATER_HASH} files=*.wbound.owc (safety belt)"
            );
        }
        on
    })
}

pub(crate) fn any_enabled() -> bool {
    water_light_bound_enabled()
}

pub(crate) fn water_light_bound_for(hash: &str) -> bool {
    water_light_bound_enabled()
        && hash.len() >= WATER_HASH.len()
        && hash[..WATER_HASH.len()].eq_ignore_ascii_case(WATER_HASH)
}

static COUNTER_BUF: OnceLock<Mutex<Option<Weak<Buffer>>>> = OnceLock::new();
static LAST_WATER_HITS: AtomicU32 = AtomicU32::new(0);
static WATER_LOG_COUNT: AtomicU64 = AtomicU64::new(0);

fn counter_slot() -> &'static Mutex<Option<Weak<Buffer>>> {
    COUNTER_BUF.get_or_init(|| Mutex::new(None))
}

/// Allocate the 32-byte host-mapped trigger-counter buffer and publish its
/// 64-bit BDA into the `records` read-guard page at `end - BOUND_LOG_FROM_END`.
pub(super) fn publish_log_buffer(gpu: &Arc<Gpu>, records: &Buffer) -> Result<Option<Arc<Buffer>>> {
    if !any_enabled() {
        return Ok(None);
    }
    let guard = super::bindless::read_guard_bytes();
    if guard < BOUND_LOG_FROM_END || records.size < BOUND_LOG_FROM_END {
        return Ok(None);
    }
    let buf = Arc::new(Buffer::new(gpu, COUNTER_BYTES, Placement::Mapped).context("shadow bound log buffer")?);
    let ptr = buf.mapping().context("shadow bound log buffer unmapped")?.as_ptr().cast::<u8>();
    unsafe { ptr.write_bytes(0, COUNTER_BYTES as usize) };
    let mapped = records.mapping().context("bindless records unmapped")?.as_ptr().cast::<u8>();
    unsafe {
        let end = mapped.add(records.size as usize);
        end.sub(BOUND_LOG_FROM_END as usize)
            .cast::<u64>()
            .write_unaligned(buf.address.to_le());
    }
    *counter_slot().lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::downgrade(&buf));
    Ok(Some(buf))
}

/// Poll the host-mapped water bound counter without draining the GPU.
pub(super) fn poll_water_triggers(frame: u64) {
    if !water_light_bound_enabled() {
        return;
    }
    let Some(buf) = counter_slot()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(Weak::upgrade)
    else {
        return;
    };
    let Some(ptr) = buf.mapping() else { return };
    let words = ptr.as_ptr().cast::<u32>();
    // SAFETY: `buf` is a 32-byte mapped buffer; indices 2 and 3 are in bounds.
    let hits = unsafe { std::ptr::read_volatile(words.add(IDX_WATER_HITS)) };
    let prev = LAST_WATER_HITS.load(Ordering::Relaxed);
    if hits == prev {
        return;
    }
    if LAST_WATER_HITS
        .compare_exchange(prev, hits, Ordering::Relaxed, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    let max_word = unsafe { std::ptr::read_volatile(words.add(IDX_WATER_MAX)) };
    let delta = hits.wrapping_sub(prev);
    let n = WATER_LOG_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 32 || (n.is_power_of_two() && n <= (1 << 20)) {
        eprintln!(
            "oldwolf water light_bound | triggered log={n} frame={frame} hits={hits} delta={delta} max_word={max_word} ({max_word:#x}) (safety belt clamped max>>5 to bitmask buffer size)"
        );
    }
}

// ---------------------------------------------------------------------------
// SPIR-V binary rewriter
// ---------------------------------------------------------------------------

const SPIRV_MAGIC: u32 = 0x0723_0203;
const OP_EXT_INST_IMPORT: u16 = 11;
const OP_EXT_INST: u16 = 12;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_POINTER: u16 = 32;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_QUERY_SIZE: u16 = 104;
const OP_CONVERT_U_TO_PTR: u16 = 120;
const OP_BITCAST: u16 = 124;
const OP_I_ADD: u16 = 128;
const OP_I_SUB: u16 = 130;
const OP_LOGICAL_OR: u16 = 166;
const OP_LOGICAL_AND: u16 = 167;
const OP_LOGICAL_NOT: u16 = 168;
const OP_SELECT: u16 = 169;
const OP_I_EQUAL: u16 = 170;
const OP_I_NOT_EQUAL: u16 = 171;
const OP_U_GREATER_THAN: u16 = 172;
const OP_U_LESS_THAN_EQUAL: u16 = 178;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_ATOMIC_U_MAX: u16 = 239;
const OP_PHI: u16 = 245;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_ARRAY_LENGTH: u16 = 68;

const CAP_IMAGE_QUERY: u32 = 50;
const DIM_BUFFER: u32 = 5;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const SC_STORAGE_BUFFER: u32 = 12;
const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;
const GLSL_UMIN: u32 = 38;

fn inst_header(op: u16, len: usize) -> u32 {
    ((len as u32) << 16) | u32::from(op)
}

fn parse_insts(words: &[u32]) -> Result<Vec<Vec<u32>>, String> {
    if words.len() < 5 || words[0] != SPIRV_MAGIC {
        return Err("invalid SPIR-V header".to_owned());
    }
    let mut insts = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        if wc == 0 || i + wc > words.len() {
            return Err(format!("truncated SPIR-V instruction at word {i}"));
        }
        insts.push(words[i..i + wc].to_vec());
        i += wc;
    }
    Ok(insts)
}

fn decode_str(words: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        for b in w.to_le_bytes() {
            if b == 0 {
                return String::from_utf8_lossy(&bytes).into_owned();
            }
            bytes.push(b);
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Replace SSA ID uses of `from` with `to` inside `inst`, leaving result IDs,
/// result types, and literal operands untouched.
fn replace_id_uses(inst: &mut [u32], from: u32, to: u32) {
    let op = (inst[0] & 0xFFFF) as u16;
    let (start, end) = match op {
        OP_STORE => (1, 3.min(inst.len())),
        OP_BRANCH_CONDITIONAL => (1, 2.min(inst.len())),
        OP_LOAD => (3, 4.min(inst.len())),
        OP_COMPOSITE_EXTRACT => (3, 4.min(inst.len())),
        OP_ARRAY_LENGTH => (3, 4.min(inst.len())),
        OP_EXT_INST => (5, inst.len()),
        OP_PHI => {
            let mut k = 3;
            while k + 1 < inst.len() {
                if inst[k] == from {
                    inst[k] = to;
                }
                k += 2;
            }
            return;
        }
        OP_CONSTANT
        | OP_CAPABILITY
        | OP_EXT_INST_IMPORT
        | OP_DECORATE
        | OP_TYPE_BOOL
        | OP_TYPE_INT
        | OP_TYPE_VECTOR
        | OP_TYPE_IMAGE
        | OP_TYPE_POINTER
        | OP_LABEL
        | OP_BRANCH
        | OP_SELECTION_MERGE
        | OP_LOOP_MERGE
        | OP_FUNCTION
        | OP_VARIABLE => return,
        _ => {
            // Standard value-producing instruction: [hdr, result_ty, result_id, operands...]
            if inst.len() <= 3 {
                return;
            }
            (3, inst.len())
        }
    };
    for w in &mut inst[start..end] {
        if *w == from {
            *w = to;
        }
    }
}

/// Bound the light-word loop (`min>>5 .. max>>5`) of `6f225b641c5b0708`
/// (`water_shading:CS_TransmissionVolumetrics_Tiled_LocalLights`) using the real
/// bitmask buffer size (`OpImageQuerySize`) and the shader's 13-word cluster
/// stride (`1` summary + `12` words -> `w <= 11`), logging any out-of-range
/// trigger via the read-guard counter BDA.
pub(crate) fn bound_water_light_loop(words: &mut Vec<u32>) -> Result<(), String> {
    let mut insts = parse_insts(words)?;
    let mut bound = words[3];
    let mut alloc = || {
        let id = bound;
        bound += 1;
        id
    };

    // Pass 1: collect types, constants, capabilities, GLSL ext inst, records var.
    let mut has_image_query = false;
    let mut glsl_ext = 0u32;
    let mut bool_ty = 0u32;
    let mut u32_ty = 0u32;
    let mut u64_ty = 0u32;
    let mut v2u32_ty = 0u32;
    let mut ptr_sb_u32 = 0u32;
    let mut ptr_psb_u32 = 0u32;
    let mut buf_img_tys: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut binding_of: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut set_of: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut u32_consts: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut u64_consts: std::collections::HashMap<u64, u32> = std::collections::HashMap::new();
    let mut records_var = 0u32;

    for inst in &insts {
        let op = (inst[0] & 0xFFFF) as u16;
        match op {
            OP_CAPABILITY if inst.len() >= 2 && inst[1] == CAP_IMAGE_QUERY => {
                has_image_query = true;
            }
            OP_EXT_INST_IMPORT if inst.len() >= 3 && decode_str(&inst[2..]) == "GLSL.std.450" => {
                glsl_ext = inst[1];
            }
            OP_TYPE_BOOL if inst.len() >= 2 => bool_ty = inst[1],
            OP_TYPE_INT if inst.len() >= 4 && inst[2] == 32 && inst[3] == 0 => u32_ty = inst[1],
            OP_TYPE_INT if inst.len() >= 4 && inst[2] == 64 && inst[3] == 0 => u64_ty = inst[1],
            OP_TYPE_VECTOR if inst.len() >= 4 && inst[2] == u32_ty && inst[3] == 2 => {
                v2u32_ty = inst[1];
            }
            OP_TYPE_IMAGE if inst.len() >= 4 && inst[3] == DIM_BUFFER => {
                buf_img_tys.insert(inst[1]);
            }
            OP_TYPE_POINTER if inst.len() >= 4 => {
                if inst[2] == SC_STORAGE_BUFFER && inst[3] == u32_ty {
                    ptr_sb_u32 = inst[1];
                } else if inst[2] == SC_PHYSICAL_STORAGE_BUFFER && inst[3] == u32_ty {
                    ptr_psb_u32 = inst[1];
                }
            }
            OP_DECORATE if inst.len() >= 4 => {
                if inst[2] == DEC_BINDING {
                    binding_of.insert(inst[1], inst[3]);
                } else if inst[2] == DEC_DESCRIPTOR_SET {
                    set_of.insert(inst[1], inst[3]);
                }
            }
            OP_CONSTANT if inst.len() == 4 && inst[1] == u32_ty => {
                u32_consts.entry(inst[3]).or_insert(inst[2]);
            }
            OP_CONSTANT if inst.len() == 5 && inst[1] == u64_ty => {
                let v = u64::from(inst[3]) | (u64::from(inst[4]) << 32);
                u64_consts.entry(v).or_insert(inst[2]);
            }
            OP_VARIABLE if inst.len() >= 4 && inst[3] == SC_STORAGE_BUFFER => {
                let id = inst[2];
                if binding_of.get(&id).copied() == Some(0)
                    && set_of.get(&id).copied().unwrap_or(0) == 0
                {
                    records_var = id;
                }
            }
            _ => {}
        }
    }

    if glsl_ext == 0 || bool_ty == 0 || u32_ty == 0 || u64_ty == 0 || v2u32_ty == 0 || records_var == 0 {
        return Err("missing required SPIR-V base types/records in water shader".to_owned());
    }

    // Pass 2: locate the light-word loop setup:
    //   %min_word = OpShiftRightLogical %u32 %min %sh1
    //   ...
    //   %max_word = OpShiftRightLogical %u32 %max %sh2
    //   %cmp_id   = OpULessThanEqual %bool %min_word %max_word
    //   ... (same block) ...
    //   %buf_img  = OpLoad %buf_img_ty %ptr
    //   %fetch    = OpImageFetch _ %buf_img %tile_base
    //   %ext      = OpCompositeExtract _ %fetch 0
    //   %summary  = OpBitcast %u32 %ext
    //   %sum_nz   = OpINotEqual %bool %zero %summary
    // plus a loop latch `OpIEqual %bool _ _ %max_word`.
    struct Match {
        block_label: u32,
        insert_after: usize,
        min_word: u32,
        max_word: u32,
        cmp_id: u32,
        buf_img: u32,
        tile_base: u32,
        summary_nz: u32,
    }
    let mut found: Option<Match> = None;
    let mut cur_label = 0u32;
    for i in 0..insts.len() {
        let op = (insts[i][0] & 0xFFFF) as u16;
        if op == OP_LABEL {
            cur_label = insts[i][1];
            continue;
        }
        if op != OP_U_LESS_THAN_EQUAL || insts[i].len() != 5 || insts[i][1] != bool_ty {
            continue;
        }
        let cmp_id = insts[i][2];
        let min_word = insts[i][3];
        let max_word = insts[i][4];
        // Verify both operands came from OpShiftRightLogical in the nearby prefix.
        let prev_is_shr = |id: u32| {
            insts[i.saturating_sub(12)..i]
                .iter()
                .any(|p| (p[0] & 0xFFFF) as u16 == OP_SHIFT_RIGHT_LOGICAL && p.len() == 5 && p[2] == id)
        };
        if !prev_is_shr(min_word) || !prev_is_shr(max_word) {
            continue;
        }
        // Verify a loop latch checks `OpIEqual _ _ _ max_word` later in the module.
        let has_latch = insts[i + 1..].iter().any(|p| {
            (p[0] & 0xFFFF) as u16 == OP_I_EQUAL
                && p.len() == 5
                && (p[3] == max_word || p[4] == max_word)
        });
        if !has_latch {
            continue;
        }
        // Within the same block (next 20 insts), locate the buffer OpLoad + OpImageFetch + OpINotEqual.
        let mut buf_img = 0u32;
        let mut tile_base = 0u32;
        let mut summary_nz = 0u32;
        let mut insert_after = 0usize;
        for j in (i + 1)..(i + 24).min(insts.len()) {
            let jop = (insts[j][0] & 0xFFFF) as u16;
            if matches!(jop, OP_LABEL | OP_BRANCH | OP_BRANCH_CONDITIONAL | OP_SELECTION_MERGE | OP_LOOP_MERGE) {
                break;
            }
            if jop == OP_LOAD && insts[j].len() >= 4 && buf_img_tys.contains(&insts[j][1]) {
                buf_img = insts[j][2];
            } else if jop == OP_IMAGE_FETCH && buf_img != 0 && insts[j].len() >= 5 && insts[j][3] == buf_img {
                tile_base = insts[j][4];
            } else if jop == OP_I_NOT_EQUAL && tile_base != 0 && insts[j].len() == 5 && insts[j][1] == bool_ty {
                summary_nz = insts[j][2];
                insert_after = j;
                break;
            }
        }
        if buf_img != 0 && tile_base != 0 && summary_nz != 0 {
            if found.is_some() {
                return Err("ambiguous water light-word loop matches".to_owned());
            }
            found = Some(Match {
                block_label: cur_label,
                insert_after,
                min_word,
                max_word,
                cmp_id,
                buf_img,
                tile_base,
                summary_nz,
            });
        }
    }

    let m = found.ok_or_else(|| "water light-word loop pattern not found".to_owned())?;

    // Collect any new types/constants we need before OpFunction.
    let mut new_globals: Vec<Vec<u32>> = Vec::new();
    if ptr_sb_u32 == 0 {
        ptr_sb_u32 = alloc();
        new_globals.push(vec![inst_header(OP_TYPE_POINTER, 4), ptr_sb_u32, SC_STORAGE_BUFFER, u32_ty]);
    }
    if ptr_psb_u32 == 0 {
        ptr_psb_u32 = alloc();
        new_globals.push(vec![
            inst_header(OP_TYPE_POINTER, 4),
            ptr_psb_u32,
            SC_PHYSICAL_STORAGE_BUFFER,
            u32_ty,
        ]);
    }
    let mut get_u32 = |v: u32| -> u32 {
        if let Some(&id) = u32_consts.get(&v) {
            return id;
        }
        let id = alloc();
        u32_consts.insert(v, id);
        new_globals.push(vec![inst_header(OP_CONSTANT, 4), u32_ty, id, v]);
        id
    };
    let c_u32_0 = get_u32(0);
    let c_u32_1 = get_u32(1);
    let c_u32_11 = get_u32(11);
    let c_u32_15 = get_u32((BOUND_LOG_FROM_END / 4) as u32 - 1);
    let c_u32_16 = get_u32((BOUND_LOG_FROM_END / 4) as u32);
    drop(get_u32);
    let mut get_u64 = |v: u64| -> u32 {
        if let Some(&id) = u64_consts.get(&v) {
            return id;
        }
        let id = alloc();
        u64_consts.insert(v, id);
        new_globals.push(vec![
            inst_header(OP_CONSTANT, 5),
            u64_ty,
            id,
            v as u32,
            (v >> 32) as u32,
        ]);
        id
    };
    let c_u64_0 = get_u64(0);
    let c_u64_hits_off = get_u64((IDX_WATER_HITS * 4) as u64);
    let c_u64_max_off = get_u64((IDX_WATER_MAX * 4) as u64);
    drop(get_u64);

    // Build injected bound + slow-path trigger counter sequence.
    let buf_size = alloc();
    let first_word = alloc();
    let in_range = alloc();
    let avail = alloc();
    let avail_m1 = alloc();
    let stride_cap = alloc();
    let max_w_bound = alloc();
    let max_w_clamped = alloc();
    let cmp_clamped = alloc();
    let cmp_final = alloc();
    let exceeded = alloc();
    let not_in_range = alloc();
    let oob_or_over = alloc();
    let would_enter = alloc();
    let triggered = alloc();

    let lbl_log = alloc();
    let lbl_atom = alloc();
    let lbl_log_done = alloc();
    let lbl_merge = alloc();

    let rec_len = alloc();
    let idx_lo = alloc();
    let idx_hi = alloc();
    let ptr_lo = alloc();
    let ptr_hi = alloc();
    let w_lo = alloc();
    let w_hi = alloc();
    let pair = alloc();
    let bda = alloc();
    let has_bda = alloc();
    let bda_hits = alloc();
    let ptr_hits = alloc();
    let prev_hits = alloc();
    let bda_max = alloc();
    let ptr_max = alloc();
    let prev_max = alloc();

    let injected: Vec<Vec<u32>> = vec![
        // Real element count of the bitmask VkBufferView.
        vec![inst_header(OP_IMAGE_QUERY_SIZE, 4), u32_ty, buf_size, m.buf_img],
        // first_word = tile_base + 1; valid iff buf_size > first_word.
        vec![inst_header(OP_I_ADD, 5), u32_ty, first_word, m.tile_base, c_u32_1],
        vec![inst_header(OP_U_GREATER_THAN, 5), bool_ty, in_range, buf_size, first_word],
        vec![inst_header(OP_I_SUB, 5), u32_ty, avail, buf_size, first_word],
        vec![inst_header(OP_I_SUB, 5), u32_ty, avail_m1, avail, c_u32_1],
        // Cluster stride is 13 words (1 summary + 12 bitmask words -> max index 11).
        vec![inst_header(OP_EXT_INST, 7), u32_ty, stride_cap, glsl_ext, GLSL_UMIN, avail_m1, c_u32_11],
        vec![inst_header(OP_SELECT, 6), u32_ty, max_w_bound, in_range, stride_cap, c_u32_0],
        vec![inst_header(OP_EXT_INST, 7), u32_ty, max_w_clamped, glsl_ext, GLSL_UMIN, m.max_word, max_w_bound],
        vec![inst_header(OP_U_LESS_THAN_EQUAL, 5), bool_ty, cmp_clamped, m.min_word, max_w_clamped],
        vec![inst_header(OP_LOGICAL_AND, 5), bool_ty, cmp_final, in_range, cmp_clamped],
        // Count only when the original shader would actually enter the word loop
        // and the bound clamped an out-of-range max>>5 or out-of-range tile_base.
        vec![inst_header(OP_U_GREATER_THAN, 5), bool_ty, exceeded, m.max_word, max_w_bound],
        vec![inst_header(OP_LOGICAL_NOT, 4), bool_ty, not_in_range, in_range],
        vec![inst_header(OP_LOGICAL_OR, 5), bool_ty, oob_or_over, not_in_range, exceeded],
        vec![inst_header(OP_LOGICAL_AND, 5), bool_ty, would_enter, m.cmp_id, m.summary_nz],
        vec![inst_header(OP_LOGICAL_AND, 5), bool_ty, triggered, would_enter, oob_or_over],
        vec![inst_header(OP_SELECTION_MERGE, 3), lbl_merge, 0],
        vec![inst_header(OP_BRANCH_CONDITIONAL, 4), triggered, lbl_log, lbl_merge],
        vec![inst_header(OP_LABEL, 2), lbl_log],
        vec![inst_header(OP_ARRAY_LENGTH, 5), u32_ty, rec_len, records_var, 0],
        vec![inst_header(OP_I_SUB, 5), u32_ty, idx_lo, rec_len, c_u32_16],
        vec![inst_header(OP_I_SUB, 5), u32_ty, idx_hi, rec_len, c_u32_15],
        vec![inst_header(OP_ACCESS_CHAIN, 6), ptr_sb_u32, ptr_lo, records_var, c_u32_0, idx_lo],
        vec![inst_header(OP_ACCESS_CHAIN, 6), ptr_sb_u32, ptr_hi, records_var, c_u32_0, idx_hi],
        vec![inst_header(OP_LOAD, 4), u32_ty, w_lo, ptr_lo],
        vec![inst_header(OP_LOAD, 4), u32_ty, w_hi, ptr_hi],
        vec![inst_header(OP_COMPOSITE_CONSTRUCT, 5), v2u32_ty, pair, w_lo, w_hi],
        vec![inst_header(OP_BITCAST, 4), u64_ty, bda, pair],
        vec![inst_header(OP_I_NOT_EQUAL, 5), bool_ty, has_bda, bda, c_u64_0],
        vec![inst_header(OP_SELECTION_MERGE, 3), lbl_log_done, 0],
        vec![inst_header(OP_BRANCH_CONDITIONAL, 4), has_bda, lbl_atom, lbl_log_done],
        vec![inst_header(OP_LABEL, 2), lbl_atom],
        vec![inst_header(OP_I_ADD, 5), u64_ty, bda_hits, bda, c_u64_hits_off],
        vec![inst_header(OP_CONVERT_U_TO_PTR, 4), ptr_psb_u32, ptr_hits, bda_hits],
        vec![inst_header(OP_ATOMIC_I_ADD, 7), u32_ty, prev_hits, ptr_hits, c_u32_1, c_u32_0, c_u32_1],
        vec![inst_header(OP_I_ADD, 5), u64_ty, bda_max, bda, c_u64_max_off],
        vec![inst_header(OP_CONVERT_U_TO_PTR, 4), ptr_psb_u32, ptr_max, bda_max],
        vec![inst_header(OP_ATOMIC_U_MAX, 7), u32_ty, prev_max, ptr_max, c_u32_1, c_u32_0, m.max_word],
        vec![inst_header(OP_BRANCH, 2), lbl_log_done],
        vec![inst_header(OP_LABEL, 2), lbl_log_done],
        vec![inst_header(OP_BRANCH, 2), lbl_merge],
        vec![inst_header(OP_LABEL, 2), lbl_merge],
    ];

    // Rewrite downstream uses of `cmp_id` -> `cmp_final` and `max_word` -> `max_w_clamped`,
    // and fix up any OpPhi referencing `m.block_label` as predecessor.
    for inst in &mut insts[m.insert_after + 1..] {
        replace_id_uses(inst, m.cmp_id, cmp_final);
        replace_id_uses(inst, m.max_word, max_w_clamped);
    }
    for inst in &mut insts {
        if (inst[0] & 0xFFFF) as u16 == OP_PHI {
            let mut k = 4;
            while k < inst.len() {
                if inst[k] == m.block_label {
                    inst[k] = lbl_merge;
                }
                k += 2;
            }
        }
    }

    // Splice instructions in reverse order so earlier indices stay valid.
    let splice_pos = m.insert_after + 1;
    insts.splice(splice_pos..splice_pos, injected);

    if !new_globals.is_empty() {
        let fn_pos = insts
            .iter()
            .position(|inst| (inst[0] & 0xFFFF) as u16 == OP_FUNCTION)
            .ok_or_else(|| "no OpFunction in water shader".to_owned())?;
        insts.splice(fn_pos..fn_pos, new_globals);
    }

    if !has_image_query {
        let cap_pos = insts
            .iter()
            .rposition(|inst| (inst[0] & 0xFFFF) as u16 == OP_CAPABILITY)
            .map_or(0, |p| p + 1);
        insts.insert(cap_pos, vec![inst_header(OP_CAPABILITY, 2), CAP_IMAGE_QUERY]);
    }

    // Rebuild module words.
    let mut out = Vec::with_capacity(words.len() + 256);
    out.extend_from_slice(&words[..5]);
    out[3] = bound;
    for inst in insts {
        out.extend_from_slice(&inst);
    }
    *words = out;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn water_light_bound_defaults_off_and_matches_target_hash() {
        assert!(!water_light_bound_enabled(), "default must be OFF");
        assert_eq!(WATER_HASH, "6f225b641c5b0708");
        assert!(BOUND_LOG_FROM_END > 24 && BOUND_LOG_FROM_END.is_multiple_of(8));
    }

    #[test]
    fn water_light_bound_transforms_real_v2_and_passes_spirv_val() {
        let src_path = std::path::Path::new(
            r"C:\gold-wolf\core2-target\shader-v2x\native\6f225b641c5b0708aaa45a73bfe2d4be.v2-ee13a35b.owc",
        );
        if !src_path.is_file() {
            return;
        }
        let mut prepared = crate::direct::bindless::Prepared::load_cached_file(src_path)
            .expect("cached file")
            .expect("valid metadata");
        let mut words = prepared.load_words().expect("load words");
        let before_len = words.len();
        bound_water_light_loop(&mut words).expect("bound_water_light_loop");
        assert!(words.len() > before_len, "expected bound instructions injected");
        assert!(words.len() - before_len < 300, "unexpectedly large injection: {}", words.len() - before_len);

        // Validate transformed SPIR-V with spirv-val --target-env vulkan1.3.
        let tmp_dir = std::env::temp_dir().join("oldwolf-shadow-bound-test");
        let _ = std::fs::create_dir_all(&tmp_dir);
        let spv_path = tmp_dir.join("6f225b64.wbound.spv");
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&spv_path, &bytes).expect("write spv");
        let out = std::process::Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3"])
            .arg(&spv_path)
            .output()
            .expect("run spirv-val");
        assert!(
            out.status.success(),
            "spirv-val failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );

        // Optionally emit prebuilt .wbound.owc overlay when OLDWOLF_EMIT_BOUND_OVERLAY is set.
        if let Some(out_dir) = std::env::var_os("OLDWOLF_EMIT_BOUND_OVERLAY") {
            let out_dir = std::path::PathBuf::from(out_dir);
            std::fs::create_dir_all(&out_dir).expect("create overlay dir");
            prepared.replace_words(words);
            let owc_words = prepared.encode_for_overlay();
            let owc_bytes: Vec<u8> = owc_words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let dst = out_dir.join("6f225b641c5b0708aaa45a73bfe2d4be.v2-ee13a35b.wbound.owc");
            std::fs::write(&dst, &owc_bytes).expect("write wbound owc");
            let reload = crate::direct::bindless::Prepared::load_cached_file(&dst)
                .expect("reload overlay")
                .expect("valid reloaded metadata");
            let reloaded_words = reload.load_words().expect("reload words");
            assert_eq!(reloaded_words.first().copied(), Some(SPIRV_MAGIC));
        }
    }
}
