//! Bit-exact SPIR-V optimizations for tiled lighting pixel shaders (`vs=25ebc92075b62822`).
//!
//! Operates directly on SPIR-V words inside `direct/` (never touching `spirv/`,
//! preserving `.owc` translation stamps). All transformations are mathematically
//! bit-exact and verified offline with `spirv-val`:
//!
//! 1. **Unreachable 32-bit bitmask inner-loop `1024`-guard elimination**:
//!    Removes the synthetic `cnt >= 1024` hang-safety guard on inner light loops
//!    ONLY when statically proven that the loop pops one set bit per iteration
//!    from a 32-bit unsigned mask (`FindILsb` + `Xor(mask, 1 << (lsb & 31))`)
//!    and exits when `mask == bit` (equivalently `next_mask == 0`). For every
//!    possible 32-bit unsigned value (including `0`, which takes 2 turns), this
//!    loop terminates in at most 32 iterations (`32 < 1024`), so the `1024` exit
//!    branch is mathematically unreachable. The outer light-word loop keeps its
//!    `1024` guard untouched.
//! 2. **Dominated compound `EXEC`-mask boolean tautology elimination**:
//!    Inside a structured `OpSelectionMerge` region dominated by both
//!    `!(!a && !b)` and `!((!a && !b) || (a && c))`, the compound predicate
//!    `(!a && b) || (a && !c)` is identically `true`, and
//!    `(!a && (b && x)) || (a && (!c && x))` is identically `x`. Rewrites these
//!    directly and DCEs dead pure boolean ops (`LogicalAnd`/`LogicalOr`/`LogicalNot`).

use std::collections::{HashMap, HashSet};

const SPIRV_MAGIC: u32 = 0x0723_0203;
const GLSL_FIND_ILSB: u32 = 73;

const OP_NOP: u16 = 0;
const OP_NAME: u16 = 5;
const OP_MEMBER_NAME: u16 = 6;
const OP_LINE: u16 = 8;
const OP_EXT_INST_IMPORT: u16 = 11;
const OP_EXT_INST: u16 = 12;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_COPY_MEMORY: u16 = 63;
const OP_COPY_MEMORY_SIZED: u16 = 64;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_IMAGE_WRITE: u16 = 99;
const OP_I_ADD: u16 = 128;
const OP_LOGICAL_OR: u16 = 166;
const OP_LOGICAL_AND: u16 = 167;
const OP_LOGICAL_NOT: u16 = 168;
const OP_I_EQUAL: u16 = 170;
const OP_I_NOT_EQUAL: u16 = 171;
const OP_U_GREATER_THAN_EQUAL: u16 = 174;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_BITWISE_XOR: u16 = 198;
const OP_BITWISE_AND: u16 = 199;
const OP_EMIT_VERTEX: u16 = 218;
const OP_END_PRIMITIVE: u16 = 219;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_MEMORY_BARRIER: u16 = 225;
const OP_ATOMIC_STORE: u16 = 228;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_SWITCH: u16 = 251;
const OP_KILL: u16 = 252;
const OP_RETURN: u16 = 253;
const OP_RETURN_VALUE: u16 = 254;
const OP_UNREACHABLE: u16 = 255;
const OP_LIFETIME_START: u16 = 256;
const OP_LIFETIME_STOP: u16 = 257;
const OP_NO_LINE: u16 = 317;
const OP_DECORATE_ID: u16 = 332;
const OP_TERMINATE_INVOCATION: u16 = 4416;
const OP_DEMOTE_TO_HELPER_INVOCATION: u16 = 5380;
const OP_DECORATE_STRING: u16 = 5632;

/// Tiled lighting vertex shader hash (`VS_TiledLighting`).
const TILED_LIGHT_VS_PREFIX: &str = "vs=25ebc92075b62822 ps=";

/// True for graphics draws paired with the tiled lighting vertex shader.
pub(in crate::direct) fn candidate(name: &str) -> bool {
    name.starts_with(TILED_LIGHT_VS_PREFIX)
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) guards_removed: usize,
    pub(crate) tautologies_simplified: usize,
}

impl Stats {
    pub(crate) fn changed(self) -> bool {
        self.guards_removed > 0 || self.tautologies_simplified > 0
    }
}

/// Applies both bit-exact tiled lighting inner-loop optimizations in place.
pub(crate) fn apply(words: &mut Vec<u32>) -> Stats {
    if words.len() < 5 || words[0] != SPIRV_MAGIC {
        return Stats::default();
    }
    let header = [words[0], words[1], words[2], words[3], words[4]];
    let mut insts = parse_insts(words);
    let guards_removed = remove_bitmask_1024_guards(&mut insts);
    let tautologies_simplified = simplify_exec_tautologies(&mut insts);
    let stats = Stats { guards_removed, tautologies_simplified };
    if stats.changed() {
        words.clear();
        words.extend_from_slice(&header);
        for ins in &insts {
            words.extend_from_slice(ins);
        }
    }
    stats
}

fn parse_insts(words: &[u32]) -> Vec<Vec<u32>> {
    let mut out = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        out.push(words[i..i + wc].to_vec());
        i += wc;
    }
    out
}

fn op_of(ins: &[u32]) -> u16 {
    ins[0] as u16
}

fn has_no_result(op: u16) -> bool {
    matches!(
        op,
        OP_NOP
            | OP_NAME
            | OP_MEMBER_NAME
            | OP_LINE
            | OP_NO_LINE
            | OP_ENTRY_POINT
            | OP_EXECUTION_MODE
            | OP_CAPABILITY
            | OP_FUNCTION_END
            | OP_STORE
            | OP_COPY_MEMORY
            | OP_COPY_MEMORY_SIZED
            | OP_DECORATE
            | OP_MEMBER_DECORATE
            | OP_DECORATE_ID
            | OP_DECORATE_STRING
            | OP_IMAGE_WRITE
            | OP_EMIT_VERTEX
            | OP_END_PRIMITIVE
            | OP_CONTROL_BARRIER
            | OP_MEMORY_BARRIER
            | OP_ATOMIC_STORE
            | OP_LOOP_MERGE
            | OP_SELECTION_MERGE
            | OP_LABEL
            | OP_BRANCH
            | OP_BRANCH_CONDITIONAL
            | OP_SWITCH
            | OP_KILL
            | OP_RETURN
            | OP_RETURN_VALUE
            | OP_UNREACHABLE
            | OP_LIFETIME_START
            | OP_LIFETIME_STOP
            | OP_TERMINATE_INVOCATION
            | OP_DEMOTE_TO_HELPER_INVOCATION
            | 3 // OpSource
            | 4 // OpSourceExtension
            | 10 // OpExtension
            | 14 // OpMemoryModel
    )
}

fn result_id(ins: &[u32]) -> Option<u32> {
    let op = op_of(ins);
    if has_no_result(op) || ins.len() < 3 {
        None
    } else {
        Some(ins[2])
    }
}

fn visit_operand_slots(ins: &[u32], mut f: impl FnMut(usize)) {
    let op = op_of(ins);
    match op {
        OP_LABEL | OP_NOP | OP_NO_LINE | OP_LINE | OP_FUNCTION_END | OP_LOOP_MERGE
        | OP_SELECTION_MERGE | OP_BRANCH | OP_KILL | OP_RETURN | OP_UNREACHABLE
        | OP_TERMINATE_INVOCATION | OP_DEMOTE_TO_HELPER_INVOCATION => {}
        OP_BRANCH_CONDITIONAL => {
            if ins.len() >= 2 {
                f(1);
            }
        }
        OP_SWITCH => {
            if ins.len() >= 2 {
                f(1);
            }
        }
        OP_EXT_INST => {
            for p in 5..ins.len() {
                f(p);
            }
        }
        OP_COMPOSITE_EXTRACT => {
            if ins.len() >= 4 {
                f(3);
            }
        }
        OP_STORE => {
            if ins.len() >= 3 {
                f(1);
                f(2);
            }
        }
        OP_LOAD => {
            if ins.len() >= 4 {
                f(3);
            }
        }
        _ => {
            let start = if has_no_result(op) { 1 } else { 3 };
            for p in start..ins.len() {
                f(p);
            }
        }
    }
}

fn remove_bitmask_1024_guards(insts: &mut Vec<Vec<u32>>) -> usize {
    let mut consts: HashMap<u32, u32> = HashMap::new();
    let mut glsl_id: Option<u32> = None;
    let mut defs: HashMap<u32, Vec<u32>> = HashMap::new();

    for ins in insts.iter() {
        let op = op_of(ins);
        if op == OP_CONSTANT && ins.len() == 4 {
            consts.insert(ins[2], ins[3]);
        } else if op == OP_EXT_INST_IMPORT
            && ins.len() >= 3
            && ins[2] == u32::from_le_bytes(*b"GLSL")
        {
            glsl_id = Some(ins[1]);
        }
        if let Some(rid) = result_id(ins) {
            defs.insert(rid, ins.clone());
        }
    }
    let Some(glsl) = glsl_id else { return 0 };

    // Count all reads of every Function variable so we only drop guards whose
    // counter variable is never read anywhere else in the shader.
    let mut var_loads: HashMap<u32, usize> = HashMap::new();
    for ins in insts.iter() {
        if op_of(ins) == OP_LOAD && ins.len() >= 4 {
            *var_loads.entry(ins[3]).or_insert(0) += 1;
        }
    }

    let mut removed = 0usize;
    let mut i = 0usize;
    while i + 14 < insts.len() {
        if op_of(&insts[i]) != OP_LOOP_MERGE {
            i += 1;
            continue;
        }
        let merge_lbl = insts[i][1];
        let cont_lbl = insts[i][2];

        // Match exact synthetic 1024-iteration guard block:
        //   [i]   OpLoopMerge merge cont None
        //   [i+1] OpBranch guard_lbl
        //   [i+2] guard_lbl = OpLabel
        //   [i+3] cnt = OpLoad %uint cnt_var
        //   [i+4] cmp = OpUGreaterThanEqual %bool cnt const_1024
        //   [i+5] OpSelectionMerge ok_lbl None
        //   [i+6] OpBranchConditional cmp break_lbl ok_lbl
        //   [i+7] break_lbl = OpLabel
        //   [i+8..k] optional single OpStore (v4 state var)
        //   [k]   OpBranch merge_lbl
        //   [k+1] ok_lbl = OpLabel
        //   [k+2] inc = OpIAdd %uint cnt const_1
        //   [k+3] OpStore cnt_var inc
        //   [k+4] OpBranch body_lbl
        let ok_head = op_of(&insts[i + 1]) == OP_BRANCH
            && op_of(&insts[i + 2]) == OP_LABEL
            && insts[i + 2][1] == insts[i + 1][1]
            && op_of(&insts[i + 3]) == OP_LOAD
            && op_of(&insts[i + 4]) == OP_U_GREATER_THAN_EQUAL
            && insts[i + 4][3] == insts[i + 3][2]
            && consts.get(&insts[i + 4][4]) == Some(&1024)
            && op_of(&insts[i + 5]) == OP_SELECTION_MERGE
            && op_of(&insts[i + 6]) == OP_BRANCH_CONDITIONAL
            && insts[i + 6][1] == insts[i + 4][2]
            && insts[i + 6][3] == insts[i + 5][1]
            && op_of(&insts[i + 7]) == OP_LABEL
            && insts[i + 7][1] == insts[i + 6][2];
        if !ok_head {
            i += 1;
            continue;
        }
        let cnt_var = insts[i + 3][3];
        if var_loads.get(&cnt_var).copied().unwrap_or(0) != 1 {
            i += 1;
            continue;
        }
        let mut k = i + 8;
        if k < insts.len() && op_of(&insts[k]) == OP_STORE {
            k += 1;
        }
        let ok_tail = k + 4 < insts.len()
            && op_of(&insts[k]) == OP_BRANCH
            && insts[k][1] == merge_lbl
            && op_of(&insts[k + 1]) == OP_LABEL
            && insts[k + 1][1] == insts[i + 6][3]
            && op_of(&insts[k + 2]) == OP_I_ADD
            && insts[k + 2][3] == insts[i + 3][2]
            && consts.get(&insts[k + 2][4]) == Some(&1)
            && op_of(&insts[k + 3]) == OP_STORE
            && insts[k + 3][1] == cnt_var
            && insts[k + 3][2] == insts[k + 2][2]
            && op_of(&insts[k + 4]) == OP_BRANCH;
        if !ok_tail {
            i += 1;
            continue;
        }
        let body_lbl = insts[k + 4][1];
        if k + 5 >= insts.len() || op_of(&insts[k + 5]) != OP_LABEL || insts[k + 5][1] != body_lbl {
            i += 1;
            continue;
        }

        // Proof step 1: locate `lsb = FindILsb(mask)` in `body_lbl` where `mask = Load(mask_var)`.
        let mut lsb_id = None;
        let mut mask_id = None;
        let mut mask_var = None;
        for ins in &insts[k + 6..] {
            let op = op_of(ins);
            if matches!(op, OP_BRANCH | OP_BRANCH_CONDITIONAL | OP_SWITCH | OP_RETURN | OP_LABEL) {
                break;
            }
            if op == OP_EXT_INST && ins.len() == 6 && ins[3] == glsl && ins[4] == GLSL_FIND_ILSB {
                let mid = ins[5];
                if let Some(mdef) = defs.get(&mid)
                    && op_of(mdef) == OP_LOAD
                    && mdef.len() >= 4
                {
                    lsb_id = Some(ins[2]);
                    mask_id = Some(mid);
                    mask_var = Some(mdef[3]);
                }
                break;
            }
        }
        let (Some(lsb_id), Some(mask_id), Some(mask_var)) = (lsb_id, mask_id, mask_var) else {
            i += 1;
            continue;
        };

        // Proof step 2: find `merge_lbl` and verify `mask_var` is written EXACTLY ONCE inside the loop.
        let Some(merge_idx) = (k + 6..insts.len())
            .find(|&m| op_of(&insts[m]) == OP_LABEL && insts[m][1] == merge_lbl)
        else {
            i += 1;
            continue;
        };
        let mut mask_stores = Vec::new();
        for m in k + 6..merge_idx {
            if op_of(&insts[m]) == OP_STORE && insts[m][1] == mask_var {
                mask_stores.push(m);
            }
        }
        if mask_stores.len() != 1 {
            i += 1;
            continue;
        }
        let store_idx = mask_stores[0];
        let next_mask = insts[store_idx][2];

        // Proof step 3: `next_mask == mask ^ (1 << (lsb & 31))`.
        let is_lsb_bit = |id: u32| -> bool {
            let Some(d) = defs.get(&id) else { return false };
            if op_of(d) != OP_SHIFT_LEFT_LOGICAL || consts.get(&d[3]) != Some(&1) {
                return false;
            }
            let mut sh = d[4];
            for _ in 0..3 {
                if sh == lsb_id {
                    return true;
                }
                let Some(sd) = defs.get(&sh) else { break };
                if op_of(sd) == OP_BITWISE_AND {
                    if consts.get(&sd[4]) == Some(&31) {
                        sh = sd[3];
                    } else if consts.get(&sd[3]) == Some(&31) {
                        sh = sd[4];
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            sh == lsb_id
        };
        let Some(nm_def) = defs.get(&next_mask) else {
            i += 1;
            continue;
        };
        if op_of(nm_def) != OP_BITWISE_XOR {
            i += 1;
            continue;
        }
        let bit_id = if nm_def[3] == mask_id && is_lsb_bit(nm_def[4]) {
            nm_def[4]
        } else if nm_def[4] == mask_id && is_lsb_bit(nm_def[3]) {
            nm_def[3]
        } else {
            i += 1;
            continue;
        };

        // Proof step 4: `store_idx` is inside a block entered only when `mask != bit` (or `next_mask != 0`),
        // with the other branch going to `merge_lbl`, and the store block branches directly to `cont_lbl`.
        let Some(store_lbl_idx) = (k + 6..store_idx)
            .rev()
            .find(|&m| op_of(&insts[m]) == OP_LABEL)
        else {
            i += 1;
            continue;
        };
        let store_lbl = insts[store_lbl_idx][1];
        let store_block_jumps_cont = (store_idx + 1..merge_idx).find_map(|m| {
            let op = op_of(&insts[m]);
            if op == OP_BRANCH {
                Some(insts[m][1] == cont_lbl)
            } else if matches!(op, OP_BRANCH_CONDITIONAL | OP_SWITCH | OP_LABEL | OP_RETURN) {
                Some(false)
            } else {
                None
            }
        });
        if store_block_jumps_cont != Some(true) || store_lbl_idx == 0 {
            i += 1;
            continue;
        }
        let br = &insts[store_lbl_idx - 1];
        if op_of(br) != OP_BRANCH_CONDITIONAL {
            i += 1;
            continue;
        }
        let (cond, tl, fl) = (br[1], br[2], br[3]);
        let is_zero_next = |c: u32| -> bool {
            let Some(d) = defs.get(&c) else { return false };
            if op_of(d) != OP_I_EQUAL {
                return false;
            }
            (d[3] == next_mask && consts.get(&d[4]) == Some(&0))
                || (d[4] == next_mask && consts.get(&d[3]) == Some(&0))
                || (d[3] == mask_id && d[4] == bit_id)
                || (d[3] == bit_id && d[4] == mask_id)
        };
        let is_nonzero_next = |c: u32| -> bool {
            let Some(d) = defs.get(&c) else { return false };
            if op_of(d) == OP_I_NOT_EQUAL {
                return (d[3] == next_mask && consts.get(&d[4]) == Some(&0))
                    || (d[4] == next_mask && consts.get(&d[3]) == Some(&0))
                    || (d[3] == mask_id && d[4] == bit_id)
                    || (d[3] == bit_id && d[4] == mask_id);
            }
            op_of(d) == OP_LOGICAL_NOT && is_zero_next(d[3])
        };
        let proven_exit = (tl == store_lbl && fl == merge_lbl && is_nonzero_next(cond))
            || (fl == store_lbl && tl == merge_lbl && is_zero_next(cond));
        if !proven_exit {
            i += 1;
            continue;
        }

        // All proof obligations discharged: bypass the unreachable 1024-guard.
        insts[i + 1][1] = body_lbl;
        insts.drain(i + 2..k + 5);
        removed += 1;
    }

    removed
}

fn simplify_exec_tautologies(insts: &mut Vec<Vec<u32>>) -> usize {
    let mut defs: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut decorated: HashSet<u32> = HashSet::new();
    for ins in insts.iter() {
        let op = op_of(ins);
        if matches!(op, OP_DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING) && ins.len() >= 2 {
            decorated.insert(ins[1]);
        }
        if let Some(rid) = result_id(ins) {
            defs.insert(rid, ins.clone());
        }
    }

    let unwrap_not = |x: u32| -> Option<u32> {
        defs.get(&x)
            .filter(|d| op_of(d) == OP_LOGICAL_NOT && d.len() >= 4)
            .map(|d| d[3])
    };
    let as_and = |x: u32| -> Option<(u32, u32)> {
        defs.get(&x)
            .filter(|d| op_of(d) == OP_LOGICAL_AND && d.len() >= 5)
            .map(|d| (d[3], d[4]))
    };
    let as_or = |x: u32| -> Option<(u32, u32)> {
        defs.get(&x)
            .filter(|d| op_of(d) == OP_LOGICAL_OR && d.len() >= 5)
            .map(|d| (d[3], d[4]))
    };

    let mut repl: HashMap<u32, u32> = HashMap::new();
    // Active enclosing `if (!x) goto merge; else body;` guards: `(merge_lbl, x)`.
    let mut known_true_stack: Vec<(u32, u32)> = Vec::new();

    for idx in 0..insts.len() {
        let op = op_of(&insts[idx]);
        if op == OP_LABEL {
            let lbl = insts[idx][1];
            known_true_stack.retain(|&(m, _)| m != lbl);
        }
        if op != OP_BRANCH_CONDITIONAL || idx == 0 || op_of(&insts[idx - 1]) != OP_SELECTION_MERGE {
            continue;
        }
        let merge_lbl = insts[idx - 1][1];
        let (cond, t_lbl, f_lbl) = (insts[idx][1], insts[idx][2], insts[idx][3]);
        if t_lbl != merge_lbl
            || idx + 1 >= insts.len()
            || op_of(&insts[idx + 1]) != OP_LABEL
            || insts[idx + 1][1] != f_lbl
        {
            continue;
        }
        if let Some(nx) = unwrap_not(cond) {
            known_true_stack.push((merge_lbl, nx));
        }

        // Match step 1: `cond = !a && !b`, jumping to `merge_lbl` when true, else `f_lbl`.
        let Some((ab0, ab1)) = as_and(cond) else { continue };
        let (Some(na), Some(nb)) = (unwrap_not(ab0), unwrap_not(ab1)) else { continue };

        // Scan `f_lbl` (single block) for step 2: `br2 = cond || (a && c)` -> `m2` else `b2`.
        let end_scan = (idx + 45).min(insts.len());
        for j in idx + 2..end_scan {
            let opj = op_of(&insts[j]);
            if opj == OP_LABEL {
                break;
            }
            if opj != OP_BRANCH_CONDITIONAL || op_of(&insts[j - 1]) != OP_SELECTION_MERGE {
                continue;
            }
            let m2 = insts[j - 1][1];
            let (br2, t2, b2) = (insts[j][1], insts[j][2], insts[j][3]);
            if t2 != m2
                || j + 1 >= insts.len()
                || op_of(&insts[j + 1]) != OP_LABEL
                || insts[j + 1][1] != b2
            {
                break;
            }
            let Some((o0, o1)) = as_or(br2) else { break };
            let other = if o0 == cond {
                o1
            } else if o1 == cond {
                o0
            } else {
                break;
            };
            let Some((ac0, ac1)) = as_and(other) else { break };
            let (a, b, c) = if ac0 == na {
                (na, nb, ac1)
            } else if ac1 == na {
                (na, nb, ac0)
            } else if ac0 == nb {
                (nb, na, ac1)
            } else if ac1 == nb {
                (nb, na, ac0)
            } else {
                break;
            };

            // Inside `b2 .. m2`, both `!(!a && !b)` and `!(a && c)` hold,
            // so `(!a && b) || (a && !c)` is identically `true`.
            let mut provably_true: HashSet<u32> =
                known_true_stack.iter().map(|&(_, tid)| tid).collect();

            let is_nab = |p: (u32, u32)| -> bool {
                (unwrap_not(p.0) == Some(a) && p.1 == b)
                    || (unwrap_not(p.1) == Some(a) && p.0 == b)
            };
            let is_anc = |p: (u32, u32)| -> bool {
                (p.0 == a && unwrap_not(p.1) == Some(c))
                    || (p.1 == a && unwrap_not(p.0) == Some(c))
            };
            let match_left = |p: (u32, u32)| -> Option<u32> {
                for (u, v) in [(p.0, p.1), (p.1, p.0)] {
                    if unwrap_not(u) == Some(a)
                        && let Some((bx0, bx1)) = as_and(v)
                    {
                        if bx0 == b {
                            return Some(bx1);
                        }
                        if bx1 == b {
                            return Some(bx0);
                        }
                    }
                }
                None
            };
            let match_right = |p: (u32, u32)| -> Option<u32> {
                for (u, v) in [(p.0, p.1), (p.1, p.0)] {
                    if u == a
                        && let Some((ncx0, ncx1)) = as_and(v)
                    {
                        if unwrap_not(ncx0) == Some(c) {
                            return Some(ncx1);
                        }
                        if unwrap_not(ncx1) == Some(c) {
                            return Some(ncx0);
                        }
                    }
                }
                None
            };

            for ins_k in &insts[j + 1..] {
                let opk = op_of(ins_k);
                if opk == OP_LABEL && ins_k[1] == m2 {
                    break;
                }
                if opk == OP_LOGICAL_OR && ins_k.len() >= 5 {
                    let rid = ins_k[2];
                    if decorated.contains(&rid) {
                        continue;
                    }
                    let (Some(p1), Some(p2)) = (as_and(ins_k[3]), as_and(ins_k[4])) else {
                        continue;
                    };
                    if (is_nab(p1) && is_anc(p2)) || (is_nab(p2) && is_anc(p1)) {
                        provably_true.insert(rid);
                    } else if let Some(x) = match_left(p1)
                        && match_right(p2) == Some(x)
                    {
                        repl.insert(rid, x);
                    } else if let Some(x) = match_left(p2)
                        && match_right(p1) == Some(x)
                    {
                        repl.insert(rid, x);
                    }
                } else if opk == OP_LOGICAL_AND && ins_k.len() >= 5 {
                    let rid = ins_k[2];
                    if decorated.contains(&rid) {
                        continue;
                    }
                    let (x1, x2) = (ins_k[3], ins_k[4]);
                    let t1 = provably_true.contains(&x1);
                    let t2 = provably_true.contains(&x2);
                    if t1 && t2 {
                        provably_true.insert(rid);
                    } else if t1 {
                        repl.insert(rid, x2);
                    } else if t2 {
                        repl.insert(rid, x1);
                    }
                }
            }
            break;
        }
    }

    if repl.is_empty() {
        return 0;
    }

    // Resolve any transitive chains in `repl`.
    let keys: Vec<u32> = repl.keys().copied().collect();
    for k in keys {
        let mut v = repl[&k];
        while let Some(&next) = repl.get(&v) {
            if next == v {
                break;
            }
            v = next;
        }
        repl.insert(k, v);
    }
    let count = repl.len();

    // Substitute operands and drop replaced defs.
    let mut out = Vec::with_capacity(insts.len());
    for mut ins in std::mem::take(insts) {
        if let Some(rid) = result_id(&ins)
            && repl.contains_key(&rid)
        {
            continue;
        }
        let mut slots = Vec::new();
        visit_operand_slots(&ins, |p| slots.push(p));
        for p in slots {
            if let Some(&r) = repl.get(&ins[p]) {
                ins[p] = r;
            }
        }
        out.push(ins);
    }

    // Iterative DCE of dead undecorated pure boolean instructions.
    for _ in 0..8 {
        let mut used: HashSet<u32> = HashSet::new();
        let mut in_fn = false;
        for ins in &out {
            if op_of(ins) == OP_FUNCTION {
                in_fn = true;
            }
            if !in_fn {
                continue;
            }
            visit_operand_slots(ins, |p| {
                used.insert(ins[p]);
            });
        }
        let before = out.len();
        out.retain(|ins| {
            let op = op_of(ins);
            if matches!(op, OP_LOGICAL_AND | OP_LOGICAL_OR | OP_LOGICAL_NOT)
                && ins.len() >= 3
                && !decorated.contains(&ins[2])
                && !used.contains(&ins[2])
            {
                return false;
            }
            true
        });
        if out.len() == before {
            break;
        }
    }

    *insts = out;
    count
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use std::process::Command;

    const ALL_60_TILED_PS: [&str; 60] = [
        "017e20bf5d2a2258", "01999631eaafe981", "0e44bcc54eaebe5f", "1702071f810bed34",
        "1b14318ca02eeada", "1cd9bc634417a981", "21e71a8255a23fba", "2b12548ea9a26733",
        "2c8d50980febb198", "2df9f97cd6586068", "4208aa08680e120d", "47072c7c53d05ebc",
        "48e74d16cbfa45e3", "4f09104daf5ba5ca", "509c6f5687ee4a8a", "54d209e7e321ba05",
        "5681f3efec027bb3", "5a53c4e2b9144bea", "60aa3af524b8e3d4", "611b6752059e35b4",
        "612df2975f0911b8", "64952657564ac80b", "6779f6d8f122374e", "677ea27c05f1a634",
        "68f05ab862676b0d", "785ec243988600c6", "78a7a69c077ecfdc", "7b53bfb908e600dc",
        "7e39ed4b99383eeb", "801757b6b310456b", "81e89c94c362212c", "823fb4575dcee101",
        "8dc057ff021fc7f1", "8e7bd6d0b2ecdc6f", "92ef2381790a1276", "95088e9dd85295fd",
        "98c5128c42d140fe", "9ae1a9dbf3fb93b7", "a36c8b6617d1f517", "a4d6fe2c1450281b",
        "a944b2f732760372", "a9a0b814cd938ec0", "b2b24814c181f319", "b83c0eb36755cd84",
        "b9bc79bfd0277e66", "bd8c9aae0855b150", "be640574342f9145", "c18de7d104e56b65",
        "c486b5b0998694d8", "c78c88091754e7c2", "cfa481f13ee33032", "d45b2b89640bf050",
        "e3bcc5316b65b7b0", "e5a6ec7657990b89", "e719b4c6e4da60b5", "e9dc7a3acfe9caae",
        "eb85ee57dc64978f", "ebe3cfbb7f589b5a", "f51f10b884794568", "f7856b17a664eb79",
    ];

    const TOP_10_EXPORT: [&str; 10] = [
        "60aa3af524b8e3d4", "48e74d16cbfa45e3", "1cd9bc634417a981", "a9a0b814cd938ec0",
        "d45b2b89640bf050", "1702071f810bed34", "f7856b17a664eb79", "01999631eaafe981",
        "78a7a69c077ecfdc", "e9dc7a3acfe9caae",
    ];

    fn inst(op: u16, args: &[u32]) -> Vec<u32> {
        let mut v = Vec::with_capacity(1 + args.len());
        v.push((((1 + args.len()) as u32) << 16) | u32::from(op));
        v.extend_from_slice(args);
        v
    }

    fn assemble(bound: u32, insts: &[Vec<u32>]) -> Vec<u32> {
        let mut w = vec![SPIRV_MAGIC, 0x0001_0500, 0, bound, 0];
        for i in insts {
            w.extend_from_slice(i);
        }
        w
    }

    fn spirv_val(words: &[u32], tag: &str) {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let path = std::env::temp_dir().join(format!(
            "oldwolf_tl_opt_{tag}_{}.spv",
            std::process::id()
        ));
        std::fs::write(&path, &bytes).expect("write temp spv");
        let out = Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3", "--skip-block-layout"])
            .arg(&path)
            .output()
            .expect("invoke spirv-val");
        let _ = std::fs::remove_file(&path);
        assert!(
            out.status.success(),
            "spirv-val failed for {tag}:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn candidate_matches_only_tiled_lighting_vs() {
        assert!(candidate("vs=25ebc92075b62822 ps=1cd9bc634417a981"));
        assert!(candidate("vs=25ebc92075b62822 ps=60aa3af524b8e3d4"));
        assert!(!candidate("vs=1111111111111111 ps=1cd9bc634417a981"));
        assert!(!candidate("1cd9bc634417a981"));
    }

    #[test]
    fn removes_proven_bitmask_1024_guard_and_keeps_non_bitmask_guard() {
        let mut ins = vec![
            inst(OP_EXT_INST_IMPORT, &[1, u32::from_le_bytes(*b"GLSL"), u32::from_le_bytes(*b".std"), u32::from_le_bytes(*b".450"), 0]),
            inst(20, &[2]),          // bool
            inst(21, &[3, 32, 0]),   // uint
            inst(OP_CONSTANT, &[3, 10, 0]),
            inst(OP_CONSTANT, &[3, 11, 1]),
            inst(OP_CONSTANT, &[3, 12, 31]),
            inst(OP_CONSTANT, &[3, 13, 1024]),
            inst(OP_FUNCTION, &[4, 20, 0, 5]),
            inst(OP_LABEL, &[21]),
            // Loop 1 (non-bitmask) -> guard MUST stay
            inst(OP_LOOP_MERGE, &[30, 31, 0]),
            inst(OP_BRANCH, &[32]),
            inst(OP_LABEL, &[32]),
            inst(OP_LOAD, &[3, 33, 100]),
            inst(OP_U_GREATER_THAN_EQUAL, &[2, 34, 33, 13]),
            inst(OP_SELECTION_MERGE, &[36, 0]),
            inst(OP_BRANCH_CONDITIONAL, &[34, 35, 36]),
            inst(OP_LABEL, &[35]),
            inst(OP_BRANCH, &[30]),
            inst(OP_LABEL, &[36]),
            inst(OP_I_ADD, &[3, 37, 33, 11]),
            inst(OP_STORE, &[100, 37]),
            inst(OP_BRANCH, &[38]),
            inst(OP_LABEL, &[38]),
            inst(OP_BRANCH, &[31]),
            inst(OP_LABEL, &[31]),
            inst(OP_BRANCH, &[21]),
            inst(OP_LABEL, &[30]),
            // Loop 2 (32-bit bitmask FindILsb + Xor) -> guard MUST be removed
            inst(OP_LOOP_MERGE, &[50, 51, 0]),
            inst(OP_BRANCH, &[52]),
            inst(OP_LABEL, &[52]),
            inst(OP_LOAD, &[3, 53, 101]),
            inst(OP_U_GREATER_THAN_EQUAL, &[2, 54, 53, 13]),
            inst(OP_SELECTION_MERGE, &[56, 0]),
            inst(OP_BRANCH_CONDITIONAL, &[54, 55, 56]),
            inst(OP_LABEL, &[55]),
            inst(OP_BRANCH, &[50]),
            inst(OP_LABEL, &[56]),
            inst(OP_I_ADD, &[3, 57, 53, 11]),
            inst(OP_STORE, &[101, 57]),
            inst(OP_BRANCH, &[58]),
            inst(OP_LABEL, &[58]),
            inst(OP_LOAD, &[3, 60, 102]),
            inst(OP_EXT_INST, &[3, 61, 1, GLSL_FIND_ILSB, 60]),
            inst(OP_BITWISE_AND, &[3, 62, 61, 12]),
            inst(OP_SHIFT_LEFT_LOGICAL, &[3, 63, 11, 62]),
            inst(OP_BITWISE_XOR, &[3, 64, 63, 60]),
            inst(OP_I_EQUAL, &[2, 65, 60, 63]),
            inst(OP_LOGICAL_NOT, &[2, 66, 65]),
            inst(OP_BRANCH_CONDITIONAL, &[66, 67, 50]),
            inst(OP_LABEL, &[67]),
            inst(OP_STORE, &[102, 64]),
            inst(OP_BRANCH, &[51]),
            inst(OP_LABEL, &[51]),
            inst(OP_BRANCH, &[30]),
            inst(OP_LABEL, &[50]),
            inst(OP_RETURN, &[]),
            inst(OP_FUNCTION_END, &[]),
        ];
        let mut words = assemble(200, &ins);
        let st = apply(&mut words);
        assert_eq!(st.guards_removed, 1, "only bitmask loop guard must be removed");
        let parsed = parse_insts(&words);
        let uge_count = parsed.iter().filter(|i| op_of(i) == OP_U_GREATER_THAN_EQUAL).count();
        assert_eq!(uge_count, 1, "outer non-bitmask 1024 guard must remain intact");

        // Negative test: if cnt_var (101) is read elsewhere, guard MUST NOT be removed.
        ins.insert(ins.len() - 2, inst(OP_LOAD, &[3, 150, 101]));
        let mut words_neg = assemble(200, &ins);
        let st_neg = apply(&mut words_neg);
        assert_eq!(st_neg.guards_removed, 0, "must keep guard if cnt_var is read elsewhere");
    }

    #[test]
    fn bitmask_loop_termination_bound_holds_for_all_edge_masks() {
        // Verify the exact SPIR-V recurrence `bit = 1 << (FindILsb(m) & 31); exit if m == bit; m ^= bit;`
        // terminates in <= 32 iterations on edge cases including 0, single bits, 0xFFFF_FFFF, and random patterns.
        let mut cases = vec![0u32, 1, 2, 0x8000_0000, 0xFFFF_FFFF, 0xAAAA_AAAA, 0x5555_5555];
        let mut x = 0x1234_5678u32;
        for _ in 0..10_000 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            cases.push(x);
        }
        for start in cases {
            let mut m = start;
            let mut iters = 0u32;
            loop {
                iters += 1;
                assert!(iters <= 32, "mask {start:#x} exceeded 32 iterations");
                let lsb = if m == 0 { u32::MAX } else { m.trailing_zeros() };
                let bit = 1u32 << (lsb & 31);
                if m == bit {
                    break;
                }
                m ^= bit;
            }
            if start != 0 {
                assert_eq!(iters, start.count_ones());
            } else {
                assert_eq!(iters, 2);
            }
        }
    }

    #[test]
    fn simplifies_dominated_compound_tautology_truth_table() {
        for bits in 0u8..16 {
            let a = (bits & 1) != 0;
            let b = (bits & 2) != 0;
            let c = (bits & 4) != 0;
            let x = (bits & 8) != 0;
            let br1 = !a && !b;
            let br2 = br1 || (a && c);
            if !br1 && !br2 {
                let taut = (!a && b) || (a && !c);
                let compound = (!a && (b && x)) || (a && (!c && x));
                assert!(taut, "tautology must hold for a={a} b={b} c={c}");
                assert_eq!(compound, x, "compound must equal x for a={a} b={b} c={c} x={x}");
            }
        }

        let ins = vec![
            inst(20, &[2]),
            inst(OP_FUNCTION, &[4, 20, 0, 5]),
            inst(OP_LABEL, &[21]),
            inst(OP_LOGICAL_NOT, &[2, 30, 10]),
            inst(OP_LOGICAL_NOT, &[2, 31, 11]),
            inst(OP_LOGICAL_AND, &[2, 32, 30, 31]),
            inst(OP_SELECTION_MERGE, &[90, 0]),
            inst(OP_BRANCH_CONDITIONAL, &[32, 90, 40]),
            inst(OP_LABEL, &[40]),
            inst(OP_LOGICAL_AND, &[2, 41, 10, 12]),
            inst(OP_LOGICAL_OR, &[2, 42, 32, 41]),
            inst(OP_SELECTION_MERGE, &[89, 0]),
            inst(OP_BRANCH_CONDITIONAL, &[42, 89, 50]),
            inst(OP_LABEL, &[50]),
            inst(OP_LOGICAL_NOT, &[2, 51, 12]),
            inst(OP_LOGICAL_AND, &[2, 52, 10, 51]),
            inst(OP_LOGICAL_AND, &[2, 53, 30, 11]),
            inst(OP_LOGICAL_OR, &[2, 54, 53, 52]),
            inst(OP_LOGICAL_AND, &[2, 55, 14, 54]),
            inst(OP_LOGICAL_AND, &[2, 56, 11, 13]),
            inst(OP_LOGICAL_AND, &[2, 57, 51, 13]),
            inst(OP_LOGICAL_AND, &[2, 58, 10, 57]),
            inst(OP_LOGICAL_AND, &[2, 59, 30, 56]),
            inst(OP_LOGICAL_OR, &[2, 60, 59, 58]),
            inst(OP_STORE, &[200, 55]),
            inst(OP_STORE, &[201, 60]),
            inst(OP_BRANCH, &[89]),
            inst(OP_LABEL, &[89]),
            inst(OP_BRANCH, &[90]),
            inst(OP_LABEL, &[90]),
            inst(OP_RETURN, &[]),
            inst(OP_FUNCTION_END, &[]),
        ];
        let mut words = assemble(300, &ins);
        let st = apply(&mut words);
        assert_eq!(st.tautologies_simplified, 2);
        let parsed = parse_insts(&words);
        let stores: Vec<(u32, u32)> = parsed
            .iter()
            .filter(|i| op_of(i) == OP_STORE)
            .map(|i| (i[1], i[2]))
            .collect();
        assert_eq!(stores, vec![(200, 14), (201, 13)]);
    }

    #[test]
    fn all_60_tiled_lighting_pses_validate_and_preserve_every_output_op() {
        let native = Path::new(
            r"C:\gold-wolf\paket-dev238\GoldWolf\data\shaders\native",
        );
        if !native.exists() {
            return;
        }
        let entries: Vec<_> = std::fs::read_dir(native)
            .expect("read native dir")
            .filter_map(Result::ok)
            .collect();
        let out_dir = std::env::var("OW_TILED_SPV_OUT").ok().map(std::path::PathBuf::from);
        if let Some(d) = &out_dir {
            let _ = std::fs::create_dir_all(d);
        }

        let op_hist = |words: &[u32]| -> HashMap<u16, usize> {
            let mut m = HashMap::new();
            for ins in parse_insts(words) {
                *m.entry(op_of(&ins)).or_insert(0) += 1;
            }
            m
        };

        let mut total_guards = 0usize;
        let mut total_taut = 0usize;
        let mut taut_progs = 0usize;
        let mut checked = 0usize;

        for prefix in ALL_60_TILED_PS {
            let entry = entries
                .iter()
                .find(|e| {
                    let s = e.file_name().to_string_lossy().into_owned();
                    s.starts_with(prefix) && (s.contains(".clean4-") || s.contains(".clean5-"))
                })
                .unwrap_or_else(|| panic!("missing clean4/clean5 owc for tiled PS {prefix}"));
            let raw = std::fs::read(entry.path()).expect("read owc");
            let pos = raw
                .windows(4)
                .position(|w| w == [0x03, 0x02, 0x23, 0x07])
                .expect("spirv magic");
            let orig: Vec<u32> = raw[pos..]
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();

            let mut opt = orig.clone();
            let st = apply(&mut opt);
            assert_eq!(st.guards_removed, 1, "{prefix}: expected exactly 1 inner bitmask guard removed");
            total_guards += st.guards_removed;
            if st.tautologies_simplified > 0 {
                taut_progs += 1;
                total_taut += st.tautologies_simplified;
            }

            // Prove outer 1024-guard stayed intact and ZERO image, atomic, float-ALU, or select ops changed.
            let h0 = op_hist(&orig);
            let h1 = op_hist(&opt);
            for &keep_op in &[
                87u16, 88, 95, 96, 99, // ImageSample/Fetch/Gather/Write
                241,                   // OpAtomicOr
                129, 131, 133, 136,    // FAdd/FSub/FMul/FDiv
                169,                   // OpSelect
            ] {
                assert_eq!(
                    h0.get(&keep_op).copied().unwrap_or(0),
                    h1.get(&keep_op).copied().unwrap_or(0),
                    "{prefix}: opcode {keep_op} count changed unexpectedly"
                );
            }
            // Validate both raw and runtime-bounded modules with spirv-val.
            spirv_val(&opt, prefix);

            let mut before_rt = orig.clone();
            let mut after_rt = opt.clone();
            let _ = crate::direct::early_z::direct_marks::apply_dedup_expanded(&mut before_rt);
            let _ = crate::direct::early_z::direct_marks::apply_dedup_expanded(&mut after_rt);
            crate::buffer_views::bound_tables(
                &mut before_rt,
                65536,
                crate::direct::bindless::SAMPLER_SLOTS,
            );
            crate::buffer_views::bound_tables(
                &mut after_rt,
                65536,
                crate::direct::bindless::SAMPLER_SLOTS,
            );
            spirv_val(&after_rt, &format!("{prefix}_rt"));

            if let Some(d) = &out_dir
                && TOP_10_EXPORT.contains(&prefix)
            {
                let to_bytes = |ws: &[u32]| -> Vec<u8> {
                    ws.iter().flat_map(|w| w.to_le_bytes()).collect()
                };
                std::fs::write(d.join(format!("{prefix}.before.spv")), to_bytes(&before_rt))
                    .expect("write before spv");
                std::fs::write(d.join(format!("{prefix}.after.spv")), to_bytes(&after_rt))
                    .expect("write after spv");
            }
            checked += 1;
        }

        assert_eq!(checked, 60, "expected all 60 tiled lighting PSes");
        assert_eq!(total_guards, 60, "expected 60/60 inner bitmask guards removed");
        assert!(taut_progs >= 45, "expected >=45/60 PSes with tautologies simplified, got {taut_progs}");
        eprintln!(
            "tiled_light_opt | verified {checked}/60 PSes: guards_removed={total_guards}/60 taut_progs={taut_progs}/60 taut_sites={total_taut}"
        );
    }
}
