//! Compute quad-exchange and intra-half XOR shuffle lowering (`QUAD_SHUFFLE_OPT`).
//!
//! Kept outside `src/spirv` so compiler cache stamps stay bit-identical for
//! every other shader.
//!
//! Rewrites proven emulated `OpGroupNonUniformShuffle` (`345`) sites in
//! `GLCompute` modules to native hardware-friendly subgroup instructions:
//! - Proven 4-lane quad exchange LUT:
//!   `Or(And(lane, 0xFFFF_FFFC), And(ShrU(LUT, Shl(And(lane, 3), 1)), 3))`
//!   (with optional outer `& 0x3F` or `& 0xFFFF_FFFF`), where:
//!   - `LUT == 0xB1` (`0b10_11_00_01`, `lane ^ 1`) -> `OpGroupNonUniformQuadSwap(Horizontal = 0)`
//!   - `LUT == 0x4E` (`0b01_00_11_10`, `lane ^ 2`) -> `OpGroupNonUniformQuadSwap(Vertical = 1)`
//!   - `LUT == 0x1B` (`0b00_01_10_11`, `lane ^ 3`) -> `OpGroupNonUniformQuadSwap(Diagonal = 2)`
//! - Proven intra-half XOR exchange:
//!   `Xor(lane, k)` or `Xor(Or(And(lane, 0xFFFF_FFFF), 0), k)`
//!   (with optional outer `& 0x3F` or `& 0xFFFF_FFFF`), strictly for `1 <= k <= 31`:
//!   - `k in 1..=3` -> `OpGroupNonUniformQuadSwap(dir = k - 1)`
//!   - `k in 4..=31` -> `OpGroupNonUniformShuffleXor(mask = k)`
//!
//! Safety invariants:
//! - **Helper lanes:** restricted strictly to `GLCompute` (`ExecutionModel = 5`)
//!   modules with no non-compute entry points (compute has no helper lanes).
//! - **Wave32 packed as Wave64 (`pack64`):** `QuadSwap` permutes strictly within
//!   aligned 4-lane quads (`4 | 32`), and `ShuffleXor(k)` with `1 <= k <= 31`
//!   never flips bit 5 (`(lane ^ k) >> 5 == lane >> 5` for all `lane in 0..64`),
//!   so lanes `0..31` and `32..63` can never exchange data across the half-wave
//!   boundary. Masks `k == 0` or `k >= 32` are never rewritten.
//! - **Inactive lanes:** in Vulkan SPIR-V, `Shuffle`, `ShuffleXor`, and
//!   `QuadSwap` share identical active-lane semantics (reading an active source
//!   lane yields that lane's exact value; reading an inactive source lane is
//!   undefined in SPIR-V and returns 0 on AMD GCN `ds_bpermute`/`ds_swizzle`).

use std::collections::{BTreeMap, HashMap, HashSet};

const OP_ENTRY_POINT: u16 = 15;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_INT: u16 = 21;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_LOAD: u16 = 61;
const OP_DECORATE: u16 = 71;
const OP_COPY_OBJECT: u16 = 83;
const OP_BITCAST: u16 = 124;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_XOR: u16 = 198;
const OP_BITWISE_AND: u16 = 199;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_GROUP_NON_UNIFORM_SHUFFLE_XOR: u16 = 346;
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;

const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const DECORATION_BUILT_IN: u32 = 11;
const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;
const SCOPE_SUBGROUP: u32 = 3;

const LUT_QUAD_HORIZONTAL: u32 = 0xB1; // 177: 0->1, 1->0, 2->3, 3->2 (lane ^ 1)
const LUT_QUAD_VERTICAL: u32 = 0x4E;   //  78: 0->2, 1->3, 2->0, 3->1 (lane ^ 2)
const LUT_QUAD_DIAGONAL: u32 = 0x1B;   //  27: 0->3, 1->2, 2->1, 3->0 (lane ^ 3)

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShuffleRewrite {
    QuadSwap(u32),   // Direction: 0 = Horizontal, 1 = Vertical, 2 = Diagonal
    ShuffleXor(u32), // Mask: 4..=31
}

#[derive(Clone, Copy)]
enum Def {
    Load(u32),
    Unary(u16, u32),
    Binary(u16, u32, u32),
}

struct ModuleIndex {
    u32_ty: Option<u32>,
    int32_tys: HashSet<u32>,
    consts: HashMap<u32, (u32, u32)>, // id -> (ty, value)
    u32_consts: HashMap<u32, u32>,    // value -> id (strictly u32_ty)
    lane_vars: HashSet<u32>,          // OpVariable ids decorated BuiltIn SubgroupLocalInvocationId
    defs: HashMap<u32, Def>,
    caps: HashSet<u32>,
    is_compute_only: bool,
}

impl ModuleIndex {
    fn parse(words: &[u32]) -> Option<Self> {
        if words.len() < 5 || words[0] != 0x0723_0203 {
            return None;
        }
        let mut u32_ty = None;
        let mut int32_tys = HashSet::new();
        let mut consts = HashMap::new();
        let mut lane_vars = HashSet::new();
        let mut defs = HashMap::new();
        let mut caps = HashSet::new();
        let mut has_compute = false;
        let mut has_non_compute = false;

        let mut i = 5usize;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let op = (words[i] & 0xFFFF) as u16;
            if wc == 0 || i + wc > words.len() {
                return None;
            }
            let inst = &words[i..i + wc];
            match op {
                OP_CAPABILITY if wc >= 2 => {
                    caps.insert(inst[1]);
                }
                OP_ENTRY_POINT if wc >= 3 => {
                    if inst[1] == EXEC_MODEL_GL_COMPUTE {
                        has_compute = true;
                    } else {
                        has_non_compute = true;
                    }
                }
                OP_TYPE_INT if wc >= 4 => {
                    if inst[2] == 32 {
                        int32_tys.insert(inst[1]);
                        if inst[3] == 0 && u32_ty.is_none() {
                            u32_ty = Some(inst[1]);
                        }
                    }
                }
                OP_CONSTANT if wc == 4 => {
                    consts.insert(inst[2], (inst[1], inst[3]));
                }
                OP_DECORATE if wc >= 4
                    && inst[2] == DECORATION_BUILT_IN
                    && inst[3] == BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID =>
                {
                    lane_vars.insert(inst[1]);
                }
                OP_LOAD if wc >= 4 => {
                    defs.insert(inst[2], Def::Load(inst[3]));
                }
                OP_COPY_OBJECT | OP_BITCAST if wc >= 4 => {
                    if int32_tys.contains(&inst[1]) {
                        defs.insert(inst[2], Def::Unary(op, inst[3]));
                    }
                }
                OP_SHIFT_RIGHT_LOGICAL
                | OP_SHIFT_LEFT_LOGICAL
                | OP_BITWISE_OR
                | OP_BITWISE_XOR
                | OP_BITWISE_AND
                    if wc >= 5 =>
                {
                    defs.insert(inst[2], Def::Binary(op, inst[3], inst[4]));
                }
                _ => {}
            }
            i += wc;
        }

        let mut u32_consts = HashMap::new();
        if let Some(u32_t) = u32_ty {
            for (&id, &(ty, val)) in &consts {
                if ty == u32_t {
                    u32_consts.entry(val).or_insert(id);
                }
            }
        }

        Some(Self {
            u32_ty,
            int32_tys,
            consts,
            u32_consts,
            lane_vars,
            defs,
            caps,
            is_compute_only: has_compute && !has_non_compute,
        })
    }

    fn const_int32(&self, id: u32) -> Option<u32> {
        let &(ty, val) = self.consts.get(&id)?;
        self.int32_tys.contains(&ty).then_some(val)
    }

    fn unwrap_trivial(&self, mut id: u32) -> u32 {
        for _ in 0..4 {
            match self.defs.get(&id) {
                Some(&Def::Unary(_, src)) => id = src,
                _ => break,
            }
        }
        id
    }

    fn is_lane(&self, id: u32) -> bool {
        let id = self.unwrap_trivial(id);
        matches!(self.defs.get(&id), Some(&Def::Load(ptr)) if self.lane_vars.contains(&ptr))
    }

    fn is_and_lane(&self, id: u32, mask: u32) -> bool {
        let id = self.unwrap_trivial(id);
        let Some(&Def::Binary(OP_BITWISE_AND, a, b)) = self.defs.get(&id) else {
            return false;
        };
        (self.const_int32(b) == Some(mask) && self.is_lane(a))
            || (self.const_int32(a) == Some(mask) && self.is_lane(b))
    }

    /// True if `id` is proven identically equal to `SubgroupLocalInvocationId`
    /// (`LANE`, `And(LANE, 0xFFFF_FFFF)`, or `Or(LANE | And(LANE, 0xFFFF_FFFF), 0)`).
    fn is_lane_identity(&self, id: u32) -> bool {
        let id = self.unwrap_trivial(id);
        if self.is_lane(id) || self.is_and_lane(id, 0xFFFF_FFFF) {
            return true;
        }
        let Some(&Def::Binary(OP_BITWISE_OR, a, b)) = self.defs.get(&id) else {
            return false;
        };
        let check = |x: u32, z: u32| {
            self.const_int32(z) == Some(0)
                && (self.is_lane(x) || self.is_and_lane(x, 0xFFFF_FFFF))
        };
        check(a, b) || check(b, a)
    }

    fn strip_outer_lane_mask(&self, id: u32) -> u32 {
        let id = self.unwrap_trivial(id);
        let Some(&Def::Binary(OP_BITWISE_AND, a, b)) = self.defs.get(&id) else {
            return id;
        };
        if matches!(self.const_int32(b), Some(0x3F | 0xFFFF_FFFF)) {
            return self.unwrap_trivial(a);
        }
        if matches!(self.const_int32(a), Some(0x3F | 0xFFFF_FFFF)) {
            return self.unwrap_trivial(b);
        }
        id
    }

    /// Matches `And(ShrU(Const(LUT), Shl(And(LANE, 3), 1)), 3)` and returns `LUT`.
    fn match_quad_lut_low_bits(&self, id: u32) -> Option<u32> {
        let id = self.unwrap_trivial(id);
        let &Def::Binary(OP_BITWISE_AND, a, b) = self.defs.get(&id)? else {
            return None;
        };
        let shr_id = if self.const_int32(b) == Some(3) {
            self.unwrap_trivial(a)
        } else if self.const_int32(a) == Some(3) {
            self.unwrap_trivial(b)
        } else {
            return None;
        };
        let &Def::Binary(OP_SHIFT_RIGHT_LOGICAL, lut_id, sh_id) = self.defs.get(&shr_id)? else {
            return None;
        };
        let lut = self.const_int32(lut_id)?;
        let sh_id = self.unwrap_trivial(sh_id);
        let &Def::Binary(OP_SHIFT_LEFT_LOGICAL, base_id, shift_one_id) = self.defs.get(&sh_id)? else {
            return None;
        };
        if self.const_int32(shift_one_id) != Some(1) || !self.is_and_lane(base_id, 3) {
            return None;
        }
        Some(lut)
    }

    fn match_shuffle_index(&self, idx_id: u32) -> Option<ShuffleRewrite> {
        let e = self.strip_outer_lane_mask(idx_id);
        match *self.defs.get(&e)? {
            // Pattern 1: Or(And(LANE, 0xFFFF_FFFC), And(ShrU(LUT, Shl(And(LANE, 3), 1)), 3))
            Def::Binary(OP_BITWISE_OR, a, b) => {
                let lut_side = if self.is_and_lane(a, 0xFFFF_FFFC) {
                    b
                } else if self.is_and_lane(b, 0xFFFF_FFFC) {
                    a
                } else {
                    return None;
                };
                match self.match_quad_lut_low_bits(lut_side)? {
                    LUT_QUAD_HORIZONTAL => Some(ShuffleRewrite::QuadSwap(0)),
                    LUT_QUAD_VERTICAL => Some(ShuffleRewrite::QuadSwap(1)),
                    LUT_QUAD_DIAGONAL => Some(ShuffleRewrite::QuadSwap(2)),
                    _ => None,
                }
            }
            // Pattern 2: Xor(LANE_identity, k) where 1 <= k <= 31
            Def::Binary(OP_BITWISE_XOR, a, b) => {
                let (lane_side, k) = if let Some(k) = self.const_int32(b) {
                    (a, k)
                } else if let Some(k) = self.const_int32(a) {
                    (b, k)
                } else {
                    return None;
                };
                if k == 0 || k > 31 || !self.is_lane_identity(lane_side) {
                    return None;
                }
                if k <= 3 {
                    Some(ShuffleRewrite::QuadSwap(k - 1))
                } else {
                    Some(ShuffleRewrite::ShuffleXor(k))
                }
            }
            _ => None,
        }
    }
}

/// Rewrites proven quad-exchange and intra-half XOR `OpGroupNonUniformShuffle`
/// instructions in a `GLCompute` SPIR-V module.
///
/// Returns `(quad_swaps_rewritten, shuffle_xors_rewritten)`. If both are zero,
/// `words` is left byte-for-byte unchanged.
pub(crate) fn rewrite_counts(words: &mut Vec<u32>) -> (usize, usize) {
    let Some(idx) = ModuleIndex::parse(words) else {
        return (0, 0);
    };
    if !idx.is_compute_only {
        return (0, 0);
    }
    let Some(u32_ty) = idx.u32_ty else {
        return (0, 0);
    };

    let mut bound = words[3];
    let mut new_consts: BTreeMap<u32, u32> = BTreeMap::new(); // val -> new id
    let mut get_u32_const = |val: u32| -> u32 {
        if let Some(&id) = idx.u32_consts.get(&val) {
            return id;
        }
        *new_consts.entry(val).or_insert_with(|| {
            let id = bound;
            bound += 1;
            id
        })
    };

    let mut replacements: HashMap<usize, [u32; 6]> = HashMap::new();
    let mut n_quad = 0usize;
    let mut n_xor = 0usize;

    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if op == OP_GROUP_NON_UNIFORM_SHUFFLE
            && wc == 6
            && idx.const_int32(words[i + 3]) == Some(SCOPE_SUBGROUP)
            && let Some(rw) = idx.match_shuffle_index(words[i + 5])
        {
            let (new_op, arg_id) = match rw {
                ShuffleRewrite::QuadSwap(dir) => {
                    n_quad += 1;
                    (OP_GROUP_NON_UNIFORM_QUAD_SWAP, get_u32_const(dir))
                }
                ShuffleRewrite::ShuffleXor(mask) => {
                    n_xor += 1;
                    (OP_GROUP_NON_UNIFORM_SHUFFLE_XOR, get_u32_const(mask))
                }
            };
            replacements.insert(
                i,
                [
                    (6u32 << 16) | u32::from(new_op),
                    words[i + 1],
                    words[i + 2],
                    words[i + 3],
                    words[i + 4],
                    arg_id,
                ],
            );
        }
        i += wc;
    }

    if n_quad == 0 && n_xor == 0 {
        return (0, 0);
    }

    let need_quad_cap = n_quad > 0 && !idx.caps.contains(&CAP_GROUP_NON_UNIFORM_QUAD);
    let need_shuffle_cap = n_xor > 0 && !idx.caps.contains(&CAP_GROUP_NON_UNIFORM_SHUFFLE);

    let mut out = Vec::with_capacity(
        words.len()
            + usize::from(need_quad_cap) * 2
            + usize::from(need_shuffle_cap) * 2
            + new_consts.len() * 4,
    );
    out.extend_from_slice(&words[..5]);
    out[3] = bound;

    let mut caps_done = !(need_quad_cap || need_shuffle_cap);
    let mut consts_done = new_consts.is_empty();

    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if !caps_done && op != OP_CAPABILITY {
            if need_quad_cap {
                out.push((2u32 << 16) | u32::from(OP_CAPABILITY));
                out.push(CAP_GROUP_NON_UNIFORM_QUAD);
            }
            if need_shuffle_cap {
                out.push((2u32 << 16) | u32::from(OP_CAPABILITY));
                out.push(CAP_GROUP_NON_UNIFORM_SHUFFLE);
            }
            caps_done = true;
        }
        if !consts_done && op == OP_FUNCTION {
            for (&val, &cid) in &new_consts {
                out.push((4u32 << 16) | u32::from(OP_CONSTANT));
                out.push(u32_ty);
                out.push(cid);
                out.push(val);
            }
            consts_done = true;
        }
        if let Some(rep) = replacements.get(&i) {
            out.extend_from_slice(rep);
        } else {
            out.extend_from_slice(&words[i..i + wc]);
        }
        i += wc;
    }

    *words = out;
    (n_quad, n_xor)
}

/// Rewrites proven quad-exchange and intra-half XOR shuffles in place; returns
/// total rewritten sites (`0` leaves `words` byte-for-byte identical).
pub(super) fn rewrite(words: &mut Vec<u32>) -> usize {
    let (q, x) = rewrite_counts(words);
    q + x
}

#[cfg(test)]
mod tests {
    use super::*;

    fn emit(out: &mut Vec<u32>, op: u16, ops: &[u32]) {
        out.push((((ops.len() + 1) as u32) << 16) | u32::from(op));
        out.extend_from_slice(ops);
    }

    fn spirv_val(words: &[u32]) {
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for &w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let tmp = std::env::temp_dir().join(format!(
            "ow_qso_{}_{}.spv",
            std::process::id(),
            words.len()
        ));
        std::fs::write(&tmp, &bytes).expect("write temp spv");
        let out = std::process::Command::new("spirv-val")
            .args(["--target-env", "vulkan1.2", "--skip-block-layout"])
            .arg(&tmp)
            .output()
            .expect("run spirv-val");
        let _ = std::fs::remove_file(&tmp);
        assert!(
            out.status.success(),
            "spirv-val failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    /// Builds a minimal valid SPIR-V module exercising a single `OpGroupNonUniformShuffle`
    /// with customizable execution model, scope, and lane-index construction.
    fn build_synthetic_module(
        exec_model: u32,
        scope_val: u32,
        mode: &str,
    ) -> Vec<u32> {
        // IDs:
        // 1: void, 2: fn(), 3: u32, 4: ptr_in_u32, 5: var_lane, 6: entry
        // 7: c_scope, 8: c_3, 9: c_1, 10: c_mask_fc, 11: c_3f, 12: c_lut_or_k, 13: c_7, 14: c_0
        // 15: label, 16..: body
        let mut w = vec![0x0723_0203, 0x0001_0300, 0, 40, 0];
        emit(&mut w, OP_CAPABILITY, &[1]); // Shader
        emit(&mut w, OP_CAPABILITY, &[61]); // GroupNonUniform
        emit(&mut w, OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM_SHUFFLE]);
        emit(&mut w, 14, &[0, 1]); // OpMemoryModel Logical GLSL450
        emit(&mut w, OP_ENTRY_POINT, &[exec_model, 6, 0x6E69_616D, 0, 5]); // "main"
        if exec_model == EXEC_MODEL_GL_COMPUTE {
            emit(&mut w, 16, &[6, 17, 8, 4, 1]); // LocalSize 8 4 1
        } else {
            emit(&mut w, 16, &[6, 7]); // OriginUpperLeft
        }
        emit(&mut w, OP_DECORATE, &[5, DECORATION_BUILT_IN, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID]);

        emit(&mut w, 19, &[1]); // OpTypeVoid
        emit(&mut w, 33, &[2, 1]); // OpTypeFunction
        emit(&mut w, OP_TYPE_INT, &[3, 32, 0]); // u32
        emit(&mut w, 32, &[4, 1, 3]); // OpTypePointer Input u32
        emit(&mut w, 59, &[4, 5, 1]); // OpVariable Input
        emit(&mut w, OP_CONSTANT, &[3, 7, scope_val]);
        emit(&mut w, OP_CONSTANT, &[3, 8, 3]);
        emit(&mut w, OP_CONSTANT, &[3, 9, 1]);
        emit(&mut w, OP_CONSTANT, &[3, 10, 0xFFFF_FFFC]);
        emit(&mut w, OP_CONSTANT, &[3, 11, 0x3F]);
        let lut_or_k = match mode {
            "lut_h" => LUT_QUAD_HORIZONTAL,
            "lut_v" => LUT_QUAD_VERTICAL,
            "lut_d" => LUT_QUAD_DIAGONAL,
            "lut_bad" => 0xAA,
            "xor_7" => 7,
            "xor_15" => 15,
            "xor_1" => 1,
            "xor_32" => 32,
            "xor_0" => 0,
            "bad_shift" => LUT_QUAD_HORIZONTAL,
            _ => 0,
        };
        emit(&mut w, OP_CONSTANT, &[3, 12, lut_or_k]);
        emit(&mut w, OP_CONSTANT, &[3, 13, 7]);
        emit(&mut w, OP_CONSTANT, &[3, 14, 0]);
        emit(&mut w, OP_CONSTANT, &[3, 16, 0xFFFF_FFFF]);
        emit(&mut w, OP_CONSTANT, &[3, 17, 0x20]);
        emit(&mut w, OP_CONSTANT, &[3, 18, 0x1F]);
        emit(&mut w, OP_CONSTANT, &[3, 19, 8]);

        emit(&mut w, OP_FUNCTION, &[1, 6, 0, 2]);
        emit(&mut w, 248, &[15]); // OpLabel
        emit(&mut w, OP_LOAD, &[3, 20, 5]); // %20 = lane

        let idx_id = match mode {
            "lut_h" | "lut_v" | "lut_d" | "lut_bad" => {
                emit(&mut w, OP_BITWISE_AND, &[3, 21, 20, 10]); // lane & ~3
                emit(&mut w, OP_BITWISE_AND, &[3, 22, 20, 8]);  // lane & 3
                emit(&mut w, OP_SHIFT_LEFT_LOGICAL, &[3, 23, 22, 9]); // (lane & 3) << 1
                emit(&mut w, OP_SHIFT_RIGHT_LOGICAL, &[3, 24, 12, 23]); // LUT >> shift
                emit(&mut w, OP_BITWISE_AND, &[3, 25, 24, 8]); // & 3
                emit(&mut w, OP_BITWISE_OR, &[3, 26, 21, 25]);
                emit(&mut w, OP_BITWISE_AND, &[3, 27, 26, 11]); // & 63
                27
            }
            "bad_shift" => {
                // Uses (lane & 7) instead of (lane & 3) — MUST be rejected!
                emit(&mut w, OP_BITWISE_AND, &[3, 21, 20, 10]);
                emit(&mut w, OP_BITWISE_AND, &[3, 22, 20, 13]); // lane & 7!
                emit(&mut w, OP_SHIFT_LEFT_LOGICAL, &[3, 23, 22, 9]);
                emit(&mut w, OP_SHIFT_RIGHT_LOGICAL, &[3, 24, 12, 23]);
                emit(&mut w, OP_BITWISE_AND, &[3, 25, 24, 8]);
                emit(&mut w, OP_BITWISE_OR, &[3, 26, 21, 25]);
                emit(&mut w, OP_BITWISE_AND, &[3, 27, 26, 11]);
                27
            }
            "xor_7" | "xor_15" | "xor_1" | "xor_32" | "xor_0" => {
                emit(&mut w, OP_BITWISE_XOR, &[3, 21, 20, 12]);
                emit(&mut w, OP_BITWISE_AND, &[3, 22, 21, 11]);
                22
            }
            "xor_or_identity" => {
                // 2f03a2df pattern: Xor(Or(And(lane, 0xffffffff), 0), 8)
                emit(&mut w, OP_BITWISE_AND, &[3, 21, 20, 16]);
                emit(&mut w, OP_BITWISE_OR, &[3, 22, 21, 14]);
                emit(&mut w, OP_BITWISE_XOR, &[3, 23, 22, 19]);
                23
            }
            "pack64_half_shuffle" => {
                // pack64 half-wave shuffle: Or(And(lane, 0x20), And(const, 0x1F)) -> untouched
                emit(&mut w, OP_BITWISE_AND, &[3, 21, 20, 17]);
                emit(&mut w, OP_BITWISE_AND, &[3, 22, 13, 18]);
                emit(&mut w, OP_BITWISE_OR, &[3, 23, 21, 22]);
                23
            }
            _ => 20,
        };
        emit(&mut w, OP_GROUP_NON_UNIFORM_SHUFFLE, &[3, 30, 7, 20, idx_id]);
        emit(&mut w, 253, &[]); // OpReturn
        emit(&mut w, 56, &[]);  // OpFunctionEnd
        w
    }

    #[test]
    fn lane_math_exhaustive_64_lanes_and_pack64_half_isolation() {
        for lane in 0u32..64 {
            let eval_lut = |lut: u32| ((lane & 0xFFFF_FFFC) | ((lut >> ((lane & 3) << 1)) & 3)) & 0x3F;
            assert_eq!(eval_lut(LUT_QUAD_HORIZONTAL), lane ^ 1);
            assert_eq!(eval_lut(LUT_QUAD_VERTICAL), lane ^ 2);
            assert_eq!(eval_lut(LUT_QUAD_DIAGONAL), lane ^ 3);
            for d in 1u32..=3 {
                assert_eq!((lane ^ d) / 4, lane / 4, "quad swap must stay inside 4-lane quad");
                assert_eq!((lane ^ d) / 32, lane / 32, "quad swap must stay inside 32-lane half");
            }
            for k in 1u32..=31 {
                let dst = lane ^ k;
                assert_eq!(dst & 0x3F, dst, "& 0x3F must be identity for lane < 64, k < 32");
                assert_eq!(dst / 32, lane / 32, "ShuffleXor(k={k}) must never cross pack64 half");
            }
            assert_ne!((lane ^ 32) / 32, lane / 32, "k=32 crosses pack64 halves and must be rejected");
        }
    }

    #[test]
    fn positive_and_negative_guards_with_spirv_val() {
        // Positive cases
        for (mode, exp_q, exp_x) in [
            ("lut_h", 1, 0),
            ("lut_v", 1, 0),
            ("lut_d", 1, 0),
            ("xor_1", 1, 0),
            ("xor_7", 0, 1),
            ("xor_15", 0, 1),
            ("xor_or_identity", 0, 1),
        ] {
            let mut w = build_synthetic_module(EXEC_MODEL_GL_COMPUTE, SCOPE_SUBGROUP, mode);
            spirv_val(&w);
            assert_eq!(rewrite_counts(&mut w), (exp_q, exp_x), "mode={mode}");
            spirv_val(&w);
        }

        // Negative cases: MUST be byte-for-byte untouched
        let negatives = [
            (4u32, SCOPE_SUBGROUP, "lut_h"),              // Fragment (helper lanes!)
            (EXEC_MODEL_GL_COMPUTE, 2, "lut_h"),          // Non-Subgroup scope (Workgroup=2)
            (EXEC_MODEL_GL_COMPUTE, SCOPE_SUBGROUP, "lut_bad"),
            (EXEC_MODEL_GL_COMPUTE, SCOPE_SUBGROUP, "bad_shift"),
            (EXEC_MODEL_GL_COMPUTE, SCOPE_SUBGROUP, "xor_32"), // crosses pack64 half!
            (EXEC_MODEL_GL_COMPUTE, SCOPE_SUBGROUP, "xor_0"),
            (EXEC_MODEL_GL_COMPUTE, SCOPE_SUBGROUP, "pack64_half_shuffle"),
            (EXEC_MODEL_GL_COMPUTE, SCOPE_SUBGROUP, "dynamic"),
        ];
        for (model, scope, mode) in negatives {
            let orig = build_synthetic_module(model, scope, mode);
            let mut w = orig.clone();
            assert_eq!(rewrite_counts(&mut w), (0, 0), "should reject model={model} scope={scope} mode={mode}");
            assert_eq!(w, orig, "rejected module must remain byte-for-byte identical");
        }
    }

    /// Builds a valid `8x4x1` compute SPIR-V module with `WorkgroupId`,
    /// `LocalInvocationId`, and a 32-word `PushConstant` block so `pack64::rewrite`
    /// can pack it as two 32-lane halves in one wave64 before `quad_shuffle_opt`.
    fn build_pack64_ready_module(mode: &str) -> Vec<u32> {
        let mut w = vec![0x0723_0203, 0x0001_0500, 0, 80, 0];
        emit(&mut w, OP_CAPABILITY, &[1]); // Shader
        emit(&mut w, OP_CAPABILITY, &[11]); // Int64
        emit(&mut w, OP_CAPABILITY, &[61]); // GroupNonUniform
        emit(&mut w, OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM_SHUFFLE]);
        emit(&mut w, OP_CAPABILITY, &[5347]); // PhysicalStorageBufferAddresses
        // OpExtInstImport %50 "GLSL.std.450"
        emit(&mut w, 11, &[50, 0x4C53_4C47, 0x6474_732E, 0x3035_342E, 0]);
        emit(&mut w, 14, &[5348, 1]); // PhysicalStorageBuffer64 GLSL450
        emit(&mut w, OP_ENTRY_POINT, &[EXEC_MODEL_GL_COMPUTE, 6, 0x6E69_616D, 0, 5, 55, 56, 61]);
        emit(&mut w, 16, &[6, 17, 8, 4, 1]); // LocalSize 8 4 1
        emit(&mut w, OP_DECORATE, &[5, DECORATION_BUILT_IN, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID]);
        emit(&mut w, OP_DECORATE, &[55, DECORATION_BUILT_IN, 26]); // WorkgroupId
        emit(&mut w, OP_DECORATE, &[56, DECORATION_BUILT_IN, 27]); // LocalInvocationId
        emit(&mut w, OP_DECORATE, &[58, 6, 4]); // ArrayStride 4
        emit(&mut w, OP_DECORATE, &[59, 2]); // Block
        emit(&mut w, 72, &[59, 0, 35, 0]); // MemberDecorate Offset 0

        emit(&mut w, 19, &[1]); // void
        emit(&mut w, 20, &[53]); // bool
        emit(&mut w, 33, &[2, 1]); // fn()
        emit(&mut w, OP_TYPE_INT, &[3, 32, 0]); // u32
        emit(&mut w, 23, &[51, 3, 3]); // uvec3
        emit(&mut w, 32, &[4, 1, 3]); // ptr Input u32
        emit(&mut w, 32, &[52, 1, 51]); // ptr Input uvec3
        emit(&mut w, 32, &[54, 9, 3]); // ptr PushConstant u32
        emit(&mut w, OP_CONSTANT, &[3, 57, 32]); // 32
        emit(&mut w, 28, &[58, 3, 57]); // [u32; 32]
        emit(&mut w, 30, &[59, 58]); // struct Push { [u32; 32] }
        emit(&mut w, 32, &[60, 9, 59]); // ptr PushConstant Push
        emit(&mut w, 59, &[4, 5, 1]);   // var lane
        emit(&mut w, 59, &[52, 55, 1]); // var WorkgroupId
        emit(&mut w, 59, &[52, 56, 1]); // var LocalInvocationId
        emit(&mut w, 59, &[60, 61, 9]); // var PushConstant

        emit(&mut w, OP_CONSTANT, &[3, 7, SCOPE_SUBGROUP]);
        emit(&mut w, OP_CONSTANT, &[3, 8, 3]);
        emit(&mut w, OP_CONSTANT, &[3, 9, 1]);
        emit(&mut w, OP_CONSTANT, &[3, 10, 0xFFFF_FFFC]);
        emit(&mut w, OP_CONSTANT, &[3, 11, 0x3F]);
        let lut_or_k = if mode == "lut_h" { LUT_QUAD_HORIZONTAL } else { 15 };
        emit(&mut w, OP_CONSTANT, &[3, 12, lut_or_k]);

        emit(&mut w, OP_FUNCTION, &[1, 6, 0, 2]);
        emit(&mut w, 248, &[15]); // entry label
        emit(&mut w, 249, &[16]); // OpBranch %16 (pack64 inserts odd-group guard at entry branch)
        emit(&mut w, 248, &[16]); // body label
        emit(&mut w, OP_LOAD, &[3, 20, 5]);
        emit(&mut w, OP_LOAD, &[51, 62, 55]);
        emit(&mut w, 81, &[3, 64, 62, 0]); // OpCompositeExtract WorkgroupId.x
        emit(&mut w, OP_LOAD, &[51, 63, 56]);
        let idx_id = if mode == "lut_h" {
            emit(&mut w, OP_BITWISE_AND, &[3, 21, 20, 10]);
            emit(&mut w, OP_BITWISE_AND, &[3, 22, 20, 8]);
            emit(&mut w, OP_SHIFT_LEFT_LOGICAL, &[3, 23, 22, 9]);
            emit(&mut w, OP_SHIFT_RIGHT_LOGICAL, &[3, 24, 12, 23]);
            emit(&mut w, OP_BITWISE_AND, &[3, 25, 24, 8]);
            emit(&mut w, OP_BITWISE_OR, &[3, 26, 21, 25]);
            emit(&mut w, OP_BITWISE_AND, &[3, 27, 26, 11]);
            27
        } else {
            emit(&mut w, OP_BITWISE_XOR, &[3, 21, 20, 12]);
            emit(&mut w, OP_BITWISE_AND, &[3, 22, 21, 11]);
            22
        };
        emit(&mut w, OP_GROUP_NON_UNIFORM_SHUFFLE, &[3, 30, 7, 20, idx_id]);
        emit(&mut w, 253, &[]);
        emit(&mut w, 56, &[]);
        w
    }

    #[test]
    fn pack64_then_quad_shuffle_opt_valid_and_half_isolated() {
        for (mode, exp) in [("lut_h", (1, 0)), ("xor_15", (0, 1))] {
            let w = build_pack64_ready_module(mode);
            spirv_val(&w);
            let packed = crate::direct::pack64::rewrite(&w)
                .unwrap_or_else(|e| panic!("pack64 failed on {mode}: {e}"));
            spirv_val(&packed);
            let mut opt = packed.clone();
            let got = rewrite_counts(&mut opt);
            assert_eq!(got, exp, "pack64 + quad_shuffle_opt mismatch on {mode}");
            spirv_val(&opt);
        }
    }

    #[test]
    fn real_owc_quad_shuffle_pass_spirv_val() {
        let dir = std::env::var_os("OLDWOLF_SHADER_CACHE_DIR")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var_os("LOCALAPPDATA").map(|la| {
                    std::path::PathBuf::from(la)
                        .join(r"RpfViewer\paket-dev238\GoldWolf\data\shaders\native")
                })
            });
        let Some(dir) = dir.filter(|d| d.is_dir()) else {
            return;
        };
        let find = |prefix: &str| -> Option<std::path::PathBuf> {
            let mut matches: Vec<_> = std::fs::read_dir(&dir)
                .ok()?
                .flatten()
                .filter(|e| {
                    let s = e.file_name();
                    let s = s.to_string_lossy();
                    s.starts_with(prefix) && s.contains(".clean4-") && s.ends_with(".owc")
                })
                .map(|e| e.path())
                .collect();
            matches.sort();
            matches.pop()
        };
        let extract = |path: &std::path::Path| -> Vec<u32> {
            let data = std::fs::read(path).expect("read owc");
            let at = data
                .windows(4)
                .position(|w| w == [0x03, 0x02, 0x23, 0x07])
                .expect("spv magic");
            let tail = &data[at..];
            tail[..(tail.len() / 4) * 4]
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };

        let cases: &[(&str, usize, usize)] = &[
            ("e2ba7256e1b8061e", 42, 40),
            ("8c13d0440f18e5c9", 6, 6),
            ("9806f617855b4a97", 21, 0),
            ("2f03a2df10503cef", 6, 9),
            ("6d7fe7745ab9c6d8", 0, 2),
            ("03447d6560cfe6c3", 2, 0),
            ("d97ed0ffcb095ec1", 0, 0), // constant broadcasts only -> untouched
        ];
        let slots = crate::direct::bindless::CANONICAL_VIEWS;
        let samplers = crate::direct::bindless::SAMPLER_SLOTS;
        let const_samplers = crate::direct::bindless::CONSTANT_SAMPLERS;

        for &(h16, exp_q, exp_x) in cases {
            let Some(path) = find(h16) else { continue };
            let raw = extract(&path);
            let mut w = raw.clone();
            let (q, x) = rewrite_counts(&mut w);
            assert_eq!((q, x), (exp_q, exp_x), "{h16}: unexpected rewrite counts");
            if exp_q == 0 && exp_x == 0 {
                assert_eq!(w, raw, "{h16}: unmatched shader must stay byte-for-byte identical");
            } else {
                spirv_val(&w);
                // Also verify composition with BOUND_BASE_CLAMP (live order in build_variant)
                let _ = crate::buffer_views::bound_base_clamp_tables(
                    &mut w,
                    slots,
                    samplers,
                    const_samplers,
                    true,
                );
                spirv_val(&w);
            }
        }
    }
}
