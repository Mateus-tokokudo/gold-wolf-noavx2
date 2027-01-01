//! General, strictly bit-exact SPIR-V VGPR-pressure reduction pass (`vgpr_opt`).
//!
//! Operates directly on SPIR-V words in `direct/` (never touching `spirv/` or
//! `victory-shader/`, preserving shader translation stamps).
//!
//! Passes (all 100% bit-exact, NaN/signed-zero preserving, zero FP16, never
//! duplicating or adding `OpImage*` ops):
//!
//! 1. **Exact `OpBitcast` round-trip & `OpCopyObject` collapse** (preserving
//!    `NonUniform` decoration parity).
//! 2. **Monotonic pressure-aware Sink-to-Use** (inter-block dominator-tree LCA
//!    + intra-block sinking for pure ALU and provably read-only `OpLoad`s:
//!    `PushConstant`, `Input`, `UniformConstant`, and `StorageBuffer` bindings
//!    with zero writes/atomics in a barrier-free shader without BDA).
//!    - Loop-depth guarded: never sinks an instruction into a deeper natural loop.
//!    - Monotonic VGPR/SGPR guard: `newly_extended_operands <= result_width`
//!      (counting `OpTypeBool` as cost 1 so SGPR wave-masks are never stretched
//!      in SGPR-starved shaders).
//!    - Respects `OpPhi` predecessor-edge semantics.
//! 3. **Long-span cheap 1-cycle rematerialization**: clones cheap 1-cycle pure
//!    ALU (`span >= 150`, `2 <= uses <= 8`, no `OpPhi` uses, loop-depth guarded)
//!    only when every function-body SSA operand is already live at or past the
//!    last use (zero operand live-range extension).
//! 4. **Read-only `StorageBuffer` load-cluster splitting**: splits long-gap
//!    (`>= 400` insts) read-only `StorageBuffer` loads into per-cluster loads
//!    (loop-depth guarded, cloning `OpAccessChain`) to shorten multi-thousand
//!    instruction live ranges without adding any texture fetches.
//! 5. **Iterative pure DCE** + orphan `OpName` / `OpDecorate` cleanup.
//!
//! Also hosts the card-proven 13-fetch bit-exact `7dc3d9d5da33c639` (`pack64`)
//! override gated behind the live `GPU_SHADER_OPT` switch (default OFF).

use std::collections::{HashMap, HashSet};

const SPIRV_MAGIC: u32 = 0x0723_0203;
const CAP_FLOAT16: u32 = 9;
const STORAGE_CLASS_UNIFORM_CONSTANT: u32 = 0;
const STORAGE_CLASS_INPUT: u32 = 1;
const STORAGE_CLASS_PUSH_CONSTANT: u32 = 9;
const STORAGE_CLASS_STORAGE_BUFFER: u32 = 12;
const STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_NON_UNIFORM: u32 = 5300;
const MEM_VOLATILE_OR_VISIBLE: u32 = 0x1 | 0x40;

const OP_NOP: u16 = 0;
const OP_UNDEF: u16 = 1;
const OP_NAME: u16 = 5;
const OP_MEMBER_NAME: u16 = 6;
const OP_LINE: u16 = 8;
const OP_EXT_INST_IMPORT: u16 = 11;
const OP_EXT_INST: u16 = 12;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_POINTER: u16 = 32;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_PARAMETER: u16 = 55;
const OP_FUNCTION_END: u16 = 56;
const OP_FUNCTION_CALL: u16 = 57;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_COPY_MEMORY: u16 = 63;
const OP_COPY_MEMORY_SIZED: u16 = 64;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u16 = 66;
const OP_PTR_ACCESS_CHAIN: u16 = 67;
const OP_ARRAY_LENGTH: u16 = 68;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_VECTOR_EXTRACT_DYNAMIC: u16 = 77;
const OP_VECTOR_INSERT_DYNAMIC: u16 = 78;
const OP_VECTOR_SHUFFLE: u16 = 79;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_COMPOSITE_INSERT: u16 = 82;
const OP_COPY_OBJECT: u16 = 83;
const OP_TRANSPOSE: u16 = 84;
const OP_SAMPLED_IMAGE: u16 = 86;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
const OP_IMAGE_SAMPLE_PROJ_IMPLICIT_LOD: u16 = 91;
const OP_IMAGE_SAMPLE_PROJ_EXPLICIT_LOD: u16 = 92;
const OP_IMAGE_SAMPLE_PROJ_DREF_IMPLICIT_LOD: u16 = 93;
const OP_IMAGE_SAMPLE_PROJ_DREF_EXPLICIT_LOD: u16 = 94;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_GATHER: u16 = 96;
const OP_IMAGE_DREF_GATHER: u16 = 97;
const OP_IMAGE_READ: u16 = 98;
const OP_IMAGE_WRITE: u16 = 99;
const OP_IMAGE: u16 = 100;
const OP_IMAGE_QUERY_FORMAT: u16 = 101;
const OP_IMAGE_QUERY_ORDER: u16 = 102;
const OP_IMAGE_QUERY_SIZE_LOD: u16 = 103;
const OP_IMAGE_QUERY_SIZE: u16 = 104;
const OP_IMAGE_QUERY_LOD: u16 = 105;
const OP_IMAGE_QUERY_LEVELS: u16 = 106;
const OP_IMAGE_QUERY_SAMPLES: u16 = 107;
const OP_CONVERT_F_TO_U: u16 = 109;
const OP_CONVERT_F_TO_S: u16 = 110;
const OP_CONVERT_S_TO_F: u16 = 111;
const OP_CONVERT_U_TO_F: u16 = 112;
const OP_U_CONVERT: u16 = 113;
const OP_S_CONVERT: u16 = 114;
const OP_F_CONVERT: u16 = 115;
const OP_QUANTIZE_TO_F16: u16 = 116;
const OP_CONVERT_PTR_TO_U: u16 = 117;
const OP_CONVERT_U_TO_PTR: u16 = 120;
const OP_BITCAST: u16 = 124;
const OP_S_NEGATE: u16 = 126;
const OP_F_NEGATE: u16 = 127;
const OP_I_ADD: u16 = 128;
const OP_F_ADD: u16 = 129;
const OP_I_SUB: u16 = 130;
const OP_F_SUB: u16 = 131;
const OP_I_MUL: u16 = 132;
const OP_F_MUL: u16 = 133;
const OP_U_DIV: u16 = 134;
const OP_S_DIV: u16 = 135;
const OP_F_DIV: u16 = 136;
const OP_U_MOD: u16 = 137;
const OP_S_REM: u16 = 138;
const OP_S_MOD: u16 = 139;
const OP_F_REM: u16 = 140;
const OP_F_MOD: u16 = 141;
const OP_VECTOR_TIMES_SCALAR: u16 = 142;
const OP_DOT: u16 = 148;
const OP_I_ADD_CARRY: u16 = 149;
const OP_I_SUB_BORROW: u16 = 150;
const OP_U_MUL_EXTENDED: u16 = 151;
const OP_S_MUL_EXTENDED: u16 = 152;
const OP_ANY: u16 = 154;
const OP_ALL: u16 = 155;
const OP_IS_NAN: u16 = 156;
const OP_IS_INF: u16 = 157;
const OP_LOGICAL_EQUAL: u16 = 164;
const OP_LOGICAL_NOT_EQUAL: u16 = 165;
const OP_LOGICAL_OR: u16 = 166;
const OP_LOGICAL_AND: u16 = 167;
const OP_LOGICAL_NOT: u16 = 168;
const OP_SELECT: u16 = 169;
const OP_I_EQUAL: u16 = 170;
const OP_I_NOT_EQUAL: u16 = 171;
const OP_U_GREATER_THAN: u16 = 172;
const OP_S_GREATER_THAN: u16 = 173;
const OP_U_GREATER_THAN_EQUAL: u16 = 174;
const OP_S_GREATER_THAN_EQUAL: u16 = 175;
const OP_U_LESS_THAN: u16 = 176;
const OP_S_LESS_THAN: u16 = 177;
const OP_U_LESS_THAN_EQUAL: u16 = 178;
const OP_S_LESS_THAN_EQUAL: u16 = 179;
const OP_F_ORD_EQUAL: u16 = 180;
const OP_F_UNORD_EQUAL: u16 = 181;
const OP_F_ORD_NOT_EQUAL: u16 = 182;
const OP_F_UNORD_NOT_EQUAL: u16 = 183;
const OP_F_ORD_LESS_THAN: u16 = 184;
const OP_F_UNORD_LESS_THAN: u16 = 185;
const OP_F_ORD_GREATER_THAN: u16 = 186;
const OP_F_UNORD_GREATER_THAN: u16 = 187;
const OP_F_ORD_LESS_THAN_EQUAL: u16 = 188;
const OP_F_UNORD_LESS_THAN_EQUAL: u16 = 189;
const OP_F_ORD_GREATER_THAN_EQUAL: u16 = 190;
const OP_F_UNORD_GREATER_THAN_EQUAL: u16 = 191;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_XOR: u16 = 198;
const OP_BITWISE_AND: u16 = 199;
const OP_NOT: u16 = 200;
const OP_BIT_FIELD_INSERT: u16 = 201;
const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
const OP_BIT_FIELD_U_EXTRACT: u16 = 203;
const OP_BIT_REVERSE: u16 = 204;
const OP_BIT_COUNT: u16 = 205;
const OP_DPDX: u16 = 207;
const OP_DPDY: u16 = 208;
const OP_FWIDTH: u16 = 209;
const OP_DPDX_FINE: u16 = 210;
const OP_DPDY_FINE: u16 = 211;
const OP_FWIDTH_FINE: u16 = 212;
const OP_DPDX_COARSE: u16 = 213;
const OP_DPDY_COARSE: u16 = 214;
const OP_FWIDTH_COARSE: u16 = 215;
const OP_EMIT_VERTEX: u16 = 218;
const OP_END_PRIMITIVE: u16 = 219;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_MEMORY_BARRIER: u16 = 225;
const OP_ATOMIC_LOAD: u16 = 227;
const OP_ATOMIC_STORE: u16 = 228;
const OP_ATOMIC_EXCHANGE: u16 = 229;
const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
const OP_ATOMIC_I_INCREMENT: u16 = 232;
const OP_ATOMIC_I_DECREMENT: u16 = 233;
const OP_ATOMIC_I_ADD: u16 = 234;
const OP_ATOMIC_I_SUB: u16 = 235;
const OP_ATOMIC_S_MIN: u16 = 236;
const OP_ATOMIC_U_MIN: u16 = 237;
const OP_ATOMIC_S_MAX: u16 = 238;
const OP_ATOMIC_U_MAX: u16 = 239;
const OP_ATOMIC_AND: u16 = 240;
const OP_ATOMIC_OR: u16 = 241;
const OP_ATOMIC_XOR: u16 = 242;
const OP_PHI: u16 = 245;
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
const OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD: u16 = 305;
const OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD: u16 = 306;
const OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 307;
const OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 308;
const OP_IMAGE_SPARSE_FETCH: u16 = 313;
const OP_IMAGE_SPARSE_GATHER: u16 = 314;
const OP_IMAGE_SPARSE_DREF_GATHER: u16 = 315;
const OP_IMAGE_SPARSE_TEXELS_RESIDENT: u16 = 316;
const OP_NO_LINE: u16 = 317;
const OP_IMAGE_SPARSE_READ: u16 = 320;
const OP_GROUP_NON_UNIFORM_ELECT: u16 = 333;
const OP_GROUP_NON_UNIFORM_ALL: u16 = 334;
const OP_GROUP_NON_UNIFORM_ANY: u16 = 335;
const OP_GROUP_NON_UNIFORM_ALL_EQUAL: u16 = 336;
const OP_GROUP_NON_UNIFORM_BROADCAST: u16 = 337;
const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_INVERSE_BALLOT: u16 = 340;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT: u16 = 341;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
const OP_GROUP_NON_UNIFORM_BALLOT_FIND_LSB: u16 = 343;
const OP_GROUP_NON_UNIFORM_BALLOT_FIND_MSB: u16 = 344;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_GROUP_NON_UNIFORM_SHUFFLE_XOR: u16 = 346;
const OP_GROUP_NON_UNIFORM_SHUFFLE_UP: u16 = 347;
const OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN: u16 = 348;
const OP_GROUP_NON_UNIFORM_I_ADD: u16 = 349;
const OP_GROUP_NON_UNIFORM_F_ADD: u16 = 350;
const OP_GROUP_NON_UNIFORM_I_MUL: u16 = 351;
const OP_GROUP_NON_UNIFORM_F_MUL: u16 = 352;
const OP_GROUP_NON_UNIFORM_S_MIN: u16 = 353;
const OP_GROUP_NON_UNIFORM_U_MIN: u16 = 354;
const OP_GROUP_NON_UNIFORM_F_MIN: u16 = 355;
const OP_GROUP_NON_UNIFORM_S_MAX: u16 = 356;
const OP_GROUP_NON_UNIFORM_U_MAX: u16 = 357;
const OP_GROUP_NON_UNIFORM_F_MAX: u16 = 358;
const OP_GROUP_NON_UNIFORM_BITWISE_AND: u16 = 359;
const OP_GROUP_NON_UNIFORM_BITWISE_OR: u16 = 360;
const OP_GROUP_NON_UNIFORM_BITWISE_XOR: u16 = 361;
const OP_GROUP_NON_UNIFORM_LOGICAL_AND: u16 = 362;
const OP_GROUP_NON_UNIFORM_LOGICAL_OR: u16 = 363;
const OP_GROUP_NON_UNIFORM_LOGICAL_XOR: u16 = 364;
const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;
const OP_TERMINATE_INVOCATION: u16 = 4416;
const OP_DEMOTE_TO_HELPER_INVOCATION: u16 = 5380;
const OP_IS_HELPER_INVOCATION_EXT: u16 = 5381;

/// Card-proven 13-fetch bit-exact `7dc3d9d5da33c639` (`pack64`) SPIR-V.
/// Verified on RX 580 with game-matched `uses-492` formats:
/// - VGPR 79 -> 62, waves/SIMD 3 -> 4, scratch 0 -> 0
/// - `OpImageFetch` 13 == 13, `OpImageGather` 15 == 15, `OpImageSample` 1 == 1
/// - 0 byte diffs across all 11 outputs; +5.21% / +5.27% ABBA speedup.
pub(crate) const HANDOPT_7DC3_PACK64_SPV: &[u8] =
    include_bytes!("fixtures/7dc3d9d5da33c639.handopt.spv");

pub(crate) const HANDOPT_7DC3_NAME: &str = "7dc3d9d5da33c639";
/// BLAKE3 hashes of verified `7dc3d9d5da33c639` `pack64` input modules
/// (`town492` clean2 pack64 and `build-243` clean4 pack64, proven semantically
/// identical to `HANDOPT_7DC3_PACK64_SPV`). Checked before substitution so any
/// unexpected translator or pack64 change safely keeps the original.
const HANDOPT_7DC3_SOURCE_PACK64_B3: &str =
    "40a5fda34e32996a616bf986f08ba99d45f7ffce874b48ee7159012ef641e7a5";
const HANDOPT_7DC3_CLEAN4_PACK64_B3: &str =
    "36f0ba58aff61349122509b41cea20b6a8b3c7c83eb0b0dc38a810359e704ee2";

/// Returns the card-proven 13-fetch bit-exact `7dc3d9d5` pack64 SPIR-V when `name`
/// and the BLAKE3 hash of `source_pack64_words` match a verified baseline exactly.
pub(crate) fn handopt_7dc3_pack64(name: &str, source_pack64_words: &[u32]) -> Option<Vec<u32>> {
    if !name.starts_with(HANDOPT_7DC3_NAME) {
        return None;
    }
    let mut hasher = blake3::Hasher::new();
    for &w in source_pack64_words {
        hasher.update(&w.to_le_bytes());
    }
    let hex = hasher.finalize().to_hex();
    if hex.as_str() != HANDOPT_7DC3_SOURCE_PACK64_B3
        && hex.as_str() != HANDOPT_7DC3_CLEAN4_PACK64_B3
    {
        return None;
    }
    if HANDOPT_7DC3_PACK64_SPV.len() < 20 || HANDOPT_7DC3_PACK64_SPV.len() % 4 != 0 {
        return None;
    }
    let words: Vec<u32> = HANDOPT_7DC3_PACK64_SPV
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    if words[0] != SPIRV_MAGIC {
        return None;
    }
    Some(words)
}

#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct VgprOptStats {
    pub(crate) bitcast_rt: usize,
    pub(crate) copy_obj: usize,
    pub(crate) sunk_blk: usize,
    pub(crate) sunk_intra: usize,
    pub(crate) remat_defs: usize,
    pub(crate) remat_clones: usize,
    pub(crate) split_loads: usize,
    pub(crate) load_clones: usize,
    pub(crate) dce: usize,
}

impl VgprOptStats {
    pub(crate) fn changed(self) -> bool {
        self.bitcast_rt > 0
            || self.copy_obj > 0
            || self.sunk_blk > 0
            || self.sunk_intra > 0
            || self.remat_defs > 0
            || self.split_loads > 0
            || self.dce > 0
    }
}

/// Counts all texture/image operations (`OpImageSample*`, `OpImageFetch`,
/// `OpImageGather`, `OpImageRead`, `OpImageWrite`, sparse variants) in a SPIR-V module.
pub(crate) fn count_image_ops(words: &[u32]) -> usize {
    if words.len() < 5 || words[0] != SPIRV_MAGIC {
        return 0;
    }
    let mut n = 0usize;
    let mut pos = 5usize;
    while pos < words.len() {
        let len = (words[pos] >> 16) as usize;
        if len == 0 || pos + len > words.len() {
            break;
        }
        let code = words[pos] as u16;
        if matches!(
            code,
            OP_IMAGE_SAMPLE_IMPLICIT_LOD
                | OP_IMAGE_SAMPLE_EXPLICIT_LOD
                | OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD
                | OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
                | OP_IMAGE_SAMPLE_PROJ_IMPLICIT_LOD
                | OP_IMAGE_SAMPLE_PROJ_EXPLICIT_LOD
                | OP_IMAGE_SAMPLE_PROJ_DREF_IMPLICIT_LOD
                | OP_IMAGE_SAMPLE_PROJ_DREF_EXPLICIT_LOD
                | OP_IMAGE_FETCH
                | OP_IMAGE_GATHER
                | OP_IMAGE_DREF_GATHER
                | OP_IMAGE_READ
                | OP_IMAGE_WRITE
                | OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD
                | OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD
                | OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD
                | OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD
                | OP_IMAGE_SPARSE_FETCH
                | OP_IMAGE_SPARSE_GATHER
                | OP_IMAGE_SPARSE_DREF_GATHER
                | OP_IMAGE_SPARSE_READ
        ) {
            n += 1;
        }
        pos += len;
    }
    n
}

/// Returns `true` if the SPIR-V module declares `OpCapability Float16`.
pub(crate) fn has_fp16_capability(words: &[u32]) -> bool {
    if words.len() < 5 || words[0] != SPIRV_MAGIC {
        return false;
    }
    let mut pos = 5usize;
    while pos < words.len() {
        let len = (words[pos] >> 16) as usize;
        if len == 0 || pos + len > words.len() {
            break;
        }
        if (words[pos] as u16) == OP_CAPABILITY && len >= 2 && words[pos + 1] == CAP_FLOAT16 {
            return true;
        }
        pos += len;
    }
    false
}

fn inst_result_id(w: &[u32]) -> Option<u32> {
    let code = w[0] as u16;
    match code {
        OP_LABEL => w.get(1).copied(),
        OP_NOP
        | OP_LINE
        | OP_NO_LINE
        | OP_FUNCTION_END
        | OP_STORE
        | OP_COPY_MEMORY
        | OP_COPY_MEMORY_SIZED
        | OP_IMAGE_WRITE
        | OP_EMIT_VERTEX
        | OP_END_PRIMITIVE
        | OP_CONTROL_BARRIER
        | OP_MEMORY_BARRIER
        | OP_ATOMIC_STORE
        | OP_LOOP_MERGE
        | OP_SELECTION_MERGE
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
        | OP_DEMOTE_TO_HELPER_INVOCATION => None,
        _ => w.get(2).copied(),
    }
}

fn visit_operand_id_indices(
    w: &[u32],
    int64_types: &HashSet<u32>,
    def_ty: &HashMap<u32, u32>,
    mut f: impl FnMut(usize),
) -> bool {
    let code = w[0] as u16;
    let n = w.len();
    match code {
        OP_NOP
        | OP_NO_LINE
        | OP_LINE
        | OP_FUNCTION_END
        | OP_LABEL
        | OP_KILL
        | OP_RETURN
        | OP_UNREACHABLE
        | OP_EMIT_VERTEX
        | OP_END_PRIMITIVE
        | OP_TERMINATE_INVOCATION
        | OP_DEMOTE_TO_HELPER_INVOCATION => true,
        OP_FUNCTION => {
            if n < 5 {
                return false;
            }
            f(4);
            true
        }
        OP_FUNCTION_PARAMETER => true,
        OP_FUNCTION_CALL => false,
        OP_VARIABLE => {
            if n >= 5 {
                f(4);
            }
            true
        }
        OP_LOAD => {
            if n < 4 {
                return false;
            }
            if n > 4 && (w[4] & !(0x01 | 0x02 | 0x04 | 0x20)) != 0 {
                return false;
            }
            f(3);
            true
        }
        OP_STORE => {
            if n < 3 {
                return false;
            }
            if n > 3 && (w[3] & !(0x01 | 0x02 | 0x04 | 0x20)) != 0 {
                return false;
            }
            f(1);
            f(2);
            true
        }
        OP_COPY_MEMORY => {
            if n < 3 {
                return false;
            }
            f(1);
            f(2);
            true
        }
        OP_COPY_MEMORY_SIZED => {
            if n < 4 {
                return false;
            }
            f(1);
            f(2);
            f(3);
            true
        }
        OP_ARRAY_LENGTH => {
            if n < 5 {
                return false;
            }
            f(3);
            true
        }
        OP_EXT_INST => {
            if n < 5 {
                return false;
            }
            f(3);
            for i in 5..n {
                f(i);
            }
            true
        }
        OP_COMPOSITE_EXTRACT => {
            if n < 4 {
                return false;
            }
            f(3);
            true
        }
        OP_COMPOSITE_INSERT | OP_VECTOR_SHUFFLE => {
            if n < 5 {
                return false;
            }
            f(3);
            f(4);
            true
        }
        OP_SELECTION_MERGE => {
            if n < 3 {
                return false;
            }
            f(1);
            true
        }
        OP_LOOP_MERGE => {
            if n < 4 {
                return false;
            }
            f(1);
            f(2);
            true
        }
        OP_BRANCH => {
            if n < 2 {
                return false;
            }
            f(1);
            true
        }
        OP_BRANCH_CONDITIONAL => {
            if n < 4 {
                return false;
            }
            f(1);
            f(2);
            f(3);
            true
        }
        OP_SWITCH => {
            if n < 3 {
                return false;
            }
            if let Some(&ty) = def_ty.get(&w[1])
                && int64_types.contains(&ty)
            {
                return false;
            }
            if (n - 3) % 2 != 0 {
                return false;
            }
            f(1);
            f(2);
            let mut k = 4;
            while k < n {
                f(k);
                k += 2;
            }
            true
        }
        OP_RETURN_VALUE => {
            if n < 2 {
                return false;
            }
            f(1);
            true
        }
        OP_LIFETIME_START | OP_LIFETIME_STOP => {
            if n < 3 {
                return false;
            }
            f(1);
            true
        }
        OP_CONTROL_BARRIER | OP_MEMORY_BARRIER | OP_ATOMIC_STORE => {
            for i in 1..n {
                f(i);
            }
            true
        }
        OP_IMAGE_SAMPLE_IMPLICIT_LOD
        | OP_IMAGE_SAMPLE_EXPLICIT_LOD
        | OP_IMAGE_SAMPLE_PROJ_IMPLICIT_LOD
        | OP_IMAGE_SAMPLE_PROJ_EXPLICIT_LOD
        | OP_IMAGE_FETCH
        | OP_IMAGE_READ
        | OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD
        | OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD
        | OP_IMAGE_SPARSE_FETCH
        | OP_IMAGE_SPARSE_READ => {
            if n < 5 {
                return false;
            }
            f(3);
            f(4);
            for i in 6..n {
                f(i);
            }
            true
        }
        OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD
        | OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
        | OP_IMAGE_SAMPLE_PROJ_DREF_IMPLICIT_LOD
        | OP_IMAGE_SAMPLE_PROJ_DREF_EXPLICIT_LOD
        | OP_IMAGE_GATHER
        | OP_IMAGE_DREF_GATHER
        | OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD
        | OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD
        | OP_IMAGE_SPARSE_GATHER
        | OP_IMAGE_SPARSE_DREF_GATHER => {
            if n < 6 {
                return false;
            }
            f(3);
            f(4);
            f(5);
            for i in 7..n {
                f(i);
            }
            true
        }
        OP_IMAGE_WRITE => {
            if n < 4 {
                return false;
            }
            f(1);
            f(2);
            f(3);
            for i in 5..n {
                f(i);
            }
            true
        }
        OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT
        | OP_GROUP_NON_UNIFORM_I_ADD
        | OP_GROUP_NON_UNIFORM_F_ADD
        | OP_GROUP_NON_UNIFORM_I_MUL
        | OP_GROUP_NON_UNIFORM_F_MUL
        | OP_GROUP_NON_UNIFORM_S_MIN
        | OP_GROUP_NON_UNIFORM_U_MIN
        | OP_GROUP_NON_UNIFORM_F_MIN
        | OP_GROUP_NON_UNIFORM_S_MAX
        | OP_GROUP_NON_UNIFORM_U_MAX
        | OP_GROUP_NON_UNIFORM_F_MAX
        | OP_GROUP_NON_UNIFORM_BITWISE_AND
        | OP_GROUP_NON_UNIFORM_BITWISE_OR
        | OP_GROUP_NON_UNIFORM_BITWISE_XOR
        | OP_GROUP_NON_UNIFORM_LOGICAL_AND
        | OP_GROUP_NON_UNIFORM_LOGICAL_OR
        | OP_GROUP_NON_UNIFORM_LOGICAL_XOR => {
            if n < 6 {
                return false;
            }
            f(3);
            for i in 5..n {
                f(i);
            }
            true
        }
        OP_UNDEF
        | OP_ACCESS_CHAIN
        | OP_IN_BOUNDS_ACCESS_CHAIN
        | OP_PTR_ACCESS_CHAIN
        | OP_VECTOR_EXTRACT_DYNAMIC
        | OP_VECTOR_INSERT_DYNAMIC
        | OP_COMPOSITE_CONSTRUCT
        | OP_COPY_OBJECT
        | OP_TRANSPOSE
        | OP_SAMPLED_IMAGE
        | OP_IMAGE
        | OP_IMAGE_QUERY_FORMAT
        | OP_IMAGE_QUERY_ORDER
        | OP_IMAGE_QUERY_SIZE_LOD
        | OP_IMAGE_QUERY_SIZE
        | OP_IMAGE_QUERY_LOD
        | OP_IMAGE_QUERY_LEVELS
        | OP_IMAGE_QUERY_SAMPLES
        | OP_CONVERT_F_TO_U
        | OP_CONVERT_F_TO_S
        | OP_CONVERT_S_TO_F
        | OP_CONVERT_U_TO_F
        | OP_U_CONVERT
        | OP_S_CONVERT
        | OP_F_CONVERT
        | OP_QUANTIZE_TO_F16
        | OP_CONVERT_PTR_TO_U
        | OP_CONVERT_U_TO_PTR
        | OP_BITCAST
        | OP_S_NEGATE
        | OP_F_NEGATE
        | OP_I_ADD
        | OP_F_ADD
        | OP_I_SUB
        | OP_F_SUB
        | OP_I_MUL
        | OP_F_MUL
        | OP_U_DIV
        | OP_S_DIV
        | OP_F_DIV
        | OP_U_MOD
        | OP_S_REM
        | OP_S_MOD
        | OP_F_REM
        | OP_F_MOD
        | OP_VECTOR_TIMES_SCALAR
        | OP_DOT
        | OP_I_ADD_CARRY
        | OP_I_SUB_BORROW
        | OP_U_MUL_EXTENDED
        | OP_S_MUL_EXTENDED
        | OP_ANY
        | OP_ALL
        | OP_IS_NAN
        | OP_IS_INF
        | OP_LOGICAL_EQUAL
        | OP_LOGICAL_NOT_EQUAL
        | OP_LOGICAL_OR
        | OP_LOGICAL_AND
        | OP_LOGICAL_NOT
        | OP_SELECT
        | OP_I_EQUAL
        | OP_I_NOT_EQUAL
        | OP_U_GREATER_THAN
        | OP_S_GREATER_THAN
        | OP_U_GREATER_THAN_EQUAL
        | OP_S_GREATER_THAN_EQUAL
        | OP_U_LESS_THAN
        | OP_S_LESS_THAN
        | OP_U_LESS_THAN_EQUAL
        | OP_S_LESS_THAN_EQUAL
        | OP_F_ORD_EQUAL
        | OP_F_UNORD_EQUAL
        | OP_F_ORD_NOT_EQUAL
        | OP_F_UNORD_NOT_EQUAL
        | OP_F_ORD_LESS_THAN
        | OP_F_UNORD_LESS_THAN
        | OP_F_ORD_GREATER_THAN
        | OP_F_UNORD_GREATER_THAN
        | OP_F_ORD_LESS_THAN_EQUAL
        | OP_F_UNORD_LESS_THAN_EQUAL
        | OP_F_ORD_GREATER_THAN_EQUAL
        | OP_F_UNORD_GREATER_THAN_EQUAL
        | OP_SHIFT_RIGHT_LOGICAL
        | OP_SHIFT_RIGHT_ARITHMETIC
        | OP_SHIFT_LEFT_LOGICAL
        | OP_BITWISE_OR
        | OP_BITWISE_XOR
        | OP_BITWISE_AND
        | OP_NOT
        | OP_BIT_FIELD_INSERT
        | OP_BIT_FIELD_S_EXTRACT
        | OP_BIT_FIELD_U_EXTRACT
        | OP_BIT_REVERSE
        | OP_BIT_COUNT
        | OP_DPDX
        | OP_DPDY
        | OP_FWIDTH
        | OP_DPDX_FINE
        | OP_DPDY_FINE
        | OP_FWIDTH_FINE
        | OP_DPDX_COARSE
        | OP_DPDY_COARSE
        | OP_FWIDTH_COARSE
        | OP_ATOMIC_LOAD
        | OP_ATOMIC_EXCHANGE
        | OP_ATOMIC_COMPARE_EXCHANGE
        | OP_ATOMIC_I_INCREMENT
        | OP_ATOMIC_I_DECREMENT
        | OP_ATOMIC_I_ADD
        | OP_ATOMIC_I_SUB
        | OP_ATOMIC_S_MIN
        | OP_ATOMIC_U_MIN
        | OP_ATOMIC_S_MAX
        | OP_ATOMIC_U_MAX
        | OP_ATOMIC_AND
        | OP_ATOMIC_OR
        | OP_ATOMIC_XOR
        | OP_PHI
        | OP_IMAGE_SPARSE_TEXELS_RESIDENT
        | OP_GROUP_NON_UNIFORM_ELECT
        | OP_GROUP_NON_UNIFORM_ALL
        | OP_GROUP_NON_UNIFORM_ANY
        | OP_GROUP_NON_UNIFORM_ALL_EQUAL
        | OP_GROUP_NON_UNIFORM_BROADCAST
        | OP_GROUP_NON_UNIFORM_BROADCAST_FIRST
        | OP_GROUP_NON_UNIFORM_BALLOT
        | OP_GROUP_NON_UNIFORM_INVERSE_BALLOT
        | OP_GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT
        | OP_GROUP_NON_UNIFORM_BALLOT_FIND_LSB
        | OP_GROUP_NON_UNIFORM_BALLOT_FIND_MSB
        | OP_GROUP_NON_UNIFORM_SHUFFLE
        | OP_GROUP_NON_UNIFORM_SHUFFLE_XOR
        | OP_GROUP_NON_UNIFORM_SHUFFLE_UP
        | OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN
        | OP_GROUP_NON_UNIFORM_QUAD_BROADCAST
        | OP_GROUP_NON_UNIFORM_QUAD_SWAP
        | OP_IS_HELPER_INVOCATION_EXT => {
            if n < 3 {
                return false;
            }
            for i in 3..n {
                f(i);
            }
            true
        }
        _ => false,
    }
}

fn is_pure_glsl_op(ext_op: u32) -> bool {
    // Pure value-only GLSL.std.450 ops (explicitly excluding pointer-writing
    // Modf/Frexp/AddCarry/SubBorrow and control-flow-sensitive InterpolateAt*).
    matches!(
        ext_op,
        1..=34 | 37..=51 | 54..=64 | 66..=72 | 76..=81
    )
}

fn is_pure_alu_sinkable(code: u16) -> bool {
    matches!(
        code,
        OP_VECTOR_EXTRACT_DYNAMIC
            | OP_VECTOR_INSERT_DYNAMIC
            | OP_VECTOR_SHUFFLE
            | OP_COMPOSITE_CONSTRUCT
            | OP_COMPOSITE_EXTRACT
            | OP_COMPOSITE_INSERT
            | OP_COPY_OBJECT
            | OP_CONVERT_F_TO_U
            | OP_CONVERT_F_TO_S
            | OP_CONVERT_S_TO_F
            | OP_CONVERT_U_TO_F
            | OP_U_CONVERT
            | OP_S_CONVERT
            | OP_F_CONVERT
            | OP_QUANTIZE_TO_F16
            | OP_BITCAST
            | OP_S_NEGATE
            | OP_F_NEGATE
            | OP_I_ADD
            | OP_F_ADD
            | OP_I_SUB
            | OP_F_SUB
            | OP_I_MUL
            | OP_F_MUL
            | OP_F_DIV
            | OP_VECTOR_TIMES_SCALAR
            | OP_DOT
            | OP_ANY
            | OP_ALL
            | OP_IS_NAN
            | OP_IS_INF
            | OP_LOGICAL_EQUAL
            | OP_LOGICAL_NOT_EQUAL
            | OP_LOGICAL_OR
            | OP_LOGICAL_AND
            | OP_LOGICAL_NOT
            | OP_SELECT
            | OP_I_EQUAL
            | OP_I_NOT_EQUAL
            | OP_U_GREATER_THAN
            | OP_S_GREATER_THAN
            | OP_U_GREATER_THAN_EQUAL
            | OP_S_GREATER_THAN_EQUAL
            | OP_U_LESS_THAN
            | OP_S_LESS_THAN
            | OP_U_LESS_THAN_EQUAL
            | OP_S_LESS_THAN_EQUAL
            | OP_F_ORD_EQUAL
            | OP_F_UNORD_EQUAL
            | OP_F_ORD_NOT_EQUAL
            | OP_F_UNORD_NOT_EQUAL
            | OP_F_ORD_LESS_THAN
            | OP_F_UNORD_LESS_THAN
            | OP_F_ORD_GREATER_THAN
            | OP_F_UNORD_GREATER_THAN
            | OP_F_ORD_LESS_THAN_EQUAL
            | OP_F_UNORD_LESS_THAN_EQUAL
            | OP_F_ORD_GREATER_THAN_EQUAL
            | OP_F_UNORD_GREATER_THAN_EQUAL
            | OP_SHIFT_RIGHT_LOGICAL
            | OP_SHIFT_RIGHT_ARITHMETIC
            | OP_SHIFT_LEFT_LOGICAL
            | OP_BITWISE_OR
            | OP_BITWISE_XOR
            | OP_BITWISE_AND
            | OP_NOT
            | OP_BIT_FIELD_INSERT
            | OP_BIT_FIELD_S_EXTRACT
            | OP_BIT_FIELD_U_EXTRACT
            | OP_BIT_REVERSE
            | OP_BIT_COUNT
            | OP_ACCESS_CHAIN
            | OP_IN_BOUNDS_ACCESS_CHAIN
    )
}

fn is_cheap_remat_op(code: u16) -> bool {
    matches!(
        code,
        OP_BITCAST
            | OP_COPY_OBJECT
            | OP_COMPOSITE_EXTRACT
            | OP_F_NEGATE
            | OP_S_NEGATE
            | OP_NOT
            | OP_LOGICAL_NOT
            | OP_I_ADD
            | OP_I_SUB
            | OP_SHIFT_RIGHT_LOGICAL
            | OP_SHIFT_RIGHT_ARITHMETIC
            | OP_SHIFT_LEFT_LOGICAL
            | OP_BITWISE_OR
            | OP_BITWISE_XOR
            | OP_BITWISE_AND
            | OP_BIT_FIELD_U_EXTRACT
            | OP_BIT_FIELD_S_EXTRACT
            | OP_BIT_FIELD_INSERT
            | OP_CONVERT_U_TO_F
            | OP_CONVERT_S_TO_F
            | OP_CONVERT_F_TO_U
            | OP_CONVERT_F_TO_S
            | OP_F_MUL
            | OP_F_ADD
            | OP_F_SUB
            | OP_SELECT
            | OP_I_EQUAL
            | OP_I_NOT_EQUAL
            | OP_U_LESS_THAN
            | OP_U_GREATER_THAN
            | OP_U_LESS_THAN_EQUAL
            | OP_U_GREATER_THAN_EQUAL
            | OP_S_LESS_THAN
            | OP_S_GREATER_THAN
            | OP_ACCESS_CHAIN
            | OP_IN_BOUNDS_ACCESS_CHAIN
    )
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

struct CfgInfo {
    blocks: Vec<(u32, usize, usize)>, // (label_id, start_idx, end_idx_excl)
    lbl_to_bi: HashMap<u32, usize>,
    dom: Vec<Vec<u64>>,
    idom: Vec<usize>,
    dom_depth: Vec<usize>,
    loop_depth: Vec<u32>,
}

impl CfgInfo {
    fn build(insts: &[Vec<u32>], fb: usize, fe: usize) -> Option<Self> {
        let mut blocks = Vec::new();
        let mut i = fb;
        while i <= fe {
            if (insts[i][0] as u16) == OP_LABEL {
                let lbl = insts[i][1];
                let s = i;
                i += 1;
                while i <= fe
                    && (insts[i][0] as u16) != OP_LABEL
                    && (insts[i][0] as u16) != OP_FUNCTION_END
                {
                    i += 1;
                }
                blocks.push((lbl, s, i));
            } else {
                i += 1;
            }
        }
        let nb = blocks.len();
        if nb == 0 {
            return None;
        }
        let lbl_to_bi: HashMap<u32, usize> =
            blocks.iter().enumerate().map(|(bi, &(l, _, _))| (l, bi)).collect();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); nb];
        let mut succs: Vec<Vec<usize>> = vec![Vec::new(); nb];
        for (bi, &(_, s, e)) in blocks.iter().enumerate() {
            if e <= s {
                continue;
            }
            let term = &insts[e - 1];
            let mut add_edge = |lbl: u32| {
                if let Some(&ti) = lbl_to_bi.get(&lbl) {
                    succs[bi].push(ti);
                    preds[ti].push(bi);
                }
            };
            match term[0] as u16 {
                OP_BRANCH => add_edge(term[1]),
                OP_BRANCH_CONDITIONAL => {
                    add_edge(term[2]);
                    add_edge(term[3]);
                }
                OP_SWITCH => {
                    add_edge(term[2]);
                    let mut k = 4;
                    while k < term.len() {
                        add_edge(term[k]);
                        k += 2;
                    }
                }
                _ => {}
            }
        }
        // Dominator bitsets.
        let wp = nb.div_ceil(64);
        let mut dom: Vec<Vec<u64>> = vec![vec![u64::MAX; wp]; nb];
        dom[0].fill(0);
        dom[0][0] = 1;
        let mut changed = true;
        while changed {
            changed = false;
            for bi in 1..nb {
                if preds[bi].is_empty() {
                    let mut one = vec![0u64; wp];
                    one[bi / 64] |= 1u64 << (bi % 64);
                    if dom[bi] != one {
                        dom[bi] = one;
                        changed = true;
                    }
                    continue;
                }
                let mut inter = dom[preds[bi][0]].clone();
                for &p in &preds[bi][1..] {
                    for w in 0..wp {
                        inter[w] &= dom[p][w];
                    }
                }
                inter[bi / 64] |= 1u64 << (bi % 64);
                if dom[bi] != inter {
                    dom[bi] = inter;
                    changed = true;
                }
            }
        }
        let dom_cnt: Vec<u32> =
            dom.iter().map(|bits| bits.iter().map(|w| w.count_ones()).sum()).collect();
        let mut idom = vec![0usize; nb];
        for bi in 1..nb {
            let mut best: Option<(u32, usize)> = None;
            for d in 0..nb {
                if d != bi && ((dom[bi][d / 64] >> (d % 64)) & 1 != 0) {
                    let c = dom_cnt[d];
                    if best.is_none_or(|(bc, _)| c > bc) {
                        best = Some((c, d));
                    }
                }
            }
            if let Some((_, d)) = best {
                idom[bi] = d;
            }
        }
        let mut dom_depth = vec![0usize; nb];
        for bi in 1..nb {
            let mut c = 0usize;
            let mut cur = bi;
            while cur != 0 && c <= nb {
                cur = idom[cur];
                c += 1;
            }
            dom_depth[bi] = c;
        }
        // Natural loop depth from backedges (u -> h where h dominates u).
        let mut loop_headers: HashMap<usize, HashSet<usize>> = HashMap::new();
        for u in 0..nb {
            for &h in &succs[u] {
                if (dom[u][h / 64] >> (h % 64)) & 1 != 0 {
                    let entry = loop_headers.entry(h).or_default();
                    let mut body = HashSet::new();
                    body.insert(h);
                    body.insert(u);
                    let mut stk = if u != h { vec![u] } else { Vec::new() };
                    while let Some(cur) = stk.pop() {
                        for &p in &preds[cur] {
                            if body.insert(p) {
                                stk.push(p);
                            }
                        }
                    }
                    entry.extend(body);
                }
            }
        }
        let mut loop_depth = vec![0u32; nb];
        for body in loop_headers.values() {
            for &b in body {
                loop_depth[b] += 1;
            }
        }
        Some(Self { blocks, lbl_to_bi, dom, idom, dom_depth, loop_depth })
    }

    #[inline]
    fn dominates(&self, a: usize, b: usize) -> bool {
        (self.dom[b][a / 64] >> (a % 64)) & 1 != 0
    }

    fn lca(&self, mut a: usize, mut b: usize) -> usize {
        while self.dom_depth[a] > self.dom_depth[b] {
            a = self.idom[a];
        }
        while self.dom_depth[b] > self.dom_depth[a] {
            b = self.idom[b];
        }
        while a != b {
            a = self.idom[a];
            b = self.idom[b];
        }
        a
    }
}

fn resolve_chain(repl: &HashMap<u32, u32>, mut id: u32) -> u32 {
    while let Some(&next) = repl.get(&id) {
        if next == id {
            break;
        }
        id = next;
    }
    id
}

/// Runs `gpu_fps::cleanup_spirv` followed by `optimize_vgpr` (Mem2Reg + Dominator CSE +
/// Bitcast Collapse + Monotonic Sink-to-Use + Cheap Remat + RO Load-Cluster Split + DCE).
pub(crate) fn cleanup_and_optimize_vgpr(words: &mut Vec<u32>) -> VgprOptStats {
    super::gpu_fps::cleanup_spirv(words);
    optimize_vgpr(words)
}

/// Runs strictly bit-exact VGPR-pressure reduction on SPIR-V `words` in place.
/// Bails cleanly without modifying `words` on malformed/multi-function/unknown-opcode modules.
pub(crate) fn optimize_vgpr(words: &mut Vec<u32>) -> VgprOptStats {
    if words.len() < 5 || words[0] != SPIRV_MAGIC {
        return VgprOptStats::default();
    }
    let mut insts: Vec<Vec<u32>> = Vec::with_capacity(words.len() / 4);
    let mut pos = 5usize;
    while pos < words.len() {
        let len = (words[pos] >> 16) as usize;
        if len == 0 || pos + len > words.len() {
            return VgprOptStats::default();
        }
        insts.push(words[pos..pos + len].to_vec());
        pos += len;
    }

    let mut bound = words[3];
    let mut fn_starts = Vec::new();
    let mut fn_ends = Vec::new();
    let mut glsl_set: Option<u32> = None;
    let mut int64_types: HashSet<u32> = HashSet::new();
    let mut non_uniform: HashSet<u32> = HashSet::new();
    let mut type_width: HashMap<u32, usize> = HashMap::new();
    let mut ptr_sc: HashMap<u32, u32> = HashMap::new();
    let mut var_sc: HashMap<u32, u32> = HashMap::new();
    let mut var_root: HashMap<u32, u32> = HashMap::new();
    let mut var_set: HashMap<u32, u32> = HashMap::new();
    let mut var_bind: HashMap<u32, u32> = HashMap::new();
    let mut def_ty: HashMap<u32, u32> = HashMap::new();

    for (idx, ins) in insts.iter().enumerate() {
        let code = ins[0] as u16;
        match code {
            OP_EXT_INST_IMPORT if ins.len() >= 3 => {
                if decode_str(&ins[2..]) == "GLSL.std.450" {
                    glsl_set = Some(ins[1]);
                }
            }
            OP_DECORATE if ins.len() >= 3 => {
                if ins[2] == DEC_NON_UNIFORM {
                    non_uniform.insert(ins[1]);
                } else if ins[2] == DEC_DESCRIPTOR_SET && ins.len() >= 4 {
                    var_set.insert(ins[1], ins[3]);
                } else if ins[2] == DEC_BINDING && ins.len() >= 4 {
                    var_bind.insert(ins[1], ins[3]);
                }
            }
            OP_TYPE_BOOL if ins.len() >= 2 => {
                // Keep bool cost = 1 so SGPR wave-masks are never over-extended.
                type_width.insert(ins[1], 1);
            }
            OP_TYPE_INT if ins.len() >= 3 => {
                type_width.insert(ins[1], 1);
                if ins[2] > 32 {
                    int64_types.insert(ins[1]);
                }
            }
            OP_TYPE_FLOAT if ins.len() >= 2 => {
                type_width.insert(ins[1], 1);
            }
            OP_TYPE_VECTOR if ins.len() >= 4 => {
                type_width.insert(ins[1], ins[3] as usize);
            }
            OP_TYPE_POINTER if ins.len() >= 4 => {
                ptr_sc.insert(ins[1], ins[2]);
                type_width.insert(ins[1], 1);
            }
            OP_VARIABLE if ins.len() >= 4 => {
                var_sc.insert(ins[2], ins[3]);
                var_root.insert(ins[2], ins[2]);
                def_ty.insert(ins[2], ins[1]);
            }
            OP_FUNCTION => fn_starts.push(idx),
            OP_FUNCTION_END => fn_ends.push(idx),
            _ => {
                if let Some(res) = inst_result_id(ins)
                    && code != OP_LABEL
                    && ins.len() >= 3
                {
                    def_ty.insert(res, ins[1]);
                }
            }
        }
    }

    if fn_starts.len() != 1 || fn_ends.len() != 1 || fn_starts[0] >= fn_ends[0] {
        return VgprOptStats::default();
    }
    let mut fb = fn_starts[0];
    let mut fe = fn_ends[0];

    // Safety pre-check + pointer root propagation.
    let mut has_barriers = false;
    let has_bda = ptr_sc.values().any(|&sc| sc == STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER);
    let mut written_vars: HashSet<u32> = HashSet::new();
    let mut written_sb_bindings: HashSet<(u32, u32)> = HashSet::new();

    for ins in &insts[fb..=fe] {
        if !visit_operand_id_indices(ins, &int64_types, &def_ty, |_| {}) {
            return VgprOptStats::default();
        }
        let code = ins[0] as u16;
        if matches!(code, OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN | OP_PTR_ACCESS_CHAIN)
            && ins.len() >= 4
        {
            let root = var_root.get(&ins[3]).copied().unwrap_or(ins[3]);
            var_root.insert(ins[2], root);
            if let Some(&sc) = ptr_sc.get(&ins[1]) {
                var_sc.insert(ins[2], sc);
            }
        }
        if matches!(code, OP_CONTROL_BARRIER | OP_MEMORY_BARRIER) {
            has_barriers = true;
        }
        let write_ptr = match code {
            OP_STORE | OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED => ins.get(1).copied(),
            OP_ATOMIC_STORE => ins.get(1).copied(),
            OP_ATOMIC_LOAD..=OP_ATOMIC_XOR => ins.get(3).copied(),
            _ => None,
        };
        if let Some(ptr) = write_ptr {
            let root = var_root.get(&ptr).copied().unwrap_or(ptr);
            written_vars.insert(root);
            if let (Some(&s), Some(&b)) = (var_set.get(&root), var_bind.get(&root)) {
                written_sb_bindings.insert((s, b));
            }
        }
    }

    // Strictly read-only root variables.
    let mut ro_roots: HashSet<u32> = HashSet::new();
    let mut ro_sb_vars: HashSet<u32> = HashSet::new();
    for (&vid, &sc) in &var_sc {
        if matches!(
            sc,
            STORAGE_CLASS_UNIFORM_CONSTANT | STORAGE_CLASS_INPUT | STORAGE_CLASS_PUSH_CONSTANT
        ) {
            ro_roots.insert(vid);
        } else if sc == STORAGE_CLASS_STORAGE_BUFFER
            && !has_barriers
            && !has_bda
            && !written_vars.contains(&vid)
            && let (Some(&s), Some(&b)) = (var_set.get(&vid), var_bind.get(&vid))
            && !written_sb_bindings.contains(&(s, b))
        {
            ro_roots.insert(vid);
            ro_sb_vars.insert(vid);
        }
    }

    let is_ro_load = |ins: &[u32], var_root: &HashMap<u32, u32>| -> bool {
        if (ins[0] as u16) != OP_LOAD {
            return false;
        }
        if ins.get(4).copied().unwrap_or(0) & MEM_VOLATILE_OR_VISIBLE != 0 {
            return false;
        }
        let root = var_root.get(&ins[3]).copied().unwrap_or(ins[3]);
        ro_roots.contains(&root)
    };

    let is_pure_sinkable = |ins: &[u32], var_root: &HashMap<u32, u32>| -> bool {
        let Some(rid) = inst_result_id(ins) else {
            return false;
        };
        if non_uniform.contains(&rid) {
            return false;
        }
        let code = ins[0] as u16;
        if is_pure_alu_sinkable(code) {
            return true;
        }
        if is_ro_load(ins, var_root) {
            return true;
        }
        code == OP_EXT_INST
            && glsl_set.is_some_and(|s| ins.get(3) == Some(&s))
            && ins.get(4).is_some_and(|&e| is_pure_glsl_op(e))
    };

    let mut stats = VgprOptStats::default();
    let mut removed_ids: HashSet<u32> = HashSet::new();

    // ---------- Pass 1: Bitcast round-trip & CopyObject collapse ----------
    {
        let mut def_inst: HashMap<u32, usize> = HashMap::new();
        for (idx, ins) in insts.iter().enumerate().take(fe).skip(fb) {
            if let Some(rid) = inst_result_id(ins) {
                def_inst.insert(rid, idx);
            }
        }
        let mut repl: HashMap<u32, u32> = HashMap::new();
        for idx in fb..fe {
            let ins = &insts[idx];
            let code = ins[0] as u16;
            if code == OP_COPY_OBJECT {
                let src = resolve_chain(&repl, ins[3]);
                if non_uniform.contains(&ins[2]) == non_uniform.contains(&src) {
                    repl.insert(ins[2], src);
                    stats.copy_obj += 1;
                }
            } else if code == OP_BITCAST {
                let src = resolve_chain(&repl, ins[3]);
                if let Some(&src_idx) = def_inst.get(&src)
                    && (insts[src_idx][0] as u16) == OP_BITCAST
                {
                    let orig = resolve_chain(&repl, insts[src_idx][3]);
                    if let Some(&orig_idx) = def_inst.get(&orig)
                        && insts[orig_idx].len() >= 2
                        && insts[orig_idx][1] == ins[1]
                        && non_uniform.contains(&ins[2]) == non_uniform.contains(&orig)
                    {
                        repl.insert(ins[2], orig);
                        stats.bitcast_rt += 1;
                    }
                }
            }
        }
        if !repl.is_empty() {
            let mut idxs = Vec::new();
            for ins in &mut insts[fb..=fe] {
                idxs.clear();
                visit_operand_id_indices(ins, &int64_types, &def_ty, |oi| idxs.push(oi));
                for &oi in &idxs {
                    let cur = ins[oi];
                    let next = resolve_chain(&repl, cur);
                    if next != cur {
                        ins[oi] = next;
                    }
                }
            }
        }
    }

    // ---------- Pass 2: Monotonic Pressure-Aware Sink-to-Use (up to 4 rounds) ----------
    for _round in 0..4 {
        let Some(cfg) = CfgInfo::build(&insts, fb, fe) else {
            break;
        };
        let nb = cfg.blocks.len();
        let mut blk_hdr: Vec<Vec<Vec<u32>>> = Vec::with_capacity(nb);
        let mut blk_mid: Vec<Vec<Vec<u32>>> = Vec::with_capacity(nb);
        let mut blk_ftr: Vec<Vec<Vec<u32>>> = Vec::with_capacity(nb);

        for &(_, s, e) in &cfg.blocks {
            let mut h = Vec::new();
            let mut m = Vec::new();
            let mut f = Vec::new();
            for ins in &insts[s..e] {
                let code = ins[0] as u16;
                if matches!(code, OP_LABEL | OP_PHI | OP_VARIABLE) {
                    h.push(ins.clone());
                } else if matches!(
                    code,
                    OP_SELECTION_MERGE
                        | OP_LOOP_MERGE
                        | OP_BRANCH
                        | OP_BRANCH_CONDITIONAL
                        | OP_SWITCH
                        | OP_RETURN
                        | OP_RETURN_VALUE
                        | OP_KILL
                        | OP_UNREACHABLE
                        | OP_TERMINATE_INVOCATION
                ) {
                    f.push(ins.clone());
                } else {
                    m.push(ins.clone());
                }
            }
            blk_hdr.push(h);
            blk_mid.push(m);
            blk_ftr.push(f);
        }

        let mut def_blk: HashMap<u32, usize> = HashMap::new();
        let mut fn_defs: HashSet<u32> = HashSet::new();
        let mut blk_start_lin = vec![0usize; nb];
        let mut blk_end_lin = vec![0usize; nb];
        let mut lin = 0usize;
        for bi in 0..nb {
            blk_start_lin[bi] = lin;
            for ins in blk_hdr[bi].iter().chain(blk_mid[bi].iter()).chain(blk_ftr[bi].iter()) {
                if let Some(rid) = inst_result_id(ins) {
                    def_blk.insert(rid, bi);
                    fn_defs.insert(rid);
                }
                lin += 1;
            }
            blk_end_lin[bi] = lin;
        }

        let mut uses_blk: HashMap<u32, Vec<usize>> = HashMap::new();
        let mut max_use_lin: HashMap<u32, usize> = HashMap::new();
        lin = 0;
        for bi in 0..nb {
            for ins in blk_hdr[bi].iter().chain(blk_mid[bi].iter()).chain(blk_ftr[bi].iter()) {
                let code = ins[0] as u16;
                if code == OP_PHI {
                    let mut k = 3;
                    while k + 1 < ins.len() {
                        let val = ins[k];
                        let plbl = ins[k + 1];
                        if fn_defs.contains(&val)
                            && let Some(&pbi) = cfg.lbl_to_bi.get(&plbl)
                        {
                            uses_blk.entry(val).or_default().push(pbi);
                            let e_lin = blk_end_lin[pbi];
                            let ent = max_use_lin.entry(val).or_insert(0);
                            if e_lin > *ent {
                                *ent = e_lin;
                            }
                        }
                        k += 2;
                    }
                } else {
                    visit_operand_id_indices(ins, &int64_types, &def_ty, |oi| {
                        let u = ins[oi];
                        if fn_defs.contains(&u) {
                            uses_blk.entry(u).or_default().push(bi);
                            let ent = max_use_lin.entry(u).or_insert(0);
                            if lin > *ent {
                                *ent = lin;
                            }
                        }
                    });
                }
                lin += 1;
            }
        }

        let mut sunk_into: HashMap<usize, Vec<Vec<u32>>> = HashMap::new();
        let mut sunk_this_round = 0usize;

        for bi in (0..nb).rev() {
            let mut new_mid = Vec::with_capacity(blk_mid[bi].len());
            for ins in blk_mid[bi].drain(..).rev() {
                if !is_pure_sinkable(&ins, &var_root) {
                    new_mid.push(ins);
                    continue;
                }
                let rid = inst_result_id(&ins).unwrap();
                let Some(ublks) = uses_blk.get(&rid) else {
                    removed_ids.insert(rid);
                    stats.dce += 1;
                    continue;
                };
                if ublks.is_empty() {
                    removed_ids.insert(rid);
                    stats.dce += 1;
                    continue;
                }
                let mut dst = ublks[0];
                for &ub in &ublks[1..] {
                    dst = cfg.lca(dst, ub);
                }
                if !cfg.dominates(bi, dst) {
                    new_mid.push(ins);
                    continue;
                }
                while dst != bi && cfg.loop_depth[dst] > cfg.loop_depth[bi] {
                    dst = cfg.idom[dst];
                }
                if dst == bi {
                    new_mid.push(ins);
                    continue;
                }
                let dst_lin = blk_start_lin[dst];
                let mut ssa_ops: Vec<u32> = Vec::new();
                visit_operand_id_indices(&ins, &int64_types, &def_ty, |oi| {
                    let u = ins[oi];
                    if fn_defs.contains(&u) && !ssa_ops.contains(&u) {
                        ssa_ops.push(u);
                    }
                });
                let extended = ssa_ops
                    .iter()
                    .filter(|&&u| max_use_lin.get(&u).copied().unwrap_or(0) < dst_lin)
                    .count();
                let res_w = type_width.get(&ins[1]).copied().unwrap_or(1);
                if extended <= res_w {
                    sunk_into.entry(dst).or_default().push(ins);
                    def_blk.insert(rid, dst);
                    sunk_this_round += 1;
                    stats.sunk_blk += 1;
                    for u in ssa_ops {
                        if let Some(ul) = uses_blk.get_mut(&u)
                            && let Some(slot) = ul.iter_mut().find(|&&mut b| b == bi)
                        {
                            *slot = dst;
                        }
                        let ent = max_use_lin.entry(u).or_insert(0);
                        if dst_lin > *ent {
                            *ent = dst_lin;
                        }
                    }
                } else {
                    new_mid.push(ins);
                }
            }
            new_mid.reverse();
            blk_mid[bi] = new_mid;
        }

        for (dst, mut lst) in sunk_into {
            lst.reverse();
            lst.append(&mut blk_mid[dst]);
            blk_mid[dst] = lst;
        }

        // Intra-block sinking (for reasonably sized blocks).
        let mut used_outside: HashSet<u32> = HashSet::new();
        for obi in 0..nb {
            for ins in blk_hdr[obi].iter().chain(blk_mid[obi].iter()).chain(blk_ftr[obi].iter()) {
                if (ins[0] as u16) == OP_PHI {
                    let mut k = 3;
                    while k + 1 < ins.len() {
                        if def_blk.contains_key(&ins[k]) {
                            used_outside.insert(ins[k]);
                        }
                        k += 2;
                    }
                } else {
                    visit_operand_id_indices(ins, &int64_types, &def_ty, |oi| {
                        let u = ins[oi];
                        if def_blk.get(&u).is_some_and(|&db| db != obi) {
                            used_outside.insert(u);
                        }
                    });
                }
            }
        }

        for bi in 0..nb {
            let mid = &mut blk_mid[bi];
            if mid.len() < 12 || mid.len() > 2500 {
                continue;
            }
            let mut ftr_uses: HashSet<u32> = HashSet::new();
            for ins in &blk_ftr[bi] {
                visit_operand_id_indices(ins, &int64_types, &def_ty, |oi| {
                    ftr_uses.insert(ins[oi]);
                });
            }
            let mut i = mid.len();
            while i > 0 {
                i -= 1;
                let rid = match inst_result_id(&mid[i]) {
                    Some(r) if !used_outside.contains(&r) && is_pure_sinkable(&mid[i], &var_root) => {
                        r
                    }
                    _ => continue,
                };
                // Find exact first use of `rid` in mid[i+1..] or ftr.
                let mut fu: Option<usize> = None;
                for (k, mk) in mid.iter().enumerate().skip(i + 1) {
                    let mut hit = false;
                    visit_operand_id_indices(mk, &int64_types, &def_ty, |oi| {
                        if mk[oi] == rid {
                            hit = true;
                        }
                    });
                    if hit {
                        fu = Some(k);
                        break;
                    }
                }
                if fu.is_none() && ftr_uses.contains(&rid) {
                    fu = Some(mid.len());
                }
                let Some(fu) = fu else { continue };
                if fu - i <= 8 {
                    continue;
                }
                let mut ssa_ops: Vec<u32> = Vec::new();
                visit_operand_id_indices(&mid[i], &int64_types, &def_ty, |oi| {
                    let u = mid[i][oi];
                    if fn_defs.contains(&u) && !ssa_ops.contains(&u) {
                        ssa_ops.push(u);
                    }
                });
                let mut ext = 0usize;
                for &u in &ssa_ops {
                    if used_outside.contains(&u) || ftr_uses.contains(&u) {
                        continue;
                    }
                    let mut used_later = false;
                    for mk in mid.iter().skip(fu) {
                        visit_operand_id_indices(mk, &int64_types, &def_ty, |oi| {
                            if mk[oi] == u {
                                used_later = true;
                            }
                        });
                        if used_later {
                            break;
                        }
                    }
                    if !used_later {
                        ext += 1;
                    }
                }
                let res_w = type_width.get(&mid[i][1]).copied().unwrap_or(1);
                if ext <= res_w {
                    let item = mid.remove(i);
                    mid.insert(fu - 1, item);
                    stats.sunk_intra += 1;
                }
            }
        }

        // Reassemble function body.
        let mut new_insts = Vec::with_capacity(insts.len());
        new_insts.extend_from_slice(&insts[..cfg.blocks[0].1]);
        for bi in 0..nb {
            new_insts.append(&mut blk_hdr[bi]);
            new_insts.append(&mut blk_mid[bi]);
            new_insts.append(&mut blk_ftr[bi]);
        }
        new_insts.extend_from_slice(&insts[fe..]);
        insts = new_insts;
        fb = insts.iter().position(|w| (w[0] as u16) == OP_FUNCTION).unwrap();
        fe = insts.iter().position(|w| (w[0] as u16) == OP_FUNCTION_END).unwrap();
        if sunk_this_round == 0 {
            break;
        }
    }

    // ---------- Pass 3: Long-Span Cheap 1-Cycle Rematerialization ----------
    if let Some(cfg) = CfgInfo::build(&insts, fb, fe) {
        let mut idx_to_bi = vec![0usize; insts.len()];
        for (bi, &(_, s, e)) in cfg.blocks.iter().enumerate() {
            for slot in &mut idx_to_bi[s..e] {
                *slot = bi;
            }
        }
        let mut fn_defs: HashMap<u32, usize> = HashMap::new();
        let mut uses_idx: HashMap<u32, Vec<(usize, usize, bool)>> = HashMap::new();
        for idx in fb..=fe {
            let ins = &insts[idx];
            if let Some(rid) = inst_result_id(ins) {
                fn_defs.insert(rid, idx);
            }
            if (ins[0] as u16) == OP_PHI {
                let mut k = 3;
                while k + 1 < ins.len() {
                    let u = ins[k];
                    if fn_defs.contains_key(&u) {
                        uses_idx.entry(u).or_default().push((idx, idx_to_bi[idx], true));
                    }
                    k += 2;
                }
            } else {
                visit_operand_id_indices(ins, &int64_types, &def_ty, |oi| {
                    let u = ins[oi];
                    if fn_defs.contains_key(&u) {
                        uses_idx.entry(u).or_default().push((idx, idx_to_bi[idx], false));
                    }
                });
            }
        }

        let mut remat_plan: HashMap<u32, usize> = HashMap::new();
        let mut insert_before: HashMap<usize, Vec<Vec<u32>>> = HashMap::new();
        let mut repl_at_use: HashMap<usize, HashMap<u32, u32>> = HashMap::new();

        let mut cand_list: Vec<(usize, u32)> = fn_defs.iter().map(|(&r, &d)| (d, r)).collect();
        cand_list.sort_unstable();
        for (didx, rid) in cand_list {
            let ins = &insts[didx];
            let code = ins[0] as u16;
            if !is_cheap_remat_op(code) || non_uniform.contains(&rid) {
                continue;
            }
            let Some(ulist) = uses_idx.get(&rid) else { continue };
            if !(2..=8).contains(&ulist.len()) || ulist.iter().any(|&(_, _, phi)| phi) {
                continue;
            }
            let last_u = ulist.last().unwrap().0;
            if last_u.saturating_sub(didx) < 150 {
                continue;
            }
            let dbi = idx_to_bi[didx];
            if ulist.iter().any(|&(_, ubi, _)| cfg.loop_depth[ubi] > cfg.loop_depth[dbi]) {
                continue;
            }
            let mut ssa_ops: Vec<u32> = Vec::new();
            visit_operand_id_indices(ins, &int64_types, &def_ty, |oi| {
                let u = ins[oi];
                if fn_defs.contains_key(&u) {
                    ssa_ops.push(u);
                }
            });
            if ssa_ops.len() > 2 {
                continue;
            }
            let all_live = ssa_ops.iter().all(|&u| {
                if remat_plan.contains_key(&u) {
                    return false;
                }
                uses_idx
                    .get(&u)
                    .and_then(|ul| ul.iter().filter(|&&(ui, _, _)| ui != didx).map(|&(ui, _, _)| ui).max())
                    .is_some_and(|other_max| other_max >= last_u)
            });
            if !all_live {
                continue;
            }

            remat_plan.insert(rid, didx);
            removed_ids.insert(rid);
            stats.remat_defs += 1;

            let mut distinct_uses: Vec<usize> = ulist.iter().map(|&(ui, _, _)| ui).collect();
            distinct_uses.sort_unstable();
            distinct_uses.dedup();
            for ui in distinct_uses {
                let nid = bound;
                bound += 1;
                let mut clone = ins.clone();
                clone[2] = nid;
                if clone.len() >= 2 {
                    def_ty.insert(nid, clone[1]);
                }
                if matches!(code, OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN)
                    && let Some(&r) = var_root.get(&clone[3])
                {
                    var_root.insert(nid, r);
                }
                let mut ins_at = ui;
                if ins_at > fb
                    && matches!(insts[ins_at - 1][0] as u16, OP_SELECTION_MERGE | OP_LOOP_MERGE)
                {
                    ins_at -= 1;
                }
                insert_before.entry(ins_at).or_default().push(clone);
                repl_at_use.entry(ui).or_default().insert(rid, nid);
                stats.remat_clones += 1;
            }
        }

        if !remat_plan.is_empty() {
            let dead_didxs: HashSet<usize> = remat_plan.values().copied().collect();
            let mut new_insts = Vec::with_capacity(insts.len() + stats.remat_clones);
            let mut idxs = Vec::new();
            for (idx, ins) in insts.into_iter().enumerate() {
                if dead_didxs.contains(&idx) {
                    continue;
                }
                if let Some(clones) = insert_before.remove(&idx) {
                    new_insts.extend(clones);
                }
                if let Some(lr) = repl_at_use.get(&idx) {
                    let mut ins2 = ins;
                    idxs.clear();
                    visit_operand_id_indices(&ins2, &int64_types, &def_ty, |oi| idxs.push(oi));
                    for &oi in &idxs {
                        if let Some(&nid) = lr.get(&ins2[oi]) {
                            ins2[oi] = nid;
                        }
                    }
                    new_insts.push(ins2);
                } else {
                    new_insts.push(ins);
                }
            }
            insts = new_insts;
            fb = insts.iter().position(|w| (w[0] as u16) == OP_FUNCTION).unwrap();
            fe = insts.iter().position(|w| (w[0] as u16) == OP_FUNCTION_END).unwrap();
        }
    }

    // ---------- Pass 4: Read-Only StorageBuffer Load-Cluster Split ----------
    if !has_barriers && !has_bda && !ro_sb_vars.is_empty()
        && let Some(cfg) = CfgInfo::build(&insts, fb, fe)
    {
        let mut idx_to_bi = vec![0usize; insts.len()];
        for (bi, &(_, s, e)) in cfg.blocks.iter().enumerate() {
            for slot in &mut idx_to_bi[s..e] {
                *slot = bi;
            }
        }
        let mut def_idx: HashMap<u32, usize> = HashMap::new();
        let mut uses_of: HashMap<u32, Vec<(usize, usize, bool)>> = HashMap::new();
        for idx in fb..=fe {
            let ins = &insts[idx];
            if let Some(rid) = inst_result_id(ins) {
                def_idx.insert(rid, idx);
            }
            if (ins[0] as u16) == OP_PHI {
                let mut k = 3;
                while k + 1 < ins.len() {
                    let u = ins[k];
                    if def_idx.contains_key(&u) {
                        uses_of.entry(u).or_default().push((idx, idx_to_bi[idx], true));
                    }
                    k += 2;
                }
            } else {
                visit_operand_id_indices(ins, &int64_types, &def_ty, |oi| {
                    let u = ins[oi];
                    if def_idx.contains_key(&u) {
                        uses_of.entry(u).or_default().push((idx, idx_to_bi[idx], false));
                    }
                });
            }
        }

        let mut insert_before: HashMap<usize, Vec<Vec<u32>>> = HashMap::new();
        let mut repl_at_use: HashMap<usize, HashMap<u32, u32>> = HashMap::new();
        let mut cands: Vec<(usize, u32)> = def_idx.iter().map(|(&r, &d)| (d, r)).collect();
        cands.sort_unstable();

        for (didx, rid) in cands {
            let ins = &insts[didx];
            if (ins[0] as u16) != OP_LOAD || non_uniform.contains(&rid) {
                continue;
            }
            if ins.get(4).copied().unwrap_or(0) & MEM_VOLATILE_OR_VISIBLE != 0 {
                continue;
            }
            let ptr = ins[3];
            let root = var_root.get(&ptr).copied().unwrap_or(ptr);
            if !ro_sb_vars.contains(&root) {
                continue;
            }
            let Some(&ptr_didx) = def_idx.get(&ptr) else { continue };
            let Some(ul) = uses_of.get(&rid) else { continue };
            if ul.len() < 2 || ul.iter().any(|&(_, _, phi)| phi) {
                continue;
            }
            // Group into clusters separated by >= 400 instructions.
            let mut clusters: Vec<Vec<(usize, usize)>> = vec![vec![(ul[0].0, ul[0].1)]];
            for &(ui, ubi, _) in &ul[1..] {
                let prev = clusters.last().unwrap().last().unwrap().0;
                if ui.saturating_sub(prev) >= 400 {
                    clusters.push(vec![(ui, ubi)]);
                } else {
                    clusters.last_mut().unwrap().push((ui, ubi));
                }
            }
            if !(2..=4).contains(&clusters.len()) {
                continue;
            }
            let dbi = idx_to_bi[didx];
            let mut plan: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
            let mut ok = true;
            for cl in clusters.into_iter().skip(1) {
                let mut dst_bi = cl[0].1;
                for &(_, ubi) in &cl[1..] {
                    dst_bi = cfg.lca(dst_bi, ubi);
                }
                while dst_bi != dbi && cfg.loop_depth[dst_bi] > cfg.loop_depth[dbi] {
                    dst_bi = cfg.idom[dst_bi];
                }
                if dst_bi == dbi || !cfg.dominates(dbi, dst_bi) {
                    ok = false;
                    break;
                }
                let ins_at = if cl.iter().all(|&(_, ubi)| ubi == dst_bi) {
                    let mut p = cl[0].0;
                    if p > fb
                        && matches!(insts[p - 1][0] as u16, OP_SELECTION_MERGE | OP_LOOP_MERGE)
                    {
                        p -= 1;
                    }
                    p
                } else {
                    let (_, s, e) = cfg.blocks[dst_bi];
                    let mut p = s + 1;
                    while p < e && matches!(insts[p][0] as u16, OP_PHI | OP_VARIABLE) {
                        p += 1;
                    }
                    p
                };
                plan.push((ins_at, cl));
            }
            if !ok {
                continue;
            }
            let ptr_ins = &insts[ptr_didx];
            let clone_ac = matches!(ptr_ins[0] as u16, OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN)
                && !non_uniform.contains(&ptr);
            stats.split_loads += 1;
            for (ins_at, cl) in plan {
                let use_ptr = if clone_ac {
                    let np = bound;
                    bound += 1;
                    let mut ac = ptr_ins.clone();
                    ac[2] = np;
                    def_ty.insert(np, ac[1]);
                    insert_before.entry(ins_at).or_default().push(ac);
                    np
                } else {
                    ptr
                };
                let nld = bound;
                bound += 1;
                let mut ld = ins.clone();
                ld[2] = nld;
                ld[3] = use_ptr;
                def_ty.insert(nld, ld[1]);
                insert_before.entry(ins_at).or_default().push(ld);
                stats.load_clones += 1;
                for (ui, _) in cl {
                    repl_at_use.entry(ui).or_default().insert(rid, nld);
                }
            }
        }

        if stats.split_loads > 0 {
            let mut new_insts = Vec::with_capacity(insts.len() + stats.load_clones * 2);
            let mut idxs = Vec::new();
            for (idx, ins) in insts.into_iter().enumerate() {
                if let Some(clones) = insert_before.remove(&idx) {
                    new_insts.extend(clones);
                }
                if let Some(lr) = repl_at_use.get(&idx) {
                    let mut ins2 = ins;
                    idxs.clear();
                    visit_operand_id_indices(&ins2, &int64_types, &def_ty, |oi| idxs.push(oi));
                    for &oi in &idxs {
                        if let Some(&nid) = lr.get(&ins2[oi]) {
                            ins2[oi] = nid;
                        }
                    }
                    new_insts.push(ins2);
                } else {
                    new_insts.push(ins);
                }
            }
            insts = new_insts;
            fb = insts.iter().position(|w| (w[0] as u16) == OP_FUNCTION).unwrap();
            fe = insts.iter().position(|w| (w[0] as u16) == OP_FUNCTION_END).unwrap();
        }
    }

    // ---------- Pass 5: Iterative Pure DCE ----------
    loop {
        let mut use_count: HashMap<u32, u32> = HashMap::new();
        for ins in &insts[fb..=fe] {
            visit_operand_id_indices(ins, &int64_types, &def_ty, |oi| {
                *use_count.entry(ins[oi]).or_insert(0) += 1;
            });
        }
        let mut dead: HashSet<usize> = HashSet::new();
        for (idx, ins) in insts.iter().enumerate().take(fe).skip(fb) {
            if let Some(rid) = inst_result_id(ins)
                && use_count.get(&rid).copied().unwrap_or(0) == 0
                && is_pure_sinkable(ins, &var_root)
            {
                dead.insert(idx);
                removed_ids.insert(rid);
            }
        }
        if dead.is_empty() {
            break;
        }
        stats.dce += dead.len();
        let mut next = Vec::with_capacity(insts.len() - dead.len());
        for (idx, ins) in insts.into_iter().enumerate() {
            if !dead.contains(&idx) {
                next.push(ins);
            }
        }
        insts = next;
        fb = insts.iter().position(|w| (w[0] as u16) == OP_FUNCTION).unwrap();
        fe = insts.iter().position(|w| (w[0] as u16) == OP_FUNCTION_END).unwrap();
    }

    if !stats.changed() {
        return stats;
    }

    let mut out = Vec::with_capacity(words.len() + stats.remat_clones * 5);
    out.extend_from_slice(&words[..5]);
    out[3] = bound;
    for ins in &insts {
        let code = ins[0] as u16;
        if matches!(code, OP_NAME | OP_MEMBER_NAME | OP_DECORATE | OP_MEMBER_DECORATE)
            && ins.len() >= 2
            && removed_ids.contains(&ins[1])
        {
            continue;
        }
        out.extend_from_slice(ins);
    }
    *words = out;
    stats
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use std::process::Command;

    fn spirv_val(words: &[u32], label: &str) {
        let val = Path::new(r"C:\VulkanSDK\1.4.363.0\Bin\spirv-val.exe");
        if !val.exists() {
            return;
        }
        let tmp = std::env::temp_dir().join(format!(
            "ow_vgpr_opt_{label}_{}.spv",
            std::process::id()
        ));
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&tmp, &bytes).expect("write temp spv");
        let out = Command::new(val)
            .args(["--target-env", "vulkan1.3", "--skip-block-layout"])
            .arg(&tmp)
            .output()
            .expect("run spirv-val");
        let _ = std::fs::remove_file(&tmp);
        assert!(
            out.status.success(),
            "spirv-val failed on {label}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn vgpr_opt_bit_exact_sink_and_bitcast_collapse() {
        // Build a valid compute shader with a bitcast round-trip, a conditional branch,
        // and an unpack chain defined before the branch and used only inside the taken branch.
        let make_shader = |val_bits: u32, take_branch: bool| -> Vec<u32> {
            let cond_id = if take_branch { 10 } else { 11 };
            vec![
                SPIRV_MAGIC, 0x0001_0300, 0, 40, 0,
                (2 << 16) | 17, 1, // OpCapability Shader
                (3 << 16) | 14, 0, 1, // OpMemoryModel Logical GLSL450
                (5 << 16) | 15, 5, 4, u32::from_le_bytes(*b"main"), 0,
                (6 << 16) | 16, 4, 17, 1, 1, 1,
                (2 << 16) | 19, 2, // %2 void
                (3 << 16) | 33, 3, 2, // %3 fn void()
                (2 << 16) | 20, 5, // %5 bool
                (4 << 16) | 21, 6, 32, 0, // %6 u32
                (3 << 16) | 22, 7, 32, // %7 f32
                (4 << 16) | 32, 8, 7, 6, // %8 ptr Function u32
                (4 << 16) | 43, 6, 9, val_bits, // %9 const u32
                (3 << 16) | 41, 5, 10, // %10 true
                (3 << 16) | 42, 5, 11, // %11 false
                (4 << 16) | 43, 6, 12, 8, // %12 const u32 8
                (4 << 16) | 43, 6, 13, 0xff, // %13 const u32 255
                (5 << 16) | 54, 2, 4, 0, 3, // %4 fn
                (2 << 16) | 248, 20, // %20 entry
                (4 << 16) | 59, 8, 21, 7, // %21 Function var u32
                (4 << 16) | OP_BITCAST as u32, 7, 22, 9, // %22 = bitcast<f32>(%9)
                (4 << 16) | OP_BITCAST as u32, 6, 23, 22, // %23 = bitcast<u32>(%22) -> collapses to %9
                (5 << 16) | OP_SHIFT_RIGHT_LOGICAL as u32, 6, 24, 23, 12, // sinks into %26
                (5 << 16) | OP_BITWISE_AND as u32, 6, 25, 24, 13, // sinks into %26
                (3 << 16) | OP_SELECTION_MERGE as u32, 27, 0,
                (4 << 16) | OP_BRANCH_CONDITIONAL as u32, cond_id, 26, 27,
                (2 << 16) | 248, 26, // %26 then
                (3 << 16) | OP_STORE as u32, 21, 25,
                (2 << 16) | OP_BRANCH as u32, 27,
                (2 << 16) | 248, 27, // %27 merge
                (1 << 16) | OP_RETURN as u32,
                (1 << 16) | OP_FUNCTION_END as u32,
            ]
        };

        let eval = |words: &[u32]| -> Option<u32> {
            let mut vals: HashMap<u32, u32> = HashMap::new();
            let mut bools: HashMap<u32, bool> = HashMap::new();
            let mut stored: Option<u32> = None;
            let mut insts = Vec::new();
            let mut pos = 5;
            while pos < words.len() {
                let len = (words[pos] >> 16) as usize;
                insts.push(&words[pos..pos + len]);
                pos += len;
            }
            let mut lbl_pos = HashMap::new();
            for (i, ins) in insts.iter().enumerate() {
                match ins[0] as u16 {
                    41 => { bools.insert(ins[2], true); }
                    42 => { bools.insert(ins[2], false); }
                    43 => { vals.insert(ins[2], ins[3]); }
                    OP_LABEL => { lbl_pos.insert(ins[1], i); }
                    _ => {}
                }
            }
            let mut pc = *lbl_pos.get(&20)?;
            loop {
                let ins = insts[pc];
                match ins[0] as u16 {
                    OP_BITCAST => { vals.insert(ins[2], vals[&ins[3]]); }
                    OP_SHIFT_RIGHT_LOGICAL => {
                        vals.insert(ins[2], vals[&ins[3]].wrapping_shr(vals[&ins[4]]));
                    }
                    OP_BITWISE_AND => { vals.insert(ins[2], vals[&ins[3]] & vals[&ins[4]]); }
                    OP_STORE => { stored = Some(vals[&ins[2]]); }
                    OP_BRANCH => { pc = lbl_pos[&ins[1]]; continue; }
                    OP_BRANCH_CONDITIONAL => {
                        let tgt = if bools[&ins[1]] { ins[2] } else { ins[3] };
                        pc = lbl_pos[&tgt];
                        continue;
                    }
                    OP_RETURN => break,
                    _ => {}
                }
                pc += 1;
            }
            stored
        };

        for bits in [0x0000_0000u32, 0x8000_0000, 0x7fc0_1234, 0xdead_beef, 0xffff_ffff] {
            for take in [false, true] {
                let orig = make_shader(bits, take);
                let mut opt = orig.clone();
                let st = optimize_vgpr(&mut opt);
                spirv_val(&orig, "unit_orig");
                spirv_val(&opt, "unit_opt");
                assert!(st.bitcast_rt >= 1, "expected bitcast round-trip collapse");
                assert!(st.sunk_blk >= 2, "expected unpack ops to sink into taken block");
                assert_eq!(eval(&orig), eval(&opt), "bit mismatch for {bits:#x} take={take}");
            }
        }
    }

    #[test]
    fn vgpr_opt_all_town492_valid_no_fp16_no_extra_img_ops() {
        let dir = Path::new(
            r"C:\dumps\town492",
        );
        if !dir.exists() {
            return;
        }
        let mut tested = 0usize;
        for entry in std::fs::read_dir(dir).expect("read town492 dir").flatten() {
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) != Some("spv") {
                continue;
            }
            let name = p.file_name().unwrap().to_string_lossy().into_owned();
            if name.ends_with(".opt.spv") {
                continue;
            }
            let bytes = std::fs::read(&p).expect("read spv");
            let base: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let img_before = count_image_ops(&base);
            let fp16_before = has_fp16_capability(&base);

            // 1. Direct vgpr_opt
            let mut direct = base.clone();
            let st_d = optimize_vgpr(&mut direct);
            spirv_val(&direct, &format!("d_{}", name.replace('.', "_")));
            assert!(
                count_image_ops(&direct) <= img_before,
                "direct vgpr_opt increased image ops on {name}"
            );
            assert_eq!(
                has_fp16_capability(&direct),
                fp16_before,
                "direct vgpr_opt added Float16 on {name}"
            );

            // 2. cleanup_spirv + vgpr_opt
            let mut combo = base.clone();
            let st_c = cleanup_and_optimize_vgpr(&mut combo);
            spirv_val(&combo, &format!("c_{}", name.replace('.', "_")));
            assert!(
                count_image_ops(&combo) <= img_before,
                "combo vgpr_opt increased image ops on {name}"
            );
            assert_eq!(
                has_fp16_capability(&combo),
                fp16_before,
                "combo vgpr_opt added Float16 on {name}"
            );

            eprintln!(
                "vgpr_opt | {name:30} img={img_before:2}->{:2} direct(sunk={}+{} remat={} split={}) combo(sunk={}+{} remat={} split={})",
                count_image_ops(&combo),
                st_d.sunk_blk,
                st_d.sunk_intra,
                st_d.remat_defs,
                st_d.split_loads,
                st_c.sunk_blk,
                st_c.sunk_intra,
                st_c.remat_defs,
                st_c.split_loads,
            );
            tested += 1;
        }
        assert!(tested >= 10, "expected town492 .spv fixtures, found {tested}");
    }

    #[test]
    fn handopt_7dc3_hash_and_image_op_count() {
        let p = Path::new(
            r"C:\dumps\town492\7dc3d9d5da33c639.pack64.spv",
        );
        if !p.exists() {
            return;
        }
        let bytes = std::fs::read(p).expect("read 7dc3 pack64");
        let orig: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let actual_b3 = blake3::hash(&bytes).to_hex().to_string();
        assert_eq!(
            actual_b3, HANDOPT_7DC3_SOURCE_PACK64_B3,
            "update HANDOPT_7DC3_SOURCE_PACK64_B3 to {actual_b3}"
        );
        let hand = handopt_7dc3_pack64("7dc3d9d5da33c639", &orig)
            .expect("handopt_7dc3_pack64 must match baseline");
        assert!(handopt_7dc3_pack64("other_shader", &orig).is_none());
        spirv_val(&hand, "handopt_7dc3_13fetch");
        assert!(!has_fp16_capability(&hand), "handopt 7dc3 must not use Float16");
        assert!(
            count_image_ops(&hand) <= count_image_ops(&orig),
            "handopt 7dc3 image ops {} > orig {}",
            count_image_ops(&hand),
            count_image_ops(&orig)
        );
    }

    #[test]
    fn handopt_7dc3_clean4_pack64_matches_and_validates() {
        let owc = Path::new(
            r"C:\gold-wolf\paket-dev238\GoldWolf\data\shaders\native\7dc3d9d5da33c639e5a6677fd623e5cb.clean4-ee13a35b.owc",
        );
        if !owc.exists() {
            return;
        }
        let raw = std::fs::read(owc).expect("read 7dc3 clean4 owc");
        let pos = raw
            .windows(4)
            .position(|w| w == [0x03, 0x02, 0x23, 0x07])
            .expect("spirv magic in clean4 owc");
        let clean4: Vec<u32> = raw[pos..]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let pack64_words = crate::direct::pack64::rewrite(&clean4).expect("pack64 rewrite 7dc3");
        let mut h = blake3::Hasher::new();
        for &w in &pack64_words {
            h.update(&w.to_le_bytes());
        }
        let actual_b3 = h.finalize().to_hex().to_string();
        assert_eq!(
            actual_b3, HANDOPT_7DC3_CLEAN4_PACK64_B3,
            "update HANDOPT_7DC3_CLEAN4_PACK64_B3 to {actual_b3}"
        );
        let mut hand = handopt_7dc3_pack64("7dc3d9d5da33c639", &pack64_words)
            .expect("handopt_7dc3_pack64 must match build-243 clean4 pack64");
        assert_eq!(count_image_ops(&hand), count_image_ops(&pack64_words));
        assert!(!has_fp16_capability(&hand));
        let mut before = pack64_words.clone();
        crate::buffer_views::bound_tables(&mut before, 65536, crate::direct::bindless::SAMPLER_SLOTS);
        crate::buffer_views::bound_tables(&mut hand, 65536, crate::direct::bindless::SAMPLER_SLOTS);
        spirv_val(&before, "7dc3_clean4_pack64_bound");
        spirv_val(&hand, "7dc3_handopt_pack64_bound");
        if let Ok(out_dir) = std::env::var("OW_7DC3_SPV_OUT") {
            let out_dir = Path::new(&out_dir);
            let _ = std::fs::create_dir_all(out_dir);
            let to_bytes = |ws: &[u32]| -> Vec<u8> {
                ws.iter().flat_map(|w| w.to_le_bytes()).collect()
            };
            std::fs::write(out_dir.join("7dc3d9d5da33c639.before.spv"), to_bytes(&before))
                .expect("write 7dc3 before spv");
            std::fs::write(out_dir.join("7dc3d9d5da33c639.after.spv"), to_bytes(&hand))
                .expect("write 7dc3 after spv");
        }
    }
}
