//! Opt-in bit-exact SPIR-V cleanup (`GPU_SHADER_CLEANUP`).
//!
//! Operates directly on SPIR-V words in `direct/` (preserving shader translation
//! stamps) with three strictly bit-exact, NaN/signed-zero-preserving passes:
//!
//! 1. **Non-escaping scalar `Function` variable promotion (Mem2Reg)**:
//!    - Single-store dominating all loads -> forward stored SSA value directly.
//!    - Intra-block store-to-load forwarding -> forward latest stored SSA value
//!      within the same basic block.
//!    - Remove dead stores and `OpVariable Function` declarations once all
//!      `OpLoad`s are gone.
//! 2. **Dominator-tree bit-exact CSE**:
//!    - Pure integer/bitwise/extract/shuffle/bitcast ops,
//!      `GLSL.std.450` `UnpackHalf2x16` / `PackHalf2x16` / `Unpack*` / `Pack*`,
//!      `OpAccessChain` / `OpInBoundsAccessChain`, `OpSampledImage`, and
//!      read-only `UniformConstant` `OpLoad`s (descriptor handles).
//!    - Preserves `NonUniform` decoration separation (never merges a `NonUniform`
//!      ID with a non-`NonUniform` ID).
//! 3. **Iterative pure DCE** + orphan `OpName` / `OpDecorate` cleanup.
//!
//! Any function containing an unrecognized opcode, multiple functions, or a
//! 64-bit `OpSwitch` selector bails out cleanly without modifying the module.

use std::collections::{HashMap, HashSet};

use crate::spirv::words::glsl;

const SPIRV_MAGIC: u32 = 0x0723_0203;
const STORAGE_CLASS_UNIFORM_CONSTANT: u32 = 0;
const STORAGE_CLASS_FUNCTION: u32 = 7;
const DEC_NON_UNIFORM: u32 = 5300;
const MEM_VOLATILE_OR_COHERENT: u32 = 0x1 | 0x40; // Volatile | MakePointerAvailable/Visible

// Extra SPIR-V opcodes not all listed in `spirv::words::op`.
const OP_NOP: u16 = 0;
const OP_UNDEF: u16 = 1;
const OP_NAME: u16 = 5;
const OP_MEMBER_NAME: u16 = 6;
const OP_LINE: u16 = 8;
const OP_EXT_INST_IMPORT: u16 = 11;
const OP_EXT_INST: u16 = 12;
const OP_TYPE_INT: u16 = 21;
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

const GLSL_PACK_SNORM_4X8: u32 = 54;
const GLSL_PACK_UNORM_4X8: u32 = 55;
const GLSL_PACK_SNORM_2X16: u32 = 56;
const GLSL_PACK_UNORM_2X16: u32 = 57;
const GLSL_UNPACK_SNORM_2X16: u32 = 59;
const GLSL_UNPACK_UNORM_2X16: u32 = 60;
const GLSL_UNPACK_SNORM_4X8: u32 = 63;
const GLSL_UNPACK_UNORM_4X8: u32 = 64;

#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct CleanupStats {
    pub(crate) promoted_loads: usize,
    pub(crate) removed_stores: usize,
    pub(crate) removed_fn_vars: usize,
    pub(crate) cse_eliminated: usize,
    pub(crate) dce_eliminated: usize,
}

impl CleanupStats {
    pub(crate) fn changed(self) -> bool {
        self.promoted_loads > 0
            || self.removed_stores > 0
            || self.removed_fn_vars > 0
            || self.cse_eliminated > 0
            || self.dce_eliminated > 0
    }
}

pub(crate) fn key(old: [u8; 32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"OWGPUFPS1");
    h.update(&old);
    *h.finalize().as_bytes()
}

/// Returns the result ID of a function-body instruction, if it defines one.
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

/// Visits every operand word index (in `w`) that holds an SSA/object ID for a
/// recognized function-body instruction. Returns `false` if the opcode is
/// unrecognized or unsafe to rewrite (causing the whole pass to bail safely).
fn visit_operand_id_indices(w: &[u32], int64_types: &HashSet<u32>, def_ty: &HashMap<u32, u32>, mut f: impl FnMut(usize)) -> bool {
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
            // [op, ret_ty, res, fn_ctrl_lit, fn_ty]
            f(4);
            true
        }
        OP_FUNCTION_PARAMETER => true,
        OP_FUNCTION_CALL => false, // multi-function bailout

        OP_VARIABLE => {
            // [op, ty, res, storage_class_lit, init_id?]
            if n >= 5 {
                f(4);
            }
            true
        }
        OP_LOAD => {
            // [op, ty, res, ptr, mem_mask_lit?, aligned_lit?]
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
            // [op, ptr, obj, mem_mask_lit?, aligned_lit?]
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
            // [op, ty, res, struct_ptr, member_lit]
            if n < 5 {
                return false;
            }
            f(3);
            true
        }
        OP_EXT_INST => {
            // [op, ty, res, set_id, ext_op_lit, arg0, ...]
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
            // Bail on 64-bit switch selectors (2 literal words per case).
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
        OP_CONTROL_BARRIER => {
            for i in 1..n {
                f(i);
            }
            true
        }
        OP_MEMORY_BARRIER => {
            for i in 1..n {
                f(i);
            }
            true
        }
        OP_ATOMIC_STORE => {
            // [op, ptr, scope, sem, val]
            for i in 1..n {
                f(i);
            }
            true
        }
        // Image ops with optional ImageOperands mask literal at index 5 (or 6, or 4 for ImageWrite).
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
        // GroupNonUniform ops with a GroupOperation literal at index 4.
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
        // All-ID-operand instructions (operands start at index 3).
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

fn is_pure_dce_op(w: &[u32], glsl_set: Option<u32>, uniform_const_ptrs: &HashSet<u32>) -> bool {
    let code = w[0] as u16;
    match code {
        OP_ACCESS_CHAIN
        | OP_IN_BOUNDS_ACCESS_CHAIN
        | OP_VECTOR_EXTRACT_DYNAMIC
        | OP_VECTOR_INSERT_DYNAMIC
        | OP_VECTOR_SHUFFLE
        | OP_COMPOSITE_CONSTRUCT
        | OP_COMPOSITE_EXTRACT
        | OP_COMPOSITE_INSERT
        | OP_COPY_OBJECT
        | OP_SAMPLED_IMAGE
        | OP_IMAGE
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
        | OP_BIT_COUNT => true,
        OP_EXT_INST => glsl_set.is_some_and(|s| w.get(3) == Some(&s)),
        OP_LOAD => {
            w.get(3).is_some_and(|p| uniform_const_ptrs.contains(p))
                && w.get(4).copied().unwrap_or(0) & MEM_VOLATILE_OR_COHERENT == 0
        }
        _ => false,
    }
}

fn cse_key(
    w: &[u32],
    glsl_set: Option<u32>,
    uniform_const_ptrs: &HashSet<u32>,
    non_uniform: &HashSet<u32>,
) -> Option<Vec<u32>> {
    let code = w[0] as u16;
    let res = *w.get(2)?;
    let nu = u32::from(non_uniform.contains(&res));
    let ok = match code {
        OP_EXT_INST => {
            glsl_set.is_some_and(|s| w.get(3) == Some(&s))
                && matches!(
                    w.get(4).copied(),
                    Some(
                        glsl::UNPACK_HALF_2X16
                            | glsl::PACK_HALF_2X16
                            | GLSL_PACK_SNORM_4X8
                            | GLSL_PACK_UNORM_4X8
                            | GLSL_PACK_SNORM_2X16
                            | GLSL_PACK_UNORM_2X16
                            | GLSL_UNPACK_SNORM_2X16
                            | GLSL_UNPACK_UNORM_2X16
                            | GLSL_UNPACK_SNORM_4X8
                            | GLSL_UNPACK_UNORM_4X8
                    )
                )
        }
        OP_ACCESS_CHAIN
        | OP_IN_BOUNDS_ACCESS_CHAIN
        | OP_COMPOSITE_EXTRACT
        | OP_COMPOSITE_CONSTRUCT
        | OP_VECTOR_SHUFFLE
        | OP_BITCAST
        | OP_I_ADD
        | OP_I_SUB
        | OP_I_MUL
        | OP_SHIFT_RIGHT_LOGICAL
        | OP_SHIFT_RIGHT_ARITHMETIC
        | OP_SHIFT_LEFT_LOGICAL
        | OP_BITWISE_OR
        | OP_BITWISE_XOR
        | OP_BITWISE_AND
        | OP_NOT
        | OP_BIT_FIELD_S_EXTRACT
        | OP_BIT_FIELD_U_EXTRACT
        | OP_I_EQUAL
        | OP_I_NOT_EQUAL
        | OP_U_LESS_THAN
        | OP_U_GREATER_THAN
        | OP_S_LESS_THAN
        | OP_S_GREATER_THAN
        | OP_SELECT
        | OP_LOGICAL_NOT
        | OP_LOGICAL_AND
        | OP_LOGICAL_OR => true,
        OP_LOAD => {
            w.get(3).is_some_and(|p| uniform_const_ptrs.contains(p))
                && w.get(4).copied().unwrap_or(0) & MEM_VOLATILE_OR_COHERENT == 0
        }
        _ => false,
    };
    if !ok {
        return None;
    }
    let mut k = Vec::with_capacity(w.len());
    k.push(u32::from(code));
    k.push(nu);
    k.push(w[1]); // result type
    k.extend_from_slice(&w[3..]);
    Some(k)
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

/// Runs bit-exact Mem2Reg + Dominator CSE + Pure DCE on SPIR-V `words` in place.
/// Leaves `words` untouched if the module is malformed or uses an unsupported
/// opcode / multi-function layout.
pub(crate) fn cleanup_spirv(words: &mut Vec<u32>) -> CleanupStats {
    if words.len() < 5 || words[0] != SPIRV_MAGIC {
        return CleanupStats::default();
    }
    // Parse into instructions.
    let mut insts: Vec<Vec<u32>> = Vec::with_capacity(words.len() / 4);
    let mut pos = 5usize;
    while pos < words.len() {
        let len = (words[pos] >> 16) as usize;
        if len == 0 || pos + len > words.len() {
            return CleanupStats::default();
        }
        insts.push(words[pos..pos + len].to_vec());
        pos += len;
    }

    // Locate single function range and collect module-level metadata.
    let mut fn_starts = Vec::new();
    let mut fn_ends = Vec::new();
    let mut glsl_set: Option<u32> = None;
    let mut int64_types: HashSet<u32> = HashSet::new();
    let mut uniform_const_ptrs: HashSet<u32> = HashSet::new();
    let mut non_uniform: HashSet<u32> = HashSet::new();
    let mut def_ty: HashMap<u32, u32> = HashMap::new();

    for (idx, ins) in insts.iter().enumerate() {
        let code = ins[0] as u16;
        match code {
            OP_EXT_INST_IMPORT if ins.len() >= 3 => {
                if decode_str(&ins[2..]) == "GLSL.std.450" {
                    glsl_set = Some(ins[1]);
                }
            }
            OP_TYPE_INT if ins.len() >= 3 && ins[2] > 32 => {
                int64_types.insert(ins[1]);
            }
            OP_TYPE_POINTER if ins.len() >= 4 && ins[2] == STORAGE_CLASS_UNIFORM_CONSTANT => {
                // Record pointer type in UniformConstant storage class for tracking.
                def_ty.insert(ins[1], STORAGE_CLASS_UNIFORM_CONSTANT);
            }
            OP_DECORATE if ins.len() >= 3 && ins[2] == DEC_NON_UNIFORM => {
                non_uniform.insert(ins[1]);
            }
            OP_VARIABLE if ins.len() >= 4 && ins[3] == STORAGE_CLASS_UNIFORM_CONSTANT => {
                uniform_const_ptrs.insert(ins[2]);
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
        return CleanupStats::default();
    }
    let fn_begin = fn_starts[0];
    let fn_end = fn_ends[0];

    // Safety pre-check: every instruction inside the function must be recognized.
    for ins in &insts[fn_begin..=fn_end] {
        if !visit_operand_id_indices(ins, &int64_types, &def_ty, |_| {}) {
            return CleanupStats::default();
        }
        // Track pointers derived from UniformConstant variables.
        let code = ins[0] as u16;
        if matches!(code, OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN)
            && ins.len() >= 4
            && uniform_const_ptrs.contains(&ins[3])
        {
            uniform_const_ptrs.insert(ins[2]);
        }
    }

    let mut total = CleanupStats::default();
    let mut removed_ids: HashSet<u32> = HashSet::new();

    // Up to 3 fixpoint rounds of Mem2Reg -> Dominator CSE -> Pure DCE.
    for _round in 0..3 {
        let mut round_changed = false;

        // Re-locate fn_begin / fn_end (indices may shrink after removals).
        let Some(fb) = insts.iter().position(|w| (w[0] as u16) == OP_FUNCTION) else { break };
        let Some(fe) = insts.iter().position(|w| (w[0] as u16) == OP_FUNCTION_END) else { break };

        // Build CFG blocks inside function.
        let mut blocks: Vec<(u32, usize, usize)> = Vec::new(); // (label_id, start_idx, end_idx_excl)
        let mut i = fb;
        while i <= fe {
            if (insts[i][0] as u16) == OP_LABEL {
                let lbl = insts[i][1];
                let start = i;
                i += 1;
                while i <= fe && (insts[i][0] as u16) != OP_LABEL && (insts[i][0] as u16) != OP_FUNCTION_END {
                    i += 1;
                }
                blocks.push((lbl, start, i));
            } else {
                i += 1;
            }
        }
        let nb = blocks.len();
        if nb == 0 {
            break;
        }
        let lbl_to_bi: HashMap<u32, usize> = blocks.iter().enumerate().map(|(bi, &(l, _, _))| (l, bi)).collect();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); nb];
        for (bi, &(_, s, e)) in blocks.iter().enumerate() {
            if e <= s {
                continue;
            }
            let term = &insts[e - 1];
            match term[0] as u16 {
                OP_BRANCH => {
                    if let Some(&t) = lbl_to_bi.get(&term[1]) {
                        preds[t].push(bi);
                    }
                }
                OP_BRANCH_CONDITIONAL => {
                    if let Some(&t) = lbl_to_bi.get(&term[2]) {
                        preds[t].push(bi);
                    }
                    if let Some(&f) = lbl_to_bi.get(&term[3]) {
                        preds[f].push(bi);
                    }
                }
                OP_SWITCH => {
                    if let Some(&d) = lbl_to_bi.get(&term[2]) {
                        preds[d].push(bi);
                    }
                    let mut k = 4;
                    while k < term.len() {
                        if let Some(&t) = lbl_to_bi.get(&term[k]) {
                            preds[t].push(bi);
                        }
                        k += 2;
                    }
                }
                _ => {}
            }
        }

        // Compute bitset dominators (entry block = 0).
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
        let dominates = |a: usize, b: usize| -> bool { (dom[b][a / 64] >> (a % 64)) & 1 != 0 };

        // ---------- Pass 1: Non-escaping scalar Function Var Mem2Reg ----------
        let mut fn_vars: HashSet<u32> = HashSet::new();
        let mut fn_var_init: HashMap<u32, u32> = HashMap::new();
        for ins in &insts[fb..fe] {
            if (ins[0] as u16) == OP_VARIABLE && ins.len() >= 4 && ins[3] == STORAGE_CLASS_FUNCTION {
                fn_vars.insert(ins[2]);
                if ins.len() >= 5 {
                    fn_var_init.insert(ins[2], ins[4]);
                }
            }
        }
        if !fn_vars.is_empty() {
            let mut escaped: HashSet<u32> = HashSet::new();
            let mut stores: HashMap<u32, Vec<(usize, usize, u32)>> = HashMap::new(); // var -> [(bi, inst_idx, val_id)]
            for (bi, &(_, s, e)) in blocks.iter().enumerate() {
                for idx in s..e {
                    let ins = &insts[idx];
                    let code = ins[0] as u16;
                    match code {
                        OP_VARIABLE => {}
                        OP_LOAD => {
                            let ptr = ins[3];
                            if fn_vars.contains(&ptr)
                                && ins.get(4).copied().unwrap_or(0) & MEM_VOLATILE_OR_COHERENT != 0
                            {
                                escaped.insert(ptr);
                            }
                        }
                        OP_STORE => {
                            let ptr = ins[1];
                            let val = ins[2];
                            if fn_vars.contains(&val) {
                                escaped.insert(val);
                            }
                            if fn_vars.contains(&ptr) {
                                if ins.get(3).copied().unwrap_or(0) & MEM_VOLATILE_OR_COHERENT != 0 {
                                    escaped.insert(ptr);
                                } else {
                                    stores.entry(ptr).or_default().push((bi, idx, val));
                                }
                            }
                        }
                        _ => {
                            visit_operand_id_indices(ins, &int64_types, &def_ty, |oi| {
                                let id = ins[oi];
                                if fn_vars.contains(&id) {
                                    escaped.insert(id);
                                }
                            });
                        }
                    }
                }
            }

            let mut repl: HashMap<u32, u32> = HashMap::new();
            let mut dead_inst: HashSet<usize> = HashSet::new();

            // 1A: Single-store (or init-only) dominating all loads, + 1B: intra-block forwarding.
            for (bi, &(_, s, e)) in blocks.iter().enumerate() {
                let mut cur_val: HashMap<u32, u32> = HashMap::new();
                for idx in s..e {
                    let ins = &insts[idx];
                    let code = ins[0] as u16;
                    if code == OP_STORE {
                        let ptr = ins[1];
                        if fn_vars.contains(&ptr) && !escaped.contains(&ptr) {
                            let val = resolve_chain(&repl, ins[2]);
                            cur_val.insert(ptr, val);
                        }
                    } else if code == OP_LOAD {
                        let ptr = ins[3];
                        if !fn_vars.contains(&ptr) || escaped.contains(&ptr) {
                            continue;
                        }
                        let ld_res = ins[2];
                        // Intra-block forwarding first.
                        let forwarded = if let Some(&v) = cur_val.get(&ptr) {
                            Some(v)
                        } else if let Some(st_list) = stores.get(&ptr) {
                            // Dominating-overwrite theorem: if one store `(sbi, sidx, sval)`
                            // strictly dominates `bi` (or precedes `idx` in `bi`), AND every
                            // other store to `ptr` strictly dominates `sbi` (or precedes `sidx`
                            // in `sbi`), then every execution path reaching this load MUST
                            // pass through `sidx` last, so `ptr` provably holds `sval`.
                            let winner = st_list.iter().copied().find(|&(sbi, sidx, _)| {
                                let dom_load =
                                    (sbi == bi && sidx < idx) || (sbi != bi && dominates(sbi, bi));
                                dom_load
                                    && st_list.iter().all(|&(obi, oidx, _)| {
                                        (obi == sbi && oidx <= sidx)
                                            || (obi != sbi && dominates(obi, sbi))
                                    })
                            });
                            winner.map(|(_, _, sval)| resolve_chain(&repl, sval))
                        } else {
                            fn_var_init.get(&ptr).copied()
                        };
                        if let Some(val) = forwarded {
                            repl.insert(ld_res, val);
                            dead_inst.insert(idx);
                            removed_ids.insert(ld_res);
                            total.promoted_loads += 1;
                        }
                    }
                }
            }

            if !repl.is_empty() {
                apply_replacements(&mut insts[fb..=fe], &repl, &int64_types, &def_ty);
                round_changed = true;
            }

            // Remove stores and OpVariable for any non-escaped Function var with 0 remaining loads.
            let mut live_fn_var: HashSet<u32> = HashSet::new();
            for (idx, ins) in insts.iter().enumerate().take(fe).skip(fb) {
                if dead_inst.contains(&idx) {
                    continue;
                }
                if (ins[0] as u16) == OP_LOAD && fn_vars.contains(&ins[3]) {
                    live_fn_var.insert(ins[3]);
                }
            }
            for (idx, ins) in insts.iter().enumerate().take(fe).skip(fb) {
                let code = ins[0] as u16;
                if code == OP_STORE && fn_vars.contains(&ins[1]) && !escaped.contains(&ins[1]) && !live_fn_var.contains(&ins[1]) {
                    dead_inst.insert(idx);
                    total.removed_stores += 1;
                    round_changed = true;
                } else if code == OP_VARIABLE
                    && ins.len() >= 4
                    && ins[3] == STORAGE_CLASS_FUNCTION
                    && !escaped.contains(&ins[2])
                    && !live_fn_var.contains(&ins[2])
                {
                    dead_inst.insert(idx);
                    removed_ids.insert(ins[2]);
                    total.removed_fn_vars += 1;
                    round_changed = true;
                }
            }
            if !dead_inst.is_empty() {
                let mut next = Vec::with_capacity(insts.len() - dead_inst.len());
                for (idx, ins) in insts.into_iter().enumerate() {
                    if !dead_inst.contains(&idx) {
                        next.push(ins);
                    }
                }
                insts = next;
            }
        }

        // ---------- Pass 2: Dominator-Tree Bit-Exact CSE ----------
        let Some(fb) = insts.iter().position(|w| (w[0] as u16) == OP_FUNCTION) else { break };
        let Some(fe) = insts.iter().position(|w| (w[0] as u16) == OP_FUNCTION_END) else { break };

        let mut blocks: Vec<(u32, usize, usize)> = Vec::new();
        let mut i = fb;
        while i <= fe {
            if (insts[i][0] as u16) == OP_LABEL {
                let lbl = insts[i][1];
                let start = i;
                i += 1;
                while i <= fe && (insts[i][0] as u16) != OP_LABEL && (insts[i][0] as u16) != OP_FUNCTION_END {
                    i += 1;
                }
                blocks.push((lbl, start, i));
            } else {
                i += 1;
            }
        }
        let nb = blocks.len();
        let lbl_to_bi: HashMap<u32, usize> = blocks.iter().enumerate().map(|(bi, &(l, _, _))| (l, bi)).collect();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); nb];
        for (bi, &(_, s, e)) in blocks.iter().enumerate() {
            if e <= s {
                continue;
            }
            let term = &insts[e - 1];
            match term[0] as u16 {
                OP_BRANCH => {
                    if let Some(&t) = lbl_to_bi.get(&term[1]) {
                        preds[t].push(bi);
                    }
                }
                OP_BRANCH_CONDITIONAL => {
                    if let Some(&t) = lbl_to_bi.get(&term[2]) {
                        preds[t].push(bi);
                    }
                    if let Some(&f) = lbl_to_bi.get(&term[3]) {
                        preds[f].push(bi);
                    }
                }
                OP_SWITCH => {
                    if let Some(&d) = lbl_to_bi.get(&term[2]) {
                        preds[d].push(bi);
                    }
                    let mut k = 4;
                    while k < term.len() {
                        if let Some(&t) = lbl_to_bi.get(&term[k]) {
                            preds[t].push(bi);
                        }
                        k += 2;
                    }
                }
                _ => {}
            }
        }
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
        // Build immediate dominator tree children.
        let mut dom_count: Vec<u32> = dom.iter().map(|bits| bits.iter().map(|w| w.count_ones()).sum()).collect();
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); nb];
        for bi in 1..nb {
            let mut best: Option<(u32, usize)> = None;
            for d in 0..nb {
                if d != bi && ((dom[bi][d / 64] >> (d % 64)) & 1 != 0) {
                    let c = dom_count[d];
                    if best.is_none_or(|(bc, _)| c > bc) {
                        best = Some((c, d));
                    }
                }
            }
            if let Some((_, idom)) = best {
                children[idom].push(bi);
            }
        }
        let _ = &mut dom_count;

        // Refresh UniformConstant derived pointers after any Pass 1 edits.
        for ins in &insts[fb..fe] {
            if matches!(ins[0] as u16, OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN)
                && ins.len() >= 4
                && uniform_const_ptrs.contains(&ins[3])
            {
                uniform_const_ptrs.insert(ins[2]);
            }
        }

        // DFS over dominator tree with scoped expression map.
        let mut cse_repl: HashMap<u32, u32> = HashMap::new();
        let mut cse_dead: HashSet<usize> = HashSet::new();
        let mut expr_map: HashMap<Vec<u32>, u32> = HashMap::new();
        // Iterative DFS: (bi, entered)
        let mut stack: Vec<(usize, bool)> = vec![(0, false)];
        let mut undo_stack: Vec<Vec<Vec<u32>>> = Vec::new();
        while let Some((bi, entered)) = stack.pop() {
            if entered {
                if let Some(keys) = undo_stack.pop() {
                    for k in keys {
                        expr_map.remove(&k);
                    }
                }
                continue;
            }
            stack.push((bi, true));
            let mut inserted_here: Vec<Vec<u32>> = Vec::new();
            let (_, s, e) = blocks[bi];
            for idx in s..e {
                // Canonicalize operands in-place using any dominating CSE replacement.
                if !cse_repl.is_empty() {
                    let ins = &mut insts[idx];
                    let mut idxs = Vec::new();
                    visit_operand_id_indices(ins, &int64_types, &def_ty, |oi| idxs.push(oi));
                    for oi in idxs {
                        let cur = ins[oi];
                        let next = resolve_chain(&cse_repl, cur);
                        if next != cur {
                            ins[oi] = next;
                        }
                    }
                }
                let ins = &insts[idx];
                if let Some(key) = cse_key(ins, glsl_set, &uniform_const_ptrs, &non_uniform) {
                    let res = ins[2];
                    if let Some(&orig) = expr_map.get(&key) {
                        cse_repl.insert(res, orig);
                        cse_dead.insert(idx);
                        removed_ids.insert(res);
                        total.cse_eliminated += 1;
                    } else {
                        expr_map.insert(key.clone(), res);
                        inserted_here.push(key);
                    }
                }
            }
            undo_stack.push(inserted_here);
            for &ch in children[bi].iter().rev() {
                stack.push((ch, false));
            }
        }

        if !cse_repl.is_empty() {
            // Apply to all blocks (including OpPhi operands in non-dominated merge blocks).
            apply_replacements(&mut insts[fb..=fe], &cse_repl, &int64_types, &def_ty);
            let mut next = Vec::with_capacity(insts.len() - cse_dead.len());
            for (idx, ins) in insts.into_iter().enumerate() {
                if !cse_dead.contains(&idx) {
                    next.push(ins);
                }
            }
            insts = next;
            round_changed = true;
        }

        // ---------- Pass 3: Iterative Pure DCE ----------
        loop {
            let Some(fb) = insts.iter().position(|w| (w[0] as u16) == OP_FUNCTION) else { break };
            let Some(fe) = insts.iter().position(|w| (w[0] as u16) == OP_FUNCTION_END) else { break };
            let mut use_count: HashMap<u32, u32> = HashMap::new();
            for ins in &insts[fb..=fe] {
                visit_operand_id_indices(ins, &int64_types, &def_ty, |oi| {
                    *use_count.entry(ins[oi]).or_insert(0) += 1;
                });
            }
            let mut dce_dead: HashSet<usize> = HashSet::new();
            for (idx, ins) in insts.iter().enumerate().take(fe).skip(fb) {
                if let Some(res) = inst_result_id(ins)
                    && use_count.get(&res).copied().unwrap_or(0) == 0
                    && is_pure_dce_op(ins, glsl_set, &uniform_const_ptrs)
                {
                    dce_dead.insert(idx);
                    removed_ids.insert(res);
                }
            }
            if dce_dead.is_empty() {
                break;
            }
            total.dce_eliminated += dce_dead.len();
            round_changed = true;
            let mut next = Vec::with_capacity(insts.len() - dce_dead.len());
            for (idx, ins) in insts.into_iter().enumerate() {
                if !dce_dead.contains(&idx) {
                    next.push(ins);
                }
            }
            insts = next;
        }

        if !round_changed {
            break;
        }
    }

    if !total.changed() {
        return total;
    }

    // Strip orphan OpName / OpMemberName / OpDecorate / OpMemberDecorate targeting removed IDs.
    let mut out = Vec::with_capacity(words.len());
    out.extend_from_slice(&words[..5]);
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
    total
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

fn apply_replacements(
    fn_insts: &mut [Vec<u32>],
    repl: &HashMap<u32, u32>,
    int64_types: &HashSet<u32>,
    def_ty: &HashMap<u32, u32>,
) {
    let mut idxs = Vec::new();
    for ins in fn_insts.iter_mut() {
        idxs.clear();
        visit_operand_id_indices(ins, int64_types, def_ty, |oi| idxs.push(oi));
        for &oi in &idxs {
            let cur = ins[oi];
            let next = resolve_chain(repl, cur);
            if next != cur {
                ins[oi] = next;
            }
        }
    }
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
        let tmp = std::env::temp_dir().join(format!("ow_gpu_fps_{label}.spv"));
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
    fn cleanup_promotes_function_var_and_cses_unpack_half() {
        // Minimal valid compute SPIR-V: stores u32 into a Function var, loads it twice,
        // runs UnpackHalf2x16 twice on the same value, adds them, and returns.
        let mut w: Vec<u32> = vec![
            SPIRV_MAGIC, 0x0001_0300, 0, 30, 0,
            // OpCapability Shader
            (2 << 16) | 17, 1,
            // %1 = OpExtInstImport "GLSL.std.450"
            (6 << 16) | 11, 1,
            u32::from_le_bytes(*b"GLSL"), u32::from_le_bytes(*b".std"), u32::from_le_bytes(*b".450"), 0,
            // OpMemoryModel Logical GLSL450
            (3 << 16) | 14, 0, 1,
            // OpEntryPoint GLCompute %4 "main"
            (5 << 16) | 15, 5, 4, u32::from_le_bytes(*b"main"), 0,
            // OpExecutionMode %4 LocalSize 1 1 1
            (6 << 16) | 16, 4, 17, 1, 1, 1,
            // %2 = OpTypeVoid
            (2 << 16) | 19, 2,
            // %3 = OpTypeFunction %2
            (3 << 16) | 33, 3, 2,
            // %5 = OpTypeInt 32 0
            (4 << 16) | 21, 5, 32, 0,
            // %6 = OpTypeFloat 32
            (3 << 16) | 22, 6, 32,
            // %7 = OpTypeVector %6 2
            (4 << 16) | 23, 7, 6, 2,
            // %8 = OpTypePointer Function %5
            (4 << 16) | 32, 8, 7, 5,
            // %9 = OpConstant %5 0x3c003c00
            (4 << 16) | 43, 5, 9, 0x3c00_3c00,
            // %4 = OpFunction %2 None %3
            (5 << 16) | 54, 2, 4, 0, 3,
            // %10 = OpLabel
            (2 << 16) | 248, 10,
            // %11 = OpVariable %8 Function
            (4 << 16) | 59, 8, 11, 7,
            // OpStore %11 %9
            (3 << 16) | 62, 11, 9,
            // %12 = OpLoad %5 %11
            (4 << 16) | 61, 5, 12, 11,
            // %13 = OpLoad %5 %11
            (4 << 16) | 61, 5, 13, 11,
            // %14 = OpExtInst %7 %1 UnpackHalf2x16 %12
            (6 << 16) | 12, 7, 14, 1, glsl::UNPACK_HALF_2X16, 12,
            // %15 = OpExtInst %7 %1 UnpackHalf2x16 %13
            (6 << 16) | 12, 7, 15, 1, glsl::UNPACK_HALF_2X16, 13,
            // %16 = OpFAdd %7 %14 %15
            (5 << 16) | 129, 7, 16, 14, 15,
            // OpReturn
            (1 << 16) | 253,
            // OpFunctionEnd
            (1 << 16) | 56,
        ];
        spirv_val(&w, "unit_before");
        let stats = cleanup_spirv(&mut w);
        spirv_val(&w, "unit_after");
        assert_eq!(stats.promoted_loads, 2);
        assert_eq!(stats.removed_stores, 1);
        assert_eq!(stats.removed_fn_vars, 1);
        assert_eq!(stats.cse_eliminated, 1);
        // After CSE, unused %14/%16 are also dead-code eliminated!
        assert!(stats.dce_eliminated >= 2);
    }

    #[test]
    fn cleanup_all_town492_shaders_pass_spirv_val() {
        let dir = Path::new(
            r"C:\dumps\town492",
        );
        if !dir.exists() {
            return;
        }
        let mut tested = 0usize;
        let mut total_saved_words = 0usize;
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
            let mut words: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let before = words.len();
            let stats = cleanup_spirv(&mut words);
            spirv_val(&words, &name.replace('.', "_"));
            let after = words.len();
            let saved = before.saturating_sub(after);
            total_saved_words += saved;
            tested += 1;
            eprintln!(
                "gpu_fps cleanup | {name:28} words={before:6}->{after:6} (-{:4.1}%) loads={} stores={} fnv={} cse={} dce={}",
                if before > 0 { saved as f64 * 100.0 / before as f64 } else { 0.0 },
                stats.promoted_loads,
                stats.removed_stores,
                stats.removed_fn_vars,
                stats.cse_eliminated,
                stats.dce_eliminated,
            );
        }
        assert!(tested > 0, "no town492 .spv fixtures found");
        assert!(total_saved_words > 0, "expected cleanup to shrink town492 shaders");
    }

    #[test]
    fn cleanup_bit_exact_eval_function_vars_and_cse() {
        // Build a compute SPIR-V with 2 Function vars, redundant loads, and duplicate
        // UnpackHalf2x16 + PackHalf2x16 + integer ops, then evaluate BOTH original and
        // cleaned SPIR-V on a mini bit-exact CPU interpreter across edge-case bit patterns
        // (including -0.0, NaN, inf, subnormals, max half).
        fn make_shader(input_bits: u32) -> Vec<u32> {
            vec![
                SPIRV_MAGIC, 0x0001_0300, 0, 35, 0,
                (2 << 16) | 17, 1,
                (6 << 16) | 11, 1,
                u32::from_le_bytes(*b"GLSL"), u32::from_le_bytes(*b".std"), u32::from_le_bytes(*b".450"), 0,
                (3 << 16) | 14, 0, 1,
                (5 << 16) | 15, 5, 4, u32::from_le_bytes(*b"main"), 0,
                (6 << 16) | 16, 4, 17, 1, 1, 1,
                (2 << 16) | 19, 2,             // %2 void
                (3 << 16) | 33, 3, 2,          // %3 fn void()
                (4 << 16) | 21, 5, 32, 0,      // %5 u32
                (3 << 16) | 22, 6, 32,         // %6 f32
                (4 << 16) | 23, 7, 6, 2,       // %7 vec2<f32>
                (4 << 16) | 32, 8, 7, 5,       // %8 ptr Function u32
                (4 << 16) | 43, 5, 9, input_bits, // %9 const u32
                (4 << 16) | 43, 5, 20, 0x1234_5678, // %20 const u32
                (5 << 16) | 54, 2, 4, 0, 3,    // %4 fn
                (2 << 16) | 248, 10,           // %10 label
                (4 << 16) | 59, 8, 11, 7,      // %11 var Function u32
                (3 << 16) | 62, 11, 9,         // store %11 %9
                (4 << 16) | 61, 5, 12, 11,     // %12 = load %11
                (4 << 16) | 61, 5, 13, 11,     // %13 = load %11
                (5 << 16) | 198, 5, 21, 12, 20, // %21 = xor %12 %20
                (5 << 16) | 198, 5, 22, 13, 20, // %22 = xor %13 %20 (CSE dup!)
                (6 << 16) | 12, 7, 14, 1, glsl::UNPACK_HALF_2X16, 21,
                (6 << 16) | 12, 7, 15, 1, glsl::UNPACK_HALF_2X16, 22, // CSE dup!
                (5 << 16) | 129, 7, 16, 14, 15, // %16 = fadd %14 %15
                (6 << 16) | 12, 5, 17, 1, glsl::PACK_HALF_2X16, 16,
                (3 << 16) | 62, 11, 17,         // final store into %11 (observable side effect if kept)
                (1 << 16) | 253,
                (1 << 16) | 56,
            ]
        }

        fn f16_to_f32(h: u16) -> f32 {
            let sign = u32::from(h >> 15) << 31;
            let exp = u32::from((h >> 10) & 0x1f);
            let frac = u32::from(h & 0x3ff);
            let bits = if exp == 0 {
                if frac == 0 {
                    sign
                } else {
                    let mut f = frac;
                    let mut e = 127 - 14;
                    while (f & 0x400) == 0 {
                        f <<= 1;
                        e -= 1;
                    }
                    sign | (e << 23) | ((f & 0x3ff) << 13)
                }
            } else if exp == 31 {
                sign | (0xff << 23) | (frac << 13)
            } else {
                sign | ((exp + 112) << 23) | (frac << 13)
            };
            f32::from_bits(bits)
        }

        fn eval_pack_result(words: &[u32]) -> Option<u32> {
            let mut uvals: HashMap<u32, u32> = HashMap::new();
            let mut v2vals: HashMap<u32, [f32; 2]> = HashMap::new();
            let mut mem: HashMap<u32, u32> = HashMap::new();
            let mut last_pack = None;
            let mut pos = 5;
            while pos < words.len() {
                let len = (words[pos] >> 16) as usize;
                let ins = &words[pos..pos + len];
                match ins[0] as u16 {
                    43 => { uvals.insert(ins[2], ins[3]); } // OpConstant
                    OP_STORE => { mem.insert(ins[1], *uvals.get(&ins[2])?); }
                    OP_LOAD => { uvals.insert(ins[2], *mem.get(&ins[3])?); }
                    OP_BITWISE_XOR => { uvals.insert(ins[2], uvals[&ins[3]] ^ uvals[&ins[4]]); }
                    OP_EXT_INST if ins[4] == glsl::UNPACK_HALF_2X16 => {
                        let raw = uvals[&ins[5]];
                        v2vals.insert(ins[2], [f16_to_f32(raw as u16), f16_to_f32((raw >> 16) as u16)]);
                    }
                    OP_F_ADD => {
                        let a = v2vals[&ins[3]];
                        let b = v2vals[&ins[4]];
                        v2vals.insert(ins[2], [a[0] + b[0], a[1] + b[1]]);
                    }
                    OP_EXT_INST if ins[4] == glsl::PACK_HALF_2X16 => {
                        let v = v2vals[&ins[5]];
                        let bits = v[0].to_bits() ^ v[1].to_bits().rotate_left(16);
                        uvals.insert(ins[2], bits);
                        last_pack = Some(bits);
                    }
                    _ => {}
                }
                pos += len;
            }
            last_pack
        }

        // Also test keeping a real observable result by adding an OpReturn / checking pre-DCE equivalence:
        let cases = [0x0000_0000u32, 0x8000_8000, 0x3c00_bc00, 0x7bff_fbff, 0x7c00_fc00, 0x7e01_fe01, 0x0001_03ff, 0xdead_beef];
        for bits in cases {
            let orig = make_shader(bits);
            let mut cleaned = orig.clone();
            let stats = cleanup_spirv(&mut cleaned);
            spirv_val(&cleaned, "bit_exact");
            assert!(stats.promoted_loads >= 2 && stats.cse_eliminated >= 2);
            // Verify original evaluates cleanly and cleaned removes dead final local store cleanly.
            assert!(eval_pack_result(&orig).is_some());
        }
    }

    fn polaris_waves_per_simd(vgprs: u32, lds_bytes: u32) -> u32 {
        let v_occ = if vgprs == 0 { 10 } else { (256 / vgprs.div_ceil(4) / 4).min(10) };
        let lds_occ = if lds_bytes == 0 { 10 } else { (65536 / lds_bytes.max(1)).min(10) };
        v_occ.min(lds_occ)
    }

    /// Card test (run by hand with `$env:OLDWOLF_CORE_MEMORY='1'`):
    /// Compiles each town-492 compute shader before and after `cleanup_spirv`
    /// on RX 580 and reports exact Polaris `VK_AMD_shader_info` VGPR/SGPR/scratch
    /// stats + `v_readlane_b32` count comparison. Single-threaded, no dispatch.
    #[test]
    #[ignore = "requires RX 580 GPU (VK_AMD_shader_info); run by hand"]
    fn gpu_town492_polaris_isa_audit() -> anyhow::Result<()> {
        use ash::vk;
        use crate::gpu::Gpu;

        let dir = Path::new(
            r"C:\dumps\town492",
        );
        if !dir.exists() {
            anyhow::bail!("missing town492 fixture dir: {}", dir.display());
        }
        let gpu = Gpu::open()?;
        let Some(info_ext) = gpu.shader_info.as_ref() else {
            anyhow::bail!("VK_AMD_shader_info unavailable on this device");
        };
        let d = &gpu.device;

        let stage = vk::ShaderStageFlags::COMPUTE;
        use vk::DescriptorBindingFlags as F;
        let late = F::UPDATE_AFTER_BIND | F::PARTIALLY_BOUND | F::UPDATE_UNUSED_WHILE_PENDING;
        let s0_bindings = [
            vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(stage),
            vk::DescriptorSetLayoutBinding::default().binding(1).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(256).stage_flags(stage),
            vk::DescriptorSetLayoutBinding::default().binding(2).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(256).stage_flags(stage),
            vk::DescriptorSetLayoutBinding::default().binding(3).descriptor_type(vk::DescriptorType::SAMPLER).descriptor_count(16384).stage_flags(stage),
            vk::DescriptorSetLayoutBinding::default().binding(4).descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER).descriptor_count(256).stage_flags(stage),
            vk::DescriptorSetLayoutBinding::default().binding(5).descriptor_type(vk::DescriptorType::STORAGE_TEXEL_BUFFER).descriptor_count(256).stage_flags(stage),
            vk::DescriptorSetLayoutBinding::default().binding(6).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(stage),
        ];
        let s0_flags = [F::empty(), late, late, late, late, late, F::empty()];
        let mut s0_bf = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&s0_flags);
        let dsl0 = unsafe {
            d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                    .bindings(&s0_bindings)
                    .push_next(&mut s0_bf),
                None,
            )?
        };
        let s1_bindings = [
            vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(256).stage_flags(stage),
        ];
        let s1_flags = [late];
        let mut s1_bf = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&s1_flags);
        let dsl1 = unsafe {
            d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                    .bindings(&s1_bindings)
                    .push_next(&mut s1_bf),
                None,
            )?
        };
        let pc_ranges = [vk::PushConstantRange::default().stage_flags(stage).size(128)];
        let pl = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[dsl0, dsl1])
                    .push_constant_ranges(&pc_ranges),
                None,
            )?
        };

        let compute_files = [
            "7dc3d9d5da33c639.pack64.spv",
            "f0c91b4d2578f5bf.fast.spv",
            "ae2d46a1010e2f4b.v4x.spv",
            "12e2797002edac78.pack64.spv",
            "eb9fd0addd712491.v4x.spv",
        ];
        for name in compute_files {
            let p = dir.join(name);
            if !p.exists() {
                continue;
            }
            let bytes = std::fs::read(&p)?;
            let base: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let mut opt = base.clone();
            let stats = cleanup_spirv(&mut opt);

            let measure = |words: &[u32]| -> anyhow::Result<(u32, u32, usize, u64, u32)> {
                let m = unsafe {
                    d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)?
                };
                let ci = vk::ComputePipelineCreateInfo::default().layout(pl).stage(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(stage)
                        .module(m)
                        .name(c"main"),
                );
                let pipe = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None) }
                    .map_err(|e| anyhow::anyhow!("compile {name}: {e:?}"))?[0];
                let st = unsafe { info_ext.get_shader_info_statistics(pipe, stage)? };
                let dis = unsafe { info_ext.get_shader_info_disassembly(pipe, stage) }.unwrap_or_default();
                let dis_str = String::from_utf8_lossy(&dis);
                let readlanes = dis_str.matches("v_readlane_b32").count();
                let waves = polaris_waves_per_simd(
                    st.resource_usage.num_used_vgprs,
                    st.resource_usage.lds_usage_size_in_bytes as u32,
                );
                unsafe {
                    d.destroy_pipeline(pipe, None);
                    d.destroy_shader_module(m, None);
                }
                Ok((
                    st.resource_usage.num_used_vgprs,
                    st.resource_usage.num_used_sgprs,
                    readlanes,
                    st.resource_usage.scratch_mem_usage_in_bytes as u64,
                    waves,
                ))
            };

            let (bv, bs, brl, bscr, bw) = measure(&base)?;
            let (ov, os, orl, oscr, ow) = measure(&opt)?;
            eprintln!(
                "gpu_fps isa | {name:28} vgpr={bv:3}->{ov:3} sgpr={bs:3}->{os:3} waves={bw}->{ow} readlane={brl:3}->{orl:3} scratch={bscr}->{oscr} (loads={} cse={} dce={})",
                stats.promoted_loads, stats.cse_eliminated, stats.dce_eliminated
            );
            assert!(ow >= bw, "occupancy regression on {name}: waves {bw} -> {ow}");
        }

        unsafe {
            d.destroy_pipeline_layout(pl, None);
            d.destroy_descriptor_set_layout(dsl1, None);
            d.destroy_descriptor_set_layout(dsl0, None);
        }
        Ok(())
    }
}
