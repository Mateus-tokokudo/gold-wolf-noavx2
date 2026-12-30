//! OW-PACK64: pack two 32-thread compute workgroups into one 64-lane RX 580 wave.
//!
//! Kept outside `src/spirv` (like `root_bounds.rs`) so `OLDWOLF_COMPILER_STAMP`
//! and `OLDWOLF_SPIRV_V2_STAMP` stay bit-identical for every other program.
//!
//! Transform (generalized for any `tx * ty * tz == 32` with power-of-two `tz`,
//! including `8x4x1`, `32x1x1`, and `4x4x2`):
//! 1. Double Z: `OpExecutionMode %entry LocalSize tx ty tz` -> `tx ty (tz * 2)`.
//!    - `half = (tz == 1) ? li.z : (li.z >> log2(tz))` (`0` = lanes `0..31`, `1` = lanes `32..63`).
//!    - When `tz > 1`, original `LocalInvocationId.z` reads are masked to `li.z & (tz - 1)`.
//! 2. Virtual `WorkgroupId.x`: `virt_gx = (WorkgroupId.x << 1) | half`.
//! 3. Odd-group guard at entry via two free push-constant words (`PUSH_LO = 30`,
//!    `PUSH_HI = 31`):
//!    - Direct (`hi == 0`): `orig_gx = lo`.
//!    - Indirect (`hi != 0`): `orig_gx = *(PhysicalStorageBuffer u32*)(u64(lo, hi & 0x7FFF_FFFF))`
//!      (word 3 of the 16-byte `indirect_guard` staging slot, written on GPU with zero wait).
//!    - If `virt_gx >= orig_gx` (`OpUGreaterThanEqual`, opcode 174), branch directly to `OpReturn`.
//! 4. Stale `< 32` `SubgroupLocalInvocationId` select repair (`select(lane < 32, X, 0)` -> `X`)
//!    for older `shader-v4x` `.owc` files (`41686a94`, `84af4f9f`, `9306425d`, `a12fa9d6`,
//!    `1ae36c49`, `eb9fd0ad`, `d8b303b4`, `12e27970`).
//! 5. Unified Half-Wave Subgroup Helper (`HalfWave`): keeps every wave op isolated to
//!    lanes `0..31` and `32..63` apart, using RX 580 (`25.8.1`) verified `COMPUTE` features
//!    (`BASIC`, `VOTE`, `ARITHMETIC`, `BALLOT`, `SHUFFLE`, `SHUFFLE_RELATIVE`, `CLUSTERED`, `QUAD`):
//!    - `BitwiseOr/And/Xor`, `IAdd/FAdd`, `SMin/UMin/FMin/SMax/UMax/FMax`:
//!      `Reduce` -> `ClusteredReduce` (`ClusterSize = 32`); `InclusiveScan`/`ExclusiveScan`
//!      -> 5-step intra-half `Shuffle` prefix scan.
//!    - `BroadcastFirst` -> `Shuffle(val, (lane & ~31) | FindILsb(half_ballot(true)))`
//!      (guarantees dual-half independent progress & termination in waterfall loops).
//!    - `Broadcast` / unmasked `Shuffle` -> `Shuffle(val, (lane & ~31) | (id & 31))`.
//!    - Wave32-only `Ballot` (only `.x` extracted) -> `uvec4(half_ballot, 0, 0, 0)`
//!      (ballots that already extract both `.x` and `.y` are left untouched).
//!    - `BallotBitCount` (`mbcnt`) -> `BitCount(half_ballot [& lt_mask | le_mask])`.
//!    - Non-`BINDING_USAGE` `Elect`, `All`, `Any`, `AllEqual` -> half-wave ballot/broadcast forms
//!      (`BINDING_USAGE` `AllEqual`+`Elect`+`OpAtomicOr` on `set=0, binding=6` stays untouched).
//! 6. Workgroup LDS splitting (`d8b303b4`, `128424b3`): doubles `Workgroup` array size
//!    `N -> 2*N` (checked `<= 32 KiB`) and offsets every `OpAccessChain` by `half * N`.

use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    sync::OnceLock,
};

pub(super) const PUSH_LO: u32 = 30;
pub(super) const PUSH_HI: u32 = 31;
pub(super) const INDIRECT_HI_TAG: u32 = 0x8000_0000;

const PACK64_MAGIC: u32 = 0x3436_574F; // "OW64"
const PACK64_VERSION: u32 = 3;
const MAX_DOUBLED_LDS_BYTES: u32 = 32_768; // RX 580 maxComputeSharedMemorySize

// SPIR-V opcodes & constants (every value cross-checked against Vulkan SDK spirv.h
// and verified by unit test `pack64_opcode_constants_match_spirv_spec`).
const OP_EXT_INST_IMPORT: u16 = 11;
const OP_EXT_INST: u16 = 12;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_FALSE: u16 = 42;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_COPY_OBJECT: u16 = 83;
const OP_CONVERT_U_TO_PTR: u16 = 120;
const OP_BITCAST: u16 = 124;
const OP_I_ADD: u16 = 128;
const OP_F_ADD: u16 = 129;
const OP_I_SUB: u16 = 130;
const OP_I_MUL: u16 = 132;
const OP_LOGICAL_NOT: u16 = 168;
const OP_SELECT: u16 = 169;
const OP_I_EQUAL: u16 = 170;
const OP_I_NOT_EQUAL: u16 = 171;
const OP_U_GREATER_THAN_EQUAL: u16 = 174;
const OP_U_LESS_THAN: u16 = 176;
const OP_F_ORD_EQUAL: u16 = 180;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_XOR: u16 = 198;
const OP_BITWISE_AND: u16 = 199;
const OP_BIT_COUNT: u16 = 205;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_MEMORY_BARRIER: u16 = 225;
const OP_PHI: u16 = 245;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;

// OpGroupNonUniform* opcodes (spirv.h)
const OP_GROUP_NON_UNIFORM_ELECT: u16 = 333;
const OP_GROUP_NON_UNIFORM_ALL: u16 = 334;
const OP_GROUP_NON_UNIFORM_ANY: u16 = 335;
const OP_GROUP_NON_UNIFORM_ALL_EQUAL: u16 = 336;
const OP_GROUP_NON_UNIFORM_BROADCAST: u16 = 337;
const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
const OP_GROUP_NON_UNIFORM_I_ADD: u16 = 349;
const OP_GROUP_NON_UNIFORM_F_ADD: u16 = 350;
const OP_GROUP_NON_UNIFORM_S_MIN: u16 = 353;
const OP_GROUP_NON_UNIFORM_U_MIN: u16 = 354;
const OP_GROUP_NON_UNIFORM_F_MIN: u16 = 355;
const OP_GROUP_NON_UNIFORM_S_MAX: u16 = 356;
const OP_GROUP_NON_UNIFORM_U_MAX: u16 = 357;
const OP_GROUP_NON_UNIFORM_F_MAX: u16 = 358;
const OP_GROUP_NON_UNIFORM_BITWISE_AND: u16 = 359;
const OP_GROUP_NON_UNIFORM_BITWISE_OR: u16 = 360;
const OP_GROUP_NON_UNIFORM_BITWISE_XOR: u16 = 361;

// GLSL.std.450 extended instruction IDs
const GLSL450_F_MIN: u32 = 37;
const GLSL450_U_MIN: u32 = 38;
const GLSL450_S_MIN: u32 = 39;
const GLSL450_F_MAX: u32 = 40;
const GLSL450_U_MAX: u32 = 41;
const GLSL450_S_MAX: u32 = 42;
const GLSL450_FIND_I_LSB: u32 = 73;

const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;
const DECORATION_BUILT_IN: u32 = 11;
const DECORATION_BINDING: u32 = 33;
const DECORATION_DESCRIPTOR_SET: u32 = 34;
const BUILTIN_NUM_WORKGROUPS: u32 = 24;
const BUILTIN_WORKGROUP_ID: u32 = 26;
const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;
const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
const BUILTIN_LOCAL_INVOCATION_INDEX: u32 = 29;
const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
const STORAGE_INPUT: u32 = 1;
const STORAGE_WORKGROUP: u32 = 4;
const STORAGE_PUSH_CONSTANT: u32 = 9;
const STORAGE_PHYSICAL_STORAGE_BUFFER: u32 = 5349;
const CAP_INT64: u32 = 11;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const CAP_GROUP_NON_UNIFORM_CLUSTERED: u32 = 67;
const CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;
const SCOPE_SUBGROUP: u32 = 3;
const GROUP_OP_REDUCE: u32 = 0;
const GROUP_OP_INCLUSIVE_SCAN: u32 = 1;
const GROUP_OP_EXCLUSIVE_SCAN: u32 = 2;
const GROUP_OP_CLUSTERED_REDUCE: u32 = 3;
const MEMORY_ACCESS_ALIGNED: u32 = 0x2;

/// `OLDWOLF_CS_PACK64_KEYS=<file>`: lines `<16 or 32 hex key>` of compute
/// programs eligible for `.w64` 2-group wave64 packing when `CS_PACK64=1`.
/// Optional `OLDWOLF_CS_PACK64_GROUPS=three,safe,needs_work` filters keys under
/// `# [group:<name>]` headers in the list file (unset / `all` enables every group).
/// Empty when `OLDWOLF_CS_PACK64_KEYS` is unset, so nothing is packed unless explicitly listed.
pub(super) fn listed(hash_or_name: &str) -> bool {
    if crate::programs::enabled() {
        return crate::programs::get(hash_or_name).has("pack");
    }
    static KEYS: OnceLock<HashSet<String>> = OnceLock::new();
    let keys = KEYS.get_or_init(|| {
        let Some(path) = std::env::var_os("OLDWOLF_CS_PACK64_KEYS")
            .filter(|v| !v.is_empty() && v != "0")
        else {
            return HashSet::new();
        };
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        let groups_env = std::env::var("OLDWOLF_CS_PACK64_GROUPS").ok();
        let set = parse_keys_for_groups(&text, groups_env.as_deref());
        eprintln!(
            "oldwolf cs pack64 keys | file={} groups={} listed={}",
            Path::new(&path).display(),
            groups_env.as_deref().unwrap_or("all"),
            set.len()
        );
        set
    });
    hash_or_name
        .get(..16)
        .is_some_and(|k| keys.contains(&k.to_ascii_lowercase()))
}

/// Programs proven equal texel for texel on the RX 580 (25.8.1) in single and
/// packed form, direct and indirect, even and odd X, with no fewer waves per SIMD
/// and no scratch (`pack64_keys_all.txt`, groups `three` and `needs_work`).
/// They pack under the live switch `CS_PACK64_PROVEN`, with no key file.
pub(super) const PROVEN: [&str; 8] = [
    "41686a940d532450", // CS_ScreenProbes_FinalGather_A, 8x4x1
    "84af4f9f1f75cb74", // CS_ScreenProbes_FinalGather_B, 8x4x1
    "7dc3d9d5da33c639", // CS_ScreenProbes_TemporalResolve, 8x4x1
    "9306425d9a310e1f", // CS_Gather_Classified_fog_A, 8x4x1
    "a12fa9d603951778", // CS_Gather_Classified_fog_B, 8x4x1
    "1ae36c49cfcd1399", // CS_Gather_Classified_fog_C, 8x4x1
    "6697dff15287e544", // CS_GatherRaymarchedLocalLightsClassified16, 8x4x1
    "b80cd30e37e3fa05", // CS_ShadeAlpha, 4x4x2
];

/// Whether `hash_or_name` is one of [`PROVEN`].
pub(super) fn proven(hash_or_name: &str) -> bool {
    hash_or_name
        .get(..16)
        .is_some_and(|k| PROVEN.iter().any(|p| p.eq_ignore_ascii_case(k)))
}

/// Heavy low-call-count (1-2 calls/frame) `LocalSize == 32` compute shaders
/// where indirect `guard_dispatch` (~10 us) is far smaller than the Wave64 win.
/// High-frequency / often-empty indirect shaders (`38b8a084` 216x, `e30970f1`
/// 207x, `010a50ce` 113x, etc.) must NOT pay per-call `guard_dispatch` + barrier
/// when `TITLE_DISPATCH_ARGS=1` otherwise runs them guard-free.
const AUTO_INDIRECT_HEAVY: [&str; 22] = [
    // Tier 1 (pure SIMD or BroadcastFirst only, no LDS, no barriers):
    "12e2797002edac78", // 1.00 ms empty sky, 8x4x1
    "d1fcdc5d2ef562ad", // 1.35 ms hill, 8x4x1
    "e973825fc2848474", // 0.81 ms hill / 0.62 ms city, 8x4x1
    "82a2ad6d07417d36", // 0.16 ms sky / 0.13 ms hill, 32x1x1
    "cb90a66c7fe122aa", // 0.33 ms city, 32x1x1
    "c370c808bf9c6821", // 0.16 ms city / 0.09 ms hill, 32x1x1
    "893cc258325dc851", // 0.11 ms city, 8x4x1
    "f21d383aadc494ab", // 0.10 ms city, 8x4x1
    "ffc869ca31545a7a", // 0.05 ms sky, 32x1x1
    // Tier 2 (HalfWave subgroup ops and/or LDS doubling, enabled at CS_PACK64_AUTO=2):
    "5cf00dc39042edaf", // 3.32 ms city shadowmask, 4x8x1
    "67c7adf8860414ca", // 0.52 ms city, 8x4x1
    "2fe078146e7045ff", // 0.52 ms city, 8x4x1
    "39f0e9aeb156a61c", // 0.53 ms city / 0.34 ms hill, 32x1x1
    "36f04a4ed0ad1d9b", // 0.44 ms sky / 0.25 ms hill, 32x1x1
    "3592426e3e9142d8", // 0.26 ms hill, 8x4x1
    "a3d1a26ad0c8c2cd", // 0.26 ms sky / 0.21 ms hill, 2x2x8
    "b48d48f8304e5bd3", // 0.31 ms city, 32x1x1
    "5b6eed17c131f881", // 0.38 ms city / 0.23 ms sky, 32x1x1
    "011b13682ce3fd48", // 0.21 ms city, 32x1x1
    "b7c5accc2ce7d54d", // 0.19 ms sky, 32x1x1
    "b9b268b29e02d2e3", // 0.18 ms sky, 32x1x1
    "e35b7de6a9d2bfd4", // 0.13 ms city, 32x1x1
];

pub(super) fn auto_indirect_allowed(hash_or_name: &str) -> bool {
    hash_or_name
        .get(..16)
        .is_some_and(|k| AUTO_INDIRECT_HEAVY.iter().any(|p| p.eq_ignore_ascii_case(k)))
}

/// The shapes the rewrite handles: 32 threads, Z a power of two.
pub(super) fn shape_fits(threads: [u32; 3]) -> bool {
    threads[2].is_power_of_two()
        && threads[0].saturating_mul(threads[1]).saturating_mul(threads[2]) == 32
}

/// Fast single-pass classification of a compute SPIR-V module for `CS_PACK64_AUTO`:
/// - `0`: ineligible (not 32 threads, barriers, forbidden builtins, or unsupported subgroup ops)
/// - `1`: Tier 1 safe (no Workgroup LDS, no barriers, pure SIMD or `BroadcastFirst` only)
/// - `2`: Tier 2 rewrite-eligible (uses supported HalfWave subgroup ops and/or Workgroup LDS)
pub(super) fn auto_tier(words: &[u32]) -> u8 {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return 0;
    }
    let mut entry_fn = 0u32;
    let mut local_size = [0u32; 3];
    let mut wg_var = 0u32;
    let mut li_var = 0u32;
    let mut pc_var = 0u32;
    let mut has_lds = false;
    let mut has_tier2_gn = false;
    let mut at = 5usize;
    while at < words.len() {
        let header = words[at];
        let len = (header >> 16) as usize;
        if len == 0 || at + len > words.len() {
            return 0;
        }
        let opcode = header as u16;
        let ops = &words[at + 1..at + len];
        match opcode {
            OP_ENTRY_POINT if ops.len() >= 2 && ops[0] == EXEC_MODEL_GL_COMPUTE => {
                entry_fn = ops[1];
            }
            OP_EXECUTION_MODE if ops.len() >= 5 && ops[1] == EXEC_MODE_LOCAL_SIZE => {
                if entry_fn == 0 || ops[0] == entry_fn {
                    local_size = [ops[2], ops[3], ops[4]];
                }
            }
            OP_DECORATE if ops.len() >= 3 && ops[1] == DECORATION_BUILT_IN => match ops[2] {
                BUILTIN_WORKGROUP_ID => wg_var = ops[0],
                BUILTIN_LOCAL_INVOCATION_ID => li_var = ops[0],
                BUILTIN_NUM_WORKGROUPS
                | BUILTIN_GLOBAL_INVOCATION_ID
                | BUILTIN_LOCAL_INVOCATION_INDEX => return 0,
                _ => {}
            },
            OP_VARIABLE if ops.len() >= 3 => {
                if ops[2] == STORAGE_WORKGROUP {
                    has_lds = true;
                } else if ops[2] == STORAGE_PUSH_CONSTANT {
                    pc_var = ops[1];
                }
            }
            OP_CONTROL_BARRIER | OP_MEMORY_BARRIER => return 0,
            OP_GROUP_NON_UNIFORM_BROADCAST_FIRST => {}
            OP_GROUP_NON_UNIFORM_ELECT
            | OP_GROUP_NON_UNIFORM_ALL
            | OP_GROUP_NON_UNIFORM_ANY
            | OP_GROUP_NON_UNIFORM_ALL_EQUAL
            | OP_GROUP_NON_UNIFORM_BROADCAST
            | OP_GROUP_NON_UNIFORM_BALLOT
            | OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT
            | OP_GROUP_NON_UNIFORM_SHUFFLE
            | OP_GROUP_NON_UNIFORM_I_ADD
            | OP_GROUP_NON_UNIFORM_F_ADD
            | OP_GROUP_NON_UNIFORM_S_MIN
            | OP_GROUP_NON_UNIFORM_U_MIN
            | OP_GROUP_NON_UNIFORM_F_MIN
            | OP_GROUP_NON_UNIFORM_S_MAX
            | OP_GROUP_NON_UNIFORM_U_MAX
            | OP_GROUP_NON_UNIFORM_F_MAX
            | OP_GROUP_NON_UNIFORM_BITWISE_AND
            | OP_GROUP_NON_UNIFORM_BITWISE_OR
            | OP_GROUP_NON_UNIFORM_BITWISE_XOR => {
                has_tier2_gn = true;
            }
            332..=366 => return 0,
            _ => {}
        }
        at += len;
    }
    if entry_fn == 0 || wg_var == 0 || li_var == 0 || pc_var == 0 || !shape_fits(local_size) {
        return 0;
    }
    if !has_lds && !has_tier2_gn { 1 } else { 2 }
}

fn parse_keys(text: &str) -> HashSet<String> {
    parse_keys_for_groups(text, None)
}

/// Parses a pack64 key list file, optionally filtering `# [group:<name>]` sections.
/// When `groups_filter` is `None`, empty, or `"all"`, every key in the file is returned.
/// Keys appearing before any `# [group:...]` header belong to `"default"` and are always
/// included unless a non-empty filter excludes `"default"`.
fn parse_keys_for_groups(text: &str, groups_filter: Option<&str>) -> HashSet<String> {
    let allowed: Option<HashSet<String>> = groups_filter
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("all") && *s != "*")
        .map(|s| {
            s.split(|c: char| c == ',' || c == ';' || c.is_ascii_whitespace())
                .map(|t| t.trim().to_ascii_lowercase())
                .filter(|t| !t.is_empty())
                .collect()
        });
    let mut current_group = "default".to_owned();
    let mut out = HashSet::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix('#') {
            let r = rest.trim();
            if let Some(inner) = r.strip_prefix("[group:")
                && let Some(end) = inner.find(']')
            {
                current_group = inner[..end].trim().to_ascii_lowercase();
            }
            continue;
        }
        let Some(tok) = trimmed.split_whitespace().next() else {
            continue;
        };
        if tok.len() >= 16 && tok.bytes().all(|b| b.is_ascii_hexdigit()) {
            let keep = allowed
                .as_ref()
                .is_none_or(|set| set.contains(&current_group));
            if keep {
                out.insert(tok[..16].to_ascii_lowercase());
            }
        }
    }
    out
}

/// Own `.w64` cache folder (`OLDWOLF_CS_PACK64_DIR=<dir>`).
/// Never writes into `shader-v4x`.
fn cache_dir(source_cache_path: Option<&Path>) -> Option<PathBuf> {
    if crate::programs::enabled() {
        return Some(super::pipeline::shader_cache_directory().ok()?.join("native/pack64"));
    }
    static CONFIGURED: OnceLock<Option<PathBuf>> = OnceLock::new();
    let dir = CONFIGURED
        .get_or_init(|| {
            std::env::var_os("OLDWOLF_CS_PACK64_DIR")
                .filter(|v| !v.is_empty() && v != "0")
                .map(PathBuf::from)
        })
        .clone()
        .or_else(|| {
            let src = source_cache_path?;
            let parent = src.parent()?;
            let root = if parent.file_name().is_some_and(|n| n == "native") {
                parent.parent()?.parent()?
            } else {
                parent.parent()?
            };
            Some(root.join("shader-pack64"))
        })?;
    if is_forbidden_v4x(&dir) {
        return None;
    }
    Some(dir)
}

fn is_forbidden_v4x(path: &Path) -> bool {
    path.to_string_lossy()
        .to_ascii_lowercase()
        .contains("shader-v4x")
}

/// Extract the 32-hex key prefix (or 16-hex fallback) for naming `<key>.w64.owc`.
fn key_stem(name: &str, source_cache_path: Option<&Path>) -> Option<String> {
    if let Some(stem) = source_cache_path
        .and_then(|p| p.file_name()?.to_str())
        .and_then(|s| s.split('.').next())
        .filter(|k| k.len() >= 16 && k.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        return Some(stem.to_ascii_lowercase());
    }
    name.get(..16)
        .filter(|k| k.bytes().all(|b| b.is_ascii_hexdigit()))
        .map(str::to_ascii_lowercase)
}

/// Load a cached `<key>.w64.owc` from the dedicated `.w64` folder, or rewrite
/// `source_words` and save `<key>.w64.owc` into that folder (never `shader-v4x`).
pub(crate) fn load_or_build(
    name: &str,
    source_cache_path: Option<&Path>,
    source_words: &[u32],
) -> Result<Vec<u32>, String> {
    let dir = cache_dir(source_cache_path);
    let file_path = dir
        .as_ref()
        .and_then(|d| key_stem(name, source_cache_path).map(|k| d.join(format!("{k}.w64.owc"))));

    if let Some(path) = &file_path
        && let Some(words) = read_w64_cache(path, source_words.len())
    {
        return Ok(words);
    }

    let rewritten = rewrite(source_words)?;

    if let Some(path) = &file_path
        && !is_forbidden_v4x(path)
        && let Some(parent) = path.parent()
    {
        let _ = std::fs::create_dir_all(parent);
        let _ = write_w64_cache(path, source_words.len(), &rewritten);
    }

    Ok(rewritten)
}

fn read_w64_cache(path: &Path, expected_src_words: usize) -> Option<Vec<u32>> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() < 16 || bytes.len() % 4 != 0 {
        return None;
    }
    let word = |i: usize| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
    if word(0) != PACK64_MAGIC || word(1) != PACK64_VERSION {
        return None;
    }
    if expected_src_words != 0 && word(2) as usize != expected_src_words {
        return None;
    }
    let spv_words = word(3) as usize;
    if bytes.len() != (4 + spv_words) * 4 {
        return None;
    }
    let mut out = Vec::with_capacity(spv_words);
    for i in 0..spv_words {
        out.push(word(4 + i));
    }
    if out.first() != Some(&0x0723_0203) {
        return None;
    }
    Some(out)
}

fn write_w64_cache(path: &Path, src_words: usize, spv_words: &[u32]) -> std::io::Result<()> {
    let mut bytes = Vec::with_capacity((4 + spv_words.len()) * 4);
    bytes.extend_from_slice(&PACK64_MAGIC.to_le_bytes());
    bytes.extend_from_slice(&PACK64_VERSION.to_le_bytes());
    bytes.extend_from_slice(&(src_words as u32).to_le_bytes());
    bytes.extend_from_slice(&(spv_words.len() as u32).to_le_bytes());
    for &w in spv_words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    let tmp = path.with_extension("w64.tmp");
    std::fs::write(&tmp, &bytes)?;
    std::fs::rename(&tmp, path)
}

struct Emit {
    next: u32,
    words: Vec<u32>,
}

impl Emit {
    fn id(&mut self) -> u32 {
        let id = self.next;
        self.next += 1;
        id
    }

    fn op(&mut self, opcode: u16, operands: &[u32]) {
        self.words
            .push((((operands.len() + 1) as u32) << 16) | u32::from(opcode));
        self.words.extend_from_slice(operands);
    }

    fn value(&mut self, opcode: u16, ty: u32, operands: &[u32]) -> u32 {
        let id = self.id();
        self.words
            .push((((operands.len() + 3) as u32) << 16) | u32::from(opcode));
        self.words.push(ty);
        self.words.push(id);
        self.words.extend_from_slice(operands);
        id
    }

    fn value_with_id(&mut self, opcode: u16, ty: u32, id: u32, operands: &[u32]) {
        self.words
            .push((((operands.len() + 3) as u32) << 16) | u32::from(opcode));
        self.words.push(ty);
        self.words.push(id);
        self.words.extend_from_slice(operands);
    }
}

/// Information about a `Workgroup` (LDS) array variable to be doubled for 2 packed groups.
#[derive(Clone, Copy)]
struct LdsVar {
    var_id: u32,
    var_at: usize,
    elem_ty: u32,
    orig_len: u32,
    elem_bytes: u32,
}

/// Action to take for a subgroup instruction during Pass 3 emission.
#[derive(Clone, Copy)]
enum SubgroupRewrite {
    BroadcastFirst { res_ty: u32, res_id: u32, val: u32 },
    Broadcast { res_ty: u32, res_id: u32, val: u32, id: u32 },
    Shuffle { res_ty: u32, res_id: u32, val: u32, id: u32 },
    BallotWave32 { res_ty: u32, res_id: u32, pred: u32 },
    BallotBitCount { res_ty: u32, res_id: u32, group_op: u32, val_v4: u32, is_wave32: bool },
    ClusteredReduce32 { opcode: u16, res_ty: u32, res_id: u32, val: u32 },
    HalfScan { opcode: u16, res_ty: u32, res_id: u32, exclusive: bool, val: u32 },
    Elect { res_ty: u32, res_id: u32 },
    Any { res_ty: u32, res_id: u32, pred: u32 },
    All { res_ty: u32, res_id: u32, pred: u32 },
    AllEqual { res_ty: u32, res_id: u32, val: u32, is_float: bool },
}

/// Unified Half-Wave Subgroup Helper: emits SPIR-V instructions so every wave op
/// operates strictly inside the calling lane's own 32-lane half (`0..31` or `32..63`).
///
/// Verified against RX 580 driver `25.8.1` (`VkPhysicalDeviceVulkan11Properties`):
/// `subgroupSize = 64`, `SHADER_STAGE_COMPUTE_BIT` supports ALL 8 subgroup features:
/// `BASIC`, `VOTE`, `ARITHMETIC`, `BALLOT`, `SHUFFLE`, `SHUFFLE_RELATIVE`, `CLUSTERED`, `QUAD`.
struct HalfWave {
    uint_ty: u32,
    bool_ty: u32,
    v4uint_ty: u32,
    sg_lane_var: u32,
    glsl_ext: u32,
    c0: u32,
    c1: u32,
    c2: u32,
    c3: u32,
    c4: u32,
    c8: u32,
    c16: u32,
    c31: u32,
    c32: u32,
    c_all_ones: u32,
    c_not31: u32,
    c_true: u32,
}

impl HalfWave {
    /// Load `SubgroupLocalInvocationId` (0..63), `in_lo = (lane < 32)`, `half_base = lane & ~31`.
    fn emit_half_coords(&self, e: &mut Emit) -> (u32, u32, u32) {
        let lane = e.value(OP_LOAD, self.uint_ty, &[self.sg_lane_var]);
        let in_lo = e.value(OP_U_LESS_THAN, self.bool_ty, &[lane, self.c32]);
        let base = e.value(OP_BITWISE_AND, self.uint_ty, &[lane, self.c_not31]);
        (lane, in_lo, base)
    }

    /// 32-bit ballot restricted to the calling lane's own 32-lane half.
    fn emit_half_ballot_u32(&self, e: &mut Emit, pred: u32, in_lo: u32) -> u32 {
        let b4 = e.value(OP_GROUP_NON_UNIFORM_BALLOT, self.v4uint_ty, &[self.c3, pred]);
        let lo = e.value(OP_COMPOSITE_EXTRACT, self.uint_ty, &[b4, 0]);
        let hi = e.value(OP_COMPOSITE_EXTRACT, self.uint_ty, &[b4, 1]);
        e.value(OP_SELECT, self.uint_ty, &[in_lo, lo, hi])
    }

    /// First active physical lane in the calling lane's own 32-lane half (`base | FindILsb(hb)`).
    fn emit_first_active_in_half(&self, e: &mut Emit, in_lo: u32, base: u32) -> u32 {
        let hb = self.emit_half_ballot_u32(e, self.c_true, in_lo);
        let lsb = e.value(OP_EXT_INST, self.uint_ty, &[self.glsl_ext, GLSL450_FIND_I_LSB, hb]);
        e.value(OP_BITWISE_OR, self.uint_ty, &[base, lsb])
    }

    /// Half-wave `BroadcastFirst`: picks each half's own lowest active lane via `Shuffle`.
    /// Safe inside waterfall loops (`while { x = BroadcastFirst(v); if (v == x) break; }`):
    /// both `0..31` and `32..63` independently elect and retire active lanes on every iteration.
    fn emit_broadcast_first(&self, e: &mut Emit, res_ty: u32, res_id: u32, val: u32) {
        let (_, in_lo, base) = self.emit_half_coords(e);
        let src = self.emit_first_active_in_half(e, in_lo, base);
        e.value_with_id(OP_GROUP_NON_UNIFORM_SHUFFLE, res_ty, res_id, &[self.c3, val, src]);
    }

    /// Half-wave `Broadcast` / `Shuffle`: maps logical lane `id` (0..31) to `half_base | (id & 31)`.
    fn emit_half_shuffle(&self, e: &mut Emit, res_ty: u32, res_id: u32, val: u32, id: u32) {
        let (_, _, base) = self.emit_half_coords(e);
        let id32 = e.value(OP_BITWISE_AND, self.uint_ty, &[id, self.c31]);
        let src = e.value(OP_BITWISE_OR, self.uint_ty, &[base, id32]);
        e.value_with_id(OP_GROUP_NON_UNIFORM_SHUFFLE, res_ty, res_id, &[self.c3, val, src]);
    }

    /// Wave32-compatible `Ballot`: returns `uvec4(half_ballot, 0, 0, 0)`.
    fn emit_ballot_v4(&self, e: &mut Emit, res_ty: u32, res_id: u32, pred: u32) {
        let (_, in_lo, _) = self.emit_half_coords(e);
        let hb = self.emit_half_ballot_u32(e, pred, in_lo);
        e.value_with_id(OP_COMPOSITE_CONSTRUCT, res_ty, res_id, &[hb, self.c0, self.c0, self.c0]);
    }

    /// Half-wave `BallotBitCount` (`mbcnt`): Reduce / InclusiveScan / ExclusiveScan on own 32-bit half.
    /// When `is_wave32` is true, `val_v4` came from `BallotWave32` which already placed the calling
    /// half's 32-bit mask in `.x`; otherwise `val_v4` is a raw 64-bit ballot (`.x` = 0..31, `.y` = 32..63).
    fn emit_ballot_bit_count(
        &self,
        e: &mut Emit,
        res_ty: u32,
        res_id: u32,
        group_op: u32,
        val_v4: u32,
        is_wave32: bool,
    ) {
        let (lane, in_lo, _) = self.emit_half_coords(e);
        let lo = e.value(OP_COMPOSITE_EXTRACT, self.uint_ty, &[val_v4, 0]);
        let hb = if is_wave32 {
            lo
        } else {
            let hi = e.value(OP_COMPOSITE_EXTRACT, self.uint_ty, &[val_v4, 1]);
            e.value(OP_SELECT, self.uint_ty, &[in_lo, lo, hi])
        };
        let masked = match group_op {
            GROUP_OP_REDUCE => hb,
            GROUP_OP_EXCLUSIVE_SCAN => {
                // mask = (1u << lane32) - 1u (exact for all lane32 in 0..31)
                let lane32 = e.value(OP_BITWISE_AND, self.uint_ty, &[lane, self.c31]);
                let bit = e.value(OP_SHIFT_LEFT_LOGICAL, self.uint_ty, &[self.c1, lane32]);
                let mask = e.value(OP_I_SUB, self.uint_ty, &[bit, self.c1]);
                e.value(OP_BITWISE_AND, self.uint_ty, &[hb, mask])
            }
            GROUP_OP_INCLUSIVE_SCAN => {
                // mask = 0xFFFF_FFFFu >> (31u - lane32) (exact for all lane32 in 0..31)
                let lane32 = e.value(OP_BITWISE_AND, self.uint_ty, &[lane, self.c31]);
                let shift = e.value(OP_I_SUB, self.uint_ty, &[self.c31, lane32]);
                let mask = e.value(OP_SHIFT_RIGHT_LOGICAL, self.uint_ty, &[self.c_all_ones, shift]);
                e.value(OP_BITWISE_AND, self.uint_ty, &[hb, mask])
            }
            _ => hb,
        };
        e.value_with_id(OP_BIT_COUNT, res_ty, res_id, &[masked]);
    }

    /// Half-wave reduction via `ClusteredReduce` (`ClusterSize = 32`), supported in compute on RX 580.
    fn emit_clustered_reduce_32(&self, e: &mut Emit, opcode: u16, res_ty: u32, res_id: u32, val: u32) {
        e.value_with_id(
            opcode,
            res_ty,
            res_id,
            &[self.c3, GROUP_OP_CLUSTERED_REDUCE, val, self.c32],
        );
    }

    /// Half-wave `InclusiveScan` / `ExclusiveScan` via 5-step intra-half `Shuffle` Hillis-Steele scan.
    fn emit_half_scan(
        &self,
        e: &mut Emit,
        opcode: u16,
        res_ty: u32,
        res_id: u32,
        exclusive: bool,
        val: u32,
        identity_const: u32,
    ) {
        let (lane, _, base) = self.emit_half_coords(e);
        let lane32 = e.value(OP_BITWISE_AND, self.uint_ty, &[lane, self.c31]);
        let mut acc = val;
        for &stride_c in &[self.c1, self.c2, self.c4, self.c8, self.c16] {
            let has_prev = e.value(OP_U_GREATER_THAN_EQUAL, self.bool_ty, &[lane32, stride_c]);
            let prev32 = e.value(OP_I_SUB, self.uint_ty, &[lane32, stride_c]);
            let prev32_clamped = e.value(OP_SELECT, self.uint_ty, &[has_prev, prev32, self.c0]);
            let src = e.value(OP_BITWISE_OR, self.uint_ty, &[base, prev32_clamped]);
            let other = e.value(OP_GROUP_NON_UNIFORM_SHUFFLE, res_ty, &[self.c3, acc, src]);
            let combined = match opcode {
                OP_GROUP_NON_UNIFORM_I_ADD => e.value(OP_I_ADD, res_ty, &[acc, other]),
                OP_GROUP_NON_UNIFORM_F_ADD => e.value(OP_F_ADD, res_ty, &[acc, other]),
                OP_GROUP_NON_UNIFORM_BITWISE_OR => e.value(OP_BITWISE_OR, res_ty, &[acc, other]),
                OP_GROUP_NON_UNIFORM_BITWISE_AND => e.value(OP_BITWISE_AND, res_ty, &[acc, other]),
                OP_GROUP_NON_UNIFORM_BITWISE_XOR => e.value(OP_BITWISE_XOR, res_ty, &[acc, other]),
                OP_GROUP_NON_UNIFORM_U_MIN => e.value(OP_EXT_INST, res_ty, &[self.glsl_ext, GLSL450_U_MIN, acc, other]),
                OP_GROUP_NON_UNIFORM_S_MIN => e.value(OP_EXT_INST, res_ty, &[self.glsl_ext, GLSL450_S_MIN, acc, other]),
                OP_GROUP_NON_UNIFORM_F_MIN => e.value(OP_EXT_INST, res_ty, &[self.glsl_ext, GLSL450_F_MIN, acc, other]),
                OP_GROUP_NON_UNIFORM_U_MAX => e.value(OP_EXT_INST, res_ty, &[self.glsl_ext, GLSL450_U_MAX, acc, other]),
                OP_GROUP_NON_UNIFORM_S_MAX => e.value(OP_EXT_INST, res_ty, &[self.glsl_ext, GLSL450_S_MAX, acc, other]),
                OP_GROUP_NON_UNIFORM_F_MAX => e.value(OP_EXT_INST, res_ty, &[self.glsl_ext, GLSL450_F_MAX, acc, other]),
                _ => unreachable!(),
            };
            acc = e.value(OP_SELECT, res_ty, &[has_prev, combined, acc]);
        }
        if exclusive {
            let has_prev = e.value(OP_I_NOT_EQUAL, self.bool_ty, &[lane32, self.c0]);
            let prev32 = e.value(OP_I_SUB, self.uint_ty, &[lane32, self.c1]);
            let prev32_clamped = e.value(OP_SELECT, self.uint_ty, &[has_prev, prev32, self.c0]);
            let src = e.value(OP_BITWISE_OR, self.uint_ty, &[base, prev32_clamped]);
            let shifted = e.value(OP_GROUP_NON_UNIFORM_SHUFFLE, res_ty, &[self.c3, acc, src]);
            e.value_with_id(OP_SELECT, res_ty, res_id, &[has_prev, shifted, identity_const]);
        } else {
            e.value_with_id(OP_COPY_OBJECT, res_ty, res_id, &[acc]);
        }
    }

    /// Half-wave `Elect`: true only for the lowest active lane in own 32-lane half.
    fn emit_elect(&self, e: &mut Emit, res_ty: u32, res_id: u32) {
        let (lane, in_lo, base) = self.emit_half_coords(e);
        let first = self.emit_first_active_in_half(e, in_lo, base);
        e.value_with_id(OP_I_EQUAL, res_ty, res_id, &[lane, first]);
    }

    /// Half-wave `Any(pred)`: `half_ballot(pred) != 0`.
    fn emit_any(&self, e: &mut Emit, res_ty: u32, res_id: u32, pred: u32) {
        let (_, in_lo, _) = self.emit_half_coords(e);
        let hb = self.emit_half_ballot_u32(e, pred, in_lo);
        e.value_with_id(OP_I_NOT_EQUAL, res_ty, res_id, &[hb, self.c0]);
    }

    /// Half-wave `All(pred)`: `half_ballot(!pred) == 0`.
    fn emit_all(&self, e: &mut Emit, res_ty: u32, res_id: u32, pred: u32) {
        let (_, in_lo, _) = self.emit_half_coords(e);
        let np = e.value(OP_LOGICAL_NOT, self.bool_ty, &[pred]);
        let hb = self.emit_half_ballot_u32(e, np, in_lo);
        e.value_with_id(OP_I_EQUAL, res_ty, res_id, &[hb, self.c0]);
    }

    /// Half-wave `AllEqual(val)`: `All(val == BroadcastFirst_half(val))`.
    fn emit_all_equal(&self, e: &mut Emit, res_ty: u32, res_id: u32, val: u32, val_ty: u32, is_float: bool) {
        let (_, in_lo, base) = self.emit_half_coords(e);
        let src = self.emit_first_active_in_half(e, in_lo, base);
        let first = e.value(OP_GROUP_NON_UNIFORM_SHUFFLE, val_ty, &[self.c3, val, src]);
        let eq = if is_float {
            e.value(OP_F_ORD_EQUAL, self.bool_ty, &[val, first])
        } else {
            e.value(OP_I_EQUAL, self.bool_ty, &[val, first])
        };
        let neq = e.value(OP_LOGICAL_NOT, self.bool_ty, &[eq]);
        let hb = self.emit_half_ballot_u32(e, neq, in_lo);
        e.value_with_id(OP_I_EQUAL, res_ty, res_id, &[hb, self.c0]);
    }
}

fn is_clustered_op(opcode: u16) -> bool {
    matches!(
        opcode,
        OP_GROUP_NON_UNIFORM_I_ADD
            | OP_GROUP_NON_UNIFORM_F_ADD
            | OP_GROUP_NON_UNIFORM_S_MIN
            | OP_GROUP_NON_UNIFORM_U_MIN
            | OP_GROUP_NON_UNIFORM_F_MIN
            | OP_GROUP_NON_UNIFORM_S_MAX
            | OP_GROUP_NON_UNIFORM_U_MAX
            | OP_GROUP_NON_UNIFORM_F_MAX
            | OP_GROUP_NON_UNIFORM_BITWISE_AND
            | OP_GROUP_NON_UNIFORM_BITWISE_OR
            | OP_GROUP_NON_UNIFORM_BITWISE_XOR
    )
}

fn decode_spirv_string(words: &[u32]) -> String {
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

/// Rewrite a 32-thread (`tx * ty * tz == 32`, power-of-two `tz`) SPIR-V compute module
/// into a packed 64-lane (`tx, ty, tz * 2`) module with unified Direct/Indirect odd-group
/// guard, half-wave subgroup isolation, Workgroup LDS doubling, and stale `< 32` lane-mask repair.
pub(super) fn rewrite(words: &[u32]) -> Result<Vec<u32>, String> {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return Err("invalid SPIR-V header".to_owned());
    }

    // --- Pass 1: inspect module metadata, safety invariants, types, constants, LDS ---
    let mut entry_fn = 0u32;
    let mut entry_point_at = None;
    let mut local_size_at = None;
    let mut local_size = [0u32; 3];
    let mut caps: HashSet<u32> = HashSet::new();
    let mut last_cap_end = 5usize;
    let mut mem_model_at = None;
    let mut last_decorate_end = None;
    let mut glsl_ext_id = 0u32;

    let mut wg_var = 0u32;
    let mut li_var = 0u32;
    let mut sg_lane_var = 0u32;
    let mut desc_set0: HashSet<u32> = HashSet::new();
    let mut binding6: HashSet<u32> = HashSet::new();

    let mut uint_ty = 0u32;
    let mut ulong_ty = 0u32;
    let mut float_ty = 0u32;
    let mut bool_ty = 0u32;
    let mut void_ty = 0u32;
    let mut v2uint_ty = 0u32;
    let mut v3uint_ty = 0u32;
    let mut v4uint_ty = 0u32;
    let mut ptr_pc_u32 = 0u32;
    let mut ptr_psb_u32 = 0u32;
    let mut ptr_input_u32 = 0u32;
    let mut pc_var = 0u32;
    let mut pc_ptr_ty = 0u32;
    let mut const_true = 0u32;
    let mut const_false = 0u32;

    let mut type_byte_width: HashMap<u32, u32> = HashMap::new();
    let mut array_info: HashMap<u32, (u32, u32)> = HashMap::new(); // arr_ty -> (elem_ty, len_id)
    let mut struct_member0: HashMap<u32, u32> = HashMap::new();
    let mut ptr_pointee: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut const_u32: HashMap<u32, u32> = HashMap::new();
    let mut u32_const_id: HashMap<u32, u32> = HashMap::new();
    let mut val_type: HashMap<u32, u32> = HashMap::new();
    let mut raw_wg_vars: Vec<(u32, u32, usize)> = Vec::new(); // (var_id, ptr_ty, at)

    let mut first_fn_at = None;
    let mut at = 5usize;
    while at < words.len() {
        let header = words[at];
        let len = (header >> 16) as usize;
        if len == 0 || at + len > words.len() {
            return Err("truncated SPIR-V instruction".to_owned());
        }
        let opcode = header as u16;
        let ops = &words[at + 1..at + len];

        match opcode {
            OP_CAPABILITY if !ops.is_empty() => {
                caps.insert(ops[0]);
                last_cap_end = at + len;
            }
            OP_EXT_INST_IMPORT if ops.len() >= 2 => {
                if decode_spirv_string(&ops[1..]) == "GLSL.std.450" {
                    glsl_ext_id = ops[0];
                }
            }
            OP_MEMORY_MODEL => {
                mem_model_at = Some(at);
            }
            OP_ENTRY_POINT if ops.len() >= 2 && ops[0] == EXEC_MODEL_GL_COMPUTE => {
                entry_fn = ops[1];
                entry_point_at = Some(at);
            }
            OP_EXECUTION_MODE if ops.len() >= 5 && ops[1] == EXEC_MODE_LOCAL_SIZE => {
                if entry_fn == 0 || ops[0] == entry_fn {
                    local_size_at = Some(at);
                    local_size = [ops[2], ops[3], ops[4]];
                }
            }
            OP_DECORATE if ops.len() >= 2 => {
                last_decorate_end = Some(at + len);
                if ops.len() >= 3 {
                    match ops[1] {
                        DECORATION_BUILT_IN => match ops[2] {
                            BUILTIN_WORKGROUP_ID => wg_var = ops[0],
                            BUILTIN_LOCAL_INVOCATION_ID => li_var = ops[0],
                            BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID => sg_lane_var = ops[0],
                            BUILTIN_NUM_WORKGROUPS => {
                                return Err("shader uses NumWorkgroups builtin".to_owned());
                            }
                            BUILTIN_GLOBAL_INVOCATION_ID => {
                                return Err("shader uses GlobalInvocationId builtin".to_owned());
                            }
                            BUILTIN_LOCAL_INVOCATION_INDEX => {
                                return Err("shader uses LocalInvocationIndex builtin".to_owned());
                            }
                            _ => {}
                        },
                        DECORATION_DESCRIPTOR_SET if ops[2] == 0 => {
                            desc_set0.insert(ops[0]);
                        }
                        DECORATION_BINDING if ops[2] == 6 => {
                            binding6.insert(ops[0]);
                        }
                        _ => {}
                    }
                }
            }
            OP_TYPE_VOID if ops.len() == 1 => void_ty = ops[0],
            OP_TYPE_BOOL if ops.len() == 1 => bool_ty = ops[0],
            OP_TYPE_INT if ops.len() == 3 => {
                type_byte_width.insert(ops[0], ops[1] / 8);
                if ops[2] == 0 {
                    match ops[1] {
                        32 => uint_ty = ops[0],
                        64 => ulong_ty = ops[0],
                        _ => {}
                    }
                }
            }
            OP_TYPE_FLOAT if ops.len() == 2 => {
                type_byte_width.insert(ops[0], ops[1] / 8);
                if ops[1] == 32 {
                    float_ty = ops[0];
                }
            }
            OP_TYPE_VECTOR if ops.len() == 3 => {
                if let Some(&w) = type_byte_width.get(&ops[1]) {
                    type_byte_width.insert(ops[0], w * ops[2]);
                }
                if ops[1] == uint_ty {
                    match ops[2] {
                        2 => v2uint_ty = ops[0],
                        3 => v3uint_ty = ops[0],
                        4 => v4uint_ty = ops[0],
                        _ => {}
                    }
                }
            }
            OP_TYPE_ARRAY if ops.len() == 3 => {
                array_info.insert(ops[0], (ops[1], ops[2]));
            }
            OP_TYPE_STRUCT if ops.len() >= 2 => {
                struct_member0.insert(ops[0], ops[1]);
            }
            OP_TYPE_POINTER if ops.len() == 3 => {
                ptr_pointee.insert(ops[0], (ops[1], ops[2]));
                if ops[1] == STORAGE_PUSH_CONSTANT && ops[2] == uint_ty {
                    ptr_pc_u32 = ops[0];
                } else if ops[1] == STORAGE_PHYSICAL_STORAGE_BUFFER && ops[2] == uint_ty {
                    ptr_psb_u32 = ops[0];
                } else if ops[1] == STORAGE_INPUT && ops[2] == uint_ty {
                    ptr_input_u32 = ops[0];
                }
            }
            OP_CONSTANT_TRUE if ops.len() == 2 => {
                const_true = ops[1];
                val_type.insert(ops[1], ops[0]);
            }
            OP_CONSTANT_FALSE if ops.len() == 2 => {
                const_false = ops[1];
                val_type.insert(ops[1], ops[0]);
            }
            OP_CONSTANT if ops.len() >= 3 => {
                val_type.insert(ops[1], ops[0]);
                if ops[0] == uint_ty && ops.len() == 3 {
                    const_u32.insert(ops[1], ops[2]);
                    u32_const_id.entry(ops[2]).or_insert(ops[1]);
                }
            }
            OP_VARIABLE if ops.len() >= 3 => {
                val_type.insert(ops[1], ops[0]);
                if ops[2] == STORAGE_WORKGROUP {
                    raw_wg_vars.push((ops[1], ops[0], at));
                } else if ops[2] == STORAGE_PUSH_CONSTANT {
                    pc_var = ops[1];
                    pc_ptr_ty = ops[0];
                }
            }
            OP_CONTROL_BARRIER | OP_MEMORY_BARRIER => {
                return Err("shader uses OpControlBarrier/OpMemoryBarrier".to_owned());
            }
            OP_FUNCTION if first_fn_at.is_none() => {
                first_fn_at = Some(at);
            }
            _ => {}
        }
        at += len;
    }

    let Some(ls_at) = local_size_at else {
        return Err("missing LocalSize execution mode".to_owned());
    };
    let tz = local_size[2];
    if !tz.is_power_of_two()
        || local_size[0]
            .saturating_mul(local_size[1])
            .saturating_mul(tz)
            != 32
    {
        return Err(format!(
            "unsupported LocalSize {:?} (need tx*ty*tz==32 and tz power of two)",
            local_size
        ));
    }
    let Some(fn_start) = first_fn_at else {
        return Err("missing OpFunction".to_owned());
    };
    let Some(ep_at) = entry_point_at else {
        return Err("missing OpEntryPoint".to_owned());
    };
    if entry_fn == 0 || wg_var == 0 || li_var == 0 || pc_var == 0 {
        return Err("missing WorkgroupId, LocalInvocationId, or PushConstant variable".to_owned());
    }
    if [uint_ty, bool_ty, void_ty, v3uint_ty, ptr_pc_u32].contains(&0) {
        return Err("missing required SPIR-V base types".to_owned());
    }
    let pc_array_len = ptr_pointee
        .get(&pc_ptr_ty)
        .and_then(|&(_, st)| struct_member0.get(&st))
        .and_then(|arr| array_info.get(arr))
        .and_then(|&(_, cid)| const_u32.get(&cid))
        .copied()
        .unwrap_or(0);
    if pc_array_len < 32 {
        return Err(format!("PushConstant array has only {pc_array_len} dwords (need >= 32)"));
    }

    // Resolve Workgroup LDS arrays and verify doubled size fits within RX 580 32 KiB limit.
    let mut lds_vars: HashMap<u32, LdsVar> = HashMap::new();
    let mut lds_var_ats: HashMap<usize, u32> = HashMap::new();
    let mut total_doubled_lds_bytes = 0u32;
    for &(var_id, ptr_ty, var_at) in &raw_wg_vars {
        let Some(&(STORAGE_WORKGROUP, arr_ty)) = ptr_pointee.get(&ptr_ty) else {
            return Err("Workgroup variable has invalid pointer type".to_owned());
        };
        let Some(&(elem_ty, len_id)) = array_info.get(&arr_ty) else {
            return Err("Workgroup variable is not a fixed-size array".to_owned());
        };
        let Some(&orig_len) = const_u32.get(&len_id) else {
            return Err("Workgroup array length is not a u32 constant".to_owned());
        };
        let elem_bytes = type_byte_width
            .get(&elem_ty)
            .copied()
            .ok_or_else(|| "Workgroup array element has unknown byte size".to_owned())?;
        let doubled_bytes = orig_len
            .saturating_mul(2)
            .saturating_mul(elem_bytes);
        total_doubled_lds_bytes = total_doubled_lds_bytes.saturating_add(doubled_bytes);
        if total_doubled_lds_bytes > MAX_DOUBLED_LDS_BYTES {
            return Err(format!(
                "doubled Workgroup LDS ({total_doubled_lds_bytes} B) exceeds {MAX_DOUBLED_LDS_BYTES} B limit"
            ));
        }
        lds_vars.insert(
            var_id,
            LdsVar { var_id, var_at, elem_ty, orig_len, elem_bytes },
        );
        lds_var_ats.insert(var_at, var_id);
    }

    // --- Pass 2: inspect function body for builtins, subgroup ops, LDS chains, stale < 32 ---
    let mut in_entry = false;
    let mut entry_lbl = 0u32;
    let mut entry_block_end_at = None;
    let mut entry_body_lbl = 0u32;

    let mut wg_loads: HashSet<u32> = HashSet::new();
    let mut li_loads: HashSet<u32> = HashSet::new();
    let mut sg_lane_loads: HashSet<u32> = HashSet::new();
    let mut sg_derived: HashSet<u32> = HashSet::new(); // values derived from SubgroupLocalInvocationId
    let mut lt32_conds: HashSet<u32> = HashSet::new();
    let mut ballot_results: HashSet<u32> = HashSet::new();
    let mut ballot_ext1: HashSet<u32> = HashSet::new();
    let mut wg_x_extracts: Vec<(usize, u32, u32)> = Vec::new();
    let mut li_z_extracts: Vec<(usize, u32, u32)> = Vec::new();
    let mut stale_lt32_selects: HashMap<usize, (u32, u32)> = HashMap::new();
    let mut lds_access_chains: HashMap<usize, u32> = HashMap::new(); // at -> wg_var_id
    let mut raw_gn_ops: Vec<(usize, u16, Vec<u32>)> = Vec::new();
    let has_binding6 = !desc_set0.is_disjoint(&binding6);

    let mut cur_block_is_entry = false;
    at = fn_start;
    while at < words.len() {
        let header = words[at];
        let len = (header >> 16) as usize;
        let opcode = header as u16;
        let ops = &words[at + 1..at + len];

        if opcode == OP_FUNCTION && ops.len() >= 2 {
            in_entry = ops[1] == entry_fn;
        } else if opcode == OP_FUNCTION_END {
            in_entry = false;
            cur_block_is_entry = false;
        } else if in_entry {
            // Track result types for subgroup rewrites (AllEqual float vs int, scans).
            if ops.len() >= 2
                && matches!(
                    opcode,
                    OP_LOAD
                        | OP_COMPOSITE_EXTRACT
                        | OP_COMPOSITE_CONSTRUCT
                        | OP_BITCAST
                        | OP_SELECT
                        | OP_I_ADD
                        | OP_F_ADD
                        | OP_I_SUB
                        | OP_I_MUL
                        | OP_BITWISE_AND
                        | OP_BITWISE_OR
                        | OP_BITWISE_XOR
                        | OP_SHIFT_LEFT_LOGICAL
                        | OP_SHIFT_RIGHT_LOGICAL
                        | OP_EXT_INST
                        | OP_PHI
                        | 332..=366
                )
            {
                val_type.insert(ops[1], ops[0]);
            }
            // Propagate lane-derived taint so we recognize already half-masked Shuffle indices.
            if ops.len() >= 3
                && matches!(
                    opcode,
                    OP_BITWISE_AND
                        | OP_BITWISE_OR
                        | OP_BITWISE_XOR
                        | OP_I_ADD
                        | OP_I_SUB
                        | OP_I_MUL
                        | OP_SHIFT_LEFT_LOGICAL
                        | OP_SHIFT_RIGHT_LOGICAL
                        | OP_SELECT
                        | OP_U_LESS_THAN
                        | OP_I_NOT_EQUAL
                        | OP_I_EQUAL
                )
                && ops[2..].iter().any(|op_id| sg_derived.contains(op_id))
            {
                sg_derived.insert(ops[1]);
            }

            if (332..=366).contains(&opcode) {
                raw_gn_ops.push((at, opcode, ops.to_vec()));
                if opcode == OP_GROUP_NON_UNIFORM_BALLOT && ops.len() >= 4 {
                    ballot_results.insert(ops[1]);
                }
            }

            match opcode {
                OP_LABEL if ops.len() == 1 => {
                    if entry_lbl == 0 {
                        entry_lbl = ops[0];
                        cur_block_is_entry = true;
                    } else {
                        cur_block_is_entry = false;
                    }
                }
                OP_LOAD if ops.len() >= 3 => {
                    if ops[2] == wg_var {
                        wg_loads.insert(ops[1]);
                    } else if ops[2] == li_var {
                        li_loads.insert(ops[1]);
                    } else if sg_lane_var != 0 && ops[2] == sg_lane_var {
                        sg_lane_loads.insert(ops[1]);
                        sg_derived.insert(ops[1]);
                    }
                }
                OP_COMPOSITE_EXTRACT if ops.len() == 4 => {
                    if li_loads.contains(&ops[2]) && ops[3] == 2 {
                        if tz == 1 {
                            return Err("shader reads LocalInvocationId.z with LocalSize.z == 1".to_owned());
                        }
                        li_z_extracts.push((at, ops[1], ops[2]));
                    }
                    if wg_loads.contains(&ops[2]) && ops[3] == 0 {
                        wg_x_extracts.push((at, ops[1], ops[2]));
                    }
                    if ballot_results.contains(&ops[2]) && ops[3] == 1 {
                        ballot_ext1.insert(ops[2]);
                    }
                }
                OP_ACCESS_CHAIN if ops.len() >= 4 && ops[2] == wg_var => {
                    return Err("shader accesses WorkgroupId via OpAccessChain".to_owned());
                }
                OP_ACCESS_CHAIN if ops.len() >= 4 && ops[2] == li_var => {
                    if const_u32.get(&ops[3]) == Some(&2) {
                        return Err("shader accesses LocalInvocationId.z via OpAccessChain".to_owned());
                    }
                }
                OP_ACCESS_CHAIN if ops.len() >= 4 && lds_vars.contains_key(&ops[2]) => {
                    lds_access_chains.insert(at, ops[2]);
                }
                OP_ACCESS_CHAIN if ops.len() >= 5 && ops[2] == pc_var => {
                    if let Some(&slot) = const_u32.get(&ops[4])
                        && (slot == PUSH_LO || slot == PUSH_HI)
                    {
                        return Err(format!("shader already uses push constant slot {slot}"));
                    }
                }
                OP_U_LESS_THAN if ops.len() == 4 => {
                    if sg_lane_loads.contains(&ops[2]) && const_u32.get(&ops[3]) == Some(&32) {
                        lt32_conds.insert(ops[1]);
                    }
                }
                OP_SELECT if ops.len() == 5 => {
                    if lt32_conds.contains(&ops[2]) && const_u32.get(&ops[4]) == Some(&0) {
                        stale_lt32_selects.insert(at, (ops[1], ops[3]));
                    }
                }
                OP_BRANCH if cur_block_is_entry && ops.len() == 1 => {
                    entry_block_end_at = Some(at);
                    entry_body_lbl = ops[0];
                    cur_block_is_entry = false;
                }
                _ => {}
            }
        }
        at += len;
    }

    let Some(br_at) = entry_block_end_at else {
        return Err("entry block does not end in unconditional OpBranch".to_owned());
    };
    if wg_x_extracts.is_empty() {
        return Err("entry function does not read WorkgroupId.x".to_owned());
    }

    // Classify every OpGroupNonUniform* site into keep-as-is vs HalfWave rewrite.
    let mut sg_rewrites: HashMap<usize, SubgroupRewrite> = HashMap::new();
    let mut need_half_wave = false;
    let mut need_cap_ballot = false;
    let mut need_cap_shuffle = false;
    let mut need_cap_clustered = false;
    let mut need_glsl_ext = false;
    let mut need_scan_identities: HashSet<(u16, u32)> = HashSet::new();
    let wave32_ballots: HashSet<u32> = raw_gn_ops
        .iter()
        .filter_map(|&(_, op, ref ops)| {
            (op == OP_GROUP_NON_UNIFORM_BALLOT && ops.len() >= 4 && !ballot_ext1.contains(&ops[1]))
                .then_some(ops[1])
        })
        .collect();

    for (idx_i, (site_at, opcode, ops)) in raw_gn_ops.iter().enumerate() {
        let opcode = *opcode;
        let site_at = *site_at;
        match opcode {
            OP_GROUP_NON_UNIFORM_ALL_EQUAL if ops.len() >= 4 => {
                // Keep pure BINDING_USAGE vote (`AllEqual` immediately followed by `Elect` with binding 6).
                let next_is_bu_elect = has_binding6
                    && raw_gn_ops
                        .get(idx_i + 1)
                        .is_some_and(|&(n_at, n_op, _)| {
                            n_op == OP_GROUP_NON_UNIFORM_ELECT && n_at <= site_at + 16
                        });
                if !next_is_bu_elect {
                    let val_ty = val_type.get(&ops[3]).copied().unwrap_or(uint_ty);
                    let is_float = float_ty != 0 && val_ty == float_ty;
                    sg_rewrites.insert(
                        site_at,
                        SubgroupRewrite::AllEqual {
                            res_ty: ops[0],
                            res_id: ops[1],
                            val: ops[3],
                            is_float,
                        },
                    );
                    need_half_wave = true;
                    need_cap_ballot = true;
                    need_cap_shuffle = true;
                    need_glsl_ext = true;
                }
            }
            OP_GROUP_NON_UNIFORM_ELECT if ops.len() >= 3 => {
                let prev_is_bu_alleq = has_binding6
                    && idx_i > 0
                    && raw_gn_ops
                        .get(idx_i - 1)
                        .is_some_and(|&(p_at, p_op, _)| {
                            p_op == OP_GROUP_NON_UNIFORM_ALL_EQUAL && site_at <= p_at + 16
                        });
                if !prev_is_bu_alleq {
                    sg_rewrites.insert(
                        site_at,
                        SubgroupRewrite::Elect { res_ty: ops[0], res_id: ops[1] },
                    );
                    need_half_wave = true;
                    need_cap_ballot = true;
                    need_glsl_ext = true;
                }
            }
            OP_GROUP_NON_UNIFORM_ALL if ops.len() >= 4 => {
                sg_rewrites.insert(
                    site_at,
                    SubgroupRewrite::All { res_ty: ops[0], res_id: ops[1], pred: ops[3] },
                );
                need_half_wave = true;
                need_cap_ballot = true;
            }
            OP_GROUP_NON_UNIFORM_ANY if ops.len() >= 4 => {
                sg_rewrites.insert(
                    site_at,
                    SubgroupRewrite::Any { res_ty: ops[0], res_id: ops[1], pred: ops[3] },
                );
                need_half_wave = true;
                need_cap_ballot = true;
            }
            OP_GROUP_NON_UNIFORM_BROADCAST_FIRST if ops.len() >= 4 => {
                sg_rewrites.insert(
                    site_at,
                    SubgroupRewrite::BroadcastFirst { res_ty: ops[0], res_id: ops[1], val: ops[3] },
                );
                need_half_wave = true;
                need_cap_ballot = true;
                need_cap_shuffle = true;
                need_glsl_ext = true;
            }
            OP_GROUP_NON_UNIFORM_BROADCAST if ops.len() >= 5 => {
                sg_rewrites.insert(
                    site_at,
                    SubgroupRewrite::Broadcast {
                        res_ty: ops[0],
                        res_id: ops[1],
                        val: ops[3],
                        id: ops[4],
                    },
                );
                need_half_wave = true;
                need_cap_shuffle = true;
            }
            OP_GROUP_NON_UNIFORM_BALLOT if ops.len() >= 4 => {
                // If consumer already extracts .y (lanes 32..63), it is already half-isolated.
                if !ballot_ext1.contains(&ops[1]) {
                    sg_rewrites.insert(
                        site_at,
                        SubgroupRewrite::BallotWave32 {
                            res_ty: ops[0],
                            res_id: ops[1],
                            pred: ops[3],
                        },
                    );
                    need_half_wave = true;
                    need_cap_ballot = true;
                }
            }
            OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT if ops.len() >= 5 => {
                sg_rewrites.insert(
                    site_at,
                    SubgroupRewrite::BallotBitCount {
                        res_ty: ops[0],
                        res_id: ops[1],
                        group_op: ops[3],
                        val_v4: ops[4],
                        is_wave32: wave32_ballots.contains(&ops[4]),
                    },
                );
                need_half_wave = true;
            }
            OP_GROUP_NON_UNIFORM_SHUFFLE if ops.len() >= 5 => {
                // Leave already half-masked lane-derived shuffles untouched to avoid extra VALU;
                // mask any raw/constant/unmasked lane index into the calling 32-lane half.
                if !sg_derived.contains(&ops[4]) {
                    sg_rewrites.insert(
                        site_at,
                        SubgroupRewrite::Shuffle {
                            res_ty: ops[0],
                            res_id: ops[1],
                            val: ops[3],
                            id: ops[4],
                        },
                    );
                    need_half_wave = true;
                    need_cap_shuffle = true;
                }
            }
            op if is_clustered_op(op) && ops.len() >= 5 => {
                let gop = ops[3];
                match gop {
                    GROUP_OP_REDUCE => {
                        sg_rewrites.insert(
                            site_at,
                            SubgroupRewrite::ClusteredReduce32 {
                                opcode: op,
                                res_ty: ops[0],
                                res_id: ops[1],
                                val: ops[4],
                            },
                        );
                        need_cap_clustered = true;
                    }
                    GROUP_OP_INCLUSIVE_SCAN | GROUP_OP_EXCLUSIVE_SCAN => {
                        let exclusive = gop == GROUP_OP_EXCLUSIVE_SCAN;
                        sg_rewrites.insert(
                            site_at,
                            SubgroupRewrite::HalfScan {
                                opcode: op,
                                res_ty: ops[0],
                                res_id: ops[1],
                                exclusive,
                                val: ops[4],
                            },
                        );
                        need_half_wave = true;
                        need_cap_shuffle = true;
                        if matches!(
                            op,
                            OP_GROUP_NON_UNIFORM_S_MIN
                                | OP_GROUP_NON_UNIFORM_U_MIN
                                | OP_GROUP_NON_UNIFORM_F_MIN
                                | OP_GROUP_NON_UNIFORM_S_MAX
                                | OP_GROUP_NON_UNIFORM_U_MAX
                                | OP_GROUP_NON_UNIFORM_F_MAX
                        ) {
                            need_glsl_ext = true;
                        }
                        if exclusive {
                            need_scan_identities.insert((op, ops[0]));
                        }
                    }
                    GROUP_OP_CLUSTERED_REDUCE => {
                        // Already clustered; safe if cluster size <= 32.
                        if let Some(&csize) = ops.get(5).and_then(|id| const_u32.get(id))
                            && csize > 32
                        {
                            return Err(format!("ClusteredReduce size {csize} > 32"));
                        }
                    }
                    _ => return Err(format!("unsupported GroupOperation {gop} for opcode {op}")),
                }
            }
            other => {
                return Err(format!("unsupported OpGroupNonUniform opcode {other}"));
            }
        }
    }

    let synth_sg_lane = need_half_wave && sg_lane_var == 0;
    let synth_glsl = need_glsl_ext && glsl_ext_id == 0;

    let wg_x_at_set: HashMap<usize, (u32, u32)> =
        wg_x_extracts.iter().map(|&(p, r, l)| (p, (r, l))).collect();
    let li_z_at_set: HashMap<usize, (u32, u32)> =
        li_z_extracts.iter().map(|&(p, r, l)| (p, (r, l))).collect();

    // --- Pass 3: emit rewritten SPIR-V binary ---
    let mut emit = Emit {
        next: words[3],
        words: Vec::with_capacity(words.len() + 128),
    };
    emit.words.extend_from_slice(&words[..5]);

    // Pre-allocate IDs needed before types/globals section (EntryPoint / ExtInstImport / Decorate).
    if synth_sg_lane {
        sg_lane_var = emit.id();
    }
    if synth_glsl {
        glsl_ext_id = emit.id();
    }

    // 1. Capabilities
    emit.words.extend_from_slice(&words[5..last_cap_end]);
    let mut ensure_cap = |cap: u32| {
        if !caps.contains(&cap) {
            emit.op(OP_CAPABILITY, &[cap]);
            caps.insert(cap);
        }
    };
    ensure_cap(CAP_INT64);
    ensure_cap(CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES);
    if need_half_wave || need_cap_clustered {
        ensure_cap(CAP_GROUP_NON_UNIFORM);
    }
    if need_cap_ballot {
        ensure_cap(CAP_GROUP_NON_UNIFORM_BALLOT);
    }
    if need_cap_shuffle {
        ensure_cap(CAP_GROUP_NON_UNIFORM_SHUFFLE);
    }
    if need_cap_clustered {
        ensure_cap(CAP_GROUP_NON_UNIFORM_CLUSTERED);
    }

    // 2. Extensions, ExtInstImport, MemoryModel, EntryPoint, ExecutionMode, Debug, Annotations, Types/Globals
    let mm_at = mem_model_at.ok_or_else(|| "missing OpMemoryModel".to_owned())?;
    let mut inserted_decorate = !synth_sg_lane;
    let mut cur = last_cap_end;
    while cur < fn_start {
        let header = words[cur];
        let len = (header >> 16) as usize;
        if synth_glsl && cur == mm_at {
            // OpExtInstImport %glsl_ext_id "GLSL.std.450" (4 words: "GLSL", ".std", ".450", "\0")
            emit.op(
                OP_EXT_INST_IMPORT,
                &[
                    glsl_ext_id,
                    u32::from_le_bytes(*b"GLSL"),
                    u32::from_le_bytes(*b".std"),
                    u32::from_le_bytes(*b".450"),
                    0,
                ],
            );
        }
        if cur == ep_at && synth_sg_lane {
            // Append synthesized SubgroupLocalInvocationId variable to OpEntryPoint interface list.
            let new_len = (len + 1) as u32;
            emit.words.push((new_len << 16) | u32::from(OP_ENTRY_POINT));
            emit.words.extend_from_slice(&words[cur + 1..cur + len]);
            emit.words.push(sg_lane_var);
        } else if cur == ls_at {
            emit.words.extend_from_slice(&words[cur..cur + 5]);
            emit.words.push(tz * 2); // Double LocalSize.z (1->2, 2->4, ...)
        } else if lds_var_ats.contains_key(&cur) {
            // Deferred: re-emitted right before fn_start with doubled array pointer type.
        } else {
            emit.words.extend_from_slice(&words[cur..cur + len]);
        }
        cur += len;
        if !inserted_decorate && Some(cur) == last_decorate_end {
            emit.op(
                OP_DECORATE,
                &[sg_lane_var, DECORATION_BUILT_IN, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID],
            );
            inserted_decorate = true;
        }
    }
    if !inserted_decorate {
        // Fallback if module had zero OpDecorate instructions (should not happen).
        emit.op(
            OP_DECORATE,
            &[sg_lane_var, DECORATION_BUILT_IN, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID],
        );
    }

    // 3. Emit missing base types, constants, synthesized Input var, and doubled Workgroup LDS vars.
    if ulong_ty == 0 {
        ulong_ty = emit.id();
        emit.op(OP_TYPE_INT, &[ulong_ty, 64, 0]);
    }
    if v2uint_ty == 0 {
        v2uint_ty = emit.id();
        emit.op(OP_TYPE_VECTOR, &[v2uint_ty, uint_ty, 2]);
    }
    if need_half_wave && v4uint_ty == 0 {
        v4uint_ty = emit.id();
        emit.op(OP_TYPE_VECTOR, &[v4uint_ty, uint_ty, 4]);
    }
    if ptr_psb_u32 == 0 {
        ptr_psb_u32 = emit.id();
        emit.op(OP_TYPE_POINTER, &[ptr_psb_u32, STORAGE_PHYSICAL_STORAGE_BUFFER, uint_ty]);
    }
    if synth_sg_lane && ptr_input_u32 == 0 {
        ptr_input_u32 = emit.id();
        emit.op(OP_TYPE_POINTER, &[ptr_input_u32, STORAGE_INPUT, uint_ty]);
    }
    if need_half_wave && const_true == 0 {
        const_true = emit.id();
        emit.op(OP_CONSTANT_TRUE, &[bool_ty, const_true]);
    }
    if need_half_wave && const_false == 0 {
        const_false = emit.id();
        emit.op(OP_CONSTANT_FALSE, &[bool_ty, const_false]);
    }

    let mut need_u32 = |emit: &mut Emit, v: u32| -> u32 {
        if let Some(&id) = u32_const_id.get(&v) {
            id
        } else {
            let id = emit.value(OP_CONSTANT, uint_ty, &[v]);
            u32_const_id.insert(v, id);
            id
        }
    };
    let c0 = need_u32(&mut emit, 0);
    let c1 = need_u32(&mut emit, 1);
    let c30 = need_u32(&mut emit, PUSH_LO);
    let c31 = need_u32(&mut emit, PUSH_HI);
    let c_mask = need_u32(&mut emit, 0x7FFF_FFFF);
    let tz_shift_c = if tz > 1 { need_u32(&mut emit, tz.trailing_zeros()) } else { 0 };
    let tz_mask_c = if tz > 1 { need_u32(&mut emit, tz - 1) } else { 0 };

    let c3 = if need_half_wave || need_cap_clustered { need_u32(&mut emit, SCOPE_SUBGROUP) } else { 0 };
    let c32 = if need_half_wave || need_cap_clustered { need_u32(&mut emit, 32) } else { 0 };

    let hw = if need_half_wave {
        Some(HalfWave {
            uint_ty,
            bool_ty,
            v4uint_ty,
            sg_lane_var,
            glsl_ext: glsl_ext_id,
            c0,
            c1,
            c2: need_u32(&mut emit, 2),
            c3,
            c4: need_u32(&mut emit, 4),
            c8: need_u32(&mut emit, 8),
            c16: need_u32(&mut emit, 16),
            c31: need_u32(&mut emit, 31),
            c32,
            c_all_ones: need_u32(&mut emit, 0xFFFF_FFFF),
            c_not31: need_u32(&mut emit, 0xFFFF_FFE0),
            c_true: const_true,
        })
    } else {
        None
    };

    // Identity constants for ExclusiveScan (if any).
    let mut scan_ident: HashMap<(u16, u32), u32> = HashMap::new();
    for &(op, ty) in &need_scan_identities {
        let bits: u32 = match op {
            OP_GROUP_NON_UNIFORM_I_ADD
            | OP_GROUP_NON_UNIFORM_BITWISE_OR
            | OP_GROUP_NON_UNIFORM_BITWISE_XOR
            | OP_GROUP_NON_UNIFORM_U_MAX => 0,
            OP_GROUP_NON_UNIFORM_BITWISE_AND | OP_GROUP_NON_UNIFORM_U_MIN => 0xFFFF_FFFF,
            OP_GROUP_NON_UNIFORM_S_MIN => 0x7FFF_FFFF,
            OP_GROUP_NON_UNIFORM_S_MAX => 0x8000_0000,
            OP_GROUP_NON_UNIFORM_F_ADD => 0.0f32.to_bits(),
            OP_GROUP_NON_UNIFORM_F_MIN => f32::INFINITY.to_bits(),
            OP_GROUP_NON_UNIFORM_F_MAX => f32::NEG_INFINITY.to_bits(),
            _ => 0,
        };
        let cid = if ty == uint_ty {
            need_u32(&mut emit, bits)
        } else {
            emit.value(OP_CONSTANT, ty, &[bits])
        };
        scan_ident.insert((op, ty), cid);
    }

    if synth_sg_lane {
        emit.op(OP_VARIABLE, &[ptr_input_u32, sg_lane_var, STORAGE_INPUT]);
    }

    // Re-emit doubled Workgroup LDS variables with their original IDs and doubled array types.
    let mut lds_len_const: HashMap<u32, u32> = HashMap::new();
    let mut lds_list: Vec<LdsVar> = lds_vars.values().copied().collect();
    lds_list.sort_by_key(|v| v.var_at);
    for lv in &lds_list {
        let c_n = need_u32(&mut emit, lv.orig_len);
        let c_2n = need_u32(&mut emit, lv.orig_len * 2);
        let arr_2n = emit.id();
        emit.op(OP_TYPE_ARRAY, &[arr_2n, lv.elem_ty, c_2n]);
        let ptr_2n = emit.id();
        emit.op(OP_TYPE_POINTER, &[ptr_2n, STORAGE_WORKGROUP, arr_2n]);
        emit.op(OP_VARIABLE, &[ptr_2n, lv.var_id, STORAGE_WORKGROUP]);
        lds_len_const.insert(lv.var_id, c_n);
    }

    let cont_lbl = emit.id();
    let mut lds_half_off_id: HashMap<u32, u32> = HashMap::new();
    for lv in &lds_list {
        lds_half_off_id.insert(lv.var_id, emit.id());
    }

    // 4. Function body with targeted rewrites.
    let mut cur_lbl = 0u32;
    cur = fn_start;
    while cur < words.len() {
        let header = words[cur];
        let len = (header >> 16) as usize;
        let opcode = header as u16;
        if opcode == OP_LABEL && len == 2 {
            cur_lbl = words[cur + 1];
        }

        if let Some(&(orig_wgx_id, wg_load_id)) = wg_x_at_set.get(&cur) {
            let wg_raw = emit.value(OP_COMPOSITE_EXTRACT, uint_ty, &[wg_load_id, 0]);
            let li_vec = emit.value(OP_LOAD, v3uint_ty, &[li_var]);
            let li_z_raw = emit.value(OP_COMPOSITE_EXTRACT, uint_ty, &[li_vec, 2]);
            let half = if tz == 1 {
                li_z_raw
            } else {
                emit.value(OP_SHIFT_RIGHT_LOGICAL, uint_ty, &[li_z_raw, tz_shift_c])
            };
            let wg_shl = emit.value(OP_SHIFT_LEFT_LOGICAL, uint_ty, &[wg_raw, c1]);
            emit.op(OP_BITWISE_OR, &[uint_ty, orig_wgx_id, wg_shl, half]);
        } else if let Some(&(orig_liz_id, li_load_id)) = li_z_at_set.get(&cur) {
            let raw_z = emit.value(OP_COMPOSITE_EXTRACT, uint_ty, &[li_load_id, 2]);
            emit.op(OP_BITWISE_AND, &[uint_ty, orig_liz_id, raw_z, tz_mask_c]);
        } else if cur == br_at {
            // Precompute half-group LDS offsets once at entry (dominates entire body).
            let g_wg = emit.value(OP_LOAD, v3uint_ty, &[wg_var]);
            let g_wgx = emit.value(OP_COMPOSITE_EXTRACT, uint_ty, &[g_wg, 0]);
            let g_li = emit.value(OP_LOAD, v3uint_ty, &[li_var]);
            let g_liz_raw = emit.value(OP_COMPOSITE_EXTRACT, uint_ty, &[g_li, 2]);
            let g_half = if tz == 1 {
                g_liz_raw
            } else {
                emit.value(OP_SHIFT_RIGHT_LOGICAL, uint_ty, &[g_liz_raw, tz_shift_c])
            };
            for lv in &lds_list {
                let c_n = lds_len_const[&lv.var_id];
                let off_id = lds_half_off_id[&lv.var_id];
                emit.value_with_id(OP_I_MUL, uint_ty, off_id, &[g_half, c_n]);
            }
            let g_shl = emit.value(OP_SHIFT_LEFT_LOGICAL, uint_ty, &[g_wgx, c1]);
            let guard_virt_gx = emit.value(OP_BITWISE_OR, uint_ty, &[g_shl, g_half]);

            let p30 = emit.value(OP_ACCESS_CHAIN, ptr_pc_u32, &[pc_var, c0, c30]);
            let lo = emit.value(OP_LOAD, uint_ty, &[p30]);
            let p31 = emit.value(OP_ACCESS_CHAIN, ptr_pc_u32, &[pc_var, c0, c31]);
            let hi = emit.value(OP_LOAD, uint_ty, &[p31]);
            let is_ind = emit.value(OP_I_NOT_EQUAL, bool_ty, &[hi, c0]);
            let ind_lbl = emit.id();
            let mrg_lbl = emit.id();
            let early_ret_lbl = emit.id();
            emit.op(OP_SELECTION_MERGE, &[mrg_lbl, 0]);
            emit.op(OP_BRANCH_CONDITIONAL, &[is_ind, ind_lbl, mrg_lbl]);

            emit.op(OP_LABEL, &[ind_lbl]);
            let hi_clr = emit.value(OP_BITWISE_AND, uint_ty, &[hi, c_mask]);
            let vec = emit.value(OP_COMPOSITE_CONSTRUCT, v2uint_ty, &[lo, hi_clr]);
            let addr = emit.value(OP_BITCAST, ulong_ty, &[vec]);
            let bda_ptr = emit.value(OP_CONVERT_U_TO_PTR, ptr_psb_u32, &[addr]);
            let ind_x = emit.value(OP_LOAD, uint_ty, &[bda_ptr, MEMORY_ACCESS_ALIGNED, 4]);
            emit.op(OP_BRANCH, &[mrg_lbl]);

            emit.op(OP_LABEL, &[mrg_lbl]);
            let orig_gx = emit.value(OP_PHI, uint_ty, &[lo, entry_lbl, ind_x, ind_lbl]);
            let oob = emit.value(OP_U_GREATER_THAN_EQUAL, bool_ty, &[guard_virt_gx, orig_gx]);
            emit.op(OP_SELECTION_MERGE, &[cont_lbl, 0]);
            emit.op(OP_BRANCH_CONDITIONAL, &[oob, early_ret_lbl, cont_lbl]);

            emit.op(OP_LABEL, &[early_ret_lbl]);
            emit.op(OP_RETURN, &[]);

            emit.op(OP_LABEL, &[cont_lbl]);
            emit.op(OP_BRANCH, &[entry_body_lbl]);
        } else if let Some(&rw) = sg_rewrites.get(&cur) {
            match rw {
                SubgroupRewrite::ClusteredReduce32 { opcode, res_ty, res_id, val } => {
                    emit.value_with_id(
                        opcode,
                        res_ty,
                        res_id,
                        &[c3, GROUP_OP_CLUSTERED_REDUCE, val, c32],
                    );
                }
                SubgroupRewrite::BroadcastFirst { res_ty, res_id, val } => {
                    hw.as_ref().unwrap().emit_broadcast_first(&mut emit, res_ty, res_id, val);
                }
                SubgroupRewrite::Broadcast { res_ty, res_id, val, id }
                | SubgroupRewrite::Shuffle { res_ty, res_id, val, id } => {
                    hw.as_ref().unwrap().emit_half_shuffle(&mut emit, res_ty, res_id, val, id);
                }
                SubgroupRewrite::BallotWave32 { res_ty, res_id, pred } => {
                    hw.as_ref().unwrap().emit_ballot_v4(&mut emit, res_ty, res_id, pred);
                }
                SubgroupRewrite::BallotBitCount { res_ty, res_id, group_op, val_v4, is_wave32 } => {
                    hw.as_ref()
                        .unwrap()
                        .emit_ballot_bit_count(&mut emit, res_ty, res_id, group_op, val_v4, is_wave32);
                }
                SubgroupRewrite::HalfScan { opcode, res_ty, res_id, exclusive, val } => {
                    let ident = if exclusive { scan_ident[&(opcode, res_ty)] } else { 0 };
                    hw.as_ref()
                        .unwrap()
                        .emit_half_scan(&mut emit, opcode, res_ty, res_id, exclusive, val, ident);
                }
                SubgroupRewrite::Elect { res_ty, res_id } => {
                    hw.as_ref().unwrap().emit_elect(&mut emit, res_ty, res_id);
                }
                SubgroupRewrite::Any { res_ty, res_id, pred } => {
                    hw.as_ref().unwrap().emit_any(&mut emit, res_ty, res_id, pred);
                }
                SubgroupRewrite::All { res_ty, res_id, pred } => {
                    hw.as_ref().unwrap().emit_all(&mut emit, res_ty, res_id, pred);
                }
                SubgroupRewrite::AllEqual { res_ty, res_id, val, is_float } => {
                    let val_ty = val_type.get(&val).copied().unwrap_or(uint_ty);
                    hw.as_ref()
                        .unwrap()
                        .emit_all_equal(&mut emit, res_ty, res_id, val, val_ty, is_float);
                }
            }
        } else if let Some(&wg_arr_id) = lds_access_chains.get(&cur) {
            // Offset first array index of Workgroup OpAccessChain by `half * N`.
            let ops = &words[cur + 1..cur + len];
            let off_id = lds_half_off_id[&wg_arr_id];
            let shifted_idx = emit.value(OP_I_ADD, uint_ty, &[ops[3], off_id]);
            let mut new_ops = ops.to_vec();
            new_ops[3] = shifted_idx;
            emit.op(OP_ACCESS_CHAIN, &new_ops);
        } else if let Some(&(sel_id, true_val_id)) = stale_lt32_selects.get(&cur) {
            // Repair stale `SubgroupLocalInvocationId < 32` select: `%sel = OpCopyObject %uint %true_val`.
            emit.op(OP_COPY_OBJECT, &[uint_ty, sel_id, true_val_id]);
        } else if opcode == OP_PHI && cur_lbl == entry_body_lbl && len >= 5 {
            // Remap any OpPhi predecessor referencing `entry_lbl` to `cont_lbl`.
            emit.words.push(words[cur]);
            emit.words.push(words[cur + 1]);
            emit.words.push(words[cur + 2]);
            let mut i = 3usize;
            while i + 1 < len {
                emit.words.push(words[cur + i]);
                let pred = words[cur + i + 1];
                emit.words.push(if pred == entry_lbl { cont_lbl } else { pred });
                i += 2;
            }
        } else {
            emit.words.extend_from_slice(&words[cur..cur + len]);
        }
        cur += len;
    }

    emit.words[3] = emit.next;
    Ok(emit.words)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    /// Exact CPU simulation of `(WorkgroupId, LocalInvocationId)` before
    /// `(gx, gy, gz) x (tx, ty, tz)` vs after `(gx.div_ceil(2), gy, gz) x (tx, ty, tz * 2)`
    /// with `half = li_z >> log2(tz)`, `orig_li_z = li_z & (tz - 1)`,
    /// `virt_gx = (wg_x << 1) | half`, and odd-group guard `virt_gx < gx`.
    fn verify_bijection(gx: u32, gy: u32, gz: u32, tx: u32, ty: u32, tz: u32) {
        assert!(tz.is_power_of_two() && tx * ty * tz == 32);
        let shift = tz.trailing_zeros();
        let mask = tz - 1;
        let mut before: BTreeMap<(u32, u32, u32, u32, u32, u32), u32> = BTreeMap::new();
        for wz in 0..gz {
            for wy in 0..gy {
                for wx in 0..gx {
                    for lz in 0..tz {
                        for ly in 0..ty {
                            for lx in 0..tx {
                                *before.entry((wx, wy, wz, lx, ly, lz)).or_insert(0) += 1;
                            }
                        }
                    }
                }
            }
        }

        let gx_packed = gx.div_ceil(2);
        let mut after: BTreeMap<(u32, u32, u32, u32, u32, u32), u32> = BTreeMap::new();
        let mut guarded_out = 0u32;
        for wz in 0..gz {
            for wy in 0..gy {
                for wx_p in 0..gx_packed {
                    for lz_p in 0..(tz * 2) {
                        let half = lz_p >> shift;
                        let orig_lz = lz_p & mask;
                        let virt_wx = (wx_p << 1) | half;
                        for ly in 0..ty {
                            for lx in 0..tx {
                                // Also verify Vulkan linearization maps half=0 -> lanes 0..31,
                                // half=1 -> lanes 32..63.
                                let lin = lz_p * (tx * ty) + ly * tx + lx;
                                assert_eq!(lin / 32, half, "half must match hardware 32-lane half");
                                if virt_wx < gx {
                                    *after.entry((virt_wx, wy, wz, lx, ly, orig_lz)).or_insert(0) += 1;
                                } else {
                                    guarded_out += 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        assert_eq!(before, after, "bijection mismatch for ({gx},{gy},{gz}) x ({tx},{ty},{tz})");
        assert!(after.values().all(|&c| c == 1), "duplicate invocation detected");
        let expected_guarded = if gx % 2 == 1 { gy * gz * 32 } else { 0 };
        assert_eq!(guarded_out, expected_guarded);
    }

    #[test]
    fn pack64_bijection_even_and_odd_counts() {
        // Test 8x4x1, 32x1x1, AND 4x4x2 (b80cd30e) across even, odd, zero, and 2D/3D counts.
        for &(tx, ty, tz) in &[(8, 4, 1), (32, 1, 1), (4, 4, 2)] {
            for &gx in &[0, 1, 2, 3, 4, 5, 7, 8, 11, 13, 19, 31, 68, 113, 129, 160, 161, 254] {
                verify_bijection(gx, 1, 1, tx, ty, tz);
            }
        }
        verify_bijection(16, 18, 1, 8, 4, 1);
        verify_bijection(17, 18, 1, 8, 4, 1);
        verify_bijection(5, 3, 2, 4, 4, 2);
    }

    #[test]
    fn pack64_rejects_v4x_output_dir() {
        assert!(is_forbidden_v4x(Path::new(r"C:\foo\shader-v4x\native")));
        assert!(is_forbidden_v4x(Path::new(r"C:\foo\SHADER-V4X\pack")));
        assert!(!is_forbidden_v4x(Path::new(r"C:\foo\shader-pack64")));
    }

    #[test]
    fn pack64_proven_keys_and_shapes() {
        assert_eq!(PROVEN.len(), 8);
        let unique: HashSet<&str> = PROVEN.iter().copied().collect();
        assert_eq!(unique.len(), 8);
        assert!(PROVEN.iter().all(|k| k.len() == 16 && k.bytes().all(|b| b.is_ascii_hexdigit())));
        assert!(proven("41686a940d5324502040883a0f54828b"));
        assert!(proven("B80CD30E37E3FA05"));
        assert!(!proven("5cf00dc39042edaf"));
        assert!(!proven("41686a94"));
        assert!(shape_fits([8, 4, 1]) && shape_fits([4, 4, 2]) && shape_fits([32, 1, 1]) && shape_fits([4, 8, 1]));
        assert!(!shape_fits([8, 8, 1]) && !shape_fits([16, 1, 1]) && !shape_fits([4, 2, 3]));
        // Not one of them is in a group of the key file that is left out.
        let text = std::fs::read_to_string(r"C:\gold-wolf\md-reports\pack64_keys_all.txt").unwrap_or_default();
        if !text.is_empty() {
            let listed = parse_keys(&text);
            assert!(PROVEN.iter().all(|k| listed.contains(*k)), "every proven key is in pack64_keys_all.txt");
        }
    }

    #[test]
    fn pack64_parses_key_list_and_group_filter() {
        let text = "\
# [group:three]
41686a940d5324502040883a0f54828b
84AF4F9F1F75CB74 extra
7dc3d9d5da33c639
# [group:safe]
5b6eed17c131f881
# [group:needs_work]
b48d48f8304e5bd3
short
";
        let all = parse_keys(text);
        assert_eq!(all.len(), 5);
        let only_three = parse_keys_for_groups(text, Some("three"));
        assert_eq!(only_three.len(), 3);
        assert!(only_three.contains("41686a940d532450"));
        assert!(!only_three.contains("5b6eed17c131f881"));
        let three_safe = parse_keys_for_groups(text, Some("three,safe"));
        assert_eq!(three_safe.len(), 4);
        assert!(three_safe.contains("5b6eed17c131f881"));
        assert!(!three_safe.contains("b48d48f8304e5bd3"));
    }

    #[test]
    fn pack64_opcode_constants_match_spirv_spec() {
        use crate::spirv::words::op;
        assert_eq!(OP_EXT_INST_IMPORT, op::EXT_INST_IMPORT);
        assert_eq!(OP_EXT_INST, op::EXT_INST);
        assert_eq!(OP_MEMORY_MODEL, op::MEMORY_MODEL);
        assert_eq!(OP_CAPABILITY, op::CAPABILITY);
        assert_eq!(OP_ENTRY_POINT, op::ENTRY_POINT);
        assert_eq!(OP_EXECUTION_MODE, op::EXECUTION_MODE);
        assert_eq!(OP_DECORATE, op::DECORATE);
        assert_eq!(OP_TYPE_VOID, op::TYPE_VOID);
        assert_eq!(OP_TYPE_BOOL, op::TYPE_BOOL);
        assert_eq!(OP_TYPE_INT, op::TYPE_INT);
        assert_eq!(OP_TYPE_FLOAT, op::TYPE_FLOAT);
        assert_eq!(OP_TYPE_VECTOR, op::TYPE_VECTOR);
        assert_eq!(OP_TYPE_ARRAY, op::TYPE_ARRAY);
        assert_eq!(OP_TYPE_STRUCT, op::TYPE_STRUCT);
        assert_eq!(OP_TYPE_POINTER, op::TYPE_POINTER);
        assert_eq!(OP_CONSTANT_TRUE, op::CONSTANT_TRUE);
        assert_eq!(OP_CONSTANT_FALSE, op::CONSTANT_FALSE);
        assert_eq!(OP_CONSTANT, op::CONSTANT);
        assert_eq!(OP_FUNCTION, op::FUNCTION);
        assert_eq!(OP_FUNCTION_END, op::FUNCTION_END);
        assert_eq!(OP_VARIABLE, op::VARIABLE);
        assert_eq!(OP_LOAD, op::LOAD);
        assert_eq!(OP_ACCESS_CHAIN, op::ACCESS_CHAIN);
        assert_eq!(OP_COMPOSITE_CONSTRUCT, op::COMPOSITE_CONSTRUCT);
        assert_eq!(OP_COMPOSITE_EXTRACT, op::COMPOSITE_EXTRACT);
        assert_eq!(OP_BITCAST, op::BITCAST);
        assert_eq!(OP_CONVERT_U_TO_PTR, op::CONVERT_U_TO_PTR);
        assert_eq!(OP_I_ADD, op::I_ADD);
        assert_eq!(OP_F_ADD, op::F_ADD);
        assert_eq!(OP_I_SUB, op::I_SUB);
        assert_eq!(OP_I_MUL, op::I_MUL);
        assert_eq!(OP_LOGICAL_NOT, op::LOGICAL_NOT);
        assert_eq!(OP_SELECT, op::SELECT);
        assert_eq!(OP_I_EQUAL, op::I_EQUAL);
        assert_eq!(OP_I_NOT_EQUAL, op::I_NOT_EQUAL);
        assert_eq!(OP_U_LESS_THAN, op::U_LESS_THAN);
        assert_eq!(OP_U_GREATER_THAN_EQUAL, op::U_GREATER_THAN_EQUAL);
        assert_eq!(OP_F_ORD_EQUAL, op::F_ORD_EQUAL);
        assert_eq!(OP_SHIFT_RIGHT_LOGICAL, op::SHIFT_RIGHT_LOGICAL);
        assert_eq!(OP_SHIFT_LEFT_LOGICAL, op::SHIFT_LEFT_LOGICAL);
        assert_eq!(OP_BITWISE_OR, op::BITWISE_OR);
        assert_eq!(OP_BITWISE_XOR, op::BITWISE_XOR);
        assert_eq!(OP_BITWISE_AND, op::BITWISE_AND);
        assert_eq!(OP_U_GREATER_THAN_EQUAL, 174);
        assert_eq!(OP_GROUP_NON_UNIFORM_ELECT, 333);
        assert_eq!(OP_GROUP_NON_UNIFORM_ALL, 334);
        assert_eq!(OP_GROUP_NON_UNIFORM_ANY, 335);
        assert_eq!(OP_GROUP_NON_UNIFORM_ALL_EQUAL, 336);
        assert_eq!(OP_GROUP_NON_UNIFORM_BROADCAST, 337);
        assert_eq!(OP_GROUP_NON_UNIFORM_BROADCAST_FIRST, 338);
        assert_eq!(OP_GROUP_NON_UNIFORM_BALLOT, 339);
        assert_eq!(OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT, 342);
        assert_eq!(OP_GROUP_NON_UNIFORM_SHUFFLE, 345);
        assert_eq!(OP_GROUP_NON_UNIFORM_BITWISE_OR, 360);
    }

    fn build_minimal_cs(
        ls: [u32; 3],
        with_sg_lane: bool,
        with_lds_len: Option<u32>,
        extra_caps: &[u32],
        emit_body: impl FnOnce(&mut Emit),
    ) -> Vec<u32> {
        let mut e = Emit { next: 80, words: vec![0x0723_0203, 0x0001_0500, 0, 80, 0] };
        e.op(OP_CAPABILITY, &[1]); // Shader
        e.op(OP_CAPABILITY, &[CAP_INT64]);
        e.op(OP_CAPABILITY, &[CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES]);
        e.op(OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM]);
        for &c in extra_caps {
            e.op(OP_CAPABILITY, &[c]);
        }
        e.op(OP_MEMORY_MODEL, &[5348, 1]); // PhysicalStorageBuffer64 GLSL450
        let mut ep_ops = vec![EXEC_MODEL_GL_COMPUTE, 10, 0x6e69_616d, 0, 11, 12, 13];
        if with_sg_lane {
            ep_ops.push(14);
        }
        if with_lds_len.is_some() {
            ep_ops.push(43);
        }
        e.op(OP_ENTRY_POINT, &ep_ops);
        e.op(OP_EXECUTION_MODE, &[10, EXEC_MODE_LOCAL_SIZE, ls[0], ls[1], ls[2]]);
        e.op(OP_DECORATE, &[12, DECORATION_BUILT_IN, BUILTIN_WORKGROUP_ID]);
        e.op(OP_DECORATE, &[13, DECORATION_BUILT_IN, BUILTIN_LOCAL_INVOCATION_ID]);
        e.op(OP_DECORATE, &[7, 6, 4]); // ArrayStride 4 on uint[32]
        e.op(OP_DECORATE, &[8, 2]); // Block on push constant struct
        e.op(72, &[8, 0, 35, 0]); // MemberDecorate Offset 0
        if with_sg_lane {
            e.op(OP_DECORATE, &[14, DECORATION_BUILT_IN, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID]);
        }
        e.op(OP_TYPE_VOID, &[1]);
        e.op(OP_TYPE_BOOL, &[2]);
        e.op(OP_TYPE_INT, &[3, 32, 0]);
        e.op(OP_TYPE_VECTOR, &[4, 3, 3]); // v3uint
        e.op(OP_CONSTANT, &[3, 5, 32]); // uint_32
        e.op(OP_CONSTANT, &[3, 6, 0]); // uint_0
        e.op(OP_CONSTANT, &[3, 44, 3]); // uint_3 (ScopeSubgroup)
        e.op(OP_TYPE_ARRAY, &[7, 3, 5]); // uint[32]
        e.op(OP_TYPE_STRUCT, &[8, 7]);
        e.op(OP_TYPE_POINTER, &[9, STORAGE_PUSH_CONSTANT, 8]);
        e.op(OP_TYPE_POINTER, &[15, STORAGE_PUSH_CONSTANT, 3]);
        e.op(OP_TYPE_POINTER, &[16, STORAGE_INPUT, 4]);
        e.op(OP_TYPE_POINTER, &[17, STORAGE_INPUT, 3]);
        e.op(33, &[18, 1]); // OpTypeFunction %void
        e.op(OP_VARIABLE, &[9, 11, STORAGE_PUSH_CONSTANT]);
        e.op(OP_VARIABLE, &[16, 12, STORAGE_INPUT]);
        e.op(OP_VARIABLE, &[16, 13, STORAGE_INPUT]);
        if with_sg_lane {
            e.op(OP_VARIABLE, &[17, 14, STORAGE_INPUT]);
        }
        if let Some(n) = with_lds_len {
            e.op(OP_CONSTANT, &[3, 40, n]);
            e.op(OP_TYPE_ARRAY, &[41, 3, 40]);
            e.op(OP_TYPE_POINTER, &[42, STORAGE_WORKGROUP, 41]);
            e.op(OP_TYPE_POINTER, &[45, STORAGE_WORKGROUP, 3]);
            e.op(OP_VARIABLE, &[42, 43, STORAGE_WORKGROUP]);
        }
        e.op(OP_FUNCTION, &[1, 10, 0, 18]);
        e.op(OP_LABEL, &[20]);
        e.op(OP_LOAD, &[4, 21, 12]);
        e.op(OP_COMPOSITE_EXTRACT, &[3, 22, 21, 0]);
        e.op(OP_BRANCH, &[23]);
        e.op(OP_LABEL, &[23]);
        emit_body(&mut e);
        e.op(OP_RETURN, &[]);
        e.op(OP_FUNCTION_END, &[]);
        e.words[3] = e.next;
        e.words
    }

    #[test]
    fn pack64_rewrite_fixes_localsize_and_stale_lane_lt32() {
        let words = build_minimal_cs([8, 4, 1], true, None, &[], |e| {
            e.op(OP_LOAD, &[3, 24, 14]); // SubgroupLocalInvocationId
            e.op(OP_U_LESS_THAN, &[2, 25, 24, 5]); // lane < 32
            e.op(OP_SELECT, &[3, 26, 25, 22, 6]); // select(lane < 32, wgx, 0)
        });
        let out = rewrite(&words).expect("pack64 rewrite succeeded");
        let mut saw_ls_2 = false;
        let mut saw_copy_obj = false;
        let mut saw_select = false;
        let mut saw_uge = false;
        let mut at = 5;
        while at < out.len() {
            let len = (out[at] >> 16) as usize;
            let op = out[at] as u16;
            let ops = &out[at + 1..at + len];
            if op == OP_EXECUTION_MODE && ops[1] == EXEC_MODE_LOCAL_SIZE {
                assert_eq!(&ops[2..5], &[8, 4, 2]);
                saw_ls_2 = true;
            }
            if op == OP_COPY_OBJECT && ops[1] == 26 && ops[2] == 22 {
                saw_copy_obj = true;
            }
            if op == OP_SELECT && ops[1] == 26 {
                saw_select = true;
            }
            if op == 174 {
                saw_uge = true;
            }
            assert_ne!(op, 178, "guard must not emit OpULessThanEqual (178)");
            at += len;
        }
        assert!(saw_ls_2, "LocalSize Z must be doubled to 2");
        assert!(saw_copy_obj, "stale lane < 32 OpSelect must become OpCopyObject");
        assert!(!saw_select, "stale lane < 32 OpSelect must be gone");
        assert!(saw_uge, "odd-group guard must emit OpUGreaterThanEqual (174)");
    }

    #[test]
    fn pack64_half_wave_rewrites_broadcast_first_clustered_reduce_and_lds() {
        // Synthetic module exercising BroadcastFirst (without pre-existing SubgroupLocalInvocationId
        // or GLSL.std.450), BitwiseOr Reduce -> ClusteredReduce(32), IAdd Reduce -> ClusteredReduce(32),
        // and Workgroup LDS array doubling (896 -> 1792).
        let words = build_minimal_cs(
            [4, 4, 2],
            false,
            Some(896),
            &[63, CAP_GROUP_NON_UNIFORM_BALLOT], // Arithmetic + Ballot
            |e| {
                // Read original LocalInvocationId.z (tz == 2)
                e.op(OP_LOAD, &[4, 50, 13]);
                e.op(OP_COMPOSITE_EXTRACT, &[3, 51, 50, 2]);
                // BroadcastFirst -> half-wave Shuffle(FindILsb(half_ballot))
                e.op(OP_GROUP_NON_UNIFORM_BROADCAST_FIRST, &[3, 52, 44, 22]);
                // BitwiseOr Reduce -> ClusteredReduce(32)
                e.op(OP_GROUP_NON_UNIFORM_BITWISE_OR, &[3, 53, 44, GROUP_OP_REDUCE, 52]);
                // IAdd Reduce -> ClusteredReduce(32)
                e.op(OP_GROUP_NON_UNIFORM_I_ADD, &[3, 54, 44, GROUP_OP_REDUCE, 53]);
                // Workgroup LDS OpAccessChain
                e.op(OP_ACCESS_CHAIN, &[45, 55, 43, 6]);
                e.op(OP_LOAD, &[3, 56, 55]);
            },
        );
        let out = rewrite(&words).expect("half-wave + LDS + 4x4x2 rewrite succeeded");
        let mut saw_ls_4 = false;
        let mut saw_bf = false;
        let mut saw_shuf_52 = false;
        let mut saw_or_clustered = false;
        let mut saw_add_clustered = false;
        let mut saw_lds_1792 = false;
        let mut saw_cap_clustered = false;
        let mut at = 5;
        while at < out.len() {
            let len = (out[at] >> 16) as usize;
            let op = out[at] as u16;
            let ops = &out[at + 1..at + len];
            match op {
                OP_CAPABILITY if ops[0] == CAP_GROUP_NON_UNIFORM_CLUSTERED => saw_cap_clustered = true,
                OP_EXECUTION_MODE if ops[1] == EXEC_MODE_LOCAL_SIZE => {
                    assert_eq!(&ops[2..5], &[4, 4, 4]);
                    saw_ls_4 = true;
                }
                OP_GROUP_NON_UNIFORM_BROADCAST_FIRST => saw_bf = true,
                OP_GROUP_NON_UNIFORM_SHUFFLE if ops[1] == 52 => saw_shuf_52 = true,
                OP_GROUP_NON_UNIFORM_BITWISE_OR if ops[1] == 53 && ops[3] == GROUP_OP_CLUSTERED_REDUCE => {
                    saw_or_clustered = true;
                }
                OP_GROUP_NON_UNIFORM_I_ADD if ops[1] == 54 && ops[3] == GROUP_OP_CLUSTERED_REDUCE => {
                    saw_add_clustered = true;
                }
                OP_CONSTANT if ops[0] == 3 && ops[2] == 1792 => saw_lds_1792 = true,
                _ => {}
            }
            at += len;
        }
        assert!(saw_ls_4, "4x4x2 must double to 4x4x4");
        assert!(!saw_bf, "raw BroadcastFirst must be replaced by half-wave Shuffle");
        assert!(saw_shuf_52, "BroadcastFirst must emit half-wave Shuffle on result id 52");
        assert!(saw_cap_clustered, "GroupNonUniformClustered capability must be added");
        assert!(saw_or_clustered, "BitwiseOr Reduce must become ClusteredReduce(32)");
        assert!(saw_add_clustered, "IAdd Reduce must become ClusteredReduce(32)");
        assert!(saw_lds_1792, "Workgroup LDS array must be doubled to 1792");

        // Validate generated SPIR-V with spirv-val if installed.
        let spirv_val = Path::new(r"C:\VulkanSDK\1.4.363.0\Bin\spirv-val.exe");
        if spirv_val.is_file() {
            let tmp = std::env::temp_dir().join("oldwolf-pack64-halfwave-synth.spv");
            let raw: Vec<u8> = out.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(&tmp, &raw).expect("write synth spv");
            let status = std::process::Command::new(spirv_val)
                .args(["--target-env", "vulkan1.3"])
                .arg(&tmp)
                .output()
                .expect("run spirv-val");
            assert!(
                status.status.success(),
                "spirv-val failed on synthetic half-wave shader:\n{}",
                String::from_utf8_lossy(&status.stderr)
            );
        }
    }

    fn extract_owc_spirv(path: &Path) -> Option<Vec<u32>> {
        let bytes = std::fs::read(path).ok()?;
        let magic = [0x03u8, 0x02, 0x23, 0x07];
        let idx = bytes.windows(4).position(|w| w == magic)?;
        if idx < 4 {
            return None;
        }
        let word_count = u32::from_le_bytes(bytes[idx - 4..idx].try_into().ok()?) as usize;
        let spv_bytes = bytes.get(idx..idx + word_count * 4)?;
        Some(
            spv_bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        )
    }

    /// Rewrites EVERY shader listed in `pack64_keys_all.txt` (or `pack64_keys_3.txt`)
    /// from `shader-v4x\native` into a temp folder (never `shader-v4x`) and validates
    /// each rewritten `.w64.spv` with `spirv-val --target-env vulkan1.3 --skip-block-layout`.
    #[test]
    fn pack64_rewrites_and_validates_all_listed_v4x_shaders_if_present() {
        let v4x = Path::new(r"C:\gold-wolf\core2-target\shader-v4x\native");
        let spirv_val = Path::new(r"C:\VulkanSDK\1.4.363.0\Bin\spirv-val.exe");
        if !v4x.is_dir() || !spirv_val.is_file() {
            return;
        }
        let keys_all = Path::new(r"C:\gold-wolf\md-reports\pack64_keys_all.txt");
        let keys_3 = Path::new(r"C:\gold-wolf\md-reports\pack64_keys_3.txt");
        let text = std::fs::read_to_string(keys_all)
            .or_else(|_| std::fs::read_to_string(keys_3))
            .unwrap_or_else(|_| {
                "41686a940d532450\n84af4f9f1f75cb74\n7dc3d9d5da33c639\n".to_owned()
            });
        let mut keys: Vec<String> = parse_keys(&text).into_iter().collect();
        keys.sort();
        let entries: Vec<PathBuf> = std::fs::read_dir(v4x)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .collect();
        let tmp_dir = std::env::temp_dir().join("oldwolf-pack64-val");
        let _ = std::fs::create_dir_all(&tmp_dir);
        for key in &keys {
            let owc = entries
                .iter()
                .find(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.to_ascii_lowercase().starts_with(key) && n.ends_with(".owc"))
                })
                .unwrap_or_else(|| panic!("no .owc found for key {key}"));
            let words = extract_owc_spirv(owc).expect("extract SPIR-V from .owc");
            let rewritten = rewrite(&words).unwrap_or_else(|e| panic!("{key}: {e}"));
            // Assert zero raw OpGroupNonUniformBroadcastFirst remain.
            let mut at = 5;
            while at < rewritten.len() {
                let len = (rewritten[at] >> 16) as usize;
                let op = rewritten[at] as u16;
                assert_ne!(
                    op, OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
                    "{key}: raw BroadcastFirst survived rewrite"
                );
                at += len;
            }
            let out_spv = tmp_dir.join(format!("{key}.w64.spv"));
            let raw: Vec<u8> = rewritten.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(&out_spv, &raw).expect("write temp .w64.spv");
            let status = std::process::Command::new(spirv_val)
                .args(["--target-env", "vulkan1.3", "--skip-block-layout"])
                .arg(&out_spv)
                .output()
                .expect("run spirv-val");
            assert!(
                status.status.success(),
                "spirv-val failed on {key}:\n{}",
                String::from_utf8_lossy(&status.stderr)
            );
            eprintln!("pack64 spirv-val PASS | key={key} orig_words={} w64_words={}", words.len(), rewritten.len());
        }
    }

    /// `OLDWOLF_CLEAN2=<folder>` with programs from before `crate::spirv::cse`:
    /// without the same sum twice, each packs as before and asks its lanes the same.
    #[test]
    #[ignore = "needs a folder of prepared programs"]
    fn a_program_without_the_same_sum_twice_packs_the_same() {
        let folder = std::env::var_os("OLDWOLF_CLEAN2").expect("OLDWOLF_CLEAN2");
        let count = |words: &[u32]| {
            let (mut asked, mut at) = (std::collections::BTreeMap::new(), 5);
            while at < words.len() {
                if let code @ 332..=366 = words[at] as u16 {
                    *asked.entry(code).or_insert(0) += 1;
                }
                at += (words[at] >> 16) as usize;
            }
            asked
        };
        let mut programs = 0;
        let mut wrong = Vec::new();
        for path in std::fs::read_dir(folder).unwrap().map(|e| e.unwrap().path()) {
            let Some(key) = path.file_name().and_then(|n| n.to_str()?.get(..16)) else { continue };
            if !crate::programs::get(key).has("pack") {
                continue;
            }
            let words = extract_owc_spirv(&path).expect("words");
            let mut short = words.clone();
            crate::spirv::cse::finished(&mut short);
            let (before, after) = (rewrite(&words), rewrite(&short));
            programs += 1;
            match (&before, &after) {
                (Ok(before), Ok(after)) if count(before) == count(after) => {
                    println!("{key} {} -> {} packed {} -> {}", words.len(), short.len(), before.len(), after.len());
                }
                (Ok(before), Ok(after)) => wrong.push(format!("{key} {:?} -> {:?}", count(before), count(after))),
                _ => wrong.push(format!("{key} {:?} -> {:?}", before.as_ref().err(), after.as_ref().err())),
            }
        }
        wrong.iter().for_each(|line| println!("{line}"));
        println!("programs={programs} different={}", wrong.len());
        assert!(programs > 0 && wrong.is_empty());
    }

    const TEST_OP_STORE: u16 = 62;
    const TEST_OP_LOOP_MERGE: u16 = 246;
    const TEST_STORAGE_FUNCTION: u32 = 7;
    const TEST_ADDR_MODEL_PSB64: u32 = 5348;
    const TEST_TRIP_PUSH_LO: u32 = 28;
    const TEST_TRIP_PUSH_HI: u32 = 29;
    const TEST_MAX_LOOP_TURNS: u32 = 256;

    /// Test-only SPIR-V instrumentation: caps the TOTAL loop back-edges executed by any
    /// invocation across all `OpLoopMerge` constructs to `max_turns` and records a trip
    /// into the 64-bit PhysicalStorageBuffer address passed in push constants `[28..29]`.
    /// Applied to BOTH the `single` and `packed` copies in GPU tests so a bad input or
    /// waterfall bug becomes an immediate `LOOP_CAP_TRIPPED` test failure instead of a TDR.
    fn cap_all_loops_for_test(words: &[u32], max_turns: u32) -> Result<Vec<u32>, String> {
        if words.len() < 5 || words[0] != 0x0723_0203 {
            return Err("invalid SPIR-V header".to_owned());
        }
        let mut last_cap_end = 5usize;
        let mut mem_model_at: Option<usize> = None;
        let mut fn_start: Option<usize> = None;
        let mut caps: HashSet<u32> = HashSet::new();
        let mut uint_ty = 0u32;
        let mut bool_ty = 0u32;
        let mut ulong_ty = 0u32;
        let mut v2uint_ty = 0u32;
        let mut ptr_fn_u32 = 0u32;
        let mut ptr_pc_u32 = 0u32;
        let mut ptr_psb_u32 = 0u32;
        let mut pc_var = 0u32;
        let mut u32_const_id: HashMap<u32, u32> = HashMap::new();

        let mut fn_count = 0usize;
        let mut cur_lbl = 0u32;
        let mut entry_lbl = 0u32;
        let mut in_entry_vars = false;
        let mut entry_var_insert_at = 0usize;
        let mut loop_count = 0usize;
        let mut cont_map: HashMap<u32, (u32, u32)> = HashMap::new();
        let mut merge_labels: HashSet<u32> = HashSet::new();
        let mut block_has_phi: HashSet<u32> = HashSet::new();
        let mut block_term: HashMap<u32, (usize, u16, u32)> = HashMap::new();

        let mut at = 5usize;
        while at < words.len() {
            let header = words[at];
            let len = (header >> 16) as usize;
            let op = header as u16;
            if len == 0 || at + len > words.len() {
                return Err(format!("truncated SPIR-V instruction at word {at}"));
            }
            let ops = &words[at + 1..at + len];
            if fn_start.is_none() {
                match op {
                    OP_CAPABILITY if !ops.is_empty() => {
                        caps.insert(ops[0]);
                        last_cap_end = at + len;
                    }
                    OP_MEMORY_MODEL if ops.len() >= 2 => {
                        mem_model_at = Some(at);
                    }
                    OP_TYPE_BOOL if !ops.is_empty() => bool_ty = ops[0],
                    OP_TYPE_INT if ops.len() >= 3 => {
                        if ops[1] == 32 && ops[2] == 0 {
                            uint_ty = ops[0];
                        } else if ops[1] == 64 && ops[2] == 0 {
                            ulong_ty = ops[0];
                        }
                    }
                    OP_TYPE_VECTOR if ops.len() >= 3 => {
                        if ops[1] == uint_ty && ops[2] == 2 {
                            v2uint_ty = ops[0];
                        }
                    }
                    OP_TYPE_POINTER if ops.len() >= 3 => {
                        if ops[1] == TEST_STORAGE_FUNCTION && ops[2] == uint_ty {
                            ptr_fn_u32 = ops[0];
                        } else if ops[1] == STORAGE_PUSH_CONSTANT && ops[2] == uint_ty {
                            ptr_pc_u32 = ops[0];
                        } else if ops[1] == STORAGE_PHYSICAL_STORAGE_BUFFER && ops[2] == uint_ty {
                            ptr_psb_u32 = ops[0];
                        }
                    }
                    OP_VARIABLE if ops.len() >= 3 && ops[2] == STORAGE_PUSH_CONSTANT => {
                        pc_var = ops[1];
                    }
                    OP_CONSTANT if ops.len() >= 3 && ops[0] == uint_ty => {
                        u32_const_id.insert(ops[2], ops[1]);
                    }
                    OP_FUNCTION => {
                        fn_start = Some(at);
                        fn_count += 1;
                    }
                    _ => {}
                }
            } else {
                match op {
                    OP_FUNCTION => fn_count += 1,
                    OP_LABEL if !ops.is_empty() => {
                        cur_lbl = ops[0];
                        if entry_lbl == 0 {
                            entry_lbl = cur_lbl;
                            in_entry_vars = true;
                            entry_var_insert_at = at + len;
                        } else {
                            in_entry_vars = false;
                        }
                    }
                    OP_VARIABLE if in_entry_vars => {
                        entry_var_insert_at = at + len;
                    }
                    _ => {
                        in_entry_vars = false;
                        match op {
                            TEST_OP_LOOP_MERGE if ops.len() >= 2 => {
                                loop_count += 1;
                                merge_labels.insert(ops[0]);
                                cont_map.insert(ops[1], (cur_lbl, ops[0]));
                            }
                            OP_PHI => {
                                block_has_phi.insert(cur_lbl);
                            }
                            OP_BRANCH if !ops.is_empty() => {
                                block_term.insert(cur_lbl, (at, op, ops[0]));
                            }
                            OP_BRANCH_CONDITIONAL | OP_RETURN => {
                                block_term.insert(cur_lbl, (at, op, 0));
                            }
                            _ => {}
                        }
                    }
                }
            }
            at += len;
        }

        if loop_count == 0 {
            return Ok(words.to_vec());
        }
        let fn_start = fn_start.ok_or_else(|| "missing OpFunction".to_owned())?;
        if fn_count != 1 {
            return Err(format!("cap_all_loops_for_test expects 1 function, found {fn_count}"));
        }
        if uint_ty == 0 || bool_ty == 0 || pc_var == 0 || ptr_pc_u32 == 0 || entry_var_insert_at == 0 {
            return Err("missing required SPIR-V types/push-constant var for loop capping".to_owned());
        }
        for &m in &merge_labels {
            if block_has_phi.contains(&m) {
                return Err(format!("loop merge label %{m} has OpPhi (unsupported by loop capper)"));
            }
        }
        let mut cont_branch_at: HashMap<usize, (u32, u32)> = HashMap::new();
        for (&cont_lbl, &(hdr_lbl, merge_lbl)) in &cont_map {
            match block_term.get(&cont_lbl) {
                Some(&(term_at, OP_BRANCH, target)) if target == hdr_lbl => {
                    cont_branch_at.insert(term_at, (hdr_lbl, merge_lbl));
                }
                other => {
                    return Err(format!(
                        "continue label %{cont_lbl} does not end with OpBranch %{hdr_lbl}: {other:?}"
                    ));
                }
            }
        }

        let mut emit = Emit {
            next: words[3],
            words: Vec::with_capacity(words.len() + 64 + loop_count * 16),
        };
        emit.words.extend_from_slice(&words[..5]);

        // 1. Capabilities
        emit.words.extend_from_slice(&words[5..last_cap_end]);
        if !caps.contains(&CAP_INT64) {
            emit.op(OP_CAPABILITY, &[CAP_INT64]);
        }
        if !caps.contains(&CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES) {
            emit.op(OP_CAPABILITY, &[CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES]);
        }

        // 2. Preamble up to fn_start (upgrade Logical memory model to PhysicalStorageBuffer64 if needed)
        let mut cur = last_cap_end;
        while cur < fn_start {
            let header = words[cur];
            let len = (header >> 16) as usize;
            if Some(cur) == mem_model_at && len == 3 && words[cur + 1] == 0 {
                emit.op(OP_MEMORY_MODEL, &[TEST_ADDR_MODEL_PSB64, words[cur + 2]]);
            } else {
                emit.words.extend_from_slice(&words[cur..cur + len]);
            }
            cur += len;
        }

        // 3. Emit any missing types/constants before first function
        if ulong_ty == 0 {
            ulong_ty = emit.id();
            emit.op(OP_TYPE_INT, &[ulong_ty, 64, 0]);
        }
        if v2uint_ty == 0 {
            v2uint_ty = emit.id();
            emit.op(OP_TYPE_VECTOR, &[v2uint_ty, uint_ty, 2]);
        }
        if ptr_fn_u32 == 0 {
            ptr_fn_u32 = emit.id();
            emit.op(OP_TYPE_POINTER, &[ptr_fn_u32, TEST_STORAGE_FUNCTION, uint_ty]);
        }
        if ptr_psb_u32 == 0 {
            ptr_psb_u32 = emit.id();
            emit.op(OP_TYPE_POINTER, &[ptr_psb_u32, STORAGE_PHYSICAL_STORAGE_BUFFER, uint_ty]);
        }
        let mut need_u32 = |emit: &mut Emit, v: u32| -> u32 {
            if let Some(&id) = u32_const_id.get(&v) {
                id
            } else {
                let id = emit.value(OP_CONSTANT, uint_ty, &[v]);
                u32_const_id.insert(v, id);
                id
            }
        };
        let c0 = need_u32(&mut emit, 0);
        let c1 = need_u32(&mut emit, 1);
        let c_max = need_u32(&mut emit, max_turns);
        let c28 = need_u32(&mut emit, TEST_TRIP_PUSH_LO);
        let c29 = need_u32(&mut emit, TEST_TRIP_PUSH_HI);
        let trip_var = emit.id();

        // 4. Function body: init trip_var, cap every continue back-edge, report trip before OpReturn
        cur = fn_start;
        while cur < words.len() {
            if cur == entry_var_insert_at {
                emit.op(OP_VARIABLE, &[ptr_fn_u32, trip_var, TEST_STORAGE_FUNCTION]);
                emit.op(TEST_OP_STORE, &[trip_var, c0]);
            }
            let header = words[cur];
            let len = (header >> 16) as usize;
            let op = header as u16;
            if let Some(&(hdr_lbl, merge_lbl)) = cont_branch_at.get(&cur) {
                let cur_t = emit.value(OP_LOAD, uint_ty, &[trip_var]);
                let next_t = emit.value(OP_I_ADD, uint_ty, &[cur_t, c1]);
                emit.op(TEST_OP_STORE, &[trip_var, next_t]);
                let under = emit.value(OP_U_LESS_THAN, bool_ty, &[next_t, c_max]);
                emit.op(OP_BRANCH_CONDITIONAL, &[under, hdr_lbl, merge_lbl]);
            } else if op == OP_RETURN {
                let final_t = emit.value(OP_LOAD, uint_ty, &[trip_var]);
                let tripped = emit.value(OP_U_GREATER_THAN_EQUAL, bool_ty, &[final_t, c_max]);
                let do_trip = emit.id();
                let after_trip = emit.id();
                emit.op(OP_SELECTION_MERGE, &[after_trip, 0]);
                emit.op(OP_BRANCH_CONDITIONAL, &[tripped, do_trip, after_trip]);
                emit.op(OP_LABEL, &[do_trip]);
                let p28 = emit.value(OP_ACCESS_CHAIN, ptr_pc_u32, &[pc_var, c0, c28]);
                let tlo = emit.value(OP_LOAD, uint_ty, &[p28]);
                let p29 = emit.value(OP_ACCESS_CHAIN, ptr_pc_u32, &[pc_var, c0, c29]);
                let thi = emit.value(OP_LOAD, uint_ty, &[p29]);
                let tvec = emit.value(OP_COMPOSITE_CONSTRUCT, v2uint_ty, &[tlo, thi]);
                let taddr = emit.value(OP_BITCAST, ulong_ty, &[tvec]);
                let tptr = emit.value(OP_CONVERT_U_TO_PTR, ptr_psb_u32, &[taddr]);
                emit.op(TEST_OP_STORE, &[tptr, final_t, MEMORY_ACCESS_ALIGNED, 4]);
                emit.op(OP_BRANCH, &[after_trip]);
                emit.op(OP_LABEL, &[after_trip]);
                emit.op(OP_RETURN, &[]);
            } else {
                emit.words.extend_from_slice(&words[cur..cur + len]);
            }
            cur += len;
        }
        emit.words[3] = emit.next;
        Ok(emit.words)
    }

    /// CPU-only check (no GPU): validates `cap_all_loops_for_test` on BOTH `single` and
    /// `packed` forms of all 23 candidate shaders with `spirv-val`.
    #[test]
    fn pack64_loop_cap_validates_all_v4x_shaders_if_present() {
        let v4x = Path::new(r"C:\gold-wolf\core2-target\shader-v4x\native");
        let spirv_val = Path::new(r"C:\VulkanSDK\1.4.363.0\Bin\spirv-val.exe");
        if !v4x.is_dir() || !spirv_val.is_file() {
            return;
        }
        let all_23 = [
            "5b6eed17c131f881", "8f9eb68d0c6dd5cf", "24f989b98dcb03f0",
            "c370c808bf9c6821", "3cf39f4495b908d0", "3a79195f06d3ed85",
            "41686a940d532450", "84af4f9f1f75cb74", "7dc3d9d5da33c639",
            "b48d48f8304e5bd3", "9306425d9a310e1f", "a12fa9d603951778",
            "1ae36c49cfcd1399", "eb9fd0addd712491", "12e2797002edac78",
            "cb90a66c7fe122aa", "82a2ad6d07417d36", "06bb6e728c7c99bf",
            "1ea7e2dbf731c8dc", "ba8d7e9186d13c60", "6697dff15287e544",
            "5a51983c7d66607b", "b80cd30e37e3fa05",
        ];
        let entries: Vec<PathBuf> = std::fs::read_dir(v4x)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .collect();
        let tmp_dir = std::env::temp_dir().join("oldwolf-pack64-loopcap-val");
        let _ = std::fs::create_dir_all(&tmp_dir);
        for key in all_23 {
            let owc = entries
                .iter()
                .find(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.to_ascii_lowercase().starts_with(key) && n.ends_with(".owc"))
                })
                .unwrap_or_else(|| panic!("no .owc found for key {key}"));
            let single = extract_owc_spirv(owc).expect("extract SPIR-V from .owc");
            let packed = rewrite(&single).unwrap_or_else(|e| panic!("{key} rewrite: {e}"));
            for (tag, spv) in [("single", &single), ("packed", &packed)] {
                let capped = cap_all_loops_for_test(spv, TEST_MAX_LOOP_TURNS)
                    .unwrap_or_else(|e| panic!("{key} ({tag}) loop cap failed: {e}"));
                let out_spv = tmp_dir.join(format!("{key}.{tag}.cap.spv"));
                let raw: Vec<u8> = capped.iter().flat_map(|w| w.to_le_bytes()).collect();
                std::fs::write(&out_spv, &raw).expect("write capped spv");
                let status = std::process::Command::new(spirv_val)
                    .args(["--target-env", "vulkan1.3", "--skip-block-layout"])
                    .arg(&out_spv)
                    .output()
                    .expect("run spirv-val");
                assert!(
                    status.status.success(),
                    "spirv-val failed on loop-capped {key} ({tag}):\n{}",
                    String::from_utf8_lossy(&status.stderr)
                );
            }
            eprintln!("pack64 loop-cap spirv-val PASS | key={key} (single+packed)");
        }
    }

    /// Anti-TDR single-program-per-process GPU equivalence test on the RX 580:
    /// - Runs ONLY ONE program per process, selected by `OLDWOLF_PACK64_TEST_KEY=<16+ hex>`.
    ///   (If unset, skips without touching the GPU so batch `cargo test` never runs 23 shaders.)
    /// - Instruments BOTH `single` and `packed` copies with `cap_all_loops_for_test`
    ///   (`TEST_MAX_LOOP_TURNS = 256`); hitting the cap fails the test instead of hanging.
    /// - Uses bounded deterministic inputs (small ints `1..4` in CBV/BDA, valid 64 KiB BDA
    ///   backing buffer for `records_buf` + fallback page, disjoint in-bounds `texel_buf`,
    ///   finite `[0.25, 0.75]` gradient textures) — zero random loop counts or null BDA ptrs.
    /// - Small dispatches (1..3 groups, `gy = 1`), flushes `SUBMIT` log BEFORE every submit,
    ///   runs `single` first, and submits `packed` ONLY if `single` finished in `< 50 ms`
    ///   with `loop_cap_tripped == 0`.
    #[test]
    fn gpu_pack64_matches_single_texel_for_texel() -> anyhow::Result<()> {
        use std::io::Write as _;
        use std::time::Instant;
        use ash::vk::{self, AccessFlags2 as Access, ImageAspectFlags as A, ImageLayout, PipelineStageFlags2 as Stage};
        use crate::{gpu::Gpu, image::Image, memory::{Buffer, Placement}};

        let Ok(raw_key) = std::env::var("OLDWOLF_PACK64_TEST_KEY") else {
            eprintln!("pack64 gpu eq SKIPPED | set OLDWOLF_PACK64_TEST_KEY=<16-hex> (one program per process)");
            return Ok(());
        };
        let key = raw_key.trim().to_ascii_lowercase();
        anyhow::ensure!(
            key.len() >= 16 && key.chars().all(|c| c.is_ascii_hexdigit()),
            "OLDWOLF_PACK64_TEST_KEY must be a single 16+ hex key, got {raw_key:?}"
        );
        let key = key[..16].to_owned();

        let v4x = Path::new(r"C:\gold-wolf\core2-target\shader-v4x\native");
        if !v4x.is_dir() {
            return Ok(());
        }

        let owc = std::fs::read_dir(v4x)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .find(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.to_ascii_lowercase().starts_with(&key) && n.ends_with(".owc"))
            })
            .ok_or_else(|| anyhow::anyhow!("no .owc found for pack64 key {key} in {}", v4x.display()))?;
        let single_raw = extract_owc_spirv(&owc)
            .ok_or_else(|| anyhow::anyhow!("failed to extract SPIR-V from {}", owc.display()))?;
        let packed_raw = rewrite(&single_raw)
            .map_err(|e| anyhow::anyhow!("pack64::rewrite failed for {key}: {e}"))?;
        let single_words = cap_all_loops_for_test(&single_raw, TEST_MAX_LOOP_TURNS)
            .map_err(|e| anyhow::anyhow!("loop-cap failed for {key} (single): {e}"))?;
        let packed_words = cap_all_loops_for_test(&packed_raw, TEST_MAX_LOOP_TURNS)
            .map_err(|e| anyhow::anyhow!("loop-cap failed for {key} (packed): {e}"))?;

        const W: u32 = 64;
        const H: u32 = 32;
        const TEXELS: usize = (W * H) as usize;
        const IMAGE_BYTES: usize = TEXELS * 16;
        const VIEWS: u32 = 256;
        const OUT_SLOTS: usize = 32;
        const SAMPLERS: u32 = 16384;
        const CB_BYTES: u64 = 16 * 1024;
        const BDA_BYTES: u64 = 64 * 1024;
        const TEXEL_BUF_ELEMS: usize = 1024;
        const TEXEL_BUF_BYTES: u64 = (TEXEL_BUF_ELEMS * 4) as u64;
        const PC0: u32 = 0;
        const PC1: u32 = 2; // small bounded push[1] (safe as both descriptor offset & loop count)
        const CANARY: [u32; 4] = [0xDEAD_BEEF, 0xCAFE_BABE, 0x1357_9BDF, 0x2468_ACE0];
        const MAX_SINGLE_MS: f64 = 50.0;
        const FENCE_TIMEOUT_NS: u64 = 500_000_000; // 500 ms hard fence timeout

        let gpu = Gpu::open()?;
        let d = &gpu.device;
        let extent = vk::Extent3D { width: W, height: H, depth: 1 };

        // Deterministic finite [0.25, 0.75] source textures (no random words).
        const SRC_IMGS: usize = 16;
        let mut src_images = Vec::with_capacity(SRC_IMGS);
        let mut src_views = Vec::with_capacity(SRC_IMGS);
        let mut src_staging = Vec::with_capacity(SRC_IMGS);
        for img_idx in 0..SRC_IMGS {
            let img = Image::new(&gpu, 2, vk::ImageType::TYPE_2D, extent, 1, 1, 4)?;
            let mut u = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::SAMPLED);
            let view = unsafe {
                d.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(img.image)
                        .format(vk::Format::R32G32B32A32_SFLOAT)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .subresource_range(img.range(A::COLOR))
                        .push_next(&mut u),
                    None,
                )?
            };
            let stg = Buffer::new(&gpu, IMAGE_BYTES as u64, Placement::Mapped)?;
            let ptr = stg.mapping().unwrap().as_ptr().cast::<f32>();
            for y in 0..(H as usize) {
                for x in 0..(W as usize) {
                    let base = (y * (W as usize) + x) * 4;
                    let fx = 0.25 + 0.5 * ((x as f32) / (W as f32));
                    let fy = 0.25 + 0.5 * ((y as f32) / (H as f32));
                    let fi = 0.25 + 0.03 * (img_idx as f32);
                    let fw = 0.5;
                    unsafe {
                        ptr.add(base + 0).write(fx);
                        ptr.add(base + 1).write(fy);
                        ptr.add(base + 2).write(fi);
                        ptr.add(base + 3).write(fw);
                    }
                }
            }
            src_images.push(img);
            src_views.push(view);
            src_staging.push(stg);
        }

        let mut out_images = Vec::with_capacity(OUT_SLOTS);
        let mut out_views = Vec::with_capacity(OUT_SLOTS);
        for _ in 0..OUT_SLOTS {
            let img = Image::new(&gpu, 2, vk::ImageType::TYPE_2D, extent, 1, 1, 4)?;
            let mut u = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::STORAGE);
            let view = unsafe {
                d.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(img.image)
                        .format(vk::Format::R32G32B32A32_SFLOAT)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .subresource_range(img.range(A::COLOR))
                        .push_next(&mut u),
                    None,
                )?
            };
            out_images.push(img);
            out_views.push(view);
        }
        let canary_buf = Buffer::new(&gpu, IMAGE_BYTES as u64, Placement::Mapped)?;
        {
            let ptr = canary_buf.mapping().unwrap().as_ptr().cast::<[u32; 4]>();
            for i in 0..TEXELS {
                unsafe { ptr.add(i).write(CANARY) };
            }
        }
        let readback_buf = Buffer::new(&gpu, (OUT_SLOTS * IMAGE_BYTES) as u64, Placement::Mapped)?;

        // Unique non-colliding tile coordinates (valid for both 41686a94 and 12e27970).
        let texel_buf = Buffer::new(&gpu, TEXEL_BUF_BYTES, Placement::Mapped)?;
        {
            let ptr = texel_buf.mapping().unwrap().as_ptr().cast::<u32>();
            for i in 0..TEXEL_BUF_ELEMS {
                let val = if i < 4 {
                    (i as u32) * 2
                } else {
                    let tx = ((i as u32) % 4) * 2;
                    let ty = (((i as u32) / 4) % 4) * 4;
                    (ty << 16) | tx
                };
                unsafe { ptr.add(i).write(val) };
            }
        }
        let texel_view = unsafe {
            d.create_buffer_view(
                &vk::BufferViewCreateInfo::default()
                    .buffer(texel_buf.handle)
                    .format(vk::Format::R32_SFLOAT)
                    .offset(0)
                    .range(TEXEL_BUF_BYTES),
                None,
            )?
        };
        let out_texel_buf = Buffer::new(&gpu, TEXEL_BUF_BYTES, Placement::Mapped)?;
        let out_texel_view = unsafe {
            d.create_buffer_view(
                &vk::BufferViewCreateInfo::default()
                    .buffer(out_texel_buf.handle)
                    .format(vk::Format::R32_SFLOAT)
                    .offset(0)
                    .range(TEXEL_BUF_BYTES),
                None,
            )?
        };

        // Bounded deterministic CBV (small integers 1..4, never random words or ~1e9 float-bits).
        let cb_buf = Buffer::new(&gpu, CB_BYTES, Placement::Mapped)?;
        let fill_cb = |cb_mode: u32| {
            let ptr = cb_buf.mapping().unwrap().as_ptr().cast::<u32>();
            let dwords = (CB_BYTES as usize) / 4;
            for i in 0..dwords {
                let v = if cb_mode == 0 {
                    ((i as u32) & 3) + 1 // 1..4: bounded small ints & tiny non-zero floats
                } else {
                    (i as u32) & 3 // 0..3: includes exact 0.0f / 0u
                };
                unsafe { ptr.add(i).write(v) };
            }
            let write_v4 = |vec_idx: usize, vals: [u32; 4]| {
                for (c, v) in vals.into_iter().enumerate() {
                    unsafe { ptr.add(vec_idx * 4 + c).write(v) };
                }
            };
            let dims = [
                (W as f32).to_bits(),
                (H as f32).to_bits(),
                (1.0f32 / W as f32).to_bits(),
                (1.0f32 / H as f32).to_bits(),
            ];
            write_v4(1, dims);
            write_v4(17, dims);
            write_v4(31, [2, 2, cb_mode, 0]);
            unsafe {
                ptr.add(157).write(3); // c370c808 HZB max step count = 3
                ptr.add(630).write(0);
                ptr.add(631).write(0);
            }
        };

        // Valid mapped 64 KiB BDA backing buffer for records_buf slots & fallback BDA page
        // so raw BDA shaders (8f9eb68d, 3cf39f44, 06bb6e72, 82a2ad6d, b48d48f8, cb90a66c)
        // never dereference GPU address 0x0.
        let bda_buf = Buffer::with_usage(
            &gpu,
            BDA_BYTES,
            Placement::Mapped,
            vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS | vk::BufferUsageFlags::STORAGE_BUFFER,
        )?;
        let fill_bda = || {
            let ptr = bda_buf.mapping().unwrap().as_ptr().cast::<u32>();
            let dwords = (BDA_BYTES as usize) / 4;
            for i in 0..dwords {
                unsafe { ptr.add(i).write((i as u32) & 3) };
            }
        };

        let records_buf = Buffer::new(&gpu, 8192, Placement::Mapped)?;
        {
            let rptr = records_buf.mapping().unwrap().as_ptr().cast::<u32>();
            let base_lo = bda_buf.address as u32;
            let base_hi = (bda_buf.address >> 32) as u32;
            for slot in 0..255usize {
                unsafe {
                    rptr.add(slot * 8 + 0).write(base_lo);
                    rptr.add(slot * 8 + 1).write(base_hi);
                    rptr.add(slot * 8 + 2).write(4096); // safe window inside 64 KiB bda_buf
                    rptr.add(slot * 8 + 3).write(16);
                    rptr.add(slot * 8 + 4).write(0);
                    rptr.add(slot * 8 + 5).write(0);
                    rptr.add(slot * 8 + 6).write(0);
                    rptr.add(slot * 8 + 7).write(0);
                }
            }
            // Last 2 dwords of records_buf = fallback BDA address (halfway into bda_buf, 32 KiB room).
            let fb_addr = bda_buf.address + 32_768;
            unsafe {
                rptr.add(2046).write(fb_addr as u32);
                rptr.add(2047).write((fb_addr >> 32) as u32);
            }
        }
        let trip_buf = Buffer::with_usage(
            &gpu,
            64,
            Placement::Mapped,
            vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS | vk::BufferUsageFlags::STORAGE_BUFFER,
        )?;
        let usage_buf = Buffer::new(&gpu, 4096, Placement::Mapped)?;
        let indirect_staging = Buffer::with_usage(
            &gpu,
            64,
            Placement::Mapped,
            vk::BufferUsageFlags::INDIRECT_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        )?;

        let sampler = unsafe {
            d.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )?
        };

        let stage = vk::ShaderStageFlags::COMPUTE;
        use vk::DescriptorBindingFlags as F;
        let late = F::UPDATE_AFTER_BIND | F::PARTIALLY_BOUND | F::UPDATE_UNUSED_WHILE_PENDING;
        let s0_bindings = [
            vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(stage),
            vk::DescriptorSetLayoutBinding::default().binding(1).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(VIEWS).stage_flags(stage),
            vk::DescriptorSetLayoutBinding::default().binding(2).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(VIEWS).stage_flags(stage),
            vk::DescriptorSetLayoutBinding::default().binding(3).descriptor_type(vk::DescriptorType::SAMPLER).descriptor_count(SAMPLERS).stage_flags(stage),
            vk::DescriptorSetLayoutBinding::default().binding(4).descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER).descriptor_count(VIEWS).stage_flags(stage),
            vk::DescriptorSetLayoutBinding::default().binding(5).descriptor_type(vk::DescriptorType::STORAGE_TEXEL_BUFFER).descriptor_count(VIEWS).stage_flags(stage),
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
            vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(VIEWS).stage_flags(stage),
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

        let pool_sizes = [
            vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 2 + VIEWS },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: VIEWS },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: VIEWS },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLER, descriptor_count: SAMPLERS },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::UNIFORM_TEXEL_BUFFER, descriptor_count: VIEWS },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_TEXEL_BUFFER, descriptor_count: VIEWS },
        ];
        let dpool = unsafe {
            d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
                    .max_sets(2)
                    .pool_sizes(&pool_sizes),
                None,
            )?
        };
        let sets = unsafe {
            d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(dpool)
                    .set_layouts(&[dsl0, dsl1]),
            )?
        };
        let (set0, set1) = (sets[0], sets[1]);

        let rec_bi = [vk::DescriptorBufferInfo::default().buffer(records_buf.handle).offset(0).range(8192)];
        let use_bi = [vk::DescriptorBufferInfo::default().buffer(usage_buf.handle).offset(0).range(4096)];
        let sampled_infos: Vec<vk::DescriptorImageInfo> = (0..VIEWS as usize)
            .map(|i| vk::DescriptorImageInfo::default().image_view(src_views[i % SRC_IMGS]).image_layout(ImageLayout::GENERAL))
            .collect();
        let storage_infos: Vec<vk::DescriptorImageInfo> = (0..VIEWS as usize)
            .map(|i| vk::DescriptorImageInfo::default().image_view(out_views[i % OUT_SLOTS]).image_layout(ImageLayout::GENERAL))
            .collect();
        let texel_views: Vec<vk::BufferView> = vec![texel_view; VIEWS as usize];
        let out_texel_views: Vec<vk::BufferView> = vec![out_texel_view; VIEWS as usize];
        let cb_infos: Vec<vk::DescriptorBufferInfo> = (0..VIEWS)
            .map(|_| vk::DescriptorBufferInfo::default().buffer(cb_buf.handle).offset(0).range(CB_BYTES))
            .collect();
        let samp_info = [vk::DescriptorImageInfo::default().sampler(sampler)];
        let mut writes = vec![
            vk::WriteDescriptorSet::default().dst_set(set0).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&rec_bi),
            vk::WriteDescriptorSet::default().dst_set(set0).dst_binding(1).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&sampled_infos),
            vk::WriteDescriptorSet::default().dst_set(set0).dst_binding(2).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&storage_infos),
            vk::WriteDescriptorSet::default().dst_set(set0).dst_binding(4).descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER).texel_buffer_view(&texel_views),
            vk::WriteDescriptorSet::default().dst_set(set0).dst_binding(5).descriptor_type(vk::DescriptorType::STORAGE_TEXEL_BUFFER).texel_buffer_view(&out_texel_views),
            vk::WriteDescriptorSet::default().dst_set(set0).dst_binding(6).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&use_bi),
            vk::WriteDescriptorSet::default().dst_set(set1).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&cb_infos),
        ];
        for slot in (0u32..=1u32).chain(16128u32..=16144u32) {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set0)
                    .dst_binding(3)
                    .dst_array_element(slot)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(&samp_info),
            );
        }
        unsafe { d.update_descriptor_sets(&writes, &[]) };

        let cmd_pool = unsafe {
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
                    .queue_family_index(gpu.family),
                None,
            )?
        };
        let cmd = unsafe {
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cmd_pool)
                    .command_buffer_count(1),
            )?
        }[0];
        let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None)? };

        let reg = vk::BufferImageCopy::default()
            .image_extent(extent)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: A::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            });

        unsafe {
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            let init_src: Vec<_> = src_images
                .iter()
                .map(|img| img.barrier(Stage::COPY, Access::TRANSFER_WRITE, false))
                .collect();
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&init_src));
            for (img, stg) in src_images.iter().zip(src_staging.iter()) {
                d.cmd_copy_buffer_to_image(cmd, stg.handle, img.image, ImageLayout::GENERAL, &[reg]);
            }
            let ready_src: Vec<_> = src_images
                .iter()
                .map(|img| img.barrier(Stage::COMPUTE_SHADER, Access::SHADER_SAMPLED_READ, true))
                .collect();
            let init_out: Vec<_> = out_images
                .iter()
                .map(|img| img.barrier(Stage::COPY, Access::TRANSFER_WRITE, false))
                .collect();
            let mut all_b = ready_src;
            all_b.extend(init_out);
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&all_b));
            d.end_command_buffer(cmd)?;
            let ci = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&ci)], fence)?;
            d.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS)?;
            d.reset_fences(&[fence])?;
        }

        let run_once = |form: &str,
                        case_label: &str,
                        pipeline: vk::Pipeline,
                        push: &[u32; 32],
                        gx: u32,
                        gy: u32,
                        gz: u32,
                        use_indirect: bool|
         -> anyhow::Result<(Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>, f64, u32)> {
            unsafe {
                let trip_ptr = trip_buf.mapping().unwrap().as_ptr().cast::<u32>();
                trip_ptr.write_volatile(0);
                let ot_ptr = out_texel_buf.mapping().unwrap().as_ptr().cast::<u32>();
                for i in 0..TEXEL_BUF_ELEMS {
                    ot_ptr.add(i).write(CANARY[i & 3]);
                }
                d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
                let to_clear: Vec<_> = out_images
                    .iter()
                    .map(|img| img.barrier(Stage::COPY, Access::TRANSFER_WRITE, true))
                    .collect();
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_clear));
                for img in &out_images {
                    d.cmd_copy_buffer_to_image(cmd, canary_buf.handle, img.image, ImageLayout::GENERAL, &[reg]);
                }
                let to_cs: Vec<_> = out_images
                    .iter()
                    .map(|img| img.barrier(Stage::COMPUTE_SHADER, Access::SHADER_STORAGE_WRITE | Access::SHADER_STORAGE_READ, true))
                    .collect();
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_cs));

                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pl, 0, &[set0, set1], &[]);
                let push_bytes = std::slice::from_raw_parts(push.as_ptr().cast::<u8>(), 128);
                d.cmd_push_constants(cmd, pl, stage, 0, push_bytes);
                if use_indirect {
                    d.cmd_dispatch_indirect(cmd, indirect_staging.handle, 0);
                } else {
                    d.cmd_dispatch(cmd, gx, gy, gz);
                }

                let to_rb: Vec<_> = out_images
                    .iter()
                    .map(|img| img.barrier(Stage::COPY, Access::TRANSFER_READ, true))
                    .collect();
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_rb));
                for (slot, img) in out_images.iter().enumerate() {
                    let mut r = reg;
                    r.buffer_offset = (slot * IMAGE_BYTES) as u64;
                    d.cmd_copy_image_to_buffer(cmd, img.image, ImageLayout::GENERAL, readback_buf.handle, &[r]);
                }
                let host = [vk::MemoryBarrier2::default()
                    .src_stage_mask(Stage::ALL_COMMANDS)
                    .src_access_mask(Access::MEMORY_WRITE)
                    .dst_stage_mask(Stage::HOST)
                    .dst_access_mask(Access::HOST_READ)];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&host));
                d.end_command_buffer(cmd)?;

                eprintln!(
                    "pack64 gpu SUBMIT | key={key} form={form} case={case_label} gx={gx} gy={gy} gz={gz} indirect={use_indirect}"
                );
                let _ = std::io::stderr().flush();
                let t0 = Instant::now();
                let ci = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&ci)], fence)?;
                d.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS)?;
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                d.reset_fences(&[fence])?;
                let tripped = trip_ptr.read_volatile();
                eprintln!(
                    "pack64 gpu DONE | key={key} form={form} case={case_label} ms={elapsed_ms:.3} loop_cap_tripped={tripped}"
                );
                let _ = std::io::stderr().flush();

                let img_slice = std::slice::from_raw_parts(
                    readback_buf.mapping().unwrap().as_ptr().cast::<u32>(),
                    OUT_SLOTS * TEXELS * 4,
                );
                let buf_slice = std::slice::from_raw_parts(
                    out_texel_buf.mapping().unwrap().as_ptr().cast::<u32>(),
                    TEXEL_BUF_ELEMS,
                );
                let cb_slice = std::slice::from_raw_parts(
                    cb_buf.mapping().unwrap().as_ptr().cast::<u32>(),
                    (CB_BYTES as usize) / 4,
                );
                let bda_slice = std::slice::from_raw_parts(
                    bda_buf.mapping().unwrap().as_ptr().cast::<u32>(),
                    (BDA_BYTES as usize) / 4,
                );
                Ok((img_slice.to_vec(), buf_slice.to_vec(), cb_slice.to_vec(), bda_slice.to_vec(), elapsed_ms, tripped))
            }
        };

        let make_pipe = |words: &[u32]| -> anyhow::Result<(vk::ShaderModule, vk::Pipeline)> {
            let m = unsafe {
                d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)?
            };
            let info = vk::ComputePipelineCreateInfo::default()
                .layout(pl)
                .stage(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(stage)
                        .module(m)
                        .name(c"main"),
                );
            let p = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) }
                .map_err(|e| anyhow::anyhow!("create_compute_pipelines failed: {e:?}"))?[0];
            Ok((m, p))
        };

        // Small dispatches (1..3 groups, gy=1 -> zero cross-row RMW races).
        let cases: &[(&str, u32, u32, bool, u32)] = &[
            ("direct_even_2x1_cb0", 2, 1, false, 0),
            ("direct_odd_3x1_cb0", 3, 1, false, 0),
            ("direct_odd_3x1_cb1", 3, 1, false, 1),
            ("indirect_odd_3x1_cb0", 3, 1, true, 0),
        ];

        let (m_s, p_s) = make_pipe(&single_words)?;
        let (m_p, p_p) = make_pipe(&packed_words)?;
        let mut total_written_s = 0usize;
        let mut total_mismatches = 0usize;
        let mut first_diff = None;

        for &(label, gx, gy, indirect, cb_mode) in cases {
            fill_cb(cb_mode);
            fill_bda();
            let cb_init = unsafe {
                std::slice::from_raw_parts(
                    cb_buf.mapping().unwrap().as_ptr().cast::<u32>(),
                    (CB_BYTES as usize) / 4,
                )
                .to_vec()
            };
            let bda_init = unsafe {
                std::slice::from_raw_parts(
                    bda_buf.mapping().unwrap().as_ptr().cast::<u32>(),
                    (BDA_BYTES as usize) / 4,
                )
                .to_vec()
            };
            let mut push_s = [0u32; 32];
            push_s[0] = PC0;
            push_s[1] = PC1;
            push_s[TEST_TRIP_PUSH_LO as usize] = trip_buf.address as u32;
            push_s[TEST_TRIP_PUSH_HI as usize] = (trip_buf.address >> 32) as u32;
            let (out_s, buf_s, cb_s, bda_s, single_ms, single_trip) =
                run_once("single", label, p_s, &push_s, gx, gy, 1, false)?;
            anyhow::ensure!(
                single_trip == 0,
                "SINGLE shader {key} ({label}) hit loop cap ({TEST_MAX_LOOP_TURNS} turns, count={single_trip}); failing instead of hanging"
            );
            anyhow::ensure!(
                single_ms < MAX_SINGLE_MS,
                "SINGLE shader {key} ({label}) took {single_ms:.2} ms (>= {MAX_SINGLE_MS} ms limit); refusing to submit packed"
            );

            // Re-fill cb_buf and bda_buf identically before packed run.
            fill_cb(cb_mode);
            fill_bda();
            let mut push_p = push_s;
            if indirect {
                let stg_ptr = indirect_staging.mapping().unwrap().as_ptr().cast::<u32>();
                unsafe {
                    stg_ptr.add(0).write(gx.div_ceil(2));
                    stg_ptr.add(1).write(gy);
                    stg_ptr.add(2).write(1);
                    stg_ptr.add(3).write(gx);
                }
                let orig_x_addr = indirect_staging.address + 12;
                push_p[PUSH_LO as usize] = orig_x_addr as u32;
                push_p[PUSH_HI as usize] = ((orig_x_addr >> 32) as u32) | INDIRECT_HI_TAG;
            } else {
                push_p[PUSH_LO as usize] = gx;
                push_p[PUSH_HI as usize] = 0;
            }
            let (out_p, buf_p, cb_p, bda_p, packed_ms, packed_trip) =
                run_once("packed", label, p_p, &push_p, gx.div_ceil(2), gy, 1, indirect)?;
            anyhow::ensure!(
                packed_trip == 0,
                "PACKED shader {key} ({label}) hit loop cap ({TEST_MAX_LOOP_TURNS} turns, count={packed_trip})"
            );
            anyhow::ensure!(
                packed_ms < MAX_SINGLE_MS,
                "PACKED shader {key} ({label}) took {packed_ms:.2} ms (>= {MAX_SINGLE_MS} ms limit)"
            );

            let mut written_s = 0usize;
            let mut written_p = 0usize;
            let mut mismatches = 0usize;
            for t in 0..(OUT_SLOTS * TEXELS) {
                let s4 = &out_s[t * 4..t * 4 + 4];
                let p4 = &out_p[t * 4..t * 4 + 4];
                if s4 != CANARY {
                    written_s += 1;
                }
                if p4 != CANARY {
                    written_p += 1;
                }
                if s4 != p4 {
                    mismatches += 1;
                    if first_diff.is_none() {
                        let slot = t / TEXELS;
                        let pix = t % TEXELS;
                        first_diff = Some((label, slot, pix % (W as usize), pix / (W as usize), s4.to_vec(), p4.to_vec()));
                    }
                }
            }
            for (i, (&sv, &pv)) in buf_s.iter().zip(buf_p.iter()).enumerate() {
                if sv != CANARY[i & 3] {
                    written_s += 1;
                }
                if pv != CANARY[i & 3] {
                    written_p += 1;
                }
                if sv != pv {
                    mismatches += 1;
                }
            }
            for (i, ((&init_v, &sv), &pv)) in cb_init.iter().zip(cb_s.iter()).zip(cb_p.iter()).enumerate() {
                if sv != init_v {
                    written_s += 1;
                }
                if pv != init_v {
                    written_p += 1;
                }
                if sv != pv {
                    mismatches += 1;
                    if first_diff.is_none() {
                        first_diff = Some((label, 998, i, 0, vec![sv], vec![pv]));
                    }
                }
            }
            for (i, ((&init_v, &sv), &pv)) in bda_init.iter().zip(bda_s.iter()).zip(bda_p.iter()).enumerate() {
                if sv != init_v {
                    written_s += 1;
                }
                if pv != init_v {
                    written_p += 1;
                }
                if sv != pv {
                    mismatches += 1;
                    if first_diff.is_none() {
                        first_diff = Some((label, 999, i, 0, vec![sv], vec![pv]));
                    }
                }
            }
            total_written_s += written_s;
            total_mismatches += mismatches;
            eprintln!(
                "pack64 gpu eq | key={key} case={label} gx={gx} gy={gy} single_ms={single_ms:.3} packed_ms={packed_ms:.3} written_single={written_s} written_packed={written_p} mismatches={mismatches}"
            );
            let _ = std::io::stderr().flush();
            anyhow::ensure!(
                mismatches == 0,
                "pack64 gpu eq MISMATCH on {key} ({label}): {mismatches} diffs, first={first_diff:?}"
            );
        }

        eprintln!(
            "pack64 gpu eq RESULT | key={key} status={} total_written={total_written_s} mismatches={total_mismatches}",
            if total_written_s > 0 { "PROVEN_EXACT" } else { "ZERO_OUT_BOUNDED" }
        );
        let _ = std::io::stderr().flush();

        unsafe {
            d.device_wait_idle()?;
            d.destroy_pipeline(p_s, None);
            d.destroy_pipeline(p_p, None);
            d.destroy_shader_module(m_s, None);
            d.destroy_shader_module(m_p, None);
            d.destroy_fence(fence, None);
            d.destroy_command_pool(cmd_pool, None);
            d.destroy_descriptor_pool(dpool, None);
            d.destroy_pipeline_layout(pl, None);
            d.destroy_descriptor_set_layout(dsl1, None);
            d.destroy_descriptor_set_layout(dsl0, None);
            d.destroy_sampler(sampler, None);
            d.destroy_buffer_view(out_texel_view, None);
            d.destroy_buffer_view(texel_view, None);
            for v in src_views {
                d.destroy_image_view(v, None);
            }
            for v in out_views {
                d.destroy_image_view(v, None);
            }
        }
        Ok(())
    }

    /// Polaris (GCN4 / RX 580) max waves/SIMD from driver VGPRs and LDS bytes.
    /// 256 VGPRs/SIMD (4-VGPR granularity, max 10 waves/SIMD); 64 KiB LDS/CU
    /// (512-byte granularity) shared across 4 SIMDs.
    fn polaris_waves_per_simd(vgprs: u32, lds_bytes: usize) -> (u32, u32) {
        let v_alloc = vgprs.max(4).next_multiple_of(4);
        let by_vgpr = (256 / v_alloc).min(10);
        let by_lds = if lds_bytes == 0 {
            10
        } else {
            let gran = lds_bytes.next_multiple_of(512);
            let wgs_per_cu = (65536 / gran) as u32;
            (wgs_per_cu / 4).min(10)
        };
        (by_vgpr.min(by_lds), by_vgpr)
    }

    /// Queries the AMD Vulkan driver (`VK_AMD_shader_info`) for exact VGPRs, SGPRs,
    /// LDS bytes, scratch bytes, and Polaris waves/SIMD for EVERY listed program
    /// (single vs packed). Fails if any listed program falls to fewer waves/SIMD
    /// when packed than today. Single-threaded, no dispatch, zero TDR risk.
    #[test]
    fn gpu_pack64_driver_registers_and_occupancy() -> anyhow::Result<()> {
        use ash::vk;
        use crate::gpu::Gpu;

        let v4x = Path::new(r"C:\gold-wolf\core2-target\shader-v4x\native");
        if !v4x.is_dir() {
            return Ok(());
        }
        let gpu = Gpu::open()?;
        let Some(info_ext) = gpu.shader_info.as_ref() else {
            eprintln!("VK_AMD_shader_info not available on this device; skipping register audit");
            return Ok(());
        };
        let d = &gpu.device;

        let keys_all = Path::new(r"C:\gold-wolf\md-reports\pack64_keys_all.txt");
        let text = std::fs::read_to_string(keys_all)
            .or_else(|_| std::fs::read_to_string(r"C:\gold-wolf\md-reports\pack64_keys_3.txt"))
            .unwrap_or_default();
        let mut keys: Vec<String> = parse_keys(&text).into_iter().collect();
        keys.sort();
        // Also audit excluded LDS shaders for exact driver numbers without failing the gate.
        let excluded: HashSet<&str> = ["128424b3011dae43", "d8b303b48ab3c93f", "e30970f1727063fd"]
            .into_iter()
            .collect();
        let mut audit_keys = keys.clone();
        for &ex in &excluded {
            if !audit_keys.iter().any(|k| k == ex) {
                audit_keys.push(ex.to_owned());
            }
        }

        let entries: Vec<PathBuf> = std::fs::read_dir(v4x)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .collect();

        // Build matching bindless set0 + set1 pipeline layout for compilation.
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

        let mut regressions: Vec<String> = Vec::new();
        for key in &audit_keys {
            let Some(owc) = entries.iter().find(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.to_ascii_lowercase().starts_with(key) && n.ends_with(".owc"))
            }) else {
                continue;
            };
            let single = extract_owc_spirv(owc).expect("extract single SPIR-V");
            let packed = rewrite(&single).unwrap_or_else(|e| panic!("rewrite {key}: {e}"));
            let compile_stats = |words: &[u32]| -> anyhow::Result<vk::ShaderStatisticsInfoAMD> {
                let m = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)? };
                let ci = vk::ComputePipelineCreateInfo::default().layout(pl).stage(
                    vk::PipelineShaderStageCreateInfo::default().stage(stage).module(m).name(c"main"),
                );
                let p = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None) }
                    .map_err(|e| anyhow::anyhow!("compile {key}: {e:?}"))?[0];
                let stats = unsafe { info_ext.get_shader_info_statistics(p, stage)? };
                unsafe {
                    d.destroy_pipeline(p, None);
                    d.destroy_shader_module(m, None);
                }
                Ok(stats)
            };
            let s = compile_stats(&single)?;
            let p = compile_stats(&packed)?;
            let (s_occ, s_v_occ) = polaris_waves_per_simd(s.resource_usage.num_used_vgprs, s.resource_usage.lds_usage_size_in_bytes);
            let (p_occ, p_v_occ) = polaris_waves_per_simd(p.resource_usage.num_used_vgprs, p.resource_usage.lds_usage_size_in_bytes);
            let is_listed = !excluded.contains(key.as_str());
            let tag = if !is_listed {
                "EXCLUDED_AUDIT"
            } else if p_occ < s_occ {
                "OCC_DROP"
            } else {
                "OK"
            };
            eprintln!(
                "pack64 regs | key={key} [{tag}] single=(vgpr={} sgpr={} lds={} scratch={} occ={}/v{}) packed=(vgpr={} sgpr={} lds={} scratch={} occ={}/v{})",
                s.resource_usage.num_used_vgprs,
                s.resource_usage.num_used_sgprs,
                s.resource_usage.lds_usage_size_in_bytes,
                s.resource_usage.scratch_mem_usage_in_bytes,
                s_occ,
                s_v_occ,
                p.resource_usage.num_used_vgprs,
                p.resource_usage.num_used_sgprs,
                p.resource_usage.lds_usage_size_in_bytes,
                p.resource_usage.scratch_mem_usage_in_bytes,
                p_occ,
                p_v_occ,
            );
            if is_listed && p_occ < s_occ {
                regressions.push(format!(
                    "{key}: waves/SIMD dropped {s_occ} -> {p_occ} (vgpr {}->{}, lds {}->{})",
                    s.resource_usage.num_used_vgprs,
                    p.resource_usage.num_used_vgprs,
                    s.resource_usage.lds_usage_size_in_bytes,
                    p.resource_usage.lds_usage_size_in_bytes
                ));
            }
        }

        unsafe {
            d.destroy_pipeline_layout(pl, None);
            d.destroy_descriptor_set_layout(dsl1, None);
            d.destroy_descriptor_set_layout(dsl0, None);
        }
        assert!(
            regressions.is_empty(),
            "pack64 occupancy regression detected (remove from list):\n{}",
            regressions.join("\n")
        );
        Ok(())
    }

    /// Runs a real RX 580 compute shader exercising ALL `HalfWave` operations
    /// (`BroadcastFirst` inside a divergent waterfall loop, `BitwiseOr`/`IAdd`/`UMin`/`UMax`
    /// `ClusteredReduce(32)`, wave32 `Ballot`, `BallotBitCount` `ExclusiveScan`, `Elect`,
    /// `All`, `Any`, `AllEqual`, `Shuffle`, `Workgroup` LDS `uint[32] -> uint[64]`, and
    /// `LocalSize 4x4x2 -> 4x4x4`) in single vs packed form across even & odd X (direct & indirect),
    /// proving bit-for-bit equality for every invocation and zero cross-half contamination.
    #[test]
    fn gpu_pack64_half_wave_ops_exact_on_rx580() -> anyhow::Result<()> {
        use ash::vk::{self, AccessFlags2 as Access, PipelineStageFlags2 as Stage};
        use crate::{gpu::Gpu, memory::{Buffer, Placement}};

        // Build SPIR-V compute shader:
        //   LocalSize 4 4 2 (32 threads/group; uses LI.x, LI.y, LI.z)
        //   set 0 binding 0: SSBO uint[] input  (32 uints per workgroup)
        //   set 0 binding 1: SSBO uint[] output (8 uints per invocation = 256 uints/group)
        //   Workgroup uint[32] lds
        //   For each invocation tid = (li.z << 4) | (li.y << 2) | li.x:
        //     v = in[wg.x * 32 + tid]
        //     0: waterfall loop with BroadcastFirst over (v & 3) accumulating sum of matched rounds
        //     1: GroupNonUniformBitwiseOr(Reduce, v)
        //     2: GroupNonUniformIAdd(Reduce, v & 255)
        //     3: GroupNonUniformUMin(Reduce, v) ^ GroupNonUniformUMax(Reduce, v)
        //     4: GroupNonUniformBallot(v & 1 != 0).x
        //     5: GroupNonUniformBallotBitCount(ExclusiveScan, ballot) | (Elect ? 0x100 : 0) | (Any ? 0x200 : 0) | (All ? 0x400 : 0) | (AllEqual ? 0x800 : 0)
        //     6: GroupNonUniformShuffle(v, 31 - tid)
        //     7: lds[tid] = v ^ wg.x; out = lds[tid] (tests LDS half isolation + LI.z)
        let mut e = Emit { next: 200, words: vec![0x0723_0203, 0x0001_0500, 0, 200, 0] };
        e.op(OP_CAPABILITY, &[1]); // Shader
        e.op(OP_CAPABILITY, &[CAP_INT64]);
        e.op(OP_CAPABILITY, &[CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES]);
        e.op(OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM]);
        e.op(OP_CAPABILITY, &[62]); // GroupNonUniformVote
        e.op(OP_CAPABILITY, &[63]); // GroupNonUniformArithmetic
        e.op(OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM_BALLOT]);
        e.op(OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM_SHUFFLE]);
        e.op(OP_MEMORY_MODEL, &[5348, 1]);
        e.op(OP_ENTRY_POINT, &[EXEC_MODEL_GL_COMPUTE, 10, 0x6e69_616d, 0, 11, 12, 13, 30, 31, 43]);
        e.op(OP_EXECUTION_MODE, &[10, EXEC_MODE_LOCAL_SIZE, 4, 4, 2]);
        e.op(OP_DECORATE, &[12, DECORATION_BUILT_IN, BUILTIN_WORKGROUP_ID]);
        e.op(OP_DECORATE, &[13, DECORATION_BUILT_IN, BUILTIN_LOCAL_INVOCATION_ID]);
        e.op(OP_DECORATE, &[7, 6, 4]); // ArrayStride 4 on uint[32]
        e.op(OP_DECORATE, &[8, 2]); // Block on push struct
        e.op(72, &[8, 0, 35, 0]); // MemberDecorate Offset 0
        e.op(OP_DECORATE, &[25, 6, 4]); // ArrayStride 4 on runtime uint[]
        e.op(OP_DECORATE, &[26, 2]); // Block on SSBO struct
        e.op(72, &[26, 0, 35, 0]);
        e.op(OP_DECORATE, &[30, DECORATION_DESCRIPTOR_SET, 0]);
        e.op(OP_DECORATE, &[30, DECORATION_BINDING, 0]);
        e.op(OP_DECORATE, &[31, DECORATION_DESCRIPTOR_SET, 0]);
        e.op(OP_DECORATE, &[31, DECORATION_BINDING, 1]);

        e.op(OP_TYPE_VOID, &[1]);
        e.op(OP_TYPE_BOOL, &[2]);
        e.op(OP_TYPE_INT, &[3, 32, 0]);
        e.op(OP_TYPE_VECTOR, &[4, 3, 3]); // v3uint
        e.op(OP_TYPE_VECTOR, &[24, 3, 4]); // v4uint
        e.op(OP_CONSTANT, &[3, 5, 32]);
        e.op(OP_CONSTANT, &[3, 6, 0]);
        e.op(OP_CONSTANT, &[3, 44, 3]); // ScopeSubgroup / const 3
        e.op(OP_CONSTANT, &[3, 46, 1]);
        e.op(OP_CONSTANT, &[3, 47, 2]);
        e.op(OP_CONSTANT, &[3, 48, 4]);
        e.op(OP_CONSTANT, &[3, 49, 8]);
        e.op(OP_CONSTANT, &[3, 50, 31]);
        e.op(OP_CONSTANT, &[3, 51, 255]);
        e.op(OP_CONSTANT, &[3, 52, 0x100]);
        e.op(OP_CONSTANT, &[3, 53, 0x200]);
        e.op(OP_CONSTANT, &[3, 54, 0x400]);
        e.op(OP_CONSTANT, &[3, 55, 0x800]);
        e.op(OP_CONSTANT, &[3, 56, 5]);
        e.op(OP_CONSTANT, &[3, 57, 6]);
        e.op(OP_CONSTANT, &[3, 58, 7]);
        e.op(OP_CONSTANT_FALSE, &[2, 59]);
        e.op(OP_CONSTANT_TRUE, &[2, 60]);
        e.op(OP_TYPE_ARRAY, &[7, 3, 5]);
        e.op(OP_TYPE_STRUCT, &[8, 7]);
        e.op(OP_TYPE_POINTER, &[9, STORAGE_PUSH_CONSTANT, 8]);
        e.op(OP_TYPE_POINTER, &[15, STORAGE_PUSH_CONSTANT, 3]);
        e.op(OP_TYPE_POINTER, &[16, STORAGE_INPUT, 4]);
        e.op(33, &[18, 1]); // OpTypeFunction %void
        e.op(29, &[25, 3]); // OpTypeRuntimeArray %uint
        e.op(OP_TYPE_STRUCT, &[26, 25]);
        e.op(OP_TYPE_POINTER, &[27, 12, 26]); // StorageBuffer
        e.op(OP_TYPE_POINTER, &[28, 12, 3]);
        e.op(OP_TYPE_POINTER, &[42, STORAGE_WORKGROUP, 7]);
        e.op(OP_TYPE_POINTER, &[45, STORAGE_WORKGROUP, 3]);
        e.op(OP_TYPE_POINTER, &[61, 7, 3]); // Function ptr uint
        e.op(OP_TYPE_POINTER, &[62, 7, 2]); // Function ptr bool
        e.op(OP_VARIABLE, &[9, 11, STORAGE_PUSH_CONSTANT]);
        e.op(OP_VARIABLE, &[16, 12, STORAGE_INPUT]);
        e.op(OP_VARIABLE, &[16, 13, STORAGE_INPUT]);
        e.op(OP_VARIABLE, &[27, 30, 12]); // input SSBO
        e.op(OP_VARIABLE, &[27, 31, 12]); // output SSBO
        e.op(OP_VARIABLE, &[42, 43, STORAGE_WORKGROUP]); // LDS uint[32]

        // Entry function
        e.op(OP_FUNCTION, &[1, 10, 0, 18]);
        e.op(OP_LABEL, &[20]);
        e.op(OP_VARIABLE, &[61, 63, 7]); // wf_iters
        e.op(OP_VARIABLE, &[62, 64, 7]); // wf_done
        e.op(OP_LOAD, &[4, 21, 12]);
        e.op(OP_COMPOSITE_EXTRACT, &[3, 22, 21, 0]); // wg_x
        e.op(OP_LOAD, &[4, 70, 13]);
        e.op(OP_COMPOSITE_EXTRACT, &[3, 71, 70, 0]); // li_x
        e.op(OP_COMPOSITE_EXTRACT, &[3, 72, 70, 1]); // li_y
        e.op(OP_COMPOSITE_EXTRACT, &[3, 73, 70, 2]); // li_z (0 or 1)
        e.op(OP_BRANCH, &[23]);

        e.op(OP_LABEL, &[23]);
        let y4 = e.value(OP_SHIFT_LEFT_LOGICAL, 3, &[72, 47]);
        let z16 = e.value(OP_SHIFT_LEFT_LOGICAL, 3, &[73, 48]);
        let xy = e.value(OP_BITWISE_OR, 3, &[71, y4]);
        let tid = e.value(OP_BITWISE_OR, 3, &[xy, z16]); // 0..31
        let wg32 = e.value(OP_I_MUL, 3, &[22, 5]);
        let gidx = e.value(OP_I_ADD, 3, &[wg32, tid]);
        let in_ptr = e.value(OP_ACCESS_CHAIN, 28, &[30, 6, gidx]);
        let v = e.value(OP_LOAD, 3, &[in_ptr]);
        let base_out = e.value(OP_I_MUL, 3, &[gidx, 49]); // gidx * 8

        // 0: Divergent waterfall loop using BroadcastFirst on key = v & 3
        let key = e.value(OP_BITWISE_AND, 3, &[v, 44]);
        e.op(62, &[63, 6]); // OpStore %wf_iters 0
        e.op(62, &[64, 59]); // OpStore %wf_done false
        let l_hdr = e.id();
        let l_body = e.id();
        let l_active = e.id();
        let l_match = e.id();
        let l_inner_mrg = e.id();
        let l_after_act = e.id();
        let l_cont = e.id();
        let l_exit = e.id();
        e.op(OP_BRANCH, &[l_hdr]);
        e.op(OP_LABEL, &[l_hdr]);
        e.op(246, &[l_exit, l_cont, 0]); // OpLoopMerge
        e.op(OP_BRANCH, &[l_body]);
        e.op(OP_LABEL, &[l_body]);
        let done_now = e.value(OP_LOAD, 2, &[64]);
        e.op(OP_SELECTION_MERGE, &[l_after_act, 0]);
        e.op(OP_BRANCH_CONDITIONAL, &[done_now, l_after_act, l_active]);
        e.op(OP_LABEL, &[l_active]);
        let cur_key = e.value(OP_GROUP_NON_UNIFORM_BROADCAST_FIRST, 3, &[44, key]);
        let eq_key = e.value(OP_I_EQUAL, 2, &[key, cur_key]);
        e.op(OP_SELECTION_MERGE, &[l_inner_mrg, 0]);
        e.op(OP_BRANCH_CONDITIONAL, &[eq_key, l_match, l_inner_mrg]);
        e.op(OP_LABEL, &[l_match]);
        let it0 = e.value(OP_LOAD, 3, &[63]);
        let it1 = e.value(OP_I_ADD, 3, &[it0, cur_key]);
        let it2 = e.value(OP_I_ADD, 3, &[it1, 46]);
        e.op(62, &[63, it2]);
        e.op(62, &[64, 60]); // done = true
        e.op(OP_BRANCH, &[l_inner_mrg]);
        e.op(OP_LABEL, &[l_inner_mrg]);
        e.op(OP_BRANCH, &[l_after_act]);
        e.op(OP_LABEL, &[l_after_act]);
        let done_after = e.value(OP_LOAD, 2, &[64]);
        let still_not_done = e.value(OP_LOGICAL_NOT, 2, &[done_after]);
        e.op(OP_BRANCH_CONDITIONAL, &[still_not_done, l_cont, l_exit]);
        e.op(OP_LABEL, &[l_cont]);
        e.op(OP_BRANCH, &[l_hdr]);
        e.op(OP_LABEL, &[l_exit]);
        let out0 = e.value(OP_LOAD, 3, &[63]);

        // 1: BitwiseOr Reduce
        let out1 = e.value(OP_GROUP_NON_UNIFORM_BITWISE_OR, 3, &[44, GROUP_OP_REDUCE, v]);
        // 2: IAdd Reduce
        let v_lo = e.value(OP_BITWISE_AND, 3, &[v, 51]);
        let out2 = e.value(OP_GROUP_NON_UNIFORM_I_ADD, 3, &[44, GROUP_OP_REDUCE, v_lo]);
        // 3: UMin ^ UMax Reduce
        let rmin = e.value(OP_GROUP_NON_UNIFORM_U_MIN, 3, &[44, GROUP_OP_REDUCE, v]);
        let rmax = e.value(OP_GROUP_NON_UNIFORM_U_MAX, 3, &[44, GROUP_OP_REDUCE, v]);
        let out3 = e.value(OP_BITWISE_XOR, 3, &[rmin, rmax]);
        // 4: Wave32 Ballot (.x only)
        let odd_bit = e.value(OP_BITWISE_AND, 3, &[v, 46]);
        let pred = e.value(OP_I_NOT_EQUAL, 2, &[odd_bit, 6]);
        let bal = e.value(OP_GROUP_NON_UNIFORM_BALLOT, 24, &[44, pred]);
        let out4 = e.value(OP_COMPOSITE_EXTRACT, 3, &[bal, 0]);
        // 5: BallotBitCount(ExclusiveScan) | Elect | Any | All | AllEqual
        let mbcnt = e.value(OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT, 3, &[44, GROUP_OP_EXCLUSIVE_SCAN, bal]);
        let el = e.value(OP_GROUP_NON_UNIFORM_ELECT, 2, &[44]);
        let an = e.value(OP_GROUP_NON_UNIFORM_ANY, 2, &[44, pred]);
        let al = e.value(OP_GROUP_NON_UNIFORM_ALL, 2, &[44, pred]);
        let ae = e.value(OP_GROUP_NON_UNIFORM_ALL_EQUAL, 2, &[44, key]);
        let f_el = e.value(OP_SELECT, 3, &[el, 52, 6]);
        let f_an = e.value(OP_SELECT, 3, &[an, 53, 6]);
        let f_al = e.value(OP_SELECT, 3, &[al, 54, 6]);
        let f_ae = e.value(OP_SELECT, 3, &[ae, 55, 6]);
        let out5a = e.value(OP_BITWISE_OR, 3, &[mbcnt, f_el]);
        let out5b = e.value(OP_BITWISE_OR, 3, &[out5a, f_an]);
        let out5c = e.value(OP_BITWISE_OR, 3, &[out5b, f_al]);
        let out5 = e.value(OP_BITWISE_OR, 3, &[out5c, f_ae]);
        // 6: Shuffle (unmasked reverse lane 31 - tid)
        let rev_lane = e.value(OP_I_SUB, 3, &[50, tid]);
        let out6 = e.value(OP_GROUP_NON_UNIFORM_SHUFFLE, 3, &[44, v, rev_lane]);
        // 7: LDS write & read (tests half-group LDS isolation + LI.z preservation)
        let lds_ptr = e.value(OP_ACCESS_CHAIN, 45, &[43, tid]);
        let lds_val = e.value(OP_BITWISE_XOR, 3, &[v, 22]);
        e.op(62, &[lds_ptr, lds_val]);
        let out7 = e.value(OP_LOAD, 3, &[lds_ptr]);

        // Store all 8 outputs
        for (off_c, val_id) in [
            (6u32, out0),
            (46, out1),
            (47, out2),
            (44, out3),
            (48, out4),
            (56, out5),
            (57, out6),
            (58, out7),
        ] {
            let oidx = e.value(OP_I_ADD, 3, &[base_out, off_c]);
            let optr = e.value(OP_ACCESS_CHAIN, 28, &[31, 6, oidx]);
            e.op(62, &[optr, val_id]);
        }
        e.op(OP_RETURN, &[]);
        e.op(OP_FUNCTION_END, &[]);
        e.words[3] = e.next;

        let single = e.words;
        let packed = rewrite(&single).expect("rewrite synthetic HalfWave+LDS+4x4x2 shader");

        // Validate packed shader with spirv-val if present.
        let spirv_val = Path::new(r"C:\VulkanSDK\1.4.363.0\Bin\spirv-val.exe");
        if spirv_val.is_file() {
            let tmp = std::env::temp_dir().join("oldwolf-pack64-halfwave-gpu.spv");
            let raw: Vec<u8> = packed.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(&tmp, &raw)?;
            let out = std::process::Command::new(spirv_val)
                .args(["--target-env", "vulkan1.3"])
                .arg(&tmp)
                .output()?;
            assert!(
                out.status.success(),
                "spirv-val failed on HalfWave GPU shader:\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
        }

        let gpu = Gpu::open()?;
        let d = &gpu.device;
        let max_groups = 8usize;
        let in_buf = Buffer::new(&gpu, (max_groups * 32 * 4) as u64, Placement::Mapped)?;
        let out_buf = Buffer::new(&gpu, (max_groups * 32 * 8 * 4) as u64, Placement::Mapped)?;
        let ind_buf = Buffer::with_usage(&gpu, 64, Placement::Mapped, vk::BufferUsageFlags::INDIRECT_BUFFER)?;

        // Fill input with distinct patterns per group (group 0: all odd, group 1: all even,
        // group 2: all equal keys, group 3+: pseudo-random) to stress every vote/ballot/loop path!
        {
            let ptr = in_buf.mapping().unwrap().as_ptr().cast::<u32>();
            let mut s = 0x1234_5678_9ABC_DEF0u64;
            for g in 0..max_groups {
                for l in 0..32usize {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    let mut v = (s >> 16) as u32;
                    match g {
                        0 => v |= 1,             // All(odd)=true
                        1 => v &= !1,            // Any(odd)=false
                        2 => v = (v & !3) | 2,   // AllEqual(key)=true
                        _ => {}
                    }
                    unsafe { ptr.add(g * 32 + l).write(v) };
                }
            }
        }

        let stage = vk::ShaderStageFlags::COMPUTE;
        let bindings = [
            vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(stage),
            vk::DescriptorSetLayoutBinding::default().binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(stage),
        ];
        let dsl = unsafe { d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)? };
        let pc = [vk::PushConstantRange::default().stage_flags(stage).size(128)];
        let pl = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[dsl]).push_constant_ranges(&pc), None)? };
        let ps = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 2 }];
        let dp = unsafe { d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&ps), None)? };
        let ds = unsafe { d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(dp).set_layouts(&[dsl]))? }[0];
        let bi0 = [vk::DescriptorBufferInfo::default().buffer(in_buf.handle).offset(0).range((max_groups * 32 * 4) as u64)];
        let bi1 = [vk::DescriptorBufferInfo::default().buffer(out_buf.handle).offset(0).range((max_groups * 32 * 8 * 4) as u64)];
        let ws = [
            vk::WriteDescriptorSet::default().dst_set(ds).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi0),
            vk::WriteDescriptorSet::default().dst_set(ds).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi1),
        ];
        unsafe { d.update_descriptor_sets(&ws, &[]) };

        let mk_p = |words: &[u32]| -> anyhow::Result<(vk::ShaderModule, vk::Pipeline)> {
            let m = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)? };
            let ci = vk::ComputePipelineCreateInfo::default().layout(pl).stage(
                vk::PipelineShaderStageCreateInfo::default().stage(stage).module(m).name(c"main"),
            );
            let p = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None) }
                .map_err(|e| anyhow::anyhow!("{e:?}"))?[0];
            Ok((m, p))
        };
        let (ms, ps_pipe) = mk_p(&single)?;
        let (mp, pp_pipe) = mk_p(&packed)?;

        let cp = unsafe {
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
                    .queue_family_index(gpu.family),
                None,
            )?
        };
        let cmd = unsafe { d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cp).command_buffer_count(1))? }[0];
        let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None)? };

        let total_words = max_groups * 32 * 8;
        let run = |pipe: vk::Pipeline, push: &[u32; 32], gx: u32, indirect: bool| -> anyhow::Result<Vec<u32>> {
            unsafe {
                let p = out_buf.mapping().unwrap().as_ptr().cast::<u32>();
                for i in 0..total_words {
                    p.add(i).write(0xDEAD_BEEF);
                }
                d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
                d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pl, 0, &[ds], &[]);
                let bytes = std::slice::from_raw_parts(push.as_ptr().cast::<u8>(), 128);
                d.cmd_push_constants(cmd, pl, stage, 0, bytes);
                if indirect {
                    d.cmd_dispatch_indirect(cmd, ind_buf.handle, 0);
                } else {
                    d.cmd_dispatch(cmd, gx, 1, 1);
                }
                let mb = [vk::MemoryBarrier2::default()
                    .src_stage_mask(Stage::COMPUTE_SHADER)
                    .src_access_mask(Access::SHADER_STORAGE_WRITE)
                    .dst_stage_mask(Stage::HOST)
                    .dst_access_mask(Access::HOST_READ)];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
                d.end_command_buffer(cmd)?;
                let ci = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&ci)], fence)?;
                d.wait_for_fences(&[fence], true, 15_000_000_000)?;
                d.reset_fences(&[fence])?;
                Ok(std::slice::from_raw_parts(p, total_words).to_vec())
            }
        };

        for &(gx, indirect) in &[(6u32, false), (5, false), (7, true)] {
            let push_s = [0u32; 32];
            let out_s = run(ps_pipe, &push_s, gx, false)?;
            let mut push_p = [0u32; 32];
            if indirect {
                let ptr = ind_buf.mapping().unwrap().as_ptr().cast::<u32>();
                unsafe {
                    ptr.add(0).write(gx.div_ceil(2));
                    ptr.add(1).write(1);
                    ptr.add(2).write(1);
                    ptr.add(3).write(gx);
                }
                let addr = ind_buf.address + 12;
                push_p[PUSH_LO as usize] = addr as u32;
                push_p[PUSH_HI as usize] = ((addr >> 32) as u32) | INDIRECT_HI_TAG;
            } else {
                push_p[PUSH_LO as usize] = gx;
                push_p[PUSH_HI as usize] = 0;
            }
            let out_p = run(pp_pipe, &push_p, gx.div_ceil(2), indirect)?;
            // Active groups must be non-canary; trailing groups must stay 0xDEAD_BEEF.
            let active_words = (gx as usize) * 32 * 8;
            assert!(out_s[..active_words].iter().all(|&w| w != 0xDEAD_BEEF));
            assert!(out_s[active_words..].iter().all(|&w| w == 0xDEAD_BEEF));
            assert_eq!(out_s, out_p, "HalfWave+LDS+4x4x2 mismatch for gx={gx} indirect={indirect}");
            eprintln!("pack64 half-wave gpu PASS | gx={gx} indirect={indirect} words={active_words} mismatches=0");
        }

        unsafe {
            d.device_wait_idle()?;
            d.destroy_fence(fence, None);
            d.destroy_command_pool(cp, None);
            d.destroy_pipeline(ps_pipe, None);
            d.destroy_pipeline(pp_pipe, None);
            d.destroy_shader_module(ms, None);
            d.destroy_shader_module(mp, None);
            d.destroy_descriptor_pool(dp, None);
            d.destroy_pipeline_layout(pl, None);
            d.destroy_descriptor_set_layout(dsl, None);
        }
        Ok(())
    }
}
