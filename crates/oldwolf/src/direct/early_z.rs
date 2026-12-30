//! `OLDWOLF_PS_EARLY_Z` (default 1): run depth/stencil tests before the pixel
//! shader when the console would.
//!
//! Every translated pixel shader that samples a bindless image marks the slot
//! in the residency bitset (`BINDING_USAGE`, `OpAtomicOr`). Vulkan forbids
//! the driver to move depth/stencil tests ahead of a shader that writes
//! storage memory unless the module declares `EarlyFragmentTests`, so every
//! occluded G-buffer fragment ran the whole shader (measured on the RX 580:
//! 512 occluded full-screen triangles of PS 19acd330 = 3723 ms late-Z,
//! 8.3 ms early-Z). The console shader has no such write, so its hardware
//! tests depth first.
//!
//! A module gets `OpExecutionMode EarlyFragmentTests` only when the result
//! is identical to late tests: no `OpKill`/`OpTerminateInvocation`/
//! `OpDemoteToHelperInvocation`, no `FragDepth`/`SampleMask`/`FragStencilRefEXT`
//! output, no image or texel writes, and no store/atomic to buffer memory
//! other than the residency bitset. The pipeline side adds: a depth/stencil
//! attachment exists and alpha-to-coverage is off (it changes coverage after
//! shading). The only visible difference: fully occluded fragments no
//! longer mark residency bits, i.e. the bitset lists what is really drawn.
//!
//! `OLDWOLF_PS_EARLY_Z_KILL=1` (default 0): a module that only fails the rule
//! above through kill/demote also gets the mode when its pipeline writes
//! neither depth nor stencil. A killed fragment then has nothing to undo, so
//! colour is identical; only an occlusion query could count it.
//!
//! `OLDWOLF_PS_DEPTH_BOUND=<file>` (default none): programs whose console form
//! declares SV_DepthLessEqual / SV_DepthGreaterEqual (lines `<16 hex> less|greater`,
//! tools/depth_bound.txt). The translation kept only `DepthReplacing`, so
//! hidden pixels ran the whole shader. With the bound and
//! `EarlyAndLateFragmentTestsAMD` the card drops them first and tests the
//! written depth again; only where the bound can not turn a miss into a hit.
//!
//! `OLDWOLF_PS_EARLY_LATE_KILL=1` (default 0): a module that only fails through
//! kill/demote and whose pipeline does write depth gets
//! `EarlyAndLateFragmentTestsAMD`, as the console tests these: a pixel behind
//! something drops before the shader, the others are tested and written after
//! the kill. The depth is the triangle's in both tests, so the picture is the
//! same. Only where a failed test leaves the stencil alone.
//!
//! `OLDWOLF_PS_EARLY_CONSOLE=0` (default 1): off for the programs of
//! `early_z/console_early.txt`. Their console form asks for the tests before the
//! shader (`[earlydepthstencil]`, DB_SHADER_CONTROL bit 12), also where they
//! write pictures or kill; the translation loses it. Late tests let hidden glass
//! write its depth and front (30 to 90 % of its pixels in five records).
//!
//! `OLDWOLF_PS_EARLY_Z=0`: old path (modules untouched, pipeline keys as before).
pub(crate) mod direct_marks;
pub(crate) mod vertex_usage;
use std::collections::HashMap;
use std::sync::{
    Mutex, OnceLock,
    atomic::{AtomicU64, Ordering::Relaxed},
};

/// Whether the switch is on (default) for this process.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_PS_EARLY_Z").is_none_or(|v| v != "0"))
}

/// `OLDWOLF_PS_EARLY_Z_KILL=1`: extend early tests to killing shaders that
/// write no depth or stencil.
pub(crate) fn kill_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| enabled() && std::env::var("OLDWOLF_PS_EARLY_Z_KILL").is_ok_and(|v| v == "1"))
}

/// `OLDWOLF_PS_EARLY_LATE_KILL=1`: killing shaders are tested before and after.
pub(crate) fn both_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| enabled() && std::env::var("OLDWOLF_PS_EARLY_LATE_KILL").is_ok_and(|v| v == "1"))
}

/// Whether program `ps` runs behind its depth test on the console and its
/// module would not get that by [`apply`]. Read once for each program.
pub(crate) fn console_early(ps: &[u8; 32], words: impl FnOnce() -> Option<Vec<u32>>) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    static LIST: OnceLock<HashMap<[u8; 8], OnceLock<bool>>> = OnceLock::new();
    if !*ON.get_or_init(|| enabled() && std::env::var_os("OLDWOLF_PS_EARLY_CONSOLE").is_none_or(|v| v != "0")) {
        return false;
    }
    let list = LIST.get_or_init(|| {
        include_str!("early_z/console_early.txt")
            .lines()
            .map(|l| (u64::from_str_radix(l.trim(), 16).unwrap().to_be_bytes(), OnceLock::new()))
            .collect()
    });
    let cell = list.get(&ps[..8]);
    cell.is_some_and(|c| *c.get_or_init(|| words().is_some_and(|mut w| analyze(&w) != Verdict::Injected && force(&mut w))))
}

/// The console's order whatever the module does; not where it writes depth or
/// stencil itself, or has an order already.
pub(crate) fn force(words: &mut Vec<u32>) -> bool {
    let (mut i, mut entry, mut at) = (5, None, 0);
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        if wc == 0 || i + wc > words.len() {
            return false;
        }
        match ((words[i] & 0xFFFF) as u16, &words[i + 1..i + wc]) {
            (OP_ENTRY_POINT, [MODEL_FRAGMENT, main, ..]) if entry.is_none() => (entry, at) = (Some(*main), i + wc),
            (OP_ENTRY_POINT, _) => return false,
            (OP_EXECUTION_MODE | OP_EXECUTION_MODE_ID, [_, mode, ..]) => {
                if [MODE_EARLY_FRAGMENT_TESTS, MODE_DEPTH_REPLACING, MODE_STENCIL_REPLACING, MODE_EARLY_AND_LATE].contains(mode) {
                    return false;
                }
                at = i + wc;
            }
            (OP_FUNCTION, _) => break,
            _ => {}
        }
        i += wc;
    }
    let Some(entry) = entry else { return false };
    words.splice(at..at, [(3u32 << 16) | u32::from(OP_EXECUTION_MODE), entry, MODE_EARLY_FRAGMENT_TESTS]);
    true
}

pub(crate) fn key_console(vk_key: [u8; 32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"OWEARLYCONSOLE1");
    h.update(&vk_key);
    *h.finalize().as_bytes()
}

/// A pixel dropped by the first test must leave nothing behind, also where the
/// shader would have killed it.
pub(crate) fn failing_keeps_stencil(faces: [&ash::vk::StencilOpState; 2]) -> bool {
    use ash::vk::StencilOp as Op;
    faces.iter().all(|f| f.write_mask == 0 || (f.fail_op == Op::KEEP && f.depth_fail_op == Op::KEEP))
}

/// `only_kill` of program `ps`, read once.
pub(crate) fn only_kill_of(ps: &[u8; 32], words: impl FnOnce() -> Option<Vec<u32>>) -> bool {
    static MAP: OnceLock<Mutex<HashMap<[u8; 32], bool>>> = OnceLock::new();
    let map = MAP.get_or_init(Default::default);
    if let Some(&known) = map.lock().unwrap_or_else(|e| e.into_inner()).get(ps) {
        return known;
    }
    let Some(words) = words() else { return false };
    let kills = only_kill(&words);
    map.lock().unwrap_or_else(|e| e.into_inner()).insert(*ps, kills);
    kills
}

/// Scope both experiments to the prebuilt world programs. A line names
/// a PS for direct marks or a VS-PS pair for vertex marks, using dump IDs.
/// A listed program still needs a successful dry run on this translation.
/// Shared between recipe builders, never consulted while recording a draw.
pub(crate) fn changes_marks(vs: Option<&[u8; 32]>, ps: &[u8; 32], check: impl FnOnce() -> bool) -> bool {
    type Programs = HashMap<(Option<[u8; 8]>, [u8; 8]), OnceLock<bool>>;
    static PROGRAMS: OnceLock<Programs> = OnceLock::new();
    let programs = PROGRAMS.get_or_init(|| {
        let id = |s| u64::from_str_radix(s, 16).unwrap().to_be_bytes();
        include_str!("early_z/world_marks.txt")
            .lines()
            .map(|line| {
                let pair = match line.split_once('-') {
                    Some((v, p)) => (Some(id(v)), id(p)),
                    None => (None, id(line)),
                };
                (pair, OnceLock::new())
            })
            .collect()
    });
    let prefix = |h: &[u8; 32]| <[u8; 8]>::try_from(&h[..8]).unwrap();
    programs.get(&(vs.map(prefix), prefix(ps))).is_some_and(|cell| *cell.get_or_init(check))
}

#[cfg(test)]
#[test]
fn unlisted_marks_do_not_load_modules() {
    assert!(!changes_marks(None, &[0; 32], || panic!("unlisted pixel")));
    assert!(!changes_marks(Some(&[0; 32]), &[0; 32], || panic!("unlisted pair")));
}

#[cfg(test)]
fn check_listed(vs: Option<&str>, ps: &str, check: impl FnOnce() -> bool) {
    let hash = |s: &str| {
        let mut h = [0; 32];
        h[..8].copy_from_slice(&u64::from_str_radix(s, 16).unwrap().to_be_bytes());
        h
    };
    let v = vs.map(hash);
    let p = hash(ps);
    assert!(changes_marks(v.as_ref(), &p, check), "missing {vs:?} {ps}");
    assert!(changes_marks(v.as_ref(), &p, || panic!("second dry run")));
}

/// Scope v2 vertex-mark hoisting (expanded kill Early-Z, opaque full hoist,
/// and partial uniform hoist with dead-shell removal) to recorded world pairs.
pub(crate) fn changes_marks_v2(vs: &[u8; 32], ps: &[u8; 32], check: impl FnOnce() -> bool) -> bool {
    type Pairs = HashMap<([u8; 8], [u8; 8]), OnceLock<bool>>;
    static PAIRS: OnceLock<Pairs> = OnceLock::new();
    let pairs = PAIRS.get_or_init(|| {
        let id = |s| u64::from_str_radix(s, 16).unwrap().to_be_bytes();
        include_str!("early_z/world_marks_v2.txt")
            .lines()
            .filter_map(|line| {
                let (v, p) = line.trim().split_once('-')?;
                Some(((id(v), id(p)), OnceLock::new()))
            })
            .collect()
    });
    let prefix = |h: &[u8; 32]| <[u8; 8]>::try_from(&h[..8]).unwrap();
    pairs.get(&(prefix(vs), prefix(ps))).is_some_and(|cell| *cell.get_or_init(check))
}

/// Let the driver choose early rejection, retaining normal kill semantics.
pub(crate) fn vertex_usage_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| enabled() && std::env::var("OLDWOLF_PS_VERTEX_USAGE").is_ok_and(|v| v == "1"))
}

/// Expanded vertex-mark hoisting (`OLDWOLF_PS_VERTEX_USAGE_V2=1`, default off):
/// hoists draw-uniform `S1B0` marks even past PS branches, supports vector table
/// extracts and VS usage-buffer injection, deduplicates marks in VS, removes
/// dead PS probe shells, and handles both full-hoist and partial-hoist world pairs.
pub(crate) fn vertex_usage_v2_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| enabled() && std::env::var("OLDWOLF_PS_VERTEX_USAGE_V2").is_ok_and(|v| v == "1"))
}

pub(crate) fn key_vertex_usage(vk_key: [u8; 32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"OWVERTEXUSAGE1");
    h.update(&vk_key);
    *h.finalize().as_bytes()
}

pub(crate) fn key_vertex_usage_v2(vk_key: [u8; 32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"OWVERTEXUSAGE2");
    h.update(&vk_key);
    *h.finalize().as_bytes()
}

/// Pipeline key of a killing shader that is tested before and after.
pub(crate) fn key_both(vk_key: [u8; 32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"OWEARLYZAL1");
    h.update(&vk_key);
    *h.finalize().as_bytes()
}

/// Adds the early and late tests to a module whose only fault is kill/demote.
pub(crate) fn apply_both(words: &mut Vec<u32>) -> bool {
    if !only_kill(words) {
        return false;
    }
    let Ok((at, entry)) = classify(words, true) else { return false };
    words.splice(at..at, [(3u32 << 16) | u32::from(OP_EXECUTION_MODE), entry, MODE_EARLY_AND_LATE]);
    add_both_extension(words);
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Relaxed) + 1;
    if n.is_power_of_two() {
        eprintln!("oldwolf ps early and late kill | pipelines={n}");
    }
    true
}

/// Pipeline key of a killing shader that runs early tests.
pub(crate) fn key_kill(vk_key: [u8; 32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"OWEARLYZK1");
    h.update(&vk_key);
    *h.finalize().as_bytes()
}

/// The side a program's written depth can lie on, from `OLDWOLF_PS_DEPTH_BOUND`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Bound {
    Less,
    Greater,
}

fn parse_bounds(text: &str) -> HashMap<[u8; 8], Bound> {
    text.lines()
        .filter_map(|l| {
            let (key, side) = l.trim().split_once(' ')?;
            let key = (key.len() == 16).then(|| u64::from_str_radix(key, 16).ok())??.to_be_bytes();
            match side.trim() {
                "less" => Some((key, Bound::Less)),
                "greater" => Some((key, Bound::Greater)),
                _ => None,
            }
        })
        .collect()
}

/// Whether the switch names a file (the device then needs the AMD extension).
pub(crate) fn bounds_wanted() -> bool {
    !bounds().is_empty()
}

fn bounds() -> &'static HashMap<[u8; 8], Bound> {
    static MAP: OnceLock<HashMap<[u8; 8], Bound>> = OnceLock::new();
    MAP.get_or_init(|| {
        if crate::programs::enabled() {
            return crate::programs::table().iter().filter_map(|(key, p)| {
                let side = if p.has("less") { Bound::Less } else if p.has("greater") { Bound::Greater } else { return None };
                Some((key.to_be_bytes(), side))
            }).collect();
        }
        let Some(path) = std::env::var_os("OLDWOLF_PS_DEPTH_BOUND").filter(|p| !p.is_empty()) else {
            return HashMap::new();
        };
        let map = std::fs::read_to_string(&path).map(|t| parse_bounds(&t)).unwrap_or_default();
        eprintln!("oldwolf ps depth bound | listed={}", map.len());
        map
    })
}

/// The bound of program `ps` if early rejection is exact under `compare`: a
/// pixel that fails with the triangle's depth also fails with the written one.
pub(crate) fn bound(ps: &[u8; 32], compare: ash::vk::CompareOp) -> Option<Bound> {
    let side = *bounds().get(&ps[..8])?;
    fits(side, compare).then_some(side)
}

fn fits(side: Bound, compare: ash::vk::CompareOp) -> bool {
    use ash::vk::CompareOp as Op;
    match side {
        Bound::Less => matches!(compare, Op::GREATER | Op::GREATER_OR_EQUAL),
        Bound::Greater => matches!(compare, Op::LESS | Op::LESS_OR_EQUAL),
    }
}

/// Pipeline key of a program with a depth bound.
pub(crate) fn key_bound(vk_key: [u8; 32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"OWEARLYZB1");
    h.update(&vk_key);
    *h.finalize().as_bytes()
}

/// Adds the bound and the early and late tests. The module must write depth and
/// have no other effect than the residency bits; otherwise it stays as it is.
pub(crate) fn apply_bound(words: &mut Vec<u32>, side: Bound) -> bool {
    let Ok((at, entry)) = scan(words, true, true) else { return false };
    let mode = |m: u32| [(3u32 << 16) | u32::from(OP_EXECUTION_MODE), entry, m];
    let side = if side == Bound::Less { MODE_DEPTH_LESS } else { MODE_DEPTH_GREATER };
    words.splice(at..at, [mode(side), mode(MODE_EARLY_AND_LATE)].concat());
    add_both_extension(words);
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Relaxed) + 1;
    if n.is_power_of_two() {
        eprintln!("oldwolf ps depth bound | pipelines={n}");
    }
    true
}

fn add_both_extension(words: &mut Vec<u32>) {
    // OpExtension stands before the memory model.
    let mut i = 5;
    while i < words.len() && words[i] & 0xFFFF != 14 {
        i += ((words[i] >> 16) as usize).max(1);
    }
    let mut name = b"SPV_AMD_shader_early_and_late_fragment_tests\0".to_vec();
    name.resize(name.len().next_multiple_of(4), 0);
    let mut ext = vec![((name.len() as u32 / 4 + 1) << 16) | 10];
    ext.extend(name.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())));
    // Extensions come before imports (11): behind the last capability (17).
    let mut j = 5;
    while j < i && words[j] & 0xFFFF == 17 {
        j += ((words[j] >> 16) as usize).max(1);
    }
    words.splice(j..j, ext);
}

/// Whether kill/demote is the only thing that keeps `words` on late tests.
pub(crate) fn only_kill(words: &[u32]) -> bool {
    matches!(classify(words, false), Err(Verdict::Kill | Verdict::Demote)) && classify(words, true).is_ok()
}

/// Pipeline key of an early-Z candidate: differs from the late-Z key so the
/// driver/precompile caches never mix the two modules.
pub(crate) fn key(vk_key: [u8; 32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"OWEARLYZ1");
    h.update(&vk_key);
    *h.finalize().as_bytes()
}

/// What `analyze` found in a fragment module.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Verdict {
    /// Safe: `EarlyFragmentTests` added.
    Injected,
    /// Kills, but the pipeline writes no depth or stencil: added.
    InjectedKill,
    /// The module already declares `EarlyFragmentTests`.
    Already,
    Kill,
    Demote,
    FragDepth,
    SampleMask,
    StencilExport,
    /// Image/texel write or store/atomic to buffer memory (a guest UAV).
    GuestWrite,
    /// Pixel interlock or another mode that orders shading.
    Ordered,
    NotFragment,
    Malformed,
}

impl Verdict {
    pub(crate) fn code(self) -> u8 {
        match self {
            Self::Injected => 1,
            Self::InjectedKill => 13,
            Self::Already => 2,
            Self::Kill => 3,
            Self::Demote => 4,
            Self::FragDepth => 5,
            Self::SampleMask => 6,
            Self::StencilExport => 7,
            Self::GuestWrite => 8,
            Self::Ordered => 9,
            Self::NotFragment => 10,
            Self::Malformed => 11,
        }
    }

    pub(crate) fn name_from_code(code: u8) -> &'static str {
        match code {
            0 => "late",
            1 => "on",
            2 => "already",
            3 => "off-kill",
            4 => "off-demote",
            5 => "off-fragdepth",
            6 => "off-samplemask",
            7 => "off-stencil-export",
            8 => "off-guest-write",
            9 => "off-ordered",
            10 => "off-not-fragment",
            11 => "off-malformed",
            12 => "switch-off",
            13 => "on-kill",
            _ => "late",
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Injected => "on",
            Self::InjectedKill => "on-kill",
            Self::Already => "already",
            Self::Kill => "off-kill",
            Self::Demote => "off-demote",
            Self::FragDepth => "off-fragdepth",
            Self::SampleMask => "off-samplemask",
            Self::StencilExport => "off-stencil-export",
            Self::GuestWrite => "off-guest-write",
            Self::Ordered => "off-ordered",
            Self::NotFragment => "off-not-fragment",
            Self::Malformed => "off-malformed",
        }
    }
    const ALL: [Self; 12] = [
        Self::Injected,
        Self::InjectedKill,
        Self::Already,
        Self::Kill,
        Self::Demote,
        Self::FragDepth,
        Self::SampleMask,
        Self::StencilExport,
        Self::GuestWrite,
        Self::Ordered,
        Self::NotFragment,
        Self::Malformed,
    ];
}

const OP_FUNCTION_PARAMETER: u16 = 55;
const OP_VARIABLE: u16 = 59;
const OP_IMAGE_TEXEL_POINTER: u16 = 60;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u16 = 66;
const OP_PTR_ACCESS_CHAIN: u16 = 67;
const OP_IN_BOUNDS_PTR_ACCESS_CHAIN: u16 = 70;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_EXECUTION_MODE_ID: u16 = 331;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FORWARD_POINTER: u16 = 39;
const OP_DECORATE: u16 = 71;
const OP_COPY_OBJECT: u16 = 83;
const OP_IMAGE_WRITE: u16 = 99;
const OP_CONVERT_U_TO_PTR: u16 = 120;
const OP_BITCAST: u16 = 124;
const OP_SELECT: u16 = 169;
const OP_PHI: u16 = 245;
const OP_KILL: u16 = 252;
const OP_TERMINATE_INVOCATION: u16 = 4416;
const OP_DEMOTE: u16 = 5380;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_CALL: u16 = 57;
const OP_UNDEF: u16 = 1;

const MODEL_FRAGMENT: u32 = 4;
const MODE_EARLY_FRAGMENT_TESTS: u32 = 9;
const MODE_DEPTH_REPLACING: u32 = 12;
const MODE_DEPTH_GREATER: u32 = 14;
const MODE_DEPTH_LESS: u32 = 15;
const MODE_EARLY_AND_LATE: u32 = 5017;
// PixelInterlock*/SampleInterlock*/ShadingRateInterlock* (5366..=5371).
const MODE_INTERLOCK: std::ops::RangeInclusive<u32> = 5366..=5371;
// StencilRefReplacingEXT.
const MODE_STENCIL_REPLACING: u32 = 5027;

const DEC_BUILT_IN: u32 = 11;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const BUILTIN_SAMPLE_MASK: u32 = 20;
const BUILTIN_FRAG_DEPTH: u32 = 22;
const BUILTIN_FRAG_STENCIL_REF: u32 = 5014;

const SC_UNIFORM: u32 = 2;
const SC_OUTPUT: u32 = 3;
const SC_CROSS_WORKGROUP: u32 = 5;
const SC_GENERIC: u32 = 8;
const SC_IMAGE: u32 = 11;
const SC_STORAGE_BUFFER: u32 = 12;
const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

fn is_memory(class: u32) -> bool {
    matches!(
        class,
        SC_UNIFORM | SC_CROSS_WORKGROUP | SC_GENERIC | SC_IMAGE | SC_STORAGE_BUFFER | SC_PHYSICAL_STORAGE_BUFFER
    )
}

/// Classifies a fragment module. `Ok(at)` = safe, insert the mode at word `at`
/// (after the entry point/execution mode section) for entry `entry`.
fn classify(words: &[u32], allow_kill: bool) -> Result<(usize, u32), Verdict> {
    scan(words, allow_kill, false)
}

fn scan(words: &[u32], allow_kill: bool, allow_depth: bool) -> Result<(usize, u32), Verdict> {
    use crate::spirv::lower::BINDING_USAGE;
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return Err(Verdict::Malformed);
    }
    let bound = words[3] as usize;
    if bound == 0 || bound > words.len() {
        return Err(Verdict::Malformed);
    }
    // id -> pointer storage class (u32::MAX = not a pointer).
    let mut ptr_type_class = vec![u32::MAX; bound];
    let mut value_class = vec![u32::MAX; bound];
    // id -> root variable of a pointer value (0 = unknown).
    let mut root = vec![0u32; bound];
    let mut builtin = vec![u32::MAX; bound];
    let mut binding = vec![u32::MAX; bound];
    let mut set = vec![u32::MAX; bound];
    let mut usage_var = 0u32;
    let mut entry = None;
    let mut insert_at = None;
    let mut writes: Vec<u32> = Vec::new();
    let mut i = 5;
    let get = |v: &Vec<u32>, id: u32| v.get(id as usize).copied().unwrap_or(u32::MAX);
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            return Err(Verdict::Malformed);
        }
        let o = &words[i + 1..i + wc];
        match op {
            OP_ENTRY_POINT => {
                if o.len() < 2 || o[0] != MODEL_FRAGMENT || entry.is_some() {
                    return Err(Verdict::NotFragment);
                }
                entry = Some(o[1]);
                insert_at = Some(i + wc);
            }
            OP_EXECUTION_MODE | OP_EXECUTION_MODE_ID => {
                insert_at = Some(i + wc);
                if o.len() >= 2 && Some(o[0]) == entry {
                    match o[1] {
                        MODE_EARLY_FRAGMENT_TESTS => return Err(Verdict::Already),
                        MODE_DEPTH_REPLACING if !allow_depth => return Err(Verdict::FragDepth),
                        MODE_STENCIL_REPLACING => return Err(Verdict::StencilExport),
                        m if MODE_INTERLOCK.contains(&m) => return Err(Verdict::Ordered),
                        _ => {}
                    }
                }
            }
            OP_DECORATE if o.len() >= 3 => {
                let slot = o[0] as usize;
                if slot < bound {
                    match o[1] {
                        DEC_BUILT_IN => builtin[slot] = o[2],
                        DEC_BINDING => binding[slot] = o[2],
                        DEC_DESCRIPTOR_SET => set[slot] = o[2],
                        _ => {}
                    }
                }
            }
            OP_TYPE_POINTER if o.len() >= 2 => {
                if let Some(s) = ptr_type_class.get_mut(o[0] as usize) {
                    *s = o[1];
                }
            }
            OP_TYPE_FORWARD_POINTER if o.len() >= 2 => {
                if let Some(s) = ptr_type_class.get_mut(o[0] as usize) {
                    *s = o[1];
                }
            }
            OP_KILL | OP_TERMINATE_INVOCATION if !allow_kill => return Err(Verdict::Kill),
            OP_DEMOTE if !allow_kill => return Err(Verdict::Demote),
            OP_IMAGE_WRITE | OP_IMAGE_TEXEL_POINTER => return Err(Verdict::GuestWrite),
            _ => {}
        }
        // Pointer values: class from the result type, root through chains.
        let derives = matches!(
            op,
            OP_VARIABLE
                | OP_ACCESS_CHAIN
                | OP_IN_BOUNDS_ACCESS_CHAIN
                | OP_PTR_ACCESS_CHAIN
                | OP_IN_BOUNDS_PTR_ACCESS_CHAIN
                | OP_COPY_OBJECT
                | OP_CONVERT_U_TO_PTR
                | OP_BITCAST
                | OP_SELECT
                | OP_PHI
                | OP_FUNCTION_PARAMETER
                | OP_FUNCTION_CALL
                | OP_UNDEF
        );
        if derives && o.len() >= 2 {
            let (ty, id) = (o[0], o[1]);
            let class = get(&ptr_type_class, ty);
            if class != u32::MAX && (id as usize) < bound {
                value_class[id as usize] = class;
                root[id as usize] = match op {
                    OP_VARIABLE => id,
                    OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN | OP_PTR_ACCESS_CHAIN
                    | OP_IN_BOUNDS_PTR_ACCESS_CHAIN | OP_COPY_OBJECT
                        if o.len() >= 3 =>
                    {
                        root.get(o[2] as usize).copied().unwrap_or(0)
                    }
                    _ => 0,
                };
                if op == OP_VARIABLE {
                    let b = get(&builtin, id);
                    if o.len() >= 3 && o[2] == SC_OUTPUT {
                        match b {
                            BUILTIN_FRAG_DEPTH if !allow_depth => return Err(Verdict::FragDepth),
                            BUILTIN_SAMPLE_MASK => return Err(Verdict::SampleMask),
                            BUILTIN_FRAG_STENCIL_REF => return Err(Verdict::StencilExport),
                            _ => {}
                        }
                    }
                    if o.len() >= 3
                        && o[2] == SC_STORAGE_BUFFER
                        && get(&binding, id) == BINDING_USAGE
                        && get(&set, id) == 0
                    {
                        usage_var = id;
                    }
                }
            }
        }
        // Memory writes: the pointer operand.
        let target = match op {
            OP_STORE | 63 | 64 | 228 | 319 => o.first().copied(),
            229..=242 | 318 | 5614 | 5615 | 6035 => o.get(2).copied(),
            _ => None,
        };
        if let Some(p) = target {
            writes.push(p);
        }
        i += wc;
    }
    let (Some(entry), Some(at)) = (entry, insert_at) else { return Err(Verdict::NotFragment) };
    for p in writes {
        let class = get(&value_class, p);
        if class == u32::MAX {
            // A pointer we could not follow: assume guest memory.
            return Err(Verdict::GuestWrite);
        }
        if is_memory(class) && (usage_var == 0 || get(&root, p) != usage_var) {
            return Err(Verdict::GuestWrite);
        }
    }
    Ok((at, entry))
}

/// Classifies without changing the module.
pub(crate) fn analyze(words: &[u32]) -> Verdict {
    match classify(words, false) {
        Ok(_) => Verdict::Injected,
        Err(v) => v,
    }
}

/// Adds `EarlyFragmentTests` when `analyze` allows it.
pub(crate) fn apply(words: &mut Vec<u32>, allow_kill: bool) -> Verdict {
    let kills = allow_kill && only_kill(words);
    match classify(words, kills) {
        Ok((at, entry)) => {
            words.splice(at..at, [(3u32 << 16) | u32::from(OP_EXECUTION_MODE), entry, MODE_EARLY_FRAGMENT_TESTS]);
            if kills { Verdict::InjectedKill } else { Verdict::Injected }
        }
        Err(v) => v,
    }
}

static COUNTS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
static PSO_A2C: AtomicU64 = AtomicU64::new(0);

fn verdicts() -> &'static Mutex<HashMap<[u8; 32], Verdict>> {
    static MAP: OnceLock<Mutex<HashMap<[u8; 32], Verdict>>> = OnceLock::new();
    MAP.get_or_init(Default::default)
}

/// A pipeline that has a PS and a depth attachment but keeps late tests
/// because alpha-to-coverage is on.
pub(crate) fn note_alpha_to_coverage() {
    PSO_A2C.fetch_add(1, Relaxed);
}

/// Pipeline creation: apply to the PS of pipeline `vk_key` and log totals.
pub(crate) fn apply_for_pipeline(words: &mut Vec<u32>, vk_key: [u8; 32], allow_kill: bool) -> Verdict {
    let v = apply(words, allow_kill);
    verdicts().lock().unwrap_or_else(|e| e.into_inner()).insert(vk_key, v);
    let idx = Verdict::ALL.iter().position(|x| *x == v).unwrap_or(0);
    let n = COUNTS[idx].fetch_add(1, Relaxed) + 1;
    let total: u64 = COUNTS.iter().map(|c| c.load(Relaxed)).sum();
    if n == 1 || total.is_power_of_two() {
        let parts: Vec<String> = Verdict::ALL
            .iter()
            .zip(COUNTS.iter())
            .filter(|(_, c)| c.load(Relaxed) != 0)
            .map(|(v, c)| format!("{}={}", v.name(), c.load(Relaxed)))
            .collect();
        eprintln!(
            "oldwolf ps early-z | pipelines={total} {} late_a2c_psos={}",
            parts.join(" "),
            PSO_A2C.load(Relaxed)
        );
    }
    v
}

/// Draw-marker text for pipeline `vk_key`: `ez=on|off-*|late`.
pub(crate) fn describe(vk_key: &[u8; 32]) -> &'static str {
    if !enabled() {
        return "switch-off";
    }
    verdicts()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(vk_key)
        .map_or("late", |v| v.name())
}

pub(crate) fn describe_code(vk_key: &[u8; 32]) -> u8 {
    if !enabled() {
        return 12;
    }
    verdicts()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(vk_key)
        .map_or(0, |v| v.code())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spirv::words::{Module, Type, op};

    /// Minimal fragment module: optional usage-bitset atomic, optional
    /// physical store, optional kill.
    fn frag(usage_atomic: bool, physical_store: bool, kill: bool, frag_depth: bool) -> Vec<u32> {
        let mut m = Module::new();
        m.capability(1); // Shader
        m.capability(5347); // PhysicalStorageBufferAddresses
        m.capability(11); // Int64
        let void = m.ty(Type::Void);
        let u32t = m.u32();
        let f32t = m.f32();
        let fn_ty = m.ty(Type::Function(void));
        let rt = m.declare(op::TYPE_RUNTIME_ARRAY, &[u32t]);
        m.decorate(rt, &[6, 4]);
        let st = m.declare(op::TYPE_STRUCT, &[rt]);
        m.decorate(st, &[2]);
        m.member_decorate(st, 0, &[35, 0]);
        let p_sb = m.ty(Type::Pointer(SC_STORAGE_BUFFER, st));
        let usage = m.variable(p_sb, SC_STORAGE_BUFFER);
        m.decorate(usage, &[DEC_DESCRIPTOR_SET, 0]);
        m.decorate(usage, &[DEC_BINDING, crate::spirv::lower::BINDING_USAGE]);
        let p_elem = m.ty(Type::Pointer(SC_STORAGE_BUFFER, u32t));
        let p_phys = m.ty(Type::Pointer(SC_PHYSICAL_STORAGE_BUFFER, u32t));
        let p_out = m.ty(Type::Pointer(SC_OUTPUT, f32t));
        let out = m.variable(p_out, SC_OUTPUT);
        if frag_depth {
            m.decorate(out, &[DEC_BUILT_IN, BUILTIN_FRAG_DEPTH]);
        } else {
            m.decorate(out, &[30, 0]);
        }
        let func = m.id();
        let lbl = m.id();
        m.emit(op::FUNCTION, &[void, func, 0, fn_ty]);
        m.label(lbl);
        let k0 = m.const_u32(0);
        let k1 = m.const_u32(1);
        if usage_atomic {
            let p = m.value(op::ACCESS_CHAIN, p_elem, &[usage, k0, k0]);
            let _ = m.value(op::ATOMIC_OR, u32t, &[p, k1, k0, k1]);
        }
        if physical_store {
            let u64t = m.u64();
            let a = m.constant(u64t, 0x1000);
            let p = m.value(op::CONVERT_U_TO_PTR, p_phys, &[a]);
            m.emit(op::STORE, &[p, k1, 2, 4]);
        }
        let one = m.const_f32(1.0);
        m.emit(op::STORE, &[out, one]);
        if kill {
            m.emit(OP_KILL, &[]);
        } else {
            m.emit(op::RETURN, &[]);
        }
        m.emit(op::FUNCTION_END, &[]);
        m.entry_point(MODEL_FRAGMENT, func, "main", &[out, usage]);
        m.execution_mode(func, &[7]); // OriginUpperLeft
        m.finish(5348, 1) // PhysicalStorageBuffer64, GLSL450
    }

    fn modes(words: &[u32]) -> Vec<u32> {
        let mut out = Vec::new();
        let mut i = 5;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            if words[i] & 0xFFFF == u32::from(OP_EXECUTION_MODE) {
                out.push(words[i + 2]);
            }
            i += wc.max(1);
        }
        out
    }

    #[test]
    fn a_killing_module_is_tested_before_and_after() {
        let mut w = frag(true, false, true, false);
        assert!(apply_both(&mut w));
        let m = modes(&w);
        assert!(m.contains(&MODE_EARLY_AND_LATE) && !m.contains(&MODE_EARLY_FRAGMENT_TESTS));
        for mut other in [frag(true, false, false, false), frag(true, true, true, false), frag(true, false, true, true)] {
            let before = other.clone();
            assert!(!apply_both(&mut other));
            assert_eq!(before, other);
        }
        use ash::vk::{StencilOp as Op, StencilOpState};
        let keep = StencilOpState::default().pass_op(Op::REPLACE).write_mask(0xff);
        let counts = keep.depth_fail_op(Op::INCREMENT_AND_WRAP);
        assert!(failing_keeps_stencil([&keep, &keep]));
        assert!(!failing_keeps_stencil([&keep, &counts]));
        assert!(failing_keeps_stencil([&keep, &counts.write_mask(0)]));
    }

    #[test]
    fn classifies_fragment_modules() {
        let mut w = frag(true, false, false, false);
        assert_eq!(apply(&mut w, false), Verdict::Injected);
        assert!(modes(&w).contains(&MODE_EARLY_FRAGMENT_TESTS));
        assert_eq!(apply(&mut w, false), Verdict::Already);
        assert_eq!(analyze(&frag(false, false, false, false)), Verdict::Injected);
        assert_eq!(analyze(&frag(true, true, false, false)), Verdict::GuestWrite);
        assert_eq!(analyze(&frag(true, false, true, false)), Verdict::Kill);
        assert_eq!(analyze(&frag(true, false, false, true)), Verdict::FragDepth);
        // Kill passes only when asked for, and never hides another reason.
        let mut k = frag(true, false, true, false);
        assert!(only_kill(&k));
        assert_eq!(apply(&mut k, false), Verdict::Kill);
        assert_eq!(apply(&mut k, true), Verdict::InjectedKill);
        assert!(modes(&k).contains(&MODE_EARLY_FRAGMENT_TESTS));
        assert!(!only_kill(&frag(true, false, false, false)));
        assert_eq!(apply(&mut frag(true, true, true, false), true), Verdict::Kill);
        assert_ne!(apply(&mut frag(true, false, true, true), true), Verdict::InjectedKill);
    }

    /// The measured G-buffer PS (19acd330, 2af15279, 4b3d2c8f) get early-Z.
    #[test]
    #[ignore]
    fn real_gbuffer_ps_get_early_z() {
        let base = r"C:\dumps";
        for rel in [
            r"19ac\19acd330dacc8f325d8385f839ef8697\m0.spv",
            r"2af1\pipe1-25ce9a399c729fbc\m0.spv",
            r"19ac\4b3d2c8f7a15e7a116d03cd21483ad8d\m0.spv",
        ] {
            let Ok(bytes) = std::fs::read(std::path::Path::new(base).join(rel)) else { continue };
            let mut w: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let v = apply(&mut w, false);
            eprintln!("early-z {rel}: {}", v.name());
            assert_eq!(v, Verdict::Injected, "{rel}");
        }
    }

    #[test]
    fn depth_bounds_fit_only_the_safe_side() {
        use ash::vk::CompareOp as Op;
        let m = parse_bounds("59b1ba494f18c894 less\nea8689d4263d085e greater\nshort less\n4a399c417a239bc8 x\n");
        assert_eq!(m.len(), 2);
        assert_eq!(m[&[0x59, 0xb1, 0xba, 0x49, 0x4f, 0x18, 0xc8, 0x94]], Bound::Less);
        assert!(fits(Bound::Less, Op::GREATER_OR_EQUAL) && fits(Bound::Greater, Op::LESS));
        assert!(!fits(Bound::Less, Op::LESS) && !fits(Bound::Greater, Op::GREATER));
        assert!(!fits(Bound::Less, Op::EQUAL) && !fits(Bound::Less, Op::ALWAYS));
    }

    #[test]
    fn depth_bound_leaves_guest_writes_alone() {
        let mut w = frag(true, true, false, true);
        let old = w.clone();
        assert!(!apply_bound(&mut w, Bound::Less));
        assert_eq!(w, old);
    }

    #[test]
    fn console_early_tests_come_before_writes_and_kills() {
        for (write, kill) in [(true, false), (false, true), (true, true)] {
            let mut w = frag(true, write, kill, false);
            assert!(force(&mut w) && modes(&w).contains(&MODE_EARLY_FRAGMENT_TESTS));
            assert!(!force(&mut w), "once");
        }
        let listed = include_str!("early_z/console_early.txt").lines().next().unwrap();
        let mut ps = [0u8; 32];
        ps[..8].copy_from_slice(&u64::from_str_radix(listed, 16).unwrap().to_be_bytes());
        assert!(!console_early(&[0; 32], || panic!("not listed")));
        assert!(console_early(&ps, || Some(frag(true, true, true, false))));
        assert!(console_early(&ps, || panic!("read once")));
    }

    /// `spirv-val` on an injected module (skips when the SDK is absent).
    #[test]
    fn injected_module_validates() {
        let Some(val) = ["spirv-val", r"C:\VulkanSDK\1.4.363.0\Bin\spirv-val.exe"]
            .into_iter()
            .find(|p| std::process::Command::new(p).arg("--version").output().is_ok())
        else {
            return;
        };
        let mut w = frag(true, false, false, false);
        assert_eq!(apply(&mut w, false), Verdict::Injected);
        let path = std::env::temp_dir().join(format!("ow-earlyz-{}.spv", std::process::id()));
        std::fs::write(&path, w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let out = std::process::Command::new(val).args(["--target-env", "vulkan1.3"]).arg(&path).output().unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    }
}
