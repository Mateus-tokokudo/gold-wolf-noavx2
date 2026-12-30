//! Console programs as one Vulkan lane runs them.
//!
//! Each register dword is a 32-bit SSA value (floats are bitcasts of it),
//! SCC a bool, a lane mask the lane's own bool (`structure`). Phis live in
//! function variables, stored at the end of each predecessor and loaded at
//! the start of their block, so `cfg` can add blocks freely.
//!
//! Binding ABI (set 0): the console's user-data dwords arrive as push
//! constants, by user-data index. The host writes a descriptor table as the
//! global slot of its first descriptor, a root buffer as its 64-bit device
//! address, root constants as they are. Slot `n`'s buffer record is dwords
//! `8n..8n+8` of binding 0 (device address low, high, size in bytes); its
//! image views are element `n` of binding 1 (sampled) or 2 (storage); its
//! sampler element `n` of binding 3. Constant samplers take the slots the
//! host's resolver gives them.

use std::collections::{HashMap, HashSet};

use victory_shader::gfx10::{Fields, NULL, Operand};
use victory_shader::io::{Input, Io};
use victory_shader::ir::{EXEC, Inst, M0, PARKED, Program, Reg, VCC, Value};
use victory_shader::native::{HwStage, NativeProgram, ResourceType, RootType, StageIo};
use victory_shader::resource::{Address, Resources, Role, Site, Source};
use victory_shader::structure::{Atom, Bool, LaneExit, Structured};

use super::{cfg::{self, Graph, Kind, Merge}, mesh::vertex as mesh_vertex};
use super::words::{Id, Module, Type, glsl, op};

mod buffer;
mod bvh;
mod ds;
mod flags;
mod inst;
pub(crate) mod mesh;
mod stage;
mod valu;

pub type Why = &'static str;

pub const BINDING_RECORDS: u32 = 0;
pub const BINDING_SAMPLED: u32 = 1;
pub const BINDING_STORAGE: u32 = 2;
pub const BINDING_SAMPLERS: u32 = 3;
pub const BINDING_TEXEL_SAMPLED: u32 = 4;
pub const BINDING_TEXEL_STORAGE: u32 = 5;
pub const BINDING_USAGE: u32 = 6;

/// One push-constant dword: user-data `index`, filled from dword `dword` of
/// root parameter `slot` (`root` says how the host translates it).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PushWord {
    pub index: u32,
    pub slot: u8,
    pub root: RootType,
    pub dword: u32,
    /// A table range's offset in its table, in dwords (8 per view
    /// descriptor, 4 per sampler).
    pub offset: u32,
}

pub struct Compiled {
    pub words: Vec<u32>,
    pub stage: HwStage,
    pub threads: [u32; 3],
    pub push: Vec<PushWord>,
    /// Push-constant size in dwords (highest user-data index read + 1).
    pub push_dwords: u32,
    /// Constant samplers, by the slot the resolver gave them.
    pub samplers: Vec<(u32, [u32; 4])>,
    /// Table reads at a constant index: (user-data index, descriptor
    /// index past the pushed slot). The host prepares these images.
    pub table_uses: Vec<(u32, u32)>,
    /// Whether some table read has a computed index.
    pub dynamic_tables: bool,
    /// Push-constant dword of user-data dword 0 (pixel programs share the
    /// range after the vertex program's).
    pub push_base: u32,
    /// Vertex and pixel programs: located interface variables (id, input?,
    /// signature row), for the host to move by semantic.
    pub io_vars: Vec<(u32, bool, u32)>,
    /// Vertex programs: the attribute rows read.
    pub attributes: Vec<u8>,
    /// Pixel programs: render targets written (bit n), depth.
    pub colors: u8,
    pub writes_depth: bool,
    /// Lowered mesh vertex programs: topology buffer and group-selection rules.
    pub mesh: Option<mesh_vertex::MeshMeta>,
    pub mesh_replay: Option<mesh::Replay>,
}

/// Push dwords a pixel program's user data starts at (16 for the vertex
/// program before it, 128 bytes in all).
pub const PIXEL_PUSH_BASE: u32 = 16;

#[derive(Clone, Copy, Debug)]
enum Val {
    U32(Id),
    Bool(Id),
    Missing(Why),
}

// Storage classes, decorations, capabilities and built-ins used.
const UNIFORM_CONSTANT: u32 = 0;
const INPUT: u32 = 1;
const PRIVATE: u32 = 6;
const FUNCTION: u32 = 7;
const PUSH_CONSTANT: u32 = 9;
const IMAGE_SC: u32 = 11;
const STORAGE_BUFFER: u32 = 12;
const PHYSICAL: u32 = 5349;
const BLOCK: u32 = 2;
const ARRAY_STRIDE: u32 = 6;
const BUILT_IN: u32 = 11;
const NON_WRITABLE: u32 = 24;
const BINDING: u32 = 33;
const DESCRIPTOR_SET: u32 = 34;
const OFFSET: u32 = 35;
const ALIGNED: u32 = 0x2;

struct Types {
    void: Id,
    bool: Id,
    u32: Id,
    u64: Id,
    f32: Id,
    uvec2: Id,
    uvec3: Id,
    uvec4: Id,
    fvec4: Id,
    /// PhysicalStorageBuffer pointer to `struct { uint w[]; }` and to one uint.
    psb_words: Id,
    psb_u32: Id,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ImageKey {
    dim: u32,
    arrayed: bool,
    ms: bool,
    storage: bool,
    u32_texel: bool,
    u64_texel: bool,
}

struct L<'a> {
    m: Module,
    t: Types,
    native: &'a NativeProgram,
    repair_gaps: bool,
    waterfall_flatten: bool,
    loop_limit: u32,
    loop_remaining: Option<Id>,
    /// Turn counters of pixel shader waterfall loops, by loop header block.
    waterfall_counters: HashMap<usize, Id>,
    p: &'a Program,
    st: &'a Structured,
    res: &'a Resources,
    io: &'a Io,
    mesh_uniform_reads: HashSet<usize>,
    mesh_meta: Option<mesh_vertex::MeshMeta>,
    mesh_compute: Option<mesh::Compute>,
    osg1: Vec<stage::SigOut>,
    unnamed_row: Option<u8>,
    half_outputs: HashMap<u8, (bool, Option<u8>)>,
    g: Graph,
    labels: Vec<Id>,
    /// Node being emitted, for the bool cache.
    node: usize,
    vals: HashMap<Value, Val>,
    floats: HashMap<Value, Id>,
    lane_bits: HashMap<Value, Id>,
    lane_fail: HashMap<Value, Why>,
    bools: HashMap<(usize, Bool), Id>,
    /// Function variables of phis (data and lane masks) and loop exits.
    phi_vars: HashMap<Value, (Id, bool)>,
    mask_vars: HashMap<Value, Id>,
    mask_loads: HashMap<Value, Id>,
    exit_vars: HashMap<usize, Id>,
    phi_missing: HashMap<Value, Why>,
    phis_read: HashSet<Value>,
    mask_missing: HashMap<Value, Why>,
    masks_read: HashSet<Value>,
    fvars: Vec<u32>,
    interface: Vec<Id>,
    push_var: Id,
    push_ptr: Id,
    push: Vec<PushWord>,
    push_dwords: u32,
    push_compact: bool,
    push_limit: u32,
    push_slots: HashMap<u32, u32>,
    push_reads: [Option<Id>; 32],
    records: Option<(Id, Id)>,
    read_guard: Option<Id>,
    // owstamp:skip-begin
    /// Title memory by address: ids of the directory's and the fault
    /// buffer's device addresses, loaded in the prelude.
    title_map: Option<(Id, Id)>,
    /// Whole-wave sections (`super::wave_sections`).
    waves: victory_shader::emit::wave_sections::Plan,
    /// The layout of `super::layers` (`super::v2`); flag mode's variables
    /// then carry only values whose definition a use does not follow.
    layout: Option<super::layers::Layout>,
    selector: Option<Id>,
    /// Per loop header: function variables no turn reads before it writes
    /// them, and whether each is a bool.
    turn_locals: HashMap<usize, Vec<(Id, bool)>>,
    /// VGPR values whose write needs no old value (`structure::demand`).
    whole: HashSet<Value>,
    /// What first-lane reads of a value every lane holds return
    /// (`structure::uniform`).
    own_reads: HashSet<Value>,
    /// A wave32 program that runs as one host wave ([`one_wave`]).
    one_wave: bool,
    /// Whether nothing the program does writes memory it reads by address:
    /// those reads can then be scalar, shared and moved.
    constant_memory: bool,
    /// Pointer types of a read of 1 to 4 dwords: to the block, to its value.
    reads: [Option<(Id, Id)>; 4],
    /// What legacy multiplies are made of, and which of it was read from an
    /// image ([`factors`]).
    multiplied: HashSet<Value>,
    samples: HashSet<Value>,
    // owstamp:skip-v2-begin
    /// Per-block shared cube-face intermediates for `v_cube{id,ma,sc,tc}_f32`.
    cube_cache: HashMap<(Id, Id, Id, Id), CubePrep>,
    /// Dynamic image descriptors already marked via `mark_image_use`:
    /// `(source, ir_block, raw_guard)`.
    marked_images: Vec<(Source, usize, Option<Bool>)>,
    /// Float SSA values proven finite and `>= 1e-20` (never NaN, never `<= 0.0`).
    pos_finite: HashSet<Value>,
    /// Per-block `UnpackHalf2x16` cache `(cur_label, raw_u32) -> fvec2`.
    unpack_half_cache: HashMap<(Id, Id), Id>,
    /// Per IR block: BDD atoms proven true/false on every reachable path into the block.
    known_atoms: Vec<HashMap<Atom, bool>>,
    /// Top-level SPIR-V label of `self.cur` (dominates all CFG children of `self.cur`).
    cur_top_label: Id,
    top_merges: Vec<Id>,
    /// Dominator-aware `heap_slot` cache: `(param, offset, dyn1, dyn2, sampler) -> [(def_b, def_lbl, def_top, slot)]`.
    slot_cache: HashMap<(usize, u32, Option<Value>, Option<Value>, bool), Vec<(usize, Id, bool, Id)>>,
    /// Dominator-aware `records` buffer header cache: `slot -> [(def_b, def_lbl, def_top, base, size, non_null)]`.
    buf_cache: HashMap<Id, Vec<(usize, Id, bool, Id, Id, Id)>>,
    /// Dominator-aware `records` stride cache: `slot -> [(def_b, def_lbl, def_top, stride)]`.
    stride_cache: HashMap<Id, Vec<(usize, Id, bool, Id)>>,
    /// Dominator-aware `base != 0` cache: `base -> [(def_b, def_lbl, def_top, bool)]`.
    non_null_cache: HashMap<Id, Vec<(usize, Id, bool, Id)>>,
    /// Pointer types of whole accesses by address, by (value type, writes).
    whole_pointers: HashMap<(Id, bool), (Id, Id)>,
    /// Variables of set 1 by element and whether the program may write
    /// through them, with the pointer type of an element; their blocks.
    view_variables: HashMap<(buffer::Element, bool), (Id, Id)>,
    view_blocks: HashMap<buffer::Element, Id>,
    /// Sampled image slots of this block not yet marked as used, with their
    /// guards, and the id of whether this wave marks (loaded in the prelude).
    marks: Vec<(Id, Option<Id>)>,
    mark_wave: Option<Id>,
    /// How to compute the lanes' booleans (`crate::programs::v4()`).
    choices: victory_shader::structure::demand::Choices,
    // owstamp:skip-v2-end
    // owstamp:skip-end
    usage: Option<(Id, Id)>,
    helper_var: Option<Id>,
    images: HashMap<ImageKey, (Id, Id, Id)>,
    texels: [Option<(Id, Id, Id)>; 2],
    lds: Option<(Id, Id)>,
    barrier_sem: u32,
    samplers_var: Option<(Id, Id)>,
    builtins: HashMap<u32, (Id, Id)>,
    params: HashMap<Value, (usize, u32)>,
    sampler_slot: &'a mut dyn FnMut([u32; 4]) -> u32,
    samplers: Vec<(u32, [u32; 4])>,
    table_uses: Vec<(u32, u32)>,
    dynamic_tables: bool,
    push_base: u32,
    stage: stage::StageVars,
    /// Flag mode (see `flags`): IR block being emitted, where each value is
    /// defined, which ones other blocks read, their variables.
    flag_mode: bool,
    forest: cfg::Forest,
    succ: Vec<Vec<usize>>,
    cur: usize,
    def_block: HashMap<Value, usize>,
    /// Earlier blocks emitted unconditionally within the current flag region item.
    flag_fallthrough: HashSet<usize>,
    cross: HashSet<Value>,
    cross_lane: HashSet<Value>,
    cross_mask: HashSet<Value>,
    xvars: HashMap<(Value, u8), Id>,
    xkind: HashMap<Value, u8>,
    xmissing: HashMap<Value, Why>,
    xloads: HashMap<(usize, Value, u8), Id>,
    next_block: Id,
    as_float_cache: HashMap<(Id, Id), Id>,
    /// Sampler joins by block: their sources by predecessor, and the
    /// variable each predecessor stores its slot in (`store_joins`).
    sampler_joins: HashMap<usize, Vec<(Vec<Option<Source>>, Id)>>,
    sampler_join_missing: HashMap<Id, Why>,
    /// Resource joins (images, texel buffers, buffers) by block.
    resource_joins: HashMap<usize, Vec<(Vec<Option<Source>>, Id)>>,
    resource_join_missing: HashMap<Id, Why>,
    /// Constant `Private` array holding only the non-code constant pool dwords of `native.code`.
    code_var: Option<Option<(Id, Id, u32, u32)>>,
    /// Whether this program executes `s_getpc_b64`.
    has_getpc: bool,
    /// DPP src0 override active during the current VALU instruction.
    dpp_src0: Option<Id>,
    /// Low-dword values of lane masks that are consumed as numeric data.
    mask_as_data: HashSet<Value>,
    /// Inverse of `st.highs` (low mask value -> high mask value for 64-bit pairs).
    high_of: HashMap<Value, Value>,
    /// Backward liveness over reached blocks (dead phis, phi masks, pure ops skipped).
    live: Liveness,
    /// Cached entry EXEC ballot `(lo, hi)`.
    entry_exec: Option<(Id, Id)>,
    /// Shared SPIR-V helper for `image_bvh*_intersect_ray`, emitted on first use.
    bvh_fn: Option<Id>,
    /// When `Some`, record all live gaps instead of stopping at the first.
    gaps: Option<HashSet<String>>,
}
// owstamp:skip-begin owstamp:skip-v2-begin
#[derive(Clone, Copy)]
pub(super) struct CubePrep {
    pub ax: Id,
    pub ay: Id,
    pub az: Id,
    pub zmaj: Id,
    pub ymaj: Id,
    pub nx: Option<Id>,
    pub ny: Option<Id>,
    pub nz: Option<Id>,
    pub neg_x: Option<Id>,
    pub neg_y: Option<Id>,
    pub neg_z: Option<Id>,
}
// owstamp:skip-end owstamp:skip-v2-end

fn inline_f16(c: u8) -> u32 {
    [0x3800, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x4400, 0xC400, 0x3118][usize::from(c - 240)]
}

fn inline(code: u8) -> Option<u32> {
    let float = |f: f32| Some(f.to_bits());
    match code {
        128..=192 => Some(u32::from(code) - 128),
        193..=208 => Some((192 - i32::from(code)) as u32),
        239 => Some(0), // src_pops_exiting_wave_id
        240 => float(0.5),
        241 => float(-0.5),
        242 => float(1.0),
        243 => float(-1.0),
        244 => float(2.0),
        245 => float(-2.0),
        246 => float(4.0),
        247 => float(-4.0),
        248 => Some(0x3E22_F983),
        _ => None,
    }
}

pub fn compile(
    container: &[u8],
    sampler_slot: &mut dyn FnMut([u32; 4]) -> u32,
) -> Result<Compiled, String> {
    compile_with(container, sampler_slot, false, super::repair_gaps(), 0, None, super::waterfall_flatten()).1
}

pub(crate) fn compile_with_loop_limit(
    container: &[u8],
    sampler_slot: &mut dyn FnMut([u32; 4]) -> u32,
    loop_limit: u32,
) -> Result<Compiled, String> {
    compile_with(container, sampler_slot, false, super::repair_gaps(), loop_limit, None, super::waterfall_flatten()).1
}

/// One program with an explicit waterfall flattening choice (guarded
/// re-translations keep the loop form the cached translation had).
pub(crate) fn compile_with_options(
    container: &[u8],
    sampler_slot: &mut dyn FnMut([u32; 4]) -> u32,
    loop_limit: u32,
    waterfall_flatten: bool,
) -> Result<Compiled, String> {
    compile_with(container, sampler_slot, false, super::repair_gaps(), loop_limit, None, waterfall_flatten).1
}

#[cfg(test)]
pub(crate) fn compile_with_waterfall(
    container: &[u8],
    sampler_slot: &mut dyn FnMut([u32; 4]) -> u32,
    waterfall_flatten: bool,
) -> Result<Compiled, String> {
    compile_with(container, sampler_slot, false, super::repair_gaps(), 0, None, waterfall_flatten).1
}

#[cfg(test)]
pub(crate) fn compile_native(
    native: &NativeProgram,
    sampler_slot: &mut dyn FnMut([u32; 4]) -> u32,
) -> Result<Compiled, String> {
    compile_native_with_waterfall(native, sampler_slot, super::waterfall_flatten())
}

#[cfg(test)]
pub(crate) fn compile_native_with_waterfall(
    native: &NativeProgram,
    sampler_slot: &mut dyn FnMut([u32; 4]) -> u32,
    waterfall_flatten: bool,
) -> Result<Compiled, String> {
    let p = victory_shader::spill::build(native).map_err(|e| e.to_string())?;
    let mut st = victory_shader::structure::structure(&p).map_err(|e| e.to_string())?;
    let res = victory_shader::resource::track(&p, &native.layout, native.stage, Some(&st))
        .map_err(|e| e.to_string())?;
    if waterfall_flatten {
        prune_waterfall_exits(&p, &mut st, &res);
    }
    let io = victory_shader::io::raise(&p, native).map_err(|e| e.to_string())?;
    lower_with_waterfall(native, &p, &st, &res, &io, &[], sampler_slot, false, false, false, false, 0, waterfall_flatten)
}

/// Fast stage peek without building IR.
pub fn peek_stage(container: &[u8]) -> Option<HwStage> {
    use victory_shader::{Container, FourCC};
    let c = Container::parse(container).ok()?;
    let dxil = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC))?;
    victory_shader::native_programs(dxil.data)
        .ok()?
        .into_iter()
        .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms))
        .map(|p| p.stage)
}

/// The hardware stages of a container that holds programs but no vertex,
/// pixel, compute or mesh program (geometry-only containers, which the title
/// never binds on its own); `None` for every other container.
pub fn other_stages_only(container: &[u8]) -> Option<Vec<HwStage>> {
    use victory_shader::{Container, FourCC};
    let c = Container::parse(container).ok()?;
    let dxil = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC))?;
    let progs = victory_shader::native_programs(dxil.data).ok()?;
    if progs.is_empty()
        || progs.iter().any(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms))
    {
        return None;
    }
    Some(progs.into_iter().map(|p| p.stage).collect())
}

/// Like [`compile`], but returns the hardware stage and collects every live
/// gap in the program rather than stopping at the first.
pub fn diagnose(
    container: &[u8],
    sampler_slot: &mut dyn FnMut([u32; 4]) -> u32,
) -> (Option<HwStage>, Result<Compiled, Vec<String>>) {
    diagnose_mode(container, sampler_slot, super::repair_gaps(), None)
}

pub(super) fn diagnose_mode(
    container: &[u8],
    sampler_slot: &mut dyn FnMut([u32; 4]) -> u32,
    repairs: bool,
    before_repair: Option<&mut Option<blake3::Hash>>,
) -> (Option<HwStage>, Result<Compiled, Vec<String>>) {
    let (stage, r) = compile_with(container, sampler_slot, true, repairs, 0, before_repair, super::waterfall_flatten());
    match r {
        Ok(c) => (stage, Ok(c)),
        Err(e) => {
            let mut list: Vec<String> = e.split('\n').filter(|s| !s.is_empty()).map(str::to_owned).collect();
            list.sort();
            list.dedup();
            (stage, Err(list))
        }
    }
}

fn compile_with(
    container: &[u8],
    sampler_slot: &mut dyn FnMut([u32; 4]) -> u32,
    collect_gaps: bool,
    repair_gaps: bool,
    loop_limit: u32,
    mut before_repair: Option<&mut Option<blake3::Hash>>,
    waterfall_flatten: bool,
) -> (Option<HwStage>, Result<Compiled, String>) {
    use victory_shader::{Container, FourCC};
    let c = match Container::parse(container) {
        Ok(c) => c,
        Err(e) => return (None, Err(e.to_string())),
    };
    let Some(dxil) = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) else {
        return (None, Err("no DXIL part".into()));
    };
    let native = match victory_shader::native_programs(dxil.data) {
        Ok(v) => match v.into_iter().find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms)) {
            Some(p) => p,
            None => return (None, Err("no vertex, pixel, compute or mesh program".into())),
        },
        Err(e) => return (None, Err(e.to_string())),
    };
    let stage = Some(native.stage);
    let native = match super::live_graphics::specialize(container, &c, native) {
        Ok(program) => program,
        Err(error) => return (stage, Err(format!("{error:#}"))),
    };
    let signature = match native.stage {
        HwStage::Vs | HwStage::Ms => c.part(FourCC::OSG1),
        HwStage::Ps => c.part(FourCC::ISG1),
        _ => None,
    };
    let osg1 = signature.map_or_else(Vec::new, |p| stage::parse_osg1(p.data));
    // owstamp:skip-begin
    #[cfg(test)]
    if native.stage == HwStage::Ms && super::replay_only() {
        let program = lower_native(&native, &osg1, sampler_slot, collect_gaps, true, repair_gaps, loop_limit, before_repair, waterfall_flatten);
        return (stage, program);
    }
    // owstamp:skip-end
    if native.stage == HwStage::Ms {
        let mut vertex = native.clone();
        // owstamp:skip-begin
        if super::v2_part("own") {
            if matches!(mesh_vertex::copies::vertex_only(&mut vertex), Ok(Some(())))
                && let Ok(compiled) = lower_native(&vertex, &osg1, sampler_slot, collect_gaps, false, false, loop_limit, before_repair.as_deref_mut(), waterfall_flatten)
            {
                return (stage, Ok(compiled));
            }
            vertex = native.clone();
        }
        super::note_mesh(|| {
            let mut why = Vec::new();
            for copies in [false, true] {
                let mut tried = native.clone();
                let fits = if copies {
                    if !super::v2_part("own") {
                        continue;
                    }
                    mesh_vertex::copies::vertex_only(&mut tried)
                } else {
                    mesh_vertex::vertex_only(&mut tried).map(Some)
                };
                match fits {
                    Ok(None) => {}
                    Err(error) => why.push(format!("{error:#}")),
                    Ok(Some(())) => {
                        if let Err(error) = lower_native(&tried, &osg1, sampler_slot, false, false, false, loop_limit, None, waterfall_flatten) {
                            why.push(format!("lowering: {error}"));
                        }
                    }
                }
            }
            why.join("; as copies: ")
        });
        // owstamp:skip-end
        if mesh_vertex::vertex_only(&mut vertex).is_ok()
            && let Ok(compiled) = lower_native(&vertex, &osg1, sampler_slot, collect_gaps, false, false, loop_limit, before_repair.as_deref_mut(), waterfall_flatten)
        {
            return (stage, Ok(compiled));
        }
    }
    let r = lower_native(&native, &osg1, sampler_slot, collect_gaps, native.stage == HwStage::Ms, repair_gaps, loop_limit, before_repair, waterfall_flatten);
    (stage, r)
}

// owstamp:skip-begin
/// Offline replay only. Use the same compute lowering with the complete
/// root layout recovered from a checked archive match.
pub(crate) fn reflected_compute(
    native: &NativeProgram,
    sampler_slot: &mut dyn FnMut([u32; 4]) -> u32,
    loop_limit: u32,
    guard: Option<bool>,
) -> Result<Compiled, String> {
    victory_shader::resource::with_reflected_compute(|| {
        lower_native(native, &[], sampler_slot, false, false, super::repair_gaps(),
            loop_limit, None, guard.unwrap_or_else(super::waterfall_flatten))
    })
}
// owstamp:skip-end
fn lower_native(
    native: &NativeProgram,
    osg1: &[stage::SigOut],
    sampler_slot: &mut dyn FnMut([u32; 4]) -> u32,
    collect_gaps: bool,
    replay: bool,
    repair_gaps: bool,
    loop_limit: u32,
    before_repair: Option<&mut Option<blake3::Hash>>,
    waterfall_flatten: bool,
) -> Result<Compiled, String> {
    let time = std::env::var_os("OLDWOLF_SPIRV_TIME").is_some();
    let clock = std::time::Instant::now();
    let lap = |what: &str| {
        if time {
            eprintln!("spirv time {what} {:.2} s", clock.elapsed().as_secs_f64());
        }
    };
    let p = victory_shader::spill::build(native).map_err(|e| e.to_string())?;
    lap("ir");
    let mut st = victory_shader::structure::structure(&p).map_err(|e| e.to_string())?;
    lap("structure");
    let res = victory_shader::resource::track(&p, &native.layout, native.stage, Some(&st))
        .map_err(|e| e.to_string())?;
    lap("resources");
    if waterfall_flatten {
        prune_waterfall_exits(&p, &mut st, &res);
    }
    let io = victory_shader::io::raise(&p, native).map_err(|e| e.to_string())?;
    lap("io");
    if native.stage == HwStage::Cs && super::prune_compute_cfg() {
        // The native phi operands still use the original predecessor indices.
        // Remove edges only from the graph used to emit per-lane code.
        for exit in &mut st.exits {
            *exit = match *exit {
                LaneExit::Branch { when: Bool::TRUE, taken, .. } => LaneExit::Jump(taken),
                LaneExit::Branch { when: Bool::FALSE, not_taken, .. } => LaneExit::Jump(not_taken),
                other => other,
            };
        }
    }
    if time {
        eprintln!("spirv time blocks={}", p.blocks.len());
    }
    let structure_giants = native.stage == HwStage::Cs && super::lean_compute();
    let mut r = lower_with_waterfall(native, &p, &st, &res, &io, osg1, sampler_slot, collect_gaps, replay, structure_giants, false, loop_limit, waterfall_flatten);
    if let (Some(before), Ok(original)) = (before_repair, &r) {
        *before = Some(super::word_hash(&original.words));
    }
    if repair_gaps && r.as_ref().is_err_and(|reason| {
        ["a lane mask read as data", "a value from a path not lowered", "v_dot4c_i32_i8", "v_dot4_i32_i8"]
            .iter().any(|gap| reason.contains(gap))
    }) {
        r = lower_with_waterfall(native, &p, &st, &res, &io, osg1, sampler_slot, collect_gaps, replay, structure_giants, true, loop_limit, waterfall_flatten);
    }
    // owstamp:skip-begin owstamp:skip-v2-begin
    if super::fast_part("v4") && r.as_ref().is_err_and(|reason| reason.contains("past the push constants")) {
        r = super::with_root_windows(false, || {
            lower_with_waterfall(native, &p, &st, &res, &io, osg1, sampler_slot, collect_gaps, replay, structure_giants, false, loop_limit, waterfall_flatten)
        });
    }
    // owstamp:skip-end owstamp:skip-v2-end
    lap("lower");
    r
}

#[allow(clippy::too_many_arguments)]
fn lower_with_waterfall(
    native: &NativeProgram,
    p: &Program,
    st: &Structured,
    res: &Resources,
    io: &Io,
    osg1: &[stage::SigOut],
    sampler_slot: &mut dyn FnMut([u32; 4]) -> u32,
    collect_gaps: bool,
    replay: bool,
    structure_giants: bool,
    repair_gaps: bool,
    loop_limit: u32,
    waterfall_flatten: bool,
) -> Result<Compiled, String> {
    let (mesh_uniform_reads, mesh_meta) = if native.stage == HwStage::Ms && !replay {
        let reads = mesh_vertex::uniform_reads(p, io).map_err(|error| error.to_string())?;
        let meta = mesh_vertex::extract_meta(native, p, res, io).map_err(|error| error.to_string())?;
        (reads, Some(meta))
    } else {
        (HashSet::new(), None)
    };
    let mesh_compute = replay.then(|| mesh::Compute::new(native, osg1)).transpose()?;
    let unnamed_row = stage::unnamed_mesh_row(&native.io, osg1);
    let half_outputs = stage::half_outputs(&native.io, osg1);
    let succ: Vec<Vec<usize>> = st
        .exits
        .iter()
        .map(|e| match *e {
            LaneExit::Jump(t) => vec![t],
            LaneExit::Branch { taken, not_taken, .. } => vec![taken, not_taken],
            LaneExit::End => vec![],
            LaneExit::Indirect => vec![],
        })
        .collect();
    if st.exits.iter().any(|e| matches!(e, LaneExit::Indirect)) {
        return Err("an indirect jump".into());
    }
    let forest = cfg::forest(&succ).map_err(str::to_owned)?;
    let force = std::env::var_os("OLDWOLF_SPIRV_FLAGS").is_some();
    // owstamp:skip-begin
    let (program_succ, succ) = if super::v2() { (succ, vec![Vec::new()]) } else { (Vec::new(), succ) };
    // owstamp:skip-end
    // Structuring is quadratic. For the few very large compute programs,
    // try it to avoid spilling every use across blocks to function locals.
    let giant = structure_giants && (12_000..=16_000).contains(&succ.len());
    let (g, flag_mode) = match (succ.len() <= 2000 || (!force && giant)).then(|| { if giant { cfg::structure_with_reuse(&succ, true) } else { cfg::structure(&succ) } }) {
        Some(Ok(g)) if !force && cfg::valid(&g, &succ) => (g, false),
        _ => (
            Graph { nodes: Vec::new(), order: Vec::new(), entry: 0, of_block: Vec::new(), exit_ids: Vec::new() },
            true,
        ),
    };
    // owstamp:skip-begin
    let (succ, layout) = if super::v2() {
        let guarded = |header: usize| {
            loop_limit != 0
                || native.stage == HwStage::Ps
                    && (super::ps_loop_guard() != 0
                        || super::ps_waterfall_guard()
                            && forest.loops.iter().position(|lp| lp.0 == header).is_some_and(|l| {
                                forest.members[l].iter().any(|&b| {
                                    p.blocks[b].insts.iter().any(|i| i.name() == "v_readfirstlane_b32")
                                })
                            }))
        };
        let layout = super::layers::layout(&program_succ, &forest, &guarded).map_err(str::to_owned)?;
        (program_succ, Some(layout))
    } else {
        (succ, None)
    };
    let (g, flag_mode) = match &layout {
        Some(l) => (l.graph.clone(), true),
        None => (g, flag_mode),
    };
    // owstamp:skip-end
    let mut m = Module::new();
    if native.stage == HwStage::Cs && super::lean_compute() {
        m.forward_function_locals();
        if super::prune_compute_cfg() {
            m.eliminate_dead_values();
        }
    }
    // owstamp:skip-begin owstamp:skip-v2-begin
    if super::fast_part("locals") && !(native.stage == HwStage::Cs && super::lean_compute()) {
        m.forward_function_locals();
        m.eliminate_dead_values();
    }
    // owstamp:skip-end owstamp:skip-v2-end
    m.capability(1); // Shader
    m.capability(11); // Int64
    m.capability(5347); // PhysicalStorageBufferAddresses
    let u32t = m.u32();
    let t = Types {
        void: m.ty(Type::Void),
        bool: m.bool(),
        u32: u32t,
        u64: m.u64(),
        f32: m.f32(),
        uvec2: m.vec(u32t, 2),
        uvec3: m.vec(u32t, 3),
        uvec4: m.vec(u32t, 4),
        fvec4: {
            let f = m.f32();
            m.vec(f, 4)
        },
        psb_words: 0,
        psb_u32: 0,
    };
    let mut has_lds = false;
    let mut writes_buf = false;
    let mut writes_img = false;
    let mut has_getpc = false;
    for block in &p.blocks {
        for inst in &block.insts {
            let n = inst.name();
            if n == "s_getpc_b64" {
                has_getpc = true;
            }
            match &inst.fields {
                Fields::Ds { .. } if n != "ds_swizzle_b32" && n != "ds_bpermute_b32" && n != "ds_nop" => {
                    has_lds = true;
                }
                Fields::Buffer { .. } | Fields::Flat { .. }
                    if n.contains("_store_") || n.contains("_atomic_") =>
                {
                    if n.contains("_format_") {
                        writes_img = true;
                    } else {
                        writes_buf = true;
                    }
                }
                Fields::Image { .. } if n.contains("_store") || n.contains("_atomic") => {
                    writes_img = true;
                }
                _ => {}
            }
        }
    }
    let mut barrier_sem = 0u32;
    if has_lds {
        barrier_sem |= 0x100; // WorkgroupMemory
    }
    if writes_buf {
        barrier_sem |= 0x40; // UniformMemory
    }
    if writes_img {
        barrier_sem |= 0x800; // ImageMemory
    }
    if barrier_sem != 0 {
        barrier_sem |= 0x8; // AcquireRelease
    }
    let mask_as_data = collect_masks_as_data(native, p, st, repair_gaps);
    let mut high_of: HashMap<Value, Value> = HashMap::new();
    for (&hi, &lo) in &st.highs {
        high_of.entry(lo).or_insert(hi);
    }
    for block in &p.blocks {
        for inst in &block.insts {
            if let Fields::Sop { dst: Some(Operand::Scalar { code, dwords: 2 }), .. } = &inst.fields
                && let (Some(lo), Some(hi)) = (inst.write(Reg::S(*code)), inst.write(Reg::S(*code + 1)))
            {
                high_of.entry(lo).or_insert(hi);
            }
        }
    }
    let live = Liveness::compute(native, p, st, res, &forest.reached, &mask_as_data, &high_of);
    // owstamp:skip-begin
    let waves = if super::wave_sections() {
        victory_shader::emit::wave_sections::find(p)
    } else {
        Default::default()
    };
    // owstamp:skip-v2-begin
    // Restrict wave_sections to Compute stages: Pixel shaders with OpKill /
    // DemoteToHelperInvocation (e.g. PS_Textured_Eight b3756505) can diverge
    // between console WQM EXEC and host subgroup active masks after discard.
    let waves = if super::fast_part("wave") && !super::wave_sections() && native.stage == HwStage::Cs {
        victory_shader::emit::wave_sections::find(p)
    } else {
        waves
    };
    // owstamp:skip-v2-end
    let mut thinned = None;
    let (mut live, whole) = if super::v2_part("thin") {
        thin(native, p, st, res, &forest.reached, &mask_as_data, &high_of, live, &waves, &mut thinned)
    } else {
        (live, HashSet::new())
    };
    let p = thinned.as_ref().unwrap_or(p);
    // A vertex lane has no wave to ask for a mask's bits. Drop those no lane
    // reads: the console leaves a mask in a register that another way into a
    // join fills with a number, and only lanes from there read it.
    let mut settled = None;
    let mut mask_as_data = mask_as_data;
    if super::v2_part("thin") && native.stage == HwStage::Ms && !replay && !mask_as_data.is_empty() {
        let fixed = read_by_resources(res);
        let junk = mask_as_data.iter().flat_map(|v| [Some(*v), high_of.get(v).copied()]).flatten().collect();
        if let Some(q) = victory_shader::structure::demand::thin_scalars(p, &mut st.clone(), &live.insts, &fixed, &junk) {
            mask_as_data = collect_masks_as_data(native, &q, st, repair_gaps);
            live = Liveness::compute(native, &q, st, res, &forest.reached, &mask_as_data, &high_of);
            settled = Some(q);
        }
    }
    let p = settled.as_ref().unwrap_or(p);
    let own_reads = if super::v2_part("own") {
        let mut wave: Vec<Value> = io.inputs.iter().filter(|i| i.1 == victory_shader::io::Input::MeshGroup).map(|i| i.0).collect();
        if matches!(mesh_meta, Some(mesh_vertex::MeshMeta { selection: mesh_vertex::MeshSelection::Copies(_), .. })) {
            wave.extend(mesh_vertex::copies::header_values(p));
        }
        let mut own = victory_shader::structure::uniform::own_reads(p, st, &whole, &wave, native.stage == HwStage::Ms && barrier_sem == 0);
        if native.stage == HwStage::Ms && !replay {
            own.extend(victory_shader::structure::uniform::own_turns(p, st));
        }
        own
    } else {
        HashSet::new()
    };
    // A vertex shader's subgroup is not the mesh wave: every read across
    // lanes must be one the lane can answer itself.
    if super::v2_part("own") && native.stage == HwStage::Ms && !replay {
        let across = p.blocks.iter().flat_map(|b| &b.insts).find(|i| {
            i.name() == "v_readfirstlane_b32"
                && i.writes.first().is_some_and(|w| !own_reads.contains(&w.1) && !res.waterfall.reads.contains(&w.1))
        });
        if let Some(inst) = across {
            return Err(format!("mesh vertex reads another lane at {:#x}", inst.machine.offset));
        }
    }
    let (multiplied, samples) = if super::v2_part("mul") { factors(p) } else { Default::default() };
    // owstamp:skip-v2-begin
    let pos_finite = if super::fast_part("finite") && !multiplied.is_empty() {
        float_pos_finite(p)
    } else {
        Default::default()
    };
    let known_atoms = if super::fast_part("bdd") {
        compute_known_atoms(st, &succ, &forest)
    } else {
        Vec::new()
    };
    // owstamp:skip-v2-end
    let one_wave = super::v2_part("waves") && one_wave(native, p, &waves, &mask_as_data);
    if std::env::var_os("OLDWOLF_SPIRV_TIME").is_some() {
        eprintln!("spirv waves: own reads {} one wave {one_wave}", own_reads.len());
    }
    // owstamp:skip-end
    let mut l = L {
        labels: (0..g.nodes.len()).map(|_| m.id()).collect(),
        m,
        t,
        native,
        repair_gaps,
        waterfall_flatten,
        loop_limit,
        loop_remaining: None,
        waterfall_counters: HashMap::new(),
        p,
        st,
        res,
        io,
        mesh_uniform_reads,
        mesh_meta,
        mesh_compute,
        osg1: osg1.to_vec(),
        unnamed_row,
        half_outputs,
        g,
        node: 0,
        vals: HashMap::new(),
        floats: HashMap::new(),
        lane_bits: HashMap::new(),
        lane_fail: HashMap::new(),
        bools: HashMap::new(),
        phi_vars: HashMap::new(),
        mask_vars: HashMap::new(),
        mask_loads: HashMap::new(),
        exit_vars: HashMap::new(),
        phi_missing: HashMap::new(),
        phis_read: HashSet::new(),
        mask_missing: HashMap::new(),
        masks_read: HashSet::new(),
        fvars: Vec::new(),
        interface: Vec::new(),
        push_var: 0,
        push_ptr: 0,
        push: Vec::new(),
        push_dwords: 0,
        push_compact: false,
        push_limit: 32,
        push_slots: HashMap::new(),
        push_reads: [None; 32],
        records: None,
        read_guard: None,
        // owstamp:skip-begin
        title_map: None,
        waves,
        layout,
        selector: None,
        turn_locals: HashMap::new(),
        whole,
        own_reads,
        one_wave,
        constant_memory: !writes_buf,
        reads: [None; 4],
        multiplied,
        samples,
        // owstamp:skip-v2-begin
        cube_cache: HashMap::new(),
        marked_images: Vec::new(),
        pos_finite,
        unpack_half_cache: HashMap::new(),
        known_atoms,
        cur_top_label: 0,
        top_merges: Vec::new(),
        slot_cache: HashMap::new(),
        buf_cache: HashMap::new(),
        stride_cache: HashMap::new(),
        non_null_cache: HashMap::new(),
        whole_pointers: HashMap::new(),
        view_variables: HashMap::new(),
        view_blocks: HashMap::new(),
        marks: Vec::new(),
        mark_wave: None,
        choices: victory_shader::structure::demand::Choices::new(&st.bools),
        // owstamp:skip-v2-end
        // owstamp:skip-end
        usage: None,
        helper_var: None,
        images: HashMap::new(),
        texels: [None, None],
        lds: None,
        barrier_sem,
        samplers_var: None,
        builtins: HashMap::new(),
        params: res.params.iter().map(|&(v, param, dword)| (v, (param, dword))).collect(),
        sampler_slot,
        samplers: Vec::new(),
        table_uses: Vec::new(),
        dynamic_tables: false,
        push_base: if native.stage == HwStage::Ps { PIXEL_PUSH_BASE } else { 0 },
        stage: Default::default(),
        flag_mode,
        forest,
        succ: succ.clone(),
        cur: cfg::NONE,
        def_block: HashMap::new(),
        flag_fallthrough: HashSet::new(),
        cross: HashSet::new(),
        cross_lane: HashSet::new(),
        cross_mask: HashSet::new(),
        xvars: HashMap::new(),
        xkind: HashMap::new(),
        xmissing: HashMap::new(),
        xloads: HashMap::new(),
        next_block: 0,
        as_float_cache: HashMap::new(),
        sampler_joins: HashMap::new(),
        sampler_join_missing: HashMap::new(),
        resource_joins: HashMap::new(),
        resource_join_missing: HashMap::new(),
        code_var: None,
        has_getpc,
        dpp_src0: None,
        mask_as_data,
        high_of,
        live,
        entry_exec: None,
        bvh_fn: None,
        gaps: collect_gaps.then(HashSet::new),
    };
    fn register_source_joins(l: &mut L<'_>, role: Role, src: &Source) {
        match src {
            Source::Phi { block, args } => {
                for a in args {
                    register_source_joins(l, role, a);
                }
                if !args.iter().all(|a| a == &args[0]) {
                    let opt_args: Vec<Option<Source>> = args.iter().cloned().map(Some).collect();
                    let map = if role == Role::Sampler {
                        &mut l.sampler_joins
                    } else {
                        &mut l.resource_joins
                    };
                    if !map.get(block).is_some_and(|j| j.iter().any(|(a, _)| a == &opt_args)) {
                        let var = l.fvar(l.t.u32);
                        let map = if role == Role::Sampler {
                            &mut l.sampler_joins
                        } else {
                            &mut l.resource_joins
                        };
                        map.entry(*block).or_default().push((opt_args, var));
                    }
                }
            }
            Source::LanePhi { block, args } => {
                for a in args.iter().flatten() {
                    register_source_joins(l, role, a);
                }
                let first = args.iter().flatten().next();
                if !first.is_some_and(|f| args.iter().flatten().all(|a| a == f)) {
                    let map = if role == Role::Sampler {
                        &mut l.sampler_joins
                    } else {
                        &mut l.resource_joins
                    };
                    if !map.get(block).is_some_and(|j| j.iter().any(|(a, _)| a == args)) {
                        let var = l.fvar(l.t.u32);
                        let map = if role == Role::Sampler {
                            &mut l.sampler_joins
                        } else {
                            &mut l.resource_joins
                        };
                        map.entry(*block).or_default().push((args.clone(), var));
                    }
                }
            }
            Source::Select { args, .. } | Source::Lanes { args, .. } => {
                for a in args {
                    register_source_joins(l, role, a);
                }
            }
            _ => {}
        }
    }
    for d in &res.descriptors {
        register_source_joins(&mut l, d.role, &d.source);
    }
    if std::env::var_os("OLDWOLF_SPIRV_CFG").is_some() {
        for (b, s) in succ.iter().enumerate() {
            eprintln!("block {b} -> {s:?}");
        }
        for &x in &l.g.order {
            let n = &l.g.nodes[x];
            eprintln!("node {x} label %{} {:?} succ {:?} merge {:?}", l.labels[x], n.kind, n.succ, n.merge);
        }
    }
    let result = l.run();
    if giant && !flag_mode && result.is_err() {
        return lower_with_waterfall(native, p, st, res, io, osg1, sampler_slot, collect_gaps, replay, false, repair_gaps, loop_limit, waterfall_flatten);
    }
    result
}

impl L<'_> {
    fn run(mut self) -> Result<Compiled, String> {
        let (model, threads) = match (&self.native.io, self.native.stage) {
            (StageIo::Cs(cs), HwStage::Cs) => (5, cs.threads),
            (StageIo::Vs { .. }, HwStage::Vs) => (0, [0; 3]),
            (StageIo::Ms(ms), HwStage::Ms) if self.mesh_compute.is_some() => (5, [ms.threads, 1, 1]),
            (StageIo::Ms(_), HwStage::Ms) => (0, [0; 3]),
            (StageIo::Ps { .. }, HwStage::Ps) => (4, [0; 3]),
            _ => return Err("a program without its stage I/O".into()),
        };
        self.types_psb();
        self.declare_push();
        // Function and prologue block.
        let fn_ty = self.m.ty(Type::Function(self.t.void));
        let function = self.m.id();
        let prologue = self.m.id();
        // Body first into `code`, then wrapped.
        if self.mesh_compute.is_some() {
            self.mesh_prologue();
        }
        self.inputs()?;
        if self.loop_limit != 0 {
            // An invocation may return at the budget limit. Never use this form
            // for a shader that must reach a workgroup barrier.
            if self.p.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name() == "s_barrier") {
                return Err("bounded invocation contains a workgroup barrier".into());
            }
            let remaining = self.fvar(self.t.u32);
            let initial = self.m.const_u32(self.loop_limit);
            self.m.emit(op::STORE, &[remaining, initial]);
            self.loop_remaining = Some(remaining);
        }
        // Waterfall loop turn counters start at 0 on entry, stored like the
        // loop budget above (no OpVariable initializer).
        let headers: Vec<usize> = self.forest.loops.iter().map(|l| l.0).collect();
        for header in headers {
            if self.is_waterfall_loop(header) && !self.waterfall_counters.contains_key(&header) {
                let counter = self.fvar(self.t.u32);
                let zero = self.m.const_u32(0);
                self.m.emit(op::STORE, &[counter, zero]);
                self.waterfall_counters.insert(header, counter);
            }
        }
        if self.flag_mode {
            self.run_flags()?;
        } else {
            self.allocate_structured_slots();
            let entry_label = self.labels[self.g.entry];
            self.m.emit(op::BRANCH, &[entry_label]);
            for k in 0..self.g.order.len() {
                let x = self.g.order[k];
                self.node(x).map_err(|why| format!("{why} (node {x}, {:?})", self.g.nodes[x].kind))?;
            }
        }
        for (v, why) in &self.phi_missing {
            if self.phis_read.contains(v) {
                if let Some(gaps) = &mut self.gaps {
                    gaps.insert((*why).to_owned());
                } else {
                    return Err(format!("a join read with {why}"));
                }
            }
        }
        for (v, why) in &self.mask_missing {
            if self.masks_read.contains(v) {
                if let Some(gaps) = &mut self.gaps {
                    gaps.insert((*why).to_owned());
                } else {
                    return Err(format!("a lane-mask join read with {why}"));
                }
            }
        }
        if let Some(gaps) = self.gaps.take()
            && !gaps.is_empty()
        {
            let mut list: Vec<String> = gaps.into_iter().collect();
            list.sort();
            return Err(list.join("\n"));
        }
        let body = std::mem::take(&mut self.m.code);
        for (slot, value) in self.push_reads.into_iter().enumerate() {
            if let Some(value) = value {
                let pointer = self.push_pointer(slot as u32);
                self.m.emit(op::LOAD, &[self.t.u32, value, pointer]);
            }
        }
        if let Some(address) = self.read_guard {
            self.declare_read_guard(address);
        }
        // owstamp:skip-begin
        if let Some((directory, faults)) = self.title_map {
            self.declare_title_map(directory, faults);
        }
        // owstamp:skip-v2-begin
        if let Some(on) = self.mark_wave {
            self.declare_mark_wave(on);
        }
        // owstamp:skip-v2-end
        // owstamp:skip-end
        let mut prelude = std::mem::take(&mut self.m.code);
        let mut code = Vec::new();
        super::words::push(&mut code, op::FUNCTION, &[self.t.void, function, 0, fn_ty]);
        super::words::push(&mut code, op::LABEL, &[prologue]);
        code.extend_from_slice(&self.fvars);
        code.append(&mut prelude);
        code.extend_from_slice(&body);
        super::words::push(&mut code, op::FUNCTION_END, &[]);
        self.m.code = code;
        let interface = self.interface.clone();
        self.m.entry_point(model, function, "main", &interface);
        match model {
            5 => self.m.execution_mode(function, &[17, threads[0], threads[1], threads[2]]),
            4 => {
                self.m.execution_mode(function, &[7]); // OriginUpperLeft
                if self.writes_depth() {
                    self.m.execution_mode(function, &[12]); // DepthReplacing
                }
            }
            _ => {}
        }
        let mut push = self.push.clone();
        push.sort_by_key(|p| p.index);
        push.dedup();
        let writes_depth = self.writes_depth();
        let words = self.m.finish(5348, 1);
        let stage = if self.native.stage == HwStage::Ms {
            if self.mesh_compute.is_none() && !mesh_vertex::independent_lanes(&words) {
                return Err("mesh vertex needs the original subgroup membership".into());
            }
            HwStage::Vs
        } else {
            self.native.stage
        };
        Ok(Compiled {
            words,
            stage,
            threads,
            push,
            push_dwords: self.push_dwords,
            samplers: self.samplers,
            table_uses: {
                let mut u = self.table_uses;
                u.sort_unstable();
                u.dedup();
                u
            },
            dynamic_tables: self.dynamic_tables,
            push_base: self.push_base,
            writes_depth,
            io_vars: self.stage.located.clone(),
            attributes: self.stage.attributes.clone(),
            colors: self.stage.colors,
            mesh: self.mesh_meta,
            mesh_replay: self.mesh_compute.map(|m| m.replay),
        })
    }

    fn types_psb(&mut self) {
        let st = self.m.ty_words_struct();
        self.t.psb_words = self.m.ty(Type::Pointer(PHYSICAL, st));
        self.t.psb_u32 = self.m.ty(Type::Pointer(PHYSICAL, self.t.u32));
    }

    /// Read a dword at dynamic byte offset `byte_off` from the inline constant
    /// pool in `native.code` (excluding executable instructions and `s_code_end`
    /// padding so drivers do not compile multi-thousand-element `Private` arrays).
    pub(super) fn code_word(&mut self, byte_off: Id) -> Result<Id, Why> {
        let pool = if let Some(c) = self.code_var {
            c
        } else {
            const S_ENDPGM: u32 = 0xBF81_0000;
            const S_CODE_END: u32 = 0xBF9F_0000;
            let n = self.native.code.len().div_ceil(4);
            let mut covered = vec![false; n];
            for (b, block) in self.p.blocks.iter().enumerate() {
                if !self.forest.reached.get(b).copied().unwrap_or(false) {
                    continue;
                }
                for inst in &block.insts {
                    let start = inst.machine.offset / 4;
                    let end = (start + inst.machine.words.len()).min(n);
                    for slot in &mut covered[start..end] {
                        *slot = true;
                    }
                }
            }
            let dword_at = |i: usize| -> u32 {
                let off = i * 4;
                let mut b = [0u8; 4];
                if let Some(slice) = self.native.code.get(off..) {
                    let take = slice.len().min(4);
                    b[..take].copy_from_slice(&slice[..take]);
                }
                u32::from_le_bytes(b)
            };
            let is_pad = |w: u32| w == S_ENDPGM || w == S_CODE_END;
            let code_end = covered.iter().rposition(|&c| c).map_or(0, |i| i + 1);
            let find_span = |range: std::ops::Range<usize>, skip_covered: bool| -> Option<(usize, usize)> {
                let mut lo = None;
                let mut hi = 0usize;
                for i in range {
                    if skip_covered && covered[i] {
                        continue;
                    }
                    if !is_pad(dword_at(i)) {
                        if lo.is_none() {
                            lo = Some(i);
                        }
                        hi = i + 1;
                    }
                }
                lo.map(|l| (l, hi))
            };
            let span = find_span(code_end..n, false).or_else(|| find_span(0..n, true));
            let built = if let Some((lo, hi)) = span {
                let count = hi - lo;
                if count > 60_000 {
                    return Err("a dynamic code load");
                }
                let len = self.m.const_u32(count as u32);
                let arr = self.m.declare(op::TYPE_ARRAY, &[self.t.u32, len]);
                let mut elems = Vec::with_capacity(count);
                for i in lo..hi {
                    elems.push(self.m.const_u32(dword_at(i)));
                }
                let init = self.m.composite(arr, &elems);
                let ptr_arr = self.m.ty(Type::Pointer(PRIVATE, arr));
                let var = self.m.variable_init(ptr_arr, PRIVATE, init);
                self.interface.push(var);
                let elem_ptr = self.m.ty(Type::Pointer(PRIVATE, self.t.u32));
                Some((var, elem_ptr, lo as u32, count as u32))
            } else {
                None
            };
            self.code_var = Some(built);
            built
        };
        let Some((var, elem_ptr, base_word, count)) = pool else {
            return Ok(self.m.const_u32(0));
        };
        let u = self.t.u32;
        let k2 = self.m.const_u32(2);
        let idx = self.bin(op::SHIFT_RIGHT_LOGICAL, u, byte_off, k2);
        let rel = if base_word == 0 {
            idx
        } else {
            let kb = self.m.const_u32(base_word);
            self.bin(op::I_SUB, u, idx, kb)
        };
        let last = self.m.const_u32(count - 1);
        let cnt = self.m.const_u32(count);
        let ok = self.bin(op::U_LESS_THAN, self.t.bool, rel, cnt);
        let safe = self.m.value(op::SELECT, u, &[ok, rel, last]);
        let ptr = self.m.value(op::ACCESS_CHAIN, elem_ptr, &[var, safe]);
        let loaded = self.m.value(op::LOAD, u, &[ptr]);
        let zero = self.m.const_u32(0);
        Ok(self.m.value(op::SELECT, u, &[ok, loaded, zero]))
    }

    /// Push constants: use identity user-data indexing when the layout fits
    /// within the stage's native push window, otherwise compact only the used
    /// dwords densely into `[push_base .. push_base + push_limit)`.
    fn declare_push(&mut self) {
        let limit = match self.native.stage {
            HwStage::Ms if self.mesh_compute.is_some() => mesh::GROUP_BASE,
            HwStage::Vs | HwStage::Ms => PIXEL_PUSH_BASE,
            HwStage::Ps => 32 - PIXEL_PUSH_BASE,
            HwStage::Cs => 32,
            _ => 32,
        };
        let raw_n = self
            .native
            .layout
            .iter()
            .filter(|e| e.sgprs > 0)
            .map(|e| u32::from(e.user_data) + e.sgprs)
            .max()
            .unwrap_or(0)
            .clamp(1, 64);
        self.push_limit = limit;
        self.push_compact = raw_n > limit;
        // owstamp:skip-begin owstamp:skip-v2-begin
        self.push_compact |= super::fast_part("v4");
        // owstamp:skip-end owstamp:skip-v2-end
        let n = if self.push_compact {
            self.push_base + limit
        } else {
            self.push_base + raw_n
        };
        let n = if self.mesh_compute.is_some() { 32 } else { n };
        self.push_dwords = n;
        let len = self.m.const_u32(n);
        let arr = self.m.declare(op::TYPE_ARRAY, &[self.t.u32, len]);
        self.m.decorate(arr, &[ARRAY_STRIDE, 4]);
        let st = self.m.declare(op::TYPE_STRUCT, &[arr]);
        self.m.decorate(st, &[BLOCK]);
        self.m.member_decorate(st, 0, &[OFFSET, 0]);
        let ptr = self.m.ty(Type::Pointer(PUSH_CONSTANT, st));
        self.push_var = self.m.variable(ptr, PUSH_CONSTANT);
        self.push_ptr = self.m.ty(Type::Pointer(PUSH_CONSTANT, self.t.u32));
        self.interface.push(self.push_var);
    }

    /// Map a shader `user_data` dword index to its push-constant slot (relative
    /// to `push_base`).
    fn push_slot(&mut self, index: u32) -> Result<u32, Why> {
        if !self.push_compact {
            if self.push_base + index >= self.push_dwords
                || (matches!(self.native.stage, HwStage::Vs | HwStage::Ms) && index >= self.push_limit)
            {
                return Err("a user-data dword past the push constants");
            }
            return Ok(index);
        }
        if let Some(&slot) = self.push_slots.get(&index) {
            return Ok(slot);
        }
        let next = self.push_slots.len() as u32;
        if next >= self.push_limit {
            return Err("a user-data dword past the push constants");
        }
        self.push_slots.insert(index, next);
        Ok(next)
    }

    /// User-data dword `index`, filled from `slot`/`dword` of the layout.
    fn user(&mut self, index: u32) -> Result<Id, Why> {
        let e = self
            .native
            .layout
            .iter()
            .find(|e| e.sgprs > 0 && index >= u32::from(e.user_data) && index < u32::from(e.user_data) + e.sgprs)
            .ok_or("a user-data dword no root parameter fills")?;
        let slot_index = self.push_slot(index)?;
        self.push.push(PushWord {
            index: slot_index,
            slot: e.slot,
            root: e.root,
            dword: index - u32::from(e.user_data),
            offset: e.table_offset_dwords,
        });
        if self.native.stage == HwStage::Cs && super::lean_compute() {
            return Ok(*self.push_reads[slot_index as usize].get_or_insert_with(|| self.m.id()));
        }
        // owstamp:skip-begin owstamp:skip-v2-begin
        if super::fast_part("locals") && (slot_index as usize) < self.push_reads.len() {
            return Ok(*self.push_reads[slot_index as usize].get_or_insert_with(|| self.m.id()));
        }
        // owstamp:skip-end owstamp:skip-v2-end
        let pointer = self.push_pointer(slot_index);
        Ok(self.m.value(op::LOAD, self.t.u32, &[pointer]))
    }

    // owstamp:skip-begin owstamp:skip-v2-begin
    /// Where the root buffer `e` is in set 1: the window's index (`part` 0)
    /// and the buffer's first byte in it (1). As dwords 2 and 3 of the root.
    fn root_window(&mut self, e: victory_shader::native::RootParam, part: u32) -> Result<Id, Why> {
        let key = 1 << 16 | u32::from(e.user_data) << 1 | part;
        let index = self.push_slot(key)?;
        self.push.push(PushWord {
            index,
            slot: e.slot,
            root: e.root,
            dword: 2 + part,
            offset: e.table_offset_dwords,
        });
        if (self.native.stage == HwStage::Cs && super::lean_compute())
            || (super::fast_part("locals") && (index as usize) < self.push_reads.len())
        {
            let id = *self.push_reads[index as usize].get_or_insert_with(|| self.m.id());
            return Ok(id);
        }
        let pointer = self.push_pointer(index);
        Ok(self.m.value(op::LOAD, self.t.u32, &[pointer]))
    }

    // owstamp:skip-end owstamp:skip-v2-end
    fn push_pointer(&mut self, index: u32) -> Id {
        let zero = self.m.const_u32(0);
        let slot = self.m.const_u32(self.push_base + index);
        self.m.value(op::ACCESS_CHAIN, self.push_ptr, &[self.push_var, zero, slot])
    }

    fn builtin(&mut self, which: u32, ty: Id) -> Id {
        if let Some(&(var, _)) = self.builtins.get(&which) {
            return var;
        }
        let ptr = self.m.ty(Type::Pointer(INPUT, ty));
        let var = self.m.variable(ptr, INPUT);
        self.m.decorate(var, &[BUILT_IN, which]);
        if self.native.stage == HwStage::Ps && (ty == self.t.u32 || ty == self.t.uvec4 || ty == self.t.uvec2 || ty == self.t.uvec3) {
            self.m.decorate(var, &[14]); // Flat (VUID-StandaloneSpirv-Flat-04744)
        }
        self.interface.push(var);
        self.builtins.insert(which, (var, ty));
        var
    }

    fn group_info_wave_index(&mut self, value: Value) -> Option<Val> {
        if !self.native.wave64 || !compute_value_fixes() {
            return None;
        }
        let reads_only_wave_index = self.p.blocks.iter().all(|block| {
            !block.phis.iter().any(|phi| phi.args.contains(&value))
                && block.insts.iter().filter(|inst| inst.reads.iter().any(|&(_, v)| v == value)).all(|inst| {
                    inst.name() == "s_and_b32" && matches!(&inst.fields, Fields::Sop { src, .. }
                        if src.iter().any(|operand| matches!(operand, Operand::Literal(0xfc0))))
                })
        });
        if !reads_only_wave_index {
            return None;
        }
        self.m.capability(61); // GroupNonUniform
        let subgroup = self.builtin(40, self.t.u32); // SubgroupId
        let index = self.m.value(op::LOAD, self.t.u32, &[subgroup]);
        let shift = self.m.const_u32(6);
        Some(Val::U32(self.bin(op::SHIFT_LEFT_LOGICAL, self.t.u32, index, shift)))
    }

    /// Values of the program's input registers, in the prologue.
    fn inputs(&mut self) -> Result<(), String> {
        let io_inputs: HashMap<Value, Input> = self.io.inputs.iter().copied().collect();
        for &(reg, v) in &self.p.inputs {
            if let Some(&(param, dword)) = self.params.get(&v) {
                if !self.live.vals.contains(&v) {
                    continue;
                }
                let e = self.native.layout[param];
                let index = u32::from(e.user_data) + dword;
                let val = match self.user(index) {
                    Ok(x) => Val::U32(x),
                    Err(why) => Val::Missing(why),
                };
                self.vals.insert(v, val);
                continue;
            }
            let val = match io_inputs.get(&v) {
                Some(Input::ThreadIdInGroup(c)) => {
                    let var = self.builtin(27, self.t.uvec3);
                    let all = self.m.value(op::LOAD, self.t.uvec3, &[var]);
                    Val::U32(self.m.value(op::COMPOSITE_EXTRACT, self.t.u32, &[all, u32::from(*c)]))
                }
                Some(Input::GroupId(c)) => {
                    let var = self.builtin(26, self.t.uvec3);
                    let all = self.m.value(op::LOAD, self.t.uvec3, &[var]);
                    Val::U32(self.m.value(op::COMPOSITE_EXTRACT, self.t.u32, &[all, u32::from(*c)]))
                }
                Some(Input::GroupInfo) if self.native.stage == HwStage::Cs => self.group_info_wave_index(v)
                    .unwrap_or(Val::Missing("a system value")),
                Some(&input) if self.native.stage != HwStage::Cs => self.stage_input(input),
                Some(_) => Val::Missing("a system value"),
                None => match reg {
                    Reg::S(c) if c == EXEC || c == EXEC + 1 => {
                        let lo_v = self.st.highs.get(&v).copied().unwrap_or(v);
                        if self.mask_as_data.contains(&lo_v) {
                            let (lo, hi) = self.entry_exec_ballot();
                            Val::U32(if c == EXEC { lo } else { hi })
                        } else {
                            Val::Missing("a lane mask")
                        }
                    }
                    // Uninitialized VGPRs read as zero (console compiler leaves
                    // unused channels or guarded-write precursors unwritten).
                    Reg::V(_) => Val::U32(self.m.const_u32(0)),
                    // SGPRs past what the hardware initializes (or parked scalar
                    // spill slots) hold undefined prior-wave garbage, so no
                    // program depends on them: read as zero, as VGPRs do.
                    Reg::S(c)
                        if (c <= 105 && self.io.initialized_sgprs.is_some_and(|k| c >= k))
                            || c >= PARKED =>
                    {
                        Val::U32(self.m.const_u32(0))
                    }
                    // Pixel SGPRs past the user data: PRIM_MASK (only ever
                    // moved to m0 for v_interp, which takes its attribute
                    // from the I/O pass instead). Zero folds the move away.
                    Reg::S(c)
                        if self.native.stage == HwStage::Ps
                            && c < VCC
                            && u32::from(c)
                                >= self
                                    .native
                                    .layout
                                    .iter()
                                    .filter(|e| e.sgprs > 0)
                                    .map(|e| u32::from(e.user_data) + e.sgprs)
                                    .max()
                                    .unwrap_or(0) =>
                    {
                        Val::U32(self.m.const_u32(0))
                    }
                    _ => Val::Missing("an undefined input register"),
                },
            };
            self.vals.insert(v, val);
        }
        Ok(())
    }

    // ---- values ----

    fn get(&mut self, v: Value) -> Result<Val, Why> {
        if self.phi_vars.contains_key(&v) {
            self.phis_read.insert(v);
        }
        self.get_quiet(v)
    }

    /// [`Self::get`] that does not count as a read of a join (a join's own
    /// incoming value).
    fn get_quiet(&mut self, v: Value) -> Result<Val, Why> {
        if self.flag_mode
            && self.cross.contains(&v)
            && !self.value_is_local(v)
        {
            if let Some(&why) = self.xmissing.get(&v) {
                return Ok(Val::Missing(why));
            }
            let kind = *self.xkind.get(&v).ok_or("a value of a block not lowered yet")?;
            let x = self.xload(v, kind);
            return Ok(if kind == 1 { Val::Bool(x) } else { Val::U32(x) });
        }
        if let Some(&value) = self.vals.get(&v) {
            return Ok(value);
        }
        if let Some(&float) = self.floats.get(&v) {
            // Materialize at the use. The first integer use may be in a
            // branch that does not dominate later uses.
            return Ok(Val::U32(self.as_u32(float)));
        }
        Err("a value read before it is written")
    }

    fn record_gap(&mut self, why: Why) -> bool {
        if let Some(gaps) = &mut self.gaps {
            gaps.insert(why.to_owned());
            true
        } else {
            false
        }
    }

    /// Read a previous register value solely to preserve untouched bits on a
    /// partial or guarded write. Missing/uninitialized entries (such as a pixel
    /// shader's initial barycentric VGPRs being reused for 16-bit writes)
    /// resolve to zero without recording a lowering gap.
    pub(super) fn old_u32_or_zero(&mut self, v: Value) -> Id {
        match self.get(v) {
            Ok(Val::U32(x)) => x,
            Ok(Val::Bool(b)) => {
                let (one, zero) = (self.m.const_u32(1), self.m.const_u32(0));
                self.m.value(op::SELECT, self.t.u32, &[b, one, zero])
            }
            Ok(Val::Missing(_)) | Err(_) => self.m.const_u32(0),
        }
    }

    fn u32_of(&mut self, v: Value) -> Result<Id, Why> {
        match self.get(v)? {
            Val::U32(x) => Ok(x),
            Val::Bool(b) => {
                let (one, zero) = (self.m.const_u32(1), self.m.const_u32(0));
                Ok(self.m.value(op::SELECT, self.t.u32, &[b, one, zero]))
            }
            Val::Missing(why) => {
                if self.record_gap(why) {
                    Ok(self.m.const_u32(0))
                } else {
                    Err(why)
                }
            }
        }
    }

    fn f32_of(&mut self, v: Value) -> Result<Id, Why> {
        let here = !self.flag_mode || self.value_is_local(v);
        if here && let Some(&f) = self.floats.get(&v) {
            return Ok(f);
        }
        let x = self.u32_of(v)?;
        Ok(self.as_float(x))
    }

    fn value_is_local(&self, v: Value) -> bool {
        // owstamp:skip-begin
        if let Some(layout) = &self.layout {
            return self.def_block.get(&v).is_none_or(|&b| b == self.cur || layout.dominates(b, self.cur));
        }
        // owstamp:skip-end
        self.def_block.get(&v).is_none_or(|&block| {
            block == self.cur || self.flag_fallthrough.contains(&block)
        })
    }

    fn as_float(&mut self, x: Id) -> Id {
        let key = (self.m.cur_label, x);
        if let Some(&f) = self.as_float_cache.get(&key) {
            return f;
        }
        let f = self.m.value(op::BITCAST, self.t.f32, &[x]);
        self.as_float_cache.insert(key, f);
        f
    }

    fn as_u32(&mut self, f: Id) -> Id {
        let x = self.m.value(op::BITCAST, self.t.u32, &[f]);
        if self.native.stage == HwStage::Cs && super::prune_compute_cfg() {
            self.as_float_cache.insert((self.m.cur_label, x), f);
        }
        // owstamp:skip-begin owstamp:skip-v2-begin
        if super::fast_part("locals") {
            self.as_float_cache.insert((self.m.cur_label, x), f);
        }
        // owstamp:skip-end owstamp:skip-v2-end
        x
    }

    // owstamp:skip-begin owstamp:skip-v2-begin
    pub(super) fn def_dominates(&self, def_b: usize, def_lbl: Id, def_top: bool) -> bool {
        def_lbl == self.m.cur_label
            || (def_top
                && def_b != self.cur
                && self.layout.as_ref().is_some_and(|l| l.dominates(def_b, self.cur)))
    }
    // owstamp:skip-end owstamp:skip-v2-end
    fn bin(&mut self, o: u16, ty: Id, a: Id, b: Id) -> Id {
        // owstamp:skip-begin owstamp:skip-v2-begin
        if super::fast_part("buf") {
            if ty == self.t.u32 {
                let ca = self.m.const_u32_val(a);
                let cb = self.m.const_u32_val(b);
                if let (Some(x), Some(y)) = (ca, cb) {
                    let folded = match o {
                        op::I_ADD => Some(x.wrapping_add(y)),
                        op::I_SUB => Some(x.wrapping_sub(y)),
                        op::I_MUL => Some(x.wrapping_mul(y)),
                        op::BITWISE_AND => Some(x & y),
                        op::BITWISE_OR => Some(x | y),
                        op::BITWISE_XOR => Some(x ^ y),
                        op::SHIFT_LEFT_LOGICAL if y < 32 => Some(x << y),
                        op::SHIFT_RIGHT_LOGICAL if y < 32 => Some(x >> y),
                        _ => None,
                    };
                    if let Some(v) = folded {
                        return self.m.const_u32(v);
                    }
                }
                match o {
                    op::I_ADD | op::BITWISE_OR => {
                        if ca == Some(0) { return b; }
                        if cb == Some(0) { return a; }
                        if o == op::BITWISE_OR && a == b { return a; }
                    }
                    op::BITWISE_XOR => {
                        if ca == Some(0) { return b; }
                        if cb == Some(0) { return a; }
                        if a == b { return self.m.const_u32(0); }
                    }
                    op::I_SUB => {
                        if cb == Some(0) { return a; }
                        if a == b { return self.m.const_u32(0); }
                    }
                    op::I_MUL => {
                        if ca == Some(0) || cb == Some(0) { return self.m.const_u32(0); }
                        if ca == Some(1) { return b; }
                        if cb == Some(1) { return a; }
                    }
                    op::SHIFT_LEFT_LOGICAL | op::SHIFT_RIGHT_LOGICAL | op::SHIFT_RIGHT_ARITHMETIC => {
                        if cb == Some(0) { return a; }
                    }
                    op::BITWISE_AND => {
                        if ca == Some(0) || cb == Some(0) { return self.m.const_u32(0); }
                        if ca == Some(u32::MAX) { return b; }
                        if cb == Some(u32::MAX) { return a; }
                        if a == b { return a; }
                    }
                    _ => {}
                }
            } else if ty == self.t.bool {
                let t = self.m.const_bool(true);
                let f = self.m.const_bool(false);
                match o {
                    op::LOGICAL_AND => {
                        if a == f || b == f { return f; }
                        if a == t { return b; }
                        if b == t || a == b { return a; }
                    }
                    op::LOGICAL_OR => {
                        if a == t || b == t { return t; }
                        if a == f { return b; }
                        if b == f || a == b { return a; }
                    }
                    op::U_LESS_THAN_EQUAL => {
                        if a == b { return t; }
                        if let (Some(x), Some(y)) = (self.m.const_u32_val(a), self.m.const_u32_val(b)) {
                            return self.m.const_bool(x <= y);
                        }
                    }
                    op::U_LESS_THAN => {
                        if a == b { return f; }
                        if let (Some(x), Some(y)) = (self.m.const_u32_val(a), self.m.const_u32_val(b)) {
                            return self.m.const_bool(x < y);
                        }
                    }
                    op::U_GREATER_THAN_EQUAL => {
                        if a == b { return t; }
                        if let (Some(x), Some(y)) = (self.m.const_u32_val(a), self.m.const_u32_val(b)) {
                            return self.m.const_bool(x >= y);
                        }
                    }
                    op::U_GREATER_THAN => {
                        if a == b { return f; }
                        if let (Some(x), Some(y)) = (self.m.const_u32_val(a), self.m.const_u32_val(b)) {
                            return self.m.const_bool(x > y);
                        }
                    }
                    op::I_EQUAL => {
                        if a == b { return t; }
                        if let (Some(x), Some(y)) = (self.m.const_u32_val(a), self.m.const_u32_val(b)) {
                            return self.m.const_bool(x == y);
                        }
                    }
                    op::I_NOT_EQUAL => {
                        if a == b { return f; }
                        if let (Some(x), Some(y)) = (self.m.const_u32_val(a), self.m.const_u32_val(b)) {
                            return self.m.const_bool(x != y);
                        }
                    }
                    _ => {}
                }
            }
        }
        // owstamp:skip-end owstamp:skip-v2-end
        self.m.value(o, ty, &[a, b])
    }

    fn operand(&mut self, inst: &Inst, op: &Operand) -> Result<Id, Why> {
        match *op {
            Operand::Scalar { code: NULL, .. } => Ok(self.m.const_u32(0)),
            Operand::Scalar { code, .. } => {
                let v = inst.read(Reg::S(code)).ok_or("an unread operand")?;
                self.u32_of(v)
            }
            Operand::Vector { reg, .. } => {
                let v = inst.read(Reg::V(reg)).ok_or("an unread operand")?;
                self.u32_of(v)
            }
            Operand::Const(253) => {
                let v = inst.read(Reg::Scc).ok_or("SCC")?;
                self.u32_of(v)
            }
            Operand::Const(c) => inline(c).map(|x| self.m.const_u32(x)).ok_or("a special operand"),
            Operand::Literal(x) => Ok(self.m.const_u32(x)),
            Operand::Attr { .. } => Err("an attribute operand"),
        }
    }

    fn valu(inst: &Inst) -> &victory_shader::gfx10::Valu {
        let Fields::Valu(v) = &inst.fields else { unreachable!() };
        v
    }

    fn src(&mut self, inst: &Inst, k: usize) -> Result<Id, Why> {
        let v = Self::valu(inst);
        if v.abs >> k & 1 != 0 || v.neg >> k & 1 != 0 {
            return Err("integer operand modifiers");
        }
        let mut x = if k == 0 && self.dpp_src0.is_some() {
            self.dpp_src0.unwrap()
        } else {
            let op = *v.src.get(k).ok_or("a missing operand")?;
            self.operand(inst, &op)?
        };
        if let Some(sd) = v.sdwa
            && let Some(&sel) = sd.src_sel.get(k)
            && sel < 6
        {
            x = self.sdwa_extract(x, sel, sd.sext >> k & 1 != 0);
        }
        Ok(x)
    }

    fn fsrc(&mut self, inst: &Inst, k: usize) -> Result<Id, Why> {
        let v = Self::valu(inst);
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let sd_sel = v.sdwa.and_then(|sd| {
            let sel = *sd.src_sel.get(k)?;
            (sel < 6).then_some((sel, sd.sext >> k & 1 != 0))
        });
        let mut f = if k == 0 && self.dpp_src0.is_some() {
            let x = self.dpp_src0.unwrap();
            self.as_float(x)
        } else if let Some((sel, sext)) = sd_sel {
            let x = self.operand(inst, &op)?;
            let x = self.sdwa_extract(x, sel, sext);
            self.as_float(x)
        } else {
            match op {
                Operand::Vector { reg, .. } => {
                    let val = inst.read(Reg::V(reg)).ok_or("an unread operand")?;
                    self.f32_of(val)?
                }
                Operand::Scalar { code, .. } if code != NULL => {
                    let val = inst.read(Reg::S(code)).ok_or("an unread operand")?;
                    self.f32_of(val)?
                }
                Operand::Const(c @ 128..=208) | Operand::Const(c @ 240..=248) => {
                    let bits = inline(c).ok_or("a special operand")?;
                    let ty = self.t.f32;
                    self.m.constant(ty, u64::from(bits))
                }
                Operand::Literal(x) => {
                    let ty = self.t.f32;
                    self.m.constant(ty, u64::from(x))
                }
                _ => {
                    let x = self.operand(inst, &op)?;
                    self.as_float(x)
                }
            }
        };
        if v.abs >> k & 1 != 0 {
            f = self.m.ext(self.t.f32, glsl::FABS, &[f]);
        }
        if v.neg >> k & 1 != 0 {
            f = self.m.value(op::F_NEGATE, self.t.f32, &[f]);
        }
        Ok(f)
    }

    pub(super) fn f16_operand(&mut self, inst: &Inst, op: &Operand) -> Result<Id, Why> {
        match *op {
            Operand::Const(c @ 240..=248) => Ok(self.m.const_u32(inline_f16(c))),
            _ => self.operand(inst, op),
        }
    }

    pub(super) fn half_src(&mut self, inst: &Inst, k: usize) -> Result<Id, Why> {
        let v = Self::valu(inst);
        let x = if k == 0 && self.dpp_src0.is_some() {
            self.dpp_src0.unwrap()
        } else {
            let op = *v.src.get(k).ok_or("a missing operand")?;
            self.f16_operand(inst, &op)?
        };
        let high = if let Some(sd) = v.sdwa {
            match sd.src_sel.get(k).copied() {
                Some(5) => true,
                Some(4 | 6) | None => false,
                Some(sel) => return Ok(self.sdwa_extract(x, sel, sd.sext >> k & 1 != 0)),
            }
        } else {
            v.opsel >> k & 1 != 0
        };
        let (off, k16) = (self.m.const_u32(if high { 16 } else { 0 }), self.m.const_u32(16));
        Ok(self.m.value(op::BIT_FIELD_U_EXTRACT, self.t.u32, &[x, off, k16]))
    }

    pub(super) fn half_fsrc(&mut self, inst: &Inst, k: usize) -> Result<Id, Why> {
        let v = Self::valu(inst);
        // owstamp:skip-begin owstamp:skip-v2-begin
        if super::fast_part("locals") && v.sdwa.is_none() {
            let raw = if k == 0 && self.dpp_src0.is_some() {
                self.dpp_src0.unwrap()
            } else {
                let op = *v.src.get(k).ok_or("a missing operand")?;
                self.f16_operand(inst, &op)?
            };
            let high = u32::from(v.opsel >> k & 1);
            let pair = self.unpack_half_cached(raw);
            let mut f = self.m.value(op::COMPOSITE_EXTRACT, self.t.f32, &[pair, high]);
            if v.abs >> k & 1 != 0 {
                f = self.m.ext(self.t.f32, glsl::FABS, &[f]);
            }
            if v.neg >> k & 1 != 0 {
                f = self.m.value(op::F_NEGATE, self.t.f32, &[f]);
            }
            return Ok(f);
        }
        // owstamp:skip-end owstamp:skip-v2-end
        let h = self.half_src(inst, k)?;
        let fvec2 = self.m.vec(self.t.f32, 2);
        let pair = self.m.ext(fvec2, glsl::UNPACK_HALF_2X16, &[h]);
        let mut f = self.m.value(op::COMPOSITE_EXTRACT, self.t.f32, &[pair, 0]);
        if v.abs >> k & 1 != 0 {
            f = self.m.ext(self.t.f32, glsl::FABS, &[f]);
        }
        if v.neg >> k & 1 != 0 {
            f = self.m.value(op::F_NEGATE, self.t.f32, &[f]);
        }
        Ok(f)
    }

    // owstamp:skip-begin owstamp:skip-v2-begin
    pub(super) fn unpack_half_cached(&mut self, raw: Id) -> Id {
        let key = (self.m.cur_label, raw);
        if let Some(&pair) = self.unpack_half_cache.get(&key) {
            return pair;
        }
        let fvec2 = self.m.vec(self.t.f32, 2);
        let pair = self.m.ext(fvec2, glsl::UNPACK_HALF_2X16, &[raw]);
        self.unpack_half_cache.insert(key, pair);
        pair
    }
    // owstamp:skip-end owstamp:skip-v2-end
    pub(super) fn sdwa_extract(&mut self, x: Id, sel: u8, sext: bool) -> Id {
        let (width, at) = if sel < 4 {
            (8u32, 8 * u32::from(sel))
        } else {
            (16, 16 * u32::from(sel - 4))
        };
        let (ka, kw) = (self.m.const_u32(at), self.m.const_u32(width));
        let o = if sext { op::BIT_FIELD_S_EXTRACT } else { op::BIT_FIELD_U_EXTRACT };
        self.m.value(o, self.t.u32, &[x, ka, kw])
    }

    fn sdwa_place(&mut self, inst: &Inst, reg: Reg, x: Id) -> Id {
        let Fields::Valu(v) = &inst.fields else { return x };
        let Some(sd) = v.sdwa else { return x };
        if sd.dst_sel >= 6 {
            return x;
        }
        let u = self.t.u32;
        let (width, at) = if sd.dst_sel < 4 {
            (8u32, 8 * u32::from(sd.dst_sel))
        } else {
            (16, 16 * u32::from(sd.dst_sel - 4))
        };
        match sd.dst_unused {
            1 => {
                // Sign-extend above the field, zeros below.
                let left = self.m.const_u32(32 - width);
                let t = self.bin(op::SHIFT_LEFT_LOGICAL, u, x, left);
                let right = self.m.const_u32(32 - width - at);
                self.bin(op::SHIFT_RIGHT_ARITHMETIC, u, t, right)
            }
            2 => {
                // Preserve untouched bits of destination VGPR.
                let old = inst
                    .read(reg)
                    .map(|o| self.old_u32_or_zero(o))
                    .unwrap_or_else(|| self.m.const_u32(0));
                let (ka, kw) = (self.m.const_u32(at), self.m.const_u32(width));
                self.m.value(op::BIT_FIELD_INSERT, u, &[old, x, ka, kw])
            }
            _ => {
                // Pad with zeros.
                let zero = self.m.const_u32(0);
                let (ka, kw) = (self.m.const_u32(at), self.m.const_u32(width));
                self.m.value(op::BIT_FIELD_INSERT, u, &[zero, x, ka, kw])
            }
        }
    }

    pub(super) fn entry_exec_ballot(&mut self) -> (Id, Id) {
        if self.native.stage == HwStage::Ms {
            let all = self.m.const_u32(u32::MAX);
            return (all, all);
        }
        if let Some(xy) = self.entry_exec {
            return xy;
        }
        let t = self.m.const_bool(true);
        let xy = self.ballot_mask(t);
        self.entry_exec = Some(xy);
        xy
    }

    pub(super) fn ballot64(&mut self, cond: Id) -> (Id, Id) {
        self.m.capability(61); // GroupNonUniform
        self.m.capability(64); // GroupNonUniformBallot
        let scope = self.m.const_u32(3); // Subgroup
        let b = self.m.value(op::GROUP_NON_UNIFORM_BALLOT, self.t.uvec4, &[scope, cond]);
        let lo = self.m.value(op::COMPOSITE_EXTRACT, self.t.u32, &[b, 0]);
        let hi = self.m.value(op::COMPOSITE_EXTRACT, self.t.u32, &[b, 1]);
        (lo, hi)
    }

    // owstamp:skip-begin owstamp:skip-v2-begin
    /// True when a console wave32 compute shader has a workgroup of at most 32
    /// threads: on Polaris/GCN wave64 (and on RDNA wave32), the entire workgroup
    /// always fits inside a single host subgroup (`lanes 0..threads-1 <= 31`,
    /// never spanning a second 32-lane half), so ballots, `v_readfirstlane_b32`,
    /// `v_readlane_b32`, and subgroup reductions stay uniform in SGPRs.
    pub(super) fn single_wave32_cs(&self) -> bool {
        if !super::fast_part("wave32") || self.native.wave64 || self.native.stage != HwStage::Cs {
            return false;
        }
        match &self.native.io {
            StageIo::Cs(cs) => {
                let n = cs.threads[0]
                    .saturating_mul(cs.threads[1])
                    .saturating_mul(cs.threads[2]);
                n > 0 && n <= 32
            }
            _ => false,
        }
    }

    // owstamp:skip-end owstamp:skip-v2-end
    /// Wave-width-aware ballot: 64-bit `(lo, hi)` for wave64, or the calling
    /// lane's 32-lane half `(lo, 0)` for wave32 running on wave64 hardware.
    pub(super) fn ballot_mask(&mut self, cond: Id) -> (Id, Id) {
        let (b0, b1) = self.ballot64(cond);
        if self.native.wave64 {
            (b0, b1)
        // owstamp:skip-begin owstamp:skip-v2-begin
        } else if self.single_wave32_cs() {
            (b0, self.m.const_u32(0))
        // owstamp:skip-end owstamp:skip-v2-end
        } else {
            let lane = self.subgroup_lane();
            let k32 = self.m.const_u32(32);
            let in_lo = self.bin(op::U_LESS_THAN, self.t.bool, lane, k32);
            let lo = self.m.value(op::SELECT, self.t.u32, &[in_lo, b0, b1]);
            (lo, self.m.const_u32(0))
        }
    }

    /// Extract this console lane's bit from a numeric mask `(lo, hi)`.
    pub(super) fn lane_bit(&mut self, lo: Id, hi: Option<Id>) -> Id {
        let u = self.t.u32;
        let bt = self.t.bool;
        let lane = self.subgroup_lane();
        let k31 = self.m.const_u32(31);
        let k1 = self.m.const_u32(1);
        let zero = self.m.const_u32(0);
        let word = match hi {
            Some(h) if self.native.wave64 => {
                let k32 = self.m.const_u32(32);
                let in_lo = self.bin(op::U_LESS_THAN, bt, lane, k32);
                self.m.value(op::SELECT, u, &[in_lo, lo, h])
            }
            _ => lo,
        };
        // owstamp:skip-begin owstamp:skip-v2-begin
        let bit = if self.single_wave32_cs() {
            lane
        } else {
        // owstamp:skip-end owstamp:skip-v2-end
        let bit = self.bin(op::BITWISE_AND, u, lane, k31);
        // owstamp:skip-begin owstamp:skip-v2-begin
            bit
        };
        // owstamp:skip-end owstamp:skip-v2-end
        let shifted = self.bin(op::SHIFT_RIGHT_LOGICAL, u, word, bit);
        let masked = self.bin(op::BITWISE_AND, u, shifted, k1);
        self.bin(op::I_NOT_EQUAL, bt, masked, zero)
    }

    pub(super) fn write_half(&mut self, inst: &Inst, x: Id, guard: Option<Id>) -> Result<(), Why> {
        let v = Self::valu(inst);
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a 16-bit result outside a VGPR");
        };
        let mut high = v.opsel >> 3 & 1 != 0;
        let mut keep = true;
        if let Some(sd) = v.sdwa {
            match (sd.dst_sel, sd.dst_unused) {
                (4, 2) => {}
                (5, 2) => high = true,
                (4 | 6, _) => keep = false,
                (5, _) => (high, keep) = (true, false),
                _ => return Err("an SDWA destination of a 16-bit operation"),
            }
        }
        let base = if keep {
            inst.read(Reg::V(reg))
                .map(|o| self.old_u32_or_zero(o))
                .unwrap_or_else(|| self.m.const_u32(0))
        } else {
            self.m.const_u32(0)
        };
        let (off, k16) = (self.m.const_u32(if high { 16 } else { 0 }), self.m.const_u32(16));
        let r = self.m.value(op::BIT_FIELD_INSERT, self.t.u32, &[base, x, off, k16]);
        self.write(inst, Reg::V(reg), r, guard)
    }

    /// The guard of vector instruction `i` of block `b`, as a bool.
    fn guard(&mut self, b: usize, i: usize) -> Result<Option<Id>, Why> {
        match self.st.guards[b][i] {
            None => Ok(None),
            Some(g) => {
                let id = self.boolean(g)?;
                Ok((id != self.m.const_bool(true)).then_some(id))
            }
        }
    }

    fn write(&mut self, inst: &Inst, reg: Reg, x: Id, guard: Option<Id>) -> Result<(), Why> {
        let Some(new) = inst.write(reg) else { return Ok(()) };
        // owstamp:skip-begin
        let guard = guard.filter(|_| !self.whole.contains(&new));
        // owstamp:skip-end
        let x = match (guard, reg) {
            (Some(g), Reg::V(_)) => {
                let old = match inst.read(reg) {
                    Some(o) => self.old_u32_or_zero(o),
                    None => self.m.const_u32(0),
                };
                self.m.value(op::SELECT, self.t.u32, &[g, x, old])
            }
            _ => x,
        };
        self.vals.insert(new, Val::U32(x));
        Ok(())
    }

    fn write_f(&mut self, inst: &Inst, f: Id, guard: Option<Id>) -> Result<(), Why> {
        let v = Self::valu(inst);
        // owstamp:skip-begin
        let guard = guard.filter(|_| {
            !matches!(v.dst, Some(Operand::Vector { reg, .. })
                if inst.write(Reg::V(reg)).is_some_and(|w| self.whole.contains(&w)))
        });
        // owstamp:skip-end
        let mut f = f;
        if v.omod != 0 {
            let k = [1.0f32, 2.0, 4.0, 0.5][usize::from(v.omod)];
            let c = self.m.const_f32(k);
            f = self.bin(op::F_MUL, self.t.f32, f, c);
        }
        if v.clamp {
            let (z, o) = (self.m.const_f32(0.0), self.m.const_f32(1.0));
            f = self.m.ext(self.t.f32, glsl::FCLAMP, &[f, z, o]);
        }
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a float result outside a VGPR");
        };
        if self.native.stage == HwStage::Cs && super::prune_compute_cfg()
            && guard.is_none() && v.sdwa.is_none_or(|sd| sd.dst_sel >= 6)
        {
            // Arithmetic consumers use the float directly. Integer uses and
            // spills still receive the exact register bits through get_quiet.
            if let Some(new) = inst.write(Reg::V(reg)) {
                self.floats.insert(new, f);
            }
            return Ok(());
        }
        // owstamp:skip-begin owstamp:skip-v2-begin
        if super::fast_part("locals")
            && guard.is_none() && v.sdwa.is_none_or(|sd| sd.dst_sel >= 6)
        {
            if let Some(new) = inst.write(Reg::V(reg)) {
                self.floats.insert(new, f);
            }
            return Ok(());
        }
        // owstamp:skip-end owstamp:skip-v2-end
        let x = self.as_u32(f);
        let placed = self.sdwa_place(inst, Reg::V(reg), x);
        self.write(inst, Reg::V(reg), placed, guard)?;
        if guard.is_none()
            && v.sdwa.is_none_or(|sd| sd.dst_sel >= 6)
            && let Some(new) = inst.write(Reg::V(reg))
        {
            self.floats.insert(new, f);
        }
        Ok(())
    }

    fn write_i(&mut self, inst: &Inst, x: Id, guard: Option<Id>) -> Result<(), Why> {
        let v = Self::valu(inst);
        if v.clamp || v.omod != 0 {
            return Err("integer output modifiers");
        }
        match v.dst {
            Some(Operand::Vector { reg, .. }) => {
                let placed = self.sdwa_place(inst, Reg::V(reg), x);
                self.write(inst, Reg::V(reg), placed, guard)
            }
            Some(Operand::Scalar { code, .. }) => self.write(inst, Reg::S(code), x, None),
            _ => Err("a result without a register"),
        }
    }

    // ---- lane booleans ----

    fn boolean(&mut self, b: Bool) -> Result<Id, Why> {
        if b == Bool::TRUE || b == Bool::FALSE {
            return Ok(self.m.const_bool(b == Bool::TRUE));
        }
        if let Some(&v) = self.bools.get(&(self.node, b)) {
            return Ok(v);
        }
        // owstamp:skip-begin owstamp:skip-v2-begin
        if crate::programs::v4() {
            let (atom, lo, hi) = self.choices.bools().node(b).expect("not a constant");
            let v = if let Some((f, l, h)) = self.choices.choice(b) {
                let a = self.boolean(f)?;
                self.either(a, l, h)?
            } else {
                let a = self.atom(atom)?;
                self.either(a, lo, hi)?
            };
            self.bools.insert((self.node, b), v);
            return Ok(v);
        }
        // owstamp:skip-end owstamp:skip-v2-end
        let (atom, lo, hi) = self.st.bools.node(b).expect("not a constant");
        // owstamp:skip-begin owstamp:skip-v2-begin
        if !self.known_atoms.is_empty() {
            let cur_block = if self.cur != cfg::NONE {
                self.cur
            } else if let Some(Kind::Block(bk)) = self.g.nodes.get(self.node).map(|n| n.kind) {
                bk
            } else {
                cfg::NONE
            };
            if let Some(&known) = self.known_atoms.get(cur_block).and_then(|m| m.get(&atom)) {
                let v = self.boolean(if known { hi } else { lo })?;
                self.bools.insert((self.node, b), v);
                return Ok(v);
            }
        }
        // owstamp:skip-end owstamp:skip-v2-end
        let a = self.atom(atom)?;
        let bt = self.t.bool;
        let v = if a == self.m.const_bool(true) {
            self.boolean(hi)?
        } else if a == self.m.const_bool(false) {
            self.boolean(lo)?
        } else {
            match (lo, hi) {
                (Bool::FALSE, Bool::TRUE) => a,
                (Bool::TRUE, Bool::FALSE) => self.m.value(op::LOGICAL_NOT, bt, &[a]),
                (Bool::FALSE, h) => {
                    let h = self.boolean(h)?;
                    self.bin(op::LOGICAL_AND, bt, a, h)
                }
                (l, Bool::TRUE) => {
                    let l = self.boolean(l)?;
                    self.bin(op::LOGICAL_OR, bt, a, l)
                }
                // owstamp:skip-begin
                (l, h) if super::v2_part("bools") => self.either(a, l, h)?,
                // owstamp:skip-end
                (l, h) => {
                    let l = self.boolean(l)?;
                    let h = self.boolean(h)?;
                    self.m.value(op::SELECT, bt, &[a, h, l])
                }
            }
        };
        self.bools.insert((self.node, b), v);
        Ok(v)
    }

    // owstamp:skip-begin
    /// `h` where `a` holds, `l` where it does not, in operations on whole
    /// masks: a select makes AMD's compiler move them to a VGPR and back.
    fn either(&mut self, a: Id, l: Bool, h: Bool) -> Result<Id, Why> {
        let (lo, hi) = (self.boolean(l)?, self.boolean(h)?);
        let (bt, yes, no) = (self.t.bool, self.m.const_bool(true), self.m.const_bool(false));
        // owstamp:skip-v2-begin
        if crate::programs::v4() {
            if lo == hi || a == no {
                return Ok(lo);
            }
            if a == yes {
                return Ok(hi);
            }
            if lo == yes && hi == no {
                return Ok(self.m.value(op::LOGICAL_NOT, bt, &[a]));
            }
            if lo == no && hi == yes {
                return Ok(a);
            }
            if lo == yes || hi == no || lo != no && hi != yes && self.choices.bools().always(h, l) {
                let not = self.m.value(op::LOGICAL_NOT, bt, &[a]);
                let low = if lo == yes { not } else { self.bin(op::LOGICAL_AND, bt, not, lo) };
                return Ok(if hi == no { low } else { self.bin(op::LOGICAL_OR, bt, low, hi) });
            }
            let high = if hi == yes { a } else { self.bin(op::LOGICAL_AND, bt, a, hi) };
            if lo == no {
                return Ok(high);
            }
            let low = if hi == yes || self.choices.bools().always(l, h) {
                lo
            } else {
                let not = self.m.value(op::LOGICAL_NOT, bt, &[a]);
                self.bin(op::LOGICAL_AND, bt, not, lo)
            };
            return Ok(self.bin(op::LOGICAL_OR, bt, low, high));
        }
        // owstamp:skip-v2-end
        if lo == hi {
            return Ok(lo);
        }
        if lo == yes || hi == no || lo != no && hi != yes && self.st.bools.always(h, l) {
            let not = self.m.value(op::LOGICAL_NOT, bt, &[a]);
            let low = if lo == yes { not } else { self.bin(op::LOGICAL_AND, bt, not, lo) };
            return Ok(if hi == no { low } else { self.bin(op::LOGICAL_OR, bt, low, hi) });
        }
        let high = if hi == yes { a } else { self.bin(op::LOGICAL_AND, bt, a, hi) };
        if lo == no {
            return Ok(high);
        }
        let low = if hi == yes || self.st.bools.always(l, h) {
            lo
        } else {
            let not = self.m.value(op::LOGICAL_NOT, bt, &[a]);
            self.bin(op::LOGICAL_AND, bt, not, lo)
        };
        Ok(self.bin(op::LOGICAL_OR, bt, low, high))
    }

    // owstamp:skip-end
    fn atom(&mut self, atom: Atom) -> Result<Id, Why> {
        let r = match atom {
            Atom::Lane(v)
                if self.flag_mode
                    && self.cross_lane.contains(&v)
                    && !self.value_is_local(v) =>
            {
                if self.xvars.contains_key(&(v, 2)) {
                    Ok(self.xload(v, 2))
                } else {
                    Err(self.lane_fail.get(&v).copied().unwrap_or("a lane mask from a carry"))
                }
            }
            Atom::Lane(v) => self
                .lane_bits
                .get(&v)
                .copied()
                .ok_or_else(|| self.lane_fail.get(&v).copied().unwrap_or("a lane mask from a carry")),
            Atom::Uniform(v) => match self.get(v)? {
                Val::Bool(x) => Ok(x),
                Val::U32(x) => {
                    let z = self.m.const_u32(0);
                    Ok(self.bin(op::I_NOT_EQUAL, self.t.bool, x, z))
                }
                Val::Missing(w) => Err(w),
            },
            Atom::Phi(id)
                if self.flag_mode
                    && self.cross_mask.contains(&id)
                    && !self.value_is_local(id) =>
            {
                self.masks_read.insert(id);
                if self.xvars.contains_key(&(id, 3)) {
                    Ok(self.xload(id, 3))
                } else {
                    Err("a lane-mask join of a block not lowered yet")
                }
            }
            Atom::Phi(id) => {
                self.masks_read.insert(id);
                self.mask_loads.get(&id).copied().ok_or("a lane-mask join without a phi")
            }
            Atom::Quad(_) => Ok(self.m.const_bool(true)),
            Atom::Opaque(v, h) => {
                match self.u32_of(v) {
                    Ok(lo) => {
                        // The high dword written beside the low one, else the
                        // one the atom names (halves written apart).
                        let hi = if self.native.wave64 {
                            match self.high_of.get(&v).copied().or((h != v).then_some(h)) {
                                Some(hv) => Some(self.u32_of(hv)?),
                                None => Some(self.m.const_u32(0)),
                            }
                        } else {
                            None
                        };
                        Ok(self.lane_bit(lo, hi))
                    }
                    Err(why) => {
                        if self.st.active.contains(&v)
                            && let Some(&m) = self.st.masks.get(&v)
                        {
                            self.boolean(m)
                        } else {
                            Err(why)
                        }
                    }
                }
            }
            Atom::Constant(k) => {
                if k == 0 {
                    Ok(self.m.const_bool(false))
                } else if (self.native.wave64 && k == u64::MAX)
                    || (!self.native.wave64 && (k as u32) == u32::MAX)
                {
                    Ok(self.m.const_bool(true))
                } else {
                    let lo = self.m.const_u32(k as u32);
                    let hi = self.native.wave64.then(|| self.m.const_u32((k >> 32) as u32));
                    Ok(self.lane_bit(lo, hi))
                }
            }
        };
        match r {
            Ok(id) => Ok(id),
            Err(why) if self.record_gap(why) => Ok(self.m.const_bool(false)),
            Err(why) => Err(why),
        }
    }
}

/// Low-dword values of lane masks that are read as numeric data (ballot,
/// bitcount, mbcnt, shifts, general ALU, opaque mask bit tests, etc.), closed
/// backwards across scalar phis and non-active mask ops.
fn collect_masks_as_data(native: &NativeProgram, p: &Program, st: &Structured, repair_gaps: bool) -> HashSet<Value> {
    let lo_of = |v: Value| -> Value { st.highs.get(&v).copied().unwrap_or(v) };
    let is_mask_op = |inst: &Inst| -> bool {
        let n = inst.name();
        if matches!(
            n,
            "s_mov_b64"
                | "s_and_b64"
                | "s_or_b64"
                | "s_xor_b64"
                | "s_andn2_b64"
                | "s_orn2_b64"
                | "s_nand_b64"
                | "s_nor_b64"
                | "s_xnor_b64"
                | "s_not_b64"
                | "s_cselect_b64"
                | "s_wqm_b64"
        ) || n.ends_with("_saveexec_b64")
            || n.ends_with("_wrexec_b64")
            || n.ends_with("_saveexec_b32")
            || n.ends_with("_wrexec_b32")
        {
            return true;
        }
        if !native.wave64
            && matches!(
                n,
                "s_mov_b32"
                    | "s_and_b32"
                    | "s_or_b32"
                    | "s_xor_b32"
                    | "s_andn2_b32"
                    | "s_orn2_b32"
                    | "s_nand_b32"
                    | "s_nor_b32"
                    | "s_xnor_b32"
                    | "s_not_b32"
                    | "s_cselect_b32"
                    | "s_wqm_b32"
            )
            && inst.writes.iter().any(|&(_, w)| st.masks.contains_key(&w))
        {
            return true;
        }
        false
    };
    let mut need: HashSet<Value> = HashSet::new();
    // Seed any mask values referenced inside `Atom::Opaque(v)` in the structured boolean table.
    let mut visited_bools: HashSet<Bool> = HashSet::new();
    let mut visit_bool = |root: Bool, need: &mut HashSet<Value>| {
        let mut stack = vec![root];
        while let Some(b) = stack.pop() {
            if b == Bool::TRUE || b == Bool::FALSE || !visited_bools.insert(b) {
                continue;
            }
            if let Some((atom, lo, hi)) = st.bools.node(b) {
                if let Atom::Opaque(v, h) = atom {
                    need.insert(lo_of(v));
                    need.insert(lo_of(h));
                }
                stack.push(lo);
                stack.push(hi);
            }
        }
    };
    for &m in st.masks.values() {
        visit_bool(m, &mut need);
    }
    for ms in st.phi_masks.values() {
        for &m in ms {
            visit_bool(m, &mut need);
        }
    }
    for gs in &st.guards {
        for g in gs.iter().flatten() {
            visit_bool(*g, &mut need);
        }
    }
    for exit in &st.exits {
        if let LaneExit::Branch { when, .. } = *exit {
            visit_bool(when, &mut need);
        }
    }

    for block in &p.blocks {
        for inst in &block.insts {
            // Branches (s_cbranch_vccz/nz, s_cbranch_execz/nz, etc.) lower from
            // `st.exits` as per-lane booleans, never reading numeric mask bits.
            if matches!(inst.fields, Fields::Sopp { .. }) {
                continue;
            }
            let n = inst.name();
            if is_mask_op(inst) {
                continue;
            }
            // Instructions that read a lane mask strictly as a per-lane bool.
            let bool_mask_reg = match &inst.fields {
                Fields::Valu(v)
                    if n == "v_cndmask_b32"
                        || matches!(n, "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32") =>
                {
                    match v.src.get(2) {
                        Some(Operand::Scalar { code, .. }) => Some(*code),
                        _ => Some(VCC),
                    }
                }
                _ => None,
            };
            for &(reg, v) in &inst.reads {
                if let Reg::S(c) = reg {
                    if c == EXEC || c == EXEC + 1 {
                        // Implicit EXEC reads of VALU/memory/etc. are lane guards, not data;
                        // explicit EXEC operands (e.g. v_mbcnt, s_bcnt1) ARE data.
                        let explicit = match &inst.fields {
                            Fields::Sop { src, .. } => src.iter().any(|o| matches!(o, Operand::Scalar { code, .. } if *code == c || *code + 1 == c)),
                            Fields::Valu(v) => v.src.iter().any(|o| matches!(o, Operand::Scalar { code, .. } if *code == c || *code + 1 == c)),
                            _ => false,
                        };
                        if !explicit {
                            continue;
                        }
                    }
                    if let Some(bc) = bool_mask_reg
                        && (c == bc || c == bc + 1)
                    {
                        continue;
                    }
                    need.insert(lo_of(v));
                }
            }
        }
    }
    if repair_gaps {
        let used_scc: HashSet<_> = p.blocks.iter().flat_map(|block| {
            let phis = block.phis.iter().filter(|p| p.reg == Reg::Scc).flat_map(|p| p.args.iter().copied());
            let insts = block.insts.iter().filter_map(|i| i.read(Reg::Scc));
            phis.chain(insts)
        }).collect();
        for inst in p.blocks.iter().flat_map(|block| &block.insts) {
            if is_mask_op(inst) && inst.write(Reg::Scc).is_some_and(|v| used_scc.contains(&v)) {
                need.extend(inst.writes.iter().filter_map(|&(reg, value)| {
                    matches!(reg, Reg::S(_)).then(|| lo_of(value))
                }));
            }
        }
    }
    // Propagate backwards across all scalar phis and non-active mask ops.
    let mut changed = true;
    while changed {
        changed = false;
        for block in &p.blocks {
            for phi in &block.phis {
                if matches!(phi.reg, Reg::S(_)) && need.contains(&lo_of(phi.value)) {
                    for &arg in &phi.args {
                        if need.insert(lo_of(arg)) {
                            changed = true;
                        }
                    }
                }
            }
            for inst in &block.insts {
                if !is_mask_op(inst) {
                    continue;
                }
                let writes_needed = inst.writes.iter().any(|&(_, w)| {
                    let lo = lo_of(w);
                    need.contains(&lo) && !st.active.contains(&lo)
                });
                if writes_needed {
                    for &(reg, r) in &inst.reads {
                        if matches!(reg, Reg::S(_)) && need.insert(lo_of(r)) {
                            changed = true;
                        }
                    }
                }
            }
        }
    }
    need.retain(|v| st.masks.contains_key(v));
    need
}

// owstamp:skip-begin
/// Whether a console wave32 program may run as one 64-lane host wave instead
/// of two halves that share it: it only ever asks its wave for reductions and
/// for a first lane, whose answers no program can tie to a wave width. Then
/// what the wave agrees on is one value for the host wave too, and the host
/// compiler can keep it in an SGPR, as the console does.
fn one_wave(
    native: &NativeProgram,
    p: &Program,
    waves: &victory_shader::emit::wave_sections::Plan,
    mask_as_data: &HashSet<Value>,
) -> bool {
    use victory_shader::emit::wave_sections::Shape;
    !native.wave64
        && matches!(native.stage, HwStage::Ps | HwStage::Cs)
        && mask_as_data.is_empty()
        && waves.kept == 0
        && !waves.values.values().any(|s| matches!(s, Shape::Prefix(..) | Shape::Other))
        && p.blocks.iter().enumerate().all(|(b, block)| {
            block.insts.iter().enumerate().all(|(i, inst)| {
                let n = inst.name();
                waves.steps.contains(&(b, i))
                    || !(matches!(&inst.fields, Fields::Valu(v) if v.dpp.is_some())
                        || ["v_permlane", "v_readlane", "v_writelane", "v_mbcnt", "ds_swizzle", "ds_bpermute",
                            "ds_permute", "ds_append", "ds_consume", "ds_ordered", "s_get_waveid"]
                            .iter()
                            .any(|s| n.starts_with(s)))
            })
        })
}

/// The values the legacy multiplies of `p` are made of, back through the
/// instructions that hand an infinity on, and all that images return.
fn factors(p: &Program) -> (HashSet<Value>, HashSet<Value>) {
    let mut made: HashMap<Value, Vec<Value>> = HashMap::new();
    let mut samples = HashSet::new();
    let mut open: Vec<Value> = Vec::new();
    for block in &p.blocks {
        for phi in &block.phis {
            made.insert(phi.value, phi.args.clone());
        }
        for inst in &block.insts {
            let n = inst.name();
            let from = || inst.reads.iter().filter(|r| matches!(r.0, Reg::V(_) | Reg::S(_))).map(|r| r.1);
            match &inst.fields {
                Fields::Image { .. } => samples.extend(inst.writes.iter().map(|w| w.1)),
                Fields::Valu(v) => {
                    if n.contains("_legacy_") && (n.starts_with("v_m") || n.starts_with("v_fmac")) {
                        open.extend(from());
                    }
                    let passes = ["v_mul_", "v_add_f", "v_sub_f", "v_subrev_f", "v_fma", "v_mad", "v_mac", "v_mov_b32",
                        "v_cndmask", "v_max", "v_min", "v_med3_f", "v_sqrt", "v_readfirstlane"]
                        .iter()
                        .any(|s| n.starts_with(s));
                    if passes && !v.clamp {
                        for w in &inst.writes {
                            made.insert(w.1, from().collect());
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let mut multiplied = HashSet::new();
    while let Some(v) = open.pop() {
        if multiplied.insert(v)
            && let Some(from) = made.get(&v)
        {
            open.extend(from);
        }
    }
    (multiplied, samples)
}
// owstamp:skip-v2-begin
/// Forward bound analysis for `finite()` (`OLDWOLF_SPIRV_FAST`):
/// `pos_finite` holds float SSA values guaranteed finite and `>= 1e-20` (never
/// NaN, never `<= 0.0` or `-0.0`), so `v_rcp` is always finite and needs no
/// clamp. Only `v_max_f32` against a finite constant `>= 1e-20` (and plain
/// non-negated moves of such values) enters the set.
fn float_pos_finite(p: &Program) -> HashSet<Value> {
    let mut pos_finite: HashSet<Value> = HashSet::new();
    let const_f32 = |v: &victory_shader::gfx10::Valu, k: usize| -> Option<f32> {
        let bits = match v.src.get(k)? {
            Operand::Literal(x) => *x,
            Operand::Const(c @ 128..=208) | Operand::Const(c @ 240..=248) => inline(*c)?,
            _ => return None,
        };
        let mut f = f32::from_bits(bits);
        if v.abs >> k & 1 != 0 {
            f = f.abs();
        }
        if v.neg >> k & 1 != 0 {
            f = -f;
        }
        Some(f)
    };
    let is_pf_const = |v: &victory_shader::gfx10::Valu, k: usize| -> bool {
        const_f32(v, k).is_some_and(|f| f.is_finite() && f >= 1.0e-20)
    };
    let is_pf_src = |inst: &Inst, v: &victory_shader::gfx10::Valu, k: usize, pf: &HashSet<Value>| -> bool {
        if is_pf_const(v, k) {
            return true;
        }
        if v.neg >> k & 1 != 0 {
            return false;
        }
        match v.src.get(k) {
            Some(&Operand::Vector { reg, .. }) => inst.read(Reg::V(reg)).is_some_and(|x| pf.contains(&x)),
            Some(&Operand::Scalar { code, .. }) if code != NULL => {
                inst.read(Reg::S(code)).is_some_and(|x| pf.contains(&x))
            }
            _ => false,
        }
    };
    for _ in 0..2 {
        let mut changed = false;
        for block in &p.blocks {
            for inst in &block.insts {
                let Fields::Valu(v) = &inst.fields else { continue };
                if v.sdwa.is_some() || v.dpp.is_some() || v.omod != 0 {
                    continue;
                }
                let Some(Operand::Vector { reg, .. }) = v.dst else { continue };
                let Some(w) = inst.write(Reg::V(reg)) else { continue };
                let is_pf = match inst.name() {
                    "v_mov_b32" => is_pf_src(inst, v, 0, &pos_finite),
                    // IEEE maxNum(x, c) with finite c >= 1e-20 returns c on NaN
                    // and max(x, c) >= c otherwise (never NaN, never <= 0 / -0.0).
                    "v_max_f32" => is_pf_const(v, 0) || is_pf_const(v, 1),
                    _ => false,
                };
                if is_pf {
                    changed |= pos_finite.insert(w);
                }
            }
        }
        if !changed {
            break;
        }
    }
    pos_finite
}

/// Evaluates whether BDD `b` simplifies to a constant under `known`.
pub(super) fn eval_bdd_known(
    bools: &victory_shader::structure::Bools,
    b: Bool,
    known: &HashMap<Atom, bool>,
) -> Option<bool> {
    if b == Bool::TRUE {
        return Some(true);
    }
    if b == Bool::FALSE {
        return Some(false);
    }
    let (atom, lo, hi) = bools.node(b)?;
    if let Some(&val) = known.get(&atom) {
        return eval_bdd_known(bools, if val { hi } else { lo }, known);
    }
    None
}

/// Forward dataflow intersection of dominating branch facts (`Atom -> bool`):
/// if every reachable path into IR block `b` satisfies `atom == val`, then
/// evaluating any BDD inside `b` can substitute `val` directly, collapsing
/// redundant `OpLogicalAnd`/`OpLogicalNot` chains and shortening SGPR live
/// ranges of early `v_cmp` masks.
fn compute_known_atoms(
    st: &Structured,
    succ: &[Vec<usize>],
    forest: &cfg::Forest,
) -> Vec<HashMap<Atom, bool>> {
    fn implies(
        bools: &victory_shader::structure::Bools,
        root: Bool,
        want: bool,
        out: &mut HashMap<Atom, bool>,
    ) {
        let mut cur = root;
        while cur != Bool::TRUE && cur != Bool::FALSE {
            let Some((atom, lo, hi)) = bools.node(cur) else { break };
            let track = !matches!(atom, Atom::Quad(_) | Atom::Constant(_));
            if want {
                if lo == Bool::FALSE {
                    if track {
                        out.entry(atom).or_insert(true);
                    }
                    cur = hi;
                } else if hi == Bool::FALSE {
                    if track {
                        out.entry(atom).or_insert(false);
                    }
                    cur = lo;
                } else {
                    break;
                }
            } else if lo == Bool::TRUE {
                if track {
                    out.entry(atom).or_insert(true);
                }
                cur = hi;
            } else if hi == Bool::TRUE {
                if track {
                    out.entry(atom).or_insert(false);
                }
                cur = lo;
            } else {
                break;
            }
        }
    }

    let n = succ.len();
    let mut facts: Vec<Option<HashMap<Atom, bool>>> = vec![None; n];
    if n == 0 || !forest.reached.first().copied().unwrap_or(false) {
        return Vec::new();
    }
    facts[0] = Some(HashMap::new());
    let mut work = vec![0usize];
    let mut queued = vec![false; n];
    queued[0] = true;
    while let Some(q) = work.pop() {
        queued[q] = false;
        let Some(base) = facts[q].clone() else { continue };
        let branch = match st.exits[q] {
            LaneExit::Branch { when, taken, not_taken } if taken != not_taken => {
                Some((when, taken, not_taken))
            }
            _ => None,
        };
        for &t in &succ[q] {
            if !forest.reached.get(t).copied().unwrap_or(false) {
                continue;
            }
            let mut edge = base.clone();
            if let Some((when, taken, not_taken)) = branch {
                if t == taken {
                    implies(&st.bools, when, true, &mut edge);
                } else if t == not_taken {
                    implies(&st.bools, when, false, &mut edge);
                }
            }
            match &mut facts[t] {
                slot @ None => {
                    *slot = Some(edge);
                    if !queued[t] {
                        queued[t] = true;
                        work.push(t);
                    }
                }
                Some(cur) => {
                    let before = cur.len();
                    cur.retain(|k, v| edge.get(k) == Some(v));
                    if cur.len() < before && !queued[t] {
                        queued[t] = true;
                        work.push(t);
                    }
                }
            }
        }
    }
    facts.into_iter().map(|f| f.unwrap_or_default()).collect()
}
// owstamp:skip-v2-end

/// Takes the register values no lane reads out of `p` (`structure::demand`).
#[allow(clippy::too_many_arguments)]
fn thin(
    native: &NativeProgram,
    p: &Program,
    st: &Structured,
    res: &Resources,
    reached: &[bool],
    mask_as_data: &HashSet<Value>,
    high_of: &HashMap<Value, Value>,
    mut live: Liveness,
    waves: &victory_shader::emit::wave_sections::Plan,
    out: &mut Option<Program>,
) -> (Liveness, HashSet<Value>) {
    use victory_shader::emit::wave_sections::Shape;
    use victory_shader::structure::demand;
    // Read in ways the pass does not see: every lane.
    let mut fixed: Vec<Value> = res.scalar.iter().flat_map(|(_, a)| [a.dynamic, a.dynamic2]).flatten().collect();
    fixed.extend(waves.values.values().filter_map(|&s| match s {
        Shape::Value(v) | Shape::Masked(v, ..) | Shape::Active(_, v, ..) | Shape::Prefix(_, v, ..) => Some(v),
        // owstamp:skip-v2-begin
        Shape::ActiveHalf(v, ..) => Some(v),
        Shape::SumF64(lo, ..) => Some(lo),
        // owstamp:skip-v2-end
        Shape::K(_) | Shape::Other => None,
    }));
    // owstamp:skip-v2-begin
    fixed.extend(waves.values.values().filter_map(|&s| match s {
        Shape::SumF64(_, hi, ..) => Some(hi),
        _ => None,
    }));
    // owstamp:skip-v2-end
    let mut st = st.clone();
    let mut whole = HashSet::new();
    // What the values gone were made of can now be idle too.
    for _ in 0..2 {
        let Some((q, found)) = demand::thin(p, &mut st, &live.insts, &fixed) else { break };
        if std::env::var_os("OLDWOLF_SPIRV_TIME").is_some() {
            eprintln!("spirv thin: whole {} reads {} joins {}", found.whole.len(), found.reads, found.joins);
        }
        whole = found.whole;
        live = Liveness::compute(native, &q, &st, res, reached, mask_as_data, high_of);
        *out = Some(q);
    }
    (live, whole)
}

/// The values addresses and descriptors are made of.
fn read_by_resources(res: &Resources) -> Vec<Value> {
    let mut all: Vec<Value> = res.scalar.iter().flat_map(|(_, a)| [a.dynamic, a.dynamic2]).flatten().collect();
    let mut stack: Vec<&Source> = res.descriptors.iter().map(|d| &d.source).collect();
    while let Some(s) = stack.pop() {
        match s {
            Source::Built { address, .. } => all.extend([address.dynamic, address.dynamic2].into_iter().flatten()),
            Source::Select { scc, args } => {
                all.push(*scc);
                stack.extend(args.iter());
            }
            Source::Lanes { mask, args } => {
                all.push(*mask);
                stack.extend(args.iter());
            }
            Source::Phi { args, .. } => stack.extend(args.iter()),
            Source::LanePhi { args, .. } => stack.extend(args.iter().flatten()),
            Source::Loaded { .. } | Source::Fetched { .. } | Source::Constant(_) => {}
        }
    }
    all
}

// owstamp:skip-end
struct Liveness {
    vals: HashSet<Value>,
    phi_masks: HashSet<Value>,
    insts: Vec<Vec<bool>>,
}

impl Liveness {
    fn compute(
        native: &NativeProgram,
        p: &Program,
        st: &Structured,
        res: &Resources,
        reached: &[bool],
        mask_as_data: &HashSet<Value>,
        high_of: &HashMap<Value, Value>,
    ) -> Self {
        let mut def_inst: HashMap<Value, (usize, usize)> = HashMap::new();
        let mut def_phi: HashMap<Value, (usize, usize)> = HashMap::new();
        let mut insts: Vec<Vec<bool>> = Vec::with_capacity(p.blocks.len());
        for (b, block) in p.blocks.iter().enumerate() {
            insts.push(vec![false; block.insts.len()]);
            if !reached.get(b).copied().unwrap_or(false) {
                continue;
            }
            for (k, phi) in block.phis.iter().enumerate() {
                def_phi.insert(phi.value, (b, k));
            }
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, w) in &inst.writes {
                    def_inst.insert(w, (b, i));
                }
            }
        }
        let site_scalar: HashMap<Site, [Option<Value>; 2]> = res
            .scalar
            .iter()
            .filter_map(|&(site, a)| a.has_dynamic().then_some((site, [a.dynamic, a.dynamic2])))
            .collect();
        let site_scalar_non_mem: HashSet<Site> = res
            .scalar
            .iter()
            .filter_map(|&(site, a)| (a.param != victory_shader::resource::MEMORY).then_some(site))
            .collect();
        let bvh_mem_sites: HashSet<Site> = res
            .bvh
            .iter()
            .filter_map(|&(site, nodes)| {
                matches!(nodes, victory_shader::resource::BvhNodes::Memory { .. }).then_some(site)
            })
            .collect();

        let mut vals: HashSet<Value> = HashSet::new();
        let mut lanes: HashSet<Value> = HashSet::new();
        let mut phi_masks: HashSet<Value> = HashSet::new();
        let mut seen_bools: HashSet<Bool> = HashSet::new();

        let mut val_work: Vec<Value> = Vec::new();
        let mut lane_work: Vec<Value> = Vec::new();
        let mut phi_mask_work: Vec<Value> = Vec::new();
        let mut inst_work: Vec<(usize, usize)> = Vec::new();

        let mark_val = |v: Value, vals: &mut HashSet<Value>, work: &mut Vec<Value>| {
            if vals.insert(v) {
                work.push(v);
            }
        };
        let mut mark_bool = |root: Bool,
                             vals: &mut HashSet<Value>,
                             val_work: &mut Vec<Value>,
                             lanes: &mut HashSet<Value>,
                             lane_work: &mut Vec<Value>,
                             phi_masks: &mut HashSet<Value>,
                             phi_mask_work: &mut Vec<Value>| {
            let mut stack = vec![root];
            while let Some(b) = stack.pop() {
                if b == Bool::TRUE || b == Bool::FALSE || !seen_bools.insert(b) {
                    continue;
                }
                if let Some((atom, lo, hi)) = st.bools.node(b) {
                    match atom {
                        Atom::Lane(v) => {
                            if lanes.insert(v) {
                                lane_work.push(v);
                            }
                        }
                        Atom::Uniform(v) => mark_val(v, vals, val_work),
                        Atom::Phi(v) => {
                            if phi_masks.insert(v) {
                                phi_mask_work.push(v);
                            }
                        }
                        Atom::Opaque(v, h) => {
                            mark_val(v, vals, val_work);
                            if let Some(hv) = high_of.get(&v).copied().or((h != v).then_some(h)) {
                                mark_val(hv, vals, val_work);
                            }
                        }
                        Atom::Quad(_) | Atom::Constant(_) => {}
                    }
                    stack.push(lo);
                    stack.push(hi);
                }
            }
        };

        // Roots 1: branches and side-effecting instructions in reached blocks.
        for (b, block) in p.blocks.iter().enumerate() {
            if !reached.get(b).copied().unwrap_or(false) {
                continue;
            }
            if let LaneExit::Branch { when, .. } = st.exits[b] {
                mark_bool(when, &mut vals, &mut val_work, &mut lanes, &mut lane_work, &mut phi_masks, &mut phi_mask_work);
            }
            for (i, inst) in block.insts.iter().enumerate() {
                let n = inst.name();
                let is_root = match &inst.fields {
                    Fields::Exp { .. } | Fields::Image { .. } => true,
                    Fields::Sopp { .. } => matches!(n, "s_barrier" | "s_sendmsg"),
                    Fields::Buffer { .. } | Fields::Flat { .. } => true,
                    Fields::Ds { .. } => {
                        !n.starts_with("ds_read") && !matches!(n, "ds_swizzle_b32" | "ds_bpermute_b32" | "ds_nop")
                    }
                    Fields::Smem { .. } => !n.contains("_load_"),
                    Fields::Sop { .. } | Fields::Valu(_) | Fields::Vintrp { .. } => false,
                };
                if is_root && !insts[b][i] {
                    insts[b][i] = true;
                    inst_work.push((b, i));
                }
            }
        }

        // Roots 2: descriptor sources (including join stores evaluated in store_joins).
        for d in &res.descriptors {
            let mut stack = vec![&d.source];
            while let Some(s) = stack.pop() {
                match s {
                    Source::Loaded { load, .. } | Source::Fetched { load, .. } => {
                        if let Some(&pair) = site_scalar.get(load) {
                            for v in pair.into_iter().flatten() {
                                mark_val(v, &mut vals, &mut val_work);
                            }
                        }
                    }
                    Source::Built { address, .. } => {
                        for v in [address.dynamic, address.dynamic2].into_iter().flatten() {
                            mark_val(v, &mut vals, &mut val_work);
                        }
                    }
                    Source::Select { scc, args } => {
                        mark_val(*scc, &mut vals, &mut val_work);
                        stack.extend(args.iter());
                    }
                    Source::Lanes { mask, args } => {
                        if let Some(&m) = st.masks.get(mask) {
                            mark_bool(m, &mut vals, &mut val_work, &mut lanes, &mut lane_work, &mut phi_masks, &mut phi_mask_work);
                        } else {
                            mark_val(*mask, &mut vals, &mut val_work);
                        }
                        stack.extend(args.iter());
                    }
                    Source::Phi { args, .. } => stack.extend(args.iter()),
                    Source::LanePhi { args, .. } => stack.extend(args.iter().flatten()),
                    Source::Constant(_) => {}
                }
            }
        }

        // Fixed-point backward propagation.
        while !inst_work.is_empty() || !val_work.is_empty() || !lane_work.is_empty() || !phi_mask_work.is_empty() {
            while let Some((b, i)) = inst_work.pop() {
                if let Some(g) = st.guards[b][i] {
                    mark_bool(g, &mut vals, &mut val_work, &mut lanes, &mut lane_work, &mut phi_masks, &mut phi_mask_work);
                }
                if let Some(&pair) = site_scalar.get(&(b, i)) {
                    for v in pair.into_iter().flatten() {
                        mark_val(v, &mut vals, &mut val_work);
                    }
                }
                let inst = &p.blocks[b].insts[i];
                let n = inst.name();
                // If any live write of this instruction is materialized from st.active, its mask Bool is live.
                for &(_, w) in &inst.writes {
                    let lo = st.highs.get(&w).copied().unwrap_or(w);
                    if mask_as_data.contains(&lo)
                        && let Some(&m) = st.masks.get(&lo)
                    {
                        mark_bool(m, &mut vals, &mut val_work, &mut lanes, &mut lane_work, &mut phi_masks, &mut phi_mask_work);
                    }
                }
                let bool_mask_reg = match &inst.fields {
                    Fields::Valu(v)
                        if n == "v_cndmask_b32"
                            || matches!(n, "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32") =>
                    {
                        match v.src.get(2) {
                            Some(Operand::Scalar { code, .. }) => Some(*code),
                            _ => Some(VCC),
                        }
                    }
                    _ => None,
                };
                let skip_s_range = |c: u8, op: &Operand| -> bool {
                    matches!(*op, Operand::Scalar { code, dwords } if c >= code && c < code.saturating_add(dwords))
                };
                for &(reg, v) in &inst.reads {
                    if let Reg::S(c) = reg {
                        // Tracked resource/sampler/base descriptor SGPRs are resolved via
                        // `res.descriptors` / `res.scalar`, never read as raw register words
                        // (except `image_bvh*_intersect_ray` with `BvhNodes::Memory` and raw
                        // `MEMORY` scalar loads, which read the 64-bit base from `rsrc`/`base`).
                        let skip_desc = match &inst.fields {
                            Fields::Image { rsrc, sampler, .. } => {
                                (!bvh_mem_sites.contains(&(b, i)) && skip_s_range(c, rsrc))
                                    || sampler.as_ref().is_some_and(|s| skip_s_range(c, s))
                            }
                            Fields::Buffer { rsrc, .. } => skip_s_range(c, rsrc),
                            Fields::Smem { base, .. } => {
                                (n.starts_with("s_buffer_") || site_scalar_non_mem.contains(&(b, i)))
                                    && skip_s_range(c, base)
                            }
                            _ => false,
                        };
                        if skip_desc {
                            continue;
                        }
                        if c == EXEC || c == EXEC + 1 {
                            let explicit = match &inst.fields {
                                Fields::Sop { src, .. } => src.iter().any(|o| matches!(o, Operand::Scalar { code, .. } if *code == c || *code + 1 == c)),
                                Fields::Valu(v) => v.src.iter().any(|o| matches!(o, Operand::Scalar { code, .. } if *code == c || *code + 1 == c)),
                                _ => false,
                            };
                            if !explicit {
                                continue;
                            }
                        }
                        if let Some(bc) = bool_mask_reg
                            && (c == bc || c == bc + 1)
                            && let Some(&m) = st.masks.get(&v)
                        {
                            mark_bool(m, &mut vals, &mut val_work, &mut lanes, &mut lane_work, &mut phi_masks, &mut phi_mask_work);
                            continue;
                        }
                    }
                    mark_val(v, &mut vals, &mut val_work);
                    let lo = st.highs.get(&v).copied().unwrap_or(v);
                    if mask_as_data.contains(&lo)
                        && let Some(&m) = st.masks.get(&lo)
                    {
                        mark_bool(m, &mut vals, &mut val_work, &mut lanes, &mut lane_work, &mut phi_masks, &mut phi_mask_work);
                    }
                }
                // Wave64 64-bit mask ops read both lo/hi pairs; keep unused warning off for native.
                let _ = native;
            }
            while let Some(v) = val_work.pop() {
                if let Some(&(b, i)) = def_inst.get(&v)
                    && !insts[b][i]
                {
                    insts[b][i] = true;
                    inst_work.push((b, i));
                }
                if let Some(&(b, k)) = def_phi.get(&v) {
                    let block = &p.blocks[b];
                    let phi = &block.phis[k];
                    for (n, &q) in block.preds.iter().enumerate() {
                        if reached.get(q).copied().unwrap_or(false) {
                            mark_val(phi.args[n], &mut vals, &mut val_work);
                        }
                    }
                }
            }
            while let Some(v) = lane_work.pop() {
                if let Some(&(b, i)) = def_inst.get(&v)
                    && !insts[b][i]
                {
                    insts[b][i] = true;
                    inst_work.push((b, i));
                }
            }
            while let Some(v) = phi_mask_work.pop() {
                if let Some(&(b, _)) = def_phi.get(&v)
                    && let Some(bits) = st.phi_masks.get(&v)
                {
                    for (n, &q) in p.blocks[b].preds.iter().enumerate() {
                        if reached.get(q).copied().unwrap_or(false) {
                            mark_bool(bits[n], &mut vals, &mut val_work, &mut lanes, &mut lane_work, &mut phi_masks, &mut phi_mask_work);
                        }
                    }
                }
            }
        }

        Self { vals, phi_masks, insts }
    }
}


/// Prune back-edges and redundant per-instruction guards of proven waterfall
/// loops (both single-block and nested outer/inner loops) whose compares fold
/// to `true` under `waterfall_flatten`.
/// Runs before `cfg::forest`, `cfg::structure`, and `Liveness::compute` so both
/// structured mode and flag mode eliminate dead `OpLoopMerge`, compares, and
/// `v_readfirstlane_b32` uniformly.
fn prune_waterfall_exits(p: &Program, st: &mut Structured, res: &Resources) {
    if res.waterfall.compares.is_empty() {
        return;
    }
    let mut all_wf_lane_vals: Vec<Value> = Vec::new();
    let mut wf_blocks: HashSet<usize> = HashSet::new();
    for &(wb, wi) in &res.waterfall.compares {
        wf_blocks.insert(wb);
        for &(_, w) in &p.blocks[wb].insts[wi].writes {
            if !all_wf_lane_vals.contains(&w) {
                all_wf_lane_vals.push(w);
            }
        }
    }
    // Map each Atom::Phi Value to a canonical representative among phis in the
    // same block with identical `phi_masks` (e.g. `s_andn2_wrexec_b64` updating
    // both `EXEC` and its saved mask pair with the exact same incoming booleans).
    let mut phi_rep: HashMap<Value, Value> = HashMap::new();
    for block in &p.blocks {
        let mut by_edges: Vec<(&[Bool], Value)> = Vec::new();
        for phi in &block.phis {
            if let Some(edges) = st.phi_masks.get(&phi.value) {
                if let Some(&(_, rep)) = by_edges.iter().find(|&&(e, _)| e == edges.as_slice()) {
                    phi_rep.insert(phi.value, rep);
                } else {
                    by_edges.push((edges.as_slice(), phi.value));
                    phi_rep.insert(phi.value, phi.value);
                }
            }
        }
    }
    fn eval(
        bools: &victory_shader::structure::Bools,
        b: Bool,
        trues: &[Value],
        phi_rep: &HashMap<Value, Value>,
        assigned: &mut Vec<(Value, bool)>,
        memo: &mut HashMap<Bool, Option<bool>>,
    ) -> Option<bool> {
        if b == Bool::TRUE {
            return Some(true);
        }
        if b == Bool::FALSE {
            return Some(false);
        }
        if assigned.is_empty()
            && let Some(&cached) = memo.get(&b)
        {
            return cached;
        }
        let ans = if let Some((atom, lo, hi)) = bools.node(b) {
            match atom {
                Atom::Lane(v) if trues.contains(&v) => eval(bools, hi, trues, phi_rep, assigned, memo),
                Atom::Phi(v) => {
                    let rep = phi_rep.get(&v).copied().unwrap_or(v);
                    if let Some(&(_, val)) = assigned.iter().find(|&&(k, _)| k == rep) {
                        eval(bools, if val { hi } else { lo }, trues, phi_rep, assigned, memo)
                    } else if assigned.len() < 4 && phi_rep.values().filter(|&&r| r == rep).count() > 1 {
                        assigned.push((rep, false));
                        let l = eval(bools, lo, trues, phi_rep, assigned, memo);
                        assigned.pop();
                        assigned.push((rep, true));
                        let r = eval(bools, hi, trues, phi_rep, assigned, memo);
                        assigned.pop();
                        match (l, r) {
                            (Some(lv), Some(rv)) if lv == rv => Some(lv),
                            _ => None,
                        }
                    } else {
                        match (
                            eval(bools, lo, trues, phi_rep, assigned, memo),
                            eval(bools, hi, trues, phi_rep, assigned, memo),
                        ) {
                            (Some(l), Some(r)) if l == r => Some(l),
                            _ => None,
                        }
                    }
                }
                _ => match (
                    eval(bools, lo, trues, phi_rep, assigned, memo),
                    eval(bools, hi, trues, phi_rep, assigned, memo),
                ) {
                    (Some(l), Some(r)) if l == r => Some(l),
                    _ => None,
                },
            }
        } else {
            None
        };
        if assigned.is_empty() {
            memo.insert(b, ans);
        }
        ans
    }
    let mut memo = HashMap::new();
    let mut assigned = Vec::new();
    for b in 0..p.blocks.len() {
        if let LaneExit::Branch { when, taken, not_taken } = st.exits[b] {
            let touches_wf = wf_blocks.contains(&b)
                || wf_blocks.contains(&taken)
                || wf_blocks.contains(&not_taken);
            if touches_wf
                && let Some(dir) = eval(&st.bools, when, &all_wf_lane_vals, &phi_rep, &mut assigned, &mut memo)
            {
                st.exits[b] = LaneExit::Jump(if dir { taken } else { not_taken });
            }
        }
        if wf_blocks.contains(&b) {
            for slot in &mut st.guards[b] {
                if let Some(g) = *slot
                    && eval(&st.bools, g, &all_wf_lane_vals, &phi_rep, &mut assigned, &mut memo) == Some(true)
                {
                    *slot = None;
                }
            }
        }
    }
}

pub(crate) fn compute_value_fixes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_COMPUTE_VALUE_FIXES").is_none_or(|v| v != "0"))
}

pub(crate) fn d16_int_fix() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_D16_INT_FIX").is_none_or(|v| v != "0"))
}
