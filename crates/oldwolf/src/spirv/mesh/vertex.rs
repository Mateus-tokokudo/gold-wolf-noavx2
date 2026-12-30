use std::collections::{HashMap, HashSet};

use anyhow::{Context, Result, bail, ensure};
use victory_shader::{
    gfx10::{self, Fields, Operand},
    io::{Input, Io},
    ir::{EXEC, Exit, Inst, Program, Reg, Value},
    native::{NativeProgram, RootType, StageIo},
    resource::{Address, Resources, Role, Site, Source},
};

// owstamp:skip-begin
#[path = "../../spirv_mesh/copies.rs"]
pub mod copies;
#[path = "../../spirv_mesh/census.rs"]
pub mod census;
// owstamp:skip-end
/// A pure 32-bit shift/mask/add expression of one root-constant dword.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConstExpr {
    pub slot: u8,
    pub dword: u32,
    pub rshift: u8,
    pub mask: u32,
    pub lshift: u8,
    pub add: u32,
}

impl ConstExpr {
    pub fn eval(self, word: u32) -> u32 {
        (((word >> self.rshift) & self.mask) << self.lshift).wrapping_add(self.add)
    }
}

/// How the runtime locates a buffer descriptor used by a mesh shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshDescriptor {
    /// Descriptor at `root.table_at(slot) + byte_offset`.
    Table { slot: u8, byte_offset: u32 },
    /// Descriptor at `heaps[0] + byte_offset`.
    Heap { byte_offset: u32 },
    /// Descriptor at `base + expr.eval(root_const) + byte_offset`, where
    /// `base` is `heaps[0]` when `heap` is true, else `root.table_at(table_slot)`.
    Indexed {
        table_slot: u8,
        heap: bool,
        expr: ConstExpr,
        byte_offset: u32,
    },
}

/// GPU-produced meshlet list read by a mesh shader (`list[base + group] & entry_mask`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ListSource {
    pub descriptor: MeshDescriptor,
    pub base_elem: Option<ConstExpr>,
    pub base_const: u32,
    pub entry_mask: u32,
}

/// How a mesh shader maps its hardware group index to a meshlet index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshSelection {
    /// `meshlet_id = group`.
    Direct,
    /// `meshlet_id = group % meshlet_count` (instanced meshlets).
    DirectMod,
    /// Always reads `list[base + group] & entry_mask`.
    List(ListSource),
    /// Uses `list` when `((root_const & flag_mask) != 0) == list_when_nonzero`,
    /// otherwise `Direct` (or `DirectMod` when `direct_mod` is true).
    FlaggedList {
        flag_slot: u8,
        flag_dword: u32,
        flag_mask: u32,
        list_when_nonzero: bool,
        direct_mod: bool,
        list: ListSource,
    },
    // owstamp:skip-begin
    /// Groups can hold several copies of one small meshlet.
    Copies(copies::Copies),
    // owstamp:skip-end
}

/// Proven topology and group-selection metadata for a lowered mesh vertex shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeshMeta {
    pub topology: MeshDescriptor,
    pub selection: MeshSelection,
}

/// Keep the console's vertex calculations and bypass the NGG allocation
/// and triangle export. In indexed replay the cache supplies both the
/// valid vertex lanes and the primitive stream.
pub(in crate::spirv) fn vertex_only(native: &mut NativeProgram) -> Result<()> {
    let StageIo::Ms(mesh) = &native.io else {
        bail!("missing mesh I/O")
    };
    ensure!(
        native.wave64
            && mesh.threads == 128
            && mesh.max_vertices == 128
            && mesh.max_primitives == 128
            && mesh.topology == 2
            && mesh.lds_bytes == 0,
        "mesh needs a different workgroup layout"
    );
    ensure!(
        mesh.outputs.iter().all(|output| output.param & 0x80 == 0),
        "per-primitive mesh parameter"
    );
    let patched = native.patched_code();
    let insts = gfx10::decode(&patched)?;
    let mut starts = super::packed::sources(&insts);
    let cut = starts
        .next()
        .context("unqualified packed triangle source")?;
    ensure!(
        starts.next().is_none() && super::packed::bounds_exports(&insts) == 1,
        "multiple triangle producers or unqualified bounds"
    );

    let pos = insts
        .iter()
        .position(|inst| {
            inst.offset > cut
                && matches!(
                    inst.fields(true),
                    Fields::Exp {
                        target: 12,
                        src: [Some(_), Some(_), Some(_), Some(_)],
                        compr: false,
                        ..
                    }
                )
        })
        .context("missing complete vertex position export")?;
    let (first, tail) = insts[pos..].split_first().unwrap();
    let (end, params) = tail.split_last().context("missing vertex termination")?;
    ensure!(
        end.name() == Some("s_endpgm")
            && params.iter().all(|inst| match inst.fields(true) {
                Fields::Exp {
                    target: 13..=15 | 32..=63,
                    compr: false,
                    ..
                } => true,
                Fields::Exp { .. } => false,
                Fields::Sopp { .. } => matches!(
                    inst.name(),
                    Some("s_nop" | "s_waitcnt" | "s_waitcnt_vscnt" | "s_waitcnt_expcnt")
                ),
                _ => !inst.name().is_some_and(|name| {
                    matches!(
                        name,
                        "s_setpc_b64" | "s_swappc_b64" | "s_endpgm" | "s_barrier" | "s_sendmsg"
                    ) || name.starts_with("s_call")
                        || name.starts_with("s_rfe")
                        || name.starts_with("s_branch")
                        || name.starts_with("s_cbranch")
                }),
            }),
        "mesh exports need additional handling"
    );
    ensure!(
        !insts[..pos]
            .iter()
            .filter(|inst| inst.offset < cut)
            .any(|inst| {
                inst.name().is_some_and(|name| {
                    matches!(name, "s_setpc_b64" | "s_swappc_b64" | "s_endpgm")
                        || name.starts_with("s_call")
                        || name.starts_with("s_rfe")
                }) || match inst.fields(true) {
                    Fields::Exp { .. } => true,
                    Fields::Sopp { imm }
                        if inst.name().is_some_and(|name| {
                            name == "s_branch" || name.starts_with("s_cbranch")
                        }) =>
                    {
                        (inst.offset + 4)
                            .checked_add_signed(isize::from(imm as i16) * 4)
                            .is_none_or(|target| target > cut)
                    }
                    _ => false,
                }
            }),
        "vertex control flow enters the mesh export sequence"
    );
    // owstamp:skip-begin
    let first = if crate::spirv::v2_part("own") { &insts[copies::exports(&insts, cut, pos)?] } else { first };
    // owstamp:skip-end
    let jump =
        i16::try_from((first.offset - cut - 4) / 4).context("vertex export branch out of range")?;
    ensure!(
        cut + 4 <= native.code.len(),
        "mesh cut offset outside code"
    );
    native.code[cut..cut + 4]
        .copy_from_slice(&(0xbf82_0000 | u32::from(jump as u16)).to_le_bytes());
    Ok(())
}

/// Subgroup membership in a Vulkan vertex shader need not match the
/// original mesh wave. A first-lane read can be a copy only if the active
/// lanes see the same source value. Track uniform VGPRs (group input,
/// scalars, pure uniform VALU ops, uniform buffer loads, and uniform phis)
/// across all blocks.
pub(in crate::spirv) fn uniform_reads(program: &Program, io: &Io) -> Result<HashSet<usize>> {
    // owstamp:skip-begin
    // The second translation proves which reads across lanes are a lane's own.
    if crate::spirv::v2_part("own") {
        return Ok(HashSet::new());
    }
    // owstamp:skip-end
    let mut uniform_vals: HashSet<Value> = HashSet::new();
    let mut uniform_execs: HashSet<Value> = HashSet::new();

    for &(reg, value) in &program.inputs {
        match reg {
            Reg::S(c) if c == EXEC || c == EXEC + 1 => {
                uniform_execs.insert(value);
            }
            Reg::S(0..=105) => {
                uniform_vals.insert(value);
            }
            _ => {}
        }
    }
    for &(value, input) in &io.inputs {
        if input == Input::MeshGroup {
            uniform_vals.insert(value);
        }
    }

    // Scalar register results (other than cross-lane reads) are wave-uniform
    // on the console; propagate through pure VALU ops, uniform buffer loads
    // and phis to a fixed point.
    let mut same_exec_vals: HashMap<Value, Value> = HashMap::new();
    let mut changed = true;
    while changed {
        changed = false;
        for block in &program.blocks {
            for phi in &block.phis {
                if matches!(phi.reg, Reg::S(c) if c == EXEC || c == EXEC + 1) {
                    if !uniform_execs.contains(&phi.value)
                        && !phi.args.is_empty()
                        && phi.args.iter().all(|a| uniform_execs.contains(a))
                    {
                        uniform_execs.insert(phi.value);
                        changed = true;
                    }
                } else if matches!(phi.reg, Reg::S(0..=105)) {
                    if uniform_vals.insert(phi.value) {
                        changed = true;
                    }
                } else if matches!(phi.reg, Reg::V(_))
                    && !uniform_vals.contains(&phi.value)
                    && !phi.args.is_empty()
                    && phi.args.iter().all(|a| uniform_vals.contains(a))
                {
                    uniform_vals.insert(phi.value);
                    changed = true;
                }
            }
            for inst in &block.insts {
                let exec_lo = inst.read(Reg::S(EXEC));
                let exec_uniform = exec_lo.is_some_and(|e| uniform_execs.contains(&e));
                let op_uniform = |operand: Operand| -> bool {
                    match operand {
                        Operand::Vector { reg, dwords } => (0..dwords).all(|k| {
                            inst.read(Reg::V(reg + k)).is_some_and(|v| {
                                uniform_vals.contains(&v)
                                    || exec_lo.is_some_and(|m| same_exec_vals.get(&v) == Some(&m))
                            })
                        }),
                        Operand::Scalar {
                            code: 0..=105 | gfx10::NULL,
                            ..
                        }
                        | Operand::Literal(_)
                        | Operand::Const(128..=248) => true,
                        _ => false,
                    }
                };
                // Track uniform EXEC updates (`s_mov_b64 exec, ...` from uniform masks).
                let keep_exec = inst.write(Reg::S(EXEC)).filter(|_| match &inst.fields {
                    Fields::Sop { src, .. } if inst.name() == "s_mov_b64" => src
                        .first()
                        .is_some_and(|op| match *op {
                            Operand::Scalar { code, .. } => inst
                                .read(Reg::S(code))
                                .is_some_and(|v| uniform_execs.contains(&v)),
                            Operand::Const(193) | Operand::Literal(u32::MAX) => true,
                            _ => false,
                        }),
                    Fields::Valu(v)
                        if inst.name().starts_with("v_cmpx_")
                            && v.dpp.is_none()
                            && v.sdwa.is_none() =>
                    {
                        exec_uniform && v.src.iter().all(|&op| op_uniform(op))
                    }
                    _ => false,
                });
                let produced_uniform = match &inst.fields {
                    Fields::Valu(value)
                        if value.sdwa.is_none()
                            && value.dpp.is_none()
                            && !matches!(
                                inst.name(),
                                "v_mbcnt_lo_u32_b32"
                                    | "v_mbcnt_hi_u32_b32"
                                    | "v_readlane_b32"
                                    | "v_writelane_b32"
                                    | "v_movreld_b32"
                                    | "v_movrels_b32"
                                    | "v_movrelsd_b32"
                                    | "v_permlane16_b32"
                                    | "v_permlanex16_b32"
                            ) =>
                    {
                        !value.src.is_empty() && value.src.iter().all(|&op| op_uniform(op))
                    }
                    Fields::Buffer {
                        addr,
                        soffset,
                        offen,
                        idxen,
                        tfe: false,
                        lds: false,
                        ..
                    } if inst.name().starts_with("buffer_load_") => {
                        let addr_ok = if !*offen && !*idxen {
                            true
                        } else if let Operand::Vector { reg, .. } = *addr {
                            let need = u8::from(*offen) + u8::from(*idxen);
                            (0..need).all(|k| {
                                op_uniform(Operand::Vector {
                                    reg: reg + k,
                                    dwords: 1,
                                })
                            })
                        } else {
                            false
                        };
                        addr_ok && op_uniform(*soffset)
                    }
                    _ => false,
                };
                if let Some(w) = keep_exec
                    && uniform_execs.insert(w)
                {
                    changed = true;
                }
                // Scalar outputs from non-cross-lane ops are uniform.
                if inst.name() != "v_readfirstlane_b32"
                    && !inst.name().starts_with("v_readlane")
                    && !inst.name().starts_with("v_cmp")
                {
                    for &(reg, value) in &inst.writes {
                        if matches!(reg, Reg::S(0..=105)) && uniform_vals.insert(value) {
                            changed = true;
                        }
                    }
                }
                if produced_uniform {
                    for &(reg, value) in &inst.writes {
                        if matches!(reg, Reg::V(_) | Reg::S(0..=105)) {
                            if exec_uniform {
                                if uniform_vals.insert(value) {
                                    changed = true;
                                }
                            } else if let Some(mask) = exec_lo
                                && same_exec_vals.insert(value, mask) != Some(mask)
                            {
                                changed = true;
                            }
                        }
                    }
                }
            }
        }
    }

    let mut result = HashSet::new();
    for block in &program.blocks {
        for inst in &block.insts {
            if inst.name() != "v_readfirstlane_b32" {
                continue;
            }
            let exec_lo = inst.read(Reg::S(EXEC));
            let ok = match &inst.fields {
                Fields::Valu(v) if v.sdwa.is_none() && v.dpp.is_none() => {
                    v.src.first().is_some_and(|&op| match op {
                        Operand::Vector { reg, dwords: 1 } => {
                            inst.read(Reg::V(reg)).is_some_and(|val| {
                                uniform_vals.contains(&val)
                                    || exec_lo.is_some_and(|m| same_exec_vals.get(&val) == Some(&m))
                            })
                        }
                        Operand::Scalar {
                            code: 0..=105 | gfx10::NULL,
                            dwords: 1,
                        }
                        | Operand::Literal(_)
                        | Operand::Const(128..=248) => true,
                        _ => false,
                    })
                }
                _ => false,
            };
            ensure!(
                ok,
                "mesh vertex uses a cross-lane read at {:#x}",
                inst.machine.offset
            );
            result.insert(inst.machine.offset);
        }
    }
    Ok(result)
}

/// The initial all-lanes mbcnt pair computes the logical mesh lane, which
/// comes from the vertex index in indexed replay.
pub(in crate::spirv) fn full_mbcnt(inst: &Inst) -> bool {
    matches!(&inst.fields, Fields::Valu(value) if value.dpp.is_none()
        && value.sdwa.is_none() && matches!(value.src.first(), Some(Operand::Const(193) | Operand::Literal(u32::MAX))))
}

/// Reject any remaining Vulkan subgroup instruction. A host subgroup can
/// contain a subset of the original lanes, even for one draw per meshlet.
pub(in crate::spirv) fn independent_lanes(words: &[u32]) -> bool {
    let mut at = 5;
    while let Some(&op) = words.get(at) {
        let size = (op >> 16) as usize;
        if size == 0
            || op & 0xffff == 17
                && words
                    .get(at + 1)
                    .is_some_and(|&cap| (61..=68).contains(&cap))
        {
            return false;
        }
        at += size;
    }
    true
}

// ---- Topology & group-selection metadata extraction ----

struct Analyzer<'a> {
    native: &'a NativeProgram,
    p: &'a Program,
    res: &'a Resources,
    inst_defs: HashMap<Value, Site>,
    phi_defs: HashMap<Value, (usize, usize)>,
    params: HashMap<Value, (usize, u32)>,
    group_vals: HashSet<Value>,
}

impl<'a> Analyzer<'a> {
    fn new(native: &'a NativeProgram, p: &'a Program, res: &'a Resources, io: &'a Io) -> Self {
        let mut inst_defs = HashMap::new();
        let mut phi_defs = HashMap::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for (k, phi) in block.phis.iter().enumerate() {
                phi_defs.insert(phi.value, (b, k));
            }
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, v) in &inst.writes {
                    inst_defs.insert(v, (b, i));
                }
            }
        }
        let params: HashMap<Value, (usize, u32)> =
            res.params.iter().map(|&(v, p, d)| (v, (p, d))).collect();

        // Find all SSA values representing `group * 128` (`Input::MeshGroup`)
        // and `group = (group * 128) >> 7`.
        let mut group128: HashSet<Value> = io
            .inputs
            .iter()
            .filter_map(|&(v, input)| (input == Input::MeshGroup).then_some(v))
            .collect();
        let mut group_vals: HashSet<Value> = HashSet::new();
        let mut changed = true;
        while changed {
            changed = false;
            for block in &p.blocks {
                for inst in &block.insts {
                    let name = inst.name();
                    if matches!(name, "v_mov_b32" | "v_readfirstlane_b32" | "s_mov_b32")
                        && let Some(src0) = first_src_val(inst)
                    {
                        if group128.contains(&src0) {
                            for &(_, w) in &inst.writes {
                                if group128.insert(w) {
                                    changed = true;
                                }
                            }
                        }
                        if group_vals.contains(&src0) {
                            for &(_, w) in &inst.writes {
                                if group_vals.insert(w) {
                                    changed = true;
                                }
                            }
                        }
                    }
                    // `group = group128 >> 7`
                    let shifted7 = match &inst.fields {
                        Fields::Sop { src, .. } if name == "s_lshr_b32" => {
                            let a = src.first().and_then(|op| read_op(inst, *op));
                            let b = src.get(1).and_then(|op| const_u32(*op));
                            matches!((a, b), (Some(v), Some(7)) if group128.contains(&v))
                        }
                        Fields::Sop { src, .. } if name == "s_bfe_u32" => {
                            let a = src.first().and_then(|op| read_op(inst, *op));
                            let b = src.get(1).and_then(|op| const_u32(*op));
                            matches!((a, b), (Some(v), Some(imm)) if group128.contains(&v) && (imm & 31) == 7 && ((imm >> 16) & 31) >= 24)
                        }
                        Fields::Valu(v)
                            if name == "v_lshrrev_b32" && v.dpp.is_none() && v.sdwa.is_none() =>
                        {
                            let a = v.src.first().and_then(|op| const_u32(*op));
                            let b = v.src.get(1).and_then(|op| read_op(inst, *op));
                            matches!((a, b), (Some(7), Some(val)) if group128.contains(&val))
                        }
                        _ => false,
                    };
                    if shifted7 {
                        for &(reg, w) in &inst.writes {
                            if reg != Reg::Scc && group_vals.insert(w) {
                                changed = true;
                            }
                        }
                    }
                }
            }
        }
        Self {
            native,
            p,
            res,
            inst_defs,
            phi_defs,
            params,
            group_vals,
        }
    }

    fn inst(&self, site: Site) -> &'a Inst {
        &self.p.blocks[site.0].insts[site.1]
    }

    fn descriptor_at(&self, site: Site) -> Option<&'a Source> {
        self.res
            .descriptors
            .iter()
            .find(|d| d.site == site && d.role == Role::Resource)
            .map(|d| &d.source)
    }

    fn scalar_addr(&self, load: Site) -> Option<Address> {
        self.res
            .scalar
            .iter()
            .find(|s| s.0 == load)
            .map(|s| s.1)
    }

    fn resolve_descriptor(&self, src: &Source) -> Option<MeshDescriptor> {
        let Source::Loaded { load, first: 0 } = *src else {
            return None;
        };
        let addr = self.scalar_addr(load)?;
        let e = self.native.layout.get(addr.param)?;
        if addr.dynamic2.is_some() {
            return None;
        }
        match (e.root, addr.dynamic) {
            (RootType::Table, None) => Some(MeshDescriptor::Table {
                slot: e.slot,
                byte_offset: addr.offset,
            }),
            (RootType::ResourceHeap, None) => Some(MeshDescriptor::Heap {
                byte_offset: addr.offset,
            }),
            (RootType::Table | RootType::ResourceHeap, Some(dyn_val)) => {
                let expr = self.trace_const_expr(dyn_val, 0)?;
                Some(MeshDescriptor::Indexed {
                    table_slot: e.slot,
                    heap: e.root == RootType::ResourceHeap,
                    expr,
                    byte_offset: addr.offset,
                })
            }
            _ => None,
        }
    }

    fn trace_const_expr(&self, v: Value, depth: u8) -> Option<ConstExpr> {
        if depth > 12 {
            return None;
        }
        if let Some(&(param, dword)) = self.params.get(&v) {
            let e = self.native.layout.get(param)?;
            if e.root == RootType::Constants {
                return Some(ConstExpr {
                    slot: e.slot,
                    dword,
                    rshift: 0,
                    mask: u32::MAX,
                    lshift: 0,
                    add: 0,
                });
            }
            return None;
        }
        let site = *self.inst_defs.get(&v)?;
        let inst = self.inst(site);
        let name = inst.name();
        match &inst.fields {
            Fields::Sop { src, .. } => match name {
                "s_mov_b32" => self.trace_const_expr(read_op(inst, *src.first()?)?, depth + 1),
                "s_and_b32" => {
                    let (val, k) = val_and_const(inst, *src.first()?, *src.get(1)?)?;
                    let mut e = self.trace_const_expr(val, depth + 1)?;
                    if e.add != 0 {
                        return None;
                    }
                    if e.lshift == 0 {
                        e.mask &= k;
                    } else {
                        if k & ((1u32 << e.lshift) - 1) != 0 {
                            return None;
                        }
                        e.mask &= k >> e.lshift;
                    }
                    Some(e)
                }
                "s_lshr_b32" => {
                    let val = read_op(inst, *src.first()?)?;
                    let shift = (const_u32(*src.get(1)?)? & 31) as u8;
                    let mut e = self.trace_const_expr(val, depth + 1)?;
                    if e.add != 0 {
                        return None;
                    }
                    if e.lshift >= shift {
                        e.lshift -= shift;
                    } else {
                        let rem = shift - e.lshift;
                        e.lshift = 0;
                        if e.rshift + rem >= 32 {
                            return None;
                        }
                        e.rshift += rem;
                        e.mask >>= rem;
                    }
                    Some(e)
                }
                "s_lshl_b32" => {
                    let val = read_op(inst, *src.first()?)?;
                    let shift = (const_u32(*src.get(1)?)? & 31) as u8;
                    let mut e = self.trace_const_expr(val, depth + 1)?;
                    if e.lshift + shift >= 32 {
                        return None;
                    }
                    e.lshift += shift;
                    e.add = e.add.wrapping_shl(u32::from(shift));
                    Some(e)
                }
                "s_bfe_u32" => {
                    let val = read_op(inst, *src.first()?)?;
                    let imm = const_u32(*src.get(1)?)?;
                    let off = (imm & 31) as u8;
                    let width = (imm >> 16) & 31;
                    let mut e = self.trace_const_expr(val, depth + 1)?;
                    if e.add != 0 || e.lshift != 0 || e.rshift + off >= 32 {
                        return None;
                    }
                    let wmask = if width >= 32 {
                        u32::MAX
                    } else {
                        (1u32 << width) - 1
                    };
                    e.rshift += off;
                    e.mask = (e.mask >> off) & wmask;
                    Some(e)
                }
                "s_add_u32" | "s_add_i32" => {
                    let (val, k) = val_and_const(inst, *src.first()?, *src.get(1)?)?;
                    let mut e = self.trace_const_expr(val, depth + 1)?;
                    e.add = e.add.wrapping_add(k);
                    Some(e)
                }
                "s_or_b32" => {
                    let (val, k) = val_and_const(inst, *src.first()?, *src.get(1)?)?;
                    let mut e = self.trace_const_expr(val, depth + 1)?;
                    let bits = e.mask.checked_shl(u32::from(e.lshift)).unwrap_or(0) | e.add;
                    if bits & k != 0 {
                        return None;
                    }
                    e.add |= k;
                    Some(e)
                }
                _ => None,
            },
            Fields::Valu(val) if val.dpp.is_none() && val.sdwa.is_none() => match name {
                "v_mov_b32" | "v_readfirstlane_b32" => {
                    self.trace_const_expr(read_op(inst, *val.src.first()?)?, depth + 1)
                }
                "v_and_b32" => {
                    let (v, k) = val_and_const(inst, *val.src.first()?, *val.src.get(1)?)?;
                    let mut e = self.trace_const_expr(v, depth + 1)?;
                    if e.add != 0 {
                        return None;
                    }
                    if e.lshift == 0 {
                        e.mask &= k;
                    } else {
                        if k & ((1u32 << e.lshift) - 1) != 0 {
                            return None;
                        }
                        e.mask &= k >> e.lshift;
                    }
                    Some(e)
                }
                "v_lshrrev_b32" => {
                    let shift = (const_u32(*val.src.first()?)? & 31) as u8;
                    let v = read_op(inst, *val.src.get(1)?)?;
                    let mut e = self.trace_const_expr(v, depth + 1)?;
                    if e.add != 0 {
                        return None;
                    }
                    if e.lshift >= shift {
                        e.lshift -= shift;
                    } else {
                        let rem = shift - e.lshift;
                        e.lshift = 0;
                        if e.rshift + rem >= 32 {
                            return None;
                        }
                        e.rshift += rem;
                        e.mask >>= rem;
                    }
                    Some(e)
                }
                "v_lshlrev_b32" => {
                    let shift = (const_u32(*val.src.first()?)? & 31) as u8;
                    let v = read_op(inst, *val.src.get(1)?)?;
                    let mut e = self.trace_const_expr(v, depth + 1)?;
                    if e.lshift + shift >= 32 {
                        return None;
                    }
                    e.lshift += shift;
                    e.add = e.add.wrapping_shl(u32::from(shift));
                    Some(e)
                }
                "v_bfe_u32" => {
                    let v = read_op(inst, *val.src.first()?)?;
                    let off = (const_u32(*val.src.get(1)?)? & 31) as u8;
                    let width = const_u32(*val.src.get(2)?)? & 31;
                    let mut e = self.trace_const_expr(v, depth + 1)?;
                    if e.add != 0 || e.lshift != 0 || e.rshift + off >= 32 {
                        return None;
                    }
                    let wmask = if width >= 32 {
                        u32::MAX
                    } else {
                        (1u32 << width) - 1
                    };
                    e.rshift += off;
                    e.mask = (e.mask >> off) & wmask;
                    Some(e)
                }
                "v_add_nc_u32" => {
                    let (v, k) = val_and_const(inst, *val.src.first()?, *val.src.get(1)?)?;
                    let mut e = self.trace_const_expr(v, depth + 1)?;
                    e.add = e.add.wrapping_add(k);
                    Some(e)
                }
                "v_or_b32" => {
                    let (v, k) = val_and_const(inst, *val.src.first()?, *val.src.get(1)?)?;
                    let mut e = self.trace_const_expr(v, depth + 1)?;
                    let bits = e.mask.checked_shl(u32::from(e.lshift)).unwrap_or(0) | e.add;
                    if bits & k != 0 {
                        return None;
                    }
                    e.add |= k;
                    Some(e)
                }
                _ => None,
            },
            _ => None,
        }
    }

    /// Unwrap `v = (meshlet_id << 4) + 12` or `(meshlet_id << 4) | 12` (or `meshlet_id << 4` when `imm_off == 12`).
    fn extract_header_meshlet(&self, mut v: Value, imm_off: u32) -> Option<Value> {
        for _ in 0..6 {
            let inst = self.inst(*self.inst_defs.get(&v)?);
            let name = inst.name();
            if matches!(name, "s_mov_b32" | "v_mov_b32" | "v_readfirstlane_b32")
                && let Some(src0) = first_src_val(inst)
            {
                v = src0;
            } else if imm_off == 0
                && name == "s_cselect_b32"
                && let Fields::Sop { src, .. } = &inst.fields
                && let Some((a, k)) = src
                    .first()
                    .zip(src.get(1))
                    .and_then(|(x, y)| val_and_const(inst, *x, *y))
                && k == 12
            {
                // Out-of-bounds clamp to header 0 at byte offset 12.
                v = a;
            } else if imm_off == 0
                && name == "v_cndmask_b32"
                && let Fields::Valu(val) = &inst.fields
                && val.dpp.is_none()
                && val.sdwa.is_none()
                && let Some((a, k)) = val
                    .src
                    .first()
                    .zip(val.src.get(1))
                    .and_then(|(x, y)| val_and_const(inst, *x, *y))
                && k == 12
            {
                v = a;
            } else {
                break;
            }
        }
        let mut base = if imm_off == 12 {
            v
        } else if imm_off == 0 {
            let inst = self.inst(*self.inst_defs.get(&v)?);
            let name = inst.name();
            match &inst.fields {
                Fields::Sop { src, .. }
                    if matches!(name, "s_or_b32" | "s_add_u32" | "s_add_i32") =>
                {
                    let (a, k) = val_and_const(inst, *src.first()?, *src.get(1)?)?;
                    (k == 12).then_some(a)?
                }
                Fields::Sop { src, .. } if name == "s_lshl4_add_u32" => {
                    let a = read_op(inst, *src.first()?)?;
                    let k = const_u32(*src.get(1)?)?;
                    return (k == 12).then_some(a);
                }
                Fields::Valu(val)
                    if val.dpp.is_none()
                        && val.sdwa.is_none()
                        && matches!(name, "v_or_b32" | "v_add_nc_u32") =>
                {
                    let (a, k) = val_and_const(inst, *val.src.first()?, *val.src.get(1)?)?;
                    (k == 12).then_some(a)?
                }
                Fields::Valu(val)
                    if val.dpp.is_none()
                        && val.sdwa.is_none()
                        && name == "v_lshl_add_u32" =>
                {
                    let a = read_op(inst, *val.src.first()?)?;
                    let sh = const_u32(*val.src.get(1)?)?;
                    let k = const_u32(*val.src.get(2)?)?;
                    return (sh == 4 && k == 12).then_some(a);
                }
                _ => return None,
            }
        } else {
            return None;
        };
        for _ in 0..4 {
            let inst = self.inst(*self.inst_defs.get(&base)?);
            if matches!(inst.name(), "s_mov_b32" | "v_mov_b32" | "v_readfirstlane_b32")
                && let Some(src0) = first_src_val(inst)
            {
                base = src0;
            } else {
                break;
            }
        }
        let inst = self.inst(*self.inst_defs.get(&base)?);
        let name = inst.name();
        match &inst.fields {
            Fields::Sop { src, .. } if name == "s_lshl_b32" => {
                let a = read_op(inst, *src.first()?)?;
                let sh = const_u32(*src.get(1)?)?;
                (sh == 4).then_some(a)
            }
            Fields::Valu(val)
                if val.dpp.is_none() && val.sdwa.is_none() && name == "v_lshlrev_b32" =>
            {
                let sh = const_u32(*val.src.first()?)?;
                let a = read_op(inst, *val.src.get(1)?)?;
                (sh == 4).then_some(a)
            }
            _ => None,
        }
    }

    /// Verify that `topo_src` has a dword load at byte offset 0 whose result
    /// feeds `((word0 << 4) & 0x1ffff0)` (matching `oldwolf_mesh_indices.hlsl`).
    fn has_arena_word0_load(&self, topo_src: &Source) -> bool {
        let mut word0s = HashSet::new();
        for (b, block) in self.p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                if self.descriptor_at((b, i)) != Some(topo_src) {
                    continue;
                }
                let at_zero = match &inst.fields {
                    Fields::Smem {
                        offset: 0,
                        soffset,
                        ..
                    } if inst.name().starts_with("s_buffer_load_dword") => {
                        const_u32(*soffset) == Some(0)
                            || matches!(soffset, Operand::Scalar { code: gfx10::NULL, .. })
                    }
                    Fields::Buffer {
                        offset: 0,
                        soffset,
                        offen: false,
                        idxen: false,
                        ..
                    } if inst.name().starts_with("buffer_load_dword") => {
                        const_u32(*soffset) == Some(0)
                            || matches!(soffset, Operand::Scalar { code: gfx10::NULL, .. })
                    }
                    _ => false,
                };
                if at_zero && let Some(&(_, w)) = inst.writes.first() {
                    word0s.insert(w);
                }
            }
        }
        if word0s.is_empty() {
            return false;
        }
        // Two-pass check for `(word0 << 4) & 0x1ffff0` or `(word0 & 0x1ffff) << 4`
        // (independent of basic block order).
        let mut shifted = HashSet::new();
        let mut masked = HashSet::new();
        for _ in 0..2 {
            for block in &self.p.blocks {
                for inst in &block.insts {
                    match &inst.fields {
                        Fields::Sop { src, .. } if inst.name() == "s_lshl_b32" => {
                            if let (Some(a), Some(4)) = (
                                src.first().and_then(|o| read_op(inst, *o)),
                                src.get(1).and_then(|o| const_u32(*o)),
                            ) {
                                if word0s.contains(&a) {
                                    for &(r, w) in &inst.writes {
                                        if r != Reg::Scc {
                                            shifted.insert(w);
                                        }
                                    }
                                }
                                if masked.contains(&a) {
                                    return true;
                                }
                            }
                        }
                        Fields::Sop { src, .. } if inst.name() == "s_and_b32" => {
                            if let Some((a, k)) = src
                                .first()
                                .zip(src.get(1))
                                .and_then(|(x, y)| val_and_const(inst, *x, *y))
                            {
                                if k == 0x1f_fff0 && shifted.contains(&a) {
                                    return true;
                                }
                                if k == 0x1_ffff && word0s.contains(&a) {
                                    for &(r, w) in &inst.writes {
                                        if r != Reg::Scc {
                                            masked.insert(w);
                                        }
                                    }
                                }
                            }
                        }
                        Fields::Sop { src, .. } if inst.name() == "s_bfe_u32" => {
                            if let (Some(a), Some(imm)) = (
                                src.first().and_then(|o| read_op(inst, *o)),
                                src.get(1).and_then(|o| const_u32(*o)),
                            ) && (imm & 31) == 0
                                && ((imm >> 16) & 31) == 17
                                && word0s.contains(&a)
                            {
                                for &(r, w) in &inst.writes {
                                    if r != Reg::Scc {
                                        masked.insert(w);
                                    }
                                }
                            }
                        }
                        Fields::Valu(v)
                            if v.dpp.is_none()
                                && v.sdwa.is_none()
                                && inst.name() == "v_lshlrev_b32" =>
                        {
                            if let (Some(4), Some(a)) = (
                                v.src.first().and_then(|o| const_u32(*o)),
                                v.src.get(1).and_then(|o| read_op(inst, *o)),
                            ) {
                                if word0s.contains(&a) {
                                    for &(_, w) in &inst.writes {
                                        shifted.insert(w);
                                    }
                                }
                                if masked.contains(&a) {
                                    return true;
                                }
                            }
                        }
                        Fields::Valu(v)
                            if v.dpp.is_none() && v.sdwa.is_none() && inst.name() == "v_and_b32" =>
                        {
                            if let Some((a, k)) = v
                                .src
                                .first()
                                .zip(v.src.get(1))
                                .and_then(|(x, y)| val_and_const(inst, *x, *y))
                            {
                                if k == 0x1f_fff0 && shifted.contains(&a) {
                                    return true;
                                }
                                if k == 0x1_ffff && word0s.contains(&a) {
                                    for &(_, w) in &inst.writes {
                                        masked.insert(w);
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        false
    }

    /// Check whether `v` is the direct group index (optionally clamped against
    /// meshlet count to 0).
    fn is_direct_group(&self, v: Value, depth: u8) -> bool {
        if depth > 8 {
            return false;
        }
        if self.group_vals.contains(&v) {
            return true;
        }
        let Some(&site) = self.inst_defs.get(&v) else {
            return false;
        };
        let inst = self.inst(site);
        match &inst.fields {
            Fields::Sop { src, .. } => match inst.name() {
                "s_mov_b32" => src
                    .first()
                    .and_then(|o| read_op(inst, *o))
                    .is_some_and(|x| self.is_direct_group(x, depth + 1)),
                "s_cselect_b32" => {
                    let a = src.first().copied();
                    let b = src.get(1).copied();
                    let check = |g: Option<Operand>, z: Option<Operand>| {
                        z.and_then(const_u32) == Some(0)
                            && g.and_then(|o| read_op(inst, o))
                                .is_some_and(|x| self.is_direct_group(x, depth + 1))
                    };
                    check(a, b) || check(b, a)
                }
                "s_min_u32" => src.iter().any(|&o| {
                    read_op(inst, o).is_some_and(|x| self.is_direct_group(x, depth + 1))
                }),
                _ => false,
            },
            Fields::Valu(val) if val.dpp.is_none() && val.sdwa.is_none() => match inst.name() {
                "v_mov_b32" | "v_readfirstlane_b32" => val
                    .src
                    .first()
                    .and_then(|o| read_op(inst, *o))
                    .is_some_and(|x| self.is_direct_group(x, depth + 1)),
                _ => false,
            },
            _ => false,
        }
    }

    /// Extract a GPU-selected meshlet list read (`list[base + group] & mask`).
    fn extract_list_source(&self, mut v: Value) -> Option<ListSource> {
        let mut entry_mask = u32::MAX;
        for _ in 0..8 {
            let site = *self.inst_defs.get(&v)?;
            let inst = self.inst(site);
            let name = inst.name();
            match &inst.fields {
                Fields::Sop { src, .. } if name == "s_mov_b32" => {
                    v = read_op(inst, *src.first()?)?;
                }
                Fields::Sop { src, .. } if name == "s_and_b32" => {
                    let (a, k) = val_and_const(inst, *src.first()?, *src.get(1)?)?;
                    entry_mask &= k;
                    v = a;
                }
                Fields::Sop { src, .. } if name == "s_bfe_u32" => {
                    let a = read_op(inst, *src.first()?)?;
                    let imm = const_u32(*src.get(1)?)?;
                    if (imm & 31) != 0 {
                        return None;
                    }
                    let width = (imm >> 16) & 31;
                    let wmask = if width >= 32 {
                        u32::MAX
                    } else {
                        (1u32 << width) - 1
                    };
                    entry_mask &= wmask;
                    v = a;
                }
                Fields::Valu(val)
                    if val.dpp.is_none()
                        && val.sdwa.is_none()
                        && matches!(name, "v_mov_b32" | "v_readfirstlane_b32") =>
                {
                    v = read_op(inst, *val.src.first()?)?;
                }
                Fields::Valu(val)
                    if val.dpp.is_none() && val.sdwa.is_none() && name == "v_and_b32" =>
                {
                    let (a, k) = val_and_const(inst, *val.src.first()?, *val.src.get(1)?)?;
                    entry_mask &= k;
                    v = a;
                }
                Fields::Buffer {
                    addr,
                    soffset,
                    offset: 0,
                    idxen,
                    offen,
                    lds: false,
                    tfe: false,
                    ..
                } if matches!(name, "buffer_load_format_x" | "buffer_load_dword") => {
                    let desc = self.resolve_descriptor(self.descriptor_at(site)?)?;
                    let elem_val = if *idxen && !*offen {
                        if !(const_u32(*soffset) == Some(0)
                            || matches!(soffset, Operand::Scalar { code: gfx10::NULL, .. }))
                        {
                            return None;
                        }
                        read_op(inst, *addr)?
                    } else if *offen && !*idxen {
                        if !(const_u32(*soffset) == Some(0)
                            || matches!(soffset, Operand::Scalar { code: gfx10::NULL, .. }))
                        {
                            return None;
                        }
                        self.unwrap_shift_left(read_op(inst, *addr)?, 2)?
                    } else {
                        return None;
                    };
                    let (base_elem, base_const) = self.decompose_group_index(elem_val)?;
                    return Some(ListSource {
                        descriptor: desc,
                        base_elem,
                        base_const,
                        entry_mask,
                    });
                }
                Fields::Smem {
                    offset: 0, soffset, ..
                } if name == "s_buffer_load_dword" => {
                    let desc = self.resolve_descriptor(self.descriptor_at(site)?)?;
                    let elem_val = self.unwrap_shift_left(read_op(inst, *soffset)?, 2)?;
                    let (base_elem, base_const) = self.decompose_group_index(elem_val)?;
                    return Some(ListSource {
                        descriptor: desc,
                        base_elem,
                        base_const,
                        entry_mask,
                    });
                }
                _ => return None,
            }
        }
        None
    }

    fn unwrap_shift_left(&self, v: Value, want: u32) -> Option<Value> {
        let inst = self.inst(*self.inst_defs.get(&v)?);
        match &inst.fields {
            Fields::Sop { src, .. } if inst.name() == "s_lshl_b32" => {
                (const_u32(*src.get(1)?)? == want).then(|| read_op(inst, *src.first()?))?
            }
            Fields::Valu(val)
                if val.dpp.is_none()
                    && val.sdwa.is_none()
                    && inst.name() == "v_lshlrev_b32" =>
            {
                (const_u32(*val.src.first()?)? == want).then(|| read_op(inst, *val.src.get(1)?))?
            }
            _ => None,
        }
    }

    /// Decompose `elem_idx = base_expr + base_const + group`.
    fn decompose_group_index(&self, v: Value) -> Option<(Option<ConstExpr>, u32)> {
        if self.group_vals.contains(&v) {
            return Some((None, 0));
        }
        let inst = self.inst(*self.inst_defs.get(&v)?);
        let name = inst.name();
        match &inst.fields {
            Fields::Sop { src, .. } if name == "s_mov_b32" => {
                self.decompose_group_index(read_op(inst, *src.first()?)?)
            }
            Fields::Valu(val)
                if val.dpp.is_none()
                    && val.sdwa.is_none()
                    && matches!(name, "v_mov_b32" | "v_readfirstlane_b32") =>
            {
                self.decompose_group_index(read_op(inst, *val.src.first()?)?)
            }
            Fields::Sop { src, .. } if matches!(name, "s_add_u32" | "s_add_i32") => {
                self.decompose_add_group(inst, *src.first()?, *src.get(1)?)
            }
            Fields::Valu(val)
                if val.dpp.is_none() && val.sdwa.is_none() && name == "v_add_nc_u32" =>
            {
                self.decompose_add_group(inst, *val.src.first()?, *val.src.get(1)?)
            }
            _ => None,
        }
    }

    fn decompose_add_group(
        &self,
        inst: &Inst,
        a: Operand,
        b: Operand,
    ) -> Option<(Option<ConstExpr>, u32)> {
        for (g_op, other) in [(a, b), (b, a)] {
            if let Some(gv) = read_op(inst, g_op)
                && self.group_vals.contains(&gv)
            {
                if let Some(k) = const_u32(other) {
                    return Some((None, k));
                }
                if let Some(ov) = read_op(inst, other)
                    && let Some(expr) = self.trace_const_expr(ov, 0)
                {
                    return Some((Some(expr), 0));
                }
            }
        }
        None
    }

    /// Walk up single-predecessor chains from `a` and `b` to find the branching
    /// block that splits `a` and `b`. Returns `(branch_block, a_is_taken)`.
    fn find_split(&self, mut a: usize, mut b: usize) -> Option<(usize, bool)> {
        let mut chain_a = vec![a];
        for _ in 0..8 {
            if self.p.blocks[a].preds.len() == 1 {
                a = self.p.blocks[a].preds[0];
                chain_a.push(a);
            } else {
                break;
            }
        }
        let mut chain_b = vec![b];
        for _ in 0..8 {
            if self.p.blocks[b].preds.len() == 1 {
                b = self.p.blocks[b].preds[0];
                chain_b.push(b);
            } else {
                break;
            }
        }
        for (ia, &ba) in chain_a.iter().enumerate() {
            if let Some(ib) = chain_b.iter().position(|&bb| bb == ba)
                && ia > 0
                && ib > 0
            {
                let Exit::Branch { taken, not_taken } = self.p.blocks[ba].exit else {
                    continue;
                };
                let step_a = chain_a[ia - 1];
                let step_b = chain_b[ib - 1];
                if step_a == taken && step_b == not_taken {
                    return Some((ba, true));
                }
                if step_a == not_taken && step_b == taken {
                    return Some((ba, false));
                }
            }
        }
        None
    }

    /// Inspect a scalar branch condition (`s_cbranch_scc0` / `s_cbranch_scc1`)
    /// at the end of `block` and extract `(slot, dword, mask, taken_when_nonzero)`.
    fn extract_branch_flag(&self, block: usize) -> Option<(u8, u32, u32, bool)> {
        let term = self.p.blocks[block].insts.last()?;
        let taken_when_scc = match term.name() {
            "s_cbranch_scc1" => true,
            "s_cbranch_scc0" => false,
            _ => return None,
        };
        let scc_val = term.read(Reg::Scc)?;
        let (src_val, raw_mask, scc_when_nonzero) = self.extract_scc_mask(scc_val)?;
        let expr = self.trace_const_expr(src_val, 0)?;
        if expr.add != 0 {
            return None;
        }
        let effective_mask = ((raw_mask >> expr.lshift) & expr.mask).checked_shl(u32::from(expr.rshift))?;
        if effective_mask == 0 {
            return None;
        }
        let taken_when_nonzero = taken_when_scc == scc_when_nonzero;
        Some((expr.slot, expr.dword, effective_mask, taken_when_nonzero))
    }

    fn extract_scc_mask(&self, scc_val: Value) -> Option<(Value, u32, bool)> {
        let inst = self.inst(*self.inst_defs.get(&scc_val)?);
        let Fields::Sop { src, .. } = &inst.fields else {
            return None;
        };
        match inst.name() {
            "s_bitcmp1_b32" => {
                let a = read_op(inst, *src.first()?)?;
                let bit = const_u32(*src.get(1)?)? & 31;
                Some((a, 1u32 << bit, true))
            }
            "s_bitcmp0_b32" => {
                let a = read_op(inst, *src.first()?)?;
                let bit = const_u32(*src.get(1)?)? & 31;
                Some((a, 1u32 << bit, false))
            }
            "s_and_b32" => {
                let (a, mask) = val_and_const(inst, *src.first()?, *src.get(1)?)?;
                Some((a, mask, true))
            }
            "s_cmp_eq_u32" | "s_cmp_eq_i32" => {
                let (a, k) = val_and_const(inst, *src.first()?, *src.get(1)?)?;
                if k != 0 {
                    return None;
                }
                let def = self.inst(*self.inst_defs.get(&a)?);
                let Fields::Sop { src: dsrc, .. } = &def.fields else {
                    return None;
                };
                if def.name() == "s_and_b32" {
                    let (base, mask) = val_and_const(def, *dsrc.first()?, *dsrc.get(1)?)?;
                    Some((base, mask, false))
                } else {
                    Some((a, u32::MAX, false))
                }
            }
            "s_cmp_lg_u32" | "s_cmp_lg_i32" => {
                let (a, k) = val_and_const(inst, *src.first()?, *src.get(1)?)?;
                if k != 0 {
                    return None;
                }
                let def = self.inst(*self.inst_defs.get(&a)?);
                let Fields::Sop { src: dsrc, .. } = &def.fields else {
                    return None;
                };
                if def.name() == "s_and_b32" {
                    let (base, mask) = val_and_const(def, *dsrc.first()?, *dsrc.get(1)?)?;
                    Some((base, mask, true))
                } else {
                    Some((a, u32::MAX, true))
                }
            }
            _ => None,
        }
    }

    /// Check whether `v` is the declared meshlet count (`word0 & 0x1ffff`) loaded
    /// from offset 0 of `topo_src`.
    fn is_meshlet_count(&self, mut v: Value, topo_src: &Source) -> bool {
        for _ in 0..4 {
            let Some(&site) = self.inst_defs.get(&v) else {
                return false;
            };
            let inst = self.inst(site);
            let name = inst.name();
            match &inst.fields {
                Fields::Sop { src, .. } if name == "s_mov_b32" => {
                    let Some(a) = src.first().and_then(|o| read_op(inst, *o)) else {
                        return false;
                    };
                    v = a;
                }
                Fields::Sop { src, .. } if name == "s_and_b32" => {
                    let Some((a, 0x1_ffff)) = src
                        .first()
                        .zip(src.get(1))
                        .and_then(|(x, y)| val_and_const(inst, *x, *y))
                    else {
                        return false;
                    };
                    return self.is_word0_load(a, topo_src);
                }
                Fields::Sop { src, .. } if name == "s_bfe_u32" => {
                    let Some((a, imm)) = src
                        .first()
                        .and_then(|o| read_op(inst, *o))
                        .zip(src.get(1).and_then(|o| const_u32(*o)))
                    else {
                        return false;
                    };
                    return (imm & 31) == 0 && ((imm >> 16) & 31) == 17 && self.is_word0_load(a, topo_src);
                }
                Fields::Valu(val)
                    if val.dpp.is_none()
                        && val.sdwa.is_none()
                        && matches!(name, "v_mov_b32" | "v_readfirstlane_b32") =>
                {
                    let Some(a) = val.src.first().and_then(|o| read_op(inst, *o)) else {
                        return false;
                    };
                    v = a;
                }
                Fields::Valu(val)
                    if val.dpp.is_none() && val.sdwa.is_none() && name == "v_and_b32" =>
                {
                    let Some((a, 0x1_ffff)) = val
                        .src
                        .first()
                        .zip(val.src.get(1))
                        .and_then(|(x, y)| val_and_const(inst, *x, *y))
                    else {
                        return false;
                    };
                    return self.is_word0_load(a, topo_src);
                }
                _ => return false,
            }
        }
        false
    }

    fn is_word0_load(&self, v: Value, topo_src: &Source) -> bool {
        let Some(&site) = self.inst_defs.get(&v) else {
            return false;
        };
        if self.descriptor_at(site) != Some(topo_src) {
            return false;
        }
        let inst = self.inst(site);
        if inst.writes.first().is_none_or(|&(_, w)| w != v) {
            return false;
        }
        match &inst.fields {
            Fields::Smem {
                offset: 0,
                soffset,
                ..
            } if inst.name().starts_with("s_buffer_load_dword") => {
                const_u32(*soffset) == Some(0)
                    || matches!(soffset, Operand::Scalar { code: gfx10::NULL, .. })
            }
            Fields::Buffer {
                offset: 0,
                soffset,
                offen: false,
                idxen: false,
                ..
            } if inst.name().starts_with("buffer_load_dword") => {
                const_u32(*soffset) == Some(0)
                    || matches!(soffset, Operand::Scalar { code: gfx10::NULL, .. })
            }
            _ => false,
        }
    }

    /// Check whether `v` is the instanced modulo remainder `group % meshlet_count`.
    fn is_direct_mod_group(&self, mut v: Value, topo_src: &Source) -> bool {
        let mut count_val: Option<Value> = None;
        for _ in 0..10 {
            let Some(&site) = self.inst_defs.get(&v) else {
                return false;
            };
            let inst = self.inst(site);
            let name = inst.name();
            match &inst.fields {
                Fields::Sop { src, .. } if name == "s_mov_b32" => {
                    let Some(a) = src.first().and_then(|o| read_op(inst, *o)) else {
                        return false;
                    };
                    v = a;
                }
                Fields::Valu(val)
                    if val.dpp.is_none()
                        && val.sdwa.is_none()
                        && matches!(name, "v_mov_b32" | "v_readfirstlane_b32") =>
                {
                    let Some(a) = val.src.first().and_then(|o| read_op(inst, *o)) else {
                        return false;
                    };
                    v = a;
                }
                Fields::Sop { src, .. } if name == "s_cselect_b32" => {
                    let (Some(a), Some(b)) = (
                        src.first().and_then(|o| read_op(inst, *o)),
                        src.get(1).and_then(|o| read_op(inst, *o)),
                    ) else {
                        return false;
                    };
                    // Match `cselect(r - M, r)` or `cselect(r, r - M)` in integer division remainder refinement.
                    let check_step = |sub_v: Value, base_v: Value| -> Option<Value> {
                        let sub = self.inst(*self.inst_defs.get(&sub_v)?);
                        let Fields::Sop { src: ssrc, .. } = &sub.fields else {
                            return None;
                        };
                        if !matches!(sub.name(), "s_sub_i32" | "s_sub_u32") {
                            return None;
                        }
                        let lhs = read_op(sub, *ssrc.first()?)?;
                        let rhs = read_op(sub, *ssrc.get(1)?)?;
                        (lhs == base_v).then_some(rhs)
                    };
                    if let Some(m) = check_step(a, b) {
                        if count_val.is_some_and(|prev| prev != m) {
                            return false;
                        }
                        count_val = Some(m);
                        v = b;
                    } else if let Some(m) = check_step(b, a) {
                        if count_val.is_some_and(|prev| prev != m) {
                            return false;
                        }
                        count_val = Some(m);
                        v = a;
                    } else {
                        return false;
                    }
                }
                Fields::Sop { src, .. } if matches!(name, "s_sub_i32" | "s_sub_u32") => {
                    let (Some(g), Some(prod)) = (
                        src.first().and_then(|o| read_op(inst, *o)),
                        src.get(1).and_then(|o| read_op(inst, *o)),
                    ) else {
                        return false;
                    };
                    if !self.is_direct_group(g, 0) {
                        return false;
                    }
                    let Some(&psite) = self.inst_defs.get(&prod) else {
                        return false;
                    };
                    let pinst = self.inst(psite);
                    let Fields::Sop { src: psrc, .. } = &pinst.fields else {
                        return false;
                    };
                    if pinst.name() != "s_mul_i32" {
                        return false;
                    }
                    let (Some(p0), Some(p1)) = (
                        psrc.first().and_then(|o| read_op(pinst, *o)),
                        psrc.get(1).and_then(|o| read_op(pinst, *o)),
                    ) else {
                        return false;
                    };
                    let m = match count_val {
                        Some(m) if p0 == m || p1 == m => m,
                        None if self.is_meshlet_count(p0, topo_src) => return true,
                        None if self.is_meshlet_count(p1, topo_src) => return true,
                        _ => return false,
                    };
                    return self.is_meshlet_count(m, topo_src);
                }
                _ => return false,
            }
        }
        false
    }

    fn extract_selection(&self, meshlet_id: Value, topo_src: &Source) -> Option<MeshSelection> {
        if self.is_direct_group(meshlet_id, 0) {
            return Some(MeshSelection::Direct);
        }
        if self.is_direct_mod_group(meshlet_id, topo_src) {
            return Some(MeshSelection::DirectMod);
        }
        if let Some(list) = self.extract_list_source(meshlet_id) {
            return Some(MeshSelection::List(list));
        }
        let &(join_block, phi_idx) = self.phi_defs.get(&meshlet_id)?;
        let phi = &self.p.blocks[join_block].phis[phi_idx];
        let preds = &self.p.blocks[join_block].preds;
        if preds.len() != 2 || phi.args.len() != 2 {
            return None;
        }
        let direct_kind = |arg: Value| -> Option<bool> {
            if self.is_direct_group(arg, 0) {
                Some(false)
            } else if self.is_direct_mod_group(arg, topo_src) {
                Some(true)
            } else {
                None
            }
        };
        let (direct_pred, direct_mod, list_pred, list) = if let Some(dmod) = direct_kind(phi.args[0])
            && let Some(list) = self.extract_list_source(phi.args[1])
        {
            (preds[0], dmod, preds[1], list)
        } else if let Some(dmod) = direct_kind(phi.args[1])
            && let Some(list) = self.extract_list_source(phi.args[0])
        {
            (preds[1], dmod, preds[0], list)
        } else {
            return None;
        };
        let (cond_block, list_is_taken) = self.find_split(list_pred, direct_pred)?;
        let (flag_slot, flag_dword, flag_mask, taken_when_nonzero) =
            self.extract_branch_flag(cond_block)?;
        let list_when_nonzero = list_is_taken == taken_when_nonzero;
        Some(MeshSelection::FlaggedList {
            flag_slot,
            flag_dword,
            flag_mask,
            list_when_nonzero,
            direct_mod,
            list,
        })
    }

    fn extract(self) -> Result<MeshMeta> {
        // Find the meshlet header load at byte offset `(meshlet_id << 4) + 12`
        // (or `| 12`) whose buffer also supplies `word0` at offset 0.
        for (b, block) in self.p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                let meshlet_id = match &inst.fields {
                    Fields::Smem {
                        offset, soffset, ..
                    } if matches!(
                        inst.name(),
                        "s_buffer_load_dword" | "s_buffer_load_dwordx2" | "s_buffer_load_dwordx4"
                    ) =>
                    {
                        u32::try_from(*offset)
                            .ok()
                            .and_then(|off| {
                                read_op(inst, *soffset)
                                    .and_then(|v| self.extract_header_meshlet(v, off))
                            })
                    }
                    Fields::Buffer {
                        addr,
                        soffset,
                        offset,
                        offen,
                        idxen: false,
                        lds: false,
                        tfe: false,
                        ..
                    } if matches!(
                        inst.name(),
                        "buffer_load_dword" | "buffer_load_dwordx2" | "buffer_load_dwordx4"
                    ) =>
                    {
                        let off_op = if *offen { *addr } else { *soffset };
                        read_op(inst, off_op)
                            .and_then(|v| self.extract_header_meshlet(v, u32::from(*offset)))
                    }
                    _ => None,
                };
                let Some(meshlet_id) = meshlet_id else {
                    continue;
                };
                let Some(topo_src) = self.descriptor_at((b, i)) else {
                    continue;
                };
                if !self.has_arena_word0_load(topo_src) {
                    continue;
                }
                let Some(topology) = self.resolve_descriptor(topo_src) else {
                    continue;
                };
                let Some(selection) = self.extract_selection(meshlet_id, topo_src) else {
                    bail!("unqualified meshlet group selection");
                };
                return Ok(MeshMeta {
                    topology,
                    selection,
                });
            }
        }
        bail!("unqualified mesh topology header load")
    }
}

/// Prove and extract the topology buffer and group-to-meshlet selection rules
/// from a lowered mesh vertex program.
pub(in crate::spirv) fn extract_meta(
    native: &NativeProgram,
    p: &Program,
    res: &Resources,
    io: &Io,
) -> Result<MeshMeta> {
    // owstamp:skip-begin
    if let Some(meta) = copies::extract(native, p, res, io) {
        return meta;
    }
    // owstamp:skip-end
    Analyzer::new(native, p, res, io).extract()
}

fn first_src_val(inst: &Inst) -> Option<Value> {
    match &inst.fields {
        Fields::Sop { src, .. } => src.first().and_then(|o| read_op(inst, *o)),
        Fields::Valu(v) if v.dpp.is_none() && v.sdwa.is_none() => {
            v.src.first().and_then(|o| read_op(inst, *o))
        }
        _ => None,
    }
}

fn read_op(inst: &Inst, op: Operand) -> Option<Value> {
    match op {
        Operand::Scalar { code, .. } => inst.read(Reg::S(code)),
        Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
        _ => None,
    }
}

fn const_u32(op: Operand) -> Option<u32> {
    match op {
        Operand::Literal(n) => Some(n),
        Operand::Const(c @ 128..=192) => Some(u32::from(c) - 128),
        Operand::Const(c @ 193..=208) => Some((192i32 - i32::from(c)) as u32),
        Operand::Scalar {
            code: gfx10::NULL, ..
        } => Some(0),
        _ => None,
    }
}

fn val_and_const(inst: &Inst, a: Operand, b: Operand) -> Option<(Value, u32)> {
    if let (Some(v), Some(k)) = (read_op(inst, a), const_u32(b)) {
        return Some((v, k));
    }
    if let (Some(k), Some(v)) = (const_u32(a), read_op(inst, b)) {
        return Some((v, k));
    }
    None
}
