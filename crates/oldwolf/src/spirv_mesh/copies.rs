//! Mesh shaders the first translation always replays: groups that hold
//! several copies of one small meshlet, and triangle loads that fetch their
//! descriptor again ([`super::super::packed::window`]).
//!
//! The title draws a mesh of one small meshlet `1 << shift` times per group:
//! lane `l` works on copy `l / vertices` of the group and vertex
//! `l % vertices`, and its triangle `l` names the vertices of copy
//! `l / triangles`. The lane arithmetic is the shader's own, so a vertex
//! shader that is told its lane needs nothing else. What the runtime has to
//! know is the shift, to repeat the meshlet's triangles, and, where a group
//! is one meshlet of a larger mesh, which one.

use std::collections::HashMap;

use anyhow::{Context, Result, bail, ensure};
use victory_shader::{
    gfx10::{self, Fields, Operand},
    ir::{Inst, Program, Value},
    io::Io,
    native::{NativeProgram, StageIo},
    resource::{Resources, Source},
};

use super::super::packed::{bounds_exports, window};
use super::{Analyzer, ConstExpr, ListSource, MeshDescriptor, MeshMeta, MeshSelection, const_u32, read_op, val_and_const};

const NOP: u32 = 0xbf80_0000;
/// The word's bit for a list of elements, and for one that a record on the
/// GPU places.
const LISTED: u32 = 0x1000_0000;
const RECORDED: u32 = 0x0800_0000;

/// How a shader with copies picks what a group draws. Its word is a root
/// constant: bits 29 to 31 are the shift.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Copies {
    pub slot: u8,
    pub dword: u32,
    pub lists: Option<CopyLists>,
}

/// Where element `e` of a draw finds its entry: the low half is the meshlet.
/// Without a list, or where the entry is negative, it is `e` modulo the
/// number of meshlets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyLists {
    /// The list if the word is [`LISTED`] but not [`RECORDED`].
    pub near: ListSource,
    /// The buffer of records, and the byte offset of the draw's: the low 15
    /// bits times 16 are the first entry, or all set for no list.
    pub record: MeshDescriptor,
    pub record_at: ConstExpr,
    /// The buffer and the byte offset in it that hold the index of the
    /// recorded list's descriptor, 32 bytes each, from `near`'s base.
    pub index: MeshDescriptor,
    pub index_at: u32,
}

/// What the word asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Listing {
    None,
    Near,
    Recorded,
}

impl Copies {
    pub fn shift(self, word: u32) -> u8 {
        (word >> 29) as u8
    }

    pub fn listing(self, word: u32) -> Listing {
        match self.lists {
            Some(_) if word & LISTED != 0 && word & RECORDED != 0 => Listing::Recorded,
            Some(_) if word & LISTED != 0 => Listing::Near,
            _ => Listing::None,
        }
    }
}

/// Keeps the console's vertex calculations and takes out what only a mesh
/// shader can do. `None` for programs [`super::vertex_only`] handles.
pub(in crate::spirv) fn vertex_only(native: &mut NativeProgram) -> Result<Option<()>> {
    let StageIo::Ms(mesh) = &native.io else { bail!("missing mesh I/O") };
    ensure!(
        native.wave64
            && mesh.threads == 128
            && mesh.max_vertices == 128
            && mesh.max_primitives == 128
            && mesh.topology == 2
            && mesh.lds_bytes == 0,
        "mesh needs a different workgroup layout"
    );
    ensure!(mesh.outputs.iter().all(|output| output.param & 0x80 == 0), "per-primitive mesh parameter");
    let patched = native.patched_code();
    let insts = gfx10::decode(&patched)?;
    if super::super::packed::sources(&insts).next().is_some() {
        return Ok(None);
    }
    let mut starts = window::sources(&insts);
    let (cut, _) = starts.next().context("unqualified packed triangle source")?;
    ensure!(
        starts.next().is_none() && bounds_exports(&insts) == 1,
        "multiple triangle producers or unqualified bounds"
    );
    ensure!(insts.last().is_some_and(|inst| inst.name() == Some("s_endpgm")), "missing vertex termination");

    // The lanes past the group's vertices export nothing on the console, and
    // no lane does in a group whose counts are out of range. Their guard
    // stays, but not as a branch: `export` turns it into a position that
    // draws nothing.
    let mut patch = |at: usize, bytes: usize| -> Result<()> {
        let code = native.code.get_mut(at..at + bytes).context("mesh code out of range")?;
        for word in code.chunks_exact_mut(4) {
            word.copy_from_slice(&NOP.to_le_bytes());
        }
        Ok(())
    };
    let idle = |inst: &gfx10::Instruction| {
        matches!(inst.name(), Some("s_nop" | "s_waitcnt" | "s_waitcnt_vscnt" | "s_waitcnt_expcnt"))
    };
    // Without its branch the guard still masks what runs under it.
    let moves = |inst: &gfx10::Instruction| idle(inst) || inst.name() == Some("v_mov_b32");
    let (mut guarded, mut placed) = (false, 0);
    for (i, inst) in insts.iter().enumerate() {
        let gone = match inst.fields(true) {
            Fields::Exp { target: 20, .. } | Fields::Exp { target: 12, src: [None, None, None, None], .. } => true,
            Fields::Exp { target: target @ (12..=15 | 32..=63), src, compr, .. } => {
                ensure!(!compr, "a compressed mesh export");
                if target == 12 {
                    ensure!(src.iter().all(Option::is_some), "unqualified position export");
                    placed += 1;
                }
                // One guard for all of them, right before the first.
                if !std::mem::replace(&mut guarded, true) {
                    let branch = insts[..i].iter().rfind(|inst| !moves(inst)).context("missing vertex export guard")?;
                    ensure!(
                        branch.name() == Some("s_cbranch_execz") && branch.offset > cut,
                        "unqualified vertex export guard"
                    );
                    ensure!(
                        insts[i..].iter().all(|inst| {
                            moves(inst) || inst.name() == Some("s_endpgm") || matches!(inst.fields(true), Fields::Exp { target: 12..=15 | 32..=63, .. })
                        }),
                        "mesh exports need additional handling"
                    );
                    patch(branch.offset, 4)?;
                }
                false
            }
            Fields::Exp { .. } => bail!("mesh exports need additional handling"),
            _ => matches!(inst.name(), Some("s_barrier" | "s_sendmsg")),
        };
        if gone {
            ensure!(inst.offset > cut, "a mesh export before the triangle load");
            let end = insts.get(i + 1).map_or(inst.offset + 4, |next| next.offset);
            patch(inst.offset, end - inst.offset)?;
        }
    }
    ensure!(placed == 1, "missing complete vertex position export");
    Ok(Some(()))
}

/// Where the exports start in a program whose groups are its meshlets.
/// `vertex_only` goes on from the position export, though parameters and
/// constants moved for them may come before it, behind the same lane guard.
pub(super) fn exports(insts: &[gfx10::Instruction], cut: usize, pos: usize) -> Result<usize> {
    let param = |inst: &gfx10::Instruction| matches!(inst.fields(true), Fields::Exp { target: 13..=15 | 32..=63, .. });
    let own = |inst: &gfx10::Instruction| {
        inst.offset > cut
            && (param(inst)
                || inst.name().is_some_and(|name| {
                    matches!(name, "s_nop" | "s_waitcnt" | "s_waitcnt_vscnt" | "s_waitcnt_expcnt")
                        || name.starts_with("v_") && !name.starts_with("v_cmp") && !name.contains("lane")
                }))
    };
    let from = pos - insts[..pos].iter().rev().take_while(|inst| own(inst)).count();
    let skipped: Vec<_> = insts[..from].iter().filter(|inst| inst.offset > cut).collect();
    ensure!(!skipped.iter().any(|inst| param(inst)), "a mesh export outside the export sequence");
    // What the skipped triangle code leaves in a register is no output,
    // unless nothing else was made of it.
    let mut made: HashMap<u8, bool> = HashMap::new();
    for inst in skipped {
        let (writes, reads) = vgprs(inst);
        for r in reads {
            made.entry(r).and_modify(|read| *read = true);
        }
        made.extend(writes.into_iter().map(|r| (r, false)));
    }
    for inst in &insts[from..] {
        let (writes, reads) = vgprs(inst);
        ensure!(reads.iter().all(|r| made.get(r) != Some(&false)), "an output from the skipped triangle code");
        for r in writes {
            made.remove(&r);
        }
    }
    Ok(from)
}

/// The VGPRs an instruction writes and reads.
fn vgprs(inst: &gfx10::Instruction) -> (Vec<u8>, Vec<u8>) {
    let load = inst.name().is_some_and(|name| name.contains("load"));
    let (writes, reads): (Vec<Option<Operand>>, Vec<Option<Operand>>) = match inst.fields(true) {
        Fields::Valu(f) => (vec![f.dst], f.src.into_iter().map(Some).collect()),
        Fields::Buffer { data, addr, .. } if load => (vec![data], vec![Some(addr)]),
        Fields::Buffer { data, addr, .. } => (vec![], vec![data, Some(addr)]),
        Fields::Ds { dst, addr, data, .. } => (vec![dst], data.into_iter().map(Some).chain([addr]).collect()),
        Fields::Exp { src, .. } => (vec![], src.to_vec()),
        _ => (vec![], vec![]),
    };
    let regs = |all: Vec<Option<Operand>>| {
        all.into_iter()
            .flatten()
            .filter_map(|op| match op {
                Operand::Vector { reg, dwords } => Some(reg..reg.saturating_add(dwords)),
                _ => None,
            })
            .flatten()
            .collect()
    };
    (regs(writes), regs(reads))
}

/// The draw of a program with copies, `None` for any other.
pub(in crate::spirv) fn extract(native: &NativeProgram, p: &Program, res: &Resources, io: &Io) -> Option<Result<MeshMeta>> {
    if !crate::spirv::v2_part("own") {
        return None;
    }
    let shifts = || {
        p.blocks.iter().flat_map(|b| &b.insts).filter(|inst| {
            inst.name() == "s_lshr_b32"
                && matches!(&inst.fields, Fields::Sop { src, .. } if src.get(1).and_then(|&op| const_u32(op)) == Some(29))
        })
    };
    shifts().next()?;
    let a = Analyzer::new(native, p, res, io);
    let mut found = shifts().filter_map(|inst| {
        let v = inst.writes.first()?.1;
        let e = a.trace_const_expr(v, 0)?;
        (e.rshift == 29 && e.mask == 7 && e.lshift == 0 && e.add == 0).then_some((v, e))
    });
    let (shift, word) = found.next()?;
    if found.next().is_some() {
        return Some(Err(anyhow::anyhow!("two copy shifts")));
    }
    Some(a.copies(shift, word))
}

/// The vertex and triangle counts lanes read from the meshlet's header. All
/// lanes of a group read the same one: the copies are of one meshlet, the
/// title counts them by meshlet 0's header, and the runtime draws copies
/// only of meshes that have no other.
pub(in crate::spirv) fn header_values(p: &Program) -> Vec<Value> {
    let mut all = Vec::new();
    for inst in p.blocks.iter().flat_map(|b| &b.insts) {
        if let Fields::Buffer { offset: 12, offen: true, idxen: false, .. } = &inst.fields
            && inst.name() == "buffer_load_dwordx2"
        {
            all.extend(inst.writes.iter().map(|w| w.1));
        }
    }
    all
}

impl Analyzer<'_> {
    fn def(&self, v: Value) -> Option<&Inst> {
        self.inst_defs.get(&v).map(|&site| self.inst(site))
    }

    /// The operands of the plain VALU instruction `name` that defines `v`.
    fn valu(&self, v: Value, name: &str) -> Option<(&Inst, &[Operand])> {
        let inst = self.def(v)?;
        match &inst.fields {
            Fields::Valu(f) if inst.name() == name && f.dpp.is_none() && f.sdwa.is_none() && !f.clamp && f.omod == 0 => {
                Some((inst, &f.src))
            }
            _ => None,
        }
    }

    fn sop(&self, v: Value, name: &str) -> Option<(&Inst, &[Operand])> {
        let inst = self.def(v)?;
        match &inst.fields {
            Fields::Sop { src, .. } if inst.name() == name => Some((inst, src)),
            _ => None,
        }
    }

    /// `v` with moves between registers taken off.
    fn moved(&self, mut v: Value) -> Value {
        for _ in 0..4 {
            let from = ["v_mov_b32", "v_readfirstlane_b32"]
                .into_iter()
                .find_map(|n| self.valu(v, n))
                .or_else(|| self.sop(v, "s_mov_b32"))
                .and_then(|(inst, src)| read_op(inst, *src.first()?));
            match from {
                Some(from) => v = from,
                None => break,
            }
        }
        v
    }

    /// A constant, also one that a move put in a register.
    fn constant(&self, inst: &Inst, op: Operand) -> Option<u32> {
        const_u32(op).or_else(|| {
            let from = self.def(read_op(inst, op)?)?;
            match &from.fields {
                Fields::Sop { src, .. } if from.name() == "s_mov_b32" => const_u32(*src.first()?),
                Fields::Sop { imm: Some(imm), .. } if from.name() == "s_movk_i32" => Some(*imm as i16 as u32),
                _ => None,
            }
        })
    }

    /// `(x, m)` where `v` is `x % m` as the console's compiler divides: an
    /// estimate, then two corrections by one `m`.
    fn remainder(&self, v: Value) -> Option<(Value, Value)> {
        let mut v = v;
        let mut m = None;
        for _ in 0..2 {
            let (inst, src) = self.valu(v, "v_cndmask_b32")?;
            let (more, less) = (read_op(inst, *src.first()?)?, read_op(inst, *src.get(1)?)?);
            let (sub, by) = self.valu(less, "v_subrev_nc_u32")?;
            let one = read_op(sub, *by.first()?)?;
            if read_op(sub, *by.get(1)?)? != more || m.is_some_and(|m| m != one) {
                return None;
            }
            m = Some(one);
            v = more;
        }
        let (sub, src) = self.valu(v, "v_sub_nc_u32")?;
        let (x, whole) = (read_op(sub, *src.first()?)?, read_op(sub, *src.get(1)?)?);
        let (mul, by) = self.valu(whole, "v_mul_lo_u32")?;
        (read_op(mul, *by.get(1)?)? == m?).then_some((x, m?))
    }

    fn copies(&self, shift: Value, word: ConstExpr) -> Result<MeshMeta> {
        // The header each lane reads, by its own meshlet.
        let mut header = None;
        for (b, block) in self.p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                if let Fields::Buffer { addr, soffset, offset: 12, offen: true, idxen: false, lds: false, tfe: false, .. } = &inst.fields
                    && inst.name() == "buffer_load_dwordx2"
                    && const_u32(*soffset) == Some(0)
                    && let Some(at) = read_op(inst, *addr)
                    && let Some((shl, src)) = self.valu(at, "v_lshlrev_b32")
                    && src.first().and_then(|&op| const_u32(op)) == Some(4)
                    && let Some(meshlet) = src.get(1).and_then(|&op| read_op(shl, op))
                {
                    ensure!(header.replace(((b, i), meshlet)).is_none(), "two copy headers");
                }
            }
        }
        let (site, meshlet) = header.context("missing copy header load")?;
        let topo = self.descriptor_at(site).context("untracked mesh topology")?;
        ensure!(self.has_arena_word0_load(topo), "unqualified mesh topology header load");
        let topology = self.resolve_descriptor(topo).context("unqualified mesh topology descriptor")?;
        // The counts lanes are divided by are meshlet 0's.
        let first = self.p.blocks.iter().enumerate().any(|(b, block)| {
            block.insts.iter().enumerate().any(|(i, inst)| {
                matches!(&inst.fields, Fields::Smem { offset: 12, soffset, .. }
                    if const_u32(*soffset) == Some(0) || matches!(soffset, Operand::Scalar { code: gfx10::NULL, .. }))
                    && inst.name() == "s_buffer_load_dword"
                    && self.descriptor_at((b, i)).and_then(|d| self.resolve_descriptor(d)) == Some(topology)
            })
        });
        ensure!(first, "missing first header load");

        // The lane's element: the group, or its first copy plus the lane's.
        let is_group = |v: Value| self.group_vals.contains(&self.moved(v));
        let is_first = |v: Value| {
            self.sop(v, "s_lshl_b32").is_some_and(|(inst, src)| {
                src.first().and_then(|&op| read_op(inst, op)).is_some_and(is_group)
                    && src.get(1).and_then(|&op| read_op(inst, op)) == Some(shift)
            })
        };
        let is_copy = |v: Value| {
            self.valu(v, "v_add_nc_u32").is_some_and(|(inst, src)| {
                src.iter().filter_map(|&op| read_op(inst, op)).any(is_first)
            })
        };
        let element = |v: Value| -> bool {
            self.phi(v).is_some_and(|args| {
                matches!(args, [a, b] if is_copy(*a) && is_group(*b) || is_copy(*b) && is_group(*a))
            })
        };

        let lists = if let Some((x, m)) = self.remainder(meshlet) {
            ensure!(element(x) && self.is_meshlet_count(m, topo), "unqualified copy element");
            None
        } else {
            let args = self.phi(meshlet).context("unqualified meshlet of a copy")?;
            let [a, b] = *args else { bail!("unqualified meshlet of a copy") };
            // Where a lane has an entry its low half replaces the element.
            let pick = |a: Value, b: Value| self.remainder(b).filter(|r| r.0 == a);
            let (entry, m) = pick(a, b).or_else(|| pick(b, a)).context("unqualified meshlet of a copy")?;
            ensure!(self.is_meshlet_count(m, topo), "unqualified meshlet count");
            let (half, src) = self.valu(entry, "v_and_b32").context("unqualified list entry")?;
            let (word, mask) = src.first().zip(src.get(1)).and_then(|(&x, &y)| val_and_const(half, x, y)).context("unqualified list entry")?;
            let old = half.writes.first().and_then(|w| half.read(w.0)).context("unqualified list entry")?;
            ensure!(mask == 0xffff && element(old), "unqualified copy element");
            Some(self.lists(word, &element)?)
        };
        Ok(MeshMeta {
            topology,
            selection: MeshSelection::Copies(Copies { slot: word.slot, dword: word.dword, lists }),
        })
    }

    fn phi(&self, v: Value) -> Option<&[Value]> {
        self.phi_defs.get(&v).map(|&(b, k)| self.p.blocks[b].phis[k].args.as_slice())
    }

    /// The two lists `entry` can come from.
    fn lists(&self, entry: Value, element: &dyn Fn(Value) -> bool) -> Result<CopyLists> {
        let mut load = None;
        for &arg in self.phi(entry).context("unqualified list entry")? {
            let none = self.valu(arg, "v_mov_b32").is_some_and(|(_, src)| src.first().and_then(|&op| const_u32(op)) == Some(u32::MAX));
            if !none {
                ensure!(load.replace(arg).is_none(), "two list loads");
            }
        }
        let load = load.context("missing list load")?;
        let site = *self.inst_defs.get(&load).context("missing list load")?;
        let inst = self.inst(site);
        let Fields::Buffer { addr, soffset, offset: 0, offen: false, idxen: true, lds: false, tfe: false, .. } = &inst.fields else {
            bail!("unqualified list load")
        };
        ensure!(inst.name() == "buffer_load_format_x" && const_u32(*soffset) == Some(0), "unqualified list load");
        let at = read_op(inst, *addr).context("unqualified list index")?;
        let (Some([at0, at1]), Some(Source::Phi { args, .. })) = (self.phi(at), self.descriptor_at(site)) else {
            bail!("unqualified list choice")
        };
        let [from0, from1] = args.as_slice() else { bail!("unqualified list choice") };
        let read = |near_at: Value, near_from: &Source, far_at: Value, far_from: &Source| -> Option<CopyLists> {
            let near = self.resolve_descriptor(near_from)?;
            let MeshDescriptor::Indexed { table_slot, heap, expr, byte_offset: 0 } = near else { return None };
            if (expr.lshift, expr.add) != (5, 0) {
                return None;
            }
            let (add, src) = self.valu(near_at, "v_add_nc_u32")?;
            let mut base = None;
            for v in src.iter().filter_map(|&op| read_op(add, op)) {
                if !element(v) {
                    base = Some(self.trace_const_expr(v, 0)?);
                }
            }

            let Source::Loaded { load, first: 0 } = *far_from else { return None };
            let address = self.scalar_addr(load)?;
            let e = self.native.layout.get(address.param)?;
            if e.slot != table_slot
                || (e.root == victory_shader::native::RootType::ResourceHeap) != heap
                || address.offset != 0
                || address.dynamic2.is_some()
            {
                return None;
            }
            let (shl, src) = self.sop(address.dynamic?, "s_lshl_b32")?;
            if const_u32(*src.get(1)?)? != 5 {
                return None;
            }
            let (index, index_at) = self.dword(read_op(shl, *src.first()?)?)?;
            let index_at = index_at.err()?;

            let (add, src) = self.valu(far_at, "v_lshl_add_u32")?;
            let first = read_op(add, *src.first()?)?;
            if const_u32(*src.get(1)?)? != 4 || !self.clamped(read_op(add, *src.get(2)?)?, element) {
                return None;
            }
            let (and, src) = self.sop(first, "s_and_b32")?;
            let record = match (self.constant(and, *src.first()?), self.constant(and, *src.get(1)?)) {
                (Some(0x7fff), None) => read_op(and, *src.get(1)?)?,
                (None, Some(0x7fff)) => read_op(and, *src.first()?)?,
                _ => return None,
            };
            let (record, record_at) = self.dword(record)?;
            let record_at = self.trace_const_expr(record_at.ok()?, 0)?;
            Some(CopyLists {
                near: ListSource { descriptor: near, base_elem: base, base_const: 0, entry_mask: 0xffff },
                record,
                record_at,
                index,
                index_at,
            })
        };
        let lists = read(*at0, from0, *at1, from1)
            .or_else(|| read(*at1, from1, *at0, from0))
            .context("unqualified copy lists")?;
        let mut flags = 0;
        for b in 0..self.p.blocks.len() {
            if let Some((slot, dword, mask, _)) = self.extract_branch_flag(b)
                && (slot, dword) == (lists.record_at.slot, lists.record_at.dword)
            {
                flags |= mask;
            }
        }
        ensure!(flags & (LISTED | RECORDED) == LISTED | RECORDED, "unqualified copy flags");
        Ok(lists)
    }

    /// The element, or the last recorded one if that is lower.
    fn clamped(&self, v: Value, element: &dyn Fn(Value) -> bool) -> bool {
        let one = |v: Value| element(self.moved(v)) || self.valu(v, "v_min_u32")
            .is_some_and(|(inst, src)| src.iter().filter_map(|&op| read_op(inst, op)).any(element));
        one(v) || self.phi(v).is_some_and(|args| args.iter().all(|&a| one(a)))
    }

    /// The buffer and the byte offset (computed, or fixed) of the dword that
    /// `v` is loaded from.
    fn dword(&self, v: Value) -> Option<(MeshDescriptor, Result<Value, u32>)> {
        let &site = self.inst_defs.get(&v)?;
        let inst = self.inst(site);
        let Fields::Smem { offset, soffset, .. } = &inst.fields else { return None };
        if inst.name() != "s_buffer_load_dword" {
            return None;
        }
        let buffer = self.resolve_descriptor(self.descriptor_at(site)?)?;
        match read_op(inst, *soffset) {
            Some(at) if *offset == 0 => Some((buffer, Ok(at))),
            None => Some((buffer, Err(u32::try_from(*offset).ok()?))),
            Some(_) => None,
        }
    }
}
