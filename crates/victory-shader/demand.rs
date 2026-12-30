//! Which lanes still read a VGPR value.
//!
//! A vector write under EXEC keeps the register's old value in the lanes it
//! skips, and a join keeps what each way in left there. The console pays
//! nothing for either: the register is there. A host compiler sees a value
//! that must stay alive up to the merge, though most of the time every later
//! read is under the same mask as the write and no lane ever looks at it.
//!
//! [`thin`] follows the reads backwards, each with the lanes it is made in
//! (a [`Bool`]), and reports the writes whose old value no lane reads and the
//! joins' ways in whose value no lane reads.
//!
//! Outside `src`, whose files make up the compiler stamp: programs
//! translated without it keep theirs.

use std::collections::HashSet;
// owstamp:skip-begin owstamp:skip-v2-begin
use std::collections::HashMap;
// owstamp:skip-end owstamp:skip-v2-end

use super::{Atom, Bool, Bools, LaneExit, Map, Structured};
use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Program, Reg, Value};

/// A join argument no lane reads.
pub const NOTHING: Value = Value(u32::MAX);

/// What [`thin`] found.
#[derive(Debug, Default)]
pub struct Thin {
    /// VGPR values whose write needs no old value.
    pub whole: HashSet<Value>,
    /// Old-value reads dropped from instructions.
    pub reads: usize,
    /// Join arguments replaced by [`NOTHING`].
    pub joins: usize,
}

/// Past this many nodes a condition is taken as "every lane".
const MAX_SIZE: usize = 1 << 10;
// owstamp:skip-begin owstamp:skip-v2-begin
/// Nodes of a function a [`Choice`] is looked for, and the atoms of one it is
/// taken apart by.
const MAX_CHOICE: usize = 1 << 8;
const MAX_ATOMS: usize = 16;
// owstamp:skip-end owstamp:skip-v2-end
/// Past this many new nodes the pass gives up.
const MAX_GROWTH: usize = 1 << 19;

struct Pass<'a> {
    p: &'a Program,
    st: &'a mut Structured,
    order: Vec<usize>,
    /// Natural loops: header, then membership per block.
    loops: Vec<(usize, Vec<bool>)>,
    /// Per block, the loops it is in.
    inside: Vec<Vec<usize>>,
    home: Map<Value, usize>,
    /// Per atom, the blocks that define it.
    homes: Vec<[usize; 2]>,
    need: Map<Value, Bool>,
    changed: bool,
    limit: usize,
    /// Follow SGPR values instead, whose every reader is a lane in its block.
    scalars: bool,
}

const NOWHERE: usize = usize::MAX;

/// Rewrites `p`: old values no lane reads leave the instructions' reads, and
/// join arguments no lane reads become [`NOTHING`]. `live` tells per block
/// and instruction whether anything is made of it; `fixed` are values read in
/// ways this pass does not see. `None` when the program is too large.
pub fn thin(
    p: &Program,
    st: &mut Structured,
    live: &[Vec<bool>],
    fixed: &[Value],
) -> Option<(Program, Thin)> {
    let mut pass = begin(p, st, fixed);
    pass.solve(live)?;
    pass.rewrite(live)
}

/// `p` with the ways into its SGPR joins that no lane reads made [`NOTHING`],
/// of those that bring one of `junk`. `fixed` as for [`thin`]. For programs
/// whose lanes run on their own: a join's value is then the one its lane
/// came with.
pub fn thin_scalars(
    p: &Program,
    st: &mut Structured,
    live: &[Vec<bool>],
    fixed: &[Value],
    junk: &HashSet<Value>,
) -> Option<Program> {
    let mut fixed = fixed.to_vec();
    fixed.extend(st.bools.atoms.iter().flat_map(|&a| match a {
        Atom::Uniform(v) | Atom::Lane(v) | Atom::Quad(v) => [Some(v), None],
        Atom::Opaque(v, h) => [Some(v), Some(h)],
        Atom::Phi(_) | Atom::Constant(_) => [None; 2],
    }).flatten());
    let mut pass = begin(p, st, &fixed);
    pass.scalars = true;
    pass.solve(live)?;
    let mut out = p.clone();
    for b in pass.order.clone() {
        for (k, phi) in p.blocks[b].phis.iter().enumerate() {
            if !matches!(phi.reg, Reg::S(_)) {
                continue;
            }
            for (n, &q) in p.blocks[b].preds.iter().enumerate() {
                if junk.contains(&phi.args[n]) && pass.over(phi.value, q, b) == Bool::FALSE {
                    out.blocks[b].phis[k].args[n] = NOTHING;
                }
            }
        }
    }
    (!pass.st.bools.overflow).then_some(out)
}

fn begin<'a>(p: &'a Program, st: &'a mut Structured, fixed: &[Value]) -> Pass<'a> {
    let order = crate::ir::reverse_postorder(&p.blocks);
    let (loops, inside) = natural_loops(p, &order);
    let mut home = Map::default();
    for (b, block) in p.blocks.iter().enumerate() {
        for phi in &block.phis {
            home.insert(phi.value, b);
        }
        for &(_, v) in block.insts.iter().flat_map(|i| &i.writes) {
            home.insert(v, b);
        }
    }
    let at = |v: Value| home.get(&v).copied().unwrap_or(NOWHERE);
    let homes = st
        .bools
        .atoms
        .iter()
        .map(|&a| match a {
            Atom::Lane(v) | Atom::Uniform(v) | Atom::Phi(v) | Atom::Quad(v) => [at(v), NOWHERE],
            Atom::Opaque(v, h) => [at(v), at(h)],
            Atom::Constant(_) => [NOWHERE; 2],
        })
        .collect();
    let limit = st.bools.nodes.len() + MAX_GROWTH;
    let mut pass = Pass {
        p,
        st,
        order,
        loops,
        inside,
        home,
        homes,
        need: Map::default(),
        changed: false,
        limit,
        scalars: false,
    };
    for &v in fixed {
        pass.need.insert(v, Bool::TRUE);
    }
    pass
}

pub(super) fn natural_loops(p: &Program, order: &[usize]) -> (Vec<(usize, Vec<bool>)>, Vec<Vec<usize>>) {
    let n = p.blocks.len();
    let mut index = vec![NOWHERE; n];
    for (i, &b) in order.iter().enumerate() {
        index[b] = i;
    }
    let mut loops: Vec<(usize, Vec<bool>)> = Vec::new();
    for &h in order {
        let mut stack: Vec<usize> = p.blocks[h]
            .preds
            .iter()
            .copied()
            .filter(|&q| index[q] != NOWHERE && index[q] >= index[h])
            .collect();
        if stack.is_empty() {
            continue;
        }
        let mut member = vec![false; n];
        member[h] = true;
        while let Some(b) = stack.pop() {
            if !std::mem::replace(&mut member[b], true) {
                stack.extend(p.blocks[b].preds.iter().copied().filter(|&q| index[q] != NOWHERE));
            }
        }
        loops.push((h, member));
    }
    let mut inside = vec![Vec::new(); n];
    for (l, (_, member)) in loops.iter().enumerate() {
        for (b, _) in member.iter().enumerate().filter(|m| *m.1) {
            inside[b].push(l);
        }
    }
    (loops, inside)
}

/// How an instruction uses the VGPRs it reads.
enum Reads {
    /// Its results are made of them, lane by lane.
    Results,
    /// It does something with them in the lanes it runs in.
    Lanes,
    /// The lanes of a quad that reach it read each other's.
    Quads,
    /// Any lane may read any other's.
    Wave,
}

fn reads(inst: &Inst) -> Reads {
    let n = inst.name();
    match &inst.fields {
        Fields::Valu(v) => {
            if v.dpp.is_some()
                || n.starts_with("v_permlane")
                || n.starts_with("v_readlane")
                || n.starts_with("v_writelane")
            {
                Reads::Wave
            } else if inst.writes.iter().all(|w| matches!(w.0, Reg::V(_))) {
                Reads::Results
            } else {
                Reads::Lanes
            }
        }
        Fields::Vintrp { .. } => Reads::Results,
        Fields::Image { .. } if n.starts_with("image_sample") || n.starts_with("image_gather4") => {
            let explicit = ["_l", "_lz", "_d", "_cd"].iter().any(|s| {
                n.ends_with(s) || n.contains(&format!("{s}_"))
            });
            if explicit { Reads::Results } else { Reads::Quads }
        }
        Fields::Image { .. } if n.starts_with("image_get_lod") => Reads::Quads,
        Fields::Image { .. } if n.starts_with("image_load") || n.starts_with("image_get_resinfo") => {
            Reads::Results
        }
        Fields::Ds { .. } if n.starts_with("ds_swizzle") || n.starts_with("ds_bpermute") || n.starts_with("ds_permute") => {
            Reads::Wave
        }
        // An address no lane needs the memory of is still read from.
        _ => Reads::Lanes,
    }
}

/// Whether the result is made of what the destination held.
fn accumulates(inst: &Inst) -> bool {
    let n = inst.name();
    matches!(&inst.fields, Fields::Valu(_))
        && (n.contains("mac_") || n.starts_with("v_dot2c") || n.starts_with("v_dot4c") || n.starts_with("v_interp_p2"))
}

/// Whether each VGPR it writes gets all its bits from `inst` in the lanes it
/// runs in, and `spirv` lowers the lanes it does not as "the old value".
fn whole(inst: &Inst) -> bool {
    let n = inst.name();
    let half = n.contains("16")
        && !n.starts_with("v_cvt_f32_")
        && !n.starts_with("v_cvt_pk")
        && !n.starts_with("v_pk_")
        && !n.starts_with("v_pack_")
        && !n.starts_with("v_dot");
    match &inst.fields {
        Fields::Valu(v) => {
            v.dpp.is_none()
                && v.sdwa.is_none_or(|s| s.dst_sel >= 6 || s.dst_unused != 2)
                && !half
                && !n.starts_with("v_movrel")
                && !n.starts_with("v_swaprel")
                && !n.starts_with("v_writelane")
                && !n.starts_with("v_permlane")
                && !n.starts_with("v_mad_mix")
                && !n.starts_with("v_fma_mix")
        }
        Fields::Vintrp { .. } => !half,
        Fields::Image { tfe, lwe, .. } => {
            !tfe && !lwe
                && (n.starts_with("image_sample")
                    || n.starts_with("image_gather4")
                    || n.starts_with("image_load")
                    || n.starts_with("image_get_"))
        }
        Fields::Buffer { tfe, lds, .. } => !tfe && !lds && n.contains("_load_") && !n.contains("d16"),
        Fields::Flat { .. } => n.contains("_load_") && !n.contains("d16"),
        _ => false,
    }
}

/// The registers `inst` reads for what it computes.
pub(super) fn operands(p: &Program, inst: &Inst) -> Vec<Reg> {
    let mut all = crate::ir::operand_reads(p, inst);
    if accumulates(inst) {
        all.extend(inst.writes.iter().map(|w| w.0).filter(|r| matches!(r, Reg::V(_))));
    }
    all
}

/// The number of an integer operand that is one.
fn constant(o: &Operand) -> Option<u32> {
    match *o {
        Operand::Literal(n) => Some(n),
        Operand::Const(n @ 128..=192) => Some(u32::from(n) - 128),
        Operand::Const(n @ 193..=208) => Some((192 - i32::from(n)) as u32),
        _ => None,
    }
}

impl Bools {
    /// `b` as lanes for which `known` holds see it.
    pub fn seen_from(&mut self, b: Bool, known: Bool) -> Bool {
        self.given(b, known)
    }

    /// Whether `h` holds in every lane `l` does; `false` where that takes too many
    /// steps to tell.
    pub fn always(&self, l: Bool, h: Bool) -> bool {
        let mut seen = HashSet::new();
        let mut stack = vec![(l, h)];
        while let Some((l, h)) = stack.pop() {
            if l == Bool::FALSE || h == Bool::TRUE || l == h || !seen.insert((l, h)) {
                continue;
            }
            if l == Bool::TRUE && h == Bool::FALSE || seen.len() > MAX_SIZE {
                return false;
            }
            let top = self.nodes[l.0 as usize].0.min(self.nodes[h.0 as usize].0);
            let ((l0, l1), (h0, h1)) = (self.split(l, top), self.split(h, top));
            stack.extend([(l0, h0), (l1, h1)]);
        }
        true
    }
}
// owstamp:skip-begin owstamp:skip-v2-begin
impl Bools {
    /// The nodes of `b` with their atoms, each before those it leads to, and
    /// `None` where there are too many.
    fn nodes_of(&self, b: Bool) -> Option<Vec<(u32, Bool)>> {
        let mut nodes = Vec::new();
        let mut seen = HashSet::from([Bool::FALSE, Bool::TRUE]);
        let mut stack = vec![b];
        while let Some(b) = stack.pop() {
            if seen.insert(b) {
                if nodes.len() == MAX_CHOICE {
                    return None;
                }
                let (v, lo, hi) = self.nodes[b.0 as usize];
                nodes.push((v, b));
                stack.extend([lo, hi]);
            }
        }
        nodes.sort_unstable();
        Some(nodes)
    }

    /// `b` with the atom `v` taken as `value`, or without it (`None`: in
    /// some lane of either kind).
    fn without(&mut self, b: Bool, v: u32, value: Option<bool>) -> Bool {
        let mut done = HashMap::from([(Bool::FALSE, Bool::FALSE), (Bool::TRUE, Bool::TRUE)]);
        let Some(nodes) = self.nodes_of(b) else {
            self.overflow = true;
            return b;
        };
        for &(at, n) in nodes.iter().rev() {
            let (_, lo, hi) = self.nodes[n.0 as usize];
            let (lo, hi) = (done[&lo], done[&hi]);
            let r = match value {
                _ if at != v => {
                    let here = self.mk(at, Bool::FALSE, Bool::TRUE);
                    self.ite(here, hi, lo)
                }
                Some(true) => hi,
                Some(false) => lo,
                None => self.or(lo, hi),
            };
            done.insert(n, r);
        }
        done[&b]
    }

    /// Where the paths through `nodes` (all of `b`) meet in two functions,
    /// constants included, the lowest such place: `b` is a choice between
    /// the two by the function above them.
    fn waist(&mut self, nodes: &[(u32, Bool)]) -> Option<Choice> {
        let mut open = vec![nodes[0].1];
        let mut found = None;
        for (i, &(_, n)) in nodes.iter().enumerate() {
            if i > 1 && open.len() == 2 {
                found = Some((i, open[0], open[1]));
            }
            open.retain(|&o| o != n);
            let (_, lo, hi) = self.nodes[n.0 as usize];
            for to in [lo, hi] {
                if !open.contains(&to) {
                    open.push(to);
                }
            }
        }
        let (i, x, y) = found?;
        let (l, h) = if y == Bool::FALSE || x == Bool::TRUE { (y, x) } else { (x, y) };
        let mut to = HashMap::from([(l, Bool::FALSE), (h, Bool::TRUE)]);
        for &(v, n) in nodes[..i].iter().rev() {
            let (_, lo, hi) = self.nodes[n.0 as usize];
            let r = self.mk(v, to[&lo], to[&hi]);
            to.insert(n, r);
        }
        Some((to[&nodes[0].1], l, h))
    }

    /// `b` as two functions of different atoms that must both hold.
    fn parts(&mut self, b: Bool, vars: &[u32]) -> Option<(Bool, Bool)> {
        let mut group: Vec<usize> = (0..vars.len()).collect();
        for (i, &x) in vars.iter().enumerate() {
            let one = [false, true].map(|value| self.without(b, x, Some(value)));
            for (j, &y) in vars.iter().enumerate().skip(i + 1) {
                if group[i] == group[j] {
                    continue;
                }
                let [f0, f1] = one.map(|f| (self.without(f, y, Some(false)), self.without(f, y, Some(true))));
                if self.and(f0.0, f1.1) != self.and(f0.1, f1.0) {
                    let (from, to) = (group[j], group[i]);
                    group.iter_mut().filter(|g| **g == from).for_each(|g| *g = to);
                }
            }
        }
        let last = *group.last()?;
        let (mut young, mut old) = (b, b);
        for (&v, &g) in vars.iter().zip(&group) {
            if g == last {
                old = self.without(old, v, None);
            } else {
                young = self.without(young, v, None);
            }
        }
        (old != Bool::TRUE && young != Bool::TRUE && !self.overflow && self.and(old, young) == b)
            .then_some((old, young))
    }

    /// How to compute `b` of smaller functions; `None` for one atom or its
    /// negation, and for a function too large to look at.
    fn choice(&mut self, b: Bool) -> Option<Choice> {
        let nodes = self.nodes_of(b)?;
        if nodes.len() < 2 || self.overflow {
            return None;
        }
        if let Some(choice) = self.waist(&nodes) {
            return (!self.overflow).then_some(choice);
        }
        let mut vars: Vec<u32> = nodes.iter().map(|n| n.0).collect();
        vars.dedup();
        if vars.len() <= MAX_ATOMS {
            if let Some((x, y)) = self.parts(b, &vars) {
                return Some((x, Bool::FALSE, y));
            }
            let not = self.not(b);
            if let Some((x, y)) = self.parts(not, &vars) {
                let y = self.not(y);
                return (!self.overflow).then_some((x, Bool::TRUE, y));
            }
        }
        let mut best: Option<(usize, u32, Bool, Bool)> = None;
        for &v in &vars {
            let (l, h) = (self.without(b, v, Some(false)), self.without(b, v, Some(true)));
            let size = self.nodes_of(l)?.len() + self.nodes_of(h)?.len();
            if best.is_none_or(|(least, ..)| size < least) {
                best = Some((size, v, l, h));
            }
        }
        let (_, v, l, h) = best?;
        let f = self.mk(v, Bool::FALSE, Bool::TRUE);
        (!self.overflow).then_some((f, l, h))
    }
}

/// A function of a lane's atoms in terms of smaller ones: the third where
/// the first holds, the second where it does not.
pub type Choice = (Bool, Bool, Bool);

/// [`Bools`] with the functions that [`Choice`]s need besides.
pub struct Choices {
    bools: Bools,
    known: HashMap<Bool, Option<Choice>>,
}

impl Choices {
    pub fn new(bools: &Bools) -> Self {
        Choices { bools: bools.clone(), known: HashMap::new() }
    }

    pub fn bools(&self) -> &Bools {
        &self.bools
    }

    pub fn choice(&mut self, b: Bool) -> Option<Choice> {
        if let Some(&choice) = self.known.get(&b) {
            return choice;
        }
        let choice = self.bools.choice(b);
        self.known.insert(b, choice);
        choice
    }
}
// owstamp:skip-end owstamp:skip-v2-end

impl Pass<'_> {
    fn bools(&mut self) -> &mut Bools {
        &mut self.st.bools
    }

    fn small(&self, b: Bool) -> bool {
        let mut seen = HashSet::new();
        let mut stack = vec![b];
        while let Some(b) = stack.pop() {
            if b == Bool::FALSE || b == Bool::TRUE || !seen.insert(b) {
                continue;
            }
            if seen.len() > MAX_SIZE {
                return false;
            }
            let (_, lo, hi) = self.st.bools.nodes[b.0 as usize];
            stack.extend([lo, hi]);
        }
        true
    }

    /// `b` in some turn of each of `turns`: their atoms quantified. The
    /// joins of `edge` (a block and the number of a way into it) read as
    /// what that way brings.
    fn carry(
        &mut self,
        b: Bool,
        turns: &[usize],
        edge: Option<(usize, usize)>,
        memo: &mut Map<Bool, Bool>,
    ) -> Bool {
        let (v, lo, hi) = self.st.bools.nodes[b.0 as usize];
        if b == Bool::FALSE || b == Bool::TRUE {
            return b;
        }
        if let Some(&r) = memo.get(&b) {
            return r;
        }
        let lo = self.carry(lo, turns, edge, memo);
        let hi = self.carry(hi, turns, edge, memo);
        let homes = self.homes[v as usize];
        let brought = edge.and_then(|(to, n)| match self.st.bools.atoms[v as usize] {
            Atom::Phi(x) if homes[0] == to => {
                self.st.phi_masks.get(&x).and_then(|m| m.get(n)).copied()
            }
            Atom::Lane(x) if self.scalars && homes[0] == to => self.decided(x, to, n),
            _ => None,
        });
        let r = if let Some(bit) = brought {
            self.bools().ite(bit, hi, lo)
        } else if homes
            .iter()
            .any(|&d| d != NOWHERE && turns.iter().any(|&l| self.loops[l].1[d]))
        {
            self.bools().or(lo, hi)
        } else {
            let x = self.bools().mk(v, Bool::FALSE, Bool::TRUE);
            self.bools().ite(x, hi, lo)
        };
        memo.insert(b, r);
        r
    }

    /// What the compare `x` of block `to` says in lanes that come its way in
    /// `n`, where that is a number the way brings against another.
    fn decided(&self, x: Value, to: usize, n: usize) -> Option<Bool> {
        let block = &self.p.blocks[to];
        let inst = block.insts.iter().find(|i| i.writes.iter().any(|w| w.1 == x))?;
        let equal = match inst.name() {
            "v_cmp_eq_u32" | "v_cmp_eq_i32" => true,
            "v_cmp_ne_u32" | "v_cmp_ne_i32" => false,
            _ => return None,
        };
        let Fields::Valu(v) = &inst.fields else { return None };
        if v.dpp.is_some() || v.sdwa.is_some() {
            return None;
        }
        let side = |o: &Operand| match *o {
            Operand::Vector { reg, dwords: 1 } => {
                let phi = block.phis.iter().find(|p| Some(p.value) == inst.read(Reg::V(reg)))?;
                let arg = phi.args[n];
                let &at = self.home.get(&arg)?;
                let i = self.p.blocks[at].insts.iter().position(|i| i.writes.iter().any(|w| w.1 == arg))?;
                let set = &self.p.blocks[at].insts[i];
                match &set.fields {
                    Fields::Valu(m)
                        if set.name() == "v_mov_b32"
                            && m.dpp.is_none()
                            && m.sdwa.is_none()
                            && self.st.guards[at][i].is_none() => constant(m.src.first()?),
                    _ => None,
                }
            }
            _ => constant(o),
        };
        let same = side(v.src.first()?)? == side(v.src.get(1)?)?;
        Some(if same == equal { Bool::TRUE } else { Bool::FALSE })
    }

    /// Adds a read of `v` in block `at`, in the lanes of `when`.
    fn read(&mut self, v: Value, at: usize, when: Bool) {
        if when == Bool::FALSE {
            return;
        }
        let Some(&home) = self.home.get(&v) else { return };
        let old = self.need.get(&v).copied().unwrap_or(Bool::FALSE);
        if old == Bool::TRUE {
            return;
        }
        let turns: Vec<usize> = self.inside[at]
            .iter()
            .copied()
            .filter(|&l| !self.loops[l].1[home])
            .collect();
        let when = if turns.is_empty() {
            when
        } else {
            self.carry(when, &turns, None, &mut Map::default())
        };
        let mut new = self.bools().or(old, when);
        if new != old {
            if !self.small(new) {
                new = Bool::TRUE;
            }
            self.need.insert(v, new);
            self.changed = true;
        }
    }

    fn need(&self, v: Value) -> Bool {
        self.need.get(&v).copied().unwrap_or(Bool::FALSE)
    }

    /// The lanes that go from `q` to `b`, by its way in `n`, and read `v`.
    fn over(&mut self, v: Value, q: usize, b: usize) -> Bool {
        let need = self.need(v);
        if need == Bool::FALSE {
            return need;
        }
        let n = self.p.blocks[b].preds.iter().position(|&x| x == q).expect("a way in");
        let turns: Vec<usize> = self.inside[b]
            .iter()
            .copied()
            .filter(|&l| !self.loops[l].1[q] || self.loops[l].0 == b)
            .collect();
        let mut c = self.carry(need, &turns, Some((b, n)), &mut Map::default());
        let reach = self.st.reach[q];
        c = self.bools().and(c, reach);
        if !self.st.wide.contains(&q)
            && let LaneExit::Branch { when, taken, not_taken } = self.st.exits[q]
            && taken != not_taken
        {
            let when = if taken == b { when } else { self.bools().not(when) };
            c = self.bools().and(c, when);
        }
        c
    }

    fn solve(&mut self, live: &[Vec<bool>]) -> Option<()> {
        let order = self.order.clone();
        for _ in 0..64 {
            self.changed = false;
            for &b in order.iter().rev() {
                for i in (0..self.p.blocks[b].insts.len()).rev() {
                    if live[b][i] {
                        self.instruction(b, i);
                    }
                }
                let block = &self.p.blocks[b];
                for phi in &block.phis {
                    let followed = if self.scalars { matches!(phi.reg, Reg::S(_)) } else { matches!(phi.reg, Reg::V(_)) };
                    if !followed || self.need(phi.value) == Bool::FALSE {
                        continue;
                    }
                    for (n, &q) in block.preds.iter().enumerate() {
                        let c = self.over(phi.value, q, b);
                        self.read(phi.args[n], q, c);
                    }
                }
                if self.st.bools.overflow || self.st.bools.nodes.len() > self.limit {
                    return None;
                }
            }
            if !self.changed {
                return Some(());
            }
        }
        None
    }

    fn instruction(&mut self, b: usize, i: usize) {
        let p = self.p;
        let inst = &p.blocks[b].insts[i];
        if self.scalars {
            let reach = self.st.reach[b];
            for &(_, v) in inst.reads.iter().filter(|r| matches!(r.0, Reg::S(_))) {
                self.read(v, b, reach);
            }
            return;
        }
        if !inst.reads.iter().any(|r| matches!(r.0, Reg::V(_))) {
            return;
        }
        let reach = self.st.reach[b];
        let guard = self.st.guards[b][i].unwrap_or(Bool::TRUE);
        let runs = self.bools().and(reach, guard);
        let mut results = Bool::FALSE;
        for &(reg, w) in &inst.writes {
            let need = if matches!(reg, Reg::V(_)) { self.need(w) } else { Bool::TRUE };
            results = self.bools().or(results, need);
        }
        let operands = operands(p, inst);
        let when = match reads(inst) {
            Reads::Results => self.bools().and(runs, results),
            Reads::Lanes => runs,
            Reads::Quads => reach,
            Reads::Wave => Bool::TRUE,
        };
        let sides = self.sides(inst, when);
        for &(reg, v) in &inst.reads {
            let Reg::V(r) = reg else { continue };
            if operands.contains(&reg) {
                let when = match sides {
                    Some([(x, a), (y, c)]) => match (x == Some(r), y == Some(r)) {
                        (true, false) => a,
                        (false, true) => c,
                        _ => when,
                    },
                    None => when,
                };
                self.read(v, b, when);
            }
            if let Some(w) = inst.write(reg) {
                let kept = self.kept(inst, w, reach, guard);
                self.read(v, b, kept);
            }
        }
    }

    /// The lanes that read, in the register of `w`, what it held before.
    fn kept(&mut self, inst: &Inst, w: Value, reach: Bool, guard: Bool) -> Bool {
        let need = self.need(w);
        let need = self.bools().and(need, reach);
        if whole(inst) {
            let skips = self.bools().not(guard);
            self.bools().and(need, skips)
        } else {
            need
        }
    }

    /// For a select: the VGPR and the lanes each side is read in.
    fn sides(&mut self, inst: &Inst, when: Bool) -> Option<[(Option<u8>, Bool); 2]> {
        let Fields::Valu(v) = &inst.fields else { return None };
        if inst.name() != "v_cndmask_b32" || v.dpp.is_some() || v.sdwa.is_some() {
            return None;
        }
        let code = match v.src.get(2) {
            Some(Operand::Scalar { code, .. }) => *code,
            _ => return None,
        };
        let lo = inst.read(Reg::S(code))?;
        let hi = if self.p.wave64 { Some(inst.read(Reg::S(code + 1))?) } else { None };
        let mask = self.st.mask_bits(lo, hi)?;
        let not = self.bools().not(mask);
        let (first, second) = (self.bools().and(when, not), self.bools().and(when, mask));
        let vgpr = |o: &Operand| match *o {
            Operand::Vector { reg, .. } => Some(reg),
            _ => None,
        };
        Some([(vgpr(&v.src[0]), first), (vgpr(&v.src[1]), second)])
    }

    fn rewrite(mut self, live: &[Vec<bool>]) -> Option<(Program, Thin)> {
        let mut out = self.p.clone();
        let mut thin = Thin::default();
        for b in self.order.clone() {
            for i in 0..self.p.blocks[b].insts.len() {
                let inst = &self.p.blocks[b].insts[i];
                if !live[b][i] || !whole(inst) {
                    continue;
                }
                let reach = self.st.reach[b];
                let guard = self.st.guards[b][i].unwrap_or(Bool::TRUE);
                let operands = operands(self.p, inst);
                for &(reg, w) in &inst.writes {
                    if !matches!(reg, Reg::V(_)) || self.kept(inst, w, reach, guard) != Bool::FALSE {
                        continue;
                    }
                    if guard != Bool::TRUE {
                        thin.whole.insert(w);
                    }
                    if !operands.contains(&reg) {
                        out.blocks[b].insts[i].reads.retain(|r| r.0 != reg);
                        thin.reads += 1;
                    }
                }
            }
            for k in 0..self.p.blocks[b].phis.len() {
                let phi = &self.p.blocks[b].phis[k];
                if !matches!(phi.reg, Reg::V(_)) {
                    continue;
                }
                for (n, &q) in self.p.blocks[b].preds.iter().enumerate() {
                    if self.over(phi.value, q, b) == Bool::FALSE {
                        out.blocks[b].phis[k].args[n] = NOTHING;
                        thin.joins += 1;
                    }
                }
            }
        }
        (!self.st.bools.overflow).then_some((out, thin))
    }
}
