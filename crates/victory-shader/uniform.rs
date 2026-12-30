//! VGPR values that are the same in every lane that reads them.
//!
//! The console's compiler moves a value it computed in VGPRs back to an SGPR
//! with `v_readfirstlane_b32` when it knows all lanes hold the same. A host
//! compiler that sees a wave operation instead of the value itself must
//! assume the operation matters, and one that leaves helper lanes out gives
//! a wave of helper lanes nothing. Where the value is provably the same, the
//! lane's own is the answer.
//!
//! Outside `src`: see `demand`.

use std::collections::HashSet;

use super::demand::{NOTHING, natural_loops, operands};
use super::{Atom, Bool, Bools, LaneExit, Map, Structured};
use crate::gfx10::{Fields, Operand};
use crate::ir::{EXEC, Inst, Program, Reg, VCC, Value};

const EXEC_HI: u8 = EXEC + 1;

/// Blocks times divergent branches the pass looks at.
const MAX_WORK: usize = 1 << 25;

struct Pass<'a> {
    p: &'a Program,
    st: &'a Structured,
    whole: &'a HashSet<Value>,
    order: Vec<usize>,
    index: Vec<usize>,
    loops: Vec<(usize, Vec<bool>)>,
    inside: Vec<Vec<usize>>,
    home: Map<Value, usize>,
    /// SGPRs set before the program starts, and VGPR values that are one number.
    scalars: HashSet<Value>,
    /// Values and compare results that may differ between lanes.
    varying: HashSet<Value>,
    /// Loops whose lanes may leave in different turns.
    ragged: Vec<bool>,
    /// Blocks whose lanes may come different ways.
    joins: Vec<bool>,
    /// Blocks whose branch is known to split lanes.
    split: Vec<bool>,
    bools: Map<Bool, bool>,
    /// With `loads`: the conditions, to read each as the lanes of its block do.
    seen: Option<Bools>,
    loads: bool,
    changed: bool,
}

/// What each `v_readfirstlane_b32` of `p` returns whose every reading lane
/// holds the value read. `p` is the program `demand::thin` leaves and
/// `whole` the writes it found to need no old value. `wave` holds the VGPR
/// values known to be one number for the whole wave. With `loads`, a buffer
/// load from one address gives every lane the same: the program must not
/// write what it loads.
pub fn own_reads(p: &Program, st: &Structured, whole: &HashSet<Value>, wave: &[Value], loads: bool) -> HashSet<Value> {
    let order = crate::ir::reverse_postorder(&p.blocks);
    let (loops, inside) = natural_loops(p, &order);
    let n = p.blocks.len();
    let mut index = vec![usize::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        index[b] = i;
    }
    let mut home = Map::default();
    for (b, block) in p.blocks.iter().enumerate() {
        for phi in &block.phis {
            home.insert(phi.value, b);
        }
        for &(_, v) in block.insts.iter().flat_map(|i| &i.writes) {
            home.insert(v, b);
        }
    }
    let mut pass = Pass {
        p,
        st,
        whole,
        order,
        index,
        ragged: vec![false; loops.len()],
        loops,
        inside,
        home,
        scalars: p.inputs.iter().filter(|i| !matches!(i.0, Reg::V(_))).map(|i| i.1).chain(wave.iter().copied()).collect(),
        varying: HashSet::new(),
        joins: vec![false; n],
        split: vec![false; n],
        bools: Map::default(),
        seen: loads.then(|| st.bools.clone()),
        loads,
        changed: true,
    };
    let mut work = 0;
    while pass.changed {
        pass.changed = false;
        pass.bools.clear();
        for b in pass.order.clone() {
            pass.block(b);
        }
        for b in pass.order.clone() {
            if let LaneExit::Branch { when, taken, not_taken } = st.exits[b]
                && taken != not_taken
                && !pass.split[b]
                && !pass.same(when, b)
            {
                work += n;
                if work > MAX_WORK {
                    return HashSet::new();
                }
                pass.split[b] = true;
                pass.changed = true;
                pass.spread(b, taken, not_taken);
            }
        }
    }
    let mut own = HashSet::new();
    for &b in &pass.order {
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            if inst.name() == "v_readfirstlane_b32"
                && st.guards[b][i].is_none()
                && pass.steady(inst, b)
            {
                own.extend(inst.writes.iter().map(|w| w.1));
            }
        }
    }
    own
}

/// What each `v_readfirstlane_b32` returns in the loops that serve the lanes
/// of a wave one value at a time: a block that turns until the first lane's
/// value is the lane's own. In the turn a lane leaves by, whose results are
/// the ones it keeps, the value read is its own, so it may as well read that
/// and leave at once. (As in `resource::Tracker::waterfall`, the block is
/// taken to hold nothing that adds up over the turns a lane waits through.)
pub fn own_turns(p: &Program, st: &Structured) -> HashSet<Value> {
    let mut own = HashSet::new();
    for (b, block) in p.blocks.iter().enumerate() {
        let leaves = match st.exits[b] {
            LaneExit::Branch { when, taken, not_taken } if taken == b && not_taken != b => (when, false),
            LaneExit::Branch { when, taken, not_taken } if taken != b && not_taken == b => (when, true),
            _ => continue,
        };
        let mut read: Map<Value, Value> = Map::default();
        for (i, inst) in block.insts.iter().enumerate() {
            let Fields::Valu(v) = &inst.fields else { continue };
            let plain = v.sdwa.is_none() && v.dpp.is_none() && v.neg == 0 && v.abs == 0;
            let n = inst.name();
            if n == "v_readfirstlane_b32" {
                if let (Some(&Operand::Vector { reg, .. }), true, None) = (v.src.first(), plain, st.guards[b][i])
                    && let (Some(from), Some(w)) = (inst.read(Reg::V(reg)), inst.writes.first())
                {
                    read.insert(w.1, from);
                }
                continue;
            }
            let dwords = match n.strip_prefix("v_cmp_eq_").or(n.strip_prefix("v_cmpx_eq_")) {
                Some("u32" | "i32") => 1,
                Some("u64" | "i64") => 2,
                _ => continue,
            };
            let equal = inst.writes.first().and_then(|w| st.masks.get(&w.1));
            let (Some(&equal), true, [a, c]) = (equal, plain, v.src.as_slice()) else { continue };
            if st.bools.meet(&[leaves, (equal, false)]) {
                continue;
            }
            let dword = |op: Operand, k: u8| match op {
                Operand::Scalar { code, .. } => inst.read(Reg::S(code + k)),
                Operand::Vector { reg, .. } => inst.read(Reg::V(reg + k)),
                _ => None,
            };
            for (a, c) in (0..dwords).flat_map(|k| [(dword(*a, k), dword(*c, k)), (dword(*c, k), dword(*a, k))]) {
                if let (Some(first), Some(lane)) = (a, c)
                    && read.get(&first) == Some(&lane)
                {
                    own.insert(first);
                }
            }
        }
    }
    own
}

impl Pass<'_> {
    /// Whether lanes in block `at` may see different `v`.
    fn varies(&self, v: Value, at: usize) -> bool {
        if v == NOTHING {
            return false;
        }
        let Some(&home) = self.home.get(&v) else { return !self.scalars.contains(&v) };
        self.varying.contains(&v)
            || self.inside[home].iter().any(|&l| self.ragged[l] && !self.loops[l].1[at])
    }

    /// Whether what `inst` computes from is the same in every lane. A lane
    /// mask read as a number is; read as a select, see [`Self::selects`].
    fn steady(&self, inst: &Inst, b: usize) -> bool {
        operands(self.p, inst).into_iter().all(|reg| {
            matches!(reg, Reg::S(EXEC | EXEC_HI))
                || inst.read(reg).is_some_and(|v| self.st.masks.contains_key(&v) || !self.varies(v, b))
        })
    }

    /// Whether `inst` picks by a lane mask whose lanes may differ.
    fn selects(&mut self, inst: &Inst, b: usize) -> bool {
        let Fields::Valu(v) = &inst.fields else { return false };
        let code = match (inst.name(), v.src.get(2)) {
            ("v_cndmask_b32", Some(&Operand::Scalar { code, .. })) => code,
            ("v_cndmask_b32", _) => VCC,
            (n, Some(&Operand::Scalar { code, .. })) if n.contains("_co_ci_") => code,
            (n, _) if n.contains("_co_ci_") || n.starts_with("v_div_fmas") => VCC,
            _ => return false,
        };
        let mask = inst.read(Reg::S(code)).and_then(|v| self.st.masks.get(&v)).copied();
        mask.is_none_or(|m| !self.same(m, b))
    }

    /// Whether the lanes of block `at` agree on `b`.
    fn same(&mut self, b: Bool, at: usize) -> bool {
        let b = match &mut self.seen {
            Some(seen) => seen.seen_from(b, self.st.reach[at]),
            None => b,
        };
        if b == Bool::TRUE || b == Bool::FALSE {
            return true;
        }
        let atoms = self.seen.as_ref().unwrap_or(&self.st.bools).support(b);
        let known = match self.bools.get(&b) {
            Some(&k) => k,
            None => {
                let k = atoms.iter().all(|&a| match a {
                    Atom::Uniform(v) | Atom::Lane(v) => !self.varying.contains(&v),
                    _ => false,
                });
                self.bools.insert(b, k);
                k
            }
        };
        known
            && atoms.iter().all(|&a| match a {
                Atom::Uniform(v) | Atom::Lane(v) => !self.varies(v, at),
                _ => false,
            })
    }

    fn vary(&mut self, v: Value) {
        if !self.scalars.contains(&v) && self.varying.insert(v) {
            self.changed = true;
        }
    }

    fn block(&mut self, b: usize) {
        let p = self.p;
        let block = &p.blocks[b];
        for phi in &block.phis {
            if self.varying.contains(&phi.value) || self.st.masks.contains_key(&phi.value) {
                continue;
            }
            let mut from: Vec<Value> = phi.args.iter().copied().filter(|&a| a != NOTHING).collect();
            from.sort_unstable();
            from.dedup();
            if from.iter().any(|&a| self.varies(a, b)) || self.joins[b] && from.len() > 1 {
                self.vary(phi.value);
            }
        }
        for (i, inst) in block.insts.iter().enumerate() {
            let n = inst.name();
            let lanes = match &inst.fields {
                // Every lane reads the one the wave agrees on.
                Fields::Valu(_) if n.starts_with("v_readfirstlane") || n.starts_with("v_readlane") => continue,
                Fields::Valu(v) => {
                    v.dpp.is_some()
                        || ["v_mbcnt", "v_permlane", "v_writelane", "v_movrel", "v_swaprel", "v_interp"]
                            .iter()
                            .any(|s| n.starts_with(s))
                        || self.selects(inst, b)
                }
                Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. } => false,
                Fields::Buffer { lds: false, tfe: false, .. } => !(self.loads && n.starts_with("buffer_load_")),
                _ => true,
            };
            let varies = lanes || !self.steady(inst, b);
            for &(reg, w) in &inst.writes {
                // Lanes a guard skips keep another value.
                let kept = matches!(reg, Reg::V(_))
                    && self.st.guards[b][i].is_some()
                    && !self.whole.contains(&w);
                if varies || kept {
                    self.vary(w);
                }
            }
        }
    }

    /// The lanes of `x` part ways: marks where they meet again having come
    /// different ways, and the loops they leave apart.
    fn spread(&mut self, x: usize, taken: usize, not_taken: usize) {
        const NONE: usize = usize::MAX;
        let mut label = vec![NONE; self.p.blocks.len()];
        // Per loop around `x`: the one label that leaves it or turns, or
        // that there are several.
        let around = self.inside[x].clone();
        let mut out: Vec<(usize, bool)> = vec![(NONE, false); around.len()];
        let start = self.index[x];
        let mut give = |pass: &mut Self, label: &mut Vec<usize>, from: usize, to: usize, l: usize| {
            for (k, &lp) in around.iter().enumerate() {
                let (header, member) = &pass.loops[lp];
                if member[from] && (!member[to] || to == *header) {
                    let o = &mut out[k];
                    if o.0 == NONE {
                        o.0 = l;
                    } else if o.0 != l {
                        o.1 = true;
                    }
                }
            }
            if label[to] == NONE {
                label[to] = l;
            } else if label[to] != l {
                label[to] = to;
                if !std::mem::replace(&mut pass.joins[to], true) {
                    pass.changed = true;
                }
            }
        };
        give(self, &mut label, x, taken, taken);
        give(self, &mut label, x, not_taken, not_taken);
        for at in start + 1..self.order.len() {
            let b = self.order[at];
            let l = label[b];
            if l == NONE {
                continue;
            }
            for s in self.p.blocks[b].exit.successors() {
                // A turn of a loop `x` is in ends there.
                give(self, &mut label, b, s, l);
            }
        }
        for (k, &lp) in around.iter().enumerate() {
            if out[k].1 && !std::mem::replace(&mut self.ragged[lp], true) {
                self.changed = true;
            }
        }
    }
}
