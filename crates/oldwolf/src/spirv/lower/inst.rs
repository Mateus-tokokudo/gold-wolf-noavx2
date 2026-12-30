//! Blocks, joins and instructions.

use super::*;

fn extra_compute_ops() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_COMPUTE_EXTRA_OPS").is_none_or(|v| v != "0"))
}
// owstamp:skip-begin owstamp:skip-v2-begin

use super::super::title_memory_layout::MARK_PHASE_DWORD;
/// Image marks of a pixel program that share one branch.
const MARKS: usize = 8;
// owstamp:skip-end owstamp:skip-v2-end

/// Where a guarded waterfall loop leaves to.
#[derive(Clone, Copy)]
pub(super) enum WaterfallLeave {
    /// Flag mode: the loop's continue label.
    Flags(Id),
    /// Structured mode: the loop's merge node.
    Structured(usize),
}

impl L<'_> {
    pub(super) fn fvar(&mut self, ty: Id) -> Id {
        let ptr = self.m.ty(Type::Pointer(FUNCTION, ty));
        let id = self.m.id();
        super::super::words::push(&mut self.fvars, op::VARIABLE, &[ptr, id, FUNCTION]);
        self.m.track_function_local(id);
        id
    }

    pub(super) fn guard_loop_iteration(&mut self) {
        let Some(remaining) = self.loop_remaining else { return };
        let u = self.t.u32;
        let previous = self.m.value(op::LOAD, u, &[remaining]);
        let zero = self.m.const_u32(0);
        let exhausted = self.bin(op::I_EQUAL, self.t.bool, previous, zero);
        let within_budget = self.begin_if(exhausted);
        self.m.emit(op::RETURN, &[]);
        self.m.label(within_budget);
        let one = self.m.const_u32(1);
        let next = self.bin(op::I_SUB, u, previous, one);
        self.m.emit(op::STORE, &[remaining, next]);
    }

    /// Pixel shader loop holding `v_readfirstlane` (a console descriptor
    /// waterfall): give it a turn counter of its own and leave the shader once
    /// it reaches `WATERFALL_GUARD_TURNS`. A healthy lane leaves a waterfall
    /// within 64 turns (wave64); on Polaris a lane the host wave op leaves out
    /// (helper/WQM) can keep it forever (fps18-01: 11 G-buffer draws started,
    /// none finished). Translation-time switch `OLDWOLF_PS_WATERFALL_GUARD=0`.
    pub(super) fn is_waterfall_loop(&self, header: usize) -> bool {
        // owstamp:skip-begin
        if self.native.stage == HwStage::Ps
            && super::super::ps_loop_guard() != 0
            && self.forest.loops.iter().any(|lp| lp.0 == header)
        {
            return true;
        }
        // owstamp:skip-end
        if self.native.stage != HwStage::Ps || !super::super::ps_waterfall_guard() {
            return false;
        }
        let Some(l) = self.forest.loops.iter().position(|lp| lp.0 == header) else { return false };
        self.forest.members[l].iter().any(|&b| {
            self.p.blocks[b].insts.iter().any(|i| i.name() == "v_readfirstlane_b32")
        })
    }

    /// Leaves through the loop's own structured exit, never `OpReturn` inside
    /// the loop (AMD's compiler crashes on fragment shaders with many returns
    /// nested in loops, amdvlk64+0x21c1621): flag mode sets `next_block` to no
    /// block and continues (every later block is skipped, the function's one
    /// return ends the lane); structured mode breaks to the loop merge.
    pub(super) fn guard_waterfall_loop(&mut self, header: usize, leave: WaterfallLeave) {
        const WATERFALL_GUARD_TURNS: u32 = 1024;
        if !self.is_waterfall_loop(header) {
            return;
        }
        let Some(&counter) = self.waterfall_counters.get(&header) else { return };
        let u = self.t.u32;
        let turns = self.m.value(op::LOAD, u, &[counter]);
        let cap = self.m.const_u32(WATERFALL_GUARD_TURNS);
        // owstamp:skip-begin
        let cap = match super::super::ps_loop_guard() {
            0 => cap,
            turns => self.m.const_u32(turns),
        };
        // owstamp:skip-end
        let spent = self.bin(op::U_GREATER_THAN_EQUAL, self.t.bool, turns, cap);
        let within = self.begin_if(spent);
        // owstamp:skip-begin
        // Listed PS keys (OLDWOLF_PS_LOOP_GUARD_KEYS) discard the pixel when the
        // guard trips, as the PC build of 629743ca does at 256 turns.
        if super::super::ps_loop_guard() != 0 && self.native.stage == HwStage::Ps {
            self.m.emit(op::KILL, &[]);
        } else {
        // owstamp:skip-end
        match leave {
            WaterfallLeave::Flags(cont) => {
                let none = self.m.const_u32(u32::MAX);
                self.m.emit(op::STORE, &[self.next_block, none]);
                self.m.emit(op::BRANCH, &[cont]);
            }
            WaterfallLeave::Structured(merge) => {
                // owstamp:skip-begin
                if let Some(layout) = &self.layout
                    && let Some(&(_, id)) = layout.leave.iter().find(|l| l.0 == merge)
                {
                    let var = self.selector_var();
                    let first = self.m.const_u32(id);
                    self.m.emit(op::STORE, &[var, first]);
                }
                // owstamp:skip-end
                if self.g.nodes[merge].kind == Kind::Dispatch {
                    let var = self.exit_var(merge);
                    let first = self.m.const_u32(0);
                    self.m.emit(op::STORE, &[var, first]);
                }
                self.m.emit(op::BRANCH, &[self.labels[merge]]);
            }
        }
        // owstamp:skip-begin
        }
        // owstamp:skip-end
        self.m.label(within);
        let one = self.m.const_u32(1);
        let next = self.bin(op::I_ADD, u, turns, one);
        self.m.emit(op::STORE, &[counter, next]);
    }

    pub(super) fn node(&mut self, x: usize) -> Result<(), Why> {
        self.node = x;
        let label = self.labels[x];
        self.m.label(label);
        let node = self.g.nodes[x].clone();
        match node.kind {
            Kind::Block(b) => {
                self.enter(b)?;
                for i in 0..self.p.blocks[b].insts.len() {
                    if self.live.insts[b][i] {
                        // owstamp:skip-begin
                        if self.wave_step(b, i)? {
                            continue;
                        }
                        // owstamp:skip-end
                        self.inst(b, i)?;
                    }
                }
                // owstamp:skip-begin owstamp:skip-v2-begin
                self.mark_pending();
                // owstamp:skip-end owstamp:skip-v2-end
                self.leave(b, x)
            }
            Kind::LoopHeader(header) => {
                let Merge::Loop { merge, cont } = node.merge else {
                    return Err("a loop header without its merge");
                };
                let (m, c) = (self.labels[merge], self.labels[cont]);
                // owstamp:skip-begin
                self.end_turn_locals(header);
                // owstamp:skip-end
                self.m.emit(op::LOOP_MERGE, &[m, c, 0]);
                if self.loop_remaining.is_some() || self.is_waterfall_loop(header) {
                    let checked_body = self.m.id();
                    self.m.emit(op::BRANCH, &[checked_body]);
                    self.m.label(checked_body);
                    self.guard_loop_iteration();
                    self.guard_waterfall_loop(header, WaterfallLeave::Structured(merge));
                }
                self.m.emit(op::BRANCH, &[self.labels[node.succ[0]]]);
                Ok(())
            }
            Kind::Continue(_) | Kind::Forward => {
                self.exit_ids(x, None);
                self.m.emit(op::BRANCH, &[self.labels[node.succ[0]]]);
                Ok(())
            }
            Kind::Dispatch => {
                let var = self.exit_var(x);
                let id = self.m.value(op::LOAD, self.t.u32, &[var]);
                let Merge::Selection(mm) = node.merge else {
                    return Err("a loop exit dispatch without its merge");
                };
                self.m.emit(op::SELECTION_MERGE, &[self.labels[mm], 0]);
                let mut words = vec![id, self.labels[node.succ[0]]];
                for (k, &s) in node.succ.iter().enumerate().skip(1) {
                    words.extend([k as u32, self.labels[s]]);
                }
                self.m.emit(op::SWITCH, &words);
                Ok(())
            }
            Kind::Unreachable => {
                self.m.emit(op::UNREACHABLE, &[]);
                Ok(())
            }
            // owstamp:skip-begin
            Kind::Test(id) => {
                let var = self.selector_var();
                let sel = self.m.value(op::LOAD, self.t.u32, &[var]);
                let id = self.m.const_u32(id);
                let c = self.bin(op::I_EQUAL, self.t.bool, sel, id);
                if let Merge::Selection(mm) = node.merge {
                    self.m.emit(op::SELECTION_MERGE, &[self.labels[mm], 0]);
                }
                let (t, f) = (self.labels[node.succ[0]], self.labels[node.succ[1]]);
                if t == f {
                    self.m.emit(op::BRANCH, &[t]);
                } else {
                    self.m.emit(op::BRANCH_CONDITIONAL, &[c, t, f]);
                }
                Ok(())
            }
            // owstamp:skip-end
        }
    }

    // owstamp:skip-begin
    /// The layout's selector: the block a branch wants, where joins on the
    /// way ask for it.
    fn selector_var(&mut self) -> Id {
        if let Some(v) = self.selector {
            return v;
        }
        let v = self.fvar(self.t.u32);
        self.selector = Some(v);
        v
    }

    fn select_next(&mut self, x: usize, cond: Option<Id>) {
        if !matches!(self.g.nodes[x].kind, Kind::Block(_)) {
            return;
        }
        let from = self.g.exit_ids.partition_point(|e| e.0 < x);
        let mut want = [None; 2];
        for e in self.g.exit_ids[from..].iter().take_while(|e| e.0 == x) {
            want[e.1.min(1)] = Some(e.2);
        }
        let v = match (want, cond) {
            ([Some(a), Some(b)], Some(c)) if a != b => {
                let (a, b) = (self.m.const_u32(a), self.m.const_u32(b));
                self.m.value(op::SELECT, self.t.u32, &[c, a, b])
            }
            ([Some(a), _] | [None, Some(a)], _) => self.m.const_u32(a),
            ([None, None], _) => return,
        };
        let var = self.selector_var();
        self.m.emit(op::STORE, &[var, v]);
    }

    /// At the start of a turn of the loop at `header`: what its last turn
    /// left in variables only this turn's own writes are read from is gone.
    fn end_turn_locals(&mut self, header: usize) {
        for (var, bit) in self.turn_locals.get(&header).cloned().unwrap_or_default() {
            let none = self.m.undef(if bit { self.t.bool } else { self.t.u32 });
            self.m.emit(op::STORE, &[var, none]);
        }
    }

    /// The program as `layout` holds it.
    pub(super) fn run_layers(&mut self) -> Result<(), String> {
        let mut uses = self.uses_past_definitions();
        let order = self.g.order.clone();
        let mut pos = vec![cfg::NONE; self.p.blocks.len()];
        for (at, &x) in order.iter().enumerate() {
            if let Kind::Block(b) = self.g.nodes[x].kind {
                pos[b] = at;
            }
        }
        let mut loop_spans = vec![(usize::MAX, 0usize); self.forest.loops.len()];
        for (li, members) in self.forest.members.iter().enumerate() {
            for &b in members {
                if pos[b] != cfg::NONE {
                    loop_spans[li].0 = loop_spans[li].0.min(pos[b]);
                    loop_spans[li].1 = loop_spans[li].1.max(pos[b]);
                }
            }
        }
        for at in uses.values_mut() {
            at.sort_unstable();
            at.dedup();
        }
        self.assign_pooled_slots(&pos, &loop_spans, Some(&uses));
        if self.g.nodes.iter().any(|n| matches!(n.kind, Kind::Test(_))) {
            self.selector_var();
        }
        self.find_turn_locals();
        let entry = self.labels[self.g.entry];
        self.m.emit(op::BRANCH, &[entry]);
        for x in order {
            let r = if let Kind::Block(b) = self.g.nodes[x].kind {
                self.m.label(self.labels[x]);
                self.block_body(b).and_then(|()| self.branch(b, x))
            } else {
                self.node(x)
            };
            r.map_err(|why| format!("{why} (node {x}, {:?})", self.g.nodes[x].kind))?;
        }
        Ok(())
    }

    /// Reads of values (as `cross_blocks` finds them) in blocks their
    /// definition is not on every way to, once laid out: those go through
    /// variables.
    fn uses_past_definitions(&mut self) -> HashMap<(Value, u8), Vec<usize>> {
        let (_, mut uses) = self.cross_blocks();
        let layout = self.layout.as_ref().expect("a layout");
        let def = &self.def_block;
        uses.retain(|(v, _), at| {
            at.retain(|&b| def.get(v).is_some_and(|&d| d != b && !layout.dominates(d, b)));
            !at.is_empty()
        });
        self.cross = uses.keys().filter(|k| k.1 < 2).map(|k| k.0).collect();
        self.cross_lane = uses.keys().filter(|k| k.1 == 2).map(|k| k.0).collect();
        self.cross_mask = uses.keys().filter(|k| k.1 == 3).map(|k| k.0).collect();
        uses
    }

    /// Per loop, the variables written and read within one turn (or on the
    /// way out): the host compiler sees ways around the writes that no lane
    /// takes, and would keep each alive around the whole loop.
    fn find_turn_locals(&mut self) {
        for l in 0..self.forest.loops.len() {
            let header = self.forest.loops[l].0;
            let inside = |b: usize| self.forest.loops[l].1[b];
            let written_here = |b: usize| self.p.blocks[b].preds.iter().any(|&q| inside(q));
            let mut keep: HashSet<Id> = HashSet::new();
            let mut gone: Vec<(Id, bool)> = Vec::new();
            for (b, block) in self.p.blocks.iter().enumerate() {
                if !self.forest.reached[b] {
                    continue;
                }
                let own = b == header;
                if !own && !written_here(b) {
                    continue;
                }
                let mut put = |var: Id, bit: bool| {
                    if own {
                        keep.insert(var);
                    } else {
                        gone.push((var, bit));
                    }
                };
                for phi in &block.phis {
                    if let Some(&(var, bit)) = self.phi_vars.get(&phi.value) {
                        put(var, bit);
                    }
                    if let Some(&var) = self.mask_vars.get(&phi.value) {
                        put(var, true);
                    }
                }
                for joins in [&self.sampler_joins, &self.resource_joins] {
                    for &(_, var) in joins.get(&b).into_iter().flatten() {
                        put(var, false);
                    }
                }
            }
            for (&(v, kind), &var) in &self.xvars {
                if self.def_block.get(&v).is_some_and(|&d| inside(d)) {
                    gone.push((var, kind != 0));
                }
            }
            if let Some(var) = self.selector {
                gone.push((var, false));
            }
            gone.retain(|(var, _)| !keep.contains(var));
            gone.sort_unstable();
            gone.dedup();
            self.turn_locals.insert(header, gone);
        }
    }

    // owstamp:skip-end
    fn exit_var(&mut self, dispatch: usize) -> Id {
        if let Some(&v) = self.exit_vars.get(&dispatch) {
            return v;
        }
        let v = self.fvar(self.t.u32);
        self.exit_vars.insert(dispatch, v);
        v
    }

    /// Stores the loop exit ids the branches of node `x` set; `cond` picks
    /// between the two of a two-way branch.
    fn exit_ids(&mut self, x: usize, cond: Option<Id>) {
        // owstamp:skip-begin
        if self.layout.is_some() {
            return self.select_next(x, cond);
        }
        // owstamp:skip-end
        let ids: Vec<(usize, u32)> = self
            .g
            .exit_ids
            .iter()
            .filter(|e| e.0 == x)
            .map(|e| (e.1, e.2))
            .collect();
        if ids.is_empty() {
            return;
        }
        let succ = self.g.nodes[x].succ.clone();
        let id_of = |k: usize| ids.iter().find(|e| e.0 == k).map(|e| e.1);
        match (succ.len(), cond) {
            (2, Some(c)) if succ[0] == succ[1] => {
                let var = self.exit_var(succ[0]);
                let (a, b) = (self.m.const_u32(id_of(0).unwrap_or(0)), self.m.const_u32(id_of(1).unwrap_or(0)));
                let v = self.m.value(op::SELECT, self.t.u32, &[c, a, b]);
                self.m.emit(op::STORE, &[var, v]);
            }
            _ => {
                for (k, id) in ids {
                    let var = self.exit_var(succ[k]);
                    let v = self.m.const_u32(id);
                    self.m.emit(op::STORE, &[var, v]);
                }
            }
        }
    }

    /// Phis of block `b`: their values as the block starts.
    pub(super) fn enter(&mut self, b: usize) -> Result<(), Why> {
        for phi in &self.p.blocks[b].phis {
            if self.live.phi_masks.contains(&phi.value) && self.st.phi_masks.contains_key(&phi.value) {
                let var = self.mask_var(phi.value);
                let x = self.m.value(op::LOAD, self.t.bool, &[var]);
                self.mask_loads.insert(phi.value, x);
            }
            if !self.live.vals.contains(&phi.value) {
                continue;
            }
            let exec_needed = matches!(phi.reg, Reg::S(c) if c == EXEC || c == EXEC + 1)
                && self.mask_as_data.contains(&self.st.highs.get(&phi.value).copied().unwrap_or(phi.value));
            let val = match phi.reg {
                Reg::S(c) if (c == EXEC || c == EXEC + 1) && !exec_needed => Val::Missing("a lane mask"),
                Reg::Scc => {
                    let var = self.phi_var(phi.value, true);
                    Val::Bool(self.m.value(op::LOAD, self.t.bool, &[var]))
                }
                _ => {
                    let var = self.phi_var(phi.value, false);
                    Val::U32(self.m.value(op::LOAD, self.t.u32, &[var]))
                }
            };
            self.vals.insert(phi.value, val);
        }
        Ok(())
    }

    fn phi_var(&mut self, v: Value, bit: bool) -> Id {
        if let Some(&(var, _)) = self.phi_vars.get(&v) {
            return var;
        }
        let var = self.fvar(if bit { self.t.bool } else { self.t.u32 });
        self.phi_vars.insert(v, (var, bit));
        var
    }

    fn mask_var(&mut self, v: Value) -> Id {
        if let Some(&var) = self.mask_vars.get(&v) {
            return var;
        }
        let var = self.fvar(self.t.bool);
        self.mask_vars.insert(v, var);
        var
    }

    /// The end of block `b` (node `x`): joins of its successors, then the
    /// branch.
    fn leave(&mut self, b: usize, x: usize) -> Result<(), Why> {
        self.store_joins(b);
        self.branch(b, x)
    }

    /// Stores what block `b` brings to the joins of its successors.
    pub(super) fn store_joins(&mut self, b: usize) {
        let mut targets = match self.st.exits[b] {
            LaneExit::Jump(t) => vec![t],
            LaneExit::Branch { taken, not_taken, .. } => vec![taken, not_taken],
            _ => vec![],
        };
        targets.dedup();
        for t in targets {
            let Some(n) = self.p.blocks[t].preds.iter().position(|&q| q == b) else {
                continue;
            };
            for (args, var) in self.sampler_joins.get(&t).cloned().unwrap_or_default() {
                match args.get(n) {
                    Some(Some(a)) => {
                        let mut nu = false;
                        match self.sampler_index(a, &mut nu) {
                            Ok(slot) => self.m.emit(op::STORE, &[var, slot]),
                            Err(why) => {
                                self.sampler_join_missing.entry(var).or_insert(why);
                            }
                        }
                    }
                    Some(None) => {}
                    None => {
                        self.sampler_join_missing.entry(var).or_insert("a sampler join without this path");
                    }
                }
            }
            for (args, var) in self.resource_joins.get(&t).cloned().unwrap_or_default() {
                match args.get(n) {
                    Some(Some(a)) => {
                        let mut nu = false;
                        match self.resource_slot(a, &mut nu) {
                            Ok((slot, _, _)) => self.m.emit(op::STORE, &[var, slot]),
                            Err(why) => {
                                self.resource_join_missing.entry(var).or_insert(why);
                            }
                        }
                    }
                    Some(None) => {}
                    None => {
                        self.resource_join_missing.entry(var).or_insert("a resource join without this path");
                    }
                }
            }
            for k in 0..self.p.blocks[t].phis.len() {
                let phi = &self.p.blocks[t].phis[k];
                let (value, reg, arg) = (phi.value, phi.reg, phi.args[n]);
                if self.live.phi_masks.contains(&value)
                    && let Some(bools) = self.st.phi_masks.get(&value)
                {
                    let bit = bools[n];
                    match self.boolean(bit) {
                        Ok(x) => {
                            let var = self.mask_var(value);
                            self.m.emit(op::STORE, &[var, x]);
                        }
                        Err(why) => {
                            self.mask_missing.entry(value).or_insert(why);
                        }
                    }
                }
                if !self.live.vals.contains(&value) {
                    continue;
                }
                let exec_needed = matches!(reg, Reg::S(c) if c == EXEC || c == EXEC + 1)
                    && self.mask_as_data.contains(&self.st.highs.get(&value).copied().unwrap_or(value));
                if matches!(reg, Reg::S(c) if c == EXEC || c == EXEC + 1) && !exec_needed {
                    continue;
                }
                let bit = reg == Reg::Scc;
                // owstamp:skip-begin
                if arg == victory_shader::structure::demand::NOTHING {
                    let var = self.phi_var(value, bit);
                    let none = self.m.undef(self.t.u32);
                    self.m.emit(op::STORE, &[var, none]);
                    continue;
                }
                // owstamp:skip-end
                let stored = match (self.get_quiet(arg).ok(), bit) {
                    (Some(Val::U32(v)), false) => Ok(v),
                    (Some(Val::Bool(v)), true) => Ok(v),
                    (Some(Val::Bool(v)), false) => {
                        let (one, zero) = (self.m.const_u32(1), self.m.const_u32(0));
                        Ok(self.m.value(op::SELECT, self.t.u32, &[v, one, zero]))
                    }
                    (Some(Val::U32(v)), true) => {
                        let z = self.m.const_u32(0);
                        Ok(self.bin(op::I_NOT_EQUAL, self.t.bool, v, z))
                    }
                    (Some(Val::Missing(why)), _) => Err(why),
                    (None, _) => Err("a value from a path not lowered"),
                };
                match stored {
                    Ok(v) => {
                        let var = self.phi_var(value, bit);
                        self.m.emit(op::STORE, &[var, v]);
                    }
                    Err(why) => {
                        if std::env::var_os("OLDWOLF_GAP_TRACE").is_some() {
                            eprintln!("GAPTRACE join pred={b} target={t} phi={value:?} reg={reg:?} arg={arg:?} why={why}");
                        }
                        self.phi_missing.entry(value).or_insert(why);
                    }
                }
            }
        }
    }

    fn branch(&mut self, b: usize, x: usize) -> Result<(), Why> {
        let succ = self.g.nodes[x].succ.clone();
        match succ.len() {
            0 => {
                self.m.emit(op::RETURN, &[]);
            }
            1 => {
                self.exit_ids(x, None);
                self.m.emit(op::BRANCH, &[self.labels[succ[0]]]);
            }
            _ => {
                let LaneExit::Branch { when, .. } = self.st.exits[b] else {
                    return Err("two successors without a branch");
                };
                let cond = self.boolean(when)?;
                self.exit_ids(x, Some(cond));
                if succ[0] == succ[1] {
                    self.m.emit(op::BRANCH, &[self.labels[succ[0]]]);
                } else {
                    if let Merge::Selection(mm) = self.g.nodes[x].merge {
                        self.m.emit(op::SELECTION_MERGE, &[self.labels[mm], 0]);
                    }
                    let (t, f) = (self.labels[succ[0]], self.labels[succ[1]]);
                    self.m.emit(op::BRANCH_CONDITIONAL, &[cond, t, f]);
                }
            }
        }
        Ok(())
    }

    /// Code only lanes where `g` holds run: the merge label to close with
    /// [`Self::end_if`].
    pub(super) fn begin_if(&mut self, g: Id) -> Id {
        let (then, merge) = (self.m.id(), self.m.id());
        // owstamp:skip-begin owstamp:skip-v2-begin
        if self.m.cur_label == self.cur_top_label {
            self.top_merges.push(merge);
        }
        // owstamp:skip-end owstamp:skip-v2-end
        self.m.emit(op::SELECTION_MERGE, &[merge, 0]);
        self.m.emit(op::BRANCH_CONDITIONAL, &[g, then, merge]);
        self.m.label(then);
        merge
    }

    pub(super) fn end_if(&mut self, merge: Id) {
        self.m.emit(op::BRANCH, &[merge]);
        self.m.label(merge);
        // owstamp:skip-begin owstamp:skip-v2-begin
        if self.top_merges.last() == Some(&merge) {
            self.top_merges.pop();
            self.cur_top_label = merge;
        }
        // owstamp:skip-end owstamp:skip-v2-end
    }

    pub(super) fn missing(&mut self, inst: &Inst, why: Why) {
        for &(_, w) in &inst.writes {
            self.vals.entry(w).or_insert(Val::Missing(why));
        }
    }

    // owstamp:skip-begin
    /// Whether instruction `i` is a step of a whole-wave section: then the
    /// values it leaves are set from the reductions they hold.
    pub(super) fn wave_step(&mut self, b: usize, i: usize) -> Result<bool, Why> {
        if !self.waves.steps.contains(&(b, i)) {
            return Ok(false);
        }
        let p = self.p;
        for &(_, w) in &p.blocks[b].insts[i].writes {
            let x = match self.waves.values.get(&w).copied() {
                Some(shape) => self.wave_value(shape)?,
                None => None,
            };
            self.vals.insert(w, x.map_or(Val::Missing("a whole-wave section step read outside it"), Val::U32));
        }
        Ok(true)
    }

    // owstamp:skip-v2-begin
    /// The sum over the running lanes of the 16-bit floats in the low halves of
    /// `src`, made in 32 bits. The high half of the result is zero.
    fn half_sum(&mut self, src: victory_shader::ir::Value, mask: victory_shader::ir::Value, ident: u32) -> Result<Option<Id>, Why> {
        let Some(&m) = self.st.masks.get(&mask) else { return Ok(None) };
        let on = self.boolean(m)?;
        let x = self.u32_of(src)?;
        let id = self.m.const_u32(ident);
        let x = self.m.value(op::SELECT, self.t.u32, &[on, x, id]);
        let pair = self.unpack_half_cached(x);
        let x = self.m.value(op::COMPOSITE_EXTRACT, self.t.f32, &[pair, 0]);
        self.m.capability(61); // GroupNonUniform
        self.m.capability(63); // GroupNonUniformArithmetic
        let scope = self.m.const_u32(3); // Subgroup
        let r = if self.native.wave64 || self.one_wave || self.single_wave32_cs() {
            self.m.value(350, self.t.f32, &[scope, 0, x])
        } else {
            self.m.capability(67); // GroupNonUniformClustered
            let k32 = self.m.const_u32(32);
            self.m.value(350, self.t.f32, &[scope, 3, x, k32])
        };
        let fvec2 = self.m.vec(self.t.f32, 2);
        let zero = self.m.const_f32(0.0);
        let pair = self.m.value(op::COMPOSITE_CONSTRUCT, fvec2, &[r, zero]);
        Ok(Some(self.m.ext(self.t.u32, glsl::PACK_HALF_2X16, &[pair])))
    }

    // owstamp:skip-v2-end
    fn wave_value(&mut self, shape: victory_shader::emit::wave_sections::Shape) -> Result<Option<Id>, Why> {
        use victory_shader::emit::wave_sections::{Op, Shape};
        let (o, src, mask, ident, scan) = match shape {
            Shape::K(k) => return Ok(Some(self.m.const_u32(k))),
            Shape::Value(v) => return self.u32_of(v).map(Some),
            Shape::Other => return Ok(None),
            // owstamp:skip-v2-begin
            Shape::ActiveHalf(v, m, k) => return self.half_sum(v, m, k),
            Shape::SumF64(lo, hi, m, high) => return self.wave_sum_f64(lo, hi, m, high),
            // owstamp:skip-v2-end
            Shape::Masked(v, m, k) => (None, v, m, k, None),
            Shape::Active(o, v, m, k) => (Some(o), v, m, k, None),
            // A console wave32 is half a host wave: no scan ends there.
            // owstamp:skip-v2-begin
            Shape::Prefix(o, v, m, k, inclusive) if self.single_wave32_cs() || o == Op::AddU => (Some(o), v, m, k, Some(inclusive)),
            // owstamp:skip-v2-end
            Shape::Prefix(..) if !self.native.wave64 => return Ok(None),
            Shape::Prefix(o, v, m, k, inclusive) => (Some(o), v, m, k, Some(inclusive)),
        };
        let Some(&m) = self.st.masks.get(&mask) else { return Ok(None) };
        let on = self.boolean(m)?;
        let x = self.u32_of(src)?;
        let id = self.m.const_u32(ident);
        let x = self.m.value(op::SELECT, self.t.u32, &[on, x, id]);
        let Some(o) = o else { return Ok(Some(x)) };
        let (code, float) = match o {
            Op::AddU => (349, false),
            Op::AddF => (350, true),
            Op::MinI => (353, false),
            Op::MinU => (354, false),
            Op::MinF => (355, true),
            Op::MaxI => (356, false),
            Op::MaxU => (357, false),
            Op::MaxF => (358, true),
            Op::And => (359, false),
            Op::Or => (360, false),
            Op::Xor => (361, false),
        };
        self.m.capability(61); // GroupNonUniform
        self.m.capability(63); // GroupNonUniformArithmetic
        let (ty, x) = if float { (self.t.f32, self.as_float(x)) } else { (self.t.u32, x) };
        let scope = self.m.const_u32(3); // Subgroup
        let r = match scan {
            // owstamp:skip-v2-begin
            Some(inclusive) if !self.native.wave64 && !self.single_wave32_cs() => {
                let scan = self.m.value(code, ty, &[scope, if inclusive { 1 } else { 2 }, x]);
                self.from_own_half(scan, x)
            }
            None if self.single_wave32_cs() => self.m.value(code, ty, &[scope, 0, x]),
            // owstamp:skip-v2-end
            Some(inclusive) => self.m.value(code, ty, &[scope, if inclusive { 1 } else { 2 }, x]),
            None if self.native.wave64 || self.one_wave => self.m.value(code, ty, &[scope, 0, x]),
            None => {
                self.m.capability(67); // GroupNonUniformClustered
                let k32 = self.m.const_u32(32);
                self.m.value(code, ty, &[scope, 3, x, k32])
            }
        };
        Ok(Some(if float { self.as_u32(r) } else { r }))
    }
    // owstamp:skip-v2-begin

    fn from_own_half(&mut self, scan: Id, x: Id) -> Id {
        let u = self.t.u32;
        self.m.capability(67); // GroupNonUniformClustered
        let (scope, k32, zero) = (self.m.const_u32(3), self.m.const_u32(32), self.m.const_u32(0));
        let own = self.m.value(349, u, &[scope, 3, x, k32]);
        let all = self.m.value(349, u, &[scope, 0, x]);
        let below = self.bin(op::I_SUB, u, all, own);
        let lane = self.subgroup_lane();
        let upper = self.bin(op::U_GREATER_THAN_EQUAL, self.t.bool, lane, k32);
        let below = self.m.value(op::SELECT, u, &[upper, below, zero]);
        self.bin(op::I_SUB, u, scan, below)
    }

    fn wave_sum_f64(&mut self, lo: Value, hi: Value, mask: Value, high: bool) -> Result<Option<Id>, Why> {
        let Some(&m) = self.st.masks.get(&mask) else { return Ok(None) };
        let on = self.boolean(m)?;
        let (lo, hi) = (self.u32_of(lo)?, self.u32_of(hi)?);
        let (f64t, u64t) = (self.m.ty(Type::Float(64)), self.t.u64);
        self.m.capability(10); // Float64
        let known = self.m.constant_value(lo).zip(self.m.constant_value(hi)).map(|(lo, hi)| f64::from_bits(hi << 32 | lo));
        let sum = if let Some(k) = known.filter(|k| k.fract() == 0.0 && k.abs() < 1e9) {
            let (one, zero) = (self.m.const_u32(1), self.m.const_u32(0));
            let x = self.m.value(op::SELECT, self.t.u32, &[on, one, zero]);
            let n = self.wave_add(349, self.t.u32, x);
            let n = self.m.value(op::CONVERT_U_TO_F, f64t, &[n]);
            let k = self.m.constant(u64t, k.to_bits());
            let k = self.m.value(op::BITCAST, f64t, &[k]);
            self.bin(op::F_MUL, f64t, n, k)
        } else {
            let bits = self.join64(lo, hi);
            let zero = self.m.constant(u64t, 0);
            let bits = self.m.value(op::SELECT, u64t, &[on, bits, zero]);
            let x = self.m.value(op::BITCAST, f64t, &[bits]);
            self.wave_add(350, f64t, x)
        };
        let mut bits = self.m.value(op::BITCAST, u64t, &[sum]);
        if high {
            let k32 = self.m.const_u32(32);
            bits = self.bin(op::SHIFT_RIGHT_LOGICAL, u64t, bits, k32);
        }
        Ok(Some(self.m.value(op::U_CONVERT, self.t.u32, &[bits])))
    }

    fn wave_add(&mut self, code: u16, ty: Id, x: Id) -> Id {
        self.m.capability(61); // GroupNonUniform
        self.m.capability(63); // GroupNonUniformArithmetic
        let scope = self.m.const_u32(3); // Subgroup
        if self.native.wave64 || self.one_wave || self.single_wave32_cs() {
            return self.m.value(code, ty, &[scope, 0, x]);
        }
        self.m.capability(67); // GroupNonUniformClustered
        let k32 = self.m.const_u32(32);
        self.m.value(code, ty, &[scope, 3, x, k32])
    }
    // owstamp:skip-v2-end

    // owstamp:skip-end
    pub(super) fn inst(&mut self, b: usize, i: usize) -> Result<(), Why> {
        let inst: &Inst = &self.p.blocks[b].insts[i];
        let name = inst.name();
        let effect = name.contains("store")
            || name.contains("atomic")
            || matches!(name, "s_barrier" | "s_sendmsg")
            || matches!(inst.fields, Fields::Exp { .. })
            || (matches!(inst.fields, Fields::Ds { .. })
                && !name.starts_with("ds_read")
                && !matches!(name, "ds_swizzle_b32" | "ds_bpermute_b32" | "ds_nop"));
        // owstamp:skip-begin owstamp:skip-v2-begin
        if matches!(inst.fields, Fields::Exp { .. }) {
            self.mark_pending();
        }
        // owstamp:skip-end owstamp:skip-v2-end
        let r = match &inst.fields {
            Fields::Sop { .. } => self.sop(inst),
            Fields::Sopp { .. } if name == "s_barrier" => {
                if self.mesh_compute.as_ref().is_some_and(|m| m.export_barrier == Some(inst.machine.offset)) {
                    Ok(())
                } else if self.native.stage != HwStage::Cs && self.mesh_compute.is_none() {
                    Err("a barrier outside compute")
                } else {
                    let scope = self.m.const_u32(2); // Workgroup
                    let sem = self.m.const_u32(self.barrier_sem);
                    self.m.emit(op::CONTROL_BARRIER, &[scope, scope, sem]);
                    Ok(())
                }
            }
            Fields::Sopp { imm: 9 } if name == "s_sendmsg" && self.mesh_compute.is_some() => self.mesh_allocate(inst),
            Fields::Sopp { .. } => Ok(()),
            Fields::Smem { .. } => self.smem(inst, (b, i)),
            Fields::Valu(_) if name.starts_with("v_interp_") => self.interp(inst, b, i),
            Fields::Valu(_) => self.valu_inst(inst, b, i),
            Fields::Image { .. } => self.image(inst, b, i),
            Fields::Buffer { .. } => self.buffer(inst, b, i),
            Fields::Ds { .. } => self.ds(inst, b, i),
            Fields::Flat { .. } => self.flat(inst, b, i),
            Fields::Exp { .. } => self.export(b, i),
            Fields::Vintrp { .. } => self.interp(inst, b, i),
        };
        if let Err(why) = r
            && std::env::var_os("OLDWOLF_GAP_TRACE").is_some()
        {
            eprintln!("GAPTRACE inst ({b},{i}) {name} why={why} fields={:?} reads={:?} writes={:?}", inst.fields, inst.reads, inst.writes);
        }
        match r {
            Ok(()) => Ok(()),
            Err(why) if effect => {
                if self.record_gap(why) {
                    self.missing(inst, why);
                    Ok(())
                } else {
                    Err(why)
                }
            }
            Err(why) => {
                self.missing(inst, why);
                Ok(())
            }
        }
    }

    // ---- scalar ALU ----

    fn is_mask(&self, v: Value) -> bool {
        self.st.masks.contains_key(&v) || self.st.highs.contains_key(&v)
    }

    fn set_scc(&mut self, inst: &Inst, x: Id) {
        if let Some(w) = inst.write(Reg::Scc) {
            self.vals.insert(w, Val::Bool(x));
        }
    }

    fn read_s64(&mut self, inst: &Inst, op: &Operand) -> Result<(Id, Id), Why> {
        let zero = self.m.const_u32(0);
        match *op {
            Operand::Scalar { code: NULL, .. } => Ok((zero, zero)),
            Operand::Scalar { code, .. } => {
                let lo = self.u32_of(inst.read(Reg::S(code)).ok_or("an unread operand")?)?;
                let hi = self.u32_of(inst.read(Reg::S(code + 1)).ok_or("an unread operand")?)?;
                Ok((lo, hi))
            }
            Operand::Const(c) => {
                let lo = inline(c).ok_or("a special operand")?;
                let hi = if (193..=208).contains(&c) { u32::MAX } else { 0 };
                Ok((self.m.const_u32(lo), self.m.const_u32(hi)))
            }
            Operand::Literal(x) => Ok((self.m.const_u32(x), zero)),
            _ => Err("a 64-bit scalar operand"),
        }
    }

    fn write_s64(&mut self, inst: &Inst, code: u8, lo: Id, hi: Id) {
        if let Some(w) = inst.write(Reg::S(code)) {
            self.vals.insert(w, Val::U32(lo));
        }
        if let Some(w) = inst.write(Reg::S(code + 1)) {
            self.vals.insert(w, Val::U32(hi));
        }
    }

    fn wqm32(&mut self, x: Id) -> Id {
        let u = self.t.u32;
        let (k1, k2) = (self.m.const_u32(1), self.m.const_u32(2));
        let (m5, m1, k15) = (self.m.const_u32(0x5555_5555), self.m.const_u32(0x1111_1111), self.m.const_u32(15));
        let t = self.bin(op::SHIFT_RIGHT_LOGICAL, u, x, k1);
        let t = self.bin(op::BITWISE_OR, u, x, t);
        let t = self.bin(op::BITWISE_AND, u, t, m5);
        let t2 = self.bin(op::SHIFT_RIGHT_LOGICAL, u, t, k2);
        let t = self.bin(op::BITWISE_OR, u, t, t2);
        let t = self.bin(op::BITWISE_AND, u, t, m1);
        self.bin(op::I_MUL, u, t, k15)
    }

    fn sop(&mut self, inst: &Inst) -> Result<(), Why> {
        let Fields::Sop { dst, src, imm } = &inst.fields else { unreachable!() };
        let name = inst.name();
        let u = self.t.u32;
        let bt = self.t.bool;
        let zero = self.m.const_u32(0);

        // Saveexec / wrexec / lane-mask ops (both wave64 `_b64` and wave32 `_b32`):
        // emit ballots only when their values are actually consumed as numeric data
        // (`mask_as_data`), otherwise leave them as control-flow-only masks with
        // zero SPIR-V overhead.
        let need_val = |l: &Self, v: Value| {
            let lo = l.st.highs.get(&v).copied().unwrap_or(v);
            l.mask_as_data.contains(&lo)
        };
        let exec_bitop = |l: &mut Self, op_name: &str, a: Id, b: Id| -> Result<Id, Why> {
            let prefix = op_name
                .strip_suffix("_saveexec_b64")
                .or_else(|| op_name.strip_suffix("_saveexec_b32"))
                .or_else(|| op_name.strip_suffix("_wrexec_b64"))
                .or_else(|| op_name.strip_suffix("_wrexec_b32"))
                .unwrap_or("");
            Ok(match prefix {
                "s_and" => l.bin(op::BITWISE_AND, u, a, b),
                "s_or" => l.bin(op::BITWISE_OR, u, a, b),
                "s_xor" => l.bin(op::BITWISE_XOR, u, a, b),
                "s_andn2" => {
                    let nb = l.m.value(op::NOT, u, &[b]);
                    l.bin(op::BITWISE_AND, u, a, nb)
                }
                "s_orn2" => {
                    let nb = l.m.value(op::NOT, u, &[b]);
                    l.bin(op::BITWISE_OR, u, a, nb)
                }
                "s_nand" => {
                    let t = l.bin(op::BITWISE_AND, u, a, b);
                    l.m.value(op::NOT, u, &[t])
                }
                "s_nor" => {
                    let t = l.bin(op::BITWISE_OR, u, a, b);
                    l.m.value(op::NOT, u, &[t])
                }
                "s_xnor" => {
                    let t = l.bin(op::BITWISE_XOR, u, a, b);
                    l.m.value(op::NOT, u, &[t])
                }
                _ => return Err(name),
            })
        };
        if name.ends_with("_saveexec_b32") || name.ends_with("_wrexec_b32") {
            let is_wrexec = name.ends_with("_wrexec_b32");
            let dst_code = match dst {
                Some(Operand::Scalar { code, .. }) => Some(*code),
                _ => None,
            };
            let dst_lo = dst_code.and_then(|c| inst.write(Reg::S(c)));
            let exec_lo = inst.write(Reg::S(EXEC));
            let need_dst = dst_lo.is_some_and(|w| need_val(self, w));
            let need_exec = exec_lo.is_some_and(|w| need_val(self, w));
            let need_scc = self.repair_gaps
                && inst.write(Reg::Scc).is_some_and(|w| self.live.vals.contains(&w));
            if !need_dst && !need_exec && !need_scc {
                self.missing(inst, "a lane mask read as data");
                return Ok(());
            }
            let old_exec = if !is_wrexec
                && let Some(w) = dst_lo
                && self.st.active.contains(&w)
                && let Some(&m) = self.st.masks.get(&w)
            {
                let b = self.boolean(m)?;
                Some(self.ballot_mask(b).0)
            } else if let Some(el) = inst.read(Reg::S(EXEC)) {
                self.u32_of(el).ok()
            } else {
                None
            };
            if !is_wrexec && need_dst {
                let ol = old_exec.ok_or("a lane mask read as data")?;
                if let Some(w) = dst_lo {
                    self.vals.insert(w, Val::U32(ol));
                }
            }
            if need_exec || need_scc || (is_wrexec && need_dst) {
                let new_exec = if let Some(w) = exec_lo
                    && self.st.active.contains(&w)
                    && let Some(&m) = self.st.masks.get(&w)
                {
                    let b = self.boolean(m)?;
                    self.ballot_mask(b).0
                } else {
                    let ol = old_exec.ok_or("a lane mask read as data")?;
                    let sl = self.operand(inst, src.first().ok_or("a missing operand")?)?;
                    exec_bitop(self, name, sl, ol)?
                };
                if let Some(w) = exec_lo {
                    self.vals.insert(w, Val::U32(new_exec));
                }
                if is_wrexec && let Some(w) = dst_lo {
                    self.vals.insert(w, Val::U32(new_exec));
                }
                let nz = self.bin(op::I_NOT_EQUAL, bt, new_exec, zero);
                self.set_scc(inst, nz);
            }
            self.missing(inst, "a lane mask read as data");
            return Ok(());
        }
        if name.ends_with("_saveexec_b64") || name.ends_with("_wrexec_b64") {
            let is_wrexec = name.ends_with("_wrexec_b64");
            let dst_code = match dst {
                Some(Operand::Scalar { code, .. }) => Some(*code),
                _ => None,
            };
            let dst_lo = dst_code.and_then(|c| inst.write(Reg::S(c)));
            let exec_lo = inst.write(Reg::S(EXEC));
            let need_dst = dst_lo.is_some_and(|w| need_val(self, w));
            let need_exec = exec_lo.is_some_and(|w| need_val(self, w));
            let need_scc = self.repair_gaps
                && inst.write(Reg::Scc).is_some_and(|w| self.live.vals.contains(&w));
            if !need_dst && !need_exec && !need_scc {
                self.missing(inst, "a lane mask read as data");
                return Ok(());
            }
            // Old EXEC -> dst (for saveexec).
            let old_exec = if !is_wrexec
                && let Some(w) = dst_lo
                && self.st.active.contains(&w)
                && let Some(&m) = self.st.masks.get(&w)
            {
                let b = self.boolean(m)?;
                Some(self.ballot_mask(b))
            } else if let (Some(el), Some(eh)) = (inst.read(Reg::S(EXEC)), inst.read(Reg::S(EXEC + 1))) {
                match (self.u32_of(el), self.u32_of(eh)) {
                    (Ok(l), Ok(h)) => Some((l, h)),
                    _ => None,
                }
            } else {
                None
            };
            if !is_wrexec && need_dst {
                let (ol, oh) = old_exec.ok_or("a lane mask read as data")?;
                if let Some(c) = dst_code {
                    self.write_s64(inst, c, ol, oh);
                }
            }
            if need_exec || need_scc || (is_wrexec && need_dst) {
                let new_exec = if let Some(w) = exec_lo
                    && self.st.active.contains(&w)
                    && let Some(&m) = self.st.masks.get(&w)
                {
                    let b = self.boolean(m)?;
                    self.ballot_mask(b)
                } else {
                    let (ol, oh) = old_exec.ok_or("a lane mask read as data")?;
                    let (sl, sh) = self.read_s64(inst, src.first().ok_or("a missing operand")?)?;
                    (exec_bitop(self, name, sl, ol)?, exec_bitop(self, name, sh, oh)?)
                };
                self.write_s64(inst, EXEC, new_exec.0, new_exec.1);
                if is_wrexec && let Some(c) = dst_code {
                    self.write_s64(inst, c, new_exec.0, new_exec.1);
                }
                let any = self.bin(op::BITWISE_OR, u, new_exec.0, new_exec.1);
                let nz = self.bin(op::I_NOT_EQUAL, bt, any, zero);
                self.set_scc(inst, nz);
            }
            self.missing(inst, "a lane mask read as data");
            return Ok(());
        }

        // Wave32 32-bit lane-mask ops (`s_mov_b32`, `s_and_b32`, ... writing a structured lane mask).
        if !self.native.wave64
            && matches!(
                name,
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
            && inst.writes.iter().any(|&(_, w)| self.is_mask(w))
        {
            let writes_needed = inst.writes.iter().any(|&(_, w)| need_val(self, w));
            if !writes_needed {
                self.missing(inst, "a lane mask read as data");
                return Ok(());
            }
            if let Some(Operand::Scalar { code, .. }) = *dst
                && let Some(lo_w) = inst.write(Reg::S(code))
                && self.st.active.contains(&lo_w)
                && let Some(&m) = self.st.masks.get(&lo_w)
            {
                let b = self.boolean(m)?;
                let (lo, _) = self.ballot_mask(b);
                self.vals.insert(lo_w, Val::U32(lo));
                if inst.write(Reg::Scc).is_some() {
                    let nz = self.bin(op::I_NOT_EQUAL, bt, lo, zero);
                    self.set_scc(inst, nz);
                }
                return Ok(());
            }
        }

        if name.ends_with("_b64")
            && matches!(
                name,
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
            )
        {
            let is_pure_mask = inst.writes.iter().any(|&(_, w)| self.is_mask(w));
            let writes_needed = inst.writes.iter().any(|&(_, w)| need_val(self, w));
            if is_pure_mask && !writes_needed {
                self.missing(inst, "a lane mask read as data");
                return Ok(());
            }
            // Active lane mask read as data: ballot directly at def.
            if let Some(Operand::Scalar { code, .. }) = *dst
                && let Some(lo_w) = inst.write(Reg::S(code))
                && writes_needed
                && self.st.active.contains(&lo_w)
                && let Some(&m) = self.st.masks.get(&lo_w)
            {
                let b = self.boolean(m)?;
                let (lo, hi) = self.ballot_mask(b);
                self.write_s64(inst, code, lo, hi);
                if inst.write(Reg::Scc).is_some() {
                    let any = self.bin(op::BITWISE_OR, u, lo, hi);
                    let nz = self.bin(op::I_NOT_EQUAL, bt, any, zero);
                    self.set_scc(inst, nz);
                }
                return Ok(());
            }
            // Otherwise evaluate as 64-bit data.
            let Some(Operand::Scalar { code, .. }) = *dst else {
                return Err("a scalar result without a register");
            };
            let (lo, hi) = match name {
                "s_mov_b64" => self.read_s64(inst, src.first().ok_or("a missing operand")?)?,
                "s_not_b64" => {
                    let (al, ah) = self.read_s64(inst, src.first().ok_or("a missing operand")?)?;
                    (self.m.value(op::NOT, u, &[al]), self.m.value(op::NOT, u, &[ah]))
                }
                "s_wqm_b64" => {
                    let (al, ah) = self.read_s64(inst, src.first().ok_or("a missing operand")?)?;
                    (self.wqm32(al), self.wqm32(ah))
                }
                "s_cselect_b64" => {
                    let (al, ah) = self.read_s64(inst, src.first().ok_or("a missing operand")?)?;
                    let (bl, bh) = self.read_s64(inst, src.get(1).ok_or("a missing operand")?)?;
                    let c = inst.read(Reg::Scc).ok_or("SCC")?;
                    let c = match self.get(c)? {
                        Val::Bool(x) => x,
                        Val::U32(x) => self.bin(op::I_NOT_EQUAL, bt, x, zero),
                        Val::Missing(w) => {
                            if self.record_gap(w) {
                                self.m.const_bool(false)
                            } else {
                                return Err(w);
                            }
                        }
                    };
                    (
                        self.m.value(op::SELECT, u, &[c, al, bl]),
                        self.m.value(op::SELECT, u, &[c, ah, bh]),
                    )
                }
                _ => {
                    let (al, ah) = self.read_s64(inst, src.first().ok_or("a missing operand")?)?;
                    let (bl, bh) = self.read_s64(inst, src.get(1).ok_or("a missing operand")?)?;
                    let apply = |l: &mut Self, a: Id, b: Id| match name {
                        "s_and_b64" => l.bin(op::BITWISE_AND, u, a, b),
                        "s_or_b64" => l.bin(op::BITWISE_OR, u, a, b),
                        "s_xor_b64" => l.bin(op::BITWISE_XOR, u, a, b),
                        "s_andn2_b64" => {
                            let nb = l.m.value(op::NOT, u, &[b]);
                            l.bin(op::BITWISE_AND, u, a, nb)
                        }
                        "s_orn2_b64" => {
                            let nb = l.m.value(op::NOT, u, &[b]);
                            l.bin(op::BITWISE_OR, u, a, nb)
                        }
                        "s_nand_b64" => {
                            let t = l.bin(op::BITWISE_AND, u, a, b);
                            l.m.value(op::NOT, u, &[t])
                        }
                        "s_nor_b64" => {
                            let t = l.bin(op::BITWISE_OR, u, a, b);
                            l.m.value(op::NOT, u, &[t])
                        }
                        _ => {
                            let t = l.bin(op::BITWISE_XOR, u, a, b);
                            l.m.value(op::NOT, u, &[t])
                        }
                    };
                    (apply(self, al, bl), apply(self, ah, bh))
                }
            };
            self.write_s64(inst, code, lo, hi);
            if inst.write(Reg::Scc).is_some() {
                let any = self.bin(op::BITWISE_OR, u, lo, hi);
                let nz = self.bin(op::I_NOT_EQUAL, bt, any, zero);
                self.set_scc(inst, nz);
            }
            return Ok(());
        }

        let s = |l: &mut Self, k: usize| -> Result<Id, Why> {
            let op = *src.get(k).ok_or("a missing operand")?;
            l.operand(inst, &op)
        };
        let simm = || -> u32 { i32::from(imm.unwrap_or(0) as i16) as u32 };
        let dst_reg = || -> Result<u8, Why> {
            match dst {
                Some(Operand::Scalar { code, .. }) => Ok(*code),
                _ => Err("a scalar result without a register"),
            }
        };
        let write = |l: &mut Self, x: Id| -> Result<(), Why> {
            let code = dst_reg()?;
            if let Some(w) = inst.write(Reg::S(code)) {
                l.vals.insert(w, Val::U32(x));
            }
            Ok(())
        };
        match name {
            "s_bcnt1_i32_b64" => {
                let (al, ah) = self.read_s64(inst, src.first().ok_or("a missing operand")?)?;
                let c0 = self.m.value(op::BIT_COUNT, u, &[al]);
                let c1 = self.m.value(op::BIT_COUNT, u, &[ah]);
                let r = self.bin(op::I_ADD, u, c0, c1);
                let nz = self.bin(op::I_NOT_EQUAL, bt, r, zero);
                self.set_scc(inst, nz);
                write(self, r)
            }
            "s_ff1_i32_b64" => {
                let (al, ah) = self.read_s64(inst, src.first().ok_or("a missing operand")?)?;
                let fa = self.m.ext(u, glsl::FIND_I_LSB, &[al]);
                let fb = self.m.ext(u, glsl::FIND_I_LSB, &[ah]);
                let k32 = self.m.const_u32(32);
                let fb32 = self.bin(op::I_ADD, u, fb, k32);
                let hi_none = self.bin(op::I_EQUAL, bt, ah, zero);
                let fb = self.m.value(op::SELECT, u, &[hi_none, fb, fb32]);
                let lo_some = self.bin(op::I_NOT_EQUAL, bt, al, zero);
                let r = self.m.value(op::SELECT, u, &[lo_some, fa, fb]);
                write(self, r)
            }
            "s_flbit_i32_b64" if extra_compute_ops() => {
                let (al, ah) = self.read_s64(inst, src.first().ok_or("a missing operand")?)?;
                let msb_h = self.m.ext(u, glsl::FIND_U_MSB, &[ah]);
                let msb_l = self.m.ext(u, glsl::FIND_U_MSB, &[al]);
                let k31 = self.m.const_u32(31);
                let k63 = self.m.const_u32(63);
                let m1 = self.m.const_u32(u32::MAX);
                let from_hi = self.bin(op::I_SUB, u, k31, msb_h);
                let from_lo = self.bin(op::I_SUB, u, k63, msb_l);
                let lo_none = self.bin(op::I_EQUAL, bt, al, zero);
                let lo_res = self.m.value(op::SELECT, u, &[lo_none, m1, from_lo]);
                let hi_some = self.bin(op::I_NOT_EQUAL, bt, ah, zero);
                let r = self.m.value(op::SELECT, u, &[hi_some, from_hi, lo_res]);
                write(self, r)
            }
            "s_lshl_b64" | "s_lshr_b64" | "s_ashr_i64" => {
                let code = dst_reg()?;
                let (al, ah) = self.read_s64(inst, src.first().ok_or("a missing operand")?)?;
                let sh = s(self, 1)?;
                let k63 = self.m.const_u32(63);
                let n = self.bin(op::BITWISE_AND, u, sh, k63);
                let n64 = self.m.value(op::U_CONVERT, self.t.u64, &[n]);
                let wide = self.join64(al, ah);
                let o = match name {
                    "s_lshl_b64" => op::SHIFT_LEFT_LOGICAL,
                    "s_lshr_b64" => op::SHIFT_RIGHT_LOGICAL,
                    _ => op::SHIFT_RIGHT_ARITHMETIC,
                };
                let r64 = self.bin(o, self.t.u64, wide, n64);
                let v2 = self.m.value(op::BITCAST, self.t.uvec2, &[r64]);
                let rl = self.m.value(op::COMPOSITE_EXTRACT, u, &[v2, 0]);
                let rh = self.m.value(op::COMPOSITE_EXTRACT, u, &[v2, 1]);
                self.write_s64(inst, code, rl, rh);
                let z64 = self.m.constant(self.t.u64, 0);
                let nz = self.bin(op::I_NOT_EQUAL, bt, r64, z64);
                self.set_scc(inst, nz);
                Ok(())
            }
            "s_cmp_eq_u64" | "s_cmp_lg_u64" => {
                let (al, ah) = self.read_s64(inst, src.first().ok_or("a missing operand")?)?;
                let (bl, bh) = self.read_s64(inst, src.get(1).ok_or("a missing operand")?)?;
                let a = self.join64(al, ah);
                let b = self.join64(bl, bh);
                let o = if name == "s_cmp_eq_u64" { op::I_EQUAL } else { op::I_NOT_EQUAL };
                let c = self.bin(o, bt, a, b);
                self.set_scc(inst, c);
                Ok(())
            }
            "s_bitset0_b32" | "s_bitset1_b32" => {
                let code = dst_reg()?;
                let old = self.u32_of(inst.read(Reg::S(code)).ok_or("an unread operand")?)?;
                let a = s(self, 0)?;
                let (k31, one) = (self.m.const_u32(31), self.m.const_u32(1));
                let n = self.bin(op::BITWISE_AND, u, a, k31);
                let bit = self.bin(op::SHIFT_LEFT_LOGICAL, u, one, n);
                let r = if name == "s_bitset1_b32" {
                    self.bin(op::BITWISE_OR, u, old, bit)
                } else {
                    let nb = self.m.value(op::NOT, u, &[bit]);
                    self.bin(op::BITWISE_AND, u, old, nb)
                };
                write(self, r)
            }
            "s_bfm_b64" if scalar_pack_ops() => {
                let code = dst_reg()?;
                let (width, shift) = (s(self, 0)?, s(self, 1)?);
                let mask = self.m.const_u32(63);
                let width = self.bin(op::BITWISE_AND, u, width, mask);
                let shift = self.bin(op::BITWISE_AND, u, shift, mask);
                let wide = self.t.u64;
                let one = self.m.constant(wide, 1);
                let bits = self.bin(op::SHIFT_LEFT_LOGICAL, wide, one, width);
                let bits = self.bin(op::I_SUB, wide, bits, one);
                let value = self.bin(op::SHIFT_LEFT_LOGICAL, wide, bits, shift);
                let pair = self.m.value(op::BITCAST, self.t.uvec2, &[value]);
                let lo = self.m.value(op::COMPOSITE_EXTRACT, u, &[pair, 0]);
                let hi = self.m.value(op::COMPOSITE_EXTRACT, u, &[pair, 1]);
                self.write_s64(inst, code, lo, hi);
                Ok(())
            }
            "s_pack_ll_b32_b16" | "s_pack_lh_b32_b16" | "s_pack_hh_b32_b16" if scalar_pack_ops() => {
                let (mut lo, mut hi) = (s(self, 0)?, s(self, 1)?);
                let half = self.m.const_u32(16);
                let mask = self.m.const_u32(0xffff);
                lo = if name == "s_pack_hh_b32_b16" {
                    self.bin(op::SHIFT_RIGHT_LOGICAL, u, lo, half)
                } else {
                    self.bin(op::BITWISE_AND, u, lo, mask)
                };
                hi = if name == "s_pack_ll_b32_b16" {
                    self.bin(op::SHIFT_LEFT_LOGICAL, u, hi, half)
                } else {
                    let mask = self.m.const_u32(0xffff_0000);
                    self.bin(op::BITWISE_AND, u, hi, mask)
                };
                let value = self.bin(op::BITWISE_OR, u, lo, hi);
                write(self, value)
            }
            "s_bitreplicate_b64_b32" if scalar_pack_ops() => {
                let code = dst_reg()?;
                let source = s(self, 0)?;
                let bits = self.m.const_u32(16);
                let lo = self.spread_scalar_bits(source);
                let hi = self.bin(op::SHIFT_RIGHT_LOGICAL, u, source, bits);
                let hi = self.spread_scalar_bits(hi);
                self.write_s64(inst, code, lo, hi);
                Ok(())
            }
            "s_bfm_b32" => {
                let (a, bb) = (s(self, 0)?, s(self, 1)?);
                let (k31, one) = (self.m.const_u32(31), self.m.const_u32(1));
                let a = self.bin(op::BITWISE_AND, u, a, k31);
                let bb = self.bin(op::BITWISE_AND, u, bb, k31);
                let m = self.bin(op::SHIFT_LEFT_LOGICAL, u, one, a);
                let m = self.bin(op::I_SUB, u, m, one);
                let r = self.bin(op::SHIFT_LEFT_LOGICAL, u, m, bb);
                write(self, r)
            }
            "s_abs_i32" => {
                let a = s(self, 0)?;
                let neg = self.bin(op::S_LESS_THAN, bt, a, zero);
                let na = self.m.value(op::S_NEGATE, u, &[a]);
                let r = self.m.value(op::SELECT, u, &[neg, na, a]);
                let nz = self.bin(op::I_NOT_EQUAL, bt, r, zero);
                self.set_scc(inst, nz);
                write(self, r)
            }
            "s_absdiff_i32" if extra_compute_ops() => {
                let (a, bb) = (s(self, 0)?, s(self, 1)?);
                let diff = self.bin(op::I_SUB, u, a, bb);
                let neg = self.bin(op::S_LESS_THAN, bt, diff, zero);
                let nd = self.m.value(op::S_NEGATE, u, &[diff]);
                let r = self.m.value(op::SELECT, u, &[neg, nd, diff]);
                let nz = self.bin(op::I_NOT_EQUAL, bt, r, zero);
                self.set_scc(inst, nz);
                write(self, r)
            }
            "s_sext_i32_i8" | "s_sext_i32_i16" if extra_compute_ops() => {
                let a = s(self, 0)?;
                let width = self.m.const_u32(if name == "s_sext_i32_i8" { 8 } else { 16 });
                let r = self.m.value(op::BIT_FIELD_S_EXTRACT, u, &[a, zero, width]);
                write(self, r)
            }
            "s_cmovk_i32" if extra_compute_ops() => {
                let code = dst_reg()?;
                let old = self.u32_of(inst.read(Reg::S(code)).ok_or("an unread operand")?)?;
                let k = self.m.const_u32(simm());
                let c = inst.read(Reg::Scc).ok_or("SCC")?;
                let c = match self.get(c)? {
                    Val::Bool(x) => x,
                    Val::U32(x) => self.bin(op::I_NOT_EQUAL, bt, x, zero),
                    Val::Missing(w) => {
                        if self.record_gap(w) {
                            self.m.const_bool(false)
                        } else {
                            return Err(w);
                        }
                    }
                };
                let r = self.m.value(op::SELECT, u, &[c, k, old]);
                write(self, r)
            }
            "s_wqm_b32" => {
                let a = s(self, 0)?;
                let r = self.wqm32(a);
                let nz = self.bin(op::I_NOT_EQUAL, bt, r, zero);
                self.set_scc(inst, nz);
                write(self, r)
            }
            "s_mov_b32" => {
                let a = s(self, 0)?;
                write(self, a)
            }
            "s_movk_i32" => {
                let k = self.m.const_u32(simm());
                write(self, k)
            }
            "s_add_u32" | "s_add_i32" | "s_sub_u32" | "s_sub_i32" | "s_mul_i32" | "s_and_b32"
            | "s_or_b32" | "s_xor_b32" | "s_andn2_b32" | "s_orn2_b32" | "s_nand_b32" | "s_nor_b32"
            | "s_xnor_b32" | "s_lshl_b32" | "s_lshr_b32" | "s_ashr_i32" | "s_min_u32" | "s_max_u32"
            | "s_min_i32" | "s_max_i32" | "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32"
            | "s_lshl4_add_u32" | "s_mul_hi_u32" | "s_bfe_u32" | "s_bfe_i32" | "s_addc_u32"
            | "s_subb_u32" | "s_cselect_b32" => {
                let (a, bb) = (s(self, 0)?, s(self, 1)?);
                let k31 = self.m.const_u32(31);
                let r = match name {
                    "s_add_u32" | "s_add_i32" => self.bin(op::I_ADD, u, a, bb),
                    "s_sub_u32" | "s_sub_i32" => self.bin(op::I_SUB, u, a, bb),
                    "s_mul_i32" => self.bin(op::I_MUL, u, a, bb),
                    "s_and_b32" => self.bin(op::BITWISE_AND, u, a, bb),
                    "s_or_b32" => self.bin(op::BITWISE_OR, u, a, bb),
                    "s_xor_b32" => self.bin(op::BITWISE_XOR, u, a, bb),
                    "s_andn2_b32" => {
                        let nb = self.m.value(op::NOT, u, &[bb]);
                        self.bin(op::BITWISE_AND, u, a, nb)
                    }
                    "s_orn2_b32" => {
                        let nb = self.m.value(op::NOT, u, &[bb]);
                        self.bin(op::BITWISE_OR, u, a, nb)
                    }
                    "s_nand_b32" => {
                        let x = self.bin(op::BITWISE_AND, u, a, bb);
                        self.m.value(op::NOT, u, &[x])
                    }
                    "s_nor_b32" => {
                        let x = self.bin(op::BITWISE_OR, u, a, bb);
                        self.m.value(op::NOT, u, &[x])
                    }
                    "s_xnor_b32" => {
                        let x = self.bin(op::BITWISE_XOR, u, a, bb);
                        self.m.value(op::NOT, u, &[x])
                    }
                    "s_lshl_b32" => {
                        let n = self.bin(op::BITWISE_AND, u, bb, k31);
                        self.bin(op::SHIFT_LEFT_LOGICAL, u, a, n)
                    }
                    "s_lshr_b32" => {
                        let n = self.bin(op::BITWISE_AND, u, bb, k31);
                        self.bin(op::SHIFT_RIGHT_LOGICAL, u, a, n)
                    }
                    "s_ashr_i32" => {
                        let n = self.bin(op::BITWISE_AND, u, bb, k31);
                        self.bin(op::SHIFT_RIGHT_ARITHMETIC, u, a, n)
                    }
                    "s_min_u32" => self.m.ext(u, glsl::UMIN, &[a, bb]),
                    "s_max_u32" => self.m.ext(u, glsl::UMAX, &[a, bb]),
                    "s_min_i32" => self.m.ext(u, glsl::SMIN, &[a, bb]),
                    "s_max_i32" => self.m.ext(u, glsl::SMAX, &[a, bb]),
                    "s_mul_hi_u32" => {
                        let st = self.m.declare_struct2(u);
                        let w = self.m.value(op::U_MUL_EXTENDED, st, &[a, bb]);
                        self.m.value(op::COMPOSITE_EXTRACT, u, &[w, 1])
                    }
                    "s_bfe_u32" | "s_bfe_i32" => {
                        let (k16, k127, k31m) = (self.m.const_u32(16), self.m.const_u32(127), self.m.const_u32(0x1F));
                        let off = self.bin(op::BITWISE_AND, u, bb, k31m);
                        let w = self.bin(op::SHIFT_RIGHT_LOGICAL, u, bb, k16);
                        let w = self.bin(op::BITWISE_AND, u, w, k127);
                        let k32 = self.m.const_u32(32);
                        let w = self.m.ext(u, glsl::UMIN, &[w, k32]);
                        let o = if name == "s_bfe_u32" { op::BIT_FIELD_U_EXTRACT } else { op::BIT_FIELD_S_EXTRACT };
                        self.m.value(o, u, &[a, off, w])
                    }
                    "s_addc_u32" | "s_subb_u32" => {
                        let c = inst.read(Reg::Scc).ok_or("SCC")?;
                        let c = self.u32_of(c)?;
                        if name == "s_addc_u32" {
                            let x = self.bin(op::I_ADD, u, a, bb);
                            self.bin(op::I_ADD, u, x, c)
                        } else {
                            let x = self.bin(op::I_SUB, u, a, bb);
                            self.bin(op::I_SUB, u, x, c)
                        }
                    }
                    "s_cselect_b32" => {
                        let c = inst.read(Reg::Scc).ok_or("SCC")?;
                        let c = match self.get(c)? {
                            Val::Bool(x) => x,
                            Val::U32(x) => self.bin(op::I_NOT_EQUAL, bt, x, zero),
                            Val::Missing(w) => {
                                if self.record_gap(w) {
                                    self.m.const_bool(false)
                                } else {
                                    return Err(w);
                                }
                            }
                        };
                        self.m.value(op::SELECT, u, &[c, a, bb])
                    }
                    _ => {
                        // s_lshl<n>_add_u32
                        let n = u32::from(name.as_bytes()[6] - b'0');
                        let k = self.m.const_u32(n);
                        let x = self.bin(op::SHIFT_LEFT_LOGICAL, u, a, k);
                        self.bin(op::I_ADD, u, x, bb)
                    }
                };
                // SCC: carry or borrow for the unsigned sums, else result != 0.
                let scc = match name {
                    "s_add_u32" => Some(self.bin(op::U_LESS_THAN, bt, r, a)),
                    "s_sub_u32" => Some(self.bin(op::U_LESS_THAN, bt, a, bb)),
                    "s_and_b32" | "s_or_b32" | "s_xor_b32" | "s_andn2_b32" | "s_orn2_b32" | "s_nand_b32"
                    | "s_nor_b32" | "s_xnor_b32" | "s_lshl_b32" | "s_lshr_b32" | "s_ashr_i32" | "s_bfe_u32"
                    | "s_bfe_i32" => Some(self.bin(op::I_NOT_EQUAL, bt, r, zero)),
                    _ => None,
                };
                if let Some(c) = scc {
                    self.set_scc(inst, c);
                } else if inst.write(Reg::Scc).is_some() {
                    if let Some(w) = inst.write(Reg::Scc) {
                        self.vals.insert(w, Val::Missing("an SCC not lowered"));
                    }
                }
                write(self, r)
            }
            "s_not_b32" | "s_brev_b32" | "s_bcnt1_i32_b32" | "s_ff1_i32_b32" | "s_flbit_i32_b32" => {
                let a = s(self, 0)?;
                let r = match name {
                    "s_not_b32" => self.m.value(op::NOT, u, &[a]),
                    "s_brev_b32" => self.m.value(op::BIT_REVERSE, u, &[a]),
                    "s_bcnt1_i32_b32" => self.m.value(op::BIT_COUNT, u, &[a]),
                    "s_ff1_i32_b32" => self.m.ext(u, glsl::FIND_I_LSB, &[a]),
                    _ => {
                        let msb = self.m.ext(u, glsl::FIND_U_MSB, &[a]);
                        let k31 = self.m.const_u32(31);
                        let r = self.bin(op::I_SUB, u, k31, msb);
                        let none = self.bin(op::I_EQUAL, bt, a, zero);
                        let m1 = self.m.const_u32(u32::MAX);
                        self.m.value(op::SELECT, u, &[none, m1, r])
                    }
                };
                if name == "s_not_b32" || name == "s_bcnt1_i32_b32" {
                    let c = self.bin(op::I_NOT_EQUAL, bt, r, zero);
                    self.set_scc(inst, c);
                }
                write(self, r)
            }
            "s_addk_i32" | "s_mulk_i32" => {
                let code = dst_reg()?;
                let old = inst.read(Reg::S(code)).ok_or("an unread operand")?;
                let old = self.u32_of(old)?;
                let k = self.m.const_u32(simm());
                let r = if name == "s_addk_i32" {
                    self.bin(op::I_ADD, u, old, k)
                } else {
                    self.bin(op::I_MUL, u, old, k)
                };
                if let Some(w) = inst.write(Reg::Scc) {
                    self.vals.insert(w, Val::Missing("an SCC not lowered"));
                }
                write(self, r)
            }
            _ if name.starts_with("s_cmp_") || name.starts_with("s_cmpk_") => {
                let (a, bb) = if name.starts_with("s_cmpk_") {
                    let a = s(self, 0)?;
                    let k = if name.ends_with("_u32") {
                        u32::from(imm.unwrap_or(0))
                    } else {
                        simm()
                    };
                    (a, self.m.const_u32(k))
                } else {
                    (s(self, 0)?, s(self, 1)?)
                };
                let rest = name.trim_start_matches("s_cmpk_").trim_start_matches("s_cmp_");
                let o = match rest {
                    "eq_u32" | "eq_i32" => op::I_EQUAL,
                    "lg_u32" | "lg_i32" => op::I_NOT_EQUAL,
                    "gt_u32" => op::U_GREATER_THAN,
                    "ge_u32" => op::U_GREATER_THAN_EQUAL,
                    "lt_u32" => op::U_LESS_THAN,
                    "le_u32" => op::U_LESS_THAN_EQUAL,
                    "gt_i32" => op::S_GREATER_THAN,
                    "ge_i32" => op::S_GREATER_THAN_EQUAL,
                    "lt_i32" => op::S_LESS_THAN,
                    "le_i32" => op::S_LESS_THAN_EQUAL,
                    _ => return Err("a scalar compare"),
                };
                let c = self.bin(o, bt, a, bb);
                self.set_scc(inst, c);
                Ok(())
            }
            "s_bitcmp0_b32" | "s_bitcmp1_b32" => {
                let (a, bb) = (s(self, 0)?, s(self, 1)?);
                let k31 = self.m.const_u32(31);
                let n = self.bin(op::BITWISE_AND, u, bb, k31);
                let x = self.bin(op::SHIFT_RIGHT_LOGICAL, u, a, n);
                let one = self.m.const_u32(1);
                let x = self.bin(op::BITWISE_AND, u, x, one);
                let want = if name == "s_bitcmp1_b32" { one } else { zero };
                let c = self.bin(op::I_EQUAL, bt, x, want);
                self.set_scc(inst, c);
                Ok(())
            }
            "s_getpc_b64" => {
                let code = dst_reg()?;
                let pc = self.m.const_u32(inst.machine.offset as u32 + 4);
                self.write_s64(inst, code, pc, zero);
                Ok(())
            }
            "s_setpc_b64" | "s_swappc_b64" => Err("a program-counter operation"),
            _ => Err(name),
        }
    }

    // ---- scalar memory ----

    /// The 64-bit device address of `a` (a root buffer or a buffer record),
    /// and the slot of a table.
    pub(super) fn table_slot(&mut self, a: &Address) -> Result<Id, Why> {
        self.heap_slot(a, false)
    }

    /// The global slot a descriptor at `a` names: a table's or a whole
    /// heap's (SM 6.6) base slot, plus the byte offset over the descriptor
    /// size (32 for views, 16 for `sampler`s).
    pub(super) fn heap_slot(&mut self, a: &Address, sampler: bool) -> Result<Id, Why> {
        let e = *self.native.layout.get(a.param).ok_or("an address from title memory")?;
        match (e.root, sampler) {
            (RootType::Table, _) | (RootType::ResourceHeap, false) | (RootType::SamplerHeap, true) => {}
            _ => return Err("a descriptor outside a table"),
        }
        // owstamp:skip-begin owstamp:skip-v2-begin
        let slot_key = (a.param, a.offset, a.dynamic, a.dynamic2, sampler);
        if super::super::fast_part("buf")
            && let Some(entries) = self.slot_cache.get(&slot_key)
            && let Some(&(_, _, _, cached)) =
                entries.iter().find(|&&(db, dl, dt, _)| self.def_dominates(db, dl, dt))
        {
            return Ok(cached);
        }
        // owstamp:skip-end owstamp:skip-v2-end
        let base = self.user(u32::from(e.user_data))?;
        let push_idx = self.push_slot(u32::from(e.user_data))?;
        let u = self.t.u32;
        let mut off = self.m.const_u32(a.offset);
        let shift = if sampler { 4 } else { 5 };
        if a.has_dynamic() {
            self.dynamic_tables = true;
        } else if !sampler && e.root == RootType::Table {
            self.table_uses.push((push_idx, a.offset >> 5));
        }
        for d in [a.dynamic, a.dynamic2].into_iter().flatten() {
            let d = self.u32_of(d)?;
            off = self.bin(op::I_ADD, u, off, d);
        }
        let ks = self.m.const_u32(shift);
        let k = self.bin(op::SHIFT_RIGHT_LOGICAL, u, off, ks);
        // owstamp:skip-begin owstamp:skip-v2-begin
        if super::super::fast_part("buf") {
            let res = self.bin(op::I_ADD, u, base, k);
            let lbl = self.m.cur_label;
            let top = lbl == self.cur_top_label;
            self.slot_cache.entry(slot_key).or_default().push((self.cur, lbl, top, res));
            return Ok(res);
        }
        // owstamp:skip-end owstamp:skip-v2-end
        Ok(self.bin(op::I_ADD, u, base, k))
    }

    pub(super) fn usage_bitset(&mut self) -> (Id, Id) {
        if let Some(u) = self.usage {
            return u;
        }
        let pointee = self.m.ty_words_struct();
        let ptr = self.m.ty(Type::Pointer(STORAGE_BUFFER, pointee));
        let var = self.m.variable(ptr, STORAGE_BUFFER);
        self.m.decorate(var, &[DESCRIPTOR_SET, 0]);
        self.m.decorate(var, &[BINDING, BINDING_USAGE]);
        let elem = self.m.ty(Type::Pointer(STORAGE_BUFFER, self.t.u32));
        self.interface.push(var);
        self.usage = Some((var, elem));
        (var, elem)
    }

    /// `gl_HelperInvocation` of a pixel shader, as a bool value.
    pub(super) fn is_helper_lane(&mut self) -> Id {
        let bt = self.t.bool;
        let hvar = match self.helper_var {
            Some(v) => v,
            None => {
                let pty = self.m.ty(Type::Pointer(INPUT, bt));
                let v = self.m.variable(pty, INPUT);
                self.m.decorate(v, &[BUILT_IN, 23]); // HelperInvocation
                self.interface.push(v);
                self.helper_var = Some(v);
                v
            }
        };
        self.m.value(op::LOAD, bt, &[hvar])
    }

    /// Mark global sampled-image slot `slot` in the GPU usage bitset
    /// (binding 6). Checks the cached bit first so warm slots execute zero
    /// atomics, and deduplicates uniform waves via `AllEqual` + `Elect`.
    // owstamp:skip-begin owstamp:skip-v2-begin
    /// Whether `src` was already marked in `mark_image_use` by an earlier
    /// instruction in the same block or a dominating block (with an equal or
    /// broader lane guard and no loop redefinition in between).
    pub(super) fn already_marked_image(
        &self,
        src: &Source,
        b: usize,
        cur_guard: Option<Bool>,
    ) -> bool {
        fn source_in_loops(src: &Source, loops: &[&Vec<bool>]) -> bool {
            match src {
                Source::Loaded { load, .. } | Source::Fetched { load, .. } => {
                    loops.iter().any(|m| m[load.0])
                }
                Source::Phi { block, args } => {
                    loops.iter().any(|m| m[*block]) || args.iter().any(|a| source_in_loops(a, loops))
                }
                Source::LanePhi { block, args } => {
                    loops.iter().any(|m| m[*block])
                        || args.iter().flatten().any(|a| source_in_loops(a, loops))
                }
                Source::Select { args, .. } | Source::Lanes { args, .. } => {
                    args.iter().any(|a| source_in_loops(a, loops))
                }
                Source::Built { .. } | Source::Constant(_) => false,
            }
        }
        for (prev_src, prev_b, prev_g) in &self.marked_images {
            if prev_src != src {
                continue;
            }
            let guard_ok = match (*prev_g, cur_guard) {
                (None, _) => true,
                (Some(pg), Some(cg)) => pg == cg || self.st.bools.always(cg, pg),
                (Some(_), None) => false,
            };
            if !guard_ok {
                continue;
            }
            if *prev_b == b {
                return true;
            }
            if let Some(layout) = &self.layout
                && layout.dominates(*prev_b, b)
            {
                // If `b` entered any loop that `prev_b` is outside, ensure `src`
                // has no load/phi inside those loops (and no dynamic value defined inside them).
                let entered: Vec<&Vec<bool>> = self
                    .forest
                    .loops
                    .iter()
                    .filter(|lp| lp.1[b] && !lp.1[*prev_b])
                    .map(|lp| &lp.1)
                    .collect();
                if entered.is_empty() || !source_in_loops(src, &entered) {
                    return true;
                }
            }
        }
        false
    }
    // owstamp:skip-end owstamp:skip-v2-end
    pub(super) fn mark_image_use(&mut self, slot: Id, guard: Option<Id>) {
        // owstamp:skip-begin owstamp:skip-v2-begin
        if super::super::fast_part("mark") {
            let (var, elem) = self.usage_bitset();
            let (u, bt) = (self.t.u32, self.t.bool);
            let [zero, one, five, low] = [0, 1, 5, 31].map(|k| self.m.const_u32(k));
            let mut active = guard;
            if self.native.stage == HwStage::Ps {
                let helper = self.is_helper_lane();
                let own = self.m.value(op::LOGICAL_NOT, bt, &[helper]);
                active = Some(match active {
                    Some(g) => self.bin(op::LOGICAL_AND, bt, g, own),
                    None => own,
                });
            }
            let outer = active.map(|a| self.begin_if(a));
            let word = self.bin(op::SHIFT_RIGHT_LOGICAL, u, slot, five);
            let p = self.m.value(op::ACCESS_CHAIN, elem, &[var, zero, word]);
            let marked = self.m.value(op::LOAD, u, &[p]);
            let bit = self.bin(op::BITWISE_AND, u, slot, low);
            let mask = self.bin(op::SHIFT_LEFT_LOGICAL, u, one, bit);
            let test = self.bin(op::BITWISE_AND, u, marked, mask);
            let missing = self.bin(op::I_EQUAL, bt, test, zero);
            let inner = self.begin_if(missing);
            if self.native.stage == HwStage::Ms && self.mesh_compute.is_none() {
                let dev_scope = self.m.const_u32(1);
                let _ = self.m.value(op::ATOMIC_OR, u, &[p, dev_scope, zero, mask]);
            } else {
                self.m.capability(61); // GroupNonUniform
                self.m.capability(62); // GroupNonUniformVote
                let scope = self.m.const_u32(3); // Subgroup
                let same = self.m.value(op::GROUP_NON_UNIFORM_ALL_EQUAL, bt, &[scope, slot]);
                let diff = self.m.value(op::LOGICAL_NOT, bt, &[same]);
                let elect = self.m.value(op::GROUP_NON_UNIFORM_ELECT, bt, &[scope]);
                let do_atomic = self.bin(op::LOGICAL_OR, bt, diff, elect);
                let atomic_merge = self.begin_if(do_atomic);
                let dev_scope = self.m.const_u32(1);
                let _ = self.m.value(op::ATOMIC_OR, u, &[p, dev_scope, zero, mask]);
                self.end_if(atomic_merge);
            }
            self.end_if(inner);
            if let Some(outer) = outer {
                self.end_if(outer);
            }
            return;
        }
        // owstamp:skip-end owstamp:skip-v2-end
        let (var, elem) = self.usage_bitset();
        let (u, bt) = (self.t.u32, self.t.bool);
        let (k0, k1, k5, k31) = (
            self.m.const_u32(0),
            self.m.const_u32(1),
            self.m.const_u32(5),
            self.m.const_u32(31),
        );
        let word = self.bin(op::SHIFT_RIGHT_LOGICAL, u, slot, k5);
        let len = self.m.value(op::ARRAY_LENGTH, u, &[var, 0]);
        let mut active = self.bin(op::U_LESS_THAN, bt, word, len);
        if let Some(g) = guard {
            active = self.bin(op::LOGICAL_AND, bt, active, g);
        }
        if self.native.stage == HwStage::Ps {
            let is_helper = self.is_helper_lane();
            let not_helper = self.m.value(op::LOGICAL_NOT, bt, &[is_helper]);
            active = self.bin(op::LOGICAL_AND, bt, active, not_helper);
        }
        let outer_merge = self.begin_if(active);
        let ptr = self.m.value(op::ACCESS_CHAIN, elem, &[var, k0, word]);
        let cur = self.m.value(op::LOAD, u, &[ptr]);
        let bit = self.bin(op::BITWISE_AND, u, slot, k31);
        let mask = self.bin(op::SHIFT_LEFT_LOGICAL, u, k1, bit);
        let test = self.bin(op::BITWISE_AND, u, cur, mask);
        let missing = self.bin(op::I_EQUAL, bt, test, k0);
        let inner_merge = self.begin_if(missing);
        if self.native.stage == HwStage::Ms && self.mesh_compute.is_none() {
            // Avoid subgroup capabilities in lowered mesh vertex shaders; the
            // bit check above already skips atomics for warm slots.
            let dev_scope = self.m.const_u32(1); // Device
            let _ = self.m.value(op::ATOMIC_OR, u, &[ptr, dev_scope, k0, mask]);
        } else {
            self.m.capability(61); // GroupNonUniform
            self.m.capability(62); // GroupNonUniformVote
            let scope = self.m.const_u32(3); // Subgroup
            let same = self.m.value(op::GROUP_NON_UNIFORM_ALL_EQUAL, bt, &[scope, slot]);
            let diff = self.m.value(op::LOGICAL_NOT, bt, &[same]);
            let elect = self.m.value(op::GROUP_NON_UNIFORM_ELECT, bt, &[scope]);
            let do_atomic = self.bin(op::LOGICAL_OR, bt, diff, elect);
            let atomic_merge = self.begin_if(do_atomic);
            let dev_scope = self.m.const_u32(1); // Device
            let _ = self.m.value(op::ATOMIC_OR, u, &[ptr, dev_scope, k0, mask]);
            self.end_if(atomic_merge);
        }
        self.end_if(inner_merge);
        self.end_if(outer_merge);
    }
    // owstamp:skip-begin owstamp:skip-v2-begin

    /// Marks `slot` for `v4` (`shader-v4x` parity): drops `OpArrayLength` and
    /// batches pixel marks into `MARK_PHASE_DWORD` 1/8-wave checks.
    pub(super) fn mark_later(&mut self, slot: Id, guard: Option<Id>) -> bool {
        if !crate::programs::v4() {
            return false;
        }
        if self.native.stage != HwStage::Ps {
            self.mark_slot(slot, guard);
            return true;
        }
        self.marks.push((slot, guard));
        if self.marks.len() >= MARKS {
            self.mark_pending();
        }
        true
    }

    pub(super) fn mark_pending(&mut self) {
        if self.marks.is_empty() {
            return;
        }
        let marks = std::mem::take(&mut self.marks);
        let on = *self.mark_wave.get_or_insert_with(|| self.m.id());
        let merge = self.begin_if(on);
        for (at, &mark) in marks.iter().enumerate() {
            if !marks[..at].contains(&mark) {
                self.mark_slot(mark.0, mark.1);
            }
        }
        self.end_if(merge);
    }

    fn mark_slot(&mut self, slot: Id, guard: Option<Id>) {
        let (var, elem) = self.usage_bitset();
        let (u, bt) = (self.t.u32, self.t.bool);
        let [zero, one, five, low] = [0, 1, 5, 31].map(|k| self.m.const_u32(k));
        let mut active = guard;
        if self.native.stage == HwStage::Ps {
            let helper = self.is_helper_lane();
            let own = self.m.value(op::LOGICAL_NOT, bt, &[helper]);
            active = Some(match active {
                Some(guard) => self.bin(op::LOGICAL_AND, bt, guard, own),
                None => own,
            });
        }
        let outer = active.map(|active| self.begin_if(active));
        let word = self.bin(op::SHIFT_RIGHT_LOGICAL, u, slot, five);
        let p = self.m.value(op::ACCESS_CHAIN, elem, &[var, zero, word]);
        let marked = self.m.value(op::LOAD, u, &[p]);
        let bit = self.bin(op::BITWISE_AND, u, slot, low);
        let mask = self.bin(op::SHIFT_LEFT_LOGICAL, u, one, bit);
        let marked = self.bin(op::BITWISE_AND, u, marked, mask);
        let mut missing = self.bin(op::I_EQUAL, bt, marked, zero);
        if self.native.stage != HwStage::Ms || self.mesh_compute.is_some() {
            self.m.capability(61); // GroupNonUniform
            self.m.capability(62); // GroupNonUniformVote
            let scope = self.m.const_u32(3); // Subgroup
            let inner = self.begin_if(missing);
            let same = self.m.value(op::GROUP_NON_UNIFORM_ALL_EQUAL, bt, &[scope, slot]);
            let first = self.m.value(op::GROUP_NON_UNIFORM_ELECT, bt, &[scope]);
            let other = self.m.value(op::LOGICAL_NOT, bt, &[same]);
            missing = self.bin(op::LOGICAL_OR, bt, other, first);
            self.mark_word(p, mask, missing);
            self.end_if(inner);
        } else {
            self.mark_word(p, mask, missing);
        }
        if let Some(outer) = outer {
            self.end_if(outer);
        }
    }

    fn mark_word(&mut self, p: Id, mask: Id, on: Id) {
        let merge = self.begin_if(on);
        let (device, none) = (self.m.const_u32(1), self.m.const_u32(0));
        let _ = self.m.value(op::ATOMIC_OR, self.t.u32, &[p, device, none, mask]);
        self.end_if(merge);
    }

    pub(super) fn declare_mark_wave(&mut self, on: Id) {
        let (u, bt) = (self.t.u32, self.t.bool);
        let (records, elem) = self.records();
        let (zero, at) = (self.m.const_u32(0), self.m.const_u32(MARK_PHASE_DWORD));
        let p = self.m.value(op::ACCESS_CHAIN, elem, &[records, zero, at]);
        let phase = self.m.value(op::LOAD, u, &[p]);
        let [x, y] = self.pixel_tile();
        let three = self.m.const_u32(3);
        let y = self.bin(op::I_MUL, u, y, three);
        let tile = self.bin(op::I_ADD, u, x, y);
        self.m.capability(61); // GroupNonUniform
        self.m.capability(64); // GroupNonUniformBallot
        let scope = self.m.const_u32(3); // Subgroup
        let tile = self.m.value(op::GROUP_NON_UNIFORM_BROADCAST_FIRST, u, &[scope, tile]);
        let at = self.bin(op::I_ADD, u, tile, phase);
        let seven = self.m.const_u32(7);
        let at = self.bin(op::BITWISE_AND, u, at, seven);
        let mine = self.bin(op::I_EQUAL, bt, at, zero);
        let all = self.bin(op::I_EQUAL, bt, phase, zero);
        self.m.emit(op::LOGICAL_OR, &[bt, on, mine, all]);
    }
    // owstamp:skip-end owstamp:skip-v2-end

    fn spread_scalar_bits(&mut self, value: Id) -> Id {
        let ty = self.t.u32;
        let low_half = self.m.const_u32(0xffff);
        let mut bits = self.bin(op::BITWISE_AND, ty, value, low_half);
        for (shift, mask) in [(8, 0x00ff_00ff), (4, 0x0f0f_0f0f), (2, 0x3333_3333), (1, 0x5555_5555)] {
            let shift = self.m.const_u32(shift);
            let mask = self.m.const_u32(mask);
            let shifted = self.bin(op::SHIFT_LEFT_LOGICAL, ty, bits, shift);
            let both = self.bin(op::BITWISE_OR, ty, bits, shifted);
            bits = self.bin(op::BITWISE_AND, ty, both, mask);
        }
        let one = self.m.const_u32(1);
        let odd = self.bin(op::SHIFT_LEFT_LOGICAL, ty, bits, one);
        self.bin(op::BITWISE_OR, ty, bits, odd)
    }

    pub(super) fn records(&mut self) -> (Id, Id) {
        if let Some(r) = self.records {
            return r;
        }
        let pointee = self.m.ty_words_struct();
        let ptr = self.m.ty(Type::Pointer(STORAGE_BUFFER, pointee));
        let var = self.m.variable(ptr, STORAGE_BUFFER);
        self.m.decorate(var, &[DESCRIPTOR_SET, 0]);
        self.m.decorate(var, &[BINDING, BINDING_RECORDS]);
        self.m.decorate(var, &[NON_WRITABLE]);
        let elem = self.m.ty(Type::Pointer(STORAGE_BUFFER, self.t.u32));
        self.interface.push(var);
        self.records = Some((var, elem));
        (var, elem)
    }

    /// Dword `k` of slot `slot`'s buffer record.
    pub(super) fn record(&mut self, slot: Id, k: u32) -> Id {
        let (var, elem) = self.records();
        let u = self.t.u32;
        let k3 = self.m.const_u32(3);
        let base = self.bin(op::SHIFT_LEFT_LOGICAL, u, slot, k3);
        let kk = self.m.const_u32(k);
        let idx = self.bin(op::I_ADD, u, base, kk);
        let zero = self.m.const_u32(0);
        let ptr = self.m.value(op::ACCESS_CHAIN, elem, &[var, zero, idx]);
        self.m.value(op::LOAD, u, &[ptr])
    }

    // owstamp:skip-begin owstamp:skip-v2-begin
    /// The words of a scalar load at `site` that reaches past one descriptor of
    /// a table: 16 words are two of them side by side, and each has a record
    /// of its own. Only the first one's was read, and a size taken from the
    /// second one was 0: the smallest and largest depth of the sun's shadow
    /// (45421d27) then read one texel everywhere, and whole tiles went dark.
    fn descriptors_side_by_side(&mut self, a: &Address, site: Site, n: u32) -> Result<Vec<Id>, Why> {
        let u = self.t.u32;
        let zero = self.m.const_u32(0);
        let first_word = (a.offset & 31) / 4;
        let mut out = vec![zero; n as usize];
        for nth in 0..(first_word + n).div_ceil(8) {
            let (mut image, mut buffer) = (false, false);
            for d in self.res.descriptors.iter().filter(|d| d.role == Role::Resource) {
                let this = d.source.leaves().into_iter().any(|l| matches!(*l, Source::Loaded { load, first }
                    if load == site && (first_word + u32::from(first)) / 8 == nth));
                if this {
                    match &self.p.blocks[d.site.0].insts[d.site.1].fields {
                        Fields::Image { .. } => image = true,
                        Fields::Buffer { .. } | Fields::Smem { .. } => buffer = true,
                        _ => {}
                    }
                }
            }
            let slot = self.table_slot(&Address { offset: (a.offset & !31) + 32 * nth, ..*a })?;
            let held = [0, 1, 2, 3].map(|k| self.record(slot, k));
            let words = if image || !buffer {
                [zero, held[0], held[1], held[2], held[3]]
            } else {
                // As for one buffer in `smem`: the stride beside the address,
                // and the size in elements.
                let [lo, hi, size, stride] = held;
                let (k16, mask14, mask16, one) = (self.m.const_u32(16), self.m.const_u32(0x3FFF), self.m.const_u32(0xFFFF), self.m.const_u32(1));
                let bits = self.bin(op::BITWISE_AND, u, stride, mask14);
                let bits = self.bin(op::SHIFT_LEFT_LOGICAL, u, bits, k16);
                let hi = self.bin(op::BITWISE_AND, u, hi, mask16);
                let d1 = self.bin(op::BITWISE_OR, u, hi, bits);
                let has_stride = self.bin(op::U_GREATER_THAN, self.t.bool, stride, one);
                let by = self.m.value(op::SELECT, u, &[has_stride, stride, one]);
                let elems = self.bin(op::U_DIV, u, size, by);
                let d2 = self.m.value(op::SELECT, u, &[has_stride, elems, size]);
                [lo, d1, d2, zero, zero]
            };
            for (k, out) in out.iter_mut().enumerate() {
                let word = first_word + k as u32;
                if word / 8 == nth && let Some(&w) = words.get(word as usize % 8) {
                    *out = w;
                }
            }
        }
        Ok(out)
    }
    // owstamp:skip-end owstamp:skip-v2-end
    pub(super) fn declare_read_guard(&mut self, address: Id) {
        let (records, elem) = self.records();
        let u = self.t.u32;
        let len = self.m.value(op::ARRAY_LENGTH, u, &[records, 0]);
        let zero = self.m.const_u32(0);
        let mut words = [0; 2];
        for (word, from_end) in words.iter_mut().zip([2, 1]) {
            let offset = self.m.const_u32(from_end);
            let index = self.bin(op::I_SUB, u, len, offset);
            let ptr = self.m.value(op::ACCESS_CHAIN, elem, &[records, zero, index]);
            *word = self.m.value(op::LOAD, u, &[ptr]);
        }
        let pair = self.m.value(op::COMPOSITE_CONSTRUCT, self.t.uvec2, &words);
        self.m.emit(op::BITCAST, &[self.t.u64, address, pair]);
    }

    pub(super) fn join64(&mut self, lo: Id, hi: Id) -> Id {
        let v = self.m.value(op::COMPOSITE_CONSTRUCT, self.t.uvec2, &[lo, hi]);
        self.m.value(op::BITCAST, self.t.u64, &[v])
    }

    /// `n` dwords from device address `base` plus byte offset `off`.
    pub(super) fn load_words(&mut self, base: Id, off: Id, n: u32) -> Vec<Id> {
        let u = self.t.u32;
        // owstamp:skip-begin
        if super::super::v2_part("reads") {
            return self.read_words(base, off, n);
        }
        // owstamp:skip-end
        if n > 1 && self.native.stage == HwStage::Cs && super::super::prune_compute_cfg() {
            let dword_mask = self.m.const_u32(!3);
            let aligned = self.bin(op::BITWISE_AND, u, off, dword_mask);
            let offset = self.m.value(op::U_CONVERT, self.t.u64, &[aligned]);
            let start = self.bin(op::I_ADD, self.t.u64, base, offset);
            let mut words = Vec::with_capacity(n as usize);
            for first in (0..n).step_by(4) {
                let count = (n - first).min(4);
                let addr = if first == 0 {
                    start
                } else {
                    let step = self.m.constant(self.t.u64, u64::from(first) * 4);
                    self.bin(op::I_ADD, self.t.u64, start, step)
                };
                let ty = if count == 1 { u } else { self.m.vec(u, count) };
                let pointer = self.m.ty(Type::Pointer(PHYSICAL, ty));
                let ptr = self.m.value(op::CONVERT_U_TO_PTR, pointer, &[addr]);
                let loaded = self.m.value(op::LOAD, ty, &[ptr, ALIGNED, 4]);
                if count == 1 {
                    words.push(loaded);
                } else {
                    words.extend((0..count).map(|i| self.m.value(op::COMPOSITE_EXTRACT, u, &[loaded, i])));
                }
            }
            return words;
        }
        let ptr = self.m.value(op::CONVERT_U_TO_PTR, self.t.psb_words, &[base]);
        let k2 = self.m.const_u32(2);
        let index = self.bin(op::SHIFT_RIGHT_LOGICAL, u, off, k2);
        let zero = self.m.const_u32(0);
        (0..n)
            .map(|k| {
                let kk = self.m.const_u32(k);
                let i = if k == 0 { index } else { self.bin(op::I_ADD, u, index, kk) };
                let p = self.m.value(op::ACCESS_CHAIN, self.t.psb_u32, &[ptr, zero, i]);
                let id = self.m.id();
                self.m.emit(op::LOAD, &[u, id, p, ALIGNED, 4]);
                id
            })
            .collect()
    }

    /// Guarded `load_words`: skips the `PhysicalStorageBuffer` load and
    /// returns zeros when `base == 0` or (if `size` is given) the range
    /// `[off, off + 4*n)` is out of bounds.
    pub(super) fn load_words_checked(&mut self, base: Id, size: Option<Id>, off: Id, n: u32) -> Vec<Id> {
        let (u, bt) = (self.t.u32, self.t.bool);
        // owstamp:skip-begin owstamp:skip-v2-begin
        if super::super::fast_part("buf") {
            let mut ok = self.non_null_base(base);
            if let Some(size) = size {
                let bytes = self.m.const_u32(4 * n);
                let end = self.bin(op::I_ADD, u, off, bytes);
                let fits = self.bin(op::U_LESS_THAN_EQUAL, bt, end, size);
                let no_wrap = self.bin(op::U_LESS_THAN_EQUAL, bt, off, end);
                let in_bounds = self.bin(op::LOGICAL_AND, bt, fits, no_wrap);
                ok = self.bin(op::LOGICAL_AND, bt, ok, in_bounds);
            }
            return self.load_words_guarded(base, off, n, ok);
        }
        // owstamp:skip-end owstamp:skip-v2-end
        let zero64 = self.m.constant(self.t.u64, 0);
        let mut ok = self.bin(op::I_NOT_EQUAL, bt, base, zero64);
        if let Some(size) = size {
            let bytes = self.m.const_u32(4 * n);
            let end = self.bin(op::I_ADD, u, off, bytes);
            let fits = self.bin(op::U_LESS_THAN_EQUAL, bt, end, size);
            let no_wrap = self.bin(op::U_LESS_THAN_EQUAL, bt, off, end);
            let in_bounds = self.bin(op::LOGICAL_AND, bt, fits, no_wrap);
            ok = self.bin(op::LOGICAL_AND, bt, ok, in_bounds);
        }
        self.load_words_guarded(base, off, n, ok)
    }

    // owstamp:skip-begin
    /// [`Self::load_words`] as the console reads them: up to four dwords at
    /// once, from memory said to be constant where the program leaves it be.
    fn read_words(&mut self, base: Id, off: Id, n: u32) -> Vec<Id> {
        let (u, wide) = (self.t.u32, self.t.u64);
        // owstamp:skip-v2-begin
        let start = if super::super::fast_part("buf")
            && let Some(c) = self.m.const_u32_val(off)
        {
            let aligned = c & !3;
            if aligned == 0 {
                base
            } else {
                let off64 = self.m.constant(wide, u64::from(aligned));
                self.bin(op::I_ADD, wide, base, off64)
            }
        } else {
        // owstamp:skip-v2-end
        let dwords = self.m.const_u32(!3);
        let off = self.bin(op::BITWISE_AND, u, off, dwords);
        let off = self.m.value(op::U_CONVERT, wide, &[off]);
        let start = self.bin(op::I_ADD, wide, base, off);
        // owstamp:skip-v2-begin
            start
        };
        // owstamp:skip-v2-end
        let zero = self.m.const_u32(0);
        let mut words = Vec::with_capacity(n as usize);
        for first in (0..n).step_by(4) {
            let count = (n - first).min(4);
            let at = if first == 0 {
                start
            } else {
                let step = self.m.constant(wide, u64::from(first) * 4);
                self.bin(op::I_ADD, wide, start, step)
            };
            let ty = if count == 1 { u } else { self.m.vec(u, count) };
            let (block, value) = match self.reads[count as usize - 1] {
                Some(t) => t,
                None => {
                    let st = self.m.declare(op::TYPE_STRUCT, &[ty]);
                    self.m.decorate(st, &[2]); // Block
                    self.m.member_decorate(st, 0, &[35, 0]); // Offset
                    if self.constant_memory {
                        self.m.member_decorate(st, 0, &[NON_WRITABLE]);
                    }
                    let t = (self.m.ty(Type::Pointer(PHYSICAL, st)), self.m.ty(Type::Pointer(PHYSICAL, ty)));
                    self.reads[count as usize - 1] = Some(t);
                    t
                }
            };
            let p = self.m.value(op::CONVERT_U_TO_PTR, block, &[at]);
            let p = self.m.value(op::ACCESS_CHAIN, value, &[p, zero]);
            let loaded = self.m.value(op::LOAD, ty, &[p, ALIGNED, 4]);
            if count == 1 {
                words.push(loaded);
            } else {
                words.extend((0..count).map(|i| self.m.value(op::COMPOSITE_EXTRACT, u, &[loaded, i])));
            }
        }
        words
    }

    // owstamp:skip-v2-begin
    /// `n` dwords from the device address `start`, up to four at once.
    pub(super) fn words_at(&mut self, start: Id, n: u32) -> Vec<Id> {
        let (u, wide) = (self.t.u32, self.t.u64);
        let zero = self.m.const_u32(0);
        let mut words = Vec::with_capacity(n as usize);
        for first in (0..n).step_by(4) {
            let count = (n - first).min(4);
            let at = if first == 0 {
                start
            } else {
                let step = self.m.constant(wide, u64::from(first) * 4);
                self.bin(op::I_ADD, wide, start, step)
            };
            let ty = if count == 1 { u } else { self.m.vec(u, count) };
            let (block, value) = match self.reads[count as usize - 1] {
                Some(t) => t,
                None => {
                    let st = self.m.declare(op::TYPE_STRUCT, &[ty]);
                    self.m.decorate(st, &[2]); // Block
                    self.m.member_decorate(st, 0, &[35, 0]); // Offset
                    if self.constant_memory {
                        self.m.member_decorate(st, 0, &[NON_WRITABLE]);
                    }
                    let t = (self.m.ty(Type::Pointer(PHYSICAL, st)), self.m.ty(Type::Pointer(PHYSICAL, ty)));
                    self.reads[count as usize - 1] = Some(t);
                    t
                }
            };
            let p = self.m.value(op::CONVERT_U_TO_PTR, block, &[at]);
            let p = self.m.value(op::ACCESS_CHAIN, value, &[p, zero]);
            let loaded = self.m.value(op::LOAD, ty, &[p, ALIGNED, 4]);
            if count == 1 {
                words.push(loaded);
            } else {
                words.extend((0..count).map(|i| self.m.value(op::COMPOSITE_EXTRACT, u, &[loaded, i])));
            }
        }
        words
    }
    // owstamp:skip-v2-end
    // owstamp:skip-end
    pub(super) fn load_words_guarded(&mut self, base: Id, offset: Id, n: u32, inside: Id) -> Vec<Id> {
        let u = self.t.u32;
        let zero = self.m.const_u32(0);
        // owstamp:skip-begin
        if super::super::v2_part("reads") {
            // Zeros from the guard page (`direct::bindless`), not a branch.
            let guard = *self.read_guard.get_or_insert_with(|| self.m.id());
            let base = self.m.value(op::SELECT, self.t.u64, &[inside, base, guard]);
            // owstamp:skip-v2-begin
            let offset = if super::super::fast_part("buf") && (offset == zero || self.m.const_u32_val(offset) == Some(0)) {
                zero
            } else {
            // owstamp:skip-v2-end
            let offset = self.m.value(op::SELECT, u, &[inside, offset, zero]);
            // owstamp:skip-v2-begin
                offset
            };
            // owstamp:skip-v2-end
            return self.read_words(base, offset, n);
        }
        // owstamp:skip-end
        if self.native.stage == HwStage::Cs && super::super::lean_compute() {
            let guard = *self.read_guard.get_or_insert_with(|| self.m.id());
            let base = self.m.value(op::SELECT, self.t.u64, &[inside, base, guard]);
            let offset = self.m.value(op::SELECT, u, &[inside, offset, zero]);
            return self.load_words(base, offset, n);
        }
        let header = self.m.cur_label;
        let merge = self.begin_if(inside);
        let loaded = self.load_words(base, offset, n);
        let then_lbl = self.m.cur_label;
        self.end_if(merge);
        loaded
            .into_iter()
            .map(|w| self.m.value(op::PHI, u, &[w, then_lbl, zero, header]))
            .collect()
    }

    /// A root buffer's address plus the constant and computed offset.
    pub(super) fn root_address(&mut self, a: &Address) -> Result<Id, Why> {
        let e = *self.native.layout.get(a.param).ok_or("an address from title memory")?;
        if e.root != RootType::Descriptor {
            return Err("an address from no root buffer");
        }
        let lo = self.user(u32::from(e.user_data))?;
        let hi = self.user(u32::from(e.user_data) + 1)?;
        let base = self.join64(lo, hi);
        let u = self.t.u32;
        let mut off = self.m.const_u32(a.offset);
        for d in [a.dynamic, a.dynamic2].into_iter().flatten() {
            let d = self.u32_of(d)?;
            off = self.bin(op::I_ADD, u, off, d);
        }
        let off = self.m.value(op::U_CONVERT, self.t.u64, &[off]);
        Ok(self.bin(op::I_ADD, self.t.u64, base, off))
    }

    pub(super) fn descriptor(&self, site: Site, role: Role) -> Option<&Source> {
        self.res
            .descriptors
            .iter()
            .find(|d| d.site == site && d.role == role)
            .map(|d| &d.source)
    }

    fn smem(&mut self, inst: &Inst, site: Site) -> Result<(), Why> {
        let Fields::Smem { data, base, offset, soffset, .. } = &inst.fields else { unreachable!() };
        let name = inst.name();
        if !name.contains("_load_") {
            return if name.contains("store") { Err(name) } else { Ok(()) };
        }
        let n = match name.rsplit('_').next() {
            Some("dword") => 1,
            Some("dwordx2") => 2,
            Some("dwordx4") => 4,
            Some("dwordx8") => 8,
            Some("dwordx16") => 16,
            _ => return Err(name),
        };
        let Some(Operand::Scalar { code, .. }) = *data else {
            return Err("a scalar load without a destination");
        };
        let u = self.t.u32;
        // owstamp:skip-begin owstamp:skip-v2-begin
        if super::super::fast_part("v4") {
            let wanted = self.wanted(inst, n, |k| Reg::S(code + k));
            if name.starts_with("s_buffer_") {
                let src = self.descriptor(site, Role::Resource).cloned().ok_or("an untracked buffer")?;
                if let Some(view) = self.view(&src)? {
                    let lane = match soffset {
                        Operand::Scalar { code: NULL, .. } | Operand::Const(128) => self.m.const_u32(0),
                        _ => self.operand(inst, soffset)?,
                    };
                    let words = self.view_words(view, super::buffer::At { lane, own: *offset as u32 }, n, true, wanted);
                    for (k, w) in words.into_iter().enumerate() {
                        if let Some(v) = inst.write(Reg::S(code + k as u8)) {
                            self.vals.insert(v, Val::U32(w));
                        }
                    }
                    return Ok(());
                }
            } else if let Some(a) = self.res.scalar.iter().find(|s| s.0 == site).map(|s| s.1)
                && self.native.layout.get(a.param).map(|e| e.root) == Some(RootType::Descriptor)
                && let Some(view) = self.root_view(a.param)?
            {
                let zero = self.m.const_u32(0);
                let lane = self.offset_of(zero, &Address { offset: 0, ..a })?;
                let words = self.view_words(view, super::buffer::At { lane, own: a.offset }, n, true, wanted);
                for (k, w) in words.into_iter().enumerate() {
                    if let Some(v) = inst.write(Reg::S(code + k as u8)) {
                        self.vals.insert(v, Val::U32(w));
                    }
                }
                return Ok(());
            }
        }
        // owstamp:skip-end owstamp:skip-v2-end
        let words = if name.starts_with("s_buffer_") {
            let src = self.descriptor(site, Role::Resource).cloned().ok_or("an untracked buffer")?;
            // owstamp:skip-begin owstamp:skip-v2-begin
            if super::super::fast_part("buf") {
                let buf = self.buf_with_stride(&src, false)?;
                let mut off = self.m.const_u32(*offset as u32);
                if !matches!(soffset, Operand::Scalar { code: NULL, .. } | Operand::Const(128)) {
                    let s = self.operand(inst, soffset)?;
                    off = self.bin(op::I_ADD, u, off, s);
                }
                let words = self.load_words_checked(buf.base, Some(buf.size), off, n);
                for (k, w) in words.into_iter().enumerate() {
                    if let Some(v) = inst.write(Reg::S(code + k as u8)) {
                        self.vals.insert(v, Val::U32(w));
                    }
                }
                return Ok(());
            }
            // owstamp:skip-end owstamp:skip-v2-end
            let buf = self.buf(&src)?;
            let mut off = self.m.const_u32(*offset as u32);
            if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
                let s = self.operand(inst, soffset)?;
                off = self.bin(op::I_ADD, u, off, s);
            }
            // owstamp:skip-begin owstamp:skip-v2-begin
            if crate::programs::v4() {
                self.wave_words(&buf, off, n)
            } else {
            // owstamp:skip-end owstamp:skip-v2-end
            self.load_words_checked(buf.base, Some(buf.size), off, n)
            // owstamp:skip-begin owstamp:skip-v2-begin
            }
            // owstamp:skip-end owstamp:skip-v2-end
        } else {
            let a = self
                .res
                .scalar
                .iter()
                .find(|s| s.0 == site)
                .map(|s| s.1)
                .ok_or("an untracked scalar load")?;
            match self.native.layout.get(a.param).map(|e| e.root) {
                // Table or ResourceHeap descriptor load: synthesize GFX10 descriptor
                // dwords from the bindless `records` table so `GetDimensions`,
                // buffer sizes, and buffer base addresses work natively.
                Some(RootType::SamplerHeap) => vec![self.m.const_u32(0); n as usize],
                Some(RootType::Table | RootType::ResourceHeap) => {
                    let is_sampler = self.res.descriptors.iter().any(|d| {
                        d.role == Role::Sampler
                            && d.source
                                .leaves()
                                .into_iter()
                                .any(|l| matches!(*l, Source::Loaded { load, .. } if load == site))
                    });
                    if is_sampler {
                        return Err("a sampler's descriptor read as data");
                    }
                    // Determine whether this descriptor load is an image or buffer.
                    let mut used_as_image = false;
                    let mut used_as_buffer = false;
                    for d in &self.res.descriptors {
                        if d.role != Role::Resource {
                            continue;
                        }
                        if d.source
                            .leaves()
                            .into_iter()
                            .any(|l| matches!(*l, Source::Loaded { load, .. } if load == site))
                        {
                            match &self.p.blocks[d.site.0].insts[d.site.1].fields {
                                Fields::Image { .. } => used_as_image = true,
                                Fields::Buffer { .. } | Fields::Smem { .. } => used_as_buffer = true,
                                _ => {}
                            }
                        }
                    }
                    let word_base = (a.offset & 31) / 4;
                    let is_image = used_as_image
                        || (!used_as_buffer && (n == 8 || word_base != 0));
                    let slot = self.table_slot(&a)?;
                    let zero = self.m.const_u32(0);
                    let mut out = Vec::with_capacity(n as usize);
                    if is_image {
                        for k in 0..n {
                            let w = match word_base + k {
                                1 => self.record(slot, 0),
                                2 => self.record(slot, 1),
                                3 => self.record(slot, 2),
                                4 => self.record(slot, 3),
                                _ => zero,
                            };
                            out.push(w);
                        }
                    } else {
                        let lo = self.record(slot, 0);
                        let hi_raw = self.record(slot, 1);
                        let size = self.record(slot, 2);
                        let stride = self.record(slot, 3);
                        let k16 = self.m.const_u32(16);
                        let mask14 = self.m.const_u32(0x3FFF);
                        let mask16 = self.m.const_u32(0xFFFF);
                        let stride_bits = self.bin(op::BITWISE_AND, u, stride, mask14);
                        let stride_hi = self.bin(op::SHIFT_LEFT_LOGICAL, u, stride_bits, k16);
                        let addr_hi16 = self.bin(op::BITWISE_AND, u, hi_raw, mask16);
                        let d1 = self.bin(op::BITWISE_OR, u, addr_hi16, stride_hi);
                        let one = self.m.const_u32(1);
                        let has_stride = self.bin(op::U_GREATER_THAN, self.t.bool, stride, one);
                        let safe_stride = self.m.value(op::SELECT, u, &[has_stride, stride, one]);
                        let elems = self.bin(op::U_DIV, u, size, safe_stride);
                        let d2 = self.m.value(op::SELECT, u, &[has_stride, elems, size]);
                        for k in 0..n {
                            let w = match word_base + k {
                                0 => lo,
                                1 => d1,
                                2 => d2,
                                _ => zero,
                            };
                            out.push(w);
                        }
                    }
                    // owstamp:skip-begin owstamp:skip-v2-begin
                    if crate::programs::enabled() && word_base + n > 8 {
                        out = self.descriptors_side_by_side(&a, site, n)?;
                    }
                    // owstamp:skip-end owstamp:skip-v2-end
                    out
                }
                Some(RootType::Descriptor) => {
                    let base = self.root_address(&Address { dynamic: None, dynamic2: None, offset: 0, ..a })?;
                    let mut off = self.m.const_u32(a.offset);
                    for d in [a.dynamic, a.dynamic2].into_iter().flatten() {
                        let d = self.u32_of(d)?;
                        off = self.bin(op::I_ADD, u, off, d);
                    }
                    self.load_words_checked(base, None, off, n)
                }
                _ if a.param == victory_shader::resource::CODE && !a.has_dynamic() => {
                    let code = &self.native.code;
                    (0..n as usize)
                        .map(|k| {
                            let at = a.offset as usize + 4 * k;
                            let w = code
                                .get(at..at + 4)
                                .map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
                            self.m.const_u32(w)
                        })
                        .collect()
                }
                _ if a.param == victory_shader::resource::CODE => {
                    let mut off = self.m.const_u32(a.offset);
                    for d in [a.dynamic, a.dynamic2].into_iter().flatten() {
                        let d = self.u32_of(d)?;
                        off = self.bin(op::I_ADD, u, off, d);
                    }
                    let mut out = Vec::with_capacity(n as usize);
                    for k in 0..n {
                        let at = if k == 0 {
                            off
                        } else {
                            let kk = self.m.const_u32(4 * k);
                            self.bin(op::I_ADD, u, off, kk)
                        };
                        out.push(self.code_word(at)?);
                    }
                    out
                }
                _ if a.param == victory_shader::resource::MEMORY => {
                    let Operand::Scalar { code: bcode, .. } = *base else {
                        return Err("a scalar load from title memory");
                    };
                    let blo = self.u32_of(inst.read(Reg::S(bcode)).ok_or("a scalar load from title memory")?)?;
                    let bhi_raw = self.u32_of(inst.read(Reg::S(bcode + 1)).ok_or("a scalar load from title memory")?)?;
                    // Mask upper 16 bits in case the address came from a GFX10 buffer descriptor's dword 1.
                    let mask16 = self.m.const_u32(0xFFFF);
                    let bhi = self.bin(op::BITWISE_AND, u, bhi_raw, mask16);
                    let mut addr = self.join64(blo, bhi);
                    if *offset != 0 {
                        let off64 = self.m.constant(self.t.u64, i64::from(*offset) as u64);
                        addr = self.bin(op::I_ADD, self.t.u64, addr, off64);
                    }
                    if !matches!(soffset, Operand::Scalar { code: NULL, .. } | Operand::Const(128)) {
                        let so = self.operand(inst, soffset)?;
                        let so64 = self.m.value(op::U_CONVERT, self.t.u64, &[so]);
                        addr = self.bin(op::I_ADD, self.t.u64, addr, so64);
                    }
                    // owstamp:skip-begin
                    // A title address (not one built from a table's buffer
                    // descriptor) reads through the title page directory.
                    if super::super::title_memory() {
                        let host = inst.read(Reg::S(bcode)).is_some_and(|v| self.host_address_value(v));
                        if super::bvh::tmem_trace() {
                            eprintln!("tmem site {:06x} {} base={}", inst.machine.offset, name, if host { "host" } else { "title" });
                        }
                        if !host {
                            addr = self.title_address(addr, None);
                        }
                    }
                    // owstamp:skip-end
                    self.load_words_raw_address(addr, n)?
                }
                _ => return Err("a scalar load from title memory"),
            }
        };
        for (k, w) in words.into_iter().enumerate() {
            if let Some(v) = inst.write(Reg::S(code + k as u8)) {
                self.vals.insert(v, Val::U32(w));
            }
        }
        Ok(())
    }
}


pub(crate) fn scalar_pack_ops() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_GFX10_SCALAR_PACK_OPS").is_none_or(|v| v != "0"))
}
