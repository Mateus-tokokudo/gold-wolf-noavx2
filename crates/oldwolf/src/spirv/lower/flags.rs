//! Flag mode: control flow the structured graph cannot hold (branches into
//! the middle of another branch's code, as uniform branches of the console
//! compiler leave them).
//!
//! Each region (the function, a loop body) runs its items in topological
//! order under a single `next_block` u32 variable (`if (next_block == b)`).
//! A loop runs while `next_block == header`. Cross-block values and phis reuse
//! a compact pool of function variables via liveness-interval linear scan.

use super::*;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum SlotKey {
    X(Value, u8),
    Phi(Value),
    Mask(Value),
}

struct Interval {
    key: SlotKey,
    is_bool: bool,
    lo: usize,
    hi: usize,
}

fn collect_flag_order(
    forest: &cfg::Forest,
    succ: &[Vec<usize>],
    lp: usize,
    order: &mut Vec<usize>,
    loop_spans: &mut [(usize, usize)],
) {
    let start = order.len();
    for &(b, child) in &forest.region(succ, lp) {
        if child == cfg::NONE {
            order.push(b);
        } else {
            collect_flag_order(forest, succ, child, order, loop_spans);
        }
    }
    if lp != cfg::NONE {
        let end = order.len().saturating_sub(1);
        loop_spans[lp] = (start, end);
    }
}

impl L<'_> {
    pub(super) fn xvar(&mut self, v: Value, kind: u8) -> Id {
        if let Some(&x) = self.xvars.get(&(v, kind)) {
            return x;
        }
        let ty = if kind == 0 { self.t.u32 } else { self.t.bool };
        let x = self.fvar(ty);
        self.xvars.insert((v, kind), x);
        x
    }

    pub(super) fn xload(&mut self, v: Value, kind: u8) -> Id {
        if let Some(&x) = self.xloads.get(&(self.cur, v, kind)) {
            return x;
        }
        let var = self.xvar(v, kind);
        let ty = if kind == 0 { self.t.u32 } else { self.t.bool };
        let x = self.m.value(op::LOAD, ty, &[var]);
        self.xloads.insert((self.cur, v, kind), x);
        x
    }

    fn xstore(&mut self, v: Value) {
        if !self.cross.contains(&v) {
            return;
        }
        match self.get_quiet(v).ok() {
            Some(Val::U32(x)) => {
                let var = self.xvar(v, 0);
                self.m.emit(op::STORE, &[var, x]);
                self.xkind.insert(v, 0);
            }
            Some(Val::Bool(x)) => {
                let var = self.xvar(v, 1);
                self.m.emit(op::STORE, &[var, x]);
                self.xkind.insert(v, 1);
            }
            Some(Val::Missing(why)) => {
                self.xmissing.insert(v, why);
            }
            None => {}
        }
    }

    /// Which values, lane bits and mask joins blocks other than their own
    /// read, along with their read blocks for liveness pooling.
    // owstamp:skip-begin
    pub(super)
    // owstamp:skip-end
    fn cross_blocks(&mut self) -> (HashSet<Value>, HashMap<(Value, u8), Vec<usize>>) {
        let p = self.p;
        let st = self.st;
        let mut scc_defs = HashSet::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                self.def_block.insert(phi.value, b);
                if phi.reg == Reg::Scc {
                    scc_defs.insert(phi.value);
                }
            }
            for inst in &block.insts {
                for &(reg, v) in &inst.writes {
                    self.def_block.insert(v, b);
                    if reg == Reg::Scc {
                        scc_defs.insert(v);
                    }
                }
            }
        }
        let def = self.def_block.clone();
        let mut cross = HashSet::new();
        let mut lane = HashSet::new();
        let mut mask = HashSet::new();
        let mut uses: HashMap<(Value, u8), Vec<usize>> = HashMap::new();
        let mut supports: HashMap<Bool, Vec<Atom>> = HashMap::new();
        let record_cross = |v: Value, at: usize, cross: &mut HashSet<Value>, uses: &mut HashMap<(Value, u8), Vec<usize>>| {
            if def.get(&v).is_some_and(|&d| d != at) {
                cross.insert(v);
                let kind = u8::from(scc_defs.contains(&v));
                uses.entry((v, kind)).or_default().push(at);
            }
        };
        let mut bool_at = |bit: Bool,
                           at: usize,
                           cross: &mut HashSet<Value>,
                           uses: &mut HashMap<(Value, u8), Vec<usize>>| {
            let atoms = supports.entry(bit).or_insert_with(|| st.bools.support(bit));
            for &a in atoms.iter() {
                match a {
                    Atom::Lane(v) if def.get(&v).is_some_and(|&d| d != at) => {
                        lane.insert(v);
                        uses.entry((v, 2)).or_default().push(at);
                    }
                    Atom::Uniform(v) => {
                        record_cross(v, at, cross, uses);
                    }
                    Atom::Phi(v) if def.get(&v).is_some_and(|&d| d != at) => {
                        mask.insert(v);
                        uses.entry((v, 3)).or_default().push(at);
                    }
                    Atom::Opaque(v, h) => {
                        record_cross(v, at, cross, uses);
                        if let Some(hv) = self.high_of.get(&v).copied().or((h != v).then_some(h)) {
                            record_cross(hv, at, cross, uses);
                        }
                    }
                    _ => {}
                }
            }
        };
        for (b, block) in p.blocks.iter().enumerate() {
            if !self.forest.reached.get(b).copied().unwrap_or(false) {
                continue;
            }
            for (i, inst) in block.insts.iter().enumerate() {
                if !self.live.insts[b][i] {
                    continue;
                }
                let n = inst.name();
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
                            bool_at(m, b, &mut cross, &mut uses);
                            continue;
                        }
                    }
                    record_cross(v, b, &mut cross, &mut uses);
                    if let Some(&m) = st.masks.get(&v) {
                        bool_at(m, b, &mut cross, &mut uses);
                    }
                }
                for &(_, w) in &inst.writes {
                    let lo = st.highs.get(&w).copied().unwrap_or(w);
                    if self.mask_as_data.contains(&lo)
                        && let Some(&m) = st.masks.get(&lo)
                    {
                        bool_at(m, b, &mut cross, &mut uses);
                    }
                }
                if let Some(g) = st.guards[b][i] {
                    bool_at(g, b, &mut cross, &mut uses);
                }
            }
            if let LaneExit::Branch { when, .. } = st.exits[b] {
                bool_at(when, b, &mut cross, &mut uses);
            }
            for phi in &block.phis {
                let live_val = self.live.vals.contains(&phi.value);
                let live_mask = self.live.phi_masks.contains(&phi.value);
                if !live_val && !live_mask {
                    continue;
                }
                for (n, &q) in block.preds.iter().enumerate() {
                    if !self.forest.reached.get(q).copied().unwrap_or(false) {
                        continue;
                    }
                    if live_val {
                        let arg = phi.args[n];
                        record_cross(arg, q, &mut cross, &mut uses);
                    }
                    if live_mask
                        && let Some(bits) = st.phi_masks.get(&phi.value)
                    {
                        bool_at(bits[n], q, &mut cross, &mut uses);
                    }
                }
            }
        }
        // Offsets and selector conditions of descriptor sources read where used.
        #[allow(clippy::too_many_arguments)]
        fn mark_source_cross(
            src: &Source,
            at: usize,
            res: &Resources,
            st: &Structured,
            def: &HashMap<Value, usize>,
            scc_defs: &HashSet<Value>,
            cross: &mut HashSet<Value>,
            uses: &mut HashMap<(Value, u8), Vec<usize>>,
            bool_at: &mut impl FnMut(Bool, usize, &mut HashSet<Value>, &mut HashMap<(Value, u8), Vec<usize>>),
        ) {
            let mut add = |v: Value| {
                if def.get(&v).is_some_and(|&x| x != at) {
                    cross.insert(v);
                    uses.entry((v, u8::from(scc_defs.contains(&v)))).or_default().push(at);
                }
            };
            match src {
                Source::Loaded { load, .. } | Source::Fetched { load, .. } => {
                    if let Some((_, a)) = res.scalar.iter().find(|s| s.0 == *load) {
                        for v in [a.dynamic, a.dynamic2].into_iter().flatten() {
                            add(v);
                        }
                    }
                }
                Source::Built { address, .. } => {
                    for v in [address.dynamic, address.dynamic2].into_iter().flatten() {
                        add(v);
                    }
                }
                Source::Select { scc, args } => {
                    add(*scc);
                    for a in args {
                        mark_source_cross(a, at, res, st, def, scc_defs, cross, uses, bool_at);
                    }
                }
                Source::Lanes { mask, args } => {
                    if let Some(&m) = st.masks.get(mask) {
                        bool_at(m, at, cross, uses);
                    } else {
                        add(*mask);
                    }
                    for a in args {
                        mark_source_cross(a, at, res, st, def, scc_defs, cross, uses, bool_at);
                    }
                }
                Source::Phi { block, args } => {
                    for a in args {
                        mark_source_cross(a, *block, res, st, def, scc_defs, cross, uses, bool_at);
                        mark_source_cross(a, at, res, st, def, scc_defs, cross, uses, bool_at);
                    }
                }
                Source::LanePhi { block, args } => {
                    for a in args.iter().flatten() {
                        mark_source_cross(a, *block, res, st, def, scc_defs, cross, uses, bool_at);
                        mark_source_cross(a, at, res, st, def, scc_defs, cross, uses, bool_at);
                    }
                }
                Source::Constant(_) => {}
            }
        }
        for d in &self.res.descriptors {
            mark_source_cross(&d.source, d.site.0, self.res, st, &def, &scc_defs, &mut cross, &mut uses, &mut bool_at);
            let mut stack = vec![&d.source];
            while let Some(s) = stack.pop() {
                match s {
                    Source::Phi { block, args } => {
                        for (n, a) in args.iter().enumerate() {
                            if let Some(&q) = p.blocks[*block].preds.get(n) {
                                mark_source_cross(a, q, self.res, st, &def, &scc_defs, &mut cross, &mut uses, &mut bool_at);
                            }
                            stack.push(a);
                        }
                    }
                    Source::LanePhi { block, args } => {
                        for (n, a) in args.iter().enumerate() {
                            if let (Some(a), Some(&q)) = (a, p.blocks[*block].preds.get(n)) {
                                mark_source_cross(a, q, self.res, st, &def, &scc_defs, &mut cross, &mut uses, &mut bool_at);
                            }
                            if let Some(a) = a {
                                stack.push(a);
                            }
                        }
                    }
                    Source::Select { args, .. } | Source::Lanes { args, .. } => {
                        stack.extend(args.iter());
                    }
                    _ => {}
                }
            }
        }
        // owstamp:skip-begin
        // The address tracer folds s_getpc + add + offset into a table
        // lookup. The offset's SSA value can be used long after the add,
        // even though the load instruction reads only the resulting pair.
        // Give the offset the same lifetime as the folded use. Descriptor
        // reads have their own use sites above.
        if self.native.stage == HwStage::Cs && victory_shader::resource::reflected_compute_enabled() {
            for &((block, _), ref address) in &self.res.scalar {
                for value in [address.dynamic, address.dynamic2].into_iter().flatten() {
                    record_cross(value, block, &mut cross, &mut uses);
                }
            }
        }
        // owstamp:skip-end
        self.cross = cross;
        self.cross_lane = lane;
        self.cross_mask = mask;
        (scc_defs, uses)
    }

    // owstamp:skip-begin
    pub(super)
    // owstamp:skip-end
    fn assign_pooled_slots(
        &mut self,
        pos: &[usize],
        loop_spans: &[(usize, usize)],
        x_uses: Option<&HashMap<(Value, u8), Vec<usize>>>,
    ) {
        let mut intervals: Vec<Interval> = Vec::new();
        let make_interval = |key: SlotKey, is_bool: bool, writes: &[usize], reads: &[usize], force_loop_header: Option<usize>| -> Option<Interval> {
            let mut lo = usize::MAX;
            let mut hi = 0usize;
            for &b in writes.iter().chain(reads.iter()) {
                let pb = pos.get(b).copied().unwrap_or(cfg::NONE);
                if pb != cfg::NONE {
                    lo = lo.min(pb);
                    hi = hi.max(pb);
                }
            }
            if lo == usize::MAX {
                return None;
            }
            // Identify loops with a back-edge / loop-carried write->read pair.
            let mut carried = vec![false; loop_spans.len()];
            for (li, &(l_lo, l_hi)) in loop_spans.iter().enumerate() {
                if l_lo > l_hi {
                    continue;
                }
                if force_loop_header.is_some_and(|h| self.forest.loops[li].0 == h) {
                    carried[li] = true;
                    continue;
                }
                'check: for &w in writes {
                    let pw = pos.get(w).copied().unwrap_or(cfg::NONE);
                    if pw == cfg::NONE || pw < l_lo || pw > l_hi {
                        continue;
                    }
                    for &r in reads {
                        let pr = pos.get(r).copied().unwrap_or(cfg::NONE);
                        if pr != cfg::NONE && pr >= l_lo && pr <= l_hi && pw >= pr {
                            carried[li] = true;
                            break 'check;
                        }
                    }
                }
            }
            // Expand interval to cover any loop crossed or carried across.
            loop {
                let mut changed = false;
                for (li, &(l_lo, l_hi)) in loop_spans.iter().enumerate() {
                    if l_lo > l_hi {
                        continue;
                    }
                    let crosses = (lo < l_lo && hi >= l_lo) || (lo <= l_hi && hi > l_hi);
                    if crosses || carried[li] {
                        let new_lo = lo.min(l_lo);
                        let new_hi = hi.max(l_hi);
                        if new_lo != lo || new_hi != hi {
                            lo = new_lo;
                            hi = new_hi;
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
            Some(Interval { key, is_bool, lo, hi })
        };

        // Phis and phi lane masks for all reached blocks.
        for (b, block) in self.p.blocks.iter().enumerate() {
            if !self.forest.reached.get(b).copied().unwrap_or(false) {
                continue;
            }
            let preds: Vec<usize> = block
                .preds
                .iter()
                .copied()
                .filter(|&q| self.forest.reached.get(q).copied().unwrap_or(false))
                .collect();
            for phi in &block.phis {
                if self.live.phi_masks.contains(&phi.value)
                    && self.st.phi_masks.contains_key(&phi.value)
                    && let Some(iv) = make_interval(SlotKey::Mask(phi.value), true, &preds, &[b], Some(b))
                {
                    intervals.push(iv);
                }
                if !self.live.vals.contains(&phi.value) {
                    continue;
                }
                let exec_needed = matches!(phi.reg, Reg::S(c) if c == EXEC || c == EXEC + 1)
                    && self
                        .mask_as_data
                        .contains(&self.st.highs.get(&phi.value).copied().unwrap_or(phi.value));
                if matches!(phi.reg, Reg::S(c) if c == EXEC || c == EXEC + 1) && !exec_needed {
                    continue;
                }
                if let Some(iv) = make_interval(SlotKey::Phi(phi.value), phi.reg == Reg::Scc, &preds, &[b], Some(b)) {
                    intervals.push(iv);
                }
            }
        }

        // Cross-block SSA variables in flag mode.
        if let Some(x_uses) = x_uses {
            for (&(v, kind), readers) in x_uses {
                if let Some(&d) = self.def_block.get(&v)
                    && let Some(iv) = make_interval(SlotKey::X(v, kind), kind != 0, &[d], readers, None)
                {
                    intervals.push(iv);
                }
            }
        }

        intervals.sort_unstable_by_key(|iv| (iv.is_bool, iv.lo, iv.hi));
        // owstamp:skip-begin
        // Equal spans came in a hash map's order. Fix it: the driver's cache
        // knows a program by its words.
        intervals.sort_unstable_by_key(|iv| {
            let key = match iv.key {
                SlotKey::Phi(v) => (0, v, 0),
                SlotKey::Mask(v) => (1, v, 0),
                SlotKey::X(v, kind) => (2, v, kind),
            };
            (iv.is_bool, iv.lo, iv.hi, key)
        });
        // owstamp:skip-end
        let mut u32_pool: Vec<(usize, Id)> = Vec::new();
        let mut bool_pool: Vec<(usize, Id)> = Vec::new();
        for iv in intervals {
            let (pool, ty) = if iv.is_bool {
                (&mut bool_pool, self.t.bool)
            } else {
                (&mut u32_pool, self.t.u32)
            };
            // owstamp:skip-begin owstamp:skip-v2-begin
            if super::super::fast_part("unpool") {
                let var = self.fvar(ty);
                match iv.key {
                    SlotKey::X(v, kind) => {
                        self.xvars.insert((v, kind), var);
                    }
                    SlotKey::Phi(v) => {
                        self.phi_vars.insert(v, (var, iv.is_bool));
                    }
                    SlotKey::Mask(v) => {
                        self.mask_vars.insert(v, var);
                    }
                }
                continue;
            }
            // owstamp:skip-end owstamp:skip-v2-end
            let var = if let Some((end, id)) = pool.iter_mut().find(|(end, _)| *end < iv.lo) {
                *end = iv.hi;
                *id
            } else {
                let id = self.fvar(ty);
                pool.push((iv.hi, id));
                id
            };
            match iv.key {
                SlotKey::X(v, kind) => {
                    self.xvars.insert((v, kind), var);
                }
                SlotKey::Phi(v) => {
                    self.phi_vars.insert(v, (var, iv.is_bool));
                }
                SlotKey::Mask(v) => {
                    self.mask_vars.insert(v, var);
                }
            }
        }
    }

    /// Pool phi and mask variables in structured mode so shaders with thousands
    /// of phis emit only a handful of function-scope `OpVariable` allocas.
    pub(super) fn allocate_structured_slots(&mut self) {
        let mut pos = vec![cfg::NONE; self.p.blocks.len()];
        for (idx, &x) in self.g.order.iter().enumerate() {
            if let Kind::Block(b) = self.g.nodes[x].kind {
                pos[b] = idx;
            }
        }
        let mut loop_spans = vec![(usize::MAX, 0usize); self.forest.loops.len()];
        for (li, members) in self.forest.members.iter().enumerate() {
            for &b in members {
                let pb = pos[b];
                if pb != cfg::NONE {
                    loop_spans[li].0 = loop_spans[li].0.min(pb);
                    loop_spans[li].1 = loop_spans[li].1.max(pb);
                }
            }
        }
        self.assign_pooled_slots(&pos, &loop_spans, None);
    }

    pub(super) fn run_flags(&mut self) -> Result<(), String> {
        // owstamp:skip-begin
        if self.layout.is_some() {
            return self.run_layers();
        }
        // owstamp:skip-end
        let (_scc_defs, x_uses) = self.cross_blocks();
        let mut order = Vec::with_capacity(self.p.blocks.len());
        let mut loop_spans = vec![(usize::MAX, 0usize); self.forest.loops.len()];
        collect_flag_order(&self.forest, &self.succ, cfg::NONE, &mut order, &mut loop_spans);
        let mut pos = vec![cfg::NONE; self.p.blocks.len()];
        for (idx, &b) in order.iter().enumerate() {
            pos[b] = idx;
        }
        self.assign_pooled_slots(&pos, &loop_spans, Some(&x_uses));

        // One u32 variable tracks the next block to execute (entry block = 0).
        self.next_block = self.fvar(self.t.u32);
        let zero = self.m.const_u32(0);
        self.m.emit(op::STORE, &[self.next_block, zero]);
        let start = self.m.id();
        self.m.emit(op::BRANCH, &[start]);
        self.m.label(start);
        let open = self.region(cfg::NONE).map_err(|why| format!("{why} (block {})", self.cur))?;
        if open {
            self.m.emit(op::RETURN, &[]);
        }
        Ok(())
    }

    /// Emits a region; whether its last block is still open (not returned).
    fn region(&mut self, lp: usize) -> Result<bool, Why> {
        let items = self.forest.region(&self.succ, lp);
        let mut open = true;
        let lean = self.native.stage == HwStage::Cs && super::super::lean_compute();
        let prune = self.native.stage == HwStage::Cs && super::super::prune_compute_cfg();
        let mut k = 0;
        while let Some(&(b, child)) = items.get(k) {
            self.flag_fallthrough.clear();
            if !open {
                // Code after a return: an unreachable block of its own.
                let l = self.m.id();
                self.m.label(l);
                open = true;
            }
            let guarded = k > 0;
            let merge = if guarded {
                let cur = self.m.value(op::LOAD, self.t.u32, &[self.next_block]);
                let target = self.m.const_u32(b as u32);
                let c = self.bin(op::I_EQUAL, self.t.bool, cur, target);
                Some(self.begin_if(c))
            } else {
                None
            };
            let still = if child == cfg::NONE {
                loop {
                    if lean && self.inline_diamond(&items[k..])? {
                        k += 2;
                        continue;
                    }
                    let current = items[k].0;
                    let inline_next = lean
                        && items.get(k + 1).is_some_and(|&(next, next_child)| {
                            next_child == cfg::NONE
                                && self.succ[current].as_slice() == [next]
                                && if prune {
                                    self.p.blocks[next].preds.iter().all(|&pred| {
                                        pred == current || !self.forest.reached[pred] || !self.succ[pred].contains(&next)
                                    })
                                } else {
                                    self.p.blocks[next].preds.as_slice() == [current]
                                }
                        });
                    let still = self.block(current, inline_next)?;
                    if !inline_next {
                        break still;
                    }
                    if prune {
                        self.flag_fallthrough.insert(current);
                    }
                    k += 1;
                }
            } else {
                self.lp(child)?
            };
            k += 1;
            match (merge, still) {
                (Some(m), true) => self.end_if(m),
                (Some(m), false) => self.m.label(m),
                (None, s) => open = s,
            }
        }
        Ok(open)
    }

    /// A branch that optionally runs one block before reconverging. The
    /// middle block has no other entrance and the join belongs to this
    /// branch, so neither needs an independent next-block test.
    fn inline_diamond(&mut self, items: &[(usize, usize)]) -> Result<bool, Why> {
        let &[(branch, cfg::NONE), (body, cfg::NONE), (join, cfg::NONE), ..] = items else {
            return Ok(false);
        };
        let LaneExit::Branch { when, taken, not_taken } = self.st.exits[branch] else {
            return Ok(false);
        };
        if !((taken == body && not_taken == join) || (taken == join && not_taken == body))
            || self.succ[body].as_slice() != [join]
            || self.p.blocks[body].preds.as_slice() != [branch]
            || !matches!(self.p.blocks[join].preds.as_slice(), [a, b] if (*a, *b) == (branch, body) || (*a, *b) == (body, branch))
        {
            return Ok(false);
        }
        self.block_body(branch)?;
        let mut condition = self.boolean(when)?;
        if not_taken == body {
            condition = self.m.value(op::LOGICAL_NOT, self.t.bool, &[condition]);
        }
        let merge = self.begin_if(condition);
        self.block_body(body)?;
        self.end_if(merge);
        Ok(true)
    }

    /// Whether single-block loop `l` is a proven waterfall loop whose back-edge
    /// condition evaluates statically to false once its waterfall compares are
    /// folded to true. Skipping `OpLoopMerge` avoids a dead loop construct in
    /// SPIR-V (which otherwise slows driver compilation and keeps WQM live).
    fn is_flattened_waterfall_loop(&self, l: usize) -> bool {
        if !self.waterfall_flatten || self.forest.members[l].len() != 1 {
            return false;
        }
        let h = self.forest.loops[l].0;
        let LaneExit::Branch { when, taken, not_taken } = self.st.exits[h] else {
            return false;
        };
        let back_is_taken = if taken == h && not_taken != h {
            true
        } else if not_taken == h && taken != h {
            false
        } else {
            return false;
        };
        let mut wf_lane_vals = Vec::new();
        for &(wb, wi) in &self.res.waterfall.compares {
            if wb == h {
                for &(_, w) in &self.p.blocks[wb].insts[wi].writes {
                    wf_lane_vals.push(w);
                }
            }
        }
        if wf_lane_vals.is_empty() {
            return false;
        }
        fn eval(st: &Structured, b: Bool, trues: &[Value]) -> Option<bool> {
            if b == Bool::TRUE {
                return Some(true);
            }
            if b == Bool::FALSE {
                return Some(false);
            }
            let (atom, lo, hi) = st.bools.node(b)?;
            if let Atom::Lane(v) = atom
                && trues.contains(&v)
            {
                return eval(st, hi, trues);
            }
            let l = eval(st, lo, trues)?;
            let r = eval(st, hi, trues)?;
            (l == r).then_some(l)
        }
        eval(self.st, when, &wf_lane_vals) == Some(!back_is_taken)
    }

    fn lp(&mut self, l: usize) -> Result<bool, Why> {
        let h = self.forest.loops[l].0;
        if self.is_flattened_waterfall_loop(l) {
            return self.block(h, false);
        }
        let (header, body, cont, merge) = (self.m.id(), self.m.id(), self.m.id(), self.m.id());
        self.m.emit(op::BRANCH, &[header]);
        self.m.label(header);
        self.m.emit(op::LOOP_MERGE, &[merge, cont, 0]);
        self.m.emit(op::BRANCH, &[body]);
        self.m.label(body);
        self.guard_loop_iteration();
        self.guard_waterfall_loop(h, inst::WaterfallLeave::Flags(cont));
        let open = self.region(l)?;
        if open {
            self.m.emit(op::BRANCH, &[cont]);
        }
        self.m.label(cont);
        let cur = self.m.value(op::LOAD, self.t.u32, &[self.next_block]);
        let target = self.m.const_u32(h as u32);
        let again = self.bin(op::I_EQUAL, self.t.bool, cur, target);
        self.m.emit(op::BRANCH_CONDITIONAL, &[again, header, merge]);
        self.m.label(merge);
        Ok(true)
    }

    // owstamp:skip-begin
    pub(super)
    // owstamp:skip-end
    fn block_body(&mut self, b: usize) -> Result<(), Why> {
        self.cur = b;
        // owstamp:skip-begin owstamp:skip-v2-begin
        self.cur_top_label = self.m.cur_label;
        self.top_merges.clear();
        // owstamp:skip-end owstamp:skip-v2-end
        self.node = b;
        self.enter(b)?;
        let phis: Vec<Value> = self.p.blocks[b].phis.iter().map(|p| p.value).collect();
        for v in phis {
            self.xstore(v);
            if self.cross_mask.contains(&v)
                && let Some(&x) = self.mask_loads.get(&v)
            {
                let var = self.xvar(v, 3);
                self.m.emit(op::STORE, &[var, x]);
            }
        }
        for i in 0..self.p.blocks[b].insts.len() {
            if !self.live.insts[b][i] {
                continue;
            }
            // owstamp:skip-begin
            if !self.wave_step(b, i)? {
            // owstamp:skip-end
            self.inst(b, i)?;
            // owstamp:skip-begin
            }
            // owstamp:skip-end
            let writes: Vec<Value> = self.p.blocks[b].insts[i].writes.iter().map(|w| w.1).collect();
            for v in writes {
                self.xstore(v);
                if self.cross_lane.contains(&v)
                    && let Some(&x) = self.lane_bits.get(&v)
                {
                    let var = self.xvar(v, 2);
                    self.m.emit(op::STORE, &[var, x]);
                }
            }
        }
        // owstamp:skip-begin owstamp:skip-v2-begin
        self.mark_pending();
        // owstamp:skip-end owstamp:skip-v2-end
        self.store_joins(b);
        Ok(())
    }

    /// One block under `next_block == b`: whether it is still open (no return).
    fn block(&mut self, b: usize, inline_next: bool) -> Result<bool, Why> {
        self.block_body(b)?;
        match self.st.exits[b] {
            LaneExit::Jump(_) if inline_next => Ok(true),
            LaneExit::Jump(t) => {
                let target = self.m.const_u32(t as u32);
                self.m.emit(op::STORE, &[self.next_block, target]);
                Ok(true)
            }
            LaneExit::Branch { when, taken, not_taken } => {
                let target = if taken == not_taken {
                    self.m.const_u32(taken as u32)
                } else {
                    let c = self.boolean(when)?;
                    if c == self.m.const_bool(true) {
                        self.m.const_u32(taken as u32)
                    } else if c == self.m.const_bool(false) {
                        self.m.const_u32(not_taken as u32)
                    } else {
                        let kt = self.m.const_u32(taken as u32);
                        let kf = self.m.const_u32(not_taken as u32);
                        self.m.value(op::SELECT, self.t.u32, &[c, kt, kf])
                    }
                };
                self.m.emit(op::STORE, &[self.next_block, target]);
                Ok(true)
            }
            LaneExit::End => {
                self.m.emit(op::RETURN, &[]);
                Ok(false)
            }
            LaneExit::Indirect => Err("an indirect jump"),
        }
    }
}
