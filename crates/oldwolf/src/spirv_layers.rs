//! Structured control flow from the dominator tree (`OLDWOLF_SPIRV_V2`).
//!
//! `cfg::structure` holds only graphs whose branches nest; one branch into
//! the middle of another's code sent the whole program to flag mode
//! (`lower::flags`), where every block sits under a test of a state variable
//! and the host compiler has to keep every register alive around every loop.
//! Here any reducible graph is laid out in place: a block's own branches
//! first, then the joins it immediately dominates in topological order. A
//! join that more than one way can miss gets one test of a selector
//! ([`Kind::Test`]); the rest of the program has none.
//!
//! Lives outside `spirv/` so the compiler stamp of the programs that do not
//! use it stays the same.

use super::cfg::{Forest, Graph, Kind, Merge, NONE, Node};

/// The laid out graph, with what lowering needs beside it.
pub struct Layout {
    pub graph: Graph,
    /// Loop merge node -> selector a turn counter leaves with.
    pub leave: Vec<(usize, u32)>,
    /// Per node: preorder interval in the graph's dominator tree.
    span: Vec<(u32, u32)>,
}

impl Layout {
    /// Whether original block `a` is on every way to original block `b`.
    pub fn dominates(&self, a: usize, b: usize) -> bool {
        let (Some(&x), Some(&y)) = (self.graph.of_block.get(a), self.graph.of_block.get(b)) else {
            return false;
        };
        if x == NONE || y == NONE {
            return false;
        }
        let (x, y) = (self.span[x], self.span[y]);
        x.0 <= y.0 && y.1 <= x.1
    }
}

/// Edges that still need their target: all of them go to the same next join.
/// `marks` are the branches behind them, each with the block it wants.
#[derive(Default)]
struct Open {
    edges: Vec<(usize, usize)>,
    marks: Vec<(usize, usize, usize)>,
}

impl Open {
    fn only(&self, t: usize) -> bool {
        self.marks.iter().all(|m| m.2 == t)
    }

    fn add(&mut self, mut o: Open) {
        self.edges.append(&mut o.edges);
        self.marks.append(&mut o.marks);
    }
}

/// One region (the function or a loop body) with its inner loops as items.
struct Region {
    /// (entry block, loop or `NONE`), topological.
    items: Vec<(usize, usize)>,
    /// Item of each block that starts one.
    index: std::collections::HashMap<usize, usize>,
    /// Joins each item immediately dominates, topological; for a loop item
    /// every item it immediately dominates.
    joins: Vec<Vec<usize>>,
    /// Items entered by one edge from a block: laid out at that edge.
    inline: Vec<bool>,
}

struct Builder<'a> {
    succ: &'a [Vec<usize>],
    forest: &'a Forest,
    nodes: Vec<Node>,
    order: Vec<usize>,
    of_block: Vec<usize>,
    stores: Vec<(usize, usize, u32)>,
    leave: Vec<(usize, u32)>,
    /// Per loop: (continue node, merge node), once its header is placed.
    ends: Vec<(usize, usize)>,
    /// Per loop: the branches that leave it.
    breaks: Vec<Vec<(usize, usize, usize)>>,
}

/// Where a branch goes that no join takes.
enum Way {
    Continue(usize),
    Break(usize),
}

/// `guarded(header)`: the loop may also leave from its header (turn counter).
pub fn layout(
    succ: &[Vec<usize>],
    forest: &Forest,
    guarded: &dyn Fn(usize) -> bool,
) -> Result<Layout, &'static str> {
    let mut b = Builder {
        succ,
        forest,
        nodes: Vec::new(),
        order: Vec::new(),
        of_block: vec![NONE; succ.len()],
        stores: Vec::new(),
        leave: Vec::new(),
        ends: vec![(NONE, NONE); forest.loops.len()],
        breaks: vec![Vec::new(); forest.loops.len()],
    };
    let entry = b.region(NONE)?;
    if b.order.len() != b.nodes.len() {
        return Err("a layout node without a place");
    }
    // A branch passes several tests with one selector.
    b.stores.sort_unstable();
    b.stores.dedup();
    let graph = Graph {
        nodes: b.nodes,
        order: b.order,
        entry,
        of_block: b.of_block,
        exit_ids: b.stores,
    };
    let span = spans(&graph, guarded);
    let l = Layout { graph, leave: b.leave, span };
    l.check(succ, forest)?;
    Ok(l)
}

impl Builder<'_> {
    fn node(&mut self, kind: Kind, succ: usize) -> usize {
        let n = self.nodes.len();
        self.nodes.push(Node { kind, succ: vec![NONE; succ], merge: Merge::None });
        self.order.push(n);
        n
    }

    fn connect(&mut self, edges: &[(usize, usize)], to: usize) {
        for &(n, k) in edges {
            self.nodes[n].succ[k] = to;
        }
    }

    /// The branch a block's edge to `t` takes out of region `lp`, if it does.
    fn way(&self, lp: usize, t: usize) -> Option<Way> {
        if lp == NONE {
            return None;
        }
        if self.forest.loops[lp].0 == t {
            return Some(Way::Continue(lp));
        }
        (!self.forest.loops[lp].1[t]).then_some(Way::Break(lp))
    }

    /// Ends `edges` in the continue or merge of the region's loop.
    fn leave_region(&mut self, way: &Way, edges: &[(usize, usize)], marks: Vec<(usize, usize, usize)>) {
        match *way {
            Way::Continue(l) => {
                let to = self.ends[l].0;
                self.connect(edges, to);
            }
            Way::Break(l) => {
                let to = self.ends[l].1;
                self.connect(edges, to);
                self.breaks[l].extend(marks);
            }
        }
    }

    fn store(&mut self, marks: &[(usize, usize, usize)]) {
        self.stores.extend(marks.iter().map(|&(n, k, t)| (n, k, t as u32)));
    }

    /// Lays out region `lp`; its first node.
    fn region(&mut self, lp: usize) -> Result<usize, &'static str> {
        let r = self.items(lp);
        if r.items.is_empty() {
            return Err("an empty region");
        }
        let (start, open) = self.tree(&r, lp, 0)?;
        if !open.edges.is_empty() || !open.marks.is_empty() {
            return Err("a branch without its join");
        }
        Ok(start)
    }

    fn items(&self, lp: usize) -> Region {
        let f = self.forest;
        let items = f.region(self.succ, lp);
        let index: std::collections::HashMap<usize, usize> =
            items.iter().enumerate().map(|(i, it)| (it.0, i)).collect();
        let n = items.len();
        // Edges between items, in topological order; an inner loop's exits
        // may name blocks further out, which are no items here.
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut edges = vec![0usize; n];
        for (i, &(b, l)) in items.iter().enumerate() {
            let own = [b];
            let blocks: &[usize] = if l == NONE { &own } else { &f.members[l] };
            for &q in blocks {
                let s = &self.succ[q];
                for (k, &t) in s.iter().enumerate() {
                    if k > 0 && s[0] == t {
                        continue;
                    }
                    if let Some(&j) = index.get(&t)
                        && j != i
                        && j != 0
                        && (l == NONE || !f.loops[l].1[t])
                    {
                        edges[j] += 1;
                        if preds[j].last() != Some(&i) {
                            preds[j].push(i);
                        }
                    }
                }
            }
        }
        let mut idom = vec![0usize; n];
        for j in 1..n {
            let mut d = preds[j].first().copied().unwrap_or(0);
            for &p in preds[j].iter().skip(1) {
                let mut p = p;
                while p != d {
                    if p > d {
                        p = idom[p];
                    } else {
                        d = idom[d];
                    }
                }
            }
            idom[j] = d;
        }
        let inline: Vec<bool> =
            (0..n).map(|j| j != 0 && edges[j] == 1 && items[preds[j][0]].1 == NONE).collect();
        let mut joins = vec![Vec::new(); n];
        for j in 1..n {
            if !inline[j] {
                joins[idom[j]].push(j);
            }
        }
        Region { items, index, joins, inline }
    }

    /// Lays out item `first` and all it dominates: its first node, and the
    /// branches that go on to joins outside. Follows a chain of single
    /// continuations in place, so depth is nesting, not length.
    fn tree(&mut self, r: &Region, lp: usize, first: usize) -> Result<(usize, Open), &'static str> {
        let mut start = NONE;
        let mut link: Vec<(usize, usize)> = Vec::new();
        let mut merges_here: Option<usize> = None;
        let mut at = first;
        loop {
            let (b, l) = r.items[at];
            let (entry, mut open, mut header) =
                if l == NONE { self.block(r, lp, b)? } else { (self.lp(l)?, Open::default(), None) };
            if start == NONE {
                start = entry;
            }
            self.connect(&link, entry);
            link.clear();
            if let Some(h) = merges_here.take() {
                self.merge(h, entry);
            }
            if l != NONE {
                open = self.exits(lp, l);
            } else if let &[t] = self.succ_of(b).as_slice()
                && let Some(&j) = r.index.get(&t)
                && r.inline[j]
                && self.way(lp, t).is_none()
            {
                // A jump to a block nothing else reaches.
                link = std::mem::take(&mut open.edges);
                at = j;
                continue;
            }
            let joins = &r.joins[at];
            let mut next = None;
            for (n, &j) in joins.iter().enumerate() {
                let t = r.items[j].0;
                let is_loop = r.items[j].1 != NONE;
                if open.only(t) {
                    let mut edges = std::mem::take(&mut open.edges);
                    open.marks.clear();
                    // A loop header is no selection's merge: some compilers
                    // take the two constructs for one.
                    if is_loop && let Some(h) = header.take() {
                        let f = self.node(Kind::Forward, 1);
                        self.connect(&edges, f);
                        self.merge(h, f);
                        edges = vec![(f, 0)];
                    }
                    if n + 1 == joins.len() {
                        next = Some((j, edges));
                        break;
                    }
                    let (s, o) = self.tree(r, lp, j)?;
                    self.connect(&edges, s);
                    if let Some(h) = header.take() {
                        self.merge(h, s);
                    }
                    open = o;
                } else {
                    let x = self.node(Kind::Test(t as u32), 2);
                    let edges = std::mem::take(&mut open.edges);
                    self.connect(&edges, x);
                    if let Some(h) = header.take() {
                        self.merge(h, x);
                    }
                    let marks = std::mem::take(&mut open.marks);
                    self.store(&marks);
                    let (s, o) = self.tree(r, lp, j)?;
                    self.nodes[x].succ[0] = s;
                    open.edges.push((x, 1));
                    open.marks = marks.into_iter().filter(|m| m.2 != t).collect();
                    open.add(o);
                    header = Some(x);
                }
            }
            if let Some((j, edges)) = next {
                link = edges;
                merges_here = header;
                at = j;
                continue;
            }
            if let Some(h) = header {
                if open.edges.is_empty() {
                    let u = self.node(Kind::Unreachable, 0);
                    self.merge(h, u);
                } else {
                    let f = self.node(Kind::Forward, 1);
                    self.connect(&open.edges, f);
                    self.merge(h, f);
                    open.edges = vec![(f, 0)];
                }
            }
            return Ok((start, open));
        }
    }

    fn merge(&mut self, header: usize, at: usize) {
        self.nodes[header].merge = Merge::Selection(at);
    }

    fn succ_of(&self, b: usize) -> Vec<usize> {
        let mut s = self.succ[b].clone();
        if s.len() == 2 && s[0] == s[1] {
            s.pop();
        }
        s
    }

    /// A block and the arms only it enters: (node, open branches, the node
    /// if it needs a merge).
    fn block(&mut self, r: &Region, lp: usize, b: usize) -> Result<(usize, Open, Option<usize>), &'static str> {
        let s = self.succ_of(b);
        let n = self.node(Kind::Block(b), s.len());
        self.of_block[b] = n;
        let mut open = Open::default();
        let mut leaves = false;
        for (k, &t) in s.iter().enumerate() {
            if let Some(way) = self.way(lp, t) {
                leaves = true;
                self.leave_region(&way, &[(n, k)], vec![(n, k, t)]);
                continue;
            }
            let Some(&j) = r.index.get(&t) else { return Err("a branch into a loop's body") };
            if r.inline[j] && s.len() == 2 {
                let (start, o) = self.tree(r, lp, j)?;
                self.nodes[n].succ[k] = start;
                open.add(o);
            } else {
                open.edges.push((n, k));
                open.marks.push((n, k, t));
            }
        }
        Ok((n, open, (s.len() == 2 && !leaves).then_some(n)))
    }

    /// Loop `l`, up to its merge node.
    fn lp(&mut self, l: usize) -> Result<usize, &'static str> {
        let h = self.forest.loops[l].0;
        let head = self.node(Kind::LoopHeader(h), 1);
        // Their place comes after the body.
        let cont = self.nodes.len();
        self.nodes.push(Node { kind: Kind::Continue(h), succ: vec![head], merge: Merge::None });
        let merge = self.nodes.len();
        self.nodes.push(Node { kind: Kind::Forward, succ: vec![NONE], merge: Merge::None });
        self.ends[l] = (cont, merge);
        self.nodes[head].merge = Merge::Loop { merge, cont };
        let body = self.region(l)?;
        self.nodes[head].succ[0] = body;
        self.order.extend([cont, merge]);
        Ok(head)
    }

    /// The ways on from the merge of inner loop `l`, those that also leave
    /// region `lp` already taken.
    fn exits(&mut self, lp: usize, l: usize) -> Open {
        let merge = self.ends[l].1;
        let marks = std::mem::take(&mut self.breaks[l]);
        if marks.is_empty() {
            self.nodes[merge].kind = Kind::Unreachable;
            self.nodes[merge].succ.clear();
            return Open::default();
        }
        self.leave.push((merge, marks[0].2 as u32));
        let mut open = Open { edges: vec![(merge, 0)], marks };
        let mut out: Vec<usize> = Vec::new();
        for m in &open.marks {
            if self.way(lp, m.2).is_some() && !out.contains(&m.2) {
                out.push(m.2);
            }
        }
        for t in out {
            let Some(way) = self.way(lp, t) else { continue };
            if open.only(t) {
                let edges = std::mem::take(&mut open.edges);
                let marks = std::mem::take(&mut open.marks);
                self.leave_region(&way, &edges, marks);
            } else {
                let x = self.node(Kind::Test(t as u32), 2);
                let edges = std::mem::take(&mut open.edges);
                self.connect(&edges, x);
                let marks = std::mem::take(&mut open.marks);
                self.store(&marks);
                self.leave_region(&way, &[(x, 0)], vec![(x, 0, t)]);
                open.edges.push((x, 1));
                open.marks = marks.into_iter().filter(|m| m.2 != t).collect();
            }
        }
        open
    }
}

/// Dominator tree intervals, counting the turn counters' ways out.
fn spans(g: &Graph, guarded: &dyn Fn(usize) -> bool) -> Vec<(u32, u32)> {
    let n = g.nodes.len();
    let mut at = vec![NONE; n];
    for (i, &x) in g.order.iter().enumerate() {
        at[x] = i;
    }
    // Emission order is topological but for back edges.
    let mut preds = vec![Vec::new(); n];
    for &x in &g.order {
        for &s in &g.nodes[x].succ {
            if at[s] > at[x] {
                preds[s].push(x);
            }
        }
        if let (Kind::LoopHeader(h), Merge::Loop { merge, .. }) = (g.nodes[x].kind, g.nodes[x].merge)
            && guarded(h)
        {
            preds[merge].push(x);
        }
    }
    let mut idom = vec![NONE; n];
    let mut children = vec![Vec::new(); n];
    idom[g.entry] = g.entry;
    for &x in &g.order {
        if x == g.entry {
            continue;
        }
        let mut d = NONE;
        for &p in &preds[x] {
            if idom[p] == NONE {
                continue;
            }
            if d == NONE {
                d = p;
                continue;
            }
            let mut p = p;
            while p != d {
                if at[p] > at[d] {
                    p = idom[p];
                } else {
                    d = idom[d];
                }
            }
        }
        if d != NONE {
            idom[x] = d;
            children[d].push(x);
        }
    }
    let mut span = vec![(1, 0); n];
    let mut clock = 0;
    let mut stack = vec![(g.entry, 0)];
    while let Some(top) = stack.last_mut() {
        let (x, k) = *top;
        if k == 0 {
            span[x].0 = clock;
            clock += 1;
        }
        top.1 += 1;
        if let Some(&c) = children[x].get(k) {
            stack.push((c, 0));
        } else {
            span[x].1 = clock;
            stack.pop();
        }
    }
    span
}

impl Layout {
    /// Every branch of the program is there once, and goes to its block.
    fn check(&self, succ: &[Vec<usize>], forest: &Forest) -> Result<(), &'static str> {
        let g = &self.graph;
        let sels: std::collections::HashMap<(usize, usize), u32> =
            g.exit_ids.iter().map(|e| ((e.0, e.1), e.2)).collect();
        for (b, s) in succ.iter().enumerate() {
            if !forest.reached[b] {
                continue;
            }
            let n = g.of_block[b];
            if n == NONE {
                return Err("a block without its place");
            }
            for (k, &t) in s.iter().enumerate() {
                let k = k.min(g.nodes[n].succ.len() - 1);
                let sel = sels.get(&(n, k)).copied();
                let mut x = g.nodes[n].succ[k];
                let mut steps = 0;
                loop {
                    steps += 1;
                    if x == NONE || steps > g.nodes.len() {
                        return Err("a branch that goes nowhere");
                    }
                    match g.nodes[x].kind {
                        Kind::Block(q) if q == t => break,
                        Kind::Block(_) | Kind::Dispatch | Kind::Unreachable => {
                            return Err("a branch laid out to another block");
                        }
                        Kind::Test(id) => {
                            let Some(sel) = sel else { return Err("a test without its selector") };
                            x = g.nodes[x].succ[usize::from(sel != id)];
                        }
                        Kind::LoopHeader(_) | Kind::Continue(_) | Kind::Forward => x = g.nodes[x].succ[0],
                    }
                }
            }
        }
        Ok(())
    }
}
