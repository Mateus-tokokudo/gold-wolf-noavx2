//! Structured control flow for SPIR-V from a reducible graph.
//!
//! Every loop gets a header of its own (only `OpLoopMerge` and a branch into
//! the original first block), one continue block that all back edges go to,
//! and a merge block inside its parent construct; a loop with several exit
//! targets leaves through a dispatch block that switches on the exit taken.
//! A branch that is no break or continue gets a selection merge at its
//! immediate post-dominator within its loop; a merge another header already
//! has, or one the header does not dominate, gets a forwarding block of its
//! own. Phis live in variables (see `lower`), so inserted blocks carry no
//! values.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// An original block.
    Block(usize),
    /// Loop header added in front of original block `.0`.
    LoopHeader(usize),
    /// Continue block of the loop headed by original block `.0`.
    Continue(usize),
    /// Forwards to its only successor.
    Forward,
    /// Loop exit dispatch: switches on the exit id to its successors.
    Dispatch,
    /// A merge no path reaches.
    Unreachable,
    // owstamp:skip-begin
    /// To the first successor when the layout's selector is this block, else
    /// to the second (`layers`).
    Test(u32),
    // owstamp:skip-end
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Merge {
    None,
    Loop { merge: usize, cont: usize },
    Selection(usize),
}

#[derive(Clone, Debug)]
pub struct Node {
    pub kind: Kind,
    /// One target (jump), two (taken, not taken) or several (dispatch).
    pub succ: Vec<usize>,
    pub merge: Merge,
}

// owstamp:skip-begin
#[derive(Clone)]
// owstamp:skip-end
pub struct Graph {
    pub nodes: Vec<Node>,
    /// Emission order: dominators first, merges after their headers.
    pub order: Vec<usize>,
    pub entry: usize,
    /// Node of each original block (`usize::MAX` when unreached).
    pub of_block: Vec<usize>,
    /// Exit ids a loop's dispatch switches on: (node, successor index, id).
    pub exit_ids: Vec<(usize, usize, u32)>,
}

pub const NONE: usize = usize::MAX;

fn rpo(succ: &[Vec<usize>], entry: usize) -> Vec<usize> {
    let mut seen = vec![false; succ.len()];
    let mut post = Vec::with_capacity(succ.len());
    let mut stack = vec![(entry, 0usize)];
    seen[entry] = true;
    while let Some(top) = stack.last_mut() {
        let (n, k) = *top;
        if let Some(&s) = succ[n].get(k) {
            top.1 += 1;
            if !seen[s] {
                seen[s] = true;
                stack.push((s, 0));
            }
        } else {
            post.push(n);
            stack.pop();
        }
    }
    post.reverse();
    post
}

/// Immediate dominators (Cooper, Harvey, Kennedy); `NONE` for unreached
/// nodes, the entry its own.
fn idoms(n: usize, order: &[usize], preds: &[Vec<usize>]) -> Vec<usize> {
    let mut index = vec![NONE; n];
    for (i, &b) in order.iter().enumerate() {
        index[b] = i;
    }
    let mut idom = vec![NONE; n];
    idom[order[0]] = order[0];
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &order[1..] {
            let mut new = NONE;
            for &p in &preds[b] {
                if idom[p] == NONE {
                    continue;
                }
                new = if new == NONE {
                    p
                } else {
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while index[x] > index[y] {
                            x = idom[x];
                        }
                        while index[y] > index[x] {
                            y = idom[y];
                        }
                    }
                    x
                };
            }
            if new != idom[b] {
                idom[b] = new;
                changed = true;
            }
        }
    }
    idom
}

fn dominates(idom: &[usize], a: usize, mut b: usize) -> bool {
    if idom[b] == NONE {
        return false;
    }
    loop {
        if a == b {
            return true;
        }
        let up = idom[b];
        if up == b {
            return false;
        }
        b = up;
    }
}

fn preds_of(succ: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let mut preds = vec![Vec::new(); succ.len()];
    for (i, s) in succ.iter().enumerate() {
        for &t in s {
            if !preds[t].contains(&i) {
                preds[t].push(i);
            }
        }
    }
    preds
}

/// Natural loops of a reducible graph: the program as nested regions.
pub struct Forest {
    /// Per block: reached from the entry.
    pub reached: Vec<bool>,
    /// Per loop: header block, member blocks, parent loop (`NONE`: none).
    pub loops: Vec<(usize, Vec<bool>, usize)>,
    /// Per block: innermost loop (`NONE`: none).
    pub inner: Vec<usize>,
    /// Per loop: its member blocks.
    pub members: Vec<Vec<usize>>,
}

impl Forest {
    /// The items of a region (the function: `NONE`, or a loop) in
    /// topological order, the entry first: `(block, loop)`, a loop item
    /// named by its header block.
    pub fn region(&self, succ: &[Vec<usize>], lp: usize) -> Vec<(usize, usize)> {
        let entry = if lp == NONE { 0 } else { self.loops[lp].0 };
        // The item a block belongs to within this region.
        let item = |b: usize| -> Option<(usize, usize)> {
            if !self.reached[b] {
                return None;
            }
            let mut l = self.inner[b];
            if l == lp {
                return Some((b, NONE));
            }
            // The child loop of `lp` containing `b`.
            while l != NONE {
                let parent = self.loops[l].2;
                if parent == lp {
                    return Some((self.loops[l].0, l));
                }
                l = parent;
            }
            None
        };
        let start = if lp == NONE { item(0) } else { Some((entry, NONE)) };
        let Some(start) = start else { return vec![] };
        let succs = |it: (usize, usize)| -> Vec<(usize, usize)> {
            let mut out = Vec::new();
            let blocks: Vec<usize> = if it.1 == NONE { vec![it.0] } else { self.members[it.1].clone() };
            for b in blocks {
                for &s in &succ[b] {
                    if s == entry && lp != NONE {
                        continue;
                    }
                    if let Some(t) = item(s)
                        && t != it
                        && !out.contains(&t)
                    {
                        out.push(t);
                    }
                }
            }
            out
        };
        let mut seen = std::collections::HashSet::from([start]);
        let mut post = Vec::new();
        let mut stack = vec![(start, succs(start), 0usize)];
        while let Some(top) = stack.last_mut() {
            if let Some(&t) = top.1.get(top.2) {
                top.2 += 1;
                if seen.insert(t) {
                    let s = succs(t);
                    stack.push((t, s, 0));
                }
            } else {
                post.push(top.0);
                stack.pop();
            }
        }
        post.reverse();
        post
    }
}

pub fn forest(succ: &[Vec<usize>]) -> Result<Forest, &'static str> {
    let n = succ.len();
    let order = rpo(succ, 0);
    let preds = preds_of(succ);
    let idom = idoms(n, &order, &preds);
    let reached: Vec<bool> = (0..n).map(|b| idom[b] != NONE).collect();
    let mut loops: Vec<(usize, Vec<bool>, usize)> = Vec::new();
    for &h in &order {
        let latches: Vec<usize> =
            preds[h].iter().copied().filter(|&p| reached[p] && dominates(&idom, h, p)).collect();
        if latches.is_empty() {
            continue;
        }
        let mut body = vec![false; n];
        body[h] = true;
        let mut work = latches;
        while let Some(x) = work.pop() {
            if body[x] {
                continue;
            }
            body[x] = true;
            work.extend(preds[x].iter().copied().filter(|&p| reached[p] && !body[p]));
        }
        for b in 0..n {
            if body[b] && b != h && preds[b].iter().any(|&p| reached[p] && !body[p]) {
                return Err("an irreducible loop");
            }
        }
        loops.push((h, body, NONE));
    }
    let size = |l: &(usize, Vec<bool>, usize)| l.1.iter().filter(|&&x| x).count();
    for i in 0..loops.len() {
        let mut best = NONE;
        for j in 0..loops.len() {
            if i != j && loops[j].1[loops[i].0] && size(&loops[j]) > size(&loops[i])
                && (best == NONE || size(&loops[best]) > size(&loops[j]))
            {
                best = j;
            }
        }
        loops[i].2 = best;
    }
    let mut inner = vec![NONE; n];
    for b in 0..n {
        for (l, lp) in loops.iter().enumerate() {
            if lp.1[b] && (inner[b] == NONE || size(&loops[inner[b]]) > size(lp)) {
                inner[b] = l;
            }
        }
    }
    let members = loops.iter().map(|l| (0..n).filter(|&b| l.1[b]).collect()).collect();
    Ok(Forest { reached, loops, inner, members })
}

/// Whether every construct of `g` is left only through its merge, its
/// loop's merge or continue, or a return, and original SSA domination holds.
pub fn valid(g: &Graph, orig_succ: &[Vec<usize>]) -> bool {
    let all: Vec<Vec<usize>> = g.nodes.iter().map(|x| x.succ.clone()).collect();
    let order = rpo(&all, g.entry);
    let preds = preds_of(&all);
    let idom = idoms(g.nodes.len(), &order, &preds);
    let construct = |x: usize, m: usize| -> Vec<usize> {
        (0..g.nodes.len())
            .filter(|&y| idom[y] != NONE && y != m && dominates(&idom, x, y) && !dominates(&idom, m, y))
            .collect()
    };
    // Innermost loop (merge, continue) around node x.
    let enclosing = |x: usize| -> Option<(usize, usize)> {
        let mut y = x;
        loop {
            let up = idom[y];
            if up == NONE || up == y {
                return None;
            }
            y = up;
            if let Merge::Loop { merge, cont } = g.nodes[y].merge
                && x != merge
                && !dominates(&idom, merge, x)
            {
                return Some((merge, cont));
            }
        }
    };
    for &x in &order {
        let Merge::Selection(m) = g.nodes[x].merge else { continue };
        let c = construct(x, m);
        let lp = enclosing(x);
        for &y in &c {
            for &s in &g.nodes[y].succ {
                if s == m || c.contains(&s) || lp.is_some_and(|(lm, lc)| s == lm || s == lc) {
                    continue;
                }
                return false;
            }
        }
    }
    // Two-way branches without a merge must be breaks or continues.
    for &x in &order {
        let n = &g.nodes[x];
        if n.succ.len() == 2 && n.merge == Merge::None && n.succ[0] != n.succ[1] {
            let lp = enclosing(x);
            let exits = |s: usize| lp.is_some_and(|(lm, lc)| s == lm || s == lc);
            if !exits(n.succ[0]) && !exits(n.succ[1]) {
                return false;
            }
        }
    }
    // Original SSA domination must hold in the structured graph (Dispatch nodes
    // can place an exit block outside a loop body block that dominated it).
    let orig_order = rpo(orig_succ, 0);
    let orig_preds = preds_of(orig_succ);
    let orig_idom = idoms(orig_succ.len(), &orig_order, &orig_preds);
    for &b in &orig_order {
        let d = orig_idom[b];
        if d != NONE && d != b {
            let (nb, nd) = (g.of_block[b], g.of_block[d]);
            if nb == NONE || nd == NONE || !dominates(&idom, nd, nb) {
                return false;
            }
        }
    }
    true
}

/// `succ[b]`: the successors of original block `b` (block 0 the entry).
pub fn structure(succ: &[Vec<usize>]) -> Result<Graph, &'static str> {
    structure_with_reuse(succ, false)
}

pub fn structure_with_reuse(succ: &[Vec<usize>], reuse_analysis: bool) -> Result<Graph, &'static str> {
    let n = succ.len();
    let order = rpo(succ, 0);
    let preds = preds_of(succ);
    let idom = idoms(n, &order, &preds);
    let reached: Vec<bool> = (0..n).map(|b| idom[b] != NONE).collect();

    // Natural loops, one per header (all its back edges).
    struct Loop {
        header: usize,
        body: Vec<bool>,
        size: usize,
    }
    let mut loops: Vec<Loop> = Vec::new();
    for &h in &order {
        let latches: Vec<usize> =
            preds[h].iter().copied().filter(|&p| reached[p] && dominates(&idom, h, p)).collect();
        if latches.is_empty() {
            continue;
        }
        let mut body = vec![false; n];
        body[h] = true;
        let mut work = latches;
        while let Some(x) = work.pop() {
            if body[x] {
                continue;
            }
            body[x] = true;
            work.extend(preds[x].iter().copied().filter(|&p| reached[p] && !body[p]));
        }
        for b in 0..n {
            if body[b] && b != h && preds[b].iter().any(|&p| reached[p] && !body[p]) {
                return Err("an irreducible loop");
            }
        }
        let size = body.iter().filter(|&&x| x).count();
        loops.push(Loop { header: h, body, size });
    }

    let mut nodes: Vec<Node> = (0..n)
        .map(|b| {
            let mut s = succ[b].clone();
            if s.len() == 2 && s[0] == s[1] {
                s.pop();
            }
            Node { kind: Kind::Block(b), succ: s, merge: Merge::None }
        })
        .collect();
    // The loop (index) whose merge each added merge node is.
    let mut merge_of: Vec<usize> = vec![NONE; n];
    let mut heads = vec![(NONE, NONE); loops.len()];
    for (li, l) in loops.iter().enumerate() {
        let lh = nodes.len();
        nodes.push(Node { kind: Kind::LoopHeader(l.header), succ: vec![l.header], merge: Merge::None });
        let lc = nodes.len();
        nodes.push(Node { kind: Kind::Continue(l.header), succ: vec![lh], merge: Merge::None });
        merge_of.extend([NONE, NONE]);
        heads[li] = (lh, lc);
    }
    for (li, l) in loops.iter().enumerate() {
        let (lh, lc) = heads[li];
        for b in (0..n).filter(|&b| reached[b]) {
            for s in nodes[b].succ.iter_mut() {
                if *s == l.header {
                    *s = if l.body[b] { lc } else { lh };
                }
            }
        }
    }
    let mut exit_ids = Vec::new();
    // Exits, innermost loops first: an outer loop then sees inner merges.
    let mut by_size: Vec<usize> = (0..loops.len()).collect();
    by_size.sort_by_key(|&li| loops[li].size);
    for &li in &by_size {
        let (lh, lc) = heads[li];
        let body = &loops[li].body;
        let member = |x: usize, nodes: &[Node], merge_of: &[usize]| -> bool {
            match nodes[x].kind {
                Kind::Block(b) => reached[b] && body[b],
                Kind::LoopHeader(h) | Kind::Continue(h) => body[h],
                _ => merge_of[x] != NONE && merge_of[x] != li && body[loops[merge_of[x]].header],
            }
        };
        let mut targets: Vec<usize> = Vec::new();
        let mut edges: Vec<(usize, usize)> = Vec::new();
        for x in 0..nodes.len() {
            if !member(x, &nodes, &merge_of) || x == lc {
                continue;
            }
            for (k, &s) in nodes[x].succ.iter().enumerate() {
                if s == lc || s == lh || member(s, &nodes, &merge_of) {
                    continue;
                }
                if !targets.contains(&s) {
                    targets.push(s);
                }
                edges.push((x, k));
            }
        }
        let merge = nodes.len();
        let kind = match targets.len() {
            0 => Kind::Unreachable,
            1 => Kind::Forward,
            _ => Kind::Dispatch,
        };
        nodes.push(Node { kind, succ: targets.clone(), merge: Merge::None });
        merge_of.push(li);
        for &(x, k) in &edges {
            let s = nodes[x].succ[k];
            if kind == Kind::Dispatch {
                exit_ids.push((x, k, targets.iter().position(|&t| t == s).unwrap() as u32));
            }
            nodes[x].succ[k] = merge;
        }
        nodes[lh].merge = Merge::Loop { merge, cont: lc };
    }
    // The entry: block 0, or the header added in front of it.
    let entry = loops.iter().position(|l| l.header == 0).map_or(0, |li| heads[li].0);

    // Selections and dispatches, outermost first; dominance is computed
    // again after each change.
    let mut claimed = vec![false; nodes.len()];
    for node in &nodes {
        if let Merge::Loop { merge, cont } = node.merge {
            claimed[merge] = true;
            claimed[cont] = true;
        }
    }
    'rebuild: loop {
        let all: Vec<Vec<usize>> = nodes.iter().map(|x| x.succ.clone()).collect();
        let order = rpo(&all, entry);
        let preds = preds_of(&all);
        let idom = idoms(nodes.len(), &order, &preds);
        let sink = all.len();
        let mut post_dominators = std::collections::HashMap::new();
        for &x in &order {
            if nodes[x].succ.len() < 2 || nodes[x].merge != Merge::None {
                continue;
            }
            let mut enclosing = None;
            let mut y = x;
            loop {
                let up = idom[y];
                if up == NONE || up == y {
                    break;
                }
                y = up;
                if let Merge::Loop { merge, cont } = nodes[y].merge
                    && x != merge
                    && !dominates(&idom, merge, x)
                {
                    enclosing = Some((y, merge, cont));
                    break;
                }
            }
            if nodes[x].kind != Kind::Dispatch {
                let exits = |s: usize| enclosing.is_some_and(|(_, m, c)| s == m || s == c);
                if exits(nodes[x].succ[0]) || exits(nodes[x].succ[1]) {
                    continue;
                }
            }

            // A selection annotated on an existing node changes no CFG edges.
            // Reuse post-dominators in that region until an edge is split.
            let ipdom = post_dominators.entry(enclosing).or_insert_with(|| {
                let region: Vec<bool> = (0..all.len())
                    .map(|y| {
                        idom[y] != NONE
                            && enclosing.is_none_or(|(h, m, c)| {
                                y != h && y != m && y != c
                                    && dominates(&idom, h, y) && !dominates(&idom, m, y)
                            })
                    })
                    .collect();
                let mut rsucc: Vec<Vec<usize>> = vec![Vec::new(); sink + 1];
                for y in (0..all.len()).filter(|&y| region[y]) {
                    if all[y].is_empty() {
                        rsucc[y].push(sink);
                    }
                    for &s in &all[y] {
                        let t = if region[s] { s } else { sink };
                        if !rsucc[y].contains(&t) {
                            rsucc[y].push(t);
                        }
                    }
                }
                let rev = preds_of(&rsucc);
                let rorder = rpo(&rev, sink);
                idoms(sink + 1, &rorder, &rsucc)
            });
            let merge = ipdom[x];
            if merge == NONE {
                return Err("a branch that reaches no exit");
            }
            if merge == sink {
                let u = nodes.len();
                nodes.push(Node { kind: Kind::Unreachable, succ: Vec::new(), merge: Merge::None });
                claimed.push(true);
                nodes[x].merge = Merge::Selection(u);
                if !reuse_analysis {
                    continue 'rebuild;
                }
                continue;
            }
            if claimed[merge] || !dominates(&idom, x, merge) {
                let f = nodes.len();
                nodes.push(Node { kind: Kind::Forward, succ: vec![merge], merge: Merge::None });
                for y in (0..all.len()).filter(|&y| dominates(&idom, x, y)) {
                    for s in &mut nodes[y].succ {
                        if *s == merge {
                            *s = f;
                        }
                    }
                }
                claimed.push(true);
                nodes[x].merge = Merge::Selection(f);
                continue 'rebuild;
            }
            claimed[merge] = true;
            nodes[x].merge = Merge::Selection(merge);
            if !reuse_analysis {
                continue 'rebuild;
            }
        }
        break;
    }
    let all: Vec<Vec<usize>> = nodes.iter().map(|x| x.succ.clone()).collect();
    let order = rpo(&all, entry);
    // Merges and continues no path reaches still follow their header.
    let mut emitted = vec![false; nodes.len()];
    for &x in &order {
        emitted[x] = true;
    }
    let mut full = Vec::with_capacity(nodes.len());
    let mut k = 0;
    let mut queue = order.clone();
    while k < queue.len() {
        let x = queue[k];
        k += 1;
        full.push(x);
        let extra: Vec<usize> = match nodes[x].merge {
            Merge::Loop { merge, cont } => vec![cont, merge],
            Merge::Selection(m) => vec![m],
            Merge::None => vec![],
        };
        for e in extra {
            if !emitted[e] {
                emitted[e] = true;
                if !matches!(nodes[e].kind, Kind::Continue(_)) {
                    nodes[e].kind = Kind::Unreachable;
                    nodes[e].succ.clear();
                }
                queue.push(e);
            }
        }
    }
    let mut of_block = vec![NONE; n];
    for (x, node) in nodes.iter().enumerate() {
        if let Kind::Block(b) = node.kind
            && reached[b]
        {
            of_block[b] = x;
        }
    }
    Ok(Graph { nodes, order: full, entry, of_block, exit_ids })
}
