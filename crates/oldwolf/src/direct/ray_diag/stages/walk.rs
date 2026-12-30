//! Bounded samples from the actual BVH calls, including the address the
//! helper received. No extra dereferences of scene or model addresses.
use super::{Sites, Writer};

const LIMIT: usize = 4096;
const WIDTH: usize = 24;
const HEAD: usize = 14;
// Busy walks can consume the entire prefix before reaching a single
// instance. Reuse the existing kind counter to sample those separately.
const EXTRA: usize = 512;
const STRIDE: usize = HEAD + (LIMIT + EXTRA) * WIDTH;
pub(super) const WORDS: usize = 8 * STRIDE;

// Each row is one inlined walk in the fingerprinted V4 modules. base is
// the current tree in 256-byte units, ptr is the node before adding base.
// rejected is the title's own (kind == 7 || mask mismatch) predicate.
struct Site {
    slot: u32,
    mask: u32,
    call: u32,
    base: u32,
    ptr: u32,
    rejected: u32,
    root: u32,
    meta: u32,
    previous: u32,
}
const fn site(
    slot: u32,
    mask: u32,
    call: u32,
    base: u32,
    ptr: u32,
    rejected: u32,
    root: u32,
    meta: u32,
    previous: u32,
) -> Site {
    Site {
        slot,
        mask,
        call,
        base,
        ptr,
        rejected,
        root,
        meta,
        previous,
    }
}

const GI: &[Site] = &[
    site(4, 0x58, 3249, 2606, 2599, 3393, 2317, 3336, 2376),
    site(2, 0x58, 4755, 4691, 4684, 4898, 4429, 4842, 4467),
    site(2, 0x58, 6826, 6761, 6752, 6969, 6493, 6913, 6540),
    site(4, 0x58, 8895, 8830, 8820, 9038, 8561, 8982, 8604),
    site(2, 0x58, 11271, 11206, 11197, 11414, 10937, 11357, 10985),
    site(4, 0x58, 13453, 13389, 13384, 13596, 13122, 13540, 13172),
    site(2, 0x58, 14948, 14884, 14879, 15091, 14627, 15035, 14667),
    site(6, 0xff, 20071, 20006, 19997, 20213, 19757, 20157, 19784),
];
const FOG: &[Site] = &[
    site(1, 0x48, 2198, 1557, 1547, 2343, 1267, 2285, 1327),
    site(3, 0x48, 4444, 4380, 4375, 4587, 4113, 4531, 4163),
    site(1, 0x48, 5944, 5880, 5875, 6087, 5634, 6025, 5656),
    site(3, 0x58, 9872, 9808, 9802, 10016, 9556, 9959, 9589),
];

// Only called for fingerprinted V4 modules. The node test already has the
// physical address, including the high bits. Use it for leaf metadata and the
// inverse transform too. The original scalar address guards stay in place.
// Keep the four metadata words in SSA through the box/non-box join instead
// of spilling and reloading them through the loop's function variables.
pub(super) fn direct(words: &[u32], sites: &Sites) -> Option<Vec<u32>> {
    let (walks, indices, offsets) = match sites.atomic {
        19694 => (
            GI,
            [1173, 2751, 2755, 2686],
            [3433, 3460, 3473, 3486, 3499, 3512, 3530, 3543, 3556],
        ),
        9346 => (
            FOG,
            [1345, 1702, 1706, 1638],
            [2383, 2410, 2423, 2436, 2449, 2462, 2480, 2493, 2506],
        ),
        _ => return None,
    };
    let mut out = words.get(..5)?.to_vec();
    let mut rest = &words[5..];
    let (mut current, mut label, mut join, mut from, mut node) = (0usize, 0, 0, 0, 0);
    let mut edits = [0usize; 7];
    let mut constants = 0;
    while !rest.is_empty() {
        let (op, tail) = rest.split_at_checked((rest[0] >> 16) as usize)?;
        rest = tail;
        let code = *op.first()? as u16;
        if code == 248 {
            label = op[1];
        }
        if code == 54 && constants == 0 {
            constants = out[3];
            for (j, v) in [24, 0x48, 0x58].into_iter().enumerate() {
                out.extend([4 << 16 | 43, 1, constants + j as u32, v]);
            }
            out[3] += 3;
        }
        if code == 57 {
            if current != 0 && edits != [1, 4, 4, 1, 4, 9, 1] {
                return None;
            }
            let s = walks.get(current)?;
            if op.len() != 11 || op[2] != s.call {
                return None;
            }
            node = op[4];
            current += 1;
            join = 0;
            edits = [0; 7];
        }
        if current == 0 {
            out.extend_from_slice(op);
            continue;
        }
        let s = &walks[current - 1];
        let id = op.get(2).copied().unwrap_or(0);
        let delta = id.wrapping_sub(s.call);
        match code {
            250 if op[1] == s.call + 7 => {
                from = label;
                join = op[2];
            }
            174 if delta == 50 && op[3] == s.call + 49 => {
                out.extend([op[0], op[1], id, node, op[4]]);
                edits[0] += 1;
                continue;
            }
            120 if (53..=65).contains(&delta) && op[3] == s.call + 49 => {
                out.extend([op[0], op[1], id, node]);
                edits[1] += 1;
                continue;
            }
            65 if matches!(delta, 55 | 59 | 63 | 67) && op.len() == 6 && op[3] == id - 2 => {
                out.extend_from_slice(&op[..5]);
                out.push(indices[((delta - 55) / 4) as usize]);
                edits[2] += 1;
                continue;
            }
            248 if label == join && join != 0 => {
                out.extend_from_slice(op);
                for j in 0..4 {
                    // The bypass edge keeps the previous instance on a box.
                    out.extend([
                        7 << 16 | 245,
                        1,
                        s.meta + j,
                        s.previous + j,
                        from,
                        s.call + 69 + j,
                        s.call + 52,
                    ]);
                }
                edits[3] += 1;
                continue;
            }
            61 if (s.meta..s.meta + 4).contains(&id) && op[1] == 1 => {
                edits[4] += 1;
                continue;
            }
            // Test the high byte explicitly, as the CPU replay does. The
            // far walk already uses an unsigned comparison against 0xffffff.
            199 if id + 5 == s.rejected && op[4] == s.meta => {
                let mask = match s.mask {
                    0x48 => constants + 1,
                    0x58 => constants + 2,
                    _ => return None,
                };
                let byte = out[3];
                out[3] += 1;
                out.extend([5 << 16 | 194, 1, byte, s.meta, constants]);
                out.extend([op[0], 1, id, byte, mask]);
                edits[6] += 1;
                continue;
            }
            176 if id + 4 == s.rejected && s.mask == 0xff && op[4] == s.meta => {
                edits[6] += 1;
            }
            128 if op[1] == 4 && (180..=309).contains(&delta) => {
                // Relative offsets 64, 76..108. Last fog walk uses a
                // separate +96 word and a paired load at +100.
                if !offsets.contains(&op[4]) && !(s.call == 9872 && op[4] == 10140) {
                    return None;
                }
                out.extend([op[0], 4, id, node, op[4]]);
                edits[5] += 1;
                continue;
            }
            _ => {}
        }
        out.extend_from_slice(op);
    }
    (current == walks.len() && edits == [1, 4, 4, 1, 4, 9, 1]).then_some(out)
}

pub(super) struct Trace {
    sites: &'static [Site],
    small: u32,
    offsets: u32,
    roots: usize,
    calls: usize,
    filters: usize,
    sample: Option<(u32, u32)>,
    merge: Option<(u32, u32)>,
    label: u32,
    original: Option<(u32, u32)>,
}

impl Trace {
    pub(super) fn new(s: &Sites) -> Option<Self> {
        let sites = match s.atomic {
            19694 => GI,
            9346 => FOG,
            _ => return None,
        };
        Some(Self {
            sites,
            small: 0,
            offsets: 0,
            roots: 0,
            calls: 0,
            filters: 0,
            sample: None,
            merge: None,
            label: 0,
            original: None,
        })
    }

    pub(super) fn complete(&self) -> bool {
        self.roots == self.calls && self.calls == self.sites.len() && self.filters == self.calls
    }

    pub(super) fn constants(&mut self, w: &mut Writer) {
        self.small = w.next;
        for i in 0..=WIDTH {
            w.value(43, 1, &[i as u32]);
        }
        w.value(43, 1, &[LIMIT as u32]);
        w.value(43, 1, &[EXTRA as u32]);
        self.offsets = w.next;
        for i in 0..self.sites.len() {
            for j in [0, 1, 9, 10, HEAD, 11, 12] {
                w.value(43, 1, &[(super::WORDS + i * STRIDE + j) as u32]);
            }
        }
    }

    pub(super) fn after(&mut self, w: &mut Writer, op: &[u32]) -> Option<()> {
        match op[0] as u16 {
            248 => {
                self.label = op[1];
                if let Some((join, from)) = self.merge
                    && self.label == join
                {
                    let site = self.sites.get(self.filters)?;
                    // Record the legacy address expression, even with direct
                    // loads. No dereference is added. Also retain the value
                    // immediately after the guarded read, before the spill.
                    let zero64 = if w.sites.atomic == 19694 { 2340 } else { 1291 };
                    let addr = w.value(245, 4, &[zero64, from, site.call + 49, site.call + 52]);
                    let raw = w.value(
                        245,
                        1,
                        &[site.previous, from, site.call + 69, site.call + 52],
                    );
                    self.original = Some((addr, raw));
                    self.merge = None;
                }
            }
            250 if self
                .sites
                .get(self.filters)
                .is_some_and(|s| op[1] == s.call + 7) =>
            {
                self.merge = Some((op[2], self.label));
            }
            245 if self.sites.get(self.roots).is_some_and(|s| op[2] == s.root) => {
                // Each root load is a single phi at the end of the address guard.
                let buf = w.value(120, w.sites.block_ptr, &[w.address]);
                let at = self.offsets + self.roots as u32 * 7;
                add(w, buf, at + 5, w.sites.one);
                let p = word(w, buf, at + 6);
                w.value(229, 1, &[p, w.sites.one, w.sites.zero, op[2]]);
                self.roots += 1;
            }
            57 => {
                // OpFunctionCall
                let s = self.sites.get(self.calls)?;
                if op.len() != 11 || op[2] != s.call || op[1] != 8 {
                    return None;
                }
                let offset = self.offsets + self.calls as u32 * 7;
                self.calls += 1;
                let buf = w.value(120, w.sites.block_ptr, &[w.address]);
                let index = add(w, buf, offset, w.sites.one);
                let kind = w.value(128, 1, &[offset + 1, op[5]]);
                let rank = add(w, buf, kind, w.sites.one);
                let limit = self.small + WIDTH as u32 + 1;
                let prefix = w.value(176, 3, &[index, limit]);
                let instance = w.value(170, 3, &[op[5], self.small + 6]);
                let early = w.value(176, 3, &[rank, limit + 1]);
                let extra = w.value(167, 3, &[instance, early]);
                let take = w.value(166, 3, &[prefix, extra]);
                let extra_row = w.value(128, 1, &[limit, rank]);
                let index = w.value(169, 1, &[prefix, index, extra_row]);
                self.sample = Some((take, index));
                let body = w.next;
                let end = body + 1;
                w.next += 2;
                w.out.extend([
                    3 << 16 | 247,
                    end,
                    0,
                    4 << 16 | 250,
                    take,
                    body,
                    end,
                    2 << 16 | 248,
                    body,
                ]);
                let row = w.value(132, 1, &[index, self.small + WIDTH as u32]);
                let start = w.value(128, 1, &[offset + 4, row]);
                let pair = w.value(124, 6, &[op[4]]);
                let mut fields = vec![
                    s.base,
                    s.ptr,
                    w.value(81, 1, &[pair, 0]),
                    w.value(81, 1, &[pair, 1]),
                    w.value(124, 1, &[op[7]]),
                ];
                for v in [op[8], op[9]] {
                    for axis in 0..3 {
                        let f = w.value(81, 5, &[v, axis]);
                        fields.push(w.value(124, 1, &[f]));
                    }
                }
                for j in 0..4 {
                    fields.push(w.value(81, 1, &[op[2], j]));
                }
                // Both producers dispatch a 1-D group grid, 32 lanes per group.
                // Match the next BLAS call of the same lane to its TLAS instance.
                let (group, lane) = if w.sites.atomic == 19694 {
                    let y = w.value(132, 1, &[964, self.small + 8]);
                    (959, w.value(128, 1, &[962, y]))
                } else {
                    (399, 402)
                };
                let group = w.value(196, 1, &[group, self.small + 5]);
                fields.push(w.value(128, 1, &[group, lane]));
                for (j, value) in fields.into_iter().enumerate() {
                    let at = w.value(128, 1, &[start, self.small + j as u32]);
                    let ptr = word(w, buf, at);
                    w.out.extend([5 << 16 | 62, ptr, value, 2, 4]); // OpStore Aligned 4
                }
                w.out.extend([2 << 16 | 249, end, 2 << 16 | 248, end]);
                self.label = end;
            }
            166 if self
                .sites
                .get(self.filters)
                .is_some_and(|s| op[2] == s.rejected) =>
            {
                let buf = w.value(120, w.sites.block_ptr, &[w.address]);
                let rejected = w.conditional(op[2]);
                let at = self.offsets + self.filters as u32 * 7;
                add(w, buf, at + 2, w.sites.one);
                add(w, buf, at + 3, rejected);
                // Pair the *actual* four words and decision with this visit.
                // 0 means no filter, 1 accepted, 2 rejected.
                let (take, index) = self.sample.take()?;
                let body = w.next;
                let end = body + 1;
                w.next += 2;
                w.out.extend([
                    3 << 16 | 247,
                    end,
                    0,
                    4 << 16 | 250,
                    take,
                    body,
                    end,
                    2 << 16 | 248,
                    body,
                ]);
                let row = w.value(132, 1, &[index, self.small + WIDTH as u32]);
                let start = w.value(128, 1, &[at + 4, row]);
                let meta = self.sites[self.filters].meta;
                let state = w.value(128, 1, &[rejected, w.sites.one]);
                let (addr, raw) = self.original.take()?;
                let pair = w.value(124, 6, &[addr]);
                let lo = w.value(81, 1, &[pair, 0]);
                let hi = w.value(81, 1, &[pair, 1]);
                for (j, value) in [meta, meta + 1, meta + 2, meta + 3, state, lo, hi, raw]
                    .into_iter()
                    .enumerate()
                {
                    let offset = w.value(128, 1, &[start, self.small + 16 + j as u32]);
                    let ptr = word(w, buf, offset);
                    w.out.extend([5 << 16 | 62, ptr, value, 2, 4]);
                }
                w.out.extend([2 << 16 | 249, end, 2 << 16 | 248, end]);
                self.label = end;
                self.filters += 1;
            }
            _ => {}
        }
        Some(())
    }
}

fn word(w: &mut Writer, buf: u32, at: u32) -> u32 {
    w.value(65, w.sites.block_ptr + 1, &[buf, w.sites.zero, at])
}
fn add(w: &mut Writer, buf: u32, at: u32, value: u32) -> u32 {
    let p = word(w, buf, at);
    w.value(234, 1, &[p, w.sites.one, w.sites.zero, value])
}

#[cfg(test)]
pub(super) fn check_rewrite(code: &[u32], sites: &Sites) {
    let rows = Trace::new(sites).unwrap().sites;
    let mut defs = std::collections::HashMap::new();
    let mut rest = &code[5..];
    while !rest.is_empty() {
        let (op, tail) = rest.split_at((rest[0] >> 16) as usize);
        rest = tail;
        if matches!(
            op[0] as u16,
            43 | 57 | 65 | 120 | 128 | 174 | 194 | 199 | 245
        ) {
            defs.insert(op[2], op);
        }
    }
    for s in rows {
        let node = defs[&s.call][4];
        assert_eq!(defs[&(s.call + 50)][3], node);
        for j in 0..4 {
            let access = defs[&(s.call + 55 + 4 * j)];
            assert_eq!(defs[&access[3]][3], node);
            assert_eq!(defs[&access[5]][3], 12 + j);
            let phi = defs[&(s.meta + j)];
            assert_eq!(phi[0] as u16, 245);
            assert_eq!(phi[3], s.previous + j);
            assert_eq!(phi[5], s.call + 69 + j);
        }
        if s.mask != 0xff {
            let and = defs[&(s.rejected - 5)];
            let shift = defs[&and[3]];
            assert_eq!(shift[3], s.meta);
            assert_eq!(defs[&shift[4]][3], 24);
            assert_eq!(defs[&and[4]][3], s.mask);
        }
        assert_eq!(
            defs.values()
                .filter(|op| op[0] as u16 == 128 && op[1] == 4 && op[3] == node)
                .count(),
            9
        );
    }
}

const NONE: u32 = u32::MAX;

#[derive(Clone, Copy, Debug)]
struct Ray {
    origin: [f32; 3],
    dir: [f32; 3],
    extent: f32,
}
impl Ray {
    fn transformed(self, instance: &[u32]) -> Self {
        let f = |i: usize| f32::from_bits(instance[i]);
        let row = |i: usize, p: [f32; 3]| {
            if instance[14] >> 31 != 0 {
                return p[i];
            }
            let at = 19 + 3 * i;
            f(at + 2).mul_add(p[2], f(at + 1).mul_add(p[1], f(at) * p[0]))
        };
        Self {
            origin: std::array::from_fn(|i| row(i, self.origin) + f(16 + i)),
            dir: std::array::from_fn(|i| row(i, self.dir)),
            extent: self.extent,
        }
    }
    fn close(self, other: Self) -> bool {
        self.origin
            .into_iter()
            .chain(self.dir)
            .zip(other.origin.into_iter().chain(other.dir))
            .all(|(a, b)| (a - b).abs() <= 1e-4 * (1. + a.abs().max(b.abs())))
    }
    fn valid(self) -> bool {
        self.origin.into_iter().chain(self.dir).all(f32::is_finite)
            && self.dir.iter().any(|&v| v != 0.)
            && self.extent > 0.
    }
    // Independent slab reference. Divide in f64, explicitly handle parallel
    // rays. A mismatch at a grazing boundary is not proof of a bad pointer.
    fn enters(self, b: &[u32]) -> bool {
        let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
        for i in 0..3 {
            let a = f32::from_bits(b[i]) as f64;
            let z = f32::from_bits(b[i + 3]) as f64;
            let o = self.origin[i] as f64;
            let d = self.dir[i] as f64;
            if !(a <= z) {
                return false;
            }
            if d == 0. {
                if o < a || o > z {
                    return false;
                }
            } else {
                let (x, y) = ((a - o) / d, (z - o) / d);
                lo = lo.max(x.min(y));
                hi = hi.min(x.max(y));
            }
        }
        hi >= lo.max(0.) && lo < (self.extent as f64)
    }
}

fn node(scene: &[u32], ptr: u32) -> Option<&[u32]> {
    let at = (ptr >> 3) as usize * 16;
    let end = at.checked_add(32)?;
    if end > *scene.get(1)? as usize * 16 || at < 16 {
        return None;
    }
    scene.get(at..end)
}
fn children(b: &[u32], ray: Ray) -> [u32; 4] {
    std::array::from_fn(|i| {
        if b[i] != NONE && ray.enters(&b[4 + 6 * i..]) {
            b[i]
        } else {
            NONE
        }
    })
}

// Replay a bounded subset down to the first eligible instance. Never use
// a captured device address as a CPU pointer. Invalid/cyclic data is counted.
fn replay(scene: &[u32], ray: Ray, mask: u32) -> Option<bool> {
    let mut stack = vec![*scene.get(12)?];
    for _ in 0..4096 {
        let Some(ptr) = stack.pop() else {
            return Some(false);
        };
        let b = node(scene, ptr)?;
        match ptr & 7 {
            5 => stack.extend(children(b, ray).into_iter().filter(|&p| p != NONE)),
            6 => {
                if (b[12] >> 24) & mask != 0 {
                    return Some(true);
                }
            }
            _ => return None,
        }
    }
    None
}

fn expects_model(filter_state: u32, root: u32) -> bool {
    filter_state == 1 && root != 0x3fff_ffff
}

pub(super) fn log(label: &str, words: &[u32], scenes: &[(u32, u64, &[u32])]) {
    let sites = if label.contains(super::GI) { GI } else { FOG };
    for (i, (s, block)) in sites.iter().zip(words.chunks_exact(STRIDE)).enumerate() {
        let count = block[0] as usize;
        let rows = block[HEAD..].chunks_exact(WIDTH);
        let extra = rows.clone().skip(LIMIT).filter(|r| r[1] & 7 == 6).count();
        let sampled = count.min(LIMIT);
        let tag = format!("{label} walk={i} local+{} mask={:#x}", s.slot, s.mask);
        eprintln!(
            "{tag} root_reads={} shader_root={:#x} calls={count} kind0..7={:?} filter={} rejected={} sampled={sampled} extra_instances={extra}",
            block[11],
            block[12],
            &block[1..9],
            block[9],
            block[10]
        );
        if count == 0 {
            continue;
        }
        let Some(&(_, base, scene)) = scenes.iter().find(|&&(slot, _, _)| slot == s.slot) else {
            eprintln!("{tag} unavailable=no_scene_copy");
            continue;
        };
        let root = scene[12];
        let mut pending = std::collections::HashMap::<u32, (u32, u32, Ray)>::new();
        let mut legacy_addr_diffs = 0;
        let mut spill_diffs = 0;
        let mut meta_diffs = 0;
        let mut mask_diffs = 0;
        let mut filter_missing = 0;
        let mut cpu_pass = 0;
        let mut transitions = 0;
        let mut wrong_model = 0;
        let mut transform_diffs = 0;
        let mut roots = 0;
        let mut root_hits = 0;
        let mut invalid_ray = 0;
        let mut bad_addr = 0;
        let mut bad_node = 0;
        let mut boxes = 0;
        let mut diffs = 0;
        let mut other = 0;
        let mut other_hits = 0;
        let mut replayed = 0;
        let mut eligible = 0;
        let mut broken = 0;
        for (i, r) in rows.enumerate() {
            // Prefix in visit order, then sparse kind-6 samples. The
            // latter must never participate in next-visit comparisons.
            if i >= sampled && (i < LIMIT || r[1] & 7 != 6) {
                continue;
            }
            let tree = u64::from(r[0]) << 8;
            let ptr = r[1];
            let addr = u64::from(r[2]) | u64::from(r[3]) << 32;
            let ray = Ray {
                origin: std::array::from_fn(|j| f32::from_bits(r[5 + j])),
                dir: std::array::from_fn(|j| f32::from_bits(r[8 + j])),
                extent: f32::from_bits(r[4]),
            };
            if i < sampled
                && let Some((expected_base, expected_root, expected_ray)) = pending.remove(&r[15])
            {
                transitions += 1;
                if r[0] != expected_base || ptr != expected_root {
                    wrong_model += 1;
                } else if !ray.close(expected_ray) {
                    if transform_diffs == 0 {
                        eprintln!("{tag} transform expected={expected_ray:?} got={ray:?}");
                    }
                    transform_diffs += 1;
                }
            }
            if addr != tree + u64::from(ptr >> 3) * 64 {
                bad_addr += 1;
            }
            let mut gpu = [r[11], r[12], r[13], r[14]];
            if tree != base {
                if other == 0 {
                    eprintln!(
                        "{tag} other_base={tree:#x} ptr={ptr:#x} addr={addr:#x} {ray:?} result={gpu:x?}"
                    );
                }
                other += 1;
                other_hits +=
                    usize::from(matches!(ptr & 7, 4 | 5) && gpu.iter().any(|&p| p != NONE));
                continue;
            }
            if ptr == root {
                if roots == 0 {
                    eprintln!(
                        "{tag} base={base:#x} root={root:#x} addr={addr:#x} {ray:?} result={gpu:x?}"
                    );
                }
                roots += 1;
                root_hits += usize::from(gpu.iter().any(|&p| p != NONE));
                if !ray.valid() {
                    invalid_ray += 1;
                } else if replayed < 128 {
                    replayed += 1;
                    match replay(scene, ray, s.mask) {
                        Some(true) => eligible += 1,
                        None => broken += 1,
                        _ => {}
                    }
                }
            }
            let Some(b) = node(scene, ptr) else {
                bad_node += 1;
                continue;
            };
            if ptr & 7 == 6 {
                let model_root = b[14] & 0x3fff_ffff;
                let pass = (b[12] >> 24) & s.mask != 0;
                cpu_pass += usize::from(pass);
                if r[20] == 0 {
                    filter_missing += 1;
                    continue;
                }
                let legacy = u64::from(r[21]) | (u64::from(r[22]) << 32);
                legacy_addr_diffs += usize::from(addr.checked_add(48) != Some(legacy));
                spill_diffs += usize::from(r[23] != r[16]);
                let differs = r[16..20] != b[12..16];
                let mismatch = (r[20] == 1) != pass;
                if (differs || mismatch) && meta_diffs + mask_diffs == 0 {
                    eprintln!(
                        "{tag} first_instance_diff ptr={ptr:#x} addr={addr:#x} shader={:08x?} copied={:08x?} legacy={legacy:#x} raw={:#x} accepted={}",
                        &r[16..20],
                        &b[12..16],
                        r[23],
                        r[20] == 1
                    );
                }
                meta_diffs += usize::from(differs);
                mask_diffs += usize::from(mismatch);
                if i < sampled && expects_model(r[20], model_root) {
                    pending.insert(r[15], (b[15], model_root, ray.transformed(b)));
                }
                continue;
            }
            if ptr & 7 != 5 {
                bad_node += 1;
                continue;
            }
            boxes += 1;
            let mut cpu = children(b, ray);
            cpu.sort_unstable();
            gpu.sort_unstable();
            if cpu != gpu {
                if diffs == 0 {
                    eprintln!("{tag} first_diff ptr={ptr:#x} {ray:?} cpu={cpu:x?} gpu={gpu:x?}");
                }
                diffs += 1;
            }
        }
        eprintln!(
            "{tag} sample roots={roots} root_hits={root_hits} invalid_ray={invalid_ray} bad_addr={bad_addr} bad_node={bad_node} tlas_boxes={boxes} child_diffs={diffs} other_tree={other} other_box_hits={other_hits} legacy_addr_diffs={legacy_addr_diffs} spill_diffs={spill_diffs} cpu_pass={cpu_pass} meta_diffs={meta_diffs} mask_diffs={mask_diffs} filter_missing={filter_missing} transitions={transitions} wrong_model={wrong_model} transform_diffs={transform_diffs} cpu_replay={replayed} eligible_instance={eligible} broken={broken}"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RAY: Ray = Ray {
        origin: [0., 0., 0.],
        dir: [0., -0., 1.],
        extent: 10.,
    };

    fn scene() -> Vec<u32> {
        let mut scene = vec![0; 96];
        scene[0] = 6;
        scene[1] = 6;
        scene[3] = 1;
        scene[12] = 37;
        scene[32 + 12] = 0x1000_0123;
        scene[64..68].copy_from_slice(&[NONE, 22, NONE, NONE]);
        scene[74..80].copy_from_slice(&[-1.0f32, -1., 1., 1., 1., 3.].map(f32::to_bits));
        scene
    }

    #[test]
    fn rejected_instances_do_not_predict_a_model() {
        assert!(!expects_model(0, 53));
        assert!(!expects_model(2, 53));
        assert!(!expects_model(1, 0x3fff_ffff));
        assert!(expects_model(1, 53));
        assert_eq!(FOG.iter().map(|s| s.slot).collect::<Vec<_>>(), [1, 3, 1, 3]);
        assert_eq!(
            GI.iter().map(|s| s.slot).collect::<Vec<_>>(),
            [4, 2, 2, 4, 2, 4, 2, 6]
        );
    }

    #[test]
    fn mask_byte_matches_packed_predicate() {
        for mask in [0x48u32, 0x58, 0xff] {
            for byte in 0..256 {
                let word = (byte << 24) | 0x00ff_ffff;
                assert_eq!(word & (mask << 24) != 0, (word >> 24) & mask != 0);
            }
        }
    }

    #[test]
    fn root_offsets_match_live_headers() {
        for (base, root, expected) in [
            (0x3_13db_ae00u64, 0x3e5u32, 0x3_13db_cd00u64),
            (0x3_139b_ad00, 0x52ed, 0x3_139e_4440),
            (0x3_14ee_3a00, 0x15, 0x3_14ee_3a80),
        ] {
            let encoded = ((base >> 8) << 5) + u64::from(root);
            assert_eq!((encoded >> 3) << 6, expected);
            assert_eq!(base + u64::from(root >> 3) * 64, expected);
            assert_eq!(encoded & 7, 5);
        }
    }

    #[test]
    fn replay_observes_mask_and_parallel_axes() {
        let scene = scene();
        assert_eq!(replay(&scene, RAY, 0x58), Some(true));
        assert_eq!(replay(&scene, RAY, 0x48), Some(false));
        for (x, z, extent, expected) in [
            (1., 1., 2., true),
            (1.001, 1., 2., false),
            (0., -1., 2., false),
            (0., 1., 1., false),
        ] {
            let ray = Ray {
                origin: [x, 0., 0.],
                dir: [0., 0., z],
                extent,
            };
            assert_eq!(replay(&scene, ray, 0x58), Some(expected));
        }
        assert!(!Ray { extent: 0., ..RAY }.valid());
        assert!(
            !Ray {
                dir: [0.; 3],
                ..RAY
            }
            .valid()
        );
        assert!(
            !Ray {
                origin: [f32::NAN; 3],
                ..RAY
            }
            .valid()
        );
    }

    #[test]
    fn transform_uses_rows_and_translates_only_origin() {
        let mut b = [0; 32];
        b[16..28].copy_from_slice(
            &[1.0f32, 2., 3., 0., 0., -1., 0., 2., 0., 1., 0., 0.].map(f32::to_bits),
        );
        let input = Ray {
            origin: [4., 5., 6.],
            ..RAY
        };
        let r = input.transformed(&b);
        assert_eq!(r.origin, [-5., 12., 7.]);
        assert_eq!(r.dir, [-1., 0., 0.]);
        assert!(!r.close(input));
        b[14] = 1 << 31;
        let r = input.transformed(&b);
        assert_eq!(r.origin, [5., 7., 9.]);
        assert_eq!(r.dir, input.dir);
    }

    #[test]
    fn replay_fails_closed_on_bad_scene_or_cycle() {
        let mut scene = scene();
        assert_eq!(replay(&scene[..95], RAY, 0xff), None);
        scene[65] = 37;
        assert_eq!(replay(&scene, RAY, 0xff), None);
        scene[65] = 0xffff_fffd;
        assert_eq!(replay(&scene, RAY, 0xff), None);
        scene[65] = NONE;
        assert_eq!(replay(&scene, RAY, 0xff), Some(false));
    }
}
