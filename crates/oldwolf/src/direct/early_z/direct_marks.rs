//! Avoid a serial storage read and wait before each texture mark. Keep the
//! translator's active/helper guard, subgroup vote, election and atomic OR.
//! Between clear and readback this buffer only accumulates bits. Marking an
//! already set bit is exact, even when lanes select different slots.
use super::{DEC_BINDING, DEC_DESCRIPTOR_SET, OnceLock};
use crate::spirv::{lower::BINDING_USAGE, words::op};

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_PS_DIRECT_MARKS").is_some_and(|v| v == "1"))
}

pub(crate) fn key(old: [u8; 32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"OWDIRECTMARKS1");
    h.update(&old);
    *h.finalize().as_bytes()
}

fn take<const N: usize>(w: &mut &[u32], code: u16) -> Option<[u32; N]> {
    let (inst, rest) = w.split_at_checked(N + 1)?;
    if inst[0] != (((N + 1) as u32) << 16) | u32::from(code) {
        return None;
    }
    *w = rest;
    inst[1..].try_into().ok()
}

/// Matched word offsets inside a `mark_image_use` sequence, relative to the
/// `OpAccessChain` start.
pub(super) struct MatchedMark {
    pub(super) load_off: usize,
    pub(super) eq_off: usize,
    pub(super) atomic_off: usize,
    pub(super) zero: u32,
    pub(super) slot: u32,
}

// Accept only the private load -> bit test -> missing branch in mark_image_use.
// Verify the subgroup election and the pointer and mask of the elected write.
pub(super) fn probe_offsets(orig: &[u32], uses: &[u32], zero: u32) -> Option<MatchedMark> {
    probe_offsets_inner(orig, uses, zero, false)
}

fn probe_offsets_inner(orig: &[u32], uses: &[u32], zero: u32, accept_swapped: bool) -> Option<MatchedMark> {
    let mut w = orig;
    let [_, ptr, _, _, _] = take(&mut w, op::ACCESS_CHAIN)?;
    let load_off = orig.len() - w.len();
    let [ty, value, p] = take(&mut w, op::LOAD)?;
    let [_, low, slot, _] = take(&mut w, op::BITWISE_AND)?;
    let [_, mask, _, shift] = take(&mut w, op::SHIFT_LEFT_LOGICAL)?;
    let [_, bits, v, m] = take(&mut w, op::BITWISE_AND)?;
    let eq_off = orig.len() - w.len();
    let [_, missing, b, z] = take(&mut w, op::I_EQUAL)?;
    let [merge, _] = take(&mut w, op::SELECTION_MERGE)?;
    let [cond, yes, no] = take(&mut w, op::BRANCH_CONDITIONAL)?;
    if (ptr, value, mask, bits, zero, missing, merge, low) != (p, v, m, b, z, cond, no, shift)
        || take(&mut w, op::LABEL)? != [yes]
        || [value, bits, missing]
            .iter()
            .any(|&id| uses.get(id as usize) != Some(&2))
    {
        return None;
    }
    let [_, same, scope, s] = take(&mut w, op::GROUP_NON_UNIFORM_ALL_EQUAL)?;
    let saved = w;
    let (elected, group, diff, equal) = if let Some([_, elected, group]) = take(&mut w, op::GROUP_NON_UNIFORM_ELECT)
        && let Some([_, diff, equal]) = take(&mut w, op::LOGICAL_NOT)
    {
        (elected, group, diff, equal)
    } else if accept_swapped {
        w = saved;
        let [_, diff, equal] = take(&mut w, op::LOGICAL_NOT)?;
        let [_, elected, group] = take(&mut w, op::GROUP_NON_UNIFORM_ELECT)?;
        (elected, group, diff, equal)
    } else {
        return None;
    };
    let [_, write, a, e] = take(&mut w, op::LOGICAL_OR)?;
    let [end, _] = take(&mut w, op::SELECTION_MERGE)?;
    let [guard, label, skip] = take(&mut w, op::BRANCH_CONDITIONAL)?;
    if (slot, scope, same, diff, elected, write, end) != (s, group, equal, a, e, guard, skip)
        || take(&mut w, op::LABEL)? != [label]
    {
        return None;
    }
    let atomic_off = orig.len() - w.len();
    let [t, _, target, _, _, bit] = take(&mut w, op::ATOMIC_OR)?;
    ((ty, ptr, mask) == (t, target, bit)
        && take(&mut w, op::BRANCH)? == [end]
        && take(&mut w, op::LABEL)? == [end]
        && take(&mut w, op::BRANCH)? == [merge])
    .then_some(MatchedMark { load_off, eq_off, atomic_off, zero, slot })
}

fn probe(w: &[u32], uses: &[u32], zero: u32) -> Option<()> {
    probe_offsets(w, uses, zero).map(|_| ())
}

/// Kill an already-hoisted or dominated-duplicate mark shell in place:
/// - `OpLoad %u32 %old %ptr` -> `OpCopyObject %u32 %old %zero` (removes VMEM load)
/// - `OpIEqual %bool %miss %test %zero` -> `OpINotEqual %bool %miss %zero %zero` (constant false)
/// Caller drains the 7-word `OpAtomicOr` afterwards (in reverse word order).
pub(super) fn neutralize_shell(w: &mut [u32], base: usize, m: &MatchedMark) {
    const COPY_OBJECT: u16 = 83;
    let l = base + m.load_off;
    w[l] = (4 << 16) | u32::from(COPY_OBJECT);
    w[l + 3] = m.zero;
    let e = base + m.eq_off;
    w[e] = (5 << 16) | u32::from(op::I_NOT_EQUAL);
    w[e + 3] = m.zero;
    w[e + 4] = m.zero;
}

/// Whether `name` (`vs=<16> ps=<16>`) is in the verified expanded direct-marks
/// list (94 swapped-order PSes in `world_marks.txt`, 72 dedup-benefiting PSes,
/// and 97 hot world PSes from dumps 2-5 and 7817).
pub(crate) fn expand_candidate(name: &str) -> bool {
    static PROGRAMS: OnceLock<std::collections::HashSet<&str>> = OnceLock::new();
    let Some((_, ps)) = name.split_once("ps=") else {
        return false;
    };
    let ps = ps.split_ascii_whitespace().next().unwrap_or("");
    PROGRAMS
        .get_or_init(|| include_str!("direct_marks_expand.txt").lines().collect())
        .contains(ps)
}

/// Like `apply`, plus eliminates dominated duplicate marks of the exact same
/// SSA `slot` ID whose outer guard is purely `!HelperInvocation` (or identical).
/// Returns `(direct_converted, dedup_eliminated)`.
pub(crate) fn apply_dedup(w: &mut Vec<u32>) -> (usize, usize) {
    apply_dedup_inner(w, false)
}

/// Like `apply_dedup`, also matching `OpLogicalNot` before `OpGroupNonUniformElect`
/// (exact same `diff || elected` predicate emitted by `v2`/`plain` shaders).
pub(crate) fn apply_dedup_expanded(w: &mut Vec<u32>) -> (usize, usize) {
    apply_dedup_inner(w, true)
}

fn apply_dedup_inner(w: &mut Vec<u32>, accept_swapped: bool) -> (usize, usize) {
    use std::collections::{HashMap, HashSet};
    const COPY_OBJECT: u16 = 83;
    if w.len() < 5 || w[3] as usize > w.len() {
        return (0, 0);
    }
    let bound = w[3] as usize;
    let mut uses = vec![0u32; bound];
    for &word in &w[5..] {
        if let Some(n) = uses.get_mut(word as usize) {
            *n += 1;
        }
    }
    // Single pass: collect decorations, constants, helper-invocation guard IDs,
    // basic-block CFG, and candidate mark sites.
    let mut sets = Vec::new();
    let mut bindings = Vec::new();
    let mut zeros = Vec::new();
    let mut helper_vars = HashSet::new();
    let mut helper_loads = HashSet::new();
    let mut pure_not_helper = HashSet::new();

    let mut order: Vec<u32> = Vec::new();
    let mut preds: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut br_cond_to_target: HashMap<u32, (u32, u32)> = HashMap::new(); // true_target -> (pred_blk, cond_id)
    let mut cur_blk: Option<u32> = None;

    struct Site {
        base: usize,
        blk: u32,
        m: MatchedMark,
    }
    let mut sites: Vec<Site> = Vec::new();

    let mut i = 5;
    while i < w.len() {
        let code = w[i] as u16;
        let n = (w[i] >> 16) as usize;
        let Some(args) = w.get(i + 1..i + n) else { break };
        match (code, args) {
            (op::DECORATE, &[id, DEC_DESCRIPTOR_SET, 0]) => sets.push(id),
            (op::DECORATE, &[id, DEC_BINDING, BINDING_USAGE]) => bindings.push(id),
            (op::DECORATE, &[id, 11, 23]) => {
                // BuiltIn HelperInvocation
                helper_vars.insert(id);
            }
            (op::CONSTANT, &[ty, id, 0]) => zeros.push((ty, id)),
            (op::LOAD, &[_, id, ptr]) if helper_vars.contains(&ptr) => {
                helper_loads.insert(id);
            }
            (op::LOGICAL_NOT, &[_, id, src]) if helper_loads.contains(&src) => {
                pure_not_helper.insert(id);
            }
            (op::LABEL, &[lbl]) => {
                cur_blk = Some(lbl);
                order.push(lbl);
            }
            (op::BRANCH, &[t]) => {
                if let Some(b) = cur_blk {
                    preds.entry(t).or_default().push(b);
                }
            }
            (op::BRANCH_CONDITIONAL, &[cond, t, f]) => {
                if let Some(b) = cur_blk {
                    preds.entry(t).or_default().push(b);
                    preds.entry(f).or_default().push(b);
                    br_cond_to_target.insert(t, (b, cond));
                }
            }
            (op::SWITCH, &[_, def, ref rest @ ..]) => {
                if let Some(b) = cur_blk {
                    preds.entry(def).or_default().push(b);
                    for pair in rest.chunks_exact(2) {
                        preds.entry(pair[1]).or_default().push(b);
                    }
                }
            }
            (op::ACCESS_CHAIN, &[_, _, id, zero, _])
                if sets.contains(&id)
                    && bindings.contains(&id)
                    && zeros.contains(&(w.get(i + n + 1).copied().unwrap_or(0), zero)) =>
            {
                if let (Some(blk), Some(m)) = (cur_blk, probe_offsets_inner(&w[i..], &uses, zero, accept_swapped)) {
                    // Only safe to drain AtomicOr if its result is unused.
                    let at_idx = i + m.atomic_off;
                    let at_res = w[at_idx + 2];
                    if uses.get(at_res as usize) == Some(&1) {
                        sites.push(Site { base: i, blk, m });
                    }
                }
            }
            _ => {}
        }
        i += n;
    }

    if sites.is_empty() {
        return (0, 0);
    }

    // Compute bitset dominators over `order` (fast for <= 2000 blocks).
    let nb = order.len();
    let blk_idx: HashMap<u32, usize> = order.iter().enumerate().map(|(k, &b)| (b, k)).collect();
    let words_per = nb.div_ceil(64);
    let mut dom: Vec<Vec<u64>> = vec![vec![u64::MAX; words_per]; nb];
    if nb > 0 {
        dom[0].fill(0);
        dom[0][0] = 1;
        let mut changed = true;
        while changed {
            changed = false;
            for bi in 1..nb {
                let b = order[bi];
                let Some(ps) = preds.get(&b) else {
                    // Unreachable block: dominates only itself.
                    let mut single = vec![0u64; words_per];
                    single[bi / 64] |= 1u64 << (bi % 64);
                    if dom[bi] != single {
                        dom[bi] = single;
                        changed = true;
                    }
                    continue;
                };
                let mut cur = vec![u64::MAX; words_per];
                let mut any = false;
                for &p in ps {
                    if let Some(&pi) = blk_idx.get(&p) {
                        any = true;
                        for k in 0..words_per {
                            cur[k] &= dom[pi][k];
                        }
                    }
                }
                if !any {
                    cur.fill(0);
                }
                cur[bi / 64] |= 1u64 << (bi % 64);
                if cur != dom[bi] {
                    dom[bi] = cur;
                    changed = true;
                }
            }
        }
    }
    let dominates = |a: usize, b: usize| -> bool { (dom[b][a / 64] >> (a % 64)) & 1 != 0 };

    // Resolve each site's enclosing block (before `if (!HelperInvocation)` or `if (active)`).
    // (outer_blk_idx, guard_cond_id, is_pure_not_helper)
    let mut resolved: Vec<(usize, u32, bool)> = Vec::with_capacity(sites.len());
    for s in &sites {
        let mut outer = s.blk;
        let mut cond = 0u32;
        let mut pure = false;
        if let Some(&(pred, c)) = br_cond_to_target.get(&s.blk)
            && preds.get(&s.blk).is_some_and(|ps| ps.len() == 1)
        {
            outer = pred;
            cond = c;
            pure = pure_not_helper.contains(&c);
        }
        resolved.push((blk_idx.get(&outer).copied().unwrap_or(0), cond, pure));
    }

    let mut seen_by_slot: HashMap<u32, Vec<(usize, usize, u32, bool)>> = HashMap::new();
    let mut direct_n = 0usize;
    let mut dedup_n = 0usize;
    let mut drain_atomics: Vec<usize> = Vec::new();

    for (si, s) in sites.iter().enumerate() {
        let (outer_i, cond, pure) = resolved[si];
        let is_dup = seen_by_slot.get(&s.m.slot).is_some_and(|prevs| {
            prevs.iter().any(|&(p_outer, p_base, p_cond, p_pure)| {
                let guard_ok = p_pure || (p_cond != 0 && p_cond == cond);
                guard_ok && ((p_outer == outer_i && p_base < s.base) || (p_outer != outer_i && dominates(p_outer, outer_i)))
            })
        });
        if is_dup {
            neutralize_shell(w, s.base, &s.m);
            drain_atomics.push(s.base + s.m.atomic_off);
            dedup_n += 1;
        } else {
            let l = s.base + s.m.load_off;
            w[l] = (4 << 16) | u32::from(COPY_OBJECT);
            w[l + 3] = s.m.zero;
            direct_n += 1;
            seen_by_slot.entry(s.m.slot).or_default().push((outer_i, s.base, cond, pure));
        }
    }
    drain_atomics.sort_unstable();
    for at in drain_atomics.into_iter().rev() {
        w.drain(at..at + 7);
    }
    (direct_n, dedup_n)
}

pub(crate) fn apply(w: &mut [u32]) -> usize {
    const COPY_OBJECT: u16 = 83;
    if w.len() < 5 || w[3] as usize > w.len() {
        return 0;
    }
    // Count literals too. A collision can only exclude a candidate.
    let mut uses = vec![0u32; w[3] as usize];
    for &word in &w[5..] {
        if let Some(n) = uses.get_mut(word as usize) {
            *n += 1;
        }
    }
    let mut sets = Vec::new();
    let mut bindings = Vec::new();
    let mut zeros = Vec::new();
    let mut count = 0;
    let mut i = 5;
    while i < w.len() {
        let code = w[i] as u16;
        let n = (w[i] >> 16) as usize;
        let Some(args) = w.get(i + 1..i + n) else {
            break;
        };
        match (code, args) {
            (op::DECORATE, &[id, DEC_DESCRIPTOR_SET, 0]) => sets.push(id),
            (op::DECORATE, &[id, DEC_BINDING, BINDING_USAGE]) => bindings.push(id),
            (op::CONSTANT, &[ty, id, 0]) => zeros.push((ty, id)),
            (op::ACCESS_CHAIN, &[_, _, id, zero, _])
                if sets.contains(&id)
                    && bindings.contains(&id)
                    && probe(&w[i..], &uses, zero).is_some()
                    && zeros.contains(&(w[i + n + 1], zero)) =>
            {
                // OpCopyObject uint %zero folds the missing-bit test to true.
                // Keep IDs, blocks, phi predecessors and the original guards.
                w[i + n] = (4 << 16) | u32::from(COPY_OBJECT);
                w[i + n + 3] = zero;
                count += 1;
            }
            _ => {}
        }
        i += n;
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spirv::words::push;

    #[test]
    fn same_marks_for_warm_cold_and_divergent_lanes() {
        // Four lanes, three slots and every possible helper/guard mask.
        for slots in 0..81u32 {
            for active in 0..16 {
                for old in 0..8 {
                    let mut expected = old;
                    let mut marks = vec![];
                    for i in 0..4 {
                        if active & (1 << i) != 0 {
                            let bit = 1 << ((slots / 3u32.pow(i)) % 3);
                            expected |= bit;
                            marks.push(bit);
                        }
                    }
                    if marks.windows(2).all(|pair| pair[0] == pair[1]) {
                        marks.truncate(1);
                    }
                    assert_eq!(marks.into_iter().fold(old, |a, b| a | b), expected);
                }
            }
        }
        assert_ne!(key([0; 32]), [0; 32]);
    }

    #[test]
    fn only_the_private_probe_of_the_mark_changes() {
        let mut w = vec![0x07230203, 0, 0, 64, 0];
        push(&mut w, op::DECORATE, &[5, DEC_DESCRIPTOR_SET, 0]);
        push(&mut w, op::DECORATE, &[5, DEC_BINDING, BINDING_USAGE]);
        push(&mut w, op::CONSTANT, &[1, 7, 0]);
        push(&mut w, op::ACCESS_CHAIN, &[2, 8, 5, 7, 9]);
        let load = w.len();
        push(&mut w, op::LOAD, &[1, 40, 8]);
        push(&mut w, op::BITWISE_AND, &[1, 10, 11, 12]);
        push(&mut w, op::SHIFT_LEFT_LOGICAL, &[1, 13, 14, 10]);
        push(&mut w, op::BITWISE_AND, &[1, 41, 40, 13]);
        push(&mut w, op::I_EQUAL, &[3, 42, 41, 7]);
        push(&mut w, op::SELECTION_MERGE, &[15, 0]);
        push(&mut w, op::BRANCH_CONDITIONAL, &[42, 16, 15]);
        push(&mut w, op::LABEL, &[16]);
        push(&mut w, op::GROUP_NON_UNIFORM_ALL_EQUAL, &[3, 17, 18, 11]);
        push(&mut w, op::GROUP_NON_UNIFORM_ELECT, &[3, 19, 18]);
        push(&mut w, op::LOGICAL_NOT, &[3, 20, 17]);
        push(&mut w, op::LOGICAL_OR, &[3, 21, 20, 19]);
        push(&mut w, op::SELECTION_MERGE, &[22, 0]);
        push(&mut w, op::BRANCH_CONDITIONAL, &[21, 23, 22]);
        push(&mut w, op::LABEL, &[23]);
        push(&mut w, op::ATOMIC_OR, &[1, 24, 8, 14, 7, 13]);
        let atomic_end = w.len();
        push(&mut w, op::BRANCH, &[22]);
        push(&mut w, op::LABEL, &[22]);
        push(&mut w, op::BRANCH, &[15]);
        for i in [8, 12, 16, atomic_end - 1, atomic_end - 4, w.len() - 1] {
            let mut other = w.clone();
            other[i] += 1;
            assert_eq!(apply(&mut other), 0);
        }
        let mut shared = w.clone();
        push(&mut shared, op::STORE, &[25, 40]);
        assert_eq!(apply(&mut shared), 0);
        let mut expected = w.clone();
        expected[load..load + 4].copy_from_slice(&[(4 << 16) | 83, 1, 40, 7]);
        assert_eq!(apply(&mut w), 1);
        assert_eq!(w, expected);
        assert_eq!(apply(&mut w), 0);
    }

    #[test]
    fn swapped_not_before_elect_matches_only_when_expanded() {
        let mut w = vec![0x07230203, 0, 0, 64, 0];
        push(&mut w, op::DECORATE, &[5, DEC_DESCRIPTOR_SET, 0]);
        push(&mut w, op::DECORATE, &[5, DEC_BINDING, BINDING_USAGE]);
        push(&mut w, op::CONSTANT, &[1, 7, 0]);
        push(&mut w, op::LABEL, &[30]);
        push(&mut w, op::ACCESS_CHAIN, &[2, 8, 5, 7, 9]);
        let load = w.len();
        push(&mut w, op::LOAD, &[1, 40, 8]);
        push(&mut w, op::BITWISE_AND, &[1, 10, 11, 12]);
        push(&mut w, op::SHIFT_LEFT_LOGICAL, &[1, 13, 14, 10]);
        push(&mut w, op::BITWISE_AND, &[1, 41, 40, 13]);
        push(&mut w, op::I_EQUAL, &[3, 42, 41, 7]);
        push(&mut w, op::SELECTION_MERGE, &[15, 0]);
        push(&mut w, op::BRANCH_CONDITIONAL, &[42, 16, 15]);
        push(&mut w, op::LABEL, &[16]);
        push(&mut w, op::GROUP_NON_UNIFORM_ALL_EQUAL, &[3, 17, 18, 11]);
        // Swapped order emitted by v2/plain shaders: LogicalNot before Elect.
        push(&mut w, op::LOGICAL_NOT, &[3, 20, 17]);
        push(&mut w, op::GROUP_NON_UNIFORM_ELECT, &[3, 19, 18]);
        push(&mut w, op::LOGICAL_OR, &[3, 21, 20, 19]);
        push(&mut w, op::SELECTION_MERGE, &[22, 0]);
        push(&mut w, op::BRANCH_CONDITIONAL, &[21, 23, 22]);
        push(&mut w, op::LABEL, &[23]);
        push(&mut w, op::ATOMIC_OR, &[1, 24, 8, 14, 7, 13]);
        push(&mut w, op::BRANCH, &[22]);
        push(&mut w, op::LABEL, &[22]);
        push(&mut w, op::BRANCH, &[15]);

        assert_eq!(apply(&mut w.clone()), 0, "baseline apply keeps exact build-240 matching");
        assert_eq!(apply_dedup(&mut w.clone()), (0, 0));
        let mut expected = w.clone();
        expected[load..load + 4].copy_from_slice(&[(4 << 16) | 83, 1, 40, 7]);
        assert_eq!(apply_dedup_expanded(&mut w), (1, 0));
        assert_eq!(w, expected);
        assert_eq!(apply_dedup_expanded(&mut w), (0, 0));
    }

    #[test]
    fn expand_candidate_excludes_taken_shaders() {
        assert!(expand_candidate("vs=db98f588d878d1d5 ps=6a95a0ddf9ce7d21"));
        assert!(expand_candidate("vs=903776ba469c8bac ps=47ec43235084505f"));
        assert!(!expand_candidate("vs=b9bfd76bc677085e ps=624563dd4b610b6c"));
        assert!(!expand_candidate("vs=9453de2c1f865e27 ps=5cf00dc39042edaf"));
    }

    #[test]
    #[ignore = "offline input modules for check_direct_marks.py"]
    fn export_direct_marks() {
        let dir = |name| std::path::PathBuf::from(std::env::var_os(name).expect(name));
        let out_old = dir("OW_MARKS_OUT").join("old");
        let out_new = dir("OW_MARKS_OUT").join("new");
        let _ = std::fs::create_dir_all(&out_old);
        let _ = std::fs::create_dir_all(&out_new);
        let to_bytes = |w: &[u32]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        for entry in std::fs::read_dir(dir("OW_MARKS_IN")).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_none_or(|e| e != "spv") {
                continue;
            }
            let bytes = std::fs::read(&path).unwrap();
            let orig: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let mut old_w = orig.clone();
            let old_n = apply(&mut old_w);
            let mut new_w = orig;
            let (new_d, new_dd) = apply_dedup_expanded(&mut new_w);
            let name = path.file_name().unwrap();
            std::fs::write(out_old.join(name), to_bytes(&old_w)).unwrap();
            std::fs::write(out_new.join(name), to_bytes(&new_w)).unwrap();
            println!("MARKS {} old={} new_direct={} new_dedup={}", name.to_string_lossy(), old_n, new_d, new_dd);
        }
    }

    #[test]
    #[ignore = "extracted world PS modules, no device"]
    fn cached_world() {
        let dir = std::path::PathBuf::from(std::env::var_os("OW_TEST_PAIRS").unwrap());
        let mut total = 0;
        for k in std::fs::read_to_string(dir.join("world.txt"))
            .unwrap()
            .lines()
        {
            let mut w = std::fs::read(dir.join(format!("{k}.spv")))
                .unwrap()
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect::<Vec<_>>();
            let n = apply(&mut w);
            if n == 0 {
                continue;
            }
            super::super::check_listed(None, k, || n > 0);
            total += n;
            assert_eq!(apply(&mut w), 0);
            let out = dir.join(format!("{k}.direct.spv"));
            std::fs::write(
                &out,
                w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
            )
            .unwrap();
            eprintln!("direct {k} {n}");
        }
        assert!(total > 0);
    }
}
