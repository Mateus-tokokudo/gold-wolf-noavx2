//! Forward a known 16-bit integer through an emulated packed register.
//! Keep both floating point conversions. Even a NaN payload is whatever
//! the original PackHalf2x16 / UnpackHalf2x16 produced, never a recomputed float.
use crate::spirv::words::{op, push};
use std::collections::{HashMap, HashSet};

const OP_NAME: u16 = 5;
const OP_MEMBER_NAME: u16 = 6;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const COPY: u16 = 83;
const OP_DECORATE_ID: u16 = 332;
const OP_DECORATE_STRING: u16 = 5632;
const PACK_HALF: u32 = 58;
const UNPACK_HALF: u32 = 62;

pub(in crate::direct) fn candidate(name: &str) -> bool {
    static KEYS: std::sync::OnceLock<HashSet<&str>> = std::sync::OnceLock::new();
    let keys = KEYS.get_or_init(|| include_str!("packed_fields.txt").lines().collect());
    let key = name.split_once(" ps=").map_or(name, |(_, ps)| ps);
    !name.starts_with("vs=9453de2c1f865e27 ") && keys.contains(key)
}

#[derive(Default)]
struct Facts {
    uint: Option<u32>,
    float: Option<u32>,
    glsl: Option<u32>,
    offsets: HashMap<u32, usize>,
    zero_u: HashSet<u32>,
    zero_f: HashSet<u32>,
    ends_zero: HashSet<u32>,
    // An entry means the entire u32 is this low half, zero extended.
    narrow: HashMap<u32, u32>,
    // For a packed register, independent zero-extended sources for its halves.
    halves: HashMap<u32, [Option<u32>; 2]>,
    decorated: HashSet<u32>,
    // Undecorated UnpackHalf2x16 results whose ONLY consumer anywhere in the
    // module is `OpCompositeExtract %float _ %u 0` (so bits 16..31 are dead).
    unpack_lo_only: HashSet<u32>,
}

enum Action {
    Keep,
    Copy(u32),
    UnpackArg(u32),
}

impl Facts {
    fn observe(&mut self, code: u16, args: &[u32]) -> Action {
        match (code, args) {
            (op::TYPE_INT, &[id, 32, 0]) => self.uint = Some(id),
            (op::TYPE_FLOAT, &[id, 32]) => self.float = Some(id),
            (op::EXT_INST_IMPORT, &[id, 0x4c534c47, 0x6474732e, 0x3035342e, 0]) => self.glsl = Some(id),
            (op::DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING, [id, ..]) => {
                self.decorated.insert(*id);
            }
            (_, [_, id, ..]) if self.decorated.contains(id) => (),
            (op::CONSTANT, &[ty, id, n]) if Some(ty) == self.uint => {
                if n == 0 || n == 16 { self.offsets.insert(id, (n / 16) as usize); }
                if n == 0 { self.zero_u.insert(id); }
                if n <= 65535 { self.narrow.insert(id, id); }
            }
            (op::CONSTANT, &[ty, id, 0]) if Some(ty) == self.float => { self.zero_f.insert(id); }
            (op::COMPOSITE_CONSTRUCT, &[_, id, _, hi]) if self.zero_f.contains(&hi) => {
                self.ends_zero.insert(id);
            }
            (COPY, &[ty, id, src]) if Some(ty) == self.uint => {
                if let Some(&root) = self.narrow.get(&src) {
                    self.narrow.insert(id, root);
                }
                if let Some(&parts) = self.halves.get(&src) {
                    self.halves.insert(id, parts);
                }
            }
            (op::EXT_INST, &[ty, id, set, PACK_HALF, pair])
                if Some(ty) == self.uint && Some(set) == self.glsl && self.ends_zero.contains(&pair) =>
            {
                self.narrow.insert(id, id);
            }
            (op::EXT_INST, &[_, id, set, UNPACK_HALF, src_u])
                if Some(set) == self.glsl && self.unpack_lo_only.contains(&id) =>
            {
                let lo = self.halves.get(&src_u).and_then(|p| p[0])
                    .or_else(|| self.narrow.get(&src_u).copied());
                if let Some(lo) = lo.filter(|&lo| lo != src_u) {
                    return Action::UnpackArg(lo);
                }
            }
            (op::BIT_FIELD_INSERT, &[ty, id, base, value, offset, count])
                if Some(ty) == self.uint && self.offsets.get(&count) == Some(&1) =>
            {
                let Some(&lane) = self.offsets.get(&offset) else { return Action::Keep };
                let mut parts = self.halves.get(&base).copied()
                    .unwrap_or([self.narrow.get(&base).copied(), None]);
                parts[lane] = self.narrow.get(&value).copied();
                self.halves.insert(id, parts);
                if (lane == 0 && self.narrow.contains_key(&base))
                    || (lane == 1 && self.zero_u.contains(&value))
                {
                    self.narrow.insert(id, parts[0].unwrap_or(id));
                    if let Some(src) = parts[0] {
                        return Action::Copy(src);
                    }
                }
            }
            (op::BIT_FIELD_U_EXTRACT, &[ty, id, base, offset, count])
                if Some(ty) == self.uint && self.offsets.get(&count) == Some(&1) =>
            {
                let Some(&lane) = self.offsets.get(&offset) else { return Action::Keep };
                let source = self.halves.get(&base).map_or_else(
                    || if lane == 0 { self.narrow.get(&base).copied() } else { None },
                    |pair| pair[lane],
                );
                self.narrow.insert(id, source.unwrap_or(id));
                if let Some(src) = source {
                    return Action::Copy(src);
                }
            }
            _ => (),
        }
        Action::Keep
    }
}

/// First scan: validate instruction framing, bail on group decorations, and
/// collect undecorated `UnpackHalf2x16` results whose only uses in the entire
/// module are `OpCompositeExtract _ _ %u 0`.
fn find_lo_only_unpacks(words: &[u32]) -> Option<HashSet<u32>> {
    let mut glsl = None;
    let mut decorated = HashSet::new();
    let mut unpack_def_idx: HashMap<u32, usize> = HashMap::new();
    let mut tail = &words[5..];
    let mut idx = 0usize;
    while let Some(&header) = tail.first() {
        let len = (header >> 16) as usize;
        if len == 0 || len > tail.len() { return None; }
        let code = header as u16;
        // Group decorations could change the precision of an inferred value.
        if matches!(code, 73..=75) { return None; }
        let args = &tail[1..len];
        match (code, args) {
            (op::EXT_INST_IMPORT, &[id, 0x4c534c47, 0x6474732e, 0x3035342e, 0]) => glsl = Some(id),
            (op::DECORATE | OP_DECORATE_ID | OP_DECORATE_STRING, [id, ..]) => {
                decorated.insert(*id);
            }
            (op::EXT_INST, &[_, id, set, UNPACK_HALF, _])
                if Some(set) == glsl && !decorated.contains(&id) =>
            {
                unpack_def_idx.insert(id, idx);
            }
            _ => (),
        }
        tail = &tail[len..];
        idx += 1;
    }
    if unpack_def_idx.is_empty() {
        return Some(HashSet::new());
    }
    let mut extract0 = HashSet::new();
    let mut disqualified = HashSet::new();
    let mut tail = &words[5..];
    let mut idx = 0usize;
    while let Some(&header) = tail.first() {
        let len = (header >> 16) as usize;
        let code = header as u16;
        let args = &tail[1..len];
        if code == OP_COMPOSITE_EXTRACT
            && let &[_, _, composite, 0] = args
            && unpack_def_idx.contains_key(&composite)
        {
            extract0.insert(composite);
        } else if !matches!(code, OP_NAME | OP_MEMBER_NAME) {
            for (pos, &word) in args.iter().enumerate() {
                if let Some(&def_idx) = unpack_def_idx.get(&word)
                    && !(idx == def_idx && pos == 1)
                {
                    disqualified.insert(word);
                }
            }
        }
        tail = &tail[len..];
        idx += 1;
    }
    Some(extract0.difference(&disqualified).copied().collect())
}

/// Preserve result IDs so that literals, decorations, masks and control flow
/// never need rewriting. Leave unused producers to the pipeline compiler.
pub(in crate::direct) fn forward(words: &mut Vec<u32>) -> usize {
    if words.first() != Some(&0x0723_0203) || words.len() < 5 { return 0; }
    let Some(unpack_lo_only) = find_lo_only_unpacks(words) else { return 0 };
    let mut facts = Facts { unpack_lo_only, ..Default::default() };
    let mut next = Vec::with_capacity(words.len());
    next.extend_from_slice(&words[..5]);
    let mut tail = &words[5..];
    let mut count = 0;
    while let Some(&header) = tail.first() {
        let len = (header >> 16) as usize;
        let inst = &tail[..len];
        match facts.observe(header as u16, &inst[1..]) {
            Action::Copy(src) => {
                push(&mut next, COPY, &[inst[1], inst[2], src]);
                count += 1;
            }
            Action::UnpackArg(lo) => {
                next.extend_from_slice(&[inst[0], inst[1], inst[2], inst[3], inst[4], lo]);
                count += 1;
            }
            Action::Keep => next.extend_from_slice(inst),
        }
        tail = &tail[len..];
    }
    if count != 0 { *words = next; }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    fn start() -> Vec<u32> {
        let mut words = vec![0x0723_0203, 0x10500, 0, 100, 0];
        push(&mut words, op::TYPE_INT, &[1, 32, 0]);
        push(&mut words, op::CONSTANT, &[1, 2, 0]);
        push(&mut words, op::CONSTANT, &[1, 3, 16]);
        push(&mut words, op::CONSTANT, &[1, 4, 65535]);
        words
    }

    #[test]
    fn last_writer_per_half_and_unknown_upper_bits() {
        let mut words = start();
        push(&mut words, op::BIT_FIELD_INSERT, &[1, 10, 9, 4, 3, 3]);
        push(&mut words, op::BIT_FIELD_INSERT, &[1, 11, 10, 3, 2, 3]);
        push(&mut words, op::BIT_FIELD_U_EXTRACT, &[1, 12, 11, 2, 3]);
        push(&mut words, op::BIT_FIELD_U_EXTRACT, &[1, 13, 11, 3, 3]);
        // An unknown low half invalidates the old low source, not the high one.
        push(&mut words, op::BIT_FIELD_INSERT, &[1, 14, 11, 8, 2, 3]);
        push(&mut words, op::BIT_FIELD_U_EXTRACT, &[1, 15, 14, 2, 3]);
        push(&mut words, op::BIT_FIELD_U_EXTRACT, &[1, 16, 14, 3, 3]);
        assert_eq!(forward(&mut words), 3);
        let copy = (4 << 16) | u32::from(COPY);
        for (id, src) in [(12, 3), (13, 4), (16, 4)] {
            assert!(words.windows(4).any(|w| w == [copy, 1, id, src]));
        }
    }

    #[test]
    fn only_positive_zero_in_the_high_component() {
        for hi in [0, 0x8000_0000, 1, 0x7fc0_0000, 0x3f80_0000] {
            let mut words = start();
            push(&mut words, op::TYPE_FLOAT, &[5, 32]);
            push(&mut words, op::CONSTANT, &[5, 6, hi]);
            push(&mut words, op::EXT_INST_IMPORT, &[7, 0x4c534c47, 0x6474732e, 0x3035342e, 0]);
            push(&mut words, op::COMPOSITE_CONSTRUCT, &[8, 9, 20, 6]);
            push(&mut words, op::EXT_INST, &[1, 10, 7, PACK_HALF, 9]);
            push(&mut words, op::BIT_FIELD_INSERT, &[1, 11, 2, 10, 2, 3]);
            let mut old = words.clone();
            assert_eq!(forward(&mut words), usize::from(hi == 0));
            if hi == 0 {
                old.truncate(old.len() - 7);
                push(&mut old, COPY, &[1, 11, 10]);
            }
            assert_eq!(words, old);
        }
    }

    #[test]
    fn unpack_half_forwards_only_when_lane_zero_is_sole_use() {
        let mut words = start();
        push(&mut words, op::TYPE_FLOAT, &[5, 32]);
        push(&mut words, op::CONSTANT, &[5, 6, 0]);
        push(&mut words, op::EXT_INST_IMPORT, &[7, 0x4c534c47, 0x6474732e, 0x3035342e, 0]);
        push(&mut words, op::COMPOSITE_CONSTRUCT, &[8, 9, 20, 6]);
        push(&mut words, op::EXT_INST, &[1, 10, 7, PACK_HALF, 9]);
        // %11 inserts %10 into low 16 bits of unknown %30 (high 16 bits live).
        push(&mut words, op::BIT_FIELD_INSERT, &[1, 11, 30, 10, 2, 3]);
        // %12 unpacks %11 and ONLY lane 0 is extracted -> safe to forward to %10.
        push(&mut words, op::EXT_INST, &[8, 12, 7, UNPACK_HALF, 11]);
        push(&mut words, OP_COMPOSITE_EXTRACT, &[5, 13, 12, 0]);
        // %14 unpacks %11 and lane 1 is also extracted -> MUST stay %11.
        push(&mut words, op::EXT_INST, &[8, 14, 7, UNPACK_HALF, 11]);
        push(&mut words, OP_COMPOSITE_EXTRACT, &[5, 15, 14, 0]);
        push(&mut words, OP_COMPOSITE_EXTRACT, &[5, 16, 14, 1]);
        assert_eq!(forward(&mut words), 1);
        let ext_hdr = (6 << 16) | u32::from(op::EXT_INST);
        assert!(words.windows(6).any(|w| w == [ext_hdr, 8, 12, 7, UNPACK_HALF, 10]));
        assert!(words.windows(6).any(|w| w == [ext_hdr, 8, 14, 7, UNPACK_HALF, 11]));
    }

    #[test]
    fn zero_high_half_insert_and_copy_object_propagate() {
        let mut words = start();
        // %10 = BitFieldInsert(%unknown=30, %4=65535, offset=0, count=16) -> halves=[Some(4), None]
        push(&mut words, op::BIT_FIELD_INSERT, &[1, 10, 30, 4, 2, 3]);
        // %11 = BitFieldInsert(%10, %2=0, offset=16, count=16) -> high half 0, low half 4 -> Copy(4)
        push(&mut words, op::BIT_FIELD_INSERT, &[1, 11, 10, 2, 3, 3]);
        // %12 = CopyObject(%11) -> inherits narrow=4
        push(&mut words, COPY, &[1, 12, 11]);
        // %13 = BitFieldUExtract(%12, 0, 16) -> Copy(4)
        push(&mut words, op::BIT_FIELD_U_EXTRACT, &[1, 13, 12, 2, 3]);
        assert_eq!(forward(&mut words), 2);
        let copy = (4 << 16) | u32::from(COPY);
        assert!(words.windows(4).any(|w| w == [copy, 1, 11, 4]));
        assert!(words.windows(4).any(|w| w == [copy, 1, 13, 4]));
    }

    #[test]
    fn reject_dynamic_width_decorations_and_truncated_modules() {
        let mut words = start();
        push(&mut words, op::DECORATE, &[12, 0]);
        push(&mut words, op::BIT_FIELD_INSERT, &[1, 10, 2, 4, 2, 9]);
        push(&mut words, op::BIT_FIELD_U_EXTRACT, &[1, 11, 4, 9, 3]);
        push(&mut words, op::BIT_FIELD_U_EXTRACT, &[1, 12, 4, 2, 3]);
        let mut old = words.clone();
        assert_eq!(forward(&mut words), 0);
        assert_eq!(words, old);
        push(&mut old, op::BIT_FIELD_INSERT, &[1, 13, 2, 4, 2, 3]);
        old.push(0);
        words = old.clone();
        assert_eq!(forward(&mut words), 0);
        assert_eq!(words, old);
    }

    #[test]
    fn candidate_excludes_lamp_lines_vs() {
        assert!(candidate("vs=45f081396c2c59ba ps=59b1ba494f18c894"));
        assert!(!candidate("vs=9453de2c1f865e27 ps=59b1ba494f18c894"));
        assert!(candidate("ae2d46a1010e2f4b"));
        assert!(!candidate("624563dd4b610b6c"));
        assert!(!candidate("5cf00dc39042edaf"));
    }

    #[test]
    #[ignore = "offline input modules for check_packed_fields.py"]
    fn export_fields() {
        let dir = std::path::PathBuf::from(std::env::var_os("OW_FIELDS").unwrap());
        for item in std::fs::read_dir(&dir).unwrap() {
            let path = item.unwrap().path();
            if path.extension().is_none_or(|ext| ext != "spv") { continue; }
            let raw = std::fs::read(&path).unwrap();
            let mut words: Vec<_> = raw.chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
            let changed = forward(&mut words);
            assert!(changed > 0, "{}", path.display());
            let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
            std::fs::write(path.with_extension("new"), bytes).unwrap();
        }
    }
}
