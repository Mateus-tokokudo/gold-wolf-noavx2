//! Texel coordinates that are constants, but do not look it (`PLAIN_TEXELS`).
//!
//! The console packs two 16-bit coordinates into one register. Ours puts them in
//! with `OpBitFieldInsert` and takes them out again with `OpBitFieldUExtract`, also
//! where both are plain numbers. The driver of the RX 580 sees that the packed value
//! is the same in every lane, keeps it in a scalar register, and then takes its half
//! with an instruction that can only name vector registers there: the coordinate is
//! what the vector register of the same number has left over. So b55b3fe446eecaae
//! wrote three texels of a table of 5 x 1 to random places. Nearly always that was
//! outside of it. When it was not, brightness itself lay where a colour factor
//! belongs, for good, and the picture was white.
//!
//! Here such a coordinate becomes the constant it is.

use std::collections::HashMap;

const MAGIC: u32 = 0x0723_0203;
const NOP: u32 = 1 << 16;
const CONSTANT: u32 = 43;
const FUNCTION: u32 = 54;
const COMPOSITE_CONSTRUCT: u32 = 80;
const COPY_OBJECT: u32 = 83;
const IMAGE_FETCH: u32 = 95;
const IMAGE_READ: u32 = 98;
const IMAGE_WRITE: u32 = 99;
const BIT_FIELD_INSERT: u32 = 201;
const BIT_FIELD_U_EXTRACT: u32 = 203;

struct Module<'a> {
    words: &'a [u32],
    constants: HashMap<u32, u32>,
    /// Where a bit field instruction or a vector made of parts is.
    made: HashMap<u32, usize>,
}

fn low(value: u32, bits: u32) -> u32 {
    if bits >= 32 { value } else { value & ((1 << bits) - 1) }
}

impl Module<'_> {
    /// The value of `bits` bits of `id` from `from` on, if that is known.
    fn known(&self, id: u32, from: u32, bits: u32) -> Option<u32> {
        let end = from.checked_add(bits).filter(|&end| bits != 0 && end <= 32)?;
        let mut id = id;
        // As deep as there are instructions: each step goes to an earlier one.
        for _ in 0..self.made.len() + 1 {
            if let Some(&value) = self.constants.get(&id) {
                return Some(low(value >> from, bits));
            }
            let at = *self.made.get(&id)?;
            let number = |place: usize| self.constants.get(&self.words[at + place]).copied();
            match self.words[at] & 0xffff {
                BIT_FIELD_INSERT => {
                    let (offset, count) = (number(5)?, number(6)?);
                    if offset <= from && end <= offset.checked_add(count)? {
                        return self.known(self.words[at + 4], from - offset, bits);
                    }
                    if offset < end && from < offset.checked_add(count)? {
                        return None;
                    }
                    id = self.words[at + 3];
                }
                BIT_FIELD_U_EXTRACT if from == 0 => {
                    let (offset, count) = (number(4)?, number(5)?);
                    let value = self.known(self.words[at + 3], offset, count.min(bits))?;
                    return Some(value);
                }
                _ => return None,
            }
        }
        None
    }
}

/// How many extracts are constants now.
pub(crate) fn plain_texels(words: &mut Vec<u32>) -> usize {
    if words.len() < 5 || words[0] != MAGIC {
        return 0;
    }
    let mut module = Module { words, constants: HashMap::new(), made: HashMap::new() };
    let (mut coordinates, mut functions, mut at) = (Vec::new(), None, 5);
    while let Some(&word) = words.get(at) {
        let (op, len) = (word & 0xffff, (word >> 16) as usize);
        if len == 0 || at + len > words.len() {
            return 0;
        }
        match (op, len) {
            (CONSTANT, 4) => {
                module.constants.insert(words[at + 2], words[at + 3]);
            }
            (BIT_FIELD_INSERT, 7) | (BIT_FIELD_U_EXTRACT, 6) | (COMPOSITE_CONSTRUCT, 4..) => {
                module.made.insert(words[at + 2], at);
            }
            (IMAGE_WRITE, 4..) => coordinates.push(words[at + 2]),
            (IMAGE_READ | IMAGE_FETCH, 5..) => coordinates.push(words[at + 4]),
            (FUNCTION, _) if functions.is_none() => functions = Some(at),
            _ => {}
        }
        at += len;
    }
    let Some(functions) = functions else { return 0 };
    let mut plain: Vec<(usize, u32)> = Vec::new();
    for id in coordinates {
        let Some(&at) = module.made.get(&id) else { continue };
        let parts = match words[at] & 0xffff {
            COMPOSITE_CONSTRUCT => words[at + 3..at + (words[at] >> 16) as usize].to_vec(),
            _ => vec![id],
        };
        for part in parts {
            if let Some(&at) = module.made.get(&part)
                && words[at] & 0xffff == BIT_FIELD_U_EXTRACT
                && let Some(value) = module.known(part, 0, 32)
            {
                plain.push((at, value));
            }
        }
    }
    plain.sort_unstable();
    plain.dedup();
    if plain.is_empty() {
        return 0;
    }
    // By type and value: those there are, and the new ones in front of the code.
    let mut there: HashMap<(u32, u32), u32> = HashMap::new();
    let mut at = 5;
    while at < functions {
        if words[at] == 4 << 16 | CONSTANT {
            there.entry((words[at + 1], words[at + 3])).or_insert(words[at + 2]);
        }
        at += (words[at] >> 16) as usize;
    }
    let (mut bound, mut new) = (words[3], Vec::new());
    for &(at, value) in &plain {
        let kind = words[at + 1];
        let id = *there.entry((kind, value)).or_insert_with(|| {
            new.extend([4 << 16 | CONSTANT, kind, bound, value]);
            bound += 1;
            bound - 1
        });
        words[at] = 4 << 16 | COPY_OBJECT;
        words[at + 3..at + 6].copy_from_slice(&[id, NOP, NOP]);
    }
    words[3] = bound;
    words.splice(functions..functions, new);
    plain.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    const UINT: u32 = 1;
    const V2: u32 = 2;

    fn op(op: u32, rest: &[u32]) -> Vec<u32> {
        [&[(rest.len() as u32 + 1) << 16 | op], rest].concat()
    }

    /// Constants 10 + n of the values given, then `code` in a function.
    fn module(values: &[u32], code: &[Vec<u32>]) -> Vec<u32> {
        let mut words = vec![MAGIC, 0x0001_0600, 0, 100, 0];
        words.extend(op(21, &[UINT, 32, 0]));
        words.extend(op(23, &[V2, UINT, 2]));
        values.iter().enumerate().for_each(|(n, &value)| words.extend(op(CONSTANT, &[UINT, 10 + n as u32, value])));
        words.extend(op(FUNCTION, &[90, 91, 0, 92]));
        code.iter().for_each(|code| words.extend(code));
        words.extend(op(56, &[]));
        words
    }

    /// x and y of the write, as constants.
    fn written(words: &[u32]) -> Vec<Option<u32>> {
        let (mut at, mut constants, mut copies, mut vectors, mut out) = (5, HashMap::new(), HashMap::new(), HashMap::new(), Vec::new());
        while at < words.len() {
            let len = (words[at] >> 16) as usize;
            let w = &words[at..at + len];
            match w[0] & 0xffff {
                CONSTANT => { constants.insert(w[2], w[3]); }
                COPY_OBJECT => { copies.insert(w[2], w[3]); }
                COMPOSITE_CONSTRUCT => { vectors.insert(w[2], w[3..].to_vec()); }
                IMAGE_WRITE => out.extend(vectors[&w[2]].iter().map(|id| constants.get(copies.get(id).unwrap_or(id)).copied())),
                _ => {}
            }
            at += len;
        }
        out
    }

    /// As in b55b3fe4: 2 and 0 go into the halves of a value only the run knows (70).
    #[test]
    fn halves_put_in_and_taken_out_are_plain() {
        let halves = |x: u32| vec![
            op(BIT_FIELD_U_EXTRACT, &[UINT, 50, x, 11, 12]),
            op(BIT_FIELD_INSERT, &[UINT, 51, 70, 50, 11, 12]),
            op(BIT_FIELD_U_EXTRACT, &[UINT, 52, x, 12, 12]),
            op(BIT_FIELD_INSERT, &[UINT, 53, 51, 52, 12, 12]),
            op(BIT_FIELD_U_EXTRACT, &[UINT, 54, 53, 11, 12]),
            op(BIT_FIELD_U_EXTRACT, &[UINT, 55, 53, 12, 12]),
            op(COMPOSITE_CONSTRUCT, &[V2, 56, 54, 55]),
            op(IMAGE_WRITE, &[71, 56, 72]),
        ];
        // 10: 2, 11: 0, 12: 16.
        let mut words = module(&[2, 0, 16], &halves(10));
        let before = words.len();
        assert_eq!(written(&words), [None, None]);
        assert_eq!(plain_texels(&mut words), 2);
        assert_eq!(written(&words), [Some(2), Some(0)]);
        assert_eq!(words.len(), before, "both numbers were there");
        assert_eq!(plain_texels(&mut words), 0, "once is enough");
        // 0x0005_0007 has halves no constant is there for.
        let mut words = module(&[0x0005_0007, 0, 16], &halves(10));
        assert_eq!(plain_texels(&mut words), 2);
        assert_eq!(written(&words), [Some(7), Some(5)]);
        assert_eq!(words[3], 102);
        // Halves only the run knows stay as they are.
        let mut words = module(&[2, 0, 16], &halves(73));
        let same = words.clone();
        assert_eq!(plain_texels(&mut words), 0);
        assert_eq!(words, same);
    }

    /// The bits of what is known are those of the instructions, wherever they lie.
    #[test]
    fn known_bits_are_right() {
        let mut x = 0x1234_5678_9abc_def1_u64;
        let mut next = |n: u32| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 20) as u32 % n
        };
        let (mut told, mut silent) = (0, 0);
        for _ in 0..4000 {
            let values: Vec<u32> = (0..33).chain([next(u32::MAX), next(u32::MAX), next(u32::MAX)]).collect();
            // 70 is unknown to the pass; here it is this.
            let hidden = next(u32::MAX);
            let mut is: HashMap<u32, u32> = values.iter().enumerate().map(|(n, &v)| (10 + n as u32, v)).collect();
            is.insert(70, hidden);
            let mut ids = vec![43, 44, 45, 70];
            let mut code = Vec::new();
            for id in 100..106 {
                let (offset, a) = (next(32), ids[next(ids.len() as u32) as usize]);
                let count = next(33 - offset);
                if next(2) == 0 {
                    let b = ids[next(ids.len() as u32) as usize];
                    let mask = if count == 32 { u32::MAX } else { (1 << count) - 1 } << offset;
                    is.insert(id, is[&a] & !mask | is[&b] << offset & mask);
                    code.push(op(BIT_FIELD_INSERT, &[UINT, id, a, b, 10 + offset, 10 + count]));
                } else {
                    is.insert(id, low(is[&a] >> offset, count));
                    code.push(op(BIT_FIELD_U_EXTRACT, &[UINT, id, a, 10 + offset, 10 + count]));
                }
                ids.push(id);
            }
            code.push(op(COMPOSITE_CONSTRUCT, &[V2, 120, 104, 105]));
            code.push(op(IMAGE_WRITE, &[71, 120, 72]));
            let mut words = module(&values, &code);
            words[3] = 200;
            plain_texels(&mut words);
            for (n, value) in written(&words).into_iter().enumerate() {
                match value {
                    Some(value) => {
                        assert_eq!(value, is[&(104 + n as u32)]);
                        told += 1;
                    }
                    None => silent += 1,
                }
            }
        }
        assert!(told > 500 && silent > 500, "{told} known, {silent} not");
    }
}
