//! `(high + carry) & 0xffff` as `(high & 0xffff) + carry`.
//!
//! The high half of an address in two registers is an add that takes the
//! carry of the low half, and the translation keeps 16 bits of it. AMD's
//! compiler for GCN 4 folds such a mask of 8 or 16 bits into the add
//! (`v_addc_u32` with a `WORD_0` source or result) and then drops the add when
//! nothing else reads it: the shader goes on with whatever the register held,
//! and the rays read their hits at another address. Seen in its code and
//! measured on an RX 580 (2026-12-30); masks of 17 bits and more are safe, and
//! so is a mask in front of the add.
//!
//! Both are the same as long as the sum fits the mask, which holds for the
//! high half of an address. Anything else keeps its exact value with one
//! compare more.
use crate::picture::{emit, instructions};
use std::collections::{HashMap, HashSet};

const VECTOR_PAIR: u16 = 80; // OpCompositeConstruct
const EXTRACT: u16 = 81;
const BITCAST: u16 = 124;
const I_ADD: u16 = 128;
const ADD_CARRY: u16 = 149;
const SELECT: u16 = 169;
const EQUAL: u16 = 170;
const AND: u16 = 199;

#[derive(Default)]
struct Sums {
    constants: HashMap<u32, u32>,
    /// Adds by result: whether it is a pair with the carry out, the operands.
    adds: HashMap<u32, (bool, u32, u32)>,
    /// The first part of a pair, by result.
    firsts: HashMap<u32, u32>,
    selects: HashMap<u32, [u32; 3]>,
}

impl Sums {
    /// Whether `x` is a condition as 1 or 0.
    fn bit(&self, x: u32) -> bool {
        self.selects.get(&x).is_some_and(|s| {
            self.constants.get(&s[1]) == Some(&1) && self.constants.get(&s[2]) == Some(&0)
        })
    }

    /// `x` as what a carry is added to, and the carry.
    fn sum(&self, x: u32) -> Option<(u32, u32)> {
        let first = self.firsts.get(&x);
        let &(pair, a, b) = self.adds.get(first.unwrap_or(&x))?;
        if pair != first.is_some() {
            None
        } else if self.bit(b) {
            Some((a, b))
        } else {
            self.bit(a).then_some((b, a))
        }
    }

    /// Whether `x` is such a sum or a choice between values with one.
    fn holds(&self, x: u32, depth: u32) -> bool {
        self.sum(x).is_some()
            || depth < 5
                && !self.bit(x)
                && self.selects.get(&x).is_some_and(|s| self.holds(s[1], depth + 1) || self.holds(s[2], depth + 1))
    }
}

struct Writer {
    out: Vec<u32>,
    bound: u32,
    uint: u32,
}

impl Writer {
    fn fresh(&mut self) -> u32 {
        self.bound += 1;
        self.bound - 1
    }

    /// `x & mask` as `result`, with the mask in front of each carry.
    fn masked(&mut self, sums: &Sums, x: u32, mask: u32, result: u32) {
        let uint = self.uint;
        if let Some((high, carry)) = sums.sum(x) {
            let kept = self.fresh();
            emit(&mut self.out, AND.into(), &[uint, kept, high, mask]);
            emit(&mut self.out, I_ADD.into(), &[uint, result, kept, carry]);
        } else if sums.holds(x, 0) {
            let [condition, a, b] = sums.selects[&x];
            let (p, q) = (self.fresh(), self.fresh());
            self.masked(sums, a, mask, p);
            self.masked(sums, b, mask, q);
            emit(&mut self.out, SELECT.into(), &[uint, result, condition, p, q]);
        } else {
            emit(&mut self.out, AND.into(), &[uint, result, x, mask]);
        }
    }
}

/// Moves every mask of 8 or 16 bits on a sum with a carry in front of the
/// carry. Returns how many there were; a module without one stays as it is.
pub(crate) fn before_carry(w: &mut Vec<u32>) -> usize {
    if w.len() < 5 {
        return 0;
    }
    let (mut uint, mut boolean) = (0, 0);
    let mut wide = HashSet::new();
    let mut sums = Sums::default();
    for a in instructions(w) {
        match a[0] as u16 {
            20 => boolean = a[1],
            21 if a[2..] == [32, 0] => uint = a[1],
            21 if a[2] == 64 => {
                wide.insert(a[1]);
            }
            43 if a.len() == 4 => {
                sums.constants.insert(a[2], a[3]);
            }
            EXTRACT if a.len() == 5 && a[4] == 0 => {
                sums.firsts.insert(a[2], a[3]);
            }
            op @ (I_ADD | ADD_CARRY) => {
                sums.adds.insert(a[2], (op == ADD_CARRY, a[3], a[4]));
            }
            SELECT => {
                sums.selects.insert(a[2], [a[3], a[4], a[5]]);
            }
            _ => {}
        }
    }
    let narrow = |id: &u32| matches!(sums.constants.get(id), Some(0xFF | 0xFFFF));
    let mut masks = HashMap::new();
    for a in instructions(w) {
        if a[0] as u16 == AND && a[1] == uint {
            let (x, mask) = if narrow(&a[4]) { (a[3], a[4]) } else { (a[4], a[3]) };
            if narrow(&mask) && sums.holds(x, 0) {
                masks.insert(a[2], (x, mask));
            }
        }
    }
    if masks.is_empty() {
        return 0;
    }
    // Where the value is read as anything but the high half of a 64-bit
    // number, the sum may run past the mask.
    let mut plain = HashSet::new();
    let mut pairs = HashMap::new();
    for a in instructions(w).skip_while(|a| a[0] as u16 != 54) {
        let op = a[0] as u16;
        let high = op == VECTOR_PAIR && a.len() == 5 && masks.contains_key(&a[4]);
        if high {
            pairs.insert(a[2], a[4]);
        }
        for (k, id) in a.iter().enumerate().skip(1) {
            if op == AND && k == 2 || high && k == 4 || op == VECTOR_PAIR && k == 2 {
                continue;
            }
            if masks.contains_key(id) {
                plain.insert(*id);
            } else if let Some(high) = pairs.get(id).filter(|_| op != BITCAST || !wide.contains(&a[1])) {
                plain.insert(*high);
            }
        }
    }
    let mut to = Writer { out: w[..5].to_vec(), bound: w[3], uint };
    let mut limits = HashMap::new();
    let mut constants = Vec::new();
    let mut functions = 0;
    let mut order: Vec<_> = plain.iter().filter_map(|id| masks.get(id)).map(|m| m.1).collect();
    order.sort_unstable();
    for mask in order {
        limits.entry(mask).or_insert_with(|| {
            let (over, zero) = (to.fresh(), to.fresh());
            emit(&mut constants, 43, &[uint, over, sums.constants[&mask] + 1]);
            emit(&mut constants, 43, &[uint, zero, 0]);
            (over, zero)
        });
    }
    for a in instructions(w) {
        if functions == 0 && a[0] as u16 == 54 {
            functions = to.out.len();
        }
        match masks.get(a.get(2).unwrap_or(&0)).filter(|_| a[0] as u16 == AND) {
            None => to.out.extend_from_slice(a),
            Some(&(x, mask)) if !plain.contains(&a[2]) => to.masked(&sums, x, mask, a[2]),
            Some(&(x, mask)) => exact(&mut to, &sums, x, mask, a[2], boolean, limits[&mask]),
        }
    }
    to.out.splice(functions..functions, constants);
    to.out[3] = to.bound;
    *w = to.out;
    masks.len()
}

/// `x & mask` where the sum may run over the mask: then it is 0.
fn exact(to: &mut Writer, sums: &Sums, x: u32, mask: u32, result: u32, boolean: u32, (over, zero): (u32, u32)) {
    let (sum, is_over) = (to.fresh(), to.fresh());
    to.masked(sums, x, mask, sum);
    emit(&mut to.out, EQUAL.into(), &[boolean, is_over, sum, over]);
    emit(&mut to.out, SELECT.into(), &[to.uint, result, is_over, zero, sum]);
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAIN: u32 = 54;
    /// One of the ways a program may hold the sum, and read the masked value.
    struct Form {
        mask: u32,
        pair: bool,
        swapped: bool,
        choice: bool,
        address: bool,
    }

    /// `[high, carry, other, pick]` are ids 20 to 23, the masked value is 40.
    fn module(f: &Form) -> Vec<u32> {
        let mut w = vec![0x0723_0203, 0x0001_0500, 0, 60, 0];
        let mut op = |op: u32, args: &[u32]| emit(&mut w, op, args);
        op(20, &[1]);
        op(21, &[2, 32, 0]);
        op(21, &[3, 64, 0]);
        op(23, &[4, 2, 2]);
        op(30, &[5, 2, 2]);
        op(43, &[2, 10, 0]);
        op(43, &[2, 11, 1]);
        op(43, &[2, 12, f.mask]);
        op(MAIN, &[2, 13, 0, 14]);
        op(171, &[1, 24, 21, 10]);
        op(171, &[1, 25, 23, 10]);
        op(SELECT.into(), &[2, 26, 24, 11, 10]);
        let (a, b) = if f.swapped { (26, 20) } else { (20, 26) };
        if f.pair {
            op(ADD_CARRY.into(), &[5, 27, a, b]);
            op(EXTRACT.into(), &[2, 28, 27, 0]);
        } else {
            op(I_ADD.into(), &[2, 28, a, b]);
        }
        let x = if f.choice {
            op(SELECT.into(), &[2, 29, 25, 28, 22]);
            29
        } else {
            28
        };
        op(AND.into(), &if f.swapped { [2, 40, 12, x] } else { [2, 40, x, 12] });
        if f.address {
            op(VECTOR_PAIR.into(), &[4, 41, 22, 40]);
            op(BITCAST.into(), &[3, 42, 41]);
        } else {
            op(62, &[50, 40]);
        }
        op(56, &[]);
        w
    }

    /// Value 40 of the module for the given inputs.
    fn run(w: &[u32], inputs: [u32; 4]) -> u32 {
        let mut v: HashMap<u32, u32> = (20..).zip(inputs).collect();
        for a in instructions(w) {
            let g = |k: usize| v.get(&a[k]).copied().unwrap_or(0);
            let r = match a[0] as u16 {
                43 => a[3],
                AND => g(3) & g(4),
                I_ADD | ADD_CARRY => g(3).wrapping_add(g(4)),
                EXTRACT => g(3),
                EQUAL => u32::from(g(3) == g(4)),
                171 => u32::from(g(3) != g(4)),
                SELECT => if g(3) != 0 { g(4) } else { g(5) },
                _ => continue,
            };
            v.insert(a[2], r);
        }
        v[&40]
    }

    #[test]
    fn no_mask_is_left_on_a_carry_and_the_value_stays() {
        for n in 0..16u32 {
            let bit = |k: u32| n >> k & 1 == 1;
            for mask in [0xFF, 0xFFFF] {
                let f = Form { mask, pair: bit(0), swapped: bit(1), choice: bit(2), address: bit(3) };
                let before = module(&f);
                let mut after = before.clone();
                assert_eq!(before_carry(&mut after), 1);
                let again = after.clone();
                assert_eq!(before_carry(&mut after), 0, "a second pass finds nothing");
                assert_eq!(after, again);
                for high in [0, 3, 0xFE, 0xFF, 0x100, 0xFFFE, 0xFFFF, 0x1_0000, 0x1234_FFFF, u32::MAX] {
                    for rest in 0..4 {
                        let inputs = [high, rest & 1, 0x5_4321, rest >> 1];
                        if f.address && high & mask == mask && rest & 1 == 1 {
                            continue; // no address has a high half that runs over
                        }
                        assert_eq!(run(&before, inputs), run(&after, inputs), "{n} {mask:x} {inputs:x?}");
                    }
                }
            }
        }
    }

    #[test]
    fn other_masks_and_sums_stay() {
        for mask in [0xFFF, 0x1_FFFF, 0xFF_FFFF, u32::MAX] {
            let w = module(&Form { mask, pair: true, swapped: false, choice: false, address: true });
            let mut after = w.clone();
            assert_eq!(before_carry(&mut after), 0);
            assert_eq!(after, w);
        }
        // An add of anything but a condition is no carry.
        let mut w = module(&Form { mask: 0xFFFF, pair: false, swapped: false, choice: false, address: true });
        let at = w.windows(4).position(|a| a[0] == 5 << 16 | u32::from(I_ADD) && a[2] == 28).unwrap();
        w[at + 4] = 22;
        assert_eq!(before_carry(&mut w), 0);
    }

    /// `OLDWOLF_CARRY_FILES=<folder>`: no program there holds the form.
    #[test]
    #[ignore = "needs a folder of prepared programs"]
    fn no_prepared_program_holds_the_form() {
        let folder = std::env::var_os("OLDWOLF_CARRY_FILES").expect("OLDWOLF_CARRY_FILES");
        let (mut files, mut wrong) = (0, 0);
        for path in std::fs::read_dir(folder).unwrap().map(|e| e.unwrap().path()) {
            let bytes = std::fs::read(&path).unwrap();
            let words: Vec<_> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let Some(at) = words.iter().position(|&w| w == 0x0723_0203) else { continue };
            files += 1;
            let n = before_carry(&mut words[at..].to_vec());
            if n > 0 {
                wrong += 1;
                println!("{} {n}", path.display());
            }
        }
        println!("{files} programs, {wrong} with a mask on a carry");
        assert!(files > 0 && wrong == 0);
    }
}
