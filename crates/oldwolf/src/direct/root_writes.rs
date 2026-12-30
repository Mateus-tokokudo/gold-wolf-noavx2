//! Statically addressed dword stores in an existing native compute module.
//! Unknown pointer arithmetic keeps the normal descriptor-sized copy range.

use std::ops::Range;

use crate::spirv::{lower::PushWord, words::op};
use victory_shader::native::RootType;

#[derive(Clone, Copy, Default)]
enum Value {
    #[default]
    Unknown,
    Constant(u64),
    Push,
    PushWord(u32),
    Word(u8, u32),
    Pair(u8),
    Address(u8, Option<u64>),
    Words(u8, Option<u64>),
    Dword(u8, Option<u64>),
    /// Set 1 (`buffer_views`), and somewhere in the window of a root there.
    Views,
    Viewed(u8),
}

pub(super) struct RootWrites {
    ranges: Vec<(usize, Range<u64>)>,
    unconstrained: [bool; 256],
    pub(super) sites: Vec<RootAccess>,
    pub(super) loads: Vec<RootAccess>,
    pub(super) unbound: Vec<RootAccess>,
    /// The roots of the stores by way of set 1. The descriptor bounds those.
    pub(super) viewed: Vec<u8>,
    pub(super) unresolved: usize,
}

#[derive(Clone, Copy)]
pub(super) struct RootAccess {
    pub(super) at: usize,
    pub(super) slot: u8,
    pub(super) pointer_type: u32,
}

impl RootWrites {
    // A raw store through a root BDA does not make an unrelated descriptor
    // table writable. Require both analyses to agree on every store site.
    pub(super) fn covers_all_stores(
        &self, physical_stores: usize, tracked: impl FnMut(u8) -> bool,
    ) -> bool {
        self.unresolved == 0 && physical_stores != 0 && self.sites.len() + self.viewed.len() == physical_stores
            && self.sites.iter().map(|site| site.slot).chain(self.viewed.iter().copied()).all(tracked)
    }

    pub(super) fn ranges(&self, slot: usize) -> Option<impl Iterator<Item = Range<u64>> + '_> {
        (self.unresolved == 0 && !*self.unconstrained.get(slot)?).then(|| {
            // inspect() sorts by slot, then by byte offset.
            let first = self.ranges.partition_point(|(s, _)| *s < slot);
            self.ranges[first..].iter().take_while(move |(s, _)| *s == slot)
                .map(|(_, range)| range.clone())
        })
    }

    pub(super) fn inspect(words: &[u32], push: &[PushWord]) -> Option<Self> {
        const PHYSICAL: u32 = 5349;
        const PUSH_CONSTANT: u32 = 9;
        let [0x0723_0203, _, _, bound, _, ..] = words else { return None };
        let count = *bound as usize;
        if count > words.len() {
            return None;
        }
        let mut values = vec![Value::Unknown; count];
        let mut storage = vec![None; count];
        let mut pointer_id = vec![0; count];
        let mut sites = Vec::new();
        let mut loads = Vec::new();
        let mut unbound = Vec::new();
        let mut viewed = Vec::new();
        let mut unresolved = 0;
        let mut pointer_type = vec![None; count];
        let mut u32_types = vec![false; count];
        let mut u64_types = vec![false; count];
        let mut dword_arrays = vec![false; count];
        let mut dword_structs = vec![None; count];
        let mut stride_four = vec![false; count];
        let mut offset_zero = vec![false; count];
        let mut writes = Vec::new();
        let mut unconstrained = [false; 256];
        let mut rest = &words[5..];
        while let Some(&header) = rest.first() {
            let at = words.len() - rest.len();
            let (inst, next) = rest.split_at_checked((header >> 16) as usize)?;
            let (&_, operands) = inst.split_first()?;
            let operation = header as u16;
            rest = next;
            let value = |id| values.get(id as usize).copied().unwrap_or_default();
            let constant = |id| match value(id) {
                Value::Constant(n) => Some(n),
                _ => None,
            };
            match (operation, operands) {
                (op::TYPE_INT, [id, 32, _]) => *u32_types.get_mut(*id as usize)? = true,
                (op::TYPE_INT, [id, 64, _]) => *u64_types.get_mut(*id as usize)? = true,
                (op::TYPE_RUNTIME_ARRAY, [id, element]) =>
                    *dword_arrays.get_mut(*id as usize)? = *u32_types.get(*element as usize)?,
                (op::TYPE_STRUCT, [id, member]) =>
                    *dword_structs.get_mut(*id as usize)? = Some(*member),
                (op::DECORATE, [id, 6, 4]) => *stride_four.get_mut(*id as usize)? = true,
                (op::DECORATE, [id, 34, 1]) => *values.get_mut(*id as usize)? = Value::Views,
                (op::MEMBER_DECORATE, [id, 0, 35, 0]) => *offset_zero.get_mut(*id as usize)? = true,
                (op::TYPE_POINTER, [id, class, pointee]) =>
                    *pointer_type.get_mut(*id as usize)? = Some((*class, *pointee)),
                (op::STORE | 63 | 64 | 228 | 319, [ptr, ..]) |
                (229..=242 | 318 | 5614 | 5615 | 6035, [_, _, ptr, ..]) => {
                    if let Value::Viewed(slot) = value(*ptr) {
                        viewed.push(slot);
                        unconstrained[usize::from(slot)] = true;
                    } else if matches!(value(*ptr), Value::Views) {
                        // By a table: nothing says it is not a root's memory.
                        unresolved += 1;
                    } else if *storage.get(*ptr as usize)? == Some(PHYSICAL) {
                        let Value::Dword(slot, byte) = value(*ptr) else {
                            unresolved += 1;
                            let ty = pointer_id[*ptr as usize];
                            if matches!(operation, op::STORE | 228 | 229..=242)
                                && pointer_type[ty as usize].is_some_and(|(_, pointee)| u32_types[pointee as usize])
                            {
                                unbound.push(RootAccess { at, slot: 0, pointer_type: ty });
                            }
                            continue;
                        };
                        if matches!(operation, 63 | 64) {
                            unresolved += 1;
                            continue;
                        }
                        sites.push(RootAccess { at, slot, pointer_type: pointer_id[*ptr as usize] });
                        if let Some(byte) = byte {
                            writes.push((usize::from(slot), byte..byte.checked_add(4)?));
                        } else {
                            unconstrained[usize::from(slot)] = true;
                        }
                    }
                }
                (op::CONSTANT, [_, id, lo]) =>
                    *values.get_mut(*id as usize)? = Value::Constant(u64::from(*lo)),
                (op::CONSTANT, [_, id, lo, hi]) =>
                    *values.get_mut(*id as usize)? = Value::Constant(u64::from(*lo) | (u64::from(*hi) << 32)),
                (op::VARIABLE | op::ACCESS_CHAIN | 66 | 67 | 70 | op::LOAD | op::BITCAST |
                    op::COMPOSITE_CONSTRUCT | op::CONVERT_U_TO_PTR | 83 | 55 | 169 | 245 |
                    op::I_ADD | op::SHIFT_RIGHT_LOGICAL | op::U_CONVERT, [ty, id, inputs @ ..]) => {
                    let ptr = pointer_type.get(*ty as usize).copied().flatten();
                    *storage.get_mut(*id as usize)? = ptr.map(|(class, _)| class);
                    pointer_id[*id as usize] = *ty;
                    let result = match (operation, inputs) {
                        (op::VARIABLE, [PUSH_CONSTANT, ..]) => Value::Push,
                        (op::VARIABLE, _) if matches!(value(*id), Value::Views) => Value::Views,
                        (op::ACCESS_CHAIN | 66, [base, index, ..]) if matches!(value(*base), Value::Views) => match value(*index) {
                            Value::Word(slot, 2) => Value::Viewed(slot),
                            _ => Value::Views,
                        },
                        (op::ACCESS_CHAIN, [base, member, index]) if constant(*member) == Some(0) => {
                            match (value(*base), constant(*index)) {
                                (Value::Push, Some(index)) if index <= u64::from(u32::MAX) => Value::PushWord(index as u32),
                                (Value::Words(slot, base), index) if ptr
                                    .is_some_and(|(class, element)| class == PHYSICAL && u32_types[element as usize]) =>
                                    Value::Dword(slot, base.zip(index)
                                        .and_then(|(base, index)| index.checked_mul(4).and_then(|i| base.checked_add(i)))),
                                _ => Value::Unknown,
                            }
                        }
                        (op::LOAD, [base, ..]) => match value(*base) {
                            Value::PushWord(index) => push.iter().find(|word| word.index == index && word.root == RootType::Descriptor)
                                .map_or(Value::Unknown, |word| Value::Word(word.slot, word.dword)),
                            Value::Dword(slot, _) if u32_types[*ty as usize] => {
                                loads.push(RootAccess { at, slot, pointer_type: pointer_id[*base as usize] });
                                Value::Unknown
                            }
                            _ => Value::Unknown,
                        },
                        (op::COMPOSITE_CONSTRUCT, [lo, hi]) => match (value(*lo), value(*hi)) {
                            (Value::Word(lo, 0), Value::Word(hi, 1)) if lo == hi => Value::Pair(lo),
                            _ => Value::Unknown,
                        },
                        (op::BITCAST, [pair]) => match value(*pair) {
                            Value::Pair(slot) if u64_types[*ty as usize] => Value::Address(slot, Some(0)),
                            _ => Value::Unknown,
                        },
                        (op::U_CONVERT, [n]) if (u32_types[*ty as usize] || u64_types[*ty as usize])
                            && constant(*n).is_some_and(|n| n <= u64::from(u32::MAX)) => value(*n),
                        (op::I_ADD, [left, right]) => match (value(*left), value(*right)) {
                            (Value::Address(slot, left), Value::Constant(right)) if u64_types[*ty as usize] =>
                                Value::Address(slot, left.and_then(|left| left.checked_add(right))),
                            (Value::Constant(left), Value::Constant(right)) if left.checked_add(right).is_some_and(|n| n <= u64::from(u32::MAX)) =>
                                Value::Constant(left + right),
                            _ => Value::Unknown,
                        },
                        (op::SHIFT_RIGHT_LOGICAL, [n, shift]) => match (constant(*n), constant(*shift)) {
                            (Some(n), Some(shift)) if shift < 32 => Value::Constant(n >> shift),
                            _ => Value::Unknown,
                        },
                        (op::CONVERT_U_TO_PTR, [address]) => match (ptr, value(*address)) {
                            (Some((PHYSICAL, structure)), Value::Address(slot, at))
                                if offset_zero[structure as usize]
                                    && dword_structs[structure as usize].is_some_and(|array|
                                        dword_arrays[array as usize] && stride_four[array as usize]) =>
                                Value::Words(slot, at),
                            _ => Value::Unknown,
                        },
                        _ => Value::Unknown,
                    };
                    *values.get_mut(*id as usize)? = result;
                }
                (_, [ty, id, ..]) if pointer_type.get(*ty as usize).copied().flatten().is_some()
                    && *id != 0 && (*id as usize) < count =>
                {
                    storage[*id as usize] = pointer_type[*ty as usize].map(|(class, _)| class);
                    pointer_id[*id as usize] = *ty;
                }
                _ => {}
            }
        }
        writes.sort_unstable_by_key(|(slot, range)| (*slot, range.start));
        let mut merged: Vec<(usize, Range<u64>)> = Vec::new();
        for (slot, range) in writes {
            if let Some((previous_slot, previous)) = merged.last_mut()
                && *previous_slot == slot && previous.end >= range.start
            {
                previous.end = previous.end.max(range.end);
            } else {
                merged.push((slot, range));
            }
        }
        Some(Self { ranges: merged, unconstrained, sites, loads, unbound, viewed, unresolved })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptor_exclusion_requires_complete_root_coverage() {
        let mut writes = RootWrites::inspect(&[0x0723_0203, 0, 0, 1, 0], &[]).unwrap();
        assert!(!writes.covers_all_stores(0, |_| true));
        writes.sites.push(RootAccess { at: 10, slot: 4, pointer_type: 1 });
        assert!(writes.covers_all_stores(1, |slot| slot == 4));
        assert!(!writes.covers_all_stores(1, |slot| slot == 3));
        assert!(!writes.covers_all_stores(2, |_| true));
        writes.unresolved = 1;
        assert!(!writes.covers_all_stores(1, |_| true));
    }

    #[test]
    fn sorted_slots_preserve_unknown_and_empty_distinction() {
        let mut writes = RootWrites {
            ranges: vec![(0, 8..12), (2, 0..4), (2, 12..20), (255, 32..36)],
            unconstrained: [false; 256],
            sites: Vec::new(), loads: Vec::new(), unbound: Vec::new(), viewed: Vec::new(), unresolved: 0,
        };
        for slot in 0..256 {
            let reference = writes.ranges.iter().filter(|(s, _)| *s == slot).map(|(_, r)| r.clone());
            assert!(writes.ranges(slot).unwrap().eq(reference));
        }
        assert!(writes.ranges(256).is_none());
        writes.unconstrained[2] = true;
        assert!(writes.ranges(2).is_none());
        assert!(writes.ranges(1).unwrap().next().is_none());
        writes.unresolved = 1;
        assert!(writes.ranges(0).is_none());
    }
}
