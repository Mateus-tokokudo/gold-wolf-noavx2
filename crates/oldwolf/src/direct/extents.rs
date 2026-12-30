//! Ranges of memory, filed so that asking what a range meets is cheap.
//!
//! One very long range (an 85 MiB texture) used to make every question look at
//! all that starts within its length of the address. So ranges are kept apart
//! by size, in steps of four: among those of one size, what can meet a range
//! starts at most that size in front of it.

use std::collections::BTreeMap;

/// Sizes up to 4^32, which is more than there are addresses.
pub(super) const SIZES: usize = 33;

/// The least `n` with `bytes <= 4^n`.
pub(super) fn size_step(bytes: u64) -> usize {
    (u64::BITS - bytes.saturating_sub(1).leading_zeros()).div_ceil(2) as usize
}

/// How far in front of an address a range of this step can start and still
/// reach it.
fn reach(step: usize) -> u64 {
    1u64.checked_shl(2 * step as u32).unwrap_or(u64::MAX)
}

/// Ranges `start..end` of several spaces (sections, say), each with an id.
pub(super) struct Extents {
    sizes: [BTreeMap<(u64, u64, u64), u64>; SIZES],
}

impl Default for Extents {
    fn default() -> Self {
        Self { sizes: std::array::from_fn(|_| BTreeMap::new()) }
    }
}

impl Extents {
    pub(super) fn insert(&mut self, space: u64, start: u64, end: u64, id: u64) {
        if end > start {
            self.sizes[size_step(end - start)].insert((space, start, id), end);
        }
    }

    pub(super) fn remove(&mut self, space: u64, start: u64, end: u64, id: u64) {
        if end > start {
            self.sizes[size_step(end - start)].remove(&(space, start, id));
        }
    }

    fn meeting(&self, space: u64, start: u64, end: u64) -> impl Iterator<Item = u64> + '_ {
        self.sizes.iter().enumerate().filter(move |(_, ranges)| end > start && !ranges.is_empty()).flat_map(
            move |(step, ranges)| {
                let first = start.saturating_sub(reach(step));
                ranges
                    .range((space, first, 0)..(space, end, 0))
                    .filter(move |&(_, &stop)| stop > start)
                    .map(|(&(_, _, id), _)| id)
            },
        )
    }

    /// Whether a range of `space` meets `start..end`.
    pub(super) fn meets(&self, space: u64, start: u64, end: u64) -> bool {
        self.meeting(space, start, end).next().is_some()
    }

    /// The ids of all that do.
    pub(super) fn ids(&self, space: u64, start: u64, end: u64, ids: &mut Vec<u64>) {
        ids.extend(self.meeting(space, start, end));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_step_holds_its_sizes() {
        for (bytes, step) in [(1, 0), (2, 1), (4, 1), (5, 2), (16, 2), (17, 3), (1 << 20, 10), ((1 << 20) + 1, 11), (u64::MAX, 32)] {
            assert_eq!(size_step(bytes), step, "{bytes}");
            assert!(reach(step) >= bytes);
        }
    }

    #[test]
    fn finds_what_a_plain_list_finds() {
        let mut state = 0x1234_5678_9abc_def1u64;
        let mut next = |below: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % below
        };
        let (mut extents, mut list) = (Extents::default(), Vec::new());
        for id in 0..4000u64 {
            if !list.is_empty() && next(3) == 0 {
                let (space, start, end, id) = list.swap_remove(next(list.len() as u64) as usize);
                extents.remove(space, start, end, id);
            } else {
                let (space, start) = (next(3), next(1 << 20));
                let end = start + (1 << next(18)) + next(100);
                extents.insert(space, start, end, id);
                list.push((space, start, end, id));
            }
            let (space, start) = (next(3), next(1 << 20));
            let end = start + next(5) * next(3000);
            let mut found = Vec::new();
            extents.ids(space, start, end, &mut found);
            found.sort_unstable();
            let mut expected: Vec<u64> = list
                .iter()
                .filter(|&&(s, from, to, _)| s == space && end > start && from < end && to > start)
                .map(|range| range.3)
                .collect();
            expected.sort_unstable();
            assert_eq!(found, expected);
            assert_eq!(extents.meets(space, start, end), !expected.is_empty());
        }
    }
}
