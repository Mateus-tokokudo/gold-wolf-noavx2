//! Ranges by their start, apart by length (`WATCH_BY_LENGTH`).
//!
//! Who asks for all ranges over an address has to begin left of it, as far as the
//! longest one there is could reach. With one map that is far for everybody: a
//! single texture of 64 MiB among tens of thousands of small ones, and each look
//! walks thousands that end long before. In the fast drive of run 151 that was a
//! sixth of the time of the threads that load, and part of every change of a
//! page's protection. So there is a map for each length up to a power of two, and
//! in each one looks only as far left as its own can reach.

use std::collections::BTreeMap;

const CLASSES: usize = 65;

pub(super) struct ByLength<K, V> {
    classes: [BTreeMap<K, V>; CLASSES],
}

/// A range of `length` is in the class whose ranges have at most `1 << class`.
fn class(length: u64) -> usize {
    (64 - length.saturating_sub(1).leading_zeros()) as usize
}

impl<K: Ord, V> ByLength<K, V> {
    pub(super) const fn new() -> Self {
        Self { classes: [const { BTreeMap::new() }; CLASSES] }
    }

    pub(super) fn len(&self) -> usize {
        self.classes.iter().map(BTreeMap::len).sum()
    }

    pub(super) fn insert(&mut self, key: K, length: u64, value: V) {
        self.classes[class(length)].insert(key, value);
    }

    pub(super) fn remove(&mut self, key: &K, length: u64) {
        self.classes[class(length)].remove(key);
    }

    pub(super) fn get(&self, key: &K, length: u64) -> Option<&V> {
        self.classes[class(length)].get(key)
    }

    pub(super) fn retain(&mut self, mut keep: impl FnMut(&K, &mut V) -> bool) {
        self.classes.iter_mut().for_each(|map| map.retain(&mut keep));
    }

    pub(super) fn into_all(self) -> impl Iterator<Item = (K, V)> {
        self.classes.into_iter().flatten()
    }

    #[cfg(test)]
    pub(super) fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.classes.iter().flatten()
    }

    /// The maps to look in for ranges over `start`, and where to begin in each.
    /// `longest`: as with one map, from there for all of them.
    pub(super) fn around(&self, start: u64, longest: Option<u64>) -> impl Iterator<Item = (&BTreeMap<K, V>, u64)> {
        self.classes.iter().enumerate().filter(|(_, map)| !map.is_empty()).map(move |(class, map)| {
            let reach = longest.unwrap_or_else(|| 1u64.checked_shl(class as u32).unwrap_or(u64::MAX));
            (map, start.saturating_sub(reach))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_length_is_in_the_class_that_reaches_it() {
        for (length, is) in [(0, 0), (1, 0), (2, 1), (3, 2), (4, 2), (5, 3), (4096, 12), (4097, 13), (u64::MAX, 64)] {
            assert_eq!(class(length), is, "{length}");
        }
    }

    /// All that lies over a range is found, as by looking at every one, and by the
    /// old way. Prints what a look costs among 40,000 with a long one.
    #[test]
    fn every_range_over_an_address_is_found() {
        let mut x = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        let mut all = Vec::new();
        let mut table = ByLength::new();
        let mut longest = 0;
        for n in 0..40_000usize {
            let pages = 1 << next(9);
            let length = if n == 7 { 64 << 20 } else { 4096 * (1 + next(pages)) };
            let start = 4096 * next(1 << 20);
            longest = longest.max(length);
            all.push((start, start + length, n));
            table.insert((start, n), length, start + length);
        }
        for n in (0..all.len()).rev().step_by(5) {
            let (start, end, n) = all.swap_remove(n);
            assert_eq!(table.get(&(start, n), end - start), Some(&end));
            table.remove(&(start, n), end - start);
        }
        assert_eq!(table.len(), all.len());
        let look = |start: u64, end: u64, longest: Option<u64>| {
            let mut found = Vec::new();
            for (map, from) in table.around(start, longest) {
                found.extend(map.range((from, 0)..(end, 0)).filter(|&(_, &e)| e > start).map(|(&(_, n), _)| n));
            }
            found.sort_unstable();
            found
        };
        let mut time = [std::time::Duration::ZERO; 2];
        const LOOKS: usize = 2000;
        for step in 0..LOOKS {
            let start = 4096 * next(1 << 20);
            let end = start + 4096 * (1 + next(64));
            let begun = std::time::Instant::now();
            let apart = look(start, end, None);
            time[0] += begun.elapsed();
            let begun = std::time::Instant::now();
            assert_eq!(look(start, end, Some(longest)), apart);
            time[1] += begun.elapsed();
            if step % 40 == 0 {
                let mut each: Vec<_> = all.iter().filter(|&&(s, e, _)| s < end && e > start).map(|&(_, _, n)| n).collect();
                each.sort_unstable();
                assert_eq!(apart, each);
            }
        }
        println!("one look among {} ranges: by length {} ns, one reach for all {} ns", all.len(),
            time[0].as_nanos() / LOOKS as u128, time[1].as_nanos() / LOOKS as u128);
    }
}
