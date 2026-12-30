//! Which command of a segment names a descriptor slot first.
//!
//! Every draw names some hundred slots, and nearly all were named before in
//! the segment: about a million questions a frame, a tenth of the recorders'
//! time in a hash table that puts neighbours far apart. The slots of a
//! descriptor table are neighbours, so here a page of them is found once and
//! the rest of the table is an index into it.
//!
//! `CORE2_SLOT_PAGES=0` goes back to one hash table.

use std::cell::Cell;

use super::super::descriptors::FastMap;

/// A page in the title's descriptor heaps, and what is counted within it.
const PAGE_BITS: u32 = 11;
const STEP_BITS: u32 = 4;
const PLACES: usize = 1 << (PAGE_BITS - STEP_BITS);

struct Page {
    named: u128,
    command: [u32; PLACES],
}

#[derive(Default)]
pub(super) struct Slots {
    paged: bool,
    hash: FastMap<u64, usize>,
    /// Page name -> `pages`.
    index: FastMap<u64, u32>,
    pages: Vec<Page>,
    used: usize,
    len: usize,
    /// The page asked for last, if any.
    last: Cell<Option<(u64, u32)>>,
}

/// The page of a slot and its place there. A heap need not begin at a multiple
/// of a step: what is left over is a part of the page's name.
#[inline(always)]
fn place(at: u64) -> (u64, usize) {
    let within = at & ((1 << PAGE_BITS) - 1);
    let rest = at & ((1 << STEP_BITS) - 1);
    (at - within + rest, (within >> STEP_BITS) as usize)
}

/// Slots of a list by their pages: name and places.
pub(super) fn by_page(list: &[u64]) -> impl Iterator<Item = (u64, u128)> + '_ {
    let mut rest = list;
    std::iter::from_fn(move || {
        let (&first, _) = rest.split_first()?;
        let (name, at) = place(first);
        let mut mask = [0u64; 2];
        mask[at >> 6 & 1] = 1 << (at & 63);
        let mut taken = 1;
        // The same page for as long as the bits above it and below a step do
        // not change.
        for &at in &rest[1..] {
            if (at ^ first) & !(((1 << PAGE_BITS) - 1) & !((1 << STEP_BITS) - 1)) != 0 {
                break;
            }
            let at = (at >> STEP_BITS) as usize;
            mask[at >> 6 & 1] |= 1 << (at & 63);
            taken += 1;
        }
        rest = &rest[taken..];
        Some((name, u128::from(mask[1]) << 64 | u128::from(mask[0])))
    })
}

/// The same of `count` slots of 32 bytes in a row.
pub(super) fn run_by_page(start: u64, count: u32) -> impl Iterator<Item = (u64, u128)> {
    const SLOT_STEPS: usize = 32 >> STEP_BITS;
    const EVERY: u128 = {
        let (mut mask, mut at) = (0, 0);
        while at < PLACES {
            mask |= 1 << at;
            at += SLOT_STEPS;
        }
        mask
    };
    let (mut at, mut left) = (start, count as usize);
    std::iter::from_fn(move || {
        if left == 0 {
            return None;
        }
        let (name, first) = place(at);
        let here = (PLACES - first).div_ceil(SLOT_STEPS).min(left);
        let last = first + (here - 1) * SLOT_STEPS;
        let mask = EVERY << first & u128::MAX >> (PLACES - 1 - last);
        at += (here * 32) as u64;
        left -= here;
        Some((name, mask))
    })
}

/// The slots of a page.
pub(super) fn slots_in(name: u64, mut mask: u128) -> impl Iterator<Item = u64> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let place = mask.trailing_zeros();
        mask &= mask - 1;
        Some(name + (u64::from(place) << STEP_BITS))
    })
}

impl Slots {
    /// Whether whole pages can be asked for.
    pub(super) fn paged(&self) -> bool {
        self.paged
    }

    /// Notes `command` for those of `mask` nothing was noted for: which.
    #[inline]
    pub(super) fn note_all(&mut self, name: u64, mask: u128, command: usize) -> u128 {
        let page = self.page(name).unwrap_or_else(|| self.add_page(name));
        let page = &mut self.pages[page];
        let new = mask & !page.named;
        if new != 0 {
            page.named |= new;
            self.len += new.count_ones() as usize;
            let mut left = new;
            while left != 0 {
                page.command[left.trailing_zeros() as usize] = command as u32;
                left &= left - 1;
            }
        }
        new
    }

    /// Those of a page something is noted for.
    #[inline]
    pub(super) fn named(&self, name: u64) -> u128 {
        self.page(name).map_or(0, |page| self.pages[page].named)
    }

    /// Forgets all, and which of the two ways to go from here on.
    pub(super) fn clear(&mut self, paged: bool) {
        self.paged = paged;
        self.hash.clear();
        self.index.clear();
        self.used = 0;
        self.len = 0;
        self.last.set(None);
    }

    #[inline(always)]
    fn page(&self, name: u64) -> Option<usize> {
        if let Some((last, page)) = self.last.get()
            && last == name
        {
            return Some(page as usize);
        }
        let page = *self.index.get(&name)?;
        self.last.set(Some((name, page)));
        Some(page as usize)
    }

    #[cold]
    fn add_page(&mut self, name: u64) -> usize {
        let page = self.used;
        self.used += 1;
        match self.pages.get_mut(page) {
            Some(page) => page.named = 0,
            None => self.pages.push(Page { named: 0, command: [0; PLACES] }),
        }
        self.index.insert(name, page as u32);
        self.last.set(Some((name, page as u32)));
        page
    }

    /// Notes `command` for a slot nothing was noted for. Whether that was so.
    #[inline]
    pub(super) fn note(&mut self, at: u64, command: usize) -> bool {
        if !self.paged {
            return match self.hash.entry(at) {
                std::collections::hash_map::Entry::Occupied(_) => false,
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(command);
                    true
                }
            };
        }
        let (name, place) = place(at);
        let page = self.page(name).unwrap_or_else(|| self.add_page(name));
        let page = &mut self.pages[page];
        let bit = 1u128 << place;
        if page.named & bit != 0 {
            return false;
        }
        page.named |= bit;
        page.command[place] = command as u32;
        self.len += 1;
        true
    }

    /// Notes `command` for a slot whatever was noted for it.
    #[inline]
    pub(super) fn set(&mut self, at: u64, command: usize) {
        if !self.paged {
            self.hash.insert(at, command);
        } else if !self.note(at, command) {
            let (name, place) = place(at);
            if let Some(page) = self.page(name) {
                self.pages[page].command[place] = command as u32;
            }
        }
    }

    #[inline]
    pub(super) fn get(&self, at: u64) -> Option<usize> {
        if !self.paged {
            return self.hash.get(&at).copied();
        }
        let (name, place) = place(at);
        let page = &self.pages[self.page(name)?];
        (page.named & 1 << place != 0).then(|| page.command[place] as usize)
    }

    #[inline]
    pub(super) fn has(&self, at: u64) -> bool {
        self.get(at).is_some()
    }

    #[inline]
    pub(super) fn remove(&mut self, at: u64) -> Option<usize> {
        if !self.paged {
            return self.hash.remove(&at);
        }
        let command = self.get(at)?;
        let (name, place) = place(at);
        let page = self.page(name)?;
        self.pages[page].named &= !(1 << place);
        self.len -= 1;
        Some(command)
    }

    pub(super) fn len(&self) -> usize {
        if self.paged { self.len } else { self.hash.len() }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::{Slots, by_page, run_by_page, slots_in};

    #[test]
    fn whole_pages_say_what_single_slots_say() {
        let (mut whole, mut single) = (Slots::default(), Slots::default());
        let mut seed = 11u64;
        let mut dice = |below: u64| {
            seed = seed.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
            (seed >> 33) % below
        };
        for _ in 0..40 {
            whole.clear(true);
            single.clear(true);
            for command in 0..60usize {
                let heap = [0x7000_0000u64, 0x9_0000_0010, 0xa_0000_0008][dice(3) as usize];
                let (list, pages): (Vec<u64>, Vec<(u64, u128)>) = if dice(3) == 0 {
                    let (start, count) = (heap + dice(300) * 32, dice(260) as u32);
                    ((0..u64::from(count)).map(|i| start + i * 32).collect(), run_by_page(start, count).collect())
                } else {
                    let mut list: Vec<u64> = (0..dice(90)).map(|_| heap + dice(400) * 32).collect();
                    if dice(2) == 0 {
                        list.sort_unstable();
                    }
                    let pages = by_page(&list).collect();
                    (list, pages)
                };
                let mut new: Vec<u64> = Vec::new();
                for (name, mask) in pages {
                    new.extend(slots_in(name, whole.note_all(name, mask, command)));
                }
                let mut wanted: Vec<u64> = list.iter().copied().filter(|&at| single.note(at, command)).collect();
                new.sort_unstable();
                wanted.sort_unstable();
                assert_eq!(new, wanted);
                assert_eq!(whole.len(), single.len());
                for at in list {
                    assert_eq!(whole.get(at), single.get(at));
                }
            }
        }
    }

    /// 900 segments' worth of draws, each with a hundred slots of which nearly
    /// all were named before.
    #[test]
    #[ignore = "a measurement"]
    fn slots_of_a_frame() {
        let lists: Vec<Vec<u64>> = (0..200u64)
            .map(|draw| {
                let mut list: Vec<u64> = (0..95u64)
                    .map(|i| 0x7000_0000 + (i / 12) * 0x9000 + (draw / 9 * 7 + i % 12) % 512 * 32)
                    .collect();
                list.sort_unstable();
                list.dedup();
                list
            })
            .collect();
        let questions: usize = lists.iter().map(Vec::len).sum();
        for round in 0..3 {
            let mut slots = Slots::default();
            let (mut sum, started) = (0usize, std::time::Instant::now());
            for _ in 0..500 {
                slots.clear(true);
                for (command, list) in lists.iter().enumerate() {
                    for &at in list {
                        sum += usize::from(slots.note(at, command));
                    }
                }
            }
            let one = started.elapsed();
            let (mut whole, started) = (0usize, std::time::Instant::now());
            for _ in 0..500 {
                slots.clear(true);
                for (command, list) in lists.iter().enumerate() {
                    for (name, mask) in by_page(list) {
                        whole += slots_in(name, slots.note_all(name, mask, command)).count();
                    }
                }
            }
            let page = started.elapsed();
            assert_eq!(sum, whole);
            let ns = |d: std::time::Duration| d.as_nanos() as f64 / (500 * questions) as f64;
            println!("round {round}: {questions} questions, {} new | one by one {:.2} ns, by page {:.2} ns", sum / 500, ns(one), ns(page));
        }
    }

    #[test]
    fn pages_of_slots_say_what_a_hash_table_says() {
        let (mut paged, mut hash) = (Slots::default(), Slots::default());
        let mut seed = 7u64;
        for round in 0..6 {
            paged.clear(true);
            hash.clear(false);
            for turn in 0..40_000usize {
                seed = seed.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
                let dice = seed >> 33;
                // Heaps that begin at a page, at a step and beside one.
                let heap = [0x7000_0000u64, 0x9_0000_0010, 0xa_0000_0008][dice as usize % 3];
                let at = heap + (dice >> 4) % 700 * if round % 2 == 0 { 32 } else { 16 };
                match dice >> 20 & 7 {
                    0..=3 => assert_eq!(paged.note(at, turn), hash.note(at, turn)),
                    4 => assert_eq!(paged.remove(at), hash.remove(at)),
                    5 => {
                        paged.set(at, turn);
                        hash.set(at, turn);
                    }
                    6 => assert_eq!(paged.get(at), hash.get(at)),
                    _ => assert_eq!(paged.has(at), hash.has(at)),
                }
                assert_eq!((paged.len(), paged.is_empty()), (hash.len(), hash.is_empty()));
            }
        }
    }
}
