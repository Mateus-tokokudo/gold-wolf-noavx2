//! Watches by the blocks they lie in (`WATCH_BY_BLOCK`).
//!
//! Every mapping of the title, every load of the host and every recorder asks which
//! watches lie over some bytes, in title memory and in the sections behind it. By
//! length ([`super::by_length`]) that is two searches in each of some fifteen maps,
//! each of a few steps through memory nobody else had a use for: a fifth of a
//! processor in the fast drive of run 1749, and mostly nothing is there. Here a
//! watch is in a list for each block of 64 KiB it touches, and who asks looks at the
//! lists of its own blocks: one step for a page. Longer watches are in lists of
//! blocks of 2 MiB, so that none is in many.

use std::{collections::HashMap, sync::Weak};

use super::by_length::ByLength;
use crate::by_number::ByNumber;

/// Bits of a block, and the longest range in lists of such.
const LEVELS: [(u32, u64); 2] = [(16, 1 << 20), (21, 128 << 20)];

/// `start..end` of a section, or of the title's addresses (0), and what is there.
struct Item<T: ?Sized> {
    section: u64,
    start: u64,
    end: u64,
    id: usize,
    what: Weak<T>,
}

impl<T> Clone for Item<T> {
    fn clone(&self) -> Self {
        Self { what: self.what.clone(), ..*self }
    }
}

type List<T> = smallvec::SmallVec<[Item<T>; 1]>;

/// The section and the block, which differ for lists that do.
fn list_of(section: u64, block: u64) -> u64 {
    // Sections are counted from one, and no block has more than 48 bits.
    section << 48 ^ section >> 16 ^ block
}

struct ByBlock<T> {
    levels: [HashMap<u64, List<T>, ByNumber>; 2],
    /// Longer than any level takes.
    long: Vec<Item<T>>,
    /// Items in all lists: one watch can have many.
    items: usize,
}

fn level(length: u64) -> Option<usize> {
    LEVELS.iter().position(|&(_, most)| length <= most)
}

impl<T> ByBlock<T> {
    const fn new() -> Self {
        Self { levels: [const { HashMap::with_hasher(ByNumber) }; 2], long: Vec::new(), items: 0 }
    }

    fn insert(&mut self, item: Item<T>) {
        let Some(level) = level(item.end - item.start) else {
            self.long.push(item);
            self.items += 1;
            return;
        };
        for block in blocks(level, item.start, item.end) {
            let list = self.levels[level].entry(list_of(item.section, block)).or_default();
            // A texture that is made again nearly always lies where it did.
            let had = list.len();
            list.retain(|item| item.what.strong_count() != 0);
            list.push(item.clone());
            self.items = self.items + list.len() - had;
        }
    }

    fn remove(&mut self, section: u64, start: u64, end: u64, id: usize) {
        let is = |item: &Item<T>| (item.section, item.start, item.id) == (section, start, id);
        let Some(level) = level(end - start) else {
            self.items -= self.long.len();
            self.long.retain(|item| !is(item));
            self.items += self.long.len();
            return;
        };
        for block in blocks(level, start, end) {
            let key = list_of(section, block);
            let Some(list) = self.levels[level].get_mut(&key) else { continue };
            self.items -= list.len();
            list.retain(|item| !is(item));
            self.items += list.len();
            if list.is_empty() {
                self.levels[level].remove(&key);
            }
        }
    }

    fn get(&self, section: u64, start: u64, end: u64, id: usize) -> Option<&Weak<T>> {
        let is = |item: &&Item<T>| (item.section, item.start, item.id) == (section, start, id);
        match level(end - start) {
            Some(level) => self.levels[level].get(&list_of(section, start >> LEVELS[level].0))?.iter().find(is),
            None => self.long.iter().find(is),
        }
        .map(|item| &item.what)
    }

    fn retain(&mut self, mut keep: impl FnMut(&Item<T>) -> bool) {
        self.long.retain(&mut keep);
        self.items = self.long.len();
        for lists in &mut self.levels {
            lists.retain(|_, list| {
                list.retain(|item| keep(item));
                !list.is_empty()
            });
            self.items += lists.values().map(|list| list.len()).sum::<usize>();
        }
    }

    /// All over `start..end`, each once.
    fn near(&self, section: u64, start: u64, end: u64, mut each: impl FnMut(&Item<T>)) {
        if end <= start {
            return;
        }
        let over = |item: &Item<T>| item.section == section && item.start < end && item.end > start;
        self.long.iter().filter(|item| over(item)).for_each(&mut each);
        for (level, lists) in self.levels.iter().enumerate() {
            let bits = LEVELS[level].0;
            // It is in the lists of all its blocks: the first that we share says so.
            let first = |item: &Item<T>| (item.start >> bits).max(start >> bits);
            if blocks(level, start, end).count() > lists.len() {
                for (&key, list) in lists {
                    list.iter().filter(|item| over(item) && key == list_of(section, first(item))).for_each(&mut each);
                }
                continue;
            }
            for block in blocks(level, start, end) {
                if let Some(list) = lists.get(&list_of(section, block)) {
                    list.iter().filter(|item| over(item) && block == first(item)).for_each(&mut each);
                }
            }
        }
    }
}

fn blocks(level: usize, start: u64, end: u64) -> std::ops::RangeInclusive<u64> {
    let bits = LEVELS[level].0;
    start >> bits..=end.saturating_sub(1).max(start) >> bits
}

/// Section, start and who it is.
pub(super) type Key = (u64, u64, usize);

/// Kept the one way or the other. The switch counts when something comes in, and
/// what is there goes over then.
pub(super) struct Watches<T> {
    by_length: ByLength<Key, (u64, Weak<T>)>,
    by_block: ByBlock<T>,
    blocks: bool,
}

impl<T> Watches<T> {
    pub(super) const fn new() -> Self {
        Self { by_length: ByLength::new(), by_block: ByBlock::new(), blocks: false }
    }

    pub(super) fn len(&self) -> usize {
        if self.blocks { self.by_block.items } else { self.by_length.len() }
    }

    fn go(&mut self, blocks: bool) {
        self.blocks = blocks;
        if blocks {
            for ((section, start, id), (end, what)) in std::mem::replace(&mut self.by_length, ByLength::new()).into_all() {
                self.by_block.insert(Item { section, start, end, id, what });
            }
            return;
        }
        let gone = std::mem::replace(&mut self.by_block, ByBlock::new());
        let lists = gone.levels.into_iter().flat_map(HashMap::into_values).flatten();
        for Item { section, start, end, id, what } in lists.chain(gone.long) {
            self.by_length.insert((section, start, id), end - start, (end, what));
        }
    }

    pub(super) fn insert(&mut self, (section, start, id): Key, end: u64, what: Weak<T>, blocks: bool) {
        if blocks != self.blocks {
            self.go(blocks);
        }
        if blocks {
            self.by_block.insert(Item { section, start, end, id, what });
        } else {
            self.by_length.insert((section, start, id), end - start, (end, what));
        }
    }

    pub(super) fn remove(&mut self, key: &Key, end: u64) {
        if self.blocks {
            self.by_block.remove(key.0, key.1, end, key.2);
        } else {
            self.by_length.remove(key, end - key.1);
        }
    }

    pub(super) fn get(&self, key: &Key, end: u64) -> Option<&Weak<T>> {
        if self.blocks {
            return self.by_block.get(key.0, key.1, end, key.2);
        }
        self.by_length.get(key, end - key.1).map(|(_, what)| what)
    }

    /// Only the living, and of them those for whom `keep` says so.
    pub(super) fn clean(&mut self, keep: impl Fn(usize) -> bool) {
        if self.blocks {
            self.by_block.retain(|item| item.what.strong_count() != 0 && keep(item.id));
        } else {
            self.by_length.retain(|&(_, _, id), (_, what)| what.strong_count() != 0 && keep(id));
        }
    }

    /// The living, and of the others those that are still `needed`.
    pub(super) fn clean_but(&mut self, needed: impl Fn(&Weak<T>) -> bool) {
        if self.blocks {
            self.by_block.retain(|item| item.what.strong_count() != 0 || needed(&item.what));
        } else {
            self.by_length.retain(|_, (_, what)| what.strong_count() != 0 || needed(what));
        }
    }

    /// All over `start..end` of a section, with who it is. `longest`: how far left
    /// of `start` to look when all maps are asked from there.
    pub(super) fn near(&self, section: u64, start: u64, end: u64, longest: Option<u64>, mut each: impl FnMut(usize, &Weak<T>)) {
        if self.blocks {
            return self.by_block.near(section, start, end, |item| each(item.id, &item.what));
        }
        let near = self.by_length.around(start, longest);
        for (&(_, s, id), (e, what)) in near.flat_map(|(map, from)| map.range((section, from, 0)..(section, end.max(from), 0))) {
            if s < end && *e > start {
                each(id, what);
            }
        }
    }

    #[cfg(test)]
    pub(super) fn all(&self) -> Vec<(Key, u64, Weak<T>)> {
        let mut all: Vec<_> = self.by_length.iter().map(|(&key, (end, what))| (key, *end, what.clone())).collect();
        let lists = self.by_block.levels.iter().flat_map(HashMap::values).flatten();
        all.extend(lists.chain(&self.by_block.long).map(|item| ((item.section, item.start, item.id), item.end, item.what.clone())));
        all.sort_unstable_by_key(|&(key, end, _)| (key, end));
        all.dedup_by_key(|&mut (key, end, _)| (key, end));
        all
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::Arc, time::{Duration, Instant}};

    fn numbers(mut x: u64) -> impl FnMut(u64) -> u64 {
        move |n| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 9) % n
        }
    }

    /// Ranges come, go and die, the switch flips, and both ways find what looking at
    /// every one finds, each once.
    #[test]
    fn core_texture_blocks_find_what_lies_over_a_range() {
        const PAGE: u64 = 4096;
        let mut next = numbers(0x9e37_79b9_7f4a_7c15);
        let mut tables = [Watches::<u64>::new(), Watches::<u64>::new()];
        let mut all: Vec<(Key, u64, Arc<u64>)> = Vec::new();
        let mut found = 0;
        for step in 0..30_000usize {
            let blocks = [true, step / 4_000 % 2 == 0];
            match next(8) {
                0..4 => {
                    // Mostly small, some of megabytes, few longer than any level.
                    let most = [16, 16, 64, 64, 600, 3_000][next(6) as usize];
                    let pages = if next(400) == 0 { 40_000 } else { 1 + next(most) };
                    let section = next(4);
                    let start = next(if section == 0 { 1 << 18 } else { 1 << 14 }) * PAGE + section * (5 << 30);
                    let what = Arc::new(step as u64);
                    let key = (section, start, Arc::as_ptr(&what).addr());
                    for (table, blocks) in tables.iter_mut().zip(blocks) {
                        table.insert(key, start + pages * PAGE, Arc::downgrade(&what), blocks);
                    }
                    all.push((key, start + pages * PAGE, what));
                }
                4 if !all.is_empty() => {
                    let (key, end, _what) = all.swap_remove(next(all.len() as u64) as usize);
                    for table in &mut tables {
                        assert!(table.get(&key, end).is_some());
                        table.remove(&key, end);
                        assert!(table.get(&key, end).is_none());
                    }
                }
                // Its items stay, and nobody may hear of them.
                5 if !all.is_empty() => drop(all.swap_remove(next(all.len() as u64) as usize)),
                6 if next(200) == 0 => tables.iter_mut().for_each(|table| table.clean(|_| true)),
                _ => {}
            }
            let section = next(4);
            let start = next(if section == 0 { 1 << 18 } else { 1 << 14 }) * PAGE + section * (5 << 30) + next(3) * 100;
            let size = [PAGE, 64 << 10, 4 << 20, 900 << 20][next(4) as usize];
            let end = start + 1 + next(size);
            let mut is: Vec<_> = all.iter().filter(|(key, e, _)| key.0 == section && key.1 < end && *e > start).map(|(key, ..)| key.2).collect();
            is.sort_unstable();
            found += is.len();
            for (at, table) in tables.iter().enumerate() {
                let mut says = Vec::new();
                table.near(section, start, end, None, |id, what| if what.strong_count() != 0 { says.push(id) });
                says.sort_unstable();
                assert_eq!(says, is, "table {at} step {step}: {section} {start:#x}..{end:#x}");
            }
            if step % 1_500 == 0 {
                let living = |table: &Watches<u64>| {
                    table.all().into_iter().filter(|(.., what)| what.strong_count() != 0).map(|(key, end, _)| (key, end)).collect::<Vec<_>>()
                };
                let mut mine: Vec<_> = all.iter().map(|&(key, end, _)| (key, end)).collect();
                mine.sort_unstable();
                assert!(living(&tables[0]) == mine && living(&tables[1]) == mine);
            }
        }
        assert!(found > 50_000, "{found}");
        tables[0].clean(|_| false);
        assert_eq!((tables[0].len(), tables[0].by_block.levels.iter().map(HashMap::len).sum::<usize>()), (0, 0));
    }

    /// Prints what a look, one that comes and one that goes cost, by both.
    #[test]
    fn core_texture_blocks_and_lengths_by_time() {
        let mut next = numbers(77);
        // As the title's: 256 KiB and more of a few GiB, half of it with nothing.
        let ranges: Vec<(u64, u64, Arc<u64>)> = (0..30_000)
            .map(|n| {
                let start = next(1 << 17) << 16;
                (start, start + (4096u64 << next(11)), Arc::new(n))
            })
            .collect();
        let looks: Vec<u64> = (0..200_000).map(|_| next(1 << 17) << 16).collect();
        let mut hits = [0usize; 2];
        for blocks in [false, true] {
            let mut table = Watches::<u64>::new();
            let begun = Instant::now();
            for (start, end, what) in &ranges {
                table.insert((0, *start, Arc::as_ptr(what).addr()), *end, Arc::downgrade(what), blocks);
            }
            let came = begun.elapsed();
            let begun = Instant::now();
            for &at in &looks {
                table.near(0, at, at + (64 << 10), None, |_, _| hits[usize::from(blocks)] += 1);
            }
            let looked = begun.elapsed();
            let begun = Instant::now();
            for (start, end, what) in &ranges {
                table.remove(&(0, *start, Arc::as_ptr(what).addr()), *end);
            }
            let ns = |time: Duration, n: usize| time.as_nanos() / n as u128;
            println!("by blocks {blocks}: a look {} ns, one comes {} ns, one goes {} ns",
                ns(looked, looks.len()), ns(came, ranges.len()), ns(begun.elapsed(), ranges.len()));
            assert_eq!(table.len(), 0);
        }
        assert_eq!(hits[0], hits[1]);
    }
}