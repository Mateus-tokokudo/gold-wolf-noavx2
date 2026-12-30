//! What title memory will hold once everything on the queue has run.
//!
//! A title queue that waits for a value may go on as soon as the store that
//! gives it is on the queue in front of it: the GPU keeps the order from
//! there. So a wait is met by the newest store in submission order, not by
//! what the CPU reads, which is only right for memory no submitted work
//! still writes.
//!
//! Memory is known by its place in the title's sections, because one label
//! can be mapped at several addresses. Eight aligned bytes are one cell.

use std::{
    collections::{HashMap, VecDeque},
    ops::Range,
    time::{Duration, Instant},
};

use super::super::Command;
use crate::guest::core_memory::{self, Word};

/// Section and offset; the section is zero for memory outside them.
pub(super) type Key = (u64, u64);

/// A `WaitForValue` of the title.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Wait {
    pub(super) address: u64,
    pub(super) comparison: u32,
    pub(super) reference: u64,
    pub(super) wide: bool,
}

impl Wait {
    fn bytes(&self) -> u64 {
        if self.wide { 8 } else { 4 }
    }

    fn accepts(&self, value: u64) -> bool {
        Command::wait_value_matches(value, self.comparison, self.reference, self.wide)
    }
}

/// How a wait stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Look {
    Met,
    /// A store that meets it came after the title made the wait, and later
    /// ones hid it before its queue got here.
    Passed,
    Unmet,
}

/// A store to part of a cell by submitted work.
struct Store {
    serial: u64,
    batch: u64,
    bytes: Range<u8>,
    /// Aligned to the cell; `None` when only the GPU knows it.
    value: Option<u64>,
}

/// A value that was there for a while.
struct Past {
    step: u64,
    bytes: Range<u8>,
    value: u64,
}

#[derive(Default)]
struct Cell {
    stores: VecDeque<Store>,
    past: VecDeque<Past>,
}

/// A write of more than a cell; its bytes are not known here.
struct Wide {
    serial: u64,
    batch: u64,
    section: u64,
    range: Range<u64>,
}

/// The wait at the head of one queue.
struct Watch {
    lane: usize,
    wait: Wait,
    key: Key,
    met: bool,
    /// Where the CPU sees its memory without asking Windows.
    word: Option<Word>,
    /// The table of views it was looked up in, and when.
    epoch: u64,
    placed: Instant,
}

impl Watch {
    fn new(lane: usize, wait: Wait) -> Self {
        let epoch = core_memory::epoch();
        Self {
            lane,
            wait,
            key: place(wait.address),
            met: false,
            word: core_memory::word(wait.address, wait.wide),
            epoch,
            placed: Instant::now(),
        }
    }

    /// The title may put other pages under the address while it waits.
    fn follow(&mut self) {
        let epoch = core_memory::epoch();
        if self.epoch != epoch && self.placed.elapsed() >= Duration::from_millis(20) {
            *self = Self { met: self.met, ..Self::new(self.lane, self.wait) };
        }
    }

    fn load(&self) -> Option<u64> {
        match &self.word {
            Some(word) => Some(word.load()),
            None => Command::wait_load(self.wait.address, self.wait.wide),
        }
    }
}

const PAST: usize = 16;

#[derive(Default)]
pub(super) struct Book {
    serial: u64,
    cells: HashMap<Key, Cell>,
    wide: VecDeque<Wide>,
    watches: Vec<Watch>,
}

pub(super) fn place(address: u64) -> Key {
    let base = address & !7;
    match crate::guest::copy_physical_spans(base, 8).first() {
        Some(&(section, first, end)) if section != 0 && end - first == 8 => (section, first),
        _ => (0, base),
    }
}

fn mask(bytes: &Range<u8>) -> u64 {
    let width = u32::from(bytes.end - bytes.start) * 8;
    let ones = if width >= 64 { u64::MAX } else { (1 << width) - 1 };
    ones << (u32::from(bytes.start) * 8)
}

impl Book {
    /// Submitted work stores `value` (its low bytes) at `address`. `step` is
    /// the newest call the title had made by then.
    pub(super) fn store(&mut self, address: u64, bytes: u64, value: Option<u64>, batch: u64, step: u64) {
        if bytes > 8 {
            return self.write(address, bytes, batch);
        }
        let mut at = address;
        while at < address + bytes {
            let start = (at & 7) as u8;
            let end = (address + bytes - (at & !7)).min(8) as u8;
            let shift = (at - address) * 8;
            let bytes = start..end;
            let value = value.map(|value| (value >> shift) << (u32::from(start) * 8) & mask(&bytes));
            let key = place(at);
            self.serial += 1;
            let cell = self.cells.entry(key).or_default();
            cell.stores.push_back(Store { serial: self.serial, batch, bytes: bytes.clone(), value });
            if let Some(value) = value {
                if cell.past.len() == PAST {
                    cell.past.pop_front();
                }
                cell.past.push_back(Past { step, bytes, value });
            }
            self.meet(key);
            at = (at & !7) + 8;
        }
    }

    /// Submitted work writes this memory; the bytes are not known.
    pub(super) fn write(&mut self, address: u64, bytes: u64, batch: u64) {
        if bytes == 0 {
            return;
        }
        for (section, first, end) in crate::guest::copy_physical_spans(address, bytes) {
            self.serial += 1;
            self.wide.push_back(Wide { serial: self.serial, batch, section, range: first..end });
        }
    }

    /// Everything up to `batch` is in memory.
    pub(super) fn retire(&mut self, batch: u64) {
        // Enough for every label and progress value of the title; memory that
        // is written once must not pile up here.
        let crowded = self.cells.len() > 4096;
        self.cells.retain(|_, cell| {
            cell.stores.retain(|store| store.batch > batch);
            !(cell.stores.is_empty() && (crowded || cell.past.is_empty()))
        });
        self.wide.retain(|write| write.batch > batch);
    }

    /// Whether unfinished work writes any of this memory.
    pub(super) fn writes(&self, address: u64, bytes: u64) -> bool {
        if self.wide.is_empty() && self.cells.values().all(|cell| cell.stores.is_empty()) {
            return false;
        }
        crate::guest::copy_physical_spans(address, bytes).into_iter().any(|(section, first, end)| {
            self.wide.iter().any(|w| w.section == section && w.range.start < end && first < w.range.end)
                || self.cells.iter().any(|(&(cell_section, offset), cell)| {
                    cell_section == section && !cell.stores.is_empty() && offset < end && first < offset + 8
                })
        })
    }

    /// The newest of the batches that `of` takes among those with a write of
    /// this memory; 0 if there is none.
    pub(super) fn newest_write(&self, address: u64, bytes: u64, of: impl Fn(u64) -> bool) -> u64 {
        let mut newest = 0;
        for (section, first, end) in crate::guest::copy_physical_spans(address, bytes) {
            let wide = self.wide.iter().filter(|w| w.section == section && w.range.start < end && first < w.range.end);
            let cells = self
                .cells
                .iter()
                .filter(|(key, _)| key.0 == section && key.1 < end && first < key.1 + 8)
                .flat_map(|(_, cell)| cell.stores.iter().map(|store| store.batch));
            newest = wide.map(|w| w.batch).chain(cells).filter(|&batch| of(batch)).fold(newest, u64::max);
        }
        newest
    }

    /// The same for the value that meets `wait`.
    pub(super) fn source(&self, wait: &Wait, of: impl Fn(u64) -> bool) -> u64 {
        let key = place(wait.address);
        let end = key.1 + 8;
        let wide = self.wide.iter().filter(|w| w.section == key.0 && w.range.start < end && key.1 < w.range.end);
        let cell = self.cells.get(&key).into_iter().flat_map(|cell| cell.stores.iter().map(|store| store.batch));
        wide.map(|w| w.batch).chain(cell).filter(|&batch| of(batch)).max().unwrap_or(0)
    }

    /// `lane` stops at `wait`: from now on every store is held against it.
    pub(super) fn watch(&mut self, lane: usize, wait: Wait) {
        if !self.watches.iter().any(|watch| watch.lane == lane) {
            self.watches.push(Watch::new(lane, wait));
        }
    }

    pub(super) fn unwatch(&mut self, lane: usize) {
        self.watches.retain(|watch| watch.lane != lane);
    }

    /// The wait at the head of `lane`, made by the title with call `step`
    /// and looked at for `waited`.
    pub(super) fn look(&mut self, lane: usize, wait: &Wait, step: u64, waited: Duration) -> Look {
        if let Some(watch) = self.watches.iter_mut().find(|watch| watch.lane == lane) {
            if watch.met {
                return Look::Met;
            }
            watch.follow();
        }
        let watch = self.watches.iter().find(|watch| watch.lane == lane);
        let key = watch.map_or_else(|| place(wait.address), |watch| watch.key);
        let load = || match watch {
            Some(watch) => watch.load(),
            None => Command::wait_load(wait.address, wait.wide),
        };
        if self.value(key, wait, load).is_some_and(|value| wait.accepts(value)) {
            return Look::Met;
        }
        if waited >= Duration::from_millis(50) && self.passed(key, wait, step) {
            return Look::Passed;
        }
        Look::Unmet
    }

    fn meet(&mut self, key: Key) {
        for at in 0..self.watches.len() {
            let watch = &self.watches[at];
            if watch.met || watch.key != key {
                continue;
            }
            let wait = watch.wait;
            if self.value(key, &wait, || watch.load()).is_some_and(|value| wait.accepts(value)) {
                self.watches[at].met = true;
            }
        }
    }

    /// The bytes `wait` compares, after all submitted work; `None` while
    /// only the GPU knows them, or when the memory is gone.
    fn value(&self, key: Key, wait: &Wait, load: impl Fn() -> Option<u64>) -> Option<u64> {
        let start = (wait.address & 7) as u8;
        let end = start + wait.bytes() as u8;
        if end > 8 {
            return load();
        }
        let wanted = mask(&(start..end));
        let mut found = 0u64;
        let mut value = 0u64;
        // Newest first; a write of unknown bytes in front of a store that
        // covers them does not matter any more.
        let hidden = self
            .wide
            .iter()
            .filter(|w| {
                w.section == key.0
                    && w.range.start < key.1 + u64::from(end)
                    && key.1 + u64::from(start) < w.range.end
            })
            .map(|w| w.serial)
            .max();
        if let Some(cell) = self.cells.get(&key) {
            for store in cell.stores.iter().rev() {
                if hidden.is_some_and(|serial| serial > store.serial) {
                    return None;
                }
                let new = mask(&store.bytes) & wanted & !found;
                if new == 0 {
                    continue;
                }
                value |= store.value? & new;
                found |= new;
                if found == wanted {
                    return Some(value >> (u32::from(start) * 8));
                }
            }
        }
        if hidden.is_some() {
            return None;
        }
        let memory = load()? << (u32::from(start) * 8);
        Some((value | memory & wanted & !found) >> (u32::from(start) * 8))
    }

    fn passed(&self, key: Key, wait: &Wait, step: u64) -> bool {
        let start = (wait.address & 7) as u8;
        let end = start + wait.bytes() as u8;
        self.cells.get(&key).is_some_and(|cell| {
            cell.past.iter().any(|past| {
                past.step >= step
                    && past.bytes.start <= start
                    && end <= past.bytes.end
                    && wait.accepts(past.value >> (u32::from(start) * 8))
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wait(address: u64, comparison: u32, reference: u64) -> Wait {
        Wait { address, comparison, reference, wide: true }
    }

    const NOW: Duration = Duration::ZERO;
    const LATER: Duration = Duration::from_secs(1);

    #[test]
    fn newest_store_in_submission_order_decides() {
        let memory = Box::new([7u64, 0]);
        let at = memory.as_ptr() as u64;
        let mut book = Book::default();
        assert_eq!(book.look(1, &wait(at, 3, 7), 1, NOW), Look::Met, "plain memory");
        book.store(at, 8, Some(9), 1, 1);
        assert_eq!(book.look(1, &wait(at, 3, 7), 1, NOW), Look::Unmet);
        assert_eq!(book.look(1, &wait(at, 7, 9), 1, NOW), Look::Met);
        // Only the low half is stored again.
        book.store(at, 4, Some(0xffff_ffff_0000_0001), 2, 1);
        assert_eq!(book.look(1, &wait(at, 3, 1), 1, NOW), Look::Met);
        // The GPU's own value hides it until it is in memory.
        book.store(at, 8, None, 3, 1);
        assert_eq!(book.look(1, &wait(at, 8, 0), 1, NOW), Look::Unmet);
        book.retire(3);
        assert_eq!(book.look(1, &wait(at, 3, 7), 1, NOW), Look::Met);
    }

    #[test]
    fn halves_and_wide_writes() {
        let memory = Box::new([0u64; 4]);
        let at = memory.as_ptr() as u64;
        let narrow = |address, reference| Wait { address, comparison: 3, reference, wide: false };
        let mut book = Book::default();
        book.store(at + 4, 4, Some(5), 1, 1);
        assert_eq!(book.look(1, &narrow(at + 4, 5), 1, NOW), Look::Met);
        assert_eq!(book.look(1, &narrow(at, 0), 1, NOW), Look::Met);
        assert_eq!(book.look(1, &wait(at, 3, 5 << 32), 1, NOW), Look::Met);
        book.write(at, 32, 2);
        assert!(book.writes(at + 24, 8) && !book.writes(at + 32, 8));
        assert_eq!(book.look(1, &narrow(at + 4, 5), 1, NOW), Look::Unmet);
        book.store(at + 4, 4, Some(6), 2, 1);
        assert_eq!(book.look(1, &narrow(at + 4, 6), 1, NOW), Look::Met);
        assert_eq!(book.look(1, &narrow(at, 0), 1, NOW), Look::Unmet);
    }

    #[test]
    fn value_that_came_and_went() {
        let memory = Box::new([0u64; 1]);
        let at = memory.as_ptr() as u64;
        let mut book = Book::default();
        let five = wait(at, 3, 5);
        book.watch(4, five);
        book.store(at, 8, Some(5), 1, 10);
        book.store(at, 8, Some(6), 1, 10);
        assert_eq!(book.look(4, &five, 9, NOW), Look::Met, "seen while the queue stood at the wait");
        book.unwatch(4);
        assert_eq!(book.look(4, &five, 9, NOW), Look::Unmet);
        assert_eq!(book.look(4, &five, 9, LATER), Look::Passed);
        assert_eq!(book.look(4, &five, 11, LATER), Look::Unmet, "made after the value was gone");
    }
}
