//! The object of each descriptor that stands, in a cell of its own
//! (`SLOTS_IN_PLACE`).
//!
//! A descriptor of a texture keeps the texture for as long as it stands, so each
//! write has to let go of what stood there. That was in maps by address, behind
//! locks, and five title threads write a hundred thousand descriptors a frame:
//! most of them name no object and replace none, and still each took a lock and
//! searched a map, a line from another core and one from memory. A heap is an
//! array, and so are its cells: whoever writes a slot looks at its cell, and is
//! done when nothing was there and nothing comes.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

use super::Slot;

/// What fits into a cell.
pub(super) trait Packed: Sized {
    /// As a word. 0 for what has no object.
    fn pack(self) -> usize;

    /// # Safety
    /// `word` came from [`Self::pack`], and each is given back once.
    unsafe fn unpack(word: usize) -> Option<Self>;
}

impl Packed for Slot {
    fn pack(self) -> usize {
        // An `Arc` lies at a multiple of 8.
        let (word, kind) = match self {
            Slot::Buffer(object) => (Arc::into_raw(object).expose_provenance(), 0),
            Slot::Image(object) => (Arc::into_raw(object).expose_provenance(), 1),
            Slot::Sampler(object) => (Arc::into_raw(object).expose_provenance(), 2),
            Slot::Constant { .. } | Slot::Plain { .. } | Slot::Address { .. } | Slot::Null => return 0,
        };
        debug_assert!(word & 7 == 0);
        word | kind
    }

    unsafe fn unpack(word: usize) -> Option<Self> {
        if word == 0 {
            return None;
        }
        let at = word & !7;
        // SAFETY: by the caller's word, the pointer and the kind of `pack`.
        Some(unsafe {
            match word & 7 {
                0 => Slot::Buffer(Arc::from_raw(std::ptr::with_exposed_provenance(at))),
                1 => Slot::Image(Arc::from_raw(std::ptr::with_exposed_provenance(at))),
                _ => Slot::Sampler(Arc::from_raw(std::ptr::with_exposed_provenance(at))),
            }
        })
    }
}

/// Puts `value` where the descriptor is written. What stood there, if it was
/// another object.
pub(super) fn put<P: Packed>(cell: &AtomicUsize, value: P) -> Option<P> {
    let new = value.pack();
    // Nobody else writes this slot now, or the title could not say what is there.
    if new == 0 && cell.load(Ordering::Relaxed) == 0 {
        return None;
    }
    let before = cell.swap(new, Ordering::AcqRel);
    // SAFETY: it was in the cell, from `pack`, and is in it no more. If it is the
    // same object as now, the count it had goes here.
    unsafe { P::unpack(before) }.filter(|_| before != new)
}

/// Puts `value` there if nothing is. Back otherwise.
pub(super) fn put_if_empty<P: Packed>(cell: &AtomicUsize, value: P) -> Option<P> {
    let new = value.pack();
    match cell.compare_exchange(0, new, Ordering::AcqRel, Ordering::Relaxed) {
        Ok(_) => None,
        // SAFETY: just packed, and in no cell.
        Err(_) => unsafe { P::unpack(new) },
    }
}

type Cells = &'static [AtomicUsize];

/// The cells of the heaps there are, and of those that are gone, for one of the
/// same length: a thread may still have the heaps of before ([`super::Shape`]).
#[derive(Default)]
pub(super) struct Standing(Mutex<Lists>);

#[derive(Default)]
struct Lists {
    heaps: Vec<(u64, u64, Cells)>,
    spare: Vec<Cells>,
}

impl Standing {
    pub(super) fn cells(&self, start: u64, end: u64, width: u64) -> Cells {
        let mut lists = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let many = (end.saturating_sub(start) / width) as usize;
        if let Some(&(.., cells)) = lists.heaps.iter().find(|&&(a, b, cells)| (a, b, cells.len()) == (start, end, many)) {
            return cells;
        }
        let cells = match lists.spare.iter().position(|cells| cells.len() == many) {
            Some(at) => lists.spare.swap_remove(at),
            None => {
                // Zeros the system hands out: a page is there when it is written.
                let words: &'static mut [usize] = Box::leak(vec![0usize; many].into_boxed_slice());
                // SAFETY: the same size and alignment, and nobody has it another way.
                unsafe { &*(std::ptr::from_mut(words) as *const [AtomicUsize]) }
            }
        };
        lists.heaps.push((start, end, cells));
        cells
    }

    /// The heaps in this range are gone. What stood in them.
    pub(super) fn forget<P: Packed>(&self, start: u64, end: u64) -> Vec<P> {
        let mut lists = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let gone: Vec<Cells> = lists.heaps.extract_if(.., |&mut (a, b, _)| a >= start && b <= end).map(|(.., cells)| cells).collect();
        lists.spare.extend(&gone);
        drop(lists);
        // SAFETY: each was in its cell, from `pack`, and is in it no more.
        gone.into_iter()
            .flatten()
            .filter(|cell| cell.load(Ordering::Relaxed) != 0)
            .filter_map(|cell| unsafe { P::unpack(cell.swap(0, Ordering::AcqRel)) })
            .collect()
    }

    /// Atomically clears every cell whose packed pointer is in `ptrs`.
    /// Callers must hold strong references to every object in `ptrs` for the
    /// duration of the scan so pointer addresses cannot be reused (ABA-free).
    pub(super) fn clear_matching<P: Packed>(&self, ptrs: &super::FastSet<usize>) -> Vec<P> {
        if ptrs.is_empty() {
            return Vec::new();
        }
        let heaps: Vec<Cells> = {
            let lists = self.0.lock().unwrap_or_else(|e| e.into_inner());
            lists.heaps.iter().map(|&(.., cells)| cells).collect()
        };
        let mut freed = Vec::new();
        for cells in heaps {
            for cell in cells {
                let word = cell.load(Ordering::Acquire);
                if word != 0
                    && ptrs.contains(&word)
                    && cell.compare_exchange(word, 0, Ordering::AcqRel, Ordering::Relaxed).is_ok()
                {
                    // SAFETY: we atomically moved `word` out of the cell.
                    if let Some(slot) = unsafe { P::unpack(word) } {
                        freed.push(slot);
                    }
                }
            }
        }
        freed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone)]
    struct Thing(Option<Arc<u64>>);

    impl Packed for Thing {
        fn pack(self) -> usize {
            self.0.map_or(0, |object| Arc::into_raw(object).expose_provenance() | 1)
        }

        unsafe fn unpack(word: usize) -> Option<Self> {
            (word != 0).then(|| Thing(Some(unsafe { Arc::from_raw(std::ptr::with_exposed_provenance(word & !7)) })))
        }
    }

    /// Cells keep what a map by address keeps, count for count, and hand out the
    /// same when something else is written.
    #[test]
    fn standing_cells_keep_what_the_map_kept() {
        const SLOTS: u64 = 97;
        let standing = Standing::default();
        let cells = standing.cells(0x1000, 0x1000 + SLOTS * 32, 32);
        assert_eq!(cells.len(), SLOTS as usize);
        assert!(std::ptr::eq(cells, standing.cells(0x1000, 0x1000 + SLOTS * 32, 32)), "the heap has them already");
        let all: Vec<Arc<u64>> = (0..12).map(Arc::new).collect();
        let mut map = std::collections::HashMap::<u64, u64>::new();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for round in 0..60_000 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let slot = (seed >> 8) % SLOTS;
            let what = (seed >> 24) % 20;
            let thing = Thing(all.get(what as usize).cloned());
            let had = map.get(&slot).copied();
            if round % 5 == 4 {
                let back = put_if_empty(&cells[slot as usize], thing.clone());
                assert_eq!(back.is_some(), had.is_some() && thing.0.is_some());
                if had.is_none() && thing.0.is_some() {
                    map.insert(slot, what);
                }
                continue;
            }
            let old = put(&cells[slot as usize], thing.clone());
            let now = thing.0.as_ref().map(|_| what);
            assert_eq!(old.and_then(|old| old.0).map(|old| *old), had.filter(|&had| Some(had) != now), "round {round}");
            match now {
                Some(what) => map.insert(slot, what),
                None => map.remove(&slot),
            };
        }
        for (what, object) in all.iter().enumerate() {
            let standing = map.values().filter(|&&is| is == what as u64).count();
            assert_eq!(Arc::strong_count(object), 1 + standing);
        }
        assert!(standing.forget::<Thing>(0x5000, 0x6000).is_empty());
        let gone = standing.forget::<Thing>(0x1000, 0x1000 + SLOTS * 32);
        assert_eq!(gone.len(), map.len());
        drop(gone);
        assert!(all.iter().all(|object| Arc::strong_count(object) == 1));
        assert!(std::ptr::eq(cells, standing.cells(0x9000, 0x9000 + SLOTS * 16, 16)), "for the next of that length");
    }

    /// Threads that write the same slots lose nothing and free nothing twice.
    #[test]
    fn standing_cells_by_many_threads() {
        let standing = Standing::default();
        let cells = standing.cells(0, 8 * 32, 32);
        let object = Arc::new(7u64);
        std::thread::scope(|scope| {
            for thread in 0..4u64 {
                let object = &object;
                scope.spawn(move || {
                    for round in 0..30_000u64 {
                        let thing = Thing((round % 3 != 0).then(|| object.clone()));
                        drop(put(&cells[((round + thread) % 8) as usize], thing));
                    }
                });
            }
        });
        let left = standing.forget::<Thing>(0, 8 * 32).len();
        assert!(left <= 8);
        assert_eq!(Arc::strong_count(&object), 1);
    }
}