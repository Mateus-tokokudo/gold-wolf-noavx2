//! The sets of render targets a list goes back and forth between (`TARGETS_KEPT`).
//!
//! The title names its targets again for nearly every draw, by descriptor. For each
//! that was a lock all its threads share, a search, a second lock, and four counts
//! on lines of what every list draws to: a twentieth of a processor in the fast
//! drive of run 1749. A list keeps the last few sets. The one that is bound stays
//! as it is, and another one changes places with it, both without a count.
//!
//! A descriptor can be written anew between two uses. So its address has a number
//! that goes up with each write, and a set counts only while the numbers it was
//! looked up with stand.

use std::sync::atomic::{AtomicU32, Ordering::{Acquire, Release}};

const COLORS: usize = 8;
const KEPT: usize = 6;
const NUMBERS: usize = 1 << 12;

static WRITTEN: [AtomicU32; NUMBERS] = [const { AtomicU32::new(0) }; NUMBERS];

fn number(handle: u64) -> &'static AtomicU32 {
    &WRITTEN[(handle / super::super::RTV_SIZE) as usize % NUMBERS]
}

/// The descriptor there is another one, or gone, from now on. After the change, and
/// before who made it goes on.
pub(in crate::direct) fn written(handle: u64) {
    number(handle).fetch_add(1, Release);
}

/// Which descriptors, and the numbers they had before anybody looked.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub(super) struct Names {
    /// The colors, and the depth behind them.
    handles: [u64; COLORS + 1],
    numbers: [u32; COLORS + 1],
    colors: u8,
    depth: bool,
}

impl Names {
    pub(super) fn new(colors: impl Iterator<Item = u64>, depth: Option<u64>) -> Self {
        let mut names = Self { depth: depth.is_some(), ..Self::default() };
        for handle in colors.take(COLORS) {
            names.set(usize::from(names.colors), handle);
            names.colors += 1;
        }
        if let Some(handle) = depth {
            names.set(COLORS, handle);
        }
        names
    }

    fn set(&mut self, at: usize, handle: u64) {
        self.handles[at] = handle;
        self.numbers[at] = number(handle).load(Acquire);
    }

    pub(super) fn colors(&self) -> &[u64] {
        &self.handles[..usize::from(self.colors)]
    }

    pub(super) fn depth(&self) -> Option<u64> {
        self.depth.then_some(self.handles[COLORS])
    }
}

/// `T`: what is bound.
pub(super) struct Kept<T> {
    /// Of what is bound now, if it was bound here.
    bound: Option<Names>,
    others: Vec<(Names, T)>,
}

impl<T> Default for Kept<T> {
    fn default() -> Self {
        Self { bound: None, others: Vec::new() }
    }
}

impl<T: Default> Kept<T> {
    /// Binds `names`. `look` is asked for what no set has.
    pub(super) fn bind<E>(&mut self, now: &mut T, names: Names, look: impl FnOnce(&Names) -> Result<T, E>) -> Result<(), E> {
        if self.bound == Some(names) {
            return Ok(());
        }
        let next = match self.others.iter().position(|(other, _)| *other == names) {
            Some(at) => self.others.remove(at).1,
            None => look(&names)?,
        };
        let last = std::mem::replace(now, next);
        if let Some(bound) = self.bound.replace(names) {
            // The one that waited longest goes.
            if self.others.len() == KEPT {
                self.others.remove(0);
            }
            self.others.push((bound, last));
        }
        Ok(())
    }

    /// Something else was bound, or the list is closed.
    pub(super) fn forget(&mut self) {
        self.bound = None;
        self.others.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex, atomic::AtomicBool};

    /// Lists bind what a table of descriptors has while it is written: always what a
    /// look at the table says, and nothing is kept that was let go of.
    #[test]
    fn staged_targets_are_what_the_descriptors_say() {
        const AT: u64 = 0x7000_0000;
        const SIZE: u64 = super::super::super::RTV_SIZE;
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 9) % n
        };
        let mut table: Vec<Arc<u64>> = (0..40).map(Arc::new).collect();
        let mut kept = Kept::<Vec<Arc<u64>>>::default();
        let mut now = Vec::new();
        let (mut looks, mut binds) = (0, 0);
        // Sets that come again, as passes do.
        let sets: Vec<(Vec<u64>, Option<u64>)> = (0..9)
            .map(|_| ((0..next(5)).map(|_| next(40)).collect(), (next(2) == 0).then(|| next(40))))
            .collect();
        for step in 0..40_000u64 {
            if next(30) == 0 {
                let at = next(40);
                table[at as usize] = Arc::new(1000 + step);
                written(AT + at * SIZE);
            }
            if next(500) == 0 {
                kept.forget();
            }
            let (colors, depth) = &sets[next(9) as usize];
            let names = Names::new(colors.iter().map(|at| AT + at * SIZE), depth.map(|at| AT + at * SIZE));
            let of = |handle: u64| table[((handle - AT) / SIZE) as usize].clone();
            let mut looked = false;
            kept.bind(&mut now, names, |names| {
                looked = true;
                Ok::<_, ()>(names.colors().iter().copied().chain(names.depth()).map(of).collect())
            })
            .unwrap();
            binds += 1;
            looks += u32::from(looked);
            let says: Vec<u64> = colors.iter().chain(depth).map(|&at| *table[at as usize]).collect();
            assert_eq!(now.iter().map(|target| **target).collect::<Vec<_>>(), says, "step {step}");
            assert!(kept.others.len() <= KEPT);
        }
        assert!(looks * 2 < binds, "{looks} looks for {binds}");
        kept.forget();
        now.clear();
        assert!(table.iter().all(|target| Arc::strong_count(target) == 1));
        // What cannot be looked up leaves what is bound.
        let names = Names::new([AT].into_iter(), None);
        kept.bind(&mut now, names, |_| Ok::<_, ()>(vec![table[0].clone()])).unwrap();
        assert!(kept.bind(&mut now, Names::new([AT + SIZE].into_iter(), None), |_| Err(())).is_err());
        assert!(kept.bound == Some(names) && *now[0] == *table[0]);
    }

    /// Who sees that a descriptor was written gets the new one.
    #[test]
    fn staged_targets_beside_a_writer() {
        const AT: u64 = 0x7100_0000;
        let slot = Mutex::new(0u64);
        let (said, stop) = (std::sync::atomic::AtomicU64::new(0), AtomicBool::new(false));
        std::thread::scope(|scope| {
            for _ in 0..3 {
                scope.spawn(|| {
                    let (mut kept, mut now) = (Kept::<u64>::default(), 0);
                    while !stop.load(Acquire) {
                        let at_least = said.load(Acquire);
                        kept.bind(&mut now, Names::new([AT].into_iter(), None), |_| Ok::<_, ()>(*slot.lock().unwrap())).unwrap();
                        assert!(now >= at_least, "{now} after {at_least} was written");
                    }
                });
            }
            for value in 1..100_000 {
                *slot.lock().unwrap() = value;
                written(AT);
                said.store(value, Release);
            }
            stop.store(true, Release);
        });
    }
}