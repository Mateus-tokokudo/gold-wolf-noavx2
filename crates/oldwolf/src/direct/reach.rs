//! The descriptors a command may use, for tables its program indexes itself.
//!
//! A program can pick a table entry on the GPU, so every slot of such a table
//! counts as used, up to 256 of each. Preparing a draw wrote them all out one
//! by one, sorted them, and the recorder went through them again: a fifth of
//! what the title's recording threads did in run core2-09, for lists that are
//! nearly the same from draw to draw. On the console the draw holds the start
//! of the table and nothing else.
//!
//! So a command keeps its tables as they are, a start and a count, and who
//! needs the slots walks them.

use smallvec::SmallVec;

use super::descriptors::FastSet;

const STEP: u64 = 32;

/// `count` descriptors in a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct Run {
    pub(super) start: u64,
    pub(super) count: u32,
}

impl Run {
    fn end(self) -> u64 {
        self.start + u64::from(self.count) * STEP
    }

    fn holds(self, at: u64) -> bool {
        at >= self.start && at < self.end() && (at - self.start).is_multiple_of(STEP)
    }

    pub(super) fn slots(self) -> impl Iterator<Item = u64> + Clone {
        (0..u64::from(self.count)).map(move |index| self.start + index * STEP)
    }
}

/// Descriptor slots, each once after [`Reach::settle`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Reach {
    /// A draw has a few of each, so they lie in the draw itself: made by one
    /// thread and let go of by another, a list apart costs both.
    single: SmallVec<[u64; 4]>,
    runs: SmallVec<[Run; 4]>,
}

/// No slot at all.
pub(super) static NOTHING: Reach = Reach { single: SmallVec::new_const(), runs: SmallVec::new_const() };

impl Reach {
    pub(super) fn push(&mut self, at: u64) {
        self.single.push(at);
    }

    pub(super) fn push_run(&mut self, start: u64, count: u32) {
        if count != 0 {
            self.runs.push(Run { start, count });
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.single.is_empty() && self.runs.is_empty()
    }

    pub(in crate::direct) fn clear(&mut self) {
        self.single.clear();
        self.runs.clear();
    }

    pub(in crate::direct) fn copy_from(&mut self, other: &Self) {
        self.single.clear();
        self.single.extend_from_slice(&other.single);
        self.runs.clear();
        self.runs.extend_from_slice(&other.runs);
    }

    /// Where it ends now, for [`Reach::cut`].
    pub(super) fn mark(&self) -> (usize, usize) {
        (self.single.len(), self.runs.len())
    }

    /// Takes back what came after `mark`.
    pub(super) fn cut(&mut self, mark: (usize, usize)) {
        self.single.truncate(mark.0);
        self.runs.truncate(mark.1);
    }

    /// Puts it in order and joins what overlaps.
    pub(super) fn settle(&mut self) {
        if self.runs.len() > 1 {
            // Heaps whose slots do not line up apart from each other.
            self.runs.sort_unstable_by_key(|run| (run.start % STEP, run.start));
            let mut kept = 0;
            for next in 1..self.runs.len() {
                let (last, run) = (self.runs[kept], self.runs[next]);
                if run.start % STEP == last.start % STEP && run.start <= last.end() {
                    let end = last.end().max(run.end());
                    self.runs[kept].count = ((end - last.start) / STEP) as u32;
                } else {
                    kept += 1;
                    self.runs[kept] = run;
                }
            }
            self.runs.truncate(kept + 1);
        }
        if self.single.len() > 1 {
            self.single.sort_unstable();
            self.single.dedup();
        }
        if !self.runs.is_empty() && !self.single.is_empty() {
            let runs = &self.runs;
            self.single.retain(|&mut at| !runs.iter().any(|run| run.holds(at)));
        }
    }

    pub(super) fn single(&self) -> &[u64] {
        &self.single
    }

    pub(super) fn runs(&self) -> &[Run] {
        &self.runs
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = u64> + '_ {
        self.single.iter().copied().chain(self.runs.iter().flat_map(|run| run.slots()))
    }

    /// The first and last slot.
    pub(super) fn bounds(&self) -> Option<(u64, u64)> {
        let runs = self.runs.iter().map(|run| (run.start, run.end() - STEP));
        self.single.iter().map(|&at| (at, at)).chain(runs)
            .reduce(|(low, high), (first, last)| (low.min(first), high.max(last)))
    }

    /// Whether one of `slots` is in it.
    pub(super) fn touches(&self, slots: &FastSet<u64>) -> bool {
        if slots.is_empty() {
            return false;
        }
        self.single.iter().any(|at| slots.contains(at))
            || if slots.len() < self.runs.iter().map(|run| run.count as usize).sum() {
                slots.iter().any(|&at| self.runs.iter().any(|run| run.holds(at)))
            } else {
                self.runs.iter().any(|run| run.slots().any(|at| slots.contains(&at)))
            }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small generator, the same every time.
    fn numbers(mut state: u64) -> impl FnMut(u64) -> u64 {
        move |below| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % below
        }
    }

    #[test]
    fn says_the_same_as_the_list_it_replaces() {
        for seed in 1..400 {
            let mut next = numbers(seed * 0x9e37_79b9);
            let (mut reach, mut list) = (Reach::default(), Vec::new());
            for _ in 0..next(9) {
                // Two heaps whose slots do not line up.
                let start = 0x1_0000 + next(64) * STEP + next(2) * 16;
                if next(3) == 0 {
                    reach.push(start);
                    list.push(start);
                } else {
                    let count = next(20) as u32;
                    reach.push_run(start, count);
                    list.extend(Run { start, count }.slots());
                }
            }
            reach.settle();
            list.sort_unstable();
            list.dedup();
            assert_eq!(reach.is_empty(), list.is_empty());
            assert_eq!(reach.bounds(), list.first().map(|&first| (first, *list.last().unwrap())));
            let mut slots: Vec<u64> = reach.iter().collect();
            slots.sort_unstable();
            assert_eq!(slots, list, "seed {seed}");
            for size in [1, 3, 200] {
                let set: FastSet<u64> = (0..size).map(|_| 0x1_0000 + next(90) * 16).collect();
                assert_eq!(reach.touches(&set), list.iter().any(|at| set.contains(at)), "seed {seed}");
            }
        }
    }

    #[test]
    fn a_cut_takes_back_what_came_after_the_mark() {
        let mut reach = Reach::default();
        reach.push(32);
        reach.push_run(64, 2);
        let before = reach.clone();
        let mark = reach.mark();
        reach.push(320);
        reach.push_run(640, 9);
        reach.cut(mark);
        assert_eq!(reach, before);
    }
}
