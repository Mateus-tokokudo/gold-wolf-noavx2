//! What the living copies cover (`COPIES_BY_PLACE`).
//!
//! Before the card stores into title memory in place, somebody asks whether a copy
//! of it lies anywhere. That went through all copies, each with its buffer and its
//! sections, for each store: two hundredths of a processor in the fast drive of run
//! 1749. Copies come and go seldom beside that, so what they cover together is made
//! once after each change, and asked by halves.

use std::sync::{
    RwLock,
    atomic::{AtomicU64, Ordering::{Acquire, Release}},
};

/// Ranges of sections, and of the title's addresses as section zero.
#[derive(Default)]
pub(super) struct Covered {
    /// In order, and none touches the next of its section.
    spans: Vec<(u64, u64, u64)>,
}

impl Covered {
    pub(super) fn new(mut spans: Vec<(u64, u64, u64)>) -> Self {
        spans.retain(|&(_, start, end)| start < end);
        spans.sort_unstable();
        spans.dedup_by(|next, last| {
            let joins = next.0 == last.0 && next.1 <= last.2;
            if joins {
                last.2 = last.2.max(next.2);
            }
            joins
        });
        Self { spans }
    }

    /// Whether one of them lies over `start..end`.
    pub(super) fn over(&self, section: u64, start: u64, end: u64) -> bool {
        let behind = self.spans.partition_point(|&(other, _, stop)| (other, stop) <= (section, start));
        start < end && self.spans.get(behind).is_some_and(|&(other, first, _)| other == section && first < end)
    }

    pub(super) fn has_sections(&self) -> bool {
        self.spans.last().is_some_and(|span| span.0 != 0)
    }
}

/// Goes up behind each change of the copies.
static CHANGES: AtomicU64 = AtomicU64::new(1);
static MADE: RwLock<(u64, Covered)> = RwLock::new((0, Covered { spans: Vec::new() }));

pub(super) fn changed() {
    CHANGES.fetch_add(1, Release);
}

/// Asks what is covered now; `all` gives the ranges of every copy.
pub(super) fn ask<R>(all: impl Fn() -> Vec<(u64, u64, u64)>, question: impl FnOnce(&Covered) -> R) -> R {
    let now = CHANGES.load(Acquire);
    {
        let made = MADE.read().unwrap_or_else(|e| e.into_inner());
        if made.0 == now {
            return question(&made.1);
        }
    }
    let covered = Covered::new(all());
    let answer = question(&covered);
    let mut made = MADE.write().unwrap_or_else(|e| e.into_inner());
    // Whoever was faster may know of more.
    if made.0 < now {
        *made = (now, covered);
    }
    answer
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copies_by_place_say_what_each_says() {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 9) % n
        };
        let mut hits = 0;
        for _ in 0..400 {
            let spans: Vec<_> = (0..next(60))
                .map(|_| {
                    let start = next(4000);
                    (next(4), start, start + next(90))
                })
                .collect();
            let covered = Covered::new(spans.clone());
            assert!(covered.spans.windows(2).all(|two| (two[0].0, two[0].2) < (two[1].0, two[1].1)));
            assert_eq!(covered.has_sections(), spans.iter().any(|&(section, start, end)| section != 0 && start < end));
            for _ in 0..200 {
                let (section, start) = (next(5), next(4200));
                let end = start + next(60);
                let is = start < end && spans.iter().any(|&(s, a, b)| s == section && a < b && a < end && start < b);
                assert_eq!(covered.over(section, start, end), is, "{section} {start}..{end} in {spans:?}");
                hits += u32::from(is);
            }
        }
        assert!(hits > 5_000, "{hits}");
    }
}