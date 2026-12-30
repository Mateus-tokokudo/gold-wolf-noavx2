//! Scheduling only. Refine the command pieces *after* split has decided which
//! waits are local. Each new job gets the usual ordered Step::Record, its own
//! tickets and full segment entry barrier. Even a local wait spanning a cut
//! still follows its producer on the same lane.

use std::{
    ops::Range,
    sync::atomic::{AtomicU64, Ordering},
    time::Instant,
};

use super::{Command, Execute, Piece, Shared, lock};

pub(super) fn enabled() -> bool {
    crate::live::on(crate::live::Id::Core2PacedRecord)
}

#[derive(Default)]
pub(super) struct Pace {
    // Sequence of the last batch in the *previous group*. One group
    // can contain many batches, so submitted - retired is not a depth.
    pub(super) previous: AtomicU64,
    cuts: AtomicU64,
    fronts: AtomicU64,
    stores: AtomicU64,
    pub(super) shared_jobs: AtomicU64,
    dry_record: AtomicU64,
    dry_title: AtomicU64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Depth {
    Empty,
    Running,
    Buffered,
}

impl Depth {
    fn from_tails(retired: u64, previous: u64, last: u64) -> Self {
        if retired >= last {
            Self::Empty
        } else if retired >= previous {
            Self::Running
        } else {
            Self::Buffered
        }
    }

    pub(super) fn workers(self, all: usize) -> usize {
        // Never park a running job or reduce small pools. When a second
        // group is ready, leave two of six cores for the producers.
        if self == Self::Buffered && all > 4 {
            all - 2
        } else {
            all
        }
    }
}

impl Shared {
    pub(super) fn depth(&self) -> Depth {
        let last = self.submitted.load(Ordering::Acquire);
        let previous = self.pace.previous.load(Ordering::Relaxed);
        Depth::from_tails(self.retired.load(Ordering::Acquire), previous, last)
    }

    /// Intersect a single sleep of the order thread with the current dry
    /// interval. Only this thread clears dry_since, on the next submission.
    /// Retirement includes CPU bookkeeping, so this misses some GPU gaps.
    pub(super) fn dry_sleep(&self, since: Instant, until: Instant, recording: bool) {
        if self.retired.load(Ordering::Acquire) < self.submitted.load(Ordering::Acquire) {
            return;
        }
        if let Some(dry) = *lock(&self.dry_since) {
            let time = until.saturating_duration_since(since.max(dry));
            let slot = if recording {
                &self.pace.dry_record
            } else {
                &self.pace.dry_title
            };
            super::add(slot, time);
        }
    }
}

impl Pace {
    pub(super) fn report(&self, frame: u64, frames: f64) {
        let per = |n: &AtomicU64| n.swap(0, Ordering::Relaxed) as f64 / frames;
        eprintln!(
            "oldwolf core2 paced record | frame={frame} on={} cuts={:.2} short_fronts={:.2} store_cuts={:.2} shared_jobs={:.2} dry_record_ms={:.2} dry_title_ms={:.2}",
            u8::from(enabled()),
            per(&self.cuts),
            per(&self.fronts),
            per(&self.stores),
            per(&self.shared_jobs),
            per(&self.dry_record) / 1e6,
            per(&self.dry_title) / 1e6,
        );
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Edge {
    Draw,
    Break,
    Store,
}

struct Boundary {
    end: usize,
    edge: Edge,
}

pub(super) struct Plan {
    front: bool,
    target: usize,
    draws: Vec<Boundary>,
}

impl Plan {
    pub(super) fn new(depth: Depth) -> Self {
        // A length cut in town covers about 680 draws. Aim for 2-3 jobs,
        // but keep the large batches when there is already a group in reserve.
        Self {
            front: depth == Depth::Empty,
            target: if depth == Depth::Buffered { 512 } else { 256 },
            draws: Vec::new(),
        }
    }

    pub(super) fn refine(
        &mut self,
        execute: &Execute,
        piece: Piece,
        pace: &Pace,
        mut send: impl FnMut(Piece),
    ) {
        let Piece::Commands(range, cut) = piece else {
            send(piece);
            return;
        };
        if range.len() > self.target {
            self.divide(
                range,
                cut,
                pace,
                |at| match execute.command(at) {
                    Command::NativeDraw(_) | Command::DeferredDraw(_) | Command::Draw(_) => Edge::Draw,
                    Command::Write { .. } | Command::CopyMemory { .. } => Edge::Store,
                    _ => Edge::Break,
                },
                send,
            );
        } else {
            send(Piece::Commands(range, cut));
        }
    }

    fn divide(
        &mut self,
        range: Range<usize>,
        cut: &'static str,
        pace: &Pace,
        mut classify: impl FnMut(usize) -> Edge,
        mut send: impl FnMut(Piece),
    ) {
        self.draws.clear();
        for at in range.clone() {
            let edge = classify(at);
            if edge == Edge::Draw {
                self.draws.push(Boundary { end: at + 1, edge });
            } else if let Some(last) = self.draws.last_mut() {
                // Prefer an existing segment end, then a pass end. Leave
                // intervening dispatches and copies in their original order.
                if edge == Edge::Store && last.edge != Edge::Store {
                    *last = Boundary { end: at + 1, edge };
                } else if last.edge == Edge::Draw {
                    last.edge = Edge::Break;
                }
            }
        }
        let mut start = range.start;
        let mut left = self.draws.as_slice();
        while left.len() > self.target {
            let front = std::mem::take(&mut self.front);
            let aim = if front {
                self.target / 2
            } else {
                left.len().div_ceil(left.len().div_ceil(self.target))
            };
            let radius = aim / 4;
            let take = (aim - radius..=aim + radius)
                .min_by_key(|&n| {
                    let cost = match left[n - 1].edge {
                        Edge::Store => 0,
                        Edge::Break => 1,
                        Edge::Draw => 2,
                    };
                    (cost, n.abs_diff(aim))
                })
                .expect("nonempty cut window");
            let split = &left[take - 1];
            pace.cuts.fetch_add(1, Ordering::Relaxed);
            if front {
                pace.fronts.fetch_add(1, Ordering::Relaxed);
            }
            if split.edge == Edge::Store {
                pace.stores.fetch_add(1, Ordering::Relaxed);
            }
            send(Piece::Commands(start..split.end, "paced"));
            start = split.end;
            left = &left[take..];
        }
        send(Piece::Commands(start..range.end, cut));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::direct::{
        RecordedList, Written,
        core2::{Step, split},
    };
    use std::sync::Arc;

    #[test]
    fn counts_groups_not_batches_and_restores_the_full_pool() {
        // 1..=17 was a single submission. The second ends at 19.
        for (retired, previous, last, expected) in [
            (0, 0, 0, Depth::Empty),
            (0, 0, 17, Depth::Running),
            (16, 17, 19, Depth::Buffered),
            (17, 17, 19, Depth::Running),
            (19, 17, 19, Depth::Empty),
        ] {
            let depth = Depth::from_tails(retired, previous, last);
            assert_eq!(depth, expected);
            assert_eq!(depth.workers(6), if retired == 16 { 4 } else { 6 });
            for n in 1..=4 {
                assert_eq!(depth.workers(n), n);
            }
        }
    }

    fn ranges(plan: &mut Plan, stream: &[Edge]) -> Vec<Range<usize>> {
        let mut ranges = Vec::new();
        let end = 13 + stream.len();
        let pace = Pace::default();
        plan.divide(
            13..end,
            "wait",
            &pace,
            |at| stream[at - 13],
            |piece| {
                let Piece::Commands(range, cut) = piece else {
                    panic!("added wait")
                };
                assert_eq!(cut, if range.end == end { "wait" } else { "paced" });
                ranges.push(range);
            },
        );
        assert_eq!(pace.cuts.load(Ordering::Relaxed) as usize, ranges.len() - 1);
        ranges
    }

    #[test]
    fn switch_is_live_and_defaults_off() {
        let def = crate::live::def(crate::live::Id::Core2PacedRecord);
        assert_eq!(def.name, "CORE2_PACED_RECORD");
        assert!(!def.startup_only);
        assert!(matches!(
            def.kind,
            crate::live::Kind::Bool { default_on: false }
        ));
    }

    #[test]
    fn sends_one_short_front_and_balances_the_rest() {
        let mut empty = Plan::new(Depth::Empty);
        let stream = [Edge::Draw; 1024];
        let lengths =
            |ranges: Vec<Range<usize>>| ranges.iter().map(|r| r.len()).collect::<Vec<_>>();
        assert_eq!(lengths(ranges(&mut empty, &stream[..64])), [64]);
        assert_eq!(
            lengths(ranges(&mut empty, &stream)),
            [128, 224, 224, 224, 224]
        );
        assert_eq!(lengths(ranges(&mut empty, &stream)), [256; 4]);
        assert_eq!(
            lengths(ranges(&mut Plan::new(Depth::Buffered), &stream)),
            [512; 2]
        );
        assert_eq!(
            lengths(ranges(&mut Plan::new(Depth::Running), &[Edge::Break; 800])),
            [800]
        );
    }

    #[test]
    fn prefers_stores_then_existing_pass_boundaries() {
        let mut commands = [Edge::Draw; 610];
        commands[121] = Edge::Break;
        commands[152] = Edge::Store;
        commands[153] = Edge::Break;
        let first = |stream: &[Edge]| ranges(&mut Plan::new(Depth::Empty), stream)[0].clone();
        assert_eq!(first(&commands), 13..13 + 153);
        commands[152] = Edge::Draw;
        assert_eq!(first(&commands), 13..13 + 121);
    }

    #[test]
    fn preserves_every_command_in_mixed_runs() {
        let mut seed = 17u32;
        for depth in [Depth::Empty, Depth::Running, Depth::Buffered] {
            for len in (1..=2049).step_by(7).chain([256, 257, 512, 513, 1024]) {
                let stream: Vec<_> = (0..len)
                    .map(|_| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        match seed >> 27 {
                            0 => Edge::Store,
                            1..=4 => Edge::Break,
                            _ => Edge::Draw,
                        }
                    })
                    .collect();
                let mut plan = Plan::new(depth);
                let mut next = 13;
                for r in ranges(&mut plan, &stream) {
                    assert_eq!(r.start, next);
                    assert!(!r.is_empty());
                    next = r.end;
                    let draws = stream[r.start - 13..r.end - 13]
                        .iter()
                        .filter(|&&e| e == Edge::Draw)
                        .count();
                    assert!(draws <= plan.target * 5 / 4);
                }
                assert_eq!(next, 13 + len);
            }
        }
    }

    #[test]
    fn preserves_real_split_local_and_external_waits() {
        let at = 0x1212_8000;
        let write = || Command::Write {
            address: at,
            bytes: 8,
            value: Written::Value(7),
            lease: crate::guest::AddressLease::capture(at, 8),
        };
        let wait = |reference| Command::WaitValue {
            address: at,
            comparison: 3,
            reference,
            wide: true,
        };
        let list = |commands| Arc::new(RecordedList::new(commands, vec![], 0, None));
        let execute = Execute::new(
            vec![
                list(vec![write()]),
                list(vec![wait(7), wait(9), write(), wait(7)]),
            ],
            42,
        );
        let pace = Pace::default();
        let mut plan = Plan::new(Depth::Empty);
        let mut seen = Vec::new();
        split(&execute, 512, |piece| {
            plan.refine(&execute, piece, &pace, |piece| match piece {
                Piece::Commands(r, cut) => seen.push((r, cut)),
                Piece::Wait(Step::WaitValue {
                    address,
                    comparison: 3,
                    reference: 9,
                    wide: true,
                }) => {
                    assert_eq!(address, at);
                    seen.push((2..3, "external"));
                }
                _ => panic!("changed a wait"),
            });
        });
        assert_eq!(
            seen,
            [(0..2, "wait"), (2..3, "external"), (3..5, "execute_end")]
        );
    }
}
