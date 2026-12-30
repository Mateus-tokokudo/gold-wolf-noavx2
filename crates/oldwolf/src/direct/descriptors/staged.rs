//! What several threads do together before any of them goes on.
//!
//! The title makes some hundred textures a frame when the picture moves fast.
//! A recorder gives each its small picture before it goes on, and the other
//! recorders waited for it: three times as long, all in all, as the work took
//! (runs 1740 and 1741).

use std::sync::{
    Condvar, Mutex, MutexGuard,
    atomic::{AtomicU64, Ordering},
};

use super::authored::Apart;

/// How many somebody takes at once: a part of what is there, so that all are
/// done at about the same time.
const PART: (usize, usize) = (4, 64);

/// Taken together, the nanoseconds somebody waited for others, and the parts.
static WORK: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

#[derive(Default)]
struct Parts {
    next: u64,
    /// Those somebody has taken and is not through with.
    open: Vec<u64>,
}

pub(super) struct Staged<T> {
    waiting: Apart<Mutex<Vec<T>>>,
    /// Held by who goes through all of them alone.
    parts: Apart<Mutex<Parts>>,
    through: Condvar,
}

impl<T> Default for Staged<T> {
    fn default() -> Self {
        Self { waiting: Apart::default(), parts: Apart::default(), through: Condvar::new() }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Says that a part is done, also when it was not.
struct Taken<'a, T> {
    of: &'a Staged<T>,
    part: u64,
}

impl<T> Drop for Taken<'_, T> {
    fn drop(&mut self) {
        lock(&self.of.parts.0).open.retain(|&part| part != self.part);
        self.of.through.notify_all();
    }
}

impl<T> Staged<T> {
    /// One more, unless there are `most`.
    pub(super) fn push(&self, one: T, most: usize) {
        let mut waiting = lock(&self.waiting.0);
        if waiting.len() < most {
            waiting.push(one);
        }
    }

    /// When this returns, `each` is through with all that was pushed before the
    /// call, here or on another thread. `share`: those who come meanwhile take
    /// a part of it, and otherwise they wait.
    pub(super) fn settle(&self, share: bool, mut each: impl FnMut(T)) {
        let started = std::time::Instant::now();
        let mut parts = lock(&self.parts.0);
        let mut waited = started.elapsed();
        if share {
            loop {
                let mine: Vec<T> = {
                    let mut waiting = lock(&self.waiting.0);
                    let many = (waiting.len() / 12).clamp(PART.0, PART.1).min(waiting.len());
                    waiting.drain(..many).collect()
                };
                if mine.is_empty() {
                    break;
                }
                WORK[0].fetch_add(mine.len() as u64, Ordering::Relaxed);
                WORK[2].fetch_add(1, Ordering::Relaxed);
                let taken = Taken { of: self, part: parts.next };
                parts.next += 1;
                parts.open.push(taken.part);
                drop(parts);
                mine.into_iter().for_each(&mut each);
                drop(taken);
                parts = lock(&self.parts.0);
            }
        }
        // Parts taken from here on are not ours to wait for, except when we have
        // left some for others to take.
        let ours = if share { parts.next } else { u64::MAX };
        if parts.open.iter().any(|&part| part < ours) {
            let started = std::time::Instant::now();
            while parts.open.iter().any(|&part| part < ours) {
                parts = self.through.wait(parts).unwrap_or_else(|e| e.into_inner());
            }
            waited += started.elapsed();
        }
        if !share {
            let all = std::mem::take(&mut *lock(&self.waiting.0));
            WORK[0].fetch_add(all.len() as u64, Ordering::Relaxed);
            WORK[2].fetch_add(u64::from(!all.is_empty()), Ordering::Relaxed);
            all.into_iter().for_each(each);
        }
        drop(parts);
        WORK[1].fetch_add(waited.as_nanos() as u64, Ordering::Relaxed);
    }
}

pub(in crate::direct) fn report(frame: u64, frames: f64) {
    let [many, waited, parts] = std::array::from_fn(|i| WORK[i].swap(0, Ordering::Relaxed) as f64 / frames.max(1.0));
    eprintln!(
        "oldwolf core2 new textures seen to per frame | frame={frame} together={} | textures={many:.1} parts={parts:.1} waited_ms={:.2}",
        u8::from(crate::live::on(crate::live::Id::StagedTogether)), waited * 1e-6,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Nobody goes on before what was there when they came is done.
    #[test]
    fn staged_is_through_when_it_returns() {
        const THREADS: usize = 4;
        const EACH: usize = 3_000;
        for mode in 0..3 {
            let staged = Staged::default();
            let done: Vec<AtomicU64> = (0..THREADS * EACH).map(|_| AtomicU64::new(0)).collect();
            std::thread::scope(|scope| {
                for thread in 0..THREADS {
                    let (staged, done) = (&staged, &done);
                    scope.spawn(move || {
                        for i in 0..EACH {
                            let one = thread * EACH + i;
                            staged.push(one, usize::MAX);
                            if i % 37 != 0 && i != EACH - 1 {
                                continue;
                            }
                            // The last one: the switch goes on and off.
                            let share = mode == 1 || mode == 2 && i % 2 == 0;
                            staged.settle(share, |one| {
                                if one % 64 == 0 {
                                    std::thread::yield_now();
                                }
                                done[one].fetch_add(1, Ordering::Release);
                            });
                            let mine = &done[thread * EACH..=one];
                            assert!(mine.iter().all(|one| one.load(Ordering::Acquire) == 1), "mode {mode}");
                        }
                    });
                }
            });
            assert!(done.iter().all(|one| one.load(Ordering::Acquire) == 1), "each once");
        }
    }

    /// Who falls over holds nobody up.
    #[test]
    fn staged_goes_on_after_a_panic() {
        let staged = Staged::default();
        (0..100).for_each(|i| staged.push(i, 100));
        staged.push(100, 100);
        let fell = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| staged.settle(true, |_| panic!("on purpose"))));
        assert!(fell.is_err());
        let mut seen = Vec::new();
        staged.settle(true, |one| seen.push(one));
        assert_eq!(seen, (8..100).collect::<Vec<_>>());
    }
}
