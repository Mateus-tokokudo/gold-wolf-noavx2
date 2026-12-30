//! What the title loads, and how much of it a second time (`LOADS_COUNTED`).
//!
//! In the fast drive of run 1749 unpacking and reading took half a processor, for
//! some eight hundred loads a frame. If the title throws away what it loads again
//! a moment later, its budget is the place to look, or a store of what is unpacked.

use std::{
    collections::HashMap,
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
    },
    time::Instant,
};

pub static ON: AtomicBool = AtomicBool::new(false);

/// Loaded again after at most so many milliseconds; the last for all others.
const AFTER: [u32; 4] = [2_000, 10_000, 60_000, 600_000];
/// Loads known at most. More are counted, and not known again.
const KNOWN: usize = 1 << 20;

/// Loads, KiB packed, KiB unpacked, those from memory, the known ones. Then for each
/// of `AFTER` and for later: loads again and their KiB unpacked.
static COUNTS: [AtomicU64; 5 + 2 * (AFTER.len() + 1)] = [const { AtomicU64::new(0) }; 5 + 2 * (AFTER.len() + 1)];

/// Where a load's processor time goes, in cycles of its thread: between two loads
/// (the queue, its lock, being woken), the whole load, and in it reading,
/// unpacking and telling the GPU side. What is left of the whole is the pages'
/// view and list. A core shared with others does not count here.
#[derive(Clone, Copy)]
pub(super) enum Part {
    Between,
    Whole,
    Read,
    Unpack,
    Tell,
}
static CYCLES: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Cycles the calling thread has run; 0 while nothing is counted.
fn cycles() -> u64 {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> isize;
        fn QueryThreadCycleTime(thread: isize, cycles: *mut u64) -> i32;
    }
    if !ON.load(Relaxed) {
        return 0;
    }
    let mut n = 0;
    // SAFETY: the calling thread's own handle, and a place for the number.
    unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut n) };
    n
}

/// Counts what the calling thread runs until this is dropped.
pub(super) struct Spent(Part, u64);

pub(super) fn spent(part: Part) -> Spent {
    Spent(part, cycles())
}

impl Drop for Spent {
    fn drop(&mut self) {
        let now = if self.1 == 0 { 0 } else { cycles() };
        if now > self.1 {
            CYCLES[self.0 as usize].fetch_add(now - self.1, Relaxed);
        }
    }
}

/// Milliseconds in a cycle of [`cycles`], which run with the time stamp counter.
fn ms_per_cycle() -> f64 {
    // SAFETY: only reads the counter.
    let tsc = || unsafe { std::arch::x86_64::_rdtsc() };
    static FIRST: OnceLock<(Instant, u64)> = OnceLock::new();
    let &(at, first) = FIRST.get_or_init(|| (Instant::now(), tsc()));
    let run = tsc().saturating_sub(first);
    if run == 0 { 0.0 } else { at.elapsed().as_secs_f64() * 1e3 / run as f64 }
}

/// File, place, length.
type Key = (usize, u64, u32);

#[derive(Default)]
struct Known(HashMap<Key, u32>);

impl Known {
    /// When this was loaded the last time, by the same clock as `now`.
    fn last(&mut self, key: Key, now: u32) -> Option<u32> {
        match self.0.get_mut(&key) {
            Some(at) => Some(std::mem::replace(at, now)),
            None => {
                if self.0.len() < KNOWN {
                    self.0.insert(key, now);
                }
                None
            }
        }
    }
}

fn place(waited: u32) -> usize {
    5 + 2 * AFTER.iter().position(|&most| waited <= most).unwrap_or(AFTER.len())
}

/// `file`: none if it comes from memory.
pub(super) fn note(file: Option<usize>, offset: u64, packed: u32, unpacked: u64) {
    if !ON.load(Relaxed) {
        return;
    }
    static STARTED: OnceLock<Instant> = OnceLock::new();
    static SEEN: OnceLock<Mutex<Known>> = OnceLock::new();
    let now = STARTED.get_or_init(Instant::now).elapsed().as_millis() as u32;
    let add = |at: usize, n: u64| COUNTS[at].fetch_add(n, Relaxed);
    add(0, 1);
    add(1, u64::from(packed) >> 10);
    add(2, unpacked >> 10);
    let Some(file) = file else {
        add(3, 1);
        return;
    };
    let seen = SEEN.get_or_init(Default::default);
    let (last, known) = {
        let mut seen = seen.lock().unwrap_or_else(|e| e.into_inner());
        (seen.last((file, offset, packed), now), seen.0.len())
    };
    COUNTS[4].store(known as u64, Relaxed);
    if let Some(last) = last {
        let at = place(now.saturating_sub(last));
        add(at, 1);
        add(at + 1, unpacked >> 10);
    }
}

/// Since the last call, for each of `frames`.
pub fn report(frame: u64, frames: f64) {
    if !ON.load(Relaxed) {
        return;
    }
    let per = |at: usize| COUNTS[at].swap(0, Relaxed) as f64 / frames.max(1.0);
    let [loads, packed, unpacked, memory] = std::array::from_fn(per);
    let known = COUNTS[4].load(Relaxed);
    let again: Vec<String> = (0..=AFTER.len())
        .map(|i| {
            let after = AFTER.get(i).map_or("later".to_owned(), |most| format!("in_{}s", most / 1000));
            format!("{after}={:.1} kib={:.0}", per(5 + 2 * i), per(6 + 2 * i))
        })
        .collect();
    eprintln!(
        "oldwolf title loads per frame | frame={frame} loads={loads:.1} packed_kib={packed:.0} unpacked_kib={unpacked:.0} from_memory={memory:.1} known={known} | again {}",
        again.join(" "),
    );
    let ms = ms_per_cycle() / frames.max(1.0);
    let [between, whole, read, unpack, tell] = std::array::from_fn(|i| CYCLES[i].swap(0, Relaxed) as f64 * ms);
    eprintln!(
        "oldwolf title loads cpu | frame={frame} between_ms={between:.2} whole_ms={whole:.2} read_ms={read:.2} unpack_ms={unpack:.2} tell_ms={tell:.2} rest_ms={:.2}",
        (whole - read - unpack - tell).max(0.0),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_load_is_known_again() {
        let mut known = Known::default();
        assert_eq!(known.last((1, 0x1_0000, 500), 10), None);
        assert_eq!(known.last((1, 0x1_0000, 501), 11), None);
        assert_eq!(known.last((1, 0x1_0000, 500), 1_900), Some(10));
        assert_eq!(known.last((1, 0x1_0000, 500), 2_000), Some(1_900));
        assert_eq!([0, 2_000, 2_001, 60_000, 600_000, 600_001].map(place), [5, 5, 7, 9, 11, 13]);
    }
}