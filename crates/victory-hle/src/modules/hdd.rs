//! Reading the game's archives from a hard disk (`VICTORY_HDD_MODE=1`, live `HDD_MODE`).
//!
//! The title asks for hundreds of small pieces a second, from all over its archives. A solid state disk does
//! not mind; a hard disk has one arm, which moves about a hundred times a second, and twelve readers that
//! take the pieces in the order asked only make it move more. So with this on, the pieces that wait for the
//! disk wait here, and one thread fetches them in the order they lie on it, those close together in one go,
//! into the host's file cache. Only then the readers get them, and each reads its own piece as ever, which no
//! longer needs the disk. This decides when a piece is read, never what the title gets.
//!
//! In a model of a hard disk, fed with the reads of a 23 minute session (run 20270101-195421): the first load
//! 175 s behind at the middle piece as it was, 10 s so; five minutes of driving 2.3 s and nothing. To read more
//! than was asked for, a megabyte around each piece, was worse than doing nothing.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ops::Bound::{Excluded, Unbounded};
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// 0 as the launch says (`VICTORY_HDD_MODE`), 1 on, 2 off.
pub static MODE: AtomicU8 = AtomicU8::new(0);

pub fn on() -> bool {
    static ASKED: LazyLock<bool> = LazyLock::new(|| std::env::var("VICTORY_HDD_MODE").is_ok_and(|v| v.trim() == "1"));
    match MODE.load(Relaxed) {
        0 => *ASKED,
        mode => mode == 1,
    }
}

/// Between two pieces at most this is read along: as long as the arm needs for a small move.
const HOLE: u64 = 128 << 10;
/// And at most this in one go, so that the first piece of it does not wait for the last.
const MOST: u64 = 2 << 20;
/// What matters most to the title goes first, but of so many goes one is for what matters less and one for the
/// least, so that neither waits for ever.
const TURNS: u64 = 8;
const LOOK: Duration = Duration::from_secs(5);

/// Where a piece lies: the file, the offset, and its number, which no other has.
type Place = (u64, u64, u64);

struct Piece<F> {
    lane: u64,
    end: u64,
    file: F,
}

/// The pieces that wait for the disk, by how much they matter.
pub(super) struct Queue<F> {
    waiting: [BTreeMap<Place, Piece<F>>; 3],
    at: Place,
    goes: u64,
    fetched: Fetched,
    told: Told,
}

/// One go of the disk: this much of a file, for these pieces (lane and number).
pub(super) struct Go<F> {
    pub file: F,
    pub from: u64,
    pub to: u64,
    pub pieces: Vec<(u64, u64)>,
    wanted: Vec<(u64, u64, u64)>,
}

impl<F: Clone> Queue<F> {
    pub fn new() -> Self {
        Queue { waiting: Default::default(), at: (0, 0, 0), goes: 0, fetched: Fetched::default(), told: Told::default() }
    }

    #[cfg(test)]
    pub fn goes(&self) -> u64 {
        self.goes
    }

    pub fn len(&self) -> usize {
        self.waiting.iter().map(BTreeMap::len).sum()
    }

    /// A piece that wants the disk. False: it was read lately, the host still has it, and it need not wait.
    pub fn put(&mut self, class: usize, (file, offset, len): (u64, u64, u64), lane: u64, seq: u64, of: F) -> bool {
        if self.fetched.again((file, offset, len)) {
            self.told.found += 1;
            return false;
        }
        self.waiting[class].insert((file, offset, seq), Piece { lane, end: offset + len, file: of });
        true
    }

    /// Takes what the disk reads next: the place that comes next on its way, with all that waits close behind.
    pub fn next(&mut self) -> Option<Go<F>> {
        self.goes += 1;
        let on_the_way = |m: &BTreeMap<Place, Piece<F>>| {
            m.range(self.at..).chain(m.iter()).next().map(|(p, _)| *p)
        };
        let classes = match self.goes % TURNS {
            0 => [0, 1, 2],
            4 => [1, 2, 0],
            _ => [2, 1, 0],
        };
        let first = classes.into_iter().find_map(|class| on_the_way(&self.waiting[class]))?;
        let (number, from, _) = first;
        let (mut to, mut next) = (from, Some(first));
        let (mut of, mut pieces, mut wanted) = (None, Vec::new(), Vec::new());
        while let Some(place) = next {
            let Some(piece) = self.waiting.iter_mut().find_map(|m| m.remove(&place)) else { break };
            to = to.max(piece.end);
            pieces.push((piece.lane, place.2));
            wanted.push((number, place.1, piece.end - place.1));
            of.get_or_insert(piece.file);
            next = self
                .waiting
                .iter()
                .filter_map(|m| m.range((Excluded(place), Unbounded)).next())
                .filter(|(p, piece)| p.0 == number && p.1 <= to + HOLE && piece.end.max(to) - from <= MOST)
                .map(|(p, _)| *p)
                .min();
        }
        self.at = (number, to, 0);
        Some(Go { file: of?, from, to, pieces, wanted })
    }

    /// The disk has done `go`.
    pub fn done(&mut self, go: &Go<F>, took: Duration) {
        for piece in &go.wanted {
            self.fetched.put(*piece);
        }
        self.told.goes += 1;
        self.told.pieces += go.pieces.len() as u64;
        self.told.bytes += go.to - go.from;
        self.told.busy += took;
        let waits = self.len();
        self.told.line(waits);
    }

    /// The lane is closed: nobody waits for its pieces any more.
    pub fn forget(&mut self, lane: u64) {
        for waiting in &mut self.waiting {
            waiting.retain(|_, piece| piece.lane != lane);
        }
    }
}

/// Pieces read lately (file, offset, length), which the host's file cache should still have; the oldest leave
/// first. One that it has dropped all the same is read by its reader, as with the mode off.
#[derive(Default)]
struct Fetched {
    known: HashMap<(u64, u64, u64), u64>,
    order: VecDeque<((u64, u64, u64), u64)>,
    next: u64,
    held: u64,
    most: u64,
    looked: Option<Instant>,
}

impl Fetched {
    fn again(&mut self, piece: (u64, u64, u64)) -> bool {
        let Some(number) = self.known.get_mut(&piece) else { return false };
        self.next += 1;
        *number = self.next;
        self.order.push_back((piece, self.next));
        self.trim();
        true
    }

    fn put(&mut self, piece: (u64, u64, u64)) {
        if self.looked.is_none_or(|t| t.elapsed() > LOOK) {
            self.looked = Some(Instant::now());
            // The cache lives in the free memory, with everything else the PC reads.
            self.most = free_memory() / 2;
        }
        self.next += 1;
        if self.known.insert(piece, self.next).is_none() {
            self.held += piece.2;
        }
        self.order.push_back((piece, self.next));
        self.trim();
    }

    fn trim(&mut self) {
        while self.held > self.most || self.order.len() > 4 * self.known.len() + 1024 {
            let Some((piece, number)) = self.order.pop_front() else { return };
            if self.known.get(&piece) == Some(&number) {
                self.known.remove(&piece);
                self.held -= piece.2;
            }
        }
    }
}

/// Free memory of the PC in bytes.
fn free_memory() -> u64 {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    // SAFETY: a plain call with its structure's size set.
    if unsafe { GlobalMemoryStatusEx(&mut status) } != 0 { status.ullAvailPhys } else { 0 }
}

/// For the log line, every 5 s while the disk is asked.
#[derive(Default)]
struct Told {
    since: Option<Instant>,
    goes: u64,
    pieces: u64,
    bytes: u64,
    found: u64,
    busy: Duration,
}

impl Told {
    fn line(&mut self, waits: usize) {
        let secs = self.since.get_or_insert_with(Instant::now).elapsed().as_secs_f64();
        if secs < LOOK.as_secs_f64() {
            return;
        }
        eprintln!(
            "oldwolf hdd mode | {:.0} pieces a second in {:.0} goes, {:.1} MB/s, {:.1} ms a go, disk busy {:.0} % | \
             {:.0} pieces a second were read lately | waiting now: {waits}",
            self.pieces as f64 / secs,
            self.goes as f64 / secs,
            self.bytes as f64 / secs / 1e6,
            self.busy.as_secs_f64() * 1e3 / self.goes.max(1) as f64,
            self.busy.as_secs_f64() / secs * 100.0,
            self.found as f64 / secs,
        );
        *self = Told { since: Some(Instant::now()), ..Told::default() };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const K: u64 = 1 << 10;

    fn take(queue: &mut Queue<u64>) -> Option<(u64, u64, u64, Vec<u64>)> {
        queue.next().map(|go| (go.file, go.from / K, go.to / K, go.pieces.iter().map(|p| p.1).collect()))
    }

    #[test]
    fn the_disk_goes_forward_and_takes_neighbours_along() {
        let mut q = Queue::new();
        for (seq, (file, at)) in [(2, 50), (1, 9000), (1, 100), (1, 20), (1, 300), (1, 20)].into_iter().enumerate() {
            assert!(q.put(1, (file, at * K, 30 * K), 7, seq as u64, file));
        }
        assert_eq!(take(&mut q), Some((1, 20, 130, vec![3, 5, 2])), "a hole of 50 KB is read along, twice the same is one");
        // One that came behind the arm waits for the next round.
        q.put(1, (1, 0, K), 7, 9, 1);
        assert_eq!(take(&mut q), Some((1, 300, 330, vec![4])), "170 KB are too far");
        assert_eq!(take(&mut q), Some((1, 9000, 9030, vec![1])));
        assert_eq!(take(&mut q), Some((2, 50, 80, vec![0])));
        assert_eq!(take(&mut q), Some((1, 0, 1, vec![9])));
        assert_eq!(take(&mut q), None);
    }

    #[test]
    fn one_go_is_not_endless_and_what_matters_goes_first() {
        let mut q = Queue::new();
        for i in 0..200 {
            q.put(0, (1, i * 32 * K, 32 * K), 7, i, 1);
        }
        q.put(2, (5, 0, K), 7, 999, 5);
        assert_eq!(take(&mut q).unwrap().0, 5);
        let mut all = 0;
        while let Some((_, from, to, pieces)) = take(&mut q) {
            assert!((to - from) * K <= MOST && !pieces.is_empty());
            all += pieces.len();
        }
        assert_eq!(all, 200);
        // A piece larger than one go is read whole.
        q.put(1, (1, 0, 5 * MOST), 7, 1, 1);
        assert_eq!(take(&mut q).unwrap().2, 5 * MOST / K);
        // And what matters least is not left for ever.
        for i in 0..100 {
            q.put(2, (1, i * 1024 * K, K), 7, i, 1);
        }
        q.put(0, (1, 50 * 1024 * K + 600 * K, K), 7, 777, 1);
        q.put(1, (1, 70 * 1024 * K + 600 * K, K), 7, 888, 1);
        let turns: Vec<_> = std::iter::from_fn(|| take(&mut q)).collect();
        for seq in [777, 888] {
            assert!(turns.iter().position(|go| go.3 == [seq]).unwrap() < 9, "{turns:?}");
        }
    }

    #[test]
    fn what_was_read_lately_does_not_wait_and_a_closed_lane_neither() {
        let mut q = Queue::new();
        assert!(q.put(1, (1, 0, K), 7, 1, 1));
        let go = q.next().unwrap();
        assert!(q.put(1, (1, 0, K), 7, 2, 1), "not before it is there");
        q.done(&go, Duration::ZERO);
        assert!(!q.put(1, (1, 0, K), 7, 3, 1));
        assert!(q.put(1, (1, 0, 2 * K), 8, 4, 1));
        q.forget(7);
        assert_eq!(take(&mut q).unwrap().3, [4]);
        assert_eq!(q.len(), 0);
        let mut f = Fetched { most: 10 * K, looked: Some(Instant::now()), ..Fetched::default() };
        for i in 0..5000 {
            f.put((1, i, K));
            assert!(f.again((1, 0, K)), "used all the time");
        }
        assert!(f.held <= 10 * K && f.known.len() <= 10 && !f.again((1, 9, K)) && f.order.len() <= 1100);
    }
}
