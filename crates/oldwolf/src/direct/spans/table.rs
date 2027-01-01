//! Spans in a table, for `CORE2_SPAN_TABLE`.
//!
//! A recorder met about two thousand stretches of memory a frame and knew the
//! last 32 of them, so it looked six thousand times a frame for one it had
//! had before, about a microsecond each. Here it knows some hundred, and
//! finds them by the 64 KiB an address is in.

/// What is known of a stretch of the title's memory.
pub(super) trait Stretch {
    fn reach(&self) -> (u64, u64);
    fn find(&self, address: u64, bytes: u64) -> Option<u64>;
    /// Whether it is still so. No may be wrong.
    fn holds(&self) -> bool;
}

const ROOM: usize = 2048;
const GRANULE_BITS: u32 = 16;
const PLACE_BITS: u32 = 14;

struct Kept<S> {
    stretch: S,
    /// A buffer of ours.
    own: bool,
    /// The epoch it was last known to hold in.
    seen: u64,
}

pub(super) struct Table<S> {
    kept: Vec<Option<Kept<S>>>,
    /// Where they are, for who has to look at all.
    reach: Reach,
    /// By a hash of the 64 KiB: which (above) and where in `kept` (below).
    places: Vec<u64>,
    free: Vec<usize>,
    owned: Vec<usize>,
    last: usize,
    oldest: usize,
}

/// Where stretches begin and end, side by side. Nothing is in [`NOWHERE`], and
/// both are filled up with it to whole rows.
#[derive(Default)]
struct Reach {
    from: Vec<u64>,
    to: Vec<u64>,
}

const NOWHERE: (u64, u64) = (i64::MAX as u64, 0);
const ROW: usize = 16;

impl Reach {
    fn set(&mut self, at: usize, (from, to): (u64, u64)) {
        if at >= self.from.len() {
            let rows = (at + 1).next_multiple_of(ROW);
            self.from.resize(rows, NOWHERE.0);
            self.to.resize(rows, NOWHERE.1);
        }
        (self.from[at], self.to[at]) = (from, to);
    }

    /// The first one from `start` on that `address..end` is in.
    fn next(&self, start: usize, address: u64, end: u64) -> Option<usize> {
        #[cfg(target_feature = "avx2")]
        if address <= end && end <= i64::MAX as u64 && crate::live::on(crate::live::Id::Core2SpanRows) {
            return self.next_by_rows(start, address, end);
        }
        let both = self.from.iter().zip(&self.to).enumerate().skip(start);
        both.into_iter().find(|(_, (from, to))| **from <= address && end <= **to).map(|(at, _)| at)
    }

    /// The same for 16 at once: a frame in which the title streams asks some
    /// ten thousand times, and there are up to 512.
    #[cfg(target_feature = "avx2")]
    fn next_by_rows(&self, start: usize, address: u64, end: u64) -> Option<usize> {
        use std::arch::x86_64::*;
        let mut wanted = u32::MAX << (start % ROW);
        for (row, (from, to)) in self.from.chunks_exact(ROW).zip(self.to.chunks_exact(ROW)).enumerate().skip(start / ROW) {
            // SAFETY: the feature is there, and 16 numbers in each. All are
            // below 2^63, or the comparisons would be wrong.
            let outside = unsafe {
                let (address, end) = (_mm256_set1_epi64x(address as i64), _mm256_set1_epi64x(end as i64));
                let four = |at: usize| {
                    let from = _mm256_loadu_si256(from.as_ptr().add(at).cast());
                    let to = _mm256_loadu_si256(to.as_ptr().add(at).cast());
                    _mm256_or_si256(_mm256_cmpgt_epi64(from, address), _mm256_cmpgt_epi64(end, to))
                };
                let bits = |at: usize| _mm256_movemask_pd(_mm256_castsi256_pd(four(at))) as u32;
                bits(0) | bits(4) << 4 | bits(8) << 8 | bits(12) << 12
            };
            let inside = !outside & wanted & ((1 << ROW) - 1);
            if inside != 0 {
                return Some(row * ROW + inside.trailing_zeros() as usize);
            }
            wanted = u32::MAX;
        }
        None
    }
}

impl<S> Default for Table<S> {
    fn default() -> Self {
        Self {
            kept: Vec::new(),
            reach: Reach::default(),
            places: vec![0; 1 << PLACE_BITS],
            free: Vec::new(),
            owned: Vec::new(),
            last: 0,
            oldest: 0,
        }
    }
}

fn place(granule: u64) -> usize {
    (granule.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - PLACE_BITS)) as usize
}

impl<S: Stretch> Table<S> {
    /// Where `[address, address + bytes)` is in the buffer of one that holds
    /// in `epoch`, which [`Self::last`] gives.
    #[inline]
    pub(super) fn find(&mut self, address: u64, bytes: u64, ours: bool, epoch: u64) -> Option<u64> {
        if let Some(offset) = self.at(self.last, address, bytes, ours, epoch) {
            return Some(offset);
        }
        let granule = address >> GRANULE_BITS;
        let noted = self.places[place(granule)];
        if noted != 0
            && noted >> 16 == granule
            && let Some(offset) = self.at((noted & 0xffff) as usize, address, bytes, ours, epoch)
        {
            self.last = (noted & 0xffff) as usize;
            return Some(offset);
        }
        self.find_slow(address, bytes, ours, epoch)
    }

    #[inline]
    fn at(&mut self, at: usize, address: u64, bytes: u64, ours: bool, epoch: u64) -> Option<u64> {
        let kept = self.kept.get_mut(at)?.as_mut().filter(|kept| ours || !kept.own)?;
        let offset = kept.stretch.find(address, bytes)?;
        if kept.seen != epoch {
            if !kept.stretch.holds() {
                self.drop_at(at);
                return None;
            }
            kept.seen = epoch;
        }
        Some(offset)
    }

    fn find_slow(&mut self, address: u64, bytes: u64, ours: bool, epoch: u64) -> Option<u64> {
        let end = address.checked_add(bytes)?;
        let mut from = 0;
        while let Some(at) = self.reach.next(from, address, end) {
            if let Some(offset) = self.at(at, address, bytes, ours, epoch) {
                self.note(address, at);
                return Some(offset);
            }
            from = at + 1;
        }
        None
    }

    fn note(&mut self, address: u64, at: usize) {
        let granule = address >> GRANULE_BITS;
        self.places[place(granule)] = granule << 16 | at as u64;
        self.last = at;
    }

    /// Remembers one that `address` is in and that was found in `epoch` or
    /// later. Whether another had to go for it.
    pub(super) fn keep(&mut self, address: u64, stretch: S, own: bool, epoch: u64) -> bool {
        let reach = stretch.reach();
        let mut full = false;
        let at = self.free.pop().unwrap_or_else(|| {
            if self.kept.len() < ROOM {
                self.kept.push(None);
                return self.kept.len() - 1;
            }
            full = true;
            self.oldest = (self.oldest + 1) % ROOM;
            self.oldest
        });
        self.kept[at] = Some(Kept { stretch, own, seen: epoch });
        self.reach.set(at, reach);
        if own {
            self.owned.push(at);
        }
        self.note(address, at);
        full
    }

    /// The one found or kept last.
    #[inline]
    pub(super) fn last(&mut self) -> &mut S {
        &mut self.kept[self.last].as_mut().expect("the one just found").stretch
    }

    pub(super) fn last_with_own(&mut self) -> (&mut S, bool) {
        let entry = self.kept[self.last].as_mut().expect("the one just found");
        (&mut entry.stretch, entry.own)
    }

    fn drop_at(&mut self, at: usize) {
        if self.kept[at].take().is_some() {
            self.reach.set(at, NOWHERE);
            self.free.push(at);
        }
    }

    /// Lets go of the buffers of ours.
    pub(super) fn drop_own(&mut self) {
        while let Some(at) = self.owned.pop() {
            if self.kept[at].as_ref().is_some_and(|kept| kept.own) {
                self.drop_at(at);
            }
        }
    }

    /// Lets go of all but some.
    pub(super) fn retain(&mut self, keep: impl Fn(&S) -> bool) {
        for at in 0..self.kept.len() {
            if self.kept[at].as_ref().is_some_and(|kept| !keep(&kept.stretch)) {
                self.drop_at(at);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{cell::RefCell, rc::Rc};

    use super::*;

    const PAGE: u64 = 16 << 10;
    const PAGES: usize = 4096;

    /// Rows find what a walk finds, from wherever it starts. Prints both.
    #[cfg(target_feature = "avx2")]
    #[test]
    fn rows_find_the_same() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut below = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        let mut reach = Reach::default();
        for at in 0..ROOM {
            let from = 0x5_0000_0000 + below(4000) * PAGE;
            reach.set(at, if below(8) == 0 { NOWHERE } else { (from, from + (1 + below(60)) * PAGE) });
        }
        let walk = |start: usize, address: u64, end: u64| {
            (start..ROOM).find(|&at| reach.from[at] <= address && end <= reach.to[at])
        };
        let asked: Vec<_> = (0..20_000).map(|_| {
            let address = 0x5_0000_0000 + below(4100 * PAGE);
            (below(ROOM as u64 + 1) as usize, address, address + below(2 * PAGE))
        }).collect();
        for &(start, address, end) in &asked {
            assert_eq!(reach.next_by_rows(start, address, end), walk(start, address, end));
            assert_eq!(reach.next(start, address, end), walk(start, address, end));
        }
        let time = |next: &dyn Fn(usize, u64, u64) -> Option<usize>| {
            let started = std::time::Instant::now();
            // None is there: all are looked at.
            asked.iter().for_each(|&(_, address, _)| assert!(std::hint::black_box(next(0, address >> 8, address)).is_none()));
            started.elapsed().as_nanos() / asked.len() as u128
        };
        println!("{ROOM} looked at: one by one {} ns, by rows {} ns", time(&walk), time(&|a, b, c| reach.next_by_rows(a, b, c)));
    }

    /// Which buffer a page of memory is in, where, and since when.
    #[derive(Clone, Copy, PartialEq)]
    struct Page {
        buffer: u64,
        offset: u64,
        since: u64,
    }

    type Memory = Rc<RefCell<Vec<Page>>>;

    struct Part {
        memory: Memory,
        start: u64,
        end: u64,
        offset: u64,
        buffer: u64,
        epoch: u64,
    }

    impl Stretch for Part {
        fn reach(&self) -> (u64, u64) {
            (self.start, self.end)
        }

        fn find(&self, address: u64, bytes: u64) -> Option<u64> {
            (self.start <= address && address + bytes <= self.end).then(|| self.offset + address - self.start)
        }

        fn holds(&self) -> bool {
            let pages = self.memory.borrow();
            pages[(self.start / PAGE) as usize..(self.end / PAGE) as usize].iter().all(|page| page.since <= self.epoch)
        }
    }

    /// The stretch around an address: its page and those that go on from it.
    fn around(memory: &Memory, address: u64, epoch: u64) -> Part {
        let pages = memory.borrow();
        let first = (address / PAGE) as usize;
        let goes_on = |a: Page, b: Page| a.buffer == b.buffer && a.offset + PAGE == b.offset;
        let mut last = first;
        while last + 1 < PAGES && last - first < 40 && goes_on(pages[last], pages[last + 1]) {
            last += 1;
        }
        let Page { buffer, offset, .. } = pages[first];
        let (start, end) = (first as u64 * PAGE, (last as u64 + 1) * PAGE);
        Part { memory: memory.clone(), start, end, offset, buffer, epoch }
    }

    /// Whatever moved, came or went before: what is found is where the memory
    /// is now, and most is found.
    #[test]
    fn what_is_found_is_where_the_memory_is_now() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut below = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) % n
        };
        let memory: Memory =
            Rc::new(RefCell::new((0..PAGES as u64).map(|n| Page { buffer: n / 700, offset: n * PAGE, since: 0 }).collect()));
        let (mut table, mut epoch) = (Table::default(), 1u64);
        let (mut asked, mut found, mut replaced) = (0u64, 0u64, 0u64);
        for round in 0..400_000u64 {
            match below(2000) {
                0..4 => {
                    epoch += 1;
                    let (first, many) = (below(PAGES as u64 - 16), 1 + below(16));
                    let (buffer, offset) = (10 + below(5), below(1000) * PAGE);
                    for n in 0..many {
                        let page = Page { buffer, offset: offset + n * PAGE, since: epoch };
                        memory.borrow_mut()[(first + n) as usize] = page;
                    }
                }
                4..6 => table.drop_own(),
                6 => {
                    let half = below(PAGES as u64) * PAGE;
                    table.retain(|part: &Part| part.start < half);
                }
                _ => {}
            }
            // Most of it in some places, and those move.
            let hot = (below(300) * 131 + round / 40_000 * 977) % PAGES as u64;
            let address = if below(20) == 0 { below(PAGES as u64) } else { hot } * PAGE + below(PAGE / 2);
            let bytes = 1 + below(PAGE / 2);
            let ours = below(3) == 0;
            let truth = memory.borrow()[(address / PAGE) as usize];
            asked += 1;
            if let Some(offset) = table.find(address, bytes, ours, epoch) {
                found += 1;
                assert_eq!((table.last().buffer, offset), (truth.buffer, truth.offset + address % PAGE), "round {round}");
                let at = table.last;
                assert!(ours || !table.kept[at].as_ref().unwrap().own, "round {round}: one of ours");
            } else {
                let part = around(&memory, address, epoch);
                replaced += u64::from(table.keep(address, part, ours && below(4) == 0, epoch));
                assert_eq!(table.last().buffer, truth.buffer);
                assert_eq!(table.last().find(address, bytes), Some(truth.offset + address % PAGE));
            }
            assert!(table.kept.len() <= ROOM && table.kept.len() <= table.reach.from.len());
            assert_eq!(table.reach.from.len(), table.reach.to.len());
        }
        eprintln!("asked={asked} found={found} replaced={replaced}");
        assert!(found > asked * 8 / 10);
    }
}
