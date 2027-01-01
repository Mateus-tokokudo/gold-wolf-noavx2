//! What was unpacked and is asked for again (`LOADS_KEPT`, MiB at most).
//!
//! The title throws loads away and asks for the same bytes of the same archive
//! again. Driving in run 1804, 82 % of what was unpacked had been before in the
//! same run, for 56 ms of processor time a frame, all six cores full. So some of it
//! stays here, and is copied and not read and unpacked again.
//!
//! Only what comes from a file and is packed. A file is open for reading alone
//! while we hold it, so its bytes stay as they were; each opening has a number
//! of its own ([`number`]), so what another file had is never taken for this one.
//! What is asked for once is not kept, only that it was: keeping costs a copy.
//!
//! What goes first is what saves the least time for the memory it takes: by how it
//! is packed, how long it is and how often it was asked for (GreedyDual-Size-
//! Frequency; the least used ages by what was thrown away since). Run 1804 played
//! again through it, driving: 2 GiB save 24 ms a frame, the least recently used
//! first 20.
//!
//! How much is held follows the PC ([`follow`]): what other programs and the title
//! leave free, of memory and of what may still be committed, less a reserve. When
//! that shrinks, this does, down to nothing. The bytes are in blocks of a range of
//! our own ([`Blocks`]) and not in the heap: a large allocation comes as zeroed
//! pages each time, which cost as much as the copy.

use std::{
    collections::{BTreeMap, HashMap},
    sync::{
        Arc, Mutex, MutexGuard, OnceLock,
        atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed},
    },
    time::Duration,
};

use windows_sys::Win32::System::{
    Memory::{MEM_COMMIT, MEM_DECOMMIT, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree},
    ProcessStatus::{K32GetPerformanceInfo, PERFORMANCE_INFORMATION},
};

/// How much is kept at most, in MiB. 0: nothing, and what was kept goes.
pub static MIB: AtomicU32 = AtomicU32::new(0);

/// What [`MIB`] can ask for at most: so many addresses are taken at the first use.
pub const MOST_MIB: u32 = 8192;

/// Let the cache grow gradually into part of the reserve on larger PCs.
pub static ADAPTIVE_RESERVE: AtomicBool = AtomicBool::new(true);
const LARGE_PC: u64 = 24 << 30;
const RESERVE: u64 = 2304 << 20;
const EMERGENCY: u64 = 2 << 30;
const BAND: usize = 64 << 20;
const GROW: usize = 16 << 20;
const WATCH: Duration = Duration::from_millis(125);

/// What stays free for others, of memory and of what may be committed.
const LEFT: u64 = 3 << 30;
/// The limit rises only by at least this, so that it does not follow every breath.
const STEP: usize = 128 << 20;
/// How often [`follow`] looks.
const EVERY: Duration = Duration::from_millis(500);

/// One larger than this share of all is not kept.
const LARGEST: usize = 8;
/// Loads known to have been asked for, in each of two halves.
const KNOWN: usize = 1 << 17;

/// One opening of a file, where in it, how long, how long unpacked at the end
/// and between the two steps, and how it is packed.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) struct Key {
    pub(super) file: u64,
    pub(super) offset: u64,
    pub(super) packed: u32,
    pub(super) between: u64,
    pub(super) size: u64,
    pub(super) how: u64,
}

/// A number for a file that is opened now.
pub(super) fn number() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Relaxed)
}

/// Nanoseconds that copying `key` saves against reading and unpacking it: 27 us a
/// load, and by its kind what a KiB took in run 1804 less the 370 of its copy.
fn worth(key: &Key) -> u64 {
    let zlib = if key.how & 1 != 0 { 1750 } else { 0 };
    let blocks = match key.how >> 1 & 0xf {
        0 => 0,
        7 => 13_300,
        _ => 6_350,
    };
    27_000 + (key.size >> 10) * (zlib + blocks)
}

/// The range the bytes are in, in blocks that are committed when they are used.
struct Blocks {
    base: usize,
    capacity: usize,
    fresh_limit: AtomicUsize,
    free: Mutex<Free>,
    committed: AtomicUsize,
}

#[derive(Default)]
struct Free {
    /// Committed. The last is taken first.
    ready: Vec<u32>,
    /// Not committed. The last is taken first.
    bare: Vec<u32>,
}

/// `VirtualAlloc`: at the highest addresses there are.
const MEM_TOP_DOWN: u32 = 0x10_0000;

const BLOCK: usize = 4096;
/// Blocks committed at once at least.
const TOGETHER: usize = 256;
/// Free blocks that stay committed.
const READY: usize = 4096;

/// Calls `each` with the first and the number of every run in `blocks`, which are in order.
fn runs(blocks: &[u32], mut each: impl FnMut(u32, usize)) {
    for run in blocks.chunk_by(|a, b| a + 1 == *b) {
        each(run[0], run.len());
    }
}

impl Blocks {
    fn all() -> &'static Blocks {
        static ALL: OnceLock<Blocks> = OnceLock::new();
        ALL.get_or_init(|| Blocks::new((MOST_MIB as usize) << 20))
    }

    /// From the top of the addresses: the title asks for certain ones far below.
    fn new(bytes: usize) -> Blocks {
        // SAFETY: only addresses, wherever there are some.
        let base = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_TOP_DOWN, PAGE_NOACCESS) } as usize;
        let count = if base == 0 { 0 } else { (bytes / BLOCK) as u32 };
        Blocks {
            base,
            capacity: count as usize,
            fresh_limit: AtomicUsize::new(usize::MAX),
            free: Mutex::new(Free { ready: Vec::new(), bare: (0..count).rev().collect() }),
            committed: AtomicUsize::new(0),
        }
    }

    fn free(&self) -> MutexGuard<'_, Free> {
        self.free.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn at(&self, block: u32) -> *mut u8 {
        std::ptr::with_exposed_provenance_mut(self.base + block as usize * BLOCK)
    }

    /// `None`: the system has no more, or the range is full.
    fn take(&self, count: usize) -> Option<Vec<u32>> {
        let mut free = self.free();
        let have = free.ready.len().min(count);
        let from = free.ready.len() - have;
        let mut blocks = free.ready.split_off(from);
        let missing = count - have;
        if missing != 0 {
            // Count even blocks taken by other workers still in VirtualAlloc,
            // in a reader's hands, ready, or on their way back to the OS.
            let taken = self.capacity - free.bare.len();
            let room = self.fresh_limit.load(Relaxed).saturating_sub(taken);
            if missing > room {
                free.ready.append(&mut blocks);
                return None;
            }
            let some = missing.max(TOGETHER).min(free.bare.len()).min(room);
            let from = free.bare.len() - some;
            let mut fresh = free.bare.split_off(from);
            drop(free);
            fresh.sort_unstable();
            let mut good = Vec::with_capacity(fresh.len());
            let mut bad = Vec::new();
            runs(&fresh, |first, n| {
                // SAFETY: blocks of our range, which nobody else has.
                let there = bad.is_empty()
                    && !unsafe { VirtualAlloc(self.at(first).cast(), n * BLOCK, MEM_COMMIT, PAGE_READWRITE) }.is_null();
                (if there { &mut good } else { &mut bad }).extend(first..first + n as u32);
            });
            self.committed.fetch_add(good.len() * BLOCK, Relaxed);
            let short = good.len() < missing;
            let rest = good.split_off(if short { 0 } else { missing });
            blocks.append(&mut good);
            let mut free = self.free();
            free.bare.extend(bad.into_iter().rev());
            free.ready.extend(rest.into_iter().rev());
            if short {
                free.ready.append(&mut blocks);
                return None;
            }
        }
        Some(blocks)
    }

    /// Gives all free blocks but [`READY`] back to the system.
    fn give_back(&self) {
        let mut some = {
            let mut free = self.free();
            if free.ready.len() < 2 * READY {
                return;
            }
            let from = free.ready.len() - READY;
            let rest = free.ready.split_off(from);
            std::mem::replace(&mut free.ready, rest)
        };
        self.decommit(&mut some);
    }

    fn give_all_back(&self) {
        let mut some = std::mem::take(&mut self.free().ready);
        self.decommit(&mut some);
    }

    fn decommit(&self, some: &mut Vec<u32>) {
        some.sort_unstable();
        runs(some, |first, n| {
            // SAFETY: committed blocks of ours that nobody has.
            unsafe { VirtualFree(self.at(first).cast(), n * BLOCK, MEM_DECOMMIT) };
        });
        self.committed.fetch_sub(some.len() * BLOCK, Relaxed);
        some.reverse();
        self.free().bare.append(some);
    }
}

/// A load's bytes. Its blocks are free again when the last one who reads it is done.
pub(super) struct Bytes {
    of: &'static Blocks,
    blocks: Vec<u32>,
    len: usize,
}

impl Bytes {
    fn new(of: &'static Blocks, bytes: &[u8]) -> Option<Bytes> {
        let new = Bytes { of, blocks: of.take(bytes.len().div_ceil(BLOCK))?, len: bytes.len() };
        for (block, part) in new.blocks.iter().zip(bytes.chunks(BLOCK)) {
            // SAFETY: a committed block, ours alone.
            unsafe { of.at(*block).copy_from_nonoverlapping(part.as_ptr(), part.len()) };
        }
        Some(new)
    }

    /// Into `out`, which is as long.
    pub(super) fn copy_to(&self, out: &mut [u8]) {
        assert_eq!(out.len(), self.len);
        for (block, part) in self.blocks.iter().zip(out.chunks_mut(BLOCK)) {
            // SAFETY: a committed block, written before anybody could have it and never again.
            unsafe { part.as_mut_ptr().copy_from_nonoverlapping(self.of.at(*block), part.len()) };
        }
    }
}

impl Drop for Bytes {
    fn drop(&mut self) {
        // The first is taken first again.
        self.blocks.reverse();
        self.of.free().ready.append(&mut self.blocks);
    }
}

struct Entry {
    bytes: Arc<Bytes>,
    /// Its place in `order`.
    place: (u64, u64),
}

/// The memory a load takes.
fn room(size: u64) -> usize {
    (size as usize).next_multiple_of(BLOCK)
}

#[derive(Default)]
struct Store {
    entries: HashMap<Key, Entry>,
    /// The least worth first; of the same, the oldest.
    order: BTreeMap<(u64, u64), Key>,
    turn: u64,
    /// The worth of what went last: what is new or used now starts from here.
    floor: u64,
    /// With what is on its way in.
    held: usize,
    /// How often each was asked for. Those of the second half are forgotten when the
    /// first is full.
    asked: [HashMap<Key, u32>; 2],
}

impl Store {
    /// How often it was asked for, with this time.
    fn again(&mut self, key: &Key) -> u32 {
        if let Some(times) = self.asked[0].get_mut(key) {
            *times = times.saturating_add(1);
            return *times;
        }
        let times = self.asked[1].remove(key).unwrap_or(0).saturating_add(1);
        if self.asked[0].len() >= KNOWN {
            self.asked.swap(0, 1);
            self.asked[0].clear();
        }
        self.asked[0].insert(*key, times);
        times
    }

    /// Where it stands when it was asked for so often.
    fn place(&mut self, key: &Key, times: u32) -> (u64, u64) {
        self.turn += 1;
        let blocks = (room(key.size) / BLOCK).max(1) as u64;
        (self.floor + u64::from(times.min(1 << 20)) * worth(key) / blocks, self.turn)
    }

    fn take(&mut self, key: &Key, times: u32) -> Option<Arc<Bytes>> {
        if !self.entries.contains_key(key) {
            return None;
        }
        let place = self.place(key, times);
        let entry = self.entries.get_mut(key)?;
        self.order.remove(&entry.place);
        self.order.insert(place, *key);
        entry.place = place;
        Some(entry.bytes.clone())
    }

    /// Throws away what is worth less than `place` until `more` has room. `false`:
    /// the rest is worth more.
    fn make_room(&mut self, more: usize, limit: usize, place: u64, gone: &mut Vec<Entry>) -> bool {
        while self.held + more > limit {
            let Some(first) = self.order.first_entry().filter(|first| first.key().0 < place) else { return false };
            self.floor = first.key().0;
            let key = first.remove();
            if let Some(entry) = self.entries.remove(&key) {
                self.held -= room(key.size);
                gone.push(entry);
            }
        }
        true
    }
}

fn store() -> MutexGuard<'static, Store> {
    static STORE: OnceLock<Mutex<Store>> = OnceLock::new();
    STORE.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner())
}

/// Bytes that are kept at most now ([`follow`]).
static LIMIT: AtomicUsize = AtomicUsize::new(0);
/// After an emergency reclaim, keep the limit at 0 until this time so the
/// background thread does not re-commit pages while Vulkan is still tight.
static PAUSE_UNTIL: Mutex<Option<std::time::Instant>> = Mutex::new(None);
const RECLAIM_PAUSE: Duration = Duration::from_secs(5);

/// Packed loads from files, those served from here and their KiB, those put here,
/// microseconds of work that the served ones spared ([`worth`]), those that were not
/// kept because the system had no memory.
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// What to do with a load.
pub(super) enum Look {
    /// Read and unpack it, as ever.
    Load,
    /// The same, and give it to [`keep`]: it was asked for before.
    LoadAndKeep(u32),
    Here(Arc<Bytes>),
}

pub(super) fn look(key: Key) -> Look {
    if MIB.load(Relaxed) == 0 {
        return Look::Load;
    }
    #[cfg(not(test))]
    start();
    let limit = LIMIT.load(Relaxed);
    COUNTS[0].fetch_add(1, Relaxed);
    let mut store = store();
    let times = store.again(&key);
    if let Some(bytes) = store.take(&key, times) {
        drop(store);
        COUNTS[1].fetch_add(1, Relaxed);
        COUNTS[2].fetch_add(key.size >> 10, Relaxed);
        COUNTS[4].fetch_add(worth(&key) / 1000, Relaxed);
        return Look::Here(bytes);
    }
    if times > 1 && key.size != 0 && room(key.size) <= limit / LARGEST { Look::LoadAndKeep(times) } else { Look::Load }
}

/// Whether `key` is here now; counts for nothing.
pub(super) fn has(key: &Key) -> bool {
    MIB.load(Relaxed) != 0 && store().entries.contains_key(key)
}

/// Keeps `bytes`, all of what `key` names, which was asked for `times`.
pub(super) fn keep(key: Key, bytes: &[u8], times: u32) {
    let limit = LIMIT.load(Relaxed);
    if limit == 0 || bytes.len() as u64 != key.size {
        return;
    }
    let mut gone = Vec::new();
    let mine = {
        let mut store = store();
        let place = store.place(&key, times).0;
        // Another thread may have brought it meanwhile.
        let mine = !store.entries.contains_key(&key) && store.make_room(room(key.size), limit, place, &mut gone);
        if mine {
            store.held += room(key.size);
        } else {
            store.floor = store.floor.max(if gone.is_empty() { 0 } else { place });
        }
        mine
    };
    // Without the lock, as the copy.
    drop(gone);
    if !mine {
        return;
    }
    let blocks = Blocks::all();
    let new = Bytes::new(blocks, bytes);
    let mut store = store();
    // A trim may have finished while this worker was copying.
    let trimmed = blocks.fresh_limit.load(Relaxed) != usize::MAX && store.held > LIMIT.load(Relaxed);
    match new {
        Some(new) if !trimmed && !store.entries.contains_key(&key) => {
            let place = store.place(&key, times);
            store.order.insert(place, key);
            store.entries.insert(key, Entry { bytes: Arc::new(new), place });
            drop(store);
            COUNTS[3].fetch_add(1, Relaxed);
        }
        new => {
            store.held -= room(key.size);
            drop(store);
            COUNTS[5].fetch_add(u64::from(new.is_none()), Relaxed);
        }
    }
}

/// The limit with `held` bytes here and `spare` free outside, when it was `now` and
/// `most` are allowed. What we hold is part of what could be free, so our own growth
/// does not move it.
fn next(now: usize, held: usize, spare: u64, most: usize) -> usize {
    let could = (held as u64 + spare).saturating_sub(LEFT).min(most as u64) as usize;
    if could < now || could - now >= STEP || could == most { could } else { now }
}

#[derive(Clone, Copy, Default)]
struct Memory {
    total: u64,
    physical: u64,
    commit: u64,
}

impl Memory {
    fn spare(self) -> u64 {
        self.physical.min(self.commit)
    }

    fn adaptive(self, enabled: bool) -> bool {
        enabled && self.total >= LARGE_PC
    }
}

// Round the target down so a few MiB of noise do not provoke a trim on
// every tick. A fall skips straight to the lower band. Recovery is slower.
// The gap between reserve and emergency absorbs changes between samples.
fn adaptive_limit(now: usize, committed: usize, spare: u64, most: usize) -> usize {
    if spare < EMERGENCY {
        return 0;
    }
    let room = (committed as u64 + spare).saturating_sub(RESERVE) as usize;
    (room / BAND * BAND).min(most).min(now + GROW)
}

fn memory() -> Memory {
    // SAFETY: a plain structure for the numbers.
    let mut all: PERFORMANCE_INFORMATION = unsafe { std::mem::zeroed() };
    let size = size_of::<PERFORMANCE_INFORMATION>() as u32;
    all.cb = size;
    // SAFETY: as long as it says.
    if unsafe { K32GetPerformanceInfo(&mut all, size) } == 0 {
        return Memory::default();
    }
    let bytes = |pages: usize| (pages * all.PageSize) as u64;
    Memory {
        total: bytes(all.PhysicalTotal),
        physical: bytes(all.PhysicalAvailable),
        commit: bytes(all.CommitLimit.saturating_sub(all.CommitTotal)),
    }
}

static SAMPLE: Mutex<(Memory, bool)> = Mutex::new((Memory { total: 0, physical: 0, commit: 0 }, false));

/// Sets the limit by what is free, throws away what is over it and gives that back.
fn follow(sample: Memory, adaptive: bool) {
    let most = MIB.load(Relaxed).min(MOST_MIB) as usize * (1 << 20);
    let now = LIMIT.load(Relaxed);
    *SAMPLE.lock().unwrap_or_else(|e| e.into_inner()) = (sample, adaptive);
    let blocks = Blocks::all();
    let committed = blocks.committed.load(Relaxed);
    let paused = PAUSE_UNTIL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .is_some_and(|until| std::time::Instant::now() < until);
    let limit = if paused {
        0
    } else if adaptive {
        adaptive_limit(now, committed, sample.spare(), most)
    } else {
        next(now, committed, sample.spare(), most)
    };
    blocks.fresh_limit.store(if adaptive { limit / BLOCK } else { usize::MAX }, Relaxed);
    let was = LIMIT.swap(limit, Relaxed);
    if limit == 0 && was == 0 && committed == 0 {
        return;
    }
    // A little at a time: the loaders want the lock too.
    loop {
        let mut gone = Vec::new();
        {
            let mut store = store();
            let to = limit.max(store.held.saturating_sub(16 << 20));
            store.make_room(0, to, u64::MAX, &mut gone);
            if most == 0 && store.entries.is_empty() {
                store.asked = Default::default();
            }
        }
        if gone.is_empty() {
            break;
        }
    }
    if limit == 0 || (adaptive && committed > limit) {
        blocks.give_all_back();
    } else {
        blocks.give_back();
    }
}

/// The thread that calls [`follow`], from the first load with the switch on.
#[cfg_attr(test, allow(dead_code))]
fn start() {
    static STARTED: AtomicBool = AtomicBool::new(false);
    if STARTED.load(Relaxed) || STARTED.swap(true, Relaxed) {
        return;
    }
    let _ = std::thread::Builder::new().name("loads-kept".into()).spawn(|| {
        loop {
            let sample = memory();
            let adaptive = sample.adaptive(ADAPTIVE_RESERVE.load(Relaxed));
            follow(sample, adaptive);
            std::thread::sleep(if adaptive && MIB.load(Relaxed) != 0 { WATCH } else { EVERY });
        }
    });
}

/// Bytes held now and the most there is room for, for the menu; `None` while the switch is off.
pub fn holds() -> Option<(u64, u64)> {
    (MIB.load(Relaxed) != 0).then(|| (store().held as u64, LIMIT.load(Relaxed) as u64))
}

/// Immediately drops all kept unpacked loads and decommits their backing pages.
/// Returns the bytes decommitted back to the OS.
pub fn reclaim_all() -> u64 {
    let blocks = Blocks::all();
    let before = blocks.committed.load(Relaxed);
    if before == 0 && LIMIT.load(Relaxed) == 0 {
        return 0;
    }
    *PAUSE_UNTIL.lock().unwrap_or_else(|e| e.into_inner()) = Some(std::time::Instant::now() + RECLAIM_PAUSE);
    LIMIT.store(0, Relaxed);
    blocks.fresh_limit.store(0, Relaxed);
    let mut gone = Vec::new();
    {
        let mut store = store();
        store.make_room(0, 0, u64::MAX, &mut gone);
    }
    drop(gone);
    blocks.give_all_back();
    let after = blocks.committed.load(Relaxed);
    before.saturating_sub(after) as u64
}

/// For the log, since the last call, for each of `frames`.
pub fn line(frames: f64) -> Option<String> {
    static WAS_ON: AtomicBool = AtomicBool::new(false);
    let on = MIB.load(Relaxed) != 0;
    if !WAS_ON.swap(on, Relaxed) && !on {
        return None;
    }
    let (entries, held) = {
        let store = store();
        (store.entries.len(), store.held)
    };
    let (sample, adaptive) = *SAMPLE.lock().unwrap_or_else(|e| e.into_inner());
    let bound = match sample.physical.cmp(&sample.commit) {
        std::cmp::Ordering::Less => "physical",
        std::cmp::Ordering::Greater => "commit",
        std::cmp::Ordering::Equal => "both",
    };
    let [looked, here, kib, put, spared, refused] = COUNTS.each_ref().map(|count| count.swap(0, Relaxed) as f64 / frames.max(1.0));
    Some(format!(
        "loads={looked:.1} kept_ones={here:.1} their_kib={kib:.0} put={put:.1} spared_ms={:.2} refused={refused:.2} | holds={entries} mib={} limit={} committed={} free_outside={} physical_free={} commit_free={} bound={bound} reserve={} adaptive={}",
        spared / 1e3,
        held >> 20,
        LIMIT.load(Relaxed) >> 20,
        if LIMIT.load(Relaxed) == 0 { 0 } else { Blocks::all().committed.load(Relaxed) >> 20 },
        sample.spare() >> 20,
        sample.physical >> 20,
        sample.commit >> 20,
        (if adaptive { RESERVE } else { LEFT }) >> 20,
        u8::from(adaptive),
    ))
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// The switch and the store are one for all.
    pub(in super::super) fn alone(mib: u32) -> MutexGuard<'static, ()> {
        static ONE: Mutex<()> = Mutex::new(());
        let one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        set(0);
        set(mib);
        one
    }

    fn follow(spare: u64) {
        super::follow(Memory { total: 16 << 30, physical: spare, commit: spare }, false);
    }

    /// With plenty of memory.
    fn set(mib: u32) {
        MIB.store(mib, Relaxed);
        follow(64 << 30);
        assert_eq!(LIMIT.load(Relaxed), (mib as usize) << 20);
    }

    fn held() -> usize {
        store().held
    }

    pub(in super::super) fn served() -> u64 {
        COUNTS[1].load(Relaxed)
    }

    fn key(file: u64, offset: u64, size: u64) -> Key {
        Key { file, offset, packed: 7, between: 0, size, how: 1 }
    }

    fn data(key: &Key) -> Vec<u8> {
        let mut x = key.file.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ key.offset ^ key.size << 40 | 1;
        (0..key.size).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x as u8 }).collect()
    }

    fn right(bytes: &Bytes, key: &Key) -> bool {
        let mut out = vec![0; key.size as usize];
        bytes.copy_to(&mut out);
        out == data(key)
    }

    /// Asks for it as a loader does; whether it was here.
    fn load(key: Key) -> bool {
        match look(key) {
            Look::Here(bytes) => { assert!(right(&bytes, &key)); true }
            Look::LoadAndKeep(times) => { keep(key, &data(&key), times); false }
            Look::Load => false,
        }
    }

    #[test]
    fn the_second_time_is_kept_and_the_third_is_served() {
        let _one = alone(1);
        let k = key(1, 4096, 10_000);
        assert!(matches!(look(k), Look::Load));
        assert!(!load(k));
        assert!(load(k));
        // Another opening, place, length or way to unpack is another load.
        for other in [
            Key { file: 2, ..k }, Key { offset: 4097, ..k }, Key { packed: 8, ..k },
            Key { between: 1, ..k }, Key { size: 999, ..k }, Key { how: 3, ..k },
        ] {
            assert!(matches!(look(other), Look::Load));
        }
    }

    #[test]
    fn off_keeps_nothing_and_lets_all_go() {
        let _one = alone(1);
        let k = key(1, 0, 1000);
        load(k);
        load(k);
        assert!(load(k));
        MIB.store(0, Relaxed);
        assert!(matches!(look(k), Look::Load));
        set(0);
        assert_eq!((held(), Blocks::all().committed.load(Relaxed)), (0, 0));
        keep(k, &data(&k), 2);
        assert_eq!(held(), 0);
        set(1);
        assert!(matches!(look(k), Look::Load));
    }

    #[test]
    fn too_large_or_short_is_not_kept() {
        let _one = alone(1);
        let k = key(1, 0, (1 << 20) / LARGEST as u64 + 1);
        look(k);
        assert!(matches!(look(k), Look::Load));
        let k = key(1, 1, 100);
        look(k);
        look(k);
        keep(k, &[0; 99], 2);
        assert!(matches!(look(k), Look::LoadAndKeep(3)));
    }

    /// What costs more to unpack stays, what is asked for more often does, and what
    /// was worth much once goes in the end.
    #[test]
    fn the_least_worth_goes_first() {
        let _one = alone(1);
        let (cheap, dear) = (|i| key(1, i, 32 << 10), |i| Key { how: 14, ..key(2, i, 32 << 10) });
        for i in 0..32 {
            for k in [cheap(i), dear(i)] {
                load(k);
                load(k);
            }
        }
        assert!((0..32).all(|i| load(dear(i))));
        let still = (0..32).filter(|&i| store().entries.contains_key(&cheap(i))).count();
        assert_eq!(still, 0);
        // The dear ones are not asked for again, many cheap ones are.
        for round in 0..40 {
            for i in 100..124 {
                load(cheap(i + round / 20 * 100));
            }
        }
        let dears = (0..32).filter(|&i| store().entries.contains_key(&dear(i))).count();
        assert!(dears < 16, "{dears}");
        assert!(held() <= 1 << 20);
    }

    /// Against a plain list that is looked through every time.
    #[test]
    fn it_is_the_plain_rule() {
        let mut store = Store::default();
        let mut plain: Vec<(Key, u64, u64)> = Vec::new();
        let (mut times, mut floor, mut turn) = (HashMap::<Key, u32>::new(), 0_u64, 0_u64);
        let limit = 60 * BLOCK;
        let mut x = 88172645463325252_u64;
        for step in 0..60_000 {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            let mut k = key(0, x % 70, 1 + x % 70 * 900);
            k.how = if x % 7 == 0 { 14 } else { 1 };
            let n = store.again(&k);
            let t = times.entry(k).or_insert(0);
            *t += 1;
            assert_eq!(n, *t);
            let blocks = room(k.size) / BLOCK;
            let score = |floor: u64| floor + u64::from(n) * worth(&k) / blocks as u64;
            let found = plain.iter().position(|e| e.0 == k);
            assert_eq!(store.take(&k, n).is_some(), found.is_some(), "step {step}");
            turn += 1;
            if let Some(at) = found {
                plain[at] = (k, score(floor), turn);
                continue;
            }
            let (mut gone, place) = (Vec::new(), store.place(&k, n).0);
            assert_eq!(place, score(floor));
            let fits = store.make_room(room(k.size), limit, place, &mut gone);
            let mut fit = true;
            while plain.iter().map(|e| room(e.0.size)).sum::<usize>() + room(k.size) > limit {
                let least = (0..plain.len()).min_by_key(|&i| (plain[i].1, plain[i].2)).filter(|&i| plain[i].1 < place);
                let Some(least) = least else { fit = false; break };
                floor = plain.remove(least).1;
            }
            assert_eq!(fits, fit, "step {step}");
            if fits {
                store.held += room(k.size);
                let place = store.place(&k, n);
                store.order.insert(place, k);
                let of = Blocks::all();
                store.entries.insert(k, Entry { bytes: Arc::new(Bytes { of, blocks: Vec::new(), len: 0 }), place });
                plain.push((k, score(floor), turn));
            }
            assert_eq!(store.held, plain.iter().map(|e| room(e.0.size)).sum::<usize>());
            assert_eq!((store.entries.len(), store.order.len()), (plain.len(), plain.len()));
        }
    }

    #[test]
    fn what_was_asked_for_is_bounded() {
        let mut store = Store::default();
        for i in 0..5 * KNOWN as u64 {
            assert_eq!(store.again(&key(3, i, 1)), 1);
            assert_eq!(store.again(&key(3, i, 1)), 2);
        }
        assert!(store.asked.iter().map(HashMap::len).sum::<usize>() <= 2 * KNOWN);
        // One of the older half keeps its number.
        let old = *store.asked[1].keys().next().unwrap();
        assert_eq!(store.again(&old), 3);
        assert_eq!(store.again(&old), 4);
    }

    #[test]
    fn adaptive_reserve_needs_both_headrooms_and_a_large_pc() {
        let small = Memory { total: LARGE_PC - 1, physical: 8 << 30, commit: 8 << 30 };
        let large = Memory { total: LARGE_PC, ..small };
        assert!(!small.adaptive(true));
        assert!(!large.adaptive(false));
        assert!(large.adaptive(true));
        let cap = 2048 << 20;
        for mib in (0..=6000).step_by(7) {
            for m in [Memory { physical: mib << 20, ..large }, Memory { commit: mib << 20, ..large }] {
                for now in [0, 15 << 20, 511 << 20, cap, 5 << 30] {
                    let held = now / 2;
                    let new = adaptive_limit(now, held, m.spare(), cap);
                    assert!(new <= cap && new <= now + GROW);
                    if new > 0 {
                        assert!(m.spare() >= EMERGENCY);
                        assert!(m.spare() + held as u64 >= RESERVE + new as u64);
                    }
                }
            }
        }
        assert_eq!(adaptive_limit(cap, 0, 2868 << 20, cap), 512 << 20);
        assert_eq!(adaptive_limit(0, 0, 2868 << 20, cap), GROW);
        assert_eq!(adaptive_limit(cap, cap, EMERGENCY - 1, cap), 0);
    }

    #[test]
    fn pinned_blocks_count_against_fresh_commits_until_released() {
        let _one = alone(16);
        let blocks = Blocks::all();
        let k = key(1, 0, 1 << 20);
        let bytes = data(&k);
        keep(k, &bytes, 2);
        let Look::Here(reader) = look(k) else { panic!("load was not kept") };
        let low = Memory { total: 32 << 30, physical: 8 << 30, commit: EMERGENCY - 1 };
        super::follow(low, true);
        assert_eq!(held(), 0);
        assert_eq!(LIMIT.load(Relaxed), 0);
        assert!(blocks.take(1).is_none());
        assert!(right(&reader, &k));
        drop(reader);
        super::follow(low, true);
        assert_eq!(blocks.committed.load(Relaxed), 0);
        super::follow(Memory { commit: 4 << 30, ..low }, true);
        assert_eq!(LIMIT.load(Relaxed), 16 << 20);
        assert!(blocks.take((16 << 20) / BLOCK + 1).is_none());
        set(0);
        assert_eq!(blocks.fresh_limit.load(Relaxed), usize::MAX);
    }

    #[test]
    fn the_limit_follows_what_is_free() {
        const G: usize = 1 << 30;
        let g = |x: f64| (x * G as f64) as u64;
        // His PC in run 1807: 6.6 GiB left to commit.
        assert_eq!(next(0, 0, g(6.6), 2 * G), 2 * G);
        assert_eq!(next(0, 0, g(6.6), 6 * G), g(3.6) as usize);
        // Our own growth does not change it.
        assert_eq!(next(g(3.6) as usize, G, g(5.6), 6 * G), g(3.6) as usize);
        // Others take 2 GiB: smaller at once. They give them back: larger again.
        assert_eq!(next(2 * G, 2 * G, g(2.0), 2 * G), G);
        assert_eq!(next(G, G, g(5.0), 2 * G), 2 * G);
        // Little by little is not followed upwards.
        assert_eq!(next(G, G, g(3.05), 2 * G), G);
        // A PC with nothing left: nothing.
        assert_eq!(next(2 * G, G, g(1.5), 2 * G), 0);
        assert_eq!(next(0, 0, g(2.9), 2 * G), 0);
        assert_eq!(next(G, G, g(60.0), 0), 0);
    }

    #[test]
    fn it_shrinks_and_gives_the_memory_back() {
        let _one = alone(64);
        for i in 0..1000 {
            for _ in 0..2 { load(key(5, i, 50_000)); }
        }
        assert!(held() > 48 << 20);
        let committed = || Blocks::all().committed.load(Relaxed);
        assert!(committed() >= held());
        // Only 20 MiB could be free with what is here.
        follow(LEFT + (20 << 20) - committed() as u64);
        assert!(held() <= 20 << 20 && held() > 18 << 20, "{}", held());
        assert!(committed() <= held() + 3 * READY * BLOCK, "{}", committed());
        for i in 0..1000 { load(key(5, i, 50_000)); }
        assert!(held() <= 20 << 20);
        follow(0);
        assert_eq!((held(), committed()), (0, 0));
        assert!(!load(key(5, 1, 50_000)));
        assert!(!load(key(5, 1, 50_000)));
        follow(64 << 30);
        assert!(!load(key(5, 1, 50_000)));
        assert!(load(key(5, 1, 50_000)));
    }

    /// Takes and gives back at random: a block is never in two hands, and what was
    /// written stays.
    #[test]
    fn a_block_has_one_owner() {
        let of: &'static Blocks = Box::leak(Box::new(Blocks::new(8 << 20)));
        let mut hands: Vec<(Key, Bytes)> = Vec::new();
        let mut x = 0x1234_5678_9abc_def1_u64;
        let mut full = 0;
        for step in 0..6000_u64 {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            if x % 100 < 55 {
                let k = key(step, x, 1 + x / 128 % 90_000);
                match Bytes::new(of, &data(&k)) {
                    Some(bytes) => hands.push((k, bytes)),
                    None => { full += 1; hands.truncate(hands.len() / 2); }
                }
            } else if !hands.is_empty() {
                let (k, bytes) = hands.swap_remove(x as usize / 128 % hands.len());
                assert!(right(&bytes, &k));
            }
            if x % 97 == 0 { of.give_all_back(); }
            if step % 50 == 0 {
                let free = of.free();
                let mut all: Vec<u32> = hands.iter().flat_map(|h| &h.1.blocks).chain(&free.ready).chain(&free.bare).copied().collect();
                all.sort_unstable();
                assert!(all.iter().copied().eq(0..(8 << 20) / BLOCK as u32));
                assert_eq!(of.committed.load(Relaxed) / BLOCK, all.len() - free.bare.len());
            }
        }
        assert!(full > 3 && hands.iter().all(|(k, bytes)| right(bytes, k)), "{full}");
    }

    /// Twelve threads as the loading ones, while the switch and the free memory
    /// move: never other bytes.
    #[test]
    fn many_threads_get_the_right_bytes() {
        let _one = alone(2);
        let (served, over) = (AtomicU64::new(0), AtomicBool::new(false));
        std::thread::scope(|s| {
            for t in 0..12u64 {
                let (served, over) = (&served, &over);
                s.spawn(move || {
                    let mut x = 0x1234_5678_9abc_def1 ^ (t + 1) << 32;
                    while !over.load(Relaxed) {
                        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                        let k = key(x % 3, x / 3 % 60, 1 + x % 5 * 9_000);
                        served.fetch_add(u64::from(load(k)), Relaxed);
                    }
                });
            }
            for round in 0..60 {
                std::thread::sleep(Duration::from_millis(10));
                MIB.store([1, 0, 2, 1, 3, 0, 2][round % 7], Relaxed);
                follow(if round % 5 == 4 { 1 << 30 } else { 64 << 30 });
                assert!(held() <= 3 << 20);
            }
            set(2);
            std::thread::sleep(Duration::from_millis(300));
            over.store(true, Relaxed);
        });
        assert!(served.load(Relaxed) > 100, "{served:?}");
        let all = store().entries.keys().map(|k| room(k.size)).sum::<usize>();
        assert_eq!(all, held());
        assert!(line(1.0).is_some());
        set(0);
        assert!(line(1.0).is_some_and(|l| l.contains("holds=0 mib=0 limit=0")));
        assert!(line(1.0).is_none());
        assert_eq!(Blocks::all().committed.load(Relaxed), 0);
    }

    /// The numbers of this PC, by eye.
    #[test]
    fn something_is_free() {
        assert!(memory().spare() > 1 << 20);
    }

    #[test]
    fn reclaim_all_decommits_kept_loads_and_returns_bytes() {
        let _one = alone(4);
        *PAUSE_UNTIL.lock().unwrap_or_else(|e| e.into_inner()) = None;
        for i in 0..8u64 {
            let k = key(99, i * 65536, 65536);
            assert!(!load(k));
            assert!(!load(k));
            assert!(load(k));
        }
        assert!(held() > 0);
        let committed_before = Blocks::all().committed.load(Relaxed);
        assert!(committed_before > 0);
        let freed = reclaim_all();
        assert_eq!(freed as usize, committed_before);
        assert_eq!(held(), 0);
        assert_eq!(Blocks::all().committed.load(Relaxed), 0);
        assert_eq!(reclaim_all(), 0);
        *PAUSE_UNTIL.lock().unwrap_or_else(|e| e.into_inner()) = None;
        set(0);
    }
}
