//! What was unpacked, kept on disk as it came out (`OLDWOLF_UNPACKED_GB`).
//!
//! The console has hardware that unpacks what the title loads; here the
//! processor does it, and the title throws loads away and asks for them again
//! all the time. In run 1804, driving, 170 MB a second were unpacked, 83 % of
//! them bytes that had been unpacked before in the same run, for 65 ms of
//! processor time in every frame of 107. So the bytes are written once to a file
//! of ours and read from there after that, also the next time the game runs.
//! What is given to the title is the same to the last bit.
//!
//! `unpacked.bin` is a ring: a new load goes to its head and takes the place of
//! the oldest. `unpacked.idx` has a line for each load. Every load has a sum that
//! is compared at each read; one that is not right (the PC went off in the middle
//! of a write, or the ring went over it meanwhile) is unpacked as ever.
//!
//! A second ring of the same kind (`OLDWOLF_SSD_COPY_GB`, `hdd-copy.bin`) is for a
//! game that lies on a hard drive beside a solid state one. It keeps the bytes as
//! they are in the archives, still packed: far fewer to write, and no more than the
//! hard drive can give. Only who asks for it in the launcher has it.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    fs::{File, OpenOptions},
    io::{Read, Write},
    os::windows::fs::FileExt,
    path::{Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex, MutexGuard, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
    },
    time::Instant,
};

/// `LOADS_ON_DISK`, the host's live switch. Off: nothing is looked up or written.
pub static ON: AtomicBool = AtomicBool::new(true);

const MAGIC: u64 = u64::from_le_bytes(*b"OWUNPK01");
/// Places in the ring are multiples of this.
const ALIGN: u64 = 64;
/// Larger ones are unpacked as ever.
const LARGEST: usize = 32 << 20;
/// Bytes that wait for the writer at most; what comes on top is not kept this time.
const WAITING: usize = 128 << 20;
/// Left free on the drive in any case.
const LEFT_FREE: u64 = 10 << 30;
/// The same for the copy of a hard drive's files.
const COPY_LEFT_FREE: u64 = 20 << 30;
const WORDS: usize = 7;

/// Which bytes: the archive ([`stamp`]), where in it, how long, how long unpacked
/// at the end and between the two steps, and how it is packed.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) struct Key {
    pub(super) file: u64,
    pub(super) offset: u64,
    pub(super) packed: u32,
    pub(super) between: u32,
    pub(super) size: u32,
    pub(super) how: u32,
}

/// Where in the ring (counted on over its end), and the sum.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Place {
    at: u64,
    sum: u64,
}

fn turn(x: u64, y: u64) -> u64 {
    (x ^ y).wrapping_mul(0x9fb2_1c65_1e98_df25).rotate_left(29)
}

/// A sum of `bytes` for telling damage, four words at a time.
pub(super) fn sum(bytes: &[u8]) -> u64 {
    let mut lanes = [0x243f_6a88_85a3_08d3_u64, 0x1319_8a2e_0370_7344, 0xa409_3822_299f_31d0, 0x082e_fa98_ec4e_6c89];
    let (blocks, rest) = bytes.as_chunks::<32>();
    for block in blocks {
        for (lane, word) in lanes.iter_mut().zip(block.as_chunks::<8>().0) {
            *lane = turn(*lane, u64::from_le_bytes(*word));
        }
    }
    let mut last = [0_u8; 32];
    last[..rest.len()].copy_from_slice(rest);
    for (lane, word) in lanes.iter_mut().zip(last.as_chunks::<8>().0) {
        *lane = turn(*lane, u64::from_le_bytes(*word));
    }
    let all = lanes.iter().fold(bytes.len() as u64, |all, lane| turn(all, *lane));
    all ^ all >> 31
}

/// An archive as it is now: its name, length and time of its last change. 0: not known.
pub(super) fn stamp(name: &str, file: &File) -> u64 {
    let Ok(about) = file.metadata() else { return 0 };
    let changed = about.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok());
    let Some(changed) = changed else { return 0 };
    let leaf = name.rsplit(['\\', '/']).next().unwrap_or(name).to_ascii_lowercase();
    turn(turn(sum(leaf.as_bytes()), about.len()), changed.as_nanos() as u64).max(1)
}

fn to_words(key: &Key, place: &Place) -> [u64; WORDS] {
    let mut words = [
        place.at,
        place.sum,
        key.file,
        key.offset,
        u64::from(key.packed) | u64::from(key.size) << 32,
        u64::from(key.between) | u64::from(key.how) << 32,
        0,
    ];
    words[WORDS - 1] = words[..WORDS - 1].iter().fold(MAGIC, |all, word| turn(all, *word));
    words
}

fn from_words(words: &[u64; WORDS]) -> Option<(Key, Place)> {
    let place = Place { at: words[0], sum: words[1] };
    let key = Key {
        file: words[2],
        offset: words[3],
        packed: words[4] as u32,
        size: (words[4] >> 32) as u32,
        between: words[5] as u32,
        how: (words[5] >> 32) as u32,
    };
    (to_words(&key, &place) == *words).then_some((key, place))
}

fn to_bytes(words: &[u64; WORDS]) -> [u8; WORDS * 8] {
    let mut bytes = [0; WORDS * 8];
    for (to, word) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(words) {
        *to = word.to_le_bytes();
    }
    bytes
}

#[derive(Default)]
struct State {
    places: HashMap<Key, Place>,
    /// Oldest first; one counts only while `places` still has it there.
    order: VecDeque<(u64, Key)>,
    head: u64,
    waiting: VecDeque<(Key, Vec<u8>)>,
    waiting_bytes: usize,
    /// On the way to the disk.
    coming: HashSet<Key>,
    /// The drive refused a write, or the end.
    over: bool,
}

struct Cache {
    /// For the readers' own handles.
    number: u64,
    data: PathBuf,
    room: u64,
    /// Nothing more is written when the drive has less than this free.
    left: u64,
    state: Mutex<State>,
    wake: Condvar,
    /// Looked for, served, their KiB, written, not written for want of room in the
    /// queue, not right, nanoseconds of reading the served ones.
    counts: [AtomicU64; 7],
}

pub(super) enum Look {
    Here(Place),
    /// Unpack it and give it to [`keep`].
    Keep,
    No,
}

fn read_index(path: &Path, room: u64) -> Option<Vec<(Key, Place)>> {
    let mut bytes = Vec::new();
    File::open(path).ok()?.read_to_end(&mut bytes).ok()?;
    let mut lines = bytes.as_chunks::<{ WORDS * 8 }>().0.iter().map(|line| {
        let mut words = [0; WORDS];
        for (word, from) in words.iter_mut().zip(line.as_chunks::<8>().0) {
            *word = u64::from_le_bytes(*from);
        }
        words
    });
    if lines.next()? != head_words(room) {
        return None;
    }
    // One that was half written ends nothing: the ones behind it are whole.
    Some(lines.filter_map(|words| from_words(&words)).collect())
}

fn head_words(room: u64) -> [u64; WORDS] {
    [MAGIC, room, ALIGN, 0, 0, 0, 0]
}

impl Cache {
    fn open(dir: &Path, name: &str, room: u64, left: u64) -> std::io::Result<(Arc<Cache>, File, File)> {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        std::fs::create_dir_all(dir)?;
        let (data, index) = (dir.join(format!("{name}.bin")), dir.join(format!("{name}.idx")));
        let mut state = State::default();
        let known = data.exists().then(|| read_index(&index, room)).flatten();
        let writer = OpenOptions::new().read(true).write(true).create(true).truncate(false).open(&data)?;
        let lines;
        if let Some(mut known) = known {
            lines = known.len();
            known.sort_by_key(|(_, place)| place.at);
            state.head = known.last().map_or(0, |(key, place)| (place.at + u64::from(key.size)).next_multiple_of(ALIGN));
            for (key, place) in known {
                if place.at + room >= state.head {
                    state.places.insert(key, place);
                    state.order.push_back((place.at, key));
                }
            }
        } else {
            writer.set_len(0)?;
            lines = usize::MAX;
        }
        // Lines of what the ring has gone over: written anew without them.
        if lines > 2 * state.places.len() + 1024 {
            let new = dir.join(format!("{name}.new"));
            let mut to = std::io::BufWriter::new(File::create(&new)?);
            to.write_all(&to_bytes(&head_words(room)))?;
            for (at, key) in &state.order {
                if let Some(place) = state.places.get(key).filter(|place| place.at == *at) {
                    to.write_all(&to_bytes(&to_words(key, place)))?;
                }
            }
            to.into_inner().map_err(|e| e.into_error())?.sync_all()?;
            std::fs::rename(&new, &index)?;
        }
        let mut lines = OpenOptions::new().append(true).open(&index)?;
        // Whole lines again after one that was cut short.
        let odd = lines.metadata()?.len() % (WORDS as u64 * 8);
        if odd != 0 {
            lines.write_all(&vec![0; WORDS * 8 - odd as usize])?;
        }
        let cache = Arc::new(Cache {
            number: NEXT.fetch_add(1, Relaxed),
            data,
            room,
            left,
            state: Mutex::new(state),
            wake: Condvar::new(),
            counts: Default::default(),
        });
        Ok((cache, writer, lines))
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn look(&self, key: &Key) -> Look {
        self.counts[0].fetch_add(1, Relaxed);
        let mut state = self.lock();
        if let Some(place) = state.places.get(key) {
            return Look::Here(*place);
        }
        let size = key.size as usize;
        if state.over || key.file == 0 || size == 0 || size > LARGEST || state.coming.contains(key) {
            return Look::No;
        }
        if state.waiting_bytes + size > WAITING {
            self.counts[4].fetch_add(1, Relaxed);
            return Look::No;
        }
        state.coming.insert(*key);
        Look::Keep
    }

    /// Fills `out`, all of the load; `false`: it was not right, and is forgotten.
    fn read(&self, key: &Key, place: Place, out: &mut [u8]) -> bool {
        thread_local! {
            static HANDLE: std::cell::RefCell<Option<(u64, File)>> = const { std::cell::RefCell::new(None) };
        }
        let started = Instant::now();
        let good = out.len() == key.size as usize
            && HANDLE.with_borrow_mut(|handle| {
                if handle.as_ref().is_none_or(|(number, _)| *number != self.number) {
                    *handle = File::open(&self.data).ok().map(|file| (self.number, file));
                }
                let Some((_, file)) = handle else { return false };
                let (mut done, from) = (0, place.at % self.room);
                while done < out.len() {
                    match file.seek_read(&mut out[done..], from + done as u64) {
                        Ok(n) if n != 0 => done += n,
                        _ => return false,
                    }
                }
                true
            })
            && sum(out) == place.sum;
        if good {
            self.counts[1].fetch_add(1, Relaxed);
            self.counts[2].fetch_add(out.len() as u64 >> 10, Relaxed);
            self.counts[6].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        } else {
            self.counts[5].fetch_add(1, Relaxed);
            let mut state = self.lock();
            if state.places.get(key) == Some(&place) {
                state.places.remove(key);
            }
        }
        good
    }

    /// `None`: it could not be unpacked after all.
    fn keep(&self, key: Key, bytes: Option<Vec<u8>>) {
        let mut state = self.lock();
        match bytes {
            Some(bytes) if bytes.len() == key.size as usize && !state.over => {
                state.waiting_bytes += bytes.len();
                state.waiting.push_back((key, bytes));
                drop(state);
                self.wake.notify_one();
            }
            _ => {
                state.coming.remove(&key);
            }
        }
    }

    /// Writes what waits, until the end.
    fn write(&self, data: &File, index: &mut File) {
        let mut lines: Vec<u8> = Vec::new();
        let mut state = self.lock();
        loop {
            let Some((key, bytes)) = state.waiting.pop_front() else {
                if !lines.is_empty() {
                    drop(state);
                    let done = index.write_all(&lines);
                    lines.clear();
                    state = self.lock();
                    state.over |= done.is_err();
                    continue;
                }
                if state.over {
                    return;
                }
                state = self.wake.wait(state).unwrap_or_else(|e| e.into_inner());
                continue;
            };
            let size = bytes.len() as u64;
            let mut at = state.head;
            if at % self.room + size > self.room {
                at = at.next_multiple_of(self.room);
            }
            state.head = (at + size).next_multiple_of(ALIGN);
            while let Some((old, was)) = state.order.front().copied()
                && old + self.room < state.head
            {
                state.order.pop_front();
                if state.places.get(&was).is_some_and(|place| place.at == old) {
                    state.places.remove(&was);
                }
            }
            drop(state);
            let place = Place { at, sum: sum(&bytes) };
            let mut done = 0;
            // Others fill the drive too, while the ring still grows to its size.
            let mut failed = at < self.room
                && self.left != 0
                && at >> 26 != (at + size) >> 26
                && self.data.parent().and_then(free_on).is_some_and(|free| free < self.left / 2);
            if failed {
                eprintln!("oldwolf loads on disk | the drive is nearly full, no more is kept: {}", self.data.display());
            }
            while done < bytes.len() && !failed {
                match data.seek_write(&bytes[done..], at % self.room + done as u64) {
                    Ok(n) if n != 0 => done += n,
                    other => {
                        tracing::warn!(?other, "what was unpacked could not be written; no more of it is kept");
                        failed = true;
                    }
                }
            }
            if !failed {
                lines.extend_from_slice(&to_bytes(&to_words(&key, &place)));
                self.counts[3].fetch_add(1, Relaxed);
            }
            if lines.len() >= 512 * WORDS * 8 {
                failed |= index.write_all(&lines).is_err();
                lines.clear();
            }
            drop(bytes);
            state = self.lock();
            state.waiting_bytes -= size as usize;
            state.coming.remove(&key);
            if failed {
                state.over = true;
                state.waiting.clear();
                state.waiting_bytes = 0;
                state.coming.clear();
            } else {
                state.places.insert(key, place);
                state.order.push_back((at, key));
            }
        }
    }
}

fn free_on(dir: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    let name: Vec<u16> = dir.as_os_str().encode_wide().chain([0]).collect();
    let mut free = 0;
    // SAFETY: a NUL-terminated name, and a place for the one answer asked for.
    let ok = unsafe {
        windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW(
            name.as_ptr(), &mut free, std::ptr::null_mut(), std::ptr::null_mut(),
        )
    };
    (ok != 0).then_some(free)
}

fn cache() -> Option<&'static Arc<Cache>> {
    static CACHE: OnceLock<Option<Arc<Cache>>> = OnceLock::new();
    CACHE.get_or_init(|| start("unpacked", "OLDWOLF_UNPACKED_GB", "OLDWOLF_UNPACKED_DIR", LEFT_FREE)).as_ref()
}

/// The copy of what was read from a hard drive.
fn copy() -> Option<&'static Arc<Cache>> {
    static COPY: OnceLock<Option<Arc<Cache>>> = OnceLock::new();
    COPY.get_or_init(|| start("hdd-copy", "OLDWOLF_SSD_COPY_GB", "OLDWOLF_SSD_COPY_DIR", COPY_LEFT_FREE)).as_ref()
}

fn start(name: &str, room: &str, place: &str, left: u64) -> Option<Arc<Cache>> {
            let gb = std::env::var(room).ok()?.trim().parse::<u64>().ok().filter(|gb| *gb != 0)?;
            let room = gb.min(1024) << 30;
            let dir = std::env::var_os(place).map(PathBuf::from).or_else(|| {
                std::env::var_os("LOCALAPPDATA").map(|dir| PathBuf::from(dir).join("oldwolf-unpacked"))
            })?;
            let opened = (|| {
                std::fs::create_dir_all(&dir)?;
                let has = std::fs::metadata(dir.join(format!("{name}.bin"))).map_or(0, |about| about.len());
                let free = free_on(&dir).unwrap_or(0);
                if free + has < room + left {
                    return Err(std::io::Error::other(format!("only {} GB free on that drive", free >> 30)));
                }
                Cache::open(&dir, name, room, left)
            })();
            match opened {
                Ok((cache, data, mut index)) => {
                    let state = cache.lock();
                    let held: u64 = state.places.keys().map(|key| u64::from(key.size)).sum();
                    eprintln!(
                        "oldwolf loads on disk | {name}: dir={} room_gb={gb} holds={} mib={}",
                        dir.display(), state.places.len(), held >> 20
                    );
                    drop(state);
                    let ours = cache.clone();
                    let writer = std::thread::Builder::new().name("oldwolf-unpacked".into()).spawn(move || {
                        use windows_sys::Win32::System::Threading::{
                            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                        };
                        // SAFETY: the calling thread's own setting.
                        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
                        ours.write(&data, &mut index);
                    });
                    writer.is_ok().then_some(cache)
                }
                Err(error) => {
                    eprintln!("oldwolf loads on disk | {name} off: dir={} {error}", dir.display());
                    None
                }
            }
}

pub(super) fn look(key: &Key) -> Look {
    if !ON.load(Relaxed) {
        return Look::No;
    }
    cache().map_or(Look::No, |cache| cache.look(key))
}

pub(super) fn read(key: &Key, place: Place, out: &mut [u8]) -> bool {
    cache().is_some_and(|cache| cache.read(key, place, out))
}

/// Bytes of an archive as they are in it.
fn as_they_are(file: u64, offset: u64, len: u32) -> Key {
    Key { file, offset, packed: len, between: 0, size: len, how: u32::MAX }
}

/// Whether the copy has these bytes, so that nobody need wait for the hard drive.
pub(super) fn copied(file: u64, offset: u64, len: u32) -> bool {
    ON.load(Relaxed) && copy().is_some_and(|copy| copy.lock().places.contains_key(&as_they_are(file, offset, len)))
}

/// Fills `out`, memory of our own, with the bytes at `offset` of an archive: from the
/// copy, or by `read`, and then the copy gets them.
pub(super) fn by_the_copy<E>(file: u64, offset: u64, out: &mut [u8], read: impl FnOnce(&mut [u8]) -> Result<(), E>) -> Result<(), E> {
    let Some(copy) = copy().filter(|_| ON.load(Relaxed)) else { return read(out) };
    through(copy, &as_they_are(file, offset, out.len() as u32), out, read)
}

fn through<E>(copy: &Cache, key: &Key, out: &mut [u8], read: impl FnOnce(&mut [u8]) -> Result<(), E>) -> Result<(), E> {
    match copy.look(key) {
        Look::Here(place) => if copy.read(key, place, out) { Ok(()) } else { read(out) },
        Look::Keep => {
            let done = read(out);
            copy.keep(*key, done.is_ok().then(|| out.to_vec()));
            done
        }
        Look::No => read(out),
    }
}

/// Whether there is a copy at all.
pub(super) fn copies() -> bool {
    ON.load(Relaxed) && copy().is_some()
}

/// What the copy has there led to nothing good: it is read from the archive again.
pub(super) fn forget(file: u64, offset: u64, len: u32) {
    if let Some(copy) = copy() {
        copy.lock().places.remove(&as_they_are(file, offset, len));
    }
}

/// What [`Look::Keep`] waits for: goes to the disk with `bytes`, and is let go without.
pub(super) struct Wanted {
    key: Key,
    bytes: Option<Vec<u8>>,
}

impl Wanted {
    pub(super) fn new(key: Key) -> Wanted {
        Wanted { key, bytes: None }
    }

    pub(super) fn is(&mut self, bytes: Vec<u8>) {
        self.bytes = Some(bytes);
    }
}

impl Drop for Wanted {
    fn drop(&mut self) {
        if let Some(cache) = cache() {
            cache.keep(self.key, self.bytes.take());
        }
    }
}

/// For the log, since the last call, for each of `frames`.
pub fn line(frames: f64) -> Option<String> {
    let lines: Vec<String> = [("unpacked", cache()), ("hdd-copy", copy())]
        .into_iter()
        .filter_map(|(name, cache)| Some(format!("{name}: {}", line_of(cache?, frames))))
        .collect();
    (!lines.is_empty()).then(|| lines.join(" || "))
}

fn line_of(cache: &Cache, frames: f64) -> String {
    let state = cache.lock();
    let (holds, waiting) = (state.places.len(), state.waiting_bytes >> 20);
    let (round, over) = (state.head as f64 / cache.room as f64, state.over);
    drop(state);
    let [looked, here, kib, put, left, bad, nanos] =
        cache.counts.each_ref().map(|count| count.swap(0, Relaxed) as f64 / frames.max(1.0));
    format!(
        "on={} loads={looked:.1} served={here:.1} their_kib={kib:.0} read_ms={:.2} written={put:.1} no_room={left:.2} \
         not_right={bad:.3} | holds={holds} waiting_mib={waiting} rounds={round:.3} over={over}",
        u8::from(ON.load(Relaxed)),
        nanos / 1e6,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(n: u64, size: u32) -> Key {
        Key { file: 7, offset: n, packed: 9, between: 0, size, how: 1 }
    }

    fn bytes(key: &Key) -> Vec<u8> {
        let mut x = key.offset.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ u64::from(key.size) | 1;
        (0..key.size).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x as u8 }).collect()
    }

    fn with<R>(dir: &Path, room: u64, run: impl FnOnce(&Cache) -> R) -> R {
        let (cache, data, mut index) = Cache::open(dir, "unpacked", room, 0).unwrap();
        std::thread::scope(|s| {
            s.spawn(|| cache.write(&data, &mut index));
            struct End<'a>(&'a Cache);
            impl Drop for End<'_> {
                fn drop(&mut self) {
                    settle(self.0);
                    self.0.lock().over = true;
                    self.0.wake.notify_all();
                }
            }
            let _end = End(&cache);
            run(&cache)
        })
    }

    fn settle(cache: &Cache) {
        while !cache.lock().coming.is_empty() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// `true` when it came from the disk.
    fn load(cache: &Cache, key: Key) -> bool {
        match cache.look(&key) {
            Look::Here(place) => {
                let mut out = vec![0xee; key.size as usize];
                let good = cache.read(&key, place, &mut out);
                assert!(!good || out == bytes(&key));
                good
            }
            Look::Keep => { cache.keep(key, Some(bytes(&key))); false }
            Look::No => false,
        }
    }

    #[test]
    fn the_second_time_is_served_and_also_after_a_new_start() {
        let dir = tempfile::tempdir().unwrap();
        let keys: Vec<Key> = (0..300).map(|n| key(n, 1 + n as u32 * 97)).collect();
        with(dir.path(), 64 << 20, |cache| {
            for k in &keys { assert!(!load(cache, *k)); }
            settle(cache);
            for k in &keys { assert!(load(cache, *k)); }
            assert!(!load(cache, Key { how: 2, ..keys[3] }));
            assert!(!load(cache, Key { file: 8, ..keys[3] }));
        });
        with(dir.path(), 64 << 20, |cache| for k in &keys { assert!(load(cache, *k)); });
        // Another size of the ring begins anew.
        with(dir.path(), 32 << 20, |cache| assert!(!load(cache, keys[5])));
    }

    /// The copy of a hard drive's files: the archive is asked once for each piece, also
    /// over a new start; an error is told and not kept; what is broken is read again.
    #[test]
    fn a_copy_asks_the_archive_once() {
        let dir = tempfile::tempdir().unwrap();
        let asked = AtomicU64::new(0);
        let get = |cache: &Cache, n: u64| {
            let key = as_they_are(5, n * 100_000, 30_000 + n as u32);
            let mut out = vec![0; key.size as usize];
            let done = through(cache, &key, &mut out, |out| {
                asked.fetch_add(1, Relaxed);
                out.copy_from_slice(&bytes(&key));
                if n == 99 { Err("end of the file") } else { Ok(()) }
            });
            assert!(out == bytes(&key));
            done
        };
        with(dir.path(), 64 << 20, |cache| {
            for n in 0..50 { get(cache, n).unwrap(); }
            settle(cache);
            for n in 0..50 { get(cache, n).unwrap(); }
            assert_eq!(asked.swap(0, Relaxed), 50);
            assert!(get(cache, 99).is_err() && get(cache, 99).is_err());
            assert_eq!(asked.swap(0, Relaxed), 2);
        });
        let file = OpenOptions::new().write(true).open(dir.path().join("unpacked.bin")).unwrap();
        file.seek_write(&[1, 2, 3], 10).unwrap();
        with(dir.path(), 64 << 20, |cache| {
            for n in 0..50 { get(cache, n).unwrap(); }
            assert_eq!(asked.load(Relaxed), 1, "the broken one");
        });
    }

    #[test]
    fn damage_is_seen_and_unpacked_again() {
        let dir = tempfile::tempdir().unwrap();
        let k = key(1, 50_000);
        with(dir.path(), 1 << 20, |cache| { load(cache, k); });
        let file = OpenOptions::new().write(true).open(dir.path().join("unpacked.bin")).unwrap();
        file.seek_write(&[1, 2, 3], 31_000).unwrap();
        let mut index = OpenOptions::new().append(true).open(dir.path().join("unpacked.idx")).unwrap();
        index.write_all(&[9; 13]).unwrap();
        drop((file, index));
        with(dir.path(), 1 << 20, |cache| {
            assert!(!load(cache, k));
            assert!(!load(cache, k));
            settle(cache);
            assert!(load(cache, k));
        });
        with(dir.path(), 1 << 20, |cache| assert!(load(cache, k)));
        // The file is gone but its lines are not.
        std::fs::remove_file(dir.path().join("unpacked.bin")).unwrap();
        with(dir.path(), 1 << 20, |cache| assert!(!load(cache, k)));
    }

    /// Twelve threads, a ring that goes round many times, three starts.
    #[test]
    fn many_threads_and_a_full_ring_give_the_right_bytes() {
        let dir = tempfile::tempdir().unwrap();
        for start in 0..3 {
            let served = AtomicU64::new(0);
            with(dir.path(), 4 << 20, |cache| {
                std::thread::scope(|s| for t in 0..12_u64 {
                    let served = &served;
                    s.spawn(move || {
                        let mut x = 0x1234_5678_9abc_def1 ^ (t + 1 + start * 20) << 32;
                        for _ in 0..3000 {
                            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                            // Mostly the few that fit, now and then others that push them out.
                            let n = if x >> 40 & 7 == 0 { x >> 8 & 0xfff } else { x >> 8 & 31 };
                            if load(cache, key(n, 1 + (n as u32 * 7919) % 60_000)) { served.fetch_add(1, Relaxed); }
                        }
                    });
                });
                settle(cache);
                let state = cache.lock();
                assert!(state.head > 3 * cache.room);
                let held: u64 = state.places.keys().map(|k| u64::from(k.size)).sum();
                assert!(held <= cache.room);
                // Nothing lies over another.
                let mut all: Vec<(u64, u64)> = state.places.iter()
                    .map(|(k, p)| (p.at % cache.room, p.at % cache.room + u64::from(k.size))).collect();
                all.sort_unstable();
                assert!(all.windows(2).all(|w| w[0].1 <= w[1].0));
                assert!(all.iter().all(|(_, end)| *end <= cache.room));
            });
            // How many depends on how fast the disk is beside the threads.
            assert!(served.load(Relaxed) > 100, "{served:?}");
        }
    }

    #[test]
    fn the_sum_sees_every_bit_and_the_length() {
        let data = bytes(&key(4, 100));
        let right = sum(&data);
        for bit in 0..800 {
            let mut other = data.clone();
            other[bit / 8] ^= 1 << (bit % 8);
            assert_ne!(sum(&other), right);
        }
        assert_ne!(sum(&data[..99]), right);
        assert_ne!(sum(&[]), sum(&[0]));
    }

    #[test]
    #[ignore = "a measurement"]
    fn how_fast_the_sum_is() {
        let data = vec![5_u8; 100 << 10];
        let started = Instant::now();
        for _ in 0..20_000 { std::hint::black_box(sum(std::hint::black_box(&data))); }
        println!("{:.1} GB/s", 20_000.0 * data.len() as f64 / started.elapsed().as_secs_f64() / 1e9);
    }
}
