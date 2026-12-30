//! The title's ray tracing trees made by us (`own_memory::wanted`) and not by
//! the card programs of its library, which our card cannot run.
//!
//! Trees that come packed from the files are opened once, and every scene gets
//! a tree over the instances whose trees we have opened. Both are made on
//! threads of ours and copied to buffers of ours on the card, at the place in
//! the title's command list where the library would have built them. Moving
//! bodies are still left to the library, and no scene of ours names them.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    ffi::c_void,
    sync::{
        Mutex, MutexGuard, OnceLock,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

use super::{
    tree_make::{self as make, Corners, Geometry, Known},
    trees::{Build, packed, read},
};
use crate::direct::own_memory::{self, Held, Maker};

pub(super) use crate::direct::own_memory::wanted as on;

/// The most bytes the open trees take on the card (`OLDWOLF_OWN_TREES_MIB`).
fn room() -> u64 {
    static ROOM: OnceLock<u64> = OnceLock::new();
    *ROOM.get_or_init(|| {
        let mib = std::env::var("OLDWOLF_OWN_TREES_MIB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        mib.unwrap_or(384).clamp(16, 2048) << 20
    })
}

/// Work in flight may still read a tree that nobody names any more.
const RETIRE: Duration = Duration::from_secs(5);
/// A tree no scene has named for so long can make room for others.
const IDLE: Duration = Duration::from_secs(20);

fn lock<T>(of: &Mutex<T>) -> MutexGuard<'_, T> {
    of.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

struct Tree {
    known: Known,
    held: Held,
    bytes: u64,
    named: Instant,
}

/// The open trees by where the title has them, those on their way out, and the
/// bytes of the open ones.
#[derive(Default)]
struct Trees {
    open: BTreeMap<u64, Tree>,
    leaving: Vec<(Instant, Tree)>,
    bytes: u64,
    /// Goes up with every change of `open`.
    changes: u64,
}

impl Trees {
    fn remove(&mut self, address: u64) -> bool {
        let Some(tree) = self.open.remove(&address) else { return false };
        self.bytes -= tree.bytes;
        self.changes += 1;
        self.leaving.push((Instant::now(), tree));
        true
    }

    fn insert(&mut self, address: u64, tree: Tree) {
        self.remove(address);
        self.bytes += tree.bytes;
        self.changes += 1;
        self.open.insert(address, tree);
    }

    /// Lets go of the trees nobody has named for longest until `room` holds all.
    fn make_room(&mut self, room: u64, named: bool) -> u64 {
        self.leaving.retain(|(since, _)| named || since.elapsed() < RETIRE);
        if self.bytes <= room {
            return 0;
        }
        let mut idle: Vec<_> = self.open.iter().filter(|(_, tree)| tree.named.elapsed() >= IDLE).map(|(&at, tree)| (tree.named, at)).collect();
        idle.sort_unstable();
        let mut gone = 0;
        for (_, at) in idle {
            if self.bytes <= room {
                break;
            }
            gone += u64::from(self.remove(at));
        }
        gone
    }
}

static TREES: Mutex<Option<Trees>> = Mutex::new(None);

fn trees<R>(f: impl FnOnce(&mut Trees) -> R) -> R {
    f(lock(&TREES).get_or_insert_with(Trees::default))
}

/// What was made last for the scene at an address.
struct Last {
    list: Vec<u8>,
    /// Where the title keeps it.
    at: u64,
    changes: u64,
    /// Some of its trees were on their way.
    early: bool,
    /// `RAYS_HIT`: else there is nothing in it.
    hit: bool,
    held: Held,
    asked: Instant,
}

static LAST: Mutex<BTreeMap<u64, Last>> = Mutex::new(BTreeMap::new());
/// When a scene last came back or was emptied after [`GAP`] without a build.
static PAUSED: Mutex<Option<Instant>> = Mutex::new(None);
/// The title makes every scene in every frame. One it has not made for so long
/// may name trees that are gone, and is emptied with the next one that is made.
const GAP: Duration = Duration::from_secs(2);

/// Whether trees that left [`RETIRE`] ago are named nowhere.
fn all_made_since() -> bool {
    lock(&LAST).values().all(|last| last.asked.elapsed() < GAP) && lock(&PAUSED).is_none_or(|at| at.elapsed() >= RETIRE)
}

struct Opening {
    maker: Maker,
    trees: Vec<(u64, Vec<u8>)>,
}

struct Scene {
    maker: Maker,
    to: u64,
    held: Held,
    at: u64,
    list: Vec<u8>,
}

macro_rules! counts {
    ($($name:ident)*) => { $(static $name: AtomicU64 = AtomicU64::new(0);)* };
}
counts! { MADE SAME NS LONGEST_NS INSTANCES USED TOO_LONG TO_THE_LIBRARY OPENED OPEN_NS LET_GO MODELS LATE LOOKED }

fn add(to: &AtomicU64, n: u64) {
    to.fetch_add(n, Ordering::Relaxed);
}

/// Why trees could not be opened.
static FAILED: Mutex<BTreeMap<String, u32>> = Mutex::new(BTreeMap::new());

fn failed(why: String) {
    let mut failed = lock(&FAILED);
    if failed.len() < 32 || failed.contains_key(&why) {
        *failed.entry(why).or_default() += 1;
    }
}

/// Two threads: a scene does not wait for a hundred trees that stream in.
fn work<T: Send + 'static>(name: &str, line: usize, f: fn(T)) -> Option<mpsc::SyncSender<T>> {
    let (tx, rx) = mpsc::sync_channel::<T>(line);
    let made = std::thread::Builder::new().name(name.into()).spawn(move || {
        for one in rx {
            // Whatever goes wrong in there, the list is not left waiting.
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(one))).is_err() {
                failed(format!("{} fell over", std::thread::current().name().unwrap_or("?")));
            }
        }
    });
    made.ok().map(|_| tx)
}

fn openers() -> Option<&'static mpsc::SyncSender<Opening>> {
    static TX: OnceLock<Option<mpsc::SyncSender<Opening>>> = OnceLock::new();
    TX.get_or_init(|| work("tree-open", 64, open)).as_ref()
}

fn scenes() -> Option<&'static mpsc::SyncSender<Scene>> {
    static TX: OnceLock<Option<mpsc::SyncSender<Scene>>> = OnceLock::new();
    TX.get_or_init(|| work("tree-scene", 16, scene)).as_ref()
}

/// Trees packed in files; false when the library has to do it.
///
/// # Safety
/// `commands` is what the title gave the library.
pub(super) unsafe fn unpack(commands: *mut c_void, builds: impl Iterator<Item = Build>) -> bool {
    let Some(tx) = openers() else { return false };
    // SAFETY: the caller's promise.
    let Some(maker) = (unsafe { own_memory::begin(commands) }) else { return false };
    let mut all = Vec::new();
    for build in builds {
        // Something else is there from now on.
        trees(|trees| trees.remove(build.dest));
        match packed::whole(build) {
            Some(file) => all.push((build.dest, file)),
            None => failed("could not be read".into()),
        }
    }
    let _ = tx.send(Opening { maker, trees: all });
    true
}

/// Whether the build is one of ours, which is then on its way.
///
/// # Safety
/// `commands` is what the title gave the library.
pub(super) unsafe fn take(commands: *mut c_void, build: Build, reports: bool) -> bool {
    if build.kind != 0 {
        add(&MODELS, 1);
        trees(|trees| trees.remove(build.dest));
        return false;
    }
    let mut count = build.count as usize;
    if make::scene_size(count) as u64 > own_memory::SCENE_BYTES {
        add(&TOO_LONG, 1);
        while make::scene_size(count) as u64 > own_memory::SCENE_BYTES {
            count = count * 15 / 16;
        }
    }
    let mut list = vec![0; count * 64];
    if !reports
        && build.layout == 0
        && build.dest != 0
        && (list.is_empty() || read(build.what, &mut list))
        && let Some(tx) = scenes()
        // SAFETY: the caller's promise.
        && let Some(maker) = unsafe { own_memory::begin(commands) }
    {
        match maker.scene(build.dest) {
            Ok(held) => {
                if tx.send(Scene { maker, to: build.dest, held, at: build.what, list }).is_err() {
                    own_memory::not_made(build.dest);
                }
                return true;
            }
            Err(error) => failed(format!("no room for a scene: {error:#}")),
        }
    }
    add(&TO_THE_LIBRARY, 1);
    false
}

fn open(one: Opening) {
    let started = Instant::now();
    let (mut all, mut new) = (Vec::new(), Vec::new());
    for (address, file) in one.trees {
        let made = open_file(&file).and_then(|bytes| Ok((Known::of(&bytes)?, bytes))).map_err(str::to_owned);
        let made = made.and_then(|(mut known, bytes)| {
            let held = Held::new(&one.maker.gpu, bytes.len() as u64).map_err(|error| format!("no room on the card: {error:#}"))?;
            known.at = held.address();
            Ok((known, held, bytes))
        });
        match made {
            Ok((known, held, bytes)) => {
                new.push((address, Tree { known, held: held.clone(), bytes: bytes.len() as u64, named: Instant::now() }));
                all.push((held, bytes));
            }
            Err(why) => failed(why),
        }
    }
    let n = new.len() as u64;
    match one.maker.fill(all) {
        Ok(()) => {
            let named = !all_made_since();
            let gone = trees(|trees| {
                for (address, tree) in new {
                    trees.insert(address, tree);
                }
                trees.make_room(room(), named)
            });
            add(&LET_GO, gone);
            add(&OPENED, n);
        }
        Err(error) => failed(format!("no memory for them: {error:#}")),
    }
    add(&OPEN_NS, started.elapsed().as_nanos() as u64);
}

/// A scene with nothing in it: every ray in there misses.
pub(crate) fn empty_scene() -> Vec<u8> {
    make::scene(&[], |_| None).bytes
}

/// Whatever goes wrong before the scene is made, its next ray hears of it.
struct Owed(u64);

impl Drop for Owed {
    fn drop(&mut self) {
        own_memory::not_made(self.0);
    }
}

fn scene(one: Scene) {
    let started = Instant::now();
    let owed = Owed(one.to);
    add(&INSTANCES, one.list.len() as u64 / 64);
    let mut last = lock(&LAST).remove(&one.to);
    // Whatever a ray may come to is a tree, if one with nothing in it.
    let mut empty = own_memory::nobody_made(one.to);
    lock(&LAST).retain(|_, last| {
        let made = last.asked.elapsed() < GAP;
        if !made {
            empty.push(last.held.clone());
        }
        made
    });
    if !empty.is_empty() || last.as_ref().is_some_and(|last| last.asked.elapsed() >= GAP) {
        *lock(&PAUSED) = Some(Instant::now());
        last = None;
    }
    if let Some(last) = &last
        // The list of the last frame lies beside this one: had it been written
        // after the call, we would have read it too early.
        && LOOKED.fetch_add(1, Ordering::Relaxed).is_multiple_of(61)
        && last.at != one.at
    {
        let mut now = vec![0; last.list.len()];
        add(&LATE, u64::from(read(last.at, &mut now) && now != last.list));
    }
    let hit = crate::live::on(crate::live::Id::RaysHit);
    let named: HashSet<u64> = one.list.as_chunks::<64>().0.iter().map(|desc| u64::from_le_bytes(desc[56..].try_into().unwrap_or_default())).collect();
    let mut early = false;
    let (known, changes) = trees(|trees| {
        let now = Instant::now();
        let mut known = HashMap::with_capacity(named.len());
        for address in named {
            if let Some(tree) = trees.open.get_mut(&address) {
                tree.named = now;
                if tree.held.copied() {
                    known.insert(address, tree.known);
                } else {
                    early = true;
                }
            }
        }
        (known, trees.changes)
    });
    if let Some(last) = last
        && last.list == one.list
        && last.changes == changes
        && last.hit == hit
        && !last.early
        && last.held.copied()
    {
        add(&SAME, 1);
        lock(&LAST).insert(one.to, Last { at: one.at, asked: Instant::now(), ..last });
        std::mem::forget(owed);
        return;
    }
    let made = make::scene(&one.list, |address| known.get(&address).copied().filter(|_| hit));
    add(&USED, made.used as u64);
    let mut all = vec![(one.held.clone(), made.bytes)];
    all.extend(empty.into_iter().map(|held| (held, empty_scene())));
    match one.maker.fill(all) {
        Ok(()) => {
            lock(&LAST).insert(one.to, Last { list: one.list, at: one.at, changes, early, hit, held: one.held, asked: Instant::now() });
            std::mem::forget(owed);
        }
        Err(error) => failed(format!("no memory for a scene: {error:#}")),
    }
    add(&MADE, 1);
    let ns = started.elapsed().as_nanos() as u64;
    add(&NS, ns);
    LONGEST_NS.fetch_max(ns, Ordering::Relaxed);
}

/// Opens a tree from what [`packed`] wrote down of it.
pub(super) fn open_file(file: &[u8]) -> Result<Vec<u8>, &'static str> {
    let long = |at: usize| Some(u64::from_le_bytes(file.get(at..at + 8)?.try_into().ok()?));
    let word = |at: usize| Some(u32::from_le_bytes(file.get(at..at + 4)?.try_into().ok()?));
    let mut parts: HashMap<(u32, u32), &[u8]> = HashMap::new();
    let mut without: HashMap<u32, &'static str> = HashMap::new();
    for i in 0..word(16).ok_or("no file")? as usize {
        let at = packed::HEADER + packed::ENTRY * i;
        if word(at + 28).ok_or("a file cut short")? == 0 {
            let from = word(at + 24).ok_or("a file cut short")? as usize;
            let to = from + long(at + 16).ok_or("a file cut short")? as usize;
            let key = (word(at).ok_or("a file cut short")?, word(at + 4).ok_or("a file cut short")?);
            parts.insert(key, file.get(from..to).ok_or("a file cut short")?);
        } else if word(at) == Some(packed::VERTICES)
            && let Some(geometry) = word(at + 4)
        {
            without.insert(geometry, packed::why_not(word(at + 28).unwrap_or(0), long(at + 8).unwrap_or(0)));
        }
    }
    let part = |kind: u32, i: u32| parts.get(&(kind, i)).copied();
    let count = word(48).ok_or("a file cut short")?;
    if count > 1 << 16 {
        return Err("too many geometries");
    }
    let geometries = (0..count)
        .map(|i| {
            let desc = part(packed::GEOMETRY, i).ok_or("no geometry")?;
            let word = |at: usize| u32::from_le_bytes(desc[at..at + 4].try_into().unwrap_or_default());
            let bytes = part(packed::VERTICES, i).ok_or_else(|| without.get(&i).copied().unwrap_or("no vertices"))?;
            let corners = match (word(20), word(48)) {
                (6, stride) if stride >= 12 => Corners::Floats { bytes, stride: stride as usize },
                (16, 8) => Corners::Packed { bytes, place: part(packed::PLACE, i).ok_or("no place of the vertices")? },
                _ => return Err("vertices of another kind"),
            };
            let list = part(packed::INDICES, i).ok_or("no indices")?;
            let indices = match make::indices(list) {
                Err(_) if matches!(word(16), 53 | 57) => {
                    list.as_chunks::<2>().0.iter().map(|two| u16::from_le_bytes(*two)).collect()
                }
                other => other?,
            };
            Ok(Geometry { corners, indices, transform: part(packed::TRANSFORM, i).unwrap_or(&[]) })
        })
        .collect::<Result<Vec<_>, _>>()?;
    make::open(part(packed::SOURCE, u32::MAX).ok_or("no tree in it")?, &geometries, &mut make::Told::default())
}

/// One line every five seconds.
pub(super) fn report() {
    let take = |of: &AtomicU64| of.swap(0, Ordering::Relaxed);
    let (open, mib, waits, leaving) = trees(|trees| {
        let waits = trees.open.values().filter(|tree| !tree.held.copied()).count();
        (trees.open.len(), trees.bytes >> 20, waits, trees.leaving.len())
    });
    let (made, ns) = (take(&MADE), take(&NS));
    eprintln!(
        "oldwolf own trees | scenes made={made} same={} ms={:.2} longest={:.2} instances={} in_new_trees={} too_long={} to_the_library={} | opened={} ms={:.1} open={open} mib={mib} not_copied={waits} leaving={leaving} let_go={} failed={:?} | models={} | lists late={}",
        take(&SAME),
        ns as f64 * 1e-6 / made.max(1) as f64,
        take(&LONGEST_NS) as f64 * 1e-6,
        take(&INSTANCES),
        take(&USED),
        take(&TOO_LONG),
        take(&TO_THE_LIBRARY),
        take(&OPENED),
        take(&OPEN_NS) as f64 * 1e-6,
        take(&LET_GO),
        lock(&FAILED),
        take(&MODELS),
        LATE.load(Ordering::Relaxed),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn own_trees_broken_files_are_errors() {
        assert!(open_file(&[]).is_err());
        let mut file = vec![0; packed::HEADER];
        assert!(open_file(&file).is_err());
        file[16] = 9;
        assert!(open_file(&file).is_err());
        file[16] = 0;
        file[48..52].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(open_file(&file).is_err());
    }

    /// The way the game goes, with its own trees (`OW_TREES`, a folder).
    #[test]
    fn own_trees_of_the_game() {
        let Some(folder) = std::env::var_os("OW_TREES") else { return };
        let (mut good, mut bytes, mut bad) = (0, 0, BTreeMap::<&str, u32>::new());
        let mut time = std::time::Duration::ZERO;
        for file in std::fs::read_dir(folder).unwrap().filter_map(|file| Some(file.ok()?.path())) {
            if file.extension().is_none_or(|e| e != "owp") {
                continue;
            }
            let file = std::fs::read(file).unwrap();
            let started = Instant::now();
            match open_file(&file).and_then(|open| Ok((Known::of(&open)?, open.len()))) {
                Ok((_, len)) => (good, bytes) = (good + 1, bytes + len),
                Err(why) => *bad.entry(why).or_default() += 1,
            }
            time += started.elapsed();
        }
        eprintln!("own trees of the game | good={good} bytes={bytes} ms={:.1} bad={bad:?}", time.as_secs_f64() * 1e3);
    }
}
