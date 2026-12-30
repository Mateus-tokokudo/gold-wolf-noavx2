//! OW-RTMEMORY: raw title (guest) addresses in shaders reach GPU memory
//! through a page directory, for programs translated with
//! `spirv::with_title_memory(true)` (`<key>.tmem.owc`, listed in
//! `OLDWOLF_TITLE_MEMORY_KEYS`).
//!
//! The directory holds one u64 device address per 64 KiB title page (0 =
//! missing). A shader that meets a missing page reads zeros (a BVH node
//! then misses), notes the page in the fault buffer and sets its dword 0.
//! The host reads that one dword when a listed program is recorded, maps
//! the noted pages for later submissions, and never waits on the GPU.
//!
//! Kept outside `spirv` so the compiler stamp does not change.

use std::{
    collections::{BTreeMap, HashSet},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
    time::{Duration, Instant},
};

use crate::{
    gpu::Gpu,
    memory::{Buffer, Placement},
    spirv::title_memory_layout::{DIRECTORY_FROM_END, FAULTS, FAULTS_FROM_END, FETCH_DWORD, OUTSIDE_DWORD, PAGES},
};

const PAGE: u64 = 1 << 16;
/// First try a window this large, so one copy covers many pages
/// (`copy_backing` keeps a bounded number of copies).
const WIDE: u64 = 2 << 20;
/// A cleared entry's buffer stays alive this long: work already submitted
/// may still read through the old entry.
const RETIRE: Duration = Duration::from_secs(3);
/// Bytes past a page's end that one access may read: a 32-bit box node is
/// 128 bytes at a 64-byte alignment.
const TAIL: u64 = 128;

/// `OLDWOLF_TITLE_MEMORY=1`: needs lean compute (the records tail publishes
/// the two addresses) and copy backing.
pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("OLDWOLF_TITLE_MEMORY").is_some_and(|v| v == "1")
            && crate::copy_backing::enabled()
    })
}

/// `OLDWOLF_TITLE_MEMORY_KEYS=<file>`: lines `<16 or 32 hex key>` of
/// programs to translate with the page directory. `#` starts a comment.
pub(crate) fn listed(hash: &str) -> bool {
    static KEYS: OnceLock<Vec<String>> = OnceLock::new();
    if !enabled() {
        return false;
    }
    let keys = KEYS.get_or_init(|| {
        let Some(path) = std::env::var_os("OLDWOLF_TITLE_MEMORY_KEYS").filter(|v| !v.is_empty() && v != "0") else {
            return Vec::new();
        };
        std::fs::read_to_string(&path)
            .unwrap_or_default()
            .lines()
            .filter_map(|line| line.split('#').next()?.split_whitespace().next())
            .filter(|key| key.len() >= 16 && key.chars().all(|c| c.is_ascii_hexdigit()))
            .map(str::to_ascii_lowercase)
            .collect()
    });
    keys.iter().any(|key| hash.starts_with(key.as_str()))
}

/// A cache file name for the directory variant: `.tmem` before `.owc`.
pub(crate) fn variant_name(filename: &str) -> String {
    match filename.strip_suffix(".owc") {
        Some(stem) => format!("{stem}.tmem.owc"),
        None => format!("{filename}.tmem"),
    }
}

pub(crate) fn is_variant(path: Option<&std::path::Path>) -> bool {
    path.and_then(|p| p.file_name()).is_some_and(|n| n.to_string_lossy().ends_with(".tmem.owc"))
}

#[derive(Clone)]
enum Backing {
    /// The direct title arena: tracked by guest address.
    Arena,
    /// A copy: tracked by its copy id.
    Copy,
    /// Core memory (`OLDWOLF_CORE_MEMORY`): the title's own pages, imported
    /// once; checked again when the title remaps.
    Core,
}

struct Entry {
    buffer: Arc<Buffer>,
    /// Byte offset of the page start in `buffer`.
    offset: u64,
    backing: Backing,
}

struct Map {
    gpu: Arc<Gpu>,
    directory: Buffer,
    faults: Buffer,
    entries: BTreeMap<u32, Entry>,
    refused: HashSet<u32>,
    retired: Vec<(Instant, Arc<Buffer>)>,
    /// Entries merged into runs of one backing, for `track` and `sweep`:
    /// per dispatch the host walks runs, never pages.
    runs: Vec<Run>,
    /// End of the mapped host records buffer last published to (0: none),
    /// so `prepare` can check the two addresses are still there.
    records_end: usize,
    /// Core memory view-table epoch the core entries were checked at.
    core_epoch: u64,
}

struct Run {
    buffer: Arc<Buffer>,
    /// Arena: the guest address; copy: the copy id.
    key: u64,
    offset: u64,
    bytes: u64,
    arena: bool,
    core: bool,
    first: u32,
    pages: u32,
}

static MAP: Mutex<Option<Map>> = Mutex::new(None);

#[derive(Default)]
pub(crate) struct Stats {
    pub(crate) faults: AtomicU64,
    pub(crate) mapped: AtomicU64,
    pub(crate) refused: AtomicU64,
    pub(crate) cleared: AtomicU64,
    pub(crate) prepare_calls: AtomicU64,
    pub(crate) prepare_ns: AtomicU64,
    pub(crate) track_calls: AtomicU64,
    pub(crate) track_ns: AtomicU64,
    /// Fault flag set but no nonzero page noted: page 0 (a null title
    /// address), which `drain` cannot tell from an empty place.
    pub(crate) flag_only: AtomicU64,
    /// Fault flag seen set at all.
    pub(crate) flags: AtomicU64,
    /// `prepare` found the records tail not holding the directory/fault
    /// addresses (the shaders then see 0 and note nothing).
    pub(crate) tail_bad: AtomicU64,
    /// Shader accesses past the directory (a wrong base).
    pub(crate) outside: AtomicU64,
    /// BVH node fetches through the directory.
    pub(crate) fetches: AtomicU64,
}

pub(crate) static STATS: Stats = Stats {
    faults: AtomicU64::new(0),
    mapped: AtomicU64::new(0),
    refused: AtomicU64::new(0),
    cleared: AtomicU64::new(0),
    prepare_calls: AtomicU64::new(0),
    prepare_ns: AtomicU64::new(0),
    track_calls: AtomicU64::new(0),
    track_ns: AtomicU64::new(0),
    flag_only: AtomicU64::new(0),
    flags: AtomicU64::new(0),
    tail_bad: AtomicU64::new(0),
    outside: AtomicU64::new(0),
    fetches: AtomicU64::new(0),
};

/// Write the directory's and the fault buffer's device addresses into the
/// mapped records buffer's read-guard page (before its first upload).
/// Without the directory both stay 0 and listed programs read zeros.
pub(crate) fn publish(gpu: &Arc<Gpu>, records: &Buffer) -> anyhow::Result<()> {
    if !enabled() {
        return Ok(());
    }
    let guard = crate::direct::bindless::read_guard_bytes();
    anyhow::ensure!(guard >= 64 && records.size >= guard, "title memory needs the records read guard");
    let mut slot = MAP.lock().unwrap_or_else(|e| e.into_inner());
    if slot.is_none() {
        let directory = Buffer::new(gpu, u64::from(PAGES) * 8, Placement::Mapped)?;
        let faults = Buffer::new(gpu, u64::from(FAULTS + 2) * 4, Placement::Mapped)?;
        for b in [&directory, &faults] {
            let mapped = anyhow::Context::context(b.mapping(), "title memory buffer unmapped")?;
            unsafe { mapped.as_ptr().cast::<u8>().write_bytes(0, b.size as usize) };
        }
        *slot = Some(Map {
            gpu: gpu.clone(),
            directory,
            faults,
            entries: BTreeMap::new(),
            refused: HashSet::new(),
            retired: Vec::new(),
            runs: Vec::new(),
            records_end: 0, core_epoch: 0,
        });
        eprintln!("oldwolf title memory | directory pages={PAGES} faults={FAULTS}");
    }
    let map = slot.as_mut().unwrap();
    let mapped = anyhow::Context::context(records.mapping(), "bindless records unmapped")?;
    unsafe {
        let end = mapped.as_ptr().cast::<u8>().add(records.size as usize);
        end.sub(DIRECTORY_FROM_END as usize).cast::<u64>().write_unaligned(map.directory.address.to_le());
        end.sub(FAULTS_FROM_END as usize).cast::<u64>().write_unaligned(map.faults.address.to_le());
        map.records_end = end as usize;
    }
    eprintln!(
        "oldwolf title memory | published records={} bytes directory={:#x} faults={:#x}",
        records.size, map.directory.address, map.faults.address
    );
    Ok(())
}

impl Map {
    fn words(buffer: &Buffer) -> *mut u32 {
        buffer.mapping().map_or(std::ptr::null_mut(), |p| p.as_ptr().cast())
    }

    fn set(&self, page: u32, address: u64) {
        let directory = Self::words(&self.directory);
        if directory.is_null() || page >= PAGES {
            return;
        }
        unsafe { directory.cast::<u64>().add(page as usize).write_volatile(address.to_le()) };
    }

    /// Pages the GPU noted since the last call; clears the notes.
    fn drain(&self) -> Vec<u32> {
        let faults = Self::words(&self.faults);
        if faults.is_null() {
            return Vec::new();
        }
        // OW-RTMEMORY counters past the notes, read and cleared each drain.
        for (at, stat) in [(OUTSIDE_DWORD, &STATS.outside), (FETCH_DWORD, &STATS.fetches)] {
            let n = unsafe { faults.add(at as usize).read_volatile() };
            if n != 0 {
                unsafe { faults.add(at as usize).write_volatile(0) };
                stat.fetch_add(u64::from(n), Relaxed);
            }
        }
        if unsafe { faults.read_volatile() } == 0 {
            return Vec::new();
        }
        unsafe { faults.write_volatile(0) };
        STATS.flags.fetch_add(1, Relaxed);
        let mut pages = Vec::new();
        for i in 1..FAULTS as usize {
            let page = unsafe { faults.add(i).read_volatile() };
            if page != 0 {
                unsafe { faults.add(i).write_volatile(0) };
                pages.push(page);
            }
        }
        if pages.is_empty() {
            STATS.flag_only.fetch_add(1, Relaxed);
        }
        pages
    }

    /// Whether the last published records tail still holds the two
    /// addresses (something may have rewritten the guard page).
    fn tail_ok(&self) -> bool {
        if self.records_end == 0 {
            return false;
        }
        let end = self.records_end as *const u8;
        let (d, f) = unsafe {
            (
                u64::from_le(end.sub(DIRECTORY_FROM_END as usize).cast::<u64>().read_unaligned()),
                u64::from_le(end.sub(FAULTS_FROM_END as usize).cast::<u64>().read_unaligned()),
            )
        };
        d == self.directory.address && f == self.faults.address && d != 0 && f != 0
    }

    fn insert(&mut self, page: u32, buffer: &Arc<Buffer>, offset: u64, backing: Backing) {
        if self.entries.contains_key(&page) {
            return;
        }
        self.set(page, buffer.address + offset);
        self.entries.insert(page, Entry { buffer: buffer.clone(), offset, backing });
        STATS.mapped.fetch_add(1, Relaxed);
    }

    /// Each entry is followed in its buffer by the next page's bytes where
    /// the title has them: one lookup serves an access that starts in the
    /// page and runs past its end (a 128-byte box node at the page's last
    /// 64 bytes, a multi-dword load), so the shader needs no second lookup.
    fn map(&mut self, page: u32) -> bool {
        let address = u64::from(page) * PAGE;
        if address < PAGE {
            return false;
        }
        for bytes in [PAGE + TAIL, PAGE] {
            if let Some((buffer, offset)) = crate::guest::core_memory::resolve(&self.gpu, address, bytes) {
                self.insert(page, &buffer, offset, Backing::Core);
                return true;
            }
            if let Some((buffer, offset)) = crate::guest::arena_backing(&self.gpu, address, bytes) {
                self.insert(page, &buffer, offset, Backing::Arena);
                return true;
            }
        }
        let wide = address / WIDE * WIDE;
        // (start, bytes, pages that get entries)
        let tries = [(wide, WIDE + PAGE, WIDE / PAGE), (address, 2 * PAGE, 1), (address, PAGE, 1)];
        for (start, bytes, count) in tries {
            if start < PAGE {
                continue;
            }
            if let Ok((buffer, offset)) = crate::copy_backing::resolve(&self.gpu, start, bytes) {
                let first = start / PAGE;
                for k in 0..count {
                    let p = (first + k) as u32;
                    self.insert(p, &buffer, offset + k * PAGE, Backing::Copy);
                }
                return true;
            }
        }
        false
    }

    /// Clear the entries of copies that went stale (one check per run);
    /// keep their buffers a while. True when something was cleared.
    fn sweep(&mut self) -> bool {
        let now = Instant::now();
        self.retired.retain(|(at, _)| now.duration_since(*at) < RETIRE);
        let epoch = crate::guest::core_memory::epoch();
        let recheck = epoch != self.core_epoch;
        self.core_epoch = epoch;
        let gpu = self.gpu.clone();
        let moved = |run: &Run| {
            recheck && run.core && (0..run.pages).any(|k| {
                let at = u64::from(run.first + k) * PAGE;
                crate::guest::core_memory::resolve(&gpu, at, PAGE).is_none_or(|(buffer, offset)| {
                    !Arc::ptr_eq(&buffer, &run.buffer) || offset != run.offset + u64::from(k) * PAGE
                })
            })
        };
        let dead: Vec<(u32, u32)> = self
            .runs
            .iter()
            .filter(|run| (!run.arena && run.buffer.is_dead()) || moved(run))
            .map(|run| (run.first, run.pages))
            .collect();
        for &(first, pages) in &dead {
            for page in first..first + pages {
                self.set(page, 0);
                if let Some(entry) = self.entries.remove(&page) {
                    self.retired.push((now, entry.buffer));
                }
                STATS.cleared.fetch_add(1, Relaxed);
            }
        }
        !dead.is_empty()
    }

    fn rebuild_runs(&mut self) {
        self.runs.clear();
        for (&page, entry) in &self.entries {
            let arena = matches!(entry.backing, Backing::Arena);
            let core = matches!(entry.backing, Backing::Core);
            let key = if arena { u64::from(page) * PAGE } else { entry.buffer.copy_id };
            if let Some(last) = self.runs.last_mut()
                && last.arena == arena
                && last.core == core
                && last.first + last.pages == page
                && Arc::ptr_eq(&last.buffer, &entry.buffer)
                && last.offset + last.bytes == entry.offset
            {
                last.bytes += PAGE;
                last.pages += 1;
                continue;
            }
            let offset = entry.offset;
            self.runs.push(Run { buffer: entry.buffer.clone(), key, offset, bytes: PAGE, arena, core, first: page, pages: 1 });
        }
        // A run's last page is read a little past its end (`map`).
        for run in &mut self.runs {
            run.bytes += run.buffer.size.saturating_sub(run.offset + run.bytes).min(TAIL);
        }
    }
}

/// Called when a listed program's dispatch is recorded: map the pages the
/// GPU noted, for this and later submissions. One dword read when nothing
/// faulted.
pub(crate) fn prepare() {
    let start = Instant::now();
    let mut slot = MAP.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = slot.as_mut() else { return };
    if !map.tail_ok() {
        STATS.tail_bad.fetch_add(1, Relaxed);
    }
    let pages = map.drain();
    let before = STATS.mapped.load(Relaxed);
    if !pages.is_empty() {
        STATS.faults.fetch_add(pages.len() as u64, Relaxed);
        for page in pages {
            if map.entries.contains_key(&page) || map.refused.contains(&page) {
                continue;
            }
            if !map.map(page) {
                map.refused.insert(page);
                STATS.refused.fetch_add(1, Relaxed);
            }
        }
    }
    if STATS.mapped.load(Relaxed) != before {
        map.rebuild_runs();
    }
    if map.sweep() {
        map.rebuild_runs();
    }
    drop(slot);
    let calls = STATS.prepare_calls.fetch_add(1, Relaxed) + 1;
    STATS.prepare_ns.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
    if calls.is_power_of_two() || calls % 4096 == 0 {
        eprintln!("oldwolf title memory | {}", summary());
    }
}

/// Mark every mapped page as used by this dispatch, so copies are current
/// before it runs. `write` only with `OLDWOLF_TITLE_MEMORY_WRITES=1`.
pub(crate) fn track(batch: &mut crate::copy_backing::Batch, write: bool) {
    static WRITES: OnceLock<bool> = OnceLock::new();
    let write = write && *WRITES.get_or_init(|| std::env::var_os("OLDWOLF_TITLE_MEMORY_WRITES").is_some_and(|v| v == "1"));
    let start = Instant::now();
    let slot = MAP.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = slot.as_ref() else { return };
    for run in &map.runs {
        if run.core {
            // The title's own pages: nothing to keep current.
            continue;
        }
        if run.arena {
            batch.use_arena(run.key, run.bytes, write);
        } else {
            batch.use_buffer(run.key, run.offset, run.bytes, write);
        }
    }
    STATS.track_calls.fetch_add(1, Relaxed);
    STATS.track_ns.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
}

/// OW-RTMEMORY test: whether `prepare` gave this page an entry.
#[cfg(test)]
pub(crate) fn test_mapped(page: u32) -> bool {
    MAP.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|m| m.entries.contains_key(&page))
}

pub(crate) fn summary() -> String {
    let n = |a: &AtomicU64| a.load(Relaxed);
    let avg = |ns: u64, calls: u64| if calls == 0 { 0 } else { ns / calls };
    format!(
        "faults={} mapped={} refused={} cleared={} flags={} flag_only(page0)={} tail_bad={} outside={} fetches={} prepare={}x avg={}ns track={}x avg={}ns",
        n(&STATS.faults), n(&STATS.mapped), n(&STATS.refused), n(&STATS.cleared),
        n(&STATS.flags), n(&STATS.flag_only), n(&STATS.tail_bad), n(&STATS.outside), n(&STATS.fetches),
        n(&STATS.prepare_calls), avg(n(&STATS.prepare_ns), n(&STATS.prepare_calls)),
        n(&STATS.track_calls), avg(n(&STATS.track_ns), n(&STATS.track_calls)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quantiles(mut ns: Vec<u64>) -> (u64, u64, u64) {
        ns.sort_unstable();
        let at = |q: f64| ns[((ns.len() - 1) as f64 * q) as usize];
        (at(0.5), at(0.99), *ns.last().unwrap())
    }

    /// 256 arena pages (one run) and 16 copies of 16 pages (16 runs), as a
    /// scene's BVH might use; copy ids as given.
    fn scene(gpu: &Arc<Gpu>, copy_id: u64) -> Map {
        let directory = Buffer::new(gpu, u64::from(PAGES) * 8, Placement::Mapped).unwrap();
        let faults = Buffer::new(gpu, u64::from(FAULTS + 2) * 4, Placement::Mapped).unwrap();
        for b in [&directory, &faults] {
            unsafe { b.mapping().unwrap().as_ptr().cast::<u8>().write_bytes(0, b.size as usize) };
        }
        let mut map = Map {
            gpu: gpu.clone(),
            directory,
            faults,
            entries: BTreeMap::new(),
            refused: HashSet::new(),
            retired: Vec::new(),
            runs: Vec::new(),
            records_end: 0, core_epoch: 0,
        };
        let arena = Arc::new(Buffer::new(gpu, 256 * PAGE + TAIL, Placement::Local).unwrap());
        for p in 0..256u32 {
            map.insert(0x1000 + p, &arena, u64::from(p) * PAGE, Backing::Arena);
        }
        for c in 0..16u32 {
            let mut copy = Buffer::new(gpu, 16 * PAGE + TAIL, Placement::Local).unwrap();
            copy.copy_id = if copy_id == 0 { 0 } else { copy_id + u64::from(c) };
            let copy = Arc::new(copy);
            for p in 0..16u32 {
                map.insert(0x8000 + 64 * c + p, &copy, u64::from(p) * PAGE, Backing::Copy);
            }
        }
        map.rebuild_runs();
        assert_eq!(map.runs.len(), 17);
        map
    }

    /// Host cost per listed dispatch on the RX 580: `prepare` with no fault
    /// (one dword), `prepare` after 32 noted pages that are mapped already
    /// (the 16 KiB scan), and `track` over 17 runs into a fresh batch.
    #[test]
    fn bench_title_memory_host_cost() {
        let gpu = Gpu::open().expect("open RX 580");
        let rounds = 20_000;

        *MAP.lock().unwrap() = Some(scene(&gpu, 0));
        let mut quiet = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let t = Instant::now();
            prepare();
            quiet.push(t.elapsed().as_nanos() as u64);
        }
        let mut noted = Vec::with_capacity(rounds / 10);
        for _ in 0..rounds / 10 {
            {
                let slot = MAP.lock().unwrap();
                let words = Map::words(&slot.as_ref().unwrap().faults);
                for k in 0..32u32 {
                    let page = 0x1000 + k;
                    unsafe {
                        words.add((page % (FAULTS - 1) + 1) as usize).write_volatile(page);
                        words.write_volatile(1);
                    }
                }
            }
            let t = Instant::now();
            prepare();
            noted.push(t.elapsed().as_nanos() as u64);
        }
        assert_eq!(MAP.lock().unwrap().as_ref().unwrap().entries.len(), 512, "nothing cleared or added");

        *MAP.lock().unwrap() = Some(scene(&gpu, 0x7_0000_0000));
        let mut tracked = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let mut batch = crate::copy_backing::Batch::default();
            let t = Instant::now();
            track(&mut batch, false);
            tracked.push(t.elapsed().as_nanos() as u64);
            assert!(!batch.is_empty());
        }
        *MAP.lock().unwrap() = None;
        for (what, ns) in [("prepare quiet", quiet), ("prepare 32 noted", noted), ("track 17 runs", tracked)] {
            let (p50, p99, max) = quantiles(ns);
            eprintln!("title memory host cost | {what}: p50={p50}ns p99={p99}ns max={max}ns");
        }
    }

    #[test]
    fn variant_names() {
        assert_eq!(variant_name("0123.owc"), "0123.tmem.owc");
        assert_eq!(variant_name("0123.loop-8192.owc"), "0123.loop-8192.tmem.owc");
        assert!(is_variant(Some(std::path::Path::new(r"C:\c\0123.wfg.tmem.owc"))));
        assert!(!is_variant(Some(std::path::Path::new(r"C:\c\0123.owc"))));
        assert!(!is_variant(None));
    }
}
