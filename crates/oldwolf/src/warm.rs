//! Offline preparation from the local game folder (`shaders.rpf` SGD5 records,
//! the `PS\0\x09` precompiled Scarlett compute PSO table at the tail of
//! `shaders.rpf`, and embedded DXBC containers in sibling title binaries).
//! Driver calls run in a child so the existing exception journal can quarantine
//! a fault before retry.
use crate::{direct::{bindless::Prepared, pipeline}, programs};
use anyhow::{Context, Result, anyhow, ensure};
use std::{collections::HashSet, fs, path::Path, process::Command,
    sync::{Mutex, atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed}}, thread, time::Duration};

/// The programs that no run has used but whose states the game makes while its
/// first loading screen stands: all of `shaders.rpf`'s compute table and most of
/// its vertex, mesh and pixel programs, one 16 digit prefix a line. The game
/// makes its states one after the other, so a program that is not on the disk
/// by then is translated on a single thread with everything waiting for it.
/// Taken from a first start with an empty folder, package 231.
const FIRST_LOAD: &str = include_str!("first_load.txt");

fn first_load() -> HashSet<u64> {
    FIRST_LOAD.lines().map(|line| u64::from_str_radix(line, 16).expect("first_load.txt")).collect()
}

/// The programs of the pipelines that are built next (`world.z`), by hash. None
/// without late programs: then the first load needs all it asks for.
fn drawn_programs() -> Option<HashSet<[u8; 32]>> {
    if !crate::direct::graphics::native::late::enabled() {
        return None;
    }
    match crate::direct::graphics::precompile::read_embedded_world() {
        Ok(recipes) => Some(recipes.iter().flat_map(|r| [Some(r.vs_hash), r.ps_hash]).flatten().collect()),
        Err(error) => {
            eprintln!("oldwolf precompile | every program of the first load is translated: {error:#}");
            None
        }
    }
}

/// Whether a program is translated before the first start: `asked`, the title asks
/// for it on its first load. With late programs a graphics program only if a
/// pipeline of ours has it; the title makes states of the others and waits for
/// nothing, so they are translated at their first draw.
fn before_the_first_start(asked: bool, container: &[u8], hash: &[u8; 32], drawn: Option<&HashSet<[u8; 32]>>) -> bool {
    drawn.map_or(asked, |drawn| drawn.contains(hash) || asked && !draws(container))
}

/// Whether a container holds a vertex, mesh, geometry or pixel program. Not of one
/// that cannot be told.
fn draws(container: &[u8]) -> bool {
    use victory_shader::{Container, FourCC};
    let Ok(container) = Container::parse(container) else { return false };
    let version = container.part(FourCC::DXIL).and_then(|part| part.data.first_chunk::<4>());
    version.is_some_and(|v| matches!(u32::from_le_bytes(*v) >> 16, 0 | 1 | 2 | 13 | 14))
}

static DISK_FULL: AtomicBool = AtomicBool::new(false);
static DISK_FULL_LOGGED: AtomicBool = AtomicBool::new(false);

/// Windows disk-full error codes: 112 (`ERROR_DISK_FULL`) and 39 (`ERROR_HANDLE_DISK_FULL`).
pub(crate) fn is_disk_full_io(err: &std::io::Error) -> bool {
    matches!(err.raw_os_error(), Some(112) | Some(39))
        || err.kind() == std::io::ErrorKind::StorageFull
}

pub(crate) fn is_disk_full_anyhow(err: &anyhow::Error) -> bool {
    for cause in err.chain() {
        if let Some(io_err) = cause.downcast_ref::<std::io::Error>()
            && is_disk_full_io(io_err)
        {
            return true;
        }
    }
    let msg = format!("{err:#}");
    msg.contains("os error 112")
        || msg.contains("os error 39)")
        || msg.contains("oldwolf precompile stopped | the disk is full")
}

pub(crate) fn is_disk_full_text(msg: &str) -> bool {
    msg.contains("os error 112")
        || msg.contains("os error 39)")
        || msg.contains("oldwolf precompile stopped | the disk is full")
}

pub(crate) fn note_io_error(err: &std::io::Error) {
    if is_disk_full_io(err) {
        DISK_FULL.store(true, Relaxed);
    }
}

pub(crate) fn disk_full_hit() -> bool {
    DISK_FULL.load(Relaxed)
}

fn reset_disk_full() {
    DISK_FULL.store(false, Relaxed);
    DISK_FULL_LOGGED.store(false, Relaxed);
}

pub(crate) fn disk_full_stop() -> anyhow::Error {
    DISK_FULL.store(true, Relaxed);
    if !DISK_FULL_LOGGED.swap(true, Relaxed) {
        eprintln!("oldwolf precompile stopped | the disk is full");
    }
    anyhow!("oldwolf precompile stopped | the disk is full")
}

pub(crate) fn map_disk_full_err(err: anyhow::Error) -> anyhow::Error {
    if is_disk_full_anyhow(&err) {
        disk_full_stop()
    } else {
        err
    }
}

pub(crate) fn map_disk_full_io(err: std::io::Error) -> anyhow::Error {
    if is_disk_full_io(&err) {
        disk_full_stop()
    } else {
        err.into()
    }
}

#[derive(Debug, PartialEq, Eq)]
enum VersionCheck {
    Complete,
    Warn { missing: usize, total: usize, first: Vec<String> },
    WrongVersion { missing: usize, total: usize, first: Vec<String> },
}

fn evaluate_missing_programs<'a>(
    expected_used: impl IntoIterator<Item = u64>,
    present_prefixes: &HashSet<u64>,
) -> VersionCheck {
    let mut total = 0usize;
    let mut missing_keys = Vec::new();
    for key in expected_used {
        total += 1;
        if !present_prefixes.contains(&key) {
            missing_keys.push(key);
        }
    }
    if missing_keys.is_empty() {
        return VersionCheck::Complete;
    }
    missing_keys.sort_unstable();
    let missing = missing_keys.len();
    let first: Vec<String> = missing_keys.iter().take(8).map(|k| format!("{k:016x}")).collect();
    // Strictly more than 10% of used programs missing -> different game version.
    if missing.saturating_mul(10) > total {
        VersionCheck::WrongVersion { missing, total, first }
    } else {
        VersionCheck::Warn { missing, total, first }
    }
}

#[derive(Default)]
pub struct Progress {
    built: AtomicUsize,
    cached: AtomicUsize,
    failed: AtomicUsize,
}

impl Progress {
    pub fn finish(&self, outcome: Option<bool>) {
        match outcome {
            Some(true) => &self.cached,
            Some(false) => &self.built,
            None => &self.failed,
        }.fetch_add(1, Relaxed);
    }
    pub fn report(&self, stage: &str, total: usize) {
        let (built, cached, fail) = (self.built.load(Relaxed), self.cached.load(Relaxed), self.failed.load(Relaxed));
        println!("oldwolf precompile stage={stage} done={}/{total} built={built} cached={cached} fail={fail}",built+cached+fail);
    }
    pub fn track<T>(&self, stage: &str, total: usize, run: impl FnOnce() -> T) -> T {
        thread::scope(|s| {
            let (tx, rx) = std::sync::mpsc::channel::<()>();
            s.spawn(move || while let Err(std::sync::mpsc::RecvTimeoutError::Timeout) = rx.recv_timeout(Duration::from_secs(1)) {
                self.report(stage, total);
            });
            let value = run();
            drop(tx);
            self.report(stage,total);
            value
        })
    }
}

pub fn limit() -> usize {
    std::env::var("OLDWOLF_PRECOMPILE_SAMPLE").ok().and_then(|s| s.parse().ok()).unwrap_or(usize::MAX)
}

fn driver(dir: &Path, list: &Path, used: bool) -> Result<()> {
    let journal = dir.join("pipeline-crashes");
    loop {
        let status = Command::new(std::env::current_exe()?)
            .args(["precompile", if used { "--warm-used" } else { "--warm-rest" }])
            .arg(list).env("OLDWOLF_PIPELINE_JOURNAL_DIR", &journal)
            .status().context("start isolated driver worker")?;
        if status.success() { return Ok(()); }
        // A normal exit, cancellation or unrelated failure must never be
        // mistaken for a bad program. Retry only a new, validated driver fault.
        ensure!(crate::pipeline_journal::has_new_fault(&journal), "driver worker exited {status}");
        eprintln!("oldwolf precompile | restarting after driver fault");
    }
}

fn u32_le(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

/// Decompress one zlib stream (RFC 1950) from `src`, returning `(bytes_consumed, output)`.
fn inflate_zlib_chunk(src: &[u8], max_out: usize) -> Option<(usize, Vec<u8>)> {
    let mut state = zlib_rs::Inflate::new(true, 15);
    let mut out = vec![0u8; max_out.min(65536)];
    let (mut in_pos, mut out_pos) = (0usize, 0usize);
    loop {
        if out_pos == out.len() {
            if out.len() >= max_out { return None; }
            out.resize((out.len() * 2).min(max_out), 0);
        }
        let status = state.decompress(&src[in_pos..], &mut out[out_pos..], zlib_rs::InflateFlush::NoFlush).ok()?;
        let next_in = state.total_in() as usize;
        let next_out = state.total_out() as usize;
        match status {
            zlib_rs::Status::StreamEnd => {
                out.truncate(next_out);
                return Some((next_in, out));
            }
            zlib_rs::Status::Ok if next_in != in_pos || next_out != out_pos => {
                in_pos = next_in;
                out_pos = next_out;
            }
            _ => return None,
        }
    }
}

/// Synthesize the exact DXBC/FSPX compute container that `direct::pipeline::native::compute`
/// builds for slot-67 binary compute shaders.
fn fspx_compute_container(packet: &[u8], code: &[u8], metadata: &[u8]) -> Option<Vec<u8>> {
    if packet.len() < 0x1c || metadata.len() < 0x18 || code.is_empty()
        || !code.len().is_multiple_of(4) || u32_le(metadata, 8)? as usize != code.len() / 4
    {
        return None;
    }
    let records = [(0u32, packet), (6, code), (7, metadata)];
    let header = 16 + 16 * records.len();
    let size = header + packet.len() + code.len() + metadata.len();
    let mut out = Vec::with_capacity(44 + size);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0; 16]);
    for v in [1u32, (44 + size) as u32, 1, 36] { out.extend_from_slice(&v.to_le_bytes()); }
    out.extend_from_slice(b"DXIL");
    out.extend_from_slice(&(size as u32).to_le_bytes());
    out.extend_from_slice(b"FSPX");
    for v in [1u32, records.len() as u32, size as u32] { out.extend_from_slice(&v.to_le_bytes()); }
    let mut offset = header;
    for (kind, bytes) in records {
        for v in [kind, offset as u32, bytes.len() as u32, 0] { out.extend_from_slice(&v.to_le_bytes()); }
        offset += bytes.len();
    }
    for (_, bytes) in records { out.extend_from_slice(bytes); }
    Some(out)
}

/// Extract the precompiled Scarlett compute PSOs from the `PS\0\x09` chunked
/// zlib stream stored after the SGD5 records in `shaders.rpf`.
fn extract_ps09_compute(rpf: &[u8], start_search: usize, mut push: impl FnMut(Vec<u8>)) -> usize {
    let mut pos = (start_search + 15) & !15;
    let mut first = None;
    while pos + 16 <= rpf.len() {
        if rpf[pos] == 0x78 && matches!(rpf[pos + 1], 0xda | 0x9c | 0x01)
            && let Some((consumed, chunk)) = inflate_zlib_chunk(&rpf[pos..rpf.len().min(pos + 131072)], 65536)
            && chunk.starts_with(b"PS\x00\x09") && chunk.len() >= 0x80
        {
            first = Some((pos, consumed, chunk));
            break;
        }
        pos += 16;
    }
    let Some((start_pos, first_consumed, first_chunk)) = first else { return 0 };
    let (Some(gfx_cnt), Some(cs_cnt), Some(data_cnt), Some(code_cnt), Some(data_sz), Some(code_sz)) = (
        u32_le(&first_chunk, 0x50).map(|v| v as usize),
        u32_le(&first_chunk, 0x54).map(|v| v as usize),
        u32_le(&first_chunk, 0x58).map(|v| v as usize),
        u32_le(&first_chunk, 0x5c).map(|v| v as usize),
        u32_le(&first_chunk, 0x60).map(|v| v as usize),
        u32_le(&first_chunk, 0x64).map(|v| v as usize),
    ) else { return 0 };
    let cs_off = 0x80 + gfx_cnt.saturating_mul(112);
    let data_tbl = cs_off + cs_cnt.saturating_mul(24);
    let code_tbl = data_tbl + data_cnt.saturating_mul(8);
    let data_base = code_tbl + code_cnt.saturating_mul(8);
    let code_base = data_base + data_sz;
    let total_expected = code_base + code_sz;
    if total_expected > 1 << 30 || cs_cnt == 0 { return 0; }
    let mut buf = Vec::with_capacity(total_expected);
    buf.extend_from_slice(&first_chunk);
    let mut at = (start_pos + first_consumed + 15) & !15;
    while buf.len() < total_expected && at + 2 <= rpf.len() {
        if rpf[at] != 0x78 || !matches!(rpf[at + 1], 0xda | 0x9c | 0x01) { break; }
        let Some((consumed, chunk)) = inflate_zlib_chunk(&rpf[at..rpf.len().min(at + 131072)], 65536) else { break };
        buf.extend_from_slice(&chunk);
        at = (at + consumed + 15) & !15;
    }
    if buf.len() < total_expected { return 0; }
    let span = |tbl: usize, base: usize, limit: usize, idx: usize| -> Option<&[u8]> {
        let off = u32_le(&buf, tbl + idx * 8)? as usize;
        let len = u32_le(&buf, tbl + idx * 8 + 4)? as usize;
        if off.checked_add(len)? > limit { return None; }
        buf.get(base + off..base + off + len)
    };
    let mut added = 0;
    for i in 0..cs_cnt {
        let rec = cs_off + i * 24;
        let (Some(pkt_i), Some(code_i), Some(meta_i)) = (
            u32_le(&buf, rec + 8).map(|v| v as usize),
            u32_le(&buf, rec + 16).map(|v| v as usize),
            u32_le(&buf, rec + 20).map(|v| v as usize),
        ) else { continue };
        if pkt_i >= data_cnt || meta_i >= data_cnt || code_i >= code_cnt { continue; }
        let (Some(pkt), Some(meta), Some(code)) = (
            span(data_tbl, data_base, data_sz, pkt_i),
            span(data_tbl, data_base, data_sz, meta_i),
            span(code_tbl, code_base, code_sz, code_i),
        ) else { continue };
        if let Some(container) = fspx_compute_container(pkt, code, meta) {
            push(container);
            added += 1;
        }
    }
    added
}

/// Extract embedded standalone DXBC containers from a title binary (e.g.
/// `XboxBvhBuilder.dll`, `game_scarlett_master.exe`, `amd_fidelityfx_upscaler_xbox.dll`).
fn extract_embedded_dxbc(data: &[u8], mut push: impl FnMut(Vec<u8>)) -> usize {
    let mut added = 0;
    let mut pos = 0;
    while pos + 32 <= data.len() {
        let Some(rel) = data[pos..].windows(4).position(|w| w == b"DXBC") else { break };
        let at = pos + rel;
        pos = at + 4;
        let (Some(ver), Some(total), Some(count)) = (
            u32_le(data, at + 20), u32_le(data, at + 24), u32_le(data, at + 28)
        ) else { continue };
        let (total, count) = (total as usize, count as usize);
        let header_end = 32 + count * 4;
        if ver != 1 || count == 0 || count > 64 || total < header_end || at + total > data.len() { continue; }
        let blob = &data[at..at + total];
        let valid = (0..count).all(|i| {
            u32_le(blob, 32 + i * 4).is_some_and(|off| {
                let off = off as usize;
                off >= header_end && off + 8 <= total
                    && u32_le(blob, off + 4).is_some_and(|sz| off + 8 + sz as usize <= total)
            })
        });
        if valid {
            push(blob.to_vec());
            added += 1;
            pos = at + total;
        }
    }
    added
}

/// Whether the game leaves out every dispatch of this program, by the same
/// rule as [`pipeline`]'s dispatch: on the skip list for good, and not one that
/// the fill light needs. If the list changes, the first dispatch builds it.
fn never_dispatched(container: &[u8], key: &str) -> bool {
    crate::direct::skip::always(&key[..16]) && crate::direct::ambient::role_for(container, &key[..16]).is_none()
}

pub fn run(input: &Path, only: bool) -> Result<()> {
    reset_disk_full();
    let archive = if input.is_dir() { input.join("shaders.rpf") } else { input.to_owned() };
    let game_dir = if input.is_dir() { Some(input) } else { archive.parent() };
    let dir = pipeline::shader_cache_directory()?.join("native");
    fs::create_dir_all(&dir).map_err(map_disk_full_io)?;
    let lock = fs::OpenOptions::new().read(true).write(true).create(true).truncate(false)
        .open(dir.join("archive-precompile.lock")).map_err(map_disk_full_io)?;
    lock.try_lock().context("archive precompile is already active")?;
    let workers = std::env::var("OLDWOLF_PRECOMPILE_JOBS").ok().and_then(|s| s.parse::<usize>().ok())
        .unwrap_or_else(|| thread::available_parallelism().map_or(4, usize::from)).clamp(1,64);
    let mut seen = HashSet::new();
    let asked_first = first_load();
    let drawn = drawn_programs();
    let mut late = 0usize;
    let mut hot = Vec::new();
    let mut first = Vec::new();
    let mut rest = Vec::new();
    let mut add = |bytes: Vec<u8>| {
        let hash = blake3::hash(&bytes);
        if !seen.insert(hash) { return; }
        let weight = programs::get(&hash.to_hex()).words;
        if weight > 0 { hot.push((weight, hash, bytes)); }
        else {
            let asked = asked_first.contains(&u64::from_be_bytes(hash.as_bytes()[..8].try_into().unwrap()));
            if before_the_first_start(asked, &bytes, hash.as_bytes(), drawn.as_ref()) {
                first.push((bytes.len() as u32, hash, bytes));
            } else {
                late += usize::from(asked);
                if !only { rest.push((bytes.len() as u32, hash, bytes)); }
            }
        }
    };
    let data = fs::read(&archive).with_context(|| format!("read {}", archive.display()))?;
    let mut last_sgd5_end = 0usize;
    let mut n_sgd5 = 0usize;
    for record in victory_game::sgd5::records(&data) {
        if let Some(n) = u32_le(&data, record.offset - 4) {
            last_sgd5_end = last_sgd5_end.max(record.offset + n as usize);
        }
        let Some(bytes) = record.unpack() else { continue };
        add(bytes);
        n_sgd5 += 1;
    }
    let n_ps09 = extract_ps09_compute(&data, last_sgd5_end, &mut add);
    drop(data);
    let mut n_bins = 0usize;
    if let Some(root) = game_dir {
        for name in ["XboxBvhBuilder.dll", "game_scarlett_master.exe", "amd_fidelityfx_upscaler_xbox.dll"] {
            let path = root.join(name);
            if let Ok(bytes) = fs::read(&path) {
                n_bins += extract_embedded_dxbc(&bytes, &mut add);
            }
        }
    }
    ensure!(!seen.is_empty(), "no shader records in {}", archive.display());
    let present: HashSet<_> = seen.iter().map(|h| u64::from_be_bytes(h.as_bytes()[..8].try_into().unwrap())).collect();
    let version = evaluate_missing_programs(
        programs::table().iter().filter(|(_, p)| p.words > 0).map(|(&k, _)| k),
        &present,
    );
    let (missing, missing_warning) = match &version {
        VersionCheck::Complete => (0, None),
        VersionCheck::Warn { missing, total, first } => {
            let sample = first.join(", ");
            println!("oldwolf precompile unavailable | count={missing}/{total} first=[{sample}]");
            (*missing, Some(format!("oldwolf precompile warning | {missing} of {total} used programs were missing (first: {sample})")))
        }
        VersionCheck::WrongVersion { missing, total, first } => {
            let sample = first.join(", ");
            println!("oldwolf precompile unavailable | count={missing}/{total} first=[{sample}]");
            let msg = format!("oldwolf precompile stopped | these game files are another version ({missing} of {total} programs missing)");
            eprintln!("{msg}");
            return Err(anyhow!(msg));
        }
    };
    println!("oldwolf precompile archive programs={} (sgd5={n_sgd5} ps09={n_ps09} bins={n_bins}) used={} first-load={} at-their-first-draw={late} unavailable={missing}",seen.len(),hot.len(),first.len());
    let write_error: Mutex<Option<String>> = Mutex::new(None);
    /// So many files that could not be written stop the first start.
    const FAILED_WRITES: usize = 16;
    let failed_writes = AtomicUsize::new(0);
    // The launcher knows the names: "translate" and "used" are both its "Shader
    // translation". The programs of the first load go first, so that their
    // containers are gone from memory before the largest programs begin.
    for (stage,mut jobs) in [("translate",first),("used",hot),("rest",rest)] {
        let used = stage == "used";
        let first_load = stage == "translate";
        let clock = std::time::Instant::now();
        jobs.sort_unstable_by_key(|(weight,hash,_)| (std::cmp::Reverse(*weight), *hash.as_bytes()));
        let next = AtomicUsize::new(0);
        let stop_workers = AtomicBool::new(false);
        let compute = Mutex::new(Vec::new());
        let progress = Progress::default();
        let left_out = AtomicUsize::new(0);
        let refused = AtomicUsize::new(0);
        progress.track(stage, jobs.len(), || thread::scope(|s| {
            for _ in 0..workers {
                s.spawn(|| while !stop_workers.load(Relaxed) && !disk_full_hit() {
                    let Some((_,hash,bytes)) = jobs.get(next.fetch_add(1,Relaxed)) else { break };
                    let key = hash.to_hex();
                    let one = || -> Result<bool, String> {
                        let path = dir.join(programs::Program::filename(&key));
                        let (made,hit) = match Prepared::load_cached_file(&path) {
                            Some(cached) => (cached,true),
                            None => (Prepared::load_unthrottled(&dir,bytes),false),
                        };
                        // A program that we cannot translate is ready too once its
                        // file says so: the game reads that instead of trying again.
                        if first_load && made.is_err() && path.is_file() {
                            refused.fetch_add(1, Relaxed);
                            return Ok(hit);
                        }
                        let p = made?;
                        if p.cached_path().is_some_and(|at| at != path) {
                            return Err("it was refused, the other form is there".to_owned());
                        }
                        if p.cached_path().is_none() {
                            return Err(if disk_full_hit() {
                                "oldwolf precompile stopped | the disk is full".to_owned()
                            } else {
                                "cache write failed".to_owned()
                            });
                        }
                        if p.stage == 2 {
                            if programs::get(&key).has("pack") {
                                crate::direct::pack64::load_or_build(&key, Some(&path), &p.load_words()?)?;
                            }
                            // Translated, as the game asks for it by name, but not built:
                            // it is never dispatched, and these are most of the work.
                            if first_load {
                                // No run dispatched it so far. One that does builds it then.
                            } else if never_dispatched(bytes, &key) {
                                left_out.fetch_add(1, Relaxed);
                            } else {
                                compute.lock().unwrap().push(path);
                            }
                        }
                        Ok(hit)
                    };
                    // The few ray programs in both forms, so that `OLDWOLF_RAY_LIGHT`
                    // finds them ready whenever it is set.
                    let result = std::panic::catch_unwind(|| {
                        let miss = programs::with_rays(false, one);
                        if miss.is_ok() && crate::ray_light::options(&key).is_some() {
                            let begin = std::time::Instant::now();
                            match programs::with_rays(true, one) {
                                Ok(hit) => eprintln!("oldwolf ray light | prepared {} cached={hit} ms={}", &key[..32], begin.elapsed().as_millis()),
                                Err(why) => eprintln!("oldwolf ray light | not prepared {} | {why}", &key[..32]),
                            }
                        }
                        miss
                    }).unwrap_or_else(|_| Err("translator panic".into()));
                    if let Err(e) = &result {
                        if disk_full_hit() || is_disk_full_text(e) {
                            DISK_FULL.store(true, Relaxed);
                            stop_workers.store(true, Relaxed);
                            progress.finish(None);
                            break;
                        }
                        if e == "cache write failed" {
                            // One file can fail because a virus scanner holds it: the
                            // game translates that one itself. Many mean a bad folder.
                            if failed_writes.fetch_add(1, Relaxed) + 1 >= FAILED_WRITES {
                                *write_error.lock().unwrap() = Some(format!("cache write failed for {}", &key[..32]));
                                stop_workers.store(true, Relaxed);
                                progress.finish(None);
                                break;
                            }
                        }
                        eprintln!("oldwolf precompile skipped | hash={} {e}",&key[..32]);
                    }
                    progress.finish(result.ok());
                });
            }
        }));
        drop(jobs);
        if disk_full_hit() {
            return Err(disk_full_stop());
        }
        if let Some(err) = write_error.lock().unwrap().take() {
            eprintln!("oldwolf precompile stopped | {err}");
            return Err(anyhow!("oldwolf precompile stopped | {err}"));
        }
        if first_load {
            println!("oldwolf precompile first load | not translatable, kept as such: {} | elapsed_s={:.1}",
                refused.load(Relaxed), clock.elapsed().as_secs_f64());
            continue;
        }
        if std::env::var_os("OLDWOLF_PRECOMPILE_TRANSLATE_ONLY").is_none_or(|v| v!="1") {
            let list = dir.join(format!("{stage}-compute.txt"));
            let mut paths = String::new();
            for path in compute.into_inner().unwrap() {
                paths.push_str(path.to_str().context("non-UTF8 shader path")?);
                paths.push('\n');
            }
            fs::write(&list, paths).map_err(map_disk_full_io)?;
            println!("oldwolf precompile | stage={stage} compute programs on the skip list, not built: {}", left_out.load(Relaxed));
            driver(&dir,&list,used)?;
        }
        if used {
            if let Some(warn) = &missing_warning {
                eprintln!("{warn}");
            }
            println!("oldwolf precompile stage=ready");
            if only { break; }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_load_names_each_program_once() {
        let all = first_load();
        assert_eq!(all.len(), FIRST_LOAD.lines().count());
        assert!(FIRST_LOAD.lines().all(|line| line.len() == 16));
    }

    /// A container with one part, its program's version in front.
    fn container(part: &[u8; 4], version: u32) -> Vec<u8> {
        let mut out = b"DXBC".to_vec();
        out.extend([0; 16]);
        for word in [1u32, 32 + 4 + 8 + 4, 1, 36] {
            out.extend(word.to_le_bytes());
        }
        out.extend(part);
        out.extend(4u32.to_le_bytes());
        out.extend(version.to_le_bytes());
        out
    }

    #[test]
    fn only_what_the_title_waits_for_comes_before_the_first_start() {
        let kind = |kind: u32| container(b"DXIL", kind << 16 | 0x66);
        assert!([0, 1, 2, 13, 14].into_iter().all(|k| draws(&kind(k))));
        assert!(!draws(&kind(5)) && !draws(&container(b"DXIL", u32::from_le_bytes(*b"FSPX"))));
        assert!(!draws(&container(b"HASH", 0)) && !draws(b"no container"));
        let (mine, other) = ([1; 32], [2; 32]);
        let drawn = HashSet::from([mine]);
        let first = |asked, k, hash| before_the_first_start(asked, &kind(k), hash, Some(&drawn));
        assert!(first(true, 5, &other), "the title waits for a compute program");
        assert!(first(true, 0, &mine) && first(false, 13, &mine), "a pipeline of the preparation has it");
        assert!(!first(true, 0, &other) && !first(false, 5, &other));
        assert!(before_the_first_start(true, &kind(0), &other, None), "without late programs all that is asked for");
        assert!(!before_the_first_start(false, &kind(0), &other, None));
    }

    /// Every pipeline that the preparation builds finds its programs translated.
    #[test]
    fn the_programs_of_the_recipes_are_known() {
        let recipes = crate::direct::graphics::precompile::read_embedded_world().unwrap();
        let drawn: HashSet<_> = recipes.iter().flat_map(|r| [Some(r.vs_hash), r.ps_hash]).flatten().collect();
        assert!(recipes.len() > 1000 && drawn.len() > 1000);
        assert!(drawn.iter().all(|hash| before_the_first_start(false, b"", hash, Some(&drawn))));
    }

    #[test]
    fn missing_programs_threshold_allows_under_10_percent_and_blocks_half() {
        let expected: Vec<u64> = (1..=100u64).collect();

        // (a) 1 of 100 missing (1% <= 10%) -> continues with warning + lists missing key.
        let mut almost_all: HashSet<u64> = expected.iter().copied().collect();
        almost_all.remove(&42);
        match evaluate_missing_programs(expected.iter().copied(), &almost_all) {
            VersionCheck::Warn { missing, total, first } => {
                assert_eq!((missing, total), (1, 100));
                assert_eq!(first, vec![format!("{:016x}", 42u64)]);
            }
            other => panic!("expected Warn for 1% missing, got {other:?}"),
        }

        // Exact 10% (10 of 100) still warns and continues; 11% blocks.
        let ten_missing: HashSet<u64> = (11..=100u64).collect();
        assert!(matches!(
            evaluate_missing_programs(expected.iter().copied(), &ten_missing),
            VersionCheck::Warn { missing: 10, total: 100, .. }
        ));

        // (b) Half missing (50 of 100 = 50% > 10%) -> WrongVersion with first 8 keys.
        let half: HashSet<u64> = (51..=100u64).collect();
        match evaluate_missing_programs(expected.iter().copied(), &half) {
            VersionCheck::WrongVersion { missing, total, first } => {
                assert_eq!((missing, total), (50, 100));
                assert_eq!(first.len(), 8);
                assert_eq!(first[0], format!("{:016x}", 1u64));
                assert_eq!(first[7], format!("{:016x}", 8u64));
            }
            other => panic!("expected WrongVersion for 50% missing, got {other:?}"),
        }
    }

    #[test]
    fn disk_full_io_codes_112_and_39_trigger_clean_stop() {
        reset_disk_full();
        let e112 = std::io::Error::from_raw_os_error(112);
        let e39 = std::io::Error::from_raw_os_error(39);
        let e5 = std::io::Error::from_raw_os_error(5);
        assert!(is_disk_full_io(&e112));
        assert!(is_disk_full_io(&e39));
        assert!(!is_disk_full_io(&e5));

        note_io_error(&e112);
        assert!(disk_full_hit());
        let err = map_disk_full_io(e39);
        assert!(err.to_string().contains("oldwolf precompile stopped | the disk is full"));
        reset_disk_full();
    }

    #[test]
    fn fake_folder_write_failure_stops_with_error() {
        let tmp = tempfile::tempdir().unwrap();
        let game_dir = tmp.path().join("game");
        fs::create_dir_all(&game_dir).unwrap();
        fs::write(game_dir.join("shaders.rpf"), b"not-empty").unwrap();
        let blocker = tmp.path().join("shader-dir-is-a-file");
        fs::write(&blocker, b"cannot create_dir_all here").unwrap();

        // (c) Fake folder write failure stops with Err (and simulates worker-loop stop on os error 112).
        let res = fs::create_dir_all(blocker.join("native")).map_err(map_disk_full_io);
        assert!(res.is_err(), "write failure into blocked cache path must return Err");

        // Simulate multi-worker translation loop hitting os error 112 mid-batch: remaining jobs stop immediately.
        reset_disk_full();
        let total = 20usize;
        let processed = AtomicUsize::new(0);
        let next = AtomicUsize::new(0);
        let stop_workers = AtomicBool::new(false);
        thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| while !stop_workers.load(Relaxed) && !disk_full_hit() {
                    let idx = next.fetch_add(1, Relaxed);
                    if idx >= total { break; }
                    if idx == 2 {
                        note_io_error(&std::io::Error::from_raw_os_error(112));
                        stop_workers.store(true, Relaxed);
                        break;
                    }
                    processed.fetch_add(1, Relaxed);
                    thread::sleep(Duration::from_millis(5));
                });
            }
        });
        assert!(disk_full_hit(), "worker must flag disk full");
        assert!(processed.load(Relaxed) < total, "workers must stop early without finishing all jobs");
        let stopped = disk_full_stop();
        assert_eq!(stopped.to_string(), "oldwolf precompile stopped | the disk is full");

        // Also verify graphics/compute checkpoint anyhow chain wrapping os error 112 maps to the exact stop line.
        reset_disk_full();
        let wrapped: anyhow::Error = anyhow::Error::new(std::io::Error::from_raw_os_error(112))
            .context("graphics cache checkpoint");
        let stopped_gfx = map_disk_full_err(wrapped);
        assert_eq!(stopped_gfx.to_string(), "oldwolf precompile stopped | the disk is full");
        reset_disk_full();
    }
}
