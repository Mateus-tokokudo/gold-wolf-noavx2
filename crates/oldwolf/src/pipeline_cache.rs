use std::{
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use anyhow::{Context, Result};
use ash::vk;

use crate::gpu::Gpu;

// The driver blob has its own Vulkan header. This prefix pins it to the
// driver version and Oldwolf's SPIR-V/layout ABI before Vulkan sees it.
const FORMAT: [u8; 8] = *b"OLDWPSO1";
const ABI: u32 = 1;

pub(crate) struct PipelineCache<'a> {
    gpu: &'a Gpu,
    pub(crate) handle: vk::PipelineCache,
    path: PathBuf,
    pub(crate) restored_bytes: usize,
}

impl<'a> PipelineCache<'a> {
    pub(crate) fn open(gpu: &'a Gpu, path: &Path) -> Result<Self> {
        let data = match fs::read(path) {
            Ok(data) => data,
            Err(error) if error.kind() == io::ErrorKind::NotFound => Vec::new(),
            Err(error) => return Err(error).with_context(|| format!("read {}", path.display())),
        };
        let blob = compatible(&data, &gpu.properties).unwrap_or_default();
        let info = vk::PipelineCacheCreateInfo::default().initial_data(blob);
        // SAFETY: the validated blob stays alive during the call.
        let handle = unsafe { gpu.device.create_pipeline_cache(&info, None) }
            .context("open Oldwolf Vulkan pipeline cache")?;
        Ok(Self {
            gpu,
            handle,
            path: path.to_owned(),
            restored_bytes: blob.len(),
        })
    }

    pub(crate) fn save(&self) -> Result<usize> {
        write_cache(&self.gpu, self.handle, &self.path, false).map(|(bytes, _)| bytes)
    }

    pub(crate) fn checkpoint(&self) -> Result<(usize, blake3::Hash)> {
        let (bytes, digest) = write_cache(&self.gpu, self.handle, &self.path, true)?;
        Ok((bytes, digest.expect("checkpoint requests a digest")))
    }

}

/// `OLDWOLF_PSO_EXTRA=<file>[;<file>...]`: driver caches that are only read.
/// The game merges them behind the cache of the shader directory, so another
/// set of pipelines needs neither a copy of the first one nor a rewrite of it.
/// The offline tools leave them out of what they save.
pub(crate) fn merge_extra(gpu: &Gpu, handle: vk::PipelineCache) {
    let list = std::env::var("OLDWOLF_PSO_EXTRA").unwrap_or_default();
    for path in extra_files(&list) {
        let merged = (|| -> Result<usize> {
            let file = fs::File::open(path)?;
            let data = crate::direct::shader_archive::ReadOnlyMapping::new(&file)?;
            let blob = compatible(data.bytes(), &gpu.properties).context("other driver or format")?;
            let info = vk::PipelineCacheCreateInfo::default().initial_data(blob);
            // SAFETY: the mapping outlives the create call, and `handle` is not in use yet.
            unsafe {
                let extra = gpu.device.create_pipeline_cache(&info, None)?;
                let result = gpu.device.merge_pipeline_caches(handle, &[extra]);
                gpu.device.destroy_pipeline_cache(extra, None);
                result?;
            }
            Ok(blob.len())
        })();
        match merged {
            Ok(bytes) => println!("oldwolf extra pipeline cache | merged={bytes} bytes path={path}"),
            Err(error) => eprintln!("oldwolf extra pipeline cache | {path} | {error:#}"),
        }
        crate::loading::read(file_bytes(path));
    }
}

fn extra_files(list: &str) -> impl Iterator<Item = &str> {
    list.split(';').map(str::trim).filter(|p| !p.is_empty() && *p != "0")
}

/// What the loading screen counts: 0 for a file that is not there.
fn file_bytes(path: impl AsRef<Path>) -> u64 {
    fs::metadata(path).map_or(0, |file| file.len())
}

impl Drop for PipelineCache<'_> {
    fn drop(&mut self) {
        // SAFETY: the GPU outlives this cache and synchronous pipeline creation has returned.
        unsafe { self.gpu.device.destroy_pipeline_cache(self.handle, None) };
    }
}

fn write_cache_file(gpu: &Gpu, handle: vk::PipelineCache, path: &Path) -> Result<usize> {
    write_cache(gpu, handle, path, false).map(|(bytes, _)| bytes)
}

fn write_cache(
    gpu: &Gpu, handle: vk::PipelineCache, path: &Path, fingerprint: bool,
) -> Result<(usize, Option<blake3::Hash>)> {
    let blob = unsafe { gpu.device.get_pipeline_cache_data(handle) }
        .context("serialize Vulkan pipeline cache")?;
    let directory = path
        .parent()
        .context("pipeline cache path has no parent")?;
    fs::create_dir_all(directory)
        .with_context(|| format!("create {}", directory.display()))?;
    let mut file = tempfile::NamedTempFile::new_in(directory)
        .context("create pipeline cache temporary file")?;
    let driver = gpu.properties.driver_version.to_le_bytes();
    let abi = ABI.to_le_bytes();
    let parts: [&[u8]; 4] = [&FORMAT, &abi, &driver, &blob];
    for part in parts {
        file.write_all(part)?;
    }
    let digest = fingerprint.then(|| {
        let mut hash = blake3::Hasher::new();
        for part in parts {
            hash.update(part);
        }
        hash.finalize()
    });
    file.as_file().sync_all()?;
    file.persist(path)
        .with_context(|| format!("replace {}", path.display()))?;
    Ok((blob.len(), digest))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FastPsoMode {
    /// Legacy single-stage blocking compile (`OLDWOLF_PSO_FAST=0`).
    Off,
    /// Cache-first (`FAIL_ON_PIPELINE_COMPILE_REQUIRED`) + direct optimized for
    /// <200k-word shaders + `DISABLE_OPTIMIZATION_BIT` first with background
    /// optimized swap for >=200k-word giants (`OLDWOLF_PSO_FAST=1`, default).
    /// Executes real GPU work on every dispatch (no-op placeholder is OFF).
    DisableOptGiants,
    /// `VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT` first version + background
    /// optimized swap for all shaders (`OLDWOLF_PSO_FAST=disable_opt`).
    DisableOpt,
    /// Opt-in only (`OLDWOLF_PSO_FAST=noop`): 0 ms no-op placeholder for cold
    /// giants + background optimized swap.
    Noop,
}

/// Two-stage pipeline build mode (`OLDWOLF_PSO_FAST=1|disable_opt|noop|0`).
pub(crate) fn fast_pso_mode() -> FastPsoMode {
    static MODE: OnceLock<FastPsoMode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("OLDWOLF_PSO_FAST").ok().as_deref() {
        Some("0") => FastPsoMode::Off,
        Some("disable_opt") => FastPsoMode::DisableOpt,
        Some("noop") => FastPsoMode::Noop,
        _ => FastPsoMode::DisableOptGiants,
    })
}

pub(crate) fn fast_pso_enabled() -> bool {
    fast_pso_mode() != FastPsoMode::Off
}

/// Dynamic in-game compile pool boost (all cores + normal priority during boot compile counter,
/// scaling down once in world) and RAM-budget gating.
/// Set `OLDWOLF_PSO_BOOST=0` to revert to the static below-normal pool.
pub(crate) fn boost_pool_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_PSO_BOOST").is_none_or(|v| v != "0"))
}

/// Skip `SharedPipelineCache` disk serialization on cache hits.
/// Set `OLDWOLF_PSO_CACHE_HITS_SKIP_SAVE=0` to revert.
pub(crate) fn cache_hits_skip_save() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("OLDWOLF_PSO_CACHE_HITS_SKIP_SAVE").is_none_or(|v| v != "0")
    })
}

pub(crate) fn demand_compute_pso() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::image_memory::scratch_budget()
        && *ON.get_or_init(|| std::env::var_os("OLDWOLF_DEMAND_COMPUTE_PSO").is_none_or(|v| v != "0"))
}

/// Process private bytes ceiling for concurrent giant compiles and cache saves (MiB).
pub(crate) fn private_budget_bytes() -> u64 {
    static LIMIT: OnceLock<u64> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("OLDWOLF_PSO_MAX_PRIVATE_MB")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|&mb| mb >= 2048)
            .unwrap_or(14_600)
            << 20
    })
}

/// SPIR-V word threshold above which a shader is treated as a giant for fast-first & RAM gating.
/// Measured on RX 580 (AMD 25.8.1): 150k words = 1.5s / 240 MB, 350k = 10.2s / 650 MB, 720k = 38.9s / 1.9 GB.
pub(crate) const GIANT_WORDS: usize = 200_000;

/// Estimated peak compiler private bytes for a shader of `word_count` SPIR-V words,
/// calibrated from RX 580 AMD 25.8.1 peak commit measurements.
pub(crate) fn estimated_compile_bytes(word_count: usize) -> u64 {
    if word_count >= 900_000 {
        3_600 << 20
    } else if word_count >= 500_000 {
        2_400 << 20
    } else if word_count >= GIANT_WORDS {
        800 << 20
    } else {
        256 << 20
    }
}

/// Current process private bytes (Windows commit charge).
pub(crate) fn process_private_bytes() -> Option<u64> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct ProcessMemoryCountersEx {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
            private_usage: usize,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn K32GetProcessMemoryInfo(
                process: *mut std::ffi::c_void,
                counters: *mut ProcessMemoryCountersEx,
                cb: u32,
            ) -> i32;
        }
        let mut pmc = std::mem::MaybeUninit::<ProcessMemoryCountersEx>::zeroed();
        let cb = std::mem::size_of::<ProcessMemoryCountersEx>() as u32;
        unsafe {
            (*pmc.as_mut_ptr()).cb = cb;
            let h = windows_sys::Win32::System::Threading::GetCurrentProcess();
            if K32GetProcessMemoryInfo(h, pmc.as_mut_ptr(), cb) != 0 {
                return Some(pmc.assume_init().private_usage as u64);
            }
        }
        None
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Whether the PC has room for `compiles` more at once of that size: under the
/// ceiling above, or with that much of its memory free. The ceiling alone is
/// passed for good in the world (16-19 GB), so there every pipeline was built
/// alone while the picture waited for all of them, and no giant was optimized.
fn room_to_compile(word_count: usize, compiles: usize) -> bool {
    let reserve = estimated_compile_bytes(word_count);
    process_private_bytes().is_none_or(|bytes| bytes.saturating_add(reserve) <= private_budget_bytes())
        || free_memory_bytes().is_some_and(|free| free >= SPARE_BYTES.saturating_add(reserve.saturating_mul(compiles as u64)))
}

/// What a compile leaves free for the title and for Windows.
const SPARE_BYTES: u64 = 3 << 30;

/// Free memory of the PC: the smaller one of free RAM and what may still be committed.
pub(crate) fn free_memory_bytes() -> Option<u64> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then(|| status.ullAvailPhys.min(status.ullAvailPageFile))
    }
    #[cfg(not(windows))]
    {
        None
    }
}

struct SaverState {
    requested: bool,
    closed: bool,
}

/// Shared, persistent Vulkan pipeline cache for native compute and graphics
/// pipelines. Safe to pass concurrently to `vkCreate*Pipelines`.
pub(crate) struct SharedPipelineCache {
    gpu: Arc<Gpu>,
    handle: vk::PipelineCache,
    live: Option<vk::PipelineCache>,
    path: PathBuf,
    dirty: Arc<AtomicU64>,
    hits: AtomicU64,
    misses: AtomicU64,
    last_blob_bytes: Arc<AtomicU64>,
    save_lock: Arc<Mutex<Instant>>,
    saver_signal: Arc<(Mutex<SaverState>, Condvar)>,
    saver_thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl SharedPipelineCache {
    pub(crate) fn open(gpu: Arc<Gpu>, path: PathBuf) -> Result<Self> {
        Self::open_inner(gpu, path, false)
    }

    pub(crate) fn open_live(gpu: Arc<Gpu>, path: PathBuf) -> Result<Self> {
        let list = std::env::var("OLDWOLF_PSO_EXTRA").unwrap_or_default();
        let first = file_bytes(&path);
        crate::loading::will_read(first + extra_files(&list).map(file_bytes).sum::<u64>());
        let cache = Self::open_inner(gpu, path, crate::direct::bindless::save_live_pipeline_cache())?;
        crate::loading::read(first);
        merge_extra(&cache.gpu, cache.handle);
        Ok(cache)
    }

    fn open_inner(gpu: Arc<Gpu>, mut path: PathBuf, persist_live: bool) -> Result<Self> {
        let create = |data: &[u8]| -> Result<(vk::PipelineCache, usize)> {
            let blob = compatible(data, &gpu.properties).unwrap_or_default();
            let info = vk::PipelineCacheCreateInfo::default().initial_data(blob);
            let handle = unsafe { gpu.device.create_pipeline_cache(&info, None) }
                .context("open shared Vulkan pipeline cache")?;
            Ok((handle, blob.len()))
        };
        let mapped = crate::image_memory::shared_budget().then(|| {
            let file = fs::File::open(&path).ok()?;
            crate::direct::shader_archive::ReadOnlyMapping::new(&file).ok()
        }).flatten();
        let (handle, restored) = if let Some(mapped) = mapped {
            create(mapped.bytes())?
        } else {
            let data = match fs::read(&path) {
                Ok(data) => data,
                Err(error) if error.kind() == io::ErrorKind::NotFound => Vec::new(),
                Err(error) => return Err(error).with_context(|| format!("read {}", path.display())),
            };
            create(&data)?
        };
        println!(
            "oldwolf native pipeline cache | restored={restored} bytes path={}",
            path.display()
        );
        // Keep cold live compilation in a separate driver cache. Loading it
        // into the warm lookup cache once avoids serializing the base blob
        // after every burst of misses.
        let mut live = None;
        let mut saved_bytes = restored;
        if persist_live && gpu.pipeline_cache_control {
            let live_path = path.with_extension("live.vkpso");
            let data = match fs::read(&live_path) {
                Ok(data) => data,
                Err(error) if error.kind() == io::ErrorKind::NotFound => Vec::new(),
                Err(error) => {
                    eprintln!("oldwolf live pipeline cache read | {} | {error}", live_path.display());
                    Vec::new()
                }
            };
            match create(&data) {
                Ok((cache, bytes)) => {
                    let merged = if bytes == 0 { Ok(()) } else {
                        unsafe { gpu.device.merge_pipeline_caches(handle, &[cache]) }
                    };
                    if let Err(error) = merged {
                        eprintln!("oldwolf live pipeline cache merge | {} | {error}", live_path.display());
                    }
                    eprintln!("oldwolf live pipeline cache | restored={bytes} bytes path={}", live_path.display());
                    saved_bytes = bytes;
                    path = live_path;
                    live = Some(cache);
                }
                Err(error) => eprintln!("oldwolf live pipeline cache unavailable | {error:#}"),
            }
        }
        let save_handle = live.unwrap_or(handle);
        let saver_signal = Arc::new((
            Mutex::new(SaverState {
                requested: false,
                closed: false,
            }),
            Condvar::new(),
        ));
        let dirty = Arc::new(AtomicU64::new(0));
        let save_lock = Arc::new(Mutex::new(Instant::now()));
        let (saver_thread, last_blob_bytes) = if boost_pool_enabled()
            || persist_live
        {
            let sig = saver_signal.clone();
            let dirty_bg = dirty.clone();
            let save_bg = save_lock.clone();
            let gpu_bg = gpu.clone();
            let path_bg = path.clone();
            let last_blob_bg = Arc::new(AtomicU64::new(saved_bytes as u64));
            let last_blob_clone = last_blob_bg.clone();
            let handle_opt = std::thread::Builder::new()
                .name("oldwolf-vkpso-save".into())
                .spawn(move || {
                    lower_current_thread_priority();
                    loop {
                        let should_save = {
                            let (lock, cv) = &*sig;
                            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                            while !st.requested && !st.closed {
                                st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
                            }
                            if st.closed {
                                break;
                            }
                            st.requested = false;
                            true
                        };
                        if should_save {
                            // Coalesce a cluster of cold pipelines. Persist even
                            // when no later compilation reaches the batch threshold.
                            std::thread::sleep(Duration::from_millis(500));
                            let mut last = save_bg.lock().unwrap_or_else(|e| e.into_inner());
                            let pending = dirty_bg.swap(0, Ordering::AcqRel);
                            if pending == 0 {
                                continue;
                            }
                            match write_cache_file(&gpu_bg, save_handle, &path_bg) {
                                Ok(bytes) => {
                                    last_blob_clone.store(bytes as u64, Ordering::Relaxed);
                                    *last = Instant::now();
                                }
                                Err(error) => {
                                    dirty_bg.fetch_add(pending, Ordering::Relaxed);
                                    eprintln!("oldwolf native pipeline cache save failed | {error:#}");
                                }
                            }
                        }
                    }
                })
                .ok();
            (handle_opt, last_blob_bg)
        } else {
            (None, Arc::new(AtomicU64::new(saved_bytes as u64)))
        };
        Ok(Self {
            gpu,
            handle,
            live,
            path,
            dirty,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            last_blob_bytes,
            save_lock,
            saver_signal,
            saver_thread: Mutex::new(saver_thread),
        })
    }

    pub(crate) fn handle(&self) -> vk::PipelineCache {
        self.handle
    }

    pub(crate) fn compile_handle(&self) -> vk::PipelineCache {
        self.live.unwrap_or(self.handle)
    }

    pub(crate) fn stats(&self) -> (u64, u64) {
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
        )
    }

    /// Record a pipeline creation result. Cache hits skip disk serialization
    /// when `OLDWOLF_PSO_CACHE_HITS_SKIP_SAVE` is enabled.
    pub(crate) fn note_result(&self, cache_hit: bool) {
        self.record_result(cache_hit, true);
    }

    pub(crate) fn note_live_result(&self, cache_hit: bool) {
        self.record_result(cache_hit, false);
        if !crate::direct::bindless::save_live_pipeline_cache() {
            return;
        }
        if !cache_hit {
            self.dirty.fetch_add(1, Ordering::Relaxed);
            self.request_save();
        }
    }

    fn record_result(&self, cache_hit: bool, persist: bool) {
        if cache_hit {
            self.hits.fetch_add(1, Ordering::Relaxed);
            if cache_hits_skip_save() {
                return;
            }
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
        }
        if persist {
            self.note_compiled();
        }
    }

    fn request_save(&self) {
        let (lock, cv) = &*self.saver_signal;
        let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
        if !state.closed {
            state.requested = true;
            cv.notify_one();
        }
    }

    /// Record a newly compiled pipeline and persist periodically without
    /// blocking caller threads on disk I/O contention.
    pub(crate) fn note_compiled(&self) {
        let pending = self.dirty.fetch_add(1, Ordering::Relaxed) + 1;
        let (batch_limit, interval) = if boost_pool_enabled() {
            (256u64, Duration::from_secs(45))
        } else {
            (64u64, Duration::from_secs(15))
        };
        if let Ok(mut last) = self.save_lock.try_lock()
            && (pending >= batch_limit || last.elapsed() >= interval)
        {
            if boost_pool_enabled() {
                // Skip mid-run serialization if allocating the cache blob could push commit past 16 GB.
                let est_blob = self.last_blob_bytes.load(Ordering::Relaxed).max(64 << 20);
                if let Some(priv_bytes) = process_private_bytes()
                    && priv_bytes.saturating_add(est_blob) > private_budget_bytes()
                {
                    *last = Instant::now();
                    return;
                }
                *last = Instant::now();
                self.request_save();
            } else {
                self.dirty.store(0, Ordering::Relaxed);
                match write_cache_file(&self.gpu, self.compile_handle(), &self.path) {
                    Ok(bytes) => self.last_blob_bytes.store(bytes as u64, Ordering::Relaxed),
                    Err(error) => eprintln!("oldwolf native pipeline cache save failed | {error:#}"),
                }
                *last = Instant::now();
            }
        }
    }

    pub(crate) fn save(&self) -> Result<usize> {
        let mut last = self.save_lock.lock().unwrap_or_else(|e| e.into_inner());
        let pending = self.dirty.swap(0, Ordering::AcqRel);
        let bytes = write_cache_file(&self.gpu, self.compile_handle(), &self.path).inspect_err(|_| {
            self.dirty.fetch_add(pending, Ordering::Relaxed);
        })?;
        self.last_blob_bytes.store(bytes as u64, Ordering::Relaxed);
        *last = Instant::now();
        Ok(bytes)
    }
}

impl Drop for SharedPipelineCache {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.saver_signal;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            st.closed = true;
            cv.notify_all();
        }
        if let Some(handle) = self.saver_thread.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = handle.join();
        }
        let (hits, misses) = self.stats();
        if hits > 0 || misses > 0 {
            println!("oldwolf native pipeline cache summary | hits={hits} misses={misses}");
        }
        if self.dirty.load(Ordering::Relaxed) > 0 {
            let _ = self.save();
        }
        // SAFETY: Device drops all pipelines before destroying this cache.
        unsafe {
            if let Some(live) = self.live {
                self.gpu.device.destroy_pipeline_cache(live, None);
            }
            self.gpu.device.destroy_pipeline_cache(self.handle, None);
        };
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CompileKind {
    Normal(usize),
    GiantFast(usize),
    GiantOpt(usize),
}

struct LimiterState {
    active_total: usize,
    active_giants: usize,
}

pub(crate) fn background_title_pipelines() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    !crate::copy_backing::enabled()
        && *ENABLED.get_or_init(|| std::env::var_os("OLDWOLF_BACKGROUND_TITLE_PIPELINES").is_none_or(|v| v != "0"))
}

pub(crate) fn parallel_title_pipelines() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_PARALLEL_TITLE_PIPELINES").is_none_or(|v| v != "0"))
}

pub(crate) fn demand_graphics_pso() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    parallel_title_pipelines() || crate::copy_backing::enabled()
        || *ENABLED.get_or_init(|| std::env::var_os("OLDWOLF_DEMAND_GRAPHICS_PSO").is_some_and(|v| v == "1"))
}

/// Limits concurrent shader/pipeline compilation with dynamic boost/world
/// scaling and private-bytes RAM gating for giant compiles.
pub(crate) struct CompileLimiter {
    max_workers: usize,
    boost_workers: usize,
    world_workers: usize,
    max_fast_giants: usize,
    max_opt_giants: usize,
    world_active: AtomicBool,
    boost_active: AtomicBool,
    state: Mutex<LimiterState>,
    ready: Condvar,
}

pub(crate) struct CompilePermit<'a> {
    limiter: &'a CompileLimiter,
    is_giant: bool,
}

impl Drop for CompilePermit<'_> {
    fn drop(&mut self) {
        let mut st = self.limiter.state.lock().unwrap_or_else(|e| e.into_inner());
        st.active_total = st.active_total.saturating_sub(1);
        if self.is_giant {
            st.active_giants = st.active_giants.saturating_sub(1);
        }
        self.limiter.ready.notify_all();
    }
}

/// Guard struct for active compile slots.

impl CompileLimiter {
    pub(crate) fn with_max(max: usize) -> Self {
        let max = max.max(1);
        Self {
            max_workers: max,
            boost_workers: max,
            world_workers: max,
            max_fast_giants: max,
            max_opt_giants: max.min(2),
            world_active: AtomicBool::new(false),
            boost_active: AtomicBool::new(false),
            state: Mutex::new(LimiterState {
                active_total: 0,
                active_giants: 0,
            }),
            ready: Condvar::new(),
        }
    }

    pub(crate) fn with_dynamic(
        boost_workers: usize,
        world_workers: usize,
        max_fast_giants: usize,
        max_opt_giants: usize,
    ) -> Self {
        let boost_workers = boost_workers.max(1);
        let world_workers = world_workers.clamp(1, boost_workers);
        Self {
            max_workers: boost_workers,
            boost_workers,
            world_workers,
            max_fast_giants: max_fast_giants.clamp(1, boost_workers),
            max_opt_giants: max_opt_giants.clamp(1, boost_workers),
            world_active: AtomicBool::new(false),
            boost_active: AtomicBool::new(true),
            state: Mutex::new(LimiterState {
                active_total: 0,
                active_giants: 0,
            }),
            ready: Condvar::new(),
        }
    }

    pub(crate) fn set_boost_active(&self, active: bool) {
        let prev = self.boost_active.swap(active, Ordering::Relaxed);
        if prev != active {
            self.ready.notify_all();
        }
    }

    pub(crate) fn mark_world_active(&self) {
        if !self.world_active.swap(true, Ordering::Relaxed) {
            println!(
                "oldwolf pso pool | world active -> dropping concurrency to {} workers (below-normal)",
                self.world_workers
            );
            self.ready.notify_all();
        }
    }

    pub(crate) fn is_boosted(&self) -> bool {
        boost_pool_enabled()
            && self.boost_active.load(Ordering::Relaxed)
            && (background_title_pipelines() || !self.world_active.load(Ordering::Relaxed))
    }

    fn effective_limit(&self) -> usize {
        let limit = self.background_limit();
        if demand_graphics_pso() && !parallel_title_pipelines() {
            limit.saturating_sub(1).max(1)
        } else {
            limit
        }
    }

    fn background_limit(&self) -> usize {
        if !boost_pool_enabled() {
            return self.max_workers;
        }
        if background_title_pipelines() && self.boost_active.load(Ordering::Relaxed) {
            self.boost_workers
        } else if self.world_active.load(Ordering::Relaxed) {
            // The picture stands still for these: all cores but two, still below normal priority.
            if self.boost_active.load(Ordering::Relaxed) {
                self.world_workers.max(self.boost_workers.saturating_sub(2))
            } else {
                self.world_workers
            }
        } else if self.boost_active.load(Ordering::Relaxed) {
            self.boost_workers
        } else {
            // Menu idle with background upgrades: stay polite, use up to half cores.
            self.world_workers.max(self.boost_workers / 2)
        }
    }

    pub(crate) fn acquire(&self) -> CompilePermit<'_> {
        self.acquire_kind(CompileKind::Normal(0))
    }

    pub(crate) fn acquire_kind(&self, kind: CompileKind) -> CompilePermit<'_> {
        let (is_giant, words) = match kind {
            CompileKind::Normal(w) => (false, w),
            CompileKind::GiantFast(w) | CompileKind::GiantOpt(w) => (true, w),
        };
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let limit = self.effective_limit();
            let total_ok = st.active_total < limit
                && (!crate::image_memory::shared_budget() || st.active_total == 0
                    || room_to_compile(words, st.active_total + 1));
            let giant_ok = if !is_giant {
                true
            } else if st.active_giants == 0 {
                true
            } else {
                let cap = match kind {
                    CompileKind::GiantFast(_) => self.max_fast_giants,
                    CompileKind::GiantOpt(_) => self.max_opt_giants,
                    CompileKind::Normal(_) => limit,
                };
                if st.active_giants >= cap {
                    false
                } else if boost_pool_enabled() {
                    room_to_compile(words, st.active_total + 1)
                } else {
                    true
                }
            };
            if total_ok && giant_ok {
                st.active_total += 1;
                if is_giant {
                    st.active_giants += 1;
                }
                return CompilePermit {
                    limiter: self,
                    is_giant,
                };
            }
            st = self.ready.wait(st).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Non-blocking RAM check for optional background optimized upgrades so
    /// upgrades never push process commit over 16 GB.
    pub(crate) fn can_afford_upgrade(&self, word_count: usize) -> bool {
        if !boost_pool_enabled() {
            return true;
        }
        room_to_compile(word_count, 1)
    }

    pub(crate) fn worker_count(&self) -> usize {
        self.max_workers
    }

    pub(crate) fn active_compiles(&self) -> usize {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).active_total
    }
}

/// Limits concurrent GFX10->SPIR-V translation so at least one core stays free
/// for the title while never sitting behind slow Vulkan driver PSO compiles.
pub(crate) fn translate_limiter() -> &'static CompileLimiter {
    static LIMITER: OnceLock<CompileLimiter> = OnceLock::new();
    LIMITER.get_or_init(|| {
        let cores = std::thread::available_parallelism().map_or(2, |n| n.get());
        CompileLimiter::with_max(cores.saturating_sub(1).max(1))
    })
}

/// Limits concurrent Vulkan driver `vkCreate*Pipelines` calls to bound LLVM
/// RAM usage and dynamically use all free cores during boot compile, dropping
/// back once the game is in the world.
pub(crate) fn compile_limiter() -> &'static CompileLimiter {
    static LIMITER: OnceLock<CompileLimiter> = OnceLock::new();
    LIMITER.get_or_init(|| {
        let cores = std::thread::available_parallelism().map_or(2, |n| n.get());
        let env_workers = std::env::var("OLDWOLF_PSO_WORKERS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok());
        if !boost_pool_enabled() {
            let default = if background_title_pipelines() { cores.saturating_sub(1).max(1) } else { (cores / 2).clamp(2, 3) };
            let max = env_workers.unwrap_or(default).clamp(1, cores);
            return CompileLimiter::with_max(max);
        }
        let default_workers = if background_title_pipelines() { cores.saturating_sub(1).max(1) } else { cores };
        let boost_workers = env_workers.unwrap_or(default_workers).clamp(1, cores);
        let world_workers = std::env::var("OLDWOLF_PSO_WORLD_WORKERS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or_else(|| (cores / 3).clamp(1, 2))
            .clamp(1, boost_workers);
        let max_fast_giants = std::env::var("OLDWOLF_PSO_FAST_GIANTS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(boost_workers)
            .clamp(1, boost_workers);
        let max_opt_giants = std::env::var("OLDWOLF_PSO_OPT_GIANTS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(2)
            .clamp(1, boost_workers);
        CompileLimiter::with_dynamic(boost_workers, world_workers, max_fast_giants, max_opt_giants)
    })
}

pub(crate) fn set_current_thread_boost(boost: bool) {
    #[cfg(windows)]
    {
        thread_local! {
            static LAST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
        }
        if LAST.with(|c| c.get()) == Some(boost) {
            return;
        }
        LAST.with(|c| c.set(Some(boost)));
        unsafe {
            use windows_sys::Win32::System::Threading::{
                GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                THREAD_PRIORITY_NORMAL,
            };
            let prio = if boost {
                THREAD_PRIORITY_NORMAL
            } else {
                THREAD_PRIORITY_BELOW_NORMAL
            };
            SetThreadPriority(GetCurrentThread(), prio);
        }
    }
    #[cfg(not(windows))]
    let _ = boost;
}

pub(crate) fn lower_current_thread_priority() {
    set_current_thread_boost(false);
}

fn compatible<'a>(bytes: &'a [u8], props: &vk::PhysicalDeviceProperties) -> Option<&'a [u8]> {
    fn read(bytes: &[u8], offset: usize) -> Option<u32> {
        Some(u32::from_le_bytes(
            bytes.get(offset..offset + 4)?.try_into().ok()?,
        ))
    }
    if bytes.get(..8)? != FORMAT
        || read(bytes, 8)? != ABI
        || read(bytes, 12)? != props.driver_version
    {
        return None;
    }
    let blob = bytes.get(16..)?;
    let header_size = read(blob, 0)? as usize;
    if !(32..=blob.len()).contains(&header_size)
        || read(blob, 4)? != vk::PipelineCacheHeaderVersion::ONE.as_raw() as u32
        || read(blob, 8)? != props.vendor_id
        || read(blob, 12)? != props.device_id
        || blob.get(16..32)? != props.pipeline_cache_uuid
    {
        return None;
    }
    Some(blob)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::direct::bindless;

    #[test]
    fn private_bytes_and_limiter_basics() {
        let priv_bytes = process_private_bytes().expect("K32GetProcessMemoryInfo");
        assert!(priv_bytes > 64 * 1024, "unexpected private bytes: {priv_bytes}");
        if std::env::var("OLDWOLF_PSO_FAST").ok().as_deref() != Some("noop") {
            assert_ne!(fast_pso_mode(), FastPsoMode::Noop, "noop mode must stay opt-in");
        }
        let lim = CompileLimiter::with_dynamic(6, 2, 4, 2);
        assert!(lim.is_boosted());
        assert_eq!(lim.effective_limit(), 6);
        lim.mark_world_active();
        assert!(!lim.is_boosted());
        // Two while the picture goes on, all cores but two while it waits.
        assert_eq!(lim.effective_limit(), 4);
        lim.set_boost_active(false);
        assert_eq!(lim.effective_limit(), 2);
        let free = free_memory_bytes().expect("GlobalMemoryStatusEx");
        assert!(free > 1 << 20, "unexpected free memory: {free}");
        // No PC has the room for a million of the largest ones.
        assert!(priv_bytes > private_budget_bytes() || room_to_compile(1, 1));
        assert!(free < SPARE_BYTES + estimated_compile_bytes(1_000_000).saturating_mul(1_000_000));
    }

    #[test]
    #[ignore]
    fn gpu_giant_fast_vs_opt_benchmark() {
        let gpu = Gpu::open().expect("open RX 580");
        assert!(gpu.pipeline_cache_control, "need pipeline_cache_control");
        let (set_layout, layout, _, _, _) =
            bindless::create_layout(&gpu, bindless::CANONICAL_VIEWS).expect("layout");
        let native_dir = crate::direct::pipeline::shader_directory()
            .expect("shader_dir")
            .join("native");
        // Pick 1 compute shader near each target word count: 50k, 150k, 350k, 720k.
        let targets = [50_000usize, 150_000, 350_000, 720_000];
        let mut best: Vec<Option<(usize, String, Vec<u32>)>> = vec![None; targets.len()];
        let mut all_files: Vec<(usize, PathBuf)> = fs::read_dir(&native_dir)
            .expect("read native dir")
            .filter_map(|e| e.ok())
            .filter_map(|e| {
                let p = e.path();
                if p.extension().and_then(|s| s.to_str()) != Some("owc") {
                    return None;
                }
                let len = e.metadata().ok()?.len() as usize;
                (len >= 160_000 && len <= 3_400_000).then_some((len, p))
            })
            .collect();
        all_files.sort_by_key(|x| x.0);

        let extract_compute = |p: &Path| -> Option<Vec<u32>> {
            let bytes = fs::read(p).ok()?;
            if bytes.len() < 16 || &bytes[0..4] != b"OWN4" {
                return None;
            }
            let words_all: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let mut found = None;
            for i in 4..words_all.len().saturating_sub(5) {
                if words_all[i] == 0x0723_0203 && words_all[i - 1] as usize == words_all.len() - i {
                    found = Some(words_all[i..].to_vec());
                    break;
                }
            }
            let spv = found?;
            let mut at = 5;
            while at < spv.len() {
                let (n, op) = ((spv[at] >> 16) as usize, spv[at] & 0xffff);
                if n == 0 {
                    break;
                }
                if op == 15 && n >= 3 {
                    return (spv[at + 1] == 5).then_some(spv);
                }
                at += n;
            }
            None
        };

        for (ti, &want) in targets.iter().enumerate() {
            let want_bytes = want * 4;
            let mut near: Vec<&(usize, PathBuf)> = all_files.iter().collect();
            near.sort_by_key(|(len, _)| len.abs_diff(want_bytes));
            for (_, p) in near.into_iter().take(40) {
                if let Some(spv) = extract_compute(p) {
                    let name = p.file_stem().unwrap().to_string_lossy().into_owned();
                    best[ti] = Some((spv.len(), name, spv));
                    break;
                }
            }
        }
        let samples: Vec<(String, Vec<u32>)> = best
            .into_iter()
            .flatten()
            .map(|(_, name, spv)| (name, spv))
            .collect();
        assert!(!samples.is_empty(), "no compute .owc found in {}", native_dir.display());

        let tmp = tempfile::tempdir().expect("tempdir");
        let cache_path = tmp.path().join("giant-bench.vkpso");
        let cache = SharedPipelineCache::open(gpu.clone(), cache_path.clone()).expect("cache");
        let d = &gpu.device;

        let compile_one = |vk_cache: vk::PipelineCache, words: &[u32], flags: vk::PipelineCreateFlags| -> Result<(f64, bool, u64)> {
            let base = process_private_bytes().unwrap_or(0);
            let peak = Arc::new(AtomicU64::new(base));
            let stop = Arc::new(AtomicBool::new(false));
            let p_bg = peak.clone();
            let s_bg = stop.clone();
            let sampler = std::thread::spawn(move || {
                while !s_bg.load(Ordering::Relaxed) {
                    if let Some(cur) = process_private_bytes() {
                        p_bg.fetch_max(cur, Ordering::Relaxed);
                    }
                    std::thread::sleep(Duration::from_millis(20));
                }
            });
            let t0 = Instant::now();
            let module = unsafe {
                d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)?
            };
            let mut feedback = vk::PipelineCreationFeedback::default();
            let mut report = vk::PipelineCreationFeedbackCreateInfo::default()
                .pipeline_creation_feedback(&mut feedback);
            let info = vk::ComputePipelineCreateInfo::default()
                .flags(flags)
                .stage(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::COMPUTE)
                        .module(module)
                        .name(c"main"),
                )
                .layout(gpu.buffer_views.layout_for(&gpu, layout, &[words])?)
                .push_next(&mut report);
            let res = unsafe { d.create_compute_pipelines(vk_cache, &[info], None) };
            unsafe { d.destroy_shader_module(module, None) };
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            stop.store(true, Ordering::Relaxed);
            let _ = sampler.join();
            let pipes = res.map_err(|(_, e)| anyhow::Error::from(e))?;
            for p in pipes {
                unsafe { d.destroy_pipeline(p, None) };
            }
            let hit = feedback.flags.contains(
                vk::PipelineCreationFeedbackFlags::VALID
                    | vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT,
            );
            let peak_delta = peak.load(Ordering::Relaxed).saturating_sub(base);
            Ok((ms, hit, peak_delta))
        };

        for (name, words) in &samples {
            let (fast_ms, fast_hit, fast_peak) = compile_one(
                cache.handle(),
                words,
                vk::PipelineCreateFlags::DISABLE_OPTIMIZATION,
            )
            .expect("fast compile");
            let (opt_ms, opt_hit, opt_peak) = compile_one(
                cache.handle(),
                words,
                vk::PipelineCreateFlags::empty(),
            )
            .expect("opt compile");
            println!(
                "SIZE BENCH | hash={} words={} fast_ms={fast_ms:.1} (hit={fast_hit}, peak={}MB) opt_ms={opt_ms:.1} (hit={opt_hit}, peak={}MB) speedup={:.2}x",
                &name[..16],
                words.len(),
                fast_peak >> 20,
                opt_peak >> 20,
                opt_ms / fast_ms.max(0.1),
            );
        }
        let saved = cache.save().expect("save cache");
        drop(cache);

        let cache2 = SharedPipelineCache::open(gpu.clone(), cache_path).expect("reopen cache");
        for (name, words) in &samples {
            let (warm_opt_ms, opt_hit, _) = compile_one(
                cache2.handle(),
                words,
                vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED,
            )
            .expect("warm opt cache hit");
            let (warm_fast_ms, fast_hit, _) = compile_one(
                cache2.handle(),
                words,
                vk::PipelineCreateFlags::DISABLE_OPTIMIZATION
                    | vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED,
            )
            .expect("warm fast cache hit");
            println!(
                "SIZE WARM  | hash={} words={} warm_opt_ms={warm_opt_ms:.2} (hit={opt_hit}) warm_fast_ms={warm_fast_ms:.2} (hit={fast_hit})",
                &name[..16],
                words.len(),
            );
        }
        println!("SIZE CACHE | saved_bytes={saved}");
        drop(cache2);
        unsafe {
            gpu.buffer_views.forget(d, layout);
            d.destroy_pipeline_layout(layout, None);
            d.destroy_descriptor_set_layout(set_layout, None);
        }
    }
}
