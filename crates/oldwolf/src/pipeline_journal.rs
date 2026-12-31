//! Durable markers around Vulkan driver pipeline creation.

use std::{
    cell::Cell,
    collections::HashSet,
    fs::{self, File, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

use anyhow::{Context, Result, bail};
use ash::vk;

type Key = blake3::Hash;
const HEADER: &str = "oldwolf-pipeline-create-1";
const CRASH_HEADER: &str = "oldwolf-pipeline-driver-crash-1";
const QUARANTINED: &str = "quarantined pipeline ";
static JOURNAL: OnceLock<Result<Journal, String>> = OnceLock::new();
static ENABLED: OnceLock<bool> = OnceLock::new();
static NOOPT_RETRY: OnceLock<bool> = OnceLock::new();
static SEQUENCE: AtomicU64 = AtomicU64::new(0);

struct Journal {
    _owner: File,
    run: PathBuf,
    /// Pipelines that crashed once on an optimized compile and are compiled
    /// with `VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT` (both precompile
    /// and runtime). A second crash promotes the key to `crashed`.
    noopt: HashSet<Key>,
    /// Pipelines that crashed once without optimization and were never tried
    /// with it: a very large one is built that way first. They are compiled
    /// with it; a second crash promotes the key to `crashed`.
    opt: HashSet<Key>,
    crashed: HashSet<Key>,
    logged: Mutex<HashSet<Key>>,
}

// The pending marker identifies the work in progress. Only the unhandled
// exception filter can leave a crash marker that a later process quarantines.
#[derive(Debug)]
struct Pending {
    path: PathBuf,
    crash: PathBuf,
    key: Key,
    noopt: bool,
    crash_recorded: Cell<bool>,
}

thread_local! {
    static IN_DRIVER: Cell<*const Pending> = const { Cell::new(std::ptr::null()) };
}

struct DriverCall<'a> {
    previous: *const Pending,
    _pending: &'a Pending,
}

impl<'a> DriverCall<'a> {
    fn enter(pending: Option<&'a Pending>) -> Option<Self> {
        let pending = pending?;
        let previous = IN_DRIVER.with(|slot| slot.replace(pending));
        Some(Self { previous, _pending: pending })
    }
}

impl Drop for DriverCall<'_> {
    fn drop(&mut self) {
        IN_DRIVER.with(|slot| slot.set(self.previous));
    }
}

pub(crate) fn install_exception_handler() {
    if enabled() {
        victory_loader::set_unhandled_exception_hook(record_driver_exception);
        // Also covers offline compute precompile and standalone probes.
        victory_loader::report_crashes();
    }
}

fn is_driver(module: &str) -> bool {
    [
        "amdvlk64.dll", "amdvlk32.dll", "amdvulkan64.dll",
        "nvoglv64.dll", "nvoglv32.dll",
        "igvk64.dll", "igvk32.dll", "igvk64igcl.dll",
        "vulkan_radeon.dll", "vulkan_intel.dll",
    ]
    .iter()
    .any(|driver| module.eq_ignore_ascii_case(driver))
}

fn is_hardware_fault(code: u32) -> bool {
    matches!(code, 0xc0000005 | 0xc0000006 | 0xc000001d | 0xc0000094 | 0xc0000096 | 0xc00000fd)
}

fn record_driver_exception(code: i32, address: usize) {
    // Hardware faults only. A title or loader exception on this thread, or
    // a driver fault on another thread, cannot identify this pipeline.
    if !is_hardware_fault(code as u32) {
        return;
    }

    let _ = IN_DRIVER.try_with(|slot| {
        let pending = slot.get();
        if pending.is_null() {
            return;
        }
        let location = victory_loader::locate(address);
        if !location.split_once('+').is_some_and(|(module, _)| is_driver(module)) {
            return;
        }
        // SAFETY: DriverCall borrows the marker and disarms this thread's
        // slot before the marker can be dropped.
        let pending = unsafe { &*pending };
        if pending.crash_recorded.replace(true) {
            return;
        }
        if let Ok(mut file) = OpenOptions::new().write(true).create_new(true).open(&pending.crash) {
            let written = if pending.noopt {
                writeln!(file, "{CRASH_HEADER} {} noopt\n{location} {:#010x}", pending.key, code as u32)
            } else {
                writeln!(file, "{CRASH_HEADER} {}\n{location} {:#010x}", pending.key, code as u32)
            };
            if written.is_ok() {
                let _ = file.sync_all();
            }
        }
    });
}

impl Drop for Pending {
    fn drop(&mut self) {
        let paths = std::iter::once(&self.path)
            .chain(self.crash_recorded.get().then_some(&self.crash));
        for path in paths {
            if let Err(error) = fs::remove_file(path)
                && error.kind() != io::ErrorKind::NotFound
            {
                eprintln!("oldwolf could not clear pipeline marker {} | {error}", path.display());
            }
        }
    }
}

fn enabled() -> bool {
    *ENABLED
        .get_or_init(|| std::env::var_os("OLDWOLF_PIPELINE_CRASH_GUARD").is_none_or(|v| v != "0"))
}

/// Retry a pipeline once with `VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT`
/// after a driver crash before permanently quarantining it.
/// Set `OLDWOLF_PIPELINE_NOOPT_RETRY=0` to quarantine on the first crash.
pub(crate) fn noopt_retry_enabled() -> bool {
    *NOOPT_RETRY
        .get_or_init(|| std::env::var_os("OLDWOLF_PIPELINE_NOOPT_RETRY").is_none_or(|v| v != "0"))
}

fn journal() -> Result<&'static Journal> {
    let result = JOURNAL.get_or_init(|| {
        let root = std::env::var_os("OLDWOLF_PIPELINE_JOURNAL_DIR")
            .map(PathBuf::from)
            .map_or_else(
                || {
                    crate::direct::pipeline::shader_directory()
                        .map(|d| d.join("native").join("pipeline-crashes"))
                },
                Ok,
            );
        root.and_then(|root| Journal::open(&root))
            .map_err(|e| format!("{e:#}"))
    });
    result
        .as_ref()
        .map_err(|e| anyhow::anyhow!("pipeline crash journal: {e}"))
}

fn stable_key(kind: &str, bytes: &[u8], entry: &[u8]) -> Key {
    let mut hash = blake3::Hasher::new();
    hash.update(HEADER.as_bytes());
    hash.update(kind.as_bytes());
    hash.update(bytes);
    hash.update(entry);
    hash.finalize()
}

pub(crate) fn graphics_key(key: &[u8; 32]) -> Key {
    stable_key("graphics", key, &[])
}

pub(crate) fn compute_key(words: &[u32], entry: &std::ffi::CStr) -> Key {
    // SAFETY: words are initialized, and Vulkan words are little-endian on Windows.
    let bytes = unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), size_of_val(words)) };
    stable_key("compute", bytes, entry.to_bytes())
}

pub(crate) fn quarantined(key: Key) -> Result<bool> {
    if !enabled() {
        return Ok(false);
    }
    Ok(journal()?.is_quarantined(key))
}

/// Whether `key` crashed once on an optimized compile and should be built/probed
/// with `VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT`.
pub(crate) fn needs_noopt(key: Key) -> Result<bool> {
    if !enabled() || !noopt_retry_enabled() {
        return Ok(false);
    }
    Ok(journal()?.needs_noopt(key))
}

/// Whether `key` crashed on its first build, which was one without optimization,
/// and has to be built with it.
pub(crate) fn needs_opt(key: Key) -> Result<bool> {
    if !enabled() || !noopt_retry_enabled() {
        return Ok(false);
    }
    Ok(journal()?.needs_opt(key))
}

pub(crate) fn is_quarantined_error(error: &anyhow::Error) -> bool {
    error
        .chain()
        .any(|cause| cause.to_string().starts_with(QUARANTINED))
}

fn begin_with_flags(
    key: Key,
    label: &str,
    flags: vk::PipelineCreateFlags,
) -> Result<(Option<Pending>, vk::PipelineCreateFlags)> {
    if !enabled() {
        return Ok((None, flags));
    }
    let (pending, effective) = journal()?.prepare_attempt(key, label, flags)?;
    Ok((Some(pending), effective))
}

fn write_marker(path: &Path, key: Key, label: &str, flags: vk::PipelineCreateFlags) -> Result<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| format!("create pipeline marker {}", path.display()))?;
    // Close the pending marker before entering Vulkan.
    writeln!(file, "{HEADER} {key}\n{label} flags={flags:?}")
        .with_context(|| format!("write pipeline marker {}", path.display()))
}

pub(crate) fn has_new_fault(root: &Path) -> bool {
    fs::read_dir(root).into_iter().flatten().flatten()
        .filter(|d| d.file_name().to_string_lossy().starts_with("run-"))
        .flat_map(|d| fs::read_dir(d.path()).into_iter().flatten().flatten())
        .any(|f| f.path().extension().is_some_and(|e| e == "crash")
            && crash_record(&f.path()).is_some_and(|(k, _)| !root.join("crashed").join(format!("{k}.txt")).exists()))
}

fn crash_record(path: &Path) -> Option<(Key, bool)> {
    let contents = fs::read_to_string(path).ok()?;
    let mut lines = contents.lines();
    let mut header = lines.next()?.split_ascii_whitespace();
    if header.next()? != CRASH_HEADER || !contents.ends_with('\n') {
        return None;
    }
    let key = Key::from_hex(header.next()?).ok()?;
    let noopt = match header.next() {
        None => false,
        Some("noopt") if header.next().is_none() => true,
        _ => return None,
    };
    let (location, code) = lines.next()?.split_once(' ')?;
    let (module, offset) = location.split_once('+')?;
    usize::from_str_radix(offset.strip_prefix("0x")?, 16).ok()?;
    let code = u32::from_str_radix(code.strip_prefix("0x")?, 16).ok()?;
    (lines.next().is_none() && is_driver(module) && is_hardware_fault(code))
        .then_some((key, noopt))
}

impl Journal {
    fn open(root: &Path) -> Result<Self> {
        Self::open_with_retry(root, noopt_retry_enabled())
    }

    fn open_with_retry(root: &Path, retry_noopt: bool) -> Result<Self> {
        let quarantine = root.join("crashed");
        let noopt_dir = root.join("noopt");
        let opt_dir = root.join("opt");
        fs::create_dir_all(&opt_dir).with_context(|| format!("create {}", opt_dir.display()))?;
        fs::create_dir_all(&quarantine)
            .with_context(|| format!("create {}", quarantine.display()))?;
        fs::create_dir_all(&noopt_dir)
            .with_context(|| format!("create {}", noopt_dir.display()))?;
        let mut crashed = HashSet::new();
        for entry in fs::read_dir(&quarantine)? {
            let path = entry?.path();
            let Some((key, without_optimization)) = crash_record(&path) else { continue };
            // Set aside by an older version, which never tried it without
            // optimization: it gets that one try now.
            if retry_noopt && !without_optimization
                && fs::rename(&path, noopt_dir.join(format!("{key}.txt"))).is_ok()
            {
                eprintln!("oldwolf earlier driver crash | key={key} stage=retry_noopt");
                continue;
            }
            crashed.insert(key);
        }
        let mut noopt = HashSet::new();
        for entry in fs::read_dir(&noopt_dir)? {
            if let Some((key, _)) = crash_record(&entry?.path())
                && !crashed.contains(&key)
            {
                noopt.insert(key);
            }
        }
        let mut opt = HashSet::new();
        for entry in fs::read_dir(&opt_dir)? {
            if let Some((key, _)) = crash_record(&entry?.path())
                && !crashed.contains(&key)
            {
                opt.insert(key);
            }
        }
        for entry in fs::read_dir(root)? {
            let entry = entry?;
            if !entry.file_type()?.is_dir()
                || !entry.file_name().to_string_lossy().starts_with("run-")
            {
                continue;
            }
            let path = entry.path();
            let Ok(owner) = OpenOptions::new()
                .read(true)
                .write(true)
                .open(path.join("owner.lock"))
            else {
                continue;
            };
            if owner.try_lock().is_err() {
                continue;
            }
            for marker in fs::read_dir(&path)? {
                let marker = marker?.path();
                if marker.extension().is_some_and(|ext| ext == "pending") {
                    fs::remove_file(&marker)?;
                    continue;
                }
                if marker.extension().is_none_or(|ext| ext != "crash") {
                    continue;
                }
                if let Some((key, crashed_with_noopt)) = crash_record(&marker) {
                    let opt_file = opt_dir.join(format!("{key}.txt"));
                    if crashed.contains(&key) || opt.contains(&key) && crashed_with_noopt {
                        fs::remove_file(&marker)?;
                    } else if opt.contains(&key) {
                        // With optimization too. The first record is the one that
                        // is kept: it says that nothing is left to try.
                        let saved = quarantine.join(format!("{key}.txt"));
                        fs::rename(&opt_file, &saved)
                            .with_context(|| format!("quarantine crashed pipeline {key}"))?;
                        fs::remove_file(&marker)?;
                        eprintln!(
                            "oldwolf recovered driver crash | key={key} stage=quarantined | {}",
                            saved.display()
                        );
                        opt.remove(&key);
                        crashed.insert(key);
                    } else if retry_noopt && crashed_with_noopt && !noopt.contains(&key) {
                        fs::rename(&marker, &opt_file)
                            .with_context(|| format!("stage optimized retry for pipeline {key}"))?;
                        eprintln!(
                            "oldwolf recovered driver crash | key={key} stage=retry_opt | {}",
                            opt_file.display()
                        );
                        opt.insert(key);
                    } else if !retry_noopt || crashed_with_noopt || noopt.contains(&key) {
                        let saved = quarantine.join(format!("{key}.txt"));
                        if !saved.exists() {
                            // Rename within the journal volume: a second process
                            // always sees either the original or the quarantine.
                            fs::rename(&marker, &saved)
                                .with_context(|| format!("quarantine crashed pipeline {key}"))?;
                            eprintln!(
                                "oldwolf recovered driver crash | key={key} stage=quarantined | {}",
                                saved.display()
                            );
                        } else {
                            fs::remove_file(&marker)?;
                        }
                        let stale_noopt = noopt_dir.join(format!("{key}.txt"));
                        if stale_noopt.exists() {
                            let _ = fs::remove_file(&stale_noopt);
                        }
                        noopt.remove(&key);
                        crashed.insert(key);
                    } else {
                        let retry_file = noopt_dir.join(format!("{key}.txt"));
                        if !retry_file.exists() {
                            fs::rename(&marker, &retry_file)
                                .with_context(|| format!("stage noopt retry for pipeline {key}"))?;
                            eprintln!(
                                "oldwolf recovered driver crash | key={key} stage=retry_noopt | {}",
                                retry_file.display()
                            );
                        } else {
                            fs::remove_file(&marker)?;
                        }
                        noopt.insert(key);
                    }
                } else {
                    fs::remove_file(&marker)?;
                }
            }
        }
        let run = tempfile::Builder::new()
            .prefix("run-")
            .tempdir_in(root)?
            .keep();
        let owner = OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .open(run.join("owner.lock"))?;
        owner.try_lock().context("lock own pipeline journal")?;
        Ok(Self {
            _owner: owner,
            run,
            noopt,
            opt,
            crashed,
            logged: Mutex::default(),
        })
    }

    fn is_quarantined(&self, key: Key) -> bool {
        if self.crashed.contains(&key) {
            if self
                .logged
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(key)
            {
                eprintln!(
                    "oldwolf pipeline skipped | key={key} unhandled driver exception | {}",
                    self.run
                        .parent()
                        .unwrap_or(&self.run)
                        .join("crashed")
                        .display()
                );
            }
            return true;
        }
        false
    }

    fn needs_noopt(&self, key: Key) -> bool {
        !self.crashed.contains(&key) && self.noopt.contains(&key)
    }

    fn needs_opt(&self, key: Key) -> bool {
        !self.crashed.contains(&key) && self.opt.contains(&key)
    }

    fn prepare_attempt(
        &self,
        key: Key,
        label: &str,
        flags: vk::PipelineCreateFlags,
    ) -> Result<(Pending, vk::PipelineCreateFlags)> {
        if self.is_quarantined(key) {
            bail!("{QUARANTINED}{key}");
        }
        let effective = if self.needs_noopt(key) {
            flags | vk::PipelineCreateFlags::DISABLE_OPTIMIZATION
        } else if self.needs_opt(key) {
            flags & !vk::PipelineCreateFlags::DISABLE_OPTIMIZATION
        } else {
            flags
        };
        let path = self.run.join(format!(
            "{}.pending",
            SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        write_marker(&path, key, label, effective)?;
        Ok((
            Pending {
                crash: path.with_extension("crash"),
                path,
                key,
                noopt: effective.contains(vk::PipelineCreateFlags::DISABLE_OPTIMIZATION),
                crash_recorded: Cell::new(false),
            },
            effective,
        ))
    }
}

/// SAFETY: live device, pipeline cache and create info follow Vulkan rules.
pub(crate) unsafe fn graphics(
    device: &ash::Device,
    cache: vk::PipelineCache,
    key: Key,
    label: &str,
    info: &vk::GraphicsPipelineCreateInfo<'_>,
) -> Result<(vk::Result, vk::Pipeline)> {
    let (pending, effective_flags) = begin_with_flags(key, label, info.flags)?;
    let adjusted;
    let info = if effective_flags != info.flags {
        adjusted = vk::GraphicsPipelineCreateInfo {
            flags: effective_flags,
            ..*info
        };
        &adjusted
    } else {
        info
    };
    let _making = crate::status::Making::pipeline(effective_flags);
    let call = DriverCall::enter(pending.as_ref());
    let mut pipeline = vk::Pipeline::null();
    let result = unsafe {
        (device.fp_v1_0().create_graphics_pipelines)(
            device.handle(),
            cache,
            1,
            info,
            std::ptr::null(),
            &mut pipeline,
        )
    };
    drop(call);
    Ok((result, pipeline))
}

/// SAFETY: live device, pipeline cache and create info follow Vulkan rules.
pub(crate) unsafe fn compute(
    device: &ash::Device,
    cache: vk::PipelineCache,
    key: Key,
    label: &str,
    info: &vk::ComputePipelineCreateInfo<'_>,
) -> Result<(vk::Result, vk::Pipeline)> {
    let (pending, effective_flags) = begin_with_flags(key, label, info.flags)?;
    let adjusted;
    let info = if effective_flags != info.flags {
        adjusted = vk::ComputePipelineCreateInfo {
            flags: effective_flags,
            ..*info
        };
        &adjusted
    } else {
        info
    };
    let _making = crate::status::Making::pipeline(effective_flags);
    let call = DriverCall::enter(pending.as_ref());
    let mut pipeline = vk::Pipeline::null();
    let result = unsafe {
        (device.fp_v1_0().create_compute_pipelines)(
            device.handle(),
            cache,
            1,
            info,
            std::ptr::null(),
            &mut pipeline,
        )
    };
    drop(call);
    Ok((result, pipeline))
}

/// SAFETY: a non-null returned handle belongs to this device.
pub(crate) unsafe fn pipeline_result(
    device: &ash::Device,
    (result, pipeline): (vk::Result, vk::Pipeline),
) -> std::result::Result<vk::Pipeline, vk::Result> {
    if result == vk::Result::SUCCESS && pipeline != vk::Pipeline::null() {
        return Ok(pipeline);
    }
    if pipeline != vk::Pipeline::null() {
        unsafe { device.destroy_pipeline(pipeline, None) };
    }
    Err(if result == vk::Result::SUCCESS {
        vk::Result::ERROR_UNKNOWN
    } else {
        result
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orphaned_pending_markers_do_not_quarantine() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let run = temp.path().join("run-stopped");
        let quarantine = temp.path().join("crashed");
        fs::create_dir(&run)?;
        fs::create_dir(&quarantine)?;
        File::create(run.join("owner.lock"))?;
        let key = blake3::hash(b"interrupted");
        let pending = run.join("0.pending");
        write_marker(&pending, key, "compute", vk::PipelineCreateFlags::empty())?;
        fs::copy(&pending, quarantine.join(format!("{key}.txt")))?;

        let journal = Journal::open(temp.path())?;
        assert!(journal.crashed.is_empty());
        assert!(!pending.exists());
        Ok(())
    }

    #[test]
    fn confirmed_driver_fault_recovers_even_if_pending_marker_is_missing() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let run = temp.path().join("run-faulted");
        fs::create_dir(&run)?;
        File::create(run.join("owner.lock"))?;
        let driver = blake3::hash(b"driver");
        let loader = blake3::hash(b"loader");
        fs::write(run.join("0.crash"), format!("{CRASH_HEADER} {driver}\namdvlk64.dll+0x321 0xc0000005\n"))?;
        fs::write(run.join("1.crash"), format!("{CRASH_HEADER} {loader}\nvulkan-1.dll+0x123 0xc0000005\n"))?;

        // With retry disabled (OLDWOLF_PIPELINE_NOOPT_RETRY=0), first driver fault quarantines at once.
        let journal = Journal::open_with_retry(temp.path(), false)?;
        assert_eq!(journal.crashed, HashSet::from([driver]));
        drop(journal);
        assert_eq!(Journal::open_with_retry(temp.path(), false)?.crashed, HashSet::from([driver]));
        Ok(())
    }

    #[test]
    fn first_crash_retries_once_without_optimization_then_skips_without_loop() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let key = blake3::hash(b"rx5700xt-ground-shader");

        // Attempt 1: normal (optimized) compile crashes inside the AMD driver.
        let j1 = Journal::open_with_retry(temp.path(), true)?;
        assert!(!j1.is_quarantined(key));
        assert!(!j1.needs_noopt(key));
        let (p1, flags1) = j1.prepare_attempt(key, "graphics", vk::PipelineCreateFlags::empty())?;
        assert!(!flags1.contains(vk::PipelineCreateFlags::DISABLE_OPTIMIZATION));
        assert!(!p1.noopt);
        // Simulate abrupt driver crash: crash file left behind, Pending never dropped cleanly.
        fs::write(&p1.crash, format!("{CRASH_HEADER} {key}\namdvlk64.dll+0x321 0xc0000005\n"))?;
        std::mem::forget(p1);
        drop(j1);
        assert!(has_new_fault(temp.path()), "first crash must signal worker restart");

        // Attempt 2: journal stages key for ONE unoptimized retry (not quarantined yet).
        let j2 = Journal::open_with_retry(temp.path(), true)?;
        assert!(!j2.is_quarantined(key), "must not skip before trying DISABLE_OPTIMIZATION");
        assert!(j2.needs_noopt(key), "must request DISABLE_OPTIMIZATION on second attempt");
        let (p2, flags2) = j2.prepare_attempt(key, "graphics", vk::PipelineCreateFlags::empty())?;
        assert!(flags2.contains(vk::PipelineCreateFlags::DISABLE_OPTIMIZATION));
        assert!(p2.noopt);
        // Cache probes also inherit DISABLE_OPTIMIZATION so runtime hits the unoptimized entry.
        let (p2_probe, probe_flags) = j2.prepare_attempt(
            key,
            "graphics",
            vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED,
        )?;
        assert!(probe_flags.contains(vk::PipelineCreateFlags::DISABLE_OPTIMIZATION));
        assert!(probe_flags.contains(vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED));
        drop(p2_probe);
        // Simulate second crash even with DISABLE_OPTIMIZATION.
        fs::write(&p2.crash, format!("{CRASH_HEADER} {key} noopt\namdvlk64.dll+0x654 0xc0000005\n"))?;
        std::mem::forget(p2);
        drop(j2);
        assert!(has_new_fault(temp.path()), "second crash must signal final quarantine recovery");

        // Attempt 3: permanently quarantined, skipped, and no infinite loop.
        let j3 = Journal::open_with_retry(temp.path(), true)?;
        assert!(j3.is_quarantined(key));
        assert!(!j3.needs_noopt(key));
        assert!(!temp.path().join("noopt").join(format!("{key}.txt")).exists());
        assert!(temp.path().join("crashed").join(format!("{key}.txt")).exists());
        let err = j3.prepare_attempt(key, "graphics", vk::PipelineCreateFlags::empty()).unwrap_err();
        assert!(is_quarantined_error(&err), "quarantined pipeline must be skipped: {err:#}");
        drop(j3);
        assert!(!has_new_fault(temp.path()), "no further fault -> no infinite restart loop");
        Ok(())
    }

    #[test]
    fn a_first_crash_without_optimization_gets_one_try_with_it() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let key = blake3::hash(b"a-very-large-one");
        let fast = vk::PipelineCreateFlags::DISABLE_OPTIMIZATION;
        let crash = |journal: Journal, how: &str| -> Result<()> {
            let (tried, flags) = journal.prepare_attempt(key, "graphics", fast)?;
            assert_eq!((flags.contains(fast), tried.noopt), (!how.is_empty(), !how.is_empty()));
            fs::write(&tried.crash, format!("{CRASH_HEADER} {key}{how}\namdvlk64.dll+0x24c1948 0xc0000005\n"))?;
            std::mem::forget(tried);
            Ok(())
        };
        crash(Journal::open_with_retry(temp.path(), true)?, " noopt")?;
        assert!(has_new_fault(temp.path()));

        // One that works stays with the build that works.
        for _ in 0..2 {
            let second = Journal::open_with_retry(temp.path(), true)?;
            assert!(!second.is_quarantined(key) && second.needs_opt(key) && !second.needs_noopt(key));
            let (_, flags) = second.prepare_attempt(key, "graphics", fast)?;
            assert!(!flags.contains(fast));
        }
        assert!(!has_new_fault(temp.path()));

        // One that crashes again is left out, at every later start too.
        crash(Journal::open_with_retry(temp.path(), true)?, "")?;
        for _ in 0..3 {
            let later = Journal::open_with_retry(temp.path(), true)?;
            assert!(later.is_quarantined(key) && !later.needs_opt(key) && !later.needs_noopt(key));
        }
        assert!(!has_new_fault(temp.path()));
        Ok(())
    }

    #[test]
    fn a_pipeline_an_older_version_set_aside_gets_its_one_try() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let key = blake3::hash(b"set-aside-by-0.1.4");
        let saved = temp.path().join("crashed").join(format!("{key}.txt"));
        fs::create_dir_all(temp.path().join("crashed"))?;
        fs::write(&saved, format!("{CRASH_HEADER} {key}\namdvlk64.dll+0x321 0xc0000005\n"))?;

        assert!(Journal::open_with_retry(temp.path(), false)?.is_quarantined(key), "switch off: as before");
        let second = Journal::open_with_retry(temp.path(), true)?;
        assert!(!second.is_quarantined(key) && second.needs_noopt(key));
        let (tried, _) = second.prepare_attempt(key, "graphics", vk::PipelineCreateFlags::empty())?;
        fs::write(&tried.crash, format!("{CRASH_HEADER} {key} noopt\namdvlk64.dll+0x321 0xc0000005\n"))?;
        std::mem::forget(tried);
        drop(second);
        for _ in 0..2 {
            let later = Journal::open_with_retry(temp.path(), true)?;
            assert!(later.is_quarantined(key) && !later.needs_noopt(key), "one try, not one each start");
        }
        Ok(())
    }

    #[test]
    fn successful_noopt_retry_persists_for_in_game_runtime() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let key = blake3::hash(b"rx5700xt-ground-fixed-by-noopt");

        // Precompile run 1 crashes on optimized build.
        let j1 = Journal::open_with_retry(temp.path(), true)?;
        let (p1, _) = j1.prepare_attempt(key, "graphics", vk::PipelineCreateFlags::empty())?;
        fs::write(&p1.crash, format!("{CRASH_HEADER} {key}\namdvlk64.dll+0x111 0xc0000005\n"))?;
        std::mem::forget(p1);
        drop(j1);

        // Precompile run 2 retries with DISABLE_OPTIMIZATION and succeeds (Pending dropped cleanly).
        let j2 = Journal::open_with_retry(temp.path(), true)?;
        assert!(j2.needs_noopt(key));
        let (p2, flags2) = j2.prepare_attempt(key, "graphics", vk::PipelineCreateFlags::empty())?;
        assert!(flags2.contains(vk::PipelineCreateFlags::DISABLE_OPTIMIZATION));
        drop(p2);
        drop(j2);
        assert!(!has_new_fault(temp.path()));

        // In-game runtime run 3 opens the same journal and still uses DISABLE_OPTIMIZATION.
        let runtime = Journal::open_with_retry(temp.path(), true)?;
        assert!(!runtime.is_quarantined(key));
        assert!(runtime.needs_noopt(key));
        let (p3, flags3) = runtime.prepare_attempt(key, "graphics", vk::PipelineCreateFlags::empty())?;
        assert!(flags3.contains(vk::PipelineCreateFlags::DISABLE_OPTIMIZATION));
        drop(p3);
        Ok(())
    }
}
