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
static SEQUENCE: AtomicU64 = AtomicU64::new(0);

struct Journal {
    _owner: File,
    run: PathBuf,
    crashed: HashSet<Key>,
    logged: Mutex<HashSet<Key>>,
}

// The pending marker identifies the work in progress. Only the unhandled
// exception filter can leave a crash marker that a later process quarantines.
struct Pending {
    path: PathBuf,
    crash: PathBuf,
    key: Key,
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
        if let Ok(mut file) = OpenOptions::new().write(true).create_new(true).open(&pending.crash)
            && writeln!(file, "{CRASH_HEADER} {}\n{location} {:#010x}", pending.key, code as u32).is_ok()
        {
            let _ = file.sync_all();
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
    let journal = journal()?;
    if journal.crashed.contains(&key) {
        if journal
            .logged
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key)
        {
            eprintln!(
                "oldwolf pipeline skipped | key={key} unhandled driver exception | {}",
                journal
                    .run
                    .parent()
                    .unwrap_or(&journal.run)
                    .join("crashed")
                    .display()
            );
        }
        return Ok(true);
    }
    Ok(false)
}

pub(crate) fn is_quarantined_error(error: &anyhow::Error) -> bool {
    error
        .chain()
        .any(|cause| cause.to_string().starts_with(QUARANTINED))
}

fn begin(key: Key, label: &str, flags: vk::PipelineCreateFlags) -> Result<Option<Pending>> {
    if !enabled() {
        return Ok(None);
    }
    if quarantined(key)? {
        bail!("{QUARANTINED}{key}");
    }
    let path = journal()?.run.join(format!(
        "{}.pending",
        SEQUENCE.fetch_add(1, Ordering::Relaxed)
    ));
    write_marker(&path, key, label, flags)?;
    Ok(Some(Pending {
        crash: path.with_extension("crash"),
        path,
        key,
        crash_recorded: Cell::new(false),
    }))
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
            && crash_key(&f.path()).is_some_and(|k| !root.join("crashed").join(format!("{k}.txt")).exists()))
}

fn crash_key(path: &Path) -> Option<Key> {
    let contents = fs::read_to_string(path).ok()?;
    let mut lines = contents.lines();
    let mut header = lines.next()?.split_ascii_whitespace();
    if header.next()? != CRASH_HEADER || !contents.ends_with('\n') {
        return None;
    }
    let key = Key::from_hex(header.next()?).ok()?;
    let (location, code) = lines.next()?.split_once(' ')?;
    let (module, offset) = location.split_once('+')?;
    usize::from_str_radix(offset.strip_prefix("0x")?, 16).ok()?;
    let code = u32::from_str_radix(code.strip_prefix("0x")?, 16).ok()?;
    (header.next().is_none() && lines.next().is_none() && is_driver(module) && is_hardware_fault(code))
        .then_some(key)
}

impl Journal {
    fn open(root: &Path) -> Result<Self> {
        let quarantine = root.join("crashed");
        fs::create_dir_all(&quarantine)
            .with_context(|| format!("create {}", quarantine.display()))?;
        let mut crashed = HashSet::new();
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
                if let Some(key) = crash_key(&marker) {
                    let saved = quarantine.join(format!("{key}.txt"));
                    if !saved.exists() {
                        // Rename within the journal volume: a second process
                        // always sees either the original or the quarantine.
                        fs::rename(&marker, &saved)
                            .with_context(|| format!("quarantine crashed pipeline {key}"))?;
                        eprintln!(
                            "oldwolf recovered driver crash | key={key} | {}",
                            saved.display()
                        );
                    } else {
                        fs::remove_file(&marker)?;
                    }
                    crashed.insert(key);
                } else {
                    fs::remove_file(&marker)?;
                }
            }
        }
        for entry in fs::read_dir(&quarantine)? {
            if let Some(key) = crash_key(&entry?.path()) {
                crashed.insert(key);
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
            crashed,
            logged: Mutex::default(),
        })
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
    let pending = begin(key, label, info.flags)?;
    let _making = crate::status::Making::pipeline(info.flags);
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
    let pending = begin(key, label, info.flags)?;
    let _making = crate::status::Making::pipeline(info.flags);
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

        let journal = Journal::open(temp.path())?;
        assert_eq!(journal.crashed, HashSet::from([driver]));
        drop(journal);
        assert_eq!(Journal::open(temp.path())?.crashed, HashSet::from([driver]));
        Ok(())
    }
}
