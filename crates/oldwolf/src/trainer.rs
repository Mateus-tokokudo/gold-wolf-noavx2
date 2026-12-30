// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from Keel62155/VIctoryTrainer (GPL-3.0-or-later); ScriptHook VI by modpapi

//! The test trainer (`OLDWOLF_TRAINER=1`, off): teleport, time, weather, cars.
//! It is a local install; ours is only the start. F4 is its menu then, not the
//! HUD's ([`on`]).

use std::ffi::c_void;
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

static RUNS: AtomicBool = AtomicBool::new(false);

/// `(user, kind, xywh, rgba, scale, align, font, text, length)`, see `shvi_overlay_items` of the core.
type Item = unsafe extern "C" fn(*mut c_void, i32, *const f32, u32, f32, i32, i32, *const u8, usize);
type Items = unsafe extern "C" fn(Item, *mut c_void);
/// The core's list of what its menu draws; it can draw by itself only on D3D12.
static ITEMS: OnceLock<Items> = OnceLock::new();

const SUPPORTED_TIMESTAMP: u32 = 1_794_606_036;
const DLL_LOAD_DIR_AND_DEFAULT_DIRS: u32 = 0x1100;

#[repr(C)]
struct TitleInfo {
    struct_size: u32,
    version: u32,
    image_base: *mut c_void,
    image_size: u64,
    exe_path: *const u16,
}

const _: () = assert!(std::mem::size_of::<TitleInfo>() == 32);
type HostedStart = unsafe extern "C" fn(*const TitleInfo) -> i32;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryExW(path: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    fn FreeLibrary(module: *mut c_void) -> i32;
}

fn folder() -> std::io::Result<PathBuf> {
    if let Some(dir) = std::env::var_os("OLDWOLF_TRAINER_DIR").filter(|v| !v.is_empty()) {
        return PathBuf::from(dir).canonicalize();
    }
    let local = std::env::var_os("LOCALAPPDATA").ok_or(std::io::ErrorKind::NotFound)?;
    PathBuf::from(local).join("OldWolf").join("trainer").canonicalize()
}

fn wide(path: &Path) -> Vec<u16> {
    path.as_os_str().encode_wide().chain([0]).collect()
}

/// Asked for, and the core took the start.
pub(crate) fn on() -> bool {
    RUNS.load(Relaxed)
}

pub(crate) struct Text<'a> {
    pub text: &'a str,
    /// Height of the line, a part of the window's height.
    pub height: f32,
    /// 0 left, 1 centre, 2 right of `at[0]`.
    pub align: i32,
    pub bold: bool,
}

/// What the trainer's menu shows now, in its order: place and size as parts of
/// the window, colour as `r << 24 | g << 16 | b << 8 | a`, and the text if it is one.
pub(crate) fn each_item<F: FnMut([f32; 4], u32, Option<Text>)>(mut each: F) {
    unsafe extern "C" fn item<F: FnMut([f32; 4], u32, Option<Text>)>(
        user: *mut c_void,
        kind: i32,
        at: *const f32,
        rgba: u32,
        height: f32,
        align: i32,
        font: i32,
        text: *const u8,
        length: usize,
    ) {
        // SAFETY: `user` is the `each` of the call below; the core hands four floats and `length` bytes.
        let (each, at, text) =
            unsafe { (&mut *user.cast::<F>(), *at.cast::<[f32; 4]>(), std::slice::from_raw_parts(text, length)) };
        let text = (kind == 1).then(|| Text { text: std::str::from_utf8(text).unwrap_or("?"), height, align, bold: font != 0 });
        each(at, rgba, text);
    }
    if let Some(items) = ITEMS.get() {
        // SAFETY: the core calls `item` during this call only, on this thread.
        unsafe { items(item::<F>, (&raw mut each).cast()) };
    }
}

/// Start the locally installed trainer core once the supported image is mapped
/// and bound, before the title runs. When disabled, perform no filesystem work.
pub(crate) fn start(title_dir: &Path, base: usize, size: u64, timestamp: u32) {
    if std::env::var_os("OLDWOLF_TRAINER").as_deref() != Some("1".as_ref()) {
        return;
    }
    if timestamp != SUPPORTED_TIMESTAMP {
        eprintln!("oldwolf trainer | ScriptHook VI skipped: unsupported title timestamp {timestamp}.");
        return;
    }
    let paths = || -> std::io::Result<_> {
        let game = title_dir.canonicalize()?;
        let root = folder()?;
        let shvi = root.join("shvi").canonicalize()?;
        let dll = shvi.join("shvi_core.dll").canonicalize()?;
        if root.starts_with(&game) || !shvi.starts_with(&root) || !dll.starts_with(&shvi) {
            return Err(std::io::Error::other(
                "oldwolf trainer | ScriptHook VI must be outside the game folder",
            ));
        }
        Ok((root, dll))
    };
    let (root, dll) = match paths() {
        Ok(paths) => paths,
        Err(error) => {
            eprintln!("oldwolf trainer | ScriptHook VI skipped: {error}.");
            return;
        }
    };

    // SAFETY: the absolute path is nul-terminated and all loader arguments are valid.
    let module = unsafe {
        LoadLibraryExW(
            wide(&dll).as_ptr(),
            std::ptr::null_mut(),
            DLL_LOAD_DIR_AND_DEFAULT_DIRS,
        )
    };
    if module.is_null() {
        eprintln!(
            "oldwolf trainer | ScriptHook VI could not load the local core: {}.",
            std::io::Error::last_os_error()
        );
        return;
    }
    // SAFETY: this is a live module and the export name is a C string.
    let entry = unsafe { GetProcAddress(module, c"victory_on_title_mapped".as_ptr().cast()) };
    if entry.is_null() {
        // SAFETY: no exported function has been called and this is our loader reference.
        unsafe { FreeLibrary(module) };
        eprintln!("oldwolf trainer | ScriptHook VI skipped: the local core has no hosted startup export.");
        return;
    }

    // The fake title path selects the local shvi directory. Keep it for the
    // life of the process, including any deferred initialization by the core.
    let path = Box::leak(wide(&root.join("game_scarlett_master.exe")).into_boxed_slice());
    let info = TitleInfo {
        struct_size: std::mem::size_of::<TitleInfo>() as u32,
        version: 1,
        image_base: base as *mut c_void,
        image_size: size,
        exe_path: path.as_ptr(),
    };
    // SAFETY: the named export has the published hosted ABI. The caller keeps
    // the bound image mapped throughout execution. Keep the loaded DLL alive
    // because hosted startup may have started a worker or installed callbacks.
    let result = unsafe { std::mem::transmute::<*mut c_void, HostedStart>(entry)(&info) };
    if result == 0 {
        RUNS.store(true, Relaxed);
        // SAFETY: a live module, a C string, and the export has the type `Items`.
        let items = unsafe { GetProcAddress(module, c"shvi_overlay_items".as_ptr().cast()) };
        if items.is_null() {
            eprintln!("oldwolf trainer | this core cannot hand over its menu; keys only.");
        } else {
            let _ = ITEMS.set(unsafe { std::mem::transmute::<*mut c_void, Items>(items) });
        }
        eprintln!(
            "oldwolf trainer | ScriptHook VI accepted hosted startup. See the local shvi.log for initialization."
        );
    } else {
        eprintln!(
            "oldwolf trainer | ScriptHook VI rejected hosted startup with code {result}. Continuing the title."
        );
    }
}
