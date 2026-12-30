//! The process's own log lines.
//!
//! Every thread of the runtime prints to one stderr, and the standard
//! library sends each piece of a line to the file by itself, holding a lock.
//! Two things made that stop the title for whole frames: a launcher that
//! opens the log with write-through (PowerShell's `Start-Process` does: 535
//! us a write here, 3.5 without), and lines of dozens of pieces. So a line
//! is made first and written once, and the files are opened again without
//! write-through. What is written still survives a crash of the process.

use std::{cell::Cell, fmt::Write as _, io::Write as _};

thread_local! {
    static LINE: Cell<String> = const { Cell::new(String::new()) };
}

/// `eprintln!` of this crate.
#[cfg_attr(test, allow(dead_code))]
pub(crate) fn line(text: std::fmt::Arguments<'_>) {
    // Taken, not borrowed: printing may print.
    let mut line = LINE.try_with(Cell::take).unwrap_or_default();
    line.clear();
    let _ = line.write_fmt(text);
    line.push('\n');
    let _ = std::io::stderr().write_all(line.as_bytes());
    if line.capacity() <= 64 << 10 {
        let _ = LINE.try_with(|slot| slot.set(line));
    }
}

/// Opens stdout and stderr again when they are files, for appending and
/// without write-through. `OLDWOLF_LOG_THROUGH=1` leaves them as they came.
#[cfg(windows)]
pub(crate) fn reopen() {
    use windows_sys::Win32::{
        Foundation::{HANDLE, INVALID_HANDLE_VALUE},
        System::Console::{GetStdHandle, STD_ERROR_HANDLE, STD_OUTPUT_HANDLE, SetStdHandle},
    };
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetFileType(file: HANDLE) -> u32;
        fn ReOpenFile(file: HANDLE, access: u32, share: u32, flags: u32) -> HANDLE;
    }
    const DISK: u32 = 1;
    /// `FILE_APPEND_DATA | FILE_READ_ATTRIBUTES | SYNCHRONIZE`.
    const APPEND: u32 = 0x4 | 0x80 | 0x10_0000;
    const SHARE_ALL: u32 = 7;
    if std::env::var_os("OLDWOLF_LOG_THROUGH").is_some_and(|v| v == "1") {
        return;
    }
    for which in [STD_ERROR_HANDLE, STD_OUTPUT_HANDLE] {
        // SAFETY: handles of this process; the old one stays open, because
        // others may have taken its value.
        unsafe {
            let old = GetStdHandle(which);
            if old.is_null() || old == INVALID_HANDLE_VALUE || GetFileType(old) != DISK {
                continue;
            }
            let new = ReOpenFile(old, APPEND, SHARE_ALL, 0);
            if new != INVALID_HANDLE_VALUE && !new.is_null() {
                SetStdHandle(which, new);
            }
        }
    }
}
