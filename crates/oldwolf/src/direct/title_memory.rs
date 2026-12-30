//! Checks for title-address writes. Resource bounds and mapping lifetimes
//! are independent: mapped memory can belong to a different title object.

use std::{
    collections::BTreeSet,
    sync::{Mutex, OnceLock},
};

use crate::guest::{AddressLease, GuestRangeKind, classify_guest_range};

use super::Resource;

macro_rules! switch {
    ($name:ident, $env:literal) => {
        pub(super) fn $name() -> bool {
            static ON: OnceLock<bool> = OnceLock::new();
            *ON.get_or_init(|| std::env::var_os($env).is_none_or(|v| v != "0"))
        }
    };
}

switch!(cpu_ranges, "OLDWOLF_CHECK_CPU_WRITE_RANGES");
switch!(query_ranges, "OLDWOLF_CHECK_QUERY_DESTINATIONS");
switch!(buffer_ranges, "OLDWOLF_CHECK_GPU_DESTINATIONS");
switch!(mapping_lock, "OLDWOLF_SERIALIZE_TITLE_MAPPINGS");
switch!(root_ranges, "OLDWOLF_CHECK_ROOT_UAV_RANGES");
switch!(retain_heaps, "OLDWOLF_RETAIN_BOUND_HEAPS");
switch!(
    share_address_images,
    "OLDWOLF_SHARE_WRITABLE_ADDRESS_IMAGES"
);
switch!(publish_unmap, "OLDWOLF_PUBLISH_GUEST_UNMAP");
switch!(readback_producer, "OLDWOLF_READBACK_REQUIRE_PRODUCER");
switch!(alias_copy, "OLDWOLF_STAGE_PHYSICAL_ALIAS_COPIES");

pub(super) fn refused(path: &'static str, address: u64, bytes: u64, reason: &str) {
    static SEEN: Mutex<BTreeSet<&'static str>> = Mutex::new(BTreeSet::new());
    if SEEN.lock().unwrap_or_else(|e| e.into_inner()).insert(path) {
        eprintln!(
            "oldwolf memory write refused | {path} address={address:#x} bytes={bytes:#x} reason={reason}"
        );
    }
}

pub(super) fn access(address: u64, bytes: u64, write: bool) -> bool {
    match classify_guest_range(address, bytes) {
        GuestRangeKind::LiveXMem | GuestRangeKind::HostCommitted => true,
        GuestRangeKind::HostReadOnly => !write,
        _ => false,
    }
}

/// For what the GPU does in place: every byte in a live view. How the CPU may
/// touch the pages says nothing about the GPU, on the console as here, and
/// asking Windows took a seventh of the recorders' time (run core2-11).
/// `OLDWOLF_CORE2_ASK_PAGES=1` asks as before.
pub(super) fn gpu_access(address: u64, bytes: u64, write: bool) -> bool {
    static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ASK.get_or_init(|| std::env::var_os("OLDWOLF_CORE2_ASK_PAGES").is_some_and(|v| v == "1")) {
        return cpu_access(address, bytes, write);
    }
    access(address, bytes, write)
}

pub(crate) fn cpu_access(address: u64, bytes: u64, write: bool) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE, PAGE_EXECUTE_READWRITE,
        PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOACCESS, PAGE_READWRITE, PAGE_WRITECOPY,
        VirtualQuery,
    };
    if !access(address, bytes, write) {
        return false;
    }
    let Some(end) = address.checked_add(bytes) else {
        return false;
    };
    let mut at = address;
    while at < end {
        let mut page = MEMORY_BASIC_INFORMATION::default();
        let got = unsafe { VirtualQuery(at as *const _, &mut page, size_of_val(&page)) };
        let next = (page.BaseAddress.addr() as u64).saturating_add(page.RegionSize as u64);
        if got != 0 && page.Protect == PAGE_NOACCESS && crate::guest::core_memory::hot::own::holds(at as usize) {
            // Ours for now: the first touch opens it.
            at = next.min((at + 1).next_multiple_of(crate::guest::core_memory::SPARSE_PAGE as u64));
            continue;
        }
        if got == 0
            || page.State != MEM_COMMIT
            || next <= at
            || page.Protect == 0
            || page.Protect & (PAGE_GUARD | PAGE_NOACCESS | PAGE_EXECUTE) != 0
            || (write
                && page.Protect
                    & (PAGE_READWRITE
                        | PAGE_WRITECOPY
                        | PAGE_EXECUTE_READWRITE
                        | PAGE_EXECUTE_WRITECOPY)
                    == 0
                && !(page.Protect == windows_sys::Win32::System::Memory::PAGE_READONLY
                    && (crate::copy_backing::write_watch::protected_by_us(at)
                        || crate::guest::core_memory::hot::opens(at as usize))))
        {
            return false;
        }
        at = if write && page.Protect == windows_sys::Win32::System::Memory::PAGE_READONLY {
            next.min((at + 1).next_multiple_of(4096))
        } else {
            next
        };
    }
    true
}

pub(super) fn authorize_cpu(
    path: &'static str,
    address: u64,
    bytes: u64,
    lease: Option<AddressLease>,
    write: bool,
) -> bool {
    if lease.is_none_or(AddressLease::unchanged) && cpu_access(address, bytes, write) {
        return true;
    }
    refused(
        path,
        address,
        bytes,
        "CPU mapping changed or access is forbidden",
    );
    false
}

pub(super) fn authorize(
    path: &'static str,
    address: u64,
    bytes: u64,
    lease: Option<AddressLease>,
    write: bool,
) -> bool {
    let why = if lease.is_some_and(|lease| !lease.unchanged()) {
        "mapping changed after recording"
    } else if !access(address, bytes, write) {
        "range is unmapped, incomplete, or protected"
    } else {
        return true;
    };
    refused(path, address, bytes, why);
    false
}

pub(super) fn buffer(
    path: &'static str,
    resource: &Resource,
    offset: u64,
    bytes: u64,
    lease: Option<AddressLease>,
    write: bool,
) -> bool {
    if !buffer_ranges() {
        return true;
    }
    if !resource
        .buffer_size()
        .is_some_and(|size| bytes != 0 && offset.checked_add(bytes).is_some_and(|end| end <= size))
    {
        refused(
            path,
            resource.guest_address().unwrap_or(0),
            bytes,
            "outside resource",
        );
        return false;
    }
    resource
        .guest_address()
        .is_none_or(|base| authorize(path, base + offset, bytes, lease, write))
}

/// Process repaint and liveness messages only on the window's owning thread.
/// Do not dispatch queued title input or resize handlers from a PSO wait.
pub(crate) fn service_window_paint() -> bool {
    use windows_sys::Win32::{
        Graphics::Gdi::ValidateRect,
        System::Threading::GetCurrentThreadId,
        UI::WindowsAndMessaging::{
            GetWindowThreadProcessId, MSG, PM_NOREMOVE, PM_QS_PAINT, PM_REMOVE, PeekMessageW, WM_PAINT,
        },
    };
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("OLDWOLF_PSO_WINDOW_PAINT").is_none_or(|v| v != "0")) {
        return false;
    }
    let Some(hwnd) = victory_hle::oldwolf_graphics::title_window() else {
        return false;
    };
    let hwnd = hwnd as windows_sys::Win32::Foundation::HWND;
    unsafe {
        if GetWindowThreadProcessId(hwnd, std::ptr::null_mut()) != GetCurrentThreadId() {
            return false;
        }
        thread_local! {
            static PUMPING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        }
        if PUMPING.replace(true) {
            return false;
        }
        let mut message = MSG::default();
        // Let USER service synchronous sends and observe an unrestricted
        // queue poll. Keep posted title input and WM_QUIT for the title.
        if crate::title::window_wait::enabled() {
            PeekMessageW(&mut message, std::ptr::null_mut(), 0, 0, PM_NOREMOVE);
        }
        if PeekMessageW(
            &mut message,
            hwnd,
            WM_PAINT,
            WM_PAINT,
            PM_REMOVE | PM_QS_PAINT,
        ) != 0
            && message.message == WM_PAINT
        {
            ValidateRect(hwnd, std::ptr::null());
        }
        PUMPING.set(false);
    }
    true
}
