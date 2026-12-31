//! Keep the title window serviced while its owner waits for GPU work.

use std::{
    sync::{
        Mutex, MutexGuard, OnceLock, TryLockError, mpsc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use victory_loader::{ImportResolver, Provenance, Resolution};
use victory_pe::ImportSymbol;
use windows_sys::Win32::{
    Foundation::{CloseHandle, GetLastError, HANDLE, SetLastError, WAIT_FAILED, WAIT_TIMEOUT},
    System::Diagnostics::Debug::RtlCaptureStackBackTrace,
    System::Threading::{
        CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CreateWaitableTimerExW, GetCurrentThreadId, INFINITE,
        SetWaitableTimer, SleepEx, TIMER_ALL_ACCESS, WaitForMultipleObjectsEx, WaitForSingleObjectEx,
    },
    UI::WindowsAndMessaging::{self as wm, GetWindowThreadProcessId},
};
use windows_sys::core::BOOL;

#[path = "whom.rs"]
mod whom;

const SLICE_MS: u32 = 16;

pub(crate) fn enabled() -> bool {
    crate::copy_backing::enabled()
}

fn owner() -> u32 {
    victory_hle::oldwolf_graphics::title_window().map_or(0, |window| unsafe {
        GetWindowThreadProcessId(window as _, std::ptr::null_mut())
    })
}

/// `OLDWOLF_FAST_WINDOW_LOCK=0` = old path: ask USER for the window thread on
/// every check, and poll a contended lock in 16 ms sleeps on the window thread.
fn fast_window_lock() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_FAST_WINDOW_LOCK").is_none_or(|v| v != "0"))
}

pub(crate) fn on_window_thread() -> bool {
    if !enabled() {
        return false;
    }
    if !fast_window_lock() {
        return owner() == unsafe { GetCurrentThreadId() };
    }
    // Every descriptor call asks this; the answer only changes with the window
    // (fps8-01 trace: GetWindowThreadProcessId ~0.5 s CPU / 21 s on 5 threads).
    thread_local! {
        static ME: std::cell::Cell<(usize, bool)> = const { std::cell::Cell::new((0, false)) };
    }
    let Some(window) = victory_hle::oldwolf_graphics::title_window() else {
        return false;
    };
    ME.with(|me| {
        let (cached, on) = me.get();
        if cached == window {
            return on;
        }
        let on = unsafe { GetWindowThreadProcessId(window as _, std::ptr::null_mut()) == GetCurrentThreadId() };
        me.set((window, on));
        on
    })
}

pub(crate) fn offload_window_queue() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    on_window_thread() && *ON.get_or_init(||
        std::env::var_os("OLDWOLF_ASYNC_WINDOW_QUEUE").is_none_or(|v| v != "0"))
}

pub(crate) struct Trace {
    label: &'static str,
    when: Instant,
    announced: bool,
    last_pump: Instant,
    pump_calls: u64,
    max_pump_gap: Duration,
    max_pump_body: Duration,
    max_host_wait: Duration,
}

impl Trace {
    pub(crate) fn new(label: &'static str) -> Self {
        let when = Instant::now();
        Self {
            label, when, announced: false, last_pump: when,
            pump_calls: 0, max_pump_gap: Duration::ZERO,
            max_pump_body: Duration::ZERO, max_host_wait: Duration::ZERO,
        }
    }

    pub(crate) fn pending(&mut self) {
        if !self.announced && enabled() && self.when.elapsed() >= Duration::from_millis(250) {
            self.announced = true;
            self.log("pending");
        }
    }

    pub(crate) fn pump(&mut self) {
        if on_window_thread() {
            let now = Instant::now();
            if crate::direct::service_window_paint() {
                self.max_pump_gap = self.max_pump_gap.max(now - self.last_pump);
                self.last_pump = now;
                self.pump_calls += 1;
                self.max_pump_body = self.max_pump_body.max(now.elapsed());
            }
        }
    }

    fn note_host_wait(&mut self, start: Instant) {
        self.max_host_wait = self.max_host_wait.max(start.elapsed());
    }

    fn log(&self, state: &str) {
        let ms = self.when.elapsed().as_millis();
        let thread = unsafe { GetCurrentThreadId() };
        let owner = owner();
        let line = format!(
            "oldwolf window wait | state={state} op={} ms={ms} thread={thread} window_thread={owner} pump_calls={} max_pump_gap_ms={:.3} max_pump_body_ms={:.3} max_host_wait_ms={:.3}",
            self.label, self.pump_calls,
            self.max_pump_gap.max(if self.pump_calls > 0 { self.last_pump.elapsed() } else { Duration::ZERO }).as_secs_f64() * 1000.0,
            self.max_pump_body.as_secs_f64() * 1000.0,
            self.max_host_wait.as_secs_f64() * 1000.0,
        );
        log_line(thread, owner, line);
    }
}

fn log_line(thread: u32, owner: u32, line: String) {
    if thread == owner {
        static LOGS: OnceLock<Option<mpsc::SyncSender<String>>> = OnceLock::new();
        if let Some(port) = LOGS.get_or_init(|| {
            let (tx, rx) = mpsc::sync_channel::<String>(64);
            std::thread::Builder::new().name("oldwolf-window-log".into()).spawn(move || {
                while let Ok(line) = rx.recv() {
                    eprintln!("{line}");
                }
            }).ok()?;
            Some(tx)
        }) {
            let _ = port.try_send(line);
        }
    } else {
        eprintln!("{line}");
    }
}

impl Drop for Trace {
    fn drop(&mut self) {
        let ms = self.when.elapsed().as_millis();
        if enabled() && ms >= 250 {
            self.log("finished");
        }
    }
}

pub(crate) fn lock<'a, T>(mutex: &'a Mutex<T>, label: &'static str) -> MutexGuard<'a, T> {
    if !on_window_thread() {
        return mutex.lock().unwrap_or_else(|e| e.into_inner());
    }
    match mutex.try_lock() {
        Ok(lock) => return lock,
        Err(TryLockError::Poisoned(poison)) => return poison.into_inner(),
        Err(TryLockError::WouldBlock) => {}
    }
    let mut trace = Trace::new(label);
    let _watchdog = super::watchdog::Wait::fence();
    // Holders keep these locks for tens of microseconds: a 16 ms sleep per try
    // lets the other threads take it again and again (fps8-01: window thread
    // ~0.8 s / 21 s here). Yield first, then sleep 1 ms, pumping each round.
    let fast = fast_window_lock();
    let mut tries = 0u32;
    loop {
        if fast && tries < 64 {
            tries += 1;
            if tries % 16 == 0 {
                trace.pump();
            }
            std::thread::yield_now();
            match mutex.try_lock() {
                Ok(lock) => return lock,
                Err(TryLockError::Poisoned(poison)) => return poison.into_inner(),
                Err(TryLockError::WouldBlock) => continue,
            }
        }
        trace.pending();
        trace.pump();
        let start = Instant::now();
        std::thread::sleep(Duration::from_millis(if fast { 1 } else { u64::from(SLICE_MS) }));
        trace.note_host_wait(start);
        match mutex.try_lock() {
            Ok(lock) => return lock,
            Err(TryLockError::Poisoned(poison)) => return poison.into_inner(),
            Err(TryLockError::WouldBlock) => {}
        }
    }
}

pub(crate) fn keep_pending_fences() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_KEEP_PENDING_FENCES").is_none_or(|v| v != "0"))
}

pub(crate) fn vulkan_fence(
    device: &ash::Device,
    fence: ash::vk::Fence,
) -> Result<(), ash::vk::Result> {
    let mut trace = Trace::new("Vulkan queue fence");
    let total = Duration::from_secs(5);
    if !on_window_thread() {
        return unsafe { device.wait_for_fences(&[fence], true, total.as_nanos() as u64) };
    }
    let start = Instant::now();
    loop {
        let left = total.saturating_sub(start.elapsed());
        let slice = left.min(Duration::from_millis(u64::from(SLICE_MS)));
        let entered = Instant::now();
        let result = unsafe { device.wait_for_fences(&[fence], true, slice.as_nanos() as u64) };
        trace.note_host_wait(entered);
        if result != Err(ash::vk::Result::TIMEOUT) || left.is_zero() {
            return result;
        }
        trace.pending();
        trace.pump();
    }
}

fn trace_wait_objects() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_TRACE_WAIT_OBJECTS").is_none_or(|v| v != "0"))
}

fn describe_wait_object(handle: HANDLE, timeout: u32, alertable: BOOL) {
    use std::ffi::c_void;
    #[repr(C)]
    struct UnicodeString {
        length: u16,
        capacity: u16,
        buffer: *const u16,
    }
    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn NtQueryObject(handle: HANDLE, class: u32, data: *mut c_void, size: u32, written: *mut u32) -> i32;
    }
    let mut data = [0usize; 128];
    let mut stack = [std::ptr::null_mut(); 12];
    let status = unsafe { NtQueryObject(handle, 2, data.as_mut_ptr().cast(), size_of_val(&data) as u32, std::ptr::null_mut()) };
    let kind = if status >= 0 {
        let name = unsafe { &*data.as_ptr().cast::<UnicodeString>() };
        let start = data.as_ptr().addr();
        let name_addr = name.buffer.addr();
        if name_addr >= start && usize::from(name.length) <= start + size_of_val(&data) - name_addr.min(start + size_of_val(&data)) && name.length != 0 {
            String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(name.buffer, usize::from(name.length) / 2) })
        } else {
            "unknown".to_owned()
        }
    } else {
        format!("ntstatus={status:#x}")
    };
    let count = unsafe { RtlCaptureStackBackTrace(1, stack.len() as u32, stack.as_mut_ptr(), std::ptr::null_mut()) };
    let thread = unsafe { GetCurrentThreadId() };
    let fence = if kind == "Event" { crate::fence::describe_event(handle) } else { None };
    log_line(thread, owner(), format!(
        "oldwolf title wait object | thread={thread} handle={handle:p} type={kind} timeout_ms={timeout} alertable={alertable} fence={fence:?} title_base={:#x} stack={:x?}",
        POLL_IMAGE.load(Ordering::Acquire), &stack[..usize::from(count)],
    ));
}

fn wait(timeout: u32, operation: &'static str, object: Option<(HANDLE, BOOL)>, host: impl Fn(u32) -> u32) -> u32 {
    if timeout <= SLICE_MS || !on_window_thread() {
        return host(timeout);
    }
    let start = Instant::now();
    let mut trace = Trace::new(operation);
    let mut whom: Option<whom::Waiting> = None;
    let (result, error) = loop {
        let remaining = if timeout == INFINITE {
            INFINITE
        } else {
            timeout.saturating_sub(start.elapsed().as_millis().min(u128::from(timeout)) as u32)
        };
        let entered = Instant::now();
        let result = host(remaining.min(SLICE_MS));
        let error = unsafe { GetLastError() };
        trace.note_host_wait(entered);
        if result != WAIT_TIMEOUT || remaining <= SLICE_MS {
            break (result, error);
        }
        if !trace.announced && trace.when.elapsed() >= Duration::from_millis(250)
            && trace_wait_objects() && let Some((handle, alertable)) = object
        {
            describe_wait_object(handle, timeout, alertable);
        }
        if let Some((handle, _)) = object && whom::enabled() {
            whom.get_or_insert_with(|| whom::Waiting::on(handle)).lasts(start);
        }
        trace.pending();
        trace.pump();
    };
    if let Some(whom) = whom {
        whom.over(start);
    }
    if trace.announced && trace_wait_objects() && let Some((handle, _)) = object {
        let thread = unsafe { GetCurrentThreadId() };
        log_line(thread, owner(), format!("oldwolf title wait returned | thread={thread} handle={handle:p} result={result:#x} last_error={error} elapsed_ms={}", trace.when.elapsed().as_millis()));
    }
    // Preserve the last error from the host wait across tracing.
    drop(trace);
    unsafe { SetLastError(error) };
    result
}

extern "system" fn single(handle: HANDLE, timeout: u32) -> u32 {
    single_ex(handle, timeout, 0)
}

extern "system" fn single_ex(handle: HANDLE, timeout: u32, alertable: BOOL) -> u32 {
    wait(timeout, "title WaitForSingleObject", Some((handle, alertable)), |ms| unsafe {
        WaitForSingleObjectEx(handle, ms, alertable)
    })
}

extern "system" fn multiple(count: u32, handles: *const HANDLE, all: BOOL, timeout: u32) -> u32 {
    multiple_ex(count, handles, all, timeout, 0)
}

extern "system" fn multiple_ex(
    count: u32,
    handles: *const HANDLE,
    all: BOOL,
    timeout: u32,
    alertable: BOOL,
) -> u32 {
    wait(timeout, "title WaitForMultipleObjects", None, |ms| unsafe {
        WaitForMultipleObjectsEx(count, handles, all, ms, alertable)
    })
}

extern "system" fn sleep(timeout: u32) {
    sleep_ex(timeout, 0);
}

static POLL_IMAGE: AtomicUsize = AtomicUsize::new(0);
const POLL_BACKOFF: usize = 0x4fb0c27;
const POLL_BACKOFF_SLOW: usize = 0x4fb0d93;
const DEFAULT_COMPARE: usize = 0x10a330;

pub(crate) fn poll_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    enabled() && *ENABLED.get_or_init(|| {
        std::env::var_os("OLDWOLF_TIGHT_TITLE_FENCE_WAIT").is_none_or(|v| v != "0")
    })
}

pub(super) fn track_title_poll(image: &victory_loader::LoadedImage, hash: &str) {
    if poll_enabled()
        && hash == "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93"
        && image.info().imports.iter().flat_map(|module| &module.entries).any(|entry| {
            entry.iat_slot_rva == 0x6793b98
                && matches!(&entry.symbol, ImportSymbol::Name { name, .. } if name == "Sleep")
        })
    {
        POLL_IMAGE.store(image.base(), Ordering::Release);
    }
}

// The title tail-jumps through the Sleep import. At that ABI boundary the
// return address and the nonvolatile registers are still from the fence loop.
core::arch::global_asm!(
    ".text",
    ".global oldwolf_title_poll_sleep",
    ".seh_proc oldwolf_title_poll_sleep",
    "oldwolf_title_poll_sleep:",
    "sub rsp, 56",
    ".seh_stackalloc 56",
    ".seh_endprologue",
    "mov rdx, [rsp + 56]",
    "mov r8, rdi",
    "mov r9, rsi",
    "mov [rsp + 32], r12",
    "mov [rsp + 40], r14",
    "call {sleep}",
    "add rsp, 56",
    "ret",
    ".seh_endproc",
    sleep = sym sleep_at_title_poll,
);

unsafe extern "system" {
    fn oldwolf_title_poll_sleep(timeout: u32);
}

#[derive(Clone, Copy)]
struct Poll {
    address: usize,
    expected: u64,
    compare: usize,
    callback_arg: usize,
    start: Instant,
    last: Instant,
    next_pump: Instant,
    next_log: Instant,
    pumps: u64,
    markers_dumped: bool,
}

extern "system" fn sleep_at_title_poll(
    timeout: u32, caller: usize, address: usize, expected: u64, compare: usize, callback_arg: usize,
) {
    let base = POLL_IMAGE.load(Ordering::Acquire);
    let site = caller.wrapping_sub(base);
    if base == 0 || !matches!(site, POLL_BACKOFF | POLL_BACKOFF_SLOW) {
        sleep(timeout);
        return;
    }
    const PUMP: Duration = Duration::from_millis(SLICE_MS as u64);
    const STALL: Duration = Duration::from_millis(100);
    thread_local! {
        static POLL: std::cell::Cell<Option<Poll>> = const { std::cell::Cell::new(None) };
    }
    let now = Instant::now();
    let mut poll = POLL.with(|slot| slot.get()).filter(|poll| {
        (poll.address, poll.expected, poll.compare, poll.callback_arg)
            == (address, expected, compare, callback_arg)
            && now - poll.last < Duration::from_secs(1)
    }).unwrap_or(Poll {
        address, expected, compare, callback_arg,
        start: now, last: now, next_pump: now + PUMP, next_log: now + STALL, pumps: 0,
        markers_dumped: false,
    });
    poll.last = now;
    if now >= poll.next_pump {
        poll.next_pump = now + PUMP;
        // Publish the throttle before USER can reenter the title.
        POLL.with(|slot| slot.set(Some(poll)));
        poll.pumps += u64::from(crate::direct::service_window_paint());
    }
    if now >= poll.next_log {
        poll.next_log = now + Duration::from_secs(2);
        let default = callback_arg == 0 && compare == base + DEFAULT_COMPARE;
        let observed = crate::fence::describe_title_poll(address);
        let (current, producer) = observed.map_or_else(
            || (read_poll_word(address), "unregistered fence word".to_owned()),
            |(value, producer)| (Some(value), producer),
        );
        let comparison = if default { "(current-expected)&0x80000000000000 == 0" } else { "title callback" };
        let thread = unsafe { GetCurrentThreadId() };
        log_line(thread, owner(), format!(
            "oldwolf title fence poll | site={site:#x} thread={thread} address={address:#x} current={current:#x?} expected={expected:#x} compare={comparison} callback={compare:#x} callback_arg={callback_arg:#x} elapsed_ms={:.1} pumps={} {producer}",
            (now - poll.start).as_secs_f64() * 1000.0, poll.pumps,
        ));
        if !poll.markers_dumped && now - poll.start >= Duration::from_secs(2) {
            poll.markers_dumped = true;
            crate::direct::draw_markers::report("pending async title_fence");
        }
    }
    POLL.with(|slot| slot.set(Some(poll)));
    // A sustained Sleep(0) loop can consume a CPU core. Let the producer
    // run and let the title recheck its own predicate on the next pass.
    if timeout == 0
        && now - poll.start >= Duration::from_micros(200)
        && now - poll.start < STALL
        && crate::live::on(crate::live::Id::PollNap)
        && nap()
    {
        return;
    }
    sleep(timeout.max(u32::from(now - poll.start >= STALL)));
}

/// Half a millisecond without the core, where `Sleep(1)` is one to two. False:
/// the system has no such timer, and nothing was waited for.
fn nap() -> bool {
    struct Timer(HANDLE);
    impl Drop for Timer {
        fn drop(&mut self) {
            // SAFETY: a handle of ours, or null, which is refused.
            unsafe { CloseHandle(self.0) };
        }
    }
    thread_local! {
        // SAFETY: a timer without a name for this thread alone.
        static TIMER: Timer = Timer(unsafe {
            CreateWaitableTimerExW(
                std::ptr::null(), std::ptr::null(), CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS,
            )
        });
    }
    TIMER.with(|timer| {
        // In 100 ns, negative: from now on.
        let due = -5_000i64;
        // SAFETY: this thread's own timer, waited for with an end.
        unsafe {
            !timer.0.is_null()
                && SetWaitableTimer(timer.0, &due, 0, None, std::ptr::null(), 0) != 0
                && WaitForSingleObjectEx(timer.0, 2, 0) != WAIT_FAILED
        }
    })
}

fn read_poll_word(address: usize) -> Option<u64> {
    use windows_sys::Win32::System::{Diagnostics::Debug::ReadProcessMemory, Threading::GetCurrentProcess};
    crate::guest::core_memory::hot::own::settle(address as u64, 8);
    let mut value = 0u64;
    let mut bytes = 0;
    let ok = unsafe {
        ReadProcessMemory(GetCurrentProcess(), address as _, (&raw mut value).cast(), 8, &mut bytes)
    };
    (ok != 0 && bytes == 8).then_some(value)
}

extern "system" fn sleep_ex(timeout: u32, alertable: BOOL) -> u32 {
    if timeout <= SLICE_MS || !on_window_thread() {
        return unsafe { SleepEx(timeout, alertable) };
    }
    let start = Instant::now();
    let mut trace = Trace::new("title Sleep");
    loop {
        let left = if timeout == INFINITE { INFINITE } else {
            timeout.saturating_sub(start.elapsed().as_millis().min(u128::from(timeout)) as u32)
        };
        let entered = Instant::now();
        let result = unsafe { SleepEx(left.min(SLICE_MS), alertable) };
        trace.note_host_wait(entered);
        if result != 0 || left <= SLICE_MS {
            return result;
        }
        trace.pending();
        trace.pump();
    }
}

use victory_hle::oldwolf_graphics::MemoryEvent;

extern "system" fn protect(
    address: *const std::ffi::c_void,
    size: usize,
    flags: u32,
    previous: *mut u32,
) -> BOOL {
    let _mapping = victory_hle::oldwolf_graphics::lock_title_memory_exclusive();
    let event = |begin| MemoryEvent::HostWriteScoped { address: address.addr(), size, begin };
    crate::copy_backing::write_watch::event(event(true));
    let result = unsafe { windows_sys::Win32::System::Memory::VirtualProtect(address, size, flags, previous) };
    let error = (result == 0).then(|| unsafe { GetLastError() });
    if result != 0 {
        crate::guest::host_mapping_event(MemoryEvent::Protected { address: address.addr(), size, flags });
    }
    crate::copy_backing::write_watch::event(event(false));
    if let Some(error) = error { unsafe { SetLastError(error) }; }
    result
}

extern "system" fn allocate(
    address: *const std::ffi::c_void,
    size: usize,
    allocation: u32,
    protection: u32,
) -> *mut std::ffi::c_void {
    use windows_sys::Win32::System::Memory::VirtualAlloc;
    let _mapping = victory_hle::oldwolf_graphics::lock_title_memory_exclusive();
    let memory = unsafe { VirtualAlloc(address, size, allocation, protection) };
    if !memory.is_null() {
        crate::guest::register_title_allocation(memory.addr(), size,
            allocation & windows_sys::Win32::System::Memory::MEM_COMMIT != 0);
        crate::copy_backing::write_watch::register_private(memory.addr(), size);
        crate::memory_census::record(memory.addr(), crate::memory_census::Owner::Title);
    }
    memory
}

extern "system" fn free(address: *mut std::ffi::c_void, size: usize, release: u32) -> BOOL {
    use windows_sys::Win32::System::Memory::VirtualFree;
    let _mapping = victory_hle::oldwolf_graphics::lock_title_memory_exclusive();
    crate::guest::host_mapping_event(MemoryEvent::Freeing { address: address.addr(), size });
    unsafe { VirtualFree(address, size, release) }
}

fn free_mouse() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_FREE_MOUSE").is_some_and(|v| v != "0"))
}

extern "system" fn free_clip(_: *const windows_sys::Win32::Foundation::RECT) -> BOOL {
    unsafe { wm::ClipCursor(std::ptr::null()) }
}

extern "system" fn keep_visible(show: BOOL) -> i32 {
    if show != 0 {
        // A GUI thread needs a nonnegative display count. Change it only when hidden.
        let mut info = wm::CURSORINFO { cbSize: size_of::<wm::CURSORINFO>() as u32, ..Default::default() };
        if unsafe { wm::GetCursorInfo(&mut info) } != 0 && info.flags == 0 {
            while unsafe { wm::ShowCursor(1) } < 0 {}
        }
    }
    0
}

extern "system" fn visible_cursor(cursor: wm::HCURSOR) -> wm::HCURSOR {
    unsafe {
        let cursor = if cursor.is_null() { wm::LoadCursorW(std::ptr::null_mut(), wm::IDC_ARROW) } else { cursor };
        wm::SetCursor(cursor)
    }
}

extern "system" fn no_recenter(_: i32, _: i32) -> BOOL { 1 }

pub(super) struct Resolver<R>(pub R);

impl<R: ImportResolver> ImportResolver for Resolver<R> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        let host = self.0.resolve(dll, symbol);
        if !matches!(
                host,
                Resolution::Found {
                    provenance: Provenance::Host,
                    ..
                }
            )
        {
            return host;
        }
        let dll = dll.to_ascii_lowercase();
        if free_mouse() && (dll == "user32.dll" || dll.starts_with("ext-ms-win-rtcore-ntuser-")) {
            let address = match symbol.to_string().as_str() {
                "ClipCursor" => free_clip as *const (),
                "ShowCursor" => keep_visible as *const (),
                "SetCursor" => visible_cursor as *const (),
                "SetCursorPos" => no_recenter as *const (),
                _ => return host,
            };
            return Resolution::Found { address: address as usize, provenance: Provenance::Hle };
        }
        if !(enabled() || crate::fault::strict_lifetime()) {
            return host;
        }
        if dll != "kernel32.dll"
            && dll != "kernelbase.dll"
            && !dll.starts_with("api-ms-win-core-synch-")
            && !dll.starts_with("api-ms-win-core-memory-")
        {
            return host;
        }
        let address = match symbol.to_string().as_str() {
            "VirtualProtect" if crate::copy_backing::write_watch::enabled() || crate::fault::strict_lifetime() => protect as *const (),
            "VirtualAlloc" if crate::copy_backing::write_watch::enabled() => allocate as *const (),
            "VirtualFree" if crate::copy_backing::write_watch::enabled()
                || crate::fault::strict_lifetime() => free as *const (),
            _ if !enabled() => return host,
            "Sleep" if POLL_IMAGE.load(Ordering::Acquire) != 0 => oldwolf_title_poll_sleep as *const (),
            "Sleep" => sleep as *const (),
            "SleepEx" => sleep_ex as *const (),
            "WaitForSingleObject" => single as *const (),
            "WaitForSingleObjectEx" => single_ex as *const (),
            "WaitForMultipleObjects" => multiple as *const (),
            "WaitForMultipleObjectsEx" => multiple_ex as *const (),
            "SetEvent" if whom::enabled() => whom::set_event as *const (),
            "ReleaseSemaphore" if whom::enabled() => whom::release_semaphore as *const (),
            _ => return host,
        };
        Resolution::Found {
            address: address as usize,
            provenance: Provenance::Hle,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Prints how long one takes: it has to be well under `Sleep(1)`.
    #[test]
    fn a_nap_is_short() {
        assert!(nap());
        let started = Instant::now();
        assert!((0..200).all(|_| nap()));
        let one = started.elapsed() / 200;
        println!("one nap {one:?}");
        assert!(one >= Duration::from_micros(300) && one < Duration::from_micros(1_500), "{one:?}");
    }
}
