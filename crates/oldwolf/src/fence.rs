use std::{
    collections::BTreeMap,
    ffi::c_void,
    ptr,
    sync::{
        Arc, Condvar, Mutex, Weak,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
};

use windows_sys::Win32::{
    Foundation::{CloseHandle, CompareObjectHandles, DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE},
    System::Threading::{GetCurrentProcess, SetEvent},
};

use crate::{
    com::{self, HResult, Header, Iid, Ref, Table, This, guid},
    direct::Device,
};

pub(crate) const IID: Iid = guid(
    0x0a753dcf,
    0xc4d8,
    0x4b91,
    [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
);
pub(crate) const IID1: Iid = guid(
    0x433685fe,
    0xe22b,
    0x4ca0,
    [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
);

pub(crate) const SHARED: u32 = 0x1;
static LOGGED_SHARED: AtomicBool = AtomicBool::new(false);

#[repr(C)]
pub(crate) struct Fence {
    header: Header,
    state: Arc<FenceState>,
    flags: u32,
    device: Ref<Device>,
}

struct FenceState {
    value: AtomicU64,
    submitted: AtomicU64,
    pending: Mutex<Waiters>,
    advanced: Condvar,
}

#[derive(Default)]
struct Waiters {
    events: Vec<(u64, Event)>,
    blocking: BTreeMap<u64, usize>,
    last_queue_signal: Option<(usize, u64)>,
    last_publication: Option<(&'static str, u64)>,
}

static BY_ADDRESS: Mutex<BTreeMap<usize, Weak<FenceState>>> = Mutex::new(BTreeMap::new());
static MIN_FENCE: AtomicUsize = AtomicUsize::new(usize::MAX);
static MAX_FENCE: AtomicUsize = AtomicUsize::new(0);

fn memory_signals() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_PUBLISH_MEMORY_FENCES").is_none_or(|v| v != "0"))
}

impl FenceState {
    fn address(&self) -> usize { &raw const self.value as usize }

    fn publish(&self, pending: &mut Waiters) {
        let value = self.value.load(Ordering::Acquire);
        pending.events.retain(|(wanted, event)| {
            if *wanted <= value {
                event.notify();
                false
            } else {
                true
            }
        });
        self.advanced.notify_all();
    }
}

impl Drop for FenceState {
    fn drop(&mut self) {
        if memory_signals() {
            BY_ADDRESS.lock().unwrap_or_else(|p| p.into_inner()).remove(&self.address());
        }
    }
}

pub(crate) fn memory_written(address: usize, size: usize) {
    if !memory_signals() || size == 0
        || address >= MAX_FENCE.load(Ordering::Acquire)
        || address.saturating_add(size) <= MIN_FENCE.load(Ordering::Acquire)
    {
        return;
    }
    let states: Vec<_> = BY_ADDRESS.lock().unwrap_or_else(|p| p.into_inner())
        .range(address.saturating_sub(7)..address.saturating_add(size))
        .filter_map(|(_, state)| state.upgrade()).collect();
    for state in states {
        let mut pending = state.pending.lock().unwrap_or_else(|p| p.into_inner());
        if crate::title::window_wait::poll_enabled() {
            pending.last_publication = Some(("guest-store", state.value.load(Ordering::Acquire)));
        }
        state.publish(&mut pending);
    }
}

pub(crate) fn describe_title_poll(address: usize) -> Option<(u64, String)> {
    let state = BY_ADDRESS.try_lock().ok()?.get(&address)?.upgrade()?;
    let current = state.value.load(Ordering::Acquire);
    let (queued, published) = state.pending.try_lock().ok()
        .map_or((None, None), |waiters| (waiters.last_queue_signal, waiters.last_publication));
    Some((current, format!(
        "producer=CommandQueue::Signal[X]/Fence::Signal/guest-store last_queue_signal(lane,value)={queued:x?} last_publish(source,value)={published:x?}"
    )))
}

pub(crate) fn describe_event(handle: HANDLE) -> Option<String> {
    let fences = BY_ADDRESS.try_lock().ok()?;
    for state in fences.values().filter_map(Weak::upgrade) {
        let Ok(waiters) = state.pending.try_lock() else { continue };
        if let Some((wanted, _)) = waiters.events.iter().find(|(_, event)| unsafe {
            CompareObjectHandles(handle, event.0 as HANDLE) != 0
        }) {
            return Some(format!("fence={:#x} current={} expected={wanted} last_queue_signal={:x?} last_publish={:x?}",
                state.address(), state.value.load(Ordering::Acquire), waiters.last_queue_signal, waiters.last_publication));
        }
    }
    None
}

pub(crate) fn dump_pending() {
    let states: Vec<_> = BY_ADDRESS.lock().unwrap_or_else(|p| p.into_inner())
        .values().filter_map(Weak::upgrade).collect();
    for state in states {
        let pending = state.pending.lock().unwrap_or_else(|p| p.into_inner());
        let value = state.value.load(Ordering::Acquire);
        for (wanted, event) in &pending.events {
            eprintln!("oldwolf pending title event | fence={:#x} current={value} expected={wanted} event={:#x}", state.address(), event.0);
        }
        for (wanted, count) in &pending.blocking {
            eprintln!("oldwolf pending CPU fence wait | fence={:#x} current={value} expected={wanted} threads={count}", state.address());
        }
    }
}

// SAFETY: the ABI header is first and this interface has a static vtable.
unsafe impl com::Object for Fence {
    const IIDS: &'static [Iid] = &[IID, IID1];
    fn matches_table(table: *const *const ()) -> bool {
        table == METHODS.0.as_ptr()
    }
}

static METHODS: Table<24> = {
    let mut t = com::base::<Fence, 24, 6>();
    t[7] = parent as *const ();
    t[8] = completed as *const ();
    t[9] = event as *const ();
    t[10] = signal as *const ();
    t[11] = flags as *const ();
    t[12] = guest_address as *const ();
    Table(t)
};

pub(crate) unsafe extern "system" fn create(
    this: This,
    initial: u64,
    flags: u32,
    iid: *const Iid,
    out: *mut This,
) -> HResult {
    if !out.is_null() {
        unsafe { out.write(ptr::null_mut()) };
    }
    if !unsafe { com::supports::<Fence>(iid) } {
        return com::NO_INTERFACE;
    }
    if flags & !SHARED != 0 {
        eprintln!("oldwolf CreateFence flags unsupported | slot=36 flags={flags:#x}");
        return com::NOT_IMPLEMENTED;
    }
    let Some(device) = (unsafe { Ref::<Device>::borrow_raw(this) }) else {
        return com::INVALID_ARGUMENT;
    };
    if out.is_null() {
        return com::FALSE;
    }
    let state = Arc::new(FenceState {
        value: AtomicU64::new(initial),
        submitted: AtomicU64::new(initial),
        pending: Mutex::new(Waiters::default()),
        advanced: Condvar::new(),
    });
    if memory_signals() {
        let address = state.address();
        BY_ADDRESS.lock().unwrap_or_else(|p| p.into_inner()).insert(address, Arc::downgrade(&state));
        MIN_FENCE.fetch_min(address, Ordering::Release);
        MAX_FENCE.fetch_max(address + size_of::<u64>(), Ordering::Release);
    }
    let fence = Fence { header: Header::new(&METHODS), state, flags, device };
    unsafe { out.write(Ref::new(fence).into_raw()) };
    if flags == SHARED && !LOGGED_SHARED.swap(true, Ordering::Relaxed) {
        println!("oldwolf fence | slot=36 flags={flags:#x} initial={initial} | in-process");
    }
    com::OK
}

impl Fence {
    pub(crate) fn belongs_to(&self, device: &Device) -> bool {
        ptr::eq(&*self.device, device)
    }
    pub(crate) fn value(&self) -> u64 {
        self.state.value.load(Ordering::Acquire)
    }

    pub(crate) fn note_gpu_submitted(&self, value: u64) {
        self.state.submitted.fetch_max(value, Ordering::Release);
    }

    pub(crate) fn gpu_submitted_value(&self) -> u64 {
        self.state.submitted.load(Ordering::Acquire).max(self.value())
    }

    pub(crate) fn address(&self) -> usize { self.state.address() }

    pub(crate) fn note_queue_signal(&self, lane: usize, value: u64) {
        if crate::title::window_wait::poll_enabled() {
            self.state.pending.lock().unwrap_or_else(|e| e.into_inner())
                .last_queue_signal = Some((lane, value));
        }
    }

    pub(crate) fn set(&self, value: u64, source: &'static str) {
        let mut waiters = self.state.pending.lock().unwrap_or_else(|e| e.into_inner());
        self.state.value.store(value, Ordering::Release);
        self.state.submitted.fetch_max(value, Ordering::Release);
        if crate::title::window_wait::poll_enabled() {
            waiters.last_publication = Some((source, value));
        }
        self.state.publish(&mut waiters);
    }
}

unsafe extern "system" fn parent(this: This, iid: *const Iid, out: *mut This) -> HResult {
    let fence = unsafe { &*this.cast::<Fence>() };
    let device = &*fence.device as *const Device as This;
    unsafe { com::query::<Device>(device, iid, out) }
}
unsafe extern "system" fn completed(this: This) -> u64 {
    unsafe { &*this.cast::<Fence>() }.value()
}
unsafe extern "system" fn signal(this: This, value: u64) -> HResult {
    let fence = unsafe { &*this.cast::<Fence>() };
    fence.device.signal_fence(fence, value)
}
unsafe extern "system" fn flags(this: This) -> u32 {
    unsafe { (*this.cast::<Fence>()).flags }
}
unsafe extern "system" fn guest_address(this: This) -> u64 {
    let fence = unsafe { &*this.cast::<Fence>() };
    fence.address() as u64
}

impl FenceState {
    fn set_event(&self, value: u64, event: *mut c_void) -> HResult {
        if self.value.load(Ordering::Acquire) >= value {
            if event.is_null() {
                return com::OK;
            }
            // Already reached: signal the caller's handle directly without
            // DuplicateHandle/CloseHandle or taking the pending waiters lock.
            // SAFETY: caller passed a Win32 event handle to SetEventOnCompletion.
            return if unsafe { SetEvent(event) } != 0 {
                com::OK
            } else {
                com::INVALID_ARGUMENT
            };
        }
        let mut waiters = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if event.is_null() {
            if self.value.load(Ordering::Acquire) < value {
                *waiters.blocking.entry(value).or_default() += 1;
                waiters = self
                    .advanced
                    .wait_while(waiters, |_| self.value.load(Ordering::Acquire) < value)
                    .unwrap_or_else(|e| e.into_inner());
                let count = waiters
                    .blocking
                    .get_mut(&value)
                    .expect("registered blocking fence wait");
                *count -= 1;
                if *count == 0 {
                    waiters.blocking.remove(&value);
                }
            }
            return com::OK;
        }
        if self.value.load(Ordering::Acquire) >= value {
            drop(waiters);
            // SAFETY: caller passed a Win32 event handle to SetEventOnCompletion.
            return if unsafe { SetEvent(event) } != 0 {
                com::OK
            } else {
                com::INVALID_ARGUMENT
            };
        }
        let Some(owned) = Event::duplicate(event) else {
            return com::INVALID_ARGUMENT;
        };
        waiters.events.push((value, owned));
        com::OK
    }
}

unsafe extern "system" fn event(this: This, value: u64, event: *mut c_void) -> HResult {
    let fence = unsafe { &*this.cast::<Fence>() };
    fence.state.set_event(value, event)
}

struct Event(usize);
impl Event {
    fn duplicate(raw: *mut c_void) -> Option<Self> {
        let mut event = ptr::null_mut();
        // SAFETY: duplicates the caller's event handle into one held by Fence.
        let valid = unsafe {
            let process = GetCurrentProcess();
            DuplicateHandle(
                process,
                raw,
                process,
                &mut event,
                0,
                0,
                DUPLICATE_SAME_ACCESS,
            )
        };
        (valid != 0).then(|| Self(event as usize))
    }

    fn notify(&self) {
        // SAFETY: the renderer owns a duplicate of the caller's event.
        unsafe { SetEvent(self.0 as _) };
    }
}
impl Drop for Event {
    fn drop(&mut self) {
        if self.0 != 0 {
            unsafe { CloseHandle(self.0 as _) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::{
        Foundation::{WAIT_OBJECT_0, WAIT_TIMEOUT},
        System::Threading::{CreateEventW, ResetEvent, WaitForSingleObject},
    };

    fn make_state(initial: u64) -> FenceState {
        FenceState {
            value: AtomicU64::new(initial),
            submitted: AtomicU64::new(initial),
            pending: Mutex::new(Waiters::default()),
            advanced: Condvar::new(),
        }
    }

    #[test]
    fn set_event_already_reached_signals_without_duplicate_and_pending_waits() {
        let ev = unsafe { CreateEventW(ptr::null(), 1, 0, ptr::null()) };
        assert!(!ev.is_null());

        let state = make_state(10);
        // Already reached: succeeds even if pending lock is held (proves lockless direct SetEvent fast path).
        {
            let _hold = state.pending.lock().unwrap();
            assert_eq!(state.set_event(10, ev), com::OK);
            assert_eq!(state.set_event(5, ptr::null_mut()), com::OK);
            assert_eq!(state.set_event(10, 0x1234usize as *mut c_void), com::INVALID_ARGUMENT);
        }
        assert_eq!(unsafe { WaitForSingleObject(ev, 0) }, WAIT_OBJECT_0);

        // Pending value: queues duplicated handle and signals once published.
        assert_ne!(unsafe { ResetEvent(ev) }, 0);
        assert_eq!(state.set_event(12, ev), com::OK);
        assert_eq!(unsafe { WaitForSingleObject(ev, 0) }, WAIT_TIMEOUT);
        {
            let mut waiters = state.pending.lock().unwrap();
            state.value.store(12, Ordering::Release);
            state.publish(&mut waiters);
        }
        assert_eq!(unsafe { WaitForSingleObject(ev, 0) }, WAIT_OBJECT_0);
        unsafe { CloseHandle(ev) };
    }
}
