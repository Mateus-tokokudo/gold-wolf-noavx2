#[cfg(not(feature = "legacy-graphics"))]
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::HleModule;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryEvent {
    Allocated {
        address: usize,
        size: usize,
        committed: bool,
        flags: u32,
    },
    Protected {
        address: usize,
        size: usize,
        flags: u32,
    },
    SectionOpened {
        handle: usize,
        size: u64,
        committed: bool,
    },
    SectionClosed {
        handle: usize,
    },
    ViewMapped {
        address: usize,
        size: usize,
        section: usize,
        offset: u64,
    },
    ViewUnmapping {
        address: usize,
        size: usize,
    },
    /// A placeholder reservation of 64 KiB pages that physical pages are
    /// mapped into later (core memory model only).
    Reserved {
        address: usize,
        size: usize,
    },
    /// Committed title memory only the GPU reaches (no CPU access, GPU
    /// optimal bandwidth): placed in VRAM, no CPU backing (core memory model,
    /// `OLDWOLF_CORE_VRAM`).
    Placed {
        address: usize,
        size: usize,
    },
    Freeing {
        address: usize,
        size: usize,
    },
    HostWriteBegin {
        address: usize,
        size: usize,
    },
    HostWriteScoped {
        address: usize,
        size: usize,
        begin: bool,
    },
    HostWriteComplete {
        address: usize,
        size: usize,
    },
}

/// Callbacks run on the title or HLE worker thread that owns the operation.
/// They must never call back into XMem. The section handle belongs to XMem.
pub trait MemoryServices: Send + Sync {
    fn event(&self, event: MemoryEvent);
    /// Drain pending submissions that use these guest ranges. An empty slice
    /// represents an operation with no narrower range information.
    fn settle(&self, spans: &[(u64, u64)]);
    /// A page that was read-only for nobody is opened for a store that is about
    /// to be made again. Runs in the fault handler of the thread that stores.
    fn opening(&self, _address: usize, _size: usize) {}
}

#[cfg(not(feature = "legacy-graphics"))]
struct Services {
    module: HleModule,
    memory: &'static dyn MemoryServices,
}

#[cfg(not(feature = "legacy-graphics"))]
static SERVICES: OnceLock<Services> = OnceLock::new();
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// Register the Oldwolf graphics exports and memory bridge before binding the
/// title's imports. The code at every exported address must remain resident.
#[cfg(not(feature = "legacy-graphics"))]
pub fn install(module: HleModule, memory: &'static dyn MemoryServices) -> Result<(), &'static str> {
    if module.dlls != ["d3d12_xs.dll"]
        || module.exports.is_empty()
        || module.exports.iter().any(|e| e.address == 0)
    {
        return Err("graphics module must define non-null d3d12_xs.dll exports");
    }
    SERVICES
        .set(Services { module, memory })
        .map_err(|_| "graphics services already installed")
}

#[cfg(feature = "legacy-graphics")]
pub fn install(_: HleModule, _: &'static dyn MemoryServices) -> Result<(), &'static str> {
    Err("the Oldwolf host requires HLE built without legacy-graphics")
}

#[cfg(not(feature = "legacy-graphics"))]
static ALSO: OnceLock<HleModule> = OnceLock::new();

/// One more library of the title's that the host serves, registered before
/// the imports are bound like [`install`].
#[cfg(not(feature = "legacy-graphics"))]
pub fn also(module: HleModule) -> Result<(), &'static str> {
    ALSO.set(module).map_err(|_| "another library is served already")
}

#[cfg(feature = "legacy-graphics")]
pub fn also(_: HleModule) -> Result<(), &'static str> {
    Err("the Oldwolf host requires HLE built without legacy-graphics")
}

#[cfg(not(feature = "legacy-graphics"))]
pub(crate) fn resolve(dll: &str, export: &str) -> Option<usize> {
    SERVICES
        .get()
        .map(|services| &services.module)
        .into_iter()
        .chain(ALSO.get())
        .filter(|module| module.serves(dll))
        .flat_map(|module| &module.exports)
        .find(|e| e.name == export)
        .map(|e| e.address)
}

static WINDOW: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(not(feature = "legacy-graphics"))]
pub(crate) fn set_title_window(window: usize) {
    WINDOW.store(window, Ordering::Release);
}

pub fn title_window() -> Option<usize> {
    let window = WINDOW.load(Ordering::Acquire);
    (window != 0).then_some(window)
}

/// F11 waits while `on`: see `lifecycle::hold_full_screen`.
pub fn hold_full_screen(on: bool) {
    crate::modules::lifecycle::hold_full_screen(on);
}

pub fn frames_begun() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

#[cfg(all(windows, not(feature = "legacy-graphics")))]
pub fn xmem_commit_bytes() -> (u64, u64) {
    crate::graphics::ram_census::bytes()
}

pub fn begin_frame() {
    FRAMES.fetch_add(1, Ordering::Relaxed);
    #[cfg(not(feature = "legacy-graphics"))]
    crate::modules::kernel::title_clock_frame();
}

// XMem owns address-space mappings. The renderer owns its imports separately
// and consumes the same events whichever allocator or queue creates them.
#[cfg(not(feature = "legacy-graphics"))]
pub use memory::{title_memory_reading as lock_title_memory, title_memory_reading_in as lock_title_memory_in};

/// Whether what title memory shows is being changed right now.
#[cfg(not(feature = "legacy-graphics"))]
pub fn title_memory_changing() -> bool {
    memory::changing()
}

#[cfg(not(feature = "legacy-graphics"))]
pub fn lock_title_memory_exclusive() -> memory::Remapping {
    memory::title_memory_remapping()
}

#[cfg(not(feature = "legacy-graphics"))]
pub(crate) mod memory {
    use std::sync::atomic::{AtomicU64, Ordering::{Relaxed, SeqCst}};
    use std::sync::{RwLock, RwLockWriteGuard};
    use std::time::Instant;

    use super::{MemoryEvent as Event, SERVICES};

    /// Who reads takes one of them, whoever changes something all. A reader
    /// counts itself in and out, and with one lock for all threads that line
    /// went from core to core with every draw they recorded.
    static VIEWS: [Lane; LANES] = [const { Lane(RwLock::new(())) }; LANES];
    const LANES: usize = 16;

    /// Two lines, for the processor fetches them in pairs.
    #[repr(align(128))]
    struct Lane(RwLock<()>);

    fn event(event: Event) {
        if let Some(services) = SERVICES.get() {
            services.memory.event(event);
        }
    }

    pub(crate) fn pages_aside_settled_over(spans: &[(u64, u64)]) {
        if let Some(services) = SERVICES.get() {
            services.memory.settle(spans);
        }
    }

    pub(crate) fn pages_aside_settled() {
        pages_aside_settled_over(&[]);
    }

    /// How often a change of what title memory shows began or ended: odd while
    /// one is under way.
    static CHANGES: AtomicU64 = AtomicU64::new(0);

    pub(super) fn changing() -> bool {
        !CHANGES.load(SeqCst).is_multiple_of(2)
    }

    /// Held while what title memory shows changes.
    pub struct Remapping(#[allow(dead_code)] [RwLockWriteGuard<'static, ()>; LANES]);

    impl Drop for Remapping {
        fn drop(&mut self) {
            CHANGES.fetch_add(1, SeqCst);
        }
    }

    pub(crate) fn title_memory_remapping() -> Remapping {
        static CURED: std::sync::Once = std::sync::Once::new();
        CURED.call_once(|| victory_loader::set_access_violation_cure(came_back));
        // Always in the same order, so two of them do not wait for each other.
        let changing = VIEWS.each_ref().map(|lane| lane.0.write().unwrap_or_else(|poison| poison.into_inner()));
        CHANGES.fetch_add(1, SeqCst);
        Remapping(changing)
    }

    /// The console changes one page's mapping and no other's. Here the rest of
    /// a view goes for a moment and is mapped again, and a title thread that
    /// uses a page of it just then, which the title never gave up, faults. It
    /// waits here until the change is over; whether the access can be made now.
    /// Memory that is not there with no change near is not waited for.
    fn came_back(at: usize, write: bool) -> bool {
        thread_local! {
            /// Where this thread was sent back to last, and how often in a row.
            static LAST: std::cell::Cell<(usize, u32)> = const { std::cell::Cell::new((0, 0)) };
        }
        let (last, times) = LAST.get();
        let times = if last == at { times + 1 } else { 0 };
        LAST.set((at, times));
        if times > 1000 {
            return false;
        }
        if write && times >= UNCLAIMED_AFTER && open_unclaimed(at) {
            return true;
        }
        let started = Instant::now();
        loop {
            let now = CHANGES.load(SeqCst);
            let there = there(at);
            // Looked at with no change under way.
            if there || now.is_multiple_of(2) && CHANGES.load(SeqCst) == now {
                if there {
                    static MET: AtomicU64 = AtomicU64::new(0);
                    let met = MET.fetch_add(1, Relaxed) + 1;
                    if met.is_power_of_two() {
                        eprintln!("oldwolf page changes | accesses that waited for one: {met}, last at {at:#x} write={write}");
                    }
                }
                return there;
            }
            if started.elapsed().as_secs() >= 1 {
                return false;
            }
            std::thread::yield_now();
        }
    }

    /// So often a store comes back to a read-only page before the page counts as
    /// nobody's: who watches it opens it the first time.
    const UNCLAIMED_AFTER: u32 = 64;

    /// `OLDWOLF_OPEN_UNCLAIMED=0`: such a store ends the title, as before.
    fn opens_unclaimed() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("OLDWOLF_OPEN_UNCLAIMED").is_none_or(|v| v != "0"))
    }

    /// Opens the page at `at`, if it is mapped title memory, there and
    /// read-only. Whoever goes by its bytes hears of the store first.
    fn open_unclaimed(at: usize) -> bool {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, PAGE_READONLY, PAGE_READWRITE, VirtualProtect, VirtualQuery,
        };
        const PAGE: usize = 4096;
        if !opens_unclaimed() {
            return false;
        }
        let page = at & !(PAGE - 1);
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(page as *const _, &mut info, size_of_val(&info)) };
        if n == 0 || info.State != MEM_COMMIT || info.Type != MEM_MAPPED || info.Protect != PAGE_READONLY {
            return false;
        }
        if let Some(services) = SERVICES.get() {
            services.memory.opening(page, PAGE);
        }
        let mut old = 0;
        // SAFETY: a page of a view that is there; a refused change leaves it as it is.
        if unsafe { VirtualProtect(page as *const _, PAGE, PAGE_READWRITE, &mut old) } == 0 {
            return false;
        }
        static OPENED: AtomicU64 = AtomicU64::new(0);
        let opened = OPENED.fetch_add(1, Relaxed) + 1;
        if opened.is_power_of_two() {
            eprintln!(
                "oldwolf page changes | read-only for nobody, opened for a store: {opened}, last {page:#x} in {:#x}+{:#x} of view {:#x}",
                info.BaseAddress as usize, info.RegionSize, info.AllocationBase as usize
            );
        }
        true
    }

    /// Whether `at` is in a committed page that can be read (or, for a write,
    /// written, or is write-watched: that fault then goes to who watches).
    fn there(at: usize) -> bool {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, PAGE_READONLY, PAGE_READWRITE, VirtualQuery,
        };
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        n != 0
            && info.State == MEM_COMMIT
            && info.Type == MEM_MAPPED
            && matches!(info.Protect, PAGE_READONLY | PAGE_READWRITE)
    }

    pub fn title_memory_reading() -> std::sync::RwLockReadGuard<'static, ()> {
        title_memory_reading_in(0)
    }

    /// The same, counted in `lane`: threads that do it all the time have one each.
    pub fn title_memory_reading_in(lane: usize) -> std::sync::RwLockReadGuard<'static, ()> {
        VIEWS[lane % LANES].0.read().unwrap_or_else(|poison| poison.into_inner())
    }

    pub(crate) fn title_memory_allocated(address: usize, size: usize, committed: bool, flags: u32) {
        event(Event::Allocated { address, size, committed, flags });
    }

    pub(crate) fn title_memory_section(handle: usize, size: u64, committed: bool) {
        event(Event::SectionOpened {
            handle,
            size,
            committed,
        });
    }

    pub(crate) fn title_memory_section_gone(handle: usize) {
        event(Event::SectionClosed { handle });
    }

    pub(crate) fn title_memory_view(address: usize, size: usize, section: usize, offset: u64) {
        event(Event::ViewMapped {
            address,
            size,
            section,
            offset,
        });
    }

    pub(crate) fn title_memory_reserved(address: usize, size: usize) {
        event(Event::Reserved { address, size });
    }

    pub(crate) fn title_memory_placed(address: usize, size: usize) {
        event(Event::Placed { address, size });
    }

    pub(crate) fn title_memory_unmapping(address: usize, size: usize) {
        event(Event::ViewUnmapping { address, size });
    }

    // The legacy recorder has separate hooks for write-watch around Windows
    // mapping operations. Oldwolf consumes the actual view changes instead.
    pub(crate) fn title_memory_splitting(_: usize, _: usize) {}
    pub(crate) fn title_memory_remapped(_: usize, _: usize) {}

    pub(crate) fn title_memory_freed(address: usize, size: usize) {
        event(Event::Freeing { address, size });
    }

    pub(crate) fn kernel_will_write(address: usize, size: usize) {
        event(Event::HostWriteBegin { address, size });
    }

    pub(crate) fn title_memory_written(address: usize, size: usize, _: bool) {
        event(Event::HostWriteComplete { address, size });
    }

    pub(crate) struct HostWrite {
        address: usize,
        size: usize,
    }

    pub(crate) fn kernel_writing(address: usize, size: usize) -> HostWrite {
        event(Event::HostWriteScoped { address, size, begin: true });
        HostWrite { address, size }
    }

    impl Drop for HostWrite {
        fn drop(&mut self) {
            event(Event::HostWriteScoped { address: self.address, size: self.size, begin: false });
            title_memory_written(self.address, self.size, false);
        }
    }
}

#[cfg(all(test, not(feature = "legacy-graphics")))]
mod tests {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, PAGE_READONLY, PAGE_READWRITE, UnmapViewOfFile, VirtualProtect,
    };

    /// A store into title memory that is read-only and nobody watches goes
    /// through, and leaves the pages beside it as they are.
    #[test]
    fn a_page_read_only_for_nobody_opens_for_a_store() {
        const SIZE: usize = 64 << 10;
        victory_loader::report_crashes();
        drop(super::memory::title_memory_remapping());
        // SAFETY: a section and a view of the test's own.
        unsafe {
            let section = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, SIZE as u32, std::ptr::null());
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE);
            let base = view.Value.cast::<u8>();
            assert!(!base.is_null());
            let mut old = 0;
            assert_ne!(VirtualProtect(base.cast(), SIZE, PAGE_READONLY, &mut old), 0);
            base.add(0x5008).write_volatile(7);
            base.add(0x5009).write_volatile(8);
            assert_eq!((base.add(0x5008).read_volatile(), base.add(0x5009).read_volatile()), (7, 8));
            assert_ne!(VirtualProtect(base.add(0x5000).cast(), 0x1000, PAGE_READWRITE, &mut old), 0);
            assert_eq!(old, PAGE_READWRITE);
            assert_ne!(VirtualProtect(base.add(0x6000).cast(), 0x1000, PAGE_READWRITE, &mut old), 0);
            assert_eq!(old, PAGE_READONLY, "only the page of the store");
            UnmapViewOfFile(view);
            CloseHandle(section);
        }
    }
}
