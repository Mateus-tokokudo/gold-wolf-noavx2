//! The heap of all our own code. Windows' heap takes one lock for every thread; mimalloc gives
//! each thread its own pages (bench, 3 threads: 253 -> 27 ns for an allocation and its release).
//! `OLDWOLF_FAST_HEAP=1` turns it on; read once, before the first block is made.
//! `OLDWOLF_DRIVER_HEAP=1` gives the same to the Vulkan driver, whose own heap searches a list
//! of free blocks under a lock whenever a command buffer is reset or begun.

use std::{
    alloc::{GlobalAlloc, Layout, System},
    ffi::c_void,
    sync::{
        LazyLock,
        atomic::{AtomicU8, Ordering::Relaxed},
    },
};

use ash::vk;
use libmimalloc_sys::{mi_free, mi_malloc_aligned, mi_realloc_aligned};
use mimalloc::MiMalloc;
use windows_sys::Win32::System::Environment::GetEnvironmentVariableA;

struct Heap;

#[global_allocator]
static HEAP: Heap = Heap;

/// 0: not read yet, 1: Windows' heap, 2: mimalloc.
static FAST: AtomicU8 = AtomicU8::new(0);

#[inline(always)]
fn fast() -> bool {
    match FAST.load(Relaxed) {
        0 => read(),
        known => known == 2,
    }
}

/// The first block is made before a second thread runs, so every block goes back to the heap it
/// came from. Asks Windows itself: `std::env` would allocate.
#[cold]
fn read() -> bool {
    let mut value = [0u8; 2];
    // SAFETY: the buffer holds the two bytes named.
    let len = unsafe { GetEnvironmentVariableA(c"OLDWOLF_FAST_HEAP".as_ptr().cast(), value.as_mut_ptr(), 2) };
    let on = len == 1 && value[0] == b'1';
    FAST.store(1 + u8::from(on), Relaxed);
    on
}

// SAFETY: each call goes unchanged to one of two allocators, always the same one in a process.
unsafe impl GlobalAlloc for Heap {
    #[inline]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        unsafe { if fast() { MiMalloc.alloc(layout) } else { System.alloc(layout) } }
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        unsafe { if fast() { MiMalloc.alloc_zeroed(layout) } else { System.alloc_zeroed(layout) } }
    }

    #[inline]
    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        unsafe { if fast() { MiMalloc.dealloc(at, layout) } else { System.dealloc(at, layout) } }
    }

    #[inline]
    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        unsafe { if fast() { MiMalloc.realloc(at, layout, size) } else { System.realloc(at, layout, size) } }
    }
}

/// What the instance and the device are made and destroyed with; what they make takes it from them.
pub(crate) fn of_driver() -> Option<&'static vk::AllocationCallbacks<'static>> {
    static DRIVER: LazyLock<Option<vk::AllocationCallbacks<'static>>> = LazyLock::new(|| {
        let on = std::env::var("OLDWOLF_DRIVER_HEAP").is_ok_and(|v| v == "1");
        eprintln!("oldwolf driver heap | ours={}", u8::from(on));
        on.then(|| {
            vk::AllocationCallbacks::default()
                .pfn_allocation(Some(driver_alloc))
                .pfn_reallocation(Some(driver_realloc))
                .pfn_free(Some(driver_free))
        })
    });
    DRIVER.as_ref()
}

unsafe extern "system" fn driver_alloc(_: *mut c_void, size: usize, align: usize, _: vk::SystemAllocationScope) -> *mut c_void {
    // SAFETY: the driver gives a power of two; a block of no bytes is no block (Vulkan).
    if size == 0 { std::ptr::null_mut() } else { unsafe { mi_malloc_aligned(size, align.max(16)) } }
}

unsafe extern "system" fn driver_realloc(
    _: *mut c_void,
    at: *mut c_void,
    size: usize,
    align: usize,
    _: vk::SystemAllocationScope,
) -> *mut c_void {
    // SAFETY: `at` is null or a block of ours; no size gives it back (Vulkan).
    unsafe {
        if size == 0 {
            mi_free(at);
            return std::ptr::null_mut();
        }
        mi_realloc_aligned(at, size, align.max(16))
    }
}

unsafe extern "system" fn driver_free(_: *mut c_void, at: *mut c_void) {
    // SAFETY: null or a block of ours.
    unsafe { mi_free(at) }
}
