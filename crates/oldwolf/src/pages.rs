//! Page pools (device slots 74/75): 64 KiB pages the title maps into tiled
//! resources by page index. A handle is an index plus one; a removed pool
//! leaves `None`. Tiled mappings that use them are still to come.

use std::sync::Mutex;

use crate::com::{self, HResult, This};

static POOLS: Mutex<Vec<Option<(u64, u32)>>> = Mutex::new(Vec::new());

/// Device slot 74 (0x250): `(address, page count, handle out)`.
pub(crate) unsafe extern "system" fn register(
    _: This,
    address: u64,
    pages: u32,
    out: *mut usize,
) -> HResult {
    if out.is_null() || pages == 0 || !address.is_multiple_of(0x10000) {
        return com::INVALID_ARGUMENT;
    }
    let mut pools = POOLS.lock().unwrap_or_else(|e| e.into_inner());
    pools.push(Some((address, pages)));
    if pools.len() <= 4 {
        println!("oldwolf page pool | slot=74 address={address:#x} pages={pages}");
    }
    // SAFETY: checked non-null; the title passes room for a handle.
    unsafe { out.write(pools.len()) };
    com::OK
}

/// A run of destination pages: 0 pool pages from `start` on, 1 pool page
/// `start` for each, 2 unmapped, 3 left as they are.
#[repr(C)]
pub(crate) struct PageRange {
    kind: u32,
    start: u32,
    count: u32,
}

/// The ranges mapped from a destination address on.
#[repr(C)]
pub(crate) struct PageBatch {
    destination: u64,
    count: u32,
    ranges: *const PageRange,
}

const PAGE: u64 = 0x10000;

/// Queue slot 31 (0xf8), `CopyPageMappingsBatchX(count, batches, pool, pool
/// pages, flags)`: maps pages of a pool at the batches' addresses, through
/// the HLE's XMem aliasing (Vulkan imports stay live across remaps). The CPU
/// has them at once. The GPU gets them when the queue is there: on the
/// console this is work of the queue, and what is in front of it uses the
/// pages as they were (`OLDWOLF_PAGES_IN_ORDER=0`: at once too).
pub(crate) unsafe extern "system" fn copy_mappings(
    this: This,
    count: u32,
    batches: *const PageBatch,
    pool: u64,
    pool_pages: u32,
    flags: u32,
) -> HResult {
    if batches.is_null() && count > 0 {
        return com::INVALID_ARGUMENT;
    }
    let batches = if count == 0 {
        &[][..]
    } else {
        // SAFETY: the title passes `count` batches.
        unsafe { std::slice::from_raw_parts(batches, count as usize) }
    };
    let mut maps = Vec::new();
    let mut ok = true;
    for batch in batches.iter().filter(|b| !b.ranges.is_null()) {
        // SAFETY: each batch holds `count` ranges.
        let ranges = unsafe { std::slice::from_raw_parts(batch.ranges, batch.count as usize) };
        let mut at = batch.destination;
        for range in ranges {
            let len = u64::from(range.count) * PAGE;
            let inside = |pages: u32| range.start.checked_add(pages).is_some_and(|e| e <= pool_pages);
            let source = pool + u64::from(range.start) * PAGE;
            match range.kind {
                0 if inside(range.count) => maps.push((at, source, len)),
                1 if inside(1) => maps.extend((0..u64::from(range.count)).map(|k| (at + k * PAGE, source, PAGE))),
                2 => maps.push((at, 0, len)),
                3 => {}
                _ => ok = false,
            }
            at += len;
        }
    }
    let map = || victory_hle::modules::xmem::map_aliases(&maps);
    let (mapped, later) = if crate::direct::pages_in_order() {
        crate::guest::core_memory::in_order(maps.iter().map(|&(at, _, len)| (at, len)), map)
    } else {
        (map(), None)
    };
    ok &= mapped;
    static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    // Flags seen so far: 1 the title rules hazards out itself, 2 the pages
    // are of 2 MiB (not done here; the line says when a title asks for it).
    static FLAGS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let new = flags & !FLAGS.fetch_or(flags, std::sync::atomic::Ordering::Relaxed) != 0;
    if n <= 4 || n.is_power_of_two() || !ok || new {
        println!(
            "oldwolf page mappings | slot=31 n={n} ranges={} ok={ok} in_order={} flags={flags:#x}",
            maps.len(),
            later.is_some()
        );
    }
    if let Some(id) = later {
        // SAFETY: slot 31 of the queue's own table.
        let queued = unsafe { crate::direct::queue_pages(this, id) };
        if queued != com::OK {
            crate::guest::core_memory::forget_ordered(id);
            return queued;
        }
    }
    if ok { com::OK } else { com::INVALID_ARGUMENT }
}

/// Device slot 75 (0x258).
pub(crate) unsafe extern "system" fn unregister(_: This, handle: usize) -> HResult {
    let mut pools = POOLS.lock().unwrap_or_else(|e| e.into_inner());
    match pools.get_mut(handle.wrapping_sub(1)) {
        Some(pool @ Some(_)) => {
            *pool = None;
            com::OK
        }
        _ => com::INVALID_ARGUMENT,
    }
}
