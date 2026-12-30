use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, OnceLock, mpsc},
};

use anyhow::{Context, Result, ensure};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
};

use crate::{copy_backing::write_watch, gpu::Gpu, memory::Buffer};

// Cover the observed raw-root working set with one import. Keep additional
// imports small and stable while the title owns their allocations.
const TILE: u64 = 4 << 20;
const COMPACT_DIRECT_TILE: u64 = 256 << 10;
const PRIMARY_BYTES: u64 = 48 << 20;
const EXTRA_BYTES: u64 = 8 << 20;
const MAX_WINDOWS: usize = 3;
const MAX_BYTES: u64 = PRIMARY_BYTES + 2 * EXTRA_BYTES;

struct Window {
    gpu: usize,
    buffer: Arc<Buffer>,
}

static WINDOWS: Mutex<BTreeMap<u64, Window>> = Mutex::new(BTreeMap::new());

pub(crate) fn compact_private_imports() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_COMPACT_PRIVATE_ROOT_IMPORTS").is_none_or(|v| v != "0"))
}

pub(crate) fn private_tile() -> u64 {
    static BYTES: OnceLock<u64> = OnceLock::new();
    *BYTES.get_or_init(|| {
        if let Ok(raw) = std::env::var("OLDWOLF_PRIVATE_ROOT_TILE_KIB")
            && let Ok(kib) = raw.trim().parse::<u64>()
            && kib > 0
        {
            return (kib << 10).clamp(64 << 10, TILE).next_multiple_of(64 << 10);
        }
        if compact_private_imports() && direct_xmem() {
            COMPACT_DIRECT_TILE
        } else {
            TILE
        }
    })
}

fn compact_import_end(limit: u64, required_end: u64) -> u64 {
    compact_import_end_with(limit, required_end, TILE)
}

fn compact_import_end_with(limit: u64, required_end: u64, tile: u64) -> u64 {
    limit.min(required_end.checked_next_multiple_of(tile).unwrap_or(limit))
}

pub(crate) fn copy_on_miss() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("OLDWOLF_ROOT_IMPORT_FALLBACK").is_none_or(|v| v != "0"))
}

/// Keep XMem section views on their direct mappings. Private title allocations
/// can use the existing copy path when their host import cannot be created.
pub(crate) fn copy_on_import_miss(address: u64) -> bool {
    copy_on_miss()
        && (!direct_xmem()
            || super::root_allocation(address)
                .is_some_and(|(_, _, kind, _, _)| kind == "title-allocation"))
}

pub(super) fn minimal_xmem_imports() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    direct_xmem() && *ENABLED.get_or_init(|| {
        std::env::var_os("OLDWOLF_MINIMAL_XMEM_ROOT_IMPORTS").is_none_or(|v| v != "0")
    })
}

pub(crate) fn direct_xmem() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    enabled() && *ENABLED.get_or_init(|| {
        std::env::var_os("OLDWOLF_XMEM_DIRECT_ROOTS").is_none_or(|v| v != "0")
    })
}

pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    crate::copy_backing::enabled()
        && *ENABLED.get_or_init(|| {
            std::env::var_os("OLDWOLF_ROOT_IN_PLACE").is_none_or(|v| v != "0")
                && std::env::var_os("OLDWOLF_ROOT_FALLBACK").is_none_or(|v| v != "0")
        })
}

fn find(
    windows: &BTreeMap<u64, Window>,
    gpu: usize,
    address: u64,
    end: u64,
) -> Option<(u64, Arc<Buffer>)> {
    let (&start, window) = windows.range(..=address).next_back()?;
    (window.gpu == gpu && end <= start + window.buffer.size).then(|| (start, window.buffer.clone()))
}

// The caller holds the title mapping read lock until it converts this
// temporary reference into a weak reference for the recorded command.
pub(crate) struct Binding {
    pub(crate) buffer: Arc<Buffer>,
    pub(crate) offset: u64,
    pub(crate) guest: u64,
    pub(crate) bytes: u64,
    pub(crate) physical: Option<(u64, u64)>,
}

pub(crate) fn lookup(gpu: &Arc<Gpu>, address: u64, bytes: u64) -> Option<Binding> {
    lookup_root(gpu, address, bytes, false)
}

pub(crate) fn lookup_root(gpu: &Arc<Gpu>, address: u64, bytes: u64, is_cbv: bool) -> Option<Binding> {
    // Core memory: the title view's section import (or its region's sparse
    // buffer) is the root's home; no window import, no VirtualQuery.
    if crate::guest::core_memory::enabled() {
        let resolved = if is_cbv {
            crate::guest::core_memory::resolve_cbv(gpu, address, bytes)
        } else {
            crate::guest::core_memory::resolve(gpu, address, bytes)
        };
        if let Some((buffer, offset)) = resolved {
            return Some(Binding { buffer, offset, guest: address, bytes, physical: None });
        }
    }
    if let Some((start, buffer)) = {
        let windows = WINDOWS.lock().unwrap_or_else(|e| e.into_inner());
        find(&windows, Arc::as_ptr(gpu) as usize, address, address.checked_add(bytes)?)
    } {
        let (guest, admitted) = if direct_xmem() { (address, bytes) } else { (start, buffer.size) };
        return Some(Binding { offset: address - start, guest, bytes: admitted, buffer, physical: None });
    }
    if !direct_xmem() {
        return None;
    }
    let state = super::BRIDGE.0.lock().unwrap_or_else(|e| e.into_inner());
    let (window, buffer, offset) = state.direct_xmem_slot(gpu, address, bytes)?;
    Some(Binding { buffer, offset, guest: address, bytes, physical: Some((window.generation, window.offset)) })
}

struct Request {
    gpu: Arc<Gpu>,
    address: u64,
    bytes: u64,
    done: mpsc::SyncSender<Result<Binding>>,
}

static ROOT_HOST_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub(crate) fn epoch() -> u64 {
    ROOT_HOST_EPOCH.load(std::sync::atomic::Ordering::Acquire)
}

/// Cache misses share one worker. The recording thread holds a mapping read
/// lease through the reply. Ordinary binds only do interval lookups.
pub(crate) fn admit(gpu: &Arc<Gpu>, address: u64, bytes: u64) -> Result<()> {
    if crate::guest::core_memory::enabled()
        && crate::guest::core_memory::readers::for_a_copy(|| crate::guest::core_memory::resolve(gpu, address, bytes)).0.is_some()
    {
        return Ok(());
    }
    if !direct_xmem() {
        let r = resolve_private(gpu, address, bytes).map(|_| ());
        if r.is_ok() {
            ROOT_HOST_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
        return r;
    }
    if lookup(gpu, address, bytes).is_some() {
        return Ok(());
    }
    static WORKER: OnceLock<Option<mpsc::SyncSender<Request>>> = OnceLock::new();
    let worker = WORKER.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel::<Request>(32);
        std::thread::Builder::new().name("oldwolf-root-import".into()).spawn(move || {
            while let Ok(Request { gpu, address, bytes, done }) = rx.recv() {
                let result = if super::root_allocation(address).is_some_and(|(_, _, kind, _, _)| kind == "xmem-view") {
                    super::import_direct_xmem(&gpu, address, bytes).map(|(window, buffer, offset)| Binding {
                        buffer, offset, guest: address, bytes, physical: Some((window.generation, window.offset)),
                    })
                } else {
                    resolve_private(&gpu, address, bytes).map(|(start, buffer)| Binding {
                        offset: address - start, guest: start, bytes: buffer.size, buffer, physical: None,
                    })
                };
                if result.is_ok() {
                    ROOT_HOST_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
                }
                let _ = done.send(result);
            }
        }).ok()?;
        Some(tx)
    }).as_ref().context("start raw-root import worker")?;
    let (done, result) = mpsc::sync_channel(1);
    worker.send(Request { gpu: gpu.clone(), address, bytes, done }).ok().context("raw-root import worker stopped")?;
    result.recv().context("raw-root import worker did not return")??;
    Ok(())
}

fn resolve_private(gpu: &Arc<Gpu>, address: u64, bytes: u64) -> Result<(u64, Arc<Buffer>)> {
    let end = address.checked_add(bytes).context("root range overflow")?;
    let owner = Arc::as_ptr(gpu) as usize;
    let mut windows = WINDOWS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(window) = find(&windows, owner, address, end) {
        return Ok(window);
    }
    let (max_windows, max_bytes) = if direct_xmem() { (256, 256 << 20) } else { (MAX_WINDOWS, MAX_BYTES) };
    ensure!(windows.len() < max_windows, "raw root in-place window limit reached");

    let alignment = gpu
        .host_alignment
        .context("Vulkan host import unavailable")?
        .max(64 << 10) as u64;
    let (base, size, kind, _, _) =
        super::root_allocation(address).context("root lost its title allocation")?;
    ensure!(
        kind == "title-allocation",
        "in-place root import requires private title pages ({kind})"
    );
    let required_start = address / alignment * alignment;
    let required_end = end
        .checked_next_multiple_of(alignment)
        .context("root window overflow")?;
    let previous_end = windows
        .range(..=address)
        .next_back()
        .map_or(0, |(&at, window)| at + window.buffer.size);
    let next_start = windows
        .range(address..)
        .next()
        .map_or(u64::MAX, |(&at, _)| at);
    ensure!(
        required_start >= base.max(previous_end) && required_end <= (base + size).min(next_start),
        "raw root range overlaps another host import or crosses its allocation",
    );

    let tile_bytes = private_tile().max(alignment);
    let tile = address / tile_bytes * tile_bytes;
    let start = tile
        .min(required_start)
        .max(base)
        .max(previous_end)
        .next_multiple_of(alignment);
    let imported_bytes: u64 = windows.values().map(|window| window.buffer.size).sum();
    let budget = if windows.is_empty() {
        // Keep adjacent roots such as d74bf5b40..d74ff5b40 on the same
        // buffer as the primary range instead of splitting at d74c00000.
        PRIMARY_BYTES + if direct_xmem() || copy_on_miss() { EXTRA_BYTES } else { 0 }
    } else if direct_xmem() && windows.len() >= 2 {
        // Keep later clusters importable even when the initial two windows
        // already occupy the old 64 MiB budget.
        (2 * EXTRA_BYTES).max(required_end - start)
    } else {
        EXTRA_BYTES
    }
    .min(max_bytes.saturating_sub(imported_bytes));
    let stop = (start + budget).min(base + size).min(next_start);
    let stop = if compact_private_imports() { compact_import_end_with(stop, required_end, tile_bytes) } else { stop };
    let stop = stop / alignment * alignment;
    ensure!(
        stop >= required_end,
        "raw root window exceeds the import budget"
    );
    write_watch::exclude_in_place(start, stop);

    let range = writable_private_run(start, stop, required_start, required_end, alignment);
    let Some((first, last)) = range else {
        write_watch::include_after_in_place(start);
        anyhow::bail!("raw root window lacks committed read-write private title pages");
    };
    write_watch::clip_in_place(start, first, last);
    let (start, stop) = (first, last);
    let mut buffer = match Buffer::from_raw_root_host(gpu, start as usize, stop - start) {
        Ok(buffer) => buffer,
        Err(error) => {
            write_watch::include_after_in_place(start);
            return Err(error).with_context(|| format!("raw root import {start:#x}..{stop:#x}"));
        }
    };
    buffer.note_title_import(
        0,
        start as usize,
        (stop - start) as usize,
        "raw-root-in-place",
    );
    let buffer = Arc::new(buffer);
    windows.insert(
        start,
        Window {
            gpu: owner,
            buffer: buffer.clone(),
        },
    );
    eprintln!(
        "oldwolf root in place | range={start:#x}..{stop:#x} allocation={base:#x}+{size:#x} \
         first_root={address:#x}+{bytes:#x} live_windows={}/{}",
        windows.len(),
        max_windows
    );
    Ok((start, buffer))
}

#[cfg(test)]
mod tests {
    use super::{COMPACT_DIRECT_TILE, TILE, compact_import_end, compact_import_end_with};

    #[test]
    fn compact_import_covers_demand_and_respects_existing_window_boundary() {
        assert_eq!(compact_import_end(14 * TILE, TILE - 0x10000), TILE);
        assert_eq!(compact_import_end(14 * TILE, TILE), TILE);
        assert_eq!(compact_import_end(14 * TILE, TILE + 0x10000), 2 * TILE);
        assert_eq!(compact_import_end(TILE + 0x20000, TILE + 0x10000), TILE + 0x20000);
    }

    #[test]
    fn compact_direct_tile_limits_exclusion_blast_radius() {
        let base = 0xda28_0000u64; // 256 KiB aligned
        let first_root_end = base + 0x4_0000; // 256 KiB
        assert_eq!(
            compact_import_end_with(base + (8 << 20), first_root_end, COMPACT_DIRECT_TILE),
            base + COMPACT_DIRECT_TILE
        );
        // A 64 KiB root rounds up to 256 KiB instead of 4 MiB.
        assert_eq!(
            compact_import_end_with(base + (8 << 20), base + 0x1_0000, COMPACT_DIRECT_TILE),
            base + COMPACT_DIRECT_TILE
        );
        // Unaligned allocation base still rounds to the next 256 KiB tile boundary.
        let unaligned = 0xda2a_0000u64;
        assert_eq!(
            compact_import_end_with(unaligned + (8 << 20), unaligned + 0x4_0000, COMPACT_DIRECT_TILE),
            0xda30_0000u64
        );
    }
}

// Cold path only. Clip the candidate to the committed run containing the
// root and step between Windows regions. A cache hit never calls VirtualQuery.
fn writable_private_run(
    mut at: u64,
    end: u64,
    first: u64,
    last: u64,
    alignment: u64,
) -> Option<(u64, u64)> {
    let mut start = at;
    let mut allocation = 0;
    while at < end {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        let size = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        let stop = (info.BaseAddress.addr() as u64)
            .saturating_add(info.RegionSize as u64)
            .min(end);
        if size == 0 || stop <= at {
            break;
        }
        let owner = info.AllocationBase.addr() as u64;
        let writable =
            info.State == MEM_COMMIT && info.Type == MEM_PRIVATE && info.Protect == PAGE_READWRITE;
        if !writable || owner != allocation {
            if at >= last {
                break;
            }
            if writable {
                start = at;
                allocation = owner;
            } else {
                if stop > first {
                    return None;
                }
                start = stop;
                allocation = 0;
            }
        }
        at = stop;
    }
    let start = start.next_multiple_of(alignment);
    let stop = at / alignment * alignment;
    (allocation != 0 && start <= first && stop >= last).then_some((start, stop))
}

// Called under the title mapping write lock, before the addresses can be
// released. Pending GPU submissions hold the read lock through their fence.
pub(super) fn retire(address: u64, bytes: u64) {
    if !enabled() || bytes == 0 {
        return;
    }
    let mut windows = WINDOWS.lock().unwrap_or_else(|e| e.into_inner());
    let end = address.saturating_add(bytes);
    let mut retired = Vec::new();
    windows.retain(|&start, window| {
        if start >= end || address >= start + window.buffer.size {
            return true;
        }
        window.buffer.invalidate_import();
        retired.push(start);
        false
    });
    if !retired.is_empty() {
        ROOT_HOST_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
    for start in retired {
        write_watch::include_after_in_place(start);
    }
}
