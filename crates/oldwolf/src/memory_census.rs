//! Address-space accounting on the 30-second reporter thread.
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{LazyLock, Mutex, OnceLock},
};

#[cfg(test)]
static TEST_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Opt-in gate for the 30-second address-space census (`HeapSummary(GetProcessHeap())`
/// + full `VirtualQuery` walk). Off by default so the periodic reporter never acquires
/// the Windows default-heap lock on a live multi-GiB heap; set `OLDWOLF_MEMORY_CENSUS=1`
/// to re-enable it.
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    match TEST_OVERRIDE.load(std::sync::atomic::Ordering::Acquire) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_MEMORY_CENSUS").is_some_and(|v| v == "1"))
}

#[cfg(test)]
pub(crate) struct TestEnabledGuard(u8);

#[cfg(test)]
impl TestEnabledGuard {
    pub(crate) fn set(on: bool) -> Self {
        let prev = TEST_OVERRIDE.swap(if on { 2 } else { 1 }, std::sync::atomic::Ordering::AcqRel);
        Self(prev)
    }
}

#[cfg(test)]
impl Drop for TestEnabledGuard {
    fn drop(&mut self) {
        TEST_OVERRIDE.store(self.0, std::sync::atomic::Ordering::Release);
    }
}

use windows_sys::Win32::{
    Foundation::HANDLE,
    System::{
        LibraryLoader::{GetModuleHandleW, GetProcAddress},
        Memory::{
            GetProcessHeap, GetProcessHeaps, HEAP_SUMMARY, MEM_COMMIT, MEM_IMAGE,
            MEM_MAPPED, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, VirtualQuery,
        },
    },
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Owner {
    Title,
    Vulkan,
}

static OWNERS: LazyLock<Mutex<BTreeMap<usize, Owner>>> = LazyLock::new(Mutex::default);

fn query(address: usize) -> Option<MEMORY_BASIC_INFORMATION> {
    let mut info = MEMORY_BASIC_INFORMATION::default();
    let found = unsafe { VirtualQuery(address as *const _, &mut info, size_of_val(&info)) };
    (found != 0).then_some(info)
}

pub(crate) fn record(address: usize, owner: Owner) {
    if enabled() && crate::image_memory::scratch_budget() && address != 0
        && let Some(info) = query(address)
    {
        OWNERS.lock().unwrap_or_else(|e| e.into_inner()).insert(info.AllocationBase.addr(), owner);
    }
}

pub(crate) fn release(address: usize, owner: Owner) {
    if enabled() && crate::image_memory::scratch_budget() {
        let mut owners = OWNERS.lock().unwrap_or_else(|e| e.into_inner());
        if owners.get(&address) == Some(&owner) {
            owners.remove(&address);
        }
    }
}

#[derive(Default)]
pub(crate) struct Bytes {
    pub(crate) title_private: u64,
    pub(crate) vulkan_private: u64,
    pub(crate) heap_base_private: u64,
    pub(crate) other_private: u64,
    pub(crate) section_mapped: u64,
    pub(crate) image_mapped: u64,
    pub(crate) default_heap_committed: Option<u64>,
    pub(crate) heaps_seen: usize,
    pub(crate) largest_other: Vec<(usize, u64, u32)>,
}

fn default_heap_committed() -> Option<u64> {
    type HeapSummary = unsafe extern "system" fn(HANDLE, u32, *mut HEAP_SUMMARY) -> i32;
    static SUMMARY: OnceLock<Option<HeapSummary>> = OnceLock::new();
    let summarize = (*SUMMARY.get_or_init(|| unsafe {
        let dll = windows_sys::w!("kernel32.dll");
        let module = GetModuleHandleW(dll);
        if module.is_null() {
            return None;
        }
        GetProcAddress(module, c"HeapSummary".as_ptr().cast())
            .map(|function| std::mem::transmute::<unsafe extern "system" fn() -> isize, HeapSummary>(function))
    }))?;
    let mut summary = HEAP_SUMMARY { cb: size_of::<HEAP_SUMMARY>() as u32, ..Default::default() };
    // Handles returned from GetProcessHeaps can belong to other components
    // and expire concurrently. The process default heap has process lifetime.
    (unsafe { summarize(GetProcessHeap(), 0, &mut summary) } != 0).then_some(summary.cbCommitted as u64)
}

pub(crate) fn sample() -> Bytes {
    // Clone metadata only. Driver and title threads keep their normal
    // allocation paths while the reporter walks virtual regions.
    let owners = OWNERS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let mut heaps = vec![std::ptr::null_mut(); unsafe { GetProcessHeaps(0, std::ptr::null_mut()) } as usize];
    let seen = unsafe { GetProcessHeaps(heaps.len() as u32, heaps.as_mut_ptr()) } as usize;
    let heap_bases: BTreeSet<_> = if seen <= heaps.len() {
        heaps[..seen].iter().map(|heap| heap.addr()).collect()
    } else {
        BTreeSet::new()
    };
    let mut address = 0;
    let mut bytes = Bytes {
        heaps_seen: seen,
        default_heap_committed: default_heap_committed(),
        ..Bytes::default()
    };
    let mut other_allocations = BTreeMap::<usize, (u64, u32)>::new();
    while let Some(info) = query(address) {
        let end = info.BaseAddress.addr().saturating_add(info.RegionSize);
        if end <= address {
            break;
        }
        address = end;
        if info.State != MEM_COMMIT {
            continue;
        }
        let count = info.RegionSize as u64;
        let base = info.AllocationBase.addr();
        match info.Type {
            MEM_PRIVATE => match owners.get(&base) {
                Some(Owner::Title) => bytes.title_private += count,
                Some(Owner::Vulkan) => bytes.vulkan_private += count,
                None if heap_bases.contains(&base) => bytes.heap_base_private += count,
                None => {
                    bytes.other_private += count;
                    let allocation = other_allocations.entry(base).or_default();
                    allocation.0 += count;
                    allocation.1 |= info.Protect;
                }
            },
            MEM_MAPPED => bytes.section_mapped += count,
            MEM_IMAGE => bytes.image_mapped += count,
            _ => {}
        }
    }
    bytes.largest_other = other_allocations.into_iter()
        .map(|(base, (commit, protection))| (base, commit, protection)).collect();
    bytes.largest_other.sort_unstable_by_key(|&(_, commit, _)| std::cmp::Reverse(commit));
    bytes.largest_other.truncate(8);
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_census_defaults_off_and_respects_gate() {
        if std::env::var_os("OLDWOLF_MEMORY_CENSUS").is_none() {
            assert!(!enabled(), "OLDWOLF_MEMORY_CENSUS must default to OFF");
        }
        {
            let _off = TestEnabledGuard::set(false);
            assert!(!enabled());
        }
        {
            let _on = TestEnabledGuard::set(true);
            assert!(enabled());
            let t0 = std::time::Instant::now();
            let snap = sample();
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            assert!(snap.heaps_seen >= 1);
            eprintln!(
                "OW-TOOL-1 cpu-only memory_census::sample() | heaps={} default_heap_commit={:?} elapsed={ms:.3}ms",
                snap.heaps_seen, snap.default_heap_committed
            );
        }
    }
}
