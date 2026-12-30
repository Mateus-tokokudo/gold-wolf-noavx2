//! What protection pages have, asked of just these pages (`WATCH_ASKS_PAGES`).
//!
//! `VirtualQuery` tells with it how far the pages of the same kind go on behind
//! the address, and Windows walks all of them to know: 1.4 us with 64 KiB there,
//! 20 with 4 MiB, some 400 with 64 MiB (measured on an i5-9600K). A watch over a
//! small texture in a large view paid for the view. `QueryWorkingSetEx` is told how
//! many pages to look at, 3 us for 64 KiB wherever they lie. It knows only of
//! pages that are resident; the others are asked for the old way.

use std::{
    sync::atomic::{AtomicU64, Ordering::Relaxed},
    time::Instant,
};

use windows_sys::Win32::{
    Foundation::HANDLE,
    System::{
        Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_PROTECTION_FLAGS, PAGE_READONLY, PAGE_READWRITE, VirtualQuery},
        Threading::GetCurrentProcess,
    },
};

const PAGE: u64 = 4096;
/// Pages in one call.
const AT_ONCE: usize = 128;

/// `PSAPI_WORKING_SET_EX_INFORMATION`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Page {
    address: u64,
    /// Bit 0: resident. Bits 4 to 14: its protection.
    what: u64,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn K32QueryWorkingSetEx(process: HANDLE, pages: *mut Page, bytes: u32) -> i32;
}

/// Since the last report: questions, their nanoseconds, regions `VirtualQuery`
/// told of and the KiB it walked for them, pages asked for alone, and those of
/// them that were not resident. Then watches made, and the nanoseconds of what
/// else that takes, see [`Part`].
static WORK: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

#[derive(Clone, Copy)]
pub(super) enum Part {
    /// Pages on the card go home, and copied bytes give their pages up.
    Way = 7,
    /// The list of watches, the wait for it included.
    List = 8,
    /// Where they lie in the sections, and the list of that.
    Sections = 9,
}

fn add(what: usize, n: u64) {
    WORK[what].fetch_add(n, Relaxed);
}

/// Runs `f` and counts it as `part` of a watch that is made.
pub(super) fn timed<R>(part: Part, f: impl FnOnce() -> R) -> R {
    let started = Instant::now();
    let done = f();
    add(part as usize, started.elapsed().as_nanos() as u64);
    done
}

pub(super) fn made() {
    add(6, 1);
}

pub(crate) fn report(frame: u64, frames: f64) {
    let per: [f64; 10] = std::array::from_fn(|i| WORK[i].swap(0, Relaxed) as f64 / frames.max(1.0));
    eprintln!(
        "oldwolf core2 watches made per frame | frame={frame} pages={} | made={:.1} way_ms={:.2} list_ms={:.2} sections_ms={:.2} | asked={:.1} ms={:.2} regions={:.1} behind_mib={:.1} | pages={:.0} not_resident={:.1}",
        u8::from(on()), per[6], per[7] * 1e-6, per[8] * 1e-6, per[9] * 1e-6,
        per[0], per[1] * 1e-6, per[2], per[3] / 1024.0, per[4], per[5],
    );
}

fn on() -> bool {
    crate::live::on(crate::live::Id::WatchAsksPages)
}

/// Whether all pages of the range, which begins and ends with one, are committed
/// and have a protection that `fits`.
pub(super) fn all_with(start: u64, end: u64, fits: impl Fn(PAGE_PROTECTION_FLAGS) -> bool) -> bool {
    let started = Instant::now();
    let all = if on() { by_pages(start, end, &fits) } else { by_regions(start, end, &fits) };
    add(0, 1);
    add(1, started.elapsed().as_nanos() as u64);
    all
}

/// Single-pass scan over `[start, end)`: returns `None` if any page is not
/// committed `PAGE_READWRITE | PAGE_READONLY`, otherwise returns the sorted
/// sub-ranges within `[start, end)` that are `PAGE_READONLY` (empty when all
/// pages are `PAGE_READWRITE`).
pub(super) fn scan_rw_or_ro(start: u64, end: u64) -> Option<Vec<(u64, u64)>> {
    let started = Instant::now();
    let res = if on() { scan_by_pages(start, end) } else { scan_by_regions(start, end) };
    add(0, 1);
    add(1, started.elapsed().as_nanos() as u64);
    res
}

fn push_ro(ro: &mut Vec<(u64, u64)>, from: u64, to: u64) {
    if let Some(last) = ro.last_mut()
        && last.1 == from
    {
        last.1 = to;
    } else {
        ro.push((from, to));
    }
}

fn scan_by_regions(start: u64, end: u64) -> Option<Vec<(u64, u64)>> {
    let mut ro = Vec::new();
    let mut at = start;
    while at < end {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: plain query of our own address space.
        let got = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        add(2, 1);
        add(3, info.RegionSize as u64 >> 10);
        if got == 0 || info.State != MEM_COMMIT {
            return None;
        }
        let next = (info.BaseAddress as u64 + info.RegionSize as u64).min(end);
        if info.Protect == PAGE_READONLY {
            push_ro(&mut ro, at, next);
        } else if info.Protect != PAGE_READWRITE {
            return None;
        }
        at = next;
    }
    Some(ro)
}

fn scan_by_pages(start: u64, end: u64) -> Option<Vec<(u64, u64)>> {
    let mut ro = Vec::new();
    let mut at = start;
    while at < end {
        let many = (end - at).div_ceil(PAGE).min(AT_ONCE as u64) as usize;
        let mut pages: [Page; AT_ONCE] = std::array::from_fn(|i| Page { address: at.wrapping_add(i as u64 * PAGE), what: 0 });
        // SAFETY: a plain query, about the first `many` of the list.
        if unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), pages.as_mut_ptr(), (many * size_of::<Page>()) as u32) } == 0 {
            let tail = scan_by_regions(at, end)?;
            for (a, b) in tail {
                push_ro(&mut ro, a, b);
            }
            return Some(ro);
        }
        add(4, many as u64);
        let mut known = at;
        for page in &pages[..many] {
            if page.address < known {
                continue;
            }
            if page.what & 1 != 0 {
                let prot = (page.what >> 4 & 0x7ff) as PAGE_PROTECTION_FLAGS;
                if prot == PAGE_READONLY {
                    push_ro(&mut ro, page.address, (page.address + PAGE).min(end));
                } else if prot != PAGE_READWRITE {
                    return None;
                }
            } else {
                add(5, 1);
                let mut info = MEMORY_BASIC_INFORMATION::default();
                // SAFETY: plain query of our own address space.
                let got = unsafe { VirtualQuery(page.address as *const _, &mut info, size_of_val(&info)) };
                add(2, 1);
                add(3, info.RegionSize as u64 >> 10);
                if got == 0 || info.State != MEM_COMMIT {
                    return None;
                }
                let next = (info.BaseAddress as u64 + info.RegionSize as u64).min(end);
                if info.Protect == PAGE_READONLY {
                    push_ro(&mut ro, page.address, next);
                } else if info.Protect != PAGE_READWRITE {
                    return None;
                }
                known = next;
            }
        }
        at = known.max(at + many as u64 * PAGE);
    }
    Some(ro)
}

/// The end of the region at `at`, if it fits.
fn region(at: u64, fits: &impl Fn(PAGE_PROTECTION_FLAGS) -> bool) -> Option<u64> {
    let mut info = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: plain query of our own address space.
    let got = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    add(2, 1);
    add(3, info.RegionSize as u64 >> 10);
    (got != 0 && info.State == MEM_COMMIT && fits(info.Protect)).then(|| info.BaseAddress as u64 + info.RegionSize as u64)
}

fn by_regions(start: u64, end: u64, fits: &impl Fn(PAGE_PROTECTION_FLAGS) -> bool) -> bool {
    let mut at = start;
    while at < end {
        let Some(next) = region(at, fits) else { return false };
        at = next;
    }
    true
}

fn by_pages(start: u64, end: u64, fits: &impl Fn(PAGE_PROTECTION_FLAGS) -> bool) -> bool {
    let mut at = start;
    while at < end {
        let many = (end - at).div_ceil(PAGE).min(AT_ONCE as u64) as usize;
        let mut pages: [Page; AT_ONCE] = std::array::from_fn(|i| Page { address: at.wrapping_add(i as u64 * PAGE), what: 0 });
        // SAFETY: a plain query, about the first `many` of the list.
        if unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), pages.as_mut_ptr(), (many * size_of::<Page>()) as u32) } == 0 {
            return by_regions(at, end, fits);
        }
        add(4, many as u64);
        let mut known = at;
        for page in &pages[..many] {
            if page.what & 1 != 0 {
                if !fits((page.what >> 4 & 0x7ff) as PAGE_PROTECTION_FLAGS) {
                    return false;
                }
            } else {
                add(5, 1);
                if page.address >= known {
                    let Some(next) = region(page.address, fits) else { return false };
                    known = next;
                }
            }
        }
        at = known.max(at + many as u64 * PAGE);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
        VirtualAlloc, VirtualFree, VirtualProtect,
    };

    /// Both ways say the same of pages of all kinds, touched or not.
    #[test]
    fn core_texture_pages_say_what_regions_say() {
        const PAGES: u64 = 600;
        // SAFETY: memory of the test alone, here and below.
        let base = unsafe { VirtualAlloc(std::ptr::null(), (PAGES * PAGE) as usize, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as u64;
        assert_ne!(base, 0);
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut below = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) % n
        };
        let write = |protection: PAGE_PROTECTION_FLAGS| protection == PAGE_READWRITE;
        let read = |protection: PAGE_PROTECTION_FLAGS| protection == PAGE_READWRITE || protection == PAGE_READONLY;
        let mut yes = 0;
        for round in 0..4_000 {
            let (page, many) = (below(PAGES - 8), 1 + below(8));
            let (at, bytes) = (base + page * PAGE, (many * PAGE) as usize);
            let mut old = 0;
            unsafe {
                match below(12) {
                    0 => assert_ne!(VirtualProtect(at as *const _, PAGE as usize, PAGE_READONLY, &mut old) | 1, 0),
                    1 => assert_ne!(VirtualProtect(at as *const _, PAGE as usize, PAGE_NOACCESS, &mut old) | 1, 0),
                    2 => assert_ne!(VirtualProtect(at as *const _, PAGE as usize, PAGE_EXECUTE_READWRITE, &mut old) | 1, 0),
                    3 => assert_ne!(VirtualFree(at as *mut _, PAGE as usize, MEM_DECOMMIT), 0),
                    _ => {
                        // All of it good again, and some of it touched.
                        assert!(!VirtualAlloc(at as *const _, bytes, MEM_COMMIT, PAGE_READWRITE).is_null());
                        for i in 0..many {
                            if below(2) == 0 {
                                ((at + i * PAGE) as *mut u8).write_volatile(1);
                            }
                        }
                    }
                }
            }
            let from = below(PAGES - 1);
            let to = from + 1 + below((PAGES - from).min(if round % 4 == 0 { PAGES } else { 12 }));
            let (from, to) = (base + from * PAGE, base + to.min(PAGES) * PAGE);
            for way in 0..2 {
                let ask = |pages: bool| match (way, pages) {
                    (0, true) => by_pages(from, to, &write),
                    (0, false) => by_regions(from, to, &write),
                    (_, true) => by_pages(from, to, &read),
                    (_, false) => by_regions(from, to, &read),
                };
                let (new, old) = (ask(true), ask(false));
                assert_eq!(new, old, "round {round}: {:#x}..{:#x} way {way}", from - base, to - base);
                yes += u32::from(new);
            }
        }
        assert!(yes > 400, "only {yes} said yes");
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn scan_rw_or_ro_matches_all_with_on_mixed_pages() {
        const PAGES: u64 = 64;
        // SAFETY: memory owned by the test alone.
        let base = unsafe { VirtualAlloc(std::ptr::null(), (PAGES * PAGE) as usize, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as u64;
        assert_ne!(base, 0);
        // Mark two read-only islands inside [0, 64)
        let mut old = 0;
        unsafe {
            assert_ne!(VirtualProtect((base + 4 * PAGE) as *const _, (3 * PAGE) as usize, PAGE_READONLY, &mut old), 0);
            assert_ne!(VirtualProtect((base + 20 * PAGE) as *const _, (2 * PAGE) as usize, PAGE_READONLY, &mut old), 0);
            assert_ne!(VirtualProtect((base + 40 * PAGE) as *const _, PAGE as usize, PAGE_NOACCESS, &mut old), 0);
        }
        // Pure RW slice
        assert_eq!(scan_by_regions(base, base + 4 * PAGE), Some(vec![]));
        assert_eq!(scan_by_pages(base, base + 4 * PAGE), Some(vec![]));
        // Mixed RW + RO slice
        let expected = Some(vec![(base + 4 * PAGE, base + 7 * PAGE), (base + 20 * PAGE, base + 22 * PAGE)]);
        assert_eq!(scan_by_regions(base, base + 30 * PAGE), expected);
        assert_eq!(scan_by_pages(base, base + 30 * PAGE), expected);
        // Range touching NOACCESS fails immediately
        assert_eq!(scan_by_regions(base, base + 45 * PAGE), None);
        assert_eq!(scan_by_pages(base, base + 45 * PAGE), None);
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }
}