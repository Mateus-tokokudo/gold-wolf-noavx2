//! Reads title memory that may not be there, without the kernel
//! (`READS_HERE`).
//!
//! `ReadProcessMemory` on ourselves is a system call each time, and the small
//! looks at textures are many: 16 words from all over each one copied in the
//! last 120 frames, whenever a shader samples it. Here the bytes are read
//! plainly, and an access violation in these few instructions, and nowhere
//! else, ends the copy.

use std::sync::OnceLock;

use windows_sys::Win32::{
    Foundation::{EXCEPTION_ACCESS_VIOLATION, STATUS_GUARD_PAGE_VIOLATION, STATUS_IN_PAGE_ERROR},
    System::{
        Diagnostics::Debug::{AddVectoredExceptionHandler, EXCEPTION_POINTERS},
        Memory::{MEMORY_BASIC_INFORMATION, PAGE_GUARD, VirtualProtect, VirtualQuery},
    },
};

const CONTINUE_EXECUTION: i32 = -1;
const CONTINUE_SEARCH: i32 = 0;

// rcx: to, rdx: from, r8: bytes. 1 in eax when all are there. A leaf without a
// frame: only registers a call may change.
std::arch::global_asm!(
    ".text",
    ".globl ow_safe_read",
    "ow_safe_read:",
    "cmp r8, 16",
    "jb 3f",
    "2:",
    "movdqu xmm0, [rdx]",
    "movdqu [rcx], xmm0",
    "add rdx, 16",
    "add rcx, 16",
    "sub r8, 16",
    "cmp r8, 16",
    "jae 2b",
    "3:",
    "test r8, r8",
    "jz 5f",
    "4:",
    "mov al, [rdx]",
    "mov [rcx], al",
    "inc rdx",
    "inc rcx",
    "dec r8",
    "jnz 4b",
    "5:",
    "mov eax, 1",
    "ret",
    // The same for whole lines from a multiple of 16. The title's memory for the
    // card is write combined, so nothing of it is in a cache and every load goes
    // to the memory: these four fetch a line once and not four times. The fence
    // keeps a line that is still in a buffer from being taken for what is there.
    ".globl ow_safe_read_lines",
    "ow_safe_read_lines:",
    "mfence",
    "6:",
    "movntdqa xmm0, [rdx]",
    "movntdqa xmm1, [rdx + 16]",
    "movntdqa xmm2, [rdx + 32]",
    "movntdqa xmm3, [rdx + 48]",
    "movdqu [rcx], xmm0",
    "movdqu [rcx + 16], xmm1",
    "movdqu [rcx + 32], xmm2",
    "movdqu [rcx + 48], xmm3",
    "add rdx, 64",
    "add rcx, 64",
    "sub r8, 64",
    "jnz 6b",
    "mov eax, 1",
    "ret",
    ".globl ow_safe_read_failed",
    "ow_safe_read_failed:",
    "xor eax, eax",
    "ret",
);

unsafe extern "C" {
    fn ow_safe_read(to: *mut u8, from: *const u8, bytes: usize) -> u32;
    fn ow_safe_read_lines(to: *mut u8, from: *const u8, bytes: usize) -> u32;
    fn ow_safe_read_failed();
}

fn ready() -> bool {
    static READY: OnceLock<bool> = OnceLock::new();
    // SAFETY: a handler for the whole process that is never removed.
    *READY.get_or_init(|| unsafe { !AddVectoredExceptionHandler(1, Some(fault)).is_null() })
}

unsafe extern "system" fn fault(info: *mut EXCEPTION_POINTERS) -> i32 {
    // SAFETY: the system passes the exception being dispatched.
    let (record, context) = unsafe { (&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) };
    let code = ow_safe_read as *const () as u64..ow_safe_read_failed as *const () as u64;
    if !code.contains(&context.Rip) {
        return CONTINUE_SEARCH;
    }
    match record.ExceptionCode {
        EXCEPTION_ACCESS_VIOLATION | STATUS_IN_PAGE_ERROR => {}
        STATUS_GUARD_PAGE_VIOLATION => {
            // Whoever reports one takes its mark away: it gets it back.
            let at = record.ExceptionInformation[1] as *const _;
            let mut page = MEMORY_BASIC_INFORMATION::default();
            let mut old = 0;
            // SAFETY: a query, and the page's own protection once more.
            unsafe {
                if VirtualQuery(at, &mut page, size_of_val(&page)) != 0 {
                    VirtualProtect(at, 1, page.Protect | PAGE_GUARD, &mut old);
                }
            }
        }
        _ => return CONTINUE_SEARCH,
    }
    context.Rip = code.end;
    CONTINUE_EXECUTION
}

/// Copies the bytes at `address` as they are now. False when some are not there
/// or not to be read; `bytes` can have a part of them then.
pub(crate) fn read(address: u64, bytes: &mut [u8]) -> bool {
    if crate::live::on(crate::live::Id::ReadsByLine) {
        return read_by_line(address, bytes);
    }
    // SAFETY: `bytes` is ours; what goes wrong at `address` ends in `fault`.
    ready() && unsafe { ow_safe_read(bytes.as_mut_ptr(), address as *const u8, bytes.len()) } != 0
}

/// [`read`] with `READS_BY_LINE`.
fn read_by_line(address: u64, bytes: &mut [u8]) -> bool {
    let lines = if address.is_multiple_of(16) { bytes.len() & !63 } else { 0 };
    let (first, rest) = bytes.split_at_mut(lines);
    // SAFETY: as in `read`; the lines are whole, and there is one at least.
    ready()
        && (first.is_empty()
            || unsafe { ow_safe_read_lines(first.as_mut_ptr(), address as *const u8, first.len()) } != 0)
        && unsafe { ow_safe_read(rest.as_mut_ptr(), address.wrapping_add(lines as u64) as *const u8, rest.len()) } != 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    #[test]
    fn what_is_not_there_is_no_and_not_a_crash() {
        let mut old = 0;
        // SAFETY: pages of this test alone.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), 4 << 12, MEM_RESERVE, PAGE_READWRITE).cast::<u8>();
            assert!(!VirtualAlloc(base.cast(), 3 << 12, MEM_COMMIT, PAGE_READWRITE).is_null());
            for n in 0..3 << 12 {
                *base.add(n) = (n * 7 + n / 4096) as u8;
            }
            let at = base as u64;
            for (offset, len) in [(0, 0), (0, 1), (5, 15), (3, 16), (1, 17), (4090, 64), (100, 8000), (0, 3 << 12)] {
                let mut to = vec![0xeeu8; len + 2];
                assert!(read(at + offset as u64, &mut to[1..len + 1]));
                assert!((0..len).all(|n| to[n + 1] == *base.add(offset + n)) && to[0] == 0xee && to[len + 1] == 0xee);
            }
            for (offset, len) in [(0, 0), (0, 63), (0, 64), (16, 65), (8, 200), (4032, 130), (4096, 8192), (32, 5000)] {
                let mut to = vec![0xeeu8; len + 2];
                assert!(read_by_line(at + offset as u64, &mut to[1..len + 1]));
                assert!((0..len).all(|n| to[n + 1] == *base.add(offset + n)) && to[0] == 0xee && to[len + 1] == 0xee);
            }
            let mut to = [0u8; 256];
            assert!(!read_by_line(at + (3 << 12) - 128, &mut to) && !read_by_line(0, &mut to));
            assert!(!read_by_line(at + (3 << 12) - 64, &mut to[..65]), "the last byte is not there");
            let mut to = [0u8; 64];
            assert!(!read(at + (3 << 12) - 32, &mut to), "the last page is not there");
            assert!(!read(0x10, &mut to) && !read(u64::MAX - 8, &mut to[..4]));
            VirtualProtect(base.add(4096).cast(), 4096, PAGE_NOACCESS, &mut old);
            assert!(!read(at + 4096, &mut to) && read(at + 8192, &mut to));
            VirtualProtect(base.add(4096).cast(), 4096, PAGE_READWRITE | PAGE_GUARD, &mut old);
            assert!(!read(at + 4096, &mut to) && !read(at + 4096, &mut to), "still a guard page");
            // A guard page ends one read and is plain for a moment, so for other
            // threads it is no wall. A page that is not to be read always is.
            VirtualProtect(base.add(4096).cast(), 4096, PAGE_NOACCESS, &mut old);
            std::thread::scope(|scope| {
                for _ in 0..4 {
                    scope.spawn(|| (0..500).for_each(|_| assert!(!read(at + 4096, &mut [0u8; 8]) && read(at, &mut [0u8; 8]))));
                }
            });
            VirtualFree(base.cast(), 0, MEM_RELEASE);
        }
    }

    /// Prints what the start of a texture costs in memory of either kind.
    #[test]
    fn a_page_is_read_by_line() {
        const PAGE_WRITECOMBINE: u32 = 0x400;
        const SIZE: usize = 16 << 20;
        for (kind, protection) in [("cached", PAGE_READWRITE), ("write combined", PAGE_READWRITE | PAGE_WRITECOMBINE)] {
            // SAFETY: pages of this test alone.
            let base = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE | MEM_COMMIT, protection).cast::<u8>() };
            assert!(!base.is_null());
            // SAFETY: as above.
            unsafe { std::ptr::write_bytes(base, 5, SIZE) };
            let time = |bytes: usize, read: &dyn Fn(u64, &mut [u8]) -> bool| {
                let mut to = [0u8; 4096];
                let started = std::time::Instant::now();
                for n in 0..2000usize {
                    assert!(read(base as u64 + ((n * 1_052_672) % (SIZE - 4096)) as u64 / 4096 * 4096, &mut to[..bytes]));
                }
                assert!(to[..bytes].iter().all(|&byte| byte == 5));
                started.elapsed().as_nanos() / 2000
            };
            let plain = |at: u64, to: &mut [u8]| {
                // SAFETY: as in `read`.
                ready() && unsafe { ow_safe_read(to.as_mut_ptr(), at as *const u8, to.len()) } != 0
            };
            for bytes in [64, 4096] {
                println!(
                    "{kind} memory, {bytes} bytes: by 16 {} ns, by line {} ns",
                    time(bytes, &plain), time(bytes, &read_by_line),
                );
            }
            // SAFETY: nobody looks there any more.
            unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) };
        }
    }

    /// Prints what a look at 16 places costs either way.
    #[test]
    fn small_reads_cost_less_here() {
        let from = vec![3u8; 8 << 20];
        let time = |read: &dyn Fn(u64, &mut [u8])| {
            let started = std::time::Instant::now();
            for n in 0..20_000usize {
                let mut to = [0u8; 64];
                read(from.as_ptr() as u64 + (n * 4_100_864 % (from.len() - 64)) as u64, &mut to);
                std::hint::black_box(&to);
            }
            started.elapsed().as_nanos() / 20_000
        };
        let kernel = time(&|at, to| {
            let mut size = 0;
            // SAFETY: as `copy_backing::read` does it.
            unsafe {
                windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory(
                    windows_sys::Win32::System::Threading::GetCurrentProcess(),
                    at as *const _,
                    to.as_mut_ptr().cast(),
                    to.len(),
                    &mut size,
                )
            };
        });
        let here = time(&|at, to| assert!(read(at, to)));
        println!("64 bytes read: by the kernel {kernel} ns, here {here} ns");
    }
}