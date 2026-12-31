//! The title's script interpreter reads through whatever pointer a script
//! hands it. A script that got nothing for something it asked for, and does
//! not look, ends the process there. Such a read gives zeros here instead, a
//! write goes nowhere, and the log says which script instruction it was.

use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, ReadProcessMemory};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// Addresses below this belong to no object: Windows never maps them.
const NOTHING: usize = 0x1_0000;
/// After so many the script goes round in circles: a crash says more than a hang.
const MOST: u32 = 20_000;

static INTERPRETER: OnceLock<Range<usize>> = OnceLock::new();
static CURED: AtomicU32 = AtomicU32::new(0);

#[repr(align(4096))]
struct Pages(#[allow(dead_code)] [u8; NOTHING + 0x1000]);
static ZEROS: Pages = Pages([0; NOTHING + 0x1000]);
static mut NOWHERE: Pages = Pages([0; NOTHING + 0x1000]);

/// Reads and writes of nothing by the code in `interpreter` are let through.
pub fn set_script_interpreter(interpreter: Range<usize>) {
    let _ = INTERPRETER.set(interpreter);
}

/// The base register of the memory operand of the instruction in `code`.
fn base_register(code: &[u8]) -> Option<u8> {
    let mut at = 0;
    while matches!(code.get(at)?, 0x66 | 0xf0 | 0xf2 | 0xf3) {
        at += 1;
    }
    // The bit that makes the base one of r8 to r15.
    let mut high = 0;
    match *code.get(at)? {
        // VEX, two bytes: no such bit. Three bytes: the bit is stored inverted.
        0xc5 => at += 3,
        0xc4 => {
            high = !(code.get(at + 1)? >> 5) & 1;
            at += 4;
        }
        mut op => {
            if op & 0xf0 == 0x40 {
                high = op & 1;
                at += 1;
                op = *code.get(at)?;
            }
            at += 1;
            if op == 0x0f {
                at += if matches!(code.get(at)?, 0x38 | 0x3a) { 2 } else { 1 };
            }
        }
    }
    let modrm = *code.get(at)?;
    let (mode, rm) = (modrm >> 6, modrm & 7);
    let base = if rm == 4 { code.get(at + 1)? & 7 } else { rm };
    // Registers alone; no base (an address in the instruction, or beside it); the stack.
    if mode == 3 || (mode == 0 && base == 5) || (base == 4 && high == 0) {
        return None;
    }
    Some(base | high << 3)
}

fn read<const N: usize>(at: usize) -> Option<[u8; N]> {
    let (mut bytes, mut got) = ([0; N], 0);
    // SAFETY: the system copies what is readable and refuses the rest.
    let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), at as _, bytes.as_mut_ptr().cast(), N, &mut got) };
    (ok != 0 && got == N).then_some(bytes)
}

/// True if the access of `address` at `context.Rip` can be made again.
pub(crate) fn cure(context: &mut CONTEXT, address: usize, write: bool) -> bool {
    let rip = context.Rip as usize;
    if address >= NOTHING || !INTERPRETER.get().is_some_and(|code| code.contains(&rip)) {
        return false;
    }
    let Some(base) = read::<15>(rip).and_then(|code| base_register(&code)) else { return false };
    let n = CURED.fetch_add(1, Relaxed) + 1;
    if n > MOST {
        return false;
    }
    if n <= 8 || n.is_power_of_two() {
        let hex = |bytes: &[u8]| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
        let script = context.Rsi as usize;
        let before = read::<64>(script.wrapping_sub(64)).map_or_else(String::new, |b| hex(&b));
        let top = read::<8>(context.R13 as usize).map_or(0, usize::from_le_bytes);
        let stack = read::<96>(top.wrapping_sub(64)).map_or_else(String::new, |b| {
            b.chunks_exact(8).map(|v| format!(" {:x}", u64::from_le_bytes(v.try_into().unwrap()))).collect()
        });
        eprintln!(
            "oldwolf script | n={n} asked for something, got nothing and used it: {} {address:#x} at {} | script at {script:#x} thread={:#x} | code before {before} | its stack{stack}",
            if write { "write" } else { "read" },
            crate::crash::locate(rip),
            context.Rbp,
        );
    }
    let pages = if write { (&raw const NOWHERE) as u64 } else { (&raw const ZEROS) as u64 };
    let register = crate::crash::gpr(context, base);
    *register = register.wrapping_add(pages);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_base_register_is_found() {
        for (code, base) in [
            (&[0x8b, 0x12][..], Some(2)),                         // mov edx, [rdx]
            (&[0x48, 0x8b, 0x49, 0xf8], Some(1)),                 // mov rcx, [rcx-8]
            (&[0x88, 0x0c, 0x10], Some(0)),                       // mov [rax+rdx], cl
            (&[0x0f, 0xbf, 0x0c, 0x11], Some(1)),                 // movsx ecx, word [rcx+rdx]
            (&[0x4d, 0x8b, 0x00], Some(8)),                       // mov r8, [r8]
            (&[0xc5, 0xfb, 0x10, 0x01], Some(1)),                 // vmovsd xmm0, [rcx]
            (&[0xc4, 0xc1, 0x7b, 0x10, 0x00], Some(8)),           // vmovsd xmm0, [r8]
            (&[0x89, 0xc8], None),                                // mov eax, ecx
            (&[0x8b, 0x05, 1, 0, 0, 0], None),                    // mov eax, [rip+1]
            (&[0x8b, 0x04, 0x24], None),                          // mov eax, [rsp]
        ] {
            assert_eq!(base_register(code), base, "{code:02x?}");
        }
    }

    #[test]
    fn nothing_reads_as_zero_in_the_interpreter_only() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc};
        // mov edx, [rdx] (the instruction of the crash); mov eax, edx; ret.
        // SAFETY: a fresh page of ours.
        let at = unsafe {
            let page = VirtualAlloc(std::ptr::null(), 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE);
            assert!(!page.is_null());
            page.cast::<[u8; 5]>().write([0x8b, 0x12, 0x89, 0xd0, 0xc3]);
            page as usize
        };
        // SAFETY: a zeroed context is valid.
        let mut context: CONTEXT = unsafe { std::mem::zeroed() };
        (context.Rip, context.Rdx) = (at as u64, 0x2c);
        assert!(!cure(&mut context, 0x2c, false), "no interpreter is known yet");
        set_script_interpreter(at..at + 2);
        assert!(!cure(&mut context, 0x12_3456, false), "a real address stays a crash");
        assert!(cure(&mut context, 0x2c, false));
        // SAFETY: the register points into our zeros now.
        assert_eq!(unsafe { (context.Rdx as *const u32).read_unaligned() }, 0);
        (context.Rip, context.Rdx) = (at as u64 + 2, 0x2c);
        assert!(!cure(&mut context, 0x2c, false), "outside the interpreter");
        // The same through a real access violation: the thread goes on.
        crate::crash::report_crashes();
        // SAFETY: the page holds this function; what it reads is let through.
        let read: extern "system" fn(usize, usize) -> u32 = unsafe { std::mem::transmute(at) };
        assert_eq!(read(1, 0x2c), 0);
    }
}
