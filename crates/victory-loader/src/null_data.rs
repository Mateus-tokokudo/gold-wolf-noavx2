//! The title's script interpreter reads through whatever pointer a script
//! hands it. A script that got nothing for something it asked for, and does
//! not look, ends the process there. Such a read gives zeros here instead, a
//! write goes nowhere, and the log says which script instruction it was.

use std::fmt::Write as _;
use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use windows_sys::Win32::Storage::FileSystem::WriteFile;
use windows_sys::Win32::System::Console::{GetStdHandle, STD_ERROR_HANDLE};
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

fn word(at: usize) -> Option<usize> {
    read(at).map(usize::from_le_bytes)
}

/// A line of the log without memory of the heap; what does not fit is left out.
struct Line {
    text: [u8; 2048],
    len: usize,
}

impl std::fmt::Write for Line {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        // One byte stays free for the end of the line.
        let n = s.len().min(self.text.len() - 1 - self.len);
        self.text[self.len..][..n].copy_from_slice(&s.as_bytes()[..n]);
        self.len += n;
        Ok(())
    }
}

/// Bytes from one frame of the interpreter to that of the function it called.
const FRAME: usize = 0x38;
/// Fields of an object the log shows, 8 bytes each.
const FIELDS: usize = 24;

/// The 32-bit name (joaat, lower case) of the class of the object at `at`, and
/// how many bytes of fields follow its first 8.
fn class(at: usize) -> Option<(u32, usize)> {
    if at < NOTHING || at % 8 != 0 {
        return None;
    }
    let class = word(at)?;
    if class < NOTHING || class % 8 != 0 {
        return None;
    }
    let name = u32::from_le_bytes(read(class + 0x18)?);
    let size = u16::from_le_bytes(read(class + 0x70)?) as usize;
    (name != 0 && word(class + 0x10)? != 0 && size <= 0x1ff9).then_some((name, size))
}

/// Which script functions were running, innermost first: the script's name and
/// the place in it. Of the innermost, what its first argument holds (`this`,
/// where the function has one): the offset in the object, then `0`, the class
/// of the object there, or the bare value.
fn whose(context: &CONTEXT) -> Line {
    let mut line = Line { text: [0; 2048], len: 0 };
    let Some(mut frame) = word((context.Rbp as usize).wrapping_add(0x48)) else { return line };
    let mut at = context.Rsi as usize;
    for depth in 0..6 {
        let Some(script) = word(frame.wrapping_add(8)).filter(|s| *s >= NOTHING) else { break };
        let (Some(name), Some(code)) = (read(script.wrapping_add(0x10)), word(script.wrapping_add(0xe8))) else { break };
        let Some(place) = at.checked_sub(code).filter(|place| *place < 1 << 28) else { break };
        let _ = write!(line, "{} {:08x}+{place:x}", if depth == 0 { "in" } else { " <-" }, u32::from_le_bytes(name));
        let this = word(frame.wrapping_add(0x10)).and_then(word).unwrap_or(0);
        if let Some((name, size)) = class(this) {
            let _ = write!(line, " of a {name:08x}");
            if depth == 0 {
                let _ = write!(line, " ({size:x} bytes:");
                for offset in (8..8 + size).step_by(8).take(FIELDS) {
                    let Some(value) = word(this + offset) else { break };
                    let _ = match class(value) {
                        Some((name, _)) => write!(line, " {offset:x}=a {name:08x}"),
                        None => write!(line, " {offset:x}={value:x}"),
                    };
                }
                let _ = write!(line, ")");
            }
        }
        frame = frame.wrapping_sub(FRAME);
        // Where the caller goes on.
        let Some(back) = word(frame) else { break };
        at = back;
    }
    line
}

/// Writes `line` to the log as it is: no lock and no memory of ours.
fn say(line: &mut Line) {
    line.text[line.len] = b'\n';
    let mut written = 0;
    // SAFETY: the bytes are ours; a missing handle is refused.
    unsafe {
        WriteFile(
            GetStdHandle(STD_ERROR_HANDLE),
            line.text.as_ptr(),
            line.len as u32 + 1,
            &mut written,
            std::ptr::null_mut(),
        );
    }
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
    if n <= 8 {
        let found = whose(context);
        let mut line = Line { text: [0; 2048], len: 0 };
        let _ = write!(line, "oldwolf script whose | n={n} ");
        // The bytes are of `write!` alone; a cut in the middle of a character cannot be.
        let _ = line.write_str(std::str::from_utf8(&found.text[..found.len]).unwrap_or(""));
        say(&mut line);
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
    fn the_log_names_the_script_and_what_its_object_holds() {
        // A thread of the interpreter with two frames, as the title lays them out.
        let mut memory = Box::new([0u64; 0x200]);
        let base = memory.as_ptr() as usize;
        let at = |i: usize| (base + i * 8) as u64;
        let (thread, frames, script, outer, args, this, class_a, class_b, other) =
            (0, 0x10, 0x20, 0x40, 0x60, 0x70, 0x80, 0xa0, 0xc0);
        memory[thread + 0x48 / 8] = at(frames + FRAME / 8);
        // The caller: its place, its script, no arguments.
        memory[frames] = 0x50_0000 + 0x123;
        memory[frames + 1] = at(outer);
        let inner = frames + FRAME / 8;
        (memory[inner + 1], memory[inner + 2]) = (at(script), at(args));
        (memory[script + 2], memory[script + 0xe8 / 8]) = (0x1111_2222, 0x40_0000);
        (memory[outer + 2], memory[outer + 0xe8 / 8]) = (0x3333_4444, 0x50_0000);
        memory[args] = at(this);
        for (class, name, size) in [(class_a, 0xaaaa_0001u64, 0x20), (class_b, 0xbbbb_0002, 8)] {
            (memory[class + 2], memory[class + 3], memory[class + 0x70 / 8]) = (9, name, size);
        }
        memory[other] = at(class_b);
        // The object: another one, a number, nothing, a number that looks like an address.
        memory[this..this + 5].copy_from_slice(&[at(class_a), at(other), 5, 0, 0x7000_0000_0000]);
        // SAFETY: a zeroed context is valid.
        let mut context: CONTEXT = unsafe { std::mem::zeroed() };
        (context.Rbp, context.Rsi) = (at(thread), 0x40_0000 + 0xb3615);
        let text = |line: Line| String::from_utf8(line.text[..line.len].to_vec()).unwrap();
        assert_eq!(
            text(whose(&context)),
            "in 11112222+b3615 of a aaaa0001 (20 bytes: 8=a bbbb0002 10=5 18=0 20=700000000000) <- 33334444+123"
        );
        // What is not there is left out, and what cannot be read is not read.
        for (rbp, rsi) in [(0, 0), (1, 1), (u64::MAX - 7, 0), (0x7000_0000_0000, u64::MAX), (at(thread), 0)] {
            (context.Rbp, context.Rsi) = (rbp, rsi);
            assert_eq!(text(whose(&context)), "", "{rbp:#x}");
        }
        std::hint::black_box(&memory);
    }

    #[test]
    fn a_line_too_long_is_cut() {
        let mut line = Line { text: [0; 2048], len: 0 };
        for _ in 0..500 {
            write!(line, "{:08x}", 7).unwrap();
        }
        assert_eq!(line.len, 2047);
        say(&mut line);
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
