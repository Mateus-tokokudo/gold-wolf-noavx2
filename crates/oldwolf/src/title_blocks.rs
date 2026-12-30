//! A guard on the title's allocator of small blocks (`OLDWOLF_BLOCK_GUARD`,
//! 1 unless set to 0).
//!
//! Its blocks of one size lie in pieces of 16 KiB. A piece starts with a head
//! of 0x30 bytes or more, and the first word of the head is {offset of the
//! first free block, how many are free, a turn}. The first four bytes of a
//! free block are the offset of the next one. Whoever still writes to a block
//! that was given back changes that offset. With a 0 there the title hands out
//! the head of the piece as a block; what is stored in it becomes the next
//! offset, and from then on every thread that asks gets the same address
//! (runs 1809, 1836 and 233 ended so while pipelines were made).
//!
//! So where the title reads that offset, it is looked at first: with more
//! blocks free it has to lie in the piece and behind its head. If it does not,
//! the rest of the piece is left alone, 16 KiB at the most, and the title goes
//! on with another. Who wrote is not known here; the block's bytes, printed the
//! first times, say what it was.
//!
//! One way to get there is in the allocator itself, and closed here. Who takes a
//! block says which piece it looks at (`xchg` into one of eight places) and then
//! looks whether that piece is still the current one. Who empties the current
//! piece writes "there is none" with a plain `mov`, looks at the eight places and
//! gives the piece back. A processor may do that look before the others see the
//! `mov`: then both go on, one with a piece that is another allocator's by now.
//! With `xchg` in place of the `mov` it cannot. A model of this lost a piece in
//! use about once in 2,000 given back, and never with the `xchg`. That it is what
//! ended those runs is not proven: if the lines above still come, it is not all.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};

use super::{Code, jump, known_build, page_near, write_code};

/// `mov eax, [rbx+rdx] ; mov eax, eax` between the look at the head and the
/// `lock cmpxchg` on it. rbx: the piece, rcx: its first word, rdx: the offset
/// of the block, r8: `rcx` with one free block less (not masked yet).
/// rax, r10 and r11 are free there, and the stack is as a call wants it.
const READ: usize = 0x4da_c5bf;
const READ_BYTES: [u8; 5] = [0x8B, 0x04, 0x13, 0x89, 0xC0];

/// `mov qword [rbx+90h], 0`: the piece that is given back is not the current one
/// any more. Behind the jump that follows, rax is written before it is read.
const GIVEN_BACK: usize = 0x8a_c53e;
const GIVEN_BACK_BYTES: [u8; 11] = [0x48, 0xC7, 0x83, 0x90, 0, 0, 0, 0, 0, 0, 0];
/// `xor eax, eax ; xchg [rbx+90h], rax ; xchg ax, ax`: seen by all before the next read.
const SEEN_BY_ALL: [u8; 11] = [0x31, 0xC0, 0x48, 0x87, 0x83, 0x90, 0, 0, 0, 0x66, 0x90];

const PIECE: u64 = 0x4000;
const HEAD: u64 = 0x30;
/// Where in our page the code is; the address of [`found`] is before it.
const CODE_AT: usize = 0x40;

/// Whether `next` can be the offset of a free block when `state` is the head's first word.
#[cfg(test)]
fn sound(state: u64, next: u32) -> bool {
    (state >> 32) as u16 <= 1 || (HEAD..PIECE).contains(&u64::from(next))
}

/// The read that was there; an offset that cannot be: [`found`], then a state
/// with nothing free. If the head changed meanwhile, the title's `cmpxchg`
/// fails as ever and it looks again.
fn code(page: usize, at: usize, back: usize) -> Option<Vec<u8>> {
    let mut c = Code::new(at);
    c.put(&READ_BYTES[..3]);
    c.put(&[0x49, 0x89, 0xCA]); // mov r10, rcx
    c.put(&[0x49, 0xC1, 0xEA, 0x20]); // shr r10, 32
    c.put(&[0x66, 0x41, 0x83, 0xFA, 0x01]); // cmp r10w, 1
    c.put(&[0x76, 0x0D]); // jbe good: the last one's offset says nothing
    c.put(&[0x44, 0x8D, 0x58, 0u8.wrapping_sub(HEAD as u8)]); // lea r11d, [rax-HEAD]
    c.put(&[0x41, 0x81, 0xFB]).put(&((PIECE - HEAD) as u32).to_le_bytes()); // cmp r11d, PIECE-HEAD
    c.put(&[0x73, 0x05]); // jae bad
    let good = c.bytes.len();
    c.rip(&[0xE9], back, &[])?;
    // bad: push rcx, rdx, r8, r9 ; sub rsp, 20h
    c.put(&[0x51, 0x52, 0x41, 0x50, 0x41, 0x51, 0x48, 0x83, 0xEC, 0x20]);
    c.put(&[0x49, 0x89, 0xD0]); // mov r8, rdx
    c.put(&[0x48, 0x89, 0xCA]); // mov rdx, rcx
    c.put(&[0x48, 0x89, 0xD9]); // mov rcx, rbx
    c.put(&[0x41, 0x89, 0xC1]); // mov r9d, eax
    c.rip(&[0xFF, 0x15], page, &[])?; // call [found]
    // add rsp, 20h ; pop r9, r8, rdx, rcx ; xor eax, eax ; xor r8d, r8d
    c.put(&[0x48, 0x83, 0xC4, 0x20, 0x41, 0x59, 0x41, 0x58, 0x5A, 0x59, 0x31, 0xC0, 0x45, 0x31, 0xC0]);
    c.rip(&[0xE9], at + good, &[])?;
    Some(c.bytes)
}

/// Lines for so many finds, then for every power of two.
const LINES: u32 = 6;
static FINDS: AtomicU32 = AtomicU32::new(0);
static BASE: AtomicUsize = AtomicUsize::new(0);

/// The bytes of a block, eight at a time; an address in the title's image as `title+...`.
fn words(words: &[u64], base: u64, size: u64) -> String {
    let one = |w: &u64| match w.checked_sub(base).filter(|_| base != 0) {
        Some(far) if far < size => format!("title+{far:#x}"),
        _ => format!("{w:x}"),
    };
    words.iter().map(one).collect::<Vec<_>>().join(" ")
}

/// Called by [`code`] with a free block whose next offset cannot be.
extern "win64" fn found(piece: *const u64, state: u64, offset: u64, next: u32) {
    // Another thread took the block between the two reads: what was read is its own by now.
    // SAFETY: the title reads this word itself, before and after.
    if piece.is_null() || unsafe { piece.read_volatile() } != state {
        return;
    }
    let n = FINDS.fetch_add(1, Relaxed) + 1;
    if n > LINES && !n.is_power_of_two() {
        return;
    }
    // SAFETY: the head of the piece: the size of its blocks.
    let size = u64::from(unsafe { piece.cast::<u16>().add(0x10).read_volatile() });
    eprintln!(
        "oldwolf small blocks | a block that was given back has been written to: n={n} piece={piece:p} block=+{offset:#x} size={size:#x} next={next:#x} free={} | the rest of the piece is left out",
        (state >> 32) as u16,
    );
    if !offset.is_multiple_of(8) || size == 0 || size > 0x400 {
        return;
    }
    let base = BASE.load(Relaxed) as u64;
    // The one before it as well: its owner may have written over its end.
    for (name, at) in [("the one before", offset.wrapping_sub(size)), ("the block", offset), ("the one behind", offset + size)] {
        if at < HEAD || at > PIECE - size {
            continue;
        }
        let mut bytes = [0u64; 16];
        let count = (size / 8).clamp(1, 16) as usize;
        for (k, word) in bytes[..count].iter_mut().enumerate() {
            // SAFETY: inside the piece, whose 16 KiB the title has; whole aligned words.
            *word = unsafe { piece.add((at / 8) as usize + k).read_volatile() };
        }
        eprintln!("oldwolf small blocks |   n={n} {name} +{at:#x}: {}", words(&bytes[..count], base, u64::from(super::IMAGE_SIZE)));
    }
}

/// Makes the end of the current piece known before the look at who uses it.
///
/// # Safety
/// As for [`install`], and it is this very build.
unsafe fn close_the_gap(base: usize) {
    let at = base + GIVEN_BACK;
    // SAFETY: inside the mapped image of this very build.
    if unsafe { std::slice::from_raw_parts(at as *const u8, GIVEN_BACK_BYTES.len()) } != GIVEN_BACK_BYTES {
        println!("oldwolf small blocks | gap left open: +{GIVEN_BACK:#x} is not as expected");
        return;
    }
    // SAFETY: title code no thread runs yet, and as long as what was there.
    let done = unsafe { write_code(at, &SEEN_BY_ALL) };
    println!("oldwolf small blocks | gap at the end of a piece {}", if done { "closed" } else { "left open: could not be written" });
}

/// Hooks the read, or says why not and leaves the title as it is.
///
/// # Safety
/// `base` is the mapped title image of `size` bytes, and no title thread runs.
pub(crate) unsafe fn install(base: usize, size: u32, timestamp: u32) {
    if std::env::var_os("OLDWOLF_BLOCK_GUARD").is_some_and(|v| v == "0") {
        println!("oldwolf small blocks | guard off (OLDWOLF_BLOCK_GUARD=0)");
        return;
    }
    if !known_build(size, timestamp) {
        println!("oldwolf small blocks | guard off: another build of the title");
        return;
    }
    // SAFETY: per the caller, and asked above.
    unsafe { close_the_gap(base) };
    // SAFETY: inside the mapped image of this very build.
    if unsafe { std::slice::from_raw_parts((base + READ) as *const u8, READ_BYTES.len()) } != READ_BYTES {
        println!("oldwolf small blocks | guard off: +{READ:#x} is not as expected");
        return;
    }
    let Some(page) = page_near(base, size as usize) else {
        println!("oldwolf small blocks | guard off: no page near the image");
        return;
    };
    let (Some(ours), Some(there)) = (
        code(page, page + CODE_AT, base + READ + READ_BYTES.len()),
        jump(base + READ, page + CODE_AT, READ_BYTES.len()),
    ) else {
        println!("oldwolf small blocks | guard off: the place is out of reach");
        return;
    };
    BASE.store(base, Relaxed);
    // SAFETY: our own page, then title code no thread runs yet.
    unsafe {
        (page as *mut usize).write(found as *const () as usize);
        std::ptr::copy_nonoverlapping(ours.as_ptr(), (page + CODE_AT) as *mut u8, ours.len());
        if !write_code(base + READ, &there) {
            println!("oldwolf small blocks | guard off: +{READ:#x} could not be written");
            return;
        }
    }
    println!("oldwolf small blocks | guard on");
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static SEEN: Mutex<Vec<(u64, u64, u32)>> = Mutex::new(Vec::new());

    extern "win64" fn seen(_piece: *const u64, state: u64, offset: u64, next: u32) {
        SEEN.lock().unwrap().push((state, offset, next));
    }

    /// Runs our code for real, on a stand-in for the title's few instructions.
    #[test]
    fn blocks_code_lets_only_sound_offsets_through() {
        type Take = unsafe extern "win64" fn(*const u64, u64, u64) -> u64;
        const BLOCK: u64 = 0x80;
        let page = page_near(blocks_code_lets_only_sound_offsets_through as *const () as usize & !0xFFFF, 0x10_0000).unwrap();
        let put = |at: usize, bytes: &[u8]| {
            // SAFETY: our own test page.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len()) };
        };
        let mask = 0xffff_0000_0000u64.to_le_bytes();
        let mut host = Code::new(page + 0x800);
        // push rbx ; mov rbx, rcx ; mov rcx, rdx ; mov rdx, r8 ; mov r8, mask ; add r8, rcx ; mov r9, mask
        host.put(&[0x53, 0x48, 0x89, 0xCB, 0x48, 0x89, 0xD1, 0x4C, 0x89, 0xC2, 0x49, 0xB8]).put(&mask);
        host.put(&[0x49, 0x01, 0xC8, 0x49, 0xB9]).put(&mask);
        let read = host.at + host.bytes.len();
        host.put(&READ_BYTES);
        // and r8, r9 ; or r8, rax ; mov rax, r8 ; xor rax, rcx ; xor rax, rdx ; pop rbx ; ret
        host.put(&[0x4D, 0x21, 0xC8, 0x49, 0x09, 0xC0, 0x4C, 0x89, 0xC0, 0x48, 0x31, 0xC8, 0x48, 0x31, 0xD0, 0x5B, 0xC3]);
        put(host.at, &host.bytes);
        let mut piece = vec![0u64; PIECE as usize / 8];
        let mut run = |state: u64, next: u32| {
            piece[BLOCK as usize / 8] = u64::from(next);
            // SAFETY: code made above, with the win64 way of calling.
            unsafe { std::mem::transmute::<usize, Take>(page + 0x800)(piece.as_ptr(), state, BLOCK) }
        };
        let state = |turn: u64, free: u64| turn << 48 | free << 32 | BLOCK;
        let cases = [
            (state(7, 5), 0xc0),
            (state(7, 5), 0x30),
            (state(7, 5), 0x3fff),
            (state(7, 1), 0),
            (state(9, 1), 0xdead_beef),
            (state(7, 2), 0),
            (state(7, 200), 1),
            (state(7, 5), 0x2f),
            (state(7, 5), 0x4000),
            (state(0xffff, 5), 0xc867_ceb8),
            (state(3, 0xffff), 0),
        ];
        let own: Vec<u64> = cases.iter().map(|&(s, next)| run(s, next)).collect();
        // SAFETY: our own test page.
        unsafe { (page as *mut usize).write(seen as *const () as usize) };
        put(page + CODE_AT, &code(page, page + CODE_AT, read + READ_BYTES.len()).unwrap());
        put(read, &jump(read, page + CODE_AT, READ_BYTES.len()).unwrap());
        for (&(s, next), own) in cases.iter().zip(own) {
            SEEN.lock().unwrap().clear();
            let got = run(s, next);
            let told = std::mem::take(&mut *SEEN.lock().unwrap());
            if sound(s, next) {
                assert_eq!((got, told.len()), (own, 0), "{s:#x} {next:#x}");
            } else {
                assert_eq!(got, s ^ BLOCK, "{s:#x} {next:#x}: nothing free, the registers as they were");
                assert_eq!(told, [(s, BLOCK, next)]);
            }
        }
        assert_eq!(cases.iter().filter(|c| !sound(c.0, c.1)).count(), 6);
    }

    /// Both ways to say that there is no current piece write the same.
    #[test]
    fn blocks_the_gap_is_closed_by_code_that_does_the_same() {
        type End = unsafe extern "win64" fn(*mut u64);
        let near = blocks_the_gap_is_closed_by_code_that_does_the_same as *const () as usize & !0xFFFF;
        let page = page_near(near, 0x10_0000).unwrap();
        for bytes in [GIVEN_BACK_BYTES, SEEN_BY_ALL] {
            let mut host = Code::new(page);
            // push rbx ; mov rbx, rcx ; ... ; pop rbx ; ret
            host.put(&[0x53, 0x48, 0x89, 0xCB]).put(&bytes).put(&[0x5B, 0xC3]);
            let mut allocator: [u64; 24] = std::array::from_fn(|k| k as u64 + 1);
            // SAFETY: our own test page, code made above, and 0x90 is inside.
            unsafe {
                std::ptr::copy_nonoverlapping(host.bytes.as_ptr(), page as *mut u8, host.bytes.len());
                std::mem::transmute::<usize, End>(page)(allocator.as_mut_ptr());
            }
            assert!(allocator.iter().enumerate().all(|(k, &word)| word == if k == 0x90 / 8 { 0 } else { k as u64 + 1 }));
        }
    }

    #[test]
    fn blocks_code_out_of_reach_is_refused() {
        assert!(code(0x1_4000_0000, 0x1_4000_0040, 0x2_4000_0000).is_none());
    }

    #[test]
    fn blocks_words_name_the_titles_places() {
        assert_eq!(words(&[0, 0x7ff8_0000_1234, 0x9_0769_0040], 0x7ff8_0000_0000, 0x10_0000), "0 title+0x1234 907690040");
        assert_eq!(words(&[0x1234], 0, 0x10_0000), "1234");
    }
}
