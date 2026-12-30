//! The room the title streams its world into (`OLDWOLF_STREAM_POOL=<MiB>`; off without it).
//!
//! What the title keeps of textures and models lies in one pool of physical pages, whose size it
//! picks by the console: 3,977 MiB on a Series S, 6,236 MiB on a Series X, each with its own shares
//! for the classes in it (game_scarlett_master.exe 1.0.2.1, image +0x2479690, called once, before
//! the pool is allocated). We say Series S, which also picks the shaders, the output and the other
//! heaps. With the small pool the title drops what it has just loaded and asks for it again seconds
//! later: more than half of what it reads while driving (runs 1783, 1800).
//!
//! Here the choice in that one place goes to the Series X shares, and the pool gets the size asked
//! for, no smaller than the Series S one and no larger than the Series X one, which is what the
//! title's own tables are made for. All else stays a Series S.

use crate::{frame_rate::Patched, resolution::Site};

/// `test al, al` behind "is this a Series S": seven moves on "not equal" take the small sizes.
const CHOICE: Site = Site { at: 0x2479699, what: "stream pool: whose shares", bytes: &[0x84, 0xc0] };
/// `xor eax, eax`: equal, so none of them moves. Whatever is in the register is not used again.
const SERIES_X: [u8; 2] = [0x31, 0xc0];
/// `mov r11, 6236 MiB`: the whole pool, as a Series X has it.
const WHOLE: Site = Site {
    at: 0x24796bc,
    what: "stream pool: size",
    bytes: &[0x49, 0xbb, 0x00, 0x00, 0xc0, 0x85, 0x01, 0x00, 0x00, 0x00],
};
const SMALL_MIB: u64 = 3977;
const LARGE_MIB: u64 = 6236;

/// The size for what the switch says; none for off or what is no number.
fn size(asked: &str) -> Option<u64> {
    asked.trim().parse::<u64>().ok().filter(|&mib| mib > SMALL_MIB).map(|mib| mib.min(LARGE_MIB))
}

fn whole(mib: u64) -> [u8; 10] {
    let mut code = [0x49, 0xbb, 0, 0, 0, 0, 0, 0, 0, 0];
    code[2..].copy_from_slice(&(mib << 20).to_le_bytes());
    code
}

/// Makes the pool as large as asked, on a Series S.
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, image: usize) {
    let Some(asked) = std::env::var_os("OLDWOLF_STREAM_POOL") else { return };
    let Some(mib) = asked.to_str().and_then(size) else {
        println!("oldwolf stream pool | off: {asked:?} is not above {SMALL_MIB} MiB");
        return;
    };
    if victory_core::console::current() != victory_core::console::Console::SeriesS {
        println!("oldwolf stream pool | the title's own: not a Series S");
        return;
    }
    // SAFETY: the caller's promise. Both or none.
    let done = unsafe {
        if [&CHOICE, &WHOLE].iter().any(|site| crate::resolution::matches(base, image, site) != Patched::Done) {
            Patched::Differs
        } else {
            match crate::resolution::write(base, image, &WHOLE, &whole(mib)) {
                Patched::Done => crate::resolution::write(base, image, &CHOICE, &SERIES_X),
                failed => failed,
            }
        }
    };
    println!("oldwolf stream pool | mib={mib} of {SMALL_MIB}: {done:?}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pool_stays_between_the_two_consoles() {
        assert_eq!(["", "0", "1", "3977", "x"].map(size), [None; 5]);
        assert_eq!(size("3978"), Some(3978));
        assert_eq!(size(" 5120 "), Some(5120));
        assert_eq!(size("99999"), Some(LARGE_MIB));
    }

    #[test]
    fn the_size_goes_where_the_titles_own_is() {
        assert_eq!(whole(LARGE_MIB), *WHOLE.bytes, "the Series X size is what is there");
        assert_eq!(whole(5120)[..2], WHOLE.bytes[..2]);
        assert_eq!(whole(5120)[2..], (5120u64 << 20).to_le_bytes());
        assert_eq!(SERIES_X.len(), CHOICE.bytes.len());
    }
}
