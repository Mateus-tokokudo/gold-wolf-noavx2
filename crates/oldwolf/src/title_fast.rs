//! Hot functions of the title in versions of ours with the same results
//! (`OLDWOLF_TITLE_FAST`), and its scene for rays at rest while no ray looks
//! at it (`OLDWOLF_RAY_SCENE_REST=1`). Both are settings of the start: the
//! code is changed before a title thread runs.
//!
//! The functions are those of [`victory_loader::recomp`]. `1` takes the ones
//! that stand alone: the title's lock and job queue (`sync`), two look-ups
//! (`lookup`) and the frame's bump allocator (`alloc`). `render` and `lod` go
//! in by name only: `render` owns two of the draw functions that
//! `NATIVE_DRAWS` hooks as well, and whoever comes second leaves them alone.

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use victory_loader::recomp;

/// The title's task for the scene of the rays (+0x16ef290) gets whether it is
/// to prepare everything: `mov ecx, ebx` -> `xor ecx, ecx`, never.
const IN_FULL: (usize, [u8; 2], [u8; 2]) = (0x93_CD9A, [0x89, 0xD9], [0x31, 0xC9]);
/// Whether it builds on a queue of its own (+0x1f91a00), a call whose answer is
/// in `al`: `xor eax, eax` and a nop, no.
const OWN_QUEUE: (usize, [u8; 5], [u8; 5]) =
    (0x325_EDD8, [0xE8, 0x23, 0x2C, 0xD3, 0xFE], [0x31, 0xC0, 0x0F, 0x1F, 0x00]);
/// What shows that these two are what they are: the task's call, its short way
/// (the title's own, for its menus), and where the answer goes.
const KNOWN: [(usize, &[u8]); 3] = [
    (0x93_CD9C, &[0xE8, 0xEF, 0x24, 0xDB, 0x00]),
    (0x16E_F2FD, &[0x84, 0xC9, 0x0F, 0x84, 0xCF, 0x28, 0x00, 0x00]),
    (0x325_EDE1, &[0x88, 0x05, 0xCB, 0xEA, 0x1A, 0x05]),
];

/// The title's room for streamed textures and models (+0x2479690), by console:
/// the first class of it as `mov eax`, and the whole as `movabs r11` for a
/// Series X, over which `cmovne r11, r9` puts the one of a Series S.
const POOL_CLASS: (usize, [u8; 5]) = (0x247_969B, [0xB8, 0x00, 0x00, 0x50, 0x40]);
const POOL_WHOLE: (usize, [u8; 10]) = (0x247_96BC, [0x49, 0xBB, 0x00, 0x00, 0xC0, 0x85, 0x01, 0x00, 0x00, 0x00]);
const POOL_PICK: (usize, [u8; 4]) = (0x247_96E2, [0x4D, 0x0F, 0x45, 0xD9]);
/// Both in MiB, on a Series S and on a Series X.
const WHOLE_MIB: [u64; 2] = [3977, 6236];
/// The least that is taken for PCs with little memory. The title's pages for it
/// are system memory the card has as well, all of them after a while.
const LEAST_MIB: u64 = 2048;
const CLASS_MIB: [u64; 2] = [1029, 1855];
/// What the title keeps about it, in bytes: the whole, what is in use, the most
/// that was, and whether something did not fit.
const POOL_SIZE: usize = 0x9C3_E060;
const POOL_USED: usize = 0x98D_26D8;
const POOL_MOST: usize = 0x75D_DB98;
const POOL_OVER: usize = 0x98D_26D0;
/// What its streamer (+0x54971f0) made of that last: use less room in bytes,
/// and the factor by which it takes less detail.
const POOL_BALANCE: usize = 0x712_9398;
const POOL_FACTOR: usize = 0x712_9384;

/// The title's image, once it is known to be the build of the places above.
static TITLE: AtomicUsize = AtomicUsize::new(0);

/// The whole room and its first class in bytes for a setting in MiB: up to that
/// of a Series X, where the class grows along, and down to [`LEAST_MIB`] with
/// the class of a Series S. That one only says how fast the streamer changes the
/// detail (+0x5497190); what it goes by is the whole less 200 MiB.
fn pool(setting: &str) -> Option<[u64; 2]> {
    let whole = setting.trim().parse::<u64>().ok().filter(|&mib| mib != 0)?.clamp(LEAST_MIB, WHOLE_MIB[1]);
    if whole == WHOLE_MIB[0] {
        return None;
    }
    let (whole, part) = (whole / 2 * 2, whole.saturating_sub(WHOLE_MIB[0]));
    let class = CLASS_MIB[0] + (CLASS_MIB[1] - CLASS_MIB[0]) * part / (WHOLE_MIB[1] - WHOLE_MIB[0]);
    Some([whole << 20, class << 20])
}

/// The code that sets this room on a Series S.
fn pool_code([whole, class]: [u64; 2]) -> ([u8; 5], [u8; 10], [u8; 4]) {
    let (mut first, mut all) = (POOL_CLASS.1, POOL_WHOLE.1);
    first[1..].copy_from_slice(&u32::try_from(class).expect("under 4 GiB").to_le_bytes());
    all[2..].copy_from_slice(&whole.to_le_bytes());
    (first, all, [0x0F, 0x1F, 0x40, 0x00])
}

/// # Safety
/// As [`install`], for the known build.
unsafe fn grow_pool(base: usize, room: [u64; 2]) {
    // SAFETY: inside the mapped image of this very build.
    let is = |at: usize, bytes: &[u8]| unsafe {
        *bytes == *std::slice::from_raw_parts((base + at) as *const u8, bytes.len())
    };
    if victory_core::console::current() != victory_core::console::Console::SeriesS
        || !is(POOL_CLASS.0, &POOL_CLASS.1)
        || !is(POOL_WHOLE.0, &POOL_WHOLE.1)
        || !is(POOL_PICK.0, &POOL_PICK.1)
    {
        println!("oldwolf title fast | the room for textures stays: not a Series S, or other code");
        return;
    }
    let (first, all, pick) = pool_code(room);
    // SAFETY: whole instructions for as many bytes of others, and no title thread runs.
    let done = unsafe {
        crate::title_look::write_code(base + POOL_CLASS.0, &first)
            && crate::title_look::write_code(base + POOL_WHOLE.0, &all)
            && crate::title_look::write_code(base + POOL_PICK.0, &pick)
    };
    println!("oldwolf title fast | room for textures: {} MiB, first class {} MiB: {done}", room[0] >> 20, room[1] >> 20);
}

/// How full the title's room for textures is, in the log.
pub(crate) fn report(frame: u64) {
    let base = TITLE.load(Relaxed);
    if base == 0 {
        return;
    }
    // SAFETY: aligned numbers in the title's data, which stays mapped.
    let word = |at: usize| unsafe { std::ptr::read_volatile((base + at) as *const i64) };
    // SAFETY: as above.
    let factor = unsafe { std::ptr::read_volatile((base + POOL_FACTOR) as *const f32) };
    // SAFETY: as above, a byte.
    let over = unsafe { std::ptr::read_volatile((base + POOL_OVER) as *const u8) };
    let mib = |at| word(at) >> 20;
    eprintln!(
        "oldwolf title pool | frame={frame} used_mib={} size_mib={} most_mib={} over={over} balance_mib={} factor={factor:.3}",
        mib(POOL_USED), mib(POOL_SIZE), mib(POOL_MOST), mib(POOL_BALANCE)
    );
}

/// The groups a setting names. An unknown name is said and left out.
fn groups(setting: &str) -> recomp::Config {
    let mut c = recomp::Config::default();
    for name in setting.split(',').map(str::trim).filter(|n| !n.is_empty()) {
        match name {
            "0" => return recomp::Config::default(),
            "1" => (c.sync, c.lookup, c.alloc) = (true, true, true),
            "sync" => c.sync = true,
            "lookup" => c.lookup = true,
            "alloc" => c.alloc = true,
            "render" => c.render = true,
            "lod" => c.lod = true,
            _ => println!("oldwolf title fast | no group {name:?}"),
        }
    }
    c
}

/// Rays that find our own trees read what the title prepares.
fn scene_rests(wanted: bool, own_trees: bool) -> bool {
    wanted && !own_trees
}

fn scene_places() -> impl Iterator<Item = (usize, &'static [u8])> {
    KNOWN.into_iter().chain([(IN_FULL.0, &IN_FULL.1[..]), (OWN_QUEUE.0, &OWN_QUEUE.1[..])])
}

fn is_on(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v == "1")
}

/// # Safety
/// `base` is the mapped title image of `size` bytes, and no title thread runs.
pub(crate) unsafe fn install(base: usize, size: u32, timestamp: u32) {
    let asked = std::env::var("OLDWOLF_TITLE_FAST").map(|v| groups(&v)).unwrap_or_default();
    let rest = scene_rests(is_on("OLDWOLF_RAY_SCENE_REST"), crate::direct::own_memory::wanted());
    if !crate::title_look::known_build(size, timestamp) {
        println!("oldwolf title fast | off: another build of the title");
        return;
    }
    TITLE.store(base, Relaxed);
    if let Some(room) = std::env::var("OLDWOLF_TITLE_POOL_MB").ok().as_deref().and_then(pool) {
        // SAFETY: per the caller.
        unsafe { grow_pool(base, room) };
    }
    if asked != recomp::Config::default() {
        // The memory group is never asked for, so its calls back stay unused.
        let none = recomp::mem::Callbacks { on_alloc: 0, on_free: 0 };
        // SAFETY: per the caller; every place compares its first bytes.
        let done = unsafe { recomp::apply_with_config(base, size as usize, 0, 1, none, asked) };
        println!(
            "oldwolf title fast | functions replaced: sync {}/5 lookup {}/2 alloc {}/3 render {}/6 lod {}/2",
            done.sync_replaced, done.lookup_replaced, done.alloc_replaced, done.render_replaced, done.lod_replaced
        );
    }
    if rest {
        // SAFETY: inside the mapped image of this very build.
        let other = scene_places().find(|(at, bytes)| {
            *bytes != unsafe { std::slice::from_raw_parts((base + at) as *const u8, bytes.len()) }
        });
        if let Some((at, _)) = other {
            println!("oldwolf title fast | the rays' scene is prepared as before: +{at:#x} is not as expected");
            return;
        }
        // SAFETY: whole instructions for as many bytes of others, and no title
        // thread runs. The first alone would be right as well.
        let done = unsafe {
            crate::title_look::write_code(base + IN_FULL.0, &IN_FULL.2)
                && crate::title_look::write_code(base + OWN_QUEUE.0, &OWN_QUEUE.2)
        };
        println!("oldwolf title fast | the rays' scene rests: {done}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn title_fast_takes_the_groups_that_are_named() {
        let none = recomp::Config::default();
        assert_eq!(groups(""), none);
        assert_eq!(groups("0"), none);
        assert_eq!(groups("nothing"), none);
        assert_eq!(groups("1"), recomp::Config { sync: true, lookup: true, alloc: true, ..none });
        assert_eq!(groups("1, render"), recomp::Config { sync: true, lookup: true, alloc: true, render: true, ..none });
        assert_eq!(groups("lod"), recomp::Config { lod: true, ..none });
        // These need the older renderer.
        let all = groups("1,render,lod,tables,ring,readback");
        assert!(!all.tables && !all.ring && all.readback == 0);
    }

    #[test]
    fn title_fast_pool_stays_between_the_consoles() {
        for none in ["", "0", "3977", "many"] {
            assert_eq!(pool(none), None, "{none:?}");
        }
        assert_eq!(pool("9000"), Some([WHOLE_MIB[1] << 20, CLASS_MIB[1] << 20]));
        assert_eq!(pool("5000"), Some([5000 << 20, 1403 << 20]));
    }

    #[test]
    fn title_fast_pool_can_be_less_than_a_series_s_has() {
        assert_eq!(pool("3072"), Some([3072 << 20, CLASS_MIB[0] << 20]));
        assert_eq!(pool("100"), Some([LEAST_MIB << 20, CLASS_MIB[0] << 20]));
        // The class stays the title's own bytes, the whole is a number of 64 bits.
        let (first, all, _) = pool_code(pool("3072").unwrap());
        assert_eq!(first, POOL_CLASS.1);
        assert_eq!(all, [0x49, 0xBB, 0x00, 0x00, 0x00, 0xC0, 0x00, 0x00, 0x00, 0x00]);
    }

    /// A Series X's numbers give the bytes the title has for it, a Series S's
    /// those it had before.
    #[test]
    fn title_fast_pool_code_is_the_titles_own() {
        let (first, all, _) = pool_code([WHOLE_MIB[1] << 20, CLASS_MIB[0] << 20]);
        assert_eq!((first, all), (POOL_CLASS.1, POOL_WHOLE.1));
        assert_eq!(POOL_CLASS.0 + 5 + 5 + 5 + 6 + 6 + 6, POOL_WHOLE.0);
    }

    #[test]
    fn title_fast_scene_rests_only_without_our_trees() {
        assert!(scene_rests(true, false));
        assert!(!scene_rests(true, true) && !scene_rests(false, false) && !scene_rests(false, true));
    }

    /// The calls and jumps lead where the comments say.
    #[test]
    fn title_fast_scene_places_belong_together() {
        let to = |at: usize, bytes: &[u8], opcode: usize| {
            let far = i32::from_le_bytes(bytes[opcode..opcode + 4].try_into().unwrap());
            (at + opcode + 4).wrapping_add_signed(far as isize)
        };
        assert_eq!(to(KNOWN[0].0, KNOWN[0].1, 1), 0x16E_F290);
        assert_eq!(IN_FULL.0 + IN_FULL.1.len(), KNOWN[0].0);
        assert_eq!(to(KNOWN[1].0, KNOWN[1].1, 4), 0x16F_1BD4);
        assert_eq!(to(OWN_QUEUE.0, &OWN_QUEUE.1, 1), 0x1F9_1A00);
    }
}
