//! The title's own automatic white balance, with a switch (`WHITE_BALANCE`).
//!
//! Once a frame the title measures the colour temperature of its picture and
//! of the light around the camera (compute 012ab1fa), and its colour table
//! (c3a5c4bd) turns the picture back towards 6500 K by a share its time cycle
//! gives for the place and the hour. Without raytracing the light around the
//! camera is all sky, so what it measures there can be too blue, and the
//! picture gets yellow.
//!
//! The title copies four numbers of the time cycle in one load: the share for
//! the temperature, the share for the tint, the lowest and the highest
//! temperature. That load goes through a few instructions of ours that
//! multiply the two shares by 1 (the title's own) or 0. No title code changes
//! while the title runs.

use std::{
    sync::{
        Mutex,
        atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed},
    },
    time::{Duration, Instant},
};

use super::{Code, jump, known_build, page_near, write_code};
use crate::live::{self, Id};

/// `vmovups xmm0, [rip+disp32]` of the four numbers.
const LOAD: usize = 0x162_fe0b;
const LOAD_BYTES: [u8; 8] = [0xC5, 0xF8, 0x10, 0x05, 0x01, 0xA0, 0x51, 0x09];
/// Where the time cycle's present values for the white balance begin.
const CYCLE: usize = 0xab4_9e00;
/// Those in [`CYCLE`], by number.
const ON: usize = 0;
const NEUTRAL: usize = 1;
const NEUTRAL_TINT: usize = 2;
const TARGET: usize = 3;
const AUTOMATIC: usize = 4;
const SHARE: usize = 5;
const SHARE_TINT: usize = 6;
const LOWEST: usize = 7;
const HIGHEST: usize = 8;
const VALUES: usize = 9;

/// Our page; 0: not hooked. Four factors, then the code.
static PAGE: AtomicUsize = AtomicUsize::new(0);
static BASE: AtomicUsize = AtomicUsize::new(0);
const CODE_AT: usize = 0x40;

/// Whether the switch reaches the title in this run.
pub(crate) fn active() -> bool {
    PAGE.load(Relaxed) != 0
}

/// The load that was there, then `vmulps xmm0, xmm0, [factors]`.
fn code(page: usize, at: usize, from: usize, back: usize) -> Option<Vec<u8>> {
    let mut c = Code::new(at);
    c.rip(&LOAD_BYTES[..4], from, &[])?;
    c.rip(&[0xC5, 0xF8, 0x59, 0x05], page, &[])?;
    c.rip(&[0xE9], back, &[])?;
    Some(c.bytes)
}

fn write_factors(page: usize, own: bool) {
    let share = if own { 1f32 } else { 0.0 };
    for (n, v) in [share, share, 1.0, 1.0].into_iter().enumerate() {
        // SAFETY: the start of our own page; whole aligned words.
        unsafe { std::ptr::write_volatile((page as *mut f32).wrapping_add(n), v) };
    }
}

/// Hooks the load, or says why not and leaves the title as it is.
///
/// # Safety
/// `base` is the mapped title image of `size` bytes, and no title thread runs.
pub(crate) unsafe fn install(base: usize, size: u32, timestamp: u32) {
    if !known_build(size, timestamp) {
        println!("oldwolf white balance | off: another build of the title");
        return;
    }
    // SAFETY: inside the mapped image of this very build.
    if unsafe { std::slice::from_raw_parts((base + LOAD) as *const u8, LOAD_BYTES.len()) } != LOAD_BYTES {
        println!("oldwolf white balance | off: +{LOAD:#x} is not as expected");
        return;
    }
    let Some(page) = page_near(base, size as usize) else {
        println!("oldwolf white balance | off: no page near the image");
        return;
    };
    let from = base + CYCLE + 4 * SHARE;
    let (Some(ours), Some(there)) = (
        code(page, page + CODE_AT, from, base + LOAD + LOAD_BYTES.len()),
        jump(base + LOAD, page + CODE_AT, LOAD_BYTES.len()),
    ) else {
        println!("oldwolf white balance | off: the place is out of reach");
        return;
    };
    write_factors(page, live::int(Id::WhiteBalance) != 0);
    // SAFETY: our own page, then title code no thread runs yet.
    unsafe {
        std::ptr::copy_nonoverlapping(ours.as_ptr(), (page + CODE_AT) as *mut u8, ours.len());
        if !write_code(base + LOAD, &there) {
            println!("oldwolf white balance | off: +{LOAD:#x} could not be written");
            return;
        }
    }
    BASE.store(base, Relaxed);
    PAGE.store(page, Relaxed);
}

/// Gives the title the present value (after a switch changed).
pub(crate) fn tell() {
    let page = PAGE.load(Relaxed);
    if page != 0 {
        write_factors(page, live::int(Id::WhiteBalance) != 0);
    }
}

/// So many lines at the most, and never two within [`APART`]: between two hours
/// of the day the numbers move a little in every frame.
const LINES: u32 = 20;
const APART: Duration = Duration::from_secs(10);

/// Whether the scene asks for something else than when we last said it.
fn differs(a: &[f32; VALUES], b: &[f32; VALUES]) -> bool {
    let far = |n: usize, by: f32| (a[n] - b[n]).abs() > by;
    [ON, AUTOMATIC].into_iter().any(|n| (a[n] > 0.0) != (b[n] > 0.0))
        || [SHARE, SHARE_TINT, NEUTRAL_TINT].into_iter().any(|n| far(n, 0.1))
        || [NEUTRAL, TARGET, LOWEST].into_iter().any(|n| far(n, 500.0))
        || far(HIGHEST, 5000.0)
}

fn line(v: &[f32; VALUES]) -> String {
    format!(
        "oldwolf white balance | on={} automatic={} strength={:.2} tint_strength={:.2} neutral={:.0} K tint={:.3} target={:.0} K range={:.0}-{:.0} K",
        u8::from(v[ON] > 0.0),
        u8::from(v[AUTOMATIC] > 0.0),
        v[SHARE],
        v[SHARE_TINT],
        v[NEUTRAL],
        v[NEUTRAL_TINT],
        v[TARGET],
        v[LOWEST],
        v[HIGHEST],
    )
}

/// Once a presented frame: says what the title's time cycle asks for, the first
/// time and when a scene asks for something else. A strength of 0 means that a
/// tint of the picture does not come from here.
pub(crate) fn frame() {
    static SAID: AtomicU32 = AtomicU32::new(0);
    static LAST: Mutex<Option<(Instant, [f32; VALUES])>> = Mutex::new(None);
    let base = BASE.load(Relaxed);
    if base == 0 || SAID.load(Relaxed) >= LINES {
        return;
    }
    // SAFETY: aligned numbers in the title's data; the image is hooked.
    let now: [f32; VALUES] =
        std::array::from_fn(|n| unsafe { std::ptr::read_volatile((base + CYCLE + 4 * n) as *const f32) });
    // Not filled yet.
    if now[TARGET] == 0.0 {
        return;
    }
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.is_some_and(|(at, was)| at.elapsed() < APART || !differs(&now, &was)) {
        return;
    }
    *last = Some((Instant::now(), now));
    SAID.fetch_add(1, Relaxed);
    println!("{} switch={}", line(&now), live::int(Id::WhiteBalance));
}

#[cfg(test)]
mod tests {
    use super::*;

    const OF_CODE: [f32; VALUES] = [1.0, 6500.0, 0.0, 6500.0, 0.0, 0.0, 0.0, 2500.0, 40000.0];

    /// Runs our code for real, on a stand-in for the title's load.
    #[test]
    fn white_code_takes_only_the_shares() {
        type Copy4 = unsafe extern "win64" fn(*mut [f32; 4]);
        let page = page_near(white_code_takes_only_the_shares as *const () as usize & !0xFFFF, 0x10_0000).unwrap();
        let put = |at: usize, bytes: &[u8]| {
            // SAFETY: our own test page.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len()) };
        };
        let (host, data) = (page + 0x800, page + 0x900);
        for (n, v) in [0.75f32, -0.5, 2500.0, 40000.0].into_iter().enumerate() {
            put(data + 4 * n, &v.to_le_bytes());
        }
        // SAFETY: code made above, with the win64 way of calling.
        let run = || unsafe {
            let mut out = [0f32; 4];
            std::mem::transmute::<usize, Copy4>(host)(&mut out);
            out
        };
        // <the load> ; vmovups [rcx], xmm0 ; ret
        let mut load = Code::new(host);
        load.rip(&LOAD_BYTES[..4], data, &[]).unwrap();
        put(host, &load.bytes);
        put(host + 8, &[0xC5, 0xF8, 0x11, 0x01, 0xC3]);
        assert_eq!(run(), [0.75, -0.5, 2500.0, 40000.0], "the title's own load");
        put(page + CODE_AT, &code(page, page + CODE_AT, data, host + 8).unwrap());
        put(host, &jump(host, page + CODE_AT, 8).unwrap());
        for (own, want) in [(true, [0.75, -0.5, 2500.0, 40000.0]), (false, [0.0, 0.0, 2500.0, 40000.0]), (true, [0.75, -0.5, 2500.0, 40000.0])] {
            write_factors(page, own);
            assert_eq!(run(), want);
        }
    }

    #[test]
    fn white_place_reads_the_shares() {
        let far = i32::from_le_bytes(LOAD_BYTES[4..].try_into().unwrap()) as usize;
        assert_eq!(LOAD + LOAD_BYTES.len() + far, CYCLE + 4 * SHARE);
        assert!(code(0x1_4000_0000, 0x1_4000_0040, 0x2_4000_0000, 0x1_4000_0000).is_none(), "out of reach is refused");
    }

    #[test]
    fn white_line_comes_when_the_scene_asks_for_something_else() {
        let with = |n: usize, v: f32| {
            let mut a = OF_CODE;
            a[n] = v;
            a
        };
        assert!(!differs(&OF_CODE, &OF_CODE));
        assert!(!differs(&OF_CODE, &with(SHARE, 0.05)) && !differs(&OF_CODE, &with(NEUTRAL, 6600.0)));
        for (n, v) in [(ON, 0.0), (AUTOMATIC, 1.0), (SHARE, 0.5), (SHARE_TINT, 0.5), (NEUTRAL, 5500.0), (HIGHEST, 9000.0)] {
            assert!(differs(&OF_CODE, &with(n, v)), "{n}");
        }
        assert_eq!(
            line(&with(SHARE, 0.5)),
            "oldwolf white balance | on=1 automatic=0 strength=0.50 tint_strength=0.00 neutral=6500 K tint=0.000 target=6500 K range=2500-40000 K"
        );
    }
}
