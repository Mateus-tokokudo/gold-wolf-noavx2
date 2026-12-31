//! What the QUALITY page of the menu changes in the title itself: how far
//! things are drawn, how many people and cars there are, the title's own
//! detail levels, at how many pixels it draws, and which of its two upscalers
//! it takes.
//! `OLDWOLF_QUALITY_MENU=1` enables these changes independently of native draws.
//!
//! The title works each of these out by itself, some once a frame and some at
//! every round of its settings. A value written over its result lasts until
//! the next round. So the places that make the results jump, once and before
//! any title thread runs, to a few instructions of ours in one page near the
//! image. They do what stood there and then apply a factor from a table in the
//! same page. The menu only ever writes that table (aligned 4-byte stores), so
//! no title code changes while the title runs.
//!
//! A factor of 1 and a level of "the title's own" give exactly what the
//! console draws.

use std::{
    sync::{
        Mutex,
        atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering::Relaxed},
    },
    time::{Duration, Instant},
};

use windows_sys::Win32::System::{
    Diagnostics::Debug::FlushInstructionCache,
    Memory::{
        MEM_COMMIT, MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE,
        VirtualAlloc, VirtualProtect, VirtualQuery,
    },
    Threading::GetCurrentProcess,
};

use crate::{
    gpu::Gpu,
    live::{self, Id},
};

#[path = "native_draws.rs"]
pub(crate) mod native_draws;
#[path = "title_blocks.rs"]
mod blocks;
#[path = "title_white.rs"]
pub(crate) mod white;

/// The one build whose places are known.
const TIMESTAMP: u32 = 1_794_606_036;
const IMAGE_SIZE: u32 = 0x0B06_D000;

/// The title's script interpreter, one function.
const INTERPRETER: std::ops::Range<usize> = 0x3DE_2550..0x3DE_9BAB;

/// Our page; 0: the places are not hooked.
static PAGE: AtomicUsize = AtomicUsize::new(0);
static BASE: AtomicUsize = AtomicUsize::new(0);
const PAGE_BYTES: usize = 0x1000;

// ---- The table (offsets in the page) ----

/// 32 factors for the title's 32 distances.
const T_DIST: usize = 0;
/// Factors for the values of [`SETTINGS`].
const T_SETTING: usize = 0x80;
/// The levels of [`LEVELS`]; negative: the title's own.
const T_LEVEL: usize = 0xA0;
/// People (never over 1: a share of the places there are), people, cars.
const T_CROWD_CAP: usize = 0xC0;
const T_CROWD: usize = 0xC4;
const T_TRAFFIC: usize = 0xC8;
/// The render scale; 0: the title's own.
const T_SCALE: usize = 0xCC;
/// Which of its upscalers the title takes; 0: the one it chose.
const T_KIND: usize = 0xB0;
/// The render scale with FidelityFX, never 0.
const T_FSR_SCALE: usize = 0xB4;
/// Words our code writes: the title's own values of [`SETTINGS`], and how many
/// settings rounds there were. The menu's words end where these begin.
const T_OWN: usize = 0xD0;
const T_ROUNDS: usize = 0xD8;
/// The title's own levels, in the order of [`LEVELS`].
const T_LEVEL_OWN: usize = 0xDC;
/// The render scale the title last worked its sizes out with; 0: not yet.
const T_SCALE_USED: usize = 0xFC;
const CODE_AT: usize = 0x100;

/// The last store of the 32 distances the title works out once a frame.
const DIST_STORE: usize = 0x3e5_7a75;
const DIST_STORE_BYTES: [u8; 8] = [0xC5, 0xFA, 0x11, 0x35, 0xAB, 0x66, 0x30, 0x06];
const DIST_BLOCK: usize = 0xa15_e100;

/// `vmovss xmm0, [rsi+disp32]` in the settings round: (place, bytes, where the
/// title keeps the value). The factor has the same number.
const SETTINGS: [(usize, [u8; 8], usize); 2] = [
    // How far objects are drawn.
    (0x224_360a, [0xC5, 0xFA, 0x10, 0x86, 0xD4, 0, 0, 0], 0xa15_e200),
    // Below which size far objects are left out.
    (0x224_3651, [0xC5, 0xFA, 0x10, 0x86, 0x0C, 1, 0, 0], 0x684_984c),
];

const L_TREES: usize = 0;
const L_DETAIL: usize = 1;
/// 6-byte loads of a level into ecx / cl from `[rsi+disp32]`, and the title's
/// function that is called with it next. Each of those only stores numbers it
/// has for the level in its data, so [`tell`] calls them as well: the next
/// settings round can be a long way off.
const LEVELS: [(usize, [u8; 6], usize, usize); 8] = [
    (0x224_36ff, [0x8B, 0x8E, 0x78, 1, 0, 0], L_TREES, 0x5eb_7870),
    (0x224_3715, [0x8B, 0x8E, 0x78, 1, 0, 0], L_TREES, 0x5eb_b990),
    (0x224_370a, [0x8B, 0x8E, 0x80, 1, 0, 0], L_TREES, 0x5eb_78d0),
    (0x224_36e9, [0x8A, 0x8E, 0x7C, 1, 0, 0], L_DETAIL, 0x5eb_b980),
    (0x224_375c, [0x8B, 0x8E, 0x6C, 1, 0, 0], L_DETAIL, 0x328_9530),
    (0x224_3751, [0x8B, 0x8E, 0xA8, 0, 0, 0], L_DETAIL, 0x5ed_8050),
    (0x224_36c7, [0x8B, 0x8E, 0x94, 1, 0, 0], L_DETAIL, 0x5ed_7ba0),
    (0x224_36d5, [0x8B, 0x8E, 0x90, 1, 0, 0], L_DETAIL, 0x5ed_7bb0),
];

/// Functions that return a density in xmm0: (place, first bytes, offset of a
/// rip-relative disp32 in them, factor).
const DENSITIES: [(usize, &[u8], Option<usize>, usize); 5] = [
    (0x4_0580, &[0x48, 0x83, 0xEC, 0x48, 0xC5, 0xF8, 0x29, 0x7C, 0x24, 0x30], None, T_CROWD_CAP),
    (0x4ED_4F00, &[0xC5, 0xFA, 0x10, 0x05, 0x78, 0x09, 0xF0, 0x01], Some(4), T_CROWD),
    (0xE_9F40, &[0xC5, 0xFA, 0x10, 0x05, 0x3C, 0xB9, 0xCE, 0x06], Some(4), T_CROWD),
    (0x513_F300, &[0xC5, 0xFA, 0x10, 0x05, 0x0C, 0x8A, 0x36, 0x05], Some(4), T_TRAFFIC),
    (0x4F5_66A0, &[0xC5, 0xFA, 0x10, 0x05, 0x78, 0x16, 0x55, 0x05], Some(4), T_TRAFFIC),
];

/// `mov dword [rcx+90h], 2/3` in a method of the title's upscaler, without the
/// number. The title calls it each time it works out its render size.
const SCALE: usize = 0x28f_1e78;
const SCALE_BYTES: [u8; 6] = [0xC7, 0x81, 0x90, 0, 0, 0];
/// The byte with which the title's settings ask for new targets. Its render
/// thread takes it between two frames (+0x2473560), gives the old ones back,
/// works the sizes out and makes them again.
const REBUILD: usize = 0x75d_e420;
/// `je` over the end of the shadows' shader, in the one round of [`REBUILD`]
/// that ends a shader (+0x3292f80). The next frame's shadow pass has copied
/// its pointer by then (+0x7b50da) and reads what is left there: runs 1810 and
/// 1811 ended at +0x5387667. Always taken, the old one just stays.
const OLD_SHADER: usize = 0x328_f99f;
const OLD_SHADER_BYTES: [u8; 2] = [0x74, 0x20];
/// The end of the function that says which upscaler the title takes (6: its
/// own, 7: FidelityFX). The title asks it when it makes its targets, and lets
/// the old one go if it is another. `cmovne eax, ecx ; add rsp, 28h ; ret`
const KIND: usize = 0x7e_9426;
const KIND_BYTES: [u8; 8] = [0x0F, 0x45, 0xC1, 0x48, 0x83, 0xC4, 0x28, 0xC3];
/// The one it has now.
const KIND_NOW: usize = 0x7b9_8498;
const OWN: u32 = 6;
const FIDELITYFX: u32 = 7;
/// Where its FidelityFX works the render size out: `jne` to 2/3 on a Series S,
/// which is what we say we are, then `vmovss xmm0, [1.0]` for the others; and
/// where both go on.
const FSR_SCALE: usize = 0x28e_f6a6;
const FSR_SCALE_BYTES: [u8; 10] = [0x75, 0x0A, 0xC5, 0xFA, 0x10, 0x05, 0x28, 0x78, 0x6D, 0x03];
const FSR_SCALE_ON: usize = 0x28e_f6ba;
/// Width and height the title draws at.
const RENDER_SIZE: usize = 0x99f_ecf8;

/// The distances a switch scales.
const D_TREES: [usize; 8] = [0, 11, 12, 13, 14, 15, 16, 17];
const D_VEHICLES: [usize; 1] = [7];
const D_LIGHTS: [usize; 2] = [1, 2];
const D_SKYLINE: [usize; 1] = [29];

/// Whether the menu's quality rows reach the title.
pub(crate) fn active() -> bool {
    PAGE.load(Relaxed) != 0
}

/// Code that goes to `at`, with 32-bit distances to other places.
struct Code {
    at: usize,
    bytes: Vec<u8>,
}

impl Code {
    fn new(at: usize) -> Self {
        Self { at, bytes: Vec::new() }
    }

    fn put(&mut self, bytes: &[u8]) -> &mut Self {
        self.bytes.extend_from_slice(bytes);
        self
    }

    /// `op` followed by the distance to `to` from the end of the instruction,
    /// which has `tail` after the distance.
    fn rip(&mut self, op: &[u8], to: usize, tail: &[u8]) -> Option<&mut Self> {
        self.put(op);
        let end = self.at + self.bytes.len() + 4 + tail.len();
        let far = i32::try_from(to as i64 - end as i64).ok()?;
        self.put(&far.to_le_bytes());
        Some(self.put(tail))
    }
}

/// A jump from `at` to `to` that fills `len` bytes.
fn jump(at: usize, to: usize, len: usize) -> Option<Vec<u8>> {
    let mut c = Code::new(at);
    c.rip(&[0xE9], to, &[])?;
    c.bytes.resize(len, 0x90);
    Some(c.bytes)
}

/// The store that was there, then the 32 distances times our 32 factors.
fn distances(base: usize, page: usize, at: usize) -> Option<Vec<u8>> {
    let mut c = Code::new(at);
    c.rip(&[0xC5, 0xFA, 0x11, 0x35], base + DIST_BLOCK + 0x28, &[])?;
    // ymm0 is free here: both ways on load xmm0 first.
    for k in 0..4 {
        let block = base + DIST_BLOCK + 32 * k;
        c.rip(&[0xC5, 0xFC, 0x10, 0x05], block, &[])?;
        c.rip(&[0xC5, 0xFC, 0x59, 0x05], page + T_DIST + 32 * k, &[])?;
        c.rip(&[0xC5, 0xFC, 0x11, 0x05], block, &[])?;
    }
    c.rip(&[0xE9], base + DIST_STORE + DIST_STORE_BYTES.len(), &[])?;
    Some(c.bytes)
}

/// The load that was there, its value kept, then `vmulss xmm0, xmm0, [factor]`.
fn setting(page: usize, at: usize, place: usize, load: &[u8], factor: usize) -> Option<Vec<u8>> {
    let mut c = Code::new(at);
    c.put(load);
    c.rip(&[0xC5, 0xFA, 0x11, 0x05], page + T_OWN + 4 * factor, &[])?;
    c.rip(&[0xC5, 0xFA, 0x59, 0x05], page + T_SETTING + 4 * factor, &[])?;
    c.rip(&[0xE9], place + load.len(), &[])?;
    Some(c.bytes)
}

/// The load that was there, then our level instead if it is not negative.
fn level(page: usize, at: usize, place: usize, load: &[u8], slot: usize, own: usize) -> Option<Vec<u8>> {
    let ours = page + T_LEVEL + 4 * slot;
    let mut c = Code::new(at);
    c.put(load);
    c.rip(&[0x89, 0x0D], page + T_LEVEL_OWN + 4 * own, &[])?; // mov [own], ecx
    c.put(&[0x9C]); // pushfq
    if place & 0xFFF == LEVELS[0].0 & 0xFFF {
        c.rip(&[0xFF, 0x05], page + T_ROUNDS, &[])?; // inc dword [rounds]
    }
    c.rip(&[0x83, 0x3D], ours, &[0x00])?; // cmp dword [ours], 0
    c.put(&[0x7C, 0x06]); // jl over the next one
    c.rip(&[0x8B, 0x0D], ours, &[])?; // mov ecx, [ours]
    c.put(&[0x9D]); // popfq
    c.rip(&[0xE9], place + load.len(), &[])?;
    Some(c.bytes)
}

/// Our scale, or the number of the instruction that stood there.
fn scale(page: usize, at: usize, place: usize) -> Option<Vec<u8>> {
    let own = place + SCALE_BYTES.len();
    let mut c = Code::new(at);
    c.rip(&[0x8B, 0x05], page + T_SCALE, &[])?; // mov eax, [ours]
    c.put(&[0x85, 0xC0, 0x75, 0x06]); // test eax, eax ; jnz over the next one
    c.rip(&[0x8B, 0x05], own, &[])?; // mov eax, [own]
    c.put(&[0x89, 0x81, 0x90, 0, 0, 0]); // mov [rcx+90h], eax
    c.rip(&[0x89, 0x05], page + T_SCALE_USED, &[])?; // mov [used], eax
    c.rip(&[0xE9], own + 4, &[])?;
    Some(c.bytes)
}

/// The end that was there, with our upscaler if we have one.
fn kind(page: usize, at: usize) -> Option<Vec<u8>> {
    let mut c = Code::new(at);
    c.put(&KIND_BYTES[..3]);
    c.rip(&[0x8B, 0x0D], page + T_KIND, &[])?; // mov ecx, [ours]
    c.put(&[0x85, 0xC9]); // test ecx, ecx
    c.put(&KIND_BYTES);
    Some(c.bytes)
}

/// Our scale instead of either console's.
fn fsr_scale(page: usize, at: usize, on: usize) -> Option<Vec<u8>> {
    let mut c = Code::new(at);
    c.rip(&[0x8B, 0x05], page + T_FSR_SCALE, &[])?; // mov eax, [ours]
    c.rip(&[0x89, 0x05], page + T_SCALE_USED, &[])?; // mov [used], eax
    c.put(&[0xC5, 0xF9, 0x6E, 0xC0]); // vmovd xmm0, eax
    c.rip(&[0xE9], on, &[])?;
    Some(c.bytes)
}

/// The function's first bytes in a place of their own, and a wrapper that
/// calls it there and scales what it returns. Returns (wrapper offset, code).
fn density(page: usize, at: usize, place: usize, first: &[u8], rip: Option<usize>, factor: usize) -> Option<(usize, Vec<u8>)> {
    let mut c = Code::new(at);
    match rip {
        Some(o) => {
            let far = i32::from_le_bytes(first.get(o..o + 4)?.try_into().ok()?);
            let to = (place + first.len()) as i64 + i64::from(far);
            c.rip(&first[..o], usize::try_from(to).ok()?, &first[o + 4..])?;
        }
        None => {
            c.put(first);
        }
    }
    c.rip(&[0xE9], place + first.len(), &[])?;
    let wrapper = c.bytes.len();
    // pushfq ; sub rsp, 20h : the stack is as the title's callee expects it.
    c.put(&[0x9C, 0x48, 0x83, 0xEC, 0x20]);
    c.rip(&[0xE8], at, &[])?;
    c.rip(&[0xC5, 0xFA, 0x59, 0x05], page + factor, &[])?;
    c.put(&[0x48, 0x83, 0xC4, 0x20, 0x9D, 0xC3]);
    Some((wrapper, c.bytes))
}

/// Everything to write: the page's code, and (place, bytes) in the image.
struct Plan {
    code: Vec<u8>,
    places: Vec<(usize, Vec<u8>)>,
}

fn plan(base: usize, page: usize) -> Option<Plan> {
    let mut code = Vec::new();
    let mut places = Vec::new();
    let mut add = |rva: usize, len: usize, make: &dyn Fn(usize) -> Option<(usize, Vec<u8>)>| {
        let at = page + CODE_AT + code.len();
        let (entry, bytes) = make(at)?;
        places.push((rva, jump(base + rva, at + entry, len)?));
        code.extend_from_slice(&bytes);
        code.resize(code.len().next_multiple_of(16), 0xCC);
        Some(())
    };
    add(DIST_STORE, DIST_STORE_BYTES.len(), &|at| Some((0, distances(base, page, at)?)))?;
    for (factor, (rva, load, _)) in SETTINGS.iter().enumerate() {
        add(*rva, load.len(), &|at| Some((0, setting(page, at, base + rva, load, factor)?)))?;
    }
    for (own, (rva, load, slot, _)) in LEVELS.iter().enumerate() {
        add(*rva, load.len(), &|at| Some((0, level(page, at, base + rva, load, *slot, own)?)))?;
    }
    for (rva, first, rip, factor) in &DENSITIES {
        add(*rva, first.len(), &|at| density(page, at, base + rva, first, *rip, *factor))?;
    }
    add(SCALE, SCALE_BYTES.len(), &|at| Some((0, scale(page, at, base + SCALE)?)))?;
    add(KIND, KIND_BYTES.len(), &|at| Some((0, kind(page, at)?)))?;
    add(FSR_SCALE, FSR_SCALE_BYTES.len(), &|at| Some((0, fsr_scale(page, at, base + FSR_SCALE_ON)?)))?;
    places.push((OLD_SHADER, vec![0xEB, OLD_SHADER_BYTES[1]]));
    (CODE_AT + code.len() <= PAGE_BYTES).then_some(Plan { code, places })
}

/// The first bytes every place must have.
fn expected() -> impl Iterator<Item = (usize, &'static [u8])> {
    std::iter::once((DIST_STORE, &DIST_STORE_BYTES[..]))
        .chain(SETTINGS.iter().map(|s| (s.0, &s.1[..])))
        .chain(LEVELS.iter().map(|l| (l.0, &l.1[..])))
        .chain(DENSITIES.iter().map(|d| (d.0, d.1)))
        .chain([(SCALE, &SCALE_BYTES[..]), (KIND, &KIND_BYTES[..]), (FSR_SCALE, &FSR_SCALE_BYTES[..])])
        .chain([(OLD_SHADER, &OLD_SHADER_BYTES[..])])
}

/// A page of ours within a 32-bit jump of every place of the image.
fn page_near(base: usize, size: usize) -> Option<usize> {
    const STEP: usize = 0x1_0000;
    let end = (base + size).next_multiple_of(STEP);
    let after = (0..0x6000).map(|n| end + n * STEP);
    let before = (1..0x6000).filter_map(|n| base.checked_sub(n * STEP));
    for at in after.chain(before) {
        // SAFETY: a query, then a fresh page of ours.
        unsafe {
            let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            if VirtualQuery(at as _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) == 0 || info.State != MEM_FREE {
                continue;
            }
            let page = VirtualAlloc(at as _, PAGE_BYTES, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE);
            if !page.is_null() {
                return Some(page as usize);
            }
        }
    }
    None
}

/// # Safety
/// `at..at + bytes.len()` is code of the mapped image that no thread runs.
pub(crate) unsafe fn write_code(at: usize, bytes: &[u8]) -> bool {
    let mut old = 0;
    // SAFETY: per the caller; the protection is put back.
    unsafe {
        if VirtualProtect(at as _, bytes.len(), PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return false;
        }
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len());
        VirtualProtect(at as _, bytes.len(), old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), at as _, bytes.len());
    }
    true
}

/// Whether the places in this file and in [`crate::title_fast`] are this image's.
pub(crate) fn known_build(size: u32, timestamp: u32) -> bool {
    timestamp == TIMESTAMP && size == IMAGE_SIZE
}

/// Hooks the places (`OLDWOLF_QUALITY_MENU=1`), all of them or none.
///
/// # Safety
/// `base` is the mapped title image of `size` bytes, and no title thread runs.
pub(crate) unsafe fn install(base: usize, size: u32, timestamp: u32) {
    unsafe { native_draws::install(base, size, timestamp) };
    // SAFETY: per the caller.
    unsafe { white::install(base, size, timestamp) };
    // SAFETY: as above.
    unsafe { blocks::install(base, size, timestamp) };
    // `OLDWOLF_SCRIPT_NULL=0`: a script that uses what it did not get ends the title, as before.
    if known_build(size, timestamp) && std::env::var_os("OLDWOLF_SCRIPT_NULL").is_none_or(|v| v != "0") {
        victory_loader::set_script_interpreter(base + INTERPRETER.start..base + INTERPRETER.end);
    }
    if std::env::var_os("OLDWOLF_QUALITY_MENU").is_none_or(|v| v != "1") {
        return;
    }
    if !known_build(size, timestamp) {
        println!("oldwolf quality | off: another build of the title");
        return;
    }
    for (rva, bytes) in expected() {
        // SAFETY: inside the mapped image of this very build.
        if unsafe { std::slice::from_raw_parts((base + rva) as *const u8, bytes.len()) } != bytes {
            println!("oldwolf quality | off: +{rva:#x} is not as expected");
            return;
        }
    }
    let Some(page) = page_near(base, size as usize) else {
        println!("oldwolf quality | off: no page near the image");
        return;
    };
    let Some(plan) = plan(base, page) else {
        println!("oldwolf quality | off: a place is out of reach");
        return;
    };
    // SAFETY: the image of the very build, whose budgets no thread reads yet.
    ROOM.store(unsafe { victory_loader::resolution::has_render_room(base) }, Relaxed);
    write_table(page, true);
    // SAFETY: our page, then title code no thread runs yet.
    unsafe {
        std::ptr::copy_nonoverlapping(plan.code.as_ptr(), (page + CODE_AT) as *mut u8, plan.code.len());
        FlushInstructionCache(GetCurrentProcess(), page as _, PAGE_BYTES);
        for (rva, bytes) in &plan.places {
            if !write_code(base + rva, bytes) {
                println!("oldwolf quality | +{rva:#x} could not be written; its row does nothing");
            }
        }
    }
    BASE.store(base, Relaxed);
    PAGE.store(page, Relaxed);
    println!("oldwolf quality | {} places hooked, page {page:#x}", plan.places.len());
}

/// Whether targets of the output's size have their memory.
static ROOM: AtomicBool = AtomicBool::new(false);

/// Whether the title can draw at `percent` of the output (0: its own). Over its
/// 2/3 the targets need the room of `VICTORY_RENDER_ROOM=1`; without it the
/// title stops with an `int3` (run 1765).
pub(crate) fn scale_fits(percent: i64) -> bool {
    percent <= 66 || ROOM.load(Relaxed)
}

/// Whether the card and this run can do FSR: [`NOT_SEEN`], [`FITS`], [`FAILS`].
static FSR: AtomicU8 = AtomicU8::new(NOT_SEEN);
const NOT_SEEN: u8 = 0;
const FITS: u8 = 1;
const FAILS: u8 = 2;

pub(crate) fn fsr_fits() -> bool {
    FSR.load(Relaxed) == FITS
}

/// What a start does about FSR, and why it cannot have it. Only one that wants
/// it tries it, so the title's own upscaler starts on every card.
fn fsr_at_start(wanted: bool, can: bool, try_out: impl FnOnce() -> anyhow::Result<()>) -> (u8, Option<String>) {
    match (wanted, can) {
        (true, _) => match try_out() {
            Ok(()) => (FITS, None),
            Err(why) => (FAILS, Some(format!("{why:#}"))),
        },
        (false, can) => (if can { FITS } else { FAILS }, None),
    }
}

/// Looks whether the card can do FSR, once it is open. The title picks its
/// upscaler (+0x290b210) and makes its targets only after that, so a run that
/// starts with FSR has it from the first ones. A change later on costs a
/// second set of targets for the better part of a minute.
pub(crate) fn card(gpu: &Gpu) {
    use crate::direct::upscale;
    if FSR.load(Relaxed) != NOT_SEEN || !active() {
        return;
    }
    let wanted = live::int(Id::Upscaler) != 0;
    if !wanted {
        upscale::first_frames_over();
    }
    let (fsr, why) = fsr_at_start(wanted, upscale::can(gpu), || upscale::try_out(gpu));
    FSR.store(fsr, Relaxed);
    if let Some(why) = why {
        println!("oldwolf fsr | not on this PC, the title starts with its own upscaler: {why}");
    }
    if fsr != FITS {
        return;
    }
    let page = PAGE.load(Relaxed);
    if page != 0 && kind_now() == 0 {
        write_table(page, true);
    }
}

/// FSR could not be made while the title runs: it goes on with its own
/// upscaler, by the way of a live change. Says so once.
pub(crate) fn fsr_failed(why: &str) {
    if FSR.swap(FAILS, Relaxed) != FAILS {
        println!("oldwolf fsr | stopped working, the title goes on with its own upscaler: {why}");
        *ASKED.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
    }
}

/// Whether the title has asked for its render scale here.
pub(crate) fn scale_works() -> bool {
    let page = PAGE.load(Relaxed);
    // SAFETY: a word of our own page.
    page != 0 && unsafe { std::ptr::read_volatile((page + T_SCALE_USED) as *const u32) } != 0
}

/// 0.2 at the least, as in the title (+0x7e9440). In fifteenths, 128 x 72 of
/// 1920 x 1080: the title works in squares of 8, and a size they do not divide
/// (66 % was 1267 x 712) leaves blue and red lines. Half was seen to be clean.
fn scale_word(percent: i64) -> u32 {
    match percent {
        ..=0 => 0,
        _ if !scale_fits(percent) => 0,
        50 => 0.5f32.to_bits(),
        _ => (((percent.max(20) * 15 + 50) / 100) as f32 / 15.0).to_bits(),
    }
}

const CONSOLE_SCALE: f32 = 2.0 / 3.0;

/// The table's words for the switches' present values.
fn table(value: impl Fn(Id) -> i64, fsr: bool) -> [u32; T_OWN / 4] {
    let part = |id| value(id) as f32 / 100.0;
    let mut t = [0u32; T_OWN / 4];
    let mut set = |at: usize, v: u32| t[at / 4] = v;
    for n in 0..32 {
        set(T_DIST + 4 * n, 1f32.to_bits());
    }
    // Never 0: the title divides by some of them.
    for (places, id) in [
        (&D_TREES[..], Id::LookTrees),
        (&D_VEHICLES[..], Id::LookVehicles),
        (&D_LIGHTS[..], Id::LookLights),
        (&D_SKYLINE[..], Id::LookSkyline),
    ] {
        for n in places {
            set(T_DIST + 4 * n, part(id).max(0.0001).to_bits());
        }
    }
    set(T_SETTING, part(Id::LookObjects).max(0.01).to_bits());
    set(T_SETTING + 4, part(Id::LookSmall).to_bits());
    set(T_LEVEL + 4 * L_TREES, value(Id::LookTreeLevel) as i32 as u32);
    set(T_LEVEL + 4 * L_DETAIL, value(Id::LookDetailLevel) as i32 as u32);
    set(T_CROWD_CAP, part(Id::LookCrowd).min(1.0).to_bits());
    set(T_CROWD, part(Id::LookCrowd).to_bits());
    set(T_TRAFFIC, part(Id::LookTraffic).to_bits());
    let scale = scale_word(value(Id::RenderScale));
    set(T_SCALE, scale);
    set(T_FSR_SCALE, if scale == 0 { CONSOLE_SCALE.to_bits() } else { scale });
    set(T_KIND, if value(Id::Upscaler) != 0 && fsr { FIDELITYFX } else { OWN });
    t
}

/// The words the title makes its targets by.
const TARGET_WORDS: [usize; 3] = [T_SCALE, T_FSR_SCALE, T_KIND];

/// Writes the words of the switches' present values, without `targets` all but
/// [`TARGET_WORDS`]. `true`: one of those was left as it is and is another now.
fn write_table(page: usize, targets: bool) -> bool {
    let mut left = false;
    for (n, word) in table(live::int, fsr_fits()).into_iter().enumerate() {
        let at = (page as *mut u32).wrapping_add(n);
        // SAFETY: the start of our own page; whole aligned words.
        unsafe {
            if targets || !TARGET_WORDS.contains(&(4 * n)) {
                std::ptr::write_volatile(at, word);
            } else {
                left |= std::ptr::read_volatile(at) != word;
            }
        }
    }
    left
}

/// When a switch last asked for other targets. The title hears of it once the
/// switches stand still for [`STILL`]: on the way from one step of the menu's
/// row to another it would make a thousand targets, 2 GB, for each step.
static ASKED: Mutex<Option<Instant>> = Mutex::new(None);
const STILL: Duration = Duration::from_millis(800);

/// Whether another scale or upscaler counts at once while running (default off
/// until verified in-game; set `OLDWOLF_RESCALE_NOW=1` to enable live rescale).
pub(crate) fn rescale_now() -> bool {
    static NOW: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *NOW.get_or_init(|| std::env::var_os("OLDWOLF_RESCALE_NOW").is_some_and(|v| v == "1"))
}

/// From a change of the targets until the old ones have been destroyed and the
/// title has rebuilt at the new scale.
static REMAKING: AtomicBool = AtomicBool::new(false);

/// Momentarily presents black during a live render-scale transition while the
/// GPU drains, old targets are destroyed, and the title creates the new set.
static BLANKING: AtomicBool = AtomicBool::new(false);

/// Safety cap so a rescale transition can never leave the screen blank if the
/// title ignores the rebuild flag.
const RESCALE_TIMEOUT: Duration = Duration::from_secs(3);

/// Whether the title is currently rebuilding its render targets.
pub(crate) fn remaking() -> bool {
    REMAKING.load(Relaxed)
}

/// Whether presentation should show black during an active live rescale.
pub(crate) fn blanking() -> bool {
    BLANKING.load(Relaxed)
}

/// A live change of the render scale or the upscaler, tracked until the title
/// has switched to the new targets and old ones are destroyed.
struct Rescale {
    since: Instant,
    size: [i32; 2],
    kind: u32,
    /// Card heap MiB before the rescale.
    card_before_mib: u64,
    /// Active target images and bytes before the rescale.
    active_before: (u64, u64),
    /// Old target images and bytes destroyed during this rescale.
    reclaimed_images: u64,
    reclaimed_bytes: u64,
}

static RESCALE: Mutex<Option<Rescale>> = Mutex::new(None);

fn render_size() -> [i32; 2] {
    // SAFETY: two aligned numbers in the title's data; the page is hooked.
    unsafe { std::ptr::read_volatile((BASE.load(Relaxed) + RENDER_SIZE) as *const [i32; 2]) }
}

/// The upscaler the title has; 0: it has not picked one yet.
fn kind_now() -> u32 {
    // SAFETY: an aligned number in the title's data; the page is hooked.
    unsafe { std::ptr::read_volatile((BASE.load(Relaxed) + KIND_NOW) as *const u32) }
}

fn card_used_mib(gpu: &Gpu) -> u64 {
    gpu.primary_vram()
        .and_then(|(heap, _)| gpu.raw_heap_budget(heap))
        .map_or(0, |(used, _)| used >> 20)
}

/// Whether a debounced live render-scale or upscaler change is ready to start.
pub(crate) fn rescale_ready() -> bool {
    let page = PAGE.load(Relaxed);
    if page == 0 {
        return false;
    }
    ASKED.lock().unwrap_or_else(|e| e.into_inner()).is_some_and(|at| at.elapsed() >= STILL)
}

/// Records old target images/bytes destroyed during an active live rescale.
pub(crate) fn note_reclaimed(images: u64, bytes: u64) {
    if images == 0 && bytes == 0 {
        return;
    }
    if let Some(c) = RESCALE.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        c.reclaimed_images = c.reclaimed_images.saturating_add(images);
        c.reclaimed_bytes = c.reclaimed_bytes.saturating_add(bytes);
    }
}

/// Commits the pending target-word change and asks the title to rebuild its
/// targets. Call after blanking the screen and draining the GPU idle.
pub(crate) fn begin_rescale(gpu: &Gpu, active_before: (u64, u64)) -> bool {
    let page = PAGE.load(Relaxed);
    if page == 0 {
        return false;
    }
    if ASKED.lock().unwrap_or_else(|e| e.into_inner()).take_if(|at| at.elapsed() >= STILL).is_none() {
        return false;
    }
    write_table(page, true);
    let base = BASE.load(Relaxed);
    // SAFETY: our own page, and the number in the title's code.
    let word = |at: usize| unsafe { std::ptr::read_unaligned(at as *const u32) };
    let used = word(page + T_SCALE_USED);
    let wanted = match word(page + T_SCALE) {
        0 => word(base + SCALE + SCALE_BYTES.len()),
        ours => ours,
    };
    let (kind, now) = (word(page + T_KIND), kind_now());
    // A title that has not picked yet takes the table's words by itself.
    if used == 0 || now == 0 || (used == wanted && now == kind) {
        return false;
    }
    let size = render_size();
    let card_before_mib = card_used_mib(gpu);
    {
        let mut change = RESCALE.lock().unwrap_or_else(|e| e.into_inner());
        let since = Instant::now();
        REMAKING.store(true, Relaxed);
        BLANKING.store(true, Relaxed);
        let entry = change.get_or_insert_with(|| Rescale {
            since,
            size,
            kind: now,
            card_before_mib,
            active_before,
            reclaimed_images: 0,
            reclaimed_bytes: 0,
        });
        entry.since = since;
    }
    println!(
        "oldwolf live rescale start | from={}x{} upscaler={} | active_targets={} ({} MiB) card_mib={}",
        size[0], size[1], upscaler_name(now), active_before.0, active_before.1 >> 20, card_before_mib
    );
    // SAFETY: the title's own byte, which its settings write in the same way.
    unsafe { std::ptr::write_volatile((base + REBUILD) as *mut u8, 1) };
    true
}

/// Whether an active live rescale has observed the title's new render size /
/// upscaler (or hit the safety timeout) and is ready to finish and unblank.
pub(crate) fn poll_rescale_done() -> bool {
    let page = PAGE.load(Relaxed);
    if page == 0 || !REMAKING.load(Relaxed) {
        return false;
    }
    let change = RESCALE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(c) = change.as_ref() else {
        REMAKING.store(false, Relaxed);
        BLANKING.store(false, Relaxed);
        return false;
    };
    render_size() != c.size || kind_now() != c.kind || c.since.elapsed() >= RESCALE_TIMEOUT
}

/// Finishes an active live rescale after the final idle purge, logs before/after
/// target and VRAM counts, and unblanks presentation.
pub(crate) fn finish_rescale(gpu: &Gpu, active_after: (u64, u64)) {
    let mut change = RESCALE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(c) = change.take() else {
        REMAKING.store(false, Relaxed);
        BLANKING.store(false, Relaxed);
        return;
    };
    let ([w, h], [nw, nh]) = (c.size, render_size());
    let new_kind = kind_now();
    let card_after = card_used_mib(gpu);
    let timed_out = [nw, nh] == c.size && new_kind == c.kind && c.since.elapsed() >= RESCALE_TIMEOUT;
    if timed_out {
        println!(
            "oldwolf live rescale TIMEOUT | {w}x{h} unchanged after {} s, upscaler {} | destroyed old={} ({} MiB) | active={}->{} ({}->{} MiB) | card_mib={}->{}",
            RESCALE_TIMEOUT.as_secs(),
            upscaler_name(new_kind),
            c.reclaimed_images,
            c.reclaimed_bytes >> 20,
            c.active_before.0,
            active_after.0,
            c.active_before.1 >> 20,
            active_after.1 >> 20,
            c.card_before_mib,
            card_after,
        );
    } else {
        println!(
            "oldwolf live rescale | {w}x{h} -> {nw}x{nh}, upscaler {} -> {} | destroyed old={} ({} MiB) | active={}->{} ({}->{} MiB) | card_mib={}->{}",
            upscaler_name(c.kind),
            upscaler_name(new_kind),
            c.reclaimed_images,
            c.reclaimed_bytes >> 20,
            c.active_before.0,
            active_after.0,
            c.active_before.1 >> 20,
            active_after.1 >> 20,
            c.card_before_mib,
            card_after,
        );
    }
    REMAKING.store(false, Relaxed);
    BLANKING.store(false, Relaxed);
}

fn upscaler_name(kind: u32) -> &'static str {
    if kind == FIDELITYFX { "FSR" } else { "the title's" }
}

/// Once a presented frame: checks first startup pick (live rescale transitions
/// are driven by `core2::Order::present` / `NativeQueue` around GPU idle).
pub(crate) fn frame(gpu: &Gpu) {
    /// Whether the title's first pick was looked at.
    static FIRST: AtomicBool = AtomicBool::new(false);
    native_draws::frame();
    white::frame();
    card(gpu);
    let page = PAGE.load(Relaxed);
    if page != 0 && !FIRST.load(Relaxed) && kind_now() != 0 {
        FIRST.store(true, Relaxed);
        let (kind, [w, h]) = (kind_now(), render_size());
        println!("oldwolf quality | the title starts at {w}x{h}, upscaler {}", upscaler_name(kind));
        // It picked before `card` could tell it.
        if kind != FIDELITYFX && fsr_fits() && live::int(Id::Upscaler) != 0 {
            *ASKED.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
        }
    }
}

#[cfg(test)]
pub(crate) fn set_remaking_for_test(on: bool) {
    REMAKING.store(on, Relaxed);
    BLANKING.store(on, Relaxed);
}

/// Gives the title the present values (after a switch changed).
pub(crate) fn tell() {
    white::tell();
    let page = PAGE.load(Relaxed);
    if page == 0 {
        return;
    }
    if write_table(page, false) && rescale_now() {
        *ASKED.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
    }
    // SAFETY: words of our own page.
    let word = |at: usize| unsafe { std::ptr::read_volatile((page + at) as *const u32) };
    let rounds = word(T_ROUNDS);
    println!("oldwolf quality | values given after {rounds} settings rounds of the title");
    if rounds == 0 {
        return;
    }
    // Not later than the next frame, however long the next round takes.
    for (n, (.., kept)) in SETTINGS.iter().enumerate() {
        let v = f32::from_bits(word(T_OWN + 4 * n)) * f32::from_bits(word(T_SETTING + 4 * n));
        // SAFETY: the title's own aligned value in its writable data, which
        // its settings round writes in the same way.
        unsafe { std::ptr::write_volatile((BASE.load(Relaxed) + kept) as *mut f32, v) };
    }
    for (n, (_, load, slot, setter)) in LEVELS.iter().enumerate() {
        let ours = word(T_LEVEL + 4 * slot);
        // `mov cl, [..]` leaves the rest of ecx as it was.
        let own = word(T_LEVEL_OWN + 4 * n) & if load[0] == 0x8A { 0xFF } else { u32::MAX };
        // SAFETY: a function of this very build that takes the level in ecx and
        // stores aligned numbers in the title's data, and does nothing else.
        unsafe {
            let set: unsafe extern "win64" fn(u32) = std::mem::transmute(BASE.load(Relaxed) + setter);
            set(if (ours as i32) < 0 { own } else { ours });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn look_table_of_the_console_changes_nothing() {
        let t = table(live::default_value, false);
        let one = 1f32.to_bits();
        assert!(t[..32].iter().all(|&w| w == one));
        assert_eq!(t[T_SETTING / 4], one);
        assert_eq!(t[T_SETTING / 4 + 1], one);
        assert!((t[T_LEVEL / 4] as i32) < 0 && (t[T_LEVEL / 4 + 1] as i32) < 0);
        assert_eq!([t[T_CROWD_CAP / 4], t[T_CROWD / 4], t[T_TRAFFIC / 4]], [one; 3]);
        assert_eq!([t[T_SCALE / 4], t[T_KIND / 4]], [0, OWN]);
    }

    /// A player who chose FSR on a card that cannot have it plays with the
    /// title's own upscaler, and the log says why.
    #[test]
    fn look_fsr_that_fails_leaves_the_titles_own_upscaler() {
        let chosen = |id| if id == Id::Upscaler { 1 } else { live::default_value(id) };
        let kind = |fsr| table(chosen, fsr == FITS)[T_KIND / 4];

        let (fsr, why) = fsr_at_start(true, true, || Err(anyhow::anyhow!("out of memory").context("FSR 3.1")));
        assert_eq!((kind(fsr), why.as_deref()), (OWN, Some("FSR 3.1: out of memory")));
        let own = table(|id| if id == Id::Upscaler { 0 } else { live::default_value(id) }, true);
        assert_eq!(table(chosen, false), own, "the same start as with 0");

        let (fsr, why) = fsr_at_start(true, true, || Ok(()));
        assert_eq!((kind(fsr), why), (FIDELITYFX, None));
        // Nobody asked for it: it is not tried, and cannot keep the title from starting.
        let not_tried = || -> anyhow::Result<()> { panic!("tried without being asked for") };
        assert_eq!(fsr_at_start(false, true, not_tried), (FITS, None));
        assert_eq!(fsr_at_start(false, false, not_tried), (FAILS, None));

        // While it runs: the title is asked for its own upscaler, once.
        fsr_failed("no memory for the upscaler's images");
        assert!(!fsr_fits());
        assert!(ASKED.lock().unwrap().take().is_some());
        fsr_failed("again");
        assert!(ASKED.lock().unwrap().is_none());
    }

    #[test]
    fn look_scale_over_the_console_needs_room() {
        assert_eq!(scale_word(50), 0.5f32.to_bits());
        for (percent, size) in [(20, [384, 216]), (33, [640, 360]), (50, [960, 540]), (66, [1280, 720])] {
            let part = f32::from_bits(scale_word(percent));
            assert_eq!([1920.0 * part, 1080.0 * part].map(|v| v as i32), size);
        }
        assert_eq!(scale_word(5), scale_word(20));
        assert_eq!([scale_word(75), scale_word(100)], [0; 2], "no room: the title's own");
        ROOM.store(true, Relaxed);
        assert_eq!([scale_word(75), scale_word(100)], [11.0 / 15.0, 1f32].map(f32::to_bits));
        for percent in (20..=100).filter(|&p| p != 50) {
            let part = f32::from_bits(scale_word(percent));
            let size = [1920.0 * part, 1080.0 * part].map(|v| v as i32);
            assert_eq!(size.map(|v| v % 8), [0; 2], "{percent} %: {size:?}");
        }
        ROOM.store(false, Relaxed);
    }

    #[test]
    fn live_rescale_default_off_and_20_step_sequence() {
        if std::env::var_os("OLDWOLF_RESCALE_NOW").is_none() {
            assert!(!rescale_now(), "OLDWOLF_RESCALE_NOW must default to 0");
        }
        ROOM.store(true, Relaxed);
        let seq = [20, 33, 50, 66, 75, 100, 66, 50, 33, 20, 100, 75, 66, 50, 33, 66, 75, 100, 50, 66];
        for &p in &seq {
            let part = f32::from_bits(scale_word(p));
            assert!(part > 0.0, "scale {p}% must be active with room");
            let [w, h] = [1920.0 * part, 1080.0 * part].map(|v| v as i32);
            if p != 50 {
                assert_eq!([w % 8, h % 8], [0, 0], "{p}% must be a multiple of 8: {w}x{h}");
            } else {
                assert_eq!([w, h], [960, 540]);
            }
        }
        ROOM.store(false, Relaxed);
    }

    #[test]
    fn look_targets_wait_for_the_last_step() {
        let mut page = [7u32; T_OWN / 4];
        let at = page.as_mut_ptr() as usize;
        assert!(write_table(at, false), "other targets are asked for");
        for (n, &word) in page.iter().enumerate() {
            assert_eq!(word == 7, TARGET_WORDS.contains(&(4 * n)), "word {n}");
        }
        write_table(at, true);
        assert!(!write_table(at, false), "nothing is left to ask for");
    }

    #[test]
    fn look_plan_fits_the_page_and_its_places() {
        let base = 0x1_4000_0000;
        let plan = plan(base, base + IMAGE_SIZE as usize).unwrap();
        let expected: Vec<_> = expected().collect();
        assert_eq!(plan.places.len(), expected.len());
        for ((rva, new), (want, old)) in plan.places.iter().zip(&expected) {
            assert_eq!((rva, new.len()), (want, old.len()));
            assert_eq!(new[0], if *rva == OLD_SHADER { 0xEB } else { 0xE9 });
        }
        assert!(super::plan(base, base + 0x9000_0000).is_none(), "out of reach is refused");
    }

    /// Runs our code for real, on small stand-ins for the title's functions.
    #[test]
    fn look_code_runs() {
        type GetF = unsafe extern "win64" fn(*const u8) -> f32;
        type GetI = unsafe extern "win64" fn(*const u8) -> i32;
        let page = page_near(look_code_runs as usize & !0xFFFF, 0x10_0000).unwrap();
        let put = |at: usize, bytes: &[u8]| {
            // SAFETY: our own test page.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len()) };
        };
        let word = |at: usize, v: u32| put(at, &v.to_le_bytes());
        let mut data = [0u8; 0x200];
        data[0xD4..0xD8].copy_from_slice(&8f32.to_le_bytes());
        data[0x178..0x17C].copy_from_slice(&3i32.to_le_bytes());

        // push rsi ; mov rsi, rcx ; <load> ; pop rsi ; [mov eax, ecx] ; ret
        let host = |at: usize, load: &[u8], tail: &[u8]| {
            put(at, &[0x56, 0x48, 0x89, 0xCE]);
            put(at + 4, load);
            put(at + 4 + load.len(), &[0x5E]);
            put(at + 5 + load.len(), tail);
        };
        // A setting.
        let (_, load, _) = &SETTINGS[0];
        host(page + 0x800, load, &[0xC3]);
        put(page + 0x900, &setting(page, page + 0x900, page + 0x804, load, 0).unwrap());
        put(page + 0x804, &jump(page + 0x804, page + 0x900, load.len()).unwrap());
        word(page + T_SETTING, 0.25f32.to_bits());
        // SAFETY: code made above, with the win64 way of calling.
        let f: GetF = unsafe { std::mem::transmute(page + 0x800) };
        assert_eq!(unsafe { f(data.as_ptr()) }, 2.0);
        // SAFETY: a word of the test page.
        assert_eq!(unsafe { *((page + T_OWN) as *const f32) }, 8.0, "the title's own value is kept");

        // A level.
        let (_, load, slot, _) = &LEVELS[0];
        host(page + 0x840, load, &[0x89, 0xC8, 0xC3]);
        put(page + 0x940, &level(page, page + 0x940, page + 0x844, load, *slot, 5).unwrap());
        put(page + 0x844, &jump(page + 0x844, page + 0x940, load.len()).unwrap());
        // SAFETY: as above.
        let f: GetI = unsafe { std::mem::transmute(page + 0x840) };
        for (ours, want) in [(-1i32, 3), (0, 0), (2, 2)] {
            word(page + T_LEVEL + 4 * slot, ours as u32);
            assert_eq!(unsafe { f(data.as_ptr()) }, want);
            // SAFETY: a word of the test page.
            assert_eq!(unsafe { *((page + T_LEVEL_OWN + 20) as *const i32) }, 3, "the title's own level is kept");
        }

        // The render scale: mov dword [rcx+90h], 2/3 ; ret
        type Set = unsafe extern "win64" fn(*mut u8);
        let own = (2f32 / 3.0).to_bits();
        put(page + 0xA00, &SCALE_BYTES);
        word(page + 0xA06, own);
        put(page + 0xA0A, &[0xC3]);
        put(page + 0xA40, &scale(page, page + 0xA40, page + 0xA00).unwrap());
        put(page + 0xA00, &jump(page + 0xA00, page + 0xA40, SCALE_BYTES.len()).unwrap());
        // SAFETY: as above.
        let f: Set = unsafe { std::mem::transmute(page + 0xA00) };
        for (ours, want) in [(0, own), (0.5f32.to_bits(), 0.5f32.to_bits()), (0, own)] {
            word(page + T_SCALE, ours);
            unsafe { f(data.as_mut_ptr()) };
            assert_eq!(data[0x90..0x94], want.to_le_bytes());
            // SAFETY: a word of the test page.
            assert_eq!(unsafe { *((page + T_SCALE_USED) as *const u32) }, want);
        }

        // The upscaler: sub rsp, 28h ; mov eax, 6 ; mov ecx, 7 ; test rcx, rcx ;
        // then the end. The title's own says 7 here, so ours has to win.
        type Kind = unsafe extern "win64" fn() -> u32;
        put(page + 0xB00, &[0x48, 0x83, 0xEC, 0x28, 0xB8, 6, 0, 0, 0, 0xB9, 7, 0, 0, 0, 0x48, 0x85, 0xC9]);
        put(page + 0xB40, &kind(page, page + 0xB40).unwrap());
        put(page + 0xB11, &jump(page + 0xB11, page + 0xB40, KIND_BYTES.len()).unwrap());
        // SAFETY: as above.
        let f: Kind = unsafe { std::mem::transmute(page + 0xB00) };
        for (ours, want) in [(0, 7), (OWN, 6), (0, 7)] {
            word(page + T_KIND, ours);
            assert_eq!(unsafe { f() }, want);
        }

        // Its scale in FidelityFX: test cl, cl ; jne to 2/3 ; 1.0 ; jmp to the
        // ret ; 2/3 ; ret.
        type FsrScale = unsafe extern "win64" fn(u32) -> f32;
        let at = page + 0xB80;
        put(at, &[0x84, 0xC9]);
        put(at + 2, &FSR_SCALE_BYTES[..6]);
        put(at + 8, &(0xB60 - 0xB8Ci32).to_le_bytes());
        put(at + 12, &[0xEB, 0x08, 0xC5, 0xFA, 0x10, 0x05]);
        put(at + 18, &(0xB64 - 0xB96i32).to_le_bytes());
        put(at + 22, &[0xC3]);
        word(page + 0xB60, 1f32.to_bits());
        word(page + 0xB64, CONSOLE_SCALE.to_bits());
        // SAFETY: as above.
        let f: FsrScale = unsafe { std::mem::transmute(at) };
        assert_eq!(unsafe { [f(0), f(1)] }, [1.0, CONSOLE_SCALE], "the title's own, by console");
        assert_eq!(FSR_SCALE + 20, FSR_SCALE_ON, "past both ways");
        put(page + 0xBC0, &fsr_scale(page, page + 0xBC0, at + 22).unwrap());
        put(at + 2, &jump(at + 2, page + 0xBC0, FSR_SCALE_BYTES.len()).unwrap());
        for ours in [0.5f32, 0.2, CONSOLE_SCALE] {
            word(page + T_FSR_SCALE, ours.to_bits());
            assert_eq!(unsafe { [f(0), f(1)] }, [ours; 2], "ours on every console");
            // SAFETY: a word of the test page.
            assert_eq!(unsafe { *((page + T_SCALE_USED) as *const f32) }, ours);
        }

        // A density: vmovss xmm0, [rip+value] ; ret
        let at = page + 0x880;
        word(page + 0x8C0, 3f32.to_bits());
        let mut c = Code::new(at);
        c.rip(&[0xC5, 0xFA, 0x10, 0x05], page + 0x8C0, &[]).unwrap();
        let first = c.bytes.clone();
        put(at, &first);
        put(at + first.len(), &[0xC3]);
        let (entry, code) = density(page, page + 0x980, at, &first, Some(4), T_TRAFFIC).unwrap();
        put(page + 0x980, &code);
        put(at, &jump(at, page + 0x980 + entry, first.len()).unwrap());
        word(page + T_TRAFFIC, 0.5f32.to_bits());
        // SAFETY: as above.
        let f: GetF = unsafe { std::mem::transmute(at) };
        assert_eq!(unsafe { f(data.as_ptr()) }, 1.5);
    }
}
