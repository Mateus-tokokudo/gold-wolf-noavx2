// SPDX-License-Identifier: GPL-3.0-or-later
// First person: the game's own on-foot first-person view, which it ships but does not offer.
// Fields and call found by ChuangHoward902/first-person-native (MIT); catch and restore
// logic ported from ACDevkit/Kerosene src/firstperson.cpp.
//
// The on-foot view mode lives in a camera component (vtable RVA 0x65B7D70). Its per-frame
// update calls the view-mode switch (RVA 0xAA00F0) at RVA 0x4224457 with the component in rcx.
// +0x98 current mode (0 third, 2 first), +0xA8 requested mode (-1 none). We redirect that one
// call through a stub that stores rcx, catch the component, put the call back, then hold
// +0xA8 = 2 while on. Off asks for 0 until the view switched, then restores the game's value.
//
// Live: `@first_person=1` in the skip file (mod menu row), F6 flips it in game.

use std::ffi::c_void;
use std::time::{Duration, Instant};

const TIMESTAMP: u32 = 1_794_606_036;
const IMAGE_SIZE: u64 = 0x0B06_D000;
const CALL_SITE: usize = 0x0422_4457;
const SWITCH: usize = 0x00AA_00F0;
const VTABLE: usize = 0x065B_7D70;
const UPDATE: usize = 0x0422_40E0;
const MODE: usize = 0x98;
const REQUEST: usize = 0xA8;
const FIRST: i32 = 2;
const THIRD: i32 = 0;
const VK_F6: i32 = 0x75;

const SIGS: [(usize, &[u8]); 3] = [
    (CALL_SITE - 3, &[0x48, 0x89, 0xF1, 0xE8, 0x94, 0xBC, 0x87, 0xFC, 0x48, 0x89, 0xF1]),
    (SWITCH, &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0xCE, 0x8B, 0x89, 0xA4, 0, 0, 0, 0x8B, 0x9E, 0xA8, 0, 0, 0]),
    (SWITCH + 0x41, &[0x83, 0xBE, 0x98, 0, 0, 0, 0x02]),
];

#[repr(C)]
struct Mbi {
    base: *mut c_void,
    alloc_base: *mut c_void,
    alloc_protect: u32,
    partition: u16,
    region: usize,
    state: u32,
    protect: u32,
    kind: u32,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentProcess() -> *mut c_void;
    fn ReadProcessMemory(p: *mut c_void, at: *const c_void, out: *mut c_void, n: usize, done: *mut usize) -> i32;
    fn WriteProcessMemory(p: *mut c_void, at: *mut c_void, src: *const c_void, n: usize, done: *mut usize) -> i32;
    fn VirtualQuery(at: *const c_void, out: *mut Mbi, n: usize) -> usize;
    fn VirtualAlloc(at: *mut c_void, n: usize, kind: u32, protect: u32) -> *mut c_void;
    fn VirtualProtect(at: *mut c_void, n: usize, protect: u32, old: *mut u32) -> i32;
    fn FlushInstructionCache(p: *mut c_void, at: *const c_void, n: usize) -> i32;
}

#[link(name = "user32")]
unsafe extern "system" {
    fn GetAsyncKeyState(vk: i32) -> i16;
    fn GetForegroundWindow() -> *mut c_void;
    fn GetWindowThreadProcessId(w: *mut c_void, pid: *mut u32) -> u32;
}

/// A fresh RWX page within +-2 GB of `at` (a rel32 jump reaches it). Never freed.
pub(crate) fn alloc_near(at: usize) -> Option<usize> {
    let gran = 0x10000usize;
    let mut d = gran;
    while d < 0x7FF0_0000 {
        for a in [(at - d) & !(gran - 1), (at + d) & !(gran - 1)] {
            let mut mi: Mbi = unsafe { std::mem::zeroed() };
            // SAFETY: plain queries and a fresh reservation.
            if unsafe { VirtualQuery(a as _, &mut mi, size_of::<Mbi>()) } == 0 || mi.state != 0x10000 {
                continue;
            }
            let p = unsafe { VirtualAlloc(a as _, 0x1000, 0x3000, 0x40) };
            if !p.is_null() {
                return Some(p as usize);
            }
        }
        d += gran;
    }
    None
}

/// Writes `bytes` over title code (protection lifted for the write) and flushes.
///
/// # Safety
/// `at..at + bytes.len()` is title code no thread runs at the time.
pub(crate) unsafe fn write_code(at: usize, bytes: &[u8]) -> bool {
    let mut old = 0;
    // SAFETY: per the caller.
    unsafe {
        if VirtualProtect(at as _, bytes.len(), 0x40, &mut old) == 0 {
            return false;
        }
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len());
        VirtualProtect(at as _, bytes.len(), old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), at as _, bytes.len());
    }
    true
}

/// Fault-safe read of game memory (fails instead of crashing on a freed page).
fn peek<const N: usize>(at: usize) -> Option<[u8; N]> {
    let mut out = [0u8; N];
    let mut done = 0;
    // SAFETY: ReadProcessMemory on our own process reports a bad address instead of faulting.
    let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), at as _, out.as_mut_ptr().cast(), N, &mut done) };
    (ok != 0 && done == N).then_some(out)
}
fn read_i32(at: usize) -> Option<i32> {
    peek::<4>(at).map(i32::from_le_bytes)
}
fn read_u64(at: usize) -> Option<u64> {
    peek::<8>(at).map(u64::from_le_bytes)
}
fn write_i32(at: usize, v: i32) -> bool {
    let mut done = 0;
    // SAFETY: as peek; a data field of a live component.
    unsafe { WriteProcessMemory(GetCurrentProcess(), at as _, (&v as *const i32).cast(), 4, &mut done) != 0 && done == 4 }
}

fn f6_pressed(down_before: &mut bool) -> bool {
    // SAFETY: plain queries.
    let down = unsafe { GetAsyncKeyState(VK_F6) } < 0;
    let edge = down && !*down_before;
    *down_before = down;
    if !edge {
        return false;
    }
    let mut pid = 0;
    // SAFETY: plain queries; room for the answer.
    unsafe { GetWindowThreadProcessId(GetForegroundWindow(), &mut pid) };
    pid == std::process::id()
}

fn live_switch(file: Option<&std::path::Path>) -> Option<bool> {
    let text = std::fs::read_to_string(file?).ok()?;
    text.lines().find_map(|l| match l.trim().strip_prefix("@first_person=")?.trim() {
        "1" | "on" | "true" => Some(true),
        "0" | "off" | "false" => Some(false),
        _ => None,
    })
}

struct Fp {
    base: usize,
    stub: usize,
    orig_rel: i32,
    patched: bool,
    comp: usize,
    applied: bool,
    saved: i32,
    restoring: bool,
    restore_by: Instant,
    next_verify: Instant,
}

impl Fp {
    fn is_comp(&self, c: usize) -> bool {
        c > 0x10000 && read_u64(c) == Some((self.base + VTABLE) as u64)
    }

    fn slot(&self) -> usize {
        self.stub + 0x40
    }

    fn write_rel(&self, rel: i32) -> bool {
        let at = (self.base + CALL_SITE + 1) as *mut c_void;
        let mut old = 0;
        // SAFETY: 4 bytes of the verified call instruction; one aligned store, so a game thread
        // sees the old or the new target.
        unsafe {
            if VirtualProtect(at, 4, 0x40, &mut old) == 0 {
                return false;
            }
            std::ptr::write_volatile(at.cast::<i32>(), rel);
            VirtualProtect(at, 4, old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), at, 4);
        }
        true
    }

    fn build_stub(&mut self) -> bool {
        if self.stub != 0 {
            return true;
        }
        let Some(stub) = alloc_near(self.base + CALL_SITE) else { return false };
        self.stub = stub;
        // mov [rip+0x39], rcx (slot at +0x40) ; jmp [rip+0] ; dq switch. Never freed.
        let mut code = [0u8; 0x48];
        code[..13].copy_from_slice(&[0x48, 0x89, 0x0D, 0x39, 0, 0, 0, 0xFF, 0x25, 0, 0, 0, 0]);
        code[13..21].copy_from_slice(&((self.base + SWITCH) as u64).to_le_bytes());
        // SAFETY: our own fresh RWX page.
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), self.stub as *mut u8, code.len());
            FlushInstructionCache(GetCurrentProcess(), self.stub as _, code.len());
        }
        true
    }

    fn arm(&mut self) -> bool {
        if self.patched {
            return true;
        }
        if !self.build_stub() {
            return false;
        }
        let rel = self.stub as i64 - (self.base + CALL_SITE + 5) as i64;
        let Ok(rel) = i32::try_from(rel) else { return false };
        // SAFETY: our stub page.
        unsafe { std::ptr::write_volatile(self.slot() as *mut u64, 0) };
        self.patched = self.write_rel(rel);
        self.patched
    }

    fn disarm(&mut self) {
        if self.patched && self.write_rel(self.orig_rel) {
            self.patched = false;
        }
    }

    /// The caught, checked component; 0 while catching. Re-checked every 3 s.
    fn component(&mut self, now: Instant) -> usize {
        if self.comp != 0 && !self.is_comp(self.comp) {
            tracing::info!(comp = format_args!("{:#x}", self.comp), "first person: camera component gone, catching again");
            self.comp = 0;
            self.applied = false;
            self.restoring = false;
        }
        if self.patched {
            // SAFETY: our stub page.
            let c = unsafe { std::ptr::read_volatile(self.slot() as *const u64) } as usize;
            if c != 0 && self.is_comp(c) {
                self.disarm();
                self.next_verify = now + Duration::from_secs(3);
                if c != self.comp {
                    self.comp = c;
                    self.applied = false;
                    self.restoring = false;
                    let req = read_i32(c + REQUEST).unwrap_or(-1);
                    self.saved = if req == FIRST { -1 } else { req };
                    tracing::info!(comp = format_args!("{c:#x}"), req, "first person: camera component caught");
                }
            }
        } else if (self.comp == 0 || now >= self.next_verify) && !self.arm() {
            self.next_verify = now + Duration::from_secs(30);
        }
        self.comp
    }

    fn put_back(&mut self, now: Instant) -> bool {
        if !self.applied || self.comp == 0 {
            self.applied = false;
            return true;
        }
        self.applied = false;
        let Some(cur) = read_i32(self.comp + REQUEST) else { return false };
        if cur != FIRST {
            return true;
        }
        let to = if self.saved >= 0 && self.saved != FIRST { self.saved } else { THIRD };
        if !write_i32(self.comp + REQUEST, to) {
            return false;
        }
        self.restoring = to != self.saved;
        self.restore_by = now + Duration::from_secs(2);
        true
    }

    fn finish_restore(&mut self, now: Instant) -> bool {
        if !self.restoring {
            return true;
        }
        if self.comp == 0 || !self.is_comp(self.comp) {
            self.restoring = false;
            return true;
        }
        let (Some(m), Some(req)) = (read_i32(self.comp + MODE), read_i32(self.comp + REQUEST)) else { return false };
        if m == FIRST && now < self.restore_by {
            return true;
        }
        if req == THIRD && !write_i32(self.comp + REQUEST, self.saved) {
            return false;
        }
        self.restoring = false;
        true
    }

    /// One step; false = a game memory access failed (feature off for the session).
    fn tick(&mut self, on: bool, now: Instant) -> bool {
        if !self.finish_restore(now) {
            return false;
        }
        if !on {
            return true;
        }
        let c = self.component(now);
        if c == 0 {
            return true;
        }
        self.restoring = false;
        let Some(req) = read_i32(c + REQUEST) else { return false };
        if req != FIRST {
            if !self.applied {
                self.saved = req;
            }
            if !write_i32(c + REQUEST, FIRST) {
                return false;
            }
        }
        self.applied = true;
        true
    }
}

fn verify(base: usize) -> Option<i32> {
    for (rva, bytes) in SIGS {
        let now = peek::<24>(base + rva)?;
        if &now[..bytes.len()] != bytes {
            tracing::warn!(rva = format_args!("{rva:#x}"), "first person: game code differs, not available");
            return None;
        }
    }
    if read_u64(base + VTABLE + 5 * 8) != Some((base + UPDATE) as u64) {
        tracing::warn!("first person: camera class not where expected, not available");
        return None;
    }
    read_i32(base + CALL_SITE + 1)
}

/// Starts the watcher thread (does nothing until switched on).
pub(crate) fn start(base: usize, size: u64, timestamp: u32) {
    if timestamp != TIMESTAMP || size != IMAGE_SIZE || std::env::var_os("VICTORY_FIRST_PERSON").is_some_and(|v| v == "off") {
        return;
    }
    let file = std::env::var_os("VICTORY_SKIP_FILE").filter(|v| !v.is_empty()).map(std::path::PathBuf::from);
    let default_on = std::env::var_os("VICTORY_FIRST_PERSON").is_some_and(|v| v == "1");
    let run = move || {
        let mut fp: Option<Fp> = None;
        let mut dead = false;
        let (mut file_on, mut flip, mut f6_down, mut was_on) = (default_on, false, false, false);
        let mut next_read = Instant::now();
        loop {
            std::thread::sleep(Duration::from_millis(16));
            let now = Instant::now();
            if now >= next_read {
                next_read = now + Duration::from_millis(500);
                let v = live_switch(file.as_deref()).unwrap_or(default_on);
                if v != file_on {
                    file_on = v;
                    flip = false;
                }
            }
            if f6_pressed(&mut f6_down) {
                flip = !flip;
            }
            let on = (file_on != flip) && !dead;
            if on != was_on {
                was_on = on;
                tracing::info!(on, "first person (@first_person / F6)");
            }
            if dead || (!on && fp.is_none()) {
                continue;
            }
            let f = fp.get_or_insert_with(|| {
                let orig_rel = verify(base);
                if orig_rel.is_none() {
                    dead = true;
                }
                Fp {
                    base,
                    stub: 0,
                    orig_rel: orig_rel.unwrap_or(0),
                    patched: false,
                    comp: 0,
                    applied: false,
                    saved: -1,
                    restoring: false,
                    restore_by: now,
                    next_verify: now,
                }
            });
            if dead {
                continue;
            }
            if !on && was_on_edge(f) {
                if !f.put_back(now) {
                    dead = true;
                }
                f.disarm();
            }
            if !dead && !f.tick(on, now) {
                tracing::warn!("first person: a game memory access failed, off for this session");
                let _ = f.put_back(now);
                f.disarm();
                dead = true;
            }
        }
    };
    if let Err(e) = std::thread::Builder::new().name("victory-first-person".to_owned()).spawn(run) {
        tracing::warn!(error = %e, "first person watcher not started");
    }
}

/// Switched off while our request is still held or the call is still redirected.
fn was_on_edge(f: &Fp) -> bool {
    f.applied || f.patched
}
