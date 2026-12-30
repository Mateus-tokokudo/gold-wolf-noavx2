// SPDX-License-Identifier: GPL-3.0-or-later
// Live crowd and traffic density: the title's population density getters scaled on return.
// Getters and scheme from gabztoo/LumeGX-RDNA1 a9e35f58f (port of larpcity a55161f6 by
// ZerefDragnee1l), build 1.0.2.1.
//
// Each getter's first instruction(s) move to a trampoline in a page near the image; the getter
// then jumps to a stub there that calls the trampoline and multiplies xmm0 by a scale kept in
// the same page. Live: `@crowd=<0..150>` and `@traffic=<0..150>` (percent) in the skip file;
// `VICTORY_CROWD` / `VICTORY_TRAFFIC` give the start value. `VICTORY_POPULATION=0`: no hooks.

use std::time::Duration;

use super::first_person::{alloc_near, write_code};

/// (rva, prologue bytes moved to the trampoline, offset of a rip-relative disp32 in them, scale slot)
const GETTERS: [(usize, &[u8], Option<usize>, usize); 5] = [
    // ped desired active count fraction: sub rsp,48h ; vmovaps [rsp+30h],xmm7 (capped at 100 %)
    (0x4_0580, &[0x48, 0x83, 0xEC, 0x48, 0xC5, 0xF8, 0x29, 0x7C, 0x24, 0x30], None, CAP),
    // ped density: vmovss xmm0,[rip+disp32]
    (0x4ED_4F00, &[0xC5, 0xFA, 0x10, 0x05, 0x78, 0x09, 0xF0, 0x01], Some(4), CROWD),
    // scenario ped density
    (0xE_9F40, &[0xC5, 0xFA, 0x10, 0x05, 0x3C, 0xB9, 0xCE, 0x06], Some(4), CROWD),
    // road vehicle density
    (0x513_F300, &[0xC5, 0xFA, 0x10, 0x05, 0x0C, 0x8A, 0x36, 0x05], Some(4), TRAFFIC),
    // parked vehicle density
    (0x4F5_66A0, &[0xC5, 0xFA, 0x10, 0x05, 0x78, 0x16, 0x55, 0x05], Some(4), TRAFFIC),
];
const CAP: usize = 0;
const CROWD: usize = 4;
const TRAFFIC: usize = 8;
const TIMESTAMP: u32 = 1_794_606_036;

fn rel32(from_end: usize, to: usize) -> Option<[u8; 4]> {
    i32::try_from(to as i64 - from_end as i64).ok().map(i32::to_le_bytes)
}

/// Places the hooks (before the title runs) and starts the live reader.
pub(crate) fn start(base: usize, size: u64, timestamp: u32) {
    if timestamp != TIMESTAMP || size != 0x0B06_D000 || std::env::var_os("VICTORY_POPULATION").is_some_and(|v| v == "0") {
        return;
    }
    for &(rva, bytes, _, _) in &GETTERS {
        // SAFETY: inside the mapped image of this exact build (timestamp and size checked).
        if unsafe { std::slice::from_raw_parts((base + rva) as *const u8, bytes.len()) } != bytes {
            tracing::warn!(rva = format_args!("{rva:#x}"), "population: getter differs, crowd/traffic not hooked");
            return;
        }
    }
    let Some(page) = alloc_near(base + 0x200_0000) else {
        tracing::warn!("population: no page near the image, crowd/traffic not hooked");
        return;
    };
    let set = move |crowd: f32, traffic: f32| {
        for (slot, v) in [(CAP, crowd.min(1.0)), (CROWD, crowd), (TRAFFIC, traffic)] {
            // SAFETY: our own page; an aligned 4-byte store the stubs read whole.
            unsafe { std::ptr::write_volatile((page + slot) as *mut f32, v) };
        }
    };
    let start_pct = |k: &str| std::env::var(k).ok().and_then(|v| v.trim().parse::<f32>().ok()).unwrap_or(100.0);
    let (c0, t0) = (start_pct("VICTORY_CROWD"), start_pct("VICTORY_TRAFFIC"));
    set((c0 / 100.0).clamp(0.0, 1.5), (t0 / 100.0).clamp(0.0, 1.5));

    for (i, &(rva, bytes, rip, slot)) in GETTERS.iter().enumerate() {
        let at = base + rva;
        let tramp = page + 0x40 + i * 0x80;
        let stub = tramp + 0x30;
        let target = stub + 0x30;
        // Trampoline: the moved prologue, then jmp [rip+0] ; dq at + len.
        let mut t = bytes.to_vec();
        if let Some(o) = rip {
            let disp = i32::from_le_bytes(t[o..o + 4].try_into().unwrap_or_default());
            let abs = (at + bytes.len()) as i64 + i64::from(disp);
            let Some(new) = rel32(tramp + bytes.len(), abs as usize) else { return };
            t[o..o + 4].copy_from_slice(&new);
        }
        t.extend_from_slice(&[0xFF, 0x25, 0, 0, 0, 0]);
        t.extend_from_slice(&((at + bytes.len()) as u64).to_le_bytes());
        // Stub: pushfq ; sub rsp,20h ; call [rip+target] ; vmulss xmm0,xmm0,[rip+scale] ; add rsp,20h ; popfq ; ret
        let mut s = vec![0x9C, 0x48, 0x83, 0xEC, 0x20, 0xFF, 0x15];
        let Some(r) = rel32(stub + s.len() + 4, target) else { return };
        s.extend_from_slice(&r);
        s.extend_from_slice(&[0xC5, 0xFA, 0x59, 0x05]);
        let Some(r) = rel32(stub + s.len() + 4, page + slot) else { return };
        s.extend_from_slice(&r);
        s.extend_from_slice(&[0x48, 0x83, 0xC4, 0x20, 0x9D, 0xC3]);
        // The getter: jmp stub, the rest nops.
        let Some(r) = rel32(at + 5, stub) else { return };
        let mut g = vec![0xE9];
        g.extend_from_slice(&r);
        g.resize(bytes.len(), 0x90);
        // SAFETY: our own page; then title code no thread runs yet (called before the title starts).
        unsafe {
            std::ptr::copy_nonoverlapping(t.as_ptr(), tramp as *mut u8, t.len());
            std::ptr::copy_nonoverlapping(s.as_ptr(), stub as *mut u8, s.len());
            std::ptr::write_unaligned(target as *mut u64, tramp as u64);
            if !write_code(at, &g) {
                tracing::warn!(rva = format_args!("{rva:#x}"), "population: getter not hooked");
                return;
            }
        }
    }
    tracing::info!(crowd = c0, traffic = t0, "population: crowd and traffic hooked (@crowd / @traffic, percent)");

    let Some(file) = std::env::var_os("VICTORY_SKIP_FILE").filter(|v| !v.is_empty()) else { return };
    let read = move || {
        let (mut last_c, mut last_t) = (c0, t0);
        loop {
            std::thread::sleep(Duration::from_millis(500));
            let Ok(text) = std::fs::read_to_string(&file) else { continue };
            let pct = |key: &str, def: f32| {
                text.lines()
                    .find_map(|l| l.trim().strip_prefix(key)?.trim().parse::<f32>().ok())
                    .filter(|v| v.is_finite())
                    .unwrap_or(def)
                    .clamp(0.0, 150.0)
            };
            let (c, t) = (pct("@crowd=", c0), pct("@traffic=", t0));
            if c != last_c || t != last_t {
                set(c / 100.0, t / 100.0);
                tracing::info!(crowd = c, traffic = t, "population: live crowd / traffic");
                (last_c, last_t) = (c, t);
            }
        }
    };
    if let Err(e) = std::thread::Builder::new().name("victory-population".to_owned()).spawn(read) {
        tracing::warn!(error = %e, "population: live reader not started");
    }
}
