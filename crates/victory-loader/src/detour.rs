// Ported from Mandy (https://github.com/MandyFR/mandy, commit 138bd8c),
// `crates/leonida-loader/src/detour.rs`.
// Author: Mandy <mandy@noreply.getmandy.ch> and contributors.
// License: GPL-3.0-or-later.

//! Function replacements, call-site redirects, and inline call stubs.
//!
//! ```text
//! function:  jmp relay              ; E9 rel32, over its first instructions
//! relay:     jmp [rip+0]; <hook>    ; FF 25 00000000, imm64
//! ```
//!
//! The relay lies in a page of ours within reach of a 32-bit jump of the
//! function (as the TLS thunks do, `crate::tls::near`); the hook may lie
//! anywhere. The bytes replaced are compared against the image before anything
//! is written, so another build is refused and not broken.

use std::sync::Mutex;

use victory_core::title_code::Expected;
use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, VirtualProtect};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// `jmp [rip+0]`, followed by the address.
const JUMP: [u8; 6] = [0xFF, 0x25, 0, 0, 0, 0];
const JUMP_LEN: usize = JUMP.len() + 8;
/// The most bytes a replacement or stub displaces.
const MAX_DISPLACED: usize = 19;
/// One relay or stub's room in a page.
const SLOT: usize = (JUMP_LEN + MAX_DISPLACED + JUMP_LEN).next_multiple_of(64);
const PAGE: usize = 0x1000;
/// How far from a function a page of an earlier relay may lie to serve it too.
const REACH: usize = 0x6000_0000;

/// Our pages and how much of each is used.
static PAGES: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

#[derive(Debug, thiserror::Error)]
pub enum DetourError {
    #[error("a replacement displaces 5 to {MAX_DISPLACED} bytes and a patch as many as it replaces, not {0}")]
    Length(usize),
    #[error("the code at {0:#x} is not the code the hook was written for")]
    OtherCode(usize),
    #[error("no free page near {0:#x}")]
    NoRoom(usize),
    #[error("{0:#x} is out of reach of a 32-bit displacement")]
    Reach(usize),
    #[error("the code at {0:#x} cannot be made writable")]
    Protect(usize),
}

/// The 32-bit displacement that takes a five-byte jump or call at `target`
/// to `hook`: to the hook itself where it is in reach, else to a relay
/// (`jmp [rip+0]; <hook>`) in a page of ours near `target`.
fn reach(target: usize, hook: usize) -> Result<i32, DetourError> {
    let aim = |to: usize| i32::try_from(to as i64 - (target + 5) as i64).ok();
    if let Some(jump) = aim(hook) {
        return Ok(jump);
    }
    let mut pages = PAGES.lock().unwrap_or_else(|e| e.into_inner());
    let serves = |&(page, used): &(usize, usize)| page.abs_diff(target) <= REACH && used + SLOT <= PAGE;
    let index = match pages.iter().position(serves) {
        Some(index) => index,
        None => {
            let page = crate::tls::near(target, 0).map_err(|_| DetourError::NoRoom(target))?;
            pages.push((page as usize, 0));
            pages.len() - 1
        }
    };
    let (page, used) = pages[index];
    let relay = page + used;
    let jump = aim(relay).ok_or(DetourError::Reach(relay))?;
    let mut code = Vec::with_capacity(JUMP_LEN);
    code.extend_from_slice(&JUMP);
    code.extend_from_slice(&(hook as u64).to_le_bytes());
    // SAFETY: our page, executable whenever a relay in it can run.
    unsafe {
        let mut old = 0u32;
        if VirtualProtect(page as *const _, PAGE, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return Err(DetourError::Protect(page));
        }
        std::ptr::copy_nonoverlapping(code.as_ptr(), relay as *mut u8, code.len());
        VirtualProtect(page as *const _, PAGE, PAGE_EXECUTE_READ, &mut old);
        FlushInstructionCache(GetCurrentProcess(), relay as *const _, code.len());
    }
    pages[index].1 = used + SLOT;
    Ok(jump)
}

/// Puts `hook` in place of the function at `target` for good: the function's
/// entry jumps to the hook (directly, or through a relay in a page of ours
/// when the hook is out of a 32-bit jump's reach) and nothing that can run the
/// function as it was is kept. `entry` names the function's first bytes,
/// compared with the image before anything is written, so another build is
/// refused and not broken. On an error the function is as it was.
///
/// # Safety
/// `target` is the start of a function in mapped code, at least five bytes
/// long, whose first bytes are `entry`; `hook` has the function's signature
/// and lives as long as the process; no thread is executing those bytes.
pub unsafe fn replace(target: usize, entry: &(impl Expected + ?Sized), hook: usize) -> Result<(), DetourError> {
    let len = entry.length();
    if !(5..=MAX_DISPLACED).contains(&len) {
        return Err(DetourError::Length(len));
    }
    // SAFETY: mapped code, by contract.
    if unsafe { entry.read(target) }.is_none() {
        return Err(DetourError::OtherCode(target));
    }
    let jump = reach(target, hook)?;
    // SAFETY: the function's first bytes, by contract, made writable for the
    // jump and given their protection back.
    unsafe {
        let mut old = 0u32;
        if VirtualProtect(target as *const _, len, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return Err(DetourError::Protect(target));
        }
        let bytes = std::slice::from_raw_parts_mut(target as *mut u8, len);
        bytes[0] = 0xE9;
        bytes[1..5].copy_from_slice(&jump.to_le_bytes());
        bytes[5..].fill(0xCC);
        VirtualProtect(target as *const _, len, old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), target as *const _, len);
    }
    tracing::trace!(
        target = format_args!("{target:#x}"),
        hook = format_args!("{hook:#x}"),
        "replacement: placed"
    );
    Ok(())
}

/// Makes the call at `target` (the five bytes `old`: `E8` and a 32-bit
/// displacement) call `hook` in place of the function it named. On an error
/// the code is as it was.
///
/// # Safety
/// `target` is a direct call in mapped code whose bytes are `old`; `hook`
/// may be called there and lives as long as the process; no thread is
/// executing those bytes.
pub unsafe fn call_site(target: usize, old: &[u8; 5], hook: usize) -> Result<(), DetourError> {
    if old[0] != 0xE8 {
        return Err(DetourError::OtherCode(target));
    }
    // SAFETY: mapped code, by contract.
    if unsafe { std::slice::from_raw_parts(target as *const u8, 5) } != old {
        return Err(DetourError::OtherCode(target));
    }
    let to = reach(target, hook)?;
    let mut new = [0xE8u8; 5];
    new[1..].copy_from_slice(&to.to_le_bytes());
    // SAFETY: as this function's contract.
    unsafe { patch(target, old, &new) }
}

/// [`call_site`] for a direct jump (`E9`).
///
/// # Safety
/// As [`call_site`], of a jump.
pub unsafe fn jump_site(target: usize, old: &[u8; 5], hook: usize) -> Result<(), DetourError> {
    // SAFETY: mapped code, by contract.
    if old[0] != 0xE9 || unsafe { std::slice::from_raw_parts(target as *const u8, 5) } != old {
        return Err(DetourError::OtherCode(target));
    }
    let to = reach(target, hook)?;
    let mut new = *old;
    new[1..].copy_from_slice(&to.to_le_bytes());
    // SAFETY: as this function's contract.
    unsafe { patch(target, old, &new) }
}

/// Writes `new` over the bytes `old` of title code at `target`.
///
/// # Safety
/// `target` is mapped code whose bytes `old` are whole instructions, and
/// `new` is code that may stand there; no thread is executing those bytes.
pub unsafe fn patch(target: usize, old: &(impl Expected + ?Sized), new: &[u8]) -> Result<(), DetourError> {
    let len = old.length();
    if len == 0 || new.len() != len {
        return Err(DetourError::Length(new.len()));
    }
    // SAFETY: mapped code, by contract.
    unsafe {
        if old.read(target).is_none() {
            return Err(DetourError::OtherCode(target));
        }
        let mut before = 0u32;
        if VirtualProtect(target as *const _, len, PAGE_EXECUTE_READWRITE, &mut before) == 0 {
            return Err(DetourError::Protect(target));
        }
        std::ptr::copy_nonoverlapping(new.as_ptr(), target as *mut u8, len);
        VirtualProtect(target as *const _, len, before, &mut before);
        FlushInstructionCache(GetCurrentProcess(), target as *const _, len);
    }
    Ok(())
}

/// Puts `stub` (position-independent code ending in `ret`) in a page of ours
/// near `target` and writes a call to it over the instructions `old` there.
///
/// # Safety
/// `target` is mapped code whose bytes `old` are whole instructions that no
/// branch enters but at their first; `stub` may run in their place; no thread
/// is executing those bytes.
pub unsafe fn call_stub(target: usize, old: &(impl Expected + ?Sized), stub: &[u8]) -> Result<(), DetourError> {
    // SAFETY: forwarded from `call_stub`'s safety contract.
    unsafe { call_stub_in(&PAGES, target, old, stub) }
}

unsafe fn call_stub_in(
    pages_pool: &Mutex<Vec<(usize, usize)>>,
    target: usize,
    old: &(impl Expected + ?Sized),
    stub: &[u8],
) -> Result<(), DetourError> {
    if !(5..=MAX_DISPLACED).contains(&old.length()) {
        return Err(DetourError::Length(old.length()));
    }
    if stub.is_empty() || stub.len() > SLOT {
        return Err(DetourError::Length(stub.len()));
    }
    // SAFETY: mapped code, by contract.
    if unsafe { old.read(target) }.is_none() {
        return Err(DetourError::OtherCode(target));
    }
    let mut pages = pages_pool.lock().unwrap_or_else(|e| e.into_inner());
    let serves = |&(page, used): &(usize, usize)| page.abs_diff(target) <= REACH && used + SLOT <= PAGE;
    let index = match pages.iter().position(serves) {
        Some(index) => index,
        None => {
            let page = crate::tls::near(target, 0).map_err(|_| DetourError::NoRoom(target))?;
            pages.push((page as usize, 0));
            pages.len() - 1
        }
    };
    let (page, used) = pages[index];
    let at = page + used;
    let to = i32::try_from(at as i64 - (target + 5) as i64).map_err(|_| DetourError::Reach(at))?;
    let mut new = vec![0x90u8; old.length()];
    new[0] = 0xE8;
    new[1..5].copy_from_slice(&to.to_le_bytes());
    // SAFETY: our page, executable whenever code in it can run.
    unsafe {
        let mut was = 0u32;
        if VirtualProtect(page as *const _, PAGE, PAGE_EXECUTE_READWRITE, &mut was) == 0 {
            return Err(DetourError::Protect(page));
        }
        std::ptr::copy_nonoverlapping(stub.as_ptr(), at as *mut u8, stub.len());
        VirtualProtect(page as *const _, PAGE, PAGE_EXECUTE_READ, &mut was);
        FlushInstructionCache(GetCurrentProcess(), at as *const _, stub.len());
    }
    // SAFETY: as this function's contract.
    unsafe { patch(target, old, &new) }?;
    pages[index].1 = used + SLOT;
    Ok(())
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

    #[test]
    fn replace_routes_calls_to_hook_and_refuses_mismatch() {
        extern "system" fn hook(x: u64) -> u64 {
            x.wrapping_mul(3) + 1
        }
        // `mov eax, ecx; add eax, 2; ret` (6 bytes)
        let orig = [0x89u8, 0xC8, 0x83, 0xC0, 0x02, 0xC3];
        // SAFETY: private executable page for this test.
        unsafe {
            let page = VirtualAlloc(std::ptr::null(), PAGE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            assert!(!page.is_null());
            std::ptr::copy_nonoverlapping(orig.as_ptr(), page.cast(), orig.len());
            let mut old = 0u32;
            assert_ne!(VirtualProtect(page, PAGE, PAGE_EXECUTE_READ, &mut old), 0);
            let f: extern "system" fn(u64) -> u64 = std::mem::transmute(page);
            assert_eq!(f(10), 12);

            let wrong = [0x90u8; 6];
            assert!(matches!(
                replace(page as usize, &wrong, hook as *const () as usize),
                Err(DetourError::OtherCode(_))
            ));
            assert_eq!(f(10), 12);

            replace(page as usize, &orig, hook as *const () as usize).expect("replace succeeds");
            assert_eq!(f(10), 31);
            assert_ne!(VirtualFree(page, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn call_stub_patches_target_and_executes_stub() {
        let code = [0x90u8, 0x90, 0x90, 0x90, 0x90, 0xC3];
        let stub = [0xB8u8, 42, 0, 0, 0, 0xC3];
        let local_pages: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
        // SAFETY: private executable page for this test.
        unsafe {
            let mem = VirtualAlloc(std::ptr::null(), PAGE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            assert!(!mem.is_null());
            std::ptr::copy_nonoverlapping(code.as_ptr(), mem.cast(), code.len());
            let mut old = 0u32;
            assert_ne!(VirtualProtect(mem, PAGE, PAGE_EXECUTE_READ, &mut old), 0);
            call_stub_in(&local_pages, mem as usize, &[0x90; 5], &stub).expect("call_stub succeeds");
            let func: extern "system" fn() -> u32 = std::mem::transmute(mem);
            assert_eq!(func(), 42);
            for (p, _) in local_pages.into_inner().unwrap() {
                assert_ne!(VirtualFree(p as *mut _, 0, MEM_RELEASE), 0);
            }
            assert_ne!(VirtualFree(mem, 0, MEM_RELEASE), 0);
        }
    }
}
