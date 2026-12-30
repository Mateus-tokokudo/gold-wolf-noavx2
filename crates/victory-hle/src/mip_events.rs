// Bridge for DirectStorage mip-event buffers, modeled on Mandy
// (https://github.com/MandyFR/mandy, commit 138bd8c),
// `crates/leonida-hle/src/modules/dstorage.rs` & `crates/leonida-gpu/src/mips.rs`.
// Author: Mandy <mandy@noreply.getmandy.ch> and contributors (adapted for Oldwolf).
// License: GPL-3.0-or-later.

//! Zero-cost bridge between `victory-hle::modules::dstorage` and Oldwolf's
//! event-driven mip streaming backend (`OLDWOLF_MIP_EVENTS`).
//!
//! When `OLDWOLF_MIP_EVENTS=0` (default), no hooks are registered, so
//! [`destination`] returns [`Destination::Title`] on a single relaxed load and
//! DirectStorage behaves byte-for-byte identically to the legacy path.

use std::sync::OnceLock;

/// A hold on a mip-event transient read buffer from request enqueue to request
/// completion (`landed`). Dropping without calling [`landed`] is never done by
/// `dstorage`, which always passes every `Destination::Buffer` to [`landed`].
pub trait MipHold: Send + Sync {
    /// Notes that the request wrote the first `n` bytes of its destination.
    fn brought(&self, n: usize);
    /// Signals that the request finished (`ok` or failed) and transfers the hold.
    fn finish(&self, ok: bool);
}

/// Where a DirectStorage address-destination request `[at, at + len)` lies.
pub enum Destination {
    /// Ordinary title memory (not a mip-event buffer).
    Title,
    /// Inside a mip-event transient buffer, held alive until [`landed`].
    Buffer(Box<dyn MipHold>),
    /// At a handle or straddling a mip-event buffer boundary: refused.
    Refused,
}

/// Backend callbacks installed by Oldwolf when `OLDWOLF_MIP_EVENTS > 0`.
pub trait MipDstorageHooks: Send + Sync {
    fn destination(&self, at: usize, len: usize) -> Destination;
    fn landed(&self, hold: Box<dyn MipHold>, ok: bool);
}

static HOOKS: OnceLock<&'static dyn MipDstorageHooks> = OnceLock::new();

/// Registers the backend hooks once at startup (when `OLDWOLF_MIP_EVENTS > 0`).
pub fn install(hooks: &'static dyn MipDstorageHooks) {
    let _ = HOOKS.set(hooks);
}

/// Whether mip-event DirectStorage routing is active.
#[inline]
pub fn active() -> bool {
    HOOKS.get().is_some()
}

/// Classifies `[at, at + len)` when a request is enqueued.
#[inline]
pub fn destination(at: usize, len: usize) -> Destination {
    match HOOKS.get() {
        Some(hooks) => hooks.destination(at, len),
        None => Destination::Title,
    }
}

/// Signals that a request into `dest` has finished (`ok` or failed), before
/// the status array entry after it is published.
#[inline]
pub fn landed(dest: Destination, ok: bool) {
    if let Destination::Buffer(hold) = dest
        && let Some(hooks) = HOOKS.get()
    {
        hooks.landed(hold, ok);
    }
}
