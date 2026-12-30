//! Where a segment lets the GPU wait.
//!
//! The console orders two pieces of GPU work only where the title asks for it:
//! a resource barrier, a pipeline flush, a wait on a label. Every one of those
//! is a full barrier here. The rest of the runtime adds waits of its own, a
//! leftover of when the title's were not all translated: after every shader
//! that may write memory, before every rendering scope, before every mesh
//! draw's preparation. Each empties the GPU, some thousands of times a frame.
//!
//! With `OLDWOLF_CORE2_TITLE_SYNC` (on; live) a segment has the title's waits
//! and those that work the title does not know of needs: an image cleared by a
//! transfer, draw commands built where earlier ones may still be read.

use std::cell::{Cell, RefCell};

use ash::vk;

thread_local! {
    static ON: Cell<bool> = const { Cell::new(false) };
    /// Images a transfer of ours wrote that nothing has waited for.
    static UNSETTLED: RefCell<Vec<vk::Image>> = const { RefCell::new(Vec::new()) };
    /// Set when `finish_depth_writes` copied a shader depth-storage UAV alias
    /// into a depth image via a transfer the title does not know about.
    static HIDDEN_DEPTH_WRITE: Cell<bool> = const { Cell::new(false) };
    /// The segment goes to a queue without graphics.
    static ASIDE: Cell<bool> = const { Cell::new(false) };
    /// And holds something that queue cannot do.
    static BACK: Cell<bool> = const { Cell::new(false) };
    /// First byte of the mesh command buffer the segment has not used.
    static MESH: Cell<u64> = const { Cell::new(0) };
}

/// While it lives, this thread records one segment. A segment starts behind a
/// full barrier, so nothing before it counts.
pub(super) struct Recording;

impl Recording {
    pub(super) fn enter() -> Self {
        set(crate::live::on(crate::live::Id::Core2TitleSync));
        Self
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        ASIDE.set(false);
        set(false);
    }
}

/// Whether the runtime orders what shaders write by itself.
pub(super) fn order_writes() -> bool {
    crate::direct::sync_shader_buffers() && !title_only()
}

/// What is recorded from here on is for a queue without graphics.
pub(super) fn aside(on: bool) {
    ASIDE.set(on);
    BACK.set(false);
}

/// The segment has to go to the main queue; `false`: it does anyway.
pub(in crate::direct) fn back() -> bool {
    BACK.set(BACK.get() || ASIDE.get());
    ASIDE.get()
}

/// Whether somebody said so since [`aside`].
pub(super) fn goes_back() -> bool {
    BACK.get()
}

/// Whether barriers may not name a stage of graphics.
pub(in crate::direct) fn is_aside() -> bool {
    ASIDE.get()
}

fn set(on: bool) {
    ON.set(on);
    MESH.set(0);
    settled();
}

/// This thread records a segment whose only waits are the title's.
pub(in crate::direct) fn title_only() -> bool {
    ON.get()
}

/// A full barrier (or one covering all transfer-to-target scopes) was recorded.
pub(super) fn settled() {
    UNSETTLED.with_borrow_mut(Vec::clear);
    HIDDEN_DEPTH_WRITE.set(false);
}

/// A shader depth-storage UAV write was copied into its primary depth image by
/// the runtime, so the next title barrier must stay full.
pub(in crate::direct) fn note_hidden_depth_write() {
    if title_only() {
        HIDDEN_DEPTH_WRITE.set(true);
    }
}

/// True if a hidden runtime depth-storage copy happened since the last full barrier.
pub(super) fn take_hidden_depth_write() -> bool {
    HIDDEN_DEPTH_WRITE.replace(false)
}

/// A transfer wrote `image` and nothing waits for it yet.
pub(in crate::direct) fn note_transfer(image: vk::Image) {
    if title_only() {
        UNSETTLED.with_borrow_mut(|images| {
            if !images.contains(&image) {
                images.push(image);
            }
        });
    }
}

/// Whether a rendering scope has to wait before it draws to `image`, which
/// has been used before. Draws to one target keep their order without.
pub(in crate::direct) fn target_waits(image: vk::Image) -> bool {
    !title_only()
        || UNSETTLED.with_borrow_mut(|images| {
            let at = images.iter().position(|i| *i == image);
            at.map(|at| images.swap_remove(at)).is_some()
        })
}

/// `bytes` of the mesh command buffer (`capacity` long) for one rendering
/// scope: where they start, and whether draws that read them must end first.
pub(in crate::direct) fn mesh_commands(bytes: u64, capacity: u64) -> (u64, bool) {
    if !title_only() {
        return (0, true);
    }
    let start = MESH.get();
    if start + bytes <= capacity {
        MESH.set(start + bytes);
        (start, false)
    } else {
        MESH.set(bytes);
        (0, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk::Handle;

    #[test]
    fn a_target_waits_only_for_a_transfer() {
        let (a, b) = (vk::Image::from_raw(1), vk::Image::from_raw(2));
        set(false);
        assert!(target_waits(a), "off: every scope waits");
        set(true);
        assert!(!target_waits(a));
        note_transfer(a);
        note_transfer(a);
        assert!(!target_waits(b));
        assert!(target_waits(a));
        assert!(!target_waits(a), "waited for once");
        note_transfer(b);
        settled();
        assert!(!target_waits(b), "the title's barrier covers it");
        note_hidden_depth_write();
        assert!(take_hidden_depth_write(), "hidden depth copy requires a full barrier");
        assert!(!take_hidden_depth_write(), "consumed once");
        note_hidden_depth_write();
        settled();
        assert!(!take_hidden_depth_write(), "settled clears hidden depth write");
        set(false);
    }

    #[test]
    fn mesh_commands_wait_when_the_buffer_comes_round() {
        set(false);
        assert_eq!(mesh_commands(10, 100), (0, true));
        set(true);
        assert_eq!(mesh_commands(60, 100), (0, false));
        assert_eq!(mesh_commands(40, 100), (60, false));
        assert_eq!(mesh_commands(0, 100), (100, false));
        assert_eq!(mesh_commands(30, 100), (0, true));
        assert_eq!(mesh_commands(30, 100), (30, false));
        set(true);
        assert_eq!(mesh_commands(100, 100), (0, false), "a new segment");
        set(false);
    }
}
