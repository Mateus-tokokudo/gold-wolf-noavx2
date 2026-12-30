//! Intra-segment resource tracker for `SYNC_ELIDE_DISJOINT`.
//!
//! Tracks images and guest buffer byte ranges read and written since the last
//! full pipeline barrier in a `core2` recording segment. When a
//! `Command::PipelineSync` arrives (and no hidden depth write or aside wait is
//! pending), elides the barrier only when one of three sound conditions holds:
//!
//! 1. **Trailing**: no remaining non-sync GPU command follows in this segment
//!    (segment end either runs `export()` which opens with `full_barrier`, or
//!    ends the command buffer while the next segment always opens with
//!    `full_barrier`).
//! 2. **Clean**: nothing has written any resource since the last full barrier.
//! 3. **Disjoint**: prior writes and reads since the last full barrier have
//!    known resources (no `heap`/`raw`/untracked unknown) and are strictly
//!    disjoint (no RAW, WAW, or WAR overlap) from every upcoming command up to
//!    the next barrier / segment end. When elided this way, the dirty and read
//!    sets are kept (NOT cleared) so a later barrier still sees earlier work.

use std::{
    collections::BTreeSet,
    ops::Range,
    sync::atomic::{AtomicU64, Ordering},
};

use ash::vk;

use super::super::{
    Command, Device, Resource,
    descriptors::{self, Slot},
};

#[derive(Default)]
pub(super) struct SyncElideStats {
    pub(super) elided_trailing: AtomicU64,
    pub(super) elided_clean: AtomicU64,
    pub(super) elided_disjoint: AtomicU64,
    pub(super) kept_conflict: AtomicU64,
    pub(super) kept_unknown: AtomicU64,
}

pub(super) static STATS: SyncElideStats = SyncElideStats {
    elided_trailing: AtomicU64::new(0),
    elided_clean: AtomicU64::new(0),
    elided_disjoint: AtomicU64::new(0),
    kept_conflict: AtomicU64::new(0),
    kept_unknown: AtomicU64::new(0),
};

pub(super) fn stats_snapshot() -> [u64; 5] {
    [
        STATS.elided_trailing.load(Ordering::Relaxed),
        STATS.elided_clean.load(Ordering::Relaxed),
        STATS.elided_disjoint.load(Ordering::Relaxed),
        STATS.kept_conflict.load(Ordering::Relaxed),
        STATS.kept_unknown.load(Ordering::Relaxed),
    ]
}

/// Summary of resources read and written by one command or a sequence of commands.
#[derive(Default, Debug, Clone)]
pub(super) struct AccessSet {
    pub(super) write_images: Vec<vk::Image>,
    pub(super) read_images: Vec<vk::Image>,
    pub(super) write_ranges: Vec<Range<u64>>,
    pub(super) read_ranges: Vec<Range<u64>>,
    pub(super) write_unknown: bool,
    pub(super) read_unknown: bool,
}

impl AccessSet {
    pub(super) fn clear(&mut self) {
        self.write_images.clear();
        self.read_images.clear();
        self.write_ranges.clear();
        self.read_ranges.clear();
        self.write_unknown = false;
        self.read_unknown = false;
    }

    pub(super) fn is_write_clean(&self) -> bool {
        !self.write_unknown && self.write_images.is_empty() && self.write_ranges.is_empty()
    }

    fn push_image(vec: &mut Vec<vk::Image>, img: vk::Image) {
        if img != vk::Image::null() && !vec.contains(&img) {
            vec.push(img);
        }
    }

    fn push_range(vec: &mut Vec<Range<u64>>, r: Range<u64>) {
        if r.start == 0 || r.start >= r.end {
            return;
        }
        // Merge if overlapping or adjacent to keep scans tiny.
        for existing in vec.iter_mut() {
            if existing.start <= r.end && r.start <= existing.end {
                existing.start = existing.start.min(r.start);
                existing.end = existing.end.max(r.end);
                return;
            }
        }
        vec.push(r);
    }

    pub(super) fn add_write_image(&mut self, img: vk::Image) {
        Self::push_image(&mut self.write_images, img);
    }

    pub(super) fn add_read_image(&mut self, img: vk::Image) {
        Self::push_image(&mut self.read_images, img);
    }

    pub(super) fn add_write_range(&mut self, r: Range<u64>) {
        Self::push_range(&mut self.write_ranges, r);
    }

    pub(super) fn add_read_range(&mut self, r: Range<u64>) {
        Self::push_range(&mut self.read_ranges, r);
    }

    pub(super) fn mark_unknown(&mut self) {
        self.write_unknown = true;
        self.read_unknown = true;
    }

    /// True if `self` (prior ops since last full barrier) has ANY possible
    /// RAW, WAW, or WAR conflict with `next` (upcoming ops before next barrier).
    pub(super) fn conflicts_with(&self, next: &Self) -> Conflict {
        let next_has_write = next.write_unknown || !next.write_images.is_empty() || !next.write_ranges.is_empty();
        let next_has_read = next.read_unknown || !next.read_images.is_empty() || !next.read_ranges.is_empty();
        let self_has_write = self.write_unknown || !self.write_images.is_empty() || !self.write_ranges.is_empty();
        let self_has_read = self.read_unknown || !self.read_images.is_empty() || !self.read_ranges.is_empty();

        // Unknown write before any upcoming access, or unknown upcoming access after any prior write.
        if self.write_unknown && (next_has_read || next_has_write) {
            return Conflict::Unknown;
        }
        if next.write_unknown && (self_has_write || self_has_read) {
            return Conflict::Unknown;
        }
        if next.read_unknown && self_has_write {
            return Conflict::Unknown;
        }
        if self.read_unknown && next_has_write {
            return Conflict::Unknown;
        }

        // Image RAW / WAW: prior write image vs upcoming read or write image.
        for &wi in &self.write_images {
            if next.read_images.contains(&wi) || next.write_images.contains(&wi) {
                return Conflict::Resource;
            }
        }
        // Image WAR: prior read image vs upcoming write image.
        for &ri in &self.read_images {
            if next.write_images.contains(&ri) {
                return Conflict::Resource;
            }
        }
        // Buffer range RAW / WAW.
        for wr in &self.write_ranges {
            if ranges_overlap(wr, &next.read_ranges) || ranges_overlap(wr, &next.write_ranges) {
                return Conflict::Resource;
            }
        }
        // Buffer range WAR.
        for rr in &self.read_ranges {
            if ranges_overlap(rr, &next.write_ranges) {
                return Conflict::Resource;
            }
        }
        Conflict::None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Conflict {
    None,
    Resource,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Decision {
    ElideTrailing,
    ElideClean,
    ElideDisjoint,
    KeepConflict,
    KeepUnknown,
}

fn ranges_overlap(a: &Range<u64>, list: &[Range<u64>]) -> bool {
    list.iter().any(|b| a.start < b.end && b.start < a.end)
}

fn record_resource_image(out: &mut AccessSet, resource: &Resource, write: bool) {
    match resource.image() {
        Some(held) => {
            if write {
                out.add_write_image(held.image);
            } else {
                out.add_read_image(held.image);
            }
        }
        None => {
            if write {
                out.write_unknown = true;
            } else {
                out.read_unknown = true;
            }
        }
    }
}

fn record_slot(owner: &Device, at: u64, effects: super::uses::Effects, out: &mut AccessSet) {
    match descriptors::slot_at(owner, at) {
        Some(Slot::Constant { address, size }) => {
            out.add_read_range(address..address.saturating_add(u64::from(size)));
        }
        Some(Slot::Plain { address, size, .. }) => {
            out.add_read_range(address..address.saturating_add(u64::from(size)));
        }
        Some(Slot::Buffer(view)) => {
            let writable = view.may_be_written() && effects.buffers;
            match view.guest_address() {
                Some(address) => {
                    let r = address..address.saturating_add(view.byte_len());
                    out.add_read_range(r.clone());
                    if writable {
                        out.add_write_range(r);
                    }
                }
                None => {
                    out.read_unknown = true;
                    if writable {
                        out.write_unknown = true;
                    }
                }
            }
        }
        Some(Slot::Image(view)) => {
            let writable = view.writable && effects.images;
            if let Some(range) = view.placed.as_ref().and_then(|t| t.guest_range()) {
                out.add_read_range(range);
            }
            match view.resident_image() {
                Some(held) => {
                    out.add_read_image(held.image);
                    if writable {
                        out.add_write_image(held.image);
                    }
                }
                None => {
                    out.read_unknown = true;
                    if writable {
                        out.write_unknown = true;
                    }
                }
            }
        }
        Some(Slot::Address { .. }) => {
            out.read_unknown = true;
            if effects.buffers {
                out.write_unknown = true;
            }
        }
        Some(Slot::Sampler(_) | Slot::Null) | None => {}
    }
}

/// Conservatively records every resource a `NativeDraw` may read or write.
pub(super) fn collect_native_draw(
    owner: &Device,
    draw: &super::super::graphics::native::NativeDraw,
    out: &mut AccessSet,
) {
    let effects = draw.effects();
    for target in draw.targets() {
        if target.read_only != 0 {
            out.add_read_image(target.image().image);
        } else {
            out.add_write_image(target.image().image);
        }
    }
    if effects.heap || effects.raw {
        out.mark_unknown();
        return;
    }
    draw.visit_guest_reads(|range| match range {
        Some(r) => out.add_read_range(r),
        None => out.read_unknown = true,
    });
    draw.visit_uses(|range, write| {
        if write {
            out.add_write_range(range);
        } else {
            out.add_read_range(range);
        }
    });
    for &at in draw.static_sync_handles() {
        record_slot(owner, at, effects, out);
    }
    for at in draw.dynamic_sync_handles().iter() {
        record_slot(owner, at, effects, out);
    }
}

/// Conservatively records every resource `command` may read or write.
pub(super) fn collect_command(owner: &Device, command: &Command, out: &mut AccessSet) {
    match command {
        Command::PipelineSync(_) | Command::WaitValue { .. } => {}
        Command::Copy(copy) => {
            match copy.src.guest_address() {
                Some(base) => out.add_read_range(base + copy.src_offset..base + copy.src_offset + copy.size),
                None => out.read_unknown = true,
            }
            match copy.dst.guest_address() {
                Some(base) => out.add_write_range(base + copy.dst_offset..base + copy.dst_offset + copy.size),
                None => out.write_unknown = true,
            }
        }
        Command::ImageCopy(copy) => {
            record_resource_image(out, &copy.src, false);
            record_resource_image(out, &copy.dst, true);
        }
        Command::Upscale(upscale) => {
            for input in upscale.reads() {
                record_resource_image(out, input, false);
            }
            record_resource_image(out, &upscale.output, true);
        }
        Command::TextureTransfer(transfer) => {
            if !transfer.authorized() {
                return;
            }
            match transfer.guest_buffer_range() {
                Some(range) => {
                    if transfer.upload {
                        out.add_read_range(range);
                    } else {
                        out.add_write_range(range);
                    }
                }
                None => {
                    if transfer.upload {
                        out.read_unknown = true;
                    } else {
                        out.write_unknown = true;
                    }
                }
            }
            record_resource_image(out, &transfer.image, transfer.upload);
        }
        Command::Clear { target, .. } | Command::ClearDepth { target, .. } => {
            out.add_write_image(target.image().image);
        }
        Command::NativeDispatch(dispatch) => {
            let effects = dispatch.effects();
            if effects.heap || effects.raw {
                out.mark_unknown();
                return;
            }
            if let Some(batch) = dispatch.indirect_batch() {
                if let Some(single) = dispatch.single_indirect_batch() {
                    if let Some(base) = single.arguments.guest_address() {
                        let start = base.saturating_add(single.offset);
                        out.add_read_range(start..start.saturating_add(single.bytes()));
                    } else {
                        out.read_unknown = true;
                    }
                } else {
                    let _ = batch;
                    out.read_unknown = true;
                }
            }
            dispatch.visit_uses(|range, write| {
                if write {
                    out.add_write_range(range);
                } else {
                    out.add_read_range(range);
                }
            });
            for &at in dispatch.static_sync_handles() {
                record_slot(owner, at, effects, out);
            }
            for at in dispatch.dynamic_sync_handles().iter() {
                record_slot(owner, at, effects, out);
            }
        }
        Command::NativeDraw(draw) => {
            collect_native_draw(owner, draw, out);
        }
        // Built-in pipelines, GPU stores, memory copies, queries, own-memory:
        // always stay completely conservative.
        Command::Dispatch(_)
        | Command::Draw(_)
        | Command::DeferredDraw(_)
        | Command::ResolveQueries(_)
        | Command::Write { .. }
        | Command::CopyMemory { .. }
        | Command::Own(_) => {
            out.mark_unknown();
        }
    }
}

/// Decides whether a `Command::PipelineSync` at `next_index` (the first command
/// AFTER the sync) can be soundly elided.
pub(super) fn decide(
    owner: &Device,
    prior: &AccessSet,
    commands: &[&Command],
    next_index: usize,
    skip: &BTreeSet<usize>,
) -> Decision {
    // 1. Trailing check: any remaining non-sync, non-skipped command?
    let mut has_remaining_work = false;
    let mut upcoming = AccessSet::default();
    for (idx, &cmd) in commands.iter().enumerate().skip(next_index) {
        if skip.contains(&idx) {
            continue;
        }
        match cmd {
            Command::PipelineSync(_) | Command::WaitValue { .. } => {
                // Stop lookahead at the next explicit barrier. Still check if
                // ANY non-sync command exists after it so we don't misclassify
                // as trailing unless the tail is completely empty of work.
                if !has_remaining_work {
                    has_remaining_work = commands
                        .iter()
                        .enumerate()
                        .skip(idx + 1)
                        .any(|(j, &c)| !skip.contains(&j) && !matches!(c, Command::PipelineSync(_)));
                }
                break;
            }
            _ => {
                has_remaining_work = true;
                collect_command(owner, cmd, &mut upcoming);
                if upcoming.write_unknown && upcoming.read_unknown {
                    break;
                }
            }
        }
    }

    if !has_remaining_work {
        STATS.elided_trailing.fetch_add(1, Ordering::Relaxed);
        return Decision::ElideTrailing;
    }

    // 2. Clean since last full barrier (no prior writes at all, and no prior reads
    //    that conflict with upcoming writes).
    if prior.is_write_clean() {
        match prior.conflicts_with(&upcoming) {
            Conflict::None => {
                STATS.elided_clean.fetch_add(1, Ordering::Relaxed);
                return Decision::ElideClean;
            }
            Conflict::Resource => {
                STATS.kept_conflict.fetch_add(1, Ordering::Relaxed);
                return Decision::KeepConflict;
            }
            Conflict::Unknown => {
                STATS.kept_unknown.fetch_add(1, Ordering::Relaxed);
                return Decision::KeepUnknown;
            }
        }
    }

    // 3. Strictly disjoint prior vs upcoming resources (no RAW, WAW, or WAR).
    match prior.conflicts_with(&upcoming) {
        Conflict::None => {
            STATS.elided_disjoint.fetch_add(1, Ordering::Relaxed);
            Decision::ElideDisjoint
        }
        Conflict::Resource => {
            STATS.kept_conflict.fetch_add(1, Ordering::Relaxed);
            Decision::KeepConflict
        }
        Conflict::Unknown => {
            STATS.kept_unknown.fetch_add(1, Ordering::Relaxed);
            Decision::KeepUnknown
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    fn img(id: u64) -> vk::Image {
        vk::Image::from_raw(id)
    }

    #[test]
    fn disjoint_images_and_ranges_have_no_conflict() {
        let mut prior = AccessSet::default();
        prior.add_write_image(img(1));
        prior.add_read_image(img(2));
        prior.add_write_range(0x1000..0x2000);
        prior.add_read_range(0x3000..0x4000);

        let mut next = AccessSet::default();
        next.add_read_image(img(3));
        next.add_write_image(img(4));
        next.add_read_range(0x2000..0x3000);
        next.add_write_range(0x4000..0x5000);

        assert_eq!(prior.conflicts_with(&next), Conflict::None);
    }

    #[test]
    fn raw_waw_and_war_all_detected_on_images_and_ranges() {
        // Image RAW
        let mut a = AccessSet::default();
        a.add_write_image(img(10));
        let mut b = AccessSet::default();
        b.add_read_image(img(10));
        assert_eq!(a.conflicts_with(&b), Conflict::Resource);

        // Image WAW
        let mut b2 = AccessSet::default();
        b2.add_write_image(img(10));
        assert_eq!(a.conflicts_with(&b2), Conflict::Resource);

        // Image WAR
        let mut r = AccessSet::default();
        r.add_read_image(img(10));
        assert_eq!(r.conflicts_with(&b2), Conflict::Resource);

        // Range RAW (partial overlap)
        let mut ra = AccessSet::default();
        ra.add_write_range(0x1000..0x2000);
        let mut rb = AccessSet::default();
        rb.add_read_range(0x1ff0..0x2100);
        assert_eq!(ra.conflicts_with(&rb), Conflict::Resource);

        // Range WAR (partial overlap)
        let mut rr = AccessSet::default();
        rr.add_read_range(0x1000..0x2000);
        let mut rw = AccessSet::default();
        rw.add_write_range(0x0f00..0x1001);
        assert_eq!(rr.conflicts_with(&rw), Conflict::Resource);
    }

    #[test]
    fn unknown_access_blocks_elision_conservatively() {
        let mut a = AccessSet::default();
        a.write_unknown = true;
        let mut b = AccessSet::default();
        b.add_read_image(img(1));
        assert_eq!(a.conflicts_with(&b), Conflict::Unknown);

        // Prior read_unknown + upcoming write -> WAR unknown!
        let mut ru = AccessSet::default();
        ru.read_unknown = true;
        let mut w = AccessSet::default();
        w.add_write_range(0x1000..0x1100);
        assert_eq!(ru.conflicts_with(&w), Conflict::Unknown);

        // Prior read_unknown + upcoming read-only -> safe (no writes anywhere)!
        let mut ro = AccessSet::default();
        ro.add_read_image(img(5));
        assert_eq!(ru.conflicts_with(&ro), Conflict::None);
    }
}
