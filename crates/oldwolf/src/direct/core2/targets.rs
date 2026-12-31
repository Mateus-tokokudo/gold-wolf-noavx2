//! What the images that draws and shaders write to hold of the card's memory:
//! a few lines about once a minute.
//!
//! The title places many of them over each other in its own memory, one after
//! the other within a frame. Here each has memory of its own, from its first
//! use on for as long as the title keeps the resource. The lines say how much
//! that costs, and how much of it no command has named for a while.

use std::{collections::BTreeMap, sync::atomic::Ordering};

use super::super::{ATTACHMENTS_WOKEN, Device, GONE, LOOK, ResourceDesc, TARGETS_BACK_AGAIN, TARGETS_GIVEN_BACK, WOKEN};

/// Reports before the first lines, and between two.
const FIRST: u64 = 15;
const EVERY: u64 = 30;
/// Reports without a command that names an image: 10 s and a minute.
const AGO: [u64; 2] = [5, 30];
const KINDS: usize = 24;
/// Frames without a shader that sampled a texture.
const UNSEEN: [u64; 4] = [60, 300, 1200, 3600];

/// Reports without a command that names it or a shader that samples it, after
/// which a target rests (`TARGETS_REST`): half a minute.
const RESTS_AFTER: u64 = 15;
/// The same for one the title has let go of, and for all while it makes its
/// targets again.
const RESTS_SOON: u64 = 2;

/// Lets the targets rest that nobody uses. A command that names one, or a
/// shader that samples it, takes it back ([`super::super::GuestImageState`]).
fn rest(owner: &Device, look: u64) -> [u64; 2] {
    let on = crate::live::on(crate::live::Id::TargetsRest);
    let states: Vec<_> = {
        let images = owner.address_images.lock().unwrap_or_else(|e| e.into_inner());
        images.values().filter_map(std::sync::Weak::upgrade).collect()
    };
    let mut now = [0; 2];
    let remaking = crate::title_look::remaking();
    for state in &states {
        let image = state.image.lock().unwrap_or_else(|e| e.into_inner());
        let Some(image) = image.as_ref() else { continue };
        let last = state.named.load(Ordering::Relaxed).max(state.sampled.load(Ordering::Relaxed));
        let after = if remaking || state.gone.load(Ordering::Relaxed) { RESTS_SOON } else { RESTS_AFTER };
        image.set_resting(on && look.saturating_sub(last) >= after);
        if image.rests() {
            now = [now[0] + 1, now[1] + image.memory_bytes()];
        }
    }
    now
}

struct Held {
    desc: ResourceDesc,
    /// Of the image on the card, and of the resource in the title's memory.
    bytes: u64,
    from: u64,
    end: u64,
    local: bool,
    ago: u64,
}

#[derive(Default, Clone, Copy)]
struct Sum {
    images: u64,
    bytes: u64,
}

impl Sum {
    fn of<'a>(held: impl Iterator<Item = &'a Held>) -> Self {
        held.fold(Self::default(), |sum, held| Self { images: sum.images + 1, bytes: sum.bytes + held.bytes })
    }
}

/// Bytes that at least one of the ranges covers.
fn covered(ranges: &mut [(u64, u64)]) -> u64 {
    ranges.sort_unstable();
    let mut to = 0;
    let mut bytes = 0;
    for &mut (from, end) in ranges {
        let from = from.max(to);
        if end > from {
            bytes += end - from;
            to = end;
        }
    }
    bytes
}

pub(super) fn report(owner: &Device, frame: u64) {
    let look = LOOK.fetch_add(1, Ordering::Relaxed) + 1;
    if let Some(resting) = &owner.gpu.resting {
        let [images, bytes] = rest(owner, look);
        let heap = owner.gpu.primary_vram().map_or(0, |(heap, _)| heap);
        let (used, budget) = owner.gpu.driver_usage_and_budget(heap).unwrap_or_default();
        eprintln!(
            "oldwolf core2 targets rest | frame={frame} on={} wake_att={} images={images} mib={} counted_mib={} woken={} att_woken={} gone={} given_back={} back_again={} | card without them used_mib={} budget_mib={}",
            u8::from(crate::live::on(crate::live::Id::TargetsRest)),
            u8::from(crate::live::on(crate::live::Id::TargetsWakeAttachments)),
            bytes >> 20,
            resting.idle.load(Ordering::Relaxed) >> 20,
            WOKEN.load(Ordering::Relaxed),
            ATTACHMENTS_WOKEN.load(Ordering::Relaxed),
            GONE.load(Ordering::Relaxed),
            TARGETS_GIVEN_BACK.load(Ordering::Relaxed),
            TARGETS_BACK_AGAIN.load(Ordering::Relaxed),
            used >> 20,
            budget >> 20,
        );
    }
    if crate::live::on(crate::live::Id::SyncElideDisjoint) {
        let [trailing, clean, disjoint, conflict, unknown] = super::sync_track::stats_snapshot();
        eprintln!(
            "oldwolf core2 sync disjoint | frame={frame} elided_trailing={trailing} elided_clean={clean} elided_disjoint={disjoint} kept_conflict={conflict} kept_unknown={unknown}"
        );
    }
    if look < FIRST || (look - FIRST) % EVERY != 0 {
        return;
    }
    let states: Vec<_> = {
        let images = owner.address_images.lock().unwrap_or_else(|e| e.into_inner());
        images.iter().filter_map(|(key, state)| Some((*key, state.upgrade()?))).collect()
    };
    let ledger = crate::live::on(crate::live::Id::VramLedger);
    let mut planes = 0;
    let held: Vec<Held> = states
        .iter()
        .filter_map(|&((from, desc), ref state)| {
            let image = state.image.lock().unwrap_or_else(|e| e.into_inner());
            let image = image.as_ref()?;
            if ledger {
                planes += image.local_plane_bytes();
            }
            Some(Held {
                desc,
                bytes: image.memory_bytes(),
                from,
                end: from + state.lease.bytes(),
                local: image.is_device_local(),
                // Another device's report may have counted on meanwhile.
                ago: look.saturating_sub(state.named.load(Ordering::Relaxed)),
            })
        })
        .collect();
    drop(states);
    textures(owner, frame);

    let mib = |bytes: u64| bytes >> 20;
    let all = Sum::of(held.iter());
    if ledger {
        let local = Sum::of(held.iter().filter(|held| held.local)).bytes;
        let other = crate::image::budget_image_bytes(true).0.saturating_sub(local + planes);
        eprintln!("oldwolf target MiB | frame={frame} address={} planes={} other={}", mib(local), mib(planes), mib(other));
    }
    let left: [Sum; 2] = AGO.map(|ago| Sum::of(held.iter().filter(|held| held.ago >= ago)));
    // The title has used their memory for something else since: whatever they
    // held is gone there, so nothing can want it back.
    let under = Sum::of(held.iter().filter(|old| {
        old.ago >= AGO[0]
            && held.iter().any(|new| new.ago < old.ago && new.from < old.end && old.from < new.end)
    }));
    let mut ranges: Vec<_> = held.iter().map(|held| (held.from, held.end)).collect();
    let titles: u64 = ranges.iter().map(|(from, end)| end - from).sum();
    let mut lately: Vec<_> =
        held.iter().filter(|held| held.ago < AGO[0]).map(|held| (held.from, held.end)).collect();
    eprintln!(
        "oldwolf core2 targets held | frame={frame} images={} mib={} (in_system_memory={}) all_targets_mib={} | in the title's memory mib={} without_overlap={} named_lately={} | not named by a command for 10 s images={} mib={} (under a newer one images={} mib={}) for 60 s images={} mib={}",
        all.images, mib(all.bytes), mib(Sum::of(held.iter().filter(|held| !held.local)).bytes),
        mib(crate::image::budget_image_bytes(true).0),
        mib(titles), mib(covered(&mut ranges)), mib(covered(&mut lately)),
        left[0].images, mib(left[0].bytes), under.images, mib(under.bytes), left[1].images, mib(left[1].bytes),
    );

    let mut kinds: BTreeMap<ResourceDesc, Vec<&Held>> = BTreeMap::new();
    for one in &held {
        kinds.entry(one.desc).or_default().push(one);
    }
    let mut kinds: Vec<_> =
        kinds.into_iter().map(|(desc, held)| (Sum::of(held.iter().copied()), desc, held)).collect();
    kinds.sort_unstable_by_key(|(sum, ..)| std::cmp::Reverse(sum.bytes));
    for (sum, desc, held) in kinds.iter().take(KINDS) {
        let left = Sum::of(held.iter().copied().filter(|held| held.ago >= AGO[1]));
        eprintln!(
            "oldwolf core2 targets kind | frame={frame} {}x{}x{} dimension={} levels={} format={} samples={} flags={:#x} | images={} mib={} title_mib={} | not named for 60 s images={} mib={}",
            desc.width, desc.height, desc.depth_or_array_size, desc.dimension, desc.mip_levels, desc.format,
            desc.sample_count, desc.flags, sum.images, mib(sum.bytes),
            mib(held.iter().map(|held| held.end - held.from).sum()), left.images, mib(left.bytes),
        );
    }
}

/// The textures on the card, by how long no shader has sampled them: what the
/// geometry in system memory could have the room of.
fn textures(owner: &Device, frame: u64) {
    let mut all = Sum::default();
    let mut unseen = [Sum::default(); UNSEEN.len()];
    {
        let views = owner.views.lock().unwrap_or_else(|e| e.into_inner());
        for (texture, _) in views.resident_placed.values() {
            let Some(image) = texture.resident_image().filter(|image| image.is_device_local()) else { continue };
            let bytes = image.memory_bytes();
            let ago = frame.saturating_sub(texture.last_used());
            let older = unseen.iter_mut().zip(UNSEEN).filter(|(_, frames)| ago >= *frames).map(|(sum, _)| sum);
            for sum in std::iter::once(&mut all).chain(older) {
                sum.images += 1;
                sum.bytes += bytes;
            }
        }
    }
    let unseen = unseen.iter().zip(UNSEEN).map(|(sum, frames)| {
        format!("for {frames} frames images={} mib={}", sum.images, sum.bytes >> 20)
    });
    eprintln!(
        "oldwolf core2 textures held | frame={frame} on_card images={} mib={} | not sampled {}",
        all.images, all.bytes >> 20, unseen.collect::<Vec<_>>().join(" "),
    );
}

#[cfg(test)]
mod tests {
    #[test]
    fn ranges_over_each_other_count_once() {
        assert_eq!(super::covered(&mut []), 0);
        assert_eq!(super::covered(&mut [(10, 20), (0, 5), (15, 30), (16, 18), (30, 31)]), 26);
    }
}