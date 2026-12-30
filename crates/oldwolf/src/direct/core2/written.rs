//! New pictures in the memory of textures that have an image
//! (`TEXTURE_WRITTEN`).
//!
//! The title gives one piece of memory to one texture after another, and those
//! that look alike are one [`Texture`] here, whose image has the picture of the
//! first. What is found when the title writes the descriptor is copied in front
//! of the next segment (`TEXTURE_FRESH`). But the title writes many descriptors
//! before the picture is loaded: nothing is old then, and the use bit of a
//! shader that sampled the wrong picture was the next to say so, two or three
//! frames later. The host says when it has loaded something, so that is where to
//! ask.

use std::{
    collections::HashSet,
    sync::{
        Arc, Weak,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use crate::guest::core_textures;

use super::{
    again::Why,
    refresh::Renew,
    super::{Device, placed::Texture, tails::{self, Tails}},
    Shared,
};

/// Since the start: textures heard of, of those not through yet, without an
/// image, with the new bytes already, in use and copied in front of the next
/// segment, not in use and shown by their small mips, not in use and copied.
/// Then copies that were not ready in time, and textures a shader sampled with
/// the old picture in a frame that began after the load. Then, with
/// `UNUSED_WAIT`, those not in use that were left alone because they look the
/// same, those that show the same small mips as before until they are used, and
/// those without any that gave their image back.
pub(super) static WORK: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];

pub(super) fn count(what: usize) {
    WORK[what].fetch_add(1, Ordering::Relaxed);
}

pub(super) fn on() -> bool {
    crate::live::on(crate::live::Id::TextureWritten)
}

/// Whatever the title could know of when it recorded a segment is in the images
/// before that segment runs: the submit thread asks in front of each
/// (`TEXTURE_AT_SEGMENT`). Without it a thread asks every 10 ms, and what was
/// loaded and drawn in between showed the picture of before.
pub(super) fn at_segment() -> bool {
    on() && crate::live::on(crate::live::Id::TextureAtSegment)
}

/// Since the start: segments that found something, the textures they took, the
/// nanoseconds of the submit thread for it, and copies tried again.
pub(super) static AT_SEGMENT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub(super) fn before_segment(shared: &Shared, frame: u64) {
    // Also waits for the other thread, which may be in the middle of it.
    let mut heard = super::lock(&shared.heard);
    if heard.any(frame) {
        let started = Instant::now();
        let some = heard.go(shared.owner(), &shared.tails, &shared.renew, frame);
        AT_SEGMENT[0].fetch_add(1, Ordering::Relaxed);
        AT_SEGMENT[1].fetch_add(some as u64, Ordering::Relaxed);
        let gone = heard.gone();
        // That thread asks for this lock with its own in hand.
        drop(heard);
        shared.ahead.let_go(gone);
        AT_SEGMENT[2].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

/// Since the start: textures a shader sampled with an old picture, without
/// those the title writes every frame. Then how many of them we had never heard
/// was loaded, heard of in that frame or later, heard of before; were still
/// being loaded, had other memory mapped, and had not been in use for a second.
pub(super) static SORTED: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// As many frames after its copy a texture is written every frame, or nearly.
pub(super) const EVERY_FRAME: u64 = 3;

/// A shader sampled the old picture of `texture` in `frame`, and one before
/// that in `before`.
pub(super) fn sort_out(texture: &Texture, frame: u64, before: u64) {
    let (copied, loaded) = texture.ages(frame);
    if copied <= EVERY_FRAME {
        return;
    }
    let is = [
        true,
        loaded.is_none(),
        loaded == Some(0),
        loaded.is_some_and(|ago| ago != 0),
        texture.landing(),
        texture.mapped_anew(),
        frame.saturating_sub(before) > 30,
    ];
    for (count, is) in SORTED.iter().zip(is) {
        count.fetch_add(u64::from(is), Ordering::Relaxed);
    }
}

/// The submit thread looks so long for new small mips in a frame (`ORDER_LIGHT`):
/// of what is written many times until it is whole only the last is of use.
const LOOKS_A_FRAME: Duration = Duration::from_millis(1);

/// Between two tries of a copy that was not ready.
const TRY_AGAIN: Duration = Duration::from_millis(4);

/// Nothing is looked at twice for nothing (`HEARD_ONCE`).
fn once() -> bool {
    crate::live::on(crate::live::Id::HeardOnce)
}

/// Those the host is still loading into, and those whose copy comes later.
#[derive(Default)]
pub(super) struct Heard {
    landing: Vec<Weak<Texture>>,
    later: Vec<Weak<Texture>>,
    tried: Option<Instant>,
    /// With `ORDER_LIGHT`: a frame, and what looks for small mips took in it.
    looked: (u64, Duration),
    /// With `HEARD_ONCE`: those left for the next frame, and how many loads had
    /// ended when `landing` was looked at.
    next: Vec<Weak<Texture>>,
    ended: u64,
    /// Those that give their images back.
    gone: Vec<Weak<Texture>>,
}

impl Heard {
    pub(super) fn any(&self, frame: u64) -> bool {
        if once() {
            return core_textures::any_loaded()
                || !self.later.is_empty() && self.tried.is_none_or(|tried| tried.elapsed() >= TRY_AGAIN)
                || !self.landing.is_empty() && self.ended != core_textures::ended()
                || !self.next.is_empty() && !self.is_full(frame);
        }
        !self.next.is_empty() || !self.landing.is_empty() || !self.later.is_empty() || core_textures::any_loaded()
    }

    /// It has looked long enough for small mips in `frame`.
    fn is_full(&self, frame: u64) -> bool {
        self.looked.0 == frame && self.looked.1 >= LOOKS_A_FRAME
    }

    /// Textures nobody uses whose images are no longer theirs, for [`super::ahead`].
    pub(super) fn gone(&mut self) -> Vec<Weak<Texture>> {
        std::mem::take(&mut self.gone)
    }

    /// The copy of this one was not ready.
    pub(super) fn try_again(&mut self, texture: &Arc<Texture>) {
        self.later.push(Arc::downgrade(texture));
    }

    /// How many it had to look at.
    pub(super) fn go(&mut self, owner: &Device, tails: &Tails, renew: &Renew, frame: u64) -> usize {
        let new = core_textures::take_loaded();
        // The list is one for the process. The tests make one device after
        // another, and a texture some descriptor still keeps from one before
        // hears of writes to its address, which is another one's memory by
        // now: its image is no business of this queue.
        let new = new
            .iter()
            .filter_map(|loaded| loaded.upgrade()?.downcast::<Texture>().ok())
            .filter(|texture| std::ptr::eq(&*texture.resource.device, owner));
        let once = once();
        // Before it is asked who is loading: what ends in between is seen next time.
        let ended = core_textures::ended();
        let mut before = if once && self.ended == ended { Vec::new() } else { std::mem::take(&mut self.landing) };
        self.ended = ended;
        if !once || !self.is_full(frame) {
            before.append(&mut self.next);
        }
        let active = if once { core_textures::active() } else { Vec::new() };
        if !on() {
            self.later.clear();
            self.landing.clear();
            self.next.clear();
            return 0;
        }
        if !self.later.is_empty() && self.tried.is_none_or(|tried| tried.elapsed() >= TRY_AGAIN) {
            self.tried = Some(Instant::now());
            for texture in self.later.drain(..).filter_map(|texture| texture.upgrade()) {
                if texture.is_resident() && texture.has_old_bytes() {
                    renew.push_loaded(&texture, Why::Retried);
                    AT_SEGMENT[3].fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        let limited = at_segment();
        let light = limited && crate::live::on(crate::live::Id::OrderLight);
        let wait = crate::live::int(crate::live::Id::UnusedWait);
        let mut seen = HashSet::new();
        for texture in before.iter().filter_map(Weak::upgrade).chain(new) {
            if !seen.insert(Arc::as_ptr(&texture).addr()) {
                continue;
            }
            let landing = if once { texture.landing_in(&active) } else { texture.landing() };
            if landing {
                count(1);
                self.landing.push(Arc::downgrade(&texture));
                continue;
            }
            let small = light && !texture.is_resident();
            if small && self.is_full(frame) {
                let list = if once { &mut self.next } else { &mut self.landing };
                list.push(Arc::downgrade(&texture));
                continue;
            }
            let started = small.then(Instant::now);
            texture.note_loaded(frame);
            count(0);
            count(if !texture.is_resident() {
                tails.loaded(&texture, frame);
                2
            } else if !texture.has_old_bytes() {
                3
            } else if limited && !tails::drawn_by_title(&texture) && !texture.takes_a_piece(frame) {
                // Not of a picture the title draws: its last piece, a frame late,
                // hides the trees of before the camera moved.
                self.later.push(Arc::downgrade(&texture));
                1
            } else if !tails::another(&texture, frame) {
                renew.push_loaded(&texture, Why::Loaded);
                4
            } else if wait != 0 && texture.looks_the_same() {
                // Old for its watch: the first shader that samples it gets it copied.
                9
            } else if wait > 1 && texture.evictable() {
                // Its small mips are looked at there as well: reading them from
                // memory no cache has is most of what this loop takes.
                self.gone.push(Arc::downgrade(&texture));
                11
            } else if tails.turn(&texture) {
                5
            } else if wait != 0 && tails.turn_if(&texture, true) {
                10
            } else {
                renew.push_loaded(&texture, Why::Loaded);
                6
            });
            if let Some(started) = started {
                let before = if self.looked.0 == frame { self.looked.1 } else { Duration::ZERO };
                self.looked = (frame, before + started.elapsed());
            }
        }
        seen.len()
    }
}