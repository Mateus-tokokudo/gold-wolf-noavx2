//! Images made before the card asks for them (`CORE2_IMAGES_AHEAD`).
//!
//! A texture that a shader finds by an index of its own gets no image until
//! the card has sampled it once: the use bit comes back with a finished batch,
//! and until the image is there the shader reads a placeholder of zeros, which
//! is black, for two or three frames. The descriptor is there before that: a
//! recorder brings what the title wrote into the native set before it records
//! a segment, whether a command names it or not, and it hears of views in
//! heaps no shader sees, which the title copies from. From there on the image is
//! made on a thread of its own, and the submit thread fills it in front of one
//! of the next segments. (Going by the tables a draw indexes found next to
//! nothing in run core2-82, 57 of 33,894: only the first 256 slots of such a
//! table are looked at.)
//!
//! Nobody knows which of these a shader will sample. What has been made for
//! nothing so far is limited, and nothing is made when the card is full.

use std::{
    collections::VecDeque,
    sync::{
        Arc, Condvar, Mutex, Weak,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use super::{
    Shared, lock,
    super::{bindless, descriptors::View, placed, tails::{self, Tended}},
};

/// Bytes that may be made ahead and not be sampled yet; 0 is off.
pub(super) fn limit() -> u64 {
    (crate::live::int(crate::live::Id::Core2ImagesAhead).max(0) as u64) << 20
}

/// The newest textures go first, and room for them is made (`CORE2_AHEAD_NEWEST`).
fn newest() -> bool {
    crate::live::on(crate::live::Id::Core2AheadNewest)
}

/// So many are made ahead in a frame (`CORE2_AHEAD_A_FRAME`), 0 for no limit.
fn most_a_frame() -> u64 {
    crate::live::int(crate::live::Id::Core2AheadAFrame).max(0) as u64
}

/// Bytes of textures with nothing to show in their place that are made in a frame
/// before all others (`BARE_FIRST`).
const BARE_A_FRAME: u64 = 8 << 20;

/// Smaller tail batch when `AHEAD_FIRST` alternates tails with ahead full-res textures.
const TAILS_AT_ONCE_FAST: usize = 8;

/// Decides whether `images_thread` should attend a batch of blurry tails now.
/// When `ahead_first` is enabled, already-sampled (`asked`/`ramps`) textures
/// always go first, and tails alternate fairly with `met` ahead textures.
fn should_run_tails(
    ahead_first: bool,
    tails_had_a_turn: bool,
    has_asked: bool,
    has_ramps: bool,
    has_met_room: bool,
) -> bool {
    if ahead_first {
        if has_ramps || has_asked {
            return false;
        }
        !tails_had_a_turn || !has_met_room
    } else {
        !tails_had_a_turn || !has_asked
    }
}

/// How many of them were made in a frame.
#[derive(Default)]
struct Turn {
    frame: u64,
    made: u64,
}

impl Turn {
    /// Whether one more may be made in `frame`.
    fn has_room(&self, frame: u64, most: u64) -> bool {
        most == 0 || self.frame != frame || self.made < most
    }

    fn count(&mut self, frame: u64, n: u64) {
        if self.frame != frame {
            *self = Self { frame, made: 0 };
        }
        self.made += n;
    }
}

/// Textures waiting to be made ahead. Beyond that they are left to their use
/// bits.
const MET_AT_MOST: usize = 4096;
/// Tails made in one go, before one the card has asked for has its turn.
const TAILS_AT_ONCE: usize = 16;
/// Frames after which a texture made for nothing no longer counts. It stays,
/// and goes with the other cold ones when the card is full.
const FORGET_FRAMES: u64 = 600;

/// Since the start: images made because a shader had sampled the texture and
/// the nanoseconds that took, the same for those made ahead, and how many of
/// the latter there was no room for.
pub(super) static WORK: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Of the images made ahead, those a shader has sampled since.
pub(super) static USED: AtomicU64 = AtomicU64::new(0);

/// Textures sampled without an image, by the reason: see
/// [`placed::Ahead::missed`], and at 3 those that are never made ahead.
pub(super) static MISSED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Textures are thrown out here and not by the submit thread
/// (`CORE2_EVICT_ASIDE`).
pub(super) fn throws_out() -> bool {
    crate::live::on(crate::live::Id::EvictAside)
}

/// Since the start: nanoseconds spent on throwing textures out by the submit
/// thread in front of work and at presents (with the rest of the bookkeeping
/// there), and by this one.
pub(super) static OUT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
pub(super) const OUT_ORDER: usize = 0;
pub(super) const OUT_PRESENT: usize = 1;
const OUT_HERE: usize = 2;

pub(super) fn count_out(who: usize, since: Option<Instant>) {
    if let Some(since) = since {
        OUT[who].fetch_add(since.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

/// Whether `view` is a texture without an image that nobody has met before.
pub(super) fn wants(view: &View) -> bool {
    !view.is_resident()
        && !view.writable
        && view.placed.as_ref().is_some_and(|texture| texture.standalone_sampled() && texture.ahead.meet())
}

#[derive(Default)]
struct Waiting {
    /// Views that get a tail, see [`super::super::tails`].
    tails: VecDeque<Arc<View>>,
    asked: VecDeque<Arc<View>>,
    /// Not kept alive: many of them are never wanted.
    met: VecDeque<Weak<View>>,
    /// Those of them that have only one row, with `RAMPS_FIRST`.
    ramps: VecDeque<Weak<View>>,
    /// Those that are pictures without a small level, with `BARE_FIRST`.
    bare: VecDeque<Weak<View>>,
    /// Frames begun since the last look at the room on the card.
    begun: Vec<u64>,
    /// Textures whose images go (`UNUSED_WAIT`).
    gone: Vec<Weak<placed::Texture>>,
}

#[derive(Default)]
pub(super) struct Ahead {
    waiting: Mutex<Waiting>,
    news: Condvar,
}

impl Ahead {
    /// Shaders sampled these, and read zeros.
    pub(super) fn ask(&self, views: Vec<Arc<View>>) {
        if !views.is_empty() {
            lock(&self.waiting).asked.extend(views);
            self.news.notify_one();
        }
    }

    /// These get something to show until their image is there.
    pub(super) fn give_tails(&self, views: &mut Vec<Arc<View>>) {
        if !views.is_empty() {
            lock(&self.waiting).tails.extend(views.drain(..));
            self.news.notify_one();
        }
    }

    /// A recorder has given tails, and somebody has to look after them.
    pub(super) fn look_after(&self) {
        self.news.notify_one();
    }

    /// The title has just written descriptors of these.
    pub(super) fn meet(&self, views: &mut Vec<Arc<View>>) {
        if views.is_empty() {
            return;
        }
        {
            let mut waiting = lock(&self.waiting);
            if crate::live::on(crate::live::Id::RampsFirst) {
                views.retain(|view| {
                    let ramp = view.placed.as_ref().is_some_and(|texture| texture.is_ramp());
                    if ramp {
                        waiting.ramps.push_back(Arc::downgrade(view));
                        tails::RAMPS[0].fetch_add(1, Ordering::Relaxed);
                    }
                    !ramp
                });
            }
            if crate::live::on(crate::live::Id::BareFirst) {
                views.retain(|view| {
                    let bare = view.placed.as_ref().is_some_and(|texture| texture.is_bare());
                    if bare {
                        line_up(&mut waiting.bare, std::iter::once(Arc::downgrade(view)), true);
                        tails::BARE[0].fetch_add(1, Ordering::Relaxed);
                    }
                    !bare
                });
            }
            line_up(&mut waiting.met, views.iter().map(Arc::downgrade), newest());
        }
        views.clear();
        self.news.notify_one();
    }

    /// `frame` has begun: textures may have to go.
    pub(super) fn throw_out(&self, frame: u64) {
        lock(&self.waiting).begun.push(frame);
        self.news.notify_one();
    }

    /// The memory of these has another picture, and nobody samples them.
    pub(super) fn let_go(&self, textures: Vec<Weak<placed::Texture>>) {
        if !textures.is_empty() {
            lock(&self.waiting).gone.extend(textures);
            self.news.notify_one();
        }
    }

    pub(super) fn waiting(&self) -> usize {
        lock(&self.waiting).met.len()
    }

    pub(super) fn wake(&self) {
        // Under the lock, or a thread about to wait would miss it.
        let _waiting = lock(&self.waiting);
        self.news.notify_all();
    }
}

/// Puts `new` at the end of the line. When it gets too long the oldest leave
/// it, or without `newest` the new ones stay away.
fn line_up<T>(line: &mut VecDeque<T>, new: impl Iterator<Item = T>, newest: bool) {
    if newest {
        line.extend(new);
        let over = line.len().saturating_sub(MET_AT_MOST);
        line.drain(..over);
    } else {
        let room = MET_AT_MOST.saturating_sub(line.len());
        line.extend(new.take(room));
    }
}

/// Whose turn it is.
fn next<T>(line: &mut VecDeque<T>, newest: bool) -> Option<T> {
    if newest { line.pop_back() } else { line.pop_front() }
}

/// One made ahead. The texture can outlive the descriptor it was met by.
struct One {
    texture: Weak<placed::Texture>,
    view: Weak<View>,
    frame: u64,
}

/// Those made ahead, in the order they were made.
#[derive(Default)]
struct Made {
    list: VecDeque<One>,
    /// This many at the front no longer count as held.
    forgotten: usize,
}

impl Made {
    /// Lets go of the count of textures nobody sampled for long.
    fn age(&mut self, frame: u64) {
        while self.list.front().is_some_and(|one| one.frame + FORGET_FRAMES <= frame) {
            if self.forgotten == 0 {
                self.forget_one();
            }
            self.list.pop_front();
            self.forgotten -= 1;
        }
    }

    /// Lets go of the count of the oldest one that has it. False: none has.
    fn forget_one(&mut self) -> bool {
        let Some(one) = self.list.get(self.forgotten) else { return false };
        if let Some(texture) = one.texture.upgrade() {
            texture.ahead.forget(texture.source_bytes());
        }
        self.forgotten += 1;
        true
    }

    /// Goes through those no shader has sampled yet, and drops the others.
    /// With `AHEAD_DROPS_FAILED` also those whose memory the title took away:
    /// they would be tried again every frame, and hold the room of others.
    fn unused(&mut self, mut each: impl FnMut(Arc<View>)) {
        let (mut at, mut kept, forgotten) = (0, 0, self.forgotten);
        let drops_failed = crate::live::on(crate::live::Id::AheadDropsFailed);
        self.list.retain(|one| {
            at += 1;
            let Some(texture) = one.texture.upgrade().filter(|texture| texture.ahead.unused()) else { return false };
            if drops_failed && texture.copy_failed() {
                texture.ahead.forget(texture.source_bytes());
                return false;
            }
            kept += usize::from(at <= forgotten);
            if let Some(view) = one.view.upgrade() {
                each(view);
            }
            true
        });
        self.forgotten = kept;
    }
}

/// Textures made ahead whose bytes the title replaced since get the new ones
/// before a shader samples them.
fn renew(shared: &Shared, made: &mut Made, frame: u64) {
    let mut old = Vec::new();
    let first = tails::first(frame) || crate::live::int(crate::live::Id::CopyUnused) != 0;
    let rest = crate::live::int(crate::live::Id::AheadRest).max(0) as u64;
    made.unused(|view| {
        // Loading writes it piece by piece, and nobody looks at it yet.
        if rest != 0 && view.placed.as_ref().is_some_and(|texture| texture.copied_after(frame.saturating_sub(rest))) {
            return;
        }
        // Its tail gets them, and is shown (`TailsFirst`).
        if first && view.has_tail() && tails::for_old() {
            return;
        }
        if view.has_old_bytes() && view.placed.as_ref().is_some_and(|texture| texture.try_mark_queued()) {
            old.push(view);
        }
    });
    if !old.is_empty() {
        super::refresh::count_old(1, old.len());
        lock(&shared.lazy).extend(old);
    }
}

/// So often it looks whether memory came for tails that wait for it: several
/// times in a frame, as the next segment may use them.
const SEEK: Duration = Duration::from_millis(10);

pub(super) fn run(shared: &Arc<Shared>) {
    let ahead = &shared.ahead;
    let mut made = Made::default();
    let (mut this_frame, mut bare_this_frame) = (Turn::default(), Turn::default());
    let mut renewed = 0;
    let (mut tended, mut looked, mut sought) = (Tended::default(), 0, Instant::now());
    let mut tails_had_a_turn = false;
    let mut standing = super::Standing::default();
    loop {
        standing.follow(false);
        let (view, asked) = {
            let mut waiting = lock(&ahead.waiting);
            loop {
                if shared.stopping() {
                    *waiting = Waiting::default();
                    drop(waiting);
                    drop(shared.tails.take());
                    return;
                }
                if !waiting.begun.is_empty() {
                    let begun = std::mem::take(&mut waiting.begun);
                    drop(waiting);
                    let started = Instant::now();
                    let owner = shared.owner();
                    if !owner.removed.load(Ordering::Acquire) {
                        let _gate = owner.descriptor_mutation();
                        for frame in begun {
                            bindless::evict_cold(owner, frame, 0, false);
                        }
                    }
                    count_out(OUT_HERE, Some(started));
                    waiting = lock(&ahead.waiting);
                    continue;
                }
                if !waiting.gone.is_empty() {
                    let gone = std::mem::take(&mut waiting.gone);
                    drop(waiting);
                    let started = Instant::now();
                    let owner = shared.owner();
                    if !owner.removed.load(Ordering::Acquire) {
                        let _gate = owner.descriptor_mutation();
                        let frame = shared.frame.load(Ordering::Acquire);
                        bindless::let_go(owner, &gone, frame);
                        for texture in gone.iter().filter_map(Weak::upgrade).filter(|texture| !texture.is_resident()) {
                            shared.tails.loaded(&texture, frame);
                        }
                    }
                    count_out(OUT_HERE, Some(started));
                    waiting = lock(&ahead.waiting);
                    continue;
                }
                let ahead_first = crate::live::on(crate::live::Id::AheadFirst);
                let frame_now = shared.frame.load(Ordering::Acquire);
                let met_has_room = limit() != 0 && !waiting.met.is_empty() && this_frame.has_room(frame_now, most_a_frame());
                let turn = should_run_tails(
                    ahead_first,
                    std::mem::take(&mut tails_had_a_turn),
                    !waiting.asked.is_empty(),
                    !waiting.ramps.is_empty(),
                    met_has_room,
                );
                if turn && !waiting.tails.is_empty() {
                    let batch = if ahead_first && met_has_room { TAILS_AT_ONCE_FAST } else { TAILS_AT_ONCE };
                    let some = waiting.tails.len().min(batch);
                    let views: Vec<_> = waiting.tails.drain(..some).collect();
                    drop(waiting);
                    for view in &views {
                        shared.tails.attend(view);
                    }
                    tails_had_a_turn = true;
                    waiting = lock(&ahead.waiting);
                    continue;
                }
                if sought.elapsed() >= SEEK && (tended.waits(&shared.tails) || lock(&shared.heard).any(shared.frame.load(Ordering::Acquire))) {
                    drop(waiting);
                    let gone = {
                        let mut heard = lock(&shared.heard);
                        heard.go(shared.owner(), &shared.tails, &shared.renew, shared.frame.load(Ordering::Acquire));
                        heard.gone()
                    };
                    ahead.let_go(gone);
                    tended.found(&shared.tails);
                    sought = Instant::now();
                    waiting = lock(&ahead.waiting);
                    continue;
                }
                // A few kilobytes each, and nothing to show in their place: no limit
                // holds for them.
                if let Some(view) = waiting.ramps.pop_front() {
                    match view.upgrade() {
                        Some(view) => {
                            tails::RAMPS[1].fetch_add(1, Ordering::Relaxed);
                            break (view, false);
                        }
                        None => continue,
                    }
                }
                if let Some(view) = waiting.asked.pop_front() {
                    break (view, true);
                }
                let limit = limit();
                if limit == 0 {
                    waiting.met.clear();
                }
                let frame = shared.frame.load(Ordering::Acquire);
                if bare_this_frame.has_room(frame, BARE_A_FRAME)
                    && let Some(view) = waiting.bare.pop_front()
                {
                    let Some(view) = view.upgrade() else { continue };
                    tails::BARE[1].fetch_add(1, Ordering::Relaxed);
                    bare_this_frame.count(frame, view.placed.as_ref().map_or(0, |texture| texture.source_bytes()));
                    break (view, false);
                }
                if frame != looked && tended.any(&shared.tails) {
                    looked = frame;
                    drop(waiting);
                    tended.look(&shared.tails, frame);
                    waiting = lock(&ahead.waiting);
                    continue;
                }
                let fresh = crate::live::on(crate::live::Id::TextureFresh);
                if fresh && frame != renewed {
                    renewed = frame;
                    drop(waiting);
                    renew(shared, &mut made, frame);
                    waiting = lock(&ahead.waiting);
                    continue;
                }
                let written = super::written::on();
                let nap = if written { SEEK } else { Duration::from_millis(20) };
                if waiting.met.is_empty() {
                    let tended = tended.any(&shared.tails) || tended.waits(&shared.tails);
                    waiting = if written || fresh && !made.list.is_empty() || tended {
                        ahead.news.wait_timeout(waiting, nap).unwrap_or_else(|e| e.into_inner()).0
                    } else {
                        ahead.news.wait(waiting).unwrap_or_else(|e| e.into_inner())
                    };
                    continue;
                }
                made.age(frame);
                if !this_frame.has_room(frame, most_a_frame()) {
                    waiting = ahead.news.wait_timeout(waiting, nap).unwrap_or_else(|e| e.into_inner()).0;
                    continue;
                }
                let newest = newest();
                while newest && placed::Ahead::held() >= limit && made.forget_one() {}
                if placed::Ahead::held() < limit {
                    match next(&mut waiting.met, newest).and_then(|view| view.upgrade()) {
                        Some(view) => {
                            this_frame.count(frame, 1);
                            break (view, false);
                        }
                        None => continue,
                    }
                }
                waiting = ahead.news.wait_timeout(waiting, nap).unwrap_or_else(|e| e.into_inner()).0;
            }
        };
        make(shared, view, asked, &mut made);
    }
}

fn make(shared: &Shared, view: Arc<View>, asked: bool, made: &mut Made) {
    let owner = shared.owner();
    let Some(texture) = &view.placed else { return };
    if owner.removed.load(Ordering::Acquire) || !asked && view.is_resident() {
        return;
    }
    if placed::heal() && texture.waits_for_memory(shared.frame.load(Ordering::Acquire)) {
        placed::HEALED[2].fetch_add(1, Ordering::Relaxed);
        if asked {
            // Out of its line, or nobody can ask once more.
            if texture.is_seen() { texture.clear_seen() } else { texture.clear_queued() }
        }
        return;
    }
    let bytes = texture.source_bytes();
    let claimed = crate::guest::core_memory::hot::claimed();
    let ramp = texture.is_ramp() && crate::live::on(crate::live::Id::RampsFirst);
    let bare = texture.is_bare() && crate::live::on(crate::live::Id::BareFirst);
    if !asked && !ramp && crate::copy_backing::sampled_pressure(bytes.saturating_add(claimed)) {
        WORK[4].fetch_add(1, Ordering::Relaxed);
        return;
    }
    let frame = shared.frame.load(Ordering::Acquire);
    if !asked && texture.tail().is_some() && (tails::first(frame) || crate::live::int(crate::live::Id::CopyUnused) > 1) {
        // Its use bit asks for it.
        tails::count_left(0);
        return;
    }
    // Before it has an image, or it looks unused since the start.
    texture.touch(frame);
    if !texture.is_resident() {
        let started = Instant::now();
        bindless::evict_cold(owner, frame, bytes, false);
        count_out(OUT_HERE, Some(started));
        match texture.materialize() {
            Ok(_) => {
                texture.find_watch();
                let at = if asked { 0 } else { 2 };
                WORK[at].fetch_add(1, Ordering::Relaxed);
                WORK[at + 1].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            Err(error) => {
                bindless::note("image ahead failed", format_args!("{error:#}"));
                // The submit thread tries the ones that are missed once more,
                // and knows what to do about it.
                if !asked {
                    return;
                }
            }
        }
    }
    // By the line it was marked for, whatever the switch says by now.
    if asked && texture.is_seen() {
        lock(&shared.seen).push_back(view);
        return;
    }
    let mut lazy = lock(&shared.lazy);
    if asked {
        lazy.push_front(view);
    } else {
        texture.ahead.made(bytes);
        made.list.push_back(One { texture: Arc::downgrade(texture), view: Arc::downgrade(&view), frame });
        if ramp || bare {
            lazy.push_front(view);
        } else {
            lazy.push_back(view);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A texture is met once, held once, and let go of once, whoever comes
    /// first and however often.
    #[test]
    fn a_texture_made_ahead_is_counted_once() {
        let before = placed::Ahead::held();
        let one = placed::Ahead::default();
        one.made(100);
        assert_eq!(placed::Ahead::held(), before, "nobody met it");
        assert_eq!(one.missed(), 0);
        assert!(one.meet() && !one.meet());
        assert_eq!(one.missed(), 1, "met, and no image yet");
        one.made(100);
        one.made(100);
        assert_eq!(placed::Ahead::held(), before + 100);
        assert!(one.done(100) && !one.done(100));
        assert_eq!(placed::Ahead::held(), before);
        assert!(!one.meet(), "it goes by its use bit from now on");
        assert_eq!(one.missed(), 2);
        let two = placed::Ahead::default();
        assert!(two.meet() && !two.done(100));
        two.made(100);
        assert_eq!(placed::Ahead::held(), before, "sampled before it was made");

        // Room for a newer one: it no longer counts, and is still unused.
        let three = placed::Ahead::default();
        assert!(three.meet() && !three.unused());
        three.made(100);
        assert!(three.unused() && three.forget(100) && !three.forget(100));
        assert_eq!(placed::Ahead::held(), before);
        assert!(three.unused(), "the first to go when the card is full");
        assert!(three.done(100) && !three.done(100) && !three.unused(), "sampled after all");
        assert_eq!(placed::Ahead::held(), before);
    }

    /// The oldest of those that count makes room, and the count of those that
    /// do not any more follows the list.
    #[test]
    fn room_is_made_from_the_oldest_on() {
        let mut made = Made::default();
        for frame in [10, 20, 700] {
            made.list.push_back(One { texture: Weak::new(), view: Weak::new(), frame });
        }
        assert!(made.forget_one() && made.forgotten == 1);
        made.age(FORGET_FRAMES + 10);
        assert_eq!((made.list.len(), made.forgotten), (2, 0));
        made.age(FORGET_FRAMES + 20);
        assert_eq!((made.list.len(), made.forgotten), (1, 0));
        assert!(made.forget_one() && !made.forget_one());
        made.unused(|_| panic!("it is gone"));
        assert_eq!((made.list.len(), made.forgotten), (0, 0));
    }

    #[test]
    fn a_frame_has_a_limit() {
        let mut turn = Turn::default();
        assert!(turn.has_room(0, 2));
        turn.count(7, 1);
        assert!(turn.has_room(7, 2) && !turn.has_room(7, 1));
        turn.count(7, 1);
        assert!(!turn.has_room(7, 2) && turn.has_room(8, 2) && turn.has_room(7, 0));
        turn.count(8, 1);
        assert!(turn.has_room(8, 2));
    }

    /// The newest go first, and the oldest are dropped when there are too many.
    #[test]
    fn the_newest_wait_and_the_oldest_are_dropped() {
        let mut line = VecDeque::new();
        line_up(&mut line, 0..MET_AT_MOST, true);
        line_up(&mut line, MET_AT_MOST..MET_AT_MOST + 3, true);
        assert_eq!((line.len(), line.front()), (MET_AT_MOST, Some(&3)));
        assert_eq!(next(&mut line, true), Some(MET_AT_MOST + 2));
        // As before: in order, and who comes too late stays away.
        let mut line = VecDeque::new();
        line_up(&mut line, 0..MET_AT_MOST, false);
        line_up(&mut line, MET_AT_MOST..MET_AT_MOST + 3, false);
        assert_eq!((line.len(), line.back()), (MET_AT_MOST, Some(&(MET_AT_MOST - 1))));
        assert_eq!(next(&mut line, false), Some(0));
    }

    #[test]
    fn ahead_first_prioritizes_sampled_and_alternates_with_met() {
        // Legacy mode: tails runs on first turn even when asked is non-empty,
        // and always drains when asked is empty (starving met).
        assert!(should_run_tails(false, false, true, false, true));
        assert!(!should_run_tails(false, true, true, false, true));
        assert!(should_run_tails(false, true, false, false, true));

        // AHEAD_FIRST: sampled (asked) and ramps always beat tails.
        assert!(!should_run_tails(true, false, true, false, true));
        assert!(!should_run_tails(true, false, false, true, true));
        // When asked/ramps are empty and met has room, tails alternates.
        assert!(should_run_tails(true, false, false, false, true));
        assert!(!should_run_tails(true, true, false, false, true));
        // When met has no room, tails runs uninterrupted.
        assert!(should_run_tails(true, true, false, false, false));
    }
}
