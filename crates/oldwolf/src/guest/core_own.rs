//! Pages the card owns (`HOT_VRAM_OWN`).
//!
//! A copy of `hot` holds as long as nobody writes its home. But much of what
//! the card reads it also writes, or could write through some descriptor: cull
//! lists, launch records, skinned vertices, whole pools. On the console they
//! are in the one fast memory; here every read, write and atomic of them
//! crossed PCIe. Such a page can live in VRAM too when VRAM holds the truth
//! and the title's memory is what is old. The CPU must not see the old bytes:
//! it gets no access to them.
//!
//! 1. A trial ([`round`]): the page is no-access for [`TRIAL_FRAMES`] frames,
//!    and nothing else changes. A touch of the CPU ends it at once, and the
//!    page is left alone for a while, twice as long each time.
//! 2. Taken ([`exchange`]): behind all submitted work its bytes are copied
//!    into VRAM, and the sparse buffer shows that page from the next work on.
//! 3. A touch of the CPU ([`touch`]: a fault, a notice of the kernel or the
//!    runtime, a remap) waits until the bytes are copied back behind all
//!    submitted work, and the sparse buffer shows the home again.
//!
//! Behind all submitted work is 10 to 60 ms in a game that keeps the card
//! busy, and a thread of the title waits. From `HOT_VRAM_OWN` 3 on it waits for
//! a copy on a second queue only ([`bring`]): what the title may rely on is
//! finished, for it has waited for it itself, as on the console. What the card
//! still writes there after that copy comes behind all submitted work, word by
//! word (`oldwolf_own_merge.hlsl`), so nothing of it is lost and nothing the
//! CPU writes meanwhile is overwritten.
//!
//! 2 and 3 are made by one thread under the submit lock. Who waits for it may
//! hold none of the submit lock, `HOT` and `TABLE`; under those, [`leave`]
//! only asks.

use std::sync::{OnceLock, RwLock, RwLockReadGuard};

use super::*;

/// The page in VRAM is the truth, or will be: no access for the CPU.
pub(super) const OWN: u16 = 256;
/// Not yet: only to see whether the CPU comes.
pub(super) const TRIAL: u16 = 512;

pub(super) const TRIAL_FRAMES: u32 = 48;
/// Frames a page is left alone after the CPU touched it, doubled each time.
const REST: u32 = 128;
/// From `HOT_VRAM_OWN` 2 on: the same for a page that was in VRAM when it came.
const LONG_REST: u32 = if cfg!(test) { 500 } else { 20_000 };
/// And so many pages on, when the CPU came for the one before too.
const WALK: isize = 8;
const TRIALS: usize = 4096;
/// Pages in one exchange (24 MiB: about 3 ms of the card's time).
pub(super) const BATCH: usize = 384;
/// Frames between two batches on their way in, unless `HOT_OWN_EVERY` says more.
#[cfg(test)]
const BETWEEN: u32 = 4;

fn between() -> u32 {
    #[cfg(test)]
    return BETWEEN;
    #[cfg(not(test))]
    return crate::live::int(crate::live::Id::HotOwnEvery) as u32;
}

/// Whether the pages whose trial is over go now. Each group costs the card a stop,
/// however small it is (run 1835: 421 groups in 7,700 frames, 4 to 5 pages in each),
/// and a page misses little in the title's memory meanwhile. The longest wait stays
/// under that of [`round`] for pages without room.
pub(super) fn goes(ripe: usize, oldest: u32, group: usize) -> bool {
    ripe != 0 && (ripe >= group || oldest >= 3 * TRIAL_FRAMES)
}

/// `HOT_OWN_GROUP`; the card tests drive single pages.
fn group_size() -> usize {
    if cfg!(test) { 0 } else { crate::live::int(crate::live::Id::HotOwnGroup) as usize }
}

/// Read ranges up to this size are followed, once a period.
pub(super) const MAX_RANGE: u64 = 192 << 20;
/// A label the runtime looks at past the protection keeps its page home.
const LABEL_REST: u32 = 200_000;
/// The longest rest after a touch, with `HOT_VRAM_REST`.
const SHORT_REST: u32 = 2048;
/// And with `HOT_REST_GROWS`, for a page the CPU keeps fetching.
pub(super) const MOST_REST: u32 = 20_000;
const PATIENCE: Duration = Duration::from_secs(4);
/// Pages with a snapshot at one time (16 MiB).
const SNAPS: usize = 256;

/// In tests: 0 follows the live switch, else one more than its value.
#[cfg(test)]
pub(super) static TEST_OWN: AtomicU32 = AtomicU32::new(0);

/// It was on once: pages may be ours.
static EVER: AtomicBool = AtomicBool::new(false);

fn level() -> i64 {
    #[cfg(test)]
    if TEST_OWN.load(SeqCst) != 0 {
        return i64::from(TEST_OWN.load(SeqCst)) - 1;
    }
    crate::live::int(crate::live::Id::HotVramOwn)
}

pub(super) fn on() -> bool {
    level() > 0 && switched_on()
}

pub(crate) fn ever() -> bool {
    EVER.load(Acquire)
}

// ---------------------------------------------------------------- choosing

static WANTED: Mutex<Vec<u32>> = Mutex::new(Vec::new());

/// The page is read, and no copy for what the card does to it.
pub(super) fn wants(page: &Page, now: u32) -> bool {
    let until = page.rest.load(Relaxed);
    if until > now {
        // One from before the switch was on; that of a label is longer.
        if (SHORT_REST..=2 * LONG_REST).contains(&(until - now)) && short_rest() && !rest_grows() {
            let _ = page.rest.compare_exchange(until, now + SHORT_REST, Relaxed, Relaxed);
        }
        return false;
    }
    let is = |byte: &AtomicU8, what: u8| byte.load(Relaxed) == what + 1;
    if page.written.load(Relaxed) + QUIET > now {
        return is(&page.by, Cause::Card as u8);
    }
    page.cool.load(Relaxed) > now
        && [No::Written, No::Uav, No::Changed].iter().any(|&no| is(&page.why, no as u8))
}

/// The card writes these pages: the more of a reason to have them in VRAM. A
/// line of system memory written in pieces costs it a hundred times as much.
pub(super) fn wrote(start: usize, end: usize, period: u32, now: u32, wanted: &mut Vec<u32>) {
    for area in areas_in(start, end) {
        for index in area.pages_of(start, end) {
            let page = &area.pages[index];
            let was = page.read.load(Relaxed);
            if was == period {
                continue;
            }
            page.read.store(period, Relaxed);
            if was + sample_step() >= period && page.state.load(Relaxed) & OURS == 0 && wants(page, now) {
                wanted.push(area.id(index));
            }
        }
    }
}

pub(super) fn want(mut ids: Vec<u32>) {
    if !ids.is_empty() {
        lock(&WANTED).append(&mut ids);
    }
}

/// The CPU or the kernel wrote it a moment ago.
fn is_the_cpus(page: &Page, now: u32) -> bool {
    let by = page.by.load(SeqCst);
    page.written.load(SeqCst) + QUIET > now && (by == Cause::Cpu as u8 + 1 || by == Cause::Host as u8 + 1)
}

struct Trial {
    faces: Vec<Face>,
    home: Home,
    since: u32,
}

fn on_trial(face: &Face) -> bool {
    face.page().state.load(SeqCst) == OURS | ARMED | OWN | TRIAL
}

static ON_TRIAL: Mutex<Vec<Trial>> = Mutex::new(Vec::new());
/// Slots of pages that passed, for the next exchange.
static PASSED: Mutex<Vec<u32>> = Mutex::new(Vec::new());

/// No access, at every address that shows them.
fn arm_own(ids: &[u32], now: u32) -> Vec<Trial> {
    let mut armed = Vec::new();
    for part in ids.chunks(16) {
        crate::guest::core_textures::settled(|is_clear| {
            let table = TABLE.read().unwrap_or_else(|p| p.into_inner());
            let Some(table) = table.as_ref() else { return };
            for &id in part {
                let Some((area, index)) = page_of(id) else { continue };
                let page = &area.pages[index];
                if !area.open.load(SeqCst) || page.state.load(SeqCst) != 0 {
                    continue;
                }
                let placed = place(table, area, area.start(index)).and_then(|(home, region)| {
                    let faces = faces(table, area, index, &home, region)?;
                    if faces.iter().any(|f| !is_clear(f.start() as u64, (f.start() + PAGE) as u64)) {
                        return Err(No::Texture);
                    }
                    // An address the card does not know yet would start with
                    // the old bytes.
                    if !faces.iter().all(|f| f.shows(&home)) {
                        return Err(No::Elsewhere);
                    }
                    arm_faces(&faces, &home, now, true)?;
                    Ok(Trial { faces, home, since: now })
                });
                match placed {
                    Ok(trial) => {
                        if !trial.faces.iter().all(on_trial) {
                            release(area, index, None);
                            continue;
                        }
                        STARTED.fetch_add(1, Relaxed);
                        armed.push(trial);
                    }
                    Err(why) => {
                        REFUSED_OWN[why as usize].fetch_add(1, Relaxed);
                        page.not_own.store(1 + why as u8, Relaxed);
                        page.rest.store(now + if matches!(why, No::Alias | No::Far) { 1024 } else { REST }, Relaxed);
                    }
                }
            }
        });
    }
    armed
}

/// For `arm_faces`: nobody who needs the home is at it.
pub(super) fn is_free(face: &Face, now: u32) -> bool {
    !is_the_cpus(face.page(), now)
}

/// One round of the worker: trials begin, end, and what passed gets a slot.
pub(super) fn round(worker: &mut Worker, gpu: &Arc<Gpu>, now: u32) {
    EVER.store(true, SeqCst);
    start();
    if level() >= 3 {
        open_side(gpu);
    }
    release_done_nonblocking(gpu);
    let mut trials = lock(&ON_TRIAL);
    trials.retain(|t| {
        let still = t.faces.iter().all(on_trial);
        if !still {
            for f in &t.faces {
                release(f.area, f.index, None);
            }
            t.home.shown().hot.store(0, SeqCst);
        }
        still
    });
    let mut ids = std::mem::take(&mut *lock(&WANTED));
    ids.sort_unstable();
    ids.dedup();
    ids.truncate((TRIALS - trials.len().min(TRIALS)).min(LOOKS));
    trials.extend(arm_own(&ids, now));

    let ripe = trials.iter().take_while(|t| now - t.since >= TRIAL_FRAMES).count().min(BATCH);
    if !lock(&PASSED).is_empty() || !goes(ripe, trials.first().map_or(0, |t| now - t.since), group_size()) {
        return;
    }
    let mut free = lock(&HOT).free_slots();
    // Below `KEEP` a block has to go again within half a second, and a
    // thousand pages with it.
    let keep = keep().0;
    let keep = if crate::live::on(crate::live::Id::HotVramFirst) { keep } else { keep / 2 };
    if free < ripe {
        free += worker.grow(gpu, keep);
    }
    if free < ripe {
        // A copy that is only read is worth less: the ones read least go.
        let hot = lock(&HOT);
        let copies = || hot.slots.iter().flatten().filter(|m| !m.own && m.is_bound() && m.is_armed());
        let cold = copies().filter(|m| !m.is_read(8));
        for moved in cold.chain(copies()).take(ripe - free) {
            moved.leave(Cause::Room);
        }
    }
    let mut slots = Vec::new();
    {
        let mut guard = lock(&HOT);
        let hot = &mut *guard;
        for trial in trials.drain(..ripe.min(free)) {
            let Some(slot) = hot.alloc() else {
                release(trial.faces[0].area, trial.faces[0].index, None);
                trial.home.shown().hot.store(0, SeqCst);
                continue;
            };
            hot.serial += 1;
            for face in &trial.faces {
                face.area.copies.fetch_add(1, SeqCst);
                face.page().since.store(now, Relaxed);
                face.page().slot.store(slot + 1, SeqCst);
            }
            let serial = hot.serial;
            let Trial { faces, home, .. } = trial;
            hot.slots[slot as usize] = Some(Moved { faces, home, hash: 0, serial, used: false, own: true });
            slots.push(slot);
        }
    }
    // No room: they have waited long enough.
    let full = trials.iter().take_while(|t| now - t.since >= 4 * TRIAL_FRAMES).count();
    for trial in trials.drain(..full) {
        REFUSED_OWN[No::Full as usize].fetch_add(1, Relaxed);
        for f in &trial.faces {
            release(f.area, f.index, None);
            f.page().rest.store(now + room_rest(), Relaxed);
        }
        trial.home.shown().hot.store(0, SeqCst);
    }
    if !slots.is_empty() {
        lock(&PASSED).append(&mut slots);
        bell();
    }
}

/// Switched off: all of it goes home.
pub(super) fn stop() {
    if !ever() {
        return;
    }
    lock(&WANTED).clear();
    for trial in lock(&ON_TRIAL).drain(..) {
        for f in &trial.faces {
            release(f.area, f.index, None);
        }
        trial.home.shown().hot.store(0, SeqCst);
    }
    for moved in lock(&HOT).slots.iter().flatten().filter(|m| m.own) {
        moved.leave(Cause::Off);
    }
}

// ---------------------------------------------------------------- going home

/// Slots whose page is wanted home, one bit each.
static WANT: [AtomicU64; SLOTS / 64] = [const { AtomicU64::new(0) }; SLOTS / 64];
static ASKED: AtomicBool = AtomicBool::new(false);

static STARTED: AtomicU64 = AtomicU64::new(0);
static TAKEN: AtomicU64 = AtomicU64::new(0);
/// Trials ended, and pages asked home, by whom.
static ENDED: [AtomicU64; CAUSES.len()] = [const { AtomicU64::new(0) }; CAUSES.len()];
static ASKED_BY: [AtomicU64; CAUSES.len()] = [const { AtomicU64::new(0) }; CAUSES.len()];
static REFUSED_OWN: [AtomicU64; NOS.len()] = [const { AtomicU64::new(0) }; NOS.len()];
static WALKED: AtomicU64 = AtomicU64::new(0);
/// Pages that came back over the second queue.
static BROUGHT: AtomicU64 = AtomicU64::new(0);
static WAITS: AtomicU64 = AtomicU64::new(0);
/// Exchanges since the last report: with pages that come in alone, with pages that
/// go home alone, with both. The card runs dry for each, however few pages it has.
static EXCHANGES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static WAITED_NS: AtomicU64 = AtomicU64::new(0);
static LONGEST_NS: AtomicU64 = AtomicU64::new(0);
/// Where the CPU came late, the last ones.
/// Pages the CPU fetched out of VRAM that it had fetched before.
static AGAIN: AtomicU64 = AtomicU64::new(0);
static LATE: [AtomicUsize; 8] = [const { AtomicUsize::new(0) }; 8];

fn short_rest() -> bool {
    crate::live::on(crate::live::Id::HotVramRest)
}

/// `HOT_ROOM_REST`: frames a page waits that only went, or did not come, because the card
/// was full. The CPU never came for it, and whether there is room again is asked anew when
/// it is its turn. With `SHORT_REST` a moment without room kept hundreds of MiB in system
/// memory for three minutes at 12 frames a second, beside 1,000 MiB of free card memory.
fn room_rest() -> u32 {
    crate::live::int(crate::live::Id::HotRoomRest) as u32
}

fn rest_grows() -> bool {
    crate::live::on(crate::live::Id::HotRestGrows)
}

/// How long a page rests that the CPU has fetched out of VRAM `fetched` times.
pub(super) fn rest_after(fetched: u8) -> u32 {
    (SHORT_REST << fetched.saturating_sub(1).min(8)).min(MOST_REST)
}

/// The CPU comes for a page in VRAM. One that stayed longer than the longest
/// rest starts from the beginning.
pub(super) fn fetched(page: &Page, now: u32) {
    let stayed = now.saturating_sub(page.since.load(Relaxed));
    let times = if stayed > MOST_REST { 0 } else { page.fetched.load(Relaxed) };
    page.fetched.store(times.saturating_add(1), Relaxed);
}

fn tire(page: &Page, cause: Option<Cause>, was_taken: bool) {
    let now = now();
    if let Some(cause) = cause {
        page.not_own.store(cause as u8 + if was_taken { FROM_VRAM } else { FROM_TRIAL }, Relaxed);
    }
    let rest = match cause {
        Some(Cause::Cpu | Cause::Host | Cause::Check) if was_taken && level() >= 2 => LONG_REST,
        Some(Cause::Cpu | Cause::Host | Cause::Texture | Cause::Check) => {
            let tries = page.tries.load(Relaxed).min(8);
            page.tries.store(tries + 1, Relaxed);
            REST << tries
        }
        Some(Cause::Room) => room_rest(),
        _ => REST,
    };
    let rest = match short_rest() {
        true if was_taken && rest == LONG_REST && rest_grows() => rest_after(page.fetched.load(Relaxed)),
        true => rest.min(SHORT_REST),
        false => rest,
    };
    page.rest.fetch_max(now + rest, Relaxed);
    page.cool.fetch_max(now + 8, Relaxed);
}

/// Ends a trial at all addresses of the page. No locks; `true`: it was one.
fn release(area: &'static Area, index: usize, cause: Option<Cause>) -> bool {
    let (pages, n) = group(area, index);
    let mut did = false;
    for &(area, index) in &pages[..n] {
        let page = &area.pages[index];
        let was = page.state.fetch_update(SeqCst, SeqCst, |s| {
            if s & (OWN | TRIAL) != OWN | TRIAL || s & OPENING != 0 {
                None
            } else if s & GUARDING != 0 {
                // `arm_faces` sees it and takes it back itself.
                Some(s & !ARMED | LEAVING)
            } else {
                Some(s & !ARMED | OPENING)
            }
        });
        let Ok(was) = was else { continue };
        if was & GUARDING != 0 {
            continue;
        }
        tire(page, cause, false);
        protect(area.start(index), PAGE_READWRITE);
        page.slot.store(0, SeqCst);
        page.next.store(0, SeqCst);
        page.state.store(0, SeqCst);
        wake_state(&page.state);
        gone(area);
        did = true;
    }
    if did && let Some(cause) = cause {
        ENDED[cause as usize].fetch_add(1, Relaxed);
    }
    did
}

/// The CPU came for one page after the other: it will come for the next too.
fn walk(area: &'static Area, index: usize, now: u32) {
    for step in [-1, 1] {
        let was_late = index
            .checked_add_signed(-step)
            .and_then(|i| area.pages.get(i))
            .map_or(0, |p| p.late.load(Relaxed));
        if was_late == 0 || was_late + 120 < now {
            continue;
        }
        for k in 1..=WALK {
            let Some(next) = index.checked_add_signed(step * k).filter(|&i| i < area.pages.len()) else { break };
            let page = &area.pages[next];
            let state = page.state.load(SeqCst);
            if state & (OWN | TRIAL) == OWN | TRIAL {
                release(area, next, Some(Cause::Cold));
            } else if state & (OWN | LEAVING) == OWN
                && let Some(slot) = page.slot.load(SeqCst).checked_sub(1)
                && WANT[slot as usize / 64].fetch_or(1 << (slot % 64), SeqCst) & 1 << (slot % 64) == 0
            {
                tire(page, Some(Cause::Check), true);
                page.late.store(now, Relaxed);
                WALKED.fetch_add(1, Relaxed);
            }
        }
    }
}

/// The CPU, or whoever, needs the page back. Does not wait. No locks.
pub(super) fn leave(area: &'static Area, index: usize, cause: Cause) -> bool {
    let page = &area.pages[index];
    let state = page.state.load(SeqCst);
    if state & OWN == 0 {
        return false;
    }
    if state & TRIAL != 0 {
        return release(area, index, Some(cause));
    }
    if state & LEAVING != 0 {
        return false;
    }
    let Some(slot) = page.slot.load(SeqCst).checked_sub(1) else { return false };
    let bit = 1 << (slot % 64);
    let first = WANT[slot as usize / 64].fetch_or(bit, SeqCst) & bit == 0;
    if first {
        if matches!(cause, Cause::Cpu | Cause::Host | Cause::Check) {
            fetched(page, now());
            if page.fetched.load(Relaxed) > 1 {
                AGAIN.fetch_add(1, Relaxed);
            }
        }
        tire(page, Some(cause), true);
        page.late.store(now(), Relaxed);
        if cause == Cause::Cpu && level() >= 2 {
            walk(area, index, now());
        }
        ASKED_BY[cause as usize].fetch_add(1, Relaxed);
        if matches!(cause, Cause::Cpu | Cause::Host) {
            let at = ASKED_BY[cause as usize].load(Relaxed) as usize % LATE.len();
            LATE[at].store(area.start(index), Relaxed);
        }
    }
    ASKED.store(true, SeqCst);
    bell();
    first
}

/// The page is the CPU's again when this returns. Not under the submit lock,
/// `HOT` or `TABLE`.
pub(super) fn touch(area: &'static Area, index: usize, cause: Cause) {
    let page = &area.pages[index];
    if page.state.load(SeqCst) & OWN == 0 {
        return;
    }
    let began = Instant::now();
    let mut turns = 0u32;
    loop {
        if page.state.load(SeqCst) & OWN == 0 {
            break;
        }
        if turns == 0 || turns.is_multiple_of(8) {
            leave(area, index, cause);
        }
        turns += 1;
        let observed = page.state.load(SeqCst);
        if observed & OWN == 0 {
            break;
        }
        // Short spin for fast handoffs, then park in WaitOnAddress with a 5 ms
        // ceiling so the PATIENCE watchdog and periodic leave() re-pokes stay
        // bounded. Every path clearing OWN calls wake_state(&page.state).
        wait_state(&page.state, observed, 32, 5);
        if began.elapsed() > PATIENCE {
            let slot = page.slot.load(SeqCst);
            let asked = slot.checked_sub(1).map(|s| WANT[s as usize / 64].load(SeqCst) >> (s % 64) & 1);
            let state = page.state.load(SeqCst);
            broken(
                "nobody brought back",
                area.start(index),
                page.since.load(Relaxed),
                1,
                &format!("own: {cause:?} state={state:#x} slot={slot} asked={asked:?} any={}", ASKED.load(SeqCst)),
            );
            protect(area.start(index), PAGE_READWRITE);
            return;
        }
    }
    let took = began.elapsed().as_nanos() as u64;
    WAITS.fetch_add(1, Relaxed);
    WAITED_NS.fetch_add(took, Relaxed);
    LONGEST_NS.fetch_max(took, Relaxed);
}

/// All pages of `start..end` are the CPU's: before the system or somebody who
/// does not fault looks at them.
pub(crate) fn settle(start: u64, bytes: u64) {
    if !ever() || OURS_ALL.load(SeqCst) == 0 {
        return;
    }
    let (start, end) = (start as usize, start.saturating_add(bytes) as usize);
    for area in areas_in(start, end).filter(|a| a.ours.load(SeqCst) != 0) {
        let pages = area.pages_of(start, end);
        for index in pages.clone() {
            leave(area, index, Cause::Check);
        }
        for index in pages {
            touch(area, index, Cause::Check);
        }
    }
}

/// No access, but only because of us.
pub(crate) fn holds(address: usize) -> bool {
    ever() && area_at(address).is_some_and(|a| a.pages[(address - a.base) / PAGE].state.load(SeqCst) & OWN != 0)
}

/// A read of the CPU faulted here. `true`: it can go on.
pub(crate) fn read_fault(address: usize) -> bool {
    if !ever() {
        return false;
    }
    let Some(area) = area_at(address) else { return false };
    touch(area, (address - area.base) / PAGE, Cause::Cpu);
    // Or another thread's touch has opened it meanwhile.
    is_writable(address)
}

/// The runtime looks at a word past the protection: the page stays home.
pub(crate) fn keep_home(address: usize) {
    let Some(area) = area_at(address) else { return };
    let index = (address - area.base) / PAGE;
    area.pages[index].rest.store(now() + LABEL_REST, SeqCst);
    touch(area, index, Cause::Check);
    area.pages[index].rest.store(now() + LABEL_REST, SeqCst);
}

/// Held for reading while the title changes what an address shows.
static MAPS: RwLock<()> = RwLock::new(());

/// The title is about to map or unmap `start..end`, or to show these bytes of
/// a section somewhere else too: the pages it is about go home first, and
/// none is taken until the guard is gone.
pub(crate) fn before(
    start: usize,
    end: usize,
    shown: Option<(usize, u64, u64)>,
) -> Option<RwLockReadGuard<'static, ()>> {
    if !ever() || OURS_ALL.load(SeqCst) == 0 {
        return None;
    }
    let still = MAPS.read().unwrap_or_else(|p| p.into_inner());
    let is_taken = |area: &Area, index: usize| area.pages[index].state.load(SeqCst) & (OWN | TRIAL) == OWN;
    let mut list = Vec::new();
    for area in areas_in(start, end).filter(|a| a.ours.load(SeqCst) != 0) {
        list.extend(area.pages_of(start, end).filter(|&i| is_taken(area, i)).map(|i| (area, i)));
    }
    if let Some((section, offset, bytes)) = shown {
        let table = TABLE.read().unwrap_or_else(|p| p.into_inner());
        if let Some(section) = table.as_ref().and_then(|t| t.sections.get(&section)) {
            let last = (offset.saturating_add(bytes).div_ceil(PAGE as u64) as usize).min(section.shown.len());
            let first = ((offset / PAGE as u64) as usize).min(last);
            for page in &section.shown[first..last] {
                if let Some(id) = page.hot.load(SeqCst).checked_sub(1)
                    && let Some((area, index)) = page_of(id)
                    && is_taken(area, index)
                {
                    list.push((area, index));
                }
            }
        }
    }
    for &(area, index) in &list {
        leave(area, index, Cause::Remap);
    }
    for (area, index) in list {
        touch(area, index, Cause::Remap);
    }
    Some(still)
}

// ---------------------------------------------------------------- exchange

/// The queue has a second user since it was on: what goes to it past
/// `submit_infos` holds this.
pub(crate) fn queue() -> Option<MutexGuard<'static, ()>> {
    ever().then(super::super::submit_lock)
}

static THREAD: OnceLock<std::thread::Thread> = OnceLock::new();

fn bell() {
    if let Some(thread) = THREAD.get() {
        thread.unpark();
    }
}

fn start() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let made = std::thread::Builder::new().name("own-vram".into()).spawn(|| {
            let _ = THREAD.set(std::thread::current());
            loop {
                if !ASKED.load(SeqCst) && lock(&PASSED).is_empty() {
                    std::thread::park_timeout(Duration::from_millis(5));
                    continue;
                }
                let gpu = lock(&super::super::GPUS)
                    .iter()
                    .rev()
                    .filter_map(std::sync::Weak::upgrade)
                    .find(|gpu| is_device(gpu));
                if !gpu.is_some_and(|gpu| exchange(&gpu)) {
                    std::thread::park_timeout(Duration::from_millis(1));
                }
            }
        });
        if let Err(error) = made {
            eprintln!("oldwolf hot vram own | no thread: {error}");
        }
    });
}

/// What the pages that come back at once need.
struct Side {
    gpu: Arc<Gpu>,
    queue: vk::Queue,
    pool: vk::CommandPool,
    command: vk::CommandBuffer,
    fence: vk::Fence,
    layout: vk::PipelineLayout,
    merge: vk::Pipeline,
    /// The bytes the CPU got, in VRAM, until the merge is done: the bind
    /// value of that for each page.
    snaps: Buffer,
    busy: Vec<u64>,
}

impl Side {
    fn new(gpu: &Arc<Gpu>) -> anyhow::Result<Side> {
        use anyhow::Context;
        let (queue, family) = gpu.side.context("the device has no second queue")?;
        let d = &gpu.device;
        let snaps = Buffer::block(gpu, (SNAPS * PAGE) as u64, u32::MAX)?;
        let spv: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_own_merge.spv"));
        let words = ash::util::read_spv(&mut std::io::Cursor::new(spv))?;
        let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(24)];
        // SAFETY: plain objects of this device, kept until it goes.
        unsafe {
            let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family), None)?;
            let info = vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1);
            let command = d.allocate_command_buffers(&info)?[0];
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push), None)?;
            let module = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"merge");
            let info = [vk::ComputePipelineCreateInfo::default().layout(layout).stage(stage)];
            let made = d.create_compute_pipelines(vk::PipelineCache::null(), &info, None);
            d.destroy_shader_module(module, None);
            let merge = made.map_err(|(_, e)| e)?[0];
            Ok(Side { gpu: gpu.clone(), queue, pool, command, fence, layout, merge, snaps, busy: vec![0; SNAPS] })
        }
    }
}

impl Drop for Side {
    fn drop(&mut self) {
        let d = &self.gpu.device;
        // SAFETY: only dropped when the card is past all of it.
        unsafe {
            d.destroy_pipeline(self.merge, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_fence(self.fence, None);
            d.destroy_command_pool(self.pool, None);
        }
    }
}

/// One reusable exchange command buffer, its bind timeline value, and the
/// buffers referenced by its in-flight GPU copies/merges.
struct ShopCommand {
    pool: vk::CommandPool,
    command: vk::CommandBuffer,
    value: u64,
    held: Vec<Arc<Buffer>>,
}

/// Command buffers of the exchanges, with the bind value that ends each.
struct Shop {
    device: u64,
    commands: Vec<ShopCommand>,
    last: u32,
    side: Option<Side>,
    no_side: bool,
    /// Slots whose way into VRAM the card may not have come to yet.
    came: BTreeMap<u32, u64>,
}
static SHOP: Mutex<Shop> = Mutex::new(Shop {
    device: 0,
    commands: Vec::new(),
    last: 0,
    side: None,
    no_side: false,
    came: BTreeMap::new(),
});

/// `SIDE_READY` avoids taking `SHOP` every 10 ms from `hot-vram` once the
/// second queue is initialized or declined (`OLDWOLF_OWN_FAST_OPEN=0` reverts).
static SIDE_READY: AtomicBool = AtomicBool::new(false);
/// Whether any `ShopCommand::held` vector currently holds buffers.
static HAS_HELD: AtomicBool = AtomicBool::new(false);

fn fast_open() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_OWN_FAST_OPEN").is_none_or(|v| v != "0"))
}

/// Keeps imported section and VRAM block `Arc<Buffer>` handles alive until
/// `send()`'s bind timeline value completes (`OLDWOLF_OWN_HOLD_BUFFERS=0` reverts).
fn hold_buffers() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_OWN_HOLD_BUFFERS").is_none_or(|v| v != "0"))
}

impl Shop {
    fn release_done(&mut self, done: u64) {
        let mut any = false;
        for entry in &mut self.commands {
            if entry.value <= done {
                entry.held.clear();
            } else if !entry.held.is_empty() {
                any = true;
            }
        }
        HAS_HELD.store(any, Release);
    }
}

/// Drops exchange buffers whose bind timeline value has already completed,
/// without blocking `hot-vram` if `own-vram` currently holds `SHOP`.
pub(super) fn release_done_nonblocking(gpu: &Gpu) {
    if !HAS_HELD.load(Acquire) {
        return;
    }
    let Ok(mut shop) = SHOP.try_lock() else { return };
    if shop.device == gpu.device.handle().as_raw() {
        shop.release_done(bind_done(gpu));
    }
}

/// Whether `own-vram` holds `SHOP` right now (non-blocking, for stall reports).
pub(in super::super) fn shop_taken() -> bool {
    matches!(SHOP.try_lock(), Err(std::sync::TryLockError::WouldBlock))
}

/// Before the first page is taken: making it takes longer than a page may.
fn open_side(gpu: &Arc<Gpu>) {
    if fast_open() && SIDE_READY.load(Acquire) {
        return;
    }
    let mut shop = lock(&SHOP);
    if shop.side.is_some() || shop.no_side {
        SIDE_READY.store(true, Release);
        return;
    }
    match Side::new(gpu) {
        Ok(side) => shop.side = Some(side),
        Err(error) => {
            eprintln!("oldwolf hot vram own | no second queue: {error:#}");
            shop.no_side = true;
        }
    }
    SIDE_READY.store(true, Release);
}

/// Copies pages home over the second queue and waits for that alone. Each has
/// its snapshot then (`slot`, which). The CPU does not have them yet.
fn bring(gpu: &Arc<Gpu>, shop: &mut Shop, slots: &[u32]) -> Vec<(u32, usize)> {
    let done = bind_done(gpu);
    shop.came.retain(|_, value| *value > done);
    shop.release_done(done);
    let Some(side) = shop.side.as_mut() else { return Vec::new() };
    let mut out = Vec::new();
    let mut takes = Vec::new();
    let mut gives = Vec::new();
    let mut held = Vec::new();
    {
        let hot = lock(&HOT);
        let mut free = (0..SNAPS).filter(|&i| side.busy[i] <= done);
        for &slot in slots {
            let Some(moved) = hot.at(slot).filter(|m| m.own && !shop.came.contains_key(&slot)) else { continue };
            let is_there = |f: &Face| f.page().state.load(SeqCst) & (OWN | TRIAL | LEAVING) == OWN;
            if !moved.is_bound() || !moved.faces.iter().all(is_there) {
                continue;
            }
            let Some(snap) = free.next() else { break };
            let Some(block) = hot.blocks[slot as usize / BLOCK_PAGES].as_ref() else { continue };
            let (from, home) = (block.buffer.handle, &moved.home);
            let (from_offset, at) = ((slot as usize % BLOCK_PAGES * PAGE) as u64, (snap * PAGE) as u64);
            takes.push(Copy { from, from_offset, to: side.snaps.handle, to_offset: at });
            gives.push(Copy { from: side.snaps.handle, from_offset: at, to: home.import.handle, to_offset: home.offset });
            held.push((block.buffer.clone(), home.import.clone()));
            out.push((slot, snap));
        }
    }
    if out.is_empty() {
        return out;
    }
    takes.sort_unstable_by_key(|c| (c.from, c.from_offset));
    gives.sort_unstable_by_key(|c| (c.to, c.from_offset));
    let d = &gpu.device;
    let went = (|| -> Result<(), vk::Result> {
        record(gpu, side.pool, side.command, &[&takes, &gives], |_| {})?;
        let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(side.command)];
        let info = [vk::SubmitInfo2::default().command_buffer_infos(&commands)];
        // SAFETY: this queue is used under the lock of `SHOP` only; `held`
        // keeps the buffers through the wait.
        unsafe {
            d.queue_submit2(side.queue, &info, side.fence)?;
            d.wait_for_fences(&[side.fence], true, PATIENCE.as_nanos() as u64)?;
            d.reset_fences(&[side.fence])
        }
    })();
    drop(held);
    if let Err(error) = went {
        broken("the second queue failed for", 0, now(), 1, &format!("{error:?}"));
        shop.no_side = true;
        return Vec::new();
    }
    BROUGHT.fetch_add(out.len() as u64, Relaxed);
    out
}

/// What the card writes into a slot after its snapshot, to be brought after.
struct Merge {
    now: u64,
    was: u64,
    home: u64,
}

/// Binds of the exchange being made, and what they wait for.
static BINDS: Mutex<Vec<Bind>> = Mutex::new(Vec::new());
static HAS_BINDS: AtomicBool = AtomicBool::new(false);
static AFTER: Mutex<Option<(vk::Semaphore, u64)>> = Mutex::new(None);

pub(super) fn has_binds() -> bool {
    HAS_BINDS.load(SeqCst)
}

pub(super) fn take_binds() -> Vec<Bind> {
    if !HAS_BINDS.swap(false, SeqCst) {
        return Vec::new();
    }
    std::mem::take(&mut *lock(&BINDS))
}

/// Whether an exchange bind waiting on a GPU copy is active right now.
pub(in super::super) fn has_after() -> bool {
    ever() && lock(&AFTER).is_some()
}

/// The binds being made come behind this.
pub(in super::super) fn after() -> Option<(vk::Semaphore, u64)> {
    if !ever() {
        return None;
    }
    lock(&AFTER).take()
}

/// Passed its trial, but not to be taken: its slot is free again.
fn drop_slot(hot: &mut Hot, slot: u32) {
    let Some(moved) = hot.slots[slot as usize].take() else { return };
    for face in &moved.faces {
        release(face.area, face.index, None);
        face.area.copies.fetch_sub(1, SeqCst);
    }
    moved.home.shown().hot.store(0, SeqCst);
    hot.block(slot).free.push(slot);
}

/// Pages in and out, behind all submitted work and before all that comes.
/// `false`: nothing to do now.
fn exchange(gpu: &Arc<Gpu>) -> bool {
    let mut shop = lock(&SHOP);
    let now = now();
    let mut out = Vec::new();
    if ASKED.swap(false, SeqCst) {
        for (i, word) in WANT.iter().enumerate() {
            while out.len() < BATCH {
                let bits = word.load(SeqCst);
                if bits == 0 {
                    break;
                }
                word.fetch_and(!(1 << bits.trailing_zeros()), SeqCst);
                out.push(i as u32 * 64 + bits.trailing_zeros());
            }
            if word.load(SeqCst) != 0 {
                ASKED.store(true, SeqCst);
            }
        }
    }
    let brought = if level() >= 3 && !out.is_empty() { bring(gpu, &mut shop, &out) } else { Vec::new() };
    let submit = super::super::submit_lock();
    let before = super::super::flush_binds_on(gpu);
    let mut merges = Vec::new();
    let mut copies = Vec::new();
    let mut held: Vec<Arc<Buffer>> = Vec::new();
    let mut binds = Vec::new();
    let mut back: Vec<(&'static Area, usize)> = Vec::new();
    let mut slots = Vec::new();
    let keep_buffers = hold_buffers();
    {
        let still = MAPS.try_write();
        let mut guard = lock(&HOT);
        let hot = &mut *guard;
        let is_time = now.wrapping_sub(shop.last) >= between() || shop.last > now;
        if still.is_ok() && is_time {
            for slot in std::mem::take(&mut *lock(&PASSED)) {
                let leaving = hot.block(slot).leaving;
                let handle = hot.block(slot).handle;
                let to = hot.block(slot).buffer.handle;
                let block_buf = keep_buffers.then(|| hot.block(slot).buffer.clone());
                let Some(moved) = hot.slots[slot as usize].as_mut().filter(|m| m.own) else { continue };
                let home = &moved.home;
                // `slot`: the page was given up and is on trial again.
                let is_it = |f: &Face| f.page().slot.load(SeqCst) == slot + 1 && f.area.open.load(SeqCst);
                let fits = !leaving && moved.faces.iter().all(|f| is_it(f) && f.shows(home));
                let take = |f: &&Face| {
                    let (from, to) = (OURS | ARMED | OWN | TRIAL, OURS | ARMED | OWN);
                    fits && f.page().state.compare_exchange(from, to, SeqCst, SeqCst).is_ok()
                };
                let taken = moved.faces.iter().take_while(take).count();
                if taken != moved.faces.len() {
                    for face in &moved.faces[..taken] {
                        face.page().state.fetch_or(TRIAL, SeqCst);
                    }
                    drop_slot(hot, slot);
                    continue;
                }
                let offset = (slot as usize % BLOCK_PAGES * PAGE) as u64;
                copies.push(Copy { from: home.import.handle, from_offset: home.offset, to, to_offset: offset });
                if let Some(block_buf) = block_buf {
                    held.push(home.import.clone());
                    held.push(block_buf);
                }
                for face in &mut moved.faces {
                    face.sent = true;
                    let start = face.start();
                    binds.push(Bind { region: face.region.clone(), start, end: start + PAGE, target: Some((handle, offset)), unordered: false });
                }
                TAKEN.fetch_add(1, Relaxed);
                slots.push(slot);
            }
            if !slots.is_empty() {
                shop.last = now;
            }
        }
        let table = TABLE.read().unwrap_or_else(|p| p.into_inner());
        for slot in out {
            // One that comes with this exchange goes with the next.
            if slots.contains(&slot) || lock(&PASSED).contains(&slot) {
                WANT[slot as usize / 64].fetch_or(1 << (slot % 64), SeqCst);
                ASKED.store(true, SeqCst);
                continue;
            }
            if hot.at(slot).is_none_or(|m| !m.own) {
                continue;
            }
            let (from, address) = (hot.block(slot).buffer.handle, hot.block(slot).buffer.address);
            let block_buf = keep_buffers.then(|| hot.block(slot).buffer.clone());
            let moved = hot.slots[slot as usize].as_ref().expect("seen above");
            let snap = brought.iter().find(|b| b.0 == slot).map(|b| b.1);
            let going = |s: u16| (s & OWN != 0 && s & (TRIAL | LEAVING) == 0).then_some(s & !ARMED | LEAVING | OPENING);
            let mut any = false;
            for face in &moved.faces {
                if face.page().state.fetch_update(SeqCst, SeqCst, going).is_ok() {
                    any = true;
                    if snap.is_some() {
                        // The CPU can have it: no work is submitted before
                        // its binds are.
                        protect(face.start(), PAGE_READWRITE);
                        face.page().state.fetch_and(!(OPENING | OWN), SeqCst);
                        wake_state(&face.page().state);
                    } else {
                        back.push((face.area, face.index));
                    }
                }
            }
            if !any {
                continue;
            }
            let home = &moved.home;
            if let Some(block_buf) = block_buf {
                held.push(block_buf);
                held.push(home.import.clone());
            }
            let there = table
                .as_ref()
                .and_then(|t| t.sections.get(&home.handle))
                .is_some_and(|s| Arc::ptr_eq(s, &home.section));
            let offset = (slot as usize % BLOCK_PAGES * PAGE) as u64;
            match (snap, shop.side.as_ref()) {
                (Some(snap), Some(side)) => merges.push((
                    snap,
                    Merge {
                        now: address + offset,
                        was: side.snaps.address + (snap * PAGE) as u64,
                        home: home.import.address + home.offset,
                    },
                )),
                _ => copies.push(Copy { from, from_offset: offset, to: home.import.handle, to_offset: home.offset }),
            }
            for face in moved.faces.iter().filter(|f| f.area.open.load(SeqCst)) {
                let start = face.start();
                binds.push(Bind {
                    region: face.region.clone(),
                    start,
                    end: start + PAGE,
                    target: there.then_some((home.handle, home.offset)),
                    unordered: false,
                });
            }
        }
    }
    if copies.is_empty() && merges.is_empty() {
        return false;
    }
    let comes = !slots.is_empty();
    let goes = binds.len() > slots.len() || !merges.is_empty() || copies.len() > slots.len();
    EXCHANGES[usize::from(goes) + usize::from(goes && comes)].fetch_add(1, Relaxed);
    copies.sort_unstable_by_key(|c| (c.from, c.to, c.from_offset));
    let made = send(gpu, &mut shop, &copies, &merges, before, held);
    let value = match made {
        Ok((semaphore, value)) => {
            shop.came.extend(slots.iter().map(|&slot| (slot, value)));
            // Incoming slots now have a GPU copy in flight into `block.buffer`;
            // mark `used = true` before `flush_binds` so a concurrent remap cannot
            // recycle the slot straight into `block.free` while the copy runs.
            if keep_buffers && !slots.is_empty() {
                let mut hot = lock(&HOT);
                for &slot in &slots {
                    if let Some(moved) = hot.slots[slot as usize].as_mut() {
                        moved.used = true;
                    }
                }
            }
            *lock(&AFTER) = Some((semaphore, value));
            lock(&BINDS).append(&mut binds);
            HAS_BINDS.store(true, SeqCst);
            super::super::flush_binds(gpu);
            *lock(&AFTER) = None;
            Some((semaphore, value))
        }
        Err(error) => {
            broken("no exchange for", 0, now, 1, &format!("{error:?}"));
            None
        }
    };
    drop(submit);
    if back.is_empty() {
        return true;
    }
    if let Some((semaphore, value)) = value {
        let (semaphores, values) = ([semaphore], [value]);
        let info = vk::SemaphoreWaitInfo::default().semaphores(&semaphores).values(&values);
        // SAFETY: our own timeline; the submit above signals the value.
        let done = unsafe { gpu.device.wait_semaphores(&info, PATIENCE.as_nanos() as u64) };
        if let Err(error) = done {
            broken("waited too long for", back[0].0.start(back[0].1), now, 1, &format!("{error:?}"));
        }
    }
    for (area, index) in back {
        protect(area.start(index), PAGE_READWRITE);
        // Bound back (`settle` left `HOME`), or for `take` to bind back.
        let was = area.pages[index]
            .state
            .fetch_update(SeqCst, SeqCst, |s| Some(if s & HOME != 0 { 0 } else { s & !(OPENING | OWN) }))
            .unwrap_or(0);
        wake_state(&area.pages[index].state);
        if was & HOME != 0 {
            gone(area);
        } else {
            tell(&area.pages[index]);
        }
    }
    true
}

/// Submits the copies; the bind timeline has the value when they are done.
fn send(
    gpu: &Gpu,
    shop: &mut Shop,
    copies: &[Copy],
    merges: &[(usize, Merge)],
    before: Option<(vk::Semaphore, u64)>,
    held: Vec<Arc<Buffer>>,
) -> Result<(vk::Semaphore, u64), vk::Result> {
    use vk::PipelineStageFlags2 as S;
    let d = &gpu.device;
    if shop.device != d.handle().as_raw() {
        shop.commands.clear();
        shop.came.clear();
        HAS_HELD.store(false, Release);
        shop.device = d.handle().as_raw();
    }
    let semaphore = super::super::bind_semaphore(gpu).ok_or(vk::Result::ERROR_INITIALIZATION_FAILED)?;
    let done = bind_done(gpu);
    shop.release_done(done);
    let at = match shop.commands.iter().position(|c| c.value <= done) {
        Some(at) => at,
        None => {
            // SAFETY: our own pool, kept with its command buffer.
            let (pool, command) = unsafe {
                let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)?;
                let info = vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1);
                (pool, d.allocate_command_buffers(&info)?[0])
            };
            shop.commands.push(ShopCommand { pool, command, value: 0, held: Vec::new() });
            shop.commands.len() - 1
        }
    };
    let (pool, command) = (shop.commands[at].pool, shop.commands[at].command);
    let side = shop.side.as_ref();
    record(gpu, pool, command, &[copies], |command| {
        let Some(side) = side.filter(|_| !merges.is_empty()) else { return };
        // SAFETY: the command buffer being recorded; all three places live
        // until the card is past the value below (`ShopCommand::held` + `Side`).
        unsafe {
            d.cmd_bind_pipeline(command, vk::PipelineBindPoint::COMPUTE, side.merge);
            for (_, m) in merges {
                let mut push = [0; 24];
                for (to, word) in push.chunks_exact_mut(8).zip([m.now, m.was, m.home]) {
                    to.copy_from_slice(&word.to_le_bytes());
                }
                d.cmd_push_constants(command, side.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
                d.cmd_dispatch(command, (PAGE / 4 / 64) as u32, 1, 1);
            }
        }
    })?;
    let value = super::super::BIND_VALUE.fetch_add(1, AcqRel) + 1;
    let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(command)];
    let waits: Vec<_> = before
        .into_iter()
        .chain(super::super::behind_aside(gpu))
        .map(|(s, v)| vk::SemaphoreSubmitInfo::default().semaphore(s).value(v).stage_mask(S::ALL_COMMANDS))
        .collect();
    let signals = [vk::SemaphoreSubmitInfo::default().semaphore(semaphore).value(value).stage_mask(S::ALL_COMMANDS)];
    let info = [vk::SubmitInfo2::default()
        .command_buffer_infos(&commands)
        .wait_semaphore_infos(&waits)
        .signal_semaphore_infos(&signals)];
    // SAFETY: the submit lock is held; `held` keeps every referenced buffer
    // alive in `shop.commands[at]` until `bind_done(gpu) >= value`.
    unsafe { d.queue_submit2(gpu.queue, &info, vk::Fence::null()) }?;
    shop.commands[at].value = value;
    if !held.is_empty() {
        shop.commands[at].held = held;
        HAS_HELD.store(true, Release);
    }
    if let Some(side) = shop.side.as_mut() {
        for (snap, _) in merges {
            side.busy[*snap] = value;
        }
    }
    super::super::note_bind_signaled(gpu, value);
    Ok((semaphore, value))
}

// ---------------------------------------------------------------- report

/// `Page::not_own`: 1 + the `No` of the trial that did not begin, or who ended
/// a trial, or who came for a page in VRAM.
const FROM_TRIAL: u8 = 32;
const FROM_VRAM: u8 = 64;

pub(super) fn reason(byte: u8) -> String {
    match byte {
        0 => "never asked".into(),
        FROM_VRAM.. => format!("came: {}", CAUSES.get((byte - FROM_VRAM) as usize).unwrap_or(&"?")),
        FROM_TRIAL.. => format!("trial: {}", CAUSES.get((byte - FROM_TRIAL) as usize).unwrap_or(&"?")),
        no => format!("no: {}", NOS.get(no as usize - 1).unwrap_or(&"?")),
    }
}

/// Pages the card writes and that are still in system memory: how many for
/// which reason, and the longest runs.
fn say_why() {
    let (now, period) = (now(), now() / PERIOD);
    let mut why: BTreeMap<u8, u64> = BTreeMap::new();
    let mut runs: Vec<(usize, usize, u8)> = Vec::new();
    // Of the ones refused for their other addresses: how many they have.
    let mut views: BTreeMap<u32, u64> = BTreeMap::new();
    let table = TABLE.read().unwrap_or_else(|p| p.into_inner());
    for area in areas() {
        for (index, page) in area.pages.iter().enumerate() {
            let read = page.read.load(Relaxed);
            if read == 0
                || read + 1 + sample_step() < period
                || page.state.load(Relaxed) & OURS != 0
                || page.written.load(Relaxed) + QUIET <= now
                || page.by.load(Relaxed) != Cause::Card as u8 + 1
            {
                continue;
            }
            let reason = page.not_own.load(Relaxed);
            *why.entry(reason).or_default() += 1;
            let start = area.start(index);
            if reason == 1 + No::Alias as u8
                && let Some((home, _)) = table.as_ref().and_then(|t| place(t, area, start).ok())
            {
                *views.entry(home.shown().views.load(Relaxed)).or_default() += 1;
            }
            match runs.last_mut() {
                Some(run) if run.0 + run.1 == start && run.2 == reason => run.1 += PAGE,
                _ => runs.push((start, PAGE, reason)),
            }
        }
    }
    drop(table);
    let list: Vec<_> = why.iter().map(|(&byte, n)| format!("{}={n}", reason(byte))).collect();
    runs.sort_unstable_by_key(|r| std::cmp::Reverse(r.1));
    let longest: Vec<_> = runs.iter().take(10).map(|r| format!("{:#x}+{}k {}", r.0, r.1 >> 10, reason(r.2))).collect();
    eprintln!("oldwolf hot vram own not | written by the card, in system memory: {} | {} | pages by addresses {views:?}", list.join(", "), longest.join("; "));
}

/// Code that touched pages of ours: twice its address, one more for a write;
/// how often, how often that ended a trial; and a bit for each page, by its
/// number.
struct Came {
    key: AtomicUsize,
    times: AtomicU32,
    trials: AtomicU32,
    pages: [AtomicU64; 8],
}

static CODE: [Came; 512] = [const {
    Came { key: AtomicUsize::new(0), times: AtomicU32::new(0), trials: AtomicU32::new(0), pages: [const { AtomicU64::new(0) }; 8] }
}; 512];

/// In the fault handler: `code` is about to touch `address`.
pub(crate) fn note_code(address: usize, code: usize, write: bool) {
    if !ever() {
        return;
    }
    let state = area_at(address).map_or(0, |a| a.pages[(address - a.base) / PAGE].state.load(SeqCst));
    if state & OWN == 0 {
        return;
    }
    let key = code << 1 | usize::from(write);
    let first = key.wrapping_mul(0x9e37_79b9) >> 7;
    for i in 0..8 {
        let entry = &CODE[(first + i) % CODE.len()];
        let is = match entry.key.compare_exchange(0, key, Relaxed, Relaxed) {
            Ok(_) => key,
            Err(is) => is,
        };
        if is == key {
            let bit = address / PAGE % 512;
            entry.pages[bit / 64].fetch_or(1 << (bit % 64), Relaxed);
            entry.trials.fetch_add(u32::from(state & TRIAL != 0), Relaxed);
            entry.times.fetch_add(1, Relaxed);
            return;
        }
    }
}

fn who_came() -> Option<String> {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleHandleExW,
    };
    // SAFETY: the module of the program itself.
    let own_base = unsafe { windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(std::ptr::null()) } as usize;
    let mut list: Vec<_> = CODE
        .iter()
        .map(|c| {
            let pages: u32 = c.pages.iter().map(|p| p.swap(0, Relaxed).count_ones()).sum();
            (c.times.swap(0, Relaxed), c.key.load(Relaxed), c.trials.swap(0, Relaxed), pages)
        })
        .filter(|c| c.0 != 0)
        .collect();
    list.sort_unstable_by_key(|c| std::cmp::Reverse(c.0));
    let named = |code: usize| {
        let mut base = std::ptr::null_mut();
        let flags = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
        // SAFETY: asks which module an address is in.
        unsafe { GetModuleHandleExW(flags, code as *const u16, &mut base) };
        let own = (own_base != 0 && base as usize == own_base).then_some("ours");
        match (own, base as usize) {
            (Some(own), base) => format!("{own}+{:#x}", code - base),
            (None, 0) => format!("title {code:#x}"),
            (None, base) => format!("module {base:#x}+{:#x}", code - base),
        }
    };
    let [mut reads, mut writes] = [(0, 0); 2];
    for &(n, key, trials, _) in &list {
        let sum = if key & 1 != 0 { &mut writes } else { &mut reads };
        *sum = (sum.0 + n, sum.1 + trials);
    }
    let longest: Vec<_> = list
        .iter()
        .take(8)
        .map(|&(n, key, trials, pages)| {
            let what = if key & 1 != 0 { "write" } else { "read" };
            format!("{} {what} x{n} trials={trials} pages={pages}", named(key >> 1))
        })
        .collect();
    (!list.is_empty()).then(|| {
        format!(
            "reads={} of_trials={} writes={} of_trials={} | {}",
            reads.0, reads.1, writes.0, writes.1, longest.join(", ")
        )
    })
}

pub(super) fn print(named: &dyn Fn(&[&str], &[AtomicU64]) -> String) {
    if !ever() {
        return;
    }
    let trials = lock(&ON_TRIAL).len();
    let list: Vec<bool> = lock(&HOT).slots.iter().flatten().filter(|m| m.own).map(Moved::is_bound).collect();
    let (own, slots) = (list.iter().filter(|&&bound| bound).count(), list.len());
    if let Some(line) = who_came() {
        eprintln!("oldwolf hot vram own code | {line}");
    }
    say_why();
    let late: Vec<_> = LATE.iter().map(|a| a.load(Relaxed)).filter(|&a| a != 0).map(|a| format!("{a:#x}")).collect();
    let waits = WAITS.swap(0, Relaxed);
    let [came, went, both] = EXCHANGES.each_ref().map(|n| n.swap(0, Relaxed));
    eprintln!("oldwolf hot vram own exchanges | only_in={came} only_home={went} both={both}");
    eprintln!(
        "oldwolf hot vram own | on_card={own} mib={} slots={slots} on_trial={trials} | trials={} taken={} | trials ended by {} | home for {} again={} walked={} at_once={} | refused {} | waits={waits} avg_ms={:.2} longest_ms={:.1} | late at {}",
        own * PAGE >> 20,
        STARTED.load(Relaxed),
        TAKEN.load(Relaxed),
        named(&CAUSES, &ENDED),
        named(&CAUSES, &ASKED_BY),
        AGAIN.load(Relaxed),
        WALKED.load(Relaxed),
        BROUGHT.load(Relaxed),
        named(&NOS, &REFUSED_OWN),
        WAITED_NS.swap(0, Relaxed) as f64 / 1e6 / waits.max(1) as f64,
        LONGEST_NS.swap(0, Relaxed) as f64 / 1e6,
        late.join(" "),
    );
}

#[cfg(test)]
pub(super) fn brought() -> u64 {
    BROUGHT.load(SeqCst)
}

#[cfg(test)]
pub(super) fn counts() -> String {
    format!("trials={STARTED:?} taken={TAKEN:?} at_once={BROUGHT:?} walked={WALKED:?} ended={ENDED:?} home={ASKED_BY:?} refused={REFUSED_OWN:?} waits={WAITS:?} longest_ns={LONGEST_NS:?}")
}

/// In tests: nothing stays; the card is idle.
#[cfg(test)]
pub(super) fn clear(gpu: &Gpu) {
    let mut shop = lock(&SHOP);
    lock(&WANTED).clear();
    lock(&ON_TRIAL).clear();
    // Off the list only by this: their pages are not theirs any more.
    for slot in std::mem::take(&mut *lock(&PASSED)) {
        drop_slot(&mut lock(&HOT), slot);
    }
    lock(&BINDS).clear();
    HAS_BINDS.store(false, SeqCst);
    ASKED.store(false, SeqCst);
    for word in &WANT {
        word.store(0, SeqCst);
    }
    shop.side = None;
    shop.no_side = false;
    SIDE_READY.store(false, Release);
    HAS_HELD.store(false, Release);
    shop.came.clear();
    if shop.device == gpu.device.handle().as_raw() {
        for entry in shop.commands.drain(..) {
            drop(entry.held);
            // SAFETY: idle, see above.
            unsafe { gpu.device.destroy_command_pool(entry.pool, None) };
        }
    }
    shop.device = 0;
    shop.last = 0;
    TEST_OWN.store(0, SeqCst);
}

#[cfg(test)]
mod shop_tests {
    use super::*;

    #[test]
    fn shop_taken_tracks_lock_and_side_ready_skips_shop() {
        let _serial = super::super::super::tests::SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        assert!(!shop_taken());
        let guard = lock(&SHOP);
        assert!(shop_taken());
        // With SIDE_READY set, the fast path returns before touching SHOP even while held.
        SIDE_READY.store(true, Release);
        assert!(fast_open() && SIDE_READY.load(Acquire));
        SIDE_READY.store(false, Release);
        drop(guard);
        assert!(!shop_taken());
    }

    #[test]
    fn shop_release_done_tracks_timeline_and_has_held_flag() {
        let _serial = super::super::super::tests::SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        let mut shop = Shop {
            device: 1,
            commands: vec![
                ShopCommand { pool: vk::CommandPool::null(), command: vk::CommandBuffer::null(), value: 10, held: Vec::new() },
                ShopCommand { pool: vk::CommandPool::null(), command: vk::CommandBuffer::null(), value: 20, held: Vec::new() },
            ],
            last: 0,
            side: None,
            no_side: false,
            came: BTreeMap::new(),
        };
        assert!(hold_buffers());
        HAS_HELD.store(true, Release);
        shop.release_done(15);
        assert!(!HAS_HELD.load(Acquire));
    }
}