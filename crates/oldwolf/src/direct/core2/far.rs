//! Slots of large tables that no command names (`SLOTS_FAR`).
//!
//! A shader that picks its texture itself reaches every slot of its table, and
//! of a large one only the first 256 are brought up to date for a command. The
//! title keeps its textures in one such table and copies another descriptor
//! into a slot when the texture there has gone. Then the card still had the
//! texture of before, and the use bit of the shader that sampled it was the
//! first to say so, two or three frames later: a roof with the picture of
//! something else for a quarter of a second while the camera turned.
//!
//! Which slots those are shows in the use bits too: a shader reached them and
//! no command had named them for a while. Pages with such slots are compared
//! with what the title has there before the commands of each execute are
//! recorded, and what is new goes to the card.

use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

use super::{
    Shared, lock,
    super::descriptors::{self, PAGE, Slot, Tables, View},
};

pub(super) fn on() -> bool {
    crate::live::on(crate::live::Id::SlotsFar)
}

/// Since the start: looks at the pages, nanoseconds of them, pages looked at,
/// slots with another descriptor, those that name a picture, and how many of
/// them a shader reached within [`SOON`] frames.
pub(super) static WORK: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

fn add(what: usize, n: usize) {
    WORK[what].fetch_add(n as u64, Ordering::Relaxed);
}

/// Frames for which commands have not named a slot that a shader reached.
const OUT_OF_SIGHT: u32 = 16;
/// Frames a page is looked at after a shader reached it the last time.
const KEPT: u64 = 1800;
const PAGES_AT_MOST: usize = 4096;
/// Pages looked at under one hold of the tables.
const AT_ONCE: usize = 64;
/// By then the use bits of the frame that first has a slot are read.
const SOON: u64 = 6;

struct Known {
    /// Its first slot.
    page: u64,
    used: u64,
    /// What the title had in each slot the last time.
    keys: Box<[u64; PAGE]>,
}

/// The pages, by address, and slots with a new descriptor and since when.
#[derive(Default)]
pub(super) struct Far {
    pages: Mutex<Vec<Known>>,
    /// When the last look at them began.
    looked: Mutex<Option<Instant>>,
    fresh: Mutex<HashMap<u64, u64>>,
}

impl Far {
    /// Shaders reached slots of these pages in `frame` or just before.
    pub(super) fn reached(&self, found: &mut Vec<u64>, frame: u64) {
        found.sort_unstable();
        found.dedup();
        let mut pages = lock(&self.pages);
        for page in found.drain(..) {
            match pages.binary_search_by_key(&page, |known| known.page) {
                Ok(at) => pages[at].used = frame,
                Err(at) if pages.len() < PAGES_AT_MOST => {
                    pages.insert(at, Known { page, used: frame, keys: Box::new([0; PAGE]) });
                }
                Err(_) => {}
            }
        }
    }

    /// Counts those of `slots` that had something new shortly before.
    pub(super) fn sampled(&self, slots: impl Iterator<Item = u64>, frame: u64) {
        let mut fresh = lock(&self.fresh);
        if fresh.is_empty() {
            return;
        }
        // The bits of a frame before the descriptor came are of the one before.
        add(5, slots.filter(|at| fresh.remove(at).is_some_and(|since| (since..=since + SOON).contains(&frame))).count());
        fresh.retain(|_, since| frame <= *since + SOON);
    }

    pub(super) fn pages(&self) -> usize {
        lock(&self.pages).len()
    }
}

/// The page of a slot that a shader reached, if no command names it.
pub(super) fn page_of(tables: &Tables, at: u64) -> Option<u64> {
    tables.page_out_of_sight(at, OUT_OF_SIGHT)
}

/// Brings the slots of the known pages up to date with what the title had there
/// at `given`, when it gave the commands that are recorded next. One look is for
/// all that was given before it: the recorders are mostly behind.
pub(super) fn bring_up(shared: &Shared, given: Instant) {
    if !on() {
        return;
    }
    let frame = shared.frame.load(Ordering::Acquire);
    let mut pages = lock(&shared.far.pages);
    if pages.is_empty() {
        return;
    }
    let started = Instant::now();
    {
        let mut looked = lock(&shared.far.looked);
        if looked.is_some_and(|looked| looked >= given) {
            return;
        }
        *looked = Some(started);
    }
    pages.retain(|page| frame <= page.used + KEPT);
    let owner = shared.owner();
    let mut out = descriptors::Out::default();
    out.begin(crate::live::on(crate::live::Id::Core2FastSlots));
    let (mut changed, mut now) = (Vec::new(), Vec::new());
    for some in pages.chunks_mut(AT_ONCE) {
        let tables = descriptors::shared(&owner.views);
        for page in some {
            tables.changed_in(page.page, &mut page.keys, |at| changed.push(at));
        }
        let was: Vec<Option<Slot>> = changed.iter().map(|&at| tables.slot_of(at)).collect();
        let mut cursor = descriptors::Cursor::new(&tables, owner, &mut out);
        for (at, was) in changed.drain(..).zip(was) {
            let before = cursor.changed;
            let view = cursor.sync(at, false).and_then(|(_, view)| view.cloned());
            if cursor.changed != before {
                now.push((at, was, view));
            }
        }
    }
    out.end();
    let looked = pages.len();
    drop(pages);
    add(0, 1);
    add(2, looked);
    add(3, now.len());
    add(4, now.iter().filter(|(_, _, view)| view.is_some()).count());
    if !now.is_empty() {
        let mut fresh = lock(&shared.far.fresh);
        for (at, was, view) in &now {
            // The first descriptor of a slot replaces nothing.
            if let (Some(Slot::Image(was)), Some(view)) = (was, view) {
                fresh.insert(*at, frame);
                name("brought up in time", frame, *at, Some(was), Some(view));
            }
        }
        drop(fresh);
        for texture in now.iter().filter_map(|(_, _, view)| view.as_ref()?.placed.as_ref()) {
            if texture.is_resident() && texture.has_old_bytes() {
                shared.renew.push_loaded(texture, super::again::Why::Far);
            }
        }
    }
    WORK[1].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// Lines a frame, and in all.
const NAMED: [u64; 2] = [6, 3000];

/// Says which texture a slot had and which it has. A picture taken of the
/// screen in that frame shows whether it was the wrong one.
pub(super) fn name(how: &str, frame: u64, at: u64, was: Option<&Arc<View>>, is: Option<&Arc<View>>) {
    static SAID: Mutex<(u64, u64, u64)> = Mutex::new((0, 0, 0));
    {
        let mut said = lock(&SAID);
        if said.0 != frame {
            (said.0, said.1) = (frame, 0);
        }
        if said.1 >= NAMED[0] || said.2 >= NAMED[1] {
            return;
        }
        said.1 += 1;
        said.2 += 1;
    }
    let what = |view: Option<&Arc<View>>| {
        let Some(view) = view else { return "none".to_owned() };
        let desc = &view.resource.desc;
        let (address, has_image) = view.placed.as_ref().map_or((0, true), |texture| (texture.address(), texture.is_resident()));
        format!("{address:#x} {}x{} format={} image={}", desc.width, desc.height, desc.format, u8::from(has_image))
    };
    eprintln!("oldwolf core2 slot replaced | frame={frame} {how} at={at:#x} | was {} | is {}", what(was), what(is));
}
