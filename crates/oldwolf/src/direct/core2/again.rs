//! Why a texture is copied into an image that has a picture already
//! (`COPY_AGAIN`).
//!
//! While the title streams, about half of the copies the submit thread records
//! go into images that were filled before. Each costs it as much as the first.
//! This tells them apart by who asked, and says how many of them brought other
//! bytes, and how many came before any shader had sampled the last ones.

use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

use super::super::{Device, placed::Texture};

/// Who asked for a copy.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Why {
    /// The commands name it.
    Named,
    /// The title wrote its descriptor once more (`TEXTURE_FRESH`).
    Descriptor,
    /// The host loaded something there, and it is in use.
    Loaded,
    /// The same, for one whose load was not through before.
    Retried,
    /// It stood in for another one until now.
    Thawed,
    /// A slot far away in a table shows it now (`CORE2_FAR_SLOTS`).
    Far,
    /// A shader sampled it with the picture of before, or without any.
    Seen,
    /// Its image was made ahead, and nobody has sampled it.
    Ahead,
    /// Any other in that line.
    Line,
}

const NAMES: [&str; 9] = ["named", "descriptor", "loaded", "retried", "thawed", "far", "sampled", "ahead", "line"];

/// Of each: copies into a new image, copies into one with a picture; of those
/// with the bytes of before, not sampled since the last copy, of memory mapped
/// anew, one in the frame of the last copy, one to three, four to sixty frames
/// behind it; their bytes, the nanoseconds they took, those left out, and with
/// `COPY_AGAIN` = 2 those that seemed to have the bytes of before and had not.
const COUNTS: usize = 12;
static WORK: [[AtomicU64; COUNTS]; NAMES.len()] = [const { [const { AtomicU64::new(0) }; COUNTS] }; NAMES.len()];

fn count(why: Why, what: usize, n: u64) {
    WORK[why as usize][what].fetch_add(n, Ordering::Relaxed);
}

/// What all bytes of a texture came to at its last copy, by its address in
/// here (`COPY_AGAIN` = 2).
static WHOLE: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);
const WHOLE_AT_MOST: usize = 1 << 16;

/// Notes the sum of all bytes. The one of before, if there was any.
fn whole(texture: &Arc<Texture>) -> Option<(u64, u64)> {
    let sum = texture.sum_of_all();
    let mut known = super::lock(&WHOLE);
    let known = known.get_or_insert_default();
    if known.len() >= WHOLE_AT_MOST {
        known.clear();
    }
    let before = known.insert(Arc::as_ptr(texture).addr(), sum)?;
    (before != 0 && sum != 0).then_some((before, sum))
}

/// A copy that is about to be recorded.
pub(super) struct Again {
    why: Why,
    started: Instant,
    again: bool,
}

/// `texture` has older bytes than title memory. `None`: they are the same after
/// all, and nothing is to be copied.
pub(super) fn begin(owner: &Device, texture: &Arc<Texture>, why: Why, frame: u64) -> Option<Option<Again>> {
    let mode = crate::live::int(crate::live::Id::CopyAgain);
    if mode == 0 {
        return Some(None);
    }
    let started = Instant::now();
    let again = texture.has_picture();
    if again {
        let (age, _) = texture.ages(frame);
        let same = texture.seems_the_same();
        count(why, 2, u64::from(same));
        count(why, 3, u64::from(texture.last_used() < frame.saturating_sub(age)));
        count(why, 4, u64::from(texture.mapped_anew()));
        match age {
            0 => count(why, 5, 1),
            1..=3 => count(why, 6, 1),
            4..=60 => count(why, 7, 1),
            _ => {}
        }
        count(why, 8, texture.source_bytes());
        if mode == 2 && whole(texture).is_some_and(|(before, now)| same && before != now) {
            count(why, 11, 1);
        }
        if mode == 3 && same && texture.stays(owner) {
            count(why, 1, 1);
            count(why, 9, started.elapsed().as_nanos() as u64);
            count(why, 10, 1);
            return None;
        }
    } else if mode == 2 {
        whole(texture);
    }
    Some(Some(Again { why, started, again }))
}

impl Again {
    /// It is recorded.
    pub(super) fn end(self) {
        count(self.why, usize::from(self.again), 1);
        if self.again {
            count(self.why, 9, self.started.elapsed().as_nanos() as u64);
        }
    }
}

/// A line for the log: what came since the last one, for each frame.
pub(super) fn report(frame: u64, frames: f64) {
    static LAST: Mutex<[[u64; COUNTS]; NAMES.len()]> = Mutex::new([[0; COUNTS]; NAMES.len()]);
    let mode = crate::live::int(crate::live::Id::CopyAgain);
    let mut last = super::lock(&LAST);
    let mut parts = Vec::new();
    let mut sum = [0.0; COUNTS];
    for ((name, now), last) in NAMES.iter().zip(&WORK).zip(last.iter_mut()) {
        let per: [f64; COUNTS] = std::array::from_fn(|at| {
            let n = now[at].load(Ordering::Relaxed);
            (n - std::mem::replace(&mut last[at], n)) as f64 / frames
        });
        sum.iter_mut().zip(per).for_each(|(sum, per)| *sum += per);
        if per[0] + per[1] >= 0.05 {
            parts.push(line(name, &per));
        }
    }
    if mode != 0 {
        eprintln!("oldwolf core2 copied again per frame | frame={frame} mode={mode} | {} | {}", line("all", &sum), parts.join(" | "));
    }
}

fn line(name: &str, per: &[f64; COUNTS]) -> String {
    format!(
        "{name}: first={:.1} again={:.1} same={:.1} not_sampled_since={:.1} mapped_anew={:.1} after_frames 0={:.1} to_3={:.1} to_60={:.1} mib={:.1} ms={:.2} left_out={:.1} wrong={:.2}",
        per[0], per[1], per[2], per[3], per[4], per[5], per[6], per[7], per[8] / 1048576.0, per[9] / 1e6, per[10], per[11],
    )
}
