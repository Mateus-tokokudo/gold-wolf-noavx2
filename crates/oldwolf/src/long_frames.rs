//! One line for each frame that takes much longer than those before it (`LONG_FRAMES`).
//!
//! The reports are means of many frames: a single long one is not in them. This line
//! says what the page binds did in that frame. What the card's side of a bind took is
//! known when it is done (`BIND_CLOCK`), so that can stand in the frame after.

use std::{sync::atomic::{AtomicU64, Ordering::Relaxed}, time::Duration};

/// In this frame: binds sent, their pieces, ns of our calls; binds done, their ns, the
/// longest, ns they stood for other work first.
pub(crate) static BINDS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

pub(crate) fn bind_sent(pieces: usize, ns: u64) {
    BINDS[0].fetch_add(1, Relaxed);
    BINDS[1].fetch_add(pieces as u64, Relaxed);
    BINDS[2].fetch_add(ns, Relaxed);
}

pub(crate) fn bind_done(ns: u64) {
    BINDS[3].fetch_add(1, Relaxed);
    BINDS[4].fetch_add(ns, Relaxed);
    BINDS[5].fetch_max(ns, Relaxed);
}

pub(crate) fn bind_stood(ns: u64) {
    BINDS[6].fetch_add(ns, Relaxed);
}

/// Lines of a run at most.
const MOST: u32 = 3000;
/// Frames in the mean, about.
const BACK: f64 = 30.0;

#[derive(Default)]
pub(crate) struct LongFrames {
    /// Of the frames before, ms; none yet at 0.
    mean: f64,
    said: u32,
}

impl LongFrames {
    /// The mean of the frames before, if a frame of `ms` is a long one.
    fn next(&mut self, ms: f64) -> Option<f64> {
        let mean = self.mean;
        // A load or a stop does not count for more than a long frame does.
        let ms_in = if mean == 0.0 { ms } else { ms.min(3.0 * mean) };
        self.mean += (ms_in - mean) / if mean == 0.0 { 1.0 } else { BACK };
        (mean != 0.0 && ms > 1.5 * mean).then_some(mean)
    }

    /// `ms`: of the card, of its recording, of the wait to submit, of getting a picture to
    /// draw into and of showing it.
    pub(crate) fn frame(&mut self, frame: u64, wall: Duration, ms: [Duration; 5]) {
        let binds = BINDS.each_ref().map(|n| n.swap(0, Relaxed));
        let Some(mean) = self.next(wall.as_secs_f64() * 1e3) else { return };
        if !crate::live::on(crate::live::Id::LongFrames) || self.said == MOST {
            return;
        }
        self.said += 1;
        let [card, record, submit, acquire, show] = ms.map(|d| d.as_secs_f64() * 1e3);
        let of = |n: usize| binds[n] as f64 / 1e6;
        eprintln!(
            "oldwolf long frame | frame={frame} wall_ms={:.1} before_ms={mean:.1} card_ms={card:.1} record_ms={record:.1} submit_ms={submit:.1} acquire_ms={acquire:.1} show_ms={show:.1} | binds={} pieces={} driver_ms={:.2} | done={} ms={:.1} longest_ms={:.1} stood_before_ms={:.1}",
            wall.as_secs_f64() * 1e3, binds[0], binds[1], of(2), binds[3], of(4), of(5), of(6),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One long frame says so and the next does not; a slower place is no row of long frames.
    #[test]
    fn a_long_frame_is_one_against_those_before_it() {
        let mut long = LongFrames::default();
        assert_eq!(long.next(900.0), None, "nothing before it");
        (0..300).for_each(|_| assert_eq!(long.next(33.0), None));
        let mean = long.next(55.0).expect("1.67 times the others");
        assert!((mean - 33.0).abs() < 0.5, "{mean}");
        assert_eq!(long.next(34.0), None);
        assert_eq!(long.next(48.0), None, "1.4 times");
        assert!(long.next(5000.0).is_some());
        assert_eq!(long.next(35.0), None, "the stop is not in the mean");
        let row = (0..200).filter(|_| long.next(60.0).is_some()).count();
        assert!(row < 30, "{row}");
    }
}
