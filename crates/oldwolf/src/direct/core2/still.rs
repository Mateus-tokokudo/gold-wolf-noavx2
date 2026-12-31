//! Says once what everybody waits for when the picture stands still
//! (`OLDWOLF_STALL_S`: after how many seconds, 5; 0: never).
//!
//! It only looks. No lock is waited for: one that is taken is a finding.
//! What may not come back itself is asked last, behind what is known by then.
//! The launcher goes by the two lines with "picture" in them.

use std::{
    fmt::Write as _,
    sync::{Arc, Mutex, OnceLock, Weak, atomic::Ordering},
    time::{Duration, Instant},
};

use super::{Shared, lock, order::Mail};

/// Stands of the picture with all that is known, in one run.
const REPORTS: u32 = 3;
const LOOK: Duration = Duration::from_secs(1);
/// Calls of a thread, from the innermost.
const DEPTH: usize = 18;

static CORE: Mutex<Weak<Shared>> = Mutex::new(Weak::new());

fn after() -> Duration {
    let set = std::env::var("OLDWOLF_STALL_S").ok().and_then(|v| v.trim().parse::<u64>().ok());
    Duration::from_secs(set.unwrap_or(5))
}

/// From now on `shared` is the core that is looked at.
pub(super) fn watch(shared: &Arc<Shared>) {
    *lock(&CORE) = Arc::downgrade(shared);
    static ONCE: OnceLock<()> = OnceLock::new();
    if cfg!(test) || after().is_zero() {
        return;
    }
    ONCE.get_or_init(|| {
        let run = || {
            let mut still = Still::new(after());
            loop {
                std::thread::sleep(LOOK);
                match still.look(victory_hle::oldwolf_graphics::frames_begun(), Instant::now()) {
                    Some(News::Stands { frame, reports }) => tell(frame, still.after, reports),
                    Some(News::Moves { frame, stood }) => {
                        eprintln!("oldwolf stall | the picture moves again | frame={frame} stood_s={:.1}", stood.as_secs_f64());
                    }
                    None => {}
                }
            }
        };
        if let Err(error) = std::thread::Builder::new().name("oldwolf-still".into()).spawn(run) {
            eprintln!("oldwolf stall | nobody looks: {error}");
        }
    });
}

/// The oldest batch the card has not finished, and how far everybody is.
pub(super) fn unfinished() -> String {
    let oldest = super::retire::in_hand();
    match lock(&CORE).upgrade() {
        Some(shared) => format!("{oldest}{}", shared.standing()),
        None => oldest,
    }
}

#[derive(Debug, PartialEq)]
enum News {
    Stands { frame: u64, reports: bool },
    Moves { frame: u64, stood: Duration },
}

struct Still {
    after: Duration,
    frame: u64,
    since: Instant,
    looked: Instant,
    told: bool,
    reports: u32,
}

impl Still {
    fn new(after: Duration) -> Self {
        let now = Instant::now();
        Self { after, frame: 0, since: now, looked: now, told: false, reports: 0 }
    }

    fn look(&mut self, frame: u64, now: Instant) -> Option<News> {
        // Nobody ran for a while: the PC slept.
        let slept = now.duration_since(self.looked) > LOOK * 3;
        self.looked = now;
        if frame != self.frame {
            let stood = now.duration_since(self.since);
            (self.frame, self.since) = (frame, now);
            return std::mem::take(&mut self.told).then_some(News::Moves { frame, stood });
        }
        if slept && !self.told {
            self.since = now;
        }
        // Before its first picture the title loads for as long as it takes.
        if frame == 0 || self.told || now.duration_since(self.since) < self.after {
            return None;
        }
        self.told = true;
        self.reports += 1;
        Some(News::Stands { frame, reports: self.reports <= REPORTS })
    }
}

fn tell(frame: u64, after: Duration, all: bool) {
    let shared = lock(&CORE).upgrade();
    eprintln!(
        "oldwolf stall | the picture stands still | frame={frame} for_s={} | {}{}",
        after.as_secs(),
        super::retire::in_hand(),
        shared.as_deref().map_or_else(String::new, |shared| shared.standing())
    );
    if !all {
        return;
    }
    if let Some(shared) = &shared {
        // The submit thread says itself what it has; nothing comes if it is stuck.
        shared.send([Mail::Tell]);
    }
    victory_loader::dump_waits("oldwolf stall", Duration::from_millis(500), DEPTH);
    if let Some(shared) = &shared {
        // The driver may keep these.
        let d = &shared.gpu.device;
        // SAFETY: semaphores of the core, which lives as long as `shared`.
        let (main, aside) = unsafe {
            (d.get_semaphore_counter_value(shared.done), d.get_semaphore_counter_value(shared.done_aside))
        };
        eprintln!("oldwolf stall | the card is done with batch main={main:?} aside={aside:?}{}", shared.standing());
    }
}

impl Shared {
    /// What is under way, without waiting for any lock.
    fn standing(&self) -> String {
        let mut line = String::new();
        let (submitted, retired) = (self.submitted.load(Ordering::Acquire), self.retired.load(Ordering::Acquire));
        let _ = write!(line, " | batches submitted={submitted} retired={retired}");
        match self.batches.try_lock() {
            Ok(batches) => _ = write!(line, " behind_card={}", batches.0.len()),
            Err(_) => line.push_str(" behind_card=locked"),
        }
        match self.mail.try_lock() {
            Ok(mail) => _ = write!(line, " mail={}", mail.len()),
            Err(_) => line.push_str(" mail=locked"),
        }
        match self.jobs.try_lock() {
            Ok(jobs) => {
                _ = write!(
                    line,
                    " recordings waiting={} active={} recorders={} idle={}",
                    jobs.queue.len(),
                    jobs.active,
                    jobs.threads.len(),
                    jobs.idle
                );
            }
            Err(_) => line.push_str(" recordings=locked"),
        }
        match self.tickets.try_lock() {
            Ok(tickets) => _ = write!(line, " tickets={}", tickets.open.len()),
            Err(_) => line.push_str(" tickets=locked"),
        }
        let _ = write!(
            line,
            " device_gone={} | taken now: submit={} title_memory={} loads={} pages={} table={} hot={} shop={} beside={}",
            self.stopping() || self.owner().removed.load(Ordering::Acquire),
            crate::guest::core_memory::submit_taken(),
            victory_hle::oldwolf_graphics::title_memory_changing(),
            crate::guest::core_textures::loads_taken(),
            crate::guest::core_textures::pages_taken(),
            crate::guest::core_memory::table_taken(),
            crate::guest::core_memory::hot_taken(),
            crate::guest::core_memory::shop_taken(),
            crate::guest::core_memory::beside_taken(),
        );
        line
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_that_stands_is_told_once_until_it_moves() {
        let mut still = Still::new(Duration::from_secs(5));
        let start = Instant::now();
        let mut at = |frame: u64, s: u64| still.look(frame, start + Duration::from_secs(s));
        // No picture yet, however long.
        for s in 1..60 {
            assert_eq!(at(0, s), None);
        }
        assert_eq!(at(7, 60), None);
        for s in 61..65 {
            assert_eq!(at(7, s), None);
        }
        assert_eq!(at(7, 65), Some(News::Stands { frame: 7, reports: true }));
        for s in 66..200 {
            assert_eq!(at(7, s), None);
        }
        assert_eq!(at(8, 200), Some(News::Moves { frame: 8, stood: Duration::from_secs(140) }));
        assert_eq!(at(9, 201), None);
        // The PC slept for an hour.
        assert_eq!(at(9, 3801), None);
        assert_eq!(at(9, 3802), None);
        assert_eq!(at(10, 3803), None);
        // The fourth time only the line itself.
        let mut s = 3803;
        for n in 2..=4 {
            let frame = 10 * n;
            s += 1;
            at(frame, s);
            let told: Vec<_> = (1..=6).filter_map(|i| at(frame, s + i)).collect();
            assert_eq!(told, [News::Stands { frame, reports: n <= 3 }]);
            s += 6;
        }
    }
}
