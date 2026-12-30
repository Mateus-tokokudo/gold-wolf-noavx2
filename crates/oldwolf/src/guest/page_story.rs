//! What happened to a page of title memory, for the crash report
//! (`OLDWOLF_PAGE_STORY=1`).
//!
//! The title gives a page to one owner after another. When an object of its
//! heap holds what a shader writes (run core2-13), the question is who wrote
//! late or to the wrong place: this keeps where the title had every page
//! mapped and when, and what the GPU wrote at those addresses and when.

use std::{
    collections::VecDeque,
    fmt::Write as _,
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
    time::Instant,
};

const PAGE: u64 = 64 << 10;
const KEPT: usize = 1 << 20;
/// How far behind its end a write is still told of.
const REACH: u64 = 64 << 20;

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_PAGE_STORY").is_some_and(|v| v == "1"))
}

/// Microseconds since the first call.
pub(crate) fn now() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_micros() as u64
}

#[derive(Clone, Copy)]
enum View {
    Mapped { section: usize, offset: u64 },
    Unmapped,
}

struct Mapping {
    at: u64,
    start: u64,
    end: u64,
    view: View,
}

/// A buffer bound at the root of a dispatch that may write it.
#[derive(Clone, Copy)]
pub(crate) struct Written {
    pub(crate) address: u64,
    pub(crate) bytes: u64,
    pub(crate) shader: u64,
    pub(crate) groups: [u32; 3],
    pub(crate) recorded: u64,
}

struct Done {
    write: Written,
    lane: usize,
    batch: u64,
    done: u64,
}

static MAPPINGS: Mutex<VecDeque<Mapping>> = Mutex::new(VecDeque::new());
static WRITES: Mutex<VecDeque<Done>> = Mutex::new(VecDeque::new());
/// Bytes the CPU put into title memory for finished GPU work, and when last.
static PUBLISHED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn keep<T>(list: &Mutex<VecDeque<T>>, one: T) {
    let mut list = list.lock().unwrap_or_else(|p| p.into_inner());
    if list.len() == KEPT {
        list.pop_front();
    }
    list.push_back(one);
}

pub(crate) fn mapped(start: usize, bytes: usize, section: usize, offset: u64) {
    if on() {
        let (start, view) = (start as u64, View::Mapped { section, offset });
        keep(&MAPPINGS, Mapping { at: now(), start, end: start + bytes as u64, view });
    }
}

pub(crate) fn unmapped(start: usize, bytes: usize) {
    if on() {
        let start = start as u64;
        keep(&MAPPINGS, Mapping { at: now(), start, end: start + bytes as u64, view: View::Unmapped });
    }
}

pub(crate) fn written(write: Written, lane: usize, batch: u64) {
    keep(&WRITES, Done { write, lane, batch, done: now() });
}

pub(crate) fn published(bytes: u64) {
    if bytes != 0 && on() {
        PUBLISHED[0].fetch_add(bytes, Relaxed);
        PUBLISHED[1].store(now(), Relaxed);
    }
}

/// From the crash handler: the story of the page `address` is in. It waits
/// only so long, as the thread that fell may hold anything.
pub(crate) fn tell(address: u64) {
    static TOLD: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());
    if !on() {
        return;
    }
    // Several threads fall at once: each waits a little for the others.
    fn soon<T>(lock: &Mutex<T>) -> Option<std::sync::MutexGuard<'_, T>> {
        for _ in 0..200 {
            match lock.try_lock() {
                Ok(guard) => return Some(guard),
                Err(std::sync::TryLockError::Poisoned(guard)) => return Some(guard.into_inner()),
                Err(std::sync::TryLockError::WouldBlock) => std::thread::sleep(std::time::Duration::from_millis(5)),
            }
        }
        None
    }
    let (Some(mut told), Some(mappings), Some(writes)) = (soon(&TOLD), soon(&MAPPINGS), soon(&WRITES)) else {
        eprintln!("oldwolf page story | {address:#x} busy");
        return;
    };
    let page = address & !(PAGE - 1);
    let Some((section, offset)) = mappings.iter().rev().find(|m| m.start <= page && page < m.end).and_then(|m| match m.view {
        View::Mapped { section, offset } => Some((section, offset + (page - m.start))),
        View::Unmapped => None,
    }) else {
        return;
    };
    if told.len() >= 32 || told.contains(&(section, offset)) {
        return;
    }
    told.push((section, offset));
    let ms = |at: u64| at as f64 / 1e3;
    eprintln!(
        "oldwolf page story | {page:#x} is section {section:#x}+{offset:#x} now={:.1} ms, kept {} mappings {} writes, CPU published {} bytes last at {:.1}",
        ms(now()), mappings.len(), writes.len(), PUBLISHED[0].load(Relaxed), ms(PUBLISHED[1].load(Relaxed)),
    );
    for (index, m) in mappings.iter().enumerate() {
        let View::Mapped { section: its, offset: first } = m.view else { continue };
        if its != section || offset < first || offset - first >= m.end - m.start {
            continue;
        }
        let at = m.start + (offset - first);
        let end = mappings.range(index + 1..).find(|later| later.start <= at && at < later.end);
        let until = end.map_or(u64::MAX, |end| end.at);
        let mut line = format!("oldwolf page story |   at {at:#x} from {:.1}", ms(m.at));
        match end {
            Some(end) => _ = write!(line, " to {:.1} ({})", ms(end.at), if matches!(end.view, View::Unmapped) { "unmapped" } else { "replaced" }),
            None => line.push_str(" on"),
        }
        eprintln!("{line}");
        // What the GPU wrote there of what was recorded while the page was:
        // the newest, and of those said to end in front of it the closest.
        let then = |w: &&Done| w.done >= m.at && w.write.recorded <= until;
        let end_of = |w: &Done| w.write.address.saturating_add(w.write.bytes);
        let say = |w: &Done, how: &str| {
            eprintln!(
                "oldwolf page story |     {:016x} groups={:?} root {:#x}+{:#x}{how} recorded {:.1} done {:.1}{} lane={:#x} batch={}",
                w.write.shader, w.write.groups, w.write.address, w.write.bytes,
                ms(w.write.recorded), ms(w.done), if w.done > until { " LATE" } else { "" }, w.lane, w.batch,
            );
        };
        let over: Vec<&Done> = writes.iter().filter(then).filter(|w| w.write.address < at + PAGE && at < end_of(w)).collect();
        over[over.len().saturating_sub(24)..].iter().for_each(|w| say(w, ""));
        let mut front: Vec<&Done> = writes.iter().filter(then).filter(|w| end_of(w) <= at && at - end_of(w) < REACH).collect();
        front.sort_by_key(|w| (at - end_of(w), u64::MAX - w.done));
        front.iter().take(8).for_each(|w| say(w, " in front"));
    }
}

#[cfg(test)]
mod tests {
    /// A page that went from one owner to the next is told of by its place
    /// in the section, whatever the address; no test looks at the text.
    #[test]
    fn a_page_is_found_at_all_its_addresses() {
        super::keep(&super::MAPPINGS, super::Mapping {
            at: 1, start: 0x10_0000, end: 0x12_0000, view: super::View::Mapped { section: 4, offset: 0x3_0000 },
        });
        super::keep(&super::MAPPINGS, super::Mapping { at: 5, start: 0x10_0000, end: 0x12_0000, view: super::View::Unmapped });
        super::keep(&super::MAPPINGS, super::Mapping {
            at: 6, start: 0x70_0000, end: 0x71_0000, view: super::View::Mapped { section: 4, offset: 0x4_0000 },
        });
        super::written(
            super::Written { address: 0x10_8000, bytes: 0x1_0000, shader: 7, groups: [1; 3], recorded: 2 }, 0, 9,
        );
        super::tell(0x70_1234);
    }
}
