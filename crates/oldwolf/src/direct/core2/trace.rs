//! What core 2 writes into title memory, for finding a wrong store.
//!
//! `OLDWOLF_CORE2_TRACE=n` prints the first `n` events: every store with what
//! was at its address before it went to the queue and what is there after the
//! GPU is done, every signal and every present. `OLDWOLF_CORE2_STORES=cpu`
//! has the CPU do the stores (with the queue drained), and
//! `OLDWOLF_CORE2_QUERIES=0` leaves query results out, as the old lanes do.

use std::{
    collections::BTreeSet,
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

use super::record::TitleWrite;

/// `OLDWOLF_CORE2_SCHEDULE=<first frame>[:<frames>][,..]`: prints when each
/// segment of these frames ran on the GPU and which of the title's waits stood
/// in front of it, to see what a second queue could overlap.
pub(super) fn scheduled(frame: u64) -> bool {
    static FRAMES: OnceLock<Vec<std::ops::Range<u64>>> = OnceLock::new();
    FRAMES
        .get_or_init(|| {
            let text = std::env::var("OLDWOLF_CORE2_SCHEDULE").unwrap_or_default();
            text.split(',')
                .filter_map(|part| {
                    let (first, count) = part.trim().split_once(':').unwrap_or((part.trim(), "1"));
                    let first: u64 = first.parse().ok()?;
                    Some(first..first + count.parse::<u64>().ok()?)
                })
                .collect()
        })
        .iter()
        .any(|frames| frames.contains(&frame))
}

fn limit() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("OLDWOLF_CORE2_TRACE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

static SAID: AtomicU64 = AtomicU64::new(0);

/// Whether one more event is to be printed.
pub(super) fn on() -> bool {
    limit() != 0 && SAID.load(Ordering::Relaxed) < limit()
}

pub(super) fn say(text: std::fmt::Arguments<'_>) {
    let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= limit() {
        eprintln!("oldwolf core2 trace {n} | {text}");
    }
}

pub(super) fn stores_on_cpu() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_CORE2_STORES").is_some_and(|v| v == "cpu")) || stores() == 3
}

/// A texture or mesh brought up to date behind a segment that ended only
/// because of `CORE2_STORES_MODE`: with the store inside a segment the work
/// behind it would have used the old one. Said once for each address.
pub(super) fn renewed_behind_store(what: &str, address: u64, by_gpu: bool, text: impl FnOnce() -> String) {
    static KNOWN: Mutex<BTreeSet<(u64, bool)>> = Mutex::new(BTreeSet::new());
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    // What the CPU wrote streams in all the time and is no surprise.
    let limit = if by_gpu { 256 } else { 32 };
    if known.iter().filter(|known| known.1 == by_gpu).count() < limit && known.insert((address, by_gpu)) {
        eprintln!("oldwolf core2 renewed behind a store | {what} at {address:#x} by_gpu={by_gpu} {}", text());
    }
}

/// All later work waits only for the stored value, not for what was drawn.
pub(super) const STORES_NARROW: i64 = 4;

/// Only a store somebody waits for ends its segment.
pub(super) const STORES_LABELS: i64 = 5;

/// Whether stores end their segment, at least some of them.
pub(super) fn stores_end() -> bool {
    matches!(stores(), 1 | 2 | STORES_LABELS)
}

/// Whether this one does. `count`: it is being made and not only looked at.
pub(super) fn store_ends(address: u64, bytes: u64, count: bool) -> bool {
    match stores() {
        1 | 2 => true,
        STORES_LABELS => super::marks::label(address, bytes, count),
        _ => false,
    }
}

/// `CORE2_STORES_MODE` (live): 0 orders all work around a store, 1 also ends
/// the segment there, 2 also empties the GPU, 3 leaves the store to the CPU,
/// [`STORES_NARROW`] is how it was up to core2-16, [`STORES_LABELS`] ends the
/// segment only where a queue may wait.
pub(super) fn stores() -> i64 {
    crate::live::int(crate::live::Id::Core2Stores)
}

pub(super) fn queries() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_CORE2_QUERIES").is_none_or(|v| v != "0"))
}

/// The two words around the start of a range, as the CPU sees them now.
fn words(address: u64) -> [Option<u64>; 3] {
    [address.wrapping_sub(8), address, address + 8].map(|at| {
        let mut word = [0u8; 8];
        crate::copy_backing::read(at, &mut word).ok()?;
        Some(u64::from_le_bytes(word))
    })
}

pub(super) fn queued(batch: u64, lane: usize, frame: u64, write: &TitleWrite) {
    if !on() {
        return;
    }
    say(format_args!(
        "store queued | batch={batch} lane={lane:#x} frame={frame} {} address={:#x} bytes={} value={:x?} before={:x?} {}",
        write.what,
        write.address,
        write.bytes,
        write.value,
        words(write.address),
        crate::guest::core_memory::describe(write.address, write.bytes),
    ));
}

pub(super) fn done(batch: u64, write: &TitleWrite) {
    if !on() {
        return;
    }
    let after = words(write.address);
    let mask = if write.bytes < 8 { (1u64 << (write.bytes * 8)) - 1 } else { u64::MAX };
    let landed = match (write.value, after[1]) {
        (Some(wanted), Some(found)) => {
            if wanted & mask == found & mask { "landed" } else { "NOT THERE" }
        }
        _ => "seen",
    };
    say(format_args!(
        "store done | batch={batch} {} address={:#x} bytes={} value={:x?} after={after:x?} {landed}",
        write.what, write.address, write.bytes, write.value,
    ));
}
