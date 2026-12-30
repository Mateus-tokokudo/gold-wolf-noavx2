//! Which XMem pages the title has where, for whoever only asks that.
//!
//! The bridge knows it too, behind the lock that is also held while title
//! memory is imported, invalidated and unmapped. A recorder asks for every
//! write to title memory whether a texture is made from the same pages, and
//! in run core2-09 the recorders spent half of their time waiting there. So
//! the mapped views are kept a second time, with nothing else behind the lock,
//! and a list of what changed last, so that nobody has to ask for all again.
//!
//! `OLDWOLF_MAP_SNAPSHOT=0` asks the bridge, as before.

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{
        OnceLock, RwLock, RwLockReadGuard,
        atomic::{AtomicU64, Ordering},
    },
};

/// Changes remembered one by one; who missed more looks at everything.
const REMEMBERED: usize = 4096;

/// One mapped view: up to `end`, of a section (by its generation) from
/// `offset` on.
#[derive(Clone, Copy)]
struct Piece {
    end: u64,
    section: u64,
    offset: u64,
}

struct Mapped {
    pieces: BTreeMap<u64, Piece>,
    changes: VecDeque<(u64, u64)>,
    version: u64,
}

static MAPPED: RwLock<Mapped> =
    RwLock::new(Mapped { pieces: BTreeMap::new(), changes: VecDeque::new(), version: 0 });
static VERSION: AtomicU64 = AtomicU64::new(0);

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_MAP_SNAPSHOT").is_none_or(|v| v != "0"))
}

fn mapped() -> RwLockReadGuard<'static, Mapped> {
    MAPPED.read().unwrap_or_else(|e| e.into_inner())
}

/// Counts the changes of what is mapped.
pub(crate) fn version() -> u64 {
    VERSION.load(Ordering::Acquire)
}

/// The version now, and the ranges mapped or unmapped since `version`, or
/// `None` if that is too long ago to say.
pub(crate) fn changes_since(version: u64) -> (u64, Option<Vec<(u64, u64)>>) {
    let mapped = mapped();
    let missed = mapped.version.saturating_sub(version) as usize;
    let known = mapped.changes.len();
    (mapped.version, (missed <= known).then(|| mapped.changes.range(known - missed..).copied().collect()))
}

/// The title mapped a view. Goes in before the mapping epoch says so.
pub(crate) fn map(start: usize, end: usize, section: u64, offset: u64) {
    change(start as u64, |mapped| {
        mapped.pieces.insert(start as u64, Piece { end: end as u64, section, offset });
        Some(end as u64)
    });
}

/// The view that starts there is gone.
pub(crate) fn unmap(start: usize) {
    change(start as u64, |mapped| mapped.pieces.remove(&(start as u64)).map(|piece| piece.end));
}

fn change(start: u64, edit: impl FnOnce(&mut Mapped) -> Option<u64>) {
    let mut mapped = MAPPED.write().unwrap_or_else(|e| e.into_inner());
    let replaced = mapped.pieces.get(&start).map_or(0, |piece| piece.end);
    let Some(end) = edit(&mut mapped) else { return };
    if mapped.changes.len() == REMEMBERED {
        mapped.changes.pop_front();
    }
    mapped.changes.push_back((start, end.max(replaced)));
    mapped.version += 1;
    VERSION.store(mapped.version, Ordering::Release);
}

impl Mapped {
    /// The pieces of `start..end` in order, each as (where, section, offset, length).
    fn pieces(&self, start: u64, end: u64) -> impl Iterator<Item = (u64, u64, u64, u64)> + '_ {
        let first = self.pieces.range(..=start).next_back().filter(|(_, piece)| piece.end > start);
        let from = first.map_or(start, |(&at, _)| at);
        self.pieces.range(from..end.max(from)).filter_map(move |(&at, piece)| {
            let (begin, stop) = (at.max(start), piece.end.min(end));
            (stop > begin).then(|| (begin, piece.section, piece.offset + (begin - at), stop - begin))
        })
    }

    /// The same with the gaps, as (section, start, end); a gap is of section
    /// zero and has the address in place of an offset.
    fn spans(&self, address: u64, end: u64) -> Vec<(u64, u64, u64)> {
        let mut spans: Vec<(u64, u64, u64)> = Vec::new();
        let mut cursor = address;
        let mut any = false;
        let mut add = |section: u64, first: u64, last: u64| match spans.last_mut() {
            Some(span) if span.0 == section && span.2 == first => span.2 = last,
            _ => spans.push((section, first, last)),
        };
        for (at, section, offset, bytes) in self.pieces(address, end) {
            // One view can start inside another that was not taken back.
            let hidden = cursor.saturating_sub(at);
            if hidden >= bytes {
                continue;
            }
            if at > cursor {
                add(0, cursor, at);
            }
            add(section, offset + hidden, offset + bytes);
            cursor = at + bytes;
            any = true;
        }
        if !any {
            return vec![(0, address, end)];
        }
        if cursor < end {
            add(0, cursor, end);
        }
        spans
    }
}

/// See [`super::copy_physical_spans`].
pub(super) fn spans(address: u64, length: u64) -> Vec<(u64, u64, u64)> {
    mapped().spans(address, address + length)
}

/// See [`super::physical_copy_overlap`].
pub(super) fn share(src: u64, dst: u64, bytes: u64) -> bool {
    let mapped = mapped();
    mapped.pieces(src, src.saturating_add(bytes)).any(|(_, section, from, len)| {
        mapped
            .pieces(dst, dst.saturating_add(bytes))
            .any(|(_, other, start, size)| section == other && from < start + size && start < from + len)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numbers(mut state: u64) -> impl FnMut(u64) -> u64 {
        move |below| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % below
        }
    }

    /// What the bridge says of the same views.
    fn bridge(state: &super::super::AddressSpace, address: u64, length: u64) -> Vec<(u64, u64, u64)> {
        let Ok(runs) = state.runs_sparse(address as usize, length as usize) else {
            return vec![(0, address, address + length)];
        };
        let mut cursor = address;
        runs.into_iter()
            .map(|run| {
                let first = cursor;
                cursor += run.size as u64;
                if run.window == super::super::Window::HOLE {
                    (0, first, cursor)
                } else {
                    (run.window.generation, run.window.offset, run.window.offset + run.size as u64)
                }
            })
            .collect()
    }

    #[test]
    fn says_what_the_bridge_says() {
        use super::super::{AddressSpace, View, Window};
        for seed in 1..300u64 {
            let mut next = numbers(seed * 0x9e37_79b9);
            let mut state = AddressSpace::default();
            let mut mapped = Mapped { pieces: BTreeMap::new(), changes: VecDeque::new(), version: 0 };
            let mut at = 0x10_0000u64;
            for _ in 0..next(12) {
                at += next(3) * 0x1_0000;
                let end = at + (1 + next(4)) * 0x1_0000;
                // Often the pages after those before it, so that runs join.
                let (section, offset) = (1 + next(2), if next(2) == 0 { at } else { next(64) * 0x1_0000 });
                let window = Window { section: 16 * section as usize, generation: section, offset };
                state.views.insert(at as usize, View { window, end: end as usize });
                mapped.pieces.insert(at, Piece { end, section, offset });
                at = end;
            }
            for _ in 0..60 {
                let address = 0xf_0000 + next(0x40_0000) & !3;
                let length = 4 + next(0x10_0000);
                assert_eq!(mapped.spans(address, address + length), bridge(&state, address, length), "seed {seed}");
            }
        }
    }

    #[test]
    fn tells_what_changed_since_then() {
        // Shared with whatever else maps memory in this run.
        let at = 0x7f00_0000_0000usize;
        let before = version();
        map(at, at + 0x1_0000, u64::MAX, 0);
        let (after, changes) = changes_since(before);
        assert!(after > before && changes.expect("not long ago").contains(&(at as u64, at as u64 + 0x1_0000)));
        assert_eq!(spans(at as u64 + 0x8000, 0x1_0000), [
            (u64::MAX, 0x8000, 0x1_0000),
            (0, at as u64 + 0x1_0000, at as u64 + 0x1_8000),
        ]);
        unmap(at);
        assert_eq!(spans(at as u64, 0x100), [(0, at as u64, at as u64 + 0x100)]);
        assert!(changes_since(after).0 > after);
        unmap(at);
        for _ in 0..REMEMBERED {
            map(at, at + 0x1_0000, u64::MAX, 0);
        }
        assert!(changes_since(before).1.is_none(), "too long ago");
        unmap(at);
    }
}
