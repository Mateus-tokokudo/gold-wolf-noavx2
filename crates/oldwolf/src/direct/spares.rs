//! Room for the commands of a list, handed on from lists the card is done with.
//!
//! The title resets a list right after it gave it to a queue. The commands are
//! still needed then, so the list used to start with no room at all and grow it
//! again: 2.5 core-ms a frame in run 1797, for copies and new pages.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::Command;

/// Never more than this many, nor this many bytes in all.
const MOST: usize = 256;
const MOST_BYTES: usize = 48 << 20;

struct Spares {
    room: Vec<Vec<Command>>,
    bytes: usize,
}

impl Spares {
    /// Gives it back if there is no place for it.
    fn put(&mut self, room: Vec<Command>) -> Option<Vec<Command>> {
        let size = bytes(&room);
        if self.room.len() >= MOST || self.bytes + size > MOST_BYTES {
            return Some(room);
        }
        self.bytes += size;
        self.room.push(room);
        None
    }

    /// The room that was put last: it is the likeliest to be in the cache.
    fn next(&mut self) -> Option<Vec<Command>> {
        let room = self.room.pop()?;
        self.bytes -= bytes(&room);
        Some(room)
    }
}

static SPARES: Mutex<Spares> = Mutex::new(Spares { room: Vec::new(), bytes: 0 });
/// Lists that got room, lists that found none, room let go of because of the limits.
static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn bytes(room: &Vec<Command>) -> usize {
    room.capacity() * size_of::<Command>()
}

/// Lets the commands go and keeps their room for another list.
pub(super) fn give(mut commands: Vec<Command>) {
    commands.clear();
    if commands.capacity() == 0 || !crate::live::on(crate::live::Id::ListSpares) {
        return;
    }
    // What has no place is freed after the lock.
    let over = SPARES.lock().unwrap_or_else(|e| e.into_inner()).put(commands);
    if over.is_some() {
        COUNTS[2].fetch_add(1, Relaxed);
    }
}

pub(super) fn take() -> Vec<Command> {
    if !crate::live::on(crate::live::Id::ListSpares) {
        return Vec::new();
    }
    let room = SPARES.lock().unwrap_or_else(|e| e.into_inner()).next();
    COUNTS[usize::from(room.is_none())].fetch_add(1, Relaxed);
    room.unwrap_or_default()
}

/// Drops all spare command list buffers and returns the host bytes freed.
pub(super) fn clear() -> u64 {
    let (dropped, freed) = {
        let mut spares = SPARES.lock().unwrap_or_else(|e| e.into_inner());
        let freed = spares.bytes as u64;
        spares.bytes = 0;
        (std::mem::take(&mut spares.room), freed)
    };
    drop(dropped);
    freed
}

/// The log line, for `frames` frames.
pub(super) fn report(frame: u64, frames: f64) {
    let [reused, none, let_go] = COUNTS.each_ref().map(|count| count.swap(0, Relaxed) as f64 / frames);
    if reused + none == 0.0 {
        return;
    }
    let (held, bytes) = {
        let spares = SPARES.lock().unwrap_or_else(|e| e.into_inner());
        (spares.room.len(), spares.bytes)
    };
    eprintln!(
        "oldwolf list spares per frame | frame={frame} reused={reused:.1} none={none:.1} let_go={let_go:.1} held={held} held_kib={} command_bytes={}",
        bytes >> 10, size_of::<Command>(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn room_goes_round_within_the_limits() {
        let command = size_of::<Command>();
        println!("command bytes {command}");
        // Something large went into the enum itself: put it in a box.
        assert!(command <= 256);
        let mut spares = Spares { room: Vec::new(), bytes: 0 };
        let one = Vec::with_capacity(100);
        let address = one.as_ptr();
        assert!(spares.put(one).is_none());
        let again = spares.next().expect("just put");
        assert!(again.capacity() >= 100 && again.as_ptr() == address);
        assert!(spares.next().is_none() && spares.bytes == 0);
        for at in 0..MOST + 10 {
            assert_eq!(spares.put(Vec::with_capacity(1)).is_some(), at >= MOST);
        }
        assert_eq!(spares.bytes, spares.room.iter().map(bytes).sum::<usize>());
        spares.next();
        assert!(spares.put(Vec::with_capacity(MOST_BYTES / size_of::<Command>() + 1)).is_some());
        assert!(spares.bytes <= MOST_BYTES);
    }

    #[test]
    fn clear_releases_held_spare_bytes() {
        let _ = clear();
        let buf: Vec<Command> = Vec::with_capacity(128);
        let expected = bytes(&buf) as u64;
        assert!(SPARES.lock().unwrap_or_else(|e| e.into_inner()).put(buf).is_none());
        let freed = clear();
        assert!(freed >= expected);
        assert_eq!(clear(), 0);
    }
}
