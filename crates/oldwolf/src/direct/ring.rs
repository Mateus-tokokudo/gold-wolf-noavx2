//! Constants of the title in card memory (`RING_MIRROR`).
//!
//! The title writes the constants of a frame into upload rings in its 32-bit
//! heap, a few MiB of them, and every draw and dispatch names some through
//! constant buffer views. That memory is the system's. The card's scalar cache
//! seems to keep nothing of it: the same 1080p pass takes 0.45 ms with its 16
//! bytes on a page that is in card memory and 3.2 ms with them on one that is
//! not.
//!
//! Here the ring has a second home in the part of the card's memory that the
//! processor can write. A constant buffer view names that home in place of the
//! title's memory, and whoever records a segment copies the constants its views
//! name there, before the segment can be sent. A descriptor written outside of a
//! recorder's segment (the title's own are, before each one) brings its
//! constants along: a shader that finds it by an index of its own is in no
//! list. Buffers the card may write, and
//! all that is not a constant buffer view, keep the title's memory.

use std::sync::{
    Arc, Mutex, OnceLock,
    atomic::{AtomicU16, AtomicU32, AtomicU64, Ordering::Relaxed},
};

use crate::{gpu::Gpu, live, memory::Buffer};

const CHUNK_BITS: u32 = 20;
/// Of the first 4 GiB, where the title's 32-bit heap is.
const CHUNKS: usize = 1 << (32 - CHUNK_BITS);
/// A constant buffer has at most this many bytes.
const LARGEST: u32 = 1 << 16;
/// Views a recorder remembers to have copied in this frame.
const KNOWN: usize = 1 << 12;

/// The home of each chunk, plus one. They keep it.
static HOMES: [AtomicU16; CHUNKS] = [const { AtomicU16::new(0) }; CHUNKS];
static TAKEN: Mutex<u16> = Mutex::new(0);
static MIRROR: OnceLock<Option<Arc<Buffer>>> = OnceLock::new();

/// Since the start: views copied, their bytes, the nanoseconds that took with
/// the check, views that found no room, bytes that could not be read, views
/// compared afterwards and those that were not the same, views of plain buffers
/// in the same heap, which stay where they are, views copied with their
/// descriptor, those compared and those not the same, and views across two
/// chunks.
static COUNTS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
/// Copied with their descriptor, for the next segment to compare.
static ASIDE: Mutex<Vec<Copied>> = Mutex::new(Vec::new());

fn mode() -> i64 {
    live::int(live::Id::RingMirror)
}

/// Whether constants are read where the title has them.
pub(super) fn off() -> bool {
    mode() == 0
}

fn size() -> u64 {
    static MIB: OnceLock<u64> = OnceLock::new();
    *MIB.get_or_init(|| {
        std::env::var("OLDWOLF_RING_MIB").ok().and_then(|v| v.parse().ok()).unwrap_or(128u64).clamp(1, 224) << 20
    })
}

/// The mirror, if there is one by now.
pub(super) fn buffer() -> Option<&'static Arc<Buffer>> {
    MIRROR.get().and_then(Option::as_ref)
}

/// Where a view of `[address, address + bytes)` is in the mirror. `new`: its
/// chunk may get a home now.
fn spot(address: u64, bytes: u32, new: bool) -> Option<u64> {
    let last = address.checked_add(u64::from(bytes.checked_sub(1)?))?;
    if last >> 32 != 0 || bytes > LARGEST || address >> CHUNK_BITS != last >> CHUNK_BITS {
        return None;
    }
    let home = &HOMES[(address >> CHUNK_BITS) as usize];
    let mut at = home.load(Relaxed);
    if at == 0 {
        if !new {
            return None;
        }
        let mut taken = TAKEN.lock().unwrap_or_else(|e| e.into_inner());
        at = home.load(Relaxed);
        if at == 0 {
            if u64::from(*taken) >= size() >> CHUNK_BITS {
                return None;
            }
            *taken += 1;
            at = *taken;
            home.store(at, Relaxed);
        }
    }
    Some(u64::from(at - 1) << CHUNK_BITS | address & ((1 << CHUNK_BITS) - 1))
}

fn across(address: u64, bytes: u32) -> bool {
    address >> CHUNK_BITS != (address + u64::from(bytes.max(1)) - 1) >> CHUNK_BITS
}

/// Whether `[address, address + bytes)` currently has a home in the mirror,
/// without allocating a chunk. Read-only, for frame dumps.
pub(super) fn has(address: u64, bytes: u32) -> bool {
    buffer().is_some() && spot(address, bytes, false).is_some()
}

/// The buffer and the place in it that the descriptor of a constant buffer view
/// names, if not the title's memory. Who writes it takes [`Wants::place`].
pub(super) fn place(address: u64, bytes: u32) -> Option<(&'static Arc<Buffer>, u64)> {
    if !matches!(mode(), 1 | 2) {
        return None;
    }
    let mirror = buffer()?;
    Some((mirror, spot(address, bytes, true)?))
}

/// What was copied for a view, to be looked at once more (2 and 3).
pub(super) struct Copied {
    address: u32,
    bytes: u32,
    sum: u64,
    aside: bool,
}

/// A recorder's part: the constants of the segment it is at.
#[derive(Default)]
pub(super) struct Wants {
    on: bool,
    check: bool,
    frame: u32,
    /// By view: what was copied last, and in which frame.
    known: Vec<(u64, u32)>,
    room: Vec<u8>,
    copied: Vec<Copied>,
    counts: [u64; 12],
}

impl Wants {
    /// From here on every constant buffer view that is brought up to date is
    /// for a segment of `frame`.
    pub(super) fn begin(&mut self, gpu: &Arc<Gpu>, frame: u64) {
        let mode = mode();
        if mode != 0 {
            MIRROR.get_or_init(|| match Buffer::window(gpu, size()) {
                Ok(buffer) => {
                    eprintln!("oldwolf ring | mirror of {} MiB in the card's memory", size() >> 20);
                    Some(Arc::new(buffer))
                }
                Err(error) => {
                    eprintln!("oldwolf ring | no mirror: {error:#}");
                    None
                }
            });
        }
        // Views may name the mirror long after it was switched off.
        self.on = buffer().is_some();
        self.check = mode >= 2;
        self.frame = frame as u32;
        if self.on && self.known.is_empty() {
            self.known = vec![(0, 0); KNOWN];
        }
    }

    #[inline]
    pub(super) fn plain(&mut self, address: u64) {
        self.counts[7] += u64::from(self.on && address >> 32 == 0);
    }

    /// A command of the segment reads `[address, address + bytes)` as constants.
    #[inline]
    pub(super) fn constant(&mut self, address: u64, bytes: u32) {
        if self.on && address >> 32 == 0 {
            self.copy(address, bytes);
        }
    }

    /// [`place`] for a descriptor that is written now, with its constants.
    pub(super) fn place(&mut self, address: u64, bytes: u32) -> Option<(&'static Arc<Buffer>, u64)> {
        if self.on {
            self.constant(address, bytes);
        } else if mode() != 0 && address >> 32 == 0 {
            self.copy_aside(address, bytes);
        }
        place(address, bytes)
    }

    /// Outside of a segment. The title may still write there until it hands in
    /// the commands that read it: who names the slot copies it again.
    fn copy_aside(&mut self, address: u64, bytes: u32) {
        let Some(mirror) = buffer().and_then(|buffer| buffer.mapping()) else { return };
        let Some(at) = spot(address, bytes, true) else { return };
        // SAFETY: as in `copy`.
        let home = unsafe { std::slice::from_raw_parts_mut(mirror.as_ptr().cast::<u8>().add(at as usize), bytes as usize) };
        if mode() >= 2 {
            self.room.resize(bytes as usize, 0);
            if !read(address, &mut self.room) {
                COUNTS[4].fetch_add(u64::from(bytes), Relaxed);
            }
            home.copy_from_slice(&self.room);
            let copied = Copied { address: address as u32, bytes, sum: sum(&self.room), aside: true };
            ASIDE.lock().unwrap_or_else(|e| e.into_inner()).push(copied);
        } else if !read(address, home) {
            COUNTS[4].fetch_add(u64::from(bytes), Relaxed);
        }
        // SAFETY: every x86-64 processor has it.
        unsafe { std::arch::x86_64::_mm_sfence() };
        COUNTS[8].fetch_add(1, Relaxed);
    }

    fn copy(&mut self, address: u64, bytes: u32) {
        if bytes == 0 || bytes > LARGEST {
            return;
        }
        let key = address << 17 | u64::from(bytes);
        let known = &mut self.known[(key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 52) as usize % KNOWN];
        if *known == (key, self.frame) {
            return;
        }
        let Some(at) = spot(address, bytes, mode() != 0) else {
            self.counts[if across(address, bytes) { 11 } else { 3 }] += 1;
            return;
        };
        *known = (key, self.frame);
        let Some(mirror) = buffer().and_then(|buffer| buffer.mapping()) else { return };
        let started = self.check.then(std::time::Instant::now);
        // SAFETY: a chunk is inside the mirror, which stays mapped. Two that
        // write the same place write the same bytes.
        let home = unsafe { std::slice::from_raw_parts_mut(mirror.as_ptr().cast::<u8>().add(at as usize), bytes as usize) };
        if self.check {
            self.room.resize(bytes as usize, 0);
            if !read(address, &mut self.room) {
                self.counts[4] += u64::from(bytes);
            }
            home.copy_from_slice(&self.room);
            // One in four is enough to see it.
            if (key >> 21 ^ key).is_multiple_of(4) {
                self.copied.push(Copied { address: address as u32, bytes, sum: sum(&self.room), aside: false });
            }
        } else if !read(address, home) {
            self.counts[4] += u64::from(bytes);
        }
        self.counts[0] += 1;
        self.counts[1] += u64::from(bytes);
        if let Some(started) = started {
            self.counts[2] += started.elapsed().as_nanos() as u64;
        }
    }

    /// The segment has all its constants.
    pub(super) fn end(&mut self) {
        if !std::mem::take(&mut self.on) {
            return;
        }
        // What is still in the processor's write buffers goes to the card.
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        // SAFETY: every x86-64 processor has it.
        unsafe { std::arch::x86_64::_mm_sfence() };
        for (all, own) in COUNTS.iter().zip(&mut self.counts) {
            all.fetch_add(std::mem::take(own), Relaxed);
        }
    }

    pub(super) fn take_copied(&mut self) -> Vec<Copied> {
        let mut copied = std::mem::take(&mut self.copied);
        if self.check {
            copied.append(&mut ASIDE.lock().unwrap_or_else(|e| e.into_inner()));
        }
        copied
    }
}

fn read(address: u64, bytes: &mut [u8]) -> bool {
    crate::safe_read::read(address, bytes) || crate::copy_backing::read(address, bytes).is_ok()
}

fn sum(bytes: &[u8]) -> u64 {
    bytes.chunks(8).fold(bytes.len() as u64, |sum, part| {
        let mut word = [0; 8];
        word[..part.len()].copy_from_slice(part);
        (sum.rotate_left(5) ^ u64::from_le_bytes(word)).wrapping_mul(0x517C_C1B7_2722_0A95)
    })
}

/// The card is through with the segment and nobody has been told: whether the
/// title's memory still has what was copied. Where it has not, the card wrote
/// there itself, or the title did after it handed the commands in.
pub(super) fn check(copied: &[Copied]) {
    static SAID: AtomicU32 = AtomicU32::new(0);
    let mut room = Vec::new();
    for one in copied {
        room.resize(one.bytes as usize, 0);
        if !read(u64::from(one.address), &mut room) {
            continue;
        }
        COUNTS[if one.aside { 9 } else { 5 }].fetch_add(1, Relaxed);
        if sum(&room) != one.sum {
            COUNTS[if one.aside { 10 } else { 6 }].fetch_add(1, Relaxed);
            let n = SAID.fetch_add(1, Relaxed) + 1;
            if n <= 32 || n.is_power_of_two() {
                eprintln!("oldwolf ring | differs n={n} aside={} address={:#x} bytes={:#x} now={:x?}", one.aside, one.address, one.bytes, &room[..room.len().min(16)]);
            }
        }
    }
}

/// Called once for each frame.
pub(super) fn report(frame: u64) {
    static LAST: Mutex<(u64, [u64; 12])> = Mutex::new((0, [0; 12]));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if buffer().is_none() || frame < last.0 + 64 {
        return;
    }
    let now: [u64; 12] = std::array::from_fn(|i| COUNTS[i].load(Relaxed));
    let frames = (frame - last.0).max(1) as f64;
    let each = |i: usize| (now[i] - last.1[i]) as f64 / frames;
    if last.0 != 0 {
        eprintln!(
            "oldwolf ring | frame={frame} mode={} chunks={} a frame: views={:.0} kib={:.0} ms={:.2} no_room={:.0} unread={:.0} plain_views={:.0} with_descriptor={:.0} two_chunks={:.0} | compared={} differ={} with_descriptor: compared={} differ={}",
            mode(),
            TAKEN.lock().unwrap_or_else(|e| e.into_inner()),
            each(0),
            each(1) / 1024.0,
            each(2) / 1e6,
            each(3),
            each(4),
            each(7),
            each(8),
            each(11),
            now[5] - last.1[5],
            now[6] - last.1[6],
            now[9] - last.1[9],
            now[10] - last.1[10],
        );
    }
    *last = (frame, now);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_ring_view_keeps_its_place() {
        // Two chunks nothing else in this run has.
        let (a, b) = (0xf000_0000u64, 0xf010_0000u64);
        assert_eq!(spot(a, 16, false), None);
        let first = spot(a + 0x30, 0x120, true).unwrap();
        assert_eq!(first & 0xf_ffff, 0x30);
        assert_eq!(spot(a + 0x30, 0x120, false), Some(first));
        assert_eq!(spot(a, 16, false), Some(first - 0x30));
        let second = spot(b, 4, true).unwrap();
        assert_ne!(first >> 20, second >> 20);
        // Across two chunks, too long, empty, or not in the 32-bit heap.
        assert_eq!(spot(b - 8, 16, true), None);
        assert!(across(b - 8, 16) && !across(b - 8, 8) && !across(b, 16));
        assert_eq!(spot(a, LARGEST + 1, true), None);
        assert_eq!(spot(a, 0, true), None);
        assert_eq!(spot(1 << 32, 16, true), None);
        // Read-only probe never allocates an unassigned chunk.
        let unmapped = 0xf020_0000u64;
        assert!(!has(unmapped, 16));
        assert_eq!(spot(unmapped, 16, false), None);
    }

    #[test]
    fn a_sum_sees_every_byte() {
        let bytes: Vec<u8> = (0..77u8).collect();
        for at in 0..bytes.len() {
            let mut other = bytes.clone();
            other[at] ^= 1;
            assert_ne!(sum(&bytes), sum(&other), "{at}");
        }
        assert_ne!(sum(&[0; 8]), sum(&[0; 16]));
    }
}
