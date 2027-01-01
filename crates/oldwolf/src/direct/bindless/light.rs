//! Buffer views that shaders only read, kept in two words a slot
//! (`CORE2_LIGHT_SLOTS`).
//!
//! Nine of ten slots a recorder brings up to date are constant buffers and raw
//! buffers of the title's memory. Of each the tables kept what the title wrote
//! (`descriptors::entries`), and the native set kept it once more with the
//! buffer it is in: two lines of memory, two locks and a count of a buffer
//! that all slots share, for something the 8 bytes of the title's record say
//! in full. In a region of its memory an address has one address on the card
//! for as long as the region is there, whatever pages are put behind it. So a
//! slot is up to date if the record is the same and leads to the same address
//! on the card, and that is all there is to keep.
//!
//! The one who brings a slot up to date holds its page of the tables, here as
//! everywhere. A light slot has nothing in its entry or in the state of the
//! native set; [`Bindless::unlight`] comes before either is used again.
//!
//! The buffers are kept as one: from the first slot in one of them on until
//! the card is idle and it has no other owner ([`Bindless::purge_light`]).

use super::*;

/// Set 1 has a buffer at the slot. No address on the card has this bit.
const DESCRIBED: u64 = 1 << 63;

/// The words of the title's record, 0 if the slot is not light, and what
/// shaders have as its address.
#[repr(C)]
struct Slot2 {
    key: AtomicU64,
    place: AtomicU64,
}

const _: () = assert!(size_of::<Slot2>() == 16 && align_of::<Slot2>() == align_of::<[u64; 2]>());

pub(in crate::direct) struct Slots {
    slots: Box<[Slot2]>,
    /// The buffers they are in.
    buffers: Mutex<Vec<Arc<Buffer>>>,
    /// Moves on when one of those is let go of.
    turn: AtomicU64,
}

impl Slots {
    pub(super) fn new(count: u32) -> Self {
        // Zeros from the system take no memory before they are written.
        let zeros = Box::into_raw(vec![[0u64; 2]; count as usize].into_boxed_slice());
        // SAFETY: the same size, alignment and length, and any bits are valid.
        let slots = unsafe { Box::from_raw(zeros as *mut [Slot2]) };
        Self { slots, buffers: Mutex::default(), turn: AtomicU64::new(1) }
    }
}

/// The buffers a recorder has seen to be in [`Slots::buffers`].
#[derive(Default)]
pub(in crate::direct) struct Kept {
    turn: u64,
    /// Compared, never followed.
    seen: smallvec::SmallVec<[usize; 8]>,
}

/// The record of a light slot.
#[derive(Clone, Copy)]
pub(in crate::direct) struct LightView(u64);

impl LightView {
    pub(in crate::direct) fn key(self) -> u64 {
        self.0
    }

    /// Of the title: address and bytes.
    pub(super) fn memory(self) -> Option<(u64, u32)> {
        super::super::descriptors::memory_of_key(self.0)
    }
}

/// As they were, written, became light, went back; compared, found different.
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

pub(in crate::direct) fn counts() -> [u64; 6] {
    COUNTS.each_ref().map(|count| count.load(Ordering::Relaxed))
}

/// Counted by thread, and handed over now and then: the recorders would take
/// the line from each other at every slot.
fn count(which: usize) {
    thread_local! {
        static OWN: std::cell::Cell<[u64; 2]> = const { std::cell::Cell::new([0; 2]) };
    }
    if which >= 2 {
        COUNTS[which].fetch_add(1, Ordering::Relaxed);
        return;
    }
    OWN.with(|own| {
        let mut counts = own.get();
        counts[which] += 1;
        if counts[which] == 256 {
            COUNTS[which].fetch_add(256, Ordering::Relaxed);
            counts[which] = 0;
        }
        own.set(counts);
    });
}

/// Slots that became light, and that went back.
pub(super) fn add(counted: [u64; 2]) {
    for (all, count) in COUNTS[2..4].iter().zip(counted) {
        all.fetch_add(count, Ordering::Relaxed);
    }
}

impl Bindless {
    /// Slot `g`, whose page is held, is not light any more. If it was, whether
    /// set 1 has a buffer there.
    #[inline]
    pub(super) fn light_goes(&self, g: u32) -> Option<bool> {
        let light = self.light.slots.get(g as usize)?;
        if light.key.load(Ordering::Relaxed) == 0 {
            return None;
        }
        light.key.store(0, Ordering::Relaxed);
        let place = light.place.load(Ordering::Relaxed);
        light.place.store(0, Ordering::Relaxed);
        Some(place & DESCRIBED != 0)
    }

    #[inline]
    pub(in crate::direct) fn light_view(&self, g: u32) -> Option<LightView> {
        let key = self.light.slots.get(g as usize)?.key.load(Ordering::Relaxed);
        (key != 0).then_some(LightView(key))
    }

    /// Slot `g` is not light any more. Whether it was. What shaders have there
    /// stays until somebody writes it.
    pub(in crate::direct) fn unlight(&self, g: u32) -> bool {
        let Some(light) = self.light.slots.get(g as usize) else { return false };
        if light.key.load(Ordering::Relaxed) == 0 {
            return false;
        }
        light.key.store(0, Ordering::Relaxed);
        if light.place.swap(0, Ordering::Relaxed) & DESCRIBED != 0
            && let Some(mut slot) = self.slots.at(g)
        {
            slot.state().described = true;
        }
        count(3);
        true
    }

    /// Takes what the native set keeps for slot `g`, which [`Self::write_light`]
    /// writes next. False if there is a view that has to be cleared away.
    /// No page of the set may be held.
    pub(in crate::direct) fn make_light(&self, out: &mut Writes, g: u32) -> bool {
        let Some(light) = self.light.slots.get(g as usize) else { return false };
        let mut described = false;
        if let Some(mut slot) = self.slots.existing(g) {
            if !slot.state().bare() && !(out.short_images && self.image_goes(out, &mut slot, g)) {
                return false;
            }
            let state = slot.state();
            described = std::mem::take(&mut state.described);
            out.retired.extend(state.set_buffer(None).map(Keep::Buffer));
        }
        light.place.store(if described { DESCRIBED } else { 0 }, Ordering::Relaxed);
        if out.short_images {
            out.tally[0] += 1;
        } else {
            count(2);
        }
        true
    }

    /// Slots lead to `buffer`: it stays until none can.
    #[inline]
    pub(in crate::direct) fn keep_light(&self, kept: &mut Kept, buffer: &Arc<Buffer>) {
        let turn = self.light.turn.load(Ordering::Acquire);
        let name = Arc::as_ptr(buffer).addr();
        if kept.turn != turn {
            kept.turn = turn;
            kept.seen.clear();
        }
        if !kept.seen.contains(&name) {
            let mut buffers = self.light.buffers.lock().unwrap_or_else(|e| e.into_inner());
            if !buffers.iter().any(|known| Arc::ptr_eq(known, buffer)) {
                buffers.push(buffer.clone());
            }
            kept.seen.push(name);
        }
    }

    /// Slot `g`, light or just made so, has the view `key` names, `size` bytes
    /// at `offset` of `buffer`. Whether it had another.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(in crate::direct) fn write_light(
        &self,
        out: &mut Writes,
        g: u32,
        key: u64,
        buffer: &Buffer,
        offset: u64,
        size: u32,
        stride: u32,
        check: bool,
    ) -> bool {
        let light = &self.light.slots[g as usize];
        let address = buffer.address + offset;
        let place = light.place.load(Ordering::Relaxed);
        let words = [address as u32, (address >> 32) as u32, size, stride];
        if light.key.load(Ordering::Relaxed) == key && place & !DESCRIBED == address {
            count(0);
            if check {
                self.check_light(g, words);
            }
            return false;
        }
        self.record(out, g, words, 0);
        crate::fault::descriptor(BINDING_RECORDS, g, Some(buffer.handle));
        let mut described = 0;
        if self.buffer_set.is_some() {
            let info = crate::buffer_views::describe(buffer, offset, u64::from(size));
            if info.is_some() {
                described = DESCRIBED;
            }
            if info.is_some() || place & DESCRIBED != 0 {
                out.buffers.push((g, info));
            }
        }
        light.place.store(address | described, Ordering::Relaxed);
        light.key.store(key, Ordering::Relaxed);
        count(1);
        true
    }

    /// What shaders have at the slots `from..to`, and what is kept of them here.
    #[cfg(test)]
    pub(in crate::direct) fn test_slots(&self, from: u32, to: u32) -> Vec<([u32; 8], u64, u64)> {
        let mapped = self.records.mapping().expect("bindless records").as_ptr().cast::<[u32; 8]>();
        (from..to)
            .map(|g| {
                let light = &self.light.slots[g as usize];
                // SAFETY: a record is 32 bytes, and nobody writes them now.
                let record = unsafe { mapped.add(g as usize).read_volatile() };
                (record, light.key.load(Ordering::Relaxed), light.place.load(Ordering::Relaxed))
            })
            .collect()
    }

    #[cold]
    fn check_light(&self, g: u32, words: [u32; 4]) {
        let mapped = self.records.mapping().expect("bindless records").as_ptr().cast::<[u32; 8]>();
        // SAFETY: a record is 32 bytes, and the caller holds the slot in its table.
        let record = unsafe { mapped.add(g as usize).read_volatile() };
        let bare = |state: &SlotState<_, _, _>| state.bare() && state.buffer.is_none() && !state.described;
        let empty = self.slots.read(g, bare).unwrap_or(true);
        count(4);
        if record[..4] != words || record[4..6] != [0, 0] || !empty {
            count(5);
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
                eprintln!("oldwolf light slot differs | global={g} has={record:x?} wants={words:x?} empty={empty}");
            }
        }
    }

    /// Lets go of the buffers nobody else has, with the card idle and the
    /// tables held alone. What leads into one reads zeros from here on.
    pub(super) fn purge_light(&self, out: &mut Writes, nothing: [u32; 4]) {
        let mut buffers = self.light.buffers.lock().unwrap_or_else(|e| e.into_inner());
        let gone: Vec<Arc<Buffer>> =
            buffers.extract_if(.., |buffer| buffer.is_dead() || Arc::strong_count(buffer) == 1).collect();
        if gone.is_empty() {
            return;
        }
        self.light.turn.fetch_add(1, Ordering::Release);
        for g in 0..self.light.slots.len() as u32 {
            let light = &self.light.slots[g as usize];
            let address = light.place.load(Ordering::Relaxed) & !DESCRIBED;
            if light.key.load(Ordering::Relaxed) == 0
                || !gone.iter().any(|buffer| (buffer.address..buffer.address + buffer.size).contains(&address))
            {
                continue;
            }
            self.unlight(g);
            if nothing[..2] != [0, 0] {
                self.record(out, g, nothing, 0);
            }
            if let Some(mut slot) = self.slots.existing(g) {
                Self::clear_described(out, &mut slot, g);
            }
        }
        out.retired.extend(gone.into_iter().map(Keep::Buffer));
    }
}
