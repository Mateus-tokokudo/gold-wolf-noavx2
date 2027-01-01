//! Where in the card's buffers the title's addresses are, for who asks for
//! thousands in a row.
//!
//! The title writes about a hundred thousand descriptors anew every frame,
//! most of them buffers, and each names an address. Looking one up takes a
//! lock, two walks through ordered maps and three counters that every other
//! recorder counts as well. The addresses are close together, though: what
//! was found for one holds for all the memory around it that is in the same
//! buffer, until the title maps something.
//!
//! `OLDWOLF_CORE2_FAST_SLOTS=0` looks every one up.

mod table;

use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

use anyhow::Result;

use crate::{
    guest::core_memory::{self, Span},
    memory::Buffer,
};

use super::{Device, held::{Held, Holds}};

/// Spans that are remembered at once, and with `CORE2_SPAN_KEEP`.
const KNOWN: usize = 12;
const KEPT: usize = 32;
/// A span of an earlier segment is let go of when it was not used for this
/// many submits, about two frames.
const STALE: u64 = 40;

/// Segments of a recorder after which it looks for stale ones in its table,
/// some three times a frame.
const SWEEP: u32 = 16;

impl table::Stretch for Span {
    fn reach(&self) -> (u64, u64) {
        Span::reach(self)
    }

    #[inline]
    fn find(&self, address: u64, bytes: u64) -> Option<u64> {
        Span::find(self, address, bytes)
    }

    fn holds(&self) -> bool {
        Span::holds(self)
    }
}

/// Addresses all recorders looked up in the maps, for the log: next to the
/// slots brought up to date it says whether the spans hold.
pub(super) static SEARCHED: AtomicU64 = AtomicU64::new(0);

/// Why they were not in a span that was known: it had made room for another,
/// it went with a mapping or a buffer of ours, or there is no span there. The
/// rest is where the segment had not been before.
pub(super) static MISSED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
const REPLACED: usize = 0;
const RENEWED: usize = 1;
const NO_SPAN: usize = 2;
/// Spans let go of that are remembered to tell.
const GONE: usize = 64;

#[derive(Default)]
pub(super) struct Spans {
    on: bool,
    /// `CORE2_SPAN_KEEP`, for the segment.
    keeps: bool,
    /// Each with whether it is a buffer of ours. Views of title memory do not
    /// ask for those.
    known: Vec<(Span, bool)>,
    /// In place of `known`, with `CORE2_SPAN_TABLE`.
    table: Option<Box<table::Table<Span>>>,
    segments: u32,
    /// The one used last, and the one to be replaced next.
    last: usize,
    oldest: usize,
    /// The mappings and our buffers when they were found.
    epochs: (u64, u64),
    /// The last buffer found that has no span.
    single: Option<Arc<Buffer>>,
    searched: u64,
    missed: [u64; 3],
    /// Where the spans were that this segment had and lost, and why.
    gone: Vec<(u64, u64, usize)>,
}

impl Spans {
    pub(super) fn set(&mut self, on: bool) {
        self.end();
        self.on = on && core_memory::enabled() && crate::copy_backing::enabled();
        self.keeps = self.on && crate::live::on(crate::live::Id::Core2SpanKeep);
        if self.keeps {
            self.known.retain(|(span, _)| span.unused_for() < STALE);
        } else {
            self.known.clear();
        }
        (self.last, self.oldest) = (0, 0);
        if self.keeps && crate::live::on(crate::live::Id::Core2SpanTable) {
            self.known.clear();
            let table = self.table.get_or_insert_default();
            self.segments = self.segments.wrapping_add(1);
            if self.segments.is_multiple_of(SWEEP) {
                table.retain(|span| span.unused_for() < STALE);
            }
        } else {
            self.table = None;
        }
    }

    pub(super) fn on(&self) -> bool {
        self.on
    }

    /// Lets go of the buffers: an import that is held is not taken out.
    /// Those the title's memory is in stay for the next segment, which is
    /// long before one of them is idle enough for that.
    pub(super) fn end(&mut self) {
        if self.keeps {
            self.known.retain(|&(_, own)| !own);
        } else {
            self.known.clear();
        }
        if let Some(table) = &mut self.table {
            table.drop_own();
        }
        self.single = None;
        if self.searched != 0 {
            SEARCHED.fetch_add(std::mem::take(&mut self.searched), Ordering::Relaxed);
            for (all, own) in MISSED.iter().zip(&mut self.missed) {
                all.fetch_add(std::mem::take(own), Ordering::Relaxed);
            }
            self.gone.clear();
        }
    }

    /// What was found another way.
    pub(super) fn single(&mut self, (buffer, offset): (Arc<Buffer>, u64)) -> (&Arc<Buffer>, u64) {
        (self.single.insert(buffer), offset)
    }

    /// Where `[address, address + bytes)` is in the buffer of a span known by
    /// now, which [`Self::buffer`] gives.
    #[inline]
    pub(super) fn find(&mut self, address: u64, bytes: u64, ours: bool) -> Option<u64> {
        let epochs = (core_memory::epoch(), super::owned_buffers_epoch());
        if let Some(table) = &mut self.table {
            if self.epochs.1 != epochs.1 {
                table.retain(|_| false);
            }
            self.epochs = epochs;
            let found = table.find(address, bytes, ours, epochs.0);
            if found.is_some() {
                table.last().given(address, bytes);
            }
            return found;
        }
        if self.epochs != epochs {
            self.renew(epochs);
        }
        let holds = |(span, own): &(Span, bool)| if ours || !own { span.find(address, bytes) } else { None };
        let mut found = self.known.get(self.last).and_then(holds);
        if found.is_none()
            && let Some((at, offset)) = self.known.iter().enumerate().find_map(|(at, known)| Some((at, holds(known)?)))
        {
            self.last = at;
            found = Some(offset);
        }
        if found.is_some() {
            self.known[self.last].0.given(address, bytes);
        }
        found
    }

    /// The buffer of the last thing [`Self::find`] found.
    #[inline]
    pub(super) fn buffer(&mut self) -> &Arc<Buffer> {
        if let Some(table) = &mut self.table {
            return table.last().used();
        }
        self.known[self.last].0.used()
    }

    /// [`Self::find`] and [`Self::buffer`], where the card's address of it stays
    /// the same ([`Span::steady`]).
    #[inline]
    pub(super) fn steady(&mut self, address: u64, bytes: u64, ours: bool) -> Option<(&Arc<Buffer>, u64)> {
        let offset = self.find(address, bytes, ours)?;
        let steady = match &mut self.table {
            Some(table) => table.last().steady(),
            None => self.known[self.last].0.steady(),
        };
        steady.then(|| (self.buffer(), offset))
    }

    /// Resolves a read-only root CBV in core memory without touching the global
    /// view maps or live-resource locks when the span is already known. Marks up
    /// to the 64 KiB hardware CBV read window on the span's region.
    #[inline]
    pub(in crate::direct) fn find_cbv_root(&mut self, address: u64) -> Option<(&Arc<Buffer>, u64, u64)> {
        let offset = self.find(address, 4, false)?;
        let (cbv_bytes, ok) = match &mut self.table {
            Some(table) => {
                let span = table.last();
                let (_, end) = span.reach();
                let bytes = end.saturating_sub(address).min(65536);
                if bytes > 4 {
                    span.given(address, bytes);
                }
                let buf = span.used();
                (bytes, buf.copy_id == 0 && buf.direct_guest.is_none() && !buf.is_dead())
            }
            None => {
                let span = &mut self.known[self.last].0;
                let (_, end) = span.reach();
                let bytes = end.saturating_sub(address).min(65536);
                if bytes > 4 {
                    span.given(address, bytes);
                }
                let buf = span.used();
                (bytes, buf.copy_id == 0 && buf.direct_guest.is_none() && !buf.is_dead())
            }
        };
        ok.then(|| (self.buffer(), offset, cbv_bytes))
    }

    /// Resolves any read-only root CBV or SRV (core-memory import or device-owned
    /// buffer) through the recorder's per-thread `Spans` table without taking
    /// global `device.buffers` or `ViewMap` locks (`ROOT_SPANS_RO`).
    #[inline]
    pub(in crate::direct) fn find_ro_root(&mut self, address: u64, is_cbv: bool) -> Option<(&Arc<Buffer>, u64, u64, bool)> {
        let offset = self.find(address, 4, true)?;
        let (bytes, own, ok) = match &mut self.table {
            Some(table) => {
                let (span, own) = table.last_with_own();
                let (_, end) = span.reach();
                let bytes = if own {
                    0
                } else if is_cbv {
                    end.saturating_sub(address).min(65536)
                } else {
                    end.saturating_sub(address)
                };
                if !own && bytes > 4 {
                    span.given(address, bytes);
                }
                let buf = span.used();
                (bytes, own, buf.copy_id == 0 && buf.direct_guest.is_none() && !buf.is_dead())
            }
            None => {
                let (span, own) = &mut self.known[self.last];
                let own = *own;
                let (_, end) = span.reach();
                let bytes = if own {
                    0
                } else if is_cbv {
                    end.saturating_sub(address).min(65536)
                } else {
                    end.saturating_sub(address)
                };
                if !own && bytes > 4 {
                    span.given(address, bytes);
                }
                let buf = span.used();
                (bytes, own, buf.copy_id == 0 && buf.direct_guest.is_none() && !buf.is_dead())
            }
        };
        ok.then(|| (self.buffer(), offset, bytes, own))
    }

    /// The buffer that `[address, address + bytes)` is in, and where. `ours`:
    /// whether it may be the address of a buffer of ours.
    #[inline]
    pub(super) fn at(
        &mut self,
        device: &Device,
        address: u64,
        bytes: u64,
        ours: bool,
        owner: &'static str,
    ) -> Result<(&Arc<Buffer>, u64)> {
        match self.find(address, bytes, ours) {
            Some(offset) => Ok((self.buffer(), offset)),
            None => self.search(device, address, bytes, ours, owner),
        }
    }

    /// Something was mapped, or a buffer of ours came or went. The title does
    /// that all through a frame, seldom where it reads.
    #[cold]
    fn renew(&mut self, epochs: (u64, u64)) {
        for (span, _) in &self.known {
            let (start, end) = span.reach();
            if self.gone.len() < GONE {
                self.gone.push((start, end, RENEWED));
            }
        }
        if self.epochs.1 != epochs.1 || !(self.keeps || crate::live::on(crate::live::Id::RootRangeEpoch)) {
            self.known.clear();
        } else {
            self.known.retain(|(span, _)| span.holds());
        }
        (self.last, self.oldest) = (0, 0);
        self.epochs = epochs;
    }

    #[cold]
    fn search(
        &mut self,
        device: &Device,
        address: u64,
        bytes: u64,
        ours: bool,
        owner: &'static str,
    ) -> Result<(&Arc<Buffer>, u64)> {
        self.searched += 1;
        if self.on
            && crate::live::on(crate::live::Id::Core2SpanFirst)
            && let Some((span, own)) = around(device, address, bytes, ours, None, self.table.is_some())
            && let Some(offset) = span.find(address, bytes)
        {
            span.given(address, bytes);
            return Ok((self.keep(address, span, own), offset));
        }
        let (buffer, offset) = if ours {
            device.buffer_at_for(address, bytes, owner)?
        } else {
            crate::guest::buffer_at_for(&device.gpu, address, bytes, owner)?
        };
        // The mappings may have changed since the buffer was found.
        if self.on
            && let Some((mut span, own)) = around(device, address, bytes, ours, Some(&buffer), self.table.is_some())
            && span.find(address, bytes) == Some(offset)
            && Arc::ptr_eq(span.used(), &buffer)
        {
            return Ok((self.keep(address, span, own), offset));
        }
        self.missed[NO_SPAN] += 1;
        static SAID: AtomicU64 = AtomicU64::new(0);
        let said = SAID.fetch_add(1, Ordering::Relaxed);
        if said.is_power_of_two() {
            let span = around(device, address, bytes, ours, None, true).map(|(span, own)| (span.reach(), own));
            eprintln!(
                "oldwolf no span | n={said} at={address:#x}+{bytes:#x} ours={ours} owner={owner} buffer={:#x}+{offset:#x} of {:#x} copy_id={} span={span:x?}",
                buffer.address, buffer.size, buffer.copy_id,
            );
        }
        Ok(self.single((buffer, offset)))
    }

    /// Remembers the span that `address` was just found in.
    fn keep(&mut self, address: u64, span: Span, own: bool) -> &Arc<Buffer> {
        if let Some(table) = &mut self.table {
            self.missed[REPLACED] += u64::from(table.keep(address, span, own, self.epochs.0));
            return table.last().used();
        }
        if let Some(&(.., why)) = self.gone.iter().rev().find(|(start, end, _)| (*start..*end).contains(&address)) {
            self.missed[why] += 1;
        }
        let room = if self.keeps { KEPT } else { KNOWN };
        if self.known.len() < room {
            self.last = self.known.len();
            self.known.push((span, own));
        } else {
            self.last = self.oldest;
            self.oldest = (self.oldest + 1) % room;
            let (old, _) = std::mem::replace(&mut self.known[self.last], (span, own));
            if self.gone.len() < GONE {
                let (start, end) = old.reach();
                self.gone.push((start, end, REPLACED));
            }
        }
        self.known[self.last].0.used()
    }
}

/// Small per-list cache for `Device::buffer_at_for` (vertex/index views).
///
/// Invalidated via the same `(core_memory::epoch(), super::owned_buffers_epoch())`
/// pair as [`Spans`]:
/// - When `owned_buffers_epoch()` changes (an owned buffer was created or
///   replaced), all cached entries are cleared because owned buffers take
///   precedence over title memory and may shadow or unshadow any cached span.
/// - When `core_memory::epoch()` changes (a title view was mapped, unmapped,
///   or freed), every cached non-owned span is checked via [`Span::holds`] and
///   dropped if its range overlapped any mapping change.
/// - Cleared on `ListState::close` and `reset_list` so closed lists never
///   retain `Arc<Buffer>` references.
#[derive(Default)]
pub(super) struct ListBufferCache {
    known: Vec<(Span, bool)>,
    last: usize,
    oldest: usize,
    epochs: (u64, u64),
}

impl ListBufferCache {
    pub(super) fn clear(&mut self) {
        self.known.clear();
        self.last = 0;
        self.oldest = 0;
    }

    fn sync_epochs(&mut self, epochs: (u64, u64)) {
        if self.epochs != epochs {
            if self.epochs.1 != epochs.1 {
                self.known.clear();
            } else {
                self.known.retain_mut(|(span, own)| (*own || span.holds()) && !span.used().is_dead());
            }
            self.last = 0;
            self.oldest = 0;
            self.epochs = epochs;
        }
    }

    pub(super) fn lookup(
        &mut self,
        device: &Device,
        holds: &Holds,
        address: u64,
        bytes: u64,
        owner: &'static str,
    ) -> Result<(Held<Arc<Buffer>>, u64)> {
        let epochs = (core_memory::epoch(), super::owned_buffers_epoch());
        self.sync_epochs(epochs);
        if let Some((span, _)) = self.known.get_mut(self.last)
            && !span.used().is_dead()
            && let Some(offset) = span.find(address, bytes)
        {
            span.given(address, bytes);
            return Ok((holds.of(span.used()), offset));
        }
        if let Some((at, offset)) = self
            .known
            .iter_mut()
            .enumerate()
            .find_map(|(at, (span, _))| (!span.used().is_dead()).then(|| span.find(address, bytes)).flatten().map(|o| (at, o)))
        {
            self.last = at;
            self.known[at].0.given(address, bytes);
            return Ok((holds.of(self.known[at].0.used()), offset));
        }
        let (buffer, offset) = device.buffer_at_for(address, bytes, owner)?;
        if let Some((mut span, own)) = around(device, address, bytes, true, Some(&buffer), false)
            && span.find(address, bytes) == Some(offset)
            && Arc::ptr_eq(span.used(), &buffer)
            && (core_memory::epoch(), super::owned_buffers_epoch()) == epochs
        {
            if self.known.len() < KNOWN {
                self.last = self.known.len();
                self.known.push((span, own));
            } else {
                self.last = self.oldest;
                self.oldest = (self.oldest + 1) % KNOWN;
                self.known[self.last] = (span, own);
            }
        }
        Ok((holds.take_in(buffer), offset))
    }

    /// Retains any owned `Device` buffer covering `address` in `holds` so
    /// deferred draw preparation stays safe if the title releases the COM
    /// resource right after recording.
    #[inline]
    pub(in crate::direct) fn retain_if_owned(&mut self, device: &Device, holds: &Holds, address: u64) {
        if address == 0 || !device.may_be_owned_buffer(address) {
            return;
        }
        let epochs = (core_memory::epoch(), super::owned_buffers_epoch());
        self.sync_epochs(epochs);
        if let Some((span, own)) = self.known.get(self.last)
            && !span.used_ref().is_dead()
            && span.find(address, 1).is_some()
        {
            if *own {
                let _ = holds.of(self.known[self.last].0.used());
            }
            return;
        }
        if let Some((at, own)) = self
            .known
            .iter()
            .enumerate()
            .find_map(|(at, (span, own))| (!span.used_ref().is_dead() && span.find(address, 1).is_some()).then_some((at, *own)))
        {
            self.last = at;
            if own {
                let _ = holds.of(self.known[at].0.used());
            }
            return;
        }
        if let Some(buffer) = device.owned_buffer_at(address) {
            let span = Span::whole(buffer.address, buffer.clone());
            self.push_span(span, true);
            let _ = holds.take_in(buffer);
        } else if let Some((span, false)) = around(device, address, 1, false, None, false)
            && (core_memory::epoch(), super::owned_buffers_epoch()) == epochs
        {
            self.push_span(span, false);
        }
    }

    fn push_span(&mut self, span: Span, own: bool) {
        if self.known.len() < KNOWN {
            self.last = self.known.len();
            self.known.push((span, own));
        } else {
            self.last = self.oldest;
            self.oldest = (self.oldest + 1) % KNOWN;
            self.known[self.last] = (span, own);
        }
    }
}

/// The span around `[address, address + bytes)`, which was `found` in a
/// buffer if somebody looked, and whether that is one of ours. Those come
/// first, so title memory ends where one begins.
fn around(
    device: &Device,
    address: u64,
    bytes: u64,
    ours: bool,
    found: Option<&Arc<Buffer>>,
    wide: bool,
) -> Option<(Span, bool)> {
    let (mut from, mut to) = (0, u64::MAX);
    {
        let buffers = device.buffers.read().unwrap_or_else(|e| e.into_inner());
        if let Some((&base, own)) = buffers.range(..=address).next_back() {
            let own = own.upgrade();
            let there = own.as_ref().filter(|own| match found {
                Some(found) => Arc::ptr_eq(own, found),
                None => (address - base).checked_add(bytes).is_some_and(|end| end <= own.size),
            });
            if let Some(own) = there.filter(|_| ours) {
                return Some((Span::whole(base, own.clone()), true));
            }
            from = base + own.map_or(0, |own| own.size);
        }
        if let Some((&base, _)) = buffers.range(address..).find(|&(&base, _)| base > address) {
            to = base;
        }
    }
    Some((core_memory::span(address, bytes, wide)?.within(from, to)?, false))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        com::This,
        direct::{
            Resource,
            record_bench::{make_bench_device, make_buf},
        },
        guest::core_memory::tests::{FORCE, SERIAL, TestSection},
    };

    /// Whatever is asked before, the answer is the one of the maps, also
    /// right after the title maps something else or a buffer comes or goes.
    #[test]
    fn gpu_spans_answer_as_the_maps_do() -> Result<()> {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        FORCE.with(|force| force.set(true));
        const PAGE: usize = 64 << 10;
        const SIZE: usize = 64 * PAGE;
        const AT: usize = 0x7b20_0000_0000;
        let device = make_bench_device();
        let sections = [TestSection::new(SIZE)?, TestSection::new(SIZE)?];
        for section in &sections {
            core_memory::section_opened(section.handle, SIZE as u64, true);
        }
        let map = |page: usize, pages: usize, section: usize, offset: usize| {
            core_memory::view_mapped(AT + page * PAGE, pages * PAGE, sections[section].handle, (offset * PAGE) as u64);
        };
        let region = 32;
        core_memory::reserved(AT + region * PAGE, 32 * PAGE);
        map(0, 8, 0, 0);
        map(8, 8, 1, 8);
        map(region, 20, 0, 16);
        map(region + 20, 4, 1, 16);
        let address = |buffer: &crate::com::Ref<Resource>| unsafe {
            crate::direct::gpu_address((&**buffer as *const Resource).cast_mut().cast::<std::ffi::c_void>() as This)
        };
        let mut own: Vec<_> = (0..6).map(|n| make_buf(&device, 4096 << n)).collect();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut below = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) % n
        };
        let mut spans = Spans::default();
        spans.set(true);
        assert!(spans.on(), "needs OLDWOLF_COPY_BACKING=1");
        let (mut asked, mut found) = (0u64, 0u64);
        for round in 0..60_000 {
            // Half of it with the span looked for first.
            crate::live::set_for_test(crate::live::Id::Core2SpanFirst, i64::from(round / 1000 % 2));
            crate::live::set_for_test(crate::live::Id::Core2SpanKeep, i64::from(round / 2000 % 2));
            crate::live::set_for_test(crate::live::Id::Core2SpanTable, i64::from(round / 4000 % 2));
            match below(400) {
                // The title moves four pages of the region to somewhere else.
                0 => {
                    let page = region + 4 * below(5) as usize;
                    core_memory::view_unmapping(AT + page * PAGE, 4 * PAGE);
                    map(page, 4, below(2) as usize, below(60) as usize);
                }
                1 => {
                    let at = below(own.len() as u64) as usize;
                    own[at] = make_buf(&device, 4096 << below(6));
                }
                2 => spans.set(true),
                _ => {}
            }
            let ours = below(3) != 0;
            let most = [64, 4096, 3 * PAGE as u64][below(3) as usize];
            let bytes = 1 + below(most);
            let at = if below(3) == 0 {
                address(&own[below(own.len() as u64) as usize]) + below(8192)
            } else {
                AT as u64 + below(64 * PAGE as u64)
            };
            let truth = if ours {
                device.buffer_at_for(at, bytes, "test")
            } else {
                crate::guest::buffer_at_for(&device.gpu, at, bytes, "test")
            };
            // What is not mapped goes on to the copies, which are not at issue here.
            let Some((buffer, offset)) = truth.ok().filter(|(buffer, _)| buffer.copy_id == 0) else { continue };
            let (seen, place) = spans.at(&device, at, bytes, ours, "test")?;
            assert!(Arc::ptr_eq(seen, &buffer), "round {round}: another buffer at {at:#x}+{bytes:#x} ours={ours}");
            assert_eq!(place, offset, "round {round}: {at:#x}+{bytes:#x} ours={ours}");
            asked += 1;
            found += u64::from(spans.searched == 0);
            spans.searched = 0;
        }
        eprintln!("asked={asked} without a search={found}");
        crate::live::set_for_test(crate::live::Id::Core2SpanFirst, 0);
        crate::live::set_for_test(crate::live::Id::Core2SpanKeep, 0);
        crate::live::set_for_test(crate::live::Id::Core2SpanTable, 0);
        assert!(asked > 30_000 && found > asked / 2);
        spans.end();
        drop(own);
        core_memory::view_unmapping(AT, 64 * PAGE);
        core_memory::freeing(AT + region * PAGE, 32 * PAGE);
        core_memory::flush_binds(&device.gpu);
        // SAFETY: test teardown, nothing else on this device.
        unsafe { device.gpu.device.device_wait_idle() }?;
        FORCE.with(|force| force.set(false));
        Ok(())
    }

    #[test]
    fn gpu_list_buffer_cache_matches_buffer_at_for_and_invalidates_on_remap() -> Result<()> {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        FORCE.with(|force| force.set(true));
        const PAGE: usize = 64 << 10;
        const SIZE: usize = 16 * PAGE;
        const AT: usize = 0x7b30_0000_0000;
        let device = make_bench_device();
        let sections = [TestSection::new(SIZE)?, TestSection::new(SIZE)?];
        for section in &sections {
            core_memory::section_opened(section.handle, SIZE as u64, true);
        }
        core_memory::reserved(AT, SIZE);
        core_memory::view_mapped(AT, 8 * PAGE, sections[0].handle, 0);
        let own = make_buf(&device, 64 << 10);
        let own_addr = unsafe {
            crate::direct::gpu_address((&*own as *const Resource).cast_mut().cast::<std::ffi::c_void>() as This)
        };
        let mut cache = ListBufferCache::default();

        // 1. Owned buffer hit matches buffer_at_for.
        let (truth_b, truth_o) = device.buffer_at_for(own_addr + 128, 256, "vb")?;
        let (b1, o1) = cache.lookup(&device, &Holds::default(), own_addr + 128, 256, "vb")?;
        assert!(Arc::ptr_eq(&b1, &truth_b) && o1 == truth_o);
        let (b2, o2) = cache.lookup(&device, &Holds::default(), own_addr + 512, 128, "vb")?;
        assert!(Arc::ptr_eq(&b2, &truth_b) && o2 == truth_o + 384);
        assert_eq!(cache.known.len(), 1);

        // 2. Title memory view hit matches buffer_at_for.
        let addr = AT as u64 + PAGE as u64 + 64;
        let (t_b, t_o) = device.buffer_at_for(addr, 512, "vb")?;
        let (c_b, c_o) = cache.lookup(&device, &Holds::default(), addr, 512, "vb")?;
        assert!(Arc::ptr_eq(&c_b, &t_b) && c_o == t_o);
        assert_eq!(cache.known.len(), 2);

        // 3. Remapping that title range bumps core_memory::epoch() and invalidates the stale span.
        core_memory::view_unmapping(AT + PAGE, PAGE);
        core_memory::view_mapped(AT + PAGE, PAGE, sections[1].handle, 4 * PAGE as u64);
        let (t2_b, t2_o) = device.buffer_at_for(addr, 512, "vb")?;
        let (c2_b, c2_o) = cache.lookup(&device, &Holds::default(), addr, 512, "vb")?;
        assert!(Arc::ptr_eq(&c2_b, &t2_b) && c2_o == t2_o);

        // 4. Adding a new owned buffer bumps owned_buffers_epoch() and clears all entries.
        let _own2 = make_buf(&device, 64 << 10);
        let (c3_b, c3_o) = cache.lookup(&device, &Holds::default(), own_addr + 128, 256, "vb")?;
        assert!(Arc::ptr_eq(&c3_b, &truth_b) && c3_o == truth_o);
        assert_eq!(cache.known.len(), 1);

        // 5. clear() (called on ListState::close / reset_list) releases all buffers.
        cache.clear();
        assert!(cache.known.is_empty());

        drop((_own2, own, b1, b2, truth_b, t_b, c_b, t2_b, c2_b, c3_b));
        core_memory::view_unmapping(AT, 8 * PAGE);
        core_memory::freeing(AT, SIZE);
        core_memory::flush_binds(&device.gpu);
        unsafe { device.gpu.device.device_wait_idle() }?;
        FORCE.with(|force| force.set(false));
        Ok(())
    }

    #[test]
    fn list_buffer_cache_sync_epochs_clears_on_owned_bump_and_clear_resets_state() {
        let mut cache = ListBufferCache::default();
        cache.epochs = (10, 5);
        cache.last = 2;
        cache.oldest = 3;
        // Same epochs: no change.
        cache.sync_epochs((10, 5));
        assert_eq!((cache.last, cache.oldest, cache.epochs), (2, 3, (10, 5)));
        // Owned epoch bump: resets cursors & updates epochs.
        cache.sync_epochs((10, 6));
        assert_eq!((cache.last, cache.oldest, cache.epochs), (0, 0, (10, 6)));
        // Core epoch bump: resets cursors & updates epochs.
        cache.last = 1;
        cache.sync_epochs((11, 6));
        assert_eq!((cache.last, cache.oldest, cache.epochs), (0, 0, (11, 6)));
        cache.clear();
        assert!(cache.known.is_empty());
    }
}
