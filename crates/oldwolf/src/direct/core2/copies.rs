//! Copies into new textures, recorded by a thread of their own
//! (`COPIES_ASIDE`).
//!
//! The submit thread gave the textures that shaders had asked for their image
//! and recorded the copies, in front of the work that came next: 100 to 400 of
//! them a frame while the title drives through its city, 17 ms of that thread,
//! and the card had nothing to do for 22 (core2-161). It had to be there,
//! because the slot of such a texture was written at once.
//!
//! With `SLOTS_HOLD` a slot shows what it did until the copy is through, so
//! nothing waits for these copies. They go into command buffers here, and the
//! submit thread puts those in front of the next group as they are.

use std::{
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use anyhow::{Context, Result};
use ash::vk;

use super::{
    Pad, Shared, bindless, lock,
    record::full_barrier,
    refresh::{Refreshed, Refresher},
};

/// It needs the slots to wait: the card may be a frame behind.
pub(super) fn on() -> bool {
    crate::live::on(crate::live::Id::CopiesAside) && crate::live::on(crate::live::Id::SlotsHold)
}

/// Since the start: command buffers, textures in them, nanoseconds of the
/// thread, and those from the end of one until the submit thread took it.
pub(super) static WORK: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Command buffers that wait to be taken. The submit thread takes them all with
/// each group, so there are more only when nothing goes to the card.
const AT_MOST: usize = 4;
/// Textures recorded under one hold of the title's mappings: who changes them
/// waits that long.
const AT_ONCE: usize = 16;
/// How often it looks for work without being told.
const NAP: Duration = Duration::from_millis(4);

/// Recorded copies.
pub(super) struct Copies {
    pub(super) cmd: vk::CommandBuffer,
    pub(super) kept: Vec<Refreshed>,
    made: Instant,
}

#[derive(Default)]
pub(super) struct Ready {
    list: Mutex<Vec<Copies>>,
    news: Condvar,
}

impl Ready {
    /// There are textures to copy, or a place for them.
    pub(super) fn wake(&self) {
        self.news.notify_one();
    }

    pub(super) fn take(&self) -> Vec<Copies> {
        let list = std::mem::take(&mut *lock(&self.list));
        if !list.is_empty() {
            let waited: Duration = list.iter().map(|copies| copies.made.elapsed()).sum();
            WORK[3].fetch_add(waited.as_nanos() as u64, Ordering::Relaxed);
            self.wake();
        }
        list
    }
}

pub(super) fn run(shared: &Arc<Shared>) {
    let mut refresher = Refresher::new(shared);
    loop {
        {
            let list = lock(&shared.ready.list);
            let idle = !on()
                || list.len() >= AT_MOST
                || shared.owner().removed.load(Ordering::Acquire)
                || lock(&shared.seen).is_empty() && lock(&shared.lazy).is_empty();
            if idle && !shared.stopping() {
                drop(shared.ready.news.wait_timeout(list, NAP).unwrap_or_else(|e| e.into_inner()));
            }
        }
        if shared.stopping() {
            // Not submitted, and nobody will.
            for kept in shared.ready.take().into_iter().flat_map(|copies| copies.kept) {
                kept.give_pad(shared);
            }
            return;
        }
        if !on() || shared.owner().removed.load(Ordering::Acquire) || lock(&shared.ready.list).len() >= AT_MOST {
            continue;
        }
        let started = Instant::now();
        match record(shared, &mut refresher) {
            Ok(None) => {
                // The budget of these milliseconds is used up.
                let list = lock(&shared.ready.list);
                drop(shared.ready.news.wait_timeout(list, NAP).unwrap_or_else(|e| e.into_inner()));
            }
            Ok(Some(copies)) => {
                lock(&shared.ready.list).push(copies);
                WORK[0].fetch_add(1, Ordering::Relaxed);
                WORK[2].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            Err(error) => bindless::note("copies aside failed", format_args!("{error:#}")),
        }
    }
}

fn record(shared: &Arc<Shared>, refresher: &mut Refresher<'_>) -> Result<Option<Copies>> {
    let mut wanted = refresher.lazy(shared, shared.frame.load(Ordering::Acquire), false);
    if wanted.is_empty() {
        return Ok(None);
    }
    let d = &shared.gpu.device;
    let mut pad: Pad = shared.take_pad()?;
    let cmd = pad.open(d)?;
    let mut kept = Vec::new();
    // SAFETY: `cmd` is open, and what it uses is in `kept` until the card is
    // past it.
    unsafe { full_barrier(d, cmd) };
    while !wanted.is_empty() {
        let rest = wanted.split_off(wanted.len().min(AT_ONCE));
        let _mappings = victory_hle::oldwolf_graphics::lock_title_memory();
        let _guard = bindless::RecordingGuard::new();
        let (count, refreshed) = refresher.record(shared, cmd, std::mem::replace(&mut wanted, rest), false);
        shared.stats.refreshed.fetch_add(count as u64, Ordering::Relaxed);
        WORK[1].fetch_add(count as u64, Ordering::Relaxed);
        kept.push(refreshed);
    }
    unsafe {
        full_barrier(d, cmd);
        d.end_command_buffer(cmd).context("end copies aside")?;
    }
    if let Some(last) = kept.last_mut() {
        last.keep_pad(pad);
    }
    Ok(Some(Copies { cmd, kept, made: Instant::now() }))
}
