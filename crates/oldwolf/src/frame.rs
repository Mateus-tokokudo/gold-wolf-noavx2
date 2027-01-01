use std::{
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
    thread,
    time::{Duration, Instant},
};

use crate::com::{self, HResult};

static CLOCK_WAIT_NS: AtomicU64 = AtomicU64::new(0);

/// Cumulative nanoseconds spent sleeping in [`Clock::wait`]. Zero atomic
/// writes on frames that are already past their tick.
pub(crate) fn clock_wait_ns() -> u64 {
    CLOCK_WAIT_NS.load(Relaxed)
}

const DEFAULT_INTERVAL: Duration = Duration::from_nanos(16_666_667);

/// `VICTORY_FRAME_INTERVAL_MS` (the launcher's fps lock): our clock ticks at
/// it in place of the title's interval, 0 = no wait. The title's own rate is
/// patched to match at load (`title::frame_rate`).
fn asked_interval() -> Option<Duration> {
    static ASKED: OnceLock<Option<Duration>> = OnceLock::new();
    *ASKED.get_or_init(|| {
        victory_loader::frame_rate::asked_interval_ms().map(|ms| Duration::from_secs_f64(ms / 1000.0))
    })
}
const ORIGIN: u32 = 0;
const TOKEN_ON_TIMEOUT: u32 = 2;

pub(crate) struct Clock(Mutex<State>);

struct State {
    start: Instant,
    interval: Duration,
    events: [Event; 3],
    token: u64,
}

#[derive(Clone, Copy, Default)]
struct Event {
    offset: Duration,
    next: u64,
}

impl Clock {
    pub(crate) fn new() -> Self {
        Self(Mutex::new(State {
            start: Instant::now(),
            interval: asked_interval().unwrap_or(DEFAULT_INTERVAL),
            events: [Event::default(); 3],
            token: 0,
        }))
    }

    pub(crate) fn set_interval(&self, micros: u32) {
        let mut state = self.0.lock().unwrap_or_else(|e| e.into_inner());
        state.interval = match (asked_interval(), micros) {
            (Some(asked), _) => asked,
            (None, 0) => DEFAULT_INTERVAL,
            (None, _) => Duration::from_micros(u64::from(micros)),
        };
        state.start = Instant::now();
        for event in &mut state.events {
            event.next = 0;
        }
    }

    pub(crate) fn schedule(&self, kind: u32, offset_us: u32) -> HResult {
        let mut state = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let Some(event) = state.events.get_mut(kind as usize) else {
            return com::INVALID_ARGUMENT;
        };
        event.offset = Duration::from_micros(u64::from(offset_us));
        com::OK
    }

    pub(crate) fn wait(&self, kind: u32, timeout: u32, flags: u32) -> (HResult, Option<u64>) {
        let mut state = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let Some(&event) = state.events.get(kind as usize) else {
            return (com::INVALID_ARGUMENT, None);
        };
        // No wait asked for: every frame event fires at once.
        if state.interval.is_zero() {
            let token = (kind == ORIGIN).then(|| {
                state.token += 1;
                state.token
            });
            return (com::OK, token);
        }
        let now = Instant::now();
        let base = state.start + event.offset;
        let elapsed = now.saturating_duration_since(base).as_nanos();
        let interval = state.interval.as_nanos();
        // Keep the newest elapsed event available to a late consumer.
        let tick = (elapsed / interval).max(u128::from(event.next)) as u64;
        let at = base + Duration::from_nanos((u128::from(tick) * interval) as u64);
        let timeout = if timeout == u32::MAX {
            None
        } else {
            Some(Duration::from_millis(u64::from(timeout)))
        };
        let wait = if timeout.is_some_and(|limit| at.saturating_duration_since(now) > limit) {
            None
        } else {
            state.events[kind as usize].next = tick + 1;
            Some(at)
        };
        drop(state);
        if let Some(at) = wait {
            let delay = at.saturating_duration_since(Instant::now());
            if !delay.is_zero() {
                let slept_from = Instant::now();
                thread::sleep(delay);
                CLOCK_WAIT_NS.fetch_add(slept_from.elapsed().as_nanos() as u64, Relaxed);
            }
        } else if let Some(limit) = timeout
            && !limit.is_zero()
        {
            let slept_from = Instant::now();
            thread::sleep(limit);
            CLOCK_WAIT_NS.fetch_add(slept_from.elapsed().as_nanos() as u64, Relaxed);
        }
        let result = if wait.is_some() { com::OK } else { com::FALSE };
        let token = if kind == ORIGIN && (result == com::OK || flags & TOKEN_ON_TIMEOUT != 0) {
            let mut state = self.0.lock().unwrap_or_else(|e| e.into_inner());
            state.token += 1;
            Some(state.token)
        } else {
            None
        };
        (result, token)
    }
}
