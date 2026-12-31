//! Whom the title's window thread waits for (`OLDWOLF_WAIT_WHOM`, on without it).
//!
//! The picture stands for as long as that thread waits, and what it waits for is
//! an object of the title that tells nothing. So while a long wait lasts another
//! thread looks where the threads are that run, and who sets the object in the
//! end leaves its calls. Short waits cost nothing but a compare when an object
//! is set. It only looks: nothing waits for it.

use std::{
    fmt::Write as _,
    sync::{
        Mutex, OnceLock, mpsc,
        atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed},
    },
    time::{Duration, Instant},
};

use windows_sys::Win32::{
    Foundation::HANDLE,
    System::{
        Diagnostics::Debug::RtlCaptureStackBackTrace,
        Threading::{GetCurrentThreadId, ReleaseSemaphore, SetEvent},
    },
};
use windows_sys::core::BOOL;

/// Waits longer than this are looked at.
pub(super) const LONG: Duration = Duration::from_millis(250);
/// Of these waits in one run, and between two of them.
const REPORTS: u32 = 40;
const APART: Duration = Duration::from_secs(4);
/// The first ones say where every thread is, not only those that run.
const WHOLE: u32 = 3;
const ROUNDS: usize = 3;
const LOOK: Duration = Duration::from_millis(80);
const DEPTH: usize = 14;

/// The object that the window thread waits for, 0: none. Who sets it says so.
static OBJECT: AtomicUsize = AtomicUsize::new(0);
/// Which wait that is, to see that it is over.
static WAIT: AtomicU64 = AtomicU64::new(0);
static SETTER: Mutex<Option<Setter>> = Mutex::new(None);

struct Setter {
    thread: u32,
    call: &'static str,
    calls: Vec<usize>,
}

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_WAIT_WHOM").is_none_or(|v| v != "0"))
}

fn calls(skip: u32) -> Vec<usize> {
    let mut at = [std::ptr::null_mut(); DEPTH];
    // Windows gives none at all now and then, while a module or a thread starts.
    // SAFETY: writes at most as many as fit.
    let mut look = || unsafe { RtlCaptureStackBackTrace(skip, DEPTH as u32, at.as_mut_ptr(), std::ptr::null_mut()) };
    let n = (0..4).map(|_| look()).find(|&n| n > 0).unwrap_or(0);
    at[..usize::from(n)].iter().map(|p| p.addr()).collect()
}

fn told(calls: &[usize]) -> String {
    let all: Vec<String> = calls.iter().map(|&at| victory_loader::locate(at)).collect();
    all.join(" < ")
}

/// One wait of the window thread that has outlasted its first slice.
pub(super) struct Waiting {
    wait: u64,
    looked: Option<u32>,
}

struct Ask {
    n: u32,
    wait: u64,
    object: usize,
    thread: u32,
    since: Instant,
    calls: Vec<usize>,
}

impl Waiting {
    pub(super) fn on(object: HANDLE) -> Self {
        SETTER.lock().unwrap_or_else(|e| e.into_inner()).take();
        let wait = WAIT.fetch_add(1, Relaxed) + 1;
        OBJECT.store(object.addr(), Relaxed);
        Self { wait, looked: None }
    }

    /// Has somebody look, once, if it has lasted long and few were looked at.
    pub(super) fn lasts(&mut self, since: Instant) {
        static DONE: Mutex<(u32, Option<Instant>)> = Mutex::new((0, None));
        static LOOKER: OnceLock<Option<mpsc::SyncSender<Ask>>> = OnceLock::new();
        if self.looked.is_some() || since.elapsed() < LONG {
            return;
        }
        self.looked = Some(0);
        let n = {
            let mut done = DONE.lock().unwrap_or_else(|e| e.into_inner());
            if !due(done.0, done.1, Instant::now()) {
                return;
            }
            *done = (done.0 + 1, Some(Instant::now()));
            done.0
        };
        let ask = Ask {
            n,
            wait: self.wait,
            object: OBJECT.load(Relaxed),
            // SAFETY: a plain query.
            thread: unsafe { GetCurrentThreadId() },
            since,
            calls: calls(3),
        };
        let looker = LOOKER.get_or_init(|| {
            let (tx, rx) = mpsc::sync_channel::<Ask>(1);
            let run = move || rx.iter().for_each(|ask| look(&ask));
            std::thread::Builder::new().name("oldwolf-whom".into()).spawn(run).ok().map(|_| tx)
        });
        if looker.as_ref().is_some_and(|tx| tx.try_send(ask).is_ok()) {
            self.looked = Some(n);
        }
    }

    pub(super) fn over(self, since: Instant) {
        OBJECT.store(0, Relaxed);
        WAIT.fetch_add(1, Relaxed);
        let Some(n) = self.looked.filter(|&n| n > 0) else { return };
        let setter = SETTER.lock().unwrap_or_else(|e| e.into_inner()).take();
        let ms = since.elapsed().as_millis();
        // The window thread does not wait for the log.
        let say = move || match setter {
            Some(s) => eprintln!(
                "oldwolf waited for | n={n} ms={ms} ended by {} of thread {} \"{}\" | {}",
                s.call, s.thread, victory_loader::thread_name(s.thread), told(&s.calls)
            ),
            None => eprintln!("oldwolf waited for | n={n} ms={ms} ended by nobody we saw"),
        };
        if std::thread::Builder::new().name("oldwolf-whom-end".into()).spawn(say).is_err() {
            // Nothing to say it with.
        }
    }
}

/// Whether one more is looked at, after `done` of them and the last at `last`.
fn due(done: u32, last: Option<Instant>, now: Instant) -> bool {
    done < REPORTS && last.is_none_or(|last| now.saturating_duration_since(last) >= APART)
}

fn look(ask: &Ask) {
    let mut line = format!(
        "oldwolf waits for | n={} ms={} object={:#x} window thread {} | {}",
        ask.n, ask.since.elapsed().as_millis(), ask.object, ask.thread, told(&ask.calls)
    );
    let _ = write!(line, " | {}", crate::direct::unfinished_batch());
    eprintln!("{line}");
    if ask.n <= WHOLE {
        victory_loader::dump_waits("oldwolf waits for", LOOK, DEPTH);
    }
    victory_loader::dump_busy("oldwolf waits for", ROUNDS, LOOK, DEPTH, || WAIT.load(Relaxed) == ask.wait);
}

/// Called with every object that the title sets.
fn sets(object: HANDLE, call: &'static str) {
    if OBJECT.load(Relaxed) != object.addr() || object.is_null() {
        return;
    }
    // SAFETY: a plain query.
    let thread = unsafe { GetCurrentThreadId() };
    if let Ok(mut setter) = SETTER.try_lock() {
        *setter = Some(Setter { thread, call, calls: calls(2) });
    }
}

pub(super) extern "system" fn set_event(event: HANDLE) -> BOOL {
    sets(event, "SetEvent");
    // SAFETY: the title's own call.
    unsafe { SetEvent(event) }
}

pub(super) extern "system" fn release_semaphore(semaphore: HANDLE, count: i32, before: *mut i32) -> BOOL {
    sets(semaphore, "ReleaseSemaphore");
    // SAFETY: the title's own call.
    unsafe { ReleaseSemaphore(semaphore, count, before) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

    #[test]
    fn who_sets_the_object_is_known_and_reports_end() {
        // SAFETY: events of the test's own.
        let (event, other) = unsafe {
            (CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()), CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()))
        };
        let since = Instant::now();
        let mut waiting = Waiting::on(event);
        let (a, b) = (event.addr(), other.addr());
        let setter = std::thread::spawn(move || {
            set_event(b as HANDLE);
            assert!(SETTER.lock().unwrap().is_none(), "another object's");
            set_event(a as HANDLE);
            // SAFETY: a plain query.
            unsafe { GetCurrentThreadId() }
        });
        let setter = setter.join().unwrap();
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, 0, "set all the same");
        {
            let seen = SETTER.lock().unwrap();
            let seen = seen.as_ref().expect("seen");
            assert_eq!((seen.thread, seen.call), (setter, "SetEvent"));
        }
        waiting.lasts(Instant::now());
        assert!(waiting.looked.is_none(), "a short one is not looked at");
        waiting.lasts(since.checked_sub(LONG).unwrap());
        assert_eq!(waiting.looked, Some(1));
        waiting.over(since);
        assert_eq!(OBJECT.load(Relaxed), 0);
        std::thread::sleep(Duration::from_millis(400));

        let now = Instant::now();
        assert!(due(0, None, now) && !due(REPORTS, None, now));
        assert!(!due(1, Some(now), now) && due(1, Some(now), now + APART));
    }
}
