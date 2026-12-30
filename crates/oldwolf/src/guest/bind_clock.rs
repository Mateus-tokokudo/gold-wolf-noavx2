//! How long the card's side of a bind takes (`BIND_CLOCK`).
//!
//! Every batch behind a bind waits for its signal. Windows makes the bind on a
//! thread of its own, piece by piece, each a walk through the list of all pieces
//! of the buffer: our call into the driver does not show that time. So a thread
//! of ours waits for each bind and notes when it was done.

use std::{sync::mpsc, time::Instant};

use super::*;

struct Sent {
    gpu: Arc<Gpu>,
    done: (ash::vk::Semaphore, u64),
    /// What the bind itself had to wait for.
    after: Vec<(ash::vk::Semaphore, u64)>,
    at: Instant,
    pieces: u64,
}

/// Binds timed, ns from when each could begin to its signal, the longest, their
/// pieces; how many had something to wait for, and ns they stood for it. Of the
/// main queue, and of new pages beside it.
pub(crate) static TIMED: [[AtomicU64; 6]; 2] = [const { [const { AtomicU64::new(0) }; 6] }; 2];

fn wait(gpu: &Gpu, (semaphore, value): (ash::vk::Semaphore, u64)) -> bool {
    let (semaphores, values) = ([semaphore], [value]);
    let info = ash::vk::SemaphoreWaitInfo::default().semaphores(&semaphores).values(&values);
    // SAFETY: timelines of this device that are never destroyed while it lives,
    // and `gpu` keeps it.
    unsafe { gpu.device.wait_semaphores(&info, 5_000_000_000) }.is_ok()
}

fn watch(binds: &mpsc::Receiver<Sent>, queue: usize) {
    let timed = &TIMED[queue];
    let mut before: Option<Instant> = None;
    while let Ok(bind) = binds.recv() {
        // One after the other: it cannot begin while the last one is made.
        let mut from = before.map_or(bind.at, |before| before.max(bind.at));
        let stood = !bind.after.is_empty();
        if stood {
            if !bind.after.iter().all(|&after| wait(&bind.gpu, after)) {
                continue;
            }
            from = from.max(Instant::now());
            timed[4].fetch_add(1, Ordering::Relaxed);
            timed[5].fetch_add((from - bind.at).as_nanos() as u64, Ordering::Relaxed);
            if queue == 0 {
                crate::long_frames::bind_stood((from - bind.at).as_nanos() as u64);
            }
        }
        if !wait(&bind.gpu, bind.done) {
            continue;
        }
        let now = Instant::now();
        let took = now.saturating_duration_since(from).as_nanos() as u64;
        timed[0].fetch_add(1, Ordering::Relaxed);
        timed[1].fetch_add(took, Ordering::Relaxed);
        timed[2].fetch_max(took, Ordering::Relaxed);
        timed[3].fetch_add(bind.pieces, Ordering::Relaxed);
        if queue == 0 {
            crate::long_frames::bind_done(took);
        }
        before = Some(now);
    }
}

/// A bind went to the driver, on the main `queue` (0) or beside it (1).
pub(super) fn sent(
    queue: usize, gpu: &Arc<Gpu>, done: (ash::vk::Semaphore, u64), after: impl Iterator<Item = (ash::vk::Semaphore, u64)>,
    at: Instant, pieces: usize,
) {
    if !crate::live::on(crate::live::Id::BindClock) {
        return;
    }
    static TO: [OnceLock<Option<mpsc::Sender<Sent>>>; 2] = [const { OnceLock::new() }; 2];
    let to = TO[queue].get_or_init(|| {
        let (to, binds) = mpsc::channel();
        let thread = std::thread::Builder::new().name("oldwolf-bind-clock".into()).spawn(move || {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST};
            // SAFETY: this thread, which only notes the time. Late to wake, it would note too much.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) };
            watch(&binds, queue);
        });
        thread.is_ok().then_some(to)
    });
    if let Some(to) = to {
        let _ = to.send(Sent { gpu: gpu.clone(), done, after: after.collect(), at, pieces: pieces as u64 });
    }
}
