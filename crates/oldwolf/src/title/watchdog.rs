//! The title's own watchdog flags. No changes to the Vulkan fence deadline.

use std::{
    sync::{
        Arc, Condvar, Mutex, OnceLock,
        atomic::{AtomicU8, AtomicUsize, Ordering::Relaxed},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use victory_loader::LoadedImage;

const KEEP_ALIVE: usize = 0x71b_6330;
const QUIT: usize = 0x71b_6340;
const FLAG_TEST: usize = 0x221_5ab8;
const HEARTRATE_TEST: usize = 0x221_5b2f;
const TEST_QUIT: &[u8] = &[0x8a, 0x05, 0x82, 0x08, 0xfa, 0x04, 0xa8, 0x01];
const TEST_KEEP_ALIVE: &[u8] = &[0x8a, 0x0d, 0xfc, 0x07, 0xfa, 0x04, 0xf6, 0xc1, 0x01];

static WAITING: AtomicUsize = AtomicUsize::new(0);
static FENCE_WAITS: Mutex<(usize, Option<Instant>)> = Mutex::new((0, None));
static FEEDS: OnceLock<(bool, bool)> = OnceLock::new();

enum Pending {
    Pipeline,
    Fence,
}

pub(crate) struct Wait(Option<Pending>);

impl Wait {
    pub(crate) fn pipeline() -> Self {
        if FEEDS.get().is_some_and(|settings| settings.0) {
            WAITING.fetch_add(1, Relaxed);
            Self(Some(Pending::Pipeline))
        } else {
            Self(None)
        }
    }

    pub(crate) fn fence() -> Self {
        if FEEDS.get().is_some_and(|settings| settings.1) {
            let mut active = FENCE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
            active.0 += 1;
            active.1.get_or_insert_with(Instant::now);
            Self(Some(Pending::Fence))
        } else {
            Self(None)
        }
    }
}

impl Drop for Wait {
    fn drop(&mut self) {
        match self.0 {
            Some(Pending::Pipeline) => {
                WAITING.fetch_sub(1, Relaxed);
            }
            Some(Pending::Fence) => {
                let mut active = FENCE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
                active.0 -= 1;
                if active.0 == 0 {
                    active.1 = None;
                }
            }
            None => {}
        }
    }
}

pub(super) struct Worker {
    stop: Arc<(Mutex<bool>, Condvar)>,
    thread: Option<JoinHandle<()>>,
}

impl Worker {
    pub(super) fn start(
        image: Arc<LoadedImage>,
        build: Option<&victory_game::KnownBuild>,
    ) -> Option<Self> {
        let disable = std::env::var_os("OLDWOLF_NO_WATCHDOG")
            .or_else(|| std::env::var_os("VICTORY_NO_WATCHDOG"))
            .is_none_or(|value| value != "0");
        let boot_secs = std::env::var("OLDWOLF_BOOT_WATCHDOG_S")
            .ok()
            .or_else(|| std::env::var("VICTORY_BOOT_WATCHDOG_S").ok())
            .and_then(|value| value.parse::<u64>().ok())
            .unwrap_or(300);
        let pipeline = std::env::var_os("OLDWOLF_PIPELINE_WATCHDOG").map_or_else(
            || std::env::var_os("OLDWOLF_WAIT_PIPELINES").is_none_or(|v| v != "0"),
            |v| v != "0",
        );
        let fence = std::env::var_os("OLDWOLF_FENCE_WATCHDOG").is_none_or(|v| v != "0");
        if !disable && boot_secs == 0 && !pipeline && !fence {
            return None;
        }

        let size = image.info().size_of_image as usize;
        let base = image.base();
        let matches = |rva: usize, expected: &[u8]| {
            rva.checked_add(expected.len()).is_some_and(|end| end <= size)
                // SAFETY: these are readable .text sites of the supported mapped image.
                && unsafe { std::slice::from_raw_parts((base + rva) as *const u8, expected.len()) } == expected
        };
        if build.is_none_or(|b| {
            b.blake3 != "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93"
        }) || QUIT >= size
            || !matches(FLAG_TEST, TEST_QUIT)
            || !matches(HEARTRATE_TEST, TEST_KEEP_ALIVE)
        {
            eprintln!("oldwolf title watchdog controls unavailable for this image");
            return None;
        }

        if disable || boot_secs != 0 {
            let flag = if disable { QUIT } else { KEEP_ALIVE };
            // SAFETY: the known image and verified flag references identify a writable byte.
            unsafe { AtomicU8::from_ptr((base + flag) as *mut u8) }.fetch_or(1, Relaxed);
        }

        let stop = Arc::new((Mutex::new(false), Condvar::new()));
        let signal = stop.clone();
        let thread = thread::Builder::new()
            .name("oldwolf-title-watchdog".into())
            .spawn(move || {
                // The Arc keeps the verified title image in memory until this
                // worker has finished touching its two single-byte .data flags.
                let base = image.base();
                let start = Instant::now();
                let (lock, event) = &*signal;
                let mut stopped = lock.lock().unwrap_or_else(|e| e.into_inner());
                while !*stopped {
                    let feed_fence = !disable
                        && fence
                        && FENCE_WAITS
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .1
                            .is_some_and(|since| since.elapsed() >= Duration::from_secs(2));
                    let flag = if disable {
                        Some(QUIT)
                    } else if start.elapsed().as_secs() < boot_secs
                        || (pipeline && WAITING.load(Relaxed) != 0)
                        || feed_fence
                    {
                        Some(KEEP_ALIVE)
                    } else {
                        None
                    };
                    if let Some(flag) = flag {
                        // SAFETY: the build and exact instructions identify the
                        // writable byte. Use a byte RMW to leave the other bits alone.
                        unsafe { AtomicU8::from_ptr((base + flag) as *mut u8) }
                            .fetch_or(1, Relaxed);
                    }
                    (stopped, _) = event
                        .wait_timeout(stopped, Duration::from_millis(250))
                        .unwrap_or_else(|e| e.into_inner());
                }
            })
            .inspect_err(|e| eprintln!("oldwolf title watchdog worker failed | {e}"))
            .ok()?;
        let _ = FEEDS.set((pipeline && !disable, fence && !disable));
        println!(
            "oldwolf title watchdog | disabled={disable} boot_s={boot_secs} pipeline_feed={pipeline} fence_feed={fence}"
        );
        Some(Self {
            stop,
            thread: Some(thread),
        })
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let (lock, event) = &*self.stop;
        *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
        event.notify_one();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
