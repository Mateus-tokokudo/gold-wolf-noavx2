//! The loading screen: what it can say, and when it goes.
//!
//! From its start until its first picture the title shows black for a minute
//! or more, while the driver's pipelines are read and the title makes its
//! graphics states. How much there is of both is known only from the last
//! start, so that is kept in a file, and the bar stands where the last start
//! stood at the same count. Without the file there is a counter and no bar.

use std::{
    fs,
    path::{Path, PathBuf},
    sync::{
        Condvar, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
    },
    time::{Duration, Instant},
};

mod bar;
mod window;

const STEPS: usize = 16;
/// Fewer states than this are no start of the title.
const FEWEST_STATES: u64 = 1000;
/// So long without a new state, and the title is busy with something else.
const QUIET_MS: u64 = 3000;
/// So long shaders wait to be compiled before the screen says so.
const BACKLOG_MS: u64 = 1000;

/// How the last start went, in milliseconds since it began.
#[derive(Clone, Debug, PartialEq)]
struct Last {
    /// The driver's pipelines were read.
    read_ms: u64,
    /// Graphics states the title made until its first picture.
    states: u64,
    /// When each sixteenth of them was there.
    at: [u64; STEPS],
    /// The first picture.
    end_ms: u64,
}

impl Last {
    fn of(read_ms: u64, samples: &[(u64, u64)], end_ms: u64) -> Option<Self> {
        let states = samples.last()?.1;
        if states < FEWEST_STATES || end_ms == 0 || read_ms > end_ms {
            return None;
        }
        let mut at = [end_ms; STEPS];
        for (step, at) in at.iter_mut().enumerate() {
            let want = states * (step as u64 + 1);
            let there = samples.iter().find(|(_, made)| made * STEPS as u64 >= want)?.0;
            *at = there.clamp(read_ms, end_ms);
        }
        Some(Self { read_ms, states, at, end_ms })
    }

    fn to_text(&self) -> String {
        let at = self.at.map(|ms| ms.to_string()).join(" ");
        format!("read_ms={}\nstates={}\nat={at}\nend_ms={}\n", self.read_ms, self.states, self.end_ms)
    }

    /// `None` for anything this did not write.
    fn from_text(text: &str) -> Option<Self> {
        let value = |name: &str| text.lines().find_map(|line| line.trim().strip_prefix(name)?.strip_prefix('='));
        let number = |name: &str| value(name)?.trim().parse::<u64>().ok();
        let at: Vec<u64> = value("at")?.split_whitespace().map(|ms| ms.parse().ok()).collect::<Option<_>>()?;
        let last = Self {
            read_ms: number("read_ms")?,
            states: number("states")?,
            at: at.try_into().ok()?,
            end_ms: number("end_ms")?,
        };
        let rising = last.at.iter().try_fold(last.read_ms, |before, &ms| (ms >= before).then_some(ms))?;
        (last.states >= FEWEST_STATES && last.end_ms > 0 && rising <= last.end_ms).then_some(last)
    }

    /// The share of the last start that was over when it had `states`.
    fn share(&self, states: u64) -> f32 {
        let place = states.min(self.states) as f64 / self.states as f64 * STEPS as f64;
        let step = (place as usize).min(STEPS - 1);
        let from = if step == 0 { self.read_ms } else { self.at[step - 1] } as f64;
        let ms = from + (self.at[step] as f64 - from) * (place - step as f64);
        (ms / self.end_ms as f64) as f32
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    /// The driver's pipelines are read from the disk; the count is in bytes.
    Read,
    /// The title makes its graphics states.
    States,
    /// Shaders are compiled: only what no earlier start left behind.
    Compile,
    /// Nothing left to count: the title goes on to its first picture.
    Open,
}

/// What the screen shows at one moment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct View {
    pub(crate) step: Step,
    /// How much of the last start's time was over at this point. `None` when
    /// no earlier start is known.
    pub(crate) part: Option<f32>,
    /// Done, and of how many (0: not known).
    pub(crate) count: [u64; 2],
}

#[derive(Clone, Copy, Default)]
struct Seen {
    ms: u64,
    read: [u64; 2],
    states: u64,
    shaders: [u64; 2],
}

struct Watch {
    last: Option<Last>,
    furthest: f32,
    read_ms: Option<u64>,
    samples: Vec<(u64, u64)>,
    newest: (u64, u64),
    backlog: Option<u64>,
}

impl Watch {
    fn new(last: Option<Last>) -> Self {
        Self { last, furthest: 0.0, read_ms: None, samples: Vec::new(), newest: (0, 0), backlog: None }
    }

    fn look(&mut self, now: Seen) -> View {
        let reading = now.read[0] < now.read[1];
        if !reading && (now.read[1] > 0 || now.states > 0) {
            self.read_ms.get_or_insert(now.ms);
        }
        if now.states > self.newest.1 {
            self.newest = (now.ms, now.states);
            self.samples.push(self.newest);
        }
        let waiting = now.shaders[0] < now.shaders[1];
        let backlog = if waiting { *self.backlog.get_or_insert(now.ms) } else { self.backlog.take().map_or(now.ms, |_| now.ms) };
        let known = self.last.as_ref().map_or(0, |last| last.states);
        let step = if waiting && now.ms - backlog >= BACKLOG_MS {
            Step::Compile
        } else if self.read_ms.is_none() || reading {
            Step::Read
        } else if now.states > 0 && now.ms - self.newest.0 >= QUIET_MS {
            Step::Open
        } else {
            Step::States
        };
        let part = self.last.as_ref().map(|last| {
            let part = if self.read_ms.is_some() {
                last.share(now.states)
            } else {
                let read = now.read[0] as f64 / now.read[1].max(1) as f64;
                (read * last.read_ms as f64 / last.end_ms as f64) as f32
            };
            // The first picture takes the screen away; the bar does not say so before.
            self.furthest = self.furthest.max(part.min(0.99));
            self.furthest
        });
        let count = match step {
            Step::Read => now.read,
            Step::Compile => now.shaders,
            Step::States | Step::Open => [now.states, known.max(if known > 0 { now.states } else { 0 })],
        };
        View { step, part, count }
    }

    fn finish(&self, end_ms: u64) -> Option<Last> {
        Last::of(self.read_ms?, &self.samples, end_ms)
    }
}

struct Screen {
    started: OnceLock<Instant>,
    /// Milliseconds after the start, 0 while it stands.
    gone: AtomicU64,
}

impl Screen {
    const fn new() -> Self {
        Self { started: OnceLock::new(), gone: AtomicU64::new(0) }
    }

    fn ms(&self) -> u64 {
        self.started.get().map_or(0, |at| at.elapsed().as_millis() as u64)
    }

    fn stands(&self) -> bool {
        self.started.get().is_some() && self.gone.load(Relaxed) == 0
    }

    /// The frame about to be shown has `draws` draws. The title's black frames
    /// have one, its own pictures more. Later black frames, between scenes,
    /// do not bring the screen back.
    fn frame(&self, draws: u32) -> bool {
        if draws < 2 || !self.stands() {
            return false;
        }
        self.gone.compare_exchange(0, self.ms().max(1), Relaxed, Relaxed).is_ok()
    }
}

static SCREEN: Screen = Screen::new();
static READ: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static STATES: AtomicU64 = AtomicU64::new(0);
static VIEW: Mutex<Option<View>> = Mutex::new(None);
static CARD: OnceLock<String> = OnceLock::new();
/// Wakes the screen's thread when the screen goes.
static GONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// A run of the title begins. Offline tools and tests never call this.
pub(crate) fn start() {
    if SCREEN.started.set(Instant::now()).is_err() {
        return;
    }
    let path = path();
    let last = path.as_deref().and_then(|path| Last::from_text(&fs::read_to_string(path).ok()?));
    match &last {
        Some(last) => println!(
            "oldwolf loading screen | the last start: read={} ms states={} first picture={} ms",
            last.read_ms, last.states, last.end_ms
        ),
        None => println!("oldwolf loading screen | no earlier start known: a counter, no bar"),
    }
    let _ = std::thread::Builder::new().name("oldwolf-loading".into()).spawn(move || {
        let mut watch = Watch::new(last);
        loop {
            let gone = SCREEN.gone.load(Relaxed);
            let view = watch.look(seen());
            *VIEW.lock().unwrap_or_else(|e| e.into_inner()) = Some(view);
            if gone == 0 {
                std::thread::sleep(Duration::from_millis(100));
                continue;
            }
            let now = watch.finish(gone);
            println!(
                "oldwolf loading screen | gone at {gone} ms, read={:?} ms states={} kept={}",
                watch.read_ms, watch.newest.1, now.is_some()
            );
            if let (Some(now), Some(path)) = (now, path)
                && let Err(error) = keep(&path, &now)
            {
                eprintln!("oldwolf loading screen | {}: {error}", path.display());
            }
            return;
        }
    });
    if on() {
        let _ = std::thread::Builder::new().name("oldwolf-loading-screen".into()).spawn(window::run);
    }
}

fn path() -> Option<PathBuf> {
    crate::live::live_file_path().map(|path| path.with_file_name("oldwolf-loading.txt"))
}

fn keep(path: &Path, last: &Last) -> std::io::Result<()> {
    let new = path.with_extension("new");
    fs::write(&new, last.to_text())?;
    fs::rename(&new, path)
}

fn seen() -> Seen {
    Seen {
        ms: SCREEN.ms(),
        read: [READ[0].load(Relaxed), READ[1].load(Relaxed)],
        states: STATES.load(Relaxed),
        shaders: [crate::status::SHADERS_BUILT.load(Relaxed), crate::status::SHADERS_QUEUED.load(Relaxed)],
    }
}

/// So many bytes of driver pipelines will be read.
pub(crate) fn will_read(bytes: u64) {
    READ[1].fetch_add(bytes, Relaxed);
}

/// So many of them are done, used or not.
pub(crate) fn read(bytes: u64) {
    READ[0].fetch_add(bytes, Relaxed);
}

/// The title has made `total` graphics states.
pub(crate) fn states(total: usize) {
    STATES.fetch_max(total as u64, Relaxed);
}

/// Called with every frame of the title before it is shown.
pub(crate) fn frame(draws: u32) {
    // The films of the start are skipped, not those in the world: its first
    // frames have thousands of draws, splash screens and menus a few dozen.
    static WORLD: AtomicBool = AtomicBool::new(false);
    if draws >= 1_000 && !WORLD.load(Relaxed) {
        WORLD.store(true, Relaxed);
        victory_hle::modules::bink::world_is_there();
        println!("oldwolf movie | the world is there, films play in full from now on");
    }
    if SCREEN.frame(draws) {
        drop(GONE.0.lock().unwrap_or_else(|e| e.into_inner()));
        GONE.1.notify_all();
    }
}

/// Waits so long, or until the screen goes.
fn rest(time: Duration) {
    let guard = GONE.0.lock().unwrap_or_else(|e| e.into_inner());
    if SCREEN.stands() {
        drop(GONE.1.wait_timeout(guard, time));
    }
}

/// The card the title runs on.
pub(crate) fn card(name: &str) {
    let _ = CARD.set(name.to_owned());
}

fn card_name() -> Option<&'static str> {
    CARD.get().map(String::as_str)
}

/// Whether the screen is to be drawn.
pub(crate) fn on() -> bool {
    SCREEN.stands() && crate::live::on(crate::live::Id::LoadingScreen)
}

/// What it says now, and for how long the title has been starting.
pub(crate) fn view() -> Option<(View, Duration)> {
    if !on() {
        return None;
    }
    let view = (*VIEW.lock().unwrap_or_else(|e| e.into_inner()))?;
    Some((view, SCREEN.started.get()?.elapsed()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn last() -> Last {
        // 40 s of reading, half the states in 2 s, the rest in 38 s, 20 s more.
        let samples = [(41_000, 8_000), (42_000, 32_000), (61_000, 48_000), (80_000, 64_000)];
        Last::of(40_000, &samples, 100_000).unwrap()
    }

    #[test]
    fn loading_screen_goes_with_the_first_picture_and_stays_away() {
        let screen = Screen::new();
        assert!(!screen.frame(17), "nothing started");
        assert!(!screen.stands());
        screen.started.set(Instant::now()).unwrap();
        // Frames of the runs 1816 to 1829: two empty, the black ones with one
        // draw, then the title's own pictures.
        for draws in [0, 0].into_iter().chain([1; 2292]) {
            assert!(!screen.frame(draws));
            assert!(screen.stands());
        }
        assert!(screen.frame(2), "the first picture is not covered");
        assert!(!screen.stands());
        // Fades and cutscenes: black again, and the world.
        for draws in [16, 17, 1, 1, 0, 1, 8518, 1, 0] {
            assert!(!screen.frame(draws));
            assert!(!screen.stands(), "once per start");
        }
    }

    #[test]
    fn loading_bar_stands_where_the_last_start_stood() {
        let last = last();
        assert_eq!((last.states, last.end_ms), (64_000, 100_000));
        assert_eq!(last.share(0), 0.4);
        assert_eq!(last.share(64_000), 0.8);
        assert_eq!(last.share(90_000), 0.8, "more states than last time");
        let mut watch = Watch::new(Some(last));
        let mut before = 0.0;
        let mut at = |ms, read, states| {
            let view = watch.look(Seen { ms, read: [read, 6_000], states, shaders: [0, 0] });
            let part = view.part.unwrap();
            assert!(part >= before && part < 1.0, "{part} after {before}");
            before = part;
            (view.step, (part * 100.0).round() as u32, view.count)
        };
        assert_eq!(at(1_000, 0, 0), (Step::Read, 0, [0, 6_000]));
        assert_eq!(at(20_000, 3_000, 0), (Step::Read, 20, [3_000, 6_000]));
        assert_eq!(at(39_000, 6_000, 0), (Step::States, 40, [0, 64_000]));
        assert_eq!(at(41_500, 6_000, 32_000), (Step::States, 42, [32_000, 64_000]));
        assert_eq!(at(70_000, 6_000, 64_000), (Step::States, 80, [64_000, 64_000]));
        assert_eq!(at(74_000, 6_000, 64_000), (Step::Open, 80, [64_000, 64_000]));
        // A state that comes late does not move the bar back.
        assert_eq!(at(75_000, 6_000, 64_100), (Step::States, 80, [64_100, 64_100]));
    }

    #[test]
    fn loading_without_an_earlier_start_only_counts() {
        let mut watch = Watch::new(None);
        let mut at = |ms, read, states, shaders| watch.look(Seen { ms, read, states, shaders });
        let view = at(500, [2, 10], 0, [0, 0]);
        assert_eq!((view.step, view.part, view.count), (Step::Read, None, [2, 10]));
        let view = at(5_000, [10, 10], 1_200, [0, 0]);
        assert_eq!((view.step, view.part, view.count), (Step::States, None, [1_200, 0]));
        // Shaders of a moment are not named, a queue of them is.
        assert_eq!(at(5_100, [10, 10], 1_300, [0, 40]).step, Step::States);
        let view = at(6_200, [10, 10], 1_400, [3, 90]);
        assert_eq!((view.step, view.count), (Step::Compile, [3, 90]));
        assert_eq!(at(9_000, [10, 10], 1_500, [90, 90]).step, Step::States);
        let kept = watch.finish(12_000).unwrap();
        assert_eq!((kept.read_ms, kept.states, kept.end_ms), (5_000, 1_500, 12_000));
        // No pipelines to read at all: the first state ends that step.
        let mut watch = Watch::new(None);
        assert_eq!(watch.look(Seen::default()).step, Step::Read);
        assert_eq!(watch.look(Seen { ms: 900, states: 5, ..Seen::default() }).step, Step::States);
        assert_eq!(watch.finish(2_000), None, "five states are no start");
    }

    #[test]
    fn loading_file_reads_back_and_refuses_the_rest() {
        let last = last();
        assert_eq!(Last::from_text(&last.to_text()), Some(last.clone()));
        assert_eq!(Last::from_text(&last.to_text().replace('\n', "\r\n")), Some(last.clone()));
        for text in ["", "states=5", &last.to_text().replace("read_ms", "x"), &last.to_text().replace("at=", "at=9999999 "),
            &last.to_text().replace("end_ms=100000", "end_ms=0"), &last.to_text().replace("read_ms=40000", "read_ms=90000")]
        {
            assert_eq!(Last::from_text(text), None, "{text}");
        }
        let folder = std::env::temp_dir().join(format!("ow-loading-{}", std::process::id()));
        fs::create_dir_all(&folder).unwrap();
        let file = folder.join("oldwolf-loading.txt");
        keep(&file, &last).unwrap();
        keep(&file, &last).unwrap();
        assert_eq!(Last::from_text(&fs::read_to_string(&file).unwrap()), Some(last));
        fs::remove_dir_all(&folder).unwrap();
    }
}
