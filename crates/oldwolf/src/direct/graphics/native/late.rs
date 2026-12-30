//! Graphics states whose programs are not translated yet
//! (`OLDWOLF_LATE_PROGRAMS`, on without it).
//!
//! On its first loading screen the title makes a state for each of some 65,000
//! ways to draw, and draws with a few thousand of them. Each needs a vertex and a
//! pixel program of ours, 13,000 in all, and to translate those takes minutes,
//! at the first start as well as in the preparation. So a state with a program
//! that has no file yet is only remembered. The first draw with it has the
//! program translated and the Vulkan pipeline built by threads beside the
//! title's. Until both are there its draws are left out, and nobody waits.
//! `2`: the draw waits instead, for a picture that is drawn once and kept.
//!
//! Only for the programs of the package (`programs`), whose files go by one name.

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    sync::{
        Arc, Condvar, Mutex, MutexGuard, Once, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
    },
    time::{Duration, Instant},
};

use super::super::precompile::{self, RecordedGraphicsPso};
use super::{Desc, NativeGraphics, Prepared};
use crate::{com::Ref, direct::Device};

/// 0 off, 1 the draws are left out, 2 they wait.
fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("OLDWOLF_LATE_PROGRAMS").as_deref() {
        Ok("0") => 0,
        Ok("2") => 2,
        _ => 1,
    })
}

static OFF: AtomicBool = AtomicBool::new(false);

pub(crate) fn enabled() -> bool {
    crate::programs::enabled() && mode() != 0 && !OFF.load(Relaxed)
}

/// For a tool that looks at a pipeline as soon as it has made it.
pub(in crate::direct) fn turn_off() {
    OFF.store(true, Relaxed);
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Something that is made beside the thread that asks for it.
struct Later<T> {
    asked: AtomicBool,
    made: OnceLock<T>,
}

impl<T> Later<T> {
    const fn new() -> Self {
        Self { asked: AtomicBool::new(false), made: OnceLock::new() }
    }

    /// It, once it is there. Whoever looks first has it made by `ask`.
    fn look(&self, ask: impl FnOnce()) -> Option<&T> {
        let made = self.made.get();
        if made.is_none() && !self.asked.swap(true, Relaxed) {
            ask();
        }
        made
    }
}

type Work = Box<dyn FnOnce() + Send>;

/// Has `work` done by one of a few threads, in the order it was asked for.
fn beside(work: Work) {
    static WORK: Mutex<VecDeque<Work>> = Mutex::new(VecDeque::new());
    static MORE: Condvar = Condvar::new();
    static START: Once = Once::new();
    fn run() {
        loop {
            let mut waiting = lock(&WORK);
            let work = loop {
                if let Some(work) = waiting.pop_front() {
                    break work;
                }
                waiting = MORE.wait(waiting).unwrap_or_else(|e| e.into_inner());
            };
            drop(waiting);
            work();
        }
    }
    lock(&WORK).push_back(work);
    MORE.notify_one();
    START.call_once(|| {
        let threads = std::thread::available_parallelism().map_or(2, |n| n.get() / 2).clamp(1, 4);
        for n in 0..threads {
            if let Err(error) = std::thread::Builder::new().name(format!("oldwolf-late-{n}")).spawn(run) {
                eprintln!("oldwolf late programs | no thread: {error}");
            }
        }
    });
}

/// The programs asked for so far, by hash: their bytes while we have to translate
/// them, nothing once they have a file. The title takes its own bytes back when it
/// has its state.
static PROGRAMS: Mutex<BTreeMap<[u8; 32], Option<Arc<[u8]>>>> = Mutex::new(BTreeMap::new());

/// Whether `code` still has to be translated. Its bytes are kept if so.
fn missing(code: &[u8]) -> bool {
    let hash = blake3::hash(code);
    let mut programs = lock(&PROGRAMS);
    if let Some(known) = programs.get(hash.as_bytes()) {
        return known.is_some();
    }
    let Ok(dir) = crate::direct::pipeline::shader_cache_directory() else { return false };
    let missing = has_no_file(&dir.join("native"), &hash.to_hex());
    programs.insert(*hash.as_bytes(), missing.then(|| code.into()));
    missing
}

fn has_no_file(dir: &std::path::Path, hash: &str) -> bool {
    // One that is left out on purpose says so without a file.
    crate::programs::get(hash).left_out().is_none() && !dir.join(crate::programs::Program::filename(hash)).is_file()
}

/// A state of the title that waits for its programs.
pub(in crate::direct) struct LateGraphics {
    state: Box<RecordedGraphicsPso>,
    pub(in crate::direct) name: String,
    made: Later<Result<Arc<NativeGraphics>, Arc<str>>>,
}

/// What a state of the title gives.
pub(in crate::direct) enum Found {
    Made(Arc<NativeGraphics>),
    Late(Arc<LateGraphics>),
}

/// The pipeline for a stream's graphics state, or a note of the state while a
/// program of it has no file.
pub(in crate::direct) fn find(device: &Device, desc: &Desc<'_>) -> Result<Found, String> {
    if !enabled() || super::check_shape(desc).is_err() {
        return super::get(device, desc).map(Found::Made);
    }
    let codes = [Some(desc.vs), desc.ps];
    let missing = codes.map(|code| code.is_some_and(missing));
    if missing == [false; 2] {
        return super::get(device, desc).map(Found::Made);
    }
    let key = super::key(desc);
    if let Some(known) = lock(&device.late_graphics).get(&key) {
        return Ok(Found::Late(known.clone()));
    }
    // The bytes of the other program are not kept, so it is read now.
    for (stage, code) in codes.into_iter().enumerate() {
        if let Some(code) = code && !missing[stage] {
            super::program(device, code, stage as u32).map_err(|e| format!("{e:#}"))?;
        }
    }
    let state = super::make_recorded(key, desc).map_err(|e| format!("{e:#}"))?;
    if precompile::record_enabled() {
        precompile::record_pso(&state);
    }
    let late = Arc::new(LateGraphics { state: Box::new(state), name: super::names(desc), made: Later::new() });
    let mut all = lock(&device.late_graphics);
    let late = all.entry(key).or_insert(late).clone();
    let total = all.len();
    drop(all);
    if total == 1 || total >= 64 && total.is_power_of_two() {
        println!("oldwolf late programs | states that wait for their first draw: {total}");
    }
    crate::loading::states(total + lock(&device.native_graphics).len());
    Ok(Found::Late(late))
}

impl LateGraphics {
    /// The pipeline, once nothing of it has to be waited for. The first look has
    /// it made.
    pub(in crate::direct) fn ready<'a>(self: &'a Arc<Self>, device: &Ref<Device>) -> Option<&'a Arc<NativeGraphics>> {
        let made = self.made.look(|| {
            let (late, device) = (self.clone(), device.clone());
            beside(Box::new(move || late.finish(&device)));
        });
        if made.is_none() && mode() == 2 {
            for _ in 0..10_000 {
                if let Some(made) = self.made.made.get() {
                    return made.as_ref().ok();
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        // One the driver is known to fail on goes the way of all such draws.
        made?.as_ref().ok().filter(|made| made.ready() || !matches!(made.vk.recipe.is_quarantined(), Ok(false)))
    }

    /// Why there will never be a pipeline, if that is so.
    pub(in crate::direct) fn failed(&self) -> Option<&Arc<str>> {
        self.made.made.get()?.as_ref().err()
    }

    fn finish(&self, device: &Device) {
        let clock = Instant::now();
        let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.build(device)))
            .unwrap_or_else(|_| Err("translator panic".to_owned()));
        static MADE: AtomicU64 = AtomicU64::new(0);
        let n = MADE.fetch_add(1, Relaxed) + 1;
        let ms = clock.elapsed().as_millis();
        let made = match made {
            Ok(program) => {
                if matches!(program.vk.recipe.is_quarantined(), Ok(false))
                    && let Err(error) = device.compute_compiler.request_graphics(&program)
                {
                    eprintln!("oldwolf late programs | {} is not built: {error:#}", self.name);
                }
                if n <= 32 || n.is_power_of_two() {
                    println!("oldwolf late programs | n={n} ms={ms} {}", self.name);
                }
                Ok(program)
            }
            Err(why) => {
                crate::status::pipeline_miss("graphics at its first draw", &why);
                println!("oldwolf late programs | n={n} ms={ms} {} | cannot be made: {why}", self.name);
                Err(why.into())
            }
        };
        let _ = self.made.made.set(made);
    }

    fn build(&self, device: &Device) -> Result<Arc<NativeGraphics>, String> {
        let said = |error: anyhow::Error| format!("{error:#}");
        let vs = translated(device, self.state.vs_hash, 0)?;
        let ps = self.state.ps_hash.map(|hash| translated(device, hash, 1)).transpose()?;
        let made = super::native_set(device)
            .and_then(|set| super::build_from(device, set, (*self.state).clone(), vs, ps))
            .map(Arc::new)
            .map_err(said);
        // The title can ask for the same state again.
        lock(&device.native_graphics).entry(self.state.full_key).or_insert(made).clone()
    }
}

/// The program `hash`, translated by one thread however many states wait for it.
fn translated(device: &Device, hash: [u8; 32], stage: u32) -> Result<(blake3::Hash, Arc<Prepared>), String> {
    static BUSY: Mutex<BTreeSet<[u8; 32]>> = Mutex::new(BTreeSet::new());
    static DONE: Condvar = Condvar::new();
    struct Mine([u8; 32]);
    impl Drop for Mine {
        fn drop(&mut self) {
            lock(&BUSY).remove(&self.0);
            DONE.notify_all();
        }
    }
    let mut busy = lock(&BUSY);
    while !busy.insert(hash) {
        busy = DONE.wait(busy).unwrap_or_else(|e| e.into_inner());
    }
    drop(busy);
    let _mine = Mine(hash);
    let code = lock(&PROGRAMS).get(&hash).cloned().flatten();
    let found = super::program_of(device, blake3::Hash::from_bytes(hash), code.as_deref(), stage);
    // Translated or not, the answer stays in the device.
    lock(&PROGRAMS).insert(hash, None);
    found.map_err(|e| format!("{e:#}"))
}

/// A draw that is left out because its pipeline is not there yet.
pub(in crate::direct) fn left_out() {
    crate::status::count(&crate::status::GFX_WAITING_DRAWS);
    static LEFT_OUT: AtomicU64 = AtomicU64::new(0);
    let n = LEFT_OUT.fetch_add(1, Relaxed) + 1;
    if n == 1 || n >= 64 && n.is_power_of_two() {
        println!("oldwolf late programs | draws left out until their pipeline was there: {n}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The title's thread gets an answer at once, nothing at first. What it
    /// asked for is made once and is there a little later.
    #[test]
    fn late_what_is_not_there_is_not_waited_for() {
        static MADE: AtomicU64 = AtomicU64::new(0);
        let late = Arc::new(Later::<u64>::new());
        let look = || {
            late.look(|| {
                let late = late.clone();
                beside(Box::new(move || {
                    std::thread::sleep(Duration::from_millis(300));
                    let _ = late.made.set(MADE.fetch_add(1, Relaxed) + 1);
                }));
            })
            .copied()
        };
        let clock = Instant::now();
        assert_eq!((look(), look()), (None, None));
        assert!(clock.elapsed() < Duration::from_millis(200), "nobody waited: {:?}", clock.elapsed());
        while look().is_none() {
            assert!(clock.elapsed() < Duration::from_secs(20), "it is made in the end");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!((look(), MADE.load(Relaxed)), (Some(1), 1), "asked for many times, made once");
    }

    #[test]
    fn late_only_a_program_without_a_file_waits() {
        crate::programs::with_clean(|| {
            let dir = tempfile::tempdir().unwrap();
            let hash = blake3::hash(b"a program of nobody").to_hex();
            assert!(has_no_file(dir.path(), &hash));
            std::fs::write(dir.path().join(crate::programs::Program::filename(&hash)), b"translated or refused").unwrap();
            assert!(!has_no_file(dir.path(), &hash));
        });
    }
}
