//! `VICTORY_SKIP_MOVIES`: an opt-in shortcut through the title's movie
//! playback, so a test run gets past splash and intro movies in seconds.
//!
//! The title plays movies with RAD's Bink library, which it ships as a DLL
//! beside the executable. Playback is paced by the real clock: a loop asks
//! `BinkWait` whether the next frame is due, then advances with
//! `BinkNextFrame` and decodes it. With the switch on, the executable's
//! imports of four of the library's functions are bound to the wrappers in
//! this module instead of the library's own exports:
//!
//! - `BinkSetWillLoop` records whether the movie loops, then forwards;
//! - `BinkWait` reports "due" at once for a movie being skipped;
//! - `BinkNextFrame`, the first time a skipped movie advances, asks the
//!   library to go to the last frame (`BinkGoto` with a frame number past
//!   the end, which the library clamps to the last frame; it decodes from
//!   the nearest key frame, so the frame buffers hold a valid picture) and
//!   leaves the title to decode it. The next advance is the real one, which
//!   wraps past the end exactly as at the end of a movie played in full, so
//!   the title's own end-of-movie handling (pause, close, sound) runs;
//! - `BinkClose` forgets the movie, then forwards.
//!
//! Everything else (open, close, buffer registration, decoding, the sound
//! system the title hands the library) is the library's own, so memory and
//! frame buffers are as in a normal run. A movie is only skipped once it
//! has been through `BinkWait` (a movie the title steps by hand never is)
//! and the title has said whether it loops (`BinkSetWillLoop`, which sets
//! bit 7 of the handle's open flags); a movie that loops is left to the
//! library unless the switch is `all`.
//!
//! Values of `VICTORY_SKIP_MOVIES`: `0` or empty is off, unset or `1` skips
//! movies that do not loop until the world is there ([`world_is_there`]): the
//! films on televisions and telephones do not loop either, and play. `all`
//! skips those that loop as well (once each), all the time.
//!
//! The library decodes a film with the processor into planes of the title's
//! memory, two sets in turn, which the title then draws as textures. Nobody
//! told the renderer, so a screen showed the first picture of each set in turn
//! for ever. `BinkRegisterFrameBuffers` says where the planes lie; after
//! `BinkDoFrame` and a finished `BinkDoFrameAsyncWait` they are told as written,
//! as a load from the disk is. `VICTORY_FILM_FRAMES=0` is the way it was.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, OnceLock};

use victory_loader::{ImportResolver, Provenance, Resolution};
use victory_pe::ImportSymbol;

/// The environment variable that turns the shortcut on.
pub const SWITCH: &str = "VICTORY_SKIP_MOVIES";

/// A Bink handle (`HBINK`).
type Bink = *mut c_void;

/// What `BinkGoto` clamps to the last frame.
const PAST_THE_END: u32 = u32::MAX;

/// Which movies to skip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkipMode {
    Off,
    /// Movies the title has not flagged to loop.
    NonLooping,
    /// Every movie.
    All,
}

impl SkipMode {
    /// The mode a value of [`SWITCH`] names; `None` if it names none.
    pub fn parse(value: &str) -> Option<SkipMode> {
        match value.trim().to_ascii_lowercase().as_str() {
            "" | "0" | "off" | "false" | "no" => Some(SkipMode::Off),
            "1" | "on" | "true" | "yes" => Some(SkipMode::NonLooping),
            "all" => Some(SkipMode::All),
            _ => None,
        }
    }

    /// From [`SWITCH`]; off when unset or not understood (the latter warns).
    pub fn from_env() -> SkipMode {
        let Some(value) = std::env::var_os(SWITCH) else {
            return SkipMode::NonLooping;
        };
        let value = value.to_string_lossy();
        SkipMode::parse(&value).unwrap_or_else(|| {
            tracing::warn!(
                "{SWITCH}={value} is not understood (use 0, 1 or all); movies play in full"
            );
            SkipMode::Off
        })
    }

    /// Whether a movie is skipped, given what the title said of its looping
    /// (`None`: nothing yet, which `NonLooping` leaves alone).
    pub fn skips(self, looping: Option<bool>) -> bool {
        match self {
            SkipMode::Off => false,
            SkipMode::NonLooping => looping == Some(false),
            SkipMode::All => true,
        }
    }
}

/// Whether `dll` is a Bink library (they are named `bink*.dll`).
pub fn is_bink_dll(dll: &str) -> bool {
    let dll = dll.to_ascii_lowercase();
    dll.starts_with("bink") && dll.ends_with(".dll")
}

/// A movie as the log describes it (read from the handle's first fields).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MovieInfo {
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    /// The frame the movie was at.
    pub frame: u32,
}

/// The library's own functions the wrappers forward to, with the argument
/// lists the executable calls them with.
#[derive(Clone, Copy)]
pub struct Api {
    pub wait: unsafe extern "system" fn(Bink) -> i32,
    pub next_frame: unsafe extern "system" fn(Bink),
    pub goto: unsafe extern "system" fn(Bink, u32, i32),
    pub set_will_loop: unsafe extern "system" fn(Bink, i32),
    pub close: unsafe extern "system" fn(Bink),
    pub describe: unsafe fn(Bink) -> MovieInfo,
}

/// Reads the public fields of a live handle that the log prints: width,
/// height, frame count and current frame number, the first four 32-bit
/// fields of `BINK` (checked against the library's own accessors).
///
/// # Safety
/// `bink` is a live handle from the library.
unsafe fn read_info(bink: Bink) -> MovieInfo {
    let field = |index: usize| {
        // SAFETY: the handle is a live `BINK`, whose first fields are
        // 32-bit integers.
        unsafe { bink.cast::<u32>().add(index).read_unaligned() }
    };
    MovieInfo {
        width: field(0),
        height: field(1),
        frames: field(2),
        frame: field(3),
    }
}

#[derive(Default)]
struct Movie {
    /// What the title last said to `BinkSetWillLoop`.
    looping: Option<bool>,
    /// The title has asked `BinkWait` about it: it is paced by the clock.
    paced: bool,
    /// Already sent to its last frame.
    jumped: bool,
    /// Named in the log.
    told: bool,
}

/// The state machine behind the wrappers: what to do with each call, per
/// handle, given the library's functions.
pub struct Skipper {
    mode: SkipMode,
    api: Api,
    movies: Mutex<HashMap<usize, Movie>>,
    /// The world was drawn: films play from now on.
    world: AtomicBool,
}

impl Skipper {
    pub fn new(mode: SkipMode, api: Api) -> Skipper {
        Skipper {
            mode,
            api,
            movies: Mutex::new(HashMap::new()),
            world: AtomicBool::new(false),
        }
    }

    fn skips(&self, looping: Option<bool>) -> bool {
        self.mode.skips(looping) && (self.mode == SkipMode::All || !self.world.load(Relaxed))
    }

    /// A line for each of the first films, to see in a player's log what the
    /// title plays and what became of it.
    fn tell(&self, bink: Bink, looping: Option<bool>) {
        static TOLD: AtomicU32 = AtomicU32::new(0);
        if TOLD.fetch_add(1, Relaxed) < 60 {
            // SAFETY: a live handle, as the title passed it to us.
            let info = unsafe { (self.api.describe)(bink) };
            println!("oldwolf movie | {}x{} frames={} loops={looping:?} skipped={}",
                info.width, info.height, info.frames, self.skips(looping));
        }
    }

    /// The library's exports by name (`exports`), or `None` if one of the
    /// functions the wrappers forward to is missing.
    pub fn from_exports(
        mode: SkipMode,
        exports: &dyn Fn(&str) -> Option<usize>,
    ) -> Option<Skipper> {
        let find = |name: &str| {
            let found = exports(name);
            if found.is_none() {
                tracing::warn!("{SWITCH}: the movie library has no {name}; movies play in full");
            }
            found
        };
        let (wait, next_frame, goto, set_will_loop, close) = (
            find("BinkWait")?,
            find("BinkNextFrame")?,
            find("BinkGoto")?,
            find("BinkSetWillLoop")?,
            find("BinkClose")?,
        );
        // SAFETY: each address is the library's export of that name, which
        // takes the arguments declared in `Api` (RAD's public header).
        let api = unsafe {
            Api {
                wait: std::mem::transmute::<usize, unsafe extern "system" fn(Bink) -> i32>(wait),
                next_frame: std::mem::transmute::<usize, unsafe extern "system" fn(Bink)>(
                    next_frame,
                ),
                goto: std::mem::transmute::<usize, unsafe extern "system" fn(Bink, u32, i32)>(goto),
                set_will_loop: std::mem::transmute::<usize, unsafe extern "system" fn(Bink, i32)>(
                    set_will_loop,
                ),
                close: std::mem::transmute::<usize, unsafe extern "system" fn(Bink)>(close),
                describe: read_info,
            }
        };
        Some(Skipper::new(mode, api))
    }

    fn movies(&self) -> MutexGuard<'_, HashMap<usize, Movie>> {
        self.movies.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `BinkSetWillLoop`.
    ///
    /// # Safety
    /// As the library's function.
    pub unsafe fn set_will_loop(&self, bink: Bink, will_loop: i32) {
        if !bink.is_null() {
            self.movies().entry(bink as usize).or_default().looping = Some(will_loop != 0);
        }
        // SAFETY: forwarded with the title's arguments.
        unsafe { (self.api.set_will_loop)(bink, will_loop) }
    }

    /// `BinkWait`: nonzero when the next frame is not due yet.
    ///
    /// # Safety
    /// As the library's function.
    pub unsafe fn wait(&self, bink: Bink) -> i32 {
        if !bink.is_null() {
            let mut movies = self.movies();
            let movie = movies.entry(bink as usize).or_default();
            movie.paced = true;
            if !std::mem::replace(&mut movie.told, true) {
                self.tell(bink, movie.looping);
            }
            // A movie that loops, once sent to its last frame, plays on at
            // the library's pace.
            let resumed = movie.jumped && movie.looping == Some(true);
            if self.skips(movie.looping) && !resumed {
                return 0;
            }
        }
        // SAFETY: forwarded with the title's argument.
        unsafe { (self.api.wait)(bink) }
    }

    /// `BinkNextFrame`.
    ///
    /// # Safety
    /// As the library's function.
    pub unsafe fn next_frame(&self, bink: Bink) {
        if self.take_jump(bink) {
            // SAFETY: a live handle, as the title passed it to us.
            let before = unsafe { (self.api.describe)(bink) };
            // SAFETY: the title's handle; the frame is clamped by the library.
            unsafe { (self.api.goto)(bink, PAST_THE_END, 0) };
            // SAFETY: as above.
            let after = unsafe { (self.api.describe)(bink) };
            if before.frames == 0 || after.frame == before.frames {
                tracing::info!(
                    skipped = before.frames - before.frame.min(before.frames),
                    frames = before.frames,
                    width = before.width,
                    height = before.height,
                    "movie skipped to its last frame"
                );
            } else {
                // The library does not go anywhere while a frame decodes on
                // another thread: try again at the next advance.
                tracing::debug!(frame = after.frame, "movie did not move to its last frame");
                if let Some(movie) = self.movies().get_mut(&(bink as usize)) {
                    movie.jumped = false;
                }
            }
        } else {
            // SAFETY: forwarded with the title's argument.
            unsafe { (self.api.next_frame)(bink) }
        }
    }

    /// Whether this advance is the one that goes to the last frame: once
    /// per movie, for one that is skipped and paced by the clock.
    fn take_jump(&self, bink: Bink) -> bool {
        let mut movies = self.movies();
        match movies.get_mut(&(bink as usize)) {
            Some(movie) if movie.paced && !movie.jumped && self.skips(movie.looping) => {
                movie.jumped = true;
                true
            }
            _ => false,
        }
    }

    /// `BinkClose`.
    ///
    /// # Safety
    /// As the library's function.
    pub unsafe fn close(&self, bink: Bink) {
        self.movies().remove(&(bink as usize));
        // SAFETY: forwarded with the title's argument.
        unsafe { (self.api.close)(bink) }
    }
}

static SKIPPER: OnceLock<Option<Skipper>> = OnceLock::new();

fn skipper() -> Option<&'static Skipper> {
    SKIPPER.get().and_then(Option::as_ref)
}

/// The world was drawn for the first time: the films of the start are over,
/// and those of televisions and telephones play in full.
pub fn world_is_there() {
    if let Some(skipper) = skipper() {
        skipper.world.store(true, Relaxed);
    }
}

unsafe extern "system" fn set_will_loop_hook(bink: Bink, will_loop: i32) {
    if let Some(skipper) = skipper() {
        // SAFETY: the title's own call.
        unsafe { skipper.set_will_loop(bink, will_loop) }
    }
}

unsafe extern "system" fn wait_hook(bink: Bink) -> i32 {
    // SAFETY: the title's own call.
    skipper().map_or(0, |skipper| unsafe { skipper.wait(bink) })
}

unsafe extern "system" fn next_frame_hook(bink: Bink) {
    // For a title that finds out by itself that the threads are done.
    decoded(bink as usize);
    if let Some(skipper) = skipper() {
        // SAFETY: the title's own call.
        unsafe { skipper.next_frame(bink) }
    }
}

unsafe extern "system" fn close_hook(bink: Bink) {
    if let Some(films) = PLANES.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        films.remove(&(bink as usize));
    }
    if let Some(skipper) = skipper() {
        // SAFETY: the title's own call.
        unsafe { skipper.close(bink) }
    }
}

/// The environment variable that leaves film frames untold with `0`.
const FRAMES_SWITCH: &str = "VICTORY_FILM_FRAMES";

/// The library's `BinkRegisterFrameBuffers`, `BinkDoFrame` and
/// `BinkDoFrameAsyncWait`, 0 until bound. Each is passed on with the four
/// registers an argument can be in.
static DECODERS: [(&str, AtomicUsize); 3] = [
    ("BinkRegisterFrameBuffers", AtomicUsize::new(0)),
    ("BinkDoFrame", AtomicUsize::new(0)),
    ("BinkDoFrameAsyncWait", AtomicUsize::new(0)),
];

/// The planes of each film in the title's memory: start and bytes.
static PLANES: Mutex<Option<HashMap<usize, Vec<(usize, usize)>>>> = Mutex::new(None);

type Any = unsafe extern "system" fn(usize, usize, usize, usize) -> usize;

/// # Safety
/// The title's own call of the library's function `which`.
unsafe fn pass_on(which: usize, a: [usize; 4]) -> usize {
    // SAFETY: a wrapper is bound only once its original is stored.
    let original: Any = unsafe { std::mem::transmute(DECODERS[which].1.load(Relaxed)) };
    // SAFETY: per the caller.
    unsafe { original(a[0], a[1], a[2], a[3]) }
}

/// The planes a `BINKFRAMEBUFFERS` names: six numbers (frame sets, width and
/// height of the planes for brightness, those for colour, the set in use), then
/// for each set five planes (brightness, two of colour, alpha, HDR), each an
/// address, a flag and the bytes of a row.
///
/// # Safety
/// `buffers` is null or such a structure, as the library reads it.
unsafe fn planes_of(buffers: usize) -> Vec<(usize, usize)> {
    if buffers == 0 {
        return Vec::new();
    }
    // SAFETY: per the caller, for the places below.
    let word = |at: usize| unsafe { ((buffers + at) as *const u32).read_unaligned() as usize };
    let sets = word(0);
    if !(1..=8).contains(&sets) {
        return Vec::new();
    }
    let mut planes: Vec<_> = (0..sets * 5)
        .filter_map(|i| {
            let (at, rows) = (24 + 16 * i, if matches!(i % 5, 1 | 2) { word(16) } else { word(8) });
            let (start, row) = (word(at) | word(at + 4) << 32, word(at + 12));
            let real = start > 0x1_0000 && start < 1 << 47 && (1..=1 << 16).contains(&row) && (1..=1 << 14).contains(&rows);
            real.then_some((start, row * rows))
        })
        .collect();
    planes.sort_unstable();
    planes.dedup();
    planes
}

unsafe extern "system" fn register_hook(bink: usize, buffers: usize, c: usize, d: usize) -> usize {
    // SAFETY: the title's own call; it filled the structure for the library.
    let planes = unsafe { planes_of(buffers) };
    static TOLD: AtomicU32 = AtomicU32::new(0);
    if TOLD.fetch_add(1, Relaxed) < 20 {
        println!("oldwolf movie | film={bink:#x} planes={} first={:x?}", planes.len(), planes.iter().take(4).collect::<Vec<_>>());
    }
    PLANES.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default().insert(bink, planes);
    // SAFETY: the title's own call.
    unsafe { pass_on(0, [bink, buffers, c, d]) }
}

/// A frame of this film lies in its planes.
fn decoded(bink: usize) {
    let planes = PLANES.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|films| films.get(&bink).cloned());
    for (at, bytes) in planes.unwrap_or_default() {
        #[cfg(not(test))]
        crate::graphics::title_memory_written(at, bytes, false);
        #[cfg(test)]
        tests::note(format!("written {at:x} {bytes}"));
    }
}

unsafe extern "system" fn do_frame_hook(bink: usize, b: usize, c: usize, d: usize) -> usize {
    // SAFETY: the title's own call.
    let got = unsafe { pass_on(1, [bink, b, c, d]) };
    decoded(bink);
    got
}

unsafe extern "system" fn async_wait_hook(bink: usize, b: usize, c: usize, d: usize) -> usize {
    // SAFETY: the title's own call.
    let got = unsafe { pass_on(2, [bink, b, c, d]) };
    // A number of 32 bits: 0 while threads still decode.
    if got as u32 != 0 {
        decoded(bink);
    }
    got
}

/// As [`wrap_import`], for the functions that say where a film's frames are and
/// when one is there.
fn wrap_decoder(dll: &str, name: &str, address: usize) -> usize {
    if !is_bink_dll(dll) || address == 0 {
        return address;
    }
    let Some(i) = DECODERS.iter().position(|(known, _)| *known == name) else {
        return address;
    };
    DECODERS[i].1.store(address, Relaxed);
    [register_hook as Any, do_frame_hook as Any, async_wait_hook as Any][i] as usize
}

/// The address to bind an import of `name` from the DLL `dll` to, given the
/// address `address` of the library's own export: a wrapper if the switch
/// is on and `dll` is a Bink library that has the functions the wrappers
/// need (`exports` looks one up by name), else `address`.
pub fn wrap_import(
    mode: SkipMode,
    dll: &str,
    name: &str,
    address: usize,
    exports: &dyn Fn(&str) -> Option<usize>,
) -> usize {
    if mode == SkipMode::Off || !is_bink_dll(dll) {
        return address;
    }
    let hook = match name {
        "BinkSetWillLoop" => set_will_loop_hook as unsafe extern "system" fn(Bink, i32) as usize,
        "BinkWait" => wait_hook as unsafe extern "system" fn(Bink) -> i32 as usize,
        "BinkNextFrame" => next_frame_hook as unsafe extern "system" fn(Bink) as usize,
        "BinkClose" => close_hook as unsafe extern "system" fn(Bink) as usize,
        _ => return address,
    };
    match SKIPPER.get_or_init(|| Skipper::from_exports(mode, exports)) {
        Some(_) => hook,
        None => address,
    }
}

/// Looks up an export by DLL name and function name.
type Exports<'a> = Box<dyn Fn(&str, &str) -> Option<usize> + 'a>;

/// Binds the title's imports through `inner`, except that those from the
/// movie library go to the wrappers when [`SWITCH`] is on.
pub struct SkipMovies<'a> {
    inner: &'a dyn ImportResolver,
    exports: Exports<'a>,
    mode: SkipMode,
    /// Film frames are told as written.
    frames: bool,
}

impl<'a> SkipMovies<'a> {
    /// `exports` finds the export `name` of the title's DLL `dll`. Logs a
    /// line if the switch is on.
    pub fn new(inner: &'a dyn ImportResolver, exports: Exports<'a>, mode: SkipMode) -> Self {
        match mode {
            SkipMode::Off => {}
            SkipMode::NonLooping => tracing::info!(
                "{SWITCH}=1: movies that do not loop end on their first playback tick"
            ),
            SkipMode::All => tracing::info!(
                "{SWITCH}=all: every movie, looping ones too, is sent to its last frame once"
            ),
        }
        SkipMovies {
            inner,
            exports,
            mode,
            frames: std::env::var_os(FRAMES_SWITCH).is_none_or(|v| v != "0"),
        }
    }

    /// The switch from the environment, the exports from the title's DLLs.
    #[cfg(windows)]
    pub fn from_env(
        inner: &'a dyn ImportResolver,
        dlls: &'a [(String, victory_loader::LoadedImage)],
    ) -> Self {
        let exports = move |dll: &str, name: &str| {
            dlls.iter()
                .find(|(file, _)| file.eq_ignore_ascii_case(dll))
                .and_then(|(_, image)| image.export(name))
        };
        SkipMovies::new(inner, Box::new(exports), SkipMode::from_env())
    }
}

impl ImportResolver for SkipMovies<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        let found = self.inner.resolve(dll, symbol);
        match (found, symbol) {
            (
                Resolution::Found {
                    address,
                    provenance: Provenance::Title,
                },
                ImportSymbol::Name { name, .. },
            ) => Resolution::Found {
                address: wrap_import(
                    self.mode,
                    dll,
                    name,
                    if self.frames { wrap_decoder(dll, name, address) } else { address },
                    &|export| (self.exports)(dll, export),
                ),
                provenance: Provenance::Title,
            },
            (found, _) => found,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};

    use super::*;

    thread_local! {
        /// What the fake library was asked, in order (each test runs on its
        /// own thread).
        static CALLS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
        /// The frame its one movie is at.
        static FRAME: Cell<u32> = const { Cell::new(1) };
        /// Whether its `BinkGoto` refuses to move (a frame decoding elsewhere).
        static STUCK: Cell<bool> = const { Cell::new(false) };
    }

    pub(super) fn note(call: String) {
        CALLS.with(|c| c.borrow_mut().push(call));
    }

    fn calls() -> Vec<String> {
        CALLS.with(|c| c.borrow().clone())
    }

    unsafe extern "system" fn fake_wait(bink: Bink) -> i32 {
        note(format!("wait {:x}", bink as usize));
        1
    }
    unsafe extern "system" fn fake_next_frame(bink: Bink) {
        note(format!("next {:x}", bink as usize));
    }
    unsafe extern "system" fn fake_goto(bink: Bink, frame: u32, flags: i32) {
        note(format!("goto {:x} {frame:x} {flags}", bink as usize));
        if !STUCK.with(Cell::get) {
            FRAME.with(|f| f.set(FRAMES));
        }
    }
    unsafe extern "system" fn fake_set_will_loop(bink: Bink, will_loop: i32) {
        note(format!("loop {:x} {will_loop}", bink as usize));
    }
    unsafe extern "system" fn fake_close(bink: Bink) {
        note(format!("close {:x}", bink as usize));
    }
    unsafe fn fake_describe(_: Bink) -> MovieInfo {
        MovieInfo {
            width: 1920,
            height: 1080,
            frames: FRAMES,
            frame: FRAME.with(Cell::get),
        }
    }

    const FRAMES: u32 = 100;

    fn fake_api() -> Api {
        Api {
            wait: fake_wait,
            next_frame: fake_next_frame,
            goto: fake_goto,
            set_will_loop: fake_set_will_loop,
            close: fake_close,
            describe: fake_describe,
        }
    }

    const MOVIE: Bink = 0x1000 as Bink;

    #[test]
    fn switch_values() {
        for off in ["", "0", "off", " 0 ", "False"] {
            assert_eq!(SkipMode::parse(off), Some(SkipMode::Off), "{off:?}");
        }
        for on in ["1", "on", "true", "YES"] {
            assert_eq!(SkipMode::parse(on), Some(SkipMode::NonLooping), "{on:?}");
        }
        assert_eq!(SkipMode::parse("all"), Some(SkipMode::All));
        assert_eq!(SkipMode::parse("ALL"), Some(SkipMode::All));
        assert_eq!(SkipMode::parse("2"), None);
        assert_eq!(SkipMode::parse("everything"), None);
    }

    #[test]
    fn skip_or_forward_by_loop_state() {
        assert!(!SkipMode::Off.skips(Some(false)));
        assert!(!SkipMode::Off.skips(Some(true)));
        assert!(!SkipMode::Off.skips(None));
        assert!(SkipMode::NonLooping.skips(Some(false)));
        assert!(!SkipMode::NonLooping.skips(Some(true)));
        // Nothing said yet: not touched.
        assert!(!SkipMode::NonLooping.skips(None));
        assert!(SkipMode::All.skips(Some(false)));
        assert!(SkipMode::All.skips(Some(true)));
        assert!(SkipMode::All.skips(None));
    }

    #[test]
    fn library_names() {
        assert!(is_bink_dll("bink2test.dll"));
        assert!(is_bink_dll("BINK2W64.DLL"));
        assert!(!is_bink_dll("xmem.dll"));
        assert!(!is_bink_dll("bink.lib"));
    }

    #[test]
    fn a_movie_that_does_not_loop_ends_on_its_first_tick() {
        let s = Skipper::new(SkipMode::NonLooping, fake_api());
        // SAFETY: the fakes take any handle.
        unsafe {
            // The title's first ticks: it says it does not loop, asks if the
            // frame is due (it is, at once), advances, then advances again.
            s.set_will_loop(MOVIE, 0);
            assert_eq!(s.wait(MOVIE), 0);
            s.next_frame(MOVIE);
            assert_eq!(s.wait(MOVIE), 0);
            s.next_frame(MOVIE);
            s.next_frame(MOVIE);
            s.close(MOVIE);
        }
        // The jump replaces the first advance only; the clock is never read;
        // the movie is closed by the library.
        assert_eq!(
            calls(),
            [
                "loop 1000 0",
                "goto 1000 ffffffff 0",
                "next 1000",
                "next 1000",
                "close 1000"
            ]
        );
    }

    #[test]
    fn a_movie_in_the_world_plays_in_full() {
        let s = Skipper::new(SkipMode::NonLooping, fake_api());
        s.world.store(true, Relaxed);
        // SAFETY: the fakes take any handle.
        unsafe {
            s.set_will_loop(MOVIE, 0);
            assert_eq!(s.wait(MOVIE), 1, "the library says when");
            s.next_frame(MOVIE);
        }
        assert_eq!(calls(), ["loop 1000 0", "wait 1000", "next 1000"]);
        let all = Skipper::new(SkipMode::All, fake_api());
        all.world.store(true, Relaxed);
        assert!(all.skips(Some(false)), "`all` is for test runs and stays");
    }

    #[test]
    fn a_jump_the_library_refuses_is_tried_again_at_the_next_advance() {
        let s = Skipper::new(SkipMode::NonLooping, fake_api());
        STUCK.with(|c| c.set(true));
        // SAFETY: the fakes take any handle.
        unsafe {
            s.set_will_loop(MOVIE, 0);
            assert_eq!(s.wait(MOVIE), 0);
            s.next_frame(MOVIE);
            s.next_frame(MOVIE);
            STUCK.with(|c| c.set(false));
            s.next_frame(MOVIE);
            s.next_frame(MOVIE);
        }
        assert_eq!(
            calls(),
            [
                "loop 1000 0",
                "goto 1000 ffffffff 0",
                "goto 1000 ffffffff 0",
                "goto 1000 ffffffff 0",
                "next 1000"
            ]
        );
    }

    #[test]
    fn a_movie_that_loops_is_left_to_the_library() {
        let s = Skipper::new(SkipMode::NonLooping, fake_api());
        // SAFETY: the fakes take any handle.
        unsafe {
            s.set_will_loop(MOVIE, 1);
            assert_eq!(s.wait(MOVIE), 1);
            s.next_frame(MOVIE);
            assert_eq!(s.wait(MOVIE), 1);
        }
        assert_eq!(
            calls(),
            ["loop 1000 1", "wait 1000", "next 1000", "wait 1000"]
        );
    }

    #[test]
    fn the_title_changing_its_mind_about_looping_counts() {
        let s = Skipper::new(SkipMode::NonLooping, fake_api());
        // SAFETY: the fakes take any handle.
        unsafe {
            s.set_will_loop(MOVIE, 1);
            assert_eq!(s.wait(MOVIE), 1);
            s.set_will_loop(MOVIE, 0);
            assert_eq!(s.wait(MOVIE), 0);
            s.next_frame(MOVIE);
        }
        assert_eq!(
            calls(),
            [
                "loop 1000 1",
                "wait 1000",
                "loop 1000 0",
                "goto 1000 ffffffff 0"
            ]
        );
    }

    #[test]
    fn a_movie_whose_looping_is_unknown_is_left_alone() {
        let s = Skipper::new(SkipMode::NonLooping, fake_api());
        // SAFETY: the fakes take any handle.
        unsafe {
            assert_eq!(s.wait(MOVIE), 1);
            s.next_frame(MOVIE);
        }
        assert_eq!(calls(), ["wait 1000", "next 1000"]);
    }

    #[test]
    fn a_movie_the_clock_never_paces_is_left_alone() {
        let s = Skipper::new(SkipMode::NonLooping, fake_api());
        // SAFETY: the fakes take any handle.
        unsafe {
            s.set_will_loop(MOVIE, 0);
            s.next_frame(MOVIE);
            s.next_frame(MOVIE);
        }
        assert_eq!(calls(), ["loop 1000 0", "next 1000", "next 1000"]);
    }

    #[test]
    fn a_closed_movie_leaves_nothing_for_the_next_one_at_its_address() {
        let s = Skipper::new(SkipMode::NonLooping, fake_api());
        // SAFETY: the fakes take any handle.
        unsafe {
            s.set_will_loop(MOVIE, 0);
            assert_eq!(s.wait(MOVIE), 0);
            s.next_frame(MOVIE);
            s.close(MOVIE);
            // Same address, a new movie: it says nothing yet, so the
            // library paces it, and it is skipped only once it is known.
            assert_eq!(s.wait(MOVIE), 1);
            s.next_frame(MOVIE);
            s.set_will_loop(MOVIE, 0);
            assert_eq!(s.wait(MOVIE), 0);
            s.next_frame(MOVIE);
        }
        assert_eq!(
            calls(),
            [
                "loop 1000 0",
                "goto 1000 ffffffff 0",
                "close 1000",
                "wait 1000",
                "next 1000",
                "loop 1000 0",
                "goto 1000 ffffffff 0"
            ]
        );
    }

    #[test]
    fn movies_are_told_apart_by_handle() {
        let s = Skipper::new(SkipMode::NonLooping, fake_api());
        let other = 0x2000 as Bink;
        // SAFETY: the fakes take any handle.
        unsafe {
            s.set_will_loop(MOVIE, 0);
            s.set_will_loop(other, 1);
            assert_eq!(s.wait(MOVIE), 0);
            assert_eq!(s.wait(other), 1);
            s.next_frame(other);
            s.next_frame(MOVIE);
        }
        assert_eq!(
            calls(),
            [
                "loop 1000 0",
                "loop 2000 1",
                "wait 2000",
                "next 2000",
                "goto 1000 ffffffff 0"
            ]
        );
    }

    #[test]
    fn all_sends_a_looping_movie_to_its_end_once_then_leaves_it_paced() {
        let s = Skipper::new(SkipMode::All, fake_api());
        // SAFETY: the fakes take any handle.
        unsafe {
            s.set_will_loop(MOVIE, 1);
            assert_eq!(s.wait(MOVIE), 0);
            s.next_frame(MOVIE);
            // Now at its last frame; it loops on at the library's pace.
            assert_eq!(s.wait(MOVIE), 1);
            s.next_frame(MOVIE);
        }
        assert_eq!(
            calls(),
            [
                "loop 1000 1",
                "goto 1000 ffffffff 0",
                "wait 1000",
                "next 1000"
            ]
        );
    }

    #[test]
    fn off_changes_nothing() {
        let s = Skipper::new(SkipMode::Off, fake_api());
        // SAFETY: the fakes take any handle.
        unsafe {
            s.set_will_loop(MOVIE, 0);
            assert_eq!(s.wait(MOVIE), 1);
            s.next_frame(MOVIE);
            s.close(MOVIE);
        }
        assert_eq!(
            calls(),
            ["loop 1000 0", "wait 1000", "next 1000", "close 1000"]
        );
    }

    #[test]
    fn a_null_handle_is_forwarded_untracked() {
        let s = Skipper::new(SkipMode::All, fake_api());
        // SAFETY: the fakes take any handle.
        unsafe {
            s.set_will_loop(std::ptr::null_mut(), 0);
            assert_eq!(s.wait(std::ptr::null_mut()), 1);
            s.next_frame(std::ptr::null_mut());
            s.close(std::ptr::null_mut());
        }
        assert_eq!(calls(), ["loop 0 0", "wait 0", "next 0", "close 0"]);
        assert!(s.movies().is_empty());
    }

    /// The fake library's exports.
    fn fake_exports() -> HashMap<&'static str, usize> {
        HashMap::from([
            (
                "BinkWait",
                fake_wait as unsafe extern "system" fn(Bink) -> i32 as usize,
            ),
            (
                "BinkNextFrame",
                fake_next_frame as unsafe extern "system" fn(Bink) as usize,
            ),
            (
                "BinkGoto",
                fake_goto as unsafe extern "system" fn(Bink, u32, i32) as usize,
            ),
            (
                "BinkSetWillLoop",
                fake_set_will_loop as unsafe extern "system" fn(Bink, i32) as usize,
            ),
            (
                "BinkClose",
                fake_close as unsafe extern "system" fn(Bink) as usize,
            ),
            (
                "BinkOpenWithOptions",
                fake_close as unsafe extern "system" fn(Bink) as usize,
            ),
        ])
    }

    unsafe extern "system" fn fake_decoder(_: usize, done: usize, _: usize, _: usize) -> usize {
        done
    }

    /// Two sets of planes, colour at half the height: after a frame that is
    /// there all of them are told, after a wait in vain none.
    #[test]
    fn a_decoded_frame_is_told_as_written() {
        let mut buffers = vec![2u32, 1920, 1088, 960, 544, 0];
        for set in 0..2u32 {
            for plane in [(1, 1920), (2, 960), (3, 960), (0, 0), (0, 0)] {
                buffers.extend([(set * 8 + plane.0) << 24, 0, 0, plane.1]);
            }
        }
        let bind = |name| {
            let hook = wrap_decoder("Bink2Scarlett.dll", name, fake_decoder as Any as usize);
            assert_ne!(hook, fake_decoder as Any as usize);
            // SAFETY: the wrapper just asked for.
            unsafe { std::mem::transmute::<usize, Any>(hook) }
        };
        let (register, frame, wait) = (bind("BinkRegisterFrameBuffers"), bind("BinkDoFrame"), bind("BinkDoFrameAsyncWait"));
        let all = [
            (1 << 24, 1920 * 1088), (2 << 24, 960 * 544), (3 << 24, 960 * 544),
            (9 << 24, 1920 * 1088), (10 << 24, 960 * 544), (11 << 24, 960 * 544),
        ]
        .map(|(at, bytes): (u32, u32)| format!("written {at:x} {bytes}"));
        // SAFETY: the fakes take anything; the structure is the one above.
        unsafe {
            register(7, buffers.as_ptr() as usize, 0, 0);
            assert!(calls().is_empty());
            wait(7, 0, 0, 0);
            assert!(calls().is_empty());
            assert_eq!(wait(7, 1, 0, 0), 1);
            assert_eq!(calls(), all);
            frame(7, 0, 0, 0);
            assert_eq!(calls().len() % 6, 0);
            // Another film has none of them.
            let before = calls().len();
            frame(8, 0, 0, 0);
            assert!(calls().len() == before || calls().is_empty());
        }
        assert_eq!(wrap_decoder("xmem.dll", "BinkDoFrame", 0x1234), 0x1234);
        assert_eq!(wrap_decoder("bink2w64.dll", "BinkOpenWithOptions", 0x1234), 0x1234);
    }

    #[test]
    fn the_library_must_have_every_function_the_wrappers_forward_to() {
        let all = fake_exports();
        let found = |name: &str| all.get(name).copied();
        assert!(Skipper::from_exports(SkipMode::NonLooping, &found).is_some());
        let no_goto = |name: &str| all.get(name).copied().filter(|_| name != "BinkGoto");
        assert!(Skipper::from_exports(SkipMode::NonLooping, &no_goto).is_none());
    }

    /// An inner resolver that answers every import with one resolution.
    struct Fixed(Resolution);

    impl ImportResolver for Fixed {
        fn resolve(&self, _: &str, _: &ImportSymbol) -> Resolution {
            self.0
        }
    }

    fn name(n: &str) -> ImportSymbol {
        ImportSymbol::Name {
            hint: 0,
            name: n.into(),
        }
    }

    #[test]
    fn the_resolver_rewrites_only_the_titles_movie_library_imports() {
        const LIBRARY: &str = "bink2test.dll";
        let exports = || {
            let all = fake_exports();
            Box::new(move |dll: &str, export: &str| {
                assert_eq!(dll, LIBRARY);
                all.get(export).copied()
            })
        };
        let library = Resolution::Found {
            address: 0x1234,
            provenance: Provenance::Title,
        };

        // Off (the default): every answer is the inner resolver's.
        let inner = Fixed(library);
        let off = SkipMovies::new(&inner, exports(), SkipMode::Off);
        for symbol in ["BinkWait", "BinkNextFrame", "BinkSetWillLoop", "BinkClose"] {
            assert_eq!(off.resolve(LIBRARY, &name(symbol)), library, "{symbol}");
        }

        // On: the four wrapped functions change address, the rest and every
        // other kind of answer do not.
        let on = SkipMovies::new(&inner, exports(), SkipMode::NonLooping);
        let hooks = [
            (
                "BinkWait",
                wait_hook as unsafe extern "system" fn(Bink) -> i32 as usize,
            ),
            (
                "BinkNextFrame",
                next_frame_hook as unsafe extern "system" fn(Bink) as usize,
            ),
            (
                "BinkSetWillLoop",
                set_will_loop_hook as unsafe extern "system" fn(Bink, i32) as usize,
            ),
            (
                "BinkClose",
                close_hook as unsafe extern "system" fn(Bink) as usize,
            ),
        ];
        for (symbol, hook) in hooks {
            assert_eq!(
                on.resolve(LIBRARY, &name(symbol)),
                Resolution::Found {
                    address: hook,
                    provenance: Provenance::Title
                },
                "{symbol}"
            );
        }
        assert_eq!(on.resolve(LIBRARY, &name("BinkOpenWithOptions")), library);
        assert_eq!(on.resolve(LIBRARY, &ImportSymbol::Ordinal(7)), library);
        assert_eq!(on.resolve("xmem.dll", &name("BinkWait")), library);
        for other in [
            Resolution::Missing,
            Resolution::Found {
                address: 0x1234,
                provenance: Provenance::Hle,
            },
            Resolution::Found {
                address: 0x1234,
                provenance: Provenance::Host,
            },
        ] {
            let inner = Fixed(other);
            let on = SkipMovies::new(&inner, exports(), SkipMode::All);
            assert_eq!(on.resolve(LIBRARY, &name("BinkWait")), other);
        }
    }

    #[test]
    fn imports_are_not_touched_unless_the_switch_is_on_and_the_dll_is_a_movie_library() {
        let nothing = |_: &str| None;
        assert_eq!(
            wrap_import(SkipMode::Off, "bink2test.dll", "BinkWait", 0x1234, &nothing),
            0x1234
        );
        assert_eq!(
            wrap_import(SkipMode::All, "xmem.dll", "BinkWait", 0x1234, &nothing),
            0x1234
        );
        // Functions the wrappers do not replace keep the library's address.
        assert_eq!(
            wrap_import(
                SkipMode::All,
                "bink2w64.dll",
                "BinkOpenWithOptions",
                0x1234,
                &nothing
            ),
            0x1234
        );
    }
}
