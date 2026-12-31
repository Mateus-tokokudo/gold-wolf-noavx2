//! Hash policy shared by offline translation, live loads and PSO replay.
//! programs.txt: prefix, comma-separated lowering options, compute/pixel
//! loop bounds, then 1819 word count (zero means cold).
use std::{collections::HashMap, sync::OnceLock};

#[cfg(not(test))]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_LEGACY_SHADERS").is_none_or(|v| v != "1"))
}

#[cfg(test)]
pub fn enabled() -> bool { CLEAN.get() }

/// A step behind the translation, and what it does to the words.
type Step = (&'static str, fn(&mut Vec<u32>));

/// The steps behind the translation that a program can ask for, in their order.
/// Each looks for the exact form that the translation gives.
///
/// `e5` is none of them: it marks the program that the title also draws into
/// R9G9B9E5. Its colour becomes those bits when a pipeline for such a target is
/// made (`GraphicsRecipe`), so its pipeline for RGBA16F writes a colour.
const STEPS: [Step; 7] = [
    ("quad", crate::picture::quad),
    ("cap", crate::picture::cascade),
    ("hiz", crate::picture::overread),
    ("fog", |words| crate::picture::fog(words)),
    ("fognan", crate::picture::fog_nan),
    ("noraw", |words| crate::picture::noraw(words)),
    ("taa", |words| _ = crate::tile::apply(words)),
];

/// Makes the words of a translation the program that runs: the steps it asks
/// for, the carries, and in the end no sum twice (`crate::spirv::cse`), which
/// would hide the form that a step looks for. Returns the steps that found
/// nothing to change: each is a repair that this program does not have.
pub fn finish(program: Program, words: &mut Vec<u32>) -> Vec<&'static str> {
    let mut lost = Vec::new();
    let mut tile = false;
    // Without a line of its own too: read by a plain shuffle, the helper
    // pixels at a triangle's edge are 0 on AMD.
    if !program.has("quad") && is_pixel(words) {
        let mut repaired = words.clone();
        crate::picture::quad(&mut repaired);
        if shuffles(&repaired) < shuffles(words) {
            *words = repaired;
        }
    }
    for (name, step) in STEPS {
        if program.has(name) {
            let before = words.clone();
            step(words);
            let changed = *words != before;
            tile |= changed && name == "taa";
            if !changed {
                lost.push(name);
            }
        }
    }
    crate::carry_mask::before_carry(words);
    // The tile stays word for word what was measured in the game.
    if !tile {
        crate::spirv::cse::finished(words);
    }
    lost
}

fn operations(words: &[u32]) -> impl Iterator<Item = &[u32]> {
    let mut at = 5;
    std::iter::from_fn(move || {
        let length = (*words.get(at)? >> 16) as usize;
        let one = words.get(at..at + length.max(1))?;
        at += length.max(1);
        Some(one)
    })
}

/// `OpEntryPoint` of a `Fragment` program.
fn is_pixel(words: &[u32]) -> bool {
    operations(words).find(|o| o[0] as u16 == 15).is_some_and(|o| o.get(1) == Some(&4))
}

/// `OpGroupNonUniformShuffle`.
fn shuffles(words: &[u32]) -> usize {
    operations(words).filter(|o| o[0] as u16 == 345).count()
}

#[derive(Default, Clone, Copy)]
pub struct Program {
    pub options: &'static str,
    pub loops: u32,
    pub pixel: u32,
    pub words: u32,
}

impl Program {
    pub fn has(self, name: &str) -> bool {
        self.options.split(',').any(|s| s == name)
    }

    /// Why this program is left out, if it is: `off`, for programs that our
    /// translation does not get right yet. A dispatch of one does nothing, as
    /// of one that cannot be translated. Take the line out of programs.txt (or
    /// give it its real options) once the program runs as on the console.
    pub fn left_out(self) -> Option<&'static str> {
        self.has("off").then_some("left out: our translation of it is not right yet (off in programs.txt)")
    }

    pub fn filename(hash: &str) -> String {
        let form = match rays(hash) {
            Some(_) => "rays1",
            // The files named clean4 hold it packed for every target.
            None if get(hash).has("e5") => "clean5",
            None => "clean4",
        };
        format!("{}.{form}-{}.owc", &hash[..32], env!("OLDWOLF_SPIRV_V2_STAMP"))
    }
}

pub fn table() -> &'static HashMap<u64, Program> {
    static MAP: OnceLock<HashMap<u64, Program>> = OnceLock::new();
    MAP.get_or_init(|| include_str!("programs.txt").lines().map(|line| {
        let mut fields = line.split_ascii_whitespace();
        let id = u64::from_str_radix(fields.next().unwrap(), 16).unwrap();
        let options = fields.next().unwrap();
        let mut number = || fields.next().unwrap().parse().unwrap();
        (id, Program { options, loops: number(), pixel: number(), words: number() })
    }).collect())
}

pub fn get(hash: &str) -> Program {
    let program = hash.get(..16).and_then(|s| u64::from_str_radix(s, 16).ok())
        .and_then(|id| table().get(&id)).copied().unwrap_or_default();
    match rays(hash) {
        Some(options) => Program { options, ..program },
        None => program,
    }
}

#[cfg(test)]
thread_local! {
    static CLEAN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `run` as the package does it, for a test: [`enabled`] on this thread.
#[cfg(test)]
pub fn with_clean<T>(run: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) { CLEAN.set(self.0); }
    }
    let _restore = Restore(CLEAN.replace(true));
    run()
}

thread_local! {
    static RAYS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static V4: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The options with which this program's rays hit, if they do here
/// (`crate::ray_light`).
pub fn rays(hash: &str) -> Option<&'static str> {
    let on = RAYS.get().unwrap_or_else(crate::ray_light::wanted);
    crate::ray_light::options(hash).filter(|_| on)
}

/// `run` with the ray programs of one kind, whatever the setting says.
pub fn with_rays<T>(on: bool, run: impl FnOnce() -> T) -> T {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) { RAYS.set(self.0); }
    }
    let _restore = Restore(RAYS.replace(Some(on)));
    run()
}

pub fn v4() -> bool { V4.get() }

pub fn with_v4<T>(on: bool, run: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) { V4.set(self.0); }
    }
    let _restore = Restore(V4.replace(on));
    run()
}

#[test]
fn unique_programs() {
    assert_eq!(table().len(), include_str!("programs.txt").lines().count());
    assert!(get("22f4971293b8fdcc").has("taa"));
    assert_eq!(get("03447d6560cfe6c3").loops, 8192);
    assert_eq!(table().values().filter(|p| p.has("less") || p.has("greater")).count(), 13);
}

/// These 24 were refused by the older translation, so no run had them until the
/// package. One of them, d8c9e15d, changes the list of the instances that are
/// drawn, and its sum over the wave reads idle lanes.
#[test]
fn programs_that_are_not_right_yet_are_left_out() {
    assert!(get("d8c9e15d0cff066f").left_out().is_some());
    assert!(get("22f4971293b8fdcc").left_out().is_none() && Program::default().left_out().is_none());
    assert_eq!(table().values().filter(|p| p.has("off")).count(), 24);
    assert!(table().values().all(|p| !p.has("off") || p.options == "off"), "`off` stands alone");
}

/// The words of a file of ours, or none of a program that was refused.
#[cfg(test)]
fn module(path: &std::path::Path) -> Option<Vec<u32>> {
    let bytes = std::fs::read(path).unwrap();
    let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    words.iter().position(|&w| w == 0x0723_0203).map(|at| words[at..].to_vec())
}

/// The fog's repair looks for `0x140 >> 5` right in front of a read. Without the
/// same sum twice it is somewhere above, so the steps have to come first.
#[test]
fn the_steps_come_before_the_same_sum_is_made_once() {
    let mut w = vec![0x0723_0203, 0x0001_0500, 0, 100, 0];
    let mut op = |code: u32, args: &[u32]| crate::picture::emit(&mut w, code, args);
    op(15, &[5, 20, 0]);
    op(71, &[90, 0]);
    op(20, &[1]);
    op(21, &[2, 32, 0]);
    op(22, &[3, 32]);
    op(23, &[4, 3, 4]);
    for (id, value) in [(10, 0), (11, 5), (12, 0x140), (13, 0x180)] {
        op(43, &[2, id, value]);
    }
    op(54, &[5, 20, 0, 6]);
    op(248, &[21]);
    op(194, &[2, 30, 12, 11]);
    for id in 31..37 {
        op(128, &[2, id, id - 1, 30]);
    }
    for (at, offset) in [(40, 12), (60, 13)] {
        op(194, &[2, at, offset, 11]);
        op(61, &[7, at + 1, at]);
        op(95, &[4, at + 2, at + 1, 10]);
        for lane in 0..3 {
            op(81, &[3, at + 3 + lane, at + 2, lane]);
            op(124, &[2, at + 7 + lane, at + 3 + lane]);
        }
    }
    op(62, &[90, 67]);
    op(253, &[]);
    op(56, &[]);

    let fog = Program { options: "v4,fognan", ..Default::default() };
    let mut right = w.clone();
    assert!(finish(fog, &mut right).is_empty());
    let count = |w: &[u32], code: u16| crate::picture::instructions(w).filter(|a| a[0] as u16 == code).count();
    assert_eq!(count(&right, 169), 4, "the four numbers are zero where the light is none");
    assert_eq!((count(&w, 194), count(&right, 194)), (3, 2), "and the sum that was there twice is there once");

    let mut wrong = w.clone();
    assert_eq!(crate::spirv::cse::finished(&mut wrong), 1);
    assert_eq!(finish(fog, &mut wrong), ["fognan"], "the step says that it found nothing");
}

/// `OLDWOLF_CONTAINERS=<folder>` with programs of the title and
/// `OLDWOLF_CLEAN2=<folder>` with their files as the game was tested with, from
/// before `crate::spirv::cse`: each program made now is that one, shorter.
#[test]
#[ignore = "needs programs of the title"]
fn a_program_of_the_package_is_the_tested_one_made_shorter() {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    let folder = |name: &str| std::path::PathBuf::from(std::env::var_os(name).expect(name));
    let files = |of: &std::path::Path| std::fs::read_dir(of).unwrap().map(|e| e.unwrap().path()).collect::<Vec<_>>();
    let tested: HashMap<String, std::path::PathBuf> = files(&folder("OLDWOLF_CLEAN2")).into_iter()
        .filter_map(|path| Some((path.file_name()?.to_str()?.split_once(".clean2-")?.0.to_owned(), path)))
        .collect();
    let titles = files(&folder("OLDWOLF_CONTAINERS"));
    let made = tempfile::tempdir().unwrap();
    let (next, same, without, shorter) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
    let wrong = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|scope| for _ in 0..2 {
        scope.spawn(|| while let Some(path) = titles.get(next.fetch_add(1, Relaxed)) {
            let container = std::fs::read(path).unwrap();
            let hash = blake3::hash(&container).to_hex();
            let Some(old) = tested.get(&hash[..32]).and_then(|path| module(path)) else {
                without.fetch_add(1, Relaxed);
                continue;
            };
            let program = with_clean(|| crate::direct::bindless::Prepared::load_unthrottled(made.path(), &container)).unwrap();
            let at = program.cached_path().unwrap();
            let mut new = module(at).unwrap();
            if get(&hash).has("e5") {
                crate::picture::e5_pack(&mut new);
            }
            std::fs::remove_file(at).unwrap();
            let mut wanted = old.clone();
            crate::carry_mask::before_carry(&mut wanted);
            if !get(&hash).has("taa") {
                shorter.fetch_add(usize::from(crate::spirv::cse::finished(&mut wanted) > 0), Relaxed);
            }
            if new == wanted {
                same.fetch_add(1, Relaxed);
            } else {
                wrong.lock().unwrap().push(format!("{} {} old={} wanted={} new={}", &hash[..16], get(&hash).options, old.len(), wanted.len(), new.len()));
            }
        });
    });
    let wrong = wrong.into_inner().unwrap();
    wrong.iter().for_each(|line| println!("{line}"));
    println!("same={} shorter={} other={} without a tested file={}", same.load(Relaxed), shorter.load(Relaxed), wrong.len(), without.load(Relaxed));
    assert!(same.load(Relaxed) > 0 && wrong.is_empty());
}

/// The hair copy (`f79e8a2e`) has a pipeline for R9G9B9E5, which FSR's picture
/// is, and one for RGBA16F, the title's own upscaler's. Packed for both, the
/// bits went into the red of RGBA16F: people glowed red.
#[test]
fn only_a_shared_exponent_target_takes_packed_bits() {
    let hash = format!("{:0<64}", "f79e8a2e8c379374");
    let program = get(&hash);
    assert!(program.has("e5"));
    assert!(Program::filename(&hash).contains(".clean5-"), "not the packed file of an older package");

    // A colour of four floats written to location 0.
    let mut w = vec![0x0723_0203, 0x0001_0500, 0, 100, 0];
    let mut op = |code: u32, args: &[u32]| crate::picture::emit(&mut w, code, args);
    op(11, &[1, u32::from_le_bytes(*b"GLSL"), u32::from_le_bytes(*b".std"), u32::from_le_bytes(*b".450"), 0]);
    op(15, &[4, 20, 0, 9]);
    op(71, &[9, 30, 0]);
    op(20, &[2]);
    op(21, &[3, 32, 0]);
    op(22, &[4, 32]);
    op(23, &[5, 4, 4]);
    op(32, &[6, 3, 5]);
    op(32, &[7, 3, 4]);
    for channel in 0..4 {
        op(43, &[3, 10 + channel, channel]);
        op(43, &[4, 14 + channel, (0.25 * channel as f32).to_bits()]);
    }
    op(59, &[6, 9, 3]);
    op(54, &[8, 20, 0, 19]);
    op(248, &[21]);
    for channel in 0..4 {
        op(65, &[7, 30 + channel, 9, 10 + channel]);
        op(62, &[30 + channel, 14 + channel]);
    }
    op(253, &[]);
    op(56, &[]);

    // The type of what the output variable points at.
    let written = |w: &[u32]| {
        let pointer = crate::picture::instructions(w).find(|a| a[0] as u16 == 59 && a[2] == 9).unwrap()[1];
        crate::picture::instructions(w).find(|a| a[0] as u16 == 32 && a[1] == pointer).unwrap()[3]
    };
    assert!(finish(program, &mut w).iter().all(|step| *step != "e5"));
    assert_eq!(written(&w), 5, "the file holds the colour");
    let mut bits = w.clone();
    crate::picture::e5_pack(&mut bits);
    assert_eq!(written(&bits), 3, "R9G9B9E5 takes one whole number");
    let once = bits.clone();
    crate::picture::e5_pack(&mut bits);
    assert_eq!(bits, once, "a file that is packed already stays as it is");
}

#[test]
fn rays_that_hit_are_a_form_of_their_own() {
    let probe = format!("{:0<64}", "3592426e3e9142d826b0d01bd3d53f0a");
    let other = format!("{:0<64}", "22f4971293b8fdcc");
    let clean = Program::filename(&probe);
    assert!(clean.contains(".clean4-"), "off by itself");
    let before = get(&probe);
    with_rays(true, || {
        let now = get(&probe);
        assert_eq!((now.loops, now.pixel, now.words), (before.loops, before.pixel, before.words));
        assert!(now.has("v2") && now.has("wave") && !now.has("miss") && !now.has("noraw"));
        assert!(Program::filename(&probe).contains(".rays1-"));
        assert_eq!(get(&other).options, with_rays(false, || get(&other).options));
        assert!(Program::filename(&other).contains(".clean4-"));
        assert_eq!(with_rays(false, || Program::filename(&probe)), clean);
    });
    assert_eq!(Program::filename(&probe), clean);
    assert_eq!(get(&probe).options, before.options);
}
