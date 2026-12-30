//! What a frame has in common with the ones before it (`CORE2_REUSE_COUNT`).
//!
//! It counts and changes nothing. While the switch is on, every report has a
//! line with the descriptors the recorders looked at, by kind, and once in
//! [`EVERY`] title frames [`FRAMES`] of them in a row are looked at closely:
//! what each command of the last [`COMMAND_FRAMES`] is made of ([`Makeup`]),
//! and what the descriptors said that were not as the tables had them.
//!
//! Commands are compared a whole frame with a whole frame, in any order: one
//! counts as the same if the other frame has one like it anywhere. So the
//! numbers are the most that keeping recorded commands could save.
//!
//! A command is noted once its segment is recorded, which is not in
//! `record_ms`. The recorders' processor time does have it.

use std::{
    hash::{DefaultHasher, Hash, Hasher},
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicU64, Ordering},
    },
};

use victory_shader::native::RootType;

use super::{
    super::{
        Command, Device, RecordedList, Resource, bindless, descriptors,
        reach::{Reach, Run},
    },
    lock,
};
use crate::spirv::lower::PushWord;

/// Title frames from one close look to the next.
const EVERY: u64 = 256;
/// Frames of a close look, and how many at its end have their commands noted.
const FRAMES: usize = 9;
const COMMAND_FRAMES: usize = 4;
/// Frames until it is worked out: the recorders are behind the title.
const LATE: u64 = 4;

/// Kinds of descriptors in the log.
pub(in crate::direct) const KINDS: [&str; 9] = [
    "constant", "raw_buffer", "typed_buffer", "written_buffer", "image", "written_image", "sampler", "address", "nothing",
];

pub(super) fn on() -> bool {
    crate::live::on(crate::live::Id::Core2ReuseCount)
}

/// The parts of a command.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(in crate::direct) enum Of {
    /// The program, and the size of the draw or dispatch.
    Program,
    /// Targets and fixed state.
    State,
    /// Memory of vertices, indices and indirect arguments.
    Geometry,
    /// Root constants.
    Constants,
    /// Root addresses.
    Addresses,
    /// Where its tables are.
    Tables,
    /// What the descriptors name that its program reads at known places.
    ConstantViews,
    BufferViews,
    Images,
    /// What stands in the tables that the program indexes itself.
    Indexed,
}

const PARTS: usize = 10;

/// One number for each part ([`Of`]).
type Numbers = [u64; PARTS];

/// What a command is made of, while it is being put together.
#[derive(Default)]
pub(in crate::direct) struct Makeup([DefaultHasher; PARTS]);

impl Makeup {
    pub(in crate::direct) fn add(&mut self, of: Of, value: impl Hash) {
        value.hash(&mut self.0[of as usize]);
    }

    /// Memory of a command that is not behind a descriptor.
    pub(in crate::direct) fn memory(&mut self, resource: &Resource, offset: u64) {
        let start = resource.guest_address();
        self.add(Of::Geometry, (start.is_some(), start.unwrap_or(std::ptr::from_ref(resource).addr() as u64), offset));
    }

    /// The push constants of a program, each by what the title gave for it.
    pub(in crate::direct) fn push(&mut self, words: &[PushWord], base: u32, push: &[u32]) {
        for word in words {
            let Some(&value) = push.get((base + word.index) as usize) else { continue };
            let of = match word.root {
                RootType::Constants => Of::Constants,
                RootType::Descriptor => Of::Addresses,
                _ => Of::Tables,
            };
            self.add(of, value);
        }
    }

    pub(in crate::direct) fn tables(&mut self, known: &[u64], indexed: &Reach) {
        self.add(Of::Tables, (known, indexed.single(), indexed.runs()));
    }

    fn numbers(&self) -> Numbers {
        std::array::from_fn(|part| self.0[part].finish())
    }
}

/// What has to be the same, by its name in the log.
const LOOKS: [(&str, &[Of]); 14] = {
    use Of::*;
    [
        ("program", &[Program]),
        ("state", &[Program, State]),
        ("geometry", &[Program, State, Geometry]),
        ("| all these and constants", &[Program, State, Geometry, Constants]),
        ("addresses", &[Program, State, Geometry, Addresses]),
        ("tables", &[Program, State, Geometry, Tables]),
        ("constant_views", &[Program, State, Geometry, ConstantViews]),
        ("buffer_views", &[Program, State, Geometry, BufferViews]),
        ("images", &[Program, State, Geometry, Images]),
        ("indexed", &[Program, State, Geometry, Indexed]),
        ("| views", &[Program, State, Geometry, ConstantViews, BufferViews, Images]),
        (
            "all_but_tables_and_indexed",
            &[Program, State, Geometry, Constants, Addresses, ConstantViews, BufferViews, Images],
        ),
        (
            "all_but_tables",
            &[Program, State, Geometry, Constants, Addresses, ConstantViews, BufferViews, Images, Indexed],
        ),
        (
            "all",
            &[Program, State, Geometry, Constants, Addresses, Tables, ConstantViews, BufferViews, Images, Indexed],
        ),
    ]
};

const DRAW: usize = 0;
const DISPATCH: usize = 1;

/// A list the title gave to a queue, and in which frame.
struct Executed {
    list: usize,
    commands: usize,
    /// Keeps the address from being given to another list.
    _same: Weak<RecordedList>,
}

/// A close look at some frames.
struct Capture {
    first: u64,
    /// By frame, then draws and dispatches.
    commands: [[Vec<Numbers>; 2]; COMMAND_FRAMES],
    /// Kind and words of the descriptors that had changed.
    changed: [Vec<(u8, u64)>; FRAMES],
    lists: Vec<Executed>,
}

impl Capture {
    fn new(first: u64) -> Self {
        Self { first, commands: Default::default(), changed: Default::default(), lists: Vec::new() }
    }
}

static CAPTURE: Mutex<Option<Box<Capture>>> = Mutex::new(None);

const NEVER: u64 = u64::MAX;
/// The first title frame of the first close look.
static FROM: AtomicU64 = AtomicU64::new(NEVER);

/// The title presented; what it does from now on belongs to `frame`.
pub(super) fn begin(frame: u64) {
    if !on() {
        if FROM.swap(NEVER, Ordering::Relaxed) != NEVER {
            *lock(&CAPTURE) = None;
        }
        return;
    }
    let from = FROM.load(Ordering::Relaxed);
    if from == NEVER {
        FROM.store(frame + 1, Ordering::Relaxed);
        return;
    }
    const LAST: u64 = FRAMES as u64 + LATE;
    match frame.checked_sub(from).map(|since| since % EVERY) {
        Some(0) => *lock(&CAPTURE) = Some(Box::new(Capture::new(frame))),
        Some(LAST) => {
            let Some(capture) = lock(&CAPTURE).take() else { return };
            // Tens of milliseconds, which the title's thread does not have.
            let _ = std::thread::Builder::new().name("oldwolf-reuse-count".into()).spawn(move || {
                for line in lines(&capture) {
                    eprintln!("{line}");
                }
            });
        }
        _ => {}
    }
}

/// The first frame of the close look that `frame` is in, and its place there.
fn place(from: u64, frame: u64) -> Option<(u64, usize)> {
    let at = frame.checked_sub(from)? % EVERY;
    (at < FRAMES as u64).then(|| (frame - at, at as usize))
}

fn place_now(frame: u64) -> Option<(u64, usize)> {
    place(FROM.load(Ordering::Relaxed), frame).filter(|_| on())
}

fn with_capture(first: u64, note: impl FnOnce(&mut Capture)) {
    if let Some(capture) = lock(&CAPTURE).as_deref_mut().filter(|capture| capture.first == first) {
        note(capture);
    }
}

/// The title gave `lists` to a queue.
pub(super) fn executed(frame: u64, lists: &[Arc<RecordedList>]) {
    let Some((first, _)) = place_now(frame) else { return };
    let lists = lists.iter().map(|list| Executed {
        list: Arc::as_ptr(list).addr(),
        commands: list.len(),
        _same: Arc::downgrade(list),
    });
    with_capture(first, |capture| capture.lists.extend(lists));
}

/// The commands of a segment that is recorded.
pub(super) fn recorded(owner: &Device, frame: u64, commands: &[&Command]) {
    let Some((first, at)) = place_now(frame) else { return };
    let Some(at) = at.checked_sub(FRAMES - COMMAND_FRAMES) else { return };
    let mut noted: [Vec<Numbers>; 2] = Default::default();
    {
        let tables = owner.views.read().unwrap_or_else(|e| e.into_inner());
        // Draws in a row name the same tables.
        let mut runs = descriptors::FastMap::<Run, u64>::default();
        for command in commands {
            let (kind, mut makeup, known, indexed) = match command {
                Command::NativeDraw(d) => (DRAW, d.makeup(), d.static_sync_handles(), d.dynamic_sync_handles()),
                Command::NativeDispatch(d) => (DISPATCH, d.makeup(), d.static_sync_handles(), d.dynamic_sync_handles()),
                _ => continue,
            };
            for &at in known {
                let (kind, view) = tables.named(at);
                let of = match kind {
                    0 => Of::ConstantViews,
                    1..=3 | 7 => Of::BufferViews,
                    _ => Of::Images,
                };
                makeup.add(of, (kind, view));
            }
            for &at in indexed.single() {
                makeup.add(Of::Indexed, tables.named(at));
            }
            for &run in indexed.runs() {
                let run = *runs.entry(run).or_insert_with(|| {
                    let mut hasher = DefaultHasher::new();
                    run.slots().for_each(|at| tables.named(at).hash(&mut hasher));
                    hasher.finish()
                });
                makeup.add(Of::Indexed, run);
            }
            noted[kind].push(makeup.numbers());
        }
    }
    with_capture(first, |capture| {
        for (all, noted) in capture.commands[at].iter_mut().zip(noted) {
            all.extend(noted);
        }
    });
}

/// Descriptors a recorder brought up to date for one segment, those at known
/// places first and then those in tables a program indexes itself.
pub(in crate::direct) struct Seen {
    frame: u64,
    looked: [u64; 2],
    changed: [[u64; KINDS.len()]; 2],
    words: Option<Vec<(u8, u64)>>,
}

impl Seen {
    pub(super) fn new(frame: u64) -> Option<Box<Self>> {
        on().then(|| {
            let words = place_now(frame).map(|_| Vec::new());
            Box::new(Self { frame, looked: [0; 2], changed: Default::default(), words })
        })
    }

    /// One descriptor. `changed`: its kind and its words, if the tables did
    /// not have it as it is.
    pub(in crate::direct) fn note(&mut self, indexed: bool, changed: Option<(usize, u64)>) {
        self.looked[usize::from(indexed)] += 1;
        if let Some((kind, words)) = changed {
            self.changed[usize::from(indexed)][kind] += 1;
            if let Some(all) = &mut self.words {
                all.push((kind as u8, words));
            }
        }
    }

    pub(super) fn count(self) {
        for (at, looked) in self.looked.into_iter().enumerate() {
            LOOKED[at].fetch_add(looked, Ordering::Relaxed);
        }
        for (all, changed) in CHANGED.iter().flatten().zip(self.changed.into_iter().flatten()) {
            all.fetch_add(changed, Ordering::Relaxed);
        }
        if let Some(words) = self.words
            && let Some((first, at)) = place_now(self.frame)
        {
            with_capture(first, |capture| capture.changed[at].extend(words));
        }
    }
}

static LOOKED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static CHANGED: [[AtomicU64; KINDS.len()]; 2] = [const { [const { AtomicU64::new(0) }; KINDS.len()] }; 2];

/// With the core's own report: what the recorders looked at since the last.
pub(super) fn report(frame: u64) {
    static LAST: Mutex<Option<(u64, Vec<u64>)>> = Mutex::new(None);
    let mut last = lock(&LAST);
    if !on() {
        *last = None;
        return;
    }
    let now: Vec<u64> = LOOKED
        .iter()
        .chain(CHANGED.iter().flatten())
        .chain([&bindless::TEXEL_VIEWS_MADE])
        .map(|count| count.load(Ordering::Relaxed))
        .collect();
    if let Some((before_frame, before)) = last.as_ref().filter(|(before, _)| frame > *before) {
        let frames = (frame - before_frame) as f64;
        let per: Vec<f64> = now.iter().zip(before).map(|(now, before)| (now - before) as f64 / frames).collect();
        let kinds = |from: usize| -> String {
            let each = KINDS.iter().zip(&per[from..]).map(|(name, n)| format!(" {name}={n:.0}"));
            each.collect()
        };
        eprintln!(
            "oldwolf reuse slots per frame | frame={frame} known: looked={:.0} changed={:.0}:{} | indexed: looked={:.0} changed={:.0}:{} | texel_views_made={:.0}",
            per[0],
            per[2..2 + KINDS.len()].iter().sum::<f64>(),
            kinds(2),
            per[1],
            per[2 + KINDS.len()..2 + 2 * KINDS.len()].iter().sum::<f64>(),
            kinds(2 + KINDS.len()),
            per[2 + 2 * KINDS.len()],
        );
    }
    *last = Some((frame, now));
}

fn lines(capture: &Capture) -> Vec<String> {
    let mut lines = command_lines(capture.first + (FRAMES - COMMAND_FRAMES) as u64, &capture.commands);
    lines.push(changed_line(capture.first, &capture.changed));
    let mut seen = descriptors::FastSet::<usize>::default();
    let (mut again, mut commands_again) = (0, 0);
    for list in &capture.lists {
        if !seen.insert(list.list) {
            again += 1;
            commands_again += list.commands;
        }
    }
    lines.push(format!(
        "oldwolf reuse lists | frames={}+{FRAMES} lists={} commands={} | executed again without being recorded again: lists={again} commands={commands_again}",
        capture.first,
        capture.lists.len(),
        capture.lists.iter().map(|list| list.commands).sum::<usize>(),
    ));
    lines
}

/// How many of `now` have one of their own in `before`. Both in order.
fn common(now: &[u64], before: &[u64]) -> usize {
    let (mut a, mut b, mut same) = (0, 0, 0);
    while a < now.len() && b < before.len() {
        match now[a].cmp(&before[b]) {
            std::cmp::Ordering::Less => a += 1,
            std::cmp::Ordering::Greater => b += 1,
            std::cmp::Ordering::Equal => (a, b, same) = (a + 1, b + 1, same + 1),
        }
    }
    same
}

/// For draws and dispatches, one, two and three frames back: how many have
/// the parts of each look the same.
fn command_lines(first: u64, frames: &[[Vec<Numbers>; 2]]) -> Vec<String> {
    let mut lines = Vec::new();
    for (kind, name) in [(DRAW, "draws"), (DISPATCH, "dispatches")] {
        // By look, then by frame.
        let keys: Vec<Vec<Vec<u64>>> = LOOKS
            .iter()
            .map(|(_, of)| {
                let key = |numbers: &Numbers| {
                    let mut hasher = DefaultHasher::new();
                    of.iter().for_each(|&of| numbers[of as usize].hash(&mut hasher));
                    hasher.finish()
                };
                let frame = |frame: &[Vec<Numbers>; 2]| {
                    let mut keys: Vec<u64> = frame[kind].iter().map(key).collect();
                    keys.sort_unstable();
                    keys
                };
                frames.iter().map(frame).collect()
            })
            .collect();
        for back in 1..frames.len() {
            let pairs = (frames.len() - back) as f64;
            let total = frames[back..].iter().map(|frame| frame[kind].len()).sum::<usize>() as f64 / pairs;
            let looks = LOOKS.iter().zip(&keys).map(|((name, _), keys)| {
                let same: usize = (back..frames.len()).map(|at| common(&keys[at], &keys[at - back])).sum();
                format!(" {name}={:.0}", same as f64 / pairs)
            });
            lines.push(format!(
                "oldwolf reuse commands | frames={first}+{} back={back} {name}={total:.0} the same:{}",
                frames.len(),
                looks.collect::<String>(),
            ));
        }
    }
    lines
}

/// Of the last frame's changed descriptors, by kind: all of them, those that
/// said the same somewhere one frame before, in any frame before, and there or
/// earlier in the frame.
fn changed_line(first: u64, frames: &[Vec<(u8, u64)>]) -> String {
    let mut counts = [[0usize; 4]; KINDS.len()];
    if let [before @ .., last] = frames {
        let one: descriptors::FastSet<u64> = before.last().into_iter().flatten().map(|&(_, words)| words).collect();
        let any: descriptors::FastSet<u64> = before.iter().flatten().map(|&(_, words)| words).collect();
        let mut met = any.clone();
        for &(kind, words) in last {
            let count = &mut counts[usize::from(kind)];
            count[0] += 1;
            count[1] += usize::from(one.contains(&words));
            count[2] += usize::from(any.contains(&words));
            count[3] += usize::from(!met.insert(words));
        }
    }
    let kinds = KINDS.iter().zip(&counts).filter(|(_, count)| count[0] != 0);
    let kinds: String = kinds.map(|(name, [n, one, any, met])| format!(" {name}={n}/{one}/{any}/{met}")).collect();
    format!(
        "oldwolf reuse changed | frame={} changed / the same words one frame before / in the {} before / there or earlier in the frame:{kinds}",
        first + frames.len() as u64 - 1,
        frames.len() - 1,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_command_counts_once_for_each_like_it() {
        assert_eq!(common(&[1, 2, 2, 3], &[2, 2, 2, 4]), 2);
        assert_eq!(common(&[2, 2, 2], &[1, 2]), 1);
        assert_eq!(common(&[], &[1]), 0);
        assert_eq!(common(&[5, 6], &[5, 6]), 2);
    }

    #[test]
    fn a_close_look_comes_round() {
        assert_eq!(place(10, 9), None);
        assert_eq!(place(10, 10), Some((10, 0)));
        assert_eq!(place(10, 10 + FRAMES as u64 - 1), Some((10, FRAMES - 1)));
        assert_eq!(place(10, 10 + FRAMES as u64), None);
        assert_eq!(place(10, 10 + EVERY + 3), Some((10 + EVERY, 3)));
        assert_eq!(place(NEVER, 5), None);
        const { assert!(FRAMES as u64 + LATE < EVERY && COMMAND_FRAMES <= FRAMES) };
    }

    /// The number behind `name` in a line.
    fn number(line: &str, name: &str) -> f64 {
        let from = line.find(&format!(" {name}=")).unwrap_or_else(|| panic!("no {name} in {line}")) + name.len() + 2;
        line[from..].split_whitespace().next().unwrap().parse().unwrap()
    }

    #[test]
    fn commands_are_matched_by_what_they_are_made_of() {
        let made = |change: &[(Of, u64)]| {
            let mut makeup = Makeup::default();
            makeup.add(Of::Program, 7u64);
            for &(of, value) in change {
                makeup.add(of, value);
            }
            makeup.numbers()
        };
        // One stays, one has its tables elsewhere, one another constant
        // buffer, and one is not in the frame before.
        let frame = |turn: u64| {
            let draws = vec![
                made(&[(Of::State, 1)]),
                made(&[(Of::State, 2), (Of::Tables, turn)]),
                made(&[(Of::State, 3), (Of::ConstantViews, turn)]),
                made(&[(Of::State, 100 + turn)]),
            ];
            [draws, Vec::new()]
        };
        let lines = command_lines(50, &[frame(0), frame(1), frame(2)]);
        assert_eq!(lines.len(), 4);
        for line in &lines[..2] {
            assert_eq!(number(line, "draws"), 4.0);
            assert_eq!(number(line, "program"), 4.0);
            assert_eq!(number(line, "state"), 3.0);
            assert_eq!(number(line, "tables"), 2.0);
            assert_eq!(number(line, "constant_views"), 2.0);
            assert_eq!(number(line, "all_but_tables"), 2.0);
            assert_eq!(number(line, "all"), 1.0);
        }
        assert!(lines[1].contains("back=2"));
        assert_eq!(number(&lines[2], "dispatches"), 0.0);
    }

    #[test]
    fn changed_descriptors_are_looked_for_in_the_frames_before() {
        let frames = vec![vec![(0, 1), (1, 9)], vec![(0, 2)], vec![(0, 1), (0, 2), (0, 3), (0, 3), (1, 8)]];
        let line = changed_line(20, &frames);
        assert!(line.contains("frame=22 "), "{line}");
        // Four constant buffers: 2 was there one frame before, 1 and 2 in the
        // two before, and the second 3 has the first.
        assert!(line.contains(" constant=4/1/2/3"), "{line}");
        assert!(line.contains(" raw_buffer=1/0/0/0"), "{line}");
        assert!(!line.contains("sampler"), "{line}");
    }

    #[test]
    fn push_constants_go_to_what_the_title_gave() {
        let word = |index, root, dword| PushWord { index, slot: 0, root, dword, offset: 0 };
        let words = [word(0, RootType::Constants, 0), word(1, RootType::Descriptor, 0), word(2, RootType::Table, 0)];
        let made = |push: &[u32]| {
            let mut makeup = Makeup::default();
            makeup.push(&words, 1, push);
            makeup.numbers()
        };
        let before = made(&[0, 1, 2, 3]);
        for (at, of) in [(1, Of::Constants), (2, Of::Addresses), (3, Of::Tables)] {
            let mut push = [0, 1, 2, 3];
            push[at] = 9;
            let after = made(&push);
            for part in 0..PARTS {
                assert_eq!(after[part] == before[part], part != of as usize, "word {at} part {part}");
            }
        }
        // A word past the range is left out.
        assert_eq!(made(&[0, 1, 2])[Of::Tables as usize], made(&[])[Of::Tables as usize]);
    }
}
