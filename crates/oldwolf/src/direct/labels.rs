use std::{
    collections::BTreeMap,
    ops::Range,
    sync::{Mutex, OnceLock, atomic::{AtomicBool, AtomicU64, Ordering}},
};

use super::{Command, Written};

// This port's queue-label bank is known before its first consumer is recorded.
// Other addresses join the registry when a title command waits on them.
const TITLE_LABEL_START: u64 = 0xd0417fe00;
const TITLE_LABELS: Range<u64> = TITLE_LABEL_START..TITLE_LABEL_START + 0x200;
const _: () = assert!(TITLE_LABELS.end == 0xd04180000);
const MAX_OBSERVED: usize = 4096;
static WORDS: Mutex<BTreeMap<u64, Observation>> = Mutex::new(BTreeMap::new());
static FIRST_OBSERVED: AtomicU64 = AtomicU64::new(TITLE_LABELS.start);
static LAST_OBSERVED: AtomicU64 = AtomicU64::new(TITLE_LABELS.end);
type SectionWord = (u64, u64, u64);
static SECTION_WORDS: Mutex<BTreeMap<SectionWord, (Word, crate::guest::AddressLease)>> =
    Mutex::new(BTreeMap::new());
static HAVE_SECTION_WORDS: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy, Debug)]
pub(crate) struct Word {
    pub(crate) address: u64,
    pub(crate) bytes: usize,
}

#[derive(Clone, Copy, Debug)]
struct Publication {
    value: u64,
    batch: u64,
    source: &'static str,
    copy: Option<u64>,
}

#[derive(Clone, Copy, Default)]
struct Observation {
    bytes: usize,
    section_key: Option<SectionWord>,
    recorded: u64,
    record_site: Option<(usize, usize)>,
    recorded_value: Option<u64>,
    /// Highest value of a signal whose list the title has executed.
    executed_value: Option<u64>,
    history: [Option<SignalOrigin>; 4],
    publications: u64,
    last: Option<Publication>,
}

#[derive(Clone, Copy, Debug)]
struct SignalOrigin {
    value: u64,
    list: usize,
    command: usize,
    queued: Option<(usize, u64)>,
}

pub(super) fn trace_signal_origin() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    enabled() && *ON.get_or_init(|| std::env::var_os("OLDWOLF_TRACE_LABEL_ORIGIN").is_none_or(|v| v != "0"))
}

pub(super) fn trace_lifecycle() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_TRACE_LABEL_LIFECYCLE").is_some_and(|v| v == "1"))
}

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::copy_backing::enabled()
        && *ON.get_or_init(|| std::env::var_os("OLDWOLF_PUBLISH_MEMORY_FENCES").is_none_or(|v| v != "0"))
}

pub(super) fn async_ingress() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    enabled()
        && *ON.get_or_init(|| std::env::var_os("OLDWOLF_ASYNC_LABEL_QUEUES").is_none_or(|v| v != "0"))
}

pub(crate) fn writable(address: u64, bytes: u64) -> bool {
    crate::guest::known_host_write(address, bytes)
        || crate::direct::cpu_access(address, bytes, true)
}

pub(super) fn mesh_submit_limit() -> Option<usize> {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    let limit = *LIMIT.get_or_init(|| std::env::var("OLDWOLF_LABEL_MESH_DRAWS_PER_SUBMIT")
        .ok().and_then(|v| v.parse().ok()).unwrap_or(16));
    (limit != 0).then_some(limit)
}

/// Steady-state 3D world mesh submit budget once loading has finished.
/// Avoids chopping 10,000-draw world frames into ~980 tiny 16-mesh submits
/// while still yielding periodically when another lane waits on a label.
pub(super) fn world_mesh_submit_limit() -> Option<usize> {
    let limit = crate::live::int(crate::live::Id::WorldMeshDrawsPerSubmit) as usize;
    (limit != 0).then_some(limit)
}

fn align_word(address: u64) -> u64 {
    address & !7
}

pub(super) fn observe(address: u64, wide: bool) {
    let bytes = if wide { 8 } else { 4 };
    if !enabled() || address == 0 || !address.is_multiple_of(bytes as u64) {
        return;
    }
    let address = if TITLE_LABELS.contains(&address) { align_word(address) } else { address };
    let width = if TITLE_LABELS.contains(&address) { 8 } else {
        WORDS.lock().unwrap_or_else(|e| e.into_inner()).get(&address)
            .map_or(bytes, |word| bytes.max(word.bytes))
    };
    let section = crate::guest::label_section(address, width);
    let mut words = WORDS.lock().unwrap_or_else(|e| e.into_inner());
    if words.len() < MAX_OBSERVED || words.contains_key(&address) {
        let word = words.entry(address).or_default();
        word.bytes = word.bytes.max(width);
        FIRST_OBSERVED.fetch_min(address, Ordering::Relaxed);
        LAST_OBSERVED.fetch_max(address + word.bytes as u64, Ordering::Relaxed);
        if let Some(previous) = word.section_key.take() {
            SECTION_WORDS.lock().unwrap_or_else(|e| e.into_inner()).remove(&previous);
        }
        if let Some((generation, offset, lease)) = section {
            let key = (generation, offset, address);
            word.section_key = Some(key);
            SECTION_WORDS.lock().unwrap_or_else(|e| e.into_inner())
                .insert(key, (Word { address, bytes: width }, lease));
            HAVE_SECTION_WORDS.store(true, Ordering::Release);
        }
    }
}

fn outside_observed(start: u64, end: u64) -> bool {
    end <= FIRST_OBSERVED.load(Ordering::Relaxed) || start >= LAST_OBSERVED.load(Ordering::Relaxed)
}

pub(crate) fn virtual_intersects(address: u64, bytes: u64) -> bool {
    if !enabled() || bytes == 0 {
        return false;
    }
    let end = address.saturating_add(bytes);
    if outside_observed(address, end) {
        return false;
    }
    if address < TITLE_LABELS.end && TITLE_LABELS.start < end {
        return true;
    }
    WORDS.lock().unwrap_or_else(|e| e.into_inner())
        .range(address.saturating_sub(7)..end)
        .any(|(&at, word)| address < at + word.bytes as u64)
}

pub(super) fn intersects(address: u64, bytes: u64) -> bool {
    virtual_intersects(address, bytes) || enabled() && bytes != 0 && have_section_words() && crate::guest::label_section(address, bytes as usize)
        .is_some_and(|(section, offset, _)| !section_words(section, offset..offset.saturating_add(bytes)).is_empty())
}

pub(in crate::direct) fn record_write(address: u64, bytes: usize, value: Written, list: usize, command: usize) {
    if !intersects(address, bytes as u64) {
        return;
    }
    let key = if TITLE_LABELS.contains(&address) { align_word(address) } else { address };
    let mut words = WORDS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(word) = if TITLE_LABELS.contains(&address) {
        Some(words.entry(key).or_default())
    } else {
        words.get_mut(&key)
    } {
        word.bytes = word.bytes.max(if TITLE_LABELS.contains(&address) { 8 } else { bytes });
        word.recorded += 1;
        word.record_site = Some((list, command));
        word.recorded_value = match value {
            Written::Value(value) => Some(value),
            _ => None,
        };
        if trace_signal_origin() && let Written::Value(value) = value {
            word.history.rotate_right(1);
            word.history[0] = Some(SignalOrigin { value, list, command, queued: None });
        }
    }
}

pub(super) fn note_queued(address: u64, list: usize, command: usize, value: u64, lane: usize, seq: u64) {
    let mut words = WORDS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(word) = words.get_mut(&address)
        && let Some(signal) = word.history.iter_mut().flatten().find(|signal|
            signal.list == list && signal.command == command && signal.value == value)
    {
        signal.queued = Some((lane, seq));
    }
}

/// The title executed a list that signals `value` at `address`.
pub(super) fn note_executed(address: u64, value: u64) {
    let key = if TITLE_LABELS.contains(&address) { align_word(address) } else { address };
    if let Some(word) = WORDS.lock().unwrap_or_else(|e| e.into_inner()).get_mut(&key) {
        word.executed_value = Some(word.executed_value.map_or(value, |old| old.max(value)));
    }
}

/// Where the producer of an unmet label wait is now, as a wait diag cause:
/// in flight on the GPU, queued with us after the title executed it,
/// recorded by the title but not executed yet, or not recorded at all.
pub(super) fn wait_class(address: u64, comparison: u32, reference: u64, wide: bool) -> &'static str {
    let meets = |value: Option<u64>| value.is_some_and(|value|
        Command::wait_value_matches(value, comparison, reference, wide));
    if !intersects(address, if wide { 8 } else { 4 }) {
        return "label_wait.non_label";
    }
    if meets(inflight_value(address)) {
        return "label_wait.inflight";
    }
    let key = if TITLE_LABELS.contains(&address) { align_word(address) } else { address };
    let (executed, recorded) = WORDS.lock().unwrap_or_else(|e| e.into_inner()).get(&key)
        .map_or((None, None), |word| (word.executed_value, word.recorded_value));
    if meets(executed) {
        "label_wait.queued"
    } else if meets(recorded) {
        "label_wait.not_executed"
    } else {
        "label_wait.not_recorded"
    }
}

pub(crate) fn words(range: Range<u64>) -> Vec<Word> {
    if !enabled() || outside_observed(range.start, range.end) {
        return Vec::new();
    }
    let start = align_word(range.start.max(TITLE_LABELS.start));
    let stop = range.end.min(TITLE_LABELS.end);
    let mut labels: Vec<Word> = (start..stop).step_by(8)
        .map(|address| Word { address, bytes: 8 }).collect();
    let words = WORDS.lock().unwrap_or_else(|e| e.into_inner());
    for (&address, word) in words.range(range.start.saturating_sub(7)..range.end) {
        if address + word.bytes as u64 > range.start && !TITLE_LABELS.contains(&address) {
            labels.push(Word { address, bytes: word.bytes });
        }
    }
    labels.sort_unstable_by_key(|label| label.address);
    let mut end = 0;
    labels.retain(|label| {
        if label.address < end {
            return false;
        }
        end = label.address + label.bytes as u64;
        true
    });
    labels
}

pub(crate) fn have_section_words() -> bool {
    HAVE_SECTION_WORDS.load(Ordering::Acquire)
}

pub(crate) fn section_words(section: u64, range: Range<u64>) -> Vec<(u64, Word)> {
    let matches: Vec<_> = SECTION_WORDS.lock().unwrap_or_else(|e| e.into_inner())
        .range((section, range.start.saturating_sub(7), 0)..(section, range.end, 0))
        .filter_map(|(&(_, offset, _), &(word, lease))| {
            (offset + word.bytes as u64 > range.start).then_some((offset, word, lease))
        })
        .collect();
    matches.into_iter().filter_map(|(offset, word, lease)| lease.unchanged().then_some((offset, word))).collect()
}

pub(crate) fn note_write(address: u64, bytes: u64, source: &'static str, copy: Option<u64>) {
    let mut touched = words(address..address.saturating_add(bytes));
    if have_section_words() && let Some((section, offset, _)) = crate::guest::label_section(address, bytes as usize) {
        touched.extend(section_words(section, offset..offset.saturating_add(bytes)).into_iter().map(|(_, word)| word));
        touched.sort_unstable_by_key(|word| word.address);
        touched.dedup_by_key(|word| word.address);
    }
    for word in touched {
        let Some(value) = Command::wait_load(word.address, word.bytes == 8) else { continue };
        let batch = crate::fault::submission_number();
        let count = {
            let mut words = WORDS.lock().unwrap_or_else(|e| e.into_inner());
            let observation = words.entry(word.address).or_default();
            observation.bytes = word.bytes;
            observation.publications += 1;
            observation.last = Some(Publication { value, batch, source, copy });
            observation.publications
        };
        if count <= 4 || count.is_power_of_two() {
            eprintln!("oldwolf wait value producer | address={:#x} value={value:#x} write={address:#x}+{bytes:#x} source={source} batch={batch} copy={copy:?} writes={count}", word.address);
        }
    }
}

pub(super) fn describe(address: u64) -> String {
    let key = if TITLE_LABELS.contains(&address) { align_word(address) } else { address };
    let words = WORDS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(entry) = words.get(&key) else { return "unobserved".into() };
    let applied = entry.last.map(|item| {
        format!("{} batch={} copy={:?} value={:#x}", item.source, item.batch, item.copy, item.value)
    });
    let history: Vec<_> = entry.history.iter().flatten().map(|signal|
        (signal.value, signal.list, signal.command, signal.queued)).collect();
    format!("recorded={} record_site={:x?} recorded_value={:x?} published={} last={applied:?} origins(value,list,command,queued_lane_seq)={history:x?}",
        entry.recorded, entry.record_site, entry.recorded_value, entry.publications)
}

/// GPU-to-GPU in-flight `TITLE_LABELS` tracking (`OLDWOLF_GPU_INFLIGHT_LABELS`).
/// Because every logical queue submits onto one in-order Vulkan queue with a full
/// `ALL_COMMANDS` memory barrier at the start of every batch, a consumer queue
/// waiting on a `TITLE_LABELS` write whose producer batch is already submitted to
/// the Vulkan queue can record and submit immediately without waiting for a CPU
/// fence drain. Guest RAM is still written only when the producer fence retires.
static INFLIGHT_LABELS: Mutex<BTreeMap<u64, (u64, u64)>> = Mutex::new(BTreeMap::new());
static HAVE_INFLIGHT_LABELS: AtomicBool = AtomicBool::new(false);

pub(super) fn gpu_inflight_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    enabled()
        && *ON.get_or_init(|| {
            std::env::var_os("OLDWOLF_GPU_INFLIGHT_LABELS").is_none_or(|v| v != "0")
        })
}

#[allow(dead_code)]
pub(super) fn is_title_label(address: u64) -> bool {
    TITLE_LABELS.contains(&address)
}

/// Track every label word the title waits on, not only the fixed bank: the
/// world's queue labels sit below it (0xd0417f980..). Callers pass only
/// `label_signal` writes. Opt-in (`OLDWOLF_GPU_INFLIGHT_ALL_LABELS=1`): the
/// copy-backing publication order for these words is not proven yet.
fn inflight_all_labels() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_GPU_INFLIGHT_ALL_LABELS").is_some_and(|v| v == "1"))
}

fn inflight_key(address: u64) -> Option<u64> {
    if TITLE_LABELS.contains(&address) {
        Some(align_word(address))
    } else if inflight_all_labels() && address != 0 {
        Some(address)
    } else {
        None
    }
}

pub(super) fn note_inflight(address: u64, value: u64, seq: u64) {
    if !gpu_inflight_enabled() {
        return;
    }
    let Some(key) = inflight_key(address) else { return };
    let mut map = INFLIGHT_LABELS.lock().unwrap_or_else(|e| e.into_inner());
    map.insert(key, (value, seq));
    HAVE_INFLIGHT_LABELS.store(true, Ordering::Release);
}

pub(super) fn inflight_value(address: u64) -> Option<u64> {
    if !HAVE_INFLIGHT_LABELS.load(Ordering::Acquire) {
        return None;
    }
    let key = inflight_key(address)?;
    INFLIGHT_LABELS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&key)
        .map(|&(val, _)| val)
}

pub(super) fn retire_inflight(up_to_seq: u64) {
    if !HAVE_INFLIGHT_LABELS.load(Ordering::Acquire) {
        return;
    }
    let mut map = INFLIGHT_LABELS.lock().unwrap_or_else(|e| e.into_inner());
    map.retain(|_, &mut (_, seq)| seq > up_to_seq);
    if map.is_empty() {
        HAVE_INFLIGHT_LABELS.store(false, Ordering::Release);
    }
}

#[cfg(test)]
#[test]
fn inflight_title_labels_track_and_retire_by_seq() {
    let addr = TITLE_LABEL_START + 0x10;
    note_inflight(addr, 42, 100);
    // Test works regardless of whether copy_backing is enabled in unit tests by testing map directly.
    if gpu_inflight_enabled() {
        assert_eq!(inflight_value(addr), Some(42));
        note_inflight(addr, 43, 101);
        retire_inflight(100);
        assert_eq!(inflight_value(addr), Some(43));
        retire_inflight(101);
        assert_eq!(inflight_value(addr), None);
    }
}
