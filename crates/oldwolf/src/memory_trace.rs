//! Bounded lineage for title-memory writes around loading faults.
use std::{
    collections::VecDeque,
    sync::{Mutex, OnceLock, atomic::{AtomicUsize, Ordering::Relaxed}},
};

use windows_sys::Win32::System::Diagnostics::Debug::CONTEXT;

const HISTORY: usize = 8192;
const MAX_INDIRECT_REPORTS: usize = 12;

struct Trace {
    words: Vec<u64>,
    events: Mutex<VecDeque<Event>>,
    roots: Mutex<VecDeque<RootEvent>>,
}

struct RootEvent {
    shader: u64,
    batch: u64,
    command: usize,
    slot: u8,
    address: u64,
    bytes: u64,
    physical: Option<(u64, u64)>,
}

struct Event {
    source: &'static str,
    address: u64,
    bytes: u64,
    batch: u64,
    copy: u64,
    operation: Option<String>,
}

static TRACE: OnceLock<Option<Trace>> = OnceLock::new();
static TITLE: AtomicUsize = AtomicUsize::new(0);
static INDIRECT_REPORTS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static OPERATION: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

fn trace() -> Option<&'static Trace> {
    TRACE.get_or_init(|| {
        let raw = std::env::var("OLDWOLF_TRACE_TITLE_WORDS").unwrap_or_default();
        if (raw == "0" || raw.is_empty()) && indirect_sites().is_empty() {
            return None;
        }
        let words = raw.split(',').filter_map(|word| {
            let word = word.trim().trim_start_matches("0x");
            u64::from_str_radix(word, 16).ok().filter(|&address| address >= 0x10000)
        }).take(32).collect();
        Some(Trace { words, events: Mutex::new(VecDeque::new()), roots: Mutex::new(VecDeque::new()) })
    }).as_ref()
}

pub(crate) fn enabled() -> bool {
    trace().is_some()
}

fn indirect_sites() -> &'static [u64] {
    static SITES: OnceLock<Vec<u64>> = OnceLock::new();
    SITES.get_or_init(|| {
        std::env::var("OLDWOLF_TRACE_INDIRECT_SITES")
            .unwrap_or_default()
            .split(',')
            .filter_map(|value| {
                let hex = value.trim().trim_start_matches("0x");
                (hex.len() == 16).then(|| u64::from_str_radix(hex, 16).ok()).flatten()
            })
            .take(16)
            .collect()
    })
}

pub(crate) struct IndirectArguments {
    batch: u64,
    command: Option<usize>,
    guest: Option<u64>,
    physical: Option<(u64, u64)>,
    copy: u64,
    cpu: Option<[u32; 3]>,
}

impl IndirectArguments {
    fn preceding_root(&self, root: &RootEvent, address: u64) -> bool {
        let preceding = root.batch < self.batch
            || root.batch == self.batch && self.command.is_some_and(|index| root.command < index);
        if !preceding {
            return false;
        }
        let same_address = root.address < address.saturating_add(12)
            && address < root.address.saturating_add(root.bytes);
        same_address || root.physical.zip(self.physical).is_some_and(|((root_section, root_offset), (section, offset))| {
            root_section == section && root_offset < offset.saturating_add(12)
                && offset < root_offset.saturating_add(root.bytes)
        })
    }
}

fn read_dispatch_words(address: u64) -> Option<[u32; 3]> {
    let mut bytes = [0u8; 12];
    crate::copy_backing::read(address, &mut bytes).ok()?;
    Some(std::array::from_fn(|word| {
        u32::from_le_bytes(bytes[word * 4..word * 4 + 4].try_into().unwrap())
    }))
}

pub(crate) fn capture_indirect_arguments(
    label: &str,
    guest: Option<u64>,
    copy: u64,
) -> Option<IndirectArguments> {
    let sites = indirect_sites();
    if sites.is_empty() || INDIRECT_REPORTS.load(Relaxed) >= MAX_INDIRECT_REPORTS {
        return None;
    }
    let shader = u64::from_str_radix(label.get(..16)?, 16).ok()?;
    if !sites.contains(&shader) {
        return None;
    }
    let command = OPERATION.with(|slot| {
        slot.try_borrow().ok()?.as_deref()?.strip_prefix("command=")?
            .split_whitespace().next()?.parse().ok()
    });
    Some(IndirectArguments {
        batch: crate::fault::submission_number(),
        command,
        guest,
        physical: guest.and_then(|address| crate::guest::trace_xmem_identity(address, 12)),
        copy,
        cpu: guest.and_then(read_dispatch_words),
    })
}

pub(crate) fn report_indirect_arguments(
    args: &IndirectArguments,
    frame: u64,
    shader: &str,
    gpu: [u32; 3],
) {
    if INDIRECT_REPORTS.fetch_update(Relaxed, Relaxed, |n| {
        (n < MAX_INDIRECT_REPORTS).then_some(n + 1)
    }).is_err() {
        return;
    }
    eprintln!(
        "oldwolf indirect input trace | frame={frame} shader={shader} batch={} command={:?} copy={} guest={:#x?} physical={:#x?} cpu_before_submit={:#x?} gpu_at_dispatch={gpu:#x?}",
        args.batch, args.command, args.copy, args.guest, args.physical, args.cpu,
    );
    let (Some(trace), Some(address)) = (trace(), args.guest) else { return };
    if let Ok(events) = trace.events.try_lock() {
        for event in events.iter().rev().filter(|event| {
            event.batch <= args.batch
                && event.address < address.saturating_add(12)
                && address < event.address.saturating_add(event.bytes)
        }).take(8) {
            eprintln!(
                "oldwolf indirect input write candidate | shader={shader} source={} batch={} copy={} guest={:#x}+{:#x} operation={:?}",
                event.source, event.batch, event.copy, event.address, event.bytes, event.operation,
            );
        }
    }
    if let Ok(roots) = trace.roots.try_lock() {
        for root in roots.iter().rev().filter(|root| args.preceding_root(root, address)).take(8) {
            eprintln!(
                "oldwolf indirect input root candidate | shader={shader} writer={:016x} batch={} command={} slot={} guest={:#x}+{:#x}",
                root.shader, root.batch, root.command, root.slot, root.address, root.bytes,
            );
        }
    }
}

pub(crate) fn install(base: usize, hash: &str) {
    if (enabled() || crate::guest::core_memory::enabled())
        && hash == "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93"
    {
        TITLE.store(base, Relaxed);
        victory_loader::set_access_violation_observer(crash);
    }
}

pub(crate) fn operation(make: impl FnOnce() -> String) -> Operation {
    if enabled() {
        OPERATION.with(|slot| slot.replace(Some(make())));
    }
    Operation
}

pub(crate) struct Operation;

impl Drop for Operation {
    fn drop(&mut self) {
        if enabled() {
            OPERATION.with(|slot| slot.replace(None));
        }
    }
}

fn overlap(address: u64, bytes: u64, word: u64) -> bool {
    word < address.saturating_add(bytes) && address < word.saturating_add(8)
}

fn read_word(address: u64) -> Option<u64> {
    let mut bytes = [0; 8];
    crate::copy_backing::read(address, &mut bytes).ok()?;
    Some(u64::from_le_bytes(bytes))
}

pub(crate) fn watched(address: u64, bytes: u64) -> bool {
    trace().is_some_and(|trace| trace.words.iter().any(|&word| overlap(address, bytes, word)))
}

/// During discovery the operation still names the shader. At the later
/// batch-wide union of handles that information has already been lost.
pub(crate) fn writer_slot(kind: &str, slot: usize, address: u64, bytes: u64, id: u64, reason: &str) {
    if watched(address, bytes) {
        let batch = crate::fault::submission_number();
        OPERATION.with(|op| {
            eprintln!("oldwolf copy writer candidate | batch={batch} copy={id} kind={kind} slot={slot} guest={address:#x} bytes={bytes} reason={reason} operation={:?}", op.borrow());
        });
    }
}

pub(crate) fn event(source: &'static str, address: u64, bytes: u64, copy: u64) {
    let Some(trace) = trace() else { return };
    if bytes == 0 {
        return;
    }
    let batch = crate::fault::submission_number();
    let operation = OPERATION.try_with(|slot| slot.try_borrow().ok().and_then(|value| value.clone()))
        .ok().flatten();
    for &word in &trace.words {
        if overlap(address, bytes, word) {
            eprintln!("oldwolf title word | word={word:#x} value={:#x?} source={source} batch={batch} copy={copy} range={address:#x}+{bytes:#x} operation={operation:?}",
                read_word(word));
        }
    }
    if let Ok(mut events) = trace.events.try_lock() {
        if events.len() == HISTORY {
            events.pop_front();
        }
        events.push_back(Event { source, address, bytes, batch, copy, operation });
    }
}

pub(crate) fn root_candidate(
    shader: u64, command: usize, slot: u8, address: u64, bytes: u64,
    physical: Option<(u64, u64)>,
) {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    if !*ENABLED.get_or_init(|| std::env::var_os("OLDWOLF_TRACE_ROOT_LINEAGE").is_none_or(|v| v != "0")) {
        return;
    }
    let Some(trace) = trace() else { return };
    if let Ok(mut roots) = trace.roots.try_lock() {
        if roots.len() == HISTORY {
            roots.pop_front();
        }
        roots.push_back(RootEvent {
            shader, batch: crate::fault::submission_number(),
            command, slot, address, bytes, physical,
        });
    }
}

pub(crate) fn cpu_fault(address: u64, rip: u64) {
    let Some(trace) = trace() else { return };
    // The watch removes protection from a page on its first write. Report
    // that fault before the store, including other words on the same page.
    for &word in &trace.words {
        if word >> 12 == address >> 12 {
            eprintln!("oldwolf title word fault | word={word:#x} before={:#x?} store={address:#x} rip={rip:#x}", read_word(word));
        }
    }
}

/// Core memory: what each address-like register points at (view, region page,
/// scratch / null / unmapped), so a wild pointer shows whether the structure
/// it came from is GPU-visible title memory.
fn core_registers(context: &CONTEXT, reported: u64) {
    static SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if !crate::guest::core_memory::enabled() || SEEN.fetch_add(1, Relaxed) >= 8 {
        return;
    }
    let regs = [
        ("fault", reported), ("rax", context.Rax), ("rbx", context.Rbx), ("rcx", context.Rcx),
        ("rdx", context.Rdx), ("rsi", context.Rsi), ("rdi", context.Rdi), ("r8", context.R8),
        ("r9", context.R9), ("r12", context.R12), ("r13", context.R13), ("r14", context.R14),
        ("r15", context.R15),
    ];
    for (name, value) in regs {
        if !(0x10000..0x7fff_0000_0000).contains(&value) {
            continue;
        }
        eprintln!("oldwolf core crash register | {name}={value:#x} {}",
            crate::guest::core_memory::describe_try(value, 8));
        crash_bytes(name, value);
        crate::guest::page_story::tell(value);
    }
    victory_hle::modules::dstorage::tell_last_requests();
}

/// What lies around the address a register holds, as words and text: a block
/// the title's heap gave out twice shows whose data is in it. Not for code and
/// not for addresses shown before.
fn crash_bytes(name: &str, value: u64) {
    static SHOWN: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
    const BEFORE: u64 = 0x80;
    const LINES: u64 = 24;
    let from = (value & !15).saturating_sub(BEFORE);
    let Ok(mut shown) = SHOWN.try_lock() else { return };
    let title = TITLE.load(Relaxed) as u64;
    if shown.len() >= 24 || shown.contains(&from) || (title != 0 && (title..title + 0x1000_0000).contains(&value)) {
        return;
    }
    shown.push(from);
    drop(shown);
    for line in 0..LINES {
        let at = from + line * 16;
        let (Some(a), Some(b)) = (read_word(at), read_word(at + 8)) else { continue };
        let text: String = a
            .to_le_bytes()
            .into_iter()
            .chain(b.to_le_bytes())
            .map(|c| if (0x20..0x7f).contains(&c) { c as char } else { '.' })
            .collect();
        eprintln!("oldwolf core crash bytes | {name} {at:#x}: {a:016x} {b:016x} {text}");
    }
}

fn crash(context: &CONTEXT, reported: u64, kind: u64) {
    if kind != 0 {
        return;
    }
    core_registers(context, reported);
    let Some(trace) = trace() else { return };
    let base = TITLE.load(Relaxed) as u64;
    let Some(site) = context.Rip.checked_sub(base) else { return };
    let (effective, slot) = match site {
        0x40206 => (context.R12.wrapping_add(8), read_word(context.Rsp.wrapping_add(0xe0) & !7)
            .map(|index| context.R15.wrapping_add(0x30 + u64::from(index as u32) * 8))),
        0x4e4b715 => (context.Rax.wrapping_add(8), Some(context.Rbx.wrapping_add(0x50))),
        0x53e4d8b => {
            let index = context.Rdx as i32 as i64;
            (context.Rax.wrapping_add(8), Some(context.Rcx.wrapping_add(0x50).wrapping_add_signed(index * 8)))
        }
        0x4e9d265 => (
            context.Rcx.wrapping_add(0x50),
            (read_word(context.Rsp) == Some(base + 0x4e9d0a9)).then(|| context.Rdi.wrapping_add(0x18)),
        ),
        0x4e51965 => (
            context.Rcx.wrapping_add(0x2c),
            (read_word(context.Rsp) == Some(base + 0x1f1bf9)).then(|| context.Rbx.wrapping_add(0x18)),
        ),
        0x55ceb22 => (
            context.Rcx.wrapping_add(context.Rax.wrapping_mul(8)),
            (read_word(context.Rsp) == Some(base + 0x37cad)).then(|| context.R13.wrapping_add(0x18)),
        ),
        0x5293422 => (context.Rcx.wrapping_add(0x10), None),
        0x164945e => (context.Rcx.wrapping_add(context.Rdx.wrapping_mul(8)), None),
        0x5293433 => (context.R14.wrapping_add(0x18), Some(context.Rcx.wrapping_add(0x10))),
        0x8f92a => (context.Rax.wrapping_add(0x18), read_word(context.Rdi.wrapping_add(8))
            .map(|object| object.wrapping_add(0x10))),
        0x1f1ead => (context.Rax.wrapping_add(0x100), None),
        _ => return,
    };
    crate::copy_backing::trace_root_fault();
    let value = slot.and_then(read_word);
    eprintln!("oldwolf title pointer fault | site={site:#x} effective={effective:#x} reported={reported:#x} slot={slot:#x?} slot_value={value:#x?}");
    if let Some(slot) = slot
        && let Some((section, offset)) = crate::guest::trace_xmem_identity(slot, 8)
    {
        eprintln!("oldwolf title fault XMem | slot={slot:#x} section={section} offset={offset:#x}");
        if let Ok(roots) = trace.roots.try_lock() {
            for (event, root_offset) in roots.iter().rev().filter_map(|event| {
                let (root_section, root_offset) = event.physical?;
                (root_section == section && overlap(root_offset, event.bytes, offset))
                    .then_some((event, root_offset))
            }).take(16) {
                eprintln!("oldwolf title fault root candidate | shader={:016x} batch={} command={} slot={} guest={:#x}+{:#x} section={section} offset={:#x} word_relative={:#x}",
                    event.shader, event.batch, event.command, event.slot, event.address, event.bytes,
                    root_offset, offset.wrapping_sub(root_offset));
            }
        }
    }
    if let Some(slot) = slot
        && let Ok(events) = trace.events.try_lock()
    {
        // Do not acquire the guest mapping or descriptor locks on this thread.
        for event in events.iter().rev().filter(|e| overlap(e.address, e.bytes, slot)).take(16) {
            eprintln!("oldwolf title pointer history | slot={slot:#x} source={} batch={} copy={} range={:#x}+{:#x} operation={:?}",
                event.source, event.batch, event.copy, event.address, event.bytes, event.operation);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indirect_snapshot_preserves_the_three_dispatch_words() {
        let words = [23, 17, 1];
        assert_eq!(read_dispatch_words(words.as_ptr() as u64), Some(words));
    }

    #[test]
    fn indirect_root_candidates_follow_virtual_or_physical_overlap_and_command_order() {
        let args = IndirectArguments {
            batch: 2, command: Some(4), guest: Some(0x1000), physical: Some((3, 32)),
            copy: 7, cpu: None,
        };
        let mut root = RootEvent {
            shader: 0, batch: 2, command: 3, slot: 0, address: 0x2000, bytes: 4,
            physical: Some((3, 40)),
        };
        assert!(args.preceding_root(&root, 0x1000));
        root.command = 5;
        assert!(!args.preceding_root(&root, 0x1000));
        root.batch = 1;
        root.physical = None;
        root.address = 0x1008;
        assert!(args.preceding_root(&root, 0x1000));
        root.address = 0x100c;
        assert!(!args.preceding_root(&root, 0x1000));
    }
}
