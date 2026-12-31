//! Where every thread is: `VICTORY_STACKS=<seconds>[,<seconds>...]` prints
//! each thread's unwound stack as `module+rva` that many seconds after
//! [`dump_stacks_on_schedule`], to find what a title waits on.

use std::ffi::c_void;

use windows_sys::Wdk::System::Threading::{
    NtQueryInformationThread, ThreadBasicInformation,
};
#[cfg(feature = "diagnostics")]
use windows_sys::Wdk::System::Threading::ThreadQuerySetWin32StartAddress;
use windows_sys::Win32::Foundation::{CloseHandle, FILETIME, HANDLE, INVALID_HANDLE_VALUE, LocalFree};
use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT, CONTEXT_FULL_AMD64, GetThreadContext,
};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcessId, GetCurrentThreadId, GetThreadDescription, GetThreadTimes, OpenThread, ResumeThread,
    SuspendThread, THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION, THREAD_SUSPEND_RESUME,
};

use crate::crash::{MAX_FRAMES, locate, unwind_into};

/// Reads `VICTORY_STACKS` and, if set, starts a thread that prints every
/// thread's stack at each listed time (seconds from now).
#[cfg(feature = "diagnostics")]
pub fn dump_stacks_on_schedule() {
    let Ok(list) = std::env::var("VICTORY_STACKS") else {
        return;
    };
    let times = schedule(&list);
    let start = std::time::Instant::now();
    std::thread::spawn(move || {
        for at in times {
            std::thread::sleep(at.saturating_sub(start.elapsed()));
            dump_stacks();
        }
    });
}

/// The times in a `VICTORY_STACKS` list (seconds, comma-separated), in
/// order. Negative times are now; times no `Duration` holds (`inf`, `NaN`,
/// `1e20`) are left out instead of panicking the dump thread.
#[cfg(feature = "diagnostics")]
fn schedule(list: &str) -> Vec<std::time::Duration> {
    let mut times: Vec<_> = list
        .split(',')
        .filter_map(|t| t.trim().parse::<f64>().ok())
        .filter(|t| !t.is_nan())
        .filter_map(|t| std::time::Duration::try_from_secs_f64(t.max(0.0)).ok())
        .collect();
    times.sort();
    times
}

/// `THREAD_BASIC_INFORMATION` (ntddk).
#[repr(C)]
struct BasicInfo {
    exit_status: i32,
    teb: *const usize,
    client_id: [usize; 2],
    affinity: usize,
    priority: i32,
    base_priority: i32,
}

/// `GetThreadContext` wants a 16-byte aligned context.
#[repr(C, align(16))]
struct Aligned(CONTEXT);

/// The processor time of a thread so far, 100 ns.
pub(crate) fn cpu(thread: HANDLE) -> u64 {
    // SAFETY: zeroed is a valid FILETIME, and the calls write them.
    let mut t: [FILETIME; 4] = unsafe { std::mem::zeroed() };
    let [a, b, c, d] = &mut t;
    // SAFETY: an open thread; the pointers are to the structures above.
    unsafe { GetThreadTimes(thread, a, b, c, d) };
    let of = |f: &FILETIME| u64::from(f.dwHighDateTime) << 32 | u64::from(f.dwLowDateTime);
    of(&t[2]) + of(&t[3])
}

/// The ids of this process's threads but the caller's.
pub(crate) fn other_threads() -> Vec<u32> {
    // SAFETY: plain queries and a snapshot of this process's threads.
    let (me, process, snapshot) = unsafe {
        (
            GetCurrentThreadId(),
            GetCurrentProcessId(),
            CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0),
        )
    };
    if snapshot == INVALID_HANDLE_VALUE {
        return Vec::new();
    }
    let mut ids = Vec::new();
    // SAFETY: zeroed is a valid THREADENTRY32; its size is set before use.
    let mut entry: THREADENTRY32 = unsafe { std::mem::zeroed() };
    entry.dwSize = size_of::<THREADENTRY32>() as u32;
    // SAFETY: `snapshot` is open; `entry` is sized.
    let mut more = unsafe { Thread32First(snapshot, &mut entry) } != 0;
    while more {
        if entry.th32OwnerProcessID == process && entry.th32ThreadID != me {
            ids.push(entry.th32ThreadID);
        }
        // SAFETY: as above.
        more = unsafe { Thread32Next(snapshot, &mut entry) } != 0;
    }
    // SAFETY: we opened it.
    unsafe { CloseHandle(snapshot) };
    ids
}

/// Prints every other thread's stack to stderr. Each thread is suspended
/// only while its context is read and unwound into a buffer allocated
/// beforehand (it may hold the heap lock).
#[cfg(feature = "diagnostics")]
pub fn dump_stacks() {
    let ids = other_threads();
    eprintln!("VIctory: stacks of {} threads", ids.len());
    for id in ids {
        // SAFETY: opens a thread of our own process.
        let thread = unsafe {
            OpenThread(
                THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION,
                0,
                id,
            )
        };
        if thread.is_null() {
            continue;
        }
        let (frames, (priority, base, affinity)) = frames_of(thread);
        eprintln!(
            "  thread {id} \"{}\" start {} priority {priority} (base {base}) affinity {affinity:#x}",
            name_of(thread),
            locate(start_of(thread))
        );
        for (i, pc) in frames.into_iter().enumerate() {
            eprintln!("    #{i:<2} {}", locate(pc as usize));
        }
        // SAFETY: we opened it.
        unsafe { CloseHandle(thread) };
    }
}

/// Where every other thread of the process is, in lines that begin with `tag`:
/// threads at the same place share one, those that ran within `look` come
/// first, with how long. `depth` calls of each, from the innermost.
pub fn dump_waits(tag: &str, look: std::time::Duration, depth: usize) {
    struct Seen {
        id: u32,
        name: String,
        ran_ms: u64,
        frames: Vec<u64>,
    }
    let open: Vec<(u32, HANDLE, u64)> = other_threads()
        .into_iter()
        .filter_map(|id| {
            // SAFETY: opens a thread of our own process.
            let thread =
                unsafe { OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, 0, id) };
            (!thread.is_null()).then(|| (id, thread, cpu(thread)))
        })
        .collect();
    std::thread::sleep(look);
    let mut seen: Vec<Seen> = Vec::new();
    for (id, thread, before) in open {
        let ran_ms = cpu(thread).saturating_sub(before) / 10_000;
        let (mut frames, _) = frames_of(thread);
        frames.truncate(depth);
        seen.push(Seen { id, name: name_of(thread), ran_ms, frames });
        // SAFETY: opened above.
        unsafe { CloseHandle(thread) };
    }
    eprintln!("{tag} | {} threads, looked at for {} ms", seen.len(), look.as_millis());
    seen.sort_by(|a, b| b.ran_ms.cmp(&a.ran_ms).then_with(|| a.frames.cmp(&b.frames)));
    for group in seen.chunk_by(|a, b| a.frames == b.frames) {
        let who: Vec<String> = group
            .iter()
            .take(24)
            .map(|t| {
                let name = if t.name.is_empty() { "-" } else { t.name.as_str() };
                if t.ran_ms == 0 { format!("{}:{name}", t.id) } else { format!("{}:{name}(ran {} ms)", t.id, t.ran_ms) }
            })
            .collect();
        let calls: Vec<String> = group[0].frames.iter().map(|&pc| locate(pc as usize)).collect();
        eprintln!("{tag} | threads={} {} | {}", group.len(), who.join(" "), calls.join(" < "));
    }
}

/// What the threads that run are at, in lines that begin with `tag`: `rounds`
/// looks of `look` each while `goes_on`. A line for each thread that ran at
/// least an eighth of the time, most of them first: how long, and its calls at
/// the end of each look, those of one place once.
pub fn dump_busy(tag: &str, rounds: usize, look: std::time::Duration, depth: usize, goes_on: impl Fn() -> bool) {
    struct Busy {
        id: u32,
        thread: HANDLE,
        first: u64,
        last: u64,
        at: Vec<(Vec<u64>, usize)>,
    }
    let mut all: Vec<Busy> = other_threads()
        .into_iter()
        .filter_map(|id| {
            // SAFETY: opens a thread of our own process.
            let thread =
                unsafe { OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, 0, id) };
            (!thread.is_null()).then(|| {
                let now = cpu(thread);
                Busy { id, thread, first: now, last: now, at: Vec::new() }
            })
        })
        .collect();
    let mut looked = std::time::Duration::ZERO;
    for _ in 0..rounds {
        if !goes_on() {
            break;
        }
        std::thread::sleep(look);
        looked += look;
        for one in &mut all {
            let now = cpu(one.thread);
            if u128::from(now - one.last) * 100 * 8 >= look.as_nanos() {
                let (mut frames, _) = frames_of(one.thread);
                frames.truncate(depth);
                match one.at.iter_mut().find(|(seen, _)| *seen == frames) {
                    Some((_, times)) => *times += 1,
                    None => one.at.push((frames, 1)),
                }
            }
            one.last = now;
        }
    }
    all.sort_by_key(|one| std::cmp::Reverse(one.last - one.first));
    eprintln!("{tag} | who ran in {} ms:", looked.as_millis());
    for one in &all {
        if !one.at.is_empty() {
            let at: Vec<String> = one.at.iter().map(|(frames, times)| {
                let calls: Vec<String> = frames.iter().map(|&pc| locate(pc as usize)).collect();
                format!("{times}x {}", calls.join(" < "))
            }).collect();
            eprintln!("{tag} | ran {} ms {}:\"{}\" | {}", (one.last - one.first) / 10_000, one.id, name_of(one.thread), at.join(" || "));
        }
        // SAFETY: opened above.
        unsafe { CloseHandle(one.thread) };
    }
}

/// The name of a thread of this process, empty if it has none or is gone.
pub fn thread_name(id: u32) -> String {
    // SAFETY: opens and closes a thread by its id.
    unsafe {
        let thread = OpenThread(THREAD_QUERY_INFORMATION, 0, id);
        if thread.is_null() {
            return String::new();
        }
        let name = name_of(thread);
        CloseHandle(thread);
        name
    }
}

/// The thread's frames and its current and base scheduling priority (0-31).
pub(crate) fn frames_of(thread: HANDLE) -> (Vec<u64>, (i32, i32, usize)) {
    let mut frames = Vec::with_capacity(MAX_FRAMES);
    let mut info: BasicInfo = BasicInfo {
        exit_status: 0,
        teb: std::ptr::null(),
        client_id: [0; 2],
        affinity: 0,
        priority: 0,
        base_priority: 0,
    };
    // Suspended first: a running thread may exit and free its TEB between
    // the query and the read below.
    // SAFETY: a thread of this process that is not this one.
    if unsafe { SuspendThread(thread) } == u32::MAX {
        return (frames, (0, 0, 0));
    }
    // SAFETY: writes `info`, whose layout and size are the system's.
    let status = unsafe {
        NtQueryInformationThread(
            thread,
            ThreadBasicInformation,
            (&raw mut info).cast(),
            size_of::<BasicInfo>() as u32,
            std::ptr::null_mut(),
        )
    };
    if status != 0 || info.teb.is_null() {
        // SAFETY: suspended above.
        unsafe { ResumeThread(thread) };
        return (frames, (0, 0, 0));
    }
    // SAFETY: the TEB of a suspended thread of this process: its NT_TIB
    // holds the stack base at +8 and the stack limit at +0x10.
    let (high, low) = unsafe { (info.teb.add(1).read(), info.teb.add(2).read()) };
    // SAFETY: zeroed is a valid CONTEXT.
    let mut context = Aligned(unsafe { std::mem::zeroed() });
    context.0.ContextFlags = CONTEXT_FULL_AMD64;
    // SAFETY: reads and resumes the thread suspended above; nothing until
    // the resume allocates or takes a lock the thread could hold besides
    // the unwinder's own.
    unsafe {
        if GetThreadContext(thread, &mut context.0) != 0 {
            unwind_into(context.0, low, high, &mut frames);
        }
        ResumeThread(thread);
    }
    (frames, (info.priority, info.base_priority, info.affinity))
}

#[cfg(feature = "diagnostics")]
pub(crate) fn start_of(thread: HANDLE) -> usize {
    let mut start = 0usize;
    // SAFETY: writes one pointer-sized start address.
    unsafe {
        NtQueryInformationThread(
            thread,
            ThreadQuerySetWin32StartAddress,
            (&raw mut start).cast(),
            size_of::<usize>() as u32,
            std::ptr::null_mut(),
        )
    };
    start
}

pub(crate) fn name_of(thread: HANDLE) -> String {
    let mut name = std::ptr::null_mut();
    // SAFETY: the system allocates the string; we free it with LocalFree.
    unsafe {
        if GetThreadDescription(thread, &mut name) < 0 || name.is_null() {
            return String::new();
        }
        let len = (0..).take_while(|&i| *name.add(i) != 0).count();
        let text = String::from_utf16_lossy(std::slice::from_raw_parts(name, len));
        LocalFree(name.cast::<c_void>());
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn another_threads_stack_unwinds_to_its_start() {
        let (tx, rx) = std::sync::mpsc::channel();
        let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
        let parked = std::thread::spawn(move || {
            // SAFETY: plain query.
            tx.send(unsafe { GetCurrentThreadId() }).unwrap();
            stop_rx.recv().ok();
        });
        let id = rx.recv().unwrap();
        // SAFETY: a thread of this process.
        let thread = unsafe {
            OpenThread(
                THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION,
                0,
                id,
            )
        };
        assert!(!thread.is_null());
        let (frames, _) = frames_of(thread);
        // Waiting in the kernel, several frames down from the thread start.
        assert!(frames.len() >= 3, "{frames:?}");
        #[cfg(feature = "diagnostics")]
        assert!(start_of(thread) != 0);
        // SAFETY: opened above.
        unsafe { CloseHandle(thread) };
        #[cfg(feature = "diagnostics")]
        dump_stacks();
        dump_waits("test", std::time::Duration::from_millis(1), 8);
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let spins = std::thread::spawn({
            let stop = stop.clone();
            move || while !stop.load(std::sync::atomic::Ordering::Relaxed) {}
        });
        dump_busy("test", 2, std::time::Duration::from_millis(80), 8, || true);
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        spins.join().unwrap();
        assert_eq!(thread_name(0), "");
        stop_tx.send(()).unwrap();
        parked.join().unwrap();
    }

    /// Times no `Duration` holds are left out instead of panicking the dump
    /// thread (`from_secs_f64` panicked on `inf`); the rest come in order.
    #[cfg(feature = "diagnostics")]
    #[test]
    fn schedules_skip_times_out_of_range() {
        let secs = |list| {
            schedule(list)
                .iter()
                .map(|d| d.as_secs_f64())
                .collect::<Vec<_>>()
        };
        assert_eq!(secs("30, 5,x,-2,inf,NaN,1e20"), [0.0, 5.0, 30.0]);
        assert!(schedule("").is_empty());
    }
}
