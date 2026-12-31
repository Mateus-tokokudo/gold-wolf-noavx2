//! The two places where the title waits for its turn without giving the
//! processor away.
//!
//! Its job threads hand work over through a ring: a thread takes a ticket,
//! fills its slot, and then publishes in ticket order by trying `lock
//! cmpxchg` on the published index until the one before it is done. There is
//! no pause and no wait in that loop (`+0x2426c3`, and once more inlined at
//! `+0x4ea4ed1`). On the console every one of these threads has a core of its
//! own, so the one whose turn it is always runs. Here there are fewer cores
//! than threads: when Windows takes the core from the thread whose turn it
//! is, the others burn whole time slices waiting for it, and it waits for
//! them to be used up. In run 20261231-183053 all eight job threads stood
//! there for 660 ms.
//!
//! The loops keep their meaning, but the waiting is ours: a short spin, then
//! asleep until the index changes. Whoever publishes wakes the sleepers.

use std::sync::atomic::{
    AtomicU8, AtomicU16, AtomicU32, AtomicU64, AtomicUsize,
    Ordering::{Relaxed, SeqCst},
};
use std::time::{Duration, Instant};

/// `TURN_SLEEPS`, the host's live switch: 0 spins as the title does.
pub static SLEEPS: AtomicU8 = AtomicU8::new(1);

/// Looks at the index before a thread goes to sleep: some microseconds, far
/// longer than a thread that runs needs to publish.
const LOOKS: u32 = 128;
/// A sleeper looks again by itself after this long, should the index ever be
/// changed by code that does not come through here.
const LOOK_AGAIN_MS: u32 = 2;
/// Waits from this long on get a line in the log.
const LONG: Duration = Duration::from_millis(20);
const LINES: u32 = 60;

static ASLEEP: AtomicU32 = AtomicU32::new(0);
static SLEPT: AtomicU64 = AtomicU64::new(0);
static LOGGED: AtomicU32 = AtomicU32::new(0);
/// Address of the published index of the one ring the inlined copy fills.
static DRAIN_COMMIT: AtomicUsize = AtomicUsize::new(0);

fn publish(commit: &AtomicU16, old: u16, next: u16) -> bool {
    let done = commit.compare_exchange(old, next, SeqCst, Relaxed).is_ok();
    // A sleeper counts itself before it looks at the index a last time, and
    // both orders are total: it sees the new index, or this sees it.
    if done && ASLEEP.load(SeqCst) != 0 {
        #[cfg(windows)]
        // SAFETY: only the address is used.
        unsafe {
            windows_sys::Win32::System::Threading::WakeByAddressAll(commit.as_ptr().cast())
        };
    }
    done
}

/// Sleeps while the index still is `seen`.
fn sleep(commit: &AtomicU16, seen: u16) {
    ASLEEP.fetch_add(1, SeqCst);
    if commit.load(SeqCst) == seen {
        #[cfg(windows)]
        // SAFETY: both are two readable bytes for the length of the call.
        unsafe {
            windows_sys::Win32::System::Threading::WaitOnAddress(
                commit.as_ptr().cast(),
                (&raw const seen).cast(),
                size_of::<u16>(),
                LOOK_AGAIN_MS,
            )
        };
        #[cfg(not(windows))]
        std::thread::sleep(Duration::from_millis(u64::from(LOOK_AGAIN_MS)));
    }
    ASLEEP.fetch_sub(1, SeqCst);
}

#[cold]
#[inline(never)]
fn wait(commit: &AtomicU16, old: u16, next: u16) {
    if SLEEPS.load(Relaxed) == 0 {
        while !publish(commit, old, next) {}
        return;
    }
    let mut since = None;
    loop {
        for _ in 0..LOOKS {
            std::hint::spin_loop();
            if commit.load(Relaxed) == old && publish(commit, old, next) {
                if let Some(since) = since {
                    slept(since, commit);
                }
                return;
            }
        }
        since.get_or_insert_with(Instant::now);
        let seen = commit.load(Relaxed);
        if seen != old {
            sleep(commit, seen);
        }
    }
}

fn slept(since: Instant, commit: &AtomicU16) {
    let count = SLEPT.fetch_add(1, Relaxed) + 1;
    let waited = since.elapsed();
    if waited >= LONG && LOGGED.fetch_add(1, Relaxed) < LINES {
        eprintln!(
            "oldwolf turn wait | ms={} ring={:p} sleeps_so_far={count}",
            waited.as_millis(),
            commit
        );
    }
}

/// How many waits for a turn went to sleep.
pub fn sleeps() -> u64 {
    SLEPT.load(Relaxed)
}

/// Publishes slot `old` of a ring once every one before it is published:
/// `*commit` goes from `old` to `next`. Returns `old`, as `eax` holds after
/// the title's loop.
///
/// # Safety
/// `commit` is the ring's published index, alive for the call.
unsafe extern "win64" fn wait_turn(commit: *const AtomicU16, old: u32, next: u32) -> u32 {
    // SAFETY: as the caller says.
    let commit = unsafe { &*commit };
    let (old16, next16) = (old as u16, next as u16);
    if !publish(commit, old16, next16) {
        wait(commit, old16, next16);
    }
    old
}

/// Called where the loop at `+0x2426c3` stood: `rsi` is the ring, `edi` the
/// slot, `edx` the next one. The stack is as at any call of that function.
#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
unsafe extern "win64" fn push_turn() {
    core::arch::naked_asm!(
        "lea rcx, [rsi + 0x14]",
        "mov r8d, edx",
        "mov edx, edi",
        "jmp {wait}",
        wait = sym wait_turn,
    )
}

/// Called where the loop at `+0x4ea4ed1` stood: `esi` is the slot, `edi` the
/// next one, the ring a global of the title.
#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
unsafe extern "win64" fn drain_turn() {
    core::arch::naked_asm!(
        "mov rcx, qword ptr [rip + {commit}]",
        "mov edx, esi",
        "mov r8d, edi",
        "jmp {wait}",
        commit = sym DRAIN_COMMIT,
        wait = sym wait_turn,
    )
}

/// `mov eax, edi; lock cmpxchg [rsi+0x14], dx; jne` back to the start.
pub(crate) const PUSH_LOOP_RVA: usize = 0x24_26c3;
pub(crate) const PUSH_LOOP: &[u8] = &[0x89, 0xf8, 0x66, 0xf0, 0x0f, 0xb1, 0x56, 0x14, 0x75, 0xf6];
/// `mov eax, esi; lock cmpxchg [rip+..], di; jne` back to the start.
pub(crate) const DRAIN_LOOP_RVA: usize = 0x4ea_4ed1;
pub(crate) const DRAIN_LOOP: &[u8] =
    &[0x89, 0xf0, 0x66, 0xf0, 0x0f, 0xb1, 0x3d, 0xf8, 0x0a, 0xad, 0x04, 0x75, 0xf3];
/// The published index that loop works on.
const DRAIN_COMMIT_RVA: usize = 0x4ea_4edc + 0x4ad_0af8;

/// What follows the call in the first loop's place: a no-op of 5 bytes. The
/// function then only takes its registers back and returns.
const PUSH_AFTER: &[u8] = &[0x0f, 0x1f, 0x44, 0x00, 0x00];
/// And in the second's: `mov rcx, r15; xor r9d, r9d` and a no-op. The code
/// after it still wants both, and a call may change them.
const DRAIN_AFTER: &[u8] = &[0x4c, 0x89, 0xf9, 0x45, 0x31, 0xc9, 0x66, 0x90];

/// Puts a call of `shim` and then `after` where the loop `bytes` stands.
///
/// # Safety
/// The image of `size` bytes at `base` is mapped, and no thread runs in it.
#[cfg(windows)]
unsafe fn replace(
    base: usize,
    size: usize,
    pool: &mut super::DetourPool,
    (offset, bytes, after): (usize, &[u8], &[u8]),
    shim: usize,
) -> super::RecompStatus {
    use super::RecompStatus::{Differs, Done, Failed};
    debug_assert_eq!(bytes.len(), 5 + after.len());
    // SAFETY: as the caller says.
    match unsafe { super::matches_code(base, size, offset, bytes) } {
        Err(why) => return Failed(why),
        Ok(false) => return Differs,
        Ok(true) => {}
    }
    let Some(stub) = pool.emit_tail_jump(shim) else {
        return Failed("no room in detour pool");
    };
    let Some(mut call) = crate::console_insn::jump(base + offset, stub) else {
        return Failed("stub out of rel32 reach");
    };
    call[0] = 0xe8; // `call` reaches as `jmp` does.
    let code = [&call, after].concat();
    // SAFETY: the bytes just compared, in code no thread runs yet.
    match unsafe { super::write_code(base + offset, &code) } {
        Ok(()) => Done,
        Err(why) => Failed(why),
    }
}

/// Replaces both loops; how many of them were there.
///
/// # Safety
/// As [`super::apply_with_config`].
#[cfg(windows)]
pub(crate) unsafe fn apply(base: usize, size: usize, pool: &mut super::DetourPool) -> usize {
    DRAIN_COMMIT.store(base + DRAIN_COMMIT_RVA, Relaxed);
    let sites = [
        ((PUSH_LOOP_RVA, PUSH_LOOP, PUSH_AFTER), push_turn as *const () as usize),
        ((DRAIN_LOOP_RVA, DRAIN_LOOP, DRAIN_AFTER), drain_turn as *const () as usize),
    ];
    let mut replaced = 0;
    for (site, shim) in sites {
        // SAFETY: delegated to caller.
        let status = unsafe { replace(base, size, pool, site, shim) };
        if status == super::RecompStatus::Done {
            replaced += 1;
        } else {
            tracing::warn!(offset = format_args!("{:#x}", site.0), ?status, "turn wait left as it is");
        }
    }
    replaced
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    const SLOTS: u16 = 64;

    /// The title's ring as far as the waits go.
    #[repr(C)]
    struct Ring {
        slots: u64,
        rest: u64,
        read: AtomicU16,
        ticket: AtomicU16,
        commit: AtomicU16,
        slot_count: u16,
    }

    fn ring() -> Ring {
        Ring {
            slots: 0,
            rest: 0,
            read: AtomicU16::new(0),
            ticket: AtomicU16::new(0),
            commit: AtomicU16::new(0),
            slot_count: SLOTS,
        }
    }

    /// `threads` threads take `each` tickets of `ring` and publish them
    /// through `turn`; the time it took and the longest single wait.
    fn race(ring: &Ring, threads: usize, each: usize, turn: impl Fn(&Ring, u16, u16) + Sync) -> (Duration, Duration) {
        let longest = std::sync::Mutex::new(Duration::ZERO);
        let start = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    let mut most = Duration::ZERO;
                    for _ in 0..each {
                        let mut old = ring.ticket.load(Relaxed);
                        while let Err(now) =
                            ring.ticket.compare_exchange_weak(old, (old + 1) % ring.slot_count, SeqCst, Relaxed)
                        {
                            old = now;
                        }
                        let begun = Instant::now();
                        turn(ring, old, (old + 1) % ring.slot_count);
                        most = most.max(begun.elapsed());
                    }
                    let mut longest = longest.lock().unwrap();
                    *longest = most.max(*longest);
                });
            }
        });
        (start.elapsed(), *longest.lock().unwrap())
    }

    /// More threads than cores: every ticket is published once and in order
    /// (the index ends where the tickets do), and none hangs.
    #[test]
    fn every_ticket_is_published_with_more_threads_than_cores() {
        let threads = 2 * std::thread::available_parallelism().map_or(8, |n| n.get()).min(24);
        let ring = ring();
        let (all, longest) = race(&ring, threads, 2_000, |ring, old, next| {
            // SAFETY: the ring outlives the call.
            assert_eq!(unsafe { wait_turn(&ring.commit, old.into(), next.into()) }, old.into());
        });
        let end = (threads * 2_000 % usize::from(SLOTS)) as u16;
        assert_eq!((ring.ticket.load(Relaxed), ring.commit.load(Relaxed)), (end, end));
        println!("{threads} threads: {all:?} in all, longest wait {longest:?}");
        assert!(sleeps() > 0, "nobody ever slept: the wait still burns");
    }

    /// A thread that waits for its turn gives its core away: next to nothing
    /// of its own time goes by while the one before it is held up.
    #[test]
    fn a_long_wait_burns_no_time() {
        use windows_sys::Win32::Foundation::FILETIME;
        use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
        fn ran() -> Duration {
            let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
            let (mut a, mut b, mut kernel, mut user) = (zero, zero, zero, zero);
            // SAFETY: four times to write to, of the calling thread.
            unsafe { GetThreadTimes(GetCurrentThread(), &mut a, &mut b, &mut kernel, &mut user) };
            let ticks = |t: FILETIME| u64::from(t.dwHighDateTime) << 32 | u64::from(t.dwLowDateTime);
            Duration::from_nanos(100 * (ticks(kernel) + ticks(user)))
        }
        let commit = AtomicU16::new(0);
        std::thread::scope(|s| {
            let second = s.spawn(|| {
                let before = ran();
                // SAFETY: alive for the scope.
                unsafe { wait_turn(&commit, 1, 2) };
                ran() - before
            });
            std::thread::sleep(Duration::from_millis(400));
            // SAFETY: as above.
            unsafe { wait_turn(&commit, 0, 1) };
            let burnt = second.join().unwrap();
            assert!(burnt < Duration::from_millis(100), "{burnt:?} of 400 ms");
        });
        assert_eq!(commit.load(Relaxed), 2);
    }

    /// The title's own push function, patched as in the game, run by more
    /// threads than there are cores (`VICTORY_TEST_GAME_EXE` names the
    /// image; without it only the patched bytes' lengths are checked).
    #[test]
    fn the_titles_own_push_works_with_the_wait_in_its_place() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };
        assert_eq!(PUSH_LOOP.len(), 5 + PUSH_AFTER.len());
        assert_eq!(DRAIN_LOOP.len(), 5 + DRAIN_AFTER.len());
        let Ok(path) = std::env::var("VICTORY_TEST_GAME_EXE") else {
            return;
        };
        let file = std::fs::read(path).unwrap();
        let word = |at: usize| u32::from_le_bytes(file[at..at + 4].try_into().unwrap()) as usize;
        let half = |at: usize| usize::from(u16::from_le_bytes(file[at..at + 2].try_into().unwrap()));
        let pe = word(0x3c);
        let bytes = |rva: usize, len: usize| {
            (0..half(pe + 6))
                .map(|i| pe + 24 + half(pe + 20) + 40 * i)
                .find_map(|s| {
                    let (va, raw_len, raw) = (word(s + 12), word(s + 16), word(s + 20));
                    (va..va + raw_len).contains(&rva).then(|| file[raw + rva - va..][..len].to_vec())
                })
                .expect("in a section")
        };
        assert_eq!(bytes(DRAIN_LOOP_RVA, DRAIN_LOOP.len()), DRAIN_LOOP);
        assert_eq!(bytes(PUSH_LOOP_RVA, PUSH_LOOP.len()), PUSH_LOOP);

        const START: usize = 0x24_25d0;
        const LEN: usize = 0x108;
        const PAGES: usize = 0x25_0000;
        // SAFETY: our own memory; the function calls nothing for an empty
        // callback, and only touches the ring and its slots.
        unsafe {
            let mem = VirtualAlloc(std::ptr::null(), PAGES, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE).cast::<u8>();
            assert!(!mem.is_null());
            mem.add(START).copy_from(bytes(START, LEN).as_ptr(), LEN);
            let base = mem as usize;
            let mut pool = super::super::DetourPool::new(base).unwrap();
            let site = (PUSH_LOOP_RVA, PUSH_LOOP, PUSH_AFTER);
            let done = replace(base, PAGES, &mut pool, site, push_turn as *const () as usize);
            assert_eq!(done, super::super::RecompStatus::Done);

            let mut slots = vec![0u64; usize::from(SLOTS) * 0xa8 / 8];
            let mut ring = ring();
            ring.slots = slots.as_mut_ptr() as u64;
            // Never "full": nothing reads this ring, and 0xffff is no slot.
            ring.read = AtomicU16::new(u16::MAX);
            let push: extern "win64" fn(*const Ring, *const [u64; 4]) = std::mem::transmute(mem.add(START));
            let at = &raw const ring as usize;
            let threads = 2 * std::thread::available_parallelism().map_or(8, |n| n.get()).min(24);
            std::thread::scope(|s| {
                for _ in 0..threads {
                    s.spawn(move || {
                        let empty = [0u64; 4];
                        for _ in 0..2_000 {
                            push(at as *const Ring, &empty);
                        }
                    });
                }
            });
            let end = (threads * 2_000 % usize::from(SLOTS)) as u16;
            assert_eq!((ring.ticket.load(Relaxed), ring.commit.load(Relaxed)), (end, end));
            VirtualFree(mem.cast(), 0, MEM_RELEASE);
        }
    }

    /// What the change buys, for the report: the same race with the title's
    /// own loop. Burns every core for some seconds, so it is asked for.
    #[test]
    #[ignore = "burns every core"]
    fn both_waits_side_by_side() {
        let cores = std::thread::available_parallelism().map_or(8, |n| n.get());
        for threads in [cores / 2, cores, cores + 2, 2 * cores] {
            for sleeps in [0, 1, 0, 1] {
                SLEEPS.store(sleeps, Relaxed);
                let (all, longest) = race(&ring(), threads, 200, |ring, old, next| {
                    // SAFETY: the ring outlives the call.
                    unsafe { wait_turn(&ring.commit, old.into(), next.into()) };
                });
                println!("{cores} cores, {threads} threads, sleeps={sleeps}: {all:?}, longest wait {longest:?}");
            }
        }
        SLEEPS.store(1, Relaxed);
    }
}
