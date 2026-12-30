//! First-write tracking of title memory that the copy path actually touches.
//! VEH lookup uses an append-only table. Fault handling never takes a Rust
//! mutex, touches title bytes or allocates. Mapping events own the registry.

use std::{
    collections::{BTreeMap, BTreeSet},
    ptr,
    sync::{
        Arc, LazyLock, Mutex, OnceLock, Weak, mpsc,
        atomic::{
            AtomicBool, AtomicPtr, AtomicU16, AtomicU64,
            Ordering::{AcqRel, Acquire, Relaxed, Release},
        },
    },
};

use victory_hle::oldwolf_graphics::MemoryEvent;
use windows_sys::Win32::{
    Foundation::EXCEPTION_ACCESS_VIOLATION,
    System::{
        Diagnostics::Debug::{AddVectoredExceptionHandler, EXCEPTION_POINTERS},
        Memory::{
            MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READONLY, PAGE_READWRITE, VirtualProtect,
            VirtualQuery,
        },
    },
};

use crate::guest::core_memory::hot;

pub(super) const PAGE: u64 = 4096;
pub(super) const PAGES: usize = 16;
pub(super) const CHUNK: u64 = PAGE * PAGES as u64;
const SLOTS: usize = 1 << 19;
static CLOCK: AtomicU64 = AtomicU64::new(1);
static CHANGE: AtomicU64 = AtomicU64::new(1);
static PRIVATE_TRACKING_EPOCH: AtomicU64 = AtomicU64::new(1);
static DIRTY_GROUPS: AtomicPtr<Group> = AtomicPtr::new(ptr::null_mut());
#[derive(Default)]
struct DirtyDrain {
    next: Option<&'static Group>,
    delivering: Option<(&'static Group, u16, u64)>,
    frame: u64,
    remaining: usize,
}

static DRAIN_DIRTY: LazyLock<Mutex<DirtyDrain>> = LazyLock::new(Mutex::default);
const DIRTY_NOTICES_PER_PRESENT: usize = 4096;
static NEXT_TEXTURE_STAMP: AtomicU64 = AtomicU64::new(1);

pub(crate) fn indexed_textures() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    track_textures()
        && *ON.get_or_init(|| std::env::var_os("OLDWOLF_TEXTURE_DIRTY_INDEX").is_none_or(|v| v != "0"))
}

fn notify_texture_writes() -> bool {
    if DIRTY_GROUPS.load(Acquire).is_null()
        && !DIRTY_BACKLOG.load(Acquire)
    {
        return true;
    }
    let Ok(mut drain) = DRAIN_DIRTY.try_lock() else { return false };
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(1);
    let frame = super::frame_number();
    if drain.frame != frame {
        drain.frame = frame;
        drain.remaining = if crate::image_memory::scratch_budget() {
            DIRTY_NOTICES_PER_PRESENT
        } else {
            usize::MAX
        };
    }
    if drain.next.is_none() && drain.delivering.is_none() {
        DIRTY_BACKLOG.store(true, Release);
        drain.next = unsafe { DIRTY_GROUPS.swap(ptr::null_mut(), AcqRel).as_ref() };
    }
    while drain.remaining != 0 && std::time::Instant::now() < deadline {
        let (group, mask, mut cursor) = if let Some(work) = drain.delivering.take() {
            work
        } else {
            let Some(group) = drain.next else { break };
            // Read the link before clearing the mask and allowing requeue.
            drain.next = unsafe { group.dirty_next.load(Relaxed).as_ref() };
            drain.remaining -= 1;
            (group, group.dirty_pages.swap(0, AcqRel), 0)
        };
        use std::ops::Bound::{Excluded, Unbounded};
        let Ok(watchers) = group.textures.try_lock() else {
            drain.delivering = Some((group, mask, cursor));
            break;
        };
        let mut entries = watchers.range((Excluded(cursor), Unbounded));
        while drain.remaining != 0 && std::time::Instant::now() < deadline {
            let Some((&id, (pages, watcher))) = entries.next() else { break };
            cursor = id;
            drain.remaining -= 1;
            if mask & pages != 0
                && let Some(watch) = watcher.upgrade()
            {
                let mut pending = watch.pending.lock().unwrap_or_else(|e| e.into_inner());
                let group_key = ptr::from_ref(group).addr();
                pending.entry(group_key).or_insert((group, 0)).1 |= mask & pages;
                watch.revision.fetch_add(1, Release);
            }
        }
        if entries.next().is_some() {
            drain.delivering = Some((group, mask, cursor));
        }
    }
    let pending = drain.next.is_some() || drain.delivering.is_some();
    DIRTY_BACKLOG.store(pending, Release);
    !pending && DIRTY_GROUPS.load(Acquire).is_null()
}

static DIRTY_BACKLOG: AtomicBool = AtomicBool::new(false);
static FAULTS: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);
static FALLBACK_BREAKDOWN: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static ARM_FAIL_REASONS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static SYNC_RESTORED_ARMS: AtomicU64 = AtomicU64::new(0);
static ACTIVE_KERNEL_WRITES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static GROUPS: AtomicU64 = AtomicU64::new(0);
static ALIASES: AtomicU64 = AtomicU64::new(0);

pub(super) fn metadata_counts() -> (u64, u64) {
    (GROUPS.load(Relaxed), ALIASES.load(Relaxed))
}
static TABLE: AtomicPtr<AtomicPtr<Alias>> = AtomicPtr::new(ptr::null_mut());

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    super::enabled()
        && *ON.get_or_init(|| std::env::var_os("OLDWOLF_COPY_DIRTY_PAGES").is_none_or(|v| v != "0"))
}

fn install() -> bool {
    static READY: OnceLock<bool> = OnceLock::new();
    *READY.get_or_init(|| {
        let slots = (0..SLOTS)
            .map(|_| AtomicPtr::new(ptr::null_mut()))
            .collect::<Vec<_>>();
        let table = Box::leak(slots.into_boxed_slice());
        TABLE.store(table.as_mut_ptr(), Release);
        let installed = unsafe { !AddVectoredExceptionHandler(1, Some(fault)).is_null() };
        if !installed {
            eprintln!("oldwolf copy write tracking | vectored handler unavailable");
        }
        installed
    })
}

pub(super) fn take_stats() -> (u64, u64) {
    (FAULTS.swap(0, Relaxed), FALLBACKS.swap(0, Relaxed))
}

pub(super) fn take_fallback_breakdown() -> [u64; 3] {
    FALLBACK_BREAKDOWN.each_ref().map(|c| c.swap(0, Relaxed))
}

pub(super) fn take_arm_fail_reasons() -> ([u64; 4], u64) {
    (
        ARM_FAIL_REASONS.each_ref().map(|c| c.swap(0, Relaxed)),
        SYNC_RESTORED_ARMS.swap(0, Relaxed),
    )
}

pub(super) fn note_fallback_no_group() {
    FALLBACKS.fetch_add(1, Relaxed);
    FALLBACK_BREAKDOWN[0].fetch_add(1, Relaxed);
}

pub(super) fn note_fallback_arm_failed() {
    FALLBACKS.fetch_add(1, Relaxed);
    FALLBACK_BREAKDOWN[1].fetch_add(1, Relaxed);
}

pub(super) fn note_fallback_texture() {
    FALLBACKS.fetch_add(1, Relaxed);
    FALLBACK_BREAKDOWN[2].fetch_add(1, Relaxed);
}

#[derive(Default)]
struct TextureStamp {
    id: u64,
    revision: AtomicU64,
    completed: AtomicU64,
    pending: Mutex<BTreeMap<usize, (&'static Group, u16)>>,
}

pub(super) struct Group {
    pub(super) revision: AtomicU64,
    pub(super) versions: [AtomicU64; PAGES],
    aliases: Mutex<BTreeSet<u64>>,
    complete: AtomicBool,
    requested_arm: AtomicU16,
    dirty_pages: AtomicU16,
    dirty_next: AtomicPtr<Group>,
    has_textures: AtomicBool,
    coalesce_faults: bool,
    textures: Mutex<BTreeMap<u64, (u16, Weak<TextureStamp>)>>,
}

impl Group {
    pub(super) fn is_complete(&self) -> bool {
        self.complete.load(Acquire)
    }

    fn new() -> Self {
        if crate::image_memory::shared_budget() {
            GROUPS.fetch_add(1, Relaxed);
        }
        Self {
            revision: AtomicU64::new(1),
            versions: [const { AtomicU64::new(1) }; PAGES],
            aliases: Mutex::default(),
            complete: AtomicBool::new(true),
            requested_arm: AtomicU16::new(0),
            dirty_pages: AtomicU16::new(0),
            dirty_next: AtomicPtr::new(ptr::null_mut()),
            has_textures: AtomicBool::new(false),
            coalesce_faults: crate::image_memory::scratch_budget(),
            textures: Mutex::default(),
        }
    }

    fn changed(&'static self, mut mask: u16) {
        if mask == 0 {
            return;
        }
        let dirty = mask;
        let epoch = CLOCK.fetch_add(1, AcqRel) + 1;
        while mask != 0 {
            let index = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            self.versions[index].fetch_max(epoch, Release);
        }
        self.revision.fetch_add(1, Release);
        CHANGE.fetch_add(1, Release);
        if self.has_textures.load(Acquire) && self.dirty_pages.fetch_or(dirty, AcqRel) == 0 {
            let mut head = DIRTY_GROUPS.load(Acquire);
            loop {
                self.dirty_next.store(head, Relaxed);
                match DIRTY_GROUPS.compare_exchange_weak(head, ptr::from_ref(self).cast_mut(), Release, Acquire) {
                    Ok(_) => break,
                    Err(next) => head = next,
                }
            }
        }
    }

    pub(super) fn arm_upload(&'static self, mask: u16) -> u16 {
        if !async_upload_watch() {
            return self.arm(mask);
        }
        if !self.complete.load(Acquire) {
            ARM_FAIL_REASONS[0].fetch_add(1, Relaxed);
            return mask;
        }
        let (armed, restored_ready, unarmable, got_aliases) =
            if let Ok(aliases) = self.aliases.try_lock()
                && !aliases.is_empty()
            {
                let (a, r, u) = aliases.iter().fold((mask, mask, 0u16), |(bits, rest, skip), &base| {
                    match lookup(base, false) {
                        Some(alias) if ptr::eq(alias.group.load(Acquire), self) => {
                            let ar = alias.armed.load(Acquire) | alias.readonly.load(Acquire);
                            let managed = alias.managed.load(Acquire);
                            let rr = (ar | alias.restored.load(Acquire)) & managed;
                            (
                                bits & ar,
                                rest & rr,
                                skip | alias.unarmable.load(Acquire) | !managed,
                            )
                        }
                        _ => (0, 0, skip),
                    }
                });
                (a, r, u, true)
            } else {
                (0, 0, 0, false)
            };
        let mut missing = mask & !armed;
        if missing == 0 {
            return 0;
        }
        // Re-arming previously armed (restored) pages avoids VirtualQuery and
        // takes ~1 us, preventing repeat fallback storms and double uploads.
        let sync_mask = missing & restored_ready & !unarmable;
        if sync_mask != 0 && sync_restored_watch() && ACTIVE_KERNEL_WRITES.load(Acquire) == 0 {
            let sync_failed = self.arm(sync_mask);
            let armed_now = sync_mask & !sync_failed;
            if armed_now != 0 {
                SYNC_RESTORED_ARMS.fetch_add(1, Relaxed);
                missing &= !armed_now;
                if missing == 0 {
                    return 0;
                }
            }
        }
        let to_request = missing & !unarmable;
        if to_request != 0 && self.requested_arm.fetch_or(to_request, AcqRel) == 0
            && arm_worker().is_none_or(|worker| worker.send(self).is_err())
        {
            self.requested_arm.store(0, Release);
        }
        if !got_aliases {
            ARM_FAIL_REASONS[3].fetch_add(1, Relaxed);
        } else if missing & unarmable != 0 {
            ARM_FAIL_REASONS[1].fetch_add(1, Relaxed);
        } else {
            ARM_FAIL_REASONS[2].fetch_add(1, Relaxed);
        }
        missing
    }

    /// Arm every currently mapped alias. Only aliases still writable at the
    /// OS level need protection. Unsupported pages return a conservative mask.
    pub(super) fn arm(&self, mask: u16) -> u16 {
        if !self.complete.load(Acquire) {
            return mask;
        }
        let active = (ACTIVE_KERNEL_WRITES.load(Acquire) != 0)
            .then(|| KERNEL_WRITES.lock().unwrap_or_else(|e| e.into_inner()));
        let aliases = self.aliases.lock().unwrap_or_else(|e| e.into_inner());
        if aliases.is_empty() {
            return mask;
        }
        aliases.iter().fold(0, |failed, &base| {
            let pending = active.as_ref().map_or(0, |active| {
                active
                    .range((base + 1, 0)..)
                    .fold(0, |bits, (&(end, start), _)| {
                        bits | mask_in(base, start..end)
                    })
            });
            failed
                | pending & mask
                | lookup(base, false).map_or(mask, |alias| alias.arm(self, mask & !pending))
        })
    }
}

fn sync_restored_watch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_SYNC_RESTORED_WATCH").is_none_or(|v| v != "0"))
}

fn async_upload_watch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::image_memory::scratch_budget()
        && *ON.get_or_init(|| std::env::var_os("OLDWOLF_ASYNC_UPLOAD_WATCH").is_none_or(|v| v != "0"))
}

fn arm_worker() -> Option<&'static mpsc::Sender<&'static Group>> {
    static WORKER: OnceLock<Option<mpsc::Sender<&'static Group>>> = OnceLock::new();
    WORKER.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<&'static Group>();
        std::thread::Builder::new().name("oldwolf-copy-watch".into()).spawn(move || {
            while let Ok(group) = rx.recv() {
                let mask = group.requested_arm.swap(0, AcqRel);
                if mask != 0 {
                    group.arm(mask);
                }
            }
        }).ok()?;
        Some(tx)
    }).as_ref()
}

struct Alias {
    base: u64,
    group: AtomicPtr<Group>,
    busy: AtomicBool,
    armed: AtomicU16,
    readonly: AtomicU16,
    managed: AtomicU16,
    restored: AtomicU16,
    unarmable: AtomicU16,
    /// Pages VirtualQuery found committed READWRITE (OLDWOLF_FAST_UPLOAD).
    known_rw: AtomicU16,
}

struct Locked<'a>(&'a Alias);

impl Drop for Locked<'_> {
    fn drop(&mut self) {
        self.0.busy.store(false, Release);
    }
}

impl Alias {
    fn lock(&self) -> Locked<'_> {
        while self.busy.swap(true, Acquire) {
            while self.busy.load(Relaxed) {
                std::hint::spin_loop();
            }
        }
        Locked(self)
    }

    fn group(&self) -> Option<&'static Group> {
        // SAFETY: groups are allocated for the lifetime of the process.
        unsafe { self.group.load(Acquire).as_ref() }
    }

    fn arm(&self, group: &Group, wanted: u16) -> u16 {
        self.arm_with(group, wanted, fast_upload())
    }

    fn arm_with(&self, group: &Group, mut wanted: u16, cached: bool) -> u16 {
        let _lock = self.lock();
        if !ptr::eq(self.group.load(Acquire), group) {
            return wanted;
        }
        let mut armed = self.armed.load(Relaxed);
        let mut readonly = self.readonly.load(Relaxed);
        let managed = self.managed.load(Relaxed);
        let mut failed = wanted & !managed;
        wanted &= managed & !(armed | readonly);
        // VirtualQuery walks to the end of the same-attribute extent: ~0.33 ms
        // per call on a uniform 128 MB region. The cache bits are cleared by
        // every protection event that reaches this alias (open with
        // forget_protection, detach, attach, register_private), so a cached
        // answer is what VirtualQuery would say now.
        let mut known_rw = 0;
        if cached {
            let skip = self.unarmable.load(Relaxed) & wanted;
            failed |= skip;
            wanted &= !skip;
            known_rw = self.known_rw.load(Relaxed);
        }
        if wanted != 0 {
            // A page held in VRAM is read-only by `hot`: it goes home first.
            hot::shared(self.base, self.base + CHUNK, hot::Cause::Texture);
        }
        while wanted != 0 {
            let first = wanted.trailing_zeros() as u64;
            let start = self.base + first * PAGE;
            let restored = self.restored.load(Relaxed) & wanted;
            if restored & (1 << first) != 0 {
                let count = (restored >> first).trailing_ones() as u64;
                let run = bits(first..first + count);
                if protect(start, count * PAGE, PAGE_READONLY) {
                    armed |= run;
                    wanted &= !run;
                    continue;
                }
                self.restored.fetch_and(!run, Relaxed);
            }
            let (committed, protection, stop) = if known_rw & (1 << first) != 0 {
                (true, PAGE_READWRITE, first + (known_rw >> first).trailing_ones() as u64)
            } else {
                let _time = super::timing::measure(super::timing::Phase::ArmQuery);
                super::timing::note_arm_query();
                let mut info = MEMORY_BASIC_INFORMATION::default();
                let queried =
                    unsafe { VirtualQuery(start as *const _, &mut info, size_of_val(&info)) };
                let stop = if queried == 0 {
                    first + 1
                } else {
                    ((((info.BaseAddress.addr() + info.RegionSize) as u64).saturating_sub(self.base))
                        / PAGE)
                        .clamp(first + 1, PAGES as u64)
                };
                let committed = queried != 0 && info.State == MEM_COMMIT;
                if cached && committed && info.Protect == PAGE_READWRITE {
                    known_rw |= bits(first..stop) & wanted;
                }
                (committed, info.Protect, stop)
            };
            let available = bits(first..stop) & wanted;
            if !committed {
                failed |= available;
            } else if protection == PAGE_READWRITE {
                let mut to_arm = available;
                while to_arm != 0 {
                    let begin = to_arm.trailing_zeros() as u64;
                    let count = (to_arm >> begin).trailing_ones() as u64;
                    let part = bits(begin..begin + count);
                    if protect(self.base + begin * PAGE, count * PAGE, PAGE_READONLY) {
                        armed |= part;
                    } else {
                        failed |= part;
                    }
                    to_arm &= !part;
                }
            } else if protection == PAGE_READONLY {
                readonly |= available;
            } else {
                failed |= available;
            }
            wanted &= !available;
        }
        self.armed.store(armed, Release);
        self.readonly.store(readonly, Release);
        if cached {
            // A failed VirtualProtect means the page is not what we cached.
            self.known_rw.store(known_rw & !failed, Release);
        }
        if failed != 0 {
            self.unarmable.fetch_or(failed, Release);
        }
        if (armed | readonly) != 0 {
            self.unarmable.fetch_and(!(armed | readonly), Release);
        }
        failed
    }

    /// Restore protections before kernel writes and before a view is retired.
    fn open(&self, mask: u16, detach: bool, forget_protection: bool) {
        let _lock = self.lock();
        if let Some(group) = self.group() {
            group.changed(mask);
        }
        let mut armed = self.armed.load(Relaxed);
        let mut reopen = armed & mask;
        if reopen != 0 {
            hot::shared(self.base, self.base + CHUNK, hot::Cause::Host);
        }
        while reopen != 0 {
            let first = reopen.trailing_zeros() as u64;
            let count = (reopen >> first).trailing_ones() as u64;
            let run = bits(first..first + count);
            if protect(self.base + first * PAGE, count * PAGE, PAGE_READWRITE) || detach {
                armed &= !run;
                self.restored.fetch_or(run, Release);
            }
            reopen &= !run;
        }
        self.armed.store(armed, Release);
        self.readonly.fetch_and(!mask, Release);
        self.unarmable.fetch_and(!mask, Release);
        if forget_protection {
            self.restored.fetch_and(!mask, Release);
            self.known_rw.fetch_and(!mask, Release);
        }
        if detach {
            self.readonly.store(0, Release);
            self.restored.store(0, Release);
            self.unarmable.store(0, Release);
            self.known_rw.store(0, Release);
            self.group.store(ptr::null_mut(), Release);
        }
    }
}

fn bits(range: std::ops::Range<u64>) -> u16 {
    (((1u32 << range.end) - 1) ^ ((1u32 << range.start) - 1)) as u16
}

fn protect(base: u64, bytes: u64, protection: u32) -> bool {
    let mut old = 0;
    unsafe { VirtualProtect(base as *const _, bytes as usize, protection, &mut old) != 0 }
}

/// OLDWOLF_FAST_UPLOAD=1: Alias::arm answers from its per-chunk protection
/// cache (`known_rw`, `unarmable`) and calls VirtualQuery only for pages it
/// has not seen since the last protection event. Default off.
pub(super) fn fast_upload() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_FAST_UPLOAD").is_some_and(|v| v == "1"))
}

fn lookup(base: u64, insert: bool) -> Option<&'static Alias> {
    let table = TABLE.load(Acquire);
    if table.is_null() {
        return None;
    }
    let page = base / CHUNK;
    let hash = (page.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32) as usize;
    for probe in 0..SLOTS {
        let slot = unsafe { &*table.add((hash + probe) & (SLOTS - 1)) };
        let mut pointer = slot.load(Acquire);
        if pointer.is_null() {
            if !insert {
                return None;
            }
            let new = Box::into_raw(Box::new(Alias {
                base,
                group: AtomicPtr::new(ptr::null_mut()),
                busy: AtomicBool::new(false),
                armed: AtomicU16::new(0),
                readonly: AtomicU16::new(0),
                managed: AtomicU16::new(0),
                restored: AtomicU16::new(0),
                unarmable: AtomicU16::new(0),
                known_rw: AtomicU16::new(0),
            }));
            match slot.compare_exchange(ptr::null_mut(), new, AcqRel, Acquire) {
                Ok(_) => {
                    pointer = new;
                    if crate::image_memory::shared_budget() {
                        ALIASES.fetch_add(1, Relaxed);
                    }
                }
                Err(existing) => {
                    unsafe { drop(Box::from_raw(new)) };
                    pointer = existing;
                }
            }
        }
        let alias = unsafe { &*pointer };
        if alias.base == base {
            return Some(alias);
        }
    }
    None
}

unsafe extern "system" fn fault(info: *mut EXCEPTION_POINTERS) -> i32 {
    let Some(info) = (unsafe { info.as_ref() }) else {
        return 0;
    };
    let Some(record) = (unsafe { info.ExceptionRecord.as_ref() }) else {
        return 0;
    };
    if record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION
        || record.NumberParameters < 2
        || record.ExceptionInformation[0] != 1
    {
        return 0;
    }
    let address = record.ExceptionInformation[1] as u64;
    let base = address / CHUNK * CHUNK;
    let Some(alias) = lookup(base, false) else {
        return 0;
    };
    let bit = 1u16 << ((address - base) / PAGE);
    let lock = alias.lock();
    let Some(group) = alias.group() else { return 0 };
    let armed = alias.armed.load(Relaxed);
    if armed & bit != 0 {
        if let Some(context) = unsafe { info.ContextRecord.as_ref() } {
            crate::memory_trace::cpu_fault(address, context.Rip);
        }
        let mut first = u64::from(bit.trailing_zeros());
        let mut stop = first + 1;
        if group.coalesce_faults && group.has_textures.load(Acquire) {
            while first > 0 && armed & (1 << (first - 1)) != 0 {
                first -= 1;
            }
            while stop < PAGES as u64 && armed & (1 << stop) != 0 {
                stop += 1;
            }
        }
        let opened = bits(first..stop);
        group.changed(opened);
        // This handler may come first, and the write goes through behind it:
        // `hot` would never hear of it.
        hot::shared(base, base + CHUNK, hot::Cause::Cpu);
        if !protect(base + first * PAGE, (stop - first) * PAGE, PAGE_READWRITE) {
            return 0;
        }
        alias.armed.fetch_and(!opened, Release);
        alias.restored.fetch_or(opened, Release);
        FAULTS.fetch_add(1, Relaxed);
        drop(lock);
        crate::guest::core_textures::opened(base + first * PAGE, base + stop * PAGE);
        return -1;
    }
    // A second thread may have trapped before the first restored this page.
    if alias.restored.load(Relaxed) & bit != 0 {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        let found = unsafe { VirtualQuery(address as *const _, &mut info, size_of_val(&info)) };
        if found != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE {
            return -1;
        }
    }
    0
}

pub(crate) struct RangeStamp {
    blocks: Vec<(&'static Group, u16, [u64; PAGES])>,
    checked: AtomicU64,
    indexed: Option<Arc<TextureStamp>>,
    subscriptions: Vec<(&'static Group, u16)>,
}

pub(crate) struct TextureSnapshot {
    pub(crate) revision: u64,
    groups: Vec<(&'static Group, u64)>,
}

impl TextureSnapshot {
    pub(crate) fn changed(&self) -> bool {
        self.groups.iter().any(|(group, revision)| group.revision.load(Acquire) != *revision)
    }
}

impl Drop for RangeStamp {
    fn drop(&mut self) {
        if let Some(flag) = &self.indexed {
            for (group, _) in &self.subscriptions {
                let mut watchers = group.textures.lock().unwrap_or_else(|e| e.into_inner());
                watchers.remove(&flag.id);
                group.has_textures.store(!watchers.is_empty(), Release);
            }
        }
    }
}

impl RangeStamp {
    pub(crate) fn capture(address: u64, size: u64) -> Option<Self> {
        Self::capture_until(address, size, None).ok().flatten()
    }

    pub(crate) fn capture_until(
        address: u64, size: u64, deadline: Option<std::time::Instant>,
    ) -> Result<Option<Self>, ()> {
        let Some(end) = address.checked_add(size) else { return Ok(None) };
        if indexed_textures() {
            notify_texture_writes();
        }
        let mut stamp = Self {
            checked: AtomicU64::new(CHANGE.load(Acquire)),
            blocks: Vec::new(),
            indexed: indexed_textures().then(|| Arc::new(TextureStamp {
                id: NEXT_TEXTURE_STAMP.fetch_add(1, Relaxed),
                ..TextureStamp::default()
            })),
            subscriptions: Vec::new(),
        };
        for block in address / CHUNK..end.div_ceil(CHUNK) {
            if deadline.is_some_and(|limit| std::time::Instant::now() >= limit) {
                return Err(());
            }
            let base = block * CHUNK;
            let mask = mask_in(base, address..end);
            let Some(group) = watch(base) else {
                note_fallback_texture();
                return Ok(None);
            };
            if let Some(flag) = &stamp.indexed {
                let mut watchers = group.textures.lock().unwrap_or_else(|e| e.into_inner());
                watchers.entry(flag.id)
                    .and_modify(|(pages, _)| *pages |= mask)
                    .or_insert_with(|| (mask, Arc::downgrade(flag)));
                group.has_textures.store(true, Release);
                stamp.subscriptions.push((group, mask));
            }
            if group.arm(mask) != 0 {
                note_fallback_texture();
                return Ok(None);
            }
            if stamp.indexed.is_some() {
                continue;
            }
            let epochs = std::array::from_fn(|page| {
                if mask & (1 << page) != 0 {
                    group.versions[page].load(Acquire)
                } else {
                    0
                }
            });
            stamp.blocks.push((group, mask, epochs));
        }
        Ok(Some(stamp))
    }

    pub(crate) fn refresh(&self, deadline: Option<std::time::Instant>) -> Option<TextureSnapshot> {
        let stamp = self.indexed.as_ref()?;
        let caught_up = notify_texture_writes();
        let (revision, pending) = {
            let mut pending = stamp.pending.lock().unwrap_or_else(|e| e.into_inner());
            (stamp.revision.load(Acquire), std::mem::take(&mut *pending))
        };
        let mut groups = Vec::with_capacity(self.subscriptions.len());
        // Only the mip being copied participates in the snapshot. Include
        // writes still waiting in the global notification queue.
        let mut failed = false;
        for &(group, mask) in &self.subscriptions {
            if deadline.is_some_and(|limit| std::time::Instant::now() >= limit) {
                let mut next = stamp.pending.lock().unwrap_or_else(|e| e.into_inner());
                for (key, (group, mask)) in pending {
                    next.entry(key).or_insert((group, 0)).1 |= mask;
                }
                return None;
            }
            let before = group.revision.load(Acquire);
            let notified = pending.get(&ptr::from_ref(group).addr()).map_or(0, |&(_, mask)| mask);
            let rearm = if caught_up { mask & (notified | group.dirty_pages.load(Acquire)) } else { mask };
            let unarmed = if rearm != 0 { group.arm(rearm) } else { 0 };
            if unarmed != 0 {
                failed = true;
                stamp.pending.lock().unwrap_or_else(|e| e.into_inner())
                    .entry(ptr::from_ref(group).addr()).or_insert((group, 0)).1 |= unarmed;
            }
            if !group.complete.load(Acquire) {
                failed = true;
            }
            groups.push((group, before));
        }
        (!failed).then_some(TextureSnapshot { revision, groups })
    }

    pub(crate) fn uploaded(&self, revision: u64) {
        if let Some(stamp) = &self.indexed {
            stamp.completed.fetch_max(revision, Release);
        }
    }

    pub(crate) fn changed(&self) -> bool {
        if let Some(flag) = &self.indexed {
            notify_texture_writes();
            return flag.revision.load(Acquire) != flag.completed.load(Acquire);
        }
        let next = CHANGE.load(Acquire);
        if next == self.checked.load(Acquire) {
            return false;
        }
        for (group, mask, previous) in &self.blocks {
            if !group.complete.load(Acquire)
                || previous
                    .iter()
                    .zip(&group.versions)
                    .enumerate()
                    .any(|(page, (&before, now))| {
                        mask & (1 << page) != 0 && before != now.load(Acquire)
                    })
            {
                return true;
            }
        }
        self.checked.fetch_max(next, Release);
        false
    }
}

pub(crate) fn track_textures() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    enabled()
        && *ON
            .get_or_init(|| std::env::var_os("OLDWOLF_COPY_TEXTURE_DIRTY").is_none_or(|v| v != "0"))
}

pub(crate) fn protected_by_us(address: u64) -> bool {
    if !enabled() {
        return false;
    }
    let base = address / CHUNK * CHUNK;
    lookup(base, false)
        .is_some_and(|alias| alias.armed.load(Acquire) & (1 << ((address - base) / PAGE)) != 0)
}

pub(crate) fn owns_protection(start: u64, end: u64) -> bool {
    // Test an existing Win32 run by write-watch block, without further queries.
    if !enabled() || end <= start {
        return false;
    }
    (start / CHUNK..end.div_ceil(CHUNK)).all(|block| {
        let base = block * CHUNK;
        let mask = mask_in(base, start..end);
        lookup(base, false).is_some_and(|alias| alias.armed.load(Acquire) & mask == mask)
    })
}

/// Whether any page in `[start, end)` is currently write-protected by write_watch.
pub(crate) fn any_protected(start: u64, end: u64) -> bool {
    if !enabled() || end <= start {
        return false;
    }
    (start / CHUNK..end.div_ceil(CHUNK)).any(|block| {
        let base = block * CHUNK;
        let mask = mask_in(base, start..end);
        lookup(base, false).is_some_and(|alias| alias.armed.load(Acquire) & mask != 0)
    })
}

type Physical = (usize, u64);
#[derive(Default)]
struct Registry {
    views: BTreeMap<u64, Physical>,
    aliases: BTreeMap<Physical, BTreeSet<u64>>,
    physical: BTreeMap<Physical, &'static Group>,
    unaligned_sections: BTreeSet<usize>,
    ordinary: BTreeMap<u64, u64>,
    in_place: BTreeMap<u64, u64>,
    private: BTreeMap<u64, &'static Group>,
}
static REGISTRY: LazyLock<Mutex<Registry>> = LazyLock::new(Mutex::default);

impl Registry {
    fn private_mask(&self, base: u64) -> u16 {
        if self.in_place.range(..base + CHUNK).next_back().is_some_and(|(_, &end)| end > base) {
            return 0;
        }
        let first = self
            .ordinary
            .range(..=base)
            .next_back()
            .map_or(base, |(&at, _)| at);
        self.ordinary
            .range(first..base + CHUNK)
            .fold(0, |mask, (&at, &end)| mask | mask_in(base, at..end))
    }

    fn attach(base: u64, group: &'static Group, managed: u16) -> bool {
        let Some(alias) = lookup(base, true) else {
            group.complete.store(false, Release);
            return false;
        };
        {
            let _lock = alias.lock();
            alias.managed.store(managed, Relaxed);
            alias.unarmable.store(0, Relaxed);
            alias.known_rw.store(0, Relaxed);
            alias.group.store(ptr::from_ref(group).cast_mut(), Release);
        }
        group
            .aliases
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(base);
        true
    }

    fn detach(base: u64) {
        if let Some(alias) = lookup(base, false) {
            let group = alias.group();
            alias.open(u16::MAX, true, true);
            if let Some(group) = group {
                group
                    .aliases
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&base);
            }
        }
    }
}

pub(super) fn watch(base: u64) -> Option<&'static Group> {
    if !enabled() || !install() {
        return None;
    }
    let mut registry = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&physical) = registry.views.get(&base) {
        if registry.unaligned_sections.contains(&physical.0) {
            return None;
        }
        if let Some(&group) = registry.physical.get(&physical) {
            return Some(group);
        }
        let group = Box::leak(Box::new(Group::new()));
        for &alias in registry.aliases.get(&physical)? {
            if !Registry::attach(alias, group, u16::MAX) {
                return None;
            }
        }
        registry.physical.insert(physical, group);
        return Some(group);
    }
    let mask = registry.private_mask(base);
    if mask == 0 {
        return None;
    }
    if let Some(&group) = registry.private.get(&base) {
        return Some(group);
    }
    let group = Box::leak(Box::new(Group::new()));
    if !Registry::attach(base, group, mask) {
        return None;
    }
    registry.private.insert(base, group);
    Some(group)
}

// Imported private pages must remain writable and GPU stores do not raise
// CPU write-watch faults. Existing users of detached groups compare normally.
pub(crate) fn exclude_in_place(start: u64, end: u64) {
    if enabled() {
        let mut registry = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
        registry.in_place.insert(start, end);
        for base in (start..end).step_by(CHUNK as usize) {
            if let Some(group) = registry.private.remove(&base) {
                group.complete.store(false, Release);
                Registry::detach(base);
            }
        }
    }
}

pub(crate) fn clip_in_place(previous: u64, start: u64, end: u64) {
    if enabled() {
        let mut registry = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
        let previous_end = registry.in_place.remove(&previous);
        registry.in_place.insert(start, end);
        if previous_end.is_some_and(|previous_end| previous < start || end < previous_end) {
            PRIVATE_TRACKING_EPOCH.fetch_add(1, Release);
        }
    }
}

pub(crate) fn include_after_in_place(start: u64) {
    if enabled() && REGISTRY.lock().unwrap_or_else(|e| e.into_inner()).in_place.remove(&start).is_some() {
        PRIVATE_TRACKING_EPOCH.fetch_add(1, Release);
    }
}

pub(super) fn private_tracking_epoch() -> u64 {
    PRIVATE_TRACKING_EPOCH.load(Acquire)
}

pub(crate) fn register_private(address: usize, size: usize) {
    if enabled() && size != 0 {
        let mut registry = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
        let changed_start = (address as u64) / PAGE * PAGE;
        let changed_end = (address.saturating_add(size) as u64).next_multiple_of(PAGE);
        let mut start = changed_start;
        let mut end = changed_end;
        if let Some((&at, &last)) = registry.ordinary.range(..=start).next_back()
            && last > start
        {
            start = at;
            end = end.max(last);
        }
        while let Some((&at, &last)) = registry.ordinary.range((start + 1)..end).next() {
            registry.ordinary.remove(&at);
            end = end.max(last);
        }
        registry.ordinary.insert(start, end);
        for (&base, &group) in registry
            .private
            .range(changed_start / CHUNK * CHUNK..changed_end)
        {
            if let Some(alias) = lookup(base, false) {
                let _lock = alias.lock();
                let changed_mask = mask_in(
                    base,
                    address as u64..address.saturating_add(size) as u64,
                );
                alias.managed.store(registry.private_mask(base), Release);
                alias.unarmable.fetch_and(!changed_mask, Release);
                alias.known_rw.fetch_and(!changed_mask, Release);
                group.changed(changed_mask);
            }
        }
    }
}

// GPU stores through a canonical view never hit the protected title alias.
pub(crate) fn direct_write(address: u64, size: u64) {
    direct_writes(std::iter::once((address, size)));
}

/// [`direct_write`] for many ranges under one registry lock.
pub(crate) fn direct_writes(ranges: impl Iterator<Item = (u64, u64)>) {
    if !enabled() || TABLE.load(Acquire).is_null() {
        return;
    }
    let mut registry = None;
    for (address, size) in ranges {
        if size == 0 {
            continue;
        }
        let end = address.saturating_add(size);
        let at = address / CHUNK * CHUNK;
        // Only registered groups need a changed notification. XMem groups are
        // shared by every VA for the same physical tile.
        let reg = registry.get_or_insert_with(|| REGISTRY.lock().unwrap_or_else(|p| p.into_inner()));
        for (&base, key) in reg.views.range(at..end) {
            if let Some(group) = reg.physical.get(key) {
                group.changed(mask_in(base, address..end));
            }
        }
        for (&base, group) in reg.private.range(at..end) {
            group.changed(mask_in(base, address..end));
        }
    }
}

/// A texture's own watch takes these pages (`WATCH_TAKES`): they are open, what
/// was known of them is forgotten, and who relied on them looks again.
pub(crate) fn give_up(start: u64, end: u64) {
    open_range_inner(start as usize, (end - start) as usize, false, true);
}

/// A texture's own watch has opened its pages, which were taken for read-only
/// ones of the title here: stores into them were seen by nobody.
pub(crate) fn no_longer_read_only(start: u64, end: u64) {
    if !enabled() || end <= start || TABLE.load(Acquire).is_null() {
        return;
    }
    for block in start / CHUNK..end.div_ceil(CHUNK) {
        let base = block * CHUNK;
        let mask = mask_in(base, start..end);
        let Some(alias) = lookup(base, false).filter(|alias| alias.readonly.load(Acquire) & mask != 0) else { continue };
        let _lock = alias.lock();
        let gone = alias.readonly.fetch_and(!mask, AcqRel) & mask;
        if gone != 0 && let Some(group) = alias.group() {
            group.changed(gone);
        }
    }
}

pub(crate) fn open_range(address: usize, size: usize, detach: bool) {
    open_range_inner(address, size, detach, false);
}

fn open_range_inner(address: usize, size: usize, detach: bool, forget_protection: bool) {
    if !enabled() || size == 0 || TABLE.load(Acquire).is_null() {
        return;
    }
    let start = address as u64;
    let end = address.saturating_add(size) as u64;
    for block in start / CHUNK..end.div_ceil(CHUNK) {
        let base = block * CHUNK;
        let mask = mask_in(base, start..end);
        if detach && mask == u16::MAX {
            Registry::detach(base);
        } else if let Some(alias) = lookup(base, false) {
            alias.open(mask, false, forget_protection);
        }
    }
}

fn mask_in(base: u64, range: std::ops::Range<u64>) -> u16 {
    let start = range.start.max(base);
    let end = range.end.min(base + CHUNK);
    if start >= end {
        return 0;
    }
    bits((start - base) / PAGE..(end - base).div_ceil(PAGE))
}

static KERNEL_WRITES: Mutex<BTreeMap<(u64, u64), usize>> = Mutex::new(BTreeMap::new());

pub(crate) fn is_being_written(address: u64, size: u64) -> bool {
    enabled() && KERNEL_WRITES.lock().unwrap_or_else(|e| e.into_inner())
        .range((address.saturating_add(1), 0)..)
        .any(|(&(_, start), _)| start < address.saturating_add(size))
}

pub(crate) fn may_be_written(address: u64, size: u64) -> bool {
    enabled() && KERNEL_WRITES.try_lock().map_or(true, |active|
        active.range((address.saturating_add(1), 0)..)
            .any(|(&(_, start), _)| start < address.saturating_add(size)))
}

fn scoped_kernel_write(address: usize, size: usize, begin: bool) {
    let key = (address.saturating_add(size) as u64, address as u64);
    let mut active = KERNEL_WRITES.lock().unwrap_or_else(|e| e.into_inner());
    if begin {
        *active.entry(key).or_default() += 1;
        ACTIVE_KERNEL_WRITES.fetch_add(1, AcqRel);
    } else if let Some(count) = active.get_mut(&key) {
        *count -= 1;
        ACTIVE_KERNEL_WRITES.fetch_sub(1, AcqRel);
        if *count == 0 {
            active.remove(&key);
        }
    }
    open_range(address, size, false);
}

pub(crate) fn event(event: MemoryEvent) {
    if !enabled() {
        return;
    }
    match event {
        MemoryEvent::Allocated { address, size, .. } => register_private(address, size),
        MemoryEvent::ViewMapped {
            address,
            size,
            section,
            offset,
        } => {
            let mut registry = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
            // MapViewOfFile3 maps XMem ranges in 64 KiB tiles.
            if !(address as u64).is_multiple_of(CHUNK) || !offset.is_multiple_of(CHUNK) {
                registry.unaligned_sections.insert(section);
                for (_, group) in registry.physical.range((section, 0)..=(section, u64::MAX)) {
                    group.complete.store(false, Release);
                    group.changed(u16::MAX);
                }
                return;
            }
            for i in (0..size as u64).step_by(CHUNK as usize) {
                let base = address as u64 + i;
                let key = (section, offset + i);
                if let Some(old) = registry.views.insert(base, key)
                    && old != key
                {
                    Registry::detach(base);
                    if let Some(aliases) = registry.aliases.get_mut(&old) {
                        aliases.remove(&base);
                    }
                }
                registry.aliases.entry(key).or_default().insert(base);
                if let Some(&group) = registry.physical.get(&key) {
                    Registry::attach(base, group, u16::MAX);
                    group.changed(u16::MAX);
                }
            }
        }
        MemoryEvent::ViewUnmapping { address, size } => {
            let mut registry = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
            for i in (0..size as u64).step_by(CHUNK as usize) {
                let base = address as u64 + i;
                Registry::detach(base);
                if let Some(key) = registry.views.remove(&base)
                    && let Some(aliases) = registry.aliases.get_mut(&key)
                {
                    aliases.remove(&base);
                    if aliases.is_empty() {
                        registry.aliases.remove(&key);
                    }
                }
            }
        }
        MemoryEvent::SectionClosed { handle } => {
            let mut registry = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
            registry.views.retain(|&base, physical| {
                if physical.0 == handle {
                    Registry::detach(base);
                    false
                } else {
                    true
                }
            });
            registry
                .aliases
                .retain(|&(section, _), _| section != handle);
            registry
                .physical
                .retain(|&(section, _), _| section != handle);
            registry.unaligned_sections.remove(&handle);
        }
        MemoryEvent::HostWriteBegin { address, size }
        | MemoryEvent::HostWriteComplete { address, size } => open_range(address, size, false),
        MemoryEvent::HostWriteScoped {
            address,
            size,
            begin,
        } => scoped_kernel_write(address, size, begin),
        MemoryEvent::Protected { address, size, .. } => open_range_inner(address, size, false, true),
        _ => {}
    }
}

pub(crate) fn freeing(address: usize, size: usize) {
    if !enabled() || size == 0 {
        return;
    }
    let mut registry = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
    let end = address.saturating_add(size) as u64;
    let begin = address as u64 / CHUNK * CHUNK;
    // Even a partial free invalidates the copy lease for the affected chunk.
    let gone = registry
        .private
        .range(begin..end)
        .map(|(&base, _)| base)
        .collect::<Vec<_>>();
    for base in gone {
        Registry::detach(base);
        registry.private.remove(&base);
    }
    let start = address as u64 / PAGE * PAGE;
    let end = end.next_multiple_of(PAGE);
    let first = registry
        .ordinary
        .range(..=start)
        .next_back()
        .map_or(start, |(&at, _)| at);
    let ranges = registry
        .ordinary
        .range(first..end)
        .filter_map(|(&at, &stop)| (stop > start).then_some((at, stop)))
        .collect::<Vec<_>>();
    for (at, stop) in ranges {
        registry.ordinary.remove(&at);
        if at < start {
            registry.ordinary.insert(at, start);
        }
        if stop > end {
            registry.ordinary.insert(end, stop);
        }
    }
}


#[cfg(test)]
mod fast_upload_tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_GUARD, PAGE_NOACCESS, VirtualAlloc,
        VirtualFree,
    };

    struct Region(*mut core::ffi::c_void);
    impl Drop for Region {
        fn drop(&mut self) {
            unsafe { VirtualFree(self.0, 0, MEM_RELEASE) };
        }
    }

    fn rng(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    fn alias(base: u64, group: &'static Group) -> Alias {
        Alias {
            base,
            group: AtomicPtr::new(ptr::from_ref(group).cast_mut()),
            busy: AtomicBool::new(false),
            armed: AtomicU16::new(0),
            readonly: AtomicU16::new(0),
            managed: AtomicU16::new(u16::MAX),
            restored: AtomicU16::new(0),
            unarmable: AtomicU16::new(0),
            known_rw: AtomicU16::new(0),
        }
    }

    fn state(alias: &Alias, failed: u16) -> (u16, u16, u16) {
        (failed, alias.armed.load(Relaxed), alias.readonly.load(Relaxed))
    }

    /// Random guest edits between uploads (title writes, VirtualProtect to
    /// READONLY / NOACCESS / GUARD / EXECUTE_READWRITE, each reported as the
    /// MemoryEvent::Protected open): the cached arm (OLDWOLF_FAST_UPLOAD=1)
    /// must decide every page exactly like the VirtualQuery path, so the
    /// tracked set, and so the uploaded copy bytes, stay identical.
    #[test]
    fn fast_upload_arm_matches_virtual_query_path() {
        const CHUNKS: usize = 64;
        let size = CHUNKS * CHUNK as usize;
        let region = Region(unsafe { VirtualAlloc(ptr::null(), size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) });
        assert!(!region.0.is_null());
        let base = region.0.addr() as u64;
        let group: &'static Group = Box::leak(Box::new(Group::new()));
        let old: Vec<Alias> = (0..CHUNKS).map(|c| alias(base + c as u64 * CHUNK, group)).collect();
        let new: Vec<Alias> = (0..CHUNKS).map(|c| alias(base + c as u64 * CHUNK, group)).collect();
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut compared = 0;
        for round in 0..24 {
            // Guest edits on a few random pages, reported to both aliases.
            for _ in 0..40 {
                let chunk = rng(&mut seed) as usize % CHUNKS;
                let page = rng(&mut seed) % PAGES as u64;
                let at = base + chunk as u64 * CHUNK + page * PAGE;
                let protection = match rng(&mut seed) % 6 {
                    0 => PAGE_READONLY,
                    1 => PAGE_NOACCESS,
                    2 => PAGE_READWRITE | PAGE_GUARD,
                    3 => PAGE_EXECUTE_READWRITE,
                    _ => PAGE_READWRITE,
                };
                protect(at, PAGE, protection);
                let bit = 1u16 << page;
                old[chunk].open(bit, false, true);
                new[chunk].open(bit, false, true);
            }
            for chunk in 0..CHUNKS {
                let wanted = rng(&mut seed) as u16 | if round % 3 == 0 { u16::MAX } else { 0 };
                let failed = old[chunk].arm_with(group, wanted, false);
                let expect = state(&old[chunk], failed);
                // Put the title's protection back, as the first write would.
                old[chunk].open(expect.1, false, false);
                let failed = new[chunk].arm_with(group, wanted, true);
                let got = state(&new[chunk], failed);
                new[chunk].open(got.1, false, false);
                assert_eq!(got, expect, "round {round} chunk {chunk} wanted {wanted:#06x}");
                compared += 1;
            }
        }
        // Leave every page writable so the region can be released.
        protect(base, size as u64, PAGE_READWRITE);
        println!("fast_upload: {compared} arm decisions identical");
    }

    /// Offline: arm calls shaped like fps36 world uploads (91.6 MB/frame in
    /// 1..16 page runs) over a 128 MB uniform region the write watch cannot
    /// arm (EXECUTE_READWRITE), where every old arm pays a full VirtualQuery
    /// walk. Frame 1 fills the cache; frames 2..4 are the steady state.
    #[test]
    #[ignore = "benchmark"]
    fn bench_fast_upload_arm() {
        const SIZE: usize = 128 << 20;
        let region = Region(unsafe { VirtualAlloc(ptr::null(), SIZE, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) });
        assert!(!region.0.is_null());
        let base = region.0.addr() as u64;
        let group: &'static Group = Box::leak(Box::new(Group::new()));
        let chunks = SIZE / CHUNK as usize;
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut runs = Vec::new();
        let mut total = 0;
        while total < 91_600_000 {
            let pages = rng(&mut seed) % 16 + 1;
            let chunk = rng(&mut seed) as usize % chunks;
            let first = rng(&mut seed) % (PAGES as u64 - pages + 1);
            runs.push((chunk, bits(first..first + pages)));
            total += pages * PAGE;
        }
        for (name, cached) in [("old", false), ("new", true)] {
            let aliases: Vec<Alias> = (0..chunks).map(|c| alias(base + c as u64 * CHUNK, group)).collect();
            for frame in 1..=4 {
                let started = std::time::Instant::now();
                for &(chunk, mask) in &runs {
                    std::hint::black_box(aliases[chunk].arm_with(group, mask, cached));
                }
                let ms = started.elapsed().as_secs_f64() * 1000.0;
                println!("bench fast_upload_arm {name} frame {frame}: {ms:.2} ms for {} runs, {total} bytes", runs.len());
            }
        }
    }
}
