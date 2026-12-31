//! Memory of list slot 148 (`allocate_upload`): the title writes it on the
//! CPU and its shaders read it at the same address. Blocks of 64 KiB out of
//! 4 MiB arenas in [4 GiB, 2^37), below the console's 40 address bits.
//! Arenas live as long as the process, so each stays one host import.

use std::sync::{Mutex, atomic::{AtomicU64, Ordering::Relaxed}};

static LIST_BYTES: AtomicU64 = AtomicU64::new(0);

pub(super) fn stats() -> (u64, usize, usize) {
    let arenas = ARENAS.lock().unwrap_or_else(|e| e.into_inner());
    (
        LIST_BYTES.load(Relaxed),
        arenas.iter().map(|arena| arena.taken.iter().filter(|&&used| used).count() * BLOCK).sum(),
        arenas.iter().map(|arena| arena.taken.len() * BLOCK).sum(),
    )
}

const BLOCK: usize = 64 << 10;
const ARENA: usize = 4 << 20;
const KEEP_FREE_ARENAS: usize = 4;

pub(super) fn list_lifetime() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_LIST_UPLOAD_LIFETIME").is_none_or(|v| v != "0"))
}

fn trim_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("OLDWOLF_RAM_UPLOAD_TRIM").is_none_or(|v| v != "0")
    })
}

struct Arena {
    at: usize,
    taken: Vec<bool>,
}

static ARENAS: Mutex<Vec<Arena>> = Mutex::new(Vec::new());

/// Blocks of one request, zeroed, given back when dropped.
pub(super) struct Upload {
    at: usize,
    blocks: usize,
    counted_list: bool,
}

/// The first run of `n` free blocks.
fn gap(taken: &[bool], n: usize) -> Option<usize> {
    let mut free = 0;
    for (i, &t) in taken.iter().enumerate() {
        free = if t { 0 } else { free + 1 };
        if free == n {
            return Some(i + 1 - n);
        }
    }
    None
}

fn reserve(len: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{
        MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_EXTENDED_PARAMETER, MEM_RESERVE,
        MemExtendedParameterAddressRequirements, PAGE_READWRITE, VirtualAlloc2,
    };
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: (1usize << 32) as *mut _,
        HighestEndingAddress: ((1usize << 37) - 1) as *mut _,
        Alignment: 0,
    };
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // SAFETY: a fresh allocation; the parameter points at `requirements`,
    // which outlives the call.
    let at = unsafe {
        VirtualAlloc2(
            std::ptr::null_mut(),
            std::ptr::null(),
            len,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
            &mut parameter,
            1,
        )
    } as usize;
    if at != 0 {
        crate::copy_backing::write_watch::register_private(at, len);
    }
    (at != 0).then_some(at)
}

impl Upload {
    pub(super) fn new(len: usize) -> Option<Self> {
        let n = len.max(1).div_ceil(BLOCK);
        let mut arenas = ARENAS.lock().unwrap_or_else(|e| e.into_inner());
        let found = arenas.iter().enumerate().find_map(|(a, arena)| Some((a, gap(&arena.taken, n)?)));
        let (a, first) = match found {
            Some(place) => place,
            None => {
                let blocks = n.max(ARENA / BLOCK);
                let at = reserve(blocks * BLOCK)?;
                arenas.push(Arena { at, taken: vec![false; blocks] });
                (arenas.len() - 1, 0)
            }
        };
        let arena = &mut arenas[a];
        arena.taken[first..first + n].fill(true);
        let at = arena.at + first * BLOCK;
        // SAFETY: the blocks are this request's alone now.
        unsafe { std::ptr::write_bytes(at as *mut u8, 0, len) };
        let counted_list = crate::gpu::memory_log_on() && list_lifetime();
        if counted_list {
            LIST_BYTES.fetch_add((n * BLOCK) as u64, Relaxed);
        }
        Some(Self { at, blocks: n, counted_list })
    }

    pub(super) fn start(&self) -> usize {
        self.at
    }
}

impl Drop for Upload {
    fn drop(&mut self) {
        if self.counted_list {
            LIST_BYTES.fetch_sub((self.blocks * BLOCK) as u64, Relaxed);
        }
        let mut arenas = ARENAS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(arena) = arenas
            .iter_mut()
            .find(|a| (a.at..a.at + a.taken.len() * BLOCK).contains(&self.at))
        {
            let first = (self.at - arena.at) / BLOCK;
            arena.taken[first..first + self.blocks].fill(false);
        }
    }
}

/// Releases completely idle upload arenas beyond [`KEEP_FREE_ARENAS`].
/// Must ONLY be called after a completed GPU fence (e.g. `NativeQueue::on_present`)
/// and only frees an arena when `guest::try_release_host_range` confirms no live
/// Vulkan host import references it.
pub(super) fn trim_idle_arenas() {
    if !trim_enabled() {
        return;
    }
    let _ = trim_idle_arenas_keep(KEEP_FREE_ARENAS);
}

/// Releases every completely idle upload arena (including the ones normally kept
/// warm) when memory is exhausted. Returns the bytes returned to Windows.
pub(super) fn trim_all_idle_arenas() -> u64 {
    trim_idle_arenas_keep(0)
}

fn trim_idle_arenas_keep(keep: usize) -> u64 {
    let mut to_free = Vec::new();
    {
        let mut arenas = ARENAS.lock().unwrap_or_else(|e| e.into_inner());
        let mut free_kept = 0usize;
        let mut idx = 0;
        while idx < arenas.len() {
            if arenas[idx].taken.iter().all(|&t| !t) {
                if free_kept < keep {
                    free_kept += 1;
                    idx += 1;
                } else {
                    let len = arenas[idx].taken.len() * BLOCK;
                    let at = arenas[idx].at;
                    if crate::guest::try_release_host_range(at, len) {
                        arenas.swap_remove(idx);
                        to_free.push((at, len));
                    } else {
                        idx += 1;
                    }
                }
            } else {
                idx += 1;
            }
        }
    }
    let mut freed = 0u64;
    for (at, len) in to_free {
        freed = freed.saturating_add(len as u64);
        crate::copy_backing::write_watch::freeing(at, len);
        // SAFETY: arena has zero live blocks, GPU fence completed, and no active Vulkan host import.
        unsafe {
            windows_sys::Win32::System::Memory::VirtualFree(
                at as *mut _,
                0,
                windows_sys::Win32::System::Memory::MEM_RELEASE,
            );
        }
    }
    freed
}
