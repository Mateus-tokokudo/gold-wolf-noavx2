#[cfg(feature = "legacy-graphics")]
pub use victory_gpu::frames_begun;
#[cfg(feature = "legacy-graphics")]
pub(crate) use victory_gpu::{audio_enabled, max_frame_dt_ms};

#[cfg(all(windows, feature = "legacy-graphics", test))]
pub(crate) use victory_gpu::title_memory_reading;
#[cfg(all(windows, feature = "legacy-graphics"))]
pub(crate) use victory_gpu::{
    denormals_on, dstorage_file_reads_on, kernel_will_write, kernel_writing, priority_boost_on,
    ram_census, title_memory_freed,
    title_memory_remapped, title_memory_remapping, title_memory_section,
    title_memory_section_gone, title_memory_splitting, title_memory_unmapping, title_memory_view,
    title_memory_written,
};
// The legacy watch only needs the range: what was known of holes there is
// asked again, committed or not. The Old Wolf backend also records whether
// the allocation committed and the protection asked for, so the shared
// call site passes both and this adapter drops them.
#[cfg(all(windows, feature = "legacy-graphics"))]
pub(crate) fn title_memory_allocated(address: usize, size: usize, _committed: bool, _flags: u32) {
    victory_gpu::title_memory_allocated(address, size);
}
#[cfg(all(windows, feature = "legacy-graphics"))]
pub(crate) fn title_memory_reserved(_: usize, _: usize) {}
#[cfg(all(windows, feature = "legacy-graphics"))]
pub(crate) fn title_memory_placed(_: usize, _: usize) {}
#[cfg(all(windows, feature = "legacy-graphics"))]
pub(crate) use victory_gpu::{
    pipeline::{holding_input, request_skip_prep},
    queue::{pages_aside_settled, pages_aside_settled_over},
};

#[cfg(all(windows, not(feature = "legacy-graphics")))]
pub use crate::oldwolf_graphics::frames_begun;
#[cfg(all(windows, not(feature = "legacy-graphics")))]
pub(crate) use crate::oldwolf_graphics::memory::*;

#[cfg(all(not(windows), not(feature = "legacy-graphics")))]
pub fn frames_begun() -> u64 {
    0
}


#[cfg(not(feature = "legacy-graphics"))]
pub(crate) fn audio_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("VICTORY_AUDIO").map_or(true, |v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "off" | "no"
            )
        })
    })
}

#[cfg(all(windows, not(feature = "legacy-graphics")))]
pub(crate) fn denormals_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DENORMALS").is_none_or(|v| v != "0"))
}

#[cfg(all(windows, not(feature = "legacy-graphics")))]
pub(crate) fn priority_boost_on() -> bool {
    false
}

#[cfg(all(windows, not(feature = "legacy-graphics")))]
pub(crate) fn dstorage_file_reads_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_DSTORAGE_FILE_READS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .is_some_and(|n| (1..=64).contains(&n))
    })
}

#[cfg(all(windows, not(feature = "legacy-graphics")))]
pub(crate) fn holding_input() -> bool {
    false
}

#[cfg(all(windows, not(feature = "legacy-graphics")))]
pub(crate) fn request_skip_prep() -> bool {
    false
}

#[cfg(all(windows, not(feature = "legacy-graphics")))]
pub(crate) mod ram_census {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    static COMMITTED: AtomicU64 = AtomicU64::new(0);
    static FREED: AtomicU64 = AtomicU64::new(0);

    pub(crate) fn bytes() -> (u64, u64) {
        (COMMITTED.load(Relaxed) << 16, FREED.load(Relaxed) << 16)
    }

    pub(crate) fn note_xmem_commit(pages: u64) {
        COMMITTED.fetch_add(pages, Relaxed);
    }

    pub(crate) fn note_xmem_section_closed(committed: u64, freed: u64) {
        let _ = COMMITTED.fetch_update(Relaxed, Relaxed, |value| Some(value.saturating_sub(committed)));
        let _ = FREED.fetch_update(Relaxed, Relaxed, |value| Some(value.saturating_sub(freed)));
    }

    pub(crate) fn note_xmem_freed_committed(pages: u64) {
        FREED.fetch_add(pages, Relaxed);
    }
    pub(crate) fn note_xmem_reset_done(_: u64) {}
    pub(crate) fn note_xmem_reset_skip_alias(_: u64) {}
    pub(crate) fn note_xmem_reset_skip_nowin(_: u64) {}
}
