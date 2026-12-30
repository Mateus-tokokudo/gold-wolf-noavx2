//! A status line in the title window's caption, once a second: shader
//! compile progress, frames, native draws and the draws and pipelines still
//! left out. A thread of its own sets it (the caption's message may wait on
//! the window's thread).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub(crate) static FRAMES: AtomicU64 = AtomicU64::new(0);
/// Time the card worked on the main queue since the start, for the HUD.
pub(crate) static GPU_BUSY_NS: AtomicU64 = AtomicU64::new(0);
/// Time it waited for work between two frames' pieces.
pub(crate) static GPU_IDLE_NS: AtomicU64 = AtomicU64::new(0);
pub(crate) static NATIVE_DRAWS: AtomicU64 = AtomicU64::new(0);
pub(crate) static FALLBACK_DRAWS: AtomicU64 = AtomicU64::new(0);
pub(crate) static LAST_FRAME_US: AtomicU64 = AtomicU64::new(0);
pub(crate) static SKIPPED_DRAWS: AtomicU64 = AtomicU64::new(0);
pub(crate) static SKIPPED_DISPATCHES: AtomicU64 = AtomicU64::new(0);
pub(crate) static SKIPPED_INDIRECT: AtomicU64 = AtomicU64::new(0);
pub(crate) static SKIPPED_BACKING: AtomicU64 = AtomicU64::new(0);
pub(crate) static SKIPPED_MESH: AtomicU64 = AtomicU64::new(0);
pub(crate) static PIPELINES: AtomicU64 = AtomicU64::new(0);
pub(crate) static PIPELINE_MISSES: AtomicU64 = AtomicU64::new(0);
/// Compute shaders handed to the compile pool / finished there.
pub(crate) static SHADERS_QUEUED: AtomicU64 = AtomicU64::new(0);
pub(crate) static SHADERS_BUILT: AtomicU64 = AtomicU64::new(0);
pub(crate) static GFX_BUILT: AtomicU64 = AtomicU64::new(0);
pub(crate) static GFX_WAITING_DRAWS: AtomicU64 = AtomicU64::new(0);

/// Shaders being translated and pipelines being built at this moment, and how
/// many of them are done since the start.
static MAKING: AtomicU64 = AtomicU64::new(0);
static MADE: AtomicU64 = AtomicU64::new(0);

/// One of them, while it lives.
pub(crate) struct Making(());

impl Making {
    pub(crate) fn begin() -> Self {
        MAKING.fetch_add(1, Relaxed);
        Self(())
    }

    /// `None`: the driver only looks whether it has the pipeline.
    pub(crate) fn pipeline(flags: ash::vk::PipelineCreateFlags) -> Option<Self> {
        (!flags.contains(ash::vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED)).then(Self::begin)
    }
}

impl Drop for Making {
    fn drop(&mut self) {
        MADE.fetch_add(1, Relaxed);
        MAKING.fetch_sub(1, Relaxed);
    }
}

/// How many are in work, and how many are done.
pub(crate) fn making() -> [u64; 2] {
    [MAKING.load(Relaxed), MADE.load(Relaxed)]
}

static PIPELINE_REASONS: std::sync::Mutex<std::collections::BTreeMap<(&'static str, String), u64>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

pub(crate) fn pipeline_miss(entry: &'static str, reason: &str) {
    count(&PIPELINE_MISSES);
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("OLDWOLF_PIPELINE_MISS_TOTALS").is_none_or(|v| v != "0")) {
        return;
    }
    let normalized = reason
        .split_once("no original container matching stage ")
        .map_or(reason, |(location, _)| if location.starts_with("graphics ") {
            "graphics archive: no matching stage identity and code"
        } else {
            "archive: no matching stage identity and code"
        });
    let normalized = normalized.split_once(" (node ").map_or(normalized, |(reason, _)| reason);
    *PIPELINE_REASONS.lock().unwrap_or_else(|e| e.into_inner())
        .entry((entry, normalized.to_owned())).or_default() += 1;
}

pub(crate) fn report_pipeline_misses() {
    let reasons = PIPELINE_REASONS.lock().unwrap_or_else(|e| e.into_inner());
    for ((entry, reason), total) in &*reasons {
        eprintln!("oldwolf pipeline miss total | entry={entry} total={total} reason={reason}");
    }
}

pub(crate) fn count(c: &AtomicU64) {
    c.fetch_add(1, Relaxed);
}

static SKIP_REASONS: std::sync::Mutex<std::collections::BTreeMap<&'static str, u64>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

pub(crate) fn skip(category: &AtomicU64, reason: &'static str) -> u64 {
    let total = category.fetch_add(1, Relaxed) + 1;
    let mut counts = SKIP_REASONS.lock().unwrap_or_else(|e| e.into_inner());
    *counts.entry(reason).or_default() += 1;
    total
}

pub(crate) fn report_skips() {
    let counts = SKIP_REASONS.lock().unwrap_or_else(|e| e.into_inner());
    if !counts.is_empty() {
        eprintln!("oldwolf skipped work | total={} reasons={counts:?}", counts.values().sum::<u64>());
    }
}

/// Starts the caption thread for window `hwnd` (once).
pub(crate) fn watch(hwnd: usize) {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("oldwolf-status".into()).spawn(move || {
            let mut last = [0u64; 5];
            let measure = std::env::var_os("OLDWOLF_PRECOMPILE_TIMINGS").is_some_and(|v| v == "1");
            let mut compile_start = None;
            let mut compile_window = std::time::Duration::ZERO;
            loop {
                std::thread::sleep(std::time::Duration::from_secs(1));
                crate::direct::mesh::refresh();
                let now = [FRAMES.load(Relaxed), NATIVE_DRAWS.load(Relaxed), SKIPPED_DRAWS.load(Relaxed), SKIPPED_DISPATCHES.load(Relaxed), SKIPPED_INDIRECT.load(Relaxed) + SKIPPED_MESH.load(Relaxed)];
                let d: Vec<u64> = now.iter().zip(&last).map(|(a, b)| a - b).collect();
                last = now;
                let (queued, built) = (SHADERS_QUEUED.load(Relaxed), SHADERS_BUILT.load(Relaxed));
                let compiling = if built < queued {
                    format!("COMPILING SHADERS {built}/{queued} ({}%) | ", built * 100 / queued)
                } else {
                    String::new()
                };
                let pending_gfx = GFX_WAITING_DRAWS.load(Relaxed);
                let waiting = if pending_gfx == 0 { String::new() } else { format!(" | waiting draws {pending_gfx}") };
                let frame_us = LAST_FRAME_US.load(Relaxed);
                let ms_per_frame = if frame_us > 0 {
                    frame_us as f64 / 1000.0
                } else if d[0] > 0 {
                    1000.0 / d[0] as f64
                } else {
                    0.0
                };
                let skipped_total = now[2] + now[3] + now[4] + SKIPPED_BACKING.load(Relaxed);
                let text = format!(
                    "{compiling}Gold Wolf | {} fps | {:.1} ms/frame | pipelines {} ready, {} not native | skipped {}{waiting}",
                    d[0],
                    ms_per_frame,
                    PIPELINES.load(Relaxed),
                    PIPELINE_MISSES.load(Relaxed),
                    skipped_total,
                );
                let wide: Vec<u16> = text.encode_utf16().chain([0]).collect();
                let shown = unsafe {
                    windows_sys::Win32::UI::WindowsAndMessaging::SetWindowTextW(hwnd as _, wide.as_ptr())
                } != 0;
                if measure && shown {
                    if built < queued && compile_start.is_none() {
                        compile_start = Some(std::time::Instant::now());
                        println!("oldwolf title shader counter | visible=true built={built} queued={queued}");
                    }
                    if built >= queued
                        && let Some(start) = compile_start.take()
                    {
                        let elapsed = start.elapsed();
                        compile_window += elapsed;
                        println!(
                            "oldwolf title shader counter | visible=false built={built} queued={queued} visible_s={:.3} total_visible_s={:.3}",
                            elapsed.as_secs_f64(),
                            compile_window.as_secs_f64(),
                        );
                    }
                }
            }
        });
    });
}
