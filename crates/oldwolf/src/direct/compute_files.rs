//! `oldwolf precompile --compute-files <list>`: builds before the start what the game would build at the first dispatch.
//! Takes the program files the game takes (`OLDWOLF_SPIRV_V4`) and the paths in `<list>` ("-": none), compute only. A program
//! that the caches of `OLDWOLF_PSO_EXTRA` hold is left out; the rest goes into `oldwolf-native.vkpso` of the shader folder.

use std::{
    path::{Path, PathBuf},
    sync::{
        Mutex, MutexGuard,
        atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
    },
};

use anyhow::{Context, Result};
use ash::vk;

use super::bindless::{self, Prepared};

/// Programs over this many words take the driver long, and up to 5 GB each when
/// its own cache is empty (measured 12-30: six at once, 31.9 GB): as many at a
/// time as the free memory of the PC allows, one at least.
const GIANT: usize = 60_000;

fn giants_at_once(free: Option<u64>, workers: usize) -> usize {
    let room = free.unwrap_or(0).saturating_sub(3 << 30) / (5 << 30);
    (room as usize).min(workers).max(1)
}

/// Hands out jobs that are sorted from the largest down. The first `giants` go to
/// `turns` workers at most; the others build small ones meanwhile and do not wait.
struct Jobs {
    giants: usize,
    all: usize,
    next: [AtomicUsize; 2],
    turns: Vec<Mutex<()>>,
}

impl Jobs {
    fn new(giants: usize, all: usize, turns: usize) -> Self {
        Self { giants, all, next: [AtomicUsize::new(0), AtomicUsize::new(giants)], turns: (0..turns).map(|_| Mutex::new(())).collect() }
    }

    /// The next job, and for a giant the turn that is to be held while it is built.
    fn take(&self) -> Option<(usize, Option<MutexGuard<'_, ()>>)> {
        let giant = |turn| {
            let at = self.next[0].fetch_add(1, Relaxed);
            (at < self.giants).then_some((at, Some(turn)))
        };
        if self.next[0].load(Relaxed) < self.giants
            && let Some(turn) = self.turns.iter().find_map(|turn| turn.try_lock().ok())
            && let Some(job) = giant(turn)
        {
            return Some(job);
        }
        // No small one left: a worker more for the giants would only wait, those
        // that hold the turns take them all.
        let at = self.next[1].fetch_add(1, Relaxed);
        (at < self.all).then_some((at, None))
    }
}

pub(crate) fn run(list: &Path) -> Result<()> {
    let start = std::time::Instant::now();
    let number = |key: &str, default: usize| std::env::var(key).ok().and_then(|n| n.parse().ok()).filter(|&n| n > 0).unwrap_or(default);
    let (workers, most) = (number("OLDWOLF_PRECOMPILE_JOBS", std::thread::available_parallelism().map_or(4, |n| n.get())), number("OLDWOLF_COMPUTE_FILES_MAX_WORDS", 700_000));
    let clean = crate::programs::enabled();
    let mut files: Vec<PathBuf> = if clean { Vec::new() } else { bindless::buffer_program_files() };
    if list != Path::new("-") {
        let text = std::fs::read_to_string(list).with_context(|| format!("read {}", list.display()))?;
        files.extend(text.lines().map(str::trim).filter(|line| !line.is_empty()).map(PathBuf::from));
    }
    files.sort_unstable();
    files.dedup();
    let (mut unreadable, mut large) = (0, 0);
    let mut jobs: Vec<Prepared> = Vec::new();
    for path in &files {
        match Prepared::load_cached_file(path) {
            Some(Ok(program)) if program.stage != 2 => {}
            Some(Ok(program)) if program.word_count() > most => large += 1,
            Some(Ok(program)) => jobs.push(program),
            _ => unreadable += 1,
        }
    }
    jobs.sort_unstable_by_key(|p| std::cmp::Reverse(p.word_count()));
    jobs.truncate(crate::warm::limit());
    let folder = super::pipeline::shader_directory()?.join("native");
    let lock = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(folder.join("graphics-precompile.lock"))?;
    lock.try_lock().context("a precompile is already active for this directory")?;
    let gpu = crate::gpu::Gpu::open()?;

    let (set_layout, layout, _, _, _) = bindless::create_layout(&gpu, bindless::CANONICAL_VIEWS)?;
    let cache = crate::pipeline_cache::PipelineCache::open(&gpu, &folder.join("oldwolf-native.vkpso"))?;
    let known = unsafe { gpu.device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)? };
    if !clean { crate::pipeline_cache::merge_extra(&gpu, known); }
    println!("oldwolf compute files | files={} compute={} too_large={large} unreadable={unreadable} restored={}", files.len(), jobs.len(), cache.restored_bytes);

    let flags = bindless::compute_pipeline_flags();
    let (elsewhere, cached, built, failed) =
        (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
    let giants = jobs.partition_point(|p| p.word_count() >= GIANT);
    let at_once = giants_at_once(crate::pipeline_cache::free_memory_bytes(), workers);
    println!("oldwolf compute files | workers={workers} giants={giants} at_once={at_once}");
    let queue = Jobs::new(giants, jobs.len(), at_once);
    let (saving, stop) = (Mutex::new(std::time::Instant::now()), AtomicBool::new(false));
    // The caches are only asked here, so an answer needs no compile.
    let make = |handle, words: Vec<u32>, more| {
        let (pipeline, hit) = bindless::create_compute_vk(&gpu, layout, handle, words, flags | more)?;
        unsafe { gpu.device.destroy_pipeline(pipeline, None) };
        Ok::<_, (vk::Result, String)>(hit)
    };
    let one = |job: &Prepared| -> Result<&AtomicUsize, String> {
        let words = job.load_words()?;
        let ask = vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
        if !clean && gpu.pipeline_cache_control && make(known, words.clone(), ask).is_ok_and(|hit| hit) {
            return Ok(&elsewhere);
        }
        if gpu.pipeline_cache_control && make(cache.handle, words.clone(), ask).is_ok_and(|hit| hit) {
            return Ok(&cached);
        }
        make(cache.handle, words, vk::PipelineCreateFlags::empty()).map_err(|(_, error)| error)?;
        Ok(&built)
    };
    let progress = crate::warm::Progress::default();
    progress.track("compute", jobs.len(), || std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| while !stop.load(Relaxed) {
                let Some((at, turn)) = queue.take() else { break };
                let result = one(&jobs[at]);
                drop(turn);
                progress.finish(result.as_ref().ok().map(|count| !std::ptr::eq(*count, &built)));
                match result {
                    Ok(count) => _ = count.fetch_add(1, Relaxed),
                    Err(error) => {
                        failed.fetch_add(1, Relaxed);
                        eprintln!("oldwolf compute files | failed {} {error}", jobs[at].cached_path().unwrap_or(Path::new("?")).display());
                    }
                }
                // A stopped run goes on from here.
                if let Ok(mut last) = saving.try_lock()
                    && last.elapsed().as_secs() >= 30
                {
                    if let Err(error) = cache.checkpoint() {
                        if crate::warm::is_disk_full_anyhow(&error) {
                            let _ = crate::warm::disk_full_stop();
                        } else {
                            eprintln!("oldwolf compute files | not saved: {error:#}");
                        }
                        stop.store(true, Relaxed);
                    }
                    println!("oldwolf compute files | done={}/{} built={} s={}",
                        [&elsewhere, &cached, &built, &failed].iter().map(|n| n.load(Relaxed)).sum::<usize>(), jobs.len(), built.load(Relaxed), start.elapsed().as_secs());
                    *last = std::time::Instant::now();
                }
            });
        }
    }));
    if crate::warm::disk_full_hit() {
        return Err(crate::warm::disk_full_stop());
    }
    let (bytes, _) = cache.checkpoint().map_err(crate::warm::map_disk_full_err)?;
    unsafe {
        gpu.device.destroy_pipeline_cache(known, None);
        gpu.buffer_views.forget(&gpu.device, layout);
        gpu.device.destroy_pipeline_layout(layout, None);
        gpu.device.destroy_descriptor_set_layout(set_layout, None);
    }
    println!("oldwolf compute files done | compute={} built={built:?} cached={cached:?} elsewhere={elsewhere:?} failed={failed:?} bytes={bytes} s={}",
        jobs.len(), start.elapsed().as_secs());
    anyhow::ensure!(!stop.load(Relaxed), "the cache could not be saved");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_memory_decides_how_many_giants_at_once() {
        assert_eq!(giants_at_once(None, 6), 1);
        assert_eq!(giants_at_once(Some(4 << 30), 6), 1);
        // A PC of 16 GB, and one of 32 GB.
        assert_eq!(giants_at_once(Some(10 << 30), 6), 1);
        assert_eq!(giants_at_once(Some(26 << 30), 6), 4);
        assert_eq!(giants_at_once(Some(60 << 30), 6), 6);
    }

    #[test]
    fn small_programs_go_on_beside_the_giants_and_each_is_taken_once() {
        let jobs = Jobs::new(3, 6, 2);
        let (first, a) = jobs.take().unwrap();
        let (second, b) = jobs.take().unwrap();
        assert!((first, second) == (0, 1) && a.is_some() && b.is_some());
        // Both turns are held: small ones, no waiting.
        assert!(matches!(jobs.take(), Some((3, None))));
        drop(a);
        assert!(matches!(jobs.take(), Some((2, Some(_)))));
        assert!(matches!(jobs.take(), Some((4, None))));
        assert!(matches!(jobs.take(), Some((5, None))));
        assert!(jobs.take().is_none());
        drop(b);
        // A worker that finds no small one leaves; the one with the turn comes back for the last giant.
        let jobs = Jobs::new(3, 3, 2);
        let turn = jobs.take().unwrap().1;
        let other = jobs.take().unwrap().1;
        assert!(jobs.take().is_none());
        drop((turn, other));
        assert!(matches!(jobs.take(), Some((2, Some(_)))));
        // Every job once, with many workers.
        let jobs = Jobs::new(40, 500, 3);
        let seen: Vec<AtomicUsize> = (0..500).map(|_| AtomicUsize::new(0)).collect();
        std::thread::scope(|s| {
            for _ in 0..6 {
                s.spawn(|| while let Some((at, _turn)) = jobs.take() {
                    seen[at].fetch_add(1, Relaxed);
                });
            }
        });
        assert!(seen.iter().all(|n| n.load(Relaxed) == 1));
    }
}
