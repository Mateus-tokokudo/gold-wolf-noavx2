//! `GROUP_DRAWS`: draws of one pass whose order nobody can see stand next to
//! those with the same program. The card keeps eight sets of draw state; with
//! another program at every small draw it waits for the oldest of them.

use std::{
    cell::RefCell,
    collections::HashMap,
    sync::atomic::{AtomicU64, Ordering},
};

use ash::vk;

/// What has to be equal between draws that may change places: with depth
/// written and compared one way, the nearest one stays, whichever came first.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Free {
    pub(super) compare: vk::CompareOp,
    /// What stays is more than the depth: at equal depth the order counts.
    pub(super) seen: bool,
    pub(super) masks: [u8; 8],
    pub(super) stencil: Option<[u32; 2]>,
}

#[derive(Default)]
struct GroupScratch {
    draws: Vec<(Option<Free>, usize, usize)>,
    keys: Vec<(u32, u32)>,
    to: Vec<usize>,
    pipes: Vec<(usize, u32)>,
    progs: Vec<(usize, u32)>,
    tmp_pass: Vec<*const super::native::NativeDraw>,
    tmp_indices: Vec<usize>,
}

thread_local! {
    static SCRATCH: RefCell<GroupScratch> = RefCell::new(GroupScratch::default());
}

/// The new order of `draws`, given as (what may change places, pipeline,
/// program). Empty: as it was.
fn order(draws: &[(Option<Free>, usize, usize)], out: &mut Vec<usize>) {
    out.clear();
    let mut start = 0;
    while start < draws.len() {
        let free = draws[start].0;
        let end = match free {
            None => start + 1,
            Some(_) => draws[start..].iter().position(|d| d.0 != free).map_or(draws.len(), |n| start + n),
        };
        let from = out.len();
        out.extend(start..end);
        if end - start > 2 {
            // Where each pipeline, and each program of it, came first.
            let (mut pipes, mut programs) = (HashMap::new(), HashMap::new());
            for (at, d) in draws.iter().enumerate().take(end).skip(start) {
                pipes.entry(d.1).or_insert(at);
                programs.entry(d.2).or_insert(at);
            }
            out[from..].sort_by_key(|&at| (pipes[&draws[at].1], programs[&draws[at].2], at));
        }
        start = end;
    }
    if out.iter().enumerate().all(|(n, &at)| n == at) {
        out.clear();
    }
}

/// Identical permutation to [`order`], using reusable scratch slices and linear
/// small-table lookup (zero HashMap/SipHash for <= 32 unique pipelines/programs).
fn order_fast(
    draws: &[(Option<Free>, usize, usize)],
    keys: &mut Vec<(u32, u32)>,
    pipes: &mut Vec<(usize, u32)>,
    progs: &mut Vec<(usize, u32)>,
    out: &mut Vec<usize>,
) {
    out.clear();
    keys.clear();
    keys.resize(draws.len(), (0, 0));
    let mut changed = false;
    let mut start = 0;
    while start < draws.len() {
        let free = draws[start].0;
        let end = match free {
            None => start + 1,
            Some(_) => draws[start..].iter().position(|d| d.0 != free).map_or(draws.len(), |n| start + n),
        };
        let from = out.len();
        out.extend(start..end);
        if end - start > 2 {
            pipes.clear();
            progs.clear();
            let mut overflow = false;
            let mut last_key = (0u32, 0u32);
            let mut sorted = true;
            for at in start..end {
                let (_, pipe_id, prog_id) = draws[at];
                let p_first = if let Some(&(_, first)) = pipes.iter().find(|&&(id, _)| id == pipe_id) {
                    first
                } else if pipes.len() < 32 {
                    let f = at as u32;
                    pipes.push((pipe_id, f));
                    f
                } else {
                    overflow = true;
                    break;
                };
                let g_first = if let Some(&(_, first)) = progs.iter().find(|&&(id, _)| id == prog_id) {
                    first
                } else if progs.len() < 32 {
                    let f = at as u32;
                    progs.push((prog_id, f));
                    f
                } else {
                    overflow = true;
                    break;
                };
                let k = (p_first, g_first);
                keys[at] = k;
                if at > start && k < last_key {
                    sorted = false;
                }
                last_key = k;
            }
            if overflow {
                let (mut pm, mut gm) = (HashMap::new(), HashMap::new());
                for at in start..end {
                    let (_, pipe_id, prog_id) = draws[at];
                    let p_first = *pm.entry(pipe_id).or_insert(at as u32);
                    let g_first = *gm.entry(prog_id).or_insert(at as u32);
                    keys[at] = (p_first, g_first);
                }
                out[from..].sort_unstable_by_key(|&at| (keys[at].0, keys[at].1, at));
                changed = true;
            } else if !sorted {
                out[from..].sort_unstable_by_key(|&at| (keys[at].0, keys[at].1, at));
                changed = true;
            }
        }
        start = end;
    }
    if !changed || out.iter().enumerate().all(|(n, &at)| n == at) {
        out.clear();
    }
}

fn changes(programs: impl Iterator<Item = usize>) -> u64 {
    let mut last = None;
    programs.filter(|&p| last.replace(p) != Some(p)).count() as u64
}

/// `mode` 1: only passes that leave nothing but depth. 2: also opaque color. 3:
/// also draws that test stencil bits nobody next to them writes.
pub(in crate::direct) fn group(mode: i64, frame: u64, pass: &mut Vec<&super::native::NativeDraw>, indices: &mut Vec<usize>) {
    if mode == 0 || pass.len() < 3 || pass.len() != indices.len() {
        return;
    }
    if crate::live::on(crate::live::Id::GroupDrawsFast) {
        SCRATCH.with(|cell| {
            let mut st = cell.borrow_mut();
            let GroupScratch { draws, keys, to, pipes, progs, tmp_pass, tmp_indices } = &mut *st;
            draws.clear();
            draws.extend(pass.iter().map(|draw| {
                let (pipe, program) = draw.program_ids();
                (draw.order_free(mode >= 3).filter(|free| mode >= 2 || !free.seen), pipe, program)
            }));
            let before = changes(draws.iter().map(|d| d.2));
            order_fast(draws, keys, pipes, progs, to);
            let after = if to.is_empty() {
                before
            } else {
                tmp_pass.clear();
                tmp_indices.clear();
                for &at in to.iter() {
                    tmp_pass.push(pass[at] as *const _);
                    tmp_indices.push(indices[at]);
                }
                for (dst, &src) in pass.iter_mut().zip(tmp_pass.iter()) {
                    // SAFETY: `src` came from `pass` in this same call and lives for `'a`.
                    *dst = unsafe { &*src };
                }
                indices.copy_from_slice(tmp_indices);
                changes(to.iter().map(|&at| draws[at].2))
            };
            note(frame, before, after);
        });
        return;
    }
    let draws: Vec<_> = pass
        .iter()
        .map(|draw| {
            let (pipe, program) = draw.program_ids();
            (draw.order_free(mode >= 3).filter(|free| mode >= 2 || !free.seen), pipe, program)
        })
        .collect();
    let before = changes(draws.iter().map(|d| d.2));
    let mut to = Vec::with_capacity(pass.len());
    order(&draws, &mut to);
    let after = if to.is_empty() {
        before
    } else {
        *pass = to.iter().map(|&at| pass[at]).collect();
        *indices = to.iter().map(|&at| indices[at]).collect();
        changes(to.iter().map(|&at| draws[at].2))
    };
    note(frame, before, after);
}

fn note(frame: u64, before: u64, after: u64) {
    static FRAME: AtomicU64 = AtomicU64::new(0);
    static BEFORE: AtomicU64 = AtomicU64::new(0);
    static AFTER: AtomicU64 = AtomicU64::new(0);
    if FRAME.swap(frame, Ordering::Relaxed) != frame {
        let (b, a) = (BEFORE.swap(0, Ordering::Relaxed), AFTER.swap(0, Ordering::Relaxed));
        if frame % 256 == 0 {
            eprintln!("oldwolf group draws | frame={frame} program changes of a frame before={b} after={a}");
        }
    }
    BEFORE.fetch_add(before, Ordering::Relaxed);
    AFTER.fetch_add(after, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn free(op: vk::CompareOp) -> Option<Free> {
        Some(Free { compare: op, seen: false, masks: [0; 8], stencil: None })
    }

    #[test]
    fn grouped_draws_keep_runs_and_order() {
        let (a, b) = (free(vk::CompareOp::LESS), free(vk::CompareOp::GREATER));
        let mut out = Vec::new();
        order(&[(a, 1, 1), (a, 2, 2), (a, 1, 1), (a, 1, 3), (a, 2, 2), (a, 1, 1)], &mut out);
        assert_eq!(out, [0, 2, 5, 3, 1, 4]);
        // Never across a draw that has to stay, nor across another rule.
        order(&[(a, 1, 1), (a, 2, 2), (None, 1, 1), (a, 1, 1), (b, 2, 2), (b, 1, 1)], &mut out);
        assert!(out.is_empty());
        order(&[(None, 9, 9), (b, 1, 1), (b, 2, 2), (b, 1, 1), (a, 2, 2)], &mut out);
        assert_eq!(out, [0, 1, 3, 2, 4]);
    }

    #[test]
    fn fast_group_matches_default_order_on_random_and_overflow_passes() {
        assert!(!crate::live::on(crate::live::Id::GroupDrawsFast));
        let a = free(vk::CompareOp::LESS);
        let b = free(vk::CompareOp::GREATER);
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next = |n: usize| -> usize {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed as usize) % n
        };
        let mut ref_out = Vec::new();
        let mut fast_out = Vec::new();
        let mut keys = Vec::new();
        let mut pipes = Vec::new();
        let mut progs = Vec::new();
        for case in 0..400 {
            let len = if case < 350 { 3 + next(60) } else { 40 + next(90) };
            let n_pipes = if case < 350 { 1 + next(12) } else { 35 + next(20) };
            let n_progs = if case < 350 { 1 + next(24) } else { 40 + next(30) };
            let draws: Vec<_> = (0..len)
                .map(|_| {
                    let f = match next(10) {
                        0 => None,
                        1..=7 => a,
                        _ => b,
                    };
                    (f, next(n_pipes), next(n_progs))
                })
                .collect();
            order(&draws, &mut ref_out);
            order_fast(&draws, &mut keys, &mut pipes, &mut progs, &mut fast_out);
            assert_eq!(ref_out, fast_out, "mismatch on case {case} len={len}");
        }
    }
}
