//! `GROUP_DRAWS`: draws of one pass whose order nobody can see stand next to
//! those with the same program. The card keeps eight sets of draw state; with
//! another program at every small draw it waits for the oldest of them.

use std::{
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
}
