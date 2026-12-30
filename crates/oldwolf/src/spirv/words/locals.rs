//! Liveness of direct, non-escaping function temporaries in emitted compute code.

use std::collections::{HashMap, HashSet};

use super::{Id, op};

#[derive(Default)]
struct Block {
    start: usize,
    end: usize,
    targets: Vec<Id>,
    predecessors: Vec<usize>,
}

struct Access {
    at: usize,
    variable: usize,
    store: bool,
}

pub(super) fn remove_dead_stores(code: &mut Vec<u32>, variables: &HashSet<Id>) {
    if variables.is_empty() {
        return;
    }
    let indices: HashMap<_, _> = variables.iter().enumerate().map(|(i, &id)| (id, i)).collect();
    let mut blocks: Vec<Block> = Vec::new();
    let mut labels = HashMap::new();
    let mut accesses = Vec::new();

    let mut at = 0;
    while at < code.len() {
        let size = (code[at] >> 16) as usize;
        let opcode = code[at] as u16;
        let operands = &code[at + 1..at + size];
        match (opcode, operands) {
            (op::LABEL, [label]) => {
                labels.insert(*label, blocks.len());
                blocks.push(Block { start: accesses.len(), ..Block::default() });
            }
            (op::LOAD, [_, _, variable, ..]) | (op::STORE, [variable, _, ..]) => {
                if let Some(&variable) = indices.get(variable) {
                    accesses.push(Access { at, variable, store: opcode == op::STORE });
                }
            }
            (op::BRANCH, [target]) => blocks.last_mut().unwrap().targets.push(*target),
            (op::BRANCH_CONDITIONAL, [_, taken, other, ..]) => {
                blocks.last_mut().unwrap().targets.extend([*taken, *other]);
            }
            (op::SWITCH, [_, default, cases @ ..]) => {
                let block = blocks.last_mut().unwrap();
                block.targets.push(*default);
                // The emitter uses only 32-bit switch selectors.
                block.targets.extend(cases.chunks_exact(2).map(|case| case[1]));
            }
            _ => {}
        }
        if let Some(block) = blocks.last_mut() {
            block.end = accesses.len();
        }
        at += size;
    }
    for i in 0..blocks.len() {
        for target in std::mem::take(&mut blocks[i].targets) {
            blocks[labels[&target]].predecessors.push(i);
        }
    }

    let stride = variables.len().div_ceil(64);
    let mut live_out = vec![0u64; blocks.len() * stride];
    let mut work: Vec<_> = (0..blocks.len()).collect();
    let mut queued = vec![true; blocks.len()];
    let mut live_in = vec![0u64; stride];
    while let Some(i) = work.pop() {
        queued[i] = false;
        let block = &blocks[i];
        live_in.copy_from_slice(&live_out[i * stride..(i + 1) * stride]);
        for access in accesses[block.start..block.end].iter().rev() {
            let word = &mut live_in[access.variable / 64];
            let bit = 1 << (access.variable % 64);
            if access.store {
                *word &= !bit;
            } else {
                *word |= bit;
            }
        }
        for &pred in &block.predecessors {
            let mut changed = false;
            for (out, &input) in live_out[pred * stride..(pred + 1) * stride].iter_mut().zip(&live_in) {
                changed |= input & !*out != 0;
                *out |= input;
            }
            if changed && !queued[pred] {
                queued[pred] = true;
                work.push(pred);
            }
        }
    }

    // Reuse the live-out storage for the final backward scan. Multi-operand
    // stores participate in liveness but retain any memory-access semantics.
    let mut dead = Vec::new();
    for (block, live) in blocks.iter().zip(live_out.chunks_exact_mut(stride)) {
        for access in accesses[block.start..block.end].iter().rev() {
            let word = &mut live[access.variable / 64];
            let bit = 1 << (access.variable % 64);
            if access.store {
                if *word & bit == 0 && code[access.at] >> 16 == 3 {
                    dead.push(access.at);
                }
                *word &= !bit;
            } else {
                *word |= bit;
            }
        }
    }
    dead.sort_unstable();
    let mut read = 0;
    let mut write = 0;
    for at in dead {
        code.copy_within(read..at, write);
        write += at - read;
        read = at + 3;
    }
    let len = code.len();
    code.copy_within(read..len, write);
    code.truncate(write + len - read);
}

