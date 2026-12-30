//! Dominator-tree redundancy elimination (GVN/CSE) for clean-mode SPIR-V modules.
//!
//! Eliminates identical pure instructions and immutable loads (`PushConstant`,
//! `Uniform`, `NonWritable` `StorageBuffer`, and `Input` excluding
//! `HelperInvocation` when `OpDemoteToHelperInvocation` is present) across
//! dominating blocks. Keeps exact semantics, preserves decorations, never
//! touches mutable memory accesses, subgroup ops, barriers, derivatives, or
//! image operations.
//!
//! It runs on the finished words, behind every step that looks for a form of
//! the translation (`crate::programs::finish`): those find nothing in words
//! that this pass has changed.

use std::collections::{HashMap, HashSet};

use crate::spirv::words::{Id, op};

const STORAGE_UNIFORM_CONSTANT: u32 = 0;
const STORAGE_INPUT: u32 = 1;
const STORAGE_UNIFORM: u32 = 2;
const STORAGE_PUSH_CONSTANT: u32 = 9;
const STORAGE_STORAGE_BUFFER: u32 = 12;

const DEC_BUILTIN: u32 = 11;
const DEC_COHERENT: u32 = 22;
const DEC_VOLATILE: u32 = 21;
const DEC_NON_WRITABLE: u32 = 24;
const DEC_DESCRIPTOR_SET: u32 = 34;
const BUILTIN_HELPER_INVOCATION: u32 = 23;

#[derive(Clone, PartialEq, Eq, Hash)]
struct ExprKey {
    opcode: u16,
    ty: Id,
    operands: Vec<u32>,
    decos: Vec<Vec<u32>>,
    /// The block, for what means something else in another one.
    block: Option<usize>,
}

/// What the globals say about lanes.
#[derive(Default)]
struct Lanes {
    /// Variables that are a table of descriptors.
    tables: HashSet<Id>,
    /// What every lane has the same of.
    same: HashSet<Id>,
}

struct Inst {
    opcode: u16,
    words: Vec<u32>, // includes opcode|len header word at index 0
    deleted: bool,
}

struct Block {
    insts: Vec<Inst>,
    succs: Vec<usize>,
    preds: Vec<usize>,
}

/// [`eliminate_redundancies`] in the main function of a finished module, and
/// what is behind it. The helper functions in front stay as they are.
pub(crate) fn finished(words: &mut Vec<u32>) -> usize {
    let (mut main, mut notes, mut functions, mut body) = (0, 0..0, None, None);
    let mut at = 5;
    while at < words.len() {
        let size = (words[at] >> 16) as usize;
        if size == 0 || at + size > words.len() {
            return 0;
        }
        match words[at] as u16 {
            op::ENTRY_POINT => main = words[at + 2],
            op::DECORATE | op::MEMBER_DECORATE => {
                let start = if notes.is_empty() { at } else { notes.start };
                notes = start..at + size;
            }
            op::FUNCTION => {
                functions.get_or_insert(at);
                if words[at + 2] == main {
                    body = Some(at);
                    break;
                }
            }
            _ => {}
        }
        at += size;
    }
    let (Some(functions), Some(body)) = (functions, body) else { return 0 };
    let mut code = words[body..].to_vec();
    let mut annotations = words[notes.clone()].to_vec();
    let removed = eliminate_redundancies(&mut code, &words[notes.end.max(5)..functions], &mut annotations, words[3]);
    if removed > 0 {
        words.truncate(body);
        words.append(&mut code);
        words.splice(notes, annotations);
    }
    removed
}

/// Eliminate redundant pure expressions and immutable loads in `code`.
/// Updates `annotations` to drop `OpDecorate` entries targeting removed IDs.
pub(crate) fn eliminate_redundancies(
    code: &mut Vec<u32>,
    globals: &[u32],
    annotations: &mut Vec<u32>,
    bound: Id,
) -> usize {
    if code.is_empty() {
        return 0;
    }

    let has_demote = contains_opcode(code, op::DEMOTE_TO_HELPER);

    // 1. Collect decorations per target ID.
    let mut decos_by_id: HashMap<Id, Vec<Vec<u32>>> = HashMap::new();
    let mut non_writable = HashSet::new();
    let mut volatile_or_coherent = HashSet::new();
    let mut helper_builtins = HashSet::new();
    {
        let mut at = 0;
        while at < annotations.len() {
            let size = (annotations[at] >> 16) as usize;
            let opcode = annotations[at] as u16;
            if opcode == op::DECORATE && size >= 3 {
                let target = annotations[at + 1];
                let payload = annotations[at + 2..at + size].to_vec();
                match payload.as_slice() {
                    [DEC_NON_WRITABLE, ..] => {
                        non_writable.insert(target);
                    }
                    [DEC_VOLATILE, ..] | [DEC_COHERENT, ..] => {
                        volatile_or_coherent.insert(target);
                    }
                    [DEC_BUILTIN, BUILTIN_HELPER_INVOCATION] => {
                        helper_builtins.insert(target);
                    }
                    _ => {}
                }
                decos_by_id.entry(target).or_default().push(payload);
            }
            at += size.max(1);
        }
        for list in decos_by_id.values_mut() {
            list.sort();
            list.dedup();
        }
    }

    // 2. Identify immutable global pointer roots.
    let mut immutable_roots = HashSet::new();
    let mut lanes = Lanes::default();
    {
        let mut at = 0;
        while at < globals.len() {
            let size = (globals[at] >> 16) as usize;
            let opcode = globals[at] as u16;
            if (op::CONSTANT_TRUE..=op::CONSTANT_COMPOSITE).contains(&opcode) {
                lanes.same.insert(globals[at + 2]);
            }
            if opcode == op::VARIABLE && size >= 4 {
                let id = globals[at + 2];
                let class = globals[at + 3];
                if matches!(class, STORAGE_UNIFORM_CONSTANT | STORAGE_UNIFORM | STORAGE_PUSH_CONSTANT | STORAGE_STORAGE_BUFFER) {
                    lanes.same.insert(id);
                }
                let of_set_1 = || decos_by_id.get(&id).is_some_and(|all| all.iter().any(|one| one[..] == [DEC_DESCRIPTOR_SET, 1]));
                if class == STORAGE_UNIFORM_CONSTANT || class == STORAGE_STORAGE_BUFFER && of_set_1() {
                    lanes.tables.insert(id);
                }
                if !volatile_or_coherent.contains(&id) {
                    let is_immut = match class {
                        STORAGE_PUSH_CONSTANT | STORAGE_UNIFORM => true,
                        STORAGE_INPUT => !(has_demote && helper_builtins.contains(&id)),
                        STORAGE_STORAGE_BUFFER => non_writable.contains(&id),
                        STORAGE_UNIFORM_CONSTANT => false,
                        _ => false,
                    };
                    if is_immut {
                        immutable_roots.insert(id);
                    }
                }
            }
            at += size.max(1);
        }
    }

    // 3. Process each OpFunction .. OpFunctionEnd slice independently.
    let mut out_code = Vec::with_capacity(code.len());
    let mut all_replaced: HashSet<Id> = HashSet::new();
    let mut total_removed = 0usize;

    let mut at = 0;
    while at < code.len() {
        let size = (code[at] >> 16) as usize;
        let opcode = code[at] as u16;
        if opcode != op::FUNCTION {
            out_code.extend_from_slice(&code[at..at + size]);
            at += size.max(1);
            continue;
        }
        // Find matching OpFunctionEnd.
        let fn_start = at;
        let mut fn_end = at + size;
        while fn_end < code.len() {
            let s = (code[fn_end] >> 16) as usize;
            let op_i = code[fn_end] as u16;
            fn_end += s.max(1);
            if op_i == op::FUNCTION_END {
                break;
            }
        }
        let removed = cse_function(
            &code[fn_start..fn_end],
            &immutable_roots,
            &lanes,
            &decos_by_id,
            bound,
            &mut out_code,
            &mut all_replaced,
        );
        total_removed += removed;
        at = fn_end;
    }

    if total_removed == 0 {
        return 0;
    }

    *code = out_code;

    // 4. Drop OpDecorate entries targeting removed IDs so spirv-val stays clean.
    if !all_replaced.is_empty() {
        let mut new_ann = Vec::with_capacity(annotations.len());
        let mut a = 0;
        while a < annotations.len() {
            let size = (annotations[a] >> 16) as usize;
            let opcode = annotations[a] as u16;
            let drop = opcode == op::DECORATE && size >= 3 && all_replaced.contains(&annotations[a + 1]);
            if !drop {
                new_ann.extend_from_slice(&annotations[a..a + size]);
            }
            a += size.max(1);
        }
        *annotations = new_ann;
    }

    total_removed
}

fn contains_opcode(code: &[u32], needle: u16) -> bool {
    let mut at = 0;
    while at < code.len() {
        let size = (code[at] >> 16) as usize;
        if (code[at] as u16) == needle {
            return true;
        }
        at += size.max(1);
    }
    false
}

fn cse_function(
    fn_words: &[u32],
    immutable_roots: &HashSet<Id>,
    lanes: &Lanes,
    decos_by_id: &HashMap<Id, Vec<Vec<u32>>>,
    bound: Id,
    out_code: &mut Vec<u32>,
    all_replaced: &mut HashSet<Id>,
) -> usize {
    // Split prefix (OpFunction, OpFunctionParameter*) and basic blocks.
    let mut prefix = Vec::new();
    let mut blocks: Vec<Block> = Vec::new();
    let mut label_to_block: HashMap<Id, usize> = HashMap::new();
    let mut tail_end = Vec::new();

    let mut at = 0;
    while at < fn_words.len() {
        let size = (fn_words[at] >> 16) as usize;
        let opcode = fn_words[at] as u16;
        let slice = &fn_words[at..at + size];
        match opcode {
            op::FUNCTION | op::FUNCTION_PARAMETER => prefix.extend_from_slice(slice),
            op::FUNCTION_END => tail_end.extend_from_slice(slice),
            op::LABEL => {
                let lbl = slice[1];
                let idx = blocks.len();
                label_to_block.insert(lbl, idx);
                blocks.push(Block {
                    insts: vec![Inst { opcode, words: slice.to_vec(), deleted: false }],
                    succs: Vec::new(),
                    preds: Vec::new(),
                });
            }
            _ => {
                if let Some(b) = blocks.last_mut() {
                    b.insts.push(Inst { opcode, words: slice.to_vec(), deleted: false });
                } else {
                    prefix.extend_from_slice(slice);
                }
            }
        }
        at += size.max(1);
    }

    if blocks.is_empty() {
        out_code.extend_from_slice(fn_words);
        return 0;
    }

    // Build CFG edges.
    for bi in 0..blocks.len() {
        let mut targets = Vec::new();
        if let Some(last) = blocks[bi].insts.last() {
            match last.opcode {
                op::BRANCH if last.words.len() >= 2 => targets.push(last.words[1]),
                op::BRANCH_CONDITIONAL if last.words.len() >= 4 => {
                    targets.push(last.words[2]);
                    targets.push(last.words[3]);
                }
                op::SWITCH if last.words.len() >= 3 => {
                    targets.push(last.words[2]);
                    for pair in last.words[3..].chunks_exact(2) {
                        targets.push(pair[1]);
                    }
                }
                _ => {}
            }
        }
        for lbl in targets {
            if let Some(&succ) = label_to_block.get(&lbl) {
                if !blocks[bi].succs.contains(&succ) {
                    blocks[bi].succs.push(succ);
                }
            }
        }
    }
    for bi in 0..blocks.len() {
        let succs = blocks[bi].succs.clone();
        for s in succs {
            blocks[s].preds.push(bi);
        }
    }

    // Compute dominator tree (Cooper, Harvey, Kennedy).
    let dom_children = dominator_tree(&blocks);

    // Immutable pointer IDs, and those that OpAccessChain derives from them: the
    // walk comes to a base before it comes to what is derived.
    let mut immutable_ptrs = immutable_roots.clone();
    let mut same = lanes.same.clone();
    let mut replacements: Vec<Id> = vec![0; bound as usize];
    let mut scope: HashMap<ExprKey, Id> = HashMap::new();
    let mut removed = 0usize;

    enum Step {
        Enter(usize),
        /// All below a block is done: what it found is out of sight again.
        Leave(Vec<ExprKey>),
    }
    // A list and not a recursion: a program may be thousands of blocks deep, and
    // the threads that translate have small stacks. Block 0 is the entry.
    let mut steps = vec![Step::Enter(0)];
    while let Some(step) = steps.pop() {
        let b = match step {
            Step::Enter(b) => b,
            Step::Leave(found) => {
                for key in found {
                    scope.remove(&key);
                }
                continue;
            }
        };
        let mut found: Vec<ExprKey> = Vec::new();
        for inst in &mut blocks[b].insts {
            let op_i = inst.opcode;
            if matches!(op_i, op::LABEL | op::VARIABLE | op::PHI) {
                continue;
            }
            // Rewrite operand IDs (excluding result ID and literals).
            rewrite_inst_ids(op_i, &mut inst.words, &replacements);

            if op_i == op::ACCESS_CHAIN && inst.words.len() >= 4 && immutable_ptrs.contains(&inst.words[3]) {
                immutable_ptrs.insert(inst.words[2]);
            }

            if is_the_same_for_all(op_i, &inst.words, &same) {
                same.insert(inst.words[2]);
            }

            if !is_cse_candidate(op_i, &inst.words, &immutable_ptrs) {
                continue;
            }

            // A table is read at the index of the first lane that runs where the
            // chain stands (`crate::buffer_views::bound_tables`). Where lanes may
            // differ, that is another lane in another block.
            let first_lane = op_i == op::ACCESS_CHAIN
                && lanes.tables.contains(&inst.words[3])
                && inst.words.get(4).is_some_and(|index| !same.contains(index));
            let res = inst.words[2];
            let key = ExprKey {
                opcode: op_i,
                ty: inst.words[1],
                operands: inst.words[3..].to_vec(),
                decos: decos_by_id.get(&res).cloned().unwrap_or_default(),
                block: first_lane.then_some(b),
            };
            if let Some(&existing) = scope.get(&key) {
                if let Some(to) = replacements.get_mut(res as usize) {
                    *to = existing;
                }
                inst.deleted = true;
                removed += 1;
            } else {
                scope.insert(key.clone(), res);
                found.push(key);
            }
        }
        steps.push(Step::Leave(found));
        steps.extend(dom_children[b].iter().rev().map(|&child| Step::Enter(child)));
    }

    if removed == 0 {
        out_code.extend_from_slice(fn_words);
        return 0;
    }

    // Final pass: rewrite OpPhi and any unreachable blocks using final replacements.
    for (id, &rep) in replacements.iter().enumerate() {
        if rep != 0 {
            all_replaced.insert(id as Id);
        }
    }
    for b in &mut blocks {
        for inst in &mut b.insts {
            if inst.deleted {
                continue;
            }
            if inst.opcode == op::PHI {
                // OpPhi: [hdr, ty, res, val0, blk0, val1, blk1, ...]
                let mut k = 3;
                while k + 1 < inst.words.len() {
                    inst.words[k] = resolve(inst.words[k], &replacements);
                    k += 2;
                }
            } else if !matches!(inst.opcode, op::LABEL | op::VARIABLE) {
                rewrite_inst_ids(inst.opcode, &mut inst.words, &replacements);
            }
        }
    }

    out_code.extend_from_slice(&prefix);
    for b in &blocks {
        for inst in &b.insts {
            if !inst.deleted {
                out_code.extend_from_slice(&inst.words);
            }
        }
    }
    out_code.extend_from_slice(&tail_end);
    removed
}

/// The blocks that each block is the immediate dominator of.
fn dominator_tree(blocks: &[Block]) -> Vec<Vec<usize>> {
    const NONE: usize = usize::MAX;
    let n = blocks.len();
    // Iterative DFS for reverse post-order from block 0.
    let mut visited = vec![false; n];
    let mut post = Vec::with_capacity(n);
    let mut stack = vec![(0usize, 0usize)];
    visited[0] = true;
    while let Some((u, next_idx)) = stack.last_mut() {
        let u = *u;
        if *next_idx < blocks[u].succs.len() {
            let v = blocks[u].succs[*next_idx];
            *next_idx += 1;
            if !visited[v] {
                visited[v] = true;
                stack.push((v, 0));
            }
        } else {
            post.push(u);
            stack.pop();
        }
    }
    post.reverse();
    let rpo = post;
    let mut rpo_num = vec![NONE; n];
    for (idx, &b) in rpo.iter().enumerate() {
        rpo_num[b] = idx;
    }

    let mut idom = vec![NONE; n];
    idom[0] = 0;

    let intersect = |mut a: usize, mut b: usize, idom: &[usize]| -> usize {
        while a != b {
            while rpo_num[a] > rpo_num[b] {
                a = idom[a];
            }
            while rpo_num[b] > rpo_num[a] {
                b = idom[b];
            }
        }
        a
    };

    let mut changed = true;
    while changed {
        changed = false;
        for &b in &rpo[1..] {
            let mut new_idom = NONE;
            for &p in &blocks[b].preds {
                if idom[p] != NONE {
                    new_idom = if new_idom == NONE { p } else { intersect(p, new_idom, &idom) };
                }
            }
            if new_idom != NONE && idom[b] != new_idom {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }

    let mut children = vec![Vec::new(); n];
    for &b in &rpo[1..] {
        if idom[b] != NONE && idom[b] != b {
            children[idom[b]].push(b);
        }
    }
    children
}

#[inline]
fn resolve(mut id: Id, replacements: &[Id]) -> Id {
    while let Some(&r) = replacements.get(id as usize) {
        if r == 0 || r == id {
            break;
        }
        id = r;
    }
    id
}

/// Whether all lanes that run get the same result: all it is made of is the
/// same, or it is one lane's or a vote.
fn is_the_same_for_all(opcode: u16, words: &[u32], same: &HashSet<Id>) -> bool {
    let of = |ids: Option<&[Id]>| ids.is_some_and(|ids| ids.iter().all(|id| same.contains(id)));
    match opcode {
        op::GROUP_NON_UNIFORM_ALL..=op::GROUP_NON_UNIFORM_BALLOT => true,
        op::LOAD | op::COMPOSITE_EXTRACT | op::ARRAY_LENGTH => of(words.get(3..4)),
        op::EXT_INST => of(words.get(5..)),
        _ => is_cse_candidate(opcode, words, same) && of(words.get(3..)),
    }
}

fn is_cse_candidate(opcode: u16, words: &[u32], immutable_ptrs: &HashSet<Id>) -> bool {
    if words.len() < 3 {
        return false;
    }
    match opcode {
        // Pure value & pointer-arithmetic instructions (zero side effects, zero memory access)
        op::ACCESS_CHAIN
        | op::ARRAY_LENGTH
        | op::COMPOSITE_CONSTRUCT
        | op::COMPOSITE_EXTRACT
        | op::CONVERT_F_TO_U
        | op::CONVERT_F_TO_S
        | op::CONVERT_S_TO_F
        | op::CONVERT_U_TO_F
        | op::U_CONVERT
        | op::S_CONVERT
        | op::F_CONVERT
        | op::CONVERT_U_TO_PTR
        | op::BITCAST
        | op::S_NEGATE
        | op::F_NEGATE
        | op::I_ADD
        | op::F_ADD
        | op::I_SUB
        | op::F_SUB
        | op::I_MUL
        | op::F_MUL
        | op::U_DIV
        | op::S_DIV
        | op::F_DIV
        | op::U_MOD
        | op::I_ADD_CARRY
        | op::I_SUB_BORROW
        | op::U_MUL_EXTENDED
        | op::S_MUL_EXTENDED
        | op::IS_NAN
        | op::IS_INF
        | op::LOGICAL_EQUAL
        | op::LOGICAL_NOT_EQUAL
        | op::LOGICAL_OR
        | op::LOGICAL_AND
        | op::LOGICAL_NOT
        | op::SELECT
        | op::I_EQUAL
        | op::I_NOT_EQUAL
        | op::U_GREATER_THAN
        | op::S_GREATER_THAN
        | op::U_GREATER_THAN_EQUAL
        | op::S_GREATER_THAN_EQUAL
        | op::U_LESS_THAN
        | op::S_LESS_THAN
        | op::U_LESS_THAN_EQUAL
        | op::S_LESS_THAN_EQUAL
        | op::F_ORD_EQUAL
        | op::F_UNORD_EQUAL
        | op::F_ORD_NOT_EQUAL
        | op::F_UNORD_NOT_EQUAL
        | op::F_ORD_LESS_THAN
        | op::F_UNORD_LESS_THAN
        | op::F_ORD_LESS_THAN_EQUAL
        | op::F_UNORD_LESS_THAN_EQUAL
        | op::F_ORD_GREATER_THAN
        | op::F_UNORD_GREATER_THAN
        | op::F_ORD_GREATER_THAN_EQUAL
        | op::F_UNORD_GREATER_THAN_EQUAL
        | op::SHIFT_RIGHT_LOGICAL
        | op::SHIFT_RIGHT_ARITHMETIC
        | op::SHIFT_LEFT_LOGICAL
        | op::BITWISE_OR
        | op::BITWISE_XOR
        | op::BITWISE_AND
        | op::NOT
        | op::BIT_FIELD_INSERT
        | op::BIT_FIELD_S_EXTRACT
        | op::BIT_FIELD_U_EXTRACT
        | op::BIT_REVERSE
        | op::BIT_COUNT => true,

        // Pure GLSL.std.450 math ops
        op::EXT_INST if words.len() >= 5 => true,

        // Immutable loads only (no memory operands: neither Volatile nor Coherent)
        op::LOAD if words.len() == 4 => immutable_ptrs.contains(&words[3]),

        _ => false,
    }
}

/// Rewrite every value-ID operand of an instruction in-place, preserving all
/// result IDs, type IDs, labels, and literal integer operands.
fn rewrite_inst_ids(opcode: u16, words: &mut [u32], rep: &[Id]) {
    let rw = |w: &mut u32| {
        *w = resolve(*w, rep);
    };
    match opcode {
        // No value-ID operands to rewrite
        op::LABEL
        | op::BRANCH
        | op::KILL
        | op::RETURN
        | op::UNREACHABLE
        | op::DEMOTE_TO_HELPER
        | op::LOOP_MERGE
        | op::SELECTION_MERGE
        | op::FUNCTION
        | op::FUNCTION_PARAMETER
        | op::FUNCTION_END
        | op::VARIABLE => {}

        // Control flow with a single value operand at index 1
        op::BRANCH_CONDITIONAL | op::SWITCH | op::RETURN_VALUE => {
            if words.len() > 1 {
                rw(&mut words[1]);
            }
        }

        // OpStore: [hdr, ptr_id, val_id, literal_mem_operands...]
        op::STORE => {
            if words.len() > 2 {
                rw(&mut words[1]);
                rw(&mut words[2]);
            }
        }

        // OpControlBarrier / OpMemoryBarrier: all operands from 1.. are IDs
        op::CONTROL_BARRIER | op::MEMORY_BARRIER => {
            for w in &mut words[1..] {
                rw(w);
            }
        }

        // OpImageWrite: [hdr, img, coord, texel, (literal_mask, id_args...)]
        op::IMAGE_WRITE => {
            for idx in 1..words.len().min(4) {
                rw(&mut words[idx]);
            }
            for w in words.get_mut(5..).into_iter().flatten() {
                rw(w);
            }
        }

        // OpLoad: [hdr, ty, res, ptr_id, literal_mem_operands...]
        // OpArrayLength: [hdr, ty, res, ptr_id, literal_member]
        // OpCompositeExtract: [hdr, ty, res, composite_id, literal_indices...]
        op::LOAD | op::ARRAY_LENGTH | op::COMPOSITE_EXTRACT => {
            if words.len() > 3 {
                rw(&mut words[3]);
            }
        }

        // OpExtInst: [hdr, ty, res, set_id, literal_op, id_args...]
        op::EXT_INST => {
            for w in words.get_mut(5..).into_iter().flatten() {
                rw(w);
            }
        }

        // OpFunctionCall: [hdr, ty, res, fn_id, arg_ids...]
        op::FUNCTION_CALL => {
            for w in words.get_mut(4..).into_iter().flatten() {
                rw(w);
            }
        }

        // Image ops with 2 fixed IDs + optional [literal_mask, id_args...]
        op::IMAGE_SAMPLE_IMPLICIT_LOD
        | op::IMAGE_SAMPLE_EXPLICIT_LOD
        | op::IMAGE_FETCH
        | op::IMAGE_READ => {
            for idx in 3..words.len().min(5) {
                rw(&mut words[idx]);
            }
            for w in words.get_mut(6..).into_iter().flatten() {
                rw(w);
            }
        }

        // Image ops with 3 fixed IDs + optional [literal_mask, id_args...]
        op::IMAGE_SAMPLE_DREF_IMPLICIT_LOD
        | op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD
        | op::IMAGE_GATHER
        | op::IMAGE_DREF_GATHER => {
            for idx in 3..words.len().min(6) {
                rw(&mut words[idx]);
            }
            for w in words.get_mut(7..).into_iter().flatten() {
                rw(w);
            }
        }

        // OpGroupNonUniform{IAdd..LogicalXor} (349..=364): [hdr, ty, res, scope_id, literal_group_op, val_id, (cluster_id)]
        349..=364 => {
            if words.len() > 3 {
                rw(&mut words[3]);
            }
            for w in words.get_mut(5..).into_iter().flatten() {
                rw(w);
            }
        }

        // All other result-producing instructions: [hdr, ty, res, id_operands...]
        _ => {
            for w in words.get_mut(3..).into_iter().flatten() {
                rw(w);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spirv::words::{Module, Type};

    #[test]
    fn eliminates_cross_block_redundant_loads_and_pure_ops_preserving_mutable() {
        let mut m = Module::new();
        let u32_t = m.u32();
        let bool_t = m.bool();
        let void_t = m.ty(Type::Void);
        let fn_t = m.ty(Type::Function(void_t));
        let zero = m.const_u32(0);
        let one = m.const_u32(1);
        let cond = m.const_bool(true);

        // NonWritable StorageBuffer + writable StorageBuffer
        let s = m.ty_words_struct();
        let ptr_sb_s = m.ty(Type::Pointer(STORAGE_STORAGE_BUFFER, s));
        let ptr_sb_u = m.ty(Type::Pointer(STORAGE_STORAGE_BUFFER, u32_t));
        let ro_buf = m.variable(ptr_sb_s, STORAGE_STORAGE_BUFFER);
        m.decorate(ro_buf, &[DEC_NON_WRITABLE]);
        let rw_buf = m.variable(ptr_sb_s, STORAGE_STORAGE_BUFFER);

        let fn_id = m.id();
        let l0 = m.id();
        let l1 = m.id();
        let l2 = m.id();
        m.emit(op::FUNCTION, &[void_t, fn_id, 0, fn_t]);
        m.label(l0);
        let p_ro_0 = m.value(op::ACCESS_CHAIN, ptr_sb_u, &[ro_buf, zero, one]);
        let v_ro_0 = m.value(op::LOAD, u32_t, &[p_ro_0]);
        let len_0 = m.value(op::ARRAY_LENGTH, u32_t, &[rw_buf, 0]);
        let sum_0 = m.value(op::I_ADD, u32_t, &[v_ro_0, len_0]);
        let p_rw_0 = m.value(op::ACCESS_CHAIN, ptr_sb_u, &[rw_buf, zero, one]);
        let v_rw_0 = m.value(op::LOAD, u32_t, &[p_rw_0]);
        m.emit(op::SELECTION_MERGE, &[l2, 0]);
        m.emit(op::BRANCH_CONDITIONAL, &[cond, l1, l2]);

        // Dominated block repeats ro load, array length, add, and rw load.
        m.label(l1);
        let p_ro_1 = m.value(op::ACCESS_CHAIN, ptr_sb_u, &[ro_buf, zero, one]);
        let v_ro_1 = m.value(op::LOAD, u32_t, &[p_ro_1]);
        let len_1 = m.value(op::ARRAY_LENGTH, u32_t, &[rw_buf, 0]);
        let sum_1 = m.value(op::I_ADD, u32_t, &[v_ro_1, len_1]);
        let p_rw_1 = m.value(op::ACCESS_CHAIN, ptr_sb_u, &[rw_buf, zero, one]);
        let v_rw_1 = m.value(op::LOAD, u32_t, &[p_rw_1]); // mutable: MUST NOT be eliminated!
        let final_sum = m.value(op::I_ADD, u32_t, &[sum_1, v_rw_1]);
        m.emit(op::STORE, &[p_rw_1, final_sum]);
        m.emit(op::BRANCH, &[l2]);

        m.label(l2);
        let _ = (bool_t, v_rw_0, sum_0);
        m.emit(op::RETURN, &[]);
        m.emit(op::FUNCTION_END, &[]);

        let bound = m.id();
        let removed = eliminate_redundancies(&mut m.code, &m.globals, &mut m.annotations, bound);
        // Eliminated: p_ro_1, v_ro_1, len_1, sum_1, p_rw_1 (5 instructions). v_rw_1 MUST remain!
        assert_eq!(removed, 5);
        // Verify STORE now uses p_rw_0 and final_sum uses sum_0.
        let mut store_ptr = 0;
        let mut load_count = 0;
        let mut at = 0;
        while at < m.code.len() {
            let sz = (m.code[at] >> 16) as usize;
            let op_i = m.code[at] as u16;
            if op_i == op::STORE {
                store_ptr = m.code[at + 1];
            }
            if op_i == op::LOAD {
                load_count += 1;
            }
            at += sz;
        }
        assert_eq!(store_ptr, p_rw_0);
        assert_eq!(load_count, 3); // v_ro_0, v_rw_0, v_rw_1 (v_ro_1 eliminated)
    }

    #[test]
    fn preserves_helper_invocation_load_when_demote_present() {
        let mut m = Module::new();
        let bool_t = m.bool();
        let void_t = m.ty(Type::Void);
        let fn_t = m.ty(Type::Function(void_t));
        let ptr_in_b = m.ty(Type::Pointer(STORAGE_INPUT, bool_t));
        let helper = m.variable(ptr_in_b, STORAGE_INPUT);
        m.decorate(helper, &[DEC_BUILTIN, BUILTIN_HELPER_INVOCATION]);

        let fn_id = m.id();
        let l0 = m.id();
        m.emit(op::FUNCTION, &[void_t, fn_id, 0, fn_t]);
        m.label(l0);
        let h0 = m.value(op::LOAD, bool_t, &[helper]);
        m.emit(op::DEMOTE_TO_HELPER, &[]);
        let h1 = m.value(op::LOAD, bool_t, &[helper]);
        let _ = m.value(op::LOGICAL_OR, bool_t, &[h0, h1]);
        m.emit(op::RETURN, &[]);
        m.emit(op::FUNCTION_END, &[]);

        let bound = m.id();
        let removed = eliminate_redundancies(&mut m.code, &m.globals, &mut m.annotations, bound);
        assert_eq!(removed, 0, "HelperInvocation load must NOT be CSE'd when DemoteToHelperInvocation exists");
    }

    /// Blocks in a row, each with the sum of the one in front.
    fn row(blocks: u32) -> Vec<u32> {
        let mut m = Module::new();
        let (u, void) = (m.u32(), m.ty(Type::Void));
        let function = m.ty(Type::Function(void));
        let (one, two) = (m.const_u32(1), m.const_u32(2));
        let (main, first) = (m.id(), m.id());
        m.emit(op::FUNCTION, &[void, main, 0, function]);
        m.label(first);
        for _ in 1..blocks {
            m.value(op::I_ADD, u, &[one, two]);
            let next = m.id();
            m.emit(op::BRANCH, &[next]);
            m.label(next);
        }
        m.value(op::I_ADD, u, &[one, two]);
        m.emit(op::RETURN, &[]);
        m.emit(op::FUNCTION_END, &[]);
        m.entry_point(5, main, "main", &[]);
        m.finish(0, 1)
    }

    /// A chain into a table goes to another block only with an index that is the
    /// same for all lanes; any other chain goes there with every index.
    #[test]
    fn a_table_is_read_by_the_first_lane_of_the_block() {
        let mut m = Module::new();
        let (u, void) = (m.u32(), m.ty(Type::Void));
        let function = m.ty(Type::Function(void));
        let list = m.ty_words_struct();
        let all = m.ty(Type::RuntimeArray(list));
        let (table, words, push, input) = (
            m.ty(Type::Pointer(STORAGE_STORAGE_BUFFER, all)),
            m.ty(Type::Pointer(STORAGE_STORAGE_BUFFER, list)),
            m.ty(Type::Pointer(STORAGE_PUSH_CONSTANT, u)),
            m.ty(Type::Pointer(STORAGE_INPUT, u)),
        );
        let one = m.ty(Type::Pointer(STORAGE_STORAGE_BUFFER, u));
        let views = m.variable(table, STORAGE_STORAGE_BUFFER);
        m.decorate(views, &[DEC_DESCRIPTOR_SET, 1]);
        let plain = m.variable(words, STORAGE_STORAGE_BUFFER);
        let push = m.variable(push, STORAGE_PUSH_CONSTANT);
        let lane = m.variable(input, STORAGE_INPUT);
        let zero = m.const_u32(0);
        let (main, first, second) = (m.id(), m.id(), m.id());
        m.emit(op::FUNCTION, &[void, main, 0, function]);
        m.label(first);
        let pushed = m.value(op::LOAD, u, &[push]);
        let own = m.value(op::LOAD, u, &[lane]);
        let sum = m.value(op::I_ADD, u, &[pushed, own]);
        let voted = m.value(op::GROUP_NON_UNIFORM_BROADCAST_FIRST, u, &[zero, sum]);
        let chains = |m: &mut Module| {
            for index in [zero, pushed, voted, own, sum] {
                m.value(op::ACCESS_CHAIN, one, &[views, index, zero, zero]);
            }
            m.value(op::ACCESS_CHAIN, one, &[plain, zero, sum]);
        };
        chains(&mut m);
        chains(&mut m);
        m.emit(op::BRANCH, &[second]);
        m.label(second);
        chains(&mut m);
        m.emit(op::RETURN, &[]);
        m.emit(op::FUNCTION_END, &[]);
        let bound = m.id();
        let removed = eliminate_redundancies(&mut m.code, &m.globals, &mut m.annotations, bound);
        assert_eq!(removed, 6 + 4, "all in the same block, and all but two in the next");
    }

    #[test]
    fn a_deep_program_needs_no_deep_stack() {
        const BLOCKS: u32 = 100_000;
        let mut words = row(BLOCKS);
        let thread = std::thread::Builder::new().stack_size(512 << 10);
        let removed = thread.spawn(move || finished(&mut words)).unwrap().join().unwrap();
        assert_eq!(removed, BLOCKS as usize - 1);
    }

    /// The notes of a sum that is gone go with it, all else stays where it is.
    #[test]
    fn a_finished_module_keeps_its_helpers_and_its_order() {
        let module = |twice: bool| {
            let mut w = vec![0x0723_0203, 0x0001_0500, 0, 50, 0];
            let mut op = |code: u16, args: &[u32]| {
                w.push((args.len() as u32 + 1) << 16 | u32::from(code));
                w.extend(args);
            };
            op(op::ENTRY_POINT, &[5, 20, 0]);
            for id in [31, 32].into_iter().take(1 + usize::from(twice)) {
                op(op::DECORATE, &[id, 42]);
            }
            op(op::MEMBER_DECORATE, &[9, 0, 35, 0]);
            op(op::TYPE_INT, &[2, 32, 0]);
            for (id, helper) in [(19, true), (20, false)] {
                op(op::FUNCTION, &[1, id, 0, 3]);
                op(op::LABEL, &[id + 2]);
                let base = if helper { 40 } else { 30 };
                op(op::I_ADD, &[2, base + 1, 10, 11]);
                if helper || twice {
                    op(op::I_ADD, &[2, base + 2, 10, 11]);
                }
                op(op::STORE, &[12, if helper || twice { base + 2 } else { base + 1 }]);
                op(op::RETURN, &[]);
                op(op::FUNCTION_END, &[]);
            }
            w
        };
        let mut words = module(true);
        assert_eq!(finished(&mut words), 1);
        assert_eq!(words, module(false));
        assert_eq!(finished(&mut words), 0);
        assert_eq!(words, module(false));
    }

    /// `OLDWOLF_CLEAN2=<folder>`: programs from before this pass, and
    /// `OLDWOLF_SPIRV_VAL=<program>`, which has to take what becomes of each.
    #[test]
    #[ignore = "needs a folder of prepared programs"]
    fn every_prepared_program_stays_valid() {
        use std::{io::Write, process::Stdio, sync::atomic::{AtomicUsize, Ordering::Relaxed}};
        let folder = std::env::var_os("OLDWOLF_CLEAN2").expect("OLDWOLF_CLEAN2");
        let check = std::env::var_os("OLDWOLF_SPIRV_VAL").expect("OLDWOLF_SPIRV_VAL");
        let paths: Vec<_> = std::fs::read_dir(folder).unwrap().map(|e| e.unwrap().path())
            .filter(|path| path.extension().is_some_and(|end| end == "owc")).collect();
        let [next, shorter, before, after] = [const { AtomicUsize::new(0) }; 4];
        let wrong = std::sync::Mutex::new(Vec::new());
        std::thread::scope(|scope| for _ in 0..2 {
            scope.spawn(|| while let Some(path) = paths.get(next.fetch_add(1, Relaxed)) {
                let bytes = std::fs::read(path).unwrap();
                let words: Vec<_> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                let Some(at) = words.iter().position(|&w| w == 0x0723_0203) else { continue };
                let mut words = words[at..].to_vec();
                before.fetch_add(words.len(), Relaxed);
                crate::carry_mask::before_carry(&mut words);
                shorter.fetch_add(usize::from(finished(&mut words) > 0), Relaxed);
                after.fetch_add(words.len(), Relaxed);
                let mut child = std::process::Command::new(&check)
                    .args(["--target-env", "vulkan1.3", "--skip-block-layout", "-"])
                    .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                let _ = child.stdin.take().unwrap().write_all(&bytes);
                let said = child.wait_with_output().unwrap();
                if !said.status.success() {
                    wrong.lock().unwrap().push(format!("{} {}{}", path.display(), String::from_utf8_lossy(&said.stdout), String::from_utf8_lossy(&said.stderr)));
                }
            });
        });
        let wrong = wrong.into_inner().unwrap();
        wrong.iter().take(20).for_each(|line| println!("{line}"));
        let [shorter, before, after] = [shorter, before, after].map(AtomicUsize::into_inner);
        println!("programs={} shorter={shorter} words={before} -> {after} not valid={}", paths.len(), wrong.len());
        assert!(shorter > 0 && wrong.is_empty());
    }

    #[test]
    fn v2_stamp_unchanged() {
        assert_eq!(env!("OLDWOLF_SPIRV_V2_STAMP"), "ee13a35b");
    }
}
