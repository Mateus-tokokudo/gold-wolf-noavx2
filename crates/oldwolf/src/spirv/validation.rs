use anyhow::{Context, Result, ensure};

use super::words::{op, push};

const VOTE: u32 = 62;
const SPARSE_RESIDENCY: u32 = 41;
const MIN_LOD: u32 = 42;

fn instructions(words: &[u32]) -> impl Iterator<Item = (usize, u16, &[u32])> {
    let mut at = 5;
    std::iter::from_fn(move || {
        let first = *words.get(at)?;
        let end = at + (first >> 16) as usize;
        if end == at {
            return None;
        }
        let operands = words.get(at + 1..end)?;
        let result = (at, first as u16, operands);
        at = end;
        Some(result)
    })
}

/// Repairs the two encodings emitted by older OldWolf translators.
pub(crate) fn repair_cached(words: &mut Vec<u32>) {
    let mut vote = false;
    let mut min_lod = false;
    let mut sparse = None;
    let mut old_all = false;
    let mut sample_clamp = false;
    for (at, opcode, args) in instructions(words) {
        match opcode {
            op::CAPABILITY => match args.first().copied() {
                Some(VOTE) => vote = true,
                Some(MIN_LOD) => min_lod = true,
                Some(SPARSE_RESIDENCY) => sparse = Some(at),
                _ => {}
            },
            op::GROUP_NON_UNIFORM_ALL => old_all = true,
            op::IMAGE_SAMPLE_IMPLICIT_LOD | op::IMAGE_SAMPLE_EXPLICIT_LOD => {
                sample_clamp |= args.get(4).is_some_and(|mask| mask & 0x80 != 0);
            }
            _ => {}
        }
    }
    if !min_lod && sample_clamp {
        if let Some(at) = sparse {
            words[at + 1] = MIN_LOD;
        } else {
            words.splice(5..5, [(2 << 16) | u32::from(op::CAPABILITY), MIN_LOD]);
        }
    }
    if !vote && old_all {
        let offsets: Vec<_> = instructions(words)
            .filter_map(|(at, opcode, _)| (opcode == op::GROUP_NON_UNIFORM_ALL).then_some(at))
            .collect();
        for at in offsets {
            words[at] = (words[at] & 0xffff_0000) | u32::from(op::GROUP_NON_UNIFORM_ANY);
        }
        words.splice(5..5, [(2 << 16) | u32::from(op::CAPABILITY), VOTE]);
    }
}

pub(crate) fn needs_min_lod(words: &[u32]) -> bool {
    instructions(words)
        .take_while(|&(_, opcode, _)| opcode == op::CAPABILITY)
        .any(|(_, _, args)| args == [MIN_LOD])
}

/// Materializes locations that the D3D pixel shader reads without a matching
/// producer. The value at those locations is undefined in the original link.
pub(crate) fn add_vertex_outputs(words: &mut Vec<u32>, locations: &[u32]) -> Result<()> {
    if locations.is_empty() {
        return Ok(());
    }
    let first_type = instructions(words)
        .find(|&(_, opcode, _)| (19..=39).contains(&opcode))
        .map(|(at, _, _)| at)
        .context("vertex module has no types")?;
    let f32 = instructions(words)
        .find_map(|(_, opcode, args)| (opcode == op::TYPE_FLOAT && args[1] == 32).then(|| args[0]))
        .context("vertex module has no float32 type")?;
    let vec4 = instructions(words)
        .find_map(|(_, opcode, args)| (opcode == op::TYPE_VECTOR && args[1..] == [f32, 4]).then(|| args[0]))
        .context("vertex module has no float32 vector type")?;
    let entry = instructions(words)
        .find_map(|(_, opcode, args)| (opcode == op::ENTRY_POINT && args[0] == 0).then(|| args[1]))
        .context("vertex module has no vertex entry point")?;
    let mut next_id = words[3];
    let mut id = || {
        let ret = next_id;
        next_id += 1;
        ret
    };
    let mut globals = Vec::new();
    let ptr = instructions(words)
        .find_map(|(_, opcode, args)| (opcode == op::TYPE_POINTER && args[1..] == [3, vec4]).then(|| args[0]))
        .unwrap_or_else(|| {
            let id = id();
            push(&mut globals, op::TYPE_POINTER, &[id, 3, vec4]);
            id
        });
    let undef = id();
    push(&mut globals, op::UNDEF, &[vec4, undef]);
    let mut decorations = Vec::new();
    let mut outputs = Vec::new();
    for &location in locations {
        let var = id();
        push(&mut decorations, op::DECORATE, &[var, 30, location]);
        push(&mut globals, op::VARIABLE, &[ptr, var, 3]);
        outputs.push(var);
    }

    let mut out = words[..5].to_vec();
    out[3] = next_id;
    let mut emitted_globals = false;
    let mut in_entry = false;
    for (at, opcode, args) in instructions(words) {
        if at == first_type {
            out.extend_from_slice(&decorations);
        }
        if opcode == op::FUNCTION {
            if !emitted_globals {
                out.extend_from_slice(&globals);
                emitted_globals = true;
            }
            in_entry = args[1] == entry;
        }
        if in_entry && opcode == op::RETURN {
            for &var in &outputs {
                push(&mut out, op::STORE, &[var, undef]);
            }
        }
        if in_entry && opcode == op::FUNCTION_END {
            in_entry = false;
        }
        if opcode == op::ENTRY_POINT && args[1] == entry {
            let mut extended = args.to_vec();
            extended.extend_from_slice(&outputs);
            push(&mut out, opcode, &extended);
        } else {
            push(&mut out, opcode, args);
        }
    }
    ensure!(emitted_globals, "vertex entry has no functions");
    *words = out;
    Ok(())
}
