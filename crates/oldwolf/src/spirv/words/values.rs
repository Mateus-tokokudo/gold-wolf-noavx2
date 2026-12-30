//! Remove pure instructions left behind after eliminating writes to local slots.

use std::collections::HashSet;

use super::{Id, op};

fn discardable(opcode: u16, operands: &[u32], locals: &HashSet<Id>) -> bool {
    match opcode {
        op::LOAD => matches!(operands, [_, _, ptr] if locals.contains(ptr)),
        op::COMPOSITE_CONSTRUCT | op::COMPOSITE_EXTRACT
        | op::U_CONVERT | op::S_CONVERT | op::F_CONVERT | op::CONVERT_F_TO_U | op::CONVERT_F_TO_S
        | op::CONVERT_S_TO_F | op::CONVERT_U_TO_F | op::BITCAST
        | op::I_ADD | op::I_SUB | op::I_MUL | op::F_ADD | op::F_SUB | op::F_MUL
        | op::SHIFT_RIGHT_LOGICAL | op::SHIFT_RIGHT_ARITHMETIC | op::SHIFT_LEFT_LOGICAL
        | op::BITWISE_OR | op::BITWISE_XOR | op::BITWISE_AND | op::NOT
        | op::LOGICAL_OR | op::LOGICAL_AND | op::LOGICAL_NOT | op::SELECT | op::PHI
        | op::I_EQUAL | op::I_NOT_EQUAL | op::U_LESS_THAN | op::U_LESS_THAN_EQUAL
        | op::U_GREATER_THAN | op::U_GREATER_THAN_EQUAL | op::S_LESS_THAN | op::S_LESS_THAN_EQUAL
        | op::S_GREATER_THAN | op::S_GREATER_THAN_EQUAL | op::F_ORD_EQUAL | op::F_ORD_NOT_EQUAL
        | op::F_ORD_LESS_THAN | op::F_ORD_LESS_THAN_EQUAL | op::F_ORD_GREATER_THAN
        | op::F_ORD_GREATER_THAN_EQUAL => true,
        _ => false,
    }
}

// owstamp:skip-begin owstamp:skip-v2-begin
fn discardable_ext(opcode: u16, operands: &[u32], locals: &HashSet<Id>) -> bool {
    if discardable(opcode, operands, locals) {
        return true;
    }
    match opcode {
        op::VARIABLE => operands.get(1).is_some_and(|id| locals.contains(id)),
        op::EXT_INST => matches!(
            operands.get(3).copied(),
            Some(
                super::glsl::ROUND_EVEN
                    | super::glsl::TRUNC
                    | super::glsl::FABS
                    | super::glsl::FLOOR
                    | super::glsl::CEIL
                    | super::glsl::FRACT
                    | super::glsl::SIN
                    | super::glsl::COS
                    | super::glsl::EXP2
                    | super::glsl::LOG2
                    | super::glsl::SQRT
                    | super::glsl::INVERSE_SQRT
                    | super::glsl::FMIN
                    | super::glsl::UMIN
                    | super::glsl::SMIN
                    | super::glsl::FMAX
                    | super::glsl::UMAX
                    | super::glsl::SMAX
                    | super::glsl::FCLAMP
                    | super::glsl::FMA
                    | super::glsl::LDEXP
                    | super::glsl::PACK_HALF_2X16
                    | super::glsl::UNPACK_HALF_2X16
                    | super::glsl::FIND_I_LSB
                    | super::glsl::FIND_S_MSB
                    | super::glsl::FIND_U_MSB
                    | super::glsl::NMIN
                    | super::glsl::NMAX
            )
        ),
        op::BIT_FIELD_U_EXTRACT | op::BIT_FIELD_S_EXTRACT | op::BIT_FIELD_INSERT
        | op::BIT_COUNT | op::BIT_REVERSE | op::F_NEGATE | op::S_NEGATE
        | op::F_DIV | op::U_DIV | op::S_DIV | op::U_MOD
        | op::I_ADD_CARRY | op::I_SUB_BORROW | op::U_MUL_EXTENDED | op::S_MUL_EXTENDED
        | op::IS_NAN | op::IS_INF | op::LOGICAL_EQUAL | op::LOGICAL_NOT_EQUAL
        | op::F_UNORD_EQUAL | op::F_UNORD_NOT_EQUAL | op::F_UNORD_LESS_THAN
        | op::F_UNORD_LESS_THAN_EQUAL | op::F_UNORD_GREATER_THAN
        | op::F_UNORD_GREATER_THAN_EQUAL | op::ACCESS_CHAIN | op::CONVERT_U_TO_PTR
        | op::ARRAY_LENGTH => true,
        _ => false,
    }
}

pub(super) fn remove_dead_values_fast(
    code: &mut Vec<u32>,
    annotations: &[u32],
    bound: Id,
    locals: &HashSet<Id>,
) -> bool {
    remove_dead_values_inner(code, annotations, bound, locals, true)
}

fn remove_dead_values_inner(
    code: &mut Vec<u32>,
    annotations: &[u32],
    bound: Id,
    locals: &HashSet<Id>,
    extra_pure: bool,
) -> bool {
    let mut definitions = vec![None; bound as usize];
    let mut live = vec![false; bound as usize];
    let mut work = Vec::new();
    let mark = |operands: &[u32], live: &mut [bool], work: &mut Vec<usize>| {
        for &id in operands {
            if let Some(seen) = live.get_mut(id as usize)
                && !std::mem::replace(seen, true)
            {
                work.push(id as usize);
            }
        }
    };
    mark(annotations, &mut live, &mut work);
    let mut at = 0;
    while at < code.len() {
        let end = at + (code[at] >> 16) as usize;
        let operands = &code[at + 1..end];
        let can_drop = if extra_pure {
            discardable_ext(code[at] as u16, operands, locals)
        } else {
            discardable(code[at] as u16, operands, locals)
        };
        if can_drop {
            definitions[operands[1] as usize] = Some((at, end));
        } else {
            mark(operands, &mut live, &mut work);
        }
        at = end;
    }
    while let Some(id) = work.pop() {
        if let Some((start, end)) = definitions[id] {
            mark(&code[start + 3..end], &mut live, &mut work);
        }
    }
    let mut dead: Vec<_> = definitions
        .into_iter()
        .zip(live)
        .filter_map(|(definition, used)| if used { None } else { definition })
        .collect();
    if dead.is_empty() {
        return false;
    }
    dead.sort_unstable();
    let mut read = 0;
    let mut write = 0;
    for (start, end) in dead {
        code.copy_within(read..start, write);
        write += start - read;
        read = end;
    }
    let len = code.len();
    code.copy_within(read..len, write);
    code.truncate(write + len - read);
    true
}

// owstamp:skip-end owstamp:skip-v2-end
pub(super) fn remove_dead_values(
    code: &mut Vec<u32>,
    annotations: &[u32],
    bound: Id,
    locals: &HashSet<Id>,
) -> bool {
    let mut definitions = vec![None; bound as usize];
    let mut live = vec![false; bound as usize];
    let mut work = Vec::new();
    let mark = |operands: &[u32], live: &mut [bool], work: &mut Vec<usize>| {
        for &id in operands {
            if let Some(seen) = live.get_mut(id as usize)
                && !std::mem::replace(seen, true)
            {
                work.push(id as usize);
            }
        }
    };

    // A literal that happens to name a result can keep it live. Treating
    // operands conservatively avoids guessing the grammar of any opcode.
    mark(annotations, &mut live, &mut work);
    let mut at = 0;
    while at < code.len() {
        let end = at + (code[at] >> 16) as usize;
        let operands = &code[at + 1..end];
        if discardable(code[at] as u16, operands, locals) {
            definitions[operands[1] as usize] = Some((at, end));
        } else {
            mark(operands, &mut live, &mut work);
        }
        at = end;
    }

    while let Some(id) = work.pop() {
        if let Some((start, end)) = definitions[id] {
            mark(&code[start + 3..end], &mut live, &mut work);
        }
    }

    let mut dead: Vec<_> = definitions
        .into_iter()
        .zip(live)
        .filter_map(|(definition, used)| if used { None } else { definition })
        .collect();
    if dead.is_empty() {
        return false;
    }
    dead.sort_unstable();
    let mut read = 0;
    let mut write = 0;
    for (start, end) in dead {
        code.copy_within(read..start, write);
        write += start - read;
        read = end;
    }
    let len = code.len();
    code.copy_within(read..len, write);
    code.truncate(write + len - read);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spirv::words::{Module, Type};

    #[test]
    fn dead_value_cleanup_preserves_memory_accesses_and_decorated_results() {
        let mut module = Module::new();
        let ty = module.ty(Type::Int(32, false));
        let local = module.id();
        let physical = module.id();
        let one = module.const_u32(1);
        let zero = module.const_u32(0);
        let local_value = module.value(op::LOAD, ty, &[local]);
        module.value(op::I_ADD, ty, &[local_value, one]);
        let retained = module.value(op::I_ADD, ty, &[one, zero]);
        module.decorate(retained, &[0]); // RelaxedPrecision
        let physical_value = module.value(op::LOAD, ty, &[physical, 2, 4]);
        module.emit(op::STORE, &[physical, one, 2, 4]);
        let locals = HashSet::from([local]);
        assert!(remove_dead_values(&mut module.code, &module.annotations, module.next, &locals));

        let mut expected = Vec::new();
        crate::spirv::words::push(&mut expected, op::I_ADD, &[ty, retained, one, zero]);
        crate::spirv::words::push(&mut expected, op::LOAD, &[ty, physical_value, physical, 2, 4]);
        crate::spirv::words::push(&mut expected, op::STORE, &[physical, one, 2, 4]);
        assert_eq!(module.code, expected);
    }
}
