//! Bounds checks for root-derived physical accesses in a cached compute module.
//! The OWC and its ABI stay intact. Unused push words carry the live spans,
//! and the Vulkan cache keys the resulting module by its actual SPIR-V.
use std::{collections::BTreeMap, sync::OnceLock};

use crate::spirv::{lower::PushWord, words::op};
use victory_shader::native::RootType;

use super::root_writes::RootWrites;

type Id = u32;
const CONVERT_PTR_TO_U: u16 = 117;
const PUSH_CONSTANT: u32 = 9;

pub(super) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    crate::guest::root_host::direct_xmem()
        && *ENABLED.get_or_init(|| {
            std::env::var_os("OLDWOLF_BOUND_DIRECT_ROOT_WRITES").is_none_or(|v| v != "0")
        })
}

pub(super) fn guard_unattributed() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("OLDWOLF_BOUND_UNATTRIBUTED_ROOT_WRITES").is_none_or(|v| v != "0")
    })
}

#[derive(Clone, Copy)]
pub(super) struct SpanWord {
    pub(super) slot: u8,
    pub(super) len: u32,
    lo: u32,
    hi: u32,
}

pub(super) fn plan(writes: &RootWrites, push: &[PushWord], dwords: u32) -> Vec<SpanWord> {
    let mut free = (0..dwords.min(32))
        .rev()
        .filter(|index| !push.iter().any(|word| word.index == *index));
    let mut slots: Vec<_> = writes.sites.iter().map(|site| site.slot).collect();
    slots.sort_unstable();
    slots.dedup();
    slots
        .into_iter()
        .filter_map(|slot| {
            let index = |half| {
                push.iter()
                    .find(|w| w.slot == slot && w.root == RootType::Descriptor && w.dword == half)
                    .map(|w| w.index)
            };
            Some(SpanWord {
                slot,
                lo: index(0)?,
                hi: index(1)?,
                len: free.next()?,
            })
        })
        .collect()
}

struct Emit {
    next: Id,
    words: Vec<u32>,
}

impl Emit {
    fn id(&mut self) -> Id {
        let id = self.next;
        self.next += 1;
        id
    }

    fn op(&mut self, op: u16, operands: &[Id]) {
        self.words
            .push(((operands.len() as u32 + 1) << 16) | u32::from(op));
        self.words.extend_from_slice(operands);
    }

    fn value(&mut self, op: u16, ty: Id, operands: &[Id]) -> Id {
        let id = self.id();
        self.words
            .push(((operands.len() as u32 + 3) << 16) | u32::from(op));
        self.words.extend([ty, id]);
        self.words.extend_from_slice(operands);
        id
    }
}

fn supported(opcode: u16) -> bool {
    matches!(opcode, op::LOAD | op::STORE | 228 | 229..=242)
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct Operation {
    opcode: u16,
    pointer: Id,
    result_type: Id,
    literals: Vec<Id>,
    arguments: usize,
}

pub(super) fn rewrite(words: &[u32], writes: &RootWrites, plan: &[SpanWord]) -> Option<Vec<u32>> {
    if plan.is_empty() {
        return None;
    }
    let mut uint = 0;
    let mut ulong = 0;
    let mut boolean = 0;
    let mut void = 0;
    let mut pair = 0;
    let mut push = 0;
    let mut push_pointer = 0;
    let mut at = 5;
    while at < words.len() {
        let header = words[at];
        let len = (header >> 16) as usize;
        match (header as u16, &words[at + 1..at + len]) {
            (op::TYPE_INT, [id, 32, 0]) => uint = *id,
            (op::TYPE_INT, [id, 64, 0]) => ulong = *id,
            (op::TYPE_VOID, [id]) => void = *id,
            (op::TYPE_BOOL, [id]) => boolean = *id,
            (op::TYPE_VECTOR, [id, elem, 2]) if *elem == uint => pair = *id,
            (op::TYPE_POINTER, [id, PUSH_CONSTANT, elem]) if *elem == uint => push_pointer = *id,
            (op::VARIABLE, [_, id, PUSH_CONSTANT, ..]) => push = *id,
            (op::FUNCTION, _) => break,
            _ => {}
        }
        at += len;
    }
    if [uint, ulong, boolean, void, pair, push, push_pointer].contains(&0) {
        return None;
    }
    let mut code = Emit {
        next: words[3],
        words: words[..at].to_vec(),
    };
    let mut constants = BTreeMap::new();
    for value in [0, 4, u32::MAX]
        .into_iter()
        .chain(plan.iter().flat_map(|p| [p.lo, p.hi, p.len]))
    {
        constants
            .entry(value)
            .or_insert_with(|| code.value(op::CONSTANT, uint, &[value]));
    }
    let zero = constants[&0];
    let four = constants[&4];
    let zero64 = code.value(op::CONSTANT, ulong, &[0, 0]);
    let mut functions = BTreeMap::<Operation, (Id, Id)>::new();
    let mut signatures = BTreeMap::new();
    let mut replacements = BTreeMap::new();
    let attributed = writes.sites.iter().chain(&writes.loads).filter_map(|site| {
        let span = plan.iter().find(|p| p.slot == site.slot)?;
        Some((site, Some(span)))
    });
    let unbound = writes
        .unbound
        .iter()
        .filter(|_| guard_unattributed())
        .map(|site| (site, None));
    for (site, span) in attributed.chain(unbound) {
        let header = words[site.at];
        let opcode = header as u16;
        if !supported(opcode) {
            continue;
        }
        let operands = &words[site.at + 1..site.at + (header >> 16) as usize];
        let (ptr, result_type, result, literals, args) = match opcode {
            op::LOAD => (
                operands[2],
                operands[0],
                Some(operands[1]),
                &operands[3..],
                &[][..],
            ),
            op::STORE => (operands[0], void, None, &operands[2..], &operands[1..2]),
            228 => (operands[0], void, None, &operands[1..3], &operands[3..]),
            230 | 231 => (
                operands[2],
                operands[0],
                Some(operands[1]),
                &operands[3..6],
                &operands[6..],
            ),
            _ => (
                operands[2],
                operands[0],
                Some(operands[1]),
                &operands[3..5],
                &operands[5..],
            ),
        };
        if result_type != void && result_type != uint {
            continue;
        }
        let operation = Operation {
            opcode,
            pointer: site.pointer_type,
            result_type,
            literals: literals.to_vec(),
            arguments: args.len(),
        };
        let (function, _) = *functions.entry(operation).or_insert_with(|| {
            let ty = *signatures
                .entry((result_type, args.len()))
                .or_insert_with(|| {
                    let ty = code.id();
                    let mut signature = vec![ty, result_type, boolean, ulong];
                    signature.resize(signature.len() + args.len(), uint);
                    code.op(op::TYPE_FUNCTION, &signature);
                    ty
                });
            (code.id(), ty)
        });
        replacements.insert(site.at, (span, ptr, result_type, result, function, args));
    }
    if replacements.is_empty() {
        return None;
    }
    let mut cursor = at;
    for (at, (span, ptr, ty, result, function, args)) in replacements {
        code.words.extend_from_slice(&words[cursor..at]);
        let mut destination = None;
        let mut check = |code: &mut Emit, span: &SpanWord, allow_unbounded| {
            let mut read = |index| {
                let p = code.value(
                    op::ACCESS_CHAIN,
                    push_pointer,
                    &[push, zero, constants[&index]],
                );
                code.value(op::LOAD, uint, &[p])
            };
            let lo = read(span.lo);
            let hi = read(span.hi);
            let len = read(span.len);
            let joined = code.value(op::COMPOSITE_CONSTRUCT, pair, &[lo, hi]);
            let base = code.value(op::BITCAST, ulong, &[joined]);
            let dest =
                *destination.get_or_insert_with(|| code.value(CONVERT_PTR_TO_U, ulong, &[ptr]));
            let offset = code.value(op::I_SUB, ulong, &[dest, base]);
            let last = code.value(op::I_SUB, uint, &[len, four]);
            let last = code.value(op::U_CONVERT, ulong, &[last]);
            let fits = code.value(op::U_LESS_THAN_EQUAL, boolean, &[offset, last]);
            let nonempty = code.value(op::U_GREATER_THAN_EQUAL, boolean, &[len, four]);
            let nonnull = code.value(op::I_NOT_EQUAL, boolean, &[base, zero64]);
            let bound = code.value(op::LOGICAL_AND, boolean, &[fits, nonempty]);
            let bounded = code.value(op::LOGICAL_AND, boolean, &[bound, nonnull]);
            let unbounded = code.value(op::I_EQUAL, boolean, &[len, constants[&u32::MAX]]);
            if allow_unbounded {
                code.value(op::LOGICAL_OR, boolean, &[bounded, unbounded])
            } else {
                let finite = code.value(op::LOGICAL_NOT, boolean, &[unbounded]);
                code.value(op::LOGICAL_AND, boolean, &[bounded, finite])
            }
        };
        let allowed = if let Some(span) = span {
            check(&mut code, span, true)
        } else {
            let mut iter = plan.iter();
            let mut allowed = check(&mut code, iter.next()?, false);
            for span in iter {
                let allowed_here = check(&mut code, span, false);
                allowed = code.value(op::LOGICAL_OR, boolean, &[allowed, allowed_here]);
            }
            allowed
        };
        let result = result.unwrap_or_else(|| code.id());
        let mut call = vec![ty, result, function, allowed, destination?];
        call.extend_from_slice(args);
        code.op(op::FUNCTION_CALL, &call);
        cursor = at + (words[at] >> 16) as usize;
    }
    code.words.extend_from_slice(&words[cursor..]);
    for (operation, (function, ty)) in functions {
        let Operation {
            opcode,
            pointer,
            result_type,
            literals,
            arguments,
        } = operation;
        code.op(op::FUNCTION, &[result_type, function, 1, ty]);
        let allowed = code.value(op::FUNCTION_PARAMETER, boolean, &[]);
        let address = code.value(op::FUNCTION_PARAMETER, ulong, &[]);
        let args: Vec<_> = (0..arguments)
            .map(|_| code.value(op::FUNCTION_PARAMETER, uint, &[]))
            .collect();
        let header = code.id();
        let write = code.id();
        let merge = code.id();
        code.op(op::LABEL, &[header]);
        code.op(op::SELECTION_MERGE, &[merge, 0]);
        code.op(op::BRANCH_CONDITIONAL, &[allowed, write, merge]);
        code.op(op::LABEL, &[write]);
        let ptr = code.value(op::CONVERT_U_TO_PTR, pointer, &[address]);
        let mut operands = vec![ptr];
        if opcode == op::STORE {
            operands.extend(&args);
            operands.extend(literals);
        } else {
            operands.extend(literals);
            operands.extend(args);
        }
        let value = if result_type == void {
            code.op(opcode, &operands);
            None
        } else {
            Some(code.value(opcode, result_type, &operands))
        };
        code.op(op::BRANCH, &[merge]);
        code.op(op::LABEL, &[merge]);
        if let Some(value) = value {
            let result = code.value(op::PHI, uint, &[zero, header, value, write]);
            code.op(op::RETURN_VALUE, &[result]);
        } else {
            code.op(op::RETURN, &[]);
        }
        code.op(op::FUNCTION_END, &[]);
    }
    code.words[3] = code.next;
    Some(code.words)
}
