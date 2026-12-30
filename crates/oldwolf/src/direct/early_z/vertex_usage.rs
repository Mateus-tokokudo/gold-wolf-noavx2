//! Keep the exact dynamic slot calculation on the GPU. The two stages
//! share the 128-byte push range and descriptor sets. Only copy integer
//! expressions of push constants and unconditional read-only table loads.
//! A clipped triangle or a skipped sample can warm an extra slot, just like
//! the existing vertex marks. No pixel that ran can lose its mark.
use super::*;
use crate::spirv::words::{op, push};

const PUSH: u32 = 9;

struct Module<'a> {
    def: Vec<(u16, &'a [u32], usize)>,
    sets: HashMap<u32, u32>,
    bindings: HashMap<u32, u32>,
    readonly: Vec<u32>,
    marks: Vec<usize>,
    first_branch: usize,
    start: usize,
    uint: u32,
    boolean: u32,
}

impl<'a> Module<'a> {
    fn parse(w: &'a [u32], model: u32) -> Option<Self> {
        let bound = *w.get(3)? as usize;
        if bound == 0 || bound > w.len() || w[0] != 0x07230203 {
            return None;
        }
        let mut m = Self {
            def: vec![(0, &[][..], 0); bound],
            sets: HashMap::new(),
            bindings: HashMap::new(),
            readonly: vec![],
            marks: vec![],
            first_branch: w.len(),
            start: 0,
            uint: 0,
            boolean: 0,
        };
        let mut at = 5;
        let mut entry = None;
        let mut locals = false;
        while at < w.len() {
            let end = at + (w[at] >> 16) as usize;
            let o = w.get(at + 1..end)?;
            let code = w[at] as u16;
            if locals && code != op::VARIABLE {
                m.start = at;
                locals = false;
            }
            match code {
                op::ENTRY_POINT if o.first() == Some(&model) && entry.is_none() => entry = Some(*o.get(1)?),
                op::ENTRY_POINT | op::FUNCTION_CALL | 63 | 64 | 228..=240 | 242 | 318 | 319 | 5614 | 5615 | 6035
                    if model == MODEL_FRAGMENT =>
                {
                    return None;
                }
                op::EXECUTION_MODE if o.get(1) == Some(&MODE_EARLY_AND_LATE) => return None,
                op::FUNCTION if entry != Some(*o.get(1)?) => return None,
                op::LABEL if m.start == 0 => locals = true,
                op::BRANCH_CONDITIONAL | 251 | OP_KILL | OP_DEMOTE | OP_TERMINATE_INVOCATION => {
                    m.first_branch = m.first_branch.min(at)
                }
                op::DECORATE => match o {
                    &[id, DEC_DESCRIPTOR_SET, set] => {
                        m.sets.insert(id, set);
                    }
                    &[id, DEC_BINDING, b] => {
                        m.bindings.insert(id, b);
                    }
                    &[id, 24] => m.readonly.push(id),
                    _ => {}
                },
                op::TYPE_INT if o.get(1..) == Some(&[32, 0][..]) => m.uint = o[0],
                op::TYPE_BOOL => m.boolean = *o.first()?,
                op::ATOMIC_OR => m.marks.push(at),
                _ => {}
            }
            let id = match code {
                op::TYPE_ARRAY | op::TYPE_RUNTIME_ARRAY | op::TYPE_STRUCT | op::TYPE_POINTER => o.first(),
                op::CONSTANT
                | op::VARIABLE
                | op::ACCESS_CHAIN
                | op::LOAD
                | op::I_ADD
                | op::SHIFT_LEFT_LOGICAL
                | op::SHIFT_RIGHT_LOGICAL
                | op::BITWISE_AND
                | op::ATOMIC_OR => o.get(1),
                _ => None,
            };
            if let Some(&id) = id {
                *m.def.get_mut(id as usize)? = (code, o, at);
            }
            at = end;
        }
        (m.start != 0 && m.uint != 0 && entry.is_some()).then_some(m)
    }

    fn args(&self, id: u32, code: u16) -> Option<&[u32]> {
        let &(op, args, _) = self.def.get(id as usize)?;
        (op == code).then_some(args)
    }

    fn find(&self, code: u16, tail: &[u32]) -> Option<u32> {
        let i = self.def.iter().position(|&(op, o, _)| op == code && o[1..] == *tail)?;
        Some(i as u32)
    }

    fn constant(&self, id: u32) -> Option<u32> {
        match self.args(id, op::CONSTANT)? {
            &[ty, _, n] if ty == self.uint => Some(n),
            _ => None,
        }
    }

    fn binding(&self, id: u32, set: u32, binding: u32) -> bool {
        self.sets.get(&id) == Some(&set) && self.bindings.get(&id) == Some(&binding)
    }

    fn buffer(&self, set: u32, binding: u32) -> Option<u32> {
        self.def.iter().find_map(|&(code, o, _)| {
            if code != op::VARIABLE {
                return None;
            }
            let &[ty, id, SC_STORAGE_BUFFER] = o else { return None };
            if !self.binding(id, set, binding) {
                return None;
            }
            let mut block = *self.args(ty, op::TYPE_POINTER)?.get(2)?;
            if set == 1 {
                if !self.readonly.contains(&id) {
                    return None;
                }
                block = *self.args(block, op::TYPE_RUNTIME_ARRAY)?.get(1)?;
            }
            let &[_, array] = self.args(block, op::TYPE_STRUCT)? else {
                return None;
            };
            (self.args(array, op::TYPE_RUNTIME_ARRAY)?.get(1) == Some(&self.uint)).then_some(id)
        })
    }

    fn push_block(&self) -> Option<(u32, usize)> {
        let &(op::VARIABLE, &[ty, id, PUSH], _) = self
            .def
            .iter()
            .find(|&&(op, o, _)| op == op::VARIABLE && o.get(2) == Some(&PUSH))?
        else {
            return None;
        };
        let block = *self.args(ty, op::TYPE_POINTER)?.get(2)?;
        let &[_, arr] = self.args(block, op::TYPE_STRUCT)? else {
            return None;
        };
        let &[_, elem, count] = self.args(arr, op::TYPE_ARRAY)? else {
            return None;
        };
        (elem == self.uint && self.constant(count)? <= 32).then_some((id, self.def[arr as usize].2))
    }
}

// Build a fresh prefix before changing either stage. Only the translator's
// scalar read form is supported. In particular there is no path from a
// varying, writable buffer, conditional buffer load or physical pointer.
struct Prefix {
    next: u32,
    decl: Vec<u32>,
    body: Vec<u32>,
    ids: HashMap<u32, u32>,
    uint: u32,
    pc_ptr: u32,
    sb_ptr: u32,
}

impl Prefix {
    fn id(&mut self) -> u32 {
        let id = self.next;
        self.next += 1;
        id
    }
    fn value(&mut self, code: u16, ty: u32, args: &[u32]) -> u32 {
        let id = self.id();
        push(&mut self.body, code, &[&[ty, id][..], args].concat());
        id
    }

    fn copy(&mut self, ps: &Module, id: u32, depth: u32) -> Option<u32> {
        if depth > 32 {
            return None;
        }
        if let Some(&v) = self.ids.get(&id) {
            return Some(v);
        }
        let &(code, o, at) = ps.def.get(id as usize)?;
        let v = match (code, o) {
            (op::CONSTANT, &[ty, _, n]) if ty == ps.uint => {
                let v = self.id();
                push(&mut self.decl, op::CONSTANT, &[self.uint, v, n]);
                v
            }
            (op::I_ADD | op::BITWISE_AND | op::SHIFT_RIGHT_LOGICAL | op::SHIFT_LEFT_LOGICAL, &[ty, _, a, b])
                if ty == ps.uint =>
            {
                let x = self.copy(ps, a, depth + 1)?;
                let y = self.copy(ps, b, depth + 1)?;
                self.value(code, self.uint, &[x, y])
            }
            (op::LOAD, &[ty, _, p]) if ty == ps.uint => {
                let a = ps.args(p, op::ACCESS_CHAIN)?;
                let ptr = match a {
                    &[_, _, base, z, k]
                        if ps.args(base, op::VARIABLE)?.get(2) == Some(&PUSH)
                            && ps.constant(z)? == 0
                            && ps.constant(k)? < 32 =>
                    {
                        self.pc_ptr
                    }
                    &[_, _, base, _, z, _]
                        if at < ps.first_branch && ps.binding(base, 1, 0) && ps.constant(z)? == 0 =>
                    {
                        self.sb_ptr
                    }
                    _ => return None,
                };
                let args = a[2..]
                    .iter()
                    .map(|&x| self.copy(ps, x, depth + 1))
                    .collect::<Option<Vec<_>>>()?;
                let address = self.value(op::ACCESS_CHAIN, ptr, &args);
                self.value(op::LOAD, self.uint, &[address])
            }
            _ => return None,
        };
        self.ids.insert(id, v);
        Some(v)
    }

    fn begin_if(&mut self, cond: u32) -> u32 {
        let yes = self.id();
        let end = self.id();
        push(&mut self.body, op::SELECTION_MERGE, &[end, 0]);
        push(&mut self.body, op::BRANCH_CONDITIONAL, &[cond, yes, end]);
        push(&mut self.body, op::LABEL, &[yes]);
        end
    }

    fn end_if(&mut self, end: u32) {
        push(&mut self.body, op::BRANCH, &[end]);
        push(&mut self.body, op::LABEL, &[end]);
    }
}

pub(crate) fn apply(vs: &mut Vec<u32>, ps: &mut Vec<u32>) -> Option<()> {
    if !only_kill(ps) {
        return None;
    }
    let p = Module::parse(ps, MODEL_FRAGMENT)?;
    let v = Module::parse(vs, 0)?;
    if p.marks.is_empty() || v.boolean == 0 || v.marks.is_empty() {
        return None;
    }
    let usage = p.buffer(0, crate::spirv::lower::BINDING_USAGE)?;
    let bits = v.buffer(0, crate::spirv::lower::BINDING_USAGE)?;
    let (pc, array) = v.push_block()?;
    let u = v.uint;
    let mut b = Prefix {
        next: vs[3],
        decl: vec![],
        body: vec![],
        ids: HashMap::from([(p.push_block()?.0, pc), (p.buffer(1, 0)?, v.buffer(1, 0)?)]),
        uint: u,
        pc_ptr: v.find(op::TYPE_POINTER, &[PUSH, u])?,
        sb_ptr: v.find(op::TYPE_POINTER, &[SC_STORAGE_BUFFER, u])?,
    };
    let count = b.id();
    let label = b.id();
    let length = b.value(op::ARRAY_LENGTH, u, &[bits, 0]);
    let mut marks = Vec::new();
    for &i in &p.marks {
        let &[ty, result, ptr, scope, sem, mask] = ps.get(i + 1..i + (ps[i] >> 16) as usize)? else {
            return None;
        };
        if ty != p.uint
            || p.constant(scope)? != 1
            || p.constant(sem)? != 0
            || ps[i + 7..].contains(&result)
            || ps[5..i].contains(&result)
        {
            return None;
        }
        let &[_, _, base, zero, word] = p.args(ptr, op::ACCESS_CHAIN)? else {
            return None;
        };
        if base != usage || p.constant(zero)? != 0 {
            return None;
        }
        let z = b.copy(&p, zero, 0)?;
        let scope = b.copy(&p, scope, 0)?;
        let word = b.copy(&p, word, 0)?;
        let mask = b.copy(&p, mask, 0)?;
        let valid = b.value(op::U_LESS_THAN, v.boolean, &[word, length]);
        let outer = b.begin_if(valid);
        let a = b.value(op::ACCESS_CHAIN, b.sb_ptr, &[bits, z, word]);
        let old = b.value(op::LOAD, u, &[a]);
        let bit = b.value(op::BITWISE_AND, u, &[old, mask]);
        let cold = b.value(op::I_EQUAL, v.boolean, &[bit, z]);
        let inner = b.begin_if(cold);
        b.value(op::ATOMIC_OR, u, &[a, scope, z, mask]);
        b.end_if(inner);
        b.end_if(outer);
        marks.push(i);
    }
    // Keep the original first label as predecessor of any later Phi.
    let mut fun = 5;
    while fun < v.start && vs[fun] as u16 != op::FUNCTION {
        fun += (vs[fun] >> 16) as usize;
    }
    let first = fun + (vs[fun] >> 16) as usize;
    if first + 2 > v.start || vs[first] != (2 << 16) | u32::from(op::LABEL) || array + 4 > fun {
        return None;
    }
    let old = vs[first + 1];
    let start = v.start;
    push(&mut b.body, op::BRANCH, &[old]);
    push(&mut b.body, op::LABEL, &[old]);
    vs[3] = b.next;
    vs[first + 1] = label;
    vs.splice(start..start, b.body);
    vs.splice(fun..fun, b.decl);
    vs[array + 3] = count;
    vs.splice(array..array, [(4 << 16) | u32::from(op::CONSTANT), u, count, 32]);
    for i in marks.into_iter().rev() {
        ps.drain(i..i + 7);
    }
    Some(())
}

/// Result of `apply_v2`, telling pipeline creation how to combine with Early-Z
/// and `direct_marks`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HoistOutcome {
    /// Every mark in an `only_kill` PS moved to VS (driver can run Early-Z).
    FullKill,
    /// Every mark in a non-kill PS moved to VS (keep EarlyFragmentTests / DepthBound).
    FullOther,
    /// At least one draw-uniform mark moved to VS; dynamic marks remain in PS.
    Partial,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ExprKey {
    Const(u32),
    Bin(u16, u32, u32),
    LoadPc(u32),
    LoadS1B0(u32, u32),
}

struct ModuleV2<'a> {
    def: Vec<(u16, &'a [u32], usize)>,
    sets: HashMap<u32, u32>,
    bindings: HashMap<u32, u32>,
    strides: HashMap<u32, u32>,
    readonly: Vec<u32>,
    marks: Vec<usize>,
    start: usize,
    uint: u32,
    sint: u32,
    boolean: u32,
    ep_at: usize,
    ep_len: usize,
    ann_end: usize,
    fun_at: usize,
}

impl<'a> ModuleV2<'a> {
    fn parse(w: &'a [u32], model: u32) -> Option<Self> {
        let bound = *w.get(3)? as usize;
        if bound == 0 || bound > w.len() || w[0] != 0x07230203 {
            return None;
        }
        let mut m = Self {
            def: vec![(0, &[][..], 0); bound],
            sets: HashMap::new(),
            bindings: HashMap::new(),
            strides: HashMap::new(),
            readonly: vec![],
            marks: vec![],
            start: 0,
            uint: 0,
            sint: 0,
            boolean: 0,
            ep_at: 0,
            ep_len: 0,
            ann_end: 0,
            fun_at: 0,
        };
        let mut at = 5;
        let mut entry = None;
        let mut locals = false;
        let mut first_type_at = 0usize;
        while at < w.len() {
            let wc = (w[at] >> 16) as usize;
            if wc == 0 {
                return None;
            }
            let end = at + wc;
            let o = w.get(at + 1..end)?;
            let code = w[at] as u16;
            if locals && code != op::VARIABLE {
                m.start = at;
                locals = false;
            }
            match code {
                op::ENTRY_POINT if o.first() == Some(&model) && entry.is_none() => {
                    entry = Some(*o.get(1)?);
                    m.ep_at = at;
                    m.ep_len = wc;
                }
                op::ENTRY_POINT | op::FUNCTION_CALL if model == MODEL_FRAGMENT => return None,
                op::EXECUTION_MODE if o.get(1) == Some(&MODE_EARLY_AND_LATE) => return None,
                op::FUNCTION => {
                    if m.fun_at == 0 {
                        m.fun_at = at;
                    }
                    if entry != Some(*o.get(1)?) {
                        return None;
                    }
                }
                op::LABEL if m.start == 0 => locals = true,
                op::DECORATE => {
                    m.ann_end = end;
                    match o {
                        &[id, DEC_DESCRIPTOR_SET, set] => {
                            m.sets.insert(id, set);
                        }
                        &[id, DEC_BINDING, b] => {
                            m.bindings.insert(id, b);
                        }
                        &[id, 6, stride] => {
                            m.strides.insert(id, stride);
                        }
                        &[id, 24] => m.readonly.push(id),
                        _ => {}
                    }
                }
                op::MEMBER_DECORATE | 73 | 74 | 75 => {
                    m.ann_end = end;
                }
                op::TYPE_INT => {
                    if first_type_at == 0 {
                        first_type_at = at;
                    }
                    match o.get(1..) {
                        Some(&[32, 0]) => m.uint = o[0],
                        Some(&[32, 1]) => m.sint = o[0],
                        _ => {}
                    }
                }
                op::TYPE_BOOL => {
                    if first_type_at == 0 {
                        first_type_at = at;
                    }
                    m.boolean = *o.first()?;
                }
                op::TYPE_VOID | op::TYPE_FLOAT | op::TYPE_VECTOR | op::TYPE_ARRAY
                | op::TYPE_RUNTIME_ARRAY | op::TYPE_STRUCT | op::TYPE_POINTER | op::TYPE_FUNCTION
                    if first_type_at == 0 =>
                {
                    first_type_at = at;
                }
                op::ATOMIC_OR => m.marks.push(at),
                _ => {}
            }
            let id = match code {
                op::TYPE_VECTOR
                | op::TYPE_ARRAY
                | op::TYPE_RUNTIME_ARRAY
                | op::TYPE_STRUCT
                | op::TYPE_POINTER => o.first(),
                op::CONSTANT
                | op::VARIABLE
                | op::ACCESS_CHAIN
                | op::LOAD
                | op::COMPOSITE_EXTRACT
                | op::BITCAST
                | OP_COPY_OBJECT
                | op::I_ADD
                | op::I_SUB
                | op::I_MUL
                | op::SHIFT_LEFT_LOGICAL
                | op::SHIFT_RIGHT_LOGICAL
                | op::BITWISE_AND
                | op::BITWISE_OR
                | op::BITWISE_XOR
                | op::ATOMIC_OR => o.get(1),
                _ => None,
            };
            if let Some(&id) = id {
                *m.def.get_mut(id as usize)? = (code, o, at);
            }
            at = end;
        }
        if m.ann_end == 0 {
            m.ann_end = first_type_at;
        }
        (m.start != 0 && m.uint != 0 && entry.is_some() && m.fun_at != 0).then_some(m)
    }

    fn args(&self, id: u32, code: u16) -> Option<&[u32]> {
        let &(op, args, _) = self.def.get(id as usize)?;
        (op == code).then_some(args)
    }

    fn find(&self, code: u16, tail: &[u32]) -> Option<u32> {
        let i = self.def.iter().position(|&(op, o, _)| op == code && o[1..] == *tail)?;
        Some(i as u32)
    }

    fn constant(&self, id: u32) -> Option<u32> {
        match self.args(id, op::CONSTANT)? {
            &[ty, _, n] if ty == self.uint || (self.sint != 0 && ty == self.sint) => Some(n),
            _ => None,
        }
    }

    fn is_u32_or_i32(&self, ty: u32) -> bool {
        ty == self.uint || (self.sint != 0 && ty == self.sint)
    }

    fn binding(&self, id: u32, set: u32, binding: u32) -> bool {
        self.sets.get(&id) == Some(&set) && self.bindings.get(&id) == Some(&binding)
    }

    fn buffer(&self, set: u32, binding: u32) -> Option<u32> {
        self.def.iter().find_map(|&(code, o, _)| {
            if code != op::VARIABLE {
                return None;
            }
            let &[ty, id, SC_STORAGE_BUFFER] = o else { return None };
            if !self.binding(id, set, binding) {
                return None;
            }
            let mut block = *self.args(ty, op::TYPE_POINTER)?.get(2)?;
            if set == 1 {
                if !self.readonly.contains(&id) {
                    return None;
                }
                block = *self.args(block, op::TYPE_RUNTIME_ARRAY)?.get(1)?;
            }
            let &[_, array] = self.args(block, op::TYPE_STRUCT)? else {
                return None;
            };
            (self.args(array, op::TYPE_RUNTIME_ARRAY)?.get(1) == Some(&self.uint)).then_some(id)
        })
    }

    /// For a read-only `set=1, binding=0` StorageBuffer variable, return
    /// `(vec_components, array_stride_bytes)` if its inner element is `u32` or
    /// `uvec2`/`uvec3`/`uvec4` with stride 4, 8, or 16.
    fn s1b0_layout(&self, id: u32) -> Option<(u32, u32)> {
        let &[ty, _, SC_STORAGE_BUFFER] = self.args(id, op::VARIABLE)? else {
            return None;
        };
        if !self.binding(id, 1, 0) || !self.readonly.contains(&id) {
            return None;
        }
        let outer = *self.args(ty, op::TYPE_POINTER)?.get(2)?;
        let block = *self.args(outer, op::TYPE_RUNTIME_ARRAY)?.get(1)?;
        let &[_, array] = self.args(block, op::TYPE_STRUCT)? else {
            return None;
        };
        let elem = *self.args(array, op::TYPE_RUNTIME_ARRAY)?.get(1)?;
        let stride = self.strides.get(&array).copied().unwrap_or(4);
        if !matches!(stride, 4 | 8 | 16) {
            return None;
        }
        if elem == self.uint {
            (stride == 4).then_some((1, 4))
        } else if let Some(&[_, comp_ty, count]) = self.args(elem, op::TYPE_VECTOR) {
            (comp_ty == self.uint && (2..=4).contains(&count)).then_some((count, stride))
        } else {
            None
        }
    }

    fn push_block(&self) -> Option<(u32, usize)> {
        let &(op::VARIABLE, &[ty, id, PUSH], _) = self
            .def
            .iter()
            .find(|&&(op, o, _)| op == op::VARIABLE && o.get(2) == Some(&PUSH))?
        else {
            return None;
        };
        let block = *self.args(ty, op::TYPE_POINTER)?.get(2)?;
        let &[_, arr] = self.args(block, op::TYPE_STRUCT)? else {
            return None;
        };
        let &[_, elem, count] = self.args(arr, op::TYPE_ARRAY)? else {
            return None;
        };
        (elem == self.uint && self.constant(count)? <= 32).then_some((id, self.def[arr as usize].2))
    }

    fn can_copy_v2(&self, id: u32, depth: u32) -> bool {
        if depth > 32 {
            return false;
        }
        let Some(&(code, o, _)) = self.def.get(id as usize) else {
            return false;
        };
        match (code, o) {
            (op::CONSTANT, &[ty, _, _]) => self.is_u32_or_i32(ty),
            (
                op::I_ADD
                | op::I_SUB
                | op::I_MUL
                | op::BITWISE_AND
                | op::BITWISE_OR
                | op::BITWISE_XOR
                | op::SHIFT_RIGHT_LOGICAL
                | op::SHIFT_LEFT_LOGICAL,
                &[ty, _, a, b],
            ) if self.is_u32_or_i32(ty) => {
                self.can_copy_v2(a, depth + 1) && self.can_copy_v2(b, depth + 1)
            }
            (OP_COPY_OBJECT | op::BITCAST, &[ty, _, src]) if self.is_u32_or_i32(ty) => {
                self.can_copy_v2(src, depth + 1)
            }
            (op::COMPOSITE_EXTRACT, &[ty, _, vec_id, comp]) if self.is_u32_or_i32(ty) => {
                let Some(&[_, _, p]) = self.args(vec_id, op::LOAD) else {
                    return false;
                };
                let Some(&[_, _, base, tbl, z, idx]) = self.args(p, op::ACCESS_CHAIN) else {
                    return false;
                };
                let Some((comps, _)) = self.s1b0_layout(base) else {
                    return false;
                };
                comp < comps
                    && self.constant(z) == Some(0)
                    && self.can_copy_v2(tbl, depth + 1)
                    && self.can_copy_v2(idx, depth + 1)
            }
            (op::LOAD, &[ty, _, p]) if self.is_u32_or_i32(ty) => {
                let Some(a) = self.args(p, op::ACCESS_CHAIN) else {
                    return false;
                };
                match a {
                    &[_, _, base, z, k] => {
                        self.args(base, op::VARIABLE).and_then(|v| v.get(2)) == Some(&PUSH)
                            && self.constant(z) == Some(0)
                            && self.constant(k).is_some_and(|n| n < 32)
                    }
                    &[_, _, base, tbl, z, idx] => {
                        self.s1b0_layout(base) == Some((1, 4))
                            && self.constant(z) == Some(0)
                            && self.can_copy_v2(tbl, depth + 1)
                            && self.can_copy_v2(idx, depth + 1)
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }
}

struct PrefixV2 {
    next: u32,
    decs: Vec<u32>,
    decl: Vec<u32>,
    body: Vec<u32>,
    ids: HashMap<u32, u32>,
    cse: HashMap<ExprKey, u32>,
    uint: u32,
    boolean: u32,
    pc: u32,
    pc_ptr: u32,
    s1b0: u32,
    sb_ptr: u32,
}

impl PrefixV2 {
    fn id(&mut self) -> u32 {
        let id = self.next;
        self.next += 1;
        id
    }

    fn value(&mut self, code: u16, ty: u32, args: &[u32]) -> u32 {
        let id = self.id();
        push(&mut self.body, code, &[&[ty, id][..], args].concat());
        id
    }

    fn konst(&mut self, n: u32) -> u32 {
        if let Some(&id) = self.cse.get(&ExprKey::Const(n)) {
            return id;
        }
        let id = self.id();
        push(&mut self.decl, op::CONSTANT, &[self.uint, id, n]);
        self.cse.insert(ExprKey::Const(n), id);
        id
    }

    fn bin(&mut self, code: u16, x: u32, y: u32) -> u32 {
        let key = ExprKey::Bin(code, x, y);
        if let Some(&id) = self.cse.get(&key) {
            return id;
        }
        let id = self.value(code, self.uint, &[x, y]);
        self.cse.insert(key, id);
        id
    }

    fn load_pc(&mut self, k: u32) -> u32 {
        let key = ExprKey::LoadPc(k);
        if let Some(&id) = self.cse.get(&key) {
            return id;
        }
        let z = self.konst(0);
        let ki = self.konst(k);
        let addr = self.value(op::ACCESS_CHAIN, self.pc_ptr, &[self.pc, z, ki]);
        let val = self.value(op::LOAD, self.uint, &[addr]);
        self.cse.insert(key, val);
        val
    }

    fn load_s1b0(&mut self, tbl: u32, word_idx: u32) -> u32 {
        let key = ExprKey::LoadS1B0(tbl, word_idx);
        if let Some(&id) = self.cse.get(&key) {
            return id;
        }
        let z = self.konst(0);
        let addr = self.value(op::ACCESS_CHAIN, self.sb_ptr, &[self.s1b0, tbl, z, word_idx]);
        let val = self.value(op::LOAD, self.uint, &[addr]);
        self.cse.insert(key, val);
        val
    }

    fn copy(&mut self, ps: &ModuleV2, id: u32, depth: u32) -> Option<u32> {
        if depth > 32 {
            return None;
        }
        if let Some(&v) = self.ids.get(&id) {
            return Some(v);
        }
        let &(code, o, _) = ps.def.get(id as usize)?;
        let v = match (code, o) {
            (op::CONSTANT, &[ty, _, n]) if ps.is_u32_or_i32(ty) => self.konst(n),
            (
                op::I_ADD
                | op::I_SUB
                | op::I_MUL
                | op::BITWISE_AND
                | op::BITWISE_OR
                | op::BITWISE_XOR
                | op::SHIFT_RIGHT_LOGICAL
                | op::SHIFT_LEFT_LOGICAL,
                &[ty, _, a, b],
            ) if ps.is_u32_or_i32(ty) => {
                let x = self.copy(ps, a, depth + 1)?;
                let y = self.copy(ps, b, depth + 1)?;
                self.bin(code, x, y)
            }
            (OP_COPY_OBJECT | op::BITCAST, &[ty, _, src]) if ps.is_u32_or_i32(ty) => {
                self.copy(ps, src, depth + 1)?
            }
            (op::COMPOSITE_EXTRACT, &[ty, _, vec_id, comp]) if ps.is_u32_or_i32(ty) => {
                let &[_, _, p] = ps.args(vec_id, op::LOAD)? else { return None };
                let &[_, _, base, tbl, z, idx] = ps.args(p, op::ACCESS_CHAIN)? else { return None };
                let (comps, stride) = ps.s1b0_layout(base)?;
                if comp >= comps || ps.constant(z)? != 0 {
                    return None;
                }
                let t = self.copy(ps, tbl, depth + 1)?;
                let mut wi = self.copy(ps, idx, depth + 1)?;
                let shift = match stride {
                    4 => 0,
                    8 => 1,
                    16 => 2,
                    _ => return None,
                };
                if shift > 0 {
                    let s = self.konst(shift);
                    wi = self.bin(op::SHIFT_LEFT_LOGICAL, wi, s);
                }
                if comp > 0 {
                    let c = self.konst(comp);
                    wi = self.bin(op::I_ADD, wi, c);
                }
                self.load_s1b0(t, wi)
            }
            (op::LOAD, &[ty, _, p]) if ps.is_u32_or_i32(ty) => {
                let a = ps.args(p, op::ACCESS_CHAIN)?;
                match a {
                    &[_, _, base, z, k]
                        if ps.args(base, op::VARIABLE)?.get(2) == Some(&PUSH)
                            && ps.constant(z)? == 0 =>
                    {
                        let kn = ps.constant(k)?;
                        if kn >= 32 {
                            return None;
                        }
                        self.load_pc(kn)
                    }
                    &[_, _, base, tbl, z, idx]
                        if ps.s1b0_layout(base) == Some((1, 4)) && ps.constant(z)? == 0 =>
                    {
                        let t = self.copy(ps, tbl, depth + 1)?;
                        let wi = self.copy(ps, idx, depth + 1)?;
                        self.load_s1b0(t, wi)
                    }
                    _ => return None,
                }
            }
            _ => return None,
        };
        self.ids.insert(id, v);
        Some(v)
    }

    fn begin_if(&mut self, cond: u32) -> u32 {
        let yes = self.id();
        let end = self.id();
        push(&mut self.body, op::SELECTION_MERGE, &[end, 0]);
        push(&mut self.body, op::BRANCH_CONDITIONAL, &[cond, yes, end]);
        push(&mut self.body, op::LABEL, &[yes]);
        end
    }

    fn end_if(&mut self, end: u32) {
        push(&mut self.body, op::BRANCH, &[end]);
        push(&mut self.body, op::LABEL, &[end]);
    }
}

/// Expanded vertex-mark hoisting (`OLDWOLF_PS_VERTEX_USAGE_V2=1`):
/// - Hoists draw-uniform `S1B0` marks even past PS branches (set 1 is clamped
///   by `buffer_views::bound` and range-checked by hardware).
/// - Supports `OpCompositeExtract` from `uvec2`/`uvec4` `S1B0` loads using the
///   exact `ArrayStride` decoration.
/// - Injects `BINDING_USAGE` (`set=0, binding=6`) into VS when absent.
/// - Deduplicates hoisted `(word, mask)` expressions in VS via value numbering.
/// - Neutralizes the dead `OpLoad(BINDING_USAGE)` + `AllEqual`/`Elect` shell
///   in PS and drains the hoisted `OpAtomicOr`.
/// - Supports both full-hoist (`FullKill` / `FullOther`) and `Partial` hoist.
pub(crate) fn apply_v2(vs: &mut Vec<u32>, ps: &mut Vec<u32>) -> Option<HoistOutcome> {
    let was_only_kill = only_kill(ps);
    let p = ModuleV2::parse(ps, MODEL_FRAGMENT)?;
    let v = ModuleV2::parse(vs, 0)?;
    if p.marks.is_empty() {
        return None;
    }
    let usage = p.buffer(0, crate::spirv::lower::BINDING_USAGE)?;
    let s1b0_vs = v.buffer(1, 0)?;
    let (pc, array) = v.push_block()?;
    let _ = p.push_block()?;
    let u = v.uint;

    // Pre-scan which marks in PS are hoistable (must target `usage`, unused result, pure uniform expr).
    let mut ps_uses = vec![0u32; ps[3] as usize];
    for &word in &ps[5..] {
        if let Some(n) = ps_uses.get_mut(word as usize) {
            *n += 1;
        }
    }
    let mut usage_marks = 0usize;
    let mut hoist_sites: Vec<(usize, u32, u32, u32, u32)> = Vec::new(); // (atomic_at, zero, scope, word, mask)
    for &i in &p.marks {
        let &[ty, result, ptr, scope, sem, mask] = ps.get(i + 1..i + (ps[i] >> 16) as usize)? else {
            continue;
        };
        let Some(&[_, _, base, zero, word]) = p.args(ptr, op::ACCESS_CHAIN) else {
            continue;
        };
        if base != usage {
            continue;
        }
        usage_marks += 1;
        if ty != p.uint
            || p.constant(scope) != Some(1)
            || p.constant(sem) != Some(0)
            || p.constant(zero) != Some(0)
            || ps_uses.get(result as usize) != Some(&1)
        {
            continue;
        }
        if p.can_copy_v2(word, 0) && p.can_copy_v2(mask, 0) {
            hoist_sites.push((i, zero, scope, word, mask));
        }
    }
    if hoist_sites.is_empty() || usage_marks == 0 {
        return None;
    }

    let mut b = PrefixV2 {
        next: vs[3],
        decs: vec![],
        decl: vec![],
        body: vec![],
        ids: HashMap::new(),
        cse: HashMap::new(),
        uint: u,
        boolean: v.boolean,
        pc,
        pc_ptr: v.find(op::TYPE_POINTER, &[PUSH, u]).unwrap_or(0),
        s1b0: s1b0_vs,
        sb_ptr: v.find(op::TYPE_POINTER, &[SC_STORAGE_BUFFER, u]).unwrap_or(0),
    };
    if b.boolean == 0 {
        b.boolean = b.id();
        push(&mut b.decl, op::TYPE_BOOL, &[b.boolean]);
    }
    if b.pc_ptr == 0 {
        b.pc_ptr = b.id();
        push(&mut b.decl, op::TYPE_POINTER, &[b.pc_ptr, PUSH, u]);
    }
    if b.sb_ptr == 0 {
        b.sb_ptr = b.id();
        push(&mut b.decl, op::TYPE_POINTER, &[b.sb_ptr, SC_STORAGE_BUFFER, u]);
    }

    let mut injected_usage = 0u32;
    let bits = match v.buffer(0, crate::spirv::lower::BINDING_USAGE) {
        Some(existing) => existing,
        None => {
            let ra = b.id();
            let st = b.id();
            let ptr_st = b.id();
            let var = b.id();
            push(&mut b.decs, op::DECORATE, &[ra, 6, 4]);
            push(&mut b.decs, op::DECORATE, &[st, 2]);
            push(&mut b.decs, op::MEMBER_DECORATE, &[st, 0, 35, 0]);
            push(&mut b.decs, op::DECORATE, &[var, DEC_DESCRIPTOR_SET, 0]);
            push(&mut b.decs, op::DECORATE, &[var, DEC_BINDING, crate::spirv::lower::BINDING_USAGE]);
            push(&mut b.decl, op::TYPE_RUNTIME_ARRAY, &[ra, u]);
            push(&mut b.decl, op::TYPE_STRUCT, &[st, ra]);
            push(&mut b.decl, op::TYPE_POINTER, &[ptr_st, SC_STORAGE_BUFFER, st]);
            push(&mut b.decl, op::VARIABLE, &[ptr_st, var, SC_STORAGE_BUFFER]);
            injected_usage = var;
            var
        }
    };

    let count = b.id();
    let label = b.id();
    let length = b.value(op::ARRAY_LENGTH, u, &[bits, 0]);
    let mut emitted_marks: std::collections::HashSet<(u32, u32)> = std::collections::HashSet::new();
    let mut hoisted_atomics: Vec<usize> = Vec::with_capacity(hoist_sites.len());

    for &(i, zero, scope, word, mask) in &hoist_sites {
        let z = b.copy(&p, zero, 0)?;
        let sc = b.copy(&p, scope, 0)?;
        let w_id = b.copy(&p, word, 0)?;
        let m_id = b.copy(&p, mask, 0)?;
        if emitted_marks.insert((w_id, m_id)) {
            let valid = b.value(op::U_LESS_THAN, b.boolean, &[w_id, length]);
            let outer = b.begin_if(valid);
            let a = b.value(op::ACCESS_CHAIN, b.sb_ptr, &[bits, z, w_id]);
            let old = b.value(op::LOAD, u, &[a]);
            let bit = b.value(op::BITWISE_AND, u, &[old, m_id]);
            let cold = b.value(op::I_EQUAL, b.boolean, &[bit, z]);
            let inner = b.begin_if(cold);
            b.value(op::ATOMIC_OR, u, &[a, sc, z, m_id]);
            b.end_if(inner);
            b.end_if(outer);
        }
        hoisted_atomics.push(i);
    }

    // Verify strict section ordering before mutating `vs` or `ps`.
    let fun = v.fun_at;
    let first = fun + (vs[fun] >> 16) as usize;
    if first + 2 > v.start
        || vs[first] != (2 << 16) | u32::from(op::LABEL)
        || array + 4 > fun
        || v.ann_end > array
        || v.ep_at + v.ep_len > v.ann_end
    {
        return None;
    }

    let old_lbl = vs[first + 1];
    let start = v.start;
    let ann_end = v.ann_end;
    let ep_at = v.ep_at;
    let ep_end = ep_at + v.ep_len;

    // 1. Mutate VS (strictly from highest offset to lowest so indices never shift!).
    push(&mut b.body, op::BRANCH, &[old_lbl]);
    push(&mut b.body, op::LABEL, &[old_lbl]);
    vs[3] = b.next;
    vs[first + 1] = label;
    vs.splice(start..start, b.body);
    vs.splice(fun..fun, b.decl);
    vs[array + 3] = count;
    vs.splice(array..array, [(4 << 16) | u32::from(op::CONSTANT), u, count, 32]);
    if !b.decs.is_empty() {
        vs.splice(ann_end..ann_end, b.decs);
    }
    if injected_usage != 0 {
        // SPIR-V 1.4+ requires StorageBuffer globals in OpEntryPoint interface.
        if vs[1] >= 0x0001_0400 {
            vs[ep_at] += 1 << 16;
            vs.insert(ep_end, injected_usage);
        }
    }

    // 2. Neutralize the dead probe shell in PS for every hoisted mark (in-place,
    //    0-word delta) and then drain the 7-word OpAtomicOr instructions in reverse.
    let total_ps_marks = p.marks.len();
    let hoisted_set: std::collections::HashSet<usize> = hoisted_atomics.iter().copied().collect();
    let mut shells: Vec<(usize, super::direct_marks::MatchedMark)> = Vec::new();
    let mut cur = 5;
    while cur < ps.len() {
        let wc = (ps[cur] >> 16) as usize;
        let code = ps[cur] as u16;
        if code == op::ACCESS_CHAIN
            && let Some(&[_, _, base, zero, _]) = ps.get(cur + 1..cur + wc)
            && base == usage
            && p.constant(zero) == Some(0)
            && let Some(m) = super::direct_marks::probe_offsets(&ps[cur..], &ps_uses, zero)
            && hoisted_set.contains(&(cur + m.atomic_off))
        {
            shells.push((cur, m));
        }
        cur += wc.max(1);
    }
    drop(p);
    for (base, m) in &shells {
        super::direct_marks::neutralize_shell(ps, *base, m);
    }
    hoisted_atomics.sort_unstable();
    for i in hoisted_atomics.iter().rev().copied() {
        ps.drain(i..i + 7);
    }

    let all_moved = hoisted_atomics.len() == usage_marks && hoisted_atomics.len() == total_ps_marks;
    if all_moved {
        if was_only_kill {
            Some(HoistOutcome::FullKill)
        } else {
            Some(HoistOutcome::FullOther)
        }
    } else {
        Some(HoistOutcome::Partial)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stage(model: u32, writable: bool, use_result: bool) -> Vec<u32> {
        use crate::spirv::words::{Module as Builder, Type};
        let mut m = Builder::new();
        m.capability(1);
        m.capability(11);
        m.capability(5302);
        m.capability(30);
        let u = m.u32();
        m.ty(Type::Bool);
        let void = m.ty(Type::Void);
        let ft = m.ty(Type::Function(void));
        let zero = m.const_u32(0);
        let one = m.const_u32(1);
        let five = m.const_u32(5);
        let low = m.const_u32(31);
        let len = m.const_u32(if model == 0 { 16 } else { 32 });
        let array = m.declare(op::TYPE_ARRAY, &[u, len]);
        m.decorate(array, &[6, 4]);
        let pc = m.declare(op::TYPE_STRUCT, &[array]);
        m.decorate(pc, &[2]);
        m.member_decorate(pc, 0, &[35, 0]);
        let pc_ty = m.ty(Type::Pointer(PUSH, pc));
        let pc = m.variable(pc_ty, PUSH);
        let pc_ptr = m.ty(Type::Pointer(PUSH, u));
        let block = m.ty_words_struct();
        let bits_ty = m.ty(Type::Pointer(12, block));
        let bits = m.variable(bits_ty, 12);
        let table = m.declare(op::TYPE_RUNTIME_ARRAY, &[block]);
        let table_ty = m.ty(Type::Pointer(12, table));
        let table = m.variable(table_ty, 12);
        let ptr = m.ty(Type::Pointer(12, u));
        for (id, set, binding) in [(table, 1, 0), (bits, 0, 6)] {
            m.decorate(id, &[DEC_DESCRIPTOR_SET, set]);
            m.decorate(id, &[DEC_BINDING, binding]);
        }
        if !writable {
            m.decorate(table, &[24]);
        }
        let f = m.id();
        let l = m.id();
        m.emit(op::FUNCTION, &[void, f, 0, ft]);
        m.label(l);
        let idx = m.const_u32(if model == 0 { 3 } else { 19 });
        let addr = m.value(op::ACCESS_CHAIN, pc_ptr, &[pc, zero, idx]);
        let base = m.value(op::LOAD, u, &[addr]);
        let source = m.value(op::ACCESS_CHAIN, ptr, &[table, base, zero, one]);
        let index = m.value(op::LOAD, u, &[source]);
        let slot = m.value(op::I_ADD, u, &[index, one]);
        let word = m.value(op::SHIFT_RIGHT_LOGICAL, u, &[slot, five]);
        let bit = m.value(op::BITWISE_AND, u, &[slot, low]);
        let mask = m.value(op::SHIFT_LEFT_LOGICAL, u, &[one, bit]);
        let at = m.value(op::ACCESS_CHAIN, ptr, &[bits, zero, word]);
        let old = m.value(op::ATOMIC_OR, u, &[at, one, zero, mask]);
        if use_result {
            m.value(op::I_ADD, u, &[old, one]);
        }
        m.emit(if model == 0 { op::RETURN } else { op::KILL }, &[]);
        m.emit(op::FUNCTION_END, &[]);
        m.entry_point(model, f, "main", &[pc, table, bits]);
        if model == 4 {
            m.execution_mode(f, &[7]);
        }
        m.finish(0, 1)
    }

    #[test]
    fn dynamic_slot_is_marked_by_vertices() {
        let mut vs = stage(0, false, false);
        let mut ps = stage(4, false, false);
        apply(&mut vs, &mut ps).unwrap();
        assert!(only_kill(&ps));
        assert!(Module::parse(&ps, 4).unwrap().marks.is_empty());
        let v = Module::parse(&vs, 0).unwrap();
        assert_eq!(v.marks.len(), 2);
        let at = v.marks[0];
        let a = v.args(vs[at + 3], op::ACCESS_CHAIN).unwrap();
        assert_eq!(a[2], v.buffer(0, 6).unwrap());
        let word = v.args(a[4], op::SHIFT_RIGHT_LOGICAL).unwrap();
        let mask = v.args(vs[at + 6], op::SHIFT_LEFT_LOGICAL).unwrap();
        let bit = v.args(mask[3], op::BITWISE_AND).unwrap();
        assert_eq!(word[2], bit[2]);
        assert_eq!(
            (v.constant(word[3]), v.constant(mask[2]), v.constant(bit[3])),
            (Some(5), Some(1), Some(31))
        );
        let address = |id| v.args(v.args(id, op::LOAD).unwrap()[2], op::ACCESS_CHAIN).unwrap();
        let source = address(v.args(word[2], op::I_ADD).unwrap()[2]);
        assert_eq!(source[2], v.buffer(1, 0).unwrap());
        assert_eq!(v.constant(address(source[3])[4]), Some(19));
        assert_ne!(key_vertex_usage([0; 32]), key([0; 32]));
    }

    #[test]
    fn refuses_unproven_marks_without_partial_changes() {
        let mut other = stage(4, false, false);
        let i = other.windows(2).position(|o| o == [DEC_BINDING, 6]).unwrap();
        other[i + 1] = 7;
        let mut conditional = stage(4, false, false);
        let start = Module::parse(&conditional, 4).unwrap().start;
        conditional.splice(start..start, [(4 << 16) | u32::from(op::BRANCH_CONDITIONAL), 1, 2, 3]);
        for mut ps in [
            other,
            conditional,
            stage(4, true, false),
            stage(4, false, true),
            stage(0, false, false),
            vec![0; 5],
        ] {
            let mut vs = stage(0, false, false);
            let before = (vs.clone(), ps.clone());
            assert!(apply(&mut vs, &mut ps).is_none());
            assert_eq!((vs, ps), before);
        }
    }

    #[test]
    fn demote_keeps_its_execution_modes() {
        let mut ps = stage(4, false, false);
        let kill = ps.len() - 2;
        ps[kill] = (1 << 16) | u32::from(OP_DEMOTE);
        ps.insert(kill + 1, (1 << 16) | u32::from(op::RETURN));
        let mut vs = stage(0, false, false);
        apply(&mut vs, &mut ps).unwrap();
        assert_eq!(analyze(&ps), Verdict::Demote);
        assert!(Module::parse(&ps, 4).unwrap().marks.is_empty());
    }

    /// Pairs of extracted cached stages. No Vulkan device is opened.
    /// V4's packed vectors already use ArrayStride 4, as in spirv::tests.
    #[test]
    #[ignore]
    fn cached_pairs() {
        let dir = std::path::PathBuf::from(std::env::var_os("OW_TEST_PAIRS").unwrap());
        let read = |key: &str| {
            std::fs::read(dir.join(format!("{key}.spv")))
                .unwrap()
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let mut n = 0;
        for line in std::fs::read_to_string(dir.join("pairs.txt")).unwrap().lines() {
            let (a, b) = line.split_once(' ').unwrap();
            let (mut vs, mut ps) = (read(a), read(b));
            let before = (vs.clone(), ps.clone());
            if apply(&mut vs, &mut ps).is_none() {
                assert_eq!(before, (vs, ps));
                continue;
            }
            check_listed(Some(a), b, || true);
            n += 1;
            assert!(Module::parse(&ps, 4).unwrap().marks.is_empty());
            assert_eq!(
                Module::parse(&vs, 0).unwrap().marks.len(),
                Module::parse(&before.0, 0).unwrap().marks.len() + Module::parse(&before.1, 4).unwrap().marks.len()
            );
            for (stage, w) in [("vs", vs), ("ps", ps)] {
                let out = dir.join(format!("{a}-{b}.{stage}.spv"));
                std::fs::write(&out, w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).unwrap();
                assert!(
                    std::process::Command::new("spirv-val")
                        .args(["--target-env", "vulkan1.3", "--skip-block-layout"])
                        .arg(&out)
                        .status()
                        .unwrap()
                        .success(),
                    "{out:?}"
                );
            }
            eprintln!("moved {line}");
        }
        assert!(n > 0);
    }

    #[test]
    fn v2_hoists_opaque_and_kill_and_injects_usage() {
        // 1. Kill shader -> FullKill
        let mut vs = stage(0, false, false);
        let mut ps = stage(4, false, false);
        assert_eq!(apply_v2(&mut vs, &mut ps), Some(HoistOutcome::FullKill));
        assert!(only_kill(&ps));
        assert!(ModuleV2::parse(&ps, 4).unwrap().marks.is_empty());
        assert_eq!(ModuleV2::parse(&vs, 0).unwrap().marks.len(), 2);

        // 2. Opaque shader (Return instead of Kill) -> FullOther, still eligible for EarlyFragmentTests
        let mut vs2 = stage(0, false, false);
        let mut ps2 = stage(4, false, false);
        let kill_at = ps2.len() - 2;
        ps2[kill_at] = (1 << 16) | u32::from(op::RETURN);
        assert_eq!(apply_v2(&mut vs2, &mut ps2), Some(HoistOutcome::FullOther));
        assert!(ModuleV2::parse(&ps2, 4).unwrap().marks.is_empty());
        assert_eq!(super::super::apply(&mut ps2, false), Verdict::Injected);

        // 3. Distinct key space from v1
        assert_ne!(key_vertex_usage_v2([0; 32]), key_vertex_usage([0; 32]));
        assert_ne!(key_vertex_usage_v2([0; 32]), key([0; 32]));
    }

    /// Full offline validation of all 213 real world (VS, PS) pairs from
    /// `world_marks_v2.txt` with `apply_v2`, `direct_marks::apply_dedup`,
    /// `early_z::apply`, `buffer_views::bound_tables`, and `spirv-val`.
    #[test]
    #[ignore]
    fn cached_pairs_v2() {
        let dir = std::path::PathBuf::from(std::env::var_os("OW_TEST_PAIRS").unwrap());
        let read = |key: &str| {
            std::fs::read(dir.join(format!("{key}.spv")))
                .unwrap()
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let (mut full_kill, mut full_other, mut partial, mut rejected) = (0usize, 0usize, 0usize, 0usize);
        let (mut ps_marks_before, mut ps_marks_after, mut vs_marks_added, mut dedup_killed) =
            (0usize, 0usize, 0usize, 0usize);
        for line in std::fs::read_to_string(dir.join("pairs.txt")).unwrap().lines() {
            let (a, b) = line.split_once(' ').unwrap();
            let (mut vs, mut ps) = (read(a), read(b));
            let before_vs_m = ModuleV2::parse(&vs, 0).map_or(0, |m| m.marks.len());
            let before_ps_m = ModuleV2::parse(&ps, 4).map_or(0, |m| m.marks.len());
            let Some(outcome) = apply_v2(&mut vs, &mut ps) else {
                rejected += 1;
                eprintln!("REJECTED {a}-{b}");
                continue;
            };
            // Verify listed in world_marks_v2.txt
            let hash = |s: &str| {
                let mut h = [0; 32];
                h[..8].copy_from_slice(&u64::from_str_radix(s, 16).unwrap().to_be_bytes());
                h
            };
            assert!(changes_marks_v2(&hash(a), &hash(b), || true), "missing in world_marks_v2.txt: {a}-{b}");
            match outcome {
                HoistOutcome::FullKill => {
                    full_kill += 1;
                    assert!(ModuleV2::parse(&ps, 4).unwrap().marks.is_empty());
                }
                HoistOutcome::FullOther => {
                    full_other += 1;
                    assert!(ModuleV2::parse(&ps, 4).unwrap().marks.is_empty());
                    let _ = super::super::apply(&mut ps, false);
                }
                HoistOutcome::Partial => {
                    partial += 1;
                    let _ = super::super::apply(&mut ps, false);
                    let (_, dd) = super::super::direct_marks::apply_dedup(&mut ps);
                    dedup_killed += dd;
                }
            }
            let after_vs_m = ModuleV2::parse(&vs, 0).unwrap().marks.len();
            let after_ps_m = ModuleV2::parse(&ps, 4).unwrap().marks.len();
            ps_marks_before += before_ps_m;
            ps_marks_after += after_ps_m;
            vs_marks_added += after_vs_m - before_vs_m;

            // Run the same `buffer_views::bound_tables` pass that pipeline creation runs!
            crate::buffer_views::bound_tables(&mut vs, crate::direct::bindless::CANONICAL_VIEWS, crate::direct::bindless::SAMPLER_SLOTS);
            crate::buffer_views::bound_tables(&mut ps, crate::direct::bindless::CANONICAL_VIEWS, crate::direct::bindless::SAMPLER_SLOTS);

            for (stage, w) in [("vs", &vs), ("ps", &ps)] {
                let out = dir.join(format!("v2_{a}-{b}.{stage}.spv"));
                std::fs::write(&out, w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).unwrap();
                let st = std::process::Command::new("spirv-val")
                    .args(["--target-env", "vulkan1.3", "--skip-block-layout"])
                    .arg(&out)
                    .output()
                    .unwrap();
                assert!(
                    st.status.success(),
                    "spirv-val FAILED for {a}-{b}.{stage}: {}",
                    String::from_utf8_lossy(&st.stderr)
                );
                let _ = std::fs::remove_file(&out);
            }
        }
        eprintln!(
            "V2 SUMMARY: full_kill={full_kill} full_other={full_other} partial={partial} rejected={rejected} | ps_marks {ps_marks_before}->{ps_marks_after} (dedup_killed={dedup_killed}) vs_marks_added={vs_marks_added}"
        );
        assert!(full_kill + full_other + partial > 180, "too few pairs transformed");
        assert_eq!(rejected, 0, "expected 0 rejected pairs");
    }
}
