//! A SPIR-V module as words: sections in the order the specification fixes,
//! types and constants made once each.

use std::collections::{HashMap, HashSet};

mod locals;
mod values;

pub type Id = u32;

/// Opcodes (SPIR-V unified specification numbers).
#[allow(dead_code)]
pub mod op {
    pub const EXTENSION: u16 = 10;
    pub const EXT_INST_IMPORT: u16 = 11;
    pub const EXT_INST: u16 = 12;
    pub const MEMORY_MODEL: u16 = 14;
    pub const ENTRY_POINT: u16 = 15;
    pub const EXECUTION_MODE: u16 = 16;
    pub const CAPABILITY: u16 = 17;
    pub const TYPE_VOID: u16 = 19;
    pub const TYPE_BOOL: u16 = 20;
    pub const TYPE_INT: u16 = 21;
    pub const TYPE_FLOAT: u16 = 22;
    pub const TYPE_VECTOR: u16 = 23;
    pub const TYPE_IMAGE: u16 = 25;
    pub const TYPE_SAMPLER: u16 = 26;
    pub const TYPE_SAMPLED_IMAGE: u16 = 27;
    pub const TYPE_ARRAY: u16 = 28;
    pub const TYPE_RUNTIME_ARRAY: u16 = 29;
    pub const TYPE_STRUCT: u16 = 30;
    pub const TYPE_POINTER: u16 = 32;
    pub const TYPE_FUNCTION: u16 = 33;
    pub const CONSTANT_TRUE: u16 = 41;
    pub const CONSTANT_FALSE: u16 = 42;
    pub const CONSTANT: u16 = 43;
    pub const CONSTANT_COMPOSITE: u16 = 44;
    pub const UNDEF: u16 = 1;
    pub const FUNCTION: u16 = 54;
    pub const FUNCTION_PARAMETER: u16 = 55;
    pub const FUNCTION_END: u16 = 56;
    pub const FUNCTION_CALL: u16 = 57;
    pub const VARIABLE: u16 = 59;
    pub const LOAD: u16 = 61;
    pub const STORE: u16 = 62;
    pub const ACCESS_CHAIN: u16 = 65;
    pub const ARRAY_LENGTH: u16 = 68;
    pub const IMAGE_TEXEL_POINTER: u16 = 60;
    pub const DECORATE: u16 = 71;
    pub const MEMBER_DECORATE: u16 = 72;
    pub const COMPOSITE_CONSTRUCT: u16 = 80;
    pub const COMPOSITE_EXTRACT: u16 = 81;
    pub const SAMPLED_IMAGE: u16 = 86;
    pub const IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
    pub const IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
    pub const IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
    pub const IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
    pub const IMAGE_FETCH: u16 = 95;
    pub const IMAGE_GATHER: u16 = 96;
    pub const IMAGE_DREF_GATHER: u16 = 97;
    pub const IMAGE_READ: u16 = 98;
    pub const IMAGE_WRITE: u16 = 99;
    pub const IMAGE: u16 = 100;
    pub const IMAGE_QUERY_LOD: u16 = 105;
    pub const IMAGE_QUERY_SIZE_LOD: u16 = 103;
    pub const IMAGE_QUERY_SIZE: u16 = 104;
    pub const IMAGE_QUERY_LEVELS: u16 = 106;
    pub const CONVERT_F_TO_U: u16 = 109;
    pub const CONVERT_F_TO_S: u16 = 110;
    pub const CONVERT_S_TO_F: u16 = 111;
    pub const CONVERT_U_TO_F: u16 = 112;
    pub const U_CONVERT: u16 = 113;
    pub const S_CONVERT: u16 = 114;
    pub const F_CONVERT: u16 = 115;
    pub const CONVERT_U_TO_PTR: u16 = 120;
    pub const BITCAST: u16 = 124;
    pub const S_NEGATE: u16 = 126;
    pub const F_NEGATE: u16 = 127;
    pub const I_ADD: u16 = 128;
    pub const F_ADD: u16 = 129;
    pub const I_SUB: u16 = 130;
    pub const F_SUB: u16 = 131;
    pub const I_MUL: u16 = 132;
    pub const F_MUL: u16 = 133;
    pub const U_DIV: u16 = 134;
    pub const S_DIV: u16 = 135;
    pub const F_DIV: u16 = 136;
    pub const U_MOD: u16 = 137;
    pub const I_ADD_CARRY: u16 = 149;
    pub const I_SUB_BORROW: u16 = 150;
    pub const U_MUL_EXTENDED: u16 = 151;
    pub const S_MUL_EXTENDED: u16 = 152;
    pub const IS_NAN: u16 = 156;
    pub const IS_INF: u16 = 157;
    pub const LOGICAL_EQUAL: u16 = 164;
    pub const LOGICAL_NOT_EQUAL: u16 = 165;
    pub const LOGICAL_OR: u16 = 166;
    pub const LOGICAL_AND: u16 = 167;
    pub const LOGICAL_NOT: u16 = 168;
    pub const SELECT: u16 = 169;
    pub const I_EQUAL: u16 = 170;
    pub const I_NOT_EQUAL: u16 = 171;
    pub const U_GREATER_THAN: u16 = 172;
    pub const S_GREATER_THAN: u16 = 173;
    pub const U_GREATER_THAN_EQUAL: u16 = 174;
    pub const S_GREATER_THAN_EQUAL: u16 = 175;
    pub const U_LESS_THAN: u16 = 176;
    pub const S_LESS_THAN: u16 = 177;
    pub const U_LESS_THAN_EQUAL: u16 = 178;
    pub const S_LESS_THAN_EQUAL: u16 = 179;
    pub const F_ORD_EQUAL: u16 = 180;
    pub const F_UNORD_EQUAL: u16 = 181;
    pub const F_ORD_NOT_EQUAL: u16 = 182;
    pub const F_UNORD_NOT_EQUAL: u16 = 183;
    pub const F_ORD_LESS_THAN: u16 = 184;
    pub const F_UNORD_LESS_THAN: u16 = 185;
    pub const F_ORD_GREATER_THAN: u16 = 186;
    pub const F_UNORD_GREATER_THAN: u16 = 187;
    pub const F_ORD_LESS_THAN_EQUAL: u16 = 188;
    pub const F_UNORD_LESS_THAN_EQUAL: u16 = 189;
    pub const F_ORD_GREATER_THAN_EQUAL: u16 = 190;
    pub const F_UNORD_GREATER_THAN_EQUAL: u16 = 191;
    pub const SHIFT_RIGHT_LOGICAL: u16 = 194;
    pub const SHIFT_RIGHT_ARITHMETIC: u16 = 195;
    pub const SHIFT_LEFT_LOGICAL: u16 = 196;
    pub const BITWISE_OR: u16 = 197;
    pub const BITWISE_XOR: u16 = 198;
    pub const BITWISE_AND: u16 = 199;
    pub const NOT: u16 = 200;
    pub const BIT_FIELD_INSERT: u16 = 201;
    pub const BIT_FIELD_S_EXTRACT: u16 = 202;
    pub const BIT_FIELD_U_EXTRACT: u16 = 203;
    pub const BIT_REVERSE: u16 = 204;
    pub const BIT_COUNT: u16 = 205;
    pub const DPDX: u16 = 207;
    pub const DPDY: u16 = 208;
    pub const CONTROL_BARRIER: u16 = 224;
    pub const ATOMIC_EXCHANGE: u16 = 229;
    pub const ATOMIC_COMPARE_EXCHANGE: u16 = 230;
    pub const ATOMIC_I_ADD: u16 = 234;
    pub const ATOMIC_I_SUB: u16 = 235;
    pub const ATOMIC_S_MIN: u16 = 236;
    pub const ATOMIC_U_MIN: u16 = 237;
    pub const ATOMIC_S_MAX: u16 = 238;
    pub const ATOMIC_U_MAX: u16 = 239;
    pub const ATOMIC_AND: u16 = 240;
    pub const ATOMIC_OR: u16 = 241;
    pub const ATOMIC_XOR: u16 = 242;
    pub const MEMORY_BARRIER: u16 = 225;
    pub const PHI: u16 = 245;
    pub const LOOP_MERGE: u16 = 246;
    pub const SELECTION_MERGE: u16 = 247;
    pub const LABEL: u16 = 248;
    pub const BRANCH: u16 = 249;
    pub const BRANCH_CONDITIONAL: u16 = 250;
    pub const SWITCH: u16 = 251;
    pub const KILL: u16 = 252;
    pub const RETURN: u16 = 253;
    pub const RETURN_VALUE: u16 = 254;
    pub const UNREACHABLE: u16 = 255;
    pub const GROUP_NON_UNIFORM_ELECT: u16 = 333;
    pub const GROUP_NON_UNIFORM_ALL: u16 = 334;
    pub const GROUP_NON_UNIFORM_ANY: u16 = 335;
    pub const GROUP_NON_UNIFORM_ALL_EQUAL: u16 = 336;
    pub const GROUP_NON_UNIFORM_BROADCAST: u16 = 337;
    pub const GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
    pub const GROUP_NON_UNIFORM_BALLOT: u16 = 339;
    pub const GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
    // owstamp:skip-begin owstamp:skip-v2-begin
    pub const GROUP_NON_UNIFORM_SHUFFLE_XOR: u16 = 346;
    pub const GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;
    pub const GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;
    // owstamp:skip-end owstamp:skip-v2-end
    pub const DEMOTE_TO_HELPER: u16 = 5380;
}

/// GLSL.std.450 instruction numbers.
#[allow(dead_code)]
pub mod glsl {
    pub const ROUND_EVEN: u32 = 2;
    pub const TRUNC: u32 = 3;
    pub const FABS: u32 = 4;
    pub const FLOOR: u32 = 8;
    pub const CEIL: u32 = 9;
    pub const FRACT: u32 = 10;
    pub const SIN: u32 = 13;
    pub const COS: u32 = 14;
    pub const EXP2: u32 = 29;
    pub const LOG2: u32 = 30;
    pub const SQRT: u32 = 31;
    pub const INVERSE_SQRT: u32 = 32;
    pub const FMIN: u32 = 37;
    pub const UMIN: u32 = 38;
    pub const SMIN: u32 = 39;
    pub const FMAX: u32 = 40;
    pub const UMAX: u32 = 41;
    pub const SMAX: u32 = 42;
    pub const FCLAMP: u32 = 43;
    pub const FMA: u32 = 50;
    pub const LDEXP: u32 = 53;
    pub const PACK_HALF_2X16: u32 = 58;
    pub const UNPACK_HALF_2X16: u32 = 62;
    pub const FIND_I_LSB: u32 = 73;
    pub const FIND_S_MSB: u32 = 74;
    pub const FIND_U_MSB: u32 = 75;
    pub const NMIN: u32 = 79;
    pub const NMAX: u32 = 80;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Type {
    Void,
    Bool,
    Int(u32, bool),
    Float(u32),
    Vector(Id, u32),
    Pointer(u32, Id),
    Function(Id),
    Sampler,
    SampledImage(Id),
    RuntimeArray(Id),
    /// Sampled type, dim, depth, arrayed, multisampled, sampled (1/2), format.
    Image(Id, u32, u32, u32, u32, u32, u32),
}

#[derive(Default)]
pub struct Module {
    next: Id,
    pub capabilities: Vec<u32>,
    pub extensions: Vec<u32>,
    pub imports: Vec<u32>,
    pub entry: Vec<u32>,
    pub modes: Vec<u32>,
    pub annotations: Vec<u32>,
    pub globals: Vec<u32>,
    pub helpers: Vec<u32>,
    pub code: Vec<u32>,
    caps: Vec<u32>,
    exts: Vec<String>,
    types: HashMap<Type, Id>,
    constants: HashMap<(Id, u64), Id>,
    constant_ids: HashSet<Id>,
    // owstamp:skip-begin owstamp:skip-v2-begin
    u32_const_vals: HashMap<Id, u32>,
    constant_bits: HashMap<Id, u64>,
    low_zeros: HashMap<Id, u32>,
    // owstamp:skip-end owstamp:skip-v2-end
    non_uniform_ids: HashSet<Id>,
    undefs: HashMap<Id, Id>,
    structs: HashMap<(Id, u32), Id>,
    glsl: Id,
    /// The label of the block being written.
    pub cur_label: Id,
    local_forwarding: Option<LocalForwarding>,
    remove_dead_values: bool,
}

#[derive(Default)]
struct LocalForwarding {
    variables: HashSet<Id>,
    values: HashMap<Id, Id>,
    casts: HashMap<(Id, Id), Id>,
}

pub fn push(out: &mut Vec<u32>, op: u16, operands: &[u32]) {
    out.push(((operands.len() as u32 + 1) << 16) | u32::from(op));
    out.extend_from_slice(operands);
}

/// A literal string's words: UTF-8, NUL-terminated, padded to a word.
pub fn string(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    bytes.resize(bytes.len().div_ceil(4) * 4, 0);
    bytes.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

impl Module {
    pub fn new() -> Self {
        Module { next: 1, ..Default::default() }
    }

    pub fn id(&mut self) -> Id {
        let id = self.next;
        self.next += 1;
        id
    }

    pub fn capability(&mut self, cap: u32) {
        if !self.caps.contains(&cap) {
            self.caps.push(cap);
            push(&mut self.capabilities, op::CAPABILITY, &[cap]);
        }
    }

    pub fn extension(&mut self, name: &str) {
        if !self.exts.iter().any(|e| e == name) {
            self.exts.push(name.to_owned());
            push(&mut self.extensions, op::EXTENSION, &string(name));
        }
    }

    /// The GLSL.std.450 instruction set, imported once.
    pub fn glsl(&mut self) -> Id {
        if self.glsl == 0 {
            self.glsl = self.id();
            let mut words = vec![self.glsl];
            words.extend(string("GLSL.std.450"));
            push(&mut self.imports, op::EXT_INST_IMPORT, &words);
        }
        self.glsl
    }

    pub fn decorate(&mut self, target: Id, decoration: &[u32]) {
        let mut words = vec![target];
        words.extend_from_slice(decoration);
        push(&mut self.annotations, op::DECORATE, &words);
    }

    /// Emit `OpDecorate %target NonUniform` once, skipping constant IDs.
    pub fn decorate_non_uniform_id(&mut self, target: Id) {
        if !self.constant_ids.contains(&target) && self.non_uniform_ids.insert(target) {
            self.decorate(target, &[5300]); // NonUniform
        }
    }

    pub fn member_decorate(&mut self, target: Id, member: u32, decoration: &[u32]) {
        let mut words = vec![target, member];
        words.extend_from_slice(decoration);
        push(&mut self.annotations, op::MEMBER_DECORATE, &words);
    }

    pub fn ty(&mut self, t: Type) -> Id {
        if let Some(&id) = self.types.get(&t) {
            return id;
        }
        let id = self.id();
        let g = &mut self.globals;
        match t {
            Type::Void => push(g, op::TYPE_VOID, &[id]),
            Type::Bool => push(g, op::TYPE_BOOL, &[id]),
            Type::Int(w, s) => push(g, op::TYPE_INT, &[id, w, u32::from(s)]),
            Type::Float(w) => push(g, op::TYPE_FLOAT, &[id, w]),
            Type::Vector(c, n) => push(g, op::TYPE_VECTOR, &[id, c, n]),
            Type::Pointer(class, to) => push(g, op::TYPE_POINTER, &[id, class, to]),
            Type::Function(ret) => push(g, op::TYPE_FUNCTION, &[id, ret]),
            Type::Sampler => push(g, op::TYPE_SAMPLER, &[id]),
            Type::SampledImage(i) => push(g, op::TYPE_SAMPLED_IMAGE, &[id, i]),
            Type::RuntimeArray(e) => push(g, op::TYPE_RUNTIME_ARRAY, &[id, e]),
            Type::Image(s, dim, depth, arrayed, ms, sampled, format) => {
                push(g, op::TYPE_IMAGE, &[id, s, dim, depth, arrayed, ms, sampled, format])
            }
        }
        self.types.insert(t, id);
        id
    }

    /// A type the caller declares itself (structs, arrays): the id, with the
    /// instruction appended to the globals.
    pub fn declare(&mut self, opcode: u16, operands: &[u32]) -> Id {
        let id = self.id();
        let mut words = vec![id];
        words.extend_from_slice(operands);
        push(&mut self.globals, opcode, &words);
        id
    }

    /// `struct { ty, ty }` (extended multiply results).
    pub fn declare_struct2(&mut self, ty: Id) -> Id {
        if let Some(&id) = self.structs.get(&(ty, 2)) {
            return id;
        }
        let id = self.declare(op::TYPE_STRUCT, &[ty, ty]);
        self.structs.insert((ty, 2), id);
        id
    }

    /// `struct { uint w[]; }`, a block with 4-byte elements (buffers by
    /// address and the record buffer).
    pub fn ty_words_struct(&mut self) -> Id {
        let u = self.u32();
        if let Some(&id) = self.structs.get(&(u, 0)) {
            return id;
        }
        let rt = self.declare(op::TYPE_RUNTIME_ARRAY, &[u]);
        self.decorate(rt, &[6, 4]);
        let st = self.declare(op::TYPE_STRUCT, &[rt]);
        self.decorate(st, &[2]);
        self.member_decorate(st, 0, &[35, 0]);
        self.structs.insert((u, 0), st);
        st
    }

    pub fn u32(&mut self) -> Id {
        self.ty(Type::Int(32, false))
    }

    pub fn u64(&mut self) -> Id {
        self.ty(Type::Int(64, false))
    }

    pub fn f32(&mut self) -> Id {
        self.ty(Type::Float(32))
    }

    pub fn bool(&mut self) -> Id {
        self.ty(Type::Bool)
    }

    pub fn vec(&mut self, component: Id, n: u32) -> Id {
        self.ty(Type::Vector(component, n))
    }

    pub fn constant(&mut self, ty: Id, bits: u64) -> Id {
        if let Some(&id) = self.constants.get(&(ty, bits)) {
            return id;
        }
        let id = self.id();
        if ty == self.ty(Type::Bool) {
            let o = if bits != 0 { op::CONSTANT_TRUE } else { op::CONSTANT_FALSE };
            push(&mut self.globals, o, &[ty, id]);
        } else if ty == self.ty(Type::Int(64, false)) {
            push(&mut self.globals, op::CONSTANT, &[ty, id, bits as u32, (bits >> 32) as u32]);
        } else {
            push(&mut self.globals, op::CONSTANT, &[ty, id, bits as u32]);
        }
        self.constants.insert((ty, bits), id);
        self.constant_ids.insert(id);
        // owstamp:skip-begin owstamp:skip-v2-begin
        self.constant_bits.insert(id, bits);
        if ty == self.ty(Type::Int(32, false)) {
            self.u32_const_vals.insert(id, bits as u32);
        }
        // owstamp:skip-end owstamp:skip-v2-end
        id
    }

    // owstamp:skip-begin owstamp:skip-v2-begin
    pub fn const_u32_val(&self, id: Id) -> Option<u32> {
        self.u32_const_vals.get(&id).copied()
    }

    pub fn constant_value(&self, id: Id) -> Option<u64> {
        self.constant_bits.get(&id).copied()
    }

    pub fn low_zero_bits(&self, id: Id) -> u32 {
        match self.constant_bits.get(&id) {
            Some(bits) => (*bits as u32).trailing_zeros(),
            None => self.low_zeros.get(&id).copied().unwrap_or(0),
        }
    }

    pub fn set_low_zeros(&mut self, id: Id, bits: u32) {
        self.low_zeros.insert(id, bits);
    }

    fn note_low_zeros(&mut self, id: Id, opcode: u16, operands: &[u32]) {
        let low = match (opcode, operands) {
            (op::SHIFT_LEFT_LOGICAL, &[a, by]) => match self.constant_bits.get(&by) {
                Some(&by) => (self.low_zero_bits(a) + by as u32).min(32),
                None => self.low_zero_bits(a),
            },
            (op::I_ADD | op::I_SUB | op::BITWISE_OR | op::BITWISE_XOR, &[a, b]) | (op::SELECT, &[_, a, b]) => {
                self.low_zero_bits(a).min(self.low_zero_bits(b))
            }
            (op::I_MUL, &[a, b]) => (self.low_zero_bits(a) + self.low_zero_bits(b)).min(32),
            (op::BITWISE_AND, &[a, b]) => self.low_zero_bits(a).max(self.low_zero_bits(b)),
            (op::BITCAST, &[a]) => self.low_zero_bits(a),
            _ => 0,
        };
        if low > 0 {
            self.low_zeros.insert(id, low);
        }
    }

    // owstamp:skip-end owstamp:skip-v2-end
    pub fn composite(&mut self, ty: Id, parts: &[Id]) -> Id {
        let id = self.id();
        let mut words = vec![ty, id];
        words.extend_from_slice(parts);
        push(&mut self.globals, op::CONSTANT_COMPOSITE, &words);
        id
    }

    pub fn undef(&mut self, ty: Id) -> Id {
        if let Some(&id) = self.undefs.get(&ty) {
            return id;
        }
        let id = self.id();
        push(&mut self.globals, op::UNDEF, &[ty, id]);
        self.undefs.insert(ty, id);
        id
    }

    pub fn const_u32(&mut self, v: u32) -> Id {
        let t = self.u32();
        self.constant(t, u64::from(v))
    }

    pub fn const_f32(&mut self, v: f32) -> Id {
        let t = self.f32();
        self.constant(t, u64::from(v.to_bits()))
    }

    pub fn const_bool(&mut self, v: bool) -> Id {
        let t = self.bool();
        self.constant(t, u64::from(v))
    }

    /// A module-scope variable.
    pub fn variable(&mut self, pointer: Id, class: u32) -> Id {
        let id = self.id();
        push(&mut self.globals, op::VARIABLE, &[pointer, id, class]);
        id
    }

    /// A module-scope variable with a constant initializer.
    pub fn variable_init(&mut self, pointer: Id, class: u32, init: Id) -> Id {
        let id = self.id();
        push(&mut self.globals, op::VARIABLE, &[pointer, id, class, init]);
        id
    }

    pub(super) fn forward_function_locals(&mut self) {
        self.local_forwarding = Some(LocalForwarding::default());
    }

    pub(super) fn eliminate_dead_values(&mut self) {
        self.remove_dead_values = true;
    }

    pub(super) fn track_function_local(&mut self, id: Id) {
        if let Some(locals) = &mut self.local_forwarding {
            // The lowering uses these scalar pointers directly in loads and stores.
            locals.variables.insert(id);
        }
    }

    /// An instruction in the function body, without a result.
    pub fn emit(&mut self, opcode: u16, operands: &[u32]) {
        if let Some(locals) = &mut self.local_forwarding {
            if matches!(opcode, op::LABEL | op::FUNCTION | op::FUNCTION_END) {
                locals.values.clear();
                locals.casts.clear();
            }
            if opcode == op::STORE
                && let [var, value, memory_operands @ ..] = operands
                && locals.variables.contains(var)
            {
                if memory_operands.is_empty() {
                    if locals.values.insert(*var, *value) == Some(*value) {
                        return;
                    }
                } else {
                    locals.values.remove(var);
                }
            }
        }
        push(&mut self.code, opcode, operands);
    }

    /// An instruction in the function body with a result of type `ty`.
    pub fn value(&mut self, opcode: u16, ty: Id, operands: &[u32]) -> Id {
        let load = match (&self.local_forwarding, opcode, operands) {
            (Some(locals), op::LOAD, [var]) if locals.variables.contains(var) => Some(*var),
            _ => None,
        };
        let cast = match (&self.local_forwarding, opcode, operands) {
            (Some(_), op::BITCAST, [source]) => Some((ty, *source)),
            _ => None,
        };
        if let Some(locals) = &self.local_forwarding
            && let Some(&value) = load
                .and_then(|var| locals.values.get(&var))
                .or_else(|| cast.and_then(|key| locals.casts.get(&key)))
        {
            return value;
        }
        let id = self.id();
        if let Some(locals) = &mut self.local_forwarding {
            if let Some(var) = load {
                locals.values.insert(var, id);
            }
            if let Some(key) = cast {
                locals.casts.insert(key, id);
            }
        }
        // owstamp:skip-begin owstamp:skip-v2-begin
        self.note_low_zeros(id, opcode, operands);
        // owstamp:skip-end owstamp:skip-v2-end
        let mut words = vec![ty, id];
        words.extend_from_slice(operands);
        push(&mut self.code, opcode, &words);
        id
    }

    pub fn ext(&mut self, ty: Id, inst: u32, args: &[Id]) -> Id {
        let set = self.glsl();
        let mut words = vec![set, inst];
        words.extend_from_slice(args);
        self.value(op::EXT_INST, ty, &words)
    }

    pub fn label(&mut self, id: Id) {
        self.emit(op::LABEL, &[id]);
        self.cur_label = id;
    }

    pub fn entry_point(&mut self, model: u32, function: Id, name: &str, interface: &[Id]) {
        let mut words = vec![model, function];
        words.extend(string(name));
        words.extend_from_slice(interface);
        push(&mut self.entry, op::ENTRY_POINT, &words);
    }

    pub fn execution_mode(&mut self, function: Id, mode: &[u32]) {
        let mut words = vec![function];
        words.extend_from_slice(mode);
        push(&mut self.modes, op::EXECUTION_MODE, &words);
    }

    /// The finished module (SPIR-V 1.5).
    pub fn finish(mut self, addressing: u32, memory: u32) -> Vec<u32> {
        if let Some(locals) = &self.local_forwarding {
            // owstamp:skip-begin owstamp:skip-v2-begin
            if super::fast_part("locals") && self.remove_dead_values {
                for _ in 0..6 {
                    let before = self.code.len();
                    locals::remove_dead_stores(&mut self.code, &locals.variables);
                    let removed = values::remove_dead_values_fast(
                        &mut self.code,
                        &self.annotations,
                        self.next,
                        &locals.variables,
                    );
                    if !removed && self.code.len() == before {
                        break;
                    }
                }
            } else {
            // owstamp:skip-end owstamp:skip-v2-end
            locals::remove_dead_stores(&mut self.code, &locals.variables);
            if self.remove_dead_values
                && values::remove_dead_values(&mut self.code, &self.annotations, self.next, &locals.variables)
            {
                locals::remove_dead_stores(&mut self.code, &locals.variables);
                values::remove_dead_values(&mut self.code, &self.annotations, self.next, &locals.variables);
            }
            // owstamp:skip-begin owstamp:skip-v2-begin
            }
            // owstamp:skip-end owstamp:skip-v2-end
        }
        let mut out = vec![0x0723_0203, 0x0001_0500, 0, self.next, 0];
        out.append(&mut self.capabilities);
        out.append(&mut self.extensions);
        out.append(&mut self.imports);
        push(&mut out, op::MEMORY_MODEL, &[addressing, memory]);
        out.append(&mut self.entry);
        out.append(&mut self.modes);
        out.append(&mut self.annotations);
        out.append(&mut self.globals);
        out.append(&mut self.helpers);
        out.append(&mut self.code);
        out
    }
}
