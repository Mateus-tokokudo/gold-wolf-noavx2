//! Materialize NGG exports in a compute workgroup and replay them with
//! ordinary indexed draws. Every mesh group has its own primitive numbering.

use super::*;

pub(crate) const GROUP_BASE: u32 = 29;
pub(crate) const HEADER: u32 = 30;
pub(crate) const HEADER_BYTES: u32 = 48;
pub(crate) const DRAW_BYTES: u32 = 20;

#[derive(Clone, Copy)]
pub(crate) struct Replay {
    pub vertices: u32,
    pub primitives: u32,
    pub vertex_bytes: u32,
}

pub(super) struct Compute {
    pub replay: Replay,
    pub export_barrier: Option<usize>,
    group: Id,
    lane: Id,
    wave: Id,
    first_index: Id,
    vertices: Id,
    indices: Id,
    draws: Id,
}

impl Compute {
    pub(super) fn new(native: &NativeProgram, signature: &[stage::SigOut]) -> Result<Self, String> {
        let StageIo::Ms(mesh) = &native.io else { unreachable!() };
        if !native.wave64
            || !mesh.threads.is_multiple_of(64)
            || !(64..=256).contains(&mesh.threads)
            || !(1..=mesh.threads).contains(&mesh.max_vertices)
            || !(1..=mesh.threads).contains(&mesh.max_primitives)
            || mesh.topology != 2
        {
            return Err("unsupported mesh compute layout".into());
        }
        if mesh.outputs.iter().any(|o| o.param & 0x80 != 0) {
            return Err("per-primitive mesh parameter".into());
        }

        let insts = victory_shader::gfx10::decode(&native.patched_code()).map_err(|e| e.to_string())?;
        let sends: Vec<_> = insts.iter().enumerate().filter(|(_, i)| {
            matches!(i.name(), Some("s_sendmsg" | "s_sendmsghalt"))
        }).collect();
        let [(allocate, send)] = sends.as_slice() else {
            return Err("mesh program needs one NGG allocation".into());
        };
        if send.name() != Some("s_sendmsg") || !matches!(send.fields(true), Fields::Sopp { imm: 9 }) {
            return Err("unsupported mesh allocation message".into());
        }
        // The barrier reached only by the allocator wave orders the fixed-function
        // null export against allocation. The full workgroup barrier is retained.
        let export_barrier = insts.get(allocate + 1..allocate + 7).and_then(|seq| {
            let [wait, branch, barrier, _, pos, prim] = seq else { unreachable!() };
            (wait.name() == Some("s_waitcnt")
                && branch.name() == Some("s_cbranch_vccnz")
                && barrier.name() == Some("s_barrier")
                && matches!(pos.fields(true), Fields::Exp { target: 12, src: [None, None, None, None], .. })
                && matches!(prim.fields(true), Fields::Exp { target: 20, src: [Some(_), None, None, None], .. }))
            .then_some(barrier.offset)
        });

        let rows = mesh.outputs.iter().map(|o| o.row)
            .chain(signature.iter().filter(|o| !o.sys).map(|o| o.row));
        let vertex_bytes = rows.max().map_or(16, |row| 16 * (u32::from(row) + 2));
        Ok(Self {
            replay: Replay { vertices: mesh.max_vertices, primitives: mesh.max_primitives, vertex_bytes },
            export_barrier,
            group: 0,
            lane: 0,
            wave: 0,
            first_index: 0,
            vertices: 0,
            indices: 0,
            draws: 0,
        })
    }
}

impl L<'_> {
    fn mesh_push(&mut self, index: u32) -> Id {
        let zero = self.m.const_u32(0);
        let index = self.m.const_u32(index);
        let ptr = self.m.value(op::ACCESS_CHAIN, self.push_ptr, &[self.push_var, zero, index]);
        self.m.value(op::LOAD, self.t.u32, &[ptr])
    }

    fn mesh_push_address(&mut self, index: u32) -> Id {
        let lo = self.mesh_push(index);
        let hi = self.mesh_push(index + 1);
        self.join64(lo, hi)
    }

    fn mesh_load_u32(&mut self, base: Id, byte: u32) -> Id {
        let address = if byte == 0 {
            base
        } else {
            let offset = self.m.constant(self.t.u64, u64::from(byte));
            self.bin(op::I_ADD, self.t.u64, base, offset)
        };
        let ptr = self.m.value(op::CONVERT_U_TO_PTR, self.t.psb_u32, &[address]);
        self.m.value(op::LOAD, self.t.u32, &[ptr, ALIGNED, 4])
    }

    fn mesh_load_u64(&mut self, base: Id, byte: u32) -> Id {
        let lo = self.mesh_load_u32(base, byte);
        let hi = self.mesh_load_u32(base, byte + 4);
        self.join64(lo, hi)
    }

    fn mesh_mul(&mut self, x: Id, c: u32) -> Id {
        let c = self.m.const_u32(c);
        self.bin(op::I_MUL, self.t.u32, x, c)
    }

    fn mesh_address_scaled(&mut self, base: Id, index: Id, stride: u32) -> Id {
        let index64 = self.m.value(op::U_CONVERT, self.t.u64, &[index]);
        let stride64 = self.m.constant(self.t.u64, u64::from(stride));
        let byte = self.bin(op::I_MUL, self.t.u64, index64, stride64);
        self.bin(op::I_ADD, self.t.u64, base, byte)
    }

    fn mesh_store(&mut self, base: Id, byte: u32, value: Id) {
        let address = if byte == 0 {
            base
        } else {
            let offset = self.m.constant(self.t.u64, u64::from(byte));
            self.bin(op::I_ADD, self.t.u64, base, offset)
        };
        let ptr = self.m.value(op::CONVERT_U_TO_PTR, self.t.psb_u32, &[address]);
        self.m.emit(op::STORE, &[ptr, value, ALIGNED, 4]);
    }

    pub(super) fn mesh_prologue(&mut self) {
        let replay = self.mesh_compute.as_ref().unwrap().replay;
        let var = self.builtin(26, self.t.uvec3); // WorkgroupId
        let group = self.m.value(op::LOAD, self.t.uvec3, &[var]);
        let group = self.m.value(op::COMPOSITE_EXTRACT, self.t.u32, &[group, 0]);
        let var = self.builtin(40, self.t.u32); // SubgroupId
        let wave = self.m.value(op::LOAD, self.t.u32, &[var]);
        let base_lane = self.mesh_mul(wave, 64);
        let subgroup_lane = self.subgroup_lane();
        let lane = self.bin(op::I_ADD, self.t.u32, base_lane, subgroup_lane);

        let header = self.mesh_push_address(HEADER);
        let first_index = self.mesh_load_u32(header, 12);
        let vertices_base = self.mesh_load_u64(header, 16);
        let indices_base = self.mesh_load_u64(header, 24);
        let draws_base = self.mesh_load_u64(header, 32);

        let vertex_index = self.mesh_mul(group, replay.vertices + 1);
        let vertex_index = self.bin(op::I_ADD, self.t.u32, vertex_index, lane);
        let vertices = self.mesh_address_scaled(vertices_base, vertex_index, replay.vertex_bytes);
        let prim_index = self.mesh_mul(group, replay.primitives);
        let prim_index = self.bin(op::I_ADD, self.t.u32, prim_index, lane);
        let indices = self.mesh_address_scaled(indices_base, prim_index, 12);
        let draws = self.mesh_address_scaled(draws_base, group, DRAW_BYTES);
        let m = self.mesh_compute.as_mut().unwrap();
        (m.group, m.lane, m.wave, m.first_index, m.vertices, m.indices, m.draws) =
            (group, lane, wave, first_index, vertices, indices, draws);

        let zero = self.m.const_u32(0);
        let first = self.bin(op::I_EQUAL, self.t.bool, lane, zero);
        let merge = self.begin_if(first);
        self.mesh_store(draws, 0, zero);
        self.end_if(merge);

        // Pre-fill every primitive slot with the culled sentinel so lanes
        // masked off before `exp prim` never expose stale scratch indices.
        let prim_limit = self.m.const_u32(replay.primitives);
        let in_prims = self.bin(op::U_LESS_THAN, self.t.bool, lane, prim_limit);
        let sentinel = self.m.const_u32(replay.vertices);
        let init_merge = self.begin_if(in_prims);
        for k in 0..3 {
            self.mesh_store(indices, k * 4, sentinel);
        }
        self.end_if(init_merge);
    }

    pub(super) fn mesh_group_input(&mut self) -> Id {
        let StageIo::Ms(ms) = &self.native.io else { unreachable!() };
        let group = self.mesh_compute.as_ref().unwrap().group;
        let base = self.mesh_push(GROUP_BASE);
        let group = self.bin(op::I_ADD, self.t.u32, group, base);
        self.mesh_mul(group, ms.threads)
    }

    pub(super) fn mesh_wave_input(&mut self) -> Id {
        let wave = self.mesh_compute.as_ref().unwrap().wave;
        let shift = self.m.const_u32(24);
        self.bin(op::SHIFT_LEFT_LOGICAL, self.t.u32, wave, shift)
    }

    pub(super) fn mesh_allocate(&mut self, inst: &Inst) -> Result<(), Why> {
        let word = self.u32_of(inst.read(Reg::S(M0)).ok_or("mesh allocation without M0")?)?;
        let m = self.mesh_compute.as_ref().unwrap();
        let (group, lane, first_index_base, draws, replay) = (m.group, m.lane, m.first_index, m.draws, m.replay);
        let zero = self.m.const_u32(0);
        let one = self.m.const_u32(1);
        let first = self.bin(op::I_EQUAL, self.t.bool, lane, zero);
        let merge = self.begin_if(first);
        let shift = self.m.const_u32(12);
        let mask12 = self.m.const_u32(0xfff);
        let shifted = self.bin(op::SHIFT_RIGHT_LOGICAL, self.t.u32, word, shift);
        let count = self.bin(op::BITWISE_AND, self.t.u32, shifted, mask12);
        let limit = self.m.const_u32(replay.primitives);
        let valid = self.bin(op::U_LESS_THAN_EQUAL, self.t.bool, count, limit);
        let count = self.m.value(op::SELECT, self.t.u32, &[valid, count, zero]);
        let index_count = self.mesh_mul(count, 3);
        let group_first = self.mesh_mul(group, 3 * replay.primitives);
        let first_index = self.bin(op::I_ADD, self.t.u32, first_index_base, group_first);
        let vertex_offset = self.mesh_mul(group, replay.vertices + 1);
        for (k, value) in [index_count, one, first_index, vertex_offset, zero].into_iter().enumerate() {
            self.mesh_store(draws, k as u32 * 4, value);
        }
        self.end_if(merge);
        Ok(())
    }

    pub(super) fn mesh_primitive(&mut self, b: usize, i: usize, v: Value) -> Result<(), Why> {
        let packed = self.u32_of(v)?;
        let guard = self.guard(b, i)?;
        let m = self.mesh_compute.as_ref().unwrap();
        let (replay, lane, address) = (m.replay, m.lane, m.indices);
        let limit = self.m.const_u32(replay.primitives);
        let mut enabled = self.bin(op::U_LESS_THAN, self.t.bool, lane, limit);
        if let Some(guard) = guard {
            enabled = self.bin(op::LOGICAL_AND, self.t.bool, enabled, guard);
        }
        let merge = self.begin_if(enabled);
        let sentinel = self.m.const_u32(replay.vertices);
        let high = self.m.const_u32(0x8000_0000);
        let mut null = self.bin(op::U_GREATER_THAN_EQUAL, self.t.bool, packed, high);
        // GFX10 NGG `exp prim`: 9-bit vertex indices at bits 0, 10, 20 (bits 9, 19, 29 are edge flags).
        let mask = self.m.const_u32(511);
        let mut corners = [0u32; 3];
        for k in 0..3u32 {
            let shift = self.m.const_u32(10 * k);
            let corner = self.bin(op::SHIFT_RIGHT_LOGICAL, self.t.u32, packed, shift);
            let corner = self.bin(op::BITWISE_AND, self.t.u32, corner, mask);
            let oob = self.bin(op::U_GREATER_THAN_EQUAL, self.t.bool, corner, sentinel);
            null = self.bin(op::LOGICAL_OR, self.t.bool, null, oob);
            corners[k as usize] = corner;
        }
        for k in 0..3u32 {
            let corner = self.m.value(op::SELECT, self.t.u32, &[null, sentinel, corners[k as usize]]);
            self.mesh_store(address, k * 4, corner);
        }
        self.end_if(merge);
        Ok(())
    }

    pub(super) fn mesh_vertex_exports(&mut self, stores: &[(Id, Option<u32>, Id)], guard: Option<Id>) -> Result<(), Why> {
        if stores.is_empty() {
            return Ok(());
        }
        let m = self.mesh_compute.as_ref().unwrap();
        let (address, lane, replay) = (m.vertices, m.lane, m.replay);
        let limit = self.m.const_u32(replay.vertices);
        let mut enabled = self.bin(op::U_LESS_THAN, self.t.bool, lane, limit);
        if let Some(guard) = guard {
            enabled = self.bin(op::LOGICAL_AND, self.t.bool, enabled, guard);
        }
        let merge = self.begin_if(enabled);
        for &(var, column, value) in stores {
            let row = if self.stage.position == Some(var) {
                0
            } else {
                1 + self.stage.located.iter().find(|entry| entry.0 == var)
                    .ok_or("unsupported mesh stage output")?.2
            };
            let byte = row * 16 + column.ok_or("non-vector mesh output")? * 4;
            if byte >= replay.vertex_bytes {
                return Err("mesh output outside its vertex record");
            }
            let value = self.as_u32(value);
            self.mesh_store(address, byte, value);
        }
        self.end_if(merge);
        Ok(())
    }
}

impl Replay {
    pub(crate) fn vertex_shader(self, rows: &[(u32, bool, u32)]) -> Vec<u32> {
        const OUTPUT: u32 = 3;
        const LOCATION: u32 = 30;
        let mut m = Module::new();
        m.capability(1); // Shader
        m.capability(11); // Int64
        m.capability(5347); // PhysicalStorageBufferAddresses
        let (u, wide, f, bt) = (m.u32(), m.u64(), m.f32(), m.bool());
        let f4 = m.vec(f, 4);
        let out_ptr = m.ty(Type::Pointer(OUTPUT, f4));
        let physical_ptr = m.ty(Type::Pointer(PHYSICAL, f4));
        let physical_u64 = m.ty(Type::Pointer(PHYSICAL, wide));
        let pos = m.variable(out_ptr, OUTPUT);
        m.decorate(pos, &[BUILT_IN, 0]); // Position
        let input_ptr = m.ty(Type::Pointer(INPUT, u));
        let vertex = m.variable(input_ptr, INPUT);
        m.decorate(vertex, &[BUILT_IN, 42]); // VertexIndex
        // Replay header address lives at push offset 0 (dwords 0..2), completely
        // disjoint from pixel shader push constants (dwords 16..32).
        let block = m.declare(op::TYPE_STRUCT, &[wide]);
        m.decorate(block, &[BLOCK]);
        m.member_decorate(block, 0, &[OFFSET, 0]);
        let push_type = m.ty(Type::Pointer(PUSH_CONSTANT, block));
        let push = m.variable(push_type, PUSH_CONSTANT);
        let push_member = m.ty(Type::Pointer(PUSH_CONSTANT, wide));
        let mut interface = vec![vertex, pos, push];
        let outputs = rows.iter().filter(|&&(_, input, _)| !input).map(|&(_, _, row)| {
            let var = m.variable(out_ptr, OUTPUT);
            m.decorate(var, &[LOCATION, row]);
            interface.push(var);
            (var, (row + 1) * 16)
        }).collect::<Vec<_>>();

        let void = m.ty(Type::Void);
        let fn_type = m.ty(Type::Function(void));
        let function = m.id();
        m.emit(op::FUNCTION, &[void, function, 0, fn_type]);
        let entry = m.id();
        m.label(entry);
        let index = m.value(op::LOAD, u, &[vertex]);
        let stride = m.const_u32(self.vertices + 1);
        let last = m.const_u32(self.vertices);
        let lane = m.value(op::U_MOD, u, &[index, stride]);
        let null = m.value(op::I_EQUAL, bt, &[lane, last]);
        let (culled, read, exit) = (m.id(), m.id(), m.id());
        m.emit(op::SELECTION_MERGE, &[exit, 0]);
        m.emit(op::BRANCH_CONDITIONAL, &[null, culled, read]);
        m.label(culled);
        let nan = m.constant(f, 0x7fc0_0000);
        let w = m.const_f32(1.0);
        let outside = m.value(op::COMPOSITE_CONSTRUCT, f4, &[nan, nan, nan, w]);
        m.emit(op::STORE, &[pos, outside]);
        m.emit(op::BRANCH, &[exit]);
        m.label(read);
        let zero = m.const_u32(0);
        let ptr = m.value(op::ACCESS_CHAIN, push_member, &[push, zero]);
        let header = m.value(op::LOAD, wide, &[ptr]);
        let k16 = m.constant(wide, 16);
        let base_addr = m.value(op::I_ADD, wide, &[header, k16]);
        let base_ptr = m.value(op::CONVERT_U_TO_PTR, physical_u64, &[base_addr]);
        let base = m.value(op::LOAD, wide, &[base_ptr, ALIGNED, 8]);
        let index64 = m.value(op::U_CONVERT, wide, &[index]);
        let stride64 = m.constant(wide, u64::from(self.vertex_bytes));
        let offset = m.value(op::I_MUL, wide, &[index64, stride64]);
        let record = m.value(op::I_ADD, wide, &[base, offset]);
        for (var, byte) in std::iter::once((pos, 0)).chain(outputs) {
            let address = if byte == 0 {
                record
            } else {
                let offset = m.constant(wide, u64::from(byte));
                m.value(op::I_ADD, wide, &[record, offset])
            };
            let ptr = m.value(op::CONVERT_U_TO_PTR, physical_ptr, &[address]);
            let value = m.value(op::LOAD, f4, &[ptr, ALIGNED, 16]);
            m.emit(op::STORE, &[var, value]);
        }
        m.emit(op::BRANCH, &[exit]);
        m.label(exit);
        m.emit(op::RETURN, &[]);
        m.emit(op::FUNCTION_END, &[]);
        m.entry_point(0, function, "main", &interface);
        m.finish(5348, 1)
    }
}
