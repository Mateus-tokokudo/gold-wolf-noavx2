//! Console ray-tracing node intersection (`image_bvh_intersect_ray` and
//! `image_bvh64_intersect_ray`), emitted once per module as a shared SPIR-V
//! helper function so multi-call shaders stay compact.
//!
//! Matches `victory_shader::bvh` / `victory_shader::emit::intersect`:
//! - Box nodes (`kind == 4` f16, `kind == 5` f32): 4 child pointers + 4 AABB
//!   slab tests + optional 5-CAS distance sort.
//! - Triangle nodes (`kind < 4`): id dword at byte 60, vertex map, watertight
//!   sheared intersection returning `[t, det, v, w]` or `bvh::MISS`.
//! - Other kinds (`6`, `7`): `bvh::MISS`.

use victory_shader::bvh;
use victory_shader::resource::BvhNodes;

use super::*;

impl L<'_> {
    pub(super) fn bvh(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Image { data, addr, rsrc, dmask, a16, d16, tfe, lwe, .. } = &inst.fields else {
            unreachable!()
        };
        if *a16 || *d16 || *tfe || *lwe || *dmask != 0xf {
            return Err("a ray-tracing node test with 16-bit operands or a partial result");
        }
        let wide = inst.name() == "image_bvh64_intersect_ray";
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + k));
            }
        }
        if regs.len() != if wide { 12 } else { 11 } {
            return Err("a ray-tracing node test's operands");
        }
        let Operand::Vector { reg: dst, .. } = *data else {
            return Err("a ray-tracing node test's result");
        };
        let site = (b, i);
        let nodes = self
            .res
            .bvh
            .iter()
            .find(|n| n.0 == site)
            .map(|n| n.1)
            .ok_or("an untracked ray-tracing structure")?;
        let (sort, barycentrics) = match nodes {
            BvhNodes::Resource => (true, true),
            BvhNodes::Memory { word1, word3 } => (
                word1 & bvh::BOX_SORT != 0,
                word3 & bvh::RETURN_BARYCENTRICS != 0,
            ),
        };
        if !barycentrics {
            return Err("a ray-tracing structure that returns triangle ids");
        }

        let u = self.t.u32;
        let u64t = self.t.u64;
        let f32t = self.t.f32;
        let fvec3 = self.m.vec(f32t, 3);

        let mut xs = Vec::with_capacity(regs.len());
        for &r in &regs {
            let v = inst.read(Reg::V(r)).ok_or("an unread operand")?;
            xs.push(self.u32_of(v)?);
        }
        let pointer = xs[0];
        // owstamp:skip-begin
        // OLDWOLF_BVH_MISS_KEYS: no node is read; a box node (kind 4/5)
        // gives four empty children, any other node `bvh::MISS`, so the
        // walk ends at once with nothing hit.
        if super::super::bvh_miss() {
            let k4 = self.m.const_u32(4);
            let k6 = self.m.const_u32(6);
            let pair = self.bin(op::BITWISE_AND, u, pointer, k6);
            let is_box = self.bin(op::I_EQUAL, self.t.bool, pair, k4);
            let none = self.m.const_u32(bvh::NONE);
            let guard = self.guard(b, i)?;
            for (k, f) in bvh::MISS.into_iter().enumerate() {
                let miss = self.m.const_u32(f.to_bits());
                let w = self.m.value(op::SELECT, u, &[is_box, none, miss]);
                self.write(inst, Reg::V(dst + k as u8), w, guard)?;
            }
            return Ok(());
        }
        // owstamp:skip-end
        let pointer_high = wide.then(|| xs[1]);
        let fs: Vec<Id> = xs[1 + usize::from(wide)..]
            .iter()
            .map(|&v| self.as_float(v))
            .collect();
        let extent = fs[0];
        let origin = self.m.value(op::COMPOSITE_CONSTRUCT, fvec3, &[fs[1], fs[2], fs[3]]);
        let direction = self.m.value(op::COMPOSITE_CONSTRUCT, fvec3, &[fs[4], fs[5], fs[6]]);
        let inverse = self.m.value(op::COMPOSITE_CONSTRUCT, fvec3, &[fs[7], fs[8], fs[9]]);

        let k7 = self.m.const_u32(7);
        let kind = self.bin(op::BITWISE_AND, u, pointer, k7);

        let node_addr = match nodes {
            BvhNodes::Resource => {
                let src = self
                    .descriptor(site, Role::Resource)
                    .cloned()
                    .ok_or("an untracked ray-tracing structure")?;
                let buf = self.buf(&src)?;
                let zero = self.m.const_u32(0);
                let p64 = self.join64(pointer, pointer_high.unwrap_or(zero));
                let k3 = self.m.constant(u64t, 3);
                let k6 = self.m.constant(u64t, 6);
                let off = self.bin(op::SHIFT_RIGHT_LOGICAL, u64t, p64, k3);
                let off = self.bin(op::SHIFT_LEFT_LOGICAL, u64t, off, k6);
                let size64 = self.m.value(op::U_CONVERT, u64t, &[buf.size]);
                let k64 = self.m.constant(u64t, 64);
                let end = self.bin(op::I_ADD, u64t, off, k64);
                let fits = self.bin(op::U_LESS_THAN_EQUAL, self.t.bool, end, size64);
                let no_wrap = self.bin(op::U_LESS_THAN_EQUAL, self.t.bool, off, end);
                let zero64 = self.m.constant(u64t, 0);
                let nz = self.bin(op::I_NOT_EQUAL, self.t.bool, buf.base, zero64);
                let ok = self.bin(op::LOGICAL_AND, self.t.bool, fits, no_wrap);
                let ok = self.bin(op::LOGICAL_AND, self.t.bool, ok, nz);
                let sum = self.bin(op::I_ADD, u64t, buf.base, off);
                self.m.value(op::SELECT, u64t, &[ok, sum, zero64])
            }
            BvhNodes::Memory { .. } => {
                let Operand::Scalar { code, .. } = *rsrc else {
                    return Err("a ray-tracing structure descriptor not in SGPRs");
                };
                let w0 = self.u32_of(inst.read(Reg::S(code)).ok_or("an unread operand")?)?;
                let w1 = self.u32_of(inst.read(Reg::S(code + 1)).ok_or("an unread operand")?)?;
                let mask_ff = self.m.const_u32(0xff);
                let base_hi = self.bin(op::BITWISE_AND, u, w1, mask_ff);
                let base = self.join64(w0, base_hi);
                let k8 = self.m.constant(u64t, 8);
                let base = self.bin(op::SHIFT_LEFT_LOGICAL, u64t, base, k8);
                let zero = self.m.const_u32(0);
                let p64 = self.join64(pointer, pointer_high.unwrap_or(zero));
                let k3 = self.m.constant(u64t, 3);
                let k6 = self.m.constant(u64t, 6);
                let off = self.bin(op::SHIFT_RIGHT_LOGICAL, u64t, p64, k3);
                let off = self.bin(op::SHIFT_LEFT_LOGICAL, u64t, off, k6);
                self.bin(op::I_ADD, u64t, base, off)
            }
        };
        // owstamp:skip-begin
        // A structure named by memory: the node's title address through the
        // page directory (one lookup per 64-byte node, which never crosses a
        // 64 KiB page: the base is 256-byte aligned, the offset 64 bytes).
        // A base the code took from a table's buffer descriptor is already a
        // device address (`smem` builds those words from the records), so
        // only a base from title memory (a BLAS address in an instance
        // node) goes through the directory.
        let title_base = match (nodes, *rsrc) {
            (BvhNodes::Memory { .. }, Operand::Scalar { code, .. }) => {
                inst.read(Reg::S(code)).is_some_and(|w0| !self.host_address_value(w0))
            }
            _ => false,
        };
        if super::super::title_memory() && tmem_trace() {
            eprintln!("tmem site {:06x} {} base={}", inst.machine.offset, inst.name(), if title_base { "title" } else { "host" });
        }
        let node_addr = if title_base && super::super::title_memory() {
            let lanes = self.guard(b, i)?;
            let mapped = self.title_address(node_addr, lanes);
            let fetch = match lanes {
                Some(g) => g,
                None => self.m.const_bool(true),
            };
            self.title_count(super::super::title_memory_layout::FETCH_DWORD, fetch);
            mapped
        } else {
            node_addr
        };
        // owstamp:skip-end

        let helper = self.bvh_helper();
        let sort_id = self.m.const_u32(u32::from(sort));
        let guard = self.guard(b, i)?;
        let res_vec = if let Some(g) = guard {
            let zero = self.m.const_u32(0);
            let z4 = self.m.composite(self.t.uvec4, &[zero, zero, zero, zero]);
            let header = self.m.cur_label;
            let merge = self.begin_if(g);
            let call = self.m.value(
                op::FUNCTION_CALL,
                self.t.uvec4,
                &[helper, node_addr, kind, sort_id, extent, origin, direction, inverse],
            );
            let then_lbl = self.m.cur_label;
            self.end_if(merge);
            self.m.value(op::PHI, self.t.uvec4, &[call, then_lbl, z4, header])
        } else {
            self.m.value(
                op::FUNCTION_CALL,
                self.t.uvec4,
                &[helper, node_addr, kind, sort_id, extent, origin, direction, inverse],
            )
        };
        for k in 0..4u32 {
            let w = self.m.value(op::COMPOSITE_EXTRACT, u, &[res_vec, k]);
            self.write(inst, Reg::V(dst + k as u8), w, guard)?;
        }
        Ok(())
    }

    /// Emit (once per module) the shared SPIR-V helper function:
    /// `uvec4 bvh_intersect(u64 node_addr, u32 kind, u32 sort, f32 extent, fvec3 orig, fvec3 dir, fvec3 inv)`.
    fn bvh_helper(&mut self) -> Id {
        if let Some(id) = self.bvh_fn {
            return id;
        }
        let u = self.t.u32;
        let u64t = self.t.u64;
        let f32t = self.t.f32;
        let bt = self.t.bool;
        let fvec2 = self.m.vec(f32t, 2);
        let fvec3 = self.m.vec(f32t, 3);
        let uvec4 = self.t.uvec4;

        let fn_ty = self.m.declare(
            op::TYPE_FUNCTION,
            &[uvec4, u64t, u, u, f32t, fvec3, fvec3, fvec3],
        );
        let fn_id = self.m.id();
        self.bvh_fn = Some(fn_id);

        let saved_code = std::mem::take(&mut self.m.code);
        let saved_label = self.m.cur_label;

        self.m.emit(op::FUNCTION, &[uvec4, fn_id, 0, fn_ty]);
        let p_addr = self.m.value(op::FUNCTION_PARAMETER, u64t, &[]);
        let p_kind = self.m.value(op::FUNCTION_PARAMETER, u, &[]);
        let p_sort = self.m.value(op::FUNCTION_PARAMETER, u, &[]);
        let p_extent = self.m.value(op::FUNCTION_PARAMETER, f32t, &[]);
        let p_orig = self.m.value(op::FUNCTION_PARAMETER, fvec3, &[]);
        let p_dir = self.m.value(op::FUNCTION_PARAMETER, fvec3, &[]);
        let p_inv = self.m.value(op::FUNCTION_PARAMETER, fvec3, &[]);

        let entry_lbl = self.m.id();
        self.m.label(entry_lbl);

        let k0 = self.m.const_u32(0);
        let k1 = self.m.const_u32(1);
        let k2 = self.m.const_u32(2);
        let k3 = self.m.const_u32(3);
        let k4 = self.m.const_u32(4);
        let k5 = self.m.const_u32(5);
        let k6 = self.m.const_u32(6);
        let k15 = self.m.const_u32(15);
        let none_u = self.m.const_u32(bvh::NONE);
        let none4 = self.m.composite(uvec4, &[none_u, none_u, none_u, none_u]);
        let miss_u: [Id; 4] = bvh::MISS.map(|f| self.m.const_u32(f.to_bits()));
        let miss4 = self.m.composite(uvec4, &miss_u);
        let miss_f: [Id; 4] = bvh::MISS.map(|f| self.m.const_f32(f));

        let orig: [Id; 3] = std::array::from_fn(|a| self.m.value(op::COMPOSITE_EXTRACT, f32t, &[p_orig, a as u32]));
        let dir: [Id; 3] = std::array::from_fn(|a| self.m.value(op::COMPOSITE_EXTRACT, f32t, &[p_dir, a as u32]));
        let inv_raw: [Id; 3] = std::array::from_fn(|a| self.m.value(op::COMPOSITE_EXTRACT, f32t, &[p_inv, a as u32]));

        let pair = self.bin(op::BITWISE_AND, u, p_kind, k6);
        let is_box = self.bin(op::I_EQUAL, bt, pair, k4);
        let fallback_inv = self.m.value(op::SELECT, uvec4, &[is_box, none4, miss4]);

        let min_bda = self.m.constant(u64t, 0x1_0000);
        let valid = self.bin(op::U_GREATER_THAN_EQUAL, bt, p_addr, min_bda);

        let check_lbl = self.m.id();
        let merge_all = self.m.id();
        self.m.emit(op::SELECTION_MERGE, &[merge_all, 0]);
        self.m.emit(op::BRANCH_CONDITIONAL, &[valid, check_lbl, merge_all]);

        // Valid address branch.
        self.m.label(check_lbl);
        let node_ptr = self.m.value(op::CONVERT_U_TO_PTR, self.t.psb_words, &[p_addr]);
        let load_word = |l: &mut Self, idx: Id| -> Id {
            let p = l.m.value(op::ACCESS_CHAIN, l.t.psb_u32, &[node_ptr, k0, idx]);
            let id = l.m.id();
            l.m.emit(op::LOAD, &[u, id, p, ALIGNED, 4]);
            id
        };

        let box_lbl = self.m.id();
        let leaf_lbl = self.m.id();
        let merge_valid = self.m.id();
        self.m.emit(op::SELECTION_MERGE, &[merge_valid, 0]);
        self.m.emit(op::BRANCH_CONDITIONAL, &[is_box, box_lbl, leaf_lbl]);

        // ---- Box node (kind 4 = fp16, kind 5 = fp32) ----
        self.m.label(box_lbl);
        let children: [Id; 4] = std::array::from_fn(|n| {
            let idx = self.m.const_u32(n as u32);
            load_word(self, idx)
        });
        let is_wide = self.bin(op::I_EQUAL, bt, p_kind, k5);
        let wide_lbl = self.m.id();
        let half_lbl = self.m.id();
        let box_join = self.m.id();
        self.m.emit(op::SELECTION_MERGE, &[box_join, 0]);
        self.m.emit(op::BRANCH_CONDITIONAL, &[is_wide, wide_lbl, half_lbl]);

        self.m.label(wide_lbl);
        let mut wide_f = Vec::with_capacity(24);
        for n in 0..24u32 {
            let idx = self.m.const_u32(4 + n);
            let w = load_word(self, idx);
            wide_f.push(self.m.value(op::BITCAST, f32t, &[w]));
        }
        self.m.emit(op::BRANCH, &[box_join]);

        self.m.label(half_lbl);
        let mut half_f = Vec::with_capacity(24);
        for n in 0..12u32 {
            let idx = self.m.const_u32(4 + n);
            let w = load_word(self, idx);
            let p2 = self.m.ext(fvec2, glsl::UNPACK_HALF_2X16, &[w]);
            half_f.push(self.m.value(op::COMPOSITE_EXTRACT, f32t, &[p2, 0]));
            half_f.push(self.m.value(op::COMPOSITE_EXTRACT, f32t, &[p2, 1]));
        }
        self.m.emit(op::BRANCH, &[box_join]);

        self.m.label(box_join);
        let coords: Vec<Id> = (0..24)
            .map(|n| self.m.value(op::PHI, f32t, &[wide_f[n], wide_lbl, half_f[n], half_lbl]))
            .collect();

        let most = self.m.const_f32(f32::MAX);
        let least = self.m.const_f32(-f32::MAX);
        let inverse: [Id; 3] = inv_raw.map(|x| {
            let x = self.m.ext(f32t, glsl::FMAX, &[x, least]);
            self.m.ext(f32t, glsl::FMIN, &[x, most])
        });
        let fzero = self.m.const_f32(0.0);
        let finf = self.m.const_f32(f32::INFINITY);

        let mut ids = [none_u; 4];
        let mut dists = [finf; 4];
        for n in 0..4 {
            let bx = &coords[6 * n..6 * n + 6];
            let mut near = [fzero; 3];
            let mut far = [fzero; 3];
            for a in 0..3 {
                let lo = self.bin(op::F_SUB, f32t, bx[a], orig[a]);
                let lo = self.bin(op::F_MUL, f32t, lo, inverse[a]);
                let hi = self.bin(op::F_SUB, f32t, bx[3 + a], orig[a]);
                let hi = self.bin(op::F_MUL, f32t, hi, inverse[a]);
                near[a] = self.m.ext(f32t, glsl::FMIN, &[lo, hi]);
                far[a] = self.m.ext(f32t, glsl::FMAX, &[lo, hi]);
            }
            let enter = self.m.ext(f32t, glsl::FMAX, &[near[0], near[1]]);
            let enter = self.m.ext(f32t, glsl::FMAX, &[enter, near[2]]);
            let leave = self.m.ext(f32t, glsl::FMIN, &[far[0], far[1]]);
            let leave = self.m.ext(f32t, glsl::FMIN, &[leave, far[2]]);
            let from = self.m.ext(f32t, glsl::FMAX, &[enter, fzero]);
            let through = self.bin(op::F_ORD_GREATER_THAN_EQUAL, bt, leave, from);
            let before = self.bin(op::F_ORD_LESS_THAN, bt, enter, p_extent);
            let off = self.m.value(op::IS_NAN, bt, &[bx[0]]);
            let on = self.m.value(op::LOGICAL_NOT, bt, &[off]);
            let hit = self.bin(op::LOGICAL_AND, bt, through, before);
            let hit = self.bin(op::LOGICAL_AND, bt, hit, on);
            let child_ok = self.bin(op::I_NOT_EQUAL, bt, children[n], none_u);
            let hit = self.bin(op::LOGICAL_AND, bt, hit, child_ok);
            ids[n] = self.m.value(op::SELECT, u, &[hit, children[n], none_u]);
            dists[n] = self.m.value(op::SELECT, f32t, &[hit, enter, finf]);
        }
        let do_sort = self.bin(op::I_NOT_EQUAL, bt, p_sort, k0);
        for (a, b) in [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)] {
            let lt = self.bin(op::F_ORD_LESS_THAN, bt, dists[b], dists[a]);
            let swap = self.bin(op::LOGICAL_AND, bt, do_sort, lt);
            let (da, db) = (dists[a], dists[b]);
            dists[a] = self.m.value(op::SELECT, f32t, &[swap, db, da]);
            dists[b] = self.m.value(op::SELECT, f32t, &[swap, da, db]);
            let (ia, ib) = (ids[a], ids[b]);
            ids[a] = self.m.value(op::SELECT, u, &[swap, ib, ia]);
            ids[b] = self.m.value(op::SELECT, u, &[swap, ia, ib]);
        }
        let box_res = self.m.value(op::COMPOSITE_CONSTRUCT, uvec4, &ids);
        self.m.emit(op::BRANCH, &[merge_valid]);

        // ---- Leaf node (kind 0..3 = triangle, 6..7 = miss) ----
        self.m.label(leaf_lbl);
        let is_tri = self.bin(op::U_LESS_THAN, bt, p_kind, k4);
        let tri_lbl = self.m.id();
        let merge_leaf = self.m.id();
        self.m.emit(op::SELECTION_MERGE, &[merge_leaf, 0]);
        self.m.emit(op::BRANCH_CONDITIONAL, &[is_tri, tri_lbl, merge_leaf]);

        self.m.label(tri_lbl);
        let id_word = load_word(self, k15); // byte 60 = dword 15
        let shift = self.bin(op::SHIFT_LEFT_LOGICAL, u, p_kind, k3);
        let id_byte = self.bin(op::SHIFT_RIGHT_LOGICAL, u, id_word, shift);
        let vi = self.bin(op::BITWISE_AND, u, id_byte, k3);
        let vj = self.bin(op::SHIFT_RIGHT_LOGICAL, u, id_byte, k2);
        let vj = self.bin(op::BITWISE_AND, u, vj, k3);
        let first = self.bin(op::I_SUB, u, k3, vi);
        let first = self.bin(op::I_SUB, u, first, vj);
        let first = self.bin(op::BITWISE_AND, u, first, k3);

        let maps: [Id; 4] = std::array::from_fn(|n| self.m.const_u32(bvh::vertex_map(n as u32)));
        let is0 = self.bin(op::I_EQUAL, bt, p_kind, k0);
        let is1 = self.bin(op::I_EQUAL, bt, p_kind, k1);
        let is2 = self.bin(op::I_EQUAL, bt, p_kind, k2);
        let map = self.m.value(op::SELECT, u, &[is2, maps[2], maps[3]]);
        let map = self.m.value(op::SELECT, u, &[is1, maps[1], map]);
        let map = self.m.value(op::SELECT, u, &[is0, maps[0], map]);

        let mut verts = Vec::with_capacity(3);
        for n in [first, vi, vj] {
            let nibble = self.bin(op::SHIFT_LEFT_LOGICAL, u, n, k2);
            let vertex = self.bin(op::SHIFT_RIGHT_LOGICAL, u, map, nibble);
            let vertex = self.bin(op::BITWISE_AND, u, vertex, k15);
            let base_dw = self.bin(op::I_MUL, u, vertex, k3);
            let mut r = [fzero; 3];
            for a in 0..3u32 {
                let idx = if a == 0 {
                    base_dw
                } else {
                    let ka = self.m.const_u32(a);
                    self.bin(op::I_ADD, u, base_dw, ka)
                };
                let w = load_word(self, idx);
                let f = self.m.value(op::BITCAST, f32t, &[w]);
                r[a as usize] = self.bin(op::F_SUB, f32t, f, orig[a as usize]);
            }
            verts.push(r);
        }

        let size: [Id; 3] = dir.map(|d| self.m.ext(f32t, glsl::FABS, &[d]));
        let xy = self.bin(op::F_ORD_GREATER_THAN_EQUAL, bt, size[0], size[1]);
        let xz = self.bin(op::F_ORD_GREATER_THAN_EQUAL, bt, size[0], size[2]);
        let yz = self.bin(op::F_ORD_GREATER_THAN_EQUAL, bt, size[1], size[2]);
        let z0 = self.bin(op::LOGICAL_AND, bt, xy, xz);
        let not_xy = self.m.value(op::LOGICAL_NOT, bt, &[xy]);
        let z1 = self.bin(op::LOGICAL_AND, bt, not_xy, yz);

        let pick = |l: &mut Self, q: [Id; 3], n: usize| {
            let rest = l.m.value(op::SELECT, f32t, &[z1, q[(1 + n) % 3], q[(2 + n) % 3]]);
            l.m.value(op::SELECT, f32t, &[z0, q[n % 3], rest])
        };
        let dz = pick(self, dir, 0);
        let backwards = self.bin(op::F_ORD_LESS_THAN, bt, dz, fzero);
        let axes = |l: &mut Self, q: [Id; 3]| {
            let (x, y) = (pick(l, q, 1), pick(l, q, 2));
            [
                l.m.value(op::SELECT, f32t, &[backwards, y, x]),
                l.m.value(op::SELECT, f32t, &[backwards, x, y]),
                pick(l, q, 0),
            ]
        };
        let d = axes(self, dir);
        let sz = pick(self, inv_raw, 0);
        let sx = self.bin(op::F_MUL, f32t, d[0], sz);
        let sy = self.bin(op::F_MUL, f32t, d[1], sz);
        let mut sheared = Vec::with_capacity(3);
        for v in verts {
            let r = axes(self, v);
            let x = self.bin(op::F_MUL, f32t, sx, r[2]);
            let x = self.bin(op::F_SUB, f32t, r[0], x);
            let y = self.bin(op::F_MUL, f32t, sy, r[2]);
            let y = self.bin(op::F_SUB, f32t, r[1], y);
            let z = self.bin(op::F_MUL, f32t, sz, r[2]);
            sheared.push((x, y, z));
        }
        let [(ax, ay, az), (bx, by, bz), (cx, cy, cz)] = sheared[..] else { unreachable!() };
        let cross = |l: &mut Self, p: Id, q: Id, r: Id, s: Id| {
            let a = l.bin(op::F_MUL, f32t, p, q);
            let b = l.bin(op::F_MUL, f32t, r, s);
            l.bin(op::F_SUB, f32t, a, b)
        };
        let eu = cross(self, cx, by, cy, bx);
        let ev = cross(self, ax, cy, ay, cx);
        let ew = cross(self, bx, ay, by, ax);
        let any_cmp = |l: &mut Self, cmp_op: u16| {
            let a = l.bin(cmp_op, bt, eu, fzero);
            let b = l.bin(cmp_op, bt, ev, fzero);
            let c = l.bin(cmp_op, bt, ew, fzero);
            let a = l.bin(op::LOGICAL_OR, bt, a, b);
            l.bin(op::LOGICAL_OR, bt, a, c)
        };
        let behind = any_cmp(self, op::F_ORD_LESS_THAN);
        let before = any_cmp(self, op::F_ORD_GREATER_THAN);
        let outside = self.bin(op::LOGICAL_AND, bt, behind, before);
        let inside = self.m.value(op::LOGICAL_NOT, bt, &[outside]);
        let det = self.bin(op::F_ADD, f32t, ev, ew);
        let det = self.bin(op::F_ADD, f32t, eu, det);
        let t0 = self.bin(op::F_MUL, f32t, eu, az);
        let t1 = self.bin(op::F_MUL, f32t, ev, bz);
        let t0 = self.bin(op::F_ADD, f32t, t0, t1);
        let t2 = self.bin(op::F_MUL, f32t, ew, cz);
        let t = self.bin(op::F_ADD, f32t, t0, t2);
        let front = self.bin(op::F_ORD_GREATER_THAN, bt, det, fzero);
        let front_a = self.bin(op::F_ORD_GREATER_THAN_EQUAL, bt, t, fzero);
        let front = self.bin(op::LOGICAL_AND, bt, front, front_a);
        let back = self.bin(op::F_ORD_LESS_THAN, bt, det, fzero);
        let back_a = self.bin(op::F_ORD_LESS_THAN_EQUAL, bt, t, fzero);
        let back = self.bin(op::LOGICAL_AND, bt, back, back_a);
        let ahead = self.bin(op::LOGICAL_OR, bt, front, back);
        let hit = self.bin(op::LOGICAL_AND, bt, inside, ahead);
        let out_f = [t, det, ev, ew];
        let tri_words: [Id; 4] = std::array::from_fn(|n| {
            let f = self.m.value(op::SELECT, f32t, &[hit, out_f[n], miss_f[n]]);
            self.m.value(op::BITCAST, u, &[f])
        });
        let tri_res = self.m.value(op::COMPOSITE_CONSTRUCT, uvec4, &tri_words);
        self.m.emit(op::BRANCH, &[merge_leaf]);

        self.m.label(merge_leaf);
        let leaf_res = self.m.value(op::PHI, uvec4, &[tri_res, tri_lbl, miss4, leaf_lbl]);
        self.m.emit(op::BRANCH, &[merge_valid]);

        self.m.label(merge_valid);
        let valid_res = self.m.value(op::PHI, uvec4, &[box_res, box_join, leaf_res, merge_leaf]);
        self.m.emit(op::BRANCH, &[merge_all]);

        self.m.label(merge_all);
        let final_res = self.m.value(op::PHI, uvec4, &[valid_res, merge_valid, fallback_inv, entry_lbl]);
        self.m.emit(op::RETURN_VALUE, &[final_res]);
        self.m.emit(op::FUNCTION_END, &[]);

        let helper_words = std::mem::replace(&mut self.m.code, saved_code);
        self.m.cur_label = saved_label;
        self.m.helpers.extend_from_slice(&helper_words);
        fn_id
    }
}
// owstamp:skip-begin
/// `OLDWOLF_TMEM_TRACE=1`: print each title-memory site's choice while translating.
pub(super) fn tmem_trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_TMEM_TRACE").is_some_and(|v| v == "1"))
}

impl L<'_> {
    /// Whether the address dword `v` comes from a device address: a root
    /// buffer's address. Such an address is the host's already and must not
    /// go through the title page directory. A descriptor word read as data
    /// from a table or heap is not one: the only such address these programs
    /// use is an acceleration structure's base, whose record holds its title
    /// address (`Slot::Address`, dimension 11), so TLAS and BLAS bases are
    /// both title addresses and the traversal loop's phi stays one kind.
    /// Follows arithmetic, moves and phis back to their loads; a load from
    /// title memory or anything else counts as a title address.
    pub(super) fn host_address_value(&self, v: Value) -> bool {
        use victory_shader::ir::Reg;
        let mut defs: HashMap<Value, Site> = HashMap::new();
        let mut phis: HashMap<Value, &[Value]> = HashMap::new();
        for (b, block) in self.p.blocks.iter().enumerate() {
            for phi in &block.phis {
                phis.insert(phi.value, &phi.args);
            }
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, w) in &inst.writes {
                    defs.insert(w, (b, i));
                }
            }
        }
        let skip = |r: Reg| match r {
            Reg::Scc => true,
            Reg::S(c) => c == VCC || c == VCC + 1 || c == EXEC || c == EXEC + 1 || c == M0,
            Reg::V(_) => false,
        };
        let mut seen: HashSet<Value> = HashSet::new();
        let mut stack = vec![v];
        while let Some(v) = stack.pop() {
            if !seen.insert(v) || seen.len() > 256 {
                continue;
            }
            if let Some(args) = phis.get(&v) {
                stack.extend(args.iter().copied());
                continue;
            }
            let Some(&site) = defs.get(&v) else {
                // A root parameter on entry: a root buffer's address is the host's.
                if let Some(&(_, param, _)) = self.res.params.iter().find(|p| p.0 == v)
                    && self.native.layout.get(param).is_some_and(|e| e.root == RootType::Descriptor)
                {
                    return true;
                }
                continue;
            };
            let inst = &self.p.blocks[site.0].insts[site.1];
            let name = inst.name();
            if let Fields::Smem { .. } = inst.fields {
                continue;
            }
            let memory = ["global_", "flat_", "buffer_", "ds_", "image_", "scratch_", "tbuffer_"];
            if memory.iter().any(|p| name.starts_with(p)) || name.contains("cmp") {
                continue;
            }
            let lane_read = name.starts_with("v_readlane") || name.starts_with("v_readfirstlane");
            for &(r, rv) in &inst.reads {
                if skip(r) || (lane_read && !matches!(r, Reg::V(_))) {
                    continue;
                }
                stack.push(rv);
            }
        }
        false
    }
}
// owstamp:skip-end
