//! Vector ALU, compares and images.

use victory_shader::gfx10::Dpp;

use super::*;

// owstamp:skip-begin
/// Large enough to stand for infinity, small enough that the product of two
/// of them is still a number.
const LARGE: f32 = 4_611_686_018_427_387_904.0;

// owstamp:skip-end
/// Whether operand `k` of `inst` is a constant that is finite and not zero
/// (a legacy multiply by it is a plain one).
fn finite_nonzero(inst: &Inst, k: usize) -> bool {
    let Fields::Valu(v) = &inst.fields else { return false };
    let bits = match v.src.get(k) {
        Some(Operand::Literal(x)) => *x,
        Some(Operand::Const(c)) => match inline(*c) {
            Some(x) if *c >= 240 => x,
            Some(x) => (x as i32 as f32).to_bits(),
            None => return false,
        },
        _ => return false,
    };
    let f = f32::from_bits(bits);
    f.is_finite() && f != 0.0
}

impl L<'_> {
    pub(super) fn valu_inst(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let name = inst.name();
        let dpp = Self::valu(inst).dpp;
        let mut guard = self.guard(b, i)?;
        if self.waterfall_flatten && self.res.waterfall.compares.contains(&(b, i)) {
            // The first lane's descriptor/offset in a proven waterfall loop is
            // replaced by each lane's own (`NonUniform`), so every lane matches
            // on the first iteration (same rule as `victory-shader::emit::lower`).
            let k = self.m.const_bool(true);
            return self.lane_result(inst, k, guard);
        }
        if let Some(dpp) = dpp {
            let (s0, dg) = self.dpp_src0(inst, dpp)?;
            self.dpp_src0 = Some(s0);
            if let Some(dg) = dg {
                guard = Some(match guard {
                    Some(g) => self.bin(op::LOGICAL_AND, self.t.bool, g, dg),
                    None => dg,
                });
            }
        }
        let r = if let Some(rest) = name.strip_prefix("v_cmp_").or(name.strip_prefix("v_cmpx_")) {
            let r = self.compare(inst, rest, guard);
            if let Err(why) = r {
                for &(_, w) in &inst.writes {
                    self.lane_fail.insert(w, why);
                }
            }
            r
        } else {
            self.valu_op(inst, guard)
        };
        self.dpp_src0 = None;
        r
    }

    fn dpp_src0(&mut self, inst: &Inst, dpp: Dpp) -> Result<(Id, Option<Id>), Why> {
        let v = Self::valu(inst);
        if !self.native.wave64 && matches!(dpp, Dpp::Row { ctrl: 0x143, .. }) {
            return Err("wave32 subgroup op on wave64");
        }
        let Some(&Operand::Vector { reg, .. }) = v.src.first() else {
            return Err("a DPP operand");
        };
        let x = self.u32_of(inst.read(Reg::V(reg)).ok_or("a DPP operand")?)?;
        self.m.capability(61); // GroupNonUniform
        // owstamp:skip-begin owstamp:skip-v2-begin
        if super::super::fast_part("dpp") {
            if let Some(res) = self.dpp_src0_fast(x, dpp) {
                return Ok(res);
            }
        }
        // owstamp:skip-end owstamp:skip-v2-end
        self.m.capability(65); // GroupNonUniformShuffle
        let (u, bt) = (self.t.u32, self.t.bool);
        let lane = self.subgroup_lane();
        let (k15, kn15) = (self.m.const_u32(15), self.m.const_u32(!15));
        let row = self.bin(op::BITWISE_AND, u, lane, kn15);
        let pos = self.bin(op::BITWISE_AND, u, lane, k15);
        let (src_lane, inside, masks, bound_zero) = match dpp {
            Dpp::Lanes { sel, .. } => {
                let (k7, kn7, k3) = (self.m.const_u32(7), self.m.const_u32(!7), self.m.const_u32(3));
                let p = self.bin(op::BITWISE_AND, u, lane, k7);
                let sh = self.bin(op::I_MUL, u, p, k3);
                let sv = self.m.const_u32(sel);
                let pick = self.bin(op::SHIFT_RIGHT_LOGICAL, u, sv, sh);
                let pick = self.bin(op::BITWISE_AND, u, pick, k7);
                let base = self.bin(op::BITWISE_AND, u, lane, kn7);
                (self.bin(op::BITWISE_OR, u, base, pick), None, None, false)
            }
            Dpp::Row { ctrl, row_mask, bank_mask, bound_ctrl, .. } => {
                let n = u32::from(ctrl & 15);
                let (src, inside) = match ctrl {
                    0..=0xFF => {
                        let (k3, k1, kn3) = (self.m.const_u32(3), self.m.const_u32(1), self.m.const_u32(!3));
                        let p = self.bin(op::BITWISE_AND, u, lane, k3);
                        let sh = self.bin(op::SHIFT_LEFT_LOGICAL, u, p, k1);
                        let perm = self.m.const_u32(u32::from(ctrl));
                        let pick = self.bin(op::SHIFT_RIGHT_LOGICAL, u, perm, sh);
                        let pick = self.bin(op::BITWISE_AND, u, pick, k3);
                        let base = self.bin(op::BITWISE_AND, u, lane, kn3);
                        (self.bin(op::BITWISE_OR, u, base, pick), None)
                    }
                    0x101..=0x10F | 0x111..=0x11F => {
                        let nn = self.m.const_u32(n);
                        let left = ctrl < 0x110;
                        let s = self.bin(if left { op::I_ADD } else { op::I_SUB }, u, lane, nn);
                        let bound = if left { self.m.const_u32(16 - n) } else { nn };
                        let ok = self.bin(
                            if left { op::U_LESS_THAN } else { op::U_GREATER_THAN_EQUAL },
                            bt,
                            pos,
                            bound,
                        );
                        (s, Some(ok))
                    }
                    0x121..=0x12F => {
                        let nn = self.m.const_u32(n);
                        let t = self.bin(op::I_SUB, u, pos, nn);
                        let t = self.bin(op::BITWISE_AND, u, t, k15);
                        (self.bin(op::BITWISE_OR, u, row, t), None)
                    }
                    0x130 | 0x134 | 0x138 | 0x13C => {
                        let k1 = self.m.const_u32(1);
                        if self.native.wave64 {
                            let k63 = self.m.const_u32(63);
                            match ctrl {
                                0x130 => (self.bin(op::I_ADD, u, lane, k1), Some(self.bin(op::U_LESS_THAN, bt, lane, k63))),
                                0x134 => {
                                    let t = self.bin(op::I_ADD, u, lane, k1);
                                    (self.bin(op::BITWISE_AND, u, t, k63), None)
                                }
                                0x138 => (self.bin(op::I_SUB, u, lane, k1), Some(self.bin(op::U_GREATER_THAN_EQUAL, bt, lane, k1))),
                                _ => {
                                    let t = self.bin(op::I_SUB, u, lane, k1);
                                    (self.bin(op::BITWISE_AND, u, t, k63), None)
                                }
                            }
                        } else {
                            // Wave32 on Wave64: shift/rotate strictly within each 32-lane half.
                            let (k31, kn31) = (self.m.const_u32(31), self.m.const_u32(!31));
                            let half = self.bin(op::BITWISE_AND, u, lane, kn31);
                            let in_half = self.bin(op::BITWISE_AND, u, lane, k31);
                            match ctrl {
                                0x130 => (self.bin(op::I_ADD, u, lane, k1), Some(self.bin(op::U_LESS_THAN, bt, in_half, k31))),
                                0x134 => {
                                    let t = self.bin(op::I_ADD, u, in_half, k1);
                                    let t = self.bin(op::BITWISE_AND, u, t, k31);
                                    (self.bin(op::BITWISE_OR, u, half, t), None)
                                }
                                0x138 => (self.bin(op::I_SUB, u, lane, k1), Some(self.bin(op::U_GREATER_THAN_EQUAL, bt, in_half, k1))),
                                _ => {
                                    let t = self.bin(op::I_SUB, u, in_half, k1);
                                    let t = self.bin(op::BITWISE_AND, u, t, k31);
                                    (self.bin(op::BITWISE_OR, u, half, t), None)
                                }
                            }
                        }
                    }
                    0x140 | 0x141 => {
                        let m = self.m.const_u32(if ctrl == 0x140 { 15 } else { 7 });
                        (self.bin(op::BITWISE_XOR, u, lane, m), None)
                    }
                    0x142 => {
                        let (kn31, k15c, k16, k31) = (
                            self.m.const_u32(!31),
                            self.m.const_u32(15),
                            self.m.const_u32(16),
                            self.m.const_u32(31),
                        );
                        let half_base = self.bin(op::BITWISE_AND, u, lane, kn31);
                        let s = self.bin(op::BITWISE_OR, u, half_base, k15c);
                        let in_half = self.bin(op::BITWISE_AND, u, lane, k31);
                        let ok = self.bin(op::U_GREATER_THAN_EQUAL, bt, in_half, k16);
                        (s, Some(ok))
                    }
                    0x143 => {
                        let (k31, k32) = (self.m.const_u32(31), self.m.const_u32(32));
                        (k31, Some(self.bin(op::U_GREATER_THAN_EQUAL, bt, lane, k32)))
                    }
                    0x150..=0x15F => {
                        let nn = self.m.const_u32(n);
                        (self.bin(op::BITWISE_OR, u, row, nn), None)
                    }
                    0x160..=0x16F => {
                        let nn = self.m.const_u32(n);
                        (self.bin(op::BITWISE_XOR, u, lane, nn), None)
                    }
                    _ => return Err("a DPP lane pattern"),
                };
                let masks = (row_mask != 0xF || bank_mask != 0xF).then_some((row_mask, bank_mask));
                (src, inside, masks, bound_ctrl)
            }
        };
        let k63 = self.m.const_u32(63);
        let safe_src = self.bin(op::BITWISE_AND, u, src_lane, k63);
        let scope = self.m.const_u32(3); // Subgroup
        let mut r = self.m.value(op::GROUP_NON_UNIFORM_SHUFFLE, u, &[scope, x, safe_src]);
        let mut enable: Option<Id> = None;
        if let Some(ok) = inside {
            if bound_zero {
                let zero = self.m.const_u32(0);
                r = self.m.value(op::SELECT, u, &[ok, r, zero]);
            } else {
                enable = Some(ok);
            }
        }
        if let Some((rows, banks)) = masks {
            let (k4, k2, k3, k1, zero) = (
                self.m.const_u32(4),
                self.m.const_u32(2),
                self.m.const_u32(3),
                self.m.const_u32(1),
                self.m.const_u32(0),
            );
            let mut ri = self.bin(op::SHIFT_RIGHT_LOGICAL, u, lane, k4);
            if !self.native.wave64 {
                // Wave32 has 2 rows per 32-lane half (rows 0..1 repeat in lanes 32..63).
                ri = self.bin(op::BITWISE_AND, u, ri, k1);
            }
            let rm = self.m.const_u32(u32::from(rows));
            let rb = self.bin(op::SHIFT_RIGHT_LOGICAL, u, rm, ri);
            let rb = self.bin(op::BITWISE_AND, u, rb, k1);
            let row_ok = self.bin(op::I_NOT_EQUAL, bt, rb, zero);

            let bi = self.bin(op::SHIFT_RIGHT_LOGICAL, u, lane, k2);
            let bi = self.bin(op::BITWISE_AND, u, bi, k3);
            let bm = self.m.const_u32(u32::from(banks));
            let bb = self.bin(op::SHIFT_RIGHT_LOGICAL, u, bm, bi);
            let bb = self.bin(op::BITWISE_AND, u, bb, k1);
            let bank_ok = self.bin(op::I_NOT_EQUAL, bt, bb, zero);

            let mask_ok = self.bin(op::LOGICAL_AND, bt, row_ok, bank_ok);
            enable = Some(match enable {
                Some(e) => self.bin(op::LOGICAL_AND, bt, e, mask_ok),
                None => mask_ok,
            });
        }
        Ok((r, enable))
    }

    fn mask_of(&mut self, inst: &Inst, op: Option<&Operand>) -> Result<Id, Why> {
        let code = match op {
            Some(Operand::Scalar { code, .. }) => *code,
            _ => VCC,
        };
        let v = inst.read(Reg::S(code)).ok_or("a lane mask operand")?;
        if let Some(&m) = self.st.masks.get(&v) {
            return self.boolean(m);
        }
        // Fallback: constant or computed 64-bit mask stored as scalar data.
        let lo = self.u32_of(v).map_err(|_| "an untracked lane mask")?;
        let hi = match inst.read(Reg::S(code + 1)) {
            Some(h) => self.u32_of(h).unwrap_or_else(|_| self.m.const_u32(0)),
            None => self.m.const_u32(0),
        };
        // owstamp:skip-begin owstamp:skip-v2-begin
        if self.single_wave32_cs() {
            let (u, bt) = (self.t.u32, self.t.bool);
            let lane = self.subgroup_lane();
            let (k1, zero) = (self.m.const_u32(1), self.m.const_u32(0));
            let shifted = self.bin(op::SHIFT_RIGHT_LOGICAL, u, lo, lane);
            let bit = self.bin(op::BITWISE_AND, u, shifted, k1);
            return Ok(self.bin(op::I_NOT_EQUAL, bt, bit, zero));
        }
        // owstamp:skip-end owstamp:skip-v2-end
        let (u, bt) = (self.t.u32, self.t.bool);
        let lane = self.subgroup_lane();
        let (k32, k31, k1, zero) = (
            self.m.const_u32(32),
            self.m.const_u32(31),
            self.m.const_u32(1),
            self.m.const_u32(0),
        );
        let in_lo = self.bin(op::U_LESS_THAN, bt, lane, k32);
        let word = self.m.value(op::SELECT, u, &[in_lo, lo, hi]);
        let bit_idx = self.bin(op::BITWISE_AND, u, lane, k31);
        let shifted = self.bin(op::SHIFT_RIGHT_LOGICAL, u, word, bit_idx);
        let bit = self.bin(op::BITWISE_AND, u, shifted, k1);
        Ok(self.bin(op::I_NOT_EQUAL, bt, bit, zero))
    }

    fn valu_op(&mut self, inst: &Inst, guard: Option<Id>) -> Result<(), Why> {
        let name = inst.name();
        let v = Self::valu(inst);
        let (u, f32t, bt) = (self.t.u32, self.t.f32, self.t.bool);
        macro_rules! f {
            ($k:expr) => {
                self.fsrc(inst, $k)?
            };
        }
        macro_rules! s {
            ($k:expr) => {
                self.src(inst, $k)?
            };
        }
        let float = |l: &mut Self, r: Id| l.write_f(inst, r, guard);
        let int = |l: &mut Self, r: Id| l.write_i(inst, r, guard);
        let old_dst = |l: &mut Self| -> Result<Id, Why> {
            let Some(Operand::Vector { reg, .. }) = v.dst else {
                return Err("an accumulator");
            };
            let o = inst.read(Reg::V(reg)).ok_or("an accumulator")?;
            l.f32_of(o)
        };
        match name {
            "v_nop" => Ok(()),
            "v_dot4c_i32_i8" | "v_dot4_i32_i8" if self.repair_gaps => {
                let compact = name == "v_dot4c_i32_i8";
                let mut sources = [s!(0), s!(1)];
                let acc = if compact {
                    let Some(Operand::Vector { reg, .. }) = v.dst else {
                        return Err("a packed byte dot destination outside VGPRs");
                    };
                    self.u32_of(inst.read(Reg::V(reg)).ok_or("a packed byte dot accumulator")?)?
                } else {
                    for (k, source) in sources.iter_mut().enumerate() {
                        let low = u32::from(v.opsel >> k & 1) * 16;
                        let high = u32::from(v.opsel_hi >> k & 1) * 16;
                        if (low, high) != (0, 16) {
                            let n16 = self.m.const_u32(16);
                            let at_lo = self.m.const_u32(low);
                            let at_hi = self.m.const_u32(high);
                            let lo = self.m.value(op::BIT_FIELD_U_EXTRACT, u, &[*source, at_lo, n16]);
                            let hi = self.m.value(op::BIT_FIELD_U_EXTRACT, u, &[*source, at_hi, n16]);
                            let hi = self.bin(op::SHIFT_LEFT_LOGICAL, u, hi, n16);
                            *source = self.bin(op::BITWISE_OR, u, lo, hi);
                        }
                    }
                    s!(2)
                };
                let width = self.m.const_u32(8);
                let zero = self.m.const_u32(0);
                let mut dot = zero;
                for lane in 0..4 {
                    let shift = self.m.const_u32(8 * lane);
                    let a = self.m.value(op::BIT_FIELD_S_EXTRACT, u, &[sources[0], shift, width]);
                    let b = self.m.value(op::BIT_FIELD_S_EXTRACT, u, &[sources[1], shift, width]);
                    let product = self.bin(op::I_MUL, u, a, b);
                    dot = self.bin(op::I_ADD, u, dot, product);
                }
                let result = if v.clamp && !compact {
                    let wide = self.m.ty(Type::Int(64, true));
                    let a = self.m.value(op::S_CONVERT, wide, &[acc]);
                    let b = self.m.value(op::S_CONVERT, wide, &[dot]);
                    let sum = self.bin(op::I_ADD, wide, a, b);
                    let min = self.m.constant(wide, i64::from(i32::MIN) as u64);
                    let max = self.m.constant(wide, i64::from(i32::MAX) as u64);
                    let below = self.bin(op::S_LESS_THAN, bt, sum, min);
                    let above = self.bin(op::S_GREATER_THAN, bt, sum, max);
                    let sum = self.m.value(op::SELECT, wide, &[below, min, sum]);
                    let sum = self.m.value(op::SELECT, wide, &[above, max, sum]);
                    self.m.value(op::S_CONVERT, u, &[sum])
                } else {
                    self.bin(op::I_ADD, u, acc, dot)
                };
                int(self, result)
            }
            "v_mov_b32" => {
                if v.abs != 0 || v.neg != 0 || v.clamp || v.omod != 0 {
                    let a = f!(0);
                    return float(self, a);
                }
                let a = s!(0);
                int(self, a)
            }
            "v_add_f32" | "v_sub_f32" | "v_subrev_f32" | "v_mul_f32" | "v_mul_legacy_f32" | "v_max_f32"
            | "v_min_f32" => {
                let (a, bb) = (f!(0), f!(1));
                let r = match name {
                    "v_add_f32" => self.bin(op::F_ADD, f32t, a, bb),
                    "v_sub_f32" => self.bin(op::F_SUB, f32t, a, bb),
                    "v_subrev_f32" => self.bin(op::F_SUB, f32t, bb, a),
                    "v_mul_f32" => self.bin(op::F_MUL, f32t, a, bb),
                    "v_mul_legacy_f32" => self.legacy_mul(inst, a, bb),
                    "v_max_f32" => self.m.ext(f32t, glsl::FMAX, &[a, bb]),
                    _ => self.m.ext(f32t, glsl::FMIN, &[a, bb]),
                };
                float(self, r)
            }
            "v_fma_f32" | "v_fmaak_f32" | "v_fmamk_f32" | "v_mad_f32" | "v_madak_f32" | "v_madmk_f32"
            | "v_mad_legacy_f32" => {
                let (a, bb, c) = (f!(0), f!(1), f!(2));
                let r = if name.starts_with("v_fma") {
                    self.m.ext(f32t, glsl::FMA, &[a, bb, c])
                } else if name == "v_mad_legacy_f32" {
                    let p = self.legacy_mul(inst, a, bb);
                    self.bin(op::F_ADD, f32t, p, c)
                } else {
                    let p = self.bin(op::F_MUL, f32t, a, bb);
                    self.bin(op::F_ADD, f32t, p, c)
                };
                float(self, r)
            }
            "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => {
                // VOP3P mixed precision: opsel_hi selects f16 (opsel high half),
                // neg_hi is abs, neg is negate.
                let fvec2 = self.m.vec(f32t, 2);
                let mut xs = Vec::with_capacity(3);
                for k in 0..3 {
                    let op = *v.src.get(k).ok_or("a missing operand")?;
                    let mut x = if v.opsel_hi >> k & 1 != 0 {
                        let raw = self.f16_operand(inst, &op)?;
                        // owstamp:skip-begin owstamp:skip-v2-begin
                        let cached_pair = super::super::fast_part("locals").then(|| self.unpack_half_cached(raw));
                        if let Some(pair) = cached_pair {
                            self.m.value(op::COMPOSITE_EXTRACT, f32t, &[pair, u32::from(v.opsel >> k & 1)])
                        } else {
                        // owstamp:skip-end owstamp:skip-v2-end
                        let pair = self.m.ext(fvec2, glsl::UNPACK_HALF_2X16, &[raw]);
                        self.m.value(op::COMPOSITE_EXTRACT, f32t, &[pair, u32::from(v.opsel >> k & 1)])
                        // owstamp:skip-begin owstamp:skip-v2-begin
                        }
                        // owstamp:skip-end owstamp:skip-v2-end
                    } else {
                        let raw = self.operand(inst, &op)?;
                        self.as_float(raw)
                    };
                    if v.neg_hi >> k & 1 != 0 {
                        x = self.m.ext(f32t, glsl::FABS, &[x]);
                    }
                    if v.neg >> k & 1 != 0 {
                        x = self.m.value(op::F_NEGATE, f32t, &[x]);
                    }
                    xs.push(x);
                }
                let mut r = self.m.ext(f32t, glsl::FMA, &[xs[0], xs[1], xs[2]]);
                if name == "v_fma_mix_f32" {
                    return float(self, r);
                }
                if v.clamp {
                    let (z, o) = (self.m.const_f32(0.0), self.m.const_f32(1.0));
                    r = self.m.ext(f32t, glsl::FCLAMP, &[r, z, o]);
                }
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a mixed-precision result");
                };
                let zf = self.m.const_f32(0.0);
                let v2 = self.m.value(op::COMPOSITE_CONSTRUCT, fvec2, &[r, zf]);
                let h = self.m.ext(u, glsl::PACK_HALF_2X16, &[v2]);
                let old = inst
                    .read(Reg::V(reg))
                    .map(|o| self.old_u32_or_zero(o))
                    .unwrap_or_else(|| self.m.const_u32(0));
                let (off, k16) = (
                    self.m.const_u32(if name == "v_fma_mixhi_f16" { 16 } else { 0 }),
                    self.m.const_u32(16),
                );
                let res = self.m.value(op::BIT_FIELD_INSERT, u, &[old, h, off, k16]);
                self.write(inst, Reg::V(reg), res, guard)
            }
            "v_mov_b16" | "v_lshlrev_b16" | "v_lshrrev_b16" | "v_ashrrev_i16" | "v_add_nc_u16"
            | "v_sub_nc_u16" | "v_subrev_nc_u16" | "v_mul_lo_u16" | "v_max_u16" | "v_min_u16"
            | "v_max_i16" | "v_min_i16" | "v_and_b16" | "v_or_b16" | "v_xor_b16" | "v_mad_u16"
            | "v_mad_i16" => {
                let k0 = self.m.const_u32(0);
                let k15 = self.m.const_u32(15);
                let k16 = self.m.const_u32(16);
                let r = match name {
                    "v_mov_b16" => {
                        let mut a = self.half_src(inst, 0)?;
                        if v.abs & 1 != 0 {
                            let m = self.m.const_u32(0x7FFF);
                            a = self.bin(op::BITWISE_AND, u, a, m);
                        }
                        if v.neg & 1 != 0 {
                            let s = self.m.const_u32(0x8000);
                            a = self.bin(op::BITWISE_XOR, u, a, s);
                        }
                        a
                    }
                    "v_lshlrev_b16" | "v_lshrrev_b16" | "v_ashrrev_i16" => {
                        let a = self.half_src(inst, 0)?;
                        let mut bb = self.half_src(inst, 1)?;
                        let sh = self.bin(op::BITWISE_AND, u, a, k15);
                        if name == "v_ashrrev_i16" {
                            bb = self.m.value(op::BIT_FIELD_S_EXTRACT, u, &[bb, k0, k16]);
                            self.bin(op::SHIFT_RIGHT_ARITHMETIC, u, bb, sh)
                        } else if name == "v_lshlrev_b16" {
                            self.bin(op::SHIFT_LEFT_LOGICAL, u, bb, sh)
                        } else {
                            self.bin(op::SHIFT_RIGHT_LOGICAL, u, bb, sh)
                        }
                    }
                    "v_add_nc_u16" => {
                        let (a, bb) = (self.half_src(inst, 0)?, self.half_src(inst, 1)?);
                        self.bin(op::I_ADD, u, a, bb)
                    }
                    "v_sub_nc_u16" => {
                        let (a, bb) = (self.half_src(inst, 0)?, self.half_src(inst, 1)?);
                        self.bin(op::I_SUB, u, a, bb)
                    }
                    "v_subrev_nc_u16" => {
                        let (a, bb) = (self.half_src(inst, 0)?, self.half_src(inst, 1)?);
                        self.bin(op::I_SUB, u, bb, a)
                    }
                    "v_mul_lo_u16" => {
                        let (a, bb) = (self.half_src(inst, 0)?, self.half_src(inst, 1)?);
                        self.bin(op::I_MUL, u, a, bb)
                    }
                    "v_and_b16" => {
                        let (a, bb) = (self.half_src(inst, 0)?, self.half_src(inst, 1)?);
                        self.bin(op::BITWISE_AND, u, a, bb)
                    }
                    "v_or_b16" => {
                        let (a, bb) = (self.half_src(inst, 0)?, self.half_src(inst, 1)?);
                        self.bin(op::BITWISE_OR, u, a, bb)
                    }
                    "v_xor_b16" => {
                        let (a, bb) = (self.half_src(inst, 0)?, self.half_src(inst, 1)?);
                        self.bin(op::BITWISE_XOR, u, a, bb)
                    }
                    "v_max_u16" | "v_min_u16" | "v_max_i16" | "v_min_i16" => {
                        let (mut a, mut bb) = (self.half_src(inst, 0)?, self.half_src(inst, 1)?);
                        if name.ends_with("_i16") {
                            a = self.m.value(op::BIT_FIELD_S_EXTRACT, u, &[a, k0, k16]);
                            bb = self.m.value(op::BIT_FIELD_S_EXTRACT, u, &[bb, k0, k16]);
                        }
                        let which = match name {
                            "v_max_u16" => glsl::UMAX,
                            "v_min_u16" => glsl::UMIN,
                            "v_max_i16" => glsl::SMAX,
                            _ => glsl::SMIN,
                        };
                        self.m.ext(u, which, &[a, bb])
                    }
                    _ => {
                        // v_mad_u16 / v_mad_i16
                        let (mut a, mut bb, mut c) = (
                            self.half_src(inst, 0)?,
                            self.half_src(inst, 1)?,
                            self.half_src(inst, 2)?,
                        );
                        if name == "v_mad_i16" {
                            a = self.m.value(op::BIT_FIELD_S_EXTRACT, u, &[a, k0, k16]);
                            bb = self.m.value(op::BIT_FIELD_S_EXTRACT, u, &[bb, k0, k16]);
                            c = self.m.value(op::BIT_FIELD_S_EXTRACT, u, &[c, k0, k16]);
                        }
                        let p = self.bin(op::I_MUL, u, a, bb);
                        self.bin(op::I_ADD, u, p, c)
                    }
                };
                self.write_half(inst, r, guard)
            }
            "v_add_f16" | "v_sub_f16" | "v_subrev_f16" | "v_mul_f16" | "v_max_f16" | "v_min_f16"
            | "v_fma_f16" | "v_fmac_f16" | "v_mad_f16" | "v_max3_f16" | "v_min3_f16" | "v_med3_f16"
            | "v_rcp_f16" | "v_rsq_f16" | "v_sqrt_f16" | "v_exp_f16" | "v_log_f16" | "v_sin_f16"
            | "v_cos_f16" | "v_floor_f16" | "v_ceil_f16" | "v_trunc_f16" | "v_rndne_f16"
            | "v_fract_f16" | "v_cvt_f16_u16" | "v_cvt_f16_i16" => {
                let mut f = match name {
                    "v_add_f16" => {
                        let (a, bb) = (self.half_fsrc(inst, 0)?, self.half_fsrc(inst, 1)?);
                        self.bin(op::F_ADD, f32t, a, bb)
                    }
                    "v_sub_f16" => {
                        let (a, bb) = (self.half_fsrc(inst, 0)?, self.half_fsrc(inst, 1)?);
                        self.bin(op::F_SUB, f32t, a, bb)
                    }
                    "v_subrev_f16" => {
                        let (a, bb) = (self.half_fsrc(inst, 0)?, self.half_fsrc(inst, 1)?);
                        self.bin(op::F_SUB, f32t, bb, a)
                    }
                    "v_mul_f16" => {
                        let (a, bb) = (self.half_fsrc(inst, 0)?, self.half_fsrc(inst, 1)?);
                        self.bin(op::F_MUL, f32t, a, bb)
                    }
                    "v_max_f16" => {
                        let (a, bb) = (self.half_fsrc(inst, 0)?, self.half_fsrc(inst, 1)?);
                        self.m.ext(f32t, glsl::FMAX, &[a, bb])
                    }
                    "v_min_f16" => {
                        let (a, bb) = (self.half_fsrc(inst, 0)?, self.half_fsrc(inst, 1)?);
                        self.m.ext(f32t, glsl::FMIN, &[a, bb])
                    }
                    "v_fma_f16" | "v_mad_f16" => {
                        let (a, bb, c) = (
                            self.half_fsrc(inst, 0)?,
                            self.half_fsrc(inst, 1)?,
                            self.half_fsrc(inst, 2)?,
                        );
                        self.m.ext(f32t, glsl::FMA, &[a, bb, c])
                    }
                    "v_fmac_f16" => {
                        let (a, bb) = (self.half_fsrc(inst, 0)?, self.half_fsrc(inst, 1)?);
                        let Some(Operand::Vector { reg, .. }) = v.dst else {
                            return Err("an accumulator");
                        };
                        let raw = inst
                            .read(Reg::V(reg))
                            .map(|o| self.old_u32_or_zero(o))
                            .unwrap_or_else(|| self.m.const_u32(0));
                        let fvec2 = self.m.vec(f32t, 2);
                        let pair = self.m.ext(fvec2, glsl::UNPACK_HALF_2X16, &[raw]);
                        let c = self.m.value(op::COMPOSITE_EXTRACT, f32t, &[pair, u32::from(v.opsel >> 3 & 1)]);
                        self.m.ext(f32t, glsl::FMA, &[a, bb, c])
                    }
                    "v_max3_f16" | "v_min3_f16" | "v_med3_f16" => {
                        let (a, bb, c) = (
                            self.half_fsrc(inst, 0)?,
                            self.half_fsrc(inst, 1)?,
                            self.half_fsrc(inst, 2)?,
                        );
                        match name {
                            "v_max3_f16" => {
                                let x = self.m.ext(f32t, glsl::FMAX, &[a, bb]);
                                self.m.ext(f32t, glsl::FMAX, &[x, c])
                            }
                            "v_min3_f16" => {
                                let x = self.m.ext(f32t, glsl::FMIN, &[a, bb]);
                                self.m.ext(f32t, glsl::FMIN, &[x, c])
                            }
                            _ => {
                                let lo = self.m.ext(f32t, glsl::FMIN, &[a, bb]);
                                let hi = self.m.ext(f32t, glsl::FMAX, &[a, bb]);
                                let hi = self.m.ext(f32t, glsl::FMIN, &[hi, c]);
                                self.m.ext(f32t, glsl::FMAX, &[lo, hi])
                            }
                        }
                    }
                    "v_cvt_f16_u16" => {
                        let a = self.half_src(inst, 0)?;
                        self.m.value(op::CONVERT_U_TO_F, f32t, &[a])
                    }
                    "v_cvt_f16_i16" => {
                        let a = self.half_src(inst, 0)?;
                        let (k0, k16) = (self.m.const_u32(0), self.m.const_u32(16));
                        let a = self.m.value(op::BIT_FIELD_S_EXTRACT, u, &[a, k0, k16]);
                        self.m.value(op::CONVERT_S_TO_F, f32t, &[a])
                    }
                    _ => {
                        let a = self.half_fsrc(inst, 0)?;
                        match name {
                            "v_rcp_f16" => {
                                let one = self.m.const_f32(1.0);
                                self.bin(op::F_DIV, f32t, one, a)
                            }
                            "v_rsq_f16" => self.m.ext(f32t, glsl::INVERSE_SQRT, &[a]),
                            "v_sqrt_f16" => self.m.ext(f32t, glsl::SQRT, &[a]),
                            "v_exp_f16" => self.m.ext(f32t, glsl::EXP2, &[a]),
                            "v_log_f16" => self.m.ext(f32t, glsl::LOG2, &[a]),
                            "v_floor_f16" => self.m.ext(f32t, glsl::FLOOR, &[a]),
                            "v_ceil_f16" => self.m.ext(f32t, glsl::CEIL, &[a]),
                            "v_trunc_f16" => self.m.ext(f32t, glsl::TRUNC, &[a]),
                            "v_rndne_f16" => self.m.ext(f32t, glsl::ROUND_EVEN, &[a]),
                            "v_fract_f16" => self.m.ext(f32t, glsl::FRACT, &[a]),
                            _ => {
                                let k = self.m.const_f32(std::f32::consts::TAU);
                                let x = self.bin(op::F_MUL, f32t, a, k);
                                let which = if name == "v_sin_f16" { glsl::SIN } else { glsl::COS };
                                self.m.ext(f32t, which, &[x])
                            }
                        }
                    }
                };
                if v.omod != 0 {
                    let k = [1.0f32, 2.0, 4.0, 0.5][usize::from(v.omod)];
                    let c = self.m.const_f32(k);
                    f = self.bin(op::F_MUL, f32t, f, c);
                }
                if v.clamp {
                    let (z, o) = (self.m.const_f32(0.0), self.m.const_f32(1.0));
                    f = self.m.ext(f32t, glsl::FCLAMP, &[f, z, o]);
                }
                let fvec2 = self.m.vec(f32t, 2);
                let zf = self.m.const_f32(0.0);
                let v2 = self.m.value(op::COMPOSITE_CONSTRUCT, fvec2, &[f, zf]);
                let h = self.m.ext(u, glsl::PACK_HALF_2X16, &[v2]);
                self.write_half(inst, h, guard)
            }
            "v_cvt_u16_f16" | "v_cvt_i16_f16" | "v_cvt_norm_i16_f16" | "v_cvt_norm_u16_f16" => {
                let a = self.half_fsrc(inst, 0)?;
                let r = match name {
                    "v_cvt_u16_f16" => {
                        let (z, top) = (self.m.const_f32(0.0), self.m.const_f32(65535.0));
                        let c = self.m.ext(f32t, glsl::NMAX, &[a, z]);
                        let c = self.m.ext(f32t, glsl::FMIN, &[c, top]);
                        self.m.value(op::CONVERT_F_TO_U, u, &[c])
                    }
                    "v_cvt_i16_f16" => {
                        let (lo, hi) = (self.m.const_f32(-32768.0), self.m.const_f32(32767.0));
                        let c = self.m.ext(f32t, glsl::FCLAMP, &[a, lo, hi]);
                        let nan = self.m.value(op::IS_NAN, bt, &[a]);
                        let z = self.m.const_f32(0.0);
                        let c = self.m.value(op::SELECT, f32t, &[nan, z, c]);
                        self.m.value(op::CONVERT_F_TO_S, u, &[c])
                    }
                    "v_cvt_norm_u16_f16" => {
                        let (z, one, scale) = (
                            self.m.const_f32(0.0),
                            self.m.const_f32(1.0),
                            self.m.const_f32(65535.0),
                        );
                        let c = self.m.ext(f32t, glsl::FCLAMP, &[a, z, one]);
                        let nan = self.m.value(op::IS_NAN, bt, &[a]);
                        let c = self.m.value(op::SELECT, f32t, &[nan, z, c]);
                        let s = self.bin(op::F_MUL, f32t, c, scale);
                        let s = self.m.ext(f32t, glsl::ROUND_EVEN, &[s]);
                        self.m.value(op::CONVERT_F_TO_U, u, &[s])
                    }
                    _ => {
                        let (lo, hi, scale, z) = (
                            self.m.const_f32(-1.0),
                            self.m.const_f32(1.0),
                            self.m.const_f32(32767.0),
                            self.m.const_f32(0.0),
                        );
                        let c = self.m.ext(f32t, glsl::FCLAMP, &[a, lo, hi]);
                        let nan = self.m.value(op::IS_NAN, bt, &[a]);
                        let c = self.m.value(op::SELECT, f32t, &[nan, z, c]);
                        let s = self.bin(op::F_MUL, f32t, c, scale);
                        let s = self.m.ext(f32t, glsl::ROUND_EVEN, &[s]);
                        self.m.value(op::CONVERT_F_TO_S, u, &[s])
                    }
                };
                self.write_half(inst, r, guard)
            }
            "v_add_f64" | "v_mul_f64" | "v_min_f64" | "v_max_f64" | "v_fma_f64" => {
                self.m.capability(10); // Float64
                let f64t = self.m.ty(Type::Float(64));
                let a = self.f64_src(inst, 0)?;
                let bb = self.f64_src(inst, 1)?;
                let mut r = match name {
                    "v_add_f64" => self.bin(op::F_ADD, f64t, a, bb),
                    "v_mul_f64" => self.bin(op::F_MUL, f64t, a, bb),
                    "v_min_f64" => self.m.ext(f64t, glsl::FMIN, &[a, bb]),
                    "v_max_f64" => self.m.ext(f64t, glsl::FMAX, &[a, bb]),
                    _ => {
                        let c = self.f64_src(inst, 2)?;
                        self.m.ext(f64t, glsl::FMA, &[a, bb, c])
                    }
                };
                if v.omod != 0 {
                    let k = [1.0f64, 2.0, 4.0, 0.5][usize::from(v.omod)];
                    let c = self.const_f64(k);
                    r = self.bin(op::F_MUL, f64t, r, c);
                }
                if v.clamp {
                    let (z, o) = (self.const_f64(0.0), self.const_f64(1.0));
                    r = self.m.ext(f64t, glsl::FCLAMP, &[r, z, o]);
                }
                let bits = self.m.value(op::BITCAST, self.t.u64, &[r]);
                let v2 = self.m.value(op::BITCAST, self.t.uvec2, &[bits]);
                let rl = self.m.value(op::COMPOSITE_EXTRACT, u, &[v2, 0]);
                let rh = self.m.value(op::COMPOSITE_EXTRACT, u, &[v2, 1]);
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a 64-bit result outside VGPRs");
                };
                self.write(inst, Reg::V(reg), rl, guard)?;
                self.write(inst, Reg::V(reg + 1), rh, guard)
            }
            "v_cvt_f32_f64" => {
                self.m.capability(10); // Float64
                let a = self.f64_src(inst, 0)?;
                let f = self.m.value(op::F_CONVERT, f32t, &[a]);
                float(self, f)
            }
            "v_cvt_f64_f32" | "v_cvt_f64_i32" | "v_cvt_f64_u32" => {
                self.m.capability(10); // Float64
                let f64t = self.m.ty(Type::Float(64));
                let r = match name {
                    "v_cvt_f64_f32" => {
                        let a = f!(0);
                        self.m.value(op::F_CONVERT, f64t, &[a])
                    }
                    "v_cvt_f64_i32" => {
                        let a = s!(0);
                        self.m.value(op::CONVERT_S_TO_F, f64t, &[a])
                    }
                    _ => {
                        let a = s!(0);
                        self.m.value(op::CONVERT_U_TO_F, f64t, &[a])
                    }
                };
                let bits = self.m.value(op::BITCAST, self.t.u64, &[r]);
                let v2 = self.m.value(op::BITCAST, self.t.uvec2, &[bits]);
                let rl = self.m.value(op::COMPOSITE_EXTRACT, u, &[v2, 0]);
                let rh = self.m.value(op::COMPOSITE_EXTRACT, u, &[v2, 1]);
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a 64-bit result outside VGPRs");
                };
                self.write(inst, Reg::V(reg), rl, guard)?;
                self.write(inst, Reg::V(reg + 1), rh, guard)
            }
            _ if name.starts_with("v_pk_") => self.packed16(inst, &name[5..], guard),
            "v_movrels_b32" | "v_movreld_b32" | "v_movrelsd_b32" => {
                let m0 = self.u32_of(inst.read(Reg::S(M0)).ok_or("M0")?)?;
                let (Some(&Operand::Vector { reg: sreg, .. }), Some(Operand::Vector { reg: dreg, .. })) =
                    (v.src.first(), v.dst)
                else {
                    return Err("an M0-relative move");
                };
                let indexed_src = name != "v_movreld_b32";
                let value = if indexed_src {
                    let mut r = self.m.const_u32(0);
                    for k in 0..=255u8.saturating_sub(sreg) {
                        let Some(x) = inst.read(Reg::V(sreg + k)) else {
                            break;
                        };
                        let x = self.u32_of(x)?;
                        let kk = self.m.const_u32(u32::from(k));
                        let is = self.bin(op::I_EQUAL, bt, m0, kk);
                        r = self.m.value(op::SELECT, u, &[is, x, r]);
                    }
                    r
                } else {
                    s!(0)
                };
                if name == "v_movrels_b32" {
                    return int(self, value);
                }
                for k in 0..=255u8.saturating_sub(dreg) {
                    if inst.write(Reg::V(dreg + k)).is_none() {
                        break;
                    }
                    let old = inst
                        .read(Reg::V(dreg + k))
                        .map(|o| self.old_u32_or_zero(o))
                        .unwrap_or_else(|| self.m.const_u32(0));
                    let kk = self.m.const_u32(u32::from(k));
                    let is = self.bin(op::I_EQUAL, bt, m0, kk);
                    let x = self.m.value(op::SELECT, u, &[is, value, old]);
                    self.write(inst, Reg::V(dreg + k), x, guard)?;
                }
                Ok(())
            }
            "v_writelane_b32" => {
                let (a, lane_op) = (s!(0), s!(1));
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a lane write");
                };
                let old = inst
                    .read(Reg::V(reg))
                    .map(|o| self.old_u32_or_zero(o))
                    .unwrap_or_else(|| self.m.const_u32(0));
                let mask = self.m.const_u32(if self.native.wave64 { 63 } else { 31 });
                let lane_raw = self.subgroup_lane();
                let me = self.bin(op::BITWISE_AND, u, lane_raw, mask);
                let target = self.bin(op::BITWISE_AND, u, lane_op, mask);
                let is = self.bin(op::I_EQUAL, bt, me, target);
                let r = self.m.value(op::SELECT, u, &[is, a, old]);
                // v_writelane_b32 ignores EXEC mask.
                self.write(inst, Reg::V(reg), r, None)
            }
            "v_cvt_f32_f16" => {
                let f = self.half_fsrc(inst, 0)?;
                float(self, f)
            }
            "v_cvt_f16_f32" => {
                let mut f = f!(0);
                if v.omod != 0 {
                    let k = [1.0f32, 2.0, 4.0, 0.5][usize::from(v.omod)];
                    let c = self.m.const_f32(k);
                    f = self.bin(op::F_MUL, f32t, f, c);
                }
                if v.clamp {
                    let (z, o) = (self.m.const_f32(0.0), self.m.const_f32(1.0));
                    f = self.m.ext(f32t, glsl::FCLAMP, &[f, z, o]);
                }
                let fvec2 = self.m.vec(f32t, 2);
                let zf = self.m.const_f32(0.0);
                let v2 = self.m.value(op::COMPOSITE_CONSTRUCT, fvec2, &[f, zf]);
                let h = self.m.ext(u, glsl::PACK_HALF_2X16, &[v2]);
                self.write_half(inst, h, guard)
            }
            "v_cvt_pkrtz_f16_f32" => {
                let (a, bb) = (f!(0), f!(1));
                let fvec2 = self.m.vec(f32t, 2);
                let v2 = self.m.value(op::COMPOSITE_CONSTRUCT, fvec2, &[a, bb]);
                let r = self.m.ext(u, glsl::PACK_HALF_2X16, &[v2]);
                int(self, r)
            }
            "v_pack_b32_f16" => {
                let mut halves = [0u32; 2];
                for k in 0..2 {
                    let mut h = self.half_src(inst, k)?;
                    if v.abs >> k & 1 != 0 {
                        let m = self.m.const_u32(0x7FFF);
                        h = self.bin(op::BITWISE_AND, u, h, m);
                    }
                    if v.neg >> k & 1 != 0 {
                        let s = self.m.const_u32(0x8000);
                        h = self.bin(op::BITWISE_XOR, u, h, s);
                    }
                    halves[k] = h;
                }
                let k16 = self.m.const_u32(16);
                let r = self.m.value(op::BIT_FIELD_INSERT, u, &[halves[0], halves[1], k16, k16]);
                int(self, r)
            }
            "v_cvt_pk_u8_f32" => {
                let a = f!(0);
                let (bb, cc) = (s!(1), s!(2));
                let a = self.m.ext(f32t, glsl::ROUND_EVEN, &[a]);
                let (z, top) = (self.m.const_f32(0.0), self.m.const_f32(255.0));
                let a = self.m.ext(f32t, glsl::FCLAMP, &[a, z, top]);
                let x = self.m.value(op::CONVERT_F_TO_U, u, &[a]);
                let (k3, k8) = (self.m.const_u32(3), self.m.const_u32(8));
                let idx = self.bin(op::BITWISE_AND, u, bb, k3);
                let off = self.bin(op::SHIFT_LEFT_LOGICAL, u, idx, k3);
                let r = self.m.value(op::BIT_FIELD_INSERT, u, &[cc, x, off, k8]);
                int(self, r)
            }
            "v_swap_b32" => {
                let (Some(Operand::Vector { reg: r0, .. }), Some(&Operand::Vector { reg: r1, .. })) =
                    (v.dst, v.src.first())
                else {
                    return Err("v_swap_b32");
                };
                let a = self.u32_of(inst.read(Reg::V(r0)).ok_or("an unread operand")?)?;
                let bb = self.u32_of(inst.read(Reg::V(r1)).ok_or("an unread operand")?)?;
                self.write(inst, Reg::V(r0), bb, guard)?;
                self.write(inst, Reg::V(r1), a, guard)
            }
            "v_fmac_f32" | "v_mac_f32" | "v_mac_legacy_f32" | "v_fmac_legacy_f32" => {
                let (a, bb) = (f!(0), f!(1));
                let c = old_dst(self)?;
                let r = match name {
                    "v_fmac_f32" => self.m.ext(f32t, glsl::FMA, &[a, bb, c]),
                    "v_mac_f32" => {
                        let p = self.bin(op::F_MUL, f32t, a, bb);
                        self.bin(op::F_ADD, f32t, p, c)
                    }
                    _ => {
                        let p = self.legacy_mul(inst, a, bb);
                        self.bin(op::F_ADD, f32t, p, c)
                    }
                };
                float(self, r)
            }
            "v_ldexp_f32" if super::compute_value_fixes() => {
                let (mantissa, exponent) = (f!(0), s!(1));
                let i32_ty = self.m.ty(Type::Int(32, true));
                let exponent = self.m.value(op::BITCAST, i32_ty, &[exponent]);
                let result = self.m.ext(f32t, glsl::LDEXP, &[mantissa, exponent]);
                float(self, result)
            }
            "v_exp_f32" | "v_log_f32" | "v_rcp_f32" | "v_rsq_f32" | "v_sqrt_f32" | "v_fract_f32" | "v_floor_f32"
            | "v_ceil_f32" | "v_trunc_f32" | "v_rndne_f32" | "v_sin_f32" | "v_cos_f32" | "v_rcp_iflag_f32"
            | "v_exp_legacy_f32" | "v_log_legacy_f32" | "v_rcp_legacy_f32" | "v_rsq_legacy_f32" => {
                let a = f!(0);
                let r = match name {
                    "v_exp_f32" | "v_exp_legacy_f32" => self.m.ext(f32t, glsl::EXP2, &[a]),
                    "v_log_f32" | "v_log_legacy_f32" => self.m.ext(f32t, glsl::LOG2, &[a]),
                    "v_rcp_f32" | "v_rcp_iflag_f32" | "v_rcp_legacy_f32" => {
                        let one = self.m.const_f32(1.0);
                        self.bin(op::F_DIV, f32t, one, a)
                    }
                    "v_rsq_f32" | "v_rsq_legacy_f32" => self.m.ext(f32t, glsl::INVERSE_SQRT, &[a]),
                    "v_sqrt_f32" => self.m.ext(f32t, glsl::SQRT, &[a]),
                    "v_fract_f32" => self.m.ext(f32t, glsl::FRACT, &[a]),
                    "v_floor_f32" => self.m.ext(f32t, glsl::FLOOR, &[a]),
                    "v_ceil_f32" => self.m.ext(f32t, glsl::CEIL, &[a]),
                    "v_trunc_f32" => self.m.ext(f32t, glsl::TRUNC, &[a]),
                    "v_rndne_f32" => self.m.ext(f32t, glsl::ROUND_EVEN, &[a]),
                    // The argument is in turns.
                    _ => {
                        let k = self.m.const_f32(std::f32::consts::TAU);
                        let x = self.bin(op::F_MUL, f32t, a, k);
                        let which = if name == "v_sin_f32" { glsl::SIN } else { glsl::COS };
                        self.m.ext(f32t, which, &[x])
                    }
                };
                // owstamp:skip-begin
                let r = self.finite(inst, r);
                // owstamp:skip-end
                float(self, r)
            }
            "v_cubeid_f32" | "v_cubesc_f32" | "v_cubetc_f32" | "v_cubema_f32" => {
                let (x, y, z) = (f!(0), f!(1), f!(2));
                // owstamp:skip-begin owstamp:skip-v2-begin
                if super::super::fast_part("cube") {
                    let r = self.cube_fast(name, x, y, z);
                    return float(self, r);
                }
                // owstamp:skip-end owstamp:skip-v2-end
                let ax = self.m.ext(f32t, glsl::FABS, &[x]);
                let ay = self.m.ext(f32t, glsl::FABS, &[y]);
                let az = self.m.ext(f32t, glsl::FABS, &[z]);
                let zx = self.bin(op::F_ORD_GREATER_THAN_EQUAL, bt, az, ax);
                let zy = self.bin(op::F_ORD_GREATER_THAN_EQUAL, bt, az, ay);
                let zmaj = self.bin(op::LOGICAL_AND, bt, zx, zy);
                let ymaj = self.bin(op::F_ORD_GREATER_THAN_EQUAL, bt, ay, ax);
                let zero = self.m.const_f32(0.0);
                let r = match name {
                    "v_cubema_f32" => {
                        let m = self.m.value(op::SELECT, f32t, &[ymaj, ay, ax]);
                        let m = self.m.value(op::SELECT, f32t, &[zmaj, az, m]);
                        let two = self.m.const_f32(2.0);
                        self.bin(op::F_MUL, f32t, m, two)
                    }
                    "v_cubeid_f32" => {
                        let nz = self.bin(op::F_ORD_LESS_THAN, bt, z, zero);
                        let ny = self.bin(op::F_ORD_LESS_THAN, bt, y, zero);
                        let nx = self.bin(op::F_ORD_LESS_THAN, bt, x, zero);
                        let (f0, f1, f2, f3, f4, f5) = (
                            self.m.const_f32(0.0),
                            self.m.const_f32(1.0),
                            self.m.const_f32(2.0),
                            self.m.const_f32(3.0),
                            self.m.const_f32(4.0),
                            self.m.const_f32(5.0),
                        );
                        let zf = self.m.value(op::SELECT, f32t, &[nz, f5, f4]);
                        let yf = self.m.value(op::SELECT, f32t, &[ny, f3, f2]);
                        let xf = self.m.value(op::SELECT, f32t, &[nx, f1, f0]);
                        let m = self.m.value(op::SELECT, f32t, &[ymaj, yf, xf]);
                        self.m.value(op::SELECT, f32t, &[zmaj, zf, m])
                    }
                    "v_cubesc_f32" => {
                        let nz = self.bin(op::F_ORD_LESS_THAN, bt, z, zero);
                        let nx = self.bin(op::F_ORD_LESS_THAN, bt, x, zero);
                        let neg_x = self.m.value(op::F_NEGATE, f32t, &[x]);
                        let neg_z = self.m.value(op::F_NEGATE, f32t, &[z]);
                        let zs = self.m.value(op::SELECT, f32t, &[nz, neg_x, x]);
                        let xs = self.m.value(op::SELECT, f32t, &[nx, z, neg_z]);
                        let m = self.m.value(op::SELECT, f32t, &[ymaj, x, xs]);
                        self.m.value(op::SELECT, f32t, &[zmaj, zs, m])
                    }
                    _ => {
                        let ny = self.bin(op::F_ORD_LESS_THAN, bt, y, zero);
                        let neg_y = self.m.value(op::F_NEGATE, f32t, &[y]);
                        let neg_z = self.m.value(op::F_NEGATE, f32t, &[z]);
                        let yt = self.m.value(op::SELECT, f32t, &[ny, neg_z, z]);
                        let m = self.m.value(op::SELECT, f32t, &[ymaj, yt, neg_y]);
                        self.m.value(op::SELECT, f32t, &[zmaj, neg_y, m])
                    }
                };
                float(self, r)
            }
            "v_med3_f32" | "v_min3_f32" | "v_max3_f32" => {
                let (a, bb, c) = (f!(0), f!(1), f!(2));
                let r = match name {
                    "v_med3_f32" => {
                        let lo = self.m.ext(f32t, glsl::FMIN, &[a, bb]);
                        let hi = self.m.ext(f32t, glsl::FMAX, &[a, bb]);
                        let hi = self.m.ext(f32t, glsl::FMIN, &[hi, c]);
                        self.m.ext(f32t, glsl::FMAX, &[lo, hi])
                    }
                    "v_min3_f32" => {
                        let x = self.m.ext(f32t, glsl::FMIN, &[a, bb]);
                        self.m.ext(f32t, glsl::FMIN, &[x, c])
                    }
                    _ => {
                        let x = self.m.ext(f32t, glsl::FMAX, &[a, bb]);
                        self.m.ext(f32t, glsl::FMAX, &[x, c])
                    }
                };
                float(self, r)
            }
            "v_cvt_f32_u32" | "v_cvt_f32_i32" => {
                let a = s!(0);
                let o = if name == "v_cvt_f32_u32" { op::CONVERT_U_TO_F } else { op::CONVERT_S_TO_F };
                let r = self.m.value(o, f32t, &[a]);
                float(self, r)
            }
            "v_cvt_u32_f32" | "v_cvt_i32_f32" | "v_cvt_flr_i32_f32" | "v_cvt_rpi_i32_f32" => {
                let mut a = f!(0);
                if name == "v_cvt_flr_i32_f32" {
                    a = self.m.ext(f32t, glsl::FLOOR, &[a]);
                } else if name == "v_cvt_rpi_i32_f32" {
                    let h = self.m.const_f32(0.5);
                    let x = self.bin(op::F_ADD, f32t, a, h);
                    a = self.m.ext(f32t, glsl::FLOOR, &[x]);
                }
                // owstamp:skip-begin owstamp:skip-v2-begin
                if super::super::fast_part("cvt")
                    && let Some(r) = self.cvt_const_int_from_f32(inst, name)
                {
                    return int(self, r);
                }
                // owstamp:skip-end owstamp:skip-v2-end
                let r = if name == "v_cvt_u32_f32" {
                    // Saturating, NaN to 0, as the hardware.
                    let (z, top) = (self.m.const_f32(0.0), self.m.const_f32(4_294_967_040.0));
                    let c = self.m.ext(f32t, glsl::NMAX, &[a, z]);
                    let c = self.m.ext(f32t, glsl::FMIN, &[c, top]);
                    self.m.value(op::CONVERT_F_TO_U, u, &[c])
                } else {
                    let (lo, hi) = (self.m.const_f32(-2_147_483_648.0), self.m.const_f32(2_147_483_520.0));
                    let c = self.m.ext(f32t, glsl::FCLAMP, &[a, lo, hi]);
                    let nan = self.m.value(op::IS_NAN, bt, &[a]);
                    let z = self.m.const_f32(0.0);
                    let c = self.m.value(op::SELECT, f32t, &[nan, z, c]);
                    self.m.value(op::CONVERT_F_TO_S, u, &[c])
                };
                int(self, r)
            }
            "v_cndmask_b32" => {
                let mask = self.mask_of(inst, v.src.get(2))?;
                let (a, bb) = if v.abs != 0 || v.neg != 0 {
                    let (a, bb) = (f!(0), f!(1));
                    (self.as_u32(a), self.as_u32(bb))
                } else {
                    (s!(0), s!(1))
                };
                let r = self.m.value(op::SELECT, u, &[mask, bb, a]);
                int(self, r)
            }
            "v_add_nc_u32" | "v_add_u32" | "v_sub_nc_u32" | "v_sub_u32" | "v_subrev_nc_u32" | "v_subrev_u32"
            | "v_mul_lo_u32" | "v_mul_u32_u24" | "v_mul_i32_i24" | "v_mul_hi_u32" | "v_mul_hi_i32"
            | "v_lshlrev_b32" | "v_lshrrev_b32" | "v_ashrrev_i32" | "v_and_b32" | "v_or_b32" | "v_xor_b32"
            | "v_xnor_b32" | "v_min_u32" | "v_max_u32" | "v_min_i32" | "v_max_i32" | "v_bfm_b32"
            | "v_lshl_b32" | "v_lshr_b32" | "v_ashr_i32" => {
                let (a, bb) = (s!(0), s!(1));
                let k31 = self.m.const_u32(31);
                let r = match name {
                    "v_add_nc_u32" | "v_add_u32" => self.bin(op::I_ADD, u, a, bb),
                    "v_sub_nc_u32" | "v_sub_u32" => self.bin(op::I_SUB, u, a, bb),
                    "v_subrev_nc_u32" | "v_subrev_u32" => self.bin(op::I_SUB, u, bb, a),
                    "v_mul_lo_u32" => self.bin(op::I_MUL, u, a, bb),
                    "v_mul_u32_u24" | "v_mul_i32_i24" => {
                        let (z, k24) = (self.m.const_u32(0), self.m.const_u32(24));
                        let o = if name == "v_mul_u32_u24" {
                            op::BIT_FIELD_U_EXTRACT
                        } else {
                            op::BIT_FIELD_S_EXTRACT
                        };
                        let a = self.m.value(o, u, &[a, z, k24]);
                        let bb = self.m.value(o, u, &[bb, z, k24]);
                        self.bin(op::I_MUL, u, a, bb)
                    }
                    "v_mul_hi_u32" | "v_mul_hi_i32" => {
                        let st = self.m.declare_struct2(u);
                        let o = if name == "v_mul_hi_u32" { op::U_MUL_EXTENDED } else { op::S_MUL_EXTENDED };
                        let w = self.m.value(o, st, &[a, bb]);
                        self.m.value(op::COMPOSITE_EXTRACT, u, &[w, 1])
                    }
                    "v_lshlrev_b32" | "v_lshrrev_b32" | "v_ashrrev_i32" => {
                        let n = self.bin(op::BITWISE_AND, u, a, k31);
                        let o = match name {
                            "v_lshlrev_b32" => op::SHIFT_LEFT_LOGICAL,
                            "v_lshrrev_b32" => op::SHIFT_RIGHT_LOGICAL,
                            _ => op::SHIFT_RIGHT_ARITHMETIC,
                        };
                        self.bin(o, u, bb, n)
                    }
                    "v_lshl_b32" | "v_lshr_b32" | "v_ashr_i32" => {
                        let n = self.bin(op::BITWISE_AND, u, bb, k31);
                        let o = match name {
                            "v_lshl_b32" => op::SHIFT_LEFT_LOGICAL,
                            "v_lshr_b32" => op::SHIFT_RIGHT_LOGICAL,
                            _ => op::SHIFT_RIGHT_ARITHMETIC,
                        };
                        self.bin(o, u, a, n)
                    }
                    "v_and_b32" => self.bin(op::BITWISE_AND, u, a, bb),
                    "v_or_b32" => self.bin(op::BITWISE_OR, u, a, bb),
                    "v_xor_b32" => self.bin(op::BITWISE_XOR, u, a, bb),
                    "v_xnor_b32" => {
                        let x = self.bin(op::BITWISE_XOR, u, a, bb);
                        self.m.value(op::NOT, u, &[x])
                    }
                    "v_min_u32" => self.m.ext(u, glsl::UMIN, &[a, bb]),
                    "v_max_u32" => self.m.ext(u, glsl::UMAX, &[a, bb]),
                    "v_min_i32" => self.m.ext(u, glsl::SMIN, &[a, bb]),
                    "v_max_i32" => self.m.ext(u, glsl::SMAX, &[a, bb]),
                    _ => {
                        // v_bfm_b32: ((1 << a) - 1) << b
                        let n = self.bin(op::BITWISE_AND, u, a, k31);
                        let one = self.m.const_u32(1);
                        let x = self.bin(op::SHIFT_LEFT_LOGICAL, u, one, n);
                        let x = self.bin(op::I_SUB, u, x, one);
                        let s = self.bin(op::BITWISE_AND, u, bb, k31);
                        self.bin(op::SHIFT_LEFT_LOGICAL, u, x, s)
                    }
                };
                int(self, r)
            }
            "v_not_b32" | "v_bfrev_b32" | "v_bcnt_u32_b32" | "v_ffbl_b32" | "v_ffbh_u32" | "v_ffbh_i32"
            | "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" => {
                let a = s!(0);
                let r = match name {
                    "v_not_b32" => self.m.value(op::NOT, u, &[a]),
                    "v_bfrev_b32" => self.m.value(op::BIT_REVERSE, u, &[a]),
                    "v_bcnt_u32_b32" => {
                        let c = self.m.value(op::BIT_COUNT, u, &[a]);
                        let bb = s!(1);
                        self.bin(op::I_ADD, u, c, bb)
                    }
                    "v_ffbl_b32" => self.m.ext(u, glsl::FIND_I_LSB, &[a]),
                    "v_ffbh_u32" | "v_ffbh_i32" => {
                        let which = if name == "v_ffbh_u32" { glsl::FIND_U_MSB } else { glsl::FIND_S_MSB };
                        let msb = self.m.ext(u, which, &[a]);
                        let k31 = self.m.const_u32(31);
                        let r = self.bin(op::I_SUB, u, k31, msb);
                        let m1 = self.m.const_u32(u32::MAX);
                        let none = self.bin(op::I_EQUAL, bt, msb, m1);
                        self.m.value(op::SELECT, u, &[none, m1, r])
                    }
                    _ => {
                        let byte = u32::from(name.as_bytes()[name.len() - 1] - b'0');
                        let (at, k8) = (self.m.const_u32(8 * byte), self.m.const_u32(8));
                        let x = self.m.value(op::BIT_FIELD_U_EXTRACT, u, &[a, at, k8]);
                        let f = self.m.value(op::CONVERT_U_TO_F, f32t, &[x]);
                        return float(self, f);
                    }
                };
                int(self, r)
            }
            "v_lshl_add_u32" | "v_add_lshl_u32" | "v_lshl_or_b32" | "v_and_or_b32" | "v_or3_b32" | "v_add3_u32"
            | "v_xad_u32" | "v_xor3_b32" | "v_bfe_u32" | "v_bfe_i32" | "v_bfi_b32" | "v_min3_u32" | "v_max3_u32"
            | "v_min3_i32" | "v_max3_i32" | "v_med3_u32" | "v_med3_i32" | "v_mad_u32_u24" | "v_mad_i32_i24"
            | "v_alignbit_b32" | "v_alignbyte_b32" | "v_perm_b32" | "v_mad_u32_u16" | "v_lerp_u8" => {
                let (a, bb, c) = (s!(0), s!(1), s!(2));
                let k31 = self.m.const_u32(31);
                let r = match name {
                    "v_lshl_add_u32" => {
                        let n = self.bin(op::BITWISE_AND, u, bb, k31);
                        let x = self.bin(op::SHIFT_LEFT_LOGICAL, u, a, n);
                        self.bin(op::I_ADD, u, x, c)
                    }
                    "v_add_lshl_u32" => {
                        let x = self.bin(op::I_ADD, u, a, bb);
                        let n = self.bin(op::BITWISE_AND, u, c, k31);
                        self.bin(op::SHIFT_LEFT_LOGICAL, u, x, n)
                    }
                    "v_lshl_or_b32" => {
                        let n = self.bin(op::BITWISE_AND, u, bb, k31);
                        let x = self.bin(op::SHIFT_LEFT_LOGICAL, u, a, n);
                        self.bin(op::BITWISE_OR, u, x, c)
                    }
                    "v_and_or_b32" => {
                        let x = self.bin(op::BITWISE_AND, u, a, bb);
                        self.bin(op::BITWISE_OR, u, x, c)
                    }
                    "v_or3_b32" => {
                        let x = self.bin(op::BITWISE_OR, u, a, bb);
                        self.bin(op::BITWISE_OR, u, x, c)
                    }
                    "v_xor3_b32" => {
                        let x = self.bin(op::BITWISE_XOR, u, a, bb);
                        self.bin(op::BITWISE_XOR, u, x, c)
                    }
                    "v_add3_u32" => {
                        let x = self.bin(op::I_ADD, u, a, bb);
                        self.bin(op::I_ADD, u, x, c)
                    }
                    "v_xad_u32" => {
                        let x = self.bin(op::BITWISE_XOR, u, a, bb);
                        self.bin(op::I_ADD, u, x, c)
                    }
                    "v_bfe_u32" | "v_bfe_i32" => {
                        let off = self.bin(op::BITWISE_AND, u, bb, k31);
                        let w = self.bin(op::BITWISE_AND, u, c, k31);
                        // A width of 0 gives 0; offset + width past 32 reads
                        // what is there.
                        let o = if name == "v_bfe_u32" { op::BIT_FIELD_U_EXTRACT } else { op::BIT_FIELD_S_EXTRACT };
                        // owstamp:skip-begin owstamp:skip-v2-begin
                        let fast_bfe = if super::super::fast_part("buf")
                            && let (Some(oc), Some(wc)) =
                                (self.m.const_u32_val(off), self.m.const_u32_val(w))
                        {
                            let eff = wc.min(32 - oc);
                            if eff == 0 {
                                Some(self.m.const_u32(0))
                            } else if name == "v_bfe_u32" && oc == 0 && eff < 32 {
                                let mask = self.m.const_u32((1u32 << eff) - 1);
                                Some(self.bin(op::BITWISE_AND, u, a, mask))
                            } else {
                                let ew = self.m.const_u32(eff);
                                Some(self.m.value(o, u, &[a, off, ew]))
                            }
                        } else {
                            None
                        };
                        if let Some(res) = fast_bfe {
                            res
                        } else {
                        // owstamp:skip-end owstamp:skip-v2-end
                        let k32 = self.m.const_u32(32);
                        let room = self.bin(op::I_SUB, u, k32, off);
                        let w = self.m.ext(u, glsl::UMIN, &[w, room]);
                        self.m.value(o, u, &[a, off, w])
                        // owstamp:skip-begin owstamp:skip-v2-begin
                        }
                        // owstamp:skip-end owstamp:skip-v2-end
                    }
                    "v_bfi_b32" => {
                        let x = self.bin(op::BITWISE_AND, u, a, bb);
                        // owstamp:skip-begin owstamp:skip-v2-begin
                        let na = if super::super::fast_part("buf")
                            && let Some(av) = self.m.const_u32_val(a)
                        {
                            self.m.const_u32(!av)
                        } else {
                        // owstamp:skip-end owstamp:skip-v2-end
                        let na = self.m.value(op::NOT, u, &[a]);
                        // owstamp:skip-begin owstamp:skip-v2-begin
                            na
                        };
                        // owstamp:skip-end owstamp:skip-v2-end
                        let y = self.bin(op::BITWISE_AND, u, na, c);
                        self.bin(op::BITWISE_OR, u, x, y)
                    }
                    "v_min3_u32" | "v_max3_u32" | "v_min3_i32" | "v_max3_i32" => {
                        let which = match name {
                            "v_min3_u32" => glsl::UMIN,
                            "v_max3_u32" => glsl::UMAX,
                            "v_min3_i32" => glsl::SMIN,
                            _ => glsl::SMAX,
                        };
                        let x = self.m.ext(u, which, &[a, bb]);
                        self.m.ext(u, which, &[x, c])
                    }
                    "v_med3_u32" | "v_med3_i32" => {
                        let (mn, mx) = if name == "v_med3_u32" {
                            (glsl::UMIN, glsl::UMAX)
                        } else {
                            (glsl::SMIN, glsl::SMAX)
                        };
                        let lo = self.m.ext(u, mn, &[a, bb]);
                        let hi = self.m.ext(u, mx, &[a, bb]);
                        let hi = self.m.ext(u, mn, &[hi, c]);
                        self.m.ext(u, mx, &[lo, hi])
                    }
                    "v_mad_u32_u24" | "v_mad_i32_i24" => {
                        let (z, k24) = (self.m.const_u32(0), self.m.const_u32(24));
                        let o = if name == "v_mad_u32_u24" {
                            op::BIT_FIELD_U_EXTRACT
                        } else {
                            op::BIT_FIELD_S_EXTRACT
                        };
                        let a = self.m.value(o, u, &[a, z, k24]);
                        let bb = self.m.value(o, u, &[bb, z, k24]);
                        let x = self.bin(op::I_MUL, u, a, bb);
                        self.bin(op::I_ADD, u, x, c)
                    }
                    "v_mad_u32_u16" => {
                        let (z, k16) = (self.m.const_u32(0), self.m.const_u32(16));
                        // owstamp:skip-begin owstamp:skip-v2-begin
                        // op_sel asks for the upper half of a source. Four programs of the caches
                        // were made without it (f1ce9783, 07256d17, c95ac0b3, 1d538af3): theirs are
                        // the files of `OLDWOLF_SPIRV_V4_FIRST`, so the stamp stays.
                        let a = if v.opsel & 1 != 0 { self.bin(op::SHIFT_RIGHT_LOGICAL, u, a, k16) } else { a };
                        let bb = if v.opsel & 2 != 0 { self.bin(op::SHIFT_RIGHT_LOGICAL, u, bb, k16) } else { bb };
                        // owstamp:skip-end owstamp:skip-v2-end
                        let a = self.m.value(op::BIT_FIELD_U_EXTRACT, u, &[a, z, k16]);
                        let bb = self.m.value(op::BIT_FIELD_U_EXTRACT, u, &[bb, z, k16]);
                        let x = self.bin(op::I_MUL, u, a, bb);
                        self.bin(op::I_ADD, u, x, c)
                    }
                    "v_alignbit_b32" | "v_alignbyte_b32" => {
                        // ({a, b} >> shift) low dword.
                        let n = if name == "v_alignbit_b32" {
                            self.bin(op::BITWISE_AND, u, c, k31)
                        } else {
                            let k3 = self.m.const_u32(3);
                            let k = self.bin(op::BITWISE_AND, u, c, k3);
                            self.bin(op::SHIFT_LEFT_LOGICAL, u, k, k3)
                        };
                        let wide = self.join64(bb, a);
                        let n64 = self.m.value(op::U_CONVERT, self.t.u64, &[n]);
                        let x = self.bin(op::SHIFT_RIGHT_LOGICAL, self.t.u64, wide, n64);
                        self.m.value(op::U_CONVERT, u, &[x])
                    }
                    "v_perm_b32" => {
                        // Byte i of result from {a, bb} (bb low) by selector byte c[8i..8i+8].
                        let const_sel = match v.src.get(2) {
                            Some(&Operand::Literal(x)) => Some(x),
                            Some(&Operand::Const(k)) => inline(k),
                            _ => None,
                        };
                        let mut r = self.m.const_u32(0);
                        let k8 = self.m.const_u32(8);
                        if let Some(sel) = const_sel {
                            for i in 0..4u32 {
                                let pick = (sel >> (8 * i)) & 0xFF;
                                let byte = match pick {
                                    0..=7 => {
                                        let (src, n) = if pick < 4 { (bb, pick) } else { (a, pick - 4) };
                                        let at = self.m.const_u32(8 * n);
                                        self.m.value(op::BIT_FIELD_U_EXTRACT, u, &[src, at, k8])
                                    }
                                    8..=11 => {
                                        let src = if pick < 10 { bb } else { a };
                                        let bit = if pick % 2 == 0 { 15 } else { 31 };
                                        let at = self.m.const_u32(bit);
                                        let k1 = self.m.const_u32(1);
                                        self.m.value(op::BIT_FIELD_S_EXTRACT, u, &[src, at, k1])
                                    }
                                    12 => continue,
                                    _ => self.m.const_u32(0xFF),
                                };
                                let off = self.m.const_u32(8 * i);
                                r = self.m.value(op::BIT_FIELD_INSERT, u, &[r, byte, off, k8]);
                            }
                        } else {
                            let (k0, k1, k3, k4, k12, kff) = (
                                self.m.const_u32(0),
                                self.m.const_u32(1),
                                self.m.const_u32(3),
                                self.m.const_u32(4),
                                self.m.const_u32(12),
                                self.m.const_u32(0xFF),
                            );
                            for i in 0..4u32 {
                                let off = self.m.const_u32(8 * i);
                                let sel = self.m.value(op::BIT_FIELD_U_EXTRACT, u, &[c, off, k8]);
                                let hi = self.bin(op::BITWISE_AND, u, sel, k4);
                                let is_hi = self.bin(op::I_NOT_EQUAL, bt, hi, k0);
                                let word = self.m.value(op::SELECT, u, &[is_hi, a, bb]);
                                let idx = self.bin(op::BITWISE_AND, u, sel, k3);
                                let bit_off = self.bin(op::SHIFT_LEFT_LOGICAL, u, idx, k3);
                                let mut byte = self.m.value(op::BIT_FIELD_U_EXTRACT, u, &[word, bit_off, k8]);
                                for (n, src, bit) in [(8u32, bb, 15u32), (9, bb, 31), (10, a, 15), (11, a, 31)] {
                                    let kb = self.m.const_u32(bit);
                                    let s = self.m.value(op::BIT_FIELD_S_EXTRACT, u, &[src, kb, k1]);
                                    let kn = self.m.const_u32(n);
                                    let eq = self.bin(op::I_EQUAL, bt, sel, kn);
                                    byte = self.m.value(op::SELECT, u, &[eq, s, byte]);
                                }
                                let eq12 = self.bin(op::I_EQUAL, bt, sel, k12);
                                byte = self.m.value(op::SELECT, u, &[eq12, k0, byte]);
                                let gt12 = self.bin(op::U_GREATER_THAN, bt, sel, k12);
                                byte = self.m.value(op::SELECT, u, &[gt12, kff, byte]);
                                r = self.m.value(op::BIT_FIELD_INSERT, u, &[r, byte, off, k8]);
                            }
                        }
                        r
                    }
                    _ => return Err(name),
                };
                int(self, r)
            }
            "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32" | "v_add_co_ci_u32" | "v_sub_co_ci_u32"
            | "v_subrev_co_ci_u32" => {
                let (mut a, mut bb) = (s!(0), s!(1));
                if name.contains("subrev") {
                    std::mem::swap(&mut a, &mut bb);
                }
                let is_add = name.starts_with("v_add");
                let st = self.m.declare_struct2(u);
                let zero = self.m.const_u32(0);
                let one = self.m.const_u32(1);
                let op_ab = if is_add { op::I_ADD_CARRY } else { op::I_SUB_BORROW };
                let p0 = self.m.value(op_ab, st, &[a, bb]);
                let mut res = self.m.value(op::COMPOSITE_EXTRACT, u, &[p0, 0]);
                let c0 = self.m.value(op::COMPOSITE_EXTRACT, u, &[p0, 1]);
                let mut carry = self.bin(op::I_NOT_EQUAL, bt, c0, zero);
                if name.ends_with("_ci_u32") {
                    let cin = self.mask_of(inst, v.src.get(2))?;
                    let cin_u = self.m.value(op::SELECT, u, &[cin, one, zero]);
                    let p1 = self.m.value(op_ab, st, &[res, cin_u]);
                    res = self.m.value(op::COMPOSITE_EXTRACT, u, &[p1, 0]);
                    let c1 = self.m.value(op::COMPOSITE_EXTRACT, u, &[p1, 1]);
                    let cb1 = self.bin(op::I_NOT_EQUAL, bt, c1, zero);
                    carry = self.bin(op::LOGICAL_OR, bt, carry, cb1);
                }
                int(self, res)?;
                let carry_code = match v.carry {
                    Some(Operand::Scalar { code, .. }) => Some(code),
                    None if name.ends_with("_ci_u32") => Some(VCC),
                    _ => None,
                };
                if let Some(code) = carry_code {
                    self.write_lane_mask(inst, code, carry, guard)?;
                }
                for &(_, w) in &inst.writes {
                    self.vals.entry(w).or_insert(Val::Missing("a lane mask read as data"));
                }
                Ok(())
            }
            "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64" => {
                let n = s!(0);
                let Some(&op1) = v.src.get(1) else { return Err("a missing operand") };
                let (lo, hi) = self.read_v64(inst, &op1)?;
                let k63 = self.m.const_u32(63);
                let sh = self.bin(op::BITWISE_AND, u, n, k63);
                let sh64 = self.m.value(op::U_CONVERT, self.t.u64, &[sh]);
                let wide = self.join64(lo, hi);
                let o = match name {
                    "v_lshlrev_b64" => op::SHIFT_LEFT_LOGICAL,
                    "v_lshrrev_b64" => op::SHIFT_RIGHT_LOGICAL,
                    _ => op::SHIFT_RIGHT_ARITHMETIC,
                };
                let r64 = self.bin(o, self.t.u64, wide, sh64);
                let v2 = self.m.value(op::BITCAST, self.t.uvec2, &[r64]);
                let rl = self.m.value(op::COMPOSITE_EXTRACT, u, &[v2, 0]);
                let rh = self.m.value(op::COMPOSITE_EXTRACT, u, &[v2, 1]);
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a 64-bit result outside VGPRs");
                };
                self.write(inst, Reg::V(reg), rl, guard)?;
                self.write(inst, Reg::V(reg + 1), rh, guard)
            }
            "v_mad_u64_u32" => {
                let (a, bb) = (s!(0), s!(1));
                let Some(&op2) = v.src.get(2) else { return Err("a missing operand") };
                let (cl, ch) = self.read_v64(inst, &op2)?;
                let a64 = self.m.value(op::U_CONVERT, self.t.u64, &[a]);
                let b64 = self.m.value(op::U_CONVERT, self.t.u64, &[bb]);
                let p64 = self.bin(op::I_MUL, self.t.u64, a64, b64);
                let c64 = self.join64(cl, ch);
                let r64 = self.bin(op::I_ADD, self.t.u64, p64, c64);
                let v2 = self.m.value(op::BITCAST, self.t.uvec2, &[r64]);
                let rl = self.m.value(op::COMPOSITE_EXTRACT, u, &[v2, 0]);
                let rh = self.m.value(op::COMPOSITE_EXTRACT, u, &[v2, 1]);
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a 64-bit result outside VGPRs");
                };
                self.write(inst, Reg::V(reg), rl, guard)?;
                self.write(inst, Reg::V(reg + 1), rh, guard)?;
                if let Some(Operand::Scalar { code, .. }) = v.carry {
                    let carry = self.bin(op::U_LESS_THAN, bt, r64, p64);
                    self.write_lane_mask(inst, code, carry, guard)?;
                }
                for &(_, w) in &inst.writes {
                    self.vals.entry(w).or_insert(Val::Missing("a lane mask read as data"));
                }
                Ok(())
            }
            "v_readlane_b32" => {
                let (a, lane_op) = (s!(0), s!(1));
                // owstamp:skip-begin owstamp:skip-v2-begin
                if self.single_wave32_cs() {
                    self.m.capability(61); // GroupNonUniform
                    self.m.capability(64); // GroupNonUniformBallot
                    let k31 = self.m.const_u32(31);
                    let idx = self.bin(op::BITWISE_AND, u, lane_op, k31);
                    let scope = self.m.const_u32(3); // Subgroup
                    let r = self.m.value(op::GROUP_NON_UNIFORM_BROADCAST, u, &[scope, a, idx]);
                    return int(self, r);
                }
                // owstamp:skip-end owstamp:skip-v2-end
                self.m.capability(61); // GroupNonUniform
                self.m.capability(65); // GroupNonUniformShuffle
                let idx = if self.native.wave64 {
                    let k63 = self.m.const_u32(63);
                    self.bin(op::BITWISE_AND, u, lane_op, k63)
                } else {
                    let (k31, k32) = (self.m.const_u32(31), self.m.const_u32(32));
                    let me = self.subgroup_lane();
                    let half = self.bin(op::BITWISE_AND, u, me, k32);
                    let lo = self.bin(op::BITWISE_AND, u, lane_op, k31);
                    self.bin(op::BITWISE_OR, u, half, lo)
                };
                let scope = self.m.const_u32(3); // Subgroup
                let r = self.m.value(op::GROUP_NON_UNIFORM_SHUFFLE, u, &[scope, a, idx]);
                int(self, r)
            }
            "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" => {
                if self.native.stage == HwStage::Ms && self.mesh_compute.is_none() {
                    if !mesh_vertex::full_mbcnt(inst) {
                        return Err("masked mesh lane count");
                    }
                    let lane = self.vertex_index_bits(63);
                    let limit = self.m.const_u32(32);
                    let low = self.bin(op::U_LESS_THAN, bt, lane, limit);
                    let lo = self.m.value(op::SELECT, u, &[low, lane, limit]);
                    let count = if name == "v_mbcnt_lo_u32_b32" { lo } else {
                        self.bin(op::I_SUB, u, lane, lo)
                    };
                    let acc = s!(1);
                    let r = self.bin(op::I_ADD, u, acc, count);
                    return int(self, r);
                }
                let (mask, acc) = (s!(0), s!(1));
                if !self.native.wave64 && name == "v_mbcnt_hi_u32_b32" {
                    return int(self, acc);
                }
                self.m.capability(61); // GroupNonUniform
                self.m.capability(64); // GroupNonUniformBallot
                let lt_var = self.builtin(4420, self.t.uvec4); // SubgroupLtMask
                let lt_all = self.m.value(op::LOAD, self.t.uvec4, &[lt_var]);
                let lt = if self.native.wave64 {
                    let comp = u32::from(name == "v_mbcnt_hi_u32_b32");
                    self.m.value(op::COMPOSITE_EXTRACT, u, &[lt_all, comp])
                // owstamp:skip-begin owstamp:skip-v2-begin
                } else if self.single_wave32_cs() {
                    self.m.value(op::COMPOSITE_EXTRACT, u, &[lt_all, 0])
                // owstamp:skip-end owstamp:skip-v2-end
                } else {
                    let me = self.subgroup_lane();
                    let k32 = self.m.const_u32(32);
                    let in_lo = self.bin(op::U_LESS_THAN, bt, me, k32);
                    let x0 = self.m.value(op::COMPOSITE_EXTRACT, u, &[lt_all, 0]);
                    let x1 = self.m.value(op::COMPOSITE_EXTRACT, u, &[lt_all, 1]);
                    self.m.value(op::SELECT, u, &[in_lo, x0, x1])
                };
                let bits = self.bin(op::BITWISE_AND, u, mask, lt);
                let cnt = self.m.value(op::BIT_COUNT, u, &[bits]);
                let r = self.bin(op::I_ADD, u, cnt, acc);
                int(self, r)
            }
            "v_permlane16_b32" | "v_permlanex16_b32" => {
                // RDNA2 VOP3 overloads op_sel[0]=fi, op_sel[1]=bound_ctrl; op_sel[3] is ignored on 32-bit b32.
                if v.abs & !1 != 0 || v.neg & !1 != 0 || v.opsel & !0xB != 0 {
                    return Err("permlane input modifiers");
                }
                self.m.capability(61); // GroupNonUniform
                self.m.capability(65); // GroupNonUniformShuffle
                let mut x = {
                    let op0 = *v.src.first().ok_or("a missing operand")?;
                    self.operand(inst, &op0)?
                };
                if v.abs & 1 != 0 {
                    let m = self.m.const_u32(0x7FFF_FFFF);
                    x = self.bin(op::BITWISE_AND, u, x, m);
                }
                if v.neg & 1 != 0 {
                    let s = self.m.const_u32(0x8000_0000);
                    x = self.bin(op::BITWISE_XOR, u, x, s);
                }
                // owstamp:skip-begin owstamp:skip-v2-begin
                if super::super::fast_part("dpp") && (v.opsel & 1 != 0) {
                    let const_u32_op = |op: Option<&Operand>| match op {
                        Some(&Operand::Literal(x)) => Some(x),
                        Some(&Operand::Const(c)) => inline(c),
                        _ => None,
                    };
                    if let (Some(clo), Some(chi)) = (const_u32_op(v.src.get(1)), const_u32_op(v.src.get(2))) {
                        let scope = self.m.const_u32(3); // Subgroup
                        if clo == 0x7654_3210 && chi == 0xFEDC_BA98 {
                            let r = if name == "v_permlanex16_b32" {
                                let k16 = self.m.const_u32(16);
                                self.m.value(op::GROUP_NON_UNIFORM_SHUFFLE_XOR, u, &[scope, x, k16])
                            } else {
                                x
                            };
                            return int(self, r);
                        }
                        let nib0 = clo & 0xF;
                        let uniform = nib0 * 0x1111_1111;
                        if clo == uniform && chi == uniform {
                            let lane = self.subgroup_lane();
                            let kn15 = self.m.const_u32(!15);
                            let mut row = self.bin(op::BITWISE_AND, u, lane, kn15);
                            if name == "v_permlanex16_b32" {
                                let k16 = self.m.const_u32(16);
                                row = self.bin(op::BITWISE_XOR, u, row, k16);
                            }
                            let src = if nib0 == 0 {
                                row
                            } else {
                                let kn = self.m.const_u32(nib0);
                                self.bin(op::BITWISE_OR, u, row, kn)
                            };
                            let r = self.m.value(op::GROUP_NON_UNIFORM_SHUFFLE, u, &[scope, x, src]);
                            return int(self, r);
                        }
                    }
                }
                // owstamp:skip-end owstamp:skip-v2-end
                let (lo, hi) = (s!(1), s!(2));
                let lane = self.subgroup_lane();
                let (k7, k8, k15, k16, kn15, k4) = (
                    self.m.const_u32(7),
                    self.m.const_u32(8),
                    self.m.const_u32(15),
                    self.m.const_u32(16),
                    self.m.const_u32(!15),
                    self.m.const_u32(4),
                );
                let pos = self.bin(op::BITWISE_AND, u, lane, k15);
                let lower = self.bin(op::U_LESS_THAN, bt, pos, k8);
                let packed = self.m.value(op::SELECT, u, &[lower, lo, hi]);
                let shift = self.bin(op::BITWISE_AND, u, pos, k7);
                let shift = self.bin(op::I_MUL, u, shift, k4);
                let pick = self.bin(op::SHIFT_RIGHT_LOGICAL, u, packed, shift);
                let pick = self.bin(op::BITWISE_AND, u, pick, k15);
                let mut row = self.bin(op::BITWISE_AND, u, lane, kn15);
                if name == "v_permlanex16_b32" {
                    row = self.bin(op::BITWISE_XOR, u, row, k16);
                }
                let src = self.bin(op::BITWISE_OR, u, row, pick);
                let scope = self.m.const_u32(3); // Subgroup
                let fetch_inactive = v.opsel & 1 != 0;
                let bound_zero = v.opsel & 2 != 0;
                let r = if fetch_inactive {
                    self.m.value(op::GROUP_NON_UNIFORM_SHUFFLE, u, &[scope, x, src])
                } else {
                    let enabled = guard.unwrap_or_else(|| self.m.const_bool(true));
                    let (blo, bhi) = self.ballot64(enabled);
                    let (k32, k31, k1, zero) = (
                        self.m.const_u32(32),
                        self.m.const_u32(31),
                        self.m.const_u32(1),
                        self.m.const_u32(0),
                    );
                    // owstamp:skip-begin owstamp:skip-v2-begin
                    let (w, bi) = if self.single_wave32_cs() {
                        (blo, src)
                    } else {
                    // owstamp:skip-end owstamp:skip-v2-end
                    let in_lo = self.bin(op::U_LESS_THAN, bt, src, k32);
                    let w = self.m.value(op::SELECT, u, &[in_lo, blo, bhi]);
                    let bi = self.bin(op::BITWISE_AND, u, src, k31);
                    // owstamp:skip-begin owstamp:skip-v2-begin
                        (w, bi)
                    };
                    // owstamp:skip-end owstamp:skip-v2-end
                    let active = self.bin(op::SHIFT_RIGHT_LOGICAL, u, w, bi);
                    let active = self.bin(op::BITWISE_AND, u, active, k1);
                    let active = self.bin(op::I_NOT_EQUAL, bt, active, zero);
                    let safe_src = self.m.value(op::SELECT, u, &[active, src, lane]);
                    let read = self.m.value(op::GROUP_NON_UNIFORM_SHUFFLE, u, &[scope, x, safe_src]);
                    let fallback = if bound_zero {
                        zero
                    } else if let Some(Operand::Vector { reg, .. }) = v.dst {
                        inst.read(Reg::V(reg))
                            .map(|o| self.old_u32_or_zero(o))
                            .unwrap_or(zero)
                    } else {
                        zero
                    };
                    self.m.value(op::SELECT, u, &[active, read, fallback])
                };
                int(self, r)
            }
            "v_readfirstlane_b32" => {
                // The first lane in EXEC (lane 0 when none is): the host
                // subgroup is the console wave (64 lanes on GCN).
                let a = s!(0);
                // owstamp:skip-begin
                let result = inst.writes.first().map(|w| w.1);
                // owstamp:skip-v2-begin
                if self.single_wave32_cs()
                    && !(self.waterfall_flatten && result.is_some_and(|w| self.res.waterfall.reads.contains(&w)))
                {
                    let r = self.first_lane(a, guard);
                    return int(self, r);
                }
                // owstamp:skip-v2-end
                if result.is_some_and(|w| self.own_reads.contains(&w)) {
                    return int(self, a);
                }
                if self.one_wave
                    && !(self.waterfall_flatten && result.is_some_and(|w| self.res.waterfall.reads.contains(&w)))
                {
                    let r = self.first_lane(a, guard);
                    return int(self, r);
                }
                // owstamp:skip-end
                if self.waterfall_flatten
                    && inst
                        .writes
                        .first()
                        .is_some_and(|w| self.res.waterfall.reads.contains(&w.1))
                {
                    // Proven waterfall loop's first-lane read: each lane keeps its own value.
                    return int(self, a);
                }
                if self.native.stage == HwStage::Ms && self.mesh_compute.is_none() {
                    if !self.mesh_uniform_reads.contains(&inst.machine.offset) {
                        return Err("unproven uniform mesh first-lane read");
                    }
                    return int(self, a);
                }
                let scope = self.m.const_u32(3);
                self.m.capability(61); // GroupNonUniform
                self.m.capability(64); // GroupNonUniformBallot
                let r = if self.native.wave64 {
                    match guard {
                        None => self.m.value(338, u, &[scope, a]), // OpGroupNonUniformBroadcastFirst
                        Some(g) => {
                            let uvec4 = self.m.vec(u, 4);
                            let ballot = self.m.value(339, uvec4, &[scope, g]); // OpGroupNonUniformBallot
                            let lsb = self.m.value(343, u, &[scope, ballot]); // OpGroupNonUniformBallotFindLSB
                            let any = if crate::gpu::validation_fixes() {
                                self.m.capability(62); // GroupNonUniformVote
                                self.m.value(op::GROUP_NON_UNIFORM_ANY, bt, &[scope, g])
                            } else {
                                self.m.value(op::GROUP_NON_UNIFORM_ALL, bt, &[scope, g])
                            };
                            let zero = self.m.const_u32(0);
                            let lane = self.m.value(op::SELECT, u, &[any, lsb, zero]);
                            self.m.value(337, u, &[scope, a, lane]) // OpGroupNonUniformBroadcast
                        }
                    }
                } else {
                    // Wave32 on Wave64: find the first active lane inside each 32-lane half.
                    self.m.capability(65); // GroupNonUniformShuffle
                    let cond = guard.unwrap_or_else(|| self.m.const_bool(true));
                    let (mask, _) = self.ballot_mask(cond);
                    let me = self.subgroup_lane();
                    let (k32, zero) = (self.m.const_u32(32), self.m.const_u32(0));
                    let half = self.bin(op::BITWISE_AND, u, me, k32);
                    let lsb = self.m.ext(u, glsl::FIND_I_LSB, &[mask]);
                    let any = self.bin(op::I_NOT_EQUAL, bt, mask, zero);
                    let in_half = self.m.value(op::SELECT, u, &[any, lsb, zero]);
                    let src_lane = self.bin(op::BITWISE_OR, u, half, in_half);
                    self.m.value(op::GROUP_NON_UNIFORM_SHUFFLE, u, &[scope, a, src_lane])
                };
                // A helper lane takes its own value: the console's whole-quad mode keeps
                // helper lanes in EXEC, so a waterfall loop serves them too, but host wave
                // operations may leave them out. Once only helper lanes are left in such a
                // loop none ever matches and the loop never ends (world G-buffer TDR).
                let r = if self.native.stage == HwStage::Ps && super::super::helper_own() {
                    let helper = self.is_helper_lane();
                    self.m.value(op::SELECT, u, &[helper, a, r])
                } else {
                    r
                };
                int(self, r)
            }
            _ => Err(name),
        }
    }

    // owstamp:skip-begin
    /// `m`, the product of `a` and `b`, as a legacy multiply leaves it: 0
    /// where a factor is 0. The host multiplies the same way unless the
    /// other factor is infinite or not a number, and what comes out of a
    /// division by zero here is large but finite ([`Self::finite`]). A
    /// sample is what its texture holds: there the zero is looked for.
    fn finite_mul(&mut self, inst: &Inst, a: Id, b: Id, m: Id) -> Id {
        let Fields::Valu(v) = &inst.fields else { return m };
        let sampled = |k: usize| match v.src.get(k) {
            Some(&Operand::Vector { reg, .. }) => inst.read(Reg::V(reg)).is_some_and(|v| self.samples.contains(&v)),
            _ => false,
        };
        let (sa, sb) = (sampled(0), sampled(1));
        // owstamp:skip-v2-begin
        // `inf * x` is how the title asks for the sign of x, and of 0 it is 0.
        // The shadow's tiles (c448eb30) took NaN for it and stayed dark.
        let endless = |k: usize| crate::programs::enabled()
            && matches!(v.src.get(k), Some(&Operand::Literal(bits)) if !f32::from_bits(bits).is_finite());
        let (sa, sb) = (sa || endless(0), sb || endless(1));
        // owstamp:skip-v2-end
        let (f32t, bt) = (self.t.f32, self.t.bool);
        let zero = self.m.const_f32(0.0);
        let mut r = m;
        for (from, other) in [(sa, b), (sb, a)] {
            if from {
                let none = self.bin(op::F_ORD_EQUAL, bt, other, zero);
                r = self.m.value(op::SELECT, f32t, &[none, zero, r]);
            }
        }
        r
    }

    /// `r`, the result of `inst`, kept within what a later multiply by zero
    /// makes zero: infinities and results that are no number become the
    /// nearest of -2^62 and 2^62, if a legacy multiply may see them.
    fn finite(&mut self, inst: &Inst, r: Id) -> Id {
        // owstamp:skip-v2-begin
        // No infinity passes a clamp, and it makes 0 of what is no number: the
        // bound here first made that 2^62, so 1 (`pow(0, 0)` at the edge of a
        // fog volume). Our older files are kept as they are.
        if crate::programs::enabled() && matches!(&inst.fields, Fields::Valu(v) if v.clamp) {
            return r;
        }
        // owstamp:skip-v2-end
        if !super::super::v2_part("mul") || !inst.writes.iter().any(|w| self.multiplied.contains(&w.1)) {
            return r;
        }
        let (above, below) = match inst.name().trim_end_matches("_f32").trim_end_matches("_legacy") {
            "v_rcp" | "v_rcp_iflag" => (true, true),
            "v_rsq" | "v_exp" => (true, false),
            "v_log" => (false, true),
            _ => return r,
        };
        let f32t = self.t.f32;
        // owstamp:skip-v2-begin
        if super::super::fast_part("finite") {
            if matches!(inst.name(), "v_rcp_f32" | "v_rcp_iflag_f32" | "v_rcp_legacy_f32")
                && let Fields::Valu(v) = &inst.fields
            {
                let src_val = match v.src.first() {
                    Some(&Operand::Vector { reg, .. }) => inst.read(Reg::V(reg)),
                    Some(&Operand::Scalar { code, .. }) if code != NULL => inst.read(Reg::S(code)),
                    _ => None,
                };
                if v.neg & 1 == 0 && src_val.is_some_and(|x| self.pos_finite.contains(&x)) {
                    return r;
                }
            }
            if above && below {
                let lo = self.m.const_f32(-LARGE);
                let hi = self.m.const_f32(LARGE);
                return self.m.ext(f32t, glsl::FCLAMP, &[r, lo, hi]);
            }
            let mut r = r;
            if below {
                let k = self.m.const_f32(-LARGE);
                r = self.m.ext(f32t, glsl::FMAX, &[r, k]);
            }
            if above {
                let k = self.m.const_f32(LARGE);
                r = self.m.ext(f32t, glsl::FMIN, &[r, k]);
            }
            return r;
        }
        // owstamp:skip-v2-end
        let mut r = r;
        if below {
            let k = self.m.const_f32(-LARGE);
            r = self.m.ext(f32t, glsl::NMAX, &[r, k]);
        }
        if above {
            let k = self.m.const_f32(LARGE);
            r = self.m.ext(f32t, glsl::NMIN, &[r, k]);
        }
        r
    }

    // owstamp:skip-v2-begin
    /// Native subgroup lowering for common DPP patterns (`row_mirror`,
    /// `row_half_mirror`, `row_xmask`, quad broadcasts/swaps, pure-XOR `dpp8`):
    /// emits `OpGroupNonUniformShuffleXor` / `OpGroupNonUniformQuad*` instead
    /// of generic `OpGroupNonUniformShuffle` (which compiles to `ds_bpermute` +
    /// `s_waitcnt` + lane-index arithmetic).
    fn dpp_src0_fast(&mut self, x: Id, dpp: Dpp) -> Option<(Id, Option<Id>)> {
        const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;
        let (u, bt) = (self.t.u32, self.t.bool);
        let scope = self.m.const_u32(3); // Subgroup
        let (r, masks) = match dpp {
            Dpp::Lanes { sel, .. } => {
                let xor_mask = (0..8u32).find(|&k| (0..8u32).all(|l| ((sel >> (3 * l)) & 7) == (l ^ k)))?;
                let r = if xor_mask == 0 {
                    x
                } else {
                    self.m.capability(65); // GroupNonUniformShuffle
                    let km = self.m.const_u32(xor_mask);
                    self.m.value(op::GROUP_NON_UNIFORM_SHUFFLE_XOR, u, &[scope, x, km])
                };
                (r, None)
            }
            Dpp::Row { ctrl, row_mask, bank_mask, .. } => {
                let r = match ctrl {
                    0xE4 => x, // quad_perm:[0,1,2,3] identity
                    0x00 | 0x55 | 0xAA | 0xFF => {
                        self.m.capability(CAP_GROUP_NON_UNIFORM_QUAD);
                        let lane_idx = self.m.const_u32(u32::from(ctrl) & 3);
                        self.m.value(op::GROUP_NON_UNIFORM_QUAD_BROADCAST, u, &[scope, x, lane_idx])
                    }
                    0xB1 => {
                        self.m.capability(CAP_GROUP_NON_UNIFORM_QUAD);
                        let dir = self.m.const_u32(0); // Horizontal
                        self.m.value(op::GROUP_NON_UNIFORM_QUAD_SWAP, u, &[scope, x, dir])
                    }
                    0x4E => {
                        self.m.capability(CAP_GROUP_NON_UNIFORM_QUAD);
                        let dir = self.m.const_u32(1); // Vertical
                        self.m.value(op::GROUP_NON_UNIFORM_QUAD_SWAP, u, &[scope, x, dir])
                    }
                    0x1B => {
                        self.m.capability(CAP_GROUP_NON_UNIFORM_QUAD);
                        let dir = self.m.const_u32(2); // Diagonal
                        self.m.value(op::GROUP_NON_UNIFORM_QUAD_SWAP, u, &[scope, x, dir])
                    }
                    0x140 => {
                        self.m.capability(65);
                        let k15 = self.m.const_u32(15);
                        self.m.value(op::GROUP_NON_UNIFORM_SHUFFLE_XOR, u, &[scope, x, k15])
                    }
                    0x141 => {
                        self.m.capability(65);
                        let k7 = self.m.const_u32(7);
                        self.m.value(op::GROUP_NON_UNIFORM_SHUFFLE_XOR, u, &[scope, x, k7])
                    }
                    0x160..=0x16F => {
                        let n = u32::from(ctrl & 15);
                        if n == 0 {
                            x
                        } else {
                            self.m.capability(65);
                            let kn = self.m.const_u32(n);
                            self.m.value(op::GROUP_NON_UNIFORM_SHUFFLE_XOR, u, &[scope, x, kn])
                        }
                    }
                    _ => return None,
                };
                let masks = (row_mask != 0xF || bank_mask != 0xF).then_some((row_mask, bank_mask));
                (r, masks)
            }
        };
        let mut enable: Option<Id> = None;
        if let Some((rows, banks)) = masks {
            let lane = self.subgroup_lane();
            let (k4, k2, k3, k1, zero) = (
                self.m.const_u32(4),
                self.m.const_u32(2),
                self.m.const_u32(3),
                self.m.const_u32(1),
                self.m.const_u32(0),
            );
            let mut ri = self.bin(op::SHIFT_RIGHT_LOGICAL, u, lane, k4);
            if !self.native.wave64 {
                ri = self.bin(op::BITWISE_AND, u, ri, k1);
            }
            let rm = self.m.const_u32(u32::from(rows));
            let rb = self.bin(op::SHIFT_RIGHT_LOGICAL, u, rm, ri);
            let rb = self.bin(op::BITWISE_AND, u, rb, k1);
            let row_ok = self.bin(op::I_NOT_EQUAL, bt, rb, zero);

            let bi = self.bin(op::SHIFT_RIGHT_LOGICAL, u, lane, k2);
            let bi = self.bin(op::BITWISE_AND, u, bi, k3);
            let bm = self.m.const_u32(u32::from(banks));
            let bb = self.bin(op::SHIFT_RIGHT_LOGICAL, u, bm, bi);
            let bb = self.bin(op::BITWISE_AND, u, bb, k1);
            let bank_ok = self.bin(op::I_NOT_EQUAL, bt, bb, zero);

            enable = Some(self.bin(op::LOGICAL_AND, bt, row_ok, bank_ok));
        }
        Some((r, enable))
    }

    /// Shared cube-face helper for `v_cube{id,ma,sc,tc}_f32`: caches the
    /// common `abs`, major-axis compares, sign checks, and negations per
    /// `(block, x, y, z)` so all four instructions in a cube fetch emit the
    /// shared preamble once instead of four times.
    fn cube_fast(&mut self, name: &str, x: Id, y: Id, z: Id) -> Id {
        let (f32t, bt) = (self.t.f32, self.t.bool);
        let key = (self.m.cur_label, x, y, z);
        let mut prep = if let Some(&p) = self.cube_cache.get(&key) {
            p
        } else {
            let ax = self.m.ext(f32t, glsl::FABS, &[x]);
            let ay = self.m.ext(f32t, glsl::FABS, &[y]);
            let az = self.m.ext(f32t, glsl::FABS, &[z]);
            let zx = self.bin(op::F_ORD_GREATER_THAN_EQUAL, bt, az, ax);
            let zy = self.bin(op::F_ORD_GREATER_THAN_EQUAL, bt, az, ay);
            let zmaj = self.bin(op::LOGICAL_AND, bt, zx, zy);
            let ymaj = self.bin(op::F_ORD_GREATER_THAN_EQUAL, bt, ay, ax);
            CubePrep {
                ax,
                ay,
                az,
                zmaj,
                ymaj,
                nx: None,
                ny: None,
                nz: None,
                neg_x: None,
                neg_y: None,
                neg_z: None,
            }
        };
        let zero = self.m.const_f32(0.0);
        let res = match name {
            "v_cubema_f32" => {
                let m = self.m.value(op::SELECT, f32t, &[prep.ymaj, prep.ay, prep.ax]);
                let m = self.m.value(op::SELECT, f32t, &[prep.zmaj, prep.az, m]);
                let two = self.m.const_f32(2.0);
                self.bin(op::F_MUL, f32t, m, two)
            }
            "v_cubeid_f32" => {
                let nx = *prep.nx.get_or_insert_with(|| self.bin(op::F_ORD_LESS_THAN, bt, x, zero));
                let ny = *prep.ny.get_or_insert_with(|| self.bin(op::F_ORD_LESS_THAN, bt, y, zero));
                let nz = *prep.nz.get_or_insert_with(|| self.bin(op::F_ORD_LESS_THAN, bt, z, zero));
                let (f0, f1, f2, f3, f4, f5) = (
                    self.m.const_f32(0.0),
                    self.m.const_f32(1.0),
                    self.m.const_f32(2.0),
                    self.m.const_f32(3.0),
                    self.m.const_f32(4.0),
                    self.m.const_f32(5.0),
                );
                let zf = self.m.value(op::SELECT, f32t, &[nz, f5, f4]);
                let yf = self.m.value(op::SELECT, f32t, &[ny, f3, f2]);
                let xf = self.m.value(op::SELECT, f32t, &[nx, f1, f0]);
                let m = self.m.value(op::SELECT, f32t, &[prep.ymaj, yf, xf]);
                self.m.value(op::SELECT, f32t, &[prep.zmaj, zf, m])
            }
            "v_cubesc_f32" => {
                let nx = *prep.nx.get_or_insert_with(|| self.bin(op::F_ORD_LESS_THAN, bt, x, zero));
                let nz = *prep.nz.get_or_insert_with(|| self.bin(op::F_ORD_LESS_THAN, bt, z, zero));
                let neg_x = *prep.neg_x.get_or_insert_with(|| self.m.value(op::F_NEGATE, f32t, &[x]));
                let neg_z = *prep.neg_z.get_or_insert_with(|| self.m.value(op::F_NEGATE, f32t, &[z]));
                let zs = self.m.value(op::SELECT, f32t, &[nz, neg_x, x]);
                let xs = self.m.value(op::SELECT, f32t, &[nx, z, neg_z]);
                let m = self.m.value(op::SELECT, f32t, &[prep.ymaj, x, xs]);
                self.m.value(op::SELECT, f32t, &[prep.zmaj, zs, m])
            }
            _ => {
                let ny = *prep.ny.get_or_insert_with(|| self.bin(op::F_ORD_LESS_THAN, bt, y, zero));
                let neg_y = *prep.neg_y.get_or_insert_with(|| self.m.value(op::F_NEGATE, f32t, &[y]));
                let neg_z = *prep.neg_z.get_or_insert_with(|| self.m.value(op::F_NEGATE, f32t, &[z]));
                let yt = self.m.value(op::SELECT, f32t, &[ny, neg_z, z]);
                let m = self.m.value(op::SELECT, f32t, &[prep.ymaj, yt, neg_y]);
                self.m.value(op::SELECT, f32t, &[prep.zmaj, neg_y, m])
            }
        };
        self.cube_cache.insert(key, prep);
        res
    }

    /// Polaris (GCN3) `v_cvt_i32_f32` / `v_cvt_u32_f32` natively saturate out-of-range
    /// Constant-folds `v_cvt_{u32,i32,flr_i32,rpi_i32}_f32` on compile-time
    /// float literals using the exact same SPIR-V-safe saturating bounds as the
    /// dynamic path (`NaN -> 0`), avoiding out-of-range UB on runtime floats.
    fn cvt_const_int_from_f32(&mut self, inst: &Inst, name: &str) -> Option<Id> {
        let v = Self::valu(inst);
        if self.dpp_src0.is_none()
            && v.sdwa.is_none()
            && let Some(bits) = match v.src.first() {
                Some(&Operand::Literal(x)) => Some(x),
                Some(&Operand::Const(c @ 128..=208)) | Some(&Operand::Const(c @ 240..=248)) => inline(c),
                _ => None,
            }
        {
            let mut f = f32::from_bits(bits);
            if v.abs & 1 != 0 {
                f = f.abs();
            }
            if v.neg & 1 != 0 {
                f = -f;
            }
            if name == "v_cvt_flr_i32_f32" {
                f = f.floor();
            } else if name == "v_cvt_rpi_i32_f32" {
                f = (f + 0.5).floor();
            }
            let out = if f.is_nan() {
                0u32
            } else if name == "v_cvt_u32_f32" {
                f.clamp(0.0, 4_294_967_040.0) as u32
            } else {
                (f.clamp(-2_147_483_648.0, 2_147_483_520.0) as i32) as u32
            };
            return Some(self.m.const_u32(out));
        }
        None
    }

    // owstamp:skip-v2-end
    /// `a` of the first lane of the host wave where `guard` holds, for a
    /// program that runs as one ([`super::one_wave`]).
    fn first_lane(&mut self, a: Id, guard: Option<Id>) -> Id {
        let (u, bt) = (self.t.u32, self.t.bool);
        let scope = self.m.const_u32(3); // Subgroup
        self.m.capability(61); // GroupNonUniform
        self.m.capability(64); // GroupNonUniformBallot
        let first = match guard {
            None => self.m.value(338, u, &[scope, a]), // OpGroupNonUniformBroadcastFirst
            Some(g) => {
                self.m.capability(65); // GroupNonUniformShuffle
                let uvec4 = self.m.vec(u, 4);
                let ballot = self.m.value(op::GROUP_NON_UNIFORM_BALLOT, uvec4, &[scope, g]);
                let lane = self.m.value(343, u, &[scope, ballot]); // OpGroupNonUniformBallotFindLSB
                self.m.capability(62); // GroupNonUniformVote
                let any = self.m.value(op::GROUP_NON_UNIFORM_ANY, bt, &[scope, g]);
                let zero = self.m.const_u32(0);
                let lane = self.m.value(op::SELECT, u, &[any, lane, zero]);
                self.m.value(337, u, &[scope, a, lane]) // OpGroupNonUniformBroadcast
            }
        };
        // As for the console's width: a helper lane takes its own.
        if self.native.stage == HwStage::Ps && super::super::helper_own() {
            let helper = self.is_helper_lane();
            self.m.value(op::SELECT, u, &[helper, a, first])
        } else {
            first
        }
    }

    // owstamp:skip-end
    /// Packed 16-bit operations (`v_pk_*`): each half computed independently
    /// (f16 through f32 via UnpackHalf2x16 / PackHalf2x16).
    fn packed16(&mut self, inst: &Inst, op_name: &str, guard: Option<Id>) -> Result<(), Why> {
        let v = Self::valu(inst);
        let float = op_name.ends_with("_f16");
        let n = match op_name {
            "fma_f16" | "fmac_f16" | "mad_u16" | "mad_i16" => 3,
            "add_f16" | "mul_f16" | "min_f16" | "max_f16" | "add_u16" | "sub_u16" | "add_i16"
            | "sub_i16" | "mul_lo_u16" | "lshlrev_b16" | "lshrrev_b16" | "ashrrev_i16"
            | "max_u16" | "min_u16" | "max_i16" | "min_i16" => 2,
            _ => return Err(inst.name()),
        };
        if v.omod != 0 || (!float && (v.clamp || v.neg != 0 || v.neg_hi != 0)) {
            return Err("modifiers on a packed integer operation");
        }
        let (u, f32t) = (self.t.u32, self.t.f32);
        let fvec2 = self.m.vec(f32t, 2);
        let (k0, k15, k16) = (self.m.const_u32(0), self.m.const_u32(15), self.m.const_u32(16));
        let mut halves = [0u32; 2];
        for (hi_idx, high) in [false, true].into_iter().enumerate() {
            let mut xs = Vec::with_capacity(n);
            for k in 0..n {
                let h = if op_name == "fmac_f16" && k == 2 {
                    let Some(Operand::Vector { reg, .. }) = v.dst else {
                        return Err("a packed accumulator outside a VGPR");
                    };
                    let raw = inst
                        .read(Reg::V(reg))
                        .map(|o| self.old_u32_or_zero(o))
                        .unwrap_or_else(|| self.m.const_u32(0));
                    let off = if high { k16 } else { k0 };
                    self.m.value(op::BIT_FIELD_U_EXTRACT, u, &[raw, off, k16])
                } else {
                    let op = *v.src.get(k).ok_or("a missing operand")?;
                    let sel = if op_name == "fmac_f16" {
                        high
                    } else {
                        (if high { v.opsel_hi } else { v.opsel }) >> k & 1 != 0
                    };
                    let raw = if float {
                        self.f16_operand(inst, &op)?
                    } else {
                        self.operand(inst, &op)?
                    };
                    let off = if sel && !matches!(op, Operand::Const(240..=248)) {
                        k16
                    } else {
                        k0
                    };
                    self.m.value(op::BIT_FIELD_U_EXTRACT, u, &[raw, off, k16])
                };
                if float {
                    let pair = self.m.ext(fvec2, glsl::UNPACK_HALF_2X16, &[h]);
                    let mut f = self.m.value(op::COMPOSITE_EXTRACT, f32t, &[pair, 0]);
                    let neg = if high { v.neg_hi } else { v.neg };
                    if neg >> k & 1 != 0 {
                        f = self.m.value(op::F_NEGATE, f32t, &[f]);
                    }
                    xs.push(f);
                } else {
                    xs.push(h);
                }
            }
            let r = if float {
                let mut f = match op_name {
                    "add_f16" => self.bin(op::F_ADD, f32t, xs[0], xs[1]),
                    "mul_f16" => self.bin(op::F_MUL, f32t, xs[0], xs[1]),
                    "min_f16" => self.m.ext(f32t, glsl::FMIN, &[xs[0], xs[1]]),
                    "max_f16" => self.m.ext(f32t, glsl::FMAX, &[xs[0], xs[1]]),
                    _ => self.m.ext(f32t, glsl::FMA, &[xs[0], xs[1], xs[2]]),
                };
                if v.clamp {
                    let (z, o) = (self.m.const_f32(0.0), self.m.const_f32(1.0));
                    f = self.m.ext(f32t, glsl::FCLAMP, &[f, z, o]);
                }
                let zf = self.m.const_f32(0.0);
                let v2 = self.m.value(op::COMPOSITE_CONSTRUCT, fvec2, &[f, zf]);
                self.m.ext(u, glsl::PACK_HALF_2X16, &[v2])
            } else {
                if op_name.ends_with("_i16") {
                    for x in &mut xs {
                        *x = self.m.value(op::BIT_FIELD_S_EXTRACT, u, &[*x, k0, k16]);
                    }
                }
                match op_name {
                    "add_u16" | "add_i16" => self.bin(op::I_ADD, u, xs[0], xs[1]),
                    "sub_u16" | "sub_i16" => self.bin(op::I_SUB, u, xs[0], xs[1]),
                    "mul_lo_u16" => self.bin(op::I_MUL, u, xs[0], xs[1]),
                    "mad_u16" | "mad_i16" => {
                        let p = self.bin(op::I_MUL, u, xs[0], xs[1]);
                        self.bin(op::I_ADD, u, p, xs[2])
                    }
                    "lshlrev_b16" | "lshrrev_b16" | "ashrrev_i16" => {
                        let sh = self.bin(op::BITWISE_AND, u, xs[0], k15);
                        let o = match op_name {
                            "lshlrev_b16" => op::SHIFT_LEFT_LOGICAL,
                            "lshrrev_b16" => op::SHIFT_RIGHT_LOGICAL,
                            _ => op::SHIFT_RIGHT_ARITHMETIC,
                        };
                        self.bin(o, u, xs[1], sh)
                    }
                    _ => {
                        let which = match op_name {
                            "max_u16" => glsl::UMAX,
                            "min_u16" => glsl::UMIN,
                            "max_i16" => glsl::SMAX,
                            _ => glsl::SMIN,
                        };
                        self.m.ext(u, which, &[xs[0], xs[1]])
                    }
                }
            };
            halves[hi_idx] = r;
        }
        let r = self.m.value(op::BIT_FIELD_INSERT, u, &[halves[0], halves[1], k16, k16]);
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a packed result outside a VGPR");
        };
        let placed = self.sdwa_place(inst, Reg::V(reg), r);
        self.write(inst, Reg::V(reg), placed, guard)
    }

    fn const_f64(&mut self, v: f64) -> Id {
        let f64t = self.m.ty(Type::Float(64));
        let bits = self.m.constant(self.t.u64, v.to_bits());
        self.m.value(op::BITCAST, f64t, &[bits])
    }

    fn f64_src(&mut self, inst: &Inst, k: usize) -> Result<Id, Why> {
        let v = Self::valu(inst);
        if v.sdwa.is_some() || v.dpp.is_some() {
            return Err("64-bit operand modifiers");
        }
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let zero = self.m.const_u32(0);
        let (lo, mut hi) = match op {
            Operand::Vector { reg, .. } => {
                let lo = self.u32_of(inst.read(Reg::V(reg)).ok_or("an unread operand")?)?;
                let hi = self.u32_of(inst.read(Reg::V(reg + 1)).ok_or("an unread operand")?)?;
                (lo, hi)
            }
            Operand::Scalar { code: NULL, .. } => (zero, zero),
            Operand::Scalar { code, .. } => {
                let lo = self.u32_of(inst.read(Reg::S(code)).ok_or("an unread operand")?)?;
                let hi = self.u32_of(inst.read(Reg::S(code + 1)).ok_or("an unread operand")?)?;
                (lo, hi)
            }
            Operand::Const(128) => (zero, zero),
            Operand::Const(c @ 240..=248) => {
                const INLINE_F64: [f64; 9] = [
                    0.5,
                    -0.5,
                    1.0,
                    -1.0,
                    2.0,
                    -2.0,
                    4.0,
                    -4.0,
                    1.0 / std::f64::consts::TAU,
                ];
                let bits = INLINE_F64[usize::from(c - 240)].to_bits();
                (self.m.const_u32(bits as u32), self.m.const_u32((bits >> 32) as u32))
            }
            Operand::Literal(x) => (zero, self.m.const_u32(x)),
            _ => return Err("a 64-bit float operand"),
        };
        if v.abs >> k & 1 != 0 {
            let mask = self.m.const_u32(0x7FFF_FFFF);
            hi = self.bin(op::BITWISE_AND, self.t.u32, hi, mask);
        }
        if v.neg >> k & 1 != 0 {
            let sign = self.m.const_u32(0x8000_0000);
            hi = self.bin(op::BITWISE_XOR, self.t.u32, hi, sign);
        }
        let bits = self.join64(lo, hi);
        let f64t = self.m.ty(Type::Float(64));
        Ok(self.m.value(op::BITCAST, f64t, &[bits]))
    }

    /// `a * b`, 0 where either is 0 (whatever the other is).
    fn legacy_mul(&mut self, inst: &Inst, a: Id, b: Id) -> Id {
        let f32t = self.t.f32;
        let m = self.bin(op::F_MUL, f32t, a, b);
        if finite_nonzero(inst, 0) || finite_nonzero(inst, 1) || a == b {
            return m;
        }
        // owstamp:skip-begin
        if super::super::v2_part("mul") {
            return self.finite_mul(inst, a, b, m);
        }
        // owstamp:skip-end
        let bt = self.t.bool;
        let zero = self.m.const_f32(0.0);
        let az = self.bin(op::F_ORD_EQUAL, bt, a, zero);
        let bz = self.bin(op::F_ORD_EQUAL, bt, b, zero);
        let z = self.bin(op::LOGICAL_OR, bt, az, bz);
        self.m.value(op::SELECT, f32t, &[z, zero, m])
    }

    fn read_v64(&mut self, inst: &Inst, op: &Operand) -> Result<(Id, Id), Why> {
        let zero = self.m.const_u32(0);
        match *op {
            Operand::Vector { reg, .. } => {
                let lo = self.u32_of(inst.read(Reg::V(reg)).ok_or("an unread operand")?)?;
                let hi = self.u32_of(inst.read(Reg::V(reg + 1)).ok_or("an unread operand")?)?;
                Ok((lo, hi))
            }
            Operand::Scalar { code: NULL, .. } => Ok((zero, zero)),
            Operand::Scalar { code, .. } => {
                let lo = self.u32_of(inst.read(Reg::S(code)).ok_or("an unread operand")?)?;
                let hi = self.u32_of(inst.read(Reg::S(code + 1)).ok_or("an unread operand")?)?;
                Ok((lo, hi))
            }
            Operand::Const(c) => {
                let lo = inline(c).ok_or("a special operand")?;
                let hi = if (193..=208).contains(&c) { u32::MAX } else { 0 };
                Ok((self.m.const_u32(lo), self.m.const_u32(hi)))
            }
            Operand::Literal(x) => Ok((self.m.const_u32(x), zero)),
            _ => Err("a 64-bit operand"),
        }
    }

    fn compare(&mut self, inst: &Inst, rest: &str, guard: Option<Id>) -> Result<(), Why> {
        let (cond, ty) = rest.rsplit_once('_').ok_or("a compare")?;
        let (u, bt) = (self.t.u32, self.t.bool);
        let r = match ty {
            "f32" | "f16" if cond == "class" => {
                let f16 = ty == "f16";
                let x = if f16 {
                    let v = Self::valu(inst);
                    let mut h = self.half_src(inst, 0)?;
                    if v.abs & 1 != 0 {
                        let m = self.m.const_u32(0x7FFF);
                        h = self.bin(op::BITWISE_AND, u, h, m);
                    }
                    if v.neg & 1 != 0 {
                        let s = self.m.const_u32(0x8000);
                        h = self.bin(op::BITWISE_XOR, u, h, s);
                    }
                    h
                // owstamp:skip-begin owstamp:skip-v2-begin
                } else if crate::spirv::pic_cmp_class_bits() {
                    let v = Self::valu(inst);
                    let mut bits = if self.dpp_src0.is_some() {
                        self.dpp_src0.unwrap()
                    } else {
                        let op = *v.src.first().ok_or("a missing operand")?;
                        self.operand(inst, &op)?
                    };
                    if let Some(sd) = v.sdwa
                        && let Some(&sel) = sd.src_sel.first()
                        && sel < 6
                    {
                        bits = self.sdwa_extract(bits, sel, sd.sext & 1 != 0);
                    }
                    if v.abs & 1 != 0 {
                        let m = self.m.const_u32(0x7FFF_FFFF);
                        bits = self.bin(op::BITWISE_AND, u, bits, m);
                    }
                    if v.neg & 1 != 0 {
                        let s = self.m.const_u32(0x8000_0000);
                        bits = self.bin(op::BITWISE_XOR, u, bits, s);
                    }
                    bits
                // owstamp:skip-end owstamp:skip-v2-end
                } else {
                    let f = self.fsrc(inst, 0)?;
                    self.as_u32(f)
                };
                let mask = self.src(inst, 1)?;
                let (exp_sh, sign_sh, exp_mask, mant_mask, quiet_bit) = if f16 {
                    (10u32, 15u32, 0x1Fu32, 0x03FFu32, 0x0200u32)
                } else {
                    (23, 31, 0xFF, 0x7F_FFFF, 0x40_0000)
                };
                let (ke, ks, kem, km, kq, zero, one) = (
                    self.m.const_u32(exp_sh),
                    self.m.const_u32(sign_sh),
                    self.m.const_u32(exp_mask),
                    self.m.const_u32(mant_mask),
                    self.m.const_u32(quiet_bit),
                    self.m.const_u32(0),
                    self.m.const_u32(1),
                );
                let e = self.bin(op::SHIFT_RIGHT_LOGICAL, u, x, ke);
                let e = self.bin(op::BITWISE_AND, u, e, kem);
                let m = self.bin(op::BITWISE_AND, u, x, km);
                let neg = self.bin(op::SHIFT_RIGHT_LOGICAL, u, x, ks);
                let e0 = self.bin(op::I_EQUAL, bt, e, zero);
                let emax = self.bin(op::I_EQUAL, bt, e, kem);
                let m0 = self.bin(op::I_EQUAL, bt, m, zero);
                let qbit = self.bin(op::BITWISE_AND, u, x, kq);
                let is_q = self.bin(op::I_NOT_EQUAL, bt, qbit, zero);
                let (c_zero, c_denorm, c_norm, c_inf, k11) = (
                    self.m.const_u32(6),
                    self.m.const_u32(7),
                    self.m.const_u32(8),
                    self.m.const_u32(9),
                    self.m.const_u32(11),
                );
                let t = self.m.value(op::SELECT, u, &[m0, c_zero, c_denorm]);
                let t = self.m.value(op::SELECT, u, &[e0, t, c_norm]);
                let t = self.m.value(op::SELECT, u, &[emax, c_inf, t]);
                let mirrored = self.bin(op::I_SUB, u, k11, t);
                let is_neg = self.bin(op::I_NOT_EQUAL, bt, neg, zero);
                let t = self.m.value(op::SELECT, u, &[is_neg, mirrored, t]);
                let nan_c = self.m.value(op::SELECT, u, &[is_q, one, zero]);
                let m_nz = self.m.value(op::LOGICAL_NOT, bt, &[m0]);
                let is_nan = self.bin(op::LOGICAL_AND, bt, m_nz, emax);
                let cls = self.m.value(op::SELECT, u, &[is_nan, nan_c, t]);
                let bit = self.bin(op::SHIFT_RIGHT_LOGICAL, u, mask, cls);
                let bit = self.bin(op::BITWISE_AND, u, bit, one);
                self.bin(op::I_NOT_EQUAL, bt, bit, zero)
            }
            "f32" | "f16" => {
                let (a, b) = if ty == "f16" {
                    (self.half_fsrc(inst, 0)?, self.half_fsrc(inst, 1)?)
                } else {
                    (self.fsrc(inst, 0)?, self.fsrc(inst, 1)?)
                };
                // owstamp:skip-begin owstamp:skip-v2-begin
                if super::super::fast_part("unord") {
                    let inv_ord = match cond {
                        "nge" => Some(op::F_ORD_GREATER_THAN_EQUAL),
                        "nlg" => Some(op::F_ORD_NOT_EQUAL),
                        "ngt" => Some(op::F_ORD_GREATER_THAN),
                        "nle" => Some(op::F_ORD_LESS_THAN_EQUAL),
                        "neq" => Some(op::F_ORD_EQUAL),
                        "nlt" => Some(op::F_ORD_LESS_THAN),
                        _ => None,
                    };
                    if let Some(ord_op) = inv_ord {
                        let ord = self.bin(ord_op, bt, a, b);
                        let res = self.m.value(op::LOGICAL_NOT, bt, &[ord]);
                        return self.lane_result(inst, res, guard);
                    }
                }
                // owstamp:skip-end owstamp:skip-v2-end
                let o = match cond {
                    "f" => { let k = self.m.const_bool(false); return self.lane_result(inst, k, guard); }
                    "tru" => { let k = self.m.const_bool(true); return self.lane_result(inst, k, guard); }
                    "lt" => op::F_ORD_LESS_THAN,
                    "eq" => op::F_ORD_EQUAL,
                    "le" => op::F_ORD_LESS_THAN_EQUAL,
                    "gt" => op::F_ORD_GREATER_THAN,
                    "lg" => op::F_ORD_NOT_EQUAL,
                    "ge" => op::F_ORD_GREATER_THAN_EQUAL,
                    "nge" => op::F_UNORD_LESS_THAN,
                    "nlg" => op::F_UNORD_EQUAL,
                    "ngt" => op::F_UNORD_LESS_THAN_EQUAL,
                    "nle" => op::F_UNORD_GREATER_THAN,
                    "neq" => op::F_UNORD_NOT_EQUAL,
                    "nlt" => op::F_UNORD_GREATER_THAN_EQUAL,
                    "o" | "u" => {
                        let na = self.m.value(op::IS_NAN, bt, &[a]);
                        let nb = self.m.value(op::IS_NAN, bt, &[b]);
                        let any = self.bin(op::LOGICAL_OR, bt, na, nb);
                        let r = if cond == "u" { any } else { self.m.value(op::LOGICAL_NOT, bt, &[any]) };
                        return self.lane_result(inst, r, guard);
                    }
                    _ => return Err("a float compare"),
                };
                self.bin(o, bt, a, b)
            }
            "u32" | "i32" | "u16" | "i16" => {
                let (a, b) = if ty.ends_with("16") {
                    let (mut a, mut b) = (self.half_src(inst, 0)?, self.half_src(inst, 1)?);
                    if ty == "i16" {
                        let (k0, k16) = (self.m.const_u32(0), self.m.const_u32(16));
                        a = self.m.value(op::BIT_FIELD_S_EXTRACT, u, &[a, k0, k16]);
                        b = self.m.value(op::BIT_FIELD_S_EXTRACT, u, &[b, k0, k16]);
                    }
                    (a, b)
                } else {
                    (self.src(inst, 0)?, self.src(inst, 1)?)
                };
                let signed = ty == "i32" || ty == "i16";
                let o = match cond {
                    "f" => { let k = self.m.const_bool(false); return self.lane_result(inst, k, guard); }
                    "t" => { let k = self.m.const_bool(true); return self.lane_result(inst, k, guard); }
                    "eq" => op::I_EQUAL,
                    "ne" | "lg" => op::I_NOT_EQUAL,
                    "lt" if signed => op::S_LESS_THAN,
                    "le" if signed => op::S_LESS_THAN_EQUAL,
                    "gt" if signed => op::S_GREATER_THAN,
                    "ge" if signed => op::S_GREATER_THAN_EQUAL,
                    "lt" => op::U_LESS_THAN,
                    "le" => op::U_LESS_THAN_EQUAL,
                    "gt" => op::U_GREATER_THAN,
                    "ge" => op::U_GREATER_THAN_EQUAL,
                    _ => return Err("an integer compare"),
                };
                self.bin(o, bt, a, b)
            }
            "u64" | "i64" => {
                let v = Self::valu(inst);
                let (Some(&op0), Some(&op1)) = (v.src.first(), v.src.get(1)) else {
                    return Err("a missing operand");
                };
                let (al, ah) = self.read_v64(inst, &op0)?;
                let (bl, bh) = self.read_v64(inst, &op1)?;
                let a = self.join64(al, ah);
                let b = self.join64(bl, bh);
                let signed = ty == "i64";
                let o = match cond {
                    "f" => { let k = self.m.const_bool(false); return self.lane_result(inst, k, guard); }
                    "t" => { let k = self.m.const_bool(true); return self.lane_result(inst, k, guard); }
                    "eq" => op::I_EQUAL,
                    "ne" | "lg" => op::I_NOT_EQUAL,
                    "lt" if signed => op::S_LESS_THAN,
                    "le" if signed => op::S_LESS_THAN_EQUAL,
                    "gt" if signed => op::S_GREATER_THAN,
                    "ge" if signed => op::S_GREATER_THAN_EQUAL,
                    "lt" => op::U_LESS_THAN,
                    "le" => op::U_LESS_THAN_EQUAL,
                    "gt" => op::U_GREATER_THAN,
                    "ge" => op::U_GREATER_THAN_EQUAL,
                    _ => return Err("a 64-bit compare"),
                };
                self.bin(o, bt, a, b)
            }
            _ => return Err("a compare of this type"),
        };
        self.lane_result(inst, r, guard)
    }

    fn write_lane_mask(&mut self, inst: &Inst, code: u8, r: Id, guard: Option<Id>) -> Result<(), Why> {
        let Some(w) = inst.write(Reg::S(code)) else { return Ok(()) };
        self.lane_bits.insert(w, r);
        if self.mask_as_data.contains(&w) {
            let cond = match guard {
                Some(g) => self.bin(op::LOGICAL_AND, self.t.bool, r, g),
                None => r,
            };
            let (lo, hi) = self.ballot_mask(cond);
            self.vals.insert(w, Val::U32(lo));
            if self.native.wave64
                && let Some(wh) = inst.write(Reg::S(code + 1))
            {
                self.vals.insert(wh, Val::U32(hi));
            }
        }
        Ok(())
    }

    /// A compare's per-lane result: the lane's bit of every mask it writes.
    fn lane_result(&mut self, inst: &Inst, r: Id, guard: Option<Id>) -> Result<(), Why> {
        let v = Self::valu(inst);
        let code = match v.dst {
            Some(Operand::Scalar { code, .. }) => code,
            _ => VCC,
        };
        for c in [code, EXEC] {
            self.write_lane_mask(inst, c, r, guard)?;
        }
        for &(_, w) in &inst.writes {
            self.vals.entry(w).or_insert(Val::Missing("a lane mask read as data"));
        }
        Ok(())
    }

    // ---- images ----

    fn is_vgpr_value(&self, v: Value) -> bool {
        self.p.inputs.iter().any(|&(r, x)| x == v && matches!(r, Reg::V(_)))
            || self.p.blocks.iter().any(|blk| {
                blk.phis.iter().any(|phi| phi.value == v && matches!(phi.reg, Reg::V(_)))
                    || blk.insts.iter().any(|inst| {
                        inst.writes.iter().any(|&(r, x)| x == v && matches!(r, Reg::V(_)))
                    })
            })
    }

    fn is_waterfall_load(&self, load: &(usize, usize), a: Option<&Address>) -> bool {
        if !self.waterfall_flatten {
            return false;
        }
        if self.res.waterfall.loads.contains(load) {
            return true;
        }
        a.is_some_and(|addr| {
            [addr.dynamic, addr.dynamic2]
                .into_iter()
                .flatten()
                .any(|v| self.is_vgpr_value(v))
        })
    }

    /// Resolve any resource descriptor source (table/heap load, per-lane fetch,
    /// scalar/lane select, or control-flow phi) to `(global_slot, uav, dynamic)`.
    /// Sets `*non_uniform = true` if the slot index can vary per lane.
    pub(super) fn resource_slot(&mut self, src: &Source, non_uniform: &mut bool) -> Result<(Id, bool, bool), Why> {
        let leaf_flags = |l: &Self, s: &Source| -> (bool, bool, bool) {
            let mut uav = false;
            let mut dynamic = false;
            let mut nu = false;
            for leaf in s.leaves() {
                if let Source::Loaded { load, first } | Source::Fetched { load, first } = leaf {
                    let scalar_a = l.res.scalar.iter().find(|x| x.0 == *load).map(|x| x.1);
                    if matches!(leaf, Source::Fetched { .. }) || l.is_waterfall_load(load, scalar_a.as_ref()) {
                        dynamic = true;
                        nu = true;
                    }
                    if let Some(a) = scalar_a
                        && let Some(e) = l.native.layout.get(a.param)
                    {
                        let at = a.offset.wrapping_add(u32::from(*first) * 4);
                        if l.native
                            .used
                            .iter()
                            .filter(|r| r.root == RootType::Table && r.user_data == e.user_data && r.table_offset_dwords * 4 <= at)
                            .max_by_key(|r| r.table_offset_dwords)
                            .is_some_and(|r| r.kind == ResourceType::Uav)
                        {
                            uav = true;
                        }
                        if a.has_dynamic() || e.root == RootType::ResourceHeap {
                            dynamic = true;
                        }
                    }
                }
            }
            (uav, dynamic, nu)
        };
        match src {
            Source::Loaded { load, first } | Source::Fetched { load, first } => {
                let mut a = self
                    .res
                    .scalar
                    .iter()
                    .find(|s| s.0 == *load)
                    .map(|s| s.1)
                    .ok_or("a descriptor from an untracked load")?;
                a.offset = a.offset.wrapping_add(u32::from(*first) * 4);
                let e = *self.native.layout.get(a.param).ok_or("a descriptor from title memory")?;
                let at = a.offset;
                let uav = self
                    .native
                    .used
                    .iter()
                    .filter(|r| r.root == RootType::Table && r.user_data == e.user_data && r.table_offset_dwords * 4 <= at)
                    .max_by_key(|r| r.table_offset_dwords)
                    .is_some_and(|r| r.kind == ResourceType::Uav);
                let per_lane = matches!(src, Source::Fetched { .. }) || self.is_waterfall_load(load, Some(&a));
                if per_lane {
                    *non_uniform = true;
                }
                let dynamic = a.has_dynamic() || e.root == RootType::ResourceHeap || per_lane;
                Ok((self.table_slot(&a)?, uav, dynamic))
            }
            Source::Select { scc, args } => {
                if args.first().is_some_and(|a| args.iter().all(|b| b == a)) {
                    let first = args[0].clone();
                    return self.resource_slot(&first, non_uniform);
                }
                if args.len() != 2 {
                    return Err("a descriptor select with unexpected arms");
                }
                let (s0, u0, d0) = self.resource_slot(&args[0], non_uniform)?;
                let (s1, u1, d1) = self.resource_slot(&args[1], non_uniform)?;
                let c = match self.get(*scc)? {
                    Val::Bool(x) => x,
                    Val::U32(x) => {
                        let z = self.m.const_u32(0);
                        self.bin(op::I_NOT_EQUAL, self.t.bool, x, z)
                    }
                    Val::Missing(w) => return Err(w),
                };
                let slot = self.m.value(op::SELECT, self.t.u32, &[c, s0, s1]);
                Ok((slot, u0 || u1, d0 || d1))
            }
            Source::Lanes { mask, args } => {
                if args.first().is_some_and(|a| args.iter().all(|b| b == a)) {
                    let first = args[0].clone();
                    return self.resource_slot(&first, non_uniform);
                }
                if args.len() != 2 {
                    return Err("a per-lane descriptor select with unexpected arms");
                }
                *non_uniform = true;
                let (s0, u0, d0) = self.resource_slot(&args[0], non_uniform)?;
                let (s1, u1, d1) = self.resource_slot(&args[1], non_uniform)?;
                let c = if let Some(&b) = self.st.masks.get(mask) {
                    self.boolean(b)?
                } else {
                    let lo = self.u32_of(*mask)?;
                    let hi = if self.native.wave64 {
                        match self.high_of.get(mask).copied() {
                            Some(hv) => Some(self.u32_of(hv)?),
                            None => Some(self.m.const_u32(0)),
                        }
                    } else {
                        None
                    };
                    self.lane_bit(lo, hi)
                };
                let slot = self.m.value(op::SELECT, self.t.u32, &[c, s0, s1]);
                Ok((slot, u0 || u1, d0 || d1 || true))
            }
            Source::Phi { block, args } => {
                if args.first().is_some_and(|a| args.iter().all(|b| b == a)) {
                    let first = args[0].clone();
                    return self.resource_slot(&first, non_uniform);
                }
                let opt_args: Vec<Option<Source>> = args.iter().cloned().map(Some).collect();
                let var = self
                    .resource_joins
                    .get(block)
                    .and_then(|j| j.iter().find(|(a, _)| a == &opt_args))
                    .map(|j| j.1)
                    .ok_or("a resource chosen by control flow")?;
                if let Some(&why) = self.resource_join_missing.get(&var) {
                    return Err(why);
                }
                let slot = self.m.value(op::LOAD, self.t.u32, &[var]);
                let (uav, dynamic, leaf_nu) = leaf_flags(self, src);
                if leaf_nu {
                    *non_uniform = true;
                }
                Ok((slot, uav, dynamic))
            }
            Source::LanePhi { block, args } => {
                let first = args.iter().flatten().next();
                if let Some(f) = first
                    && args.iter().flatten().all(|a| a == f)
                {
                    let f = f.clone();
                    return self.resource_slot(&f, non_uniform);
                }
                *non_uniform = true;
                let var = self
                    .resource_joins
                    .get(block)
                    .and_then(|j| j.iter().find(|(a, _)| a == args))
                    .map(|j| j.1)
                    .ok_or("a per-lane resource chosen by control flow")?;
                if let Some(&why) = self.resource_join_missing.get(&var) {
                    return Err(why);
                }
                let slot = self.m.value(op::LOAD, self.t.u32, &[var]);
                let (uav, dynamic, _) = leaf_flags(self, src);
                Ok((slot, uav, dynamic || true))
            }
            _ => Err("an image descriptor from elsewhere"),
        }
    }

    pub(super) fn decorate_non_uniform(&mut self, idx: Id, ptr: Id, cap: u32) {
        self.m.capability(5301); // ShaderNonUniform
        self.m.capability(cap);
        self.m.decorate_non_uniform_id(idx);
        self.m.decorate_non_uniform_id(ptr);
    }

    /// The slot a table descriptor source names, whether it is a UAV, and
    /// whether the slot index is dynamic (computed at runtime or from the
    /// global resource heap).
    fn image_slot(&mut self, src: &Source, non_uniform: &mut bool) -> Result<(Id, bool, bool), Why> {
        self.resource_slot(src, non_uniform)
    }

    /// The global sampler slot a sampler descriptor source names.
    /// Sets `*non_uniform = true` if the slot index can vary per lane.
    pub(super) fn sampler_index(&mut self, src: &Source, non_uniform: &mut bool) -> Result<Id, Why> {
        match src {
            Source::Loaded { load, first } | Source::Fetched { load, first } => {
                let mut a = self
                    .res
                    .scalar
                    .iter()
                    .find(|s| s.0 == *load)
                    .map(|s| s.1)
                    .ok_or("a sampler from an untracked load")?;
                if matches!(src, Source::Fetched { .. }) || self.is_waterfall_load(load, Some(&a)) {
                    *non_uniform = true;
                }
                a.offset = a.offset.wrapping_add(u32::from(*first) * 4);
                self.heap_slot(&a, true)
            }
            Source::Constant(words) if words.len() >= 4 => {
                let w = [words[0], words[1], words[2], words[3]];
                let slot = (self.sampler_slot)(w);
                self.samplers.push((slot, w));
                Ok(self.m.const_u32(slot))
            }
            Source::Constant(_) => Err("a short constant sampler"),
            Source::Built { .. } => Err("a sampler built around an address"),
            // Every path the same sampler: that one.
            Source::Phi { args, .. } | Source::Select { args, .. } | Source::Lanes { args, .. }
                if args.first().is_some_and(|a| args.iter().all(|b| b == a)) =>
            {
                let first = args[0].clone();
                self.sampler_index(&first, non_uniform)
            }
            Source::Select { scc, args } if args.len() == 2 => {
                let s0 = self.sampler_index(&args[0], non_uniform)?;
                let s1 = self.sampler_index(&args[1], non_uniform)?;
                let c = match self.get(*scc)? {
                    Val::Bool(x) => x,
                    Val::U32(x) => {
                        let z = self.m.const_u32(0);
                        self.bin(op::I_NOT_EQUAL, self.t.bool, x, z)
                    }
                    Val::Missing(w) => return Err(w),
                };
                Ok(self.m.value(op::SELECT, self.t.u32, &[c, s0, s1]))
            }
            Source::Lanes { mask, args } if args.len() == 2 => {
                *non_uniform = true;
                let s0 = self.sampler_index(&args[0], non_uniform)?;
                let s1 = self.sampler_index(&args[1], non_uniform)?;
                let c = if let Some(&b) = self.st.masks.get(mask) {
                    self.boolean(b)?
                } else {
                    let lo = self.u32_of(*mask)?;
                    let hi = if self.native.wave64 {
                        match self.high_of.get(mask).copied() {
                            Some(hv) => Some(self.u32_of(hv)?),
                            None => Some(self.m.const_u32(0)),
                        }
                    } else {
                        None
                    };
                    self.lane_bit(lo, hi)
                };
                Ok(self.m.value(op::SELECT, self.t.u32, &[c, s0, s1]))
            }
            // Different samplers by path: the slot each predecessor stored
            // as it left (`store_joins`).
            Source::Phi { block, args } => {
                if src.leaves().into_iter().any(|leaf| match leaf {
                    Source::Fetched { .. } => true,
                    Source::Loaded { load, .. } => {
                        let scalar_a = self.res.scalar.iter().find(|x| x.0 == *load).map(|x| x.1);
                        self.is_waterfall_load(load, scalar_a.as_ref())
                    }
                    _ => false,
                }) {
                    *non_uniform = true;
                }
                let opt_args: Vec<Option<Source>> = args.iter().cloned().map(Some).collect();
                let var = self
                    .sampler_joins
                    .get(block)
                    .and_then(|j| j.iter().find(|(a, _)| a == &opt_args))
                    .map(|j| j.1)
                    .ok_or("a sampler chosen by control flow")?;
                if let Some(&why) = self.sampler_join_missing.get(&var) {
                    return Err(why);
                }
                Ok(self.m.value(op::LOAD, self.t.u32, &[var]))
            }
            Source::LanePhi { block, args } => {
                if let Some(f) = args.iter().flatten().next()
                    && args.iter().flatten().all(|a| a == f)
                {
                    let f = f.clone();
                    return self.sampler_index(&f, non_uniform);
                }
                *non_uniform = true;
                let var = self
                    .sampler_joins
                    .get(block)
                    .and_then(|j| j.iter().find(|(a, _)| a == args))
                    .map(|j| j.1)
                    .ok_or("a per-lane sampler chosen by control flow")?;
                if let Some(&why) = self.sampler_join_missing.get(&var) {
                    return Err(why);
                }
                Ok(self.m.value(op::LOAD, self.t.u32, &[var]))
            }
            _ => Err("a sampler chosen by control flow"),
        }
    }

    fn samplers(&mut self) -> (Id, Id, Id) {
        let ty = self.m.ty(Type::Sampler);
        if let Some((var, elem)) = self.samplers_var {
            return (var, elem, ty);
        }
        self.m.capability(5302); // RuntimeDescriptorArray
        let arr = self.m.ty(Type::RuntimeArray(ty));
        let ptr = self.m.ty(Type::Pointer(UNIFORM_CONSTANT, arr));
        let var = self.m.variable(ptr, UNIFORM_CONSTANT);
        self.m.decorate(var, &[DESCRIPTOR_SET, 0]);
        self.m.decorate(var, &[BINDING, BINDING_SAMPLERS]);
        self.interface.push(var);
        let elem = self.m.ty(Type::Pointer(UNIFORM_CONSTANT, ty));
        self.samplers_var = Some((var, elem));
        (var, elem, ty)
    }

    fn image_var(&mut self, key: ImageKey) -> (Id, Id, Id) {
        if let Some(&v) = self.images.get(&key) {
            return v;
        }
        let dim = key.dim;
        if dim == 0 {
            self.m.capability(if key.storage { 44 } else { 43 }); // Image1D / Sampled1D
        }
        if key.ms && key.arrayed {
            self.m.capability(48); // ImageMSArray
        }
        if key.storage {
            self.m.capability(55); // StorageImageReadWithoutFormat
            self.m.capability(56); // StorageImageWriteWithoutFormat
        }
        self.m.capability(5302); // RuntimeDescriptorArray
        let (sampled_ty, fmt) = if key.u64_texel {
            self.m.extension("SPV_EXT_shader_image_int64");
            self.m.capability(12); // Int64Atomics
            self.m.capability(5016); // Int64ImageEXT
            (self.t.u64, 40) // R64ui
        } else if key.u32_texel {
            (self.t.u32, 33) // R32ui
        } else {
            (self.t.f32, 0) // Unknown
        };
        let image = self.m.ty(Type::Image(
            sampled_ty,
            dim,
            0,
            u32::from(key.arrayed),
            u32::from(key.ms),
            if key.storage { 2 } else { 1 },
            fmt,
        ));
        let arr = self.m.ty(Type::RuntimeArray(image));
        let ptr = self.m.ty(Type::Pointer(UNIFORM_CONSTANT, arr));
        let var = self.m.variable(ptr, UNIFORM_CONSTANT);
        self.m.decorate(var, &[DESCRIPTOR_SET, 0]);
        self.m.decorate(var, &[BINDING, if key.storage { BINDING_STORAGE } else { BINDING_SAMPLED }]);
        self.interface.push(var);
        let elem = self.m.ty(Type::Pointer(UNIFORM_CONSTANT, image));
        self.images.insert(key, (var, elem, image));
        (var, elem, image)
    }

    /// Reconstruct the 3D cube direction vector from GFX10 face coordinates
    /// `(s, t, face)` where `s, t in [1, 2]` (`v_cubesc`/`v_cubetc` over
    /// `|v_cubema|` + 1.5) and `face in 0..6` (`v_cubeid_f32`).
    fn cube_direction(&mut self, s: Id, t: Id, face: Id) -> [Id; 3] {
        let (u, f32t, bt) = (self.t.u32, self.t.f32, self.t.bool);
        let (two, three) = (self.m.const_f32(2.0), self.m.const_f32(3.0));
        let cu = self.bin(op::F_MUL, f32t, s, two);
        let cu = self.bin(op::F_SUB, f32t, cu, three);
        let cv = self.bin(op::F_MUL, f32t, t, two);
        let cv = self.bin(op::F_SUB, f32t, cv, three);
        let nu = self.m.value(op::F_NEGATE, f32t, &[cu]);
        let nv = self.m.value(op::F_NEGATE, f32t, &[cv]);
        let (one, mone) = (self.m.const_f32(1.0), self.m.const_f32(-1.0));
        let f = self.m.value(op::CONVERT_F_TO_U, u, &[face]);
        // owstamp:skip-begin owstamp:skip-v2-begin
        if super::super::fast_part("cube") {
            let is = [0u32, 1, 2, 3, 4, 5].map(|n| {
                let kn = self.m.const_u32(n);
                self.bin(op::I_EQUAL, bt, f, kn)
            });
            // X: [one, mone, cu, cu, cu, nu] -> default cu
            let rx = self.m.value(op::SELECT, f32t, &[is[0], one, cu]);
            let rx = self.m.value(op::SELECT, f32t, &[is[1], mone, rx]);
            let rx = self.m.value(op::SELECT, f32t, &[is[5], nu, rx]);
            // Y: [nv, nv, one, mone, nv, nv] -> default nv
            let ry = self.m.value(op::SELECT, f32t, &[is[2], one, nv]);
            let ry = self.m.value(op::SELECT, f32t, &[is[3], mone, ry]);
            // Z: [nu, cu, cv, nv, one, mone] -> default nu
            let rz = self.m.value(op::SELECT, f32t, &[is[1], cu, nu]);
            let rz = self.m.value(op::SELECT, f32t, &[is[2], cv, rz]);
            let rz = self.m.value(op::SELECT, f32t, &[is[3], nv, rz]);
            let rz = self.m.value(op::SELECT, f32t, &[is[4], one, rz]);
            let rz = self.m.value(op::SELECT, f32t, &[is[5], mone, rz]);
            return [rx, ry, rz];
        }
        // owstamp:skip-end owstamp:skip-v2-end
        // Per face: +x, -x, +y, -y, +z, -z.
        let table = [
            [one, mone, cu, cu, cu, nu],
            [nv, nv, one, mone, nv, nv],
            [nu, cu, cv, nv, one, mone],
        ];
        table.map(|row| {
            let mut r = row[0];
            for (n, &x) in row.iter().enumerate().skip(1) {
                let kn = self.m.const_u32(n as u32);
                let is = self.bin(op::I_EQUAL, bt, f, kn);
                r = self.m.value(op::SELECT, f32t, &[is, x, r]);
            }
            r
        })
    }

    /// Write selected channels of `texel` (`fvec4`) into VGPRs starting at `reg`,
    /// packing two 16-bit channels per VGPR when `d16` is true.
    fn write_image_texel(
        &mut self,
        inst: &Inst,
        slot: Id,
        reg: u8,
        dmask: u8,
        d16: bool,
        texel: Id,
        guard: Option<Id>,
    ) -> Result<(), Why> {
        let mut chs = Vec::with_capacity(4);
        for k in 0..4u32 {
            if dmask >> k & 1 != 0 {
                chs.push(self.m.value(op::COMPOSITE_EXTRACT, self.t.f32, &[texel, k]));
            }
        }
        if d16 {
            let d16_kind = super::d16_int_fix().then(|| self.record(slot, 5));
            let zf = self.m.const_f32(0.0);
            for (p, chunk) in chs.chunks(2).enumerate() {
                let c0 = chunk[0];
                let c1 = chunk.get(1).copied().unwrap_or(zf);
                let packed = self.pack_d16_pair(c0, c1, d16_kind);
                self.write(inst, Reg::V(reg + p as u8), packed, guard)?;
            }
        } else {
            for (n, c) in chs.into_iter().enumerate() {
                let x = self.as_u32(c);
                self.write(inst, Reg::V(reg + n as u8), x, guard)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn image_atomic_wide(
        &mut self, inst: &Inst, site: Site, slot: Id, dim: u32, arrayed: bool, ms: bool,
        non_uniform: bool, reg: u8, coords: usize,
        address: &impl Fn(&mut Self, usize) -> Result<Id, Why>, operator: u16, returns: bool,
    ) -> Result<(), Why> {
        let u = self.t.u32;
        let wide = self.t.u64;
        let zero = self.m.const_u32(0);
        let one = self.m.const_u32(1);
        let alias = self.record(slot, 4);
        let bound = self.bin(op::I_NOT_EQUAL, self.t.bool, alias, zero);
        let guard = match self.guard(site.0, site.1)? {
            Some(exec) => self.bin(op::LOGICAL_AND, self.t.bool, bound, exec),
            None => bound,
        };
        let take_pair = |l: &mut Self, reg: u8| -> Result<Id, Why> {
            let lo = l.u32_of(inst.read(Reg::V(reg)).ok_or("64-bit image atomic operand")?)?;
            let hi = l.u32_of(inst.read(Reg::V(reg + 1)).ok_or("64-bit image atomic operand")?)?;
            Ok(l.join64(lo, hi))
        };
        let value = take_pair(self, reg)?;
        let compare = if operator == op::ATOMIC_COMPARE_EXCHANGE { Some(take_pair(self, reg + 2)?) } else { None };
        let positions = (0..coords).map(|k| address(self, k)).collect::<Result<Vec<_>, _>>()?;
        let pos = if coords == 1 { positions[0] } else {
            let ty = self.m.vec(u, coords as u32);
            self.m.value(op::COMPOSITE_CONSTRUCT, ty, &positions)
        };
        let sample = if ms { address(self, coords)? } else { zero };
        let header = self.m.cur_label;
        let merge = self.begin_if(guard);
        let index = self.bin(op::I_SUB, u, alias, one);
        let (var, elem, _) = self.image_var(ImageKey { dim, arrayed, ms, storage: true, u32_texel: false, u64_texel: true });
        let image = self.m.value(op::ACCESS_CHAIN, elem, &[var, index]);
        if non_uniform { self.decorate_non_uniform(index, image, 5305); }
        let ptr_ty = self.m.ty(Type::Pointer(IMAGE_SC, wide));
        let ptr = self.m.value(op::IMAGE_TEXEL_POINTER, ptr_ty, &[image, pos, sample]);
        let scope = self.m.const_u32(1);
        let old = match compare {
            Some(compare) => self.m.value(operator, wide, &[ptr, scope, zero, zero, value, compare]),
            None => self.m.value(operator, wide, &[ptr, scope, zero, value]),
        };
        let then = self.m.cur_label;
        self.end_if(merge);
        if returns {
            let old = self.m.value(op::PHI, wide, &[old, then, value, header]);
            let words = self.m.value(op::BITCAST, self.t.uvec2, &[old]);
            let lo = self.m.value(op::COMPOSITE_EXTRACT, u, &[words, 0]);
            let hi = self.m.value(op::COMPOSITE_EXTRACT, u, &[words, 1]);
            self.write(inst, Reg::V(reg), lo, None)?;
            self.write(inst, Reg::V(reg + 1), hi, None)?;
        }
        Ok(())
    }

    pub(super) fn image(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Image { data, addr, dmask, dim, a16, d16, tfe, lwe, unorm, .. } = &inst.fields else {
            unreachable!()
        };
        if *tfe || *lwe {
            return Err("an image access with tfe or lwe");
        }
        let a16 = *a16;
        let d16 = *d16;
        let unorm = *unorm;
        let name = inst.name();
        if matches!(name, "image_bvh_intersect_ray" | "image_bvh64_intersect_ray") {
            return self.bvh(inst, b, i);
        }
        let dmask = if *dmask == 0 { 1 } else { *dmask };
        let site = (b, i);
        let is_sampled_op = name.starts_with("image_sample")
            || name.starts_with("image_gather4")
            || name == "image_get_lod";
        let (sdim, coords, arrayed, ms, is_cube) = match dim {
            0 => (0, 1, false, false, false),
            1 => (1, 2, false, false, false),
            2 => (2, 3, false, false, false),
            // Cube: sampled/gather/lod uses Dim::Cube + cube_direction;
            // direct load/store/atomic uses 2D_ARRAY (x, y, face).
            3 if is_sampled_op => (3, 3, false, false, true),
            3 => (1, 3, true, false, false),
            4 => (0, 2, true, false, false),
            5 => (1, 3, true, false, false),
            // MSAA: 2D_MSAA (x, y, sample) and 2D_MSAA_ARRAY (x, y, slice, sample).
            6 => (1, 2, false, true, false),
            7 => (1, 3, true, true, false),
            _ => return Err("an image dimension (cube or MSAA)"),
        };
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + k));
            }
        }
        let u = self.t.u32;
        // Full 32-bit address VGPR at `reg_idx` (offset, bias, dref).
        let addr_reg = |l: &mut Self, reg_idx: usize| -> Result<Id, Why> {
            let r = *regs.get(reg_idx).ok_or("an image address")?;
            let v = inst.read(Reg::V(r)).ok_or("an image address")?;
            l.u32_of(v)
        };
        // With a16, two 16-bit components per VGPR starting at `base_reg`, low half first.
        let addr_packed = |l: &mut Self, base_reg: usize, k: usize| -> Result<Id, Why> {
            let x = addr_reg(l, base_reg + if a16 { k / 2 } else { k })?;
            if !a16 {
                return Ok(x);
            }
            let (at, k16) = (l.m.const_u32(16 * (k as u32 % 2)), l.m.const_u32(16));
            Ok(l.m.value(op::BIT_FIELD_U_EXTRACT, l.t.u32, &[x, at, k16]))
        };
        let addr_u32 = |l: &mut Self, k: usize| -> Result<Id, Why> { addr_packed(l, 0, k) };
        let to_f32 = |l: &mut Self, x: Id| -> Id {
            if a16 {
                let fvec2 = l.m.vec(l.t.f32, 2);
                let pair = l.m.ext(fvec2, glsl::UNPACK_HALF_2X16, &[x]);
                l.m.value(op::COMPOSITE_EXTRACT, l.t.f32, &[pair, 0])
            } else {
                l.as_float(x)
            }
        };
        let src = self.descriptor(site, Role::Resource).cloned().ok_or("an untracked image")?;
        let mut non_uniform = false;
        let (slot, uav, dynamic) = self.image_slot(&src, &mut non_uniform)?;
        if !uav && dynamic && !name.starts_with("image_atomic_") && name != "image_store" {
            // owstamp:skip-begin owstamp:skip-v2-begin
            let eff_guard = self.st.guards[b][i].filter(|&g| {
                self.known_atoms
                    .get(b)
                    .is_none_or(|m| super::eval_bdd_known(&self.st.bools, g, m) != Some(true))
            });
            let skip_mark = super::super::fast_part("mark") && self.already_marked_image(&src, b, eff_guard);
            if !skip_mark {
            // owstamp:skip-end owstamp:skip-v2-end
            let guard = self.guard(b, i)?;
            // owstamp:skip-begin owstamp:skip-v2-begin
            if !self.mark_later(slot, guard) {
            // owstamp:skip-end owstamp:skip-v2-end
            self.mark_image_use(slot, guard);
            // owstamp:skip-begin owstamp:skip-v2-begin
            }
            if super::super::fast_part("mark") {
                self.marked_images.push((src.clone(), b, eff_guard));
            }
            }
            // owstamp:skip-end owstamp:skip-v2-end
        }
        if is_sampled_op {
            if ms {
                return Err("a sample from a multisampled image");
            }
            let gather = name.starts_with("image_gather4");
            let is_lod_query = name == "image_get_lod";
            let has_off = name.ends_with("_o");
            let stripped = name.strip_suffix("_o").unwrap_or(name);
            let has_cl = stripped.ends_with("_cl");
            let stripped = stripped.strip_suffix("_cl").unwrap_or(stripped);
            let cmp = stripped.contains("_c_") || stripped.ends_with("_c");
            let (bias, lod, lz, grad) = match stripped {
                "image_get_lod" | "image_sample" | "image_sample_c" | "image_gather4"
                | "image_gather4_c" => (false, false, false, false),
                "image_sample_lz" | "image_sample_c_lz" | "image_gather4_lz"
                | "image_gather4_c_lz" => (false, false, true, false),
                "image_sample_l" | "image_sample_c_l" | "image_gather4_l" => (false, true, false, false),
                "image_sample_b" | "image_sample_c_b" => (true, false, false, false),
                "image_sample_d" | "image_sample_c_d" => (false, false, false, true),
                _ => return Err(name),
            };
            if uav {
                return Err("a sample from a storage view");
            }
            if gather && dmask.count_ones() != 1 {
                return Err("a gather of several channels");
            }
            if cmp && !gather && dmask.count_ones() != 1 {
                return Err("a comparison sample of several channels");
            }
            let ssrc = self.descriptor(site, Role::Sampler).cloned().ok_or("an untracked sampler")?;
            let mut sampler_non_uniform = false;
            let sslot = self.sampler_index(&ssrc, &mut sampler_non_uniform)?;
            let (var, elem, ity) = self.image_var(ImageKey { dim: sdim, arrayed, ms: false, storage: false, u32_texel: false, u64_texel: false });
            let ptr = self.m.value(op::ACCESS_CHAIN, elem, &[var, slot]);
            let image = self.m.value(op::LOAD, ity, &[ptr]);
            if non_uniform {
                self.decorate_non_uniform(slot, ptr, 5304); // SampledImageArrayNonUniformIndexing
                self.m.decorate_non_uniform_id(image);
            }
            let (svar, selem, sty) = self.samplers();
            let sptr = self.m.value(op::ACCESS_CHAIN, selem, &[svar, sslot]);
            let sampler = self.m.value(op::LOAD, sty, &[sptr]);
            if sampler_non_uniform {
                self.decorate_non_uniform(sslot, sptr, 5304);
                self.m.decorate_non_uniform_id(sampler);
            }
            let sit = self.m.ty(Type::SampledImage(ity));
            let combined = self.m.value(op::SAMPLED_IMAGE, sit, &[image, sampler]);
            if non_uniform || sampler_non_uniform {
                self.m.decorate_non_uniform_id(combined);
            }

            let first = usize::from(has_off) + usize::from(bias) + usize::from(cmp);
            let spatial = coords - usize::from(arrayed);
            let grads = if is_cube { 2 } else { spatial };
            let deriv_regs = if grad {
                if a16 { grads.div_ceil(2) } else { grads }
            } else {
                0
            };
            let coord_base = first + 2 * deriv_regs;
            let read_coords = if is_lod_query { spatial } else { coords };
            let mut fs = Vec::with_capacity(read_coords);
            for k in 0..read_coords {
                let x = addr_packed(self, coord_base, k)?;
                fs.push(to_f32(self, x));
            }
            if is_cube {
                let dir = self.cube_direction(fs[0], fs[1], fs[2]);
                fs[0] = dir[0];
                fs[1] = dir[1];
                fs[2] = dir[2];
            }
            if unorm && !is_cube {
                self.m.capability(50); // ImageQuery
                let zero = self.m.const_u32(0);
                let sz_ty = if spatial == 1 { u } else { self.m.vec(u, spatial as u32) };
                let sz = self.m.value(op::IMAGE_QUERY_SIZE_LOD, sz_ty, &[image, zero]);
                for k in 0..spatial {
                    let dim_u = if spatial == 1 {
                        sz
                    } else {
                        self.m.value(op::COMPOSITE_EXTRACT, u, &[sz, k as u32])
                    };
                    let dim_f = self.m.value(op::CONVERT_U_TO_F, self.t.f32, &[dim_u]);
                    fs[k] = self.bin(op::F_DIV, self.t.f32, fs[k], dim_f);
                }
            }
            let coord = if fs.len() == 1 {
                fs[0]
            } else {
                let vt = self.m.vec(self.t.f32, fs.len() as u32);
                self.m.value(op::COMPOSITE_CONSTRUCT, vt, &fs)
            };
            let Operand::Vector { reg, .. } = *data else {
                return Err("image data outside VGPRs");
            };
            let guard = self.guard(b, i)?;

            if is_lod_query {
                self.m.capability(50); // ImageQuery
                let fvec2 = self.m.vec(self.t.f32, 2);
                let q = self.m.value(op::IMAGE_QUERY_LOD, fvec2, &[combined, coord]);
                let mut n = 0u8;
                for k in 0..2u32 {
                    if dmask >> k & 1 != 0 {
                        let c = self.m.value(op::COMPOSITE_EXTRACT, self.t.f32, &[q, k]);
                        let x = self.as_u32(c);
                        self.write(inst, Reg::V(reg + n), x, guard)?;
                        n += 1;
                    }
                }
                return Ok(());
            }

            let off_vec = if has_off && !is_cube {
                let w = addr_reg(self, 0)?;
                let i32t = self.m.ty(Type::Int(32, true));
                let k6 = self.m.const_u32(6);
                let mut os = Vec::with_capacity(spatial);
                for k in 0..spatial {
                    let at = self.m.const_u32(8 * k as u32);
                    let o = self.m.value(op::BIT_FIELD_S_EXTRACT, u, &[w, at, k6]);
                    os.push(self.m.value(op::BITCAST, i32t, &[o]));
                }
                Some(if spatial == 1 {
                    os[0]
                } else {
                    let vt = self.m.vec(i32t, spatial as u32);
                    self.m.value(op::COMPOSITE_CONSTRUCT, vt, &os)
                })
            } else {
                None
            };

            let read_grad_vecs = |l: &mut Self| -> Result<(Id, Id), Why> {
                let mut dx = Vec::with_capacity(grads);
                let mut dy = Vec::with_capacity(grads);
                for k in 0..grads {
                    let x = addr_packed(l, first, k)?;
                    dx.push(to_f32(l, x));
                    let y = addr_packed(l, first + deriv_regs, k)?;
                    dy.push(to_f32(l, y));
                }
                let mk = |l: &mut Self, vs: &[Id]| {
                    if vs.len() == 1 {
                        vs[0]
                    } else {
                        let vt = l.m.vec(l.t.f32, vs.len() as u32);
                        l.m.value(op::COMPOSITE_CONSTRUCT, vt, vs)
                    }
                };
                Ok((mk(l, &dx), mk(l, &dy)))
            };

            let cube_grad_lod = |l: &mut Self| -> Result<Id, Why> {
                l.m.capability(50); // ImageQuery
                let f32t = l.t.f32;
                let zero = l.m.const_u32(0);
                let sz = l.m.value(op::IMAGE_QUERY_SIZE_LOD, l.t.uvec2, &[image, zero]);
                let w = l.m.value(op::COMPOSITE_EXTRACT, u, &[sz, 0]);
                let wf = l.m.value(op::CONVERT_U_TO_F, f32t, &[w]);
                let mut lens = [0u32; 2];
                for (axis, slot_l) in lens.iter_mut().enumerate() {
                    let a_raw = addr_packed(l, first + axis * deriv_regs, 0)?;
                    let a = to_f32(l, a_raw);
                    let b_raw = addr_packed(l, first + axis * deriv_regs, 1)?;
                    let b = to_f32(l, b_raw);
                    let aa = l.bin(op::F_MUL, f32t, a, a);
                    let bb = l.bin(op::F_MUL, f32t, b, b);
                    let sum = l.bin(op::F_ADD, f32t, aa, bb);
                    *slot_l = l.m.ext(f32t, glsl::SQRT, &[sum]);
                }
                let rho = l.m.ext(f32t, glsl::FMAX, &[lens[0], lens[1]]);
                let texels = l.bin(op::F_MUL, f32t, rho, wf);
                let tiny = l.m.const_f32(1.0e-30);
                let safe = l.m.ext(f32t, glsl::FMAX, &[texels, tiny]);
                Ok(l.m.ext(f32t, glsl::LOG2, &[safe]))
            };

            if cmp && !gather {
                let dref_u = addr_reg(self, usize::from(has_off) + usize::from(bias))?;
                let dref = self.as_float(dref_u);
                let implicit = self.native.stage == HwStage::Ps && !lod && !lz && !grad;
                let r = if grad {
                    if is_cube {
                        let lvl = cube_grad_lod(self)?;
                        self.m.value(op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD, self.t.f32, &[combined, coord, dref, 0x2, lvl])
                    } else {
                        let (dx, dy) = read_grad_vecs(self)?;
                        self.m.value(op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD, self.t.f32, &[combined, coord, dref, 0x4, dx, dy])
                    }
                } else if implicit && bias {
                    let b_u = addr_reg(self, usize::from(has_off))?;
                    let b_f = to_f32(self, b_u);
                    self.m.value(op::IMAGE_SAMPLE_DREF_IMPLICIT_LOD, self.t.f32, &[combined, coord, dref, 0x1, b_f])
                } else if implicit {
                    self.m.value(op::IMAGE_SAMPLE_DREF_IMPLICIT_LOD, self.t.f32, &[combined, coord, dref])
                } else {
                    let lvl = if lod {
                        let x = addr_packed(self, coord_base, coords)?;
                        to_f32(self, x)
                    } else {
                        self.m.const_f32(0.0)
                    };
                    self.m.value(op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD, self.t.f32, &[combined, coord, dref, 0x2, lvl])
                };
                let x = if d16 {
                    let fvec2 = self.m.vec(self.t.f32, 2);
                    let zf = self.m.const_f32(0.0);
                    let v2 = self.m.value(op::COMPOSITE_CONSTRUCT, fvec2, &[r, zf]);
                    self.m.ext(u, glsl::PACK_HALF_2X16, &[v2])
                } else {
                    self.as_u32(r)
                };
                return self.write(inst, Reg::V(reg), x, guard);
            }

            if gather {
                let comp = dmask.trailing_zeros();
                let off_xy = if has_off && !is_cube {
                    let w = addr_reg(self, 0)?;
                    let (k0, k8, k6) = (self.m.const_u32(0), self.m.const_u32(8), self.m.const_u32(6));
                    let ox = self.m.value(op::BIT_FIELD_S_EXTRACT, u, &[w, k0, k6]);
                    let oy = self.m.value(op::BIT_FIELD_S_EXTRACT, u, &[w, k8, k6]);
                    Some((ox, oy))
                } else {
                    None
                };
                let texel = if cmp {
                    let dref_u = addr_reg(self, usize::from(has_off) + usize::from(bias))?;
                    let dref = self.as_float(dref_u);
                    if let Some(ov) = off_vec {
                        self.m.capability(25); // ImageGatherExtended
                        self.m.value(op::IMAGE_DREF_GATHER, self.t.fvec4, &[combined, coord, dref, 0x10, ov])
                    } else {
                        self.m.value(op::IMAGE_DREF_GATHER, self.t.fvec4, &[combined, coord, dref])
                    }
                } else if lod {
                    // Explicit-mip gather (2D non-arrayed): 4 texel fetches at that mip.
                    if sdim != 1 || arrayed {
                        return Err(name);
                    }
                    self.m.capability(50); // ImageQuery
                    let lod_u = addr_packed(self, coord_base, coords)?;
                    let lod_f = to_f32(self, lod_u);
                    let f32t = self.t.f32;
                    let zf = self.m.const_f32(0.0);
                    let lod_f = self.m.ext(f32t, glsl::FMAX, &[lod_f, zf]);
                    let lod_f = self.m.ext(f32t, glsl::ROUND_EVEN, &[lod_f]);
                    let mip = self.m.value(op::CONVERT_F_TO_U, u, &[lod_f]);
                    let sz = self.m.value(op::IMAGE_QUERY_SIZE_LOD, self.t.uvec2, &[image, mip]);
                    let half = self.m.const_f32(0.5);
                    let one = self.m.const_f32(1.0);
                    let (mut lo_c, mut hi_c) = ([0u32; 2], [0u32; 2]);
                    for k in 0..2 {
                        let n = self.m.value(op::COMPOSITE_EXTRACT, u, &[sz, k as u32]);
                        let nf = self.m.value(op::CONVERT_U_TO_F, f32t, &[n]);
                        let last = self.bin(op::F_SUB, f32t, nf, one);
                        let t = self.bin(op::F_MUL, f32t, fs[k], nf);
                        let t = self.bin(op::F_SUB, f32t, t, half);
                        let mut first_f = self.m.ext(f32t, glsl::FLOOR, &[t]);
                        if let Some((ox, oy)) = off_xy {
                            let o_f = self.m.value(op::CONVERT_S_TO_F, f32t, &[if k == 0 { ox } else { oy }]);
                            first_f = self.bin(op::F_ADD, f32t, first_f, o_f);
                        }
                        let next_f = self.bin(op::F_ADD, f32t, first_f, one);
                        let c0 = self.m.ext(f32t, glsl::FCLAMP, &[first_f, zf, last]);
                        let c1 = self.m.ext(f32t, glsl::FCLAMP, &[next_f, zf, last]);
                        lo_c[k] = self.m.value(op::CONVERT_F_TO_U, u, &[c0]);
                        hi_c[k] = self.m.value(op::CONVERT_F_TO_U, u, &[c1]);
                    }
                    let mut g = [0u32; 4];
                    let pts = [(lo_c[0], hi_c[1]), (hi_c[0], hi_c[1]), (hi_c[0], lo_c[1]), (lo_c[0], lo_c[1])];
                    for (slot_g, (tx, ty)) in g.iter_mut().zip(pts) {
                        let xy = self.m.value(op::COMPOSITE_CONSTRUCT, self.t.uvec2, &[tx, ty]);
                        let fetched = self.m.value(op::IMAGE_FETCH, self.t.fvec4, &[image, xy, 0x2, mip]);
                        *slot_g = self.m.value(op::COMPOSITE_EXTRACT, f32t, &[fetched, comp]);
                    }
                    self.m.value(op::COMPOSITE_CONSTRUCT, self.t.fvec4, &g)
                } else if let Some(ov) = off_vec {
                    self.m.capability(25); // ImageGatherExtended
                    let c_id = self.m.const_u32(comp);
                    self.m.value(op::IMAGE_GATHER, self.t.fvec4, &[combined, coord, c_id, 0x10, ov])
                } else {
                    let c_id = self.m.const_u32(comp);
                    self.m.value(op::IMAGE_GATHER, self.t.fvec4, &[combined, coord, c_id])
                };
                return self.write_image_texel(inst, slot, reg, 0xF, d16, texel, guard);
            }

            let min_lod_cap = if crate::gpu::validation_fixes() { 42 } else { 41 };
            let min_lod = if has_cl {
                let x = addr_packed(self, coord_base, coords)?;
                Some(to_f32(self, x))
            } else {
                None
            };
            let implicit = self.native.stage == HwStage::Ps && !lod && !lz && !grad;
            let texel = if grad {
                if is_cube {
                    let lvl = cube_grad_lod(self)?;
                    self.m.value(op::IMAGE_SAMPLE_EXPLICIT_LOD, self.t.fvec4, &[combined, coord, 0x2, lvl])
                } else {
                    let (dx, dy) = read_grad_vecs(self)?;
                    if let Some(ml) = min_lod {
                        self.m.capability(min_lod_cap); // MinLod
                        self.m.value(op::IMAGE_SAMPLE_EXPLICIT_LOD, self.t.fvec4, &[combined, coord, 0x84, dx, dy, ml])
                    } else {
                        self.m.value(op::IMAGE_SAMPLE_EXPLICIT_LOD, self.t.fvec4, &[combined, coord, 0x4, dx, dy])
                    }
                }
            } else if implicit && bias {
                let x = addr_reg(self, usize::from(has_off))?;
                let b_f = to_f32(self, x);
                if let Some(ml) = min_lod {
                    self.m.capability(min_lod_cap); // MinLod
                    self.m.value(op::IMAGE_SAMPLE_IMPLICIT_LOD, self.t.fvec4, &[combined, coord, 0x81, b_f, ml])
                } else {
                    self.m.value(op::IMAGE_SAMPLE_IMPLICIT_LOD, self.t.fvec4, &[combined, coord, 0x1, b_f])
                }
            } else if implicit {
                if let Some(ml) = min_lod {
                    self.m.capability(min_lod_cap); // MinLod
                    self.m.value(op::IMAGE_SAMPLE_IMPLICIT_LOD, self.t.fvec4, &[combined, coord, 0x80, ml])
                } else {
                    self.m.value(op::IMAGE_SAMPLE_IMPLICIT_LOD, self.t.fvec4, &[combined, coord])
                }
            } else {
                let level = if lod {
                    let x = addr_packed(self, coord_base, coords)?;
                    to_f32(self, x)
                } else if bias {
                    let x = addr_reg(self, usize::from(has_off))?;
                    to_f32(self, x)
                } else {
                    self.m.const_f32(0.0)
                };
                self.m.value(op::IMAGE_SAMPLE_EXPLICIT_LOD, self.t.fvec4, &[combined, coord, 0x2, level])
            };
            return self.write_image_texel(inst, slot, reg, dmask, d16, texel, guard);
        }
        let Operand::Vector { reg, .. } = *data else {
            return Err("image data outside VGPRs");
        };
        if let Some(rest) = name.strip_prefix("image_atomic_") {
            let o = match rest {
                "add" => op::ATOMIC_I_ADD,
                "sub" => op::ATOMIC_I_SUB,
                "and" => op::ATOMIC_AND,
                "or" => op::ATOMIC_OR,
                "xor" => op::ATOMIC_XOR,
                "smin" => op::ATOMIC_S_MIN,
                "smax" => op::ATOMIC_S_MAX,
                "umin" => op::ATOMIC_U_MIN,
                "umax" => op::ATOMIC_U_MAX,
                "swap" => op::ATOMIC_EXCHANGE,
                "cmpswap" => op::ATOMIC_COMPARE_EXCHANGE,
                _ => return Err(name),
            };
            let Fields::Image { cache, .. } = &inst.fields else { unreachable!() };
            let wide = self.repair_gaps && if o == op::ATOMIC_COMPARE_EXCHANGE { dmask == 15 } else { dmask == 3 };
            // owstamp:skip-begin owstamp:skip-v2-begin
            // `repair_gaps` is off as long as a program can be made without it, and the
            // narrow form can always be made: it drops the upper word, the depth of glass
            // (8ba01719 and all others of the alpha prepass). The files of those are in
            // `OLDWOLF_SPIRV_V4_FIRST`, so the stamp stays.
            let wide = wide || super::super::repair_gaps()
                && if o == op::ATOMIC_COMPARE_EXCHANGE { dmask == 15 } else { dmask == 3 };
            // owstamp:skip-end owstamp:skip-v2-end
            if wide {
                return self.image_atomic_wide(inst, (b, i), slot, sdim, arrayed, ms, non_uniform, reg, coords, &addr_u32, o, cache.glc);
            }
            let (var, elem, _) = self.image_var(ImageKey {
                dim: sdim,
                arrayed,
                ms: false,
                storage: true,
                u32_texel: true,
                u64_texel: false,
            });
            let img_ptr = self.m.value(op::ACCESS_CHAIN, elem, &[var, slot]);
            if non_uniform {
                self.decorate_non_uniform(slot, img_ptr, 5305); // StorageImageArrayNonUniformIndexing
            }
            let cs: Vec<Id> = (0..coords).map(|k| addr_u32(self, k)).collect::<Result<_, _>>()?;
            let coord = if coords == 1 {
                cs[0]
            } else {
                let vt = self.m.vec(u, coords as u32);
                self.m.value(op::COMPOSITE_CONSTRUCT, vt, &cs)
            };
            let texel_ptr_ty = self.m.ty(Type::Pointer(IMAGE_SC, u));
            let zero = self.m.const_u32(0);
            let tptr = self.m.value(op::IMAGE_TEXEL_POINTER, texel_ptr_ty, &[img_ptr, coord, zero]);
            let v0 = self.u32_of(inst.read(Reg::V(reg)).ok_or("atomic data")?)?;
            let cmp = if o == op::ATOMIC_COMPARE_EXCHANGE {
                Some(self.u32_of(inst.read(Reg::V(reg + 1)).ok_or("atomic compare data")?)?)
            } else {
                None
            };
            let guard = self.guard(b, i)?;
            let old_val = (cache.glc && guard.is_some()).then(|| {
                inst.read(Reg::V(reg))
                    .map(|v| self.old_u32_or_zero(v))
                    .unwrap_or(zero)
            });
            let header = self.m.cur_label;
            let merge = guard.map(|g| self.begin_if(g));
            let (scope, sem) = (self.m.const_u32(1), self.m.const_u32(0));
            let r = match cmp {
                Some(c) => self.m.value(o, u, &[tptr, scope, sem, sem, v0, c]),
                None => self.m.value(o, u, &[tptr, scope, sem, v0]),
            };
            let then_lbl = self.m.cur_label;
            if let Some(mg) = merge {
                self.end_if(mg);
            }
            if cache.glc {
                let res = match old_val {
                    Some(old) => self.m.value(op::PHI, u, &[r, then_lbl, old, header]),
                    None => r,
                };
                self.write(inst, Reg::V(reg), res, None)?;
            }
            return Ok(());
        }
        let store = name == "image_store";
        let storage = store || uav;
        let (var, elem, ity) = self.image_var(ImageKey { dim: sdim, arrayed, ms, storage, u32_texel: false, u64_texel: false });
        let ptr = self.m.value(op::ACCESS_CHAIN, elem, &[var, slot]);
        let image = self.m.value(op::LOAD, ity, &[ptr]);
        if non_uniform {
            self.decorate_non_uniform(slot, ptr, if storage { 5305 } else { 5304 });
            self.m.decorate_non_uniform_id(image);
        }
        if name == "image_get_resinfo" {
            self.m.capability(50); // ImageQuery
            let size_ty = if coords == 1 { u } else { self.m.vec(u, coords as u32) };
            let sz = if storage || ms {
                self.m.value(op::IMAGE_QUERY_SIZE, size_ty, &[image])
            } else {
                let lod = addr_u32(self, 0)?;
                self.m.value(op::IMAGE_QUERY_SIZE_LOD, size_ty, &[image, lod])
            };
            let zero = self.m.const_u32(0);
            let mut ch = [zero; 4];
            if coords == 1 {
                ch[0] = sz;
            } else {
                for k in 0..coords {
                    ch[k] = self.m.value(op::COMPOSITE_EXTRACT, u, &[sz, k as u32]);
                }
            }
            if dmask & 8 != 0 {
                ch[3] = if storage || ms {
                    self.m.const_u32(1)
                } else {
                    self.m.value(op::IMAGE_QUERY_LEVELS, u, &[image])
                };
            }
            let guard = self.guard(b, i)?;
            let mut n = 0u8;
            for k in 0..4 {
                if dmask >> k & 1 != 0 {
                    self.write(inst, Reg::V(reg + n), ch[k], guard)?;
                    n += 1;
                }
            }
            return Ok(());
        }
        let cs: Vec<Id> = (0..coords).map(|k| addr_u32(self, k)).collect::<Result<_, _>>()?;
        let coord = if coords == 1 {
            cs[0]
        } else {
            let vt = self.m.vec(u, coords as u32);
            self.m.value(op::COMPOSITE_CONSTRUCT, vt, &cs)
        };
        match name {
            "image_store" => {
                let mut ch = Vec::with_capacity(4);
                if d16 {
                    let d16_kind = super::d16_int_fix().then(|| self.record(slot, 5));
                    let zf = self.m.const_f32(0.0);
                    let mut unpacked = Vec::with_capacity(4);
                    let active = dmask.count_ones() as usize;
                    for p in 0..active.div_ceil(2) {
                        let v = inst.read(Reg::V(reg + p as u8)).ok_or("image store data")?;
                        let raw = self.u32_of(v)?;
                        let (c0, c1) = self.unpack_d16_pair(raw, d16_kind);
                        unpacked.push(c0);
                        unpacked.push(c1);
                    }
                    let mut n = 0usize;
                    for k in 0..4 {
                        if dmask >> k & 1 != 0 {
                            ch.push(unpacked[n]);
                            n += 1;
                        } else {
                            ch.push(zf);
                        }
                    }
                } else {
                    let mut n = 0u8;
                    for k in 0..4 {
                        if dmask >> k & 1 != 0 {
                            let v = inst.read(Reg::V(reg + n)).ok_or("image store data")?;
                            ch.push(self.f32_of(v)?);
                            n += 1;
                        } else {
                            ch.push(self.m.const_f32(0.0));
                        }
                    }
                }
                let texel = self.m.value(op::COMPOSITE_CONSTRUCT, self.t.fvec4, &ch);
                let guard = self.guard(b, i)?;
                let merge = guard.map(|g| self.begin_if(g));
                self.m.emit(op::IMAGE_WRITE, &[image, coord, texel]);
                if let Some(mg) = merge {
                    self.end_if(mg);
                }
                Ok(())
            }
            "image_load" | "image_load_mip" => {
                let texel = if ms {
                    let sample = addr_u32(self, coords)?;
                    if storage {
                        self.m.value(op::IMAGE_READ, self.t.fvec4, &[image, coord, 0x40, sample])
                    } else {
                        self.m.value(op::IMAGE_FETCH, self.t.fvec4, &[image, coord, 0x40, sample])
                    }
                } else if storage {
                    if name == "image_load_mip" {
                        return Err("a mip load from a storage image");
                    }
                    self.m.value(op::IMAGE_READ, self.t.fvec4, &[image, coord])
                } else {
                    let lod = if name == "image_load_mip" {
                        addr_u32(self, coords)?
                    } else {
                        self.m.const_u32(0)
                    };
                    self.m.value(op::IMAGE_FETCH, self.t.fvec4, &[image, coord, 0x2, lod])
                };
                let guard = self.guard(b, i)?;
                self.write_image_texel(inst, slot, reg, dmask, d16, texel, guard)
            }
            _ => Err(name),
        }
    }
}
