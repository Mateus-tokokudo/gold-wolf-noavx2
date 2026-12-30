//! LDS (Workgroup storage) and wave-level DS shuffles.
//!
//! `ds_swizzle_b32` and `ds_bpermute_b32` touch no LDS and lower to native
//! subgroup shuffles. All other `ds_*` instructions use one Workgroup array
//! sized from `ComputeIo::lds_bytes()`.

use super::*;

const WORKGROUP: u32 = 4;
const SCOPE_WORKGROUP: u32 = 2;
const SCOPE_SUBGROUP: u32 = 3;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;

impl L<'_> {
    pub(super) fn subgroup_lane(&mut self) -> Id {
        self.m.capability(CAP_GROUP_NON_UNIFORM);
        let var = self.builtin(BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID, self.t.u32);
        self.m.value(op::LOAD, self.t.u32, &[var])
    }

    fn lds_var(&mut self) -> Result<(Id, Id), Why> {
        if let Some(v) = self.lds {
            return Ok(v);
        }
        let bytes = match &self.native.io {
            StageIo::Cs(cs) => cs.lds_bytes(),
            StageIo::Ms(ms) if self.mesh_compute.is_some() => ms.lds_bytes,
            _ => return Err("LDS outside compute"),
        };
        if bytes == 0 {
            return Err("LDS the program does not allocate");
        }
        let dwords = bytes / 4;
        let len = self.m.const_u32(dwords);
        let arr = self.m.declare(op::TYPE_ARRAY, &[self.t.u32, len]);
        let ptr = self.m.ty(Type::Pointer(WORKGROUP, arr));
        let var = self.m.variable(ptr, WORKGROUP);
        self.interface.push(var);
        let elem = self.m.ty(Type::Pointer(WORKGROUP, self.t.u32));
        self.lds = Some((var, elem));
        Ok((var, elem))
    }

    fn lds_ptr(&mut self, base: Id, byte_off: u32) -> Result<Id, Why> {
        let (var, elem) = self.lds_var()?;
        let u = self.t.u32;
        let at = if byte_off == 0 {
            base
        } else {
            let o = self.m.const_u32(byte_off);
            self.bin(op::I_ADD, u, base, o)
        };
        let k2 = self.m.const_u32(2);
        let idx = self.bin(op::SHIFT_RIGHT_LOGICAL, u, at, k2);
        Ok(self.m.value(op::ACCESS_CHAIN, elem, &[var, idx]))
    }

    pub(super) fn ds(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Ds { dst, addr, data, offset0, offset1, gds } = &inst.fields else {
            unreachable!()
        };
        if *gds {
            return Err("GDS");
        }
        let name = inst.name();
        if name == "ds_nop" {
            return Ok(());
        }
        let guard = self.guard(b, i)?;
        let u = self.t.u32;
        let offset = u32::from(*offset0) | (u32::from(*offset1) << 8);
        let dst_reg = match dst {
            Some(Operand::Vector { reg, .. }) => Some(*reg),
            _ => None,
        };
        let read_vgprs = |l: &mut Self, op: &Operand, n: u8| -> Result<Vec<Id>, Why> {
            let Operand::Vector { reg, .. } = *op else {
                return Err("LDS operand outside VGPRs");
            };
            (0..n)
                .map(|k| {
                    let v = inst.read(Reg::V(reg + k)).ok_or("an unread LDS operand")?;
                    l.u32_of(v)
                })
                .collect()
        };

        // Subgroup shuffles: no LDS touched.
        if name == "ds_swizzle_b32" {
            self.m.capability(CAP_GROUP_NON_UNIFORM);
            // owstamp:skip-begin owstamp:skip-v2-begin
            if super::super::fast_part("dpp") {
                const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;
                let x = read_vgprs(self, addr.as_ref().ok_or("a swizzle source")?, 1)?[0];
                let scope = self.m.const_u32(SCOPE_SUBGROUP);
                let fast = if offset & 0x8000 != 0 {
                    match offset & 0xFF {
                        0xE4 => Some(x), // [0,1,2,3] identity
                        0x00 | 0x55 | 0xAA | 0xFF => {
                            self.m.capability(CAP_GROUP_NON_UNIFORM_QUAD);
                            let lane_idx = self.m.const_u32(offset & 3);
                            Some(self.m.value(op::GROUP_NON_UNIFORM_QUAD_BROADCAST, u, &[scope, x, lane_idx]))
                        }
                        0xB1 => {
                            self.m.capability(CAP_GROUP_NON_UNIFORM_QUAD);
                            let dir = self.m.const_u32(0); // Horizontal
                            Some(self.m.value(op::GROUP_NON_UNIFORM_QUAD_SWAP, u, &[scope, x, dir]))
                        }
                        0x4E => {
                            self.m.capability(CAP_GROUP_NON_UNIFORM_QUAD);
                            let dir = self.m.const_u32(1); // Vertical
                            Some(self.m.value(op::GROUP_NON_UNIFORM_QUAD_SWAP, u, &[scope, x, dir]))
                        }
                        0x1B => {
                            self.m.capability(CAP_GROUP_NON_UNIFORM_QUAD);
                            let dir = self.m.const_u32(2); // Diagonal
                            Some(self.m.value(op::GROUP_NON_UNIFORM_QUAD_SWAP, u, &[scope, x, dir]))
                        }
                        _ => None,
                    }
                } else {
                    let and = offset & 0x1F;
                    let or = (offset >> 5) & 0x1F;
                    let xor = (offset >> 10) & 0x1F;
                    if and == 0x1F && or == 0 {
                        if xor == 0 {
                            Some(x)
                        } else {
                            self.m.capability(CAP_GROUP_NON_UNIFORM_SHUFFLE);
                            let mask = self.m.const_u32(xor);
                            Some(self.m.value(op::GROUP_NON_UNIFORM_SHUFFLE_XOR, u, &[scope, x, mask]))
                        }
                    } else {
                        None
                    }
                };
                if let Some(r) = fast {
                    let reg = dst_reg.ok_or("a swizzle result")?;
                    return self.write(inst, Reg::V(reg), r, guard);
                }
            }
            // owstamp:skip-end owstamp:skip-v2-end
            self.m.capability(CAP_GROUP_NON_UNIFORM_SHUFFLE);
            let x = read_vgprs(self, addr.as_ref().ok_or("a swizzle source")?, 1)?[0];
            let lane = self.subgroup_lane();
            let src = if offset & 0x8000 != 0 {
                let (k3, k1, kn3) = (self.m.const_u32(3), self.m.const_u32(1), self.m.const_u32(!3));
                let sel = self.bin(op::BITWISE_AND, u, lane, k3);
                let sh = self.bin(op::SHIFT_LEFT_LOGICAL, u, sel, k1);
                let pat = self.m.const_u32(offset & 0xFF);
                let pick = self.bin(op::SHIFT_RIGHT_LOGICAL, u, pat, sh);
                let pick = self.bin(op::BITWISE_AND, u, pick, k3);
                let base = self.bin(op::BITWISE_AND, u, lane, kn3);
                self.bin(op::BITWISE_OR, u, base, pick)
            } else {
                let and = self.m.const_u32((offset & 0x1F) | !0x1F);
                let or = self.m.const_u32((offset >> 5) & 0x1F);
                let xor = self.m.const_u32((offset >> 10) & 0x1F);
                let t = self.bin(op::BITWISE_AND, u, lane, and);
                let t = self.bin(op::BITWISE_OR, u, t, or);
                self.bin(op::BITWISE_XOR, u, t, xor)
            };
            let scope = self.m.const_u32(SCOPE_SUBGROUP);
            let r = self.m.value(op::GROUP_NON_UNIFORM_SHUFFLE, u, &[scope, x, src]);
            let reg = dst_reg.ok_or("a swizzle result")?;
            return self.write(inst, Reg::V(reg), r, guard);
        }
        if name == "ds_bpermute_b32" {
            self.m.capability(CAP_GROUP_NON_UNIFORM);
            self.m.capability(CAP_GROUP_NON_UNIFORM_SHUFFLE);
            let at = read_vgprs(self, addr.as_ref().ok_or("a permute address")?, 1)?[0];
            let mut x = read_vgprs(self, data.first().ok_or("a permute source")?, 1)?[0];
            let at = if offset == 0 {
                at
            } else {
                let o = self.m.const_u32(offset);
                self.bin(op::I_ADD, u, at, o)
            };
            let k2 = self.m.const_u32(2);
            let shifted = self.bin(op::SHIFT_RIGHT_LOGICAL, u, at, k2);
            let src = if self.native.wave64 {
                let k63 = self.m.const_u32(63);
                self.bin(op::BITWISE_AND, u, shifted, k63)
            // owstamp:skip-begin owstamp:skip-v2-begin
            } else if self.single_wave32_cs() {
                let k31 = self.m.const_u32(31);
                self.bin(op::BITWISE_AND, u, shifted, k31)
            // owstamp:skip-end owstamp:skip-v2-end
            } else {
                let (k31, k32) = (self.m.const_u32(31), self.m.const_u32(32));
                let me = self.subgroup_lane();
                let half = self.bin(op::BITWISE_AND, u, me, k32);
                let in_half = self.bin(op::BITWISE_AND, u, shifted, k31);
                self.bin(op::BITWISE_OR, u, half, in_half)
            };
            if let Some(g) = guard {
                let zero = self.m.const_u32(0);
                x = self.m.value(op::SELECT, u, &[g, x, zero]);
            }
            let scope = self.m.const_u32(SCOPE_SUBGROUP);
            let r = self.m.value(op::GROUP_NON_UNIFORM_SHUFFLE, u, &[scope, x, src]);
            let reg = dst_reg.ok_or("a permute result")?;
            return self.write(inst, Reg::V(reg), r, guard);
        }

        let a = read_vgprs(self, addr.as_ref().ok_or("an LDS address")?, 1)?[0];

        // Sub-dword (byte / 16-bit) reads and writes, including _d16 / _d16_hi.
        let base_name = name.trim_end_matches("_hi").trim_end_matches("_d16");
        let sub_bits = match base_name {
            "ds_read_u8" | "ds_read_i8" | "ds_write_b8" => Some(8u32),
            "ds_read_u16" | "ds_read_i16" | "ds_write_b16" => Some(16),
            _ => None,
        }
        .filter(|_| {
            base_name == name
                || (name.ends_with("_d16") && base_name.starts_with("ds_read"))
                || name.ends_with("_d16_hi")
        });
        if let Some(bits) = sub_bits {
            let p = self.lds_ptr(a, offset)?;
            let at = if offset == 0 {
                a
            } else {
                let o = self.m.const_u32(offset);
                self.bin(op::I_ADD, u, a, o)
            };
            let k3 = self.m.const_u32(3);
            let byte = self.bin(op::BITWISE_AND, u, at, k3);
            let sh = self.bin(op::SHIFT_LEFT_LOGICAL, u, byte, k3);
            let kb = self.m.const_u32(bits);
            if name.starts_with("ds_read") {
                let reg = dst_reg.ok_or("an LDS read result")?;
                let w = self.m.value(op::LOAD, u, &[p]);
                let o = if base_name.contains("_i") {
                    op::BIT_FIELD_S_EXTRACT
                } else {
                    op::BIT_FIELD_U_EXTRACT
                };
                let mut x = self.m.value(o, u, &[w, sh, kb]);
                if base_name != name {
                    let old = inst
                        .read(Reg::V(reg))
                        .and_then(|v| self.u32_of(v).ok())
                        .unwrap_or_else(|| self.m.const_u32(0));
                    let (k0, k16) = (self.m.const_u32(0), self.m.const_u32(16));
                    let off = if name.ends_with("_hi") { k16 } else { k0 };
                    x = self.m.value(op::BIT_FIELD_INSERT, u, &[old, x, off, k16]);
                }
                return self.write(inst, Reg::V(reg), x, guard);
            } else {
                let mut x = read_vgprs(self, data.first().ok_or("an LDS write")?, 1)?[0];
                if name != base_name {
                    let k16 = self.m.const_u32(16);
                    x = self.bin(op::SHIFT_RIGHT_LOGICAL, u, x, k16);
                }
                let mask = self.m.const_u32((1u32 << bits) - 1);
                let v = self.bin(op::BITWISE_AND, u, x, mask);
                let v = self.bin(op::SHIFT_LEFT_LOGICAL, u, v, sh);
                let m = self.bin(op::SHIFT_LEFT_LOGICAL, u, mask, sh);
                let keep = self.m.value(op::NOT, u, &[m]);
                let merge = guard.map(|g| self.begin_if(g));
                let (scope, sem) = (self.m.const_u32(SCOPE_WORKGROUP), self.m.const_u32(0));
                self.m.value(op::ATOMIC_AND, u, &[p, scope, sem, keep]);
                self.m.value(op::ATOMIC_OR, u, &[p, scope, sem, v]);
                if let Some(mg) = merge {
                    self.end_if(mg);
                }
                return Ok(());
            }
        }

        let width = |n: &str| match n.rsplit('_').next() {
            Some("b64") => 2u32,
            Some("b96") => 3,
            Some("b128") => 4,
            _ => 1,
        };
        let pair = |n: &str| -> [(u32, u32); 2] {
            let w = width(n);
            let scale = 4 * w * if n.contains("st64") { 64 } else { 1 };
            [(u32::from(*offset0) * scale, w), (u32::from(*offset1) * scale, w)]
        };

        if let Some(rest) = name.strip_prefix("ds_read") {
            let elements: Vec<(u32, u32)> = if rest.starts_with('2') {
                pair(name).to_vec()
            } else if matches!(rest, "_b32" | "_b64" | "_b96" | "_b128") {
                vec![(offset, width(name))]
            } else {
                return Err(name);
            };
            let reg = dst_reg.ok_or("an LDS read result")?;
            let mut n = 0u8;
            for (off, w) in elements {
                for k in 0..w {
                    let p = self.lds_ptr(a, off + 4 * k)?;
                    let x = self.m.value(op::LOAD, u, &[p]);
                    self.write(inst, Reg::V(reg + n), x, guard)?;
                    n += 1;
                }
            }
            return Ok(());
        }

        if let Some(rest) = name.strip_prefix("ds_write") {
            let elements: Vec<(u32, u32)> = if rest.starts_with('2') {
                pair(name).to_vec()
            } else if matches!(rest, "_b32" | "_b64" | "_b96" | "_b128") {
                vec![(offset, width(name))]
            } else {
                return Err(name);
            };
            let mut stores = Vec::new();
            for (e, (off, w)) in elements.into_iter().enumerate() {
                let vals = read_vgprs(self, data.get(e).ok_or("an LDS write")?, w as u8)?;
                for (k, x) in vals.into_iter().enumerate() {
                    stores.push((off + 4 * k as u32, x));
                }
            }
            let merge = guard.map(|g| self.begin_if(g));
            for (off, x) in stores {
                let p = self.lds_ptr(a, off)?;
                self.m.emit(op::STORE, &[p, x]);
            }
            if let Some(mg) = merge {
                self.end_if(mg);
            }
            return Ok(());
        }

        // LDS atomics (with optional `_rtn`).
        let base_op = name.strip_prefix("ds_").map(|n| n.replace("_rtn", "")).ok_or(name)?;
        let atomic_op = match base_op.as_str() {
            "add_u32" => Some(op::ATOMIC_I_ADD),
            "sub_u32" => Some(op::ATOMIC_I_SUB),
            "and_b32" => Some(op::ATOMIC_AND),
            "or_b32" => Some(op::ATOMIC_OR),
            "xor_b32" => Some(op::ATOMIC_XOR),
            "min_i32" => Some(op::ATOMIC_S_MIN),
            "max_i32" => Some(op::ATOMIC_S_MAX),
            "min_u32" => Some(op::ATOMIC_U_MIN),
            "max_u32" => Some(op::ATOMIC_U_MAX),
            "wrxchg_b32" => Some(op::ATOMIC_EXCHANGE),
            "cmpst_b32" => Some(op::ATOMIC_COMPARE_EXCHANGE),
            _ => None,
        };
        let Some(o) = atomic_op else {
            return Err(name);
        };
        let v0 = read_vgprs(self, data.first().ok_or("an LDS atomic")?, 1)?[0];
        let v1 = if o == op::ATOMIC_COMPARE_EXCHANGE {
            Some(read_vgprs(self, data.get(1).ok_or("an LDS compare")?, 1)?[0])
        } else {
            None
        };
        let old_reg = dst_reg.and_then(|r| inst.read(Reg::V(r)).map(|v| self.u32_of(v))).transpose()?;
        let p = self.lds_ptr(a, offset)?;
        let (scope, sem) = (self.m.const_u32(SCOPE_WORKGROUP), self.m.const_u32(0));
        let header = self.m.cur_label;
        let merge = guard.map(|g| self.begin_if(g));
        let r = match v1 {
            // ds_cmpst_b32: compare with data0, store data1.
            Some(val) => self.m.value(o, u, &[p, scope, sem, sem, val, v0]),
            None => self.m.value(o, u, &[p, scope, sem, v0]),
        };
        let then = self.m.cur_label;
        if let Some(mg) = merge {
            self.end_if(mg);
        }
        if let Some(reg) = dst_reg {
            let res = if merge.is_some() {
                let old = old_reg.unwrap_or_else(|| self.m.const_u32(0));
                self.m.value(op::PHI, u, &[r, then, old, header])
            } else {
                r
            };
            self.write(inst, Reg::V(reg), res, None)?;
        }
        Ok(())
    }
}
