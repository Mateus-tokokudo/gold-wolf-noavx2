//! Vertex and pixel I/O: what `io::raise` names, as Vulkan interface
//! variables.
//!
//! Attributes, parameters and pixel inputs take the location of their
//! signature row; the host links rows of two stages by semantic and moves
//! locations ([`super::Compiled::io_vars`]). Colors take their render
//! target. Every interface value is a float vec4 (integer targets and
//! attributes are the host's to refuse).

use victory_shader::io::{Attribute, Barycentric, Export, Interp, Target};
use victory_shader::native::Usage;

use super::*;

#[derive(Clone, Copy, Debug)]
pub(super) struct SigOut {
    pub row: u8,
    pub col: u8,
    pub cols: u8,
    pub half: bool,
    pub sys: bool,
}

/// Parse non-stream-0-free `OSG1` elements needed for unnamed-row resolution
/// and packed 16-bit output unpacking.
pub(super) fn parse_osg1(part: &[u8]) -> Vec<SigOut> {
    let u32_at = |i: usize| -> Option<u32> {
        Some(u32::from_le_bytes(part.get(i..i + 4)?.try_into().ok()?))
    };
    let Some(count) = u32_at(0) else { return Vec::new() };
    let Some(base) = u32_at(4) else { return Vec::new() };
    let mut out = Vec::with_capacity(count as usize);
    for i in 0..count as usize {
        let at = base as usize + 32 * i;
        let (Some(stream), Some(sys), Some(comp), Some(reg), Some(&mask)) = (
            u32_at(at),
            u32_at(at + 12),
            u32_at(at + 16),
            u32_at(at + 20),
            part.get(at + 24),
        ) else {
            break;
        };
        if stream != 0 || reg > u32::from(u8::MAX) {
            continue;
        }
        let col = mask.trailing_zeros() as u8;
        let cols = (mask >> col).trailing_ones() as u8;
        out.push(SigOut {
            row: reg as u8,
            col,
            cols,
            half: matches!(comp, 4 | 5 | 6),
            sys: sys != 0,
        });
    }
    out
}

/// Resolve the unique arbitrary output row not named by any `StageIo::Ms`
/// entry (the 2020 compiler leaves the first entry zeroed as `Usage::Other(0)`).
pub(super) fn unnamed_mesh_row(io: &StageIo, osg1: &[SigOut]) -> Option<u8> {
    let StageIo::Ms(ms) = io else {
        return None;
    };
    let named = |r: u8| {
        ms.outputs
            .iter()
            .any(|o| o.param & 0x80 == 0 && o.usage != Usage::Other(0) && o.row == r)
    };
    let mut free: Vec<u8> = osg1
        .iter()
        .filter(|e| !e.sys && !named(e.row))
        .map(|e| e.row)
        .collect();
    free.sort_unstable();
    free.dedup();
    match free[..] {
        [r] => Some(r),
        _ => None,
    }
}

/// Vertex/mesh 16-bit outputs or pixel 16-bit inputs: maps first row -> `(pack2, partner_row)`.
pub(super) fn half_outputs(io: &StageIo, osg1: &[SigOut]) -> HashMap<u8, (bool, Option<u8>)> {
    if let StageIo::Ps { inputs, .. } = io {
        let mut free: Vec<u8> = osg1
            .iter()
            .filter(|e| e.half && !e.sys)
            .map(|e| e.row)
            .filter(|&r| !inputs.iter().any(|i| i.row == r))
            .collect();
        free.sort_unstable();
        free.dedup();
        let mut halves: Vec<_> = inputs.iter().filter(|i| i.fp16).collect();
        halves.sort_by_key(|i| i.row);
        return halves
            .into_iter()
            .map(|i| {
                let b = if !i.pack2 {
                    None
                } else if i.row2 != i.row {
                    Some(i.row2)
                } else {
                    free.iter().position(|&r| r > i.row).map(|idx| free.remove(idx))
                };
                (i.row, (i.pack2, b))
            })
            .collect();
    }
    let entries = match io {
        StageIo::Vs { outputs, .. } => outputs,
        StageIo::Ms(ms) => &ms.outputs,
        _ => return HashMap::new(),
    };
    let per_vertex = || entries.iter().filter(|o| o.param & 0x80 == 0);
    let mut free: Vec<u8> = osg1
        .iter()
        .filter(|e| e.half && !e.sys)
        .map(|e| e.row)
        .filter(|&r| !per_vertex().any(|o| o.row == r))
        .collect();
    free.sort_unstable();
    free.dedup();
    let mut halves: Vec<_> = per_vertex().filter(|o| o.fp16).collect();
    halves.sort_by_key(|o| o.row);
    halves
        .into_iter()
        .map(|o| {
            let b = o
                .pack2
                .then(|| free.iter().position(|&r| r > o.row))
                .flatten();
            (o.row, (o.pack2, b.map(|i| free.remove(i))))
        })
        .collect()
}

fn packed_half(osg1: &[SigOut], packs: &[(u8, Option<u8>)], a: u8, h: u8) -> Option<(u8, u8)> {
    let of_row = |r: u8| {
        let mut of: Vec<&SigOut> = osg1.iter().filter(|e| !e.sys && e.row == r).collect();
        of.sort_by_key(|e| e.col);
        of
    };
    let mut sorted = packs.to_vec();
    sorted.sort_unstable();
    sorted.dedup_by_key(|p| p.0);
    let mut layout: Vec<(u8, u8, Vec<(u8, u8, u8, u8)>)> = Vec::new();
    let mut behind = Vec::new();
    for &(first, second) in &sorted {
        let mut placed = Vec::new();
        let mut at = 0u8;
        if !of_row(first).is_empty() {
            for r in [Some(first), second].into_iter().flatten() {
                let of = of_row(r);
                let Some((lead, more)) = of.split_first() else {
                    continue;
                };
                placed.push((at, r, lead.col, lead.cols));
                at += lead.cols.div_ceil(2);
                behind.extend(more.iter().map(|e| (r, e.col, e.cols)));
            }
        }
        layout.push((first, at, placed));
    }
    behind.sort_unstable();
    for (r, col, cols) in behind {
        let need = cols.div_ceil(2);
        if let Some(p) = layout.iter_mut().find(|p| p.1 + need <= 4) {
            p.2.push((p.1, r, col, cols));
            p.1 += need;
        }
    }
    let (_, _, of) = layout.iter().find(|p| p.0 == a)?;
    of.iter().find_map(|&(dword, row, col, cols)| {
        let k = h.checked_sub(2 * dword)?;
        (k < cols).then_some((row, col + k))
    })
}

const OUTPUT: u32 = 3;
const LOCATION: u32 = 30;
const NO_PERSPECTIVE: u32 = 13;
const FLAT: u32 = 14;
const CENTROID: u32 = 16;
const SAMPLE: u32 = 17;
// Built-ins.
const POSITION: u32 = 0;
const FRAG_COORD: u32 = 15;
const FRONT_FACING: u32 = 17;
const FRAG_DEPTH: u32 = 22;
const VERTEX_INDEX: u32 = 42;
const INSTANCE_INDEX: u32 = 43;

/// Interface state of a vertex or pixel program.
#[derive(Default)]
pub(super) struct StageVars {
    /// Input rows: (variable, decorations).
    inputs: HashMap<u8, (Id, Vec<u32>)>,
    /// Output rows (params, colors) by (kind, row): kind 0 param, 1 color.
    outputs: HashMap<(u8, u8), Id>,
    pub(super) position: Option<Id>,
    depth: Option<Id>,
    /// (variable, input?, row) of each located variable.
    pub(super) located: Vec<(Id, bool, u32)>,
    pub(super) colors: u8,
    pub(super) attributes: Vec<u8>,
}

impl L<'_> {
    /// An input register's value for a vertex or pixel program.
    pub(super) fn stage_input(&mut self, input: Input) -> Val {
        let r = match input {
            Input::VertexId => Ok(self.builtin_u32(VERTEX_INDEX)),
            Input::InstanceId => Ok(self.builtin_u32(INSTANCE_INDEX)),
            Input::Attribute { row, channel } => self.located_input(row, channel, None, false),
            Input::Position(c) => {
                let var = self.builtin(FRAG_COORD, self.t.fvec4);
                let all = self.m.value(op::LOAD, self.t.fvec4, &[var]);
                let mut f = self.m.value(op::COMPOSITE_EXTRACT, self.t.f32, &[all, u32::from(c)]);
                if c == 3 {
                    // The hardware gives w; Vulkan's FragCoord.w is 1 / w.
                    let one = self.m.const_f32(1.0);
                    f = self.bin(op::F_DIV, self.t.f32, one, f);
                }
                Ok(self.as_u32(f))
            }
            Input::FrontFace => {
                let var = self.builtin(FRONT_FACING, self.t.bool);
                let b = self.m.value(op::LOAD, self.t.bool, &[var]);
                // Front reads as nonzero and as a positive float.
                let (one, zero) = (self.m.const_u32(0x3f80_0000), self.m.const_u32(0));
                Ok(self.m.value(op::SELECT, self.t.u32, &[b, one, zero]))
            }
            Input::MeshGroup if self.mesh_compute.is_some() => Ok(self.mesh_group_input()),
            Input::MeshGroup => Ok(self.vertex_index_bits(!127)),
            Input::MergedWaveInfo if self.mesh_compute.is_some() => Ok(self.mesh_wave_input()),
            Input::MergedWaveInfo => {
                let wave = self.vertex_index_bits(64);
                let shift = self.m.const_u32(18);
                Ok(self.bin(op::SHIFT_LEFT_LOGICAL, self.t.u32, wave, shift))
            }
            // Hardware without VK_KHR_fragment_shader_barycentric (Polaris/RX 580):
            // barycentric VGPRs are only needed by `v_interp_*`, which reads
            // interpolated inputs directly; fallback reads return 0.
            Input::Barycentric { .. } => Ok(self.m.const_u32(0)),
            _ => Err("a system value"),
        };
        match r {
            Ok(x) => Val::U32(x),
            Err(why) => Val::Missing(why),
        }
    }
    // owstamp:skip-begin owstamp:skip-v2-begin

    /// The tile of 8x8 pixels this pixel is in.
    pub(super) fn pixel_tile(&mut self) -> [Id; 2] {
        let u = self.t.u32;
        let var = self.builtin(FRAG_COORD, self.t.fvec4);
        let all = self.m.value(op::LOAD, self.t.fvec4, &[var]);
        let k3 = self.m.const_u32(3);
        [0, 1].map(|c| {
            let at = self.m.value(op::COMPOSITE_EXTRACT, self.t.f32, &[all, c]);
            let at = self.m.value(op::CONVERT_F_TO_U, u, &[at]);
            self.bin(op::SHIFT_RIGHT_LOGICAL, u, at, k3)
        })
    }
    // owstamp:skip-end owstamp:skip-v2-end

    fn builtin_u32(&mut self, which: u32) -> Id {
        let var = self.builtin(which, self.t.u32);
        self.m.value(op::LOAD, self.t.u32, &[var])
    }

    pub(super) fn vertex_index_bits(&mut self, mask: u32) -> Id {
        let id = self.builtin_u32(VERTEX_INDEX);
        let mask = self.m.const_u32(mask);
        self.bin(op::BITWISE_AND, self.t.u32, id, mask)
    }

    /// Channel `channel` of input row `row` (a vertex attribute, or a pixel
    /// input interpolated as `how`; `None` with `flat` reads the provoking
    /// vertex), as dword bits.
    fn located_input(&mut self, row: u8, channel: u8, how: Option<Barycentric>, flat: bool) -> Result<Id, Why> {
        let deco: Vec<u32> = match (how, flat) {
            (_, true) => vec![FLAT],
            (None, false) | (Some(Barycentric::PerspectiveCenter), _) => vec![],
            (Some(Barycentric::PerspectiveCentroid), _) => vec![CENTROID],
            (Some(Barycentric::PerspectiveSample), _) => vec![SAMPLE],
            (Some(Barycentric::LinearCenter), _) => vec![NO_PERSPECTIVE],
            (Some(Barycentric::LinearCentroid), _) => vec![NO_PERSPECTIVE, CENTROID],
            (Some(Barycentric::LinearSample), _) => vec![NO_PERSPECTIVE, SAMPLE],
            (Some(Barycentric::PerspectivePullModel), _) => return Err("pull-model interpolation"),
        };
        let var = match self.stage.inputs.get(&row) {
            Some((var, d)) if *d == deco => *var,
            Some(_) => return Err("an input row read with two interpolation modes"),
            None => {
                let ptr = self.m.ty(Type::Pointer(INPUT, self.t.fvec4));
                let var = self.m.variable(ptr, INPUT);
                self.m.decorate(var, &[LOCATION, u32::from(row)]);
                for &d in &deco {
                    if d == SAMPLE {
                        self.m.capability(35); // SampleRateShading
                    }
                    self.m.decorate(var, &[d]);
                }
                self.interface.push(var);
                self.stage.located.push((var, true, u32::from(row)));
                if self.native.stage == HwStage::Vs {
                    self.stage.attributes.push(row);
                    // The host may make this an integer input
                    // (`integer_inputs`): the types it needs.
                    let _ = self.m.ty(Type::Pointer(INPUT, self.t.uvec4));
                }
                self.stage.inputs.insert(row, (var, deco));
                var
            }
        };
        let all = self.m.value(op::LOAD, self.t.fvec4, &[var]);
        let f = self.m.value(op::COMPOSITE_EXTRACT, self.t.f32, &[all, u32::from(channel & 3)]);
        Ok(self.as_u32(f))
    }

    fn pixel_input(&mut self, a: Attribute, how: Option<Barycentric>) -> Result<Id, Why> {
        if a.high {
            return Err("a packed f16 input");
        }
        self.located_input(a.row, a.channel, how, how.is_none())
    }

    fn pixel_half_f32(&mut self, a: Attribute, how: Option<Barycentric>, pack2: bool, h: u8) -> Result<Option<Id>, Why> {
        let src = if pack2 {
            let packs: Vec<(u8, Option<u8>)> = self
                .half_outputs
                .iter()
                .filter(|(_, h)| h.0)
                .map(|(&r, h)| (r, h.1))
                .collect();
            packed_half(&self.osg1, &packs, a.row, h)
        } else {
            h.is_multiple_of(2).then_some((a.row, h / 2))
        };
        match src {
            Some((in_row, in_col)) => {
                let bits = self.located_input(in_row, in_col, how, how.is_none())?;
                Ok(Some(self.as_float(bits)))
            }
            None => Ok(None),
        }
    }

    /// `v_interp_*` (32-bit VINTRP and 16-bit VOP3 forms): the second half
    /// (or `v_interp_mov` of P0) is the interpolated input; first halves only
    /// feed it.
    pub(super) fn interp(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let (dst, valu_mods) = match &inst.fields {
            Fields::Vintrp { dst, .. } => (*dst, None),
            Fields::Valu(v) => {
                if v.abs != 0 || v.neg != 0 {
                    return Err("interpolation operand modifiers");
                }
                (
                    v.dst.ok_or("an interpolation without a VGPR result")?,
                    Some((v.omod, v.clamp)),
                )
            }
            _ => unreachable!(),
        };
        let Operand::Vector { reg, .. } = dst else {
            return Err("an interpolation without a VGPR result");
        };
        let name = inst.name();
        let f16 = name.ends_with("_f16");
        let site = (b, i);
        let what = self.io.interps.iter().find(|(s, _)| *s == site).map(|(_, x)| x.clone());
        let fallback_mode = |row: u8| -> Option<Barycentric> {
            self.io
                .interps
                .iter()
                .find_map(|(_, x)| match *x {
                    Interp::Interpolated { attribute: a, barycentric, .. } if a.row == row => {
                        Some(barycentric)
                    }
                    _ => None,
                })
                .or(Some(Barycentric::PerspectiveCenter))
        };
        let (attribute, how) = match what {
            Some(Interp::Interpolated { attribute, barycentric, .. }) => (attribute, Some(barycentric)),
            Some(Interp::Vertex { attribute, vertex: 2 }) => (attribute, None),
            // Without hardware barycentrics, vertex deltas (P1-P0 / P2-P0) collapse to 0.
            Some(Interp::Vertex { .. }) => {
                let zero = self.m.const_u32(0);
                let g = self.guard(b, i)?;
                return self.write(inst, Reg::V(reg), zero, g);
            }
            // Without hardware barycentrics, weighted interpolation falls back
            // to hardware interpolation using the row's mode.
            Some(Interp::Weighted { attribute }) => {
                if !f16 && !attribute.high && !self.half_outputs.contains_key(&attribute.row)
                    && let Some(&(var, _)) = self.stage.inputs.get(&attribute.row)
                {
                    let all = self.m.value(op::LOAD, self.t.fvec4, &[var]);
                    let f = self.m.value(op::COMPOSITE_EXTRACT, self.t.f32, &[all, u32::from(attribute.channel & 3)]);
                    let x = self.as_u32(f);
                    let g = self.guard(b, i)?;
                    return self.write(inst, Reg::V(reg), x, g);
                }
                (attribute, fallback_mode(attribute.row))
            }
            None => {
                // First half of an `Interp::Interpolated` pair whose result is
                // also read as data: evaluate the pair's interpolated attribute.
                let pair = self.io.interps.iter().find_map(|(_, x)| match x {
                    Interp::Interpolated { attribute, barycentric, first } if first.contains(&site) => {
                        Some((*attribute, *barycentric))
                    }
                    _ => None,
                });
                if let Some((attribute, barycentric)) = pair {
                    (attribute, Some(barycentric))
                } else if matches!(name, "v_interp_p1_f32" | "v_interp_p1ll_f16" | "v_interp_p1lv_f16") {
                    // First half whose value is only read by a folded second half
                    // (or to initialize untouched low half before high-half write).
                    let zero = self.m.const_u32(0);
                    return self.write(inst, Reg::V(reg), zero, None);
                } else {
                    return Err("an interpolation the I/O pass does not name");
                }
            }
        };
        let mixed_width = || {
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ON.get_or_init(|| std::env::var_os("OLDWOLF_MIXED_WIDTH_INTERP").is_none_or(|v| v != "0"))
        };
        let g = self.guard(b, i)?;
        if let Some(&(pack2, _)) = self.half_outputs.get(&attribute.row) {
            let h = 2 * attribute.channel + u8::from(attribute.high);
            if matches!(name, "v_interp_p1ll_f16" | "v_interp_p1lv_f16") {
                let f = self
                    .pixel_half_f32(attribute, how, pack2, h)?
                    .ok_or("a packed input half no element holds")?;
                let x = self.as_u32(f);
                return self.write(inst, Reg::V(reg), x, g);
            }
            if f16 {
                let mut f = self
                    .pixel_half_f32(attribute, how, pack2, h)?
                    .ok_or("a packed input half no element holds")?;
                if let Some((omod, clamp)) = valu_mods {
                    if omod != 0 {
                        let k = [1.0f32, 2.0, 4.0, 0.5][usize::from(omod)];
                        let c = self.m.const_f32(k);
                        f = self.bin(op::F_MUL, self.t.f32, f, c);
                    }
                    if clamp {
                        let (z, o) = (self.m.const_f32(0.0), self.m.const_f32(1.0));
                        f = self.m.ext(self.t.f32, glsl::FCLAMP, &[f, z, o]);
                    }
                }
                let fvec2 = self.m.vec(self.t.f32, 2);
                let zf = self.m.const_f32(0.0);
                let v2 = self.m.value(op::COMPOSITE_CONSTRUCT, fvec2, &[f, zf]);
                let lo = self.m.ext(self.t.u32, glsl::PACK_HALF_2X16, &[v2]);
                return self.write_half(inst, lo, g);
            }
            if how.is_none() || mixed_width() {
                // 32-bit read of a 16-bit input: pack both halves.
                let h0 = 2 * attribute.channel;
                let zf = self.m.const_f32(0.0);
                let f0 = self.pixel_half_f32(attribute, how, pack2, h0)?.unwrap_or(zf);
                let f1 = self.pixel_half_f32(attribute, how, pack2, h0 + 1)?.unwrap_or(zf);
                let fvec2 = self.m.vec(self.t.f32, 2);
                let v2 = self.m.value(op::COMPOSITE_CONSTRUCT, fvec2, &[f0, f1]);
                let packed = self.m.ext(self.t.u32, glsl::PACK_HALF_2X16, &[v2]);
                return self.write(inst, Reg::V(reg), packed, g);
            }
            return Err("32-bit interpolation of a 16-bit input");
        }
        if f16 {
            if !mixed_width() {
                return Err("a 16-bit read of a 32-bit input");
            }
            let x = self.pixel_input(attribute, how)?;
            if matches!(name, "v_interp_p1ll_f16" | "v_interp_p1lv_f16") {
                return self.write(inst, Reg::V(reg), x, g);
            }
            let mut f = self.as_float(x);
            if let Some((omod, clamp)) = valu_mods {
                if omod != 0 {
                    let k = [1.0f32, 2.0, 4.0, 0.5][usize::from(omod)];
                    let c = self.m.const_f32(k);
                    f = self.bin(op::F_MUL, self.t.f32, f, c);
                }
                if clamp {
                    let (z, o) = (self.m.const_f32(0.0), self.m.const_f32(1.0));
                    f = self.m.ext(self.t.f32, glsl::FCLAMP, &[f, z, o]);
                }
            }
            let fvec2 = self.m.vec(self.t.f32, 2);
            let zf = self.m.const_f32(0.0);
            let v2 = self.m.value(op::COMPOSITE_CONSTRUCT, fvec2, &[f, zf]);
            let lo = self.m.ext(self.t.u32, glsl::PACK_HALF_2X16, &[v2]);
            return self.write_half(inst, lo, g);
        }
        let x = self.pixel_input(attribute, how)?;
        self.write(inst, Reg::V(reg), x, g)
    }

    fn output(&mut self, ty: Id, decorations: &[&[u32]]) -> Id {
        if self.mesh_compute.is_some() {
            return self.m.id();
        }
        let ptr = self.m.ty(Type::Pointer(OUTPUT, ty));
        let var = self.m.variable(ptr, OUTPUT);
        for d in decorations {
            self.m.decorate(var, d);
        }
        self.interface.push(var);
        var
    }

    fn located_output(&mut self, kind: u8, row: u8) -> Id {
        if let Some(&v) = self.stage.outputs.get(&(kind, row)) {
            return v;
        }
        let var = self.output(self.t.fvec4, &[&[LOCATION, u32::from(row)]]);
        if kind == 0 {
            self.stage.located.push((var, false, u32::from(row)));
        } else {
            self.stage.colors |= 1 << row;
        }
        self.stage.outputs.insert((kind, row), var);
        var
    }

    /// `exp`: the values the I/O pass names, stored channel by channel for
    /// the lanes that run it. A pixel program's last export discards the
    /// lanes it leaves out.
    pub(super) fn export(&mut self, b: usize, i: usize) -> Result<(), Why> {
        let site = (b, i);
        let e: Export = self.io.exports.iter().find(|e| e.site == site).cloned().ok_or("an export the I/O pass does not name")?;
        let compressed_exports = || {
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ON.get_or_init(|| std::env::var_os("OLDWOLF_COMPRESSED_EXPORTS").is_none_or(|v| v != "0"))
        };
        if e.compressed
            && (!compressed_exports()
                || !matches!(e.target, Target::Color(_) | Target::Null | Target::Unread))
        {
            return Err("a compressed export");
        }
        let mut stores: Vec<(Id, Option<u32>, Id)> = Vec::new();
        match e.target {
            Target::Null | Target::Unread | Target::Position(1..) => {}
            Target::Position(0) => {
                let var = match self.stage.position {
                    Some(v) => v,
                    None => {
                        let v = self.output(self.t.fvec4, &[&[BUILT_IN, POSITION]]);
                        self.stage.position = Some(v);
                        v
                    }
                };
                for c in 0..4 {
                    if let Some(v) = e.values[c] {
                        stores.push((var, Some(c as u32), self.f32_of(v)?));
                    }
                }
            }
            Target::Param { usage, row } => {
                let real_row = if self.native.stage == HwStage::Ms && usage == Usage::Other(0) {
                    self.unnamed_row.ok_or("unnamed mesh output row")?
                } else {
                    row
                };
                if let Some(&(pack2, _)) = self.half_outputs.get(&real_row) {
                    let packs: Vec<(u8, Option<u8>)> = self
                        .half_outputs
                        .iter()
                        .filter(|(_, h)| h.0)
                        .map(|(&r, h)| (r, h.1))
                        .collect();
                    let fvec2 = self.m.vec(self.t.f32, 2);
                    for ch in 0..4u8 {
                        let Some(v) = e.values[usize::from(ch)] else {
                            continue;
                        };
                        let raw = self.u32_of(v)?;
                        let pair = self.m.ext(fvec2, glsl::UNPACK_HALF_2X16, &[raw]);
                        for high in [false, true] {
                            let h = 2 * ch + u8::from(high);
                            let dst = if pack2 {
                                packed_half(&self.osg1, &packs, real_row, h)
                            } else {
                                (!high).then_some((real_row, ch))
                            };
                            if let Some((out_row, out_col)) = dst {
                                let var = self.located_output(0, out_row);
                                let f = self.m.value(
                                    op::COMPOSITE_EXTRACT,
                                    self.t.f32,
                                    &[pair, u32::from(high)],
                                );
                                stores.push((var, Some(u32::from(out_col)), f));
                            }
                        }
                    }
                } else {
                    let var = self.located_output(0, real_row);
                    for c in 0..4 {
                        if let Some(v) = e.values[c] {
                            stores.push((var, Some(c as u32), self.f32_of(v)?));
                        }
                    }
                }
            }
            Target::Color(n) => {
                let var = self.located_output(1, n);
                if e.compressed {
                    let fvec2 = self.m.vec(self.t.f32, 2);
                    for pair_idx in 0..2 {
                        let lo = e.values[2 * pair_idx];
                        let hi = e.values[2 * pair_idx + 1];
                        let Some(v) = lo.or(hi) else {
                            continue;
                        };
                        let raw = self.u32_of(v)?;
                        let unpacked = self.m.ext(fvec2, glsl::UNPACK_HALF_2X16, &[raw]);
                        if lo.is_some() {
                            let f = self.m.value(op::COMPOSITE_EXTRACT, self.t.f32, &[unpacked, 0]);
                            stores.push((var, Some((2 * pair_idx) as u32), f));
                        }
                        if hi.is_some() {
                            let f = self.m.value(op::COMPOSITE_EXTRACT, self.t.f32, &[unpacked, 1]);
                            stores.push((var, Some((2 * pair_idx + 1) as u32), f));
                        }
                    }
                } else {
                    for c in 0..4 {
                        if let Some(v) = e.values[c] {
                            stores.push((var, Some(c as u32), self.f32_of(v)?));
                        }
                    }
                }
            }
            Target::Depth => {
                let var = match self.stage.depth {
                    Some(v) => v,
                    None => {
                        let v = self.output(self.t.f32, &[&[BUILT_IN, FRAG_DEPTH]]);
                        self.stage.depth = Some(v);
                        v
                    }
                };
                if let Some(v) = e.values[0] {
                    stores.push((var, None, self.f32_of(v)?));
                }
            }
            Target::Primitive if self.mesh_compute.is_some() => {
                let v = e.values[0].ok_or("a primitive export without indices")?;
                if e.values[1..].iter().any(Option::is_some) {
                    return Err("a multichannel primitive export");
                }
                return self.mesh_primitive(b, i, v);
            }
            Target::Primitive | Target::PrimitiveParam { .. } => return Err("a primitive export"),
        }
        let g = self.guard(b, i)?;
        if self.mesh_compute.is_some() {
            return self.mesh_vertex_exports(&stores, g);
        }
        // owstamp:skip-begin
        // A mesh vertex the console leaves out has to come out all the same:
        // past the right edge, with every other vertex of its triangle.
        let g = if let Some(on) = g
            && self.native.stage == HwStage::Ms
            && crate::spirv::v2_part("own")
        {
            for (var, col, f) in &mut stores {
                if Some(*var) == self.stage.position {
                    let out = self.m.const_f32([2.0, 2.0, 0.0, 1.0][col.unwrap_or(0) as usize]);
                    *f = self.m.value(op::SELECT, self.t.f32, &[on, *f, out]);
                }
            }
            None
        } else {
            g
        };
        // owstamp:skip-end
        if !stores.is_empty() {
            let merge = g.map(|g| self.begin_if(g));
            let fptr = self.m.ty(Type::Pointer(OUTPUT, self.t.f32));
            for (var, col, f) in stores {
                let p = match col {
                    None => var,
                    Some(c) => {
                        let k = self.m.const_u32(c);
                        self.m.value(op::ACCESS_CHAIN, fptr, &[var, k])
                    }
                };
                self.m.emit(op::STORE, &[p, f]);
            }
            if let Some(m) = merge {
                self.end_if(m);
            }
        }
        if e.done
            && self.native.stage == HwStage::Ps
            && let Some(g) = g
        {
            let off = self.m.value(op::LOGICAL_NOT, self.t.bool, &[g]);
            let (kill, merge) = (self.m.id(), self.m.id());
            self.m.emit(op::SELECTION_MERGE, &[merge, 0]);
            self.m.emit(op::BRANCH_CONDITIONAL, &[off, kill, merge]);
            self.m.label(kill);
            self.m.emit(op::KILL, &[]);
            self.m.label(merge);
        }
        Ok(())
    }

    pub(super) fn writes_depth(&self) -> bool {
        self.stage.depth.is_some()
    }
}
