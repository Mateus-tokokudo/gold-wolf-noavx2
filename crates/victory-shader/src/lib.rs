//! Xbox Series shaders to host shaders.
//!
//! An Xbox Series shader is a standard DXBC container ([`dxbc`]). Its `DXIL`
//! part ([`dxil`]) may carry Xbox additions around the LLVM bitcode: an
//! `XDAT` table before it indexing blobs after it, among them `xbop`
//! (compiler options) and the zlib-compressed GFX10 code. The bitcode may use
//! console-only intrinsics, so the GFX10 code is translated in general.

pub mod bvh;
pub mod dxbc;
pub mod dxil;
pub mod emit;
pub(crate) mod fold;
pub mod gfx10;
pub mod io;
pub mod ir;
pub mod native;
pub mod resource;
pub mod spill;
pub mod structure;

/// The version of what the translator makes, part of the key of every
/// cached translation (`victory-gpu`'s `shader_cache`): **bump it with any
/// change that changes the translation of a shader** (its DXIL or what the
/// host binds for it). Changes that do not (speed, diagnostics, tests,
/// shaders that did not translate before) leave it, and every shader
/// translated before is kept across the rebuild. `victory shaders`
/// translates again what an earlier build of the translator cached and says
/// how many came out different: if any did, the bump was due.
pub const TRANSLATOR_VERSION: u32 = 3;

pub use dxbc::{Container, FourCC, Part};
pub use dxil::{DxilProgram, ShaderKind, XboxExtras};
pub use native::{
    HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource, native_programs,
};

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ShaderError {
    #[error("not a DXBC container")]
    NotDxbc,
    #[error("malformed shader: {0}")]
    Malformed(&'static str),
    #[error("GFX10 code at {offset:#x}: {reason}")]
    Isa { offset: usize, reason: &'static str },
    /// Valid code the translator cannot handle yet: an opcode name or a construct.
    #[error("GFX10 code at {offset:#x}: {what} is not supported")]
    Unsupported { offset: usize, what: &'static str },
}
// owstamp:skip-begin owstamp:skip-v2-begin
thread_local! {
    static PIC_CMP_CLASS_BITS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `OLDWOLF_PIC_CMP_CLASS_BITS=1` (or `<keys-file>`): lower `v_cmp_class_f32`
/// source operand with integer bit masks for abs/neg instead of float ops so
/// denorms survive FTZ.
pub fn pic_cmp_class_bits() -> bool {
    if let Some(on) = PIC_CMP_CLASS_BITS.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_PIC_CMP_CLASS_BITS").is_some_and(|v| v == "1"))
}

pub fn with_pic_cmp_class_bits<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let old = PIC_CMP_CLASS_BITS.with(|c| c.replace(Some(on)));
    let r = f();
    PIC_CMP_CLASS_BITS.with(|c| c.set(old));
    r
}

thread_local! {
    static PIC_MOVREL_SPAN: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `OLDWOLF_PIC_MOVREL_SPAN=1` (or `<keys-file>`): bound `v_movrel*` relative
/// VGPR spans at the first higher VGPR directly written and read inside the
/// movrel window instead of expanding across all remaining VGPRs up to `vgprs`.
pub fn pic_movrel_span() -> bool {
    if let Some(on) = PIC_MOVREL_SPAN.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_PIC_MOVREL_SPAN").is_some_and(|v| v == "1"))
}

pub fn with_pic_movrel_span<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let old = PIC_MOVREL_SPAN.with(|c| c.replace(Some(on)));
    let r = f();
    PIC_MOVREL_SPAN.with(|c| c.set(old));
    r
}

/// Returns true iff any native program in `container` contains a
/// `v_cmp_class_f32` instruction whose `src0` carries an `abs`/`neg` modifier
/// on a float denorm inline/literal constant (the Polaris FTZ corruption site).
pub fn container_needs_pic_cmp_class_bits(container: &[u8]) -> bool {
    let Ok(c) = Container::parse(container) else { return false };
    let Some(dxil) = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) else { return false };
    let Ok(progs) = native_programs(dxil.data) else { return false };
    for p in progs {
        let Ok(list) = gfx10::decode(&p.code) else { continue };
        for inst in list {
            if inst.name() != Some("v_cmp_class_f32") {
                continue;
            }
            if let gfx10::Fields::Valu(v) = inst.fields(p.wave64)
                && (v.neg & 1 != 0 || v.abs & 1 != 0)
                && let Some(op) = v.src.first()
            {
                let is_denorm = match *op {
                    gfx10::Operand::Const(129..=192) => true,
                    gfx10::Operand::Literal(bits) => {
                        (bits & 0x7F80_0000) == 0 && (bits & 0x007F_FFFF) != 0
                    }
                    _ => false,
                };
                if is_denorm {
                    return true;
                }
            }
        }
    }
    false
}

/// Returns true iff any native program in `container` contains `v_movrel*`
/// instructions whose relative VGPR span is strictly shrunk by
/// `ir::movrel_vgpr_bounds`.
pub fn container_needs_pic_movrel_span(container: &[u8]) -> bool {
    let Ok(c) = Container::parse(container) else { return false };
    let Some(dxil) = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) else { return false };
    let Ok(progs) = native_programs(dxil.data) else { return false };
    for p in progs {
        let Ok(list) = gfx10::decode(&p.code) else { continue };
        let lanes = 1 + u8::from(p.wave64);
        let bounds = ir::movrel_vgpr_bounds(&list, p.wave64, lanes, p.vgprs);
        if bounds.iter().any(|&u| u < p.vgprs) {
            return true;
        }
    }
    false
}
// owstamp:skip-end owstamp:skip-v2-end
